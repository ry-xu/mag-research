//! Fast canonical 17-mer minimizer + collinear synteny & nucleotide ANI detector for Diploid Collapse.

use crate::io::{revcomp_seq, Contig};
use std::collections::HashMap;

#[derive(Clone, Debug)]
pub struct AniPair {
    pub query: String,
    pub target: String,
    pub q_len: usize,
    pub t_len: usize,
    pub ani_pct: f32,
    pub aligned_frac_min: f32,
    pub n_synteny_blocks: usize,
    pub is_end_bubble: bool,
}

#[inline(always)]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e3779b97f4a7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
    x ^ (x >> 31)
}

/// Extract canonical 17-mer minimizers (window w=12) returning (hash, pos, strand_is_rev).
fn extract_minimizers(seq: &[u8]) -> Vec<(u64, u32, bool)> {
    const K: usize = 13;
    const W: usize = 7;
    const MASK: u64 = (1u64 << (2 * K)) - 1;
    let n = seq.len();
    if n < K {
        return Vec::new();
    }
    let mut kmers: Vec<(u64, u32, bool)> = Vec::with_capacity(n.saturating_sub(K - 1));
    let mut fwd: u64 = 0;
    let mut rev: u64 = 0;
    let mut valid: usize = 0;
    let shift = 2 * (K - 1);

    for (i, &b) in seq.iter().enumerate() {
        if b < 4 {
            fwd = ((fwd << 2) | (b as u64)) & MASK;
            rev = (rev >> 2) | (((3 - b) as u64) << shift);
            valid += 1;
            if valid >= K {
                let is_rev = rev < fwd;
                let canon = if is_rev { rev } else { fwd };
                kmers.push((splitmix64(canon), (i + 1 - K) as u32, is_rev));
            }
        } else {
            valid = 0;
            fwd = 0;
            rev = 0;
        }
    }
    if kmers.is_empty() {
        return Vec::new();
    }
    let mut mins = Vec::with_capacity(kmers.len() / 6 + 1);
    let mut last_pos = u32::MAX;
    let m = kmers.len();
    let end = m.saturating_sub(W).max(1);
    for i in 0..end {
        let mut best = kmers[i];
        let j_end = (i + W).min(m);
        for &cand in &kmers[i + 1..j_end] {
            if cand.0 < best.0 {
                best = cand;
            }
        }
        if best.1 != last_pos {
            mins.push(best);
            last_pos = best.1;
        }
    }
    mins
}

/// Compute pairwise ANI, aligned fraction, collinear synteny blocks, and end-bubble flag across contigs.
pub fn find_ani_pairs(contigs: &[Contig], min_ani: f32, min_aligned_frac: f32) -> Vec<AniPair> {
    let n = contigs.len();
    if n < 2 {
        return Vec::new();
    }
    let all_mins: Vec<Vec<(u64, u32, bool)>> = contigs.iter().map(|c| extract_minimizers(&c.seq)).collect();

    // Build inverted index (skip ultra-repetitive minimizers > 32 occurrences)
    let mut inv: HashMap<u64, Vec<(u32, u32, bool)>> = HashMap::new();
    for (ci, mins) in all_mins.iter().enumerate() {
        for &(h, pos, rev) in mins {
            let entry = inv.entry(h).or_default();
            if entry.len() <= 32 {
                entry.push((ci as u32, pos, rev));
            }
        }
    }

    // Count shared minimizer hits between pairs (i < j)
    let mut pair_anchors: HashMap<(u32, u32), Vec<(i32, u32, u32, bool)>> = HashMap::new();
    for (ci, mins) in all_mins.iter().enumerate() {
        for &(h, pos_i, rev_i) in mins {
            if let Some(list) = inv.get(&h) {
                if list.len() > 32 {
                    continue;
                }
                for &(cj, pos_j, rev_j) in list {
                    if (cj as usize) <= ci {
                        continue;
                    }
                    let same_strand = rev_i == rev_j;
                    let diag = if same_strand {
                        (pos_j as i32) - (pos_i as i32)
                    } else {
                        (pos_j as i32) + (pos_i as i32)
                    };
                    pair_anchors
                        .entry((ci as u32, cj))
                        .or_default()
                        .push((diag, pos_i, pos_j, same_strand));
                }
            }
        }
    }

    let mut pairs: Vec<((u32, u32), Vec<(i32, u32, u32, bool)>)> = pair_anchors.into_iter().collect();
    pairs.sort_unstable_by_key(|&(k, _)| k);

    let mut out = Vec::new();
    for ((ci, cj), anchors) in pairs {
        if anchors.len() < 4 {
            continue;
        }
        let a = &contigs[ci as usize];
        let b = &contigs[cj as usize];
        let min_l = a.seq.len().min(b.seq.len()).max(1);

        // Cluster anchors into collinear synteny blocks (same strand, exact anchor-locked start!)
        let mut blocks: Vec<(bool, i32, u32, u32, u32, u32, usize)> = Vec::new(); // (same_str, start_diag, qi0, qi1, tj0_at_qi0, tj1, count)
        let mut by_str = anchors;
        by_str.sort_by_key(|&(d, pi, _, ss)| (ss, pi, d));

        for &(diag, pi, pj, ss) in &by_str {
            let mut merged = false;
            for blk in blocks.iter_mut().rev().take(12) {
                // Allow ±35 bp diagonal drift per <= 4000 bp step along the contig (tracks real indels!)
                if blk.0 == ss && (blk.1 - diag).abs() <= 35 && pi >= blk.2 && pi <= blk.3 + 4000 {
                    blk.3 = blk.3.max(pi + 13);
                    blk.5 = blk.5.max(pj + 13);
                    blk.1 = diag; // update frontier diagonal as we walk along pi!
                    blk.6 += 1;
                    merged = true;
                    break;
                }
            }
            if !merged {
                blocks.push((ss, diag, pi, pi + 13, pj, pj + 13, 1));
            }
        }
        blocks.retain(|b| b.6 >= 2 && (b.3 - b.2) >= 200);
        if blocks.is_empty() {
            continue;
        }

        // Verify exact nucleotide identity directly on each collinear synteny block (handling indels via small ±4 bp local shift!)
        let b_rc = revcomp_seq(&b.seq);
        let mut tot_matches = 0u64;
        let mut tot_bases = 0u64;
        let mut aligned_q = 0usize;
        let mut is_end_bubble = false;

        for &(ss, _diag, qi0, qi1, tj0, tj1, _) in &blocks {
            let q0 = qi0 as usize;
            let q1 = (qi1 as usize).min(a.seq.len());
            let (t_seq, t0, t1) = if ss {
                let ts = (tj0 as usize).min(b.seq.len());
                let te = (tj1 as usize).min(b.seq.len());
                (b.seq.as_slice(), ts, te)
            } else {
                let bl = b.seq.len();
                let r0 = bl.saturating_sub(tj1 as usize);
                let r1 = bl.saturating_sub(tj0 as usize).min(bl);
                (b_rc.as_slice(), r0, r1)
            };
            let span = (q1.saturating_sub(q0)).min(t1.saturating_sub(t0));
            if span < 150 {
                continue;
            }
            aligned_q += span;
            // End-bubble check: block touches within 500 bp of either contig's boundary
            if q0 <= 500 || q1 + 500 >= a.seq.len() || t0 <= 500 || t1 + 500 >= b.seq.len() {
                is_end_bubble = true;
            }
            // Adaptive running-band shift (±5 bp per 80 bp window) tracks arbitrary cumulative indels across long haplotigs!
            let mut off = 0usize;
            let mut cur_sh: isize = 0;
            // Initial coarse lock (±20 bp) at block start
            {
                let w0 = 80.min(span);
                let mut bm = 0usize;
                for sh in -35isize..=35isize {
                    let ts = t0 as isize + sh;
                    if ts < 0 || (ts as usize + w0) > t_seq.len() { continue; }
                    let tsu = ts as usize;
                    let mut m = 0usize;
                    for k in 0..w0 {
                        let qa = a.seq[q0 + k];
                        if qa < 4 && qa == t_seq[tsu + k] { m += 1; }
                    }
                    if m > bm { bm = m; cur_sh = sh; }
                }
            }
            while off + 40 <= span {
                let wlen = 80.min(span - off);
                let mut best_m = 0usize;
                let mut best_sh = cur_sh;
                for dsh in -5isize..=5isize {
                    let sh = cur_sh + dsh;
                    let ts = (t0 + off) as isize + sh;
                    if ts < 0 || (ts as usize + wlen) > t_seq.len() { continue; }
                    let tsu = ts as usize;
                    let mut m = 0usize;
                    for k in 0..wlen {
                        let qa = a.seq[q0 + off + k];
                        let tb = t_seq[tsu + k];
                        if qa < 4 && qa == tb { m += 1; }
                    }
                    if m > best_m { best_m = m; best_sh = sh; }
                }
                if best_m * 10 >= wlen * 6 {
                    cur_sh = best_sh;
                }
                tot_matches += best_m as u64;
                tot_bases += wlen as u64;
                off += wlen;
            }
        }
        if tot_bases == 0 {
            continue;
        }
        let ani = 100.0 * (tot_matches as f32) / (tot_bases as f32);
        let aln_frac = (aligned_q as f32 / min_l as f32).min(1.0);
        if ani >= min_ani && aln_frac >= min_aligned_frac {
            out.push(AniPair {
                query: a.name.clone(),
                target: b.name.clone(),
                q_len: a.seq.len(),
                t_len: b.seq.len(),
                ani_pct: ani,
                aligned_frac_min: aln_frac,
                n_synteny_blocks: blocks.len(),
                is_end_bubble,
            });
        }
    }
    out
}
