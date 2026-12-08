//! Pass-2 "Strict -> Peel Taken Reads -> Error-Tolerant Spaced-Seed Residual Assembly" (`residual_asm.rs`).
//!
//! Opt-in (`--residual-string-asm`, default OFF; zero impact on v3.0-frozen).
//! Pure std-only Rust, 100% deterministic (`1t == Nt`), zero `N`s.
//!
//! Architecture:
//!   Stage 1 (Peel): 20-bit radix-bucketed canonical k=19 minimizer (w=10) index of abundant
//!     Pass-1 contigs (`len >= 3,000 bp && cov >= 8.0x`). Discards paired-end reads where BOTH mates
//!     map at `>= 97%` identity strictly interior (`[150 .. len-150]`).
//!   Stage 2 (Spaced-Seed Minimizer Error/SNP-Tolerant Residual Bridging):
//!     20-bit radix-bucketed index of `w=6` spaced-seed minimizers (3 orthogonal weight-16 / span-24
//!     masks) over terminal 240 bp tips of non-circular Pass-1 dead ends & low-depth (`<=8x`) contigs.
//!     In ONE parallel pass over the compact residual pool:
//!       - Pass R1: Direct single-read error/SNP-tolerant bridges (`>=40 bp` each flank at `>=95%` id),
//!         requiring >=2 agreeing reads OR 1 high-confidence read (`>=45 bp @ >=96%` each flank) +
//!         concordant PE mate support, with strict 0-conflict mutual exclusivity, depth <= 1.65x,
//!         TNF cos >= 0.85, and ZERO `N`s.
//!       - Pass R2: Freed 1-2 pair mutual-exclusive residual PE links + consensus tip overhangs
//!         bridged by error/SNP-tolerant suffix-prefix overlap (`>=32 bp @ >=95%` id, ZERO `N`s).

use crate::io::{par_fold, Reads};
use crate::pe_scaffold::{rc_seq, tnf_cosine, PeContig, TnfLut};
use std::collections::HashMap;
use std::time::Instant;

/// Three orthogonal weight-16 spaced-seed masks over a 24 bp span.
const SEED_SPAN: usize = 24;
const SEED_MIN_W: usize = 4;
const SPACED_MASKS: [u32; 3] = [
    0b1111_0110_1101_1011_1101_1011, // 16 ones
    0b1101_1101_0111_1011_0111_0101, // 16 ones
    0b1011_1011_1010_1111_0101_1110, // 16 ones
];

const PEEL_K: usize = 19;
const PEEL_W: usize = 10;
const PEEL_MIN_CTG_LEN: usize = 3000;
const PEEL_MIN_CTG_COV: f64 = 8.0;
const PEEL_TIP_MARGIN: usize = 150;

const TIP_INDEX_LEN: usize = 240;
const MAX_SEED_FREQ: usize = 12;
const BUCKET_BITS: usize = 20;
const N_BUCKETS: usize = 1 << BUCKET_BITS;

#[derive(Clone, Debug)]
pub struct ResidualAsmOpts {
    pub peel_min_len: usize,
    pub peel_min_cov: f64,
    pub min_ctg_len: usize,
    pub max_lowcov_cov: f64,
    pub max_depth_ratio: f64,
    pub min_tnf_cos: f64,
    pub min_tnf_len: usize,
}

impl Default for ResidualAsmOpts {
    fn default() -> Self {
        ResidualAsmOpts {
            peel_min_len: PEEL_MIN_CTG_LEN,
            peel_min_cov: PEEL_MIN_CTG_COV,
            min_ctg_len: 250,
            max_lowcov_cov: 8.0,
            max_depth_ratio: 1.65,
            min_tnf_cos: 0.85,
            min_tnf_len: 800,
        }
    }
}

#[derive(Default, Debug, Clone)]
pub struct ResidualAsmStats {
    pub total_pairs: usize,
    pub peeled_pairs: usize,
    pub residual_pairs: usize,
    pub indexed_tips: usize,
    pub joins_r1_direct: usize,
    pub joins_r2_overhang: usize,
    pub input_contigs: usize,
    pub output_contigs: usize,
}

#[inline(always)]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

#[inline(always)]
fn bucket_of(h: u64) -> usize {
    (h >> (64 - BUCKET_BITS)) as usize
}

/// Build a 20-bit prefix bucket offset table over a sorted slice whose first tuple element is a hashed `u64`.
fn build_buckets<T, F: Fn(&T) -> u64>(sorted: &[T], key_fn: F) -> Vec<u32> {
    let mut b = vec![0u32; N_BUCKETS + 1];
    for item in sorted {
        b[bucket_of(key_fn(item)) + 1] += 1;
    }
    for i in 1..=N_BUCKETS {
        b[i] += b[i - 1];
    }
    b
}

#[inline(always)]
fn extract_spaced_seed_hashed(seq: &[u8], pos: usize, mask_idx: usize) -> Option<u64> {
    if pos + SEED_SPAN > seq.len() {
        return None;
    }
    let mask = SPACED_MASKS[mask_idx];
    let mut acc: u64 = 0;
    for i in 0..SEED_SPAN {
        let b = seq[pos + i];
        if b >= 4 {
            return None;
        }
        if ((mask >> i) & 1) != 0 {
            acc = (acc << 2) | (b as u64);
        }
    }
    Some(splitmix64(((mask_idx as u64) << 32) | acc))
}

/// Collect `w=SEED_MIN_W` minimizers across all 3 spaced-seed masks for `seq`.
/// Returns `(hashed_seed, pos_in_seq)`.
fn collect_spaced_minimizers(seq: &[u8], out: &mut Vec<(u64, u16)>) {
    out.clear();
    if seq.len() < SEED_SPAN {
        return;
    }
    let npos = seq.len() - SEED_SPAN + 1;
    let mut ring: Vec<(u64, u16)> = Vec::with_capacity(npos);
    for m in 0..3 {
        ring.clear();
        for pos in 0..npos {
            if let Some(h) = extract_spaced_seed_hashed(seq, pos, m) {
                ring.push((h, pos as u16));
            }
        }
        if ring.is_empty() {
            continue;
        }
        if ring.len() <= SEED_MIN_W {
            let best = *ring.iter().min_by_key(|x| (x.0, x.1)).unwrap();
            out.push(best);
            continue;
        }
        let mut last_pos = u16::MAX;
        for i in 0..=(ring.len() - SEED_MIN_W) {
            let mut best = ring[i];
            for j in 1..SEED_MIN_W {
                let cand = ring[i + j];
                if cand.0 < best.0 {
                    best = cand;
                }
            }
            if best.1 != last_pos {
                out.push(best);
                last_pos = best.1;
            }
        }
    }
}

/// Extract canonical k=19 minimizers (window w=10) from `seq`.
fn collect_minimizers_19(seq: &[u8], out: &mut Vec<(u64, u32, bool)>) {
    out.clear();
    if seq.len() < PEEL_K {
        return;
    }
    let kmask: u64 = (1u64 << (2 * PEEL_K)) - 1;
    let shift = 2 * (PEEL_K - 1);
    let mut f: u64 = 0;
    let mut r: u64 = 0;
    let mut run = 0usize;
    let mut ring: Vec<(u64, u32, bool)> = Vec::with_capacity(seq.len());
    for (i, &b) in seq.iter().enumerate() {
        if b < 4 {
            f = ((f << 2) | (b as u64)) & kmask;
            r = (r >> 2) | (((3 - b) as u64) << shift);
            run += 1;
            if run >= PEEL_K {
                let pos = (i + 1 - PEEL_K) as u32;
                let (canon, is_rc) = if f <= r { (f, false) } else { (r, true) };
                ring.push((splitmix64(canon), pos, is_rc));
            }
        } else {
            run = 0;
            f = 0;
            r = 0;
        }
    }
    if ring.is_empty() {
        return;
    }
    if ring.len() <= PEEL_W {
        let best = *ring.iter().min_by_key(|x| (x.0, x.1)).unwrap();
        out.push(best);
        return;
    }
    let mut last_pos = u32::MAX;
    for i in 0..=(ring.len() - PEEL_W) {
        let mut best = ring[i];
        for j in 1..PEEL_W {
            let cand = ring[i + j];
            if cand.0 < best.0 {
                best = cand;
            }
        }
        if best.1 != last_pos {
            out.push(best);
            last_pos = best.1;
        }
    }
}

#[inline]
fn verify_interior_hit(cseq: &[u8], read: &[u8], c_start: isize, read_rc: bool) -> bool {
    let rlen = read.len();
    let clen = cseq.len() as isize;
    if c_start < PEEL_TIP_MARGIN as isize || c_start + (rlen as isize) > clen - (PEEL_TIP_MARGIN as isize) {
        return false;
    }
    let cs = c_start as usize;
    let max_mm = (rlen * 3) / 100;
    let mut mm = 0usize;
    if !read_rc {
        for i in 0..rlen {
            let rb = read[i];
            if rb >= 4 || rb != cseq[cs + i] {
                mm += 1;
                if mm > max_mm {
                    return false;
                }
            }
        }
    } else {
        for i in 0..rlen {
            let rb = read[rlen - 1 - i];
            if rb >= 4 || (3 - rb) != cseq[cs + i] {
                mm += 1;
                if mm > max_mm {
                    return false;
                }
            }
        }
    }
    true
}

/// Stage 1: Peel read pairs where BOTH mates map >=97% strictly interior to >=3kb >=8x contigs.
pub fn peel_abundant_interior_reads(
    contigs: &[PeContig],
    reads: &Reads,
    opts: &ResidualAsmOpts,
    threads: usize,
) -> (Vec<u32>, usize) {
    let npairs = reads.n() / 2;
    let ab_ids: Vec<usize> = contigs
        .iter()
        .enumerate()
        .filter(|(_, c)| c.seq.len() >= opts.peel_min_len && c.cov >= opts.peel_min_cov)
        .map(|(i, _)| i)
        .collect();
    if ab_ids.is_empty() || npairs == 0 {
        return ((0..npairs as u32).collect(), 0);
    }

    let parts: Vec<Vec<(u64, u32, u32)>> = par_fold(ab_ids.len(), 32, threads, Vec::new, |out, a, b| {
        let mut mins = Vec::new();
        for idx in a..b {
            let ci = ab_ids[idx];
            collect_minimizers_19(&contigs[ci].seq, &mut mins);
            for &(h, pos, rc) in &mins {
                out.push((h, ci as u32, (pos << 1) | (rc as u32)));
            }
        }
    });
    let tot_entries: usize = parts.iter().map(|v| v.len()).sum();
    let mut index: Vec<(u64, u32, u32)> = Vec::with_capacity(tot_entries);
    for p in parts {
        index.extend(p);
    }
    index.sort_unstable_by_key(|x| x.0);

    let mut i = 0usize;
    while i < index.len() {
        let h = index[i].0;
        let mut j = i + 1;
        while j < index.len() && index[j].0 == h {
            j += 1;
        }
        if j - i > 12 {
            for k in i..j {
                index[k].0 = u64::MAX;
            }
        }
        i = j;
    }
    index.retain(|x| x.0 != u64::MAX);
    let buckets = build_buckets(&index, |x| x.0);
    let idx_ref = &index;
    let bkt_ref = &buckets;

    let find_interior_contig = |read: &[u8], mins: &mut Vec<(u64, u32, bool)>| -> Option<u32> {
        collect_minimizers_19(read, mins);
        let mut checked: [(u32, isize, bool); 8] = [(u32::MAX, 0, false); 8];
        let mut n_chk = 0usize;
        for &(h, rpos, r_rc) in mins.iter() {
            let bk = bucket_of(h);
            let lo = bkt_ref[bk] as usize;
            let hi = bkt_ref[bk + 1] as usize;
            if lo == hi {
                continue;
            }
            let slice = &idx_ref[lo..hi];
            let p0 = slice.partition_point(|x| x.0 < h);
            let mut p = p0;
            while p < slice.len() && slice[p].0 == h {
                let cid = slice[p].1;
                let cpos = (slice[p].2 >> 1) as isize;
                let c_rc = (slice[p].2 & 1) != 0;
                let read_rc = r_rc ^ c_rc;
                let c_start = if !read_rc {
                    cpos - (rpos as isize)
                } else {
                    cpos - ((read.len() - PEEL_K) as isize - (rpos as isize))
                };
                let mut seen = false;
                for t in 0..n_chk {
                    if checked[t].0 == cid && (checked[t].1 - c_start).abs() <= 2 && checked[t].2 == read_rc {
                        seen = true;
                        break;
                    }
                }
                if !seen {
                    if n_chk < 8 {
                        checked[n_chk] = (cid, c_start, read_rc);
                        n_chk += 1;
                    }
                    if verify_interior_hit(&contigs[cid as usize].seq, read, c_start, read_rc) {
                        return Some(cid);
                    }
                }
                p += 1;
            }
        }
        None
    };

    let res_parts: Vec<(Vec<u32>, usize)> = par_fold(
        npairs,
        4096,
        threads,
        || (Vec::new(), 0usize),
        |(keep, peeled), a, b| {
            let mut rb1 = Vec::new();
            let mut rb2 = Vec::new();
            let mut mins = Vec::new();
            for p in a..b {
                reads.get_into(2 * p, &mut rb1);
                reads.get_into(2 * p + 1, &mut rb2);
                let h1 = find_interior_contig(&rb1, &mut mins);
                if let Some(c1) = h1 {
                    let h2 = find_interior_contig(&rb2, &mut mins);
                    if h2 == Some(c1) {
                        *peeled += 1;
                        continue;
                    }
                }
                keep.push(p as u32);
            }
        },
    );

    let mut residual = Vec::new();
    let mut peeled_tot = 0usize;
    for (v, pc) in res_parts {
        residual.extend(v);
        peeled_tot += pc;
    }
    residual.sort_unstable();
    (residual, peeled_tot)
}

#[inline]
fn verify_tip_alignment(tip: &[u8], read: &[u8], offset: isize) -> Option<(usize, usize, usize, usize, usize)> {
    let tlen = tip.len() as isize;
    let rlen = read.len() as isize;
    let t_lo = (-offset).max(0) as usize;
    let t_hi = (rlen - offset).min(tlen).max(0) as usize;
    if t_hi <= t_lo {
        return None;
    }
    let ovl = t_hi - t_lo;
    if ovl < 40 {
        return None;
    }
    let max_mm = if ovl < 60 { 2 } else { (ovl * 4) / 100 };
    let mut mm = 0usize;
    for t in t_lo..t_hi {
        let r = (t as isize + offset) as usize;
        let tb = tip[t];
        let rb = read[r];
        if tb >= 4 || rb >= 4 || tb != rb {
            mm += 1;
            if mm > max_mm {
                return None;
            }
        }
    }
    let r_lo = (t_lo as isize + offset) as usize;
    let r_hi = (t_hi as isize + offset) as usize;
    let dist_from_3p = (tlen as usize).saturating_sub(t_hi);
    Some((ovl, mm, r_lo, r_hi, dist_from_3p))
}

#[derive(Clone)]
struct DirectBridgeVote {
    ce_a: u32,
    ce_b: u32,
    gap: i32,
    bridge_seq: Vec<u8>,
    ovl_a: u16,
    ovl_b: u16,
    mm_a: u8,
    mm_b: u8,
    concordant_mate: bool,
}

#[derive(Clone)]
enum ResJoinSpec {
    Overlap { ov: usize },
    Bridge { seq: Vec<u8> },
}

#[inline]
fn depth_ok(ca: f64, cb: f64, max_ratio: f64) -> bool {
    if ca <= 0.1 || cb <= 0.1 {
        return false;
    }
    ca.max(cb) / ca.min(cb) <= max_ratio
}

fn consensus_overhang(ovhs: &[Vec<u8>]) -> Option<Vec<u8>> {
    if ovhs.is_empty() {
        return None;
    }
    if ovhs.len() == 1 {
        return if ovhs[0].iter().any(|&b| b >= 4) { None } else { Some(ovhs[0].clone()) };
    }
    let max_len = ovhs.iter().map(|v| v.len()).max().unwrap_or(0);
    let mut cons = Vec::with_capacity(max_len);
    let mut agree_tot = 0usize;
    let mut cov_tot = 0usize;
    for pos in 0..max_len {
        let mut cnt = [0u32; 4];
        let mut tot = 0u32;
        for s in ovhs {
            if pos < s.len() && s[pos] < 4 {
                cnt[s[pos] as usize] += 1;
                tot += 1;
            }
        }
        if tot == 0 {
            break;
        }
        let mut best_b = 0u8;
        let mut best_c = 0u32;
        for b in 0..4u8 {
            if cnt[b as usize] > best_c {
                best_c = cnt[b as usize];
                best_b = b;
            }
        }
        if tot >= 2 {
            agree_tot += best_c as usize;
            cov_tot += tot as usize;
        }
        cons.push(best_b);
    }
    if cov_tot >= 20 && agree_tot * 100 < cov_tot * 94 {
        return None;
    }
    if cons.len() < 20 {
        return None;
    }
    Some(cons)
}

fn find_fuzzy_overlap(seq_l: &[u8], seq_r: &[u8], max_ovl: usize) -> Option<usize> {
    let lim = max_ovl.min(seq_l.len()).min(seq_r.len());
    if lim < 32 {
        return None;
    }
    for o in (32..=lim).rev() {
        let max_mm = if o < 40 {
            0
        } else if o < 55 {
            1
        } else if o < 80 {
            2
        } else {
            (o * 4) / 100
        };
        let tail = &seq_l[seq_l.len() - o..];
        let head = &seq_r[..o];
        let mut mm = 0usize;
        for i in 0..o {
            if tail[i] >= 4 || head[i] >= 4 || tail[i] != head[i] {
                mm += 1;
                if mm > max_mm {
                    break;
                }
            }
        }
        if mm <= max_mm {
            return Some(o);
        }
    }
    None
}

/// Main Pass-2 Residual Error-/SNP-Tolerant Spaced-Seed Assembler (Zero Ns).
pub fn resolve_residual_string_bridges(
    contigs: &[PeContig],
    gfa_adj: &[Vec<u32>],
    reads: &Reads,
    opts: &ResidualAsmOpts,
    threads: usize,
) -> (Vec<PeContig>, ResidualAsmStats) {
    let t0 = Instant::now();
    let n = contigs.len();
    let mut stats = ResidualAsmStats {
        total_pairs: reads.n() / 2,
        input_contigs: n,
        output_contigs: n,
        ..Default::default()
    };
    if n < 2 || reads.n() < 2 {
        return (contigs.to_vec(), stats);
    }

    let (res_pairs, peeled) = peel_abundant_interior_reads(contigs, reads, opts, threads);
    stats.peeled_pairs = peeled;
    stats.residual_pairs = res_pairs.len();
    if res_pairs.is_empty() {
        return (contigs.to_vec(), stats);
    }

    let is_dead_end_ce = |ci: usize, side: usize| -> bool {
        let c = &contigs[ci];
        if c.nodes.is_empty() {
            return true;
        }
        let ge = if side == 0 {
            let (u, rev) = c.nodes[0];
            2 * u + if rev { 1 } else { 0 }
        } else {
            let (u, rev) = *c.nodes.last().unwrap();
            2 * u + if rev { 0 } else { 1 }
        };
        gfa_adj.get(ge as usize).map_or(true, |v| v.is_empty())
    };

    // Only index true dead ends (never branching abundant repeat hubs!) OR low-depth <=max_lowcov_cov dead ends.
    let mut tip_seqs: Vec<Option<Vec<u8>>> = vec![None; 2 * n];
    let mut eligible_ces: Vec<usize> = Vec::new();
    for ci in 0..n {
        let c = &contigs[ci];
        if c.is_circ || c.seq.len() < opts.min_ctg_len {
            continue;
        }
        for side in 0..2 {
            if is_dead_end_ce(ci, side) {
                let ce = 2 * ci + side;
                let tlen = c.seq.len().min(TIP_INDEX_LEN);
                let tseq = if side == 1 {
                    c.seq[c.seq.len() - tlen..].to_vec()
                } else {
                    rc_seq(&c.seq[..tlen])
                };
                tip_seqs[ce] = Some(tseq);
                eligible_ces.push(ce);
            }
        }
    }
    stats.indexed_tips = eligible_ces.len();
    if eligible_ces.len() < 2 {
        return (contigs.to_vec(), stats);
    }

    // Build 20-bit radix-bucketed spaced-seed minimizer index over dead-end tips
    let seed_parts: Vec<Vec<(u64, u32, u16)>> = par_fold(
        eligible_ces.len(),
        512,
        threads,
        Vec::new,
        |out, a, b| {
            let mut smins = Vec::new();
            for idx in a..b {
                let ce = eligible_ces[idx];
                let tseq = tip_seqs[ce].as_ref().unwrap();
                collect_spaced_minimizers(tseq, &mut smins);
                for &(h, pos) in &smins {
                    out.push((h, ce as u32, pos));
                }
            }
        },
    );
    let tot_seeds: usize = seed_parts.iter().map(|v| v.len()).sum();
    let mut seed_idx: Vec<(u64, u32, u16)> = Vec::with_capacity(tot_seeds);
    for p in seed_parts {
        seed_idx.extend(p);
    }
    seed_idx.sort_unstable_by_key(|x| (x.0, x.1, x.2));

    let mut si = 0usize;
    while si < seed_idx.len() {
        let sk = seed_idx[si].0;
        let mut sj = si + 1;
        while sj < seed_idx.len() && seed_idx[sj].0 == sk {
            sj += 1;
        }
        if sj - si > MAX_SEED_FREQ {
            for k in si..sj {
                seed_idx[k].0 = u64::MAX;
            }
        }
        si = sj;
    }
    seed_idx.retain(|x| x.0 != u64::MAX);
    let sbuckets = build_buckets(&seed_idx, |x| x.0);
    let sidx_ref = &seed_idx;
    let sbkt_ref = &sbuckets;
    let tip_ref = &tip_seqs;

    let map_oriented_to_tips = |read: &[u8], smins: &mut Vec<(u64, u16)>| -> Vec<(u32, usize, usize, usize, usize, usize)> {
        let mut hits: Vec<(u32, usize, usize, usize, usize, usize)> = Vec::new();
        if read.len() < 40 {
            return hits;
        }
        collect_spaced_minimizers(read, smins);
        let mut seen: Vec<(u32, isize)> = Vec::new();
        for &(sk, rpos) in smins.iter() {
            let bk = bucket_of(sk);
            let lo = sbkt_ref[bk] as usize;
            let hi = sbkt_ref[bk + 1] as usize;
            if lo == hi {
                continue;
            }
            let slice = &sidx_ref[lo..hi];
            let p0 = slice.partition_point(|x| x.0 < sk);
            let mut p = p0;
            while p < slice.len() && slice[p].0 == sk {
                let ce = slice[p].1;
                let tpos = slice[p].2 as isize;
                let offset = (rpos as isize) - tpos;
                if !seen.iter().any(|&(sce, soff)| sce == ce && (soff - offset).abs() <= 2) {
                    seen.push((ce, offset));
                    if let Some(ref tseq) = tip_ref[ce as usize] {
                        if let Some((ovl, mm, r_lo, r_hi, d3)) = verify_tip_alignment(tseq, read, offset) {
                            hits.push((ce, ovl, mm, r_lo, r_hi, d3));
                        }
                    }
                }
                p += 1;
            }
        }
        hits
    };

    type ScanOut = (
        Vec<DirectBridgeVote>,
        HashMap<(u32, u32), u32>,
        Vec<(u32, Vec<u8>)>,
    );

    let scan_parts: Vec<ScanOut> = par_fold(
        res_pairs.len(),
        2048,
        threads,
        || (Vec::new(), HashMap::new(), Vec::new()),
        |(votes, pe_lk, ovhs), a, b| {
            let mut rb1 = Vec::new();
            let mut rb2 = Vec::new();
            let mut rc1 = Vec::new();
            let mut rc2 = Vec::new();
            let mut smins = Vec::new();
            for idx in a..b {
                let p = res_pairs[idx] as usize;
                reads.get_into(2 * p, &mut rb1);
                reads.get_into(2 * p + 1, &mut rb2);
                rc1.clear();
                rc1.extend(rb1.iter().rev().map(|&x| if x < 4 { 3 - x } else { 4 }));
                rc2.clear();
                rc2.extend(rb2.iter().rev().map(|&x| if x < 4 { 3 - x } else { 4 }));

                let h1_f = map_oriented_to_tips(&rb1, &mut smins);
                let h1_r = map_oriented_to_tips(&rc1, &mut smins);
                let h2_f = map_oriented_to_tips(&rb2, &mut smins);
                let h2_r = map_oriented_to_tips(&rc2, &mut smins);

                if !h1_f.is_empty() && !h2_f.is_empty() {
                    let best1 = *h1_f.iter().max_by_key(|x| (x.1, usize::MAX - x.2)).unwrap();
                    let best2 = *h2_f.iter().max_by_key(|x| (x.1, usize::MAX - x.2)).unwrap();
                    if (best1.0 >> 1) != (best2.0 >> 1) {
                        let key = if best1.0 < best2.0 { (best1.0, best2.0) } else { (best2.0, best1.0) };
                        *pe_lk.entry(key).or_insert(0) += 1;
                    }
                }

                for (read_seq, hf, hr, mate_f, mate_r) in [
                    (&rb1, &h1_f, &h1_r, &h2_f, &h2_r),
                    (&rb2, &h2_f, &h2_r, &h1_f, &h1_r),
                ] {
                    let rlen = read_seq.len();
                    for &(ce, ovl, _mm, _r_lo, r_hi, d3) in hf {
                        if ovl >= 45 && d3 <= 3 && rlen > r_hi + 25 {
                            let tail = &read_seq[r_hi..];
                            if !tail.iter().any(|&x| x >= 4) {
                                ovhs.push((ce, tail.to_vec()));
                            }
                        }
                    }
                    for &(ce_a, ovl_a, mm_a, _ra_lo, ra_hi, d3_a) in hf {
                        if d3_a > 4 {
                            continue;
                        }
                        for &(ce_b, ovl_b, mm_b, rb_lo_rc, rb_hi_rc, d3_b) in hr {
                            if d3_b > 4 || (ce_a >> 1) == (ce_b >> 1) {
                                continue;
                            }
                            let b_start_in_r = rlen - rb_hi_rc;
                            let b_end_in_r = rlen - rb_lo_rc;
                            if b_end_in_r <= ra_hi || b_start_in_r < 20 {
                                continue;
                            }
                            let gap = (b_start_in_r as i32) - (ra_hi as i32);
                            if gap < -120 || gap > 220 {
                                continue;
                            }
                            if gap > 0 && read_seq[ra_hi..b_start_in_r].iter().any(|&x| x >= 4) {
                                continue;
                            }
                            let conc = mate_f.iter().any(|x| x.0 == ce_b)
                                || mate_r.iter().any(|x| x.0 == ce_a)
                                || mate_f.iter().any(|x| (x.0 >> 1) == (ce_a >> 1) || (x.0 >> 1) == (ce_b >> 1))
                                || mate_r.iter().any(|x| (x.0 >> 1) == (ce_a >> 1) || (x.0 >> 1) == (ce_b >> 1));

                            let (ca, cb, g_out, bseq, oa, ob, ma, mb) = if ce_a < ce_b {
                                let bs = if gap > 0 { read_seq[ra_hi..b_start_in_r].to_vec() } else { Vec::new() };
                                (ce_a, ce_b, gap, bs, ovl_a as u16, ovl_b as u16, mm_a as u8, mm_b as u8)
                            } else {
                                let bs = if gap > 0 { rc_seq(&read_seq[ra_hi..b_start_in_r]) } else { Vec::new() };
                                (ce_b, ce_a, gap, bs, ovl_b as u16, ovl_a as u16, mm_b as u8, mm_a as u8)
                            };
                            votes.push(DirectBridgeVote {
                                ce_a: ca,
                                ce_b: cb,
                                gap: g_out,
                                bridge_seq: bseq,
                                ovl_a: oa,
                                ovl_b: ob,
                                mm_a: ma,
                                mm_b: mb,
                                concordant_mate: conc,
                            });
                        }
                    }
                }
            }
        },
    );

    let mut all_votes: HashMap<(u32, u32), Vec<DirectBridgeVote>> = HashMap::new();
    let mut res_pe_map: HashMap<(u32, u32), u32> = HashMap::new();
    let mut ce_ovhs: HashMap<u32, Vec<Vec<u8>>> = HashMap::new();
    for (vs, plk, ovs) in scan_parts {
        for v in vs {
            all_votes.entry((v.ce_a, v.ce_b)).or_default().push(v);
        }
        for (k, c) in plk {
            *res_pe_map.entry(k).or_insert(0) += c;
        }
        for (ce, seq) in ovs {
            let entry = ce_ovhs.entry(ce).or_default();
            if entry.len() < 12 {
                entry.push(seq);
            }
        }
    }
    for v in ce_ovhs.values_mut() {
        v.sort();
    }

    let mut res_pe_adj: Vec<Vec<(u32, usize)>> = vec![Vec::new(); 2 * n];
    for (&(a, b), &c) in &res_pe_map {
        res_pe_adj[a as usize].push((c, b as usize));
        res_pe_adj[b as usize].push((c, a as usize));
    }
    for v in &mut res_pe_adj {
        v.sort_by(|x, y| y.0.cmp(&x.0).then(x.1.cmp(&y.1)));
    }

    let lut = TnfLut::new();
    let tnfs: Vec<Option<[f32; 136]>> = contigs
        .iter()
        .map(|c| if c.seq.len() >= opts.min_tnf_len { lut.compute_norm(&c.seq) } else { None })
        .collect();

    let mut matched: Vec<Option<(usize, ResJoinSpec)>> = vec![None; 2 * n];
    let lock_pair = |a: usize, b: usize, spec: ResJoinSpec, matched: &mut Vec<Option<(usize, ResJoinSpec)>>| {
        if matched[a].is_some() || matched[b].is_some() {
            return;
        }
        let rev_spec = match &spec {
            ResJoinSpec::Overlap { ov } => ResJoinSpec::Overlap { ov: *ov },
            ResJoinSpec::Bridge { seq } => ResJoinSpec::Bridge { seq: rc_seq(seq) },
        };
        matched[a] = Some((b, spec));
        matched[b] = Some((a, rev_spec));
    };

    // PASS R1: Direct Single-Read Error/SNP-Tolerant Bridges
    let mut r1_partners: Vec<Vec<usize>> = vec![Vec::new(); 2 * n];
    let mut r1_keys: Vec<(u32, u32)> = all_votes.keys().copied().collect();
    r1_keys.sort_unstable();
    for &(a, b) in &r1_keys {
        r1_partners[a as usize].push(b as usize);
        r1_partners[b as usize].push(a as usize);
    }

    for &(a_u, b_u) in &r1_keys {
        let (a, b) = (a_u as usize, b_u as usize);
        if matched[a].is_some() || matched[b].is_some() {
            continue;
        }
        if r1_partners[a].len() != 1 || r1_partners[b].len() != 1 {
            continue;
        }
        let (ca, cb) = (a >> 1, b >> 1);
        if contigs[ca].is_circ || contigs[cb].is_circ {
            continue;
        }
        if !depth_ok(contigs[ca].cov, contigs[cb].cov, opts.max_depth_ratio) {
            continue;
        }
        if tnf_cosine(tnfs[ca].as_ref(), tnfs[cb].as_ref()) < opts.min_tnf_cos {
            continue;
        }
        let this_pe = res_pe_map.get(&(a_u, b_u)).copied().unwrap_or(0);
        let max_other_a = res_pe_adj[a].iter().filter(|&&(_, o)| o != b).map(|&(c, _)| c).max().unwrap_or(0);
        let max_other_b = res_pe_adj[b].iter().filter(|&&(_, o)| o != a).map(|&(c, _)| c).max().unwrap_or(0);
        if max_other_a > this_pe.max(1) || max_other_b > this_pe.max(1) {
            continue;
        }

        let vs = &all_votes[&(a_u, b_u)];
        let mut gap_cnt: HashMap<i32, usize> = HashMap::new();
        for v in vs {
            *gap_cnt.entry(v.gap).or_insert(0) += 1;
        }
        let (&best_gap, _) = gap_cnt.iter().max_by_key(|&(&g, &c)| (c, -g)).unwrap();
        let agreeing: Vec<&DirectBridgeVote> = vs.iter().filter(|v| (v.gap - best_gap).abs() <= 1).collect();
        if agreeing.len() * 5 < vs.len() * 4 {
            continue;
        }

        let strong_single = agreeing.len() == 1 && {
            let v = agreeing[0];
            let hi_a = v.ovl_a >= 45 && (v.mm_a as usize) * 100 <= (v.ovl_a as usize) * 4;
            let hi_b = v.ovl_b >= 45 && (v.mm_b as usize) * 100 <= (v.ovl_b as usize) * 4;
            let pe_ok = v.concordant_mate || (this_pe >= 1 && max_other_a == 0 && max_other_b == 0);
            hi_a && hi_b && pe_ok
        };
        if agreeing.len() < 2 && !strong_single {
            continue;
        }

        let spec = if best_gap <= 0 {
            let ov = (-best_gap) as usize;
            if ov > contigs[ca].seq.len().min(contigs[cb].seq.len()) {
                continue;
            }
            ResJoinSpec::Overlap { ov }
        } else {
            let exact_g: Vec<Vec<u8>> = agreeing
                .iter()
                .filter(|v| v.gap == best_gap && v.bridge_seq.len() == best_gap as usize)
                .map(|v| v.bridge_seq.clone())
                .collect();
            if exact_g.is_empty() {
                continue;
            }
            let seq = if exact_g.len() == 1 {
                if exact_g[0].iter().any(|&x| x >= 4) {
                    continue;
                }
                exact_g[0].clone()
            } else {
                let gl = best_gap as usize;
                let mut cseq = Vec::with_capacity(gl);
                let mut agree = 0usize;
                let mut tot_b = 0usize;
                for pos in 0..gl {
                    let mut cnt = [0u32; 4];
                    for s in &exact_g {
                        if s[pos] < 4 {
                            cnt[s[pos] as usize] += 1;
                        }
                    }
                    let (mut bb, mut bc) = (0u8, 0u32);
                    let mut sumc = 0u32;
                    for base in 0..4u8 {
                        sumc += cnt[base as usize];
                        if cnt[base as usize] > bc {
                            bc = cnt[base as usize];
                            bb = base;
                        }
                    }
                    agree += bc as usize;
                    tot_b += sumc as usize;
                    cseq.push(bb);
                }
                if tot_b >= 10 && agree * 100 < tot_b * 92 {
                    continue;
                }
                cseq
            };
            ResJoinSpec::Bridge { seq }
        };

        lock_pair(a, b, spec, &mut matched);
        stats.joins_r1_direct += 1;
    }

    // PASS R2: Mutual-Exclusive Residual PE + 2-Read Overhang String-Graph Bridges
    let oriented_seq = |ce: usize, is_left_side: bool| -> Vec<u8> {
        let c = &contigs[ce >> 1];
        let side = ce & 1;
        let need_rc = if is_left_side { side == 0 } else { side == 1 };
        if need_rc { rc_seq(&c.seq) } else { c.seq.clone() }
    };

    for a in 0..(2 * n) {
        if matched[a].is_some() || res_pe_adj[a].len() != 1 {
            continue;
        }
        let (pe_cnt, b) = res_pe_adj[a][0];
        if a > b || matched[b].is_some() || pe_cnt < 1 || res_pe_adj[b].len() != 1 || res_pe_adj[b][0].1 != a {
            continue;
        }
        let (ca, cb) = (a >> 1, b >> 1);
        if contigs[ca].is_circ || contigs[cb].is_circ {
            continue;
        }
        if !depth_ok(contigs[ca].cov, contigs[cb].cov, opts.max_depth_ratio) {
            continue;
        }
        if tnf_cosine(tnfs[ca].as_ref(), tnfs[cb].as_ref()) < opts.min_tnf_cos {
            continue;
        }

        let ovh_a = ce_ovhs.get(&(a as u32)).and_then(|v| consensus_overhang(v));
        let ovh_b = ce_ovhs.get(&(b as u32)).and_then(|v| consensus_overhang(v));
        if ovh_a.is_none() && ovh_b.is_none() {
            let sl = oriented_seq(a, true);
            let sr = oriented_seq(b, false);
            if let Some(ov) = find_fuzzy_overlap(&sl, &sr, 120) {
                if ov >= 36 {
                    lock_pair(a, b, ResJoinSpec::Overlap { ov }, &mut matched);
                    stats.joins_r2_overhang += 1;
                }
            }
            continue;
        }

        let sl = oriented_seq(a, true);
        let sr = oriented_seq(b, false);
        let tail_l = &sl[sl.len().saturating_sub(140)..];
        let head_r = &sr[..sr.len().min(140)];
        let oa = ovh_a.as_deref().unwrap_or(&[]);
        let ob_rc = ovh_b.as_deref().map(rc_seq).unwrap_or_default();

        let mut ext_l = Vec::with_capacity(tail_l.len() + oa.len());
        ext_l.extend_from_slice(tail_l);
        ext_l.extend_from_slice(oa);

        let mut ext_r = Vec::with_capacity(ob_rc.len() + head_r.len());
        ext_r.extend_from_slice(&ob_rc);
        ext_r.extend_from_slice(head_r);

        if let Some(ov) = find_fuzzy_overlap(&ext_l, &ext_r, ext_l.len().min(ext_r.len())) {
            let tl = tail_l.len();
            let hr = head_r.len();
            let combined_len = ext_l.len() + ext_r.len() - ov;
            if combined_len < tl + hr {
                let net_ov = (tl + hr) - combined_len;
                if net_ov <= sl.len().min(sr.len()) {
                    lock_pair(a, b, ResJoinSpec::Overlap { ov: net_ov }, &mut matched);
                    stats.joins_r2_overhang += 1;
                }
            } else {
                let bridge_len = combined_len - (tl + hr);
                if bridge_len <= 420 {
                    let mut full = Vec::with_capacity(combined_len);
                    full.extend_from_slice(&ext_l);
                    full.extend_from_slice(&ext_r[ov..]);
                    let mid = full[tl..tl + bridge_len].to_vec();
                    if !mid.iter().any(|&x| x >= 4) {
                        lock_pair(a, b, ResJoinSpec::Bridge { seq: mid }, &mut matched);
                        stats.joins_r2_overhang += 1;
                    }
                }
            }
        }
    }

    if stats.joins_r1_direct + stats.joins_r2_overhang == 0 {
        eprintln!(
            "[residual-asm] peeled {}/{} pairs ({:.1}%), res={}, tips={}, joins=0 ({:.2}s)",
            stats.peeled_pairs,
            stats.total_pairs,
            100.0 * stats.peeled_pairs as f64 / stats.total_pairs.max(1) as f64,
            stats.residual_pairs,
            stats.indexed_tips,
            t0.elapsed().as_secs_f64()
        );
        return (contigs.to_vec(), stats);
    }

    let mut visited = vec![false; n];
    let mut out_contigs: Vec<PeContig> = Vec::with_capacity(n);

    let build_chain = |start_c: usize, start_exit_side: usize, visited: &mut Vec<bool>| -> PeContig {
        let rc_first = start_exit_side == 0;
        let mut acc_seq = if rc_first { rc_seq(&contigs[start_c].seq) } else { contigs[start_c].seq.clone() };
        let mut acc_nodes: Vec<(u32, bool)> = if rc_first {
            contigs[start_c].nodes.iter().rev().map(|&(u, r)| (u, !r)).collect()
        } else {
            contigs[start_c].nodes.clone()
        };
        let mut acc_ovls: Vec<u32> = if rc_first {
            contigs[start_c].ovls.iter().rev().copied().collect()
        } else {
            contigs[start_c].ovls.clone()
        };
        let mut cov_num = contigs[start_c].cov * (contigs[start_c].seq.len() as f64);
        let mut cov_den = contigs[start_c].seq.len() as f64;
        let mut best_meta = contigs[start_c].meta_idx;
        let mut best_len = contigs[start_c].seq.len();

        visited[start_c] = true;
        let mut cur_c = start_c;
        let mut cur_exit_side = start_exit_side;

        loop {
            let cur_ce = 2 * cur_c + cur_exit_side;
            let Some((next_ce, ref spec)) = matched[cur_ce] else {
                break;
            };
            let next_c = next_ce >> 1;
            let next_enter_side = next_ce & 1;
            if visited[next_c] {
                break;
            }
            visited[next_c] = true;

            let rc_next = next_enter_side == 1;
            let next_seq = if rc_next { rc_seq(&contigs[next_c].seq) } else { contigs[next_c].seq.clone() };
            let next_nodes: Vec<(u32, bool)> = if rc_next {
                contigs[next_c].nodes.iter().rev().map(|&(u, r)| (u, !r)).collect()
            } else {
                contigs[next_c].nodes.clone()
            };
            let next_ovls: Vec<u32> = if rc_next {
                contigs[next_c].ovls.iter().rev().copied().collect()
            } else {
                contigs[next_c].ovls.clone()
            };

            match spec {
                ResJoinSpec::Overlap { ov } => {
                    let skip = (*ov).min(next_seq.len());
                    acc_seq.extend_from_slice(&next_seq[skip..]);
                    acc_nodes.extend_from_slice(&next_nodes);
                    acc_ovls.push(*ov as u32);
                    acc_ovls.extend_from_slice(&next_ovls);
                }
                ResJoinSpec::Bridge { seq } => {
                    acc_seq.extend_from_slice(seq);
                    acc_seq.extend_from_slice(&next_seq);
                    acc_nodes.extend_from_slice(&next_nodes);
                    acc_ovls.push(0);
                    acc_ovls.extend_from_slice(&next_ovls);
                }
            }

            cov_num += contigs[next_c].cov * (contigs[next_c].seq.len() as f64);
            cov_den += contigs[next_c].seq.len() as f64;
            if contigs[next_c].seq.len() > best_len {
                best_len = contigs[next_c].seq.len();
                best_meta = contigs[next_c].meta_idx;
            }
            cur_c = next_c;
            cur_exit_side = 1 - next_enter_side;
        }

        PeContig {
            name: contigs[best_meta].name.clone(),
            seq: acc_seq,
            nodes: acc_nodes,
            ovls: acc_ovls,
            cov: cov_num / cov_den.max(1.0),
            is_circ: contigs[start_c].is_circ,
            meta_idx: best_meta,
        }
    };

    for ci in 0..n {
        if visited[ci] {
            continue;
        }
        let m0 = matched[2 * ci].is_some();
        let m1 = matched[2 * ci + 1].is_some();
        if m0 ^ m1 {
            let exit_side = if m1 { 1 } else { 0 };
            out_contigs.push(build_chain(ci, exit_side, &mut visited));
        }
    }
    for ci in 0..n {
        if !visited[ci] {
            if matched[2 * ci].is_none() && matched[2 * ci + 1].is_none() {
                visited[ci] = true;
                out_contigs.push(contigs[ci].clone());
            } else {
                out_contigs.push(build_chain(ci, 1, &mut visited));
            }
        }
    }

    stats.output_contigs = out_contigs.len();
    eprintln!(
        "[residual-asm] peeled {}/{} pairs ({:.1}%), res={}, tips={}, ctgs {}->{} joins={} (r1_direct={} r2_ovh={}) ({:.2}s)",
        stats.peeled_pairs,
        stats.total_pairs,
        100.0 * stats.peeled_pairs as f64 / stats.total_pairs.max(1) as f64,
        stats.residual_pairs,
        stats.indexed_tips,
        stats.input_contigs,
        stats.output_contigs,
        stats.joins_r1_direct + stats.joins_r2_overhang,
        stats.joins_r1_direct,
        stats.joins_r2_overhang,
        t0.elapsed().as_secs_f64()
    );
    (out_contigs, stats)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_dna(seed: u64, len: usize) -> Vec<u8> {
        let mut x = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut s = Vec::with_capacity(len);
        for _ in 0..len {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            s.push((x & 3) as u8);
        }
        s
    }

    fn pack_reads(pairs: &[(Vec<u8>, Vec<u8>)]) -> Reads {
        let mut seq: Vec<u64> = Vec::new();
        let mut off: Vec<u64> = Vec::new();
        let mut lens: Vec<u16> = Vec::new();
        let mut pair_sample: Vec<u16> = Vec::new();
        let mut cur_base = 0usize;
        for (r1, r2) in pairs {
            pair_sample.push(0);
            for r in [r1, r2] {
                off.push(cur_base as u64);
                lens.push(r.len() as u16);
                for &b in r {
                    let w = cur_base >> 5;
                    let sh = 2 * (cur_base & 31);
                    if w >= seq.len() {
                        seq.resize(w + 1, 0);
                    }
                    seq[w] |= ((b & 3) as u64) << sh;
                    cur_base += 1;
                }
            }
        }
        Reads {
            seq,
            q2: Vec::new(),
            off,
            lens,
            nmask: Vec::new(),
            has_n: false,
            pair_sample,
            nsamples: 1,
            read_len: pairs.first().map(|p| p.0.len()).unwrap_or(150),
            nbases: cur_base,
            active_pair: Vec::new(), retired_read: Vec::new(), q2_file: None, q2_words: 0,
        }
    }

    #[test]
    fn test_spaced_seed_minimizers_detect_2mm_in_45bp() {
        let a = mk_dna(101, 45);
        let mut ma = Vec::new();
        let mut mb = Vec::new();
        collect_spaced_minimizers(&a, &mut ma);
        let mut hit_cnt = 0usize;
        let mut tot_cnt = 0usize;
        for p1 in (0..45).step_by(5) {
            for p2 in (p1 + 1..45).step_by(7) {
                let mut b = a.clone();
                b[p1] = (b[p1] + 1) & 3;
                b[p2] = (b[p2] + 2) & 3;
                collect_spaced_minimizers(&b, &mut mb);
                tot_cnt += 1;
                if ma.iter().any(|&(ha, _)| mb.iter().any(|&(hb, _)| ha == hb)) {
                    hit_cnt += 1;
                }
            }
        }
        assert!(hit_cnt * 100 >= tot_cnt * 95, "spaced-seed minimizers sensitivity {}/{} too low!", hit_cnt, tot_cnt);
    }

    #[test]
    fn test_peel_and_r1_r2_error_tolerant_bridges() {
        let ab_seq = mk_dna(202, 4000);
        let g1 = mk_dna(303, 1030);
        let c_a = g1[..500].to_vec();
        let c_b = g1[530..].to_vec();
        let mut r_bridge = g1[440..590].to_vec();
        r_bridge[20] = (r_bridge[20] + 1) & 3;
        r_bridge[120] = (r_bridge[120] + 2) & 3;
        let r_bridge_mate = rc_seq(&g1[750..900]);

        let g2 = mk_dna(404, 1120);
        let c_c = g2[..500].to_vec();
        let c_d = g2[620..].to_vec();
        let mut r_ovh_c = g2[440..590].to_vec();
        r_ovh_c[100] = (r_ovh_c[100] + 1) & 3;
        let r_ovh_c_mate = rc_seq(&g2[650..800]);
        let r_ovh_d = rc_seq(&g2[546..696]);
        let r_ovh_d_mate = g2[300..450].to_vec();

        let mut pairs = Vec::new();
        for k in 0..10 {
            let st = 400 + k * 250;
            pairs.push((ab_seq[st..st + 150].to_vec(), rc_seq(&ab_seq[st + 200..st + 350])));
        }
        pairs.push((r_bridge, r_bridge_mate));
        pairs.push((r_ovh_c, r_ovh_c_mate));
        pairs.push((r_ovh_d_mate, r_ovh_d));

        let reads = pack_reads(&pairs);
        let mk_c = |idx: usize, seq: Vec<u8>, cov: f64| PeContig {
            name: format!("c{}", idx),
            seq,
            nodes: vec![(idx as u32, false)],
            ovls: Vec::new(),
            cov,
            is_circ: false,
            meta_idx: idx,
        };
        let ctgs = vec![
            mk_c(0, ab_seq, 20.0),
            mk_c(1, c_a, 3.0),
            mk_c(2, c_b, 3.2),
            mk_c(3, c_c, 3.1),
            mk_c(4, c_d, 2.9),
        ];
        let gfa_adj = vec![Vec::new(); 10];
        let (out, st) = resolve_residual_string_bridges(&ctgs, &gfa_adj, &reads, &ResidualAsmOpts::default(), 2);
        assert_eq!(st.peeled_pairs, 10, "all 10 abundant interior pairs must be peeled!");
        assert_eq!(st.residual_pairs, 3, "exact 3 residual pairs must remain!");
        assert_eq!(st.joins_r1_direct, 1, "R1 must bridge A->B across 2 SNPs/errors!");
        assert_eq!(st.joins_r2_overhang, 1, "R2 must bridge C->D across 2-read 1-SNP overhang!");
        assert_eq!(out.len(), 3, "5 contigs -> 3 contigs (abundant + AB + CD)");
        assert!(out.iter().any(|c| c.seq.len() == g1.len()), "AB bridged to exact 1,030 bp");
        assert!(out.iter().any(|c| c.seq.len() == g2.len()), "CD bridged to exact 1,120 bp");
        assert!(out.iter().all(|c| !c.seq.contains(&4)), "ZERO Ns allowed!");
    }
}
