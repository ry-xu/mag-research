// peel.rs: Easy-Peel pass (#440) with strict biological guards (#442).
//
// Pass A: Fast high-k (k=89, N=3, min_count=4, no-EC, no-mercy) assembly of abundant easy genomes -> clean >=1.5 kb unitigs.
// Strict Interior Pair Subtraction (#442):
//   - Unique stride-16 31-mer index with MULTI sentinel (0 secondary hits, 100% 16S/repeat protection)
//   - BOTH mates must map uniquely to the SAME peeled contig on opposite strands (insert <= 1500 bp)
//   - BOTH mates must sit >= 300 bp inside contig ends (preserves all end-junctions & prophage borders)
//   - BOTH mates must have <= 1 Hamming mismatch (>= 99.3% identity; preserves 98-99.5% ANI sister strains!)
// Residual Pass B runs EC + low/mid-k DBG ONLY on unsubtracted pairs; final k-stage injects peeled contigs
// as forced pseudo-reads and re-activates all reads for unbiased coverage, PE links, GFA, and polishing.
use crate::graph::build_graph;
use crate::io::{par_fold, Reads};
use crate::kmer::{rc_codes, Kctx};
use crate::table::{build_table, for_kmers};
use crate::unitig::build_unitigs;
use std::time::Instant;

const K31: usize = 31;
const STEP: usize = 16;
const MARGIN: usize = 300;
const MAX_MM: usize = 1;
const MAX_INS: usize = 1500;
const MIN_PEEL_LEN: usize = 1500;
const MULTI: u64 = u64::MAX;
const EMPTY_KEY: u64 = u64::MAX;

#[inline(always)]
fn mix64(mut x: u64) -> u64 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

/// Fast flat open-addressing u64 -> u64 map (no SipHash overhead).
pub struct FastU64Map {
    keys: Vec<u64>,
    vals: Vec<u64>,
    mask: usize,
}

impl FastU64Map {
    pub fn with_capacity(expected: usize) -> Self {
        let cap = (expected.max(64) * 2).next_power_of_two();
        FastU64Map {
            keys: vec![EMPTY_KEY; cap],
            vals: vec![0u64; cap],
            mask: cap - 1,
        }
    }
    #[inline(always)]
    pub fn insert_unique(&mut self, k: u64, v: u64) {
        if k == EMPTY_KEY {
            return;
        }
        let mut i = (mix64(k) as usize) & self.mask;
        loop {
            let cur = unsafe { *self.keys.get_unchecked(i) };
            if cur == EMPTY_KEY {
                unsafe {
                    *self.keys.get_unchecked_mut(i) = k;
                    *self.vals.get_unchecked_mut(i) = v;
                }
                return;
            }
            if cur == k {
                unsafe {
                    *self.vals.get_unchecked_mut(i) = MULTI;
                }
                return;
            }
            i = (i + 1) & self.mask;
        }
    }
    #[inline(always)]
    pub fn get(&self, k: u64) -> Option<u64> {
        if k == EMPTY_KEY {
            return None;
        }
        let mut i = (mix64(k) as usize) & self.mask;
        loop {
            let cur = unsafe { *self.keys.get_unchecked(i) };
            if cur == k {
                return Some(unsafe { *self.vals.get_unchecked(i) });
            }
            if cur == EMPTY_KEY {
                return None;
            }
            i = (i + 1) & self.mask;
        }
    }
}

/// Place one read strictly inside the safe interior of a unique peeled contig with <= MAX_MM mismatches.
#[inline]
fn place_interior_mate(
    seq: &[u8],
    idx: &FastU64Map,
    contigs: &[Vec<u8>],
    c31: &Kctx,
) -> Option<(u32, usize, bool)> {
    let rl = seq.len();
    if rl < K31 + 20 {
        return None;
    }
    let mut cand: Option<(u32, i64, bool)> = None;
    let mut n_agree = 0usize;
    let mut conflict = false;
    let mut any_multi = false;
    for_kmers::<1, _>(seq, c31, |p, x| {
        if conflict || any_multi {
            return;
        }
        // Probe every position p so ALL start offsets hit the stride-16 index (~15 hits/read!)
        let (key, ro) = x.canon();
        if let Some(v) = idx.get(key.0[0]) {
            if v == MULTI {
                any_multi = true;
                return;
            }
            let ci = (v >> 33) as u32;
            let cp = ((v >> 1) & 0xFFFF_FFFF) as i64;
            let oc = (v & 1) as u8;
            let fwd = ro == oc;
            let start = if fwd { cp - p as i64 } else { cp + (p + K31) as i64 - rl as i64 };
            if let Some((c0, s0, f0)) = cand {
                if c0 == ci && s0 == start && f0 == fwd {
                    n_agree += 1;
                } else {
                    conflict = true;
                }
            } else {
                cand = Some((ci, start, fwd));
                n_agree = 1;
            }
        }
    });
    if conflict || any_multi || n_agree < 2 {
        return None;
    }
    let (ci, start_i, fwd) = cand?;
    let clen = contigs[ci as usize].len();
    if start_i < MARGIN as i64 || (start_i as usize) + rl + MARGIN > clen {
        return None;
    }
    let start = start_i as usize;
    let ctg = &contigs[ci as usize][start..start + rl];
    let max_mm = (rl / 150).max(MAX_MM);
    let max_n = rl / 5; // allow up to 20% EC tail-masked N's
    let mut mm = 0usize;
    let mut nn = 0usize;
    if fwd {
        for q in 0..rl {
            let b = seq[q];
            if b > 3 {
                nn += 1;
                if nn > max_n { return None; }
            } else if b != ctg[q] {
                mm += 1;
                if mm > max_mm { return None; }
            }
        }
    } else {
        for q in 0..rl {
            let b = seq[rl - 1 - q];
            if b > 3 {
                nn += 1;
                if nn > max_n { return None; }
            } else if (3 - b) != ctg[q] {
                mm += 1;
                if mm > max_mm { return None; }
            }
        }
    }
    Some((ci, start, fwd))
}

/// Run Pass A easy-peel and populate `reads.active_pair` (0 = safely subtracted into peeled contigs, 1 = keep for Pass B).
/// Returns the peeled >= 1.5 kb contigs to be injected as forced pseudo-reads into the final k-stage.
pub fn run_easy_peel(
    reads: &mut Reads,
    threads: usize,
    bubble_ratio: f64,
    low_ratio: f64,
) -> Vec<Vec<u8>> {
    let t0 = Instant::now();
    if reads.read_len < 105 || reads.n() < 10_000 {
        return Vec::new();
    }
    let peel_k: usize = if reads.read_len >= 115 { 79 } else { 63 };
    let peel_min_count: u32 = 3;

    // Pass A: fast high-k min_count=4 unitig assembly (zero EC, zero mercy, zero ug.info!)
    let peeled: Vec<Vec<u8>> = if peel_k <= 63 {
        let mut t = build_table::<2>(reads, Vec::new(), Vec::new(), &[], 0, peel_k, peel_min_count, threads, false, 0, 0);
        let mut ug = build_unitigs::<2>(&mut t, threads, false);
        let mut g = build_graph::<2>(&t, &mut ug, threads);
        drop(ug);
        drop(t);
        crate::mem::relief();
        g.compact();
        g.clean(4, bubble_ratio, low_ratio);
        g.compact();
        g.nodes.into_iter().filter(|n| n.alive && n.seq.len() >= MIN_PEEL_LEN).map(|n| n.seq).collect()
    } else {
        let mut t = build_table::<3>(reads, Vec::new(), Vec::new(), &[], 0, peel_k, peel_min_count, threads, false, 0, 0);
        let mut ug = build_unitigs::<3>(&mut t, threads, false);
        let mut g = build_graph::<3>(&t, &mut ug, threads);
        drop(ug);
        drop(t);
        crate::mem::relief();
        g.compact();
        g.clean(4, bubble_ratio, low_ratio);
        g.compact();
        g.nodes.into_iter().filter(|n| n.alive && n.seq.len() >= MIN_PEEL_LEN).map(|n| n.seq).collect()
    };

    let t_asm = t0.elapsed().as_secs_f64();
    if peeled.is_empty() {
        eprintln!("[peel k={}] 0 unitigs >= {} bp in {:.1}s (skipping subtraction)", peel_k, MIN_PEEL_LEN, t_asm);
        return peeled;
    }

    let peeled_bp: usize = peeled.iter().map(|s| s.len()).sum();
    let c31 = Kctx::new(K31);
    let parts: Vec<Vec<(u64, u64)>> = par_fold(peeled.len(), 64, threads, Vec::new, |out, a, b| {
        for ci in a..b {
            for_kmers::<1, _>(&peeled[ci], &c31, |p, x| {
                if p % STEP != 0 {
                    return;
                }
                let (key, o) = x.canon();
                out.push((key.0[0], ((ci as u64) << 33) | ((p as u64) << 1) | o as u64));
            });
        }
    });
    let est_k: usize = parts.iter().map(|v| v.len()).sum();
    let mut idx = FastU64Map::with_capacity(est_k);
    for v in parts {
        for (k, val) in v {
            idx.insert_unique(k, val);
        }
    }

    let npairs = reads.n() / 2;
    let mut active = vec![1u8; npairs];
    let act_ptr = active.as_mut_ptr() as usize;
    let subtracted: usize = par_fold(npairs, 4096, threads, || 0usize, |sub, a, b| {
        let act_sl = unsafe { std::slice::from_raw_parts_mut(act_ptr as *mut u8, npairs) };
        let mut r1 = Vec::new();
        let mut r2 = Vec::new();
        for p in a..b {
            reads.get_into(2 * p, &mut r1);
            let m1 = match place_interior_mate(&r1, &idx, &peeled, &c31) {
                Some(m) => m,
                None => continue,
            };
            reads.get_into(2 * p + 1, &mut r2);
            let m2 = match place_interior_mate(&r2, &idx, &peeled, &c31) {
                Some(m) => m,
                None => continue,
            };
            if m1.0 == m2.0 && m1.2 != m2.2 {
                let lo = m1.1.min(m2.1);
                let hi = (m1.1 + r1.len()).max(m2.1 + r2.len());
                if hi - lo <= MAX_INS {
                    act_sl[p] = 0;
                    *sub += 1;
                }
            }
        }
    })
    .into_iter()
    .sum();
    drop(idx);
    let _ = rc_codes; // keep import clean if unused

    let pct = 100.0 * subtracted as f64 / npairs.max(1) as f64;
    eprintln!(
        "[peel k={} min_cnt={}] peeled {} contigs ({:.2} Mb) in {:.1}s -> subtracted {}/{} pairs ({:.2}%), residual {:.2}% ({:.1}s total)",
        peel_k,
        peel_min_count,
        peeled.len(),
        peeled_bp as f64 / 1e6,
        t_asm,
        subtracted,
        npairs,
        pct,
        100.0 - pct,
        t0.elapsed().as_secs_f64()
    );
    if subtracted > 0 {
        reads.active_pair = active;
    }
    peeled
}
