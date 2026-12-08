// m0_mapper.rs: Pure std-only Rust 95%-id Minimizer Seed-and-Extend + Banded Indel + minimap2-style Soft-Clip
// Fragment & Base-Depth Mapper for M0 Graph Emission (#480 / #487).
//
// Maps raw uncorrected reads onto assembled contigs (exact bm-cov semantics: min_id=0.95, edge_trim=75,
// concordant PE fragment counting f_{c,s}, banded 1-6 bp indel rescue, minimap2 A=+2/B=-8/end_bonus=10 soft-clip)
// AND projects every aligned read/fragment interval back onto the unitig graph's P-line coordinates so BOTH:
//   - contigs_m0.cov.tsv (and P-line aggregated unitig_prof.tsv) pass the #588 bm-cov parity gate on tiny/jin-ms8/lonar!
//   - unitig_prof.tsv carries physical fragment counts f_{u,s}, eff_frag_len, and per-sample PE links for M1 NB2!
// Runs strictly AFTER contigs.fa is finalized -> 100.000% byte-identical contigs vs rasm-5.2-48c4fab!
use crate::graph::Graph;
use crate::io::{par_fold, par_sort_by, FxHashMap, Reads};
use crate::paths::{entry_end, exit_end, lkey, GAP};
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::Instant;

const K_SEED: usize = 19;
const MAX_OCC: usize = 128;
const MAX_INSERT: i32 = 1500;
const SEED_MASK: u64 = (1u64 << (2 * K_SEED)) - 1;
const TOP_SHIFT: u32 = (2 * (K_SEED - 1)) as u32;
const EMPTY_KEY: u64 = u64::MAX;

#[inline(always)]
fn mix64(mut x: u64) -> u64 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

/// FNV-1a over a read's 2-bit base codes (and its length), mixed: an order-free identity for a read.
#[inline]
fn seq_hash(s: &[u8]) -> u64 {
    let mut h = 0xCBF2_9CE4_8422_2325u64 ^ s.len() as u64;
    for &b in s {
        h = (h ^ b as u64).wrapping_mul(0x0000_0100_0000_01B3);
    }
    mix64(h)
}

fn extract_minimizers(seq: &[u8], w_min: usize, out: &mut Vec<(u64, u32, u8)>, _km_buf: &mut Vec<(u64, u64, u32, u8)>) {
    out.clear();
    let n = seq.len();
    if n < K_SEED {
        return;
    }
    let mut fw = 0u64;
    let mut rc = 0u64;
    let mut valid = 0usize;
    let mut k_idx = 0usize;
    let mut dq: [(u64, u64, u32, u8, usize); 32] = [(0, 0, 0, 0, 0); 32];
    let mut head = 0usize;
    let mut tail = 0usize;
    let mut last_kidx = usize::MAX;
    for (i, &b) in seq.iter().enumerate() {
        if b > 3 {
            valid = 0;
            fw = 0;
            rc = 0;
            continue;
        }
        let bu = b as u64;
        fw = ((fw << 2) | bu) & SEED_MASK;
        rc = (rc >> 2) | ((3 - bu) << TOP_SHIFT);
        valid += 1;
        if valid >= K_SEED {
            let p = (i + 1 - K_SEED) as u32;
            let (canon, o) = if fw <= rc { (fw, 0u8) } else { (rc, 1u8) };
            let hi = mix64(canon);
            while head < tail && dq[(tail - 1) & 31].0 > hi {
                tail -= 1;
            }
            dq[tail & 31] = (hi, canon, p, o, k_idx);
            tail += 1;
            if k_idx + 1 >= w_min {
                let w_start = k_idx + 1 - w_min;
                while head < tail && dq[head & 31].4 < w_start {
                    head += 1;
                }
                let best = dq[head & 31];
                if best.4 != last_kidx {
                    out.push((best.1, best.2, best.3));
                    last_kidx = best.4;
                }
            }
            k_idx += 1;
        }
    }
    if k_idx > 0 && k_idx < w_min && head < tail {
        let best = dq[head & 31];
        out.push((best.1, best.2, best.3));
    }
}

struct MinIndex {
    /// Single cache-line packed entries: `(key, (off << 16) | len)` -> 1 DRAM miss per lookup instead of 3!
    table: Vec<(u64, u64)>,
    mask: usize,
    occs: Vec<u64>,
    blk_off: Vec<u32>,
    non_unique_blk: Vec<u64>,
}

impl MinIndex {
    fn build(seqs: &[&[u8]], w_min: usize, threads: usize) -> Self {
        let n = seqs.len();
        let parts: Vec<Vec<(u64, u64)>> = par_fold(n, 1024, threads, Vec::new, |out, a, b| {
            let mut mins = Vec::new();
            let mut kbuf = Vec::new();
            for tid in a..b {
                let s = seqs[tid];
                if s.len() < K_SEED {
                    continue;
                }
                extract_minimizers(s, w_min, &mut mins, &mut kbuf);
                for &(k, p, o) in &mins {
                    let v = ((tid as u64) << 32) | ((p as u64) << 1) | (o as u64);
                    out.push((k, v));
                }
            }
        });
        let tot: usize = parts.iter().map(|v| v.len()).sum();
        let mut all: Vec<(u64, u64)> = Vec::with_capacity(tot);
        for p in parts {
            all.extend_from_slice(&p);
        }
        par_sort_by(&mut all, threads, &|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)));

        let mut n_keys = 0usize;
        let mut n_occs = 0usize;
        let mut i = 0usize;
        while i < all.len() {
            let k = all[i].0;
            let mut j = i + 1;
            while j < all.len() && all[j].0 == k {
                j += 1;
            }
            let c = j - i;
            if c <= MAX_OCC {
                n_keys += 1;
                n_occs += c;
            }
            i = j;
        }
        let cap = (n_keys.max(64) * 2).next_power_of_two();
        let mask = cap - 1;
        let mut table = vec![(EMPTY_KEY, 0u64); cap];
        let mut occs = Vec::with_capacity(n_occs / 4 + 16);
        const MULTI_BIT: u64 = 1u64 << 63;
        let mut blk_off: Vec<u32> = Vec::with_capacity(n + 1);
        let mut cur_blk = 0u32;
        for s in seqs {
            blk_off.push(cur_blk);
            cur_blk += ((s.len() + 63) >> 6) as u32;
        }
        blk_off.push(cur_blk);
        let mut non_unique_blk = vec![0u64; ((cur_blk as usize) + 63) >> 6];

        let mut i = 0usize;
        while i < all.len() {
            let k = all[i].0;
            let mut j = i + 1;
            while j < all.len() && all[j].0 == k {
                j += 1;
            }
            let c = j - i;
            if c == 1 && k != EMPTY_KEY {
                let mut slot = (mix64(k) as usize) & mask;
                while table[slot].0 != EMPTY_KEY {
                    slot = (slot + 1) & mask;
                }
                table[slot] = (k, all[i].1);
            } else {
                for &(_, v) in &all[i..j] {
                    let tid = (v >> 32) as usize;
                    let npos = ((v >> 1) & 0x7FFF_FFFF) as usize;
                    let b_idx = (blk_off[tid] as usize) + (npos >> 6);
                    non_unique_blk[b_idx >> 6] |= 1u64 << (b_idx & 63);
                }
                if c <= MAX_OCC && k != EMPTY_KEY {
                    let st = occs.len() as u64;
                    for &(_, v) in &all[i..j] {
                        occs.push(v);
                    }
                    let mut slot = (mix64(k) as usize) & mask;
                    while table[slot].0 != EMPTY_KEY {
                        slot = (slot + 1) & mask;
                    }
                    table[slot] = (k, MULTI_BIT | (st << 16) | (c as u64));
                }
            }
            i = j;
        }
        MinIndex { table, mask, occs, blk_off, non_unique_blk }
    }

    #[inline(always)]
    fn lookup_single(&self, k: u64) -> Option<u64> {
        if k == EMPTY_KEY {
            return None;
        }
        const MULTI_BIT: u64 = 1u64 << 63;
        let mut slot = (mix64(k) as usize) & self.mask;
        loop {
            let (cur, meta) = unsafe { *self.table.get_unchecked(slot) };
            if cur == k {
                return if (meta & MULTI_BIT) == 0 { Some(meta) } else { None };
            }
            if cur == EMPTY_KEY {
                return None;
            }
            slot = (slot + 1) & self.mask;
        }
    }

    #[inline(always)]
    fn span_all_unique(&self, tid: usize, lo: usize, hi: usize) -> bool {
        let bo = unsafe { *self.blk_off.get_unchecked(tid) } as usize;
        let b0 = bo + (lo >> 6);
        let b1 = bo + (hi.saturating_sub(1) >> 6);
        for b in b0..=b1 {
            if (unsafe { *self.non_unique_blk.get_unchecked(b >> 6) } & (1u64 << (b & 63))) != 0 {
                return false;
            }
        }
        true
    }

    #[inline(always)]
    fn for_each<F: FnMut(u64)>(&self, k: u64, mut f: F) {
        if k == EMPTY_KEY {
            return;
        }
        const MULTI_BIT: u64 = 1u64 << 63;
        let mut slot = (mix64(k) as usize) & self.mask;
        loop {
            let (cur, meta) = unsafe { *self.table.get_unchecked(slot) };
            if cur == k {
                if (meta & MULTI_BIT) == 0 {
                    f(meta);
                } else {
                    let st = ((meta & !MULTI_BIT) >> 16) as usize;
                    let ln = (meta & 0xFFFF) as usize;
                    for &v in unsafe { self.occs.get_unchecked(st..st + ln) } {
                        f(v);
                    }
                }
                return;
            }
            if cur == EMPTY_KEY {
                return;
            }
            slot = (slot + 1) & self.mask;
        }
    }
}

#[inline(always)]
fn prefetch_read<T>(ptr: *const T) {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        std::arch::asm!("prfm pldl1keep, [{p}]", p = in(reg) ptr, options(nostack, readonly, preserves_flags));
    }
    #[cfg(target_arch = "x86_64")]
    unsafe {
        std::arch::x86_64::_mm_prefetch(ptr as *const i8, std::arch::x86_64::_MM_HINT_T0);
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    let _ = ptr;
}

/// Scalar reference banded semi-global edit distance (used for band > 7 or long overlaps > 600 bp).
#[inline]
fn banded_ed_scalar(qry: &[u8], rseq: &[u8], max_ed: usize, prev: &mut Vec<u16>, curr: &mut Vec<u16>) -> usize {
    let m = qry.len();
    let n = rseq.len();
    if m == 0 || n == 0 {
        return max_ed + 1;
    }
    let band = max_ed.min(8);
    let width = 2 * band + 1;
    let inf = (max_ed + 2) as u16;
    if width <= 18 {
        let mut pbuf = [0u16; 18];
        let mut cbuf = [inf; 18];
        for i in 1..=m {
            let qb = unsafe { *qry.get_unchecked(i - 1) };
            let mut row_min = inf;
            for d in 0..width {
                let j_is = i as isize + (d as isize - band as isize);
                if j_is < 0 || (j_is as usize) > n {
                    cbuf[d] = inf;
                    continue;
                }
                let j = j_is as usize;
                let mut best = inf;
                if j > 0 {
                    let rb = unsafe { *rseq.get_unchecked(j - 1) };
                    let sub = if qb == rb && qb < 4 { 0u16 } else { 1u16 };
                    let v = pbuf[d] + sub;
                    if v < best { best = v; }
                }
                if d + 1 < width {
                    let v = pbuf[d + 1] + 1;
                    if v < best { best = v; }
                }
                if d > 0 {
                    let v = cbuf[d - 1] + 1;
                    if v < best { best = v; }
                }
                cbuf[d] = best;
                if best < row_min { row_min = best; }
            }
            if (row_min as usize) > max_ed {
                return max_ed + 1;
            }
            pbuf[..width].copy_from_slice(&cbuf[..width]);
        }
        let mut ans = inf;
        for d in 0..width {
            if pbuf[d] < ans { ans = pbuf[d]; }
        }
        return ans as usize;
    }
    prev.clear();
    prev.resize(width, 0);
    curr.clear();
    curr.resize(width, inf);
    for i in 1..=m {
        let qb = unsafe { *qry.get_unchecked(i - 1) };
        let mut row_min = inf;
        for d in 0..width {
            let j_is = i as isize + (d as isize - band as isize);
            if j_is < 0 || (j_is as usize) > n {
                curr[d] = inf;
                continue;
            }
            let j = j_is as usize;
            let mut best = inf;
            if j > 0 {
                let rb = unsafe { *rseq.get_unchecked(j - 1) };
                let sub = if qb == rb && qb < 4 { 0u16 } else { 1u16 };
                best = best.min(prev[d].saturating_add(sub));
            }
            if d + 1 < width {
                best = best.min(prev[d + 1].saturating_add(1));
            }
            if d > 0 {
                best = best.min(curr[d - 1].saturating_add(1));
            }
            curr[d] = best;
            if best < row_min {
                row_min = best;
            }
        }
        if (row_min as usize) > max_ed {
            return max_ed + 1;
        }
        std::mem::swap(prev, curr);
    }
    let mut ans = inf;
    for &v in prev.iter() {
        if v < ans {
            ans = v;
        }
    }
    ans as usize
}

/// Banded semi-global edit distance (band = max_ed <= 8) rescuing 1-6 bp indels anywhere in the overlap.
/// Uses a single 128-bit NEON register (all 16 band lanes + 4-step horizontal prefix-min, ~18 ops/row)
/// for band <= 7 (width <= 15, covers all <=250 bp Illumina reads at min_id=0.97), 100% bit-exact!
#[inline]
fn banded_ed(qry: &[u8], rseq: &[u8], max_ed: usize, prev: &mut Vec<u16>, curr: &mut Vec<u16>) -> usize {
    let m = qry.len();
    let n = rseq.len();
    if m == 0 || n == 0 {
        return max_ed + 1;
    }
    let band = max_ed.min(8);
    #[cfg(target_arch = "aarch64")]
    if band <= 7 && max_ed <= 240 && m + 32 <= 640 && n + 32 <= 640 {
        unsafe {
            use std::arch::aarch64::*;
            let width = 2 * band + 1;
            let inf_u8 = (max_ed + 2) as u8;
            let max_ed_u8 = max_ed as u8;
            let mut rbuf = [0xFFu8; 640];
            let r_off = band + 1;
            std::ptr::copy_nonoverlapping(rseq.as_ptr(), rbuf.as_mut_ptr().add(r_off), n);

            let idx_arr: [u8; 16] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];
            let v_d = vld1q_u8(idx_arr.as_ptr());
            let v_inf = vdupq_n_u8(inf_u8);
            let v1 = vdupq_n_u8(1);
            let v2 = vdupq_n_u8(2);
            let v4 = vdupq_n_u8(4);
            let v8 = vdupq_n_u8(8);
            let v_w = vdupq_n_u8(width as u8);
            let m_width = vcltq_u8(v_d, v_w);
            let mut v_prev = vbslq_u8(m_width, vdupq_n_u8(0), v_inf);

            for i in 1..=m {
                let qb = *qry.get_unchecked(i - 1);
                let v_qb = vdupq_n_u8(qb);
                let r_vec = vld1q_u8(rbuf.as_ptr().add(i));
                let sub = if qb < 4 {
                    vandq_u8(vmvnq_u8(vceqq_u8(v_qb, r_vec)), v1)
                } else {
                    v1
                };
                let v_del = vqaddq_u8(vextq_u8(v_prev, v_inf, 1), v1);
                let v = if i > band && i + band <= n {
                    // Fast middle-row path: all lanes 0..width have 1 <= j <= n!
                    let v_diag = vqaddq_u8(v_prev, sub);
                    let mut x = vbslq_u8(m_width, vminq_u8(v_diag, v_del), v_inf);
                    x = vminq_u8(x, vqaddq_u8(vextq_u8(v_inf, x, 15), v1));
                    x = vminq_u8(x, vqaddq_u8(vextq_u8(v_inf, x, 14), v2));
                    x = vminq_u8(x, vqaddq_u8(vextq_u8(v_inf, x, 12), v4));
                    x = vminq_u8(x, vqaddq_u8(vextq_u8(v_inf, x, 8), v8));
                    vbslq_u8(m_width, vminq_u8(x, v_inf), v_inf)
                } else {
                    let lo_valid = band.saturating_sub(i) as u8;
                    let lo_diag = (band + 1).saturating_sub(i) as u8;
                    let hi_valid = ((n + band + 1).saturating_sub(i)).min(width) as u8;
                    let m_hi = vcltq_u8(v_d, vdupq_n_u8(hi_valid));
                    let m_valid = vandq_u8(vcgeq_u8(v_d, vdupq_n_u8(lo_valid)), m_hi);
                    let m_diag = vandq_u8(vcgeq_u8(v_d, vdupq_n_u8(lo_diag)), m_hi);
                    let v_diag = vbslq_u8(m_diag, vqaddq_u8(v_prev, sub), v_inf);
                    let mut x = vbslq_u8(m_valid, vminq_u8(v_diag, v_del), v_inf);
                    x = vminq_u8(x, vqaddq_u8(vextq_u8(v_inf, x, 15), v1));
                    x = vminq_u8(x, vqaddq_u8(vextq_u8(v_inf, x, 14), v2));
                    x = vminq_u8(x, vqaddq_u8(vextq_u8(v_inf, x, 12), v4));
                    x = vminq_u8(x, vqaddq_u8(vextq_u8(v_inf, x, 8), v8));
                    vbslq_u8(m_valid, vminq_u8(x, v_inf), v_inf)
                };
                if vminvq_u8(v) > max_ed_u8 {
                    return max_ed + 1;
                }
                v_prev = v;
            }
            return vminvq_u8(v_prev) as usize;
        }
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "sse4.1"))]
    if band <= 7 && max_ed <= 240 && m + 32 <= 640 && n + 32 <= 640 {
        unsafe {
            use std::arch::x86_64::*;
            #[inline(always)]
            unsafe fn hmin_epu8(v: __m128i) -> u8 {
                let m = _mm_min_epu8(v, _mm_srli_si128::<8>(v));
                let m = _mm_min_epu8(m, _mm_srli_si128::<4>(m));
                let m = _mm_min_epu8(m, _mm_srli_si128::<2>(m));
                let m = _mm_min_epu8(m, _mm_srli_si128::<1>(m));
                _mm_cvtsi128_si32(m) as u8
            }
            let width = 2 * band + 1;
            let inf_u8 = (max_ed + 2) as u8;
            let max_ed_u8 = max_ed as u8;
            let mut rbuf = [0xFFu8; 640];
            let r_off = band + 1;
            std::ptr::copy_nonoverlapping(rseq.as_ptr(), rbuf.as_mut_ptr().add(r_off), n);

            let v_d = _mm_setr_epi8(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
            let v_inf = _mm_set1_epi8(inf_u8 as i8);
            let v_ff = _mm_set1_epi8(-1);
            let v1 = _mm_set1_epi8(1);
            let v2 = _mm_set1_epi8(2);
            let v4 = _mm_set1_epi8(4);
            let v8 = _mm_set1_epi8(8);
            let v_w = _mm_set1_epi8(width as i8);
            let m_width = _mm_cmpgt_epi8(v_w, v_d);
            let mut v_prev = _mm_blendv_epi8(v_inf, _mm_setzero_si128(), m_width);

            for i in 1..=m {
                let qb = *qry.get_unchecked(i - 1);
                let v_qb = _mm_set1_epi8(qb as i8);
                let r_vec = _mm_loadu_si128(rbuf.as_ptr().add(i) as *const __m128i);
                let sub = if qb < 4 {
                    _mm_andnot_si128(_mm_cmpeq_epi8(v_qb, r_vec), v1)
                } else {
                    v1
                };
                let v_del = _mm_adds_epu8(_mm_alignr_epi8::<1>(v_inf, v_prev), v1);
                let v = if i > band && i + band <= n {
                    let v_diag = _mm_adds_epu8(v_prev, sub);
                    let mut x = _mm_blendv_epi8(v_inf, _mm_min_epu8(v_diag, v_del), m_width);
                    x = _mm_min_epu8(x, _mm_adds_epu8(_mm_alignr_epi8::<15>(x, v_inf), v1));
                    x = _mm_min_epu8(x, _mm_adds_epu8(_mm_alignr_epi8::<14>(x, v_inf), v2));
                    x = _mm_min_epu8(x, _mm_adds_epu8(_mm_alignr_epi8::<12>(x, v_inf), v4));
                    x = _mm_min_epu8(x, _mm_adds_epu8(_mm_alignr_epi8::<8>(x, v_inf), v8));
                    _mm_blendv_epi8(v_inf, _mm_min_epu8(x, v_inf), m_width)
                } else {
                    let lo_valid = band.saturating_sub(i) as i8;
                    let lo_diag = (band + 1).saturating_sub(i) as i8;
                    let hi_valid = ((n + band + 1).saturating_sub(i)).min(width) as i8;
                    let m_hi = _mm_cmpgt_epi8(_mm_set1_epi8(hi_valid), v_d);
                    let m_ge_valid = _mm_xor_si128(_mm_cmpgt_epi8(_mm_set1_epi8(lo_valid), v_d), v_ff);
                    let m_ge_diag = _mm_xor_si128(_mm_cmpgt_epi8(_mm_set1_epi8(lo_diag), v_d), v_ff);
                    let m_valid = _mm_and_si128(m_ge_valid, m_hi);
                    let m_diag = _mm_and_si128(m_ge_diag, m_hi);
                    let v_diag = _mm_blendv_epi8(v_inf, _mm_adds_epu8(v_prev, sub), m_diag);
                    let mut x = _mm_blendv_epi8(v_inf, _mm_min_epu8(v_diag, v_del), m_valid);
                    x = _mm_min_epu8(x, _mm_adds_epu8(_mm_alignr_epi8::<15>(x, v_inf), v1));
                    x = _mm_min_epu8(x, _mm_adds_epu8(_mm_alignr_epi8::<14>(x, v_inf), v2));
                    x = _mm_min_epu8(x, _mm_adds_epu8(_mm_alignr_epi8::<12>(x, v_inf), v4));
                    x = _mm_min_epu8(x, _mm_adds_epu8(_mm_alignr_epi8::<8>(x, v_inf), v8));
                    _mm_blendv_epi8(v_inf, _mm_min_epu8(x, v_inf), m_valid)
                };
                if hmin_epu8(v) > max_ed_u8 {
                    return max_ed + 1;
                }
                v_prev = v;
            }
            return hmin_epu8(v_prev) as usize;
        }
    }
    banded_ed_scalar(qry, rseq, max_ed, prev, curr)
}

/// Exact minimap2 -ax sr / bm-cov v2.3 local soft-clipping (A=+2, B=-8, end_pen=10, min_seg=max(50, ov/2), indel-bridge veto).
#[inline]
fn minimap2_softclip(
    r_sl: &[u8],
    q_sl: &[u8],
    full_mm: usize,
    at_l_end: bool,
    at_r_end: bool,
    min_id: f64,
    _min_ovl: usize,
) -> Option<(usize, usize, i32)> {
    let ov = q_sl.len();
    let min_seg = 50usize.max(ov / 2);
    if ov < min_seg {
        return None;
    }
    let full_score = 2 * (ov as i32) - 10 * (full_mm as i32);
    let mut cur = 0i32;
    let mut cur_s = 0usize;
    let mut best = 0i32;
    let mut bs = 0usize;
    let mut be = 0usize;
    for i in 0..ov {
        let qb = unsafe { *q_sl.get_unchecked(i) };
        let rb = unsafe { *r_sl.get_unchecked(i) };
        let sc = if qb == rb && qb < 4 { 2i32 } else { -8i32 };
        if cur + sc > 0 {
            cur += sc;
        } else {
            cur = 0;
            cur_s = i + 1;
        }
        if cur > best {
            best = cur;
            bs = cur_s;
            be = i + 1;
        }
    }
    let seg_len = be.saturating_sub(bs);
    if seg_len < min_seg {
        return None;
    }
    let mut pen = 0i32;
    if bs > 0 && !at_l_end { pen += 10; }
    if be < ov && !at_r_end { pen += 10; }
    let clip_score = best - pen;
    if clip_score < full_score {
        return None;
    }
    let tail_is_indel = |t0: usize, tlen: usize| -> bool {
        if tlen < 8 { return false; }
        let base_chk = tlen.min(24);
        for sh in [-1isize, 1, -2, 2] {
            let k0 = (-(t0 as isize + sh)).max(0) as usize;
            let k1 = (base_chk as isize).min(ov as isize - (t0 as isize + sh)).max(0) as usize;
            if k1 <= k0 || k1 - k0 < 8 { continue; }
            let len = k1 - k0;
            let mut eq = 0usize;
            for k in k0..k1 {
                let ri = (t0 as isize + sh + k as isize) as usize;
                let qi = t0 + k;
                if unsafe { *r_sl.get_unchecked(ri) == *q_sl.get_unchecked(qi) && *q_sl.get_unchecked(qi) < 4 } {
                    eq += 1;
                }
            }
            if 2 * (eq as i32) - 8 * ((len - eq) as i32) >= 14 {
                return true;
            }
        }
        false
    };
    if bs >= 8 && !at_l_end && tail_is_indel(0, bs) { return None; }
    if ov - be >= 8 && !at_r_end && tail_is_indel(be, ov - be) { return None; }

    let mut smm = 0usize;
    for i in bs..be {
        let qb = unsafe { *q_sl.get_unchecked(i) };
        let rb = unsafe { *r_sl.get_unchecked(i) };
        if qb != rb || qb > 3 {
            smm += 1;
        }
    }
    if ((seg_len - smm) as f64) / (seg_len as f64) + 1e-9 < min_id {
        return None;
    }
    Some((bs, be, clip_score))
}

#[derive(Clone, Copy)]
struct Hit {
    tid: u32,
    rc: bool,
    t_lo: u32,
    t_hi: u32,
    diag: i32,
    score: i32,
}

fn align_read(
    idx: &MinIndex,
    seqs: &[&[u8]],
    s: &[u8],
    rc_buf: &mut Vec<u8>,
    w_min: usize,
    max_eval_cap: usize,
    min_id: f64,
    mins: &mut Vec<(u64, u32, u8)>,
    kbuf: &mut Vec<(u64, u64, u32, u8)>,
    raw_hits: &mut Vec<u64>,
    clusters: &mut Vec<(u32, u32, bool, i32)>,
    dp_prev: &mut Vec<u16>,
    dp_curr: &mut Vec<u16>,
    out: &mut Vec<Hit>,
) {
    out.clear();
    let rl = s.len();
    if rl < 50 {
        return;
    }
    // 100% bit-exact unique-contig interior fast-path:
    // Probe 1 interior minimizer window; if it hits a unique contig seed whose span
    // contains the entire read with 0 mismatches, 0 Ns, and all unique 64-bp blocks,
    // no other contig can have >= top_cnt/2 seeds (best_clean=true breaks immediately).
    if rl >= 80 && rl >= K_SEED + w_min {
        let mid = (rl - (K_SEED + w_min - 1)) / 2;
        const MASK: u64 = (1u64 << (2 * K_SEED)) - 1;
        const SHIFT_RC: u32 = (2 * (K_SEED - 1)) as u32;
        let end = mid + K_SEED + w_min - 1;
        let mut fwd = 0u64;
        let mut rev = 0u64;
        let mut best_h = u64::MAX;
        let mut best = (0u64, 0u32, 0u8);
        let mut ok_win = true;
        for i in mid..end {
            let b = unsafe { *s.get_unchecked(i) };
            if b > 3 {
                ok_win = false;
                break;
            }
            fwd = ((fwd << 2) | (b as u64)) & MASK;
            rev = (rev >> 2) | (((3 - b) as u64) << SHIFT_RC);
            if i + 1 >= mid + K_SEED {
                let (canon, o) = if fwd <= rev { (fwd, 0u8) } else { (rev, 1u8) };
                let h = mix64(canon);
                if h < best_h {
                    best_h = h;
                    best = (canon, (i + 1 - K_SEED) as u32, o);
                }
            }
        }
        if ok_win {
            if let Some(v) = idx.lookup_single(best.0) {
                let tid = (v >> 32) as u32;
                let npos = ((v >> 1) & 0x7FFF_FFFF) as i32;
                let no = (v & 1) as u8;
                let rc = best.2 != no;
                let diag = if !rc {
                    npos - (best.1 as i32)
                } else {
                    npos - ((rl as i32) - (best.1 as i32) - (K_SEED as i32))
                };
                let tseq = seqs[tid as usize];
                let tlen = tseq.len() as i32;
                if diag >= 0 && diag + (rl as i32) <= tlen {
                    let t_lo = diag as usize;
                    let t_hi = t_lo + rl;
                    if idx.span_all_unique(tid as usize, t_lo, t_hi) {
                        let r_sl = &tseq[t_lo..t_hi];
                        let mut exact = true;
                        let mut j = 0usize;
                        if !rc {
                            #[cfg(target_arch = "aarch64")]
                            unsafe {
                                use std::arch::aarch64::*;
                                let v3 = vdupq_n_u8(3);
                                while j + 16 <= rl {
                                    let va = vld1q_u8(s.as_ptr().add(j));
                                    let vb = vld1q_u8(r_sl.as_ptr().add(j));
                                    let bad = vorrq_u8(vmvnq_u8(vceqq_u8(va, vb)), vcgtq_u8(va, v3));
                                    if vmaxvq_u8(bad) != 0 { exact = false; break; }
                                    j += 16;
                                }
                            }
                            #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
                            unsafe {
                                use std::arch::x86_64::*;
                                let vfc = _mm256_set1_epi8(0xFCu8 as i8);
                                let vzero = _mm256_setzero_si256();
                                while j + 32 <= rl {
                                    let va = _mm256_loadu_si256(s.as_ptr().add(j) as *const __m256i);
                                    let vb = _mm256_loadu_si256(r_sl.as_ptr().add(j) as *const __m256i);
                                    let eq = _mm256_cmpeq_epi8(va, vb);
                                    let le3 = _mm256_cmpeq_epi8(_mm256_and_si256(va, vfc), vzero);
                                    if (_mm256_movemask_epi8(_mm256_and_si256(eq, le3)) as u32) != u32::MAX {
                                        exact = false; break;
                                    }
                                    j += 32;
                                }
                            }
                            #[cfg(target_arch = "x86_64")]
                            if exact {
                                unsafe {
                                    use std::arch::x86_64::*;
                                    let vfc = _mm_set1_epi8(0xFCu8 as i8);
                                    let vzero = _mm_setzero_si128();
                                    while j + 16 <= rl {
                                        let va = _mm_loadu_si128(s.as_ptr().add(j) as *const __m128i);
                                        let vb = _mm_loadu_si128(r_sl.as_ptr().add(j) as *const __m128i);
                                        let eq = _mm_cmpeq_epi8(va, vb);
                                        let le3 = _mm_cmpeq_epi8(_mm_and_si128(va, vfc), vzero);
                                        if _mm_movemask_epi8(_mm_and_si128(eq, le3)) != 0xFFFF {
                                            exact = false; break;
                                        }
                                        j += 16;
                                    }
                                }
                            }
                            if exact {
                                while j < rl {
                                    let qa = unsafe { *s.get_unchecked(j) };
                                    let rb = unsafe { *r_sl.get_unchecked(j) };
                                    if qa != rb || qa > 3 { exact = false; break; }
                                    j += 1;
                                }
                            }
                        } else {
                            #[cfg(target_arch = "aarch64")]
                            unsafe {
                                use std::arch::aarch64::*;
                                let v3 = vdupq_n_u8(3);
                                while j + 16 <= rl {
                                    let vr = vld1q_u8(s.as_ptr().add(j));
                                    let vu = vrev64q_u8(vld1q_u8(r_sl.as_ptr().add(rl - j - 16)));
                                    let vu = vextq_u8(vu, vu, 8);
                                    let vc = vsubq_u8(v3, vu);
                                    let bad = vorrq_u8(vmvnq_u8(vceqq_u8(vr, vc)), vorrq_u8(vcgtq_u8(vr, v3), vcgtq_u8(vu, v3)));
                                    if vmaxvq_u8(bad) != 0 { exact = false; break; }
                                    j += 16;
                                }
                            }
                            #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
                            unsafe {
                                use std::arch::x86_64::*;
                                let v3 = _mm256_set1_epi8(3);
                                let vfc = _mm256_set1_epi8(0xFCu8 as i8);
                                let vzero = _mm256_setzero_si256();
                                let vrev = _mm256_setr_epi8(
                                    15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0,
                                    15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0,
                                );
                                while j + 32 <= rl {
                                    let vr = _mm256_loadu_si256(s.as_ptr().add(j) as *const __m256i);
                                    let vu_raw = _mm256_loadu_si256(r_sl.as_ptr().add(rl - j - 32) as *const __m256i);
                                    let vu_shuf = _mm256_shuffle_epi8(vu_raw, vrev);
                                    let vu = _mm256_permute2x128_si256::<0x01>(vu_shuf, vu_shuf);
                                    let valid = _mm256_cmpeq_epi8(_mm256_and_si256(_mm256_or_si256(vr, vu), vfc), vzero);
                                    let comp_eq = _mm256_cmpeq_epi8(_mm256_xor_si256(vr, vu), v3);
                                    if (_mm256_movemask_epi8(_mm256_and_si256(valid, comp_eq)) as u32) != u32::MAX {
                                        exact = false; break;
                                    }
                                    j += 32;
                                }
                            }
                            #[cfg(all(target_arch = "x86_64", target_feature = "ssse3"))]
                            if exact {
                                unsafe {
                                    use std::arch::x86_64::*;
                                    let v3 = _mm_set1_epi8(3);
                                    let vfc = _mm_set1_epi8(0xFCu8 as i8);
                                    let vzero = _mm_setzero_si128();
                                    let vrev = _mm_setr_epi8(15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0);
                                    while j + 16 <= rl {
                                        let vr = _mm_loadu_si128(s.as_ptr().add(j) as *const __m128i);
                                        let vu = _mm_shuffle_epi8(_mm_loadu_si128(r_sl.as_ptr().add(rl - j - 16) as *const __m128i), vrev);
                                        let valid = _mm_cmpeq_epi8(_mm_and_si128(_mm_or_si128(vr, vu), vfc), vzero);
                                        let comp_eq = _mm_cmpeq_epi8(_mm_xor_si128(vr, vu), v3);
                                        if _mm_movemask_epi8(_mm_and_si128(valid, comp_eq)) != 0xFFFF {
                                            exact = false; break;
                                        }
                                        j += 16;
                                    }
                                }
                            }
                            if exact {
                                while j < rl {
                                    let qa = unsafe { *s.get_unchecked(j) };
                                    let rb = unsafe { *r_sl.get_unchecked(rl - 1 - j) };
                                    if qa > 3 || rb > 3 || qa != (3 - rb) { exact = false; break; }
                                    j += 1;
                                }
                            }
                        }
                        if exact {
                            out.push(Hit {
                                tid,
                                rc,
                                t_lo: t_lo as u32,
                                t_hi: t_hi as u32,
                                diag,
                                score: (rl as i32) * 2,
                            });
                            return;
                        }
                    }
                }
            }
        }
    }
    extract_minimizers(s, w_min, mins, kbuf);
    if mins.is_empty() {
        return;
    }
    raw_hits.clear();
    let n_mins = mins.len();
    for mi in 0..n_mins {
        if mi + 8 < n_mins {
            let pmk = unsafe { mins.get_unchecked(mi + 8).0 };
            let pslot = (mix64(pmk) as usize) & idx.mask;
            prefetch_read(unsafe { idx.table.as_ptr().add(pslot) });
        }
        let (mk, rp, ro) = unsafe { *mins.get_unchecked(mi) };
        idx.for_each(mk, |v| {
            let tid = (v >> 32) as u32;
            let npos = ((v >> 1) & 0x7FFF_FFFF) as i32;
            let no = (v & 1) as u8;
            let rc = ro != no;
            let diag = if !rc {
                npos - (rp as i32)
            } else {
                npos - ((rl as i32) - (rp as i32) - (K_SEED as i32))
            };
            let pk = ((tid as u64) << 33) | ((rc as u64) << 32) | ((diag as u32 ^ 0x8000_0000) as u64);
            raw_hits.push(pk);
        });
    }
    if raw_hits.is_empty() {
        return;
    }
    raw_hits.sort_unstable();
    clusters.clear();
    let mut i = 0usize;
    let m_hits = raw_hits.len();
    while i < m_hits {
        let pk0 = unsafe { *raw_hits.get_unchecked(i) };
        let key0 = pk0 >> 32;
        let d0 = ((pk0 as u32) ^ 0x8000_0000) as i32;
        let mut j = i + 1;
        while j < m_hits {
            let pkj = unsafe { *raw_hits.get_unchecked(j) };
            if (pkj >> 32) != key0 {
                break;
            }
            let dj = ((pkj as u32) ^ 0x8000_0000) as i32;
            if (dj - d0).abs() > 4 {
                break;
            }
            j += 1;
        }
        let tid = (key0 >> 1) as u32;
        let rc = (key0 & 1) != 0;
        let cnt = (j - i) as u32;
        let pkm = unsafe { *raw_hits.get_unchecked(i + (j - i) / 2) };
        let d_med = ((pkm as u32) ^ 0x8000_0000) as i32;
        clusters.push((cnt, tid, rc, d_med));
        i = j;
    }
    clusters.sort_unstable_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)).then(a.3.cmp(&b.3)));

    let mut rc_built = false;
    let mut best_clean = false;
    let top_cnt = clusters[0].0;
    let min_ovl = 50usize.min(rl);
    let max_eval = clusters.len().min(max_eval_cap);
    for ci in 0..max_eval {
        let (ccnt, tid, rc, diag) = clusters[ci];
        if best_clean && ccnt.saturating_mul(2) < top_cnt {
            break;
        }
        let tseq = seqs[tid as usize];
        let tlen = tseq.len() as i32;
        let r_lo = (-diag).max(0) as usize;
        let r_hi = ((tlen - diag).min(rl as i32)).max(0) as usize;
        if r_hi <= r_lo || (r_hi - r_lo) < min_ovl {
            continue;
        }
        let ovl = r_hi - r_lo;
        let t_lo = (diag + r_lo as i32) as usize;
        let t_hi = (diag + r_hi as i32) as usize;
        let max_ed = ((ovl as f64) * (1.0 - min_id) + 1e-9).floor() as usize;

        if rc && !rc_built {
            rc_buf.clear();
            rc_buf.reserve(rl);
            for &b in s.iter().rev() {
                rc_buf.push(if b < 4 { 3 - b } else { 4 });
            }
            rc_built = true;
        }
        let qry_full: &[u8] = if !rc { s } else { rc_buf.as_slice() };
        let q_sl = &qry_full[r_lo..r_hi];
        let r_sl = &tseq[t_lo..t_hi];

        // 1) Fast NEON 16-byte SIMD ungapped Hamming check (exact qb != rb || qb > 3 semantics!)
        let mut mm = 0usize;
        let mut p = 0usize;
        #[cfg(target_arch = "aarch64")]
        unsafe {
            use std::arch::aarch64::*;
            let v3 = vdupq_n_u8(3);
            let v1 = vdupq_n_u8(1);
            while p + 16 <= ovl {
                let vq = vld1q_u8(q_sl.as_ptr().add(p));
                let vr = vld1q_u8(r_sl.as_ptr().add(p));
                let neq = vmvnq_u8(vceqq_u8(vq, vr));
                let gt3 = vcgtq_u8(vq, v3);
                let bad = vandq_u8(vorrq_u8(neq, gt3), v1);
                mm += vaddvq_u8(bad) as usize;
                p += 16;
            }
        }
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
        unsafe {
            use std::arch::x86_64::*;
            let vfc = _mm256_set1_epi8(0xFCu8 as i8);
            let vzero = _mm256_setzero_si256();
            while p + 32 <= ovl {
                let vq = _mm256_loadu_si256(q_sl.as_ptr().add(p) as *const __m256i);
                let vr = _mm256_loadu_si256(r_sl.as_ptr().add(p) as *const __m256i);
                let eq = _mm256_cmpeq_epi8(vq, vr);
                let le3 = _mm256_cmpeq_epi8(_mm256_and_si256(vq, vfc), vzero);
                let ok_m = _mm256_movemask_epi8(_mm256_and_si256(eq, le3)) as u32;
                mm += (!ok_m).count_ones() as usize;
                p += 32;
            }
        }
        #[cfg(target_arch = "x86_64")]
        unsafe {
            use std::arch::x86_64::*;
            let vfc = _mm_set1_epi8(0xFCu8 as i8);
            let vzero = _mm_setzero_si128();
            while p + 16 <= ovl {
                let vq = _mm_loadu_si128(q_sl.as_ptr().add(p) as *const __m128i);
                let vr = _mm_loadu_si128(r_sl.as_ptr().add(p) as *const __m128i);
                let eq = _mm_cmpeq_epi8(vq, vr);
                let le3 = _mm_cmpeq_epi8(_mm_and_si128(vq, vfc), vzero);
                let ok_m = _mm_movemask_epi8(_mm_and_si128(eq, le3)) as u32;
                mm += ((!ok_m) & 0xFFFF).count_ones() as usize;
                p += 16;
            }
        }
        while p < ovl {
            let qb = unsafe { *q_sl.get_unchecked(p) };
            let rb = unsafe { *r_sl.get_unchecked(p) };
            if qb != rb || qb > 3 {
                mm += 1;
            }
            p += 1;
        }
        if mm <= max_ed {
            if mm <= 2 && ovl + 10 >= rl {
                best_clean = true;
            }
            let score = (ovl as i32) * 2 - (mm as i32) * 10;
            out.push(Hit { tid, rc, t_lo: t_lo as u32, t_hi: t_hi as u32, diag, score });
            if out.len() >= 16 {
                break;
            }
            continue;
        }
        // 2) Banded semi-global indel rescue (1-6 bp indels)
        if max_ed >= 1 {
            let pad = max_ed.min(6);
            let rp_lo = t_lo.saturating_sub(pad);
            let rp_hi = (t_hi + pad).min(tseq.len());
            let ed = banded_ed(q_sl, &tseq[rp_lo..rp_hi], max_ed, dp_prev, dp_curr);
            if ed <= max_ed {
                let score = (ovl as i32) * 2 - (ed as i32) * 10 - 6;
                out.push(Hit { tid, rc, t_lo: t_lo as u32, t_hi: t_hi as u32, diag, score });
                if out.len() >= 16 {
                    break;
                }
                continue;
            }
        }
        // 3) minimap2-faithful local soft-clipping (rescues MiSeq noisy 3'-tails!)
        let at_l = t_lo == 0;
        let at_r = t_hi == tseq.len();
        if let Some((bs, be, sc)) = minimap2_softclip(r_sl, q_sl, mm, at_l, at_r, min_id, min_ovl) {
            out.push(Hit {
                tid,
                rc,
                t_lo: (t_lo + bs) as u32,
                t_hi: (t_lo + be) as u32,
                diag,
                score: sc,
            });
            if out.len() >= 16 {
                break;
            }
        }
    }
    out.sort_unstable_by(|a, b| b.score.cmp(&a.score).then(a.tid.cmp(&b.tid)).then(a.diag.cmp(&b.diag)));
}

pub struct M0Profile {
    pub frags: Vec<Vec<u64>>,             // unitig -> per-sample physical fragment count f_{u,s}
    pub reads: Vec<Vec<u64>>,             // unitig -> per-sample aligned read count
    pub trim_bp: Vec<Vec<u64>>,           // unitig -> per-sample edge-trimmed aligned bp
    pub full_bp: Vec<Vec<u64>>,           // unitig -> per-sample untrimmed aligned bp
    pub u_tden: Vec<f64>,                 // unitig -> exact summed trimmed bp denominator across mapped spans
    pub u_fden: Vec<f64>,                 // unitig -> exact summed untrimmed bp denominator across mapped spans
    pub ctg_frags: Vec<Vec<u64>>,         // contig -> per-sample physical fragment count f_{c,s}
    pub ctg_reads: Vec<Vec<u64>>,         // contig -> per-sample aligned read count
    pub ctg_trim_bp: Vec<Vec<u64>>,       // contig -> per-sample edge-trimmed aligned bp
    pub pe_links: Vec<HashMap<u64, u32>>, // per-sample 95%-id PE end-pair links (unitig ends)
    pub insert_med: Vec<f64>,
    pub mean_rl: Vec<f64>,
    pub edge_trim: usize,
    pub min_id: f64,
}

#[inline(always)]
fn overlap_trimmed(lo: usize, hi: usize, slen: usize, edge_trim: usize) -> u64 {
    let trim = if slen > 2 * edge_trim { edge_trim } else { 0 };
    let a = lo.max(trim);
    let b = hi.min(slen - trim);
    b.saturating_sub(a) as u64
}

/// Precomputed unitig coordinate spans inside each emitted contig (for projecting contig alignments -> unitigs!).
struct CtgSpan {
    uid: u32,
    rev: bool,
    c_lo: usize,
    c_hi: usize,
}

fn build_ctg_spans(
    g: &Graph,
    gfa_paths: &[(String, Vec<(u32, bool)>, Vec<u32>)],
    trim_left: &[usize],
    target_lens: &[usize],
) -> Vec<Vec<CtgSpan>> {
    let k = g.k;
    let km1 = k.saturating_sub(1);
    let mut out = Vec::with_capacity(gfa_paths.len());
    for (cid, (_, nodes, ovls)) in gfa_paths.iter().enumerate() {
        let tl = trim_left.get(cid).copied().unwrap_or(0);
        let clen = target_lens.get(cid).copied().unwrap_or(usize::MAX);
        let mut spans = Vec::with_capacity(nodes.len());
        let mut off = 0usize;
        for (i, &(u, rev)) in nodes.iter().enumerate() {
            let ulen = g.nodes.get(u as usize).map(|nd| nd.seq.len()).unwrap_or(k);
            let raw_lo = off;
            let raw_hi = off + ulen;
            // Shift span by 5'-clip offset `tl` from polish() and clamp to polished contig length `clen`.
            if raw_hi > tl {
                let c_lo = raw_lo.saturating_sub(tl);
                let c_hi = (raw_hi - tl).min(clen);
                if c_hi > c_lo {
                    spans.push(CtgSpan { uid: u, rev, c_lo, c_hi });
                }
            }
            if i + 1 < nodes.len() {
                let ov = ovls.get(i).copied().unwrap_or(km1 as u32);
                if ov == GAP {
                    off += ulen + 10;
                } else {
                    off += ulen.saturating_sub(ov as usize);
                }
            }
        }
        out.push(spans);
    }
    out
}

/// Map raw uncorrected reads onto emitted contigs (`recs`) at >= min_id (with banded indel + minimap2 soft-clip)
/// and project aligned intervals + physical fragments + per-sample PE links onto `g` unitigs via `gfa_paths`.
/// `trim_left[cid]` is the 5'-clip offset applied by `polish()` to `recs[cid]` so unitig span projections stay aligned.
/// If `recs` is empty (--no-paths), maps directly onto `g.nodes`.
pub fn map_reads_m0(
    g: &Graph,
    recs: &[(String, Vec<u8>)],
    gfa_paths: &[(String, Vec<(u32, bool)>, Vec<u32>)],
    trim_left: &[usize],
    reads: &Reads,
    threads: usize,
    min_id: f64,
    edge_trim: usize,
) -> M0Profile {
    map_reads_m0_ex(g, recs, gfa_paths, trim_left, reads, threads, min_id, edge_trim, false)
}

pub fn map_reads_m0_ex(
    g: &Graph,
    recs: &[(String, Vec<u8>)],
    gfa_paths: &[(String, Vec<(u32, bool)>, Vec<u32>)],
    trim_left: &[usize],
    reads: &Reads,
    threads: usize,
    min_id: f64,
    edge_trim: usize,
    fast: bool,
) -> M0Profile {
    let t0 = Instant::now();
    let use_contigs = !recs.is_empty() && recs.len() == gfa_paths.len();
    let target_seqs: Vec<&[u8]> = if use_contigs {
        recs.iter().map(|(_, s)| s.as_slice()).collect()
    } else {
        g.nodes.iter().map(|nd| if nd.alive { nd.seq.as_slice() } else { &[][..] }).collect()
    };
    let target_lens: Vec<usize> = target_seqs.iter().map(|s| s.len()).collect();
    let ctg_spans = if use_contigs { build_ctg_spans(g, gfa_paths, trim_left, &target_lens) } else { Vec::new() };
    let mut u_tden = vec![0.0f64; g.nodes.len()];
    let mut u_fden = vec![0.0f64; g.nodes.len()];
    if use_contigs {
        for (cid, spans) in ctg_spans.iter().enumerate() {
            let clen = target_seqs[cid].len();
            let ctrim = if clen > 2 * edge_trim { edge_trim } else { 0 };
            for sp in spans {
                let u = sp.uid as usize;
                if u < u_tden.len() {
                    let f_lo = sp.c_lo.min(clen);
                    let f_hi = sp.c_hi.min(clen);
                    u_fden[u] += f_hi.saturating_sub(f_lo) as f64;
                    let t_lo = f_lo.max(ctrim);
                    let t_hi = f_hi.min(clen - ctrim);
                    u_tden[u] += t_hi.saturating_sub(t_lo) as f64;
                }
            }
        }
    }
    for (u, nd) in g.nodes.iter().enumerate() {
        if u_fden[u] <= 0.0 {
            let ulen = nd.seq.len();
            let utrim = if ulen > 2 * edge_trim { edge_trim } else { 0 };
            u_fden[u] = ulen.max(1) as f64;
            u_tden[u] = (ulen - 2 * utrim).max(1) as f64;
        } else if u_tden[u] <= 0.0 {
            u_tden[u] = u_fden[u];
        }
    }
    let w_min = if fast { if reads.read_len >= 220 { 16 } else { 12 } } else if reads.read_len >= 220 { 12 } else { 8 };
    let max_eval_cap = if fast { 16usize } else { 32usize };
    let idx = MinIndex::build(&target_seqs, w_min, threads);
    let t_idx = t0.elapsed().as_secs_f64();

    let ns = reads.nsamples;
    let nn = g.nodes.len();
    let nc = recs.len();

    let use_tl = (nn + nc).saturating_mul(ns) <= 2_000_000;
    let u_frags_a: Vec<AtomicU64> = if !use_tl { (0..nn * ns).map(|_| AtomicU64::new(0)).collect() } else { Vec::new() };
    let u_reads_a: Vec<AtomicU64> = if !use_tl { (0..nn * ns).map(|_| AtomicU64::new(0)).collect() } else { Vec::new() };
    let u_tbp_a: Vec<AtomicU64> = if !use_tl { (0..nn * ns).map(|_| AtomicU64::new(0)).collect() } else { Vec::new() };
    let u_fbp_a: Vec<AtomicU64> = if !use_tl { (0..nn * ns).map(|_| AtomicU64::new(0)).collect() } else { Vec::new() };

    let c_frags_a: Vec<AtomicU64> = if !use_tl { (0..nc * ns).map(|_| AtomicU64::new(0)).collect() } else { Vec::new() };
    let c_reads_a: Vec<AtomicU64> = if !use_tl { (0..nc * ns).map(|_| AtomicU64::new(0)).collect() } else { Vec::new() };
    let c_tbp_a: Vec<AtomicU64> = if !use_tl { (0..nc * ns).map(|_| AtomicU64::new(0)).collect() } else { Vec::new() };

    struct M0ThreadAcc {
        slk: Vec<FxHashMap<u64, u32>>,
        rl_sum: Vec<u64>,
        rl_cnt: Vec<u64>,
        ins_hist: Vec<u32>,
        u_frags: Vec<u64>,
        u_reads: Vec<u64>,
        u_tbp: Vec<u64>,
        u_fbp: Vec<u64>,
        c_frags: Vec<u64>,
        c_reads: Vec<u64>,
        c_tbp: Vec<u64>,
    }

    let npairs = reads.n() / 2;
    let parts: Vec<M0ThreadAcc> = par_fold(
        npairs,
        2048,
        threads,
        || M0ThreadAcc {
            slk: (0..ns).map(|_| FxHashMap::default()).collect(),
            rl_sum: vec![0u64; ns],
            rl_cnt: vec![0u64; ns],
            ins_hist: vec![0u32; ns * (MAX_INSERT as usize + 1)],
            u_frags: if use_tl { vec![0u64; nn * ns] } else { Vec::new() },
            u_reads: if use_tl { vec![0u64; nn * ns] } else { Vec::new() },
            u_tbp: if use_tl { vec![0u64; nn * ns] } else { Vec::new() },
            u_fbp: if use_tl { vec![0u64; nn * ns] } else { Vec::new() },
            c_frags: if use_tl { vec![0u64; nc * ns] } else { Vec::new() },
            c_reads: if use_tl { vec![0u64; nc * ns] } else { Vec::new() },
            c_tbp: if use_tl { vec![0u64; nc * ns] } else { Vec::new() },
        },
        |acc, a, b| {
            let mut rb1 = Vec::new();
            let mut rb2 = Vec::new();
            let mut rc_buf = Vec::new();
            let mut mins = Vec::new();
            let mut kbuf = Vec::new();
            let mut raw_hits: Vec<u64> = Vec::new();
            let mut clusters = Vec::new();
            let mut dp_prev = Vec::new();
            let mut dp_curr = Vec::new();
            let mut h1 = Vec::new();
            let mut h2 = Vec::new();
            let mut touched_u: Vec<u32> = Vec::new();

            let project_hit = |acc: &mut M0ThreadAcc, hit: Hit, s: usize, touched: &mut Vec<u32>| -> Option<(u32, bool)> {
                let tid = hit.tid as usize;
                let lo = hit.t_lo as usize;
                let hi = hit.t_hi as usize;
                if use_contigs {
                    let clen = target_seqs[tid].len();
                    let cslot = tid * ns + s;
                    let ct = overlap_trimmed(lo, hi, clen, edge_trim);
                    if use_tl {
                        unsafe {
                            *acc.c_reads.get_unchecked_mut(cslot) += 1;
                            *acc.c_tbp.get_unchecked_mut(cslot) += ct;
                        }
                    } else {
                        c_reads_a[cslot].fetch_add(1, Relaxed);
                        c_tbp_a[cslot].fetch_add(ct, Relaxed);
                    }
                    let spans = &ctg_spans[tid];
                    let mut rep: Option<(u32, bool)> = None;
                    let mut best_ov = 0usize;
                    for sp in spans {
                        if sp.c_hi <= lo { continue; }
                        if sp.c_lo >= hi { break; }
                        let ov_lo = lo.max(sp.c_lo);
                        let ov_hi = hi.min(sp.c_hi);
                        if ov_hi > ov_lo {
                            let ov = (ov_hi - ov_lo) as u64;
                            let u = sp.uid as usize;
                            if u < nn {
                                let uslot = u * ns + s;
                                let ctrim = if clen > 2 * edge_trim { edge_trim } else { 0 };
                                let t_lo = ov_lo.max(ctrim);
                                let t_hi = ov_hi.min(clen - ctrim);
                                let tbp = if t_hi > t_lo { (t_hi - t_lo) as u64 } else { 0 };
                                if use_tl {
                                    unsafe {
                                        *acc.u_reads.get_unchecked_mut(uslot) += 1;
                                        *acc.u_fbp.get_unchecked_mut(uslot) += ov;
                                        *acc.u_tbp.get_unchecked_mut(uslot) += tbp;
                                    }
                                } else {
                                    u_reads_a[uslot].fetch_add(1, Relaxed);
                                    u_fbp_a[uslot].fetch_add(ov, Relaxed);
                                    if tbp > 0 {
                                        u_tbp_a[uslot].fetch_add(tbp, Relaxed);
                                    }
                                }
                                if !touched.contains(&sp.uid) {
                                    touched.push(sp.uid);
                                }
                                if (ov as usize) > best_ov {
                                    best_ov = ov as usize;
                                    rep = Some((sp.uid, hit.rc ^ sp.rev));
                                }
                            }
                        }
                    }
                    rep
                } else {
                    let u = tid;
                    let ulen = target_seqs[u].len();
                    let uslot = u * ns + s;
                    let tbp = overlap_trimmed(lo, hi, ulen, edge_trim);
                    let fbp = (hi - lo) as u64;
                    if use_tl {
                        unsafe {
                            *acc.u_reads.get_unchecked_mut(uslot) += 1;
                            *acc.u_tbp.get_unchecked_mut(uslot) += tbp;
                            *acc.u_fbp.get_unchecked_mut(uslot) += fbp;
                        }
                    } else {
                        u_reads_a[uslot].fetch_add(1, Relaxed);
                        u_tbp_a[uslot].fetch_add(tbp, Relaxed);
                        u_fbp_a[uslot].fetch_add(fbp, Relaxed);
                    }
                    if !touched.contains(&(u as u32)) {
                        touched.push(u as u32);
                    }
                    Some((u as u32, hit.rc))
                }
            };

            for p in a..b {
                let s = reads.pair_sample[p] as usize;
                reads.get_into(2 * p, &mut rb1);
                reads.get_into(2 * p + 1, &mut rb2);
                acc.rl_sum[s] += (rb1.len() + rb2.len()) as u64;
                acc.rl_cnt[s] += 2;

                align_read(&idx, &target_seqs, &rb1, &mut rc_buf, w_min, max_eval_cap, min_id, &mut mins, &mut kbuf, &mut raw_hits, &mut clusters, &mut dp_prev, &mut dp_curr, &mut h1);
                align_read(&idx, &target_seqs, &rb2, &mut rc_buf, w_min, max_eval_cap, min_id, &mut mins, &mut kbuf, &mut raw_hits, &mut clusters, &mut dp_prev, &mut dp_curr, &mut h2);

                let mut best_pscore = i32::MIN;
                let mut n_best_pairs = 0u64;
                let mut best_pair: Option<(Hit, Hit, i32)> = None;
                let mut pair_hash_opt: Option<u64> = None;
                let get_pair_hash = |opt: &mut Option<u64>, r1: &[u8], r2: &[u8]| -> u64 {
                    if let Some(h) = *opt {
                        h
                    } else {
                        let h = mix64(seq_hash(r1) ^ seq_hash(r2).rotate_left(29) ^ 0x9E37_79B9_7F4A_7C15);
                        *opt = Some(h);
                        h
                    }
                };
                if !h1.is_empty() && !h2.is_empty() {
                    for &a1 in &h1 {
                        for &a2 in &h2 {
                            if a1.tid == a2.tid && a1.rc != a2.rc {
                                let ins = if !a1.rc {
                                    (a2.t_hi as i32) - (a1.t_lo as i32)
                                } else {
                                    (a1.t_hi as i32) - (a2.t_lo as i32)
                                };
                                if ins > 0 && ins <= MAX_INSERT {
                                    let sc = a1.score + a2.score;
                                    if sc > best_pscore {
                                        best_pscore = sc;
                                        best_pair = Some((a1, a2, ins));
                                        n_best_pairs = 1;
                                    } else if sc == best_pscore {
                                        n_best_pairs += 1;
                                        let ph = get_pair_hash(&mut pair_hash_opt, &rb1, &rb2);
                                        if mix64(ph ^ n_best_pairs) % n_best_pairs == 0 {
                                            best_pair = Some((a1, a2, ins));
                                        }
                                    }
                                }
                            }
                        }
                    }
                }

                touched_u.clear();
                if let Some((a1, a2, ins)) = best_pair {
                    if use_contigs {
                        let cslot = a1.tid as usize * ns + s;
                        if use_tl {
                            unsafe { *acc.c_frags.get_unchecked_mut(cslot) += 1; }
                        } else {
                            c_frags_a[cslot].fetch_add(1, Relaxed);
                        }
                    }
                    let r1_u = project_hit(acc, a1, s, &mut touched_u);
                    let r2_u = project_hit(acc, a2, s, &mut touched_u);
                    if let (Some((u1, rc1)), Some((u2, rc2))) = (r1_u, r2_u) {
                        if u1 != u2 {
                            let key = lkey(exit_end(u1, rc1), entry_end(u2, !rc2));
                            *acc.slk[s].entry(key).or_insert(0) += 1;
                        }
                    }
                    acc.ins_hist[s * (MAX_INSERT as usize + 1) + ins as usize] += 1;
                } else {
                    let pick_tie = |hv: &[Hit], opt: &mut Option<u64>, r1: &[u8], r2: &[u8], salt: u64| -> Option<Hit> {
                        if hv.is_empty() { return None; }
                        let top = hv[0].score;
                        let mut k = 1usize;
                        while k < hv.len() && hv[k].score == top { k += 1; }
                        if k == 1 { return Some(hv[0]); }
                        let seed = get_pair_hash(opt, r1, r2) ^ salt;
                        Some(hv[(mix64(seed) as usize) % k])
                    };
                    let b1 = pick_tie(&h1, &mut pair_hash_opt, &rb1, &rb2, 1);
                    let b2 = pick_tie(&h2, &mut pair_hash_opt, &rb1, &rb2, 2);
                    if let Some(a1) = b1 {
                        if use_contigs {
                            let cslot = a1.tid as usize * ns + s;
                            if use_tl {
                                unsafe { *acc.c_frags.get_unchecked_mut(cslot) += 1; }
                            } else {
                                c_frags_a[cslot].fetch_add(1, Relaxed);
                            }
                        }
                    }
                    if let Some(a2) = b2 {
                        let same_ctg = b1.map_or(false, |a1| a1.tid == a2.tid);
                        if use_contigs && !same_ctg {
                            let cslot = a2.tid as usize * ns + s;
                            if use_tl {
                                unsafe { *acc.c_frags.get_unchecked_mut(cslot) += 1; }
                            } else {
                                c_frags_a[cslot].fetch_add(1, Relaxed);
                            }
                        }
                    }
                    let r1_u = b1.and_then(|a1| project_hit(acc, a1, s, &mut touched_u));
                    let r2_u = b2.and_then(|a2| project_hit(acc, a2, s, &mut touched_u));
                    if let (Some((u1, rc1)), Some((u2, rc2))) = (r1_u, r2_u) {
                        if u1 != u2 {
                            let key = lkey(exit_end(u1, rc1), entry_end(u2, !rc2));
                            *acc.slk[s].entry(key).or_insert(0) += 1;
                        }
                    }
                }
                for &u in &touched_u {
                    let uslot = u as usize * ns + s;
                    if use_tl {
                        unsafe { *acc.u_frags.get_unchecked_mut(uslot) += 1; }
                    } else {
                        u_frags_a[uslot].fetch_add(1, Relaxed);
                    }
                }
            }
        },
    );

    let mut pe_links_fx: Vec<FxHashMap<u64, u32>> = (0..ns).map(|_| FxHashMap::default()).collect();
    let mut rl_sum_tot = vec![0u64; ns];
    let mut rl_cnt_tot = vec![0u64; ns];
    let mut ins_hist_tot = vec![0u64; ns * (MAX_INSERT as usize + 1)];
    let mut u_frags_tot = if use_tl { vec![0u64; nn * ns] } else { Vec::new() };
    let mut u_reads_tot = if use_tl { vec![0u64; nn * ns] } else { Vec::new() };
    let mut u_tbp_tot = if use_tl { vec![0u64; nn * ns] } else { Vec::new() };
    let mut u_fbp_tot = if use_tl { vec![0u64; nn * ns] } else { Vec::new() };
    let mut c_frags_tot = if use_tl { vec![0u64; nc * ns] } else { Vec::new() };
    let mut c_reads_tot = if use_tl { vec![0u64; nc * ns] } else { Vec::new() };
    let mut c_tbp_tot = if use_tl { vec![0u64; nc * ns] } else { Vec::new() };

    for part in parts {
        for s in 0..ns {
            rl_sum_tot[s] += part.rl_sum[s];
            rl_cnt_tot[s] += part.rl_cnt[s];
        }
        for (dst, &src) in ins_hist_tot.iter_mut().zip(part.ins_hist.iter()) {
            *dst += src as u64;
        }
        if use_tl {
            for (d, &s) in u_frags_tot.iter_mut().zip(part.u_frags.iter()) { *d += s; }
            for (d, &s) in u_reads_tot.iter_mut().zip(part.u_reads.iter()) { *d += s; }
            for (d, &s) in u_tbp_tot.iter_mut().zip(part.u_tbp.iter()) { *d += s; }
            for (d, &s) in u_fbp_tot.iter_mut().zip(part.u_fbp.iter()) { *d += s; }
            for (d, &s) in c_frags_tot.iter_mut().zip(part.c_frags.iter()) { *d += s; }
            for (d, &s) in c_reads_tot.iter_mut().zip(part.c_reads.iter()) { *d += s; }
            for (d, &s) in c_tbp_tot.iter_mut().zip(part.c_tbp.iter()) { *d += s; }
        }
        for (s, hm) in part.slk.into_iter().enumerate() {
            if pe_links_fx[s].is_empty() {
                pe_links_fx[s] = hm;
            } else {
                for (k, v) in hm {
                    *pe_links_fx[s].entry(k).or_insert(0) += v;
                }
            }
        }
    }
    let pe_links: Vec<HashMap<u64, u32>> = pe_links_fx
        .into_iter()
        .map(|m| { let mut h = HashMap::with_capacity(m.len()); h.extend(m); h })
        .collect();

    let mut insert_med = vec![350.0f64; ns];
    let mut mean_rl = vec![150.0f64; ns];
    for s in 0..ns {
        let rc = rl_cnt_tot[s];
        if rc > 0 {
            mean_rl[s] = rl_sum_tot[s] as f64 / rc as f64;
        }
        let base = s * (MAX_INSERT as usize + 1);
        let tot: u64 = ins_hist_tot[base..base + MAX_INSERT as usize + 1].iter().sum();
        if tot > 0 {
            let mut acc = 0u64;
            let half = (tot + 1) / 2;
            for d in 0..=MAX_INSERT as usize {
                acc += ins_hist_tot[base + d];
                if acc >= half {
                    insert_med[s] = d as f64;
                    break;
                }
            }
        }
    }

    let frags: Vec<Vec<u64>> = if use_tl {
        (0..nn).map(|u| (0..ns).map(|s| u_frags_tot[u * ns + s]).collect()).collect()
    } else {
        (0..nn).map(|u| (0..ns).map(|s| u_frags_a[u * ns + s].load(Relaxed)).collect()).collect()
    };
    let reads_v: Vec<Vec<u64>> = if use_tl {
        (0..nn).map(|u| (0..ns).map(|s| u_reads_tot[u * ns + s]).collect()).collect()
    } else {
        (0..nn).map(|u| (0..ns).map(|s| u_reads_a[u * ns + s].load(Relaxed)).collect()).collect()
    };
    let trim_bp: Vec<Vec<u64>> = if use_tl {
        (0..nn).map(|u| (0..ns).map(|s| u_tbp_tot[u * ns + s]).collect()).collect()
    } else {
        (0..nn).map(|u| (0..ns).map(|s| u_tbp_a[u * ns + s].load(Relaxed)).collect()).collect()
    };
    let full_bp: Vec<Vec<u64>> = if use_tl {
        (0..nn).map(|u| (0..ns).map(|s| u_fbp_tot[u * ns + s]).collect()).collect()
    } else {
        (0..nn).map(|u| (0..ns).map(|s| u_fbp_a[u * ns + s].load(Relaxed)).collect()).collect()
    };

    let ctg_frags: Vec<Vec<u64>> = if use_tl {
        (0..nc).map(|c| (0..ns).map(|s| c_frags_tot[c * ns + s]).collect()).collect()
    } else {
        (0..nc).map(|c| (0..ns).map(|s| c_frags_a[c * ns + s].load(Relaxed)).collect()).collect()
    };
    let ctg_reads: Vec<Vec<u64>> = if use_tl {
        (0..nc).map(|c| (0..ns).map(|s| c_reads_tot[c * ns + s]).collect()).collect()
    } else {
        (0..nc).map(|c| (0..ns).map(|s| c_reads_a[c * ns + s].load(Relaxed)).collect()).collect()
    };
    let ctg_trim_bp: Vec<Vec<u64>> = if use_tl {
        (0..nc).map(|c| (0..ns).map(|s| c_tbp_tot[c * ns + s]).collect()).collect()
    } else {
        (0..nc).map(|c| (0..ns).map(|s| c_tbp_a[c * ns + s].load(Relaxed)).collect()).collect()
    };

    let n_lk: usize = pe_links.iter().map(|m| m.len()).sum();
    eprintln!(
        "[m0-map] mode={} indexed {} targets ({:.2}s), mapped {} pairs ({:.2}s), min_id={:.2}, edge_trim={}, insert_med={:?}, pe_links={}",
        if use_contigs { "contig+proj" } else { "unitig" },
        target_seqs.len(),
        t_idx,
        npairs,
        t0.elapsed().as_secs_f64() - t_idx,
        min_id,
        edge_trim,
        insert_med.iter().map(|x| x.round() as i32).collect::<Vec<_>>(),
        n_lk
    );
    M0Profile {
        frags,
        reads: reads_v,
        trim_bp,
        full_bp,
        u_tden,
        u_fden,
        ctg_frags,
        ctg_reads,
        ctg_trim_bp,
        pe_links,
        insert_med,
        mean_rl,
        edge_trim,
        min_id,
    }
}

/// Load FASTA records (name, 2-bit-encoded Vec<u8>) for standalone --m0-remap-contigs testing.
pub fn load_fasta_codes(path: &str) -> Vec<(String, Vec<u8>)> {
    use std::io::{BufRead, BufReader};
    let f = BufReader::new(std::fs::File::open(path).unwrap_or_else(|e| panic!("open {}: {}", path, e)));
    let mut out = Vec::new();
    let mut name = String::new();
    let mut seq = Vec::new();
    for line in f.lines() {
        let l = line.unwrap();
        if let Some(rest) = l.strip_prefix('>') {
            if !name.is_empty() {
                out.push((std::mem::take(&mut name), std::mem::take(&mut seq)));
            }
            name = rest.split_whitespace().next().unwrap_or("").to_string();
        } else {
            for b in l.trim().bytes() {
                seq.push(match b {
                    b'A' | b'a' => 0,
                    b'C' | b'c' => 1,
                    b'G' | b'g' => 2,
                    b'T' | b't' => 3,
                    _ => 4,
                });
            }
        }
    }
    if !name.is_empty() {
        out.push((name, seq));
    }
    out
}

pub fn load_graph_from_gfa(gfa_path: &str) -> Graph {
    use std::io::{BufRead, BufReader};
    let f = BufReader::new(std::fs::File::open(gfa_path).unwrap_or_else(|e| panic!("open {}: {}", gfa_path, e)));
    let mut nodes: Vec<crate::graph::Node> = Vec::new();
    let mut k = 119usize;
    for line in f.lines() {
        let l = line.unwrap();
        if l.starts_with("S\t") {
            let parts: Vec<&str> = l.split('\t').collect();
            if parts.len() < 3 { continue; }
            let uid: usize = parts[1].trim_start_matches('u').parse().unwrap();
            if uid >= nodes.len() {
                nodes.resize_with(uid + 1, || crate::graph::Node {
                    seq: Vec::new(), sum: 0.0, nk: 0, alive: false, prof: Vec::new(),
                });
            }
            let seq: Vec<u8> = parts[2].bytes().map(|b| match b {
                b'A' | b'a' => 0,
                b'C' | b'c' => 1,
                b'G' | b'g' => 2,
                b'T' | b't' => 3,
                _ => 4,
            }).collect();
            let mut dp = 0.0f64;
            for tok in &parts[3..] {
                if let Some(v) = tok.strip_prefix("dp:f:") {
                    dp = v.parse().unwrap_or(0.0);
                }
            }
            let slen = seq.len();
            nodes[uid] = crate::graph::Node { seq, sum: dp, nk: slen.saturating_sub(k - 1).max(1) as u32, alive: true, prof: Vec::new() };
        } else if l.starts_with("L\t") {
            let parts: Vec<&str> = l.split('\t').collect();
            if parts.len() >= 6 {
                if let Some(ov_s) = parts[5].strip_suffix('M') {
                    if let Ok(ov) = ov_s.parse::<usize>() {
                        if ov > 0 { k = ov + 1; }
                    }
                }
            }
        }
    }
    for nd in &mut nodes {
        if nd.alive {
            nd.nk = nd.seq.len().saturating_sub(k - 1).max(1) as u32;
            nd.sum *= nd.nk as f64;
        }
    }
    let nn = nodes.len();
    Graph { nodes, adj: vec![Vec::new(); 2 * nn], k, uloc: Vec::new(), unk: Vec::new() }
}

pub fn load_paths_for_recs(
    recs: &[(String, Vec<u8>)],
    paths_tsv: &str,
    k: usize,
) -> Vec<(String, Vec<(u32, bool)>, Vec<u32>)> {
    use std::io::{BufRead, BufReader};
    let mut pmap: HashMap<String, Vec<(u32, bool)>> = HashMap::new();
    if let Ok(file) = std::fs::File::open(paths_tsv) {
        for line in BufReader::new(file).lines() {
            let l = line.unwrap();
            let parts: Vec<&str> = l.split('\t').collect();
            if parts.len() < 2 { continue; }
            let mut ns = Vec::new();
            for tok in parts[1].split(',') {
                let id_ori = tok.split(':').next().unwrap_or("");
                if id_ori.len() >= 2 {
                    let rev = id_ori.ends_with('-');
                    if let Ok(u) = id_ori[..id_ori.len() - 1].parse::<u32>() {
                        ns.push((u, rev));
                    }
                }
            }
            pmap.insert(parts[0].to_string(), ns);
        }
    }
    let km1 = k.saturating_sub(1) as u32;
    recs.iter()
        .map(|(nm, _)| {
            let nodes = pmap.get(nm).cloned().unwrap_or_default();
            let ovls = if nodes.len() > 1 { vec![km1; nodes.len() - 1] } else { Vec::new() };
            (nm.clone(), nodes, ovls)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::Node;

    #[test]
    fn test_m0_tables_do_not_depend_on_read_order() {
        // Two contigs share an identical 700-bp repeat, so pairs inside it tie between the copies.  The same pairs
        // in reverse order must give the same tables (the tie-break used to be seeded by the pair index).
        let mut seed = 0x0123_4567_89AB_CDEFu64;
        let mut mk_seq = |len: usize| -> Vec<u8> {
            let mut s = vec![0u8; len];
            for b in &mut s {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                *b = ((seed >> 62) & 3) as u8;
            }
            s
        };
        let rep = mk_seq(700);
        let mut c0 = mk_seq(500);
        c0.extend_from_slice(&rep);
        c0.extend(mk_seq(500));
        let mut c1 = mk_seq(500);
        c1.extend_from_slice(&rep);
        c1.extend(mk_seq(500));
        let rc = |v: &[u8]| -> Vec<u8> { v.iter().rev().map(|&b| 3 - b).collect() };
        let mut pairs: Vec<(Vec<u8>, Vec<u8>)> = Vec::new();
        for i in 0..40 {
            let st = 500 + 5 * i; // inside the repeat: r1 [st, st+150), r2 ends at st+350
            pairs.push((c0[st..st + 150].to_vec(), rc(&c0[st + 200..st + 350])));
        }
        for i in 0..10 {
            let st = 50 + 20 * i; // unique flank of c1
            pairs.push((c1[st..st + 150].to_vec(), rc(&c1[st + 150..st + 300])));
        }
        let pack = |pairs: &[(Vec<u8>, Vec<u8>)]| -> Reads {
            let (mut pk, mut off, mut lens, mut nb) = (Vec::new(), Vec::new(), Vec::new(), 0usize);
            for (a, b) in pairs {
                for s in [a, b] {
                    off.push(nb as u64);
                    for &x in s.iter() {
                        if nb & 31 == 0 { pk.push(0u64); }
                        *pk.last_mut().unwrap() |= (x as u64) << (2 * (nb & 31));
                        nb += 1;
                    }
                    lens.push(s.len() as u16);
                }
            }
            Reads { seq: pk, q2: Vec::new(), off, lens, nmask: vec![0u64; (nb + 63) / 64 + 1], has_n: false, active_pair: Vec::new(), retired_read: Vec::new(), q2_file: None, q2_words: 0,
                    pair_sample: vec![0; pairs.len()], nsamples: 1, read_len: 150, nbases: nb }
        };
        let g = Graph {
            nodes: vec![
                Node { seq: c0.clone(), sum: 100.0, nk: 1582, alive: true, prof: Vec::new() },
                Node { seq: c1.clone(), sum: 100.0, nk: 1582, alive: true, prof: Vec::new() },
            ],
            adj: vec![vec![]; 4],
            k: 119,
            uloc: Vec::new(),
            unk: Vec::new(),
        };
        let fwd = map_reads_m0(&g, &[], &[], &[], &pack(&pairs), 2, 0.95, 75);
        let mut rev = pairs.clone();
        rev.reverse();
        let bwd = map_reads_m0(&g, &[], &[], &[], &pack(&rev), 2, 0.95, 75);
        assert_eq!(fwd.frags, bwd.frags);
        assert_eq!(fwd.reads, bwd.reads);
        assert_eq!(fwd.trim_bp, bwd.trim_bp);
        assert_eq!(fwd.full_bp, bwd.full_bp);
        assert_eq!(fwd.pe_links, bwd.pe_links);
        // the tied pairs are still spread over both copies (unbiased tie-break), not all on one
        assert!(fwd.frags[0][0] >= 5 && fwd.frags[1][0] >= 15, "frags {:?}", fwd.frags);
        assert_eq!(fwd.frags[0][0] + fwd.frags[1][0], 50);
    }

    #[test]
    fn test_m0_mapper_snv_indel_softclip_and_fragment_counting() {
        let mut seed = 0xDEAD_BEEF_1234_5678u64;
        let mut mk_seq = |len: usize| -> Vec<u8> {
            let mut s = vec![0u8; len];
            for b in &mut s {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                *b = ((seed >> 62) & 3) as u8;
            }
            s
        };
        let u0_seq = mk_seq(1200);
        let u1_seq = mk_seq(1200);
        let g = Graph {
            nodes: vec![
                Node { seq: u0_seq.clone(), sum: 100.0, nk: 1082, alive: true, prof: Vec::new() },
                Node { seq: u1_seq.clone(), sum: 100.0, nk: 1082, alive: true, prof: Vec::new() },
            ],
            adj: vec![vec![]; 4],
            k: 119,
            uloc: Vec::new(),
            unk: Vec::new(),
        };
        // Pair 0 (sample 0): concordant on u0 with 2 SNVs in R1 and a 1-bp deletion in R2!
        let mut p0_r1 = u0_seq[100..250].to_vec();
        p0_r1[40] = (p0_r1[40] + 1) & 3;
        p0_r1[95] = (p0_r1[95] + 2) & 3;
        let mut p0_r2_fwd = u0_seq[300..451].to_vec();
        p0_r2_fwd.remove(75);
        let p0_r2: Vec<u8> = p0_r2_fwd.iter().rev().map(|&b| 3 - b).collect();

        // Pair 1 (sample 1): cross-unitig PE link u0 -> u1, with noisy 3'-tail on R1 (soft-clip rescue!)
        let mut p1_r1 = u0_seq[900..1100].to_vec();
        for i in 165..200 { p1_r1[i] = (p1_r1[i] + 1) & 3; } // 35-bp noisy 3'-tail
        let p1_r2: Vec<u8> = u1_seq[50..200].iter().rev().map(|&b| 3 - b).collect();

        let seqs = vec![p0_r1, p0_r2, p1_r1, p1_r2];
        let mut pk = Vec::new();
        let mut off = Vec::new();
        let mut lens = Vec::new();
        let mut nb = 0usize;
        for s in &seqs {
            off.push(nb as u64);
            for &b in s {
                if nb & 31 == 0 { pk.push(0u64); }
                *pk.last_mut().unwrap() |= (b as u64) << (2 * (nb & 31));
                nb += 1;
            }
            lens.push(s.len() as u16);
        }
        let reads = Reads {
            seq: pk, q2: Vec::new(),
            off,
            lens,
            nmask: vec![0u64; (nb + 63) / 64 + 1],
            has_n: false,
            active_pair: Vec::new(), retired_read: Vec::new(), q2_file: None, q2_words: 0,
            pair_sample: vec![0, 1],
            nsamples: 2,
            read_len: 150,
            nbases: nb,
        };
        let recs = vec![("ctg0".to_string(), u0_seq), ("ctg1".to_string(), u1_seq)];
        let paths = vec![
            ("ctg0".to_string(), vec![(0, false)], vec![]),
            ("ctg1".to_string(), vec![(1, false)], vec![]),
        ];
        let prof = map_reads_m0(&g, &recs, &paths, &[], &reads, 2, 0.95, 75);
        assert_eq!(prof.ctg_frags[0][0], 1, "concordant pair = 1 physical fragment");
        assert_eq!(prof.ctg_reads[0][0], 2, "both 2-SNV R1 and 1-bp-del R2 must align");
        assert_eq!(prof.frags[0][0], 1);
        assert_eq!(prof.insert_med[0] as i32, 350);
        // Pair 1: noisy 3'-tail R1 rescued by minimap2_softclip -> links u0 -> u1 in sample 1!
        assert_eq!(prof.frags[0][1], 1);
        assert_eq!(prof.frags[1][1], 1);
        assert_eq!(prof.pe_links[0].len(), 0);
        assert_eq!(prof.pe_links[1].len(), 1);
    }

    #[test]
    fn test_m0_pe95_projection_after_5prime_clip() {
        // c14 §1.7 regression test: polish() clips `tl` bp off contig 5' end after gfa_paths was built;
        // build_ctg_spans + map_reads_m0 must shift unitig spans by `tl` so pe95 links & bp project accurately.
        let mut seed = 0xCAFE_BABE_9876_5432u64;
        let mut mk_seq = |len: usize| -> Vec<u8> {
            let mut s = vec![0u8; len];
            for b in &mut s {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                *b = ((seed >> 62) & 3) as u8;
            }
            s
        };
        let k = 31usize;
        let km1 = k - 1;
        // Construct 3-unitig path u0 -> u1 -> u2 sharing exact (k-1)-bp overlaps:
        // raw contig spans: u0=[0..500), u1=[470..970), u2=[940..1440) (total raw len 1440)
        let raw_ctg = mk_seq(1440);
        let u0 = raw_ctg[0..500].to_vec();
        let u1 = raw_ctg[470..970].to_vec();
        let u2 = raw_ctg[940..1440].to_vec();
        let g = Graph {
            nodes: vec![
                Node { seq: u0, sum: 50.0, nk: 470, alive: true, prof: Vec::new() },
                Node { seq: u1, sum: 50.0, nk: 470, alive: true, prof: Vec::new() },
                Node { seq: u2, sum: 50.0, nk: 470, alive: true, prof: Vec::new() },
            ],
            adj: vec![vec![]; 6],
            k,
            uloc: Vec::new(),
            unk: Vec::new(),
        };
        // Simulate polish() 5'-clipping 260 bp off the contig (clipped contig = raw_ctg[260..1440]):
        // Clipped unitig spans: u0=[0..240), u1=[210..710), u2=[680..1180)
        let tl = 260usize;
        let clipped_ctg = raw_ctg[tl..].to_vec();
        // Paired-end fragment truly bridging u1 -> u2:
        // R1 at raw [520..670) -> clipped [260..410) (strictly inside u1; WITHOUT tl shift, [260..410) falls in u0!)
        // R2 (rc) at raw [1000..1150) -> clipped [740..890) (strictly inside u2; WITHOUT tl shift, [740..890) falls in u1!)
        let r1 = clipped_ctg[260..410].to_vec();
        let r2: Vec<u8> = clipped_ctg[740..890].iter().rev().map(|&b| 3 - b).collect();
        let seqs = vec![r1, r2];
        let mut pk = Vec::new();
        let mut off = Vec::new();
        let mut lens = Vec::new();
        let mut nb = 0usize;
        for s in &seqs {
            off.push(nb as u64);
            for &b in s {
                if nb & 31 == 0 { pk.push(0u64); }
                *pk.last_mut().unwrap() |= (b as u64) << (2 * (nb & 31));
                nb += 1;
            }
            lens.push(s.len() as u16);
        }
        let reads = Reads {
            seq: pk, q2: Vec::new(),
            off,
            lens,
            nmask: vec![0u64; (nb + 63) / 64 + 1],
            has_n: false,
            active_pair: Vec::new(), retired_read: Vec::new(), q2_file: None, q2_words: 0,
            pair_sample: vec![0],
            nsamples: 1,
            read_len: 150,
            nbases: nb,
        };
        let recs = vec![("ctg0".to_string(), clipped_ctg)];
        let paths = vec![(
            "ctg0".to_string(),
            vec![(0u32, false), (1u32, false), (2u32, false)],
            vec![km1 as u32, km1 as u32],
        )];
        let prof = map_reads_m0(&g, &recs, &paths, &[tl], &reads, 2, 0.95, 75);
        assert_eq!(prof.reads[0][0], 0, "u0 must get 0 reads after 5'-clip offset correction");
        assert_eq!(prof.reads[1][0], 1, "R1 must project onto u1");
        assert_eq!(prof.reads[2][0], 1, "R2 must project onto u2");
        let expected_key = lkey(exit_end(1, false), entry_end(2, false));
        assert_eq!(prof.pe_links[0].get(&expected_key).copied(), Some(1), "pe95 link must be u1+ -> u2+");
        assert_eq!(prof.pe_links[0].len(), 1);

        // Contrast: without trim_left (&[]), the unshifted spans misproject R1->u0 and R2->u1!
        let prof_unshifted = map_reads_m0(&g, &recs, &paths, &[], &reads, 2, 0.95, 75);
        assert_eq!(prof_unshifted.pe_links[0].get(&expected_key).copied(), None);
    }
}

#[cfg(test)]
mod banded_ed_tests {
    use super::*;
    #[test]
    fn test_banded_ed_neon_parity() {
        let mut rng: u64 = 0x1234_5678_9abc_def0;
        let mut next = || -> u64 {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            rng >> 32
        };
        let mut p1 = Vec::new();
        let mut c1 = Vec::new();
        let mut p2 = Vec::new();
        let mut c2 = Vec::new();
        for case in 0..2000 {
            let m = 1 + (next() as usize % 260);
            let delta = (next() as isize % 15) - 7;
            let n = (m as isize + delta).max(1) as usize;
            let max_ed = 1 + (next() as usize % 9);
            let mut rseq: Vec<u8> = (0..n).map(|_| (next() % 5) as u8).collect();
            let mut qry: Vec<u8> = if case % 2 == 0 {
                // Near-copy with random substitutions & indels
                let mut q = rseq[..m.min(n)].to_vec();
                while q.len() < m { q.push((next() % 4) as u8); }
                let nmut = next() as usize % (max_ed + 4);
                for _ in 0..nmut {
                    let pos = next() as usize % q.len();
                    match next() % 3 {
                        0 => q[pos] = (next() % 5) as u8,
                        1 if q.len() > 2 => { q.remove(pos); }
                        _ => { q.insert(pos, (next() % 4) as u8); }
                    }
                }
                q
            } else {
                (0..m).map(|_| (next() % 5) as u8).collect()
            };
            if case < 20 {
                // Edge cases: very short queries/refs
                qry.truncate(1 + (case % 5));
                rseq.truncate(1 + ((case * 3) % 7));
            }
            let got = banded_ed(&qry, &rseq, max_ed, &mut p1, &mut c1);
            let exp = banded_ed_scalar(&qry, &rseq, max_ed, &mut p2, &mut c2);
            assert_eq!(got, exp, "case={} m={} n={} max_ed={}", case, qry.len(), rseq.len(), max_ed);
        }
    }
}
