// retire.rs: Multi-k Interior-Read Compression / Retirement (v4.7).
//
// After cleaning the unitig graph at stage k_t (e.g. k=31, 49, 73), any active read r
// (no interior N's, trimmed ACGT len >= k_max) that is an EXACT 0-mismatch interior
// substring of a surviving unitig U (start >= MARGIN and start + len + MARGIN <= |U|)
// is retired from subsequent multi-k k-mer counting, mercy, and stitch_dead_ends via a
// 1-bit bitset on Reads.
//
// For each remaining k' > k_t in klist, we compute the EXACT per-32bp-block k'-mer
// coverage contributed by the retired reads (via exact difference array
// diff[start] += 1; diff[start + rlen - k' + 1] -= 1), eliminating ramp-zone bias.
// RetiredPool emits weighted super-k-mers (tag=3) at each subsequent k' without FORCED,
// and drops each k''s coverage array once consumed. Retired bits are cleared before
// final map_reads / polish / m0 / readpaths.

use crate::graph::Graph;
use crate::io::{par_fold, Reads};
use crate::peel::FastU64Map;
use std::time::Instant;

const K_SEED: usize = 31;
const W_MIN: usize = 32;
pub const RETIRE_MARGIN: usize = 24;
const BLK_SHIFT: usize = 5; // 32-bp coverage blocks

#[inline(always)]
fn mix64(mut x: u64) -> u64 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

#[inline(always)]
fn pack_val(uid: usize, pos: usize, ori: u8) -> u64 {
    ((uid as u64) << 32) | ((pos as u64) << 1) | (ori as u64)
}

#[inline(always)]
fn unpack_val(v: u64) -> (usize, usize, u8) {
    ((v >> 32) as usize, ((v >> 1) & 0x7FFF_FFFF) as usize, (v & 1) as u8)
}

/// Compact pool of unitig sequences that absorbed retired interior reads,
/// storing exact per-32bp-block k'-mer coverage for each remaining k' in klist.
#[derive(Default)]
pub struct RetiredPool {
    /// 2-bit packed bases of all retired unitigs (4 bases per byte, 0..3).
    pub seq_bytes: Vec<u8>,
    pub seq_off: Vec<usize>,
    pub seq_len: Vec<u32>,
    /// Per-remaining-k exact 32-bp block k-mer coverage: (k_val, flat cov_blks, cov_off per unitig).
    pub k_covs: Vec<(usize, Vec<u16>, Vec<usize>)>,
    pub total_bp: usize,
    pub total_retired_reads: usize,
}

impl RetiredPool {
    pub fn is_empty(&self) -> bool {
        self.seq_len.is_empty()
    }
    pub fn len(&self) -> usize {
        self.seq_len.len()
    }
    /// Find the k_covs entry index for `k`.
    #[inline]
    pub fn k_slot(&self, k: usize) -> Option<usize> {
        self.k_covs.iter().position(|(kv, _, _)| *kv == k)
    }
    /// Drop coverage blocks for `k` after stage `k` finishes.
    pub fn drop_k(&mut self, k: usize) {
        if let Some(pos) = self.k_slot(k) {
            self.k_covs.remove(pos);
        }
    }
    #[inline]
    pub fn cov_slice_for_slot(&self, kslot: usize, idx: usize) -> &[u16] {
        let (_, ref blks, ref offs) = self.k_covs[kslot];
        let a = offs[idx];
        let b = if idx + 1 < offs.len() { offs[idx + 1] } else { blks.len() };
        &blks[a..b]
    }
    fn push_seq(&mut self, seq: &[u8]) {
        let len = seq.len();
        self.seq_off.push(self.seq_bytes.len());
        self.seq_len.push(len as u32);
        let nbytes = (len + 3) >> 2;
        self.seq_bytes.reserve(nbytes);
        let mut i = 0;
        while i + 4 <= len {
            let b = unsafe {
                (*seq.get_unchecked(i))
                    | (*seq.get_unchecked(i + 1) << 2)
                    | (*seq.get_unchecked(i + 2) << 4)
                    | (*seq.get_unchecked(i + 3) << 6)
            };
            self.seq_bytes.push(b);
            i += 4;
        }
        if i < len {
            let mut b = 0u8;
            let mut sh = 0u32;
            while i < len {
                b |= seq[i] << sh;
                sh += 2;
                i += 1;
            }
            self.seq_bytes.push(b);
        }
        self.total_bp += len;
    }
    #[inline]
    pub fn get_seq_into(&self, idx: usize, dst: &mut Vec<u8>) {
        let len = self.seq_len[idx] as usize;
        let off = self.seq_off[idx];
        let nbytes = (len + 3) >> 2;
        let packed = &self.seq_bytes[off..off + nbytes];
        dst.clear();
        dst.reserve(len);
        let out = dst.as_mut_ptr();
        let full = len >> 2;
        unsafe {
            for j in 0..full {
                let b = *packed.get_unchecked(j);
                let p = out.add(j << 2);
                *p = b & 3;
                *p.add(1) = (b >> 2) & 3;
                *p.add(2) = (b >> 4) & 3;
                *p.add(3) = (b >> 6) & 3;
            }
            if (len & 3) != 0 {
                let b = *packed.get_unchecked(full);
                let p = out.add(full << 2);
                for r in 0..(len & 3) {
                    *p.add(r) = (b >> (2 * r)) & 3;
                }
            }
            dst.set_len(len);
        }
    }
}

/// Extract canonical 31-mer minimizers in sliding window W_MIN across s[lo..hi].
#[inline]
fn for_minimizers_31<F: FnMut(u64, usize, u8)>(s: &[u8], lo: usize, hi: usize, mut emit: F) {
    if hi < lo + K_SEED {
        return;
    }
    let slice = &s[lo..hi];
    let n = slice.len();
    let nkm = n - K_SEED + 1;
    let mask: u64 = (1u64 << (2 * K_SEED)) - 1;
    let top_sh: u32 = 2 * (K_SEED as u32 - 1);
    let mut fw = 0u64;
    let mut rc = 0u64;
    let mut buf: Vec<(u64, u64, u8)> = Vec::with_capacity(nkm);
    for (i, &b) in slice.iter().enumerate() {
        let bu = b as u64;
        fw = ((fw << 2) | bu) & mask;
        rc = (rc >> 2) | ((3 - bu) << top_sh);
        if i + 1 >= K_SEED {
            let (canon, ori) = if fw <= rc { (fw, 0u8) } else { (rc, 1u8) };
            buf.push((mix64(canon), canon, ori));
        }
    }
    if nkm <= W_MIN {
        let mut best_i = 0usize;
        let mut best_h = buf[0].0;
        for i in 1..nkm {
            if buf[i].0 < best_h {
                best_h = buf[i].0;
                best_i = i;
            }
        }
        emit(buf[best_i].1, lo + best_i, buf[best_i].2);
        return;
    }
    let mut deq: Vec<(usize, u64)> = Vec::with_capacity(nkm);
    let mut head = 0usize;
    let mut last_emitted = usize::MAX;
    for i in 0..nkm {
        let h = buf[i].0;
        while deq.len() > head && deq.last().unwrap().1 > h {
            deq.pop();
        }
        deq.push((i, h));
        if i + 1 >= W_MIN {
            let w_start = i + 1 - W_MIN;
            if deq[head].0 < w_start {
                head += 1;
            }
            let mp = deq[head].0;
            if mp != last_emitted {
                last_emitted = mp;
                emit(buf[mp].1, lo + mp, buf[mp].2);
            }
        }
    }
}

/// Compute the single canonical 31-mer minimizer of a W_MIN-kmer window starting at `start` in `rb`.
#[inline(always)]
fn read_window_minimizer(rb: &[u8], start: usize) -> (u64, usize, u8) {
    let mask: u64 = (1u64 << (2 * K_SEED)) - 1;
    let top_sh: u32 = 2 * (K_SEED as u32 - 1);
    let mut fw = 0u64;
    let mut rc = 0u64;
    let end = start + K_SEED + W_MIN - 1;
    let mut best_h = u64::MAX;
    let mut best_k = 0u64;
    let mut best_pos = start;
    let mut best_ori = 0u8;
    for i in start..end {
        let bu = unsafe { *rb.get_unchecked(i) } as u64;
        fw = ((fw << 2) | bu) & mask;
        rc = (rc >> 2) | ((3 - bu) << top_sh);
        if i + 1 >= start + K_SEED {
            let (canon, ori) = if fw <= rc { (fw, 0u8) } else { (rc, 1u8) };
            let h = mix64(canon);
            if h < best_h {
                best_h = h;
                best_k = canon;
                best_pos = i + 1 - K_SEED;
                best_ori = ori;
            }
        }
    }
    (best_k, best_pos, best_ori)
}

#[inline(always)]
fn eq_rc(rb: &[u8], u_slice: &[u8]) -> bool {
    let n = rb.len();
    debug_assert_eq!(n, u_slice.len());
    for i in 0..n {
        if unsafe { *rb.get_unchecked(i) + *u_slice.get_unchecked(n - 1 - i) } != 3 {
            return false;
        }
    }
    true
}

/// Retire strictly-interior, exact 0-mismatch active reads onto surviving unitigs of `g`,
/// accumulating exact per-32bp-block k'-mer coverage for each `k'` in `future_ks`.
pub fn retire_interior_reads(
    g: &Graph,
    reads: &mut Reads,
    pool: &mut RetiredPool,
    k_cur: usize,
    future_ks: &[usize],
    threads: usize,
) -> usize {
    let t0 = Instant::now();
    let Some(&k_max) = future_ks.iter().max() else {
        return 0;
    };
    let min_rlen = k_max.max(K_SEED + W_MIN);
    let min_ulen = min_rlen + 2 * RETIRE_MARGIN;

    // Ensure k_covs has an entry for every k' in future_ks
    for &fk in future_ks {
        if pool.k_slot(fk).is_none() {
            pool.k_covs.push((fk, Vec::new(), Vec::new()));
        }
    }

    // 1. Collect candidate unitig indices
    let mut cand_nodes: Vec<usize> = Vec::new();
    let mut est_mins = 0usize;
    for (uid, node) in g.nodes.iter().enumerate() {
        if node.alive && node.seq.len() >= min_ulen {
            cand_nodes.push(uid);
            est_mins += (node.seq.len() - 2 * RETIRE_MARGIN) / (W_MIN / 2) + 2;
        }
    }
    if cand_nodes.is_empty() {
        return 0;
    }

    // 2. Parallel minimizer extraction on candidate unitigs
    let per_thread_mins: Vec<Vec<(u64, u64)>> = par_fold(
        cand_nodes.len(),
        256,
        threads,
        Vec::<(u64, u64)>::new,
        |out, a, b| {
            for ci in a..b {
                let seq = &g.nodes[cand_nodes[ci]].seq;
                let lo = RETIRE_MARGIN;
                let hi = seq.len() - RETIRE_MARGIN;
                for_minimizers_31(seq, lo, hi, |ck, pos, ori| {
                    out.push((ck, pack_val(ci, pos, ori)));
                });
            }
        },
    );
    let total_mins: usize = per_thread_mins.iter().map(|v| v.len()).sum();
    let mut idx_map = FastU64Map::with_capacity(total_mins.max(est_mins));
    for v in per_thread_mins {
        for (ck, val) in v {
            idx_map.insert_unique(ck, val);
        }
    }

    // 3. Parallel 1-probe scan over active reads
    let nr = reads.n();
    if reads.retired_read.is_empty() {
        reads.retired_read = vec![0u64; (nr + 63) >> 6];
    }
    let hits_per_thread: Vec<Vec<(u32, u32, u32, u16)>> = par_fold(
        nr,
        4096,
        threads,
        Vec::<(u32, u32, u32, u16)>::new,
        |out, a, b| {
            let mut rb = Vec::with_capacity(256);
            for r in a..b {
                if !reads.is_active(r) {
                    continue;
                }
                let rlen = reads.lens[r] as usize;
                if rlen < min_rlen {
                    continue;
                }
                reads.get_into(r, &mut rb);
                let mut lo = 0usize;
                while lo < rlen && rb[lo] > 3 {
                    lo += 1;
                }
                let mut hi = rlen;
                while hi > lo && rb[hi - 1] > 3 {
                    hi -= 1;
                }
                let rslice = &rb[lo..hi];
                let slen = rslice.len();
                if slen < min_rlen || rslice.iter().any(|&c| c > 3) {
                    continue;
                }
                let w_start = (slen - (K_SEED + W_MIN - 1)) / 2;
                let (ck, rpos, rori) = read_window_minimizer(rslice, w_start);
                let Some(val) = idx_map.get(ck) else {
                    continue;
                };
                if val == u64::MAX {
                    continue;
                }
                let (ci, upos, uori) = unpack_val(val);
                let useq = &g.nodes[cand_nodes[ci]].seq;
                let ulen = useq.len();
                let same_strand = uori == rori;
                let start = if same_strand {
                    if upos < rpos {
                        continue;
                    }
                    upos - rpos
                } else {
                    let rev_rpos = slen - K_SEED - rpos;
                    if upos < rev_rpos {
                        continue;
                    }
                    upos - rev_rpos
                };
                if start < RETIRE_MARGIN || start + slen + RETIRE_MARGIN > ulen {
                    continue;
                }
                let ok = if same_strand {
                    rslice == &useq[start..start + slen]
                } else {
                    eq_rc(rslice, &useq[start..start + slen])
                };
                if ok {
                    out.push((r as u32, ci as u32, start as u32, slen as u16));
                }
            }
        },
    );
    drop(idx_map);

    // 4. Mark retired_read bitset and group hits by candidate unitig
    let mut counts: Vec<u32> = vec![0; cand_nodes.len()];
    let mut newly_retired = 0usize;
    for tv in &hits_per_thread {
        for &(r, ci, _, _) in tv {
            let ri = r as usize;
            reads.retired_read[ri >> 6] |= 1u64 << (ri & 63);
            counts[ci as usize] += 1;
            newly_retired += 1;
        }
    }
    if newly_retired == 0 {
        return 0;
    }

    let mut active_ci: Vec<usize> = Vec::new();
    let mut ci_to_ai: Vec<u32> = vec![u32::MAX; cand_nodes.len()];
    let mut offs: Vec<usize> = Vec::new();
    let mut cur = 0usize;
    for (ci, &cnt) in counts.iter().enumerate() {
        if cnt > 0 {
            ci_to_ai[ci] = active_ci.len() as u32;
            active_ci.push(ci);
            offs.push(cur);
            cur += cnt as usize;
        }
    }
    offs.push(cur);
    let mut flat_spans: Vec<(u32, u16)> = vec![(0, 0); cur];
    let mut curs = offs[..active_ci.len()].to_vec();
    for tv in hits_per_thread {
        for (_, ci, start, rlen) in tv {
            let ai = ci_to_ai[ci as usize] as usize;
            let p = curs[ai];
            flat_spans[p] = (start, rlen);
            curs[ai] = p + 1;
        }
    }

    // 5. Compute exact per-32bp-block k'-mer coverage for each future k'!
    let mut diff: Vec<i32> = Vec::new();
    let mut cov_blk: Vec<u16> = Vec::new();
    for (ai, &ci) in active_ci.iter().enumerate() {
        let seq = &g.nodes[cand_nodes[ci]].seq;
        let ulen = seq.len();
        pool.push_seq(seq);
        let spans = &flat_spans[offs[ai]..offs[ai + 1]];
        for &fk in future_ks {
            let kslot = pool.k_slot(fk).unwrap();
            let nkm = ulen.saturating_sub(fk - 1);
            let nblks = (nkm + (1 << BLK_SHIFT) - 1) >> BLK_SHIFT;
            diff.clear();
            diff.resize(nkm + 1, 0);
            for &(st, rl) in spans {
                let s = st as usize;
                let rlu = rl as usize;
                if rlu >= fk {
                    let e = (s + rlu - fk + 1).min(nkm);
                    if s < e {
                        diff[s] += 1;
                        diff[e] -= 1;
                    }
                }
            }
            cov_blk.clear();
            cov_blk.resize(nblks, 0);
            let mut cur_d = 0i32;
            for b in 0..nblks {
                let lo = b << BLK_SHIFT;
                let hi = (lo + (1 << BLK_SHIFT)).min(nkm);
                let mut sum_d = 0u64;
                let mut max_d = 0i32;
                for p in lo..hi {
                    cur_d += diff[p];
                    let d = cur_d.max(0);
                    sum_d += d as u64;
                    if d > max_d {
                        max_d = d;
                    }
                }
                let blen = (hi - lo) as u64;
                let avg = if max_d > 0 {
                    ((sum_d + blen / 2) / blen).max(1)
                } else {
                    0
                };
                cov_blk[b] = avg.min(u16::MAX as u64) as u16;
            }
            let (_, ref mut blks, ref mut koffs) = pool.k_covs[kslot];
            koffs.push(blks.len());
            blks.extend_from_slice(&cov_blk);
        }
    }
    pool.total_retired_reads += newly_retired;
    eprintln!(
        "[retire k={}] retired {} reads (total {}/{} = {:.1}%) into {} unitigs ({:.1} Mbp pool) in {:.2}s",
        k_cur,
        newly_retired,
        pool.total_retired_reads,
        nr,
        100.0 * pool.total_retired_reads as f64 / nr.max(1) as f64,
        active_ci.len(),
        pool.total_bp as f64 / 1e6,
        t0.elapsed().as_secs_f64()
    );
    newly_retired
}
