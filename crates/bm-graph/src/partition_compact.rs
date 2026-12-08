// BCALM2-style Minimizer-Partitioned Unitig Compaction + Graph-Based Mercy:
//   - Bounds Peak RSS on deep 12+ Gbp metagenomes from 103 GB -> <= 18-22 GB with 100% mathematical
//     de Bruijn graph equivalence!
//   - Phase 1: Exact chunked junction pre-filter (`junc_check_set` <= 1.2 GB RAM).
//   - Phase 2: Minimizer-bucketed (`SK_BUCKS = 4096`) L2-cache-resident counting + in-bucket
//              degree-(1,1) interior compaction into 2-bit packed `SegStore` (~0.25 B/bp).
//   - Phase 3: Boundary-only cross-bucket segment glue -> exact maximal `Graph`.
//   - Phase 4: Exact graph-based mercy (`dead_bl` + `dead_map` + `GapCheckSet` + mini-table splice).

use crate::graph::{build_graph, Graph, Node};
use crate::io::{par_fold, par_sort_by, FlatSeqs, Reads};
use crate::kmer::{Kctx, Km, Okm};
use crate::table::{
    bridge_poisson_phred_llr, emit_seq_superkmers, for_kmers, mix32, FTable, LocalMap, Shard,
    TableMode, COUNT_MASK, FORCED, L2_BLOOM_BITS, L2_BLOOM_MASK, SK_BMASK, SK_BUCKS, SK_MAX_LEN,
};
use crate::unitig::{build_unitigs, least_rotation, rc_less};
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicU8, Ordering::Relaxed};
use std::sync::Mutex;
use std::time::Instant;

#[inline(always)]
pub fn kmer_min_buck<const N: usize>(km: &Km<N>, c: &Kctx) -> usize {
    let k = c.k;
    let min_m: usize = if k <= 31 { 9 } else { 12 };
    let min_mask: u32 = (1u32 << (2 * min_m)) - 1;
    let min_top_shift: u32 = 2 * (min_m as u32 - 1);
    let mut fw = 0u32;
    let mut rc = 0u32;
    let mut best = u32::MAX;
    for i in 0..k {
        let bu = km.base(i, c) as u32;
        fw = ((fw << 2) | bu) & min_mask;
        rc = (rc >> 2) | ((3 - bu) << min_top_shift);
        if i + 1 >= min_m {
            let canon = if fw < rc { fw } else { rc };
            let h = mix32(canon);
            if h < best {
                best = h;
            }
        }
    }
    (best as usize) & SK_BMASK
}

#[inline(always)]
fn out_bits(a: u8, o: u8) -> u8 {
    if o == 0 {
        a & 15
    } else {
        let p = a >> 4;
        ((p & 1) << 3) | ((p & 2) << 1) | ((p & 4) >> 1) | ((p & 8) >> 3)
    }
}

#[inline(always)]
fn in_deg(a: u8, o: u8) -> u32 {
    if o == 0 {
        (a >> 4).count_ones()
    } else {
        (a & 15).count_ones()
    }
}

#[inline(always)]
fn dead_hash<const M: usize>(key: &Km<M>) -> u64 {
    let mut x = key.0[0];
    let mut j = 1;
    while j < M {
        x = x.rotate_left(17) ^ key.0[j];
        j += 1;
    }
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

// --- Compact 2-bit packed Segment Store (~0.25 B/bp + 24 B/seg) ---

#[derive(Clone, Copy)]
struct SegMeta {
    off: u64,       // base offset in 2-bit word buffer
    sum: u64,       // exact sum of k-mer counts along segment
    len: u32,       // sequence length in bp (>= k)
    left_mask: u8,  // 4-bit outgoing mask from left end (Okm(first).flip())
    right_mask: u8, // 4-bit outgoing mask from right end (Okm(last))
    _pad: u16,
}

#[derive(Default)]
struct SegStore {
    words: Vec<u64>,
    nbases: u64,
    metas: Vec<SegMeta>,
}

impl SegStore {
    #[inline]
    fn push_seq(&mut self, seq: &[u8], sum: u64, left_mask: u8, right_mask: u8) {
        let off = self.nbases;
        let len = seq.len();
        let end_bases = off + len as u64;
        let need_words = ((end_bases + 31) >> 5) as usize;
        if self.words.len() < need_words {
            self.words.resize(need_words, 0);
        }
        let mut pos = off;
        for &b in seq {
            let w = (pos >> 5) as usize;
            let sh = ((pos & 31) << 1) as u32;
            unsafe {
                *self.words.get_unchecked_mut(w) |= ((b & 3) as u64) << sh;
            }
            pos += 1;
        }
        self.nbases = end_bases;
        self.metas.push(SegMeta {
            off,
            sum,
            len: len as u32,
            left_mask,
            right_mask,
            _pad: 0,
        });
    }

    #[inline(always)]
    fn base_at(&self, pos: u64) -> u8 {
        let w = unsafe { *self.words.get_unchecked((pos >> 5) as usize) };
        ((w >> ((pos & 31) << 1)) & 3) as u8
    }

    #[inline]
    fn extract_kmer<const N: usize>(&self, start_pos: u64, c: &Kctx) -> Km<N> {
        let mut km = Km::<N>::zero();
        for i in 0..c.k {
            km.push_right(self.base_at(start_pos + i as u64), c);
        }
        km
    }

    #[inline]
    fn append_range(&self, start_pos: u64, len: usize, rev: bool, out: &mut Vec<u8>) {
        out.reserve(len);
        if !rev {
            for i in 0..len {
                out.push(self.base_at(start_pos + i as u64));
            }
        } else {
            for i in (0..len).rev() {
                out.push(3 - self.base_at(start_pos + i as u64));
            }
        }
    }

    fn merge_from(&mut self, other: SegStore) {
        if other.metas.is_empty() {
            return;
        }
        // Word-align self.nbases before extending words so we can bulk-copy u64 words directly!
        let aligned_off = (self.nbases + 31) & !31;
        let word_off = (aligned_off >> 5) as usize;
        if self.words.len() < word_off {
            self.words.resize(word_off, 0);
        }
        self.words.extend_from_slice(&other.words);
        self.nbases = aligned_off + other.nbases;
        self.metas.reserve(other.metas.len());
        for mut m in other.metas {
            m.off += aligned_off;
            self.metas.push(m);
        }
    }
}

// --- Phase 1: Exact Chunked Junction Pre-Filter ---

fn filter_junctions_exact<const N: usize>(
    reads: &Reads,
    junc: &FlatSeqs,
    prev_k: usize,
    k: usize,
    junc_sup: usize,
    threads: usize,
) -> FlatSeqs {
    let nj = junc.len();
    if nj == 0 {
        return FlatSeqs::default();
    }
    let c = Kctx::new(k);
    let mut accepted = vec![false; nj];
    let chunk_sz: usize = if k <= 31 { 12_000_000 } else { 16_000_000 };
    const NSH: usize = 256;

    let mut c_lo = 0usize;
    while c_lo < nj {
        let c_hi = (c_lo + chunk_sz).min(nj);
        // 1. Collect unique check-kmers (p + prev_k < k) in [c_lo..c_hi)
        let sh_vecs: Vec<Vec<Vec<Km<N>>>> = par_fold(
            c_hi - c_lo,
            2048,
            threads,
            || (0..NSH).map(|_| Vec::new()).collect::<Vec<_>>(),
            |sh, a, b| {
                let mut sb = Vec::new();
                for idx in a..b {
                    junc.get_into(c_lo + idx, &mut sb);
                    for_kmers::<N, _>(&sb, &c, |p, x| {
                        if p + prev_k < k {
                            let key = x.canon().0;
                            let h = key.hash();
                            sh[(h as usize) & (NSH - 1)].push(key);
                        }
                    });
                }
            },
        );

        let mut shard_keys: Vec<Vec<Km<N>>> = (0..NSH).map(|_| Vec::new()).collect();
        let mut shard_seen: Vec<Vec<AtomicU8>> = (0..NSH).map(|_| Vec::new()).collect();
        let mut shard_mask: Vec<usize> = vec![0; NSH];

        let per_sh_in: Vec<Mutex<Vec<Km<N>>>> = (0..NSH).map(|_| Mutex::new(Vec::new())).collect();
        for tv in sh_vecs {
            for (s, v) in tv.into_iter().enumerate() {
                per_sh_in[s].lock().unwrap().extend(v);
            }
        }
        let sh_built: Vec<(Vec<Km<N>>, usize, usize)> = par_fold(
            NSH,
            1,
            threads,
            Vec::new,
            |out, a, b| {
                for s in a..b {
                    let mut v = std::mem::take(&mut *per_sh_in[s].lock().unwrap());
                    v.sort_unstable();
                    v.dedup();
                    let n = v.len();
                    if n == 0 {
                        out.push((s, Vec::new(), 0, 0));
                        continue;
                    }
                    let cap = (n * 10 / 7 + 16).next_power_of_two();
                    let mask = cap - 1;
                    let mut tbl = vec![Km::<N>::empty(); cap];
                    for key in v {
                        let mut i = (key.hash() as usize) & mask;
                        while !tbl[i].is_empty() {
                            i = (i + 1) & mask;
                        }
                        tbl[i] = key;
                    }
                    out.push((s, tbl, mask, n));
                }
            },
        )
        .into_iter()
        .flatten()
        .collect::<Vec<_>>()
        .into_iter()
        .fold(vec![(Vec::new(), 0usize, 0usize); NSH], |mut acc, (s, tbl, mask, n)| {
            acc[s] = (tbl, mask, n);
            acc
        });

        let mut total_uniq = 0usize;
        for (s, (tbl, mask, n)) in sh_built.into_iter().enumerate() {
            total_uniq += n;
            shard_seen[s] = (0..tbl.len()).map(|_| AtomicU8::new(0)).collect();
            shard_keys[s] = tbl;
            shard_mask[s] = mask;
        }
        if total_uniq == 0 {
            c_lo = c_hi;
            continue;
        }

        // Build 64-byte blocked Bloom filter (<= 64 MB) to accelerate read scan
        let nblk = ((total_uniq * 12) / 512).next_power_of_two().clamp(1024, 1_048_576);
        let blk_mask = nblk - 1;
        let bl_at: Vec<AtomicU64> = (0..nblk * 8).map(|_| AtomicU64::new(0)).collect();
        par_fold(NSH, 4, threads, || (), |_, a, b| {
            for s in a..b {
                for key in &shard_keys[s] {
                    if !key.is_empty() {
                        let h = dead_hash(key);
                        let blk = ((h as usize) & blk_mask) << 3;
                        unsafe {
                            bl_at.get_unchecked(blk + (((h >> 20) as usize) & 7)).fetch_or(1u64 << ((h >> 23) & 63), Relaxed);
                            bl_at.get_unchecked(blk + (((h >> 29) as usize) & 7)).fetch_or(1u64 << ((h >> 32) & 63), Relaxed);
                            bl_at.get_unchecked(blk + (((h >> 38) as usize) & 7)).fetch_or(1u64 << ((h >> 41) & 63), Relaxed);
                        }
                    }
                }
            }
        });
        let bl: Vec<u64> = unsafe {
            let mut v = std::mem::ManuallyDrop::new(bl_at);
            Vec::from_raw_parts(v.as_mut_ptr() as *mut u64, v.len(), v.capacity())
        };

        // 2. Scan reads once to mark seen check-kmers
        par_fold(reads.n(), 4096, threads, || (), |_, a, b| {
            let mut rb = Vec::new();
            for r in a..b {
                if !reads.is_active(r) {
                    continue;
                }
                reads.get_into(r, &mut rb);
                for_kmers::<N, _>(&rb, &c, |_, x| {
                    let key = x.canon().0;
                    let dh = dead_hash(&key);
                    let blk = ((dh as usize) & blk_mask) << 3;
                    let hit = unsafe {
                        ((*bl.get_unchecked(blk + (((dh >> 20) as usize) & 7)) >> ((dh >> 23) & 63))
                            & (*bl.get_unchecked(blk + (((dh >> 29) as usize) & 7)) >> ((dh >> 32) & 63))
                            & (*bl.get_unchecked(blk + (((dh >> 38) as usize) & 7)) >> ((dh >> 41) & 63)))
                            & 1
                    };
                    if hit == 0 {
                        return;
                    }
                    let h = key.hash();
                    let s = (h as usize) & (NSH - 1);
                    let keys = &shard_keys[s];
                    if keys.is_empty() {
                        return;
                    }
                    let mask = shard_mask[s];
                    let mut i = (h as usize) & mask;
                    loop {
                        let kk = unsafe { keys.get_unchecked(i) };
                        if kk == &key {
                            unsafe { shard_seen[s].get_unchecked(i) }.store(1, Relaxed);
                            return;
                        }
                        if kk.is_empty() {
                            return;
                        }
                        i = (i + 1) & mask;
                    }
                });
            }
        });
        drop(bl);

        // 3. Evaluate each junction in [c_lo..c_hi)
        let acc_chunk: Vec<Vec<usize>> = par_fold(c_hi - c_lo, 2048, threads, Vec::new, |out, a, b| {
            let mut sb = Vec::new();
            for idx in a..b {
                let r = c_lo + idx;
                let mut sup = 0usize;
                junc.get_into(r, &mut sb);
                for_kmers::<N, _>(&sb, &c, |p, x| {
                    if p + prev_k < k {
                        let key = x.canon().0;
                        let h = key.hash();
                        let s = (h as usize) & (NSH - 1);
                        let keys = &shard_keys[s];
                        if keys.is_empty() {
                            return;
                        }
                        let mask = shard_mask[s];
                        let mut i = (h as usize) & mask;
                        loop {
                            let kk = unsafe { keys.get_unchecked(i) };
                            if kk == &key {
                                if unsafe { shard_seen[s].get_unchecked(i) }.load(Relaxed) != 0 {
                                    sup += 1;
                                }
                                break;
                            }
                            if kk.is_empty() {
                                break;
                            }
                            i = (i + 1) & mask;
                        }
                    }
                });
                if sup >= junc_sup {
                    out.push(r);
                }
            }
        });
        for v in acc_chunk {
            for r in v {
                accepted[r] = true;
            }
        }
        c_lo = c_hi;
    }

    let mut out = FlatSeqs::default();
    let mut sb = Vec::new();
    let mut n_acc = 0usize;
    for r in 0..nj {
        if accepted[r] {
            junc.get_into(r, &mut sb);
            out.push(&sb);
            n_acc += 1;
        }
    }
    eprintln!("[part k={}] junctions accepted {} of {}", k, n_acc, nj);
    out
}

// --- Phase 2: In-Bucket Compaction Helper ---

struct BucketSolid<const N: usize> {
    keys: Vec<Km<N>>,
    cnt: Vec<u16>,
    obs: Vec<u8>,
    in_adj: Vec<u8>,
    ext_mask: Vec<u8>,
    ht_idx: Vec<u32>,
    ht_mask: usize,
}

impl<const N: usize> BucketSolid<N> {
    fn from_lmap(lmap: &LocalMap<N>, min_c: u16) -> Self {
        let mut keys = Vec::new();
        let mut cnt = Vec::new();
        let mut obs = Vec::new();
        for (i, key) in lmap.keys.iter().enumerate() {
            if key.is_empty() {
                continue;
            }
            let v = lmap.cnt[i];
            if (v & COUNT_MASK) >= min_c || (v & FORCED) != 0 {
                keys.push(*key);
                cnt.push((v & COUNT_MASK).max(1));
                obs.push(lmap.obs[i]);
            }
        }
        let n = keys.len();
        if n == 0 {
            return BucketSolid {
                keys,
                cnt,
                obs,
                in_adj: Vec::new(),
                ext_mask: Vec::new(),
                ht_idx: Vec::new(),
                ht_mask: 0,
            };
        }
        let cap = (n * 10 / 7 + 16).next_power_of_two();
        let ht_mask = cap - 1;
        let mut ht_idx = vec![u32::MAX; cap];
        for (idx, k) in keys.iter().enumerate() {
            let mut slot = (k.hash() as usize) & ht_mask;
            while ht_idx[slot] != u32::MAX {
                slot = (slot + 1) & ht_mask;
            }
            ht_idx[slot] = idx as u32;
        }
        BucketSolid {
            in_adj: vec![0u8; n],
            ext_mask: vec![0u8; n],
            keys,
            cnt,
            obs,
            ht_idx,
            ht_mask,
        }
    }

    #[inline(always)]
    fn find(&self, key: &Km<N>) -> Option<usize> {
        let mut slot = (key.hash() as usize) & self.ht_mask;
        loop {
            let idx = unsafe { *self.ht_idx.get_unchecked(slot) };
            if idx == u32::MAX {
                return None;
            }
            if unsafe { self.keys.get_unchecked(idx as usize) } == key {
                return Some(idx as usize);
            }
            slot = (slot + 1) & self.ht_mask;
        }
    }

    fn compact_bucket(&mut self, buck_id: usize, c: &Kctx, store: &mut SegStore) {
        let n = self.keys.len();
        if n == 0 {
            return;
        }
        let k = c.k;

        // 1. Compute exact in-bucket symmetric adjacency & cross-bucket external masks
        for i in 0..n {
            let ob = self.obs[i];
            if ob == 0 {
                continue;
            }
            let key = self.keys[i];
            let x = Okm::from_key(&key, 0, c);
            let b_left = x.f.base(0, c);
            let b_right = x.f.base(k - 1, c);

            let mut om = ob & 15;
            while om != 0 {
                let bb = om.trailing_zeros() as u8;
                om &= om - 1;
                let (ky, oy) = x.next(bb, c).canon();
                if kmer_min_buck(&ky, c) == buck_id {
                    if let Some(iy) = self.find(&ky) {
                        self.in_adj[i] |= 1u8 << bb;
                        let rev_bit = if oy == 0 { 1u8 << (4 + b_left) } else { 1u8 << (3 - b_left) };
                        self.in_adj[iy] |= rev_bit;
                    }
                } else {
                    self.ext_mask[i] |= 1u8 << bb;
                }
            }
            let mut im = ob >> 4;
            while im != 0 {
                let bb = im.trailing_zeros() as u8;
                im &= im - 1;
                let (kp, op) = x.prev(bb, c).canon();
                if kmer_min_buck(&kp, c) == buck_id {
                    if let Some(ip) = self.find(&kp) {
                        self.in_adj[i] |= 1u8 << (4 + bb);
                        let rev_bit = if op == 0 { 1u8 << b_right } else { 1u8 << (4 + (3 - b_right)) };
                        self.in_adj[ip] |= rev_bit;
                    }
                } else {
                    self.ext_mask[i] |= 1u8 << (4 + bb);
                }
            }
        }

        // 2. Mark segment endpoints: any k-mer with ext_mask != 0 OR in_deg != 1 OR out_deg != 1
        //    (plus self-loops) AND their immediate in-bucket neighbors!
        let mut is_end = vec![false; n];
        for i in 0..n {
            let ab = self.in_adj[i];
            let ex = self.ext_mask[i];
            let od = (ab & 15).count_ones();
            let id = (ab >> 4).count_ones();
            let interior = ex == 0 && od == 1 && id == 1;
            if interior {
                // Check self-loop edge case
                let x = Okm::from_key(&self.keys[i], 0, c);
                let bb = (ab & 15).trailing_zeros() as u8;
                let ky = x.next(bb, c).canon().0;
                if ky != self.keys[i] {
                    continue;
                }
            }
            is_end[i] = true;
            let x = Okm::from_key(&self.keys[i], 0, c);
            let mut om = ab & 15;
            while om != 0 {
                let bb = om.trailing_zeros() as u8;
                om &= om - 1;
                if let Some(iy) = self.find(&x.next(bb, c).canon().0) {
                    is_end[iy] = true;
                }
            }
            let mut im = ab >> 4;
            while im != 0 {
                let bb = im.trailing_zeros() as u8;
                im &= im - 1;
                if let Some(ip) = self.find(&x.prev(bb, c).canon().0) {
                    is_end[ip] = true;
                }
            }
        }

        let mut visited = vec![false; n];
        let mut seq = Vec::with_capacity(256);

        let right_step = |x: &Okm<N>, cur_i: usize, cur_o: u8| -> Option<(Okm<N>, usize, u8, u8)> {
            let ex = self.ext_mask[cur_i];
            if out_bits(ex, cur_o) != 0 {
                return None;
            }
            let ob = out_bits(self.in_adj[cur_i], cur_o);
            if ob.count_ones() != 1 {
                return None;
            }
            let b = ob.trailing_zeros() as u8;
            let y = x.next(b, c);
            let (ky, oy) = y.canon();
            let iy = self.find(&ky)?;
            if iy == cur_i {
                return None;
            }
            if out_bits(self.ext_mask[iy], oy ^ 1) != 0 {
                return None;
            }
            if in_deg(self.in_adj[iy], oy) != 1 {
                return None;
            }
            Some((y, iy, oy, b))
        };

        // 3. Walk linear segments from all is_end k-mers
        for i in 0..n {
            if !is_end[i] || visited[i] {
                continue;
            }
            let ab = self.in_adj[i];
            let ex = self.ext_mask[i];
            let key = self.keys[i];
            for o in 0u8..2 {
                // Only start a walk in direction `o` if we CANNOT continue backwards (left) from (i, o)!
                let left_ex = out_bits(ex, o ^ 1);
                let left_ob = out_bits(ab, o ^ 1);
                let can_go_left = if left_ex == 0 && left_ob.count_ones() == 1 {
                    let b_rev = left_ob.trailing_zeros() as u8;
                    let start_okm = Okm::from_key(&key, o, c);
                    let prev_okm = start_okm.flip().next(b_rev, c);
                    let (kp, op) = prev_okm.canon();
                    if let Some(ip) = self.find(&kp) {
                        ip != i
                            && out_bits(self.ext_mask[ip], op ^ 1) == 0
                            && in_deg(self.in_adj[ip], op) == 1
                    } else {
                        false
                    }
                } else {
                    false
                };
                if can_go_left {
                    continue;
                }
                if visited[i] {
                    break;
                }
                // Walk right from (i, o)
                let start = Okm::from_key(&key, o, c);
                seq.clear();
                for j in 0..k {
                    seq.push(start.f.base(j, c));
                }
                visited[i] = true;
                let mut sum = self.cnt[i] as u64;
                let mut cur_x = start;
                let mut cur_i = i;
                let mut cur_o = o;
                while let Some((y, iy, oy, b)) = right_step(&cur_x, cur_i, cur_o) {
                    if iy == i || visited[iy] {
                        break;
                    }
                    visited[iy] = true;
                    seq.push(b);
                    sum += self.cnt[iy] as u64;
                    cur_x = y;
                    cur_i = iy;
                    cur_o = oy;
                }
                let mut left_mask = out_bits(self.in_adj[i] | self.ext_mask[i], o ^ 1);
                let mut right_mask = out_bits(self.in_adj[cur_i] | self.ext_mask[cur_i], cur_o);
                if rc_less(&seq) {
                    seq.reverse();
                    for b in &mut seq {
                        *b = 3 - *b;
                    }
                    std::mem::swap(&mut left_mask, &mut right_mask);
                }
                store.push_seq(&seq, sum, left_mask, right_mask);
                break;
            }
        }

        // 4. Walk pure in-bucket isolated cycles (unvisited interior k-mers)
        for i in 0..n {
            if visited[i] {
                continue;
            }
            let key = self.keys[i];
            let start = Okm::from_key(&key, 0, c);
            seq.clear();
            for j in 0..k {
                seq.push(start.f.base(j, c));
            }
            visited[i] = true;
            let mut sum = self.cnt[i] as u64;
            let mut cur_x = start;
            let mut cur_i = i;
            let mut cur_o = 0u8;
            while let Some((y, iy, oy, b)) = right_step(&cur_x, cur_i, cur_o) {
                if iy == i {
                    break;
                }
                if visited[iy] {
                    break;
                }
                visited[iy] = true;
                seq.push(b);
                sum += self.cnt[iy] as u64;
                cur_x = y;
                cur_i = iy;
                cur_o = oy;
            }
            let mut left_mask = out_bits(self.in_adj[i] | self.ext_mask[i], 1);
            let mut right_mask = out_bits(self.in_adj[cur_i] | self.ext_mask[cur_i], cur_o);
            if rc_less(&seq) {
                seq.reverse();
                for b in &mut seq {
                    *b = 3 - *b;
                }
                std::mem::swap(&mut left_mask, &mut right_mask);
            }
            store.push_seq(&seq, sum, left_mask, right_mask);
        }
    }
}

// --- Phase 3: Boundary-Only Cross-Bucket Glue -> Exact Maximal Graph ---

fn glue_segs_to_graph<const N: usize>(store: SegStore, k: usize, threads: usize) -> Graph {
    let t0 = Instant::now();
    let nseg = store.metas.len();
    if nseg == 0 {
        return Graph {
            k,
            nodes: Vec::new(),
            adj: Vec::new(),
            uloc: Vec::new(),
            unk: Vec::new(),
        };
    }
    let c = Kctx::new(k);
    const NSH: usize = 256;

    // 1. Build sharded Endpoint Map: (canon_kmer, entry_orient) -> seg_end (2*u or 2*u+1)
    //    Only endpoints with non-zero mask can participate in any edge!
    let ep_parts: Vec<Vec<Vec<(Km<N>, u8, u32)>>> = par_fold(
        nseg,
        4096,
        threads,
        || (0..NSH).map(|_| Vec::new()).collect::<Vec<_>>(),
        |sh, a, b| {
            for u in a..b {
                let m = store.metas[u];
                if m.left_mask != 0 {
                    let f0 = store.extract_kmer::<N>(m.off, &c);
                    let first = Okm { f: f0, r: f0.revcomp(&c) };
                    let (k0, o0) = first.canon();
                    let s = (k0.hash() as usize) & (NSH - 1);
                    sh[s].push((k0, o0, (2 * u) as u32));
                }
                if m.right_mask != 0 {
                    let f1 = store.extract_kmer::<N>(m.off + (m.len as u64 - k as u64), &c);
                    let last_rev = Okm { f: f1, r: f1.revcomp(&c) }.flip();
                    let (k1, o1) = last_rev.canon();
                    let s = (k1.hash() as usize) & (NSH - 1);
                    sh[s].push((k1, o1, (2 * u + 1) as u32));
                }
            }
        },
    );
    let per_sh: Vec<Mutex<Vec<(Km<N>, u8, u32)>>> = (0..NSH).map(|_| Mutex::new(Vec::new())).collect();
    for tv in ep_parts {
        for (s, v) in tv.into_iter().enumerate() {
            per_sh[s].lock().unwrap().extend(v);
        }
    }
    let sh_maps: Vec<(Vec<(Km<N>, u8, u32)>, usize)> = par_fold(
        NSH,
        1,
        threads,
        Vec::new,
        |out, a, b| {
            for s in a..b {
                let v = std::mem::take(&mut *per_sh[s].lock().unwrap());
                let n = v.len();
                if n == 0 {
                    out.push((s, Vec::new(), 0));
                    continue;
                }
                let cap = (n * 10 / 7 + 16).next_power_of_two();
                let mask = cap - 1;
                let mut tbl = vec![(Km::<N>::empty(), 0u8, u32::MAX); cap];
                for (km, o, end_id) in v {
                    let mut slot = (km.hash() as usize) & mask;
                    loop {
                        if tbl[slot].2 == u32::MAX {
                            tbl[slot] = (km, o, end_id);
                            break;
                        }
                        if tbl[slot].0 == km && tbl[slot].1 == o {
                            // Keep deterministic smallest end_id (only possible for palindromic 1-kmer seg)
                            if end_id < tbl[slot].2 {
                                tbl[slot].2 = end_id;
                            }
                            break;
                        }
                        slot = (slot + 1) & mask;
                    }
                }
                out.push((s, tbl, mask));
            }
        },
    )
    .into_iter()
    .flatten()
    .fold(vec![(Vec::new(), 0usize); NSH], |mut acc, (s, tbl, mask)| {
        acc[s] = (tbl, mask);
        acc
    });

    let lookup_ep = |km: &Km<N>, o: u8| -> Option<u32> {
        let h = km.hash();
        let s = (h as usize) & (NSH - 1);
        let (ref tbl, mask) = sh_maps[s];
        if tbl.is_empty() {
            return None;
        }
        let mut slot = (h as usize) & mask;
        loop {
            let entry = unsafe { tbl.get_unchecked(slot) };
            if entry.2 == u32::MAX {
                return None;
            }
            if entry.0 == *km && entry.1 == o {
                return Some(entry.2);
            }
            slot = (slot + 1) & mask;
        }
    };

    // 2. Resolve directed edges between segment ends in parallel -> compact CSR
    let edge_parts: Vec<Vec<(u32, u32)>> = par_fold(nseg, 4096, threads, Vec::new, |out, a, b| {
        for u in a..b {
            let m = store.metas[u];
            if m.left_mask != 0 {
                let f0 = store.extract_kmer::<N>(m.off, &c);
                let first_rev = Okm { f: f0, r: f0.revcomp(&c) }.flip();
                let mut om = m.left_mask;
                while om != 0 {
                    let bb = om.trailing_zeros() as u8;
                    om &= om - 1;
                    let y = first_rev.next(bb, &c);
                    let (ky, oy) = y.canon();
                    if let Some(dst_end) = lookup_ep(&ky, oy) {
                        out.push(((2 * u) as u32, dst_end));
                    }
                }
            }
            if m.right_mask != 0 {
                let f1 = store.extract_kmer::<N>(m.off + (m.len as u64 - k as u64), &c);
                let last = Okm { f: f1, r: f1.revcomp(&c) };
                let mut om = m.right_mask;
                while om != 0 {
                    let bb = om.trailing_zeros() as u8;
                    om &= om - 1;
                    let y = last.next(bb, &c);
                    let (ky, oy) = y.canon();
                    if let Some(dst_end) = lookup_ep(&ky, oy) {
                        out.push(((2 * u + 1) as u32, dst_end));
                    }
                }
            }
        }
    });
    drop(sh_maps);

    let n2 = 2 * nseg;
    let deg_at: Vec<AtomicU32> = (0..n2).map(|_| AtomicU32::new(0)).collect();
    for v in &edge_parts {
        for &(a, _) in v {
            unsafe { deg_at.get_unchecked(a as usize) }.fetch_add(1, Relaxed);
        }
    }
    let mut csr_off = Vec::with_capacity(n2 + 1);
    let mut tot_e = 0u32;
    for d in &deg_at {
        csr_off.push(tot_e);
        tot_e += d.load(Relaxed);
    }
    csr_off.push(tot_e);
    drop(deg_at);

    let mut csr_nbr = vec![0u32; tot_e as usize];
    let mut cur_pos = csr_off[..n2].to_vec();
    for v in edge_parts {
        for (a, b) in v {
            let p = cur_pos[a as usize] as usize;
            csr_nbr[p] = b;
            cur_pos[a as usize] = (p + 1) as u32;
        }
    }
    drop(cur_pos);

    // Symmetrize CSR in-place: keep edge (a, b) iff b also lists a (and deduplicate)
    let mut sym_deg = vec![0u8; n2];
    for a in 0..n2 {
        let lo = csr_off[a] as usize;
        let hi = csr_off[a + 1] as usize;
        let mut w = lo;
        for idx in lo..hi {
            let b = csr_nbr[idx];
            let blo = csr_off[b as usize] as usize;
            let bhi = csr_off[b as usize + 1] as usize;
            let has_rev = b as usize == a || csr_nbr[blo..bhi].contains(&(a as u32));
            if has_rev && !csr_nbr[lo..w].contains(&b) {
                csr_nbr[w] = b;
                w += 1;
            }
        }
        sym_deg[a] = (w - lo).min(255) as u8;
    }

    // 3. Walk maximal linear chains of Segs directly into compacted Nodes!
    let mut is_stop = vec![false; n2];
    for a in 0..n2 {
        if sym_deg[a] != 1 {
            is_stop[a] = true;
            continue;
        }
        let b = csr_nbr[csr_off[a] as usize] as usize;
        if b == a || (b >> 1) == (a >> 1) || sym_deg[b] != 1 {
            is_stop[a] = true;
        }
    }

    let mut visited = vec![false; nseg];
    // Each emitted unitig: (seq, sum, nk, orig_start_end, orig_end_end)
    let mut unitigs: Vec<(Vec<u8>, u64, u32, u32, u32)> = Vec::new();
    let mut n_cycles = 0usize;

    let append_seg = |u: usize, rev: bool, first_seg: bool, seq: &mut Vec<u8>| -> (u64, u32) {
        let m = store.metas[u];
        let slen = m.len as usize;
        let nk = (slen - k + 1) as u32;
        if first_seg {
            store.append_range(m.off, slen, rev, seq);
        } else {
            let skip = k - 1;
            let take = slen - skip;
            if !rev {
                store.append_range(m.off + skip as u64, take, false, seq);
            } else {
                store.append_range(m.off, take, true, seq);
            }
        }
        (m.sum, nk)
    };

    // Walk linear chains starting from any segment that has a stop on either side
    for u in 0..nseg {
        if visited[u] {
            continue;
        }
        let s0 = is_stop[2 * u];
        let s1 = is_stop[2 * u + 1];
        if !s0 && !s1 {
            continue;
        }
        // Choose starting entry end that IS a stop
        let entry_end = if s0 { 2 * u } else { 2 * u + 1 };
        let mut cur_u = u;
        let mut cur_rev = (entry_end & 1) == 1;
        let mut exit_end = 2 * cur_u + if cur_rev { 0 } else { 1 };
        let mut seq = Vec::with_capacity(store.metas[u].len as usize + 64);
        let (mut sum, mut nk) = append_seg(cur_u, cur_rev, true, &mut seq);
        visited[cur_u] = true;

        while !is_stop[exit_end] {
            let next_entry = csr_nbr[csr_off[exit_end] as usize] as usize;
            let next_u = next_entry >> 1;
            if visited[next_u] {
                break;
            }
            visited[next_u] = true;
            cur_u = next_u;
            cur_rev = (next_entry & 1) == 1;
            exit_end = 2 * cur_u + if cur_rev { 0 } else { 1 };
            let (ds, dnk) = append_seg(cur_u, cur_rev, false, &mut seq);
            sum += ds;
            nk += dnk;
        }
        let mut orig_start = entry_end as u32;
        let mut orig_end = exit_end as u32;
        if rc_less(&seq) {
            seq.reverse();
            for b in &mut seq {
                *b = 3 - *b;
            }
            std::mem::swap(&mut orig_start, &mut orig_end);
        }
        unitigs.push((seq, sum, nk, orig_start, orig_end));
    }

    // Walk isolated cycles of Segs
    for u in 0..nseg {
        if visited[u] {
            continue;
        }
        n_cycles += 1;
        let _entry_end = 2 * u;
        let mut cur_u = u;
        let mut cur_rev = false;
        let mut exit_end = 2 * u + 1;
        let mut seq = Vec::with_capacity(store.metas[u].len as usize + 64);
        let (mut sum, mut nk) = append_seg(cur_u, cur_rev, true, &mut seq);
        visited[cur_u] = true;

        while !is_stop[exit_end] {
            let next_entry = csr_nbr[csr_off[exit_end] as usize] as usize;
            let next_u = next_entry >> 1;
            if visited[next_u] {
                break;
            }
            visited[next_u] = true;
            cur_u = next_u;
            cur_rev = (next_entry & 1) == 1;
            exit_end = 2 * cur_u + if cur_rev { 0 } else { 1 };
            let (ds, dnk) = append_seg(cur_u, cur_rev, false, &mut seq);
            sum += ds;
            nk += dnk;
        }
        // Canonical cycle rotation (identical to unitig.rs)
        let cyc_len = nk as usize;
        if cyc_len > 0 && seq.len() >= cyc_len {
            let mut body = seq[..cyc_len].to_vec();
            let rot = least_rotation(&body);
            body.rotate_left(rot);
            let mut rc_body: Vec<u8> = body.iter().rev().map(|&b| 3 - b).collect();
            let rc_rot = least_rotation(&rc_body);
            rc_body.rotate_left(rc_rot);
            let best = if rc_body < body { rc_body } else { body };
            seq.clear();
            seq.extend_from_slice(&best);
            for j in 0..(k - 1) {
                seq.push(best[j % cyc_len]);
            }
        }
        // Mark as self-loop cycle using u32::MAX sentinel
        unitigs.push((seq, sum, nk, u32::MAX, u32::MAX));
    }
    drop(store);
    drop(visited);
    drop(is_stop);

    // Deterministic canonical sort (identical to unitig.rs)
    let mut order: Vec<usize> = (0..unitigs.len()).collect();
    par_sort_by(&mut order, threads, &|&a, &b| unitigs[a].0.cmp(&unitigs[b].0));
    let mut sorted_u = Vec::with_capacity(unitigs.len());
    for idx in order {
        sorted_u.push(std::mem::take(&mut unitigs[idx]));
    }
    let unitigs = sorted_u;

    let nu = unitigs.len();
    // Map old segment end -> new node end
    let mut old_to_new = vec![u32::MAX; n2];
    for (uid, u) in unitigs.iter().enumerate() {
        if u.3 != u32::MAX {
            old_to_new[u.3 as usize] = (2 * uid) as u32;
            old_to_new[u.4 as usize] = (2 * uid + 1) as u32;
        }
    }

    let mut adj: Vec<Vec<u32>> = vec![Vec::new(); 2 * nu];
    for (uid, u) in unitigs.iter().enumerate() {
        if u.3 == u32::MAX {
            // Pure isolated cycle: self-loop (2*uid+1) <-> (2*uid)
            adj[2 * uid].push((2 * uid + 1) as u32);
            adj[2 * uid + 1].push((2 * uid) as u32);
            continue;
        }
        for (side, &old_e) in [u.3, u.4].iter().enumerate() {
            let lo = csr_off[old_e as usize] as usize;
            let deg = sym_deg[old_e as usize] as usize;
            let dst_v = &mut adj[2 * uid + side];
            for idx in lo..(lo + deg) {
                let nb_old = csr_nbr[idx] as usize;
                let nb_new = old_to_new[nb_old];
                if nb_new != u32::MAX && !dst_v.contains(&nb_new) {
                    dst_v.push(nb_new);
                }
            }
        }
    }
    drop(old_to_new);
    drop(csr_off);
    drop(csr_nbr);
    drop(sym_deg);

    let unk: Vec<u32> = unitigs.iter().map(|u| u.2).collect();
    let nodes: Vec<Node> = unitigs
        .into_iter()
        .map(|(seq, sum, nk, _, _)| Node {
            seq,
            sum: sum as f64,
            nk,
            alive: true,
            prof: Vec::new(),
        })
        .collect();
    let uloc = (0..nu).map(|i| (i as u32, 0u32, false)).collect();
    let mut g = Graph { k, nodes, adj, uloc, unk };
    g.symmetrize();
    eprintln!(
        "[part-glue k={}] {} segs -> {} unitigs ({} cycles) in {:.1}s",
        k,
        nseg,
        nu,
        n_cycles,
        t0.elapsed().as_secs_f64()
    );
    g
}

// --- Phase 4: Exact Graph-Based Mercy ---

#[derive(Clone, Copy)]
struct DeadEntry<const N: usize> {
    key: Km<N>,
    mask: u8,    // bit 0 = orient 0 has outdeg0, bit 1 = orient 1 has outdeg0
    end0: u32,   // node end for orient 0 outdeg0
    end1: u32,   // node end for orient 1 outdeg0
    cov0: f32,
    cov1: f32,
}

fn add_mercy_to_graph<const N: usize>(
    g: &mut Graph,
    reads: &Reads,
    threads: usize,
    llr_min: f64,
    conflict_abstain: bool,
) -> usize {
    let t0 = Instant::now();
    let k = g.k;
    let c = Kctx::new(k);
    let eff_rl = reads.read_len.max(k + 1);
    const NSH: usize = 256;

    // 1. Collect all dead-end k-mers from Graph
    let dead_parts: Vec<Vec<Vec<(Km<N>, u8, u32, f32)>>> = par_fold(
        g.nodes.len(),
        4096,
        threads,
        || (0..NSH).map(|_| Vec::new()).collect::<Vec<_>>(),
        |sh, a, b| {
            for u in a..b {
                if !g.nodes[u].alive {
                    continue;
                }
                let s = &g.nodes[u].seq;
                if s.len() < k {
                    continue;
                }
                let cov = g.nodes[u].cov() as f32;
                if g.adj[2 * u + 1].is_empty() {
                    let f1 = Km::<N>::from_codes(&s[s.len() - k..], &c);
                    let last = Okm { f: f1, r: f1.revcomp(&c) };
                    let (kx, ox) = last.canon();
                    sh[(kx.hash() as usize) & (NSH - 1)].push((kx, ox, (2 * u + 1) as u32, cov));
                }
                if g.adj[2 * u].is_empty() {
                    let f0 = Km::<N>::from_codes(&s[..k], &c);
                    let first_rev = Okm { f: f0, r: f0.revcomp(&c) }.flip();
                    let (kx, ox) = first_rev.canon();
                    sh[(kx.hash() as usize) & (NSH - 1)].push((kx, ox, (2 * u) as u32, cov));
                }
            }
        },
    );
    let per_sh: Vec<Mutex<Vec<(Km<N>, u8, u32, f32)>>> = (0..NSH).map(|_| Mutex::new(Vec::new())).collect();
    let mut n_dead_raw = 0usize;
    for tv in dead_parts {
        for (s, v) in tv.into_iter().enumerate() {
            n_dead_raw += v.len();
            per_sh[s].lock().unwrap().extend(v);
        }
    }
    if n_dead_raw == 0 {
        return 0;
    }

    let sh_dead: Vec<(Vec<DeadEntry<N>>, usize)> = par_fold(
        NSH,
        1,
        threads,
        Vec::new,
        |out, a, b| {
            for s in a..b {
                let v = std::mem::take(&mut *per_sh[s].lock().unwrap());
                let n = v.len();
                if n == 0 {
                    out.push((s, Vec::new(), 0));
                    continue;
                }
                let cap = (n * 10 / 7 + 16).next_power_of_two();
                let mask = cap - 1;
                let empty = DeadEntry {
                    key: Km::<N>::empty(),
                    mask: 0,
                    end0: u32::MAX,
                    end1: u32::MAX,
                    cov0: 0.0,
                    cov1: 0.0,
                };
                let mut tbl = vec![empty; cap];
                for (km, o, end_id, cov) in v {
                    let mut slot = (km.hash() as usize) & mask;
                    loop {
                        if tbl[slot].mask == 0 {
                            tbl[slot].key = km;
                            tbl[slot].mask = 1 << o;
                            if o == 0 {
                                tbl[slot].end0 = end_id;
                                tbl[slot].cov0 = cov;
                            } else {
                                tbl[slot].end1 = end_id;
                                tbl[slot].cov1 = cov;
                            }
                            break;
                        }
                        if tbl[slot].key == km {
                            tbl[slot].mask |= 1 << o;
                            if o == 0 {
                                tbl[slot].end0 = end_id;
                                tbl[slot].cov0 = cov;
                            } else {
                                tbl[slot].end1 = end_id;
                                tbl[slot].cov1 = cov;
                            }
                            break;
                        }
                        slot = (slot + 1) & mask;
                    }
                }
                out.push((s, tbl, mask));
            }
        },
    )
    .into_iter()
    .flatten()
    .fold(vec![(Vec::new(), 0usize); NSH], |mut acc, (s, tbl, mask)| {
        acc[s] = (tbl, mask);
        acc
    });

    // Build 64-byte blocked Bloom filter over dead-end keys
    let nblk: usize = ((n_dead_raw * 16) / 512).next_power_of_two().clamp(1024, 524_288);
    let blk_mask = nblk - 1;
    let dead_bl_at: Vec<AtomicU64> = (0..nblk * 8).map(|_| AtomicU64::new(0)).collect();
    par_fold(NSH, 4, threads, || (), |_, a, b| {
        for s in a..b {
            for e in &sh_dead[s].0 {
                if e.mask != 0 {
                    let h = dead_hash(&e.key);
                    let blk = ((h as usize) & blk_mask) << 3;
                    unsafe {
                        dead_bl_at.get_unchecked(blk + (((h >> 20) as usize) & 7)).fetch_or(1u64 << ((h >> 23) & 63), Relaxed);
                        dead_bl_at.get_unchecked(blk + (((h >> 29) as usize) & 7)).fetch_or(1u64 << ((h >> 32) & 63), Relaxed);
                        dead_bl_at.get_unchecked(blk + (((h >> 38) as usize) & 7)).fetch_or(1u64 << ((h >> 41) & 63), Relaxed);
                    }
                }
            }
        }
    });
    let dead_bl: Vec<u64> = unsafe {
        let mut v = std::mem::ManuallyDrop::new(dead_bl_at);
        Vec::from_raw_parts(v.as_mut_ptr() as *mut u64, v.len(), v.capacity())
    };

    let lookup_dead = |key: &Km<N>| -> Option<&DeadEntry<N>> {
        let h = key.hash();
        let s = (h as usize) & (NSH - 1);
        let (ref tbl, mask) = sh_dead[s];
        if tbl.is_empty() {
            return None;
        }
        let mut slot = (h as usize) & mask;
        loop {
            let e = unsafe { tbl.get_unchecked(slot) };
            if e.mask == 0 {
                return None;
            }
            if e.key == *key {
                return Some(e);
            }
            slot = (slot + 1) & mask;
        }
    };

    // 2. Scan reads for candidate bridges
    type BridgeRec<const M: usize> = ((Km<M>, u8), (Km<M>, u8), Vec<u8>, u8);
    let thread_res: Vec<Vec<BridgeRec<N>>> = par_fold(
        reads.n(),
        4096,
        threads,
        Vec::<BridgeRec<N>>::new,
        |out_br, a, b| {
            let mut rb = Vec::new();
            let mut cands: Vec<(usize, Okm<N>)> = Vec::with_capacity(16);
            let mut true_out: Vec<(usize, Okm<N>)> = Vec::with_capacity(8);
            let mut true_in: Vec<(usize, Okm<N>)> = Vec::with_capacity(8);
            for r in a..b {
                if !reads.is_active(r) {
                    continue;
                }
                reads.get_into(r, &mut rb);
                let rlen = rb.len();
                let mut pos = 0usize;
                while pos < rlen {
                    while pos < rlen && rb[pos] > 3 {
                        pos += 1;
                    }
                    let st = pos;
                    while pos < rlen && rb[pos] <= 3 {
                        pos += 1;
                    }
                    let s = &rb[st..pos];
                    let slen = s.len();
                    if slen < k + 2 {
                        continue;
                    }
                    cands.clear();
                    let mut x = Okm::<N>::new();
                    for (idx, &base) in s.iter().enumerate() {
                        x.push(base, &c);
                        if idx + 1 >= k {
                            let key = if x.f <= x.r { &x.f } else { &x.r };
                            let h = dead_hash(key);
                            let blk = ((h as usize) & blk_mask) << 3;
                            let hit = unsafe {
                                ((*dead_bl.get_unchecked(blk + (((h >> 20) as usize) & 7)) >> ((h >> 23) & 63))
                                    & (*dead_bl.get_unchecked(blk + (((h >> 29) as usize) & 7)) >> ((h >> 32) & 63))
                                    & (*dead_bl.get_unchecked(blk + (((h >> 38) as usize) & 7)) >> ((h >> 41) & 63)))
                                    & 1
                            };
                            if hit != 0 {
                                cands.push((idx + 1 - k, x));
                            }
                        }
                    }
                    if cands.len() < 2 || cands.last().unwrap().0 <= cands[0].0 + 1 {
                        continue;
                    }
                    true_out.clear();
                    true_in.clear();
                    for &(q, cx) in &cands {
                        let (kx, ox) = cx.canon();
                        if let Some(de) = lookup_dead(&kx) {
                            if (de.mask & (1 << ox)) != 0 {
                                true_out.push((q, cx));
                            }
                            if (de.mask & (1 << (ox ^ 1))) != 0 {
                                true_in.push((q, cx));
                            }
                        }
                    }
                    if true_out.is_empty() || true_in.is_empty() {
                        continue;
                    }
                    let mut in_ptr = 0usize;
                    for ti in 0..true_out.len() {
                        let (i, xi) = true_out[ti];
                        while in_ptr < true_in.len() && true_in[in_ptr].0 <= i + 1 {
                            in_ptr += 1;
                        }
                        if in_ptr >= true_in.len() {
                            break;
                        }
                        let (j, xj) = true_in[in_ptr];
                        if (j - i - 1) > (4 * c.k) {
                            continue;
                        }
                        if ti + 1 < true_out.len() && true_out[ti + 1].0 < j {
                            continue;
                        }
                        let q_code = if j > i + k {
                            reads.min_qual_range(r, st + i + k, st + j)
                        } else {
                            reads.base_qual(r, st + i + k).min(reads.base_qual(r, st + j - 1))
                        };
                        let (ki, oi) = xi.canon();
                        let (kj, oj) = xj.canon();
                        let ea = (ki, oi);
                        let eb = (kj, oj ^ 1);
                        let fwd_ext = &s[i + k..j + k];
                        if ea < eb {
                            out_br.push((ea, eb, fwd_ext.to_vec(), q_code));
                        } else if eb < ea {
                            let mut rev_ext = Vec::with_capacity(j - i);
                            for p in (i..j).rev() {
                                rev_ext.push(3 - s[p]);
                            }
                            out_br.push((eb, ea, rev_ext, q_code));
                        } else {
                            let mut rev_ext = Vec::with_capacity(j - i);
                            for p in (i..j).rev() {
                                rev_ext.push(3 - s[p]);
                            }
                            if fwd_ext <= rev_ext.as_slice() {
                                out_br.push((ea, eb, fwd_ext.to_vec(), q_code));
                            } else {
                                out_br.push((eb, ea, rev_ext, q_code));
                            }
                        }
                    }
                }
            }
        },
    );
    drop(dead_bl);

    let tot_raw: usize = thread_res.iter().map(|v| v.len()).sum();
    if tot_raw == 0 {
        eprintln!("[part-mercy k={}] 0 cand_bridges -> 0 accepted", k);
        return 0;
    }
    let mut all_br: Vec<BridgeRec<N>> = Vec::with_capacity(tot_raw);
    for v in thread_res {
        all_br.extend(v);
    }
    all_br.sort_unstable_by(|x, y| x.0.cmp(&y.0).then(x.1.cmp(&y.1)).then(x.2.cmp(&y.2)));

    // 3. Group & LLR filter (identical to table.rs)
    let mut uniq_br: Vec<((Km<N>, u8), (Km<N>, u8), Vec<u8>, u32)> = Vec::new();
    let mut n_llr_gated = 0usize;
    {
        let mut i = 0usize;
        while i < all_br.len() {
            let ea = all_br[i].0;
            let eb = all_br[i].1;
            let mut j = i;
            let mut total_cnt = 0u32;
            let mut best_cnt = 0u32;
            let mut best_q_all = 0u8;
            let mut best_q_win = 0u8;
            let mut best_ext_idx = i;
            let mut min_len = usize::MAX;
            let mut max_len = 0usize;
            while j < all_br.len() && all_br[j].0 == ea && all_br[j].1 == eb {
                let mut m = j + 1;
                let mut qm = all_br[j].3;
                while m < all_br.len() && all_br[m].0 == ea && all_br[m].1 == eb && all_br[m].2 == all_br[j].2 {
                    if all_br[m].3 > qm {
                        qm = all_br[m].3;
                    }
                    m += 1;
                }
                let c_ext = (m - j) as u32;
                let elen = all_br[j].2.len();
                min_len = min_len.min(elen);
                max_len = max_len.max(elen);
                total_cnt += c_ext;
                if qm > best_q_all {
                    best_q_all = qm;
                }
                if c_ext > best_cnt || (c_ext == best_cnt && qm > best_q_win) {
                    best_cnt = c_ext;
                    best_q_win = qm;
                    best_ext_idx = j;
                }
                j = m;
            }
            if max_len - min_len <= 2 {
                let ext = std::mem::take(&mut all_br[best_ext_idx].2);
                let pass = if llr_min > -1e8 {
                    let ci = lookup_dead(&ea.0).map(|d| if ea.1 == 0 { d.cov0 } else { d.cov1 }).unwrap_or(1.0) as f64;
                    let cj = lookup_dead(&eb.0).map(|d| if eb.1 == 0 { d.cov0 } else { d.cov1 }).unwrap_or(1.0) as f64;
                    let span_bp = k + ext.len();
                    bridge_poisson_phred_llr(total_cnt, ci, cj, span_bp, eff_rl, k, best_q_all) >= llr_min
                } else {
                    true
                };
                if pass {
                    uniq_br.push((ea, eb, ext, total_cnt));
                } else {
                    n_llr_gated += 1;
                }
            }
            i = j;
        }
    }
    drop(all_br);

    // 4. Reject any candidate bridge whose interior gap k-mers already exist in g.nodes!
    let mut keep_gap = vec![true; uniq_br.len()];
    if !uniq_br.is_empty() {
        let gap_sh_in: Vec<Vec<Vec<Km<N>>>> = par_fold(
            uniq_br.len(),
            1024,
            threads,
            || (0..NSH).map(|_| Vec::new()).collect::<Vec<_>>(),
            |sh, a, b| {
                for bi in a..b {
                    let (ea, _, ref ext, _) = uniq_br[bi];
                    if ext.len() <= 1 {
                        continue;
                    }
                    let mut x = Okm::from_key(&ea.0, ea.1, &c);
                    for &bb in &ext[..ext.len() - 1] {
                        x.push(bb, &c);
                        let ky = x.canon().0;
                        sh[(ky.hash() as usize) & (NSH - 1)].push(ky);
                    }
                }
            },
        );
        let per_gsh: Vec<Mutex<Vec<Km<N>>>> = (0..NSH).map(|_| Mutex::new(Vec::new())).collect();
        for tv in gap_sh_in {
            for (s, v) in tv.into_iter().enumerate() {
                per_gsh[s].lock().unwrap().extend(v);
            }
        }
        let gsh_init: Vec<(Vec<Km<N>>, Vec<AtomicU8>, usize)> = (0..NSH).map(|_| (Vec::new(), Vec::new(), 0usize)).collect();
        let gsh_tbl: Vec<(Vec<Km<N>>, Vec<AtomicU8>, usize)> = par_fold(
            NSH,
            1,
            threads,
            Vec::new,
            |out, a, b| {
                for s in a..b {
                    let mut v = std::mem::take(&mut *per_gsh[s].lock().unwrap());
                    v.sort_unstable();
                    v.dedup();
                    let n = v.len();
                    if n == 0 {
                        out.push((s, Vec::new(), 0));
                        continue;
                    }
                    let cap = (n * 10 / 7 + 16).next_power_of_two();
                    let mask = cap - 1;
                    let mut tbl = vec![Km::<N>::empty(); cap];
                    for km in v {
                        let mut slot = (km.hash() as usize) & mask;
                        while !tbl[slot].is_empty() {
                            slot = (slot + 1) & mask;
                        }
                        tbl[slot] = km;
                    }
                    out.push((s, tbl, mask));
                }
            },
        )
        .into_iter()
        .flatten()
        .fold(gsh_init, |mut acc, (s, tbl, mask)| {
            let seen = (0..tbl.len()).map(|_| AtomicU8::new(0)).collect();
            acc[s] = (tbl, seen, mask);
            acc
        });

        let tot_gap_km: usize = gsh_tbl.iter().map(|x| x.0.len()).sum();
        if tot_gap_km > 0 {
            let g_nblk = ((tot_gap_km * 12) / 512).next_power_of_two().clamp(1024, 524_288);
            let g_bmask = g_nblk - 1;
            let g_bl_at: Vec<AtomicU64> = (0..g_nblk * 8).map(|_| AtomicU64::new(0)).collect();
            par_fold(NSH, 4, threads, || (), |_, a, b| {
                for s in a..b {
                    for km in &gsh_tbl[s].0 {
                        if !km.is_empty() {
                            let h = dead_hash(km);
                            let blk = ((h as usize) & g_bmask) << 3;
                            unsafe {
                                g_bl_at.get_unchecked(blk + (((h >> 20) as usize) & 7)).fetch_or(1u64 << ((h >> 23) & 63), Relaxed);
                                g_bl_at.get_unchecked(blk + (((h >> 29) as usize) & 7)).fetch_or(1u64 << ((h >> 32) & 63), Relaxed);
                                g_bl_at.get_unchecked(blk + (((h >> 38) as usize) & 7)).fetch_or(1u64 << ((h >> 41) & 63), Relaxed);
                            }
                        }
                    }
                }
            });
            let g_bl: Vec<u64> = unsafe {
                let mut v = std::mem::ManuallyDrop::new(g_bl_at);
                Vec::from_raw_parts(v.as_mut_ptr() as *mut u64, v.len(), v.capacity())
            };

            // Scan g.nodes once to mark any gap k-mer that is already solid
            par_fold(g.nodes.len(), 4096, threads, || (), |_, a, b| {
                for u in a..b {
                    if !g.nodes[u].alive {
                        continue;
                    }
                    for_kmers::<N, _>(&g.nodes[u].seq, &c, |_, x| {
                        let key = x.canon().0;
                        let dh = dead_hash(&key);
                        let blk = ((dh as usize) & g_bmask) << 3;
                        let hit = unsafe {
                            ((*g_bl.get_unchecked(blk + (((dh >> 20) as usize) & 7)) >> ((dh >> 23) & 63))
                                & (*g_bl.get_unchecked(blk + (((dh >> 29) as usize) & 7)) >> ((dh >> 32) & 63))
                                & (*g_bl.get_unchecked(blk + (((dh >> 38) as usize) & 7)) >> ((dh >> 41) & 63)))
                                & 1
                        };
                        if hit == 0 {
                            return;
                        }
                        let h = key.hash();
                        let s = (h as usize) & (NSH - 1);
                        let (ref tbl, ref seen, mask) = gsh_tbl[s];
                        if tbl.is_empty() {
                            return;
                        }
                        let mut slot = (h as usize) & mask;
                        loop {
                            let kk = unsafe { tbl.get_unchecked(slot) };
                            if kk == &key {
                                unsafe { seen.get_unchecked(slot) }.store(1, Relaxed);
                                return;
                            }
                            if kk.is_empty() {
                                return;
                            }
                            slot = (slot + 1) & mask;
                        }
                    });
                }
            });
            drop(g_bl);

            for (bi, (ea, _, ext, _)) in uniq_br.iter().enumerate() {
                if ext.len() <= 1 {
                    continue;
                }
                let mut x = Okm::from_key(&ea.0, ea.1, &c);
                for &bb in &ext[..ext.len() - 1] {
                    x.push(bb, &c);
                    let ky = x.canon().0;
                    let h = ky.hash();
                    let s = (h as usize) & (NSH - 1);
                    let (ref tbl, ref seen, mask) = gsh_tbl[s];
                    if tbl.is_empty() {
                        continue;
                    }
                    let mut slot = (h as usize) & mask;
                    loop {
                        let kk = unsafe { tbl.get_unchecked(slot) };
                        if kk == &ky {
                            if unsafe { seen.get_unchecked(slot) }.load(Relaxed) != 0 {
                                keep_gap[bi] = false;
                            }
                            break;
                        }
                        if kk.is_empty() {
                            break;
                        }
                        slot = (slot + 1) & mask;
                    }
                    if !keep_gap[bi] {
                        break;
                    }
                }
            }
        }
    }

    let mut filt_br: Vec<((Km<N>, u8), (Km<N>, u8), Vec<u8>, u32)> = Vec::with_capacity(uniq_br.len());
    for (bi, rec) in uniq_br.into_iter().enumerate() {
        if keep_gap[bi] {
            filt_br.push(rec);
        }
    }
    let n_uniq = filt_br.len();

    // 5. Strict mutual conflict-abstain across both anchor endpoints
    let mut accept = vec![true; n_uniq];
    let mut n_abstained = 0usize;
    if conflict_abstain && n_uniq > 0 {
        let mut evs: Vec<(Km<N>, u8, u32, u32)> = Vec::with_capacity(n_uniq * 2);
        for (bi, (ea, eb, _, cnt)) in filt_br.iter().enumerate() {
            evs.push((ea.0, ea.1, *cnt, bi as u32));
            if *eb != *ea {
                evs.push((eb.0, eb.1, *cnt, bi as u32));
            }
        }
        par_sort_by(&mut evs, threads, &|x, y| {
            x.0.cmp(&y.0).then(x.1.cmp(&y.1)).then(y.2.cmp(&x.2)).then(x.3.cmp(&y.3))
        });
        let mut ok_ends = vec![0u8; n_uniq];
        let mut i = 0usize;
        while i < evs.len() {
            let mut j = i + 1;
            while j < evs.len() && evs[j].0 == evs[i].0 && evs[j].1 == evs[i].1 {
                j += 1;
            }
            if j == i + 1 {
                ok_ends[evs[i].3 as usize] += 1;
            } else {
                let c1 = evs[i].2;
                let c2 = evs[i + 1].2;
                if c1 >= 2 * c2 && c1 >= 2 {
                    ok_ends[evs[i].3 as usize] += 1;
                }
            }
            i = j;
        }
        for (bi, (ea, eb, _, _)) in filt_br.iter().enumerate() {
            let need = if *ea == *eb { 1 } else { 2 };
            if ok_ends[bi] < need {
                accept[bi] = false;
                n_abstained += 1;
            }
        }
    }

    // 6. Build tiny mini-table of ONLY accepted interior mercy k-mers, compact, and splice into g!
    let mut n_acc = 0usize;
    let mut n_added_km = 0usize;
    let mode = TableMode::for_k::<N>(k, false);
    let nsh_mini = mode.nshards();
    let mut mini_shards: Vec<Shard<N>> = (0..nsh_mini).map(|_| Shard::new_with_mode(16, mode)).collect();
    // Track anchor -> interior-entry connections: (anchor_end, first_interior_kmer, orient)
    let mut splice_links: Vec<(u32, Km<N>, u8)> = Vec::new();

    for (bi, (ea, eb, ext, _)) in filt_br.iter().enumerate() {
        if !accept[bi] || ext.len() <= 1 {
            continue;
        }
        let end_a = match lookup_dead(&ea.0) {
            Some(d) => if ea.1 == 0 { d.end0 } else { d.end1 },
            None => continue,
        };
        let end_b = match lookup_dead(&eb.0) {
            Some(d) => if eb.1 == 0 { d.end0 } else { d.end1 },
            None => continue,
        };
        if end_a == u32::MAX || end_b == u32::MAX {
            continue;
        }
        n_acc += 1;
        let m = ext.len() - 1; // number of interior gap k-mers (>= 1)
        let mut x = Okm::from_key(&ea.0, ea.1, &c);
        for step in 0..m {
            let bb = ext[step];
            let prev_b = x.f.base(0, &c);
            x.push(bb, &c);
            let (kx, ox) = x.canon();
            let mut ob = 0u8;
            if step > 0 {
                ob |= if ox == 0 { 1u8 << (4 + prev_b) } else { 1u8 << (3 - prev_b) };
            } else {
                splice_links.push((end_a, kx, ox));
            }
            if step + 1 < m {
                let next_b = ext[step + 1];
                ob |= if ox == 0 { 1u8 << next_b } else { 1u8 << (4 + (3 - next_b)) };
            } else {
                splice_links.push((end_b, kx, ox ^ 1));
            }
            let (s, h) = mode.shard_hash(&kx);
            let old_len = mini_shards[s].len;
            let slot = mini_shards[s].insert(&kx, h);
            if mini_shards[s].len > old_len {
                n_added_km += 1;
                mini_shards[s].set_cnt(slot, 1);
            }
            mini_shards[s].or_obs(slot, ob);
        }
    }

    if n_added_km > 0 {
        let mut base = Vec::with_capacity(nsh_mini);
        let mut tot = 0usize;
        for sh in &mini_shards {
            base.push(tot);
            tot += sh.cap;
        }
        let mut mini_t = FTable {
            shards: mini_shards,
            base,
            total: tot,
            k,
            n_extra: 0,
            mode,
            has_adj: false,
        };
        let mut mini_ug = build_unitigs::<N>(&mut mini_t, threads, false);
        let mini_g = build_graph::<N>(&mini_t, &mut mini_ug, threads);
        drop(mini_ug);
        drop(mini_t);

        let base_u = g.nodes.len();
        // Index mini_g endpoints: (canon_kmer, entry_orient) -> new global end in g
        let mut mini_ep: crate::io::FxHashMap<([u64; N], u8), u32> = crate::io::FxHashMap::default();
        for (mu, node) in mini_g.nodes.iter().enumerate() {
            let gu = base_u + mu;
            let f0 = Km::<N>::from_codes(&node.seq[..k], &c);
            let (k0, o0) = Okm { f: f0, r: f0.revcomp(&c) }.canon();
            mini_ep.insert((k0.0, o0), (2 * gu) as u32);
            let f1 = Km::<N>::from_codes(&node.seq[node.seq.len() - k..], &c);
            let (k1, o1) = Okm { f: f1, r: f1.revcomp(&c) }.flip().canon();
            mini_ep.insert((k1.0, o1), (2 * gu + 1) as u32);
        }
        // Append mini_g nodes & shifted adjacency into g
        let n_mini = mini_g.nodes.len();
        g.nodes.extend(mini_g.nodes);
        g.unk.extend(mini_g.unk);
        for mu in 0..n_mini {
            g.uloc.push(((base_u + mu) as u32, 0, false));
        }
        for mut lst in mini_g.adj {
            for e in &mut lst {
                *e += (2 * base_u) as u32;
            }
            g.adj.push(lst);
        }
        // Connect gs dead-ends to mini_gs entry endpoints
        for (anchor_end, km, entry_o) in splice_links {
            if let Some(&mini_end) = mini_ep.get(&(km.0, entry_o)) {
                if !g.adj[anchor_end as usize].contains(&mini_end) {
                    g.adj[anchor_end as usize].push(mini_end);
                }
                if !g.adj[mini_end as usize].contains(&anchor_end) {
                    g.adj[mini_end as usize].push(anchor_end);
                }
            }
        }
        g.symmetrize();
        g.compact();
    }

    eprintln!(
        "[part-mercy k={}] {} pass_llr ({} llr_gated, {} abstained) -> {} accepted, {} kmers added ({:.1}s)",
        k,
        n_uniq,
        n_llr_gated,
        n_abstained,
        n_acc,
        n_added_km,
        t0.elapsed().as_secs_f64()
    );
    n_added_km
}

// --- Public Entry Point ---

pub fn build_graph_partitioned<const N: usize>(
    reads: &Reads,
    pseudo: FlatSeqs,
    junc: FlatSeqs,
    prev_k: usize,
    k: usize,
    min_count: u32,
    threads: usize,
    mercy: bool,
    junc_sup: usize,
    est: usize,
    mercy_llr_min: f64,
    mercy_abstain: bool,
    max_ram_gb: f64,
) -> (Graph, usize) {
    build_graph_partitioned_inner::<N>(
        reads, pseudo, junc, prev_k, k, min_count, threads, mercy, junc_sup, est,
        mercy_llr_min, mercy_abstain, max_ram_gb, None,
    )
}

fn build_graph_partitioned_inner<const N: usize>(
    reads: &Reads,
    pseudo: FlatSeqs,
    junc: FlatSeqs,
    prev_k: usize,
    k: usize,
    min_count: u32,
    threads: usize,
    mercy: bool,
    junc_sup: usize,
    est: usize,
    mercy_llr_min: f64,
    mercy_abstain: bool,
    max_ram_gb: f64,
    force_sk_batches: Option<usize>,
) -> (Graph, usize) {
    let t_start = Instant::now();
    let c = Kctx::new(k);
    let min_c = min_count.min(0x3F00) as u16;
    let nr = reads.n();

    // Phase 1: Exact junction pre-filtering
    let acc_junc = if !junc.is_empty() {
        let aj = filter_junctions_exact::<N>(reads, &junc, prev_k, k, junc_sup, threads);
        drop(junc);
        crate::mem::relief();
        aj
    } else {
        FlatSeqs::default()
    };

    // Phase 2: Minimizer-bucketed counting & in-bucket compaction
    let pj_bytes = pseudo.total_bp + acc_junc.total_bp;
    let est_sk_bytes = (reads.nbases.saturating_mul(2) / 3).saturating_add(pj_bytes / 2);
    let target_sk_bytes: usize = if max_ram_gb > 0.0 && max_ram_gb <= 12.0 {
        192 * 1024 * 1024
    } else {
        384 * 1024 * 1024
    };
    let mut sk_batches = if let Some(fb) = force_sk_batches {
        fb.max(1).next_power_of_two()
    } else {
        let mut sb = 1usize;
        while sb < 64 && est_sk_bytes / sb > target_sk_bytes {
            sb <<= 1;
        }
        sb
    };
    sk_batches = sk_batches.min(SK_BUCKS);
    let sk_per_batch = SK_BUCKS / sk_batches;

    let auto_est = if est > 0 { est } else { (reads.nbases / 12).max(1 << 20) };
    let init_lmap = (auto_est * 2 / SK_BUCKS).next_power_of_two().clamp(1 << 14, 1 << 18);
    let max_keep_lmap = (init_lmap * 2).clamp(1 << 17, 1 << 19);

    let mut global_store = SegStore::default();
    let mut n_solid_all = 0usize;
    let mut n_distinct_all = 0usize;
    let mut t_part_acc = 0.0f64;
    let mut t_cnt_acc = 0.0f64;

    eprintln!(
        "[part k={}] minimizer-partitioned compaction: {} buckets in {} batches (target_sk={} MB)",
        k,
        SK_BUCKS,
        sk_batches,
        target_sk_bytes / (1024 * 1024)
    );

    // When sk_batches > 1 on Unix, partition ALL reads/pseudo/acc_junc in ONE single pass
    // into unlinked per-batch temp files (scans reads 1x instead of sk_batches x, 100% bit-exact!).
    #[cfg(unix)]
    let mut spill_files: Option<Vec<Mutex<std::fs::File>>> = if sk_batches > 1 {
        let mut fs = Vec::with_capacity(sk_batches);
        let mut ok = true;
        for b in 0..sk_batches {
            if let Some(f) = crate::table::open_unlinked_spill_file(b) {
                fs.push(Mutex::new(f));
            } else {
                ok = false;
                break;
            }
        }
        if ok {
            let tb0 = Instant::now();
            let fs_ref = &fs;
            let flush_thresh: usize = 4 * 1024 * 1024;
            let flush_if_needed = |bucks: &mut [Vec<u8>]| {
                for batch in 0..sk_batches {
                    let b_lo = batch * sk_per_batch;
                    let sz: usize = bucks[b_lo..b_lo + sk_per_batch].iter().map(|v| v.len()).sum();
                    if sz >= flush_thresh {
                        crate::table::flush_batch_bucks(bucks, sk_per_batch, fs_ref, batch);
                    }
                }
            };
            let rem_r = par_fold(
                nr,
                4096,
                threads,
                || (0..SK_BUCKS).map(|_| Vec::<u8>::new()).collect::<Vec<_>>(),
                |bucks, a, b| {
                    let mut rb = Vec::new();
                    let mut mh = Vec::new();
                    let mut deq = Vec::new();
                    for r in a..b {
                        if !reads.is_active(r) {
                            continue;
                        }
                        reads.get_into(r, &mut rb);
                        emit_seq_superkmers(&rb, k, 0, 0, SK_BUCKS, bucks, &mut mh, &mut deq);
                    }
                    flush_if_needed(bucks);
                },
            );
            for mut bucks in rem_r {
                for batch in 0..sk_batches {
                    crate::table::flush_batch_bucks(&mut bucks, sk_per_batch, fs_ref, batch);
                }
            }
            if !pseudo.is_empty() {
                let rem_p = par_fold(
                    pseudo.len(),
                    1024,
                    threads,
                    || (0..SK_BUCKS).map(|_| Vec::<u8>::new()).collect::<Vec<_>>(),
                    |bucks, a, b| {
                        let mut sb = Vec::new();
                        let mut mh = Vec::new();
                        let mut deq = Vec::new();
                        for r in a..b {
                            pseudo.get_into(r, &mut sb);
                            emit_seq_superkmers(&sb, k, 1, 0, SK_BUCKS, bucks, &mut mh, &mut deq);
                        }
                        flush_if_needed(bucks);
                    },
                );
                for mut bucks in rem_p {
                    for batch in 0..sk_batches {
                        crate::table::flush_batch_bucks(&mut bucks, sk_per_batch, fs_ref, batch);
                    }
                }
            }
            if !acc_junc.is_empty() {
                let rem_j = par_fold(
                    acc_junc.len(),
                    1024,
                    threads,
                    || (0..SK_BUCKS).map(|_| Vec::<u8>::new()).collect::<Vec<_>>(),
                    |bucks, a, b| {
                        let mut sb = Vec::new();
                        let mut mh = Vec::new();
                        let mut deq = Vec::new();
                        for r in a..b {
                            acc_junc.get_into(r, &mut sb);
                            emit_seq_superkmers(&sb, k, 1, 0, SK_BUCKS, bucks, &mut mh, &mut deq);
                        }
                        flush_if_needed(bucks);
                    },
                );
                for mut bucks in rem_j {
                    for batch in 0..sk_batches {
                        crate::table::flush_batch_bucks(&mut bucks, sk_per_batch, fs_ref, batch);
                    }
                }
            }
            t_part_acc += tb0.elapsed().as_secs_f64();
            Some(fs)
        } else {
            None
        }
    } else {
        None
    };

    for batch in 0..sk_batches {
        let b_lo = batch * sk_per_batch;
        let b_hi = b_lo + sk_per_batch;
        let tb0 = Instant::now();

        #[cfg(unix)]
        let by_buck: Vec<Vec<Vec<u8>>> = if let Some(ref mut fs) = spill_files {
            let mut f = fs[batch].lock().unwrap();
            let bb = crate::table::read_spill_batch(&mut f, sk_per_batch);
            let _ = f.set_len(0);
            bb
        } else {
            let t_bucks_r: Vec<Vec<Vec<u8>>> = par_fold(
                nr,
                4096,
                threads,
                || (0..sk_per_batch).map(|_| Vec::new()).collect::<Vec<Vec<u8>>>(),
                |bucks, a, b| {
                    let mut rb = Vec::new();
                    let mut mh = Vec::new();
                    let mut deq = Vec::new();
                    for r in a..b {
                        if !reads.is_active(r) {
                            continue;
                        }
                        reads.get_into(r, &mut rb);
                        emit_seq_superkmers(&rb, k, 0, b_lo, b_hi, bucks, &mut mh, &mut deq);
                    }
                },
            );
            let t_bucks_p: Vec<Vec<Vec<u8>>> = if !pseudo.is_empty() {
                par_fold(
                    pseudo.len(),
                    1024,
                    threads,
                    || (0..sk_per_batch).map(|_| Vec::new()).collect::<Vec<Vec<u8>>>(),
                    |bucks, a, b| {
                        let mut sb = Vec::new();
                        let mut mh = Vec::new();
                        let mut deq = Vec::new();
                        for r in a..b {
                            pseudo.get_into(r, &mut sb);
                            emit_seq_superkmers(&sb, k, 1, b_lo, b_hi, bucks, &mut mh, &mut deq);
                        }
                    },
                )
            } else {
                Vec::new()
            };
            let t_bucks_j: Vec<Vec<Vec<u8>>> = if !acc_junc.is_empty() {
                par_fold(
                    acc_junc.len(),
                    1024,
                    threads,
                    || (0..sk_per_batch).map(|_| Vec::new()).collect::<Vec<Vec<u8>>>(),
                    |bucks, a, b| {
                        let mut sb = Vec::new();
                        let mut mh = Vec::new();
                        let mut deq = Vec::new();
                        for r in a..b {
                            acc_junc.get_into(r, &mut sb);
                            emit_seq_superkmers(&sb, k, 1, b_lo, b_hi, bucks, &mut mh, &mut deq);
                        }
                    },
                )
            } else {
                Vec::new()
            };

            let mut bb: Vec<Vec<Vec<u8>>> = (0..sk_per_batch).map(|_| Vec::new()).collect();
            for tv in t_bucks_r.into_iter().chain(t_bucks_p.into_iter()).chain(t_bucks_j.into_iter()) {
                for (bi, ch) in tv.into_iter().enumerate() {
                    if !ch.is_empty() {
                        bb[bi].push(ch);
                    }
                }
            }
            bb
        };

        #[cfg(not(unix))]
        let by_buck: Vec<Vec<Vec<u8>>> = {
            let t_bucks_r: Vec<Vec<Vec<u8>>> = par_fold(
                nr,
                4096,
                threads,
                || (0..sk_per_batch).map(|_| Vec::new()).collect::<Vec<Vec<u8>>>(),
                |bucks, a, b| {
                    let mut rb = Vec::new();
                    let mut mh = Vec::new();
                    let mut deq = Vec::new();
                    for r in a..b {
                        if !reads.is_active(r) {
                            continue;
                        }
                        reads.get_into(r, &mut rb);
                        emit_seq_superkmers(&rb, k, 0, b_lo, b_hi, bucks, &mut mh, &mut deq);
                    }
                },
            );
            let t_bucks_p: Vec<Vec<Vec<u8>>> = if !pseudo.is_empty() {
                par_fold(
                    pseudo.len(),
                    1024,
                    threads,
                    || (0..sk_per_batch).map(|_| Vec::new()).collect::<Vec<Vec<u8>>>(),
                    |bucks, a, b| {
                        let mut sb = Vec::new();
                        let mut mh = Vec::new();
                        let mut deq = Vec::new();
                        for r in a..b {
                            pseudo.get_into(r, &mut sb);
                            emit_seq_superkmers(&sb, k, 1, b_lo, b_hi, bucks, &mut mh, &mut deq);
                        }
                    },
                )
            } else {
                Vec::new()
            };
            let t_bucks_j: Vec<Vec<Vec<u8>>> = if !acc_junc.is_empty() {
                par_fold(
                    acc_junc.len(),
                    1024,
                    threads,
                    || (0..sk_per_batch).map(|_| Vec::new()).collect::<Vec<Vec<u8>>>(),
                    |bucks, a, b| {
                        let mut sb = Vec::new();
                        let mut mh = Vec::new();
                        let mut deq = Vec::new();
                        for r in a..b {
                            acc_junc.get_into(r, &mut sb);
                            emit_seq_superkmers(&sb, k, 1, b_lo, b_hi, bucks, &mut mh, &mut deq);
                        }
                    },
                )
            } else {
                Vec::new()
            };

            let mut bb: Vec<Vec<Vec<u8>>> = (0..sk_per_batch).map(|_| Vec::new()).collect();
            for tv in t_bucks_r.into_iter().chain(t_bucks_p.into_iter()).chain(t_bucks_j.into_iter()) {
                for (bi, ch) in tv.into_iter().enumerate() {
                    if !ch.is_empty() {
                        bb[bi].push(ch);
                    }
                }
            }
            bb
        };
        t_part_acc += tb0.elapsed().as_secs_f64();

        let tc0 = Instant::now();
        let by_buck_m: Vec<Mutex<Vec<Vec<u8>>>> = by_buck.into_iter().map(Mutex::new).collect();
        let batch_res: Vec<(SegStore, usize, usize)> = par_fold(
            sk_per_batch,
            1,
            threads,
            || {
                (
                    LocalMap::<N>::new(init_lmap),
                    vec![0u64; L2_BLOOM_BITS >> 6],
                    Vec::<u8>::with_capacity(SK_MAX_LEN + 16),
                    SegStore::default(),
                    0usize,
                    0usize,
                )
            },
            |(lmap, seen1, seq, loc_store, cand_acc, solid_acc), a, b| {
                for bi in a..b {
                    let chunks = std::mem::take(&mut *by_buck_m[bi].lock().unwrap());
                    if chunks.is_empty() {
                        continue;
                    }
                    let tot_bytes: usize = chunks.iter().map(|ch| ch.len()).sum();
                    lmap.clear(max_keep_lmap);
                    #[cfg(test)]
                    let l2_two_pass_min: usize = 64;
                    #[cfg(not(test))]
                    let l2_two_pass_min: usize = 4096;
                    if min_c >= 2 && tot_bytes >= l2_two_pass_min {
                        seen1.fill(0);
                        for ch in &chunks {
                            let mut off = 0usize;
                            let clen = ch.len();
                            while off < clen {
                                let slen = (ch[off] as usize) | ((ch[off + 1] as usize) << 8);
                                let tag = ch[off + 2] & 3;
                                off += 3;
                                let nbytes = (slen + 3) >> 2;
                                let packed = &ch[off..off + nbytes];
                                off += nbytes;
                                let mut x = Okm::<N>::new();
                                let mut idx = 0usize;
                                let mut byte_idx = 0usize;
                                while idx < slen {
                                    let byte = unsafe { *packed.get_unchecked(byte_idx) };
                                    byte_idx += 1;
                                    let rem = (slen - idx).min(4);
                                    for sh in 0..rem {
                                        let base = (byte >> (2 * sh)) & 3;
                                        x.push(base, &c);
                                        idx += 1;
                                        if idx >= k {
                                            let (key, _) = x.canon();
                                            let h = key.hash();
                                            if tag != 0 {
                                                lmap.mark_cand(&key, h);
                                            } else {
                                                let b1 = (h as usize) & L2_BLOOM_MASK;
                                                let b2 = ((h >> 22) as usize) & L2_BLOOM_MASK;
                                                let w1 = unsafe { *seen1.get_unchecked(b1 >> 6) };
                                                let w2 = unsafe { *seen1.get_unchecked(b2 >> 6) };
                                                let m1 = 1u64 << (b1 & 63);
                                                let m2 = 1u64 << (b2 & 63);
                                                if (w1 & m1) != 0 && (w2 & m2) != 0 {
                                                    lmap.mark_cand(&key, h);
                                                } else {
                                                    unsafe {
                                                        *seen1.get_unchecked_mut(b1 >> 6) |= m1;
                                                        *seen1.get_unchecked_mut(b2 >> 6) |= m2;
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        for ch in &chunks {
                            let mut off = 0usize;
                            let clen = ch.len();
                            while off < clen {
                                let slen = (ch[off] as usize) | ((ch[off + 1] as usize) << 8);
                                let hdr = ch[off + 2];
                                let tag = hdr & 3;
                                let lb = (hdr >> 2) & 7;
                                let rb = (hdr >> 5) & 7;
                                off += 3;
                                let nbytes = (slen + 3) >> 2;
                                let packed = &ch[off..off + nbytes];
                                seq.clear();
                                let full = slen >> 2;
                                for j in 0..full {
                                    let byte = unsafe { *packed.get_unchecked(j) };
                                    seq.push(byte & 3);
                                    seq.push((byte >> 2) & 3);
                                    seq.push((byte >> 4) & 3);
                                    seq.push((byte >> 6) & 3);
                                }
                                if (slen & 3) != 0 {
                                    let byte = packed[full];
                                    for r in 0..(slen & 3) {
                                        seq.push((byte >> (2 * r)) & 3);
                                    }
                                }
                                off += nbytes;
                                let mut x = Okm::<N>::new();
                                for (idx, &base) in seq.iter().enumerate() {
                                    x.push(base, &c);
                                    if idx + 1 >= k {
                                        let p = idx + 1 - k;
                                        let (key, o) = x.canon();
                                        let h = key.hash();
                                        let mut ob = 0u8;
                                        let bn = if idx + 1 < slen { unsafe { *seq.get_unchecked(idx + 1) } } else { rb };
                                        if bn < 4 {
                                            ob |= if o == 0 { 1u8 << bn } else { 1u8 << (4 + (3 - bn)) };
                                        }
                                        let bp = if p > 0 { unsafe { *seq.get_unchecked(p - 1) } } else { lb };
                                        if bp < 4 {
                                            ob |= if o == 0 { 1u8 << (4 + bp) } else { 1u8 << (3 - bp) };
                                        }
                                        lmap.inc_existing(&key, h, tag, ob);
                                    }
                                }
                            }
                        }
                    } else {
                        for ch in &chunks {
                            let mut off = 0usize;
                            let clen = ch.len();
                            while off < clen {
                                let slen = (ch[off] as usize) | ((ch[off + 1] as usize) << 8);
                                let hdr = ch[off + 2];
                                let tag = hdr & 3;
                                let lb = (hdr >> 2) & 7;
                                let rb = (hdr >> 5) & 7;
                                off += 3;
                                let nbytes = (slen + 3) >> 2;
                                let packed = &ch[off..off + nbytes];
                                seq.clear();
                                let full = slen >> 2;
                                for j in 0..full {
                                    let byte = unsafe { *packed.get_unchecked(j) };
                                    seq.push(byte & 3);
                                    seq.push((byte >> 2) & 3);
                                    seq.push((byte >> 4) & 3);
                                    seq.push((byte >> 6) & 3);
                                }
                                if (slen & 3) != 0 {
                                    let byte = packed[full];
                                    for r in 0..(slen & 3) {
                                        seq.push((byte >> (2 * r)) & 3);
                                    }
                                }
                                off += nbytes;
                                let mut x = Okm::<N>::new();
                                for (idx, &base) in seq.iter().enumerate() {
                                    x.push(base, &c);
                                    if idx + 1 >= k {
                                        let p = idx + 1 - k;
                                        let (key, o) = x.canon();
                                        let h = key.hash();
                                        let mut ob = 0u8;
                                        let bn = if idx + 1 < slen { unsafe { *seq.get_unchecked(idx + 1) } } else { rb };
                                        if bn < 4 {
                                            ob |= if o == 0 { 1u8 << bn } else { 1u8 << (4 + (3 - bn)) };
                                        }
                                        let bp = if p > 0 { unsafe { *seq.get_unchecked(p - 1) } } else { lb };
                                        if bp < 4 {
                                            ob |= if o == 0 { 1u8 << (4 + bp) } else { 1u8 << (3 - bp) };
                                        }
                                        lmap.add(&key, h, tag, ob);
                                    }
                                }
                            }
                        }
                    }
                    *cand_acc += lmap.len;
                    let mut bsol = BucketSolid::<N>::from_lmap(lmap, min_c);
                    *solid_acc += bsol.keys.len();
                    bsol.compact_bucket(b_lo + bi, &c, loc_store);
                }
            },
        )
        .into_iter()
        .map(|(_, _, _, st, ca, sa)| (st, ca, sa))
        .collect();
        drop(by_buck_m);
        for (st, ca, sa) in batch_res {
            n_distinct_all += ca;
            n_solid_all += sa;
            global_store.merge_from(st);
        }
        t_cnt_acc += tc0.elapsed().as_secs_f64();
        crate::mem::relief();
    }
    drop(pseudo);
    drop(acc_junc);
    crate::mem::relief();

    eprintln!(
        "[part k={}] distinct {} solid {} -> {} bucket-segs ({:.2} GB 2-bit seq) [sk_part={:.1}s l2_compact={:.1}s]",
        k,
        n_distinct_all,
        n_solid_all,
        global_store.metas.len(),
        (global_store.words.len() * 8) as f64 / 1e9,
        t_part_acc,
        t_cnt_acc
    );

    // Phase 3: Cross-bucket boundary glue -> exact maximal Graph
    let mut g = glue_segs_to_graph::<N>(global_store, k, threads);
    crate::mem::relief();

    // Phase 4: Exact graph-based mercy
    if mercy {
        let added = add_mercy_to_graph::<N>(&mut g, reads, threads, mercy_llr_min, mercy_abstain);
        n_solid_all += added;
    }

    eprintln!(
        "[part k={}] done: {} nodes, {} edges, {} solid kmers ({:.1}s)",
        k,
        g.nodes.len(),
        g.n_edges(),
        n_solid_all,
        t_start.elapsed().as_secs_f64()
    );
    (g, n_solid_all)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::table::build_table_ex_ram_flat;

    fn make_reads(seqs: &[&[u8]]) -> Reads {
        let mut r = Reads {
            seq: Vec::new(),
            q2: Vec::new(),
            off: Vec::new(),
            lens: Vec::new(),
            nmask: Vec::new(),
            has_n: false,
            pair_sample: vec![0u16; (seqs.len() + 1) / 2],
            nsamples: 1,
            read_len: seqs.iter().map(|s| s.len()).max().unwrap_or(100),
            nbases: 0,
            active_pair: Vec::new(),
            q2_file: None,
            q2_words: 0,
            retired_read: Vec::new(),
        };
        let mut bit = 0usize;
        let mut cur_w = 0u64;
        let mut cur_q = 0u64;
        for s in seqs {
            r.off.push(r.nbases as u64);
            r.lens.push(s.len() as u16);
            for &b in *s {
                let code = match b {
                    65 => 0u64,
                    67 => 1u64,
                    71 => 2u64,
                    _ => 3u64,
                };
                cur_w |= code << (2 * bit);
                cur_q |= 3u64 << (2 * bit);
                bit += 1;
                if bit == 32 {
                    r.seq.push(cur_w);
                    r.q2.push(cur_q);
                    cur_w = 0;
                    cur_q = 0;
                    bit = 0;
                }
                r.nbases += 1;
            }
        }
        if bit > 0 {
            r.seq.push(cur_w);
            r.q2.push(cur_q);
        }
        r
    }

    fn gen_genome(len: usize, seed: u64) -> Vec<u8> {
        let bases = [65u8, 67u8, 71u8, 84u8];
        let mut x = seed;
        (0..len)
            .map(|_| {
                x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                bases[((x >> 32) & 3) as usize]
            })
            .collect()
    }

    #[test]
    fn test_partitioned_equals_monolithic_exact_k21_k49_k119() {
        // Synthetic branching genome (2 strains sharing a 300 bp repeat + a 150 bp circular phage)
        let rep = gen_genome(300, 111);
        let mut g1 = gen_genome(400, 222);
        g1.extend_from_slice(&rep);
        g1.extend_from_slice(&gen_genome(400, 333));
        let mut g2 = gen_genome(400, 444);
        g2.extend_from_slice(&rep);
        g2.extend_from_slice(&gen_genome(400, 555));
        let cyc = gen_genome(220, 666);

        let mut read_storage: Vec<Vec<u8>> = Vec::new();
        for g in [&g1, &g2] {
            for pos in (0..g.len() - 150).step_by(5) {
                for _ in 0..3 {
                    read_storage.push(g[pos..pos + 150].to_vec());
                }
            }
        }
        // Circular reads
        let mut cyc2 = cyc.clone();
        cyc2.extend_from_slice(&cyc);
        for pos in (0..cyc.len()).step_by(4) {
            for _ in 0..3 {
                read_storage.push(cyc2[pos..pos + 140].to_vec());
            }
        }
        let refs: Vec<&[u8]> = read_storage.iter().map(|v| v.as_slice()).collect();
        let reads = make_reads(&refs);

        // Test k=21 (N=1), k=49 (N=2), k=119 (N=4)
        for &(k, n_words) in &[(21usize, 1usize), (49, 2), (119, 4)] {
            macro_rules! run_check {
                ($N:expr) => {{
                    let mut t = build_table_ex_ram_flat::<$N>(
                        &reads, FlatSeqs::default(), FlatSeqs::default(), &[],
                        k, k, 2, 2, false, 1, 0, 0.0, true, 0.0, false,
                    );
                    let mut ug = build_unitigs::<$N>(&mut t, 2, false);
                    let g_mono = build_graph::<$N>(&t, &mut ug, 2);

                    let (g_part, nsolid_p) = build_graph_partitioned::<$N>(
                        &reads, FlatSeqs::default(), FlatSeqs::default(),
                        k, k, 2, 2, false, 1, 0, 0.0, true, 4.0,
                    );
                    assert_eq!(nsolid_p, t.n_kmers(), "k={} nsolid mismatch", k);
                    assert_eq!(g_part.nodes.len(), g_mono.nodes.len(), "k={} node count mismatch", k);
                    assert_eq!(g_part.n_edges(), g_mono.n_edges(), "k={} edge count mismatch", k);
                    for i in 0..g_mono.nodes.len() {
                        assert_eq!(g_part.nodes[i].seq, g_mono.nodes[i].seq, "k={} node {} seq mismatch", k, i);
                        assert_eq!(g_part.nodes[i].nk, g_mono.nodes[i].nk, "k={} node {} nk mismatch", k, i);
                        assert_eq!(g_part.nodes[i].sum as u64, g_mono.nodes[i].sum as u64, "k={} node {} sum mismatch", k, i);
                        let mut a1 = g_part.adj[2 * i].clone();
                        let mut a2 = g_mono.adj[2 * i].clone();
                        a1.sort_unstable();
                        a2.sort_unstable();
                        assert_eq!(a1, a2, "k={} node {} adj0 mismatch", k, i);
                        let mut b1 = g_part.adj[2 * i + 1].clone();
                        let mut b2 = g_mono.adj[2 * i + 1].clone();
                        b1.sort_unstable();
                        b2.sort_unstable();
                        assert_eq!(b1, b2, "k={} node {} adj1 mismatch", k, i);
                    }
                }};
            }
            match n_words {
                1 => run_check!(1),
                2 => run_check!(2),
                _ => run_check!(4),
            }
        }
    }

    #[test]
    fn test_partitioned_1pass_spill_equals_monolithic_exact() {
        // Exercises the 1-pass unlinked-file sk_batches spill (sk_batches=4) against monolithic
        // across k=21 (N=1), k=49 (N=2), k=119 (N=4) with both reads and pseudo sequences.
        let rep = gen_genome(300, 1111);
        let mut g1 = gen_genome(450, 2222);
        g1.extend_from_slice(&rep);
        g1.extend_from_slice(&gen_genome(450, 3333));
        let mut g2 = gen_genome(450, 4444);
        g2.extend_from_slice(&rep);
        g2.extend_from_slice(&gen_genome(450, 5555));
        let cyc = gen_genome(240, 6666);

        let mut read_storage: Vec<Vec<u8>> = Vec::new();
        for g in [&g1, &g2] {
            for pos in (0..g.len() - 150).step_by(5) {
                for _ in 0..3 {
                    read_storage.push(g[pos..pos + 150].to_vec());
                }
            }
        }
        let mut cyc2 = cyc.clone();
        cyc2.extend_from_slice(&cyc);
        for pos in (0..cyc.len()).step_by(4) {
            for _ in 0..3 {
                read_storage.push(cyc2[pos..pos + 140].to_vec());
            }
        }
        let refs: Vec<&[u8]> = read_storage.iter().map(|v| v.as_slice()).collect();
        let reads = make_reads(&refs);

        let pseudo_seq = gen_genome(320, 7777);

        for &(k, n_words) in &[(21usize, 1usize), (49, 2), (119, 4)] {
            macro_rules! run_spill_check {
                ($N:expr) => {{
                    let pseudo_mono = FlatSeqs::from_vecs(vec![pseudo_seq.clone()]);
                    let pseudo_part = FlatSeqs::from_vecs(vec![pseudo_seq.clone()]);
                    let mut t = build_table_ex_ram_flat::<$N>(
                        &reads, pseudo_mono, FlatSeqs::default(), &[],
                        k, k, 2, 2, false, 1, 0, 0.0, true, 0.0, false,
                    );
                    let mut ug = build_unitigs::<$N>(&mut t, 2, false);
                    let g_mono = build_graph::<$N>(&t, &mut ug, 2);

                    let (g_part, nsolid_p) = build_graph_partitioned_inner::<$N>(
                        &reads, pseudo_part, FlatSeqs::default(),
                        k, k, 2, 2, false, 1, 0, 0.0, true, 4.0, Some(4),
                    );
                    assert_eq!(nsolid_p, t.n_kmers(), "spill k={} nsolid mismatch", k);
                    assert_eq!(g_part.nodes.len(), g_mono.nodes.len(), "spill k={} node count mismatch", k);
                    assert_eq!(g_part.n_edges(), g_mono.n_edges(), "spill k={} edge count mismatch", k);
                    for i in 0..g_mono.nodes.len() {
                        assert_eq!(g_part.nodes[i].seq, g_mono.nodes[i].seq, "spill k={} node {} seq mismatch", k, i);
                        assert_eq!(g_part.nodes[i].nk, g_mono.nodes[i].nk, "spill k={} node {} nk mismatch", k, i);
                        assert_eq!(g_part.nodes[i].sum as u64, g_mono.nodes[i].sum as u64, "spill k={} node {} sum mismatch", k, i);
                        let mut a1 = g_part.adj[2 * i].clone();
                        let mut a2 = g_mono.adj[2 * i].clone();
                        a1.sort_unstable();
                        a2.sort_unstable();
                        assert_eq!(a1, a2, "spill k={} node {} adj0 mismatch", k, i);
                        let mut b1 = g_part.adj[2 * i + 1].clone();
                        let mut b2 = g_mono.adj[2 * i + 1].clone();
                        b1.sort_unstable();
                        b2.sort_unstable();
                        assert_eq!(b1, b2, "spill k={} node {} adj1 mismatch", k, i);
                    }
                }};
            }
            match n_words {
                1 => run_spill_check!(1),
                2 => run_spill_check!(2),
                _ => run_spill_check!(4),
            }
        }
    }
}
