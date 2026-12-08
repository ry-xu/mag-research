// ec.rs: Deterministic 2-Pass Pure-Rust k-mer Spectrum Read Error Corrector + Uncorrectable Tail Masker.
// Runs in-place on packed 2-bit `Reads` before multi-k DBG construction:
//   - Zero temp FASTQ disk I/O
//   - Zero extra peak RAM (k=23 table is dropped before k=21 starts)
//   - 100% bit-exact 4t == 2t deterministic (pure per-read function of read_seq + immutable k-mer table)
//   - Strain-safe: protects minor alleles (only corrects count <= max_err_cnt with >=5x ratio & unique >=2-kmer confirmation)
//   - Tail masking (only for med_cov >= 6, preserving 3-5x low-depth reads): masks uncorrectable 3'/5' error tails as N

use crate::io::{par_fold, EcUndoLog, Reads};
use crate::kmer::{Kctx, Km, Okm};
use crate::table::{
    build_table_ex_ram, emit_seq_superkmers, for_kmers, FTable, LocalMap, COUNT_MASK,
    L2_BLOOM_BITS, L2_BLOOM_MASK, SK_BUCKS, SK_MAX_LEN,
};
use std::sync::Mutex;

/// Exact 38-bit bijection for 4 B/slot quotiented k<=19 EC table (12-bit shard + 26-bit rem + 6-bit count = 32 bits!).
const MASK38: u64 = (1u64 << 38) - 1;
const REM26_MASK: u32 = (1u32 << 26) - 1;

#[inline(always)]
fn biject38(mut x: u64) -> u64 {
    x = x.wrapping_mul(0x1a75_b3d4_c1f) & MASK38;
    x ^= x >> 19;
    x = x.wrapping_mul(0x15e8_a937_b25) & MASK38;
    x ^= x >> 19;
    x
}

#[inline(always)]
fn inv_biject38(mut x: u64) -> u64 {
    x ^= x >> 19;
    x = x.wrapping_mul(0x1e23_3382_8ad) & MASK38;
    x ^= x >> 19;
    x = x.wrapping_mul(0x31d5_73f2_fdf) & MASK38;
    x
}

#[inline(always)]
fn quant6_encode(c: u16) -> u32 {
    if c < 32 {
        return c as u32;
    }
    let raw_e = (31u32 - (c as u32).leading_zeros()).saturating_sub(5);
    if raw_e >= 8 {
        return 63;
    }
    let m = ((c as u32) >> (raw_e + 3)) & 3;
    32 + (raw_e << 2) + m
}

#[inline(always)]
fn quant6_decode(q: u32) -> u32 {
    if q < 32 {
        return q;
    }
    let idx = q - 32;
    let e = idx >> 2;
    let m = idx & 3;
    (4 + m) << (e + 3)
}

#[inline(always)]
fn home32(cap: usize, rem: u32) -> usize {
    let mut h = (rem as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    h ^= h >> 30;
    ((h as u128 * cap as u128) >> 64) as usize
}

struct CompactEc32 {
    shards: Vec<Vec<u32>>,
    n_kmers: usize,
}

impl CompactEc32 {
    fn build(reads: &Reads, k: usize, min_count: u32, threads: usize, max_ram_gb: f64) -> Self {
        let t0 = Instant::now();
        let c = Kctx::new(k);
        let min_c = min_count.min(0x3F00) as u16;
        const NSH: usize = 4096;
        let auto_est = (reads.nbases / 6).max(1 << 20);
        let init_sh = (auto_est * 118 / 100 / NSH).max(64);
        let shards_m: Vec<Mutex<(Vec<u32>, usize)>> = (0..NSH)
            .map(|_| Mutex::new((vec![0u32; init_sh], 0usize)))
            .collect();
        let est_sk_bytes = reads.nbases.saturating_mul(2) / 3;
        let target_sk_bytes: usize = if max_ram_gb > 0.0 && max_ram_gb <= 12.0 {
            192 * 1024 * 1024
        } else {
            384 * 1024 * 1024
        };
        let mut sk_batches = 1usize;
        while sk_batches < 64 && est_sk_bytes / sk_batches > target_sk_bytes {
            sk_batches <<= 1;
        }
        sk_batches = sk_batches.min(SK_BUCKS);
        let sk_per_batch = SK_BUCKS / sk_batches;
        let init_lmap = (auto_est * 2 / SK_BUCKS).next_power_of_two().clamp(1 << 14, 1 << 18);
        let max_keep_lmap = (init_lmap * 2).clamp(1 << 17, 1 << 19);
        let nr = reads.n();
        let mut n_distinct = 0usize;

        for batch in 0..sk_batches {
            let b_lo = batch * sk_per_batch;
            let b_hi = b_lo + sk_per_batch;
            let t_bucks: Vec<Vec<Vec<u8>>> = par_fold(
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
            let mut by_buck: Vec<Vec<Vec<u8>>> = (0..sk_per_batch).map(|_| Vec::new()).collect();
            for tv in t_bucks {
                for (bi, ch) in tv.into_iter().enumerate() {
                    if !ch.is_empty() {
                        by_buck[bi].push(ch);
                    }
                }
            }
            let by_buck_m: Vec<Mutex<Vec<Vec<u8>>>> = by_buck.into_iter().map(Mutex::new).collect();
            let nd: usize = par_fold(
                sk_per_batch,
                1,
                threads,
                || {
                    (
                        LocalMap::<1>::new(init_lmap),
                        vec![0u64; L2_BLOOM_BITS >> 6],
                        Vec::<u8>::with_capacity(SK_MAX_LEN + 16),
                        Vec::<(u16, u32)>::new(),
                        0usize,
                    )
                },
                |(lmap, seen1, seq, solid_buf, cand_acc), a, b| {
                    for bi in a..b {
                        let chunks = std::mem::take(&mut *by_buck_m[bi].lock().unwrap());
                        if chunks.is_empty() {
                            continue;
                        }
                        let tot_bytes: usize = chunks.iter().map(|ch| ch.len()).sum();
                        lmap.clear(max_keep_lmap);
                        if min_c >= 2 && tot_bytes >= 4096 {
                            seen1.fill(0);
                            for ch in &chunks {
                                let mut off = 0usize;
                                let clen = ch.len();
                                while off < clen {
                                    let slen = (ch[off] as usize) | ((ch[off + 1] as usize) << 8);
                                    off += 3;
                                    let nbytes = (slen + 3) >> 2;
                                    let packed = &ch[off..off + nbytes];
                                    off += nbytes;
                                    let mut x = Okm::<1>::new();
                                    let mut idx = 0usize;
                                    let mut byte_idx = 0usize;
                                    while idx < slen {
                                        let byte = unsafe { *packed.get_unchecked(byte_idx) };
                                        byte_idx += 1;
                                        let rem = (slen - idx).min(4);
                                        for sh in 0..rem {
                                            x.push((byte >> (2 * sh)) & 3, &c);
                                            idx += 1;
                                            if idx >= k {
                                                let (key, _) = x.canon();
                                                let h = key.hash();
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
                            for ch in &chunks {
                                let mut off = 0usize;
                                let clen = ch.len();
                                while off < clen {
                                    let slen = (ch[off] as usize) | ((ch[off + 1] as usize) << 8);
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
                                    let mut x = Okm::<1>::new();
                                    for (idx, &base) in seq.iter().enumerate() {
                                        x.push(base, &c);
                                        if idx + 1 >= k {
                                            let (key, _) = x.canon();
                                            let h = key.hash();
                                            lmap.inc_existing(&key, h, 0, 0);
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
                                    let mut x = Okm::<1>::new();
                                    for (idx, &base) in seq.iter().enumerate() {
                                        x.push(base, &c);
                                        if idx + 1 >= k {
                                            let (key, _) = x.canon();
                                            let h = key.hash();
                                            lmap.add(&key, h, 0, 0);
                                        }
                                    }
                                }
                            }
                        }
                        *cand_acc += lmap.len;
                        solid_buf.clear();
                        for (i, key) in lmap.keys.iter().enumerate() {
                            if key.is_empty() {
                                continue;
                            }
                            let cnt = lmap.cnt[i] & COUNT_MASK;
                            if cnt >= min_c {
                                let bj = biject38(key.0[0]);
                                let s = (bj >> 26) as u16;
                                let rem = (bj as u32) & REM26_MASK;
                                let q = quant6_encode(cnt);
                                solid_buf.push((s, (q << 26) | rem));
                            }
                        }
                        solid_buf.sort_unstable_by_key(|x| x.0);
                        let mut i = 0;
                        while i < solid_buf.len() {
                            let s = solid_buf[i].0 as usize;
                            let st = i;
                            i += 1;
                            while i < solid_buf.len() && solid_buf[i].0 as usize == s {
                                i += 1;
                            }
                            let mut guard = shards_m[s].lock().unwrap();
                            let (ref mut slots, ref mut len) = *guard;
                            let need = *len + (i - st);
                            if need * 50 > slots.len() * 41 {
                                let ncap = (need * 124 / 100 + 16).max(slots.len() * 5 / 4);
                                let mut ns = vec![0u32; ncap];
                                for &v in slots.iter() {
                                    if (v >> 26) != 0 {
                                        let rem = v & REM26_MASK;
                                        let mut j = home32(ncap, rem);
                                        while (ns[j] >> 26) != 0 {
                                            j += 1;
                                            if j == ncap {
                                                j = 0;
                                            }
                                        }
                                        ns[j] = v;
                                    }
                                }
                                *slots = ns;
                            }
                            let cap = slots.len();
                            for &(_, val) in &solid_buf[st..i] {
                                let rem = val & REM26_MASK;
                                let mut j = home32(cap, rem);
                                loop {
                                    let cur = unsafe { *slots.get_unchecked(j) };
                                    if (cur >> 26) == 0 {
                                        unsafe { *slots.get_unchecked_mut(j) = val };
                                        *len += 1;
                                        break;
                                    }
                                    if (cur & REM26_MASK) == rem {
                                        unsafe { *slots.get_unchecked_mut(j) = val };
                                        break;
                                    }
                                    j += 1;
                                    if j == cap {
                                        j = 0;
                                    }
                                }
                            }
                        }
                    }
                },
            )
            .into_iter()
            .map(|x| x.4)
            .sum();
            n_distinct += nd;
            drop(by_buck_m);
            crate::mem::relief();
        }
        let mut shards = Vec::with_capacity(NSH);
        let mut n_kmers = 0usize;
        for m in shards_m {
            let (sl, len) = m.into_inner().unwrap();
            n_kmers += len;
            shards.push(sl);
        }
        let gb = (shards.iter().map(|v| v.len()).sum::<usize>() * 4) as f64 / 1e9;
        eprintln!(
            "[ec-table32 k={}] distinct {} solid {} ({:.2} GB, 4 B/slot) in {:.1}s",
            k,
            n_distinct,
            n_kmers,
            gb,
            t0.elapsed().as_secs_f64()
        );
        CompactEc32 { shards, n_kmers }
    }

    #[inline(always)]
    fn lookup_count(&self, key: &Km<1>) -> u32 {
        let bj = biject38(key.0[0]);
        let s = (bj >> 26) as usize;
        let rem = (bj as u32) & REM26_MASK;
        let slots = unsafe { self.shards.get_unchecked(s) };
        let cap = slots.len();
        let mut i = home32(cap, rem);
        loop {
            let v = unsafe { *slots.get_unchecked(i) };
            let q = v >> 26;
            if q == 0 {
                return 0;
            }
            if (v & REM26_MASK) == rem {
                return quant6_decode(q);
            }
            i += 1;
            if i == cap {
                i = 0;
            }
        }
    }
}

enum EcTable {
    Full(FTable<1>),
    Compact32(CompactEc32),
}

impl EcTable {
    #[inline(always)]
    fn lookup_count(&self, key: &Km<1>) -> u32 {
        match self {
            EcTable::Full(t) => t.lookup_count(key),
            EcTable::Compact32(t) => t.lookup_count(key),
        }
    }
    fn n_kmers(&self) -> usize {
        match self {
            EcTable::Full(t) => t.n_kmers(),
            EcTable::Compact32(t) => t.n_kmers,
        }
    }
}
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::Instant;

/// Tight L3/SLC-resident 64-byte-blocked Bloom filter built from FTable<1> in parallel (~0.1s).
/// Accelerates BOTH CPU and GPU EC negative probes (1 cache line, 3 bits per key)!
struct EcBloom {
    bits: Vec<u64>,
    blk_mask: usize,
}

impl EcBloom {
    fn build(tbl: &EcTable, threads: usize, max_ram_gb: f64) -> Option<Self> {
        let n_keys = tbl.n_kmers().max(1024);
        let max_nblk: usize = if max_ram_gb == 0.0 || max_ram_gb >= 14.0 {
            8_388_608 // 512 MB (4.29B bits)
        } else {
            4_194_304 // 256 MB (2.15B bits)
        };
        let nblk = (n_keys.saturating_mul(12) / 512).next_power_of_two().clamp(1024, max_nblk);
        // Bypass saturated Bloom (< 10 bits/key) to avoid paying Bloom miss + DRAM miss.
        if n_keys.saturating_mul(10) > nblk.saturating_mul(512) {
            return None;
        }
        let blk_mask = nblk - 1;
        let bits_at: Vec<AtomicU64> = (0..nblk * 8).map(|_| AtomicU64::new(0)).collect();
        match tbl {
            EcTable::Full(ft) => {
                let nsh = ft.shards.len();
                par_fold(nsh, 16, threads, || (), |_, a, b| {
                    for s in a..b {
                        let sh = &ft.shards[s];
                        sh.for_each_occupied(s, |_, key| {
                            let h = Self::mix(key.0[0]);
                            let blk = ((h as usize) & blk_mask) << 3;
                            unsafe {
                                bits_at.get_unchecked(blk + (((h >> 24) as usize) & 7)).fetch_or(1u64 << ((h >> 27) & 63), Relaxed);
                                bits_at.get_unchecked(blk + (((h >> 33) as usize) & 7)).fetch_or(1u64 << ((h >> 36) & 63), Relaxed);
                                bits_at.get_unchecked(blk + (((h >> 42) as usize) & 7)).fetch_or(1u64 << ((h >> 45) & 63), Relaxed);
                            }
                        });
                    }
                });
            }
            EcTable::Compact32(ct) => {
                let nsh = ct.shards.len();
                par_fold(nsh, 16, threads, || (), |_, a, b| {
                    for s in a..b {
                        let top = (s as u64) << 26;
                        for &v in &ct.shards[s] {
                            if (v >> 26) != 0 {
                                let raw = inv_biject38(top | ((v & REM26_MASK) as u64));
                                let h = Self::mix(raw);
                                let blk = ((h as usize) & blk_mask) << 3;
                                unsafe {
                                    bits_at.get_unchecked(blk + (((h >> 24) as usize) & 7)).fetch_or(1u64 << ((h >> 27) & 63), Relaxed);
                                    bits_at.get_unchecked(blk + (((h >> 33) as usize) & 7)).fetch_or(1u64 << ((h >> 36) & 63), Relaxed);
                                    bits_at.get_unchecked(blk + (((h >> 42) as usize) & 7)).fetch_or(1u64 << ((h >> 45) & 63), Relaxed);
                                }
                            }
                        }
                    }
                });
            }
        }
        let bits: Vec<u64> = unsafe {
            let mut v = std::mem::ManuallyDrop::new(bits_at);
            Vec::from_raw_parts(v.as_mut_ptr() as *mut u64, v.len(), v.capacity())
        };
        Some(EcBloom { bits, blk_mask })
    }
    #[inline(always)]
    fn mix(mut x: u64) -> u64 {
        x ^= x >> 30;
        x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
        x ^= x >> 27;
        x = x.wrapping_mul(0x94d0_49bb_1331_11eb);
        x ^ (x >> 31)
    }
    #[inline(always)]
    fn has(&self, k: u64) -> bool {
        let h = Self::mix(k);
        let blk = ((h as usize) & self.blk_mask) << 3;
        unsafe {
            (((*self.bits.get_unchecked(blk + (((h >> 24) as usize) & 7)) >> ((h >> 27) & 63))
                & (*self.bits.get_unchecked(blk + (((h >> 33) as usize) & 7)) >> ((h >> 36) & 63))
                & (*self.bits.get_unchecked(blk + (((h >> 42) as usize) & 7)) >> ((h >> 45) & 63)))
                & 1)
                != 0
        }
    }
}

#[inline(always)]
fn lookup_cnt(key: &Km<1>, t: &EcTable, bl: Option<&EcBloom>) -> u32 {
    if let Some(b) = bl {
        if !b.has(key.0[0]) {
            return 0;
        }
    }
    t.lookup_count(key)
}

#[inline(always)]
fn kmer_cnt(seq: &[u8], start: usize, c: &Kctx, t: &EcTable, bl: Option<&EcBloom>) -> u32 {
    let k = c.k;
    let mut x = Okm::<1>::new();
    for &b in &seq[start..start + k] {
        if b > 3 {
            return 0;
        }
        x.push(b, c);
    }
    let key: Km<1> = x.canon().0;
    lookup_cnt(&key, t, bl)
}

#[inline]
fn try_fix_right(
    cur: &mut [u8],
    pos: usize,
    c0: u32,
    solid_thr: u32,
    ratio_mul: u32,
    c: &Kctx,
    t: &EcTable,
    bl: Option<&EcBloom>,
) -> Option<u8> {
    let k = c.k;
    let l = cur.len();
    let orig = cur[pos];
    if orig > 3 {
        return None;
    }
    let ks = pos + 1 - k;
    // Build base (k-1)-mer prefix [ks .. pos) ONCE instead of 19-base rebuild per candidate!
    let mut base_x = Okm::<1>::new();
    for &bb in &cur[ks..pos] {
        if bb > 3 {
            return None;
        }
        base_x.push(bb, c);
    }
    let look = 4usize.min(l - pos);
    let req_conf = if look >= 2 { 2 } else { 1 };
    let min_first = if look == 1 {
        solid_thr.max(3).max(c0.saturating_mul(ratio_mul))
    } else {
        solid_thr.max(2).max(c0.saturating_mul(ratio_mul))
    };

    let mut best_b = 4u8;
    let mut n_pass = 0u32;
    for b in 0..4u8 {
        if b == orig {
            continue;
        }
        let mut x = base_x.next(b, c);
        let cf = lookup_cnt(&x.canon().0, t, bl);
        if cf >= min_first {
            let mut conf = 1usize;
            for j in 1..look {
                let nb = unsafe { *cur.get_unchecked(pos + j) };
                if nb > 3 {
                    break;
                }
                x.push(nb, c);
                if lookup_cnt(&x.canon().0, t, bl) >= solid_thr {
                    conf += 1;
                } else {
                    break;
                }
            }
            if conf >= req_conf {
                n_pass += 1;
                best_b = b;
            }
        }
    }
    if n_pass == 1 {
        Some(best_b)
    } else {
        None
    }
}

#[inline]
fn try_fix_left(
    cur: &mut [u8],
    pos: usize,
    c0: u32,
    solid_thr: u32,
    ratio_mul: u32,
    c: &Kctx,
    t: &EcTable,
    bl: Option<&EcBloom>,
) -> Option<u8> {
    let k = c.k;
    let orig = cur[pos];
    if orig > 3 {
        return None;
    }
    // Build base k-mer [pos .. pos+k) ONCE; mutate only top base of f / bottom base of r!
    let mut base_x = Okm::<1>::new();
    for &bb in &cur[pos..pos + k] {
        if bb > 3 {
            return None;
        }
        base_x.push(bb, c);
    }
    let look = 4usize.min(pos + 1);
    let req_conf = if look >= 2 { 2 } else { 1 };
    let min_first = if look == 1 {
        solid_thr.max(3).max(c0.saturating_mul(ratio_mul))
    } else {
        solid_thr.max(2).max(c0.saturating_mul(ratio_mul))
    };

    let top_mask = !(3u64 << c.top_bit);
    let mut best_b = 4u8;
    let mut n_pass = 0u32;
    for b in 0..4u8 {
        if b == orig {
            continue;
        }
        let mut x = base_x;
        x.f.0[0] = (x.f.0[0] & top_mask) | ((b as u64) << c.top_bit);
        x.r.0[0] = (x.r.0[0] & !3u64) | ((3 - b) as u64);
        let cf = lookup_cnt(&x.canon().0, t, bl);
        if cf >= min_first {
            let mut conf = 1usize;
            for j in 1..look {
                let pb = unsafe { *cur.get_unchecked(pos - j) };
                if pb > 3 {
                    break;
                }
                x = x.prev(pb, c);
                if lookup_cnt(&x.canon().0, t, bl) >= solid_thr {
                    conf += 1;
                } else {
                    break;
                }
            }
            if conf >= req_conf {
                n_pass += 1;
                best_b = b;
            }
        }
    }
    if n_pass == 1 {
        Some(best_b)
    } else {
        None
    }
}

fn run_one_pass(reads: &mut Reads, ec_k: usize, threads: usize, pass_idx: usize, do_tail_mask: bool, local_bin: bool, use_gpu: bool, max_ram_gb: f64, undo: &mut EcUndoLog) {
    let t0 = Instant::now();
    let ram_cap_gb = if max_ram_gb > 0.0 { max_ram_gb } else { 20.0 };
    let est_ec_bytes = (reads.nbases / 6).saturating_mul(10).saturating_add(reads.nbases / 4);
    let use_compact32 = ec_k <= 19 && est_ec_bytes > (ram_cap_gb * 0.72 * 1_073_741_824.0) as usize;
    let tbl = if use_compact32 {
        EcTable::Compact32(CompactEc32::build(reads, ec_k, 2, threads, ram_cap_gb))
    } else if use_gpu {
        if let Some(t) = crate::gpu::build_table_gpu_w1_nobloom(reads, ec_k, 2, threads) {
            EcTable::Full(t)
        } else {
            EcTable::Full(build_table_ex_ram::<1>(reads, Vec::new(), Vec::new(), &[], 0, ec_k, 2, threads, false, 0, 0, 0.0, true, max_ram_gb))
        }
    } else {
        EcTable::Full(build_table_ex_ram::<1>(reads, Vec::new(), Vec::new(), &[], 0, ec_k, 2, threads, false, 0, 0, 0.0, true, max_ram_gb))
    };
    let ec_bloom = EcBloom::build(&tbl, threads, max_ram_gb);
    let bl = ec_bloom.as_ref();
    let c = Kctx::new(ec_k);
    let nr = reads.n();
    const MAX_EDITS: usize = 8;

    let parts: Vec<(Vec<(u64, u8)>, Vec<u64>, usize, usize, usize)> = par_fold(
        nr,
        4096,
        threads,
        || (Vec::new(), Vec::new(), 0usize, 0usize, 0usize),
        |st, a, b| {
            let (edits_out, masks_out, reads_fixed, bases_fixed, bases_masked) = st;
            let mut rb = Vec::new();
            let mut cur = Vec::new();
            let mut cnts: Vec<u32> = Vec::new();
            let mut pos_cnts: Vec<u32> = Vec::new();

            for r in a..b {
                if !reads.is_active(r) { continue; }
                reads.get_into(r, &mut rb);
                let l = rb.len();
                if l < ec_k + 4 {
                    continue;
                }
                let m = l - ec_k + 1;
                cnts.clear();
                cnts.resize(m, 0);
                pos_cnts.clear();
                // Exact Stride-8 pre-scan (STRIDE = 8 < ec_k = 19):
                // Every base error or N kills 19 consecutive k-mers (>= 2 stride-8 probes),
                // so any solid-to-solid stride-8 interval [a..b] is mathematically error-free!
                const EC_STRIDE: usize = 8;
                let kmask = c.masks[0];
                let top_bit = c.top_bit;
                let mut fw: u64 = 0;
                let mut rv: u64 = 0;
                let mut valid = 0usize;
                let mut probes: [(u64, u32); 64] = [(0, 0); 64];
                let mut n_pr = 0usize;
                let flush_probes = |probes: &[(u64, u32)], n_pr: usize, cnts: &mut [u32], pos_cnts: &mut Vec<u32>| {
                    for pi in 0..n_pr {
                        if let Some(b) = bl {
                            if pi + 6 < n_pr {
                                let pk = unsafe { probes.get_unchecked(pi + 6).0 };
                                let ph = EcBloom::mix(pk);
                                let pblk = ((ph as usize) & b.blk_mask) << 3;
                                #[cfg(target_arch = "aarch64")]
                                unsafe {
                                    let ptr = b.bits.as_ptr().add(pblk);
                                    std::arch::asm!("prfm pldl1keep, [{p}]", p = in(reg) ptr, options(nostack, readonly, preserves_flags));
                                }
                                #[cfg(target_arch = "x86_64")]
                                unsafe {
                                    let ptr = b.bits.as_ptr().add(pblk) as *const i8;
                                    std::arch::x86_64::_mm_prefetch(ptr, std::arch::x86_64::_MM_HINT_T0);
                                }
                            }
                        }
                        let (kk, pp) = unsafe { *probes.get_unchecked(pi) };
                        let key = Km::<1>([kk]);
                        let v = lookup_cnt(&key, &tbl, bl);
                        if v > 0 {
                            unsafe { *cnts.get_unchecked_mut(pp as usize) = v; }
                            if v >= 2 {
                                pos_cnts.push(v);
                            }
                        }
                    }
                };
                for (idx, &b) in rb.iter().enumerate() {
                    if b > 3 {
                        valid = 0;
                        fw = 0;
                        rv = 0;
                        continue;
                    }
                    let bu = b as u64;
                    fw = ((fw << 2) | bu) & kmask;
                    rv = (rv >> 2) | ((3 - bu) << top_bit);
                    valid += 1;
                    if valid >= ec_k {
                        let p = idx + 1 - ec_k;
                        if (p & (EC_STRIDE - 1)) == 0 || p + 1 == m {
                            let kk = if fw <= rv { fw } else { rv };
                            probes[n_pr] = (kk, p as u32);
                            n_pr += 1;
                            if n_pr == 64 {
                                flush_probes(&probes, n_pr, &mut cnts, &mut pos_cnts);
                                n_pr = 0;
                            }
                        }
                    }
                }
                if n_pr > 0 {
                    flush_probes(&probes, n_pr, &mut cnts, &mut pos_cnts);
                }
                if pos_cnts.is_empty() {
                    continue;
                }
                pos_cnts.sort_unstable();
                let med_cov = pos_cnts[pos_cnts.len() / 2];
                let solid_thr: u32 = (med_cov / 8).clamp(2, 6);
                let max_err_cnt: u32 = if local_bin { 0 } else if med_cov >= 16 { (med_cov / 10).min(4) } else { 0 };
                let lowq_err_cnt: u32 = if local_bin || !reads.has_qual() { 0 } else if med_cov >= 40 { (med_cov / 20).min(15) } else { max_err_cnt };
                let halo_scan_thr: u32 = solid_thr.max(lowq_err_cnt.saturating_add(1));

                // Check if all stride-8 probes are solid (error-free fast path!)
                let mut all_solid = true;
                let mut sp = 0usize;
                while sp < m {
                    if cnts[sp] < halo_scan_thr {
                        all_solid = false;
                        break;
                    }
                    if sp + 1 == m {
                        break;
                    }
                    sp = (sp + EC_STRIDE).min(m - 1);
                }
                if all_solid {
                    continue;
                }
                // Fill solid-to-solid intervals with 0 lookups; probe exact k-mers ONLY across transitions!
                let mut a = 0usize;
                while a + 1 < m {
                    let b = (a + EC_STRIDE).min(m - 1);
                    let sa = cnts[a] >= halo_scan_thr;
                    let sb = cnts[b] >= halo_scan_thr;
                    if sa && sb {
                        let fill = cnts[a].min(cnts[b]);
                        for q in (a + 1)..b {
                            cnts[q] = fill;
                        }
                    } else if sa != sb {
                        let mut rx = Okm::<1>::new();
                        let mut rv = 0usize;
                        let start_q = a + 1;
                        let end_pos = (b - 1) + ec_k;
                        for idx in start_q..end_pos {
                            let bb = unsafe { *rb.get_unchecked(idx) };
                            if bb > 3 {
                                rv = 0;
                                continue;
                            }
                            rx.push(bb, &c);
                            rv += 1;
                            if rv >= ec_k {
                                let q = idx + 1 - ec_k;
                                cnts[q] = lookup_cnt(&rx.canon().0, &tbl, bl);
                            }
                        }
                    }
                    a = b;
                }

                // Find longest solid run [best_l ..= best_r]
                let mut best_l = usize::MAX;
                let mut best_r = 0usize;
                let mut best_len = 0usize;
                let mut i = 0usize;
                while i < m {
                    if cnts[i] >= halo_scan_thr {
                        let s = i;
                        while i < m && cnts[i] >= halo_scan_thr {
                            i += 1;
                        }
                        let len = i - s;
                        if len > best_len {
                            best_len = len;
                            best_l = s;
                            best_r = i - 1;
                        }
                    } else {
                        i += 1;
                    }
                }
                if best_len == 0 {
                    continue;
                }
                if best_len == m {
                    continue;
                }

                cur.clear();
                cur.extend_from_slice(&rb);
                let mut n_edits = 0usize;

                // Walk RIGHT from best_r + ec_k to l - 1
                let mut pos = best_r + ec_k;
                while pos < l && n_edits < MAX_EDITS {
                    let ks = pos + 1 - ec_k;
                    let c0 = kmer_cnt(&cur, ks, &c, &tbl, bl);
                    if c0 >= halo_scan_thr {
                        pos += 1;
                        continue;
                    }
                    let is_lowq = !!reads.has_qual() && reads.base_qual(r, pos) <= 1;
                    let (allow, rmul, sthr) = if c0 <= max_err_cnt {
                        (true, 5u32, solid_thr)
                    } else if is_lowq && c0 <= lowq_err_cnt {
                        (true, 10u32, (med_cov.min(4096) / 2).max(solid_thr))
                    } else {
                        (false, 5u32, solid_thr)
                    };
                    if allow {
                        if let Some(nb) = try_fix_right(&mut cur, pos, c0, sthr, rmul, &c, &tbl, bl) {
                            cur[pos] = nb;
                            n_edits += 1;
                            pos += 1;
                            continue;
                        }
                    }
                    let mut q = ks + 1;
                    while q < m && cnts[q] < halo_scan_thr {
                        q += 1;
                    }
                    if q >= m {
                        break;
                    }
                    while q + 1 < m && cnts[q + 1] >= halo_scan_thr {
                        q += 1;
                    }
                    pos = q + ec_k;
                }

                // Walk LEFT from best_l - 1 down to 0
                if best_l > 0 && n_edits < MAX_EDITS {
                    let mut pos_i = best_l as isize - 1;
                    while pos_i >= 0 && n_edits < MAX_EDITS {
                        let p = pos_i as usize;
                        let c0 = kmer_cnt(&cur, p, &c, &tbl, bl);
                        if c0 >= halo_scan_thr {
                            pos_i -= 1;
                            continue;
                        }
                        let is_lowq = !!reads.has_qual() && reads.base_qual(r, p) <= 1;
                        let (allow, rmul, sthr) = if c0 <= max_err_cnt {
                            (true, 5u32, solid_thr)
                        } else if is_lowq && c0 <= lowq_err_cnt {
                            (true, 10u32, (med_cov.min(4096) / 2).max(solid_thr))
                        } else {
                            (false, 5u32, solid_thr)
                        };
                        if allow {
                            if let Some(nb) = try_fix_left(&mut cur, p, c0, sthr, rmul, &c, &tbl, bl) {
                                cur[p] = nb;
                                n_edits += 1;
                                pos_i -= 1;
                                continue;
                            }
                        }
                        let mut q = pos_i - 1;
                        while q >= 0 && cnts[q as usize] < halo_scan_thr {
                            q -= 1;
                        }
                        if q < 0 {
                            break;
                        }
                        while q > 0 && cnts[(q - 1) as usize] >= halo_scan_thr {
                            q -= 1;
                        }
                        pos_i = q - 1;
                    }
                }

                let base_off = reads.off[r];
                if n_edits > 0 {
                    let mut changed = 0usize;
                    for j in 0..l {
                        if cur[j] != rb[j] && rb[j] <= 3 && cur[j] <= 3 {
                            edits_out.push((base_off + j as u64, cur[j]));
                            changed += 1;
                        }
                    }
                    if changed > 0 {
                        *reads_fixed += 1;
                        *bases_fixed += changed;
                    }
                }

                // Final pass: mask uncorrectable 3'/5' error tails ONLY when med_cov >= 6 (preserves 3-5x genomes!)
                if do_tail_mask && med_cov >= 6 {
                    let (mut first_s, mut last_s, mut n_solid) = (usize::MAX, 0usize, 0usize);
                    if n_edits == 0 && halo_scan_thr == solid_thr {
                        // Reuse already-computed cnts[] -> ZERO extra hash table lookups!
                        for (p, &cv) in cnts.iter().enumerate() {
                            if cv >= solid_thr {
                                if first_s == usize::MAX {
                                    first_s = p;
                                }
                                last_s = p;
                                n_solid += 1;
                            }
                        }
                    } else if best_len >= 20 {
                        // Already guaranteed >= 20 solid k-mers: rolling scan from 5' and 3' ends inward!
                        n_solid = best_len;
                        {
                            let mut rx = Okm::<1>::new();
                            let mut rv = 0usize;
                            for idx in 0..l {
                                let bb = unsafe { *cur.get_unchecked(idx) };
                                if bb > 3 { rv = 0; continue; }
                                rx.push(bb, &c);
                                rv += 1;
                                if rv >= ec_k {
                                    let p = idx + 1 - ec_k;
                                    if lookup_cnt(&rx.canon().0, &tbl, bl) >= solid_thr {
                                        first_s = p;
                                        break;
                                    }
                                }
                            }
                        }
                        {
                            let mut rx = Okm::<1>::new();
                            let mut rv = 0usize;
                            let mut idx_i = l as isize - 1;
                            while idx_i >= 0 {
                                let bb = unsafe { *cur.get_unchecked(idx_i as usize) };
                                if bb > 3 { rv = 0; idx_i -= 1; continue; }
                                // Push in reverse: rx.f holds reverse of window, rx.r holds forward (after complement)
                                // Easier: maintain Okm via prev(bb) once seeded, or push_left!
                                rx = rx.prev(bb, &c);
                                rv += 1;
                                if rv >= ec_k {
                                    let p = idx_i as usize;
                                    if lookup_cnt(&rx.canon().0, &tbl, bl) >= solid_thr {
                                        last_s = p;
                                        break;
                                    }
                                }
                                idx_i -= 1;
                            }
                        }
                    } else {
                        for_kmers::<1, _>(&cur, &c, |p, x| {
                            let key = x.canon().0;
                            if lookup_cnt(&key, &tbl, bl) >= solid_thr {
                                if first_s == usize::MAX {
                                    first_s = p;
                                }
                                last_s = p;
                                n_solid += 1;
                            }
                        });
                    }
                    if n_solid >= 20 {
                        if first_s > 0 {
                            for j in 0..first_s {
                                if rb[j] <= 3 {
                                    masks_out.push(base_off + j as u64);
                                    *bases_masked += 1;
                                }
                            }
                        }
                        let right_start = last_s + ec_k;
                        if right_start < l {
                            for j in right_start..l {
                                if rb[j] <= 3 {
                                    masks_out.push(base_off + j as u64);
                                    *bases_masked += 1;
                                }
                            }
                        }
                    }
                }
            }
        },
    );

    drop(ec_bloom);
    drop(tbl);
    crate::mem::relief();

    let mut tot_reads = 0usize;
    let mut tot_bases = 0usize;
    let mut tot_masked = 0usize;
    for (edits, masks, rf, bf, bm) in parts {
        tot_reads += rf;
        tot_bases += bf;
        tot_masked += bm;
        for (gpos, nb) in edits {
            let w = (gpos >> 5) as usize;
            let sh = 2 * (gpos & 31);
            let old_b = ((reads.seq[w] >> sh) & 3) as u8;
            undo.edits.push((gpos, old_b));
            let mask = !(3u64 << sh);
            reads.seq[w] = (reads.seq[w] & mask) | ((nb as u64) << sh);
        }
        for gpos in masks {
            if !reads.is_n(gpos) {
                undo.masks.push(gpos);
            }
            reads.set_n(gpos);
        }
    }
    eprintln!(
        "[ec k={} p{}] corrected {} bases across {} / {} reads ({:.2}% reads, {:.3}% bases), tail-masked {} bases ({:.3}%) in {:.1}s",
        ec_k,
        pass_idx,
        tot_bases,
        tot_reads,
        nr,
        100.0 * tot_reads as f64 / nr.max(1) as f64,
        100.0 * tot_bases as f64 / reads.nbases.max(1) as f64,
        tot_masked,
        100.0 * tot_masked as f64 / reads.nbases.max(1) as f64,
        t0.elapsed().as_secs_f64()
    );
}

pub fn correct_reads(reads: &mut Reads, ec_k: usize, ec_passes: usize, ec_trim: bool, threads: usize, local_bin: bool, use_gpu: bool) -> EcUndoLog {
    correct_reads_ram(reads, ec_k, ec_passes, ec_trim, threads, local_bin, use_gpu, 0.0)
}

pub fn correct_reads_ram(reads: &mut Reads, ec_k: usize, ec_passes: usize, ec_trim: bool, threads: usize, local_bin: bool, use_gpu: bool, max_ram_gb: f64) -> EcUndoLog {
    assert!(ec_k <= 31 && ec_k % 2 == 1, "ec_k must be odd and <= 31");
    let mut undo = EcUndoLog { edits: Vec::new(), masks: Vec::new(), had_n: reads.has_n };
    for p in 1..=ec_passes {
        run_one_pass(reads, ec_k, threads, p, !local_bin && ec_trim && p == ec_passes, local_bin, use_gpu, max_ram_gb, &mut undo);
        crate::mem::relief();
    }
    undo
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pack_test_reads(seqs: &[&[u8]]) -> Reads {
        let mut seq = Vec::new();
        let mut off = Vec::new();
        let mut lens = Vec::new();
        let mut npos = Vec::new();
        let mut nb = 0usize;
        for &s in seqs {
            off.push(nb as u64);
            for &b in s {
                if nb & 31 == 0 { seq.push(0u64); }
                if b > 3 {
                    npos.push(nb as u64);
                } else {
                    *seq.last_mut().unwrap() |= (b as u64) << (2 * (nb & 31));
                }
                nb += 1;
            }
            lens.push(s.len() as u16);
        }
        let mut nmask = vec![0u64; (nb + 63) / 64 + 1];
        for &p in &npos {
            nmask[(p >> 6) as usize] |= 1u64 << (p & 63);
        }
        let np = seqs.len() / 2;
        Reads {
            seq,
            q2: Vec::new(),
            off,
            lens,
            nmask,
            has_n: !npos.is_empty(),
            pair_sample: vec![0u16; np],
            nsamples: 1,
            read_len: seqs[0].len(),
            nbases: nb,
            active_pair: Vec::new(), retired_read: Vec::new(), q2_file: None, q2_words: 0,
        }
    }

    #[test]
    fn test_ec_undo_log_bit_exact() {
        let mut genome = vec![0u8; 200];
        let mut st: u64 = 0x1234_5678_9abc_def1;
        for b in genome.iter_mut() {
            st = st.wrapping_mul(6364136223846793005).wrapping_add(1);
            *b = ((st >> 60) & 3) as u8;
        }
        let mut seqs: Vec<Vec<u8>> = Vec::new();
        for _ in 0..16 {
            seqs.push(genome[0..120].to_vec());
            seqs.push(genome[40..160].to_vec());
        }
        let mut err_r = genome[0..120].to_vec();
        err_r[50] = (err_r[50] + 1) & 3;
        for j in 105..120 { err_r[j] = (err_r[j] + 2) & 3; }
        let mut n_r = genome[40..160].to_vec();
        n_r[10] = 4;
        seqs.push(err_r);
        seqs.push(n_r);

        let refs: Vec<&[u8]> = seqs.iter().map(|v| v.as_slice()).collect();
        let mut reads = pack_test_reads(&refs);
        let orig_seq = reads.seq.clone();
        let orig_nmask = reads.nmask.clone();
        let orig_has_n = reads.has_n;

        let undo = correct_reads(&mut reads, 19, 2, true, 2, false, false);
        assert!(reads.seq != orig_seq || reads.nmask != orig_nmask, "EC should modify erroneous read");

        reads.apply_undo(&undo);
        assert_eq!(reads.seq, orig_seq, "EcUndoLog must restore bit-exact 2-bit seq");
        assert_eq!(reads.nmask, orig_nmask, "EcUndoLog must restore bit-exact nmask");
        assert_eq!(reads.has_n, orig_has_n, "EcUndoLog must restore has_n");
    }
}

#[cfg(test)]
mod compact_ec32_tests {
    use super::*;

    #[test]
    fn test_biject38_and_quant6() {
        for x in [0u64, 1, 42, 0x1234_5678, (1u64 << 38) - 1, 0x2aaa_aaaa_aa] {
            let y = biject38(x);
            assert!(y <= MASK38);
            assert_eq!(inv_biject38(y), x);
        }
        for c in 0u16..32 {
            assert_eq!(quant6_decode(quant6_encode(c)), c as u32);
        }
        for c in 32u16..=16128 {
            let q = quant6_encode(c);
            assert!(q >= 32 && q <= 63, "c={} q={}", c, q);
            let d = quant6_decode(q);
            assert!(d <= c as u32 && (c >= 8192 || (c as u32) < d * 2), "c={} q={} d={}", c, q, d);
        }
    }
}
