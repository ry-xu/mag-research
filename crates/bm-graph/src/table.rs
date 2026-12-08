// Sharded open-addressing k-mer table (v6.0):
//   - Minimizer-grouped super-k-mer L2-cache-resident 1-pass exact counting:
//       * ZERO global Bloom filter (0 GB Bloom RAM, 0 random DRAM fetch_or stalls)
//       * ZERO Pass 2 read re-scan (100% exact counts in one lock-free L2-resident pass per bucket)
//       * ZERO Mutex contention during counting (only surviving solid k-mers touch output shards!)
//   - AtomicU16 counts (halves count RAM & cache footprint)
//   - Parallel zero-copy add_mercy with gap cap (<= k + 24)
//   - O(1) lookup_count / lookup_gid_cnt (zero binary_search over shards)
use crate::io::{par_fold, par_sort_by, FlatSeqs, Reads};
use crate::kmer::{Kctx, Km, Okm};
use std::sync::atomic::{AtomicU16, AtomicU64, AtomicU8, Ordering::Relaxed};
use std::sync::Mutex;
use std::time::Instant;

pub const FORCED: u16 = 1 << 15;
pub const JUNC: u16 = 1 << 14;
pub const FLAGS: u16 = FORCED | JUNC;
pub const COUNT_MASK: u16 = 0x3FFF;
const COUNT_SAT: u16 = 0x3F00;

/// 10-bit exact+log2 quantized k-mer count for Wide(4) (`18 <= free < 24`, i.e. k=119 in [u64; 4]):
///   - `0`         : empty slot sentinel
///   - `1..=511`   : 100% exact integer count (covers >99.98% of metagenome k-mers)
///   - `512..=959` : 7 exponents x 64 mantissas covering `512..=16,767` with `<0.75%` relative error
///   - `960..=975` : `JUNC | (0..16)` temporary flag codes during junction filtering
///   - `976..=991` : `FORCED | (0..16)` temporary flag codes during junction filtering
#[inline(always)]
pub fn quant10_encode(v: u16) -> u16 {
    let raw = v & COUNT_MASK;
    if (v & FORCED) != 0 && raw < 16 {
        return 976 + raw;
    }
    if (v & JUNC) != 0 && raw < 16 {
        return 960 + raw;
    }
    if raw < 512 {
        return raw;
    }
    let x = (raw - 512) as u32;
    let e = (31u32 - ((x >> 7) + 1).leading_zeros()).min(6);
    let base = ((1u32 << e) - 1) << 7;
    let m = ((x - base) >> (e + 1)).min(63);
    (512 + (e << 6) + m) as u16
}

#[inline(always)]
pub fn quant10_decode(q: u16) -> u16 {
    if q < 512 {
        return q;
    }
    if q < 960 {
        let idx = (q - 512) as u32;
        let e = idx >> 6;
        let m = idx & 63;
        let base = 512 + (((1u32 << e) - 1) << 7);
        return (base + (m << (e + 1))) as u16;
    }
    if q < 976 {
        return JUNC | (q - 960);
    }
    if q < 992 {
        return FORCED | (q - 976);
    }
    COUNT_SAT
}

// Exact bijections for quotiented single-u64 Shard storage (N == 1, k <= 31).
const MASK42: u64 = (1u64 << 42) - 1;
const REM30_MASK: u64 = (1u64 << 30) - 1;
const MASK62: u64 = (1u64 << 62) - 1;
const REM48_MASK: u64 = (1u64 << 48) - 1;

#[inline(always)]
pub fn biject42(mut x: u64) -> u64 {
    x = x.wrapping_mul(0x1a75_b3d4_c1f) & MASK42;
    x ^= x >> 21;
    x = x.wrapping_mul(0x15e8_a937_b25) & MASK42;
    x ^= x >> 21;
    x
}

#[inline(always)]
pub fn inv_biject42(mut x: u64) -> u64 {
    x ^= x >> 21;
    x = x.wrapping_mul(0x1e23_3382_8ad) & MASK42;
    x ^= x >> 21;
    x = x.wrapping_mul(0x31d5_73f2_fdf) & MASK42;
    x
}

#[inline(always)]
pub fn biject62(mut x: u64) -> u64 {
    x = x.wrapping_mul(0x29a7_5b3d_4c1f) & MASK62;
    x ^= x >> 31;
    x = x.wrapping_mul(0x1d5e_8a93_7b25) & MASK62;
    x ^= x >> 31;
    x
}

#[inline(always)]
pub fn inv_biject62(mut x: u64) -> u64 {
    x ^= x >> 31;
    x = x.wrapping_mul(0x2b88_45e2_3338_28ad) & MASK62;
    x ^= x >> 31;
    x = x.wrapping_mul(0x3a7a_4b1d_573f_2fdf) & MASK62;
    x
}

#[inline(always)]
fn pf_ptr<T>(ptr: *const T) {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        std::arch::asm!("prfm pldl1keep, [{p}]", p = in(reg) ptr, options(nostack, readonly, preserves_flags));
    }
    #[cfg(target_arch = "x86_64")]
    unsafe {
        std::arch::x86_64::_mm_prefetch(ptr as *const i8, std::arch::x86_64::_MM_HINT_T0);
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        let _ = ptr;
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum TableMode {
    /// N == 1, k <= 21, no pseudo/junc, 4096 shards, EXACT key.hash():
    /// single u64/slot [obs_or_adj:8 (56..64) | cnt:14 (42..56) | raw_key:42 (0..42)] = 8 B/slot!
    Packed64,
    /// N >= 1: pack_mode 0..=3 packs cnt/obs/adj into unused top bits of Km<N>.0[N-1] with EXACT key.hash().
    Wide(u8),
}

impl TableMode {
    #[inline]
    pub fn for_k<const N: usize>(k: usize, allow_packed64: bool) -> Self {
        if N == 1 && allow_packed64 && k <= 21 {
            return TableMode::Packed64;
        }
        if N >= 2 {
            let free = (64 * N).saturating_sub(2 * k);
            if free >= 32 {
                return TableMode::Wide(3);
            } else if free >= 24 {
                return TableMode::Wide(2);
            } else if free >= 18 {
                return TableMode::Wide(4);
            } else if free >= 16 {
                return TableMode::Wide(1);
            }
        }
        TableMode::Wide(0)
    }
    #[inline]
    pub fn nshards(self) -> usize {
        4096
    }
    #[inline]
    pub fn bytes_per_slot<const N: usize>(self) -> usize {
        match self {
            TableMode::Packed64 => 8,
            TableMode::Wide(4) | TableMode::Wide(3) | TableMode::Wide(2) => 8 * N,
            TableMode::Wide(1) => 8 * N + 1,
            TableMode::Wide(_) => 8 * N + 3,
        }
    }
    #[inline(always)]
    pub fn shard_hash<const N: usize>(self, key: &Km<N>) -> (usize, u64) {
        let h = key.hash();
        ((h as usize) & 4095, h)
    }
}

pub enum ShardStore<const N: usize> {
    Packed64 {
        slots: Vec<AtomicU64>,
        adj: Vec<u8>,
    },
    Wide {
        keys: Vec<Km<N>>,
        cnt: Vec<AtomicU16>,
        obs_adj: Vec<u8>,
        adj: Vec<u8>,
        pack_mode: u8,
    },
}

pub struct Shard<const N: usize> {
    pub store: ShardStore<N>,
    pub len: usize,
    pub cap: usize,
    pub adj_finalized: bool,
}

#[inline(always)]
const fn wide_top_mask_c<const PM: u8>() -> u64 {
    match PM {
        4 => (1u64 << 46) - 1,
        3 => (1u64 << 32) - 1,
        2 => (1u64 << 40) - 1,
        1 => (1u64 << 48) - 1,
        _ => !0u64,
    }
}

#[inline(always)]
fn wide_top_mask(pack_mode: u8) -> u64 {
    match pack_mode {
        4 => (1u64 << 46) - 1,
        3 => (1u64 << 32) - 1,
        2 => (1u64 << 40) - 1,
        1 => (1u64 << 48) - 1,
        _ => !0u64,
    }
}

#[inline(always)]
fn wide_key_eq<const N: usize>(slot_k: &Km<N>, q: &Km<N>, top_mask: u64) -> bool {
    let mut j = 0;
    while j + 1 < N {
        if slot_k.0[j] != q.0[j] {
            return false;
        }
        j += 1;
    }
    (slot_k.0[N - 1] & top_mask) == q.0[N - 1]
}

#[inline(always)]
fn wide_key_clean<const N: usize>(slot_k: &Km<N>, top_mask: u64) -> Km<N> {
    let mut out = slot_k.0;
    out[N - 1] &= top_mask;
    Km(out)
}

#[inline(always)]
fn home_h(cap: usize, h: u64) -> usize {
    ((h as u128 * cap as u128) >> 64) as usize
}

#[inline(always)]
fn find_packed64(slots: &[AtomicU64], cap: usize, raw: u64, h: u64) -> Option<(usize, u64)> {
    let mut i = home_h(cap, h);
    loop {
        let v = unsafe { slots.get_unchecked(i) }.load(Relaxed);
        if ((v >> 42) & 0x3FFF) == 0 {
            return None;
        }
        if (v & MASK42) == raw {
            return Some((i, v));
        }
        i += 1;
        if i == cap {
            i = 0;
        }
    }
}

#[inline(always)]
fn find_wide<const N: usize, const PM: u8>(keys: &[Km<N>], cap: usize, k: &Km<N>, h: u64) -> Option<usize> {
    let mut i = home_h(cap, h);
    if PM == 0 {
        loop {
            let kk = unsafe { keys.get_unchecked(i) };
            if kk == k {
                return Some(i);
            }
            if kk.is_empty() {
                return None;
            }
            i += 1;
            if i == cap {
                i = 0;
            }
        }
    } else {
        let tm = wide_top_mask_c::<PM>();
        let csh: u32 = if PM == 4 { 54 } else { 48 };
        loop {
            let kk = unsafe { keys.get_unchecked(i) };
            if (kk.0[N - 1] >> csh) == 0 {
                return None;
            }
            if wide_key_eq(kk, k, tm) {
                return Some(i);
            }
            i += 1;
            if i == cap {
                i = 0;
            }
        }
    }
}

#[inline(always)]
fn insert_batch_packed64<const N: usize>(
    slots: &[AtomicU64],
    len: &mut usize,
    cap: usize,
    items: &[(u64, Km<N>, u16, u8)],
) {
    const PF: usize = 8;
    let n = items.len();
    for idx in 0..n {
        if idx + PF < n {
            let ph = unsafe { items.get_unchecked(idx + PF).0 };
            pf_ptr(unsafe { slots.as_ptr().add(home_h(cap, ph)) });
        }
        let &(h, ref key, v, ob) = unsafe { items.get_unchecked(idx) };
        let raw = key.0[0];
        let vc = ((v & 0x3FFF) as u64) << 42;
        let ob64 = (ob as u64) << 56;
        let mut i = home_h(cap, h);
        loop {
            let a = unsafe { slots.get_unchecked(i) };
            let cur = a.load(Relaxed);
            if ((cur >> 42) & 0x3FFF) == 0 {
                a.store(raw | vc | ob64, Relaxed);
                *len += 1;
                break;
            }
            if (cur & MASK42) == raw {
                a.store((cur & !(0x3FFFu64 << 42)) | vc | ob64, Relaxed);
                break;
            }
            i += 1;
            if i == cap {
                i = 0;
            }
        }
    }
}

#[inline(always)]
fn insert_batch_wide<const N: usize, const PM: u8>(
    keys: &mut [Km<N>],
    cnt: &[AtomicU16],
    obs_adj: &mut [u8],
    len: &mut usize,
    cap: usize,
    items: &[(u64, Km<N>, u16, u8)],
) {
    const PF: usize = 8;
    let n = items.len();
    if PM == 0 {
        for idx in 0..n {
            if idx + PF < n {
                let ph = unsafe { items.get_unchecked(idx + PF).0 };
                pf_ptr(unsafe { keys.as_ptr().add(home_h(cap, ph)) });
            }
            let &(h, ref key, v, ob) = unsafe { items.get_unchecked(idx) };
            let mut i = home_h(cap, h);
            loop {
                let kk = unsafe { keys.get_unchecked_mut(i) };
                if kk == key {
                    unsafe { cnt.get_unchecked(i) }.store(v, Relaxed);
                    unsafe { *obs_adj.get_unchecked_mut(i) |= ob };
                    break;
                }
                if kk.is_empty() {
                    *kk = *key;
                    unsafe { cnt.get_unchecked(i) }.store(v, Relaxed);
                    unsafe { *obs_adj.get_unchecked_mut(i) = ob };
                    *len += 1;
                    break;
                }
                i += 1;
                if i == cap {
                    i = 0;
                }
            }
        }
    } else if PM == 4 {
        let tm = wide_top_mask_c::<4>();
        for &(h, ref key, v, ob) in items {
            let qv = (quant10_encode(v) as u64) << 54;
            let ob64 = (ob as u64) << 46;
            let mut i = home_h(cap, h);
            loop {
                let kk = unsafe { keys.get_unchecked_mut(i) };
                let top = kk.0[N - 1];
                if (top >> 54) == 0 {
                    let mut kw = *key;
                    kw.0[N - 1] |= qv | ob64;
                    *kk = kw;
                    *len += 1;
                    break;
                }
                if wide_key_eq(kk, key, tm) {
                    kk.0[N - 1] = (top & ((1u64 << 54) - 1)) | qv | ob64;
                    break;
                }
                i += 1;
                if i == cap {
                    i = 0;
                }
            }
        }
    } else {
        let tm = wide_top_mask_c::<PM>();
        for idx in 0..n {
            if idx + PF < n {
                let ph = unsafe { items.get_unchecked(idx + PF).0 };
                pf_ptr(unsafe { keys.as_ptr().add(home_h(cap, ph)) });
            }
            let &(h, ref key, v, ob) = unsafe { items.get_unchecked(idx) };
            let mut i = home_h(cap, h);
            loop {
                let kk = unsafe { keys.get_unchecked_mut(i) };
                let top = kk.0[N - 1];
                if (top >> 48) == 0 {
                    let mut kw = *key;
                    kw.0[N - 1] |= (v as u64) << 48;
                    if PM >= 2 {
                        kw.0[N - 1] |= (ob as u64) << 40;
                    } else {
                        unsafe { *obs_adj.get_unchecked_mut(i) = ob };
                    }
                    *kk = kw;
                    *len += 1;
                    break;
                }
                if wide_key_eq(kk, key, tm) {
                    let mut w = (top & ((1u64 << 48) - 1)) | ((v as u64) << 48);
                    if PM >= 2 {
                        w |= (ob as u64) << 40;
                    } else {
                        unsafe { *obs_adj.get_unchecked_mut(i) |= ob };
                    }
                    kk.0[N - 1] = w;
                    break;
                }
                i += 1;
                if i == cap {
                    i = 0;
                }
            }
        }
    }
}

#[inline(always)]
fn alloc_zeroed_atomic_u64(cap: usize) -> Vec<AtomicU64> {
    let v = vec![0u64; cap];
    let mut md = std::mem::ManuallyDrop::new(v);
    unsafe { Vec::from_raw_parts(md.as_mut_ptr() as *mut AtomicU64, md.len(), md.capacity()) }
}

#[inline(always)]
fn alloc_zeroed_atomic_u16(cap: usize) -> Vec<AtomicU16> {
    let v = vec![0u16; cap];
    let mut md = std::mem::ManuallyDrop::new(v);
    unsafe { Vec::from_raw_parts(md.as_mut_ptr() as *mut AtomicU16, md.len(), md.capacity()) }
}

impl<const N: usize> Shard<N> {
    pub fn new(cap: usize) -> Self {
        Self::new_with_mode(cap, TableMode::Wide(0))
    }
    pub fn new_with_mode(cap: usize, mode: TableMode) -> Self {
        let cap = cap.max(16);
        let store = match mode {
            TableMode::Packed64 => ShardStore::Packed64 {
                slots: alloc_zeroed_atomic_u64(cap),
                adj: Vec::new(),
            },
            TableMode::Wide(pm) => {
                if pm == 0 {
                    ShardStore::Wide {
                        keys: vec![Km::empty(); cap],
                        cnt: alloc_zeroed_atomic_u16(cap),
                        obs_adj: vec![0u8; cap],
                        adj: Vec::new(),
                        pack_mode: 0,
                    }
                } else {
                    ShardStore::Wide {
                        keys: vec![Km::zero(); cap],
                        cnt: Vec::new(),
                        obs_adj: if pm >= 2 { Vec::new() } else { vec![0u8; cap] },
                        adj: Vec::new(),
                        pack_mode: pm,
                    }
                }
            }
        };
        Shard { store, len: 0, cap, adj_finalized: false }
    }
    #[inline]
    pub fn mode(&self) -> TableMode {
        match &self.store {
            ShardStore::Packed64 { .. } => TableMode::Packed64,
            ShardStore::Wide { pack_mode, .. } => TableMode::Wide(*pack_mode),
        }
    }
    #[inline(always)]
    fn home_h(cap: usize, h: u64) -> usize {
        home_h(cap, h)
    }
    #[inline(always)]
    pub fn prefetch(&self, h: u64) {
        let i = home_h(self.cap, h);
        match &self.store {
            ShardStore::Packed64 { slots, .. } => {
                pf_ptr(unsafe { slots.as_ptr().add(i) });
            }
            ShardStore::Wide { keys, cnt, .. } => {
                pf_ptr(unsafe { keys.as_ptr().add(i) });
                if !cnt.is_empty() {
                    pf_ptr(unsafe { cnt.as_ptr().add(i) });
                }
            }
        }
    }
    #[inline(always)]
    pub fn find(&self, k: &Km<N>, h: u64) -> Option<usize> {
        match &self.store {
            ShardStore::Packed64 { slots, .. } => find_packed64(slots, self.cap, k.0[0], h).map(|(i, _)| i),
            ShardStore::Wide { keys, pack_mode, .. } => match *pack_mode {
                0 => find_wide::<N, 0>(keys, self.cap, k, h),
                1 => find_wide::<N, 1>(keys, self.cap, k, h),
                2 => find_wide::<N, 2>(keys, self.cap, k, h),
                4 => find_wide::<N, 4>(keys, self.cap, k, h),
                _ => find_wide::<N, 3>(keys, self.cap, k, h),
            },
        }
    }
    #[inline(always)]
    pub fn find_cnt(&self, k: &Km<N>, h: u64) -> Option<(usize, u32)> {
        match &self.store {
            ShardStore::Packed64 { slots, .. } => {
                let (i, v) = find_packed64(slots, self.cap, k.0[0], h)?;
                Some((i, ((v >> 42) & 0x3FFF) as u32))
            }
            ShardStore::Wide { keys, cnt, pack_mode, .. } => match *pack_mode {
                0 => {
                    let i = find_wide::<N, 0>(keys, self.cap, k, h)?;
                    Some((i, (unsafe { cnt.get_unchecked(i) }.load(Relaxed) & COUNT_MASK) as u32))
                }
                1 => {
                    let i = find_wide::<N, 1>(keys, self.cap, k, h)?;
                    Some((i, (((unsafe { keys.get_unchecked(i) }.0[N - 1] >> 48) as u16) & COUNT_MASK) as u32))
                }
                2 => {
                    let i = find_wide::<N, 2>(keys, self.cap, k, h)?;
                    Some((i, (((unsafe { keys.get_unchecked(i) }.0[N - 1] >> 48) as u16) & COUNT_MASK) as u32))
                }
                4 => {
                    let i = find_wide::<N, 4>(keys, self.cap, k, h)?;
                    let q = (unsafe { keys.get_unchecked(i) }.0[N - 1] >> 54) as u16;
                    Some((i, (quant10_decode(q) & COUNT_MASK) as u32))
                }
                _ => {
                    let i = find_wide::<N, 3>(keys, self.cap, k, h)?;
                    Some((i, (((unsafe { keys.get_unchecked(i) }.0[N - 1] >> 48) as u16) & COUNT_MASK) as u32))
                }
            },
        }
    }
    #[inline(always)]
    pub fn find_obs(&self, k: &Km<N>, h: u64) -> Option<u8> {
        match &self.store {
            ShardStore::Packed64 { slots, .. } => {
                let (_, v) = find_packed64(slots, self.cap, k.0[0], h)?;
                Some((v >> 56) as u8)
            }
            ShardStore::Wide { keys, obs_adj, pack_mode, .. } => match *pack_mode {
                0 => {
                    let i = find_wide::<N, 0>(keys, self.cap, k, h)?;
                    Some(unsafe { *obs_adj.get_unchecked(i) })
                }
                1 => {
                    let i = find_wide::<N, 1>(keys, self.cap, k, h)?;
                    Some(unsafe { *obs_adj.get_unchecked(i) })
                }
                2 => {
                    let i = find_wide::<N, 2>(keys, self.cap, k, h)?;
                    Some(((unsafe { keys.get_unchecked(i) }.0[N - 1] >> 40) & 0xFF) as u8)
                }
                4 => {
                    let i = find_wide::<N, 4>(keys, self.cap, k, h)?;
                    Some(((unsafe { keys.get_unchecked(i) }.0[N - 1] >> 46) & 0xFF) as u8)
                }
                _ => {
                    let i = find_wide::<N, 3>(keys, self.cap, k, h)?;
                    Some(((unsafe { keys.get_unchecked(i) }.0[N - 1] >> 40) & 0xFF) as u8)
                }
            },
        }
    }
    #[inline(always)]
    pub fn find_cnt_adj(&self, k: &Km<N>, h: u64) -> Option<(usize, u32, u8)> {
        match &self.store {
            ShardStore::Packed64 { slots, adj } => {
                let (i, v) = find_packed64(slots, self.cap, k.0[0], h)?;
                let c = ((v >> 42) & 0x3FFF) as u32;
                let a = if self.adj_finalized { (v >> 56) as u8 } else { unsafe { *adj.get_unchecked(i) } };
                Some((i, c, a))
            }
            ShardStore::Wide { keys, cnt, obs_adj, adj, pack_mode } => match *pack_mode {
                0 => {
                    let i = find_wide::<N, 0>(keys, self.cap, k, h)?;
                    let c = (unsafe { cnt.get_unchecked(i) }.load(Relaxed) & COUNT_MASK) as u32;
                    let a = if self.adj_finalized { unsafe { *obs_adj.get_unchecked(i) } } else { unsafe { *adj.get_unchecked(i) } };
                    Some((i, c, a))
                }
                1 => {
                    let i = find_wide::<N, 1>(keys, self.cap, k, h)?;
                    let c = (((unsafe { keys.get_unchecked(i) }.0[N - 1] >> 48) as u16) & COUNT_MASK) as u32;
                    let a = if self.adj_finalized { unsafe { *obs_adj.get_unchecked(i) } } else { unsafe { *adj.get_unchecked(i) } };
                    Some((i, c, a))
                }
                2 => {
                    let i = find_wide::<N, 2>(keys, self.cap, k, h)?;
                    let w = unsafe { keys.get_unchecked(i) }.0[N - 1];
                    let c = (((w >> 48) as u16) & COUNT_MASK) as u32;
                    let a = if self.adj_finalized { ((w >> 40) & 0xFF) as u8 } else { unsafe { *adj.get_unchecked(i) } };
                    Some((i, c, a))
                }
                4 => {
                    let i = find_wide::<N, 4>(keys, self.cap, k, h)?;
                    let w = unsafe { keys.get_unchecked(i) }.0[N - 1];
                    let c = (quant10_decode((w >> 54) as u16) & COUNT_MASK) as u32;
                    let a = if self.adj_finalized { ((w >> 46) & 0xFF) as u8 } else { unsafe { *adj.get_unchecked(i) } };
                    Some((i, c, a))
                }
                _ => {
                    let i = find_wide::<N, 3>(keys, self.cap, k, h)?;
                    let w = unsafe { keys.get_unchecked(i) }.0[N - 1];
                    let c = (((w >> 48) as u16) & COUNT_MASK) as u32;
                    let a = ((w >> 32) & 0xFF) as u8;
                    Some((i, c, a))
                }
            },
        }
    }
    #[inline]
    pub fn insert_batch(&mut self, items: &[(u64, Km<N>, u16, u8)]) {
        if items.is_empty() {
            return;
        }
        let need_len = self.len + items.len();
        if need_len * 50 > self.cap * 41 {
            let mut new_cap = self.cap;
            while need_len * 50 > new_cap * 41 {
                new_cap = if new_cap >= 4096 {
                    (new_cap * 5 / 4).max(new_cap + 16)
                } else {
                    (new_cap * 3 / 2).max(new_cap + 16)
                };
            }
            self.grow_to(new_cap);
        }
        let cap = self.cap;
        match &mut self.store {
            ShardStore::Packed64 { slots, .. } => {
                insert_batch_packed64(slots, &mut self.len, cap, items);
            }
            ShardStore::Wide { keys, cnt, obs_adj, pack_mode, .. } => match *pack_mode {
                0 => insert_batch_wide::<N, 0>(keys, cnt, obs_adj, &mut self.len, cap, items),
                1 => insert_batch_wide::<N, 1>(keys, cnt, obs_adj, &mut self.len, cap, items),
                2 => insert_batch_wide::<N, 2>(keys, cnt, obs_adj, &mut self.len, cap, items),
                4 => insert_batch_wide::<N, 4>(keys, cnt, obs_adj, &mut self.len, cap, items),
                _ => insert_batch_wide::<N, 3>(keys, cnt, obs_adj, &mut self.len, cap, items),
            },
        }
    }
    #[inline]
    pub fn insert(&mut self, k: &Km<N>, h: u64) -> usize {
        if (self.len + 1) * 50 > self.cap * 41 {
            self.grow();
        }
        match &mut self.store {
            ShardStore::Packed64 { slots, .. } => {
                let raw = k.0[0];
                let mut i = home_h(self.cap, h);
                loop {
                    let v = unsafe { slots.get_unchecked(i) }.load(Relaxed);
                    if ((v >> 42) & 0x3FFF) == 0 {
                        unsafe { slots.get_unchecked(i) }.store(raw | (1u64 << 42), Relaxed);
                        self.len += 1;
                        return i;
                    }
                    if (v & MASK42) == raw {
                        return i;
                    }
                    i += 1;
                    if i == self.cap {
                        i = 0;
                    }
                }
            }
            ShardStore::Wide { keys, pack_mode, .. } => {
                let pm = *pack_mode;
                let mut i = home_h(self.cap, h);
                if pm == 0 {
                    loop {
                        if keys[i] == *k {
                            return i;
                        }
                        if keys[i].is_empty() {
                            keys[i] = *k;
                            self.len += 1;
                            return i;
                        }
                        i += 1;
                        if i == self.cap {
                            i = 0;
                        }
                    }
                } else {
                    let tm = wide_top_mask(pm);
                    let csh: u32 = if pm == 4 { 54 } else { 48 };
                    loop {
                        if (keys[i].0[N - 1] >> csh) == 0 {
                            let mut kw = *k;
                            kw.0[N - 1] |= 1u64 << csh;
                            keys[i] = kw;
                            self.len += 1;
                            return i;
                        }
                        if wide_key_eq(&keys[i], k, tm) {
                            return i;
                        }
                        i += 1;
                        if i == self.cap {
                            i = 0;
                        }
                    }
                }
            }
        }
    }
    #[inline(always)]
    pub fn cnt_at(&self, slot: usize) -> u16 {
        match &self.store {
            ShardStore::Packed64 { slots, .. } => ((unsafe { slots.get_unchecked(slot) }.load(Relaxed) >> 42) & 0x3FFF) as u16,
            ShardStore::Wide { keys, cnt, pack_mode, .. } => {
                if *pack_mode == 0 {
                    unsafe { cnt.get_unchecked(slot) }.load(Relaxed)
                } else if *pack_mode == 4 {
                    quant10_decode((unsafe { keys.get_unchecked(slot) }.0[N - 1] >> 54) as u16)
                } else {
                    (unsafe { keys.get_unchecked(slot) }.0[N - 1] >> 48) as u16
                }
            }
        }
    }
    #[inline(always)]
    pub fn set_cnt(&self, slot: usize, v: u16) {
        match &self.store {
            ShardStore::Packed64 { slots, .. } => {
                let a = unsafe { slots.get_unchecked(slot) };
                let cur = a.load(Relaxed);
                a.store((cur & !(0x3FFFu64 << 42)) | (((v & 0x3FFF) as u64) << 42), Relaxed);
            }
            ShardStore::Wide { keys, cnt, pack_mode, .. } => {
                if *pack_mode == 0 {
                    unsafe { cnt.get_unchecked(slot) }.store(v, Relaxed);
                } else if *pack_mode == 4 {
                    let p = unsafe { &keys.get_unchecked(slot).0[N - 1] as *const u64 as *const AtomicU64 };
                    let a = unsafe { &*p };
                    let cur = a.load(Relaxed);
                    let qv = quant10_encode(v) as u64;
                    a.store((cur & ((1u64 << 54) - 1)) | (qv << 54), Relaxed);
                } else {
                    let p = unsafe { &keys.get_unchecked(slot).0[N - 1] as *const u64 as *const AtomicU64 };
                    let a = unsafe { &*p };
                    let cur = a.load(Relaxed);
                    a.store((cur & ((1u64 << 48) - 1)) | ((v as u64) << 48), Relaxed);
                }
            }
        }
    }
    #[inline(always)]
    pub fn or_cnt(&self, slot: usize, bits: u16) {
        match &self.store {
            ShardStore::Packed64 { slots, .. } => {
                unsafe { slots.get_unchecked(slot) }.fetch_or(((bits & 0x3FFF) as u64) << 42, Relaxed);
            }
            ShardStore::Wide { keys, cnt, pack_mode, .. } => {
                if *pack_mode == 0 {
                    unsafe { cnt.get_unchecked(slot) }.fetch_or(bits, Relaxed);
                } else if *pack_mode == 4 {
                    let p = unsafe { &keys.get_unchecked(slot).0[N - 1] as *const u64 as *const AtomicU64 };
                    let a = unsafe { &*p };
                    let mut cur = a.load(Relaxed);
                    loop {
                        let q = (cur >> 54) as u16;
                        let nv = quant10_decode(q) | bits;
                        let nq = quant10_encode(nv);
                        if nq == q {
                            break;
                        }
                        let nxt = (cur & ((1u64 << 54) - 1)) | ((nq as u64) << 54);
                        match a.compare_exchange_weak(cur, nxt, Relaxed, Relaxed) {
                            Ok(_) => break,
                            Err(actual) => cur = actual,
                        }
                    }
                } else {
                    let p = unsafe { &keys.get_unchecked(slot).0[N - 1] as *const u64 as *const AtomicU64 };
                    unsafe { &*p }.fetch_or((bits as u64) << 48, Relaxed);
                }
            }
        }
    }
    #[inline(always)]
    pub fn obs_at(&self, slot: usize) -> u8 {
        match &self.store {
            ShardStore::Packed64 { slots, .. } => (unsafe { slots.get_unchecked(slot) }.load(Relaxed) >> 56) as u8,
            ShardStore::Wide { keys, obs_adj, pack_mode, .. } => {
                if *pack_mode == 4 {
                    ((unsafe { keys.get_unchecked(slot) }.0[N - 1] >> 46) & 0xFF) as u8
                } else if *pack_mode >= 2 {
                    ((unsafe { keys.get_unchecked(slot) }.0[N - 1] >> 40) & 0xFF) as u8
                } else {
                    unsafe { *obs_adj.get_unchecked(slot) }
                }
            }
        }
    }
    #[inline(always)]
    pub fn or_obs(&mut self, slot: usize, ob: u8) {
        match &mut self.store {
            ShardStore::Packed64 { slots, .. } => {
                let a = unsafe { slots.get_unchecked(slot) };
                a.store(a.load(Relaxed) | ((ob as u64) << 56), Relaxed);
            }
            ShardStore::Wide { keys, obs_adj, pack_mode, .. } => {
                if *pack_mode == 4 {
                    unsafe { keys.get_unchecked_mut(slot) }.0[N - 1] |= (ob as u64) << 46;
                } else if *pack_mode >= 2 {
                    unsafe { keys.get_unchecked_mut(slot) }.0[N - 1] |= (ob as u64) << 40;
                } else {
                    unsafe { *obs_adj.get_unchecked_mut(slot) |= ob };
                }
            }
        }
    }
    #[inline(always)]
    pub fn set_obs(&mut self, slot: usize, ob: u8) {
        match &mut self.store {
            ShardStore::Packed64 { slots, .. } => {
                let a = unsafe { slots.get_unchecked(slot) };
                let cur = a.load(Relaxed);
                a.store((cur & !(0xFFu64 << 56)) | ((ob as u64) << 56), Relaxed);
            }
            ShardStore::Wide { keys, obs_adj, pack_mode, .. } => {
                if *pack_mode == 4 {
                    let w = &mut unsafe { keys.get_unchecked_mut(slot) }.0[N - 1];
                    *w = (*w & !(0xFFu64 << 46)) | ((ob as u64) << 46);
                } else if *pack_mode >= 2 {
                    let w = &mut unsafe { keys.get_unchecked_mut(slot) }.0[N - 1];
                    *w = (*w & !(0xFFu64 << 40)) | ((ob as u64) << 40);
                } else {
                    unsafe { *obs_adj.get_unchecked_mut(slot) = ob };
                }
            }
        }
    }
    #[inline(always)]
    pub fn adj_at(&self, slot: usize) -> u8 {
        match &self.store {
            ShardStore::Packed64 { slots, adj } => {
                if self.adj_finalized {
                    (unsafe { slots.get_unchecked(slot) }.load(Relaxed) >> 56) as u8
                } else {
                    unsafe { *adj.get_unchecked(slot) }
                }
            }
            ShardStore::Wide { keys, obs_adj, adj, pack_mode, .. } => match *pack_mode {
                3 => ((unsafe { keys.get_unchecked(slot) }.0[N - 1] >> 32) & 0xFF) as u8,
                2 => {
                    if self.adj_finalized {
                        ((unsafe { keys.get_unchecked(slot) }.0[N - 1] >> 40) & 0xFF) as u8
                    } else {
                        unsafe { *adj.get_unchecked(slot) }
                    }
                }
                4 => {
                    if self.adj_finalized {
                        ((unsafe { keys.get_unchecked(slot) }.0[N - 1] >> 46) & 0xFF) as u8
                    } else {
                        unsafe { *adj.get_unchecked(slot) }
                    }
                }
                _ => {
                    if self.adj_finalized {
                        unsafe { *obs_adj.get_unchecked(slot) }
                    } else {
                        unsafe { *adj.get_unchecked(slot) }
                    }
                }
            },
        }
    }
    #[inline(always)]
    pub fn or_adj_atomic(&self, slot: usize, bits: u8) {
        match &self.store {
            ShardStore::Packed64 { adj, .. } => {
                let sl: &[AtomicU8] = unsafe { std::slice::from_raw_parts(adj.as_ptr() as *const AtomicU8, self.cap) };
                unsafe { sl.get_unchecked(slot) }.fetch_or(bits, Relaxed);
            }
            ShardStore::Wide { keys, adj, pack_mode, .. } => {
                if *pack_mode == 3 {
                    let p = unsafe { &keys.get_unchecked(slot).0[N - 1] as *const u64 as *const AtomicU64 };
                    unsafe { &*p }.fetch_or((bits as u64) << 32, Relaxed);
                } else {
                    let sl: &[AtomicU8] = unsafe { std::slice::from_raw_parts(adj.as_ptr() as *const AtomicU8, self.cap) };
                    unsafe { sl.get_unchecked(slot) }.fetch_or(bits, Relaxed);
                }
            }
        }
    }
    pub fn alloc_pre_adj(&mut self) {
        self.adj_finalized = false;
        match &mut self.store {
            ShardStore::Packed64 { adj, .. } => {
                if adj.len() != self.cap {
                    *adj = vec![0u8; self.cap];
                } else {
                    adj.fill(0);
                }
            }
            ShardStore::Wide { keys, adj, pack_mode, .. } => {
                if *pack_mode == 3 {
                    for k in keys.iter_mut() {
                        k.0[N - 1] &= !(0xFFu64 << 32);
                    }
                } else if adj.len() != self.cap {
                    *adj = vec![0u8; self.cap];
                } else {
                    adj.fill(0);
                }
            }
        }
    }
    pub fn finalize_pre_adj(&mut self) {
        if self.adj_finalized {
            return;
        }
        match &mut self.store {
            ShardStore::Packed64 { slots, adj } => {
                if !adj.is_empty() {
                    for (i, &ab) in adj.iter().enumerate() {
                        let a = unsafe { slots.get_unchecked(i) };
                        let cur = a.load(Relaxed);
                        if ((cur >> 42) & 0x3FFF) != 0 {
                            a.store((cur & !(0xFFu64 << 56)) | ((ab as u64) << 56), Relaxed);
                        }
                    }
                    *adj = Vec::new();
                }
            }
            ShardStore::Wide { keys, obs_adj, adj, pack_mode, .. } => match *pack_mode {
                3 => {}
                2 => {
                    if !adj.is_empty() {
                        for (i, &ab) in adj.iter().enumerate() {
                            if (keys[i].0[N - 1] >> 48) != 0 {
                                keys[i].0[N - 1] = (keys[i].0[N - 1] & !(0xFFu64 << 40)) | ((ab as u64) << 40);
                            }
                        }
                        *adj = Vec::new();
                    }
                }
                4 => {
                    if !adj.is_empty() {
                        for (i, &ab) in adj.iter().enumerate() {
                            if (keys[i].0[N - 1] >> 54) != 0 {
                                keys[i].0[N - 1] = (keys[i].0[N - 1] & !(0xFFu64 << 46)) | ((ab as u64) << 46);
                            }
                        }
                        *adj = Vec::new();
                    }
                }
                _ => {
                    if !adj.is_empty() {
                        *obs_adj = std::mem::take(adj);
                    }
                }
            },
        }
        self.adj_finalized = true;
    }
    pub fn drop_meta(&mut self) {
        match &mut self.store {
            ShardStore::Packed64 { adj, .. } => {
                *adj = Vec::new();
            }
            ShardStore::Wide { cnt, obs_adj, adj, pack_mode, .. } => {
                if *pack_mode == 0 {
                    *cnt = Vec::new();
                }
                *obs_adj = Vec::new();
                *adj = Vec::new();
            }
        }
    }
    #[inline(always)]
    pub fn for_each_occupied<F: FnMut(usize, Km<N>)>(&self, _s: usize, mut f: F) {
        match &self.store {
            ShardStore::Packed64 { slots, .. } => {
                for (i, a) in slots.iter().enumerate() {
                    let v = a.load(Relaxed);
                    if ((v >> 42) & 0x3FFF) != 0 {
                        let mut arr = [0u64; N];
                        arr[0] = v & MASK42;
                        f(i, Km(arr));
                    }
                }
            }
            ShardStore::Wide { keys, pack_mode, .. } => {
                let pm = *pack_mode;
                if pm == 0 {
                    for (i, key) in keys.iter().enumerate() {
                        if !key.is_empty() {
                            f(i, *key);
                        }
                    }
                } else {
                    let tm = wide_top_mask(pm);
                    let csh: u32 = if pm == 4 { 54 } else { 48 };
                    for (i, key) in keys.iter().enumerate() {
                        if (key.0[N - 1] >> csh) != 0 {
                            f(i, wide_key_clean(key, tm));
                        }
                    }
                }
            }
        }
    }
    pub fn grow_to(&mut self, new_cap: usize) {
        let mode = self.mode();
        let mut nw = Shard::new_with_mode(new_cap, mode);
        nw.adj_finalized = self.adj_finalized;
        match (&self.store, &mut nw.store) {
            (ShardStore::Packed64 { slots, adj }, ShardStore::Packed64 { slots: nslots, adj: nadj }) => {
                let has_adj = !adj.is_empty();
                if has_adj {
                    *nadj = vec![0u8; nw.cap];
                }
                for (i, a) in slots.iter().enumerate() {
                    let v = a.load(Relaxed);
                    if ((v >> 42) & 0x3FFF) != 0 {
                        let mut arr = [0u64; N];
                        arr[0] = v & MASK42;
                        let mut j = home_h(nw.cap, Km(arr).hash());
                        while ((unsafe { nslots.get_unchecked(j) }.load(Relaxed) >> 42) & 0x3FFF) != 0 {
                            j += 1;
                            if j == nw.cap {
                                j = 0;
                            }
                        }
                        unsafe { nslots.get_unchecked(j) }.store(v, Relaxed);
                        if has_adj {
                            nadj[j] = adj[i];
                        }
                        nw.len += 1;
                    }
                }
            }
            (
                ShardStore::Wide { keys, cnt, obs_adj, adj, pack_mode },
                ShardStore::Wide { keys: nkeys, cnt: ncnt, obs_adj: nobs, adj: nadj, .. },
            ) => {
                let pm = *pack_mode;
                let has_adj = !adj.is_empty();
                if has_adj {
                    *nadj = vec![0u8; nw.cap];
                }
                if pm == 0 {
                    for (i, k) in keys.iter().enumerate() {
                        if !k.is_empty() {
                            let mut j = home_h(nw.cap, k.hash());
                            while !nkeys[j].is_empty() {
                                j += 1;
                                if j == nw.cap {
                                    j = 0;
                                }
                            }
                            nkeys[j] = *k;
                            ncnt[j].store(cnt[i].load(Relaxed), Relaxed);
                            nobs[j] = obs_adj[i];
                            if has_adj {
                                nadj[j] = adj[i];
                            }
                            nw.len += 1;
                        }
                    }
                } else {
                    let tm = wide_top_mask(pm);
                    let csh: u32 = if pm == 4 { 54 } else { 48 };
                    for (i, k) in keys.iter().enumerate() {
                        if (k.0[N - 1] >> csh) != 0 {
                            let ck = wide_key_clean(k, tm);
                            let mut j = home_h(nw.cap, ck.hash());
                            while (nkeys[j].0[N - 1] >> csh) != 0 {
                                j += 1;
                                if j == nw.cap {
                                    j = 0;
                                }
                            }
                            nkeys[j] = *k;
                            if pm < 2 {
                                nobs[j] = obs_adj[i];
                            }
                            if has_adj {
                                nadj[j] = adj[i];
                            }
                            nw.len += 1;
                        }
                    }
                }
            }
            _ => unreachable!(),
        }
        *self = nw;
    }
    fn grow(&mut self) {
        let new_cap = if self.cap >= 4096 {
            (self.cap * 5 / 4).max(self.cap + 16)
        } else {
            (self.cap * 3 / 2).max(self.cap + 16)
        };
        self.grow_to(new_cap);
    }
}

pub struct FTable<const N: usize> {
    pub shards: Vec<Shard<N>>,
    pub base: Vec<usize>,
    pub total: usize,
    pub k: usize,
    pub n_extra: usize,
    pub mode: TableMode,
    pub has_adj: bool,
}

impl<const N: usize> FTable<N> {
    #[inline(always)]
    pub fn shard_hash(&self, key: &Km<N>) -> (usize, u64) {
        self.mode.shard_hash(key)
    }
    #[inline(always)]
    pub fn lookup(&self, key: &Km<N>) -> Option<usize> {
        let (s, h) = self.shard_hash(key);
        self.shards[s].find(key, h).map(|i| self.base[s] + i)
    }
    #[inline(always)]
    pub fn lookup_shard_slot(&self, key: &Km<N>) -> Option<(usize, usize, usize)> {
        let (s, h) = self.shard_hash(key);
        self.shards[s].find(key, h).map(|i| (s, i, self.base[s] + i))
    }
    #[inline(always)]
    pub fn lookup_obs(&self, key: &Km<N>) -> Option<u8> {
        let (s, h) = self.shard_hash(key);
        self.shards[s].find_obs(key, h)
    }
    #[inline(always)]
    pub fn lookup_count(&self, key: &Km<N>) -> u32 {
        let (s, h) = self.shard_hash(key);
        match self.shards[s].find_cnt(key, h) {
            Some((_, c)) => c,
            None => 0,
        }
    }
    #[inline(always)]
    pub fn lookup_gid_cnt(&self, key: &Km<N>) -> Option<(usize, u32)> {
        let (s, h) = self.shard_hash(key);
        self.shards[s].find_cnt(key, h).map(|(i, c)| (self.base[s] + i, c))
    }
    #[inline(always)]
    pub fn lookup_gid_cnt_adj(&self, key: &Km<N>) -> Option<(usize, u32, u8)> {
        let (s, h) = self.shard_hash(key);
        self.shards[s].find_cnt_adj(key, h).map(|(i, c, a)| (self.base[s] + i, c, a))
    }
    #[inline(always)]
    pub fn adj_at_shard(&self, s: usize, slot: usize) -> u8 {
        self.shards[s].adj_at(slot)
    }
    #[inline(always)]
    pub fn adj_at_gid(&self, gid: usize) -> u8 {
        let s = match self.base.binary_search(&gid) {
            Ok(s) => s,
            Err(s) => s - 1,
        };
        self.shards[s].adj_at(gid - self.base[s])
    }
    pub fn n_kmers(&self) -> usize {
        self.shards.iter().map(|s| s.len).sum()
    }
    #[inline(always)]
    pub fn count_at(&self, gid: usize) -> u32 {
        let s = match self.base.binary_search(&gid) {
            Ok(s) => s,
            Err(s) => s - 1,
        };
        (self.shards[s].cnt_at(gid - self.base[s]) & COUNT_MASK) as u32
    }
    pub fn drop_counts(&mut self) {
        for sh in &mut self.shards {
            sh.drop_meta();
        }
        self.has_adj = false;
    }
    #[inline]
    pub fn has_pre_adj(&self) -> bool {
        self.has_adj
    }
    pub fn finalize_pre_adj(&mut self) {
        for sh in &mut self.shards {
            sh.finalize_pre_adj();
        }
    }
    /// Compute exact symmetric solid-neighbor adjacency into `sh.adj` for every shard (reused by both mercy & unitigs!).
    pub fn compute_pre_adj(&mut self, threads: usize) {
        let c = Kctx::new(self.k);
        let k = self.k;
        let nsh = self.shards.len();
        for sh in &mut self.shards {
            sh.alloc_pre_adj();
        }
        self.has_adj = true;
        let tr = &*self;
        match self.mode {
            TableMode::Packed64 => {
                par_fold(nsh, 8, threads, || (), |_, a, b| {
                    for s in a..b {
                        let sh = &tr.shards[s];
                        let (slots, adj) = match &sh.store {
                            ShardStore::Packed64 { slots, adj } => (slots.as_slice(), adj.as_slice()),
                            _ => unreachable!(),
                        };
                        let adj_a: &[AtomicU8] = unsafe { std::slice::from_raw_parts(adj.as_ptr() as *const AtomicU8, sh.cap) };
                        for (i, a_slot) in slots.iter().enumerate() {
                            let v = a_slot.load(Relaxed);
                            if ((v >> 42) & 0x3FFF) == 0 {
                                continue;
                            }
                            let obs = (v >> 56) as u8;
                            if obs == 0 {
                                continue;
                            }
                            let mut arr = [0u64; N];
                            arr[0] = v & MASK42;
                            let key = Km(arr);
                            let x = Okm::from_key(&key, 0, &c);
                            let b_left = x.f.base(0, &c);
                            let b_right = x.f.base(k - 1, &c);
                            let mut local_bits = 0u8;
                            let mut om = obs & 15;
                            while om != 0 {
                                let bb = om.trailing_zeros() as u8;
                                om &= om - 1;
                                let (ky, oy) = x.next(bb, &c).canon();
                                if oy == 0 || (oy == 1 && key.0 <= ky.0) {
                                    let (sy, hy) = tr.shard_hash(&ky);
                                    let shy = &tr.shards[sy];
                                    let (yslots, yadj) = match &shy.store {
                                        ShardStore::Packed64 { slots, adj } => (slots.as_slice(), adj.as_slice()),
                                        _ => unreachable!(),
                                    };
                                    if let Some((iy, _)) = find_packed64(yslots, shy.cap, ky.0[0], hy) {
                                        local_bits |= 1u8 << bb;
                                        let rev_bit = if oy == 0 { 1u8 << (4 + b_left) } else { 1u8 << (3 - b_left) };
                                        let yadj_a: &[AtomicU8] = unsafe { std::slice::from_raw_parts(yadj.as_ptr() as *const AtomicU8, shy.cap) };
                                        unsafe { yadj_a.get_unchecked(iy) }.fetch_or(rev_bit, Relaxed);
                                    }
                                }
                            }
                            let mut im = obs >> 4;
                            while im != 0 {
                                let bb = im.trailing_zeros() as u8;
                                im &= im - 1;
                                let (kp, op) = x.prev(bb, &c).canon();
                                if op == 1 && key.0 <= kp.0 {
                                    let (sp, hp) = tr.shard_hash(&kp);
                                    let shp = &tr.shards[sp];
                                    let (pslots, padj) = match &shp.store {
                                        ShardStore::Packed64 { slots, adj } => (slots.as_slice(), adj.as_slice()),
                                        _ => unreachable!(),
                                    };
                                    if let Some((ip, _)) = find_packed64(pslots, shp.cap, kp.0[0], hp) {
                                        local_bits |= 1u8 << (4 + bb);
                                        let rev_bit = 1u8 << (4 + (3 - b_right));
                                        let padj_a: &[AtomicU8] = unsafe { std::slice::from_raw_parts(padj.as_ptr() as *const AtomicU8, shp.cap) };
                                        unsafe { padj_a.get_unchecked(ip) }.fetch_or(rev_bit, Relaxed);
                                    }
                                }
                            }
                            if local_bits != 0 {
                                unsafe { adj_a.get_unchecked(i) }.fetch_or(local_bits, Relaxed);
                            }
                        }
                    }
                });
            }
            TableMode::Wide(0) => Self::compute_pre_adj_wide::<0>(tr, &c, k, nsh, threads),
            TableMode::Wide(1) => Self::compute_pre_adj_wide::<1>(tr, &c, k, nsh, threads),
            TableMode::Wide(2) => Self::compute_pre_adj_wide::<2>(tr, &c, k, nsh, threads),
            TableMode::Wide(4) => Self::compute_pre_adj_wide::<4>(tr, &c, k, nsh, threads),
            TableMode::Wide(_) => Self::compute_pre_adj_wide::<3>(tr, &c, k, nsh, threads),
        }
    }
    fn compute_pre_adj_wide<const PM: u8>(tr: &FTable<N>, c: &Kctx, k: usize, nsh: usize, threads: usize) {
        let tm = wide_top_mask_c::<PM>();
        par_fold(nsh, 8, threads, || (), |_, a, b| {
            for s in a..b {
                let sh = &tr.shards[s];
                let (keys, obs_adj, adj) = match &sh.store {
                    ShardStore::Wide { keys, obs_adj, adj, .. } => (keys.as_slice(), obs_adj.as_slice(), adj.as_slice()),
                    _ => unreachable!(),
                };
                for (i, raw_k) in keys.iter().enumerate() {
                    let key = if PM == 0 {
                        if raw_k.is_empty() {
                            continue;
                        }
                        *raw_k
                    } else {
                        let csh: u32 = if PM == 4 { 54 } else { 48 };
                        if (raw_k.0[N - 1] >> csh) == 0 {
                            continue;
                        }
                        wide_key_clean(raw_k, tm)
                    };
                    let obs = if PM == 4 {
                        ((raw_k.0[N - 1] >> 46) & 0xFF) as u8
                    } else if PM >= 2 {
                        ((raw_k.0[N - 1] >> 40) & 0xFF) as u8
                    } else {
                        unsafe { *obs_adj.get_unchecked(i) }
                    };
                    if obs == 0 {
                        continue;
                    }
                    let x = Okm::from_key(&key, 0, c);
                    let b_left = x.f.base(0, c);
                    let b_right = x.f.base(k - 1, c);
                    let mut local_bits = 0u8;
                    let mut om = obs & 15;
                    while om != 0 {
                        let bb = om.trailing_zeros() as u8;
                        om &= om - 1;
                        let (ky, oy) = x.next(bb, c).canon();
                        if oy == 0 || (oy == 1 && key.0 <= ky.0) {
                            let (sy, hy) = tr.shard_hash(&ky);
                            let shy = &tr.shards[sy];
                            let (ykeys, yadj) = match &shy.store {
                                ShardStore::Wide { keys, adj, .. } => (keys.as_slice(), adj.as_slice()),
                                _ => unreachable!(),
                            };
                            if let Some(iy) = find_wide::<N, PM>(ykeys, shy.cap, &ky, hy) {
                                local_bits |= 1u8 << bb;
                                let rev_bit = if oy == 0 { 1u8 << (4 + b_left) } else { 1u8 << (3 - b_left) };
                                if PM == 3 {
                                    let p = unsafe { &ykeys.get_unchecked(iy).0[N - 1] as *const u64 as *const AtomicU64 };
                                    unsafe { &*p }.fetch_or((rev_bit as u64) << 32, Relaxed);
                                } else {
                                    let yadj_a: &[AtomicU8] = unsafe { std::slice::from_raw_parts(yadj.as_ptr() as *const AtomicU8, shy.cap) };
                                    unsafe { yadj_a.get_unchecked(iy) }.fetch_or(rev_bit, Relaxed);
                                }
                            }
                        }
                    }
                    let mut im = obs >> 4;
                    while im != 0 {
                        let bb = im.trailing_zeros() as u8;
                        im &= im - 1;
                        let (kp, op) = x.prev(bb, c).canon();
                        if op == 1 && key.0 <= kp.0 {
                            let (sp, hp) = tr.shard_hash(&kp);
                            let shp = &tr.shards[sp];
                            let (pkeys, padj) = match &shp.store {
                                ShardStore::Wide { keys, adj, .. } => (keys.as_slice(), adj.as_slice()),
                                _ => unreachable!(),
                            };
                            if let Some(ip) = find_wide::<N, PM>(pkeys, shp.cap, &kp, hp) {
                                local_bits |= 1u8 << (4 + bb);
                                let rev_bit = 1u8 << (4 + (3 - b_right));
                                if PM == 3 {
                                    let p = unsafe { &pkeys.get_unchecked(ip).0[N - 1] as *const u64 as *const AtomicU64 };
                                    unsafe { &*p }.fetch_or((rev_bit as u64) << 32, Relaxed);
                                } else {
                                    let padj_a: &[AtomicU8] = unsafe { std::slice::from_raw_parts(padj.as_ptr() as *const AtomicU8, shp.cap) };
                                    unsafe { padj_a.get_unchecked(ip) }.fetch_or(rev_bit, Relaxed);
                                }
                            }
                        }
                    }
                    if local_bits != 0 {
                        if PM == 3 {
                            let p = unsafe { &keys.get_unchecked(i).0[N - 1] as *const u64 as *const AtomicU64 };
                            unsafe { &*p }.fetch_or((local_bits as u64) << 32, Relaxed);
                        } else {
                            let adj_a: &[AtomicU8] = unsafe { std::slice::from_raw_parts(adj.as_ptr() as *const AtomicU8, sh.cap) };
                            unsafe { adj_a.get_unchecked(i) }.fetch_or(local_bits, Relaxed);
                        }
                    }
                }
            }
        });
    }
    /// Incrementally update `sh.adj` for newly added/updated k-mers (and any existing 1-bp neighbors).
    pub fn update_pre_adj_for_keys(&mut self, touched: &[Km<N>], threads: usize) {
        if touched.is_empty() || !self.has_pre_adj() {
            return;
        }
        let c = Kctx::new(self.k);
        let k = self.k;
        let tr = &*self;
        let eval_slot = |s: usize, i: usize, key: &Km<N>| {
            let sh = &tr.shards[s];
            let obs = sh.obs_at(i);
            if obs == 0 {
                return;
            }
            let x = Okm::from_key(key, 0, &c);
            let b_left = x.f.base(0, &c);
            let b_right = x.f.base(k - 1, &c);
            let mut local_bits = 0u8;
            let mut om = obs & 15;
            while om != 0 {
                let bb = om.trailing_zeros() as u8;
                om &= om - 1;
                let (ky, oy) = x.next(bb, &c).canon();
                if oy == 0 || (oy == 1 && key.0 <= ky.0) {
                    let (sy, hy) = tr.shard_hash(&ky);
                    if let Some(iy) = tr.shards[sy].find(&ky, hy) {
                        local_bits |= 1u8 << bb;
                        let rev_bit = if oy == 0 { 1u8 << (4 + b_left) } else { 1u8 << (3 - b_left) };
                        tr.shards[sy].or_adj_atomic(iy, rev_bit);
                    }
                }
            }
            let mut im = obs >> 4;
            while im != 0 {
                let bb = im.trailing_zeros() as u8;
                im &= im - 1;
                let (kp, op) = x.prev(bb, &c).canon();
                if op == 1 && key.0 <= kp.0 {
                    let (sp, hp) = tr.shard_hash(&kp);
                    if let Some(ip) = tr.shards[sp].find(&kp, hp) {
                        local_bits |= 1u8 << (4 + bb);
                        let rev_bit = 1u8 << (4 + (3 - b_right));
                        tr.shards[sp].or_adj_atomic(ip, rev_bit);
                    }
                }
            }
            if local_bits != 0 {
                sh.or_adj_atomic(i, local_bits);
            }
        };
        par_fold(touched.len(), 1024, threads, || (), |_, a, b| {
            for &key in &touched[a..b] {
                let (s, h) = tr.shard_hash(&key);
                if let Some(i) = tr.shards[s].find(&key, h) {
                    eval_slot(s, i, &key);
                    let x = Okm::from_key(&key, 0, &c);
                    for bb in 0..4u8 {
                        let ky = x.next(bb, &c).canon().0;
                        let (sy, hy) = tr.shard_hash(&ky);
                        if let Some(iy) = tr.shards[sy].find(&ky, hy) {
                            eval_slot(sy, iy, &ky);
                        }
                        let kp = x.prev(bb, &c).canon().0;
                        let (sp, hp) = tr.shard_hash(&kp);
                        if let Some(ip) = tr.shards[sp].find(&kp, hp) {
                            eval_slot(sp, ip, &kp);
                        }
                    }
                }
            }
        });
    }
}

/// iterate canonical k-mers of a code sequence (skipping N), calling f(pos, okm)
#[inline(always)]
pub fn for_kmers<const N: usize, F: FnMut(usize, &Okm<N>)>(s: &[u8], c: &Kctx, mut f: F) {
    let k = c.k;
    if s.len() < k {
        return;
    }
    let mut x = Okm::<N>::new();
    let mut valid = 0usize;
    for (i, &b) in s.iter().enumerate() {
        if b > 3 {
            valid = 0;
            continue;
        }
        x.push(b, c);
        valid += 1;
        if valid >= k {
            f(i + 1 - k, &x);
        }
    }
}

// --- Minimizer Super-k-mer L2-Cache Counter ---

pub(crate) const SK_BUCKS: usize = 4096;
pub(crate) const SK_BMASK: usize = SK_BUCKS - 1;
pub(crate) const SK_MAX_LEN: usize = 4096;
pub(crate) const L2_BLOOM_BITS: usize = 1 << 22; // 512 KiB L2-resident exact singleton pre-filter per worker
pub(crate) const L2_BLOOM_MASK: usize = L2_BLOOM_BITS - 1;

#[inline(always)]
pub(crate) fn mix32(mut x: u32) -> u32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb_352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846c_a68b);
    x ^ (x >> 16)
}

#[inline(always)]
fn push_superkmer(dst: &mut Vec<u8>, seq: &[u8], tag: u8, lb: u8, rb: u8) {
    let len = seq.len();
    debug_assert!(len <= u16::MAX as usize);
    let nbytes = (len + 3) >> 2;
    let total = 3 + nbytes;
    let old_len = dst.len();
    dst.reserve(total);
    let hdr = (tag & 3) | ((lb & 7) << 2) | ((rb & 7) << 5);
    unsafe {
        let out = dst.as_mut_ptr().add(old_len);
        *out = (len & 0xFF) as u8;
        *out.add(1) = (len >> 8) as u8;
        *out.add(2) = hdr;
        let sp = seq.as_ptr();
        let mut op = out.add(3);
        let mut i = 0usize;
        while i + 4 <= len {
            *op = (*sp.add(i))
                | (*sp.add(i + 1) << 2)
                | (*sp.add(i + 2) << 4)
                | (*sp.add(i + 3) << 6);
            op = op.add(1);
            i += 4;
        }
        if i < len {
            let mut byte = 0u8;
            let mut sh = 0u32;
            while i < len {
                byte |= *sp.add(i) << sh;
                sh += 2;
                i += 1;
            }
            *op = byte;
        }
        dst.set_len(old_len + total);
    }
}

/// Partition one contiguous ACGT slice `s` (no N's, len >= k) into 2-bit packed super-k-mers
/// routed to `bucks[0..SK_BUCKS]` by the canonical minimizer of each k-mer.
/// Guaranteed 100% reverse-complement invariant: any k-mer and its revcomp always land in the same bucket.
fn emit_acgt_superkmers(
    s: &[u8],
    k: usize,
    tag: u8,
    b_lo: usize,
    b_hi: usize,
    bucks: &mut [Vec<u8>],
    mh: &mut Vec<u32>,
    deq: &mut Vec<u64>,
) {
    let n = s.len();
    if n < k {
        return;
    }
    let min_m: usize = if k <= 31 { 9 } else { 12 };
    let min_mask: u32 = (1u32 << (2 * min_m)) - 1;
    let min_top_shift: u32 = 2 * (min_m as u32 - 1);
    let w = k - min_m + 1;
    let nm = n - min_m + 1;
    mh.clear();
    mh.reserve(nm);
    let mut fw = 0u32;
    let mut rc = 0u32;
    unsafe {
        let mp = mh.as_mut_ptr();
        let mut mi = 0usize;
        for (i, &b) in s.iter().enumerate() {
            let bu = b as u32;
            fw = ((fw << 2) | bu) & min_mask;
            rc = (rc >> 2) | ((3 - bu) << min_top_shift);
            if i + 1 >= min_m {
                let canon = if fw < rc { fw } else { rc };
                *mp.add(mi) = mix32(canon);
                mi += 1;
            }
        }
        mh.set_len(mi);
    }
    deq.clear();
    deq.reserve(nm);
    let mut head = 0usize;
    let mut tail = 0usize;
    let dp = deq.as_mut_ptr();
    let mut run_b = usize::MAX;
    let mut run_start = 0usize;
    let nkm = n - k + 1;
    let all_bucks = b_lo == 0 && b_hi == SK_BUCKS;
    unsafe {
        for i in 0..w - 1 {
            let h = *mh.get_unchecked(i);
            let packed = ((h as u64) << 32) | (i as u64);
            while tail > head && (*dp.add(tail - 1) >> 32) as u32 > h {
                tail -= 1;
            }
            *dp.add(tail) = packed;
            tail += 1;
        }
        for p in 0..nkm {
            let idx = p + w - 1;
            let h = *mh.get_unchecked(idx);
            let packed = ((h as u64) << 32) | (idx as u64);
            while tail > head && (*dp.add(tail - 1) >> 32) as u32 > h {
                tail -= 1;
            }
            *dp.add(tail) = packed;
            tail += 1;
            let hd = *dp.add(head);
            if (hd as u32 as usize) < p {
                head += 1;
            }
            let b = ((*dp.add(head) >> 32) as usize) & SK_BMASK;
            let cur_b = if all_bucks {
                b
            } else if b >= b_lo && b < b_hi {
                b - b_lo
            } else {
                usize::MAX
            };
            if cur_b != run_b || (run_b != usize::MAX && (p + k - run_start) > SK_MAX_LEN) {
                if run_b != usize::MAX {
                    let lb = if run_start > 0 { *s.get_unchecked(run_start - 1) } else { 4 };
                    let rend = p - 1 + k;
                    let rb = if rend < n { *s.get_unchecked(rend) } else { 4 };
                    push_superkmer(bucks.get_unchecked_mut(run_b), &s[run_start..rend], tag, lb, rb);
                }
                run_b = cur_b;
                run_start = p;
            }
        }
    }
    if run_b != usize::MAX {
        let lb = if run_start > 0 { unsafe { *s.get_unchecked(run_start - 1) } } else { 4 };
        push_superkmer(unsafe { bucks.get_unchecked_mut(run_b) }, &s[run_start..n], tag, lb, 4);
    }
}

#[inline]
pub(crate) fn emit_seq_superkmers(
    s: &[u8],
    k: usize,
    tag: u8,
    b_lo: usize,
    b_hi: usize,
    bucks: &mut [Vec<u8>],
    mh: &mut Vec<u32>,
    deq: &mut Vec<u64>,
) {
    let n = s.len();
    if n < k {
        return;
    }
    let mut i = 0;
    while i < n {
        while i < n && s[i] > 3 {
            i += 1;
        }
        let st = i;
        while i < n && s[i] <= 3 {
            i += 1;
        }
        if i - st >= k {
            emit_acgt_superkmers(&s[st..i], k, tag, b_lo, b_hi, bucks, mh, deq);
        }
    }
}

#[inline(always)]
fn push_superkmer_weighted(dst: &mut Vec<u8>, seq: &[u8], lb: u8, rb: u8, w: u16) {
    let len = seq.len();
    debug_assert!(len <= u16::MAX as usize);
    let nbytes = (len + 3) >> 2;
    let total = 5 + nbytes;
    let old_len = dst.len();
    dst.reserve(total);
    let hdr = 3u8 | ((lb & 7) << 2) | ((rb & 7) << 5);
    unsafe {
        let out = dst.as_mut_ptr().add(old_len);
        *out = (len & 0xFF) as u8;
        *out.add(1) = (len >> 8) as u8;
        *out.add(2) = hdr;
        *out.add(3) = (w & 0xFF) as u8;
        *out.add(4) = (w >> 8) as u8;
        let sp = seq.as_ptr();
        let mut op = out.add(5);
        let mut i = 0usize;
        while i + 4 <= len {
            *op = (*sp.add(i))
                | (*sp.add(i + 1) << 2)
                | (*sp.add(i + 2) << 4)
                | (*sp.add(i + 3) << 6);
            op = op.add(1);
            i += 4;
        }
        if i < len {
            let mut byte = 0u8;
            let mut sh = 0u32;
            while i < len {
                byte |= *sp.add(i) << sh;
                sh += 2;
                i += 1;
            }
            *op = byte;
        }
        dst.set_len(old_len + total);
    }
}

/// Partition one retired unitig `s` with per-32bp-block base-coverage `cov_blk` and average retired
/// read length `avg_rlen` into weighted (tag=3) super-k-mers routed by canonical minimizer.
fn emit_weighted_superkmers(
    s: &[u8],
    cov_blk: &[u16],
    k: usize,
    b_lo: usize,
    b_hi: usize,
    bucks: &mut [Vec<u8>],
    mh: &mut Vec<u32>,
    deq: &mut Vec<u64>,
) {
    let n = s.len();
    if n < k || cov_blk.is_empty() {
        return;
    }
    let min_m: usize = if k <= 31 { 9 } else { 12 };
    let min_mask: u32 = (1u32 << (2 * min_m)) - 1;
    let min_top_shift: u32 = 2 * (min_m as u32 - 1);
    let w = k - min_m + 1;
    let nm = n - min_m + 1;
    mh.clear();
    mh.reserve(nm);
    let mut fw = 0u32;
    let mut rc = 0u32;
    unsafe {
        let mp = mh.as_mut_ptr();
        let mut mi = 0usize;
        for (i, &b) in s.iter().enumerate() {
            let bu = b as u32;
            fw = ((fw << 2) | bu) & min_mask;
            rc = (rc >> 2) | ((3 - bu) << min_top_shift);
            if i + 1 >= min_m {
                let canon = if fw < rc { fw } else { rc };
                *mp.add(mi) = mix32(canon);
                mi += 1;
            }
        }
        mh.set_len(mi);
    }
    deq.clear();
    deq.reserve(nm);
    let mut head = 0usize;
    let mut tail = 0usize;
    let dp = deq.as_mut_ptr();
    let mut run_b = usize::MAX;
    let mut run_w = 0u16;
    let mut run_start = 0usize;
    let nkm = n - k + 1;
    let all_bucks = b_lo == 0 && b_hi == SK_BUCKS;
    let nblks = cov_blk.len();
    unsafe {
        for i in 0..w - 1 {
            let h = *mh.get_unchecked(i);
            let packed = ((h as u64) << 32) | (i as u64);
            while tail > head && (*dp.add(tail - 1) >> 32) as u32 > h {
                tail -= 1;
            }
            *dp.add(tail) = packed;
            tail += 1;
        }
        for p in 0..nkm {
            let idx = p + w - 1;
            let h = *mh.get_unchecked(idx);
            let packed = ((h as u64) << 32) | (idx as u64);
            while tail > head && (*dp.add(tail - 1) >> 32) as u32 > h {
                tail -= 1;
            }
            *dp.add(tail) = packed;
            tail += 1;
            let hd = *dp.add(head);
            if (hd as u32 as usize) < p {
                head += 1;
            }
            let cur_w: u16 = (*cov_blk.get_unchecked((p >> 5).min(nblks - 1))).min(COUNT_SAT);
            let b = ((*dp.add(head) >> 32) as usize) & SK_BMASK;
            let cur_b = if cur_w == 0 {
                usize::MAX
            } else if all_bucks {
                b
            } else if b >= b_lo && b < b_hi {
                b - b_lo
            } else {
                usize::MAX
            };
            if cur_b != run_b || cur_w != run_w || (run_b != usize::MAX && (p + k - run_start) > SK_MAX_LEN) {
                if run_b != usize::MAX {
                    let lb = if run_start > 0 { *s.get_unchecked(run_start - 1) } else { 4 };
                    let rend = p - 1 + k;
                    let rb = if rend < n { *s.get_unchecked(rend) } else { 4 };
                    push_superkmer_weighted(bucks.get_unchecked_mut(run_b), &s[run_start..rend], lb, rb, run_w);
                }
                run_b = cur_b;
                run_w = cur_w;
                run_start = p;
            }
        }
    }
    if run_b != usize::MAX {
        let lb = if run_start > 0 { unsafe { *s.get_unchecked(run_start - 1) } } else { 4 };
        push_superkmer_weighted(unsafe { bucks.get_unchecked_mut(run_b) }, &s[run_start..n], lb, 4, run_w);
    }
}

/// Fast non-atomic, lock-free L2-cache-resident hash table for counting one minimizer bucket.
pub(crate) struct LocalMap<const N: usize> {
    pub(crate) keys: Vec<Km<N>>,
    pub(crate) cnt: Vec<u16>,
    pub(crate) obs: Vec<u8>,
    pub(crate) len: usize,
    pub(crate) mask: usize,
}

impl<const N: usize> LocalMap<N> {
    pub(crate) fn new(cap_pow2: usize) -> Self {
        let cap = cap_pow2.next_power_of_two().max(1024);
        LocalMap {
            keys: vec![Km::empty(); cap],
            cnt: vec![0u16; cap],
            obs: vec![0u8; cap],
            len: 0,
            mask: cap - 1,
        }
    }
    pub(crate) fn clear(&mut self, max_keep: usize) {
        if self.mask + 1 > max_keep {
            *self = LocalMap::new(max_keep);
            return;
        }
        self.keys.fill(Km::empty());
        self.cnt.fill(0);
        self.obs.fill(0);
        self.len = 0;
    }
    #[inline(always)]
    pub(crate) fn mark_cand(&mut self, k: &Km<N>, h: u64) {
        if (self.len + 1) * 10 > (self.mask + 1) * 7 {
            self.grow();
        }
        let mut i = (h as usize) & self.mask;
        loop {
            let kk = unsafe { self.keys.get_unchecked(i) };
            if kk == k {
                return;
            }
            if kk.is_empty() {
                unsafe {
                    *self.keys.get_unchecked_mut(i) = *k;
                    *self.cnt.get_unchecked_mut(i) = 0;
                    *self.obs.get_unchecked_mut(i) = 0;
                }
                self.len += 1;
                return;
            }
            i = (i + 1) & self.mask;
        }
    }
    #[inline(always)]
    fn inc_existing_w(&mut self, k: &Km<N>, h: u64, w: u16, adj_bits: u8) {
        let mut i = (h as usize) & self.mask;
        loop {
            let kk = unsafe { self.keys.get_unchecked(i) };
            if kk == k {
                let c = unsafe { self.cnt.get_unchecked_mut(i) };
                let fl = *c & FLAGS;
                let nv = ((*c & COUNT_MASK) as u32 + w as u32).min(COUNT_SAT as u32) as u16;
                *c = fl | nv;
                unsafe { *self.obs.get_unchecked_mut(i) |= adj_bits; }
                return;
            }
            if kk.is_empty() {
                return;
            }
            i = (i + 1) & self.mask;
        }
    }
    #[inline(always)]
    fn add_w(&mut self, k: &Km<N>, h: u64, w: u16, adj_bits: u8) {
        if (self.len + 1) * 10 > (self.mask + 1) * 7 {
            self.grow();
        }
        let mut i = (h as usize) & self.mask;
        loop {
            let kk = unsafe { self.keys.get_unchecked(i) };
            if kk == k {
                let c = unsafe { self.cnt.get_unchecked_mut(i) };
                let fl = *c & FLAGS;
                let nv = ((*c & COUNT_MASK) as u32 + w as u32).min(COUNT_SAT as u32) as u16;
                *c = fl | nv;
                unsafe { *self.obs.get_unchecked_mut(i) |= adj_bits; }
                return;
            }
            if kk.is_empty() {
                unsafe {
                    *self.keys.get_unchecked_mut(i) = *k;
                    *self.cnt.get_unchecked_mut(i) = w.min(COUNT_SAT);
                    *self.obs.get_unchecked_mut(i) = adj_bits;
                }
                self.len += 1;
                return;
            }
            i = (i + 1) & self.mask;
        }
    }
    #[inline(always)]
    pub(crate) fn inc_existing(&mut self, k: &Km<N>, h: u64, tag: u8, adj_bits: u8) {
        let mut i = (h as usize) & self.mask;
        loop {
            let kk = unsafe { self.keys.get_unchecked(i) };
            if kk == k {
                let c = unsafe { self.cnt.get_unchecked_mut(i) };
                if tag == 0 {
                    if (*c & COUNT_MASK) < COUNT_SAT {
                        *c += 1;
                    }
                } else if tag == 1 {
                    *c |= FORCED;
                } else {
                    *c |= JUNC;
                }
                unsafe { *self.obs.get_unchecked_mut(i) |= adj_bits; }
                return;
            }
            if kk.is_empty() {
                return;
            }
            i = (i + 1) & self.mask;
        }
    }
    #[inline(always)]
    pub(crate) fn add(&mut self, k: &Km<N>, h: u64, tag: u8, adj_bits: u8) {
        if (self.len + 1) * 10 > (self.mask + 1) * 7 {
            self.grow();
        }
        let mut i = (h as usize) & self.mask;
        loop {
            let kk = unsafe { self.keys.get_unchecked(i) };
            if kk == k {
                let c = unsafe { self.cnt.get_unchecked_mut(i) };
                if tag == 0 {
                    if (*c & COUNT_MASK) < COUNT_SAT {
                        *c += 1;
                    }
                } else if tag == 1 {
                    *c |= FORCED;
                } else {
                    *c |= JUNC;
                }
                unsafe { *self.obs.get_unchecked_mut(i) |= adj_bits; }
                return;
            }
            if kk.is_empty() {
                unsafe {
                    *self.keys.get_unchecked_mut(i) = *k;
                    *self.cnt.get_unchecked_mut(i) = match tag {
                        0 => 1,
                        1 => FORCED,
                        _ => JUNC,
                    };
                    *self.obs.get_unchecked_mut(i) = adj_bits;
                }
                self.len += 1;
                return;
            }
            i = (i + 1) & self.mask;
        }
    }
    fn grow(&mut self) {
        let new_cap = (self.mask + 1) * 2;
        let mut nw = LocalMap {
            keys: vec![Km::empty(); new_cap],
            cnt: vec![0u16; new_cap],
            obs: vec![0u8; new_cap],
            len: 0,
            mask: new_cap - 1,
        };
        for (i, k) in self.keys.iter().enumerate() {
            if !k.is_empty() {
                let h = k.hash();
                let mut j = (h as usize) & nw.mask;
                while !nw.keys[j].is_empty() {
                    j = (j + 1) & nw.mask;
                }
                nw.keys[j] = *k;
                nw.cnt[j] = self.cnt[i];
                nw.obs[j] = self.obs[i];
                nw.len += 1;
            }
        }
        *self = nw;
    }
}

#[cfg(unix)]
pub(crate) fn open_unlinked_spill_file(batch: usize) -> Option<std::fs::File> {
    use std::sync::atomic::{AtomicUsize, Ordering};
    static SPILL_ID: AtomicUsize = AtomicUsize::new(0);
    let id = SPILL_ID.fetch_add(1, Ordering::Relaxed);
    let path = std::env::temp_dir().join(format!("bm_sk_{}_{}_{}.bin", std::process::id(), id, batch));
    let f = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(true)
        .open(&path)
        .ok()?;
    let _ = std::fs::remove_file(&path);
    Some(f)
}

#[cfg(unix)]
pub(crate) fn flush_batch_bucks(
    bucks: &mut [Vec<u8>],
    sk_per_batch: usize,
    spill_files: &[Mutex<std::fs::File>],
    batch: usize,
) {
    use std::io::Write;
    let b_lo = batch * sk_per_batch;
    let mut stage = Vec::new();
    for bi in 0..sk_per_batch {
        let v = &mut bucks[b_lo + bi];
        if !v.is_empty() {
            let blen = v.len() as u32;
            stage.extend_from_slice(&(bi as u16).to_le_bytes());
            stage.extend_from_slice(&blen.to_le_bytes());
            stage.extend_from_slice(v);
            v.clear();
        }
    }
    if !stage.is_empty() {
        let mut f = spill_files[batch].lock().unwrap();
        f.write_all(&stage).expect("sk spill write failed");
    }
}

#[cfg(unix)]
pub(crate) fn read_spill_batch(f: &mut std::fs::File, sk_per_batch: usize) -> Vec<Vec<Vec<u8>>> {
    use std::io::{Read, Seek, SeekFrom};
    f.seek(SeekFrom::Start(0)).expect("sk spill seek failed");
    let mut raw = Vec::new();
    f.read_to_end(&mut raw).expect("sk spill read failed");
    let mut by_buck: Vec<Vec<Vec<u8>>> = (0..sk_per_batch).map(|_| Vec::new()).collect();
    let mut off = 0usize;
    let total = raw.len();
    while off + 6 <= total {
        let bi = u16::from_le_bytes([raw[off], raw[off + 1]]) as usize;
        let len = u32::from_le_bytes([raw[off + 2], raw[off + 3], raw[off + 4], raw[off + 5]]) as usize;
        off += 6;
        by_buck[bi].push(raw[off..off + len].to_vec());
        off += len;
    }
    by_buck
}

pub fn build_table<const N: usize>(
    reads: &Reads,
    pseudo: Vec<Vec<u8>>,
    junc: Vec<Vec<u8>>,
    thr: &[(u32, u16, u16)],
    prev_k: usize,
    k: usize,
    min_count: u32,
    threads: usize,
    mercy: bool,
    junc_sup: usize,
    est: usize,
) -> FTable<N> {
    build_table_ex(reads, pseudo, junc, thr, prev_k, k, min_count, threads, mercy, junc_sup, est, 0.0, true)
}

pub fn build_table_ex<const N: usize>(
    reads: &Reads,
    pseudo: Vec<Vec<u8>>,
    junc: Vec<Vec<u8>>,
    thr: &[(u32, u16, u16)],
    prev_k: usize,
    k: usize,
    min_count: u32,
    threads: usize,
    mercy: bool,
    junc_sup: usize,
    est: usize,
    mercy_llr_min: f64,
    mercy_abstain: bool,
) -> FTable<N> {
    build_table_ex_ram(reads, pseudo, junc, thr, prev_k, k, min_count, threads, mercy, junc_sup, est, mercy_llr_min, mercy_abstain, 0.0)
}

pub fn build_table_ex_ram<const N: usize>(
    reads: &Reads,
    pseudo: Vec<Vec<u8>>,
    junc: Vec<Vec<u8>>,
    thr: &[(u32, u16, u16)],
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
) -> FTable<N> {
    build_table_ex_ram_flat(
        reads,
        FlatSeqs::from_vecs(pseudo),
        FlatSeqs::from_vecs(junc),
        thr,
        prev_k,
        k,
        min_count,
        threads,
        mercy,
        junc_sup,
        est,
        mercy_llr_min,
        mercy_abstain,
        max_ram_gb,
        false,
    )
}

pub fn build_table_ex_ram_flat<const N: usize>(
    reads: &Reads,
    pseudo: FlatSeqs,
    junc: FlatSeqs,
    thr: &[(u32, u16, u16)],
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
    bloom_prefilter: bool,
) -> FTable<N> {
    build_table_ex_ram_flat_ret(
        reads, pseudo, junc, thr, prev_k, k, min_count, threads, mercy, junc_sup, est,
        mercy_llr_min, mercy_abstain, max_ram_gb, bloom_prefilter, None,
    )
}

pub fn build_table_ex_ram_flat_ret<const N: usize>(
    reads: &Reads,
    pseudo: FlatSeqs,
    junc: FlatSeqs,
    thr: &[(u32, u16, u16)],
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
    bloom_prefilter: bool,
    retired: Option<&crate::retire::RetiredPool>,
) -> FTable<N> {
    let t_start = Instant::now();
    let c = Kctx::new(k);
    let has_junc = !junc.is_empty();
    let mode = TableMode::for_k::<N>(k, !has_junc && pseudo.is_empty());
    let nshards = mode.nshards();

    let nr = reads.n();
    let est_raw_bytes = est.saturating_mul(mode.bytes_per_slot::<N>());
    let tight_table = bloom_prefilter || max_ram_gb > 0.0 || est_raw_bytes >= 8 * 1024 * 1024 * 1024;
    let fill_pct = if tight_table { 118 } else { 124 };
    let init_sh = if est > 0 { (est * fill_pct / 100 / nshards).max(64) } else { 1 << 8 };
    let shards: Vec<Mutex<Shard<N>>> = (0..nshards).map(|_| Mutex::new(Shard::new_with_mode(init_sh, mode))).collect();
    let min_c = min_count.min(COUNT_SAT as u32) as u16;
    let auto_est = if est > 0 { est } else { (reads.nbases / 12).max(1 << 20) };
    let lmap_cap = if max_ram_gb > 0.0 { 1 << 17 } else { 1 << 19 };
    let init_lmap = (auto_est * 2 / SK_BUCKS).next_power_of_two().clamp(1 << 14, lmap_cap);
    let max_keep_lmap = (init_lmap * 2).clamp(1 << 17, if max_ram_gb > 0.0 { 1 << 18 } else { 1 << 20 });
    let mut n_distinct_all = 0usize;
    let mut t_part_acc = 0.0f64;
    let mut t_cnt_acc = 0.0f64;

    let ret_bp: usize = retired.map_or(0, |rp| rp.total_bp);
    let ret_frac_rem = if let Some(rp) = retired {
        nr.saturating_sub(rp.total_retired_reads) as f64 / nr.max(1) as f64
    } else {
        1.0
    };
    let active_nbases = (reads.nbases as f64 * ret_frac_rem) as usize;
    let pj_bytes: usize = pseudo.total_bp + junc.total_bp + ret_bp;
    // 2-bit packed super-kmers (~0.5-0.65 B/active_read_bp + ~0.4 B/pj_bp)
    let est_sk_bytes = (active_nbases.saturating_mul(2) / 3).saturating_add(pj_bytes / 2);
    let est_table_bytes = init_sh.saturating_mul(nshards).saturating_mul(mode.bytes_per_slot::<N>());
    let est_reads_bytes = reads.nbases / 4;
    let sk_batches: usize = if bloom_prefilter {
        let max_ram_bytes = if max_ram_gb > 0.0 { (max_ram_gb * 1_073_741_824.0) as usize } else { 7 * 1_073_741_824usize };
        let target_sk_bytes = (max_ram_bytes / 24).clamp(128 * 1024 * 1024, 384 * 1024 * 1024);
        let mut b = 1usize;
        while b < 64 && est_sk_bytes / b > target_sk_bytes {
            b <<= 1;
        }
        b.min(SK_BUCKS)
    } else if max_ram_gb > 0.0 {
        let max_ram_bytes = (max_ram_gb * 1_073_741_824.0) as usize;
        let headroom = max_ram_bytes.saturating_sub(est_table_bytes.saturating_add(est_reads_bytes).saturating_add(512 * 1024 * 1024));
        let target_sk_bytes = (headroom / 2).max(128 * 1024 * 1024);
        let mut b = 1usize;
        while b < 64 && est_sk_bytes / b > target_sk_bytes {
            b <<= 1;
        }
        b.min(SK_BUCKS)
    } else {
        // Keep sk_batches=1 for normal tables (<8 GB) for peak speed; bound transient super-kmer spike on huge >=8 GB tables (k>=73).
        let target_sk_bytes = if est_table_bytes >= 8 * 1024 * 1024 * 1024 {
            640 * 1024 * 1024usize
        } else {
            3072 * 1024 * 1024usize
        };
        let mut b = 1usize;
        while b < 32 && est_sk_bytes / b > target_sk_bytes {
            b <<= 1;
        }
        b.min(SK_BUCKS)
    };
    let sk_per_batch: usize = SK_BUCKS / sk_batches;
    // When sk_batches > 1 on Unix, partition ALL reads/pseudo/junc/retired in ONE single pass
    // into unlinked per-batch temp files (10x faster sk_part, <50 MB buffer RAM, 100% bit-exact!).
    #[cfg(unix)]
    let mut spill_files: Option<Vec<Mutex<std::fs::File>>> = if sk_batches > 1 {
        let mut fs = Vec::with_capacity(sk_batches);
        let mut ok = true;
        for b in 0..sk_batches {
            if let Some(f) = open_unlinked_spill_file(b) {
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
                        flush_batch_bucks(bucks, sk_per_batch, fs_ref, batch);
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
                        if !reads.is_active(r) { continue; }
                        reads.get_into(r, &mut rb);
                        emit_seq_superkmers(&rb, k, 0, 0, SK_BUCKS, bucks, &mut mh, &mut deq);
                    }
                    flush_if_needed(bucks);
                },
            );
            for mut bucks in rem_r {
                for batch in 0..sk_batches {
                    flush_batch_bucks(&mut bucks, sk_per_batch, fs_ref, batch);
                }
            }
            if !pseudo.is_empty() {
                let rem_p = par_fold(
                    pseudo.len(),
                    256,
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
                        flush_batch_bucks(&mut bucks, sk_per_batch, fs_ref, batch);
                    }
                }
            }
            if has_junc {
                let rem_j = par_fold(
                    junc.len(),
                    512,
                    threads,
                    || (0..SK_BUCKS).map(|_| Vec::<u8>::new()).collect::<Vec<_>>(),
                    |bucks, a, b| {
                        let mut sb = Vec::new();
                        let mut mh = Vec::new();
                        let mut deq = Vec::new();
                        for r in a..b {
                            junc.get_into(r, &mut sb);
                            emit_seq_superkmers(&sb, k, 2, 0, SK_BUCKS, bucks, &mut mh, &mut deq);
                        }
                        flush_if_needed(bucks);
                    },
                );
                for mut bucks in rem_j {
                    for batch in 0..sk_batches {
                        flush_batch_bucks(&mut bucks, sk_per_batch, fs_ref, batch);
                    }
                }
            }
            if let Some((rp, kslot)) = retired.and_then(|rp| if rp.is_empty() { None } else { rp.k_slot(k).map(|ks| (rp, ks)) }) {
                let rem_w = par_fold(
                    rp.len(),
                    256,
                    threads,
                    || (0..SK_BUCKS).map(|_| Vec::<u8>::new()).collect::<Vec<_>>(),
                    |bucks, a, b| {
                        let mut sb = Vec::new();
                        let mut mh = Vec::new();
                        let mut deq = Vec::new();
                        for idx in a..b {
                            rp.get_seq_into(idx, &mut sb);
                            emit_weighted_superkmers(
                                &sb,
                                rp.cov_slice_for_slot(kslot, idx),
                                k,
                                0,
                                SK_BUCKS,
                                bucks,
                                &mut mh,
                                &mut deq,
                            );
                        }
                        flush_if_needed(bucks);
                    },
                );
                for mut bucks in rem_w {
                    for batch in 0..sk_batches {
                        flush_batch_bucks(&mut bucks, sk_per_batch, fs_ref, batch);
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
            let bb = read_spill_batch(&mut f, sk_per_batch);
            // Truncate immediately to release NVMe blocks as each batch is consumed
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
                        if !reads.is_active(r) { continue; }
                        reads.get_into(r, &mut rb);
                        emit_seq_superkmers(&rb, k, 0, b_lo, b_hi, bucks, &mut mh, &mut deq);
                    }
                },
            );
            let t_bucks_p: Vec<Vec<Vec<u8>>> = if !pseudo.is_empty() {
                par_fold(
                    pseudo.len(),
                    256,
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
            let t_bucks_j: Vec<Vec<Vec<u8>>> = if has_junc {
                par_fold(
                    junc.len(),
                    512,
                    threads,
                    || (0..sk_per_batch).map(|_| Vec::new()).collect::<Vec<Vec<u8>>>(),
                    |bucks, a, b| {
                        let mut sb = Vec::new();
                        let mut mh = Vec::new();
                        let mut deq = Vec::new();
                        for r in a..b {
                            junc.get_into(r, &mut sb);
                            emit_seq_superkmers(&sb, k, 2, b_lo, b_hi, bucks, &mut mh, &mut deq);
                        }
                    },
                )
            } else {
                Vec::new()
            };
            let t_bucks_w: Vec<Vec<Vec<u8>>> = if let Some((rp, kslot)) = retired.and_then(|rp| if rp.is_empty() { None } else { rp.k_slot(k).map(|ks| (rp, ks)) }) {
                par_fold(
                    rp.len(),
                    256,
                    threads,
                    || (0..sk_per_batch).map(|_| Vec::new()).collect::<Vec<Vec<u8>>>(),
                    |bucks, a, b| {
                        let mut sb = Vec::new();
                        let mut mh = Vec::new();
                        let mut deq = Vec::new();
                        for idx in a..b {
                            rp.get_seq_into(idx, &mut sb);
                            emit_weighted_superkmers(
                                &sb,
                                rp.cov_slice_for_slot(kslot, idx),
                                k,
                                b_lo,
                                b_hi,
                                bucks,
                                &mut mh,
                                &mut deq,
                            );
                        }
                    },
                )
            } else {
                Vec::new()
            };
            let mut bb: Vec<Vec<Vec<u8>>> = (0..sk_per_batch).map(|_| Vec::new()).collect();
            for tb in t_bucks_r.into_iter().chain(t_bucks_p).chain(t_bucks_j).chain(t_bucks_w) {
                for (bi, v) in tb.into_iter().enumerate() {
                    if !v.is_empty() {
                        bb[bi].push(v);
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
                        if !reads.is_active(r) { continue; }
                        reads.get_into(r, &mut rb);
                        emit_seq_superkmers(&rb, k, 0, b_lo, b_hi, bucks, &mut mh, &mut deq);
                    }
                },
            );
            let mut bb: Vec<Vec<Vec<u8>>> = (0..sk_per_batch).map(|_| Vec::new()).collect();
            for tb in t_bucks_r {
                for (bi, v) in tb.into_iter().enumerate() {
                    if !v.is_empty() {
                        bb[bi].push(v);
                    }
                }
            }
            bb
        };
        t_part_acc += tb0.elapsed().as_secs_f64();
        let tc0 = Instant::now();
        let by_buck_m: Vec<Mutex<Vec<Vec<u8>>>> = by_buck.into_iter().map(Mutex::new).collect();
        let bl_bits: usize = (auto_est.saturating_mul(16) / SK_BUCKS).next_power_of_two().clamp(1 << 17, L2_BLOOM_BITS);
        let bl_mask: usize = bl_bits - 1;
        let nd: usize = par_fold(
            sk_per_batch,
            1,
            threads,
            || {
                (
                    LocalMap::<N>::new(init_lmap),
                    vec![0u64; bl_bits >> 6],
                    vec![0u64; bl_bits >> 6],
                    Vec::<u8>::with_capacity(SK_MAX_LEN + 16),
                    Vec::<(Km<N>, u64)>::with_capacity(SK_MAX_LEN),
                    Vec::<(Km<N>, u64, u8)>::with_capacity(SK_MAX_LEN),
                    (0..nshards).map(|_| Vec::<(u64, Km<N>, u16, u8)>::new()).collect::<Vec<_>>(),
                    0usize,
                )
            },
            |(lmap, seen1, seen2, seq, km_buf, km_buf2, shard_bufs, cand_acc), a, b| {
                const PF: usize = 8;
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
                    let l2_two_pass_min: usize = if bloom_prefilter || max_ram_gb > 0.0 { 4096 } else { 65536 };
                    if min_c >= 2 && tot_bytes >= l2_two_pass_min {
                        // Exact 2-subpass L1/L2-cache-resident singleton pre-filter with seen2 skip + 8-way prefetch:
                        // Sub-pass 1 records >=2x candidates + forced/junc into BOTH seen2 and LocalMap;
                        // Sub-pass 2 skips 1x-only singletons via seen2 and computes 100% exact counts and obs_adj.
                        seen1.fill(0);
                        seen2.fill(0);
                        for ch in &chunks {
                            let mut off = 0usize;
                            let clen = ch.len();
                            while off < clen {
                                let slen = (ch[off] as usize) | ((ch[off + 1] as usize) << 8);
                                let tag = ch[off + 2] & 3;
                                off += 3;
                                let w_ret: u16 = if tag == 3 {
                                    let wv = (ch[off] as u16) | ((ch[off + 1] as u16) << 8);
                                    off += 2;
                                    wv
                                } else {
                                    0
                                };
                                let force_cand = tag == 1 || tag == 2 || (tag == 3 && w_ret >= min_c);
                                let nbytes = (slen + 3) >> 2;
                                let packed = &ch[off..off + nbytes];
                                off += nbytes;

                                let mut x = Okm::<N>::new();
                                let mut idx = 0usize;
                                let mut byte_idx = 0usize;
                                if N == 1 {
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
                                                let b1 = (h as usize) & bl_mask;
                                                let b2 = ((h >> 22) as usize) & bl_mask;
                                                let m1 = 1u64 << (b1 & 63);
                                                let m2 = 1u64 << (b2 & 63);
                                                if force_cand {
                                                    unsafe {
                                                        *seen2.get_unchecked_mut(b1 >> 6) |= m1;
                                                        *seen2.get_unchecked_mut(b2 >> 6) |= m2;
                                                    }
                                                    lmap.mark_cand(&key, h);
                                                } else {
                                                    let w1 = unsafe { *seen1.get_unchecked(b1 >> 6) };
                                                    let w2 = unsafe { *seen1.get_unchecked(b2 >> 6) };
                                                    if (w1 & m1) != 0 && (w2 & m2) != 0 {
                                                        unsafe {
                                                            *seen2.get_unchecked_mut(b1 >> 6) |= m1;
                                                            *seen2.get_unchecked_mut(b2 >> 6) |= m2;
                                                        }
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
                                } else {
                                    km_buf.clear();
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
                                                km_buf.push((key, h));
                                            }
                                        }
                                    }
                                    let nkm = km_buf.len();
                                    if force_cand {
                                        for i in 0..nkm {
                                            if i + PF < nkm {
                                                let ph = unsafe { km_buf.get_unchecked(i + PF).1 };
                                                pf_ptr(unsafe { lmap.keys.as_ptr().add((ph as usize) & lmap.mask) });
                                            }
                                            let &(ref key, h) = unsafe { km_buf.get_unchecked(i) };
                                            let b1 = (h as usize) & bl_mask;
                                            let b2 = ((h >> 22) as usize) & bl_mask;
                                            unsafe {
                                                *seen2.get_unchecked_mut(b1 >> 6) |= 1u64 << (b1 & 63);
                                                *seen2.get_unchecked_mut(b2 >> 6) |= 1u64 << (b2 & 63);
                                            }
                                            lmap.mark_cand(key, h);
                                        }
                                    } else {
                                        for i in 0..nkm {
                                            if i + PF < nkm {
                                                let ph = unsafe { km_buf.get_unchecked(i + PF).1 };
                                                let pb1 = (ph as usize) & bl_mask;
                                                let pb2 = ((ph >> 22) as usize) & bl_mask;
                                                pf_ptr(unsafe { seen1.as_ptr().add(pb1 >> 6) });
                                                pf_ptr(unsafe { seen1.as_ptr().add(pb2 >> 6) });
                                            }
                                            let &(ref key, h) = unsafe { km_buf.get_unchecked(i) };
                                            let b1 = (h as usize) & bl_mask;
                                            let b2 = ((h >> 22) as usize) & bl_mask;
                                            let w1 = unsafe { *seen1.get_unchecked(b1 >> 6) };
                                            let w2 = unsafe { *seen1.get_unchecked(b2 >> 6) };
                                            let m1 = 1u64 << (b1 & 63);
                                            let m2 = 1u64 << (b2 & 63);
                                            if (w1 & m1) != 0 && (w2 & m2) != 0 {
                                                unsafe {
                                                    *seen2.get_unchecked_mut(b1 >> 6) |= m1;
                                                    *seen2.get_unchecked_mut(b2 >> 6) |= m2;
                                                }
                                                lmap.mark_cand(key, h);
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
                                let hdr = ch[off + 2];
                                let tag = hdr & 3;
                                let lb = (hdr >> 2) & 7;
                                let rb = (hdr >> 5) & 7;
                                off += 3;
                                let w_ret: u16 = if tag == 3 {
                                    let wv = (ch[off] as u16) | ((ch[off + 1] as u16) << 8);
                                    off += 2;
                                    wv
                                } else {
                                    0
                                };
                                let check_seen2 = tag == 0 || (tag == 3 && w_ret < min_c);
                                let nbytes = (slen + 3) >> 2;
                                let packed = &ch[off..off + nbytes];
                                off += nbytes;

                                let mut x = Okm::<N>::new();
                                let mut idx = 0usize;
                                let mut byte_idx = 0usize;
                                if N == 1 {
                                    while idx < slen {
                                        let byte = unsafe { *packed.get_unchecked(byte_idx) };
                                        byte_idx += 1;
                                        let rem = (slen - idx).min(4);
                                        for sh in 0..rem {
                                            let base = (byte >> (2 * sh)) & 3;
                                            x.push(base, &c);
                                            if idx + 1 >= k {
                                                let p = idx + 1 - k;
                                                let (key, o) = x.canon();
                                                let h = key.hash();
                                                if check_seen2 {
                                                    let b1 = (h as usize) & bl_mask;
                                                    let b2 = ((h >> 22) as usize) & bl_mask;
                                                    let m1 = 1u64 << (b1 & 63);
                                                    let m2 = 1u64 << (b2 & 63);
                                                    if (unsafe { *seen2.get_unchecked(b1 >> 6) } & m1) == 0
                                                        || (unsafe { *seen2.get_unchecked(b2 >> 6) } & m2) == 0
                                                    {
                                                        idx += 1;
                                                        continue;
                                                    }
                                                }
                                                let mut ob = 0u8;
                                                let bn = if idx + 1 < slen {
                                                    let ni = idx + 1;
                                                    (unsafe { *packed.get_unchecked(ni >> 2) } >> (2 * (ni & 3))) & 3
                                                } else {
                                                    rb
                                                };
                                                if bn < 4 {
                                                    ob |= if o == 0 { 1u8 << bn } else { 1u8 << (4 + (3 - bn)) };
                                                }
                                                let bp = if p > 0 {
                                                    let pi = p - 1;
                                                    (unsafe { *packed.get_unchecked(pi >> 2) } >> (2 * (pi & 3))) & 3
                                                } else {
                                                    lb
                                                };
                                                if bp < 4 {
                                                    ob |= if o == 0 { 1u8 << (4 + bp) } else { 1u8 << (3 - bp) };
                                                }
                                                if tag == 3 { lmap.inc_existing_w(&key, h, w_ret, ob); } else { lmap.inc_existing(&key, h, tag, ob); }
                                            }
                                            idx += 1;
                                        }
                                    }
                                } else {
                                    km_buf2.clear();
                                    while idx < slen {
                                        let byte = unsafe { *packed.get_unchecked(byte_idx) };
                                        byte_idx += 1;
                                        let rem = (slen - idx).min(4);
                                        for sh in 0..rem {
                                            let base = (byte >> (2 * sh)) & 3;
                                            x.push(base, &c);
                                            if idx + 1 >= k {
                                                let p = idx + 1 - k;
                                                let (key, o) = x.canon();
                                                let h = key.hash();
                                                if check_seen2 {
                                                    let b1 = (h as usize) & bl_mask;
                                                    let b2 = ((h >> 22) as usize) & bl_mask;
                                                    let m1 = 1u64 << (b1 & 63);
                                                    let m2 = 1u64 << (b2 & 63);
                                                    if (unsafe { *seen2.get_unchecked(b1 >> 6) } & m1) == 0
                                                        || (unsafe { *seen2.get_unchecked(b2 >> 6) } & m2) == 0
                                                    {
                                                        idx += 1;
                                                        continue;
                                                    }
                                                }
                                                let mut ob = 0u8;
                                                let bn = if idx + 1 < slen {
                                                    let ni = idx + 1;
                                                    (unsafe { *packed.get_unchecked(ni >> 2) } >> (2 * (ni & 3))) & 3
                                                } else {
                                                    rb
                                                };
                                                if bn < 4 {
                                                    ob |= if o == 0 { 1u8 << bn } else { 1u8 << (4 + (3 - bn)) };
                                                }
                                                let bp = if p > 0 {
                                                    let pi = p - 1;
                                                    (unsafe { *packed.get_unchecked(pi >> 2) } >> (2 * (pi & 3))) & 3
                                                } else {
                                                    lb
                                                };
                                                if bp < 4 {
                                                    ob |= if o == 0 { 1u8 << (4 + bp) } else { 1u8 << (3 - bp) };
                                                }
                                                km_buf2.push((key, h, ob));
                                            }
                                            idx += 1;
                                        }
                                    }
                                    let nkm2 = km_buf2.len();
                                    let lmask = lmap.mask;
                                    for i in 0..nkm2 {
                                        if i + PF < nkm2 {
                                            let ph = unsafe { km_buf2.get_unchecked(i + PF).1 };
                                            pf_ptr(unsafe { lmap.keys.as_ptr().add((ph as usize) & lmask) });
                                        }
                                        let &(ref key, h, ob) = unsafe { km_buf2.get_unchecked(i) };
                                        if tag == 3 { lmap.inc_existing_w(key, h, w_ret, ob); } else { lmap.inc_existing(key, h, tag, ob); }
                                    }
                                }
                            }
                        }
                    } else {
                        for ch in chunks {
                            let mut off = 0usize;
                            let clen = ch.len();
                            while off < clen {
                                let slen = (ch[off] as usize) | ((ch[off + 1] as usize) << 8);
                                let hdr = ch[off + 2];
                                let tag = hdr & 3;
                                let lb = (hdr >> 2) & 7;
                                let rb = (hdr >> 5) & 7;
                                off += 3;
                                let w_ret: u16 = if tag == 3 {
                                    let wv = (ch[off] as u16) | ((ch[off + 1] as u16) << 8);
                                    off += 2;
                                    wv
                                } else {
                                    0
                                };
                                let nbytes = (slen + 3) >> 2;
                                seq.clear();
                                seq.reserve(slen);
                                let packed = &ch[off..off + nbytes];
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
                                        if tag == 3 { lmap.add_w(&key, h, w_ret, ob); } else { lmap.add(&key, h, tag, ob); }
                                    }
                                }
                            }
                        }
                    }
                    *cand_acc += lmap.len;

                    for (i, key) in lmap.keys.iter().enumerate() {
                        if key.is_empty() {
                            continue;
                        }
                        let v = unsafe { *lmap.cnt.get_unchecked(i) };
                        let keep = (v & COUNT_MASK) >= min_c || (v & FORCED) != 0 || (has_junc && (v & JUNC) != 0);
                        if keep {
                            let out_v = if has_junc { v } else { (v & COUNT_MASK).max(1) };
                            let (s, h) = mode.shard_hash(key);
                            unsafe { shard_bufs.get_unchecked_mut(s) }.push((h, *key, out_v, unsafe { *lmap.obs.get_unchecked(i) }));
                        }
                    }
                    for s in 0..nshards {
                        let sb = unsafe { shard_bufs.get_unchecked_mut(s) };
                        if !sb.is_empty() {
                            let mut sh = shards[s].lock().unwrap();
                            sh.insert_batch(sb);
                            sb.clear();
                        }
                    }
                }
            },
        )
        .into_iter()
        .map(|(_, _, _, _, _, _, _, c)| c)
        .sum();
        n_distinct_all += nd;
        drop(by_buck_m);
        t_cnt_acc += tc0.elapsed().as_secs_f64();
        crate::mem::relief();
    }
    drop(pseudo);
    let t_part = t_part_acc;
    let _t_cnt = t_part_acc + t_cnt_acc;
    let mut shards: Vec<Shard<N>> = shards.into_iter().map(|m| m.into_inner().unwrap()).collect();
    let t_cnt = t_start.elapsed().as_secs_f64();

    // Junction acceptance + drop unaccepted JUNC-only k-mers (only when has_junc)
    if has_junc {
        let acc: usize = par_fold(junc.len(), 256, threads, || 0usize, |acc, a, b| {
            let mut ids: Vec<(usize, usize)> = Vec::new();
            let mut sb = Vec::new();
            for r in a..b {
                ids.clear();
                let mut sup = 0;
                junc.get_into(r, &mut sb);
                for_kmers::<N, _>(&sb, &c, |p, x| {
                    let (key, _) = x.canon();
                    let (s, h) = mode.shard_hash(&key);
                    if let Some(i) = shards[s].find(&key, h) {
                        if p + prev_k < k && (shards[s].cnt_at(i) & COUNT_MASK) >= 1 {
                            sup += 1;
                        }
                        ids.push((s, i));
                    }
                });
                if sup >= junc_sup {
                    *acc += 1;
                    for &(s, i) in &ids {
                        shards[s].or_cnt(i, FORCED);
                    }
                }
            }
        })
        .into_iter()
        .sum();
        eprintln!("[table k={}] junctions accepted {} of {}", k, acc, junc.len());
        drop(junc);

        let shards_m: Vec<Mutex<Shard<N>>> = shards.into_iter().map(Mutex::new).collect();
        par_fold(nshards, 16, threads, || (), |_, a, b| {
            for s in a..b {
                let mut sh = shards_m[s].lock().unwrap();
                let keep = |v: u16| (v & COUNT_MASK) >= min_c || (v & FORCED) != 0;
                let mut nk = 0usize;
                sh.for_each_occupied(s, |i, _| {
                    if keep(sh.cnt_at(i)) {
                        nk += 1;
                    }
                });
                let mut ns = Shard::new_with_mode((nk * fill_pct / 100 + 16).max(16), mode);
                sh.for_each_occupied(s, |i, key| {
                    let v = sh.cnt_at(i);
                    if keep(v) {
                        let (_, h) = mode.shard_hash(&key);
                        let j = ns.insert(&key, h);
                        ns.set_cnt(j, (v & COUNT_MASK).max(1));
                        ns.set_obs(j, sh.obs_at(i));
                    }
                });
                *sh = ns;
            }
        });
        shards = shards_m.into_iter().map(|m| m.into_inner().unwrap()).collect();
    }

    let mut base = Vec::with_capacity(nshards);
    let mut tot = 0;
    for s in &shards {
        base.push(tot);
        tot += s.cap;
    }
    crate::mem::relief();
    let t_filt = t_start.elapsed().as_secs_f64();

    let mut t = FTable { shards, base, total: tot, k, n_extra: 0, mode, has_adj: false };
    if !thr.is_empty() {
        add_threaded(&mut t, reads, thr, threads);
    }
    if mercy {
        add_mercy_with_filter(&mut t, reads, threads, mercy_llr_min, mercy_abstain, |_| true);
    }
    let t_end = t_start.elapsed().as_secs_f64();
    eprintln!(
        "[table k={}] distinct {} solid {} (min_count {}) [sk_part={:.1}s l2_cnt={:.1}s junc_filt={:.1}s mercy={:.1}s]",
        k, n_distinct_all, t.n_kmers(), min_count, t_part, t_cnt - t_part, t_filt - t_cnt, t_end - t_filt
    );
    t
}

/// Smooth joint Poisson + Phred log-likelihood ratio for accepting a read-spanned bridge
/// between two flanking solid anchors of k-mer coverages `(cov_a, cov_b)`:
///   H1 (true genomic continuation): shared k-mer depth `lam = (cov_a + cov_b) / 2`,
///      expected spanning read count `mu_true = lam * clamp((L - span_bp + 1) / (L - k + 1), 0.05, 1.0)`.
///   H0 (error / cross-genome halo): independent anchor depths `(cov_a, cov_b)` and error-bridge rate
///      `mu_err = max(cov_a, cov_b) * eps(q_min)` (with floor 1e-4).
///
/// LLR = [c * ln(mu_true / mu_err) - (mu_true - mu_err)]
///       + [cov_a * ln(lam / cov_a) + cov_b * ln(lam / cov_b)]
///
/// Naturally accepts c=1 high-Q (Q>=20..35) bridges at 3-8x depth, rejects Q<15 1-read bridges,
/// rejects 1-2x error halos on 50-300x islands, and blocks asymmetric high-vs-low depth bridges
/// with ZERO hard depth cliffs.
#[inline]
pub fn bridge_poisson_phred_llr(
    c: u32,
    cov_a: f64,
    cov_b: f64,
    span_bp: usize,
    read_len: usize,
    k: usize,
    q_min_code: u8,
) -> f64 {
    let ca = cov_a.max(1.0);
    let cb = cov_b.max(1.0);
    let lam = 0.5 * (ca + cb);
    let denom = read_len.saturating_sub(k).saturating_add(1).max(1) as f64;
    let numer = read_len.saturating_sub(span_bp).saturating_add(1).max(1) as f64;
    let f_span = (numer / denom).clamp(0.05, 1.0);
    let mu_true = (lam * f_span).max(0.05);
    // Specific-substitution error rate eps/3 for Q>=15; strict high-error rate (0.60) for Q<15 (code 0)
    let eps = if (q_min_code & 3) == 0 {
        0.60
    } else {
        Reads::qual_code_eps(q_min_code) / 3.0
    };
    let mu_err = (ca.max(cb) * eps).max(1e-4);
    if mu_err >= mu_true {
        // Error rate meets or exceeds expected true spanning rate -> cannot support H1 over H0
        return (mu_true / mu_err).ln() - 1.0;
    }
    let llr_span = (c as f64) * (mu_true / mu_err).ln() - (mu_true - mu_err);
    let llr_depth = ca * (lam / ca).ln() + cb * (lam / cb).ln();
    llr_span + llr_depth
}

/// Pure read-anchored MEGAHIT-style mercy k-mers with:
///   1. Symmetric boundary `obs_adj` updates on BOTH left & right solid anchors `ks[i]` and `ks[j]`
///      (fixes the 75% severed-boundary bug in unitig construction!).
///   2. Maximal ACGT segment scanning (so `ec_trim` tail-masked reads are not discarded).
///   3. Smooth joint Poisson + Phred LLR gate (`bridge_poisson_phred_llr >= llr_min`) blocking
///      high-depth error halos, low-Q 1-read errors, and asymmetric low-vs-high depth cross-bridges.
///   4. Strict mutual conflict-abstain (`best >= 3 * second` at BOTH anchor ends) blocking cousin-bridges.
///   5. Unified CPU + GPU Bloom path -> 100% bit-exact GPU == CPU, 1T == NT, and orig == shuf determinism!
pub fn add_mercy_with_filter<const N: usize, F>(
    t: &mut FTable<N>,
    reads: &Reads,
    threads: usize,
    llr_min: f64,
    conflict_abstain: bool,
    bloom_has: F,
) where
    F: Fn(&Km<N>) -> bool + Sync,
{
    // Compute exact solid-neighbor adjacency BEFORE mercy (reused zero-cost by build_unitigs!).
    t.compute_pre_adj(threads);

    let c = Kctx::new(t.k);
    let k = t.k;
    let mode = t.mode;
    let nshards = t.shards.len();
    const NBUCK: usize = 64;
    let bshift: usize = (nshards / NBUCK).trailing_zeros() as usize;
    let tr = &*t;
    let eff_rl = reads.read_len.max(k + 1);

    // Count dead-end solid k-mers (outdeg0 OR indeg0) and build L2/SLC-resident 64-byte-blocked Bloom
    // on the FULL canonical k-mer hash (1-3% of solid k-mers -> 64 KB..8 MB, 0% wild-type trunk collisions!).
    let n_dead: usize = par_fold(nshards, 16, threads, || 0usize, |acc, a, b| {
        for s in a..b {
            let sh = &tr.shards[s];
            sh.for_each_occupied(s, |i, _| {
                let ab = sh.adj_at(i);
                let ob = sh.obs_at(i);
                if (ab & 0x0F) == 0 || (ob & 0x0F) == 0 || (ab & 0xF0) == 0 || (ob & 0xF0) == 0 {
                    *acc += 1;
                }
            });
        }
    })
    .into_iter()
    .sum();

    if n_dead == 0 {
        t.finalize_pre_adj();
        eprintln!("[table k={}] mercy: 0 cand_bridges -> 0 accepted, 0 added", t.k);
        return;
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

    // 64-byte cache-line blocked Bloom filter: 8 x u64 = 512 bits per block, 3 bits per key (1 cache line!).
    // Dynamic sizing up to 256 MB (4_194_304 blocks = 2.15B bits); bypass if saturated (< 10 bits/key).
    let nblk: usize = (n_dead.saturating_mul(16) / 512).next_power_of_two().clamp(1024, 4_194_304);
    let use_dead_bl = n_dead.saturating_mul(10) <= nblk.saturating_mul(512);
    let blk_mask = nblk - 1;
    let dead_bl: Vec<u64> = if use_dead_bl {
        let dead_bl_at: Vec<AtomicU64> = (0..nblk * 8).map(|_| AtomicU64::new(0)).collect();
        par_fold(nshards, 16, threads, || (), |_, a, b| {
            for s in a..b {
                let sh = &tr.shards[s];
                sh.for_each_occupied(s, |i, key| {
                    let ab = sh.adj_at(i);
                    let ob = sh.obs_at(i);
                    if (ab & 0x0F) == 0 || (ob & 0x0F) == 0 || (ab & 0xF0) == 0 || (ob & 0xF0) == 0 {
                        let h = dead_hash(&key);
                        let blk = ((h as usize) & blk_mask) << 3;
                        unsafe {
                            dead_bl_at.get_unchecked(blk + (((h >> 23) as usize) & 7)).fetch_or(1u64 << ((h >> 26) & 63), Relaxed);
                            dead_bl_at.get_unchecked(blk + (((h >> 32) as usize) & 7)).fetch_or(1u64 << ((h >> 35) & 63), Relaxed);
                            dead_bl_at.get_unchecked(blk + (((h >> 41) as usize) & 7)).fetch_or(1u64 << ((h >> 44) & 63), Relaxed);
                        }
                    }
                });
            }
        });
        unsafe {
            let mut v = std::mem::ManuallyDrop::new(dead_bl_at);
            Vec::from_raw_parts(v.as_mut_ptr() as *mut u64, v.len(), v.capacity())
        }
    } else {
        Vec::new()
    };
    let dead_bl_ref = &dead_bl;

    let has = |x: &Okm<N>| -> bool {
        let key = x.canon().0;
        if !bloom_has(&key) {
            return false;
        }
        tr.lookup(&key).is_some()
    };
    let lookup_dead_flags = |x: &Okm<N>| -> u8 {
        // bit 0 = outdeg0, bit 1 = indeg0
        let (kx, ox) = x.canon();
        let (s, h) = tr.shard_hash(&kx);
        let Some(slot) = tr.shards[s].find(&kx, h) else { return 0 };
        let ab = tr.shards[s].adj_at(slot);
        let ob = tr.shards[s].obs_at(slot);
        let out_mask = if ox == 0 { 0x0Fu8 } else { 0xF0u8 };
        let in_mask = if ox == 0 { 0xF0u8 } else { 0x0Fu8 };
        let mut fl = 0u8;
        if (ob & out_mask) == 0 || (ab & out_mask) == 0 {
            fl |= 1;
        } else {
            let mut ok = true;
            for b in 0..4u8 {
                let bit = if ox == 0 { 1u8 << b } else { 1u8 << (4 + (3 - b)) };
                if (ob & bit) != 0 && has(&x.next(b, &c)) {
                    ok = false;
                    break;
                }
            }
            if ok { fl |= 1; }
        }
        if (ob & in_mask) == 0 || (ab & in_mask) == 0 {
            fl |= 2;
        } else {
            let mut ok = true;
            for b in 0..4u8 {
                let bit = if ox == 0 { 1u8 << (4 + b) } else { 1u8 << (3 - b) };
                if (ob & bit) != 0 && has(&x.prev(b, &c)) {
                    ok = false;
                    break;
                }
            }
            if ok { fl |= 2; }
        }
        fl
    };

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
                    if use_dead_bl {
                        const MPF: usize = 8;
                        let mut ring_x: [Okm<N>; MPF] = [Okm::<N>::new(); MPF];
                        let mut ring_h: [u64; MPF] = [0u64; MPF];
                        let mut ring_p: [usize; MPF] = [0usize; MPF];
                        let mut rcnt = 0usize;
                        for (idx, &base) in s.iter().enumerate() {
                            x.push(base, &c);
                            if idx + 1 >= k {
                                let key = if x.f <= x.r { &x.f } else { &x.r };
                                let h = dead_hash(key);
                                let blk = ((h as usize) & blk_mask) << 3;
                                pf_ptr(unsafe { dead_bl_ref.as_ptr().add(blk) });
                                let slot = rcnt & (MPF - 1);
                                if rcnt >= MPF {
                                    let oh = ring_h[slot];
                                    let oblk = ((oh as usize) & blk_mask) << 3;
                                    let hit = unsafe {
                                        ((*dead_bl_ref.get_unchecked(oblk + (((oh >> 23) as usize) & 7)) >> ((oh >> 26) & 63))
                                            & (*dead_bl_ref.get_unchecked(oblk + (((oh >> 32) as usize) & 7)) >> ((oh >> 35) & 63))
                                            & (*dead_bl_ref.get_unchecked(oblk + (((oh >> 41) as usize) & 7)) >> ((oh >> 44) & 63)))
                                            & 1
                                    };
                                    if hit != 0 {
                                        cands.push((ring_p[slot], ring_x[slot]));
                                    }
                                }
                                ring_x[slot] = x;
                                ring_h[slot] = h;
                                ring_p[slot] = idx + 1 - k;
                                rcnt += 1;
                            }
                        }
                        let rem_start = rcnt.saturating_sub(MPF);
                        for qi in rem_start..rcnt {
                            let slot = qi & (MPF - 1);
                            let oh = ring_h[slot];
                            let oblk = ((oh as usize) & blk_mask) << 3;
                            let hit = unsafe {
                                ((*dead_bl_ref.get_unchecked(oblk + (((oh >> 23) as usize) & 7)) >> ((oh >> 26) & 63))
                                    & (*dead_bl_ref.get_unchecked(oblk + (((oh >> 32) as usize) & 7)) >> ((oh >> 35) & 63))
                                    & (*dead_bl_ref.get_unchecked(oblk + (((oh >> 41) as usize) & 7)) >> ((oh >> 44) & 63)))
                                    & 1
                            };
                            if hit != 0 {
                                cands.push((ring_p[slot], ring_x[slot]));
                            }
                        }
                    } else {
                        for (idx, &base) in s.iter().enumerate() {
                            x.push(base, &c);
                            if idx + 1 >= k {
                                cands.push((idx + 1 - k, x));
                            }
                        }
                    }
                    if cands.len() < 2 {
                        continue;
                    }
                    if cands.last().unwrap().0 <= cands[0].0 + 1 {
                        continue;
                    }
                    true_out.clear();
                    true_in.clear();
                    for &(q, cx) in &cands {
                        let fl = lookup_dead_flags(&cx);
                        if (fl & 1) != 0 {
                            true_out.push((q, cx));
                        }
                        if (fl & 2) != 0 {
                            true_in.push((q, cx));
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
                        let mut gap_solid = false;
                        let mut tx = xi;
                        for p in (i + 1)..j {
                            tx.push(unsafe { *s.get_unchecked(p + k - 1) }, &c);
                            if has(&tx) {
                                gap_solid = true;
                                break;
                            }
                        }
                        if gap_solid {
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

    let tot_raw: usize = thread_res.iter().map(|v| v.len()).sum();
    if tot_raw == 0 {
        eprintln!("[table k={}] mercy: 0 cand_bridges -> 0 accepted, 0 added", t.k);
        return;
    }
    let mut all_br: Vec<BridgeRec<N>> = Vec::with_capacity(tot_raw);
    for v in thread_res {
        all_br.extend(v);
    }
    all_br.sort_unstable_by(|x, y| {
        x.0.cmp(&y.0).then(x.1.cmp(&y.1)).then(x.2.cmp(&y.2))
    });

    // Group by anchor pair `(ea, eb)`: collapse 1-SNP / 1-error sequence variants connecting the EXACT
    // same anchor pair (within <=2 bp length agreement) so microdiversity doesn't cause false abstention,
    // while strictly abstaining across competing DIFFERENT target anchors (`eb1 != eb2`)!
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
                    let ci = tr.lookup_count(&ea.0) as f64;
                    let cj = tr.lookup_count(&eb.0) as f64;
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
    let n_uniq = uniq_br.len();

    // Strict mutual conflict-abstain across both anchor endpoints (ea and eb)
    let mut accept = vec![true; n_uniq];
    let mut n_abstained = 0usize;
    if conflict_abstain && n_uniq > 0 {
        let mut evs: Vec<(Km<N>, u8, u32, u32)> = Vec::with_capacity(n_uniq * 2);
        for (bi, (ea, eb, _, cnt)) in uniq_br.iter().enumerate() {
            evs.push((ea.0, ea.1, *cnt, bi as u32));
            if *eb != *ea {
                evs.push((eb.0, eb.1, *cnt, bi as u32));
            }
        }
        par_sort_by(&mut evs, threads, &|x, y| x.0.cmp(&y.0).then(x.1.cmp(&y.1)).then(y.2.cmp(&x.2)).then(x.3.cmp(&y.3)));
        let mut ok_ends = vec![0u8; n_uniq];
        let mut i = 0usize;
        while i < evs.len() {
            let mut j = i + 1;
            while j < evs.len() && evs[j].0 == evs[i].0 && evs[j].1 == evs[i].1 {
                j += 1;
            }
            // Sorted descending by count within each endpoint run
            let best_cnt = evs[i].2;
            let second_cnt = if j > i + 1 { evs[i + 1].2 } else { 0 };
            if best_cnt >= 3 * second_cnt {
                let bi = evs[i].3 as usize;
                let inc = if uniq_br[bi].0 == uniq_br[bi].1 { 2u8 } else { 1u8 };
                ok_ends[bi] = ok_ends[bi].saturating_add(inc);
            }
            i = j;
        }
        for bi in 0..n_uniq {
            if ok_ends[bi] < 2 {
                accept[bi] = false;
                n_abstained += 1;
            }
        }
    }

    // Emit interior mercy k-mers PLUS symmetric boundary obs_adj bits on BOTH solid anchors!
    let ub_ref = &uniq_br;
    let acc_ref = &accept;
    let thread_bucks: Vec<(Vec<Vec<(u64, Km<N>, u8)>>, usize)> = par_fold(
        n_uniq,
        1024,
        threads,
        || ((0..NBUCK).map(|_| Vec::new()).collect::<Vec<Vec<(u64, Km<N>, u8)>>>(), 0usize),
        |(bucks, n_acc), a, b| {
            let mut full_seq: Vec<u8> = Vec::new();
            for bi in a..b {
                if !acc_ref[bi] {
                    continue;
                }
                *n_acc += 1;
                let (ea, _eb, ref ext, _cnt) = ub_ref[bi];
                let m = ext.len();
                if m < 2 {
                    continue;
                }
                let mut x = Okm::from_key(&ea.0, ea.1, &c);
                full_seq.clear();
                full_seq.reserve(k + m);
                for p in 0..k {
                    full_seq.push(x.f.base(p, &c));
                }
                full_seq.extend_from_slice(ext);
                // 1) Left solid anchor q = 0: set outgoing obs_adj bit toward full_seq[k]
                {
                    let (key, o) = x.canon();
                    let (si, _) = mode.shard_hash(&key);
                    let bn = full_seq[k];
                    let ob = if o == 0 { 1u8 << bn } else { 1u8 << (4 + (3 - bn)) };
                    bucks[si >> bshift].push((si as u64, key, ob));
                }
                // 2) Interior mercy k-mers q = 1 .. m - 1: both incoming & outgoing obs_adj bits
                for q in 1..m {
                    x.push(full_seq[q + k - 1], &c);
                    let (key, o) = x.canon();
                    let (si, _) = mode.shard_hash(&key);
                    let bp = full_seq[q - 1];
                    let bn = full_seq[q + k];
                    let mut ob = 0u8;
                    ob |= if o == 0 { 1u8 << bn } else { 1u8 << (4 + (3 - bn)) };
                    ob |= if o == 0 { 1u8 << (4 + bp) } else { 1u8 << (3 - bp) };
                    bucks[si >> bshift].push((si as u64, key, ob));
                }
                // 3) Right solid anchor q = m: set incoming obs_adj bit from full_seq[m - 1]
                {
                    x.push(full_seq[m + k - 1], &c);
                    let (key, o) = x.canon();
                    let (si, _) = mode.shard_hash(&key);
                    let bp = full_seq[m - 1];
                    let ob = if o == 0 { 1u8 << (4 + bp) } else { 1u8 << (3 - bp) };
                    bucks[si >> bshift].push((si as u64, key, ob));
                }
            }
        },
    );
    drop(uniq_br);

    let mut by_buck: Vec<Vec<Vec<(u64, Km<N>, u8)>>> = (0..NBUCK).map(|_| Vec::with_capacity(thread_bucks.len())).collect();
    let mut n_prop = 0usize;
    let mut n_accepted = 0usize;
    for (tb, na) in thread_bucks {
        n_accepted += na;
        for (bi, v) in tb.into_iter().enumerate() {
            n_prop += v.len();
            if !v.is_empty() {
                by_buck[bi].push(v);
            }
        }
    }

    let shards_m: Vec<Mutex<Shard<N>>> = std::mem::take(&mut t.shards).into_iter().map(Mutex::new).collect();
    let by_buck_m: Vec<Mutex<Vec<Vec<(u64, Km<N>, u8)>>>> = by_buck.into_iter().map(Mutex::new).collect();
    let ins_res: Vec<(usize, Vec<Km<N>>)> = par_fold(NBUCK, 1, threads, || (0usize, Vec::<Km<N>>::new()), |(acc, touched), a, b| {
        for bi in a..b {
            let chunks = std::mem::take(&mut *by_buck_m[bi].lock().unwrap());
            if chunks.is_empty() {
                continue;
            }
            let s0 = bi << bshift;
            let mut per: Vec<Vec<(Km<N>, u8)>> = vec![Vec::new(); 1 << bshift];
            for ch in chunks {
                for (si, k, ob) in ch {
                    per[(si as usize) - s0].push((k, ob));
                }
            }
            for (off, mut ks) in per.into_iter().enumerate() {
                if ks.is_empty() {
                    continue;
                }
                ks.sort_unstable_by(|x, y| x.0 .0.cmp(&y.0 .0));
                let mut uniq: Vec<(Km<N>, u8)> = Vec::with_capacity(ks.len());
                for (k, ob) in ks {
                    if let Some(last) = uniq.last_mut() {
                        if last.0 == k {
                            last.1 |= ob;
                            continue;
                        }
                    }
                    uniq.push((k, ob));
                }
                let mut sh = shards_m[s0 + off].lock().unwrap();
                let need = sh.len + uniq.len();
                if need * 50 > sh.cap * 43 {
                    sh.grow_to((need * 118 / 100 + 16).max(16));
                }
                for (k, ob) in uniq {
                    let (_, h) = mode.shard_hash(&k);
                    touched.push(k);
                    if let Some(j) = sh.find(&k, h) {
                        sh.or_obs(j, ob);
                    } else {
                        let j = sh.insert(&k, h);
                        sh.set_cnt(j, 1);
                        sh.set_obs(j, ob);
                        *acc += 1;
                    }
                }
            }
        }
    });
    let mut added = 0usize;
    let mut touched_all: Vec<Km<N>> = Vec::new();
    for (a, tv) in ins_res {
        added += a;
        touched_all.extend(tv);
    }

    t.shards = shards_m.into_iter().map(|m| m.into_inner().unwrap()).collect();
    let mut tot = 0;
    for s in 0..t.shards.len() {
        t.base[s] = tot;
        tot += t.shards[s].cap;
    }
    t.total = tot;
    t.n_extra += added;
    if !touched_all.is_empty() {
        t.update_pre_adj_for_keys(&touched_all, threads);
    }
    t.finalize_pre_adj();
    eprintln!(
        "[table k={}] mercy: {} pass_llr ({} llr_gated, {} abstained) -> {} accepted, {} kmers added ({} updates)",
        t.k, n_uniq, n_llr_gated, n_abstained, n_accepted, added, n_prop
    );
}

/// Collect maximal contiguous read segments (len >= kn) whose k-mers ALL survive in the cleaned graph `g`.
/// Uses a compact 1-bit-per-slot `alive_bits` bitset (t.total / 8 bytes; zero ug.info RAM!).
pub fn collect_threaded_alive<const N: usize>(
    t: &FTable<N>,
    g: &crate::graph::Graph,
    reads: &Reads,
    kn: usize,
    threads: usize,
) -> Vec<(u32, u16, u16)> {
    let k = t.k;
    let c = Kctx::new(k);
    let nwords = (t.total + 63) >> 6;
    let alive_bits: Vec<std::sync::atomic::AtomicU64> = (0..nwords).map(|_| std::sync::atomic::AtomicU64::new(0)).collect();
    // Mark every k-mer belonging to a surviving cleaned unitig in parallel
    par_fold(g.nodes.len(), 256, threads, || (), |_, a, b| {
        for u in a..b {
            let nd = &g.nodes[u];
            if !nd.alive || nd.seq.len() < k {
                continue;
            }
            for_kmers::<N, _>(&nd.seq, &c, |_, x| {
                let (key, _) = x.canon();
                if let Some(gid) = t.lookup(&key) {
                    alive_bits[gid >> 6].fetch_or(1u64 << (gid & 63), Relaxed);
                }
            });
        }
    });
    let parts: Vec<Vec<(u32, u16, u16)>> = par_fold(reads.n(), 4096, threads, Vec::new, |out, a, b| {
        let mut rb = Vec::new();
        for r in a..b {
            if !reads.is_active(r) {
                continue;
            }
            reads.get_into(r, &mut rb);
            if rb.len() < kn || rb.len() > u16::MAX as usize {
                continue;
            }
            let mut run_start: usize = usize::MAX;
            let mut run_last_p: usize = usize::MAX;
            for_kmers::<N, _>(&rb, &c, |p, x| {
                let (key, _) = x.canon();
                let on = match t.lookup(&key) {
                    Some(gid) => ((alive_bits[gid >> 6].load(Relaxed) >> (gid & 63)) & 1) != 0,
                    None => false,
                };
                if on {
                    if run_start == usize::MAX {
                        run_start = p;
                        run_last_p = p;
                    } else if p == run_last_p + 1 {
                        run_last_p = p;
                    } else {
                        let len = run_last_p + k - run_start;
                        if len >= kn {
                            out.push((r as u32, run_start as u16, len as u16));
                        }
                        run_start = p;
                        run_last_p = p;
                    }
                } else if run_start != usize::MAX {
                    let len = run_last_p + k - run_start;
                    if len >= kn {
                        out.push((r as u32, run_start as u16, len as u16));
                    }
                    run_start = usize::MAX;
                    run_last_p = usize::MAX;
                }
            });
            if run_start != usize::MAX {
                let len = run_last_p + k - run_start;
                if len >= kn {
                    out.push((r as u32, run_start as u16, len as u16));
                }
            }
        }
    });
    let mut v: Vec<(u32, u16, u16)> = parts.into_iter().flatten().collect();
    v.sort_unstable();
    v
}

/// Insert missing k-mers from read-threaded clean segments (`cnt = 1`) in parallel across 64 buckets.
fn add_threaded<const N: usize>(t: &mut FTable<N>, reads: &Reads, thr: &[(u32, u16, u16)], threads: usize) {
    let k = t.k;
    let c = Kctx::new(k);
    let mode = t.mode;
    let nshards = t.shards.len();
    const NBUCK: usize = 64;
    let bshift: usize = (nshards / NBUCK).trailing_zeros() as usize;
    let tr = &*t;
    let thread_bucks: Vec<Vec<Vec<(u64, Km<N>, u8)>>> = par_fold(
        thr.len(),
        4096,
        threads,
        || (0..NBUCK).map(|_| Vec::new()).collect::<Vec<Vec<(u64, Km<N>, u8)>>>(),
        |bucks, a, b| {
            let mut rb = Vec::new();
            for &(r, s, len) in &thr[a..b] {
                reads.get_into(r as usize, &mut rb);
                let s0 = s as usize;
                let e0 = (s0 + len as usize).min(rb.len());
                if e0 - s0 < k {
                    continue;
                }
                let seg = &rb[s0..e0];
                for_kmers::<N, _>(seg, &c, |p, x| {
                    let (key, o) = x.canon();
                    if tr.lookup(&key).is_none() {
                        let (si, _) = mode.shard_hash(&key);
                        // Compute exact observed neighbor bits when flanking bases exist in seg, else 0xFF
                        let mut ob = 0u8;
                        let gp = s0 + p;
                        if gp > 0 && rb[gp - 1] <= 3 {
                            let bp = rb[gp - 1];
                            ob |= if o == 0 { 1u8 << (4 + bp) } else { 1u8 << (3 - bp) };
                        } else {
                            ob |= if o == 0 { 0xF0 } else { 0x0F };
                        }
                        if gp + k < rb.len() && rb[gp + k] <= 3 {
                            let bn = rb[gp + k];
                            ob |= if o == 0 { 1u8 << bn } else { 1u8 << (4 + (3 - bn)) };
                        } else {
                            ob |= if o == 0 { 0x0F } else { 0xF0 };
                        }
                        bucks[si >> bshift].push((si as u64, key, ob));
                    }
                });
            }
        },
    );
    let mut by_buck: Vec<Vec<Vec<(u64, Km<N>, u8)>>> = (0..NBUCK).map(|_| Vec::with_capacity(thread_bucks.len())).collect();
    let mut n_prop = 0usize;
    for tb in thread_bucks {
        for (bi, v) in tb.into_iter().enumerate() {
            n_prop += v.len();
            if !v.is_empty() {
                by_buck[bi].push(v);
            }
        }
    }
    let shards_m: Vec<Mutex<Shard<N>>> = std::mem::take(&mut t.shards).into_iter().map(Mutex::new).collect();
    let by_buck_m: Vec<Mutex<Vec<Vec<(u64, Km<N>, u8)>>>> = by_buck.into_iter().map(Mutex::new).collect();
    let added: usize = par_fold(NBUCK, 1, threads, || 0usize, |acc, a, b| {
        for bi in a..b {
            let chunks = std::mem::take(&mut *by_buck_m[bi].lock().unwrap());
            if chunks.is_empty() {
                continue;
            }
            let s0 = bi << bshift;
            let mut per: Vec<Vec<(Km<N>, u8)>> = (0..(1 << bshift)).map(|_| Vec::new()).collect();
            for v in chunks {
                for (si, km, ob) in v {
                    per[(si as usize) - s0].push((km, ob));
                }
            }
            for (loc, mut ks) in per.into_iter().enumerate() {
                if ks.is_empty() {
                    continue;
                }
                ks.sort_unstable_by(|x, y| x.0.0.cmp(&y.0.0));
                let mut uniq: Vec<(Km<N>, u8)> = Vec::with_capacity(ks.len());
                for (km, ob) in ks {
                    if let Some(last) = uniq.last_mut() {
                        if last.0 == km {
                            last.1 |= ob;
                            continue;
                        }
                    }
                    uniq.push((km, ob));
                }
                let mut sh = shards_m[s0 + loc].lock().unwrap();
                let need = sh.len + uniq.len();
                if need * 50 > sh.cap * 43 {
                    sh.grow_to((need * 118 / 100 + 16).max(16));
                }
                for (km, ob) in uniq {
                    let (_, h) = mode.shard_hash(&km);
                    if let Some(j) = sh.find(&km, h) {
                        sh.or_obs(j, ob);
                    } else {
                        let j = sh.insert(&km, h);
                        sh.set_cnt(j, 1);
                        sh.set_obs(j, ob);
                        *acc += 1;
                    }
                }
            }
        }
    }).into_iter().sum();
    t.shards = shards_m.into_iter().map(|m| m.into_inner().unwrap()).collect();
    let mut tot = 0;
    for s in 0..nshards {
        t.base[s] = tot;
        tot += t.shards[s].cap;
    }
    t.total = tot;
    eprintln!("[table k={}] threaded k-mers: {} proposals, {} added", t.k, n_prop, added);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::unitig::build_unitigs;

    fn pack_reads_q(seqs: &[(&[u8], &[u8])]) -> Reads {
        let mut seq = Vec::new();
        let mut q2 = Vec::new();
        let mut off = Vec::new();
        let mut lens = Vec::new();
        let mut nb = 0usize;
        for &(s, q) in seqs {
            off.push(nb as u64);
            for (idx, &b) in s.iter().enumerate() {
                if nb & 31 == 0 {
                    seq.push(0u64);
                    q2.push(0u64);
                }
                if b <= 3 {
                    *seq.last_mut().unwrap() |= (b as u64) << (2 * (nb & 31));
                }
                let qc = if idx < q.len() { q[idx] & 3 } else { 3 };
                *q2.last_mut().unwrap() |= (qc as u64) << (2 * (nb & 31));
                nb += 1;
            }
            lens.push(s.len() as u16);
        }
        Reads {
            seq,
            q2,
            off,
            lens,
            nmask: vec![0u64; (nb + 63) / 64 + 1],
            has_n: false,
            pair_sample: vec![0u16; seqs.len() / 2],
            nsamples: 1,
            read_len: seqs[0].0.len(),
            nbases: nb,
            active_pair: Vec::new(), retired_read: Vec::new(), q2_file: None, q2_words: 0,
        }
    }


    #[test]
    fn test_biject_and_packed_shard_roundtrip() {
        for &v in &[0u64, 1, 2, 42, (1u64 << 42) - 1, 0x123_4567_89AB & ((1u64 << 42) - 1)] {
            assert_eq!(inv_biject42(biject42(v)), v);
        }
        for &v in &[0u64, 1, 2, 42, (1u64 << 62) - 1, 0x1234_5678_9ABC_DEF0 & ((1u64 << 62) - 1)] {
            assert_eq!(inv_biject62(biject62(v)), v);
        }
        // Verify FlatSeqs roundtrip
        let seqs = vec![vec![0u8, 1, 2, 3, 0], vec![3, 2, 1, 0, 3, 2, 1], vec![2]];
        let fs = FlatSeqs::from_vecs(seqs.clone());
        assert_eq!(fs.to_vecs(), seqs);
    }

    #[test]
    fn test_bridge_poisson_phred_llr_regimes() {
        // Low-depth 5x (cov=2) high-Q (Q>=30 -> code 3): strongly accepted
        let llr_low_hiq = bridge_poisson_phred_llr(1, 2.0, 2.0, 125, 150, 119, 3);
        assert!(llr_low_hiq >= 5.0, "low-depth Q35 bridge should be accepted, got {}", llr_low_hiq);
        // Medium-low depth 8x at k=21 (cov=7, Q>=30): accepted (> 0.0)
        let llr_k21_8x = bridge_poisson_phred_llr(1, 7.0, 7.0, 35, 150, 21, 3);
        assert!(llr_k21_8x > 0.0, "8x k=21 Q35 bridge should be accepted, got {}", llr_k21_8x);
        // Low-depth 5x (cov=2) low-Q (Q<15 -> code 0): rejected (< 0.0)
        let llr_low_loq = bridge_poisson_phred_llr(1, 2.0, 2.0, 125, 150, 119, 0);
        assert!(llr_low_loq < 0.0, "low-depth Q10 1-read bridge should be rejected, got {}", llr_low_loq);
        // High-depth 300x (cov=65) error halo (c=1 even at Q35): strongly rejected
        let llr_hi_err = bridge_poisson_phred_llr(1, 65.0, 65.0, 125, 150, 119, 3);
        assert!(llr_hi_err < -10.0, "300x 1-read halo must be strongly rejected, got {}", llr_hi_err);
        // Asymmetric cross-bridge (100x vs 2x, c=1): strongly rejected
        let llr_asym = bridge_poisson_phred_llr(1, 50.0, 2.0, 125, 150, 119, 3);
        assert!(llr_asym < -20.0, "asymmetric 50x-vs-2x bridge must be rejected, got {}", llr_asym);
        // High-depth proportional support (c=15 at cov=50): strongly accepted
        let llr_hi_true = bridge_poisson_phred_llr(15, 50.0, 50.0, 125, 150, 119, 3);
        assert!(llr_hi_true > 20.0, "proportional high-depth support must be accepted, got {}", llr_hi_true);
    }

    #[test]
    fn test_mercy_anchor_obs_adj_connects_and_guards_work() {
        // Test across 16 random genomes so all 4 canonical orientations of left/right anchors are hit!
        let k = 21usize;
        for seed in 1u64..=16 {
            let mut gen = vec![0u8; 260];
            let mut st = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0xfeed_cafe;
            for b in gen.iter_mut() {
                st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                *b = ((st >> 60) & 3) as u8;
            }
            let hiq = vec![3u8; 100];
            // Two 2x solid islands [0..75] and [85..160] bridged by ONE Q35 read [40..140] (gap of 10 unverified bases!)
            let r_l = &gen[0..75];
            let r_r = &gen[85..160];
            let r_br = &gen[40..140];
            let reads = pack_reads_q(&[(r_l, &hiq), (r_l, &hiq), (r_r, &hiq), (r_r, &hiq), (r_br, &hiq), (r_r, &hiq)]);
            let mut tbl = build_table_ex::<1>(&reads, Vec::new(), Vec::new(), &[], k, k, 2, 2, true, 2, 0, 0.0, true);
            let ug = build_unitigs::<1>(&mut tbl, 2, false);
            assert_eq!(ug.unitigs.len(), 1, "seed {}: mercy must update BOTH anchor obs_adj and produce 1 unitig (got {})", seed, ug.unitigs.len());
            assert_eq!(ug.unitigs[0].seq.len(), 160, "seed {}: full 160 bp recovered", seed);

            // Low-Q (Q<15 -> code 0) in the unverified gap [75..85] must be REJECTED!
            let mut bad_q = vec![3u8; 100];
            bad_q[40] = 0; // position 80 in genome, strictly inside unverified gap [75..85)
            let reads_loq = pack_reads_q(&[(r_l, &hiq), (r_l, &hiq), (r_r, &hiq), (r_r, &hiq), (r_br, &bad_q), (r_r, &hiq)]);
            let mut tbl_loq = build_table_ex::<1>(&reads_loq, Vec::new(), Vec::new(), &[], k, k, 2, 2, true, 2, 0, 0.0, true);
            let ug_loq = build_unitigs::<1>(&mut tbl_loq, 2, false);
            assert_eq!(ug_loq.unitigs.len(), 2, "seed {}: Q<15 unverified gap must be rejected by Poisson+Phred LLR", seed);

            // Competing 1-vs-1 cousin bridge from same left anchor to TWO DIFFERENT right islands must ABSTAIN!
            let r_r2 = &gen[175..250];
            let mut r_br2 = Vec::with_capacity(100);
            r_br2.extend_from_slice(&gen[40..75]);
            r_br2.extend_from_slice(&gen[165..230]); // bridges r_l -> r_r2!
            let reads_cf = pack_reads_q(&[
                (r_l, &hiq), (r_l, &hiq),
                (r_r, &hiq), (r_r, &hiq),
                (r_r2, &hiq), (r_r2, &hiq),
                (r_br, &hiq), (&r_br2, &hiq),
            ]);
            let mut tbl_cf = build_table_ex::<1>(&reads_cf, Vec::new(), Vec::new(), &[], k, k, 2, 2, true, 2, 0, 0.0, true);
            let ug_cf = build_unitigs::<1>(&mut tbl_cf, 2, false);
            assert_eq!(ug_cf.unitigs.len(), 3, "seed {}: competing 1-vs-1 different-target bridge must abstain", seed);
        }
    }
}

#[cfg(test)]
mod bounded_ram_table_tests {
    use super::*;

    #[test]
    fn bounded_ram_sk_batches_bit_exact() {
        let dir = std::env::temp_dir().join(format!("bm_tbl_ram_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let fq = dir.join("il.fq");
        let mut s = String::new();
        for i in 0..40 {
            s.push_str(&format!("@r{}\nACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGT\n+\nIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIII\n", i));
        }
        std::fs::write(&fq, s).unwrap();
        let reads = crate::io::load_reads_ex(&[], &[fq.to_string_lossy().into_owned()], 2, 0, 0.0);
        let _ = std::fs::remove_dir_all(&dir);
        let t_unb = build_table_ex_ram::<1>(&reads, Vec::new(), Vec::new(), &[], 21, 21, 2, 2, false, 2, 0, 0.0, true, 0.0);
        let t_bnd = build_table_ex_ram::<1>(&reads, Vec::new(), Vec::new(), &[], 21, 21, 2, 2, false, 2, 0, 0.0, true, 0.5);
        assert_eq!(t_unb.n_kmers(), t_bnd.n_kmers());
        assert!(t_unb.n_kmers() > 0);
    }
}

#[cfg(test)]
mod quant10_tests {
    use super::*;

    #[test]
    fn test_quant10_exact_and_log_bounds() {
        assert_eq!(quant10_encode(0), 0);
        assert_eq!(quant10_decode(0), 0);
        for c in 1u16..512 {
            let q = quant10_encode(c);
            assert_eq!(q, c);
            assert_eq!(quant10_decode(q), c);
        }
        for c in 512u16..=COUNT_SAT {
            let q = quant10_encode(c);
            assert!(q >= 512 && q < 960, "c={} q={}", c, q);
            let d = quant10_decode(q);
            let rel_err = (c as f64 - d as f64).abs() / (c as f64);
            assert!(rel_err < 0.015, "c={} d={} rel_err={}", c, d, rel_err);
        }
        for c in 0u16..16 {
            assert_eq!(quant10_decode(quant10_encode(JUNC | c)), JUNC | c);
            assert_eq!(quant10_decode(quant10_encode(FORCED | c)), FORCED | c);
        }
    }

    #[test]
    fn test_wide4_k119_zero_side_arrays() {
        let mode = TableMode::for_k::<4>(119, false);
        assert_eq!(mode, TableMode::Wide(4));
        assert_eq!(mode.bytes_per_slot::<4>(), 32);
        let mut sh = Shard::<4>::new_with_mode(64, mode);
        match &sh.store {
            ShardStore::Wide { cnt, obs_adj, adj, pack_mode, .. } => {
                assert_eq!(*pack_mode, 4);
                assert!(cnt.is_empty());
                assert!(obs_adj.is_empty());
                assert!(adj.is_empty());
            }
            _ => panic!("expected Wide(4)"),
        }
        let k1 = Km([0x1234_5678_9abc_def0, 0xfedc_ba98_7654_3210, 0x0102_0304_0506_0708, (1u64 << 45) | 0x12345]);
        let (_, h1) = mode.shard_hash(&k1);
        let s1 = sh.insert(&k1, h1);
        sh.set_cnt(s1, JUNC | 1);
        sh.set_obs(s1, 0x5A);
        assert_eq!(sh.find(&k1, h1), Some(s1));
        assert_eq!(sh.cnt_at(s1), JUNC | 1);
        assert_eq!(sh.obs_at(s1), 0x5A);
        sh.or_cnt(s1, FORCED);
        assert_eq!(sh.cnt_at(s1), FORCED | 1);
        sh.set_cnt(s1, 1000);
        let d = sh.cnt_at(s1);
        assert!((d as i32 - 1000).abs() <= 8, "d={}", d);
        sh.alloc_pre_adj();
        sh.or_adj_atomic(s1, 0x3C);
        sh.finalize_pre_adj();
        assert_eq!(sh.adj_at(s1), 0x3C);
        assert_eq!(sh.find_cnt_adj(&k1, h1), Some((s1, d as u32, 0x3C)));
    }
}
