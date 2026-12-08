// Unitig extraction (v6.0):
//   - Non-last stages: 1-bit `visited` bitmap (~80 MB) instead of 8-byte `info` (~5.3 GB) -> saves 5+ GB RAM!
//   - Last stage: compact 4-byte `AtomicU32` `info` ((uid << 1) | ou) instead of 8-byte `AtomicU64` -> halves info RAM!
//   - Zero binary_search in walk (carries k-mer count directly from shard lookup)
//   - Pure-std parallel sort (`par_sort_by`) for canonical deterministic unitig ordering
use crate::io::{par_fold, par_sort_by};
use crate::kmer::{Kctx, Km, Okm};
use crate::table::FTable;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::Relaxed};
use std::time::Instant;

pub struct Unitig {
    pub seq: Vec<u8>,
    pub sum: u64,
    pub nk: u32,
}

pub struct UGraph {
    pub unitigs: Vec<Unitig>,
    /// Populated ONLY when `need_info == true` (last k-stage): per k-mer table slot `(uid << 1) | orient`, or `UNSET`.
    pub info: Vec<AtomicU32>,
}

pub const UNSET: u32 = u32::MAX;

/// Lexicographically smallest cyclic rotation index of s (Booth's algorithm, O(n)).
pub(crate) fn least_rotation(s: &[u8]) -> usize {
    let n = s.len();
    if n <= 1 {
        return 0;
    }
    let mut f = vec![usize::MAX; 2 * n];
    let mut k = 0usize;
    for j in 1..2 * n {
        let sj = s[j % n];
        let mut i = f[j - k - 1];
        while i != usize::MAX && sj != s[(k + i + 1) % n] {
            if sj < s[(k + i + 1) % n] {
                k = j - i - 1;
            }
            i = f[i];
        }
        if sj != s[(k + i.wrapping_add(1)) % n] {
            if sj < s[k % n] {
                k = j;
            }
            f[j - k] = usize::MAX;
        } else {
            f[j - k] = i.wrapping_add(1);
        }
    }
    k % n
}

/// true iff revcomp(s) is lexicographically strictly before s
pub(crate) fn rc_less(s: &[u8]) -> bool {
    let n = s.len();
    for i in 0..n {
        let r = 3 - s[n - 1 - i];
        if r != s[i] {
            return r < s[i];
        }
    }
    false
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

pub struct Ctx<'a, const N: usize> {
    pub t: &'a FTable<N>,
    pub c: Kctx,
}

impl<'a, const N: usize> Ctx<'a, N> {
    #[inline(always)]
    pub fn outs_ab(&self, ab: u8, o: u8) -> u8 {
        out_bits(ab, o)
    }
    /// unique continuation to the right: Some((next_okm, gid, orient, base, count, next_adj))
    #[inline(always)]
    fn right_ab(&self, x: &Okm<N>, g: usize, o: u8, ab: u8) -> Option<(Okm<N>, usize, u8, u8, u32, u8)> {
        let ob = self.outs_ab(ab, o);
        if ob.count_ones() != 1 {
            return None;
        }
        let b = ob.trailing_zeros() as u8;
        let y = x.next(b, &self.c);
        let (ky, oy) = y.canon();
        let (gy, cnt, ab_y) = self.t.lookup_gid_cnt_adj(&ky)?;
        if gy == g || in_deg(ab_y, oy) != 1 {
            return None;
        }
        Some((y, gy, oy, b, cnt, ab_y))
    }
}

#[inline(always)]
fn set_bit(bits: &[AtomicU64], g: usize) {
    unsafe { bits.get_unchecked(g >> 6) }.fetch_or(1u64 << (g & 63), Relaxed);
}
#[inline(always)]
fn get_bit(bits: &[AtomicU64], g: usize) -> bool {
    (unsafe { bits.get_unchecked(g >> 6) }.load(Relaxed) & (1u64 << (g & 63))) != 0
}
#[inline(always)]
fn test_and_set(bits: &[AtomicU64], g: usize) -> bool {
    let m = 1u64 << (g & 63);
    (unsafe { bits.get_unchecked(g >> 6) }.fetch_or(m, Relaxed) & m) != 0
}

pub fn build_unitigs<const N: usize>(t: &mut FTable<N>, threads: usize, need_info: bool) -> UGraph {
    let t0 = Instant::now();
    let k = t.k;
    // Phase A: reuse pre-computed symmetric adjacency from mercy (zero copy!), or compute in-place.
    if !t.has_pre_adj() {
        t.compute_pre_adj(threads);
    }
    t.finalize_pre_adj();
    let total = t.total;
    let nsh = t.shards.len();
    let t_adj = t0.elapsed().as_secs_f64();

    let t = &*t;
    let ctx = Ctx { t, c: Kctx::new(k) };
    let info: Vec<AtomicU32> = if need_info {
        (0..total).map(|_| AtomicU32::new(UNSET)).collect()
    } else {
        Vec::new()
    };
    let visited: Vec<AtomicU64> = if !need_info {
        (0..(total + 63) / 64).map(|_| AtomicU64::new(0)).collect()
    } else {
        Vec::new()
    };
    let next_uid = AtomicU32::new(0);

    let walk = |start: Okm<N>, gs: usize, os: u8, start_cnt: u32, start_ab: u8, kms: &mut Vec<(usize, u8)>, seq: &mut Vec<u8>| -> u64 {
        kms.clear();
        seq.clear();
        for i in 0..k {
            seq.push(start.f.base(i, &ctx.c));
        }
        kms.push((gs, os));
        let mut sum = start_cnt as u64;
        let mut next_step = ctx.right_ab(&start, gs, os, start_ab);
        while let Some((y, gy, oy, b, cnt, ab_y)) = next_step {
            if gy == gs {
                break;
            }
            seq.push(b);
            kms.push((gy, oy));
            sum += cnt as u64;
            if kms.len() > 200_000_000 {
                break;
            }
            next_step = ctx.right_ab(&y, gy, oy, ab_y);
        }
        sum
    };

    // Mark candidate unitig endpoints (all k-mers with in!=1 || out!=1 AND their immediate neighbors)
    let is_end: Vec<AtomicU64> = (0..(total + 63) / 64).map(|_| AtomicU64::new(0)).collect();
    par_fold(nsh, 8, threads, || (), |_, a, b| {
        for s in a..b {
            let sh = &t.shards[s];
            let gbase = t.base[s];
            sh.for_each_occupied(s, |i, key| {
                let g = gbase + i;
                let ab = sh.adj_at(i);
                let od = (ab & 15).count_ones();
                let id = (ab >> 4).count_ones();
                if od == 1 && id == 1 {
                    return;
                }
                set_bit(&is_end, g);
                let x = Okm::from_key(&key, 0, &ctx.c);
                let mut om = ab & 15;
                while om != 0 {
                    let bb = om.trailing_zeros() as u8;
                    om &= om - 1;
                    if let Some(gy) = t.lookup(&x.next(bb, &ctx.c).canon().0) {
                        set_bit(&is_end, gy);
                    }
                }
                let mut im = ab >> 4;
                while im != 0 {
                    let bb = im.trailing_zeros() as u8;
                    im &= im - 1;
                    if let Some(gp) = t.lookup(&x.prev(bb, &ctx.c).canon().0) {
                        set_bit(&is_end, gp);
                    }
                }
            });
        }
    });

    // Canonical single-walk lock bitmap: eliminates ~90% of duplicate opposite-end walks!
    #[inline(always)]
    fn pf_read<T>(ptr: *const T) {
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

    struct WalkLane<const M: usize> {
        active: bool,
        gs: usize,
        g: usize,
        sum: u64,
        kms: Vec<(usize, u8)>,
        seq: Vec<u8>,
        next_y: Okm<M>,
        next_ky: Km<M>,
        next_oy: u8,
        next_s: usize,
        next_hy: u64,
        next_b: u8,
        has_next: bool,
    }

    let done_end: Vec<AtomicU64> = (0..(total + 63) / 64).map(|_| AtomicU64::new(0)).collect();
    let parts: Vec<Vec<(u32, Unitig)>> = par_fold(nsh, 4, threads, Vec::new, |out, a, b| {
        const W: usize = 8;
        let mut lanes: Vec<WalkLane<N>> = (0..W)
            .map(|_| WalkLane {
                active: false,
                gs: 0,
                g: 0,
                sum: 0,
                kms: Vec::with_capacity(256),
                seq: Vec::with_capacity(512),
                next_y: Okm::new(),
                next_ky: Km::empty(),
                next_oy: 0,
                next_s: 0,
                next_hy: 0,
                next_b: 0,
                has_next: false,
            })
            .collect();
        let mut n_active = 0usize;

        let finalize_lane = |lane: &mut WalkLane<N>, out: &mut Vec<(u32, Unitig)>| {
            lane.active = false;
            let gl = lane.kms.last().unwrap().0;
            if lane.gs == gl && lane.kms.len() > 1 {
                return;
            }
            let lo = lane.gs.min(gl);
            let hi = lane.gs.max(gl);
            if test_and_set(&done_end, lo) {
                return;
            }
            if hi != lo {
                set_bit(&done_end, hi);
            }
            let uid = next_uid.fetch_add(1, Relaxed);
            if need_info {
                for &(gg, oo) in &lane.kms {
                    info[gg].store((uid << 1) | oo as u32, Relaxed);
                }
            } else {
                for &(gg, _) in &lane.kms {
                    set_bit(&visited, gg);
                }
            }
            let nk = lane.kms.len() as u32;
            out.push((uid, Unitig { seq: lane.seq.clone(), sum: lane.sum, nk }));
        };

        let prep_next = |lane: &mut WalkLane<N>, y: &Okm<N>, oy: u8, ab_y: u8| {
            let ob = ctx.outs_ab(ab_y, oy);
            if ob.count_ones() == 1 && lane.kms.len() <= 200_000_000 {
                let nb = ob.trailing_zeros() as u8;
                let ny = y.next(nb, &ctx.c);
                let (ky, noy) = ny.canon();
                let (ns, hy) = t.shard_hash(&ky);
                lane.next_y = ny;
                lane.next_ky = ky;
                lane.next_oy = noy;
                lane.next_s = ns;
                lane.next_hy = hy;
                lane.next_b = nb;
                lane.has_next = true;
            } else {
                lane.has_next = false;
            }
        };

        let step_all = |lanes: &mut [WalkLane<N>], n_active: &mut usize, out: &mut Vec<(u32, Unitig)>| {
            // 1) Issue software prefetches for all active lanes in parallel (8x MLP!)
            for lane in lanes.iter() {
                if lane.active && lane.has_next {
                    let sh = unsafe { t.shards.get_unchecked(lane.next_s) };
                    sh.prefetch(lane.next_hy);
                }
            }
            // 2) Advance each active lane (all shard slots are now in L1/L2 cache!)
            for lane in lanes.iter_mut() {
                if !lane.active {
                    continue;
                }
                if !lane.has_next {
                    finalize_lane(lane, out);
                    *n_active -= 1;
                    continue;
                }
                let s = lane.next_s;
                let sh = unsafe { t.shards.get_unchecked(s) };
                if let Some(slot) = sh.find(&lane.next_ky, lane.next_hy) {
                    let gy = unsafe { *t.base.get_unchecked(s) } + slot;
                    let ab_y = sh.adj_at(slot);
                    if gy != lane.g && gy != lane.gs && in_deg(ab_y, lane.next_oy) == 1 {
                        let cnt = (sh.cnt_at(slot) & crate::table::COUNT_MASK) as u32;
                        lane.seq.push(lane.next_b);
                        lane.kms.push((gy, lane.next_oy));
                        lane.sum += cnt as u64;
                        lane.g = gy;
                        let y_cur = lane.next_y;
                        let oy_cur = lane.next_oy;
                        prep_next(lane, &y_cur, oy_cur, ab_y);
                        continue;
                    }
                }
                // Walk terminated
                finalize_lane(lane, out);
                *n_active -= 1;
            }
        };

        for s in a..b {
            let sh = &t.shards[s];
            let gbase = t.base[s];
            sh.for_each_occupied(s, |i, key| {
                let g = gbase + i;
                if !get_bit(&is_end, g) || get_bit(&done_end, g) {
                    return;
                }
                let ab0 = sh.adj_at(i);
                let x0 = Okm::from_key(&key, 0, &ctx.c);
                let step0 = ctx.right_ab(&x0, g, 0, ab0);
                let x1 = x0.flip();
                let step1 = ctx.right_ab(&x1, g, 1, ab0);
                if step0.is_some() && step1.is_some() {
                    return; // internal
                }
                let (sx, so, first) = if step0.is_some() {
                    (x0, 0u8, step0)
                } else if step1.is_some() {
                    (x1, 1u8, step1)
                } else {
                    (x0, 0u8, None)
                };
                let c0 = (sh.cnt_at(i) & crate::table::COUNT_MASK) as u32;
                if first.is_none() {
                    if test_and_set(&done_end, g) {
                        return;
                    }
                    let uid = next_uid.fetch_add(1, Relaxed);
                    if need_info {
                        info[g].store((uid << 1) | so as u32, Relaxed);
                    } else {
                        set_bit(&visited, g);
                    }
                    let mut sseq = Vec::with_capacity(k);
                    for p in 0..k {
                        sseq.push(sx.f.base(p, &ctx.c));
                    }
                    out.push((uid, Unitig { seq: sseq, sum: c0 as u64, nk: 1 }));
                    return;
                }
                while n_active == W {
                    step_all(&mut lanes, &mut n_active, out);
                }
                let li = lanes.iter().position(|l| !l.active).unwrap();
                let lane = &mut lanes[li];
                lane.active = true;
                lane.gs = g;
                lane.seq.clear();
                for p in 0..k {
                    lane.seq.push(sx.f.base(p, &ctx.c));
                }
                lane.kms.clear();
                lane.kms.push((g, so));
                lane.sum = c0 as u64;
                let (y1, gy1, oy1, b1, c1, ab1) = first.unwrap();
                if gy1 == g {
                    lane.g = g;
                    lane.has_next = false;
                } else {
                    lane.seq.push(b1);
                    lane.kms.push((gy1, oy1));
                    lane.sum += c1 as u64;
                    lane.g = gy1;
                    prep_next(lane, &y1, oy1, ab1);
                }
                n_active += 1;
            });
        }
        while n_active > 0 {
            step_all(&mut lanes, &mut n_active, out);
        }
    });
    let mut unitigs: Vec<Option<Unitig>> = (0..next_uid.load(Relaxed)).map(|_| None).collect();
    for p in parts {
        for (u, x) in p {
            unitigs[u as usize] = Some(x);
        }
    }
    drop(is_end);
    drop(done_end);
    let mut unitigs: Vec<Unitig> = unitigs.into_iter().map(|x| x.unwrap()).collect();
    let t_walk = t0.elapsed().as_secs_f64();

    // Phase C: isolated cycles (every k-mer internal)
    let n_lin = unitigs.len();
    let mut ncyc = 0;
    let mut kms = Vec::new();
    let mut seq = Vec::new();
    for s in 0..nsh {
        let sh = &t.shards[s];
        let gbase = t.base[s];
        sh.for_each_occupied(s, |i, key| {
            let g = gbase + i;
            let seen = if need_info {
                info[g].load(Relaxed) != UNSET
            } else {
                get_bit(&visited, g)
            };
            if seen {
                return;
            }
            let x0 = Okm::from_key(&key, 0, &ctx.c);
            let c0 = (sh.cnt_at(i) & crate::table::COUNT_MASK) as u32;
            let ab0 = sh.adj_at(i);
            let sum = walk(x0, g, 0, c0, ab0, &mut kms, &mut seq);
            let uid = unitigs.len() as u32;
            if need_info {
                for &(gg, oo) in &kms {
                    info[gg].store((uid << 1) | oo as u32, Relaxed);
                }
            } else {
                for &(gg, _) in &kms {
                    set_bit(&visited, gg);
                }
            }
            unitigs.push(Unitig { seq: seq.clone(), sum, nk: kms.len() as u32 });
            ncyc += 1;
        });
    }
    drop(visited);
    let t_cyc = t0.elapsed().as_secs_f64();

    // Canonical deterministic orientation & numbering (parallel!)
    let nu = unitigs.len();
    let mut flip = vec![false; nu];
    // Parallel flip check + in-place reverse-complement for linear unitigs [0..n_lin)
    if n_lin > 0 {
        let chunk = (n_lin / (threads * 4).max(1)).max(4096);
        let u_ptr = unitigs.as_mut_ptr() as usize;
        let f_ptr = flip.as_mut_ptr() as usize;
        par_fold(n_lin, chunk, threads, || (), |_, a, b| {
            let us = unsafe { std::slice::from_raw_parts_mut(u_ptr as *mut Unitig, nu) };
            let fs = unsafe { std::slice::from_raw_parts_mut(f_ptr as *mut bool, nu) };
            for u in a..b {
                if rc_less(&us[u].seq) {
                    fs[u] = true;
                    let s = &mut us[u].seq;
                    s.reverse();
                    for x in s.iter_mut() {
                        *x = 3 - *x;
                    }
                }
            }
        });
    }
    for u in n_lin..nu {
        let n = unitigs[u].nk as usize;
        let fw: Vec<u8> = unitigs[u].seq[..n].to_vec();
        let rcs: Vec<u8> = unitigs[u].seq.iter().rev().map(|&b| 3 - b).collect();
        let rv: Vec<u8> = rcs[..n].to_vec();
        let (rf, rr) = (least_rotation(&fw), least_rotation(&rv));
        let rotf = || fw[rf..].iter().chain(fw[..rf].iter());
        let rotr = || rv[rr..].iter().chain(rv[..rr].iter());
        let use_rc = rotr().lt(rotf());
        flip[u] = use_rc;
        let (cyc, r) = if use_rc { (&rv, rr) } else { (&fw, rf) };
        let mut seq: Vec<u8> = cyc[r..].iter().chain(cyc[..r].iter()).copied().collect();
        let head: Vec<u8> = seq[..(k - 1).min(seq.len())].to_vec();
        for i in 0..k - 1 {
            seq.push(head[i % head.len()]);
        }
        unitigs[u].seq = seq;
    }

    let mut order: Vec<u32> = (0..nu as u32).collect();
    par_sort_by(&mut order, threads, &|&a, &b| {
        unitigs[a as usize].seq.cmp(&unitigs[b as usize].seq).then(a.cmp(&b))
    });
    if need_info {
        let mut newid = vec![0u32; nu];
        for (i, &o) in order.iter().enumerate() {
            newid[o as usize] = i as u32;
        }
        par_fold(total, 1 << 16, threads, || (), |_, a, b| {
            for g in a..b {
                let v = info[g].load(Relaxed);
                if v == UNSET {
                    continue;
                }
                let u = (v >> 1) as usize;
                let o = (v & 1) ^ (flip[u] as u32);
                info[g].store((newid[u] << 1) | o, Relaxed);
            }
        });
    }
    let mut slots: Vec<Option<Unitig>> = unitigs.into_iter().map(Some).collect();
    let unitigs: Vec<Unitig> = order.iter().map(|&o| slots[o as usize].take().unwrap()).collect();
    let t_sort = t0.elapsed().as_secs_f64();
    eprintln!(
        "[unitigs k={}] {} unitigs ({} cycles) [adj={:.1}s walk={:.1}s cyc={:.1}s sort={:.1}s]",
        k, unitigs.len(), ncyc, t_adj, t_walk - t_adj, t_cyc - t_walk, t_sort - t_cyc
    );
    UGraph { unitigs, info }
}
