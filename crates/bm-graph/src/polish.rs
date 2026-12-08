// Read-majority polishing of final contigs: sparse unique 31-mer anchors, ungapped placement of each
// read, per-base A/C/G/T votes, substitution where the read majority disagrees, and clipping of contig
// ends that no placed read supports (unsupported tip overhangs).
use crate::io::{par_fold, Reads};
use crate::kmer::{Kctx, Km};
use crate::peel::FastU64Map;
use crate::table::for_kmers;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::Mutex;

const K: usize = 31;
const STEP: usize = 8;
const MULTI: u64 = !0u64;
const P_SHARDS: usize = 64;

pub struct PolishStats {
    pub placed: usize,
    pub subs: usize,
    pub trimmed_bp: usize,
    pub trimmed_ends: usize,
    pub left_trim: Vec<usize>,
}

pub fn polish(contigs: &mut Vec<(String, Vec<u8>)>, reads: &Reads, threads: usize, max_trim: usize) -> PolishStats {
    let c = Kctx::new(K);
    // Parallel 64-shard FastU64Map + 4 MB L2-resident Bloom pre-filter (zero SipHash, all diagonals probed!)
    let parts: Vec<Vec<Vec<(u64, u64)>>> = par_fold(
        contigs.len(),
        256,
        threads,
        || (0..P_SHARDS).map(|_| Vec::new()).collect::<Vec<_>>(),
        |shs, a, b| {
            for ci in a..b {
                for_kmers::<1, _>(&contigs[ci].1, &c, |p, x| {
                    if (p & (STEP - 1)) != 0 {
                        return;
                    }
                    let (key, o) = x.canon();
                    let h = key.hash();
                    let sh = ((h >> 58) as usize) & (P_SHARDS - 1);
                    shs[sh].push((key.0[0], ((ci as u64) << 33) | ((p as u64) << 1) | o as u64));
                });
            }
        },
    );
    let mut by_sh: Vec<Vec<Vec<(u64, u64)>>> = (0..P_SHARDS).map(|_| Vec::new()).collect();
    for tb in parts {
        for (si, v) in tb.into_iter().enumerate() {
            if !v.is_empty() {
                by_sh[si].push(v);
            }
        }
    }
    let total_anchors: usize = by_sh.iter().map(|v| v.iter().map(|x| x.len()).sum::<usize>()).sum();
    let nblk: usize = (total_anchors.saturating_mul(16) / 512).next_power_of_two().clamp(1024, 4_194_304);
    let use_bf = total_anchors.saturating_mul(10) <= nblk.saturating_mul(512);
    let blk_mask = nblk - 1;
    let bf_at: Vec<AtomicU64> = if use_bf {
        (0..nblk * 8).map(|_| AtomicU64::new(0)).collect()
    } else {
        Vec::new()
    };
    let by_sh_m: Vec<Mutex<Vec<Vec<(u64, u64)>>>> = by_sh.into_iter().map(Mutex::new).collect();
    let maps_m: Vec<Mutex<Option<FastU64Map>>> = (0..P_SHARDS).map(|_| Mutex::new(None)).collect();
    par_fold(P_SHARDS, 1, threads, || (), |_, a, b| {
        for si in a..b {
            let chunks = std::mem::take(&mut *by_sh_m[si].lock().unwrap());
            let cap: usize = chunks.iter().map(|v| v.len()).sum();
            let mut m = FastU64Map::with_capacity(cap.max(16));
            for v in chunks {
                for (k, val) in v {
                    if use_bf {
                        let h = Km::<1>([k]).hash();
                        let blk = ((h as usize) & blk_mask) << 3;
                        unsafe {
                            bf_at.get_unchecked(blk + (((h >> 23) as usize) & 7)).fetch_or(1u64 << ((h >> 26) & 63), Relaxed);
                            bf_at.get_unchecked(blk + (((h >> 32) as usize) & 7)).fetch_or(1u64 << ((h >> 35) & 63), Relaxed);
                            bf_at.get_unchecked(blk + (((h >> 41) as usize) & 7)).fetch_or(1u64 << ((h >> 44) & 63), Relaxed);
                        }
                    }
                    m.insert_unique(k, val);
                }
            }
            *maps_m[si].lock().unwrap() = Some(m);
        }
    });
    let bf: Vec<u64> = unsafe {
        let mut v = std::mem::ManuallyDrop::new(bf_at);
        Vec::from_raw_parts(v.as_mut_ptr() as *mut u64, v.len(), v.capacity())
    };
    let sh_maps: Vec<FastU64Map> = maps_m.into_iter().map(|m| m.into_inner().unwrap().unwrap()).collect();
    // full multiplicity check: a k-mer may occur at a non-indexed position elsewhere; tolerated (rare)
    let offs: Vec<usize> = {
        let mut o = vec![0usize; contigs.len() + 1];
        for (i, ct) in contigs.iter().enumerate() {
            o[i + 1] = o[i] + ct.1.len();
        }
        o
    };
    let votes: Vec<AtomicU64> = (0..offs[contigs.len()]).map(|_| AtomicU64::new(0)).collect();
    let n = reads.n();
    let placed: usize = par_fold(n, 4096, threads, || 0usize, |pl, a, b| {
        let mut hits: Vec<(u32, i64, u8)> = Vec::with_capacity(64);
        let mut rb: Vec<u8> = Vec::with_capacity(512);
        let mut rc_buf: Vec<u8> = Vec::with_capacity(512);
        for r in a..b {
            reads.get_into(r, &mut rb);
            let s: &[u8] = &rb;
            hits.clear();
            // 16-way software-prefetched Bloom probe ring (100% bit-exact, hides 32 MB Bloom DRAM latency!)
            const PF_D: usize = 16;
            let mut ring: [(u64, u64, u32, u8); PF_D] = [(0, 0, 0, 0); PF_D];
            let mut r_cnt = 0usize;
            let mut probe_one = |k0: u64, h: u64, p: usize, o: u8| {
                if use_bf {
                    let blk = ((h as usize) & blk_mask) << 3;
                    let w1 = unsafe { *bf.get_unchecked(blk + (((h >> 23) as usize) & 7)) };
                    if (w1 & (1u64 << ((h >> 26) & 63))) == 0 { return; }
                    let w2 = unsafe { *bf.get_unchecked(blk + (((h >> 32) as usize) & 7)) };
                    if (w2 & (1u64 << ((h >> 35) & 63))) == 0 { return; }
                    let w3 = unsafe { *bf.get_unchecked(blk + (((h >> 41) as usize) & 7)) };
                    if (w3 & (1u64 << ((h >> 44) & 63))) == 0 { return; }
                }
                let sh = ((h >> 58) as usize) & (P_SHARDS - 1);
                if let Some(v) = sh_maps[sh].get(k0) {
                    if v == MULTI {
                        return;
                    }
                    let ci = (v >> 33) as u32;
                    let cp = ((v >> 1) & 0xffff_ffff) as i64;
                    let oc = (v & 1) as u8;
                    let fwd = o == oc;
                    let diag = if fwd { cp - p as i64 } else { cp + (p + K) as i64 };
                    hits.push((ci, diag, fwd as u8));
                }
            };
            for_kmers::<1, _>(s, &c, |p, x| {
                let (key, o) = x.canon();
                let h = key.hash();
                if use_bf {
                    let pblk = ((h as usize) & blk_mask) << 3;
                    #[cfg(target_arch = "aarch64")]
                    unsafe {
                        let ptr = bf.as_ptr().add(pblk);
                        std::arch::asm!("prfm pldl1keep, [{p}]", p = in(reg) ptr, options(nostack, readonly, preserves_flags));
                    }
                    #[cfg(target_arch = "x86_64")]
                    unsafe {
                        let ptr = bf.as_ptr().add(pblk) as *const i8;
                        std::arch::x86_64::_mm_prefetch(ptr, std::arch::x86_64::_MM_HINT_T0);
                    }
                }
                let slot = r_cnt & (PF_D - 1);
                if r_cnt >= PF_D {
                    let (ok0, oh, op, oo) = ring[slot];
                    probe_one(ok0, oh, op as usize, oo);
                }
                ring[slot] = (key.0[0], h, p as u32, o);
                r_cnt += 1;
            });
            let rem = r_cnt.min(PF_D);
            let start = r_cnt - rem;
            for idx in start..r_cnt {
                let (ok0, oh, op, oo) = ring[idx & (PF_D - 1)];
                probe_one(ok0, oh, op as usize, oo);
            }
            if hits.is_empty() {
                continue;
            }
            if hits.len() > 1 {
                hits.sort_unstable();
            }
            let (mut best, mut bc, mut i) = (hits[0], 0usize, 0usize);
            while i < hits.len() {
                let mut j = i + 1;
                while j < hits.len() && hits[j] == hits[i] {
                    j += 1;
                }
                if j - i > bc {
                    bc = j - i;
                    best = hits[i];
                }
                i = j;
            }
            let (ci, diag, fwd) = best;
            let ctg = &contigs[ci as usize].1;
            let rs: &[u8] = if fwd == 1 {
                s
            } else {
                rc_buf.clear();
                rc_buf.reserve(s.len());
                for &bb in s.iter().rev() {
                    rc_buf.push(if bb < 4 { 3 - bb } else { 4 });
                }
                &rc_buf
            };
            let start = if fwd == 1 { diag } else { diag - s.len() as i64 };
            let q_lo = (-start).max(0) as usize;
            let q_hi = ((ctg.len() as i64 - start).min(rs.len() as i64)).max(0) as usize;
            if q_hi <= q_lo {
                continue;
            }
            let c_lo = (start + q_lo as i64) as usize;
            let span = q_hi - q_lo;
            let r_sl = &rs[q_lo..q_hi];
            let c_sl = &ctg[c_lo..c_lo + span];
            let (mut mm, mut ov) = (0usize, 0usize);
            let mut p = 0usize;
            #[cfg(target_arch = "aarch64")]
            unsafe {
                use std::arch::aarch64::*;
                let v3 = vdupq_n_u8(3);
                let v1 = vdupq_n_u8(1);
                while p + 16 <= span {
                    let vr = vld1q_u8(r_sl.as_ptr().add(p));
                    let vc = vld1q_u8(c_sl.as_ptr().add(p));
                    let le3 = vcleq_u8(vr, v3);
                    let neq = vmvnq_u8(vceqq_u8(vr, vc));
                    ov += vaddvq_u8(vandq_u8(le3, v1)) as usize;
                    mm += vaddvq_u8(vandq_u8(vandq_u8(le3, neq), v1)) as usize;
                    p += 16;
                }
            }
            #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
            unsafe {
                use std::arch::x86_64::*;
                let vfc = _mm256_set1_epi8(0xFCu8 as i8);
                let vzero = _mm256_setzero_si256();
                while p + 32 <= span {
                    let vr = _mm256_loadu_si256(r_sl.as_ptr().add(p) as *const __m256i);
                    let vc = _mm256_loadu_si256(c_sl.as_ptr().add(p) as *const __m256i);
                    let le3 = _mm256_cmpeq_epi8(_mm256_and_si256(vr, vfc), vzero);
                    let eq = _mm256_cmpeq_epi8(vr, vc);
                    let le3_m = _mm256_movemask_epi8(le3) as u32;
                    let eq_m = _mm256_movemask_epi8(eq) as u32;
                    ov += le3_m.count_ones() as usize;
                    mm += (le3_m & !eq_m).count_ones() as usize;
                    p += 32;
                }
            }
            #[cfg(target_arch = "x86_64")]
            unsafe {
                use std::arch::x86_64::*;
                let vfc = _mm_set1_epi8(0xFCu8 as i8);
                let vzero = _mm_setzero_si128();
                while p + 16 <= span {
                    let vr = _mm_loadu_si128(r_sl.as_ptr().add(p) as *const __m128i);
                    let vc = _mm_loadu_si128(c_sl.as_ptr().add(p) as *const __m128i);
                    let le3 = _mm_cmpeq_epi8(_mm_and_si128(vr, vfc), vzero);
                    let eq = _mm_cmpeq_epi8(vr, vc);
                    let le3_m = _mm_movemask_epi8(le3) as u32;
                    let eq_m = _mm_movemask_epi8(eq) as u32;
                    ov += le3_m.count_ones() as usize;
                    mm += (le3_m & !eq_m).count_ones() as usize;
                    p += 16;
                }
            }
            while p < span {
                let b = unsafe { *r_sl.get_unchecked(p) };
                if b <= 3 {
                    ov += 1;
                    if unsafe { *c_sl.get_unchecked(p) } != b {
                        mm += 1;
                    }
                }
                p += 1;
            }
            if ov < 40 || mm * 100 > ov * 6 {
                continue;
            }
            *pl += 1;
            let base = offs[ci as usize] + c_lo;
            for idx in 0..span {
                let b = unsafe { *r_sl.get_unchecked(idx) };
                if b <= 3 {
                    let cell = unsafe { votes.get_unchecked(base + idx) };
                    let cur = cell.load(Relaxed);
                    if (cur >> (16 * b as u64)) & 0xffff < 0xfff0 {
                        cell.fetch_add(1u64 << (16 * b as u64), Relaxed);
                    }
                }
            }
        }
    })
    .into_iter()
    .sum();
    let mut st = PolishStats { placed, subs: 0, trimmed_bp: 0, trimmed_ends: 0, left_trim: vec![0usize; contigs.len()] };
    for (ci, ct) in contigs.iter_mut().enumerate() {
        let seq = &mut ct.1;
        let base = offs[ci];
        let cnt = |p: usize| -> [u32; 4] {
            let v = votes[base + p].load(Relaxed);
            [(v & 0xffff) as u32, ((v >> 16) & 0xffff) as u32, ((v >> 32) & 0xffff) as u32, ((v >> 48) & 0xffff) as u32]
        };
        for p in 0..seq.len() {
            let v = cnt(p);
            let tot: u32 = v.iter().sum();
            if tot < 3 {
                continue;
            }
            let (mut bb, mut bv) = (0usize, 0u32);
            for x in 0..4 {
                if v[x] > bv {
                    bv = v[x];
                    bb = x;
                }
            }
            let cur = seq[p] as usize;
            if cur < 4 && bb != cur && bv * 10 >= tot * 7 && v[cur] * 5 <= tot {
                seq[p] = bb as u8;
                st.subs += 1;
            }
        }
        // end clipping: clip through the innermost position within max_trim of an end where placed reads
        // actively disagree with the contig base (>= 2 votes, current base < 50%)
        let bad = |p: usize, s: &Vec<u8>| -> bool {
            let v = cnt(p);
            let tot: u32 = v.iter().sum();
            let cur = s[p] as usize;
            tot >= 2 && (cur > 3 || v[cur] * 2 < tot)
        };
        let l = seq.len();
        let w = max_trim.min(l / 4);
        let left = (0..w).filter(|&p| bad(p, seq)).max().map(|p| p + 1).unwrap_or(0);
        let right = (l - w..l).filter(|&p| bad(p, seq)).min().unwrap_or(l);
        if (left > 0 || right < l) && right > left + 100 {
            st.trimmed_bp += left + (l - right);
            st.trimmed_ends += (left > 0) as usize + (right < l) as usize;
            st.left_trim[ci] = left;
            *seq = seq[left..right].to_vec();
        }
    }
    st
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_polish_all_diagonals_and_sister_strains() {
        let mut s1 = vec![0u8; 400];
        let mut st: u64 = 0xfeed_face_1234_5678;
        for b in s1.iter_mut() {
            st = st.wrapping_mul(6364136223846793005).wrapping_add(1);
            *b = ((st >> 60) & 3) as u8;
        }
        let mut s2 = s1.clone();
        for &pos in &[80usize, 200, 320] {
            s2[pos] = (s2[pos] + 1) & 3;
        }
        let mut seq = Vec::new();
        let mut off = Vec::new();
        let mut lens = Vec::new();
        let mut nb = 0usize;
        for src in [&s1, &s2] {
            for &start in &[0usize, 1, 2, 3, 4, 5, 6, 7, 120, 123, 245, 250] {
                for _ in 0..3 {
                    let r = &src[start..start + 150];
                    off.push(nb as u64);
                    for &b in r {
                        if nb & 31 == 0 { seq.push(0u64); }
                        *seq.last_mut().unwrap() |= (b as u64) << (2 * (nb & 31));
                        nb += 1;
                    }
                    lens.push(r.len() as u16);
                }
            }
        }
        let nreads = lens.len();
        let reads = Reads {
            seq, q2: Vec::new(),
            off,
            lens,
            nmask: vec![0u64; (nb + 63) / 64 + 1],
            has_n: false,
            pair_sample: vec![0u16; nreads / 2],
            nsamples: 1,
            read_len: 150,
            nbases: nb,
            active_pair: Vec::new(), retired_read: Vec::new(), q2_file: None, q2_words: 0,
        };
        let mut contigs = vec![("s1".to_string(), s1.clone()), ("s2".to_string(), s2.clone())];
        let st_p = polish(&mut contigs, &reads, 2, 300);
        assert_eq!(contigs[0].1, s1, "polish must preserve s1 ends and SNPs");
        assert_eq!(contigs[1].1, s2, "polish must preserve sister strain s2 ends and SNPs");
        assert_eq!(st_p.trimmed_ends, 0, "polish must not trim fully supported contig ends");
        assert!(st_p.placed >= nreads * 9 / 10, "all diagonals should place reads");
    }
}
