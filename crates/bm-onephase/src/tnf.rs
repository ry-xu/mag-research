//! Ultra-fast multi-core 136-canonical tetranucleotide (TNF) & GC counter,
//! split-half window TNF, and parallel Hellinger sphere (`sp_u`) preparation.
//!
//! Zero `owner` array allocation (saves >10 GB on 4.2M-unitig `shimokita`),
//! 100% deterministic across any thread count, bit-exact match with
//! `opus_onephase.features.tnf_counts` / `gc_stats` and `engine._window_tnf`.

use std::thread;

/// Build the exact 256 -> 136 canonical 4-mer map matching `features._canon_tnf_map()`.
/// Lexicographically smaller of 4-mer code and its reverse complement, assigned IDs in
/// ascending order of first encounter for `code in 0..256`.
pub const CANON_TNF: [u8; 256] = {
    let mut table = [0u8; 256];
    let mut seen = [255u8; 256];
    let mut next_id = 0u8;
    let mut code = 0usize;
    while code < 256 {
        let b0 = (code >> 6) & 3;
        let b1 = (code >> 4) & 3;
        let b2 = (code >> 2) & 3;
        let b3 = code & 3;
        let rc = ((3 - b3) << 6) | ((3 - b2) << 4) | ((3 - b1) << 2) | (3 - b0);
        let c = if code < rc { code } else { rc };
        if seen[c] == 255 {
            seen[c] = next_id;
            next_id += 1;
        }
        table[code] = seen[c];
        code += 1;
    }
    table
};

/// ASCII -> 2-bit DNA code (A=0, C=1, G=2, T=3, other=4).
pub const BASE_LUT: [u8; 256] = {
    let mut lut = [4u8; 256];
    lut[b'A' as usize] = 0;
    lut[b'a' as usize] = 0;
    lut[b'C' as usize] = 1;
    lut[b'c' as usize] = 1;
    lut[b'G' as usize] = 2;
    lut[b'g' as usize] = 2;
    lut[b'T' as usize] = 3;
    lut[b't' as usize] = 3;
    lut
};

/// Resolve effective thread count (clamped to `[1, available_parallelism]`).
/// When `threads <= 0`, honors `BM_ONEPHASE_THREADS` env var if set.
#[inline]
pub fn resolve_threads(threads: i32) -> usize {
    let avail = thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .max(1);
    if threads <= 0 {
        if let Ok(s) = std::env::var("BM_ONEPHASE_THREADS") {
            if let Ok(v) = s.trim().parse::<usize>() {
                if v >= 1 {
                    return v.min(avail);
                }
            }
        }
        avail
    } else {
        (threads as usize).clamp(1, avail)
    }
}

/// Count 136 canonical tetranucleotides + GC fraction + ACGT count for every unitig `u in 0..n`.
///
/// Exact match with `features.tnf_counts` and `features.gc_stats`.
pub fn tnf_gc_counts_par(
    seq_buf: &[u8],
    seq_off: &[i64],
    out_tnf: &mut [u32],
    out_gc: &mut [f32],
    out_acgt: &mut [u32],
    threads: i32,
) {
    let n = out_gc.len();
    if n == 0 {
        return;
    }
    debug_assert_eq!(seq_off.len(), n + 1);
    debug_assert_eq!(out_tnf.len(), n * 136);
    debug_assert_eq!(out_acgt.len(), n);

    let nt = resolve_threads(threads).min(n.max(1));
    if nt <= 1 || n < 512 {
        tnf_gc_range(seq_buf, seq_off, 0, out_tnf, out_gc, out_acgt);
        return;
    }

    // Balance work by total sequence bytes across threads for near-perfect scaling even
    // when a few giant contigs dominate byte count.
    let total_bp = seq_off[n].max(0) as usize;
    let mut splits = Vec::with_capacity(nt + 1);
    splits.push(0usize);
    if total_bp == 0 {
        let step = (n + nt - 1) / nt;
        for t in 1..nt {
            splits.push((t * step).min(n));
        }
    } else {
        let mut u = 0usize;
        for t in 1..nt {
            let target = (total_bp * t) / nt;
            while u < n && (seq_off[u] as usize) < target {
                u += 1;
            }
            splits.push(u);
        }
    }
    splits.push(n);

    thread::scope(|s| {
        let mut tnf_rem = out_tnf;
        let mut gc_rem = out_gc;
        let mut acgt_rem = out_acgt;
        for t in 0..nt {
            let u0 = splits[t];
            let u1 = splits[t + 1];
            let cnt = u1 - u0;
            let (tnf_chunk, tnf_next) = tnf_rem.split_at_mut(cnt * 136);
            let (gc_chunk, gc_next) = gc_rem.split_at_mut(cnt);
            let (acgt_chunk, acgt_next) = acgt_rem.split_at_mut(cnt);
            tnf_rem = tnf_next;
            gc_rem = gc_next;
            acgt_rem = acgt_next;
            if cnt == 0 {
                continue;
            }
            s.spawn(move || {
                tnf_gc_range(seq_buf, seq_off, u0, tnf_chunk, gc_chunk, acgt_chunk);
            });
        }
    });
}

#[inline(never)]
fn tnf_gc_range(
    seq_buf: &[u8],
    seq_off: &[i64],
    u0: usize,
    out_tnf: &mut [u32],
    out_gc: &mut [f32],
    out_acgt: &mut [u32],
) {
    let lut = &BASE_LUT;
    let canon = &CANON_TNF;
    let cnt = out_gc.len();
    for local_i in 0..cnt {
        let u = u0 + local_i;
        let s0 = seq_off[u] as usize;
        let s1 = seq_off[u + 1] as usize;
        let row = &mut out_tnf[local_i * 136..(local_i + 1) * 136];
        row.fill(0);
        let bytes = &seq_buf[s0..s1];

        let mut acgt = 0u32;
        let mut gc = 0u32;
        let mut kmer = 0usize;
        let mut valid_run = 0usize;

        for &b in bytes {
            let c = unsafe { *lut.get_unchecked(b as usize) };
            if c < 4 {
                acgt += 1;
                if c == 1 || c == 2 {
                    gc += 1;
                }
                kmer = ((kmer << 2) | (c as usize)) & 0xFF;
                valid_run += 1;
                if valid_run >= 4 {
                    let cid = unsafe { *canon.get_unchecked(kmer) } as usize;
                    unsafe {
                        *row.get_unchecked_mut(cid) += 1;
                    }
                }
            } else {
                valid_run = 0;
                kmer = 0;
            }
        }
        out_acgt[local_i] = acgt;
        let denom = if acgt > 0 { acgt } else { 1 } as f64;
        out_gc[local_i] = (gc as f64 / denom) as f32;
    }
}

/// Exact drop-in replacement for `engine._window_tnf(seq_buf, starts, ends, lut, canon)`.
pub fn window_tnf(seq_buf: &[u8], starts: &[i64], ends: &[i64], out: &mut [f64]) {
    let nw = starts.len();
    debug_assert_eq!(ends.len(), nw);
    debug_assert_eq!(out.len(), nw * 136);
    out.fill(0.0);
    let lut = &BASE_LUT;
    let canon = &CANON_TNF;

    for i in 0..nw {
        let s0 = starts[i].max(0) as usize;
        let s1 = (ends[i].max(0) as usize).min(seq_buf.len());
        if s1 < s0 + 4 {
            continue;
        }
        let row = &mut out[i * 136..(i + 1) * 136];
        let mut kmer = 0usize;
        let mut valid_run = 0usize;
        for &b in &seq_buf[s0..s1] {
            let c = unsafe { *lut.get_unchecked(b as usize) };
            if c < 4 {
                kmer = ((kmer << 2) | (c as usize)) & 0xFF;
                valid_run += 1;
                if valid_run >= 4 {
                    let cid = unsafe { *canon.get_unchecked(kmer) } as usize;
                    unsafe {
                        *row.get_unchecked_mut(cid) += 1.0;
                    }
                }
            } else {
                valid_run = 0;
                kmer = 0;
            }
        }
    }
}

/// Parallel computation of `tnf_n[n] (f64)`, `pglob[136] (f64)`, and `sp_u[n, 136] (f32)`
/// directly from compact `tnf_u32[n, 136]` (eliminating 4.58 GB `f64` TNF expansion!).
pub fn prepare_sp_u_par(
    tnf_u32: &[u32],
    n: usize,
    a0: f64,
    out_tnf_n: &mut [f64],
    out_pglob: &mut [f64; 136],
    out_sp_u: &mut [f32],
    threads: i32,
) {
    if n == 0 {
        for j in 0..136 {
            out_pglob[j] = 1.0 / 136.0;
        }
        return;
    }
    debug_assert_eq!(tnf_u32.len(), n * 136);
    debug_assert_eq!(out_tnf_n.len(), n);
    debug_assert_eq!(out_sp_u.len(), n * 136);

    let nt = resolve_threads(threads).min(n.max(1));
    let chunk = (n + nt - 1) / nt;

    // Pass 1: per-row sums `tnf_n` and column sums for `pglob` (deterministic reduction order).
    let mut partial_col = vec![[0u64; 136]; nt];
    thread::scope(|s| {
        let mut tn_rem = &mut *out_tnf_n;
        for (t, col_acc) in partial_col.iter_mut().enumerate() {
            let u0 = (t * chunk).min(n);
            let u1 = ((t + 1) * chunk).min(n);
            let cnt = u1 - u0;
            let (tn_chunk, tn_next) = tn_rem.split_at_mut(cnt);
            tn_rem = tn_next;
            if cnt == 0 {
                continue;
            }
            let tnf_slice = &tnf_u32[u0 * 136..u1 * 136];
            s.spawn(move || {
                for i in 0..cnt {
                    let row = &tnf_slice[i * 136..(i + 1) * 136];
                    let mut rs = 0u64;
                    for j in 0..136 {
                        let v = row[j] as u64;
                        rs += v;
                        col_acc[j] += v;
                    }
                    tn_chunk[i] = rs as f64;
                }
            });
        }
    });

    let mut tot = 0.0f64;
    for j in 0..136 {
        let mut s_col = 0u64;
        for t in 0..nt {
            s_col += partial_col[t][j];
        }
        let v = (s_col as f64) + 1.0;
        out_pglob[j] = v;
        tot += v;
    }
    // `pglob /= pglob.sum()` and `pu = (tnf + a0 * pglob) / (tnf_n + a0)` divide (no reciprocal multiply), as in
    // engine.prepare's Python path: bit-identical pglob / sp_u. (Integer column sums, so `tot` is exact either way.)
    let mut a0_pglob = [0.0f64; 136];
    for j in 0..136 {
        out_pglob[j] /= tot;
        a0_pglob[j] = a0 * out_pglob[j];
    }

    // Pass 2: parallel `sp_u[u, j] = sqrt((tnf[u, j] + a0 * pglob[j]) / (tnf_n[u] + a0)) as f32`.
    let a0_pglob_ref = &a0_pglob;
    let tnf_n_ref: &[f64] = out_tnf_n;
    thread::scope(|s| {
        let mut sp_rem = out_sp_u;
        for t in 0..nt {
            let u0 = (t * chunk).min(n);
            let u1 = ((t + 1) * chunk).min(n);
            let cnt = u1 - u0;
            let (sp_chunk, sp_next) = sp_rem.split_at_mut(cnt * 136);
            sp_rem = sp_next;
            if cnt == 0 {
                continue;
            }
            let tnf_slice = &tnf_u32[u0 * 136..u1 * 136];
            let tn_slice = &tnf_n_ref[u0..u1];
            s.spawn(move || {
                for i in 0..cnt {
                    let den = tn_slice[i] + a0;
                    let row = &tnf_slice[i * 136..(i + 1) * 136];
                    let dst = &mut sp_chunk[i * 136..(i + 1) * 136];
                    for j in 0..136 {
                        let p = ((row[j] as f64) + a0_pglob_ref[j]) / den;
                        dst[j] = p.max(0.0).sqrt() as f32;
                    }
                }
            });
        }
    });
}
