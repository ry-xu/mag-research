//! Core cache-friendly flat-array Rust solver (`OnePhaseSolver`) for `opus_onephase`.
//!
//! Bit-exact mathematical parity (`<1e-10` on all energy terms) with `opus_onephase/engine.py`,
//! delivering 15x-30x+ speedup via:
//!   1. Persistent `SolverCtx` state (zero multi-GB reallocations across 100+ merge rounds).
//!   2. Lazy read-only cavity evaluation in `fine_sweep` (zero writes & zero 2nd `sqrt` pass
//!      on the 95-99.9% of unitigs whose membership does not change).
//!   3. `O(1)` incrementally tracked per-polymer INLOOP SCG stats (`has_mk`, `mk_d0`, `mk_nbac`, `mk_nar`).
//!   4. Exact incremental polymer folding in `_apply_merges` (milliseconds instead of 10s+ on 4.2M graphs).
//!   5. Apple Silicon `Accelerate` `cblas_sgemm` (AMX) + multi-core tiled `_knn_candidates`.
//!   6. Multi-core fused zero-temporary `_graph_merge_cands`, `_pair_terms`, and `completion_round`.

use std::thread;

use crate::tnf::resolve_threads;

#[cfg(target_os = "macos")]
#[link(name = "Accelerate", kind = "framework")]
extern "C" {
    fn cblas_sgemm(
        order: i32,
        trans_a: i32,
        trans_b: i32,
        m: i32,
        n: i32,
        k: i32,
        alpha: f32,
        a: *const f32,
        lda: i32,
        b: *const f32,
        ldb: i32,
        beta: f32,
        c: *mut f32,
        ldc: i32,
    );
}

/// C-ABI parameter struct mirroring `opus_onephase.engine.Params` + calibrated constants from `NodeData`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct SolverParams {
    pub alpha: f64,
    pub sys_depth: f64,
    pub tnf_a0: f64,
    pub h_c0: f64,
    pub h_c1: f64,
    pub h_liso: f64,
    pub h_floor: f64,
    pub h_between: f64,
    pub h_k: f64,
    pub h_island_cap: f64,
    pub h_iso_cap: f64,
    pub beta0: f64,
    pub beta1: f64,
    pub beta_max: f64,
    pub depth_neff_cap: f64,
    pub c2_pen: f64,
    pub pair_pen: f64,
    pub pair_through_tol: f64,
    pub emb_c0: f64,
    pub emb_c1: f64,
    pub emb_between: f64,
    pub emb_floor: f64,
    pub emb_k: f64,
    pub gamma1: f64,
    pub gamma: f64,
    pub scg_slack: f64,
    pub kappa: f64,
    pub knn_tau: f64,
    pub max_genome_bp: f64,
    pub max_genome_bp_euk: f64,
    pub eta_fork: f64,
    pub kfrac: f64,
    pub min_merge_bp: f64,
    pub cmp_min_host_bp: f64,
    pub cmp_min_guest_bp: f64,
    pub cmp_seq_max: f64,
    pub cmp_host_max_dup: f64,
    pub copy_min_host_bp: f64,
    pub copy_max_guest_frac: f64,
    pub copy_max_guest_bp: f64,
    pub max_cand: i32,
    pub knn: i32,
    pub cmp_em_iters: i32,
    pub copy_max: i32,
    pub emb_active: i32,
    pub threads: i32,
    pub rank1_enabled: i32,
    pub s1_knn_seq_guard: i32,
}

// ----------------------------------------------------------------------------------------------
// Exact inline math primitives (bit-exact with engine.py)
// ----------------------------------------------------------------------------------------------

#[inline(always)]
pub fn nb2_dev(y: f64, mu_in: f64, r: f64) -> f64 {
    let mu = if mu_in < 1e-12 { 1e-12 } else { mu_in };
    if y <= 0.0 {
        return r * (mu / r).ln_1p();
    }
    let yr = y + r;
    let mut t1 = r * (y - mu) / (mu * yr);
    let mut t2 = (mu - y) / yr;
    if t1 <= -0.999_999_999 {
        t1 = -0.999_999_999;
    }
    if t2 <= -0.999_999_999 {
        t2 = -0.999_999_999;
    }
    let v = y * t1.ln_1p() + r * t2.ln_1p();
    if v > 0.0 {
        v
    } else {
        0.0
    }
}

#[inline(always)]
pub fn vh(n_val: f64, a0: f64, c0: f64, c1: f64, liso: f64, h_floor: f64) -> f64 {
    (0.5 * c0) / (n_val + a0) + (0.5 * c1) / (1.0 + n_val / liso) + 0.5 * h_floor
}

#[inline(always)]
pub fn smin2(a: f64, b: f64) -> f64 {
    if a <= b {
        let d = a - b;
        a - if d > -50.0 { d.exp().ln_1p() } else { 0.0 }
    } else {
        let d = b - a;
        b - if d > -50.0 { d.exp().ln_1p() } else { 0.0 }
    }
}

/// `engine._smin2_arr` (vectorised, used by `_pair_terms`): `lo - log1p(exp(clip(lo - hi, -50, 0)))`.
/// Differs from `smin2` (the Numba scalar form) only below the -50 clip, where it still subtracts exp(-50).
#[inline(always)]
pub fn smin2_np(a: f64, b: f64) -> f64 {
    let lo = a.min(b);
    let hi = a.max(b);
    lo - (lo - hi).clamp(-50.0, 0.0).exp().ln_1p()
}

#[inline(always)]
pub fn scg_pot(d: f64, gamma1: f64, gamma: f64) -> f64 {
    if d <= 0.0 {
        0.0
    } else if d <= 1.0 {
        gamma1 * d
    } else {
        gamma1 + gamma * (d - 1.0)
    }
}

/// `engine._seq_node_cost`'s Numba loop `dot += float(a[j]) * float(b[j])` over float32 arrays: Numba's `float()`
/// keeps a float32 a float32, so each product is rounded to f32 and then added to the f64 accumulator, sequentially
/// (checked bit-exact against Numba 0.68.1).  Exact f64 products differ by ~1e-8 in the cost and flip exact ties.
#[inline(always)]
fn dot_f32_to_f64(a: &[f32], b: &[f32]) -> f64 {
    debug_assert_eq!(a.len(), b.len());
    let mut sum = 0.0f64;
    for i in 0..a.len() {
        unsafe {
            sum += (*a.get_unchecked(i) * *b.get_unchecked(i)) as f64;
        }
    }
    sum
}

// The two NumPy ports below (pairwise_sum and the float32 introselect) follow NumPy source code,
// Copyright (c) 2005-2025, NumPy Developers, BSD-3-Clause; see THIRD_PARTY_NOTICES.md at the repository root.
macro_rules! np_pairwise_sum {
    ($name:ident, $t:ty) => {
        /// NumPy's reduction order for `ndarray.sum(axis=-1)` over a contiguous row (`pairwise_sum` in
        /// numpy/_core/src/umath/loops_utils.h.src: blocks of <= 128 summed with 8 interleaved accumulators,
        /// longer runs split in two at a multiple of 8), accumulated in the array's own type. `f(i)` yields term i.
        #[inline(always)]
        fn $name<F: Fn(usize) -> $t>(lo: usize, n: usize, f: &F) -> $t {
            if n < 8 {
                let mut res: $t = -0.0;
                for i in 0..n {
                    res += f(lo + i);
                }
                res
            } else if n <= 128 {
                let mut r: [$t; 8] = [0.0; 8];
                for j in 0..8 {
                    r[j] = f(lo + j);
                }
                let end = n - n % 8;
                let mut i = 8;
                while i < end {
                    for j in 0..8 {
                        r[j] += f(lo + i + j);
                    }
                    i += 8;
                }
                let mut res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
                while i < n {
                    res += f(lo + i);
                    i += 1;
                }
                res
            } else {
                let mut n2 = n / 2;
                n2 -= n2 % 8;
                $name(lo, n2, f) + $name(lo + n2, n - n2, f)
            }
        }
    };
}
np_pairwise_sum!(np_sum_f32, f32);
np_pairwise_sum!(np_sum_f64, f64);

/// `(A * B).sum(1).astype(float64)` for float32 rows (`_pair_terms` SPg / Zh dots): f32 products, NumPy f32 sum.
#[inline(always)]
pub(crate) fn np_dot_f32_rows(a: &[f32], b: &[f32]) -> f64 {
    debug_assert_eq!(a.len(), b.len());
    np_sum_f32(0, a.len(), &|j| unsafe { *a.get_unchecked(j) * *b.get_unchecked(j) }) as f64
}

/// `np.maximum(M - thr, 0.0).sum(1)` for one float64 marker row.
#[inline(always)]
fn np_dup_sum(row: &[f64], thr: f64) -> f64 {
    np_sum_f64(0, row.len(), &|k| (row[k] - thr).max(0.0))
}

// ---- NumPy's float32 argpartition (numpy/_core/src/npysort/selection.cpp v2.4.6, `introselect_<float_tag, true>`;
// aarch64 has no SIMD argselect dispatch, so this generic path is what `np.argpartition` runs on Apple silicon).  Only used
// where the k smallest are not a unique set (a tie straddles the kth boundary), so ties break exactly as in NumPy.
#[inline(always)]
fn np_flt(a: f32, b: f32) -> bool {
    a < b || (b != b && a == a) // FLOAT_LT: NaNs sort last
}

#[inline(always)]
fn np_msb(mut n: usize) -> i64 {
    let mut d = 0i64;
    while n > 1 {
        n >>= 1;
        d += 1;
    }
    d
}

fn np_median3_swap(v: &[f32], ts: &mut [i64], low: usize, mid: usize, high: usize) {
    if np_flt(v[ts[high] as usize], v[ts[mid] as usize]) {
        ts.swap(high, mid);
    }
    if np_flt(v[ts[high] as usize], v[ts[low] as usize]) {
        ts.swap(high, low);
    }
    if np_flt(v[ts[low] as usize], v[ts[mid] as usize]) {
        ts.swap(low, mid);
    }
    ts.swap(mid, low + 1);
}

fn np_median5(v: &[f32], ts: &mut [i64]) -> usize {
    let f = |ts: &[i64], i: usize| v[ts[i] as usize];
    if np_flt(f(ts, 1), f(ts, 0)) {
        ts.swap(1, 0);
    }
    if np_flt(f(ts, 4), f(ts, 3)) {
        ts.swap(4, 3);
    }
    if np_flt(f(ts, 3), f(ts, 0)) {
        ts.swap(3, 0);
    }
    if np_flt(f(ts, 4), f(ts, 1)) {
        ts.swap(4, 1);
    }
    if np_flt(f(ts, 2), f(ts, 1)) {
        ts.swap(2, 1);
    }
    if np_flt(f(ts, 3), f(ts, 2)) {
        if np_flt(f(ts, 3), f(ts, 1)) {
            1
        } else {
            3
        }
    } else {
        2
    }
}

fn np_unguarded_partition(v: &[f32], ts: &mut [i64], pivot: f32, ll: &mut usize, hh: &mut usize) {
    loop {
        loop {
            *ll += 1;
            if !np_flt(v[ts[*ll] as usize], pivot) {
                break;
            }
        }
        loop {
            *hh -= 1;
            if !np_flt(pivot, v[ts[*hh] as usize]) {
                break;
            }
        }
        if *hh < *ll {
            break;
        }
        ts.swap(*ll, *hh);
    }
}

fn np_median_of_median5(v: &[f32], ts: &mut [i64], num: usize) -> usize {
    let nmed = num / 5;
    let mut subleft = 0usize;
    for i in 0..nmed {
        let m = np_median5(v, &mut ts[subleft..]);
        ts.swap(subleft + m, i);
        subleft += 5;
    }
    if nmed > 2 {
        np_arg_introselect(v, &mut ts[..nmed], nmed / 2);
    }
    nmed / 2
}

fn np_dumb_select(v: &[f32], ts: &mut [i64], num: usize, kth: usize) {
    for i in 0..=kth {
        let mut minidx = i;
        let mut minval = v[ts[i] as usize];
        for k in (i + 1)..num {
            if np_flt(v[ts[k] as usize], minval) {
                minidx = k;
                minval = v[ts[k] as usize];
            }
        }
        ts.swap(i, minidx);
    }
}

/// `np.argpartition(v, kth)` on one float32 row: permutes `ts` (indices into `v`, initially 0..n) in place exactly as
/// NumPy's introselect does (single kth, no pivot stack), so `ts[..kth]` is NumPy's selection, ties included.
fn np_arg_introselect(v: &[f32], ts: &mut [i64], kth: usize) {
    let num = ts.len();
    if num == 0 {
        return;
    }
    let mut low = 0usize;
    let mut high = num - 1;
    if kth < low + 3 {
        np_dumb_select(v, &mut ts[low..], high - low + 1, kth - low);
        return;
    } else if kth == num - 1 {
        let mut maxidx = low;
        let mut maxval = v[ts[low] as usize];
        for k in (low + 1)..num {
            if !np_flt(v[ts[k] as usize], maxval) {
                maxidx = k;
                maxval = v[ts[k] as usize];
            }
        }
        ts.swap(kth, maxidx);
        return;
    }
    let mut depth_limit = np_msb(num) * 2;
    while low + 1 < high {
        let mut ll = low + 1;
        let mut hh = high;
        if depth_limit > 0 || hh - ll < 5 {
            let mid = low + (high - low) / 2;
            np_median3_swap(v, ts, low, mid, high);
        } else {
            let mid = ll + np_median_of_median5(v, &mut ts[ll..hh], hh - ll);
            ts.swap(mid, low);
            ll -= 1;
            hh += 1;
        }
        depth_limit -= 1;
        let pivot = v[ts[low] as usize];
        np_unguarded_partition(v, ts, pivot, &mut ll, &mut hh);
        ts.swap(low, hh);
        if hh >= kth {
            high = hh - 1;
        }
        if hh <= kth {
            low = ll;
        }
    }
    if high == low + 1 && np_flt(v[ts[high] as usize], v[ts[low] as usize]) {
        ts.swap(high, low);
    }
}

/// `np_arg_introselect` for the parity-debug ABI (`bm_debug_argpartition_f32`).
pub fn np_arg_introselect_pub(v: &[f32], ts: &mut [i64], kth: usize) {
    np_arg_introselect(v, ts, kth)
}

/// Indices (into the row) NumPy's `np.argpartition(row, kth)[:kth]` selects.
fn np_argpartition_head(row: &[f32], kth: usize) -> Vec<i64> {
    let mut ts: Vec<i64> = (0..row.len() as i64).collect();
    np_arg_introselect(row, &mut ts, kth);
    ts.truncate(kth);
    ts
}

/// Return whether runtime Linux CBLAS (`libopenblas.so.0` / `libblas.so.3`) is available.
#[cfg(all(unix, not(target_os = "macos")))]
pub fn has_linux_cblas_sgemm() -> bool {
    linux_cblas_sgemm_fn().is_some()
}

#[cfg(not(all(unix, not(target_os = "macos"))))]
pub fn has_linux_cblas_sgemm() -> bool {
    false
}

#[cfg(all(unix, not(target_os = "macos")))]
type LinuxCblasSgemmFn = unsafe extern "C" fn(
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    f32,
    *const f32,
    i32,
    *const f32,
    i32,
    f32,
    *mut f32,
    i32,
);

#[cfg(all(unix, not(target_os = "macos")))]
#[inline]
fn linux_cblas_sgemm_fn() -> Option<LinuxCblasSgemmFn> {
    use std::ffi::c_void;
    use std::sync::OnceLock;

    type SetNumThreadsFn = unsafe extern "C" fn(i32);

    extern "C" {
        fn dlopen(filename: *const u8, flags: i32) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const u8) -> *mut c_void;
    }

    static FN_PTR: OnceLock<Option<LinuxCblasSgemmFn>> = OnceLock::new();
    *FN_PTR.get_or_init(|| {
        if std::env::var("BM_ONEPHASE_DISABLE_OPENBLAS").as_deref() == Ok("1") {
            return None;
        }
        const RTLD_LAZY: i32 = 1;
        for lib in [
            b"libopenblas.so.0\0".as_ptr(),
            b"libopenblas.so\0".as_ptr(),
            b"libblas.so.3\0".as_ptr(),
            b"libblas.so\0".as_ptr(),
        ] {
            unsafe {
                let h = dlopen(lib, RTLD_LAZY);
                if !h.is_null() {
                    let sym = dlsym(h, b"cblas_sgemm\0".as_ptr());
                    if !sym.is_null() {
                        // Force single-threaded BLAS execution per call once at dlopen init so
                        // OpenBLAS never spawns/dispatches internal pthreads or OpenMP pools
                        // (preventing multi-slot oversubscription, fork() hazards, and nested
                        // thread::scope / Rayon deadlocks). Multi-core parallelism is handled
                        // explicitly by Rust's std::thread::scope in sgemm_nt_par.
                        for set_sym_name in [
                            b"openblas_set_num_threads\0".as_ptr(),
                            b"goto_set_num_threads\0".as_ptr(),
                            b"bli_thread_set_num_threads\0".as_ptr(),
                            b"MKL_Set_Num_Threads\0".as_ptr(),
                        ] {
                            let set_sym = dlsym(h, set_sym_name);
                            if !set_sym.is_null() {
                                let set_fn =
                                    std::mem::transmute::<*mut c_void, SetNumThreadsFn>(set_sym);
                                set_fn(1);
                                break;
                            }
                        }
                        return Some(std::mem::transmute::<*mut c_void, LinuxCblasSgemmFn>(sym));
                    }
                }
            }
        }
        None
    })
}

/// Exact matrix multiply `C[m, n] = A[m, k] @ B[n, k]^T` (row-major `f32`).
/// Uses Apple Silicon Accelerate AMX `cblas_sgemm` on macOS, dynamically loaded OpenBLAS
/// (`openblas_set_num_threads(1)`) on Linux, and cache-tiled fallback if no CBLAS is installed.
#[inline]
pub fn sgemm_nt(m: usize, n: usize, k: usize, a: &[f32], b: &[f32], c: &mut [f32]) {
    let mn = m.checked_mul(n).expect("sgemm_nt m*n overflow");
    if m == 0 || n == 0 || k == 0 {
        c[..mn].fill(0.0);
        return;
    }
    let mk = m.checked_mul(k).expect("sgemm_nt m*k overflow");
    let nk = n.checked_mul(k).expect("sgemm_nt n*k overflow");
    assert!(a.len() >= mk && b.len() >= nk && c.len() >= mn);
    assert!(m <= i32::MAX as usize && n <= i32::MAX as usize && k <= i32::MAX as usize);

    #[cfg(target_os = "macos")]
    unsafe {
        // CblasRowMajor = 101, CblasNoTrans = 111, CblasTrans = 112
        cblas_sgemm(
            101,
            111,
            112,
            m as i32,
            n as i32,
            k as i32,
            1.0f32,
            a.as_ptr(),
            k as i32,
            b.as_ptr(),
            k as i32,
            0.0f32,
            c.as_mut_ptr(),
            n as i32,
        );
    }
    #[cfg(not(target_os = "macos"))]
    {
        #[cfg(unix)]
        if let Some(f) = linux_cblas_sgemm_fn() {
            unsafe {
                f(
                    101,
                    111,
                    112,
                    m as i32,
                    n as i32,
                    k as i32,
                    1.0f32,
                    a.as_ptr(),
                    k as i32,
                    b.as_ptr(),
                    k as i32,
                    0.0f32,
                    c.as_mut_ptr(),
                    n as i32,
                );
            }
            return;
        }
        // Fallback when no system OpenBLAS/CBLAS shared library is present
        for i in 0..m {
            let ai = &a[i * k..(i + 1) * k];
            let ci = &mut c[i * n..(i + 1) * n];
            let mut j = 0;
            while j + 4 <= n {
                let b0 = &b[j * k..(j + 1) * k];
                let b1 = &b[(j + 1) * k..(j + 2) * k];
                let b2 = &b[(j + 2) * k..(j + 3) * k];
                let b3 = &b[(j + 3) * k..(j + 4) * k];
                let mut s0 = 0.0f32;
                let mut s1 = 0.0f32;
                let mut s2 = 0.0f32;
                let mut s3 = 0.0f32;
                for p in 0..k {
                    let av = unsafe { *ai.get_unchecked(p) };
                    s0 += av * unsafe { *b0.get_unchecked(p) };
                    s1 += av * unsafe { *b1.get_unchecked(p) };
                    s2 += av * unsafe { *b2.get_unchecked(p) };
                    s3 += av * unsafe { *b3.get_unchecked(p) };
                }
                ci[j] = s0;
                ci[j + 1] = s1;
                ci[j + 2] = s2;
                ci[j + 3] = s3;
                j += 4;
            }
            while j < n {
                let bj = &b[j * k..(j + 1) * k];
                let mut acc = 0.0f32;
                for p in 0..k {
                    acc += unsafe { *ai.get_unchecked(p) * *bj.get_unchecked(p) };
                }
                ci[j] = acc;
                j += 1;
            }
        }
    }
}

/// Multi-core `C[m, n] = A[m, k] @ B[n, k]^T` partitioning across `threads` via `std::thread::scope`
/// while keeping OpenBLAS itself strictly single-threaded (`openblas_set_num_threads(1)`).
#[inline]
pub fn sgemm_nt_par(
    m: usize,
    n: usize,
    k: usize,
    a: &[f32],
    b: &[f32],
    c: &mut [f32],
    threads: usize,
) {
    let mn = m.checked_mul(n).expect("sgemm_nt_par m*n overflow");
    if m == 0 || n == 0 || k == 0 {
        c[..mn].fill(0.0);
        return;
    }
    #[cfg(target_os = "macos")]
    {
        let _ = threads;
        sgemm_nt(m, n, k, a, b, c);
    }
    #[cfg(not(target_os = "macos"))]
    {
        let mk = m.checked_mul(k).expect("sgemm_nt_par m*k overflow");
        let nk = n.checked_mul(k).expect("sgemm_nt_par n*k overflow");
        assert!(a.len() >= mk && b.len() >= nk && c.len() >= mn);
        assert!(m <= i32::MAX as usize && n <= i32::MAX as usize && k <= i32::MAX as usize);

        let ops = (m as u128) * (n as u128) * (k as u128);
        if threads <= 1 || ops < 262_144 || (m < 64 && n < 128) {
            sgemm_nt(m, n, k, a, b, c);
            return;
        }

        // Partition along the larger dimension (n when n > m, e.g. [512 x 16384] kNN tiles;
        // m when m >= n, e.g. [80000 x 512] centroid projections) to minimize redundant L2/L3
        // packing while producing bit-identical results to single-thread cblas_sgemm.
        #[cfg(unix)]
        if n > m {
            if let Some(f) = linux_cblas_sgemm_fn() {
                let nt = threads.min((n + 63) / 64).max(1);
                if nt <= 1 {
                    sgemm_nt(m, n, k, a, b, c);
                    return;
                }
                let step = (((n + nt - 1) / nt) + 63) & !63;
                let a_addr = a.as_ptr() as usize;
                let b_addr = b.as_ptr() as usize;
                let c_addr = c.as_mut_ptr() as usize;
                thread::scope(|s| {
                    let mut c0 = 0usize;
                    while c0 < n {
                        let c1 = (c0 + step).min(n);
                        let nc = c1 - c0;
                        s.spawn(move || unsafe {
                            let a_ptr = a_addr as *const f32;
                            let b_ptr = (b_addr as *const f32).add(c0 * k);
                            let c_ptr = (c_addr as *mut f32).add(c0);
                            f(
                                101,
                                111,
                                112,
                                m as i32,
                                nc as i32,
                                k as i32,
                                1.0f32,
                                a_ptr,
                                k as i32,
                                b_ptr,
                                k as i32,
                                0.0f32,
                                c_ptr,
                                n as i32,
                            );
                        });
                        c0 = c1;
                    }
                });
                return;
            }
        }

        let nt = threads.min((m + 31) / 32).max(1);
        if nt <= 1 {
            sgemm_nt(m, n, k, a, b, c);
            return;
        }
        let step = (((m + nt - 1) / nt) + 31) & !31;
        thread::scope(|s| {
            for (ti, c_chunk) in c[..mn].chunks_mut(step * n).enumerate() {
                let r0 = ti * step;
                let mr = c_chunk.len() / n;
                let a_sub = &a[r0 * k..(r0 + mr) * k];
                s.spawn(move || {
                    sgemm_nt(mr, n, k, a_sub, b, c_chunk);
                });
            }
        });
    }
}

/// Exact drop-in replacement for `engine._pair_depth_dev`.
#[inline]
fn pair_depth_dev(ya: &[f64], ea: &[f64], yb: &[f64], eb: &[f64], ra: f64, rb: f64, c: f64, dev: &mut [f64]) {
    let wa = (0.5 * c).exp();
    let wb = (-0.5 * c).exp();
    for s in 0..ya.len() {
        let lam = (ya[s] + yb[s] + 0.25) / (ea[s] * wa + eb[s] * wb);
        dev[s] = nb2_dev(ya[s], ea[s] * lam * wa, ra) + nb2_dev(yb[s], eb[s] * lam * wb, rb);
    }
}

/// Exact drop-in replacement for `engine._robust_depth_sum`.
#[inline]
fn robust_depth_sum(dev: &[f64], occ: &[f64], cap: f64, msat: usize, low: &[u8], idx_buf: &mut [usize], t_buf: &mut [f64], sat_buf: &mut [u8]) -> f64 {
    let s_cnt = dev.len();
    let mut tot = 0.0f64;
    if msat == 0 {
        for s in 0..s_cnt {
            tot += dev[s];
            tot -= occ[s];
        }
        return tot;
    }
    for s in 0..s_cnt {
        t_buf[s] = dev[s] - occ[s];
        idx_buf[s] = s;
        sat_buf[s] = 0;
    }
    // Descending sort by t_buf (matching np.argsort(-t))
    idx_buf[..s_cnt].sort_by(|&a, &b| (-t_buf[a]).total_cmp(&(-t_buf[b])).then(a.cmp(&b)));
    let mut k = 0usize;
    for i in 0..s_cnt {
        if k >= msat {
            break;
        }
        let s = idx_buf[i];
        if low[s] != 0 && t_buf[s] > cap {
            sat_buf[s] = 1;
            k += 1;
        }
    }
    for s in 0..s_cnt {
        if sat_buf[s] != 0 {
            tot += cap;
        } else {
            tot += dev[s];
            tot -= occ[s];
        }
    }
    tot
}

/// Reusable scratch buffers for `merge_depth_cost_one` (zero per-pair heap allocs).
pub(crate) struct Rank1Scratch {
    ya: Vec<f64>,
    yb: Vec<f64>,
    ea: Vec<f64>,
    eb: Vec<f64>,
    dev: Vec<f64>,
    occ: Vec<f64>,
    lam0: Vec<f64>,
    lam_sort: Vec<f64>,
    low: Vec<u8>,
    idx_buf: Vec<usize>,
    t_buf: Vec<f64>,
    sat_buf: Vec<u8>,
}

impl Rank1Scratch {
    pub(crate) fn new(s_cnt: usize) -> Self {
        Self {
            ya: vec![0.0; s_cnt],
            yb: vec![0.0; s_cnt],
            ea: vec![0.0; s_cnt],
            eb: vec![0.0; s_cnt],
            dev: vec![0.0; s_cnt],
            occ: vec![0.0; s_cnt],
            lam0: vec![0.0; s_cnt],
            lam_sort: vec![0.0; s_cnt],
            low: vec![0u8; s_cnt],
            idx_buf: vec![0usize; s_cnt],
            t_buf: vec![0.0; s_cnt],
            sat_buf: vec![0u8; s_cnt],
        }
    }
}

/// Exact bit-for-bit replacement for `engine._merge_depth_cost` for one polymer pair `(a, b)`,
/// supporting BOTH `v3.x` independent (`rank1=false`) and `c19` shared positional log-offset
/// + `(S-1)//2` low-depth sample-island saturation (`rank1=true`, `S >= 5`).
#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) fn merge_depth_cost_one(
    sy_a: &[f64],
    se_a: &[f64],
    sy_b: &[f64],
    se_b: &[f64],
    ns_a: f64,
    ns_b: f64,
    bp_a: f64,
    bp_b: f64,
    s0d: &[f64],
    alpha: f64,
    sys2: f64,
    neff_cap: f64,
    icap: f64,
    rank1: bool,
    oth: f64,
    sc: &mut Rank1Scratch,
) -> f64 {
    if ns_a <= 0.2 || ns_b <= 0.2 {
        return 0.0;
    }
    let s_cnt = sy_a.len();
    let na = (bp_a / 20_000.0).clamp(1.0, neff_cap);
    let nb = (bp_b / 20_000.0).clamp(1.0, neff_cap);
    let nsa = ns_a.max(1.0);
    let nsb = ns_b.max(1.0);
    let oda = alpha / nsa + sys2 / na;
    let odb = alpha / nsb + sys2 / nb;
    let ra = 1.0 / oda;
    let rb = 1.0 / odb;

    if !rank1 || s_cnt < 2 {
        let mut d_cost = 0.0f64;
        for si in 0..s_cnt {
            let ya = sy_a[si].max(0.0);
            let yb = sy_b[si].max(0.0);
            let ea = se_a[si].max(1e-9);
            let eb = se_b[si].max(1e-9);
            let lam_ab = (ya + yb + 0.25) / (ea + eb);
            let va = 1.0 / (ya + 0.5) + oda;
            let vb = 1.0 / (yb + 0.5) + odb;
            d_cost += nb2_dev(ya, ea * lam_ab, ra) + nb2_dev(yb, eb * lam_ab, rb);
            d_cost -= 0.5 * (s0d[si] / (va + vb)).ln_1p();
        }
        return d_cost;
    }

    let msat = (s_cnt - 1) / 2;
    let mut occ_sum = 0.0f64;
    for si in 0..s_cnt {
        let ya = sy_a[si].max(0.0);
        let yb = sy_b[si].max(0.0);
        let ea = se_a[si].max(1e-9);
        let eb = se_b[si].max(1e-9);
        sc.ya[si] = ya;
        sc.yb[si] = yb;
        sc.ea[si] = ea;
        sc.eb[si] = eb;
        let va = 1.0 / (ya + 0.5) + oda;
        let vb = 1.0 / (yb + 0.5) + odb;
        let oc = 0.5 * (s0d[si] / (va + vb)).ln_1p();
        sc.occ[si] = oc;
        occ_sum += oc;
        let l0 = (ya + yb + 0.25) / (ea + eb);
        sc.lam0[si] = l0;
        sc.lam_sort[si] = l0;
    }
    if msat > 0 {
        sc.lam_sort[..s_cnt].sort_by(|a, b| a.total_cmp(b));
        let med = if s_cnt % 2 == 1 {
            sc.lam_sort[s_cnt / 2]
        } else {
            0.5 * (sc.lam_sort[s_cnt / 2 - 1] + sc.lam_sort[s_cnt / 2])
        };
        for si in 0..s_cnt {
            sc.low[si] = if sc.lam0[si] < med { 1 } else { 0 };
        }
    } else {
        sc.low[..s_cnt].fill(0);
    }

    pair_depth_dev(&sc.ya, &sc.ea, &sc.yb, &sc.eb, ra, rb, 0.0, &mut sc.dev);
    let c0 = robust_depth_sum(
        &sc.dev,
        &sc.occ,
        icap,
        msat,
        &sc.low,
        &mut sc.idx_buf,
        &mut sc.t_buf,
        &mut sc.sat_buf,
    );
    if oth - occ_sum >= 0.0 {
        return c0;
    }

    let cmax = (3.0 * sys2).sqrt();
    let gr = (5.0f64.sqrt() - 1.0) * 0.5;
    let mut lo = -cmax;
    let mut hi = cmax;
    let mut x1 = hi - gr * (hi - lo);
    let mut x2 = lo + gr * (hi - lo);
    pair_depth_dev(&sc.ya, &sc.ea, &sc.yb, &sc.eb, ra, rb, x1, &mut sc.dev);
    let mut f1 = robust_depth_sum(&sc.dev, &sc.occ, icap, msat, &sc.low, &mut sc.idx_buf, &mut sc.t_buf, &mut sc.sat_buf);
    pair_depth_dev(&sc.ya, &sc.ea, &sc.yb, &sc.eb, ra, rb, x2, &mut sc.dev);
    let mut f2 = robust_depth_sum(&sc.dev, &sc.occ, icap, msat, &sc.low, &mut sc.idx_buf, &mut sc.t_buf, &mut sc.sat_buf);
    for _ in 0..25 {
        if f1 < f2 {
            hi = x2;
            x2 = x1;
            f2 = f1;
            x1 = hi - gr * (hi - lo);
            pair_depth_dev(&sc.ya, &sc.ea, &sc.yb, &sc.eb, ra, rb, x1, &mut sc.dev);
            f1 = robust_depth_sum(&sc.dev, &sc.occ, icap, msat, &sc.low, &mut sc.idx_buf, &mut sc.t_buf, &mut sc.sat_buf);
        } else {
            lo = x1;
            x1 = x2;
            f1 = f2;
            x2 = lo + gr * (hi - lo);
            pair_depth_dev(&sc.ya, &sc.ea, &sc.yb, &sc.eb, ra, rb, x2, &mut sc.dev);
            f2 = robust_depth_sum(&sc.dev, &sc.occ, icap, msat, &sc.low, &mut sc.idx_buf, &mut sc.t_buf, &mut sc.sat_buf);
        }
    }
    let ch = 0.5 * (lo + hi);
    let h = 1e-3;
    pair_depth_dev(&sc.ya, &sc.ea, &sc.yb, &sc.eb, ra, rb, ch, &mut sc.dev);
    let g0 = robust_depth_sum(&sc.dev, &sc.occ, icap, msat, &sc.low, &mut sc.idx_buf, &mut sc.t_buf, &mut sc.sat_buf);
    pair_depth_dev(&sc.ya, &sc.ea, &sc.yb, &sc.eb, ra, rb, ch + h, &mut sc.dev);
    let gp = robust_depth_sum(&sc.dev, &sc.occ, icap, msat, &sc.low, &mut sc.idx_buf, &mut sc.t_buf, &mut sc.sat_buf);
    pair_depth_dev(&sc.ya, &sc.ea, &sc.yb, &sc.eb, ra, rb, ch - h, &mut sc.dev);
    let gm = robust_depth_sum(&sc.dev, &sc.occ, icap, msat, &sc.low, &mut sc.idx_buf, &mut sc.t_buf, &mut sc.sat_buf);
    let curv = (gp - 2.0 * g0 + gm) / (h * h);
    let mut occ_c = 0.0f64;
    if curv > 0.0 {
        occ_c = (2.0 * cmax).ln() + 0.5 * (curv / (2.0 * std::f64::consts::PI)).ln();
        if occ_c < 0.0 {
            occ_c = 0.0;
        }
    }
    let c1 = g0 + occ_c;
    if c1 < c0 { c1 } else { c0 }
}

/// Batch helper for direct C-ABI testing & parity of `engine._merge_depth_cost` (incl. `rank1`).
#[allow(clippy::too_many_arguments)]
pub fn merge_depth_cost_batch(
    pa: &[i64],
    pb: &[i64],
    sy: &[f64],
    se: &[f64],
    ns: &[f64],
    bp: &[f64],
    s_cnt: usize,
    s0d: &[f64],
    alpha: f64,
    sys2: f64,
    neff_cap: f64,
    icap: &[f64],
    rank1: bool,
    oth: &[f64],
    out: &mut [f64],
) {
    let mut sc = Rank1Scratch::new(s_cnt);
    for i in 0..pa.len() {
        let a = pa[i] as usize;
        let b = pb[i] as usize;
        out[i] = merge_depth_cost_one(
            &sy[a * s_cnt..(a + 1) * s_cnt],
            &se[a * s_cnt..(a + 1) * s_cnt],
            &sy[b * s_cnt..(b + 1) * s_cnt],
            &se[b * s_cnt..(b + 1) * s_cnt],
            ns[a],
            ns[b],
            bp[a],
            bp[b],
            s0d,
            alpha,
            sys2,
            neff_cap,
            icap[i],
            rank1,
            oth[i],
            &mut sc,
        );
    }
}

/// Exact drop-in replacement for `engine._mix_depth_gain`.
pub fn mix_depth_gain(y: &[f64], ex: &[f64], in_a: &[u8], n: usize, s_cnt: usize, r: f64, iters: i32) -> f64 {
    if n == 0 || s_cnt == 0 {
        return 0.0;
    }
    let mut lam1 = vec![0.0f64; s_cnt];
    for s in 0..s_cnt {
        let mut sy = 0.0;
        let mut se = 0.0;
        for u in 0..n {
            sy += y[u * s_cnt + s];
            se += ex[u * s_cnt + s];
        }
        lam1[s] = (sy + 0.25) / se.max(1e-9);
    }
    let mut ll1 = 0.0;
    for u in 0..n {
        let base = u * s_cnt;
        for s in 0..s_cnt {
            ll1 -= nb2_dev(y[base + s], ex[base + s] * lam1[s], r);
        }
    }
    let mut g = vec![0.0f64; n];
    for u in 0..n {
        g[u] = if in_a[u] != 0 { 1.0 } else { 0.0 };
    }
    let mut la = vec![0.0f64; s_cnt];
    let mut lb = vec![0.0f64; s_cnt];
    let mut llm = ll1;
    let inv_n = 1.0 / (n as f64);
    for _ in 0..iters {
        let mut pa = 0.0;
        for u in 0..n {
            pa += g[u];
        }
        pa = (pa * inv_n).clamp(1e-6, 1.0 - 1e-6);
        let lpa = pa.ln();
        let lpb = (1.0 - pa).ln();
        for s in 0..s_cnt {
            let mut sya = 0.0;
            let mut sea = 0.0;
            let mut syb = 0.0;
            let mut seb = 0.0;
            for u in 0..n {
                let gu = g[u];
                let g1 = 1.0 - gu;
                let yu = y[u * s_cnt + s];
                let eu = ex[u * s_cnt + s];
                sya += gu * yu;
                sea += gu * eu;
                syb += g1 * yu;
                seb += g1 * eu;
            }
            la[s] = (sya + 0.25) / sea.max(1e-9);
            lb[s] = (syb + 0.25) / seb.max(1e-9);
        }
        llm = 0.0;
        for u in 0..n {
            let base = u * s_cnt;
            let mut da = 0.0;
            let mut db = 0.0;
            for s in 0..s_cnt {
                let yu = y[base + s];
                let eu = ex[base + s];
                da += nb2_dev(yu, eu * la[s], r);
                db += nb2_dev(yu, eu * lb[s], r);
            }
            let a = lpa - da;
            let b = lpb - db;
            let m = if a > b { a } else { b };
            let lse = m + ((a - m).exp() + (b - m).exp()).ln();
            llm += lse;
            g[u] = (a - lse).exp();
        }
    }
    llm - ll1
}

/// Per-thread reusable scratch buffers for `fine_sweep` (zero per-node heap allocations).
struct FineScratch {
    cand: [i64; 64],
    gain_n: [f64; 64],
    clos0: [f64; 64],
    clos1: [f64; 64],
    dcost: [f64; 64],
    ccost: [f64; 64],
    ccost_lb: [f64; 64],
    ccost_ic: [f64; 64],
    ccost_valid: [bool; 64],
    het: [f64; 64],
    lam_a: Vec<f64>,
    rel_a: Vec<f64>,
    lam_b: Vec<f64>,
    rel_b: Vec<f64>,
    lam2: Vec<f64>,
}

impl FineScratch {
    #[inline]
    fn new(s_cnt: usize) -> Self {
        Self {
            cand: [0i64; 64],
            gain_n: [0.0f64; 64],
            clos0: [0.0f64; 64],
            clos1: [0.0f64; 64],
            dcost: [0.0f64; 64],
            ccost: [0.0f64; 64],
            ccost_lb: [0.0f64; 64],
            ccost_ic: [0.0f64; 64],
            ccost_valid: [false; 64],
            het: [0.0f64; 64],
            lam_a: vec![0.0f64; s_cnt],
            rel_a: vec![0.0f64; s_cnt],
            lam_b: vec![0.0f64; s_cnt],
            rel_b: vec![0.0f64; s_cnt],
            lam2: vec![0.0f64; s_cnt],
        }
    }
}

// ----------------------------------------------------------------------------------------------
// Persistent Rust SolverCtx (allocated once per solve, zero multi-GB merge churn)
// ----------------------------------------------------------------------------------------------

pub struct SolverCtx {
    pub n: usize,
    pub s_cnt: usize,
    pub m_cnt: usize,
    pub de: usize,
    pub g_cap: usize,
    pub p: SolverParams,

    // Read-only unitig data
    pub length: Vec<f64>,
    pub y: Vec<f64>,         // [n * S]
    pub e_exp: Vec<f64>,     // [n * S]
    pub pen_new_d: Vec<f64>, // [n]
    pub tnf_u32: Vec<u32>,   // [n * 136] compact 4B/entry (half RAM of f64!)
    pub tnf_n: Vec<f64>,     // [n]
    pub sp_u: Vec<f32>,      // [n * 136]
    pub pglob: [f64; 136],
    pub a0_pglob: [f64; 136],
    pub mu0: Vec<f64>,       // [S]
    pub s0d: Vec<f64>,       // [S]
    pub is_branched: Vec<u8>,
    pub has_edge: Vec<u8>,   // [n]

    // Current adjacency CSR (2n ends) + optional bridge-augmented adjacency
    pub adj_ptr: Vec<i64>,
    pub adj_end: Vec<i64>,
    pub adj_w: Vec<f64>,
    pub adj_main: Option<(Vec<i64>, Vec<i64>, Vec<f64>)>,
    pub adj_final: Option<(Vec<i64>, Vec<i64>, Vec<f64>)>,

    // INLOOP SCG CSR
    pub mk_ptr: Vec<i64>,
    pub mk_id: Vec<i64>,
    pub mk_w: Vec<f64>,
    pub mk_is_bac: Vec<u8>,
    pub mk_is_ar: Vec<u8>,
    pub has_any_bac: bool,
    pub has_any_ar: bool,

    // Optional UEMB
    pub emb_u: Vec<f32>, // [n * De]
    pub emb_w: Vec<f64>, // [n]

    // Persistent Polymer State (length G = n + 1024)
    pub z1: Vec<i64>,
    pub z2: Vec<i64>,
    pub sy: Vec<f64>,      // [G * S]
    pub se: Vec<f64>,      // [G * S]
    pub sy1: Vec<f64>,     // [G * S] single-copy-only reads (for exact SHR updates!)
    pub se1: Vec<f64>,     // [G * S] single-copy-only exposure
    pub ns1: Vec<f64>,     // [G]     single-copy-only count
    pub sc: Vec<f64>,      // [G * 136]
    pub sn: Vec<f64>,      // [G]
    pub spg: Vec<f32>,     // [G * 136]
    pub sz: Vec<f64>,      // [G * De]
    pub sw: Vec<f64>,      // [G]
    pub zh: Vec<f32>,      // [G * De]
    pub ns: Vec<f64>,      // [G]
    pub mk: Vec<f64>,      // [G * M]
    pub has_mk: Vec<u8>,   // [G] 1 iff polymer has any nonzero MK entry
    pub mk_d0: Vec<f64>,   // [G] exact sum_m max(MK[g, m] - thr, 0)
    pub mk_nbac: Vec<i32>, // [G] exact count(MK[g, m] > 0.3 && is_bac)
    pub mk_nar: Vec<i32>,  // [G] exact count(MK[g, m] > 0.3 && !is_bac && is_ar)  (matches fine_sweep elif)
    pub mk_nar_all: Vec<i32>, // [G] exact count(MK[g, m] > 0.3 && is_ar)          (matches pair_terms)
    pub cnt: Vec<i64>,     // [G]
    pub pair_cnt: Vec<i64>, // [G] # shared pair memberships touching g (exact snap when 0!)
    pub bp: Vec<f64>,      // [G]
    pub beta: Vec<f64>,    // [G]
    pub shr: Vec<f64>,     // [n * S]
    pub buckets: std::collections::HashMap<usize, crate::bucket::RustBucket>,

    // Exact bit-for-bit dirty-epoch tracking for zero-approximation fine_sweep skip & dirty-only recompute
    pub epoch: u64,
    pub last_recompute_epoch: u64,
    pub poly_dirty_epoch: Vec<u64>, // [G] last epoch polymer g's stats/members/beta changed
    pub node_moved_epoch: Vec<u64>, // [n] last epoch node u's (z1, z2) changed
    pub node_clean_epoch: Vec<u64>, // [n] last epoch node u was evaluated and stayed (!moved)
    pub last_sweep_sig: (bool, u64, u64), // (allow_pairs, eta_bits, sis_keys_hash)

    // Active forked bubbles (populated by fork_round)
    pub fb_v1: Vec<i64>,
    pub fb_v2: Vec<i64>,
    pub fb_ptr: Vec<i64>,
    pub fb_nb: Vec<i64>,

    // Fast-local-move (c14 Leiden) previous-sweep assignment snapshot
    pub snap_z1: Vec<i64>,
    pub snap_z2: Vec<i64>,

    // c28 collision veto of the final bridge V-cycle (engine.merge_round veto=): lim (inf = off), per-node source
    // INLOOP duplication fraction fixed when the veto is set, and the number of vetoed dF < 0 merges
    pub veto_lim: f64,
    pub veto_base_node: Vec<f64>,
    pub veto_count: i64,
}

impl SolverCtx {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        n: usize,
        s_cnt: usize,
        m_cnt: usize,
        de: usize,
        p: SolverParams,
        length: &[f64],
        y: &[f64],
        e_exp: &[f64],
        pen_new_d: &[f64],
        tnf_u32: &[u32],
        tnf_n: &[f64],
        sp_u: &[f32],
        pglob_in: &[f64],
        mu0: &[f64],
        s0d: &[f64],
        is_branched: &[u8],
        adj_ptr: &[i64],
        adj_end: &[i64],
        adj_w: &[f64],
        mk_ptr: &[i64],
        mk_id: &[i64],
        mk_w: &[f64],
        mk_is_bac: &[u8],
        mk_is_ar: &[u8],
        emb_u: &[f32],
        emb_w: &[f64],
    ) -> Self {
        let g_cap = n + 1024;
        let mut pglob = [0.0f64; 136];
        let mut a0_pglob = [0.0f64; 136];
        for j in 0..136 {
            pglob[j] = pglob_in[j];
            a0_pglob[j] = p.tnf_a0 * pglob_in[j];
        }
        let mut has_edge = vec![0u8; n];
        for u in 0..n {
            if adj_ptr[2 * u + 2] > adj_ptr[2 * u] {
                has_edge[u] = 1;
            }
        }
        let has_any_bac = mk_is_bac.iter().any(|&v| v != 0);
        let has_any_ar = mk_is_ar.iter().any(|&v| v != 0);

        let z1: Vec<i64> = (0..n as i64).collect();
        let z2 = vec![-1i64; n];

        let mut ctx = SolverCtx {
            n,
            s_cnt,
            m_cnt,
            de: de.max(1),
            g_cap,
            p,
            length: length.to_vec(),
            y: y.to_vec(),
            e_exp: e_exp.to_vec(),
            pen_new_d: pen_new_d.to_vec(),
            tnf_u32: tnf_u32.to_vec(),
            tnf_n: tnf_n.to_vec(),
            sp_u: sp_u.to_vec(),
            pglob,
            a0_pglob,
            mu0: mu0.to_vec(),
            s0d: s0d.to_vec(),
            is_branched: is_branched.to_vec(),
            has_edge,
            adj_ptr: adj_ptr.to_vec(),
            adj_end: adj_end.to_vec(),
            adj_w: adj_w.to_vec(),
            adj_main: None,
            adj_final: None,
            mk_ptr: mk_ptr.to_vec(),
            mk_id: mk_id.to_vec(),
            mk_w: mk_w.to_vec(),
            mk_is_bac: mk_is_bac.to_vec(),
            mk_is_ar: mk_is_ar.to_vec(),
            has_any_bac,
            has_any_ar,
            emb_u: emb_u.to_vec(),
            emb_w: emb_w.to_vec(),
            z1,
            z2,
            sy: vec![0.0; g_cap * s_cnt],
            se: vec![0.0; g_cap * s_cnt],
            sy1: vec![0.0; g_cap * s_cnt],
            se1: vec![0.0; g_cap * s_cnt],
            ns1: vec![0.0; g_cap],
            sc: vec![0.0; g_cap * 136],
            sn: vec![0.0; g_cap],
            spg: vec![0.0; g_cap * 136],
            sz: vec![0.0; g_cap * de.max(1)],
            sw: vec![0.0; g_cap],
            zh: vec![0.0; g_cap * de.max(1)],
            ns: vec![0.0; g_cap],
            mk: vec![0.0; g_cap * m_cnt],
            has_mk: vec![0u8; g_cap],
            mk_d0: vec![0.0; g_cap],
            mk_nbac: vec![0i32; g_cap],
            mk_nar: vec![0i32; g_cap],
            mk_nar_all: vec![0i32; g_cap],
            cnt: vec![0i64; g_cap],
            pair_cnt: vec![0i64; g_cap],
            bp: vec![0.0; g_cap],
            beta: vec![0.0; g_cap],
            shr: vec![1.0; n * s_cnt],
            buckets: std::collections::HashMap::new(),
            epoch: 1,
            last_recompute_epoch: 1,
            poly_dirty_epoch: vec![1u64; g_cap],
            node_moved_epoch: vec![1u64; n],
            node_clean_epoch: vec![0u64; n],
            last_sweep_sig: (false, 0u64, 0u64),
            fb_v1: Vec::new(),
            fb_v2: Vec::new(),
            fb_ptr: vec![0i64; n + 1],
            fb_nb: Vec::new(),
            snap_z1: Vec::new(),
            snap_z2: Vec::new(),
            veto_lim: f64::INFINITY,
            veto_base_node: Vec::new(),
            veto_count: 0,
        };
        ctx.init_singletons_par();
        ctx
    }

    pub fn invalidate_epochs(&mut self) {
        self.epoch += 1;
        let e = self.epoch;
        self.poly_dirty_epoch.fill(e);
        self.node_moved_epoch.fill(e);
        self.node_clean_epoch.fill(0);
    }

    /// Exact diff-based sync of `(z1, z2)` from Python: marks ONLY polymers & nodes whose assignment
    /// changed so untouched singletons on 4.2M graphs are never redundantly zeroed/recomputed.
    pub fn sync_z_from_slice(&mut self, new_z1: &[i64], new_z2: &[i64]) {
        self.epoch += 1;
        let ep = self.epoch;
        for u in 0..self.n {
            let oz1 = self.z1[u];
            let oz2 = self.z2[u];
            let nz1 = new_z1[u];
            let nz2 = new_z2[u];
            if oz1 != nz1 || oz2 != nz2 {
                if oz1 >= 0 {
                    self.poly_dirty_epoch[oz1 as usize] = ep;
                }
                if oz2 >= 0 {
                    self.poly_dirty_epoch[oz2 as usize] = ep;
                }
                if nz1 >= 0 {
                    self.poly_dirty_epoch[nz1 as usize] = ep;
                }
                if nz2 >= 0 {
                    self.poly_dirty_epoch[nz2 as usize] = ep;
                }
                self.z1[u] = nz1;
                self.z2[u] = nz2;
                self.node_moved_epoch[u] = ep;
                self.node_clean_epoch[u] = 0;
            }
        }
    }

    pub fn set_adj_final(&mut self, ptr: &[i64], end: &[i64], w: &[f64]) {
        self.adj_final = Some((ptr.to_vec(), end.to_vec(), w.to_vec()));
    }

    pub fn use_adj_final(&mut self, enable: bool) {
        self.node_clean_epoch.fill(0);
        if enable {
            if self.adj_main.is_none() {
                if let Some(af) = self.adj_final.take() {
                    let old_ptr = std::mem::replace(&mut self.adj_ptr, af.0);
                    let old_end = std::mem::replace(&mut self.adj_end, af.1);
                    let old_w = std::mem::replace(&mut self.adj_w, af.2);
                    self.adj_main = Some((old_ptr, old_end, old_w));
                    let min_mb = self.p.min_merge_bp;
                    let mut newly_active = false;
                    self.epoch += 1;
                    let ep = self.epoch;
                    for u in 0..self.n {
                        let had = self.has_edge[u];
                        let has = if self.adj_ptr[2 * u + 2] > self.adj_ptr[2 * u] { 1 } else { 0 };
                        self.has_edge[u] = has;
                        if had == 0 && has != 0 && self.length[u] < min_mb {
                            let g = self.z1[u];
                            if g >= 0 && (g as usize) < self.g_cap {
                                self.poly_dirty_epoch[g as usize] = ep;
                                newly_active = true;
                            }
                        }
                    }
                    if newly_active {
                        self.recompute_stats_inner(false);
                    }
                }
            }
        } else if let Some(am) = self.adj_main.take() {
            let cur_ptr = std::mem::replace(&mut self.adj_ptr, am.0);
            let cur_end = std::mem::replace(&mut self.adj_end, am.1);
            let cur_w = std::mem::replace(&mut self.adj_w, am.2);
            self.adj_final = Some((cur_ptr, cur_end, cur_w));
            for u in 0..self.n {
                self.has_edge[u] = if self.adj_ptr[2 * u + 2] > self.adj_ptr[2 * u] { 1 } else { 0 };
            }
        }
    }

    pub fn set_fork_bubbles(&mut self, fb_v1: &[i64], fb_v2: &[i64]) {
        self.node_clean_epoch.fill(0);
        self.fb_v1 = fb_v1.to_vec();
        self.fb_v2 = fb_v2.to_vec();
        self.fb_ptr.fill(0);
        self.fb_nb.clear();
        if fb_v1.is_empty() {
            return;
        }
        let mut pairs: Vec<(i64, i64)> = Vec::with_capacity(fb_v1.len() * 2);
        for (&a, &b) in fb_v1.iter().zip(fb_v2.iter()) {
            pairs.push((a, b));
            pairs.push((b, a));
        }
        pairs.sort_unstable();
        pairs.dedup();
        self.fb_nb.reserve(pairs.len());
        for &(a, b) in &pairs {
            self.fb_ptr[(a as usize) + 1] += 1;
            self.fb_nb.push(b);
        }
        for i in 1..=self.n {
            self.fb_ptr[i] += self.fb_ptr[i - 1];
        }
    }

    /// Ultra-fast parallel initialization for `z1[u] = u, z2[u] = -1` (zero scatter contention).
    fn init_singletons_par(&mut self) {
        let n = self.n;
        let s_cnt = self.s_cnt;
        let m_cnt = self.m_cnt;
        let de = self.de;
        let emb_active = self.p.emb_active != 0;
        let thr = 1.0 + self.p.scg_slack;
        let nt = resolve_threads(self.p.threads).min(n.max(1));
        let chunk = (n + nt - 1) / nt;

        let y_ref = &self.y;
        let e_ref = &self.e_exp;
        let tnf_ref = &self.tnf_u32;
        let tnf_n_ref = &self.tnf_n;
        let a0 = self.p.tnf_a0;
        let a0_pglob_ref = &self.a0_pglob;
        let len_ref = &self.length;
        let has_edge_ref = &self.has_edge;
        let min_merge_bp = self.p.min_merge_bp;
        let emb_u_ref = &self.emb_u;
        let emb_w_ref = &self.emb_w;
        let mk_ptr_ref = &self.mk_ptr;
        let mk_id_ref = &self.mk_id;
        let mk_w_ref = &self.mk_w;
        let mk_bac_ref = &self.mk_is_bac;
        let mk_ar_ref = &self.mk_is_ar;

        let sy_m = &mut self.sy[..n * s_cnt];
        let se_m = &mut self.se[..n * s_cnt];
        let sy1_m = &mut self.sy1[..n * s_cnt];
        let se1_m = &mut self.se1[..n * s_cnt];
        let ns1_m = &mut self.ns1[..n];
        let sc_m = &mut self.sc[..n * 136];
        let sn_m = &mut self.sn[..n];
        let spg_m = &mut self.spg[..n * 136];
        let sz_m = &mut self.sz[..n * de];
        let sw_m = &mut self.sw[..n];
        let zh_m = &mut self.zh[..n * de];
        let ns_m = &mut self.ns[..n];
        let mk_m = &mut self.mk[..n * m_cnt];
        let has_mk_m = &mut self.has_mk[..n];
        let mk_d0_m = &mut self.mk_d0[..n];
        let mk_nbac_m = &mut self.mk_nbac[..n];
        let mk_nar_m = &mut self.mk_nar[..n];
        let mk_nar_all_m = &mut self.mk_nar_all[..n];
        let cnt_m = &mut self.cnt[..n];
        let bp_m = &mut self.bp[..n];

        thread::scope(|sc_s| {
            let mut sy_r = sy_m;
            let mut se_r = se_m;
            let mut sy1_r = sy1_m;
            let mut se1_r = se1_m;
            let mut ns1_r = ns1_m;
            let mut sc_r = sc_m;
            let mut sn_r = sn_m;
            let mut spg_r = spg_m;
            let mut sz_r = sz_m;
            let mut sw_r = sw_m;
            let mut zh_r = zh_m;
            let mut ns_r = ns_m;
            let mut mk_r = mk_m;
            let mut hmk_r = has_mk_m;
            let mut md0_r = mk_d0_m;
            let mut mb_r = mk_nbac_m;
            let mut ma_r = mk_nar_m;
            let mut maa_r = mk_nar_all_m;
            let mut cnt_r = cnt_m;
            let mut bp_r = bp_m;

            for t in 0..nt {
                let u0 = (t * chunk).min(n);
                let u1 = ((t + 1) * chunk).min(n);
                let c = u1 - u0;
                let (sy_c, sy_n) = sy_r.split_at_mut(c * s_cnt);
                let (se_c, se_n) = se_r.split_at_mut(c * s_cnt);
                let (sy1_c, sy1_n) = sy1_r.split_at_mut(c * s_cnt);
                let (se1_c, se1_n) = se1_r.split_at_mut(c * s_cnt);
                let (ns1_c, ns1_n) = ns1_r.split_at_mut(c);
                let (sc_c, sc_n) = sc_r.split_at_mut(c * 136);
                let (sn_c, sn_n) = sn_r.split_at_mut(c);
                let (spg_c, spg_n) = spg_r.split_at_mut(c * 136);
                let (sz_c, sz_n) = sz_r.split_at_mut(c * de);
                let (sw_c, sw_n) = sw_r.split_at_mut(c);
                let (zh_c, zh_n) = zh_r.split_at_mut(c * de);
                let (ns_c, ns_n) = ns_r.split_at_mut(c);
                let (mk_c, mk_n) = mk_r.split_at_mut(c * m_cnt);
                let (hmk_c, hmk_n) = hmk_r.split_at_mut(c);
                let (md0_c, md0_n) = md0_r.split_at_mut(c);
                let (mb_c, mb_n) = mb_r.split_at_mut(c);
                let (ma_c, ma_n) = ma_r.split_at_mut(c);
                let (maa_c, maa_n) = maa_r.split_at_mut(c);
                let (cnt_c, cnt_n) = cnt_r.split_at_mut(c);
                let (bp_c, bp_n) = bp_r.split_at_mut(c);
                sy_r = sy_n;
                se_r = se_n;
                sy1_r = sy1_n;
                se1_r = se1_n;
                ns1_r = ns1_n;
                sc_r = sc_n;
                sn_r = sn_n;
                spg_r = spg_n;
                sz_r = sz_n;
                sw_r = sw_n;
                zh_r = zh_n;
                ns_r = ns_n;
                mk_r = mk_n;
                hmk_r = hmk_n;
                md0_r = md0_n;
                mb_r = mb_n;
                ma_r = ma_n;
                maa_r = maa_n;
                cnt_r = cnt_n;
                bp_r = bp_n;
                if c == 0 {
                    continue;
                }
                sc_s.spawn(move || {
                    sy_c.copy_from_slice(&y_ref[u0 * s_cnt..u1 * s_cnt]);
                    se_c.copy_from_slice(&e_ref[u0 * s_cnt..u1 * s_cnt]);
                    sy1_c.copy_from_slice(&y_ref[u0 * s_cnt..u1 * s_cnt]);
                    se1_c.copy_from_slice(&e_ref[u0 * s_cnt..u1 * s_cnt]);
                    ns1_c.fill(1.0);
                    ns_c.fill(1.0);
                    cnt_c.fill(1);
                    bp_c.copy_from_slice(&len_ref[u0..u1]);
                    sn_c.copy_from_slice(&tnf_n_ref[u0..u1]);
                    let tnf_sl = &tnf_ref[u0 * 136..u1 * 136];
                    // Skip writing giant dense sc/spg/sz/zh pages for inert singletons (has_edge==0 && len < min_merge_bp)
                    // so OS demand-paging never faults them into physical RSS (0-ULP identical: inert singletons never enter
                    // fine_sweep, graph merge, or kNN, and use_adj_final materializes any newly-bridged unitig).
                    // SPg as engine._recompute_sc_spg / refresh_spg_one form it: sqrt((SC + a0 pglob) * (1 / (SN + a0))).
                    for i in 0..c {
                        let u = u0 + i;
                        if has_edge_ref[u] == 0 && len_ref[u] < min_merge_bp {
                            continue;
                        }
                        let base = i * 136;
                        for j in 0..136 {
                            sc_c[base + j] = tnf_sl[base + j] as f64;
                        }
                        let sn = sn_c[i];
                        if sn > 0.0 {
                            let inv = 1.0 / (sn + a0);
                            for j in 0..136 {
                                let v = (sc_c[base + j] + a0_pglob_ref[j]) * inv;
                                spg_c[base + j] = v.max(0.0).sqrt() as f32;
                            }
                        }
                    }
                    if emb_active {
                        for i in 0..c {
                            let u = u0 + i;
                            if has_edge_ref[u] == 0 && len_ref[u] < min_merge_bp {
                                continue;
                            }
                            let wu = emb_w_ref[u];
                            if wu > 0.0 {
                                sw_c[i] = wu;
                                let src = &emb_u_ref[u * de..(u + 1) * de];
                                let szd = &mut sz_c[i * de..(i + 1) * de];
                                let zhd = &mut zh_c[i * de..(i + 1) * de];
                                let mut n2 = 0.0f64;
                                for j in 0..de {
                                    let v = wu * (src[j] as f64);
                                    szd[j] = v;
                                    n2 += v * v;
                                }
                                if n2 > 1e-18 {
                                    let inv = 1.0 / n2.sqrt();
                                    for j in 0..de {
                                        zhd[j] = (szd[j] * inv) as f32;
                                    }
                                }
                            }
                        }
                    }
                    for i in 0..c {
                        let u = u0 + i;
                        let p0 = mk_ptr_ref[u] as usize;
                        let p1 = mk_ptr_ref[u + 1] as usize;
                        if p0 < p1 {
                            hmk_c[i] = 1;
                            let row = &mut mk_c[i * m_cnt..(i + 1) * m_cnt];
                            for j in p0..p1 {
                                let mid = mk_id_ref[j] as usize;
                                row[mid] += mk_w_ref[j];
                            }
                            let mut d0 = 0.0;
                            let mut nb = 0i32;
                            let mut na = 0i32;
                            let mut naa = 0i32;
                            // Scan row once (only runs on the ~1% of unitigs with SCG hits!)
                            for m in 0..m_cnt {
                                let v = row[m];
                                if v > thr {
                                    d0 += v - thr;
                                }
                                if v > 0.3 {
                                    if mk_bac_ref[m] != 0 {
                                        nb += 1;
                                    } else if mk_ar_ref[m] != 0 {
                                        na += 1;
                                    }
                                    if mk_ar_ref[m] != 0 {
                                        naa += 1;
                                    }
                                }
                            }
                            md0_c[i] = d0;
                            mb_c[i] = nb;
                            ma_c[i] = na;
                            maa_c[i] = naa;
                        }
                    }
                });
            }
        });
        self.refresh_all_beta_par();
    }

    #[inline]
    /// `engine.cluster_beta` for one polymer: `lam.sum(1)` in NumPy's pairwise order over S, then
    /// `min(beta0 + beta1 * (lam_sum * kfrac), beta_max)`.
    fn compute_beta_one(&self, g: usize) -> f64 {
        let s_cnt = self.s_cnt;
        let lam_sum = if self.ns[g] > 0.2 {
            let base = g * s_cnt;
            let (sy, se) = (&self.sy, &self.se);
            np_sum_f64(0, s_cnt, &|s| (sy[base + s] + 0.25) / se[base + s].max(1e-9))
        } else {
            let mu0 = &self.mu0;
            np_sum_f64(0, s_cnt, &|s| mu0[s].exp())
        };
        let ck = lam_sum * self.p.kfrac;
        (self.p.beta0 + self.p.beta1 * ck).min(self.p.beta_max)
    }

    pub fn refresh_all_beta_par(&mut self) {
        let g_cap = self.g_cap;
        let s_cnt = self.s_cnt;
        let ns_ref = &self.ns;
        let sy_ref = &self.sy;
        let se_ref = &self.se;
        let mu0_exp: Vec<f64> = self.mu0.iter().map(|v| v.exp()).collect();
        let mu0_sum: f64 = np_sum_f64(0, s_cnt, &|s| mu0_exp[s]);
        let kfrac = self.p.kfrac;
        let beta0 = self.p.beta0;
        let beta1 = self.p.beta1;
        let beta_max = self.p.beta_max;

        let nt = resolve_threads(self.p.threads).min(g_cap.max(1));
        let chunk = (g_cap + nt - 1) / nt;
        let beta_m = &mut self.beta[..];
        thread::scope(|s| {
            let mut rem = beta_m;
            for t in 0..nt {
                let g0 = (t * chunk).min(g_cap);
                let g1 = ((t + 1) * chunk).min(g_cap);
                let c = g1 - g0;
                let (sl, nx) = rem.split_at_mut(c);
                rem = nx;
                if c == 0 {
                    continue;
                }
                s.spawn(move || {
                    for i in 0..c {
                        let g = g0 + i;
                        let lam_sum = if ns_ref[g] > 0.2 {
                            let base = g * s_cnt;
                            np_sum_f64(0, s_cnt, &|k| (sy_ref[base + k] + 0.25) / se_ref[base + k].max(1e-9))
                        } else {
                            mu0_sum
                        };
                        sl[i] = (beta0 + beta1 * (lam_sum * kfrac)).min(beta_max);
                    }
                });
            }
        });
    }

    #[inline(always)]
    fn refresh_spg_one(&mut self, g: usize) {
        let sn = self.sn[g];
        let base = g * 136;
        if sn > 0.0 {
            let inv = 1.0 / (sn + self.p.tnf_a0);
            let sc_row = &self.sc[base..base + 136];
            let spg_row = &mut self.spg[base..base + 136];
            for j in 0..136 {
                let v = (sc_row[j] + self.a0_pglob[j]) * inv;
                spg_row[j] = v.max(0.0).sqrt() as f32;
            }
        }
    }

    #[inline(always)]
    fn refresh_zh_one(&mut self, g: usize) {
        let de = self.de;
        let sw = self.sw[g];
        let base = g * de;
        let zh_row = &mut self.zh[base..base + de];
        if sw > 0.0 {
            let sz_row = &self.sz[base..base + de];
            let mut n2 = 0.0f64;
            for j in 0..de {
                let v = sz_row[j];
                n2 += v * v;
            }
            if n2 > 1e-18 {
                let inv = 1.0 / n2.sqrt();
                for j in 0..de {
                    zh_row[j] = (sz_row[j] * inv) as f32;
                }
            } else {
                zh_row.fill(0.0);
            }
        } else {
            zh_row.fill(0.0);
        }
    }

    #[inline(always)]
    fn refresh_mk_summary(&mut self, g: usize) {
        if self.has_mk[g] == 0 {
            self.mk_d0[g] = 0.0;
            self.mk_nbac[g] = 0;
            self.mk_nar[g] = 0;
            self.mk_nar_all[g] = 0;
            return;
        }
        let m_cnt = self.m_cnt;
        let thr = 1.0 + self.p.scg_slack;
        let row = &self.mk[g * m_cnt..(g + 1) * m_cnt];
        let mut d0 = 0.0;
        let mut nb = 0i32;
        let mut na = 0i32;
        let mut naa = 0i32;
        let mut any = false;
        for m in 0..m_cnt {
            let v = row[m];
            if v > 1e-12 {
                any = true;
            }
            if v > thr {
                d0 += v - thr;
            }
            if v > 0.3 {
                if self.mk_is_bac[m] != 0 {
                    nb += 1;
                } else if self.mk_is_ar[m] != 0 {
                    na += 1;
                }
                if self.mk_is_ar[m] != 0 {
                    naa += 1;
                }
            }
        }
        self.has_mk[g] = if any { 1 } else { 0 };
        self.mk_d0[g] = d0;
        self.mk_nbac[g] = nb;
        self.mk_nar[g] = na;
        self.mk_nar_all[g] = naa;
    }

    #[inline(always)]
    fn update_mk_entry(&mut self, g: usize, m: usize, delta: f64) {
        let thr = 1.0 + self.p.scg_slack;
        let idx = g * self.m_cnt + m;
        let old = self.mk[idx];
        let newv = old + delta;
        self.mk[idx] = newv;
        if newv > 1e-12 {
            self.has_mk[g] = 1;
        }
        let d_old = if old > thr { old - thr } else { 0.0 };
        let d_new = if newv > thr { newv - thr } else { 0.0 };
        self.mk_d0[g] = (self.mk_d0[g] + (d_new - d_old)).max(0.0);
        let was_p = old > 0.3;
        let is_p = newv > 0.3;
        if was_p != is_p {
            let step = if is_p { 1 } else { -1 };
            if self.mk_is_bac[m] != 0 {
                self.mk_nbac[g] += step;
            } else if self.mk_is_ar[m] != 0 {
                self.mk_nar[g] += step;
            }
            if self.mk_is_ar[m] != 0 {
                self.mk_nar_all[g] += step;
            }
        }
    }

    /// Exact recomputation of all dirty (+ optionally all pair-bearing) polymer sufficient statistics from `z1, z2`.
    /// Skips untouched singletons (zero wasted DRAM traffic on 2.9M+ singletons of 4.2M graphs)
    /// while producing 0-ULP IEEE-754 bit-identical statistics to `engine.py::recompute_stats()`!
    pub fn recompute_stats_full(&mut self) {
        self.recompute_stats_inner(true);
    }

    fn recompute_stats_inner(&mut self, include_all_pairs: bool) {
        let n = self.n;
        let g_cap = self.g_cap;
        let s_cnt = self.s_cnt;
        let m_cnt = self.m_cnt;
        let de = self.de;
        let emb_active = self.p.emb_active != 0;
        let since_ep = self.last_recompute_epoch;

        // Collect ONLY polymers mutated since last_recompute_epoch (plus all pair-bearing polymers when requested)
        let mut dirty = vec![0u8; g_cap];
        let mut dirty_list: Vec<usize> = Vec::with_capacity(65536);
        for g in 0..g_cap {
            if self.poly_dirty_epoch[g] > since_ep || (include_all_pairs && self.pair_cnt[g] > 0) {
                dirty[g] = 1;
                dirty_list.push(g);
            }
        }
        if dirty_list.is_empty() {
            return;
        }

        // Parallel scan of z1/z2 to collect ONLY nodes belonging to dirty polymers (and expand any
        // newly-created shared pair partner whose polymer wasn't yet marked dirty).
        let nt = resolve_threads(self.p.threads).min(((n + 65535) / 65536).max(1));
        let mut dirty_nodes: Vec<u32> = Vec::new();
        loop {
            let mut per_t: Vec<(Vec<u32>, Vec<usize>)> = (0..nt).map(|_| (Vec::new(), Vec::new())).collect();
            let z1_ref = &self.z1;
            let z2_ref = &self.z2;
            let dirty_ref = &dirty;
            let chunk = (n + nt - 1) / nt;
            thread::scope(|s| {
                for (t, slot) in per_t.iter_mut().enumerate() {
                    let i0 = (t * chunk).min(n);
                    let i1 = ((t + 1) * chunk).min(n);
                    if i0 >= i1 {
                        continue;
                    }
                    s.spawn(move || {
                        let mut nodes: Vec<u32> = Vec::new();
                        let mut extra: Vec<usize> = Vec::new();
                        for u in i0..i1 {
                            let a = unsafe { *z1_ref.get_unchecked(u) } as usize;
                            let b = unsafe { *z2_ref.get_unchecked(u) };
                            let da = unsafe { *dirty_ref.get_unchecked(a) } != 0;
                            let db = b >= 0 && unsafe { *dirty_ref.get_unchecked(b as usize) } != 0;
                            if da || db {
                                nodes.push(u as u32);
                                if b >= 0 && b != (a as i64) {
                                    if !da {
                                        extra.push(a);
                                    }
                                    if !db {
                                        extra.push(b as usize);
                                    }
                                }
                            }
                        }
                        *slot = (nodes, extra);
                    });
                }
            });
            let mut added_any = false;
            for (_, extra) in &per_t {
                for &g in extra {
                    if dirty[g] == 0 {
                        dirty[g] = 1;
                        dirty_list.push(g);
                        added_any = true;
                    }
                }
            }
            if !added_any {
                let total_dn: usize = per_t.iter().map(|(v, _)| v.len()).sum();
                dirty_nodes.reserve(total_dn);
                for (v, _) in per_t {
                    dirty_nodes.extend_from_slice(&v);
                }
                break;
            }
        }

        // Clear dirty polymer rows ONLY
        for &g in &dirty_list {
            self.sy[g * s_cnt..(g + 1) * s_cnt].fill(0.0);
            self.se[g * s_cnt..(g + 1) * s_cnt].fill(0.0);
            self.sy1[g * s_cnt..(g + 1) * s_cnt].fill(0.0);
            self.se1[g * s_cnt..(g + 1) * s_cnt].fill(0.0);
            self.ns1[g] = 0.0;
            self.sc[g * 136..(g + 1) * 136].fill(0.0);
            self.sn[g] = 0.0;
            self.spg[g * 136..(g + 1) * 136].fill(0.0);
            if emb_active {
                self.sz[g * de..(g + 1) * de].fill(0.0);
                self.sw[g] = 0.0;
                self.zh[g * de..(g + 1) * de].fill(0.0);
            }
            self.ns[g] = 0.0;
            if self.has_mk[g] != 0 {
                self.mk[g * m_cnt..(g + 1) * m_cnt].fill(0.0);
                self.has_mk[g] = 0;
            }
            self.mk_d0[g] = 0.0;
            self.mk_nbac[g] = 0;
            self.mk_nar[g] = 0;
            self.mk_nar_all[g] = 0;
            self.cnt[g] = 0;
            self.pair_cnt[g] = 0;
            self.bp[g] = 0.0;
        }

        // Pass 1: single-copy reads/exposures -> exact SY1/SE1/NS1 (strictly ascending u order!)
        for &u32v in &dirty_nodes {
            let u = u32v as usize;
            let a = self.z1[u] as usize;
            let b = self.z2[u];
            if b < 0 {
                let ub = u * s_cnt;
                let gb = a * s_cnt;
                for s in 0..s_cnt {
                    self.sy1[gb + s] += self.y[ub + s];
                    self.se1[gb + s] += self.e_exp[ub + s];
                }
                self.ns1[a] += 1.0;
            }
        }

        // Pass 2: exact SHR[u, s] on dirty_nodes
        for &u32v in &dirty_nodes {
            let u = u32v as usize;
            let b = self.z2[u];
            let ub = u * s_cnt;
            if b < 0 {
                for s in 0..s_cnt {
                    self.shr[ub + s] = 1.0;
                }
            } else {
                let a = self.z1[u] as usize;
                if b == (a as i64) {
                    for s in 0..s_cnt {
                        self.shr[ub + s] = 0.5;
                    }
                } else {
                    let bu = b as usize;
                    let ok = self.ns1[a] > 0.2 && self.ns1[bu] > 0.2;
                    for s in 0..s_cnt {
                        if ok {
                            let la = (self.sy1[a * s_cnt + s] + 0.25) / self.se1[a * s_cnt + s].max(1e-9);
                            let lb = (self.sy1[bu * s_cnt + s] + 0.25) / self.se1[bu * s_cnt + s].max(1e-9);
                            self.shr[ub + s] = la / (la + lb);
                        } else {
                            self.shr[ub + s] = 0.5;
                        }
                    }
                }
            }
        }

        // Pass 3: accumulate all stats on dirty_nodes in exact engine.py::recompute_stats() IEEE-754 order:
        //   - SY/SE/NS/BP: z1 (single|pair) summed first, z2 (pair) summed separately and added once at end
        //   - SC/SN & SZ/SW: ascending u order (matching _recompute_sc_spg & _recompute_emb)
        //   - MK: z1 ascending u first, then z2 (pair) ascending u
        let n_dirty = dirty_list.len();
        let mut dirty_idx = vec![usize::MAX; g_cap];
        for (di, &g) in dirty_list.iter().enumerate() {
            dirty_idx[g] = di;
        }
        let mut sy2 = vec![0.0f64; n_dirty * s_cnt];
        let mut se2 = vec![0.0f64; n_dirty * s_cnt];
        let mut ns2 = vec![0.0f64; n_dirty];
        let mut bp2 = vec![0.0f64; n_dirty];
        let mut pair_nodes: Vec<usize> = Vec::new();
        let s_f64 = s_cnt as f64;

        for &u32v in &dirty_nodes {
            let u = u32v as usize;
            let a = self.z1[u] as usize;
            let b = self.z2[u];
            let lu = self.length[u];
            let tnu = self.tnf_n[u];
            let tnf_row = &self.tnf_u32[u * 136..(u + 1) * 136];
            let wu = if emb_active { self.emb_w[u] } else { 0.0 };
            let p0 = self.mk_ptr[u] as usize;
            let p1 = self.mk_ptr[u + 1] as usize;

            if b < 0 {
                let ub = u * s_cnt;
                let gb = a * s_cnt;
                for s in 0..s_cnt {
                    self.sy[gb + s] += self.y[ub + s];
                    self.se[gb + s] += self.e_exp[ub + s];
                }
                self.ns[a] += 1.0;
                self.cnt[a] += 1;
                self.bp[a] += lu;
                let sc_a = &mut self.sc[a * 136..(a + 1) * 136];
                for j in 0..136 {
                    sc_a[j] += tnf_row[j] as f64;
                }
                self.sn[a] += tnu;
                if wu > 0.0 {
                    let eu = &self.emb_u[u * de..(u + 1) * de];
                    let sza = &mut self.sz[a * de..(a + 1) * de];
                    for j in 0..de {
                        sza[j] += wu * (eu[j] as f64);
                    }
                    self.sw[a] += wu;
                }
                if p0 < p1 {
                    self.has_mk[a] = 1;
                    let mka = &mut self.mk[a * m_cnt..(a + 1) * m_cnt];
                    for j in p0..p1 {
                        mka[self.mk_id[j] as usize] += self.mk_w[j];
                    }
                }
            } else if b == (a as i64) {
                self.cnt[a] += 1;
                self.bp[a] += lu;
                let sc_a = &mut self.sc[a * 136..(a + 1) * 136];
                for j in 0..136 {
                    sc_a[j] += tnf_row[j] as f64;
                }
                self.sn[a] += tnu;
                if wu > 0.0 {
                    let eu = &self.emb_u[u * de..(u + 1) * de];
                    let sza = &mut self.sz[a * de..(a + 1) * de];
                    for j in 0..de {
                        sza[j] += wu * (eu[j] as f64);
                    }
                    self.sw[a] += wu;
                }
                if p0 < p1 {
                    self.has_mk[a] = 1;
                    let mka = &mut self.mk[a * m_cnt..(a + 1) * m_cnt];
                    for j in p0..p1 {
                        mka[self.mk_id[j] as usize] += 2.0 * self.mk_w[j];
                    }
                }
            } else {
                let bu = b as usize;
                let di_b = dirty_idx[bu];
                let ub = u * s_cnt;
                // ra = shr.mean(1) of engine.recompute_stats: NumPy pairwise sum over S (8 accumulators from S = 8
                // on), then / S.  (fine_sweep's _node_stats sums sequentially; node_stats_mut keeps that order.)
                let ra = {
                    let shr_row = &self.shr[ub..ub + s_cnt];
                    np_sum_f64(0, s_cnt, &|s| shr_row[s])
                } / s_f64;
                for s in 0..s_cnt {
                    let r = self.shr[ub + s];
                    let yu = self.y[ub + s];
                    let eu = self.e_exp[ub + s];
                    self.sy[a * s_cnt + s] += r * yu;
                    self.se[a * s_cnt + s] += eu;
                    sy2[di_b * s_cnt + s] += (1.0 - r) * yu;
                    se2[di_b * s_cnt + s] += eu;
                }
                let rb = 1.0 - ra;
                self.ns[a] += ra;
                ns2[di_b] += rb;
                self.cnt[a] += 1;
                self.cnt[bu] += 1;
                self.pair_cnt[a] += 1;
                self.pair_cnt[bu] += 1;
                self.bp[a] += lu;
                bp2[di_b] += lu;
                for j in 0..136 {
                    let v = tnf_row[j] as f64;
                    self.sc[a * 136 + j] += ra * v;
                    self.sc[bu * 136 + j] += rb * v;
                }
                self.sn[a] += ra * tnu;
                self.sn[bu] += rb * tnu;
                if wu > 0.0 {
                    let wa = ra * wu;
                    let wb = rb * wu;
                    for j in 0..de {
                        let v = self.emb_u[u * de + j] as f64;
                        self.sz[a * de + j] += wa * v;
                        self.sz[bu * de + j] += wb * v;
                    }
                    self.sw[a] += wa;
                    self.sw[bu] += wb;
                }
                if p0 < p1 {
                    self.has_mk[a] = 1;
                    let mka = &mut self.mk[a * m_cnt..(a + 1) * m_cnt];
                    for j in p0..p1 {
                        mka[self.mk_id[j] as usize] += self.mk_w[j];
                    }
                    pair_nodes.push(u);
                }
            }
        }
        // Add separated z2[pair] bincounts onto SY/SE/NS/BP + z2 markers (0-ULP match with np.bincount)
        for (di, &g) in dirty_list.iter().enumerate() {
            let gb = g * s_cnt;
            let db = di * s_cnt;
            for s in 0..s_cnt {
                self.sy[gb + s] += sy2[db + s];
                self.se[gb + s] += se2[db + s];
            }
            self.ns[g] += ns2[di];
            self.bp[g] += bp2[di];
        }
        for u in pair_nodes {
            let bu = self.z2[u] as usize;
            let p0 = self.mk_ptr[u] as usize;
            let p1 = self.mk_ptr[u + 1] as usize;
            self.has_mk[bu] = 1;
            let mkb = &mut self.mk[bu * m_cnt..(bu + 1) * m_cnt];
            for j in p0..p1 {
                mkb[self.mk_id[j] as usize] += self.mk_w[j];
            }
        }

        // Pass 4: refresh SPg, Zh, mk summaries, beta ONLY on dirty active polymers
        self.epoch += 1;
        let ep = self.epoch;
        for &g in &dirty_list {
            if self.cnt[g] > 0 {
                self.refresh_spg_one(g);
                if emb_active {
                    self.refresh_zh_one(g);
                }
                if self.has_mk[g] != 0 {
                    self.refresh_mk_summary(g);
                }
            }
            self.beta[g] = self.compute_beta_one(g);
            // Any recomputed polymer may snap float64 drift (e.g. NS: 2.0-eps -> 2.0) across a hard gate
            self.poly_dirty_epoch[g] = ep;
        }
        self.last_recompute_epoch = ep;
    }

    /// Exact node stats update (+1 or -1), also keeping `sy1/se1/ns1` & `mk_d0/nbac/nar` in sync.
    #[inline]
    fn node_stats_mut(&mut self, u: usize, a: usize, b: i64, sign: f64) {
        let s_cnt = self.s_cnt;
        let de = self.de;
        let emb_active = self.p.emb_active != 0;
        let wu = if emb_active { self.emb_w[u] } else { 0.0 };
        let lu = self.length[u];
        let tnu = self.tnf_n[u];
        let p0 = self.mk_ptr[u] as usize;
        let p1 = self.mk_ptr[u + 1] as usize;
        let isign = sign as i64;

        if b < 0 {
            let ub = u * s_cnt;
            let gb = a * s_cnt;
            for s in 0..s_cnt {
                let dy = sign * self.y[ub + s];
                let de_v = sign * self.e_exp[ub + s];
                self.sy[gb + s] += dy;
                self.se[gb + s] += de_v;
                self.sy1[gb + s] += dy;
                self.se1[gb + s] += de_v;
            }
            self.ns1[a] += sign;
            self.ns[a] += sign;
            self.cnt[a] += isign;
            self.bp[a] += sign * lu;
            let tu = u * 136;
            let ta = a * 136;
            for j in 0..136 {
                self.sc[ta + j] += sign * (self.tnf_u32[tu + j] as f64);
            }
            self.sn[a] += sign * tnu;
            if wu > 0.0 {
                let eu = u * de;
                let ea = a * de;
                let swu = sign * wu;
                for j in 0..de {
                    self.sz[ea + j] += swu * (self.emb_u[eu + j] as f64);
                }
                self.sw[a] += swu;
                self.refresh_zh_one(a);
            }
            for j in p0..p1 {
                let mid = self.mk_id[j] as usize;
                let mw = sign * self.mk_w[j];
                self.update_mk_entry(a, mid, mw);
            }
            self.refresh_spg_one(a);
        } else if b == (a as i64) {
            self.cnt[a] += isign;
            self.bp[a] += sign * lu;
            let tu = u * 136;
            let ta = a * 136;
            for j in 0..136 {
                self.sc[ta + j] += sign * (self.tnf_u32[tu + j] as f64);
            }
            self.sn[a] += sign * tnu;
            if wu > 0.0 {
                let eu = u * de;
                let ea = a * de;
                let swu = sign * wu;
                for j in 0..de {
                    self.sz[ea + j] += swu * (self.emb_u[eu + j] as f64);
                }
                self.sw[a] += swu;
                self.refresh_zh_one(a);
            }
            for j in p0..p1 {
                let mid = self.mk_id[j] as usize;
                let mw = 2.0 * sign * self.mk_w[j];
                self.update_mk_entry(a, mid, mw);
            }
            self.refresh_spg_one(a);
        } else {
            let bu = b as usize;
            let ub = u * s_cnt;
            let mut ra = 0.0;
            for s in 0..s_cnt {
                let r = self.shr[ub + s];
                ra += r;
                let yu = self.y[ub + s];
                let eu = self.e_exp[ub + s];
                self.sy[a * s_cnt + s] += sign * r * yu;
                self.se[a * s_cnt + s] += sign * eu;
                self.sy[bu * s_cnt + s] += sign * (1.0 - r) * yu;
                self.se[bu * s_cnt + s] += sign * eu;
            }
            ra /= s_cnt as f64;
            let rb = 1.0 - ra;
            let tu = u * 136;
            let ta = a * 136;
            let tb = bu * 136;
            for j in 0..136 {
                let v = sign * (self.tnf_u32[tu + j] as f64);
                self.sc[ta + j] += ra * v;
                self.sc[tb + j] += rb * v;
            }
            self.sn[a] += sign * ra * tnu;
            self.sn[bu] += sign * rb * tnu;
            if wu > 0.0 {
                let wa = sign * ra * wu;
                let wb = sign * rb * wu;
                let eu = u * de;
                let ea = a * de;
                let eb = bu * de;
                for j in 0..de {
                    let v = self.emb_u[eu + j] as f64;
                    self.sz[ea + j] += wa * v;
                    self.sz[eb + j] += wb * v;
                }
                self.sw[a] += wa;
                self.sw[bu] += wb;
                self.refresh_zh_one(a);
                self.refresh_zh_one(bu);
            }
            self.ns[a] += sign * ra;
            self.ns[bu] += sign * rb;
            self.cnt[a] += isign;
            self.cnt[bu] += isign;
            self.pair_cnt[a] += isign;
            self.pair_cnt[bu] += isign;
            self.bp[a] += sign * lu;
            self.bp[bu] += sign * lu;
            for j in p0..p1 {
                let mid = self.mk_id[j] as usize;
                let mw = sign * self.mk_w[j];
                self.update_mk_entry(a, mid, mw);
                self.update_mk_entry(bu, mid, mw);
            }
            self.refresh_spg_one(a);
            self.refresh_spg_one(bu);
        }
    }

    #[inline(always)]
    fn set_share_one(&mut self, u: usize, a: usize, b: usize) -> bool {
        let s_cnt = self.s_cnt;
        let ub = u * s_cnt;
        let ok = self.ns[a] > 0.2 && self.ns[b] > 0.2;
        let mut changed = false;
        for s in 0..s_cnt {
            let nv = if ok {
                let la = (self.sy[a * s_cnt + s] + 0.25) / self.se[a * s_cnt + s].max(1e-9);
                let lb = (self.sy[b * s_cnt + s] + 0.25) / self.se[b * s_cnt + s].max(1e-9);
                la / (la + lb)
            } else {
                0.5
            };
            if self.shr[ub + s] != nv {
                self.shr[ub + s] = nv;
                changed = true;
            }
        }
        changed
    }

    #[inline(always)]
    fn closure_end(&self, e: usize, g: i64, skip_node: usize) -> f64 {
        let p0 = self.adj_ptr[e] as usize;
        let p1 = self.adj_ptr[e + 1] as usize;
        let mut cl = 0.0f64;
        for j in p0..p1 {
            let v = (unsafe { *self.adj_end.get_unchecked(j) } >> 1) as usize;
            if v == skip_node {
                continue;
            }
            if unsafe { *self.z1.get_unchecked(v) } == g || unsafe { *self.z2.get_unchecked(v) } == g {
                let w = unsafe { *self.adj_w.get_unchecked(j) };
                if w > cl {
                    cl = w;
                    if cl >= 1.0 {
                        break;
                    }
                }
            }
        }
        cl
    }

    #[inline(always)]
    fn seq_node_cost_standard(&self, u: usize, g: usize, icap: f64) -> f64 {
        let sng = self.sn[g];
        if sng <= 0.0 {
            return 0.0;
        }
        let dot = dot_f32_to_f64(
            &self.sp_u[u * 136..(u + 1) * 136],
            &self.spg[g * 136..(g + 1) * 136],
        );
        let h2 = (1.0 - dot).max(0.0);
        let p = &self.p;
        let mu0 = vh(self.tnf_n[u], p.tnf_a0, p.h_c0, p.h_c1, p.h_liso, p.h_floor)
            + vh(sng, p.tnf_a0, p.h_c0, p.h_c1, p.h_liso, p.h_floor);
        let mu1 = mu0 + p.h_between;
        let d_gam = p.h_k * (h2 * (1.0 / mu0 - 1.0 / mu1) - (mu1 / mu0).ln());
        if p.emb_active != 0 && self.emb_w[u] > 0.0 && self.sw[g] > 0.0 {
            let de = self.de;
            let edot = dot_f32_to_f64(
                &self.emb_u[u * de..(u + 1) * de],
                &self.zh[g * de..(g + 1) * de],
            );
            let ed = (1.0 - edot).max(0.0);
            let wu = self.emb_w[u];
            let swg = self.sw[g];
            let emu0 = (0.5 * p.emb_c0) / (wu + 500.0)
                + (0.5 * p.emb_c1) / (1.0 + wu / p.h_liso)
                + (0.5 * p.emb_c0) / (swg + 500.0)
                + (0.5 * p.emb_c1) / (1.0 + swg / p.h_liso)
                + p.emb_floor;
            let emu1 = emu0 + p.emb_between;
            let de_gam = p.emb_k * (ed * (1.0 / emu0 - 1.0 / emu1) - (emu1 / emu0).ln());
            let e1 = d_gam + de_gam;
            let e2 = p.h_iso_cap + 2.0 * de_gam;
            return smin2(smin2(e1, e2), icap);
        }
        smin2(d_gam, icap)
    }

    /// Lazy read-only cavity `seq_node_cost` for `u` removed from single-copy host `a0` (`CNT[a0] > 1`).
    /// Bit-exact with mutating `SC[a0]`, refreshing `SPg[a0]`, and calling `_seq_node_cost`, with ZERO RAM writes!
    #[inline(always)]
    fn seq_node_cost_lazy_cav_w(&self, u: usize, a0: usize, wt: f64, icap: f64) -> f64 {
        let sn_cav = self.sn[a0] - wt * self.tnf_n[u];
        if sn_cav <= 0.0 {
            return 0.0;
        }
        let p = &self.p;
        let inv = 1.0 / (sn_cav + p.tnf_a0);
        let sc_row = &self.sc[a0 * 136..(a0 + 1) * 136];
        let tnf_row = &self.tnf_u32[u * 136..(u + 1) * 136];
        let sp_u_row = &self.sp_u[u * 136..(u + 1) * 136];
        let mut dot = 0.0f64;
        for j in 0..136 {
            let v = (sc_row[j] - wt * (tnf_row[j] as f64) + self.a0_pglob[j]) * inv;
            let spg_j = v.max(0.0).sqrt() as f32;
            dot += (sp_u_row[j] * spg_j) as f64; // Numba: f32 product, f64 sum (see dot_f32_to_f64)
        }
        let h2 = (1.0 - dot).max(0.0);
        let mu0 = vh(self.tnf_n[u], p.tnf_a0, p.h_c0, p.h_c1, p.h_liso, p.h_floor)
            + vh(sn_cav, p.tnf_a0, p.h_c0, p.h_c1, p.h_liso, p.h_floor);
        let mu1 = mu0 + p.h_between;
        let d_gam = p.h_k * (h2 * (1.0 / mu0 - 1.0 / mu1) - (mu1 / mu0).ln());

        let wu = self.emb_w[u];
        let wu_sub = wt * wu;
        let sw_cav = self.sw[a0] - wu_sub;
        if p.emb_active != 0 && wu > 0.0 && sw_cav > 0.0 {
            let de = self.de;
            let sz_row = &self.sz[a0 * de..(a0 + 1) * de];
            let eu_row = &self.emb_u[u * de..(u + 1) * de];
            let mut n2 = 0.0f64;
            for j in 0..de {
                let zc = sz_row[j] - wu_sub * (eu_row[j] as f64);
                n2 += zc * zc;
            }
            let edot = if n2 > 1e-18 {
                let inv_e = 1.0 / n2.sqrt();
                let mut d_acc = 0.0f64;
                for j in 0..de {
                    let zc = sz_row[j] - wu_sub * (eu_row[j] as f64);
                    let zhj = (zc * inv_e) as f32;
                    d_acc += (eu_row[j] * zhj) as f64;
                }
                d_acc
            } else {
                0.0
            };
            let ed = (1.0 - edot).max(0.0);
            let emu0 = (0.5 * p.emb_c0) / (wu + 500.0)
                + (0.5 * p.emb_c1) / (1.0 + wu / p.h_liso)
                + (0.5 * p.emb_c0) / (sw_cav + 500.0)
                + (0.5 * p.emb_c1) / (1.0 + sw_cav / p.h_liso)
                + p.emb_floor;
            let emu1 = emu0 + p.emb_between;
            let de_gam = p.emb_k * (ed * (1.0 / emu0 - 1.0 / emu1) - (emu1 / emu0).ln());
            let e1 = d_gam + de_gam;
            let e2 = p.h_iso_cap + 2.0 * de_gam;
            return smin2(smin2(e1, e2), icap);
        }
        smin2(d_gam, icap)
    }

    #[inline(always)]
    fn seq_node_cost_lazy_cav(&self, u: usize, a0: usize, icap: f64) -> f64 {
        self.seq_node_cost_lazy_cav_w(u, a0, 1.0, icap)
    }

    /// Exact zero-approximation O(1) lower bound on `seq_node_cost` (attained at `h2=0, ed=0`).
    /// Reads ZERO `SC/SPg/SZ/Zh/tnf_u32/sp_u/emb_u` cache lines!
    #[inline(always)]
    fn seq_node_cost_lb(&self, u: usize, sn_g: f64, sw_g: f64, icap: f64) -> f64 {
        if sn_g <= 0.0 {
            return 0.0;
        }
        let p = &self.p;
        let mu0 = vh(self.tnf_n[u], p.tnf_a0, p.h_c0, p.h_c1, p.h_liso, p.h_floor)
            + vh(sn_g, p.tnf_a0, p.h_c0, p.h_c1, p.h_liso, p.h_floor);
        let mu1 = mu0 + p.h_between;
        let d_gam_min = -p.h_k * (mu1 / mu0).ln();
        let wu = self.emb_w[u];
        if p.emb_active != 0 && wu > 0.0 && sw_g > 0.0 {
            let emu0 = (0.5 * p.emb_c0) / (wu + 500.0)
                + (0.5 * p.emb_c1) / (1.0 + wu / p.h_liso)
                + (0.5 * p.emb_c0) / (sw_g + 500.0)
                + (0.5 * p.emb_c1) / (1.0 + sw_g / p.h_liso)
                + p.emb_floor;
            let emu1 = emu0 + p.emb_between;
            let de_gam_min = -p.emb_k * (emu1 / emu0).ln();
            let e1 = d_gam_min + de_gam_min;
            let e2 = p.h_iso_cap + 2.0 * de_gam_min;
            return smin2(smin2(e1, e2), icap);
        }
        smin2(d_gam_min, icap)
    }

    /// Exact `O(#markers_on_u)` SCG cost using incrementally tracked `(mk_d0, mk_nbac, mk_nar)`.
    /// `sub_mult`: `0.0` (standard), `1.0` (single/pair cavity), `2.0` (copy-2 cavity).
    #[inline(always)]
    fn scg_cost_fast_sub(&self, u: usize, g: usize, mult: f64, sub_mult: f64) -> f64 {
        let p0 = self.mk_ptr[u] as usize;
        let p1 = self.mk_ptr[u + 1] as usize;
        if p0 == p1 {
            return 0.0;
        }
        let thr = 1.0 + self.p.scg_slack;
        let m_cnt = self.m_cnt;
        let g_base = g * m_cnt;
        let mut dd = 0.0;
        let mut d0 = self.mk_d0[g];
        let mut nbac = self.mk_nbac[g];
        let mut nar = self.mk_nar[g];
        let comb_bp = if sub_mult > 0.0 {
            self.bp[g]
        } else {
            self.bp[g] + self.length[u]
        };

        if sub_mult > 0.0 {
            for j in p0..p1 {
                let mid = self.mk_id[j] as usize;
                let w = self.mk_w[j];
                let m_full = self.mk[g_base + mid];
                let m0 = m_full - sub_mult * w;
                let m1 = m0 + mult * w;
                dd += (m1 - thr).max(0.0) - (m0 - thr).max(0.0);
                d0 -= (m_full - thr).max(0.0) - (m0 - thr).max(0.0);
                if m_full > 0.3 && m0 <= 0.3 {
                    if self.mk_is_bac[mid] != 0 {
                        nbac -= 1;
                    } else if self.mk_is_ar[mid] != 0 {
                        nar -= 1;
                    }
                }
            }
            if d0 < 0.0 {
                d0 = 0.0;
            }
        } else {
            for j in p0..p1 {
                let mid = self.mk_id[j] as usize;
                let w = self.mk_w[j];
                let m0 = self.mk[g_base + mid];
                let m1 = m0 + mult * w;
                dd += (m1 - thr).max(0.0) - (m0 - thr).max(0.0);
            }
        }
        if dd <= 0.0 {
            return 0.0;
        }
        if ((comb_bp > 5.0e6) && (nbac < 38) && (nar < 15))
            || ((comb_bp > 3.0e6) && (nbac < 20) && (nar < 11))
        {
            return 0.0;
        }
        scg_pot(d0 + dd, self.p.gamma1, self.p.gamma) - scg_pot(d0, self.p.gamma1, self.p.gamma)
    }

    #[inline(always)]
    fn scg_cost_fast(&self, u: usize, g: usize, mult: f64, subtract_u_from_g: bool) -> f64 {
        self.scg_cost_fast_sub(u, g, mult, if subtract_u_from_g { 1.0 } else { 0.0 })
    }

    #[inline(always)]
    fn is_sister(g: i64, h: i64, sis_keys: &[i64]) -> bool {
        if sis_keys.is_empty() {
            return false;
        }
        let (lo, hi) = if g < h { (g, h) } else { (h, g) };
        let key = lo * 4_294_967_296 + hi;
        sis_keys.binary_search(&key).is_ok()
    }

    /// Exact drop-in replacement for `engine.fine_sweep` with:
    ///   1. Zero-approximation dirty-epoch convergence skip (bit-exact identity across sweeps & levels),
    ///   2. Lazy read-only cavity evaluation (zero RAM writes when !moved),
    ///   3. Exact O(1) `seq_node_cost_lb` lower-bound pruning & branched/unbranched `nc==1` cancellation,
    ///   4. 36-core Speculative-Parallel Batch Coordinate Descent (`threads > 1 && order.len() >= 4096`):
    ///      - Phase 1 (all cores, pure `&self` read-only): evaluate batch in parallel -> `(movers, stayed)`.
    ///      - Phase 2 (1 core, deterministic `order` sequence): mark `stayed` clean and commit ONLY `movers`
    ///        against LIVE state (strictly monotone `dF < 0`, 100% `#C58` bit-for-bit deterministic,
    ///        exact fixed-point parity; `threads == 1` runs 100% bit-exact sequential reference path!).
    #[inline]
    fn eval_node_readonly(
        &self,
        u: usize,
        allow_pairs: bool,
        eta: f64,
        sis_keys: &[i64],
        has_free: bool,
        check_clean: bool,
        sc: &mut FineScratch,
    ) -> u8 {
        // 0) Exact bit-for-bit dirty-epoch skip
        if check_clean {
            let ce = unsafe { *self.node_clean_epoch.get_unchecked(u) };
            if ce > 0 {
                let a0_id = unsafe { *self.z1.get_unchecked(u) };
                let b0_id = unsafe { *self.z2.get_unchecked(u) };
                let mut dirty = unsafe { *self.poly_dirty_epoch.get_unchecked(a0_id as usize) } >= ce
                    || (b0_id >= 0 && unsafe { *self.poly_dirty_epoch.get_unchecked(b0_id as usize) } >= ce);
                if !dirty {
                    'nbr_chk: for side in 0..2 {
                        let e = 2 * u + side;
                        let p0 = unsafe { *self.adj_ptr.get_unchecked(e) } as usize;
                        let p1 = unsafe { *self.adj_ptr.get_unchecked(e + 1) } as usize;
                        for j in p0..p1 {
                            let v = (unsafe { *self.adj_end.get_unchecked(j) } >> 1) as usize;
                            if v == u {
                                continue;
                            }
                            if unsafe { *self.node_moved_epoch.get_unchecked(v) } >= ce {
                                dirty = true;
                                break 'nbr_chk;
                            }
                            let zv1 = unsafe { *self.z1.get_unchecked(v) } as usize;
                            if unsafe { *self.poly_dirty_epoch.get_unchecked(zv1) } >= ce {
                                dirty = true;
                                break 'nbr_chk;
                            }
                            let zv2 = unsafe { *self.z2.get_unchecked(v) };
                            if zv2 >= 0 && unsafe { *self.poly_dirty_epoch.get_unchecked(zv2 as usize) } >= ce {
                                dirty = true;
                                break 'nbr_chk;
                            }
                        }
                    }
                }
                if !dirty && eta > 0.0 {
                    let fp0 = self.fb_ptr[u] as usize;
                    let fp1 = self.fb_ptr[u + 1] as usize;
                    for j in fp0..fp1 {
                        let pn = self.fb_nb[j] as usize;
                        if self.node_moved_epoch[pn] >= ce {
                            dirty = true;
                            break;
                        }
                    }
                }
                if !dirty {
                    return 0; // SKIP_CLEAN
                }
            }
        }

        let s_cnt = self.s_cnt;
        let alpha = self.p.alpha;
        let sys2 = self.p.sys_depth * self.p.sys_depth;
        let icap = self.p.h_island_cap;
        let kappa = self.p.kappa;
        let c2_pen = self.p.c2_pen;
        let pair_pen = self.p.pair_pen;
        let through_tol = self.p.pair_through_tol;
        let beta0 = self.p.beta0;
        let beta1 = self.p.beta1;
        let beta_max = self.p.beta_max;
        let kfrac = self.p.kfrac;
        let max_cand = (self.p.max_cand as usize).min(64);

        let a0_id = self.z1[u];
        let b0_id = self.z2[u];
        let a0_u = a0_id as usize;
        let is_single = b0_id < 0;
        let is_copy2 = b0_id == a0_id;
        let is_pair = b0_id >= 0 && b0_id != a0_id;
        let ub = u * s_cnt;

        let (ra, rb) = if is_pair {
            let mut sum = 0.0;
            for s in 0..s_cnt {
                sum += self.shr[ub + s];
            }
            let r = sum / (s_cnt as f64);
            (r, 1.0 - r)
        } else {
            (1.0, 0.0)
        };

        let eff_cnt = |g: i64| -> i64 {
            if g == a0_id || (is_pair && g == b0_id) {
                self.cnt[g as usize] - 1
            } else {
                self.cnt[g as usize]
            }
        };
        let eff_ns = |g: i64| -> f64 {
            if g == a0_id {
                if is_single {
                    self.ns[a0_u] - 1.0
                } else if is_copy2 {
                    self.ns[a0_u]
                } else {
                    self.ns[a0_u] - ra
                }
            } else if is_pair && g == b0_id {
                self.ns[b0_id as usize] - rb
            } else {
                self.ns[g as usize]
            }
        };
        let cav_w = |g: i64| -> f64 {
            if g == a0_id {
                if is_pair { ra } else { 1.0 }
            } else if is_pair && g == b0_id {
                rb
            } else {
                0.0
            }
        };
        let scg_sub = |g: i64| -> f64 {
            if g == a0_id {
                if is_copy2 { 2.0 } else { 1.0 }
            } else if is_pair && g == b0_id {
                1.0
            } else {
                0.0
            }
        };
        let eff_sy_se = |g: i64, s: usize| -> (f64, f64) {
            let gb = (g as usize) * s_cnt;
            if g == a0_id {
                if is_single {
                    (
                        (self.sy[gb + s] - self.y[ub + s]).max(0.0),
                        (self.se[gb + s] - self.e_exp[ub + s]).max(1e-9),
                    )
                } else if is_copy2 {
                    (self.sy[gb + s].max(0.0), self.se[gb + s].max(1e-9))
                } else {
                    (
                        (self.sy[gb + s] - self.shr[ub + s] * self.y[ub + s]).max(0.0),
                        (self.se[gb + s] - self.e_exp[ub + s]).max(1e-9),
                    )
                }
            } else if is_pair && g == b0_id {
                (
                    (self.sy[gb + s] - (1.0 - self.shr[ub + s]) * self.y[ub + s]).max(0.0),
                    (self.se[gb + s] - self.e_exp[ub + s]).max(1e-9),
                )
            } else {
                (self.sy[gb + s].max(0.0), self.se[gb + s].max(1e-9))
            }
        };

        // Build candidate list (current + GFA overlap neighbours first, then PE)
        let mut nc = 0usize;
        sc.cand[nc] = a0_id;
        nc += 1;
        if is_pair {
            sc.cand[nc] = b0_id;
            nc += 1;
        }
        for pas in 0..2 {
            for side in 0..2 {
                let e = 2 * u + side;
                let p0 = self.adj_ptr[e] as usize;
                let p1 = self.adj_ptr[e + 1] as usize;
                for j in p0..p1 {
                    let is_gfa = self.adj_w[j] >= 1.0;
                    if (pas == 0) != is_gfa {
                        continue;
                    }
                    let v = (self.adj_end[j] >> 1) as usize;
                    if v == u {
                        continue;
                    }
                    for t in 0..2 {
                        let h = if t == 0 { self.z1[v] } else { self.z2[v] };
                        if h < 0 {
                            continue;
                        }
                        let mut found = false;
                        for i in 0..nc {
                            if sc.cand[i] == h {
                                found = true;
                                break;
                            }
                        }
                        if !found && nc < max_cand {
                            sc.cand[nc] = h;
                            nc += 1;
                        }
                    }
                }
            }
        }

        // Per-candidate closures, forked-bubble exclusion, and exact O(1) ccost lower bounds
        for i in 0..nc {
            let g = sc.cand[i];
            let gu = g as usize;
            sc.gain_n[i] = 0.0;
            if eff_cnt(g) > 0 {
                let c0 = self.closure_end(2 * u, g, u);
                let c1 = self.closure_end(2 * u + 1, g, u);
                sc.clos0[i] = c0;
                sc.clos1[i] = c1;
                let ic = if (c0 + c1) > 0.0 { icap } else { 3.0 * icap };
                sc.ccost_ic[i] = ic;
                let cw = cav_w(g);
                let sn_g = self.sn[gu] - cw * self.tnf_n[u];
                let sw_g = self.sw[gu] - cw * self.emb_w[u];
                sc.ccost_lb[i] = self.seq_node_cost_lb(u, sn_g, sw_g, ic);
                sc.ccost_valid[i] = false;
                sc.ccost[i] = 0.0;
            } else {
                sc.clos0[i] = 0.0;
                sc.clos1[i] = 0.0;
                sc.ccost_ic[i] = icap;
                sc.ccost_lb[i] = 0.0;
                sc.ccost_valid[i] = true;
                sc.ccost[i] = 0.0;
            }
            let mut hi = 0.0;
            if eta > 0.0 {
                let fp0 = self.fb_ptr[u] as usize;
                let fp1 = self.fb_ptr[u + 1] as usize;
                for j in fp0..fp1 {
                    let pn = self.fb_nb[j] as usize;
                    if pn != u && (self.z1[pn] == g || self.z2[pn] == g) {
                        hi += eta;
                    }
                }
            }
            sc.het[i] = hi;
        }

        // Neighbour-end closure changes
        for side in 0..2 {
            let e = 2 * u + side;
            let p0 = self.adj_ptr[e] as usize;
            let p1 = self.adj_ptr[e + 1] as usize;
            for j in p0..p1 {
                let ep = self.adj_end[j] as usize;
                let v = ep >> 1;
                if v == u {
                    continue;
                }
                let w = self.adj_w[j];
                for t in 0..2 {
                    let h = if t == 0 { self.z1[v] } else { self.z2[v] };
                    if h < 0 || (t == 1 && h == self.z1[v]) {
                        continue;
                    }
                    let mut ci = usize::MAX;
                    for i in 0..nc {
                        if sc.cand[i] == h {
                            ci = i;
                            break;
                        }
                    }
                    if ci == usize::MAX {
                        continue;
                    }
                    let clx = self.closure_end(ep, h, u);
                    if w > clx {
                        sc.gain_n[ci] += self.beta[h as usize] * (clx - w);
                    }
                }
            }
        }

        // Own beta if founding a new polymer
        let mut ck = 0.0;
        for s in 0..s_cnt {
            ck += (self.y[ub + s] + 0.25) / self.e_exp[ub + s];
        }
        let beta_new = (beta0 + beta1 * ck * kfrac).min(beta_max);

        // Depth single costs
        for i in 0..nc {
            let g = sc.cand[i];
            if eff_cnt(g) > 0 && eff_ns(g) > 0.2 {
                let mut dc = 0.0;
                for s in 0..s_cnt {
                    let (sy_g, se_g) = eff_sy_se(g, s);
                    let lam = (sy_g + 0.25) / se_g;
                    let relv = 1.0 / (sy_g + 0.5) + sys2;
                    let r = 1.0 / (alpha + relv);
                    dc += nb2_dev(self.y[ub + s], self.e_exp[ub + s] * lam, r);
                }
                sc.dcost[i] = dc;
            } else {
                sc.dcost[i] = self.pen_new_d[u];
            }
        }

        // Evaluate configurations
        let mut best = 1e300_f64;
        let mut ba: i64 = -1;
        let mut bb: i64 = -1;
        let mut cur_cost = 1e300_f64;
        let a0_empty = eff_cnt(a0_id) == 0;
        let newlab = if a0_empty { a0_id } else { -1 };
        let dnew = self.pen_new_d[u] + 2.0 * beta_new + kappa;
        if newlab >= 0 || has_free {
            best = dnew;
            ba = if newlab >= 0 { newlab } else { -9 };
            bb = -1;
            if is_single && a0_empty {
                cur_cost = dnew;
            }
        }

        // Fast path for nc == 1 && is_single && !a0_empty (zero TNF/embedding reads when staying!)
        let mut fast_nc1_done = false;
        if nc == 1 && is_single && !a0_empty {
            let scg1 = self.scg_cost_fast_sub(u, a0_u, 1.0, 1.0);
            let tail0 = beta_new * (2.0 - sc.clos0[0] - sc.clos1[0]) + sc.gain_n[0] + sc.het[0];
            let c1_ns = sc.dcost[0] + tail0 + scg1;
            let mut best_ns = c1_ns;
            let mut c2_wins = false;
            if allow_pairs && self.is_branched[u] != 0 && (sc.clos0[0] + sc.clos1[0]) >= 1.0 && eff_ns(a0_id) >= 0.2 {
                let mut dc2 = 0.0;
                for s in 0..s_cnt {
                    let (sy_g, se_g) = eff_sy_se(a0_id, s);
                    let lam = (sy_g + 0.25) / se_g;
                    let relv = 1.0 / (sy_g + 0.5) + sys2;
                    let r = 1.0 / (alpha + relv);
                    dc2 += nb2_dev(self.y[ub + s], self.e_exp[ub + s] * (2.0 * lam), r);
                }
                let scg2 = self.scg_cost_fast_sub(u, a0_u, 2.0, 1.0);
                let c2_ns = dc2 + c2_pen + tail0 + scg2;
                if c2_ns < c1_ns - 1e-9 {
                    best_ns = c2_ns;
                    c2_wins = true;
                }
            }
            if best_ns + sc.ccost_ic[0] <= dnew + 1e-9 {
                cur_cost = c1_ns;
                best = best_ns;
                ba = a0_id;
                bb = if c2_wins { a0_id } else { -1 };
                fast_nc1_done = true;
            }
        }

        if !fast_nc1_done {
            for i in 0..nc {
                let g = sc.cand[i];
                if eff_cnt(g) == 0 {
                    continue;
                }
                let gu = g as usize;
                let is_cur_single = g == a0_id && is_single;
                let scg_c = self.scg_cost_fast_sub(u, gu, 1.0, scg_sub(g));
                let base_no_seq = sc.dcost[i]
                    + beta_new * (2.0 - sc.clos0[i] - sc.clos1[i])
                    + sc.gain_n[i]
                    + sc.het[i]
                    + scg_c;
                if !is_cur_single && base_no_seq + sc.ccost_lb[i] >= best - 1e-9 {
                    continue;
                }
                if !sc.ccost_valid[i] {
                    let cw = cav_w(g);
                    sc.ccost[i] = if cw > 0.0 {
                        self.seq_node_cost_lazy_cav_w(u, gu, cw, sc.ccost_ic[i])
                    } else {
                        self.seq_node_cost_standard(u, gu, sc.ccost_ic[i])
                    };
                    sc.ccost_valid[i] = true;
                }
                let c = base_no_seq + sc.ccost[i];
                if is_cur_single {
                    cur_cost = c;
                }
                if c < best - 1e-9 {
                    best = c;
                    ba = g;
                    bb = -1;
                }
            }

            if allow_pairs {
                for i in 0..nc {
                    let g = sc.cand[i];
                    if eff_cnt(g) == 0 || eff_ns(g) < 0.2 {
                        continue;
                    }
                    let gu = g as usize;
                    for s in 0..s_cnt {
                        let (sy_g, se_g) = eff_sy_se(g, s);
                        sc.lam_a[s] = (sy_g + 0.25) / se_g;
                        sc.rel_a[s] = 1.0 / (sy_g + 0.5) + sys2;
                    }

                    // Copy-2 of g on branched GFA repeats
                    if self.is_branched[u] != 0 && (sc.clos0[i] + sc.clos1[i]) >= 1.0 {
                        let mut dc2 = 0.0;
                        for s in 0..s_cnt {
                            sc.lam2[s] = 2.0 * sc.lam_a[s];
                            let r = 1.0 / (alpha + sc.rel_a[s]);
                            dc2 += nb2_dev(self.y[ub + s], self.e_exp[ub + s] * sc.lam2[s], r);
                        }
                        let scg2 = self.scg_cost_fast_sub(u, gu, 2.0, scg_sub(g));
                        let base_c2 = dc2
                            + c2_pen
                            + beta_new * (2.0 - sc.clos0[i] - sc.clos1[i])
                            + sc.gain_n[i]
                            + sc.het[i]
                            + scg2;
                        let is_cur_c2 = g == a0_id && is_copy2;
                        if is_cur_c2 || base_c2 + sc.ccost_lb[i] < best - 1e-9 {
                            if !sc.ccost_valid[i] {
                                let cw = cav_w(g);
                                sc.ccost[i] = if cw > 0.0 {
                                    self.seq_node_cost_lazy_cav_w(u, gu, cw, sc.ccost_ic[i])
                                } else {
                                    self.seq_node_cost_standard(u, gu, sc.ccost_ic[i])
                                };
                                sc.ccost_valid[i] = true;
                            }
                            let c = base_c2 + sc.ccost[i];
                            if is_cur_c2 {
                                cur_cost = c;
                            }
                            if c < best - 1e-9 {
                                best = c;
                                ba = g;
                                bb = g;
                            }
                        }
                    }

                    // Shared pair {g, h}
                    if eff_ns(g) < 2.0 || (sc.clos0[i] + sc.clos1[i]) < 1.0 {
                        continue;
                    }
                    let mut scg_g_cached = f64::NAN;
                    for i2 in (i + 1)..nc {
                        let h = sc.cand[i2];
                        if eff_cnt(h) == 0 || eff_ns(h) < 2.0 || (sc.clos0[i2] + sc.clos1[i2]) < 1.0 {
                            continue;
                        }
                        let hu = h as usize;
                        let mut dp = 0.0;
                        for s in 0..s_cnt {
                            let (sy_h, se_h) = eff_sy_se(h, s);
                            let lb = (sy_h + 0.25) / se_h;
                            let rb_v = 1.0 / (sy_h + 0.5) + sys2;
                            sc.lam_b[s] = lb;
                            sc.rel_b[s] = rb_v;
                            let la = sc.lam_a[s];
                            let lt = la + lb;
                            let relv = (la * la * sc.rel_a[s] + lb * lb * rb_v) / (lt * lt).max(1e-18);
                            let r = 1.0 / (alpha + relv);
                            dp += nb2_dev(self.y[ub + s], self.e_exp[ub + s] * lt, r);
                        }
                        let dmin = if sc.dcost[i] < sc.dcost[i2] { sc.dcost[i] } else { sc.dcost[i2] };
                        let sis = Self::is_sister(g, h, sis_keys);
                        let margin = if sis
                            && sc.clos0[i] >= 1.0
                            && sc.clos1[i] >= 1.0
                            && sc.clos0[i2] >= 1.0
                            && sc.clos1[i2] >= 1.0
                        {
                            -through_tol
                        } else if self.is_branched[u] != 0 {
                            0.5
                        } else {
                            2.5
                        };
                        if dp >= dmin - margin {
                            continue;
                        }
                        if scg_g_cached.is_nan() {
                            scg_g_cached = self.scg_cost_fast_sub(u, gu, 1.0, scg_sub(g));
                        }
                        let scg_h = self.scg_cost_fast_sub(u, hu, 1.0, scg_sub(h));
                        let bg = if sis { self.beta[gu] } else { beta_new };
                        let bh = if sis { self.beta[hu] } else { beta_new };
                        let base_p = dp
                            + pair_pen
                            + bg * (2.0 - sc.clos0[i] - sc.clos1[i])
                            + bh * (2.0 - sc.clos0[i2] - sc.clos1[i2])
                            + sc.gain_n[i]
                            + sc.gain_n[i2]
                            + sc.het[i]
                            + sc.het[i2]
                            + scg_g_cached
                            + scg_h;
                        let is_cur_p = (g == a0_id && h == b0_id) || (g == b0_id && h == a0_id);
                        let lb_i = if sc.ccost_valid[i] { sc.ccost[i] } else { sc.ccost_lb[i] };
                        let lb_i2 = if sc.ccost_valid[i2] { sc.ccost[i2] } else { sc.ccost_lb[i2] };
                        let cc_lb = if lb_i < lb_i2 { lb_i } else { lb_i2 };
                        if !is_cur_p && base_p + cc_lb >= best - 1e-9 {
                            continue;
                        }
                        if !sc.ccost_valid[i] {
                            let cw = cav_w(g);
                            sc.ccost[i] = if cw > 0.0 {
                                self.seq_node_cost_lazy_cav_w(u, gu, cw, sc.ccost_ic[i])
                            } else {
                                self.seq_node_cost_standard(u, gu, sc.ccost_ic[i])
                            };
                            sc.ccost_valid[i] = true;
                        }
                        if !sc.ccost_valid[i2] {
                            let cw = cav_w(h);
                            sc.ccost[i2] = if cw > 0.0 {
                                self.seq_node_cost_lazy_cav_w(u, hu, cw, sc.ccost_ic[i2])
                            } else {
                                self.seq_node_cost_standard(u, hu, sc.ccost_ic[i2])
                            };
                            sc.ccost_valid[i2] = true;
                        }
                        let cc = if sc.ccost[i] < sc.ccost[i2] { sc.ccost[i] } else { sc.ccost[i2] };
                        let c = base_p + cc;
                        if is_cur_p {
                            cur_cost = c;
                        }
                        if c < best - 1e-9 {
                            best = c;
                            ba = g;
                            bb = h;
                        }
                    }
                }
            }
        }

        if cur_cost <= best + 1e-9 {
            ba = a0_id;
            bb = b0_id;
        }
        if ba != a0_id || bb != b0_id {
            return 2; // WANT_MOVE
        }
        // Check if pair share vector shr[u, :] would change even when staying in {a0, b0}
        if is_pair {
            let ok = eff_ns(a0_id) > 0.2 && eff_ns(b0_id) > 0.2;
            for s in 0..s_cnt {
                let nv = if ok {
                    let (sya, sea) = eff_sy_se(a0_id, s);
                    let (syb, seb) = eff_sy_se(b0_id, s);
                    let la = (sya + 0.25) / sea;
                    let lb = (syb + 0.25) / seb;
                    la / (la + lb)
                } else {
                    0.5
                };
                if self.shr[ub + s] != nv {
                    return 2; // shr_changed -> commit in Phase 2
                }
            }
        }
        1 // STAY_CLEAN
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn eval_commit_one_seq(
        &mut self,
        u: usize,
        cur_epoch: u64,
        sweep_start_epoch: u64,
        free_ids: &mut [i64],
        nfree: &mut i64,
        allow_pairs: bool,
        eta: f64,
        sis_keys: &[i64],
        check_clean: bool,
        sc: &mut FineScratch,
        sweep_dirty_polys: &mut Vec<usize>,
        nchg: &mut i64,
        df_tot: &mut f64,
    ) {
        let s_cnt = self.s_cnt;
        let alpha = self.p.alpha;
        let sys2 = self.p.sys_depth * self.p.sys_depth;
        let icap = self.p.h_island_cap;
        let kappa = self.p.kappa;
        let c2_pen = self.p.c2_pen;
        let pair_pen = self.p.pair_pen;
        let through_tol = self.p.pair_through_tol;
        let beta0 = self.p.beta0;
        let beta1 = self.p.beta1;
        let beta_max = self.p.beta_max;
        let kfrac = self.p.kfrac;
        let max_cand = (self.p.max_cand as usize).min(64);

        if check_clean {
            let ce = unsafe { *self.node_clean_epoch.get_unchecked(u) };
            if ce > 0 && *nfree > 0 {
                let a0_id = unsafe { *self.z1.get_unchecked(u) };
                let b0_id = unsafe { *self.z2.get_unchecked(u) };
                let mut dirty = unsafe { *self.poly_dirty_epoch.get_unchecked(a0_id as usize) } >= ce
                    || (b0_id >= 0 && unsafe { *self.poly_dirty_epoch.get_unchecked(b0_id as usize) } >= ce);
                if !dirty {
                    'nbr_chk: for side in 0..2 {
                        let e = 2 * u + side;
                        let p0 = unsafe { *self.adj_ptr.get_unchecked(e) } as usize;
                        let p1 = unsafe { *self.adj_ptr.get_unchecked(e + 1) } as usize;
                        for j in p0..p1 {
                            let v = (unsafe { *self.adj_end.get_unchecked(j) } >> 1) as usize;
                            if v == u {
                                continue;
                            }
                            if unsafe { *self.node_moved_epoch.get_unchecked(v) } >= ce {
                                dirty = true;
                                break 'nbr_chk;
                            }
                            let zv1 = unsafe { *self.z1.get_unchecked(v) } as usize;
                            if unsafe { *self.poly_dirty_epoch.get_unchecked(zv1) } >= ce {
                                dirty = true;
                                break 'nbr_chk;
                            }
                            let zv2 = unsafe { *self.z2.get_unchecked(v) };
                            if zv2 >= 0 && unsafe { *self.poly_dirty_epoch.get_unchecked(zv2 as usize) } >= ce {
                                dirty = true;
                                break 'nbr_chk;
                            }
                        }
                    }
                }
                if !dirty && eta > 0.0 {
                    let fp0 = self.fb_ptr[u] as usize;
                    let fp1 = self.fb_ptr[u + 1] as usize;
                    for j in fp0..fp1 {
                        let pn = self.fb_nb[j] as usize;
                        if self.node_moved_epoch[pn] >= ce {
                            dirty = true;
                            break;
                        }
                    }
                }
                if !dirty {
                    return;
                }
            }
        }

        let a0_id = self.z1[u];
        let b0_id = self.z2[u];
        let a0_u = a0_id as usize;

        let lazy = b0_id < 0;
        let a0_cnt_cav = if lazy { self.cnt[a0_u] - 1 } else { 0 };
        if !lazy {
            self.node_stats_mut(u, a0_u, b0_id, -1.0);
        }

        let mut nc = 0usize;
        sc.cand[nc] = a0_id;
        nc += 1;
        if b0_id >= 0 && b0_id != a0_id {
            sc.cand[nc] = b0_id;
            nc += 1;
        }
        for pas in 0..2 {
            for side in 0..2 {
                let e = 2 * u + side;
                let p0 = self.adj_ptr[e] as usize;
                let p1 = self.adj_ptr[e + 1] as usize;
                for j in p0..p1 {
                    let is_gfa = self.adj_w[j] >= 1.0;
                    if (pas == 0) != is_gfa {
                        continue;
                    }
                    let v = (self.adj_end[j] >> 1) as usize;
                    if v == u {
                        continue;
                    }
                    for t in 0..2 {
                        let h = if t == 0 { self.z1[v] } else { self.z2[v] };
                        if h < 0 {
                            continue;
                        }
                        let mut found = false;
                        for i in 0..nc {
                            if sc.cand[i] == h {
                                found = true;
                                break;
                            }
                        }
                        if !found && nc < max_cand {
                            sc.cand[nc] = h;
                            nc += 1;
                        }
                    }
                }
            }
        }

        self.z1[u] = -2;
        self.z2[u] = -2;

        let eff_cnt = |g: i64| -> i64 {
            if lazy && g == a0_id {
                a0_cnt_cav
            } else {
                self.cnt[g as usize]
            }
        };
        let eff_ns = |g: i64| -> f64 {
            if lazy && g == a0_id {
                self.ns[a0_u] - 1.0
            } else {
                self.ns[g as usize]
            }
        };

        for i in 0..nc {
            let g = sc.cand[i];
            let gu = g as usize;
            sc.gain_n[i] = 0.0;
            if eff_cnt(g) > 0 {
                let c0 = self.closure_end(2 * u, g, u);
                let c1 = self.closure_end(2 * u + 1, g, u);
                sc.clos0[i] = c0;
                sc.clos1[i] = c1;
                let ic = if (c0 + c1) > 0.0 { icap } else { 3.0 * icap };
                sc.ccost_ic[i] = ic;
                let is_cav = lazy && g == a0_id;
                let sn_g = if is_cav { self.sn[a0_u] - self.tnf_n[u] } else { self.sn[gu] };
                let sw_g = if is_cav { self.sw[a0_u] - self.emb_w[u] } else { self.sw[gu] };
                sc.ccost_lb[i] = self.seq_node_cost_lb(u, sn_g, sw_g, ic);
                sc.ccost_valid[i] = false;
                sc.ccost[i] = 0.0;
            } else {
                sc.clos0[i] = 0.0;
                sc.clos1[i] = 0.0;
                sc.ccost_ic[i] = icap;
                sc.ccost_lb[i] = 0.0;
                sc.ccost_valid[i] = true;
                sc.ccost[i] = 0.0;
            }
            let mut hi = 0.0;
            if eta > 0.0 {
                let fp0 = self.fb_ptr[u] as usize;
                let fp1 = self.fb_ptr[u + 1] as usize;
                for j in fp0..fp1 {
                    let pn = self.fb_nb[j] as usize;
                    if self.z1[pn] == g || self.z2[pn] == g {
                        hi += eta;
                    }
                }
            }
            sc.het[i] = hi;
        }

        for side in 0..2 {
            let e = 2 * u + side;
            let p0 = self.adj_ptr[e] as usize;
            let p1 = self.adj_ptr[e + 1] as usize;
            for j in p0..p1 {
                let ep = self.adj_end[j] as usize;
                let v = ep >> 1;
                if v == u {
                    continue;
                }
                let w = self.adj_w[j];
                for t in 0..2 {
                    let h = if t == 0 { self.z1[v] } else { self.z2[v] };
                    if h < 0 || (t == 1 && h == self.z1[v]) {
                        continue;
                    }
                    let mut ci = usize::MAX;
                    for i in 0..nc {
                        if sc.cand[i] == h {
                            ci = i;
                            break;
                        }
                    }
                    if ci == usize::MAX {
                        continue;
                    }
                    let clx = self.closure_end(ep, h, u);
                    if w > clx {
                        sc.gain_n[ci] += self.beta[h as usize] * (clx - w);
                    }
                }
            }
        }

        let ub = u * s_cnt;
        let mut ck = 0.0;
        for s in 0..s_cnt {
            ck += (self.y[ub + s] + 0.25) / self.e_exp[ub + s];
        }
        let beta_new = (beta0 + beta1 * ck * kfrac).min(beta_max);

        for i in 0..nc {
            let g = sc.cand[i];
            let gu = g as usize;
            if eff_cnt(g) > 0 && eff_ns(g) > 0.2 {
                let gb = gu * s_cnt;
                let is_cav_a0 = lazy && g == a0_id;
                let mut dc = 0.0;
                for s in 0..s_cnt {
                    let sy_g = if is_cav_a0 {
                        (self.sy[gb + s] - self.y[ub + s]).max(0.0)
                    } else {
                        self.sy[gb + s].max(0.0)
                    };
                    let se_g = if is_cav_a0 {
                        (self.se[gb + s] - self.e_exp[ub + s]).max(1e-9)
                    } else {
                        self.se[gb + s].max(1e-9)
                    };
                    let lam = (sy_g + 0.25) / se_g;
                    let relv = 1.0 / (sy_g + 0.5) + sys2;
                    let r = 1.0 / (alpha + relv);
                    dc += nb2_dev(self.y[ub + s], self.e_exp[ub + s] * lam, r);
                }
                sc.dcost[i] = dc;
            } else {
                sc.dcost[i] = self.pen_new_d[u];
            }
        }

        let mut best = 1e300_f64;
        let mut ba: i64 = -1;
        let mut bb: i64 = -1;
        let mut cur_cost = 1e300_f64;
        let a0_empty = eff_cnt(a0_id) == 0;
        let newlab = if a0_empty { a0_id } else { -1 };
        let dnew = self.pen_new_d[u] + 2.0 * beta_new + kappa;
        if newlab >= 0 || *nfree > 0 {
            best = dnew;
            ba = if newlab >= 0 { newlab } else { -9 };
            bb = -1;
            if b0_id < 0 && a0_empty {
                cur_cost = dnew;
            }
        }

        let mut fast_nc1_done = false;
        if nc == 1 && lazy && !a0_empty {
            let scg1 = self.scg_cost_fast(u, a0_u, 1.0, true);
            let tail0 = beta_new * (2.0 - sc.clos0[0] - sc.clos1[0]) + sc.gain_n[0] + sc.het[0];
            let c1_ns = sc.dcost[0] + tail0 + scg1;
            let mut best_ns = c1_ns;
            let mut c2_wins = false;
            if allow_pairs && self.is_branched[u] != 0 && (sc.clos0[0] + sc.clos1[0]) >= 1.0 && eff_ns(a0_id) >= 0.2 {
                let gb = a0_u * s_cnt;
                let mut dc2 = 0.0;
                for s in 0..s_cnt {
                    let sy_g = (self.sy[gb + s] - self.y[ub + s]).max(0.0);
                    let se_g = (self.se[gb + s] - self.e_exp[ub + s]).max(1e-9);
                    let lam = (sy_g + 0.25) / se_g;
                    let relv = 1.0 / (sy_g + 0.5) + sys2;
                    let r = 1.0 / (alpha + relv);
                    dc2 += nb2_dev(self.y[ub + s], self.e_exp[ub + s] * (2.0 * lam), r);
                }
                let scg2 = self.scg_cost_fast(u, a0_u, 2.0, true);
                let c2_ns = dc2 + c2_pen + tail0 + scg2;
                if c2_ns < c1_ns - 1e-9 {
                    best_ns = c2_ns;
                    c2_wins = true;
                }
            }
            if best_ns + sc.ccost_ic[0] <= dnew + 1e-9 {
                cur_cost = c1_ns;
                best = best_ns;
                ba = a0_id;
                bb = if c2_wins { a0_id } else { -1 };
                fast_nc1_done = true;
            }
        }

        if !fast_nc1_done {
            for i in 0..nc {
                let g = sc.cand[i];
                if eff_cnt(g) == 0 {
                    continue;
                }
                let gu = g as usize;
                let is_cur_single = g == a0_id && b0_id < 0;
                let scg_c = self.scg_cost_fast(u, gu, 1.0, lazy && g == a0_id);
                let base_no_seq = sc.dcost[i]
                    + beta_new * (2.0 - sc.clos0[i] - sc.clos1[i])
                    + sc.gain_n[i]
                    + sc.het[i]
                    + scg_c;
                if !is_cur_single && base_no_seq + sc.ccost_lb[i] >= best - 1e-9 {
                    continue;
                }
                if !sc.ccost_valid[i] {
                    sc.ccost[i] = if lazy && g == a0_id {
                        self.seq_node_cost_lazy_cav(u, a0_u, sc.ccost_ic[i])
                    } else {
                        self.seq_node_cost_standard(u, gu, sc.ccost_ic[i])
                    };
                    sc.ccost_valid[i] = true;
                }
                let c = base_no_seq + sc.ccost[i];
                if is_cur_single {
                    cur_cost = c;
                }
                if c < best - 1e-9 {
                    best = c;
                    ba = g;
                    bb = -1;
                }
            }

            if allow_pairs {
                for i in 0..nc {
                    let g = sc.cand[i];
                    if eff_cnt(g) == 0 || eff_ns(g) < 0.2 {
                        continue;
                    }
                    let gu = g as usize;
                    let gb = gu * s_cnt;
                    let is_cav_g = lazy && g == a0_id;
                    for s in 0..s_cnt {
                        let sy_g = if is_cav_g {
                            (self.sy[gb + s] - self.y[ub + s]).max(0.0)
                        } else {
                            self.sy[gb + s].max(0.0)
                        };
                        let se_g = if is_cav_g {
                            (self.se[gb + s] - self.e_exp[ub + s]).max(1e-9)
                        } else {
                            self.se[gb + s].max(1e-9)
                        };
                        sc.lam_a[s] = (sy_g + 0.25) / se_g;
                        sc.rel_a[s] = 1.0 / (sy_g + 0.5) + sys2;
                    }

                    if self.is_branched[u] != 0 && (sc.clos0[i] + sc.clos1[i]) >= 1.0 {
                        let mut dc2 = 0.0;
                        for s in 0..s_cnt {
                            sc.lam2[s] = 2.0 * sc.lam_a[s];
                            let r = 1.0 / (alpha + sc.rel_a[s]);
                            dc2 += nb2_dev(self.y[ub + s], self.e_exp[ub + s] * sc.lam2[s], r);
                        }
                        let scg2 = self.scg_cost_fast(u, gu, 2.0, is_cav_g);
                        let base_c2 = dc2
                            + c2_pen
                            + beta_new * (2.0 - sc.clos0[i] - sc.clos1[i])
                            + sc.gain_n[i]
                            + sc.het[i]
                            + scg2;
                        let is_cur_c2 = g == a0_id && b0_id == a0_id;
                        if is_cur_c2 || base_c2 + sc.ccost_lb[i] < best - 1e-9 {
                            if !sc.ccost_valid[i] {
                                sc.ccost[i] = if is_cav_g {
                                    self.seq_node_cost_lazy_cav(u, a0_u, sc.ccost_ic[i])
                                } else {
                                    self.seq_node_cost_standard(u, gu, sc.ccost_ic[i])
                                };
                                sc.ccost_valid[i] = true;
                            }
                            let c = base_c2 + sc.ccost[i];
                            if is_cur_c2 {
                                cur_cost = c;
                            }
                            if c < best - 1e-9 {
                                best = c;
                                ba = g;
                                bb = g;
                            }
                        }
                    }

                    if eff_ns(g) < 2.0 || (sc.clos0[i] + sc.clos1[i]) < 1.0 {
                        continue;
                    }
                    let mut scg_g_cached = f64::NAN;
                    for i2 in (i + 1)..nc {
                        let h = sc.cand[i2];
                        if eff_cnt(h) == 0 || eff_ns(h) < 2.0 || (sc.clos0[i2] + sc.clos1[i2]) < 1.0 {
                            continue;
                        }
                        let hu = h as usize;
                        let hb = hu * s_cnt;
                        let is_cav_h = lazy && h == a0_id;
                        let mut dp = 0.0;
                        for s in 0..s_cnt {
                            let sy_h = if is_cav_h {
                                (self.sy[hb + s] - self.y[ub + s]).max(0.0)
                            } else {
                                self.sy[hb + s].max(0.0)
                            };
                            let se_h = if is_cav_h {
                                (self.se[hb + s] - self.e_exp[ub + s]).max(1e-9)
                            } else {
                                self.se[hb + s].max(1e-9)
                            };
                            let lb = (sy_h + 0.25) / se_h;
                            let rb_v = 1.0 / (sy_h + 0.5) + sys2;
                            sc.lam_b[s] = lb;
                            sc.rel_b[s] = rb_v;
                            let la = sc.lam_a[s];
                            let lt = la + lb;
                            let relv = (la * la * sc.rel_a[s] + lb * lb * rb_v) / (lt * lt).max(1e-18);
                            let r = 1.0 / (alpha + relv);
                            dp += nb2_dev(self.y[ub + s], self.e_exp[ub + s] * lt, r);
                        }
                        let dmin = if sc.dcost[i] < sc.dcost[i2] { sc.dcost[i] } else { sc.dcost[i2] };
                        let sis = Self::is_sister(g, h, sis_keys);
                        let margin = if sis
                            && sc.clos0[i] >= 1.0
                            && sc.clos1[i] >= 1.0
                            && sc.clos0[i2] >= 1.0
                            && sc.clos1[i2] >= 1.0
                        {
                            -through_tol
                        } else if self.is_branched[u] != 0 {
                            0.5
                        } else {
                            2.5
                        };
                        if dp >= dmin - margin {
                            continue;
                        }
                        if scg_g_cached.is_nan() {
                            scg_g_cached = self.scg_cost_fast(u, gu, 1.0, is_cav_g);
                        }
                        let scg_h = self.scg_cost_fast(u, hu, 1.0, is_cav_h);
                        let bg = if sis { self.beta[gu] } else { beta_new };
                        let bh = if sis { self.beta[hu] } else { beta_new };
                        let base_p = dp
                            + pair_pen
                            + bg * (2.0 - sc.clos0[i] - sc.clos1[i])
                            + bh * (2.0 - sc.clos0[i2] - sc.clos1[i2])
                            + sc.gain_n[i]
                            + sc.gain_n[i2]
                            + sc.het[i]
                            + sc.het[i2]
                            + scg_g_cached
                            + scg_h;
                        let is_cur_p = (g == a0_id && h == b0_id) || (g == b0_id && h == a0_id);
                        let lb_i = if sc.ccost_valid[i] { sc.ccost[i] } else { sc.ccost_lb[i] };
                        let lb_i2 = if sc.ccost_valid[i2] { sc.ccost[i2] } else { sc.ccost_lb[i2] };
                        let cc_lb = if lb_i < lb_i2 { lb_i } else { lb_i2 };
                        if !is_cur_p && base_p + cc_lb >= best - 1e-9 {
                            continue;
                        }
                        if !sc.ccost_valid[i] {
                            sc.ccost[i] = if is_cav_g {
                                self.seq_node_cost_lazy_cav(u, a0_u, sc.ccost_ic[i])
                            } else {
                                self.seq_node_cost_standard(u, gu, sc.ccost_ic[i])
                            };
                            sc.ccost_valid[i] = true;
                        }
                        if !sc.ccost_valid[i2] {
                            sc.ccost[i2] = if is_cav_h {
                                self.seq_node_cost_lazy_cav(u, a0_u, sc.ccost_ic[i2])
                            } else {
                                self.seq_node_cost_standard(u, hu, sc.ccost_ic[i2])
                            };
                            sc.ccost_valid[i2] = true;
                        }
                        let cc = if sc.ccost[i] < sc.ccost[i2] { sc.ccost[i] } else { sc.ccost[i2] };
                        let c = base_p + cc;
                        if is_cur_p {
                            cur_cost = c;
                        }
                        if c < best - 1e-9 {
                            best = c;
                            ba = g;
                            bb = h;
                        }
                    }
                }
            }
        }

        if cur_cost <= best + 1e-9 {
            ba = a0_id;
            bb = b0_id;
        } else if ba == -9 {
            let mut got: i64 = -1;
            while *nfree > 0 {
                *nfree -= 1;
                let cid = free_ids[*nfree as usize];
                if eff_cnt(cid) == 0 {
                    got = cid;
                    break;
                }
            }
            if got < 0 {
                ba = a0_id;
                bb = b0_id;
            } else {
                ba = got;
                bb = -1;
                self.beta[got as usize] = beta_new;
            }
        }

        let moved = ba != a0_id || bb != b0_id;
        if moved {
            *nchg += 1;
            if cur_cost < 1e299 {
                *df_tot += best - cur_cost;
            }
            self.node_moved_epoch[u] = cur_epoch;
            self.node_clean_epoch[u] = 0;
        } else {
            self.node_clean_epoch[u] = cur_epoch;
        }

        self.z1[u] = ba;
        self.z2[u] = bb;

        if lazy {
            if moved {
                self.node_stats_mut(u, a0_u, -1, -1.0);
                if bb >= 0 && bb != ba {
                    self.set_share_one(u, ba as usize, bb as usize);
                }
                self.node_stats_mut(u, ba as usize, bb, 1.0);
                for g_touch in [a0_u, ba as usize] {
                    if self.poly_dirty_epoch[g_touch] < sweep_start_epoch {
                        sweep_dirty_polys.push(g_touch);
                    }
                    self.poly_dirty_epoch[g_touch] = cur_epoch;
                }
                if bb >= 0 && bb != ba {
                    let bbu = bb as usize;
                    if self.poly_dirty_epoch[bbu] < sweep_start_epoch {
                        sweep_dirty_polys.push(bbu);
                    }
                    self.poly_dirty_epoch[bbu] = cur_epoch;
                }
                if self.cnt[a0_u] == 0 && a0_id != ba && a0_id != bb {
                    if (*nfree as usize) < free_ids.len() {
                        free_ids[*nfree as usize] = a0_id;
                        *nfree += 1;
                    }
                }
            }
        } else {
            let mut shr_changed = false;
            if bb >= 0 && bb != ba {
                shr_changed = self.set_share_one(u, ba as usize, bb as usize);
            }
            self.node_stats_mut(u, ba as usize, bb, 1.0);
            if moved || shr_changed {
                if shr_changed && !moved {
                    self.node_clean_epoch[u] = 0;
                }
                for g_touch in [a0_id, b0_id, ba, bb] {
                    if g_touch >= 0 {
                        let gu = g_touch as usize;
                        if self.poly_dirty_epoch[gu] < sweep_start_epoch {
                            sweep_dirty_polys.push(gu);
                        }
                        self.poly_dirty_epoch[gu] = cur_epoch;
                    }
                }
            }
            for t in 0..2 {
                let h = if t == 0 { a0_id } else { b0_id };
                if h >= 0 && self.cnt[h as usize] == 0 && h != ba && h != bb {
                    if (*nfree as usize) < free_ids.len() {
                        free_ids[*nfree as usize] = h;
                        *nfree += 1;
                    }
                }
            }
        }
    }

    pub fn fine_sweep(
        &mut self,
        order: &[i64],
        free_ids: &mut [i64],
        nfree: &mut i64,
        allow_pairs: bool,
        eta: f64,
        sis_keys: &[i64],
    ) -> (i64, f64) {
        let s_cnt = self.s_cnt;
        // Signature check: if sweep mode (allow_pairs, eta, sis_keys) changed, reset clean epochs
        let mut sis_hash: u64 = 0xcbf2_9ce4_8422_2325u64;
        for &k in sis_keys {
            sis_hash ^= k as u64;
            sis_hash = sis_hash.wrapping_mul(0x100_0000_01b3u64);
        }
        let sig = (allow_pairs, eta.to_bits(), sis_hash);
        if sig != self.last_sweep_sig {
            self.node_clean_epoch.fill(0);
            self.last_sweep_sig = sig;
        }
        self.epoch += 1;
        let sweep_start_epoch = self.epoch;

        let mut nchg: i64 = 0;
        let mut df_tot: f64 = 0.0;
        let mut sweep_dirty_polys: Vec<usize> = Vec::with_capacity(4096);
        let mut sc = FineScratch::new(s_cnt);

        let nt_max = resolve_threads(self.p.threads);
        // Default exact Gauss-Seidel fine_sweep guarantees 100% thread-count invariance (1T == 14T == Python)
        // and matches c19's exact trajectory while fast_local_move + dirty-epoch skipping keep it ~17s on 4.2M
        // nodes (all coarse merge/kNN/completion/overlap/walk/TNF/graph kernels run full multi-core!).
        // Opt in to speculative parallel batching via BM_ONEPHASE_SPECULATIVE_FINE=1 if desired.
        let use_speculative = std::env::var("BM_ONEPHASE_SPECULATIVE_FINE").as_deref() == Ok("1");
        if !use_speculative || nt_max <= 1 || order.len() < 4096 {
            let cur_epoch = sweep_start_epoch;
            for &u_i64 in order {
                self.eval_commit_one_seq(
                    u_i64 as usize,
                    cur_epoch,
                    sweep_start_epoch,
                    free_ids,
                    nfree,
                    allow_pairs,
                    eta,
                    sis_keys,
                    true,
                    &mut sc,
                    &mut sweep_dirty_polys,
                    &mut nchg,
                    &mut df_tot,
                );
            }
        } else {
            // 36-core Speculative-Parallel Batch Coordinate Descent:
            // Deterministic adaptive batching based on probe mover rate.
            let n_ord = order.len();
            let mut pos = 0usize;
            let mut cur_batch_sz = 4096usize;
            let mut is_probe = true;

            while pos < n_ord {
                let end = (pos + cur_batch_sz).min(n_ord);
                let batch = &order[pos..end];
                let blen = batch.len();
                let check_clean = *nfree > 0;
                let nt = nt_max.min(((blen + 255) / 256).max(1));

                // Phase 1: Pure `&self` multi-core read-only scan across all `nt` cores
                let mut per_thread: Vec<(Vec<u32>, Vec<u32>)> = (0..nt)
                    .map(|_| (Vec::new(), Vec::new()))
                    .collect();
                {
                    let solver_ref: &SolverCtx = &*self;
                    let chunk = (blen + nt - 1) / nt;
                    thread::scope(|s| {
                        for (t, slot) in per_thread.iter_mut().enumerate() {
                            let i0 = (t * chunk).min(blen);
                            let i1 = ((t + 1) * chunk).min(blen);
                            if i0 >= i1 {
                                continue;
                            }
                            let sub = &batch[i0..i1];
                            s.spawn(move || {
                                let mut tsc = FineScratch::new(s_cnt);
                                let mut movers: Vec<u32> = Vec::with_capacity(64);
                                let mut stayed: Vec<u32> = Vec::with_capacity(sub.len() / 4 + 16);
                                for &u_i64 in sub {
                                    let u = u_i64 as usize;
                                    match solver_ref.eval_node_readonly(
                                        u,
                                        allow_pairs,
                                        eta,
                                        sis_keys,
                                        true, // check split-to-new optimistically; Phase 2 enforces live *nfree
                                        check_clean,
                                        &mut tsc,
                                    ) {
                                        1 => stayed.push(u as u32),
                                        2 => movers.push(u as u32),
                                        _ => {}
                                    }
                                }
                                *slot = (movers, stayed);
                            });
                        }
                    });
                }

                // Count total movers in this batch
                let mut total_movers = 0usize;
                for (mv, _) in &per_thread {
                    total_movers += mv.len();
                }

                // Phase 2: Deterministic single-core commit in exact `order` sequence
                self.epoch += 1;
                let batch_epoch = self.epoch;
                for (_, stayed) in &per_thread {
                    for &u32v in stayed {
                        self.node_clean_epoch[u32v as usize] = batch_epoch;
                    }
                }
                if total_movers > 0 {
                    for (movers, _) in &per_thread {
                        for &u32v in movers {
                            self.eval_commit_one_seq(
                                u32v as usize,
                                batch_epoch,
                                sweep_start_epoch,
                                free_ids,
                                nfree,
                                allow_pairs,
                                eta,
                                sis_keys,
                                false,
                                &mut sc,
                                &mut sweep_dirty_polys,
                                &mut nchg,
                                &mut df_tot,
                            );
                        }
                    }
                }

                pos = end;
                if is_probe {
                    is_probe = false;
                    // Cold-start (>25% movers): run exact sequential Gauss-Seidel for the rest of this sweep!
                    if total_movers * 4 > blen {
                        self.epoch += 1;
                        let seq_epoch = self.epoch;
                        for &u_i64 in &order[pos..] {
                            self.eval_commit_one_seq(
                                u_i64 as usize,
                                seq_epoch,
                                sweep_start_epoch,
                                free_ids,
                                nfree,
                                allow_pairs,
                                eta,
                                sis_keys,
                                true,
                                &mut sc,
                                &mut sweep_dirty_polys,
                                &mut nchg,
                                &mut df_tot,
                            );
                        }
                        break;
                    } else if total_movers * 20 > blen {
                        // Moderate activity (5%..25% movers): tight batch size
                        cur_batch_sz = 8192;
                    } else {
                        // Converging / steady state (<=5% movers, 90%+ of sweeps): wide 36-core batches
                        cur_batch_sz = if n_ord >= 500_000 { 65536 } else { 32768 };
                    }
                } else if total_movers * 4 > blen {
                    cur_batch_sz = 8192;
                }
            }
        }

        // Refresh beta ONLY for polymers modified in this sweep (O(nchg) instead of O(G)!)
        if !sweep_dirty_polys.is_empty() {
            self.epoch += 1;
            let end_epoch = self.epoch;
            for g in sweep_dirty_polys {
                let nb = self.compute_beta_one(g);
                if nb != self.beta[g] {
                    self.beta[g] = nb;
                    self.poly_dirty_epoch[g] = end_epoch;
                }
            }
        }
        (nchg, df_tot)
    }

    /// Compute active node list for `run_fine` (exact match: `has_edge | (CNT[z1] > 1) | (z2 >= 0)`).
    pub fn active_fine_nodes(&self) -> Vec<i64> {
        let mut out = Vec::with_capacity(self.n / 2);
        for u in 0..self.n {
            if self.has_edge[u] != 0 || self.cnt[self.z1[u] as usize] > 1 || self.z2[u] >= 0 {
                out.push(u as i64);
            }
        }
        out
    }

    /// Snapshot `(z1, z2)` for `c14` Leiden `fast_local_move` (zero Python allocation/copy overhead).
    pub fn snapshot_z(&mut self) {
        self.snap_z1.resize(self.n, 0);
        self.snap_z2.resize(self.n, 0);
        self.snap_z1.copy_from_slice(&self.z1);
        self.snap_z2.copy_from_slice(&self.z2);
    }

    /// Exact `c14` Leiden `fast_local_move` active subset: active nodes that either changed `(z1, z2)`
    /// since `snapshot_z()` OR share a topology edge with a node that changed.
    pub fn active_fine_nodes_flm(&self) -> Vec<i64> {
        if self.snap_z1.len() != self.n || self.snap_z2.len() != self.n {
            return self.active_fine_nodes();
        }
        let n = self.n;
        let mut work = vec![0u8; n];
        let mut n_moved = 0usize;
        for u in 0..n {
            if self.z1[u] != self.snap_z1[u] || self.z2[u] != self.snap_z2[u] {
                n_moved += 1;
                work[u] = 1;
                for side in 0..2 {
                    let e = 2 * u + side;
                    let p0 = self.adj_ptr[e] as usize;
                    let p1 = self.adj_ptr[e + 1] as usize;
                    for j in p0..p1 {
                        let v = (unsafe { *self.adj_end.get_unchecked(j) } >> 1) as usize;
                        work[v] = 1;
                    }
                }
            }
        }
        if n_moved == 0 {
            return Vec::new();
        }
        let mut out = Vec::with_capacity((n_moved * 4).min(n));
        for u in 0..n {
            if work[u] != 0 && (self.has_edge[u] != 0 || self.cnt[self.z1[u] as usize] > 1 || self.z2[u] >= 0) {
                out.push(u as i64);
            }
        }
        out
    }

    /// Compute `sister_keys(st, min_bub=5)` identically to `engine.sister_keys`.
    pub fn sister_keys(&self, min_bub: usize) -> Vec<i64> {
        if self.fb_v1.is_empty() {
            return Vec::new();
        }
        let mut keys: Vec<i64> = Vec::with_capacity(self.fb_v1.len());
        for (&u1, &u2) in self.fb_v1.iter().zip(self.fb_v2.iter()) {
            let a = self.z1[u1 as usize];
            let b = self.z1[u2 as usize];
            if a >= 0 && b >= 0 && a != b {
                let (lo, hi) = if a < b { (a, b) } else { (b, a) };
                keys.push(lo * 4_294_967_296 + hi);
            }
        }
        keys.sort_unstable();
        let mut out = Vec::new();
        let mut i = 0;
        while i < keys.len() {
            let k = keys[i];
            let mut j = i + 1;
            while j < keys.len() && keys[j] == k {
                j += 1;
            }
            if (j - i) >= min_bub {
                out.push(k);
            }
            i = j;
        }
        out
    }

    /// Multi-core exact replacement for `_graph_merge_cands` + deduplication by `(lo, hi)`.
    /// Returns `(uk_lo, uk_hi, gain, gain_b, openv, uk_keys)` sorted by `key = lo * G + hi`.
    pub fn graph_merge_cands_par(&self) -> (Vec<i64>, Vec<i64>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<i64>) {
        let n = self.n;
        let g_cap = self.g_cap;
        let g_i64 = g_cap as i64;
        let nt = resolve_threads(self.p.threads).min(n.max(1));
        let chunk = (n + nt - 1) / nt;

        let z1 = &self.z1;
        let z2 = &self.z2;
        let adj_ptr = &self.adj_ptr;
        let adj_end = &self.adj_end;
        let adj_w = &self.adj_w;
        let beta = &self.beta;

        struct ChunkOut {
            edges: Vec<(i64, f64, f64)>, // (key, dw, bg*dw)
            opens: Vec<(u32, f64)>,      // (g, open_inc)
        }

        let mut parts: Vec<ChunkOut> = Vec::with_capacity(nt);
        thread::scope(|s| {
            let mut handles = Vec::with_capacity(nt);
            for t in 0..nt {
                let u0 = (t * chunk).min(n);
                let u1 = ((t + 1) * chunk).min(n);
                handles.push(s.spawn(move || {
                    let mut edges: Vec<(i64, f64, f64)> = Vec::new();
                    let mut opens: Vec<(u32, f64)> = Vec::with_capacity(u1 - u0);
                    for u in u0..u1 {
                        if adj_ptr[2 * u] == adj_ptr[2 * u + 2] {
                            let g0 = z1[u];
                            if g0 >= 0 {
                                opens.push((g0 as u32, 2.0));
                            }
                            continue;
                        }
                        for slot in 0..2 {
                            let g = if slot == 0 { z1[u] } else { z2[u] };
                            if g < 0 || (slot == 1 && g == z1[u]) {
                                continue;
                            }
                            let bg = beta[g as usize];
                            for side in 0..2 {
                                let e = 2 * u + side;
                                let p0 = adj_ptr[e] as usize;
                                let p1 = adj_ptr[e + 1] as usize;
                                let mut cl = 0.0f64;
                                for j in p0..p1 {
                                    let v = (adj_end[j] >> 1) as usize;
                                    if v == u {
                                        continue;
                                    }
                                    if z1[v] == g || z2[v] == g {
                                        let w = adj_w[j];
                                        if w > cl {
                                            cl = w;
                                            if cl >= 1.0 {
                                                break;
                                            }
                                        }
                                    }
                                }
                                if cl >= 1.0 {
                                    continue;
                                }
                                opens.push((g as u32, 1.0 - cl));
                                for j in p0..p1 {
                                    let v = (adj_end[j] >> 1) as usize;
                                    if v == u {
                                        continue;
                                    }
                                    let w = adj_w[j];
                                    if w <= cl {
                                        continue;
                                    }
                                    for t2 in 0..2 {
                                        let h = if t2 == 0 { z1[v] } else { z2[v] };
                                        if h < 0 || h == g || (t2 == 1 && h == z1[v]) {
                                            continue;
                                        }
                                        let (lo, hi) = if g < h { (g, h) } else { (h, g) };
                                        let dw = w - cl;
                                        edges.push((lo * g_i64 + hi, dw, bg * dw));
                                    }
                                }
                            }
                        }
                    }
                    ChunkOut { edges, opens }
                }));
            }
            for h in handles {
                parts.push(h.join().unwrap());
            }
        });

        let mut openv = vec![0.0f64; g_cap];
        let mut tot_e = 0usize;
        for p in &parts {
            tot_e += p.edges.len();
            for &(g, v) in &p.opens {
                openv[g as usize] += v;
            }
        }
        let mut all_edges: Vec<(i64, f64, f64)> = Vec::with_capacity(tot_e);
        for mut p in parts {
            all_edges.append(&mut p.edges);
        }
        all_edges.sort_by_key(|e| e.0);

        let mut uk_lo = Vec::new();
        let mut uk_hi = Vec::new();
        let mut gain = Vec::new();
        let mut gain_b = Vec::new();
        let mut uk_keys = Vec::new();
        let mut i = 0;
        while i < all_edges.len() {
            let k = all_edges[i].0;
            let mut sg = all_edges[i].1;
            let mut sgb = all_edges[i].2;
            let mut j = i + 1;
            while j < all_edges.len() && all_edges[j].0 == k {
                sg += all_edges[j].1;
                sgb += all_edges[j].2;
                j += 1;
            }
            uk_keys.push(k);
            uk_lo.push(k / g_i64);
            uk_hi.push(k % g_i64);
            gain.push(sg);
            gain_b.push(sgb);
            i = j;
        }
        (uk_lo, uk_hi, gain, gain_b, openv, uk_keys)
    }

    /// Apple Silicon AMX (`cblas_sgemm`) + multi-core exact `_knn_candidates`.
    pub fn knn_candidates_par(&self, exclude_keys: &[i64]) -> (Vec<i64>, Vec<i64>) {
        let g_cap = self.g_cap;
        let g_i64 = g_cap as i64;
        let s_cnt = self.s_cnt;
        let de = self.de;
        let use_e = self.p.emb_active != 0;

        let mut act: Vec<usize> = Vec::new();
        for g in 0..g_cap {
            if self.cnt[g] > 0 && self.bp[g] >= self.p.min_merge_bp && self.ns[g] > 0.2 && self.sn[g] > 0.0 {
                act.push(g);
            }
        }
        let m = act.len();
        if m <= 1 {
            return (Vec::new(), Vec::new());
        }

        // Pack SP[m, 136], md_s[m, S], md2[m], Zh[m, De], has_e[m]
        let d_scale = (0.08 / self.p.sys_depth.max(0.05)) as f32;
        let mut sp = vec![0.0f32; m * 136];
        let mut md_s = vec![0.0f32; m * s_cnt];
        let mut md2 = vec![0.0f32; m];
        let mut zh_a = if use_e { vec![0.0f32; m * de] } else { Vec::new() };
        let mut has_e = if use_e { vec![0u8; m] } else { Vec::new() };

        for (idx, &g) in act.iter().enumerate() {
            sp[idx * 136..(idx + 1) * 136].copy_from_slice(&self.spg[g * 136..(g + 1) * 136]);
            for s in 0..s_cnt {
                let v = (((self.sy[g * s_cnt + s] + 0.25) / self.se[g * s_cnt + s].max(1e-9)).ln() as f32) * d_scale;
                md_s[idx * s_cnt + s] = v;
            }
            // md2 = (md_s * md_s).sum(1): f32 products in NumPy's pairwise order (8 accumulators from S = 8 on)
            let row = &md_s[idx * s_cnt..(idx + 1) * s_cnt];
            md2[idx] = np_sum_f32(0, s_cnt, &|s| row[s] * row[s]);
            if use_e {
                zh_a[idx * de..(idx + 1) * de].copy_from_slice(&self.zh[g * de..(g + 1) * de]);
                has_e[idx] = if self.sw[g] > 0.0 { 1 } else { 0 };
            }
        }

        let k_all = ((self.p.knn as usize) + 1).min(m) - 1;
        // NumPy: dist[r, r] = 1e9 and np.argpartition(dist, k_all)[:, :k_all].  The k_all smallest are a unique set
        // unless the k_all-th and (k_all + 1)-th smallest distances tie.  Keep one spare slot to see that; a tie row
        // is rebuilt in full from the same sgemm tiles and selected with NumPy's own introselect.
        let k_keep = if k_all < m - 1 { k_all + 1 } else { k_all };
        let mut cand_keys: Vec<i64> = Vec::with_capacity(m * (k_all + 8));

        // Helper to push top-K from a tiled block [bs_r, bs_c] into per-row running top-K
        let nt = resolve_threads(self.p.threads);
        let bs_r: usize = 512;
        let bs_c: usize = 16384;

        // (a) All-vs-all top-k
        let mut dot_sp = vec![0.0f32; bs_r * bs_c.min(m)];
        let mut dot_md = vec![0.0f32; bs_r * bs_c.min(m)];
        let mut dot_zh = if use_e { vec![0.0f32; bs_r * bs_c.min(m)] } else { Vec::new() };

        let mut i0 = 0usize;
        while i0 < m {
            let i1 = (i0 + bs_r).min(m);
            let nr = i1 - i0;
            // Maintain running top-k_keep (dist, col_idx) per row in [0..nr]
            let mut best_d = vec![f32::INFINITY; nr * k_keep];
            let mut best_j = vec![0u32; nr * k_keep];

            let mut j0 = 0usize;
            while j0 < m {
                let j1 = (j0 + bs_c).min(m);
                let nc = j1 - j0;
                sgemm_nt_par(nr, nc, 136, &sp[i0 * 136..i1 * 136], &sp[j0 * 136..j1 * 136], &mut dot_sp[..nr * nc], nt);
                sgemm_nt_par(nr, nc, s_cnt, &md_s[i0 * s_cnt..i1 * s_cnt], &md_s[j0 * s_cnt..j1 * s_cnt], &mut dot_md[..nr * nc], nt);
                if use_e {
                    sgemm_nt_par(nr, nc, de, &zh_a[i0 * de..i1 * de], &zh_a[j0 * de..j1 * de], &mut dot_zh[..nr * nc], nt);
                }

                // Parallel top-k update across rows in [0..nr]
                let nt_r = nt.min(nr.max(1));
                let rchunk = (nr + nt_r - 1) / nt_r;
                let dot_sp_r = &dot_sp[..nr * nc];
                let dot_md_r = &dot_md[..nr * nc];
                let dot_zh_r = &dot_zh;
                let md2_r = &md2;
                let has_e_r = &has_e;

                thread::scope(|s| {
                    let mut bd_rem = &mut best_d[..];
                    let mut bj_rem = &mut best_j[..];
                    for t in 0..nt_r {
                        let r0 = (t * rchunk).min(nr);
                        let r1 = ((t + 1) * rchunk).min(nr);
                        let rc = r1 - r0;
                        let (bd_ch, bd_nx) = bd_rem.split_at_mut(rc * k_keep);
                        let (bj_ch, bj_nx) = bj_rem.split_at_mut(rc * k_keep);
                        bd_rem = bd_nx;
                        bj_rem = bj_nx;
                        if rc == 0 {
                            continue;
                        }
                        s.spawn(move || {
                            for lr in 0..rc {
                                let r = r0 + lr;
                                let gi = i0 + r;
                                let md2_i = md2_r[gi];
                                let he_i = use_e && has_e_r[gi] != 0;
                                let row_sp = &dot_sp_r[r * nc..(r + 1) * nc];
                                let row_md = &dot_md_r[r * nc..(r + 1) * nc];
                                let row_zh = if use_e { &dot_zh_r[r * nc..(r + 1) * nc] } else { &[] };
                                let bdr = &mut bd_ch[lr * k_keep..(lr + 1) * k_keep];
                                let bjr = &mut bj_ch[lr * k_keep..(lr + 1) * k_keep];
                                // Track current max in bdr for O(1) rejection
                                let mut worst_idx = 0usize;
                                let mut worst_val = bdr[0];
                                for q in 1..k_keep {
                                    if bdr[q] > worst_val {
                                        worst_val = bdr[q];
                                        worst_idx = q;
                                    }
                                }
                                for lc in 0..nc {
                                    let gj = j0 + lc;
                                    if gj == gi {
                                        continue;
                                    }
                                    let h2 = (1.0f32 - row_sp[lc]).max(0.0);
                                    let dd2 = (md2_i + md2_r[gj] - 2.0 * row_md[lc]).max(0.0);
                                    let mut d = h2 + dd2;
                                    if he_i && has_e_r[gj] != 0 {
                                        let ed = (1.0f32 - row_zh[lc]).max(0.0);
                                        d += 0.06f32 * ed;
                                    }
                                    if d < worst_val {
                                        bdr[worst_idx] = d;
                                        bjr[worst_idx] = gj as u32;
                                        worst_idx = 0;
                                        worst_val = bdr[0];
                                        for q in 1..k_keep {
                                            if bdr[q] > worst_val {
                                                worst_val = bdr[q];
                                                worst_idx = q;
                                            }
                                        }
                                    }
                                }
                            }
                        });
                    }
                });
                j0 = j1;
            }
            let mut tie_rows: Vec<usize> = Vec::new();
            for r in 0..nr {
                let ga = act[i0 + r] as i64;
                let bd = &best_d[r * k_keep..(r + 1) * k_keep];
                let bj = &best_j[r * k_keep..(r + 1) * k_keep];
                let mut o: Vec<usize> = (0..k_keep).filter(|&q| bd[q].is_finite()).collect();
                if k_keep > k_all {
                    o.sort_by(|&x, &y| bd[x].total_cmp(&bd[y]));
                    if o.len() > k_all && bd[o[k_all - 1]] == bd[o[k_all]] {
                        tie_rows.push(r);
                        continue;
                    }
                    o.truncate(k_all);
                }
                for q in o {
                    let gb = act[bj[q] as usize] as i64;
                    if ga != gb {
                        let (lo, hi) = if ga < gb { (ga, gb) } else { (gb, ga) };
                        cand_keys.push(lo * g_i64 + hi);
                    }
                }
            }
            // tie rows: full NumPy row (same tiles, dist[r, r] = 1e9), NumPy introselect (rare: identical polymers)
            for chunk in tie_rows.chunks(32) {
                let mut full = vec![0.0f32; chunk.len() * m];
                let mut j0 = 0usize;
                while j0 < m {
                    let j1 = (j0 + bs_c).min(m);
                    let nc = j1 - j0;
                    sgemm_nt_par(nr, nc, 136, &sp[i0 * 136..i1 * 136], &sp[j0 * 136..j1 * 136], &mut dot_sp[..nr * nc], nt);
                    sgemm_nt_par(nr, nc, s_cnt, &md_s[i0 * s_cnt..i1 * s_cnt], &md_s[j0 * s_cnt..j1 * s_cnt], &mut dot_md[..nr * nc], nt);
                    if use_e {
                        sgemm_nt_par(nr, nc, de, &zh_a[i0 * de..i1 * de], &zh_a[j0 * de..j1 * de], &mut dot_zh[..nr * nc], nt);
                    }
                    for (ci, &r) in chunk.iter().enumerate() {
                        let gi = i0 + r;
                        let he_i = use_e && has_e[gi] != 0;
                        for lc in 0..nc {
                            let gj = j0 + lc;
                            full[ci * m + gj] = if gj == gi {
                                1e9f32
                            } else {
                                let h2 = (1.0f32 - dot_sp[r * nc + lc]).max(0.0);
                                let dd2 = (md2[gi] + md2[gj] - 2.0 * dot_md[r * nc + lc]).max(0.0);
                                let mut d = h2 + dd2;
                                if he_i && has_e[gj] != 0 {
                                    d += 0.06f32 * (1.0f32 - dot_zh[r * nc + lc]).max(0.0);
                                }
                                d
                            };
                        }
                    }
                    j0 = j1;
                }
                for (ci, &r) in chunk.iter().enumerate() {
                    let ga = act[i0 + r] as i64;
                    for q in np_argpartition_head(&full[ci * m..(ci + 1) * m], k_all) {
                        let gb = act[q as usize] as i64;
                        if ga != gb {
                            let (lo, hi) = if ga < gb { (ga, gb) } else { (gb, ga) };
                            cand_keys.push(lo * g_i64 + hi);
                        }
                    }
                }
            }
            i0 = i1;
        }

        // (b) Every active fragment -> top-8 big (>=20kb) polymers
        let big_loc: Vec<usize> = (0..m).filter(|&i| self.bp[act[i]] >= 20_000.0).collect();
        let mb = big_loc.len();
        if mb >= 2 {
            let kb = 8usize.min(mb);
            // NumPy: np.argpartition(dist, kb)[:, :kb] when kb < mb (self not excluded); spare slot + exact tie rows
            let kk = if kb < mb { kb + 1 } else { kb };
            let mut sp_b = vec![0.0f32; mb * 136];
            let mut md_b = vec![0.0f32; mb * s_cnt];
            let mut md2_b = vec![0.0f32; mb];
            let mut zh_b = if use_e { vec![0.0f32; mb * de] } else { Vec::new() };
            let mut he_b = if use_e { vec![0u8; mb] } else { Vec::new() };
            for (bi, &loc) in big_loc.iter().enumerate() {
                sp_b[bi * 136..(bi + 1) * 136].copy_from_slice(&sp[loc * 136..(loc + 1) * 136]);
                md_b[bi * s_cnt..(bi + 1) * s_cnt].copy_from_slice(&md_s[loc * s_cnt..(loc + 1) * s_cnt]);
                md2_b[bi] = md2[loc];
                if use_e {
                    zh_b[bi * de..(bi + 1) * de].copy_from_slice(&zh_a[loc * de..(loc + 1) * de]);
                    he_b[bi] = has_e[loc];
                }
            }
            let bs_cb = bs_c.min(mb);
            let mut dsp = vec![0.0f32; bs_r * bs_cb];
            let mut dmd = vec![0.0f32; bs_r * bs_cb];
            let mut dzh = if use_e { vec![0.0f32; bs_r * bs_cb] } else { Vec::new() };
            let mut i0 = 0usize;
            while i0 < m {
                let i1 = (i0 + bs_r).min(m);
                let nr = i1 - i0;
                let mut best_d = vec![f32::INFINITY; nr * kk];
                let mut best_j = vec![0u32; nr * kk];
                let mut j0 = 0usize;
                while j0 < mb {
                    let j1 = (j0 + bs_cb).min(mb);
                    let nc = j1 - j0;
                    sgemm_nt_par(nr, nc, 136, &sp[i0 * 136..i1 * 136], &sp_b[j0 * 136..j1 * 136], &mut dsp[..nr * nc], nt);
                    sgemm_nt_par(nr, nc, s_cnt, &md_s[i0 * s_cnt..i1 * s_cnt], &md_b[j0 * s_cnt..j1 * s_cnt], &mut dmd[..nr * nc], nt);
                    if use_e {
                        sgemm_nt_par(nr, nc, de, &zh_a[i0 * de..i1 * de], &zh_b[j0 * de..j1 * de], &mut dzh[..nr * nc], nt);
                    }
                    let nt_r = nt.min(nr.max(1));
                    let rchunk = (nr + nt_r - 1) / nt_r;
                    let dsp_r = &dsp[..nr * nc];
                    let dmd_r = &dmd[..nr * nc];
                    let dzh_r = &dzh;
                    let md2_r = &md2;
                    let md2_br = &md2_b;
                    let he_r = &has_e;
                    let he_br = &he_b;
                    thread::scope(|s| {
                        let mut bd_rem = &mut best_d[..];
                        let mut bj_rem = &mut best_j[..];
                        for t in 0..nt_r {
                            let r0 = (t * rchunk).min(nr);
                            let r1 = ((t + 1) * rchunk).min(nr);
                            let rc = r1 - r0;
                            let (bd_ch, bd_nx) = bd_rem.split_at_mut(rc * kk);
                            let (bj_ch, bj_nx) = bj_rem.split_at_mut(rc * kk);
                            bd_rem = bd_nx;
                            bj_rem = bj_nx;
                            if rc == 0 {
                                continue;
                            }
                            s.spawn(move || {
                                for lr in 0..rc {
                                    let r = r0 + lr;
                                    let gi = i0 + r;
                                    let md2_i = md2_r[gi];
                                    let he_i = use_e && he_r[gi] != 0;
                                    let row_sp = &dsp_r[r * nc..(r + 1) * nc];
                                    let row_md = &dmd_r[r * nc..(r + 1) * nc];
                                    let row_zh = if use_e { &dzh_r[r * nc..(r + 1) * nc] } else { &[] };
                                    let bdr = &mut bd_ch[lr * kk..(lr + 1) * kk];
                                    let bjr = &mut bj_ch[lr * kk..(lr + 1) * kk];
                                    let mut worst_idx = 0usize;
                                    let mut worst_val = bdr[0];
                                    for q in 1..kk {
                                        if bdr[q] > worst_val {
                                            worst_val = bdr[q];
                                            worst_idx = q;
                                        }
                                    }
                                    for lc in 0..nc {
                                        let bj = j0 + lc;
                                        let h2 = (1.0f32 - row_sp[lc]).max(0.0);
                                        let dd2 = (md2_i + md2_br[bj] - 2.0 * row_md[lc]).max(0.0);
                                        let mut d = h2 + dd2;
                                        if he_i && he_br[bj] != 0 {
                                            let ed = (1.0f32 - row_zh[lc]).max(0.0);
                                            let de_alt = 0.08f32 * ed + dd2 + 0.005f32;
                                            if de_alt < d {
                                                d = de_alt;
                                            }
                                        }
                                        if d < worst_val {
                                            bdr[worst_idx] = d;
                                            bjr[worst_idx] = bj as u32;
                                            worst_idx = 0;
                                            worst_val = bdr[0];
                                            for q in 1..kk {
                                                if bdr[q] > worst_val {
                                                    worst_val = bdr[q];
                                                    worst_idx = q;
                                                }
                                            }
                                        }
                                    }
                                }
                            });
                        }
                    });
                    j0 = j1;
                }
                let mut tie_rows: Vec<usize> = Vec::new();
                for r in 0..nr {
                    let ga = act[i0 + r] as i64;
                    let bd = &best_d[r * kk..(r + 1) * kk];
                    let bj = &best_j[r * kk..(r + 1) * kk];
                    let mut o: Vec<usize> = (0..kk).filter(|&q| bd[q].is_finite()).collect();
                    if kk > kb {
                        o.sort_by(|&x, &y| bd[x].total_cmp(&bd[y]));
                        if o.len() > kb && bd[o[kb - 1]] == bd[o[kb]] {
                            tie_rows.push(r);
                            continue;
                        }
                        o.truncate(kb);
                    }
                    for q in o {
                        let gb = act[big_loc[bj[q] as usize]] as i64;
                        if ga != gb {
                            let (lo, hi) = if ga < gb { (ga, gb) } else { (gb, ga) };
                            cand_keys.push(lo * g_i64 + hi);
                        }
                    }
                }
                for chunk in tie_rows.chunks(32) {
                    let mut full = vec![0.0f32; chunk.len() * mb];
                    let mut j0 = 0usize;
                    while j0 < mb {
                        let j1 = (j0 + bs_cb).min(mb);
                        let nc = j1 - j0;
                        sgemm_nt_par(nr, nc, 136, &sp[i0 * 136..i1 * 136], &sp_b[j0 * 136..j1 * 136], &mut dsp[..nr * nc], nt);
                        sgemm_nt_par(nr, nc, s_cnt, &md_s[i0 * s_cnt..i1 * s_cnt], &md_b[j0 * s_cnt..j1 * s_cnt], &mut dmd[..nr * nc], nt);
                        if use_e {
                            sgemm_nt_par(nr, nc, de, &zh_a[i0 * de..i1 * de], &zh_b[j0 * de..j1 * de], &mut dzh[..nr * nc], nt);
                        }
                        for (ci, &r) in chunk.iter().enumerate() {
                            let gi = i0 + r;
                            let he_i = use_e && has_e[gi] != 0;
                            for lc in 0..nc {
                                let bj = j0 + lc;
                                let h2 = (1.0f32 - dsp[r * nc + lc]).max(0.0);
                                let dd2 = (md2[gi] + md2_b[bj] - 2.0 * dmd[r * nc + lc]).max(0.0);
                                let mut d = h2 + dd2;
                                if he_i && he_b[bj] != 0 {
                                    let ed = (1.0f32 - dzh[r * nc + lc]).max(0.0);
                                    let de_alt = 0.08f32 * ed + dd2 + 0.005f32;
                                    if de_alt < d {
                                        d = de_alt;
                                    }
                                }
                                full[ci * mb + bj] = d;
                            }
                        }
                        j0 = j1;
                    }
                    for (ci, &r) in chunk.iter().enumerate() {
                        let ga = act[i0 + r] as i64;
                        for q in np_argpartition_head(&full[ci * mb..(ci + 1) * mb], kb) {
                            let gb = act[big_loc[q as usize]] as i64;
                            if ga != gb {
                                let (lo, hi) = if ga < gb { (ga, gb) } else { (gb, ga) };
                                cand_keys.push(lo * g_i64 + hi);
                            }
                        }
                    }
                }
                i0 = i1;
            }
        }

        // (c) All pairs among macro clusters (>=50kb, cap 600)
        let mac: Vec<i64> = act
            .iter()
            .copied()
            .filter(|&g| self.bp[g] >= 50_000.0)
            .map(|g| g as i64)
            .collect();
        if mac.len() >= 2 && mac.len() <= 600 {
            for i in 0..mac.len() {
                for j in (i + 1)..mac.len() {
                    let (lo, hi) = if mac[i] < mac[j] { (mac[i], mac[j]) } else { (mac[j], mac[i]) };
                    cand_keys.push(lo * g_i64 + hi);
                }
            }
        }

        cand_keys.sort_unstable();
        cand_keys.dedup();

        // Set difference against sorted exclude_keys
        let mut ka = Vec::with_capacity(cand_keys.len());
        let mut kb_out = Vec::with_capacity(cand_keys.len());
        let mut ei = 0usize;
        let elen = exclude_keys.len();
        for k in cand_keys {
            while ei < elen && exclude_keys[ei] < k {
                ei += 1;
            }
            if ei < elen && exclude_keys[ei] == k {
                continue;
            }
            ka.push(k / g_i64);
            kb_out.push(k % g_i64);
        }
        (ka, kb_out)
    }

    /// Multi-core fused exact `_pair_terms` (zero intermediate `[m, 136]` / `[m, M]` matrices!).
    pub fn pair_terms_par(
        &self,
        pa: &[i64],
        pb: &[i64],
        gain: &[f64],
        gain_b: &[f64],
        openv: &[f64],
    ) -> PairTermsOut {
        let m = pa.len();
        let s_cnt = self.s_cnt;
        let m_cnt = self.m_cnt;
        let de = self.de;
        let g_i64 = self.g_cap as i64;
        let p = self.p;
        let sys2 = p.sys_depth * p.sys_depth;
        let thr = 1.0 + p.scg_slack;

        // Precompute forked bubble pair counts if active
        let mut hk: Vec<i64> = Vec::new();
        let mut hc: Vec<i64> = Vec::new();
        if p.eta_fork > 0.0 && !self.fb_v1.is_empty() {
            let mut raw: Vec<i64> = Vec::with_capacity(self.fb_v1.len() * 4);
            for (&u1, &u2) in self.fb_v1.iter().zip(self.fb_v2.iter()) {
                let a = u1 as usize;
                let b = u2 as usize;
                for t1 in 0..2 {
                    let ga = if t1 == 0 { self.z1[a] } else { self.z2[a] };
                    if ga < 0 || (t1 == 1 && ga == self.z1[a]) {
                        continue;
                    }
                    for t2 in 0..2 {
                        let gb = if t2 == 0 { self.z1[b] } else { self.z2[b] };
                        if gb < 0 || gb == ga || (t2 == 1 && gb == self.z1[b]) {
                            continue;
                        }
                        let (lo, hi) = if ga < gb { (ga, gb) } else { (gb, ga) };
                        raw.push(lo * g_i64 + hi);
                    }
                }
            }
            raw.sort_unstable();
            let mut i = 0;
            while i < raw.len() {
                let k = raw[i];
                let mut j = i + 1;
                while j < raw.len() && raw[j] == k {
                    j += 1;
                }
                hk.push(k);
                hc.push((j - i) as i64);
                i = j;
            }
        }

        let mut cd = vec![0.0f64; m];
        let mut c_seq = vec![0.0f64; m];
        let mut cs = vec![0.0f64; m];
        let mut size = vec![0.0f64; m];
        let mut copen = vec![0.0f64; m];
        let mut hetc = vec![0.0f64; m];
        let mut max_bp_pair = vec![0.0f64; m];
        let mut scg_ovl = vec![0i64; m];

        if m == 0 {
            return PairTermsOut {
                cd,
                c_seq,
                cs,
                size,
                copen,
                hetc,
                max_bp_pair,
                scg_ovl,
            };
        }

        let nt = resolve_threads(p.threads).min(m.max(1));
        let chunk = (m + nt - 1) / nt;
        let hk_ref = &hk;
        let hc_ref = &hc;
        let ctx = self;

        thread::scope(|s| {
            let mut cd_r = &mut cd[..];
            let mut cseq_r = &mut c_seq[..];
            let mut cs_r = &mut cs[..];
            let mut sz_r = &mut size[..];
            let mut cop_r = &mut copen[..];
            let mut het_r = &mut hetc[..];
            let mut mbp_r = &mut max_bp_pair[..];
            let mut sov_r = &mut scg_ovl[..];

            for t in 0..nt {
                let i0 = (t * chunk).min(m);
                let i1 = ((t + 1) * chunk).min(m);
                let c = i1 - i0;
                let (cd_c, cd_n) = cd_r.split_at_mut(c);
                let (cseq_c, cseq_n) = cseq_r.split_at_mut(c);
                let (cs_c, cs_n) = cs_r.split_at_mut(c);
                let (sz_c, sz_n) = sz_r.split_at_mut(c);
                let (cop_c, cop_n) = cop_r.split_at_mut(c);
                let (het_c, het_n) = het_r.split_at_mut(c);
                let (mbp_c, mbp_n) = mbp_r.split_at_mut(c);
                let (sov_c, sov_n) = sov_r.split_at_mut(c);
                cd_r = cd_n;
                cseq_r = cseq_n;
                cs_r = cs_n;
                sz_r = sz_n;
                cop_r = cop_n;
                het_r = het_n;
                mbp_r = mbp_n;
                sov_r = sov_n;
                if c == 0 {
                    continue;
                }
                s.spawn(move || {
                    let mut r1sc = Rank1Scratch::new(s_cnt);
                    let rank1 = p.rank1_enabled != 0;
                    for loc in 0..c {
                        let i = i0 + loc;
                        let a = pa[i] as usize;
                        let b = pb[i] as usize;

                        // 2. Exact 3-component sequence Bayes factor
                        let na_t = ctx.sn[a];
                        let nb_t = ctx.sn[b];
                        let both_c = na_t > 0.0 && nb_t > 0.0;
                        let d_gam = if both_c {
                            let dot = np_dot_f32_rows(
                                &ctx.spg[a * 136..(a + 1) * 136],
                                &ctx.spg[b * 136..(b + 1) * 136],
                            );
                            let h2 = (1.0 - dot).max(0.0);
                            // _pair_terms' NumPy expression is one left-to-right 5-term sum (not vh + vh)
                            let mu0 = (0.5 * p.h_c0) / (na_t + p.tnf_a0)
                                + (0.5 * p.h_c1) / (1.0 + na_t / p.h_liso)
                                + (0.5 * p.h_c0) / (nb_t + p.tnf_a0)
                                + (0.5 * p.h_c1) / (1.0 + nb_t / p.h_liso)
                                + p.h_floor;
                            let mu1 = mu0 + p.h_between;
                            p.h_k * (h2 * (1.0 / mu0 - 1.0 / mu1) - (mu1 / mu0).ln())
                        } else {
                            0.0
                        };
                        let min_bp = ctx.bp[a].min(ctx.bp[b]);
                        let icap_scale = 1.0 + (min_bp / 1.0e6) * (min_bp / 1.0e6);
                        let icap_v = if gain[i] > 0.0 {
                            p.h_island_cap * icap_scale
                        } else {
                            3.0 * p.h_island_cap * icap_scale
                        };
                        let seq_v = if p.emb_active != 0 && ctx.sw[a] > 0.0 && ctx.sw[b] > 0.0 {
                            let wa = ctx.sw[a];
                            let wb = ctx.sw[b];
                            let edot = np_dot_f32_rows(
                                &ctx.zh[a * de..(a + 1) * de],
                                &ctx.zh[b * de..(b + 1) * de],
                            );
                            let ed = (1.0 - edot).max(0.0);
                            let emu0 = (0.5 * p.emb_c0) / (wa + 500.0)
                                + (0.5 * p.emb_c1) / (1.0 + wa / p.h_liso)
                                + (0.5 * p.emb_c0) / (wb + 500.0)
                                + (0.5 * p.emb_c1) / (1.0 + wb / p.h_liso)
                                + p.emb_floor;
                            let emu1 = emu0 + p.emb_between;
                            let de_gam = p.emb_k * (ed * (1.0 / emu0 - 1.0 / emu1) - (emu1 / emu0).ln());
                            let e1 = d_gam + de_gam;
                            let e2 = p.h_iso_cap + 2.0 * de_gam;
                            smin2_np(smin2_np(e1, e2), icap_v)
                        } else if both_c {
                            smin2_np(d_gam, icap_v)
                        } else {
                            0.0
                        };
                        cseq_c[loc] = seq_v;

                        // 3. Exact piecewise convex INLOOP SCG exclusion (O(1) fast path if either lacks markers!)
                        let comb_bp = ctx.bp[a] + ctx.bp[b];
                        let (nbac, nar, d_scg, ovl) = match (ctx.has_mk[a] != 0, ctx.has_mk[b] != 0) {
                            (false, false) => (0i32, 0i32, 0.0f64, 0i64),
                            (true, false) => (ctx.mk_nbac[a], ctx.mk_nar_all[a], 0.0f64, 0i64),
                            (false, true) => (ctx.mk_nbac[b], ctx.mk_nar_all[b], 0.0f64, 0i64),
                            (true, true) => {
                                let ma = &ctx.mk[a * m_cnt..(a + 1) * m_cnt];
                                let mb = &ctx.mk[b * m_cnt..(b + 1) * m_cnt];
                                // dupA / dupB / dupAB in NumPy's pairwise order (np.maximum(M - thr, 0).sum(1))
                                let dup_ab = np_sum_f64(0, m_cnt, &|k| ((ma[k] + mb[k]) - thr).max(0.0));
                                let dup_a = np_dup_sum(ma, thr);
                                let dup_b = np_dup_sum(mb, thr);
                                let mut nb_c = 0i32;
                                let mut na_c = 0i32;
                                let mut ov_c = 0i64;
                                for k in 0..m_cnt {
                                    let va = ma[k];
                                    let vb = mb[k];
                                    let vab = va + vb;
                                    if vab > 0.3 {
                                        if ctx.mk_is_bac[k] != 0 {
                                            nb_c += 1;
                                        }
                                        if ctx.mk_is_ar[k] != 0 {
                                            na_c += 1;
                                        }
                                    }
                                    if va > 0.3 && vb > 0.3 {
                                        ov_c += 1;
                                    }
                                }
                                let ds = (scg_pot(dup_ab, p.gamma1, p.gamma)
                                    - scg_pot(dup_a, p.gamma1, p.gamma)
                                    - scg_pot(dup_b, p.gamma1, p.gamma))
                                .max(0.0);
                                (nb_c, na_c, ds, ov_c)
                            }
                        };
                        let is_euk = ((comb_bp > 5.0e6) && (nbac < 38) && (nar < 15))
                            || ((comb_bp > 3.0e6) && (nbac < 20) && (nar < 11));
                        let cs_v = if is_euk { 0.0 } else { d_scg };
                        cs_c[loc] = cs_v;
                        sov_c[loc] = ovl;

                        // 4. Size ceiling
                        let max_bp = if is_euk { p.max_genome_bp_euk } else { p.max_genome_bp };
                        mbp_c[loc] = max_bp;
                        let g_v = gain[i];
                        let mut sz_v = if comb_bp > max_bp { 1e3 } else { 0.0 };
                        if s_cnt == 1 && p.s1_knn_seq_guard != 0 && g_v <= 0.0 && seq_v > 0.0 {
                            sz_v = 1e3;
                        }
                        sz_c[loc] = sz_v;

                        // 5. Directed Kirchhoff open-end closure
                        let clo = g_v.min(openv[a] + openv[b]);
                        let clo_eff = clo.min(6.0 + 2.0 * (clo - 6.0).max(0.0).ln_1p());
                        let b_eff = if g_v > 1e-9 { gain_b[i] / g_v.max(1e-9) } else { 0.0 };
                        let cop_v = -b_eff * clo_eff;
                        cop_c[loc] = cop_v;

                        // 6. Post-fork haploid allele exclusion
                        let mut hv = 0.0;
                        if !hk_ref.is_empty() {
                            let (lo, hi) = if pa[i] < pb[i] { (pa[i], pb[i]) } else { (pb[i], pa[i]) };
                            let ck = lo * g_i64 + hi;
                            if let Ok(pos) = hk_ref.binary_search(&ck) {
                                hv = (hc_ref[pos] as f64) * p.eta_fork;
                            }
                        }
                        het_c[loc] = hv;

                        // 1. Exact NB2 GLRT depth cost (incl. c19 rank1 shared offset + sample-island saturation)
                        let oth = seq_v + cs_v + sz_v + cop_v + hv - p.kappa + if g_v <= 0.0 { p.knn_tau } else { 0.0 };
                        cd_c[loc] = merge_depth_cost_one(
                            &ctx.sy[a * s_cnt..(a + 1) * s_cnt],
                            &ctx.se[a * s_cnt..(a + 1) * s_cnt],
                            &ctx.sy[b * s_cnt..(b + 1) * s_cnt],
                            &ctx.se[b * s_cnt..(b + 1) * s_cnt],
                            ctx.ns[a],
                            ctx.ns[b],
                            ctx.bp[a],
                            ctx.bp[b],
                            &ctx.s0d,
                            p.alpha,
                            sys2,
                            p.depth_neff_cap,
                            icap_v,
                            rank1,
                            oth,
                            &mut r1sc,
                        );
                    }
                });
            }
        });

        PairTermsOut {
            cd,
            c_seq,
            cs,
            size,
            copen,
            hetc,
            max_bp_pair,
            scg_ovl,
        }
    }

    /// Exact greedy star-aware `_apply_merges` + ultra-fast incremental polymer fold!
    /// Guarantees bit-exact identical state to `recompute_stats_full` in ~1-3 ms on 4.2M nodes!
    pub fn apply_merges_incremental(
        &mut self,
        pa: &[i64],
        pb: &[i64],
        df: &[f64],
        max_bp_pair: &[f64],
    ) -> (i64, f64) {
        let m = pa.len();
        if m == 0 {
            return (0, 0.0);
        }
        let g_cap = self.g_cap;
        let mut order: Vec<usize> = (0..m).collect();
        order.sort_by(|&i, &j| df[i].total_cmp(&df[j]).then(i.cmp(&j)));

        let mut used = vec![0u8; g_cap];
        let mut absorbed = vec![0u8; g_cap];
        let mut add_bp = vec![0.0f64; g_cap];
        let mut remap: Vec<i64> = (0..g_cap as i64).collect();
        let mut merged_b: Vec<usize> = Vec::new();
        let mut nm: i64 = 0;
        let mut tot: f64 = 0.0;

        for &i in &order {
            if df[i] >= 0.0 {
                break;
            }
            let mut a = pa[i] as usize;
            let mut b = pb[i] as usize;
            if self.bp[b] > self.bp[a] {
                std::mem::swap(&mut a, &mut b);
            }
            if absorbed[a] != 0 || absorbed[b] != 0 {
                continue;
            }
            let lim_bp = max_bp_pair[i];
            let is_star = (self.bp[b] <= 25_000.0)
                && (self.bp[b] < 0.03 * self.bp[a])
                && (self.bp[a] >= 100_000.0);
            if is_star {
                if used[b] != 0 || remap[a] != (a as i64) {
                    continue;
                }
                if add_bp[a] + self.bp[b] > 0.15 * self.bp[a]
                    || self.bp[a] + add_bp[a] + self.bp[b] > lim_bp
                {
                    continue;
                }
                absorbed[b] = 1;
                add_bp[a] += self.bp[b];
                remap[b] = a as i64;
                merged_b.push(b);
            } else {
                if used[a] != 0
                    || used[b] != 0
                    || (self.bp[a] + add_bp[a] + self.bp[b] + add_bp[b] > lim_bp)
                {
                    continue;
                }
                used[a] = 1;
                used[b] = 1;
                remap[b] = a as i64;
                merged_b.push(b);
            }
            nm += 1;
            tot += df[i];
        }

        if nm == 0 {
            return (0, 0.0);
        }

        // Path-compress remap (only merged_b entries ever changed!)
        for &b in &merged_b {
            let mut cur = remap[b] as usize;
            while remap[cur] != (cur as i64) {
                cur = remap[cur] as usize;
            }
            remap[b] = cur as i64;
        }

        // Track touched clusters (every merged b and its final target a)
        let mut touched = vec![0u8; g_cap];
        let mut survivors: Vec<usize> = Vec::with_capacity(merged_b.len());
        for &b in &merged_b {
            let a = remap[b] as usize;
            touched[b] = 1;
            if touched[a] == 0 {
                touched[a] = 1;
                survivors.push(a);
            }
        }

        // Parallel remap of z1[0..n] and z2[0..n] + mark touched clusters & call recompute_stats_full()
        // so SY/SE/NS/SC/SZ/MK/BP are 0-ULP IEEE-754 bit-exact with engine.py::recompute_stats()!
        self.epoch += 1;
        let merge_epoch = self.epoch;
        let n = self.n;
        let nt = resolve_threads(self.p.threads).min(n.max(1));
        let chunk = (n + nt - 1) / nt;
        let remap_ref = &remap;
        thread::scope(|s| {
            let mut z1_r = &mut self.z1[..];
            let mut z2_r = &mut self.z2[..];
            let mut nme_r = &mut self.node_moved_epoch[..];
            let mut nce_r = &mut self.node_clean_epoch[..];
            for t in 0..nt {
                let u0 = (t * chunk).min(n);
                let u1 = ((t + 1) * chunk).min(n);
                let c = u1 - u0;
                let (z1c, z1n) = z1_r.split_at_mut(c);
                let (z2c, z2n) = z2_r.split_at_mut(c);
                let (nmec, nmen) = nme_r.split_at_mut(c);
                let (ncec, ncen) = nce_r.split_at_mut(c);
                z1_r = z1n;
                z2_r = z2n;
                nme_r = nmen;
                nce_r = ncen;
                if c == 0 {
                    continue;
                }
                s.spawn(move || {
                    for i in 0..c {
                        let o1 = z1c[i];
                        let n1 = remap_ref[o1 as usize];
                        let o2 = z2c[i];
                        let n2 = if o2 >= 0 { remap_ref[o2 as usize] } else { -1 };
                        if n1 != o1 || n2 != o2 {
                            z1c[i] = n1;
                            z2c[i] = n2;
                            nmec[i] = merge_epoch;
                            ncec[i] = 0;
                        }
                    }
                });
            }
        });
        for &b in &merged_b {
            self.poly_dirty_epoch[b] = merge_epoch;
        }
        for &g in &survivors {
            self.poly_dirty_epoch[g] = merge_epoch;
        }
        self.recompute_stats_inner(false);

        (nm, tot)
    }

    /// Full Rust `merge_round` (candidates + pair_terms + incremental apply_merges).
    /// INLOOP duplication fraction of mk[a] (+ mk[b] when b >= 0) on its dominant domain (= engine._dup_frac_pairs,
    /// same sequential sums, bit-equal).
    fn dup_frac_row(&self, a: usize, b: i64) -> f64 {
        let m_cnt = self.m_cnt;
        let (mut n_bac, mut n_ar) = (0i64, 0i64);
        for j in 0..m_cnt {
            if self.mk_is_bac[j] != 0 {
                n_bac += 1;
            }
            if self.mk_is_ar[j] != 0 {
                n_ar += 1;
            }
        }
        let ra = &self.mk[a * m_cnt..(a + 1) * m_cnt];
        let rb: Option<&[f64]> = if b >= 0 {
            let b = b as usize;
            Some(&self.mk[b * m_cnt..(b + 1) * m_cnt])
        } else {
            None
        };
        let val = |j: usize| -> f64 { ra[j] + rb.map(|r| r[j]).unwrap_or(0.0) };
        let (mut cb, mut ca) = (0.0f64, 0.0f64);
        for j in 0..m_cnt {
            let v = val(j);
            let p = if v < 1.0 { v } else { 1.0 };
            if self.mk_is_bac[j] != 0 {
                cb += p;
            }
            if self.mk_is_ar[j] != 0 {
                ca += p;
            }
        }
        let use_bac = cb / (n_bac.max(1) as f64) >= ca / (n_ar.max(1) as f64);
        let mut d = 0.0f64;
        for j in 0..m_cnt {
            let inm = if use_bac { self.mk_is_bac[j] != 0 } else { self.mk_is_ar[j] != 0 };
            if inm {
                let v = val(j);
                if v > 1.0 {
                    d += v - 1.0;
                }
            }
        }
        d / ((if use_bac { n_bac } else { n_ar }).max(1) as f64)
    }

    /// c28: arm (finite lim) or clear (inf) the merge collision veto; the sources are the polymers as they are now
    /// (= engine.merge_dup_veto_base).
    pub fn set_merge_dup_veto(&mut self, lim: f64) {
        self.veto_count = 0;
        if !lim.is_finite() {
            self.veto_lim = f64::INFINITY;
            self.veto_base_node = Vec::new();
            return;
        }
        let g_cap = self.g_cap;
        let mut d0 = vec![0.0f64; g_cap];
        for g in 0..g_cap {
            d0[g] = self.dup_frac_row(g, -1);
        }
        let mut base = vec![0.0f64; self.n];
        for u in 0..self.n {
            let mut v = d0[self.z1[u] as usize];
            let z2 = self.z2[u];
            if z2 >= 0 {
                v = v.max(d0[z2 as usize]);
            }
            base[u] = v;
        }
        self.veto_lim = lim;
        self.veto_base_node = base;
    }

    pub fn merge_round(&mut self, use_knn: bool) -> (i64, f64, usize, usize) {
        let d = self.merge_terms(use_knn);
        if d.pa.is_empty() {
            return (0, 0.0, 0, d.nknn);
        }
        let n_cands = d.pa.len();
        let nknn = d.nknn;
        if self.veto_lim.is_finite() {
            // c28 collision veto (= engine._merge_veto): drop merges raising the duplication fraction > lim above
            // the worst source polymer the V-cycle started from
            let mut base = vec![0.0f64; self.g_cap];
            for u in 0..self.n {
                let bn = self.veto_base_node[u];
                let g1 = self.z1[u] as usize;
                if bn > base[g1] {
                    base[g1] = bn;
                }
                let z2 = self.z2[u];
                if z2 >= 0 && bn > base[z2 as usize] {
                    base[z2 as usize] = bn;
                }
            }
            let lim = self.veto_lim;
            let bad: Vec<bool> = (0..n_cands)
                .map(|i| {
                    let (a, b) = (d.pa[i] as usize, d.pb[i] as usize);
                    self.dup_frac_row(a, b as i64) > base[a].max(base[b]) + lim
                })
                .collect();
            if bad.iter().any(|&x| x) {
                let mut k_pa = Vec::with_capacity(n_cands);
                let mut k_pb = Vec::with_capacity(n_cands);
                let mut k_df = Vec::with_capacity(n_cands);
                let mut k_mbp = Vec::with_capacity(n_cands);
                for i in 0..n_cands {
                    if bad[i] {
                        if d.df[i] < 0.0 {
                            self.veto_count += 1;
                        }
                        continue;
                    }
                    k_pa.push(d.pa[i]);
                    k_pb.push(d.pb[i]);
                    k_df.push(d.df[i]);
                    k_mbp.push(d.t.max_bp_pair[i]);
                }
                let (nm, tot) = self.apply_merges_incremental(&k_pa, &k_pb, &k_df, &k_mbp);
                return (nm, tot, n_cands, nknn);
            }
        }
        let (nm, tot) = self.apply_merges_incremental(&d.pa, &d.pb, &d.df, &d.t.max_bp_pair);
        (nm, tot, n_cands, nknn)
    }

    /// merge_round's candidates and per-pair terms without applying them (also the parity-debug ABI).
    pub fn merge_terms(&self, use_knn: bool) -> MergeTermsOut {
        let (mut pa, mut pb, mut gain, mut gain_b, openv, uk_keys) = self.graph_merge_cands_par();
        let mut nknn = 0usize;
        if use_knn {
            let (ka, kb) = self.knn_candidates_par(&uk_keys);
            nknn = ka.len();
            if nknn > 0 {
                pa.extend_from_slice(&ka);
                pb.extend_from_slice(&kb);
                gain.resize(pa.len(), 0.0);
                gain_b.resize(pa.len(), 0.0);
            }
        }
        // Filter active CNT > 0
        let mut f_pa = Vec::with_capacity(pa.len());
        let mut f_pb = Vec::with_capacity(pb.len());
        let mut f_g = Vec::with_capacity(gain.len());
        let mut f_gb = Vec::with_capacity(gain_b.len());
        for i in 0..pa.len() {
            if self.cnt[pa[i] as usize] > 0 && self.cnt[pb[i] as usize] > 0 {
                f_pa.push(pa[i]);
                f_pb.push(pb[i]);
                f_g.push(gain[i]);
                f_gb.push(gain_b[i]);
            }
        }
        let n_cands = f_pa.len();
        let t = if n_cands == 0 {
            PairTermsOut::default()
        } else {
            self.pair_terms_par(&f_pa, &f_pb, &f_g, &f_gb, &openv)
        };
        let mut df = vec![0.0f64; n_cands];
        let kappa = self.p.kappa;
        let knn_tau = self.p.knn_tau;
        for i in 0..n_cands {
            let ko = if f_g[i] <= 0.0 { 1.0 } else { 0.0 };
            df[i] = t.cd[i] + t.c_seq[i] + t.cs[i] + t.size[i] + t.copen[i] + t.hetc[i] - kappa
                + knn_tau * ko;
        }
        MergeTermsOut { pa: f_pa, pb: f_pb, gain: f_g, gain_b: f_gb, t, df, nknn }
    }

    /// Full Rust `completion_round` (c6 mixture-likelihood re-merge, parallel over guarded pairs).
    pub fn completion_round(&mut self) -> (i64, f64, usize, usize) {
        let (mut pa, mut pb, mut gain, mut gain_b, openv, uk_keys) = self.graph_merge_cands_par();
        let (ka, kb) = self.knn_candidates_par(&uk_keys);
        if !ka.is_empty() {
            pa.extend_from_slice(&ka);
            pb.extend_from_slice(&kb);
            gain.resize(pa.len(), 0.0);
            gain_b.resize(pa.len(), 0.0);
        }
        let mut f_pa = Vec::new();
        let mut f_pb = Vec::new();
        let mut f_g = Vec::new();
        let mut f_gb = Vec::new();
        for i in 0..pa.len() {
            let a = pa[i] as usize;
            let b = pb[i] as usize;
            if self.cnt[a] <= 0 || self.cnt[b] <= 0 {
                continue;
            }
            let big = self.bp[a].max(self.bp[b]);
            let small = self.bp[a].min(self.bp[b]);
            if big >= self.p.cmp_min_host_bp && small >= self.p.cmp_min_guest_bp {
                f_pa.push(pa[i]);
                f_pb.push(pb[i]);
                f_g.push(gain[i]);
                f_gb.push(gain_b[i]);
            }
        }
        let nc = f_pa.len();
        if nc == 0 {
            return (0, 0.0, 0, 0);
        }
        let t = self.pair_terms_par(&f_pa, &f_pb, &f_g, &f_gb, &openv);
        let mut guarded: Vec<usize> = Vec::new();
        let mut host = vec![0usize; nc];
        let mut guest = vec![0usize; nc];
        for i in 0..nc {
            let a = f_pa[i] as usize;
            let b = f_pb[i] as usize;
            let (h, g) = if self.bp[a] >= self.bp[b] { (a, b) } else { (b, a) };
            host[i] = h;
            guest[i] = g;
            let dup_h = self.mk_d0[h];
            let dup_g = self.mk_d0[g];
            if t.scg_ovl[i] == 0
                && t.cs[i] <= 0.0
                && t.c_seq[i] <= self.p.cmp_seq_max
                && (dup_h + dup_g) <= self.p.cmp_host_max_dup
                && t.hetc[i] <= 0.0
                && t.size[i] <= 0.0
            {
                guarded.push(i);
            }
        }
        let n_guarded = guarded.len();
        let mut dmix = vec![f64::INFINITY; nc];
        if n_guarded > 0 {
            // Build CSR of single-copy members (z2 < 0) by polymer label
            let mut pairs_ml: Vec<(usize, usize)> = Vec::with_capacity(self.n);
            for u in 0..self.n {
                if self.z2[u] < 0 {
                    pairs_ml.push((self.z1[u] as usize, u));
                }
            }
            pairs_ml.sort_unstable_by_key(|&(l, _)| l);
            let s_cnt = self.s_cnt;
            let r = 1.0 / (self.p.alpha + self.p.sys_depth * self.p.sys_depth);
            let em_iters = self.p.cmp_em_iters;
            let y_ref = &self.y;
            let e_ref = &self.e_exp;
            let pml_ref = &pairs_ml;
            let host_ref = &host;
            let guest_ref = &guest;
            let guarded_ref = &guarded;

            let nt = resolve_threads(self.p.threads).min(n_guarded.max(1));
            let chunk = (n_guarded + nt - 1) / nt;
            let mut results = vec![f64::INFINITY; n_guarded];
            thread::scope(|sc| {
                let mut res_r = &mut results[..];
                for ti in 0..nt {
                    let g0 = (ti * chunk).min(n_guarded);
                    let g1 = ((ti + 1) * chunk).min(n_guarded);
                    let c = g1 - g0;
                    let (rc, rn) = res_r.split_at_mut(c);
                    res_r = rn;
                    if c == 0 {
                        continue;
                    }
                    sc.spawn(move || {
                        let mut y_sub: Vec<f64> = Vec::new();
                        let mut e_sub: Vec<f64> = Vec::new();
                        let mut in_a: Vec<u8> = Vec::new();
                        for loc in 0..c {
                            let idx = guarded_ref[g0 + loc];
                            let a = guest_ref[idx];
                            let h = host_ref[idx];
                            let a0 = pml_ref.partition_point(|&(l, _)| l < a);
                            let a1 = pml_ref.partition_point(|&(l, _)| l <= a);
                            let h0 = pml_ref.partition_point(|&(l, _)| l < h);
                            let h1 = pml_ref.partition_point(|&(l, _)| l <= h);
                            let na = a1 - a0;
                            let nh = h1 - h0;
                            if na == 0 || nh == 0 {
                                continue;
                            }
                            let ntot = na + nh;
                            y_sub.clear();
                            e_sub.clear();
                            in_a.clear();
                            y_sub.reserve(ntot * s_cnt);
                            e_sub.reserve(ntot * s_cnt);
                            in_a.resize(ntot, 0u8);
                            for k in a0..a1 {
                                let u = pml_ref[k].1;
                                y_sub.extend_from_slice(&y_ref[u * s_cnt..(u + 1) * s_cnt]);
                                e_sub.extend_from_slice(&e_ref[u * s_cnt..(u + 1) * s_cnt]);
                            }
                            for k in 0..na {
                                in_a[k] = 1;
                            }
                            for k in h0..h1 {
                                let u = pml_ref[k].1;
                                y_sub.extend_from_slice(&y_ref[u * s_cnt..(u + 1) * s_cnt]);
                                e_sub.extend_from_slice(&e_ref[u * s_cnt..(u + 1) * s_cnt]);
                            }
                            let mg = mix_depth_gain(&y_sub, &e_sub, &in_a, ntot, s_cnt, r, em_iters);
                            rc[loc] = (mg - 0.5 * ((s_cnt + 1) as f64) * (ntot as f64).ln()).max(0.0);
                        }
                    });
                }
            });
            for (k, &idx) in guarded.iter().enumerate() {
                dmix[idx] = results[k];
            }
        }

        let mut df = vec![1e9f64; nc];
        for i in 0..nc {
            let ko = if f_g[i] <= 0.0 { 1.0 } else { 0.0 };
            let v = dmix[i] + t.c_seq[i] + t.copen[i] - self.p.kappa + self.p.knn_tau * ko;
            if v.is_finite() {
                df[i] = v;
            }
        }
        let (nm, tot) = self.apply_merges_incremental(&f_pa, &f_pb, &df, &t.max_bp_pair);
        (nm, tot, nc, n_guarded)
    }

    /// Full Rust `copy_absorb_round` (c6 GFA-embedded multi-copy array absorption).
    pub fn copy_absorb_round(&mut self) -> i64 {
        let (pa, pb, gain, gain_b, openv, _) = self.graph_merge_cands_par();
        if pa.is_empty() {
            return 0;
        }
        let g_cap = self.g_cap;
        let s_cnt = self.s_cnt;
        let mut n_hosts = vec![0i32; g_cap];
        let mut host = vec![0usize; pa.len()];
        let mut guest = vec![0usize; pa.len()];
        let mut hostlike = vec![false; pa.len()];
        for i in 0..pa.len() {
            let a = pa[i] as usize;
            let b = pb[i] as usize;
            if self.cnt[a] <= 0 || self.cnt[b] <= 0 {
                continue;
            }
            let (h, g) = if self.bp[a] >= self.bp[b] { (a, b) } else { (b, a) };
            host[i] = h;
            guest[i] = g;
            if gain[i] >= 1.0 && self.bp[h] >= self.p.copy_min_host_bp {
                hostlike[i] = true;
                n_hosts[g] += 1;
            }
        }

        let mut cand_a: Vec<i64> = Vec::new();
        let mut cand_h: Vec<i64> = Vec::new();
        let mut cand_c: Vec<f64> = Vec::new();
        let mut cand_g: Vec<f64> = Vec::new();
        let mut cand_gb: Vec<f64> = Vec::new();

        for i in 0..pa.len() {
            if !hostlike[i] {
                continue;
            }
            let g = guest[i];
            let h = host[i];
            if n_hosts[g] != 1 {
                continue;
            }
            if self.bp[g] < self.p.cmp_min_guest_bp
                || self.bp[g] > (self.p.copy_max_guest_frac * self.bp[h]).min(self.p.copy_max_guest_bp)
            {
                continue;
            }
            if self.has_mk[g] != 0 || self.mk_d0[h] > self.p.cmp_host_max_dup {
                continue;
            }
            if self.ns[g] <= 0.2 || self.ns[h] <= 0.2 {
                continue;
            }
            let mut lg_sum = 0.0;
            let mut lh_sum = 0.0;
            for s in 0..s_cnt {
                lg_sum += (self.sy[g * s_cnt + s] + 0.25) / self.se[g * s_cnt + s].max(1e-9);
                lh_sum += (self.sy[h * s_cnt + s] + 0.25) / self.se[h * s_cnt + s].max(1e-9);
            }
            let ratio = lg_sum / lh_sum.max(1e-9);
            let c_est = ratio.round_ties_even();
            if c_est >= 2.0 && c_est <= (self.p.copy_max as f64) {
                cand_a.push(g as i64);
                cand_h.push(h as i64);
                cand_c.push(c_est);
                cand_g.push(gain[i]);
                cand_gb.push(gain_b[i]);
            }
        }
        let m = cand_a.len();
        if m == 0 {
            return 0;
        }
        let t = self.pair_terms_par(&cand_a, &cand_h, &cand_g, &cand_gb, &openv);
        let sys2 = self.p.sys_depth * self.p.sys_depth;
        let mut df = vec![0.0f64; m];
        for i in 0..m {
            let a = cand_a[i] as usize;
            let h = cand_h[i] as usize;
            let cc = cand_c[i];
            let na = (self.bp[a] / 20_000.0).clamp(1.0, self.p.depth_neff_cap);
            let nb = (self.bp[h] / 20_000.0).clamp(1.0, self.p.depth_neff_cap);
            let oda = self.p.alpha / self.ns[a].max(1.0) + sys2 / na;
            let odb = self.p.alpha / self.ns[h].max(1.0) + sys2 / nb;
            let ra = 1.0 / oda;
            let rb = 1.0 / odb;
            let mut cd = 0.0;
            for s in 0..s_cnt {
                let ya = self.sy[a * s_cnt + s].max(0.0);
                let yb = (self.sy[h * s_cnt + s] * cc).max(0.0);
                let ea = self.se[a * s_cnt + s].max(1e-9);
                let eb = self.se[h * s_cnt + s].max(1e-9);
                let lam_ab = (ya + yb + 0.25) / (ea + eb);
                let va = 1.0 / (ya + 0.5) + oda;
                let vb = 1.0 / (yb + 0.5) + odb;
                cd += nb2_dev(ya, ea * lam_ab, ra) + nb2_dev(yb, eb * lam_ab, rb);
                cd -= 0.5 * (self.s0d[s] / (va + vb)).ln_1p();
            }
            df[i] = cd + t.c_seq[i] + t.copen[i] - self.p.kappa + self.p.c2_pen;
        }

        let mut order: Vec<usize> = (0..m).collect();
        order.sort_by(|&i, &j| df[i].total_cmp(&df[j]).then(i.cmp(&j)));
        let mut done = vec![0u8; g_cap];
        let mut add_bp = vec![0.0f64; g_cap];
        let mut nk: i64 = 0;
        let mut absorbed_map: Vec<(i64, i64)> = Vec::new();
        for &i in &order {
            if df[i] >= 0.0 {
                break;
            }
            let a = cand_a[i] as usize;
            let h = cand_h[i] as usize;
            if done[a] != 0 || done[h] != 0 {
                continue;
            }
            if add_bp[h] + self.bp[a] > self.p.copy_max_guest_frac * self.bp[h] {
                continue;
            }
            done[a] = 1;
            add_bp[h] += self.bp[a];
            absorbed_map.push((a as i64, h as i64));
            nk += 1;
        }
        if nk > 0 {
            // engine.copy_absorb_round rewrites memberships one absorption at a time, in acceptance order, from the
            // current z: own = z1 == a & (z2 < 0 | z2 == a) -> (h, h); else z1 == a -> z1 = h; z2 == a -> z2 = h.
            // So a node shared by two absorbed guests ends as (h1, h2), and a host absorbed later carries its
            // earlier guests along (a single simultaneous map left (h1, a2): tiny_4s seed 7).
            for &(a, h) in &absorbed_map {
                for u in 0..self.n {
                    let z1a = self.z1[u] == a;
                    let z2a = self.z2[u] == a;
                    if z1a && (self.z2[u] < 0 || z2a) {
                        self.z1[u] = h;
                        self.z2[u] = h;
                    } else {
                        if z1a {
                            self.z1[u] = h;
                        }
                        if z2a {
                            self.z2[u] = h;
                        }
                    }
                }
            }
            self.invalidate_epochs();
            self.recompute_stats_full();
        }
        nk
    }
}

#[derive(Default)]
pub struct PairTermsOut {
    pub cd: Vec<f64>,
    pub c_seq: Vec<f64>,
    pub cs: Vec<f64>,
    pub size: Vec<f64>,
    pub copen: Vec<f64>,
    pub hetc: Vec<f64>,
    pub max_bp_pair: Vec<f64>,
    pub scg_ovl: Vec<i64>,
}

/// merge_round's filtered candidates (graph closures, then kNN), their terms and dF (`merge_terms`).
pub struct MergeTermsOut {
    pub pa: Vec<i64>,
    pub pb: Vec<i64>,
    pub gain: Vec<f64>,
    pub gain_b: Vec<f64>,
    pub t: PairTermsOut,
    pub df: Vec<f64>,
    pub nknn: usize,
}

#[cfg(test)]
mod sgemm_tests {
    use super::{sgemm_nt, sgemm_nt_par};

    #[test]
    fn test_sgemm_nt_and_par_parity() {
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut next_f32 = || -> f32 {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            ((seed as i64 as f64) / (i64::MAX as f64)) as f32
        };

        for &(m, n, k) in &[
            (0usize, 16usize, 8usize),
            (17, 19, 13),
            (137, 1003, 168),
            (512, 2053, 136),
            (1029, 257, 32),
        ] {
            let a: Vec<f32> = (0..m * k).map(|_| next_f32()).collect();
            let b: Vec<f32> = (0..n * k).map(|_| next_f32()).collect();
            let mut c_1t = vec![-1.0f32; m * n];
            let mut c_8t = vec![-2.0f32; m * n];
            sgemm_nt(m, n, k, &a, &b, &mut c_1t);
            sgemm_nt_par(m, n, k, &a, &b, &mut c_8t, 8);
            assert_eq!(c_1t, c_8t, "1T vs 8T mismatch for ({m}, {n}, {k})");
            for i in 0..m {
                for j in 0..n {
                    let mut ref_dot = 0.0f64;
                    for p in 0..k {
                        ref_dot += (a[i * k + p] as f64) * (b[j * k + p] as f64);
                    }
                    let err = (c_1t[i * n + j] as f64 - ref_dot).abs();
                    assert!(err < 1e-4, "err={err} at ({i},{j}) for ({m},{n},{k})");
                }
            }
        }
    }
}
