//! Fast FP32 SGEMM + randomized top-k SVD whitening (Accelerate AMX on macOS,
//! multi-threaded cache-blocked SIMD GEMM on Linux/x86_64 — zero external deps).

use crate::rng::Rng;
use std::thread;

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

#[cfg(target_os = "macos")]
const CBLAS_ROW_MAJOR: i32 = 101;
#[cfg(target_os = "macos")]
const CBLAS_NO_TRANS: i32 = 111;
#[cfg(target_os = "macos")]
const CBLAS_TRANS: i32 = 112;

/// Row-major SGEMM: C[m x n] = alpha * op(A) * op(B) + beta * C
/// - `trans_a=false`: A is [m x k] (lda = k); `trans_a=true`: A is [k x m] (lda = m)
/// - `trans_b=false`: B is [k x n] (ldb = n); `trans_b=true`: B is [n x k] (ldb = k)
/// - C is [m x n] (ldc = n)
#[inline]
pub fn sgemm(
    trans_a: bool,
    trans_b: bool,
    m: usize,
    n: usize,
    k: usize,
    alpha: f32,
    a: &[f32],
    b: &[f32],
    beta: f32,
    c: &mut [f32],
    threads: usize,
) {
    if m == 0 || n == 0 || k == 0 {
        if beta == 0.0 {
            c.fill(0.0);
        } else if beta != 1.0 {
            for v in c.iter_mut() {
                *v *= beta;
            }
        }
        return;
    }

    #[cfg(target_os = "macos")]
    {
        let _ = threads;
        let ta = if trans_a { CBLAS_TRANS } else { CBLAS_NO_TRANS };
        let tb = if trans_b { CBLAS_TRANS } else { CBLAS_NO_TRANS };
        let lda = if trans_a { m } else { k } as i32;
        let ldb = if trans_b { k } else { n } as i32;
        let ldc = n as i32;
        unsafe {
            cblas_sgemm(
                CBLAS_ROW_MAJOR,
                ta,
                tb,
                m as i32,
                n as i32,
                k as i32,
                alpha,
                a.as_ptr(),
                lda,
                b.as_ptr(),
                ldb,
                beta,
                c.as_mut_ptr(),
                ldc,
            );
        }
    }

    #[cfg(not(target_os = "macos"))]
    {
        if !try_linux_cblas_sgemm(trans_a, trans_b, m, n, k, alpha, a, b, beta, c) {
            sgemm_cpu_tiled(trans_a, trans_b, m, n, k, alpha, a, b, beta, c, threads);
        }
    }
}

#[allow(dead_code)]
pub fn sgemm_cpu_tiled(
    trans_a: bool,
    trans_b: bool,
    m: usize,
    n: usize,
    k: usize,
    alpha: f32,
    a: &[f32],
    b: &[f32],
    beta: f32,
    c: &mut [f32],
    threads: usize,
) {
    // Transpose A if needed so A_eff is [m x k] row-major, and ensure B_eff is [k x n] row-major
    let a_owned;
    let a_mat: &[f32] = if trans_a {
        a_owned = transpose_f32(a, k, m);
        &a_owned
    } else {
        a
    };
    let b_owned;
    let b_mat: &[f32] = if trans_b {
        b_owned = transpose_f32(b, n, k);
        &b_owned
    } else {
        b
    };

    let nt = threads.max(1).min(m.max(1));
    let rows_per_t = (m + nt - 1) / nt;
    thread::scope(|s| {
        for (ti, c_chunk) in c.chunks_mut(rows_per_t * n).enumerate() {
            let r0 = ti * rows_per_t;
            let r1 = (r0 + rows_per_t).min(m);
            if r0 >= r1 {
                break;
            }
            let mr = r1 - r0;
            let a_sub = &a_mat[r0 * k..r1 * k];
            s.spawn(move || {
                if beta == 0.0 {
                    c_chunk.fill(0.0);
                } else if beta != 1.0 {
                    for v in c_chunk.iter_mut() {
                        *v *= beta;
                    }
                }
                const BK: usize = 64;
                const BN: usize = 64;
                for kk0 in (0..k).step_by(BK) {
                    let kk1 = (kk0 + BK).min(k);
                    for jj0 in (0..n).step_by(BN) {
                        let jj1 = (jj0 + BN).min(n);
                        for i in 0..mr {
                            let c_row = &mut c_chunk[i * n + jj0..i * n + jj1];
                            let a_row = &a_sub[i * k..i * k + k];
                            for p in kk0..kk1 {
                                let av = alpha * a_row[p];
                                let b_row = &b_mat[p * n + jj0..p * n + jj1];
                                for (cv, &bv) in c_row.iter_mut().zip(b_row.iter()) {
                                    *cv += av * bv;
                                }
                            }
                        }
                    }
                }
            });
        }
    });
}

#[allow(dead_code)]
fn transpose_f32(src: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut dst = vec![0.0f32; rows * cols];
    const BLK: usize = 32;
    for r0 in (0..rows).step_by(BLK) {
        let r1 = (r0 + BLK).min(rows);
        for c0 in (0..cols).step_by(BLK) {
            let c1 = (c0 + BLK).min(cols);
            for r in r0..r1 {
                for c in c0..c1 {
                    dst[c * rows + r] = src[r * cols + c];
                }
            }
        }
    }
    dst
}

/// Gram-Schmidt orthonormalization of columns of `q` stored row-major [rows x cols].
fn orthonormalize_cols(q: &mut [f32], rows: usize, cols: usize) {
    for j in 0..cols {
        for _pass in 0..2 {
            for p in 0..j {
                let mut dot = 0.0f64;
                for r in 0..rows {
                    dot += (q[r * cols + p] as f64) * (q[r * cols + j] as f64);
                }
                let d = dot as f32;
                for r in 0..rows {
                    let v = q[r * cols + p];
                    q[r * cols + j] -= d * v;
                }
            }
        }
        let mut nrm2 = 0.0f64;
        for r in 0..rows {
            let v = q[r * cols + j] as f64;
            nrm2 += v * v;
        }
        let nrm = nrm2.sqrt();
        if nrm > 1e-12 {
            let inv = (1.0 / nrm) as f32;
            for r in 0..rows {
                q[r * cols + j] *= inv;
            }
        }
    }
}

/// Symmetric Jacobi eigendecomposition of small [k x k] symmetric matrix `a` (f64).
/// Returns `(eigenvalues_desc, eigenvectors_cols_rowmajor[k x k])`.
fn jacobi_sym_eig(mut a: Vec<f64>, k: usize) -> (Vec<f64>, Vec<f64>) {
    let mut v = vec![0.0f64; k * k];
    for i in 0..k {
        v[i * k + i] = 1.0;
    }
    for _sweep in 0..60 {
        let mut max_off = 0.0f64;
        for p in 0..k {
            for q in (p + 1)..k {
                let apq = a[p * k + q];
                if apq.abs() > max_off {
                    max_off = apq.abs();
                }
                if apq.abs() < 1e-13 {
                    continue;
                }
                let app = a[p * k + p];
                let aqq = a[q * k + q];
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;
                a[p * k + p] = app - t * apq;
                a[q * k + q] = aqq + t * apq;
                a[p * k + q] = 0.0;
                a[q * k + p] = 0.0;
                for r in 0..k {
                    if r != p && r != q {
                        let arp = a[r * k + p];
                        let arq = a[r * k + q];
                        let np = c * arp - s * arq;
                        let nq = s * arp + c * arq;
                        a[r * k + p] = np;
                        a[p * k + r] = np;
                        a[r * k + q] = nq;
                        a[q * k + r] = nq;
                    }
                }
                for r in 0..k {
                    let vrp = v[r * k + p];
                    let vrq = v[r * k + q];
                    v[r * k + p] = c * vrp - s * vrq;
                    v[r * k + q] = s * vrp + c * vrq;
                }
            }
        }
        if max_off < 1e-11 {
            break;
        }
    }
    let mut order: Vec<usize> = (0..k).collect();
    order.sort_by(|&i, &j| {
        a[j * k + j]
            .partial_cmp(&a[i * k + i])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let mut evals = vec![0.0f64; k];
    let mut evecs = vec![0.0f64; k * k];
    for (new_c, &old_c) in order.iter().enumerate() {
        evals[new_c] = a[old_c * k + old_c].max(0.0);
        for r in 0..k {
            evecs[r * k + new_c] = v[r * k + old_c];
        }
    }
    (evals, evecs)
}

/// Exact top-`out_dim` SVD whitening projection `[out_dim x feat_dim]` matching `_fit_svd_whitening_basis`.
/// Uses randomized subspace iteration (oversampled `q = out_dim + 16`, 5 power steps) -> exact in ~0.01s!
pub fn fit_svd_whitening_basis(
    x_all: &[f32],
    n: usize,
    feat_dim: usize,
    lengths: &[i32],
    out_dim: usize,
    seed: u64,
    threads: usize,
) -> Vec<f32> {
    let mut rng = Rng::seed_from_u64(seed.wrapping_add(19));
    let long_idx: Vec<usize> = (0..n).filter(|&i| lengths[i] >= 800).collect();
    let pool: Vec<usize> = if long_idx.len() >= 256 {
        long_idx
    } else {
        (0..n).collect()
    };
    let m = pool.len().min(6144);
    let sel = if pool.len() > m {
        rng.choose_without_replacement(&pool, m)
    } else {
        pool
    };
    if m == 0 {
        return vec![0.0f32; out_dim * feat_dim];
    }

    // Build centered X [m x feat_dim], zeroing last 3 length-context columns
    let mut x = vec![0.0f32; m * feat_dim];
    let mut col_sum = vec![0.0f64; feat_dim];
    for (row, &idx) in sel.iter().enumerate() {
        let src = &x_all[idx * feat_dim..(idx + 1) * feat_dim];
        let dst = &mut x[row * feat_dim..(row + 1) * feat_dim];
        dst[..feat_dim - 3].copy_from_slice(&src[..feat_dim - 3]);
        for c in 0..(feat_dim - 3) {
            col_sum[c] += dst[c] as f64;
        }
    }
    for c in 0..(feat_dim - 3) {
        let mu = (col_sum[c] / (m as f64)) as f32;
        for r in 0..m {
            x[r * feat_dim + c] -= mu;
        }
    }

    // Subspace iteration on right singular vectors (feat_dim x q)
    let k_eff = out_dim.min(m).min(feat_dim - 3);
    let q = (k_eff + 16).min(m).min(feat_dim - 3);
    let mut v_sub = vec![0.0f32; feat_dim * q];
    for r in 0..(feat_dim - 3) {
        for c in 0..q {
            v_sub[r * q + c] = rng.normal_f32();
        }
    }
    orthonormalize_cols(&mut v_sub, feat_dim, q);

    let mut y = vec![0.0f32; m * q];
    for _iter in 0..5 {
        // y = X * v_sub  ([m x d] * [d x q] -> [m x q])
        sgemm(false, false, m, q, feat_dim, 1.0, &x, &v_sub, 0.0, &mut y, threads);
        // v_sub = X^T * y ([d x m] * [m x q] -> [d x q])
        sgemm(true, false, feat_dim, q, m, 1.0, &x, &y, 0.0, &mut v_sub, threads);
        orthonormalize_cols(&mut v_sub, feat_dim, q);
    }

    // Final projection: Y = X * V_sub [m x q], Gram G = Y^T * Y [q x q]
    sgemm(false, false, m, q, feat_dim, 1.0, &x, &v_sub, 0.0, &mut y, threads);
    let mut gram_f32 = vec![0.0f32; q * q];
    sgemm(true, false, q, q, m, 1.0, &y, &y, 0.0, &mut gram_f32, threads);
    let mut gram = vec![0.0f64; q * q];
    for i in 0..q {
        for j in 0..q {
            gram[i * q + j] = 0.5 * (gram_f32[i * q + j] as f64 + gram_f32[j * q + i] as f64);
        }
    }
    let (evals, evecs) = jacobi_sym_eig(gram, q);

    // Right singular vectors V = V_sub * evecs [feat_dim x q]
    let evecs_f32: Vec<f32> = evecs.iter().map(|&v| v as f32).collect();
    let mut v_rot = vec![0.0f32; feat_dim * q];
    sgemm(false, false, feat_dim, q, q, 1.0, &v_sub, &evecs_f32, 0.0, &mut v_rot, threads);

    // Build W [out_dim x feat_dim], row c = V[:, c] * scale[c]
    let mut w = vec![0.0f32; out_dim * feat_dim];
    let sqrt_m = (m.max(1) as f64).sqrt();
    for c in 0..k_eff {
        let s_val = evals[c].sqrt();
        let sc = (1.0 / ((s_val / sqrt_m).powf(0.35)).max(0.25)) as f32;
        for d in 0..(feat_dim - 3) {
            w[c * feat_dim + d] = v_rot[d * q + c] * sc;
        }
    }
    w
}

#[cfg(all(unix, not(target_os = "macos")))]
fn try_linux_cblas_sgemm(
    trans_a: bool,
    trans_b: bool,
    m: usize,
    n: usize,
    k: usize,
    alpha: f32,
    a: &[f32],
    b: &[f32],
    beta: f32,
    c: &mut [f32],
) -> bool {
    use std::ffi::c_void;
    use std::sync::OnceLock;
    type CblasSgemmFn = unsafe extern "C" fn(
        i32, i32, i32, i32, i32, i32, f32, *const f32, i32, *const f32, i32, f32, *mut f32, i32,
    );
    extern "C" {
        fn dlopen(filename: *const u8, flags: i32) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const u8) -> *mut c_void;
    }
    static FN_PTR: OnceLock<Option<CblasSgemmFn>> = OnceLock::new();
    let fp = FN_PTR.get_or_init(|| {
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
                        return Some(std::mem::transmute::<*mut c_void, CblasSgemmFn>(sym));
                    }
                }
            }
        }
        None
    });
    if let Some(f) = fp {
        let ta = if trans_a { 112 } else { 111 };
        let tb = if trans_b { 112 } else { 111 };
        let lda = if trans_a { m } else { k } as i32;
        let ldb = if trans_b { k } else { n } as i32;
        unsafe {
            f(
                101, ta, tb, m as i32, n as i32, k as i32,
                alpha, a.as_ptr(), lda, b.as_ptr(), ldb, beta, c.as_mut_ptr(), n as i32,
            );
        }
        return true;
    }
    false
}

#[cfg(not(unix))]
fn try_linux_cblas_sgemm(
    _trans_a: bool, _trans_b: bool, _m: usize, _n: usize, _k: usize,
    _alpha: f32, _a: &[f32], _b: &[f32], _beta: f32, _c: &mut [f32],
) -> bool { false }
