//! Exact `GradedMetricNet` (717 -> 256 -> 256 -> 48 Pre-Norm ResNet + SVD skip + monotonic uncertainty)
//! with fused single-batch forward/backward SGEMM, multi-threaded elementwise & InfoNCE kernels,
//! AdamW + CosineAnnealingLR + global L2 grad clip, and 16-D signed-Laplacian phase subspace.

use crate::blas::sgemm;
use crate::features::FEAT_DIM;
use crate::rng::Rng;
use std::f32::consts::PI;
use std::thread;

#[derive(Clone)]
pub struct ModelConfig {
    pub evo_dim: usize,
    pub phase_dim: usize,
    pub hidden_dim: usize,
    pub dropout: f32,
    pub steps: usize,
    pub batch_size: usize,
    pub grad_pair_batch: usize,
    pub lr: f32,
    pub weight_decay: f32,
    pub temperature: f32,
    pub huber_delta: f32,
    pub chordal_weight: f32,
    pub rank_weight: f32,
    pub isotropy_weight: f32,
    pub strain_cap: f32,
    pub phase_beta: f32,
    pub seed: u64,
}

impl Default for ModelConfig {
    fn default() -> Self {
        Self {
            evo_dim: 48,
            phase_dim: 16,
            hidden_dim: 256,
            dropout: 0.05,
            steps: 240,
            batch_size: 512,
            grad_pair_batch: 1024,
            lr: 2.0e-3,
            weight_decay: 1e-4,
            temperature: 0.14,
            huber_delta: 0.12,
            chordal_weight: 0.40,
            rank_weight: 0.35,
            isotropy_weight: 0.60,
            strain_cap: 0.72,
            phase_beta: 0.40,
            seed: 42,
        }
    }
}

pub struct Param {
    pub w: Vec<f32>,
    pub g: Vec<f32>,
    pub m: Vec<f32>,
    pub v: Vec<f32>,
    pub decay: bool,
}

impl Param {
    fn new(w: Vec<f32>, decay: bool) -> Self {
        let n = w.len();
        Self { w, g: vec![0.0; n], m: vec![0.0; n], v: vec![0.0; n], decay }
    }
    fn zero_grad(&mut self) { self.g.fill(0.0); }
    fn grad_norm2(&self) -> f64 {
        let mut s = 0.0f64;
        for &v in &self.g { s += (v as f64) * (v as f64); }
        s
    }
    fn adamw_step(&mut self, lr: f32, wd: f32, clip_scale: f32, bc1: f32, bc2: f32) {
        const B1: f32 = 0.9;
        const B2: f32 = 0.999;
        const EPS: f32 = 1e-8;
        let wd_fac = if self.decay { 1.0 - lr * wd } else { 1.0 };
        for i in 0..self.w.len() {
            let gi = self.g[i] * clip_scale;
            let mi = B1 * self.m[i] + (1.0 - B1) * gi;
            let vi = B2 * self.v[i] + (1.0 - B2) * gi * gi;
            self.m[i] = mi;
            self.v[i] = vi;
            let mhat = mi * bc1;
            let vhat = vi * bc2;
            self.w[i] = self.w[i] * wd_fac - lr * mhat / (vhat.sqrt() + EPS);
        }
    }
}

struct Linear {
    in_d: usize,
    out_d: usize,
    w: Param,
    b: Option<Param>,
}

impl Linear {
    fn new(in_d: usize, out_d: usize, with_bias: bool, rng: &mut Rng) -> Self {
        let bound = 1.0 / (in_d as f32).sqrt();
        let w: Vec<f32> = (0..out_d * in_d).map(|_| rng.uniform_f32(-bound, bound)).collect();
        let b = if with_bias {
            Some(Param::new((0..out_d).map(|_| rng.uniform_f32(-bound, bound)).collect(), false))
        } else {
            None
        };
        Self { in_d, out_d, w: Param::new(w, true), b }
    }

    fn forward(&self, x: &[f32], n: usize, out: &mut [f32], threads: usize) {
        sgemm(false, true, n, self.out_d, self.in_d, 1.0, x, &self.w.w, 0.0, out, threads);
        if let Some(ref b) = self.b {
            let bv = &b.w;
            let d = self.out_d;
            if n >= 2048 && threads > 1 {
                let nt = threads.min(n / 512).max(1);
                let rpt = (n + nt - 1) / nt;
                thread::scope(|s| {
                    for chunk in out.chunks_mut(rpt * d) {
                        s.spawn(move || {
                            for row in chunk.chunks_exact_mut(d) {
                                for j in 0..d { row[j] += bv[j]; }
                            }
                        });
                    }
                });
            } else {
                for row in out.chunks_exact_mut(d) {
                    for j in 0..d { row[j] += bv[j]; }
                }
            }
        }
    }

    fn backward(&mut self, x: &[f32], dy: &[f32], n: usize, dx: &mut [f32], accum_dx: bool, threads: usize) {
        sgemm(true, false, self.out_d, self.in_d, n, 1.0, dy, x, 1.0, &mut self.w.g, threads);
        if let Some(ref mut b) = self.b {
            let bg = &mut b.g;
            let d = self.out_d;
            for row in dy.chunks_exact(d) {
                for j in 0..d { bg[j] += row[j]; }
            }
        }
        sgemm(false, false, n, self.in_d, self.out_d, 1.0, dy, &self.w.w, if accum_dx { 1.0 } else { 0.0 }, dx, threads);
    }
}

struct LayerNorm {
    dim: usize,
    gamma: Param,
    beta: Param,
}

impl LayerNorm {
    fn new(dim: usize) -> Self {
        Self {
            dim,
            gamma: Param::new(vec![1.0; dim], false),
            beta: Param::new(vec![0.0; dim], false),
        }
    }

    fn forward_par(&self, x: &[f32], n: usize, threads: usize) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let d = self.dim;
        let inv_d = 1.0 / (d as f32);
        let mut y = vec![0.0f32; n * d];
        let mut xhat = vec![0.0f32; n * d];
        let mut inv_std = vec![0.0f32; n];
        let gamma = &self.gamma.w;
        let beta = &self.beta.w;

        let nt = if n >= 256 { threads.min(n / 64).max(1) } else { 1 };
        let rpt = (n + nt - 1) / nt;
        thread::scope(|s| {
            let mut y_rem = y.as_mut_slice();
            let mut xh_rem = xhat.as_mut_slice();
            let mut is_rem = inv_std.as_mut_slice();
            for ti in 0..nt {
                let r0 = ti * rpt;
                if r0 >= n { break; }
                let r1 = (r0 + rpt).min(n);
                let cnt = r1 - r0;
                let (yc, yr) = y_rem.split_at_mut(cnt * d); y_rem = yr;
                let (xhc, xhr) = xh_rem.split_at_mut(cnt * d); xh_rem = xhr;
                let (isc, isr) = is_rem.split_at_mut(cnt); is_rem = isr;
                let xc = &x[r0 * d..r1 * d];
                s.spawn(move || {
                    for i in 0..cnt {
                        let xr = &xc[i * d..(i + 1) * d];
                        let mut mean = 0.0f32;
                        for &v in xr { mean += v; }
                        mean *= inv_d;
                        let mut var = 0.0f32;
                        for &v in xr { let t = v - mean; var += t * t; }
                        var *= inv_d;
                        let istd = 1.0 / (var + 1e-5).sqrt();
                        isc[i] = istd;
                        let yr_ = &mut yc[i * d..(i + 1) * d];
                        let xhr_ = &mut xhc[i * d..(i + 1) * d];
                        for j in 0..d {
                            let xh = (xr[j] - mean) * istd;
                            xhr_[j] = xh;
                            yr_[j] = xh * gamma[j] + beta[j];
                        }
                    }
                });
            }
        });
        (y, xhat, inv_std)
    }

    fn forward_eval_into(&self, x: &[f32], n: usize, y: &mut [f32], threads: usize) {
        let d = self.dim;
        let inv_d = 1.0 / (d as f32);
        let gamma = &self.gamma.w;
        let beta = &self.beta.w;
        let nt = if n >= 512 { threads.min(n / 128).max(1) } else { 1 };
        let rpt = (n + nt - 1) / nt;
        thread::scope(|s| {
            let mut y_rem = y;
            for ti in 0..nt {
                let r0 = ti * rpt;
                if r0 >= n { break; }
                let r1 = (r0 + rpt).min(n);
                let cnt = r1 - r0;
                let (yc, yr) = y_rem.split_at_mut(cnt * d); y_rem = yr;
                let xc = &x[r0 * d..r1 * d];
                s.spawn(move || {
                    for i in 0..cnt {
                        let xr = &xc[i * d..(i + 1) * d];
                        let mut mean = 0.0f32;
                        for &v in xr { mean += v; }
                        mean *= inv_d;
                        let mut var = 0.0f32;
                        for &v in xr { let t = v - mean; var += t * t; }
                        var *= inv_d;
                        let istd = 1.0 / (var + 1e-5).sqrt();
                        let yr_ = &mut yc[i * d..(i + 1) * d];
                        for j in 0..d {
                            yr_[j] = (xr[j] - mean) * istd * gamma[j] + beta[j];
                        }
                    }
                });
            }
        });
    }

    fn backward_par(&mut self, dy: &[f32], xhat: &[f32], inv_std: &[f32], n: usize, dx: &mut [f32], threads: usize) {
        let d = self.dim;
        let inv_d = 1.0 / (d as f32);
        let gamma = &self.gamma.w;
        let nt = if n >= 256 { threads.min(n / 64).max(1) } else { 1 };
        let rpt = (n + nt - 1) / nt;
        let partials: Vec<(Vec<f32>, Vec<f32>)> = thread::scope(|s| {
            let mut dx_rem = dx;
            let mut handles = Vec::with_capacity(nt);
            for ti in 0..nt {
                let r0 = ti * rpt;
                if r0 >= n { break; }
                let r1 = (r0 + rpt).min(n);
                let cnt = r1 - r0;
                let (dxc, dxr) = dx_rem.split_at_mut(cnt * d); dx_rem = dxr;
                let dyc = &dy[r0 * d..r1 * d];
                let xhc = &xhat[r0 * d..r1 * d];
                let isc = &inv_std[r0..r1];
                handles.push(s.spawn(move || {
                    let mut dg = vec![0.0f32; d];
                    let mut db = vec![0.0f32; d];
                    for i in 0..cnt {
                        let dyr = &dyc[i * d..(i + 1) * d];
                        let xhr = &xhc[i * d..(i + 1) * d];
                        let dxr_ = &mut dxc[i * d..(i + 1) * d];
                        let istd = isc[i];
                        let mut sum_dyg = 0.0f32;
                        let mut sum_dyg_xh = 0.0f32;
                        for j in 0..d {
                            let dyg = dyr[j] * gamma[j];
                            dg[j] += dyr[j] * xhr[j];
                            db[j] += dyr[j];
                            sum_dyg += dyg;
                            sum_dyg_xh += dyg * xhr[j];
                        }
                        for j in 0..d {
                            let dyg = dyr[j] * gamma[j];
                            dxr_[j] = (dyg - (sum_dyg + xhr[j] * sum_dyg_xh) * inv_d) * istd;
                        }
                    }
                    (dg, db)
                }));
            }
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        for (dg, db) in partials {
            for j in 0..d {
                self.gamma.g[j] += dg[j];
                self.beta.g[j] += db[j];
            }
        }
    }
}

struct ResBlock {
    ln: LayerNorm,
    fc1: Linear,
    fc2: Linear,
    dropout: f32,
}

struct ResBlockCache {
    ln_y: Vec<f32>,
    ln_xhat: Vec<f32>,
    ln_istd: Vec<f32>,
    fc1_pre: Vec<f32>,
    act_drop: Vec<f32>,
    drop_mask: Vec<f32>,
}

impl ResBlock {
    fn new(dim: usize, dropout: f32, rng: &mut Rng) -> Self {
        Self {
            ln: LayerNorm::new(dim),
            fc1: Linear::new(dim, dim, true, rng),
            fc2: Linear::new(dim, dim, true, rng),
            dropout,
        }
    }

    fn forward_train(&self, x: &[f32], n: usize, rng: &mut Rng, threads: usize) -> (Vec<f32>, ResBlockCache) {
        let d = self.ln.dim;
        let (ln_y, ln_xhat, ln_istd) = self.ln.forward_par(x, n, threads);
        let mut fc1_pre = vec![0.0f32; n * d];
        self.fc1.forward(&ln_y, n, &mut fc1_pre, threads);

        let keep_p = 1.0 - self.dropout;
        let scale = 1.0 / keep_p.max(1e-6);
        let drop_p = self.dropout;
        let mut act_drop = vec![0.0f32; n * d];
        let mut drop_mask = vec![0.0f32; n * d];

        // Parallel SiLU + independent deterministic per-chunk dropout PRNGs!
        let nt = if n >= 256 { threads.min(n / 64).max(1) } else { 1 };
        let rpt = (n + nt - 1) / nt;
        let seeds: Vec<u64> = (0..nt).map(|_| rng.next_u64()).collect();
        thread::scope(|s| {
            let mut ad_rem = act_drop.as_mut_slice();
            let mut dm_rem = drop_mask.as_mut_slice();
            for ti in 0..nt {
                let r0 = ti * rpt;
                if r0 >= n { break; }
                let r1 = (r0 + rpt).min(n);
                let len = (r1 - r0) * d;
                let (adc, adr) = ad_rem.split_at_mut(len); ad_rem = adr;
                let (dmc, dmr) = dm_rem.split_at_mut(len); dm_rem = dmr;
                let pre = &fc1_pre[r0 * d..r1 * d];
                let sd = seeds[ti];
                s.spawn(move || {
                    let mut lrng = Rng::seed_from_u64(sd);
                    for i in 0..len {
                        let v = pre[i];
                        let sv = v / (1.0 + fast_exp(-v));
                        if drop_p > 0.0 && lrng.next_f32() < drop_p {
                            dmc[i] = 0.0;
                            adc[i] = 0.0;
                        } else {
                            dmc[i] = scale;
                            adc[i] = sv * scale;
                        }
                    }
                });
            }
        });

        let mut y = vec![0.0f32; n * d];
        self.fc2.forward(&act_drop, n, &mut y, threads);
        for i in 0..(n * d) { y[i] += x[i]; }
        (y, ResBlockCache { ln_y, ln_xhat, ln_istd, fc1_pre, act_drop, drop_mask })
    }

    fn forward_eval(&self, x: &[f32], n: usize, out: &mut [f32], ln_buf: &mut [f32], tmp: &mut [f32], threads: usize) {
        let d = self.ln.dim;
        self.ln.forward_eval_into(x, n, ln_buf, threads);
        self.fc1.forward(ln_buf, n, tmp, threads);
        let tot = n * d;
        if n >= 512 && threads > 1 {
            let nt = threads.min(n / 128).max(1);
            let chunk = (tot + nt - 1) / nt;
            thread::scope(|s| {
                for c in tmp.chunks_mut(chunk) {
                    s.spawn(move || {
                        for v in c.iter_mut() { *v /= 1.0 + fast_exp(-*v); }
                    });
                }
            });
        } else {
            for v in tmp.iter_mut() { *v /= 1.0 + fast_exp(-*v); }
        }
        self.fc2.forward(tmp, n, out, threads);
        for i in 0..tot { out[i] += x[i]; }
    }

    fn backward(&mut self, dy: &[f32], cache: &ResBlockCache, n: usize, dx: &mut [f32], threads: usize) {
        let d = self.ln.dim;
        let mut d_act = vec![0.0f32; n * d];
        self.fc2.backward(&cache.act_drop, dy, n, &mut d_act, false, threads);
        let tot = n * d;
        let nt = if n >= 256 { threads.min(n / 64).max(1) } else { 1 };
        let chunk = (tot + nt - 1) / nt;
        thread::scope(|s| {
            let mut rem = d_act.as_mut_slice();
            for ti in 0..nt {
                let s0 = ti * chunk;
                if s0 >= tot { break; }
                let s1 = (s0 + chunk).min(tot);
                let (c, r) = rem.split_at_mut(s1 - s0); rem = r;
                let pre = &cache.fc1_pre[s0..s1];
                let dm = &cache.drop_mask[s0..s1];
                s.spawn(move || {
                    for i in 0..c.len() {
                        let v = pre[i];
                        let sig = 1.0 / (1.0 + fast_exp(-v));
                        c[i] *= dm[i] * sig * (1.0 + v * (1.0 - sig));
                    }
                });
            }
        });
        let mut d_lny = vec![0.0f32; n * d];
        self.fc1.backward(&cache.ln_y, &d_act, n, &mut d_lny, false, threads);
        self.ln.backward_par(&d_lny, &cache.ln_xhat, &cache.ln_istd, n, dx, threads);
        for i in 0..tot { dx[i] += dy[i]; }
    }
}

pub struct GradedMetricNet {
    pub in_dim: usize,
    pub hidden_dim: usize,
    pub evo_dim: usize,
    in_proj: Linear,
    block1: ResBlock,
    block2: ResBlock,
    out_ln: LayerNorm,
    evo_head: Linear,
    skip_proj: Linear,
    unc_fc1: Linear,
    unc_fc2: Linear,
    log_len_scale: Param,
    log_floor: Param,
}

#[allow(dead_code)]
pub struct FwdCache {
    n: usize,
    x_seq: Vec<f32>,
    h0: Vec<f32>,
    b1: ResBlockCache,
    h1: Vec<f32>,
    b2: ResBlockCache,
    h2: Vec<f32>,
    out_hn: Vec<f32>,
    out_xhat: Vec<f32>,
    out_istd: Vec<f32>,
    z_raw: Vec<f32>,
    z_inv_norm: Vec<f32>,
    pub z: Vec<f32>,
    n_unc: usize,
    unc_pre1: Vec<f32>,
    unc_act1: Vec<f32>,
    unc_raw: Vec<f32>,
    inv_len_factor: Vec<f32>,
    pub log_var: Vec<f32>,
}

impl GradedMetricNet {
    pub fn new(in_dim: usize, hidden_dim: usize, evo_dim: usize, dropout: f32, svd_basis: &[f32], seed: u64) -> Self {
        let mut rng = Rng::seed_from_u64(seed);
        let in_proj = Linear::new(in_dim, hidden_dim, true, &mut rng);
        let block1 = ResBlock::new(hidden_dim, dropout, &mut rng);
        let block2 = ResBlock::new(hidden_dim, dropout, &mut rng);
        let out_ln = LayerNorm::new(hidden_dim);
        let mut evo_head = Linear::new(hidden_dim, evo_dim, true, &mut rng);
        for v in &mut evo_head.w.w { *v = rng.normal_f32() * 0.02; }
        if let Some(ref mut b) = evo_head.b { b.w.fill(0.0); }
        let mut skip_proj = Linear::new(in_dim, evo_dim, false, &mut rng);
        skip_proj.w.w.copy_from_slice(svd_basis);
        let unc_fc1 = Linear::new(hidden_dim, 48, true, &mut rng);
        let unc_fc2 = Linear::new(48, 1, true, &mut rng);
        let log_len_scale = Param::new(vec![-2.6], false);
        let log_floor = Param::new(vec![-4.5], false);
        Self {
            in_dim, hidden_dim, evo_dim,
            in_proj, block1, block2, out_ln, evo_head, skip_proj,
            unc_fc1, unc_fc2, log_len_scale, log_floor,
        }
    }

    fn all_params_mut(&mut self) -> Vec<&mut Param> {
        let mut v: Vec<&mut Param> = Vec::with_capacity(24);
        v.push(&mut self.in_proj.w);
        if let Some(ref mut b) = self.in_proj.b { v.push(b); }
        v.push(&mut self.block1.ln.gamma); v.push(&mut self.block1.ln.beta);
        v.push(&mut self.block1.fc1.w); if let Some(ref mut b) = self.block1.fc1.b { v.push(b); }
        v.push(&mut self.block1.fc2.w); if let Some(ref mut b) = self.block1.fc2.b { v.push(b); }
        v.push(&mut self.block2.ln.gamma); v.push(&mut self.block2.ln.beta);
        v.push(&mut self.block2.fc1.w); if let Some(ref mut b) = self.block2.fc1.b { v.push(b); }
        v.push(&mut self.block2.fc2.w); if let Some(ref mut b) = self.block2.fc2.b { v.push(b); }
        v.push(&mut self.out_ln.gamma); v.push(&mut self.out_ln.beta);
        v.push(&mut self.evo_head.w); if let Some(ref mut b) = self.evo_head.b { v.push(b); }
        v.push(&mut self.skip_proj.w);
        v.push(&mut self.unc_fc1.w); if let Some(ref mut b) = self.unc_fc1.b { v.push(b); }
        v.push(&mut self.unc_fc2.w); if let Some(ref mut b) = self.unc_fc2.b { v.push(b); }
        v.push(&mut self.log_len_scale);
        v.push(&mut self.log_floor);
        v
    }

    pub fn zero_grad(&mut self) {
        for p in self.all_params_mut() { p.zero_grad(); }
    }

    pub fn step(&mut self, step_idx: usize, lr: f32, wd: f32, max_norm: f32) {
        let mut norm2 = 0.0f64;
        for p in self.all_params_mut() { norm2 += p.grad_norm2(); }
        let norm = norm2.sqrt() as f32;
        let clip_scale = if norm > max_norm { max_norm / (norm + 1e-6) } else { 1.0 };
        let t = (step_idx + 1) as i32;
        let bc1 = 1.0 / (1.0 - 0.9f32.powi(t));
        let bc2 = 1.0 / (1.0 - 0.999f32.powi(t));
        for p in self.all_params_mut() {
            p.adamw_step(lr, wd, clip_scale, bc1, bc2);
        }
    }

    pub fn forward_train(
        &self,
        x_in: &[f32],
        n: usize,
        lengths_unc: &[f32],
        rng: &mut Rng,
        threads: usize,
    ) -> FwdCache {
        let d_in = self.in_dim;
        let d_h = self.hidden_dim;
        let d_e = self.evo_dim;
        let mut x_seq = x_in.to_vec();
        for i in 0..n {
            x_seq[i * d_in + d_in - 3] = 0.0;
            x_seq[i * d_in + d_in - 2] = 0.0;
            x_seq[i * d_in + d_in - 1] = 0.0;
        }
        let mut h0 = vec![0.0f32; n * d_h];
        self.in_proj.forward(&x_seq, n, &mut h0, threads);
        let (h1, b1) = self.block1.forward_train(&h0, n, rng, threads);
        let (h2, b2) = self.block2.forward_train(&h1, n, rng, threads);
        let (out_hn, out_xhat, out_istd) = self.out_ln.forward_par(&h2, n, threads);

        let mut z_raw = vec![0.0f32; n * d_e];
        let mut z_skip = vec![0.0f32; n * d_e];
        self.evo_head.forward(&out_hn, n, &mut z_raw, threads);
        self.skip_proj.forward(&x_seq, n, &mut z_skip, threads);
        for i in 0..(n * d_e) { z_raw[i] += z_skip[i]; }
        let mut z = vec![0.0f32; n * d_e];
        let mut z_inv_norm = vec![0.0f32; n];
        for i in 0..n {
            let r = &z_raw[i * d_e..(i + 1) * d_e];
            let mut s = 0.0f32;
            for &v in r { s += v * v; }
            let inv = 1.0 / s.sqrt().max(1e-8);
            z_inv_norm[i] = inv;
            let dst = &mut z[i * d_e..(i + 1) * d_e];
            for j in 0..d_e { dst[j] = r[j] * inv; }
        }

        let n_unc = lengths_unc.len();
        let mut unc_pre1 = vec![0.0f32; n_unc * 48];
        let mut unc_act1 = vec![0.0f32; n_unc * 48];
        let mut unc_raw = vec![0.0f32; n_unc];
        let mut inv_len_factor = vec![0.0f32; n_unc];
        let mut log_var = vec![0.0f32; n_unc];
        if n_unc > 0 {
            self.unc_fc1.forward(&out_hn[..n_unc * d_h], n_unc, &mut unc_pre1, threads);
            for i in 0..(n_unc * 48) {
                let v = unc_pre1[i];
                unc_act1[i] = v / (1.0 + fast_exp(-v));
            }
            self.unc_fc2.forward(&unc_act1, n_unc, &mut unc_raw, threads);
            let c_len = softplus(self.log_len_scale.w[0]) * 0.10 + 0.005;
            let var_floor = softplus(self.log_floor.w[0]) * 0.04 + 1e-3;
            for i in 0..n_unc {
                let ilf = 1000.0 / (lengths_unc[i] + 200.0).max(250.0);
                inv_len_factor[i] = ilf;
                let sm = (0.35 * unc_raw[i].tanh()).exp();
                let var_u = (var_floor + ilf * c_len * sm).clamp(1e-4, 2.0);
                log_var[i] = var_u.ln();
            }
        }

        FwdCache {
            n, x_seq, h0, b1, h1, b2, h2, out_hn, out_xhat, out_istd,
            z_raw, z_inv_norm, z, n_unc, unc_pre1, unc_act1, unc_raw, inv_len_factor, log_var,
        }
    }

    pub fn backward(&mut self, cache: &FwdCache, dz: &[f32], d_log_var: &[f32], threads: usize) {
        let n = cache.n;
        let d_h = self.hidden_dim;
        let d_e = self.evo_dim;

        let mut dz_raw = vec![0.0f32; n * d_e];
        for i in 0..n {
            let inv = cache.z_inv_norm[i];
            let zr = &cache.z[i * d_e..(i + 1) * d_e];
            let dzr = &dz[i * d_e..(i + 1) * d_e];
            let mut dot = 0.0f32;
            for j in 0..d_e { dot += dzr[j] * zr[j]; }
            let out = &mut dz_raw[i * d_e..(i + 1) * d_e];
            for j in 0..d_e { out[j] = (dzr[j] - dot * zr[j]) * inv; }
        }

        sgemm(true, false, d_e, self.in_dim, n, 1.0, &dz_raw, &cache.x_seq, 1.0, &mut self.skip_proj.w.g, threads);

        let mut d_hn = vec![0.0f32; n * d_h];
        self.evo_head.backward(&cache.out_hn, &dz_raw, n, &mut d_hn, false, threads);
        let mut d_h2 = vec![0.0f32; n * d_h];
        self.out_ln.backward_par(&d_hn, &cache.out_xhat, &cache.out_istd, n, &mut d_h2, threads);
        let mut d_h1 = vec![0.0f32; n * d_h];
        self.block2.backward(&d_h2, &cache.b2, n, &mut d_h1, threads);
        let mut d_h0 = vec![0.0f32; n * d_h];
        self.block1.backward(&d_h1, &cache.b1, n, &mut d_h0, threads);
        sgemm(true, false, d_h, self.in_dim, n, 1.0, &d_h0, &cache.x_seq, 1.0, &mut self.in_proj.w.g, threads);
        if let Some(ref mut b) = self.in_proj.b {
            for row in d_h0.chunks_exact(d_h) {
                for j in 0..d_h { b.g[j] += row[j]; }
            }
        }

        if cache.n_unc > 0 && !d_log_var.is_empty() {
            let nu = cache.n_unc;
            let sp_ls = softplus(self.log_len_scale.w[0]);
            let sig_ls = sigmoid(self.log_len_scale.w[0]);
            let sp_fl = softplus(self.log_floor.w[0]);
            let sig_fl = sigmoid(self.log_floor.w[0]);
            let c_len = sp_ls * 0.10 + 0.005;
            let var_floor = sp_fl * 0.04 + 1e-3;
            let mut d_unc_raw = vec![0.0f32; nu];
            let mut g_ls = 0.0f32;
            let mut g_fl = 0.0f32;
            for i in 0..nu {
                let dlv = d_log_var[i];
                if dlv == 0.0 { continue; }
                let th = cache.unc_raw[i].tanh();
                let sm = (0.35 * th).exp();
                let raw_v = var_floor + cache.inv_len_factor[i] * c_len * sm;
                if raw_v <= 1e-4 || raw_v >= 2.0 { continue; }
                let d_var = dlv / raw_v;
                g_fl += d_var * 0.04 * sig_fl;
                g_ls += d_var * cache.inv_len_factor[i] * sm * 0.10 * sig_ls;
                d_unc_raw[i] = d_var * cache.inv_len_factor[i] * c_len * sm * 0.35 * (1.0 - th * th);
            }
            self.log_len_scale.g[0] += g_ls;
            self.log_floor.g[0] += g_fl;

            let mut d_act1 = vec![0.0f32; nu * 48];
            self.unc_fc2.backward(&cache.unc_act1, &d_unc_raw, nu, &mut d_act1, false, threads);
            for i in 0..(nu * 48) {
                let v = cache.unc_pre1[i];
                let sig = 1.0 / (1.0 + fast_exp(-v));
                d_act1[i] *= sig * (1.0 + v * (1.0 - sig));
            }
            sgemm(true, false, 48, d_h, nu, 1.0, &d_act1, &cache.out_hn[..nu * d_h], 1.0, &mut self.unc_fc1.w.g, threads);
            if let Some(ref mut b) = self.unc_fc1.b {
                for row in d_act1.chunks_exact(48) {
                    for j in 0..48 { b.g[j] += row[j]; }
                }
            }
        }
    }

    /// Fast parallel inference (modifies last 3 cols of `x_in` in-place to 0 to avoid extra copy!).
    pub fn forward_eval(
        &self,
        x_in: &mut [f32],
        lengths: &[f32],
        z_out: &mut [f32],
        sigma_out: &mut [f32],
        threads: usize,
    ) {
        let n = lengths.len();
        if n == 0 { return; }
        let d_in = self.in_dim;
        let d_h = self.hidden_dim;
        let d_e = self.evo_dim;
        for i in 0..n {
            x_in[i * d_in + d_in - 3] = 0.0;
            x_in[i * d_in + d_in - 2] = 0.0;
            x_in[i * d_in + d_in - 1] = 0.0;
        }
        let mut h0 = vec![0.0f32; n * d_h];
        let mut h1 = vec![0.0f32; n * d_h];
        let mut ln_buf = vec![0.0f32; n * d_h];
        let mut tmp = vec![0.0f32; n * d_h];
        self.in_proj.forward(x_in, n, &mut h0, threads);
        self.block1.forward_eval(&h0, n, &mut h1, &mut ln_buf, &mut tmp, threads);
        self.block2.forward_eval(&h1, n, &mut h0, &mut ln_buf, &mut tmp, threads);
        self.out_ln.forward_eval_into(&h0, n, &mut ln_buf, threads);

        let mut z_skip = vec![0.0f32; n * d_e];
        self.evo_head.forward(&ln_buf, n, z_out, threads);
        self.skip_proj.forward(x_in, n, &mut z_skip, threads);
        let nt = if n >= 512 { threads.min(n / 128).max(1) } else { 1 };
        let rpt = (n + nt - 1) / nt;
        thread::scope(|s| {
            let mut z_rem = z_out;
            for ti in 0..nt {
                let r0 = ti * rpt;
                if r0 >= n { break; }
                let r1 = (r0 + rpt).min(n);
                let cnt = r1 - r0;
                let (zc, zr) = z_rem.split_at_mut(cnt * d_e); z_rem = zr;
                let sc = &z_skip[r0 * d_e..r1 * d_e];
                s.spawn(move || {
                    for i in 0..cnt {
                        let row = &mut zc[i * d_e..(i + 1) * d_e];
                        let srow = &sc[i * d_e..(i + 1) * d_e];
                        let mut ss = 0.0f32;
                        for j in 0..d_e {
                            row[j] += srow[j];
                            ss += row[j] * row[j];
                        }
                        let inv = 1.0 / ss.sqrt().max(1e-8);
                        for j in 0..d_e { row[j] *= inv; }
                    }
                });
            }
        });

        let mut u1 = vec![0.0f32; n * 48];
        let mut u2 = vec![0.0f32; n];
        self.unc_fc1.forward(&ln_buf, n, &mut u1, threads);
        for v in &mut u1 { *v /= 1.0 + fast_exp(-*v); }
        self.unc_fc2.forward(&u1, n, &mut u2, threads);
        let c_len = softplus(self.log_len_scale.w[0]) * 0.10 + 0.005;
        let var_floor = softplus(self.log_floor.w[0]) * 0.04 + 1e-3;
        for i in 0..n {
            let ilf = 1000.0 / (lengths[i] + 200.0).max(250.0);
            let sm = (0.35 * u2[i].tanh()).exp();
            let var_u = (var_floor + ilf * c_len * sm).clamp(1e-4, 2.0);
            sigma_out[i] = var_u.sqrt();
        }
    }
}


#[inline(always)]
fn fast_exp(x: f32) -> f32 {
    // Minimax degree-4 polynomial for 2^f on [-0.5, 0.5], max rel err < 5e-6, fully branchless & auto-vectorizable!
    let xc = x.clamp(-87.0, 88.0);
    let z = xc * 1.4426950408889634_f32;
    let zi = z.round();
    let f = z - zi;
    let p = 1.0_f32 + f * (0.69314718_f32 + f * (0.24022651_f32 + f * (0.05550411_f32 + f * 0.00961813_f32)));
    let bits = ((zi as i32 + 127) as u32) << 23;
    p * f32::from_bits(bits)
}

#[inline]
fn sigmoid(x: f32) -> f32 { 1.0 / (1.0 + (-x).exp()) }

#[inline]
fn softplus(x: f32) -> f32 { if x > 20.0 { x } else { (1.0 + x.exp()).ln() } }

#[inline]
fn huber_val_and_grad(pred: f32, target: f32, delta: f32) -> (f32, f32) {
    let diff = pred - target;
    let ad = diff.abs();
    if ad <= delta { (0.5 * diff * diff, diff) } else { (delta * (ad - 0.5 * delta), delta * diff.signum()) }
}

fn graded_reg_loss_and_grad(
    z1: &[f32], z2: &[f32], tgt: &[f32], w: &[f32],
    b: usize, d: usize, delta: f32, chordal_w: f32,
    loss_weight: f32, extra_d_mean_cos: f32,
    dz1: &mut [f32], dz2: &mut [f32],
) -> (f32, f32) {
    if b == 0 { return (0.0, 0.0); }
    let inv_b = 1.0 / (b as f32);
    let mut loss_sum = 0.0f32;
    let mut cos_sum = 0.0f32;
    for i in 0..b {
        let a = &z1[i * d..(i + 1) * d];
        let bv = &z2[i * d..(i + 1) * d];
        let mut dot = 0.0f32;
        for j in 0..d { dot += a[j] * bv[j]; }
        let clamped = dot.clamp(-0.9999, 0.9999);
        cos_sum += clamped;
        let t = tgt[i];
        let wi = w[i];
        let (hv, dh) = huber_val_and_grad(clamped, t, delta);
        let d_pred = (2.0 * (1.0 - clamped)).max(1e-6).sqrt();
        let d_tgt = (2.0 * (1.0 - t)).max(1e-6).sqrt();
        let diff_d = d_pred - d_tgt;
        let chord = diff_d * diff_d;
        loss_sum += wi * (hv + chordal_w * chord);
        let d_chord = if 2.0 * (1.0 - clamped) > 1e-6 { 2.0 * diff_d * (-1.0 / d_pred) } else { 0.0 };
        let d_clamped = if dot > -0.9999 && dot < 0.9999 {
            loss_weight * inv_b * wi * (dh + chordal_w * d_chord) + extra_d_mean_cos * inv_b
        } else {
            0.0
        };
        let da = &mut dz1[i * d..(i + 1) * d];
        let db = &mut dz2[i * d..(i + 1) * d];
        for j in 0..d {
            da[j] += d_clamped * bv[j];
            db[j] += d_clamped * a[j];
        }
    }
    (loss_sum * inv_b, cos_sum * inv_b)
}

pub struct TrainSupervision<'a> {
    pub x_pool: &'a [f32],
    pub lengths_pool: &'a [i32],
    pub n_pool: usize,
    pub crop_x1: &'a [f32],
    pub crop_x2: &'a [f32],
    pub crop_parent: &'a [i32],
    pub crop_l1: &'a [f32],
    pub crop_l2: &'a [f32],
    pub pos_u: &'a [i32],
    pub pos_v: &'a [i32],
    pub k21_u: &'a [i32],
    pub k21_v: &'a [i32],
    pub k21_tgt: &'a [f32],
    pub k21_w: &'a [f32],
    pub aa6_u: &'a [i32],
    pub aa6_v: &'a [i32],
    pub aa6_tgt: &'a [f32],
    pub aa6_w: &'a [f32],
    pub str_u: &'a [i32],
    pub str_v: &'a [i32],
    pub str_w: &'a [f32],
    pub svd_basis: &'a [f32],
}

pub fn train_graded_metric(
    model: &mut GradedMetricNet,
    sup: &TrainSupervision,
    cfg: &ModelConfig,
    threads: usize,
) -> f32 {
    let d_in = FEAT_DIM;
    let d_e = cfg.evo_dim;
    let n_pool = sup.n_pool;
    let n_crop = sup.crop_parent.len();
    let n_pos = sup.pos_u.len();
    let n_k21 = sup.k21_u.len();
    let n_aa6 = sup.aa6_u.len();
    let n_str = sup.str_u.len();

    let sh_pool: Vec<usize> = (0..n_pool).filter(|&i| sup.lengths_pool[i] < 500).collect();
    let lg_pool: Vec<usize> = (0..n_pool).filter(|&i| sup.lengths_pool[i] >= 1000).collect();
    let has_sl = sh_pool.len() >= 64 && lg_pool.len() >= 64;

    let proj_norm = |x: &[f32], m: usize| -> Vec<f32> {
        if m == 0 { return Vec::new(); }
        let mut out = vec![0.0f32; m * d_e];
        sgemm(false, true, m, d_e, d_in, 1.0, x, sup.svd_basis, 0.0, &mut out, threads);
        for i in 0..m {
            let row = &mut out[i * d_e..(i + 1) * d_e];
            let mut s = 0.0f32;
            for &v in row.iter() { s += v * v; }
            let inv = 1.0 / s.sqrt().max(1e-8);
            for v in row.iter_mut() { *v *= inv; }
        }
        out
    };
    let x_svd_all = proj_norm(sup.x_pool, n_pool);
    let cx1_svd = proj_norm(sup.crop_x1, n_crop);
    let cx2_svd = proj_norm(sup.crop_x2, n_crop);

    let mut b_c = if n_crop > 0 { ((cfg.batch_size as f32 * 0.75) as usize).min(n_crop) } else { 0 };
    let b_p = if n_pos > 0 { (cfg.batch_size - b_c).min(n_pos) } else { 0 };
    if b_p == 0 && n_crop > 0 { b_c = cfg.batch_size.min(n_crop); }
    let b_tot = b_c + b_p;
    let b_sl = if has_sl { 128usize } else { 0 };
    let b_k21 = (cfg.grad_pair_batch / 2).min(n_k21);
    let b_aa6 = (cfg.grad_pair_batch / 2).min(n_aa6);
    let b_str = (cfg.grad_pair_batch / 4).min(n_str);

    let off_sl = 2 * b_tot;
    let off_k21 = off_sl + 2 * b_sl;
    let off_aa6 = off_k21 + 2 * b_k21;
    let off_str = off_aa6 + 2 * b_aa6;
    let m_fused = off_str + 2 * b_str;
    if m_fused == 0 { return 0.0; }

    let mut rng = Rng::seed_from_u64(cfg.seed.wrapping_add(1337));
    let mut x_batch = vec![0.0f32; m_fused * d_in];
    let mut len_unc = vec![0.0f32; 2 * b_tot];
    let mut par1 = vec![0i32; b_tot];
    let mut par2 = vec![0i32; b_tot];
    let mut sv1 = vec![0.0f32; b_tot * d_e];
    let mut sv2 = vec![0.0f32; b_tot * d_e];
    let mut sv_sl = vec![0.0f32; 2 * b_sl * d_e];

    let mut k21_t_b = vec![0.0f32; b_k21];
    let mut k21_w_b = vec![0.0f32; b_k21];
    let mut aa6_t_b = vec![0.0f32; b_aa6];
    let mut aa6_w_b = vec![0.0f32; b_aa6];
    let mut str_w_b = vec![0.0f32; b_str];

    let mut sim = vec![0.0f32; b_tot * b_tot];
    let mut init_sim = vec![0.0f32; b_tot * b_tot];
    let mut dsim = vec![0.0f32; b_tot * b_tot];
    let mut sim_sl = vec![0.0f32; (2 * b_sl) * (2 * b_sl)];
    let mut init_sl = vec![0.0f32; (2 * b_sl) * (2 * b_sl)];
    let mut dsim_sl = vec![0.0f32; (2 * b_sl) * (2 * b_sl)];
    let mut dz = vec![0.0f32; m_fused * d_e];
    let mut d_lv = vec![0.0f32; 2 * b_tot];

    let mut last_loss = 0.0f32;
    let eta_min = cfg.lr * 0.05;

    for step in 0..cfg.steps {
        model.zero_grad();
        dz.fill(0.0);
        d_lv.fill(0.0);

        for i in 0..b_c {
            let ic = rng.range_usize(n_crop);
            x_batch[i * d_in..(i + 1) * d_in].copy_from_slice(&sup.crop_x1[ic * d_in..(ic + 1) * d_in]);
            x_batch[(b_tot + i) * d_in..(b_tot + i + 1) * d_in].copy_from_slice(&sup.crop_x2[ic * d_in..(ic + 1) * d_in]);
            len_unc[i] = sup.crop_l1[ic];
            len_unc[b_tot + i] = sup.crop_l2[ic];
            par1[i] = sup.crop_parent[ic];
            par2[i] = sup.crop_parent[ic];
            sv1[i * d_e..(i + 1) * d_e].copy_from_slice(&cx1_svd[ic * d_e..(ic + 1) * d_e]);
            sv2[i * d_e..(i + 1) * d_e].copy_from_slice(&cx2_svd[ic * d_e..(ic + 1) * d_e]);
        }
        for i in 0..b_p {
            let ip = rng.range_usize(n_pos);
            let pu = sup.pos_u[ip] as usize;
            let pv = sup.pos_v[ip] as usize;
            let row = b_c + i;
            x_batch[row * d_in..(row + 1) * d_in].copy_from_slice(&sup.x_pool[pu * d_in..(pu + 1) * d_in]);
            x_batch[(b_tot + row) * d_in..(b_tot + row + 1) * d_in].copy_from_slice(&sup.x_pool[pv * d_in..(pv + 1) * d_in]);
            len_unc[row] = sup.lengths_pool[pu] as f32;
            len_unc[b_tot + row] = sup.lengths_pool[pv] as f32;
            par1[row] = pu as i32;
            par2[row] = pv as i32;
            sv1[row * d_e..(row + 1) * d_e].copy_from_slice(&x_svd_all[pu * d_e..(pu + 1) * d_e]);
            sv2[row * d_e..(row + 1) * d_e].copy_from_slice(&x_svd_all[pv * d_e..(pv + 1) * d_e]);
        }
        for i in 0..b_sl {
            let ish = sh_pool[rng.range_usize(sh_pool.len())];
            let ilg = lg_pool[rng.range_usize(lg_pool.len())];
            x_batch[(off_sl + i) * d_in..(off_sl + i + 1) * d_in].copy_from_slice(&sup.x_pool[ish * d_in..(ish + 1) * d_in]);
            x_batch[(off_sl + b_sl + i) * d_in..(off_sl + b_sl + i + 1) * d_in].copy_from_slice(&sup.x_pool[ilg * d_in..(ilg + 1) * d_in]);
            sv_sl[i * d_e..(i + 1) * d_e].copy_from_slice(&x_svd_all[ish * d_e..(ish + 1) * d_e]);
            sv_sl[(b_sl + i) * d_e..(b_sl + i + 1) * d_e].copy_from_slice(&x_svd_all[ilg * d_e..(ilg + 1) * d_e]);
        }
        for i in 0..b_k21 {
            let ik = rng.range_usize(n_k21);
            let ku = sup.k21_u[ik] as usize;
            let kv = sup.k21_v[ik] as usize;
            x_batch[(off_k21 + i) * d_in..(off_k21 + i + 1) * d_in].copy_from_slice(&sup.x_pool[ku * d_in..(ku + 1) * d_in]);
            x_batch[(off_k21 + b_k21 + i) * d_in..(off_k21 + b_k21 + i + 1) * d_in].copy_from_slice(&sup.x_pool[kv * d_in..(kv + 1) * d_in]);
            k21_t_b[i] = sup.k21_tgt[ik];
            k21_w_b[i] = sup.k21_w[ik];
        }
        for i in 0..b_aa6 {
            let ia = rng.range_usize(n_aa6);
            let au = sup.aa6_u[ia] as usize;
            let av = sup.aa6_v[ia] as usize;
            x_batch[(off_aa6 + i) * d_in..(off_aa6 + i + 1) * d_in].copy_from_slice(&sup.x_pool[au * d_in..(au + 1) * d_in]);
            x_batch[(off_aa6 + b_aa6 + i) * d_in..(off_aa6 + b_aa6 + i + 1) * d_in].copy_from_slice(&sup.x_pool[av * d_in..(av + 1) * d_in]);
            aa6_t_b[i] = sup.aa6_tgt[ia];
            aa6_w_b[i] = sup.aa6_w[ia];
        }
        for i in 0..b_str {
            let is_ = rng.range_usize(n_str);
            let su = sup.str_u[is_] as usize;
            let sv = sup.str_v[is_] as usize;
            x_batch[(off_str + i) * d_in..(off_str + i + 1) * d_in].copy_from_slice(&sup.x_pool[su * d_in..(su + 1) * d_in]);
            x_batch[(off_str + b_str + i) * d_in..(off_str + b_str + i + 1) * d_in].copy_from_slice(&sup.x_pool[sv * d_in..(sv + 1) * d_in]);
            str_w_b[i] = sup.str_w[is_];
        }

        let cache = model.forward_train(&x_batch, m_fused, &len_unc, &mut rng, threads);
        let mut total_loss = 0.0f32;

        let mut mean_pos: Option<f32> = None;
        let mut mean_neg: Option<f32> = None;
        let mut mean_k21: Option<f32> = None;
        let mut mean_aa6: Option<f32> = None;
        let mut n_far_f = 1.0f32;

        if b_tot > 0 {
            let z1 = &cache.z[0..b_tot * d_e];
            let z2 = &cache.z[b_tot * d_e..2 * b_tot * d_e];
            sgemm(false, true, b_tot, b_tot, d_e, 1.0, z1, z2, 0.0, &mut sim, threads);
            sgemm(false, true, b_tot, b_tot, d_e, 1.0, &sv1, &sv2, 0.0, &mut init_sim, threads);
            let mut ps = 0.0f32;
            let mut fs = 0.0f32;
            let mut nf = 0u32;
            for i in 0..b_tot {
                ps += sim[i * b_tot + i];
                let pi = par1[i];
                let srow = &sim[i * b_tot..(i + 1) * b_tot];
                let irow = &init_sim[i * b_tot..(i + 1) * b_tot];
                for j in 0..b_tot {
                    if i != j && pi != par2[j] && irow[j] < 0.35 {
                        fs += srow[j];
                        nf += 1;
                    }
                }
            }
            n_far_f = (nf as f32).max(1.0);
            mean_pos = Some(ps / (b_tot as f32));
            mean_neg = Some(fs / n_far_f);
        }
        if b_k21 > 0 {
            let mut cs = 0.0f32;
            for i in 0..b_k21 {
                let a = &cache.z[(off_k21 + i) * d_e..(off_k21 + i + 1) * d_e];
                let bv = &cache.z[(off_k21 + b_k21 + i) * d_e..(off_k21 + b_k21 + i + 1) * d_e];
                let mut dot = 0.0f32;
                for j in 0..d_e { dot += a[j] * bv[j]; }
                cs += dot.clamp(-0.9999, 0.9999);
            }
            mean_k21 = Some(cs / (b_k21 as f32));
        }
        if b_aa6 > 0 {
            let mut cs = 0.0f32;
            for i in 0..b_aa6 {
                let a = &cache.z[(off_aa6 + i) * d_e..(off_aa6 + i + 1) * d_e];
                let bv = &cache.z[(off_aa6 + b_aa6 + i) * d_e..(off_aa6 + b_aa6 + i + 1) * d_e];
                let mut dot = 0.0f32;
                for j in 0..d_e { dot += a[j] * bv[j]; }
                cs += dot.clamp(-0.9999, 0.9999);
            }
            mean_aa6 = Some(cs / (b_aa6 as f32));
        }

        let mut dr_pos = 0.0f32;
        let mut dr_k21 = 0.0f32;
        let mut dr_aa6 = 0.0f32;
        let mut dr_neg = 0.0f32;
        if cfg.rank_weight > 0.0 {
            if let (Some(mp), Some(mk)) = (mean_pos, mean_k21) {
                let gap = 0.18 - (mp - mk);
                if gap > 0.0 { total_loss += cfg.rank_weight * gap; dr_pos -= cfg.rank_weight; dr_k21 += cfg.rank_weight; }
            }
            if let (Some(mk), Some(ma)) = (mean_k21, mean_aa6) {
                let gap = 0.16 - (mk - ma);
                if gap > 0.0 { total_loss += cfg.rank_weight * gap; dr_k21 -= cfg.rank_weight; dr_aa6 += cfg.rank_weight; }
            }
            if let (Some(ma), Some(mn)) = (mean_aa6, mean_neg) {
                let gap = 0.32 - (ma - mn);
                if gap > 0.0 { total_loss += cfg.rank_weight * gap; dr_aa6 -= cfg.rank_weight; dr_neg += cfg.rank_weight; }
            }
        }

        // Loss 1: Parallel B x B InfoNCE (row + col) + far-bg Huber + pos Huber + uncertainty
        if b_tot > 0 {
            let inv_t = 1.0 / cfg.temperature;
            let inv_b = 1.0 / (b_tot as f32);
            let nce_scale = 0.45 * 0.5 * inv_b * inv_t;
            let inv_far = 1.0 / n_far_f;
            let iso_w = cfg.isotropy_weight;

            // Compute col-wise maxes & col-wise denominators in parallel by column chunks!
            let mut col_max = vec![0.0f32; b_tot];
            let mut col_inv_den = vec![0.0f32; b_tot];
            let nt = threads.min(b_tot / 32).max(1);
            let cpt = (b_tot + nt - 1) / nt;
            let nce_col_sum: f32 = thread::scope(|s| {
                let mut cm_rem = col_max.as_mut_slice();
                let mut cd_rem = col_inv_den.as_mut_slice();
                let sim_r = sim.as_slice();
                let is_r = init_sim.as_slice();
                let p1_r = par1.as_slice();
                let p2_r = par2.as_slice();
                let mut handles = Vec::with_capacity(nt);
                for ti in 0..nt {
                    let c0 = ti * cpt;
                    if c0 >= b_tot { break; }
                    let c1 = (c0 + cpt).min(b_tot);
                    let cnt = c1 - c0;
                    let (cmc, cmr) = cm_rem.split_at_mut(cnt); cm_rem = cmr;
                    let (cdc, cdr) = cd_rem.split_at_mut(cnt); cd_rem = cdr;
                    handles.push(s.spawn(move || {
                        let mut csum = 0.0f32;
                        for (loc, j) in (c0..c1).enumerate() {
                            let pj = p2_r[j];
                            let pos_l = sim_r[j * b_tot + j] * inv_t;
                            let mut mx = pos_l;
                            for i in 0..b_tot {
                                if i != j && p1_r[i] != pj && is_r[i * b_tot + j] < 0.58 {
                                    let li = sim_r[i * b_tot + j] * inv_t;
                                    if li > mx { mx = li; }
                                }
                            }
                            let mut den = fast_exp(pos_l - mx);
                            for i in 0..b_tot {
                                if i != j && p1_r[i] != pj && is_r[i * b_tot + j] < 0.58 {
                                    den += fast_exp(sim_r[i * b_tot + j] * inv_t - mx);
                                }
                            }
                            cmc[loc] = mx;
                            cdc[loc] = 1.0 / den;
                            csum += mx + den.ln() - pos_l;
                        }
                        csum
                    }));
                }
                handles.into_iter().map(|h| h.join().unwrap()).sum()
            });

            // Now parallel row-wise InfoNCE + col-wise grad scatter (purely row-local!) + far-bg Huber + pos + unc!
            let rpt = (b_tot + nt - 1) / nt;
            let (nce_row_sum, bg_sum, pos_sum, unc_sum) = thread::scope(|s| {
                let mut dsim_rem = dsim.as_mut_slice();
                let sim_r = sim.as_slice();
                let is_r = init_sim.as_slice();
                let p1_r = par1.as_slice();
                let p2_r = par2.as_slice();
                let cm_r = col_max.as_slice();
                let cd_r = col_inv_den.as_slice();
                let lv_r = cache.log_var.as_slice();
                let (mut dlv1_rem, mut dlv2_rem) = d_lv.split_at_mut(b_tot);
                let mut handles = Vec::with_capacity(nt);
                for ti in 0..nt {
                    let r0 = ti * rpt;
                    if r0 >= b_tot { break; }
                    let r1 = (r0 + rpt).min(b_tot);
                    let cnt = r1 - r0;
                    let (dsc, dsr) = dsim_rem.split_at_mut(cnt * b_tot); dsim_rem = dsr;
                    let (lv1c, lv1r) = dlv1_rem.split_at_mut(cnt); dlv1_rem = lv1r;
                    let (lv2c, lv2r) = dlv2_rem.split_at_mut(cnt); dlv2_rem = lv2r;
                    handles.push(s.spawn(move || {
                        let mut r_nce = 0.0f32;
                        let mut r_bg = 0.0f32;
                        let mut r_pos = 0.0f32;
                        let mut r_unc = 0.0f32;
                        let mut exps = vec![0.0f32; b_tot];
                        for (loc, i) in (r0..r1).enumerate() {
                            let pi = p1_r[i];
                            let srow = &sim_r[i * b_tot..(i + 1) * b_tot];
                            let irow = &is_r[i * b_tot..(i + 1) * b_tot];
                            let drow = &mut dsc[loc * b_tot..(loc + 1) * b_tot];
                            let pcos = srow[i];
                            let pos_l = pcos * inv_t;

                            // Row max & exp
                            let mut mx = pos_l;
                            for j in 0..b_tot {
                                if i != j && pi != p2_r[j] && irow[j] < 0.58 {
                                    let lj = srow[j] * inv_t;
                                    if lj > mx { mx = lj; }
                                }
                            }
                            let e_pos = fast_exp(pos_l - mx);
                            let mut den = e_pos;
                            for j in 0..b_tot {
                                if i != j && pi != p2_r[j] && irow[j] < 0.58 {
                                    let e = fast_exp(srow[j] * inv_t - mx);
                                    exps[j] = e;
                                    den += e;
                                } else {
                                    exps[j] = 0.0;
                                }
                            }
                            r_nce += mx + den.ln() - pos_l;
                            let inv_den = 1.0 / den;

                            // Off-diagonal + diagonal gradients (row-NCE + col-NCE + far-bg Huber)
                            for j in 0..b_tot {
                                if i == j {
                                    let p_row = e_pos * inv_den;
                                    let p_col = fast_exp(pos_l - cm_r[i]) * cd_r[i];
                                    let (hp, dhp) = huber_val_and_grad(pcos, 0.94, 0.12);
                                    r_pos += hp;
                                    drow[i] = nce_scale * ((p_row - 1.0) + (p_col - 1.0)) + (0.80 * dhp + dr_pos) * inv_b;
                                } else if pi != p2_r[j] && irow[j] < 0.58 {
                                    let lj = srow[j] * inv_t;
                                    let mut g = nce_scale * (exps[j] * inv_den + fast_exp(lj - cm_r[j]) * cd_r[j]);
                                    if irow[j] < 0.35 {
                                        let (hb, dhb) = huber_val_and_grad(srow[j], 0.0, 0.15);
                                        r_bg += hb;
                                        g += (iso_w * dhb + dr_neg) * inv_far;
                                    }
                                    drow[j] = g;
                                } else {
                                    drow[j] = 0.0;
                                }
                            }

                            // Uncertainty loss
                            let v1 = lv_r[i].exp();
                            let v2 = lv_r[b_tot + i].exp();
                            let vp = v1 + v2 + 1e-4;
                            let res2 = (1.0 - pcos) * (1.0 - pcos);
                            r_unc += 0.5 * res2 / vp + 0.5 * vp.ln();
                            let d_vp = 0.15 * inv_b * (-0.5 * res2 / (vp * vp) + 0.5 / vp);
                            lv1c[loc] = d_vp * v1;
                            lv2c[loc] = d_vp * v2;
                        }
                        (r_nce, r_bg, r_pos, r_unc)
                    }));
                }
                let mut a = 0.0f32; let mut b = 0.0f32; let mut c = 0.0f32; let mut d = 0.0f32;
                for h in handles {
                    let (x, y, z, w) = h.join().unwrap();
                    a += x; b += y; c += z; d += w;
                }
                (a, b, c, d)
            });

            let loss_nce = 0.5 * (nce_row_sum + nce_col_sum) * inv_b;
            let loss_bg = bg_sum * inv_far;
            let loss_pos = pos_sum * inv_b;
            let loss_unc = 0.15 * unc_sum * inv_b;
            total_loss += 0.45 * loss_nce + iso_w * loss_bg + 0.80 * loss_pos + loss_unc;

            let z1 = &cache.z[0..b_tot * d_e];
            let z2 = &cache.z[b_tot * d_e..2 * b_tot * d_e];
            let (dz1, dz2_rest) = dz.split_at_mut(b_tot * d_e);
            let dz2 = &mut dz2_rest[0..b_tot * d_e];
            sgemm(false, false, b_tot, d_e, b_tot, 1.0, &dsim, z2, 1.0, dz1, threads);
            sgemm(true, false, b_tot, d_e, b_tot, 1.0, &dsim, z1, 1.0, dz2, threads);
        }

        // Loss 2: Short/long length-invariant zero-mean + hypersphere isotropy
        if b_sl > 0 {
            let m_sl = 2 * b_sl;
            let z_sl = &cache.z[off_sl * d_e..(off_sl + m_sl) * d_e];
            let mut mu_sh = vec![0.0f32; d_e];
            let mut mu_lg = vec![0.0f32; d_e];
            let inv_sl = 1.0 / (b_sl as f32);
            for i in 0..b_sl {
                for j in 0..d_e {
                    mu_sh[j] += z_sl[i * d_e + j];
                    mu_lg[j] += z_sl[(b_sl + i) * d_e + j];
                }
            }
            for j in 0..d_e { mu_sh[j] *= inv_sl; mu_lg[j] *= inv_sl; }
            let mut loss_li = 0.0f32;
            let mut d_mu_sh = vec![0.0f32; d_e];
            let mut d_mu_lg = vec![0.0f32; d_e];
            for j in 0..d_e {
                let s = mu_sh[j]; let l = mu_lg[j]; let diff = s - l;
                loss_li += s * s + l * l + diff * diff;
                d_mu_sh[j] = 1.20 * (2.0 * s + 2.0 * diff) * inv_sl;
                d_mu_lg[j] = 1.20 * (2.0 * l - 2.0 * diff) * inv_sl;
            }
            total_loss += 1.20 * loss_li;
            let dz_sl = &mut dz[off_sl * d_e..(off_sl + m_sl) * d_e];
            for i in 0..b_sl {
                for j in 0..d_e {
                    dz_sl[i * d_e + j] += d_mu_sh[j];
                    dz_sl[(b_sl + i) * d_e + j] += d_mu_lg[j];
                }
            }
            sgemm(false, true, m_sl, m_sl, d_e, 1.0, z_sl, z_sl, 0.0, &mut sim_sl, threads);
            sgemm(false, true, m_sl, m_sl, d_e, 1.0, &sv_sl, &sv_sl, 0.0, &mut init_sl, threads);
            dsim_sl.fill(0.0);
            let mut nf_sl = 0u32;
            let mut bg_sl = 0.0f32;
            for i in 0..m_sl {
                for j in 0..m_sl {
                    if i != j && init_sl[i * m_sl + j] < 0.35 { nf_sl += 1; }
                }
            }
            let inv_nf_sl = 1.0 / (nf_sl as f32).max(1.0);
            for i in 0..m_sl {
                for j in 0..m_sl {
                    if i != j && init_sl[i * m_sl + j] < 0.35 {
                        let (hb, dhb) = huber_val_and_grad(sim_sl[i * m_sl + j], 0.0, 0.15);
                        bg_sl += hb;
                        dsim_sl[i * m_sl + j] = 2.0 * 0.60 * inv_nf_sl * dhb;
                    }
                }
            }
            total_loss += 0.60 * bg_sl * inv_nf_sl;
            sgemm(false, false, m_sl, d_e, m_sl, 1.0, &dsim_sl, z_sl, 1.0, dz_sl, threads);
        }

        // Loss 3: k21 graded regression
        if b_k21 > 0 {
            let z1 = &cache.z[off_k21 * d_e..(off_k21 + b_k21) * d_e];
            let z2 = &cache.z[(off_k21 + b_k21) * d_e..(off_k21 + 2 * b_k21) * d_e];
            let (dz1, dz2) = dz[off_k21 * d_e..(off_k21 + 2 * b_k21) * d_e].split_at_mut(b_k21 * d_e);
            let (lk, _) = graded_reg_loss_and_grad(
                z1, z2, &k21_t_b, &k21_w_b, b_k21, d_e,
                cfg.huber_delta, cfg.chordal_weight, 0.65, dr_k21, dz1, dz2,
            );
            total_loss += 0.65 * lk;
        }

        // Loss 4: aa6 graded regression
        if b_aa6 > 0 {
            let z1 = &cache.z[off_aa6 * d_e..(off_aa6 + b_aa6) * d_e];
            let z2 = &cache.z[(off_aa6 + b_aa6) * d_e..(off_aa6 + 2 * b_aa6) * d_e];
            let (dz1, dz2) = dz[off_aa6 * d_e..(off_aa6 + 2 * b_aa6) * d_e].split_at_mut(b_aa6 * d_e);
            let (la, _) = graded_reg_loss_and_grad(
                z1, z2, &aa6_t_b, &aa6_w_b, b_aa6, d_e,
                cfg.huber_delta, cfg.chordal_weight, 0.85, dr_aa6, dz1, dz2,
            );
            total_loss += 0.85 * la;
        }

        // Loss 5: strain_diff cap
        if b_str > 0 {
            let z1 = &cache.z[off_str * d_e..(off_str + b_str) * d_e];
            let z2 = &cache.z[(off_str + b_str) * d_e..(off_str + 2 * b_str) * d_e];
            let (dz1, dz2) = dz[off_str * d_e..(off_str + 2 * b_str) * d_e].split_at_mut(b_str * d_e);
            let inv_s = 1.0 / (b_str as f32);
            let mut ls = 0.0f32;
            for i in 0..b_str {
                let a = &z1[i * d_e..(i + 1) * d_e];
                let bv = &z2[i * d_e..(i + 1) * d_e];
                let mut cs = 0.0f32;
                for j in 0..d_e { cs += a[j] * bv[j]; }
                let hi = (cs - cfg.strain_cap).max(0.0);
                let lo = (0.45 - cs).max(0.0);
                ls += str_w_b[i] * (hi * hi + 0.25 * lo * lo);
                let dcs = 0.70 * inv_s * str_w_b[i] * (2.0 * hi - 0.5 * lo);
                if dcs != 0.0 {
                    let da = &mut dz1[i * d_e..(i + 1) * d_e];
                    let db = &mut dz2[i * d_e..(i + 1) * d_e];
                    for j in 0..d_e { da[j] += dcs * bv[j]; db[j] += dcs * a[j]; }
                }
            }
            total_loss += 0.70 * ls * inv_s;
        }

        model.backward(&cache, &dz, &d_lv, threads);

        let cos_arg = PI * (step as f32) / (cfg.steps.max(1) as f32);
        let lr = eta_min + 0.5 * (cfg.lr - eta_min) * (1.0 + cos_arg.cos());
        model.step(step, lr, cfg.weight_decay, 2.0);
        last_loss = total_loss;
    }

    last_loss
}

pub fn compute_phase_subspace(
    n_sub: usize,
    cis_u: &[i32], cis_v: &[i32], cis_w: &[f32],
    strain_u: &[i32], strain_v: &[i32], strain_w: &[f32],
    phase_dim: usize, seed: u64, n_iters: usize,
) -> (Vec<f32>, Vec<bool>) {
    if strain_u.is_empty() || phase_dim == 0 {
        return (vec![0.0f32; n_sub * phase_dim], vec![false; n_sub]);
    }
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n_sub];
    for (&a, &b) in cis_u.iter().zip(cis_v.iter()) {
        let (ai, bi) = (a as usize, b as usize);
        if ai < n_sub && bi < n_sub { adj[ai].push(bi); adj[bi].push(ai); }
    }
    let mut active = vec![false; n_sub];
    let mut cur: Vec<usize> = Vec::new();
    for (&a, &b) in strain_u.iter().zip(strain_v.iter()) {
        for x in [a as usize, b as usize] {
            if x < n_sub && !active[x] { active[x] = true; cur.push(x); }
        }
    }
    for _ in 0..4 {
        let mut nxt = Vec::new();
        for &u in &cur {
            for &v in &adj[u] {
                if !active[v] { active[v] = true; nxt.push(v); }
            }
        }
        cur = nxt;
        if cur.is_empty() { break; }
    }
    let mut edges: Vec<(usize, usize, f32)> = Vec::new();
    for i in 0..cis_u.len() {
        let (ai, bi) = (cis_u[i] as usize, cis_v[i] as usize);
        if ai < n_sub && bi < n_sub && active[ai] && active[bi] {
            edges.push((ai, bi, cis_w[i])); edges.push((bi, ai, cis_w[i]));
        }
    }
    for i in 0..strain_u.len() {
        let (ai, bi) = (strain_u[i] as usize, strain_v[i] as usize);
        if ai < n_sub && bi < n_sub {
            let wf = -2.5 * strain_w[i];
            edges.push((ai, bi, wf)); edges.push((bi, ai, wf));
        }
    }
    if edges.is_empty() {
        return (vec![0.0f32; n_sub * phase_dim], vec![false; n_sub]);
    }
    let mut deg_abs = vec![0.0f32; n_sub];
    for &(u, _, w) in &edges { deg_abs[u] += w.abs(); }
    let deg_inv: Vec<f32> = deg_abs.iter().map(|&d| 1.0 / d.max(1.0)).collect();
    let mut rng = Rng::seed_from_u64(seed.wrapping_add(777));
    let act_idx: Vec<usize> = (0..n_sub).filter(|&i| active[i]).collect();
    let mut p = vec![0.0f32; n_sub * phase_dim];
    for &u in &act_idx {
        let row = &mut p[u * phase_dim..(u + 1) * phase_dim];
        let mut s = 0.0f32;
        for d in 0..phase_dim { let v = rng.normal_f32(); row[d] = v; s += v * v; }
        let inv = 1.0 / s.sqrt().max(1e-8);
        for d in 0..phase_dim { row[d] *= inv; }
    }
    let mut msg = vec![0.0f32; n_sub * phase_dim];
    for _ in 0..n_iters {
        for &u in &act_idx { msg[u * phase_dim..(u + 1) * phase_dim].fill(0.0); }
        for &(u, v, w) in &edges {
            let vp = &p[v * phase_dim..(v + 1) * phase_dim];
            let um = &mut msg[u * phase_dim..(u + 1) * phase_dim];
            for d in 0..phase_dim { um[d] += vp[d] * w; }
        }
        for &u in &act_idx {
            let di = deg_inv[u];
            let pr = &mut p[u * phase_dim..(u + 1) * phase_dim];
            let mr = &msg[u * phase_dim..(u + 1) * phase_dim];
            let mut s = 0.0f32;
            for d in 0..phase_dim { let v = 0.35 * pr[d] + 0.65 * mr[d] * di; pr[d] = v; s += v * v; }
            let inv = 1.0 / s.sqrt().max(1e-8);
            for d in 0..phase_dim { pr[d] *= inv; }
        }
    }
    (p, active)
}
