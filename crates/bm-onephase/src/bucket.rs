//! Native 0-ULP Rust Signature Bucket kernels for `opus_onephase.bucket_solver`.
//! Eliminates Python `_bucket_pair_terms` / `_subcore_pair_cost` / `_core_knn_candidates` /
//! `late_high_margin_attach` / `_inbin_linear_atoms` / `BucketStore.sync_singletons` / `recompute_stats`
//! and eliminates all Numba JIT overhead in `backend="rust"`.

use std::collections::HashMap;
use std::thread;

use crate::solver::{
    merge_depth_cost_one, np_arg_introselect_pub, np_dot_f32_rows, scg_pot, sgemm_nt_par,
    smin2_np, vh, Rank1Scratch, SolverCtx,
};
use crate::tnf::resolve_threads;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct BucketParamsC {
    pub bucket_k_max: i32,
    pub bucket_fix_iso_cap: i32,
    pub bucket_var_weight: f64,
    pub bucket_conflict_veto: f64,
    pub bucket_late_attach_margin: f64,
    pub bucket_late_attach_tau: f64,
}

#[derive(Clone)]
pub struct RustBucket {
    pub k: usize,
    pub s_cnt: usize,
    pub m_cnt: usize,
    pub de: usize,
    pub c: Vec<f64>,   // [k * 136]
    pub n: Vec<f64>,   // [k]
    pub sp: Vec<f32>,  // [k * 136]
    pub sz: Vec<f64>,  // [k * de]
    pub sw: Vec<f64>,  // [k]
    pub zh: Vec<f32>,  // [k * de]
    pub sy: Vec<f64>,  // [k * s_cnt]
    pub se: Vec<f64>,  // [k * s_cnt]
    pub ns: Vec<f64>,  // [k]
    pub bp: Vec<f64>,  // [k]
    pub mk: Vec<f64>,  // [k * m_cnt]
    pub xbar: [f32; 136],
    pub v0: f64,
    pub zbar: Vec<f32>, // [de]
    pub ve0: f64,
}

impl RustBucket {
    pub fn recompute_xbar_zbar(&mut self, ctx: &SolverCtx) {
        let k = self.k;
        let a0 = ctx.p.tnf_a0;
        let h_c0 = ctx.p.h_c0;
        let h_c1 = ctx.p.h_c1;
        let h_liso = ctx.p.h_liso;
        let h_floor = ctx.p.h_floor;
        let tot_bp: f64 = self.bp.iter().sum();
        if tot_bp <= 0.0 || k == 1 {
            self.xbar.copy_from_slice(&self.sp[0..136]);
            self.v0 = 0.0;
        } else {
            let tot_n: f64 = self.n.iter().sum();
            let mut xbar_f64 = [0.0f64; 136];
            let mut w_vh_sum = 0.0f64;
            for i in 0..k {
                let wi = self.bp[i] / tot_bp;
                let spi = &self.sp[i * 136..(i + 1) * 136];
                for d in 0..136 {
                    xbar_f64[d] += (spi[d] as f64) * wi;
                }
                w_vh_sum += wi * vh(self.n[i], a0, h_c0, h_c1, h_liso, h_floor);
            }
            for d in 0..136 {
                self.xbar[d] = xbar_f64[d] as f32;
            }
            let vh_tot = vh(tot_n, a0, h_c0, h_c1, h_liso, h_floor);
            self.v0 = (w_vh_sum - vh_tot).max(0.0);
        }

        if ctx.p.emb_active != 0 {
            let de = self.de;
            let ok_idxs: Vec<usize> = (0..k).filter(|&i| self.sw[i] > 0.0).collect();
            if ok_idxs.is_empty() {
                self.zbar = vec![0.0f32; de];
                self.ve0 = 0.0;
            } else if ok_idxs.len() == 1 {
                let idx = ok_idxs[0];
                self.zbar = self.zh[idx * de..(idx + 1) * de].to_vec();
                self.ve0 = 0.0;
            } else {
                let tot_w: f64 = ok_idxs.iter().map(|&i| self.sw[i]).sum();
                let mut zbar_f64 = vec![0.0f64; de];
                let mut w_ve_sum = 0.0f64;
                for &i in &ok_idxs {
                    let swi = self.sw[i];
                    let wi = swi / tot_w;
                    let zhi = &self.zh[i * de..(i + 1) * de];
                    for d in 0..de {
                        zbar_f64[d] += (zhi[d] as f64) * wi;
                    }
                    let ve = (0.5 * ctx.p.emb_c0) / (swi + 500.0)
                        + (0.5 * ctx.p.emb_c1) / (1.0 + swi / h_liso)
                        + 0.5 * ctx.p.emb_floor;
                    w_ve_sum += wi * ve;
                }
                self.zbar = zbar_f64.into_iter().map(|v| v as f32).collect();
                let ve_tot = (0.5 * ctx.p.emb_c0) / (tot_w + 500.0)
                    + (0.5 * ctx.p.emb_c1) / (1.0 + tot_w / h_liso)
                    + 0.5 * ctx.p.emb_floor;
                self.ve0 = (w_ve_sum - ve_tot).max(0.0);
            }
        } else {
            self.zbar = self.zh[0..self.de.max(1)].to_vec();
            self.ve0 = 0.0;
        }
    }

    pub fn from_singleton(ctx: &SolverCtx, g: usize) -> Self {
        let s = ctx.s_cnt;
        let m = ctx.m_cnt;
        let de = ctx.de;
        let mut b = Self {
            k: 1,
            s_cnt: s,
            m_cnt: m,
            de,
            c: ctx.sc[g * 136..(g + 1) * 136].to_vec(),
            n: vec![ctx.sn[g]],
            sp: ctx.spg[g * 136..(g + 1) * 136].to_vec(),
            sz: ctx.sz[g * de..(g + 1) * de].to_vec(),
            sw: vec![ctx.sw[g]],
            zh: ctx.zh[g * de..(g + 1) * de].to_vec(),
            sy: ctx.sy[g * s..(g + 1) * s].to_vec(),
            se: ctx.se[g * s..(g + 1) * s].to_vec(),
            ns: vec![ctx.ns[g]],
            bp: vec![ctx.bp[g]],
            mk: ctx.mk[g * m..(g + 1) * m].to_vec(),
            xbar: [0.0f32; 136],
            v0: 0.0,
            zbar: vec![0.0f32; de],
            ve0: 0.0,
        };
        b.xbar.copy_from_slice(&b.sp);
        b.zbar.copy_from_slice(&b.zh);
        b
    }
}

/// Exact match to `bucket_solver.py::_subcore_pair_cost` max(sub_mat) conflict veto check.
fn subcore_conflict_veto(
    ctx: &SolverCtx,
    bp: &BucketParamsC,
    ba: &RustBucket,
    bb: &RustBucket,
    linked: bool,
) -> bool {
    let ka = ba.k;
    let kb = bb.k;
    let ta: f64 = ba.bp.iter().sum();
    let tb: f64 = bb.bp.iter().sum();
    let thr_a = (0.15 * ta).max(20000.0);
    let thr_b = (0.15 * tb).max(20000.0);
    let mut sub_a: Vec<usize> = if ka > 1 {
        (0..ka).filter(|&i| ba.bp[i] >= thr_a).collect()
    } else {
        vec![0]
    };
    if sub_a.is_empty() {
        sub_a = (0..ka).collect();
    }
    let mut sub_b: Vec<usize> = if kb > 1 {
        (0..kb).filter(|&j| bb.bp[j] >= thr_b).collect()
    } else {
        vec![0]
    };
    if sub_b.is_empty() {
        sub_b = (0..kb).collect();
    }

    let p = &ctx.p;
    let s_cnt = ctx.s_cnt;
    let de = ctx.de;
    let emb_on = p.emb_active != 0;
    let rank1 = p.rank1_enabled != 0;
    let sys2 = p.sys_depth * p.sys_depth;
    let lim = bp.bucket_conflict_veto * if linked { 2.0 } else { 1.0 };

    let mut va = vec![0.0f64; ka];
    let mut vb = vec![0.0f64; kb];
    for i in 0..ka {
        va[i] = vh(ba.n[i], p.tnf_a0, p.h_c0, p.h_c1, p.h_liso, p.h_floor);
    }
    for j in 0..kb {
        vb[j] = vh(bb.n[j], p.tnf_a0, p.h_c0, p.h_c1, p.h_liso, p.h_floor);
    }
    let mut ea = vec![0.0f64; ka];
    let mut eb = vec![0.0f64; kb];
    if emb_on {
        for i in 0..ka {
            ea[i] = (0.5 * p.emb_c0) / (ba.sw[i] + 500.0)
                + (0.5 * p.emb_c1) / (1.0 + ba.sw[i] / p.h_liso)
                + 0.5 * p.emb_floor;
        }
        for j in 0..kb {
            eb[j] = (0.5 * p.emb_c0) / (bb.sw[j] + 500.0)
                + (0.5 * p.emb_c1) / (1.0 + bb.sw[j] / p.h_liso)
                + 0.5 * p.emb_floor;
        }
    }

    let mut r1sc = Rank1Scratch::new(s_cnt);

    for &i in &sub_a {
        let spi = &ba.sp[i * 136..(i + 1) * 136];
        let zhi = &ba.zh[i * de..(i + 1) * de];
        let sya = &ba.sy[i * s_cnt..(i + 1) * s_cnt];
        let sea = &ba.se[i * s_cnt..(i + 1) * s_cnt];
        for &j in &sub_b {
            let spj = &bb.sp[j * 136..(j + 1) * 136];
            let mut dot = 0.0f64;
            for d in 0..136 {
                dot += (spi[d] as f64) * (spj[d] as f64);
            }
            let h2 = (1.0 - dot).max(0.0);
            let mu0 = va[i] + vb[j];
            let mu1 = mu0 + p.h_between;
            let both_c = ba.n[i] > 0.0 && bb.n[j] > 0.0;
            let d_gam = if both_c {
                p.h_k * (h2 * (1.0 / mu0 - 1.0 / mu1) - (mu1 / mu0).ln())
            } else {
                0.0
            };

            let min_bp = ba.bp[i].min(bb.bp[j]);
            let r = min_bp / 1.0e6;
            let icap_scale = 1.0 + r * r;
            let icap = (if linked { p.h_island_cap } else { 3.0 * p.h_island_cap }) * icap_scale;

            let c_seq = if emb_on {
                let both_e = ba.sw[i] > 0.0 && bb.sw[j] > 0.0;
                if both_e {
                    let zhj = &bb.zh[j * de..(j + 1) * de];
                    let mut edot = 0.0f64;
                    for d in 0..de {
                        edot += (zhi[d] as f64) * (zhj[d] as f64);
                    }
                    let ed = (1.0 - edot).max(0.0);
                    let emu0 = ea[i] + eb[j];
                    let emu1 = emu0 + p.emb_between;
                    let de_gam = p.emb_k * (ed * (1.0 / emu0 - 1.0 / emu1) - (emu1 / emu0).ln());
                    let e1 = d_gam + de_gam;
                    let e2 = if bp.bucket_fix_iso_cap != 0 {
                        if de_gam < 0.0 { p.h_iso_cap + 2.0 * de_gam } else { 1e9 }
                    } else {
                        p.h_iso_cap + 2.0 * de_gam
                    };
                    smin2_np(smin2_np(e1, e2), icap)
                } else if both_c {
                    smin2_np(d_gam, icap)
                } else {
                    0.0
                }
            } else if both_c {
                smin2_np(d_gam, icap)
            } else {
                0.0
            };

            let syb = &bb.sy[j * s_cnt..(j + 1) * s_cnt];
            let seb = &bb.se[j * s_cnt..(j + 1) * s_cnt];
            let c_dep = merge_depth_cost_one(
                sya, sea, syb, seb,
                ba.ns[i], bb.ns[j], ba.bp[i], bb.bp[j],
                &ctx.s0d, p.alpha, sys2, p.depth_neff_cap,
                icap, rank1, f64::NEG_INFINITY, &mut r1sc,
            );
            if c_seq + c_dep > lim {
                return true;
            }
        }
    }
    false
}

/// Exact merge of `keep` with `children` in `ctx.buckets`, preserving `k_max` condensation.
fn merge_buckets_into(
    ctx: &mut SolverCtx,
    bp: &BucketParamsC,
    keep: usize,
    children: &[usize],
) {
    let mut blist: Vec<RustBucket> = Vec::with_capacity(1 + children.len());
    blist.push(
        ctx.buckets
            .remove(&keep)
            .unwrap_or_else(|| RustBucket::from_singleton(ctx, keep)),
    );
    for &ch in children {
        blist.push(
            ctx.buckets
                .remove(&ch)
                .unwrap_or_else(|| RustBucket::from_singleton(ctx, ch)),
        );
    }

    let s = ctx.s_cnt;
    let m = ctx.m_cnt;
    let de = ctx.de;
    let tot_k: usize = blist.iter().map(|b| b.k).sum();
    let mut c = Vec::with_capacity(tot_k * 136);
    let mut n = Vec::with_capacity(tot_k);
    let mut sp = Vec::with_capacity(tot_k * 136);
    let mut sz = Vec::with_capacity(tot_k * de);
    let mut sw = Vec::with_capacity(tot_k);
    let mut zh = Vec::with_capacity(tot_k * de);
    let mut sy = Vec::with_capacity(tot_k * s);
    let mut se = Vec::with_capacity(tot_k * s);
    let mut ns = Vec::with_capacity(tot_k);
    let mut bpv = Vec::with_capacity(tot_k);
    let mut mk = Vec::with_capacity(tot_k * m);
    for b in blist {
        c.extend_from_slice(&b.c);
        n.extend_from_slice(&b.n);
        sp.extend_from_slice(&b.sp);
        sz.extend_from_slice(&b.sz);
        sw.extend_from_slice(&b.sw);
        zh.extend_from_slice(&b.zh);
        sy.extend_from_slice(&b.sy);
        se.extend_from_slice(&b.se);
        ns.extend_from_slice(&b.ns);
        bpv.extend_from_slice(&b.bp);
        mk.extend_from_slice(&b.mk);
    }

    let k_max = bp.bucket_k_max.max(2) as usize;
    let sys2 = ctx.p.sys_depth * ctx.p.sys_depth;
    let dd_scale = 0.04 / sys2.max(0.01);
    let emb_on = ctx.p.emb_active != 0;
    let a0 = ctx.p.tnf_a0;
    let mut cur_k = bpv.len();

    while cur_k > k_max {
        // Compute log-depths
        let mut ld = vec![0.0f64; cur_k * s];
        for i in 0..cur_k {
            for si in 0..s {
                ld[i * s + si] = ((sy[i * s + si] + 0.25) / se[i * s + si].max(1e-9)).ln();
            }
        }
        let mut best_d = f64::INFINITY;
        let mut best_i = 0usize;
        let mut best_j = 1usize;
        for i in 0..cur_k {
            for j in 0..cur_k {
                if i == j { continue; }
                let mut dot = 0.0f64;
                for d in 0..136 {
                    dot += (sp[i * 136 + d] as f64) * (sp[j * 136 + d] as f64);
                }
                let h2 = (1.0 - dot).max(0.0);
                let mut dd_sum = 0.0f64;
                for si in 0..s {
                    let df = ld[i * s + si] - ld[j * s + si];
                    dd_sum += df * df;
                }
                let mut dist = h2 + (dd_sum / (s as f64)) * dd_scale;
                if emb_on && sw[i] > 0.0 && sw[j] > 0.0 {
                    let mut edot = 0.0f64;
                    for d in 0..de {
                        edot += (zh[i * de + d] as f64) * (zh[j * de + d] as f64);
                    }
                    dist += 0.03 * (1.0 - edot).max(0.0);
                }
                if dist < best_d {
                    best_d = dist;
                    best_i = i;
                    best_j = j;
                }
            }
        }
        let (i, j) = if best_i < best_j { (best_i, best_j) } else { (best_j, best_i) };
        // Fold j into i
        n[i] += n[j];
        let denom = n[i] + a0;
        for d in 0..136 {
            c[i * 136 + d] += c[j * 136 + d];
            let p_val = (c[i * 136 + d] + ctx.a0_pglob[d]) / denom;
            sp[i * 136 + d] = p_val.max(0.0).sqrt() as f32;
        }
        sw[i] += sw[j];
        for d in 0..de {
            sz[i * de + d] += sz[j * de + d];
        }
        if emb_on && sw[i] > 0.0 {
            let mut nrm2 = 0.0f64;
            for d in 0..de {
                nrm2 += sz[i * de + d] * sz[i * de + d];
            }
            let nrm = nrm2.sqrt();
            if nrm > 1e-9 {
                for d in 0..de {
                    zh[i * de + d] = (sz[i * de + d] / nrm) as f32;
                }
            } else {
                for d in 0..de {
                    zh[i * de + d] = 0.0;
                }
            }
        }
        for si in 0..s {
            sy[i * s + si] += sy[j * s + si];
            se[i * s + si] += se[j * s + si];
        }
        ns[i] += ns[j];
        bpv[i] += bpv[j];
        for mi in 0..m {
            mk[i * m + mi] += mk[j * m + mi];
        }
        // Remove j preserving order (exact match to mask[j]=False!)
        c.drain(j * 136..(j + 1) * 136);
        n.remove(j);
        sp.drain(j * 136..(j + 1) * 136);
        sz.drain(j * de..(j + 1) * de);
        sw.remove(j);
        zh.drain(j * de..(j + 1) * de);
        sy.drain(j * s..(j + 1) * s);
        se.drain(j * s..(j + 1) * s);
        ns.remove(j);
        bpv.remove(j);
        mk.drain(j * m..(j + 1) * m);
        cur_k -= 1;
    }

    if cur_k > 1 {
        let mut bkt = RustBucket {
            k: cur_k, s_cnt: s, m_cnt: m, de,
            c, n, sp, sz, sw, zh, sy, se, ns, bp: bpv, mk,
            xbar: [0.0f32; 136], v0: 0.0, zbar: vec![0.0f32; de], ve0: 0.0,
        };
        bkt.recompute_xbar_zbar(ctx);
        ctx.buckets.insert(keep, bkt);
    }
}

/// Exact match to `bucket_solver.py::_core_knn_candidates` (parallel Accelerate AMX / SIMD + exact `np.argpartition`!).
fn core_knn_candidates_par(
    ctx: &SolverCtx,
    act_pols: &[usize],
    exclude_keys: &[i64],
    part_ids: Option<&[i64]>,
) -> (Vec<i64>, Vec<i64>) {
    if act_pols.len() <= 1 {
        return (Vec::new(), Vec::new());
    }
    let g_i64 = ctx.g_cap as i64;
    let s_cnt = ctx.s_cnt;
    let de = ctx.de;
    let use_e = ctx.p.emb_active != 0;
    let d_scale = (0.08 / ctx.p.sys_depth.max(0.05)) as f32;
    let knn = ctx.p.knn as usize;
    let nt = resolve_threads(ctx.p.threads);

    // Group act_pols by part_id if present
    let subsets: Vec<Vec<usize>> = if let Some(pids) = part_ids {
        let mut uniq: Vec<i64> = pids.to_vec();
        uniq.sort_unstable();
        uniq.dedup();
        uniq.into_iter()
            .map(|pid| {
                act_pols
                    .iter()
                    .zip(pids.iter())
                    .filter(|&(_, &p)| p == pid)
                    .map(|(&g, _)| g)
                    .collect()
            })
            .collect()
    } else {
        vec![act_pols.to_vec()]
    };

    let mut all_keys: Vec<i64> = Vec::new();
    for sub_act in subsets {
        let ms = sub_act.len();
        if ms <= 1 { continue; }
        let mut sp = vec![0.0f32; ms * 136];
        let mut md_s = vec![0.0f32; ms * s_cnt];
        let mut md2 = vec![0.0f32; ms];
        let mut zh_a = if use_e { vec![0.0f32; ms * de] } else { Vec::new() };
        let mut has_e = if use_e { vec![0u8; ms] } else { Vec::new() };

        for (i, &g) in sub_act.iter().enumerate() {
            sp[i * 136..(i + 1) * 136].copy_from_slice(&ctx.spg[g * 136..(g + 1) * 136]);
            let mut m2 = 0.0f32;
            for si in 0..s_cnt {
                let v = (((ctx.sy[g * s_cnt + si] + 0.25) / ctx.se[g * s_cnt + si].max(1e-9)).ln() as f32) * d_scale;
                md_s[i * s_cnt + si] = v;
                m2 += v * v;
            }
            md2[i] = m2;
            if use_e {
                zh_a[i * de..(i + 1) * de].copy_from_slice(&ctx.zh[g * de..(g + 1) * de]);
                has_e[i] = if ctx.sw[g] > 0.0 { 1 } else { 0 };
            }
        }

        let k = (knn + 1).min(ms);
        let bs = 1024usize;
        let mut i0 = 0;
        while i0 < ms {
            let i1 = (i0 + bs).min(ms);
            let bm = i1 - i0;
            let mut dots = vec![0.0f32; bm * ms];
            sgemm_nt_par(bm, ms, 136, &sp[i0 * 136..i1 * 136], &sp, &mut dots, nt);
            let mut mdots = vec![0.0f32; bm * ms];
            sgemm_nt_par(bm, ms, s_cnt, &md_s[i0 * s_cnt..i1 * s_cnt], &md_s, &mut mdots, nt);
            let mut edots = if use_e {
                let mut e = vec![0.0f32; bm * ms];
                sgemm_nt_par(bm, ms, de, &zh_a[i0 * de..i1 * de], &zh_a, &mut e, nt);
                e
            } else {
                Vec::new()
            };
            let _ = &mut edots;

            // Parallel row distance + exact np_arg_introselect_pub
            let rpt = (bm + nt - 1) / nt;
            let chunk_keys: Vec<Vec<i64>> = thread::scope(|s| {
                let mut handles = Vec::new();
                for ti in 0..nt {
                    let r0 = ti * rpt;
                    if r0 >= bm { break; }
                    let r1 = (r0 + rpt).min(bm);
                    let sub_r = &sub_act;
                    let dots_r = &dots;
                    let mdots_r = &mdots;
                    let edots_r = &edots;
                    let md2_r = &md2;
                    let he_r = &has_e;
                    handles.push(s.spawn(move || {
                        let mut keys = Vec::with_capacity((r1 - r0) * (k - 1));
                        let mut dist = vec![0.0f32; ms];
                        let mut ts = vec![0i64; ms];
                        for r in r0..r1 {
                            let gi = i0 + r;
                            let ga = sub_r[gi] as i64;
                            let m2i = md2_r[gi];
                            let hei = if use_e { he_r[gi] != 0 } else { false };
                            let drow = &dots_r[r * ms..(r + 1) * ms];
                            let mrow = &mdots_r[r * ms..(r + 1) * ms];
                            let erow = if use_e { &edots_r[r * ms..(r + 1) * ms] } else { &[] };
                            for j in 0..ms {
                                let h2 = (1.0f32 - drow[j]).max(0.0f32);
                                let dd2 = (m2i + md2_r[j] - 2.0f32 * mrow[j]).max(0.0f32);
                                let mut dv = h2 + dd2;
                                if use_e && hei && he_r[j] != 0 {
                                    dv += 0.06f32 * (1.0f32 - erow[j]).max(0.0f32);
                                }
                                dist[j] = dv;
                            }
                            dist[gi] = 1e9f32;
                            for j in 0..ms { ts[j] = j as i64; }
                            np_arg_introselect_pub(&dist, &mut ts, k - 1);
                            for t in 0..(k - 1) {
                                let gb = sub_r[ts[t] as usize] as i64;
                                if ga != gb {
                                    let (lo, hi) = if ga < gb { (ga, gb) } else { (gb, ga) };
                                    keys.push(lo * g_i64 + hi);
                                }
                            }
                        }
                        keys
                    }));
                }
                handles.into_iter().map(|h| h.join().unwrap()).collect()
            });
            for ck in chunk_keys { all_keys.extend(ck); }
            i0 = i1;
        }

        // big_loc (>= 20kb)
        let big_loc: Vec<usize> = (0..ms).filter(|&i| ctx.bp[sub_act[i]] >= 20000.0).collect();
        let mb = big_loc.len();
        if mb >= 2 {
            let mut spb = vec![0.0f32; mb * 136];
            let mut mdb = vec![0.0f32; mb * s_cnt];
            let mut md2b = vec![0.0f32; mb];
            let mut zhb = if use_e { vec![0.0f32; mb * de] } else { Vec::new() };
            let mut heb = if use_e { vec![0u8; mb] } else { Vec::new() };
            for (bi, &loc) in big_loc.iter().enumerate() {
                spb[bi * 136..(bi + 1) * 136].copy_from_slice(&sp[loc * 136..(loc + 1) * 136]);
                mdb[bi * s_cnt..(bi + 1) * s_cnt].copy_from_slice(&md_s[loc * s_cnt..(loc + 1) * s_cnt]);
                md2b[bi] = md2[loc];
                if use_e {
                    zhb[bi * de..(bi + 1) * de].copy_from_slice(&zh_a[loc * de..(loc + 1) * de]);
                    heb[bi] = has_e[loc];
                }
            }
            let kb = mb.min(8);
            let mut j0 = 0;
            while j0 < ms {
                let j1 = (j0 + bs).min(ms);
                let bm = j1 - j0;
                let mut dots = vec![0.0f32; bm * mb];
                sgemm_nt_par(bm, mb, 136, &sp[j0 * 136..j1 * 136], &spb, &mut dots, nt);
                let mut mdots = vec![0.0f32; bm * mb];
                sgemm_nt_par(bm, mb, s_cnt, &md_s[j0 * s_cnt..j1 * s_cnt], &mdb, &mut mdots, nt);
                let edots = if use_e {
                    let mut e = vec![0.0f32; bm * mb];
                    sgemm_nt_par(bm, mb, de, &zh_a[j0 * de..j1 * de], &zhb, &mut e, nt);
                    e
                } else {
                    Vec::new()
                };
                let rpt = (bm + nt - 1) / nt;
                let chunk_keys: Vec<Vec<i64>> = thread::scope(|s| {
                    let mut handles = Vec::new();
                    for ti in 0..nt {
                        let r0 = ti * rpt;
                        if r0 >= bm { break; }
                        let r1 = (r0 + rpt).min(bm);
                        let sub_r = &sub_act;
                        let bl_r = &big_loc;
                        let dots_r = &dots;
                        let mdots_r = &mdots;
                        let edots_r = &edots;
                        let md2_r = &md2;
                        let md2b_r = &md2b;
                        let he_r = &has_e;
                        let heb_r = &heb;
                        handles.push(s.spawn(move || {
                            let mut keys = Vec::with_capacity((r1 - r0) * kb);
                            let mut dist = vec![0.0f32; mb];
                            let mut ts = vec![0i64; mb];
                            for r in r0..r1 {
                                let gi = j0 + r;
                                let ga = sub_r[gi] as i64;
                                let m2i = md2_r[gi];
                                let hei = if use_e { he_r[gi] != 0 } else { false };
                                let drow = &dots_r[r * mb..(r + 1) * mb];
                                let mrow = &mdots_r[r * mb..(r + 1) * mb];
                                let erow = if use_e { &edots_r[r * mb..(r + 1) * mb] } else { &[] };
                                for b in 0..mb {
                                    let h2 = (1.0f32 - drow[b]).max(0.0f32);
                                    let dd2 = (m2i + md2b_r[b] - 2.0f32 * mrow[b]).max(0.0f32);
                                    let mut dv = h2 + dd2;
                                    if use_e && hei && heb_r[b] != 0 {
                                        let ed = (1.0f32 - erow[b]).max(0.0f32);
                                        let alt = 0.08f32 * ed + dd2 + 0.005f32;
                                        if alt < dv { dv = alt; }
                                    }
                                    dist[b] = dv;
                                }
                                if kb < mb {
                                    for b in 0..mb { ts[b] = b as i64; }
                                    np_arg_introselect_pub(&dist, &mut ts, kb);
                                    for t in 0..kb {
                                        let gb = sub_r[bl_r[ts[t] as usize]] as i64;
                                        if ga != gb {
                                            let (lo, hi) = if ga < gb { (ga, gb) } else { (gb, ga) };
                                            keys.push(lo * g_i64 + hi);
                                        }
                                    }
                                } else {
                                    for b in 0..mb {
                                        let gb = sub_r[bl_r[b]] as i64;
                                        if ga != gb {
                                            let (lo, hi) = if ga < gb { (ga, gb) } else { (gb, ga) };
                                            keys.push(lo * g_i64 + hi);
                                        }
                                    }
                                }
                            }
                            keys
                        }));
                    }
                    handles.into_iter().map(|h| h.join().unwrap()).collect()
                });
                for ck in chunk_keys { all_keys.extend(ck); }
                j0 = j1;
            }
        }

        // mac_loc (>= 50kb, <= 600)
        let mac_loc: Vec<usize> = (0..ms).filter(|&i| ctx.bp[sub_act[i]] >= 50000.0).collect();
        if mac_loc.len() >= 2 && mac_loc.len() <= 600 {
            for ii in 0..mac_loc.len() {
                let ga = sub_act[mac_loc[ii]] as i64;
                for jj in (ii + 1)..mac_loc.len() {
                    let gb = sub_act[mac_loc[jj]] as i64;
                    if ga != gb {
                        let (lo, hi) = if ga < gb { (ga, gb) } else { (gb, ga) };
                        all_keys.push(lo * g_i64 + hi);
                    }
                }
            }
        }
    }

    if all_keys.is_empty() {
        return (Vec::new(), Vec::new());
    }
    all_keys.sort_unstable();
    all_keys.dedup();
    if !exclude_keys.is_empty() {
        all_keys.retain(|k| exclude_keys.binary_search(k).is_err());
    }
    let ka: Vec<i64> = all_keys.iter().map(|&k| k / g_i64).collect();
    let kb: Vec<i64> = all_keys.iter().map(|&k| k % g_i64).collect();
    (ka, kb)
}

/// Parallel exact `_bucket_pair_terms` (returns `dF[m]`, `max_bp_pair[m]`, `veto[m]`).
fn bucket_pair_terms_par(
    ctx: &SolverCtx,
    bp: &BucketParamsC,
    pa: &[i64],
    pb: &[i64],
    gain: &[f64],
    gain_b: &[f64],
    openv: &[f64],
    extra_tau: f64,
    check_conflict_linked: bool,
) -> (Vec<f64>, Vec<f64>, Vec<u8>) {
    let m = pa.len();
    if m == 0 {
        return (Vec::new(), Vec::new(), Vec::new());
    }

    // Build fork-bubble pair counts once if eta_fork > 0 and fb_v1 non-empty
    let g_i64 = ctx.g_cap as i64;
    let mut het_map: Vec<(i64, i64)> = Vec::new();
    if ctx.p.eta_fork > 0.0 && !ctx.fb_v1.is_empty() {
        let mut hkeys: Vec<i64> = Vec::new();
        for (&v1, &v2) in ctx.fb_v1.iter().zip(ctx.fb_v2.iter()) {
            let u1 = v1 as usize;
            let u2 = v2 as usize;
            let l1 = [ctx.z1[u1], ctx.z2[u1]];
            let l2 = [ctx.z1[u2], ctx.z2[u2]];
            for &a in &l1 {
                if a < 0 { continue; }
                for &b in &l2 {
                    if b < 0 || a == b { continue; }
                    let (lo, hi) = if a < b { (a, b) } else { (b, a) };
                    hkeys.push(lo * g_i64 + hi);
                }
            }
        }
        hkeys.sort_unstable();
        let mut i = 0;
        while i < hkeys.len() {
            let k = hkeys[i];
            let mut j = i + 1;
            while j < hkeys.len() && hkeys[j] == k { j += 1; }
            het_map.push((k, (j - i) as i64));
            i = j;
        }
    }

    let mut df_out = vec![0.0f64; m];
    let mut mbp_out = vec![0.0f64; m];
    let mut veto_out = vec![0u8; m];

    let nt = resolve_threads(ctx.p.threads).min((m / 64).max(1));
    let chunk = (m + nt - 1) / nt;
    let p = &ctx.p;
    let s_cnt = ctx.s_cnt;
    let m_cnt = ctx.m_cnt;
    let de = ctx.de;
    let emb_on = p.emb_active != 0;
    let rank1 = p.rank1_enabled != 0;
    let sys2 = p.sys_depth * p.sys_depth;
    let thr = 1.0 + p.scg_slack;
    let has_buckets = !ctx.buckets.is_empty();
    let het_ref = &het_map;

    thread::scope(|sc| {
        let mut df_rem = df_out.as_mut_slice();
        let mut mbp_rem = mbp_out.as_mut_slice();
        let mut v_rem = veto_out.as_mut_slice();
        for ti in 0..nt {
            let i0 = ti * chunk;
            if i0 >= m { break; }
            let i1 = (i0 + chunk).min(m);
            let cnt = i1 - i0;
            let (dfc, dfr) = df_rem.split_at_mut(cnt); df_rem = dfr;
            let (mbpc, mbpr) = mbp_rem.split_at_mut(cnt); mbp_rem = mbpr;
            let (vc, vr) = v_rem.split_at_mut(cnt); v_rem = vr;
            sc.spawn(move || {
                let mut r1sc = Rank1Scratch::new(s_cnt);

                for loc in 0..cnt {
                    let idx = i0 + loc;
                    let a = pa[idx] as usize;
                    let b = pb[idx] as usize;
                    let gn = gain[idx];
                    let gnb = gain_b[idx];
                    let linked = gn > 0.0;
                    let bpa = ctx.bp[a];
                    let bpb = ctx.bp[b];
                    let min_bp = bpa.min(bpb);
                    let r = min_bp / 1.0e6;
                    let icap_scale = 1.0 + r * r;
                    let icap = (if linked { p.h_island_cap } else { 3.0 * p.h_island_cap }) * icap_scale;

                    let spa = &ctx.spg[a * 136..(a + 1) * 136];
                    let spb = &ctx.spg[b * 136..(b + 1) * 136];
                    let dots_mean = np_dot_f32_rows(spa, spb);
                    let h2_mean = (1.0 - dots_mean).max(0.0);

                    let bkt_a = ctx.buckets.get(&a);
                    let bkt_b = ctx.buckets.get(&b);

                    let (h2, h2_ex) = if bp.bucket_var_weight > 0.0 && (bkt_a.is_some() || bkt_b.is_some()) {
                        let xa: &[f32] = bkt_a.map_or(spa, |bk| &bk.xbar);
                        let xb: &[f32] = bkt_b.map_or(spb, |bk| &bk.xbar);
                        let v0a = bkt_a.map_or(0.0, |bk| bk.v0);
                        let v0b = bkt_b.map_or(0.0, |bk| bk.v0);
                        let dots_bkt = np_dot_f32_rows(xa, xb);
                        let h2_cross = (1.0 - dots_bkt - v0a - v0b).max(0.0);
                        let ex = (h2_cross - h2_mean).max(0.0);
                        (h2_mean + bp.bucket_var_weight * ex, ex)
                    } else {
                        (h2_mean, 0.0)
                    };

                    let na = ctx.sn[a];
                    let nb = ctx.sn[b];
                    let mu0 = (0.5 * p.h_c0) / (na + p.tnf_a0)
                        + (0.5 * p.h_c1) / (1.0 + na / p.h_liso)
                        + (0.5 * p.h_c0) / (nb + p.tnf_a0)
                        + (0.5 * p.h_c1) / (1.0 + nb / p.h_liso)
                        + p.h_floor;
                    let mu1 = mu0 + p.h_between;
                    let both_c = na > 0.0 && nb > 0.0;
                    let d_gam = if both_c {
                        p.h_k * (h2 * (1.0 / mu0 - 1.0 / mu1) - (mu1 / mu0).ln())
                    } else {
                        0.0
                    };

                    // SCG & euk_sparse
                    let comb_bp = bpa + bpb;
                    let mut dup_a = 0.0f64;
                    let mut dup_b = 0.0f64;
                    let mut dup_ab = 0.0f64;
                    let mut nbac = 0i32;
                    let mut nar = 0i32;
                    if ctx.has_mk[a] != 0 || ctx.has_mk[b] != 0 {
                        let mka = &ctx.mk[a * m_cnt..(a + 1) * m_cnt];
                        let mkb = &ctx.mk[b * m_cnt..(b + 1) * m_cnt];
                        for mi in 0..m_cnt {
                            let va = mka[mi];
                            let vb = mkb[mi];
                            let vab = va + vb;
                            if va > thr { dup_a += va - thr; }
                            if vb > thr { dup_b += vb - thr; }
                            if vab > thr { dup_ab += vab - thr; }
                            if vab > 0.3 {
                                if ctx.mk_is_bac[mi] != 0 { nbac += 1; }
                                if ctx.mk_is_ar[mi] != 0 { nar += 1; }
                            }
                        }
                    }
                    let is_euk_sparse = (comb_bp > 5.0e6 && nbac < 38 && nar < 15)
                        || (comb_bp > 3.0e6 && nbac < 20 && nar < 11);

                    let c_seq = if emb_on {
                        let wa = ctx.sw[a];
                        let wb = ctx.sw[b];
                        let both_e = wa > 0.0 && wb > 0.0;
                        if both_e {
                            let zha = &ctx.zh[a * de..(a + 1) * de];
                            let zhb = &ctx.zh[b * de..(b + 1) * de];
                            let edot_mean = np_dot_f32_rows(zha, zhb);
                            let ed_mean = (1.0 - edot_mean).max(0.0);
                            let ed = if bp.bucket_var_weight > 0.0 && (bkt_a.is_some() || bkt_b.is_some()) {
                                let za: &[f32] = bkt_a.map_or(zha, |bk| &bk.zbar);
                                let zb: &[f32] = bkt_b.map_or(zhb, |bk| &bk.zbar);
                                let vea = bkt_a.map_or(0.0, |bk| bk.ve0);
                                let veb = bkt_b.map_or(0.0, |bk| bk.ve0);
                                let edot_bkt = np_dot_f32_rows(za, zb);
                                let ed_cross = (1.0 - edot_bkt - vea - veb).max(0.0);
                                let ed_ex = (ed_cross - ed_mean).max(0.0);
                                ed_mean + bp.bucket_var_weight * ed_ex
                            } else {
                                ed_mean
                            };
                            let emu0 = (0.5 * p.emb_c0) / (wa + 500.0)
                                + (0.5 * p.emb_c1) / (1.0 + wa / p.h_liso)
                                + (0.5 * p.emb_c0) / (wb + 500.0)
                                + (0.5 * p.emb_c1) / (1.0 + wb / p.h_liso)
                                + p.emb_floor;
                            let emu1 = emu0 + p.emb_between;
                            let de_gam = p.emb_k * (ed * (1.0 / emu0 - 1.0 / emu1) - (emu1 / emu0).ln());
                            let e1 = d_gam + de_gam;
                            let e2 = if bp.bucket_fix_iso_cap != 0 {
                                if de_gam < 0.0 { p.h_iso_cap + 2.0 * de_gam } else { 1e9 }
                            } else {
                                p.h_iso_cap + 2.0 * de_gam
                            };
                            let c_base = smin2_np(e1, e2);
                            if bp.bucket_var_weight > 0.0 {
                                let h2_soup = (h2_ex - 0.1 * p.h_between).max(0.0);
                                let d_soup = if both_c && !linked && h2_soup > 0.0 {
                                    0.5 * bp.bucket_var_weight * p.h_k * h2_soup * (1.0 / mu0 - 1.0 / mu1)
                                } else {
                                    0.0
                                };
                                smin2_np(c_base + d_soup, icap)
                            } else {
                                smin2_np(c_base, icap)
                            }
                        } else if both_c {
                            smin2_np(d_gam, icap)
                        } else {
                            0.0
                        }
                    } else if both_c {
                        smin2_np(d_gam, icap)
                    } else {
                        0.0
                    };

                    let d_scg = (scg_pot(dup_ab, p.gamma1, p.gamma)
                        - scg_pot(dup_a, p.gamma1, p.gamma)
                        - scg_pot(dup_b, p.gamma1, p.gamma))
                    .max(0.0);
                    let cs = if is_euk_sparse { 0.0 } else { d_scg };

                    let max_bp_pair = if is_euk_sparse { p.max_genome_bp_euk } else { p.max_genome_bp };
                    let mut size = if comb_bp > max_bp_pair { 1e3 } else { 0.0 };
                    if p.s1_knn_seq_guard != 0 && s_cnt == 1 && !linked && c_seq > 0.0 {
                        size = 1e3;
                    }

                    let clo = gn.min(openv[a] + openv[b]);
                    let clo_eff = clo.min(6.0 + 2.0 * (clo - 6.0).max(0.0).ln_1p());
                    let b_eff = if gn > 1e-9 { gnb / gn.max(1e-9) } else { 0.0 };
                    let copen = -b_eff * clo_eff;

                    let mut hetc = 0.0f64;
                    if !het_ref.is_empty() {
                        let (lo, hi) = if a < b { (a as i64, b as i64) } else { (b as i64, a as i64) };
                        let ck = lo * g_i64 + hi;
                        if let Ok(pos) = het_ref.binary_search_by_key(&ck, |&(k, _)| k) {
                            hetc = (het_ref[pos].1 as f64) * p.eta_fork;
                        }
                    }

                    let knn_pen = if linked { 0.0 } else { p.knn_tau + extra_tau };
                    let oth = c_seq + cs + size + copen + hetc - p.kappa + knn_pen;
                    let cd = merge_depth_cost_one(
                        &ctx.sy[a * s_cnt..(a + 1) * s_cnt], &ctx.se[a * s_cnt..(a + 1) * s_cnt],
                        &ctx.sy[b * s_cnt..(b + 1) * s_cnt], &ctx.se[b * s_cnt..(b + 1) * s_cnt],
                        ctx.ns[a], ctx.ns[b], bpa, bpb,
                        &ctx.s0d, p.alpha, sys2, p.depth_neff_cap,
                        icap, rank1, oth, &mut r1sc,
                    );
                    let df = cd + oth;
                    dfc[loc] = df;
                    mbpc[loc] = max_bp_pair;

                    if bp.bucket_conflict_veto < 1e8 && has_buckets && df < 0.0 {
                        let need_check = if check_conflict_linked {
                            !linked || min_bp >= 100000.0
                        } else {
                            !linked
                        };
                        if need_check && (bkt_a.is_some() || bkt_b.is_some()) {
                            let owned_a;
                            let ra = match bkt_a {
                                Some(bk) => bk,
                                None => { owned_a = RustBucket::from_singleton(ctx, a); &owned_a }
                            };
                            let owned_b;
                            let rb = match bkt_b {
                                Some(bk) => bk,
                                None => { owned_b = RustBucket::from_singleton(ctx, b); &owned_b }
                            };
                            if subcore_conflict_veto(ctx, bp, ra, rb, linked) {
                                vc[loc] = 1;
                            }
                        }
                    }
                }
            });
        }
    });

    (df_out, mbp_out, veto_out)
}

impl SolverCtx {
    pub fn bucket_sync_singletons(&mut self) {
        let cnt = &self.cnt;
        self.buckets.retain(|&g, _| cnt[g] > 0);
    }

    pub fn bucket_set_from_raw(
        &mut self,
        g: usize,
        k: usize,
        c: &[f64],
        n: &[f64],
        sp: &[f32],
        sz: &[f64],
        sw: &[f64],
        zh: &[f32],
        sy: &[f64],
        se: &[f64],
        ns: &[f64],
        bp: &[f64],
        mk: &[f64],
    ) {
        if k <= 1 {
            self.buckets.remove(&g);
            return;
        }
        let mut bkt = RustBucket {
            k,
            s_cnt: self.s_cnt,
            m_cnt: self.m_cnt,
            de: self.de,
            c: c.to_vec(),
            n: n.to_vec(),
            sp: sp.to_vec(),
            sz: sz.to_vec(),
            sw: sw.to_vec(),
            zh: zh.to_vec(),
            sy: sy.to_vec(),
            se: se.to_vec(),
            ns: ns.to_vec(),
            bp: bp.to_vec(),
            mk: mk.to_vec(),
            xbar: [0.0f32; 136],
            v0: 0.0,
            zbar: vec![0.0f32; self.de],
            ve0: 0.0,
        };
        bkt.recompute_xbar_zbar(self);
        self.buckets.insert(g, bkt);
    }

    pub fn bucket_remove(&mut self, g: usize) {
        self.buckets.remove(&g);
    }

    pub fn compute_core_mask(
        &self,
        core_bp: f64,
        require_long_ctg: bool,
        min_long_bp: f64,
    ) -> Vec<u8> {
        let g_cap = self.g_cap;
        let mut cm = vec![0u8; g_cap];
        if require_long_ctg && self.s_cnt == 1 {
            let mut max_u = vec![0.0f64; g_cap];
            for u in 0..self.n {
                let lu = self.length[u];
                let z1 = self.z1[u] as usize;
                if lu > max_u[z1] { max_u[z1] = lu; }
                let z2 = self.z2[u];
                if z2 >= 0 {
                    let z2u = z2 as usize;
                    if lu > max_u[z2u] { max_u[z2u] = lu; }
                }
            }
            for g in 0..g_cap {
                if self.cnt[g] > 0 && self.bp[g] >= core_bp && self.ns[g] > 0.2 && self.sn[g] > 0.0 {
                    if max_u[g] >= 1000.0 || self.bp[g] >= min_long_bp {
                        cm[g] = 1;
                    }
                }
            }
        } else {
            for g in 0..g_cap {
                if self.cnt[g] > 0 && self.bp[g] >= core_bp && self.ns[g] > 0.2 && self.sn[g] > 0.0 {
                    cm[g] = 1;
                }
            }
        }
        cm
    }

    /// Full native Rust `bucket_merge_round` (0-ULP bit-exact match to `bucket_solver.py`).
    pub fn bucket_merge_round_native(
        &mut self,
        bp: &BucketParamsC,
        core_mask: Option<&[u8]>,
        part_id_dense: Option<&[i64]>, // [G], -1 if not in part_map
        extra_tau: f64,
        use_knn: bool,
        check_conflict_linked: bool,
    ) -> (i64, f64, i64) {
        let g_cap = self.g_cap;
        let g_i64 = g_cap as i64;
        let (ga0, gb0, gw0, gwb0, openv, _uk0) = self.graph_merge_cands_par();

        // Filter graph edges by core_mask & part_id_dense if provided
        let mut uk: Vec<i64> = Vec::with_capacity(ga0.len());
        let mut pa: Vec<i64> = Vec::with_capacity(ga0.len());
        let mut pb: Vec<i64> = Vec::with_capacity(ga0.len());
        let mut gain: Vec<f64> = Vec::with_capacity(ga0.len());
        let mut gain_b: Vec<f64> = Vec::with_capacity(ga0.len());

        for i in 0..ga0.len() {
            let a = ga0[i] as usize;
            let b = gb0[i] as usize;
            if let Some(cm) = core_mask {
                if cm[a] == 0 || cm[b] == 0 { continue; }
                if let Some(pm) = part_id_dense {
                    let p1 = pm[a];
                    let p2 = pm[b];
                    if p1 < 0 || p1 != p2 { continue; }
                }
            }
            uk.push(ga0[i] * g_i64 + gb0[i]);
            pa.push(ga0[i]);
            pb.push(gb0[i]);
            gain.push(gw0[i]);
            gain_b.push(gwb0[i]);
        }
        // `graph_merge_cands_par` already returns sorted unique keys, so `uk` is sorted unique!

        if use_knn {
            let act_pols: Vec<usize> = if let Some(cm) = core_mask {
                (0..g_cap)
                    .filter(|&g| cm[g] != 0 && self.cnt[g] > 0 && self.ns[g] > 0.2 && self.sn[g] > 0.0)
                    .collect()
            } else {
                (0..g_cap)
                    .filter(|&g| {
                        self.cnt[g] > 0 && self.bp[g] >= self.p.min_merge_bp && self.ns[g] > 0.2 && self.sn[g] > 0.0
                    })
                    .collect()
            };
            let pids_vec: Option<Vec<i64>> = part_id_dense.map(|pm| {
                act_pols.iter().map(|&g| if pm[g] >= 0 { pm[g] } else { 0 }).collect()
            });
            let (ka, kb) = core_knn_candidates_par(self, &act_pols, &uk, pids_vec.as_deref());
            let nknn = ka.len();
            if nknn > 0 {
                pa.extend_from_slice(&ka);
                pb.extend_from_slice(&kb);
                gain.resize(gain.len() + nknn, 0.0);
                gain_b.resize(gain_b.len() + nknn, 0.0);
            }
        }

        // Filter CNT > 0
        let mut w = 0usize;
        for r in 0..pa.len() {
            if self.cnt[pa[r] as usize] > 0 && self.cnt[pb[r] as usize] > 0 {
                pa[w] = pa[r];
                pb[w] = pb[r];
                gain[w] = gain[r];
                gain_b[w] = gain_b[r];
                w += 1;
            }
        }
        pa.truncate(w); pb.truncate(w); gain.truncate(w); gain_b.truncate(w);
        if pa.is_empty() {
            return (0, 0.0, 0);
        }

        let (df, mbp, veto) = bucket_pair_terms_par(
            self, bp, &pa, &pb, &gain, &gain_b, &openv, extra_tau, check_conflict_linked,
        );
        let n_veto: i64 = veto.iter().map(|&v| v as i64).sum();

        // Keep non-vetoed candidates and stable-sort by dF
        let mut order: Vec<usize> = (0..pa.len()).filter(|&i| veto[i] == 0).collect();
        order.sort_by(|&i, &j| df[i].total_cmp(&df[j]));

        let mut used = vec![false; g_cap];
        let mut remap: Vec<i64> = (0..g_cap as i64).collect();
        let mut merged_into: HashMap<usize, Vec<usize>> = HashMap::new();
        let mut nm = 0i64;
        let mut tot = 0.0f64;

        for i in order {
            if df[i] >= 0.0 { break; }
            let mut a = pa[i] as usize;
            let mut b = pb[i] as usize;
            if self.bp[b] > self.bp[a] {
                std::mem::swap(&mut a, &mut b);
            }
            if used[a] || used[b] { continue; }
            if self.bp[a] + self.bp[b] > mbp[i] { continue; }
            used[a] = true;
            used[b] = true;
            remap[b] = a as i64;
            merged_into.entry(a).or_default().push(b);
            nm += 1;
            tot += df[i];
        }

        if nm == 0 {
            return (0, 0.0, n_veto);
        }

        // Update buckets BEFORE remapping z1/z2 & recomputing stats (exact match to _apply_bucket_merges!)
        let mut merge_keys: Vec<usize> = merged_into.keys().copied().collect();
        merge_keys.sort_unstable();
        for keep in merge_keys {
            let children = &merged_into[&keep];
            merge_buckets_into(self, bp, keep, children);
        }

        self.epoch += 1;
        let ep = self.epoch;
        for u in 0..self.n {
            let oz1 = self.z1[u];
            let oz2 = self.z2[u];
            let nz1 = remap[oz1 as usize];
            let nz2 = if oz2 >= 0 { remap[oz2 as usize] } else { -1 };
            if oz1 != nz1 || oz2 != nz2 {
                self.poly_dirty_epoch[oz1 as usize] = ep;
                if oz2 >= 0 { self.poly_dirty_epoch[oz2 as usize] = ep; }
                self.poly_dirty_epoch[nz1 as usize] = ep;
                if nz2 >= 0 { self.poly_dirty_epoch[nz2 as usize] = ep; }
                self.z1[u] = nz1;
                self.z2[u] = nz2;
                self.node_moved_epoch[u] = ep;
                self.node_clean_epoch[u] = 0;
            }
        }
        self.recompute_stats_full();
        self.bucket_sync_singletons();
        (nm, tot, n_veto)
    }

    /// Full native Rust `late_high_margin_attach` (0-ULP bit-exact match to `bucket_solver.py`).
    pub fn bucket_late_attach_native(
        &mut self,
        bp: &BucketParamsC,
        core_floor: f64,
        target_min_bp: f64,
    ) -> i64 {
        let g_cap = self.g_cap;
        let targets: Vec<usize> = (0..g_cap)
            .filter(|&g| self.cnt[g] > 0 && self.bp[g] >= target_min_bp && self.ns[g] > 0.2 && self.sn[g] > 0.0)
            .collect();
        let frags: Vec<usize> = (0..g_cap)
            .filter(|&g| {
                self.cnt[g] > 0
                    && self.bp[g] >= self.p.min_merge_bp
                    && self.bp[g] < core_floor
                    && self.ns[g] > 0.2
                    && self.sn[g] > 0.0
            })
            .collect();
        let ntgt = targets.len();
        let nfrg = frags.len();
        if ntgt == 0 || nfrg == 0 {
            return 0;
        }

        let s_cnt = self.s_cnt;
        let de = self.de;
        let use_e = self.p.emb_active != 0;
        let d_scale = (0.08 / self.p.sys_depth.max(0.05)) as f32;
        let nt = resolve_threads(self.p.threads);

        let mut spf = vec![0.0f32; nfrg * 136];
        let mut mdf = vec![0.0f32; nfrg * s_cnt];
        let mut mf2 = vec![0.0f32; nfrg];
        let mut zhf = if use_e { vec![0.0f32; nfrg * de] } else { Vec::new() };
        let mut hef = if use_e { vec![0u8; nfrg] } else { Vec::new() };
        for (i, &g) in frags.iter().enumerate() {
            spf[i * 136..(i + 1) * 136].copy_from_slice(&self.spg[g * 136..(g + 1) * 136]);
            let mut m2 = 0.0f32;
            for si in 0..s_cnt {
                let v = (((self.sy[g * s_cnt + si] + 0.25) / self.se[g * s_cnt + si].max(1e-9)).ln() as f32) * d_scale;
                mdf[i * s_cnt + si] = v;
                m2 += v * v;
            }
            mf2[i] = m2;
            if use_e {
                zhf[i * de..(i + 1) * de].copy_from_slice(&self.zh[g * de..(g + 1) * de]);
                hef[i] = if self.sw[g] > 0.0 { 1 } else { 0 };
            }
        }

        let mut spt = vec![0.0f32; ntgt * 136];
        let mut mdt = vec![0.0f32; ntgt * s_cnt];
        let mut mt2 = vec![0.0f32; ntgt];
        let mut zht = if use_e { vec![0.0f32; ntgt * de] } else { Vec::new() };
        let mut het = if use_e { vec![0u8; ntgt] } else { Vec::new() };
        for (i, &g) in targets.iter().enumerate() {
            spt[i * 136..(i + 1) * 136].copy_from_slice(&self.spg[g * 136..(g + 1) * 136]);
            let mut m2 = 0.0f32;
            for si in 0..s_cnt {
                let v = (((self.sy[g * s_cnt + si] + 0.25) / self.se[g * s_cnt + si].max(1e-9)).ln() as f32) * d_scale;
                mdt[i * s_cnt + si] = v;
                m2 += v * v;
            }
            mt2[i] = m2;
            if use_e {
                zht[i * de..(i + 1) * de].copy_from_slice(&self.zh[g * de..(g + 1) * de]);
                het[i] = if self.sw[g] > 0.0 { 1 } else { 0 };
            }
        }

        let k = ntgt.min(8);
        let bs = 1024usize;
        let mut pa = vec![0i64; nfrg * k];
        let mut pb = vec![0i64; nfrg * k];

        let mut i0 = 0;
        while i0 < nfrg {
            let i1 = (i0 + bs).min(nfrg);
            let bm = i1 - i0;
            let mut dots = vec![0.0f32; bm * ntgt];
            sgemm_nt_par(bm, ntgt, 136, &spf[i0 * 136..i1 * 136], &spt, &mut dots, nt);
            let mut mdots = vec![0.0f32; bm * ntgt];
            sgemm_nt_par(bm, ntgt, s_cnt, &mdf[i0 * s_cnt..i1 * s_cnt], &mdt, &mut mdots, nt);
            let edots = if use_e {
                let mut e = vec![0.0f32; bm * ntgt];
                sgemm_nt_par(bm, ntgt, de, &zhf[i0 * de..i1 * de], &zht, &mut e, nt);
                e
            } else {
                Vec::new()
            };

            let rpt = (bm + nt - 1) / nt;
            thread::scope(|s| {
                let mut pa_rem = &mut pa[i0 * k..i1 * k];
                let mut pb_rem = &mut pb[i0 * k..i1 * k];
                for ti in 0..nt {
                    let r0 = ti * rpt;
                    if r0 >= bm { break; }
                    let r1 = (r0 + rpt).min(bm);
                    let cnt = r1 - r0;
                    let (pac, par) = pa_rem.split_at_mut(cnt * k); pa_rem = par;
                    let (pbc, pbr) = pb_rem.split_at_mut(cnt * k); pb_rem = pbr;
                    let frags_r = &frags;
                    let tgts_r = &targets;
                    let dots_r = &dots;
                    let mdots_r = &mdots;
                    let edots_r = &edots;
                    let mf2_r = &mf2;
                    let mt2_r = &mt2;
                    let hef_r = &hef;
                    let het_r = &het;
                    s.spawn(move || {
                        let mut dist = vec![0.0f32; ntgt];
                        let mut ts = vec![0i64; ntgt];
                        for (loc, r) in (r0..r1).enumerate() {
                            let fi = i0 + r;
                            let fg = frags_r[fi] as i64;
                            let m2i = mf2_r[fi];
                            let hei = if use_e { hef_r[fi] != 0 } else { false };
                            let drow = &dots_r[r * ntgt..(r + 1) * ntgt];
                            let mrow = &mdots_r[r * ntgt..(r + 1) * ntgt];
                            let erow = if use_e { &edots_r[r * ntgt..(r + 1) * ntgt] } else { &[] };
                            for j in 0..ntgt {
                                let h2 = (1.0f32 - drow[j]).max(0.0f32);
                                let dd2 = (m2i + mt2_r[j] - 2.0f32 * mrow[j]).max(0.0f32);
                                let mut dv = h2 + dd2;
                                if use_e && hei && het_r[j] != 0 {
                                    dv += 0.06f32 * (1.0f32 - erow[j]).max(0.0f32);
                                }
                                dist[j] = dv;
                            }
                            if k < ntgt {
                                for j in 0..ntgt { ts[j] = j as i64; }
                                np_arg_introselect_pub(&dist, &mut ts, k);
                                for t in 0..k {
                                    pac[loc * k + t] = fg;
                                    pbc[loc * k + t] = tgts_r[ts[t] as usize] as i64;
                                }
                            } else {
                                for t in 0..k {
                                    pac[loc * k + t] = fg;
                                    pbc[loc * k + t] = tgts_r[t] as i64;
                                }
                            }
                        }
                    });
                }
            });
            i0 = i1;
        }

        let zeros = vec![0.0f64; pa.len()];
        let openv = vec![0.0f64; g_cap];
        let (df, mbp, veto) = bucket_pair_terms_par(
            self, bp, &pa, &pb, &zeros, &zeros, &openv, 0.0, false,
        );

        let margin_req = if self.s_cnt == 1 {
            bp.bucket_late_attach_margin
        } else {
            bp.bucket_late_attach_margin.min(0.25)
        };
        let tau_req = if self.s_cnt == 1 { bp.bucket_late_attach_tau } else { 0.0 };

        let mut remap: Vec<i64> = (0..g_cap as i64).collect();
        let mut add_bp = vec![0.0f64; g_cap];
        let mut n_att = 0i64;
        let mut row_vals = vec![0.0f64; k];
        let mut row_ord = vec![0usize; k];

        for fi in 0..nfrg {
            for t in 0..k {
                let idx = fi * k + t;
                row_vals[t] = if veto[idx] != 0 { 1e9 } else { df[idx] };
                row_ord[t] = t;
            }
            row_ord.sort_by(|&a, &b| row_vals[a].total_cmp(&row_vals[b]));
            let o0 = row_ord[0];
            let best_df = row_vals[o0];
            if best_df >= -tau_req { continue; }
            let second_df = if k >= 2 { row_vals[row_ord[1]] } else { 1e9 };
            if second_df < 1.0 && (second_df - best_df) < margin_req { continue; }
            let tgt = pb[fi * k + o0] as usize;
            let frag = frags[fi];
            if self.bp[tgt] + add_bp[tgt] + self.bp[frag] > mbp[fi * k + o0] { continue; }
            remap[frag] = tgt as i64;
            add_bp[tgt] += self.bp[frag];
            n_att += 1;
        }

        if n_att > 0 {
            self.epoch += 1;
            let ep = self.epoch;
            for u in 0..self.n {
                let oz1 = self.z1[u];
                let oz2 = self.z2[u];
                let nz1 = remap[oz1 as usize];
                let nz2 = if oz2 >= 0 { remap[oz2 as usize] } else { -1 };
                if oz1 != nz1 || oz2 != nz2 {
                    self.poly_dirty_epoch[oz1 as usize] = ep;
                    if oz2 >= 0 { self.poly_dirty_epoch[oz2 as usize] = ep; }
                    self.poly_dirty_epoch[nz1 as usize] = ep;
                    if nz2 >= 0 { self.poly_dirty_epoch[nz2 as usize] = ep; }
                    self.z1[u] = nz1;
                    self.z2[u] = nz2;
                    self.node_moved_epoch[u] = ep;
                    self.node_clean_epoch[u] = 0;
                }
            }
            self.recompute_stats_full();
            self.bucket_sync_singletons();
        }
        n_att
    }

    /// Exact match to `bucket_solver.py::_inbin_linear_atoms`.
    /// Returns `(atom_nodes_flat, atom_ptr)` preserving exact first-appearance order!
    pub fn inbin_linear_atoms(&self, nodes: &[i64]) -> (Vec<i64>, Vec<i64>) {
        let m = nodes.len();
        if m == 0 {
            return (Vec::new(), vec![0]);
        }
        let mut pos_map: HashMap<i64, usize> = HashMap::with_capacity(m * 2);
        for (i, &u) in nodes.iter().enumerate() {
            pos_map.insert(u, i);
        }
        let mut edeg = vec![0i32; 2 * m];
        let mut epartner = vec![-1i32; 2 * m];
        for (i, &u) in nodes.iter().enumerate() {
            let uu = u as usize;
            for s in 0..2 {
                let e = 2 * uu + s;
                let p0 = self.adj_ptr[e] as usize;
                let p1 = self.adj_ptr[e + 1] as usize;
                let mut cnt = 0i32;
                let mut last_v = -1i32;
                for j in p0..p1 {
                    if self.adj_w[j] < 1.0 { continue; }
                    let ve = self.adj_end[j];
                    if let Some(&vi) = pos_map.get(&(ve >> 1)) {
                        if vi != i {
                            cnt += 1;
                            last_v = (2 * vi + ((ve & 1) as usize)) as i32;
                        }
                    }
                }
                edeg[2 * i + s] = cnt;
                if cnt == 1 {
                    epartner[2 * i + s] = last_v;
                }
            }
        }
        let mut parent: Vec<usize> = (0..m).collect();
        fn find(parent: &mut [usize], mut x: usize) -> usize {
            while parent[x] != x {
                parent[x] = parent[parent[x]];
                x = parent[x];
            }
            x
        }
        for e in 0..(2 * m) {
            if edeg[e] == 1 {
                let pe = epartner[e];
                if pe >= 0 && edeg[pe as usize] == 1 && epartner[pe as usize] == (e as i32) {
                    let a = find(&mut parent, e >> 1);
                    let b = find(&mut parent, (pe as usize) >> 1);
                    if a != b {
                        parent[b] = a;
                    }
                }
            }
        }
        let mut root_to_gid: HashMap<usize, usize> = HashMap::new();
        let mut groups: Vec<Vec<i64>> = Vec::new();
        for i in 0..m {
            let r = find(&mut parent, i);
            let gid = *root_to_gid.entry(r).or_insert_with(|| {
                let id = groups.len();
                groups.push(Vec::new());
                id
            });
            groups[gid].push(nodes[i]);
        }
        let mut flat = Vec::with_capacity(m);
        let mut ptr = Vec::with_capacity(groups.len() + 1);
        ptr.push(0i64);
        for g in groups {
            flat.extend_from_slice(&g);
            ptr.push(flat.len() as i64);
        }
        (flat, ptr)
    }
}
