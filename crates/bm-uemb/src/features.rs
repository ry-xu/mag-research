//! Bit-exact 717-dim RC-invariant multi-scale sequence feature extractor (zero intermediate count matrices!).
//! Matches `graded_metric_gpu.py::counts_to_raw_features(extract_raw_counts_gpu(...))` to < 1e-5.

use std::thread;

pub const N_K2: usize = 10;
pub const N_K3: usize = 32;
pub const N_K4: usize = 136;
pub const N_K5: usize = 512;
pub const FEAT_DIM: usize = 717; // 32 + 136 + 512 + 10 + 6 + 18 + 3

pub struct FeatureLuts {
    pub ascii: [u8; 256],
    pub k2: [u8; 16],
    pub k3: [u8; 64],
    pub k4: [u8; 256],
    pub k5: [u16; 1024],
    pub k2_b1: [usize; N_K2],
    pub k2_b2: [usize; N_K2],
    pub k2_mult: [f32; N_K2],
    pub stop_lut: [i8; 64],
}

impl FeatureLuts {
    pub fn build() -> Self {
        let mut ascii = [4u8; 256];
        ascii[b'A' as usize] = 0; ascii[b'a' as usize] = 0;
        ascii[b'C' as usize] = 1; ascii[b'c' as usize] = 1;
        ascii[b'G' as usize] = 2; ascii[b'g' as usize] = 2;
        ascii[b'T' as usize] = 3; ascii[b't' as usize] = 3;

        let build_canon = |k: usize| -> Vec<u16> {
            let n_raw = 1usize << (2 * k);
            let mut lut = vec![0u16; n_raw];
            let mut map = vec![u16::MAX; n_raw];
            let mut next_id = 0u16;
            for code in 0..n_raw {
                let mut rc = 0usize;
                let mut x = code;
                for _ in 0..k {
                    rc = (rc << 2) | (3 - (x & 3));
                    x >>= 2;
                }
                let c = code.min(rc);
                let id = if map[c] == u16::MAX {
                    let v = next_id;
                    map[c] = v;
                    next_id += 1;
                    v
                } else {
                    map[c]
                };
                lut[code] = id;
            }
            lut
        };

        let v2 = build_canon(2);
        let v3 = build_canon(3);
        let v4 = build_canon(4);
        let v5 = build_canon(5);
        let mut k2 = [0u8; 16];
        let mut k3 = [0u8; 64];
        let mut k4 = [0u8; 256];
        let mut k5 = [0u16; 1024];
        for i in 0..16 { k2[i] = v2[i] as u8; }
        for i in 0..64 { k3[i] = v3[i] as u8; }
        for i in 0..256 { k4[i] = v4[i] as u8; }
        for i in 0..1024 { k5[i] = v5[i]; }

        let mut k2_b1 = [0usize; N_K2];
        let mut k2_b2 = [0usize; N_K2];
        let mut k2_mult = [0.0f32; N_K2];
        let mut seen = [false; N_K2];
        for code in 0..16usize {
            let cidx = k2[code] as usize;
            k2_mult[cidx] += 1.0;
            if !seen[cidx] {
                seen[cidx] = true;
                k2_b1[cidx] = (code >> 2) & 3;
                k2_b2[cidx] = code & 3;
            }
        }

        let mut stop_lut = [-1i8; 64];
        // TAA=48, TAG=50, TGA=56 -> 0,1,2
        stop_lut[48] = 0; stop_lut[50] = 1; stop_lut[56] = 2;
        // TTA=60, CTA=28, TCA=52 -> 3,4,5
        stop_lut[60] = 3; stop_lut[28] = 4; stop_lut[52] = 5;

        Self { ascii, k2, k3, k4, k5, k2_b1, k2_b2, k2_mult, stop_lut }
    }

    /// Single-pass stack-allocated extraction of 717 features + GC fraction for one DNA sequence.
    pub fn extract_one(&self, seq: &[u8], out: &mut [f32]) -> f32 {
        debug_assert_eq!(out.len(), FEAT_DIM);
        let len = seq.len();

        let mut c1 = [0u32; 4];
        let mut c2 = [0u32; N_K2];
        let mut c3 = [0u32; N_K3];
        let mut c4 = [0u32; N_K4];
        let mut c5 = [0u32; N_K5];
        let mut fb = [[0u32; 4]; 3];
        let mut fs = [[0u32; 3]; 6];
        let mut fk3 = [[0u32; N_K3]; 3];
        let mut homopol = 0u32;

        let mut run = 0usize;
        let mut rolling = 0usize;
        let mut frame = 0usize; // pos % 3
        let mut f_m2 = 0usize;  // (pos - 2) % 3 when run >= 3

        for &ch in seq {
            let b = self.ascii[ch as usize];
            if b < 4 {
                let bu = b as usize;
                c1[bu] += 1;
                fb[frame][bu] += 1;
                rolling = ((rolling << 2) | bu) & 1023;
                run += 1;
                if run >= 2 {
                    c2[self.k2[rolling & 15] as usize] += 1;
                    if run >= 3 {
                        let code3 = rolling & 63;
                        let k3i = self.k3[code3] as usize;
                        c3[k3i] += 1;
                        // frame of start position (pos - 2) == (frame + 1) % 3
                        f_m2 = if frame == 2 { 0 } else { frame + 1 };
                        fk3[f_m2][k3i] += 1;
                        let st = self.stop_lut[code3];
                        if st >= 0 {
                            let is_rev = if st >= 3 { 3 } else { 0 };
                            let st_type = (st as usize) - is_rev;
                            fs[f_m2 + is_rev][st_type] += 1;
                        }
                        if run >= 4 {
                            let code4 = rolling & 255;
                            c4[self.k4[code4] as usize] += 1;
                            if code4 == 0 || code4 == 85 || code4 == 170 || code4 == 255 {
                                homopol += 1;
                            }
                            if run >= 5 {
                                c5[self.k5[rolling] as usize] += 1;
                            }
                        }
                    }
                }
            } else {
                run = 0;
                rolling = 0;
            }
            frame += 1;
            if frame == 3 {
                frame = 0;
            }
        }
        let _ = f_m2;

        let lens_f = (len as f32).max(1.0);

        // 1) f_k3 [0..32]
        clr_into(&c3, 0.5, 1.0, &mut out[0..32]);
        // 2) f_k4 [32..168]
        clr_into(&c4, 0.5, 1.0, &mut out[32..168]);
        // 3) f_k5 [168..680]
        let gamma5 = lens_f / (lens_f + 1500.0);
        clr_into(&c5, 0.25, gamma5, &mut out[168..680]);

        // 4) f_karlin [680..690]
        let c1f = [c1[0] as f32, c1[1] as f32, c1[2] as f32, c1[3] as f32];
        let tot1 = (c1f[0] + c1f[1] + c1f[2] + c1f[3]).max(1.0);
        let at_half = ((c1f[0] + c1f[3]) * 0.5 / tot1).max(1e-4);
        let cg_half = ((c1f[1] + c1f[2]) * 0.5 / tot1).max(1e-4);
        let p_sym = [at_half, cg_half, cg_half, at_half];

        let mut c2f = [0.0f32; N_K2];
        let mut s2 = 0.0f32;
        for i in 0..N_K2 {
            c2f[i] = (c2[i] as f32) + 0.5;
            s2 += c2f[i];
        }
        let inv_s2 = 1.0 / s2.max(1.0);
        let mut ent2 = 0.0f32;
        for i in 0..N_K2 {
            let p2 = c2f[i] * inv_s2;
            let exp2 = self.k2_mult[i] * p_sym[self.k2_b1[i]] * p_sym[self.k2_b2[i]];
            out[680 + i] = (p2.max(1e-7) / exp2.max(1e-7)).ln();
            ent2 -= p2 * p2.max(1e-9).ln();
        }
        ent2 /= (N_K2 as f32).ln();

        // 5) f_comp [690..696]
        let gc = (c1f[1] + c1f[2]) / tot1;
        let gc_dev2 = (gc - 0.5) * (gc - 0.5);
        let gc_skew_abs = (c1f[2] - c1f[1]).abs() / (c1f[1] + c1f[2]).max(1.0);
        let at_skew_abs = (c1f[0] - c1f[3]).abs() / (c1f[0] + c1f[3]).max(1.0);
        let homopol_frac = (homopol as f32) / (lens_f - 3.0).max(1.0);
        out[690] = gc;
        out[691] = gc_dev2;
        out[692] = gc_skew_abs;
        out[693] = at_skew_abs;
        out[694] = ent2;
        out[695] = homopol_frac;

        // 6) f_codon [696..714]
        let s3_half = 3.0f32.sqrt() * 0.5;
        let inv_tot1 = 1.0 / tot1;
        let mut re_f = [0.0f32; 4];
        let mut im_f = [0.0f32; 4];
        let mut mag_f = [0.0f32; 4];
        for b in 0..4 {
            let f0 = fb[0][b] as f32;
            let f1 = fb[1][b] as f32;
            let f2 = fb[2][b] as f32;
            re_f[b] = (f0 - 0.5 * (f1 + f2)) * inv_tot1;
            im_f[b] = (-s3_half * (f1 - f2)) * inv_tot1;
            mag_f[b] = (re_f[b] * re_f[b] + im_f[b] * im_f[b] + 1e-12).sqrt();
        }
        let p3_at_sum = mag_f[0] + mag_f[3];
        let p3_at_diff = (mag_f[0] - mag_f[3]).abs();
        let p3_cg_sum = mag_f[1] + mag_f[2];
        let p3_cg_diff = (mag_f[1] - mag_f[2]).abs();
        let p3_tot_pow = mag_f[0] * mag_f[0] + mag_f[1] * mag_f[1] + mag_f[2] * mag_f[2] + mag_f[3] * mag_f[3];
        let coh_gc = re_f[2] * re_f[1] + im_f[2] * im_f[1];
        let coh_at = re_f[0] * re_f[3] + im_f[0] * im_f[3];
        let coh_gcat = (re_f[1] + re_f[2]) * (re_f[0] + re_f[3]) + (im_f[1] + im_f[2]) * (im_f[0] + im_f[3]);

        let mut pk3 = [[0.0f32; N_K3]; 3];
        let mut ent_f3 = [0.0f32; 3];
        for fr in 0..3 {
            let mut sf = 0.0f32;
            for k in 0..N_K3 { sf += (fk3[fr][k] as f32) + 0.25; }
            let inv_sf = 1.0 / sf.max(1.0);
            let mut ef = 0.0f32;
            for k in 0..N_K3 {
                let p = ((fk3[fr][k] as f32) + 0.25) * inv_sf;
                pk3[fr][k] = p;
                ef -= p * p.max(1e-9).ln();
            }
            ent_f3[fr] = ef;
        }
        let mut ent_bar = 0.0f32;
        for k in 0..N_K3 {
            let pb = (pk3[0][k] + pk3[1][k] + pk3[2][k]) * (1.0 / 3.0);
            ent_bar -= pb * pb.max(1e-9).ln();
        }
        let ent_mean = (ent_f3[0] + ent_f3[1] + ent_f3[2]) * (1.0 / 3.0);
        let jsd_f3 = (ent_bar - ent_mean).max(0.0);
        let ent_max = ent_f3[0].max(ent_f3[1]).max(ent_f3[2]);
        let ent_min = ent_f3[0].min(ent_f3[1]).min(ent_f3[2]);
        let ent_spread_f3 = ent_max - ent_min;

        let inv_cod = 1.0 / (lens_f / 3.0).max(1.0);
        let mut min_c11 = f32::INFINITY; let mut sum_c11 = 0.0f32;
        let mut min_c4 = f32::INFINITY;  let mut sum_c4 = 0.0f32;
        let mut min_c15 = f32::INFINITY; let mut sum_c15 = 0.0f32;
        for fr in 0..6 {
            let taa = (fs[fr][0] as f32) * inv_cod;
            let tag = (fs[fr][1] as f32) * inv_cod;
            let tga = (fs[fr][2] as f32) * inv_cod;
            let c11 = taa + tag + tga;
            let c4_ = taa + tag;
            let c15 = taa + tga;
            if c11 < min_c11 { min_c11 = c11; } sum_c11 += c11;
            if c4_ < min_c4 { min_c4 = c4_; }   sum_c4 += c4_;
            if c15 < min_c15 { min_c15 = c15; } sum_c15 += c15;
        }
        let mean_c11 = sum_c11 / 6.0;
        let mean_c4 = sum_c4 / 6.0;
        let mean_c15 = sum_c15 / 6.0;
        let code4_gain = (min_c11 - min_c4).max(0.0) / (min_c11 + 0.005).max(0.005);
        let frame_contrast = (mean_c11 - min_c11) / (mean_c11 + 0.005).max(0.005);

        out[696] = p3_at_sum;
        out[697] = p3_at_diff;
        out[698] = p3_cg_sum;
        out[699] = p3_cg_diff;
        out[700] = p3_tot_pow;
        out[701] = coh_gc;
        out[702] = coh_at;
        out[703] = coh_gcat;
        out[704] = jsd_f3;
        out[705] = ent_spread_f3;
        out[706] = min_c11;
        out[707] = mean_c11;
        out[708] = min_c4;
        out[709] = mean_c4;
        out[710] = min_c15;
        out[711] = mean_c15;
        out[712] = code4_gain;
        out[713] = frame_contrast;

        // 7) f_len [714..717]
        out[714] = (lens_f.max(50.0) / 1000.0).log10();
        out[715] = lens_f / (lens_f + 500.0);
        out[716] = lens_f / (lens_f + 2000.0);

        gc
    }

    /// Parallel extraction of raw [n x 717] features and gc [n] for a slice of sequence byte slices.
    pub fn extract_batch_slices(
        &self,
        seqs: &[&[u8]],
        threads: usize,
    ) -> (Vec<f32>, Vec<f32>) {
        let n = seqs.len();
        let mut feats = vec![0.0f32; n * FEAT_DIM];
        let mut gcs = vec![0.0f32; n];
        if n == 0 {
            return (feats, gcs);
        }
        let nt = threads.max(1).min(n);
        let chunk = (n + nt - 1) / nt;
        thread::scope(|s| {
            let mut f_rem = feats.as_mut_slice();
            let mut g_rem = gcs.as_mut_slice();
            for ti in 0..nt {
                let s0 = ti * chunk;
                if s0 >= n { break; }
                let s1 = (s0 + chunk).min(n);
                let cnt = s1 - s0;
                let (f_chunk, f_rest) = f_rem.split_at_mut(cnt * FEAT_DIM);
                let (g_chunk, g_rest) = g_rem.split_at_mut(cnt);
                f_rem = f_rest;
                g_rem = g_rest;
                let seq_chunk = &seqs[s0..s1];
                s.spawn(move || {
                    for (i, sq) in seq_chunk.iter().enumerate() {
                        g_chunk[i] = self.extract_one(sq, &mut f_chunk[i * FEAT_DIM..(i + 1) * FEAT_DIM]);
                    }
                });
            }
        });
        (feats, gcs)
    }

    /// Parallel extraction + immediate standardization (for streaming inference chunks, zero extra RAM!).
    pub fn extract_and_scale_slices(
        &self,
        seqs: &[&[u8]],
        scaler: &FeatureScaler,
        out: &mut [f32],
        threads: usize,
    ) {
        let n = seqs.len();
        if n == 0 {
            return;
        }
        let nt = threads.max(1).min(n);
        let chunk = (n + nt - 1) / nt;
        thread::scope(|s| {
            let mut o_rem = out;
            for ti in 0..nt {
                let s0 = ti * chunk;
                if s0 >= n { break; }
                let s1 = (s0 + chunk).min(n);
                let cnt = s1 - s0;
                let (o_chunk, o_rest) = o_rem.split_at_mut(cnt * FEAT_DIM);
                o_rem = o_rest;
                let seq_chunk = &seqs[s0..s1];
                s.spawn(move || {
                    for (i, sq) in seq_chunk.iter().enumerate() {
                        let row = &mut o_chunk[i * FEAT_DIM..(i + 1) * FEAT_DIM];
                        self.extract_one(sq, row);
                        for d in 0..FEAT_DIM {
                            row[d] = ((row[d] - scaler.mean[d]) * scaler.inv_std[d]).clamp(-8.0, 8.0);
                        }
                    }
                });
            }
        });
    }
}

#[inline]
fn clr_into(counts: &[u32], alpha: f32, scale: f32, out: &mut [f32]) {
    let k = counts.len();
    let mut sum = 0.0f32;
    for &c in counts {
        sum += (c as f32) + alpha;
    }
    let inv_sum = 1.0 / sum.max(1e-8);
    let mut lsum = 0.0f32;
    for i in 0..k {
        let lx = (((counts[i] as f32) + alpha) * inv_sum).max(1e-9).ln();
        out[i] = lx;
        lsum += lx;
    }
    let mean = lsum / (k as f32);
    if scale == 1.0 {
        for v in out.iter_mut() {
            *v -= mean;
        }
    } else {
        for v in out.iter_mut() {
            *v = (*v - mean) * scale;
        }
    }
}

pub struct FeatureScaler {
    pub mean: [f32; FEAT_DIM],
    pub inv_std: [f32; FEAT_DIM],
}

impl FeatureScaler {
    pub fn fit(raw_feats: &[f32], lengths: &[i32]) -> Self {
        let n = lengths.len();
        let long_cnt = lengths.iter().filter(|&&l| l >= 1000).count();
        let downweight_short = long_cnt >= 64;
        let mut w = vec![0.0f64; n];
        let mut wsum = 0.0f64;
        for i in 0..n {
            let mut wi = (lengths[i] as f64).clamp(200.0, 20000.0);
            if downweight_short && lengths[i] < 1000 {
                wi *= 0.05;
            }
            w[i] = wi;
            wsum += wi;
        }
        let inv_ws = 1.0 / wsum.max(1e-12);
        for wi in &mut w {
            *wi *= inv_ws;
        }

        let mut mean_d = [0.0f64; FEAT_DIM];
        for i in 0..n {
            let wi = w[i];
            let row = &raw_feats[i * FEAT_DIM..(i + 1) * FEAT_DIM];
            for d in 0..FEAT_DIM {
                mean_d[d] += (row[d] as f64) * wi;
            }
        }
        let mut var_d = [0.0f64; FEAT_DIM];
        for i in 0..n {
            let wi = w[i];
            let row = &raw_feats[i * FEAT_DIM..(i + 1) * FEAT_DIM];
            for d in 0..FEAT_DIM {
                let diff = (row[d] as f64) - mean_d[d];
                var_d[d] += diff * diff * wi;
            }
        }
        let mut mean = [0.0f32; FEAT_DIM];
        let mut inv_std = [1.0f32; FEAT_DIM];
        for d in 0..FEAT_DIM {
            mean[d] = mean_d[d] as f32;
            inv_std[d] = 1.0 / (var_d[d].max(1e-6).sqrt() as f32);
        }
        Self { mean, inv_std }
    }

    pub fn apply_inplace(&self, feats: &mut [f32], threads: usize) {
        let n = feats.len() / FEAT_DIM;
        if n == 0 { return; }
        let nt = threads.max(1).min(n);
        let chunk = (n + nt - 1) / nt;
        thread::scope(|s| {
            let mut rem = feats;
            for ti in 0..nt {
                let s0 = ti * chunk;
                if s0 >= n { break; }
                let s1 = (s0 + chunk).min(n);
                let (blk, rest) = rem.split_at_mut((s1 - s0) * FEAT_DIM);
                rem = rest;
                s.spawn(move || {
                    for row in blk.chunks_exact_mut(FEAT_DIM) {
                        for d in 0..FEAT_DIM {
                            row[d] = ((row[d] - self.mean[d]) * self.inv_std[d]).clamp(-8.0, 8.0);
                        }
                    }
                });
            }
        });
    }
}
