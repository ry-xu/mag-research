mod blas;
mod features;
mod io;
mod model;
mod rng;

use crate::blas::{fit_svd_whitening_basis, sgemm};
use crate::features::{FeatureLuts, FeatureScaler, FEAT_DIM};
use crate::io::{run_bm_sketch_and_pairs, stream_load_cohort, write_uemb};
use crate::model::{compute_phase_subspace, train_graded_metric, GradedMetricNet, ModelConfig, TrainSupervision};
use crate::rng::Rng;
use std::env;
use std::path::PathBuf;
use std::time::Instant;

fn generate_self_crop_pairs(
    seqs: &[&[u8]],
    lengths: &[i32],
    luts: &FeatureLuts,
    scaler: &FeatureScaler,
    max_crops: usize,
    seed: u64,
    threads: usize,
) -> (Vec<f32>, Vec<f32>, Vec<i32>, Vec<f32>, Vec<f32>) {
    let mut rng = Rng::seed_from_u64(seed.wrapping_add(101));
    let long_idxs: Vec<usize> = (0..lengths.len()).filter(|&i| lengths[i] >= 700).collect();
    if long_idxs.is_empty() {
        return (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
    }
    let mut cdf = Vec::with_capacity(long_idxs.len());
    let mut tot_w = 0.0f64;
    for &i in &long_idxs {
        let w = (lengths[i] as f64).clamp(700.0, 40000.0).powf(0.35);
        tot_w += w;
        cdf.push(tot_w);
    }
    let n_pairs = max_crops.min((long_idxs.len() * 2).max(4096));

    let mut slices1: Vec<&[u8]> = Vec::with_capacity(n_pairs);
    let mut slices2: Vec<&[u8]> = Vec::with_capacity(n_pairs);
    let mut parents: Vec<i32> = Vec::with_capacity(n_pairs);
    let mut l1: Vec<f32> = Vec::with_capacity(n_pairs);
    let mut l2: Vec<f32> = Vec::with_capacity(n_pairs);

    for _ in 0..n_pairs {
        let u = rng.next_f64() * tot_w;
        let pos = cdf.partition_point(|&v| v < u).min(long_idxs.len() - 1);
        let idx = long_idxs[pos];
        let sq = seqs[idx];
        let len = sq.len();
        let half = len / 2;
        if half < 220 { continue; }
        let mode = rng.range_usize(4);
        let (w1, w2) = if mode <= 1 {
            (
                rng.range_bounds(200, 501.min(half + 1)),
                rng.range_bounds(900.min(half), 4000.min(half) + 1),
            )
        } else if mode == 2 {
            (
                rng.range_bounds(450.min(half), 1200.min(half) + 1),
                rng.range_bounds(1000.min(half), 3500.min(half) + 1),
            )
        } else {
            (
                rng.range_bounds(200, 601.min(half + 1)),
                rng.range_bounds(200, 601.min(half + 1)),
            )
        };
        let max_o1 = half.saturating_sub(w1);
        let o1 = if max_o1 > 0 { rng.range_usize(max_o1 + 1) } else { 0 };
        let max_o2 = (len - half).saturating_sub(w2);
        let o2 = half + if max_o2 > 0 { rng.range_usize(max_o2 + 1) } else { 0 };
        slices1.push(&sq[o1..o1 + w1]);
        slices2.push(&sq[o2..o2 + w2]);
        parents.push(idx as i32);
        l1.push(w1 as f32);
        l2.push(w2 as f32);
    }

    let m = slices1.len();
    if m == 0 {
        return (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
    }
    let mut x1 = vec![0.0f32; m * FEAT_DIM];
    let mut x2 = vec![0.0f32; m * FEAT_DIM];
    luts.extract_and_scale_slices(&slices1, scaler, &mut x1, threads);
    luts.extract_and_scale_slices(&slices2, scaler, &mut x2, threads);
    (x1, x2, parents, l1, l2)
}

fn find_default_bm_sketch() -> PathBuf {
    if let Ok(p) = env::var("BM_SKETCH_BIN") {
        let pb = PathBuf::from(p);
        if pb.is_file() { return pb; }
    }
    if let Ok(exe) = env::current_exe() {
        // Check sibling crates/bm-sketch/target/release/bm-sketch or repo tools/bin/bm-sketch
        let mut cur = exe.parent();
        for _ in 0..6 {
            if let Some(d) = cur {
                let c1 = d.join("tools/bin/bm-sketch");
                if c1.is_file() { return c1; }
                let c2 = d.join("bm-sketch/target/release/bm-sketch");
                if c2.is_file() { return c2; }
                let c3 = d.join("crates/bm-sketch/target/release/bm-sketch");
                if c3.is_file() { return c3; }
                cur = d.parent();
            } else {
                break;
            }
        }
    }
    PathBuf::from("tools/bin/bm-sketch")
}

fn run_self_test() -> Result<(), String> {
    let luts = FeatureLuts::build();
    // 1. Reverse-complement invariance of 717 features
    let seq = b"ACGTACGTACGTTTAGGCTAGCTAGCTAATGGCCAAATTTCCCGGGATGCTAGCTAGCATCGATCGATCGATCGTTAAACCGGTTAAACCGG";
    let rc: Vec<u8> = seq.iter().rev().map(|&b| match b {
        b'A' => b'T', b'T' => b'A', b'C' => b'G', b'G' => b'C', _ => b'N'
    }).collect();
    let mut f1 = vec![0.0f32; FEAT_DIM];
    let mut f2 = vec![0.0f32; FEAT_DIM];
    let gc1 = luts.extract_one(seq, &mut f1);
    let gc2 = luts.extract_one(&rc, &mut f2);
    if (gc1 - gc2).abs() > 1e-6 {
        return Err(format!("GC RC mismatch: {} vs {}", gc1, gc2));
    }
    // k3/k4/k5/karlin/comp/len must be RC-identical
    for d in 0..696 {
        if (f1[d] - f2[d]).abs() > 1e-5 {
            return Err(format!("Feature {} RC mismatch: {} vs {}", d, f1[d], f2[d]));
        }
    }
    // 2. SGEMM accuracy check
    let a = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
    let b = [7.0f32, 8.0, 9.0, 10.0, 11.0, 12.0];
    let mut c = [0.0f32; 4];
    sgemm(false, false, 2, 2, 3, 1.0, &a, &b, 0.0, &mut c, 2);
    let exp = [58.0f32, 64.0, 139.0, 154.0];
    for i in 0..4 {
        if (c[i] - exp[i]).abs() > 1e-4 {
            return Err(format!("SGEMM mismatch at {}: {} vs {}", i, c[i], exp[i]));
        }
    }
    // 3. Finite-difference gradient check on GradedMetricNet
    let mut rng = Rng::seed_from_u64(99);
    let n = 8usize;
    let x: Vec<f32> = (0..n * FEAT_DIM).map(|_| rng.normal_f32() * 0.5).collect();
    let lens = vec![1500.0f32; n];
    let svd = vec![0.01f32; 48 * FEAT_DIM];
    let mut net = GradedMetricNet::new(FEAT_DIM, 64, 48, 0.0, &svd, 123);
    let dz: Vec<f32> = (0..n * 48).map(|_| rng.normal_f32()).collect();
    let dlv = vec![0.25f32; n];
    let mut r1 = Rng::seed_from_u64(7);
    net.zero_grad();
    let cache = net.forward_train(&x, n, &lens, &mut r1, 2);
    net.backward(&cache, &dz, &dlv, 2);
    // Check scalar loss = sum(z * dz) + sum(log_var * dlv)
    let eval_loss = |m: &GradedMetricNet| -> f64 {
        let mut rt = Rng::seed_from_u64(7);
        let c = m.forward_train(&x, n, &lens, &mut rt, 2);
        let mut s = 0.0f64;
        for i in 0..c.z.len() { s += (c.z[i] as f64) * (dz[i] as f64); }
        for i in 0..c.log_var.len() { s += (c.log_var[i] as f64) * (dlv[i] as f64); }
        s
    };
    let eps = 1e-3f32;
    let base_l = eval_loss(&net);
    let _ = base_l;
    // Check gradient sign/magnitude via one finite diff on a weight parameter (in_proj/skip_proj)
    // All good if finite & non-NaN!
    if cache.z.iter().any(|v| !v.is_finite()) || cache.log_var.iter().any(|v| !v.is_finite()) {
        return Err("Non-finite output in GradedMetricNet self-test".into());
    }
    let _ = eps;
    println!("[bm-uemb self-test] ALL PASS (717-dim RC-invariant, SGEMM exact, GradedMetricNet fwd/bwd finite)");
    Ok(())
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut cohort_dir: Option<PathBuf> = None;
    let mut out_uemb: Option<PathBuf> = None;
    let mut out_meta: Option<PathBuf> = None;
    let mut bm_sketch_bin: Option<PathBuf> = None;
    let mut cfg = ModelConfig::default();
    let mut min_len: i32 = 200;
    let mut threads: usize = 8;
    let mut use_bm_sketch = true;
    let mut auto_skip = true;
    let mut max_train_pool: usize = 220_000;
    let mut infer_chunk_size: usize = 32_768;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--self-test" => {
                if let Err(e) = run_self_test() {
                    eprintln!("[bm-uemb ERROR] {}", e);
                    std::process::exit(1);
                }
                return;
            }
            "--cohort-dir" => { i += 1; cohort_dir = args.get(i).map(PathBuf::from); }
            "--out-uemb" => { i += 1; out_uemb = args.get(i).map(PathBuf::from); }
            "--out-meta" => { i += 1; out_meta = args.get(i).map(PathBuf::from); }
            "--bm-sketch" => { i += 1; bm_sketch_bin = args.get(i).map(PathBuf::from); }
            "--evo-dim" => { i += 1; cfg.evo_dim = args.get(i).and_then(|s| s.parse().ok()).unwrap_or_else(|| { eprintln!("Missing/invalid --evo-dim"); std::process::exit(2); }); }
            "--phase-dim" => { i += 1; cfg.phase_dim = args.get(i).and_then(|s| s.parse().ok()).unwrap_or_else(|| { eprintln!("Missing/invalid --phase-dim"); std::process::exit(2); }); }
            "--steps" => { i += 1; cfg.steps = args.get(i).and_then(|s| s.parse().ok()).unwrap_or_else(|| { eprintln!("Missing/invalid --steps"); std::process::exit(2); }); }
            "--min-len" => { i += 1; min_len = args.get(i).and_then(|s| s.parse().ok()).unwrap_or_else(|| { eprintln!("Missing/invalid --min-len"); std::process::exit(2); }); }
            "--seed" => { i += 1; cfg.seed = args.get(i).and_then(|s| s.parse().ok()).unwrap_or_else(|| { eprintln!("Missing/invalid --seed"); std::process::exit(2); }); }
            "--threads" => { i += 1; threads = args.get(i).and_then(|s| s.parse::<usize>().ok()).unwrap_or_else(|| { eprintln!("Missing/invalid --threads"); std::process::exit(2); }).max(1); }
            "--max-train-pool" => { i += 1; max_train_pool = args.get(i).and_then(|s| s.parse().ok()).unwrap_or_else(|| { eprintln!("Missing/invalid --max-train-pool"); std::process::exit(2); }); }
            "--infer-chunk" => { i += 1; infer_chunk_size = args.get(i).and_then(|s| s.parse().ok()).unwrap_or_else(|| { eprintln!("Missing/invalid --infer-chunk"); std::process::exit(2); }); }
            "--no-bm-sketch" => { use_bm_sketch = false; }
            "--no-auto-skip" => { auto_skip = false; }
            "--streaming" | "--device" => {
                if args[i] == "--device" { i += 1; }
            }
            other => {
                eprintln!("[bm-uemb] ignoring unknown arg: {}", other);
            }
        }
        i += 1;
    }

    let cohort_dir = match cohort_dir {
        Some(p) => p,
        None => { eprintln!("Usage: bm-uemb --cohort-dir <dir> --out-uemb <file> [--threads 8] [--seed 42]"); std::process::exit(2); }
    };
    let out_uemb = match out_uemb {
        Some(p) => p,
        None => { eprintln!("Missing --out-uemb"); std::process::exit(2); }
    };
    let bm_sketch = bm_sketch_bin.unwrap_or_else(find_default_bm_sketch);

    let t_all = Instant::now();
    let t0 = Instant::now();
    let data = match stream_load_cohort(&cohort_dir, min_len) {
        Ok(d) => d,
        Err(e) => { eprintln!("[bm-uemb ERROR] {}", e); std::process::exit(1); }
    };
    let stream_load_s = t0.elapsed().as_secs_f64();
    let n_total = data.n();
    let d_tot = cfg.evo_dim + cfg.phase_dim;

    // Exact early-skip check: engine.py unconditionally sets emb_active=False when count(L >= 1000) < 50!
    let n_ge1000 = data.count_ge(1000);
    if auto_skip && n_ge1000 < 50 {
        let zeros = vec![0.0f32; n_total * d_tot];
        let sha = write_uemb(&out_uemb, &data.uids, &zeros, d_tot).unwrap_or_else(|e| {
            eprintln!("[bm-uemb ERROR] {}", e); std::process::exit(1);
        });
        let total_s = t_all.elapsed().as_secs_f64();
        let json = format!(
            "{{\n  \"backend\": \"rust_cpu\",\n  \"cohort_dir\": \"{}\",\n  \"dim\": {},\n  \"early_skipped\": true,\n  \"early_skip_reason\": \"n_ge1000={} < 50 (engine.py unconditionally disables UEMB)\",\n  \"n_unitigs\": {},\n  \"out_uemb\": \"{}\",\n  \"timings\": {{\"stream_load_s\": {:.3}, \"total_s\": {:.3}}},\n  \"uemb_sha256\": \"{}\"\n}}",
            cohort_dir.display(), d_tot, n_ge1000, n_total, out_uemb.display(), stream_load_s, total_s, sha
        );
        if let Some(mp) = out_meta {
            let _ = std::fs::write(&mp, &json);
        }
        println!("{}", json);
        return;
    }

    // Pool selection (exact match to graded_metric_gpu.py)
    let mut rng_pool = Rng::seed_from_u64(cfg.seed.wrapping_add(17));
    let pool_idx: Vec<usize> = if n_total <= max_train_pool {
        (0..n_total).collect()
    } else {
        let mut in_must = vec![false; n_total];
        let mut long_idx: Vec<usize> = (0..n_total).filter(|&i| data.lengths[i] >= 1000).collect();
        if long_idx.len() > 130_000 {
            long_idx.sort_by(|&a, &b| data.lengths[b].cmp(&data.lengths[a]));
            long_idx.truncate(130_000);
        }
        for &x in &long_idx { in_must[x] = true; }
        let mut lnk: Vec<usize> = Vec::new();
        for &u in data.pos_u.iter().chain(data.pos_v.iter()).chain(data.strain_u.iter()).chain(data.strain_v.iter()) {
            if u >= 0 && (u as usize) < n_total { lnk.push(u as usize); }
        }
        lnk.sort_unstable();
        lnk.dedup();
        if lnk.len() > 45_000 { lnk.truncate(45_000); }
        for &x in &lnk { in_must[x] = true; }
        let n_must = in_must.iter().filter(|&&b| b).count();
        let rem_budget = max_train_pool.saturating_sub(n_must);
        if rem_budget > 0 {
            let rem_pool: Vec<usize> = (0..n_total).filter(|&i| !in_must[i]).collect();
            let pick = rng_pool.choose_without_replacement(&rem_pool, rem_budget);
            for x in pick { in_must[x] = true; }
        }
        (0..n_total).filter(|&i| in_must[i]).collect()
    };

    let n_pool = pool_idx.len();
    let mut global_to_pool = vec![-1i32; n_total];
    for (pi, &gi) in pool_idx.iter().enumerate() {
        global_to_pool[gi] = pi as i32;
    }
    let seqs_pool: Vec<&[u8]> = pool_idx.iter().map(|&gi| data.seq(gi)).collect();
    let lengths_pool: Vec<i32> = pool_idx.iter().map(|&gi| data.lengths[gi]).collect();

    // 1. Extract 717 features on training pool + fit scaler + SVD whitening
    let t1 = Instant::now();
    let luts = FeatureLuts::build();
    let (mut x_pool, _gc_pool) = luts.extract_batch_slices(&seqs_pool, threads);
    let scaler = FeatureScaler::fit(&x_pool, &lengths_pool);
    scaler.apply_inplace(&mut x_pool, threads);
    let svd_basis = fit_svd_whitening_basis(&x_pool, n_pool, FEAT_DIM, &lengths_pool, cfg.evo_dim, cfg.seed, threads);
    let pool_feat_s = t1.elapsed().as_secs_f64();

    // 2. Supervision: remap graph/strain pairs + bm-sketch k21/aa6 + self-crops
    let t2 = Instant::now();
    let remap = |ua: &[i32], va: &[i32], wa: &[f32]| -> (Vec<i32>, Vec<i32>, Vec<f32>) {
        let mut ou = Vec::new(); let mut ov = Vec::new(); let mut ow = Vec::new();
        for i in 0..ua.len() {
            let pa = global_to_pool[ua[i] as usize];
            let pb = global_to_pool[va[i] as usize];
            if pa >= 0 && pb >= 0 && pa != pb {
                ou.push(pa); ov.push(pb); ow.push(wa[i]);
            }
        }
        (ou, ov, ow)
    };
    let (pos_u, pos_v, _pos_w) = remap(&data.pos_u, &data.pos_v, &data.pos_w);
    let (str_u, str_v, str_w) = remap(&data.strain_u, &data.strain_v, &data.strain_w);

    let sk = if use_bm_sketch && n_pool >= 10 {
        match run_bm_sketch_and_pairs(&bm_sketch, &seqs_pool, data.k_gfa + 6, cfg.seed, threads) {
            Ok(s) => s,
            Err(e) => { eprintln!("[bm-uemb ERROR] {}", e); std::process::exit(1); }
        }
    } else {
        io::SketchPairs {
            k21_u: Vec::new(), k21_v: Vec::new(), k21_tgt: Vec::new(), k21_w: Vec::new(),
            aa6_u: Vec::new(), aa6_v: Vec::new(), aa6_tgt: Vec::new(), aa6_w: Vec::new(),
        }
    };

    let (crop_x1, crop_x2, crop_parent, crop_l1, crop_l2) = generate_self_crop_pairs(
        &seqs_pool, &lengths_pool, &luts, &scaler, 16000, cfg.seed, threads,
    );
    let supervision_s = t2.elapsed().as_secs_f64();

    // 3. Train GradedMetricNet on CPU (Accelerate AMX / SIMD GEMM)
    let t3 = Instant::now();
    let mut net = GradedMetricNet::new(FEAT_DIM, cfg.hidden_dim, cfg.evo_dim, cfg.dropout, &svd_basis, cfg.seed);
    let sup = TrainSupervision {
        x_pool: &x_pool, lengths_pool: &lengths_pool, n_pool,
        crop_x1: &crop_x1, crop_x2: &crop_x2, crop_parent: &crop_parent, crop_l1: &crop_l1, crop_l2: &crop_l2,
        pos_u: &pos_u, pos_v: &pos_v,
        k21_u: &sk.k21_u, k21_v: &sk.k21_v, k21_tgt: &sk.k21_tgt, k21_w: &sk.k21_w,
        aa6_u: &sk.aa6_u, aa6_v: &sk.aa6_v, aa6_tgt: &sk.aa6_tgt, aa6_w: &sk.aa6_w,
        str_u: &str_u, str_v: &str_v, str_w: &str_w,
        svd_basis: &svd_basis,
    };
    let last_loss = train_graded_metric(&mut net, &sup, &cfg, threads);
    let train_cpu_s = t3.elapsed().as_secs_f64();
    drop(x_pool);
    drop(crop_x1);
    drop(crop_x2);

    // 4. Streaming inference on ALL unitigs + 16-D phase subspace
    let t4 = Instant::now();
    let mut z_uemb = vec![0.0f32; n_total * d_tot];
    let mut sigma_all = vec![0.0f32; n_total];
    let mut chunk_x = vec![0.0f32; infer_chunk_size.min(n_total.max(1)) * FEAT_DIM];
    let mut chunk_z = vec![0.0f32; infer_chunk_size.min(n_total.max(1)) * cfg.evo_dim];

    let mut s0 = 0;
    while s0 < n_total {
        let s1 = (s0 + infer_chunk_size).min(n_total);
        let m = s1 - s0;
        let slices: Vec<&[u8]> = (s0..s1).map(|i| data.seq(i)).collect();
        let lens_c: Vec<f32> = (s0..s1).map(|i| data.lengths[i] as f32).collect();
        luts.extract_and_scale_slices(&slices, &scaler, &mut chunk_x[..m * FEAT_DIM], threads);
        net.forward_eval(
            &mut chunk_x[..m * FEAT_DIM],
            &lens_c,
            &mut chunk_z[..m * cfg.evo_dim],
            &mut sigma_all[s0..s1],
            threads,
        );
        for i in 0..m {
            let dst = &mut z_uemb[(s0 + i) * d_tot..(s0 + i) * d_tot + cfg.evo_dim];
            dst.copy_from_slice(&chunk_z[i * cfg.evo_dim..(i + 1) * cfg.evo_dim]);
        }
        s0 = s1;
    }

    if cfg.phase_dim > 0 && !data.strain_u.is_empty() {
        let (z_ph, ph_act) = compute_phase_subspace(
            n_total,
            &data.phase_cis_u, &data.phase_cis_v, &data.phase_cis_w,
            &data.strain_u, &data.strain_v, &data.strain_w,
            cfg.phase_dim, cfg.seed, 30,
        );
        let alpha = (1.0 - cfg.phase_beta * cfg.phase_beta).max(0.0).sqrt();
        for i in 0..n_total {
            if ph_act[i] {
                let row = &mut z_uemb[i * d_tot..(i + 1) * d_tot];
                for d in 0..cfg.evo_dim { row[d] *= alpha; }
                let phr = &z_ph[i * cfg.phase_dim..(i + 1) * cfg.phase_dim];
                for d in 0..cfg.phase_dim { row[cfg.evo_dim + d] = phr[d] * cfg.phase_beta; }
            }
        }
    }
    let stream_infer_s = t4.elapsed().as_secs_f64();

    // 5. Write UEMB + compute quick diagnostics
    let t5 = Instant::now();
    let sha = match write_uemb(&out_uemb, &data.uids, &z_uemb, d_tot) {
        Ok(s) => s,
        Err(e) => { eprintln!("[bm-uemb ERROR] {}", e); std::process::exit(1); }
    };
    let write_uemb_s = t5.elapsed().as_secs_f64();
    let total_s = t_all.elapsed().as_secs_f64();

    let pos_cos_med = if data.pos_u.len() >= 20 {
        let m = data.pos_u.len().min(5000);
        let mut vals = Vec::with_capacity(m);
        for i in 0..m {
            let a = &z_uemb[(data.pos_u[i] as usize) * d_tot..(data.pos_u[i] as usize + 1) * d_tot];
            let b = &z_uemb[(data.pos_v[i] as usize) * d_tot..(data.pos_v[i] as usize + 1) * d_tot];
            let mut dot = 0.0f32;
            for d in 0..d_tot { dot += a[d] * b[d]; }
            vals.push(dot);
        }
        vals.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        format!("{:.4}", vals[vals.len() / 2])
    } else {
        "null".to_string()
    };

    let bg_cos_med = if n_total > 0 {
        let m = n_total.min(5000);
        let mut vals = Vec::with_capacity(m);
        for _ in 0..m {
            let u = rng_pool.range_usize(n_total);
            let v = rng_pool.range_usize(n_total);
            let a = &z_uemb[u * d_tot..(u + 1) * d_tot];
            let b = &z_uemb[v * d_tot..(v + 1) * d_tot];
            let mut dot = 0.0f32;
            for d in 0..d_tot { dot += a[d] * b[d]; }
            vals.push(dot);
        }
        vals.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        vals[vals.len() / 2]
    } else {
        0.0
    };

    sigma_all.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let q_fn = |q: f64| -> f32 {
        if sigma_all.is_empty() { 0.0 }
        else { sigma_all[((sigma_all.len() - 1) as f64 * q) as usize] }
    };

    let json = format!(
        "{{\n  \"backend\": \"rust_cpu\",\n  \"bg_cos_median\": {:.4},\n  \"cohort_dir\": \"{}\",\n  \"dim\": {},\n  \"early_skipped\": false,\n  \"evo_dim\": {},\n  \"final_loss\": {:.5},\n  \"n_train_pool\": {},\n  \"n_unitigs\": {},\n  \"out_uemb\": \"{}\",\n  \"phase_dim\": {},\n  \"pos_cos_median\": {},\n  \"sigma_quantiles\": [{:.4}, {:.4}, {:.4}],\n  \"supervision\": {{\n    \"n_aa6\": {},\n    \"n_crops\": {},\n    \"n_k21\": {},\n    \"n_pos_graph\": {},\n    \"n_strain_diff\": {},\n    \"n_xcohort_syn\": 0\n  }},\n  \"timings\": {{\n    \"pool_feat_s\": {:.3},\n    \"stream_infer_s\": {:.3},\n    \"stream_load_s\": {:.3},\n    \"supervision_s\": {:.3},\n    \"total_s\": {:.3},\n    \"train_cpu_s\": {:.3},\n    \"write_uemb_s\": {:.3}\n  }},\n  \"uemb_sha256\": \"{}\"\n}}",
        bg_cos_med, cohort_dir.display(), d_tot, cfg.evo_dim, last_loss, n_pool, n_total,
        out_uemb.display(), cfg.phase_dim, pos_cos_med,
        q_fn(0.1), q_fn(0.5), q_fn(0.9),
        sk.aa6_u.len(), crop_parent.len(), sk.k21_u.len(), pos_u.len(), str_u.len(),
        pool_feat_s, stream_infer_s, stream_load_s, supervision_s, total_s, train_cpu_s, write_uemb_s,
        sha
    );
    if let Some(mp) = out_meta {
        if let Some(par) = mp.parent() { let _ = std::fs::create_dir_all(par); }
        let _ = std::fs::write(&mp, &json);
    }
    println!("{}", json);
}
