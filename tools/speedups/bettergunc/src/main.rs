//! `bettergunc` — Clean-Sheet Pure-Rust `<450 MB` RAM Prokaryotic Chimerism & Strain-Stack Detector.
//!
//! Subcommands:
//!   1. `bettergunc build-db --dmnd <gunc.dmnd> --diamond-bin <diamond> --tax-tsv <pg2.1.tsv>
//!                           --gtdb-markers <markers_dir> --out <bettergunc.db> --threads <T>`
//!   2. `bettergunc run -d <input_dir> [-e .fa] -r <bettergunc.db> -o <out_dir> -t <T> [--calib <calib.json>]`

mod breakpoint;
mod common;
mod db;
mod orf;
mod scg;
mod scorer;

use db::{build_database, MappedDb};
use scorer::{score_single_bin, BinScoreRow, CalibConfig};
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::Instant;

fn fmt_f64_2(v: f64) -> String {
    if v.is_nan() {
        "nan".to_string()
    } else {
        format!("{:.2}", v)
    }
}

fn fmt_f64_4(v: f64) -> String {
    if v.is_nan() {
        "nan".to_string()
    } else {
        format!("{:.4}", v)
    }
}

fn run_build_db(args: &[String]) -> Result<(), String> {
    let mut dmnd = PathBuf::new();
    let mut diamond_bin = PathBuf::from("/opt/homebrew/bin/diamond");
    let mut tax_tsv = PathBuf::new();
    let mut gtdb_markers = PathBuf::new();
    let mut out_db = PathBuf::new();
    let mut threads = 16usize;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--dmnd" => { i += 1; dmnd = PathBuf::from(&args[i]); }
            "--diamond-bin" => { i += 1; diamond_bin = PathBuf::from(&args[i]); }
            "--tax-tsv" => { i += 1; tax_tsv = PathBuf::from(&args[i]); }
            "--gtdb-markers" => { i += 1; gtdb_markers = PathBuf::from(&args[i]); }
            "--out" => { i += 1; out_db = PathBuf::from(&args[i]); }
            "-t" | "--threads" => { i += 1; threads = args[i].parse().unwrap_or(16); }
            other => return Err(format!("Unknown build-db arg: {}", other)),
        }
        i += 1;
    }

    build_database(&dmnd, &diamond_bin, &tax_tsv, &gtdb_markers, &out_db, threads)
}

fn run_predict(args: &[String]) -> Result<(), String> {
    let t_total_0 = Instant::now();
    let mut input_dir = PathBuf::new();
    let mut suffix = ".fa".to_string();
    let mut db_path = PathBuf::new();
    let mut out_dir = PathBuf::new();
    let mut threads = 8usize;
    let mut calib_path: Option<PathBuf> = None;
    let mut emit_clades_path: Option<PathBuf> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-d" | "--input_dir" | "--input-dir" => { i += 1; input_dir = PathBuf::from(&args[i]); }
            "-e" | "--file_suffix" | "--file-suffix" => { i += 1; suffix = args[i].clone(); }
            "-r" | "--db_file" | "--db" => { i += 1; db_path = PathBuf::from(&args[i]); }
            "-o" | "--out_dir" | "--out-dir" => { i += 1; out_dir = PathBuf::from(&args[i]); }
            "-t" | "--threads" => { i += 1; threads = args[i].parse().unwrap_or(8); }
            "--calib" => { i += 1; calib_path = Some(PathBuf::from(&args[i])); }
            "--emit-active-clades" => { i += 1; emit_clades_path = Some(PathBuf::from(&args[i])); }
            other => return Err(format!("Unknown run arg: {}", other)),
        }
        i += 1;
    }

    fs::create_dir_all(&out_dir).map_err(|e| format!("mkdir {:?}: {}", out_dir, e))?;

    let cfg = if let Some(ref cp) = calib_path {
        CalibConfig::from_json_file(cp)?
    } else {
        CalibConfig::default()
    };

    let t_db_0 = Instant::now();
    let db = MappedDb::open(&db_path)?;
    let db_load_s = t_db_0.elapsed().as_secs_f64();

    // Collect input FASTA files and sort LPT (largest file first for optimal dynamic work-stealing)
    let mut bins: Vec<(PathBuf, String, u64)> = Vec::new();
    for ent in fs::read_dir(&input_dir).map_err(|e| format!("readdir {:?}: {}", input_dir, e))? {
        let ent = ent.map_err(|e| e.to_string())?;
        let p = ent.path();
        let fname = ent.file_name().to_string_lossy().into_owned();
        if fname.ends_with(&suffix) {
            let gname = fname[..fname.len() - suffix.len()].to_string();
            let sz = ent.metadata().map(|m| m.len()).unwrap_or(0);
            bins.push((p, gname, sz));
        }
    }
    if bins.is_empty() {
        return Err(format!("No *{} files found in {:?}", suffix, input_dir));
    }
    bins.sort_by(|a, b| b.2.cmp(&a.2).then_with(|| a.1.cmp(&b.1)));

    let t_scan_0 = Instant::now();
    let next_idx = AtomicUsize::new(0);
    let results_mu: Mutex<Vec<BinScoreRow>> = Mutex::new(Vec::with_capacity(bins.len()));
    let err_mu: Mutex<Option<String>> = Mutex::new(None);

    let n_workers = threads.max(1).min(bins.len());
    std::thread::scope(|s| {
        for _ in 0..n_workers {
            s.spawn(|| {
                let mut local_rows = Vec::new();
                loop {
                    let k = next_idx.fetch_add(1, Ordering::Relaxed);
                    if k >= bins.len() {
                        break;
                    }
                    let (ref p, ref gname, _) = bins[k];
                    match score_single_bin(p, gname.clone(), &db, &cfg) {
                        Ok(row) => local_rows.push(row),
                        Err(e) => {
                            *err_mu.lock().unwrap() = Some(e);
                            break;
                        }
                    }
                }
                if !local_rows.is_empty() {
                    results_mu.lock().unwrap().extend(local_rows);
                }
            });
        }
    });

    if let Some(e) = err_mu.into_inner().unwrap() {
        return Err(e);
    }

    let mut rows = results_mu.into_inner().unwrap();
    // Deterministic output order sorted by genome name (1t == 8t == 16t byte-exact!)
    rows.sort_by(|a, b| a.genome.cmp(&b.genome));
    let scan_s = t_scan_0.elapsed().as_secs_f64();

    // 1. Write standard 13-column GUNC-compatible TSV (`GUNC.progenomes_2.1.maxCSS_level.tsv`)
    let gunc_tsv = out_dir.join("GUNC.progenomes_2.1.maxCSS_level.tsv");
    {
        let mut w = BufWriter::new(File::create(&gunc_tsv).map_err(|e| e.to_string())?);
        writeln!(
            w,
            "genome\tn_genes_called\tn_genes_mapped\tn_contigs\ttaxonomic_level\t\
             proportion_genes_retained_in_major_clades\tgenes_retained_index\t\
             clade_separation_score\tcontamination_portion\tn_effective_surplus_clades\t\
             mean_hit_identity\treference_representation_score\tpass.GUNC"
        )
        .map_err(|e| e.to_string())?;
        for r in &rows {
            let pg = match r.pass_gunc {
                Some(true) => "True",
                Some(false) => "False",
                None => "nan",
            };
            writeln!(
                w,
                "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
                r.genome,
                r.n_genes_called,
                r.n_genes_mapped,
                r.n_contigs,
                r.taxonomic_level,
                fmt_f64_2(r.prop_retained),
                fmt_f64_2(r.gri),
                fmt_f64_2(r.css),
                fmt_f64_2(r.contam_portion),
                fmt_f64_2(r.n_eff_surplus),
                fmt_f64_2(r.mean_hit_id),
                fmt_f64_2(r.rrs),
                pg
            )
            .map_err(|e| e.to_string())?;
        }
    }

    // 2. Write extended BetterGUNC multi-channel TSV (`BetterGUNC.scores.tsv`)
    let bg_tsv = out_dir.join("BetterGUNC.scores.tsv");
    {
        let mut w = BufWriter::new(File::create(&bg_tsv).map_err(|e| e.to_string())?);
        writeln!(
            w,
            "genome\tn_genes_called\tn_genes_mapped\tn_contigs\ttaxonomic_level\t\
             gunc_css\tpass.GUNC\tbg_species_css\tbg_tax_bp\tbg_comp_bp\t\
             bg_scg_unique\tbg_scg_dup_frac\tbg_strain_pairs\tbg_dup_nt_id\tbg_strain_score\t\
             bg_composite_score\tpass.BetterGUNC\tchimera_mode"
        )
        .map_err(|e| e.to_string())?;
        for r in &rows {
            let pg = match r.pass_gunc {
                Some(true) => "True",
                Some(false) => "False",
                None => "True",
            };
            writeln!(
                w,
                "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
                r.genome,
                r.n_genes_called,
                r.n_genes_mapped,
                r.n_contigs,
                r.taxonomic_level,
                fmt_f64_4(r.css),
                pg,
                fmt_f64_4(r.bg_species_css),
                fmt_f64_4(r.bg_tax_bp),
                fmt_f64_4(r.bg_comp_bp),
                r.bg_scg_unique,
                fmt_f64_4(r.bg_scg_dup_frac),
                r.bg_strain_pairs,
                fmt_f64_4(r.bg_dup_nt_id),
                fmt_f64_4(r.bg_strain_score),
                fmt_f64_4(r.bg_composite_score),
                if r.pass_bettergunc { "True" } else { "False" },
                r.chimera_mode
            )
            .map_err(|e| e.to_string())?;
        }
    }

    if let Some(ref cp_out) = emit_clades_path {
        let mut w = BufWriter::new(File::create(cp_out).map_err(|e| e.to_string())?);
        for r in &rows {
            for &(gid, cnt) in &r.active_genera {
                writeln!(w, "{}\tgenus\t{}\t{}", r.genome, gid, cnt).map_err(|e| e.to_string())?;
            }
            for &(fid, cnt) in &r.active_families {
                writeln!(w, "{}\tfamily\t{}\t{}", r.genome, fid, cnt).map_err(|e| e.to_string())?;
            }
        }
    }

    let total_s = t_total_0.elapsed().as_secs_f64();
    let total_bp: u64 = bins.iter().map(|x| x.2).sum();
    let gbp_per_s = (total_bp as f64 / 1e9) / total_s.max(1e-9);
    println!(
        "{{\"total_s\":{:.4},\"db_load_s\":{:.4},\"scan_and_score_s\":{:.4},\"n_bins\":{},\"approx_fasta_bytes\":{},\"throughput_gb_per_s\":{:.4}}}",
        total_s,
        db_load_s,
        scan_s,
        rows.len(),
        total_bp,
        gbp_per_s
    );
    let _ = Path::new("");
    Ok(())
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        eprintln!("Usage: bettergunc <build-db|run> [options]");
        std::process::exit(1);
    }
    let res = match args[1].as_str() {
        "build-db" => run_build_db(&args[2..]),
        "run" => run_predict(&args[2..]),
        other => Err(format!("Unknown subcommand: {}", other)),
    };
    if let Err(e) = res {
        eprintln!("ERROR: {}", e);
        std::process::exit(1);
    }
}
