//! Standalone CLI binary `bm-onephase` for benchmarking & streaming graph/TNF kernels.
//!
//! Subcommands:
//!   bm-onephase info
//!   bm-onephase parse-graph --dir <graph_dir> [--active-min-len 0] [--threads 0]
//!   bm-onephase tnf --dir <graph_dir> [--active-min-len 0] [--threads 0]

use std::env;
use std::path::PathBuf;
use std::process;
use std::time::Instant;

use bm_onephase::graph::parse_graph_dir;
use bm_onephase::tnf::{prepare_sp_u_par, resolve_threads, tnf_gc_counts_par};
use bm_onephase::ABI_VERSION;

fn usage() {
    eprintln!(
        "bm-onephase (ABI v{ABI_VERSION})\n\
         Usage:\n\
           bm-onephase info\n\
           bm-onephase parse-graph --dir <graph_dir> [--active-min-len 0] [--threads 0]\n\
           bm-onephase tnf --dir <graph_dir> [--active-min-len 0] [--threads 0]"
    );
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        usage();
        process::exit(1);
    }
    match args[1].as_str() {
        "info" => {
            let nt = resolve_threads(0);
            #[cfg(target_os = "macos")]
            let blas = "Apple Accelerate AMX (cblas_sgemm)";
            #[cfg(not(target_os = "macos"))]
            let blas = if bm_onephase::solver::has_linux_cblas_sgemm() {
                "Linux OpenBLAS (cblas_sgemm, dlopen, 1T/call + Rust thread::scope)"
            } else {
                "Native Rust SIMD"
            };
            println!("bm-onephase abi={ABI_VERSION} threads={nt} blas=\"{blas}\"");
        }
        "parse-graph" | "tnf" => {
            let cmd = args[1].as_str();
            let mut dir: Option<PathBuf> = None;
            let mut active_min_len: i32 = 0;
            let mut threads: i32 = 0;
            let mut i = 2;
            while i < args.len() {
                match args[i].as_str() {
                    "--dir" if i + 1 < args.len() => {
                        dir = Some(PathBuf::from(&args[i + 1]));
                        i += 2;
                    }
                    "--active-min-len" if i + 1 < args.len() => {
                        active_min_len = args[i + 1].parse().unwrap_or(0);
                        i += 2;
                    }
                    "--threads" if i + 1 < args.len() => {
                        threads = args[i + 1].parse().unwrap_or(0);
                        i += 2;
                    }
                    other => {
                        eprintln!("unknown arg: {other}");
                        usage();
                        process::exit(2);
                    }
                }
            }
            let Some(gdir) = dir else {
                eprintln!("--dir is required");
                usage();
                process::exit(2);
            };
            let t0 = Instant::now();
            let pg = match parse_graph_dir(&gdir, active_min_len) {
                Ok(g) => g,
                Err(e) => {
                    eprintln!("parse_graph_dir failed: {e}");
                    process::exit(1);
                }
            };
            let dt_parse = t0.elapsed().as_secs_f64();
            println!(
                "[bm-onephase] parsed n={}/{} S={} k={} seq_bp={} gfa={} pe={}({}) bub={} in {:.3}s",
                pg.n,
                pg.n_raw,
                pg.s_count,
                pg.k,
                pg.seq_buf.len(),
                pg.gfa_a.len(),
                pg.pe_a.len(),
                if pg.pe_is_pe95 { "pe95" } else { "total_links" },
                pg.bub_left.len(),
                dt_parse
            );
            if cmd == "tnf" {
                let t1 = Instant::now();
                let mut tnf = vec![0u32; pg.n * 136];
                let mut gc = vec![0.0f32; pg.n];
                let mut acgt = vec![0u32; pg.n];
                tnf_gc_counts_par(&pg.seq_buf, &pg.seq_off, &mut tnf, &mut gc, &mut acgt, threads);
                let dt_tnf = t1.elapsed().as_secs_f64();
                let t2 = Instant::now();
                let mut tnf_n = vec![0.0f64; pg.n];
                let mut pglob = [0.0f64; 136];
                let mut sp_u = vec![0.0f32; pg.n * 136];
                prepare_sp_u_par(&tnf, pg.n, 13.6, &mut tnf_n, &mut pglob, &mut sp_u, threads);
                let dt_sp = t2.elapsed().as_secs_f64();
                let tot_4mers: u64 = tnf.iter().map(|&v| v as u64).sum();
                println!(
                    "[bm-onephase] tnf+gc={:.3}s sp_u={:.3}s total_4mers={} threads={}",
                    dt_tnf,
                    dt_sp,
                    tot_4mers,
                    resolve_threads(threads)
                );
            }
        }
        _ => {
            usage();
            process::exit(1);
        }
    }
}
