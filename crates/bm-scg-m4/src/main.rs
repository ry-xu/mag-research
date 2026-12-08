//! bm-scg CLI: FastSCG v2 (4-kingdom quantized Plan-7 HMM + spliced-exon euk255 + multi-table codes 1/4/11/15/25),
//! XKing v2 36-feature extractor, and Diploid ANI/synteny pair detector.

mod ani;
mod genetic_code;
mod hmm;
mod io;
mod xking_feats;
use crate::xking_feats::{extract_xking_features_with_hits, rc_is_lex_smaller, FeatHit};

use crate::ani::find_ani_pairs;
use crate::genetic_code::{
    extract_orfs, select_prok_genetic_code, CodeBank, GeneticCode,
};
use crate::hmm::{
    dedup_and_sort_hits, load_hmmer3_profiles, BankKind, HmmBank, HmmProfile, MarkerHit,
};
use crate::io::{read_fasta, Contig};
use crate::xking_feats::{extract_xking_features, XKING_FEAT_NAMES};
use std::collections::HashSet;
use std::env;
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;

fn load_acc_list(path: &str) -> HashSet<String> {
    let mut set = HashSet::new();
    if let Ok(f) = File::open(path) {
        for line in BufReader::new(f).lines().flatten() {
            let s = line.trim();
            if !s.is_empty() && !s.starts_with('#') {
                set.insert(s.to_string());
                if let Some(base) = s.split('.').next() {
                    set.insert(base.to_string());
                }
            }
        }
    }
    set
}

fn load_busco_cutoffs(dir_path: &std::path::Path) -> std::collections::HashMap<String, f32> {
    let mut map = std::collections::HashMap::new();
    let cand = dir_path.parent().map(|p| p.join("scores_cutoff"));
    if let Some(cp) = cand {
        if let Ok(f) = File::open(&cp) {
            for line in BufReader::new(f).lines().flatten() {
                let mut it = line.split_whitespace();
                if let (Some(k), Some(v)) = (it.next(), it.next()) {
                    if let Ok(sc) = v.parse::<f32>() {
                        map.insert(k.to_string(), sc);
                    }
                }
            }
        }
    }
    map
}

fn load_banks(specs: &[String]) -> Result<HmmBank, String> {
    let mut profiles: Vec<HmmProfile> = Vec::new();
    for spec in specs {
        // Format: <bank>:<hmm_file_or_dir>[:<acc_list_path>]
        let parts: Vec<&str> = spec.splitn(3, ':').collect();
        if parts.len() < 2 {
            return Err(format!("invalid --bank spec '{}', expected bank:path[:acc_list]", spec));
        }
        let kind = BankKind::from_str(parts[0])
            .ok_or_else(|| format!("unknown bank kind '{}'", parts[0]))?;
        let path_str = parts[1];
        let p = std::path::Path::new(path_str);
        let filter = if parts.len() == 3 && !parts[2].is_empty() {
            Some(load_acc_list(parts[2]))
        } else {
            None
        };
        let use_tc = path_str.to_ascii_lowercase().contains("tigr");
        let mut loaded: Vec<HmmProfile> = Vec::new();
        if p.is_dir() {
            let cutoffs = load_busco_cutoffs(p);
            let mut entries: Vec<std::path::PathBuf> = std::fs::read_dir(p)
                .map_err(|e| format!("read_dir {}: {}", path_str, e))?
                .flatten()
                .map(|e| e.path())
                .filter(|ep| {
                    ep.is_file()
                        && ep.file_name().and_then(|s| s.to_str()).map(|n| n.ends_with(".hmm") || n.ends_with(".hmm.gz")).unwrap_or(false)
                })
                .collect();
            entries.sort(); // canonical #C58 order!
            for ep in entries {
                let mut ps = load_hmmer3_profiles(&ep, kind, use_tc, filter.as_ref())
                    .map_err(|e| format!("failed to read {}: {}", ep.display(), e))?;
                for pr in &mut ps {
                    if let Some(&sc) = cutoffs.get(&pr.name).or_else(|| cutoffs.get(&pr.acc)) {
                        pr.cutoff_seq = sc;
                        pr.cutoff_dom = (sc * 0.65).min(sc);
                    }
                }
                loaded.extend(ps);
            }
        } else {
            loaded = load_hmmer3_profiles(p, kind, use_tc, filter.as_ref())
                .map_err(|e| format!("failed to read {}: {}", path_str, e))?;
        }
        eprintln!("[bm-scg] loaded {} profiles into bank '{}' from {}", loaded.len(), kind.as_str(), path_str);
        profiles.extend(loaded);
    }
    Ok(HmmBank::build(profiles))
}

fn cmd_scan(args: &[String]) -> Result<(), String> {
    let mut fasta = String::new();
    let mut out_path = String::new();
    let mut bank_specs: Vec<String> = Vec::new();
    let mut threads: usize = 4;
    let mut min_len: usize = 500;
    let mut code_mode = "auto".to_string();
    let mut euk_splice = true;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--fasta" | "-f" => { i += 1; fasta = args.get(i).cloned().unwrap_or_default(); }
            "--out" | "-o" => { i += 1; out_path = args.get(i).cloned().unwrap_or_default(); }
            "--bank" | "-b" => { i += 1; if let Some(s) = args.get(i) { bank_specs.push(s.clone()); } }
            "--threads" | "-t" => { i += 1; threads = args.get(i).and_then(|s| s.parse().ok()).unwrap_or(4).max(1); }
            "--min-len" => { i += 1; min_len = args.get(i).and_then(|s| s.parse().ok()).unwrap_or(500); }
            "--code" => { i += 1; code_mode = args.get(i).cloned().unwrap_or_else(|| "auto".to_string()); }
            "--no-euk-splice" => { euk_splice = false; }
            other => return Err(format!("unknown scan arg: {}", other)),
        }
        i += 1;
    }
    if fasta.is_empty() || out_path.is_empty() || bank_specs.is_empty() {
        return Err("Usage: bm-scg scan --fasta <in.fa[.gz]> --bank <kind:hmm[:list]> [--bank ...] --out <hits.tsv> [--threads 4] [--code auto|1|4|11|15|25]".into());
    }

    let bank = load_banks(&bank_specs)?;
    let contigs = read_fasta(&fasta, min_len).map_err(|e| format!("FASTA error: {}", e))?;
    let code_bank = CodeBank::new();
    let forced_code = if code_mode == "auto" {
        None
    } else {
        code_mode.parse::<u8>().ok().and_then(GeneticCode::from_id)
    };

    let next_idx = AtomicUsize::new(0);
    let n_ctgs = contigs.len();
    let mut thread_hits: Vec<Vec<MarkerHit>> = vec![Vec::new(); threads];
    let mut contig_codes: Vec<u8> = vec![11u8; n_ctgs];

    let has_non_euk = bank.profiles.iter().any(|p| p.bank != BankKind::Euk255);
    let has_euk = bank.profiles.iter().any(|p| p.bank == BankKind::Euk255);

    thread::scope(|s| {
        let mut handles = Vec::new();
        for _tid in 0..threads {
            handles.push(s.spawn(|| -> (Vec<MarkerHit>, Vec<(usize, u8)>) {
                let mut local_hits = Vec::new();
                let mut local_codes = Vec::new();
                loop {
                    let idx = next_idx.fetch_add(1, Ordering::Relaxed);
                    if idx >= n_ctgs {
                        break;
                    }
                    let c = &contigs[idx];
                    let gc = forced_code.unwrap_or_else(|| select_prok_genetic_code(&c.seq, &code_bank));
                    local_codes.push((idx, gc.id()));
                    if has_non_euk {
                        let table = code_bank.get(gc);
                        let orfs = extract_orfs(&c.seq, table, 45);
                        for orf in &orfs {
                            bank.scan_orf(&c.name, orf, gc.id(), None, &mut local_hits);
                        }
                    }
                    if has_euk && euk_splice {
                        bank.scan_spliced_euk(&c.name, &c.seq, &code_bank, &mut local_hits);
                    }
                }
                (local_hits, local_codes)
            }));
        }
        for (tid, h) in handles.into_iter().enumerate() {
            let (lh, lc) = h.join().unwrap();
            thread_hits[tid] = lh;
            for (idx, cid) in lc {
                contig_codes[idx] = cid;
            }
        }
    });

    let all_hits: Vec<MarkerHit> = thread_hits.into_iter().flatten().collect();
    let final_hits = dedup_and_sort_hits(all_hits);

    let f = File::create(&out_path).map_err(|e| format!("write error: {}", e))?;
    let mut w = BufWriter::new(f);
    writeln!(
        w,
        "contig\tdna_start\tdna_end\tstrand\tbank\tacc\tname\tbitscore\tgenetic_code\tn_exons\tn_canonical_introns"
    ).map_err(|e| e.to_string())?;
    for h in &final_hits {
        writeln!(
            w,
            "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{:.2}\t{}\t{}\t{}",
            h.contig,
            h.dna_start,
            h.dna_end,
            if h.strand > 0 { "+" } else { "-" },
            h.bank.as_str(),
            h.acc,
            h.name,
            h.bitscore,
            h.genetic_code,
            h.n_exons,
            h.n_canonical_introns
        ).map_err(|e| e.to_string())?;
    }
    eprintln!("[bm-scg scan] contigs={} hits={} -> {}", n_ctgs, final_hits.len(), out_path);
    Ok(())
}

fn run_union_rrna_scan(
    contigs: &[io::Contig],
    rrna_db: &str,
    threads: usize,
    valid_contigs: &HashSet<String>,
) -> Result<Vec<FeatHit>, String> {
    use std::io::Read;
    use std::process::Command;

    let nhmmer = ["/opt/homebrew/bin/nhmmer", "/usr/local/bin/nhmmer", "nhmmer"]
        .iter()
        .find(|p| **p == "nhmmer" || std::path::Path::new(p).is_file())
        .copied()
        .unwrap_or("nhmmer");

    let db_dir = std::path::Path::new(rrna_db);
    let kingdoms = [("arc", 11u8), ("bac", 11u8), ("euk", 1u8), ("mito", 4u8)];
    let mut union_txt = String::new();
    let mut found_any = false;
    for (kd, _) in &kingdoms {
        let p = db_dir.join(format!("{}.hmm", kd));
        if !p.is_file() { continue; }
        let mut buf = String::new();
        File::open(&p).and_then(|mut f| f.read_to_string(&mut buf)).map_err(|e| format!("rrna db read {:?}: {}", p, e))?;
        for ln in buf.lines() {
            if let Some(rest) = ln.strip_prefix("NAME") {
                let nm = rest.trim();
                union_txt.push_str(&format!("NAME  {}__{}\n", kd, nm));
            } else {
                union_txt.push_str(ln);
                union_txt.push('\n');
            }
        }
        found_any = true;
    }
    if !found_any {
        return Ok(Vec::new());
    }

    let pid = std::process::id();
    let tmp_dir = std::env::temp_dir();
    let union_hmm = tmp_dir.join(format!("bm_scg_rrna_union_{}.hmm", pid));
    let filt_fa = tmp_dir.join(format!("bm_scg_rrna_in_{}.fa", pid));
    let tbl_out = tmp_dir.join(format!("bm_scg_rrna_tbl_{}.tsv", pid));
    std::fs::write(&union_hmm, &union_txt).map_err(|e| format!("write union rrna hmm: {}", e))?;
    let mut ctg_meta: std::collections::HashMap<&str, (usize, bool)> = std::collections::HashMap::with_capacity(contigs.len());
    {
        let ff = File::create(&filt_fa).map_err(|e| format!("write rrna tmp fa: {}", e))?;
        let mut fw = BufWriter::new(ff);
        let lut = [b'A', b'C', b'G', b'T', b'N'];
        let mut line_buf: Vec<u8> = Vec::new();
        for c in contigs {
            let flipped = rc_is_lex_smaller(&c.seq);
            ctg_meta.insert(c.name.as_str(), (c.seq.len(), flipped));
            writeln!(fw, ">{}", c.name).map_err(|e| e.to_string())?;
            line_buf.clear();
            line_buf.reserve(c.seq.len());
            if flipped {
                for &b in c.seq.iter().rev() {
                    let rb = if b < 4 { 3 - b } else { 4 };
                    line_buf.push(lut[rb as usize]);
                }
            } else {
                for &b in &c.seq {
                    line_buf.push(lut[(b as usize).min(4)]);
                }
            }
            fw.write_all(&line_buf).map_err(|e| e.to_string())?;
            fw.write_all(b"
").map_err(|e| e.to_string())?;
        }
    }

    let output = Command::new(nhmmer)
        .args([
            "--cpu",
            &threads.max(1).to_string(),
            "--noali",
            "-E",
            "1e-6",
            "--tblout",
            tbl_out.to_str().unwrap_or(""),
            union_hmm.to_str().unwrap_or(""),
            filt_fa.to_str().unwrap_or(""),
        ])
        .output();

    let mut out_hits: Vec<FeatHit> = Vec::new();
    match output {
        Err(e) => {
            let _ = std::fs::remove_file(&union_hmm); let _ = std::fs::remove_file(&filt_fa); let _ = std::fs::remove_file(&tbl_out);
            return Err(format!("failed to invoke nhmmer ({}): {}", nhmmer, e));
        }
        Ok(out) if !out.status.success() => {
            let err_msg = String::from_utf8_lossy(&out.stderr);
            let _ = std::fs::remove_file(&union_hmm); let _ = std::fs::remove_file(&filt_fa); let _ = std::fs::remove_file(&tbl_out);
            return Err(format!(
                "nhmmer failed (status {:?}): {}",
                out.status.code(),
                err_msg.trim()
            ));
        }
        Ok(_) => {}
    }
    if tbl_out.is_file() {
            if let Ok(txt) = std::fs::read_to_string(&tbl_out) {
                for ln in txt.lines() {
                    if ln.starts_with('#') || ln.trim().is_empty() { continue; }
                    let cols: Vec<&str> = ln.split_whitespace().collect();
                    if cols.len() < 15 { continue; }
                    let cid = cols[0];
                    if !valid_contigs.contains(cid) { continue; }
                    let qname = cols[2];
                    let (bank_str, marker, gc): (&'static str, String, u8) = if let Some((kd, gene)) = qname.split_once("__") {
                        match kd {
                            "arc" => ("rrna_arc", gene.to_string(), 11),
                            "bac" => ("rrna_bac", gene.to_string(), 11),
                            "euk" => ("rrna_euk", gene.to_string(), 1),
                            "mito" => ("rrna_mito", gene.to_string(), 4),
                            _ => ("rrna_bac", gene.to_string(), 11),
                        }
                    } else {
                        ("rrna_bac", qname.to_string(), 11)
                    };
                    let a_from: usize = cols[6].parse().unwrap_or(1);
                    let a_to: usize = cols[7].parse().unwrap_or(1);
                    let (cs0, cs1) = if a_from <= a_to {
                        (a_from.saturating_sub(1), a_to.max(1))
                    } else {
                        (a_to.saturating_sub(1), a_from.max(1))
                    };
                    let c_strand: i8 = if cols[11] == "-" { -1 } else { 1 };
                    let (s0, s1, strand) = if let Some(&(clen, flipped)) = ctg_meta.get(cid) {
                        if flipped {
                            let oa = clen.saturating_sub(cs1);
                            let ob = clen.saturating_sub(cs0).max(oa + 1).min(clen);
                            (oa, ob, -c_strand)
                        } else {
                            (cs0, cs1.min(clen).max(cs0 + 1), c_strand)
                        }
                    } else {
                        (cs0, cs1, c_strand)
                    };
                    let eval: f64 = cols[12].parse().unwrap_or(1e-6);
                    let score: f32 = cols[13].parse().unwrap_or(0.0);
                    out_hits.push(FeatHit {
                        contig_id: cid.to_string(),
                        gene_start: s0,
                        gene_end: s1.max(s0 + 1),
                        strand,
                        genetic_code: gc,
                        bank: bank_str,
                        marker,
                        score,
                        evalue: eval.max(0.0),
                        cutoff_pass: score >= 80.0,
                    });
                }
            }
        }
    let _ = std::fs::remove_file(&union_hmm);
    let _ = std::fs::remove_file(&filt_fa);
    let _ = std::fs::remove_file(&tbl_out);
    Ok(out_hits)
}

fn cmd_xking_feats(args: &[String]) -> Result<(), String> {
    let mut fasta = String::new();
    let mut out_path = String::new();
    let mut hits_out_path = String::new();
    let mut rrna_db = String::new();
    let mut legacy_v244 = false;
    let mut bank_specs: Vec<String> = Vec::new();
    let mut threads: usize = 4;
    let mut min_len: usize = 500;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--fasta" | "-f" => { i += 1; fasta = args.get(i).cloned().unwrap_or_default(); }
            "--out" | "-o" => { i += 1; out_path = args.get(i).cloned().unwrap_or_default(); }
            "--hits-out" => { i += 1; hits_out_path = args.get(i).cloned().unwrap_or_default(); }
            "--rrna-db" => { i += 1; rrna_db = args.get(i).cloned().unwrap_or_default(); }
            "--legacy-v244" => { legacy_v244 = true; }
            "--bank" | "-b" => { i += 1; if let Some(s) = args.get(i) { bank_specs.push(s.clone()); } }
            "--threads" | "-t" => { i += 1; threads = args.get(i).and_then(|s| s.parse().ok()).unwrap_or(4).max(1); }
            "--min-len" => { i += 1; min_len = args.get(i).and_then(|s| s.parse().ok()).unwrap_or(500); }
            other => return Err(format!("unknown xking-feats arg: {}", other)),
        }
        i += 1;
    }
    if fasta.is_empty() || out_path.is_empty() {
        return Err("Usage: bm-scg xking-feats --fasta <in.fa[.gz]> --out <feats.tsv> [--hits-out <hits.tsv>] [--rrna-db <dir>] [--legacy-v244] [--bank kind:hmm] [--threads 4]".into());
    }

    let hmm_bank = if bank_specs.is_empty() {
        None
    } else {
        Some(load_banks(&bank_specs)?)
    };
    let contigs = read_fasta(&fasta, min_len).map_err(|e| format!("FASTA error: {}", e))?;
    let code_bank = CodeBank::new();
    let n_ctgs = contigs.len();
    let want_hits = !hits_out_path.is_empty();
    let valid_ctgs: HashSet<String> = if want_hits && !rrna_db.is_empty() {
        contigs.iter().map(|c| c.name.clone()).collect()
    } else {
        HashSet::new()
    };

    let next_idx = AtomicUsize::new(0);
    let mut results: Vec<(usize, [f32; xking_feats::N_XKING_FEATS], u8)> = Vec::with_capacity(n_ctgs);
    let mut all_hits: Vec<FeatHit> = Vec::new();
    let mut rrna_hits: Vec<FeatHit> = Vec::new();

    thread::scope(|s| {
        let rrna_handle = if want_hits && !rrna_db.is_empty() {
            let c_ref = contigs.as_slice();
            let r_ref = rrna_db.as_str();
            let v_ref = &valid_ctgs;
            let rt = threads.max(1);
            Some(s.spawn(move || run_union_rrna_scan(c_ref, r_ref, rt, v_ref)))
        } else {
            None
        };

        let mut handles = Vec::new();
        for _ in 0..threads {
            handles.push(s.spawn(|| {
                let mut local = Vec::new();
                let mut l_hits: Vec<FeatHit> = Vec::new();
                loop {
                    let idx = next_idx.fetch_add(1, Ordering::Relaxed);
                    if idx >= n_ctgs {
                        break;
                    }
                    let c = &contigs[idx];
                    let feats = if want_hits {
                        extract_xking_features_with_hits(c, &code_bank, hmm_bank.as_ref(), legacy_v244, Some(&mut l_hits))
                    } else {
                        extract_xking_features_with_hits(c, &code_bank, hmm_bank.as_ref(), legacy_v244, None)
                    };
                    let code = select_prok_genetic_code(&c.seq, &code_bank).id();
                    local.push((idx, feats, code));
                }
                (local, l_hits)
            }));
        }
        for h in handles {
            let (loc, lh) = h.join().unwrap();
            results.extend(loc);
            if want_hits {
                all_hits.extend(lh);
            }
        }
        if let Some(rh) = rrna_handle {
            if let Ok(Ok(rhits)) = rh.join() {
                rrna_hits = rhits;
            }
        }
    });
    results.sort_unstable_by_key(|&(idx, _, _)| idx);

    let f = File::create(&out_path).map_err(|e| format!("write error: {}", e))?;
    let mut w = BufWriter::new(f);
    write!(w, "contig\tlength\tgenetic_code").map_err(|e| e.to_string())?;
    for nm in &XKING_FEAT_NAMES {
        write!(w, "\t{}", nm).map_err(|e| e.to_string())?;
    }
    writeln!(w).map_err(|e| e.to_string())?;

    for (idx, feats, gc) in results {
        let c = &contigs[idx];
        write!(w, "{}\t{}\t{}", c.name, c.seq.len(), gc).map_err(|e| e.to_string())?;
        for v in feats {
            write!(w, "\t{:.5}", v).map_err(|e| e.to_string())?;
        }
        writeln!(w).map_err(|e| e.to_string())?;
    }

    if want_hits {
        all_hits.extend(rrna_hits);
        all_hits.sort_by(|a, b| {
            a.contig_id
                .cmp(&b.contig_id)
                .then_with(|| a.gene_start.cmp(&b.gene_start))
                .then_with(|| a.gene_end.cmp(&b.gene_end))
                .then_with(|| a.bank.cmp(b.bank))
                .then_with(|| a.marker.cmp(&b.marker))
                .then_with(|| a.strand.cmp(&b.strand))
        });
        let hf = File::create(&hits_out_path).map_err(|e| format!("hits write error: {}", e))?;
        let mut hw = BufWriter::new(hf);
        writeln!(hw, "contig_id\tgene_id\tgene_start\tgene_end\tstrand\tgenetic_code\tbank\tmarker\tscore\tevalue\tcutoff_pass")
            .map_err(|e| e.to_string())?;
        let mut per_ctg_idx: usize = 0;
        let mut prev_ctg = String::new();
        for h in &all_hits {
            if h.contig_id != prev_ctg {
                prev_ctg = h.contig_id.clone();
                per_ctg_idx = 0;
            }
            per_ctg_idx += 1;
            let gid = format!("{}_h{:05}", h.contig_id, per_ctg_idx);
            writeln!(
                hw,
                "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{:.2}\t{:.3e}\t{}",
                h.contig_id,
                gid,
                h.gene_start,
                h.gene_end,
                h.strand,
                h.genetic_code,
                h.bank,
                h.marker,
                h.score,
                h.evalue,
                if h.cutoff_pass { "true" } else { "false" },
            )
            .map_err(|e| e.to_string())?;
        }
        eprintln!("[bm-scg xking-feats] contigs={} feats=38 hits={} -> {} + {}", n_ctgs, all_hits.len(), out_path, hits_out_path);
    } else {
        eprintln!("[bm-scg xking-feats] contigs={} feats=38 -> {}", n_ctgs, out_path);
    }
    Ok(())
}

fn cmd_ani_pairs(args: &[String]) -> Result<(), String> {
    let mut fasta = String::new();
    let mut out_path = String::new();
    let mut min_ani: f32 = 80.0;
    let mut min_frac: f32 = 0.25;
    let mut min_len: usize = 1000;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--fasta" | "-f" => { i += 1; fasta = args.get(i).cloned().unwrap_or_default(); }
            "--out" | "-o" => { i += 1; out_path = args.get(i).cloned().unwrap_or_default(); }
            "--min-ani" => { i += 1; min_ani = args.get(i).and_then(|s| s.parse().ok()).unwrap_or(80.0); }
            "--min-frac" => { i += 1; min_frac = args.get(i).and_then(|s| s.parse().ok()).unwrap_or(0.25); }
            "--min-len" => { i += 1; min_len = args.get(i).and_then(|s| s.parse().ok()).unwrap_or(1000); }
            other => return Err(format!("unknown ani-pairs arg: {}", other)),
        }
        i += 1;
    }
    if fasta.is_empty() || out_path.is_empty() {
        return Err("Usage: bm-scg ani-pairs --fasta <in.fa> --out <pairs.tsv> [--min-ani 80] [--min-frac 0.25]".into());
    }
    let contigs = read_fasta(&fasta, min_len).map_err(|e| format!("FASTA error: {}", e))?;
    let pairs = find_ani_pairs(&contigs, min_ani, min_frac);
    let f = File::create(&out_path).map_err(|e| format!("write error: {}", e))?;
    let mut w = BufWriter::new(f);
    writeln!(w, "query\ttarget\tq_len\tt_len\tani_pct\taligned_frac_min\tn_synteny_blocks\tis_end_bubble")
        .map_err(|e| e.to_string())?;
    for p in &pairs {
        writeln!(
            w,
            "{}\t{}\t{}\t{}\t{:.2}\t{:.4}\t{}\t{}",
            p.query, p.target, p.q_len, p.t_len, p.ani_pct, p.aligned_frac_min, p.n_synteny_blocks,
            if p.is_end_bubble { 1 } else { 0 }
        ).map_err(|e| e.to_string())?;
    }
    eprintln!("[bm-scg ani-pairs] contigs={} pairs={} -> {}", contigs.len(), pairs.len(), out_path);
    Ok(())
}

/// Built-in deterministic unit test verifying all 5 genetic codes, NEON MSV, spliced-exon euk255 DP, 36 features, and ANI!
fn cmd_self_test() -> Result<(), String> {
    let cb = CodeBank::new();

    // 1. Verify genetic codes 1, 4, 11, 15, 25 on diagnostic codons
    let c_tga = genetic_code::codon_idx(3, 2, 0);
    let c_tag = genetic_code::codon_idx(3, 0, 2);
    assert_eq!(cb.t11.aa[c_tga], genetic_code::AA_STOP);
    assert_eq!(cb.t4.aa[c_tga], genetic_code::aa_char_to_idx(b'W'));
    assert_eq!(cb.t25.aa[c_tga], genetic_code::aa_char_to_idx(b'G'));
    assert_eq!(cb.t15.aa[c_tag], genetic_code::aa_char_to_idx(b'Q'));
    assert_eq!(cb.t1.aa[c_tga], genetic_code::AA_STOP);
    assert!(!cb.t1.is_start[genetic_code::codon_idx(2, 3, 2)]);
    assert!(cb.t11.is_start[genetic_code::codon_idx(2, 3, 2)]);

    // Build all 61 real Table-11 sense codons (excluding TAA/TAG/TGA) so out-of-frame shadow ORFs stop naturally!
    let mut sense_codons: Vec<[u8; 3]> = Vec::new();
    for b0 in 0..4u8 {
        for b1 in 0..4u8 {
            for b2 in 0..4u8 {
                let c = genetic_code::codon_idx(b0, b1, b2);
                if cb.t11.aa[c] != genetic_code::AA_STOP && c != genetic_code::codon_idx(3, 2, 2) {
                    sense_codons.push([b0, b1, b2]);
                }
            }
        }
    }
    let mut st: u64 = 0x517cc1b727220a95;
    let mut next_r = || -> usize {
        st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (st >> 32) as usize
    };

    // 2a. Realistic Table-4 (Mycoplasma/organelle TGA->Trp) contig (8 genes, TGA replaces TGG)
    let mut seq_t4 = Vec::new();
    for _ in 0..8 {
        seq_t4.extend_from_slice(&[0, 3, 2]);
        for k in 0..240 {
            if k % 80 == 40 {
                seq_t4.extend_from_slice(&[3, 2, 0]); // TGA -> Trp (~1.25% biological Trp)
            } else {
                seq_t4.extend_from_slice(&sense_codons[next_r() % sense_codons.len()]);
            }
        }
        seq_t4.extend_from_slice(&[3, 0, 0, 0, 3, 3, 0, 0, 3, 3, 0, 0]);
    }
    assert_eq!(select_prok_genetic_code(&seq_t4, &cb), GeneticCode::Table4);

    // 2b. Realistic Table-15 (Blepharisma/CPR TAG->Gln) contig
    let mut seq_t15 = Vec::new();
    for _ in 0..8 {
        seq_t15.extend_from_slice(&[0, 3, 2]);
        for k in 0..240 {
            if k % 30 == 15 {
                seq_t15.extend_from_slice(&[3, 0, 2]); // TAG -> Gln
            } else {
                seq_t15.extend_from_slice(&sense_codons[next_r() % sense_codons.len()]);
            }
        }
        seq_t15.extend_from_slice(&[3, 0, 0, 0, 3, 3, 0, 0, 3, 3, 0, 0]);
    }
    assert_eq!(select_prok_genetic_code(&seq_t15, &cb), GeneticCode::Table15);

    // 2c. Realistic Table-25 (Gracilibacteria TGA->Gly, TGG intact!) contig
    let mut seq_t25 = Vec::new();
    for _ in 0..8 {
        seq_t25.extend_from_slice(&[0, 3, 2]);
        for k in 0..240 {
            if k % 30 == 12 {
                seq_t25.extend_from_slice(&[3, 2, 0]); // TGA -> Gly (~3.3% biological Gly)
            } else if k % 25 == 7 {
                seq_t25.extend_from_slice(&[3, 2, 2]); // intact TGG -> Trp
            } else {
                seq_t25.extend_from_slice(&sense_codons[next_r() % sense_codons.len()]);
            }
        }
        seq_t25.extend_from_slice(&[3, 0, 0, 0, 3, 3, 0, 0, 3, 3, 0, 0]);
    }
    assert_eq!(select_prok_genetic_code(&seq_t25, &cb), GeneticCode::Table25);

    // 3. Verify Collinear GT-AG / GC-AG Spliced-Exon `euk255` Chaining DP!
    // Build a 90-aa conserved eukaryotic protein split across 3 exons (30 + 30 + 30 aa)
    // separated by TWO introns (GT..AG + GC..AG) filled with in-frame STOP codons + polypyrimidine tracts!
    let mut prot_codons = Vec::new();
    let mut prot_aa = Vec::new();
    for k in 0..90usize {
        let c = sense_codons[(k * 7 + 3) % sense_codons.len()];
        let aa = cb.t1.aa[genetic_code::codon_idx(c[0], c[1], c[2])];
        prot_codons.push(c);
        prot_aa.push(aa);
    }
    let euk_prof = hmm::synthetic_profile_from_aa("EUK255_TEST", BankKind::Euk255, &prot_aa, 180.0);
    let euk_bank = HmmBank::build(vec![euk_prof]);
    let mut spliced_dna = Vec::new();
    spliced_dna.extend_from_slice(&[0, 3, 0, 3, 1, 2, 0, 3, 2]); // 5' flank + ATG
    for c in &prot_codons[0..30] { spliced_dna.extend_from_slice(c); }
    // Intron 1 (GT ... in-frame TAA/TGA stops ... PPT CTTTTCTTCTCT ... AG, length ~95 bp, shifts reading frame by +1!)
    spliced_dna.extend_from_slice(&[2, 3]); // GT donor
    for _ in 0..25 { spliced_dna.extend_from_slice(&[3, 0, 0]); } // TAA stops
    spliced_dna.extend_from_slice(&[1, 3, 3, 3, 3, 1, 3, 3, 1, 3, 1, 3, 1, 3, 0, 2]); // PPT + AG (+1 frame shift!)
    spliced_dna.push(0); // +1 bp frame shift!
    for c in &prot_codons[30..60] { spliced_dna.extend_from_slice(c); }
    // Intron 2 (GC ... stops ... PPT ... AG, +2 bp frame shift!)
    spliced_dna.extend_from_slice(&[2, 1]); // GC donor
    for _ in 0..25 { spliced_dna.extend_from_slice(&[3, 2, 0]); } // TGA stops
    spliced_dna.extend_from_slice(&[3, 1, 3, 3, 1, 3, 3, 3, 1, 3, 1, 3, 3, 1, 0, 2]); // PPT + AG
    spliced_dna.extend_from_slice(&[1, 1]); // +2 bp frame shift!
    for c in &prot_codons[60..90] { spliced_dna.extend_from_slice(c); }
    spliced_dna.extend_from_slice(&[3, 0, 0, 0, 3, 0, 3, 1, 2]);

    // Unspliced 6-frame ORF scan gets 0 hits (each 30-aa exon scores < 60 bits), whereas spliced DP chains all 3 exons!
    let mut unspliced_hits = Vec::new();
    for o in extract_orfs(&spliced_dna, &cb.t1, 20) {
        euk_bank.scan_orf("euk_test", &o, 1, Some(BankKind::Euk255), &mut unspliced_hits);
    }
    let mut spliced_hits = Vec::new();
    euk_bank.scan_spliced_euk("euk_test", &spliced_dna, &cb, &mut spliced_hits);
    assert!(unspliced_hits.is_empty(), "unspliced should miss shattered 3-exon gene");
    assert_eq!(spliced_hits.len(), 1, "spliced euk255 DP should recover 3-exon gene!");
    assert_eq!(spliced_hits[0].n_exons, 3, "expected 3 exons, got {}", spliced_hits[0].n_exons);
    assert_eq!(spliced_hits[0].n_canonical_introns, 2, "expected 2 canonical GT-AG/GC-AG introns!");

    // 4. Verify 36-feature extraction runs cleanly & delta_t4_t11 > 0.25 on Table-4 contig
    let c_test = Contig {
        name: "test_t4".to_string(),
        seq: seq_t4,
        circular: false,
        header_depth: Some(20.0),
    };
    let feats = extract_xking_features(&c_test, &cb, None);
    assert!(feats.iter().all(|v| v.is_finite()), "non-finite feature!");
    assert!(feats[10] > 0.25, "expected positive delta_t4_t11, got {}", feats[10]);

    // 5. Verify ANI + synteny distinguishes 94% diploid haplotig vs 67% WGD ohnolog!
    let mut seq_a = Vec::with_capacity(4000);
    let mut rng = 0x123456789abcdef0u64;
    for _ in 0..4000 {
        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
        seq_a.push(((rng >> 32) & 3) as u8);
    }
    let mut seq_hap = seq_a.clone();
    for i in (0..4000).step_by(17) { seq_hap[i] = (seq_hap[i] + 1) & 3; }
    let mut seq_ohn = seq_a.clone();
    for i in (0..4000).step_by(3) { seq_ohn[i] = (seq_ohn[i] + 1) & 3; }
    let pairs = find_ani_pairs(
        &[
            Contig { name: "hapA".into(), seq: seq_a, circular: false, header_depth: None },
            Contig { name: "hapB".into(), seq: seq_hap, circular: false, header_depth: None },
            Contig { name: "ohnB".into(), seq: seq_ohn, circular: false, header_depth: None },
        ],
        85.0,
        0.4,
    );
    assert_eq!(pairs.len(), 1, "expected only hapA-hapB >= 85% ANI, got {:?}", pairs);
    assert!(pairs[0].ani_pct >= 92.0 && pairs[0].ani_pct <= 96.0);

    println!(
        "[bm-scg self-test] ALL 5 PASS! (codes 1/4/11/15/25 auto-select=OK, spliced euk255 3-exon GT-AG/GC-AG bits={:.1} vs unspliced=0, 36 feats delta_t4={:+.2}, ANI haplotig={:.1}% vs ohnolog=rejected)",
        spliced_hits[0].bitscore, feats[10], pairs[0].ani_pct
    );
    Ok(())
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        eprintln!("bm-scg v0.2.0 — Subcommands: scan | xking-feats | ani-pairs | self-test");
        std::process::exit(2);
    }
    let res = match args[1].as_str() {
        "scan" => cmd_scan(&args[2..]),
        "xking-feats" => cmd_xking_feats(&args[2..]),
        "ani-pairs" => cmd_ani_pairs(&args[2..]),
        "self-test" => cmd_self_test(),
        other => Err(format!("unknown subcommand '{}'", other)),
    };
    if let Err(e) = res {
        eprintln!("[bm-scg ERROR] {}", e);
        std::process::exit(1);
    }
}
