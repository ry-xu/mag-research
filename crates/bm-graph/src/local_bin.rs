// local_bin.rs: Pure std-only Rust local strain-graph bubble threading & exact H_{k,s}-proportional
// homozygous core read allocation for StrainSplit (L6).
// Emits:
//   - unitig_graph.gfa    (canonical GFA v1.0 with per-sample depths)
//   - bubbles.tsv         (exact local strain bubbles + per-sample allele frequencies)
//   - core_allocation.tsv (exact homozygous core read allocation proportional to H_{k,s}, sum_k w_{k,s} == 1)

use crate::graph::Graph;
use crate::kmer::DNA;
use crate::m0_mapper::M0Profile;
use crate::paths::{Mapped, GAP};
use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Write};

/// Load optional external strain frequency matrix H_{k,s} (TSV: strain \t S1 \t S2 ...).
pub fn load_strain_freq(path: &str, ns: usize) -> Vec<(String, Vec<f64>)> {
    let f = BufReader::new(File::open(path).unwrap_or_else(|e| panic!("open {}: {}", path, e)));
    let mut out = Vec::new();
    for (li, line) in f.lines().enumerate() {
        let l = line.unwrap();
        if l.trim().is_empty() || l.starts_with('#') {
            continue;
        }
        let cols: Vec<&str> = l.split('\t').collect();
        if li == 0 && cols.len() >= 2 && cols[1].parse::<f64>().is_err() {
            continue; // skip header
        }
        if cols.len() < 1 + ns {
            continue;
        }
        let mut vals = Vec::with_capacity(ns);
        let mut ok = true;
        for s in 0..ns {
            match cols[1 + s].trim().parse::<f64>() {
                Ok(v) => vals.push(v.max(0.0)),
                Err(_) => {
                    ok = false;
                    break;
                }
            }
        }
        if ok {
            out.push((cols[0].to_string(), vals));
        }
    }
    out
}

/// Write canonical GFA v1.0 representation of the final cleaned unitig graph `g`.
pub fn write_gfa(path: &str, g: &Graph, m: &Mapped, rl: f64) {
    let mut w = BufWriter::with_capacity(4 << 20, File::create(path).unwrap());
    writeln!(w, "H\tVN:Z:1.0").unwrap();
    let k = g.k;
    let ov = k.saturating_sub(1);
    let ns = if m.prof.is_empty() { 0 } else { m.prof[0].len() };

    for (u, nd) in g.nodes.iter().enumerate() {
        if !nd.alive {
            continue;
        }
        let seq_txt: String = nd.seq.iter().map(|&b| DNA[b as usize] as char).collect();
        let eff = (nd.nk as f64 + (rl - k as f64).max(0.0)).max(1.0);
        let sc: Vec<String> = (0..ns)
            .map(|s| format!("{:.3}", m.prof[u][s] as f64 / eff * rl))
            .collect();
        writeln!(
            w,
            "S\tu{}\t{}\tLN:i:{}\tdp:f:{:.3}\tsc:Z:{}",
            u,
            seq_txt,
            nd.len(),
            nd.cov(),
            sc.join(",")
        )
        .unwrap();
    }

    // Canonical sorted links (deduped as unordered oriented pairs)
    let mut links: Vec<(u32, bool, u32, bool)> = Vec::new();
    for u in 0..g.nodes.len() {
        if !g.nodes[u].alive {
            continue;
        }
        for side in 0..2usize {
            // Leaving node u through `side`: side==1 means + orientation, side==0 means - orientation
            let u_plus = side == 1;
            let e = 2 * u + side;
            let mut nbs = g.adj[e].clone();
            nbs.sort_unstable();
            for b in nbs {
                let v = (b >> 1) as usize;
                let vs = (b & 1) as usize;
                if !g.nodes[v].alive {
                    continue;
                }
                // Entering node v through `vs`: vs==0 means + orientation, vs==1 means - orientation
                let v_plus = vs == 0;
                // Canonicalize link vs its reverse-complement (v, !v_plus) -> (u, !u_plus)
                let fwd = (u as u32, u_plus, v as u32, v_plus);
                let rev = (v as u32, !v_plus, u as u32, !u_plus);
                if fwd <= rev {
                    links.push(fwd);
                }
            }
        }
    }
    links.sort_unstable();
    links.dedup();
    for (u, up, v, vp) in links {
        writeln!(
            w,
            "L\tu{}\t{}\tu{}\t{}\t{}M",
            u,
            if up { "+" } else { "-" },
            v,
            if vp { "+" } else { "-" },
            ov
        )
        .unwrap();
    }
}

/// Detect and emit local multi-branch strain bubbles (anchor_left -> {b_1..b_m} -> anchor_right).
pub fn write_bubbles(path: &str, g: &Graph, m: &Mapped, rl: f64) -> usize {
    let nn = g.nodes.len();
    let k = g.k;
    let ns = if m.prof.is_empty() { 0 } else { m.prof[0].len() };
    let mut seen: HashSet<(u32, u32, Vec<u32>)> = HashSet::new();
    let mut rows: Vec<(u32, u32, Vec<u32>)> = Vec::new();

    for e in 0..2 * nn {
        let u = e >> 1;
        if !g.nodes[u].alive || g.adj[e].len() < 2 {
            continue;
        }
        // Group outgoing neighbors by their unique opposite target end
        let mut by_target: HashMap<u32, Vec<u32>> = HashMap::new();
        for &b in &g.adj[e] {
            let v = (b >> 1) as usize;
            if v == u || !g.nodes[v].alive {
                continue;
            }
            let opp = (b ^ 1) as usize;
            if g.adj[opp].len() == 1 {
                let tgt_end = g.adj[opp][0];
                let w = (tgt_end >> 1) as usize;
                if w != u && w != v && g.nodes[w].alive {
                    by_target.entry(tgt_end).or_default().push(v as u32);
                }
            }
        }
        let mut tkeys: Vec<u32> = by_target.keys().copied().collect();
        tkeys.sort_unstable();
        for tgt_end in tkeys {
            let mut br = by_target.remove(&tgt_end).unwrap();
            br.sort_unstable();
            br.dedup();
            if br.len() >= 2 {
                let w = tgt_end >> 1;
                let (a, c) = if (u as u32) <= w { (u as u32, w) } else { (w, u as u32) };
                let key = (a, c, br.clone());
                if seen.insert(key.clone()) {
                    rows.push(key);
                }
            }
        }
    }
    rows.sort_unstable();

    let mut w = BufWriter::with_capacity(4 << 20, File::create(path).unwrap());
    writeln!(
        w,
        "bubble_id\tleft_uid\tright_uid\tn_branches\tbranch_uids\tbranch_lens\tbranch_tot_cov\tbranch_sample_covs\tbranch_allele_freqs\tstem_sample_covs\tseq_sim"
    )
    .unwrap();
    for (bi, (lu, ru, br)) in rows.iter().enumerate() {
        let uids_s: Vec<String> = br.iter().map(|u| format!("u{}", u)).collect();
        let lens_s: Vec<String> = br.iter().map(|&u| g.nodes[u as usize].len().to_string()).collect();
        let tot_covs: Vec<String> = br.iter().map(|&u| format!("{:.2}", g.nodes[u as usize].cov())).collect();

        // Compute per-branch per-sample depths and per-sample allele frequencies
        let mut b_scovs: Vec<Vec<f64>> = Vec::with_capacity(br.len());
        for &u in br {
            let nd = &g.nodes[u as usize];
            let eff = (nd.nk as f64 + (rl - k as f64).max(0.0)).max(1.0);
            let sc: Vec<f64> = (0..ns).map(|s| m.prof[u as usize][s] as f64 / eff * rl).collect();
            b_scovs.push(sc);
        }
        let mut sample_sums = vec![0.0f64; ns];
        for sc in &b_scovs {
            for s in 0..ns {
                sample_sums[s] += sc[s];
            }
        }
        let scov_strs: Vec<String> = b_scovs
            .iter()
            .map(|sc| sc.iter().map(|v| format!("{:.2}", v)).collect::<Vec<_>>().join(","))
            .collect();
        let af_strs: Vec<String> = b_scovs
            .iter()
            .map(|sc| {
                (0..ns)
                    .map(|s| {
                        let f = if sample_sums[s] > 1e-9 { sc[s] / sample_sums[s] } else { 1.0 / br.len() as f64 };
                        format!("{:.4}", f)
                    })
                    .collect::<Vec<_>>()
                    .join(",")
            })
            .collect();

        let dl_eff = (g.nodes[*lu as usize].nk as f64 + (rl - k as f64).max(0.0)).max(1.0);
        let dr_eff = (g.nodes[*ru as usize].nk as f64 + (rl - k as f64).max(0.0)).max(1.0);
        let stem_str: String = (0..ns)
            .map(|s| {
                let d1 = m.prof[*lu as usize][s] as f64 / dl_eff * rl;
                let d2 = m.prof[*ru as usize][s] as f64 / dr_eff * rl;
                format!("{:.2}", 0.5 * (d1 + d2))
            })
            .collect::<Vec<_>>()
            .join(",");
        let mut min_sim = 1.0f64;
        for i in 0..br.len() {
            for j in (i + 1)..br.len() {
                let sim = crate::softflow::seq_similarity_proxy(&g.nodes[br[i] as usize].seq, &g.nodes[br[j] as usize].seq);
                if sim < min_sim {
                    min_sim = sim;
                }
            }
        }
        writeln!(
            w,
            "bub{}\tu{}\tu{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{:.4}",
            bi,
            lu,
            ru,
            br.len(),
            uids_s.join(";"),
            lens_s.join(";"),
            tot_covs.join(";"),
            scov_strs.join(";"),
            af_strs.join(";"),
            stem_str,
            min_sim
        )
        .unwrap();
    }
    rows.len()
}

/// Allocate homozygous core unitig reads strictly proportionally to per-strain frequency H_{k,s}
/// across all emitted strain paths sharing each core unitig C, guaranteeing exact conservation:
///   sum_{k in C} alloc_reads(C, k, s) == total_reads(C, s)  for every (C, s).
/// Writes `core_allocation.tsv` and returns updated `contigs.cov.tsv` rows.
pub fn allocate_homozygous_core(
    out_path: &str,
    g: &Graph,
    m: &Mapped,
    rl: f64,
    rec_names: &[String],
    rec_lens: &[usize],
    rec_uids: &[Vec<u32>],
    ext_freq: Option<&[(String, Vec<f64>)]>,
) -> (Vec<String>, usize, f64) {
    let n_rec = rec_names.len();
    let nn = g.nodes.len();
    let k = g.k;
    let ns = if m.prof.is_empty() { 0 } else { m.prof[0].len() };

    let mut uid_paths: Vec<Vec<usize>> = vec![Vec::new(); nn];
    for (pi, uids) in rec_uids.iter().enumerate() {
        let mut seen_u: Vec<u32> = uids.clone();
        seen_u.sort_unstable();
        seen_u.dedup();
        for u in seen_u {
            if (u as usize) < nn {
                uid_paths[u as usize].push(pi);
            }
        }
    }

    // Step 1: Estimate uncontaminated per-sample strain frequency H_{pi, s} from unique (non-shared) unitigs
    let mut uniq_reads: Vec<Vec<f64>> = vec![vec![0.0; ns]; n_rec];
    let mut uniq_eff: Vec<f64> = vec![0.0; n_rec];
    let mut all_reads: Vec<Vec<f64>> = vec![vec![0.0; ns]; n_rec];
    let mut all_eff: Vec<f64> = vec![0.0; n_rec];

    for u in 0..nn {
        if uid_paths[u].is_empty() {
            continue;
        }
        let eff = (g.nodes[u].nk as f64 + (rl - k as f64).max(0.0)).max(1.0);
        if uid_paths[u].len() == 1 {
            let pi = uid_paths[u][0];
            uniq_eff[pi] += eff;
            all_eff[pi] += eff;
            for s in 0..ns {
                let r = m.prof[u][s] as f64;
                uniq_reads[pi][s] += r;
                all_reads[pi][s] += r;
            }
        } else {
            for &pi in &uid_paths[u] {
                all_eff[pi] += eff;
                for s in 0..ns {
                    all_reads[pi][s] += m.prof[u][s] as f64;
                }
            }
        }
    }

    let mut h_freq: Vec<Vec<f64>> = vec![vec![0.0; ns]; n_rec];
    for pi in 0..n_rec {
        if uniq_eff[pi] > 0.0 {
            for s in 0..ns {
                h_freq[pi][s] = uniq_reads[pi][s] / uniq_eff[pi] * rl;
            }
        } else if all_eff[pi] > 0.0 {
            for s in 0..ns {
                h_freq[pi][s] = all_reads[pi][s] / all_eff[pi] * rl;
            }
        }
        // If external StrainSplit H_{k,s} matrix is provided, lock to highest-cosine strain row
        if let Some(ef) = ext_freq {
            if !ef.is_empty() {
                let norm_p = h_freq[pi].iter().map(|x| x * x).sum::<f64>().sqrt();
                let mut best_idx = 0usize;
                let mut best_cos = -1.0f64;
                for (ei, (_, ev)) in ef.iter().enumerate() {
                    let norm_e = ev.iter().map(|x| x * x).sum::<f64>().sqrt();
                    let cos = if norm_p > 1e-12 && norm_e > 1e-12 {
                        h_freq[pi].iter().zip(ev.iter()).map(|(a, b)| a * b).sum::<f64>() / (norm_p * norm_e)
                    } else {
                        0.0
                    };
                    if cos > best_cos {
                        best_cos = cos;
                        best_idx = ei;
                    }
                }
                h_freq[pi] = ef[best_idx].1.clone();
            }
        }
    }

    // Step 2: Allocate every shared homozygous core unitig strictly proportionally to H_{pi, s}
    let mut ctg_reads: Vec<Vec<f64>> = uniq_reads.clone();
    let mut ctg_eff: Vec<f64> = uniq_eff.clone();

    let mut w = BufWriter::with_capacity(4 << 20, File::create(out_path).unwrap());
    writeln!(
        w,
        "unitig_id\tunitig_len\tn_paths\tcontig\tsample\ttotal_core_reads\tstrain_freq_H\tweight_w\tallocated_core_reads"
    )
    .unwrap();

    let mut n_shared_core = 0usize;
    let mut max_cons_err = 0.0f64;
    for u in 0..nn {
        let ps = &uid_paths[u];
        if ps.len() < 2 {
            continue;
        }
        n_shared_core += 1;
        let ulen = g.nodes[u].len();
        let eff = (g.nodes[u].nk as f64 + (rl - k as f64).max(0.0)).max(1.0);
        for &pi in ps {
            ctg_eff[pi] += eff;
        }
        for s in 0..ns {
            let tot_r = m.prof[u][s] as f64;
            let denom: f64 = ps.iter().map(|&pi| h_freq[pi][s]).sum();
            let mut sum_alloc = 0.0f64;
            for &pi in ps {
                let wt = if denom > 1e-12 {
                    h_freq[pi][s] / denom
                } else {
                    1.0 / (ps.len() as f64)
                };
                let alloc = tot_r * wt;
                sum_alloc += alloc;
                ctg_reads[pi][s] += alloc;
                writeln!(
                    w,
                    "u{}\t{}\t{}\t{}\tS{}\t{:.6}\t{:.6}\t{:.8}\t{:.6}",
                    u,
                    ulen,
                    ps.len(),
                    rec_names[pi],
                    s + 1,
                    tot_r,
                    h_freq[pi][s],
                    wt,
                    alloc
                )
                .unwrap();
            }
            let err = (sum_alloc - tot_r).abs();
            if err > max_cons_err {
                max_cons_err = err;
            }
        }
    }

    // Step 3: Build updated proportionally-conserved contigs.cov.tsv rows
    let mut cov_rows = Vec::with_capacity(n_rec);
    for pi in 0..n_rec {
        let e = ctg_eff[pi].max(1.0);
        let d_strs: Vec<String> = (0..ns)
            .map(|s| format!("{:.3}", ctg_reads[pi][s] / e * rl))
            .collect();
        cov_rows.push(format!("{}\t{}\t{}", rec_names[pi], rec_lens[pi], d_strs.join("\t")));
    }

    (cov_rows, n_shared_core, max_cons_err)
}


/// Write canonical GFA v1.0 with S, L, and P lines (1-to-1 contig paths from ex.paths + single-node contigs).
pub fn write_gfa_with_paths(
    path: &str,
    g: &Graph,
    m: &Mapped,
    rl: f64,
    gfa_paths: &[(String, Vec<(u32, bool)>, Vec<u32>)],
) -> usize {
    write_gfa(path, g, m, rl);
    if gfa_paths.is_empty() {
        return 0;
    }
    let file = std::fs::OpenOptions::new().append(true).open(path).unwrap();
    let mut w = BufWriter::new(file);
    let mut n_p = 0usize;
    for (name, nodes, ovls) in gfa_paths {
        if nodes.is_empty() {
            continue;
        }
        let segs: Vec<String> = nodes
            .iter()
            .map(|&(u, rev)| format!("u{}{}", u, if rev { "-" } else { "+" }))
            .collect();
        let cigar = if nodes.len() == 1 {
            "*".to_string()
        } else {
            let mut cs = Vec::with_capacity(nodes.len() - 1);
            for i in 0..nodes.len() - 1 {
                let ov = ovls.get(i).copied().unwrap_or(g.k.saturating_sub(1) as u32);
                if ov == GAP {
                    cs.push("0M".to_string());
                } else {
                    cs.push(format!("{}M", ov));
                }
            }
            cs.join(",")
        };
        writeln!(w, "P\t{}\t{}\t{}", name, segs.join(","), cigar).unwrap();
        n_p += 1;
    }
    n_p
}

/// Write per-sample unitig fragment counts, aligned reads, edge-trimmed/full base depth (m0_mapper),
/// and raw m.prof read-touch counts to unitig_prof.tsv.
pub fn write_unitig_prof(path: &str, g: &Graph, m: &Mapped, rl: f64, m0: Option<&M0Profile>) -> usize {
    let mut w = BufWriter::with_capacity(4 << 20, File::create(path).unwrap());
    let k = g.k;
    let ns = if m.prof.is_empty() { 0 } else { m.prof[0].len() };
    let mean_ins = m0
        .map(|p| if p.insert_med.is_empty() { 350.0 } else { p.insert_med.iter().sum::<f64>() / p.insert_med.len() as f64 })
        .unwrap_or(350.0);
    let mean_r = m0
        .map(|p| if p.mean_rl.is_empty() { rl } else { p.mean_rl.iter().sum::<f64>() / p.mean_rl.len() as f64 })
        .unwrap_or(rl);
    let edge_trim = m0.map(|p| p.edge_trim).unwrap_or(75);

    let mut hdr = vec![
        "unitig_id".to_string(),
        "len".to_string(),
        "nk".to_string(),
        "eff_len".to_string(),
        "eff_frag_len".to_string(),
        "kmer_cov".to_string(),
    ];
    for s in 0..ns { hdr.push(format!("frags_s{}", s)); }
    for s in 0..ns { hdr.push(format!("reads_s{}", s)); }
    for s in 0..ns { hdr.push(format!("depth_s{}", s)); }
    for s in 0..ns { hdr.push(format!("full_depth_s{}", s)); }
    for s in 0..ns { hdr.push(format!("touch_reads_s{}", s)); }
    for s in 0..ns { hdr.push(format!("touch_depth_s{}", s)); }
    writeln!(w, "{}", hdr.join("\t")).unwrap();

    let mut n_written = 0usize;
    for (u, nd) in g.nodes.iter().enumerate() {
        if !nd.alive {
            continue;
        }
        let ulen = nd.len();
        let eff = (nd.nk as f64 + (rl - k as f64).max(0.0)).max(1.0);
        let eff_frag = (ulen as f64 + mean_ins - 2.0 * mean_r).max(1.0);
        let trim = if ulen > 2 * edge_trim { edge_trim } else { 0 };
        let tlen = (ulen - 2 * trim).max(1) as f64;
        let flen = ulen.max(1) as f64;
        write!(w, "u{}\t{}\t{}\t{:.2}\t{:.2}\t{:.3}", u, ulen, nd.nk, eff, eff_frag, nd.cov()).unwrap();
        if let Some(p) = m0 {
            for s in 0..ns { write!(w, "\t{}", p.frags[u][s]).unwrap(); }
            for s in 0..ns { write!(w, "\t{}", p.reads[u][s]).unwrap(); }
            let td = p.u_tden.get(u).copied().unwrap_or(tlen).max(1.0);
            let fd = p.u_fden.get(u).copied().unwrap_or(flen).max(1.0);
            for s in 0..ns { write!(w, "\t{:.4}", p.trim_bp[u][s] as f64 / td).unwrap(); }
            for s in 0..ns { write!(w, "\t{:.4}", p.full_bp[u][s] as f64 / fd).unwrap(); }
        } else {
            for s in 0..ns { write!(w, "\t{}", (m.prof[u][s] * 0.5).round() as u64).unwrap(); }
            for s in 0..ns { write!(w, "\t{}", m.prof[u][s].round() as u64).unwrap(); }
            for s in 0..ns { write!(w, "\t{:.4}", m.prof[u][s] as f64 / eff * rl).unwrap(); }
            for s in 0..ns { write!(w, "\t{:.4}", m.prof[u][s] as f64 / eff * rl).unwrap(); }
        }
        for s in 0..ns { write!(w, "\t{}", m.prof[u][s].round() as u64).unwrap(); }
        for s in 0..ns { write!(w, "\t{:.4}", m.prof[u][s] as f64 / eff * rl).unwrap(); }
        writeln!(w).unwrap();
        n_written += 1;
    }
    n_written
}

/// Write deterministic per-sample unitig end-pair links (m.sample_links + optional 95%-id m0_mapper PE links).
pub fn write_unitig_links(path: &str, m: &Mapped, m0: Option<&M0Profile>) -> usize {
    let mut w = BufWriter::with_capacity(4 << 20, File::create(path).unwrap());
    let ns = m.sample_links.len();
    let mut hdr = vec![
        "end_a".to_string(),
        "end_b".to_string(),
        "u_a".to_string(),
        "side_a".to_string(),
        "u_b".to_string(),
        "side_b".to_string(),
        "total_links".to_string(),
    ];
    for s in 0..ns { hdr.push(format!("links_s{}", s)); }
    if m0.is_some() {
        hdr.push("pe95_total".to_string());
        for s in 0..ns { hdr.push(format!("pe95_s{}", s)); }
    }
    writeln!(w, "{}", hdr.join("\t")).unwrap();
    let mut key_set: HashSet<u64> = m.links.keys().copied().collect();
    if let Some(p) = m0 {
        for sm in &p.pe_links {
            for &k in sm.keys() {
                key_set.insert(k);
            }
        }
    }
    let mut keys: Vec<u64> = key_set.into_iter().collect();
    keys.sort_unstable();
    for key in &keys {
        let tot = m.links.get(key).copied().unwrap_or(0);
        let ea = (*key >> 32) as u32;
        let eb = (*key & 0xFFFF_FFFF) as u32;
        write!(w, "{}\t{}\tu{}\t{}\tu{}\t{}\t{}", ea, eb, ea >> 1, ea & 1, eb >> 1, eb & 1, tot).unwrap();
        for s in 0..ns {
            let v = m.sample_links[s].get(key).copied().unwrap_or(0);
            write!(w, "\t{}", v).unwrap();
        }
        if let Some(p) = m0 {
            let pe_tot: u32 = (0..ns).map(|s| p.pe_links[s].get(key).copied().unwrap_or(0)).sum();
            write!(w, "\t{}", pe_tot).unwrap();
            for s in 0..ns {
                let v = p.pe_links[s].get(key).copied().unwrap_or(0);
                write!(w, "\t{}", v).unwrap();
            }
        }
        writeln!(w).unwrap();
    }
    keys.len()
}

pub fn write_m0_meta(path: &str, g: &Graph, m0: &M0Profile) {
    let ins: Vec<String> = m0.insert_med.iter().map(|x| format!("{:.2}", x)).collect();
    let rls: Vec<String> = m0.mean_rl.iter().map(|x| format!("{:.2}", x)).collect();
    let txt = format!(
        "{{\n  \"k\": {},\n  \"nsamples\": {},\n  \"min_id\": {:.4},\n  \"edge_trim\": {},\n  \"insert_med\": [{}],\n  \"mean_rl\": [{}]\n}}\n",
        g.k, m0.insert_med.len(), m0.min_id, m0.edge_trim, ins.join(", "), rls.join(", ")
    );
    std::fs::write(path, txt).unwrap();
}


/// Write contig-level fragment counts, aligned reads, and edge-trimmed base depth (contigs_m0.cov.tsv).
pub fn write_contigs_m0_cov(path: &str, recs: &[(String, Vec<u8>)], m0: &M0Profile) -> usize {
    let mut w = BufWriter::with_capacity(4 << 20, File::create(path).unwrap());
    let ns = m0.insert_med.len();
    let mean_ins = if ns > 0 { m0.insert_med.iter().sum::<f64>() / ns as f64 } else { 350.0 };
    let mean_r = if ns > 0 { m0.mean_rl.iter().sum::<f64>() / ns as f64 } else { 150.0 };
    let mut hdr = vec!["contig".to_string(), "len".to_string(), "eff_frag_len".to_string()];
    for s in 0..ns { hdr.push(format!("frags_s{}", s)); }
    for s in 0..ns { hdr.push(format!("reads_s{}", s)); }
    for s in 0..ns { hdr.push(format!("depth_s{}", s)); }
    writeln!(w, "{}", hdr.join("\t")).unwrap();
    for (ci, (nm, seq)) in recs.iter().enumerate() {
        let clen = seq.len();
        let eff_frag = (clen as f64 + mean_ins - 2.0 * mean_r).max(1.0);
        let trim = if clen > 2 * m0.edge_trim { m0.edge_trim } else { 0 };
        let tlen = (clen - 2 * trim).max(1) as f64;
        write!(w, "{}\t{}\t{:.2}", nm, clen, eff_frag).unwrap();
        for s in 0..ns { write!(w, "\t{}", m0.ctg_frags[ci][s]).unwrap(); }
        for s in 0..ns { write!(w, "\t{}", m0.ctg_reads[ci][s]).unwrap(); }
        for s in 0..ns { write!(w, "\t{:.4}", m0.ctg_trim_bp[ci][s] as f64 / tlen).unwrap(); }
        writeln!(w).unwrap();
    }
    recs.len()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::{Graph, Node};

    #[test]
    fn test_m0_gfa_paths_prof_links_bubbles() {
        let g = Graph {
            nodes: vec![
                Node { seq: vec![0; 150], sum: 320.0, nk: 32, alive: true, prof: Vec::new() },
                Node { seq: vec![1; 140], sum: 220.0, nk: 22, alive: true, prof: Vec::new() },
                Node { seq: vec![2; 140], sum: 110.0, nk: 22, alive: true, prof: Vec::new() },
                Node { seq: vec![3; 160], sum: 420.0, nk: 42, alive: true, prof: Vec::new() },
            ],
            adj: vec![
                vec![], vec![2, 4], // u0: side 1 -> u1(s0), u2(s0)
                vec![1], vec![6],   // u1: side 0 -> u0(s1), side 1 -> u3(s0)
                vec![1], vec![6],   // u2: side 0 -> u0(s1), side 1 -> u3(s0)
                vec![3, 5], vec![], // u3: side 0 -> u1(s1), u2(s1)
            ],
            k: 119,
            uloc: Vec::new(),
            unk: Vec::new(),
        };
        let k01 = crate::paths::lkey(1, 2);
        let k13 = crate::paths::lkey(3, 6);
        let mut links = HashMap::new();
        links.insert(k01, 15);
        links.insert(k13, 9);
        let mut s0 = HashMap::new();
        s0.insert(k01, 10);
        s0.insert(k13, 4);
        let mut s1 = HashMap::new();
        s1.insert(k01, 5);
        s1.insert(k13, 5);
        let m = Mapped {
            prof: vec![
                vec![20.0, 10.0],
                vec![12.0, 6.0],
                vec![8.0, 4.0],
                vec![25.0, 12.0],
            ],
            links,
            sample_links: vec![s0, s1],
            bp_prof: vec![
                vec![600.0, 300.0],
                vec![400.0, 200.0],
                vec![200.0, 100.0],
                vec![800.0, 400.0],
            ],
        };
        let dir = std::env::temp_dir().join("bm_graph_m0_unit_test");
        let _ = std::fs::create_dir_all(&dir);
        let gfa_p = dir.join("unitig_graph.gfa");
        let prof_p = dir.join("unitig_prof.tsv");
        let lk_p = dir.join("unitig_links.tsv");
        let bub_p = dir.join("bubbles.tsv");

        let paths = vec![
            ("ctg0_len300".to_string(), vec![(0, false), (1, false), (3, true)], vec![118, GAP]),
            ("ctg1_len140_node".to_string(), vec![(2, false)], vec![]),
        ];
        let np = write_gfa_with_paths(gfa_p.to_str().unwrap(), &g, &m, 150.0, &paths);
        let nu = write_unitig_prof(prof_p.to_str().unwrap(), &g, &m, 150.0, None);
        let nl = write_unitig_links(lk_p.to_str().unwrap(), &m, None);
        let nb = write_bubbles(bub_p.to_str().unwrap(), &g, &m, 150.0);
        assert_eq!(np, 2);
        assert_eq!(nu, 4);
        assert_eq!(nl, 2);
        assert_eq!(nb, 1);

        let gfa_txt = std::fs::read_to_string(&gfa_p).unwrap();
        assert!(gfa_txt.contains("P\tctg0_len300\tu0+,u1+,u3-\t118M,0M\n"));
        assert!(gfa_txt.contains("P\tctg1_len140_node\tu2+\t*\n"));

        let lk_txt = std::fs::read_to_string(&lk_p).unwrap();
        let lk_lines: Vec<&str> = lk_txt.lines().collect();
        assert_eq!(lk_lines.len(), 3);
        for l in &lk_lines[1..] {
            let cols: Vec<&str> = l.split('\t').collect();
            let tot: u32 = cols[6].parse().unwrap();
            let sum: u32 = cols[7].parse::<u32>().unwrap() + cols[8].parse::<u32>().unwrap();
            assert_eq!(tot, sum);
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}
