// FlowRASM v4.0 (rasm_v4): Pure std-only Rust, 100% byte-exact deterministic (4t == 2t), low-RAM,
// deduplicated multi-k colored de Bruijn metagenome assembler.
// Builds on FlowRASM rasm_v2 (from the rasm v1 raw assembler), porting output-neutral
// deterministic unitig.rs, bigalloc/mem/table memory reductions, and gapfill v2 k=31/21 lookahead,
// adding FlowRASM v4.0 duplication elimination (claimed wall,
// trailing repeat-overhang trim, post-gapfill piece dedup, strain-safe exact-31mer containment)
// and guarded low-depth 0-fork k=17 valley rescue.
#![allow(dead_code)]
mod bigalloc;
mod ec;
mod gapfill;
mod gpu;
mod graph;
mod io;
mod kmer;
mod local_bin;
mod m0_mapper;
mod m3_m5;
mod pe_scaffold;
mod residual_asm;
mod mem;
mod partition_compact;
mod paths;
mod peel;
mod polish;
mod readpath_gc;
mod retire;
mod softflow;
mod table;
use crate::table::collect_threaded_alive;
mod unified_flow;
mod unitig;

use graph::{build_graph, Graph};
use io::{load_reads_full, load_reads_threads, write_fasta, EcUndoLog, FlatSeqs, Reads};
use kmer::Kctx;
use paths::{map_reads_graph, Extender, Mapped, Params};
use std::collections::{HashMap, HashSet};
use std::time::Instant;
use retire::{retire_interior_reads, RetiredPool};
use table::{build_table_ex_ram_flat_ret, for_kmers};
use unitig::build_unitigs;

#[global_allocator]
static ALLOC: bigalloc::BigMmap = bigalloc::BigMmap;

pub struct Opts {
    pub out: String,
    pub threads: usize,
    pub klist: Vec<usize>,
    pub min_count: u32,
    pub bubble_ratio: f64,
    pub low_ratio: f64,
    pub min_out: usize,
    pub params: Params,
    pub no_paths: bool,
    pub no_polish: bool,
    pub no_write_contigs: bool,
    pub max_trim: usize,
    pub dump_stages: bool,
    pub no_mercy: bool,
    pub fast: bool,
    pub mercy_first_only: bool,
    pub mercy_skip_last: bool,
    pub mercy_llr_min: f64,
    pub mercy_abstain: bool,
    pub threaded_jump: bool,
    pub peel: bool,
    pub no_m0_map: bool,
    pub multihop_junc: bool,
    pub stitch_dead: bool,
    pub stitch_llr_min: f64,
    pub stitch_2read: bool,
    pub force_cpu: bool,
    pub junc_sup: usize,
    pub gf2: bool,
    pub gf_lowk17: bool,
    pub piece_dedup: bool,
    pub contain_dedup: bool,
    pub ec: bool,
    pub ec_k: usize,
    pub ec_passes: usize,
    pub ec_trim: bool,
    pub map_fallback: bool,
    pub local_bin: bool,
    pub dump_gfa: bool,
    pub no_readpaths: bool,
    pub m0_min_id: f64,
    pub m0_edge_trim: usize,
    pub pairs: Vec<(String, String)>,
    pub interleaved: Vec<String>,
    pub max_bases: usize,
    pub max_ram_gb: f64,
    pub bloom_prefilter: bool,
    pub retire_interior: bool,
    pub prune_k31_dust: bool,
    pub k31_live_bp: usize,
    pub k31_live_cov: f64,
    pub strain_freq: Option<String>,
    pub save_graph: Option<String>,
    pub load_graph: Option<String>,
    pub unitig_emb: Option<String>,
    pub soft_bins: Option<String>,
    pub diploid_mode: softflow::DiploidMode,
    pub bubble_lrt: bool,
    pub resolve_per_bin: bool,
    pub polish_strains: bool,
    pub no_pe_scaffold: bool,
    pub lowcov_pe_chain: bool,
    pub pop_microdiv_bubbles: bool,
    pub residual_string_asm: bool,
    pub unified_flow: bool,
    pub lossless_unitigs: bool,
    pub comp_repeat_flow: bool,
    pub strain_neg_min_g: f64,
    pub fork_priors: Option<String>,
    pub strain_neg_out: Option<String>,
}

fn arg_val(args: &[String], name: &str) -> Option<String> {
    args.iter().position(|a| a == name).map(|i| args[i + 1].clone())
}

/// Deterministic, strictly strain-safe exact-31mer containment dedup:
/// processes contigs longest-first and drops a shorter contig ONLY if >=95% of its stride-8 canonical
/// 31-mers are ALREADY present in strictly longer kept contigs (at 99% ANI only ~73% match; at 99.5% ~85.6%).
fn containment_dedup(
    recs: Vec<(String, Vec<u8>)>,
    rec_tags: &[Option<String>],
    cov_rows: Vec<String>,
    path_rows_map: &HashMap<String, String>,
    gfa_paths: Vec<(String, Vec<(u32, bool)>, Vec<u32>)>,
    trim_left: Vec<usize>,
) -> (Vec<(String, Vec<u8>)>, Vec<String>, Vec<String>, Vec<(String, Vec<(u32, bool)>, Vec<u32>)>, Vec<usize>, usize, usize) {
    let n = recs.len();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| recs[b].1.len().cmp(&recs[a].1.len()).then(recs[a].0.cmp(&recs[b].0)));
    let c31 = Kctx::new(31);
    const STRIDE: usize = 8;
    let mut seen_global: HashSet<u64> = HashSet::with_capacity(recs.iter().map(|r| r.1.len() / STRIDE).sum());
    let mut seen_by_tag: HashMap<String, HashSet<u64>> = HashMap::new();
    let mut keep = vec![true; n];
    let mut n_drop = 0usize;
    let mut bp_drop = 0usize;
    let mut kbuf: Vec<u64> = Vec::new();
    for &i in &order {
        let seq = &recs[i].1;
        kbuf.clear();
        for_kmers::<1, _>(seq, &c31, |p, x| {
            if p % STRIDE == 0 {
                kbuf.push(x.canon().0 .0[0]);
            }
        });
        if let Some(ref tag) = rec_tags[i] {
            let seen_t = seen_by_tag.entry(tag.clone()).or_default();
            if kbuf.len() >= 15 {
                let hit = kbuf.iter().filter(|k| seen_t.contains(k)).count();
                if hit * 100 >= kbuf.len() * 95 {
                    keep[i] = false;
                    n_drop += 1;
                    bp_drop += seq.len();
                    continue;
                }
            }
            for &k in &kbuf {
                seen_t.insert(k);
            }
        } else {
            if kbuf.len() >= 15 {
                let hit = kbuf.iter().filter(|k| seen_global.contains(k)).count();
                if hit * 100 >= kbuf.len() * 95 {
                    keep[i] = false;
                    n_drop += 1;
                    bp_drop += seq.len();
                    continue;
                }
            }
            for &k in &kbuf {
                seen_global.insert(k);
            }
        }
    }
    let mut out_recs = Vec::with_capacity(n - n_drop);
    let mut out_cov = Vec::with_capacity(n - n_drop);
    let mut out_paths = Vec::with_capacity(path_rows_map.len());
    let mut out_gfa_paths = Vec::with_capacity(n - n_drop);
    let mut out_trim_left = Vec::with_capacity(n - n_drop);
    for i in 0..n {
        if keep[i] {
            let nm = &recs[i].0;
            if let Some(pr) = path_rows_map.get(nm) {
                out_paths.push(pr.clone());
            }
            out_recs.push(recs[i].clone());
            out_cov.push(cov_rows[i].clone());
            out_gfa_paths.push(gfa_paths[i].clone());
            out_trim_left.push(trim_left.get(i).copied().unwrap_or(0));
        }
    }
    (out_recs, out_cov, out_paths, out_gfa_paths, out_trim_left, n_drop, bp_drop)
}

fn stage<const N: usize>(
    reads: &mut Reads,
    ec_undo: &EcUndoLog,
    retired_pool: &mut RetiredPool,
    pseudo: FlatSeqs,
    junc: FlatSeqs,
    thr_in: Vec<(u32, u16, u16)>,
    prev_k: usize,
    k: usize,
    last: bool,
    est: usize,
    o: &Opts,
) -> (FlatSeqs, FlatSeqs, Vec<(u32, u16, u16)>, usize) {
    let t0 = Instant::now();
    let do_mercy = !o.no_mercy && (!o.mercy_first_only || prev_k == k) && (!o.mercy_skip_last || !last) && (!o.fast || k < 73);
    let ram_cap_gb = if o.max_ram_gb > 0.0 { o.max_ram_gb } else { mem::host_ram_gb() };
    let est_kmers = if est > 0 { est } else { (reads.nbases / 6).max(1 << 20) };
    let mode_est = table::TableMode::for_k::<N>(k, junc.is_empty() && pseudo.is_empty());
    let est_table_bytes = est_kmers.saturating_mul(118) / 100 * mode_est.bytes_per_slot::<N>();
    let est_reads_bytes = (reads.nbases / 4).saturating_add(reads.n().saturating_mul(16));
    let est_ugraph_bytes = (est_kmers / 20).saturating_mul(48);
    let cap_bytes = (ram_cap_gb * 0.80 * 1_073_741_824.0) as usize;
    // k <= 21 uses 8 B/slot Packed64 (more compact and 3x faster than 370M short k=21 minimizer segments);
    // k >= 31 uses BCALM2-style minimizer-partitioned compaction (cuts k=31..119 live footprint by 5x-8x!).
    let use_partitioned = k >= 31
        && !o.threaded_jump
        && thr_in.is_empty()
        && retired_pool.is_empty()
        && est_table_bytes.saturating_add(est_reads_bytes).saturating_add(est_ugraph_bytes) > cap_bytes;

    let (mut g, nsolid, keep_t): (Graph, usize, Option<table::FTable<N>>) = if use_partitioned {
        drop(thr_in);
        retired_pool.drop_k(k);
        let (gp, ns) = partition_compact::build_graph_partitioned::<N>(
            reads, pseudo, junc, prev_k, k, o.min_count, o.threads, do_mercy, o.junc_sup, est,
            o.mercy_llr_min, o.mercy_abstain, ram_cap_gb,
        );
        mem::log(&format!("k={} partitioned", k));
        (gp, ns, None)
    } else {
        let use_gpu = !o.force_cpu && gpu::available() && reads.bases() >= 20_000_000 && thr_in.is_empty() && retired_pool.is_empty();
        let mut t = if use_gpu {
            let pv = pseudo.to_vecs();
            let jv = junc.to_vecs();
            drop(pseudo);
            drop(junc);
            gpu::build_table_gpu_ex::<N>(
                reads, pv, jv, prev_k, k, o.min_count, o.threads, do_mercy, o.junc_sup, est,
                o.mercy_llr_min, o.mercy_abstain,
            )
            .expect("Metal GPU build_table_gpu_ex failed (pass --cpu to force CPU counting)")
        } else {
            let rp_opt = if retired_pool.is_empty() { None } else { Some(&*retired_pool) };
            build_table_ex_ram_flat_ret::<N>(
                reads, pseudo, junc, &thr_in, prev_k, k, o.min_count, o.threads, do_mercy, o.junc_sup, est,
                o.mercy_llr_min, o.mercy_abstain, o.max_ram_gb, o.bloom_prefilter, rp_opt,
            )
        };
        drop(thr_in);
        retired_pool.drop_k(k);
        let ns = t.n_kmers();
        mem::log(&format!("k={} table", k));
        let mut ug = build_unitigs::<N>(&mut t, o.threads, false);
        mem::log(&format!("k={} table+unitigs", k));
        let gp: Graph = build_graph::<N>(&t, &mut ug, o.threads);
        drop(ug);
        let kt = if !last && o.threaded_jump { Some(t) } else { drop(t); mem::relief(); None };
        (gp, ns, kt)
    };
    eprintln!("[k={}] built graph: {} nodes {} edges", k, g.nodes.len(), g.n_edges());
    eprintln!("[k={}] graph {} nodes after compaction ({:.1}s)", k, g.nodes.len(), t0.elapsed().as_secs_f64());
    if o.lossless_unitigs {
        g.clean_lossless();
    } else {
        let rounds = if o.pop_microdiv_bubbles { 10 } else { 6 };
        g.clean_ex(rounds, o.bubble_ratio, o.low_ratio, o.pop_microdiv_bubbles);
    }
    let stitched_spans = if o.stitch_dead && k >= 21 && (!o.fast || prev_k == k || last) {
        let ts = Instant::now();
        let (nsj, spans) = g.stitch_dead_ends_with_spans(reads, o.threads, o.stitch_llr_min, o.stitch_2read);
        if nsj > 0 {
            eprintln!("[k={}] stitch-dead-ends: merged {} dead-end pairs -> {} nodes ({:.2}s)", k, nsj, g.nodes.len(), ts.elapsed().as_secs_f64());
        }
        spans
    } else {
        io::FxHashMap::default()
    };
    let nseq: usize = g.nodes.iter().map(|x| x.len()).sum();
    if o.dump_stages {
        let recs: Vec<(String, Vec<u8>)> = g
            .nodes
            .iter()
            .enumerate()
            .filter(|(_, x)| x.len() >= 200)
            .map(|(i, x)| (format!("k{}n{}_cov{:.1}", k, i, x.cov()), x.seq.clone()))
            .collect();
        write_fasta(&format!("{}/stage_k{}.fa", o.out, k), &recs);
    }
    eprintln!("[k={}] cleaned edges {}", k, g.n_edges());
    eprintln!("[k={}] cleaned: {} nodes, {} bp ({:.1}s)", k, g.nodes.len(), nseq, t0.elapsed().as_secs_f64());
    if !last {
        if o.prune_k31_dust && k == 31 {
            g.prune_k31_live_components_and_reads(reads, o.k31_live_bp, o.k31_live_cov, o.threads, o.max_ram_gb);
        }
        let mut ps = FlatSeqs::default();
        for x in &g.nodes {
            if x.alive && x.len() > k {
                ps.push(&x.seq);
            }
        }
        let kn = o.klist.iter().copied().find(|&x| x > k).unwrap_or(k);
        let mut js = FlatSeqs::default();
        let need_ext = kn.saturating_sub(1);
        for a in 0..g.adj.len() {
            let (ua, sa) = (a >> 1, a & 1);
            if !g.nodes[ua].alive {
                continue;
            }
            for &b in &g.adj[a] {
                let b = b as usize;
                if !o.multihop_junc && b < a {
                    continue;
                }
                let (ub, sb) = (b >> 1, b & 1);
                if !g.nodes[ub].alive {
                    continue;
                }
                let sa_seq = g.oseq(ua, sa == 0);
                let sb_seq = g.oseq(ub, sb == 1);
                let ta = &sa_seq[sa_seq.len().saturating_sub(need_ext)..];
                let hb_end = (k - 1 + need_ext).min(sb_seq.len());
                if hb_end <= k - 1 {
                    continue;
                }
                let added = hb_end - (k - 1);
                if !o.multihop_junc || (added >= need_ext && ta.len() >= need_ext) {
                    if b < a {
                        continue;
                    }
                    let mut j = ta.to_vec();
                    j.extend_from_slice(&sb_seq[k - 1..hb_end]);
                    js.push(&j);
                } else {
                    // Multi-hop bounded DFS right across short nodes (< kn) so L -> M -> R spans full kn-mers!
                    // Only emit from edges where ua is long enough (or b >= a when both short) to avoid duplicates.
                    if ta.len() < need_ext && b < a {
                        continue;
                    }
                    let mut base = ta.to_vec();
                    base.extend_from_slice(&sb_seq[k - 1..hb_end]);
                    if added >= need_ext {
                        js.push(&base);
                        continue;
                    }
                    // Extend right from exit end of ub: exit_end = 2*ub + (sb ^ 1)
                    let mut stack: Vec<(usize, usize, usize, Vec<u8>)> = vec![(2 * ub + (sb ^ 1), added, 1, base)];
                    let mut emitted = 0usize;
                    while let Some((cur_exit, cur_add, depth, cur_seq)) = stack.pop() {
                        if cur_add >= need_ext || depth >= 6 || g.adj[cur_exit].is_empty() || g.adj[cur_exit].len() > 3 {
                            if cur_seq.len() >= kn {
                                js.push(&cur_seq);
                                emitted += 1;
                                if emitted >= 4 {
                                    break;
                                }
                            }
                            continue;
                        }
                        for &nb_e in g.adj[cur_exit].iter().rev() {
                            let nb_e = nb_e as usize;
                            let (un, sn) = (nb_e >> 1, nb_e & 1);
                            if !g.nodes[un].alive || un == ua {
                                continue;
                            }
                            let sn_seq = g.oseq(un, sn == 1);
                            let rem = need_ext.saturating_sub(cur_add);
                            let take = (k - 1 + rem).min(sn_seq.len());
                            if take <= k - 1 {
                                continue;
                            }
                            let mut nxt = cur_seq.clone();
                            nxt.extend_from_slice(&sn_seq[k - 1..take]);
                            stack.push((2 * un + (sn ^ 1), cur_add + (take - (k - 1)), depth + 1, nxt));
                        }
                    }
                }
            }
        }
        let thr_next = if o.threaded_jump {
            let tt = Instant::now();
            let t_ref = keep_t.as_ref().unwrap();
            let tv = collect_threaded_alive::<N>(t_ref, &g, reads, kn, o.threads);
            eprintln!("[k={}] threaded-jump: {} clean read spans >= {} ({:.2}s)", k, tv.len(), kn, tt.elapsed().as_secs_f64());
            tv
        } else {
            Vec::new()
        };
        if o.retire_interior && k >= 31 && k <= 73 {
            let future_ks: Vec<usize> = o.klist.iter().copied().filter(|&fk| fk > k).collect();
            retire_interior_reads(&g, reads, retired_pool, k, &future_ks, o.threads);
        }
        drop(keep_t);
        drop(g);
        mem::relief();
        eprintln!("[k={}] pseudo-reads: {} nodes + {} read-verified junctions for next k={}", k, ps.len(), js.len(), kn);
        return (ps, js, thr_next, nsolid);
    }
    let recs: Vec<(String, Vec<u8>)> = g
        .nodes
        .iter()
        .enumerate()
        .filter(|(_, x)| x.len() >= o.min_out)
        .map(|(i, x)| (format!("n{}_len{}_cov{:.1}", i, x.len(), x.cov()), x.seq.clone()))
        .collect();
    write_fasta(&format!("{}/nodes.fa", o.out), &recs);
    reads.active_pair.clear();
    reads.retired_read.clear();
    *retired_pool = RetiredPool::default();
    if o.no_paths {
        if o.dump_gfa || o.local_bin || o.save_graph.is_some() {
            reads.drop_qual();
            mem::relief();
            let m = map_reads_graph::<N>(&g, &stitched_spans, reads, o.threads, o.map_fallback);
            drop(stitched_spans);
            mem::relief();
            let rl = reads.read_len as f64;
            if let Some(ref sp) = o.save_graph {
                softflow::save_graph_ckpt(sp, &g, &m, reads.read_len, reads.nsamples);
                eprintln!("[ckpt] saved graph checkpoint ({} nodes, {} links) -> {}", g.nodes.len(), m.links.len(), sp);
            }
            {
                local_bin::write_gfa(&format!("{}/unitig_graph.gfa", o.out), &g, &m, rl);
                let m0_prof = if !o.no_m0_map {
                    reads.apply_undo(ec_undo);
                    Some(m0_mapper::map_reads_m0_ex(&g, &[], &[], &[], reads, o.threads, o.m0_min_id, o.m0_edge_trim, o.fast))
                } else {
                    None
                };
                if let Some(ref mp) = m0_prof {
                    local_bin::write_m0_meta(&format!("{}/m0_meta.json", o.out), &g, mp);
                }
                let n_u = local_bin::write_unitig_prof(&format!("{}/unitig_prof.tsv", o.out), &g, &m, rl, m0_prof.as_ref());
                let n_lk = local_bin::write_unitig_links(&format!("{}/unitig_links.tsv", o.out), &m, m0_prof.as_ref());
                let n_bub = local_bin::write_bubbles(&format!("{}/bubbles.tsv", o.out), &g, &m, rl);
                eprintln!("[m0-emit] (--no-paths) unitig_graph.gfa, unitig_prof.tsv ({}), unitig_links.tsv ({}), bubbles.tsv ({})", n_u, n_lk, n_bub);
                if !o.no_readpaths { readpath_gc::emit_unitig_readpaths_ex(&g, reads, &o.out, o.threads, o.fast); }
                if o.bubble_lrt || o.strain_neg_out.is_some() {
                    let m3 = m3_m5::classify_bubbles_lrt(
                        &mut g,
                        &m,
                        Some(&format!("{}/bubbles_lrt.tsv", o.out)),
                        !o.lossless_unitigs,
                    );
                    let neg_path = o
                        .strain_neg_out
                        .clone()
                        .unwrap_or_else(|| format!("{}/strain_neg_pairs.tsv", o.out));
                    let n_neg = unified_flow::emit_strain_neg_pairs(&m3, &neg_path, o.strain_neg_min_g);
                    eprintln!(
                        "[m3-lrt] (--no-paths) bubbles={} strain_diff={} strain_phase={} strain_neg={} -> {}",
                        m3.bubbles.len(), m3.n_diff, m3.n_phase, n_neg, neg_path
                    );
                }
            }
        }
        return (FlatSeqs::default(), FlatSeqs::default(), Vec::new(), 0);
    }
    reads.drop_qual();
    mem::relief();
    let m = map_reads_graph::<N>(&g, &stitched_spans, reads, o.threads, o.map_fallback);
    mem::log("map_reads");
    drop(stitched_spans);
    mem::relief();

    if let Some(ref sp) = o.save_graph {
        softflow::save_graph_ckpt(sp, &g, &m, reads.read_len, reads.nsamples);
        eprintln!("[ckpt] saved graph checkpoint ({} nodes, {} links) -> {}", g.nodes.len(), m.links.len(), sp);
    }
    finalize_graph(g, m, reads.read_len, reads.nsamples, Some(reads), Some(ec_undo), o, t0);
    (FlatSeqs::default(), FlatSeqs::default(), Vec::new(), 0)
}

fn finalize_graph(
    mut g: Graph,
    mut m: Mapped,
    read_len: usize,
    ns: usize,
    mut reads_opt: Option<&mut Reads>,
    ec_undo_opt: Option<&EcUndoLog>,
    o: &Opts,
    t0: Instant,
) {
    let k = g.k;
    let nn = g.nodes.len();
    let rl = read_len as f64;

    // Load optional SoftFlow-EM unitig embeddings & soft-bin posteriors
    let mut sf = softflow::SoftFlowData::empty(nn);
    if let Some(ref ep) = o.unitig_emb {
        let (dim, emb, loaded) = softflow::load_unitig_emb(ep, nn);
        sf.dim = dim;
        sf.emb = emb;
        sf.has_emb = loaded > 0;
        eprintln!("[softflow] loaded unitig embeddings: {}/{} nodes, dim={} ({})", loaded, nn, dim, ep);
    }
    if let Some(ref bp) = o.soft_bins {
        let (bins, loaded) = softflow::load_soft_bins(bp, nn);
        sf.bins = bins;
        sf.has_bins = loaded > 0;
        eprintln!("[softflow] loaded soft-bin posteriors: {}/{} nodes ({})", loaded, nn, bp);
    }

    // Optional Diploid Eukaryote vs Sister-Strain bubble classification & collapse
    let dip_st = if o.diploid_mode != softflow::DiploidMode::Off {
        let ds = softflow::classify_and_resolve_diploid_bubbles(
            &format!("{}/diploid_bubbles.tsv", o.out),
            &mut g,
            &mut m,
            rl,
            o.diploid_mode,
            &sf,
        );
        eprintln!(
            "[diploid] mode={:?}: total={} diploid={} strain={} other={} collapsed={} ({} bp)",
            o.diploid_mode, ds.total_bubbles, ds.n_diploid, ds.n_strain, ds.n_other, ds.collapsed, ds.collapsed_bp
        );
        ds
    } else {
        softflow::DiploidStats::default()
    };

    // Unified v4 Per-Bin Multi-Owner Flow & Sub-1kb Path Resolver (`--unified-flow`)
    if o.unified_flow {
        let tm3 = Instant::now();
        let m3 = m3_m5::classify_bubbles_lrt(
            &mut g,
            &m,
            Some(&format!("{}/bubbles_lrt.tsv", o.out)),
            true,
        );
        eprintln!(
            "[m3-lrt] bubbles={} strain_diff={} strain_phase={} error_collapsed={} shared_anchors={} ({:.2}s)",
            m3.bubbles.len(),
            m3.n_diff,
            m3.n_phase,
            m3.n_collapsed,
            m3.is_shared_anchor.iter().filter(|&&x| x).count(),
            tm3.elapsed().as_secs_f64()
        );
        let priors = if let Some(ref fp) = o.fork_priors {
            let idx = unified_flow::load_fork_priors(fp, nn);
            eprintln!(
                "[bm-graph-unified] loaded fork priors: total={} mode_a={} mode_b={} ({})",
                idx.n_loaded, idx.n_mode_a, idx.n_mode_b, fp
            );
            idx
        } else {
            unified_flow::ForkPriorIndex::empty()
        };
        let uopts = unified_flow::UnifiedFlowOpts {
            min_out: o.min_out,
            threads: o.threads,
            comp_repeat_flow: o.comp_repeat_flow,
            strain_neg_min_g: o.strain_neg_min_g,
        };
        let (ctgs, used, mut stats) = unified_flow::resolve_unified_per_bin(
            &g, &m, &m3, &sf, &priors, rl, ns, &uopts,
        );
        unified_flow::write_unified_outputs(
            &o.out,
            o.strain_neg_out.as_deref(),
            &g,
            &m,
            &m3,
            &ctgs,
            &used,
            &mut stats,
            rl,
            ns,
            &uopts,
        );
        eprintln!(
            "[bm-graph-unified] bins={} contigs={} bp={} lt1k_bp={} shared_copy={} priors_used={} (A={} B_ovl={} B_patch={}/{}bp) comp_rep={} circ={} strain_neg={} ({:.2}s)",
            stats.n_bins,
            stats.n_contigs,
            stats.total_bp,
            stats.total_lt1k_unitig_bp,
            stats.total_shared_copy_unitigs,
            stats.total_fork_priors_used,
            stats.total_mode_a_used,
            stats.total_mode_b_ovl_used,
            stats.total_mode_b_patch_used,
            stats.total_mode_b_patch_bp,
            stats.total_comp_repeat_resolved,
            stats.total_verified_circ,
            stats.n_strain_neg_pairs,
            t0.elapsed().as_secs_f64()
        );
        return;
    }

    // M3: Mark-Not-Delete Multi-Sample Bubble NB2 LRT + M5 Per-Bin / Standalone Strain Resolver
    let mut m5_ctgs: Vec<m3_m5::ResolvedContig> = Vec::new();
    let mut m5_used: Vec<bool> = vec![false; nn];
    if o.bubble_lrt || o.resolve_per_bin {
        let tm3 = Instant::now();
        let m3 = m3_m5::classify_bubbles_lrt(
            &mut g,
            &m,
            Some(&format!("{}/bubbles_lrt.tsv", o.out)),
            true,
        );
        eprintln!(
            "[m3-lrt] bubbles={} strain_diff={} strain_phase={} error_collapsed={} shared_anchors={} ({:.2}s)",
            m3.bubbles.len(),
            m3.n_diff,
            m3.n_phase,
            m3.n_collapsed,
            m3.is_shared_anchor.iter().filter(|&&x| x).count(),
            tm3.elapsed().as_secs_f64()
        );
        if let Some(ref snp) = o.strain_neg_out {
            let n_neg = unified_flow::emit_strain_neg_pairs(&m3, snp, o.strain_neg_min_g);
            eprintln!("[m3-lrt] wrote {} strain_neg_pairs -> {}", n_neg, snp);
        }
        let tm5 = Instant::now();
        let (mut ctgs, used) = if o.resolve_per_bin && sf.has_bins {
            m3_m5::resolve_per_bin_soft(&g, &m, &m3, &sf, rl, ns, o.min_out)
        } else {
            m3_m5::resolve_strain_components_standalone(&g, &m, &m3, rl, ns, o.min_out)
        };
        let n_m5_bp: usize = ctgs.iter().map(|c| c.seq.len()).sum();
        let n_m5_u = used.iter().filter(|&&x| x).count();
        eprintln!(
            "[m5-resolve] mode={} contigs={} bp={} used_nodes={} ({:.2}s)",
            if o.resolve_per_bin && sf.has_bins { "per-bin-soft" } else { "standalone-strain" },
            ctgs.len(),
            n_m5_bp,
            n_m5_u,
            tm5.elapsed().as_secs_f64()
        );
        if o.resolve_per_bin && sf.has_bins && ns >= 2 && (o.polish_strains || !o.no_polish) {
            if let Some(reads) = reads_opt.as_deref() {
                let tsp = Instant::now();
                let sps = m3_m5::polish_strain_subbins(&mut ctgs, &g, &m, &m3, &sf, reads, rl, ns, o.threads);
                eprintln!(
                    "[m5-strain-polish] cliques={} bins={} placed={} subs={} ({:.2}s)",
                    sps.cliques, sps.bins_polished, sps.placed, sps.subs, tsp.elapsed().as_secs_f64()
                );
            }
        }
        if o.resolve_per_bin && sf.has_bins && !ctgs.is_empty() {
            let bdir = format!("{}/resolved_bins", o.out);
            std::fs::create_dir_all(&bdir).unwrap();
            let mut by_tag: HashMap<String, Vec<(String, Vec<u8>)>> = HashMap::new();
            for (ci, c) in ctgs.iter().enumerate() {
                by_tag
                    .entry(c.bin_tag.clone())
                    .or_default()
                    .push((format!("m5_{}_{}_len{}{}", c.bin_tag, ci, c.seq.len(), if c.circular { "_circ" } else { "" }), c.seq.clone()));
            }
            let mut tags: Vec<String> = by_tag.keys().cloned().collect();
            tags.sort();
            for t in tags {
                write_fasta(&format!("{}/{}.fa", bdir, t), &by_tag[&t]);
            }
        }
        m5_ctgs = ctgs;
        m5_used = used;
    }

    let p = Params { ..o.params };
    let mut ex = Extender {
        g: &g,
        m: &m,
        sf: &sf,
        p,
        read_len,
        claimed: vec![u32::MAX; nn],
        used: vec![0u32; nn],
        paths: Vec::new(),
        st: Default::default(),
        elinks: {
            let mut e: Vec<Vec<(u32, u32)>> = vec![Vec::new(); 2 * nn];
            for (&key, &c) in m.links.iter() {
                let a = (key >> 32) as usize;
                let b = (key & 0xffff_ffff) as usize;
                e[a].push((b as u32, c));
                e[b].push((a as u32, c));
            }
            for v in e.iter_mut() {
                v.sort_unstable();
            }
            e
        },
    };
    if !m5_ctgs.is_empty() {
        for u in 0..nn {
            if m5_used[u] {
                ex.claimed[u] = u32::MAX - 1;
                ex.used[u] = 1;
            }
        }
    }
    ex.run();

    let mut segs: Vec<Vec<Vec<u8>>> = Vec::new();
    let mut seg_ranges: Vec<Vec<(usize, usize)>> = Vec::new();
    let mut gaps: Vec<gapfill::Gap> = Vec::new();
    for p in ex.paths.iter().flatten() {
        let sg = ex.path_segments(p);
        let sr = ex.path_segment_ranges(p);
        for i in 0..sg.len() - 1 {
            gaps.push(gapfill::Gap { left: sg[i].clone(), right: sg[i + 1].clone() });
        }
        segs.push(sg);
        seg_ranges.push(sr);
    }

    let filled: Vec<Option<(usize, Vec<u8>, usize)>> = if let Some(ref reads) = reads_opt {
        let mut gmd = gapfill::Mode::new(true);
        gmd.v2 = o.gf2;
        gmd.ks = [31, 21, 0, 0];
        gmd.lowk17 = o.gf_lowk17;
        let tg = Instant::now();
        let (fl, gst, _) = gapfill::fill_gaps(&gaps, reads, o.threads, gmd);
        eprintln!("[gapfill] {:?} ({:.1}s)", gst, tg.elapsed().as_secs_f64());
        fl
    } else {
        vec![None; gaps.len()]
    };

    struct RawPiece {
        seq: Vec<u8>,
        depth_str: String,
        path_det: Option<String>,
        uids: Vec<u32>,
        orient_nodes: Vec<(u32, bool)>,
        ovls: Vec<u32>,
        is_circ: bool,
        is_node: bool,
        bin_tag: Option<String>,
    }
    let mut raw_pieces: Vec<RawPiece> = Vec::new();
    let mut gi = 0usize;
    let mut n_circ_trimmed = 0usize;
    let km1 = k.saturating_sub(1);
    for (pi, p) in ex.paths.iter().flatten().enumerate() {
        let sg = &segs[pi];
        let sr = &seg_ranges[pi];
        let mut pieces: Vec<(Vec<u8>, usize, usize)> = Vec::new();
        let mut cur = sg[0].clone();
        let (mut r_st, mut r_en) = sr[0];
        for i in 0..sg.len() - 1 {
            let next = &sg[i + 1];
            let (ns_i, ne_i) = sr[i + 1];
            match &filled[gi] {
                Some((lk, f, rf)) => {
                    let drop_l = sg[i].len() - *lk;
                    cur.truncate(cur.len().saturating_sub(drop_l));
                    cur.extend_from_slice(f);
                    cur.extend_from_slice(&next[*rf..]);
                    r_en = ne_i;
                }
                None => {
                    pieces.push((std::mem::take(&mut cur), r_st, r_en));
                    cur = next.clone();
                    r_st = ns_i;
                    r_en = ne_i;
                }
            }
            gi += 1;
        }
        pieces.push((cur, r_st, r_en));
        let is_single = pieces.len() == 1;
        let depth: Vec<String> = (0..ns).map(|j| format!("{:.3}", p.prof[j] / p.eff.max(1.0) * rl)).collect();
        let depth_str = depth.join("\t");
        let det: Vec<String> = p
            .nodes
            .iter()
            .zip(p.why.iter())
            .map(|(&(n, r), &w)| {
                let nd = &g.nodes[n as usize];
                format!("{}{}:{}:{:.1}:{}", n, if r { "-" } else { "+" }, nd.len(), nd.cov(), w as char)
            })
            .collect();
        for (mut s, st_i, en_i) in pieces {
            let mut is_circ = p.circular && is_single && s.len() >= m3_m5::MIN_CIRC_REPLICON_BP;
            // #C389: trim exact (k-1) de Bruijn circularizing terminal overlap on verified >=2 kb _circ contigs
            // so circular replicons do not emit a fake (k-1) bp DTR to CheckV while keeping `_circ`.
            if is_circ && km1 > 0 && s.len() > km1 * 2 && s[..km1] == s[s.len() - km1..] {
                if s.len() - km1 >= m3_m5::MIN_CIRC_REPLICON_BP {
                    s.truncate(s.len() - km1);
                    n_circ_trimmed += 1;
                } else {
                    is_circ = false;
                }
            }
            if s.len() < o.min_out {
                continue;
            }
            let uids: Vec<u32> = p.nodes[st_i..en_i].iter().map(|&(n, _)| n).collect();
            let orient_nodes: Vec<(u32, bool)> = p.nodes[st_i..en_i].to_vec();
            let ovls: Vec<u32> = if en_i > st_i + 1 { p.ovl[st_i..en_i - 1].to_vec() } else { Vec::new() };
            raw_pieces.push(RawPiece {
                seq: s,
                depth_str: depth_str.clone(),
                path_det: Some(det[st_i..en_i].join(",")),
                uids,
                orient_nodes,
                ovls,
                is_circ,
                is_node: false,
                bin_tag: None,
            });
        }
    }
    if n_circ_trimmed > 0 {
        eprintln!("[circ-trim] trimmed exact (k-1)={} bp circularizing overlap from {} _circ contigs", km1, n_circ_trimmed);
    }
    for u in 0..nn {
        if !g.nodes[u].alive || ex.used[u] > 0 || g.nodes[u].len() < o.min_out {
            continue;
        }
        let e = ex.g.nodes[u].nk as f64 + (rl - k as f64).max(0.0);
        let depth: Vec<String> = (0..ns).map(|j| format!("{:.3}", m.prof[u][j] as f64 / e * rl)).collect();
        raw_pieces.push(RawPiece {
            seq: g.nodes[u].seq.clone(),
            depth_str: depth.join("\t"),
            path_det: None,
            uids: vec![u as u32],
            orient_nodes: vec![(u as u32, false)],
            ovls: Vec::new(),
            is_circ: false,
            is_node: true,
            bin_tag: None,
        });
    }
    for c in m5_ctgs {
        if c.seq.len() < o.min_out {
            continue;
        }
        let depth: Vec<String> = c.depth_per_sample.iter().map(|&d| format!("{:.3}", d)).collect();
        let uids: Vec<u32> = c.nodes.iter().map(|&(u, _)| u).collect();
        let ovls: Vec<u32> = c.ovls;
        let det: Vec<String> = c
            .nodes
            .iter()
            .map(|&(u, r)| {
                let nd = &g.nodes[u as usize];
                format!("{}{}:{}:{:.1}:M", u, if r { "-" } else { "+" }, nd.len(), nd.cov())
            })
            .collect();
        raw_pieces.push(RawPiece {
            seq: c.seq,
            depth_str: depth.join("	"),
            path_det: Some(det.join(",")),
            uids,
            orient_nodes: c.nodes,
            ovls,
            is_circ: c.circular,
            is_node: false,
            bin_tag: Some(c.bin_tag),
        });
    }

    if ns == 1 && !o.no_paths && !o.local_bin && !o.no_pe_scaffold && !(o.resolve_per_bin && sf.has_bins) && raw_pieces.len() >= 2 {
        let tpe = Instant::now();
        let unitig_seq: Vec<Vec<u8>> = g.nodes.iter().map(|nd| nd.seq.clone()).collect();
        let unitig_cov: Vec<f64> = (0..nn)
            .map(|u| {
                if !g.nodes[u].alive {
                    0.0
                } else {
                    let eff = (g.nodes[u].len() as f64 + rl - (g.k as f64)).max(1.0);
                    (m.prof[u].iter().map(|&x| x as f64).sum::<f64>()) / eff * rl
                }
            })
            .collect();
        let pg = pe_scaffold::PeGraph {
            k: g.k,
            unitig_seq,
            unitig_cov,
            adj: g.adj.clone(),
            pe_links: m.links.clone(),
        };
        let pe_ctgs: Vec<pe_scaffold::PeContig> = raw_pieces
            .iter()
            .enumerate()
            .map(|(i, rp)| {
                let cov = rp.depth_str.split('\t').next().and_then(|x| x.parse::<f64>().ok()).unwrap_or(0.0);
                pe_scaffold::PeContig {
                    name: format!("rp{}", i),
                    seq: rp.seq.clone(),
                    nodes: rp.orient_nodes.clone(),
                    ovls: rp.ovls.clone(),
                    cov,
                    is_circ: rp.is_circ,
                    meta_idx: i,
                }
            })
            .collect();
        let mut opts_pe = pe_scaffold::PeScaffoldOpts::default();
        opts_pe.enable_lowcov_pe_chain = o.lowcov_pe_chain;
        let (out_pe, st_pe) = if let Some(ref reads) = reads_opt {
            let mut md = gapfill::Mode::new(true);
            md.v2 = o.gf2;
            md.lowk17 = o.gf_lowk17 || o.lowcov_pe_chain;
            pe_scaffold::resolve_pe_repeat_bridges(
                &pg,
                &pe_ctgs,
                &opts_pe,
                Some(|gaps_in: &[(Vec<u8>, Vec<u8>)]| {
                    let gs: Vec<gapfill::Gap> = gaps_in
                        .iter()
                        .map(|(l, r)| gapfill::Gap { left: l.clone(), right: r.clone() })
                        .collect();
                    let (fills, _, _) = gapfill::fill_gaps(&gs, reads, o.threads, md);
                    fills
                }),
            )
        } else {
            let no_closer: Option<fn(&[(Vec<u8>, Vec<u8>)]) -> Vec<Option<(usize, Vec<u8>, usize)>>> = None;
            pe_scaffold::resolve_pe_repeat_bridges(&pg, &pe_ctgs, &opts_pe, no_closer)
        };
        let n_joins = st_pe.joins_gfa_pe
            + st_pe.joins_2x2_elim
            + st_pe.joins_2x2_flow
            + st_pe.joins_deadend_ovl
            + st_pe.joins_deadend_read
            + st_pe.joins_lowcov_gfa
            + st_pe.joins_lowcov_ovl
            + st_pe.joins_lowcov_read;
        eprintln!(
            "[pe-scaffold] ctgs {}->{} joins={} (gfa_pe={} elim={} flow={} dead_ovl={} dead_read={} lc_gfa={} lc_ovl={} lc_read={} cycles={}) ({:.2}s)",
            st_pe.input_contigs,
            st_pe.output_contigs,
            n_joins,
            st_pe.joins_gfa_pe,
            st_pe.joins_2x2_elim,
            st_pe.joins_2x2_flow,
            st_pe.joins_deadend_ovl,
            st_pe.joins_deadend_read,
            st_pe.joins_lowcov_gfa,
            st_pe.joins_lowcov_ovl,
            st_pe.joins_lowcov_read,
            st_pe.cycles_closed,
            tpe.elapsed().as_secs_f64()
        );
        if n_joins > 0 {
            let old_pieces = std::mem::take(&mut raw_pieces);
            for pc in out_pe {
                let uids: Vec<u32> = pc.nodes.iter().map(|&(u, _)| u).collect();
                let is_single_orig = pc.nodes.len() == old_pieces[pc.meta_idx].orient_nodes.len()
                    && pc.seq.len() == old_pieces[pc.meta_idx].seq.len();
                let (depth_str, path_det, is_node, bin_tag) = if is_single_orig {
                    let op = &old_pieces[pc.meta_idx];
                    (op.depth_str.clone(), op.path_det.clone(), op.is_node, op.bin_tag.clone())
                } else {
                    let det: Vec<String> = pc
                        .nodes
                        .iter()
                        .map(|&(u, r)| {
                            let nd = &g.nodes[u as usize];
                            format!("{}{}:{}:{:.1}:P", u, if r { "-" } else { "+" }, nd.len(), nd.cov())
                        })
                        .collect();
                    (format!("{:.3}", pc.cov), Some(det.join(",")), false, None)
                };
                raw_pieces.push(RawPiece {
                    seq: pc.seq,
                    depth_str,
                    path_det,
                    uids,
                    orient_nodes: pc.nodes,
                    ovls: pc.ovls,
                    is_circ: pc.is_circ,
                    is_node,
                    bin_tag,
                });
            }
        }
    }

    if o.residual_string_asm && ns == 1 && !o.no_paths && !o.local_bin && !(o.resolve_per_bin && sf.has_bins) && raw_pieces.len() >= 2 {
        if let Some(ref reads) = reads_opt {
            let res_ctgs: Vec<pe_scaffold::PeContig> = raw_pieces
                .iter()
                .enumerate()
                .map(|(i, rp)| {
                    let cov = rp.depth_str.split('\t').next().and_then(|x| x.parse::<f64>().ok()).unwrap_or(0.0);
                    pe_scaffold::PeContig {
                        name: format!("rp{}", i),
                        seq: rp.seq.clone(),
                        nodes: rp.orient_nodes.clone(),
                        ovls: rp.ovls.clone(),
                        cov,
                        is_circ: rp.is_circ,
                        meta_idx: i,
                    }
                })
                .collect();
            let (out_res, st_res) = residual_asm::resolve_residual_string_bridges(
                &res_ctgs,
                &g.adj,
                reads,
                &residual_asm::ResidualAsmOpts::default(),
                o.threads,
            );
            if st_res.joins_r1_direct + st_res.joins_r2_overhang > 0 {
                let old_pieces = std::mem::take(&mut raw_pieces);
                for pc in out_res {
                    let uids: Vec<u32> = pc.nodes.iter().map(|&(u, _)| u).collect();
                    let is_single_orig = pc.nodes.len() == old_pieces[pc.meta_idx].orient_nodes.len()
                        && pc.seq.len() == old_pieces[pc.meta_idx].seq.len();
                    let (depth_str, path_det, is_node, bin_tag) = if is_single_orig {
                        let op = &old_pieces[pc.meta_idx];
                        (op.depth_str.clone(), op.path_det.clone(), op.is_node, op.bin_tag.clone())
                    } else {
                        let det: Vec<String> = pc
                            .nodes
                            .iter()
                            .map(|&(u, r)| {
                                let nd = &g.nodes[u as usize];
                                format!("{}{}:{}:{:.1}:R", u, if r { "-" } else { "+" }, nd.len(), nd.cov())
                            })
                            .collect();
                        (format!("{:.3}", pc.cov), Some(det.join(",")), false, None)
                    };
                    raw_pieces.push(RawPiece {
                        seq: pc.seq,
                        depth_str,
                        path_det,
                        uids,
                        orient_nodes: pc.nodes,
                        ovls: pc.ovls,
                        is_circ: pc.is_circ,
                        is_node,
                        bin_tag,
                    });
                }
            }
        }
    }

    let mut keep_piece = vec![true; raw_pieces.len()];
    let mut n_piece_drop = 0usize;
    let mut bp_piece_drop = 0usize;
    if o.piece_dedup {
        let mut pord: Vec<usize> = (0..raw_pieces.len()).collect();
        pord.sort_by(|&a, &b| raw_pieces[b].seq.len().cmp(&raw_pieces[a].seq.len()).then(a.cmp(&b)));
        let mut emitted_u: HashSet<u32> = HashSet::with_capacity(nn);
        let mut emitted_by_tag: HashMap<String, HashSet<u32>> = HashMap::new();
        for &pi in &pord {
            let rp = &raw_pieces[pi];
            if let Some(ref tag) = rp.bin_tag {
                let et = emitted_by_tag.entry(tag.clone()).or_default();
                if !rp.uids.is_empty() && rp.uids.iter().all(|u| et.contains(u)) {
                    keep_piece[pi] = false;
                    n_piece_drop += 1;
                    bp_piece_drop += rp.seq.len();
                    continue;
                }
                for &u in &rp.uids {
                    et.insert(u);
                }
            } else {
                if !rp.uids.is_empty() && rp.uids.iter().all(|u| emitted_u.contains(u)) {
                    keep_piece[pi] = false;
                    n_piece_drop += 1;
                    bp_piece_drop += rp.seq.len();
                    continue;
                }
                for &u in &rp.uids {
                    emitted_u.insert(u);
                }
            }
        }
        eprintln!("[dedup-piece] dropped {} fully-covered duplicate pieces ({} bp)", n_piece_drop, bp_piece_drop);
    }

    let mut recs: Vec<(String, Vec<u8>)> = Vec::new();
    let mut rec_tags: Vec<Option<String>> = Vec::new();
    let mut rec_uids: Vec<Vec<u32>> = Vec::new();
    let mut gfa_paths: Vec<(String, Vec<(u32, bool)>, Vec<u32>)> = Vec::new();
    let mut cov_rows: Vec<String> = Vec::new();
    let mut path_rows_map: HashMap<String, String> = HashMap::new();
    let mut idx = 0usize;
    for (pi, rp) in raw_pieces.into_iter().enumerate() {
        if !keep_piece[pi] {
            continue;
        }
        let slen = rp.seq.len();
        let name = if let Some(ref bt) = rp.bin_tag {
            format!("ctg{}_len{}_{}{}", idx, slen, bt, if rp.is_circ { "_circ" } else { "" })
        } else if rp.is_node {
            format!("ctg{}_len{}_node", idx, slen)
        } else {
            format!("ctg{}_len{}{}", idx, slen, if rp.is_circ { "_circ" } else { "" })
        };
        cov_rows.push(format!("{}\t{}\t{}", name, slen, rp.depth_str));
        if let Some(pd) = rp.path_det {
            path_rows_map.insert(name.clone(), format!("{}\t{}", name, pd));
        }
        gfa_paths.push((name.clone(), rp.orient_nodes, rp.ovls));
        recs.push((name, rp.seq));
        rec_tags.push(rp.bin_tag);
        rec_uids.push(rp.uids);
        idx += 1;
    }

    let mut trim_left: Vec<usize> = vec![0usize; recs.len()];
    if !o.no_polish {
        if let Some(ref reads) = reads_opt {
            if !o.no_write_contigs {
                write_fasta(&format!("{}/contigs.raw.fa", o.out), &recs);
            }
            let tp = Instant::now();
            let ps = polish::polish(&mut recs, reads, o.threads, o.max_trim);
            trim_left = ps.left_trim;
            eprintln!(
                "[polish] placed {} reads, {} substitutions, {} ends clipped ({} bp) ({:.1}s)",
                ps.placed, ps.subs, ps.trimmed_ends, ps.trimmed_bp, tp.elapsed().as_secs_f64()
            );
        }
    }

    let path_rows: Vec<String> = if o.contain_dedup {
        let td = Instant::now();
        let (r2, c2, p2, gp2, tl2, nd, bpd) = containment_dedup(recs, &rec_tags, cov_rows, &path_rows_map, gfa_paths, trim_left);
        eprintln!("[dedup-31m] dropped {} contained duplicate contigs ({} bp) ({:.1}s)", nd, bpd, td.elapsed().as_secs_f64());
        recs = r2;
        cov_rows = c2;
        gfa_paths = gp2;
        trim_left = tl2;
        p2
    } else {
        recs.iter().filter_map(|(nm, _)| path_rows_map.get(nm).cloned()).collect()
    };

    std::fs::write(format!("{}/contigs.paths.tsv", o.out), path_rows.join("\n") + "\n").unwrap();
    // M0 unconditional emission (read-only after contigs.fa is finalized -> zero re-gzip via EcUndoLog!)
    if !o.local_bin {
        let m0_prof = if o.no_m0_map {
            None
        } else if let Some(r) = reads_opt.as_deref_mut() {
            if let Some(undo) = ec_undo_opt {
                r.apply_undo(undo);
            }
            Some(m0_mapper::map_reads_m0_ex(&g, &recs, &gfa_paths, &trim_left, r, o.threads, o.m0_min_id, o.m0_edge_trim, o.fast))
        } else if !o.pairs.is_empty() {
            let raw_reads = load_reads_threads(&o.pairs, o.threads);
            Some(m0_mapper::map_reads_m0_ex(&g, &recs, &gfa_paths, &trim_left, &raw_reads, o.threads, o.m0_min_id, o.m0_edge_trim, o.fast))
        } else {
            None
        };
        if let Some(ref mp) = m0_prof {
            local_bin::write_m0_meta(&format!("{}/m0_meta.json", o.out), &g, mp);
            local_bin::write_contigs_m0_cov(&format!("{}/contigs_m0.cov.tsv", o.out), &recs, mp);
        }
        let n_p = local_bin::write_gfa_with_paths(&format!("{}/unitig_graph.gfa", o.out), &g, &m, rl, &gfa_paths);
        let n_u = local_bin::write_unitig_prof(&format!("{}/unitig_prof.tsv", o.out), &g, &m, rl, m0_prof.as_ref());
        let n_lk = local_bin::write_unitig_links(&format!("{}/unitig_links.tsv", o.out), &m, m0_prof.as_ref());
        let n_bub = local_bin::write_bubbles(&format!("{}/bubbles.tsv", o.out), &g, &m, rl);
        eprintln!(
            "[m0-emit] unitig_graph.gfa ({} P lines), unitig_prof.tsv ({} unitigs), unitig_links.tsv ({} keys), bubbles.tsv ({} sites)",
            n_p, n_u, n_lk, n_bub
        );
        if !o.no_readpaths {
            if let Some(r) = reads_opt.as_deref() {
                readpath_gc::emit_unitig_readpaths_ex(&g, r, &o.out, o.threads, o.fast);
            } else if !o.pairs.is_empty() {
                let raw_reads = load_reads_threads(&o.pairs, o.threads);
                readpath_gc::emit_unitig_readpaths_ex(&g, &raw_reads, &o.out, o.threads, o.fast);
            }
        }
    }
    if o.local_bin {
        local_bin::write_gfa(&format!("{}/unitig_graph.gfa", o.out), &g, &m, rl);
        let n_bub = local_bin::write_bubbles(&format!("{}/bubbles.tsv", o.out), &g, &m, rl);
        let ext_freq = o.strain_freq.as_ref().map(|p| local_bin::load_strain_freq(p, ns));
        let rec_names: Vec<String> = recs.iter().map(|(nm, _)| nm.clone()).collect();
        let rec_lens: Vec<usize> = recs.iter().map(|(_, s)| s.len()).collect();
        let (alloc_cov, n_core, max_err) = local_bin::allocate_homozygous_core(
            &format!("{}/core_allocation.tsv", o.out),
            &g,
            &m,
            rl,
            &rec_names,
            &rec_lens,
            &rec_uids,
            ext_freq.as_deref(),
        );
        cov_rows = alloc_cov;
        eprintln!(
            "[local-bin] emitted unitig_graph.gfa, bubbles.tsv ({} sites), core_allocation.tsv ({} shared cores, max_cons_err={:.2e})",
            n_bub, n_core, max_err
        );
    }

    if sf.active() || o.diploid_mode != softflow::DiploidMode::Off || o.load_graph.is_some() {
        let stats_tsv = format!(
            "metric\tvalue\nby_link\t{}\nby_prof\t{}\nby_softflow\t{}\nsoft_veto_cov\t{}\nsoft_veto_emb\t{}\nsoft_veto_bin\t{}\nclaimed_stop\t{}\njumps\t{}\ndiploid_total\t{}\ndiploid_allele\t{}\nsister_strain\t{}\ndiploid_collapsed\t{}\ndiploid_collapsed_bp\t{}\n",
            ex.st.by_link,
            ex.st.by_prof,
            ex.st.by_softflow,
            ex.st.soft_veto_cov,
            ex.st.soft_veto_emb,
            ex.st.soft_veto_bin,
            ex.st.claimed_stop,
            ex.st.jumps,
            dip_st.total_bubbles,
            dip_st.n_diploid,
            dip_st.n_strain,
            dip_st.collapsed,
            dip_st.collapsed_bp
        );
        std::fs::write(format!("{}/flow_resolve_stats.tsv", o.out), stats_tsv).unwrap();
    }

    if !o.no_polish && !o.no_write_contigs {
        write_fasta(&format!("{}/contigs.fa", o.out), &recs);
    }
    let hdr: Vec<String> = (1..=ns).map(|j| format!("S{}", j)).collect();
    std::fs::write(format!("{}/contigs.cov.tsv", o.out), format!("contig\tlength\t{}\n{}\n", hdr.join("\t"), cov_rows.join("\n"))).unwrap();

    let tot: usize = recs.iter().map(|r| r.1.len()).sum();
    let mut lens: Vec<usize> = recs.iter().map(|r| r.1.len()).collect();
    lens.sort_unstable_by(|a, b| b.cmp(a));
    let mut acc = 0;
    let mut n50 = 0;
    for &l in &lens {
        acc += l;
        if acc * 2 >= tot {
            n50 = l;
            break;
        }
    }
    mem::log("final");
    eprintln!(
        "[final] {} contigs, {} bp, N50 {} , >=1kb: {} ({:.1}s)",
        recs.len(),
        tot,
        n50,
        lens.iter().filter(|&&l| l >= 1000).count(),
        t0.elapsed().as_secs_f64()
    );
}

fn main() {
    // Release macOS libmalloc large-allocation cache immediately to OS (saves 8-15 GB peak footprint!).
    if std::env::var_os("MallocLargeCache").is_none() {
        if let Ok(exe) = std::env::current_exe() {
            use std::os::unix::process::CommandExt;
            let mut cmd = std::process::Command::new(exe);
            cmd.args(std::env::args_os().skip(1));
            cmd.env("MallocLargeCache", "0");
            let _ = cmd.exec();
        }
    }
    let args: Vec<String> = std::env::args().collect();
    if args.get(1).map(|s| s.as_str()) == Some("readpath-gc") {
        readpath_gc::run_readpath_gc_cli(&args[2..]);
        return;
    }
    if args.get(1).map(|s| s.as_str()) == Some("allelic-call") {
        softflow::run_allelic_call_cli(&args[2..]);
        return;
    }
    let t0 = Instant::now();
    let mut pairs: Vec<(String, String)> = Vec::new();
    if let Some(d) = arg_val(&args, "--reads-dir") {
        let mut s = 1;
        loop {
            let r1 = format!("{}/S{}_R1.fq.gz", d, s);
            let r2 = format!("{}/S{}_R2.fq.gz", d, s);
            if !std::path::Path::new(&r1).exists() {
                break;
            }
            pairs.push((r1, r2));
            s += 1;
        }
    }
    if let Some(p) = arg_val(&args, "--pairs") {
        for x in p.split(';') {
            let v: Vec<&str> = x.split(',').collect();
            pairs.push((v[0].to_string(), v[1].to_string()));
        }
    }
    let mut pairs_fasta: Vec<(String, String)> = Vec::new();
    if let Some(p) = arg_val(&args, "--pairs-fasta") {
        for x in p.split(';') {
            let v: Vec<&str> = x.split(',').collect();
            if v.len() == 2 {
                pairs_fasta.push((v[0].to_string(), v[1].to_string()));
            }
        }
    }
    let mut interleaved: Vec<String> = Vec::new();
    let mut interleaved_fasta: Vec<String> = Vec::new();
    for i in 0..args.len() {
        if args[i] == "--interleaved" && i + 1 < args.len() {
            for x in args[i + 1].split(';') {
                if !x.is_empty() {
                    interleaved.push(x.to_string());
                }
            }
        } else if args[i] == "--interleaved-fasta" && i + 1 < args.len() {
            for x in args[i + 1].split(';') {
                if !x.is_empty() {
                    interleaved_fasta.push(x.to_string());
                }
            }
        }
    }
    let parse_bases = |s: &str| -> usize {
        let t = s.trim();
        let (num, mult) = if let Some(v) = t.strip_suffix('G').or_else(|| t.strip_suffix('g')) {
            (v, 1_000_000_000.0)
        } else if let Some(v) = t.strip_suffix('M').or_else(|| t.strip_suffix('m')) {
            (v, 1_000_000.0)
        } else if let Some(v) = t.strip_suffix('K').or_else(|| t.strip_suffix('k')) {
            (v, 1_000.0)
        } else {
            (t, 1.0)
        };
        (num.parse::<f64>().expect("invalid --max-bases") * mult) as usize
    };
    let max_bases: usize = arg_val(&args, "--max-bases").map(|v| parse_bases(&v)).unwrap_or(0);
    let max_ram_gb: f64 = arg_val(&args, "--max-ram-gb").map(|v| v.parse::<f64>().expect("invalid --max-ram-gb")).unwrap_or(0.0);
    let gf = |n: &str, d: f64| arg_val(&args, n).map(|v| v.parse::<f64>().unwrap()).unwrap_or(d);
    let local_bin = args.iter().any(|a| a == "--local-bin");
    let resolve_per_bin = args.iter().any(|a| a == "--resolve-per-bin");
    let unified_flow = args.iter().any(|a| a == "--unified-flow");
    let lossless_unitigs = args.iter().any(|a| a == "--lossless-unitigs");
    let comp_repeat_flow = !args.iter().any(|a| a == "--no-comp-repeat-flow");
    let polish_strains = args.iter().any(|a| a == "--polish-strains");
    let bubble_lrt = resolve_per_bin || unified_flow || args.iter().any(|a| a == "--bubble-lrt");
    let no_dedup = local_bin || args.iter().any(|a| a == "--no-dedup");
    let klist_explicit = arg_val(&args, "--klist").is_some();
    let mercy_explicit = args.iter().any(|a| a == "--mercy-first-only" || a == "--mercy-all-k");
    let n_in_samples = pairs.len() + interleaved.len() + pairs_fasta.len() + interleaved_fasta.len();
    let multi_sample_lrt = bubble_lrt && n_in_samples >= 2;
    let default_klist = "21,31,49,73,95,119";
    let o = Opts {
        out: arg_val(&args, "--out").expect("--out"),
        threads: gf("--threads", 8.0) as usize,
        klist: arg_val(&args, "--klist")
            .unwrap_or(default_klist.into())
            .split(',')
            .map(|x| x.parse().unwrap())
            .collect(),
        min_count: gf("--min-count", 2.0) as u32,
        bubble_ratio: gf("--bubble-ratio", if local_bin || lossless_unitigs { 0.0 } else if multi_sample_lrt { 0.05 } else { 0.15 }),
        low_ratio: gf("--low-ratio", if lossless_unitigs { 0.0 } else if local_bin || multi_sample_lrt { 0.05 } else { 0.08 }),
        min_out: gf("--min-out", if unified_flow { 250.0 } else { 200.0 }) as usize,
        no_paths: args.iter().any(|a| a == "--no-paths"),
        no_polish: args.iter().any(|a| a == "--no-polish"),
        no_write_contigs: args.iter().any(|a| a == "--no-write-contigs"),
        max_trim: gf("--max-trim", 300.0) as usize,
        dump_stages: args.iter().any(|a| a == "--dump-stages"),
        no_mercy: args.iter().any(|a| a == "--no-mercy"),
        fast: args.iter().any(|a| a == "--fast"),
        mercy_first_only: args.iter().any(|a| a == "--mercy-first-only"),
        mercy_skip_last: false,
        mercy_llr_min: gf("--mercy-llr-min", 0.0),
        mercy_abstain: !args.iter().any(|a| a == "--no-mercy-abstain"),
        threaded_jump: args.iter().any(|a| a == "--threaded-jump"),
        peel: args.iter().any(|a| a == "--peel"),
        no_m0_map: args.iter().any(|a| a == "--no-m0-map"),
        multihop_junc: args.iter().any(|a| a == "--multihop-junc"),
        stitch_dead: !args.iter().any(|a| a == "--no-stitch-dead"),
        stitch_llr_min: gf("--stitch-llr-min", 0.0),
        stitch_2read: !args.iter().any(|a| a == "--no-stitch-2read"),
        force_cpu: args.iter().any(|a| a == "--cpu"),
        junc_sup: gf("--junc-sup", 2.0) as usize,
        gf2: !args.iter().any(|a| a == "--no-gf2"),
        gf_lowk17: !args.iter().any(|a| a == "--no-lowk17"),
        piece_dedup: !no_dedup && !args.iter().any(|a| a == "--no-piece-dedup"),
        contain_dedup: !no_dedup && !args.iter().any(|a| a == "--no-contain-dedup"),
        ec: !args.iter().any(|a| a == "--no-ec"),
        ec_k: gf("--ec-k", 19.0) as usize,
        ec_passes: gf("--ec-passes", 1.0) as usize,
        ec_trim: !local_bin && !args.iter().any(|a| a == "--no-ec-trim"),
        map_fallback: !args.iter().any(|a| a == "--no-map-fallback"),
        local_bin,
        dump_gfa: args.iter().any(|a| a == "--dump-gfa"),
        no_readpaths: args.iter().any(|a| a == "--no-readpaths"),
        m0_min_id: gf("--m0-min-id", 0.97),
        m0_edge_trim: gf("--m0-edge-trim", 75.0) as usize,
        pairs: pairs.clone(),
        interleaved: interleaved.clone(),
        max_bases,
        max_ram_gb,
        bloom_prefilter: args.iter().any(|a| a == "--bloom-prefilter"),
        retire_interior: args.iter().any(|a| a == "--retire-interior-reads"),
        prune_k31_dust: args.iter().any(|a| a == "--prune-k31-dust"),
        k31_live_bp: arg_val(&args, "--k31-live-bp").map(|v| v.parse().expect("invalid --k31-live-bp")).unwrap_or(500),
        k31_live_cov: arg_val(&args, "--k31-live-cov").map(|v| v.parse().expect("invalid --k31-live-cov")).unwrap_or(3.2),
        strain_freq: arg_val(&args, "--strain-freq"),
        save_graph: arg_val(&args, "--save-graph"),
        load_graph: arg_val(&args, "--load-graph"),
        unitig_emb: arg_val(&args, "--unitig-emb"),
        soft_bins: arg_val(&args, "--soft-bins"),
        diploid_mode: arg_val(&args, "--diploid-mode")
            .map(|s| softflow::DiploidMode::parse(&s))
            .unwrap_or(softflow::DiploidMode::Off),
        bubble_lrt,
        resolve_per_bin,
        polish_strains,
        no_pe_scaffold: args.iter().any(|a| a == "--no-pe-scaffold"),
        lowcov_pe_chain: args.iter().any(|a| a == "--lowcov-pe-chain"),
        pop_microdiv_bubbles: args.iter().any(|a| a == "--pop-microdiv-bubbles")
            || (n_in_samples == 1 && !local_bin && !lossless_unitigs && !args.iter().any(|a| a == "--no-pop-microdiv-bubbles")),
        residual_string_asm: args.iter().any(|a| a == "--residual-string-asm"),
        unified_flow,
        lossless_unitigs,
        comp_repeat_flow,
        strain_neg_min_g: gf("--strain-neg-min-g", 20.0),
        fork_priors: arg_val(&args, "--fork-priors"),
        strain_neg_out: arg_val(&args, "--strain-neg-out"),
        params: Params {
            seed_min: gf("--seed-min", if local_bin { 150.0 } else { 300.0 }) as usize,
            claim_min: gf("--claim-min", if local_bin { 150.0 } else { 300.0 }) as usize,
            link_window: gf("--link-window", 700.0) as usize,
            phi: gf("--phi", 2.0),
            dev_delta: gf("--dev-delta", 10.0),
            link_min: gf("--link-min", 2.0),
            link_ratio: gf("--link-ratio", 4.0),
            max_exc: gf("--max-exc", if local_bin { 500000.0 } else { 5000.0 }) as usize,
            scaffold: args.iter().any(|a| a == "--scaffold"),
            dedup_claimed: !no_dedup && !args.iter().any(|a| a == "--no-claimed-wall"),
            trim_overhang: !no_dedup && !args.iter().any(|a| a == "--no-trim-overhang"),
            local_bin,
        },
    };
    std::fs::create_dir_all(&o.out).unwrap();
    if arg_val(&args, "--m0-remap-gfa").is_some() || arg_val(&args, "--m0-remap-contigs").is_some() {
        let (g, p_dir) = if let Some(gfa_in) = arg_val(&args, "--m0-remap-gfa") {
            let p = std::path::Path::new(&gfa_in)
                .parent()
                .unwrap_or(std::path::Path::new("."))
                .to_path_buf();
            (m0_mapper::load_graph_from_gfa(&gfa_in), p)
        } else {
            (
                Graph { k: 119, nodes: Vec::new(), adj: Vec::new(), uloc: Vec::new(), unk: Vec::new() },
                std::path::PathBuf::from("."),
            )
        };
        let ctg_fa = arg_val(&args, "--m0-remap-contigs")
            .unwrap_or_else(|| p_dir.join("contigs.fa").to_string_lossy().to_string());
        let paths_tsv = p_dir.join("contigs.paths.tsv").to_string_lossy().to_string();
        let recs = if std::path::Path::new(&ctg_fa).exists() {
            m0_mapper::load_fasta_codes(&ctg_fa)
        } else {
            Vec::new()
        };
        let gfa_paths = m0_mapper::load_paths_for_recs(&recs, &paths_tsv, g.k);
        let raw_reads = load_reads_threads(&o.pairs, o.threads);
        let m0 = m0_mapper::map_reads_m0_ex(&g, &recs, &gfa_paths, &[], &raw_reads, o.threads, o.m0_min_id, o.m0_edge_trim, o.fast);
        let ns = raw_reads.nsamples;
        let rl = raw_reads.read_len as f64;
        let dummy_m = Mapped {
            prof: vec![vec![0.0; ns]; g.nodes.len()],
            links: HashMap::new(),
            sample_links: (0..ns).map(|_| HashMap::new()).collect(),
            bp_prof: Vec::new(),
        };
        local_bin::write_m0_meta(&format!("{}/m0_meta.json", o.out), &g, &m0);
        let n_u = local_bin::write_unitig_prof(&format!("{}/unitig_prof.tsv", o.out), &g, &dummy_m, rl, Some(&m0));
        let n_c = if !recs.is_empty() {
            local_bin::write_contigs_m0_cov(&format!("{}/contigs_m0.cov.tsv", o.out), &recs, &m0)
        } else { 0 };
        let n_lk = local_bin::write_unitig_links(&format!("{}/unitig_links.tsv", o.out), &dummy_m, Some(&m0));
        eprintln!("[m0-remap-gfa] wrote unitig_prof.tsv ({}), contigs_m0.cov.tsv ({}), unitig_links.tsv ({}), m0_meta.json in {:.2}s", n_u, n_c, n_lk, t0.elapsed().as_secs_f64());
        return;
    }
    if let Some(ref lp) = o.load_graph {
        let (g, m, read_len, ns) = softflow::load_graph_ckpt(lp);
        eprintln!(
            "[bm-flowrasm v5.2] --load-graph {} ({} nodes, {} links, k={}, rl={}, S={}) in {:.2}s",
            lp, g.nodes.len(), m.links.len(), g.k, read_len, ns, t0.elapsed().as_secs_f64()
        );
        let mut reads_opt = if !pairs.is_empty() && (!o.unified_flow || !o.no_polish || o.polish_strains) && (!o.no_polish || o.polish_strains || o.residual_string_asm || (ns == 1 && !o.no_pe_scaffold && !((o.resolve_per_bin || o.unified_flow) && o.soft_bins.is_some()))) {
            Some(load_reads_threads(&pairs, o.threads))
        } else {
            None
        };
        finalize_graph(g, m, read_len, ns, reads_opt.as_mut(), None, &o, t0);
        return;
    }
    eprintln!(
        "[bm-flowrasm] {} samples, k list {:?}, {} threads (gf2={}, lowk17={}, dedup_claimed={}, trim_ov={}, piece_dedup={}, contain_dedup={}, diploid={:?})",
        n_in_samples,
        o.klist,
        o.threads,
        o.gf2,
        o.gf_lowk17,
        o.params.dedup_claimed,
        o.params.trim_overhang,
        o.piece_dedup,
        o.contain_dedup,
        o.diploid_mode
    );
    let mut reads = load_reads_full(&pairs, &interleaved, &pairs_fasta, &interleaved_fasta, o.threads, o.max_bases, o.max_ram_gb);
    eprintln!("[bm-flowrasm] loaded {} reads, {} bp, median length {} ({:.1}s)", reads.n(), reads.bases(), reads.read_len, t0.elapsed().as_secs_f64());
    // #300 Auto-cap klist for short-read (e.g. 100 bp legacy SRA) datasets so k never exceeds read_len - 11
    // (150/146/135/300 bp reads keep 21..119 100% unchanged; 100 bp reads cap cleanly at k_max=89!).
    let mut o = o;
    let _ = (klist_explicit, mercy_explicit);
    if reads.read_len > 0 {
        let max_k = (((reads.read_len.saturating_sub(11)).max(21)) | 1).min(127);
        let orig_max = *o.klist.last().unwrap_or(&21);
        if orig_max > max_k {
            o.klist.retain(|&k| k <= max_k);
            if o.klist.is_empty() {
                o.klist.push(21);
            }
            if *o.klist.last().unwrap() + 6 <= max_k {
                o.klist.push(max_k);
            }
            eprintln!("[bm-flowrasm] auto-capped klist for median read_len={} (max_k={}) -> {:?}", reads.read_len, max_k, o.klist);
        }
    }
    eprintln!("[bm-flowrasm] ec={} (k={}, passes={}, trim={}), map_fallback={}", o.ec, o.ec_k, o.ec_passes, o.ec_trim, o.map_fallback);
    if !o.force_cpu && gpu::available() && reads.bases() < 20_000_000 {
        eprintln!("[bm-graph] input < 20 Mbp ({} bp); using CPU path", reads.bases());
    }
    if reads.q2.len() * 8 >= 256 * 1024 * 1024 || o.max_ram_gb > 0.0 || o.bloom_prefilter {
        reads.spill_qual_to_tmp();
    }
    let ec_undo = if o.ec {
        let use_gpu_ec = !o.force_cpu && gpu::available() && reads.bases() >= 20_000_000;
        ec::correct_reads_ram(&mut reads, o.ec_k, o.ec_passes, o.ec_trim, o.threads, o.local_bin, use_gpu_ec, o.max_ram_gb)
    } else {
        EcUndoLog::default()
    };
    if o.max_ram_gb > 0.0 || o.bloom_prefilter || reads.q2.len() * 8 >= 1_000_000_000 {
        reads.spill_qual_to_tmp();
    }
    let mut peeled_contigs: Vec<Vec<u8>> = Vec::new();
    if o.peel && !o.lossless_unitigs {
        peeled_contigs = peel::run_easy_peel(&mut reads, o.threads, o.bubble_ratio, o.low_ratio);
    }
    let mut pseudo = FlatSeqs::default();
    let mut junc = FlatSeqs::default();
    let mut thr: Vec<(u32, u16, u16)> = Vec::new();
    let mut retired_pool = RetiredPool::default();
    let mut est: usize = 0;
    let nk = o.klist.len();
    for (i, &k) in o.klist.iter().enumerate() {
        let last = i + 1 == nk;
        if last && !peeled_contigs.is_empty() {
            for pc in peeled_contigs.drain(..) {
                pseudo.push(&pc);
            }
        }
        let prev_k = if i == 0 { k } else { o.klist[i - 1] };
        assert!(k % 2 == 1 && k <= 127, "k must be odd and <= 127");
        (pseudo, junc, thr, est) = if k <= 31 {
            stage::<1>(&mut reads, &ec_undo, &mut retired_pool, pseudo, junc, thr, prev_k, k, last, est, &o)
        } else if k <= 63 {
            stage::<2>(&mut reads, &ec_undo, &mut retired_pool, pseudo, junc, thr, prev_k, k, last, est, &o)
        } else if k <= 95 {
            stage::<3>(&mut reads, &ec_undo, &mut retired_pool, pseudo, junc, thr, prev_k, k, last, est, &o)
        } else {
            stage::<4>(&mut reads, &ec_undo, &mut retired_pool, pseudo, junc, thr, prev_k, k, last, est, &o)
        };
        eprintln!("[bm-graph] k={} done at {:.1}s", k, t0.elapsed().as_secs_f64());
    }
}
