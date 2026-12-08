//! earth-bridges: All-pairs whole-Earth protein-synteny (aa6) graph & 1-hop synteny-span bridge extractor.
//!
//! Loads N BMAA0001 sketches into unified RAM ONCE, pre-partitions & sorts all 256 hash buckets ONCE,
//! then runs all N*(N-1)/2 cross-cohort merge-joins + non-overlapping collinear DP chains + 1-hop
//! synteny-span bridge extraction in parallel with 100% #C58 deterministic output.

use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use crate::aa6::{best_collinear_chain, parse_bmaa, radix_partition_bmaa, AaEntry, PairHit, SyntenyBlock};
use crate::mmap_file_ro;

struct LoadedCohort {
    id: String,
    path: String,
    n_contigs: usize,
    n_ge_min: usize,
    lengths: Vec<i64>,
    buckets: Vec<Vec<AaEntry>>,
}

#[derive(Clone, Copy)]
struct EarthBlock {
    cohort_i: u16,
    cohort_j: u16,
    ctg_i: u32,
    ctg_j: u32,
    a_start: i32,
    a_end: i32,
    b_start: i32,
    b_end: i32,
    n_anchors: u16,
    n_distinct: u16,
    orient: i8,
}

#[derive(Clone, Copy)]
struct Bridge1Hop {
    target_c: u16,
    donor_c: u16,
    c1: u32,
    c2: u32,
    donor_ctg: u32,
    gap_donor: i32,
    overhang1: i32,
    overhang2: i32,
    span1: u32,
    span2: u32,
    anchors1: u16,
    anchors2: u16,
    orient_rel: i8,
    fanout: u8,
}

struct PairSummary {
    i: u16,
    j: u16,
    n_blocks: usize,
    n_uniq_i: usize,
    n_uniq_j: usize,
    total_span_bp: u64,
    max_span_bp: i32,
    n_bridges_i: usize,
    n_bridges_j: usize,
    n_strict_i: usize,
    n_strict_j: usize,
}

struct DirBlock {
    t_ctg: u32,
    d_ctg: u32,
    t_start: i32,
    t_end: i32,
    t_len: i32,
    d_start: i32,
    d_end: i32,
    orient: i8,
    n_anchors: u16,
}

fn match_pair_loaded(
    ca: &LoadedCohort,
    cb: &LoadedCohort,
    min_collinear: usize,
    max_span: i32,
    max_freq: usize,
    min_span_bp: i32,
    min_sep_bp: i32,
    max_indel: i32,
) -> Vec<SyntenyBlock> {
    let mut pair_buckets: Vec<Vec<PairHit>> = (0..64).map(|_| Vec::new()).collect();

    for bi in 0..256 {
        let ea = &ca.buckets[bi];
        let eb = &cb.buckets[bi];
        if ea.is_empty() || eb.is_empty() {
            continue;
        }
        let mut ia = 0usize;
        let mut ib = 0usize;
        while ia < ea.len() && ib < eb.len() {
            let ha = ea[ia].hash;
            let hb = eb[ib].hash;
            if ha < hb {
                ia += 1;
            } else if hb < ha {
                ib += 1;
            } else {
                let mut ja = ia + 1;
                while ja < ea.len() && ea[ja].hash == ha {
                    ja += 1;
                }
                let mut jb = ib + 1;
                while jb < eb.len() && eb[jb].hash == hb {
                    jb += 1;
                }
                let cnt_a = ja - ia;
                let cnt_b = jb - ib;
                if cnt_a <= max_freq && cnt_b <= max_freq {
                    for x in &ea[ia..ja] {
                        for y in &eb[ib..jb] {
                            let pkey = ((((x.ctg as u64).wrapping_mul(0x9E3779B97F4A7C15))
                                ^ ((y.ctg as u64).wrapping_mul(0xBF58476D1CE4E5B9)))
                                >> 58) as usize;
                            let orient = if x.strand == y.strand { 1i8 } else { -1i8 };
                            pair_buckets[pkey].push(PairHit {
                                ctg_a: x.ctg,
                                ctg_b: y.ctg,
                                pos_a: x.pos,
                                pos_b: y.pos,
                                orient,
                                hash: ha,
                            });
                        }
                    }
                }
                ia = ja;
                ib = jb;
            }
        }
    }

    let mut blocks: Vec<SyntenyBlock> = Vec::new();
    for mut ph in pair_buckets {
        if ph.len() < min_collinear {
            continue;
        }
        ph.sort_unstable_by_key(|x| (x.ctg_a, x.ctg_b, x.orient, x.pos_a, x.pos_b));
        let mut i = 0usize;
        while i < ph.len() {
            let cta = ph[i].ctg_a;
            let ctb = ph[i].ctg_b;
            let mut j = i + 1;
            while j < ph.len() && ph[j].ctg_a == cta && ph[j].ctg_b == ctb {
                j += 1;
            }
            if j - i >= min_collinear {
                let mut split = i;
                while split < j && ph[split].orient < 0 {
                    split += 1;
                }
                let mut best: Option<(i8, u32, u32, i32, i32, i32, i32)> = None;
                if split - i >= min_collinear {
                    if let Some((na, nd, a0, a1, b0, b1)) = best_collinear_chain(
                        &ph[i..split], -1, max_span, min_sep_bp, max_indel, min_collinear, min_span_bp,
                    ) {
                        best = Some((-1, na, nd, a0, a1, b0, b1));
                    }
                }
                if j - split >= min_collinear {
                    if let Some((na, nd, a0, a1, b0, b1)) = best_collinear_chain(
                        &ph[split..j], 1, max_span, min_sep_bp, max_indel, min_collinear, min_span_bp,
                    ) {
                        let take = match best {
                            None => true,
                            Some((_, bna, _, ba0, ba1, _, _)) => {
                                na > bna || (na == bna && (a1 - a0) > (ba1 - ba0))
                            }
                        };
                        if take {
                            best = Some((1, na, nd, a0, a1, b0, b1));
                        }
                    }
                }
                if let Some((ori, na, nd, a0, a1, b0, b1)) = best {
                    blocks.push(SyntenyBlock {
                        ctg_a: cta,
                        ctg_b: ctb,
                        orient: ori,
                        n_anchors: na,
                        n_distinct_hashes: nd,
                        a_start: a0,
                        a_end: a1 + min_sep_bp,
                        b_start: b0,
                        b_end: b1 + min_sep_bp,
                        len_a: ca.lengths[cta as usize],
                        len_b: cb.lengths[ctb as usize],
                    });
                }
            }
            i = j;
        }
    }
    blocks.sort_unstable_by_key(|b| (b.ctg_a, b.ctg_b));
    blocks
}

fn extract_bridges_dir(
    blocks: &[SyntenyBlock],
    target_is_a: bool,
    target_c: u16,
    donor_c: u16,
    max_gap: i32,
    max_overlap: i32,
    max_fanout: usize,
) -> Vec<Bridge1Hop> {
    if blocks.len() < 2 {
        return Vec::new();
    }
    let mut dbs: Vec<DirBlock> = Vec::with_capacity(blocks.len());
    for b in blocks {
        if target_is_a {
            dbs.push(DirBlock {
                t_ctg: b.ctg_a as u32,
                d_ctg: b.ctg_b as u32,
                t_start: b.a_start,
                t_end: b.a_end,
                t_len: b.len_a.min(i32::MAX as i64) as i32,
                d_start: b.b_start,
                d_end: b.b_end,
                orient: b.orient,
                n_anchors: b.n_anchors.min(u16::MAX as u32) as u16,
            });
        } else {
            dbs.push(DirBlock {
                t_ctg: b.ctg_b as u32,
                d_ctg: b.ctg_a as u32,
                t_start: b.b_start,
                t_end: b.b_end,
                t_len: b.len_b.min(i32::MAX as i64) as i32,
                d_start: b.a_start,
                d_end: b.a_end,
                orient: b.orient,
                n_anchors: b.n_anchors.min(u16::MAX as u32) as u16,
            });
        }
    }
    dbs.sort_unstable_by_key(|x| (x.d_ctg, x.d_start, x.d_end, x.t_ctg));

    let mut best_map: HashMap<(u32, u32), Bridge1Hop> = HashMap::new();
    let mut i = 0usize;
    while i < dbs.len() {
        let d_ctg = dbs[i].d_ctg;
        let mut j = i + 1;
        while j < dbs.len() && dbs[j].d_ctg == d_ctg {
            j += 1;
        }
        let slice = &dbs[i..j];
        let m = slice.len();
        if m >= 2 {
            // Compute local overlap fanout for each block on this donor contig
            let mut fanout: Vec<usize> = vec![0; m];
            for a in 0..m {
                let lo = slice[a].d_start - 500;
                let hi = slice[a].d_end + 500;
                let mut cnt = 0usize;
                // Walk backwards
                let mut b = a;
                while b > 0 {
                    b -= 1;
                    if slice[b].d_end >= lo {
                        cnt += 1;
                    } else if slice[b].d_start < lo - 50_000 {
                        break;
                    }
                }
                // Walk forwards
                let mut f = a + 1;
                while f < m && slice[f].d_start <= hi {
                    cnt += 1;
                    f += 1;
                }
                fanout[a] = cnt;
            }

            for a in 0..m {
                if fanout[a] > max_fanout {
                    continue;
                }
                let ba = &slice[a];
                let mut b = a + 1;
                while b < m && slice[b].d_start <= ba.d_end + max_gap {
                    if fanout[b] <= max_fanout {
                        let bb = &slice[b];
                        if ba.t_ctg != bb.t_ctg {
                            let gap = bb.d_start - ba.d_end;
                            if gap >= -max_overlap
                                && bb.d_start > ba.d_start + 150
                                && bb.d_end > ba.d_end + 150
                            {
                                let ov_a = if ba.orient > 0 {
                                    (ba.t_len - ba.t_end).max(0)
                                } else {
                                    ba.t_start.max(0)
                                };
                                let ov_b = if bb.orient > 0 {
                                    bb.t_start.max(0)
                                } else {
                                    (bb.t_len - bb.t_end).max(0)
                                };
                                let span_a = (ba.t_end - ba.t_start).max(0) as u32;
                                let span_b = (bb.t_end - bb.t_start).max(0) as u32;
                                let orient_rel = if ba.orient == bb.orient { 1i8 } else { -1i8 };
                                let fo = fanout[a].max(fanout[b]).min(255) as u8;

                                let (c1, c2, ov1, ov2, sp1, sp2, anc1, anc2) = if ba.t_ctg < bb.t_ctg {
                                    (ba.t_ctg, bb.t_ctg, ov_a, ov_b, span_a, span_b, ba.n_anchors, bb.n_anchors)
                                } else {
                                    (bb.t_ctg, ba.t_ctg, ov_b, ov_a, span_b, span_a, bb.n_anchors, ba.n_anchors)
                                };

                                let cand = Bridge1Hop {
                                    target_c,
                                    donor_c,
                                    c1,
                                    c2,
                                    donor_ctg: d_ctg,
                                    gap_donor: gap,
                                    overhang1: ov1,
                                    overhang2: ov2,
                                    span1: sp1,
                                    span2: sp2,
                                    anchors1: anc1,
                                    anchors2: anc2,
                                    orient_rel,
                                    fanout: fo,
                                };
                                let key = (c1, c2);
                                let replace = match best_map.get(&key) {
                                    None => true,
                                    Some(prev) => {
                                        let c_ov = ov1.max(ov2);
                                        let p_ov = prev.overhang1.max(prev.overhang2);
                                        let c_min_anc = anc1.min(anc2);
                                        let p_min_anc = prev.anchors1.min(prev.anchors2);
                                        // Prefer smaller max overhang bucket (<=5000), then higher min anchors, then smaller ov sum, then smaller gap
                                        let c_strict = c_ov <= 5000;
                                        let p_strict = p_ov <= 5000;
                                        if c_strict != p_strict {
                                            c_strict
                                        } else if c_min_anc != p_min_anc {
                                            c_min_anc > p_min_anc
                                        } else if (ov1 + ov2) != (prev.overhang1 + prev.overhang2) {
                                            (ov1 + ov2) < (prev.overhang1 + prev.overhang2)
                                        } else if gap.abs() != prev.gap_donor.abs() {
                                            gap.abs() < prev.gap_donor.abs()
                                        } else {
                                            d_ctg < prev.donor_ctg
                                        }
                                    }
                                };
                                if replace {
                                    best_map.insert(key, cand);
                                }
                            }
                        }
                    }
                    b += 1;
                }
            }
        }
        i = j;
    }

    let mut out: Vec<Bridge1Hop> = best_map.into_values().collect();
    out.sort_unstable_by_key(|x| (x.target_c, x.c1, x.c2, x.donor_c));
    out
}

pub fn run_earth_bridges(
    manifest_path: &str,
    out_dir: &Path,
    min_collinear: usize,
    max_span: i32,
    max_freq: usize,
    min_span_bp: i32,
    min_ctg_len: i64,
    max_gap: i32,
    max_overlap: i32,
    max_fanout: usize,
    threads: usize,
) -> Result<(), String> {
    let t0 = Instant::now();
    let f = File::open(manifest_path).map_err(|e| format!("open {}: {}", manifest_path, e))?;
    let mut entries: Vec<(String, String)> = Vec::new();
    for line in BufReader::new(f).lines() {
        let l = line.map_err(|e| e.to_string())?;
        let s = l.trim();
        if s.is_empty() || s.starts_with('#') {
            continue;
        }
        let mut parts = s.split('\t');
        let cid = parts.next().unwrap_or("").trim();
        let path = parts.next().unwrap_or("").trim();
        if cid == "cohort_id" || path.is_empty() {
            continue;
        }
        entries.push((cid.to_string(), path.to_string()));
    }
    let n_cohorts = entries.len();
    if n_cohorts < 2 {
        return Err(format!("earth-bridges requires >= 2 cohorts in manifest, got {}", n_cohorts));
    }
    if n_cohorts > u16::MAX as usize {
        return Err("too many cohorts (>65535)".to_string());
    }

    let nt = threads.max(1).min(32);

    // Step 1: Load, partition, and pre-sort all N cohorts in parallel ONCE
    let next_c = AtomicUsize::new(0);
    let mut loaded_opt: Vec<Option<LoadedCohort>> = (0..n_cohorts).map(|_| None).collect();
    let l_ptr = loaded_opt.as_mut_ptr() as usize;
    let mut k_ref: Option<u32> = None;

    let mut load_errs: Vec<String> = Vec::new();
    std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(nt.min(n_cohorts));
        for _ in 0..nt.min(n_cohorts) {
            let nref = &next_c;
            let entries_ref = &entries;
            handles.push(s.spawn(move || -> Result<Vec<(usize, u32)>, String> {
                let mut ks = Vec::new();
                loop {
                    let ci = nref.fetch_add(1, Ordering::Relaxed);
                    if ci >= n_cohorts {
                        break;
                    }
                    let (ref cid, ref path) = entries_ref[ci];
                    let buf = mmap_file_ro(Path::new(path))?;
                    let v = parse_bmaa(buf.as_slice())?;
                    let k = v.k;
                    let n_ge = v.lengths.iter().filter(|&&l| l >= min_ctg_len).count();
                    let mut buckets = radix_partition_bmaa(&v, min_ctg_len, 1);
                    for b in &mut buckets {
                        b.sort_unstable_by_key(|x| (x.hash, x.ctg, x.pos));
                    }
                    let lc = LoadedCohort {
                        id: cid.clone(),
                        path: path.clone(),
                        n_contigs: v.n_contigs,
                        n_ge_min: n_ge,
                        lengths: v.lengths.to_vec(),
                        buckets,
                    };
                    unsafe {
                        *(l_ptr as *mut Option<LoadedCohort>).add(ci) = Some(lc);
                    }
                    ks.push((ci, k));
                }
                Ok(ks)
            }));
        }
        for h in handles {
            match h.join().unwrap() {
                Ok(ks) => {
                    for (_, k) in ks {
                        if let Some(kr) = k_ref {
                            if kr != k {
                                load_errs.push(format!("k mismatch: {} vs {}", kr, k));
                            }
                        } else {
                            k_ref = Some(k);
                        }
                    }
                }
                Err(e) => load_errs.push(e),
            }
        }
    });
    if !load_errs.is_empty() {
        return Err(load_errs.join("; "));
    }
    let cohorts: Vec<LoadedCohort> = loaded_opt.into_iter().map(|x| x.unwrap()).collect();
    let k_val = k_ref.unwrap();
    let min_sep_bp = (k_val as i32) * 3;
    let max_indel = (max_span / 3).max(1000);
    let t_load = t0.elapsed().as_secs_f64();

    // Step 2: All N*(N-1)/2 pairs in parallel
    let mut pairs: Vec<(u16, u16)> = Vec::with_capacity(n_cohorts * (n_cohorts - 1) / 2);
    for i in 0..n_cohorts {
        for j in (i + 1)..n_cohorts {
            pairs.push((i as u16, j as u16));
        }
    }
    let n_pairs = pairs.len();
    let next_p = AtomicUsize::new(0);

    let mut worker_blocks: Vec<Vec<EarthBlock>> = Vec::with_capacity(nt);
    let mut worker_bridges: Vec<Vec<Bridge1Hop>> = Vec::with_capacity(nt);
    let mut worker_summaries: Vec<Vec<PairSummary>> = Vec::with_capacity(nt);

    std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(nt);
        for _ in 0..nt {
            let nref = &next_p;
            let pairs_ref = &pairs;
            let cohorts_ref = &cohorts;
            handles.push(s.spawn(move || {
                let mut l_blocks: Vec<EarthBlock> = Vec::new();
                let mut l_bridges: Vec<Bridge1Hop> = Vec::new();
                let mut l_sums: Vec<PairSummary> = Vec::new();
                loop {
                    let pi = nref.fetch_add(1, Ordering::Relaxed);
                    if pi >= n_pairs {
                        break;
                    }
                    let (ci, cj) = pairs_ref[pi];
                    let blks = match_pair_loaded(
                        &cohorts_ref[ci as usize],
                        &cohorts_ref[cj as usize],
                        min_collinear,
                        max_span,
                        max_freq,
                        min_span_bp,
                        min_sep_bp,
                        max_indel,
                    );
                    let mut uniq_i: HashSet<i32> = HashSet::new();
                    let mut uniq_j: HashSet<i32> = HashSet::new();
                    let mut tot_span = 0u64;
                    let mut max_sp = 0i32;
                    for b in &blks {
                        uniq_i.insert(b.ctg_a);
                        uniq_j.insert(b.ctg_b);
                        let sp = (b.a_end - b.a_start).max(0);
                        tot_span += sp as u64;
                        if sp > max_sp {
                            max_sp = sp;
                        }
                        l_blocks.push(EarthBlock {
                            cohort_i: ci,
                            cohort_j: cj,
                            ctg_i: b.ctg_a as u32,
                            ctg_j: b.ctg_b as u32,
                            a_start: b.a_start,
                            a_end: b.a_end,
                            b_start: b.b_start,
                            b_end: b.b_end,
                            n_anchors: b.n_anchors.min(u16::MAX as u32) as u16,
                            n_distinct: b.n_distinct_hashes.min(u16::MAX as u32) as u16,
                            orient: b.orient,
                        });
                    }
                    let br_i = extract_bridges_dir(&blks, true, ci, cj, max_gap, max_overlap, max_fanout);
                    let br_j = extract_bridges_dir(&blks, false, cj, ci, max_gap, max_overlap, max_fanout);
                    let st_i = br_i.iter().filter(|x| x.overhang1 <= 5000 && x.overhang2 <= 5000).count();
                    let st_j = br_j.iter().filter(|x| x.overhang1 <= 5000 && x.overhang2 <= 5000).count();
                    l_sums.push(PairSummary {
                        i: ci,
                        j: cj,
                        n_blocks: blks.len(),
                        n_uniq_i: uniq_i.len(),
                        n_uniq_j: uniq_j.len(),
                        total_span_bp: tot_span,
                        max_span_bp: max_sp,
                        n_bridges_i: br_i.len(),
                        n_bridges_j: br_j.len(),
                        n_strict_i: st_i,
                        n_strict_j: st_j,
                    });
                    l_bridges.extend(br_i);
                    l_bridges.extend(br_j);
                }
                (l_blocks, l_bridges, l_sums)
            }));
        }
        for h in handles {
            let (lb, lbr, ls) = h.join().unwrap();
            worker_blocks.push(lb);
            worker_bridges.push(lbr);
            worker_summaries.push(ls);
        }
    });

    let mut all_blocks: Vec<EarthBlock> = worker_blocks.into_iter().flatten().collect();
    let mut all_bridges: Vec<Bridge1Hop> = worker_bridges.into_iter().flatten().collect();
    let mut all_sums: Vec<PairSummary> = worker_summaries.into_iter().flatten().collect();

    // Deterministic #C58 sort
    all_blocks.sort_unstable_by_key(|b| (b.cohort_i, b.cohort_j, b.ctg_i, b.ctg_j));
    all_bridges.sort_unstable_by_key(|b| (b.target_c, b.c1, b.c2, b.donor_c));
    all_sums.sort_unstable_by_key(|s| (s.i, s.j));

    fs::create_dir_all(out_dir).map_err(|e| format!("mkdir {:?}: {}", out_dir, e))?;

    // 1. cohorts.tsv
    {
        let mut w = BufWriter::new(File::create(out_dir.join("cohorts.tsv")).map_err(|e| e.to_string())?);
        writeln!(w, "idx\tcohort_id\tn_contigs\tn_ge_min_len\tpath").map_err(|e| e.to_string())?;
        for (idx, c) in cohorts.iter().enumerate() {
            writeln!(w, "{}\t{}\t{}\t{}\t{}", idx, c.id, c.n_contigs, c.n_ge_min, c.path)
                .map_err(|e| e.to_string())?;
        }
        w.flush().map_err(|e| e.to_string())?;
    }

    // 2. pair_summary.tsv
    {
        let mut w = BufWriter::new(File::create(out_dir.join("pair_summary.tsv")).map_err(|e| e.to_string())?);
        writeln!(
            w,
            "idx_i\tidx_j\tcohort_i\tcohort_j\tn_blocks\tn_uniq_i\tn_uniq_j\ttotal_span_bp\tmax_span_bp\tn_bridges_i\tn_bridges_j\tn_strict_i\tn_strict_j"
        )
        .map_err(|e| e.to_string())?;
        for s in &all_sums {
            writeln!(
                w,
                "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
                s.i,
                s.j,
                cohorts[s.i as usize].id,
                cohorts[s.j as usize].id,
                s.n_blocks,
                s.n_uniq_i,
                s.n_uniq_j,
                s.total_span_bp,
                s.max_span_bp,
                s.n_bridges_i,
                s.n_bridges_j,
                s.n_strict_i,
                s.n_strict_j,
            )
            .map_err(|e| e.to_string())?;
        }
        w.flush().map_err(|e| e.to_string())?;
    }

    // 3. blocks.bin (magic BMEB0001 + u64 n + 36B/rec)
    {
        let mut w = BufWriter::with_capacity(
            4 * 1024 * 1024,
            File::create(out_dir.join("blocks.bin")).map_err(|e| e.to_string())?,
        );
        w.write_all(b"BMEB0001").map_err(|e| e.to_string())?;
        w.write_all(&(all_blocks.len() as u64).to_le_bytes()).map_err(|e| e.to_string())?;
        let mut rec = [0u8; 36];
        for b in &all_blocks {
            rec[0..2].copy_from_slice(&b.cohort_i.to_le_bytes());
            rec[2..4].copy_from_slice(&b.cohort_j.to_le_bytes());
            rec[4..8].copy_from_slice(&b.ctg_i.to_le_bytes());
            rec[8..12].copy_from_slice(&b.ctg_j.to_le_bytes());
            rec[12..16].copy_from_slice(&b.a_start.to_le_bytes());
            rec[16..20].copy_from_slice(&b.a_end.to_le_bytes());
            rec[20..24].copy_from_slice(&b.b_start.to_le_bytes());
            rec[24..28].copy_from_slice(&b.b_end.to_le_bytes());
            rec[28..30].copy_from_slice(&b.n_anchors.to_le_bytes());
            rec[30..32].copy_from_slice(&b.n_distinct.to_le_bytes());
            rec[32] = b.orient as u8;
            rec[33] = 0;
            rec[34] = 0;
            rec[35] = 0;
            w.write_all(&rec).map_err(|e| e.to_string())?;
        }
        w.flush().map_err(|e| e.to_string())?;
    }

    // 4. bridges_1hop.bin (magic BMBG0001 + u64 n + 44B/rec)
    {
        let mut w = BufWriter::with_capacity(
            4 * 1024 * 1024,
            File::create(out_dir.join("bridges_1hop.bin")).map_err(|e| e.to_string())?,
        );
        w.write_all(b"BMBG0001").map_err(|e| e.to_string())?;
        w.write_all(&(all_bridges.len() as u64).to_le_bytes()).map_err(|e| e.to_string())?;
        let mut rec = [0u8; 44];
        for b in &all_bridges {
            rec[0..2].copy_from_slice(&b.target_c.to_le_bytes());
            rec[2..4].copy_from_slice(&b.donor_c.to_le_bytes());
            rec[4..8].copy_from_slice(&b.c1.to_le_bytes());
            rec[8..12].copy_from_slice(&b.c2.to_le_bytes());
            rec[12..16].copy_from_slice(&b.donor_ctg.to_le_bytes());
            rec[16..20].copy_from_slice(&b.gap_donor.to_le_bytes());
            rec[20..24].copy_from_slice(&b.overhang1.to_le_bytes());
            rec[24..28].copy_from_slice(&b.overhang2.to_le_bytes());
            rec[28..32].copy_from_slice(&b.span1.to_le_bytes());
            rec[32..36].copy_from_slice(&b.span2.to_le_bytes());
            rec[36..38].copy_from_slice(&b.anchors1.to_le_bytes());
            rec[38..40].copy_from_slice(&b.anchors2.to_le_bytes());
            rec[40] = b.orient_rel as u8;
            rec[41] = b.fanout;
            rec[42] = 0;
            rec[43] = 0;
            w.write_all(&rec).map_err(|e| e.to_string())?;
        }
        w.flush().map_err(|e| e.to_string())?;
    }
    eprintln!(
        "[bm-sketch earth-bridges] cohorts={} pairs={} load={:.2}s blocks={} bridges_1hop={} total={:.2}s",
        n_cohorts,
        n_pairs,
        t_load,
        all_blocks.len(),
        all_bridges.len(),
        t0.elapsed().as_secs_f64()
    );
    Ok(())
}
