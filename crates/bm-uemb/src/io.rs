//! Streaming cohort loader (nodes.fa/GFA, prof, links, bubbles, bubbles_lrt),
//! bm-sketch BMSC0001/BMAA0001 inverted-index pairs, UEMB binary writer + SHA-256.

use crate::rng::Rng;
use std::collections::HashMap;
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Read, Write};
use std::path::Path;
use std::process::{Command, Stdio};

#[inline]
pub fn parse_uid_fast(tok: &str) -> i32 {
    let s = tok.trim();
    let head = s.split('_').next().unwrap_or(s);
    let head = match head.as_bytes().first() {
        Some(b'u' | b'U' | b'n' | b'N') => &head[1..],
        _ => head,
    };
    head.parse::<i32>().unwrap_or(-1)
}

#[allow(dead_code)]
pub struct CohortData {
    pub uids: Vec<i32>,
    /// Flat concatenated sequence buffer + offsets [n+1] (zero per-unitig heap fragmentation!)
    pub seq_buf: Vec<u8>,
    pub seq_off: Vec<usize>,
    pub lengths: Vec<i32>,
    pub k_gfa: i32,
    pub n_samples: usize,
    pub touch_depth: Vec<f32>, // [n * n_samples]
    pub pos_u: Vec<i32>,
    pub pos_v: Vec<i32>,
    pub pos_w: Vec<f32>,
    pub strain_u: Vec<i32>,
    pub strain_v: Vec<i32>,
    pub strain_w: Vec<f32>,
    pub phase_cis_u: Vec<i32>,
    pub phase_cis_v: Vec<i32>,
    pub phase_cis_w: Vec<f32>,
}

impl CohortData {
    #[inline]
    pub fn n(&self) -> usize {
        self.uids.len()
    }
    #[inline]
    pub fn seq(&self, i: usize) -> &[u8] {
        &self.seq_buf[self.seq_off[i]..self.seq_off[i + 1]]
    }
    pub fn count_ge(&self, min_len: i32) -> usize {
        self.lengths.iter().filter(|&&l| l >= min_len).count()
    }
}

pub fn stream_load_cohort(cohort_dir: &Path, min_len: i32) -> Result<CohortData, String> {
    let nodes_fa = cohort_dir.join("nodes.fa");
    let gfa_p = cohort_dir.join("unitig_graph.gfa");
    let prof_p = cohort_dir.join("unitig_prof.tsv");
    let links_p = cohort_dir.join("unitig_links.tsv");
    let bub_p = cohort_dir.join("bubbles.tsv");
    let bub_lrt_p = cohort_dir.join("bubbles_lrt.tsv");
    let meta_p = cohort_dir.join("m0_meta.json");

    let mut k_gfa: i32 = 119;
    if meta_p.is_file() {
        if let Ok(txt) = std::fs::read_to_string(&meta_p) {
            if let Some(pos) = txt.find("\"k\"") {
                let rest = &txt[pos + 3..];
                if let Some(colon) = rest.find(':') {
                    let num_s: String = rest[colon + 1..]
                        .chars()
                        .skip_while(|c| c.is_whitespace())
                        .take_while(|c| c.is_ascii_digit())
                        .collect();
                    if let Ok(kv) = num_s.parse::<i32>() {
                        k_gfa = kv;
                    }
                }
            }
        }
    }

    // 1. Read unitigs >= min_len into temporary arena
    let mut raw_uids: Vec<i32> = Vec::with_capacity(65536);
    let mut raw_buf: Vec<u8> = Vec::with_capacity(1 << 24);
    let mut raw_off: Vec<usize> = Vec::with_capacity(65536);
    raw_off.push(0);

    // Prefer unitig_graph.gfa if it exists and carries real sequences (not '*'),
    // matching active graph unitigs (avoids pruned nodes in nodes.fa absent from GFA).
    let mut gfa_has_seqs = false;
    if gfa_p.is_file() {
        if let Ok(gf) = File::open(&gfa_p) {
            let mut gr = BufReader::with_capacity(64 * 1024, gf);
            let mut gl = Vec::with_capacity(1024);
            for _ in 0..64 {
                gl.clear();
                if gr.read_until(b'\n', &mut gl).unwrap_or(0) == 0 { break; }
                if gl.starts_with(b"S\t") {
                    while matches!(gl.last(), Some(b'\n' | b'\r')) { gl.pop(); }
                    let mut it = gl.split(|&b| b == b'\t');
                    let _ = it.next();
                    if let (Some(_), Some(sq_b)) = (it.next(), it.next()) {
                        if !sq_b.is_empty() && sq_b != b"*" {
                            gfa_has_seqs = true;
                        }
                    }
                    break;
                }
            }
        }
    }

    if !gfa_has_seqs && nodes_fa.is_file() {
        let f = File::open(&nodes_fa).map_err(|e| format!("open nodes.fa: {}", e))?;
        let mut rdr = BufReader::with_capacity(1 << 20, f);
        let mut line = Vec::with_capacity(4096);
        let mut cur_u: i32 = -1;
        let mut cur_seq: Vec<u8> = Vec::with_capacity(4096);
        loop {
            line.clear();
            let nread = rdr.read_until(b'\n', &mut line).map_err(|e| format!("read nodes.fa: {}", e))?;
            if nread == 0 {
                break;
            }
            while matches!(line.last(), Some(b'\n' | b'\r')) {
                line.pop();
            }
            if line.first() == Some(&b'>') {
                if cur_u >= 0 && (cur_seq.len() as i32) >= min_len {
                    raw_uids.push(cur_u);
                    raw_buf.extend_from_slice(&cur_seq);
                    raw_off.push(raw_buf.len());
                }
                cur_seq.clear();
                let hdr = &line[1..];
                let tok_end = hdr.iter().position(|&b| b == b' ' || b == b'\t').unwrap_or(hdr.len());
                let tok = std::str::from_utf8(&hdr[..tok_end]).unwrap_or("");
                cur_u = parse_uid_fast(tok);
            } else if cur_u >= 0 {
                cur_seq.extend_from_slice(&line);
            }
        }
        if cur_u >= 0 && (cur_seq.len() as i32) >= min_len {
            raw_uids.push(cur_u);
            raw_buf.extend_from_slice(&cur_seq);
            raw_off.push(raw_buf.len());
        }
    } else if gfa_p.is_file() {
        let f = File::open(&gfa_p).map_err(|e| format!("open gfa: {}", e))?;
        let mut rdr = BufReader::with_capacity(1 << 20, f);
        let mut line = Vec::with_capacity(4096);
        loop {
            line.clear();
            let nread = rdr.read_until(b'\n', &mut line).map_err(|e| format!("read gfa: {}", e))?;
            if nread == 0 { break; }
            if line.starts_with(b"S\t") {
                while matches!(line.last(), Some(b'\n' | b'\r')) { line.pop(); }
                let mut it = line.split(|&b| b == b'\t');
                let _ = it.next();
                if let (Some(id_b), Some(sq_b)) = (it.next(), it.next()) {
                    if (sq_b.len() as i32) >= min_len {
                        let tok = std::str::from_utf8(id_b).unwrap_or("");
                        raw_uids.push(parse_uid_fast(tok));
                        raw_buf.extend_from_slice(sq_b);
                        raw_off.push(raw_buf.len());
                    }
                }
            }
        }
    } else {
        return Err(format!("Neither nodes.fa nor unitig_graph.gfa found in {:?}", cohort_dir));
    }

    // Canonical uid sort
    let n = raw_uids.len();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by_key(|&i| raw_uids[i]);

    let mut uids = Vec::with_capacity(n);
    let mut seq_buf = Vec::with_capacity(raw_buf.len());
    let mut seq_off = Vec::with_capacity(n + 1);
    let mut lengths = Vec::with_capacity(n);
    seq_off.push(0);
    for &i in &order {
        uids.push(raw_uids[i]);
        let sq = &raw_buf[raw_off[i]..raw_off[i + 1]];
        lengths.push(sq.len() as i32);
        seq_buf.extend_from_slice(sq);
        seq_off.push(seq_buf.len());
    }
    drop(raw_buf);
    drop(raw_off);
    drop(raw_uids);

    let max_uid: i32 = if n > 0 { *uids.last().unwrap() } else { 0 };
    let mut uid_to_idx = vec![-1i32; (max_uid.max(0) as usize) + 1];
    for (i, &u) in uids.iter().enumerate() {
        if u >= 0 {
            uid_to_idx[u as usize] = i as i32;
        }
    }

    // 2. unitig_prof.tsv
    let mut n_samples: usize = 1;
    let mut touch_depth = vec![0.0f32; n];
    if prof_p.is_file() {
        let f = File::open(&prof_p).map_err(|e| format!("open prof: {}", e))?;
        let mut rdr = BufReader::with_capacity(1 << 20, f);
        let mut hdr_line = String::new();
        if rdr.read_line(&mut hdr_line).unwrap_or(0) > 0 {
            let hdr: Vec<&str> = hdr_line.trim_end_matches(&['\n', '\r'][..]).split('\t').collect();
            let mut td_cols: Vec<usize> = hdr.iter().enumerate()
                .filter(|(_, h)| h.starts_with("touch_depth_s"))
                .map(|(i, _)| i).collect();
            if td_cols.is_empty() {
                td_cols = hdr.iter().enumerate()
                    .filter(|(_, h)| h.starts_with("depth_s"))
                    .map(|(i, _)| i).collect();
            }
            let kc_col = hdr.iter().position(|&h| h == "kmer_cov");
            n_samples = td_cols.len().max(1);
            touch_depth = vec![0.0f32; n * n_samples];
            let mut line = String::with_capacity(256);
            loop {
                line.clear();
                if rdr.read_line(&mut line).unwrap_or(0) == 0 { break; }
                let mut cols = line.trim_end_matches(&['\n', '\r'][..]).split('\t');
                if let Some(u_tok) = cols.next() {
                    let u = parse_uid_fast(u_tok);
                    if u >= 0 && u <= max_uid {
                        let idx = uid_to_idx[u as usize];
                        if idx >= 0 {
                            let ps: Vec<&str> = std::iter::once(u_tok).chain(cols).collect();
                            let base = (idx as usize) * n_samples;
                            if !td_cols.is_empty() {
                                for (si, &ci) in td_cols.iter().enumerate() {
                                    if ci < ps.len() {
                                        touch_depth[base + si] = ps[ci].parse::<f32>().unwrap_or(0.0);
                                    }
                                }
                            } else if let Some(kc) = kc_col {
                                if kc < ps.len() {
                                    touch_depth[base] = ps[kc].parse::<f32>().unwrap_or(0.0);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    let dcompat = |ia: usize, ib: usize, tol: f32| -> bool {
        let da = &touch_depth[ia * n_samples..(ia + 1) * n_samples];
        let db = &touch_depth[ib * n_samples..(ib + 1) * n_samples];
        let sa: f32 = da.iter().sum();
        let sb: f32 = db.iter().sum();
        if sa < 1.0 || sb < 1.0 {
            return true;
        }
        let mut mx = 0.0f32;
        for s in 0..n_samples {
            let v = ((da[s] + 0.5) / (db[s] + 0.5)).ln().abs();
            if v > mx { mx = v; }
        }
        mx <= tol
    };

    // 3. bubbles_lrt.tsv
    let mut lrt_map: HashMap<(i32, i32), (f32, bool)> = HashMap::new();
    if bub_lrt_p.is_file() {
        let f = File::open(&bub_lrt_p).map_err(|e| format!("open bubbles_lrt: {}", e))?;
        let mut rdr = BufReader::with_capacity(1 << 18, f);
        let mut hdr_line = String::new();
        if rdr.read_line(&mut hdr_line).unwrap_or(0) > 0 {
            let hdr: Vec<&str> = hdr_line.trim_end_matches(&['\n', '\r'][..]).split('\t').collect();
            if let (Some(iv1), Some(iv2), Some(ig), Some(ic)) = (
                hdr.iter().position(|&h| h == "v1"),
                hdr.iter().position(|&h| h == "v2"),
                hdr.iter().position(|&h| h == "g_nb"),
                hdr.iter().position(|&h| h == "class"),
            ) {
                let req = iv1.max(iv2).max(ig).max(ic);
                let mut line = String::new();
                while rdr.read_line(&mut line).unwrap_or(0) > 0 {
                    let ps: Vec<&str> = line.trim_end_matches(&['\n', '\r'][..]).split('\t').collect();
                    if ps.len() > req {
                        let u1 = parse_uid_fast(ps[iv1]);
                        let u2 = parse_uid_fast(ps[iv2]);
                        let key = if u1 < u2 { (u1, u2) } else { (u2, u1) };
                        let gnb = ps[ig].parse::<f32>().unwrap_or(0.0);
                        let is_sdiff = ps[ic] == "STRAIN_DIFF";
                        lrt_map.insert(key, (gnb, is_sdiff));
                    }
                    line.clear();
                }
            }
        }
    }

    // 4. bubbles.tsv
    let mut pos_u_l: Vec<i32> = Vec::new();
    let mut pos_v_l: Vec<i32> = Vec::new();
    let mut pos_w_l: Vec<f32> = Vec::new();
    let mut strain_u_l: Vec<i32> = Vec::new();
    let mut strain_v_l: Vec<i32> = Vec::new();
    let mut strain_w_l: Vec<f32> = Vec::new();
    let mut bub_node_id = vec![-1i32; n];

    if bub_p.is_file() {
        let f = File::open(&bub_p).map_err(|e| format!("open bubbles: {}", e))?;
        let mut rdr = BufReader::with_capacity(1 << 18, f);
        let mut hdr_line = String::new();
        if rdr.read_line(&mut hdr_line).unwrap_or(0) > 0 {
            let hdr: Vec<&str> = hdr_line.trim_end_matches(&['\n', '\r'][..]).split('\t').collect();
            if let (Some(il), Some(ir), Some(ib), Some(isim)) = (
                hdr.iter().position(|&h| h == "left_uid"),
                hdr.iter().position(|&h| h == "right_uid"),
                hdr.iter().position(|&h| h == "branch_uids"),
                hdr.iter().position(|&h| h == "seq_sim"),
            ) {
                let req = il.max(ir).max(ib).max(isim);
                let mut bi_cnt = 0i32;
                let mut line = String::new();
                while rdr.read_line(&mut line).unwrap_or(0) > 0 {
                    let ps: Vec<&str> = line.trim_end_matches(&['\n', '\r'][..]).split('\t').collect();
                    if ps.len() > req {
                        let brs: Vec<&str> = ps[ib].split(';').collect();
                        if brs.len() == 2 {
                            let lu = parse_uid_fast(ps[il]);
                            let ru = parse_uid_fast(ps[ir]);
                            let b0 = parse_uid_fast(brs[0]);
                            let b1 = parse_uid_fast(brs[1]);
                            if lu >= 0 && lu <= max_uid && ru >= 0 && ru <= max_uid && lu != ru {
                                let il_i = uid_to_idx[lu as usize];
                                let ir_i = uid_to_idx[ru as usize];
                                if il_i >= 0 && ir_i >= 0
                                    && lengths[il_i as usize] >= 400
                                    && lengths[ir_i as usize] >= 400
                                    && dcompat(il_i as usize, ir_i as usize, 0.40)
                                {
                                    let (a, b) = if il_i < ir_i { (il_i, ir_i) } else { (ir_i, il_i) };
                                    pos_u_l.push(a); pos_v_l.push(b); pos_w_l.push(0.9);
                                }
                            }
                            if b0 >= 0 && b0 <= max_uid && b1 >= 0 && b1 <= max_uid && b0 != b1 {
                                let i0 = uid_to_idx[b0 as usize];
                                let i1 = uid_to_idx[b1 as usize];
                                if i0 >= 0 && i1 >= 0 {
                                    bub_node_id[i0 as usize] = bi_cnt;
                                    bub_node_id[i1 as usize] = bi_cnt;
                                    bi_cnt += 1;
                                    let key_u = if b0 < b1 { (b0, b1) } else { (b1, b0) };
                                    let mut is_st = false;
                                    let mut ws = 0.8f32;
                                    if let Some(&(gnb, is_sd)) = lrt_map.get(&key_u) {
                                        if gnb >= 20.0 && is_sd {
                                            is_st = true;
                                            ws = (gnb.ln_1p() / 3.0).min(2.0);
                                        }
                                    } else {
                                        let sim = ps[isim].parse::<f32>().unwrap_or(0.0);
                                        if sim >= 0.90 {
                                            let d0: f32 = touch_depth[(i0 as usize) * n_samples..(i0 as usize + 1) * n_samples].iter().sum();
                                            let d1: f32 = touch_depth[(i1 as usize) * n_samples..(i1 as usize + 1) * n_samples].iter().sum();
                                            let tot = d0 + d1;
                                            if tot >= 8.0 {
                                                let r = d0.min(d1) / tot;
                                                if (0.08..=0.40).contains(&r) {
                                                    is_st = true;
                                                    ws = 0.8;
                                                }
                                            }
                                        }
                                    }
                                    if is_st {
                                        let (a, b) = if i0 < i1 { (i0, i1) } else { (i1, i0) };
                                        strain_u_l.push(a); strain_v_l.push(b); strain_w_l.push(ws);
                                    }
                                }
                            }
                        }
                    }
                    line.clear();
                }
            }
        }
    }

    let mut phase_cis_u_l = pos_u_l.clone();
    let mut phase_cis_v_l = pos_v_l.clone();
    let mut phase_cis_w_l = vec![0.5f32; pos_u_l.len()];

    // 5. unitig_links.tsv
    if links_p.is_file() {
        let f = File::open(&links_p).map_err(|e| format!("open links: {}", e))?;
        let mut rdr = BufReader::with_capacity(1 << 20, f);
        let mut hdr_line = String::new();
        if rdr.read_line(&mut hdr_line).unwrap_or(0) > 0 {
            let hdr: Vec<&str> = hdr_line.trim_end_matches(&['\n', '\r'][..]).split('\t').collect();
            if let (Some(iua), Some(iub), Some(itot)) = (
                hdr.iter().position(|&h| h == "u_a"),
                hdr.iter().position(|&h| h == "u_b"),
                hdr.iter().position(|&h| h == "total_links"),
            ) {
                let ipe95 = hdr.iter().position(|&h| h == "pe95_total");
                let req = iua.max(iub).max(itot).max(ipe95.unwrap_or(0));
                let mut line = String::with_capacity(256);
                while rdr.read_line(&mut line).unwrap_or(0) > 0 {
                    let ps: Vec<&str> = line.trim_end_matches(&['\n', '\r'][..]).split('\t').collect();
                    if ps.len() > req {
                        let w_pe95 = ipe95.and_then(|c| ps[c].parse::<i32>().ok()).unwrap_or(0);
                        let w = if w_pe95 > 0 { w_pe95 } else { ps[itot].parse::<i32>().unwrap_or(0) };
                        if w >= 5 {
                            let ua = parse_uid_fast(ps[iua]);
                            let ub = parse_uid_fast(ps[iub]);
                            if ua >= 0 && ua <= max_uid && ub >= 0 && ub <= max_uid && ua != ub {
                                let ia = uid_to_idx[ua as usize];
                                let ib = uid_to_idx[ub as usize];
                                if ia >= 0 && ib >= 0 {
                                    let ba = bub_node_id[ia as usize];
                                    let bb = bub_node_id[ib as usize];
                                    if !(ba >= 0 && ba == bb) && dcompat(ia as usize, ib as usize, 0.35) {
                                        let (a, b) = if ia < ib { (ia, ib) } else { (ib, ia) };
                                        let wf = ((w as f32).ln_1p() / 4.0).min(1.0);
                                        pos_u_l.push(a); pos_v_l.push(b); pos_w_l.push(wf);
                                        phase_cis_u_l.push(a); phase_cis_v_l.push(b); phase_cis_w_l.push(wf);
                                    }
                                }
                            }
                        }
                    }
                    line.clear();
                }
            }
        }
    }

    let (pos_u, pos_v, pos_w) = cap_pairs(pos_u_l, pos_v_l, pos_w_l, 60000);
    let (strain_u, strain_v, strain_w) = cap_pairs(strain_u_l, strain_v_l, strain_w_l, 40000);
    let (phase_cis_u, phase_cis_v, phase_cis_w) = cap_pairs(phase_cis_u_l, phase_cis_v_l, phase_cis_w_l, 60000);

    Ok(CohortData {
        uids, seq_buf, seq_off, lengths, k_gfa, n_samples, touch_depth,
        pos_u, pos_v, pos_w, strain_u, strain_v, strain_w,
        phase_cis_u, phase_cis_v, phase_cis_w,
    })
}

fn cap_pairs(u: Vec<i32>, v: Vec<i32>, w: Vec<f32>, cap: usize) -> (Vec<i32>, Vec<i32>, Vec<f32>) {
    if u.len() <= cap {
        return (u, v, w);
    }
    let mut ord: Vec<usize> = (0..u.len()).collect();
    ord.sort_by(|&a, &b| w[b].partial_cmp(&w[a]).unwrap_or(std::cmp::Ordering::Equal));
    ord.truncate(cap);
    let mut uo = Vec::with_capacity(cap);
    let mut vo = Vec::with_capacity(cap);
    let mut wo = Vec::with_capacity(cap);
    for i in ord {
        uo.push(u[i]); vo.push(v[i]); wo.push(w[i]);
    }
    (uo, vo, wo)
}

pub struct SketchPairs {
    pub k21_u: Vec<i32>,
    pub k21_v: Vec<i32>,
    pub k21_tgt: Vec<f32>,
    pub k21_w: Vec<f32>,
    pub aa6_u: Vec<i32>,
    pub aa6_v: Vec<i32>,
    pub aa6_tgt: Vec<f32>,
    pub aa6_w: Vec<f32>,
}

/// Run bm-sketch (k=21 contigs + aa6 in parallel!) and extract interior inverted-index pairs.
pub fn run_bm_sketch_and_pairs(
    bm_sketch_bin: &Path,
    seqs_pool: &[&[u8]],
    k_trim: i32,
    seed: u64,
    threads: usize,
) -> Result<SketchPairs, String> {
    let empty = SketchPairs {
        k21_u: Vec::new(), k21_v: Vec::new(), k21_tgt: Vec::new(), k21_w: Vec::new(),
        aa6_u: Vec::new(), aa6_v: Vec::new(), aa6_tgt: Vec::new(), aa6_w: Vec::new(),
    };
    if seqs_pool.len() < 10 {
        return Ok(empty);
    }
    if !bm_sketch_bin.is_file() {
        return Err(format!("bm-sketch binary not found at {:?}", bm_sketch_bin));
    }

    let pid = std::process::id();
    let ts = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let tmp_dir = std::env::temp_dir().join(format!("bm_uemb_sk_{}_{}", pid, ts));
    std::fs::create_dir_all(&tmp_dir).map_err(|e| format!("mkdir tmp: {}", e))?;
    let fa_path = tmp_dir.join("unitigs.fa");
    let k21_bin = tmp_dir.join("sketch_k21.bin");
    let aa6_bin = tmp_dir.join("sketch_aa6.bin");

    {
        let f = File::create(&fa_path).map_err(|e| format!("create fa: {}", e))?;
        let mut w = BufWriter::with_capacity(1 << 20, f);
        for (i, sq) in seqs_pool.iter().enumerate() {
            writeln!(w, ">s{}", i).map_err(|e| e.to_string())?;
            w.write_all(sq).map_err(|e| e.to_string())?;
            w.write_all(b"\n").map_err(|e| e.to_string())?;
        }
        w.flush().map_err(|e| e.to_string())?;
    }

    // Run k=21 and aa6 concurrently splitting `threads` budget (respecting total thread cap!)
    let t_k21 = (threads / 2).max(1);
    let t_aa6 = (threads - t_k21).max(1);
    let mut c1 = Command::new(bm_sketch_bin)
        .args(["contigs", "--k", "21", "--scaled", "15", "--threads", &t_k21.to_string(), "--out"])
        .arg(&k21_bin)
        .arg(&fa_path)
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .map_err(|e| format!("spawn bm-sketch contigs: {}", e))?;

    let mut c2 = Command::new(bm_sketch_bin)
        .args(["aa6", "--k", "11", "--scaled", "10", "--min-orf", "30", "--alphabet", "murphy10",
               "--threads", &t_aa6.to_string(), "--out"])
        .arg(&aa6_bin)
        .arg(&fa_path)
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .map_err(|e| format!("spawn bm-sketch aa6: {}", e))?;

    let st1 = c1.wait().map_err(|e| e.to_string())?;
    let st2 = c2.wait().map_err(|e| e.to_string())?;
    if !st1.success() || !st2.success() {
        let _ = std::fs::remove_dir_all(&tmp_dir);
        return Err("bm-sketch failed".into());
    }

    let (k21_h, k21_c, k21_p, k21_l, k_nt) = read_bmsc0001(&k21_bin)?;
    let (aa6_h, aa6_c, aa6_p, aa6_l, k_aa) = read_bmaa0001(&aa6_bin)?;
    let _ = std::fs::remove_dir_all(&tmp_dir);

    let (ku, kv, kidf, kcont) = inverted_index_pairs(
        &k21_h, &k21_c, &k21_p, &k21_l, k_trim, 10, 2, 35000, seed + 11,
    );
    let mut k21_u = Vec::new();
    let mut k21_v = Vec::new();
    let mut k21_tgt = Vec::new();
    let mut k21_w = Vec::new();
    let mut k21_keys: Vec<u64> = Vec::new();
    for i in 0..ku.len() {
        if kcont[i] >= 0.04 {
            let ani_e = kcont[i].max(1e-6).powf(1.0 / (k_nt as f32)).clamp(0.85, 0.999);
            k21_u.push(ku[i]);
            k21_v.push(kv[i]);
            k21_tgt.push((0.54 + 0.20 * (ani_e - 0.88) / 0.115).clamp(0.54, 0.74));
            k21_w.push((kidf[i].ln_1p() / 2.5).clamp(0.25, 1.0));
            k21_keys.push(((ku[i] as u64) << 32) | (kv[i] as u64));
        }
    }
    k21_keys.sort_unstable();
    k21_keys.dedup();

    let (au, av, aidf, acont) = inverted_index_pairs(
        &aa6_h, &aa6_c, &aa6_p, &aa6_l, k_trim, 8, 2, 70000, seed + 23,
    );
    let mut filt_idx: Vec<usize> = Vec::new();
    for i in 0..au.len() {
        let key = ((au[i] as u64) << 32) | (av[i] as u64);
        if k21_keys.binary_search(&key).is_err() {
            filt_idx.push(i);
        }
    }
    if filt_idx.len() > 35000 {
        filt_idx.sort_by(|&a, &b| aidf[b].partial_cmp(&aidf[a]).unwrap_or(std::cmp::Ordering::Equal));
        filt_idx.truncate(35000);
    }
    let mut aa6_u = Vec::with_capacity(filt_idx.len());
    let mut aa6_v = Vec::with_capacity(filt_idx.len());
    let mut aa6_tgt = Vec::with_capacity(filt_idx.len());
    let mut aa6_w = Vec::with_capacity(filt_idx.len());
    for i in filt_idx {
        let aai_c = acont[i].max(1e-6).powf(1.0 / (k_aa as f32)).clamp(0.60, 0.95);
        let hs_s = (aidf[i].ln_1p() / 3.0).clamp(0.0, 1.0);
        let blend = 0.50 * ((aai_c - 0.60) / 0.35) + 0.50 * hs_s;
        aa6_u.push(au[i]);
        aa6_v.push(av[i]);
        aa6_tgt.push((0.28 + 0.26 * blend).clamp(0.28, 0.54));
        aa6_w.push((0.30 + 0.55 * hs_s).clamp(0.30, 0.85));
    }

    Ok(SketchPairs { k21_u, k21_v, k21_tgt, k21_w, aa6_u, aa6_v, aa6_tgt, aa6_w })
}

fn read_bmsc0001(path: &Path) -> Result<(Vec<u64>, Vec<i32>, Vec<i32>, Vec<i64>, u32), String> {
    let mut raw = Vec::new();
    File::open(path).map_err(|e| e.to_string())?.read_to_end(&mut raw).map_err(|e| e.to_string())?;
    if raw.len() < 32 || &raw[0..8] != b"BMSC0001" {
        return Err(format!("invalid BMSC0001 in {:?}", path));
    }
    let k = u32::from_le_bytes(raw[8..12].try_into().unwrap());
    let nh = u64::from_le_bytes(raw[16..24].try_into().unwrap()) as usize;
    let nc = u64::from_le_bytes(raw[24..32].try_into().unwrap()) as usize;
    let mut off = 32;
    let mut hashes = Vec::with_capacity(nh);
    for _ in 0..nh { hashes.push(u64::from_le_bytes(raw[off..off + 8].try_into().unwrap())); off += 8; }
    let mut ctg = Vec::with_capacity(nh);
    for _ in 0..nh { ctg.push(i32::from_le_bytes(raw[off..off + 4].try_into().unwrap())); off += 4; }
    let mut pos = Vec::with_capacity(nh);
    for _ in 0..nh { pos.push(i32::from_le_bytes(raw[off..off + 4].try_into().unwrap())); off += 4; }
    let mut lengths = Vec::with_capacity(nc);
    for _ in 0..nc { lengths.push(i64::from_le_bytes(raw[off..off + 8].try_into().unwrap())); off += 8; }
    Ok((hashes, ctg, pos, lengths, k))
}

fn read_bmaa0001(path: &Path) -> Result<(Vec<u64>, Vec<i32>, Vec<i32>, Vec<i64>, u32), String> {
    let mut raw = Vec::new();
    File::open(path).map_err(|e| e.to_string())?.read_to_end(&mut raw).map_err(|e| e.to_string())?;
    if raw.len() < 32 || &raw[0..8] != b"BMAA0001" {
        return Err(format!("invalid BMAA0001 in {:?}", path));
    }
    let k = u32::from_le_bytes(raw[8..12].try_into().unwrap());
    let nh = u64::from_le_bytes(raw[16..24].try_into().unwrap()) as usize;
    let nc = u64::from_le_bytes(raw[24..32].try_into().unwrap()) as usize;
    let mut off = 32;
    let mut hashes = Vec::with_capacity(nh);
    for _ in 0..nh { hashes.push(u64::from_le_bytes(raw[off..off + 8].try_into().unwrap())); off += 8; }
    let mut ctg = Vec::with_capacity(nh);
    for _ in 0..nh { ctg.push(i32::from_le_bytes(raw[off..off + 4].try_into().unwrap())); off += 4; }
    let mut pos = Vec::with_capacity(nh);
    for _ in 0..nh { pos.push(i32::from_le_bytes(raw[off..off + 4].try_into().unwrap())); off += 4; }
    off += nh; // skip frame[nh] i8
    let mut lengths = Vec::with_capacity(nc);
    for _ in 0..nc { lengths.push(i64::from_le_bytes(raw[off..off + 8].try_into().unwrap())); off += 8; }
    Ok((hashes, ctg, pos, lengths, k))
}

fn inverted_index_pairs(
    hashes: &[u64],
    ctg: &[i32],
    pos: &[i32],
    lengths: &[i64],
    k_end_trim: i32,
    max_freq: usize,
    min_shared_hits: u32,
    max_pairs: usize,
    seed: u64,
) -> (Vec<i32>, Vec<i32>, Vec<f32>, Vec<f32>) {
    let nc = lengths.len();
    let mut ctg_nh = vec![0.0f32; nc];
    let mut hc: Vec<(u64, i32)> = Vec::new();
    let trim64 = k_end_trim as i64;
    for i in 0..hashes.len() {
        let c = ctg[i];
        let p = pos[i] as i64;
        if c >= 0 && (c as usize) < nc && p >= trim64 && p <= lengths[c as usize] - trim64 {
            ctg_nh[c as usize] += 1.0;
            hc.push((hashes[i], c));
        }
    }
    if hc.is_empty() {
        return (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    }
    hc.sort_unstable_by_key(|&(h, _)| h);

    // Collect valid runs (2..=max_freq)
    let mut runs: Vec<(usize, usize)> = Vec::new();
    let mut i = 0;
    while i < hc.len() {
        let h0 = hc[i].0;
        let mut j = i + 1;
        while j < hc.len() && hc[j].0 == h0 {
            j += 1;
        }
        let freq = j - i;
        if freq >= 2 && freq <= max_freq {
            runs.push((i, j));
        }
        i = j;
    }
    if runs.is_empty() {
        return (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    }
    let max_runs_sample = 160_000usize;
    if runs.len() > max_runs_sample {
        let mut rng_r = Rng::seed_from_u64(seed + 7);
        let idxs: Vec<usize> = (0..runs.len()).collect();
        let mut sel = rng_r.choose_without_replacement(&idxs, max_runs_sample);
        sel.sort_unstable();
        runs = sel.into_iter().map(|k| runs[k]).collect();
    }

    let mut pair_list: Vec<(u64, f32)> = Vec::with_capacity(runs.len() * 3);
    for &(r0, r1) in &runs {
        let freq = r1 - r0;
        let idf = 1.0f32 / ((1.0f32 + freq as f32).log2());
        for a in r0..r1 {
            let ca = hc[a].1;
            for b in (a + 1)..r1 {
                let cb = hc[b].1;
                if ca == cb { continue; }
                let (ua, ub) = if ca < cb { (ca as u64, cb as u64) } else { (cb as u64, ca as u64) };
                pair_list.push(((ua << 32) | ub, idf));
            }
        }
    }
    if pair_list.is_empty() {
        return (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    }
    pair_list.sort_unstable_by_key(|&(k, _)| k);

    let mut u_out: Vec<i32> = Vec::new();
    let mut v_out: Vec<i32> = Vec::new();
    let mut idf_out: Vec<f32> = Vec::new();
    let mut cont_out: Vec<f32> = Vec::new();
    let mut p = 0;
    while p < pair_list.len() {
        let key = pair_list[p].0;
        let mut q = p + 1;
        let mut wsum = pair_list[p].1 as f64;
        while q < pair_list.len() && pair_list[q].0 == key {
            wsum += pair_list[q].1 as f64;
            q += 1;
        }
        let hits = (q - p) as u32;
        if hits >= min_shared_hits {
            let u = (key >> 32) as i32;
            let v = (key & 0xFFFF_FFFF) as i32;
            let min_nh = ctg_nh[u as usize].min(ctg_nh[v as usize]).max(1.0);
            let cont = ((hits as f32) / min_nh).clamp(0.0, 1.0);
            u_out.push(u);
            v_out.push(v);
            idf_out.push(wsum as f32);
            cont_out.push(cont);
        }
        p = q;
    }

    if u_out.len() > max_pairs {
        let mut rng = Rng::seed_from_u64(seed);
        let top_half = max_pairs / 2;
        let mut ord: Vec<usize> = (0..u_out.len()).collect();
        ord.sort_by(|&a, &b| idf_out[b].partial_cmp(&idf_out[a]).unwrap_or(std::cmp::Ordering::Equal));
        let mut sel = Vec::with_capacity(max_pairs);
        sel.extend_from_slice(&ord[..top_half]);
        let rest_sel = rng.choose_without_replacement(&ord[top_half..], max_pairs - top_half);
        sel.extend_from_slice(&rest_sel);
        sel.sort_unstable();
        u_out = sel.iter().map(|&i| u_out[i]).collect();
        v_out = sel.iter().map(|&i| v_out[i]).collect();
        idf_out = sel.iter().map(|&i| idf_out[i]).collect();
        cont_out = sel.iter().map(|&i| cont_out[i]).collect();
    }

    (u_out, v_out, idf_out, cont_out)
}

/// Write byte-exact `b"UEMB"` binary file and return lowercase hex SHA-256.
pub fn write_uemb(path: &Path, uids: &[i32], emb: &[f32], dim: usize) -> Result<String, String> {
    if let Some(par) = path.parent() {
        std::fs::create_dir_all(par).map_err(|e| format!("mkdir out: {}", e))?;
    }
    let n = uids.len();
    let f = File::create(path).map_err(|e| format!("create uemb: {}", e))?;
    let mut w = BufWriter::with_capacity(1 << 20, f);
    let mut sha = Sha256::new();

    let mut hdr = [0u8; 12];
    hdr[0..4].copy_from_slice(b"UEMB");
    hdr[4..8].copy_from_slice(&(n as u32).to_le_bytes());
    hdr[8..12].copy_from_slice(&(dim as u32).to_le_bytes());
    w.write_all(&hdr).map_err(|e| e.to_string())?;
    sha.update(&hdr);

    let rec_bytes = 4 + 4 * dim;
    let mut buf = vec![0u8; rec_bytes * 4096];
    let mut i = 0;
    while i < n {
        let chunk = (n - i).min(4096);
        let slice = &mut buf[..chunk * rec_bytes];
        for k in 0..chunk {
            let off = k * rec_bytes;
            slice[off..off + 4].copy_from_slice(&(uids[i + k] as u32).to_le_bytes());
            let row = &emb[(i + k) * dim..(i + k + 1) * dim];
            for d in 0..dim {
                slice[off + 4 + 4 * d..off + 8 + 4 * d].copy_from_slice(&row[d].to_le_bytes());
            }
        }
        w.write_all(slice).map_err(|e| e.to_string())?;
        sha.update(slice);
        i += chunk;
    }
    w.flush().map_err(|e| e.to_string())?;
    Ok(sha.finalize_hex())
}

/// Pure-Rust FIPS-180-4 SHA-256 (zero external deps).
pub struct Sha256 {
    h: [u32; 8],
    buf: [u8; 64],
    buf_len: usize,
    total_bits: u64,
}

impl Sha256 {
    pub fn new() -> Self {
        Self {
            h: [
                0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
                0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
            ],
            buf: [0u8; 64],
            buf_len: 0,
            total_bits: 0,
        }
    }

    pub fn update(&mut self, mut data: &[u8]) {
        self.total_bits = self.total_bits.wrapping_add((data.len() as u64) * 8);
        if self.buf_len > 0 {
            let take = (64 - self.buf_len).min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len == 64 {
                let blk = self.buf;
                self.compress(&blk);
                self.buf_len = 0;
            }
        }
        while data.len() >= 64 {
            self.compress(&data[..64]);
            data = &data[64..];
        }
        if !data.is_empty() {
            self.buf[..data.len()].copy_from_slice(data);
            self.buf_len = data.len();
        }
    }

    fn compress(&mut self, block: &[u8]) {
        const K: [u32; 64] = [
            0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
            0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
            0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
            0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
            0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
            0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
            0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
            0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
        ];
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes(block[4 * i..4 * i + 4].try_into().unwrap());
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = self.h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = h.wrapping_add(s1).wrapping_add(ch).wrapping_add(K[i]).wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);
            h = g; g = f; f = e; e = d.wrapping_add(temp1);
            d = c; c = b; b = a; a = temp1.wrapping_add(temp2);
        }
        self.h[0] = self.h[0].wrapping_add(a);
        self.h[1] = self.h[1].wrapping_add(b);
        self.h[2] = self.h[2].wrapping_add(c);
        self.h[3] = self.h[3].wrapping_add(d);
        self.h[4] = self.h[4].wrapping_add(e);
        self.h[5] = self.h[5].wrapping_add(f);
        self.h[6] = self.h[6].wrapping_add(g);
        self.h[7] = self.h[7].wrapping_add(h);
    }

    pub fn finalize_hex(mut self) -> String {
        let bits = self.total_bits;
        self.buf[self.buf_len] = 0x80;
        self.buf_len += 1;
        if self.buf_len > 56 {
            for b in &mut self.buf[self.buf_len..64] { *b = 0; }
            let blk = self.buf;
            self.compress(&blk);
            self.buf_len = 0;
        }
        for b in &mut self.buf[self.buf_len..56] { *b = 0; }
        self.buf[56..64].copy_from_slice(&bits.to_be_bytes());
        let blk = self.buf;
        self.compress(&blk);
        let mut out = String::with_capacity(64);
        for &word in &self.h {
            out.push_str(&format!("{:08x}", word));
        }
        out
    }
}
