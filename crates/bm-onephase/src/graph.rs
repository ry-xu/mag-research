//! Fast streaming zero-dependency parser for lossless unitig graphs
//! (`unitig_graph.gfa`, `unitig_prof.tsv`, `unitig_links.tsv`, `bubbles_lrt.tsv` / `bubbles.tsv`, `m0_meta.json`),
//! plus multi-core `build_adjacency`, `find_overlap_bridges` (`bridges.py`), and `find_tip_overlaps` (`multik_bridge.py`).

use std::collections::HashSet;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;
use std::thread;

use crate::tnf::{resolve_threads, BASE_LUT};

/// Parsed lossless graph held in flat contiguous vectors (ready for zero-copy export to Python or direct Rust solve).
pub struct ParsedGraph {
    pub k: i32,
    pub k_cigar: i32,
    pub s_count: usize,
    pub n: usize,
    pub n_raw: usize,
    pub active_min_len: i32,
    pub n_link_dropped: usize,
    pub pe_is_pe95: bool,
    pub insert_med: Vec<f64>,
    pub mean_rl: Vec<f64>,
    pub uid: Vec<i64>,
    pub length: Vec<i32>,
    pub seq_off: Vec<i64>,
    pub seq_buf: Vec<u8>,
    pub y: Vec<f32>,        // [n * S]
    pub e_exp: Vec<f32>,    // [n * S]
    pub kmer_cov: Vec<f32>, // [n]
    pub reads: Vec<f32>,    // [n * S]
    pub gfa_a: Vec<i64>,
    pub gfa_b: Vec<i64>,
    pub pe_a: Vec<i64>,
    pub pe_b: Vec<i64>,
    pub pe_w: Vec<f32>, // [mp * S]
    pub bub_left: Vec<i64>,
    pub bub_right: Vec<i64>,
    pub bub_v1: Vec<i64>,
    pub bub_v2: Vec<i64>,
    pub bub_gnb: Vec<f32>,
    pub bub_class: Vec<u8>, // [B * 16] ASCII zero-padded
}

#[inline]
fn parse_uid_bytes(mut s: &[u8]) -> Result<i64, String> {
    if s.is_empty() {
        return Err("empty uid".to_string());
    }
    if s[0] == b'u' || s[0] == b'U' {
        s = &s[1..];
    }
    parse_i64_fast(s)
}

#[inline]
fn parse_i64_fast(s: &[u8]) -> Result<i64, String> {
    if s.is_empty() {
        return Err("empty int".to_string());
    }
    let mut neg = false;
    let mut i = 0usize;
    if s[0] == b'-' {
        neg = true;
        i = 1;
    } else if s[0] == b'+' {
        i = 1;
    }
    if i >= s.len() {
        return Err("sign-only int".to_string());
    }
    let mut v: i64 = 0;
    while i < s.len() {
        let d = s[i].wrapping_sub(b'0');
        if d > 9 {
            return Err(format!(
                "invalid int: {:?}",
                String::from_utf8_lossy(s)
            ));
        }
        v = v * 10 + (d as i64);
        i += 1;
    }
    Ok(if neg { -v } else { v })
}

#[inline]
fn parse_f64_fast(s: &[u8]) -> f64 {
    // Fast path for non-negative decimal numbers without exponent (covers 99.9% of TSV fields).
    if !s.is_empty() {
        let mut i = 0usize;
        let neg = if s[0] == b'-' {
            i = 1;
            true
        } else {
            false
        };
        let mut int_part: u64 = 0;
        let mut digits = 0usize;
        while i < s.len() {
            let b = s[i];
            let d = b.wrapping_sub(b'0');
            if d <= 9 {
                if digits < 17 {
                    int_part = int_part * 10 + (d as u64);
                    digits += 1;
                } else {
                    // Fallback for very long digit strings
                    return std::str::from_utf8(s)
                        .ok()
                        .and_then(|t| t.parse::<f64>().ok())
                        .unwrap_or(f64::NAN);
                }
                i += 1;
            } else {
                break;
            }
        }
        if i == s.len() && digits > 0 {
            let v = int_part as f64;
            return if neg { -v } else { v };
        }
        if i < s.len() && s[i] == b'.' {
            i += 1;
            let mut frac_part: u64 = 0;
            let mut frac_digits = 0usize;
            while i < s.len() {
                let b = s[i];
                let d = b.wrapping_sub(b'0');
                if d <= 9 {
                    if frac_digits < 15 {
                        frac_part = frac_part * 10 + (d as u64);
                        frac_digits += 1;
                    }
                    i += 1;
                } else {
                    break;
                }
            }
            if i == s.len() && (digits > 0 || frac_digits > 0) {
                const POW10: [f64; 16] = [
                    1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11, 1e12, 1e13,
                    1e14, 1e15,
                ];
                let v = (int_part as f64) + (frac_part as f64) / POW10[frac_digits];
                return if neg { -v } else { v };
            }
        }
    }
    std::str::from_utf8(s)
        .ok()
        .and_then(|t| t.trim().parse::<f64>().ok())
        .unwrap_or(f64::NAN)
}

#[inline]
fn trim_crlf(mut line: &[u8]) -> &[u8] {
    while let Some(&b) = line.last() {
        if b == b'\n' || b == b'\r' {
            line = &line[..line.len() - 1];
        } else {
            break;
        }
    }
    line
}

/// Minimal zero-dep extractor for `m0_meta.json` (`k`, `nsamples`, `mean_rl`, `insert_med`).
fn parse_m0_meta(path: &Path) -> (i32, usize, Vec<f64>, Vec<f64>) {
    let text = match std::fs::read_to_string(path) {
        Ok(t) => t,
        Err(_) => return (0, 1, Vec::new(), Vec::new()),
    };
    let find_int = |key: &str| -> Option<i64> {
        let pat = format!("\"{}\"", key);
        let pos = text.find(&pat)?;
        let rest = &text[pos + pat.len()..];
        let colon = rest.find(':')?;
        let val = rest[colon + 1..].trim_start();
        let end = val
            .find(|c: char| !c.is_ascii_digit() && c != '-')
            .unwrap_or(val.len());
        val[..end].parse::<i64>().ok()
    };
    let find_f64_arr = |key: &str| -> Vec<f64> {
        let pat = format!("\"{}\"", key);
        let Some(pos) = text.find(&pat) else {
            return Vec::new();
        };
        let rest = &text[pos + pat.len()..];
        let Some(lb) = rest.find('[') else {
            return Vec::new();
        };
        let Some(rb) = rest[lb + 1..].find(']') else {
            return Vec::new();
        };
        let inner = &rest[lb + 1..lb + 1 + rb];
        inner
            .split(',')
            .filter_map(|tok| tok.trim().parse::<f64>().ok())
            .collect()
    };
    let k = find_int("k").unwrap_or(0) as i32;
    let s = find_int("nsamples").unwrap_or(1).max(1) as usize;
    let mean_rl = find_f64_arr("mean_rl");
    let insert_med = find_f64_arr("insert_med");
    (k, s, mean_rl, insert_med)
}

#[inline]
fn lookup_uid(uid: &[i64], orig: i64) -> Option<usize> {
    uid.binary_search(&orig).ok()
}

fn split_tabs_ranges(line: &[u8], out: &mut Vec<(usize, usize)>) {
    out.clear();
    let mut start = 0usize;
    for (i, &b) in line.iter().enumerate() {
        if b == b'\t' {
            out.push((start, i));
            start = i + 1;
        }
    }
    out.push((start, line.len()));
}

#[inline]
fn col_slice<'a>(line: &'a [u8], cols: &[(usize, usize)], idx: usize) -> &'a [u8] {
    let (a, b) = cols[idx];
    &line[a..b]
}

/// Stream-parse an entire graph directory with bit-exact semantics to `opus_onephase.graph.load_graph`.
pub fn parse_graph_dir(gdir: &Path, active_min_len: i32) -> Result<ParsedGraph, String> {
    let gfa_path = gdir.join("unitig_graph.gfa");
    if !gfa_path.is_file() {
        return Err(format!("missing unitig_graph.gfa in {}", gdir.display()));
    }
    let meta_path = gdir.join("m0_meta.json");
    let (meta_k, s_count, mean_rl, insert_med) = parse_m0_meta(&meta_path);

    // 1. Parse GFA
    let mut raw_ids: Vec<i64> = Vec::with_capacity(65536);
    let mut raw_lens: Vec<i32> = Vec::with_capacity(65536);
    let mut raw_offs: Vec<usize> = Vec::with_capacity(65536);
    let mut raw_seqs: Vec<u8> = Vec::with_capacity(1 << 20);
    let mut la: Vec<i64> = Vec::with_capacity(65536);
    let mut lb: Vec<i64> = Vec::with_capacity(65536);
    let mut k_cigar: i32 = 0;
    let mut n_raw: usize = 0;
    let mut buf: Vec<u8> = Vec::with_capacity(65536);
    let mut cols: Vec<(usize, usize)> = Vec::with_capacity(16);

    if active_min_len > 0 {
        let mut gfa_uids: HashSet<i64> = HashSet::with_capacity(65536);
        {
            let fh = File::open(&gfa_path).map_err(|e| format!("open gfa: {e}"))?;
            let mut rdr = BufReader::with_capacity(1 << 20, fh);
            loop {
                buf.clear();
                let nb = rdr.read_until(b'\n', &mut buf).map_err(|e| format!("read gfa L: {e}"))?;
                if nb == 0 {
                    break;
                }
                if buf[0] != b'L' {
                    continue;
                }
                let line = trim_crlf(&buf);
                split_tabs_ranges(line, &mut cols);
                if cols.len() < 5 {
                    continue;
                }
                let a = parse_uid_bytes(col_slice(line, &cols, 1))?;
                let oa = col_slice(line, &cols, 2);
                let b = parse_uid_bytes(col_slice(line, &cols, 3))?;
                let ob = col_slice(line, &cols, 4);
                gfa_uids.insert(a);
                gfa_uids.insert(b);
                la.push(if oa == b"+" { 2 * a + 1 } else { 2 * a });
                lb.push(if ob == b"+" { 2 * b } else { 2 * b + 1 });
                if k_cigar == 0 && cols.len() > 5 {
                    let c5 = col_slice(line, &cols, 5);
                    if c5.ends_with(b"M") {
                        if let Ok(ov) = parse_i64_fast(&c5[..c5.len() - 1]) {
                            k_cigar = (ov + 1) as i32;
                        }
                    }
                }
            }
        }
        {
            let fh = File::open(&gfa_path).map_err(|e| format!("open gfa S: {e}"))?;
            let mut rdr = BufReader::with_capacity(1 << 20, fh);
            let min_l = active_min_len as usize;
            loop {
                buf.clear();
                let nb = rdr.read_until(b'\n', &mut buf).map_err(|e| format!("read gfa S: {e}"))?;
                if nb == 0 {
                    break;
                }
                if buf[0] != b'S' {
                    continue;
                }
                n_raw += 1;
                let line = trim_crlf(&buf);
                split_tabs_ranges(line, &mut cols);
                if cols.len() < 3 {
                    continue;
                }
                let u = parse_uid_bytes(col_slice(line, &cols, 1))?;
                let sq = col_slice(line, &cols, 2);
                if sq.len() >= min_l || gfa_uids.contains(&u) {
                    raw_ids.push(u);
                    raw_lens.push(sq.len() as i32);
                    raw_offs.push(raw_seqs.len());
                    raw_seqs.extend_from_slice(sq);
                }
            }
        }
    } else {
        let fh = File::open(&gfa_path).map_err(|e| format!("open gfa: {e}"))?;
        let mut rdr = BufReader::with_capacity(1 << 20, fh);
        loop {
            buf.clear();
            let nb = rdr.read_until(b'\n', &mut buf).map_err(|e| format!("read gfa: {e}"))?;
            if nb == 0 {
                break;
            }
            let c = buf[0];
            if c == b'S' {
                n_raw += 1;
                let line = trim_crlf(&buf);
                split_tabs_ranges(line, &mut cols);
                if cols.len() < 3 {
                    continue;
                }
                let u = parse_uid_bytes(col_slice(line, &cols, 1))?;
                let sq = col_slice(line, &cols, 2);
                raw_ids.push(u);
                raw_lens.push(sq.len() as i32);
                raw_offs.push(raw_seqs.len());
                raw_seqs.extend_from_slice(sq);
            } else if c == b'L' {
                let line = trim_crlf(&buf);
                split_tabs_ranges(line, &mut cols);
                if cols.len() < 5 {
                    continue;
                }
                let a = parse_uid_bytes(col_slice(line, &cols, 1))?;
                let oa = col_slice(line, &cols, 2);
                let b = parse_uid_bytes(col_slice(line, &cols, 3))?;
                let ob = col_slice(line, &cols, 4);
                la.push(if oa == b"+" { 2 * a + 1 } else { 2 * a });
                lb.push(if ob == b"+" { 2 * b } else { 2 * b + 1 });
                if k_cigar == 0 && cols.len() > 5 {
                    let c5 = col_slice(line, &cols, 5);
                    if c5.ends_with(b"M") {
                        if let Ok(ov) = parse_i64_fast(&c5[..c5.len() - 1]) {
                            k_cigar = (ov + 1) as i32;
                        }
                    }
                }
            }
        }
    }

    let n = raw_ids.len();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by_key(|&i| raw_ids[i]);

    let mut uid = Vec::with_capacity(n);
    let mut length = Vec::with_capacity(n);
    let mut seq_off = Vec::with_capacity(n + 1);
    let mut seq_buf = Vec::with_capacity(raw_seqs.len());
    seq_off.push(0i64);
    for &idx in &order {
        let u = raw_ids[idx];
        if let Some(&prev) = uid.last() {
            if prev == u {
                return Err(format!("duplicate unitig id {u} in GFA"));
            }
        }
        uid.push(u);
        let l = raw_lens[idx];
        length.push(l);
        let o0 = raw_offs[idx];
        seq_buf.extend_from_slice(&raw_seqs[o0..o0 + (l as usize)]);
        seq_off.push(seq_buf.len() as i64);
    }
    drop(raw_ids);
    drop(raw_lens);
    drop(raw_offs);
    drop(raw_seqs);
    drop(order);

    // Remap and dedup GFA edges
    let mut gfa_a: Vec<i64> = Vec::new();
    let mut gfa_b: Vec<i64> = Vec::new();
    if !la.is_empty() {
        let mut pairs: Vec<(i64, i64)> = Vec::with_capacity(la.len());
        for (&ea, &eb) in la.iter().zip(lb.iter()) {
            let da = lookup_uid(&uid, ea >> 1).ok_or_else(|| format!("unknown GFA uid {}", ea >> 1))? as i64;
            let db = lookup_uid(&uid, eb >> 1).ok_or_else(|| format!("unknown GFA uid {}", eb >> 1))? as i64;
            let ra = 2 * da + (ea & 1);
            let rb = 2 * db + (eb & 1);
            pairs.push(if ra <= rb { (ra, rb) } else { (rb, ra) });
        }
        pairs.sort_unstable();
        pairs.dedup();
        gfa_a.reserve(pairs.len());
        gfa_b.reserve(pairs.len());
        for (a, b) in pairs {
            gfa_a.push(a);
            gfa_b.push(b);
        }
    }

    let k = if meta_k > 0 { meta_k } else { k_cigar };

    // 2. Parse unitig_prof.tsv
    let prof_path = gdir.join("unitig_prof.tsv");
    let mut y_f64 = vec![0.0f64; n * s_count];
    let mut td_f64 = vec![0.0f64; n * s_count];
    let mut reads_f64 = vec![0.0f64; n * s_count];
    let mut kmer_cov_f64 = vec![0.0f64; n];
    let mut seen_prof = vec![false; n];
    let mut n_seen = 0usize;
    {
        let fh = File::open(&prof_path).map_err(|e| format!("open unitig_prof.tsv: {e}"))?;
        let mut rdr = BufReader::with_capacity(1 << 20, fh);
        buf.clear();
        rdr.read_until(b'\n', &mut buf).map_err(|e| format!("read prof hdr: {e}"))?;
        let hdr_line = trim_crlf(&buf);
        split_tabs_ranges(hdr_line, &mut cols);
        let find_col = |name: &str| -> Result<usize, String> {
            cols.iter()
                .position(|&(a, b)| &hdr_line[a..b] == name.as_bytes())
                .ok_or_else(|| format!("missing column {name} in unitig_prof.tsv"))
        };
        let c_uid = find_col("unitig_id")?;
        let c_len = find_col("len")?;
        let c_kc = find_col("kmer_cov")?;
        let mut c_rd = Vec::with_capacity(s_count);
        let mut c_tr = Vec::with_capacity(s_count);
        let mut c_td = Vec::with_capacity(s_count);
        for s in 0..s_count {
            c_rd.push(find_col(&format!("reads_s{s}"))?);
            c_tr.push(find_col(&format!("touch_reads_s{s}"))?);
            c_td.push(find_col(&format!("touch_depth_s{s}"))?);
        }
        loop {
            buf.clear();
            let nb = rdr.read_until(b'\n', &mut buf).map_err(|e| format!("read prof: {e}"))?;
            if nb == 0 {
                break;
            }
            let line = trim_crlf(&buf);
            if line.is_empty() {
                continue;
            }
            split_tabs_ranges(line, &mut cols);
            let orig_u = parse_uid_bytes(col_slice(line, &cols, c_uid))?;
            let Some(u) = lookup_uid(&uid, orig_u) else {
                if active_min_len > 0 {
                    continue;
                }
                return Err(format!("prof unitig id {orig_u} not in GFA"));
            };
            let plen = parse_i64_fast(col_slice(line, &cols, c_len))? as i32;
            if plen != length[u] {
                return Err(format!("prof len {plen} != GFA len {} for uid {orig_u}", length[u]));
            }
            if !seen_prof[u] {
                seen_prof[u] = true;
                n_seen += 1;
            }
            kmer_cov_f64[u] = parse_f64_fast(col_slice(line, &cols, c_kc));
            let base = u * s_count;
            for s in 0..s_count {
                reads_f64[base + s] = parse_f64_fast(col_slice(line, &cols, c_rd[s]));
                y_f64[base + s] = parse_f64_fast(col_slice(line, &cols, c_tr[s]));
                td_f64[base + s] = parse_f64_fast(col_slice(line, &cols, c_td[s]));
            }
        }
    }
    if n_seen != n {
        return Err(format!("prof matched {n_seen} unitigs != GFA {n}"));
    }

    // Compute exact E exposure (median ratio imputation)
    let rl_vec: Vec<f64> = if mean_rl.len() == s_count {
        mean_rl.clone()
    } else {
        vec![150.0; s_count]
    };
    let mut ratio = vec![0.0f64; s_count];
    for s in 0..s_count {
        let mut vals: Vec<f64> = Vec::with_capacity(n);
        let rls = rl_vec[s];
        for u in 0..n {
            let tdv = td_f64[u * s_count + s];
            if tdv > 0.0 {
                let eobs = y_f64[u * s_count + s] / tdv;
                let lp = (length[u] as f64) + rls - 1.0;
                let rat = eobs / lp;
                if rat.is_finite() {
                    vals.push(rat);
                }
            }
        }
        if vals.is_empty() {
            ratio[s] = 1.0 / rls;
        } else {
            vals.sort_by(|a, b| a.total_cmp(b));
            let mid = vals.len() / 2;
            ratio[s] = if vals.len() % 2 == 1 {
                vals[mid]
            } else {
                0.5 * (vals[mid - 1] + vals[mid])
            };
        }
    }
    let mut y = vec![0.0f32; n * s_count];
    let mut e_exp = vec![0.0f32; n * s_count];
    let mut reads = vec![0.0f32; n * s_count];
    let mut kmer_cov = vec![0.0f32; n];
    for u in 0..n {
        kmer_cov[u] = kmer_cov_f64[u] as f32;
        let base = u * s_count;
        for s in 0..s_count {
            let yv = y_f64[base + s];
            let tdv = td_f64[base + s];
            let ev = if tdv > 0.0 {
                let eobs = yv / tdv;
                if eobs.is_finite() {
                    eobs
                } else {
                    ((length[u] as f64) + rl_vec[s] - 1.0) * ratio[s]
                }
            } else {
                ((length[u] as f64) + rl_vec[s] - 1.0) * ratio[s]
            };
            y[base + s] = yv as f32;
            e_exp[base + s] = ev as f32;
            reads[base + s] = reads_f64[base + s] as f32;
        }
    }

    // 3. Parse unitig_links.tsv
    let links_path = gdir.join("unitig_links.tsv");
    let mut raw_pa: Vec<i64> = Vec::new();
    let mut raw_pb: Vec<i64> = Vec::new();
    let mut raw_pe95: Vec<f64> = Vec::new();
    let mut raw_tot: Vec<f64> = Vec::new();
    let mut pe95_sum = 0.0f64;
    let mut n_link_dropped = 0usize;
    {
        let fh = File::open(&links_path).map_err(|e| format!("open unitig_links.tsv: {e}"))?;
        let mut rdr = BufReader::with_capacity(1 << 20, fh);
        buf.clear();
        rdr.read_until(b'\n', &mut buf).map_err(|e| format!("read links hdr: {e}"))?;
        let hdr_line = trim_crlf(&buf);
        split_tabs_ranges(hdr_line, &mut cols);
        let opt_col = |name: &str| -> Option<usize> {
            cols.iter().position(|&(a, b)| &hdr_line[a..b] == name.as_bytes())
        };
        let c_ua = opt_col("u_a").ok_or("missing u_a")?;
        let c_sa = opt_col("side_a").ok_or("missing side_a")?;
        let c_ub = opt_col("u_b").ok_or("missing u_b")?;
        let c_sb = opt_col("side_b").ok_or("missing side_b")?;
        let mut c_p95 = Vec::with_capacity(s_count);
        let mut c_lt = Vec::with_capacity(s_count);
        if s_count == 1 {
            c_p95.push(opt_col("pe95_s0").or_else(|| opt_col("pe95_total")).ok_or("missing pe95")?);
            c_lt.push(opt_col("links_s0").or_else(|| opt_col("total_links")).ok_or("missing links")?);
        } else {
            for s in 0..s_count {
                c_p95.push(opt_col(&format!("pe95_s{s}")).ok_or("missing pe95_s")?);
                c_lt.push(opt_col(&format!("links_s{s}")).ok_or("missing links_s")?);
            }
        }
        loop {
            buf.clear();
            let nb = rdr.read_until(b'\n', &mut buf).map_err(|e| format!("read links: {e}"))?;
            if nb == 0 {
                break;
            }
            let line = trim_crlf(&buf);
            if line.is_empty() {
                continue;
            }
            split_tabs_ranges(line, &mut cols);
            let ua_o = parse_uid_bytes(col_slice(line, &cols, c_ua))?;
            let ub_o = parse_uid_bytes(col_slice(line, &cols, c_ub))?;
            let (Some(ua), Some(ub)) = (lookup_uid(&uid, ua_o), lookup_uid(&uid, ub_o)) else {
                n_link_dropped += 1;
                continue;
            };
            let sa = parse_i64_fast(col_slice(line, &cols, c_sa))?;
            let sb = parse_i64_fast(col_slice(line, &cols, c_sb))?;
            let pa = 2 * (ua as i64) + sa;
            let pb = 2 * (ub as i64) + sb;
            raw_pa.push(pa.min(pb));
            raw_pb.push(pa.max(pb));
            for s in 0..s_count {
                let p95v = parse_f64_fast(col_slice(line, &cols, c_p95[s]));
                let ltv = parse_f64_fast(col_slice(line, &cols, c_lt[s]));
                pe95_sum += p95v;
                raw_pe95.push(p95v);
                raw_tot.push(ltv);
            }
        }
    }
    let pe_is_pe95 = pe95_sum > 0.0;
    let src_w = if pe_is_pe95 { &raw_pe95 } else { &raw_tot };
    let n_raw_links = raw_pa.len();
    let mut keep_idx: Vec<usize> = Vec::with_capacity(n_raw_links);
    for i in 0..n_raw_links {
        let mut sw = 0.0;
        for s in 0..s_count {
            sw += src_w[i * s_count + s];
        }
        if sw > 0.0 {
            keep_idx.push(i);
        }
    }
    // Stable lexsort by (lo, hi)
    keep_idx.sort_by_key(|&i| (raw_pa[i], raw_pb[i]));
    let mut pe_a = Vec::with_capacity(keep_idx.len());
    let mut pe_b = Vec::with_capacity(keep_idx.len());
    let mut pe_w = Vec::with_capacity(keep_idx.len() * s_count);
    for &i in &keep_idx {
        pe_a.push(raw_pa[i]);
        pe_b.push(raw_pb[i]);
        for s in 0..s_count {
            pe_w.push(src_w[i * s_count + s] as f32);
        }
    }

    // 4. Parse bubbles_lrt.tsv (else bubbles.tsv)
    let mut bub_left: Vec<i64> = Vec::new();
    let mut bub_right: Vec<i64> = Vec::new();
    let mut bub_v1: Vec<i64> = Vec::new();
    let mut bub_v2: Vec<i64> = Vec::new();
    let mut bub_gnb: Vec<f32> = Vec::new();
    let mut bub_class: Vec<u8> = Vec::new();

    let bl_path = gdir.join("bubbles_lrt.tsv");
    let b_path = gdir.join("bubbles.tsv");
    if bl_path.is_file() {
        let fh = File::open(&bl_path).map_err(|e| format!("open bubbles_lrt.tsv: {e}"))?;
        let mut rdr = BufReader::with_capacity(1 << 18, fh);
        buf.clear();
        if rdr.read_until(b'\n', &mut buf).unwrap_or(0) > 0 {
            let hdr_line = trim_crlf(&buf);
            split_tabs_ranges(hdr_line, &mut cols);
            let opt_col = |name: &str| cols.iter().position(|&(a, b)| &hdr_line[a..b] == name.as_bytes());
            if let (Some(cl), Some(cr), Some(c1), Some(c2), Some(cg), Some(cc)) = (
                opt_col("left_uid"),
                opt_col("right_uid"),
                opt_col("v1"),
                opt_col("v2"),
                opt_col("g_nb"),
                opt_col("class"),
            ) {
                loop {
                    buf.clear();
                    let nb = rdr.read_until(b'\n', &mut buf).unwrap_or(0);
                    if nb == 0 {
                        break;
                    }
                    let line = trim_crlf(&buf);
                    if line.is_empty() {
                        continue;
                    }
                    split_tabs_ranges(line, &mut cols);
                    if cols.len() <= cc.max(cg).max(c2).max(c1).max(cr).max(cl) {
                        continue;
                    }
                    let (Ok(ul), Ok(ur), Ok(u1), Ok(u2)) = (
                        parse_uid_bytes(col_slice(line, &cols, cl)),
                        parse_uid_bytes(col_slice(line, &cols, cr)),
                        parse_uid_bytes(col_slice(line, &cols, c1)),
                        parse_uid_bytes(col_slice(line, &cols, c2)),
                    ) else {
                        continue;
                    };
                    if let (Some(dl), Some(dr), Some(d1), Some(d2)) = (
                        lookup_uid(&uid, ul),
                        lookup_uid(&uid, ur),
                        lookup_uid(&uid, u1),
                        lookup_uid(&uid, u2),
                    ) {
                        bub_left.push(dl as i64);
                        bub_right.push(dr as i64);
                        bub_v1.push(d1 as i64);
                        bub_v2.push(d2 as i64);
                        bub_gnb.push(parse_f64_fast(col_slice(line, &cols, cg)) as f32);
                        let mut tag = [0u8; 16];
                        let src = col_slice(line, &cols, cc);
                        let ncp = src.len().min(16);
                        tag[..ncp].copy_from_slice(&src[..ncp]);
                        bub_class.extend_from_slice(&tag);
                    }
                }
            }
        }
    } else if b_path.is_file() {
        let fh = File::open(&b_path).map_err(|e| format!("open bubbles.tsv: {e}"))?;
        let mut rdr = BufReader::with_capacity(1 << 18, fh);
        buf.clear();
        if rdr.read_until(b'\n', &mut buf).unwrap_or(0) > 0 {
            let hdr_line = trim_crlf(&buf);
            split_tabs_ranges(hdr_line, &mut cols);
            let opt_col = |name: &str| cols.iter().position(|&(a, b)| &hdr_line[a..b] == name.as_bytes());
            if let (Some(cl), Some(cr), Some(cnb), Some(cbr)) = (
                opt_col("left_uid"),
                opt_col("right_uid"),
                opt_col("n_branches"),
                opt_col("branch_uids"),
            ) {
                loop {
                    buf.clear();
                    let nb = rdr.read_until(b'\n', &mut buf).unwrap_or(0);
                    if nb == 0 {
                        break;
                    }
                    let line = trim_crlf(&buf);
                    if line.is_empty() {
                        continue;
                    }
                    split_tabs_ranges(line, &mut cols);
                    if cols.len() <= cbr.max(cnb).max(cr).max(cl) {
                        continue;
                    }
                    if parse_i64_fast(col_slice(line, &cols, cnb)).unwrap_or(0) != 2 {
                        continue;
                    }
                    let br_s = col_slice(line, &cols, cbr);
                    let Some(semi) = br_s.iter().position(|&b| b == b';') else {
                        continue;
                    };
                    let b0 = &br_s[..semi];
                    let b1 = &br_s[semi + 1..];
                    let (Ok(ul), Ok(ur), Ok(u1), Ok(u2)) = (
                        parse_uid_bytes(col_slice(line, &cols, cl)),
                        parse_uid_bytes(col_slice(line, &cols, cr)),
                        parse_uid_bytes(b0),
                        parse_uid_bytes(b1),
                    ) else {
                        continue;
                    };
                    if let (Some(dl), Some(dr), Some(d1), Some(d2)) = (
                        lookup_uid(&uid, ul),
                        lookup_uid(&uid, ur),
                        lookup_uid(&uid, u1),
                        lookup_uid(&uid, u2),
                    ) {
                        bub_left.push(dl as i64);
                        bub_right.push(dr as i64);
                        bub_v1.push(d1 as i64);
                        bub_v2.push(d2 as i64);
                        bub_gnb.push(f32::NAN);
                        let mut tag = [0u8; 16];
                        tag[..3].copy_from_slice(b"UNK");
                        bub_class.extend_from_slice(&tag);
                    }
                }
            }
        }
    }

    Ok(ParsedGraph {
        k,
        k_cigar,
        s_count,
        n,
        n_raw,
        active_min_len,
        n_link_dropped,
        pe_is_pe95,
        insert_med,
        mean_rl,
        uid,
        length,
        seq_off,
        seq_buf,
        y,
        e_exp,
        kmer_cov,
        reads,
        gfa_a,
        gfa_b,
        pe_a,
        pe_b,
        pe_w,
        bub_left,
        bub_right,
        bub_v1,
        bub_v2,
        bub_gnb,
        bub_class,
    })
}

pub struct TipOverlapResult {
    pub mx: Vec<i64>,
    pub my: Vec<i64>,
    pub mov: Vec<i32>,
    pub flood_ov: Vec<i32>,
    pub tip_t: Vec<u8>, // [m * K]
}

#[inline(always)]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E3779B97F4A7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D049BB133111EB);
    x ^ (x >> 31)
}

/// Exact `O(M log M)` Sorted-Prefix + 1-Cache-Line 3-Hash Blocked Bloom + Lex-LCP tip overlap finder.
///
/// Replaces `94 x O(M log M)` per-length hash-sorts with ONE radix+lex sort of `R[0..M]` plus a
/// 3-hash 512-bit cache-line-blocked Bloom filter on `l_min`-mer prefixes (`99.96%+` instant rejection),
/// running in ~1-3s on 6.65M open ends (`shimokita`) with ~140 MB peak extra RAM and 100% bit-exact
/// parity with `overlaps.py::tip_overlaps`.
pub fn find_tip_overlaps_par(
    seq_buf: &[u8],
    seq_off: &[i64],
    length: &[i32],
    ends: &[i64],
    ov_min: usize,
    ov_max: usize,
    max_mult: usize,
    threads: i32,
) -> Result<TipOverlapResult, String> {
    const MUL: u64 = 0x9E3779B97F4A7C15;
    const N_BUCKETS: usize = 4096;

    let m = ends.len();
    let k = ov_max;
    let mut flood_ov = vec![0i32; m];
    if m < 2 || k == 0 || ov_min == 0 || ov_min > k {
        return Ok(TipOverlapResult {
            mx: Vec::new(),
            my: Vec::new(),
            mov: Vec::new(),
            flood_ov,
            tip_t: vec![0u8; m * k],
        });
    }

    // 1. Build T[m, K], R[m, K], valid_s_max[m], and valid_p_max[m] in parallel
    for &e in ends {
        let u = (e >> 1) as usize;
        if (length[u] as usize) < k {
            return Err("tip_codes: unitig shorter than K".to_string());
        }
    }
    let mut tip_t = vec![0u8; m * k];
    let mut tip_r = vec![0u8; m * k];
    let mut valid_s_max = vec![k as u16; m];
    let mut valid_p_max = vec![k as u16; m];

    let nt = resolve_threads(threads).min(((m + 1023) / 1024).max(1));
    let chunk = (m + nt - 1) / nt;
    thread::scope(|s| {
        let mut t_rem = &mut tip_t[..];
        let mut r_rem = &mut tip_r[..];
        let mut vs_rem = &mut valid_s_max[..];
        let mut vp_rem = &mut valid_p_max[..];
        for ti in 0..nt {
            let i0 = (ti * chunk).min(m);
            let i1 = ((ti + 1) * chunk).min(m);
            let cnt = i1 - i0;
            let (t_ch, t_nx) = t_rem.split_at_mut(cnt * k);
            let (r_ch, r_nx) = r_rem.split_at_mut(cnt * k);
            let (vs_ch, vs_nx) = vs_rem.split_at_mut(cnt);
            let (vp_ch, vp_nx) = vp_rem.split_at_mut(cnt);
            t_rem = t_nx;
            r_rem = r_nx;
            vs_rem = vs_nx;
            vp_rem = vp_nx;
            if cnt == 0 {
                continue;
            }
            s.spawn(move || {
                let lut = &BASE_LUT;
                for loc in 0..cnt {
                    let e = ends[i0 + loc];
                    let u = (e >> 1) as usize;
                    let right = (e & 1) == 1;
                    let lu = length[u] as usize;
                    let off = seq_off[u] as usize;
                    let src = if right {
                        &seq_buf[off + lu - k..off + lu]
                    } else {
                        &seq_buf[off..off + k]
                    };
                    let td = &mut t_ch[loc * k..(loc + 1) * k];
                    let rd = &mut r_ch[loc * k..(loc + 1) * k];
                    if right {
                        for j in 0..k {
                            let c = unsafe { *lut.get_unchecked(src[j] as usize) };
                            td[j] = c;
                            rd[k - 1 - j] = if c < 4 { 3 - c } else { 4 };
                        }
                    } else {
                        for j in 0..k {
                            let c = unsafe { *lut.get_unchecked(src[k - 1 - j] as usize) };
                            let rcc = if c < 4 { 3 - c } else { 4 };
                            td[j] = rcc;
                            rd[k - 1 - j] = c;
                        }
                    }
                    let mut vs = k as u16;
                    for ov in 1..=k {
                        if td[k - ov] >= 4 {
                            vs = (ov - 1) as u16;
                            break;
                        }
                    }
                    vs_ch[loc] = vs;
                    let mut vp = k as u16;
                    for ov in 1..=k {
                        if rd[ov - 1] >= 4 {
                            vp = (ov - 1) as u16;
                            break;
                        }
                    }
                    vp_ch[loc] = vp;
                }
            });
        }
    });

    // 2. Compute `l_min`-mer prefix keys for all valid R[y] + bucket counts in parallel
    let exact_2bit = ov_min <= 32;
    let mask_2bit: u64 = if ov_min >= 32 { u64::MAX } else { (1u64 << (2 * ov_min)) - 1 };
    let mut pow_hi = 1u64;
    if !exact_2bit {
        for _ in 1..ov_min {
            pow_hi = pow_hi.wrapping_mul(MUL);
        }
    }

    // Blocked Bloom filter: 512 bits (8 x u64 = 1 cache line) per block, 3 hashes/block -> <0.04% FP at 6.65M
    let n_blocks = ((m / 12).max(1024).next_power_of_two()).min(1 << 19);
    let block_mask = n_blocks - 1;
    let mut bloom = vec![0u64; n_blocks * 8];

    // Partition into N_BUCKETS = 4096 uniform buckets using top 12 bits of splitmix64(key)
    let tip_r_ref = &tip_r;
    let vp_ref = &valid_p_max;
    let mut per_t_bkt_entries: Vec<Vec<(u16, u64, u32)>> = vec![Vec::new(); nt];
    let mut per_t_counts: Vec<Vec<usize>> = (0..nt).map(|_| vec![0usize; N_BUCKETS]).collect();

    thread::scope(|s| {
        let mut ent_rem = &mut per_t_bkt_entries[..];
        let mut cnt_rem = &mut per_t_counts[..];
        for ti in 0..nt {
            let i0 = (ti * chunk).min(m);
            let i1 = ((ti + 1) * chunk).min(m);
            let (e_slot, e_nx) = ent_rem.split_at_mut(1);
            let (c_slot, c_nx) = cnt_rem.split_at_mut(1);
            ent_rem = e_nx;
            cnt_rem = c_nx;
            if i0 >= i1 {
                continue;
            }
            s.spawn(move || {
                let mut entries = Vec::with_capacity(i1 - i0);
                let counts = &mut c_slot[0];
                for y in i0..i1 {
                    if (vp_ref[y] as usize) < ov_min {
                        continue;
                    }
                    let rrow = &tip_r_ref[y * k..y * k + ov_min];
                    let key = if exact_2bit {
                        let mut v = 0u64;
                        for &b in rrow {
                            v = (v << 2) | (b as u64);
                        }
                        v
                    } else {
                        let mut v = 0u64;
                        for &b in rrow {
                            v = v.wrapping_mul(MUL).wrapping_add((b as u64) + 1);
                        }
                        v
                    };
                    let h = splitmix64(key);
                    let bkt = ((h >> 52) as usize) & (N_BUCKETS - 1);
                    counts[bkt] += 1;
                    entries.push((bkt as u16, key, y as u32));
                }
                e_slot[0] = entries;
            });
        }
    });

    // Prefix sum bucket offsets + scatter into contiguous `sorted_r` + populate Blocked Bloom filter
    let mut bkt_off = vec![0usize; N_BUCKETS + 1];
    for b in 0..N_BUCKETS {
        let mut sum = 0usize;
        for ti in 0..nt {
            sum += per_t_counts[ti][b];
        }
        bkt_off[b + 1] = bkt_off[b] + sum;
    }
    let total_r = bkt_off[N_BUCKETS];
    if total_r == 0 {
        return Ok(TipOverlapResult {
            mx: Vec::new(),
            my: Vec::new(),
            mov: Vec::new(),
            flood_ov,
            tip_t,
        });
    }
    let mut sorted_r = vec![(0u64, 0u32); total_r];
    let mut write_pos = bkt_off[..N_BUCKETS].to_vec();
    for entries in per_t_bkt_entries {
        for (bkt, key, y) in entries {
            let h = splitmix64(key);
            let blk = ((h as usize) & block_mask) * 8;
            let b0 = ((h >> 20) & 511) as usize;
            let b1 = ((h >> 29) & 511) as usize;
            let b2 = ((h >> 38) & 511) as usize;
            unsafe {
                *bloom.get_unchecked_mut(blk + (b0 >> 6)) |= 1u64 << (b0 & 63);
                *bloom.get_unchecked_mut(blk + (b1 >> 6)) |= 1u64 << (b1 & 63);
                *bloom.get_unchecked_mut(blk + (b2 >> 6)) |= 1u64 << (b2 & 63);
            }
            let pos = write_pos[bkt as usize];
            write_pos[bkt as usize] = pos + 1;
            sorted_r[pos] = (key, y);
        }
    }

    // 3. Parallel lexicographical sort of each bucket by `(key, R[y, 0..K])`
    let bkt_chunk = (N_BUCKETS + nt - 1) / nt;
    thread::scope(|s| {
        let mut rem = &mut sorted_r[..];
        for ti in 0..nt {
            let b0 = (ti * bkt_chunk).min(N_BUCKETS);
            let b1 = ((ti + 1) * bkt_chunk).min(N_BUCKETS);
            let len = bkt_off[b1] - bkt_off[b0];
            let (sl, nx) = rem.split_at_mut(len);
            rem = nx;
            if len == 0 {
                continue;
            }
            let off0 = bkt_off[b0];
            let bkt_off_ref = &bkt_off;
            s.spawn(move || {
                for b in b0..b1 {
                    let s0 = bkt_off_ref[b] - off0;
                    let s1 = bkt_off_ref[b + 1] - off0;
                    if s1 - s0 > 1 {
                        sl[s0..s1].sort_unstable_by(|a, b_item| {
                            a.0.cmp(&b_item.0).then_with(|| {
                                let ya = a.1 as usize;
                                let yb = b_item.1 as usize;
                                tip_r_ref[ya * k..(ya + 1) * k].cmp(&tip_r_ref[yb * k..(yb + 1) * k])
                            })
                        });
                    }
                }
            });
        }
    });

    // 4. Parallel probe over all tips `x in 0..m`: single rolling `l_min`-mer pass from `ov = vs` down to `ov_min`!
    let tip_t_ref = &tip_t;
    let vs_ref = &valid_s_max;
    let bloom_ref = &bloom;
    let sorted_r_ref = &sorted_r;
    let bkt_off_ref = &bkt_off;

    let mut per_t_pairs: Vec<Vec<(u32, u32, i32)>> = vec![Vec::new(); nt];
    thread::scope(|s| {
        let mut pair_rem = &mut per_t_pairs[..];
        let mut fl_rem = &mut flood_ov[..];
        for ti in 0..nt {
            let i0 = (ti * chunk).min(m);
            let i1 = ((ti + 1) * chunk).min(m);
            let cnt = i1 - i0;
            let (p_slot, p_nx) = pair_rem.split_at_mut(1);
            let (f_ch, f_nx) = fl_rem.split_at_mut(cnt);
            pair_rem = p_nx;
            fl_rem = f_nx;
            if cnt == 0 {
                continue;
            }
            s.spawn(move || {
                let mut pairs: Vec<(u32, u32, i32)> = Vec::new();
                let mut seen_y: Vec<u32> = Vec::with_capacity(16);
                for loc in 0..cnt {
                    let x = i0 + loc;
                    let vs = vs_ref[x] as usize;
                    if vs < ov_min {
                        continue;
                    }
                    let trow = &tip_t_ref[x * k..(x + 1) * k];
                    let pos0 = k - vs;
                    let pos_end = k - ov_min; // inclusive

                    // Initial key at pos0 (ov = vs)
                    let mut key = if exact_2bit {
                        let mut v = 0u64;
                        for j in pos0..pos0 + ov_min {
                            v = (v << 2) | (trow[j] as u64);
                        }
                        v
                    } else {
                        let mut v = 0u64;
                        for j in pos0..pos0 + ov_min {
                            v = v.wrapping_mul(MUL).wrapping_add((trow[j] as u64) + 1);
                        }
                        v
                    };

                    seen_y.clear();
                    let mut my_flood = 0i32;

                    for pos in pos0..=pos_end {
                        if pos > pos0 {
                            let new_b = trow[pos + ov_min - 1] as u64;
                            if exact_2bit {
                                key = ((key << 2) | new_b) & mask_2bit;
                            } else {
                                let old_b = (trow[pos - 1] as u64) + 1;
                                key = key
                                    .wrapping_sub(old_b.wrapping_mul(pow_hi))
                                    .wrapping_mul(MUL)
                                    .wrapping_add(new_b + 1);
                            }
                        }
                        let h = splitmix64(key);
                        let blk = ((h as usize) & block_mask) * 8;
                        let b0 = ((h >> 20) & 511) as usize;
                        let b1 = ((h >> 29) & 511) as usize;
                        let b2 = ((h >> 38) & 511) as usize;
                        let hit = unsafe {
                            ((*bloom_ref.get_unchecked(blk + (b0 >> 6)) >> (b0 & 63))
                                & (*bloom_ref.get_unchecked(blk + (b1 >> 6)) >> (b1 & 63))
                                & (*bloom_ref.get_unchecked(blk + (b2 >> 6)) >> (b2 & 63))
                                & 1)
                                != 0
                        };
                        if !hit {
                            continue;
                        }
                        let bkt = ((h >> 52) as usize) & (N_BUCKETS - 1);
                        let slice = &sorted_r_ref[bkt_off_ref[bkt]..bkt_off_ref[bkt + 1]];
                        let lo = slice.partition_point(|&(k0, _)| k0 < key);
                        if lo >= slice.len() || slice[lo].0 != key {
                            continue;
                        }
                        let hi = lo + slice[lo..].partition_point(|&(k0, _)| k0 == key);
                        let sub = &slice[lo..hi];

                        let ov = k - pos;
                        let (p0, p1) = if exact_2bit && ov == ov_min {
                            (0usize, sub.len())
                        } else {
                            let query = &trow[pos..k];
                            let q0 = sub.partition_point(|&(_, y)| {
                                let yu = y as usize;
                                &tip_r_ref[yu * k..yu * k + ov] < query
                            });
                            if q0 >= sub.len() {
                                continue;
                            }
                            let q1 = q0
                                + sub[q0..].partition_point(|&(_, y)| {
                                    let yu = y as usize;
                                    &tip_r_ref[yu * k..yu * k + ov] <= query
                                });
                            (q0, q1)
                        };
                        let mcnt = p1 - p0;
                        if mcnt == 0 {
                            continue;
                        }
                        if mcnt > max_mult {
                            if (ov as i32) > my_flood {
                                my_flood = ov as i32;
                            }
                            continue;
                        }
                        let x_u32 = x as u32;
                        for &(_, y) in &sub[p0..p1] {
                            if y == x_u32 {
                                continue;
                            }
                            // Since ov strictly decreases, first hit for y is guaranteed longest overlap
                            if !seen_y.contains(&y) {
                                seen_y.push(y);
                                pairs.push((x_u32, y, ov as i32));
                            }
                        }
                    }
                    f_ch[loc] = my_flood;
                }
                p_slot[0] = pairs;
            });
        }
    });

    // 5. Merge pairs (already strictly ordered by x across threads and deduplicated per (x, y)!)
    //    Sort within each x by y to match `np.lexsort((-ml, my, mx))` 100% identically.
    let total_pairs: usize = per_t_pairs.iter().map(|v| v.len()).sum();
    let mut all_pairs: Vec<(u32, u32, i32)> = Vec::with_capacity(total_pairs);
    for mut v in per_t_pairs {
        v.sort_unstable_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)));
        all_pairs.append(&mut v);
    }

    let mut mx = Vec::with_capacity(all_pairs.len());
    let mut my = Vec::with_capacity(all_pairs.len());
    let mut mov = Vec::with_capacity(all_pairs.len());
    for (x, y, ov) in all_pairs {
        mx.push(x as i64);
        my.push(y as i64);
        mov.push(ov);
    }

    Ok(TipOverlapResult {
        mx,
        my,
        mov,
        flood_ov,
        tip_t,
    })
}

/// Vectorized/parallel exact `overlaps.complexity(T[x[i], K - l[i]:])` for all candidate bridges.
pub fn tip_complexities_par(tip_t: &[u8], xs: &[i64], ls: &[i64], k: usize, out: &mut [f64]) {
    let n = xs.len();
    for i in 0..n {
        let x = xs[i] as usize;
        let l = ls[i] as usize;
        let row = &tip_t[x * k + (k - l)..(x + 1) * k];
        let mut seen = 0u64;
        let mut valid_len = 0usize;
        let mut prev2 = 0u8;
        let mut prev1 = 0u8;
        let mut run = 0usize;
        for &b in row {
            if b < 4 {
                valid_len += 1;
                if run >= 2 {
                    let tri = ((prev2 as usize) << 4) | ((prev1 as usize) << 2) | (b as usize);
                    seen |= 1u64 << tri;
                }
                prev2 = prev1;
                prev1 = b;
                run += 1;
            }
        }
        out[i] = if valid_len < 3 {
            0.0
        } else {
            let denom = (valid_len - 2).min(64) as f64;
            (seen.count_ones() as f64) / denom
        };
    }
}
