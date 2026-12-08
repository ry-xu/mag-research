//! Direction #29: Read-Path (A -> B -> C) + Flanking GC / 4-mer Composition Graph
//!
//! Threads raw paired-end reads onto a compacted unitig GFA with base-level identity
//! verification (>=97% id, GFA-consistent chaining) to preserve multi-unitig read identity
//! `(A -> R -> B)` and mate-pair paths `(path_R1, path_R2)` along with local read & flanking
//! GC% + canonical 136-dim 4-mer (TNF) composition.

use crate::io::{load_reads, par_fold, FxHashMap, Reads};
use crate::paths::{entry_end, exit_end, lkey};
use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::Path;
use std::time::Instant;

const K_SEED: usize = 31;
const W_MIN: usize = 6;
const MAX_SEED_OCC: usize = 64;
const MAX_MATE_REPEAT_BP: usize = 900;

#[inline(always)]
fn mix64(mut x: u64) -> u64 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58476d1ce4e5b9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94d049bb133111eb);
    x ^ (x >> 31)
}

#[inline(always)]
fn enc_base(b: u8) -> u8 {
    match b {
        b'A' | b'a' => 0,
        b'C' | b'c' => 1,
        b'G' | b'g' => 2,
        b'T' | b't' => 3,
        _ => 4,
    }
}

#[inline(always)]
fn dec_base(c: u8) -> u8 {
    match c {
        0 => b'A',
        1 => b'C',
        2 => b'G',
        3 => b'T',
        _ => b'N',
    }
}

#[inline(always)]
fn comp_base(c: u8) -> u8 {
    if c < 4 { 3 - c } else { 4 }
}

fn build_tnf136_lut() -> [u8; 256] {
    let mut lut = [0u8; 256];
    let mut map = [255u8; 256];
    let mut nxt = 0u8;
    for x in 0..256usize {
        let mut rc = 0usize;
        let mut t = x;
        for _ in 0..4 {
            rc = (rc << 2) | (3 - (t & 3));
            t >>= 2;
        }
        let c = x.min(rc);
        if map[c] == 255 {
            map[c] = nxt;
            nxt += 1;
        }
        lut[x] = map[c];
    }
    lut
}

fn seq_gc_and_tnf(seq: &[u8], lut: &[u8; 256]) -> (u32, u32, [u32; 136]) {
    let mut gc = 0u32;
    let mut acgt = 0u32;
    let mut tnf = [0u32; 136];
    let mut code = 0usize;
    let mut valid = 0usize;
    for &b in seq {
        if b < 4 {
            acgt += 1;
            if b == 1 || b == 2 {
                gc += 1;
            }
            code = ((code << 2) | (b as usize)) & 255;
            valid += 1;
            if valid >= 4 {
                tnf[lut[code] as usize] += 1;
            }
        } else {
            valid = 0;
        }
    }
    (gc, acgt, tnf)
}

pub struct GfaNode {
    pub uid: u32,
    pub seq: Vec<u8>,
    pub gc_cnt: u32,
    pub acgt_cnt: u32,
    pub kmer_cov: f32,
    pub depth: Vec<f32>,
    pub reads: Vec<f32>,
}

pub struct GfaGraph {
    pub k: usize,
    pub nsamples: usize,
    pub nodes: Vec<GfaNode>,          // dense index 0..n (sorted by uid)
    pub uid_to_dense: HashMap<u32, u32>,
    pub adj: Vec<Vec<u32>>,           // 2*n ends, dense end ids, sorted & deduped
}

impl GfaGraph {
    #[inline]
    pub fn has_edge(&self, e_from: u32, e_to: u32) -> bool {
        self.adj[e_from as usize].binary_search(&e_to).is_ok()
    }
    #[inline]
    pub fn total_depth(&self, u: usize) -> f64 {
        let d: f64 = self.nodes[u].depth.iter().map(|&x| x as f64).sum();
        if d > 0.0 { d } else { self.nodes[u].kmer_cov as f64 }
    }
}

pub fn load_gfa_and_prof(gfa_path: &str, prof_path: Option<&str>) -> GfaGraph {
    let f = BufReader::with_capacity(
        1 << 20,
        File::open(gfa_path).unwrap_or_else(|e| panic!("open {}: {}", gfa_path, e)),
    );
    let mut raw_nodes: Vec<(u32, Vec<u8>, f32)> = Vec::new();
    let mut raw_edges: Vec<(u32, bool, u32, bool)> = Vec::new();
    let mut k = 119usize;

    for line in f.lines() {
        let l = line.unwrap();
        if l.starts_with("S\t") {
            let mut it = l.split('\t');
            let _ = it.next();
            let name = match it.next() { Some(s) => s, None => continue };
            let seq_s = match it.next() { Some(s) => s, None => continue };
            let uid: u32 = name.trim_start_matches('u').parse().unwrap();
            let seq: Vec<u8> = seq_s.bytes().map(enc_base).collect();
            let mut dp = 0.0f32;
            for tok in it {
                if let Some(v) = tok.strip_prefix("dp:f:") {
                    dp = v.parse().unwrap_or(0.0);
                }
            }
            raw_nodes.push((uid, seq, dp));
        } else if l.starts_with("L\t") {
            let parts: Vec<&str> = l.split('\t').collect();
            if parts.len() >= 6 {
                let ua: u32 = parts[1].trim_start_matches('u').parse().unwrap();
                let oa = parts[2] == "+";
                let ub: u32 = parts[3].trim_start_matches('u').parse().unwrap();
                let ob = parts[4] == "+";
                if let Some(ov_s) = parts[5].strip_suffix('M') {
                    if let Ok(ov) = ov_s.parse::<usize>() {
                        if ov > 0 { k = ov + 1; }
                    }
                }
                raw_edges.push((ua, oa, ub, ob));
            }
        }
    }

    raw_nodes.sort_unstable_by_key(|x| x.0);
    let n = raw_nodes.len();
    let mut uid_to_dense = HashMap::with_capacity(n * 2);
    let mut nodes = Vec::with_capacity(n);
    for (idx, (uid, seq, dp)) in raw_nodes.into_iter().enumerate() {
        let mut gc = 0u32;
        let mut acgt = 0u32;
        for &b in &seq {
            if b < 4 {
                acgt += 1;
                if b == 1 || b == 2 { gc += 1; }
            }
        }
        uid_to_dense.insert(uid, idx as u32);
        nodes.push(GfaNode {
            uid,
            seq,
            gc_cnt: gc,
            acgt_cnt: acgt,
            kmer_cov: dp,
            depth: Vec::new(),
            reads: Vec::new(),
        });
    }

    let mut adj: Vec<Vec<u32>> = vec![Vec::new(); 2 * n];
    for (ua, oa, ub, ob) in raw_edges {
        if let (Some(&da), Some(&db)) = (uid_to_dense.get(&ua), uid_to_dense.get(&ub)) {
            let ea = if oa { 2 * da + 1 } else { 2 * da };
            let eb = if ob { 2 * db } else { 2 * db + 1 };
            adj[ea as usize].push(eb);
            adj[eb as usize].push(ea);
        }
    }
    for v in &mut adj {
        v.sort_unstable();
        v.dedup();
    }

    let mut nsamples = 1usize;
    if let Some(pp) = prof_path {
        if Path::new(pp).is_file() {
            let pf = BufReader::with_capacity(1 << 20, File::open(pp).unwrap());
            let mut lines = pf.lines();
            if let Some(Ok(hdr)) = lines.next() {
                let cols: Vec<&str> = hdr.split('\t').collect();
                let mut td_cols: Vec<usize> = Vec::new();
                let mut tr_cols: Vec<usize> = Vec::new();
                for (i, &c) in cols.iter().enumerate() {
                    if c.starts_with("touch_depth_s") {
                        td_cols.push(i);
                    } else if c.starts_with("touch_reads_s") {
                        tr_cols.push(i);
                    }
                }
                if td_cols.is_empty() {
                    for (i, &c) in cols.iter().enumerate() {
                        if c.starts_with("depth_s") { td_cols.push(i); }
                        if c.starts_with("reads_s") { tr_cols.push(i); }
                    }
                }
                nsamples = td_cols.len().max(1);
                for nd in &mut nodes {
                    nd.depth = vec![0.0f32; nsamples];
                    nd.reads = vec![0.0f32; nsamples];
                }
                for lres in lines {
                    let l = lres.unwrap();
                    let parts: Vec<&str> = l.split('\t').collect();
                    if parts.is_empty() { continue; }
                    if let Ok(uid) = parts[0].trim_start_matches('u').parse::<u32>() {
                        if let Some(&d) = uid_to_dense.get(&uid) {
                            let nd = &mut nodes[d as usize];
                            for (s, &ci) in td_cols.iter().enumerate() {
                                if ci < parts.len() {
                                    nd.depth[s] = parts[ci].parse().unwrap_or(0.0);
                                }
                            }
                            for (s, &ci) in tr_cols.iter().enumerate() {
                                if ci < parts.len() && s < nsamples {
                                    nd.reads[s] = parts[ci].parse().unwrap_or(0.0);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    for nd in &mut nodes {
        if nd.depth.is_empty() {
            nd.depth = vec![nd.kmer_cov];
            nd.reads = vec![nd.kmer_cov * (nd.seq.len() as f32 / 150.0).max(1.0)];
        }
    }

    GfaGraph { k, nsamples, nodes, uid_to_dense, adj }
}

/// Extract (k=31, w=W_MIN) canonical minimizers into `out` as `(canon_kmer, pos, strand)`.
/// Uses fixed stack ring buffer [_; 8] (W_MIN = 6 -> zero heap ops, zero bounds checks!).
fn extract_minimizers(
    seq: &[u8],
    out: &mut Vec<(u64, u32, u8)>,
    ring: &mut Vec<(u64, u64, u32, u8)>,
) {
    extract_minimizers_w(seq, W_MIN, out, ring);
}

fn extract_minimizers_w(
    seq: &[u8],
    w_min: usize,
    out: &mut Vec<(u64, u32, u8)>,
    _ring: &mut Vec<(u64, u64, u32, u8)>,
) {
    out.clear();
    let n = seq.len();
    if n < K_SEED {
        return;
    }
    const MASK: u64 = (1u64 << (2 * K_SEED)) - 1;
    const SHIFT_RC: u32 = (2 * (K_SEED - 1)) as u32;
    let mut fwd = 0u64;
    let mut rev = 0u64;
    let mut valid = 0usize;
    let mut dq: [(u64, u64, u32, u8); 16] = [(0, 0, 0, 0); 16];
    let mut q_head = 0usize;
    let mut q_tail = 0usize;
    let mut last_emitted_pos = u32::MAX;

    for i in 0..n {
        let b = unsafe { *seq.get_unchecked(i) };
        if b >= 4 {
            valid = 0;
            fwd = 0;
            rev = 0;
            q_head = 0;
            q_tail = 0;
            continue;
        }
        fwd = ((fwd << 2) | (b as u64)) & MASK;
        rev = (rev >> 2) | (((3 - b) as u64) << SHIFT_RC);
        valid += 1;
        if valid < K_SEED {
            continue;
        }
        let pos = (i + 1 - K_SEED) as u32;
        let (canon, strand) = if fwd <= rev { (fwd, 0u8) } else { (rev, 1u8) };
        let h = mix64(canon);

        while q_tail > q_head && dq[(q_tail - 1) & 15].0 > h {
            q_tail -= 1;
        }
        dq[q_tail & 15] = (h, canon, pos, strand);
        q_tail += 1;
        while q_tail > q_head && dq[q_head & 15].2 + (w_min as u32) <= pos {
            q_head += 1;
        }
        if valid >= K_SEED + w_min - 1 {
            let best = dq[q_head & 15];
            if best.2 != last_emitted_pos {
                last_emitted_pos = best.2;
                out.push((best.1, best.2, best.3));
            }
        }
    }
    if out.is_empty() && q_tail > q_head {
        let best = dq[q_head & 15];
        out.push((best.1, best.2, best.3));
    }
}

#[inline(always)]
fn prefetch_read<T>(ptr: *const T) {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        std::arch::asm!("prfm pldl1keep, [{p}]", p = in(reg) ptr, options(nostack, readonly, preserves_flags));
    }
    #[cfg(target_arch = "x86_64")]
    unsafe {
        std::arch::x86_64::_mm_prefetch(ptr as *const i8, std::arch::x86_64::_MM_HINT_T0);
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    let _ = ptr;
}

/// Compact open-addressed CSR seed index with exact neighbor-subsumption metadata:
/// - Single-occurrence seeds (`SINGLE_BIT` set) live inline in `table` (zero `locs` indirection).
/// - Multi-occurrence seeds (`2..=MAX_SEED_OCC`) store 3 header u64s before their `cnt` locs:
///   `[sub_l_ck, sub_r_ck, meta]` where `sub_l`/`sub_r` prove every loc of `ck` is already covered
///   by the immediately preceding read minimizer `prev_min` (100% mathematically bit-exact!).
struct SeedIndex {
    tables: Vec<Vec<(u64, u64)>>, // 64 shards; (ck, meta): meta==0 empty; SINGLE_BIT|loc; or ((off<<16)|cnt), cnt==0xFFFF masked
    locs: Vec<u64>,
    node_lens: Vec<i32>,
    blk_off: Vec<u32>,
    non_unique_blk: Vec<u64>,
}

#[inline(always)]
fn seed_home(h: u64, cap: usize) -> usize {
    let u = h.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    ((u as u128 * cap as u128) >> 64) as usize
}

#[derive(Clone, Copy)]
struct RawOcc {
    ck: u64,
    loc: u64,
    l_ck: u64,
    r_ck: u64,
    l_df: u16, // 0 = NONE; else (delta << 1) | flip
    r_df: u16, // 0 = NONE; else (delta << 1) | flip
}

impl SeedIndex {
    fn build(g: &GfaGraph, threads: usize) -> Self {
        Self::build_ex(g, threads, W_MIN, MAX_SEED_OCC, 0)
    }
    fn build_ex(g: &GfaGraph, threads: usize, w_min: usize, max_occ: usize, min_iso_len: usize) -> Self {
        let t0 = Instant::now();
        let n = g.nodes.len();
        const NSH: usize = 64;
        const SINGLE_BIT: u64 = 1u64 << 63;
        let tot_bp: usize = g.nodes.iter().map(|x| x.seq.len()).sum();
        let n_batches: usize = if tot_bp >= 800_000_000 { 4 } else if tot_bp >= 300_000_000 { 2 } else { 1 };
        let sh_per_batch = NSH / n_batches;
        let mut tables: Vec<Vec<(u64, u64)>> = (0..NSH).map(|_| Vec::new()).collect();
        let mut locs: Vec<u64> = Vec::new();
        let mut total_keys = 0usize;
        let mut total_locs = 0usize;

        for batch in 0..n_batches {
            let s_lo = batch * sh_per_batch;
            let s_hi = s_lo + sh_per_batch;
            let parts: Vec<Vec<Vec<RawOcc>>> = par_fold(
                n,
                2048,
                threads,
                || (0..sh_per_batch).map(|_| Vec::new()).collect::<Vec<_>>(),
                |sh, a, b| {
                    let mut mins = Vec::with_capacity(256);
                    let mut ring = Vec::with_capacity(256);
                    for u in a..b {
                        if min_iso_len > 0
                            && g.nodes[u].seq.len() < min_iso_len
                            && g.adj[2 * u].is_empty()
                            && g.adj[2 * u + 1].is_empty()
                        {
                            continue;
                        }
                        extract_minimizers_w(&g.nodes[u].seq, w_min, &mut mins, &mut ring);
                        let nm = mins.len();
                        for idx_m in 0..nm {
                            let (ck, pos, st) = mins[idx_m];
                            let h = mix64(ck);
                            let s = (h as usize) & (NSH - 1);
                            if s < s_lo || s >= s_hi {
                                continue;
                            }
                            let (l_ck, l_df) = if st == 0 {
                                if idx_m > 0 {
                                    let (pck, ppos, pst) = mins[idx_m - 1];
                                    let d = pos.saturating_sub(ppos);
                                    if d >= 1 && d <= 255 {
                                        (pck, ((d as u16) << 1) | (pst as u16))
                                    } else { (u64::MAX, 0) }
                                } else { (u64::MAX, 0) }
                            } else {
                                if idx_m + 1 < nm {
                                    let (nck, npos, nst) = mins[idx_m + 1];
                                    let d = npos.saturating_sub(pos);
                                    if d >= 1 && d <= 255 {
                                        (nck, ((d as u16) << 1) | ((nst ^ 1) as u16))
                                    } else { (u64::MAX, 0) }
                                } else { (u64::MAX, 0) }
                            };
                            let (r_ck, r_df) = if st == 0 {
                                if idx_m + 1 < nm {
                                    let (nck, npos, nst) = mins[idx_m + 1];
                                    let d = npos.saturating_sub(pos);
                                    if d >= 1 && d <= 255 {
                                        (nck, ((d as u16) << 1) | (nst as u16))
                                    } else { (u64::MAX, 0) }
                                } else { (u64::MAX, 0) }
                            } else {
                                if idx_m > 0 {
                                    let (pck, ppos, pst) = mins[idx_m - 1];
                                    let d = pos.saturating_sub(ppos);
                                    if d >= 1 && d <= 255 {
                                        (pck, ((d as u16) << 1) | ((pst ^ 1) as u16))
                                    } else { (u64::MAX, 0) }
                                } else { (u64::MAX, 0) }
                            };
                            let loc = ((u as u64) << 32) | ((pos as u64) << 1) | (st as u64);
                            sh[s - s_lo].push(RawOcc { ck, loc, l_ck, r_ck, l_df, r_df });
                        }
                    }
                },
            );

            let mut shard_vecs: Vec<Vec<RawOcc>> = (0..sh_per_batch).map(|_| Vec::new()).collect();
            for p in parts {
                for (si, mut v) in p.into_iter().enumerate() {
                    shard_vecs[si].append(&mut v);
                }
            }
            let mut sh_res: Vec<(Vec<(u64, u32, u16, u64, u64, u32)>, Vec<u64>)> =
                (0..sh_per_batch).map(|_| (Vec::new(), Vec::new())).collect();
            let mut shard_slices: Vec<&mut Vec<RawOcc>> = shard_vecs.iter_mut().collect();
            let mut out_slices: Vec<&mut (Vec<(u64, u32, u16, u64, u64, u32)>, Vec<u64>)> = sh_res.iter_mut().collect();
            std::thread::scope(|sc| {
                let chunk = (sh_per_batch + threads - 1) / threads.max(1);
                let mut s_rem = &mut shard_slices[..];
                let mut o_rem = &mut out_slices[..];
                while !s_rem.is_empty() {
                    let take = chunk.min(s_rem.len());
                    let (s_cur, s_rest) = s_rem.split_at_mut(take);
                    let (o_cur, o_rest) = o_rem.split_at_mut(take);
                    s_rem = s_rest;
                    o_rem = o_rest;
                    sc.spawn(move || {
                        for (sv, (kout, lout)) in s_cur.iter_mut().zip(o_cur.iter_mut()) {
                            sv.sort_unstable_by(|a, b| a.ck.cmp(&b.ck).then(a.loc.cmp(&b.loc)));
                            let mut i = 0;
                            let m = sv.len();
                            while i < m {
                                let key = sv[i].ck;
                                let mut j = i + 1;
                                while j < m && sv[j].ck == key {
                                    j += 1;
                                }
                                let cnt = j - i;
                                if cnt <= max_occ {
                                    let off = lout.len() as u32;
                                    let mut l_ck = sv[i].l_ck;
                                    let mut l_df = sv[i].l_df;
                                    let mut r_ck = sv[i].r_ck;
                                    let mut r_df = sv[i].r_df;
                                    for k in i..j {
                                        let r = &sv[k];
                                        lout.push(r.loc);
                                        if cnt >= 2 {
                                            if l_df != 0 && (r.l_df != l_df || r.l_ck != l_ck) {
                                                l_df = 0;
                                                l_ck = u64::MAX;
                                            }
                                            if r_df != 0 && (r.r_df != r_df || r.r_ck != r_ck) {
                                                r_df = 0;
                                                r_ck = u64::MAX;
                                            }
                                        }
                                    }
                                    let packed_df = (l_df as u32) | ((r_df as u32) << 16);
                                    kout.push((key, off, cnt as u16, l_ck, r_ck, packed_df));
                                } else {
                                    kout.push((key, 0, 0xFFFF, u64::MAX, u64::MAX, 0));
                                }
                                i = j;
                            }
                            sv.clear();
                            sv.shrink_to_fit();
                        }
                    });
                }
            });
            drop(shard_vecs);

            for (si, (kvec, lvec)) in sh_res.into_iter().enumerate() {
                total_keys += kvec.len();
                total_locs += lvec.len();
                let cap = (kvec.len() * 125 / 100 + 16).max(16);
                let mut tbl = vec![(0u64, 0u64); cap];
                for (ck, off, cnt, l_ck, r_ck, packed_df) in kvec {
                    let h = mix64(ck);
                    let mut slot = seed_home(h, cap);
                    while tbl[slot].1 != 0 {
                        slot += 1;
                        if slot == cap {
                            slot = 0;
                        }
                    }
                    let m = if cnt == 0xFFFF {
                        0xFFFF
                    } else if cnt == 1 {
                        SINGLE_BIT | lvec[off as usize]
                    } else {
                        let dst_off = locs.len() as u64;
                        locs.push(l_ck);
                        locs.push(r_ck);
                        locs.push(packed_df as u64);
                        let s0 = off as usize;
                        locs.extend_from_slice(&lvec[s0..s0 + cnt as usize]);
                        (dst_off << 16) | (cnt as u64)
                    };
                    tbl[slot] = (ck, m);
                }
                tables[s_lo + si] = tbl;
            }
            crate::mem::relief();
        }

        let is_unmasked = |qck: u64| -> bool {
            if qck == u64::MAX {
                return false;
            }
            let h = mix64(qck);
            let tbl = unsafe { tables.get_unchecked((h as usize) & (NSH - 1)) };
            let cap = tbl.len();
            if cap == 0 {
                return false;
            }
            let mut slot = seed_home(h, cap);
            loop {
                let (k, m) = unsafe { *tbl.get_unchecked(slot) };
                if m == 0 {
                    return false;
                }
                if k == qck {
                    return (m & SINGLE_BIT) != 0 || (m & 0xFFFF) != 0xFFFF;
                }
                slot += 1;
                if slot == cap {
                    slot = 0;
                }
            }
        };
        for tbl in &tables {
            for &(_, m) in tbl {
                if m != 0 && (m & SINGLE_BIT) == 0 {
                    let cnt = (m & 0xFFFF) as usize;
                    if cnt != 0xFFFF {
                        let off = (m >> 16) as usize;
                        let mut df = locs[off + 2];
                        if (df & 0xFFFF) != 0 && !is_unmasked(locs[off]) {
                            locs[off] = u64::MAX;
                            df &= !0xFFFFu64;
                        }
                        if ((df >> 16) & 0xFFFF) != 0 && !is_unmasked(locs[off + 1]) {
                            locs[off + 1] = u64::MAX;
                            df &= 0xFFFFu64;
                        }
                        locs[off + 2] = df;
                    }
                }
            }
        }

        let node_lens: Vec<i32> = g.nodes.iter().map(|nd| nd.seq.len() as i32).collect();
        let mut blk_off: Vec<u32> = Vec::with_capacity(n + 1);
        let mut cur_blk = 0u32;
        for &nl in &node_lens {
            blk_off.push(cur_blk);
            cur_blk += ((nl as usize + 63) >> 6) as u32;
        }
        blk_off.push(cur_blk);
        let mut non_unique_blk = vec![0u64; ((cur_blk as usize) + 63) >> 6];
        // Mark every 64-bp block containing any multi-occurrence (cnt >= 2) or masked (0xFFFF) minimizer.
        for tbl in &tables {
            for &(_, m) in tbl {
                if m != 0 && (m & SINGLE_BIT) == 0 {
                    let cnt = (m & 0xFFFF) as usize;
                    if cnt != 0xFFFF {
                        let off = (m >> 16) as usize;
                        for &loc in &locs[off + 3..off + 3 + cnt] {
                            let u = (loc >> 32) as usize;
                            let upos = ((loc >> 1) & 0x7FFF_FFFF) as usize;
                            let b_idx = (blk_off[u] as usize) + (upos >> 6);
                            non_unique_blk[b_idx >> 6] |= 1u64 << (b_idx & 63);
                        }
                    }
                }
            }
        }
        // Also mark blocks containing masked (cnt > max_occ) minimizers by scanning unitigs only if any masked exist.
        let any_masked = tables.iter().any(|tbl| tbl.iter().any(|&(_, m)| m == 0xFFFF));
        if any_masked {
            let masked_blks: Vec<Vec<usize>> = par_fold(n, 2048, threads, Vec::new, |out, a, b| {
                let mut mins = Vec::with_capacity(256);
                let mut ring = Vec::new();
                for u in a..b {
                    if min_iso_len > 0
                        && g.nodes[u].seq.len() < min_iso_len
                        && g.adj[2 * u].is_empty()
                        && g.adj[2 * u + 1].is_empty()
                    {
                        continue;
                    }
                    extract_minimizers_w(&g.nodes[u].seq, w_min, &mut mins, &mut ring);
                    let bo = blk_off[u] as usize;
                    for &(ck, pos, _) in &mins {
                        let h = mix64(ck);
                        let tbl = unsafe { tables.get_unchecked((h as usize) & (NSH - 1)) };
                        let cap = tbl.len();
                        if cap == 0 { continue; }
                        let mut slot = seed_home(h, cap);
                        loop {
                            let (k, m) = unsafe { *tbl.get_unchecked(slot) };
                            if m == 0 { break; }
                            if k == ck {
                                if m == 0xFFFF {
                                    out.push(bo + ((pos as usize) >> 6));
                                }
                                break;
                            }
                            slot += 1;
                            if slot == cap { slot = 0; }
                        }
                    }
                }
            });
            for part in masked_blks {
                for b_idx in part {
                    non_unique_blk[b_idx >> 6] |= 1u64 << (b_idx & 63);
                }
            }
        }

        let n_active = if min_iso_len > 0 {
            (0..n).filter(|&u| g.nodes[u].seq.len() >= min_iso_len || !g.adj[2 * u].is_empty() || !g.adj[2 * u + 1].is_empty()).count()
        } else {
            n
        };
        eprintln!(
            "[readpath-idx] {}/{} active unitigs -> {} unique 31-mer minimizers, {} locs ({:.2}s)",
            n_active,
            n,
            total_keys,
            total_locs,
            t0.elapsed().as_secs_f64()
        );
        SeedIndex { tables, locs, node_lens, blk_off, non_unique_blk }
    }

    #[inline(always)]
    fn lookup_single(&self, ck: u64) -> Option<u64> {
        const SINGLE_BIT: u64 = 1u64 << 63;
        let h = mix64(ck);
        let tbl = unsafe { self.tables.get_unchecked((h as usize) & 63) };
        let cap = tbl.len();
        if cap == 0 {
            return None;
        }
        let mut slot = seed_home(h, cap);
        loop {
            let (k, m) = unsafe { *tbl.get_unchecked(slot) };
            if m == 0 {
                return None;
            }
            if k == ck {
                return if (m & SINGLE_BIT) != 0 { Some(m & !SINGLE_BIT) } else { None };
            }
            slot += 1;
            if slot == cap {
                slot = 0;
            }
        }
    }

    #[inline(always)]
    fn span_all_unique(&self, u: usize, lo: usize, hi: usize) -> bool {
        let bo = unsafe { *self.blk_off.get_unchecked(u) } as usize;
        let b0 = bo + (lo >> 6);
        let b1 = bo + (hi.saturating_sub(1) >> 6);
        for b in b0..=b1 {
            if (unsafe { *self.non_unique_blk.get_unchecked(b >> 6) } & (1u64 << (b & 63))) != 0 {
                return false;
            }
        }
        true
    }

    #[inline(always)]
    fn for_each_with_prev<F: FnMut(u64)>(
        &self,
        ck: u64,
        rpos: u32,
        rst: u8,
        prev_min: Option<(u64, u32, u8)>,
        mut f: F,
    ) {
        const SINGLE_BIT: u64 = 1u64 << 63;
        let h = mix64(ck);
        let tbl = unsafe { self.tables.get_unchecked((h as usize) & 63) };
        let cap = tbl.len();
        if cap == 0 {
            return;
        }
        let mut slot = seed_home(h, cap);
        loop {
            let (k, m) = unsafe { *tbl.get_unchecked(slot) };
            if m == 0 {
                return;
            }
            if k == ck {
                if (m & SINGLE_BIT) != 0 {
                    f(m & !SINGLE_BIT);
                } else {
                    let cnt = (m & 0xFFFF) as usize;
                    if cnt != 0xFFFF {
                        let off = (m >> 16) as usize;
                        if let Some((pck, ppos, pst)) = prev_min {
                            let df = unsafe { *self.locs.get_unchecked(off + 2) };
                            if rst == 0 {
                                let ldf = (df & 0xFFFF) as u32;
                                if ldf != 0
                                    && unsafe { *self.locs.get_unchecked(off) } == pck
                                    && (ldf >> 1) == rpos.wrapping_sub(ppos)
                                    && (ldf & 1) as u8 == pst
                                {
                                    return;
                                }
                            } else {
                                let rdf = ((df >> 16) & 0xFFFF) as u32;
                                if rdf != 0
                                    && unsafe { *self.locs.get_unchecked(off + 1) } == pck
                                    && (rdf >> 1) == rpos.wrapping_sub(ppos)
                                    && (1u8 ^ ((rdf & 1) as u8)) == pst
                                {
                                    return;
                                }
                            }
                        }
                        for &loc in unsafe { self.locs.get_unchecked(off + 3..off + 3 + cnt) } {
                            f(loc);
                        }
                    }
                }
                return;
            }
            slot += 1;
            if slot == cap {
                slot = 0;
            }
        }
    }
}

#[derive(Clone, Copy)]
struct Seg {
    u: u32,
    rev: bool,
    r_lo: u16,
    r_hi: u16,
    mm: u16,
    hits_start: bool,
    hits_end: bool,
}

#[inline(always)]
fn count_mm_acgt_fast(a: &[u8], b: &[u8]) -> usize {
    let n = a.len();
    let mut mm = 0usize;
    let mut j = 0usize;
    #[cfg(target_arch = "aarch64")]
    unsafe {
        use std::arch::aarch64::*;
        let v4 = vdupq_n_u8(4);
        let v1 = vdupq_n_u8(1);
        while j + 16 <= n {
            let va = vld1q_u8(a.as_ptr().add(j));
            let vb = vld1q_u8(b.as_ptr().add(j));
            let neq = vmvnq_u8(vceqq_u8(va, vb));
            let valid = vandq_u8(vcltq_u8(va, v4), vcltq_u8(vb, v4));
            let m = vandq_u8(vandq_u8(neq, valid), v1);
            mm += vaddvq_u8(m) as usize;
            j += 16;
        }
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    unsafe {
        use std::arch::x86_64::*;
        let vfc = _mm256_set1_epi8(0xFCu8 as i8);
        let vzero = _mm256_setzero_si256();
        while j + 32 <= n {
            let va = _mm256_loadu_si256(a.as_ptr().add(j) as *const __m256i);
            let vb = _mm256_loadu_si256(b.as_ptr().add(j) as *const __m256i);
            let valid = _mm256_cmpeq_epi8(_mm256_and_si256(_mm256_or_si256(va, vb), vfc), vzero);
            let eq = _mm256_cmpeq_epi8(va, vb);
            let mm_m = (_mm256_movemask_epi8(valid) & !_mm256_movemask_epi8(eq)) as u32;
            mm += mm_m.count_ones() as usize;
            j += 32;
        }
    }
    #[cfg(target_arch = "x86_64")]
    unsafe {
        use std::arch::x86_64::*;
        let vfc = _mm_set1_epi8(0xFCu8 as i8);
        let vzero = _mm_setzero_si128();
        while j + 16 <= n {
            let va = _mm_loadu_si128(a.as_ptr().add(j) as *const __m128i);
            let vb = _mm_loadu_si128(b.as_ptr().add(j) as *const __m128i);
            let valid = _mm_cmpeq_epi8(_mm_and_si128(_mm_or_si128(va, vb), vfc), vzero);
            let eq = _mm_cmpeq_epi8(va, vb);
            let mm_m = (_mm_movemask_epi8(valid) & !_mm_movemask_epi8(eq)) as u32;
            mm += mm_m.count_ones() as usize;
            j += 16;
        }
    }
    while j < n {
        let rb = unsafe { *a.get_unchecked(j) };
        let ub = unsafe { *b.get_unchecked(j) };
        if rb != ub && rb < 4 && ub < 4 {
            mm += 1;
        }
        j += 1;
    }
    mm
}

#[inline]
fn verify_seg(
    read: &[u8],
    rc_read: &[u8],
    useq: &[u8],
    rev: bool,
    diag: i32,
) -> Option<(u16, u16, u16, bool, bool)> {
    let rlen = read.len() as i32;
    let ulen = useq.len() as i32;
    let r_lo = (-diag).max(0);
    let r_hi = (ulen - diag).min(rlen);
    if r_hi <= r_lo {
        return None;
    }
    let ov = (r_hi - r_lo) as usize;
    let hits_start0 = (r_lo + diag) == 0;
    let hits_end0 = (r_hi + diag) == ulen;
    if ov < 24 && !(hits_start0 && hits_end0) {
        return None;
    }
    let rl = r_lo as usize;
    let ul = useq.len();
    let u0 = (r_lo + diag) as usize;
    let max_mm_full = ((ov * 3) / 100).max(2);

    // NEON 16-byte SIMD fast path: for rev==true, comparing read[rl+j] vs rc(useq[ul-1-(u0+j)])
    // is IDENTICAL to comparing rc_read[rlen - r_hi .. rlen - r_lo] vs useq[ul - u0 - ov .. ul - u0]!
    let full_mm = if !rev {
        count_mm_acgt_fast(&read[rl..rl + ov], &useq[u0..u0 + ov])
    } else {
        let rc_lo = (rlen - r_hi) as usize;
        let u_rev_lo = ul - (u0 + ov);
        count_mm_acgt_fast(&rc_read[rc_lo..rc_lo + ov], &useq[u_rev_lo..u_rev_lo + ov])
    };
    if full_mm <= max_mm_full {
        return Some((rl as u16, r_hi as u16, full_mm as u16, hits_start0, hits_end0));
    }
    if ov < 45 || ov.saturating_sub(full_mm) < 43 {
        return None;
    }

    // Fallback: exact Kadane +1 / -5 soft-clip with 16-byte NEON all-match fast-skip (100% bit-exact!).
    let mut cur_sc = 0i32;
    let mut cur_st = 0usize;
    let mut best_sc = 0i32;
    let mut best_st = 0usize;
    let mut best_en = 0usize;
    if !rev {
        let rsl = &read[rl..rl + ov];
        let usl = &useq[u0..u0 + ov];
        let mut j = 0usize;
        #[cfg(target_arch = "aarch64")]
        unsafe {
            use std::arch::aarch64::*;
            let v4 = vdupq_n_u8(4);
            while j + 16 <= ov {
                let va = vld1q_u8(rsl.as_ptr().add(j));
                let vb = vld1q_u8(usl.as_ptr().add(j));
                let neq = vmvnq_u8(vceqq_u8(va, vb));
                let valid = vandq_u8(vcltq_u8(va, v4), vcltq_u8(vb, v4));
                let mm16 = vandq_u8(neq, valid);
                if vmaxvq_u8(mm16) == 0 {
                    cur_sc += 16;
                    if cur_sc > best_sc {
                        best_sc = cur_sc;
                        best_st = cur_st;
                        best_en = j + 16;
                    }
                    j += 16;
                    continue;
                }
                for k in j..j + 16 {
                    let rb = *rsl.get_unchecked(k);
                    let ub = *usl.get_unchecked(k);
                    if rb != ub && rb < 4 && ub < 4 {
                        cur_sc -= 5;
                    } else {
                        cur_sc += 1;
                    }
                    if cur_sc <= 0 {
                        cur_sc = 0;
                        cur_st = k + 1;
                    } else if cur_sc > best_sc {
                        best_sc = cur_sc;
                        best_st = cur_st;
                        best_en = k + 1;
                    }
                }
                j += 16;
            }
        }
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
        unsafe {
            use std::arch::x86_64::*;
            let vfc = _mm256_set1_epi8(0xFCu8 as i8);
            let vzero = _mm256_setzero_si256();
            while j + 32 <= ov {
                let va = _mm256_loadu_si256(rsl.as_ptr().add(j) as *const __m256i);
                let vb = _mm256_loadu_si256(usl.as_ptr().add(j) as *const __m256i);
                let valid = _mm256_cmpeq_epi8(_mm256_and_si256(_mm256_or_si256(va, vb), vfc), vzero);
                let eq = _mm256_cmpeq_epi8(va, vb);
                let mm_m = (_mm256_movemask_epi8(valid) & !_mm256_movemask_epi8(eq)) as u32;
                if mm_m == 0 {
                    cur_sc += 32;
                    if cur_sc > best_sc {
                        best_sc = cur_sc;
                        best_st = cur_st;
                        best_en = j + 32;
                    }
                    j += 32;
                    continue;
                }
                for k in j..j + 32 {
                    let rb = *rsl.get_unchecked(k);
                    let ub = *usl.get_unchecked(k);
                    if rb != ub && rb < 4 && ub < 4 {
                        cur_sc -= 5;
                    } else {
                        cur_sc += 1;
                    }
                    if cur_sc <= 0 {
                        cur_sc = 0;
                        cur_st = k + 1;
                    } else if cur_sc > best_sc {
                        best_sc = cur_sc;
                        best_st = cur_st;
                        best_en = k + 1;
                    }
                }
                j += 32;
            }
        }
        #[cfg(target_arch = "x86_64")]
        unsafe {
            use std::arch::x86_64::*;
            let vfc = _mm_set1_epi8(0xFCu8 as i8);
            let vzero = _mm_setzero_si128();
            while j + 16 <= ov {
                let va = _mm_loadu_si128(rsl.as_ptr().add(j) as *const __m128i);
                let vb = _mm_loadu_si128(usl.as_ptr().add(j) as *const __m128i);
                let valid = _mm_cmpeq_epi8(_mm_and_si128(_mm_or_si128(va, vb), vfc), vzero);
                let eq = _mm_cmpeq_epi8(va, vb);
                let mm_m = (_mm_movemask_epi8(valid) & !_mm_movemask_epi8(eq)) as u32;
                if mm_m == 0 {
                    cur_sc += 16;
                    if cur_sc > best_sc {
                        best_sc = cur_sc;
                        best_st = cur_st;
                        best_en = j + 16;
                    }
                    j += 16;
                    continue;
                }
                for k in j..j + 16 {
                    let rb = *rsl.get_unchecked(k);
                    let ub = *usl.get_unchecked(k);
                    if rb != ub && rb < 4 && ub < 4 {
                        cur_sc -= 5;
                    } else {
                        cur_sc += 1;
                    }
                    if cur_sc <= 0 {
                        cur_sc = 0;
                        cur_st = k + 1;
                    } else if cur_sc > best_sc {
                        best_sc = cur_sc;
                        best_st = cur_st;
                        best_en = k + 1;
                    }
                }
                j += 16;
            }
        }
        while j < ov {
            let rb = unsafe { *rsl.get_unchecked(j) };
            let ub = unsafe { *usl.get_unchecked(j) };
            if rb != ub && rb < 4 && ub < 4 {
                cur_sc -= 5;
            } else {
                cur_sc += 1;
            }
            if cur_sc <= 0 {
                cur_sc = 0;
                cur_st = j + 1;
            } else if cur_sc > best_sc {
                best_sc = cur_sc;
                best_st = cur_st;
                best_en = j + 1;
            }
            j += 1;
        }
    } else {
        let rc_lo = (rlen - r_hi) as usize;
        let u_rev_lo = ul - (u0 + ov);
        let rsl = &rc_read[rc_lo..rc_lo + ov];
        let usl = &useq[u_rev_lo..u_rev_lo + ov];
        // Walk backwards from ov-1 down to 0 so index j_fwd = ov - 1 - idx matches original forward order!
        let mut j = 0usize;
        #[cfg(target_arch = "aarch64")]
        unsafe {
            use std::arch::aarch64::*;
            let v4 = vdupq_n_u8(4);
            while j + 16 <= ov {
                let off = ov - j - 16;
                let va = vld1q_u8(rsl.as_ptr().add(off));
                let vb = vld1q_u8(usl.as_ptr().add(off));
                let neq = vmvnq_u8(vceqq_u8(va, vb));
                let valid = vandq_u8(vcltq_u8(va, v4), vcltq_u8(vb, v4));
                let mm16 = vandq_u8(neq, valid);
                if vmaxvq_u8(mm16) == 0 {
                    cur_sc += 16;
                    if cur_sc > best_sc {
                        best_sc = cur_sc;
                        best_st = cur_st;
                        best_en = j + 16;
                    }
                    j += 16;
                    continue;
                }
                for k in j..j + 16 {
                    let rev_i = ov - 1 - k;
                    let rb = *rsl.get_unchecked(rev_i);
                    let ub = *usl.get_unchecked(rev_i);
                    if rb != ub && rb < 4 && ub < 4 {
                        cur_sc -= 5;
                    } else {
                        cur_sc += 1;
                    }
                    if cur_sc <= 0 {
                        cur_sc = 0;
                        cur_st = k + 1;
                    } else if cur_sc > best_sc {
                        best_sc = cur_sc;
                        best_st = cur_st;
                        best_en = k + 1;
                    }
                }
                j += 16;
            }
        }
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
        unsafe {
            use std::arch::x86_64::*;
            let vfc = _mm256_set1_epi8(0xFCu8 as i8);
            let vzero = _mm256_setzero_si256();
            while j + 32 <= ov {
                let off = ov - j - 32;
                let va = _mm256_loadu_si256(rsl.as_ptr().add(off) as *const __m256i);
                let vb = _mm256_loadu_si256(usl.as_ptr().add(off) as *const __m256i);
                let valid = _mm256_cmpeq_epi8(_mm256_and_si256(_mm256_or_si256(va, vb), vfc), vzero);
                let eq = _mm256_cmpeq_epi8(va, vb);
                let mm_m = (_mm256_movemask_epi8(valid) & !_mm256_movemask_epi8(eq)) as u32;
                if mm_m == 0 {
                    cur_sc += 32;
                    if cur_sc > best_sc {
                        best_sc = cur_sc;
                        best_st = cur_st;
                        best_en = j + 32;
                    }
                    j += 32;
                    continue;
                }
                for k in j..j + 32 {
                    let rev_i = ov - 1 - k;
                    let rb = *rsl.get_unchecked(rev_i);
                    let ub = *usl.get_unchecked(rev_i);
                    if rb != ub && rb < 4 && ub < 4 {
                        cur_sc -= 5;
                    } else {
                        cur_sc += 1;
                    }
                    if cur_sc <= 0 {
                        cur_sc = 0;
                        cur_st = k + 1;
                    } else if cur_sc > best_sc {
                        best_sc = cur_sc;
                        best_st = cur_st;
                        best_en = k + 1;
                    }
                }
                j += 32;
            }
        }
        #[cfg(target_arch = "x86_64")]
        unsafe {
            use std::arch::x86_64::*;
            let vfc = _mm_set1_epi8(0xFCu8 as i8);
            let vzero = _mm_setzero_si128();
            while j + 16 <= ov {
                let off = ov - j - 16;
                let va = _mm_loadu_si128(rsl.as_ptr().add(off) as *const __m128i);
                let vb = _mm_loadu_si128(usl.as_ptr().add(off) as *const __m128i);
                let valid = _mm_cmpeq_epi8(_mm_and_si128(_mm_or_si128(va, vb), vfc), vzero);
                let eq = _mm_cmpeq_epi8(va, vb);
                let mm_m = (_mm_movemask_epi8(valid) & !_mm_movemask_epi8(eq)) as u32;
                if mm_m == 0 {
                    cur_sc += 16;
                    if cur_sc > best_sc {
                        best_sc = cur_sc;
                        best_st = cur_st;
                        best_en = j + 16;
                    }
                    j += 16;
                    continue;
                }
                for k in j..j + 16 {
                    let rev_i = ov - 1 - k;
                    let rb = *rsl.get_unchecked(rev_i);
                    let ub = *usl.get_unchecked(rev_i);
                    if rb != ub && rb < 4 && ub < 4 {
                        cur_sc -= 5;
                    } else {
                        cur_sc += 1;
                    }
                    if cur_sc <= 0 {
                        cur_sc = 0;
                        cur_st = k + 1;
                    } else if cur_sc > best_sc {
                        best_sc = cur_sc;
                        best_st = cur_st;
                        best_en = k + 1;
                    }
                }
                j += 16;
            }
        }
        while j < ov {
            let rev_i = ov - 1 - j;
            let rb = unsafe { *rsl.get_unchecked(rev_i) };
            let ub = unsafe { *usl.get_unchecked(rev_i) };
            if rb != ub && rb < 4 && ub < 4 {
                cur_sc -= 5;
            } else {
                cur_sc += 1;
            }
            if cur_sc <= 0 {
                cur_sc = 0;
                cur_st = j + 1;
            } else if cur_sc > best_sc {
                best_sc = cur_sc;
                best_st = cur_st;
                best_en = j + 1;
            }
            j += 1;
        }
    }
    let clen = best_en.saturating_sub(best_st);
    if clen < 45 {
        return None;
    }
    let cmm = if !rev {
        count_mm_acgt_fast(&read[rl + best_st..rl + best_en], &useq[u0 + best_st..u0 + best_en])
    } else {
        let rc_lo = (rlen as usize) - (rl + best_en);
        let u_rev_lo = ul - (u0 + best_en);
        count_mm_acgt_fast(&rc_read[rc_lo..rc_lo + clen], &useq[u_rev_lo..u_rev_lo + clen])
    };
    if cmm > ((clen * 4) / 100).max(2) {
        return None;
    }
    let crl = rl + best_st;
    let crh = rl + best_en;
    let hs = ((crl as i32) + diag) == 0;
    let he = ((crh as i32) + diag) == ulen;
    Some((crl as u16, crh as u16, cmm as u16, hs, he))
}

struct ThreadScratch {
    mins: Vec<(u64, u32, u8)>,
    ring: Vec<(u64, u64, u32, u8)>,
    rc_read: Vec<u8>,
    raw_cands: Vec<u64>,
    seen: [(u64, u32); 256],
    seen_gen: u32,
    segs: Vec<Seg>,
    dp_sc: Vec<i32>,
    dp_prev: Vec<i16>,
    dp_tied: Vec<bool>,
}

impl ThreadScratch {
    fn new() -> Self {
        ThreadScratch {
            mins: Vec::with_capacity(64),
            ring: Vec::new(),
            rc_read: Vec::with_capacity(512),
            raw_cands: Vec::with_capacity(128),
            seen: [(0, 0); 256],
            seen_gen: 0,
            segs: Vec::with_capacity(32),
            dp_sc: Vec::with_capacity(32),
            dp_prev: Vec::with_capacity(32),
            dp_tied: Vec::with_capacity(32),
        }
    }
}

/// Thread one read onto an exact, base-verified, GFA-consistent oriented unitig path.
fn thread_read(
    g: &GfaGraph,
    idx: &SeedIndex,
    read: &[u8],
    sc: &mut ThreadScratch,
    out: &mut Vec<(u32, bool)>,
) -> bool {
    thread_read_w(g, idx, read, W_MIN, sc, out)
}

#[inline(always)]
fn exact_acgt_fwd(a: &[u8], b: &[u8]) -> bool {
    let n = a.len();
    let mut j = 0usize;
    #[cfg(target_arch = "aarch64")]
    unsafe {
        use std::arch::aarch64::*;
        let v3 = vdupq_n_u8(3);
        while j + 16 <= n {
            let va = vld1q_u8(a.as_ptr().add(j));
            let vb = vld1q_u8(b.as_ptr().add(j));
            let bad = vorrq_u8(vmvnq_u8(vceqq_u8(va, vb)), vcgtq_u8(va, v3));
            if vmaxvq_u8(bad) != 0 {
                return false;
            }
            j += 16;
        }
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    unsafe {
        use std::arch::x86_64::*;
        let vfc = _mm256_set1_epi8(0xFCu8 as i8);
        let vzero = _mm256_setzero_si256();
        while j + 32 <= n {
            let va = _mm256_loadu_si256(a.as_ptr().add(j) as *const __m256i);
            let vb = _mm256_loadu_si256(b.as_ptr().add(j) as *const __m256i);
            let eq = _mm256_cmpeq_epi8(va, vb);
            let le3 = _mm256_cmpeq_epi8(_mm256_and_si256(va, vfc), vzero);
            if (_mm256_movemask_epi8(_mm256_and_si256(eq, le3)) as u32) != u32::MAX {
                return false;
            }
            j += 32;
        }
    }
    #[cfg(target_arch = "x86_64")]
    unsafe {
        use std::arch::x86_64::*;
        let vfc = _mm_set1_epi8(0xFCu8 as i8);
        let vzero = _mm_setzero_si128();
        while j + 16 <= n {
            let va = _mm_loadu_si128(a.as_ptr().add(j) as *const __m128i);
            let vb = _mm_loadu_si128(b.as_ptr().add(j) as *const __m128i);
            let eq = _mm_cmpeq_epi8(va, vb);
            let le3 = _mm_cmpeq_epi8(_mm_and_si128(va, vfc), vzero);
            if _mm_movemask_epi8(_mm_and_si128(eq, le3)) != 0xFFFF {
                return false;
            }
            j += 16;
        }
    }
    while j < n {
        let ra = unsafe { *a.get_unchecked(j) };
        let rb = unsafe { *b.get_unchecked(j) };
        if ra != rb || ra > 3 {
            return false;
        }
        j += 1;
    }
    true
}

#[inline(always)]
fn exact_acgt_rev(read: &[u8], useq_rev_span: &[u8]) -> bool {
    let n = read.len();
    let mut j = 0usize;
    #[cfg(target_arch = "aarch64")]
    unsafe {
        use std::arch::aarch64::*;
        let v3 = vdupq_n_u8(3);
        while j + 16 <= n {
            let vr = vld1q_u8(read.as_ptr().add(j));
            let vu = vrev64q_u8(vld1q_u8(useq_rev_span.as_ptr().add(n - j - 16)));
            let vu = vextq_u8(vu, vu, 8);
            let vc = vsubq_u8(v3, vu);
            let bad = vorrq_u8(vmvnq_u8(vceqq_u8(vr, vc)), vorrq_u8(vcgtq_u8(vr, v3), vcgtq_u8(vu, v3)));
            if vmaxvq_u8(bad) != 0 {
                return false;
            }
            j += 16;
        }
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    unsafe {
        use std::arch::x86_64::*;
        let v3 = _mm256_set1_epi8(3);
        let vfc = _mm256_set1_epi8(0xFCu8 as i8);
        let vzero = _mm256_setzero_si256();
        let vrev = _mm256_setr_epi8(
            15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0,
            15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0,
        );
        while j + 32 <= n {
            let vr = _mm256_loadu_si256(read.as_ptr().add(j) as *const __m256i);
            let vu_raw = _mm256_loadu_si256(useq_rev_span.as_ptr().add(n - j - 32) as *const __m256i);
            let vu_shuf = _mm256_shuffle_epi8(vu_raw, vrev);
            let vu = _mm256_permute2x128_si256::<0x01>(vu_shuf, vu_shuf);
            let valid = _mm256_cmpeq_epi8(_mm256_and_si256(_mm256_or_si256(vr, vu), vfc), vzero);
            let comp_eq = _mm256_cmpeq_epi8(_mm256_xor_si256(vr, vu), v3);
            if (_mm256_movemask_epi8(_mm256_and_si256(valid, comp_eq)) as u32) != u32::MAX {
                return false;
            }
            j += 32;
        }
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "ssse3"))]
    unsafe {
        use std::arch::x86_64::*;
        let v3 = _mm_set1_epi8(3);
        let vfc = _mm_set1_epi8(0xFCu8 as i8);
        let vzero = _mm_setzero_si128();
        let vrev = _mm_setr_epi8(15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0);
        while j + 16 <= n {
            let vr = _mm_loadu_si128(read.as_ptr().add(j) as *const __m128i);
            let vu = _mm_shuffle_epi8(_mm_loadu_si128(useq_rev_span.as_ptr().add(n - j - 16) as *const __m128i), vrev);
            let valid = _mm_cmpeq_epi8(_mm_and_si128(_mm_or_si128(vr, vu), vfc), vzero);
            let comp_eq = _mm_cmpeq_epi8(_mm_xor_si128(vr, vu), v3);
            if _mm_movemask_epi8(_mm_and_si128(valid, comp_eq)) != 0xFFFF {
                return false;
            }
            j += 16;
        }
    }
    while j < n {
        let ra = unsafe { *read.get_unchecked(j) };
        let ub = unsafe { *useq_rev_span.get_unchecked(n - 1 - j) };
        if ra > 3 || ub > 3 || ra != (3 - ub) {
            return false;
        }
        j += 1;
    }
    true
}

#[inline(always)]
fn probe_window_min(read: &[u8], start: usize, w_min: usize) -> Option<(u64, u32, u8)> {
    const MASK: u64 = (1u64 << (2 * K_SEED)) - 1;
    const SHIFT_RC: u32 = (2 * (K_SEED - 1)) as u32;
    let end = start + K_SEED + w_min - 1;
    if end > read.len() {
        return None;
    }
    let mut fwd = 0u64;
    let mut rev = 0u64;
    let mut best_h = u64::MAX;
    let mut best = (0u64, 0u32, 0u8);
    for i in start..end {
        let b = unsafe { *read.get_unchecked(i) };
        if b >= 4 {
            return None;
        }
        fwd = ((fwd << 2) | (b as u64)) & MASK;
        rev = (rev >> 2) | (((3 - b) as u64) << SHIFT_RC);
        if i + 1 >= start + K_SEED {
            let (canon, st) = if fwd <= rev { (fwd, 0u8) } else { (rev, 1u8) };
            let h = mix64(canon);
            if h < best_h {
                best_h = h;
                best = (canon, (i + 1 - K_SEED) as u32, st);
            }
        }
    }
    Some(best)
}

fn thread_read_w(
    g: &GfaGraph,
    idx: &SeedIndex,
    read: &[u8],
    w_min: usize,
    sc: &mut ThreadScratch,
    out: &mut Vec<(u32, bool)>,
) -> bool {
    out.clear();
    let rlen = read.len();
    if rlen < K_SEED {
        return false;
    }
    // 100% mathematically bit-exact unique-unitig interior fast-path:
    // Probe 1 interior minimizer window; if it hits a globally-unique (SINGLE_BIT) seed
    // whose unitig contains the entire read with 0 mismatches, 0 Ns, and every 64-bp block
    // overlapping the read span has only globally-unique minimizers, no other unitig or
    // GFA chain can match or tie score = rlen!
    let min_fast_len = g.k.max(96);
    if rlen >= min_fast_len && rlen >= K_SEED + w_min {
        let mid = (rlen - (K_SEED + w_min - 1)) / 2;
        if let Some((ck, rpos, rst)) = probe_window_min(read, mid, w_min) {
            if let Some(loc) = idx.lookup_single(ck) {
                let u = (loc >> 32) as u32;
                let upos = ((loc >> 1) & 0x7FFF_FFFF) as i32;
                let ust = (loc & 1) as u8;
                let rev = rst != ust;
                let ulen = unsafe { *idx.node_lens.get_unchecked(u as usize) };
                let diag = if !rev {
                    upos - (rpos as i32)
                } else {
                    (ulen - (upos + K_SEED as i32)) - (rpos as i32)
                };
                if diag >= 0 && diag + (rlen as i32) <= ulen {
                    let u_lo = if !rev {
                        diag as usize
                    } else {
                        (ulen - diag - rlen as i32) as usize
                    };
                    let u_hi = u_lo + rlen;
                    if idx.span_all_unique(u as usize, u_lo, u_hi) {
                        let useq = &g.nodes[u as usize].seq;
                        let matched = if !rev {
                            exact_acgt_fwd(read, &useq[u_lo..u_hi])
                        } else {
                            exact_acgt_rev(read, &useq[u_lo..u_hi])
                        };
                        if matched {
                            let min_cov = (rlen * 65 / 100).min(115).max(55);
                            if rlen >= min_cov {
                                out.push((u, rev));
                                return true;
                            }
                        }
                    }
                }
            }
        }
    }
    extract_minimizers_w(read, w_min, &mut sc.mins, &mut sc.ring);
    if sc.mins.is_empty() {
        return false;
    }
    sc.raw_cands.clear();
    sc.seen_gen = sc.seen_gen.wrapping_add(1);
    if sc.seen_gen == 0 {
        sc.seen.fill((0, 0));
        sc.seen_gen = 1;
    }
    let gen = sc.seen_gen;
    let mut any_rev = false;
    let mut last_pk = u64::MAX;
    let n_mins = sc.mins.len();
    for mi in 0..n_mins {
        if mi + 10 < n_mins {
            let pck = unsafe { sc.mins.get_unchecked(mi + 10).0 };
            let ph = mix64(pck);
            let ptbl = unsafe { idx.tables.get_unchecked((ph as usize) & 63) };
            if !ptbl.is_empty() {
                let pslot = seed_home(ph, ptbl.len());
                prefetch_read(unsafe { ptbl.as_ptr().add(pslot) });
            }
        }
        let (ck, rpos, rst) = unsafe { *sc.mins.get_unchecked(mi) };
        let prev_min = if mi > 0 { Some(unsafe { *sc.mins.get_unchecked(mi - 1) }) } else { None };
        idx.for_each_with_prev(ck, rpos, rst, prev_min, |loc| {
            let u = (loc >> 32) as u32;
            let upos = ((loc >> 1) & 0x7FFF_FFFF) as i32;
            let ust = (loc & 1) as u8;
            let rev = rst != ust;
            let diag = if !rev {
                upos - (rpos as i32)
            } else {
                let ulen = unsafe { *idx.node_lens.get_unchecked(u as usize) };
                (ulen - (upos + K_SEED as i32)) - (rpos as i32)
            };
            let packed = ((u as u64) << 33) | ((rev as u64) << 32) | ((diag as u32 ^ 0x8000_0000) as u64);
            if packed != last_pk {
                last_pk = packed;
                let sslot = ((packed.wrapping_mul(0x9e37_79b9_7f4a_7c15)) >> 56) as usize;
                let ent = unsafe { sc.seen.get_unchecked_mut(sslot) };
                if ent.1 == gen && ent.0 == packed {
                    return;
                }
                *ent = (packed, gen);
                any_rev |= rev;
                sc.raw_cands.push(packed);
            }
        });
    }
    if sc.raw_cands.is_empty() {
        return false;
    }
    if any_rev {
        sc.rc_read.clear();
        sc.rc_read.reserve(rlen);
        for &b in read.iter().rev() {
            sc.rc_read.push(comp_base(b));
        }
    }
    if sc.raw_cands.len() > 1 {
        sc.raw_cands.sort_unstable();
    }
    sc.segs.clear();

    let mut i = 0;
    let m = sc.raw_cands.len();
    while i < m {
        let pk = unsafe { *sc.raw_cands.get_unchecked(i) };
        let mut j = i + 1;
        while j < m && unsafe { *sc.raw_cands.get_unchecked(j) } == pk {
            j += 1;
        }
        let u = (pk >> 33) as u32;
        let rev = ((pk >> 32) & 1) != 0;
        let diag = ((pk as u32) ^ 0x8000_0000) as i32;
        if let Some((r_lo, r_hi, mm, hs, he)) = verify_seg(read, &sc.rc_read, &g.nodes[u as usize].seq, rev, diag) {
            sc.segs.push(Seg { u, rev, r_lo, r_hi, mm, hits_start: hs, hits_end: he });
        }
        i = j;
    }
    if sc.segs.is_empty() {
        return false;
    }

    sc.segs.sort_unstable_by_key(|s| (s.r_lo, s.r_hi, s.mm, s.u, s.rev));
    if sc.segs.len() > 48 {
        sc.segs.sort_unstable_by_key(|s| -((s.r_hi as i32 - s.r_lo as i32) - 6 * (s.mm as i32)));
        sc.segs.truncate(48);
        sc.segs.sort_unstable_by_key(|s| (s.r_lo, s.r_hi, s.mm, s.u, s.rev));
    }

    let ns = sc.segs.len();
    let km1 = (g.k - 1) as i32;
    sc.dp_sc.clear();
    sc.dp_prev.clear();
    sc.dp_tied.clear();
    for s in &sc.segs {
        let span = (s.r_hi - s.r_lo) as i32;
        sc.dp_sc.push(span - 8 * (s.mm as i32));
        sc.dp_prev.push(-1);
        sc.dp_tied.push(false);
    }

    for j in 0..ns {
        let sj = sc.segs[j];
        let ent_j = entry_end(sj.u, sj.rev);
        for ii in 0..j {
            let si = sc.segs[ii];
            if si.u == sj.u {
                continue;
            }
            if sj.r_hi <= si.r_hi || sj.r_lo <= si.r_lo {
                continue;
            }
            let ex_i = exit_end(si.u, si.rev);
            let is_gfa = g.has_edge(ex_i, ent_j);
            let ov = (si.r_hi as i32) - (sj.r_lo as i32);
            let step_bonus = if is_gfa {
                if !si.hits_end || !sj.hits_start || ov != km1 {
                    continue;
                }
                10
            } else {
                if !si.hits_end || !sj.hits_start || ov < -4 || ov >= km1 {
                    continue;
                }
                -2
            };
            let new_bases = (sj.r_hi - si.r_hi) as i32;
            let cand_sc = sc.dp_sc[ii] + new_bases - 8 * (sj.mm as i32) + step_bonus;
            if cand_sc > sc.dp_sc[j] {
                sc.dp_sc[j] = cand_sc;
                sc.dp_prev[j] = ii as i16;
                sc.dp_tied[j] = sc.dp_tied[ii];
            } else if cand_sc == sc.dp_sc[j] {
                sc.dp_tied[j] = true;
            }
        }
    }

    let mut best_j = 0usize;
    let mut best_sc = sc.dp_sc[0];
    let mut tied_top = false;
    for j in 1..ns {
        if sc.dp_sc[j] > best_sc {
            best_sc = sc.dp_sc[j];
            best_j = j;
            tied_top = false;
        } else if sc.dp_sc[j] == best_sc {
            tied_top = true;
        }
    }

    let mut cur = best_j as i16;
    let mut min_lo = u16::MAX;
    let mut max_hi = 0u16;
    let mut any_tied = tied_top;
    while cur >= 0 {
        let s = sc.segs[cur as usize];
        if sc.dp_tied[cur as usize] {
            any_tied = true;
        }
        min_lo = min_lo.min(s.r_lo);
        max_hi = max_hi.max(s.r_hi);
        out.push((s.u, s.rev));
        cur = sc.dp_prev[cur as usize];
    }
    out.reverse();
    let cov_bp = max_hi.saturating_sub(min_lo) as usize;
    let min_cov = (rlen * 65 / 100).min(115).max(55);
    if cov_bp < min_cov {
        out.clear();
        return false;
    }
    if any_tied && out.len() > 1 {
        out.clear();
        return false;
    }
    true
}

#[inline]
fn canon_triplet(e_side0: u32, r_u: u32, e_side1: u32) -> (u32, u32, u32) {
    (e_side0, r_u, e_side1)
}

#[derive(Default, Clone)]
struct TripletAcc {
    read_cnt: u32,
    mate_cnt: u32,
    gc_bp: u64,
    acgt_bp: u64,
}

#[derive(Default, Clone)]
struct LinkAcc {
    read_cnt: u32,
    mate_cnt: u32,
    min_hops: u8,
    gc_bp: u64,
    acgt_bp: u64,
    s_cnt: Vec<u32>,
}

struct FlankSummary {
    bp: usize,
    gc: f64,
    tnf_sqrt: [f64; 136],
    depth: f64,
}

fn collect_flank_summary(
    g: &GfaGraph,
    lut: &[u8; 256],
    start_e: u32,
    forbid_u: u32,
    target_bp: usize,
) -> FlankSummary {
    let mut seen: HashSet<u32> = HashSet::new();
    seen.insert(forbid_u);
    let mut cur_e = start_e;
    let mut bp = 0usize;
    let mut gc_cnt = 0u64;
    let mut acgt_cnt = 0u64;
    let mut tnf_tot = [0u64; 136];
    let mut d_num = 0.0f64;
    let mut d_den = 0.0f64;

    for _ in 0..24 {
        let u = cur_e >> 1;
        if !seen.insert(u) {
            break;
        }
        let nd = &g.nodes[u as usize];
        let (gc_u, acgt_u, tnf_u) = seq_gc_and_tnf(&nd.seq, lut);
        bp += nd.seq.len();
        gc_cnt += gc_u as u64;
        acgt_cnt += acgt_u as u64;
        for i in 0..136 {
            tnf_tot[i] += tnf_u[i] as u64;
        }
        let w = nd.seq.len() as f64;
        d_num += w * g.total_depth(u as usize);
        d_den += w;
        if bp >= target_bp {
            break;
        }
        let ex = cur_e ^ 1;
        let nexts: Vec<u32> = g.adj[ex as usize]
            .iter()
            .copied()
            .filter(|&ne| !seen.contains(&(ne >> 1)))
            .collect();
        if nexts.len() == 1 {
            cur_e = nexts[0];
        } else if nexts.len() == 2 {
            let o0: Vec<u32> = g.adj[(nexts[0] ^ 1) as usize]
                .iter()
                .copied()
                .filter(|&x| (x >> 1) != u && !seen.contains(&(x >> 1)))
                .collect();
            let o1: Vec<u32> = g.adj[(nexts[1] ^ 1) as usize]
                .iter()
                .copied()
                .filter(|&x| (x >> 1) != u && !seen.contains(&(x >> 1)))
                .collect();
            if o0.len() == 1 && o1.len() == 1 && o0[0] == o1[0] {
                let d0 = g.total_depth((nexts[0] >> 1) as usize);
                let d1 = g.total_depth((nexts[1] >> 1) as usize);
                let pick = if d0 >= d1 { nexts[0] } else { nexts[1] };
                seen.insert(nexts[0] >> 1);
                seen.insert(nexts[1] >> 1);
                let pnd = &g.nodes[(pick >> 1) as usize];
                let (gp, ap, tp) = seq_gc_and_tnf(&pnd.seq, lut);
                bp += pnd.seq.len();
                gc_cnt += gp as u64;
                acgt_cnt += ap as u64;
                for i in 0..136 { tnf_tot[i] += tp[i] as u64; }
                cur_e = o0[0];
            } else {
                break;
            }
        } else {
            break;
        }
    }

    let tnf_n: f64 = tnf_tot.iter().map(|&x| x as f64).sum();
    let mut tnf_sqrt = [0.0f64; 136];
    let denom = tnf_n + 68.0;
    for i in 0..136 {
        tnf_sqrt[i] = ((tnf_tot[i] as f64 + 0.5) / denom).sqrt();
    }
    FlankSummary {
        bp,
        gc: if acgt_cnt > 0 { gc_cnt as f64 / acgt_cnt as f64 } else { 0.5 },
        tnf_sqrt,
        depth: if d_den > 0.0 { d_num / d_den } else { 0.0 },
    }
}

#[inline]
fn hellinger_sq(a: &[f64; 136], b: &[f64; 136]) -> f64 {
    let mut dot = 0.0f64;
    for i in 0..136 {
        dot += a[i] * b[i];
    }
    (1.0 - dot).max(0.0)
}

#[inline]
fn read_gc_bp(r1: &[u8], r2: &[u8]) -> (u64, u64) {
    let mut gc = 0u64;
    let mut acgt = 0u64;
    for &b in r1.iter().chain(r2.iter()) {
        if b < 4 {
            acgt += 1;
            if b == 1 || b == 2 { gc += 1; }
        }
    }
    (gc, acgt)
}

fn find_unique_1hop_repeat(g: &GfaGraph, ex_a: u32, en_b: u32) -> Option<(u32, bool)> {
    let mut hit: Option<(u32, bool)> = None;
    for &cand_en in &g.adj[ex_a as usize] {
        let ru = cand_en >> 1;
        if g.nodes[ru as usize].seq.len() > MAX_MATE_REPEAT_BP {
            continue;
        }
        let r_rev = (cand_en & 1) == 1;
        let cand_ex = cand_en ^ 1;
        if g.has_edge(cand_ex, en_b) {
            if hit.is_some() {
                return None;
            }
            hit = Some((ru, r_rev));
        }
    }
    hit
}

fn arg_val(args: &[String], flag: &str) -> Option<String> {
    args.windows(2).find(|w| w[0] == flag).map(|w| w[1].clone())
}

pub fn run_readpath_gc_cli(args: &[String]) {
    let t0 = Instant::now();
    let gfa_path = arg_val(args, "--gfa").expect("--gfa required");
    let prof_path = arg_val(args, "--prof");
    let out_dir = arg_val(args, "--out").expect("--out required");
    let threads: usize = arg_val(args, "--threads").and_then(|s| s.parse().ok()).unwrap_or(6);
    let min_trip_reads: u32 = arg_val(args, "--min-triplet-reads").and_then(|s| s.parse().ok()).unwrap_or(2);
    let min_gc_contrast: f64 = arg_val(args, "--min-gc-contrast").and_then(|s| s.parse().ok()).unwrap_or(0.08);
    let split_repeats = args.iter().any(|a| a == "--split-repeats");

    let mut pairs: Vec<(String, String)> = Vec::new();
    if let Some(p) = arg_val(args, "--pairs") {
        for x in p.split(';') {
            let v: Vec<&str> = x.split(',').collect();
            if v.len() == 2 {
                pairs.push((v[0].to_string(), v[1].to_string()));
            }
        }
    }
    assert!(!pairs.is_empty(), "--pairs R1,R2[;...] required");
    std::fs::create_dir_all(&out_dir).unwrap();

    eprintln!("[readpath-gc] loading GFA {} (threads={})", gfa_path, threads);
    let g = load_gfa_and_prof(&gfa_path, prof_path.as_deref());
    let ns = pairs.len();
    eprintln!(
        "[readpath-gc] loaded {} unitigs (k={}, S_prof={}, S_reads={}) in {:.2}s",
        g.nodes.len(), g.k, g.nsamples, ns, t0.elapsed().as_secs_f64()
    );

    let idx = SeedIndex::build(&g, threads);
    let reads: Reads = load_reads(&pairs);
    let npairs = reads.n() / 2;
    eprintln!(
        "[readpath-gc] loaded {} read pairs (rl={}) in {:.2}s",
        npairs, reads.read_len, t0.elapsed().as_secs_f64()
    );

    let t_map = Instant::now();
    struct PartAcc {
        n_r_total: u64,
        n_r_mapped: u64,
        n_r_multi: u64,
        n_p_both: u64,
        n_p_merged: u64,
        n_subk_bridges: u64,
        triplets: HashMap<(u32, u32, u32), TripletAcc>,
        links: HashMap<u64, LinkAcc>,
        fork_trans: HashMap<u64, (u32, u32)>,
    }

    let parts: Vec<PartAcc> = par_fold(
        npairs,
        2048,
        threads,
        || PartAcc {
            n_r_total: 0,
            n_r_mapped: 0,
            n_r_multi: 0,
            n_p_both: 0,
            n_p_merged: 0,
            n_subk_bridges: 0,
            triplets: HashMap::new(),
            links: HashMap::new(),
            fork_trans: HashMap::new(),
        },
        |acc, a, b| {
            let mut rb1 = Vec::with_capacity(320);
            let mut rb2 = Vec::with_capacity(320);
            let mut p1: Vec<(u32, bool)> = Vec::with_capacity(16);
            let mut p2: Vec<(u32, bool)> = Vec::with_capacity(16);
            let mut p2_rc: Vec<(u32, bool)> = Vec::with_capacity(16);
            let mut frag: Vec<(u32, bool)> = Vec::with_capacity(32);
            let mut sc = ThreadScratch::new();

            for p in a..b {
                let s = reads.pair_sample[p] as usize;
                reads.get_into(2 * p, &mut rb1);
                reads.get_into(2 * p + 1, &mut rb2);
                let ok1 = thread_read(&g, &idx, &rb1, &mut sc, &mut p1);
                let ok2 = thread_read(&g, &idx, &rb2, &mut sc, &mut p2);
                acc.n_r_total += 2;
                if ok1 {
                    acc.n_r_mapped += 1;
                    if p1.len() >= 2 { acc.n_r_multi += 1; }
                }
                if ok2 {
                    acc.n_r_mapped += 1;
                    if p2.len() >= 2 { acc.n_r_multi += 1; }
                }
                if !ok1 && !ok2 {
                    continue;
                }
                let (gc_b, acgt_b) = read_gc_bp(&rb1, &rb2);

                p2_rc.clear();
                for &(u, r) in p2.iter().rev() {
                    p2_rc.push((u, !r));
                }

                for path in [&p1, &p2_rc] {
                    let plen = path.len();
                    if plen < 2 { continue; }
                    for i in 0..(plen - 1) {
                        let ex = exit_end(path[i].0, path[i].1);
                        let en = entry_end(path[i + 1].0, path[i + 1].1);
                        if g.has_edge(ex, en) {
                            let fk = ((ex as u64) << 32) | (en as u64);
                            acc.fork_trans.entry(fk).or_insert((0, 0)).0 += 1;
                        } else {
                            acc.n_subk_bridges += 1;
                        }
                    }
                    for i in 1..(plen - 1) {
                        let (ua, ra) = path[i - 1];
                        let (ur, rr) = path[i];
                        let (ub, rb) = path[i + 1];
                        if ua == ub || ua == ur || ub == ur { continue; }
                        let ex_a = exit_end(ua, ra);
                        let en_r = entry_end(ur, rr);
                        let ex_r = exit_end(ur, rr);
                        let en_b = entry_end(ub, rb);
                        if g.has_edge(ex_a, en_r) && g.has_edge(ex_r, en_b) {
                            let key = if !rr {
                                canon_triplet(ex_a, ur, en_b)
                            } else {
                                canon_triplet(en_b, ur, ex_a)
                            };
                            let te = acc.triplets.entry(key).or_default();
                            te.read_cnt += 1;
                            te.gc_bp += gc_b;
                            te.acgt_bp += acgt_b;
                        }
                    }
                    let m = plen.min(12);
                    for i in 0..m {
                        for j in (i + 1)..m {
                            if path[i].0 == path[j].0 { continue; }
                            let lk = lkey(exit_end(path[i].0, path[i].1), entry_end(path[j].0, path[j].1));
                            let hops = (j - i) as u8;
                            let le = acc.links.entry(lk).or_insert_with(|| LinkAcc {
                                read_cnt: 0,
                                mate_cnt: 0,
                                min_hops: hops,
                                gc_bp: 0,
                                acgt_bp: 0,
                                s_cnt: vec![0u32; ns],
                            });
                            le.read_cnt += 1;
                            if hops < le.min_hops { le.min_hops = hops; }
                            le.gc_bp += gc_b;
                            le.acgt_bp += acgt_b;
                            le.s_cnt[s] += 1;
                        }
                    }
                }

                if ok1 && ok2 {
                    acc.n_p_both += 1;
                    let max_ov = p1.len().min(p2_rc.len());
                    let mut best_ov = 0usize;
                    for ov in (1..=max_ov).rev() {
                        if p1[p1.len() - ov..] == p2_rc[..ov] {
                            best_ov = ov;
                            break;
                        }
                    }
                    if best_ov > 0 {
                        acc.n_p_merged += 1;
                        frag.clear();
                        frag.extend_from_slice(&p1);
                        frag.extend_from_slice(&p2_rc[best_ov..]);
                        let p1_len = p1.len();
                        let flen = frag.len();
                        if flen >= 3 {
                            for i in 1..(flen - 1) {
                                let in_p1 = i + 1 < p1_len;
                                let in_p2 = i - 1 >= p1_len - best_ov;
                                if in_p1 || in_p2 { continue; }
                                let (ua, ra) = frag[i - 1];
                                let (ur, rr) = frag[i];
                                let (ub, rb) = frag[i + 1];
                                if ua == ub || ua == ur || ub == ur { continue; }
                                let ex_a = exit_end(ua, ra);
                                let en_r = entry_end(ur, rr);
                                let ex_r = exit_end(ur, rr);
                                let en_b = entry_end(ub, rb);
                                if g.has_edge(ex_a, en_r) && g.has_edge(ex_r, en_b) {
                                    let key = if !rr {
                                        canon_triplet(ex_a, ur, en_b)
                                    } else {
                                        canon_triplet(en_b, ur, ex_a)
                                    };
                                    let te = acc.triplets.entry(key).or_default();
                                    te.mate_cnt += 1;
                                    te.gc_bp += gc_b;
                                    te.acgt_bp += acgt_b;
                                }
                            }
                        }
                    } else {
                        let (ua, ra) = *p1.last().unwrap();
                        let (ub, rb) = p2_rc[0];
                        if ua != ub {
                            let ex_a = exit_end(ua, ra);
                            let en_b = entry_end(ub, rb);
                            if let Some((ur, rr)) = find_unique_1hop_repeat(&g, ex_a, en_b) {
                                if ur != ua && ur != ub {
                                    let key = if !rr {
                                        canon_triplet(ex_a, ur, en_b)
                                    } else {
                                        canon_triplet(en_b, ur, ex_a)
                                    };
                                    let te = acc.triplets.entry(key).or_default();
                                    te.mate_cnt += 1;
                                    te.gc_bp += gc_b;
                                    te.acgt_bp += acgt_b;
                                }
                            }
                        }
                    }

                    let m1 = p1.len().min(8);
                    let m2 = p2_rc.len().min(8);
                    for i in 0..m1 {
                        let (ua, ra) = p1[i];
                        let ex_a = exit_end(ua, ra);
                        for j in 0..m2 {
                            let (ub, rb) = p2_rc[j];
                            if ua == ub { continue; }
                            if p1.iter().any(|x| x.0 == ub) || p2_rc.iter().any(|x| x.0 == ua) {
                                continue;
                            }
                            let en_b = entry_end(ub, rb);
                            let lk = lkey(ex_a, en_b);
                            let hops = ((p1.len() - 1 - i) + 1 + j).min(255) as u8;
                            let le = acc.links.entry(lk).or_insert_with(|| LinkAcc {
                                read_cnt: 0,
                                mate_cnt: 0,
                                min_hops: hops,
                                gc_bp: 0,
                                acgt_bp: 0,
                                s_cnt: vec![0u32; ns],
                            });
                            le.mate_cnt += 1;
                            if hops < le.min_hops { le.min_hops = hops; }
                            le.gc_bp += gc_b;
                            le.acgt_bp += acgt_b;
                            le.s_cnt[s] += 1;
                            if i + 1 == p1.len() && j == 0 && g.has_edge(ex_a, en_b) {
                                let fk = ((ex_a as u64) << 32) | (en_b as u64);
                                acc.fork_trans.entry(fk).or_insert((0, 0)).1 += 1;
                            }
                        }
                    }
                }
            }
        },
    );

    let mut n_r_total = 0u64;
    let mut n_r_mapped = 0u64;
    let mut n_r_multi = 0u64;
    let mut n_p_both = 0u64;
    let mut n_p_merged = 0u64;
    let mut n_subk_bridges = 0u64;
    let mut triplets: HashMap<(u32, u32, u32), TripletAcc> = HashMap::new();
    let mut links: HashMap<u64, LinkAcc> = HashMap::new();
    let mut fork_trans: HashMap<u64, (u32, u32)> = HashMap::new();

    for p in parts {
        n_r_total += p.n_r_total;
        n_r_mapped += p.n_r_mapped;
        n_r_multi += p.n_r_multi;
        n_p_both += p.n_p_both;
        n_p_merged += p.n_p_merged;
        n_subk_bridges += p.n_subk_bridges;
        for (k, v) in p.triplets {
            let e = triplets.entry(k).or_default();
            e.read_cnt += v.read_cnt;
            e.mate_cnt += v.mate_cnt;
            e.gc_bp += v.gc_bp;
            e.acgt_bp += v.acgt_bp;
        }
        for (k, v) in p.links {
            let e = links.entry(k).or_insert_with(|| LinkAcc {
                read_cnt: 0,
                mate_cnt: 0,
                min_hops: v.min_hops,
                gc_bp: 0,
                                acgt_bp: 0,
                s_cnt: vec![0u32; ns],
            });
            e.read_cnt += v.read_cnt;
            e.mate_cnt += v.mate_cnt;
            if v.min_hops < e.min_hops { e.min_hops = v.min_hops; }
            e.gc_bp += v.gc_bp;
            e.acgt_bp += v.acgt_bp;
            for s in 0..ns { e.s_cnt[s] += v.s_cnt[s]; }
        }
        for (k, (rc, mc)) in p.fork_trans {
            let e = fork_trans.entry(k).or_insert((0, 0));
            e.0 += rc;
            e.1 += mc;
        }
    }
    eprintln!(
        "[readpath-gc] threaded {}/{} reads ({:.1}%, multi-node={}, both-mates={}, merged-mates={}, subk={}) -> {} triplets, {} links in {:.2}s",
        n_r_mapped,
        n_r_total,
        100.0 * (n_r_mapped as f64) / (n_r_total.max(1) as f64),
        n_r_multi,
        n_p_both,
        n_p_merged,
        n_subk_bridges,
        triplets.len(),
        links.len(),
        t_map.elapsed().as_secs_f64()
    );

    // PILLAR 1: Flanking-GC / 4-mer + Read-Path Repeat Resolution
    let lut = build_tnf136_lut();
    let mut trips_by_r: HashMap<u32, Vec<(u32, u32, u32, u32, f64)>> = HashMap::new();
    for (&(e0, r_u, e1), ta) in &triplets {
        let gc_m = if ta.acgt_bp > 0 { (ta.gc_bp as f64) / (ta.acgt_bp as f64) } else { 0.5 };
        trips_by_r.entry(r_u).or_default().push((e0, e1, ta.read_cnt, ta.mate_cnt, gc_m));
    }

    let mut xnodes: Vec<u32> = Vec::new();
    for u in 0..g.nodes.len() {
        if g.adj[2 * u].len() >= 2 && g.adj[2 * u + 1].len() >= 2 {
            xnodes.push(u as u32);
        }
    }

    struct ResolvedRepeat {
        r_u: u32,
        method: &'static str,
        pairs: Vec<(u32, u32, u32, u32, f64, f64, f64)>,
    }

    let mut resolved: Vec<ResolvedRepeat> = Vec::new();
    let mut n_res_rp = 0usize;
    let mut n_res_gc = 0usize;
    let mut n_ambig = 0usize;

    for &r_u in &xnodes {
        let s0 = &g.adj[(2 * r_u) as usize];
        let s1 = &g.adj[(2 * r_u + 1) as usize];
        let d0 = s0.len();
        let d1 = s1.len();
        if s0.iter().any(|&e| (e >> 1) == r_u) || s1.iter().any(|&e| (e >> 1) == r_u) {
            continue;
        }
        let mut rmat = vec![vec![0u32; d1]; d0];
        let mut mmat = vec![vec![0u32; d1]; d0];
        if let Some(tlist) = trips_by_r.get(&r_u) {
            for &(e0, e1, rc, mc, _) in tlist {
                if let (Some(i0), Some(i1)) = (s0.iter().position(|&x| x == e0), s1.iter().position(|&x| x == e1)) {
                    rmat[i0][i1] += rc;
                    mmat[i0][i1] += mc;
                }
            }
        }
        for i in 0..d0 {
            for j in 0..d1 {
                if (s0[i] >> 1) == (s1[j] >> 1) { continue; }
                let lk = lkey(s0[i], s1[j]);
                if let Some(la) = links.get(&lk) {
                    if la.read_cnt > rmat[i][j] { rmat[i][j] = la.read_cnt; }
                    if la.mate_cnt > mmat[i][j] { mmat[i][j] = la.mate_cnt; }
                }
            }
        }

        let mut f0: Vec<FlankSummary> = Vec::new();
        let mut f1: Vec<FlankSummary> = Vec::new();
        if d0 <= 6 && d1 <= 6 {
            f0 = s0.iter().map(|&e| collect_flank_summary(&g, &lut, e, r_u, 2500)).collect();
            f1 = s1.iter().map(|&e| collect_flank_summary(&g, &lut, e, r_u, 2500)).collect();
        }

        let mut rp_pairs: Vec<(u32, u32, u32, u32, f64, f64, f64)> = Vec::new();
        let mut rp_ok = false;
        if d0 == d1 && d0 <= 6 {
            let mut row_best = vec![None; d0];
            let mut col_used = vec![false; d1];
            let mut all_matched = true;
            for i in 0..d0 {
                let mut best_j = 0usize;
                let mut best_v = 0u32;
                let mut sec_v = 0u32;
                for j in 0..d1 {
                    let v = rmat[i][j] + mmat[i][j];
                    if v > best_v {
                        sec_v = best_v;
                        best_v = v;
                        best_j = j;
                    } else if v > sec_v {
                        sec_v = v;
                    }
                }
                if best_v < min_trip_reads || best_v < 3 * sec_v.max(1) || col_used[best_j] {
                    all_matched = false;
                    break;
                }
                let mut col_sec = 0u32;
                for i2 in 0..d0 {
                    if i2 != i {
                        col_sec = col_sec.max(rmat[i2][best_j] + mmat[i2][best_j]);
                    }
                }
                if best_v < 3 * col_sec.max(1) {
                    all_matched = false;
                    break;
                }
                row_best[i] = Some(best_j);
                col_used[best_j] = true;
            }
            if all_matched {
                rp_ok = true;
                for i in 0..d0 {
                    let j = row_best[i].unwrap();
                    let gcd = (f0[i].gc - f1[j].gc).abs();
                    let h2 = hellinger_sq(&f0[i].tnf_sqrt, &f1[j].tnf_sqrt);
                    let margin = (rmat[i][j] + mmat[i][j]) as f64;
                    rp_pairs.push((s0[i], s1[j], rmat[i][j], mmat[i][j], gcd, h2, margin));
                }
            }
        }

        if rp_ok {
            n_res_rp += 1;
            resolved.push(ResolvedRepeat { r_u, method: "READPATH_SPLIT", pairs: rp_pairs });
            continue;
        }

        if d0 == 2 && d1 == 2 {
            let sup_same = rmat[0][0] + mmat[0][0] + rmat[1][1] + mmat[1][1];
            let sup_swap = rmat[0][1] + mmat[0][1] + rmat[1][0] + mmat[1][0];
            let min_bp = f0[0].bp.min(f0[1].bp).min(f1[0].bp).min(f1[1].bp);
            let gc_same = (f0[0].gc - f1[0].gc).abs() + (f0[1].gc - f1[1].gc).abs();
            let gc_swap = (f0[0].gc - f1[1].gc).abs() + (f0[1].gc - f1[0].gc).abs();
            let h2_same = hellinger_sq(&f0[0].tnf_sqrt, &f1[0].tnf_sqrt) + hellinger_sq(&f0[1].tnf_sqrt, &f1[1].tnf_sqrt);
            let h2_swap = hellinger_sq(&f0[0].tnf_sqrt, &f1[1].tnf_sqrt) + hellinger_sq(&f0[1].tnf_sqrt, &f1[0].tnf_sqrt);
            let ld_same = ((f0[0].depth + 0.5) / (f1[0].depth + 0.5)).ln().abs()
                + ((f0[1].depth + 0.5) / (f1[1].depth + 0.5)).ln().abs();
            let ld_swap = ((f0[0].depth + 0.5) / (f1[1].depth + 0.5)).ln().abs()
                + ((f0[1].depth + 0.5) / (f1[0].depth + 0.5)).ln().abs();

            let gc_contrast = (gc_swap - gc_same).abs();
            let h2_contrast = (h2_swap - h2_same).abs();
            let gc_prefers_same = gc_same < gc_swap;
            let h2_prefers_same = h2_same < h2_swap;
            let ld_agrees = if h2_prefers_same { ld_same <= ld_swap + 0.25 } else { ld_swap <= ld_same + 0.25 };

            let enter_gc_sep = (f0[0].gc - f0[1].gc).abs().min((f1[0].gc - f1[1].gc).abs());
            let strong_gc_tnf = min_bp >= 1800
                && enter_gc_sep >= 0.08
                && gc_prefers_same == h2_prefers_same
                && gc_contrast >= min_gc_contrast.max(0.12)
                && h2_contrast >= 0.045
                && ld_agrees;

            if strong_gc_tnf {
                let no_conflict = if h2_prefers_same { sup_swap == 0 } else { sup_same == 0 };
                if no_conflict {
                    n_res_gc += 1;
                    let pairs = if h2_prefers_same {
                        vec![
                            (s0[0], s1[0], rmat[0][0], mmat[0][0], (f0[0].gc - f1[0].gc).abs(), hellinger_sq(&f0[0].tnf_sqrt, &f1[0].tnf_sqrt), h2_contrast),
                            (s0[1], s1[1], rmat[1][1], mmat[1][1], (f0[1].gc - f1[1].gc).abs(), hellinger_sq(&f0[1].tnf_sqrt, &f1[1].tnf_sqrt), h2_contrast),
                        ]
                    } else {
                        vec![
                            (s0[0], s1[1], rmat[0][1], mmat[0][1], (f0[0].gc - f1[1].gc).abs(), hellinger_sq(&f0[0].tnf_sqrt, &f1[1].tnf_sqrt), h2_contrast),
                            (s0[1], s1[0], rmat[1][0], mmat[1][0], (f0[1].gc - f1[0].gc).abs(), hellinger_sq(&f0[1].tnf_sqrt, &f1[0].tnf_sqrt), h2_contrast),
                        ]
                    };
                    resolved.push(ResolvedRepeat { r_u, method: "FLANK_GC_TNF_SPLIT", pairs });
                    continue;
                }
            }
        }
        n_ambig += 1;
    }

    {
        let mut w = BufWriter::with_capacity(4 << 20, File::create(format!("{}/readpath_triplets.tsv", out_dir)).unwrap());
        writeln!(w, "repeat_uid\trepeat_len\tmethod\tend_in\tend_out\tu_in\tu_out\tread_cnt\tmate_cnt\tflank_gc_diff\tflank_h2\tmargin").unwrap();
        for rr in &resolved {
            let r_uid = g.nodes[rr.r_u as usize].uid;
            let r_len = g.nodes[rr.r_u as usize].seq.len();
            for &(e0, e1, rc, mc, gcd, h2, mg) in &rr.pairs {
                let u0 = g.nodes[(e0 >> 1) as usize].uid;
                let u1 = g.nodes[(e1 >> 1) as usize].uid;
                let e0_orig = 2 * u0 + (e0 & 1);
                let e1_orig = 2 * u1 + (e1 & 1);
                writeln!(
                    w,
                    "u{}\t{}\t{}\t{}\t{}\tu{}\tu{}\t{}\t{}\t{:.4}\t{:.4}\t{:.4}",
                    r_uid, r_len, rr.method, e0_orig, e1_orig, u0, u1, rc, mc, gcd, h2, mg
                ).unwrap();
            }
        }
    }

    // PILLAR 2: Flow-Conserved Strain Joining (C ≈ B1 + B2)
    struct FlowFork {
        kind: &'static str,
        c_end: u32,
        b1_end: u32,
        b2_end: u32,
        d_c: f64,
        d_b1: f64,
        d_b2: f64,
        n_c_b1: u32,
        n_c_b2: u32,
        flow_ratio: f64,
        gc_diff_max: f64,
    }
    let mut flow_forks: Vec<FlowFork> = Vec::new();
    for u in 0..g.nodes.len() {
        let d_c = g.total_depth(u);
        if d_c < 4.0 { continue; }
        let gc_c = if g.nodes[u].acgt_cnt > 0 { g.nodes[u].gc_cnt as f64 / g.nodes[u].acgt_cnt as f64 } else { 0.5 };
        for side in 0..2u32 {
            let ex = 2 * (u as u32) + side;
            let nbrs = &g.adj[ex as usize];
            if nbrs.len() != 2 { continue; }
            let e1 = nbrs[0];
            let e2 = nbrs[1];
            let u1 = (e1 >> 1) as usize;
            let u2 = (e2 >> 1) as usize;
            if u1 == u || u2 == u || u1 == u2 { continue; }
            let d1 = g.total_depth(u1);
            let d2 = g.total_depth(u2);
            if d1 < 1.0 || d2 < 1.0 { continue; }
            let flow_ratio = (d1 + d2) / d_c;
            if flow_ratio < 0.65 || flow_ratio > 1.45 { continue; }
            let t1 = fork_trans.get(&(((ex as u64) << 32) | (e1 as u64))).copied().unwrap_or((0, 0));
            let t2 = fork_trans.get(&(((ex as u64) << 32) | (e2 as u64))).copied().unwrap_or((0, 0));
            let t1_rev = fork_trans.get(&((((e1 ^ 1) as u64) << 32) | ((ex ^ 1) as u64))).copied().unwrap_or((0, 0));
            let t2_rev = fork_trans.get(&((((e2 ^ 1) as u64) << 32) | ((ex ^ 1) as u64))).copied().unwrap_or((0, 0));
            let n1 = t1.0 + t1.1 + t1_rev.0 + t1_rev.1;
            let n2 = t2.0 + t2.1 + t2_rev.0 + t2_rev.1;
            if n1 < 2 || n2 < 2 { continue; }
            let gc1 = if g.nodes[u1].acgt_cnt > 0 { g.nodes[u1].gc_cnt as f64 / g.nodes[u1].acgt_cnt as f64 } else { 0.5 };
            let gc2 = if g.nodes[u2].acgt_cnt > 0 { g.nodes[u2].gc_cnt as f64 / g.nodes[u2].acgt_cnt as f64 } else { 0.5 };
            let gc_diff_max = (gc_c - gc1).abs().max((gc_c - gc2).abs());
            if gc_diff_max > 0.10 { continue; }
            let o1: HashSet<u32> = g.adj[(e1 ^ 1) as usize].iter().copied().collect();
            let o2: HashSet<u32> = g.adj[(e2 ^ 1) as usize].iter().copied().collect();
            let kind = if o1.intersection(&o2).any(|&x| (x >> 1) != u as u32) {
                "FLOW_BUBBLE"
            } else {
                "FLOW_FORK"
            };
            flow_forks.push(FlowFork {
                kind,
                c_end: ex,
                b1_end: e1,
                b2_end: e2,
                d_c,
                d_b1: d1,
                d_b2: d2,
                n_c_b1: n1,
                n_c_b2: n2,
                flow_ratio,
                gc_diff_max,
            });
        }
    }

    {
        let mut w = BufWriter::with_capacity(4 << 20, File::create(format!("{}/readpath_flow_links.tsv", out_dir)).unwrap());
        writeln!(w, "kind\tc_uid\tc_end\tb1_uid\tb1_end\tb2_uid\tb2_end\td_c\td_b1\td_b2\tflow_ratio\tn_c_b1\tn_c_b2\tgc_diff_max").unwrap();
        for ff in &flow_forks {
            let cu = g.nodes[(ff.c_end >> 1) as usize].uid;
            let b1u = g.nodes[(ff.b1_end >> 1) as usize].uid;
            let b2u = g.nodes[(ff.b2_end >> 1) as usize].uid;
            writeln!(
                w,
                "{}\tu{}\t{}\tu{}\t{}\tu{}\t{}\t{:.2}\t{:.2}\t{:.2}\t{:.4}\t{}\t{}\t{:.4}",
                ff.kind,
                cu, 2 * cu + (ff.c_end & 1),
                b1u, 2 * b1u + (ff.b1_end & 1),
                b2u, 2 * b2u + (ff.b2_end & 1),
                ff.d_c, ff.d_b1, ff.d_b2, ff.flow_ratio, ff.n_c_b1, ff.n_c_b2, ff.gc_diff_max
            ).unwrap();
        }
    }

    // PILLAR 3: Multi-Hop Read-Path Link Export
    let mut link_rows: Vec<(u32, u32, u32, u32, u8, f64, Vec<u32>)> = Vec::with_capacity(links.len());
    for (&lk, la) in &links {
        let ea = (lk >> 32) as u32;
        let eb = (lk & 0xFFFF_FFFF) as u32;
        let ua = g.nodes[(ea >> 1) as usize].uid;
        let ub = g.nodes[(eb >> 1) as usize].uid;
        let eao = 2 * ua + (ea & 1);
        let ebo = 2 * ub + (eb & 1);
        let (x, y) = if eao <= ebo { (eao, ebo) } else { (ebo, eao) };
        let gcm = if la.acgt_bp > 0 { (la.gc_bp as f64) / (la.acgt_bp as f64) } else { 0.5 };
        link_rows.push((x, y, la.read_cnt, la.mate_cnt, la.min_hops, gcm, la.s_cnt.clone()));
    }
    link_rows.sort_unstable_by_key(|r| (r.0, r.1));
    {
        let mut w = BufWriter::with_capacity(4 << 20, File::create(format!("{}/readpath_links.tsv", out_dir)).unwrap());
        let scols: Vec<String> = (0..ns).map(|s| format!("rp_s{}", s)).collect();
        writeln!(
            w,
            "end_a\tend_b\tu_a\tside_a\tu_b\tside_b\tsingle_read\tmate_pair\ttotal_rp\tmin_hops\tgc_mean\t{}",
            scols.join("\t")
        ).unwrap();
        for (ea, eb, rc, mc, mh, gcm, scv) in &link_rows {
            let svals: Vec<String> = scv.iter().map(|v| v.to_string()).collect();
            writeln!(
                w,
                "{}\t{}\tu{}\t{}\tu{}\t{}\t{}\t{}\t{}\t{}\t{:.4}\t{}",
                ea, eb, ea >> 1, ea & 1, eb >> 1, eb & 1, rc, mc, rc + mc, mh, gcm, svals.join("\t")
            ).unwrap();
        }
    }

    // OPTIONAL: Physical GFA Repeat Decoupling (`--split-repeats`)
    let mut n_phys_split = 0usize;
    if split_repeats && !resolved.is_empty() {
        let mut next_uid: u32 = g.nodes.iter().map(|nd| nd.uid).max().unwrap_or(0) + 1;
        let mut split_map: HashMap<u32, Vec<(u32, u32, u32, f64)>> = HashMap::new();
        for rr in &resolved {
            let r_u = rr.r_u;
            let k_copies = rr.pairs.len();
            if k_copies < 2 { continue; }
            let mut weights: Vec<f64> = Vec::with_capacity(k_copies);
            for &(e0, e1, _, _, _, _, _) in &rr.pairs {
                let d_flank = 0.5 * (g.total_depth((e0 >> 1) as usize) + g.total_depth((e1 >> 1) as usize));
                weights.push(d_flank.max(0.5));
            }
            let wsum: f64 = weights.iter().sum::<f64>().max(1e-6);
            let mut copies = Vec::with_capacity(k_copies);
            for (ci, &(e0, e1, _, _, _, _, _)) in rr.pairs.iter().enumerate() {
                let nuid = if ci == 0 {
                    g.nodes[r_u as usize].uid
                } else {
                    let u = next_uid;
                    next_uid += 1;
                    u
                };
                copies.push((nuid, e0, e1, weights[ci] / wsum));
            }
            split_map.insert(r_u, copies);
            n_phys_split += 1;
        }
        let split_keys: Vec<u32> = split_map.keys().copied().collect();
        let mut drop_split: HashSet<u32> = HashSet::new();
        for &ru in &split_keys {
            if drop_split.contains(&ru) { continue; }
            let conflict = split_map[&ru].iter().any(|&(_, e0, e1, _)| {
                let u0 = e0 >> 1;
                let u1 = e1 >> 1;
                (split_map.contains_key(&u0) && !drop_split.contains(&u0))
                    || (split_map.contains_key(&u1) && !drop_split.contains(&u1))
            });
            if conflict {
                drop_split.insert(ru);
            }
        }
        for ru in drop_split {
            split_map.remove(&ru);
            n_phys_split -= 1;
        }

        let mut wg = BufWriter::with_capacity(4 << 20, File::create(format!("{}/decoupled_unitig_graph.gfa", out_dir)).unwrap());
        let mut wm = BufWriter::with_capacity(4 << 20, File::create(format!("{}/decoupled_uid_map.tsv", out_dir)).unwrap());
        writeln!(wg, "H\tVN:Z:1.0").unwrap();
        writeln!(wm, "new_uid\tparent_uid\tdepth_frac").unwrap();
        for (u, nd) in g.nodes.iter().enumerate() {
            let seq_ascii: String = nd.seq.iter().map(|&c| dec_base(c) as char).collect();
            if let Some(copies) = split_map.get(&(u as u32)) {
                for &(nuid, _, _, frac) in copies {
                    let dp = (nd.kmer_cov as f64) * frac;
                    writeln!(wg, "S\tu{}\t{}\tLN:i:{}\tdp:f:{:.2}", nuid, seq_ascii, nd.seq.len(), dp).unwrap();
                    writeln!(wm, "u{}\tu{}\t{:.6}", nuid, nd.uid, frac).unwrap();
                }
            } else {
                writeln!(wg, "S\tu{}\t{}\tLN:i:{}\tdp:f:{:.2}", nd.uid, seq_ascii, nd.seq.len(), nd.kmer_cov).unwrap();
            }
        }
        let ov_cigar = format!("{}M", g.k - 1);
        for ea in 0..(2 * g.nodes.len()) {
            let ua = (ea >> 1) as u32;
            if split_map.contains_key(&ua) { continue; }
            for &eb in &g.adj[ea] {
                let ub = eb >> 1;
                if split_map.contains_key(&ub) { continue; }
                if ea as u32 <= eb {
                    let uid_a = g.nodes[ua as usize].uid;
                    let uid_b = g.nodes[ub as usize].uid;
                    let oa = if (ea & 1) == 1 { '+' } else { '-' };
                    let ob = if (eb & 1) == 0 { '+' } else { '-' };
                    writeln!(wg, "L\tu{}\t{}\tu{}\t{}\t{}", uid_a, oa, uid_b, ob, ov_cigar).unwrap();
                }
            }
        }
        let mut sorted_ru: Vec<u32> = split_map.keys().copied().collect();
        sorted_ru.sort_unstable();
        for ru in sorted_ru {
            let copies = &split_map[&ru];
            for &(nuid, e0, e1, _) in copies {
                let u0 = g.nodes[(e0 >> 1) as usize].uid;
                let o0 = if (e0 & 1) == 1 { '+' } else { '-' };
                writeln!(wg, "L\tu{}\t{}\tu{}\t+\t{}", u0, o0, nuid, ov_cigar).unwrap();
                let u1 = g.nodes[(e1 >> 1) as usize].uid;
                let o1 = if (e1 & 1) == 0 { '+' } else { '-' };
                writeln!(wg, "L\tu{}\t+\tu{}\t{}\t{}", nuid, u1, o1, ov_cigar).unwrap();
            }
        }
    }

    let stats_json = format!(
        "{{\n  \"wall_s\": {:.2},\n  \"n_unitigs\": {},\n  \"k\": {},\n  \"n_pairs\": {},\n  \"n_reads_mapped\": {},\n  \"mapped_pct\": {:.2},\n  \"n_reads_multi_node\": {},\n  \"n_pairs_both_mapped\": {},\n  \"n_pairs_overlapping_merged\": {},\n  \"n_subk_read_bridges\": {},\n  \"n_triplets\": {},\n  \"n_links\": {},\n  \"n_links_ge2\": {},\n  \"n_xnodes\": {},\n  \"n_resolved_readpath\": {},\n  \"n_resolved_flank_gc_tnf\": {},\n  \"n_ambig_xnodes\": {},\n  \"n_flow_forks\": {},\n  \"n_flow_bubbles\": {},\n  \"n_phys_decoupled\": {}\n}}\n",
        t0.elapsed().as_secs_f64(),
        g.nodes.len(),
        g.k,
        npairs,
        n_r_mapped,
        100.0 * (n_r_mapped as f64) / (n_r_total.max(1) as f64),
        n_r_multi,
        n_p_both,
        n_p_merged,
        n_subk_bridges,
        triplets.len(),
        link_rows.len(),
        link_rows.iter().filter(|r| r.2 + r.3 >= 2).count(),
        xnodes.len(),
        n_res_rp,
        n_res_gc,
        n_ambig,
        flow_forks.iter().filter(|f| f.kind == "FLOW_FORK").count(),
        flow_forks.iter().filter(|f| f.kind == "FLOW_BUBBLE").count(),
        n_phys_split
    );
    std::fs::write(format!("{}/readpath_stats.json", out_dir), &stats_json).unwrap();
    eprintln!("[readpath-gc] DONE:\n{}", stats_json);
}



/// Build in-memory `GfaGraph` view directly from an assembled `Graph` (zero disk I/O),
/// matching `local_bin::write_gfa` exact node uids (`u` for alive nodes) and sorted bidirected adj.
pub fn gfa_from_graph(g_in: &crate::graph::Graph, ns: usize) -> GfaGraph {
    let n_raw = g_in.nodes.len();
    let mut nodes: Vec<GfaNode> = Vec::with_capacity(n_raw);
    let mut uid_to_dense: HashMap<u32, u32> = HashMap::with_capacity(n_raw);
    for (u, nd) in g_in.nodes.iter().enumerate() {
        if !nd.alive { continue; }
        let di = nodes.len() as u32;
        uid_to_dense.insert(u as u32, di);
        let mut gc = 0u32;
        let mut acgt = 0u32;
        for &b in &nd.seq {
            if b < 4 {
                acgt += 1;
                if b == 1 || b == 2 { gc += 1; }
            }
        }
        let cov = nd.cov() as f32;
        nodes.push(GfaNode {
            uid: u as u32,
            seq: nd.seq.clone(),
            gc_cnt: gc,
            acgt_cnt: acgt,
            kmer_cov: cov,
            depth: vec![cov; ns.max(1)],
            reads: vec![0.0; ns.max(1)],
        });
    }
    let n = nodes.len();
    let mut adj: Vec<Vec<u32>> = vec![Vec::new(); 2 * n];
    for (u, nd) in g_in.nodes.iter().enumerate() {
        if !nd.alive { continue; }
        let du = uid_to_dense[&(u as u32)];
        for side in 0..2u32 {
            let e_old = 2 * u + side as usize;
            let e_new = 2 * du + side;
            for &nb in &g_in.adj[e_old] {
                let v = nb >> 1;
                if let Some(&dv) = uid_to_dense.get(&v) {
                    adj[e_new as usize].push(2 * dv + (nb & 1));
                }
            }
        }
    }
    for v in &mut adj {
        v.sort_unstable();
        v.dedup();
    }
    GfaGraph { k: g_in.k, nsamples: ns.max(1), nodes, uid_to_dense, adj }
}

/// Native Stage-A read-path emitter (`v4.3` C1p): threads `reads` directly over in-memory `Graph`
/// and writes a single sorted, bit-exact deterministic `unitig_readpaths.tsv` containing:
///   - `L` rows: multi-hop verified read-path links (`total_rp >= 2`)
///   - `T` rows: exact `READPATH_SPLIT` repeat triplets `(end_in -> R -> end_out)`
/// 100% invariant to thread count, GPU vs CPU, and read-pair shuffling.
pub fn emit_unitig_readpaths(
    g_in: &crate::graph::Graph,
    reads: &Reads,
    out_dir: &str,
    threads: usize,
) -> (usize, usize) {
    emit_unitig_readpaths_ex(g_in, reads, out_dir, threads, false)
}

pub fn emit_unitig_readpaths_ex(
    g_in: &crate::graph::Graph,
    reads: &Reads,
    out_dir: &str,
    threads: usize,
    fast: bool,
) -> (usize, usize) {
    let t0 = Instant::now();
    let ns = reads.nsamples.max(1);
    let g = gfa_from_graph(g_in, ns);
    if g.nodes.is_empty() || reads.n() < 2 {
        let mut w = BufWriter::with_capacity(4 << 20, File::create(format!("{}/unitig_readpaths.tsv", out_dir)).unwrap());
        writeln!(w, "kind\tu_a\tside_a\tu_b\tside_b\tr_uid\tsingle_read\tmate_pair\tmin_hops\ttotal_rp").unwrap();
        return (0, 0);
    }
    let (w_min, max_occ) = if fast { (10usize, 32usize) } else { (W_MIN, MAX_SEED_OCC) };
    let idx = SeedIndex::build_ex(&g, threads, w_min, max_occ, 200);
    let npairs = reads.n() / 2;

    #[inline]
    fn exit_end_e(u: u32, rev: bool) -> u32 { if !rev { 2 * u + 1 } else { 2 * u } }
    #[inline]
    fn entry_end_e(u: u32, rev: bool) -> u32 { if !rev { 2 * u } else { 2 * u + 1 } }
    #[inline]
    fn lkey_e(e1: u32, e2: u32) -> u64 {
        let (a, b) = if e1 <= e2 { (e1, e2) } else { (e2, e1) };
        ((a as u64) << 32) | (b as u64)
    }

    struct FastAcc {
        n_mapped: u64,
        n_multi: u64,
        triplets: FxHashMap<(u32, u32, u32), (u32, u32)>,
        links: FxHashMap<u64, (u32, u32, u8)>, // (read_cnt, mate_cnt, min_hops)
    }

    let parts: Vec<FastAcc> = par_fold(
        npairs,
        2048,
        threads,
        || FastAcc {
            n_mapped: 0,
            n_multi: 0,
            triplets: FxHashMap::default(),
            links: FxHashMap::default(),
        },
        |acc, a, b| {
            let mut rb1 = Vec::with_capacity(320);
            let mut rb2 = Vec::with_capacity(320);
            let mut p1: Vec<(u32, bool)> = Vec::with_capacity(16);
            let mut p2: Vec<(u32, bool)> = Vec::with_capacity(16);
            let mut p2_rc: Vec<(u32, bool)> = Vec::with_capacity(16);
            let mut frag: Vec<(u32, bool)> = Vec::with_capacity(32);
            let mut sc = ThreadScratch::new();

            for p in a..b {
                reads.get_into(2 * p, &mut rb1);
                reads.get_into(2 * p + 1, &mut rb2);
                let ok1 = thread_read_w(&g, &idx, &rb1, w_min, &mut sc, &mut p1);
                let ok2 = thread_read_w(&g, &idx, &rb2, w_min, &mut sc, &mut p2);
                if ok1 {
                    acc.n_mapped += 1;
                    if p1.len() >= 2 { acc.n_multi += 1; }
                }
                if ok2 {
                    acc.n_mapped += 1;
                    if p2.len() >= 2 { acc.n_multi += 1; }
                }
                if !ok1 && !ok2 { continue; }

                p2_rc.clear();
                for &(u, r) in p2.iter().rev() {
                    p2_rc.push((u, !r));
                }

                for path in [&p1, &p2_rc] {
                    let plen = path.len();
                    if plen < 2 { continue; }
                    for i in 1..(plen - 1) {
                        let (ua, ra) = path[i - 1];
                        let (ur, rr) = path[i];
                        let (ub, rb) = path[i + 1];
                        if ua == ub || ua == ur || ub == ur { continue; }
                        let ex_a = exit_end_e(ua, ra);
                        let en_r = entry_end_e(ur, rr);
                        let ex_r = exit_end_e(ur, rr);
                        let en_b = entry_end_e(ub, rb);
                        if g.has_edge(ex_a, en_r) && g.has_edge(ex_r, en_b) {
                            let key = if !rr { canon_triplet(ex_a, ur, en_b) } else { canon_triplet(en_b, ur, ex_a) };
                            acc.triplets.entry(key).or_insert((0, 0)).0 += 1;
                        }
                    }
                    let m = plen.min(12);
                    for i in 0..m {
                        for j in (i + 1)..m {
                            if path[i].0 == path[j].0 { continue; }
                            let lk = lkey_e(exit_end_e(path[i].0, path[i].1), entry_end_e(path[j].0, path[j].1));
                            let hops = (j - i) as u8;
                            let le = acc.links.entry(lk).or_insert((0, 0, hops));
                            le.0 += 1;
                            if hops < le.2 { le.2 = hops; }
                        }
                    }
                }

                if ok1 && ok2 {
                    let max_ov = p1.len().min(p2_rc.len());
                    let mut best_ov = 0usize;
                    for ov in (1..=max_ov).rev() {
                        if p1[p1.len() - ov..] == p2_rc[..ov] {
                            best_ov = ov;
                            break;
                        }
                    }
                    if best_ov > 0 {
                        frag.clear();
                        frag.extend_from_slice(&p1);
                        frag.extend_from_slice(&p2_rc[best_ov..]);
                        let p1_len = p1.len();
                        let flen = frag.len();
                        if flen >= 3 {
                            for i in 1..(flen - 1) {
                                let in_p1 = i + 1 < p1_len;
                                let in_p2 = i - 1 >= p1_len - best_ov;
                                if in_p1 || in_p2 { continue; }
                                let (ua, ra) = frag[i - 1];
                                let (ur, rr) = frag[i];
                                let (ub, rb) = frag[i + 1];
                                if ua == ub || ua == ur || ub == ur { continue; }
                                let ex_a = exit_end_e(ua, ra);
                                let en_r = entry_end_e(ur, rr);
                                let ex_r = exit_end_e(ur, rr);
                                let en_b = entry_end_e(ub, rb);
                                if g.has_edge(ex_a, en_r) && g.has_edge(ex_r, en_b) {
                                    let key = if !rr { canon_triplet(ex_a, ur, en_b) } else { canon_triplet(en_b, ur, ex_a) };
                                    acc.triplets.entry(key).or_insert((0, 0)).1 += 1;
                                }
                            }
                        }
                    } else {
                        let (ua, ra) = *p1.last().unwrap();
                        let (ub, rb) = p2_rc[0];
                        if ua != ub {
                            let ex_a = exit_end_e(ua, ra);
                            let en_b = entry_end_e(ub, rb);
                            if let Some((ur, rr)) = find_unique_1hop_repeat(&g, ex_a, en_b) {
                                if ur != ua && ur != ub {
                                    let key = if !rr { canon_triplet(ex_a, ur, en_b) } else { canon_triplet(en_b, ur, ex_a) };
                                    acc.triplets.entry(key).or_insert((0, 0)).1 += 1;
                                }
                            }
                        }
                    }

                    let m1 = p1.len().min(8);
                    let m2 = p2_rc.len().min(8);
                    for i in 0..m1 {
                        let (ua, ra) = p1[p1.len() - 1 - i];
                        let ex_a = exit_end_e(ua, ra);
                        for j in 0..m2 {
                            let (ub, rb) = p2_rc[j];
                            if ua == ub { continue; }
                            let en_b = entry_end_e(ub, rb);
                            let lk = lkey_e(ex_a, en_b);
                            let hops = (i + 1 + j).min(255) as u8;
                            let le = acc.links.entry(lk).or_insert((0, 0, hops));
                            le.1 += 1;
                            if hops < le.2 { le.2 = hops; }
                        }
                    }
                }
            }
        },
    );

    let mut n_mapped = 0u64;
    let mut n_multi = 0u64;
    let mut triplets: FxHashMap<(u32, u32, u32), (u32, u32)> = FxHashMap::default();
    let mut links: FxHashMap<u64, (u32, u32, u8)> = FxHashMap::default();
    for p in parts {
        n_mapped += p.n_mapped;
        n_multi += p.n_multi;
        for (k, (rc, mc)) in p.triplets {
            let e = triplets.entry(k).or_insert((0, 0));
            e.0 += rc;
            e.1 += mc;
        }
        for (k, (rc, mc, mh)) in p.links {
            let e = links.entry(k).or_insert((0, 0, mh));
            e.0 += rc;
            e.1 += mc;
            if mh < e.2 { e.2 = mh; }
        }
    }

    // Resolve unambiguous READPATH_SPLIT triplets at X-nodes (identical 3x ratio rule as readpath-gc!)
    let min_trip_reads = 2u32;
    let mut trips_by_r: HashMap<u32, Vec<(u32, u32, u32, u32)>> = HashMap::new();
    for (&(e0, r_u, e1), &(rc, mc)) in &triplets {
        trips_by_r.entry(r_u).or_default().push((e0, e1, rc, mc));
    }
    let mut trip_rows: Vec<(u32, u32, u32, u32, u32, u32, u32)> = Vec::new();
    for r_u in 0..g.nodes.len() as u32 {
        let s0 = &g.adj[(2 * r_u) as usize];
        let s1 = &g.adj[(2 * r_u + 1) as usize];
        let (d0, d1) = (s0.len(), s1.len());
        if d0 < 2 || d1 < 2 || d0 != d1 || d0 > 6 { continue; }
        if s0.iter().any(|&e| (e >> 1) == r_u) || s1.iter().any(|&e| (e >> 1) == r_u) { continue; }
        let mut rmat = vec![vec![0u32; d1]; d0];
        let mut mmat = vec![vec![0u32; d1]; d0];
        if let Some(tlist) = trips_by_r.get(&r_u) {
            for &(e0, e1, rc, mc) in tlist {
                if let (Some(i0), Some(i1)) = (s0.iter().position(|&x| x == e0), s1.iter().position(|&x| x == e1)) {
                    rmat[i0][i1] += rc;
                    mmat[i0][i1] += mc;
                }
            }
        }
        for i in 0..d0 {
            for j in 0..d1 {
                if (s0[i] >> 1) == (s1[j] >> 1) { continue; }
                if let Some(&(rc, mc, _)) = links.get(&lkey_e(s0[i], s1[j])) {
                    if rc > rmat[i][j] { rmat[i][j] = rc; }
                    if mc > mmat[i][j] { mmat[i][j] = mc; }
                }
            }
        }
        let mut row_best = vec![0usize; d0];
        let mut col_used = vec![false; d1];
        let mut all_ok = true;
        for i in 0..d0 {
            let (mut best_j, mut best_v, mut sec_v) = (0usize, 0u32, 0u32);
            for j in 0..d1 {
                let v = rmat[i][j] + mmat[i][j];
                if v > best_v { sec_v = best_v; best_v = v; best_j = j; }
                else if v > sec_v { sec_v = v; }
            }
            if best_v < min_trip_reads || best_v < 3 * sec_v.max(1) || col_used[best_j] {
                all_ok = false; break;
            }
            let mut col_sec = 0u32;
            for i2 in 0..d0 {
                if i2 != i { col_sec = col_sec.max(rmat[i2][best_j] + mmat[i2][best_j]); }
            }
            if best_v < 3 * col_sec.max(1) {
                all_ok = false; break;
            }
            row_best[i] = best_j;
            col_used[best_j] = true;
        }
        if all_ok {
            let r_uid = g.nodes[r_u as usize].uid;
            for i in 0..d0 {
                let j = row_best[i];
                let e0 = s0[i];
                let e1 = s1[j];
                let u0 = g.nodes[(e0 >> 1) as usize].uid;
                let u1 = g.nodes[(e1 >> 1) as usize].uid;
                let (sa, sb) = (e0 & 1, e1 & 1);
                let (ua, sa_c, ub, sb_c) = if (u0, sa) <= (u1, sb) { (u0, sa, u1, sb) } else { (u1, sb, u0, sa) };
                trip_rows.push((r_uid, ua, sa_c, ub, sb_c, rmat[i][j], mmat[i][j]));
            }
        }
    }
    trip_rows.sort_unstable();

    let mut link_rows: Vec<(u32, u32, u32, u32, u32, u32, u8)> = Vec::new();
    for (&lk, &(rc, mc, mh)) in &links {
        let tot = rc + mc;
        if tot < 2 { continue; }
        let e1 = (lk >> 32) as u32;
        let e2 = (lk & 0xffff_ffff) as u32;
        let u1 = g.nodes[(e1 >> 1) as usize].uid;
        let u2 = g.nodes[(e2 >> 1) as usize].uid;
        let (s1, s2) = (e1 & 1, e2 & 1);
        let (ua, sa, ub, sb) = if (u1, s1) <= (u2, s2) { (u1, s1, u2, s2) } else { (u2, s2, u1, s1) };
        link_rows.push((ua, sa, ub, sb, rc, mc, mh));
    }
    link_rows.sort_unstable();

    let mut w = BufWriter::with_capacity(4 << 20, File::create(format!("{}/unitig_readpaths.tsv", out_dir)).unwrap());
    writeln!(w, "kind\tu_a\tside_a\tu_b\tside_b\tr_uid\tsingle_read\tmate_pair\tmin_hops\ttotal_rp").unwrap();
    for &(ua, sa, ub, sb, rc, mc, mh) in &link_rows {
        writeln!(w, "L\tu{}\t{}\tu{}\t{}\t-1\t{}\t{}\t{}\t{}", ua, sa, ub, sb, rc, mc, mh, rc + mc).unwrap();
    }
    for &(r_uid, ua, sa, ub, sb, rc, mc) in &trip_rows {
        writeln!(w, "T\tu{}\t{}\tu{}\t{}\tu{}\t{}\t{}\t2\t{}", ua, sa, ub, sb, r_uid, rc, mc, rc + mc).unwrap();
    }
    eprintln!(
        "[readpaths] threaded {}/{} reads (multi={}) -> unitig_readpaths.tsv ({} links>=2, {} triplets) in {:.2}s",
        n_mapped, reads.n(), n_multi, link_rows.len(), trip_rows.len(), t0.elapsed().as_secs_f64()
    );
    (link_rows.len(), trip_rows.len())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_seq(seed: u64, len: usize, gc_prob: f64) -> Vec<u8> {
        let mut x = seed ^ 0x9E37_79B9_7F4A_7C15;
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            x = mix64(x);
            let f = ((x & 0xFFFF) as f64) / 65536.0;
            let b = if f < gc_prob {
                if ((x >> 16) & 1) == 0 { 1 } else { 2 }
            } else {
                if ((x >> 16) & 1) == 0 { 0 } else { 3 }
            };
            out.push(b);
        }
        out
    }

    #[test]
    fn test_readpath_gc_repeat_and_flow_unit() {
        let k = 41usize;
        let km1 = k - 1;
        let r_seq = make_seq(101, 120, 0.50);
        let mut a_seq = make_seq(202, 800, 0.36);
        a_seq.extend_from_slice(&r_seq[..km1]);
        let mut b_seq = r_seq[r_seq.len() - km1..].to_vec();
        b_seq.extend_from_slice(&make_seq(303, 800, 0.36));

        let mut c_seq = make_seq(404, 800, 0.64);
        c_seq.extend_from_slice(&r_seq[..km1]);
        let mut d_seq = r_seq[r_seq.len() - km1..].to_vec();
        d_seq.extend_from_slice(&make_seq(505, 800, 0.64));

        let mk = |uid: u32, seq: Vec<u8>, dp: f32| {
            let gc = seq.iter().filter(|&&x| x == 1 || x == 2).count() as u32;
            GfaNode { uid, acgt_cnt: seq.len() as u32, gc_cnt: gc, seq, kmer_cov: dp, depth: vec![dp], reads: vec![dp * 5.0] }
        };
        let nodes = vec![
            mk(0, a_seq.clone(), 15.0),
            mk(1, b_seq.clone(), 15.0),
            mk(2, c_seq.clone(), 12.0),
            mk(3, d_seq.clone(), 12.0),
            mk(4, r_seq.clone(), 27.0),
        ];
        let mut uid_to_dense = HashMap::new();
        for i in 0..5u32 { uid_to_dense.insert(i, i); }
        let mut adj = vec![Vec::new(); 10];
        let mut add = |x: u32, y: u32| { adj[x as usize].push(y); adj[y as usize].push(x); };
        add(1, 8); add(5, 8); add(9, 2); add(9, 6);
        for v in &mut adj { v.sort_unstable(); }
        let g = GfaGraph { k, nsamples: 1, nodes, uid_to_dense, adj };
        let idx = SeedIndex::build(&g, 1);
        let mut sc = ThreadScratch::new();
        let mut path = Vec::new();

        let mut full_ab = a_seq.clone();
        full_ab.extend_from_slice(&r_seq[km1..]);
        full_ab.extend_from_slice(&b_seq[km1..]);
        let r_span = &full_ab[760..940];
        assert!(thread_read(&g, &idx, r_span, &mut sc, &mut path));
        assert_eq!(path, vec![(0, false), (4, false), (1, false)]);

        let lut = build_tnf136_lut();
        let fa = collect_flank_summary(&g, &lut, 1, 4, 2000);
        let fb = collect_flank_summary(&g, &lut, 2, 4, 2000);
        let fc = collect_flank_summary(&g, &lut, 5, 4, 2000);
        let fd = collect_flank_summary(&g, &lut, 6, 4, 2000);
        let gc_same = (fa.gc - fb.gc).abs() + (fc.gc - fd.gc).abs();
        let gc_swap = (fa.gc - fd.gc).abs() + (fc.gc - fb.gc).abs();
        assert!(gc_swap - gc_same > 0.35, "expected huge GC contrast: same={:.3} swap={:.3}", gc_same, gc_swap);
    }
}
