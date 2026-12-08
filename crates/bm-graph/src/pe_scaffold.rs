//! S=1 Paired-End Repeat-Bridge & Exact Dead-End Micro-Bridge Resolver (`pe_scaffold.rs`).
//!
//! Pure std-only Rust, 100% deterministic. Operates on the assembled contigs, GFA unitig graph,
//! mapped PE end-pair links (`m.links` / `M0Profile::pe_links`), unitig depths, and canonical
//! 136-dim tetranucleotide (TNF) vectors to resolve:
//!   1. Pass 1A — Mutual-best PE-guided GFA repeat bridges (0..4 intermediate unitigs, <=1.5 kb):
//!      solves unambiguous 2-in-2-out and k-in-k-out repeat tangles (IS elements, conserved domains)
//!      with exact `(k-1)` GFA sequence splicing (zero `N`s).
//!   2. Pass 1B — Exact 2-in-2-out repeat bijection-by-elimination & high-contrast depth-flow + TNF
//!      matching for medium repeats (500..2,500 bp > insert_med) where PE cannot span the repeat.
//!   3. Pass 2  — Strict zero-conflict dead-end exact overlap / read-backed closure (zero `N`s):
//!      recovers 3-8x low-depth k=119 coverage dropout breaks ONLY when exact suffix-prefix overlap
//!      or unique local k=21 read closure bridges the gap cleanly (never writes `N`s).
//!
//! Strict anti-chimera invariants:
//!   - Mutual-best matching with >=3 concordant high-id PE pairs and >=4:1 dominance (Pass 1A) or
//!     strict 0-conflict (Pass 2).
//!   - Depth conservation (`max(covA,covB)/min(covA,covB) <= max_depth_ratio`), blocking uneven
//!     sister-strain cross-joins (e.g. 25x <-> 8x).
//!   - Canonical 136-dim TNF cosine guard when both flanking contigs are >=800 bp.
//!   - Never merges across a circular replicon (`_circ`), never introduces `N` gaps, never increases
//!     chimeras.

use std::collections::{HashMap, HashSet, VecDeque};

/// Canonical 136-dimensional tetranucleotide frequency (TNF) lookup table for 4-mers (0..256).
/// Maps every 8-bit 4-mer (2 bits/base: A=0, C=1, G=2, T=3) to its canonical index in 0..136.
pub struct TnfLut {
    pub map: [u8; 256],
}

impl TnfLut {
    pub fn new() -> Self {
        let mut canon_id = [255u8; 256];
        let mut next = 0u8;
        for k in 0..256usize {
            let b0 = k & 3;
            let b1 = (k >> 2) & 3;
            let b2 = (k >> 4) & 3;
            let b3 = (k >> 6) & 3;
            let rc = ((3 - b3) << 0) | ((3 - b2) << 2) | ((3 - b1) << 4) | ((3 - b0) << 6);
            let c = k.min(rc);
            if canon_id[c] == 255 {
                canon_id[c] = next;
                next += 1;
            }
            canon_id[k] = canon_id[c];
        }
        debug_assert_eq!(next, 136);
        TnfLut { map: canon_id }
    }

    pub fn compute_norm(&self, seq: &[u8]) -> Option<[f32; 136]> {
        if seq.len() < 4 {
            return None;
        }
        let mut cnt = [0u32; 136];
        let mut tot = 0u32;
        let mut kmer = 0usize;
        let mut run = 0usize;
        for &b in seq {
            if b < 4 {
                kmer = ((kmer << 2) | (b as usize)) & 0xff;
                run += 1;
                if run >= 4 {
                    cnt[self.map[kmer] as usize] += 1;
                    tot += 1;
                }
            } else {
                run = 0;
                kmer = 0;
            }
        }
        if tot < 200 {
            return None;
        }
        let mut sq = 0.0f64;
        for &c in &cnt {
            let v = c as f64;
            sq += v * v;
        }
        let inv = (sq.sqrt()).max(1e-12).recip();
        let mut out = [0.0f32; 136];
        for i in 0..136 {
            out[i] = (cnt[i] as f64 * inv) as f32;
        }
        Some(out)
    }
}

#[inline]
pub fn tnf_cosine(a: Option<&[f32; 136]>, b: Option<&[f32; 136]>) -> f64 {
    match (a, b) {
        (Some(va), Some(vb)) => {
            let mut dot = 0.0f64;
            for i in 0..136 {
                dot += (va[i] as f64) * (vb[i] as f64);
            }
            dot
        }
        _ => 1.0,
    }
}

#[inline]
pub fn rc_seq(s: &[u8]) -> Vec<u8> {
    s.iter().rev().map(|&b| if b < 4 { 3 - b } else { b }).collect()
}

#[inline]
#[allow(dead_code)]
pub fn encode_base(ch: u8) -> u8 {
    match ch {
        b'A' | b'a' => 0,
        b'C' | b'c' => 1,
        b'G' | b'g' => 2,
        b'T' | b't' => 3,
        _ => 4,
    }
}

#[inline]
#[allow(dead_code)]
pub fn decode_base(b: u8) -> u8 {
    match b {
        0 => b'A',
        1 => b'C',
        2 => b'G',
        3 => b'T',
        _ => b'N',
    }
}

#[inline(always)]
pub fn pe_entry_end(u: u32, rev: bool) -> u32 {
    2 * u + if rev { 1 } else { 0 }
}

#[inline(always)]
pub fn pe_exit_end(u: u32, rev: bool) -> u32 {
    2 * u + if rev { 0 } else { 1 }
}

/// Lightweight GFA unitig graph + PE links view for `pe_scaffold`.
/// Works both in-memory from `bm-graph` (`Graph` + `Mapped`/`M0Profile`) and from standalone GFA+TSV files.
pub struct PeGraph {
    pub k: usize,
    /// Unitig DNA sequences (0=A, 1=C, 2=G, 3=T, 4=N)
    pub unitig_seq: Vec<Vec<u8>>,
    /// Unitig read depth (pooled across samples, or single-sample depth for S=1)
    pub unitig_cov: Vec<f64>,
    /// Directed GFA overlap adjacency indexed by unitig end (`2*u` = left/5', `2*u+1` = right/3').
    /// An edge `adj[exit_end(u, ru)]` containing `entry_end(v, rv)` means `(u, ru)` overlaps `(v, rv)` by `k-1`.
    pub adj: Vec<Vec<u32>>,
    /// Undirected unitig end-pair PE links: key `((min_e as u64) << 32) | max_e as u64` -> count.
    /// High-identity (`pe95` or `m.links`) preferred.
    pub pe_links: HashMap<u64, u32>,
}

impl PeGraph {
    pub fn oseq(&self, u: usize, rev: bool) -> Vec<u8> {
        if rev {
            rc_seq(&self.unitig_seq[u])
        } else {
            self.unitig_seq[u].clone()
        }
    }
}

#[derive(Clone, Debug)]
pub struct PeContig {
    pub name: String,
    pub seq: Vec<u8>,
    pub nodes: Vec<(u32, bool)>,
    pub ovls: Vec<u32>,
    pub cov: f64,
    pub is_circ: bool,
    pub meta_idx: usize,
}

#[derive(Clone, Debug)]
pub struct PeScaffoldOpts {
    pub min_pe: u32,
    pub min_pe_ratio: f64,
    pub max_gfa_hops: usize,
    pub max_gfa_bridge_bp: usize,
    pub max_2x2_repeat_bp: usize,
    pub max_depth_ratio_pe: f64,
    pub max_depth_ratio_dead: f64,
    pub min_tnf_cos_pe: f64,
    pub min_tnf_cos_2x2: f64,
    pub min_tnf_len: usize,
    pub end_window_bp: usize,
    pub enable_2x2_depth_flow: bool,
    pub enable_deadend_ovl: bool,
    pub min_ctg_len_join: usize,
    /// Opt-in (--lowcov-pe-chain): ultra-clean 1-2 pair mutual-exclusive low-depth dead-end & non-repeat GFA chaining.
    pub enable_lowcov_pe_chain: bool,
    pub lowcov_max_depth: f64,
    pub lowcov_min_len: usize,
    pub lowcov_max_island_len: usize,
    pub lowcov_max_depth_ratio: f64,
    pub lowcov_max_copy: f64,
}

impl Default for PeScaffoldOpts {
    fn default() -> Self {
        PeScaffoldOpts {
            min_pe: 3,
            min_pe_ratio: 4.0,
            max_gfa_hops: 4,
            max_gfa_bridge_bp: 600,
            max_2x2_repeat_bp: 2500,
            max_depth_ratio_pe: 1.65,
            max_depth_ratio_dead: 1.50,
            min_tnf_cos_pe: 0.78,
            min_tnf_cos_2x2: 0.88,
            min_tnf_len: 800,
            end_window_bp: 500,
            enable_2x2_depth_flow: true,
            enable_deadend_ovl: true,
            min_ctg_len_join: 400,
            enable_lowcov_pe_chain: false,
            lowcov_max_depth: 8.0,
            lowcov_min_len: 250,
            lowcov_max_island_len: 3000,
            lowcov_max_depth_ratio: 1.80,
            lowcov_max_copy: 1.40,
        }
    }
}

#[derive(Default, Debug, Clone)]
pub struct PeScaffoldStats {
    pub input_contigs: usize,
    pub output_contigs: usize,
    pub joins_gfa_pe: usize,
    pub joins_2x2_elim: usize,
    pub joins_2x2_flow: usize,
    pub joins_deadend_ovl: usize,
    pub joins_deadend_read: usize,
    pub joins_lowcov_gfa: usize,
    pub joins_lowcov_ovl: usize,
    pub joins_lowcov_read: usize,
    pub rejected_depth: usize,
    pub rejected_tnf: usize,
    pub rejected_conflict: usize,
    pub cycles_closed: usize,
}

#[derive(Clone, Debug)]
enum JoinSpec {
    /// Splice `cA` -> `mid_nodes` (each `(u, rev)`) -> `cB` via exact `(k-1)` GFA overlaps.
    GfaPath {
        mid_nodes: Vec<(u32, bool)>,
    },
    /// Direct suffix-prefix sequence overlap of `ov` bp between oriented tail of `cA` and head of `cB`.
    Overlap {
        ov: usize,
    },
    /// Exact read-backed gap closure: `left[..left_keep] + fill + right[right_from..]`.
    ReadFill {
        left_keep: usize,
        fill: Vec<u8>,
        right_from: usize,
    },
}

/// Find the unique shortest GFA path (0..=max_hops intermediate unitigs, total intermediate bp <= max_bp)
/// from `start_end` (`ce_gfa_end(ceA)`) to `target_end` (`ce_gfa_end(ceB)`).
/// Returns `Some(mid_nodes)` where `mid_nodes` are the intermediate `(u, rev)` steps (empty for 0-hop direct edge),
/// or `None` if unreachable or if multiple distinct shortest paths exist (ambiguous internal bubble/tangle).
#[allow(dead_code)]
fn find_unique_gfa_bridge(
    g: &PeGraph,
    start_end: u32,
    target_end: u32,
    max_hops: usize,
    max_bp: usize,
) -> Option<Vec<(u32, bool)>> {
    let km1 = g.k.saturating_sub(1);
    let mut q: VecDeque<(u32, usize, usize, Vec<(u32, bool)>)> = VecDeque::new();
    let mut best_dist: HashMap<u32, (usize, usize)> = HashMap::new();
    q.push_back((start_end, 0, 0, Vec::new()));
    best_dist.insert(start_end, (0, 0));

    let mut found: Vec<(usize, usize, Vec<(u32, bool)>)> = Vec::new();
    let mut best_hops = usize::MAX;

    while let Some((cur_e, hops, mid_bp, path)) = q.pop_front() {
        if hops > best_hops {
            break;
        }
        if (cur_e as usize) >= g.adj.len() {
            continue;
        }
        for &nb_in in &g.adj[cur_e as usize] {
            if nb_in == target_end {
                if hops <= best_hops {
                    best_hops = hops;
                    found.push((hops, mid_bp, path.clone()));
                }
                continue;
            }
            if hops >= max_hops || hops >= best_hops {
                continue;
            }
            let u = nb_in >> 1;
            let u_rev = (nb_in & 1) == 1;
            if (u as usize) >= g.unitig_seq.len() {
                continue;
            }
            if path.iter().any(|&(pu, _)| pu == u) {
                continue;
            }
            let step_bp = g.unitig_seq[u as usize].len().saturating_sub(km1);
            let nbp = mid_bp + step_bp;
            if nbp > max_bp {
                continue;
            }
            let next_exit = pe_exit_end(u, u_rev);
            let prev = best_dist.get(&next_exit).copied();
            if prev.map_or(true, |(ph, pb)| (hops + 1, nbp) <= (ph, pb)) {
                best_dist.insert(next_exit, (hops + 1, nbp));
                let mut np = path.clone();
                np.push((u, u_rev));
                q.push_back((next_exit, hops + 1, nbp, np));
            }
        }
    }

    if found.is_empty() {
        return None;
    }
    found.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));
    let min_h = found[0].0;
    let mut uniq_min: Vec<Vec<(u32, bool)>> = Vec::new();
    for (h, _, p) in found {
        if h == min_h && !uniq_min.contains(&p) {
            uniq_min.push(p);
        }
    }
    if uniq_min.len() == 1 {
        Some(uniq_min.into_iter().next().unwrap())
    } else {
        None
    }
}


/// Enumerate all contig ends reachable from `start_end` via a unique shortest GFA path
/// (`0..=max_hops` intermediate unitigs, total intermediate bp <= `max_bp`), without walking through
/// an unrelated long (>=500 bp) flanking contig end.
fn find_gfa_reachable_targets(
    g: &PeGraph,
    start_end: u32,
    start_c: usize,
    entry_to_ces: &HashMap<u32, Vec<usize>>,
    contigs: &[PeContig],
    min_target_len: usize,
    max_hops: usize,
    max_bp: usize,
) -> Vec<(usize, Vec<(u32, bool)>)> {
    let km1 = g.k.saturating_sub(1);
    let mut q: VecDeque<(u32, usize, usize, Vec<(u32, bool)>)> = VecDeque::new();
    let mut best_dist: HashMap<u32, (usize, usize)> = HashMap::new();
    q.push_back((start_end, 0, 0, Vec::new()));
    best_dist.insert(start_end, (0, 0));

    // target_ce -> list of (hops, mid_bp, path)
    let mut hits: HashMap<usize, Vec<(usize, usize, Vec<(u32, bool)>)>> = HashMap::new();

    while let Some((cur_e, hops, mid_bp, path)) = q.pop_front() {
        if (cur_e as usize) >= g.adj.len() {
            continue;
        }
        for &nb_in in &g.adj[cur_e as usize] {
            // Check if `nb_in` enters any flanking target contig end
            if let Some(ces) = entry_to_ces.get(&nb_in) {
                for &tce in ces {
                    let tc = tce >> 1;
                    if tc != start_c && contigs[tc].seq.len() >= min_target_len {
                        hits.entry(tce).or_default().push((hops, mid_bp, path.clone()));
                    }
                }
            }
            if hops >= max_hops {
                continue;
            }
            let u = nb_in >> 1;
            let u_rev = (nb_in & 1) == 1;
            if (u as usize) >= g.unitig_seq.len() {
                continue;
            }
            if path.iter().any(|&(pu, _)| pu == u) {
                continue;
            }
            let ulen = g.unitig_seq[u as usize].len();
            let step_bp = ulen.saturating_sub(km1);
            let nbp = mid_bp + step_bp;
            if nbp > max_bp {
                continue;
            }
            let next_exit = pe_exit_end(u, u_rev);
            let prev = best_dist.get(&next_exit).copied();
            if prev.map_or(true, |(ph, pb)| (hops + 1, nbp) <= (ph, pb)) {
                best_dist.insert(next_exit, (hops + 1, nbp));
                let mut np = path.clone();
                np.push((u, u_rev));
                q.push_back((next_exit, hops + 1, nbp, np));
            }
        }
    }

    let mut out = Vec::new();
    let mut keys: Vec<usize> = hits.keys().copied().collect();
    keys.sort_unstable();
    for tce in keys {
        let mut arr = hits.remove(&tce).unwrap();
        arr.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));
        let min_h = arr[0].0;
        let mut uniq_min: Vec<Vec<(u32, bool)>> = Vec::new();
        for (h, _, p) in arr {
            if h == min_h && !uniq_min.contains(&p) {
                uniq_min.push(p);
            }
        }
        // Only emit unambiguous unique shortest GFA bridge (refuse internal bubbles!)
        if uniq_min.len() == 1 {
            out.push((tce, uniq_min.into_iter().next().unwrap()));
        }
    }
    out
}

/// Check exact/near-exact suffix-prefix overlap between two oriented contig sequences (`tail` of A, `head` of B).
fn find_direct_overlap(seq_a: &[u8], seq_b: &[u8], k: usize) -> Option<usize> {
    let maxo = (k.saturating_sub(1)).min(seq_a.len()).min(seq_b.len());
    if maxo < 20 {
        return None;
    }
    for o in (20..=maxo).rev() {
        let max_mm = if o < 45 { 0 } else { 1 };
        let tail = &seq_a[seq_a.len() - o..];
        let head = &seq_b[..o];
        let mut mm = 0usize;
        for i in 0..o {
            if tail[i] != head[i] || tail[i] >= 4 {
                mm += 1;
                if mm > max_mm {
                    break;
                }
            }
        }
        if mm <= max_mm {
            return Some(o);
        }
    }
    None
}

/// Depth ratio check (`max / min <= max_ratio`), returning false if either depth is invalid.
#[inline]
fn depth_ok(ca: f64, cb: f64, max_ratio: f64) -> bool {
    if ca <= 0.1 || cb <= 0.1 {
        return false;
    }
    let lo = ca.min(cb);
    let hi = ca.max(cb);
    hi / lo <= max_ratio
}

/// Main S=1 PE Repeat-Bridge & Dead-End Resolver.
/// `deadend_closer` is an optional callback closing dead-end `(left_seq, right_seq)` pairs from raw reads
/// (e.g. wrapping `crate::gapfill::fill_gaps`), returning `Some((left_keep, fill, right_from))` per closed gap.
pub fn resolve_pe_repeat_bridges<F>(
    g: &PeGraph,
    contigs: &[PeContig],
    opts: &PeScaffoldOpts,
    deadend_closer: Option<F>,
) -> (Vec<PeContig>, PeScaffoldStats)
where
    F: Fn(&[(Vec<u8>, Vec<u8>)]) -> Vec<Option<(usize, Vec<u8>, usize)>>,
{
    let n = contigs.len();
    let mut stats = PeScaffoldStats {
        input_contigs: n,
        output_contigs: n,
        ..Default::default()
    };
    if n < 2 {
        return (contigs.to_vec(), stats);
    }

    let km1 = g.k.saturating_sub(1);
    let lut = TnfLut::new();
    let tnfs: Vec<Option<[f32; 136]>> = contigs
        .iter()
        .map(|c| {
            if c.seq.len() >= opts.min_tnf_len {
                lut.compute_norm(&c.seq)
            } else {
                None
            }
        })
        .collect();

    let mut ce_gfa: Vec<Option<u32>> = vec![None; 2 * n];
    let mut uend_to_ces: HashMap<u32, Vec<usize>> = HashMap::new();
    let mut entry_to_ces: HashMap<u32, Vec<usize>> = HashMap::new();

    for (ci, c) in contigs.iter().enumerate() {
        if c.is_circ || c.nodes.is_empty() {
            continue;
        }
        let (u0, r0) = c.nodes[0];
        let (ul, rl) = *c.nodes.last().unwrap();
        let g_left = pe_entry_end(u0, r0);
        let g_right = pe_exit_end(ul, rl);
        ce_gfa[2 * ci] = Some(g_left);
        ce_gfa[2 * ci + 1] = Some(g_right);
        entry_to_ces.entry(g_left).or_default().push(2 * ci);
        entry_to_ces.entry(g_right).or_default().push(2 * ci + 1);

        let mut acc = 0usize;
        for &(u, rev) in &c.nodes {
            if acc <= opts.end_window_bp {
                uend_to_ces.entry(pe_entry_end(u, rev)).or_default().push(2 * ci);
            }
            let ulen = g.unitig_seq.get(u as usize).map(|s| s.len()).unwrap_or(g.k);
            acc += ulen.saturating_sub(km1).max(1);
            if acc > opts.end_window_bp {
                break;
            }
        }
        let mut acc_r = 0usize;
        for &(u, rev) in c.nodes.iter().rev() {
            if acc_r <= opts.end_window_bp {
                uend_to_ces.entry(pe_exit_end(u, rev)).or_default().push(2 * ci + 1);
            }
            let ulen = g.unitig_seq.get(u as usize).map(|s| s.len()).unwrap_or(g.k);
            acc_r += ulen.saturating_sub(km1).max(1);
            if acc_r > opts.end_window_bp {
                break;
            }
        }
    }

    let mut ce_pe_map: HashMap<(usize, usize), u32> = HashMap::new();
    for (&lk, &cnt) in &g.pe_links {
        if cnt == 0 {
            continue;
        }
        let ea = (lk >> 32) as u32;
        let eb = (lk & 0xffff_ffff) as u32;
        let (Some(ca), Some(cb)) = (uend_to_ces.get(&ea), uend_to_ces.get(&eb)) else {
            continue;
        };
        if ca.len() == 1 && cb.len() == 1 {
            let a = ca[0];
            let b = cb[0];
            if (a >> 1) != (b >> 1) {
                let key = if a < b { (a, b) } else { (b, a) };
                *ce_pe_map.entry(key).or_insert(0) += cnt;
            }
        }
    }

    let mut ce_adj_pe: Vec<Vec<(u32, usize)>> = vec![Vec::new(); 2 * n];
    for (&(a, b), &cnt) in &ce_pe_map {
        ce_adj_pe[a].push((cnt, b));
        ce_adj_pe[b].push((cnt, a));
    }
    for v in &mut ce_adj_pe {
        v.sort_by(|x, y| y.0.cmp(&x.0).then(x.1.cmp(&y.1)));
    }

    let get_pe = |a: usize, b: usize| -> u32 {
        let key = if a < b { (a, b) } else { (b, a) };
        ce_pe_map.get(&key).copied().unwrap_or(0)
    };

    let mut matched: Vec<Option<(usize, JoinSpec)>> = vec![None; 2 * n];

    let lock_pair = |a: usize, b: usize, spec: JoinSpec, matched: &mut Vec<Option<(usize, JoinSpec)>>| {
        if matched[a].is_some() || matched[b].is_some() {
            return;
        }
        let rev_spec = match &spec {
            JoinSpec::GfaPath { mid_nodes } => {
                let rev_m: Vec<(u32, bool)> = mid_nodes.iter().rev().map(|&(u, r)| (u, !r)).collect();
                JoinSpec::GfaPath { mid_nodes: rev_m }
            }
            JoinSpec::Overlap { ov } => JoinSpec::Overlap { ov: *ov },
            JoinSpec::ReadFill { left_keep, fill, right_from } => {
                let len_a = contigs[a >> 1].seq.len();
                let len_b = contigs[b >> 1].seq.len();
                JoinSpec::ReadFill {
                    left_keep: len_b.saturating_sub(*right_from),
                    fill: rc_seq(fill),
                    right_from: len_a.saturating_sub(*left_keep),
                }
            }
        };
        matched[a] = Some((b, spec));
        matched[b] = Some((a, rev_spec));
    };

    // =========================================================================
    // PASS 1A: True GFA-Neighborhood Bipartite PE Repeat-Bridge Matcher (0..max_gfa_hops)
    // Solves 2-in-2-out and k-in-k-out repeat tangles by scoring PE links strictly among
    // GFA-reachable flanking contigs (so intermediate singleton repeat contigs never block slot 0!).
    // =========================================================================
    // Precompute GFA-reachable PE candidates per contig end
    let mut gfa_pe_adj: Vec<Vec<(u32, usize, Vec<(u32, bool)>)>> = vec![Vec::new(); 2 * n];
    for a in 0..(2 * n) {
        let ca = a >> 1;
        if contigs[ca].seq.len() < opts.min_ctg_len_join {
            continue;
        }
        let Some(ga) = ce_gfa[a] else { continue; };
        if (ga as usize) >= g.adj.len() || g.adj[ga as usize].is_empty() {
            continue;
        }
        let targets = find_gfa_reachable_targets(
            g, ga, ca, &entry_to_ces, contigs, opts.min_ctg_len_join, opts.max_gfa_hops, opts.max_gfa_bridge_bp,
        );
        if targets.is_empty() {
            continue;
        }
        // Track all intermediate repeat unitigs across targets of `a` so singleton repeat contigs
        // sitting INSIDE the repeat tangle do not compete as terminal flanking exits!
        let mut mid_unitigs: HashSet<u32> = HashSet::new();
        for (_, ref mp) in &targets {
            for &(mu, _) in mp {
                mid_unitigs.insert(mu);
            }
        }
        for (b, mid_nodes) in targets {
            let cb = b >> 1;
            // Skip if `b` itself is a pure singleton repeat contig sitting inside another bridge
            if contigs[cb].nodes.len() == 1 && mid_unitigs.contains(&contigs[cb].nodes[0].0) {
                continue;
            }
            let pe_ab = get_pe(a, b);
            if pe_ab > 0 {
                gfa_pe_adj[a].push((pe_ab, b, mid_nodes));
            }
        }
        gfa_pe_adj[a].sort_by(|x, y| y.0.cmp(&x.0).then(x.1.cmp(&y.1)));
    }

    let mut pass1a_cands: Vec<(u32, usize, usize, Vec<(u32, bool)>)> = Vec::new();
    for a in 0..(2 * n) {
        if gfa_pe_adj[a].is_empty() {
            continue;
        }
        let (c1, b, ref mid_nodes) = gfa_pe_adj[a][0];
        if a > b || c1 < opts.min_pe {
            continue;
        }
        // Require stronger evidence if bridging through a high-degree repeat hub (deg>=5)
        let is_hub = mid_nodes.iter().any(|&(mu, _)| {
            let u = mu as usize;
            (2 * u + 1) < g.adj.len() && (g.adj[2 * u].len() >= 5 || g.adj[2 * u + 1].len() >= 5)
        });
        let req_pe = if is_hub { opts.min_pe.max(5) } else { opts.min_pe };
        let req_ratio = if is_hub { opts.min_pe_ratio.max(6.0) } else { opts.min_pe_ratio };
        if c1 < req_pe {
            continue;
        }
        // Mutual-best within GFA-reachable flanking contigs
        if gfa_pe_adj[b].is_empty() || gfa_pe_adj[b][0].1 != a {
            stats.rejected_conflict += 1;
            continue;
        }
        let c2 = gfa_pe_adj[a].get(1).map(|x| x.0).unwrap_or(0);
        let bc2 = gfa_pe_adj[b].get(1).map(|x| x.0).unwrap_or(0);
        if (c2 > 0 && (c1 as f64) < req_ratio * (c2 as f64))
            || (bc2 > 0 && (c1 as f64) < req_ratio * (bc2 as f64))
        {
            stats.rejected_conflict += 1;
            continue;
        }
        // Safety veto: reject if `a` or `b` has a strongly contradicting non-intermediate PE partner (>=2x stronger on >=500bp contig)
        let mid_set: HashSet<u32> = mid_nodes.iter().map(|&(mu, _)| mu).collect();
        let has_contradiction = |end_x: usize, partner: usize| -> bool {
            for &(cnt_o, other) in &ce_adj_pe[end_x] {
                if other == partner { continue; }
                let co = other >> 1;
                if contigs[co].seq.len() < 500 { continue; }
                if contigs[co].nodes.len() == 1 && mid_set.contains(&contigs[co].nodes[0].0) {
                    continue;
                }
                if cnt_o >= 2 * c1 {
                    return true;
                }
            }
            false
        };
        if has_contradiction(a, b) || has_contradiction(b, a) {
            stats.rejected_conflict += 1;
            continue;
        }
        let (ca, cb) = (a >> 1, b >> 1);
        if !depth_ok(contigs[ca].cov, contigs[cb].cov, opts.max_depth_ratio_pe) {
            stats.rejected_depth += 1;
            continue;
        }
        if tnf_cosine(tnfs[ca].as_ref(), tnfs[cb].as_ref()) < opts.min_tnf_cos_pe {
            stats.rejected_tnf += 1;
            continue;
        }
        pass1a_cands.push((c1, a, b, mid_nodes.clone()));
    }
    pass1a_cands.sort_by(|x, y| y.0.cmp(&x.0).then(x.1.cmp(&y.1)).then(x.2.cmp(&y.2)));
    for (_, a, b, mid_nodes) in pass1a_cands {
        if matched[a].is_none() && matched[b].is_none() {
            lock_pair(a, b, JoinSpec::GfaPath { mid_nodes }, &mut matched);
            stats.joins_gfa_pe += 1;
        }
    }

    // =========================================================================
    // PASS 1B: Exact 2-in-2-out Repeat Unitig Bijection (Elimination + High-Contrast Depth/TNF Flow)
    // =========================================================================
    for u in 0..g.unitig_seq.len() {
        let ulen = g.unitig_seq[u].len();
        if ulen > opts.max_2x2_repeat_bp || ulen < g.k {
            continue;
        }
        let mut left_ces: Vec<usize> = Vec::new();
        if (2 * u) < g.adj.len() {
            for &nb in &g.adj[2 * u] {
                if let Some(ces) = entry_to_ces.get(&nb) {
                    left_ces.extend(ces.iter().copied());
                }
            }
        }
        let mut right_ces: Vec<usize> = Vec::new();
        if (2 * u + 1) < g.adj.len() {
            for &nb in &g.adj[2 * u + 1] {
                if let Some(ces) = entry_to_ces.get(&nb) {
                    right_ces.extend(ces.iter().copied());
                }
            }
        }
        left_ces.sort_unstable();
        left_ces.dedup();
        right_ces.sort_unstable();
        right_ces.dedup();
        if left_ces.len() != 2 || right_ces.len() != 2 {
            continue;
        }
        let (l1, l2) = (left_ces[0], left_ces[1]);
        let (r1, r2) = (right_ces[0], right_ces[1]);
        let cset: HashSet<usize> = [l1 >> 1, l2 >> 1, r1 >> 1, r2 >> 1].into_iter().collect();
        if cset.len() != 4 {
            continue;
        }

        // Subcase 1B-i: Bijection-by-elimination if one diagonal is already locked by Pass 1A PE!
        let mut try_elim = |la: usize, ra: usize, lb: usize, rb: usize| -> bool {
            let locked_diag = matched[la].as_ref().map_or(false, |(t, _)| *t == ra);
            if !locked_diag || matched[lb].is_some() || matched[rb].is_some() {
                return false;
            }
            let (clb, crb) = (lb >> 1, rb >> 1);
            if contigs[clb].seq.len() < 500 || contigs[crb].seq.len() < 500 {
                return false;
            }
            if get_pe(lb, ra) > 0 || get_pe(la, rb) > 0 {
                return false;
            }
            if !depth_ok(contigs[clb].cov, contigs[crb].cov, 1.45) {
                return false;
            }
            if tnf_cosine(tnfs[clb].as_ref(), tnfs[crb].as_ref()) < 0.82 {
                return false;
            }
            lock_pair(lb, rb, JoinSpec::GfaPath { mid_nodes: vec![(u as u32, false)] }, &mut matched);
            stats.joins_2x2_elim += 1;
            true
        };
        if try_elim(l1, r1, l2, r2)
            || try_elim(l2, r2, l1, r1)
            || try_elim(l1, r2, l2, r1)
            || try_elim(l2, r1, l1, r2)
        {
            continue;
        }

        // Subcase 1B-ii: High-contrast 2x2 depth-flow + TNF cosine bijection (for 500..2500bp repeats > insert_med)
        if !opts.enable_2x2_depth_flow {
            continue;
        }
        if matched[l1].is_some() || matched[l2].is_some() || matched[r1].is_some() || matched[r2].is_some() {
            continue;
        }
        let (cl1, cl2, cr1, cr2) = (l1 >> 1, l2 >> 1, r1 >> 1, r2 >> 1);
        if contigs[cl1].seq.len() < 1000
            || contigs[cl2].seq.len() < 1000
            || contigs[cr1].seq.len() < 1000
            || contigs[cr2].seq.len() < 1000
        {
            continue;
        }
        let (dl1, dl2, dr1, dr2) = (contigs[cl1].cov, contigs[cl2].cov, contigs[cr1].cov, contigs[cr2].cov);
        if dl1 <= 0.5 || dl2 <= 0.5 || dr1 <= 0.5 || dr2 <= 0.5 {
            continue;
        }
        if dl1.max(dl2) / dl1.min(dl2) < 2.0 || dr1.max(dr2) / dr1.min(dr2) < 2.0 {
            continue;
        }
        let rep_cov = g.unitig_cov.get(u).copied().unwrap_or(0.0);
        let sum_l = dl1 + dl2;
        let sum_r = dr1 + dr2;
        if rep_cov > 0.5 {
            let avg_flank = 0.5 * (sum_l + sum_r);
            if rep_cov < 0.65 * avg_flank || rep_cov > 1.55 * avg_flank {
                continue;
            }
        }
        let (pa_l, pa_r, pb_l, pb_r) = if (dl1 > dl2) == (dr1 > dr2) {
            (l1, r1, l2, r2)
        } else {
            (l1, r2, l2, r1)
        };
        let (cpa_l, cpa_r, cpb_l, cpb_r) = (pa_l >> 1, pa_r >> 1, pb_l >> 1, pb_r >> 1);
        if !depth_ok(contigs[cpa_l].cov, contigs[cpa_r].cov, 1.25)
            || !depth_ok(contigs[cpb_l].cov, contigs[cpb_r].cov, 1.25)
        {
            continue;
        }
        if get_pe(pa_l, pb_r) > 0 || get_pe(pb_l, pa_r) > 0 {
            continue;
        }
        let cos_a = tnf_cosine(tnfs[cpa_l].as_ref(), tnfs[cpa_r].as_ref());
        let cos_b = tnf_cosine(tnfs[cpb_l].as_ref(), tnfs[cpb_r].as_ref());
        let cos_x1 = tnf_cosine(tnfs[cpa_l].as_ref(), tnfs[cpb_r].as_ref());
        let cos_x2 = tnf_cosine(tnfs[cpb_l].as_ref(), tnfs[cpa_r].as_ref());
        if cos_a >= opts.min_tnf_cos_2x2
            && cos_b >= opts.min_tnf_cos_2x2
            && (cos_a + cos_b) >= (cos_x1 + cos_x2) + 0.10
        {
            lock_pair(pa_l, pa_r, JoinSpec::GfaPath { mid_nodes: vec![(u as u32, false)] }, &mut matched);
            lock_pair(pb_l, pb_r, JoinSpec::GfaPath { mid_nodes: vec![(u as u32, false)] }, &mut matched);
            stats.joins_2x2_flow += 2;
        }
    }

    // =========================================================================
    // PASS 2: Strict Zero-Conflict Dead-End Exact Overlap & Read-Backed Closure (Zero Ns!)
    // =========================================================================
    let is_dead_end = |ce: usize| -> bool {
        match ce_gfa[ce] {
            Some(ge) => g.adj.get(ge as usize).map_or(true, |v| v.is_empty()),
            None => false,
        }
    };
    let oriented_seq = |ce: usize, is_left_side: bool| -> Vec<u8> {
        let c = &contigs[ce >> 1];
        let side = ce & 1;
        let need_rc = if is_left_side { side == 0 } else { side == 1 };
        if need_rc { rc_seq(&c.seq) } else { c.seq.clone() }
    };

    let mut read_gap_cands: Vec<(u32, usize, usize, Vec<u8>, Vec<u8>)> = Vec::new();
    for a in 0..(2 * n) {
        if matched[a].is_some() || ce_adj_pe[a].is_empty() || !is_dead_end(a) {
            continue;
        }
        let (c1, b) = ce_adj_pe[a][0];
        if a > b || matched[b].is_some() || c1 < opts.min_pe || !is_dead_end(b) {
            continue;
        }
        if ce_adj_pe[b].is_empty() || ce_adj_pe[b][0].1 != a {
            continue;
        }
        let c2 = ce_adj_pe[a].get(1).map(|x| x.0).unwrap_or(0);
        let bc2 = ce_adj_pe[b].get(1).map(|x| x.0).unwrap_or(0);
        if (c2 > 0 && c1 < 5 * c2) || (bc2 > 0 && c1 < 5 * bc2) {
            continue;
        }
        let (ca, cb) = (a >> 1, b >> 1);
        if contigs[ca].seq.len() < opts.min_ctg_len_join || contigs[cb].seq.len() < opts.min_ctg_len_join {
            continue;
        }
        if !depth_ok(contigs[ca].cov, contigs[cb].cov, opts.max_depth_ratio_dead) {
            stats.rejected_depth += 1;
            continue;
        }
        if tnf_cosine(tnfs[ca].as_ref(), tnfs[cb].as_ref()) < 0.80 {
            stats.rejected_tnf += 1;
            continue;
        }
        let seq_l = oriented_seq(a, true);
        let seq_r = oriented_seq(b, false);
        if opts.enable_deadend_ovl {
            if let Some(ov) = find_direct_overlap(&seq_l, &seq_r, g.k) {
                lock_pair(a, b, JoinSpec::Overlap { ov }, &mut matched);
                stats.joins_deadend_ovl += 1;
                continue;
            }
        }
        if deadend_closer.is_some() {
            read_gap_cands.push((c1, a, b, seq_l, seq_r));
        }
    }

    // Run Pass 2 read-backed gapfill FIRST in isolation so Pass 2B low-cov gaps never cause MULTI
    // k-mer collisions or regress standard >=3-pair dead-end closures!
    if let Some(ref closer) = deadend_closer {
        if !read_gap_cands.is_empty() {
            read_gap_cands.sort_by(|x, y| y.0.cmp(&x.0).then(x.1.cmp(&y.1)).then(x.2.cmp(&y.2)));
            let gap_inputs: Vec<(Vec<u8>, Vec<u8>)> = read_gap_cands
                .iter()
                .map(|(_, _, _, sl, sr)| (sl.clone(), sr.clone()))
                .collect();
            let results = closer(&gap_inputs);
            for ((_, a, b, _, _), res) in read_gap_cands.into_iter().zip(results.into_iter()) {
                if let Some((left_keep, fill, right_from)) = res {
                    if matched[a].is_none() && matched[b].is_none() {
                        lock_pair(a, b, JoinSpec::ReadFill { left_keep, fill, right_from }, &mut matched);
                        stats.joins_deadend_read += 1;
                    }
                }
            }
        }
    }

    // =========================================================================
    // PASS 2B (opt-in --lowcov-pe-chain): Ultra-Clean 1-2 Pair Mutual-Exclusive Low-Depth Chaining
    // Runs strictly AFTER Pass 2 so every standard >=3-pair join is preserved identically.
    // Targets strictly non-repeat (copy <= 1.4x), 0-conflict low-depth (<= lowcov_max_depth)
    // [250..3000) bp islands (and low-depth >=250bp pairs) with 1-2 concordant PE pairs +
    // consistent depth (<= 1.8x) + zero-N closure (non-repeat GFA path, >=20bp overlap, or read fill).
    // =========================================================================
    if opts.enable_lowcov_pe_chain {
        let mut lc_read_cands: Vec<(u32, usize, usize, Vec<u8>, Vec<u8>)> = Vec::new();
        // Index raw unitig-end PE neighbors so any hidden PE link to an unindexed/short/repeat unitig vetoes the join.
        let mut raw_uend_nbs: HashMap<u32, Vec<u32>> = HashMap::new();
        for (&lk, &cnt) in &g.pe_links {
            if cnt == 0 {
                continue;
            }
            let ea = (lk >> 32) as u32;
            let eb = (lk & 0xffff_ffff) as u32;
            raw_uend_nbs.entry(ea).or_default().push(eb >> 1);
            raw_uend_nbs.entry(eb).or_default().push(ea >> 1);
        }

        let end_unitig_non_repeat = |ce: usize| -> bool {
            let ci = ce >> 1;
            let Some(ge) = ce_gfa[ce] else { return false; };
            let u = (ge >> 1) as usize;
            let ucov = g.unitig_cov.get(u).copied().unwrap_or(0.0);
            let ccov = contigs[ci].cov;
            if ccov <= 0.1 || ccov > opts.lowcov_max_depth {
                return false;
            }
            if ucov > opts.lowcov_max_copy * ccov.max(1.0) {
                return false;
            }
            // Opposite side of terminal unitig must not be a high-degree repeat hub
            let opp = (ge ^ 1) as usize;
            if g.adj.get(opp).map_or(0, |v| v.len()) > 2 {
                return false;
            }
            true
        };

        let raw_pe_strictly_within = |ge: u32, allowed: &HashSet<u32>| -> bool {
            if let Some(nbs) = raw_uend_nbs.get(&ge) {
                for &nu in nbs {
                    if !allowed.contains(&nu) {
                        return false;
                    }
                }
            }
            true
        };

        for a in 0..(2 * n) {
            if matched[a].is_some() || ce_adj_pe[a].len() != 1 {
                continue;
            }
            let (c1, b) = ce_adj_pe[a][0];
            if a > b || matched[b].is_some() || c1 < 1 || ce_adj_pe[b].len() != 1 || ce_adj_pe[b][0].1 != a {
                continue;
            }
            let (ca, cb) = (a >> 1, b >> 1);
            if contigs[ca].is_circ || contigs[cb].is_circ {
                continue;
            }
            let la = contigs[ca].seq.len();
            let lb = contigs[cb].seq.len();
            if la < opts.lowcov_min_len || lb < opts.lowcov_min_len {
                continue;
            }
            // Focus on low-depth islands (<3kb) or low-depth <=lowcov_max_depth scaffolds (TNF>=0.82 guards >=800bp pairs)
            if !end_unitig_non_repeat(a) || !end_unitig_non_repeat(b) {
                continue;
            }
            if !depth_ok(contigs[ca].cov, contigs[cb].cov, opts.lowcov_max_depth_ratio) {
                stats.rejected_depth += 1;
                continue;
            }
            if tnf_cosine(tnfs[ca].as_ref(), tnfs[cb].as_ref()) < 0.82 {
                stats.rejected_tnf += 1;
                continue;
            }
            let (Some(ga), Some(gb)) = (ce_gfa[a], ce_gfa[b]) else {
                continue;
            };

            let dead_a = is_dead_end(a);
            let dead_b = is_dead_end(b);
            if dead_a && dead_b {
                // Zero-conflict raw unitig PE check: neither dead end may link to any unitig outside {ca, cb}
                let mut allowed: HashSet<u32> = HashSet::with_capacity(contigs[ca].nodes.len() + contigs[cb].nodes.len());
                for &(u, _) in &contigs[ca].nodes { allowed.insert(u); }
                for &(u, _) in &contigs[cb].nodes { allowed.insert(u); }
                if !raw_pe_strictly_within(ga, &allowed) || !raw_pe_strictly_within(gb, &allowed) {
                    stats.rejected_conflict += 1;
                    continue;
                }
                let seq_l = oriented_seq(a, true);
                let seq_r = oriented_seq(b, false);
                if opts.enable_deadend_ovl {
                    if let Some(ov) = find_direct_overlap(&seq_l, &seq_r, g.k) {
                        lock_pair(a, b, JoinSpec::Overlap { ov }, &mut matched);
                        stats.joins_lowcov_ovl += 1;
                        continue;
                    }
                }
                if deadend_closer.is_some() {
                    lc_read_cands.push((c1, a, b, seq_l, seq_r));
                }
            } else if !dead_a && !dead_b {
                // Clean linked non-repeat GFA path between two low-depth islands with 1-2 mutual-exclusive PE pairs
                if let Some(mid_nodes) = find_unique_gfa_bridge(g, ga, gb, opts.max_gfa_hops, opts.max_gfa_bridge_bp) {
                    let max_flank_cov = contigs[ca].cov.max(contigs[cb].cov).max(1.0);
                    let mid_non_repeat = mid_nodes.iter().all(|&(mu, _)| {
                        let mcov = g.unitig_cov.get(mu as usize).copied().unwrap_or(0.0);
                        mcov <= opts.lowcov_max_copy * max_flank_cov
                    });
                    if !mid_non_repeat {
                        continue;
                    }
                    let mut allowed: HashSet<u32> = HashSet::with_capacity(
                        contigs[ca].nodes.len() + contigs[cb].nodes.len() + mid_nodes.len()
                    );
                    for &(u, _) in &contigs[ca].nodes { allowed.insert(u); }
                    for &(u, _) in &contigs[cb].nodes { allowed.insert(u); }
                    for &(u, _) in &mid_nodes { allowed.insert(u); }
                    if !raw_pe_strictly_within(ga, &allowed) || !raw_pe_strictly_within(gb, &allowed) {
                        stats.rejected_conflict += 1;
                        continue;
                    }
                    lock_pair(a, b, JoinSpec::GfaPath { mid_nodes }, &mut matched);
                    stats.joins_lowcov_gfa += 1;
                }
            }
        }

        if let Some(ref closer) = deadend_closer {
            if !lc_read_cands.is_empty() {
                lc_read_cands.sort_by(|x, y| y.0.cmp(&x.0).then(x.1.cmp(&y.1)).then(x.2.cmp(&y.2)));
                let gap_inputs: Vec<(Vec<u8>, Vec<u8>)> = lc_read_cands
                    .iter()
                    .map(|(_, _, _, sl, sr)| (sl.clone(), sr.clone()))
                    .collect();
                let results = closer(&gap_inputs);
                for ((_, a, b, _, _), res) in lc_read_cands.into_iter().zip(results.into_iter()) {
                    if let Some((left_keep, fill, right_from)) = res {
                        if matched[a].is_none() && matched[b].is_none() {
                            lock_pair(a, b, JoinSpec::ReadFill { left_keep, fill, right_from }, &mut matched);
                            stats.joins_lowcov_read += 1;
                        }
                    }
                }
            }
        }
    }

    // =========================================================================
    // PASS 3: Deterministic Chain Assembly (Linear Chains + Closed >=2kb Cycles)
    // =========================================================================
    let mut visited = vec![false; n];
    let mut out_contigs: Vec<PeContig> = Vec::new();

    let build_chain = |start_c: usize,
                       start_exit_side: usize,
                       visited: &mut Vec<bool>,
                       stats: &mut PeScaffoldStats|
     -> PeContig {
        let rc_first = start_exit_side == 0;
        let mut acc_seq = if rc_first {
            rc_seq(&contigs[start_c].seq)
        } else {
            contigs[start_c].seq.clone()
        };
        let mut acc_nodes: Vec<(u32, bool)> = if rc_first {
            contigs[start_c].nodes.iter().rev().map(|&(u, r)| (u, !r)).collect()
        } else {
            contigs[start_c].nodes.clone()
        };
        let mut acc_ovls: Vec<u32> = if rc_first {
            contigs[start_c].ovls.iter().rev().copied().collect()
        } else {
            contigs[start_c].ovls.clone()
        };
        let mut cov_num = contigs[start_c].cov * (contigs[start_c].seq.len() as f64);
        let mut cov_den = contigs[start_c].seq.len() as f64;
        let mut best_meta = contigs[start_c].meta_idx;
        let mut best_len = contigs[start_c].seq.len();
        let mut is_circ = contigs[start_c].is_circ;

        visited[start_c] = true;
        let mut cur_c = start_c;
        let mut cur_exit_side = start_exit_side;
        let start_enter_ce = 2 * start_c + (1 - start_exit_side);

        loop {
            let cur_ce = 2 * cur_c + cur_exit_side;
            let Some((next_ce, ref spec)) = matched[cur_ce] else {
                break;
            };
            let next_c = next_ce >> 1;
            let next_enter_side = next_ce & 1;

            if next_c == start_c && next_ce == start_enter_ce {
                if acc_seq.len() >= 2000 {
                    if let JoinSpec::GfaPath { mid_nodes } = spec {
                        for &(mu, mr) in mid_nodes {
                            let ms = g.oseq(mu as usize, mr);
                            let skip = km1.min(ms.len());
                            acc_seq.extend_from_slice(&ms[skip..]);
                            acc_nodes.push((mu, mr));
                            acc_ovls.push(km1 as u32);
                        }
                        if km1 > 0 && acc_seq.len() > 2 * km1 && acc_seq[..km1] == acc_seq[acc_seq.len() - km1..] {
                            acc_seq.truncate(acc_seq.len() - km1);
                        }
                        if acc_seq.len() >= 2000 {
                            is_circ = true;
                            stats.cycles_closed += 1;
                        }
                    }
                }
                break;
            }
            if visited[next_c] {
                break;
            }
            visited[next_c] = true;

            let rc_next = next_enter_side == 1;
            let next_seq = if rc_next {
                rc_seq(&contigs[next_c].seq)
            } else {
                contigs[next_c].seq.clone()
            };
            let next_nodes: Vec<(u32, bool)> = if rc_next {
                contigs[next_c].nodes.iter().rev().map(|&(u, r)| (u, !r)).collect()
            } else {
                contigs[next_c].nodes.clone()
            };
            let next_ovls: Vec<u32> = if rc_next {
                contigs[next_c].ovls.iter().rev().copied().collect()
            } else {
                contigs[next_c].ovls.clone()
            };

            match spec {
                JoinSpec::GfaPath { mid_nodes } => {
                    for &(mu, mr) in mid_nodes {
                        let ms = g.oseq(mu as usize, mr);
                        let skip = km1.min(ms.len());
                        acc_seq.extend_from_slice(&ms[skip..]);
                        acc_nodes.push((mu, mr));
                        acc_ovls.push(km1 as u32);
                    }
                    let skip = km1.min(next_seq.len());
                    acc_seq.extend_from_slice(&next_seq[skip..]);
                    acc_nodes.extend_from_slice(&next_nodes);
                    acc_ovls.push(km1 as u32);
                    acc_ovls.extend_from_slice(&next_ovls);
                }
                JoinSpec::Overlap { ov } => {
                    let skip = (*ov).min(next_seq.len());
                    acc_seq.extend_from_slice(&next_seq[skip..]);
                    acc_nodes.extend_from_slice(&next_nodes);
                    acc_ovls.push(*ov as u32);
                    acc_ovls.extend_from_slice(&next_ovls);
                }
                JoinSpec::ReadFill { left_keep, fill, right_from } => {
                    let trim_tail = contigs[cur_c].seq.len().saturating_sub(*left_keep);
                    if trim_tail <= acc_seq.len() {
                        acc_seq.truncate(acc_seq.len() - trim_tail);
                    }
                    acc_seq.extend_from_slice(fill);
                    let rf = (*right_from).min(next_seq.len());
                    acc_seq.extend_from_slice(&next_seq[rf..]);
                    acc_nodes.extend_from_slice(&next_nodes);
                    acc_ovls.push(0);
                    acc_ovls.extend_from_slice(&next_ovls);
                }
            }

            cov_num += contigs[next_c].cov * (contigs[next_c].seq.len() as f64);
            cov_den += contigs[next_c].seq.len() as f64;
            if contigs[next_c].seq.len() > best_len {
                best_len = contigs[next_c].seq.len();
                best_meta = contigs[next_c].meta_idx;
            }
            cur_c = next_c;
            cur_exit_side = 1 - next_enter_side;
        }

        PeContig {
            name: contigs[best_meta].name.clone(),
            seq: acc_seq,
            nodes: acc_nodes,
            ovls: acc_ovls,
            cov: cov_num / cov_den.max(1.0),
            is_circ,
            meta_idx: best_meta,
        }
    };

    for ci in 0..n {
        if visited[ci] {
            continue;
        }
        let m0 = matched[2 * ci].is_some();
        let m1 = matched[2 * ci + 1].is_some();
        if !m0 && !m1 {
            visited[ci] = true;
            out_contigs.push(contigs[ci].clone());
        } else if !m0 && m1 {
            out_contigs.push(build_chain(ci, 1, &mut visited, &mut stats));
        } else if m0 && !m1 {
            out_contigs.push(build_chain(ci, 0, &mut visited, &mut stats));
        }
    }
    for ci in 0..n {
        if !visited[ci] {
            out_contigs.push(build_chain(ci, 1, &mut visited, &mut stats));
        }
    }

    stats.output_contigs = out_contigs.len();
    (out_contigs, stats)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_dna(seed: u64, len: usize) -> Vec<u8> {
        let mut x = seed ^ 0x9e37_79b9_7f4a_7c15;
        (0..len)
            .map(|_| {
                x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                ((x >> 32) & 3) as u8
            })
            .collect()
    }

    fn make_gc_biased_dna(seed: u64, len: usize, gc_pct: u64) -> Vec<u8> {
        let mut x = seed ^ 0x55aa_1122_3344_7788;
        (0..len)
            .map(|_| {
                x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let r = (x >> 32) % 100;
                let bit = ((x >> 48) & 1) as u8;
                if r < gc_pct {
                    1 + bit
                } else if bit == 0 {
                    0
                } else {
                    3
                }
            })
            .collect()
    }

    fn lk(a: u32, b: u32) -> u64 {
        let (x, y) = if a < b { (a, b) } else { (b, a) };
        ((x as u64) << 32) | (y as u64)
    }

    #[test]
    fn test_2x2_pe_repeat_bridge_exact_zero_gap_splice() {
        let k = 21usize;
        let km1 = k - 1;
        let rep = make_dna(999, 300);
        let mut u0 = make_dna(101, 1500);
        u0.extend_from_slice(&rep[..km1]);
        let mut u1 = make_dna(102, 1500);
        u1.extend_from_slice(&rep[..km1]);
        let mut u2 = rep[rep.len() - km1..].to_vec();
        u2.extend_from_slice(&make_dna(201, 1500));
        let mut u3 = rep[rep.len() - km1..].to_vec();
        u3.extend_from_slice(&make_dna(202, 1500));

        let mut exp_g1 = u0.clone();
        exp_g1.extend_from_slice(&rep[km1..]);
        exp_g1.extend_from_slice(&u2[km1..]);
        let mut exp_g2 = u1.clone();
        exp_g2.extend_from_slice(&rep[km1..]);
        exp_g2.extend_from_slice(&u3[km1..]);

        let mut adj = vec![Vec::new(); 10];
        let mut add_e = |a: u32, b: u32| {
            adj[a as usize].push(b);
            adj[b as usize].push(a);
        };
        add_e(pe_exit_end(0, false), pe_entry_end(4, false));
        add_e(pe_exit_end(1, false), pe_entry_end(4, false));
        add_e(pe_exit_end(4, false), pe_entry_end(2, false));
        add_e(pe_exit_end(4, false), pe_entry_end(3, false));

        let mut pe_links = HashMap::new();
        pe_links.insert(lk(pe_exit_end(0, false), pe_entry_end(2, false)), 8);
        pe_links.insert(lk(pe_exit_end(1, false), pe_entry_end(3, false)), 7);

        let g = PeGraph {
            k,
            unitig_seq: vec![u0.clone(), u1.clone(), u2.clone(), u3.clone(), rep],
            unitig_cov: vec![30.0, 30.0, 30.0, 30.0, 60.0],
            adj,
            pe_links,
        };
        let ctgs = vec![
            PeContig { name: "c0".into(), seq: u0, nodes: vec![(0, false)], ovls: vec![], cov: 30.0, is_circ: false, meta_idx: 0 },
            PeContig { name: "c1".into(), seq: u1, nodes: vec![(1, false)], ovls: vec![], cov: 30.0, is_circ: false, meta_idx: 1 },
            PeContig { name: "c2".into(), seq: u2, nodes: vec![(2, false)], ovls: vec![], cov: 30.0, is_circ: false, meta_idx: 2 },
            PeContig { name: "c3".into(), seq: u3, nodes: vec![(3, false)], ovls: vec![], cov: 30.0, is_circ: false, meta_idx: 3 },
        ];
        let closer: Option<fn(&[(Vec<u8>, Vec<u8>)]) -> Vec<Option<(usize, Vec<u8>, usize)>>> = None;
        let (out, st) = resolve_pe_repeat_bridges(&g, &ctgs, &PeScaffoldOpts::default(), closer);
        assert_eq!(st.joins_gfa_pe, 2);
        assert_eq!(out.len(), 2);
        assert!(out.iter().any(|c| c.seq == exp_g1 || c.seq == rc_seq(&exp_g1)));
        assert!(out.iter().any(|c| c.seq == exp_g2 || c.seq == rc_seq(&exp_g2)));
    }

    #[test]
    fn test_2x2_long_repeat_depth_flow_and_tnf_bijection_zero_pe() {
        let k = 21usize;
        let km1 = k - 1;
        let rep = make_dna(777, 1200);
        let mut u0 = make_gc_biased_dna(11, 2000, 68);
        u0.extend_from_slice(&rep[..km1]);
        let mut u2 = rep[rep.len() - km1..].to_vec();
        u2.extend_from_slice(&make_gc_biased_dna(12, 2000, 68));

        let mut u1 = make_gc_biased_dna(21, 2000, 32);
        u1.extend_from_slice(&rep[..km1]);
        let mut u3 = rep[rep.len() - km1..].to_vec();
        u3.extend_from_slice(&make_gc_biased_dna(22, 2000, 32));

        let mut adj = vec![Vec::new(); 10];
        let mut add_e = |a: u32, b: u32| {
            adj[a as usize].push(b);
            adj[b as usize].push(a);
        };
        add_e(pe_exit_end(0, false), pe_entry_end(4, false));
        add_e(pe_exit_end(1, false), pe_entry_end(4, false));
        add_e(pe_exit_end(4, false), pe_entry_end(2, false));
        add_e(pe_exit_end(4, false), pe_entry_end(3, false));

        let g = PeGraph {
            k,
            unitig_seq: vec![u0.clone(), u1.clone(), u2.clone(), u3.clone(), rep],
            unitig_cov: vec![40.0, 10.0, 40.0, 10.0, 50.0],
            adj,
            pe_links: HashMap::new(),
        };
        let ctgs = vec![
            PeContig { name: "hi_L".into(), seq: u0, nodes: vec![(0, false)], ovls: vec![], cov: 40.0, is_circ: false, meta_idx: 0 },
            PeContig { name: "lo_L".into(), seq: u1, nodes: vec![(1, false)], ovls: vec![], cov: 10.0, is_circ: false, meta_idx: 1 },
            PeContig { name: "hi_R".into(), seq: u2, nodes: vec![(2, false)], ovls: vec![], cov: 39.0, is_circ: false, meta_idx: 2 },
            PeContig { name: "lo_R".into(), seq: u3, nodes: vec![(3, false)], ovls: vec![], cov: 10.5, is_circ: false, meta_idx: 3 },
        ];
        let closer: Option<fn(&[(Vec<u8>, Vec<u8>)]) -> Vec<Option<(usize, Vec<u8>, usize)>>> = None;
        let (out, st) = resolve_pe_repeat_bridges(&g, &ctgs, &PeScaffoldOpts::default(), closer);
        assert_eq!(st.joins_2x2_flow, 2);
        assert_eq!(out.len(), 2);
        for c in &out {
            let ids: Vec<u32> = c.nodes.iter().map(|&(u, _)| u).collect();
            assert!(
                ids == vec![0, 4, 2] || ids == vec![2, 4, 0] || ids == vec![1, 4, 3] || ids == vec![3, 4, 1],
                "unexpected join {:?}",
                ids
            );
        }
    }

    #[test]
    fn test_anti_chimera_guards_reject_depth_tnf_and_conflict() {
        let k = 21usize;
        let km1 = k - 1;
        let rep = make_dna(333, 250);
        let mut u0 = make_gc_biased_dna(31, 1500, 70);
        u0.extend_from_slice(&rep[..km1]);
        let mut u1 = rep[rep.len() - km1..].to_vec();
        u1.extend_from_slice(&make_gc_biased_dna(32, 1500, 30));
        let mut u2 = make_gc_biased_dna(33, 1500, 70);
        u2.extend_from_slice(&rep[..km1]);
        let mut u3 = rep[rep.len() - km1..].to_vec();
        u3.extend_from_slice(&make_gc_biased_dna(34, 1500, 70));

        let mut adj = vec![Vec::new(); 10];
        let mut add_e = |a: u32, b: u32| {
            adj[a as usize].push(b);
            adj[b as usize].push(a);
        };
        add_e(pe_exit_end(0, false), pe_entry_end(4, false));
        add_e(pe_exit_end(2, false), pe_entry_end(4, false));
        add_e(pe_exit_end(4, false), pe_entry_end(1, false));
        add_e(pe_exit_end(4, false), pe_entry_end(3, false));

        let mut pe_links = HashMap::new();
        pe_links.insert(lk(pe_exit_end(0, false), pe_entry_end(1, false)), 10);
        pe_links.insert(lk(pe_exit_end(2, false), pe_entry_end(3, false)), 10);

        let g = PeGraph {
            k,
            unitig_seq: vec![u0.clone(), u1.clone(), u2.clone(), u3.clone(), rep],
            unitig_cov: vec![30.0, 30.0, 25.0, 8.0, 60.0],
            adj,
            pe_links,
        };
        let ctgs = vec![
            PeContig { name: "c0".into(), seq: u0, nodes: vec![(0, false)], ovls: vec![], cov: 30.0, is_circ: false, meta_idx: 0 },
            PeContig { name: "c1".into(), seq: u1, nodes: vec![(1, false)], ovls: vec![], cov: 30.0, is_circ: false, meta_idx: 1 },
            PeContig { name: "c2".into(), seq: u2, nodes: vec![(2, false)], ovls: vec![], cov: 25.0, is_circ: false, meta_idx: 2 },
            PeContig { name: "c3".into(), seq: u3, nodes: vec![(3, false)], ovls: vec![], cov: 8.0, is_circ: false, meta_idx: 3 },
        ];
        let closer: Option<fn(&[(Vec<u8>, Vec<u8>)]) -> Vec<Option<(usize, Vec<u8>, usize)>>> = None;
        let (out, st) = resolve_pe_repeat_bridges(&g, &ctgs, &PeScaffoldOpts::default(), closer);
        assert_eq!(out.len(), 4, "both TNF-mismatched and depth-mismatched chimeras MUST be rejected");
        assert_eq!(st.joins_gfa_pe, 0);
        assert_eq!(st.rejected_tnf, 1);
        assert_eq!(st.rejected_depth, 1);
    }

    #[test]
    fn test_deadend_exact_overlap_and_read_backed_closure_zero_ns() {
        let k = 21usize;
        let full = make_dna(555, 2500);
        let s0 = full[0..1000].to_vec();
        let s1 = full[980..1600].to_vec();
        let s2 = full[1600..2000].to_vec();
        let s3 = full[2040..2500].to_vec();
        let gap_seq = full[2000..2040].to_vec();

        let mut pe_links = HashMap::new();
        pe_links.insert(lk(pe_exit_end(0, false), pe_entry_end(1, false)), 5);
        pe_links.insert(lk(pe_exit_end(2, false), pe_entry_end(3, false)), 4);

        let g = PeGraph {
            k,
            unitig_seq: vec![s0.clone(), s1.clone(), s2.clone(), s3.clone()],
            unitig_cov: vec![6.0, 6.0, 6.0, 6.0],
            adj: vec![Vec::new(); 8],
            pe_links,
        };
        let ctgs = vec![
            PeContig { name: "c0".into(), seq: s0, nodes: vec![(0, false)], ovls: vec![], cov: 6.0, is_circ: false, meta_idx: 0 },
            PeContig { name: "c1".into(), seq: s1, nodes: vec![(1, false)], ovls: vec![], cov: 6.0, is_circ: false, meta_idx: 1 },
            PeContig { name: "c2".into(), seq: s2, nodes: vec![(2, false)], ovls: vec![], cov: 6.0, is_circ: false, meta_idx: 2 },
            PeContig { name: "c3".into(), seq: s3, nodes: vec![(3, false)], ovls: vec![], cov: 6.0, is_circ: false, meta_idx: 3 },
        ];
        let closer = |gaps: &[(Vec<u8>, Vec<u8>)]| -> Vec<Option<(usize, Vec<u8>, usize)>> {
            gaps.iter().map(|(l, _)| Some((l.len(), gap_seq.clone(), 0))).collect()
        };
        let (out, st) = resolve_pe_repeat_bridges(&g, &ctgs, &PeScaffoldOpts::default(), Some(closer));
        assert_eq!(st.joins_deadend_ovl, 1);
        assert_eq!(st.joins_deadend_read, 1);
        assert_eq!(out.len(), 2);
        assert!(out.iter().any(|c| c.seq == full[0..1600]));
        assert!(out.iter().any(|c| c.seq == full[1600..2500]));
        assert!(out.iter().all(|c| !c.seq.contains(&4)), "ZERO N bases allowed!");
    }

    #[test]
    fn test_singleton_repeat_contig_inside_2x2_does_not_block_bipartite_bridge() {
        let k = 21usize;
        let km1 = k - 1;
        let rep = make_dna(888, 350);
        let mut u0 = make_dna(401, 1500);
        u0.extend_from_slice(&rep[..km1]);
        let mut u1 = make_dna(402, 1500);
        u1.extend_from_slice(&rep[..km1]);
        let mut u2 = rep[rep.len() - km1..].to_vec();
        u2.extend_from_slice(&make_dna(501, 1500));
        let mut u3 = rep[rep.len() - km1..].to_vec();
        u3.extend_from_slice(&make_dna(502, 1500));

        let mut adj = vec![Vec::new(); 10];
        let mut add_e = |a: u32, b: u32| {
            adj[a as usize].push(b);
            adj[b as usize].push(a);
        };
        add_e(pe_exit_end(0, false), pe_entry_end(4, false));
        add_e(pe_exit_end(1, false), pe_entry_end(4, false));
        add_e(pe_exit_end(4, false), pe_entry_end(2, false));
        add_e(pe_exit_end(4, false), pe_entry_end(3, false));

        // Repeat u4 ALSO appears as singleton contig c4 with 20 PE pairs to every flank (higher than the 8 spanning pairs!)
        let mut pe_links = HashMap::new();
        pe_links.insert(lk(pe_exit_end(0, false), pe_entry_end(4, false)), 20);
        pe_links.insert(lk(pe_exit_end(1, false), pe_entry_end(4, false)), 20);
        pe_links.insert(lk(pe_exit_end(4, false), pe_entry_end(2, false)), 20);
        pe_links.insert(lk(pe_exit_end(4, false), pe_entry_end(3, false)), 20);
        pe_links.insert(lk(pe_exit_end(0, false), pe_entry_end(2, false)), 8);
        pe_links.insert(lk(pe_exit_end(1, false), pe_entry_end(3, false)), 7);

        let g = PeGraph {
            k,
            unitig_seq: vec![u0.clone(), u1.clone(), u2.clone(), u3.clone(), rep.clone()],
            unitig_cov: vec![30.0, 30.0, 30.0, 30.0, 60.0],
            adj,
            pe_links,
        };
        let ctgs = vec![
            PeContig { name: "c0".into(), seq: u0, nodes: vec![(0, false)], ovls: vec![], cov: 30.0, is_circ: false, meta_idx: 0 },
            PeContig { name: "c1".into(), seq: u1, nodes: vec![(1, false)], ovls: vec![], cov: 30.0, is_circ: false, meta_idx: 1 },
            PeContig { name: "c2".into(), seq: u2, nodes: vec![(2, false)], ovls: vec![], cov: 30.0, is_circ: false, meta_idx: 2 },
            PeContig { name: "c3".into(), seq: u3, nodes: vec![(3, false)], ovls: vec![], cov: 30.0, is_circ: false, meta_idx: 3 },
            PeContig { name: "ctg_rep".into(), seq: rep, nodes: vec![(4, false)], ovls: vec![], cov: 60.0, is_circ: false, meta_idx: 4 },
        ];
        let closer: Option<fn(&[(Vec<u8>, Vec<u8>)]) -> Vec<Option<(usize, Vec<u8>, usize)>>> = None;
        let (out, st) = resolve_pe_repeat_bridges(&g, &ctgs, &PeScaffoldOpts::default(), closer);
        assert_eq!(st.joins_gfa_pe, 2, "singleton repeat contig ctg_rep MUST NOT block 2x2 PE bridges!");
        assert_eq!(out.len(), 3); // 2 merged full chromosomes + untouched singleton ctg_rep (filtered/deduped downstream)
    }
    #[test]
    fn test_lowcov_pe_chain_mutual_exclusive_ovl_gfa_and_anti_chimera_vetoes() {
        let k = 59usize;
        let km1 = k - 1;

        // 1) Dead-end pair of low-depth (3.0x) islands (350bp, 420bp) with 1 mutual-exclusive PE link
        //    and exact 28bp suffix-prefix overlap: untouched by default, chained cleanly with enable_lowcov_pe_chain=true!
        let full = make_dna(9901, 742);
        let s0 = full[..350].to_vec();
        let s1 = full[322..].to_vec(); // exact 28bp overlap with tail of s0!
        // 2) Repeat-conflict pair (3.0x islands 360bp, 380bp) with 1 PE link between them PLUS 1 hidden raw PE link to unitig 4 -> MUST VETO!
        let full_bad = make_dna(9902, 712);
        let s2 = full_bad[..360].to_vec();
        let s3 = full_bad[332..].to_vec();
        let s_extra = make_dna(9903, 180); // unindexed (<200bp) hidden competing unitig!
        // 3) Depth-mismatch pair (2.0x vs 5.0x = 2.5x > 1.8x) with exact 28bp overlap -> MUST VETO!
        let full_dm = make_dna(9904, 720);
        let s5 = full_dm[..360].to_vec();
        let s6 = full_dm[332..].to_vec();
        // 4) Non-repeat GFA-linked low-depth pair (4.0x islands 340bp -> mid 160bp (4.2x) -> 410bp) with 2 mutual-exclusive PE links -> CHAINED!
        let full_gfa = make_dna(9905, 870);
        let s7 = full_gfa[..340].to_vec();
        let s8 = full_gfa[340 - km1..340 - km1 + 160].to_vec();
        let s9 = full_gfa[340 - km1 + 160 - km1..].to_vec();

        let unitig_seq = vec![s0.clone(), s1.clone(), s2.clone(), s3.clone(), s_extra, s5.clone(), s6.clone(), s7.clone(), s8.clone(), s9.clone()];
        let unitig_cov = vec![3.0, 3.2, 3.0, 3.1, 3.0, 2.0, 5.0, 4.0, 4.2, 3.8];
        let mut adj = vec![Vec::new(); 20];
        // GFA edges for pair 4: 7 -> 8 -> 9
        adj[pe_exit_end(7, false) as usize].push(pe_entry_end(8, false));
        adj[pe_entry_end(8, false) as usize].push(pe_exit_end(7, false));
        adj[pe_exit_end(8, false) as usize].push(pe_entry_end(9, false));
        adj[pe_entry_end(9, false) as usize].push(pe_exit_end(8, false));

        let mut pe_links = HashMap::new();
        let mut add_pe = |ea: u32, eb: u32, c: u32| {
            let key = if ea < eb { ((ea as u64) << 32) | eb as u64 } else { ((eb as u64) << 32) | ea as u64 };
            pe_links.insert(key, c);
        };
        add_pe(pe_exit_end(0, false), pe_entry_end(1, false), 1); // 1 mutual-exclusive PE pair
        add_pe(pe_exit_end(2, false), pe_entry_end(3, false), 1);
        add_pe(pe_exit_end(2, false), pe_entry_end(4, false), 1); // hidden raw conflict to u4!
        add_pe(pe_exit_end(5, false), pe_entry_end(6, false), 2); // depth mismatch 2.0 vs 5.0!
        add_pe(pe_exit_end(7, false), pe_entry_end(9, false), 2); // 2 mutual-exclusive PE pairs across GFA mid u8

        let pg = PeGraph { k, unitig_seq, unitig_cov, adj, pe_links };
        let mk_c = |idx: usize, u: u32, s: &Vec<u8>, cov: f64| PeContig {
            name: format!("c{}", idx),
            seq: s.clone(),
            nodes: vec![(u, false)],
            ovls: Vec::new(),
            cov,
            is_circ: false,
            meta_idx: idx,
        };
        let ctgs = vec![
            mk_c(0, 0, &s0, 3.0),
            mk_c(1, 1, &s1, 3.2),
            mk_c(2, 2, &s2, 3.0),
            mk_c(3, 3, &s3, 3.1),
            mk_c(4, 5, &s5, 2.0),
            mk_c(5, 6, &s6, 5.0),
            mk_c(6, 7, &s7, 4.0),
            mk_c(7, 9, &s9, 3.8),
        ];

        let no_closer: Option<fn(&[(Vec<u8>, Vec<u8>)]) -> Vec<Option<(usize, Vec<u8>, usize)>>> = None;

        // Default opts: enable_lowcov_pe_chain=false -> 0 joins!
        let (out_def, st_def) = resolve_pe_repeat_bridges(&pg, &ctgs, &PeScaffoldOpts::default(), no_closer);
        assert_eq!(out_def.len(), 8);
        assert_eq!(st_def.joins_lowcov_ovl + st_def.joins_lowcov_gfa + st_def.joins_lowcov_read, 0);

        // Opt-in enable_lowcov_pe_chain=true -> exact 2 clean joins (pair 1 via ovl, pair 4 via GFA); pairs 2 & 3 VETOED!
        let mut opts_lc = PeScaffoldOpts::default();
        opts_lc.enable_lowcov_pe_chain = true;
        let (out_lc, st_lc) = resolve_pe_repeat_bridges(&pg, &ctgs, &opts_lc, no_closer);
        assert_eq!(st_lc.joins_lowcov_ovl, 1, "1-pair mutual-exclusive dead-end ovl must join");
        assert_eq!(st_lc.joins_lowcov_gfa, 1, "2-pair mutual-exclusive non-repeat GFA bridge must join");
        assert_eq!(out_lc.len(), 6, "conflict pair (u2/u3) and depth-mismatch pair (u5/u6) must stay unjoined!");
        assert!(out_lc.iter().any(|c| c.seq == full), "exact zero-N sequence reconstruction for 1-pair ovl join");
        assert!(out_lc.iter().any(|c| c.seq == full_gfa), "exact zero-N sequence reconstruction for 2-pair GFA join");
    }

}
