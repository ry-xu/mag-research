// unified_flow.rs: Unified v4 Per-Bin Multi-Owner Flow & Sub-1kb Path Resolver (`bm-graph-unified`)
// Pure std-only Rust, zero external crates, 100% #C58 bit-exact deterministic (1t == 4t).
//
// Wire contracts (locked in the unified Python schema, git 62e2adf2; not included):
//   1. `soft_bins.tsv`      (5-col wide or 4-col legacy/long): multi-owner probs + flow-conserved copy_est
//   2. `fork_priors.tsv`    (10-col strand-canonical): Mode A GFA walk priors + Mode B lowercase patch / OVL:<n>
//   3. `unitig_emb.bin`     (`b"UEMB"` binary float32 slab): graded metric embeddings for S=1 repeat flow
//   4. `strain_neg_pairs.tsv` (7-col canonical): BubbleClass::StrainDiff (`g_nb >= max(crit, min_g)`)
//   5. Outputs: `resolved_bins/bin<id>.fa`, `contigs.fa`, `contigs.paths.tsv`, `contigs.cov.tsv`,
//               `strain_neg_pairs.tsv`, `unified_flow_stats.json`
//
// Forensics & #827 First-Principles Upgrades:
//   - Fix Drop #2: never amputate single-owner unitigs (`p_b >= 0.20` OR `copy_est >= 0.5` OR sole owner).
//   - Fix Drop #3: NO unconstrained 128-hop BFS flood stealing foreign <1 kb unitigs. Unowned <1 kb
//     connectors allowed strictly under non-hub (`deg<=2`), depth (`<=3.5*bcov`), 2-sided bin-owned flank
//     lookahead (`<=2` hops).
//   - Multi-owner copy firewall: unitigs with explicit owners are strictly forbidden to third bins not
//     in their owner set (except sister-strain shared anchors from `m3.bubbles`).
//   - #827 Idea #2 (`--comp-repeat-flow`, ablation switch `--no-comp-repeat-flow`):
//     Composition / GC% / 136-TNF / graded `--unitig-emb` bipartite repeat resolution across multi-entry
//     repeats (`2x2..8x8`) with unilateral `>=2.5 kb` flanking context aggregation & additive depth flow
//     conservation (`d_R ~ sum d_I`), unlocking S=1 tied-depth repeat resolution with 0 exact read bridges!
//   - Sub-1kb (`>=250 bp`) unitigs retained as seeds and output, tracking exact `lt1k_unitig_bp` per bin.

use crate::graph::Graph;
use crate::m3_m5::{
    build_elinks, nb2_node_deviance, node_read_depth, pair_link_nodes, recent_link_support,
    verify_circular_replicon, BubbleClass, M3Result,
};
use crate::paths::{entry_end, exit_end, Mapped};
use crate::softflow::{emb_cos, SoftFlowData};
use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::time::Instant;

const DNA_UPPER: [u8; 4] = [b'A', b'C', b'G', b'T'];

#[inline]
pub fn codes_to_ascii_upper(codes: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(codes.len());
    for &c in codes {
        out.push(if c < 4 { DNA_UPPER[c as usize] } else { b'N' });
    }
    out
}

#[inline]
pub fn rc_ascii_preserve_case(seq: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(seq.len());
    for &b in seq.iter().rev() {
        out.push(match b {
            b'A' => b'T',
            b'C' => b'G',
            b'G' => b'C',
            b'T' => b'A',
            b'a' => b't',
            b'c' => b'g',
            b'g' => b'c',
            b't' => b'a',
            b'N' => b'N',
            b'n' => b'n',
            other => other,
        });
    }
    out
}

pub fn write_ascii_fasta(path: &str, recs: &[(String, Vec<u8>)]) {
    let f = File::create(path).unwrap_or_else(|e| panic!("cannot create {}: {}", path, e));
    let mut w = BufWriter::new(f);
    for (name, seq) in recs {
        writeln!(w, ">{}", name).unwrap();
        for chunk in seq.chunks(80) {
            w.write_all(chunk).unwrap();
            w.write_all(b"\n").unwrap();
        }
    }
    w.flush().unwrap();
}

#[inline]
pub fn parse_uid_tok(s: &str) -> Option<u32> {
    let t = s.trim();
    if t.is_empty() || t == "." || t == "-" {
        return None;
    }
    let digits = match t.as_bytes()[0] {
        b'u' | b'U' | b'n' | b'N' => &t[1..],
        _ => t,
    };
    digits.parse::<u32>().ok()
}

#[inline]
pub fn parse_oriented_uid(s: &str) -> Option<(u32, bool)> {
    let t = s.trim();
    if t.len() < 2 {
        return None;
    }
    let last = *t.as_bytes().last()?;
    let rev = match last {
        b'+' => false,
        b'-' => true,
        _ => return None,
    };
    let u = parse_uid_tok(&t[..t.len() - 1])?;
    Some((u, rev))
}

#[inline]
fn parse_orient_char(s: &str) -> Option<bool> {
    match s.trim() {
        "+" => Some(false),
        "-" => Some(true),
        _ => None,
    }
}

/// Canonical 4-mer (136-dim TNF) lookup table for 2-bit DNA (`0=A,1=C,2=G,3=T`).
fn build_tnf136_lut() -> [u8; 256] {
    let mut lut = [0u8; 256];
    let mut map = [255u8; 256];
    let mut next_id = 0u8;
    for x in 0..256usize {
        let rc = ((3 - (x & 3)) << 6)
            | ((3 - ((x >> 2) & 3)) << 4)
            | ((3 - ((x >> 4) & 3)) << 2)
            | (3 - ((x >> 6) & 3));
        let canon = x.min(rc);
        if map[canon] == 255 {
            map[canon] = next_id;
            next_id += 1;
        }
        lut[x] = map[canon];
    }
    debug_assert_eq!(next_id, 136);
    lut
}

fn add_seq_to_tnf_and_gc(seq: &[u8], lut: &[u8; 256], tnf: &mut [f32; 136]) -> (usize, usize) {
    let mut gc = 0usize;
    let mut valid = 0usize;
    let mut k4 = 0usize;
    let mut run = 0usize;
    for &b in seq {
        if b < 4 {
            valid += 1;
            if b == 1 || b == 2 {
                gc += 1;
            }
            k4 = ((k4 << 2) | (b as usize)) & 0xff;
            run += 1;
            if run >= 4 {
                tnf[lut[k4] as usize] += 1.0;
            }
        } else {
            run = 0;
        }
    }
    (gc, valid)
}

#[derive(Clone)]
struct FlankProfile {
    entry_u: u32,
    entry_rev: bool,
    nodes: Vec<u32>,
    bp: usize,
    gc_frac: f64,
    cov: f64,
    tnf: [f32; 136],
    tnf_norm: f32,
    emb: Vec<f32>,
    emb_bp: usize,
}

fn finalize_flank_profile(
    entry_u: u32,
    entry_rev: bool,
    nodes: Vec<u32>,
    g: &Graph,
    m: &Mapped,
    sf: &SoftFlowData,
    lut: &[u8; 256],
    rl: f64,
) -> FlankProfile {
    let mut tnf = [0.0f32; 136];
    let mut tot_gc = 0usize;
    let mut tot_bp = 0usize;
    let mut cov_num = 0.0f64;
    let mut emb = if sf.has_emb && sf.dim > 0 { vec![0.0f32; sf.dim] } else { Vec::new() };
    let mut emb_bp = 0usize;
    for &u in &nodes {
        let ui = u as usize;
        let nd = &g.nodes[ui];
        let (gc, val) = add_seq_to_tnf_and_gc(&nd.seq, lut, &mut tnf);
        tot_gc += gc;
        tot_bp += val;
        cov_num += node_read_depth(g, m, ui, rl) * (nd.len() as f64);
        if !emb.is_empty() && sf.emb[ui].len() == sf.dim {
            let w = nd.len() as f32;
            for (dst, &v) in emb.iter_mut().zip(sf.emb[ui].iter()) {
                *dst += w * v;
            }
            emb_bp += nd.len();
        }
    }
    let tnf_norm = tnf.iter().map(|&x| x * x).sum::<f32>().sqrt();
    if emb_bp > 0 {
        let en = emb.iter().map(|&x| x * x).sum::<f32>().sqrt();
        if en > 1e-9 {
            for x in &mut emb {
                *x /= en;
            }
        } else {
            emb.clear();
            emb_bp = 0;
        }
    } else {
        emb.clear();
    }
    let gc_frac = if tot_bp > 0 { tot_gc as f64 / tot_bp as f64 } else { 0.5 };
    let cov = if tot_bp > 0 { cov_num / tot_bp as f64 } else { 0.0 };
    FlankProfile {
        entry_u,
        entry_rev,
        nodes,
        bp: tot_bp,
        gc_frac,
        cov,
        tnf,
        tnf_norm,
        emb,
        emb_bp,
    }
}

/// Aggregate unilateral flanking walk context (`>= target_bp`, up to `max_hops`) walking AWAY from `forbid_u`.
fn collect_flank_away(
    g: &Graph,
    m: &Mapped,
    sf: &SoftFlowData,
    lut: &[u8; 256],
    start_u: u32,
    start_away_rev: bool,
    forbid_u: u32,
    rl: f64,
    target_bp: usize,
) -> FlankProfile {
    let mut nodes: Vec<u32> = Vec::with_capacity(8);
    let mut seen: HashSet<u32> = HashSet::new();
    seen.insert(forbid_u);
    let mut cur = (start_u, start_away_rev);
    let mut acc_bp = 0usize;
    for _ in 0..16 {
        if seen.contains(&cur.0) || !g.nodes[cur.0 as usize].alive {
            break;
        }
        seen.insert(cur.0);
        nodes.push(cur.0);
        acc_bp += g.nodes[cur.0 as usize].len();
        if acc_bp >= target_bp {
            break;
        }
        let ee = exit_end(cur.0, cur.1) as usize;
        // Walk along unique non-forbidden continuation (or strongly dominant depth/len branch if degree <= 2)
        let mut nexts: Vec<(u32, bool)> = Vec::new();
        for &ne in &g.adj[ee] {
            let nu = ne >> 1;
            let nr = (ne & 1) == 1;
            if !seen.contains(&nu) && g.nodes[nu as usize].alive {
                nexts.push((nu, nr));
            }
        }
        if nexts.len() == 1 {
            cur = nexts[0];
        } else {
            break;
        }
    }
    finalize_flank_profile(start_u, start_away_rev, nodes, g, m, sf, lut, rl)
}

/// Aggregate incoming flanking context directly from our already-assembled `steps` tail (`>= target_bp`).
fn collect_flank_from_steps(
    g: &Graph,
    m: &Mapped,
    sf: &SoftFlowData,
    lut: &[u8; 256],
    steps: &[WalkStep],
    rl: f64,
    target_bp: usize,
) -> FlankProfile {
    let mut nodes: Vec<u32> = Vec::with_capacity(8);
    let mut seen: HashSet<u32> = HashSet::new();
    let mut acc_bp = 0usize;
    for st in steps.iter().rev() {
        if seen.insert(st.u) {
            nodes.push(st.u);
            acc_bp += g.nodes[st.u as usize].len();
            if acc_bp >= target_bp {
                break;
            }
        }
    }
    let last = steps.last().unwrap();
    finalize_flank_profile(last.u, last.rev, nodes, g, m, sf, lut, rl)
}

fn flank_pair_affinity(
    m: &Mapped,
    a: &FlankProfile,
    b: &FlankProfile,
) -> (f64, f64, f64, Option<f64>) {
    // 1. GC distance
    let gc_diff = (a.gc_frac - b.gc_frac).abs();
    let gc_score = (-((gc_diff / 0.05).powi(2))).exp();
    // 2. 136-dim canonical TNF cosine
    let tnf_sim = if a.tnf_norm > 1e-6 && b.tnf_norm > 1e-6 {
        let mut dot = 0.0f32;
        for i in 0..136 {
            dot += a.tnf[i] * b.tnf[i];
        }
        (dot / (a.tnf_norm * b.tnf_norm)) as f64
    } else {
        0.5
    };
    // 3. Graded embedding cosine similarity (if `--unitig-emb` loaded on both flanks)
    let emb_sim_opt = if !a.emb.is_empty() && !b.emb.is_empty() {
        emb_cos(&a.emb, &b.emb).map(|x| x as f64)
    } else {
        None
    };
    // 4. Composition similarity (embedding + GC + TNF)
    let comp_sim = if let Some(es) = emb_sim_opt {
        0.45 * es + 0.30 * gc_score + 0.25 * tnf_sim
    } else {
        0.55 * gc_score + 0.45 * tnf_sim
    };
    // 5. Depth ratio compatibility
    let depth_compat = if a.cov > 0.2 && b.cov > 0.2 {
        (a.cov.min(b.cov) / a.cov.max(b.cov)).clamp(0.05, 1.0)
    } else {
        0.5
    };
    // 6. Cross-flank PE link support
    let mut pe_tot = 0u32;
    for &u in &a.nodes {
        for &v in &b.nodes {
            pe_tot = pe_tot.saturating_add(pair_link_nodes(m, u, v));
        }
    }
    let score = 3.0 * comp_sim + 1.5 * depth_compat + 2.0 * (1.0 + pe_tot as f64).ln();
    (score, gc_diff, tnf_sim, emb_sim_opt)
}

#[derive(Clone, Debug, PartialEq)]
pub struct ForkPrior {
    pub u_in: u32,
    pub rev_in: bool,
    pub u_out: u32,
    pub rev_out: bool,
    pub mid: Vec<(u32, bool)>,
    pub patch_seq: Option<Vec<u8>>, // verbatim lowercase [acgtn]+ for Mode B gap closure
    pub ovl_bp: Option<usize>,      // OVL:<n> for Mode B exact sub-k overlap closure
    pub weight: f64,
    pub source: String,
    pub bin_id: Option<i32>,
    pub gap_bp: i32,
}

impl ForkPrior {
    #[inline]
    pub fn is_mode_b(&self) -> bool {
        self.patch_seq.is_some() || self.ovl_bp.is_some()
    }

    pub fn rc(&self) -> Self {
        let rev_mid: Vec<(u32, bool)> = self.mid.iter().rev().map(|&(u, r)| (u, !r)).collect();
        let rev_patch = self.patch_seq.as_ref().map(|p| rc_ascii_preserve_case(p));
        Self {
            u_in: self.u_out,
            rev_in: !self.rev_out,
            u_out: self.u_in,
            rev_out: !self.rev_in,
            mid: rev_mid,
            patch_seq: rev_patch,
            ovl_bp: self.ovl_bp,
            weight: self.weight,
            source: self.source.clone(),
            bin_id: self.bin_id,
            gap_bp: self.gap_bp,
        }
    }
}

#[derive(Default)]
pub struct ForkPriorIndex {
    pub by_in: HashMap<(u32, bool), Vec<ForkPrior>>,
    pub n_loaded: usize,
    pub n_mode_a: usize,
    pub n_mode_b: usize,
}

impl ForkPriorIndex {
    pub fn empty() -> Self {
        Self::default()
    }

    pub fn from_priors(priors: Vec<ForkPrior>) -> Self {
        let mut idx = Self::default();
        type Key = (u32, bool, u32, bool, Vec<(u32, bool)>, Option<i32>, bool);
        let mut best: HashMap<Key, ForkPrior> = HashMap::new();
        for p in priors {
            idx.n_loaded += 1;
            if p.is_mode_b() {
                idx.n_mode_b += 1;
            } else {
                idx.n_mode_a += 1;
            }
            let rcp = p.rc();
            for cand in [p, rcp] {
                let k: Key = (
                    cand.u_in,
                    cand.rev_in,
                    cand.u_out,
                    cand.rev_out,
                    cand.mid.clone(),
                    cand.bin_id,
                    cand.is_mode_b(),
                );
                match best.get_mut(&k) {
                    Some(prev) => {
                        if cand.weight > prev.weight {
                            *prev = cand;
                        }
                    }
                    None => {
                        best.insert(k, cand);
                    }
                }
            }
        }
        for (_, p) in best {
            idx.by_in.entry((p.u_in, p.rev_in)).or_default().push(p);
        }
        for v in idx.by_in.values_mut() {
            v.sort_by(|a, b| {
                b.weight
                    .total_cmp(&a.weight)
                    .then_with(|| a.u_out.cmp(&b.u_out))
                    .then_with(|| a.rev_out.cmp(&b.rev_out))
                    .then_with(|| a.mid.cmp(&b.mid))
                    .then_with(|| a.bin_id.cmp(&b.bin_id))
                    .then_with(|| a.source.cmp(&b.source))
            });
        }
        idx
    }
}

/// Load `fork_priors.tsv` (10-col `schema.py` contract; also tolerates 6..9 cols).
/// Automatically indexes both forward and RC orientations with `#C58` deterministic ordering.
pub fn load_fork_priors(path: &str, nn: usize) -> ForkPriorIndex {
    let f = File::open(path).unwrap_or_else(|e| panic!("cannot open --fork-priors {}: {}", path, e));
    let reader = BufReader::new(f);
    let mut parsed: Vec<ForkPrior> = Vec::new();
    for (lno, line_res) in reader.lines().enumerate() {
        let line = line_res.unwrap();
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let cols: Vec<&str> = trimmed.split('\t').collect();
        if lno == 0 && (cols[0].eq_ignore_ascii_case("u_in") || cols[0].eq_ignore_ascii_case("u1")) {
            continue;
        }
        if cols.len() < 7 {
            continue;
        }
        let Some(u_in) = parse_uid_tok(cols[0]) else { continue };
        let Some(rev_in) = parse_orient_char(cols[1]) else { continue };
        let Some(u_out) = parse_uid_tok(cols[2]) else { continue };
        let Some(rev_out) = parse_orient_char(cols[3]) else { continue };
        if (u_in as usize) >= nn || (u_out as usize) >= nn {
            continue;
        }
        let mid_raw = cols[4].trim();
        let mut mid: Vec<(u32, bool)> = Vec::new();
        let mut mid_ok = true;
        if !mid_raw.is_empty() && mid_raw != "." && mid_raw != "-" {
            for tok in mid_raw.split(',') {
                let tt = tok.trim();
                if tt.is_empty() {
                    continue;
                }
                match parse_oriented_uid(tt) {
                    Some((mu, mr)) if (mu as usize) < nn => mid.push((mu, mr)),
                    _ => {
                        mid_ok = false;
                        break;
                    }
                }
            }
        }
        if !mid_ok {
            continue;
        }
        let patch_raw = cols[5].trim();
        let mut patch_seq: Option<Vec<u8>> = None;
        let mut ovl_bp: Option<usize> = None;
        if !patch_raw.is_empty() && patch_raw != "." && patch_raw != "-" {
            if let Some(rest) = patch_raw.strip_prefix("OVL:") {
                if let Ok(ov) = rest.parse::<usize>() {
                    if ov > 0 {
                        ovl_bp = Some(ov);
                    }
                } else {
                    continue;
                }
            } else {
                let valid = patch_raw
                    .bytes()
                    .all(|b| matches!(b, b'a' | b'c' | b'g' | b't' | b'n' | b'N'));
                if !valid {
                    continue;
                }
                patch_seq = Some(patch_raw.as_bytes().to_vec());
            }
        }
        let weight: f64 = match cols[6].trim().parse::<f64>() {
            Ok(w) if w.is_finite() && w > 0.0 => w,
            _ => continue,
        };
        let source = cols.get(7).map(|s| s.trim()).unwrap_or("unknown").to_string();
        if source.starts_with("xcohort_gfa") && (patch_seq.is_some() || ovl_bp.is_some()) {
            continue;
        }
        let bin_id = cols.get(8).and_then(|s| {
            let t = s.trim();
            if t.is_empty() || t == "." || t == "-" {
                None
            } else {
                t.parse::<i32>().ok().filter(|&b| b >= 0)
            }
        });
        let gap_bp = cols
            .get(9)
            .and_then(|s| s.trim().parse::<i32>().ok())
            .unwrap_or(0);
        parsed.push(ForkPrior {
            u_in,
            rev_in,
            u_out,
            rev_out,
            mid,
            patch_seq,
            ovl_bp,
            weight,
            source,
            bin_id,
            gap_bp,
        });
    }
    ForkPriorIndex::from_priors(parsed)
}

/// Emit `strain_neg_pairs.tsv` matching the unified schema's STRAIN_NEG_PAIRS_HEADER.
/// Filters strictly to `BubbleClass::StrainDiff` with `g_nb >= max(crit, min_g)` (default `min_g = 20.0`,
/// preventing weak `g_nb=11..19` pairs from over-splitting clean HQ genomes per #828).
pub fn emit_strain_neg_pairs(m3: &M3Result, path: &str, min_g: f64) -> usize {
    let mut best: HashMap<(u32, u32), (f64, f64, f64, String)> = HashMap::new();
    for b in &m3.bubbles {
        let thresh = b.crit.max(min_g);
        if b.class != BubbleClass::StrainDiff || b.v1 == b.v2 || b.g_nb < thresh {
            continue;
        }
        let (u1, u2) = if b.v1 < b.v2 { (b.v1, b.v2) } else { (b.v2, b.v1) };
        let w = b.g_nb.max(1.0);
        let anc = format!("u{},u{}", b.left_end >> 1, b.right_end >> 1);
        match best.get_mut(&(u1, u2)) {
            Some(prev) => {
                if w > prev.0 || (w == prev.0 && anc < prev.3) {
                    *prev = (w, b.g_nb, b.crit, anc);
                }
            }
            None => {
                best.insert((u1, u2), (w, b.g_nb, b.crit, anc));
            }
        }
    }
    let mut keys: Vec<(u32, u32)> = best.keys().copied().collect();
    keys.sort_unstable();
    let f = File::create(path).unwrap_or_else(|e| panic!("cannot create {}: {}", path, e));
    let mut bw = BufWriter::new(f);
    writeln!(bw, "u1\tu2\tweight\tsource\tg_nb\tcrit\tanchors").unwrap();
    for &(u1, u2) in &keys {
        let (w, g_nb, crit, ref anc) = best[&(u1, u2)];
        writeln!(
            bw,
            "u{}\tu{}\t{:.4}\tbubble_lrt_strain_diff\t{:.4}\t{:.4}\t{}",
            u1, u2, w, g_nb, crit, anc
        )
        .unwrap();
    }
    bw.flush().unwrap();
    keys.len()
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum JoinKind {
    Start,
    Gfa(usize),
    Overlap(usize),
    Patch(Vec<u8>),
}

impl JoinKind {
    fn rc(&self) -> Self {
        match self {
            JoinKind::Start => JoinKind::Start,
            JoinKind::Gfa(ov) => JoinKind::Gfa(*ov),
            JoinKind::Overlap(ov) => JoinKind::Overlap(*ov),
            JoinKind::Patch(p) => JoinKind::Patch(rc_ascii_preserve_case(p)),
        }
    }
}

#[derive(Clone, Debug)]
struct WalkStep {
    u: u32,
    rev: bool,
    join: JoinKind,
}

fn rc_walk_steps(steps: &[WalkStep]) -> Vec<WalkStep> {
    if steps.is_empty() {
        return Vec::new();
    }
    let n = steps.len();
    let mut out = Vec::with_capacity(n);
    out.push(WalkStep {
        u: steps[n - 1].u,
        rev: !steps[n - 1].rev,
        join: JoinKind::Start,
    });
    for i in (0..n - 1).rev() {
        out.push(WalkStep {
            u: steps[i].u,
            rev: !steps[i].rev,
            join: steps[i + 1].join.rc(),
        });
    }
    out
}

fn assemble_steps_ascii(g: &Graph, steps: &[WalkStep]) -> Vec<u8> {
    let mut seq: Vec<u8> = Vec::new();
    for (i, st) in steps.iter().enumerate() {
        let useq = codes_to_ascii_upper(&g.oseq(st.u as usize, st.rev));
        if i == 0 {
            seq.extend_from_slice(&useq);
        } else {
            match &st.join {
                JoinKind::Start => seq.extend_from_slice(&useq),
                JoinKind::Gfa(ov) | JoinKind::Overlap(ov) => {
                    let trim = (*ov).min(useq.len());
                    seq.extend_from_slice(&useq[trim..]);
                }
                JoinKind::Patch(p) => {
                    seq.extend_from_slice(p);
                    seq.extend_from_slice(&useq);
                }
            }
        }
    }
    seq
}

pub struct UnifiedFlowOpts {
    pub min_out: usize,
    pub threads: usize,
    pub comp_repeat_flow: bool,
    pub strain_neg_min_g: f64,
}

impl Default for UnifiedFlowOpts {
    fn default() -> Self {
        Self {
            min_out: 250,
            threads: 1,
            comp_repeat_flow: true,
            strain_neg_min_g: 20.0,
        }
    }
}

pub struct UnifiedContig {
    pub bin_id: i32,
    pub bin_tag: String,
    pub seq_ascii: Vec<u8>,
    pub nodes: Vec<(u32, bool)>,
    pub ovls: Vec<u32>,
    pub circular: bool,
    pub depth_per_sample: Vec<f64>,
    pub n_fork_priors_used: usize,
    pub n_mode_a_used: usize,
    pub n_mode_b_ovl_used: usize,
    pub n_mode_b_patch_used: usize,
    pub mode_b_patch_bp: usize,
    pub n_comp_repeat_resolved: usize,
}

#[derive(Clone, Debug, Default)]
pub struct BinFlowStats {
    pub bin_id: i32,
    pub bin_tag: String,
    pub bp: usize,
    pub n_contigs: usize,
    pub n50: usize,
    pub lt1k_unitig_bp: usize,
    pub n_lt1k_unitigs: usize,
    pub n_shared_copy_unitigs: usize,
    pub n_fork_priors_used: usize,
    pub n_mode_a_used: usize,
    pub n_mode_b_ovl_used: usize,
    pub n_mode_b_patch_used: usize,
    pub mode_b_patch_bp: usize,
    pub n_comp_repeat_resolved: usize,
    pub is_circular: bool,
    pub n_verified_circ: usize,
}

#[derive(Clone, Debug, Default)]
pub struct UnifiedFlowStats {
    pub n_bins: usize,
    pub n_contigs: usize,
    pub total_bp: usize,
    pub total_lt1k_unitig_bp: usize,
    pub total_shared_copy_unitigs: usize,
    pub total_fork_priors_loaded: usize,
    pub total_fork_priors_used: usize,
    pub total_mode_a_used: usize,
    pub total_mode_b_ovl_used: usize,
    pub total_mode_b_patch_used: usize,
    pub total_mode_b_patch_bp: usize,
    pub total_comp_repeat_resolved: usize,
    pub total_verified_circ: usize,
    pub n_strain_neg_pairs: usize,
    pub comp_repeat_flow_enabled: bool,
    pub wall_sec: f64,
    pub bins: Vec<BinFlowStats>,
}

fn compute_n50(lens: &[usize]) -> usize {
    if lens.is_empty() {
        return 0;
    }
    let mut s = lens.to_vec();
    s.sort_unstable_by(|a, b| b.cmp(a));
    let tot: usize = s.iter().sum();
    let half = (tot + 1) / 2;
    let mut acc = 0usize;
    for l in s {
        acc += l;
        if acc >= half {
            return l;
        }
    }
    0
}

#[inline]
fn soft_prob_for_bin(sf: &SoftFlowData, u: usize, b: i32) -> f32 {
    let sb = &sf.bins[u];
    if let Ok(i) = sb.probs.binary_search_by_key(&b, |&(id, _)| id) {
        return sb.probs[i].1;
    }
    if sb.primary_bin == b && sb.probs.is_empty() {
        return sb.posterior;
    }
    0.0
}

#[inline]
fn soft_copy_for_bin(sf: &SoftFlowData, u: usize, b: i32) -> f32 {
    let sb = &sf.bins[u];
    if let Ok(i) = sb.copy_est.binary_search_by_key(&b, |&(id, _)| id) {
        return sb.copy_est[i].1;
    }
    0.0
}

struct OwnershipMap {
    bin_ids: Vec<i32>,
    owners: Vec<Vec<i32>>,
    is_shared_multi: Vec<bool>,
    clique_partners: HashMap<i32, HashSet<i32>>,
    excl_other_arm: HashMap<i32, HashSet<u32>>,
}

fn build_ownership_map(g: &Graph, m3: &M3Result, sf: &SoftFlowData) -> OwnershipMap {
    let nn = g.nodes.len();
    let mut bin_set: HashSet<i32> = HashSet::new();
    let mut owners: Vec<Vec<i32>> = vec![Vec::new(); nn];
    let mut is_shared_multi: Vec<bool> = vec![false; nn];

    for u in 0..nn {
        if !g.nodes[u].alive {
            continue;
        }
        let sb = &sf.bins[u];
        let mut u_owners: Vec<i32> = Vec::new();
        for &(b, c) in &sb.copy_est {
            if b >= 0 && c >= 0.5 {
                u_owners.push(b);
            }
        }
        for &(b, p) in &sb.probs {
            if b >= 0 && p >= 0.20 {
                u_owners.push(b);
            }
        }
        // Fix Drop #2: never drop a single-owner unitig even if posterior < 0.20 (as long as > 0).
        if u_owners.is_empty() && sb.primary_bin >= 0 && (sb.posterior > 0.0 || !sb.probs.is_empty()) {
            u_owners.push(sb.primary_bin);
        }
        u_owners.sort_unstable();
        u_owners.dedup();
        for &b in &u_owners {
            bin_set.insert(b);
        }
        if u_owners.len() >= 2 {
            is_shared_multi[u] = true;
        }
        owners[u] = u_owners;
    }

    let mut bin_ids: Vec<i32> = bin_set.into_iter().collect();
    bin_ids.sort_unstable();

    let mut clique_partners: HashMap<i32, HashSet<i32>> = HashMap::new();
    let mut excl_other_arm: HashMap<i32, HashSet<u32>> = HashMap::new();
    for bub in &m3.bubbles {
        if bub.class != BubbleClass::StrainDiff {
            continue;
        }
        let b1 = sf.bins[bub.v1 as usize].primary_bin;
        let b2 = sf.bins[bub.v2 as usize].primary_bin;
        if b1 >= 0 && b2 >= 0 && b1 != b2 {
            clique_partners.entry(b1).or_default().insert(b2);
            clique_partners.entry(b2).or_default().insert(b1);
            excl_other_arm.entry(b1).or_default().insert(bub.v2);
            excl_other_arm.entry(b2).or_default().insert(bub.v1);
        }
    }

    OwnershipMap {
        bin_ids,
        owners,
        is_shared_multi,
        clique_partners,
        excl_other_arm,
    }
}

#[inline]
fn is_node_owned_by(om: &OwnershipMap, u: usize, b: i32) -> bool {
    om.owners[u].binary_search(&b).is_ok()
}

#[inline]
fn is_clique_shared_anchor(om: &OwnershipMap, m3: &M3Result, u: usize, b: i32) -> bool {
    if !m3.is_shared_anchor[u] {
        return false;
    }
    if let Some(partners) = om.clique_partners.get(&b) {
        for &ob in &om.owners[u] {
            if partners.contains(&ob) {
                return true;
            }
        }
    }
    false
}

/// #827 Idea #2: Composition / GC% / 136-TNF / Graded `--unitig-emb` Bipartite Repeat Resolution!
/// Given current walk ending at `(cur_u, cur_rev)` and a candidate repeat `(r_u, r_rev)` directly
/// adjacent to `exit_end(cur_u, cur_rev)` (`in_deg in 2..=8`, `out_deg in 2..=8`), checks additive
/// repeat depth conservation (`d_R ~ sum d_I`) and solves the strict mutual-best bipartite pairing
/// across `R` using unilateral `>=2.5 kb` flanking context (GC% + 136-TNF + `--unitig-emb` cosine
/// + depth + PE). Returns `Some((out_u, out_rev))` iff the pairing is strictly mutual-best,
/// compositionally coherent (`|dGC| <= 0.06`, strong emb/TNF), decisive over the rival pairing,
/// and respects the third-bin ownership firewall (`out_u` owned by `b` or clique-shared!).
#[allow(clippy::too_many_arguments)]
fn try_comp_repeat_bridge(
    g: &Graph,
    m: &Mapped,
    m3: &M3Result,
    sf: &SoftFlowData,
    om: &OwnershipMap,
    excl: Option<&HashSet<u32>>,
    lut: &[u8; 256],
    b: i32,
    steps: &[WalkStep],
    r_u: u32,
    r_rev: bool,
    vis: &[u32],
    copy_cap: &[u32],
    in_path: &HashSet<u32>,
    bcov: f64,
    rl: f64,
) -> Option<(u32, bool)> {
    let ri = r_u as usize;
    if !g.nodes[ri].alive || in_path.contains(&r_u) || excl.map_or(false, |s| s.contains(&r_u)) {
        return None;
    }
    // Third-bin firewall on R itself: R must be owned by b, clique-shared, or unowned shared repeat
    let r_owned_or_shared = is_node_owned_by(om, ri, b)
        || is_clique_shared_anchor(om, m3, ri, b)
        || om.owners[ri].is_empty();
    if !r_owned_or_shared {
        return None;
    }
    let eff_r_cap = if om.owners[ri].is_empty() { copy_cap[ri].max(2) } else { copy_cap[ri] };
    if vis[ri] >= eff_r_cap {
        return None;
    }

    let in_end = entry_end(r_u, r_rev) as usize;
    let out_end = exit_end(r_u, r_rev) as usize;
    let in_edges = &g.adj[in_end];
    let out_edges = &g.adj[out_end];
    if in_edges.len() < 2 || out_edges.len() < 2 || in_edges.len() > 8 || out_edges.len() > 8 {
        return None;
    }

    let cur_last = steps.last()?;
    let cur_ee = exit_end(cur_last.u, cur_last.rev);

    // Build incoming flank profiles (I_cur from already-assembled `steps` tail, others walking away from R)
    let mut in_flanks: Vec<FlankProfile> = Vec::with_capacity(in_edges.len());
    let mut cur_idx: Option<usize> = None;
    for &ie in in_edges {
        if ie == cur_ee {
            cur_idx = Some(in_flanks.len());
            in_flanks.push(collect_flank_from_steps(g, m, sf, lut, steps, rl, 2500));
        } else {
            let iu = ie >> 1;
            let away_rev = (ie & 1) == 1;
            if iu == r_u || !g.nodes[iu as usize].alive {
                continue;
            }
            in_flanks.push(collect_flank_away(g, m, sf, lut, iu, away_rev, r_u, rl, 2500));
        }
    }
    let i_cur = cur_idx?;
    if in_flanks.len() < 2 {
        return None;
    }

    // Build outgoing flank profiles walking away from R
    let mut out_flanks: Vec<FlankProfile> = Vec::with_capacity(out_edges.len());
    for &oe in out_edges {
        let ou = oe >> 1;
        let out_rev = (oe & 1) == 1;
        if ou == r_u || !g.nodes[ou as usize].alive {
            continue;
        }
        out_flanks.push(collect_flank_away(g, m, sf, lut, ou, out_rev, r_u, rl, 2500));
    }
    if out_flanks.len() < 2 {
        return None;
    }

    // Additive repeat depth conservation check: d_R ~ sum_g c_{g,R} d_g (unless explicit copy_est >= 0.5)
    let r_cov = node_read_depth(g, m, ri, rl);
    let sum_in_cov: f64 = in_flanks.iter().map(|f| f.cov).sum();
    let has_explicit_copy = soft_copy_for_bin(sf, ri, b) >= 0.5;
    if !has_explicit_copy && sum_in_cov > 1.0 {
        if r_cov < 0.55 * sum_in_cov || r_cov > 2.5 * sum_in_cov.max(bcov) {
            return None;
        }
    }

    let nf_in = in_flanks.len();
    let nf_out = out_flanks.len();
    let mut scores = vec![vec![0.0f64; nf_out]; nf_in];
    let mut gc_diffs = vec![vec![1.0f64; nf_out]; nf_in];
    let mut tnf_sims = vec![vec![0.0f64; nf_out]; nf_in];
    let mut emb_sims = vec![vec![None; nf_out]; nf_in];

    for i in 0..nf_in {
        for j in 0..nf_out {
            let (sc, gd, ts, es) = flank_pair_affinity(m, &in_flanks[i], &out_flanks[j]);
            scores[i][j] = sc;
            gc_diffs[i][j] = gd;
            tnf_sims[i][j] = ts;
            emb_sims[i][j] = es;
        }
    }

    // Best outgoing flank for `i_cur` (deterministic tie-break by (entry_u, entry_rev))
    let mut j_order: Vec<usize> = (0..nf_out).collect();
    j_order.sort_by(|&a, &c| {
        scores[i_cur][c]
            .total_cmp(&scores[i_cur][a])
            .then_with(|| out_flanks[a].entry_u.cmp(&out_flanks[c].entry_u))
            .then_with(|| out_flanks[a].entry_rev.cmp(&out_flanks[c].entry_rev))
    });
    let j_best = j_order[0];
    let j_2nd = j_order[1];

    // Strict mutual-best check: `i_cur` must also be the top incoming match for `j_best`!
    let mut i_best_for_j = 0usize;
    for i in 1..nf_in {
        let ord = scores[i][j_best]
            .total_cmp(&scores[i_best_for_j][j_best])
            .then_with(|| in_flanks[i_best_for_j].entry_u.cmp(&in_flanks[i].entry_u));
        if ord.is_gt() {
            i_best_for_j = i;
        }
    }
    if i_best_for_j != i_cur {
        return None;
    }

    // Check target `(out_u, out_rev)` validity + third-bin ownership firewall
    let out_u = out_flanks[j_best].entry_u;
    let out_rev = out_flanks[j_best].entry_rev;
    let oui = out_u as usize;
    if in_path.contains(&out_u) || vis[oui] >= copy_cap[oui] || excl.map_or(false, |s| s.contains(&out_u)) {
        return None;
    }
    if !(is_node_owned_by(om, oui, b) || is_clique_shared_anchor(om, m3, oui, b)) {
        return None;
    }

    // Absolute composition coherence gate (prevents false joins across mismatched genomes!)
    let min_flank_bp = in_flanks[i_cur].bp.min(out_flanks[j_best].bp);
    if min_flank_bp >= 400 && gc_diffs[i_cur][j_best] > 0.06 {
        return None;
    }
    if let Some(es) = emb_sims[i_cur][j_best] {
        if es < 0.65 {
            return None;
        }
    } else if min_flank_bp >= 1000 && tnf_sims[i_cur][j_best] < 0.80 {
        return None;
    }

    // Decisive bipartite margin gate
    let row_margin = scores[i_cur][j_best] - scores[i_cur][j_2nd];
    if nf_in == 2 && nf_out == 2 {
        let i_other = 1 - i_cur;
        let j_other = 1 - j_best;
        let diag = scores[i_cur][j_best] + scores[i_other][j_other];
        let anti = scores[i_cur][j_other] + scores[i_other][j_best];
        if (diag - anti) < 0.60 || row_margin < 0.35 {
            return None;
        }
    } else if row_margin < 0.45 {
        return None;
    }

    Some((out_u, out_rev))
}

/// Check if an unowned `<1 kb` non-hub unitig `(w, w_rev)` lands back on an owned unitig of bin `b`
/// within `<= 2` hops without touching any foreign-owned node or hub (Fixes Drop #3!).
fn unowned_flank_anchored(
    g: &Graph,
    m: &Mapped,
    om: &OwnershipMap,
    excl: Option<&HashSet<u32>>,
    b: i32,
    w: u32,
    w_rev: bool,
    vis: &[u32],
    copy_cap: &[u32],
    bcov: f64,
    rl: f64,
) -> bool {
    let wi = w as usize;
    if !g.nodes[wi].alive || g.nodes[wi].len() >= 1000 {
        return false;
    }
    if !om.owners[wi].is_empty() {
        return false;
    }
    if g.adj[2 * wi].len() > 2 || g.adj[2 * wi + 1].len() > 2 {
        return false;
    }
    // Never cross a 2x2 multi-entry/multi-exit repeat blindly via unowned connector lookahead;
    // those must go through `try_comp_repeat_bridge` (mutual-best GC/TNF/emb + additive flow)!
    if g.adj[2 * wi].len() >= 2 && g.adj[2 * wi + 1].len() >= 2 {
        return false;
    }
    let max_cov = (3.5 * bcov).max(15.0);
    if node_read_depth(g, m, wi, rl) > max_cov {
        return false;
    }
    let ee1 = exit_end(w, w_rev) as usize;
    for &ne1 in &g.adj[ee1] {
        let u1 = (ne1 >> 1) as usize;
        let r1 = (ne1 & 1) == 1;
        if u1 == wi || !g.nodes[u1].alive || vis[u1] >= copy_cap[u1] {
            continue;
        }
        if excl.map_or(false, |s| s.contains(&(u1 as u32))) {
            continue;
        }
        if is_node_owned_by(om, u1, b) {
            return true;
        }
        if om.owners[u1].is_empty()
            && g.nodes[u1].len() < 1000
            && g.adj[2 * u1].len() <= 2
            && g.adj[2 * u1 + 1].len() <= 2
            && node_read_depth(g, m, u1, rl) <= max_cov
        {
            let ee2 = exit_end(u1 as u32, r1) as usize;
            for &ne2 in &g.adj[ee2] {
                let u2 = (ne2 >> 1) as usize;
                if u2 == wi || u2 == u1 || !g.nodes[u2].alive || vis[u2] >= copy_cap[u2] {
                    continue;
                }
                if excl.map_or(false, |s| s.contains(&(u2 as u32))) {
                    continue;
                }
                if is_node_owned_by(om, u2, b) {
                    return true;
                }
            }
        }
    }
    false
}

fn validate_mode_a_prior(
    g: &Graph,
    om: &OwnershipMap,
    m3: &M3Result,
    excl: Option<&HashSet<u32>>,
    b: i32,
    cur_u: u32,
    cur_rev: bool,
    prior: &ForkPrior,
    vis: &[u32],
    copy_cap: &[u32],
    in_path: &HashSet<u32>,
) -> bool {
    if prior.is_mode_b() {
        return false;
    }
    if let Some(pb) = prior.bin_id {
        if pb != b {
            return false;
        }
    }
    let mut extra_vis: HashMap<u32, u32> = HashMap::new();
    let mut prev = (cur_u, cur_rev);
    let total_steps = prior.mid.len() + 1;
    for step_idx in 0..total_steps {
        let (nu, nr) = if step_idx < prior.mid.len() {
            prior.mid[step_idx]
        } else {
            (prior.u_out, prior.rev_out)
        };
        let nui = nu as usize;
        if !g.nodes[nui].alive {
            return false;
        }
        let ee = exit_end(prev.0, prev.1) as usize;
        let fe = entry_end(nu, nr);
        if !g.adj[ee].contains(&fe) {
            return false;
        }
        if excl.map_or(false, |s| s.contains(&nu)) {
            return false;
        }
        let is_target = step_idx + 1 == total_steps;
        let allowed_owner = if is_target {
            is_node_owned_by(om, nui, b) || is_clique_shared_anchor(om, m3, nui, b)
        } else {
            is_node_owned_by(om, nui, b)
                || is_clique_shared_anchor(om, m3, nui, b)
                || (om.owners[nui].is_empty() && g.nodes[nui].len() < 1000)
        };
        if !allowed_owner {
            return false;
        }
        if nu == cur_u || (is_target && in_path.contains(&nu)) {
            return false;
        }
        let ev = extra_vis.entry(nu).or_insert(0);
        *ev += 1;
        if vis[nui] + *ev > copy_cap[nui] {
            return false;
        }
        prev = (nu, nr);
    }
    true
}

fn try_bin_overlap_jump(
    g: &Graph,
    m: &Mapped,
    elinks: &[Vec<(u32, u32)>],
    om: &OwnershipMap,
    excl: Option<&HashSet<u32>>,
    b: i32,
    cur_u: u32,
    cur_rev: bool,
    vis: &[u32],
    in_path: &HashSet<u32>,
) -> Option<(u32, bool, usize)> {
    let ee = exit_end(cur_u, cur_rev) as usize;
    let links = &elinks[ee];
    if links.is_empty() {
        return None;
    }
    let s1 = g.oseq(cur_u as usize, cur_rev);
    let max_ov = g.k.saturating_sub(1).min(s1.len().saturating_sub(1));
    if max_ov < 21 {
        return None;
    }
    let mut best: Option<(u32, bool, usize, u32)> = None;
    let mut second_pe: u32 = 0;
    for &(te, pe) in links {
        if pe < 2 {
            continue;
        }
        let nu = te >> 1;
        let nr = (te & 1) == 1;
        let nui = nu as usize;
        if nu == cur_u || !g.nodes[nui].alive || vis[nui] > 0 || in_path.contains(&nu) {
            continue;
        }
        if !is_node_owned_by(om, nui, b) || excl.map_or(false, |s| s.contains(&nu)) {
            continue;
        }
        let s2 = g.oseq(nui, nr);
        let lim = max_ov.min(s2.len().saturating_sub(1));
        let mut found_ov = 0usize;
        for ov in (21..=lim).rev() {
            if s1[s1.len() - ov..] == s2[..ov] {
                found_ov = ov;
                break;
            }
        }
        if found_ov == 0 {
            continue;
        }
        let total_pe = pe + pair_link_nodes(m, cur_u, nu);
        match best {
            None => best = Some((nu, nr, found_ov, total_pe)),
            Some((bu, br, bov, bpe)) => {
                if total_pe > bpe || (total_pe == bpe && (found_ov > bov || (found_ov == bov && (nu, nr) < (bu, br)))) {
                    second_pe = bpe;
                    best = Some((nu, nr, found_ov, total_pe));
                } else if total_pe > second_pe {
                    second_pe = total_pe;
                }
            }
        }
    }
    if let Some((nu, nr, ov, bpe)) = best {
        if second_pe == 0 || (bpe as f64) >= 2.0 * (second_pe as f64) {
            return Some((nu, nr, ov));
        }
    }
    None
}

#[allow(clippy::too_many_arguments)]
fn resolve_single_bin(
    g: &Graph,
    m: &Mapped,
    m3: &M3Result,
    sf: &SoftFlowData,
    priors: &ForkPriorIndex,
    elinks: &[Vec<(u32, u32)>],
    om: &OwnershipMap,
    lut: &[u8; 256],
    b: i32,
    rl: f64,
    ns: usize,
    opts: &UnifiedFlowOpts,
) -> (Vec<UnifiedContig>, BinFlowStats) {
    let nn = g.nodes.len();
    let km1 = g.k.saturating_sub(1);
    let bin_tag = format!("bin{}", b);
    let excl = om.excl_other_arm.get(&b);
    let min_out = opts.min_out;

    // 1. Collect all unitigs owned by bin `b` & compute per-bin depth profile `bcov`, `mu_rate`.
    let mut owned_nodes: Vec<u32> = Vec::new();
    let mut sum_cov_long = 0.0f64;
    let mut sum_len_long = 0.0f64;
    let mut sum_s_long = vec![0.0f64; ns];
    let mut sum_eff_long = 0.0f64;
    let mut sum_cov_all = 0.0f64;
    let mut sum_len_all = 0.0f64;
    let mut sum_s_all = vec![0.0f64; ns];
    let mut sum_eff_all = 0.0f64;

    for u in 0..nn {
        if !g.nodes[u].alive || !is_node_owned_by(om, u, b) {
            continue;
        }
        owned_nodes.push(u as u32);
        let ul = g.nodes[u].len() as f64;
        let uc = node_read_depth(g, m, u, rl);
        let eff = (ul + rl - g.k as f64).max(1.0);
        sum_cov_all += uc * ul;
        sum_len_all += ul;
        sum_eff_all += eff;
        for s in 0..ns {
            sum_s_all[s] += m.prof[u][s] as f64;
        }
        if ul >= 1000.0 && om.owners[u].len() == 1 {
            sum_cov_long += uc * ul;
            sum_len_long += ul;
            sum_eff_long += eff;
            for s in 0..ns {
                sum_s_long[s] += m.prof[u][s] as f64;
            }
        }
    }
    let bcov: f64 = if sum_len_long > 0.0 {
        sum_cov_long / sum_len_long
    } else if sum_len_all > 0.0 {
        sum_cov_all / sum_len_all
    } else {
        1.0
    };
    let mu_rate: Vec<f64> = if sum_eff_long > 0.0 {
        sum_s_long.iter().map(|&x| x / sum_eff_long).collect()
    } else if sum_eff_all > 0.0 {
        sum_s_all.iter().map(|&x| x / sum_eff_all).collect()
    } else {
        vec![0.0; ns]
    };

    // 2. Per-unitig copy cap for bin `b`.
    let mut copy_cap: Vec<u32> = vec![1u32; nn];
    for u in 0..nn {
        if !g.nodes[u].alive {
            continue;
        }
        let c_ub = soft_copy_for_bin(sf, u, b);
        if c_ub >= 0.5 {
            copy_cap[u] = (c_ub.ceil() as u32).clamp(1, 4);
        } else if m3.is_shared_anchor[u] {
            copy_cap[u] = 2;
        } else if g.nodes[u].len() < 1000 && node_read_depth(g, m, u, rl) >= (1.75 * bcov).max(10.0) {
            copy_cap[u] = 2;
        } else {
            copy_cap[u] = 1;
        }
    }

    // 3. Sort seeds longest-first, tie-break by uid ascending (#C58 deterministic).
    // Prioritize non-repeat single-owner seeds first so repeats are traversed from their flanks!
    let seed_min_len = min_out.min(250);
    let mut seeds: Vec<u32> = owned_nodes
        .iter()
        .copied()
        .filter(|&u| g.nodes[u as usize].len() >= seed_min_len)
        .collect();
    seeds.sort_unstable_by(|&a, &c| {
        let a_rep = g.adj[2 * a as usize].len() >= 2 && g.adj[2 * a as usize + 1].len() >= 2;
        let c_rep = g.adj[2 * c as usize].len() >= 2 && g.adj[2 * c as usize + 1].len() >= 2;
        a_rep
            .cmp(&c_rep)
            .then_with(|| g.nodes[c as usize].len().cmp(&g.nodes[a as usize].len()))
            .then_with(|| a.cmp(&c))
    });

    let mut vis: Vec<u32> = vec![0u32; nn];
    let mut ctgs: Vec<UnifiedContig> = Vec::new();
    let max_steps_per_dir = 4096usize;

    for &seed in &seeds {
        let si = seed as usize;
        if vis[si] >= copy_cap[si] || vis[si] > 0 {
            continue;
        }

        let mut steps: Vec<WalkStep> = vec![WalkStep {
            u: seed,
            rev: false,
            join: JoinKind::Start,
        }];
        vis[si] += 1;
        let mut in_path: HashSet<u32> = HashSet::new();
        in_path.insert(seed);
        let mut ctg_priors = 0usize;
        let mut ctg_mode_a = 0usize;
        let mut ctg_mode_b_ovl = 0usize;
        let mut ctg_mode_b_patch = 0usize;
        let mut ctg_mode_b_patch_bp = 0usize;
        let mut ctg_comp_repeats = 0usize;

        for dir in 0..2 {
            if dir == 1 {
                steps = rc_walk_steps(&steps);
            }
            for _step_iter in 0..max_steps_per_dir {
                let (cur_u, cur_rev) = {
                    let last = steps.last().unwrap();
                    (last.u, last.rev)
                };
                let ee = exit_end(cur_u, cur_rev) as usize;
                let path_pairs: Vec<(u32, bool)> = steps.iter().map(|s| (s.u, s.rev)).collect();

                // (A) Mode A multi-unitig fork priors from `(cur_u, cur_rev)`
                let mut valid_mode_a: Vec<&ForkPrior> = Vec::new();
                if let Some(plist) = priors.by_in.get(&(cur_u, cur_rev)) {
                    for p in plist {
                        if validate_mode_a_prior(g, om, m3, excl, b, cur_u, cur_rev, p, &vis, &copy_cap, &in_path) {
                            valid_mode_a.push(p);
                        }
                    }
                }
                let multi_a: Vec<&ForkPrior> = valid_mode_a.iter().copied().filter(|p| !p.mid.is_empty()).collect();
                if let Some(&best_p) = multi_a.first() {
                    let second_w = multi_a.get(1).map(|p| p.weight).unwrap_or(0.0);
                    if second_w == 0.0 || best_p.weight >= 2.0 * second_w {
                        for &(mu, mr) in &best_p.mid {
                            steps.push(WalkStep { u: mu, rev: mr, join: JoinKind::Gfa(km1) });
                            vis[mu as usize] += 1;
                            in_path.insert(mu);
                        }
                        steps.push(WalkStep {
                            u: best_p.u_out,
                            rev: best_p.rev_out,
                            join: JoinKind::Gfa(km1),
                        });
                        vis[best_p.u_out as usize] += 1;
                        in_path.insert(best_p.u_out);
                        ctg_priors += 1;
                        ctg_mode_a += 1;
                        continue;
                    }
                }

                // (A2) #827 Idea #2: Composition / GC% / 136-TNF / Graded `--unitig-emb` Repeat Bridge!
                // When exiting an owned flank into a multi-entry/multi-exit repeat `R` (2x2..8x8),
                // resolve `cur -> R -> out` atomically using bilateral >=2.5 kb flanking profiles!
                if opts.comp_repeat_flow && is_node_owned_by(om, cur_u as usize, b) {
                    let mut rep_bridges: Vec<(u32, bool, u32, bool)> = Vec::new();
                    for &ne in &g.adj[ee] {
                        let r_u = ne >> 1;
                        let r_rev = (ne & 1) == 1;
                        if let Some((out_u, out_rev)) = try_comp_repeat_bridge(
                            g, m, m3, sf, om, excl, lut, b, &steps, r_u, r_rev, &vis, &copy_cap, &in_path, bcov, rl,
                        ) {
                            rep_bridges.push((r_u, r_rev, out_u, out_rev));
                        }
                    }
                    if rep_bridges.len() == 1 {
                        let (r_u, r_rev, out_u, out_rev) = rep_bridges[0];
                        steps.push(WalkStep { u: r_u, rev: r_rev, join: JoinKind::Gfa(km1) });
                        vis[r_u as usize] += 1;
                        in_path.insert(r_u);
                        steps.push(WalkStep { u: out_u, rev: out_rev, join: JoinKind::Gfa(km1) });
                        vis[out_u as usize] += 1;
                        in_path.insert(out_u);
                        ctg_comp_repeats += 1;
                        continue;
                    }
                }

                // Collect valid 1-hop GFA neighbors
                let mut gfa_cands: Vec<(u32, bool, f64, f64, bool, bool)> = Vec::new();
                let first_node = steps[0].u;
                let first_rev = steps[0].rev;
                let mut can_close_cycle = false;
                for &ne in &g.adj[ee] {
                    let w = ne >> 1;
                    let w_rev = (ne & 1) == 1;
                    let wi = w as usize;
                    if w == first_node && w_rev == first_rev && steps.len() >= 2 {
                        can_close_cycle = true;
                        continue;
                    }
                    if !g.nodes[wi].alive || vis[wi] >= copy_cap[wi] {
                        continue;
                    }
                    if excl.map_or(false, |s| s.contains(&w)) {
                        continue;
                    }
                    if copy_cap[wi] == 1 && in_path.contains(&w) {
                        continue;
                    }
                    let owned = is_node_owned_by(om, wi, b);
                    let clique_ok = is_clique_shared_anchor(om, m3, wi, b);
                    if !owned && !clique_ok {
                        if !om.owners[wi].is_empty() {
                            continue;
                        }
                        if !unowned_flank_anchored(g, m, om, excl, b, w, w_rev, &vis, &copy_cap, bcov, rl) {
                            continue;
                        }
                    }
                    let pe_sup = recent_link_support(g, m, &path_pairs, w, w_rev);
                    let nb2_compat = if ns >= 2 {
                        let dev = nb2_node_deviance(g, m, wi, &mu_rate, rl, 0.08);
                        (-dev / (2.0 * ns as f64).max(2.0)).exp()
                    } else {
                        let uc = node_read_depth(g, m, wi, rl);
                        let ratio = (uc / bcov.max(0.5)).max(bcov.max(0.5) / uc.max(0.5));
                        (1.0 / ratio).clamp(0.05, 1.0)
                    };
                    let p_wb = soft_prob_for_bin(sf, wi, b) as f64;
                    let c_wb = soft_copy_for_bin(sf, wi, b) as f64;
                    let own_bonus = if owned { 2.0 + p_wb + 0.5 * c_wb.min(4.0) } else if clique_ok { 1.5 } else { 0.5 };
                    let mut prior_bonus = 0.0f64;
                    for p in &valid_mode_a {
                        let first_step = if let Some(&(mu, mr)) = p.mid.first() {
                            (mu, mr)
                        } else {
                            (p.u_out, p.rev_out)
                        };
                        if first_step == (w, w_rev) && p.weight > prior_bonus {
                            prior_bonus = p.weight;
                        }
                    }
                    let score = own_bonus * (0.5 + nb2_compat) + 1.5 * pe_sup + 4.0 * prior_bonus;
                    gfa_cands.push((w, w_rev, score, pe_sup, owned || clique_ok, prior_bonus > 0.0));
                }

                gfa_cands.sort_by(|a, c| {
                    c.2.total_cmp(&a.2)
                        .then_with(|| a.0.cmp(&c.0))
                        .then_with(|| a.1.cmp(&c.1))
                });

                let mut chosen_gfa: Option<(u32, bool, bool)> = None;
                if gfa_cands.len() == 1 {
                    let c0 = gfa_cands[0];
                    // If `c0` is a multi-entry/multi-exit repeat (in>=2 && out>=2) that failed comp_repeat_flow,
                    // do NOT enter it blindly when `comp_repeat_flow` is enabled if it has foreign rivals!
                    let c0_in = g.adj[entry_end(c0.0, c0.1) as usize].len();
                    let c0_out = g.adj[exit_end(c0.0, c0.1) as usize].len();
                    let is_unresolved_2x2_rep = opts.comp_repeat_flow
                        && c0_in >= 2
                        && c0_out >= 2
                        && om.is_shared_multi[c0.0 as usize]
                        && !c0.5;
                    if !is_unresolved_2x2_rep {
                        chosen_gfa = Some((c0.0, c0.1, c0.5));
                    }
                } else if gfa_cands.len() >= 2 {
                    let c0 = gfa_cands[0];
                    let c1 = gfa_cands[1];
                    let decisive_score = c0.2 >= 2.0 * c1.2;
                    let decisive_pe = c0.3 >= 2.0 && c0.3 >= 2.5 * c1.3.max(0.5);
                    let unique_owned = c0.4 && !c1.4;
                    if decisive_score || decisive_pe || unique_owned {
                        chosen_gfa = Some((c0.0, c0.1, c0.5));
                    }
                }

                if let Some((w, w_rev, used_prior)) = chosen_gfa {
                    steps.push(WalkStep { u: w, rev: w_rev, join: JoinKind::Gfa(km1) });
                    vis[w as usize] += 1;
                    in_path.insert(w);
                    if used_prior {
                        ctg_priors += 1;
                        ctg_mode_a += 1;
                    }
                    continue;
                }

                if can_close_cycle {
                    break;
                }

                // (B) Dead-end closure: Mode B `fork_priors.tsv` (two-sided bin-owned OVL:<n> or lowercase patch_seq)
                if is_node_owned_by(om, cur_u as usize, b) {
                    if let Some(plist) = priors.by_in.get(&(cur_u, cur_rev)) {
                        let valid_b: Vec<&ForkPrior> = plist
                            .iter()
                            .filter(|p| {
                                p.is_mode_b()
                                    && p.bin_id.map_or(true, |pb| pb == b)
                                    && p.u_out != cur_u
                                    && g.nodes[p.u_out as usize].alive
                                    && is_node_owned_by(om, p.u_out as usize, b)
                                    && vis[p.u_out as usize] == 0
                                    && !in_path.contains(&p.u_out)
                                    && !excl.map_or(false, |s| s.contains(&p.u_out))
                            })
                            .collect();
                        if let Some(&bp) = valid_b.first() {
                            let second_w = valid_b.get(1).map(|p| p.weight).unwrap_or(0.0);
                            if second_w == 0.0 || bp.weight >= 2.0 * second_w {
                                if let Some(ov) = bp.ovl_bp {
                                    if ov > 0
                                        && ov < g.nodes[cur_u as usize].len()
                                        && ov < g.nodes[bp.u_out as usize].len()
                                    {
                                        steps.push(WalkStep {
                                            u: bp.u_out,
                                            rev: bp.rev_out,
                                            join: JoinKind::Overlap(ov),
                                        });
                                        vis[bp.u_out as usize] += 1;
                                        in_path.insert(bp.u_out);
                                        ctg_priors += 1;
                                        ctg_mode_b_ovl += 1;
                                        continue;
                                    }
                                } else if let Some(ref pseq) = bp.patch_seq {
                                    steps.push(WalkStep {
                                        u: bp.u_out,
                                        rev: bp.rev_out,
                                        join: JoinKind::Patch(pseq.clone()),
                                    });
                                    vis[bp.u_out as usize] += 1;
                                    in_path.insert(bp.u_out);
                                    ctg_priors += 1;
                                    ctg_mode_b_patch += 1;
                                    ctg_mode_b_patch_bp += pseq.len();
                                    continue;
                                }
                            }
                        }
                    }

                    // (C) Safe PE-backed sub-k exact overlap jump between bin-owned dead ends
                    if let Some((nu, nr, ov)) = try_bin_overlap_jump(g, m, elinks, om, excl, b, cur_u, cur_rev, &vis, &in_path) {
                        steps.push(WalkStep {
                            u: nu,
                            rev: nr,
                            join: JoinKind::Overlap(ov),
                        });
                        vis[nu as usize] += 1;
                        in_path.insert(nu);
                        continue;
                    }
                }

                break;
            }
        }

        let nodes_vec: Vec<(u32, bool)> = steps.iter().map(|s| (s.u, s.rev)).collect();
        let ovls_vec: Vec<u32> = steps
            .iter()
            .skip(1)
            .map(|s| match s.join {
                JoinKind::Gfa(ov) | JoinKind::Overlap(ov) => ov as u32,
                JoinKind::Patch(_) | JoinKind::Start => u32::MAX,
            })
            .collect();

        let mut seq_ascii = assemble_steps_ascii(g, &steps);
        let circular = verify_circular_replicon(g, m, elinks, &nodes_vec, &ovls_vec, rl, bcov);
        if circular && seq_ascii.len() > km1 {
            seq_ascii.truncate(seq_ascii.len() - km1);
        }
        if seq_ascii.len() < min_out {
            continue;
        }
        let depth_per_sample = compute_contig_depth(g, m, &nodes_vec, rl, ns);
        ctgs.push(UnifiedContig {
            bin_id: b,
            bin_tag: bin_tag.clone(),
            seq_ascii,
            nodes: nodes_vec,
            ovls: ovls_vec,
            circular,
            depth_per_sample,
            n_fork_priors_used: ctg_priors,
            n_mode_a_used: ctg_mode_a,
            n_mode_b_ovl_used: ctg_mode_b_ovl,
            n_mode_b_patch_used: ctg_mode_b_patch,
            mode_b_patch_bp: ctg_mode_b_patch_bp,
            n_comp_repeat_resolved: ctg_comp_repeats,
        });
    }

    // 4. Emit any unvisited owned unitigs >= min_out (ZERO loss of <1 kb owned unitigs!)
    for &u in &owned_nodes {
        let ui = u as usize;
        if vis[ui] > 0 || g.nodes[ui].len() < min_out {
            continue;
        }
        vis[ui] = 1;
        let nodes_vec = vec![(u, false)];
        let ovls_vec: Vec<u32> = Vec::new();
        let mut seq_ascii = codes_to_ascii_upper(&g.oseq(ui, false));
        let circular = verify_circular_replicon(g, m, elinks, &nodes_vec, &ovls_vec, rl, bcov);
        if circular && seq_ascii.len() > km1 {
            seq_ascii.truncate(seq_ascii.len() - km1);
        }
        if seq_ascii.len() < min_out {
            continue;
        }
        let depth_per_sample = compute_contig_depth(g, m, &nodes_vec, rl, ns);
        ctgs.push(UnifiedContig {
            bin_id: b,
            bin_tag: bin_tag.clone(),
            seq_ascii,
            nodes: nodes_vec,
            ovls: ovls_vec,
            circular,
            depth_per_sample,
            n_fork_priors_used: 0,
            n_mode_a_used: 0,
            n_mode_b_ovl_used: 0,
            n_mode_b_patch_used: 0,
            mode_b_patch_bp: 0,
            n_comp_repeat_resolved: 0,
        });
    }

    ctgs.sort_by(|a, c| {
        c.seq_ascii
            .len()
            .cmp(&a.seq_ascii.len())
            .then_with(|| a.nodes.cmp(&c.nodes))
            .then_with(|| a.seq_ascii.cmp(&c.seq_ascii))
    });

    let mut uniq_lt1k: HashSet<u32> = HashSet::new();
    let mut uniq_shared: HashSet<u32> = HashSet::new();
    let mut lens: Vec<usize> = Vec::with_capacity(ctgs.len());
    let mut st = BinFlowStats {
        bin_id: b,
        bin_tag,
        ..Default::default()
    };
    for c in &ctgs {
        lens.push(c.seq_ascii.len());
        st.bp += c.seq_ascii.len();
        st.n_contigs += 1;
        st.n_fork_priors_used += c.n_fork_priors_used;
        st.n_mode_a_used += c.n_mode_a_used;
        st.n_mode_b_ovl_used += c.n_mode_b_ovl_used;
        st.n_mode_b_patch_used += c.n_mode_b_patch_used;
        st.mode_b_patch_bp += c.mode_b_patch_bp;
        st.n_comp_repeat_resolved += c.n_comp_repeat_resolved;
        if c.circular {
            st.is_circular = true;
            st.n_verified_circ += 1;
        }
        for &(u, _) in &c.nodes {
            let ui = u as usize;
            if g.nodes[ui].len() < 1000 {
                uniq_lt1k.insert(u);
            }
            if om.is_shared_multi[ui] {
                uniq_shared.insert(u);
            }
        }
    }
    st.n50 = compute_n50(&lens);
    st.n_lt1k_unitigs = uniq_lt1k.len();
    st.lt1k_unitig_bp = uniq_lt1k.iter().map(|&u| g.nodes[u as usize].len()).sum();
    st.n_shared_copy_unitigs = uniq_shared.len();

    (ctgs, st)
}

fn compute_contig_depth(g: &Graph, m: &Mapped, nodes: &[(u32, bool)], rl: f64, ns: usize) -> Vec<f64> {
    let mut s_acc = vec![0.0f64; ns];
    let mut eff_acc = 0.0f64;
    for &(u, _) in nodes {
        let ui = u as usize;
        let eff = (g.nodes[ui].len() as f64 + rl - g.k as f64).max(1.0);
        eff_acc += eff;
        for s in 0..ns {
            s_acc[s] += m.prof[ui][s] as f64;
        }
    }
    let den = eff_acc.max(1.0);
    s_acc.into_iter().map(|x| x / den * rl).collect()
}

/// Resolve all bins in parallel with 100% `#C58` bit-exact determinism (`1t == Nt`).
pub fn resolve_unified_per_bin(
    g: &Graph,
    m: &Mapped,
    m3: &M3Result,
    sf: &SoftFlowData,
    priors: &ForkPriorIndex,
    rl: f64,
    ns: usize,
    opts: &UnifiedFlowOpts,
) -> (Vec<UnifiedContig>, Vec<bool>, UnifiedFlowStats) {
    let t0 = Instant::now();
    let nn = g.nodes.len();
    let elinks = build_elinks(m, nn);
    let om = build_ownership_map(g, m3, sf);
    let lut = build_tnf136_lut();
    let n_bins = om.bin_ids.len();
    let n_threads = opts.threads.max(1).min(n_bins.max(1));

    let mut per_bin_res: Vec<Option<(Vec<UnifiedContig>, BinFlowStats)>> = (0..n_bins).map(|_| None).collect();
    if n_threads <= 1 || n_bins <= 1 {
        for (i, &b) in om.bin_ids.iter().enumerate() {
            per_bin_res[i] = Some(resolve_single_bin(g, m, m3, sf, priors, &elinks, &om, &lut, b, rl, ns, opts));
        }
    } else {
        let chunk = (n_bins + n_threads - 1) / n_threads;
        let bin_ids_ref = &om.bin_ids;
        let om_ref = &om;
        let elinks_ref = &elinks;
        let lut_ref = &lut;
        std::thread::scope(|sc| {
            let mut rest = &mut per_bin_res[..];
            let mut start = 0usize;
            while !rest.is_empty() {
                let take = chunk.min(rest.len());
                let (slot, tail) = rest.split_at_mut(take);
                rest = tail;
                let s0 = start;
                start += take;
                sc.spawn(move || {
                    for (off, item) in slot.iter_mut().enumerate() {
                        let b = bin_ids_ref[s0 + off];
                        *item = Some(resolve_single_bin(
                            g, m, m3, sf, priors, elinks_ref, om_ref, lut_ref, b, rl, ns, opts,
                        ));
                    }
                });
            }
        });
    }

    let mut all_ctgs: Vec<UnifiedContig> = Vec::new();
    let mut used: Vec<bool> = vec![false; nn];
    let mut stats = UnifiedFlowStats {
        n_bins,
        total_fork_priors_loaded: priors.n_loaded,
        comp_repeat_flow_enabled: opts.comp_repeat_flow,
        ..Default::default()
    };

    for item in per_bin_res {
        let (ctgs, bst) = item.unwrap();
        for c in &ctgs {
            for &(u, _) in &c.nodes {
                used[u as usize] = true;
            }
        }
        stats.n_contigs += bst.n_contigs;
        stats.total_bp += bst.bp;
        stats.total_lt1k_unitig_bp += bst.lt1k_unitig_bp;
        stats.total_shared_copy_unitigs += bst.n_shared_copy_unitigs;
        stats.total_fork_priors_used += bst.n_fork_priors_used;
        stats.total_mode_a_used += bst.n_mode_a_used;
        stats.total_mode_b_ovl_used += bst.n_mode_b_ovl_used;
        stats.total_mode_b_patch_used += bst.n_mode_b_patch_used;
        stats.total_mode_b_patch_bp += bst.mode_b_patch_bp;
        stats.total_comp_repeat_resolved += bst.n_comp_repeat_resolved;
        stats.total_verified_circ += bst.n_verified_circ;
        stats.bins.push(bst);
        all_ctgs.extend(ctgs);
    }
    stats.wall_sec = t0.elapsed().as_secs_f64();

    (all_ctgs, used, stats)
}

fn write_unified_stats_json(path: &str, stats: &UnifiedFlowStats) {
    let f = File::create(path).unwrap_or_else(|e| panic!("cannot create {}: {}", path, e));
    let mut w = BufWriter::new(f);
    writeln!(w, "{{").unwrap();
    writeln!(w, "  \"schema_version\": \"unified_v4/1.0\",").unwrap();
    writeln!(w, "  \"comp_repeat_flow_enabled\": {},", stats.comp_repeat_flow_enabled).unwrap();
    writeln!(w, "  \"n_bins\": {},", stats.n_bins).unwrap();
    writeln!(w, "  \"n_contigs\": {},", stats.n_contigs).unwrap();
    writeln!(w, "  \"total_bp\": {},", stats.total_bp).unwrap();
    writeln!(w, "  \"total_lt1k_unitig_bp\": {},", stats.total_lt1k_unitig_bp).unwrap();
    writeln!(w, "  \"total_shared_copy_unitigs\": {},", stats.total_shared_copy_unitigs).unwrap();
    writeln!(w, "  \"total_fork_priors_loaded\": {},", stats.total_fork_priors_loaded).unwrap();
    writeln!(w, "  \"total_fork_priors_used\": {},", stats.total_fork_priors_used).unwrap();
    writeln!(w, "  \"total_mode_a_used\": {},", stats.total_mode_a_used).unwrap();
    writeln!(w, "  \"total_mode_b_ovl_used\": {},", stats.total_mode_b_ovl_used).unwrap();
    writeln!(w, "  \"total_mode_b_patch_used\": {},", stats.total_mode_b_patch_used).unwrap();
    writeln!(w, "  \"total_mode_b_patch_bp\": {},", stats.total_mode_b_patch_bp).unwrap();
    writeln!(w, "  \"total_comp_repeat_resolved\": {},", stats.total_comp_repeat_resolved).unwrap();
    writeln!(w, "  \"total_verified_circ\": {},", stats.total_verified_circ).unwrap();
    writeln!(w, "  \"n_strain_neg_pairs\": {},", stats.n_strain_neg_pairs).unwrap();
    writeln!(w, "  \"wall_sec\": {:.4},", stats.wall_sec).unwrap();
    writeln!(w, "  \"bins\": [").unwrap();
    for (i, b) in stats.bins.iter().enumerate() {
        let comma = if i + 1 < stats.bins.len() { "," } else { "" };
        writeln!(
            w,
            "    {{\"bin_id\": {}, \"bin_tag\": \"{}\", \"bp\": {}, \"n_contigs\": {}, \"n50\": {}, \"lt1k_unitig_bp\": {}, \"n_lt1k_unitigs\": {}, \"n_shared_copy_unitigs\": {}, \"n_fork_priors_used\": {}, \"n_mode_a_used\": {}, \"n_mode_b_ovl_used\": {}, \"n_mode_b_patch_used\": {}, \"mode_b_patch_bp\": {}, \"n_comp_repeat_resolved\": {}, \"is_circular\": {}, \"n_verified_circ\": {}}}{}",
            b.bin_id,
            b.bin_tag,
            b.bp,
            b.n_contigs,
            b.n50,
            b.lt1k_unitig_bp,
            b.n_lt1k_unitigs,
            b.n_shared_copy_unitigs,
            b.n_fork_priors_used,
            b.n_mode_a_used,
            b.n_mode_b_ovl_used,
            b.n_mode_b_patch_used,
            b.mode_b_patch_bp,
            b.n_comp_repeat_resolved,
            b.is_circular,
            b.n_verified_circ,
            comma
        )
        .unwrap();
    }
    writeln!(w, "  ]").unwrap();
    writeln!(w, "}}").unwrap();
    w.flush().unwrap();
}

#[allow(clippy::too_many_arguments)]
pub fn write_unified_outputs(
    out_dir: &str,
    strain_neg_out: Option<&str>,
    g: &Graph,
    m: &Mapped,
    m3: &M3Result,
    ctgs: &[UnifiedContig],
    used: &[bool],
    stats: &mut UnifiedFlowStats,
    rl: f64,
    ns: usize,
    opts: &UnifiedFlowOpts,
) {
    std::fs::create_dir_all(out_dir).unwrap();
    let bdir = format!("{}/resolved_bins", out_dir);
    std::fs::create_dir_all(&bdir).unwrap();

    let neg_path = strain_neg_out
        .map(|s| s.to_string())
        .unwrap_or_else(|| format!("{}/strain_neg_pairs.tsv", out_dir));
    stats.n_strain_neg_pairs = emit_strain_neg_pairs(m3, &neg_path, opts.strain_neg_min_g);

    let mut by_bin: HashMap<i32, Vec<(String, Vec<u8>)>> = HashMap::new();
    let mut bin_idx_ctr: HashMap<i32, usize> = HashMap::new();
    let mut all_recs: Vec<(String, Vec<u8>)> = Vec::with_capacity(ctgs.len());
    let mut path_rows: Vec<String> = Vec::with_capacity(ctgs.len());
    let mut cov_rows: Vec<String> = Vec::with_capacity(ctgs.len());

    for c in ctgs {
        let ci = bin_idx_ctr.entry(c.bin_id).or_insert(0);
        let name = format!(
            "uf_{}_{}_len{}{}",
            c.bin_tag,
            *ci,
            c.seq_ascii.len(),
            if c.circular { "_circ" } else { "" }
        );
        *ci += 1;
        by_bin
            .entry(c.bin_id)
            .or_default()
            .push((name.clone(), c.seq_ascii.clone()));
        all_recs.push((name.clone(), c.seq_ascii.clone()));

        let det: Vec<String> = c
            .nodes
            .iter()
            .map(|&(u, r)| {
                let nd = &g.nodes[u as usize];
                format!("{}{}:{}:{:.1}:M", u, if r { "-" } else { "+" }, nd.len(), nd.cov())
            })
            .collect();
        path_rows.push(format!("{}\t{}", name, det.join(",")));

        let dstr: Vec<String> = c.depth_per_sample.iter().map(|&d| format!("{:.3}", d)).collect();
        cov_rows.push(format!("{}\t{}\t{}", name, c.seq_ascii.len(), dstr.join("\t")));
    }

    let mut bin_keys: Vec<i32> = by_bin.keys().copied().collect();
    bin_keys.sort_unstable();
    for b in bin_keys {
        let recs = &by_bin[&b];
        write_ascii_fasta(&format!("{}/bin{}.fa", bdir, b), recs);
    }

    for u in 0..g.nodes.len() {
        if !g.nodes[u].alive || used[u] || g.nodes[u].len() < opts.min_out {
            continue;
        }
        let seq = codes_to_ascii_upper(&g.nodes[u].seq);
        let name = format!("uf_unbinned_u{}_len{}", u, seq.len());
        let det = format!("{}+:{}:{:.1}:M", u, g.nodes[u].len(), g.nodes[u].cov());
        let eff = (g.nodes[u].len() as f64 + rl - g.k as f64).max(1.0);
        let dstr: Vec<String> = (0..ns)
            .map(|s| format!("{:.3}", m.prof[u][s] as f64 / eff * rl))
            .collect();
        all_recs.push((name.clone(), seq));
        path_rows.push(format!("{}\t{}", name, det));
        cov_rows.push(format!("{}\t{}\t{}", name, g.nodes[u].len(), dstr.join("\t")));
    }

    write_ascii_fasta(&format!("{}/contigs.fa", out_dir), &all_recs);
    {
        let mut pw = BufWriter::new(File::create(format!("{}/contigs.paths.tsv", out_dir)).unwrap());
        for row in &path_rows {
            writeln!(pw, "{}", row).unwrap();
        }
        pw.flush().unwrap();
    }
    {
        let mut cw = BufWriter::new(File::create(format!("{}/contigs.cov.tsv", out_dir)).unwrap());
        for row in &cov_rows {
            writeln!(cw, "{}", row).unwrap();
        }
        cw.flush().unwrap();
    }

    write_unified_stats_json(&format!("{}/unified_flow_stats.json", out_dir), stats);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::Node;
    use crate::m3_m5::StrainBubble;
    use crate::softflow::{load_soft_bins, SoftBin};
    use std::sync::atomic::{AtomicU64, Ordering};

    static TMP_CTR: AtomicU64 = AtomicU64::new(0);

    fn tmp_path(tag: &str) -> String {
        let id = TMP_CTR.fetch_add(1, Ordering::Relaxed);
        format!("/tmp/bm_unified_test_{}_{}_{}.tmp", std::process::id(), id, tag)
    }

    fn make_seq_codes(seed: u64, len: usize) -> Vec<u8> {
        let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(1);
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            out.push((x & 3) as u8);
        }
        out
    }

    fn make_gc_biased_seq(seed: u64, len: usize, gc_pct: u32) -> Vec<u8> {
        let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(1);
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            let r = (x % 100) as u32;
            let bit = ((x >> 16) & 1) as u8;
            if r < gc_pct {
                out.push(1 + bit); // C(1) or G(2)
            } else {
                out.push(if bit == 0 { 0 } else { 3 }); // A(0) or T(3)
            }
        }
        out
    }

    fn make_graph(k: usize, seqs: Vec<Vec<u8>>, edges: &[(u32, bool, u32, bool)]) -> Graph {
        let nn = seqs.len();
        let mut nodes = Vec::with_capacity(nn);
        for seq in seqs {
            let l = seq.len();
            nodes.push(Node {
                seq,
                sum: (l as f64) * 30.0,
                nk: l.max(1) as u32,
                alive: true,
                prof: Vec::new(),
            });
        }
        let mut g = Graph {
            k,
            nodes,
            adj: vec![Vec::new(); 2 * nn],
            uloc: Vec::new(),
            unk: Vec::new(),
        };
        for &(u, ur, v, vr) in edges {
            let a = exit_end(u, ur);
            let b = entry_end(v, vr);
            g.adj[a as usize].push(b);
            g.adj[b as usize].push(a);
        }
        g.symmetrize();
        g
    }

    fn empty_mapped(nn: usize, ns: usize, depth: f32) -> Mapped {
        Mapped {
            prof: vec![vec![depth; ns]; nn],
            links: HashMap::new(),
            sample_links: (0..ns).map(|_| HashMap::new()).collect(),
            bp_prof: Vec::new(),
        }
    }

    fn empty_m3(nn: usize) -> M3Result {
        M3Result {
            bubbles: Vec::new(),
            is_strain_arm: vec![false; nn],
            is_shared_anchor: vec![false; nn],
            n_diff: 0,
            n_phase: 0,
            n_collapsed: 0,
        }
    }

    #[test]
    fn test_soft_bins_5col_and_long_compat() {
        let p5 = tmp_path("sb5");
        std::fs::write(
            &p5,
            "unitig_id\tprimary_bin\tposterior\tbin_probs\tcopy_est\n\
             u0\t0\t0.95\t0:0.95\t0:1\n\
             u1\t0\t0.52\t0:0.52,1:0.48\t0:1,1:1\n\
             u2\t-1\t0.0\t-\t-\n",
        )
        .unwrap();
        let (b5, n5) = load_soft_bins(&p5, 3);
        assert_eq!(n5, 2);
        assert_eq!(b5[0].primary_bin, 0);
        assert_eq!(b5[0].copy_est, vec![(0, 1.0)]);
        assert_eq!(b5[1].copy_est, vec![(0, 1.0), (1, 1.0)]);
        assert_eq!(b5[2].primary_bin, -1);
        let _ = std::fs::remove_file(&p5);

        let pl = tmp_path("sblong");
        std::fs::write(
            &pl,
            "unitig_id\tbin_id\tresp\tcopy_est\n\
             u0\t2\t0.80\t1.0\n\
             u1\t2\t0.60\t1.0\n\
             u1\t5\t0.40\t2.0\n",
        )
        .unwrap();
        let (bl, nl) = load_soft_bins(&pl, 3);
        assert_eq!(nl, 2);
        assert_eq!(bl[1].primary_bin, 2);
        assert_eq!(bl[1].copy_est, vec![(2, 1.0), (5, 2.0)]);
        let _ = std::fs::remove_file(&pl);
    }

    #[test]
    fn test_mode_a_fork_prior_and_rc_symmetry() {
        let k = 21usize;
        let km1 = k - 1;
        let s0 = make_seq_codes(10, 900);
        let mut s1 = s0[s0.len() - km1..].to_vec();
        s1.extend_from_slice(&make_seq_codes(11, 380));
        let mut s2 = s1[s1.len() - km1..].to_vec();
        s2.extend_from_slice(&make_seq_codes(12, 700));
        let mut s3 = s0[s0.len() - km1..].to_vec();
        s3.extend_from_slice(&make_seq_codes(13, 380));
        let mut s4 = s3[s3.len() - km1..].to_vec();
        s4.extend_from_slice(&make_seq_codes(14, 700));

        let g = make_graph(
            k,
            vec![s0, s1, s2, s3, s4],
            &[(0, false, 1, false), (1, false, 2, false), (0, false, 3, false), (3, false, 4, false)],
        );
        let m = empty_mapped(5, 1, 200.0);
        let m3 = empty_m3(5);
        let mut sf = SoftFlowData::empty(5);
        sf.has_bins = true;
        for u in 0..5 {
            sf.bins[u] = SoftBin {
                primary_bin: 0,
                posterior: 0.99,
                probs: vec![(0, 0.99)],
                copy_est: vec![(0, 1.0)],
            };
        }

        let fp_path = tmp_path("fp_a");
        std::fs::write(
            &fp_path,
            "u_in\torient_in\tu_out\torient_out\tmid_unitigs\tpatch_seq\tweight\tsource\tbin_id\tgap_bp\n\
             u2\t-\tu0\t-\tu1-\t.\t8.5\txcohort_gfa_k21\t-1\t0\n",
        )
        .unwrap();
        let priors = load_fork_priors(&fp_path, 5);
        assert_eq!(priors.n_mode_a, 1);
        assert_eq!(priors.n_mode_b, 0);
        let _ = std::fs::remove_file(&fp_path);

        let opts = UnifiedFlowOpts::default();
        let (ctgs, _, st) = resolve_unified_per_bin(&g, &m, &m3, &sf, &priors, 150.0, 1, &opts);
        assert!(st.total_mode_a_used >= 1);
        let stitched = ctgs.iter().find(|c| c.nodes.len() == 3).expect("expected 3-node stitched contig");
        let uids: HashSet<u32> = stitched.nodes.iter().map(|&(u, _)| u).collect();
        assert!(uids.contains(&0) && uids.contains(&1) && uids.contains(&2));
        assert!(!uids.contains(&3) && !uids.contains(&4));
    }

    #[test]
    fn test_mode_b_lowercase_patch_and_ovl_and_rc_roundtrip() {
        let k = 31usize;
        let s0 = make_seq_codes(20, 500);
        let s1 = make_seq_codes(21, 500);
        let mut s2 = s1[s1.len() - 25..].to_vec();
        s2.extend_from_slice(&make_seq_codes(22, 475));

        let g = make_graph(k, vec![s0, s1, s2], &[]);
        let m = empty_mapped(3, 1, 200.0);
        let m3 = empty_m3(3);
        let mut sf = SoftFlowData::empty(3);
        sf.has_bins = true;
        for u in 0..3 {
            sf.bins[u] = SoftBin {
                primary_bin: 0,
                posterior: 0.99,
                probs: vec![(0, 0.99)],
                copy_est: vec![(0, 1.0)],
            };
        }

        let steps = vec![
            WalkStep { u: 0, rev: false, join: JoinKind::Start },
            WalkStep { u: 1, rev: false, join: JoinKind::Patch(b"acgttgca".to_vec()) },
            WalkStep { u: 2, rev: false, join: JoinKind::Overlap(25) },
        ];
        let fwd_seq = assemble_steps_ascii(&g, &steps);
        let rev_seq = assemble_steps_ascii(&g, &rc_walk_steps(&steps));
        assert_eq!(rev_seq, rc_ascii_preserve_case(&fwd_seq));

        let fp_path = tmp_path("fp_b");
        std::fs::write(
            &fp_path,
            "u_in\torient_in\tu_out\torient_out\tmid_unitigs\tpatch_seq\tweight\tsource\tbin_id\tgap_bp\n\
             u0\t+\tu1\t+\t.\tacgttgca\t5.0\tlocal_read_closure_read\t0\t8\n\
             u1\t+\tu2\t+\t.\tOVL:25\t6.0\tlocal_read_closure_ovl\t0\t-25\n",
        )
        .unwrap();
        let priors = load_fork_priors(&fp_path, 3);
        assert_eq!(priors.n_mode_b, 2);
        let _ = std::fs::remove_file(&fp_path);

        let opts = UnifiedFlowOpts::default();
        let (ctgs, _, st) = resolve_unified_per_bin(&g, &m, &m3, &sf, &priors, 150.0, 1, &opts);
        assert_eq!(ctgs.len(), 1);
        assert_eq!(st.total_mode_b_patch_used, 1);
        assert_eq!(st.total_mode_b_ovl_used, 1);
        assert_eq!(st.total_mode_b_patch_bp, 8);
        assert_eq!(ctgs[0].seq_ascii.len(), 1483);
        let s_str = String::from_utf8(ctgs[0].seq_ascii.clone()).unwrap();
        assert!(s_str.contains("acgttgca") || s_str.contains("tgcaacgt"));
        assert!(!s_str.contains('N') && !s_str.contains('n'));
    }

    #[test]
    fn test_multi_owner_copy_firewall_no_third_bin_leak() {
        let k = 21usize;
        let km1 = k - 1;
        let s1 = make_seq_codes(31, 450);
        let mut s0 = make_seq_codes(30, 800);
        s0.extend_from_slice(&s1[..km1]);
        let mut s2 = s1[s1.len() - km1..].to_vec();
        s2.extend_from_slice(&make_seq_codes(32, 800));
        let mut s3 = make_seq_codes(33, 800);
        s3.extend_from_slice(&s1[..km1]);
        let mut s4 = s1[s1.len() - km1..].to_vec();
        s4.extend_from_slice(&make_seq_codes(34, 800));
        let mut s5 = make_seq_codes(35, 800);
        s5.extend_from_slice(&s1[..km1]);
        let mut s6 = s1[s1.len() - km1..].to_vec();
        s6.extend_from_slice(&make_seq_codes(36, 800));

        let g = make_graph(
            k,
            vec![s0, s1, s2, s3, s4, s5, s6],
            &[
                (0, false, 1, false),
                (1, false, 2, false),
                (3, false, 1, false),
                (1, false, 4, false),
                (5, false, 1, false),
                (1, false, 6, false),
            ],
        );
        let m = empty_mapped(7, 1, 200.0);
        let m3 = empty_m3(7);
        let mut sf = SoftFlowData::empty(7);
        sf.has_bins = true;
        let set_single = |sf: &mut SoftFlowData, u: usize, b: i32| {
            sf.bins[u] = SoftBin {
                primary_bin: b,
                posterior: 0.99,
                probs: vec![(b, 0.99)],
                copy_est: vec![(b, 1.0)],
            };
        };
        set_single(&mut sf, 0, 0);
        set_single(&mut sf, 2, 0);
        set_single(&mut sf, 3, 1);
        set_single(&mut sf, 4, 1);
        set_single(&mut sf, 5, 2);
        set_single(&mut sf, 6, 2);
        sf.bins[1] = SoftBin {
            primary_bin: 0,
            posterior: 0.5,
            probs: vec![(0, 0.5), (1, 0.5)],
            copy_est: vec![(0, 1.0), (1, 1.0)],
        };

        let opts = UnifiedFlowOpts { threads: 4, ..Default::default() };
        let (ctgs, _, st) = resolve_unified_per_bin(&g, &m, &m3, &sf, &ForkPriorIndex::empty(), 150.0, 1, &opts);
        let b0_has_u1 = ctgs.iter().any(|c| c.bin_id == 0 && c.nodes.iter().any(|&(u, _)| u == 1));
        let b1_has_u1 = ctgs.iter().any(|c| c.bin_id == 1 && c.nodes.iter().any(|&(u, _)| u == 1));
        let b2_has_u1 = ctgs.iter().any(|c| c.bin_id == 2 && c.nodes.iter().any(|&(u, _)| u == 1));
        assert!(b0_has_u1, "bin 0 must incorporate shared copy u1");
        assert!(b1_has_u1, "bin 1 must incorporate shared copy u1");
        assert!(!b2_has_u1, "bin 2 MUST NOT steal u1 across third-bin firewall");
        assert_eq!(st.bins[0].n_shared_copy_unitigs, 1);
        assert_eq!(st.bins[1].n_shared_copy_unitigs, 1);
        assert_eq!(st.bins[2].n_shared_copy_unitigs, 0);
    }

    #[test]
    fn test_emit_strain_neg_pairs_canonical_and_min_g() {
        let mut m3 = empty_m3(10);
        // High-confidence StrainDiff (g_nb=42.5 >= max(10.55, 20.0)) -> KEPT
        m3.bubbles.push(StrainBubble {
            left_end: 2,
            right_end: 8,
            v1: 5,
            v1_rev: false,
            v2: 2,
            v2_rev: false,
            g_nb: 42.5,
            crit: 10.55,
            class: BubbleClass::StrainDiff,
        });
        // Weak StrainDiff (g_nb=14.0 < 20.0, #828 g29 oversplit guard!) -> FILTERED
        m3.bubbles.push(StrainBubble {
            left_end: 2,
            right_end: 8,
            v1: 3,
            v1_rev: false,
            v2: 4,
            v2_rev: false,
            g_nb: 14.0,
            crit: 10.55,
            class: BubbleClass::StrainDiff,
        });
        // Diploid / S=1 StrainPhase -> FILTERED
        m3.bubbles.push(StrainBubble {
            left_end: 2,
            right_end: 8,
            v1: 6,
            v1_rev: false,
            v2: 7,
            v2_rev: false,
            g_nb: 50.0,
            crit: 10.55,
            class: BubbleClass::StrainPhase,
        });
        let p = tmp_path("neg");
        let n = emit_strain_neg_pairs(&m3, &p, 20.0);
        assert_eq!(n, 1);
        let txt = std::fs::read_to_string(&p).unwrap();
        let _ = std::fs::remove_file(&p);
        let lines: Vec<&str> = txt.lines().collect();
        assert_eq!(lines[0], "u1\tu2\tweight\tsource\tg_nb\tcrit\tanchors");
        assert_eq!(lines[1], "u2\tu5\t42.5000\tbubble_lrt_strain_diff\t42.5000\t10.5500\tu1,u4");
    }

    #[test]
    fn test_determinism_1t_eq_4t_and_circular_phage() {
        let k = 21usize;
        let km1 = k - 1;
        let mut s_circ = make_seq_codes(40, 3000);
        let tail = s_circ[..km1].to_vec();
        s_circ.extend_from_slice(&tail);

        let s1 = make_seq_codes(41, 600);
        let mut s2 = s1[s1.len() - km1..].to_vec();
        s2.extend_from_slice(&make_seq_codes(42, 350));
        let mut s3 = s2[s2.len() - km1..].to_vec();
        s3.extend_from_slice(&make_seq_codes(43, 600));

        let g = make_graph(
            k,
            vec![s_circ, s1, s2, s3],
            &[(0, false, 0, false), (1, false, 2, false), (2, false, 3, false)],
        );
        let m = empty_mapped(4, 1, 200.0);
        let m3 = empty_m3(4);
        let mut sf = SoftFlowData::empty(4);
        sf.has_bins = true;
        sf.bins[0] = SoftBin { primary_bin: 0, posterior: 0.99, probs: vec![(0, 0.99)], copy_est: vec![(0, 1.0)] };
        for u in 1..4 {
            sf.bins[u] = SoftBin { primary_bin: 1, posterior: 0.99, probs: vec![(1, 0.99)], copy_est: vec![(1, 1.0)] };
        }

        let o1 = UnifiedFlowOpts { threads: 1, ..Default::default() };
        let o4 = UnifiedFlowOpts { threads: 4, ..Default::default() };
        let (c1, _, st1) = resolve_unified_per_bin(&g, &m, &m3, &sf, &ForkPriorIndex::empty(), 150.0, 1, &o1);
        let (c4, _, st4) = resolve_unified_per_bin(&g, &m, &m3, &sf, &ForkPriorIndex::empty(), 150.0, 1, &o4);
        assert_eq!(c1.len(), c4.len());
        for (a, b) in c1.iter().zip(c4.iter()) {
            assert_eq!(a.bin_id, b.bin_id);
            assert_eq!(a.seq_ascii, b.seq_ascii);
            assert_eq!(a.circular, b.circular);
            assert_eq!(a.nodes, b.nodes);
        }
        assert!(st1.bins[0].is_circular && st1.bins[0].n_verified_circ == 1);
        assert_eq!(st1.bins[0].bp, 3000);
        assert_eq!(st1.total_bp, st4.total_bp);
        assert_eq!(st1.bins[1].n_lt1k_unitigs, 3);
    }

    #[test]
    fn test_comp_repeat_flow_s1_tied_depth_zero_pe_gc_and_emb() {
        // #827 Idea #2: S=1 tied-depth 2x2 repeat `A, C -> R -> B, D` with 0 PE links!
        // A (u0), B (u1): 64% GC, bin 0, clade-0 embedding [1, 0, 0, 0], depth 30x
        // C (u2), D (u3): 38% GC, bin 1, clade-1 embedding [0, 1, 0, 0], depth 30x (IDENTICAL depth!)
        // R (u4): 800 bp shared repeat, unowned (or shared 0:1,1:1), depth 60x (= 30 + 30 additive!)
        let k = 21usize;
        let km1 = k - 1;
        let sr = make_seq_codes(99, 1500);
        let mut sa = make_gc_biased_seq(101, 2600, 64);
        sa.extend_from_slice(&sr[..km1]);
        let mut sb = sr[sr.len() - km1..].to_vec();
        sb.extend_from_slice(&make_gc_biased_seq(102, 2600, 64));
        let mut sc = make_gc_biased_seq(103, 2600, 38);
        sc.extend_from_slice(&sr[..km1]);
        let mut sd = sr[sr.len() - km1..].to_vec();
        sd.extend_from_slice(&make_gc_biased_seq(104, 2600, 38));

        let g = make_graph(
            k,
            vec![sa, sb, sc, sd, sr],
            &[
                (0, false, 4, false), // A -> R
                (4, false, 1, false), // R -> B
                (2, false, 4, false), // C -> R
                (4, false, 3, false), // R -> D
            ],
        );
        // S=1, 0 PE links, identical read depth 30x on A,B,C,D and 60x on R!
        let rl = 150.0f64;
        let mut m = empty_mapped(5, 1, 0.0);
        for u in 0..4 {
            let eff = (g.nodes[u].len() as f64 + rl - k as f64).max(1.0);
            m.prof[u][0] = (30.0 * eff / rl) as f32;
        }
        {
            let eff = (g.nodes[4].len() as f64 + rl - k as f64).max(1.0);
            m.prof[4][0] = (60.0 * eff / rl) as f32;
        }
        let m3 = empty_m3(5);

        let mut sf = SoftFlowData::empty(5);
        sf.has_bins = true;
        sf.has_emb = true;
        sf.dim = 4;
        sf.bins[0] = SoftBin { primary_bin: 0, posterior: 0.99, probs: vec![(0, 0.99)], copy_est: vec![(0, 1.0)] };
        sf.bins[1] = SoftBin { primary_bin: 0, posterior: 0.99, probs: vec![(0, 0.99)], copy_est: vec![(0, 1.0)] };
        sf.bins[2] = SoftBin { primary_bin: 1, posterior: 0.99, probs: vec![(1, 0.99)], copy_est: vec![(1, 1.0)] };
        sf.bins[3] = SoftBin { primary_bin: 1, posterior: 0.99, probs: vec![(1, 0.99)], copy_est: vec![(1, 1.0)] };
        // Leave R (u4) UNOWNED to prove additive depth + composition resolves it even on Round 1!
        sf.emb[0] = vec![1.0, 0.0, 0.0, 0.0];
        sf.emb[1] = vec![0.98, 0.19, 0.0, 0.0];
        sf.emb[2] = vec![0.0, 1.0, 0.0, 0.0];
        sf.emb[3] = vec![0.10, 0.99, 0.0, 0.0];
        sf.emb[4] = vec![0.707, 0.707, 0.0, 0.0];

        // With comp_repeat_flow=true -> resolves BOTH A->R->B (bin 0) AND C->R->D (bin 1)!
        let opts_on = UnifiedFlowOpts { comp_repeat_flow: true, ..Default::default() };
        let (ctgs_on, _, st_on) = resolve_unified_per_bin(&g, &m, &m3, &sf, &ForkPriorIndex::empty(), rl, 1, &opts_on);
        assert_eq!(st_on.total_comp_repeat_resolved, 2);
        assert_eq!(ctgs_on.len(), 2, "expected 1 stitched contig per genome");
        let b0 = ctgs_on.iter().find(|c| c.bin_id == 0).unwrap();
        let b1 = ctgs_on.iter().find(|c| c.bin_id == 1).unwrap();
        let b0_u: HashSet<u32> = b0.nodes.iter().map(|&(u, _)| u).collect();
        let b1_u: HashSet<u32> = b1.nodes.iter().map(|&(u, _)| u).collect();
        assert_eq!(b0_u, HashSet::from([0, 4, 1]), "bin 0 must stitch A->R->B");
        assert_eq!(b1_u, HashSet::from([2, 4, 3]), "bin 1 must stitch C->R->D");

        // Ablation: comp_repeat_flow=false -> leaves repeat unresolved (4 separate contigs)
        let opts_off = UnifiedFlowOpts { comp_repeat_flow: false, ..Default::default() };
        let (ctgs_off, _, st_off) = resolve_unified_per_bin(&g, &m, &m3, &sf, &ForkPriorIndex::empty(), rl, 1, &opts_off);
        assert_eq!(st_off.total_comp_repeat_resolved, 0);
        assert_eq!(ctgs_off.len(), 4);
    }

    #[test]
    fn test_lossless_clean_preserves_bubbles_and_trims_only_1cov_tips() {
        // Construct graph: u0 -> {u1 (10% minor allele bubble arm, cov=3), u2 (major allele, cov=30)} -> u3,
        // PLUS u0 -> u4 (1-cov sequencing error dead-end tip, len=30, cov=1.0),
        // PLUS u0 -> u5 (real 5x dead-end branch, len=30, cov=5.0).
        let k = 21usize;
        let km1 = k - 1;
        let s0 = make_seq_codes(70, 200);
        let mut s1 = s0[s0.len() - km1..].to_vec();
        s1.extend_from_slice(&make_seq_codes(71, 25));
        let mut s2 = s0[s0.len() - km1..].to_vec();
        s2.extend_from_slice(&make_seq_codes(72, 25));
        let mut s3 = s1[s1.len() - km1..].to_vec();
        s3.extend_from_slice(&make_seq_codes(73, 200));
        // align end of s2 with start of s3
        let l2 = s2.len();
        s2[l2 - km1..].copy_from_slice(&s3[..km1]);
        let mut s4 = s0[s0.len() - km1..].to_vec();
        s4.extend_from_slice(&make_seq_codes(74, 12));
        let mut s5 = s0[s0.len() - km1..].to_vec();
        s5.extend_from_slice(&make_seq_codes(75, 12));

        let mut g = make_graph(
            k,
            vec![s0, s1, s2, s3, s4, s5],
            &[
                (0, false, 1, false),
                (1, false, 3, false),
                (0, false, 2, false),
                (2, false, 3, false),
                (0, false, 4, false),
                (0, false, 5, false),
            ],
        );
        // Set coverages: u1 = 3.0 (10% minor bubble!), u2 = 30.0, u4 = 1.0 (1-cov err tip), u5 = 5.0 (real branch)
        g.nodes[1].sum = 3.0 * g.nodes[1].nk as f64;
        g.nodes[4].sum = 1.0 * g.nodes[4].nk as f64;
        g.nodes[5].sum = 5.0 * g.nodes[5].nk as f64;

        g.clean_lossless();
        // Only u4 (1-cov error tip) is removed -> 5 alive nodes remain (both bubble arms u1 & u2 + real branch u5 preserved!)
        assert_eq!(g.n_alive(), 5, "clean_lossless must preserve minor bubble u1 and 5x tip u5, removing only 1-cov tip u4");
    }
}
