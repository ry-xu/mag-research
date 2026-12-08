// softflow.rs: FlowRASM v5.2 Native SoftFlow-EM Engine (Pure std-only Rust, 0 external crates)
//   1. Binary graph checkpointing (--save-graph / --load-graph) for ~1-2s pure-Rust EM rounds
//   2. Unitig embedding loader (--unitig-emb: b"UEMB" u32 N, u32 D, N * (u32 uid, f32[D]))
//   3. Soft-bin posterior loader (--soft-bins: unitig_id \t primary_bin \t posterior \t bin_probs)
//   4. Diploid eukaryote vs bacterial sister-strain bubble classifier (--diploid-mode)

use crate::graph::{Graph, Node};
use crate::kmer::{Kctx, Okm};
use crate::paths::Mapped;
use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Read, Write};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum DiploidMode {
    Off,
    Preserve,
    Auto,
    Collapse,
}

impl DiploidMode {
    pub fn parse(s: &str) -> Self {
        match s {
            "off" | "none" => DiploidMode::Off,
            "preserve" => DiploidMode::Preserve,
            "auto" => DiploidMode::Auto,
            "collapse" => DiploidMode::Collapse,
            other => panic!("unknown --diploid-mode: {} (expected off|preserve|auto|collapse)", other),
        }
    }
}

#[derive(Clone, Default)]
pub struct SoftBin {
    pub primary_bin: i32,
    pub posterior: f32,
    pub probs: Vec<(i32, f32)>,    // sorted by bin id
    pub copy_est: Vec<(i32, f32)>, // sorted by bin id (unified_v4 multi-owner flow-conserved copies)
}

impl SoftBin {
    pub fn is_assigned(&self) -> bool {
        self.primary_bin >= 0 && !self.probs.is_empty()
    }
    pub fn max_p(&self) -> f32 {
        self.probs.iter().map(|&(_, p)| p).fold(0.0f32, f32::max)
    }
}

pub struct SoftFlowData {
    pub dim: usize,
    pub emb: Vec<Vec<f32>>,   // indexed by uid (empty vec if unembedded)
    pub bins: Vec<SoftBin>,   // indexed by uid
    pub has_emb: bool,
    pub has_bins: bool,
}

impl SoftFlowData {
    pub fn empty(nn: usize) -> Self {
        Self {
            dim: 0,
            emb: vec![Vec::new(); nn],
            bins: vec![SoftBin { primary_bin: -1, posterior: 0.0, probs: Vec::new(), copy_est: Vec::new() }; nn],
            has_emb: false,
            has_bins: false,
        }
    }

    pub fn active(&self) -> bool {
        self.has_emb || self.has_bins
    }
}

pub fn emb_cos(a: &[f32], b: &[f32]) -> Option<f32> {
    if a.is_empty() || b.is_empty() || a.len() != b.len() {
        return None;
    }
    let mut dot = 0.0f32;
    let mut na = 0.0f32;
    let mut nb = 0.0f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    let den = (na * nb).sqrt();
    if den < 1e-9 {
        None
    } else {
        Some((dot / den).clamp(-1.0, 1.0))
    }
}

pub fn soft_p_same(a: &[(i32, f32)], b: &[(i32, f32)]) -> Option<f32> {
    if a.is_empty() || b.is_empty() {
        return None;
    }
    let mut s = 0.0f32;
    let (mut i, mut j) = (0usize, 0usize);
    while i < a.len() && j < b.len() {
        if a[i].0 == b[j].0 {
            s += a[i].1 * b[j].1;
            i += 1;
            j += 1;
        } else if a[i].0 < b[j].0 {
            i += 1;
        } else {
            j += 1;
        }
    }
    Some(s.clamp(0.0, 1.0))
}

fn parse_uid(tok: &str) -> Option<usize> {
    let s = tok.trim();
    let s = s.strip_prefix('u').or_else(|| s.strip_prefix('n')).unwrap_or(s);
    s.parse::<usize>().ok()
}

pub fn load_unitig_emb(path: &str, nn: usize) -> (usize, Vec<Vec<f32>>, usize) {
    let mut f = BufReader::new(File::open(path).unwrap_or_else(|e| panic!("open --unitig-emb {}: {}", path, e)));
    let mut magic = [0u8; 4];
    f.read_exact(&mut magic).expect("read UEMB magic");
    assert!(&magic == b"UEMB", "invalid --unitig-emb magic {:?} (expected b\"UEMB\")", magic);
    let mut buf4 = [0u8; 4];
    f.read_exact(&mut buf4).expect("read N");
    let n = u32::from_le_bytes(buf4) as usize;
    f.read_exact(&mut buf4).expect("read D");
    let d = u32::from_le_bytes(buf4) as usize;
    assert!(d > 0 && d <= 4096, "invalid UEMB dim {}", d);

    let mut emb = vec![Vec::new(); nn];
    let mut raw = vec![0u8; d * 4];
    let mut loaded = 0usize;
    for _ in 0..n {
        f.read_exact(&mut buf4).expect("read uid");
        let uid = u32::from_le_bytes(buf4) as usize;
        f.read_exact(&mut raw).expect("read f32[D]");
        if uid < nn {
            let mut v = Vec::with_capacity(d);
            let mut norm2 = 0.0f32;
            for c in raw.chunks_exact(4) {
                let x = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                let x = if x.is_finite() { x } else { 0.0 };
                norm2 += x * x;
                v.push(x);
            }
            let norm = norm2.sqrt();
            if norm > 1e-9 {
                for x in v.iter_mut() {
                    *x /= norm;
                }
                emb[uid] = v;
                loaded += 1;
            }
        }
    }
    (d, emb, loaded)
}

fn parse_kv_pairs(s: &str) -> Vec<(i32, f32)> {
    let mut out: Vec<(i32, f32)> = Vec::new();
    let s = s.trim();
    if s.is_empty() || s == "-" || s == "." || s.eq_ignore_ascii_case("none") {
        return out;
    }
    for tok in s.split(',') {
        if let Some((bs, vs)) = tok.split_once(':') {
            if let (Ok(b), Ok(v)) = (bs.trim().parse::<i32>(), vs.trim().parse::<f32>()) {
                if b >= 0 && v > 0.0 && v.is_finite() {
                    out.push((b, v));
                }
            }
        }
    }
    out.sort_by_key(|&(b, _)| b);
    out
}

pub fn load_soft_bins(path: &str, nn: usize) -> (Vec<SoftBin>, usize) {
    let f = BufReader::new(File::open(path).unwrap_or_else(|e| panic!("open --soft-bins {}: {}", path, e)));
    let mut bins = vec![SoftBin { primary_bin: -1, posterior: 0.0, probs: Vec::new(), copy_est: Vec::new() }; nn];
    let mut long_mode = false;
    let mut saw_header = false;
    for line in f.lines() {
        let line = line.unwrap();
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let cols: Vec<&str> = line.split('\t').collect();
        if !saw_header && (cols[0].eq_ignore_ascii_case("unitig_id") || cols[0].eq_ignore_ascii_case("uid")) {
            saw_header = true;
            if cols.len() >= 3 && (cols[1].eq_ignore_ascii_case("bin_id") || cols[2].eq_ignore_ascii_case("resp")) {
                long_mode = true;
            }
            continue;
        }
        saw_header = true;
        if cols.len() < 3 {
            continue;
        }
        let uid = match parse_uid(cols[0]) {
            Some(u) if u < nn => u,
            _ => continue,
        };
        if long_mode {
            let bid = cols[1].trim().parse::<i32>().unwrap_or(-1);
            let resp = cols[2].trim().parse::<f32>().unwrap_or(0.0);
            let copy = if cols.len() >= 4 { cols[3].trim().parse::<f32>().unwrap_or(0.0) } else { 0.0 };
            if bid >= 0 && resp > 0.0 && resp.is_finite() {
                bins[uid].probs.push((bid, resp));
                if copy > 0.0 && copy.is_finite() {
                    bins[uid].copy_est.push((bid, copy));
                }
            }
        } else {
            let primary_bin = cols[1].trim().parse::<i32>().unwrap_or(-1);
            let posterior = cols[2].trim().parse::<f32>().unwrap_or(0.0);
            let mut probs = if cols.len() >= 4 { parse_kv_pairs(cols[3]) } else { Vec::new() };
            let copy_est = if cols.len() >= 5 { parse_kv_pairs(cols[4]) } else { Vec::new() };
            if probs.is_empty() && primary_bin >= 0 && posterior > 0.0 {
                probs.push((primary_bin, posterior));
            }
            bins[uid] = SoftBin { primary_bin, posterior, probs, copy_est };
        }
    }
    let mut loaded = 0usize;
    for sb in bins.iter_mut() {
        if long_mode && !sb.probs.is_empty() {
            sb.probs.sort_by_key(|&(b, _)| b);
            sb.copy_est.sort_by_key(|&(b, _)| b);
            let mut best_b = -1i32;
            let mut best_p = -1.0f32;
            for &(b, p) in &sb.probs {
                if p > best_p || (p == best_p && (best_b < 0 || b < best_b)) {
                    best_p = p;
                    best_b = b;
                }
            }
            sb.primary_bin = best_b;
            sb.posterior = best_p.max(0.0);
        }
        if !sb.probs.is_empty() || !sb.copy_est.is_empty() {
            loaded += 1;
        }
    }
    (bins, loaded)
}

// === Binary Graph Checkpoint (b"BMRG0001") for ~1-2s pure-Rust EM rounds ===

pub fn save_graph_ckpt(path: &str, g: &Graph, m: &Mapped, read_len: usize, nsamples: usize) {
    let mut w = BufWriter::new(File::create(path).unwrap_or_else(|e| panic!("create ckpt {}: {}", path, e)));
    w.write_all(b"BMRG0001").unwrap();
    w.write_all(&(g.k as u32).to_le_bytes()).unwrap();
    w.write_all(&(read_len as u32).to_le_bytes()).unwrap();
    w.write_all(&(nsamples as u32).to_le_bytes()).unwrap();
    w.write_all(&(g.nodes.len() as u32).to_le_bytes()).unwrap();
    for (u, nd) in g.nodes.iter().enumerate() {
        w.write_all(&(nd.seq.len() as u32).to_le_bytes()).unwrap();
        w.write_all(&nd.seq).unwrap();
        w.write_all(&nd.sum.to_le_bytes()).unwrap();
        w.write_all(&nd.nk.to_le_bytes()).unwrap();
        w.write_all(&[if nd.alive { 1u8 } else { 0u8 }]).unwrap();
        for side in 0..2 {
            let a = &g.adj[2 * u + side];
            w.write_all(&(a.len() as u32).to_le_bytes()).unwrap();
            for &e in a {
                w.write_all(&e.to_le_bytes()).unwrap();
            }
        }
        for s in 0..nsamples {
            let v = if u < m.prof.len() && s < m.prof[u].len() { m.prof[u][s] } else { 0.0 };
            w.write_all(&v.to_le_bytes()).unwrap();
        }
    }
    let mut lvec: Vec<(u64, u32)> = m.links.iter().map(|(&k, &v)| (k, v)).collect();
    lvec.sort_unstable_by_key(|&(k, _)| k);
    w.write_all(&(lvec.len() as u64).to_le_bytes()).unwrap();
    for (k, v) in lvec {
        w.write_all(&k.to_le_bytes()).unwrap();
        w.write_all(&v.to_le_bytes()).unwrap();
    }
    w.flush().unwrap();
}

pub fn load_graph_ckpt(path: &str) -> (Graph, Mapped, usize, usize) {
    let mut r = BufReader::new(File::open(path).unwrap_or_else(|e| panic!("open ckpt {}: {}", path, e)));
    let mut magic = [0u8; 8];
    r.read_exact(&mut magic).expect("read BMRG magic");
    assert!(&magic == b"BMRG0001", "invalid graph ckpt magic {:?}", magic);
    let read_u32 = |r: &mut BufReader<File>| -> u32 {
        let mut b = [0u8; 4];
        r.read_exact(&mut b).unwrap();
        u32::from_le_bytes(b)
    };
    let read_u64 = |r: &mut BufReader<File>| -> u64 {
        let mut b = [0u8; 8];
        r.read_exact(&mut b).unwrap();
        u64::from_le_bytes(b)
    };
    let read_f32 = |r: &mut BufReader<File>| -> f32 {
        let mut b = [0u8; 4];
        r.read_exact(&mut b).unwrap();
        f32::from_le_bytes(b)
    };
    let read_f64 = |r: &mut BufReader<File>| -> f64 {
        let mut b = [0u8; 8];
        r.read_exact(&mut b).unwrap();
        f64::from_le_bytes(b)
    };
    let k = read_u32(&mut r) as usize;
    let read_len = read_u32(&mut r) as usize;
    let ns = read_u32(&mut r) as usize;
    let nn = read_u32(&mut r) as usize;

    let mut nodes = Vec::with_capacity(nn);
    let mut adj = vec![Vec::new(); 2 * nn];
    let mut prof = Vec::with_capacity(nn);
    for u in 0..nn {
        let slen = read_u32(&mut r) as usize;
        let mut seq = vec![0u8; slen];
        r.read_exact(&mut seq).unwrap();
        let sum = read_f64(&mut r);
        let nk = read_u32(&mut r);
        let mut ab = [0u8; 1];
        r.read_exact(&mut ab).unwrap();
        let alive = ab[0] != 0;
        for side in 0..2 {
            let alen = read_u32(&mut r) as usize;
            let mut av = Vec::with_capacity(alen);
            for _ in 0..alen {
                av.push(read_u32(&mut r));
            }
            adj[2 * u + side] = av;
        }
        let mut pv = Vec::with_capacity(ns);
        for _ in 0..ns {
            pv.push(read_f32(&mut r));
        }
        nodes.push(Node { seq, sum, nk, alive, prof: Vec::new() });
        prof.push(pv);
    }
    let n_links = read_u64(&mut r) as usize;
    let mut links = HashMap::with_capacity(n_links);
    for _ in 0..n_links {
        let lk = read_u64(&mut r);
        let lv = read_u32(&mut r);
        links.insert(lk, lv);
    }
    let g = Graph { k, nodes, adj, uloc: Vec::new(), unk: Vec::new() };
    let m = Mapped { prof, links, sample_links: (0..ns).map(|_| HashMap::new()).collect(), bp_prof: Vec::new() };
    (g, m, read_len, ns)
}

// === Diploid Eukaryote vs Sister-Strain Bubble Classifier & Resolver ===

#[derive(Default, Debug)]
pub struct DiploidStats {
    pub total_bubbles: usize,
    pub n_diploid: usize,
    pub n_strain: usize,
    pub n_other: usize,
    pub collapsed: usize,
    pub collapsed_bp: usize,
}

pub(crate) fn seq_similarity_proxy(a: &[u8], b: &[u8]) -> f64 {
    if a.is_empty() || b.is_empty() {
        return 0.0;
    }
    let (short, long) = if a.len() <= b.len() { (a, b) } else { (b, a) };
    // Exact Hamming on same-length (or near-same-length <= 2 bp diff) SNP bubbles
    if long.len() == short.len() {
        let n = short.len();
        let mut fwd = 0usize;
        let mut rev = 0usize;
        for i in 0..n {
            if short[i] == long[i] {
                fwd += 1;
            }
            let rcb = if long[n - 1 - i] < 4 { 3 - long[n - 1 - i] } else { 4 };
            if short[i] == rcb {
                rev += 1;
            }
        }
        return (fwd.max(rev) as f64) / (n as f64);
    }
    // Canonical 15-mer containment for indel bubbles (k=15 -> ~ANI^15, invert via powf(1/15))
    let k = 15usize;
    if short.len() < k {
        return 0.0;
    }
    let c = Kctx::new(k);
    let mut set: HashSet<u64> = HashSet::with_capacity(long.len());
    let mut x = Okm::<1>::new();
    let mut run = 0usize;
    for &base in long {
        if base > 3 {
            run = 0;
            continue;
        }
        x.push(base, &c);
        run += 1;
        if run >= k {
            set.insert(x.canon().0 .0[0]);
        }
    }
    let mut tot = 0usize;
    let mut hit = 0usize;
    let mut x2 = Okm::<1>::new();
    run = 0;
    for &base in short {
        if base > 3 {
            run = 0;
            continue;
        }
        x2.push(base, &c);
        run += 1;
        if run >= k {
            tot += 1;
            if set.contains(&x2.canon().0 .0[0]) {
                hit += 1;
            }
        }
    }
    if tot == 0 || hit == 0 {
        0.0
    } else {
        (hit as f64 / tot as f64).powf(1.0 / k as f64)
    }
}

// ==============================================================================
// Unification Pass #1 — U2: Canonical Fitted-Ploidy Allelic Call (p in {1..4})
// Replaces fixed diploid windows (0.28-0.75), D6331 component minor-AF lock,
// and DipStrain hard lock with a unified Dirichlet-Multinomial + stem-ratio
// Bayesian ploidy likelihood (p=1 haploid/multi-strain vs discrete p in {2,3,4})
// with smooth DipStrain sequence-feature evidence.
// ==============================================================================

pub const DEFAULT_ALLELIC_KAPPA: f64 = 70.0;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum AllelicClass {
    Allele,
    Strain,
    Repeat,
}

impl AllelicClass {
    pub fn as_str(self) -> &'static str {
        match self {
            AllelicClass::Allele => "ALLELE",
            AllelicClass::Strain => "STRAIN",
            AllelicClass::Repeat => "REPEAT",
        }
    }
}

#[derive(Clone, Debug)]
pub struct BubbleEvidence {
    pub bubble_id: String,
    pub comp_id: String,
    pub left_uid: String,
    pub right_uid: String,
    pub branch_uids: Vec<String>,
    pub branch_lens: Vec<usize>,
    pub sample_covs: Vec<Vec<f64>>, // [branch][sample]
    pub stem_covs: Vec<f64>,        // [sample] (empty if stem depth unavailable)
    pub seq_sim: f64,               // [0, 1] (default 1.0 if absent)
    pub sf_conflict: bool,          // SoftFlow embedding/bin conflict flag
    pub sw_p3: Option<f64>,         // optional BioSpec SW_p3 component feature
}

#[derive(Clone, Debug)]
pub struct ComponentPloidyFit {
    pub comp_id: String,
    pub ploidy: u8, // fitted integer p in {1, 2, 3, 4} (1 = haploid / multi-strain)
    pub n_bubbles: usize,
    pub ll_p: [f64; 5], // index 1..=4
    pub indel_snv_ratio: f64,
    pub f_mod3: f64,
    pub mean_chi2_df: f64,
}

#[derive(Clone, Debug)]
pub struct AllelicCallResult {
    pub class: AllelicClass,
    pub ploidy: u8,
    pub best_partition: String,
    pub log_bf_allele_vs_strain: f64,
    pub r_branches: Vec<f64>,
    pub sum_r: f64,
    pub chi2_df: f64,
    pub sd_af: f64,
    pub seq_sim: f64,
}

/// Pure-std Lanczos log-gamma (accurate to ~1e-13 for x > 0).
fn lgamma(z: f64) -> f64 {
    const G: f64 = 7.0;
    const C: [f64; 9] = [
        0.99999999999980993,
        676.5203681218851,
        -1259.1392167224028,
        771.32342877765313,
        -176.61502916214059,
        12.507343278686905,
        -0.13857109526572012,
        9.9843695780195716e-6,
        1.5056327351493116e-7,
    ];
    let x = z.max(1e-12);
    if x < 0.5 {
        let pi = std::f64::consts::PI;
        (pi / (pi * x).sin()).ln() - lgamma(1.0 - x)
    } else {
        let xm1 = x - 1.0;
        let mut a = C[0];
        for (i, &c) in C.iter().enumerate().skip(1) {
            a += c / (xm1 + i as f64);
        }
        let t = xm1 + G + 0.5;
        0.5 * (2.0 * std::f64::consts::PI).ln() + (xm1 + 0.5) * t.ln() - t + a.ln()
    }
}

fn logsumexp(vals: &[f64]) -> f64 {
    let m = vals.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if !m.is_finite() {
        return f64::NEG_INFINITY;
    }
    let s: f64 = vals.iter().map(|&v| (v - m).exp()).sum();
    m + s.ln()
}

/// Dirichlet-Multinomial log-probability for continuous/count observations `counts`
/// under concentration vector `alpha`. Scales total sample count smoothly to `N_CAP`
/// so extreme sequencing depth does not overwhelm biological dispersion.
fn log_dm_sample(counts: &[f64], alpha: &[f64]) -> f64 {
    const N_CAP: f64 = 100.0;
    let raw_n: f64 = counts.iter().sum();
    if raw_n <= 1e-9 {
        return 0.0;
    }
    let scale = if raw_n > N_CAP { N_CAP / raw_n } else { 1.0 };
    let n = raw_n * scale;
    let a_sum: f64 = alpha.iter().sum();
    let mut ll = lgamma(n + 1.0) + lgamma(a_sum) - lgamma(n + a_sum);
    for (&c, &a) in counts.iter().zip(alpha.iter()) {
        let cs = (c * scale).max(0.0);
        ll += lgamma(cs + a) - lgamma(a) - lgamma(cs + 1.0);
    }
    ll
}

fn partitions_for_ploidy(p: u8, m: usize) -> Vec<Vec<u8>> {
    match (p, m) {
        (2, 2) => vec![vec![1, 1]],
        (3, 2) => vec![vec![1, 2], vec![2, 1]],
        (3, 3) => vec![vec![1, 1, 1]],
        (4, 2) => vec![vec![1, 3], vec![2, 2], vec![3, 1]],
        (4, 3) => vec![vec![1, 1, 2], vec![1, 2, 1], vec![2, 1, 1]],
        (4, 4) => vec![vec![1, 1, 1, 1]],
        _ => Vec::new(),
    }
}

fn continuous_simplex_grid(m: usize) -> Vec<Vec<f64>> {
    let mut grid = Vec::new();
    match m {
        2 => {
            for i in 1..20 {
                let q = (i as f64) / 20.0;
                grid.push(vec![q, 1.0 - q]);
            }
        }
        3 => {
            for i in 1..10 {
                for j in 1..(10 - i) {
                    let l = 10 - i - j;
                    if l >= 1 {
                        grid.push(vec![i as f64 / 10.0, j as f64 / 10.0, l as f64 / 10.0]);
                    }
                }
            }
        }
        4 => {
            for i in 1..10 {
                for j in 1..(10 - i) {
                    for l in 1..(10 - i - j) {
                        let r = 10 - i - j - l;
                        if r >= 1 {
                            grid.push(vec![
                                i as f64 / 10.0,
                                j as f64 / 10.0,
                                l as f64 / 10.0,
                                r as f64 / 10.0,
                            ]);
                        }
                    }
                }
            }
        }
        _ => {}
    }
    grid
}

struct BubbleMetrics {
    m: usize,
    ns: usize,
    r_branches: Vec<f64>,
    sum_r: f64,
    has_stem: bool,
    af_pooled: Vec<f64>,
    tot_all: f64,
    chi2_df: f64,
    sd_af: f64,
    is_repeat: bool,
}

fn compute_bubble_metrics(ev: &BubbleEvidence) -> BubbleMetrics {
    let m = ev.sample_covs.len();
    let ns = if m > 0 { ev.sample_covs[0].len() } else { 0 };
    let mut tot_b = vec![0.0f64; m];
    for j in 0..m {
        for s in 0..ns {
            tot_b[j] += ev.sample_covs[j][s].max(0.0);
        }
    }
    let tot_all: f64 = tot_b.iter().sum();
    let af_pooled: Vec<f64> = if tot_all > 1e-9 {
        tot_b.iter().map(|&v| v / tot_all).collect()
    } else {
        vec![1.0 / (m.max(1) as f64); m]
    };

    let stem_tot: f64 = ev.stem_covs.iter().map(|&v| v.max(0.0)).sum();
    let has_stem = !ev.stem_covs.is_empty() && stem_tot > 0.5;
    let r_branches: Vec<f64> = if has_stem {
        tot_b.iter().map(|&v| v / stem_tot).collect()
    } else {
        af_pooled.clone()
    };
    let sum_r: f64 = r_branches.iter().sum();

    // Cross-sample chi2/df and sd_af over samples with total depth >= 4.0
    let mut active_afs: Vec<f64> = Vec::new();
    let mut chi2 = 0.0f64;
    let mut n_act = 0usize;
    for s in 0..ns {
        let mut ts = 0.0f64;
        for j in 0..m {
            ts += ev.sample_covs[j][s].max(0.0);
        }
        if ts >= 4.0 {
            n_act += 1;
            active_afs.push(ev.sample_covs[0][s].max(0.0) / ts);
            for j in 0..m {
                let obs = ev.sample_covs[j][s].max(0.0);
                let exp = ts * af_pooled[j];
                if exp > 1e-6 {
                    let d = obs - exp;
                    chi2 += d * d / exp;
                }
            }
        }
    }
    let df = if n_act >= 2 && m >= 2 { ((n_act - 1) * (m - 1)) as f64 } else { 0.0 };
    let chi2_df = if df > 0.0 { chi2 / df } else { 0.0 };
    let sd_af = if active_afs.len() >= 2 {
        let mean = active_afs.iter().sum::<f64>() / (active_afs.len() as f64);
        (active_afs.iter().map(|&x| (x - mean) * (x - mean)).sum::<f64>() / (active_afs.len() as f64)).sqrt()
    } else {
        0.0
    };

    // Ploidy-invariant repeat gate (#C386 fail-closed): require stem/flank/d_hom coverage
    // and conservation of stem depth (sum_j k_j/p == 1.0) & branch homology.
    // Missing stem coverage returns REPEAT/PRESERVE so legacy callers cannot collapse paralogs.
    let stem_bad = !has_stem || sum_r <= 1e-6 || sum_r.ln().abs() > 0.50;
    let is_repeat = m < 2 || m > 4 || ev.seq_sim < 0.85 || stem_bad;

    BubbleMetrics {
        m,
        ns,
        r_branches,
        sum_r,
        has_stem,
        af_pooled,
        tot_all,
        chi2_df,
        sd_af,
        is_repeat,
    }
}

fn stem_ratio_ll(r_branches: &[f64], expected_q: &[f64], has_stem: bool) -> f64 {
    if !has_stem {
        return 0.0;
    }
    const SIGMA_R: f64 = 0.28;
    let inv2s2 = 0.5 / (SIGMA_R * SIGMA_R);
    let norm_c = -(SIGMA_R * (2.0 * std::f64::consts::PI).sqrt()).ln();
    let mut ll = 0.0;
    for (&r, &q) in r_branches.iter().zip(expected_q.iter()) {
        let dr = r.max(1e-3).ln() - q.max(1e-3).ln();
        ll += norm_c - dr * dr * inv2s2;
    }
    ll
}

/// Evaluate exact per-bubble log-likelihood under discrete ploidy `p in {2, 3, 4}`,
/// marginalizing uniformly over all integer multiplicity partitions (k_1..k_m), sum k_j = p.
fn log_lik_bubble_ploidy(ev: &BubbleEvidence, bm: &BubbleMetrics, p: u8, kappa: f64) -> (f64, String) {
    let parts = partitions_for_ploidy(p, bm.m);
    if parts.is_empty() {
        return (-1e6, "-".to_string());
    }
    let mut part_lls = Vec::with_capacity(parts.len());
    let mut best_ll = f64::NEG_INFINITY;
    let mut best_part = String::from("-");
    let mut sc_buf = vec![0.0f64; bm.m];
    let mut alpha_buf = vec![0.0f64; bm.m];
    let mut q_buf = vec![0.0f64; bm.m];

    for part in &parts {
        for j in 0..bm.m {
            q_buf[j] = (part[j] as f64) / (p as f64);
            alpha_buf[j] = (kappa * q_buf[j]).max(0.5);
        }
        let mut ll = 0.0f64;
        for s in 0..bm.ns {
            for j in 0..bm.m {
                sc_buf[j] = ev.sample_covs[j][s].max(0.0);
            }
            ll += log_dm_sample(&sc_buf, &alpha_buf);
        }
        ll += stem_ratio_ll(&bm.r_branches, &q_buf, bm.has_stem);
        if ll > best_ll {
            best_ll = ll;
            best_part = part.iter().map(|k| k.to_string()).collect::<Vec<_>>().join(":");
        }
        part_lls.push(ll);
    }
    let marg = logsumexp(&part_lls) - (parts.len() as f64).ln();
    (marg, best_part)
}

/// Evaluate exact per-bubble log-likelihoods under BOTH continuous multi-strain models:
/// (ll_strain_const, ll_strain_var), integrated over the EXACT same Dirichlet-Multinomial +
/// stem-ratio kernel as H_p. Combined at component level so S>=2 does not pay -ln(2)/bubble!
fn log_lik_bubble_strain_pair(ev: &BubbleEvidence, bm: &BubbleMetrics, kappa: f64) -> (f64, f64) {
    let grid = continuous_simplex_grid(bm.m);
    if grid.is_empty() {
        return (-1e6, -1e6);
    }
    let mut sc_buf = vec![0.0f64; bm.m];
    let mut alpha_buf = vec![0.0f64; bm.m];

    // 1. Constant-across-samples continuous simplex integral
    let mut const_lls = Vec::with_capacity(grid.len());
    for q in &grid {
        for j in 0..bm.m {
            alpha_buf[j] = (kappa * q[j]).max(0.5);
        }
        let mut ll = 0.0f64;
        for s in 0..bm.ns {
            for j in 0..bm.m {
                sc_buf[j] = ev.sample_covs[j][s].max(0.0);
            }
            ll += log_dm_sample(&sc_buf, &alpha_buf);
        }
        ll += stem_ratio_ll(&bm.r_branches, q, bm.has_stem);
        const_lls.push(ll);
    }
    let ll_const = logsumexp(&const_lls) - (grid.len() as f64).ln();

    if bm.ns <= 1 {
        return (ll_const, ll_const);
    }

    // 2. Varying-across-samples continuous simplex integral (each sample draws its own strain ratio)
    let mut ll_var = stem_ratio_ll(&bm.r_branches, &bm.af_pooled, bm.has_stem);
    let mut s_lls = Vec::with_capacity(grid.len());
    for s in 0..bm.ns {
        for j in 0..bm.m {
            sc_buf[j] = ev.sample_covs[j][s].max(0.0);
        }
        let tot_s: f64 = sc_buf.iter().sum();
        if tot_s <= 1e-9 {
            continue;
        }
        s_lls.clear();
        for q in &grid {
            for j in 0..bm.m {
                alpha_buf[j] = (kappa * q[j]).max(0.5);
            }
            s_lls.push(log_dm_sample(&sc_buf, &alpha_buf));
        }
        ll_var += logsumexp(&s_lls) - (grid.len() as f64).ln();
    }

    (ll_const, ll_var)
}

fn log_lik_bubble_strain(ev: &BubbleEvidence, bm: &BubbleMetrics, kappa: f64) -> f64 {
    let (lc, lv) = log_lik_bubble_strain_pair(ev, bm, kappa);
    lc.max(lv)
}

/// Smooth Bayesian sequence-feature evidence (DipStrain: InDel/SNV, f_mod3, optional SW_p3).
/// Returns a bounded log-likelihood ratio favoring polyploid eukaryote (>0) vs prokaryotic
/// sister-strain mixture (<0). Never a hard lock — integrates smoothly with depth likelihood!
fn dipstrain_ll_evidence(n_snv: usize, n_indel: usize, n_mod3: usize, sw_p3: Option<f64>) -> f64 {
    let n_obs = n_snv + n_indel;
    let mut llr = 0.0f64;
    if n_obs >= 10 {
        // Generative binomial model: euk indel rate ~0.08 vs prok ~0.012;
        // euk in-frame mod3 rate ~1/3 vs prok coding-frame ~0.65.
        let p_euk: f64 = 0.08;
        let p_prok: f64 = 0.012;
        let ll_ind = (n_indel as f64) * (p_euk / p_prok).ln()
            + (n_snv as f64) * ((1.0 - p_euk) / (1.0 - p_prok)).ln();
        let ll_m3 = if n_indel >= 3 {
            let q_euk: f64 = 1.0 / 3.0;
            let q_prok: f64 = 0.65;
            (n_mod3 as f64) * (q_euk / q_prok).ln()
                + ((n_indel - n_mod3) as f64) * ((1.0 - q_euk) / (1.0 - q_prok)).ln()
        } else {
            0.0
        };
        // Smoothly weight and bound to +/-0.40 nats per bubble so clear depth evidence always dominates
        let raw = 0.35 * (ll_ind + ll_m3);
        let cap = 0.40 * (n_obs as f64);
        llr += raw.clamp(-cap, cap);
    }
    if let Some(sw) = sw_p3 {
        if sw.is_finite() {
            let raw_sw = -25.0 * (sw - 0.04);
            let cap_sw = 0.25 * (n_obs.max(10) as f64);
            llr += raw_sw.clamp(-cap_sw, cap_sw);
        }
    }
    llr
}

/// Symmetric biallelic log-likelihood for a single bubble at fraction `mu in (0, 0.5]`:
/// for mu == 0.5, evaluates (0.5, 0.5); for mu < 0.5, averages symmetrically over {(mu, 1-mu), (1-mu, mu)}.
fn log_lik_biallelic_sym(ev: &BubbleEvidence, bm: &BubbleMetrics, mu: f64, kappa: f64) -> f64 {
    let eval_q = |q0: f64, q1: f64| -> f64 {
        let a = [(kappa * q0).max(0.5), (kappa * q1).max(0.5)];
        let mut ll = 0.0f64;
        for s in 0..bm.ns {
            let sc = [ev.sample_covs[0][s].max(0.0), ev.sample_covs[1][s].max(0.0)];
            ll += log_dm_sample(&sc, &a);
        }
        ll + stem_ratio_ll(&bm.r_branches, &[q0, q1], bm.has_stem)
    };
    if (mu - 0.5).abs() < 1e-6 {
        eval_q(0.5, 0.5)
    } else {
        let l1 = eval_q(mu, 1.0 - mu);
        let l2 = eval_q(1.0 - mu, mu);
        logsumexp(&[l1, l2]) - 2.0f64.ln()
    }
}

/// Fit component-level integer ploidy `p in {1, 2, 3, 4}` by exact BIC-penalized Bayesian
/// log-likelihood over all non-repeat bubbles in the component:
///   - p=2 (df=0): discrete rational lattice {1/2}
///   - p=3 (df=0): discrete rational lattice {1/3, 2/3} (and {1/3,1/3,1/3} for m=3)
///   - p=4 (df=1): discrete rational lattice pi*{2/4} + (1-pi)*{1/4, 3/4} (1 free weight)
///   - p=1 (H_strain): max of
///       * H_strain_1peak (df=1): free continuous location mu in (0, 0.5]
///       * H_strain_2peak (df=3): free continuous 2-peak mixture w*mu1 + (1-w)*mu2
///       * H_strain_var   (df=0): sample-varying continuous strain ratios across S>=2 samples
/// plus smooth DipStrain sequence-feature log-likelihood evidence (InDel/SNV, f_mod3, SW_p3).
/// ZERO hardcoded diploid windows, ZERO D6331 locks, ZERO DipStrain hard locks!
pub fn fit_component_ploidy(
    comp_id: &str,
    bubbles: &[BubbleEvidence],
    kappa: f64,
) -> ComponentPloidyFit {
    const OUTLIER_EPS: f64 = 0.05;
    let ln_in = (1.0 - OUTLIER_EPS).ln();
    let ln_out = OUTLIER_EPS.ln();

    // Collect valid non-repeat bubbles
    let mut valid_idx: Vec<usize> = Vec::new();
    let mut valid_bm: Vec<BubbleMetrics> = Vec::new();
    let mut n_snv = 0usize;
    let mut n_indel = 0usize;
    let mut n_mod3 = 0usize;
    let mut sum_chi2 = 0.0f64;
    let mut sw_sum = 0.0f64;
    let mut sw_cnt = 0usize;

    for (i, ev) in bubbles.iter().enumerate() {
        let bm = compute_bubble_metrics(ev);
        if bm.is_repeat || bm.tot_all < 2.0 {
            continue;
        }
        sum_chi2 += bm.chi2_df;
        if let Some(sw) = ev.sw_p3 {
            if sw.is_finite() {
                sw_sum += sw;
                sw_cnt += 1;
            }
        }
        if ev.branch_lens.len() >= 2 {
            let dlen = ev.branch_lens[0].abs_diff(ev.branch_lens[1]);
            // Short coding-relevant indels (1..=12 bp) vs SNVs (0 bp)
            if dlen == 0 {
                n_snv += 1;
            } else if dlen <= 12 {
                n_indel += 1;
                if dlen % 3 == 0 {
                    n_mod3 += 1;
                }
            }
        }
        valid_idx.push(i);
        valid_bm.push(bm);
    }

    // #C58: sort valid bubbles by bubble_id so FP summation is 100% invariant to input row order
    let mut ord: Vec<usize> = (0..valid_idx.len()).collect();
    ord.sort_by(|&a, &b| bubbles[valid_idx[a]].bubble_id.cmp(&bubbles[valid_idx[b]].bubble_id));
    let valid_idx: Vec<usize> = ord.iter().map(|&k| valid_idx[k]).collect();
    let valid_bm: Vec<BubbleMetrics> = {
        let mut old_bm: Vec<Option<BubbleMetrics>> = valid_bm.into_iter().map(Some).collect();
        ord.into_iter().map(|k| old_bm[k].take().unwrap()).collect()
    };
    let n_nonrep = valid_idx.len();
    if n_nonrep == 0 {
        return ComponentPloidyFit {
            comp_id: comp_id.to_string(),
            ploidy: 1,
            n_bubbles: 0,
            ll_p: [f64::NEG_INFINITY, 0.0, -0.5, -1.0, -1.5],
            indel_snv_ratio: 0.0,
            f_mod3: 0.0,
            mean_chi2_df: 0.0,
        };
    }

    // Fine 0.02-step symmetric grid in [0.06, 0.50] for free continuous H_strain_const
    let mut free_grid: Vec<f64> = Vec::with_capacity(24);
    for step in 3..=25 {
        free_grid.push((step as f64) * 0.02);
    }
    let ng = free_grid.len();

    let mut ll_p2 = 0.0f64;
    let mut ll_p3 = 0.0f64;
    let mut ll_s_var = 0.0f64;
    let mut ll_s_bg_vec: Vec<f64> = Vec::with_capacity(n_nonrep);
    // For p=4 EM (pi*{0.5} + (1-pi)*{0.25,0.75} on m=2; exact partition on m=3,4)
    let mut p4_l22: Vec<f64> = Vec::with_capacity(n_nonrep);
    let mut p4_l13: Vec<f64> = Vec::with_capacity(n_nonrep);
    // Free-grid log-likelihoods for m=2 (and fallback continuous simplex for m=3,4)
    let mut grid_ll: Vec<Vec<f64>> = vec![vec![0.0f64; ng]; n_nonrep];

    for (k_idx, (&bi, bm)) in valid_idx.iter().zip(valid_bm.iter()).enumerate() {
        let ev = &bubbles[bi];
        let (lc_unif, lv) = log_lik_bubble_strain_pair(ev, bm, kappa);
        let ll_bg = lc_unif.max(lv);
        ll_s_bg_vec.push(ll_bg);
        ll_s_var += lv;

        let sf_pen = if ev.sf_conflict { -4.0 } else { 0.0 };

        // p=2 & p=3 exact
        let (l2_ex, _) = log_lik_bubble_ploidy(ev, bm, 2, kappa);
        let (l3_ex, _) = log_lik_bubble_ploidy(ev, bm, 3, kappa);
        ll_p2 += logsumexp(&[ln_in + l2_ex + sf_pen, ln_out + ll_bg]);
        ll_p3 += logsumexp(&[ln_in + l3_ex + sf_pen, ln_out + ll_bg]);

        // p=4 components (m=2 separates 2:2 vs 1:3; m=3,4 use exact partitions)
        if bm.m == 2 {
            let l22 = log_lik_biallelic_sym(ev, bm, 0.50, kappa) + sf_pen;
            let l13 = log_lik_biallelic_sym(ev, bm, 0.25, kappa) + sf_pen;
            p4_l22.push(l22);
            p4_l13.push(l13);
            for (g, &mu) in free_grid.iter().enumerate() {
                grid_ll[k_idx][g] = log_lik_biallelic_sym(ev, bm, mu, kappa);
            }
        } else {
            let (l4_ex, _) = log_lik_bubble_ploidy(ev, bm, 4, kappa);
            p4_l22.push(l4_ex + sf_pen);
            p4_l13.push(l4_ex + sf_pen);
            for g in 0..ng {
                grid_ll[k_idx][g] = lc_unif;
            }
        }
    }

    // Fit p=4 mixing weight pi (fraction of 2:2 vs 1:3) by 12 steps of deterministic EM
    let mut pi4 = 0.4f64;
    for _ in 0..12 {
        let lp22 = pi4.ln();
        let lp13 = (1.0 - pi4).ln();
        let mut sum_r = 0.0f64;
        for i in 0..n_nonrep {
            let a = lp22 + p4_l22[i];
            let b = lp13 + p4_l13[i];
            let m = a.max(b);
            let r = (a - m).exp() / ((a - m).exp() + (b - m).exp());
            sum_r += r;
        }
        pi4 = (sum_r / (n_nonrep as f64)).clamp(0.05, 0.95);
    }
    let lp22 = pi4.ln();
    let lp13 = (1.0 - pi4).ln();
    let mut ll_p4_raw = 0.0f64;
    for i in 0..n_nonrep {
        let l4_i = logsumexp(&[lp22 + p4_l22[i], lp13 + p4_l13[i]]);
        ll_p4_raw += logsumexp(&[ln_in + l4_i, ln_out + ll_s_bg_vec[i]]);
    }

    let ln_n = (n_nonrep.max(4) as f64).ln();

    // Fit H_strain_1peak (df=1: 1 free continuous location mu in [0.06..0.50])
    let mut col_sums: Vec<(f64, usize)> = (0..ng)
        .map(|g| {
            let s: f64 = (0..n_nonrep)
                .map(|i| logsumexp(&[ln_in + grid_ll[i][g], ln_out + ll_s_bg_vec[i]]))
                .sum();
            (s, g)
        })
        .collect();
    col_sums.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
    let ll_strain_1peak = col_sums[0].0 - 0.5 * ln_n;

    // Fit H_strain_2peak (df=3: 2 free continuous locations mu1, mu2 + weight w)
    // Candidate peaks: top 6 by sum-LL plus local maxima of empirical best-grid histogram
    let mut hist = vec![0usize; ng];
    for i in 0..n_nonrep {
        let mut bg = 0usize;
        let mut bv = f64::NEG_INFINITY;
        for g in 0..ng {
            if grid_ll[i][g] > bv {
                bv = grid_ll[i][g];
                bg = g;
            }
        }
        hist[bg] += 1;
    }
    let mut cand_g: Vec<usize> = col_sums.iter().take(6).map(|&(_, g)| g).collect();
    let mut h_order: Vec<(usize, usize)> = hist.iter().enumerate().map(|(g, &c)| (c, g)).collect();
    h_order.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
    for &(_, g) in h_order.iter().take(6) {
        if !cand_g.contains(&g) {
            cand_g.push(g);
        }
    }
    cand_g.sort_unstable();

    let mut best_2peak_raw = f64::NEG_INFINITY;
    if n_nonrep >= 4 {
        for a_i in 0..cand_g.len() {
            for b_i in (a_i + 1)..cand_g.len() {
                let g1 = cand_g[a_i];
                let g2 = cand_g[b_i];
                let mut w = 0.5f64;
                for _ in 0..8 {
                    let lw1 = w.ln();
                    let lw2 = (1.0 - w).ln();
                    let mut sr = 0.0f64;
                    for i in 0..n_nonrep {
                        let v1 = lw1 + grid_ll[i][g1];
                        let v2 = lw2 + grid_ll[i][g2];
                        let m = v1.max(v2);
                        sr += (v1 - m).exp() / ((v1 - m).exp() + (v2 - m).exp());
                    }
                    w = (sr / (n_nonrep as f64)).clamp(0.05, 0.95);
                }
                let lw1 = w.ln();
                let lw2 = (1.0 - w).ln();
                let mut tot = 0.0f64;
                for i in 0..n_nonrep {
                    let li = logsumexp(&[lw1 + grid_ll[i][g1], lw2 + grid_ll[i][g2]]);
                    tot += logsumexp(&[ln_in + li, ln_out + ll_s_bg_vec[i]]);
                }
                if tot > best_2peak_raw {
                    best_2peak_raw = tot;
                }
            }
        }
    }
    let ll_strain_2peak = best_2peak_raw - 1.5 * ln_n;

    // Combine exact BIC-penalized log-likelihoods for p in {1, 2, 3, 4}
    let ll_p1 = ll_strain_1peak.max(ll_strain_2peak).max(ll_s_var);
    let ll_p4 = ll_p4_raw - 0.5 * ln_n;

    // Smooth DipStrain sequence-feature log-likelihood evidence (never a hard lock)
    let sw_opt = if sw_cnt > 0 { Some(sw_sum / (sw_cnt as f64)) } else { None };
    let ds_llr = dipstrain_ll_evidence(n_snv, n_indel, n_mod3, sw_opt);

    let ll_p = [
        f64::NEG_INFINITY,
        ll_p1,
        ll_p2 + ds_llr,
        ll_p3 + ds_llr - 0.25,
        ll_p4 + ds_llr - 0.50,
    ];

    let mut best_p = 1u8;
    let mut best_ll = ll_p[1];
    for p in 2u8..=4u8 {
        if ll_p[p as usize] > best_ll {
            best_ll = ll_p[p as usize];
            best_p = p;
        }
    }

    let indel_snv_ratio = if n_snv > 0 {
        (n_indel as f64) / (n_snv as f64)
    } else if n_indel > 0 {
        1.0
    } else {
        0.0
    };
    let f_mod3 = if n_indel > 0 {
        (n_mod3 as f64) / (n_indel as f64)
    } else {
        0.0
    };
    let mean_chi2_df = sum_chi2 / (n_nonrep as f64);

    ComponentPloidyFit {
        comp_id: comp_id.to_string(),
        ploidy: best_p,
        n_bubbles: n_nonrep,
        ll_p,
        indel_snv_ratio,
        f_mod3,
        mean_chi2_df,
    }
}

/// Canonical per-bubble allelic call (Unification Pass #1 — U2).
/// Classifies a single bubble into {Allele, Strain, Repeat} given its component's
/// fitted ploidy `comp_fit.ploidy in {1..4}` — with zero hardcoded ploidy-2 windows.
pub fn allelic_call(
    ev: &BubbleEvidence,
    comp_fit: &ComponentPloidyFit,
    kappa: f64,
) -> AllelicCallResult {
    let bm = compute_bubble_metrics(ev);
    if bm.is_repeat {
        return AllelicCallResult {
            class: AllelicClass::Repeat,
            ploidy: comp_fit.ploidy,
            best_partition: "-".to_string(),
            log_bf_allele_vs_strain: f64::NEG_INFINITY,
            r_branches: bm.r_branches,
            sum_r: bm.sum_r,
            chi2_df: bm.chi2_df,
            sd_af: bm.sd_af,
            seq_sim: ev.seq_sim,
        };
    }

    let ll_s = log_lik_bubble_strain(ev, &bm, kappa);
    if ev.sf_conflict || comp_fit.ploidy <= 1 {
        return AllelicCallResult {
            class: AllelicClass::Strain,
            ploidy: comp_fit.ploidy,
            best_partition: "-".to_string(),
            log_bf_allele_vs_strain: -1.0,
            r_branches: bm.r_branches,
            sum_r: bm.sum_r,
            chi2_df: bm.chi2_df,
            sd_af: bm.sd_af,
            seq_sim: ev.seq_sim,
        };
    }

    let (ll_p, best_part) = log_lik_bubble_ploidy(ev, &bm, comp_fit.ploidy, kappa);
    let log_bf = ll_p - ll_s;
    let class = if log_bf >= 0.0 {
        AllelicClass::Allele
    } else {
        AllelicClass::Strain
    };

    AllelicCallResult {
        class,
        ploidy: comp_fit.ploidy,
        best_partition: if class == AllelicClass::Allele { best_part } else { "-".to_string() },
        log_bf_allele_vs_strain: log_bf,
        r_branches: bm.r_branches,
        sum_r: bm.sum_r,
        chi2_df: bm.chi2_df,
        sd_af: bm.sd_af,
        seq_sim: ev.seq_sim,
    }
}

/// Graph-integrated allelic bubble classifier & resolver (`--diploid-mode`),
/// now powered exclusively by U2 `fit_component_ploidy` + `allelic_call` (p in {1..4},
/// supporting 2..=4-branch bubbles with zero hardcoded windows or D6331/DipStrain locks).
pub fn classify_and_resolve_diploid_bubbles(
    out_tsv: &str,
    g: &mut Graph,
    m: &mut Mapped,
    rl: f64,
    mode: DiploidMode,
    sf: &SoftFlowData,
) -> DiploidStats {
    let mut st = DiploidStats::default();
    if mode == DiploidMode::Off {
        return st;
    }
    let nn = g.nodes.len();
    let k = g.k;
    let ns = if m.prof.is_empty() { 0 } else { m.prof[0].len() };

    let sample_depths = |u: usize, g: &Graph, m: &Mapped| -> Vec<f64> {
        let eff = (g.nodes[u].nk as f64 + (rl - k as f64).max(0.0)).max(1.0);
        (0..ns).map(|s| m.prof[u][s] as f64 / eff * rl).collect()
    };

    // Detect clean 2..=4-branch bubbles deterministically: stem_end e has deg in 2..=4
    // whose branches each have in_deg == 1, out_deg == 1, and all converge to the same r_end.
    struct BubbleCand {
        left_u: usize,
        right_u: usize,
        branches: Vec<usize>,
    }
    let mut cands: Vec<BubbleCand> = Vec::new();
    let mut seen_key: HashSet<Vec<usize>> = HashSet::new();

    for e in 0..2 * nn {
        let lu = e >> 1;
        let deg = g.adj[e].len();
        if !g.nodes[lu].alive || !(2..=4).contains(&deg) {
            continue;
        }
        let mut brs: Vec<usize> = Vec::with_capacity(deg);
        let mut common_r: Option<usize> = None;
        let mut ok = true;
        for &be_u32 in &g.adj[e] {
            let be = be_u32 as usize;
            let u = be >> 1;
            if u == lu || !g.nodes[u].alive || g.adj[be].len() != 1 {
                ok = false;
                break;
            }
            let opp = be ^ 1;
            if g.adj[opp].len() != 1 {
                ok = false;
                break;
            }
            let r_end = g.adj[opp][0] as usize;
            let ru = r_end >> 1;
            if ru == lu || ru == u || !g.nodes[ru].alive {
                ok = false;
                break;
            }
            match common_r {
                None => common_r = Some(r_end),
                Some(prev) if prev != r_end => {
                    ok = false;
                    break;
                }
                _ => {}
            }
            brs.push(u);
        }
        if !ok {
            continue;
        }
        let ru = common_r.unwrap() >> 1;
        brs.sort_unstable();
        brs.dedup();
        if brs.len() != deg {
            continue;
        }
        if seen_key.insert(brs.clone()) {
            cands.push(BubbleCand { left_u: lu, right_u: ru, branches: brs });
        }
    }

    // Connected components over alive unitig graph (for component-level ploidy fitting p in {1..4})
    let mut dsu: Vec<usize> = (0..nn).collect();
    let find = |dsu: &mut [usize], mut x: usize| -> usize {
        while dsu[x] != x {
            dsu[x] = dsu[dsu[x]];
            x = dsu[x];
        }
        x
    };
    for e in 0..2 * nn {
        let u = e >> 1;
        if !g.nodes[u].alive {
            continue;
        }
        for &nb in &g.adj[e] {
            let v = (nb as usize) >> 1;
            if v < nn && g.nodes[v].alive {
                let ru = find(&mut dsu, u);
                let rv = find(&mut dsu, v);
                if ru != rv {
                    if ru < rv { dsu[rv] = ru; } else { dsu[ru] = rv; }
                }
            }
        }
    }

    // Build BubbleEvidence for each candidate and group deterministically by component
    let mut evs: Vec<BubbleEvidence> = Vec::with_capacity(cands.len());
    let mut comp_groups: HashMap<usize, Vec<usize>> = HashMap::new();

    for (bi, bc) in cands.iter().enumerate() {
        let dl = sample_depths(bc.left_u, g, m);
        let dr = sample_depths(bc.right_u, g, m);
        let stem_covs: Vec<f64> = (0..ns).map(|s| 0.5 * (dl[s] + dr[s])).collect();

        let mut sample_covs: Vec<Vec<f64>> = Vec::with_capacity(bc.branches.len());
        let mut branch_lens: Vec<usize> = Vec::with_capacity(bc.branches.len());
        let mut branch_uids: Vec<String> = Vec::with_capacity(bc.branches.len());
        for &u in &bc.branches {
            sample_covs.push(sample_depths(u, g, m));
            branch_lens.push(g.nodes[u].len());
            branch_uids.push(format!("u{}", u));
        }

        // Minimum pairwise branch sequence similarity
        let mut min_sim = 1.0f64;
        for i in 0..bc.branches.len() {
            for j in (i + 1)..bc.branches.len() {
                let s = seq_similarity_proxy(&g.nodes[bc.branches[i]].seq, &g.nodes[bc.branches[j]].seq);
                if s < min_sim {
                    min_sim = s;
                }
            }
        }

        let mut sf_conflict = false;
        for i in 0..bc.branches.len() {
            for j in (i + 1)..bc.branches.len() {
                let ua = bc.branches[i];
                let ub = bc.branches[j];
                if sf.has_emb {
                    if let Some(c) = emb_cos(&sf.emb[ua], &sf.emb[ub]) {
                        if c < 0.35 { sf_conflict = true; }
                    }
                }
                if sf.has_bins && sf.bins[ua].is_assigned() && sf.bins[ub].is_assigned() {
                    if sf.bins[ua].max_p() >= 0.70 && sf.bins[ub].max_p() >= 0.70 {
                        if let Some(ps) = soft_p_same(&sf.bins[ua].probs, &sf.bins[ub].probs) {
                            if ps < 0.25 { sf_conflict = true; }
                        }
                    }
                }
            }
        }

        let comp = find(&mut dsu, bc.left_u);
        comp_groups.entry(comp).or_default().push(bi);
        evs.push(BubbleEvidence {
            bubble_id: format!("dbub{}", bi),
            comp_id: format!("c{}", comp),
            left_uid: format!("u{}", bc.left_u),
            right_uid: format!("u{}", bc.right_u),
            branch_uids,
            branch_lens,
            sample_covs,
            stem_covs,
            seq_sim: min_sim,
            sf_conflict,
            sw_p3: None,
        });
    }

    // Fit component ploidy deterministically (sorted component IDs)
    let mut comp_ids: Vec<usize> = comp_groups.keys().copied().collect();
    comp_ids.sort_unstable();
    let mut comp_fits: HashMap<usize, ComponentPloidyFit> = HashMap::with_capacity(comp_ids.len());
    for cid in comp_ids {
        let idxs = &comp_groups[&cid];
        let slice: Vec<BubbleEvidence> = idxs.iter().map(|&i| evs[i].clone()).collect();
        let fit = fit_component_ploidy(&format!("c{}", cid), &slice, DEFAULT_ALLELIC_KAPPA);
        comp_fits.insert(cid, fit);
    }

    let mut w = BufWriter::new(File::create(out_tsv).unwrap());
    writeln!(
        w,
        "bubble_id\tcomp_id\tclass\tfitted_ploidy\tbest_partition\tlog_bf\tleft_uid\tright_uid\tbranch_uids\tbranch_lens\tseq_sim\tr_branches\tsum_r\tchi2_df\tsd_af\taction"
    )
    .unwrap();

    let mut to_collapse: Vec<(usize, Vec<usize>)> = Vec::new(); // (keep_u, drop_us)
    for (bi, (bc, ev)) in cands.iter().zip(evs.iter()).enumerate() {
        let comp = find(&mut dsu, bc.left_u);
        let fit = &comp_fits[&comp];
        let res = allelic_call(ev, fit, DEFAULT_ALLELIC_KAPPA);

        let action = match res.class {
            AllelicClass::Allele => {
                st.n_diploid += 1;
                if mode == DiploidMode::Auto || mode == DiploidMode::Collapse {
                    // Keep highest-depth branch; fold all other allelic branches into it
                    let mut best_idx = 0usize;
                    let mut best_cov = -1.0f64;
                    for (j, sc) in ev.sample_covs.iter().enumerate() {
                        let tot: f64 = sc.iter().sum();
                        if tot > best_cov {
                            best_cov = tot;
                            best_idx = j;
                        }
                    }
                    let keep = bc.branches[best_idx];
                    let drops: Vec<usize> = bc
                        .branches
                        .iter()
                        .enumerate()
                        .filter(|&(j, _)| j != best_idx)
                        .map(|(_, &u)| u)
                        .collect();
                    to_collapse.push((keep, drops));
                    "COLLAPSE"
                } else {
                    "PRESERVE"
                }
            }
            AllelicClass::Strain => {
                st.n_strain += 1;
                "PRESERVE"
            }
            AllelicClass::Repeat => {
                st.n_other += 1;
                "PRESERVE"
            }
        };

        let r_str = res.r_branches.iter().map(|v| format!("{:.4}", v)).collect::<Vec<_>>().join(";");
        let l_str = ev.branch_lens.iter().map(|v| v.to_string()).collect::<Vec<_>>().join(";");
        let bf_str = if res.log_bf_allele_vs_strain.is_finite() {
            format!("{:.4}", res.log_bf_allele_vs_strain)
        } else {
            "-inf".to_string()
        };

        writeln!(
            w,
            "dbub{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{:.4}\t{}\t{:.4}\t{:.4}\t{:.4}\t{}",
            bi,
            ev.comp_id,
            res.class.as_str(),
            res.ploidy,
            res.best_partition,
            bf_str,
            ev.left_uid,
            ev.right_uid,
            ev.branch_uids.join(";"),
            l_str,
            res.seq_sim,
            r_str,
            res.sum_r,
            res.chi2_df,
            res.sd_af,
            action
        )
        .unwrap();
    }

    // Apply collapses safely without renumbering node IDs
    for (keep, drops) in to_collapse {
        if !g.nodes[keep].alive {
            continue;
        }
        for drop in drops {
            if !g.nodes[drop].alive {
                continue;
            }
            g.nodes[keep].sum += g.nodes[drop].sum;
            for s in 0..ns {
                m.prof[keep][s] += m.prof[drop][s];
            }
            for side in 0..2 {
                let de = (2 * drop + side) as u32;
                let nbrs: Vec<u32> = std::mem::take(&mut g.adj[de as usize]);
                for nb in nbrs {
                    g.adj[nb as usize].retain(|&x| x != de);
                }
            }
            st.collapsed_bp += g.nodes[drop].len();
            g.nodes[drop].alive = false;
            st.collapsed += 1;
        }
    }

    st
}

/// CLI entrypoint: `rasm allelic-call --bubbles <tsv> [--out <tsv>] [--comp-out <tsv>] [--kappa <f64>]`
/// Reads any header-driven bubble TSV (native `bubbles.tsv` or caller-prepared TSV from
/// `em_solver.py`, `diploid.py`, `strainsplit.py`, `dipstrain.py`) and outputs canonical U2 calls.
pub fn run_allelic_call_cli(args: &[String]) {
    let get_arg = |k: &str| -> Option<String> {
        args.iter().position(|a| a == k).and_then(|i| args.get(i + 1).cloned())
    };
    let in_path = get_arg("--bubbles").unwrap_or_else(|| {
        panic!("usage: rasm allelic-call --bubbles <in.tsv> [--out <out.tsv>] [--comp-out <comps.tsv>] [--kappa <70.0>]")
    });
    let out_path = get_arg("--out");
    let comp_out_path = get_arg("--comp-out");
    let kappa = get_arg("--kappa")
        .map(|s| s.parse::<f64>().expect("invalid --kappa"))
        .unwrap_or(DEFAULT_ALLELIC_KAPPA);

    let f = File::open(&in_path).unwrap_or_else(|e| panic!("cannot open {}: {}", in_path, e));
    let mut lines = BufReader::new(f).lines();
    let header_line = lines.next().expect("empty --bubbles TSV").unwrap();
    let cols: Vec<&str> = header_line.split('\t').map(|s| s.trim()).collect();
    let col_idx = |names: &[&str]| -> Option<usize> {
        for &nm in names {
            if let Some(i) = cols.iter().position(|&c| c == nm) {
                return Some(i);
            }
        }
        None
    };

    let c_bid = col_idx(&["bubble_id", "id"]);
    let c_comp = col_idx(&["comp_id", "bin_id", "component"]);
    let c_lu = col_idx(&["left_uid", "src_uid", "left_id"]);
    let c_ru = col_idx(&["right_uid", "dst_uid", "right_id"]);
    let c_buids = col_idx(&["branch_uids", "uids"]);
    let c_blens = col_idx(&["branch_lens", "lens"]);
    let c_scovs = col_idx(&["branch_sample_covs", "sample_covs"]);
    let c_tcovs = col_idx(&["branch_tot_cov", "branch_covs"]);
    let c_stem_s = col_idx(&["stem_sample_covs"]);
    let c_stem = col_idx(&["stem_cov", "flank_cov", "d_hom"]);
    if c_stem_s.is_none() && c_stem.is_none() {
        eprintln!(
            "[rasm allelic-call WARN] {} lacks stem coverage column (stem_sample_covs/stem_cov/flank_cov/d_hom); returning REPEAT/PRESERVE for all rows (#C386)",
            in_path
        );
    }
    let c_sim = col_idx(&["seq_sim", "ani"]);
    let c_sfc = col_idx(&["sf_conflict"]);
    let c_swp3 = col_idx(&["sw_p3"]);

    let mut evs: Vec<BubbleEvidence> = Vec::new();
    let mut has_explicit_comp = false;

    for (ri, line_res) in lines.enumerate() {
        let line = line_res.unwrap();
        let tr = line.trim();
        if tr.is_empty() || tr.starts_with('#') {
            continue;
        }
        let flds: Vec<&str> = tr.split('\t').collect();
        let get_f = |opt: Option<usize>| -> Option<&str> {
            opt.and_then(|i| flds.get(i).copied()).map(|s| s.trim()).filter(|s| !s.is_empty())
        };

        let bubble_id = get_f(c_bid).map(|s| s.to_string()).unwrap_or_else(|| format!("bub{}", ri));
        let comp_id = if let Some(c) = get_f(c_comp) {
            has_explicit_comp = true;
            c.to_string()
        } else {
            String::new()
        };
        let left_uid = get_f(c_lu).unwrap_or("").to_string();
        let right_uid = get_f(c_ru).unwrap_or("").to_string();
        let branch_uids: Vec<String> = get_f(c_buids)
            .map(|s| s.split(';').map(|x| x.trim().to_string()).collect())
            .unwrap_or_default();
        let branch_lens: Vec<usize> = get_f(c_blens)
            .map(|s| s.split(';').filter_map(|x| x.trim().parse::<usize>().ok()).collect())
            .unwrap_or_default();

        let sample_covs: Vec<Vec<f64>> = if let Some(s) = get_f(c_scovs) {
            s.split(';')
                .map(|b| {
                    b.split(',')
                        .map(|v| v.trim().parse::<f64>().unwrap_or(0.0))
                        .collect()
                })
                .collect()
        } else if let Some(s) = get_f(c_tcovs) {
            s.split(';')
                .map(|v| vec![v.trim().parse::<f64>().unwrap_or(0.0)])
                .collect()
        } else {
            continue;
        };
        let ns = sample_covs.first().map(|v| v.len()).unwrap_or(0);
        if sample_covs.len() < 2 || ns == 0 {
            continue;
        }

        let stem_covs: Vec<f64> = if let Some(s) = get_f(c_stem_s) {
            s.split(',').map(|v| v.trim().parse::<f64>().unwrap_or(0.0)).collect()
        } else if let Some(s) = get_f(c_stem) {
            let v = s.parse::<f64>().unwrap_or(0.0);
            if v > 0.0 {
                vec![v / (ns as f64); ns]
            } else {
                Vec::new()
            }
        } else {
            Vec::new()
        };

        let seq_sim = get_f(c_sim)
            .and_then(|s| s.parse::<f64>().ok())
            .map(|v| if v > 1.0 { v / 100.0 } else { v })
            .unwrap_or(1.0);
        let sf_conflict = get_f(c_sfc)
            .map(|s| s == "1" || s.eq_ignore_ascii_case("true"))
            .unwrap_or(false);
        let sw_p3 = get_f(c_swp3).and_then(|s| s.parse::<f64>().ok());

        evs.push(BubbleEvidence {
            bubble_id,
            comp_id,
            left_uid,
            right_uid,
            branch_uids,
            branch_lens,
            sample_covs,
            stem_covs,
            seq_sim,
            sf_conflict,
            sw_p3,
        });
    }

    // If comp_id was not explicitly supplied, infer connected components deterministically via Union-Find on endpoints
    if !has_explicit_comp {
        let mut id_to_node: Vec<String> = Vec::new();
        let mut node_to_id: HashMap<String, usize> = HashMap::new();
        let mut get_id = |s: &str| -> usize {
            if let Some(&id) = node_to_id.get(s) {
                id
            } else {
                let id = id_to_node.len();
                id_to_node.push(s.to_string());
                node_to_id.insert(s.to_string(), id);
                id
            }
        };
        let mut edges: Vec<(usize, usize)> = Vec::new();
        let mut b_anchor: Vec<Option<usize>> = Vec::with_capacity(evs.len());
        for ev in &evs {
            if !ev.left_uid.is_empty() && !ev.right_uid.is_empty() {
                let a = get_id(&ev.left_uid);
                let b = get_id(&ev.right_uid);
                edges.push((a, b));
                for u in &ev.branch_uids {
                    if !u.is_empty() {
                        let c = get_id(u);
                        edges.push((a, c));
                        edges.push((c, b));
                    }
                }
                b_anchor.push(Some(a));
            } else {
                b_anchor.push(None);
            }
        }
        let mut dsu: Vec<usize> = (0..id_to_node.len()).collect();
        let find = |dsu: &mut [usize], mut x: usize| -> usize {
            while dsu[x] != x {
                dsu[x] = dsu[dsu[x]];
                x = dsu[x];
            }
            x
        };
        for (a, b) in edges {
            let ra = find(&mut dsu, a);
            let rb = find(&mut dsu, b);
            if ra != rb {
                if id_to_node[ra] < id_to_node[rb] { dsu[rb] = ra; } else { dsu[ra] = rb; }
            }
        }
        for (ev, anc) in evs.iter_mut().zip(b_anchor.iter()) {
            ev.comp_id = match *anc {
                Some(a) => format!("c_{}", id_to_node[find(&mut dsu, a)]),
                None => "comp0".to_string(),
            };
        }
    } else {
        for ev in &mut evs {
            if ev.comp_id.is_empty() {
                ev.comp_id = "comp0".to_string();
            }
        }
    }

    // Group bubbles by comp_id deterministically (sorted keys)
    let mut groups: HashMap<String, Vec<usize>> = HashMap::new();
    for (i, ev) in evs.iter().enumerate() {
        groups.entry(ev.comp_id.clone()).or_default().push(i);
    }
    let mut comp_keys: Vec<String> = groups.keys().cloned().collect();
    comp_keys.sort();

    let mut comp_fits: HashMap<String, ComponentPloidyFit> = HashMap::with_capacity(comp_keys.len());
    for ck in &comp_keys {
        let slice: Vec<BubbleEvidence> = groups[ck].iter().map(|&i| evs[i].clone()).collect();
        let fit = fit_component_ploidy(ck, &slice, kappa);
        comp_fits.insert(ck.clone(), fit);
    }

    let mut out_w: Box<dyn Write> = match out_path {
        Some(ref p) => Box::new(BufWriter::new(File::create(p).unwrap())),
        None => Box::new(BufWriter::new(std::io::stdout())),
    };
    writeln!(
        out_w,
        "bubble_id\tcomp_id\tclass\tfitted_ploidy\tbest_partition\tlog_bf\tr_branches\tsum_r\tchi2_df\tsd_af\tseq_sim\taction"
    )
    .unwrap();

    let mut comp_counts: HashMap<String, (usize, usize, usize)> = HashMap::new();
    for ev in &evs {
        let fit = &comp_fits[&ev.comp_id];
        let res = allelic_call(ev, fit, kappa);
        let entry = comp_counts.entry(ev.comp_id.clone()).or_insert((0, 0, 0));
        match res.class {
            AllelicClass::Allele => entry.0 += 1,
            AllelicClass::Strain => entry.1 += 1,
            AllelicClass::Repeat => entry.2 += 1,
        }
        let action = if res.class == AllelicClass::Allele { "COLLAPSE" } else { "PRESERVE" };
        let r_str = res.r_branches.iter().map(|v| format!("{:.4}", v)).collect::<Vec<_>>().join(";");
        let bf_str = if res.log_bf_allele_vs_strain.is_finite() {
            format!("{:.4}", res.log_bf_allele_vs_strain)
        } else {
            "-inf".to_string()
        };
        writeln!(
            out_w,
            "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{}",
            ev.bubble_id,
            ev.comp_id,
            res.class.as_str(),
            res.ploidy,
            res.best_partition,
            bf_str,
            r_str,
            res.sum_r,
            res.chi2_df,
            res.sd_af,
            res.seq_sim,
            action
        )
        .unwrap();
    }
    out_w.flush().unwrap();

    if let Some(ref cp) = comp_out_path {
        let mut cw = BufWriter::new(File::create(cp).unwrap());
        writeln!(
            cw,
            "comp_id\tfitted_ploidy\tn_bubbles\tn_allele\tn_strain\tn_repeat\tll_p1\tll_p2\tll_p3\tll_p4\tindel_snv\tf_mod3\tmean_chi2_df"
        )
        .unwrap();
        for ck in &comp_keys {
            let fit = &comp_fits[ck];
            let (na, ns_c, nr) = comp_counts.get(ck).copied().unwrap_or((0, 0, 0));
            writeln!(
                cw,
                "{}\t{}\t{}\t{}\t{}\t{}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{:.4}",
                fit.comp_id,
                fit.ploidy,
                fit.n_bubbles,
                na,
                ns_c,
                nr,
                fit.ll_p[1],
                fit.ll_p[2],
                fit.ll_p[3],
                fit.ll_p[4],
                fit.indel_snv_ratio,
                fit.f_mod3,
                fit.mean_chi2_df
            )
            .unwrap();
        }
        cw.flush().unwrap();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_bub(id: &str, comp: &str, scovs: Vec<Vec<f64>>, stem: Vec<f64>, lens: Vec<usize>, sim: f64) -> BubbleEvidence {
        BubbleEvidence {
            bubble_id: id.to_string(),
            comp_id: comp.to_string(),
            left_uid: "u0".to_string(),
            right_uid: "u1".to_string(),
            branch_uids: (0..scovs.len()).map(|i| format!("b{}", i)).collect(),
            branch_lens: lens,
            sample_covs: scovs,
            stem_covs: stem,
            seq_sim: sim,
            sf_conflict: false,
            sw_p3: None,
        }
    }

    #[test]
    fn test_diploid_p2() {
        let mut bs = Vec::new();
        for i in 0..40 {
            let lens = if i % 12 == 0 { vec![237, 238] } else { vec![237, 237] };
            bs.push(mk_bub(&format!("b{}", i), "yeast2n", vec![vec![15.0, 20.0], vec![15.0, 19.0]], vec![30.0, 39.0], lens, 0.995));
        }
        let fit = fit_component_ploidy("yeast2n", &bs, DEFAULT_ALLELIC_KAPPA);
        assert_eq!(fit.ploidy, 2, "expected p=2, got fit={:?}", fit);
        let c = allelic_call(&bs[0], &fit, DEFAULT_ALLELIC_KAPPA);
        assert_eq!(c.class, AllelicClass::Allele);
        assert_eq!(c.best_partition, "1:1");
    }

    #[test]
    fn test_triploid_p3() {
        let mut bs = Vec::new();
        for i in 0..40 {
            let lens = if i % 12 == 0 { vec![237, 239] } else { vec![237, 237] };
            let sc = if i % 2 == 0 {
                vec![vec![10.0, 15.0], vec![20.0, 30.0]]
            } else {
                vec![vec![20.0, 30.0], vec![10.0, 15.0]]
            };
            bs.push(mk_bub(&format!("b{}", i), "yeast3n", sc, vec![30.0, 45.0], lens, 0.995));
        }
        // Add a triallelic 3-branch (1:1:1) site
        bs.push(mk_bub("b_tri", "yeast3n", vec![vec![10.0, 15.0], vec![10.0, 15.0], vec![10.0, 15.0]], vec![30.0, 45.0], vec![237, 237, 237], 0.99));
        let fit = fit_component_ploidy("yeast3n", &bs, DEFAULT_ALLELIC_KAPPA);
        assert_eq!(fit.ploidy, 3, "expected p=3, got fit={:?}", fit);
        let c0 = allelic_call(&bs[0], &fit, DEFAULT_ALLELIC_KAPPA);
        assert_eq!(c0.class, AllelicClass::Allele);
        assert_eq!(c0.best_partition, "1:2");
        let ct = allelic_call(bs.last().unwrap(), &fit, DEFAULT_ALLELIC_KAPPA);
        assert_eq!(ct.class, AllelicClass::Allele);
        assert_eq!(ct.best_partition, "1:1:1");
    }

    #[test]
    fn test_tetraploid_p4() {
        let mut bs = Vec::new();
        for i in 0..45 {
            let lens = if i % 12 == 0 { vec![237, 238] } else { vec![237, 237] };
            let sc = match i % 3 {
                0 => vec![vec![10.0, 12.0], vec![30.0, 36.0]],
                1 => vec![vec![20.0, 24.0], vec![20.0, 24.0]],
                _ => vec![vec![30.0, 36.0], vec![10.0, 12.0]],
            };
            bs.push(mk_bub(&format!("b{}", i), "yeast4n", sc, vec![40.0, 48.0], lens, 0.995));
        }
        let fit = fit_component_ploidy("yeast4n", &bs, DEFAULT_ALLELIC_KAPPA);
        assert_eq!(fit.ploidy, 4, "expected p=4, got fit={:?}", fit);
        let c0 = allelic_call(&bs[0], &fit, DEFAULT_ALLELIC_KAPPA);
        assert_eq!(c0.class, AllelicClass::Allele);
        assert_eq!(c0.best_partition, "1:3");
    }

    #[test]
    fn test_shifting_strains_and_5strain_ecoli() {
        // Multi-sample shifting 2-strain bacteria
        let mut bs_shift = Vec::new();
        for i in 0..30 {
            bs_shift.push(mk_bub(&format!("s{}", i), "jin8", vec![vec![30.0, 5.0, 20.0], vec![10.0, 35.0, 20.0]], vec![40.0, 40.0, 40.0], vec![237, 237], 0.995));
        }
        let fit_s = fit_component_ploidy("jin8", &bs_shift, DEFAULT_ALLELIC_KAPPA);
        assert_eq!(fit_s.ploidy, 1, "expected p=1 for shifting strains, got {:?}", fit_s);
        assert_eq!(allelic_call(&bs_shift[0], &fit_s, DEFAULT_ALLELIC_KAPPA).class, AllelicClass::Strain);

        // S=2 constant-ratio 5-strain E. coli (1:4 at 0.20/0.80 & 2:3 at 0.40/0.60, prok coding indels)
        let mut bs_ec5 = Vec::new();
        for i in 0..80 {
            let lens = if i == 10 || i == 30 || i == 50 { vec![237, 240] } else { vec![237, 237] };
            let sc = if i % 2 == 0 {
                vec![vec![16.0, 16.0], vec![64.0, 64.0]]
            } else {
                vec![vec![32.0, 32.0], vec![48.0, 48.0]]
            };
            bs_ec5.push(mk_bub(&format!("e{}", i), "ec5", sc, vec![80.0, 80.0], lens, 0.995));
        }
        let fit_e = fit_component_ploidy("ec5", &bs_ec5, DEFAULT_ALLELIC_KAPPA);
        assert_eq!(fit_e.ploidy, 1, "expected p=1 for 5-strain E. coli, got {:?}", fit_e);
        assert_eq!(allelic_call(&bs_ec5[0], &fit_e, DEFAULT_ALLELIC_KAPPA).class, AllelicClass::Strain);
    }

    #[test]
    fn test_repeat_gate() {
        let rep_cov = mk_bub("r1", "c0", vec![vec![30.0], vec![30.0]], vec![30.0], vec![237, 237], 0.99);
        let rep_sim = mk_bub("r2", "c0", vec![vec![15.0], vec![15.0]], vec![30.0], vec![237, 237], 0.70);
        let dummy_fit = ComponentPloidyFit {
            comp_id: "c0".into(), ploidy: 2, n_bubbles: 10, ll_p: [0.0; 5],
            indel_snv_ratio: 0.08, f_mod3: 0.33, mean_chi2_df: 0.5,
        };
        assert_eq!(allelic_call(&rep_cov, &dummy_fit, DEFAULT_ALLELIC_KAPPA).class, AllelicClass::Repeat);
        assert_eq!(allelic_call(&rep_sim, &dummy_fit, DEFAULT_ALLELIC_KAPPA).class, AllelicClass::Repeat);
    }

    #[test]
    fn test_missing_stem_returns_repeat_preserve() {
        // #C386: perfect 1:1 depth ratio with missing stem_covs MUST return Repeat (never Allele)
        let no_stem = mk_bub("ns1", "c0", vec![vec![20.0], vec![20.0]], Vec::new(), vec![237, 237], 0.995);
        let bs = vec![no_stem.clone(); 25];
        let fit = fit_component_ploidy("c0", &bs, DEFAULT_ALLELIC_KAPPA);
        assert_eq!(fit.ploidy, 1);
        assert_eq!(fit.n_bubbles, 0);
        let res = allelic_call(&no_stem, &fit, DEFAULT_ALLELIC_KAPPA);
        assert_eq!(res.class, AllelicClass::Repeat);
    }
}
