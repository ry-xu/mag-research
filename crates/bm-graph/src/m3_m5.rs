// m3_m5.rs: Method Audit M3 (Mark-Not-Delete Multi-Sample Bubble LRT) +
//           Method Audit M5 (Per-Bin --load-graph --soft-bins & Phased Strain Resolve)
// Pure std-only Rust, zero external crates, 100% wire-compatible with bm_graph_m0 / bm_graph_fast!

use crate::graph::Graph;
use crate::io::{par_fold, Reads};
use crate::kmer::{rc_codes, Kctx};
use crate::paths::{entry_end, exit_end, lkey, Mapped};
use crate::table::for_kmers;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use crate::softflow::SoftFlowData;
use std::collections::{HashMap, HashSet, VecDeque};
use std::fs::File;
use std::io::{BufWriter, Write};

/// Minimum post-trim length (bp) required before marking a closed GFA cycle as a circular replicon (`_circ`).
/// Prevents short tandem repeats and unitig self-loops (<2 kb) from receiving false `_circ` tags.
pub const MIN_CIRC_REPLICON_BP: usize = 2_000;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum BubbleClass {
    StrainDiff,    // S>=2 differential abundance: G_NB >= 0.50*chi2_1e4(df) (or >=0.30*chi2_1e4(df) if PE-phased)
    StrainPhase,   // S==1, equal-depth co-varying strains (ratio>=0.12), or long structural variant (>max_err_len)
    ErrorCollapse, // low-support short error bubble (min_arm_len <= max_err_len) -> safe to collapse
}

impl BubbleClass {
    pub fn as_str(&self) -> &'static str {
        match self {
            BubbleClass::StrainDiff => "STRAIN_DIFF",
            BubbleClass::StrainPhase => "STRAIN_PHASE",
            BubbleClass::ErrorCollapse => "ERROR_COLLAPSE",
        }
    }
}

#[derive(Clone, Debug)]
pub struct StrainBubble {
    pub left_end: u32,
    pub right_end: u32,
    pub v1: u32,
    pub v1_rev: bool,
    pub v2: u32,
    pub v2_rev: bool,
    pub g_nb: f64,
    pub crit: f64,
    pub class: BubbleClass,
}

pub struct M3Result {
    pub bubbles: Vec<StrainBubble>,
    pub is_strain_arm: Vec<bool>,
    pub is_shared_anchor: Vec<bool>,
    pub n_diff: usize,
    pub n_phase: usize,
    pub n_collapsed: usize,
}

/// Wilson-Hilferty approximation to chi2(df) at p=1e-4 (z = 3.7190)
#[inline]
pub fn chi2_crit_1e4(df: usize) -> f64 {
    if df == 0 {
        return f64::INFINITY;
    }
    match df {
        1 => 15.137,
        2 => 18.421,
        3 => 21.108,
        4 => 23.513,
        _ => {
            let d = df as f64;
            let z = 3.7190;
            let t = 1.0 - 2.0 / (9.0 * d) + z * (2.0 / (9.0 * d)).sqrt();
            d * t * t * t
        }
    }
}

/// Overdispersion-corrected multi-sample binomial/NB2 G-test for a 2-arm bubble.
/// Uses effective independent fragment counts (f = 0.75 * prof, interpolating between 0.5 for
/// fully overlapping PE pairs and 1.0 for single-mate arm hits) with NB2 damping 1 / (1 + phi * n_s).
pub fn bubble_nb2_g_stat(prof1: &[f32], prof2: &[f32], phi: f64) -> (f64, usize) {
    let ns = prof1.len().min(prof2.len());
    if ns < 2 {
        return (0.0, 0);
    }
    let mut f1 = Vec::with_capacity(ns);
    let mut f2 = Vec::with_capacity(ns);
    let mut tot1 = 0.0f64;
    let mut tot2 = 0.0f64;
    let mut active = 0usize;
    for s in 0..ns {
        let a = (prof1[s] as f64 * 0.75).max(0.0);
        let b = (prof2[s] as f64 * 0.75).max(0.0);
        f1.push(a);
        f2.push(b);
        tot1 += a;
        tot2 += b;
        if a + b >= 1.0 {
            active += 1;
        }
    }
    let tot = tot1 + tot2;
    if active < 2 || tot1 <= 1e-9 || tot2 <= 1e-9 {
        return (0.0, active);
    }
    let p0 = (tot1 / tot).clamp(1e-9, 1.0 - 1e-9);
    let mut g_nb = 0.0f64;
    for s in 0..ns {
        let n = f1[s] + f2[s];
        if n <= 1e-9 {
            continue;
        }
        let mut gs = 0.0f64;
        if f1[s] > 1e-9 {
            gs += 2.0 * f1[s] * ((f1[s] / n) / p0).ln();
        }
        if f2[s] > 1e-9 {
            gs += 2.0 * f2[s] * ((f2[s] / n) / (1.0 - p0)).ln();
        }
        g_nb += gs / (1.0 + phi * n);
    }
    (g_nb.max(0.0), active)
}

#[inline]
pub(crate) fn node_eff(g: &Graph, u: usize, rl: f64) -> f64 {
    (g.nodes[u].nk as f64 + (rl - g.k as f64).max(0.0)).max(1.0)
}

#[inline]
pub(crate) fn node_read_depth(g: &Graph, m: &Mapped, u: usize, rl: f64) -> f64 {
    let tot: f64 = m.prof[u].iter().map(|&x| x as f64).sum();
    tot / node_eff(g, u, rl) * rl
}

fn prof_cosine_and_ratio(a: &[f64], b: &[f64]) -> (f64, f64) {
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    let mut sa = 0.0f64;
    let mut sb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        dot += x * y;
        na += x * x;
        nb += y * y;
        sa += x;
        sb += y;
    }
    let cos = if na > 1e-18 && nb > 1e-18 { dot / (na.sqrt() * nb.sqrt()) } else { 0.0 };
    let lr = if sa > 1e-12 && sb > 1e-12 { (sa / sb).ln().abs() } else { 99.0 };
    (cos, lr)
}

/// M3: Detect all simple bubbles in the final graph, classify via NB2 multi-sample LRT + PE phasing,
/// preserve StrainDiff & StrainPhase arms (mark-not-delete), and optionally collapse ErrorCollapse arms.
pub fn classify_bubbles_lrt(
    g: &mut Graph,
    m: &Mapped,
    out_tsv: Option<&str>,
    collapse_errors: bool,
) -> M3Result {
    let nn = g.nodes.len();
    let ns = if m.prof.is_empty() { 0 } else { m.prof[0].len() };
    let k = g.k;
    let max_bub_len = 50_000usize;
    let max_err_len = (3 * k).max(360);

    let mut seen: HashSet<(u32, u32)> = HashSet::new();
    let mut raw_bubbles: Vec<(u32, u32, u32, bool, u32, bool)> = Vec::new();

    for le in 0..2 * nn {
        let lu = le >> 1;
        if !g.nodes[lu].alive || g.adj[le].len() < 2 {
            continue;
        }
        let mut by_re: HashMap<u32, Vec<(u32, bool)>> = HashMap::new();
        for &b in &g.adj[le] {
            let v = (b >> 1) as usize;
            if v == lu || !g.nodes[v].alive || g.nodes[v].len() > max_bub_len {
                continue;
            }
            if g.adj[b as usize].len() != 1 {
                continue;
            }
            let opp = (b ^ 1) as usize;
            if g.adj[opp].len() != 1 {
                continue;
            }
            let re = g.adj[opp][0];
            let ru = (re >> 1) as usize;
            if ru == lu || ru == v || !g.nodes[ru].alive {
                continue;
            }
            let v_rev = (b & 1) == 1;
            by_re.entry(re).or_default().push((v as u32, v_rev));
        }
        let mut re_keys: Vec<u32> = by_re.keys().copied().collect();
        re_keys.sort_unstable();
        for re in re_keys {
            let mut arms = by_re.remove(&re).unwrap();
            arms.sort_unstable_by_key(|x| x.0);
            arms.dedup_by_key(|x| x.0);
            if arms.len() == 2 {
                let (v1, r1) = arms[0];
                let (v2, r2) = arms[1];
                let (l1, l2) = (g.nodes[v1 as usize].len() as i64, g.nodes[v2 as usize].len() as i64);
                if (l1 - l2).abs() > 50.max(l1.max(l2) / 5) {
                    continue;
                }
                let pkey = if v1 < v2 { (v1, v2) } else { (v2, v1) };
                if seen.insert(pkey) {
                    raw_bubbles.push((le as u32, re, v1, r1, v2, r2));
                }
            }
        }
    }
    raw_bubbles.sort_unstable_by_key(|x| (x.2, x.4));

    let mut is_arm_prelim = vec![false; nn];
    for &(_, _, v1, _, v2, _) in &raw_bubbles {
        is_arm_prelim[v1 as usize] = true;
        is_arm_prelim[v2 as usize] = true;
    }
    let mut has_arm_pe = vec![false; nn];
    for (&lk, &cnt) in &m.links {
        if cnt == 0 {
            continue;
        }
        let a = ((lk >> 32) as usize) >> 1;
        let b = ((lk & 0xffff_ffff) as usize) >> 1;
        if a < nn && b < nn && a != b && is_arm_prelim[a] && is_arm_prelim[b] {
            has_arm_pe[a] = true;
            has_arm_pe[b] = true;
        }
    }

    let mut bubbles = Vec::new();
    let mut is_strain_arm = vec![false; nn];
    let mut is_shared_anchor = vec![false; nn];
    let mut n_diff = 0usize;
    let mut n_phase = 0usize;
    let mut n_collapsed = 0usize;
    let mut to_delete: Vec<usize> = Vec::new();

    let mut bw = out_tsv.map(|p| {
        let mut f = BufWriter::new(File::create(p).unwrap());
        writeln!(
            f,
            "bubble_id\tleft_uid\tright_uid\tv1\tv2\tcov1\tcov2\tg_nb\tcrit\tclass\tprof1\tprof2"
        )
        .unwrap();
        f
    });

    for (bi, &(le, re, v1, r1, v2, r2)) in raw_bubbles.iter().enumerate() {
        let c1 = g.nodes[v1 as usize].cov();
        let c2 = g.nodes[v2 as usize].cov();
        let p1 = &m.prof[v1 as usize];
        let p2 = &m.prof[v2 as usize];
        let rd1: f64 = p1.iter().map(|&x| x as f64).sum();
        let rd2: f64 = p2.iter().map(|&x| x as f64).sum();
        let rmin = rd1.min(rd2);
        let rmax = rd1.max(rd2).max(1e-9);
        let cmin = c1.min(c2);
        let cmax = c1.max(c2).max(1e-9);
        let ratio = (rmin / rmax).max(cmin / cmax);
        let (g_nb, active_s) = bubble_nb2_g_stat(p1, p2, 0.005);
        let df = active_s.saturating_sub(1);
        let crit = chi2_crit_1e4(df);
        let phased = has_arm_pe[v1 as usize] || has_arm_pe[v2 as usize];

        // Note: k=119 k-mer coverage c = D * (L-k+1)/L = 0.213 * D, so an 8x minor strain has c~1.7!
        // Gate on total mapped reads (rmin >= 3.0) and differential/phased support instead of k-dependent cmin.
        // Effective thresholds relative to chi2_crit_1e4(df):
        //   - unphased StrainDiff: 0.50 * chi2_1e4(df) (df=1: 7.57 [p~5.9e-3], df=3: 10.55 [p~1.4e-2])
        //   - PE-phased StrainDiff: 0.30 * chi2_1e4(df) (df=1: 4.54 [p~3.3e-2], df=3: 6.33 [p~9.7e-2]) with ratio>=0.10
        //   - StrainPhase: equal-depth/S=1 strain bubbles (rmin>=3.0, ratio>=0.12) or long SVs (>max_err_len)
        //   - ErrorCollapse: short (<=max_err_len) low-support bubbles failing all strain gates above.
        let eff_crit = 0.50 * crit;
        let class = if ns >= 2 && df >= 1 && g_nb >= eff_crit && rmin >= 3.0 {
            BubbleClass::StrainDiff
        } else if ns >= 2 && df >= 1 && g_nb >= 0.30 * crit && ratio >= 0.10 && rmin >= 3.0 && phased {
            BubbleClass::StrainDiff
        } else if rmin >= 3.0 && ratio >= 0.12 && (ns == 1 || phased || ratio >= 0.20) {
            BubbleClass::StrainPhase
        } else if g.nodes[v1 as usize].len().min(g.nodes[v2 as usize].len()) <= max_err_len {
            BubbleClass::ErrorCollapse
        } else {
            BubbleClass::StrainPhase
        };

        if let Some(ref mut w) = bw {
            let s1: Vec<String> = p1.iter().map(|x| format!("{:.1}", x)).collect();
            let s2: Vec<String> = p2.iter().map(|x| format!("{:.1}", x)).collect();
            writeln!(
                w,
                "b{}\tu{}\tu{}\tu{}\tu{}\t{:.2}\t{:.2}\t{:.2}\t{:.2}\t{}\t{}\t{}",
                bi,
                le >> 1,
                re >> 1,
                v1,
                v2,
                c1,
                c2,
                g_nb,
                if eff_crit.is_finite() { eff_crit } else { 0.0 },
                class.as_str(),
                s1.join(","),
                s2.join(",")
            )
            .unwrap();
        }

        match class {
            BubbleClass::StrainDiff => {
                n_diff += 1;
                is_strain_arm[v1 as usize] = true;
                is_strain_arm[v2 as usize] = true;
                is_shared_anchor[(le >> 1) as usize] = true;
                is_shared_anchor[(re >> 1) as usize] = true;
                bubbles.push(StrainBubble { left_end: le, right_end: re, v1, v1_rev: r1, v2, v2_rev: r2, g_nb, crit: eff_crit, class });
            }
            BubbleClass::StrainPhase => {
                n_phase += 1;
                is_strain_arm[v1 as usize] = true;
                is_strain_arm[v2 as usize] = true;
                is_shared_anchor[(le >> 1) as usize] = true;
                is_shared_anchor[(re >> 1) as usize] = true;
                bubbles.push(StrainBubble { left_end: le, right_end: re, v1, v1_rev: r1, v2, v2_rev: r2, g_nb, crit: eff_crit, class });
            }
            BubbleClass::ErrorCollapse => {
                n_collapsed += 1;
                if collapse_errors {
                    let weak = if c1 < c2 { v1 as usize } else { v2 as usize };
                    to_delete.push(weak);
                }
            }
        }
    }

    if collapse_errors && !to_delete.is_empty() {
        for u in to_delete {
            if g.nodes[u].alive {
                g.delete(u);
            }
        }
    }

    M3Result {
        bubbles,
        is_strain_arm,
        is_shared_anchor,
        n_diff,
        n_phase,
        n_collapsed,
    }
}

/// NB2 deviance of a candidate node `w` against target strain depth rate vector `mu_rate[s]`
/// (expected touches per effective bp in sample `s`). Lower is better!
#[inline]
pub(crate) fn nb2_node_deviance(g: &Graph, m: &Mapped, w: usize, mu_rate: &[f64], rl: f64, phi: f64) -> f64 {
    let eff = node_eff(g, w, rl);
    let ns = mu_rate.len().min(m.prof[w].len());
    let mut dev = 0.0f64;
    for s in 0..ns {
        let obs = (m.prof[w][s] as f64 * 0.5).max(0.0);
        let exp = (mu_rate[s] * eff * 0.5).max(0.05);
        let d = if obs > 1e-9 {
            2.0 * (obs * (obs / exp).ln() - (obs - exp))
        } else {
            2.0 * exp
        };
        dev += d / (1.0 + phi * exp);
    }
    dev
}

#[inline]
fn pair_link_ends(m: &Mapped, a_end: u32, b_end: u32) -> u32 {
    m.links.get(&lkey(a_end, b_end)).copied().unwrap_or(0)
}

pub(crate) fn pair_link_nodes(m: &Mapped, u: u32, v: u32) -> u32 {
    let mut s = 0u32;
    for su in 0..2u32 {
        for sv in 0..2u32 {
            s += pair_link_ends(m, 2 * u + su, 2 * v + sv);
        }
    }
    s
}

pub(crate) fn recent_link_support(g: &Graph, m: &Mapped, path_nodes: &[(u32, bool)], w: u32, w_rev: bool) -> f64 {
    let we = entry_end(w, w_rev);
    let mut dist = 0usize;
    let mut sup = 0.0f64;
    for &(pn, pr) in path_nodes.iter().rev() {
        let pe = exit_end(pn, pr);
        let c = pair_link_ends(m, pe, we) as f64;
        if c > 0.0 {
            sup += c;
        }
        dist += g.nodes[pn as usize].len().saturating_sub(g.k - 1);
        if dist > 1500 {
            break;
        }
    }
    sup
}

#[derive(Clone)]
pub struct ResolvedContig {
    pub seq: Vec<u8>,
    pub nodes: Vec<(u32, bool)>,
    pub ovls: Vec<u32>,
    pub depth_per_sample: Vec<f64>,
    pub bin_tag: String,
    pub circular: bool,
}

pub(crate) fn build_elinks(m: &Mapped, nn: usize) -> Vec<Vec<(u32, u32)>> {
    let mut e: Vec<Vec<(u32, u32)>> = vec![Vec::new(); 2 * nn];
    for (&key, &c) in &m.links {
        if c == 0 {
            continue;
        }
        let a = (key >> 32) as usize;
        let b = (key & 0xffff_ffff) as usize;
        if a < 2 * nn && b < 2 * nn {
            e[a].push((b as u32, c));
            e[b].push((a as u32, c));
        }
    }
    for v in &mut e {
        v.sort_unstable();
    }
    e
}

fn assemble_path_seq_ovls(g: &Graph, nodes: &[(u32, bool)], ovls: &[u32]) -> Vec<u8> {
    if nodes.is_empty() {
        return Vec::new();
    }
    let mut seq = g.oseq(nodes[0].0 as usize, nodes[0].1);
    for (idx, &(u, rev)) in nodes[1..].iter().enumerate() {
        let s = g.oseq(u as usize, rev);
        let ov = ovls[idx] as usize;
        if s.len() > ov {
            seq.extend_from_slice(&s[ov..]);
        }
    }
    seq
}

/// Verify that a closed GFA cycle `ns_vec` represents a genuine circular replicon (`_circ`)
/// rather than a chromosomal direct-repeat loop (`A -> R -> X -> R -> B`) or tandem repeat.
///
/// Requirements:
/// 1. Closing GFA overlap edge `exit_end(last) -> entry_end(first)` exists.
/// 2. Post-trim assembled path length `>= MIN_CIRC_REPLICON_BP` (`2,000 bp`).
/// 3. Cycle-internal copy uniformity (`copy ~ 1`):
///    - At least 70% of cycle bp has depth `<= 1.55 * cyc_med` (length-weighted cycle median depth).
///    - Both closing junction endpoints (`first`, `last`) have depth `<= 1.65 * cyc_med`.
///    - For single-unitig self-loops (`ns_vec.len() == 1`), if `bin_target_cov > 1.0`, depth `<= 1.65 * bin_target_cov`.
/// 4. Junction-spanning PE verification (when `m.links` is populated, i.e. paired-end reads):
///    - `ns_vec.len() == 1`: strict GFA isolation (`d0 == 1 && d1 == 1`) AND zero external PE escape
///      from either end (`ext_pe == 0`), since `m.links` does not store self-node links (`u == u`).
///    - `ns_vec.len() >= 2`: across the 1 kb tail/head closing window, require `uniq_win_pe >= 2`
///      concordant PE pairs linking single-copy (`<= 1.50 * cyc_med`) tail & head unitigs (`tu != hu`),
///      and require closing PE to dominate external escape PE (`win_pe >= 1.25 * win_ext_pe`).
pub(crate) fn verify_circular_replicon(
    g: &Graph,
    m: &Mapped,
    elinks: &[Vec<(u32, u32)>],
    ns_vec: &[(u32, bool)],
    ovls_vec: &[u32],
    rl: f64,
    bin_target_cov: f64,
) -> bool {
    let Some(&(first_u, first_r)) = ns_vec.first() else {
        return false;
    };
    let Some(&(last_u, last_r)) = ns_vec.last() else {
        return false;
    };
    let ee = exit_end(last_u, last_r) as usize;
    let fe = entry_end(first_u, first_r);
    if !g.adj[ee].contains(&fe) {
        return false;
    }

    let km1 = g.k.saturating_sub(1);
    let mut plen = g.nodes[first_u as usize].len();
    for i in 1..ns_vec.len() {
        let raw_ov = ovls_vec.get(i - 1).copied().unwrap_or(km1 as u32);
        let ov = if raw_ov == u32::MAX { 0 } else { raw_ov as usize };
        plen = plen.saturating_add(g.nodes[ns_vec[i].0 as usize].len().saturating_sub(ov));
    }
    if plen.saturating_sub(km1) < MIN_CIRC_REPLICON_BP {
        return false;
    }

    // Compute length-weighted median read depth across the cycle itself (`cyc_med`).
    // Using cycle-internal depth preserves genuine high-copy plasmids/phages inside a lower-depth host bin
    // while rejecting chromosomal direct-repeat circles `[X (1x), R (2x+)]` whose closing node is >= 2x.
    let mut len_cov: Vec<(f64, usize)> = Vec::with_capacity(ns_vec.len());
    let mut tot_node_len = 0usize;
    for &(u, _) in ns_vec {
        let ui = u as usize;
        let ul = g.nodes[ui].len();
        let uc = node_read_depth(g, m, ui, rl);
        len_cov.push((uc, ul));
        tot_node_len += ul;
    }
    len_cov.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut acc_l = 0usize;
    let mut cyc_med = len_cov[0].0;
    for &(uc, ul) in &len_cov {
        acc_l += ul;
        if acc_l * 2 >= tot_node_len {
            cyc_med = uc;
            break;
        }
    }

    let c_first = node_read_depth(g, m, first_u as usize, rl);
    let c_last = node_read_depth(g, m, last_u as usize, rl);

    if cyc_med > 0.5 {
        if c_first > cyc_med * 1.65 || c_last > cyc_med * 1.65 {
            return false;
        }
        let uniq_bp: usize = len_cov
            .iter()
            .filter(|&&(uc, _)| uc <= cyc_med * 1.55)
            .map(|&(_, ul)| ul)
            .sum();
        if uniq_bp * 10 < tot_node_len * 7 {
            return false;
        }
    }

    if ns_vec.len() == 1 {
        let fu = first_u as usize;
        let d0 = g.adj[2 * fu].len();
        let d1 = g.adj[2 * fu + 1].len();
        if d0 != 1 || d1 != 1 {
            return false;
        }
        if bin_target_cov > 1.0 && c_first > bin_target_cov * 1.65 {
            return false;
        }
        if !m.links.is_empty() {
            for side in 0..2 {
                let end = 2 * fu + side;
                if let Some(el) = elinks.get(end) {
                    if el.iter().any(|&(b, c)| c > 0 && (b >> 1) as usize != fu) {
                        return false;
                    }
                }
            }
        }
        return true;
    }

    // Multi-node cycle (ns_vec.len() >= 2):
    // When paired-end links are available, require concordant PE pairs spanning the closing junction
    // between single-copy (`copy ~ 1`) tail and head unitigs, dominating external escape PE.
    if !m.links.is_empty() {
        let cyc_set: HashSet<u32> = ns_vec.iter().map(|&(u, _)| u).collect();

        let mut tail: Vec<(u32, bool, f64)> = Vec::new();
        let mut dist = 0usize;
        for &(u, r) in ns_vec.iter().rev() {
            let uc = node_read_depth(g, m, u as usize, rl);
            tail.push((u, r, uc));
            dist += g.nodes[u as usize].len().saturating_sub(km1);
            if dist > 1000 {
                break;
            }
        }
        let mut head: Vec<(u32, bool, f64)> = Vec::new();
        dist = 0;
        for &(u, r) in ns_vec {
            let uc = node_read_depth(g, m, u as usize, rl);
            head.push((u, r, uc));
            dist += g.nodes[u as usize].len().saturating_sub(km1);
            if dist > 1000 {
                break;
            }
        }

        let mut win_pe: u64 = 0;
        let mut uniq_win_pe: u64 = 0;
        for &(tu, tr, tc) in &tail {
            let te = exit_end(tu, tr);
            for &(hu, hr, hc) in &head {
                if tu == hu {
                    continue;
                }
                let he = entry_end(hu, hr);
                let c = pair_link_ends(m, te, he) as u64;
                if c > 0 {
                    win_pe += c;
                    if cyc_med <= 0.5 || (tc <= cyc_med * 1.50 && hc <= cyc_med * 1.50) {
                        uniq_win_pe += c;
                    }
                }
            }
        }
        if uniq_win_pe < 2 {
            return false;
        }

        let mut win_ext_pe: u64 = 0;
        for &(tu, tr, _) in &tail {
            let te = exit_end(tu, tr) as usize;
            if let Some(el) = elinks.get(te) {
                for &(b, c) in el {
                    if !cyc_set.contains(&(b >> 1)) {
                        win_ext_pe += c as u64;
                    }
                }
            }
        }
        for &(hu, hr, _) in &head {
            let he = entry_end(hu, hr) as usize;
            if let Some(el) = elinks.get(he) {
                for &(b, c) in el {
                    if !cyc_set.contains(&(b >> 1)) {
                        win_ext_pe += c as u64;
                    }
                }
            }
        }
        if win_pe * 4 < win_ext_pe * 5 {
            return false;
        }
    }

    true
}

/// Core M5 Path Walker for ONE target strain or soft bin!
fn walk_strain_or_bin(
    g: &Graph,
    m: &Mapped,
    shared_mask: &[bool],
    elinks: &[Vec<(u32, u32)>],
    owned: &[bool],
    forbidden: &[bool],
    mu_rate: &[f64],
    total_backbone_cov: f64,
    rl: f64,
    bin_tag: &str,
    min_out: usize,
) -> (Vec<ResolvedContig>, Vec<bool>) {
    let nn = g.nodes.len();
    let ns = mu_rate.len();
    let km1 = g.k.saturating_sub(1) as u32;
    let mut claimed_local = vec![false; nn];
    let mut used_any = vec![false; nn];

    let mut seeds: Vec<usize> = (0..nn)
        .filter(|&u| g.nodes[u].alive && owned[u] && !forbidden[u])
        .collect();
    seeds.sort_unstable_by(|&a, &b| g.nodes[b].len().cmp(&g.nodes[a].len()).then(a.cmp(&b)));

    let target_cov: f64 = mu_rate.iter().sum::<f64>() * rl;
    let backbone_cov = total_backbone_cov.max(target_cov).max(1.0);
    let repeat_cov_thr = (backbone_cov * 1.75).max(target_cov * 2.5);

    let is_repeat_node = |u: usize| -> bool {
        let rdepth = node_read_depth(g, m, u, rl);
        if target_cov > 1.0 && rdepth > repeat_cov_thr {
            return true;
        }
        if owned[u] || shared_mask[u] {
            return false;
        }
        let d0 = g.adj[2 * u].len();
        let d1 = g.adj[2 * u + 1].len();
        d0 >= 2 && d1 >= 2
    };

    // Safe PE-link dead-end overlap bridge (mirrors Extender::try_jump: dead-end -> dead-end, >=2 PE & >=3x runner-up,
    // exact 15..k-1 bp overlap with <=1 mismatch). Restores low-coverage k=119 coverage dips without misjoins!
    let try_overlap_jump = |nodes: &[(u32, bool)], visits: &HashMap<u32, u32>, cl: &[bool]| -> Option<(u32, bool, u32)> {
        let &(cur, cur_rev) = nodes.last()?;
        let cur_u = cur as usize;
        let ee = exit_end(cur, cur_rev) as usize;
        if !g.adj[ee].is_empty() {
            return None;
        }
        let mut votes: HashMap<(u32, bool), u32> = HashMap::new();
        let mut dist = 0usize;
        for &(pn, pr) in nodes.iter().rev() {
            let pe = exit_end(pn, pr) as usize;
            for &(t, c) in &elinks[pe] {
                let w = (t >> 1) as usize;
                if !g.nodes[w].alive || forbidden[w] || w == cur_u {
                    continue;
                }
                if visits.get(&(w as u32)).copied().unwrap_or(0) >= 1 {
                    continue;
                }
                if cl[w] && !shared_mask[w] {
                    continue;
                }
                if !g.adj[t as usize].is_empty() {
                    continue;
                }
                if is_repeat_node(w) {
                    continue;
                }
                if !owned[w] && !shared_mask[w] {
                    // Only jump into an unowned dead-end if its depth/profile clearly matches this bin!
                    if target_cov > 1.0 {
                        let wd = node_read_depth(g, m, w, rl);
                        if wd > repeat_cov_thr || wd < target_cov * 0.25 {
                            continue;
                        }
                        if ns >= 2 && nb2_node_deviance(g, m, w, mu_rate, rl, 0.05) > 3.0 * (ns as f64) + 12.0 {
                            continue;
                        }
                    }
                }
                let wr = (t & 1) == 1;
                *votes.entry((w as u32, wr)).or_insert(0) += c;
            }
            dist += g.nodes[pn as usize].len().saturating_sub(g.k - 1);
            if dist > 700 {
                break;
            }
        }
        if votes.is_empty() {
            return None;
        }
        let mut ranked: Vec<((u32, bool), u32)> = votes.into_iter().collect();
        ranked.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
        let (best_nw, best_c) = ranked[0];
        let sec_c = ranked.get(1).map(|x| x.1).unwrap_or(0);
        if best_c < 2 || (sec_c > 0 && best_c < 3 * sec_c) {
            return None;
        }
        let s1 = g.oseq(cur_u, cur_rev);
        let s2 = g.oseq(best_nw.0 as usize, best_nw.1);
        let max_o = (g.k - 1).min(s1.len()).min(s2.len());
        for o in (15..=max_o).rev() {
            let a = &s1[s1.len() - o..];
            let b = &s2[..o];
            let max_mm = if o >= 30 { 1 } else { 0 };
            let mut mm = 0usize;
            for i in 0..o {
                if a[i] != b[i] {
                    mm += 1;
                    if mm > max_mm {
                        break;
                    }
                }
            }
            if mm <= max_mm {
                return Some((best_nw.0, best_nw.1, o as u32));
            }
        }
        None
    };

    let choose_next = |nodes: &[(u32, bool)], visits: &HashMap<u32, u32>| -> Option<(u32, bool, u32)> {
        let &(cur, cur_rev) = nodes.last()?;
        let cur_u = cur as usize;
        let ee = exit_end(cur, cur_rev) as usize;
        let mut cands: Vec<(u32, bool)> = Vec::new();
        for &b in &g.adj[ee] {
            let w = (b >> 1) as usize;
            if !g.nodes[w].alive || forbidden[w] {
                continue;
            }
            let w_rev = (b & 1) == 1;
            cands.push((w as u32, w_rev));
        }
        if cands.is_empty() {
            return None;
        }

        let cur_is_rep = is_repeat_node(cur_u);

        if cands.len() == 1 {
            let (w, wr) = cands[0];
            let wi = w as usize;
            if visits.get(&w).copied().unwrap_or(0) >= 1 {
                return None;
            }
            if is_repeat_node(wi) && g.nodes[wi].len() >= 450 {
                if recent_link_support(g, m, nodes, w, wr) < 3.0 {
                    return None;
                }
            }
            if !owned[wi] && !shared_mask[wi] && target_cov > 1.5 && g.nodes[wi].len() >= 300 {
                let wd = node_read_depth(g, m, wi, rl);
                let dev_t = nb2_node_deviance(g, m, wi, mu_rate, rl, 0.05);
                if wd > repeat_cov_thr && recent_link_support(g, m, nodes, w, wr) < 3.0 {
                    return None;
                }
                if wd < target_cov * 0.35 && dev_t > 12.0 && recent_link_support(g, m, nodes, w, wr) < 3.0 {
                    return None;
                }
            }
            return Some((w, wr, km1));
        }

        let non_tips: Vec<(u32, bool)> = cands
            .iter()
            .copied()
            .filter(|&(w, wr)| {
                let wlen = g.nodes[w as usize].len();
                let w_exit = exit_end(w, wr) as usize;
                !(wlen < 2 * g.k && g.adj[w_exit].is_empty())
            })
            .collect();
        if !non_tips.is_empty() && non_tips.len() < cands.len() {
            cands = non_tips;
            if cands.len() == 1 {
                let (w, wr) = cands[0];
                let wi = w as usize;
                if visits.get(&w).copied().unwrap_or(0) >= 1 {
                    return None;
                }
                if is_repeat_node(wi) && g.nodes[wi].len() >= 450 && recent_link_support(g, m, nodes, w, wr) < 3.0 {
                    return None;
                }
                return Some((w, wr, km1));
            }
        }

        let owned_cands: Vec<(u32, bool)> = cands.iter().copied().filter(|&(w, _)| owned[w as usize]).collect();
        let has_forb_sibling = g.adj[ee].iter().any(|&b| forbidden[(b >> 1) as usize]);
        if owned_cands.len() == 1 && !cur_is_rep && has_forb_sibling {
            let (w, wr) = owned_cands[0];
            if visits.get(&w).copied().unwrap_or(0) < 1 {
                return Some((w, wr, km1));
            }
            return None;
        }

        let mut scored: Vec<(f64, f64, f64, f64, u32, bool)> = Vec::with_capacity(cands.len());
        for &(w, wr) in &cands {
            let wi = w as usize;
            let lk = recent_link_support(g, m, nodes, w, wr);
            let dev = if ns >= 1 && target_cov > 0.5 {
                nb2_node_deviance(g, m, wi, mu_rate, rl, 0.04)
            } else {
                0.0
            };
            let wd = node_read_depth(g, m, wi, rl);
            let own_bonus = if owned[wi] { 8.0 } else { 0.0 };
            let score = own_bonus + 3.0 * lk - 0.5 * dev;
            scored.push((score, lk, dev, wd, w, wr));
        }
        scored.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap().then(a.4.cmp(&b.4)));

        let best = scored[0];
        let second = scored[1];
        if visits.get(&best.4).copied().unwrap_or(0) >= 1 {
            return None;
        }

        let link_win = best.1 >= 2.0 && best.1 >= 3.0 * second.1.max(0.5);
        if cur_is_rep {
            if link_win && !(is_repeat_node(best.4 as usize) && g.nodes[best.4 as usize].len() >= 450) {
                return Some((best.4, best.5, km1));
            }
            return None;
        }
        let dev_win = ns >= 1
            && target_cov > 1.5
            && (second.2 - best.2) >= 12.0
            && best.2 <= 3.0 * (ns as f64) + 12.0
            && best.3 <= repeat_cov_thr
            && best.3 >= target_cov * 0.35;

        if link_win || dev_win {
            if is_repeat_node(best.4 as usize) && g.nodes[best.4 as usize].len() >= 450 && !link_win {
                return None;
            }
            return Some((best.4, best.5, km1));
        }
        None
    };

    let mut out_ctgs = Vec::new();
    for &seed in &seeds {
        if claimed_local[seed] {
            continue;
        }
        let mut nodes: Vec<(u32, bool)> = vec![(seed as u32, false)];
        let mut ovls: Vec<u32> = Vec::new();
        let mut visits: HashMap<u32, u32> = HashMap::new();
        visits.insert(seed as u32, 1);

        let km1_u = km1 as usize;
        let closes_replicon_cycle = |ns_vec: &[(u32, bool)], ovls_vec: &[u32]| -> bool {
            if !ns_vec.iter().any(|&(u, _)| !is_repeat_node(u as usize)) {
                return false;
            }
            verify_circular_replicon(g, m, elinks, ns_vec, ovls_vec, rl, target_cov)
        };

        let mut is_circular = closes_replicon_cycle(&nodes, &ovls);
        if !is_circular {
            loop {
                let next_step = choose_next(&nodes, &visits)
                    .or_else(|| try_overlap_jump(&nodes, &visits, &claimed_local));
                let Some((w, wr, ov)) = next_step else { break; };
                let wi = w as usize;
                if claimed_local[wi] && !shared_mask[wi] {
                    break;
                }
                nodes.push((w, wr));
                ovls.push(ov);
                *visits.entry(w).or_insert(0) += 1;
                if closes_replicon_cycle(&nodes, &ovls) {
                    is_circular = true;
                    break;
                }
            }
        }
        // Only extend backward if the forward walk did NOT already close a complete >=2 kb replicon circle!
        // (Prevents 1.4x concatemer wrapping around circular phage/plasmid/bacterial replicons.)
        if !is_circular {
            nodes.reverse();
            ovls.reverse();
            for x in &mut nodes {
                x.1 = !x.1;
            }
            loop {
                let next_step = choose_next(&nodes, &visits)
                    .or_else(|| try_overlap_jump(&nodes, &visits, &claimed_local));
                let Some((w, wr, ov)) = next_step else { break; };
                let wi = w as usize;
                if claimed_local[wi] && !shared_mask[wi] {
                    break;
                }
                nodes.push((w, wr));
                ovls.push(ov);
                *visits.entry(w).or_insert(0) += 1;
                if closes_replicon_cycle(&nodes, &ovls) {
                    is_circular = true;
                    break;
                }
            }
            nodes.reverse();
            ovls.reverse();
            for x in &mut nodes {
                x.1 = !x.1;
            }
        }

        if !is_circular {
            while nodes.len() > 1 && is_repeat_node(nodes.last().unwrap().0 as usize) {
                nodes.pop();
                ovls.pop();
            }
            while nodes.len() > 1 && is_repeat_node(nodes[0].0 as usize) {
                nodes.remove(0);
                ovls.remove(0);
            }
        }

        let mut seq = assemble_path_seq_ovls(g, &nodes, &ovls);
        // Require BOTH a true closing GFA overlap edge (is_circular == true) AND post-trim length >= 2 kb.
        // Never mark `_circ` from a head==tail (k-1) match alone without a closing GFA edge.
        if is_circular {
            if km1_u > 0 && seq.len() > 2 * km1_u && seq[..km1_u] == seq[seq.len() - km1_u..] {
                // #C389: trim exact (k-1) circularizing overlap on verified _circ replicons
                seq.truncate(seq.len() - km1_u);
            }
            if seq.len() < MIN_CIRC_REPLICON_BP {
                is_circular = false;
            }
        }
        if seq.len() < min_out {
            continue;
        }
        for &(u, _) in &nodes {
            let ui = u as usize;
            claimed_local[ui] = true;
            if !is_repeat_node(ui) {
                used_any[ui] = true;
            }
        }

        let mut p_sum = vec![0.0f64; ns];
        let mut eff_sum = 0.0f64;
        for &(u, _) in &nodes {
            let ui = u as usize;
            if !shared_mask[ui] {
                let e = node_eff(g, ui, rl);
                eff_sum += e;
                for s in 0..ns {
                    p_sum[s] += m.prof[ui][s] as f64;
                }
            }
        }
        let depth_per_sample: Vec<f64> = if eff_sum > 1.0 {
            p_sum.iter().map(|&v| v / eff_sum * rl).collect()
        } else {
            mu_rate.iter().map(|&r| r * rl).collect()
        };
        out_ctgs.push(ResolvedContig {
            seq,
            nodes,
            ovls,
            depth_per_sample,
            bin_tag: bin_tag.to_string(),
            circular: is_circular,
        });
    }

    (out_ctgs, used_any)
}

/// M5 Mode A: Explicit Per-Bin Resolve using `--load-graph` + `--soft-bins`!
pub fn resolve_per_bin_soft(
    g: &Graph,
    m: &Mapped,
    m3: &M3Result,
    sf: &SoftFlowData,
    rl: f64,
    ns: usize,
    min_out: usize,
) -> (Vec<ResolvedContig>, Vec<bool>) {
    let nn = g.nodes.len();
    let mut bin_ids: Vec<i32> = Vec::new();
    let mut pair_shared: HashMap<(i32, i32), usize> = HashMap::new();
    let mut active_bins_u: Vec<Vec<i32>> = vec![Vec::new(); nn];
    for (u, sb) in sf.bins.iter().enumerate() {
        let mut act: Vec<i32> = Vec::new();
        for &(bid, p) in &sb.probs {
            if bid >= 0 && p >= 0.25 {
                bin_ids.push(bid);
                act.push(bid);
            }
        }
        act.sort_unstable();
        act.dedup();
        if act.len() >= 2 {
            for i in 0..act.len() {
                for j in (i + 1)..act.len() {
                    *pair_shared.entry((act[i], act[j])).or_insert(0) += 1;
                }
            }
        }
        active_bins_u[u] = act;
    }
    bin_ids.sort_unstable();
    bin_ids.dedup();

    // Authenticate K>=2 sister-strain sub-bin cliques (>=3 co-shared soft-bin unitigs at p>=0.25).
    // Only bins within the SAME authenticated sister clique may co-emit shared-core contigs;
    // all non-sister bins are strictly partitioned by argmax posterior + non-sister global_owner firewall.
    let mut sister_adj: HashMap<i32, Vec<i32>> = HashMap::new();
    for (&(a, b), &cnt) in &pair_shared {
        if cnt >= 3 {
            sister_adj.entry(a).or_default().push(b);
            sister_adj.entry(b).or_default().push(a);
        }
    }
    for v in sister_adj.values_mut() {
        v.sort_unstable();
    }
    let mut sister_clique: HashMap<i32, usize> = HashMap::new();
    let mut next_clq_id = 0usize;
    for &b in &bin_ids {
        if !sister_adj.contains_key(&b) || sister_clique.contains_key(&b) {
            continue;
        }
        let cid = next_clq_id;
        next_clq_id += 1;
        let mut q = VecDeque::new();
        sister_clique.insert(b, cid);
        q.push_back(b);
        while let Some(x) = q.pop_front() {
            if let Some(nbs) = sister_adj.get(&x) {
                for &y in nbs {
                    if !sister_clique.contains_key(&y) {
                        sister_clique.insert(y, cid);
                        q.push_back(y);
                    }
                }
            }
        }
    }
    let same_sister_clique = |a: i32, b: i32| -> bool {
        if a == b {
            return true;
        }
        match (sister_clique.get(&a), sister_clique.get(&b)) {
            (Some(&ca), Some(&cb)) => ca == cb,
            _ => false,
        }
    };

    // Only unitigs co-shared by >=2 bins in the SAME authenticated sister clique are soft-shared core.
    let mut is_soft_shared = vec![false; nn];
    let mut soft_shared_clq: Vec<Option<usize>> = vec![None; nn];
    for u in 0..nn {
        let act = &active_bins_u[u];
        if act.len() >= 2 {
            let mut clq_found: Option<usize> = None;
            'pair_check: for i in 0..act.len() {
                if let Some(&ci) = sister_clique.get(&act[i]) {
                    for j in (i + 1)..act.len() {
                        if sister_clique.get(&act[j]) == Some(&ci) {
                            clq_found = Some(ci);
                            break 'pair_check;
                        }
                    }
                }
            }
            if let Some(ci) = clq_found {
                is_soft_shared[u] = true;
                soft_shared_clq[u] = Some(ci);
            }
        }
    }

    let elinks = build_elinks(m, nn);

    // Index M3 bubbles by anchors & arms for fast O(E) iterative BFS chain propagation
    let mut node_to_bubs: Vec<Vec<usize>> = vec![Vec::new(); nn];
    for (bi, b) in m3.bubbles.iter().enumerate() {
        for &u in &[b.left_end >> 1, b.right_end >> 1, b.v1, b.v2] {
            node_to_bubs[u as usize].push(bi);
        }
    }

    let mut all_ctgs = Vec::new();
    let mut global_used = vec![false; nn];
    // Tracks the first bin that emitted each non-repeat unitig; blocks non-sister cross-bin duplication.
    let mut global_owner: Vec<i32> = vec![-1; nn];

    for &bid in &bin_ids {
        let bid_clq = sister_clique.get(&bid).copied();
        // Keep m3.is_shared_anchor within each bin so single bins (e.g. jumbo phages with internal SNP bubbles)
        // traverse their own bubbles cleanly, while restricting soft-shared core strictly to authenticated sister cliques
        // (and enforcing cross-bin non-sister uniqueness via global_owner + forbidden!).
        let shared_mask: Vec<bool> = (0..nn)
            .map(|u| m3.is_shared_anchor[u] || (bid_clq.is_some() && soft_shared_clq[u] == bid_clq))
            .collect();

        let mut owned = vec![false; nn];
        let mut forbidden = vec![false; nn];
        let mut prof_sum = vec![0.0f64; ns];
        let mut eff_sum = 0.0f64;
        let mut n_owned = 0usize;
        let mut anc_depths: Vec<f64> = Vec::new();

        for u in 0..nn {
            if !g.nodes[u].alive {
                continue;
            }
            // Non-sister global claim firewall: never re-emit a single-copy unitig already emitted by a non-sister bin.
            let prev_owner = global_owner[u];
            if prev_owner >= 0 && !same_sister_clique(bid, prev_owner) {
                forbidden[u] = true;
                continue;
            }
            let sb = &sf.bins[u];
            if !sb.is_assigned() {
                continue;
            }
            // Deterministic argmax bin (highest posterior, tie-broken by lowest bin id)
            let mut best_b = sb.primary_bin;
            let mut p_max = -1.0f32;
            let mut p_b = 0.0f32;
            for &(b, p) in &sb.probs {
                if b == bid && p > p_b {
                    p_b = p;
                }
                if b >= 0 && (p > p_max || (p == p_max && b < best_b)) {
                    p_max = p;
                    best_b = b;
                }
            }
            if p_max < 0.0 {
                p_max = sb.max_p();
            }
            let is_arm = m3.is_strain_arm[u];
            let soft_sh_here = bid_clq.is_some() && soft_shared_clq[u] == bid_clq;
            let is_owned = if soft_sh_here {
                (!is_arm && (p_b >= 0.45 || (p_b >= 0.30 && p_b >= 0.85 * p_max)))
                    || (is_arm && p_b >= 0.50)
            } else {
                // Non-sister (or exclusive sister) unitig: strictly assigned to its argmax bin best_b!
                best_b == bid && ((!is_arm && p_b >= 0.30) || (is_arm && p_b >= 0.50))
            };
            if is_owned {
                owned[u] = true;
                n_owned += 1;
                if soft_sh_here {
                    anc_depths.push(node_read_depth(g, m, u, rl));
                } else if !shared_mask[u] && (g.nodes[u].len() >= 300 || p_b >= 0.85) {
                    let e = node_eff(g, u, rl);
                    eff_sum += e;
                    for s in 0..ns {
                        prof_sum[s] += m.prof[u][s] as f64;
                    }
                }
            } else if best_b >= 0 && best_b != bid && !same_sister_clique(bid, best_b)
                && ((p_max >= 0.45 && g.nodes[u].len() >= 1000) || (p_max >= 0.75 && p_b <= 0.05))
            {
                // Strictly forbid >=1kb unitigs owned (>=0.45 argmax posterior) or any >=0.75 unitig of a non-sister bin,
                // while allowing GFA-bridging through short (<1kb) noisy low-confidence connector unitigs (global_owner prevents dup).
                forbidden[u] = true;
            } else if p_max >= 0.75 && p_b <= 0.05 && !shared_mask[u] {
                // Strictly forbid unitigs (including sister bubble arms!) exclusively owned (>=0.75) by a sister bin
                forbidden[u] = true;
            }
        }
        if n_owned == 0 {
            continue;
        }
        // Fallback to all exclusive non-shared owned nodes if no >=300 bp exclusive node was present
        if eff_sum <= 1.0 {
            for u in 0..nn {
                if owned[u] && !shared_mask[u] {
                    let e = node_eff(g, u, rl);
                    eff_sum += e;
                    for s in 0..ns {
                        prof_sum[s] += m.prof[u][s] as f64;
                    }
                }
            }
        }
        let mu_rate: Vec<f64> = if eff_sum > 1.0 {
            prof_sum.iter().map(|&v| v / eff_sum).collect()
        } else {
            vec![0.0; ns]
        };
        let bcov: f64 = mu_rate.iter().sum::<f64>() * rl;

        // Iterative BFS bubble-chain propagation: propagates bin ownership & sister-arm exclusion across
        // arbitrary-length consecutive bubble chains (not just 1 hop!), resolving entire sister-strain chromosomes!
        if !m3.bubbles.is_empty() && (bcov > 0.5 || !anc_depths.is_empty()) {
            let max_fit = 4.0 * (ns as f64) + 14.0;
            let mut bub_done = vec![false; m3.bubbles.len()];
            let mut visited_u = vec![false; nn];
            let mut q: VecDeque<(usize, u8)> = VecDeque::new();
            for u in 0..nn {
                if owned[u] && !forbidden[u] {
                    visited_u[u] = true;
                    q.push_back((u, 0));
                }
            }
            while let Some((u, hops_since_bub)) = q.pop_front() {
                for &bi in &node_to_bubs[u] {
                    if bub_done[bi] {
                        continue;
                    }
                    let b = &m3.bubbles[bi];
                    let lu = (b.left_end >> 1) as usize;
                    let ru = (b.right_end >> 1) as usize;
                    let (v1, v2) = (b.v1 as usize, b.v2 as usize);

                    // Decide which arm belongs to this bin:
                    // 1) Explicit soft-bin exclusive ownership/exclusion takes priority
                    // 2) Otherwise NB2 deviance vs pure exclusive mu_rate (+ PE link tie-breaker)
                    let mut pick: i8 = 0; // +1 => v1, -1 => v2
                    if (owned[v1] && !owned[v2]) || (forbidden[v2] && !forbidden[v1]) {
                        pick = 1;
                    } else if (owned[v2] && !owned[v1]) || (forbidden[v1] && !forbidden[v2]) {
                        pick = -1;
                    } else if ns >= 2 && bcov > 1.0 {
                        let d1 = nb2_node_deviance(g, m, v1, &mu_rate, rl, 0.04);
                        let d2 = nb2_node_deviance(g, m, v2, &mu_rate, rl, 0.04);
                        if d1 + 1.5 < d2 && d1 <= max_fit {
                            pick = 1;
                        } else if d2 + 1.5 < d1 && d2 <= max_fit {
                            pick = -1;
                        } else if d1.min(d2) <= max_fit {
                            // Direct PE-link tie-breaker against already-owned neighbor bubble arms
                            let mut s1 = 0u32;
                            let mut s2 = 0u32;
                            for &au in &[lu, ru] {
                                for &nbi in &node_to_bubs[au] {
                                    if nbi == bi { continue; }
                                    let nb = &m3.bubbles[nbi];
                                    for &nv in &[nb.v1, nb.v2] {
                                        if owned[nv as usize] && !forbidden[nv as usize] {
                                            s1 += pair_link_nodes(m, b.v1, nv);
                                            s2 += pair_link_nodes(m, b.v2, nv);
                                        }
                                    }
                                }
                            }
                            if s1 >= 2 && s1 >= 3 * s2.max(1) {
                                pick = 1;
                            } else if s2 >= 2 && s2 >= 3 * s1.max(1) {
                                pick = -1;
                            }
                        }
                    }

                    if pick != 0 {
                        bub_done[bi] = true;
                        let (win, lose) = if pick > 0 { (v1, v2) } else { (v2, v1) };
                        owned[win] = true;
                        forbidden[win] = false;
                        owned[lose] = false;
                        forbidden[lose] = true;
                        anc_depths.push(node_read_depth(g, m, lu, rl));
                        anc_depths.push(node_read_depth(g, m, ru, rl));
                        for &au in &[lu, ru, win] {
                            if !visited_u[au] && !forbidden[au] {
                                visited_u[au] = true;
                                q.push_back((au, 0));
                            }
                        }
                    }
                }

                // Traverse through non-hub connecting unitigs (<=5 hops) to bridge adjacent bubbles in the chain!
                if hops_since_bub < 5 && g.adj[2 * u].len() <= 2 && g.adj[2 * u + 1].len() <= 2 {
                    for side in 0..2 {
                        for &e in &g.adj[2 * u + side] {
                            let w = (e >> 1) as usize;
                            if !g.nodes[w].alive || visited_u[w] || forbidden[w] {
                                continue;
                            }
                            if g.adj[2 * w].len() >= 3 || g.adj[2 * w + 1].len() >= 3 {
                                continue;
                            }
                            let wd = node_read_depth(g, m, w, rl);
                            // Allow stepping through shared anchors or bin-compatible single-copy connectors
                            if shared_mask[w] || (bcov > 0.5 && wd <= bcov * 3.5) {
                                visited_u[w] = true;
                                q.push_back((w, hops_since_bub + 1));
                            }
                        }
                    }
                }
            }
        }

        let backbone_cov = if !anc_depths.is_empty() {
            anc_depths.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let med_anc = anc_depths[anc_depths.len() / 2];
            med_anc.max(bcov * 2.0)
        } else {
            bcov * 2.0
        };
        let tag = format!("bin{}", bid);
        let (ctgs, used) = walk_strain_or_bin(
            g, m, &shared_mask, &elinks, &owned, &forbidden, &mu_rate, backbone_cov, rl, &tag, min_out,
        );
        for u in 0..nn {
            if used[u] {
                global_used[u] = true;
                if global_owner[u] < 0 {
                    global_owner[u] = bid;
                }
            }
        }
        all_ctgs.extend(ctgs);
    }

    (all_ctgs, global_used)
}

/// M5 Mode B: Standalone Multi-Sample & PE-Phased Strain Bubble Resolver!
pub fn resolve_strain_components_standalone(
    g: &Graph,
    m: &Mapped,
    m3: &M3Result,
    rl: f64,
    ns: usize,
    min_out: usize,
) -> (Vec<ResolvedContig>, Vec<bool>) {
    let nn = g.nodes.len();
    let mut global_used = vec![false; nn];
    let mut all_ctgs = Vec::new();
    if m3.bubbles.is_empty() {
        return (all_ctgs, global_used);
    }

    let elinks = build_elinks(m, nn);
    let mut node_to_bubs: Vec<Vec<usize>> = vec![Vec::new(); nn];
    for (bi, b) in m3.bubbles.iter().enumerate() {
        for &u in &[b.left_end >> 1, b.right_end >> 1, b.v1, b.v2] {
            node_to_bubs[u as usize].push(bi);
        }
    }

    let nb = m3.bubbles.len();
    let mut bub_comp = vec![usize::MAX; nb];
    let mut comps: Vec<Vec<usize>> = Vec::new();
    for start_b in 0..nb {
        if bub_comp[start_b] != usize::MAX {
            continue;
        }
        let cid = comps.len();
        let mut comp_bubs = Vec::new();
        let mut q = VecDeque::new();
        bub_comp[start_b] = cid;
        q.push_back(start_b);

        while let Some(bi) = q.pop_front() {
            comp_bubs.push(bi);
            let b = &m3.bubbles[bi];
            let mut nq: VecDeque<(usize, usize)> = VecDeque::new();
            let mut nvis: HashSet<usize> = HashSet::new();
            for &au in &[(b.left_end >> 1) as usize, (b.right_end >> 1) as usize] {
                if nvis.insert(au) {
                    nq.push_back((au, 0));
                }
            }
            while let Some((u, depth)) = nq.pop_front() {
                for &nbi in &node_to_bubs[u] {
                    if bub_comp[nbi] == usize::MAX {
                        bub_comp[nbi] = cid;
                        q.push_back(nbi);
                    }
                }
                if depth >= 8 {
                    continue;
                }
                if g.adj[2 * u].len() <= 2 && g.adj[2 * u + 1].len() <= 2 {
                    for side in 0..2 {
                        for &e in &g.adj[2 * u + side] {
                            let w = (e >> 1) as usize;
                            if g.nodes[w].alive && nvis.insert(w) {
                                nq.push_back((w, depth + 1));
                            }
                        }
                    }
                }
            }
        }
        comps.push(comp_bubs);
    }

    struct MsComp {
        bubs: Vec<usize>,
        mu_a: Vec<f64>,
        mu_b: Vec<f64>,
        n_diff: usize,
    }
    let mut ms_comps: Vec<MsComp> = Vec::new();
    let mut pe_comps: Vec<Vec<usize>> = Vec::new();

    for comp_bubs in comps.into_iter() {
        let diff_bubs: Vec<usize> = comp_bubs
            .iter()
            .copied()
            .filter(|&bi| m3.bubbles[bi].class == BubbleClass::StrainDiff)
            .collect();

        if ns >= 2 && diff_bubs.len() >= 2 {
            let seed_bi = *diff_bubs
                .iter()
                .max_by(|&&a, &&b| m3.bubbles[a].g_nb.partial_cmp(&m3.bubbles[b].g_nb).unwrap())
                .unwrap();
            let sb = &m3.bubbles[seed_bi];
            let e1 = node_eff(g, sb.v1 as usize, rl);
            let e2 = node_eff(g, sb.v2 as usize, rl);
            let mut mu_a: Vec<f64> = (0..ns).map(|s| m.prof[sb.v1 as usize][s] as f64 / e1).collect();
            let mut mu_b: Vec<f64> = (0..ns).map(|s| m.prof[sb.v2 as usize][s] as f64 / e2).collect();

            for _iter in 0..8 {
                let mut sum_a = vec![0.0f64; ns];
                let mut sum_b = vec![0.0f64; ns];
                let mut eff_a = 0.0f64;
                let mut eff_b = 0.0f64;
                for &bi in &comp_bubs {
                    let b = &m3.bubbles[bi];
                    let (v1, v2) = (b.v1 as usize, b.v2 as usize);
                    let d_ab = nb2_node_deviance(g, m, v1, &mu_a, rl, 0.03)
                        + nb2_node_deviance(g, m, v2, &mu_b, rl, 0.03);
                    let d_ba = nb2_node_deviance(g, m, v1, &mu_b, rl, 0.03)
                        + nb2_node_deviance(g, m, v2, &mu_a, rl, 0.03);
                    let (ua, ub) = if d_ab <= d_ba { (v1, v2) } else { (v2, v1) };
                    let ea = node_eff(g, ua, rl);
                    let eb = node_eff(g, ub, rl);
                    eff_a += ea;
                    eff_b += eb;
                    for s in 0..ns {
                        sum_a[s] += m.prof[ua][s] as f64;
                        sum_b[s] += m.prof[ub][s] as f64;
                    }
                }
                if eff_a > 1.0 && eff_b > 1.0 {
                    for s in 0..ns {
                        mu_a[s] = sum_a[s] / eff_a;
                        mu_b[s] = sum_b[s] / eff_b;
                    }
                }
            }
            let sa: f64 = mu_a.iter().sum();
            let sb_tot: f64 = mu_b.iter().sum();
            if sb_tot > sa {
                std::mem::swap(&mut mu_a, &mut mu_b);
            }
            let (cos_ab, lr_ab) = prof_cosine_and_ratio(&mu_a, &mu_b);
            if diff_bubs.len() >= 3 && (cos_ab <= 0.97 || lr_ab >= 0.45) {
                ms_comps.push(MsComp { bubs: comp_bubs, mu_a, mu_b, n_diff: diff_bubs.len() });
            } else {
                pe_comps.push(comp_bubs);
            }
        } else if comp_bubs.len() >= 2 {
            pe_comps.push(comp_bubs);
        }
    }

    // Merge multi-sample components with matching (mu_a, mu_b) into genome-wide strain-pair super-components!
    ms_comps.sort_by(|a, b| b.n_diff.cmp(&a.n_diff).then(b.bubs.len().cmp(&a.bubs.len())));
    let mut super_comps: Vec<MsComp> = Vec::new();
    for mc in ms_comps {
        let mut merged = false;
        for sc in &mut super_comps {
            let (ca1, ra1) = prof_cosine_and_ratio(&mc.mu_a, &sc.mu_a);
            let (cb1, rb1) = prof_cosine_and_ratio(&mc.mu_b, &sc.mu_b);
            let (ca2, ra2) = prof_cosine_and_ratio(&mc.mu_a, &sc.mu_b);
            let (cb2, rb2) = prof_cosine_and_ratio(&mc.mu_b, &sc.mu_a);
            let direct_ok = ca1 >= 0.94 && cb1 >= 0.94 && ra1 <= 0.45 && rb1 <= 0.45;
            let swap_ok = ca2 >= 0.94 && cb2 >= 0.94 && ra2 <= 0.45 && rb2 <= 0.45;
            if direct_ok || swap_ok {
                sc.bubs.extend_from_slice(&mc.bubs);
                sc.n_diff += mc.n_diff;
                merged = true;
                break;
            }
        }
        if !merged {
            super_comps.push(mc);
        }
    }

    // Absorb small PE-only / 1-diff-bubble components into matching genome-wide strain-pair super-components
    let mut remaining_pe: Vec<Vec<usize>> = Vec::new();
    for pb in pe_comps {
        let mut matched_sc: Option<usize> = None;
        if ns >= 2 && !super_comps.is_empty() {
            let mut best_dev = f64::INFINITY;
            for (si, sc) in super_comps.iter().enumerate() {
                let mut tot_d = 0.0f64;
                for &bi in &pb {
                    let b = &m3.bubbles[bi];
                    let (v1, v2) = (b.v1 as usize, b.v2 as usize);
                    let d_ab = nb2_node_deviance(g, m, v1, &sc.mu_a, rl, 0.04)
                        + nb2_node_deviance(g, m, v2, &sc.mu_b, rl, 0.04);
                    let d_ba = nb2_node_deviance(g, m, v1, &sc.mu_b, rl, 0.04)
                        + nb2_node_deviance(g, m, v2, &sc.mu_a, rl, 0.04);
                    tot_d += d_ab.min(d_ba);
                }
                let mean_d = tot_d / pb.len() as f64;
                if mean_d < best_dev {
                    best_dev = mean_d;
                    if mean_d <= 3.5 * (ns as f64) + 8.0 {
                        matched_sc = Some(si);
                    }
                }
            }
        }
        if let Some(si) = matched_sc {
            super_comps[si].bubs.extend_from_slice(&pb);
        } else {
            remaining_pe.push(pb);
        }
    }

    let n_ms_comps = super_comps.len();
    let mut n_pe_blocks = 0usize;

    for (cid, mut sc) in super_comps.into_iter().enumerate() {
        sc.bubs.sort_unstable();
        sc.bubs.dedup();
        let mut phase = vec![false; sc.bubs.len()];
        let mut margin = vec![0.0f64; sc.bubs.len()];
        for _iter in 0..6 {
            let mut sum_a = vec![0.0f64; ns];
            let mut sum_b = vec![0.0f64; ns];
            let mut eff_a = 0.0f64;
            let mut eff_b = 0.0f64;
            for (idx, &bi) in sc.bubs.iter().enumerate() {
                let b = &m3.bubbles[bi];
                let (v1, v2) = (b.v1 as usize, b.v2 as usize);
                let d_ab = nb2_node_deviance(g, m, v1, &sc.mu_a, rl, 0.03)
                    + nb2_node_deviance(g, m, v2, &sc.mu_b, rl, 0.03);
                let d_ba = nb2_node_deviance(g, m, v1, &sc.mu_b, rl, 0.03)
                    + nb2_node_deviance(g, m, v2, &sc.mu_a, rl, 0.03);
                phase[idx] = d_ba < d_ab;
                margin[idx] = (d_ab - d_ba).abs();
                let (ua, ub) = if !phase[idx] { (v1, v2) } else { (v2, v1) };
                let ea = node_eff(g, ua, rl);
                let eb = node_eff(g, ub, rl);
                eff_a += ea;
                eff_b += eb;
                for s in 0..ns {
                    sum_a[s] += m.prof[ua][s] as f64;
                    sum_b[s] += m.prof[ub][s] as f64;
                }
            }
            if eff_a > 1.0 && eff_b > 1.0 {
                for s in 0..ns {
                    sc.mu_a[s] = sum_a[s] / eff_a;
                    sc.mu_b[s] = sum_b[s] / eff_b;
                }
            }
        }

        // Refine low-margin bubbles using direct PE links to high-margin phased neighbor bubbles
        let mut arm_strain = vec![0i8; nn];
        for (idx, &bi) in sc.bubs.iter().enumerate() {
            if margin[idx] >= 2.0 {
                let b = &m3.bubbles[bi];
                let (ua, ub) = if !phase[idx] { (b.v1 as usize, b.v2 as usize) } else { (b.v2 as usize, b.v1 as usize) };
                arm_strain[ua] = 1;
                arm_strain[ub] = -1;
            }
        }
        for (idx, &bi) in sc.bubs.iter().enumerate() {
            if margin[idx] < 2.0 {
                let b = &m3.bubbles[bi];
                let mut score_same = 0.0f64;
                let mut score_flip = 0.0f64;
                for &au in &[(b.left_end >> 1) as usize, (b.right_end >> 1) as usize] {
                    for &nbi in &node_to_bubs[au] {
                        if nbi == bi { continue; }
                        let nb = &m3.bubbles[nbi];
                        for &(v_nb, s_nb) in &[(nb.v1, arm_strain[nb.v1 as usize]), (nb.v2, arm_strain[nb.v2 as usize])] {
                            if s_nb == 0 { continue; }
                            let l1 = pair_link_nodes(m, b.v1, v_nb) as f64;
                            let l2 = pair_link_nodes(m, b.v2, v_nb) as f64;
                            if s_nb > 0 {
                                score_same += l1;
                                score_flip += l2;
                            } else {
                                score_same += l2;
                                score_flip += l1;
                            }
                        }
                    }
                }
                if score_flip > score_same + 1.0 {
                    phase[idx] = true;
                } else if score_same > score_flip + 1.0 {
                    phase[idx] = false;
                }
            }
        }

        let mut owned_a = vec![false; nn];
        let mut owned_b = vec![false; nn];
        for (idx, &bi) in sc.bubs.iter().enumerate() {
            let b = &m3.bubbles[bi];
            let (ua, ub) = if !phase[idx] { (b.v1 as usize, b.v2 as usize) } else { (b.v2 as usize, b.v1 as usize) };
            owned_a[ua] = true;
            owned_b[ub] = true;
        }
        let cov_a: f64 = sc.mu_a.iter().sum::<f64>() * rl;
        let cov_b: f64 = sc.mu_b.iter().sum::<f64>() * rl;
        let tot_cov = cov_a + cov_b;

        if ns >= 2 {
            let mu_ab: Vec<f64> = sc.mu_a.iter().zip(sc.mu_b.iter()).map(|(a, b)| a + b).collect();
            let mut frontier: Vec<usize> = Vec::new();
            for &bi in &sc.bubs {
                let b = &m3.bubbles[bi];
                frontier.push((b.left_end >> 1) as usize);
                frontier.push((b.right_end >> 1) as usize);
            }
            frontier.sort_unstable();
            frontier.dedup();
            let mut visited_prop = vec![false; nn];
            for &u in &frontier { visited_prop[u] = true; }
            for _hop in 0..3 {
                let mut next_f = Vec::new();
                for &u in &frontier {
                    for side in 0..2 {
                        for &e in &g.adj[2 * u + side] {
                            let w = (e >> 1) as usize;
                            if !g.nodes[w].alive || visited_prop[w] || owned_a[w] || owned_b[w] || m3.is_shared_anchor[w] {
                                continue;
                            }
                            visited_prop[w] = true;
                            if g.adj[2 * w].len() >= 2 && g.adj[2 * w + 1].len() >= 2 {
                                continue;
                            }
                            let wd = node_read_depth(g, m, w, rl);
                            if wd > tot_cov * 1.45 {
                                continue;
                            }
                            let da = nb2_node_deviance(g, m, w, &sc.mu_a, rl, 0.04);
                            let db = nb2_node_deviance(g, m, w, &sc.mu_b, rl, 0.04);
                            let dab = nb2_node_deviance(g, m, w, &mu_ab, rl, 0.04);
                            let max_fit = 3.0 * (ns as f64) + 10.0;
                            if da + 6.0 < db && da + 6.0 < dab && da <= max_fit {
                                owned_a[w] = true;
                                next_f.push(w);
                            } else if db + 6.0 < da && db + 6.0 < dab && db <= max_fit {
                                owned_b[w] = true;
                                next_f.push(w);
                            } else if dab <= max_fit && dab + 4.0 < da.min(db) {
                                next_f.push(w);
                            }
                        }
                    }
                }
                frontier = next_f;
                if frontier.is_empty() { break; }
            }
        }

        let (ctgs_a, used_a) = walk_strain_or_bin(
            g, m, &m3.is_shared_anchor, &elinks, &owned_a, &owned_b, &sc.mu_a, tot_cov, rl, &format!("c{}A", cid), min_out,
        );
        let (ctgs_b, used_b) = walk_strain_or_bin(
            g, m, &m3.is_shared_anchor, &elinks, &owned_b, &owned_a, &sc.mu_b, tot_cov, rl, &format!("c{}B", cid), min_out,
        );
        for u in 0..nn {
            if used_a[u] || used_b[u] {
                global_used[u] = true;
            }
        }
        all_ctgs.extend(ctgs_a);
        all_ctgs.extend(ctgs_b);
    }

    // Mode B2: Single-sample / zero-differential PE-phased components (strict 3:1 PE phasing)
    for (pidx, comp_bubs) in remaining_pe.iter().enumerate() {
        let cid = n_ms_comps + pidx;
        let k_b = comp_bubs.len();
        let mut local_idx: HashMap<usize, usize> = HashMap::new();
        for (i, &bi) in comp_bubs.iter().enumerate() {
            local_idx.insert(bi, i);
        }
        let mut adj_p: Vec<Vec<(usize, bool, u32)>> = vec![Vec::new(); k_b];
        for (i, &bi) in comp_bubs.iter().enumerate() {
            let b1 = &m3.bubbles[bi];
            let mut cand_j: Vec<usize> = Vec::new();
            for &au in &[(b1.left_end >> 1) as usize, (b1.right_end >> 1) as usize] {
                for &nbi in &node_to_bubs[au] {
                    if let Some(&j) = local_idx.get(&nbi) {
                        if j > i {
                            cand_j.push(j);
                        }
                    }
                }
            }
            cand_j.sort_unstable();
            cand_j.dedup();
            for j in cand_j {
                let b2 = &m3.bubbles[comp_bubs[j]];
                let w_same = pair_link_nodes(m, b1.v1, b2.v1) + pair_link_nodes(m, b1.v2, b2.v2);
                let w_flip = pair_link_nodes(m, b1.v1, b2.v2) + pair_link_nodes(m, b1.v2, b2.v1);
                let (best, worst, flip) = if w_same >= w_flip {
                    (w_same, w_flip, false)
                } else {
                    (w_flip, w_same, true)
                };
                if best >= 2 && best >= 3 * worst.max(1) {
                    adj_p[i].push((j, flip, best));
                    adj_p[j].push((i, flip, best));
                }
            }
        }
        let mut color = vec![0i8; k_b];
        for s in 0..k_b {
            if color[s] != 0 || adj_p[s].is_empty() {
                continue;
            }
            let mut block = Vec::new();
            let mut q = VecDeque::new();
            color[s] = 1;
            q.push_back(s);
            let mut conflict = false;
            while let Some(x) = q.pop_front() {
                block.push(x);
                for &(y, flip, _) in &adj_p[x] {
                    let want = if flip { -color[x] } else { color[x] };
                    if color[y] == 0 {
                        color[y] = want;
                        q.push_back(y);
                    } else if color[y] != want {
                        conflict = true;
                    }
                }
            }
            if conflict || block.len() < 2 {
                continue;
            }
            n_pe_blocks += 1;
            let mut owned_a = vec![false; nn];
            let mut owned_b = vec![false; nn];
            let mut sum_a = vec![0.0f64; ns];
            let mut sum_b = vec![0.0f64; ns];
            let mut eff_a = 0.0f64;
            let mut eff_b = 0.0f64;
            for &idx in &block {
                let b = &m3.bubbles[comp_bubs[idx]];
                let (ua, ub) = if color[idx] > 0 { (b.v1 as usize, b.v2 as usize) } else { (b.v2 as usize, b.v1 as usize) };
                owned_a[ua] = true;
                owned_b[ub] = true;
                let ea = node_eff(g, ua, rl);
                let eb = node_eff(g, ub, rl);
                eff_a += ea;
                eff_b += eb;
                for s_i in 0..ns {
                    sum_a[s_i] += m.prof[ua][s_i] as f64;
                    sum_b[s_i] += m.prof[ub][s_i] as f64;
                }
            }
            let mu_a: Vec<f64> = sum_a.iter().map(|&v| v / eff_a.max(1.0)).collect();
            let mu_b: Vec<f64> = sum_b.iter().map(|&v| v / eff_b.max(1.0)).collect();
            let tot_cov = (mu_a.iter().sum::<f64>() + mu_b.iter().sum::<f64>()) * rl;
            let (ctgs_a, used_a) = walk_strain_or_bin(
                g, m, &m3.is_shared_anchor, &elinks, &owned_a, &owned_b, &mu_a, tot_cov, rl, &format!("p{}A", cid), min_out,
            );
            let (ctgs_b, used_b) = walk_strain_or_bin(
                g, m, &m3.is_shared_anchor, &elinks, &owned_b, &owned_a, &mu_b, tot_cov, rl, &format!("p{}B", cid), min_out,
            );
            for u in 0..nn {
                if used_a[u] || used_b[u] {
                    global_used[u] = true;
                }
            }
            all_ctgs.extend(ctgs_a);
            all_ctgs.extend(ctgs_b);
        }
    }

    eprintln!(
        "[m5-resolve] standalone: {} comps ({} multi-sample EM, {} PE-phased blocks) -> {} resolved strain contigs ({:.2} Mb)",
        n_ms_comps + remaining_pe.len(),
        n_ms_comps,
        n_pe_blocks,
        all_ctgs.len(),
        all_ctgs.iter().map(|c| c.seq.len()).sum::<usize>() as f64 / 1e6
    );
    (all_ctgs, global_used)
}


pub struct StrainPolishStats {
    pub cliques: usize,
    pub bins_polished: usize,
    pub placed: usize,
    pub subs: usize,
}

#[inline(always)]
fn mix64_pol(mut k: u64) -> u64 {
    k ^= k >> 30;
    k = k.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    k ^= k >> 27;
    k = k.wrapping_mul(0x94d0_49bb_1331_11eb);
    k ^ (k >> 31)
}

/// M5 Sample-Weighted Differential Strain SNP Polisher:
/// Recovers minor-strain SNPs that dropped out at k=119 (e.g. 8x minor strain where P(count<2)=49%)
/// and were baked as the major sister strain's allele into conserved shared-core contigs.
/// Automatically detects sister-strain cliques from `sf.bins` (>=5 shared unitigs with p>=0.25),
/// computes each sub-bin's expected shared-core read fraction w_b(s) = mu_b(s) / sum_{g in G} mu_g(s),
/// and uses a 4 MB L2 Bloom + unique 31-mer placement + per-sample packed AtomicU64 pileup +
/// binomial LRT (H_B / H_pure vs H_err / H_sister / H_ref) — 100% deterministic (1t == Nt)!
pub fn polish_strain_subbins(
    ctgs: &mut [ResolvedContig],
    g: &Graph,
    m: &Mapped,
    m3: &M3Result,
    sf: &SoftFlowData,
    reads: &Reads,
    rl: f64,
    ns: usize,
    threads: usize,
) -> StrainPolishStats {
    let mut st = StrainPolishStats { cliques: 0, bins_polished: 0, placed: 0, subs: 0 };
    if ns < 2 || ctgs.is_empty() || !sf.has_bins || reads.n() == 0 {
        return st;
    }
    let nn = g.nodes.len();

    let mut is_soft_shared = vec![false; nn];
    let mut pair_shared: HashMap<(i32, i32), usize> = HashMap::new();
    let mut all_bins: Vec<i32> = Vec::new();
    for (u, sb) in sf.bins.iter().enumerate() {
        let mut active: Vec<i32> = sb.probs.iter().filter(|&&(_, p)| p >= 0.25).map(|&(b, _)| b).filter(|&b| b >= 0).collect();
        active.sort_unstable();
        active.dedup();
        for &b in &active {
            all_bins.push(b);
        }
        if active.len() >= 2 {
            is_soft_shared[u] = true;
            for i in 0..active.len() {
                for j in i + 1..active.len() {
                    *pair_shared.entry((active[i], active[j])).or_insert(0) += 1;
                }
            }
        }
    }
    all_bins.sort_unstable();
    all_bins.dedup();
    if pair_shared.is_empty() {
        return st;
    }

    let mut adj_b: HashMap<i32, Vec<i32>> = HashMap::new();
    for (&(a, b), &cnt) in &pair_shared {
        if cnt >= 5 {
            adj_b.entry(a).or_default().push(b);
            adj_b.entry(b).or_default().push(a);
        }
    }
    for v in adj_b.values_mut() {
        v.sort_unstable();
    }
    let mut visited_b: HashSet<i32> = HashSet::new();
    let mut cliques: Vec<Vec<i32>> = Vec::new();
    for &b in &all_bins {
        if !adj_b.contains_key(&b) || visited_b.contains(&b) {
            continue;
        }
        let mut clq = Vec::new();
        let mut q = VecDeque::new();
        visited_b.insert(b);
        q.push_back(b);
        while let Some(x) = q.pop_front() {
            clq.push(x);
            if let Some(nbs) = adj_b.get(&x) {
                for &y in nbs {
                    if visited_b.insert(y) {
                        q.push_back(y);
                    }
                }
            }
        }
        if clq.len() >= 2 {
            clq.sort_unstable();
            cliques.push(clq);
        }
    }
    if cliques.is_empty() {
        return st;
    }
    st.cliques = cliques.len();

    let shared_mask: Vec<bool> = (0..nn).map(|u| m3.is_shared_anchor[u] || is_soft_shared[u]).collect();
    let mut mu_by_bin: HashMap<i32, Vec<f64>> = HashMap::new();
    for clq in &cliques {
        for &bid in clq {
            let mut prof_sum = vec![0.0f64; ns];
            let mut eff_sum = 0.0f64;
            for u in 0..nn {
                if !g.nodes[u].alive || shared_mask[u] {
                    continue;
                }
                let sb = &sf.bins[u];
                let p_b = sb.probs.iter().find(|&&(b, _)| b == bid).map(|&(_, p)| p).unwrap_or(0.0);
                if p_b >= 0.70 && (g.nodes[u].len() >= 300 || p_b >= 0.85) {
                    let e = node_eff(g, u, rl);
                    eff_sum += e;
                    for s in 0..ns {
                        prof_sum[s] += m.prof[u][s] as f64;
                    }
                }
            }
            if eff_sum > 1.0 {
                let mu: Vec<f64> = prof_sum.iter().map(|&v| v / eff_sum * rl).collect();
                mu_by_bin.insert(bid, mu);
            }
        }
    }

    const PK: usize = 31;
    const PSTEP: usize = 4;
    const MULTI: u64 = !0u64;
    const BLOOM_BITS: usize = 1 << 25;
    const BLOOM_MASK: usize = BLOOM_BITS - 1;
    let c31 = Kctx::new(PK);

    for clq in &cliques {
        let mut tot_mu = vec![0.0f64; ns];
        let mut valid_in_clq = 0usize;
        for &bid in clq {
            if let Some(mu) = mu_by_bin.get(&bid) {
                valid_in_clq += 1;
                for s in 0..ns {
                    tot_mu[s] += mu[s];
                }
            }
        }
        if valid_in_clq < 2 {
            continue;
        }

        let valid_bids: Vec<i32> = clq.iter().copied().filter(|bid| mu_by_bin.contains_key(bid)).collect();
        let k_clq = valid_bids.len();
        let w_all: Vec<Vec<f64>> = valid_bids
            .iter()
            .map(|bid| {
                let mu = &mu_by_bin[bid];
                (0..ns).map(|s| mu[s] / tot_mu[s].max(1e-6)).collect()
            })
            .collect();

        for (b_pos, &bid) in valid_bids.iter().enumerate() {
            let w_b: Vec<f64> = (0..ns).map(|s| w_all[b_pos][s].clamp(0.02, 0.98)).collect();
            let w_min = w_b.iter().copied().fold(f64::INFINITY, f64::min);
            let w_max = w_b.iter().copied().fold(0.0f64, f64::max);
            if w_max - w_min < 0.12 {
                continue;
            }
            // Build subset mixture profiles for exact K-strain subset LRT:
            // H_IN(b): non-empty proper subsets T containing b; H_OUT(b): non-empty proper subsets T not containing b.
            let mut in_ln: Vec<(Vec<f64>, Vec<f64>)> = Vec::new();
            let mut out_ln: Vec<(Vec<f64>, Vec<f64>)> = Vec::new();
            if k_clq <= 6 {
                let full_mask = (1usize << k_clq) - 1;
                for mask in 1..full_mask {
                    let mut l1 = Vec::with_capacity(ns);
                    let mut l0 = Vec::with_capacity(ns);
                    for s in 0..ns {
                        let mut sum_w = 0.0f64;
                        for g_idx in 0..k_clq {
                            if (mask >> g_idx) & 1 == 1 {
                                sum_w += w_all[g_idx][s];
                            }
                        }
                        let w = sum_w.clamp(0.02, 0.98);
                        l1.push(w.ln());
                        l0.push((1.0 - w).ln());
                    }
                    if (mask >> b_pos) & 1 == 1 {
                        in_ln.push((l1, l0));
                    } else {
                        out_ln.push((l1, l0));
                    }
                }
            } else {
                // Fallback for K > 6: singleton {b}, complements all\{g} for g!=b (in H_IN),
                // and singletons {g} + complement all\{b} (in H_OUT).
                let lb1: Vec<f64> = w_b.iter().map(|&w| w.ln()).collect();
                let lb0: Vec<f64> = w_b.iter().map(|&w| (1.0 - w).ln()).collect();
                in_ln.push((lb1.clone(), lb0.clone()));
                out_ln.push((lb0, lb1));
                for g_idx in 0..k_clq {
                    if g_idx == b_pos { continue; }
                    let wg: Vec<f64> = (0..ns).map(|s| w_all[g_idx][s].clamp(0.02, 0.98)).collect();
                    let lg1: Vec<f64> = wg.iter().map(|&w| w.ln()).collect();
                    let lg0: Vec<f64> = wg.iter().map(|&w| (1.0 - w).ln()).collect();
                    out_ln.push((lg1.clone(), lg0.clone()));
                    in_ln.push((lg0, lg1));
                }
            }

            let tag = format!("bin{}", bid);
            let cidxs: Vec<usize> = (0..ctgs.len()).filter(|&i| ctgs[i].bin_tag == tag).collect();
            if cidxs.is_empty() {
                continue;
            }
            st.bins_polished += 1;

            const OV_FLAG: u64 = 1u64 << 63;
            const MAX_KMER_HITS: usize = 4;
            let mut idx: HashMap<u64, u64> = HashMap::new();
            let mut ov_hits: Vec<Vec<u64>> = Vec::new();
            let mut bloom = vec![0u64; BLOOM_BITS >> 6];
            for (li, &ci) in cidxs.iter().enumerate() {
                let seq = &ctgs[ci].seq;
                for_kmers::<1, _>(seq, &c31, |p, x| {
                    if p % PSTEP != 0 {
                        return;
                    }
                    let (key, o) = x.canon();
                    let kv = key.0[0];
                    let val = ((li as u64) << 33) | ((p as u64) << 1) | o as u64;
                    match idx.entry(kv) {
                        std::collections::hash_map::Entry::Vacant(e) => {
                            e.insert(val);
                        }
                        std::collections::hash_map::Entry::Occupied(mut e) => {
                            let cur = *e.get();
                            if cur == MULTI {
                                // Already high-copy repeat
                            } else if cur & OV_FLAG == 0 {
                                let oid = ov_hits.len() as u64;
                                ov_hits.push(vec![cur, val]);
                                e.insert(OV_FLAG | oid);
                            } else {
                                let oid = (cur & !OV_FLAG) as usize;
                                if ov_hits[oid].len() < MAX_KMER_HITS {
                                    ov_hits[oid].push(val);
                                } else {
                                    ov_hits[oid].clear();
                                    e.insert(MULTI);
                                }
                            }
                        }
                    }
                    let h = mix64_pol(kv);
                    let b1 = (h as usize) & BLOOM_MASK;
                    let b2 = ((h >> 32) as usize) & BLOOM_MASK;
                    bloom[b1 >> 6] |= 1u64 << (b1 & 63);
                    bloom[b2 >> 6] |= 1u64 << (b2 & 63);
                });
            }

            let mut offs = vec![0usize; cidxs.len() + 1];
            for (li, &ci) in cidxs.iter().enumerate() {
                offs[li + 1] = offs[li] + ctgs[ci].seq.len();
            }
            let tot_bp = offs[cidxs.len()];
            let votes: Vec<AtomicU64> = (0..tot_bp * ns).map(|_| AtomicU64::new(0)).collect();

            let n_reads = reads.n();
            let placed_b: usize = par_fold(n_reads, 4096, threads, || 0usize, |pl, a, b_end| {
                let mut hits: Vec<(u32, i64, u8)> = Vec::new();
                let mut per_ctg: Vec<(u32, usize, i64, u8)> = Vec::new();
                let mut rb: Vec<u8> = Vec::new();
                let mut rc_buf: Vec<u8> = Vec::new();
                for r in a..b_end {
                    let s_idx = reads.pair_sample[r >> 1] as usize;
                    if s_idx >= ns {
                        continue;
                    }
                    reads.get_into(r, &mut rb);
                    let s: &[u8] = &rb;
                    hits.clear();
                    for_kmers::<1, _>(s, &c31, |p, x| {
                        let (key, o) = x.canon();
                        let kv = key.0[0];
                        let h = mix64_pol(kv);
                        let b1 = (h as usize) & BLOOM_MASK;
                        if (bloom[b1 >> 6] >> (b1 & 63)) & 1 == 0 {
                            return;
                        }
                        let b2 = ((h >> 32) as usize) & BLOOM_MASK;
                        if (bloom[b2 >> 6] >> (b2 & 63)) & 1 == 0 {
                            return;
                        }
                        if let Some(&v) = idx.get(&kv) {
                            if v == MULTI {
                                return;
                            }
                            if v & OV_FLAG == 0 {
                                let li = (v >> 33) as u32;
                                let cp = ((v >> 1) & 0xffff_ffff) as i64;
                                let oc = (v & 1) as u8;
                                let fwd = o == oc;
                                let diag = if fwd { cp - p as i64 } else { cp + (p + PK) as i64 };
                                hits.push((li, diag, fwd as u8));
                            } else {
                                let oid = (v & !OV_FLAG) as usize;
                                for &vv in &ov_hits[oid] {
                                    let li = (vv >> 33) as u32;
                                    let cp = ((vv >> 1) & 0xffff_ffff) as i64;
                                    let oc = (vv & 1) as u8;
                                    let fwd = o == oc;
                                    let diag = if fwd { cp - p as i64 } else { cp + (p + PK) as i64 };
                                    hits.push((li, diag, fwd as u8));
                                }
                            }
                        }
                    });
                    if hits.is_empty() {
                        continue;
                    }
                    hits.sort_unstable();
                    // Keep best diagonal per target contig so overlapping contigs in the same bin
                    // (e.g. k-1 junction ends or short bubble fragments) never starve each other.
                    per_ctg.clear();
                    let mut i = 0usize;
                    while i < hits.len() {
                        let cur_li = hits[i].0;
                        let (mut best_c, mut best_d, mut best_f) = (0usize, 0i64, 0u8);
                        while i < hits.len() && hits[i].0 == cur_li {
                            let mut j = i;
                            while j < hits.len() && hits[j] == hits[i] {
                                j += 1;
                            }
                            if j - i > best_c {
                                best_c = j - i;
                                best_d = hits[i].1;
                                best_f = hits[i].2;
                            }
                            i = j;
                        }
                        per_ctg.push((cur_li, best_c, best_d, best_f));
                    }
                    // Keep top hits (at least 1 contig; secondary contigs must have >=2 seed hits)
                    let max_c = per_ctg.iter().map(|x| x.1).max().unwrap_or(0);
                    let mut rc_ready = false;
                    let mut voted_any = false;
                    for &(li, cnt_h, diag, fwd) in &per_ctg {
                        if cnt_h < max_c && cnt_h < 2 {
                            continue;
                        }
                        let ctg_seq = &ctgs[cidxs[li as usize]].seq;
                        let rs: &[u8] = if fwd == 1 {
                            s
                        } else {
                            if !rc_ready {
                                rc_buf = rc_codes(s);
                                rc_ready = true;
                            }
                            &rc_buf
                        };
                        let start = if fwd == 1 { diag } else { diag - s.len() as i64 };
                        let rlen = rs.len();
                        let mut mm_pref = vec![0u16; rlen + 1];
                        let (mut mm, mut ov) = (0usize, 0usize);
                        for (q, &base_b) in rs.iter().enumerate() {
                            let cpos = start + q as i64;
                            let mut is_mm = 0u16;
                            if cpos >= 0 && cpos < ctg_seq.len() as i64 && base_b <= 3 {
                                ov += 1;
                                if ctg_seq[cpos as usize] != base_b {
                                    mm += 1;
                                    is_mm = 1;
                                }
                            }
                            mm_pref[q + 1] = mm_pref[q] + is_mm;
                        }
                        if ov < 40 || mm * 100 > ov * 8 {
                            continue;
                        }
                        voted_any = true;
                        let base_off = offs[li as usize] as i64;
                        for (q, &base_b) in rs.iter().enumerate() {
                            let cpos = start + q as i64;
                            if cpos < 0 || cpos >= ctg_seq.len() as i64 || base_b > 3 {
                                continue;
                            }
                            // Mask ungapped indel-shifted tails (>=4 mismatches in a 13bp window)
                            let w_lo = q.saturating_sub(6);
                            let w_hi = (q + 7).min(rlen);
                            if mm_pref[w_hi] - mm_pref[w_lo] >= 4 {
                                continue;
                            }
                            let cell = &votes[((base_off + cpos) as usize) * ns + s_idx];
                            let cur = cell.load(Relaxed);
                            if (cur >> (16 * base_b as u64)) & 0xffff < 0xfff0 {
                                cell.fetch_add(1u64 << (16 * base_b as u64), Relaxed);
                            }
                        }
                    }
                    if voted_any {
                        *pl += 1;
                    }
                }
            })
            .into_iter()
            .sum();
            st.placed += placed_b;

            let max_sc_depth: f64 = (tot_mu.iter().sum::<f64>() * 1.75).max(20.0);
            let ln_err_k = 0.005f64.ln();
            let ln_err_nk = 0.995f64.ln();
            let ln_pure_k = 0.98f64.ln();
            let ln_pure_nk = 0.02f64.ln();

            for (li, &ci) in cidxs.iter().enumerate() {
                let seq = &mut ctgs[ci].seq;
                let base_off = offs[li];
                for p in 0..seq.len() {
                    let ri = seq[p] as usize;
                    if ri >= 4 {
                        continue;
                    }
                    let mut cnt = [[0u32; 4]; 64];
                    let ns_eff = ns.min(64);
                    let mut n_s = [0u32; 64];
                    let mut tot_n = 0u32;
                    for s in 0..ns_eff {
                        let v = votes[(base_off + p) * ns + s].load(Relaxed);
                        let c0 = (v & 0xffff) as u32;
                        let c1 = ((v >> 16) & 0xffff) as u32;
                        let c2 = ((v >> 32) & 0xffff) as u32;
                        let c3 = ((v >> 48) & 0xffff) as u32;
                        cnt[s] = [c0, c1, c2, c3];
                        let nt = c0 + c1 + c2 + c3;
                        n_s[s] = nt;
                        tot_n += nt;
                    }
                    if tot_n < 4 || (tot_n as f64) > max_sc_depth {
                        continue;
                    }
                    // Best log-likelihood that the current reference base ri belongs to a subset containing bin b
                    let mut ll_ref_pure = 0.0f64;
                    for s in 0..ns_eff {
                        let n = n_s[s] as f64;
                        if n == 0.0 { continue; }
                        let k = cnt[s][ri] as f64;
                        ll_ref_pure += k * ln_pure_k + (n - k) * ln_pure_nk;
                    }
                    let mut ref_score_b = ll_ref_pure;
                    for (l1, l0) in &in_ln {
                        let mut ll = 0.0f64;
                        for s in 0..ns_eff {
                            let n = n_s[s] as f64;
                            if n == 0.0 { continue; }
                            let k = cnt[s][ri] as f64;
                            ll += k * l1[s] + (n - k) * l0[s];
                        }
                        if ll > ref_score_b {
                            ref_score_b = ll;
                        }
                    }

                    let mut best_x = None;
                    let mut best_dll = 0.0f64;
                    for x in 0..4 {
                        if x == ri {
                            continue;
                        }
                        let mut tot_k = 0u32;
                        for s in 0..ns_eff {
                            tot_k += cnt[s][x];
                        }
                        if tot_k < 2 {
                            continue;
                        }
                        let mut ll_err = 0.0f64;
                        let mut ll_pure = 0.0f64;
                        for s in 0..ns_eff {
                            let n = n_s[s] as f64;
                            if n == 0.0 { continue; }
                            let k = cnt[s][x] as f64;
                            ll_err += k * ln_err_k + (n - k) * ln_err_nk;
                            ll_pure += k * ln_pure_k + (n - k) * ln_pure_nk;
                        }
                        let mut ll_in = f64::NEG_INFINITY;
                        for (l1, l0) in &in_ln {
                            let mut ll = 0.0f64;
                            for s in 0..ns_eff {
                                let n = n_s[s] as f64;
                                if n == 0.0 { continue; }
                                let k = cnt[s][x] as f64;
                                ll += k * l1[s] + (n - k) * l0[s];
                            }
                            if ll > ll_in {
                                ll_in = ll;
                            }
                        }
                        let mut ll_out = f64::NEG_INFINITY;
                        for (l1, l0) in &out_ln {
                            let mut ll = 0.0f64;
                            for s in 0..ns_eff {
                                let n = n_s[s] as f64;
                                if n == 0.0 { continue; }
                                let k = cnt[s][x] as f64;
                                ll += k * l1[s] + (n - k) * l0[s];
                            }
                            if ll > ll_out {
                                ll_out = ll;
                            }
                        }
                        // Either (a) differential shared-core SNP matching a subset T containing b strictly better than
                        // all sister-only subsets H_OUT(b), sequencing error H_err, AND current reference base,
                        // or (b) clean pure-B consensus error (>80% alt across all samples).
                        let diff_ok = ll_in > ll_err + 5.0
                            && ll_in > ll_out + 3.0
                            && ll_in > ref_score_b + 3.0
                            && tot_k >= 2;
                        let pure_ok = ll_pure > ll_err + 8.0
                            && ll_pure > ref_score_b + 6.0
                            && tot_k * 5 >= tot_n * 4
                            && tot_k >= 3;
                        if diff_ok || pure_ok {
                            let score_b = if diff_ok { ll_in } else { ll_pure };
                            let dll = score_b - ll_err.max(ll_out);
                            if dll > best_dll {
                                best_dll = dll;
                                best_x = Some(x as u8);
                            }
                        }
                    }
                    if let Some(bx) = best_x {
                        seq[p] = bx;
                        st.subs += 1;
                    }
                }
            }
        }
    }

    st
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_nb2_bubble_lrt_separates_strain_from_diploid_and_error() {
        let p_a = [48.0f32, 120.0, 40.0, 40.0];
        let p_b = [44.0f32, 10.0, 10.0, 16.0];
        let (g_diff, act) = bubble_nb2_g_stat(&p_a, &p_b, 0.005);
        let crit = chi2_crit_1e4(act - 1);
        assert!(g_diff > crit, "differential strain must exceed crit: g={} crit={}", g_diff, crit);

        let d_a = [40.0f32, 80.0, 30.0, 60.0];
        let d_b = [42.0f32, 78.0, 32.0, 58.0];
        let (g_dip, act2) = bubble_nb2_g_stat(&d_a, &d_b, 0.005);
        assert!(g_dip < 1.0 && g_dip < chi2_crit_1e4(act2 - 1), "constant 50/50 diploid must NOT trigger StrainDiff: g={}", g_dip);

        let e_a = [100.0f32, 200.0, 80.0, 120.0];
        let e_b = [3.0f32, 6.0, 2.0, 4.0];
        let (g_err, act3) = bubble_nb2_g_stat(&e_a, &e_b, 0.005);
        assert!(g_err < 1.0 && g_err < chi2_crit_1e4(act3 - 1), "constant 3% error must NOT trigger StrainDiff: g={}", g_err);
    }

    fn make_seq(seed: u64, len: usize) -> Vec<u8> {
        let mut x = seed ^ 0x9e37_79b9_7f4a_7c15;
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            out.push((x & 3) as u8);
        }
        out
    }

    /// Build a deterministic synthetic 4-sample 2-strain de Bruijn bubble chain:
    ///   u0(anchor0) -> {u1(A1), u2(B1)} -> u3(anchor1) -> {u4(A2), u5(B2)} -> u6(anchor2) -> {u7(A3), u8(B3)} -> u9(anchor3)
    /// Plus a sequencing-error weak arm u10 in parallel with u1 (Wait: put error bubble u10/u11 on a side anchor u12 -> u13)
    /// so we verify: (1) M3 classifies all 3 strain bubbles as StrainDiff, (2) M5 standalone EM resolves BOTH
    /// haplotypes A and B cleanly across shared anchors u0,u3,u6,u9, (3) Mode A resolve_per_bin_soft resolves BOTH bins
    /// cleanly even when only non-arm anchors / seed nodes carry soft-bin posteriors!
    fn build_synthetic_strain_graph() -> (Graph, Mapped, Vec<u8>, Vec<u8>) {
        use crate::graph::Node;
        let k = 21usize;
        let km1 = k - 1;
        // Generate anchor sequences (len 400 each) and 2-strain SNP-differing arms (len 200 each)
        let a0 = make_seq(101, 400);
        let a1 = make_seq(102, 400);
        let a2 = make_seq(103, 400);
        let a3 = make_seq(104, 400);

        let make_arm = |left: &[u8], right: &[u8], seed: u64| -> Vec<u8> {
            let mut s = left[left.len() - km1..].to_vec();
            s.extend_from_slice(&make_seq(seed, 160));
            s.extend_from_slice(&right[..km1]);
            s
        };
        let v1_a = make_arm(&a0, &a1, 201);
        let v1_b = make_arm(&a0, &a1, 301);
        let v2_a = make_arm(&a1, &a2, 202);
        let v2_b = make_arm(&a1, &a2, 302);
        let v3_a = make_arm(&a2, &a3, 203);
        let v3_b = make_arm(&a2, &a3, 303);

        // Expected full sequences for strain A and strain B
        let concat_path = |parts: &[&[u8]]| -> Vec<u8> {
            let mut res = parts[0].to_vec();
            for p in &parts[1..] {
                res.extend_from_slice(&p[km1..]);
            }
            res
        };
        let exp_a = concat_path(&[&a0, &v1_a, &a1, &v2_a, &a2, &v3_a, &a3]);
        let exp_b = concat_path(&[&a0, &v1_b, &a1, &v2_b, &a2, &v3_b, &a3]);

        // Nodes: 0:a0, 1:v1_a, 2:v1_b, 3:a1, 4:v2_a, 5:v2_b, 6:a2, 7:v3_a, 8:v3_b, 9:a3
        let seqs = vec![a0, v1_a, v1_b, a1, v2_a, v2_b, a2, v3_a, v3_b, a3];
        let mut nodes = Vec::new();
        for (i, s) in seqs.into_iter().enumerate() {
            let nk = (s.len() - k + 1) as u32;
            let cov = if matches!(i, 0 | 3 | 6 | 9) { 10.0 } else { 5.0 };
            nodes.push(Node { seq: s, sum: cov * nk as f64, nk, alive: true, prof: Vec::new() });
        }
        let nn = nodes.len();
        let mut adj: Vec<Vec<u32>> = vec![Vec::new(); 2 * nn];
        let mut add_edge = |u: usize, v: usize| {
            // u+ (end 2u+1) -> v+ (entry end 2v)
            adj[2 * u + 1].push((2 * v) as u32);
            adj[2 * v].push((2 * u + 1) as u32);
        };
        add_edge(0, 1); add_edge(0, 2); add_edge(1, 3); add_edge(2, 3);
        add_edge(3, 4); add_edge(3, 5); add_edge(4, 6); add_edge(5, 6);
        add_edge(6, 7); add_edge(6, 8); add_edge(7, 9); add_edge(8, 9);

        let g = Graph { k, nodes, adj, uloc: Vec::new(), unk: Vec::new() };
        // 4-sample read profiles: Strain A = [10, 40, 12, 10]x, Strain B = [25, 4, 5, 18]x
        let depth_a = [10.0f64, 40.0, 12.0, 10.0];
        let depth_b = [25.0f64, 4.0, 5.0, 18.0];
        let rl = 150.0f64;
        let mut prof: Vec<Vec<f32>> = vec![vec![0.0; 4]; nn];
        for u in 0..nn {
            let e = node_eff(&g, u, rl);
            for s in 0..4 {
                let d = match u {
                    0 | 3 | 6 | 9 => depth_a[s] + depth_b[s],
                    1 | 4 | 7 => depth_a[s],
                    2 | 5 | 8 => depth_b[s],
                    _ => 0.0,
                };
                prof[u][s] = (d * e / rl) as f32;
            }
        }
        let m = Mapped {
            prof,
            links: HashMap::new(),
            sample_links: vec![HashMap::new(); 4],
            bp_prof: Vec::new(),
        };
        (g, m, exp_a, exp_b)
    }

    #[test]
    fn test_m3_and_m5_standalone_resolves_both_haplotypes() {
        let (mut g, m, exp_a, exp_b) = build_synthetic_strain_graph();
        let m3 = classify_bubbles_lrt(&mut g, &m, None, true);
        assert_eq!(m3.bubbles.len(), 3, "must detect all 3 strain bubbles");
        assert_eq!(m3.n_diff, 3, "all 3 bubbles must classify as StrainDiff");
        assert_eq!(m3.n_collapsed, 0, "zero real strain bubbles collapsed");
        assert!(m3.is_shared_anchor[0] && m3.is_shared_anchor[3] && m3.is_shared_anchor[6] && m3.is_shared_anchor[9]);

        let (ctgs, used) = resolve_strain_components_standalone(&g, &m, &m3, 150.0, 4, 200);
        assert_eq!(ctgs.len(), 2, "must emit exactly 2 complete haplotype contigs");
        let seqs: Vec<&Vec<u8>> = ctgs.iter().map(|c| &c.seq).collect();
        let rc = |s: &[u8]| -> Vec<u8> { s.iter().rev().map(|&b| b ^ 3).collect() };
        let has_a = seqs.iter().any(|s| **s == exp_a || **s == rc(&exp_a));
        let has_b = seqs.iter().any(|s| **s == exp_b || **s == rc(&exp_b));
        assert!(has_a && has_b, "resolved contigs must match BOTH exact haplotypes A and B across all 4 shared anchors!");
        assert!(used.iter().all(|&u| u), "all 10 nodes accounted for");
    }

    #[test]
    fn test_m5_resolve_per_bin_soft_uses_m3_synergy() {
        use crate::softflow::{SoftBin, SoftFlowData};
        let (mut g, m, exp_a, exp_b) = build_synthetic_strain_graph();
        let m3 = classify_bubbles_lrt(&mut g, &m, None, true);
        let nn = g.nodes.len();
        // Simulate M2 soft_bins where ONLY one seed arm per bin is labeled (arms 4,5,7,8 are unbinned!),
        // verifying that M3+M5 synergy assigns all remaining bubble arms via pure non-shared bin mu_rate!
        let mut bins = vec![SoftBin { primary_bin: -1, posterior: 0.0, probs: Vec::new(), copy_est: Vec::new() }; nn];
        bins[1] = SoftBin { primary_bin: 0, posterior: 0.95, probs: vec![(0, 0.95)], copy_est: Vec::new() };
        bins[2] = SoftBin { primary_bin: 1, posterior: 0.95, probs: vec![(1, 0.95)], copy_est: Vec::new() };
        for &anc in &[0usize, 3, 6, 9] {
            bins[anc] = SoftBin { primary_bin: 0, posterior: 0.50, probs: vec![(0, 0.50), (1, 0.50)], copy_est: Vec::new() };
        }
        let sf = SoftFlowData { dim: 0, emb: Vec::new(), bins, has_emb: false, has_bins: true };
        let (ctgs, _) = resolve_per_bin_soft(&g, &m, &m3, &sf, 150.0, 4, 200);
        assert_eq!(ctgs.len(), 2, "must emit 1 complete haplotype per soft bin");
        let rc = |s: &[u8]| -> Vec<u8> { s.iter().rev().map(|&b| b ^ 3).collect() };
        let has_a = ctgs.iter().any(|c| c.bin_tag == "bin0" && (c.seq == exp_a || c.seq == rc(&exp_a)));
        let has_b = ctgs.iter().any(|c| c.bin_tag == "bin1" && (c.seq == exp_b || c.seq == rc(&exp_b)));
        assert!(has_a && has_b, "bin0 and bin1 must each resolve their exact full haplotype through shared anchors!");
    }

    #[test]
    fn test_m5_resolve_per_bin_soft_shared_core_and_sister_exclusion() {
        use crate::softflow::{SoftBin, SoftFlowData};
        let (mut g, m, exp_a, exp_b) = build_synthetic_strain_graph();
        let m3 = classify_bubbles_lrt(&mut g, &m, None, true);
        let nn = g.nodes.len();
        // Exact v3_model sub-bin contract: shared conserved core carries 0:0.50,1:0.50;
        // exclusive bubble arms carry 0:0.99 or 1:0.99 (including <300 bp arms).
        let mut bins = vec![SoftBin { primary_bin: -1, posterior: 0.0, probs: Vec::new(), copy_est: Vec::new() }; nn];
        for &anc in &[0usize, 3, 6, 9] {
            bins[anc] = SoftBin { primary_bin: 0, posterior: 0.50, probs: vec![(0, 0.50), (1, 0.50)], copy_est: Vec::new() };
        }
        for &u in &[1usize, 4, 7] {
            bins[u] = SoftBin { primary_bin: 0, posterior: 0.99, probs: vec![(0, 0.99)], copy_est: Vec::new() };
        }
        for &u in &[2usize, 5, 8] {
            bins[u] = SoftBin { primary_bin: 1, posterior: 0.99, probs: vec![(1, 0.99)], copy_est: Vec::new() };
        }
        let sf = SoftFlowData { dim: 0, emb: Vec::new(), bins, has_emb: false, has_bins: true };
        let (ctgs, _) = resolve_per_bin_soft(&g, &m, &m3, &sf, 150.0, 4, 200);
        assert_eq!(ctgs.len(), 2, "must emit exactly 2 pure sister sub-bins");
        let rc = |s: &[u8]| -> Vec<u8> { s.iter().rev().map(|&b| b ^ 3).collect() };
        let has_a = ctgs.iter().any(|c| c.bin_tag == "bin0" && (c.seq == exp_a || c.seq == rc(&exp_a)));
        let has_b = ctgs.iter().any(|c| c.bin_tag == "bin1" && (c.seq == exp_b || c.seq == rc(&exp_b)));
        assert!(has_a && has_b, "both sister sub-bins must walk shared 0.50/0.50 core without crossing into sister 0.99 arms!");
    }

    #[test]
    fn test_m5_circular_cycle_closure_no_concatemer_and_c389_trim() {
        use crate::graph::Node;
        use crate::softflow::{SoftBin, SoftFlowData};
        let k = 21usize;
        let km1 = k - 1;
        // 3-node circular replicon (5,400 bp post-trim, non-cook2024 length): n0 -> n1 -> n2 -> n0
        // (plus a minor alternate branch n3 between n0 and n2).
        // Expected: loop 1 closes n0 -> n1 -> n2 -> n0 cleanly (NO loop 2 concatemer wrap through n3!),
        // marks circular=true (>=2 kb + closing GFA edge), and trims exact (k-1)=20 bp overlap (#C389)!
        let base = make_seq(777, 5400);
        let mut cyc = base.clone();
        cyc.extend_from_slice(&base[..km1]);
        let s0 = cyc[0..1820].to_vec();
        let s1 = cyc[1800..3620].to_vec();
        let s2 = cyc[3600..5420].to_vec(); // ends with base[..20] == s0[..20]!
        let mut s3 = s0[s0.len() - km1..].to_vec();
        s3.extend_from_slice(&make_seq(888, 1780));
        s3.extend_from_slice(&s2[..km1]);
        let seqs = vec![s0, s1, s2, s3];
        let mut nodes = Vec::new();
        for (i, s) in seqs.into_iter().enumerate() {
            let nk = (s.len() - k + 1) as u32;
            let cov = if i == 3 { 5.0 } else { 50.0 };
            nodes.push(Node { seq: s, sum: cov * nk as f64, nk, alive: true, prof: Vec::new() });
        }
        let mut adj: Vec<Vec<u32>> = vec![Vec::new(); 8];
        let mut add = |u: usize, v: usize| {
            adj[2 * u + 1].push((2 * v) as u32);
            adj[2 * v].push((2 * u + 1) as u32);
        };
        add(0, 1); add(1, 2); add(2, 0);
        add(0, 3); add(3, 2);
        let mut g = Graph { k, nodes, adj, uloc: Vec::new(), unk: Vec::new() };
        let prof = vec![vec![600.0f32], vec![600.0], vec![600.0], vec![20.0]];
        let m = Mapped { prof, links: HashMap::new(), sample_links: vec![HashMap::new()], bp_prof: Vec::new() };
        let m3 = classify_bubbles_lrt(&mut g, &m, None, true);
        let mut bins = vec![SoftBin { primary_bin: 0, posterior: 0.99, probs: vec![(0, 0.99)], copy_est: Vec::new() }; 4];
        bins[3] = SoftBin { primary_bin: -1, posterior: 0.0, probs: Vec::new(), copy_est: Vec::new() };
        let sf = SoftFlowData { dim: 0, emb: Vec::new(), bins, has_emb: false, has_bins: true };
        let (ctgs, _) = resolve_per_bin_soft(&g, &m, &m3, &sf, 150.0, 1, 200);
        assert_eq!(ctgs.len(), 1, "circular replicon must emit exactly 1 contig (no concatemer)");
        assert!(ctgs[0].circular, "closed >=2kb cycle with GFA edge must be marked circular=true");
        assert_eq!(ctgs[0].seq.len(), 5400, "exact (k-1)=20 bp circularizing overlap must be trimmed (#C389)!");
        assert_ne!(&ctgs[0].seq[..km1], &ctgs[0].seq[ctgs[0].seq.len() - km1..], "no fake (k-1) DTR remaining");
    }

    #[test]
    fn test_m5_circular_rejects_short_cycles_tandem_repeats_and_missing_gfa_edge() {
        use crate::graph::Node;
        use crate::softflow::{SoftBin, SoftFlowData};
        let k = 21usize;
        let km1 = k - 1;

        // Case 1: Short 1,200bp (<2kb) 3-node cycle with closing GFA edge -> MUST NOT be marked circular!
        {
            let base = make_seq(901, 1200);
            let mut cyc = base.clone();
            cyc.extend_from_slice(&base[..km1]);
            let nodes: Vec<Node> = [cyc[0..420].to_vec(), cyc[400..820].to_vec(), cyc[800..1220].to_vec()]
                .into_iter()
                .map(|s| {
                    let nk = (s.len() - km1) as u32;
                    Node { seq: s, sum: 30.0 * nk as f64, nk, alive: true, prof: Vec::new() }
                })
                .collect();
            let mut adj = vec![Vec::new(); 6];
            for (u, v) in [(0usize, 1usize), (1, 2), (2, 0)] {
                adj[2 * u + 1].push((2 * v) as u32);
                adj[2 * v].push((2 * u + 1) as u32);
            }
            let mut g = Graph { k, nodes, adj, uloc: Vec::new(), unk: Vec::new() };
            let m = Mapped { prof: vec![vec![80.0]; 3], links: HashMap::new(), sample_links: vec![HashMap::new()], bp_prof: Vec::new() };
            let m3 = classify_bubbles_lrt(&mut g, &m, None, true);
            let sf = SoftFlowData {
                dim: 0, emb: Vec::new(),
                bins: vec![SoftBin { primary_bin: 0, posterior: 0.99, probs: vec![(0, 0.99)], copy_est: Vec::new() }; 3],
                has_emb: false, has_bins: true,
            };
            let (ctgs, _) = resolve_per_bin_soft(&g, &m, &m3, &sf, 150.0, 1, 200);
            assert!(!ctgs.is_empty());
            assert!(ctgs.iter().all(|c| !c.circular), "<2kb cycle must NEVER be marked circular!");
        }

        // Case 2: 3,200 bp linear contig with head==tail (k-1) match but NO closing GFA edge -> NOT circular or trimmed!
        {
            let base = make_seq(902, 3200);
            let mut s0 = base.clone();
            s0.extend_from_slice(&base[..km1]);
            let orig_len = s0.len();
            let nk = (s0.len() - km1) as u32;
            let nodes = vec![Node { seq: s0, sum: 30.0 * nk as f64, nk, alive: true, prof: Vec::new() }];
            let adj = vec![Vec::new(); 2]; // NO closing GFA edge!
            let mut g = Graph { k, nodes, adj, uloc: Vec::new(), unk: Vec::new() };
            let m = Mapped { prof: vec![vec![650.0]], links: HashMap::new(), sample_links: vec![HashMap::new()], bp_prof: Vec::new() };
            let m3 = classify_bubbles_lrt(&mut g, &m, None, true);
            let sf = SoftFlowData {
                dim: 0, emb: Vec::new(),
                bins: vec![SoftBin { primary_bin: 0, posterior: 0.99, probs: vec![(0, 0.99)], copy_est: Vec::new() }],
                has_emb: false, has_bins: true,
            };
            let (ctgs, _) = resolve_per_bin_soft(&g, &m, &m3, &sf, 150.0, 1, 200);
            assert_eq!(ctgs.len(), 1);
            assert!(!ctgs[0].circular, "head==tail without closing GFA edge must NOT be marked circular!");
            assert_eq!(ctgs[0].seq.len(), orig_len, "linear contig must NOT be trimmed!");
        }

        // Case 3: Single-unitig 3,200 bp non-repeat plasmid WITH self-loop closes cleanly,
        // while a 3x high-depth tandem-repeat self-loop (2,500 bp) in a 30x bin is NOT marked circular!
        {
            let b0 = make_seq(903, 3200);
            let mut s_circ = b0.clone();
            s_circ.extend_from_slice(&b0[..km1]);
            let b1 = make_seq(904, 2500);
            let mut s_tandem = b1.clone();
            s_tandem.extend_from_slice(&b1[..km1]);
            let s_flank = make_seq(905, 10000);
            let mk = |s: Vec<u8>, cov: f64| {
                let nk = (s.len() - km1) as u32;
                Node { seq: s, sum: cov * nk as f64, nk, alive: true, prof: Vec::new() }
            };
            let nodes = vec![mk(s_circ, 30.0), mk(s_tandem, 90.0), mk(s_flank, 30.0)];
            let mut adj = vec![Vec::new(); 6];
            adj[1].push(0); adj[0].push(1);
            adj[3].push(2); adj[2].push(3);
            let mut g = Graph { k, nodes, adj, uloc: Vec::new(), unk: Vec::new() };
            let m = Mapped {
                prof: vec![vec![650.0], vec![1600.0], vec![2000.0]],
                links: HashMap::new(), sample_links: vec![HashMap::new()], bp_prof: Vec::new(),
            };
            let m3 = classify_bubbles_lrt(&mut g, &m, None, true);
            let sf = SoftFlowData {
                dim: 0, emb: Vec::new(),
                bins: vec![
                    SoftBin { primary_bin: 0, posterior: 0.99, probs: vec![(0, 0.99)], copy_est: Vec::new() },
                    SoftBin { primary_bin: 1, posterior: 0.99, probs: vec![(1, 0.99)], copy_est: Vec::new() },
                    SoftBin { primary_bin: 1, posterior: 0.99, probs: vec![(1, 0.99)], copy_est: Vec::new() },
                ],
                has_emb: false, has_bins: true,
            };
            let (ctgs, _) = resolve_per_bin_soft(&g, &m, &m3, &sf, 150.0, 1, 200);
            let bin0 = ctgs.iter().find(|c| c.bin_tag == "bin0").expect("bin0 plasmid");
            assert!(bin0.circular, "3.2kb single-unitig non-repeat self-loop must be marked circular");
            assert_eq!(bin0.seq.len(), 3200, "exact (k-1) trim on 3.2kb circular plasmid");
            for c in ctgs.iter().filter(|c| c.bin_tag == "bin1") {
                assert!(!c.circular, "3x high-depth tandem repeat self-loop in bin1 must NOT be marked circular!");
            }
        }
    }

    #[test]
    fn test_m5_differential_strain_snp_polish_recovers_collapsed_minor_snps() {
        use crate::softflow::{SoftBin, SoftFlowData};
        let (mut g, m, exp_a, _) = build_synthetic_strain_graph();
        let m3 = classify_bubbles_lrt(&mut g, &m, None, true);
        let nn = g.nodes.len();
        g.nodes.push(crate::graph::Node { seq: g.nodes[0].seq.clone(), sum: g.nodes[0].sum, nk: g.nodes[0].nk, alive: true, prof: Vec::new() });
        g.adj.push(Vec::new());
        g.adj.push(Vec::new());
        let mut m2 = m;
        m2.prof.push(m2.prof[0].clone());
        let mut m3_2 = m3;
        m3_2.is_shared_anchor.push(true);
        m3_2.is_strain_arm.push(false);
        let nn2 = nn + 1;

        let mut bins = vec![SoftBin { primary_bin: -1, posterior: 0.0, probs: Vec::new(), copy_est: Vec::new() }; nn2];
        for &anc in &[0usize, 3, 6, 9, 10] {
            bins[anc] = SoftBin { primary_bin: 0, posterior: 0.50, probs: vec![(0, 0.50), (1, 0.50)], copy_est: Vec::new() };
        }
        for &u in &[1usize, 4, 7] {
            bins[u] = SoftBin { primary_bin: 0, posterior: 0.99, probs: vec![(0, 0.99)], copy_est: Vec::new() };
        }
        for &u in &[2usize, 5, 8] {
            bins[u] = SoftBin { primary_bin: 1, posterior: 0.99, probs: vec![(1, 0.99)], copy_est: Vec::new() };
        }
        let sf = SoftFlowData { dim: 0, emb: Vec::new(), bins, has_emb: false, has_bins: true };

        let ref_a = exp_a[..600].to_vec();
        let mut true_b = ref_a.clone();
        true_b[200] = (ref_a[200] + 1) & 3;
        true_b[400] = (ref_a[400] + 2) & 3;

        let counts_a = [10usize, 40, 12, 10];
        let counts_b = [25usize, 4, 5, 18];
        let mut seq_words: Vec<u64> = Vec::new();
        let mut off: Vec<u64> = Vec::new();
        let mut lens: Vec<u16> = Vec::new();
        let mut pair_sample: Vec<u16> = Vec::new();
        let mut cur_bit = 0u64;
        let mut push_read = |rseq: &[u8], s: u16| {
            off.push(cur_bit);
            lens.push(rseq.len() as u16);
            for &b in rseq {
                let w = (cur_bit >> 5) as usize;
                let sh = ((cur_bit & 31) * 2) as u32;
                if w >= seq_words.len() { seq_words.push(0); }
                seq_words[w] |= ((b & 3) as u64) << sh;
                cur_bit += 1;
            }
            if lens.len() % 2 == 1 { pair_sample.push(s); }
        };
        for s in 0..4usize {
            for _ in 0..counts_a[s] {
                push_read(&ref_a[150..300], s as u16);
                push_read(&ref_a[300..450], s as u16);
            }
            for _ in 0..counts_b[s] {
                push_read(&true_b[150..300], s as u16);
                push_read(&true_b[300..450], s as u16);
            }
        }
        let reads = Reads {
            seq: seq_words, q2: Vec::new(),
            off,
            lens,
            nmask: Vec::new(),
            has_n: false,
            pair_sample,
            nsamples: 4,
            read_len: 150,
            nbases: cur_bit as usize,
            active_pair: Vec::new(), retired_read: Vec::new(), q2_file: None, q2_words: 0,
        };

        let mut ctgs = vec![
            ResolvedContig { seq: ref_a.clone(), nodes: vec![(0, false)], ovls: Vec::new(), depth_per_sample: vec![10.0, 40.0, 12.0, 10.0], bin_tag: "bin0".into(), circular: false },
            ResolvedContig { seq: ref_a.clone(), nodes: vec![(0, false)], ovls: Vec::new(), depth_per_sample: vec![25.0, 4.0, 5.0, 18.0], bin_tag: "bin1".into(), circular: false },
        ];
        let ps = polish_strain_subbins(&mut ctgs, &g, &m2, &m3_2, &sf, &reads, 150.0, 4, 2);
        assert_eq!(ps.cliques, 1);
        assert_eq!(ps.bins_polished, 2);
        assert_eq!(ctgs[0].seq, ref_a, "strain A must NOT be overwritten by strain B alleles");
        assert_eq!(ctgs[1].seq, true_b, "strain B must recover BOTH collapsed SNPs cleanly!");
        assert_eq!(ps.subs, 2);
    }

    #[test]
    fn test_m5_differential_strain_snp_polish_k3_subset_lrt_blocks_sister_crosstalk() {
        use crate::softflow::{SoftBin, SoftFlowData};
        // K=3 strain clique (A=bin0, B=bin1, C=bin2) across S=4 samples.
        // Verifies 2^K subset LRT:
        // - pos 200: B-only SNP -> recovered on bin1, NOT leaked into bin0 or bin2
        // - pos 350: C-only SNP -> recovered on bin2, NOT leaked into bin0 or bin1 (blocks K>=3 crosstalk!)
        // - pos 450: shared B+C SNP (collapsed to A's ref) -> recovered on BOTH bin1 and bin2, NOT on bin0!
        let k = 21usize;
        use crate::graph::Node;
        let mut nodes: Vec<Node> = Vec::new();
        let mut prof: Vec<Vec<f32>> = Vec::new();
        let mut bins: Vec<SoftBin> = Vec::new();
        // 5 shared anchors (required for clique edge >= 5) + 3 exclusive nodes (one per strain)
        let dummy_seq = vec![0u8; 400];
        let cov_a = [40.0f32, 10.0, 20.0, 15.0];
        let cov_b = [8.0f32, 22.0, 6.0, 18.0];
        let cov_c = [12.0f32, 8.0, 32.0, 10.0];
        let eff_scale = (400.0f32 + 150.0 - 21.0) / 150.0;
        for _ in 0..5 {
            nodes.push(Node { seq: dummy_seq.clone(), sum: 100.0, nk: 380, alive: true, prof: Vec::new() });
            prof.push((0..4).map(|s| (cov_a[s] + cov_b[s] + cov_c[s]) * eff_scale).collect());
            bins.push(SoftBin { primary_bin: 0, posterior: 0.34, probs: vec![(0, 0.34), (1, 0.33), (2, 0.33)], copy_est: Vec::new() });
        }
        for (bid, cv) in [(0i32, cov_a), (1, cov_b), (2, cov_c)] {
            nodes.push(Node { seq: dummy_seq.clone(), sum: 100.0, nk: 380, alive: true, prof: Vec::new() });
            prof.push(cv.iter().map(|&v| v * eff_scale).collect());
            bins.push(SoftBin { primary_bin: bid, posterior: 0.99, probs: vec![(bid, 0.99)], copy_est: Vec::new() });
        }
        let nn = nodes.len();
        let mut g = Graph { k, nodes, adj: vec![Vec::new(); 2 * nn], uloc: Vec::new(), unk: Vec::new() };
        let m = Mapped { prof, links: HashMap::new(), sample_links: vec![HashMap::new(); 4], bp_prof: Vec::new() };
        let m3 = classify_bubbles_lrt(&mut g, &m, None, true);
        let sf = SoftFlowData { dim: 0, emb: Vec::new(), bins, has_emb: false, has_bins: true };

        // Deterministic pseudo-random 600bp reference for A
        let mut st_rng: u64 = 0x1234_5678_9abc_def0;
        let ref_a: Vec<u8> = (0..600)
            .map(|_| {
                st_rng = st_rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                ((st_rng >> 32) & 3) as u8
            })
            .collect();
        let mut true_b = ref_a.clone();
        let mut true_c = ref_a.clone();
        true_b[200] = (ref_a[200] + 1) & 3; // B-only
        true_c[350] = (ref_a[350] + 2) & 3; // C-only
        true_b[450] = (ref_a[450] + 3) & 3; // B+C shared
        true_c[450] = (ref_a[450] + 3) & 3; // B+C shared

        let mut seq_words: Vec<u64> = Vec::new();
        let mut off: Vec<u64> = Vec::new();
        let mut lens: Vec<u16> = Vec::new();
        let mut pair_sample: Vec<u16> = Vec::new();
        let mut cur_bit = 0u64;
        let mut push_read = |rseq: &[u8], s: u16| {
            off.push(cur_bit);
            lens.push(rseq.len() as u16);
            for &b in rseq {
                let w = (cur_bit >> 5) as usize;
                let sh = ((cur_bit & 31) * 2) as u32;
                if w >= seq_words.len() { seq_words.push(0); }
                seq_words[w] |= ((b & 3) as u64) << sh;
                cur_bit += 1;
            }
            if lens.len() % 2 == 1 { pair_sample.push(s); }
        };
        for s in 0..4usize {
            for &(cnt_f, seq_s) in &[(cov_a[s], &ref_a), (cov_b[s], &true_b), (cov_c[s], &true_c)] {
                for _ in 0..(cnt_f as usize) {
                    push_read(&seq_s[150..300], s as u16);
                    push_read(&seq_s[300..450], s as u16);
                    push_read(&seq_s[420..570], s as u16);
                    push_read(&seq_s[0..150], s as u16);
                }
            }
        }
        let reads = Reads {
            seq: seq_words, q2: Vec::new(),
            off,
            lens,
            nmask: Vec::new(),
            has_n: false,
            pair_sample,
            nsamples: 4,
            read_len: 150,
            nbases: cur_bit as usize,
            active_pair: Vec::new(), retired_read: Vec::new(), q2_file: None, q2_words: 0,
        };

        // Start all 3 bins collapsed to A's consensus
        let mut ctgs = vec![
            ResolvedContig { seq: ref_a.clone(), nodes: vec![(0, false)], ovls: Vec::new(), depth_per_sample: vec![40.0, 10.0, 20.0, 15.0], bin_tag: "bin0".into(), circular: false },
            ResolvedContig { seq: ref_a.clone(), nodes: vec![(0, false)], ovls: Vec::new(), depth_per_sample: vec![8.0, 22.0, 6.0, 18.0], bin_tag: "bin1".into(), circular: false },
            ResolvedContig { seq: ref_a.clone(), nodes: vec![(0, false)], ovls: Vec::new(), depth_per_sample: vec![12.0, 8.0, 32.0, 10.0], bin_tag: "bin2".into(), circular: false },
        ];
        let ps = polish_strain_subbins(&mut ctgs, &g, &m, &m3, &sf, &reads, 150.0, 4, 2);
        assert_eq!(ps.cliques, 1);
        assert_eq!(ps.bins_polished, 3);
        assert_eq!(ctgs[0].seq, ref_a, "strain A must stay untouched");
        assert_eq!(ctgs[1].seq, true_b, "strain B must recover B-only (200) + B+C (450) and block C-only (350)!");
        assert_eq!(ctgs[2].seq, true_c, "strain C must recover C-only (350) + B+C (450) and block B-only (200)!");
        assert_eq!(ps.subs, 4);
    }

    #[test]
    fn test_m5_resolve_per_bin_soft_blocks_nonsister_cross_bin_duplication() {
        use crate::graph::Node;
        use crate::softflow::{SoftBin, SoftFlowData};
        // Graph with two non-sister bacterial bins (bin0 and bin1, 0 soft-shared unitigs) connected by a
        // low-posterior (p=0.12) bridging unitig n2, where bin0/bin1 unitigs only have moderate posteriors (0.45 < 0.75).
        // Previously, p_max<0.75 left neighbor bins unforbidden and emitted exact duplicate contigs across bin0 & bin1!
        let k = 21usize;
        let km1 = k - 1;
        let seq_all = make_seq(4242, 4000);
        let s0 = seq_all[0..1020].to_vec();
        let s1 = seq_all[1000..2020].to_vec();
        let s2 = seq_all[2000..3020].to_vec(); // low-p bridge between bin0 and bin1
        let s3 = seq_all[3000..4000].to_vec();
        let nodes: Vec<Node> = [s0, s1, s2, s3]
            .into_iter()
            .map(|seq| {
                let nk = (seq.len() - km1) as u32;
                Node { seq, sum: 30.0 * nk as f64, nk, alive: true, prof: Vec::new() }
            })
            .collect();
        let mut adj = vec![Vec::new(); 8];
        for (u, v) in [(0usize, 1usize), (1, 2), (2, 3)] {
            adj[2 * u + 1].push((2 * v) as u32);
            adj[2 * v].push((2 * u + 1) as u32);
        }
        let mut g = Graph { k, nodes, adj, uloc: Vec::new(), unk: Vec::new() };
        let m = Mapped {
            prof: vec![vec![200.0]; 4],
            links: HashMap::new(),
            sample_links: vec![HashMap::new()],
            bp_prof: Vec::new(),
        };
        let m3 = classify_bubbles_lrt(&mut g, &m, None, true);
        let sf = SoftFlowData {
            dim: 0,
            emb: Vec::new(),
            bins: vec![
                SoftBin { primary_bin: 0, posterior: 0.48, probs: vec![(0, 0.48)], copy_est: Vec::new() },
                SoftBin { primary_bin: 0, posterior: 0.45, probs: vec![(0, 0.45)], copy_est: Vec::new() },
                SoftBin { primary_bin: 1, posterior: 0.12, probs: vec![(1, 0.12)], copy_est: Vec::new() }, // unowned low-p bridge!
                SoftBin { primary_bin: 1, posterior: 0.46, probs: vec![(1, 0.46)], copy_est: Vec::new() },
            ],
            has_emb: false,
            has_bins: true,
        };
        let (ctgs, _) = resolve_per_bin_soft(&g, &m, &m3, &sf, 150.0, 1, 200);
        let b0_nodes: HashSet<u32> = ctgs.iter().filter(|c| c.bin_tag == "bin0").flat_map(|c| c.nodes.iter().map(|&(u, _)| u)).collect();
        let b1_nodes: HashSet<u32> = ctgs.iter().filter(|c| c.bin_tag == "bin1").flat_map(|c| c.nodes.iter().map(|&(u, _)| u)).collect();
        assert!(!b0_nodes.is_empty() && !b1_nodes.is_empty(), "both non-sister bins must emit their own contigs");
        let overlap: Vec<u32> = b0_nodes.intersection(&b1_nodes).copied().collect();
        assert!(overlap.is_empty(), "non-sister bins must have 0 single-copy unitig duplication, got {:?}", overlap);
        assert!(b0_nodes.contains(&0) && b0_nodes.contains(&1), "bin0 must retain its own argmax unitigs");
        assert!(b1_nodes.contains(&3), "bin1 must retain its own argmax unitig");
    }
    #[test]
    fn test_m5_circular_requires_junction_pe_and_copy_one() {
        use crate::graph::Node;
        use crate::softflow::{SoftBin, SoftFlowData};
        let k = 21usize;
        let km1 = k - 1;

        // Case A: Genuine 3-node circular replicon (5,400 bp) WITH junction-spanning PE pairs & copy ~ 1 -> circular=true!
        {
            let base = make_seq(1201, 5400);
            let mut cyc = base.clone();
            cyc.extend_from_slice(&base[..km1]);
            let nodes: Vec<Node> = [cyc[0..1820].to_vec(), cyc[1800..3620].to_vec(), cyc[3600..5420].to_vec()]
                .into_iter()
                .map(|s| {
                    let nk = (s.len() - km1) as u32;
                    Node { seq: s, sum: 40.0 * nk as f64, nk, alive: true, prof: Vec::new() }
                })
                .collect();
            let mut adj = vec![Vec::new(); 6];
            for (u, v) in [(0usize, 1usize), (1, 2), (2, 0)] {
                adj[2 * u + 1].push((2 * v) as u32);
                adj[2 * v].push((2 * u + 1) as u32);
            }
            let mut g = Graph { k, nodes, adj, uloc: Vec::new(), unk: Vec::new() };
            let mut links = HashMap::new();
            links.insert(lkey(exit_end(0, false), entry_end(1, false)), 20);
            links.insert(lkey(exit_end(1, false), entry_end(2, false)), 20);
            links.insert(lkey(exit_end(2, false), entry_end(0, false)), 18); // closing junction PE!
            let m = Mapped {
                prof: vec![vec![480.0]; 3],
                links: links.clone(),
                sample_links: vec![links],
                bp_prof: Vec::new(),
            };
            let m3 = classify_bubbles_lrt(&mut g, &m, None, true);
            let sf = SoftFlowData {
                dim: 0, emb: Vec::new(),
                bins: vec![SoftBin { primary_bin: 0, posterior: 0.99, probs: vec![(0, 0.99)], copy_est: Vec::new() }; 3],
                has_emb: false, has_bins: true,
            };
            let (ctgs, _) = resolve_per_bin_soft(&g, &m, &m3, &sf, 150.0, 1, 200);
            assert_eq!(ctgs.len(), 1);
            assert!(ctgs[0].circular, "genuine >=2kb cycle with junction PE and copy~1 must be circular=true");
            assert_eq!(ctgs[0].seq.len(), 5400);
        }

        // Case B: Chromosomal direct-repeat cycle A -> R -> X -> R -> B (X = 1x 3,200bp, R = 2x 500bp repeat).
        // Even though PE link exit(R)->entry(X) exists from copy 1 (A->R->X), R has copy=2x (>1.65) and external PE to A/B -> NOT circular!
        {
            let sa = make_seq(1202, 2000);
            let mut sr = sa[sa.len() - km1..].to_vec();
            sr.extend_from_slice(&make_seq(1203, 500));
            let mut sx = sr[sr.len() - km1..].to_vec();
            sx.extend_from_slice(&make_seq(1204, 3200));
            sx.extend_from_slice(&sr[..km1]);
            let mut sb = sr[sr.len() - km1..].to_vec();
            sb.extend_from_slice(&make_seq(1205, 2000));
            let mk = |s: Vec<u8>, cov: f64| {
                let nk = (s.len() - km1) as u32;
                Node { seq: s, sum: cov * nk as f64, nk, alive: true, prof: Vec::new() }
            };
            // nodes: 0=A (1x), 1=R (2x), 2=X (1x), 3=B (1x)
            let nodes = vec![mk(sa, 30.0), mk(sr, 60.0), mk(sx, 30.0), mk(sb, 30.0)];
            let mut adj = vec![Vec::new(); 8];
            for (u, v) in [(0usize, 1usize), (1, 2), (2, 1), (1, 3)] {
                adj[2 * u + 1].push((2 * v) as u32);
                adj[2 * v].push((2 * u + 1) as u32);
            }
            let mut g = Graph { k, nodes, adj, uloc: Vec::new(), unk: Vec::new() };
            let mut links = HashMap::new();
            links.insert(lkey(exit_end(0, false), entry_end(1, false)), 15);
            links.insert(lkey(exit_end(1, false), entry_end(2, false)), 15); // from A->R->X
            links.insert(lkey(exit_end(2, false), entry_end(1, false)), 15); // from X->R->B
            links.insert(lkey(exit_end(1, false), entry_end(3, false)), 15);
            let m = Mapped {
                prof: vec![vec![400.0], vec![220.0], vec![650.0], vec![400.0]],
                links: links.clone(),
                sample_links: vec![links],
                bp_prof: Vec::new(),
            };
            let m3 = classify_bubbles_lrt(&mut g, &m, None, true);
            let sf = SoftFlowData {
                dim: 0, emb: Vec::new(),
                bins: vec![SoftBin { primary_bin: 0, posterior: 0.99, probs: vec![(0, 0.99)], copy_est: Vec::new() }; 4],
                has_emb: false, has_bins: true,
            };
            let (ctgs, _) = resolve_per_bin_soft(&g, &m, &m3, &sf, 150.0, 1, 200);
            assert!(ctgs.iter().all(|c| !c.circular), "direct-repeat loop A->R->X->R->B must NEVER be marked circular!");
        }

        // Case C: Multi-node cycle with copy~1 nodes but ZERO PE pairs across closing junction n2->n0 -> NOT circular!
        {
            let base = make_seq(1206, 5400);
            let mut cyc = base.clone();
            cyc.extend_from_slice(&base[..km1]);
            let nodes: Vec<Node> = [cyc[0..1820].to_vec(), cyc[1800..3620].to_vec(), cyc[3600..5420].to_vec()]
                .into_iter()
                .map(|s| {
                    let nk = (s.len() - km1) as u32;
                    Node { seq: s, sum: 40.0 * nk as f64, nk, alive: true, prof: Vec::new() }
                })
                .collect();
            let mut adj = vec![Vec::new(); 6];
            for (u, v) in [(0usize, 1usize), (1, 2), (2, 0)] {
                adj[2 * u + 1].push((2 * v) as u32);
                adj[2 * v].push((2 * u + 1) as u32);
            }
            let mut g = Graph { k, nodes, adj, uloc: Vec::new(), unk: Vec::new() };
            let mut links = HashMap::new();
            links.insert(lkey(exit_end(0, false), entry_end(1, false)), 20);
            links.insert(lkey(exit_end(1, false), entry_end(2, false)), 20);
            // NO closing link (2 -> 0)!
            let m = Mapped {
                prof: vec![vec![480.0]; 3],
                links: links.clone(),
                sample_links: vec![links],
                bp_prof: Vec::new(),
            };
            let m3 = classify_bubbles_lrt(&mut g, &m, None, true);
            let sf = SoftFlowData {
                dim: 0, emb: Vec::new(),
                bins: vec![SoftBin { primary_bin: 0, posterior: 0.99, probs: vec![(0, 0.99)], copy_est: Vec::new() }; 3],
                has_emb: false, has_bins: true,
            };
            let (ctgs, _) = resolve_per_bin_soft(&g, &m, &m3, &sf, 150.0, 1, 200);
            assert!(ctgs.iter().all(|c| !c.circular), "cycle with 0 junction-spanning PE pairs must NOT be circular!");
        }

        // Case D: Single-unitig 3.2kb self-loop WITH external PE escape to another unitig -> NOT circular!
        {
            let b0 = make_seq(1207, 3200);
            let mut s0 = b0.clone();
            s0.extend_from_slice(&b0[..km1]);
            let s1 = make_seq(1208, 4000);
            let mk = |s: Vec<u8>, cov: f64| {
                let nk = (s.len() - km1) as u32;
                Node { seq: s, sum: cov * nk as f64, nk, alive: true, prof: Vec::new() }
            };
            let nodes = vec![mk(s0, 30.0), mk(s1, 30.0)];
            let mut adj = vec![Vec::new(); 4];
            adj[1].push(0); adj[0].push(1); // self-loop on u0
            let mut g = Graph { k, nodes, adj, uloc: Vec::new(), unk: Vec::new() };
            let mut links = HashMap::new();
            links.insert(lkey(exit_end(0, false), entry_end(1, false)), 10); // external escape PE!
            let m = Mapped {
                prof: vec![vec![650.0], vec![800.0]],
                links: links.clone(),
                sample_links: vec![links],
                bp_prof: Vec::new(),
            };
            let m3 = classify_bubbles_lrt(&mut g, &m, None, true);
            let sf = SoftFlowData {
                dim: 0, emb: Vec::new(),
                bins: vec![SoftBin { primary_bin: 0, posterior: 0.99, probs: vec![(0, 0.99)], copy_est: Vec::new() }; 2],
                has_emb: false, has_bins: true,
            };
            let (ctgs, _) = resolve_per_bin_soft(&g, &m, &m3, &sf, 150.0, 1, 200);
            assert!(ctgs.iter().all(|c| !c.circular), "single-unitig self-loop with external escape PE must NOT be circular!");
        }
    }

}
