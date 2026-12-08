// Paired-end spanning gap closure. Paths joined across a dead end by pair links (scaffold gaps) are closed with
// read sequence: pairs with a k-mer in the flanks of a gap are recruited (one pass over all reads), a local
// k-mer graph is built from them, and a walk from the left flank that reaches a k-mer of the right flank fills
// the gap exactly. Gaps that cannot be closed are split (no Ns are written).
// UniASM mode (FlowRASM rasm_v2): k = 21, 500 bp flanks, start k-mer may back off 80 bp and fall back to count 1,
// and a failed left->right walk is retried right->left on the reverse complement.
// Compat mode (rasm v1 / opus_rasm_v2): k = 31, 300 bp flanks, 60 bp back-off, count >= 2, one direction.
use crate::io::{par_fold, Reads};
use crate::kmer::{Kctx, Km, Okm};
use crate::table::for_kmers;
use std::collections::{HashMap, HashSet};

const MAXFILL: usize = 2000;

#[derive(Clone, Copy)]
pub struct Mode {
    pub k: usize,
    pub flank: usize,
    pub back: usize,
    pub uni: bool,
    /// UniASM v2: k = 31 then 21, and forks the v1 walk stops at are resolved by a bounded lookahead
    pub v2: bool,
    /// v2 k list, tried in order (each k <= 31)
    pub ks: [usize; 4],
    /// FlowRASM v4: guarded low-depth (<=30 pairs) strictly fork-free k=17 valley rescue
    pub lowk17: bool,
}

impl Mode {
    pub fn new(uni: bool) -> Self {
        if uni {
            Mode { k: 21, flank: 500, back: 80, uni, v2: false, ks: [31, 21, 0, 0], lowk17: false }
        } else {
            Mode { k: 31, flank: 300, back: 60, uni, v2: false, ks: [31, 21, 0, 0], lowk17: false }
        }
    }
}

pub struct Gap {
    pub left: Vec<u8>,
    pub right: Vec<u8>,
}

#[derive(Default, Debug)]
pub struct GapStats {
    pub gaps: usize,
    pub filled: usize,
    pub fill_bp: usize,
    pub no_reads: usize,
    pub stuck: usize,
}

fn rc_codes(s: &[u8]) -> Vec<u8> {
    s.iter().rev().map(|&b| if b < 4 { 3 - b } else { b }).collect()
}

/// returns for each gap: Some((left_keep, fill, right_from)) = left[..left_keep] + fill + right[right_from..]
pub fn fill_gaps(gaps: &[Gap], reads: &Reads, threads: usize, md: Mode) -> (Vec<Option<(usize, Vec<u8>, usize)>>, GapStats, Vec<u8>) {
    let c = Kctx::new(md.k);
    const MULTI: u32 = u32::MAX;
    let mut idx: HashMap<u64, u32> = HashMap::new();
    for (gi, g) in gaps.iter().enumerate() {
        let l = &g.left[g.left.len().saturating_sub(md.flank)..];
        let r = &g.right[..g.right.len().min(md.flank)];
        for s in [l, r] {
            for_kmers::<1, _>(s, &c, |_, x| {
                let key = x.canon().0 .0[0];
                let e = idx.entry(key).or_insert(gi as u32);
                if *e != gi as u32 {
                    *e = MULTI;
                }
            });
        }
    }
    let npairs = reads.n() / 2;
    let parts: Vec<Vec<(u32, u32)>> = par_fold(npairs, 4096, threads, Vec::new, |out, a, b| {
        let mut seen: Vec<u32> = Vec::new();
        let mut rb = Vec::new();
        for p in a..b {
            seen.clear();
            for m in 0..2 {
                reads.get_into(2 * p + m, &mut rb);
                for_kmers::<1, _>(&rb, &c, |pos, x| {
                    if pos % 4 != 0 {
                        return;
                    }
                    if let Some(&g) = idx.get(&x.canon().0 .0[0]) {
                        if g != MULTI && !seen.contains(&g) {
                            seen.push(g);
                        }
                    }
                });
            }
            for &g in &seen {
                out.push((g, p as u32));
            }
        }
    });
    let mut per: Vec<Vec<u32>> = vec![Vec::new(); gaps.len()];
    for p in parts {
        for (g, pr) in p {
            per[g as usize].push(pr);
        }
    }
    let per = &per;
    let res: Vec<Vec<(usize, Option<(usize, Vec<u8>, usize)>, u8)>> = par_fold(gaps.len(), 16, threads, Vec::new, |out, a, b| {
        for gi in a..b {
            let (x, why) = if md.v2 { close_v2(&gaps[gi], &per[gi], reads, md) } else { close(&gaps[gi], &per[gi], reads, &c, md) };
            out.push((gi, x, why));
        }
    });
    let mut st = GapStats { gaps: gaps.len(), ..Default::default() };
    let mut outv: Vec<Option<(usize, Vec<u8>, usize)>> = vec![None; gaps.len()];
    let mut whyv: Vec<u8> = vec![0; gaps.len()];
    for r in res {
        for (gi, x, why) in r {
            whyv[gi] = why;
            match why {
                1 => st.no_reads += 1,
                2 => st.stuck += 1,
                _ => {}
            }
            if let Some(ref f) = x {
                st.filled += 1;
                st.fill_bp += f.1.len();
            }
            outv[gi] = x;
        }
    }
    (outv, st, whyv)
}

fn walk_one_way(l: &[u8], r_full: &[u8], cnt: &HashMap<u64, u32>, c: &Kctx, min_start_cnt: u32, md: Mode) -> Option<(usize, Vec<u8>, usize)> {
    let mut rpos: HashMap<u64, usize> = HashMap::new();
    let r = &r_full[..r_full.len().min(md.flank)];
    for_kmers::<1, _>(r, c, |p, x| {
        rpos.entry(x.f.0[0]).or_insert(p);
    });
    let mut start = None;
    let k = md.k;
    for back in 0..md.back.min(l.len().saturating_sub(k)) {
        let st = l.len() - k - back;
        let x = Okm::<1> { f: Km::from_codes(&l[st..st + k], c), r: Km::from_codes(&l[st..st + k], c).revcomp(c) };
        if cnt.get(&x.canon().0 .0[0]).copied().unwrap_or(0) >= min_start_cnt {
            start = Some((st, x));
            break;
        }
    }
    let (st, mut x) = start?;
    let left_keep = st + k;
    let mut fill: Vec<u8> = Vec::new();
    let mut seen: HashSet<u64> = HashSet::new();
    while fill.len() <= MAXFILL {
        if let Some(&p) = rpos.get(&x.f.0[0]) {
            let nf = fill.len();
            let keep_fill = if nf >= k { fill[..nf - k].to_vec() } else { Vec::new() };
            let lk = if nf >= k { left_keep } else { left_keep - (k - nf) };
            return Some((lk, keep_fill, p));
        }
        if !seen.insert(x.f.0[0]) {
            return None;
        }
        let mut best = (0u32, 0u8);
        let mut second = 0u32;
        for b in 0..4u8 {
            let y = x.next(b, c);
            let v = cnt.get(&y.canon().0 .0[0]).copied().unwrap_or(0);
            if v > best.0 {
                second = best.0;
                best = (v, b);
            } else if v > second {
                second = v;
            }
        }
        if best.0 == 0 || (best.0 < 2 && second > 0) || (second > 0 && (best.0 as f64) < gap_ratio() * second as f64) {
            return None;
        }
        x = x.next(best.1, c);
        fill.push(best.1);
    }
    None
}

fn close(g: &Gap, pairs: &[u32], reads: &Reads, c: &Kctx, md: Mode) -> (Option<(usize, Vec<u8>, usize)>, u8) {
    if pairs.len() < 2 || g.left.len() < md.k || g.right.len() < md.k {
        return (None, 1);
    }
    let mut cnt: HashMap<u64, u32> = HashMap::new();
    let mut rb = Vec::new();
    for &p in pairs {
        for m in 0..2 {
            reads.get_into(2 * p as usize + m, &mut rb);
            for_kmers::<1, _>(&rb, c, |_, x| {
                *cnt.entry(x.canon().0 .0[0]).or_insert(0) += 1;
            });
        }
    }
    let starts: &[u32] = if md.uni { &[2, 1] } else { &[2] };
    // 1. left -> right (start k-mer seen >= 2 times, then >= 1 for low-depth genomes)
    for &min_sc in starts {
        if let Some(res) = walk_one_way(&g.left, &g.right, &cnt, c, min_sc, md) {
            return (Some(res), 0);
        }
    }
    if !md.uni {
        return (None, 2);
    }
    // 2. walk revcomp(right) -> revcomp(left) and reverse-complement the result:
    // rc_r[..rk_rc] + fill_rc + rc_l[lf_rc..]  ==  rc of  left[..len - lf_rc] + rc(fill_rc) + right[len - rk_rc..]
    let rc_r = rc_codes(&g.right);
    let rc_l = rc_codes(&g.left);
    for &min_sc in starts {
        if let Some((rk_rc, fill_rc, lf_rc)) = walk_one_way(&rc_r, &rc_l, &cnt, c, min_sc, md) {
            let lk = g.left.len().saturating_sub(lf_rc);
            let rf = g.right.len().saturating_sub(rk_rc);
            return (Some((lk, rc_codes(&fill_rc), rf)), 0);
        }
    }
    if md.lowk17 && pairs.len() <= 30 {
        let c = Kctx::new(17);
        let mut cnt: HashMap<u64, u32> = HashMap::new();
        for &p in pairs {
            for m in 0..2 {
                reads.get_into(2 * p as usize + m, &mut rb);
                for_kmers::<1, _>(&rb, &c, |_, x| {
                    *cnt.entry(x.canon().0 .0[0]).or_insert(0) += 1;
                });
            }
        }
        if let Some(res) = walk_lowk17(&g.left, &g.right, &cnt, &c, md) {
            return (Some(res), 17);
        }
        if let Some((rk_rc, fill_rc, lf_rc)) = walk_lowk17(&rc_r, &rc_l, &cnt, &c, md) {
            let lk = g.left.len().saturating_sub(lf_rc);
            let rf = g.right.len().saturating_sub(rk_rc);
            return (Some((lk, rc_codes(&fill_rc), rf)), 17);
        }
    }
    (None, 2)
}

fn gap_ratio() -> f64 {
    std::env::var("RASM_GAP_RATIO").ok().and_then(|v| v.parse().ok()).unwrap_or(3.0)
}

/// UniASM v2 gap closer. The v1 walk stops at every fork it cannot call by count (best < 2 with a rival, or best
/// < 3x the rival), which at a 1-3 read coverage dip is nearly every sequencing error. Here each fork is called by
/// a bounded depth-first lookahead: the branches that reach a right-flank k-mer within the remaining fill budget
/// (at most LOOK_NODES expansions each). One reaching branch is taken; several (a bubble that rejoins, or an
/// indel) are ranked by count, then by the shorter route to the flank, then by base, so the result is
/// deterministic. No branch reaching = stop. k = 31 is tried first (fewer repeat forks), then k = 21.
const LOOK_NODES: usize = 4000;

fn reach(x0: &Okm<1>, rpos: &HashMap<u64, usize>, cnt: &HashMap<u64, u32>, c: &Kctx, budget: usize) -> Option<usize> {
    // iterative DFS over (k-mer, depth); returns the fewest steps to a right-flank k-mer found
    let mut best: Option<usize> = None;
    let mut stack: Vec<(Okm<1>, usize)> = vec![(*x0, 0)];
    let mut seen: HashMap<u64, usize> = HashMap::new();
    let mut nodes = 0usize;
    while let Some((x, d)) = stack.pop() {
        if rpos.contains_key(&x.f.0[0]) {
            best = Some(best.map_or(d, |b: usize| b.min(d)));
            continue;
        }
        if d >= budget || best.map_or(false, |b| d >= b) {
            continue;
        }
        if let Some(&sd) = seen.get(&x.f.0[0]) {
            if sd <= d {
                continue;
            }
        }
        seen.insert(x.f.0[0], d);
        nodes += 1;
        if nodes > LOOK_NODES {
            break;
        }
        for b in (0..4u8).rev() {
            let y = x.next(b, c);
            if cnt.get(&y.canon().0 .0[0]).copied().unwrap_or(0) > 0 {
                stack.push((y, d + 1));
            }
        }
    }
    best
}

fn walk_v2(l: &[u8], r_full: &[u8], cnt: &HashMap<u64, u32>, c: &Kctx, md: Mode) -> Option<(usize, Vec<u8>, usize)> {
    let k = c.k;
    let mut rpos: HashMap<u64, usize> = HashMap::new();
    let r = &r_full[..r_full.len().min(md.flank)];
    for_kmers::<1, _>(r, c, |p, x| {
        rpos.entry(x.f.0[0]).or_insert(p);
    });
    let mut start = None;
    for back in 0..md.back.min(l.len().saturating_sub(k)) {
        let st = l.len() - k - back;
        let x = Okm::<1> { f: Km::from_codes(&l[st..st + k], c), r: Km::from_codes(&l[st..st + k], c).revcomp(c) };
        if cnt.get(&x.canon().0 .0[0]).copied().unwrap_or(0) >= 1 {
            start = Some((st, x));
            break;
        }
    }
    let (st, mut x) = start?;
    let left_keep = st + k;
    let mut fill: Vec<u8> = Vec::new();
    let mut seen: HashSet<u64> = HashSet::new();
    while fill.len() <= MAXFILL {
        if let Some(&p) = rpos.get(&x.f.0[0]) {
            let nf = fill.len();
            let keep_fill = if nf >= k { fill[..nf - k].to_vec() } else { Vec::new() };
            let lk = if nf >= k { left_keep } else { left_keep - (k - nf) };
            return Some((lk, keep_fill, p));
        }
        if !seen.insert(x.f.0[0]) {
            return None;
        }
        let mut cands: Vec<(u32, u8)> = Vec::new();
        for b in 0..4u8 {
            let v = cnt.get(&x.next(b, c).canon().0 .0[0]).copied().unwrap_or(0);
            if v > 0 {
                cands.push((v, b));
            }
        }
        if cands.is_empty() {
            return None;
        }
        cands.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
        let pick = if cands.len() == 1 || (cands[0].0 >= 2 && cands[0].0 as f64 >= 3.0 * cands[1].0 as f64) {
            cands[0].1
        } else {
            let budget = MAXFILL - fill.len();
            let mut ok: Vec<(u32, usize, u8)> = Vec::new();
            for &(v, b) in &cands {
                if let Some(d) = reach(&x.next(b, c), &rpos, cnt, c, budget) {
                    ok.push((v, d, b));
                }
            }
            if ok.is_empty() {
                return None;
            }
            ok.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));
            ok[0].2
        };
        x = x.next(pick, c);
        fill.push(pick);
    }
    None
}


/// Strictly fork-free (0-branch) low-depth k=17 valley walk for gaps with <=30 recruited pairs
fn walk_lowk17(left: &[u8], right: &[u8], cnt: &HashMap<u64, u32>, c: &Kctx, md: Mode) -> Option<(usize, Vec<u8>, usize)> {
    let k = c.k;
    if left.len() < k || right.len() < k {
        return None;
    }
    let mut rpos: HashMap<u64, usize> = HashMap::new();
    let rlim = right.len().min(md.flank);
    for_kmers::<1, _>(&right[..rlim], c, |p, x| {
        rpos.entry(x.f.0[0]).or_insert(p);
    });
    let mut st: Option<(usize, Okm<1>)> = None;
    let lo = left.len().saturating_sub(k + md.back);
    for_kmers::<1, _>(&left[lo..], c, |off, x| {
        if cnt.get(&x.canon().0 .0[0]).copied().unwrap_or(0) >= 1 {
            st = Some((lo + off, *x));
        }
    });
    let (st, mut x) = st?;
    let left_keep = st + k;
    let mut fill: Vec<u8> = Vec::new();
    let mut seen: HashSet<u64> = HashSet::new();
    while fill.len() <= 600 {
        if let Some(&p) = rpos.get(&x.f.0[0]) {
            let nf = fill.len();
            let keep_fill = if nf >= k { fill[..nf - k].to_vec() } else { Vec::new() };
            let lk = if nf >= k { left_keep } else { left_keep - (k - nf) };
            return Some((lk, keep_fill, p));
        }
        if !seen.insert(x.f.0[0]) {
            return None;
        }
        let mut next_b: Option<u8> = None;
        for b in 0..4u8 {
            if cnt.get(&x.next(b, c).canon().0 .0[0]).copied().unwrap_or(0) > 0 {
                if next_b.is_some() {
                    return None; // strictly fork-free: abort on ANY ambiguity!
                }
                next_b = Some(b);
            }
        }
        let pick = next_b?;
        x = x.next(pick, c);
        fill.push(pick);
    }
    None
}

fn close_v2(g: &Gap, pairs: &[u32], reads: &Reads, md: Mode) -> (Option<(usize, Vec<u8>, usize)>, u8) {
    if pairs.is_empty() || g.left.len() < 31 || g.right.len() < 31 {
        return (None, 1);
    }
    let rc_r = rc_codes(&g.right);
    let rc_l = rc_codes(&g.left);
    let mut rb = Vec::new();
    for &k in md.ks.iter().filter(|&&k| k > 0) {
        let c = Kctx::new(k);
        let mut cnt: HashMap<u64, u32> = HashMap::new();
        for &p in pairs {
            for m in 0..2 {
                reads.get_into(2 * p as usize + m, &mut rb);
                for_kmers::<1, _>(&rb, &c, |_, x| {
                    *cnt.entry(x.canon().0 .0[0]).or_insert(0) += 1;
                });
            }
        }
        if let Some(res) = walk_v2(&g.left, &g.right, &cnt, &c, md) {
            return (Some(res), k as u8);
        }
        if let Some((rk_rc, fill_rc, lf_rc)) = walk_v2(&rc_r, &rc_l, &cnt, &c, md) {
            let lk = g.left.len().saturating_sub(lf_rc);
            let rf = g.right.len().saturating_sub(rk_rc);
            return (Some((lk, rc_codes(&fill_rc), rf)), k as u8);
        }
    }
    if md.lowk17 && pairs.len() <= 30 {
        let c = Kctx::new(17);
        let mut cnt: HashMap<u64, u32> = HashMap::new();
        for &p in pairs {
            for m in 0..2 {
                reads.get_into(2 * p as usize + m, &mut rb);
                for_kmers::<1, _>(&rb, &c, |_, x| {
                    *cnt.entry(x.canon().0 .0[0]).or_insert(0) += 1;
                });
            }
        }
        if let Some(res) = walk_lowk17(&g.left, &g.right, &cnt, &c, md) {
            return (Some(res), 17);
        }
        if let Some((rk_rc, fill_rc, lf_rc)) = walk_lowk17(&rc_r, &rc_l, &cnt, &c, md) {
            let lk = g.left.len().saturating_sub(lf_rc);
            let rf = g.right.len().saturating_sub(rk_rc);
            return (Some((lk, rc_codes(&fill_rc), rf)), 17);
        }
    }
    (None, 2)
}
