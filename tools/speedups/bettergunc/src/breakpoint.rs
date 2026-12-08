//! Intra-contig chimeric misjoin detector (`Component b` of BetterGUNC-CPU).
//!
//! Combines two complementary step-breakpoint channels on long contigs while
//! explicitly vetoing internal `A | B | A` Horizontal Gene Transfer (HGT) islands
//! and smooth ori-ter replication-skew gradients:
//!   1. `tax_bp_score`: Intra-contig taxonomic clade step separation (`[Clade A | Clade B]`),
//!      catching single-contig fusions where stock GUNC gives `CSS = 0.0` (e.g. 1-contig MAGs).
//!   2. `comp_bp_score`: 5-kb sliding-window 136-dim CLR-TNF + reference-mapping-dropoff
//!      1-breakpoint vs 2-breakpoint (`A|B|A` island) & linear-gradient test, catching
//!      fusions where one half belongs to an unrepresented dark-matter lineage (`0` DB hits).

use crate::common::{build_canon4_lut, ContigRecord};
use crate::orf::CalledOrf;

#[derive(Clone, Default, Debug)]
pub struct BreakpointSummary {
    pub tax_bp_score: f64,
    pub comp_bp_score: f64,
    pub max_clr_step: f64,
    pub max_r2_step: f64,
    pub max_map_dropoff: f64,
    pub flagged_contigs: usize,
}

pub fn detect_bin_breakpoints(
    contigs: &[ContigRecord],
    orfs: &[CalledOrf],
    orf_tax: &[Option<[i32; 7]>],
    total_bin_bp: usize,
) -> BreakpointSummary {
    let mut summary = BreakpointSummary::default();
    if contigs.is_empty() || total_bin_bp < 200_000 {
        return summary;
    }

    let canon4 = build_canon4_lut();

    // Group ORFs by contig_idx
    let mut ctg_orfs: Vec<Vec<(usize, &CalledOrf)>> = vec![Vec::new(); contigs.len()];
    for (oidx, orf) in orfs.iter().enumerate() {
        ctg_orfs[orf.contig_idx as usize].push((oidx, orf));
    }
    for v in &mut ctg_orfs {
        v.sort_by_key(|x| x.1.start_bp);
    }

    const WIN_BP: usize = 5_000;

    for (cidx, ctg) in contigs.iter().enumerate() {
        let ctg_len = ctg.dna.len();
        if ctg_len < 90_000 {
            continue;
        }
        let mut ctg_flagged = false;

        // -------------------------------------------------------------------
        // Channel 1: Intra-contig Taxonomic Step-Breakpoint (`A | B` vs `A | B | A`)
        // -------------------------------------------------------------------
        let corfs = &ctg_orfs[cidx];
        // Test ranks phylum (1) .. genus (5)
        for r in 1..=5 {
            let mapped: Vec<(u32, u32, i32)> = corfs
                .iter()
                .filter_map(|&(oi, o)| {
                    orf_tax[oi].and_then(|codes| {
                        if codes[r] >= 0 {
                            Some((o.start_bp, o.end_bp, codes[r]))
                        } else {
                            None
                        }
                    })
                })
                .collect();

            if mapped.len() < 28 {
                continue;
            }

            // Count clades on this contig (BTreeMap for 100% deterministic float reduction!)
            let mut tot_counts = std::collections::BTreeMap::<i32, usize>::new();
            for &(_, _, tc) in &mapped {
                *tot_counts.entry(tc).or_insert(0) += 1;
            }
            if tot_counts.len() < 2 {
                continue;
            }
            let n_m = mapped.len();
            let mut h_tot = 0.0f64;
            for &cnt in tot_counts.values() {
                let p = cnt as f64 / n_m as f64;
                if p > 0.0 {
                    h_tot -= p * p.ln();
                }
            }
            if h_tot < 0.12 {
                continue;
            }

            // Scan split points b with >= 14 mapped genes and >= 45 kb on BOTH sides
            let mut best_ig = 0.0f64;
            let mut best_b = 0usize;
            let mut best_dom_l = -1i32;
            let mut best_dom_r = -1i32;

            for b in 14..=(n_m - 14) {
                let span_l = mapped[b - 1].1.saturating_sub(mapped[0].0) as usize;
                let span_r = mapped[n_m - 1].1.saturating_sub(mapped[b].0) as usize;
                let min_span = span_l.min(span_r);
                if min_span < 45_000 || (min_span as f64) / (total_bin_bp as f64) < 0.055 {
                    continue;
                }

                let mut cnt_l = std::collections::BTreeMap::<i32, usize>::new();
                let mut cnt_r = std::collections::BTreeMap::<i32, usize>::new();
                for &(_, _, tc) in &mapped[..b] {
                    *cnt_l.entry(tc).or_insert(0) += 1;
                }
                for &(_, _, tc) in &mapped[b..] {
                    *cnt_r.entry(tc).or_insert(0) += 1;
                }
                let (&dom_l, &max_l) = cnt_l.iter().max_by_key(|x| x.1).unwrap();
                let (&dom_r, &max_r) = cnt_r.iter().max_by_key(|x| x.1).unwrap();
                if dom_l == dom_r {
                    continue;
                }
                // Require both sides to be strongly dominated (>= 60%) by their respective distinct clades
                if (max_l as f64) < 0.60 * (b as f64) || (max_r as f64) < 0.60 * ((n_m - b) as f64) {
                    continue;
                }

                let mut h_l = 0.0f64;
                for &c in cnt_l.values() {
                    let p = c as f64 / b as f64;
                    h_l -= p * p.ln();
                }
                let mut h_r = 0.0f64;
                for &c in cnt_r.values() {
                    let p = c as f64 / (n_m - b) as f64;
                    h_r -= p * p.ln();
                }
                let h_cond = (b as f64 * h_l + (n_m - b) as f64 * h_r) / (n_m as f64);
                let norm_ig = (1.0 - h_cond / h_tot).clamp(0.0, 1.0);
                if norm_ig > best_ig {
                    best_ig = norm_ig;
                    best_b = b;
                    best_dom_l = dom_l;
                    best_dom_r = dom_r;
                }
            }

            if best_ig > 0.35 {
                // Explicit `A | B | A` internal HGT-island check:
                // Does the distal tail of the second side revert back to `best_dom_l` (or proximal head of first side = `best_dom_r`)?
                let tail_n = 8.min(n_m - best_b);
                let head_n = 8.min(best_b);
                let tail_same_as_l = mapped[(n_m - tail_n)..]
                    .iter()
                    .filter(|x| x.2 == best_dom_l)
                    .count();
                let head_same_as_r = mapped[..head_n]
                    .iter()
                    .filter(|x| x.2 == best_dom_r)
                    .count();
                let is_internal_island = (tail_same_as_l * 2 >= tail_n && (mapped[n_m - 1].0 - mapped[best_b].0) < 55_000)
                    || (head_same_as_r * 2 >= head_n && (mapped[best_b - 1].1 - mapped[0].0) < 55_000);

                if !is_internal_island {
                    if best_ig > summary.tax_bp_score {
                        summary.tax_bp_score = best_ig;
                    }
                    if best_ig > 0.50 {
                        ctg_flagged = true;
                    }
                }
            }
        }

        // -------------------------------------------------------------------
        // Channel 2: 5-kb Window Composition + Mapping-Dropoff Breakpoint (`comp_bp_score`)
        // -------------------------------------------------------------------
        let n_win = ctg_len / WIN_BP;
        if n_win < 20 {
            if ctg_flagged {
                summary.flagged_contigs += 1;
            }
            continue;
        }

        let mut win_clr: Vec<[f64; 136]> = Vec::with_capacity(n_win);
        let mut win_map_frac: Vec<f64> = Vec::with_capacity(n_win);

        // Precompute per-window mapped coding bp
        let mut win_called_bp = vec![0usize; n_win];
        let mut win_mapped_bp = vec![0usize; n_win];
        for &(oi, o) in corfs {
            let ws = (o.start_bp as usize) / WIN_BP;
            let we = ((o.end_bp as usize).saturating_sub(1)) / WIN_BP;
            let is_mapped = orf_tax[oi].map(|c| c[1] >= 0).unwrap_or(false);
            for w in ws..=we.min(n_win - 1) {
                let lo = (w * WIN_BP).max(o.start_bp as usize);
                let hi = ((w + 1) * WIN_BP).min(o.end_bp as usize);
                if hi > lo {
                    win_called_bp[w] += hi - lo;
                    if is_mapped {
                        win_mapped_bp[w] += hi - lo;
                    }
                }
            }
        }

        for w in 0..n_win {
            let slice = &ctg.dna[w * WIN_BP..(w + 1) * WIN_BP];
            let mut cnts = [0.5f64; 136];
            for p in 0..(WIN_BP - 3) {
                let b0 = slice[p];
                let b1 = slice[p + 1];
                let b2 = slice[p + 2];
                let b3 = slice[p + 3];
                if (b0 | b1 | b2 | b3) < 4 {
                    let k4 = ((b0 as usize) << 6) | ((b1 as usize) << 4) | ((b2 as usize) << 2) | (b3 as usize);
                    cnts[canon4[k4] as usize] += 1.0;
                }
            }
            let sum_c: f64 = cnts.iter().sum();
            let mut log_p = [0.0f64; 136];
            let mut mean_lp = 0.0f64;
            for d in 0..136 {
                log_p[d] = (cnts[d] / sum_c).ln();
                mean_lp += log_p[d];
            }
            mean_lp /= 136.0;
            for d in 0..136 {
                log_p[d] -= mean_lp;
            }
            win_clr.push(log_p);

            let mf = if win_called_bp[w] >= 600 {
                win_mapped_bp[w] as f64 / win_called_bp[w] as f64
            } else {
                0.5
            };
            win_map_frac.push(mf);
        }

        // Prefix sums for O(W) 1-breakpoint & 2-breakpoint island evaluation!
        let mut pref_x = vec![[0.0f64; 136]; n_win + 1];
        let mut pref_sq = vec![0.0f64; n_win + 1];
        let mut pref_mf = vec![0.0f64; n_win + 1];
        for w in 0..n_win {
            let mut sq = 0.0f64;
            for d in 0..136 {
                let v = win_clr[w][d];
                pref_x[w + 1][d] = pref_x[w][d] + v;
                sq += v * v;
            }
            pref_sq[w + 1] = pref_sq[w] + sq;
            pref_mf[w + 1] = pref_mf[w] + win_map_frac[w];
        }

        let seg_ss = |lo: usize, hi: usize| -> f64 {
            let len = (hi - lo) as f64;
            if len <= 0.0 {
                return 0.0;
            }
            let mut sum_mean_sq = 0.0f64;
            for d in 0..136 {
                let s = pref_x[hi][d] - pref_x[lo][d];
                sum_mean_sq += (s * s) / len;
            }
            (pref_sq[hi] - pref_sq[lo] - sum_mean_sq).max(0.0)
        };

        let ss_total = seg_ss(0, n_win);
        if ss_total <= 1e-9 {
            if ctg_flagged {
                summary.flagged_contigs += 1;
            }
            continue;
        }

        // Linear gradient baseline (`x_w ~ a + b * w`) to reject smooth ori-ter skew
        let w_mean = (n_win as f64 - 1.0) * 0.5;
        let mut s_tt = 0.0f64;
        for w in 0..n_win {
            let t = w as f64 - w_mean;
            s_tt += t * t;
        }
        let mut ss_reg_lin = 0.0f64;
        if s_tt > 0.0 {
            for d in 0..136 {
                let mean_d = pref_x[n_win][d] / (n_win as f64);
                let mut s_tx = 0.0f64;
                for w in 0..n_win {
                    s_tx += (w as f64 - w_mean) * (win_clr[w][d] - mean_d);
                }
                ss_reg_lin += (s_tx * s_tx) / s_tt;
            }
        }
        let r2_lin = (ss_reg_lin / ss_total).clamp(0.0, 1.0);

        // Require >= 10 windows (50 kb) on BOTH sides of a true single-contig misjoin
        // (and >= 2.5% of total_bin_bp per contig misjoin, capped at 20 windows = 100 kb so multi-contig
        // dark-matter fusions on 3-5 Mb bins are ALWAYS tested!)
        let min_side_w = 10usize.max(
            (((0.025 * total_bin_bp as f64) / (WIN_BP as f64)).ceil() as usize).min(20),
        );
        if n_win < min_side_w * 2 {
            if ctg_flagged {
                summary.flagged_contigs += 1;
            }
            continue;
        }

        let mut best_1bp_ss = ss_total;
        let mut best_b = 0usize;
        let mut best_l2 = 0.0f64;
        let mut best_map_diff = 0.0f64;

        for b in min_side_w..=(n_win - min_side_w) {
            let ss = seg_ss(0, b) + seg_ss(b, n_win);
            if ss < best_1bp_ss {
                best_1bp_ss = ss;
                best_b = b;
                let mut l2_sq = 0.0f64;
                let nl = b as f64;
                let nr = (n_win - b) as f64;
                for d in 0..136 {
                    let ml = pref_x[b][d] / nl;
                    let mr = (pref_x[n_win][d] - pref_x[b][d]) / nr;
                    let diff = ml - mr;
                    l2_sq += diff * diff;
                }
                best_l2 = l2_sq.sqrt();
                let mf_l = pref_mf[b] / nl;
                let mf_r = (pref_mf[n_win] - pref_mf[b]) / nr;
                best_map_diff = (mf_l - mf_r).abs();
            }
        }

        let r2_1bp = ((ss_total - best_1bp_ss) / ss_total).clamp(0.0, 1.0);

        // Test 2-breakpoint internal HGT island model `A | B | A` (`4 <= s < e <= n_win - 4`, island <= 7 windows = 35 kb)
        // ONLY valid as an HGT island when the outer flanks `[0..s)` and `[e..n_win)` actually share the SAME host TNF!
        let mut best_island_ss = ss_total;
        for s in 4..(n_win - 4) {
            let max_e = (s + 7).min(n_win - 4);
            for e in (s + 1)..=max_e {
                // Check outer-flank consistency: ||mean(0..s) - mean(e..n_win)||_2
                let nl_f = s as f64;
                let nr_f = (n_win - e) as f64;
                let mut flank_diff_sq = 0.0f64;
                for d in 0..136 {
                    let ml = pref_x[s][d] / nl_f;
                    let mr = (pref_x[n_win][d] - pref_x[e][d]) / nr_f;
                    let df = ml - mr;
                    flank_diff_sq += df * df;
                }
                if flank_diff_sq.sqrt() > 0.65 * best_l2 {
                    continue;
                }
                let ss_mid = seg_ss(s, e);
                let n_flank = nl_f + nr_f;
                let mut flank_mean_sq = 0.0f64;
                for d in 0..136 {
                    let sum_f = pref_x[s][d] + (pref_x[n_win][d] - pref_x[e][d]);
                    flank_mean_sq += (sum_f * sum_f) / n_flank;
                }
                let sq_f = pref_sq[s] + (pref_sq[n_win] - pref_sq[e]);
                let ss_flank = (sq_f - flank_mean_sq).max(0.0);
                let tot_is = ss_mid + ss_flank;
                if tot_is < best_island_ss {
                    best_island_ss = tot_is;
                }
            }
        }

        let _ = best_b;
        let var_exp_1bp = ss_total - best_1bp_ss;
        let var_exp_island = ss_total - best_island_ss;
        let island_dominates = var_exp_island > 1.05 * var_exp_1bp;
        let linear_veto = r2_1bp < 1.35 * r2_lin;

        if !island_dominates && !linear_veto && best_l2 >= 2.05 && r2_1bp >= 0.19 {
            // Convert (best_l2, r2_1bp, best_map_diff) into normalized breakpoint evidence [0..1]
            // Clean chromosomes & HGT islands: best_l2 < 2.05 or r2_1bp < 0.19 or vetoed by A|B|A island!
            // True cross-clade / dark-matter fusion: best_l2 ~ 2.3..5.5, r2_1bp ~ 0.23..0.68, map_diff ~ 0.30..0.92!
            let raw = 0.44 * ((best_l2 - 2.00) / 1.55).clamp(0.0, 1.5)
                + 0.38 * ((r2_1bp - 0.18) / 0.22).clamp(0.0, 1.5)
                + 0.38 * ((best_map_diff - 0.28) / 0.35).clamp(0.0, 1.5);
            let sc = raw.clamp(0.0, 1.0);
            if sc > summary.comp_bp_score {
                summary.comp_bp_score = sc;
                summary.max_clr_step = best_l2;
                summary.max_r2_step = r2_1bp;
                summary.max_map_dropoff = best_map_diff;
            }
            if sc > 0.50 {
                ctg_flagged = true;
            }
        }

        if ctg_flagged {
            summary.flagged_contigs += 1;
        }
    }

    summary
}
