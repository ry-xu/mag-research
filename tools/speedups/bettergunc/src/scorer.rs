//! Unified `BetterGUNC-CPU` Scorer (`Component a + b + c`).
//!
//! 1. Maps every called ORF's spaced-12/14 syncmers against the `<400 MB` `MappedDb`,
//!    assigning hierarchical clade labels across all 7 `progenomes_2.1` taxonomic ranks.
//! 2. Computes exact GUNC conditional entropy `CSS`, `GRI`, `RRS`, `contamination_portion`,
//!    and `pass.GUNC` across `kingdom..genus` (plus `species` CSS for sister-species detection).
//! 3. Integrates Intra-Contig Breakpoint (`breakpoint.rs`) and Single-Copy Allelic Strain-Stack
//!    (`scg.rs`) signals using calibrated weights (`CalibConfig`, fitted ONLY on `train_calib_bins`).

use crate::breakpoint::{detect_bin_breakpoints, BreakpointSummary};
use crate::common::{extract_aa20_spaced_syncmers, parse_fasta_file};
use crate::db::MappedDb;
use crate::orf::call_bin_orfs;
use crate::scg::ScgStrainSummary;
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

pub const TAX_LEVEL_NAMES: [&str; 7] = [
    "kingdom", "phylum", "class", "order", "family", "genus", "species",
];

#[derive(Clone, Debug)]
pub struct CalibConfig {
    pub gunc_css_threshold: f64,
    pub gunc_gri_cutoff: f64,
    pub min_seed_hits_per_orf: usize,
    // BetterGUNC ground-truth composite weights/thresholds (calibrated ONLY on train_calib_bins!)
    pub w_tax_css: f64,
    pub w_species_css: f64,
    pub w_tax_bp: f64,
    pub w_comp_bp: f64,
    pub w_strain_dup: f64,
    pub strain_dup_frac_min: f64,
    pub strain_pairs_min: usize,
    pub composite_threshold: f64,
}

impl Default for CalibConfig {
    fn default() -> Self {
        Self {
            gunc_css_threshold: 0.45,
            gunc_gri_cutoff: 0.40,
            min_seed_hits_per_orf: 1,
            w_tax_css: 1.0,
            w_species_css: 0.75,
            w_tax_bp: 0.95,
            w_comp_bp: 0.90,
            w_strain_dup: 1.0,
            strain_dup_frac_min: 0.08,
            strain_pairs_min: 5,
            composite_threshold: 0.45,
        }
    }
}

impl CalibConfig {
    /// Minimal zero-dep JSON key-value parser for calibration file.
    pub fn from_json_file(path: &Path) -> Result<Self, String> {
        let txt = std::fs::read_to_string(path).map_err(|e| format!("read {:?}: {}", path, e))?;
        let mut cfg = Self::default();
        let body = txt.trim().trim_start_matches('{').trim_end_matches('}');
        for raw_part in body.split(',') {
            let line = raw_part.trim();
            if let Some((k_raw, v_raw)) = line.split_once(':') {
                let k = k_raw.trim().trim_matches('"');
                let v = v_raw.trim().trim_matches('"');
                match k {
                    "gunc_css_threshold" => if let Ok(x) = v.parse() { cfg.gunc_css_threshold = x; },
                    "gunc_gri_cutoff" => if let Ok(x) = v.parse() { cfg.gunc_gri_cutoff = x; },
                    "min_seed_hits_per_orf" => if let Ok(x) = v.parse() { cfg.min_seed_hits_per_orf = x; },
                    "w_tax_css" => if let Ok(x) = v.parse() { cfg.w_tax_css = x; },
                    "w_species_css" => if let Ok(x) = v.parse() { cfg.w_species_css = x; },
                    "w_tax_bp" => if let Ok(x) = v.parse() { cfg.w_tax_bp = x; },
                    "w_comp_bp" => if let Ok(x) = v.parse() { cfg.w_comp_bp = x; },
                    "w_strain_dup" => if let Ok(x) = v.parse() { cfg.w_strain_dup = x; },
                    "strain_dup_frac_min" => if let Ok(x) = v.parse() { cfg.strain_dup_frac_min = x; },
                    "strain_pairs_min" => if let Ok(x) = v.parse() { cfg.strain_pairs_min = x; },
                    "composite_threshold" => if let Ok(x) = v.parse() { cfg.composite_threshold = x; },
                    _ => {}
                }
            }
        }
        Ok(cfg)
    }
}

#[derive(Clone, Debug)]
pub struct BinScoreRow {
    pub genome: String,
    pub n_genes_called: usize,
    pub n_genes_mapped: usize,
    pub n_contigs: usize,
    pub taxonomic_level: String,
    pub prop_retained: f64,
    pub gri: f64,
    pub css: f64,
    pub contam_portion: f64,
    pub n_eff_surplus: f64,
    pub mean_hit_id: f64,
    pub rrs: f64,
    pub pass_gunc: Option<bool>,
    // BetterGUNC clean-sheet channels
    pub bg_species_css: f64,
    pub bg_tax_bp: f64,
    pub bg_comp_bp: f64,
    pub bg_scg_unique: usize,
    pub bg_scg_dup_frac: f64,
    pub bg_strain_pairs: usize,
    pub bg_dup_nt_id: f64,
    pub bg_strain_score: f64,
    pub bg_composite_score: f64,
    pub pass_bettergunc: bool,
    pub chimera_mode: String,
    pub active_genera: Vec<(i32, usize)>,
    pub active_families: Vec<(i32, usize)>,
}

/// Exact log-gamma via Lanczos approximation (accurate to < 1e-13) for GUNC expected_entropy_estimate!
fn lgamma_exact(z: f64) -> f64 {
    const COEFFS: [f64; 9] = [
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
    let x = z - 1.0;
    let mut a = COEFFS[0];
    let t = x + 7.5;
    for (i, &c) in COEFFS.iter().enumerate().skip(1) {
        a += c / (x + i as f64);
    }
    0.5 * (2.0 * std::f64::consts::PI).ln() + (x + 0.5) * t.ln() - t + a.ln()
}

fn expected_entropy_estimate(probs: &[f64], sample_count: usize) -> f64 {
    if sample_count <= 1 {
        return 0.0;
    }
    let n_f = sample_count as f64;
    let lg_n1 = lgamma_exact(n_f + 1.0);
    let mut total = 0.0f64;

    for &p in probs {
        if p <= 0.0 || p >= 1.0 {
            continue;
        }
        let lp = p.ln();
        let lq = (1.0 - p).ln();
        let mut s_p = 0.0f64;
        for k in 1..sample_count {
            let kf = k as f64;
            let log_c = lg_n1 - lgamma_exact(kf + 1.0) - lgamma_exact(n_f - kf + 1.0);
            let pmf = (log_c + kf * lp + (n_f - kf) * lq).exp();
            s_p += pmf * kf * (kf / n_f).ln();
        }
        total += s_p;
    }
    -total / n_f
}

#[allow(dead_code)]
#[derive(Clone)]
struct RankLevelScore {
    rank: usize,
    valid: bool,
    prop_retained: f64,
    gri: f64,
    css_raw: f64,
    css_adj: f64,
    contam_portion: f64,
    n_eff_surplus: f64,
    mean_hit_id: f64,
    rrs: f64,
}

pub fn score_single_bin(
    bin_path: &Path,
    genome_name: String,
    db: &MappedDb,
    cfg: &CalibConfig,
) -> Result<BinScoreRow, String> {
    let contigs = parse_fasta_file(bin_path)?;
    let total_bin_bp: usize = contigs.iter().map(|c| c.dna.len()).sum();
    let (_genetic_code, orfs) = call_bin_orfs(&contigs);
    let n_genes_called = orfs.len();

    // 1. Map every ORF against the 2^24 spaced-syncmer clade table
    let mut orf_tax: Vec<Option<[i32; 7]>> = vec![None; n_genes_called];
    let mut orf_id_est: Vec<f64> = vec![0.0; n_genes_called];
    let mut mapped_contigs_set = BTreeSet::<u32>::new();
    let mut n_genes_mapped = 0usize;

    let mut hit_nodes: Vec<u16> = Vec::with_capacity(64);
    let mut vote_map: BTreeMap<i32, usize> = BTreeMap::new();

    for (oidx, orf) in orfs.iter().enumerate() {
        hit_nodes.clear();
        let mut n_sync_tested = 0usize;
        extract_aa20_spaced_syncmers(&orf.aa, db.fmh_thr, |b24, r32| {
            n_sync_tested += 1;
            if let Some(nd) = db.lookup_seed(b24, r32) {
                hit_nodes.push(nd);
            }
        });

        if hit_nodes.len() < cfg.min_seed_hits_per_orf {
            continue;
        }

        // Hierarchical top-down specificity-weighted voting from kingdom (0) -> species (6),
        // enforcing tree consistency (each rank filters to votes consistent with chosen parent clade,
        // and weights each seed by `1 << deepest_rank` so genus/species seeds carry high log-likelihood!)
        let mut assigned = [-1i32; 7];
        for r in 0..7 {
            vote_map.clear();
            for &nd in &hit_nodes {
                let tnode = &db.tree.nodes[nd as usize];
                let c = tnode.codes[r];
                if c >= 0 {
                    if r == 0 || tnode.codes[r - 1] == assigned[r - 1] {
                        let spec_w = 1usize << (tnode.deepest_rank as usize);
                        *vote_map.entry(c).or_insert(0) += spec_w;
                    }
                }
            }
            if let Some((&best_c, &_cnt)) = vote_map
                .iter()
                .max_by(|a, b| a.1.cmp(b.1).then_with(|| b.0.cmp(a.0)))
            {
                assigned[r] = best_c;
            } else {
                break;
            }
        }

        if assigned[1] >= 0 {
            n_genes_mapped += 1;
            mapped_contigs_set.insert(orf.contig_idx);
            orf_tax[oidx] = Some(assigned);
            // Convert seed hit fraction `(hits / tested)^(1/12)` into smooth amino-acid identity proxy [0.60..0.99]
            let frac = (hit_nodes.len() as f64 / (n_sync_tested.max(1) as f64)).clamp(0.01, 1.0);
            let aa_id_proxy = (0.58 + 0.41 * frac.powf(0.22)).clamp(0.58, 0.99);
            orf_id_est[oidx] = aa_id_proxy;
        }
    }

    let n_mapped_contigs = mapped_contigs_set.len();
    let abundant_cutoff = 0.02 * (n_genes_mapped as f64);
    let min_mapped_genes = 11usize;

    let mut level_scores: Vec<RankLevelScore> = Vec::with_capacity(7);
    for r in 0..7 {
        let mut clade_tot: BTreeMap<i32, usize> = BTreeMap::new();
        for oidx in 0..n_genes_called {
            if let Some(codes) = orf_tax[oidx] {
                let tc = codes[r];
                if tc >= 0 {
                    *clade_tot.entry(tc).or_insert(0) += 1;
                }
            }
        }

        // Filter to abundant clades (> abundant_cutoff)
        let kept_clades: BTreeMap<i32, usize> = clade_tot
            .into_iter()
            .filter(|&(_, cnt)| (cnt as f64) > abundant_cutoff)
            .collect();

        let n_ret: usize = kept_clades.values().sum();
        if n_ret < min_mapped_genes || n_genes_mapped < min_mapped_genes {
            level_scores.push(RankLevelScore {
                rank: r,
                valid: false,
                prop_retained: f64::NAN,
                gri: f64::NAN,
                css_raw: 0.0,
                css_adj: f64::NAN,
                contam_portion: f64::NAN,
                n_eff_surplus: f64::NAN,
                mean_hit_id: f64::NAN,
                rrs: f64::NAN,
            });
            continue;
        }

        let tot = n_ret as f64;
        let clade_list: Vec<(i32, usize)> = kept_clades.iter().map(|(&k, &v)| (k, v)).collect();
        let clade_to_compact: BTreeMap<i32, usize> = clade_list
            .iter()
            .enumerate()
            .map(|(i, &(k, _))| (k, i))
            .collect();

        let probs: Vec<f64> = clade_list.iter().map(|&(_, c)| c as f64 / tot).collect();
        let max_cnt = clade_list.iter().map(|&(_, c)| c).max().unwrap_or(0) as f64;
        let contam_portion = 1.0 - max_cnt / tot;
        let sum_p2: f64 = probs.iter().map(|&p| p * p).sum();
        let n_eff_surplus = if sum_p2 > 0.0 { 1.0 / sum_p2 - 1.0 } else { 0.0 };

        let mut sum_id = 0.0f64;
        let mut ctg_sizes: BTreeMap<u32, usize> = BTreeMap::new();
        let mut pair_cnts: BTreeMap<(u32, usize), usize> = BTreeMap::new();

        for oidx in 0..n_genes_called {
            if let Some(codes) = orf_tax[oidx] {
                if let Some(&ti) = clade_to_compact.get(&codes[r]) {
                    let cidx = orfs[oidx].contig_idx;
                    *ctg_sizes.entry(cidx).or_insert(0) += 1;
                    *pair_cnts.entry((cidx, ti)).or_insert(0) += 1;
                    sum_id += orf_id_est[oidx];
                }
            }
        }

        let mean_hit_id = sum_id / tot;
        let h_t: f64 = probs
            .iter()
            .filter(|&&p| p > 0.0)
            .map(|&p| -p * p.ln())
            .sum();

        let css_raw = if contam_portion == 0.0 || h_t == 0.0 {
            0.0
        } else {
            let sum_cs_log: f64 = ctg_sizes.values().map(|&cs| (cs as f64) * (cs as f64).ln()).sum();
            let sum_pc_log: f64 = pair_cnts.values().map(|&pc| (pc as f64) * (pc as f64).ln()).sum();
            let cond_ent = ((sum_cs_log - sum_pc_log) / tot).max(0.0);

            let mut bsize_freq: BTreeMap<usize, usize> = BTreeMap::new();
            for &cs in ctg_sizes.values() {
                *bsize_freq.entry(cs).or_insert(0) += 1;
            }
            let mut exp_cond_ent = 0.0f64;
            for (&bsz, &freq) in &bsize_freq {
                let w_b = (freq * bsz) as f64 / tot;
                if bsz <= 500 {
                    exp_cond_ent += w_b * expected_entropy_estimate(&probs, bsz);
                } else {
                    exp_cond_ent += w_b * h_t;
                }
            }
            if exp_cond_ent <= 0.0 || cond_ent > exp_cond_ent {
                0.0
            } else {
                1.0 - cond_ent / exp_cond_ent
            }
        };

        let prop_retained = tot / (n_genes_mapped as f64);
        let gri = if n_genes_called > 0 {
            (n_genes_mapped as f64 / n_genes_called as f64) * prop_retained
        } else {
            0.0
        };
        let rrs = gri * mean_hit_id;
        let adj = if gri > cfg.gunc_gri_cutoff { 1.0 } else { 0.0 };
        let css_adj = css_raw * adj;

        level_scores.push(RankLevelScore {
            rank: r,
            valid: true,
            prop_retained,
            gri,
            css_raw,
            css_adj,
            contam_portion,
            n_eff_surplus,
            mean_hit_id,
            rrs,
        });
    }

    // Pick GUNC maxCSS across ranks 0..6 (kingdom..genus, matching stock GUNC `use_species_level=False`!)
    let mut best_r = 0usize;
    let mut best_css = -1.0f64;
    for r in 0..6 {
        if level_scores[r].valid {
            let rounded = (level_scores[r].css_adj * 100.0).round() / 100.0;
            if rounded > best_css {
                best_css = rounded;
                best_r = r;
            }
        }
    }

    // Species-level CSS (gated by stronger GRI >= 0.50 & contam >= 0.12 to catch sister-species chimeras cleanly)
    let sp_css = if level_scores[6].valid
        && level_scores[6].gri >= 0.50
        && level_scores[6].contam_portion >= 0.12
    {
        level_scores[6].css_adj
    } else {
        0.0
    };

    // 2. Intra-contig Breakpoint Detection (`Component b`)
    let bp: BreakpointSummary = detect_bin_breakpoints(&contigs, &orfs, &orf_tax, total_bin_bp);

    // 3. Single-Copy Marker Allelic Strain-Stack Detection (`Component c`)
    let (_scg_hits, scg_sum): (_, ScgStrainSummary) = db.scg.scan_orfs(&orfs);

    // Normalize SCG strain-stack score into [0..1]
    // Clean genome: dup_marker_frac ~ 0.00..0.03, strain_allele_pairs ~ 0..2
    // 2-strain stack (95..99% ANI): dup_marker_frac ~ 0.12..0.80, strain_allele_pairs ~ 8..85!
    let strain_score = if scg_sum.dom_unique >= 25
        && (scg_sum.dup_marker_frac >= cfg.strain_dup_frac_min
            || scg_sum.strain_allele_pairs >= cfg.strain_pairs_min)
    {
        let f1 = (scg_sum.dup_marker_frac / (cfg.strain_dup_frac_min * 2.0)).clamp(0.0, 1.0);
        let f2 = (scg_sum.strain_allele_pairs as f64 / ((cfg.strain_pairs_min * 2) as f64)).clamp(0.0, 1.0);
        (0.55 * f1 + 0.45 * f2).clamp(0.0, 1.0)
    } else {
        0.0
    };

    let sel = &level_scores[best_r];
    let gunc_css_out = if sel.valid {
        (sel.css_adj * 100.0).round() / 100.0
    } else {
        f64::NAN
    };
    let pass_gunc = if sel.valid {
        Some(gunc_css_out <= cfg.gunc_css_threshold)
    } else {
        None
    };

    let tax_css_clean = if sel.valid { sel.css_adj } else { 0.0 };

    // Composite BetterGUNC score = max across the 3 orthogonal biological failure channels!
    let c_tax = cfg.w_tax_css * tax_css_clean;
    let c_sp = cfg.w_species_css * sp_css;
    let c_tbp = cfg.w_tax_bp * bp.tax_bp_score;
    let c_cbp = cfg.w_comp_bp * bp.comp_bp_score;
    let c_str = cfg.w_strain_dup * strain_score;

    let composite = c_tax.max(c_sp).max(c_tbp).max(c_cbp).max(c_str).clamp(0.0, 1.0);
    let pass_bg = composite <= cfg.composite_threshold;

    let mode = if pass_bg {
        "CLEAN"
    } else if c_tax >= c_tbp && c_tax >= c_cbp && c_tax >= c_str && c_tax >= c_sp {
        "MULTICONTIG_CLADE"
    } else if c_str >= c_tbp && c_str >= c_cbp && c_str >= c_sp {
        "STRAIN_STACK"
    } else if c_tbp >= c_cbp {
        "SINGLE_CONTIG_CLADE_MISJOIN"
    } else if c_cbp >= c_sp {
        "SINGLE_CONTIG_DARK_MISJOIN"
    } else {
        "SISTER_SPECIES_CHIMERA"
    };

    let mut gen_cnts: BTreeMap<i32, usize> = BTreeMap::new();
    let mut fam_cnts: BTreeMap<i32, usize> = BTreeMap::new();
    for oidx in 0..n_genes_called {
        if let Some(codes) = orf_tax[oidx] {
            if codes[5] >= 0 {
                *gen_cnts.entry(codes[5]).or_insert(0) += 1;
            }
            if codes[4] >= 0 {
                *fam_cnts.entry(codes[4]).or_insert(0) += 1;
            }
        }
    }
    let active_genera: Vec<(i32, usize)> = gen_cnts.into_iter().collect();
    let active_families: Vec<(i32, usize)> = fam_cnts.into_iter().collect();

    Ok(BinScoreRow {
        genome: genome_name,
        n_genes_called,
        n_genes_mapped,
        n_contigs: n_mapped_contigs,
        taxonomic_level: TAX_LEVEL_NAMES[best_r].to_string(),
        prop_retained: sel.prop_retained,
        gri: sel.gri,
        css: gunc_css_out,
        contam_portion: sel.contam_portion,
        n_eff_surplus: sel.n_eff_surplus,
        mean_hit_id: sel.mean_hit_id,
        rrs: sel.rrs,
        pass_gunc,
        bg_species_css: sp_css,
        bg_tax_bp: bp.tax_bp_score,
        bg_comp_bp: bp.comp_bp_score,
        bg_scg_unique: scg_sum.dom_unique,
        bg_scg_dup_frac: scg_sum.dup_marker_frac,
        bg_strain_pairs: scg_sum.strain_allele_pairs,
        bg_dup_nt_id: scg_sum.mean_dup_nt_id,
        bg_strain_score: strain_score,
        bg_composite_score: composite,
        pass_bettergunc: pass_bg,
        chimera_mode: mode.to_string(),
        active_genera,
        active_families,
    })
}
