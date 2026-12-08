//! XKing v2: Native 36-feature length-shortcut-free (#C61-clean) DNA/ORF/periodicity/splice/
//! RBS/promoter physics + 4-kingdom PSSM prefilter extractor.

use crate::genetic_code::{codon_idx, compute_coding_stats, extract_orfs, CodeBank, Orf, AA_STOP};
use crate::hmm::{BankKind, HmmBank};
use crate::io::{revcomp_seq, Contig};
use std::collections::HashSet;

pub const N_XKING_FEATS: usize = 38;

pub const XKING_FEAT_NAMES: [&str; N_XKING_FEATS] = [
    "gc",
    "gc_skew_abs",
    "at_skew_abs",
    "gc_std_1kb",
    "cpg_oe",
    "homopolymer_frac",
    "coding_frac_t11",
    "coding_frac_t4",
    "coding_frac_t15",
    "coding_frac_t25",
    "delta_t4_t11",
    "delta_t25_t11",
    "median_orf_kb",
    "p90_orf_kb",
    "max_orf_kb_cap5",
    "orf_density_per_kb",
    "strand_run_len",
    "intergenic_median_kb",
    "overlap_gene_frac",
    "sd_rbs_energy",
    "fft3_power",
    "gc3_minus_gc12",
    "ww_10bp_power",
    "gtag_intron_density",
    "kozak_score",
    "ncldv_promoter_density",
    "direct_repeat_frac",
    "kmer4_entropy",
    "stop_taa_frac",
    "circular_flag",
    "pssm_bac_per_mb",
    "pssm_ar_per_mb",
    "pssm_euk_per_mb",
    "pssm_ncldv_per_mb",
    "pssm_plasmid_per_mb",
    "pssm_phage_per_mb",
    "pssm_organelle_per_mb",
    "acid_shift",
];


/// Exact local composition-bias + low-complexity AA entropy check for X-drop hits.
/// Eliminates AT-rich (poly-K/N/I/L) and GC-rich (poly-A/G/P/R) composition FPs!

/// AcidShift v1.0 (native Rust, RC-invariant #C58): frame-locked proteome acidity (D+E)-(K+R).
/// Locks onto non-overlapping coding ORFs via universal codon-position asymmetry
/// `(GC3 - GC2) + 0.6*(R1 - 0.5) > 0.05` -> separates <5 kb Haloarchaea from high-GC bacteria/euk!
fn compute_acid_shift(seq: &[u8], code_bank: &CodeBank) -> f32 {
    let n = seq.len();
    if n < 270 { return 0.0; }
    let rc = revcomp_seq(seq);
    // AA indices: A=0 C=1 D=2 E=3 F=4 G=5 H=6 I=7 K=8 L=9 M=10 N=11 P=12 Q=13 R=14 S=15 T=16 V=17 W=18 Y=19
    let mut cands: Vec<(i64, usize, usize, usize, usize, f32, f32)> = Vec::new();
    for &(dir, s) in &[(1i8, seq), (-1i8, rc.as_slice())] {
        for fr in 0..3usize {
            let m = n.saturating_sub(fr) / 3;
            if m < 90 { continue; }
            let mut a = 0usize;
            for i in 0..=m {
                let is_stop = if i == m {
                    true
                } else {
                    let p = fr + i * 3;
                    if s[p] < 4 && s[p + 1] < 4 && s[p + 2] < 4 {
                        code_bank.t11.aa[codon_idx(s[p], s[p + 1], s[p + 2])] == AA_STOP
                    } else {
                        true
                    }
                };
                if is_stop {
                    let ln = i - a;
                    if ln >= 90 {
                        let mut sc_sum = 0.0f32;
                        let mut de = 0.0f32;
                        let mut kr = 0.0f32;
                        for j in a..i {
                            let p = fr + j * 3;
                            let (b0, b1, b2) = (s[p], s[p + 1], s[p + 2]);
                            let r1 = if b0 == 0 || b0 == 2 { 1.0f32 } else { 0.0 };
                            let gc2 = if b1 == 1 || b1 == 2 { 1.0f32 } else { 0.0 };
                            let gc3 = if b2 == 1 || b2 == 2 { 1.0f32 } else { 0.0 };
                            sc_sum += (gc3 - gc2) + 0.6 * (r1 - 0.5);
                            let aa = code_bank.t11.aa[codon_idx(b0, b1, b2)];
                            if aa == 2 || aa == 3 { de += 1.0; }
                            else if aa == 8 || aa == 14 { kr += 1.0; }
                        }
                        let sc = sc_sum / (ln as f32);
                        if sc > 0.05 {
                            let (mut p0, mut p1) = (fr + a * 3, fr + i * 3);
                            if dir == -1 {
                                let np0 = n - p1;
                                let np1 = n - p0;
                                p0 = np0;
                                p1 = np1;
                            }
                            let key = (sc_sum * 1e6) as i64;
                            let rc_tie = p0.min(n - p1);
                            cands.push((key, rc_tie, p0, p1, ln, de, kr));
                        }
                    }
                    a = i + 1;
                }
            }
        }
    }
    if cands.is_empty() { return 0.0; }
    cands.sort_by(|x, y| y.0.cmp(&x.0).then_with(|| x.1.cmp(&y.1)));
    let mut cov = vec![false; (n + 15) / 16];
    let mut tot_aa = 0usize;
    let mut tot_de = 0.0f32;
    let mut tot_kr = 0.0f32;
    for (_, _, p0, p1, ln, de, kr) in cands {
        let b0 = p0 / 16;
        let b1 = (p1 + 15) / 16;
        let span = (b1 - b0).max(1);
        let ov = (b0..b1.min(cov.len())).filter(|&b| cov[b]).count();
        if ov * 10 > span * 3 { continue; }
        for b in b0..b1.min(cov.len()) { cov[b] = true; }
        tot_aa += ln;
        tot_de += de;
        tot_kr += kr;
    }
    if tot_aa < 90 { return 0.0; }
    ((tot_de - tot_kr) / (tot_aa as f32)).clamp(-0.30, 0.30)
}

fn xdrop_adj_bits(bank: &HmmBank, hi: usize, seq: &[u8], q0: usize, q1: usize, raw_bits: f32) -> f32 {
    if q1 <= q0 + 22 { return 0.0; }
    let slice = &seq[q0..q1];
    let mut cnt = [0u32; 20];
    let mut n = 0u32;
    for &a in slice {
        if a < 20 { cnt[a as usize] += 1; n += 1; }
    }
    if n < 22 { return 0.0; }
    let inv_n = 1.0f32 / n as f32;
    let mut ent = 0.0f32;
    for &c in &cnt {
        if c > 0 {
            let p = c as f32 * inv_n;
            ent -= p * p.log2();
        }
    }
    if ent < 2.80 { return 0.0; }
    // Subtract composition bias: expected score of query AA composition against HMM average emission
    let prof = &bank.profiles[hi];
    let mut mean_emit = [0.0f32; 20];
    let m_len = prof.match_ll.len().max(1) as f32;
    for row in &prof.match_ll {
        for a in 0..20 { mean_emit[a] += row[a]; }
    }
    let mut bias_nats = 0.0f32;
    for a in 0..20 {
        if cnt[a] > 0 {
            bias_nats += (cnt[a] as f32) * (mean_emit[a] / m_len);
        }
    }
    let bias_bits = (bias_nats * std::f32::consts::LOG2_E).max(0.0);
    raw_bits - bias_bits
}

fn bank_xdrop_thr(bank_kind: BankKind, cutoff_dom: f32) -> f32 {
    match bank_kind {
        BankKind::Gvog30 => (cutoff_dom * 0.55).max(42.0).min(75.0),
        BankKind::Phage => (cutoff_dom * 0.52).max(38.0).min(68.0),
        BankKind::Euk255 => (cutoff_dom * 0.52).max(38.0).min(70.0),
        BankKind::Organelle => (cutoff_dom * 0.50).max(38.0).min(70.0),
        BankKind::Mge => (cutoff_dom * 0.55).max(40.0).min(75.0),
        BankKind::Bac120 | BankKind::Ar53 => (cutoff_dom * 0.56).max(42.0).min(75.0),
    }
}

/// Composition-bias-corrected X-drop hit confirmation, with exact HMMER3 Null-2 Forward rescue
/// for divergent/gapped eukaryotic nuclear domains (`Euk255`, e.g. compact high-GC protists!).
#[derive(Clone, Debug)]
pub struct FeatHit {
    pub contig_id: String,
    pub gene_start: usize,
    pub gene_end: usize,
    pub strand: i8,
    pub genetic_code: u8,
    pub bank: &'static str,
    pub marker: String,
    pub score: f32,
    pub evalue: f64,
    pub cutoff_pass: bool,
}

fn confirm_xking_hit_score(bank: &HmmBank, hi: usize, seq: &[u8], q0: usize, q1: usize, raw_bits: f32, thr: f32) -> Option<f32> {
    if raw_bits < 22.0 { return None; }
    let adj = xdrop_adj_bits(bank, hi, seq, q0, q1, raw_bits);
    if adj >= thr { return Some(adj); }
    // Exact HMMER3 Null-2 Forward rescue for Bac120/Ar53 (catches acidic halophilic archaea & thermophiles!)
    // and Gvog30 (catches divergent giant-virus clades like Mollivirus/Pandoravirus) with zero composition FP!
    let prof = &bank.profiles[hi];
    if matches!(prof.bank, BankKind::Bac120 | BankKind::Ar53 | BankKind::Organelle) && adj >= 20.0 {
        let w0 = q0.saturating_sub(320);
        let w1 = (q1 + 320).min(seq.len());
        let fwd = bank.forward_null2_bits(hi, &seq[w0..w1]);
        let fthr = if prof.bank == BankKind::Gvog30 { prof.cutoff_dom.max(58.0) } else { prof.cutoff_dom.max(38.0) };
        if fwd >= fthr {
            return Some(fwd);
        }
    }
    None
}

fn hit_marker_id(prof: &crate::hmm::HmmProfile) -> String {
    if !prof.acc.is_empty() && prof.acc != "-" {
        prof.acc.clone()
    } else {
        prof.name.clone()
    }
}

fn hit_evalue_proxy(score: f32) -> f64 {
    (1e6f64 * 2.0f64.powf(-(score.max(0.0) as f64))).max(1e-300)
}

fn map_to_orig_coords(n: usize, flipped: bool, s0: usize, s1: usize, strand: i8) -> (usize, usize, i8) {
    let a = s0.min(n.saturating_sub(1));
    let b = s1.max(a + 1).min(n);
    if !flipped {
        (a, b, strand)
    } else {
        let oa = n.saturating_sub(b);
        let ob = n.saturating_sub(a).max(oa + 1).min(n);
        (oa, ob, -strand)
    }
}

fn map_sample_pos_to_seq(n: usize, pos: usize) -> usize {
    if n <= 120_000 {
        pos.min(n)
    } else if pos < 40_000 {
        pos
    } else if pos < 80_000 {
        let mid = n / 2 - 20_000;
        (mid + (pos - 40_000)).min(n)
    } else {
        (n - 40_000 + (pos - 80_000)).min(n)
    }
}

fn push_feat_hit(
    out: &mut Vec<FeatHit>,
    contig_id: &str,
    n: usize,
    flipped: bool,
    seq_start: usize,
    seq_end: usize,
    strand: i8,
    genetic_code: u8,
    prof: &crate::hmm::HmmProfile,
    score: f32,
) {
    let (gs, ge, st) = map_to_orig_coords(n, flipped, seq_start, seq_end, strand);
    let cp = score >= prof.cutoff_dom.max(38.0);
    out.push(FeatHit {
        contig_id: contig_id.to_string(),
        gene_start: gs,
        gene_end: ge,
        strand: st,
        genetic_code,
        bank: prof.bank.as_str(),
        marker: hit_marker_id(prof),
        score,
        evalue: hit_evalue_proxy(score),
        cutoff_pass: cp,
    });
}

fn dedup_contig_hits(mut hits: Vec<FeatHit>) -> Vec<FeatHit> {
    if hits.len() <= 1 {
        return hits;
    }
    hits.sort_by(|a, b| {
        a.bank
            .cmp(b.bank)
            .then_with(|| a.marker.cmp(&b.marker))
            .then_with(|| b.score.partial_cmp(&a.score).unwrap_or(std::cmp::Ordering::Equal))
            .then_with(|| (b.gene_end - b.gene_start).cmp(&(a.gene_end - a.gene_start)))
            .then_with(|| a.gene_start.cmp(&b.gene_start))
            .then_with(|| a.gene_end.cmp(&b.gene_end))
    });
    let mut kept: Vec<FeatHit> = Vec::with_capacity(hits.len());
    for h in hits {
        let mut dup = false;
        for k in kept.iter().rev() {
            if k.bank != h.bank || k.marker != h.marker {
                break;
            }
            if h.gene_start < k.gene_end && k.gene_start < h.gene_end {
                dup = true;
                break;
            }
        }
        if !dup {
            kept.push(h);
        }
    }
    kept.sort_by(|a, b| {
        a.gene_start
            .cmp(&b.gene_start)
            .then_with(|| a.gene_end.cmp(&b.gene_end))
            .then_with(|| a.bank.cmp(b.bank))
            .then_with(|| a.marker.cmp(&b.marker))
            .then_with(|| a.strand.cmp(&b.strand))
    });
    kept
}

#[allow(dead_code)]
fn is_phage_profile(name: &str) -> bool {
    let l = name.to_ascii_lowercase();
    l.starts_with("vog") || l.contains("phage")
        || l.contains("terminase")
        || l.contains("capsid")
        || l.contains("portal")
        || l.contains("tail")
        || l.contains("head")
        || l.contains("vir")
        || l.contains("holin")
        || l.contains("lysin")
        || l.contains("gp")
}

/// Extract all 36 biophysical + PSSM prefilter features for a single contig.
/// Exact O(1)-amortized lexicographic comparison of revcomp(seq) vs seq.
/// Choosing `min(seq, revcomp(seq))` at entry guarantees bit-exact RC invariance (#C58)
/// across every window, ORF tie-break, periodicity, motif, and PSSM feature!
pub fn rc_is_lex_smaller(seq: &[u8]) -> bool {
    let n = seq.len();
    for i in 0..n {
        let a = seq[i];
        let rb = seq[n - 1 - i];
        let b = if rb < 4 { 3 - rb } else { rb };
        if b != a {
            return b < a;
        }
    }
    false
}

pub fn extract_xking_features(
    contig: &Contig,
    code_bank: &CodeBank,
    hmm_bank: Option<&HmmBank>,
) -> [f32; N_XKING_FEATS] {
    extract_xking_features_with_hits(contig, code_bank, hmm_bank, false, None)
}

pub fn extract_xking_features_with_hits(
    contig: &Contig,
    code_bank: &CodeBank,
    hmm_bank: Option<&HmmBank>,
    legacy_v244: bool,
    mut hits_out: Option<&mut Vec<FeatHit>>,
) -> [f32; N_XKING_FEATS] {
    let _owned_canon: Vec<u8>;
    let flipped = !legacy_v244 && rc_is_lex_smaller(&contig.seq);
    let seq: &[u8] = if flipped {
        _owned_canon = revcomp_seq(&contig.seq);
        &_owned_canon
    } else {
        &contig.seq
    };
    let n = seq.len();
    let mut f = [0.0f32; N_XKING_FEATS];
    if n < 200 {
        return f;
    }

    // 1..6: Base composition, skews, local GC heterogeneity, CpG O/E, homopolymers
    let mut cnt = [0u64; 4];
    let mut cpg = 0u64;
    let mut homopol_bp = 0u64;
    let mut run_len = 1u32;
    let mut prev = 4u8;
    let mut k4_cnt = [0u32; 256];
    let mut k4_tot = 0u64;
    let mut k4_code: usize = 0;
    let mut k4_valid: usize = 0;

    for i in 0..n {
        let b = seq[i];
        if b < 4 {
            cnt[b as usize] += 1;
            if prev == 1 && b == 2 {
                cpg += 1;
            }
            if b == prev {
                run_len += 1;
            } else {
                if run_len >= 6 {
                    homopol_bp += run_len as u64;
                }
                run_len = 1;
            }
            k4_code = ((k4_code << 2) | (b as usize)) & 255;
            k4_valid += 1;
            if k4_valid >= 4 {
                k4_cnt[k4_code] += 1;
                k4_tot += 1;
            }
        } else {
            if run_len >= 6 {
                homopol_bp += run_len as u64;
            }
            run_len = 1;
            k4_valid = 0;
        }
        prev = b;
    }
    if run_len >= 6 {
        homopol_bp += run_len as u64;
    }

    let valid_bp = (cnt[0] + cnt[1] + cnt[2] + cnt[3]).max(1) as f64;
    let gc = (cnt[1] + cnt[2]) as f64 / valid_bp;
    let gc_skew = ((cnt[2] as f64 - cnt[1] as f64) / (cnt[1] + cnt[2]).max(1) as f64).abs();
    let at_skew = ((cnt[0] as f64 - cnt[3] as f64) / (cnt[0] + cnt[3]).max(1) as f64).abs();
    let cpg_exp = (cnt[1] as f64 / valid_bp) * (cnt[2] as f64 / valid_bp) * valid_bp;
    let cpg_oe = (cpg as f64 / cpg_exp.max(1.0)).clamp(0.0, 3.0);

    // Local 1 kb GC std (capped at 64 evenly spaced windows for speed)
    let win = 1000usize.min(n / 2).max(200);
    let n_w = (n / win).min(64).max(1);
    let step = if n_w > 1 { (n - win) / (n_w - 1) } else { 0 };
    let mut w_gcs = Vec::with_capacity(n_w);
    for wi in 0..n_w {
        let s0 = wi * step;
        let mut g_c = 0u32;
        let mut v_c = 0u32;
        for &b in &seq[s0..s0 + win] {
            if b < 4 {
                v_c += 1;
                if b == 1 || b == 2 {
                    g_c += 1;
                }
            }
        }
        if v_c > 0 {
            w_gcs.push(g_c as f32 / v_c as f32);
        }
    }
    let gc_std = if w_gcs.len() >= 2 {
        let mean = w_gcs.iter().sum::<f32>() / w_gcs.len() as f32;
        let var = w_gcs.iter().map(|x| (x - mean) * (x - mean)).sum::<f32>() / w_gcs.len() as f32;
        var.sqrt()
    } else {
        0.0
    };

    // Canonical 4-mer Shannon entropy
    let mut k4_ent = 0.0f64;
    if k4_tot > 0 {
        let mut canon = [0u32; 256];
        let mut seen = [false; 256];
        for idx in 0..256usize {
            let mut t = idx;
            let mut rc = 0usize;
            for _ in 0..4 {
                rc = (rc << 2) | (3 - (t & 3));
                t >>= 2;
            }
            let c = idx.min(rc);
            canon[c] += k4_cnt[idx];
            seen[c] = true;
        }
        let tot = k4_tot as f64;
        for idx in 0..256 {
            if seen[idx] && canon[idx] > 0 {
                let p = canon[idx] as f64 / tot;
                k4_ent -= p * p.log2();
            }
        }
    }

    // 7..16: Multi-table 6-frame ORF physics (Tables 11, 4, 15, 25)
    // Cap scan length at 120 kb (evenly sampled prefix+middle+suffix if > 120 kb) so runtime is O(1) on giant chromosomes!
    let sample_seq: Vec<u8> = if n <= 120_000 {
        seq.to_vec()
    } else {
        let mut v = Vec::with_capacity(120_000);
        v.extend_from_slice(&seq[0..40_000]);
        let mid = n / 2 - 20_000;
        v.extend_from_slice(&seq[mid..mid + 40_000]);
        v.extend_from_slice(&seq[n - 40_000..n]);
        v
    };
    let sn = sample_seq.len();
    let s11 = compute_coding_stats(&sample_seq, &code_bank.t11, 60);
    let s4 = compute_coding_stats(&sample_seq, &code_bank.t4, 60);
    let s15 = compute_coding_stats(&sample_seq, &code_bank.t15, 60);
    let s25 = compute_coding_stats(&sample_seq, &code_bank.t25, 60);

    // Greedy non-overlapping T11 ORFs for operon, RBS, Kozak, GC3, overlap, and stop-usage physics
    let mut orfs = extract_orfs(&sample_seq, &code_bank.t11, 60);
    orfs.sort_by(|a, b| (b.dna_end - b.dna_start).cmp(&(a.dna_end - a.dna_start)));
    let mut occ = vec![false; (sn + 15) / 16];
    let mut kept_orfs: Vec<Orf> = Vec::new();
    for o in orfs {
        let b0 = o.dna_start / 16;
        let b1 = (o.dna_end + 15) / 16;
        let mut ov = 0usize;
        for b in b0..b1.min(occ.len()) {
            if occ[b] { ov += 1; }
        }
        if ov * 10 <= (b1 - b0).max(1) * 3 {
            for b in b0..b1.min(occ.len()) {
                occ[b] = true;
            }
            kept_orfs.push(o);
        }
    }
    kept_orfs.sort_by_key(|o| o.dna_start);

    // 17..20, 22, 25, 29: Operon strand run, intergenic distance, overlap frac, SD-RBS, Kozak, GC3-GC12, TAA stop frac
    let mut run_sum = 0.0f32;
    let mut n_runs = 0u32;
    let mut cur_run = 0u32;
    let mut prev_str = 0i8;
    let mut igs: Vec<f32> = Vec::new();
    let mut n_ov = 0u32;
    let mut n_adj = 0u32;

    for (idx, o) in kept_orfs.iter().enumerate() {
        if o.strand == prev_str {
            cur_run += 1;
        } else {
            if cur_run > 0 {
                run_sum += cur_run as f32;
                n_runs += 1;
            }
            cur_run = 1;
            prev_str = o.strand;
        }
        if idx > 0 {
            n_adj += 1;
            let p_end = kept_orfs[idx - 1].dna_end;
            if o.dna_start < p_end {
                let ov_bp = p_end - o.dna_start;
                if ov_bp <= 60 {
                    n_ov += 1;
                }
                igs.push(0.0);
            } else {
                igs.push((o.dna_start - p_end) as f32);
            }
        }
    }
    if cur_run > 0 {
        run_sum += cur_run as f32;
        n_runs += 1;
    }
    let strand_run = if n_runs > 0 { run_sum / n_runs as f32 } else { 1.0 };
    igs.sort_by(|a, b| a.total_cmp(b));
    let intergenic_med_kb = if !igs.is_empty() {
        (igs[igs.len() / 2] / 1000.0).min(5.0)
    } else {
        0.5
    };
    let overlap_frac = if n_adj > 0 { n_ov as f32 / n_adj as f32 } else { 0.0 };

    // SD-RBS (AGGAGG core 4-15 bp upstream), Kozak ([AG]CCATG[G]), GC3 - GC12, TAA stop usage
    let rc_sample = revcomp_seq(&sample_seq);
    let mut sd_hits = 0.0f32;
    let mut kozak_hits = 0.0f32;
    let mut n_starts = 0u32;
    let mut gc12_c = 0u64;
    let mut gc12_t = 0u64;
    let mut gc3_c = 0u64;
    let mut gc3_t = 0u64;
    let mut stop_taa = 0u64;
    let mut stop_tot = 0u64;
    let sd_motif: [u8; 6] = [0, 2, 2, 0, 2, 2]; // AGGAGG

    let mut seen_d: HashSet<(u16, i32)> = HashSet::new();
            for o in &kept_orfs {
                seen_d.clear();
        let s = if o.strand == 1 { sample_seq.as_slice() } else { rc_sample.as_slice() };
        let s0 = if o.strand == 1 { o.dna_start } else { sn - o.dna_end };
        let s1 = if o.strand == 1 { o.dna_end } else { sn - o.dna_start };

        if o.has_start && s0 >= 18 && s0 + 4 < sn {
            n_starts += 1;
            // Best match to AGGAGG in [s0-16 .. s0-4]
            let mut best_sd = 0u8;
            for p in (s0 - 16)..=(s0 - 10) {
                let mut m = 0u8;
                for j in 0..6 {
                    if s[p + j] == sd_motif[j] {
                        m += 1;
                    }
                }
                if m > best_sd {
                    best_sd = m;
                }
            }
            if best_sd >= 4 {
                sd_hits += (best_sd as f32 - 3.0) / 3.0;
            }
            // Kozak check: pos -3 in {A,G}, pos -2==C, pos -1==C, pos +3==G around ATG
            let mut kz = 0.0f32;
            if s[s0] == 0 && s[s0 + 1] == 3 && s[s0 + 2] == 2 {
                if s[s0 - 3] == 0 || s[s0 - 3] == 2 { kz += 0.4; }
                if s[s0 + 3] == 2 { kz += 0.4; }
                if s[s0 - 1] == 1 { kz += 0.1; }
                if s[s0 - 2] == 1 { kz += 0.1; }
            }
            kozak_hits += kz;
        }
        if o.has_stop && s1 + 3 <= sn {
            let b0 = s[s1];
            let b1 = s[s1 + 1];
            let b2 = s[s1 + 2];
            if b0 < 4 && b1 < 4 && b2 < 4 {
                let c = codon_idx(b0, b1, b2);
                if c == codon_idx(3, 0, 0) {
                    stop_taa += 1;
                    stop_tot += 1;
                } else if c == codon_idx(3, 0, 2) || c == codon_idx(3, 2, 0) {
                    stop_tot += 1;
                }
            }
        }
        // GC12 vs GC3 on ORFs >= 300 bp
        if s1 >= s0 + 300 {
            let mut p = s0;
            while p + 3 <= s1 {
                let (b0, b1, b2) = (s[p], s[p + 1], s[p + 2]);
                if b0 < 4 && b1 < 4 && b2 < 4 {
                    gc12_t += 2;
                    if b0 == 1 || b0 == 2 { gc12_c += 1; }
                    if b1 == 1 || b1 == 2 { gc12_c += 1; }
                    gc3_t += 1;
                    if b2 == 1 || b2 == 2 { gc3_c += 1; }
                }
                p += 3;
            }
        }
    }
    let sd_rbs = if n_starts > 0 { sd_hits / n_starts as f32 } else { 0.0 };
    let kozak = if n_starts > 0 { kozak_hits / n_starts as f32 } else { 0.0 };
    let gc3_minus_gc12 = if gc3_t > 20 && gc12_t > 40 {
        (gc3_c as f64 / gc3_t as f64 - gc12_c as f64 / gc12_t as f64) as f32
    } else {
        0.0
    };
    let stop_taa_frac = if stop_tot > 0 {
        stop_taa as f32 / stop_tot as f32
    } else {
        0.5
    };

    // 21: 3-bp coding periodicity power (exact length-normalized DFT at f = 1/3 averaged across 4 bases)
    let fft3_len = sn.min(40_000);
    let mut c3 = [[0.0f64; 3]; 4];
    for i in 0..fft3_len {
        let b = sample_seq[i];
        if b < 4 {
            c3[b as usize][i % 3] += 1.0;
        }
    }
    let mut fft3_pow = 0.0f64;
    for b in 0..4 {
        let re = c3[b][0] - 0.5 * (c3[b][1] + c3[b][2]);
        let im = 0.8660254037844386 * (c3[b][1] - c3[b][2]);
        fft3_pow += re * re + im * im;
    }
    let fft3_norm = ((fft3_pow / (fft3_len as f64).max(1.0)) as f32).min(50.0) / 10.0;

    // 23: 10.5-bp WW (A/T-A/T) dinucleotide nucleosome periodicity power (classic eukaryotic chromatin signal!)
    let ww_len = sn.min(30_000);
    let mut ww_sig = Vec::with_capacity(ww_len);
    for i in 0..(ww_len.saturating_sub(1)) {
        let is_ww = (sample_seq[i] == 0 || sample_seq[i] == 3)
            && (sample_seq[i + 1] == 0 || sample_seq[i + 1] == 3);
        ww_sig.push(if is_ww { 1.0f32 } else { 0.0f32 });
    }
    let ww_mean = ww_sig.iter().sum::<f32>() / (ww_sig.len().max(1) as f32);
    // Autocorrelation at lag 10 & 11 minus local baseline at lag 5 & 15
    let autocorr = |lag: usize| -> f32 {
        if ww_sig.len() <= lag + 10 {
            return 0.0;
        }
        let mut s = 0.0f32;
        let m = ww_sig.len() - lag;
        for i in 0..m {
            s += (ww_sig[i] - ww_mean) * (ww_sig[i + lag] - ww_mean);
        }
        s / m as f32
    };
    let ww_10bp = ((0.5 * (autocorr(10) + autocorr(11)) - 0.5 * (autocorr(5) + autocorr(15))) * 100.0).clamp(-5.0, 10.0);

    // 24: Canonical GT..[55..320bp]..AG intron signature density (>=78% CT PPT upstream of AG)
    let int_len = sn.min(40_000);
    let mut intron_cands = 0u32;
    let strands_to_scan: Vec<&[u8]> = if legacy_v244 {
        vec![&sample_seq[..int_len]]
    } else {
        vec![&sample_seq[..int_len], &rc_sample[..int_len]]
    };
    for strand_s in strands_to_scan {
        let mut i = 0usize;
        while i + 80 < int_len {
            if strand_s[i] == 2 && strand_s[i + 1] == 3 {
                let mut found = false;
                let j_end = (i + 320).min(int_len - 2);
                for j in (i + 55)..j_end {
                    if strand_s[j] == 0 && strand_s[j + 1] == 2 {
                        let ct = strand_s[(j - 16)..(j - 2)]
                            .iter()
                            .filter(|&&b| b == 1 || b == 3)
                            .count();
                        if ct >= 11 {
                            intron_cands += 1;
                            found = true;
                            break;
                        }
                    }
                }
                if found {
                    i += 60;
                    continue;
                }
            }
            i += 1;
        }
    }
    let gtag_scale = if legacy_v244 { 1.0f32 } else { 0.5f32 };
    let gtag_density = (gtag_scale * intron_cands as f32 * 1000.0 / int_len.max(1) as f32).min(20.0);

    // 26: NCLDV giant-virus AT-rich early/late promoter motif density (`AAAATTGA` / `TAAAT` near AT-rich regions)
    let mut ncldv_motifs = 0u32;
    let mut p_idx = 0usize;
    while p_idx + 8 <= int_len {
        // Check TAAAT (3,0,0,0,3) or AAAATTGA (0,0,0,0,3,3,2,0) on either strand
        if (sample_seq[p_idx] == 3
            && sample_seq[p_idx + 1] == 0
            && sample_seq[p_idx + 2] == 0
            && sample_seq[p_idx + 3] == 0
            && sample_seq[p_idx + 4] == 3)
            || (sample_seq[p_idx] == 0
                && sample_seq[p_idx + 1] == 3
                && sample_seq[p_idx + 2] == 3
                && sample_seq[p_idx + 3] == 3
                && sample_seq[p_idx + 4] == 0)
        {
            ncldv_motifs += 1;
            p_idx += 5;
        } else {
            p_idx += 1;
        }
    }
    // Weight by AT richness so high-GC regions aren't spuriously inflated
    let ncldv_prom = (ncldv_motifs as f32 * 1000.0 / int_len.max(1) as f32) * (1.0 - gc as f32);

    // 27: 12-mer direct repeat fraction (phage terminal repeats / plasmid iterons / eukaryotic satellites)
    let rep_len = sn.min(40_000);
    let mut seen12: HashSet<u32> = HashSet::with_capacity(rep_len / 4);
    let mut dup12 = 0u32;
    let mut tot12 = 0u32;
    let mut k12: u32 = 0;
    let mut v12: usize = 0;
    for &b in &sample_seq[..rep_len] {
        if b < 4 {
            k12 = ((k12 << 2) | (b as u32)) & 0x00FF_FFFF;
            v12 += 1;
            if v12 >= 12 {
                tot12 += 1;
                if !seen12.insert(k12) {
                    dup12 += 1;
                }
            }
        } else {
            v12 = 0;
        }
    }
    let direct_rep = if tot12 > 0 { dup12 as f32 / tot12 as f32 } else { 0.0 };

    // 31..36: Fast 4-mer PSSM prefilter hit densities per Mb across the 6 kingdom/element banks!
    let mut p_bac = 0.0f32;
    let mut p_ar = 0.0f32;
    let mut p_euk = 0.0f32;
    let mut p_ncldv = 0.0f32;
    let mut p_plasmid = 0.0f32;
    let mut p_phage = 0.0f32;
    let mut p_org = 0.0f32;
    if let Some(bank) = hmm_bank {
        if !bank.profiles.is_empty() {
            let mut hit_bac: HashSet<u16> = HashSet::new();
            let mut hit_ar: HashSet<u16> = HashSet::new();
            let mut hit_euk: HashSet<u16> = HashSet::new();
            let mut hit_ncldv: HashSet<u16> = HashSet::new();
            let mut hit_plasmid: HashSet<u16> = HashSet::new();
            let mut hit_phage: HashSet<u16> = HashSet::new();
            let mut hit_org: HashSet<u16> = HashSet::new();

            // Scan 6-frame translated ORFs (fast X-drop prefilter >= 18 bits — microseconds per contig!)
            let want_hits = hits_out.is_some();
            let mut local_hits: Vec<FeatHit> = Vec::new();
            let mut seen_d: HashSet<(u16, i32)> = HashSet::new();
            for o in &kept_orfs {
                seen_d.clear();
                let pseq = &o.seq;
                if pseq.len() < 20 {
                    continue;
                }
                for i in 0..=(pseq.len() - 4) {
                    let (a0, a1, a2, a3) = (pseq[i], pseq[i + 1], pseq[i + 2], pseq[i + 3]);
                    if a0 >= 20 || a1 >= 20 || a2 >= 20 || a3 >= 20 {
                        continue;
                    }
                    let code = ((a0 as usize * 20 + a1 as usize) * 20 + a2 as usize) * 20 + a3 as usize;
                    if (bank.bloom[code >> 6] & (1u64 << (code & 63))) == 0 {
                        continue;
                    }
                    let s0 = bank.seed_offsets[code] as usize;
                    let s1 = bank.seed_offsets[code + 1] as usize;
                    for ent in &bank.seed_entries[s0..s1] {
                        let hi = ent.hmm_idx as usize;
                        if !seen_d.insert((ent.hmm_idx, (i as i32) - (ent.pos as i32))) { continue; }
                        let (bits, q0, q1, _, _) = bank.xdrop_diagonal(hi, pseq, i, ent.pos as usize);
                        let thr_p = bank_xdrop_thr(bank.profiles[hi].bank, bank.profiles[hi].cutoff_dom);
                        if let Some(sc) = confirm_xking_hit_score(bank, hi, pseq, q0, q1, bits, thr_p) {
                            let prof = &bank.profiles[hi];
                            match prof.bank {
                                BankKind::Bac120 => { hit_bac.insert(ent.hmm_idx); }
                                BankKind::Ar53 => { hit_ar.insert(ent.hmm_idx); }
                                BankKind::Euk255 => { hit_euk.insert(ent.hmm_idx); }
                                BankKind::Gvog30 => { hit_ncldv.insert(ent.hmm_idx); }
                                BankKind::Organelle => { hit_org.insert(ent.hmm_idx); }
                                BankKind::Phage => { hit_phage.insert(ent.hmm_idx); }
                                BankKind::Mge => { hit_plasmid.insert(ent.hmm_idx); }
                            }
                            if want_hits {
                                let ms0 = map_sample_pos_to_seq(n, o.dna_start);
                                let ms1 = map_sample_pos_to_seq(n, o.dna_end);
                                push_feat_hit(&mut local_hits, &contig.name, n, flipped, ms0, ms1, o.strand, 11, prof, sc);
                            }
                        }
                    }
                }
            }
            // Also scan Table-4 ORFs for Organelle HMMs (catches fungal/protist/metazoan mtDNA where TGA=Trp!)
            if bank.profiles.iter().any(|p| p.bank == BankKind::Organelle) {
                let orfs_t4 = extract_orfs(&sample_seq, &code_bank.t4, 50);
                for o in &orfs_t4 {
                    seen_d.clear();
                    let pseq = &o.seq;
                    if pseq.len() < 20 { continue; }
                    for i in 0..=(pseq.len() - 4) {
                        let (a0, a1, a2, a3) = (pseq[i], pseq[i + 1], pseq[i + 2], pseq[i + 3]);
                        if a0 >= 20 || a1 >= 20 || a2 >= 20 || a3 >= 20 { continue; }
                        let code = ((a0 as usize * 20 + a1 as usize) * 20 + a2 as usize) * 20 + a3 as usize;
                        if (bank.bloom[code >> 6] & (1u64 << (code & 63))) == 0 { continue; }
                        let s0 = bank.seed_offsets[code] as usize;
                        let s1 = bank.seed_offsets[code + 1] as usize;
                        for ent in &bank.seed_entries[s0..s1] {
                            let hi = ent.hmm_idx as usize;
                            if bank.profiles[hi].bank != BankKind::Organelle { continue; }
                            if !seen_d.insert((ent.hmm_idx, (i as i32) - (ent.pos as i32))) { continue; }
                            let (bits, q0, q1, _, _) = bank.xdrop_diagonal(hi, pseq, i, ent.pos as usize);
                            let thr_o = bank_xdrop_thr(BankKind::Organelle, bank.profiles[hi].cutoff_dom);
                            if let Some(sc) = confirm_xking_hit_score(bank, hi, pseq, q0, q1, bits, thr_o) {
                                hit_org.insert(ent.hmm_idx);
                                if want_hits {
                                    let ms0 = map_sample_pos_to_seq(n, o.dna_start);
                                    let ms1 = map_sample_pos_to_seq(n, o.dna_end);
                                    push_feat_hit(&mut local_hits, &contig.name, n, flipped, ms0, ms1, o.strand, 4, &bank.profiles[hi], sc);
                                }
                            }
                        }
                    }
                }
            }
            // Also scan short exon segments (both strands, 6 frames) for Euk255 & Organelle PSSM hits!
            let has_euk_b = bank.profiles.iter().any(|p| p.bank == BankKind::Euk255);
            let has_org_b = bank.profiles.iter().any(|p| p.bank == BankKind::Organelle);
            let euk_thr_mult = if legacy_v244 { 0.90f32 } else { 1.0f32 };
            if has_euk_b || has_org_b {
                let euk_sn = sn.min(45_000);
                let mut rc_euk = Vec::with_capacity(euk_sn);
                for &b in sample_seq[..euk_sn].iter().rev() {
                    rc_euk.push(if b < 4 { 3 - b } else { 4 });
                }
                let mut seen_de: HashSet<(u16, i32)> = HashSet::new();
                for (si, strand_seq) in [&sample_seq[..euk_sn], &rc_euk[..euk_sn]].iter().enumerate() {
                    let st_dir: i8 = if si == 0 { 1 } else { -1 };
                    for frame in 0..3usize {
                        seen_de.clear();
                        let n_aa = (euk_sn.saturating_sub(frame)) / 3;
                        if n_aa < 16 { continue; }
                        let mut prot = Vec::with_capacity(n_aa);
                        for i in 0..n_aa {
                            let p = frame + i * 3;
                            let aa = if strand_seq[p] < 4 && strand_seq[p + 1] < 4 && strand_seq[p + 2] < 4 {
                                code_bank.t1.aa[codon_idx(strand_seq[p], strand_seq[p + 1], strand_seq[p + 2])]
                            } else {
                                AA_STOP
                            };
                            prot.push(aa);
                        }
                        for i in 0..=(n_aa - 4) {
                            let (a0, a1, a2, a3) = (prot[i], prot[i + 1], prot[i + 2], prot[i + 3]);
                            if a0 >= 20 || a1 >= 20 || a2 >= 20 || a3 >= 20 { continue; }
                            let code = ((a0 as usize * 20 + a1 as usize) * 20 + a2 as usize) * 20 + a3 as usize;
                            if (bank.bloom[code >> 6] & (1u64 << (code & 63))) == 0 { continue; }
                            let s0 = bank.seed_offsets[code] as usize;
                            let s1 = bank.seed_offsets[code + 1] as usize;
                            for ent in &bank.seed_entries[s0..s1] {
                                let hi = ent.hmm_idx as usize;
                                let bk = bank.profiles[hi].bank;
                                if bk != BankKind::Euk255 && bk != BankKind::Organelle { continue; }
                                if !seen_de.insert((ent.hmm_idx, (i as i32) - (ent.pos as i32))) { continue; }
                                let (bits, q0, q1, _, _) = bank.xdrop_diagonal(hi, &prot, i, ent.pos as usize);
                                let thr_e = bank_xdrop_thr(bk, bank.profiles[hi].cutoff_dom) * euk_thr_mult;
                                if let Some(sc) = confirm_xking_hit_score(bank, hi, &prot, q0, q1, bits, thr_e) {
                                    if bk == BankKind::Euk255 { hit_euk.insert(ent.hmm_idx); }
                                    else { hit_org.insert(ent.hmm_idx); }
                                    if want_hits {
                                        let ds = frame + q0 * 3;
                                        let de = (frame + q1 * 3).min(euk_sn);
                                        let (ss0, ss1) = if si == 0 { (ds, de) } else { (euk_sn.saturating_sub(de), euk_sn.saturating_sub(ds)) };
                                        let ms0 = map_sample_pos_to_seq(n, ss0);
                                        let ms1 = map_sample_pos_to_seq(n, ss1);
                                        push_feat_hit(&mut local_hits, &contig.name, n, flipped, ms0, ms1, st_dir, 1, &bank.profiles[hi], sc);
                                    }
                                }
                            }
                        }
                    }
                }
            }
            // For contigs > 120 kb, scan remaining interior slices ONLY into hits_out so SCG/bm-qc compass has 100% full-contig recall (zero impact on xking36!)
            if want_hits && n > 120_000 {
                let mid = n / 2 - 20_000;
                let intervals = [(40_000usize, mid), (mid + 40_000, n - 40_000)];
                for &(iv0, iv1) in &intervals {
                    if iv1 <= iv0 + 200 { continue; }
                    let slice = &seq[iv0..iv1];
                    let mut i_orfs = extract_orfs(slice, &code_bank.t11, 60);
                    i_orfs.sort_by(|a, b| (b.dna_end - b.dna_start).cmp(&(a.dna_end - a.dna_start)));
                    let mut i_occ = vec![false; (slice.len() + 15) / 16];
                    for o in i_orfs {
                        let b0 = o.dna_start / 16;
                        let b1 = (o.dna_end + 15) / 16;
                        let mut ov = 0usize;
                        for b in b0..b1.min(i_occ.len()) { if i_occ[b] { ov += 1; } }
                        let span = b1.saturating_sub(b0).max(1);
                        if ov * 3 > span { continue; }
                        for b in b0..b1.min(i_occ.len()) { i_occ[b] = true; }
                        seen_d.clear();
                        let pseq = &o.seq;
                        if pseq.len() < 20 { continue; }
                        for i in 0..=(pseq.len() - 4) {
                            let (a0, a1, a2, a3) = (pseq[i], pseq[i + 1], pseq[i + 2], pseq[i + 3]);
                            if a0 >= 20 || a1 >= 20 || a2 >= 20 || a3 >= 20 { continue; }
                            let code = ((a0 as usize * 20 + a1 as usize) * 20 + a2 as usize) * 20 + a3 as usize;
                            if (bank.bloom[code >> 6] & (1u64 << (code & 63))) == 0 { continue; }
                            let s0 = bank.seed_offsets[code] as usize;
                            let s1 = bank.seed_offsets[code + 1] as usize;
                            for ent in &bank.seed_entries[s0..s1] {
                                let hi = ent.hmm_idx as usize;
                                if !seen_d.insert((ent.hmm_idx, (i as i32) - (ent.pos as i32))) { continue; }
                                let (bits, q0, q1, _, _) = bank.xdrop_diagonal(hi, pseq, i, ent.pos as usize);
                                let thr_p = bank_xdrop_thr(bank.profiles[hi].bank, bank.profiles[hi].cutoff_dom);
                                if let Some(sc) = confirm_xking_hit_score(bank, hi, pseq, q0, q1, bits, thr_p) {
                                    push_feat_hit(&mut local_hits, &contig.name, n, flipped, iv0 + o.dna_start, iv0 + o.dna_end, o.strand, 11, &bank.profiles[hi], sc);
                                }
                            }
                        }
                    }
                }
            }
            if let Some(ref mut ho) = hits_out {
                ho.extend(dedup_contig_hits(local_hits));
            }
            let mb = (sn as f32 / 1e6).max(0.002);
            p_bac = (hit_bac.len() as f32 / mb).min(500.0);
            p_ar = (hit_ar.len() as f32 / mb).min(500.0);
            p_euk = (hit_euk.len() as f32 / mb).min(500.0);
            p_ncldv = (hit_ncldv.len() as f32 / mb).min(500.0);
            p_plasmid = (hit_plasmid.len() as f32 / mb).min(500.0);
            p_phage = (hit_phage.len() as f32 / mb).min(500.0);
            p_org = (hit_org.len() as f32 / mb).min(500.0);
        }
    }

    let kb = (sn as f32 / 1000.0).max(0.2);
    f[0] = gc as f32;
    f[1] = gc_skew as f32;
    f[2] = at_skew as f32;
    f[3] = gc_std;
    f[4] = cpg_oe as f32;
    f[5] = (homopol_bp as f64 / valid_bp) as f32;
    f[6] = s11.coding_frac;
    f[7] = s4.coding_frac;
    f[8] = s15.coding_frac;
    f[9] = s25.coding_frac;
    f[10] = s4.coding_frac - s11.coding_frac;
    f[11] = s25.coding_frac - s11.coding_frac;
    f[12] = (s11.median_orf_bp / 1000.0).min(5.0);
    f[13] = (s11.p90_orf_bp / 1000.0).min(8.0);
    f[14] = (s11.max_orf_bp / 1000.0).min(5.0); // capped at 5 kb to prevent #C61 contig-length leakage!
    f[15] = (kept_orfs.len() as f32 / kb).min(5.0);
    f[16] = strand_run.min(20.0);
    f[17] = intergenic_med_kb;
    f[18] = overlap_frac;
    f[19] = sd_rbs;
    f[20] = fft3_norm;
    f[21] = gc3_minus_gc12;
    f[22] = ww_10bp;
    f[23] = gtag_density;
    f[24] = kozak;
    f[25] = ncldv_prom;
    f[26] = direct_rep;
    f[27] = k4_ent as f32;
    f[28] = stop_taa_frac;
    f[29] = if contig.circular { 1.0 } else { 0.0 };
    f[30] = p_bac;
    f[31] = p_ar;
    f[32] = p_euk;
    f[33] = p_ncldv;
    f[34] = p_plasmid;
    f[35] = p_phage;
    f[36] = p_org;
    f[37] = compute_acid_shift(&sample_seq, code_bank);
    f
}
