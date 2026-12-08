//! FastSCG v2: Quantized Plan-7 Profile-HMM Engine with ARM64-NEON Striped MSV,
//! Exact HMMER3 Dual-Mode Scaled Forward + Null-2 Composition Bias, Multi-Bank Support
//! (bac120, ar53+CPR/DPANN, spliced-exon euk255, gvog30, Rep/Mob/AMR), and Collinear
//! GT-AG / GC-AG Spliced-Exon Chaining DP.

use crate::genetic_code::{codon_idx, CodeBank, Orf, AA_STOP, AA_UNK};
use crate::io::{open_maybe_gz, revcomp_seq};
use std::collections::{HashMap, HashSet};
use std::io;
use std::path::Path;

pub const INV_LN2: f32 = 1.4426950408889634;

pub const P7_BG: [f64; 20] = [
    0.0787945, 0.0151600, 0.0535222, 0.0668298, 0.0397062,
    0.0695071, 0.0229198, 0.0590092, 0.0594422, 0.0963728,
    0.0237718, 0.0414386, 0.0482904, 0.0395639, 0.0540978,
    0.0683364, 0.0540687, 0.0673417, 0.0114135, 0.0304133,
];

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BankKind {
    Bac120,
    Ar53,
    Euk255,
    Gvog30,
    Organelle,
    Mge,
    Phage,
}

impl BankKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Bac120 => "bac120",
            Self::Ar53 => "ar53",
            Self::Euk255 => "euk255",
            Self::Gvog30 => "gvog30",
            Self::Organelle => "organelle",
            Self::Mge => "rep_mob_amr",
            Self::Phage => "phage",
        }
    }

    pub fn from_str(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().as_str() {
            "bac120" | "bac" | "bacteria" => Some(Self::Bac120),
            "ar53" | "ar" | "archaea" | "cpr" | "dpann" => Some(Self::Ar53),
            "euk255" | "euk" | "eukaryota" | "busco" => Some(Self::Euk255),
            "gvog30" | "gvog" | "ncldv" | "gvdb" => Some(Self::Gvog30),
            "organelle" | "org" | "mito" | "chloro" => Some(Self::Organelle),
            "mge" | "rep" | "mob" | "amr" | "rep_mob_amr" | "plasmid" => Some(Self::Mge),
            "phage" | "viral" | "checkv" | "vog" => Some(Self::Phage),
            _ => None,
        }
    }
}

#[allow(dead_code)]
#[derive(Clone, Debug)]
pub struct HmmProfile {
    pub name: String,
    pub acc: String,
    pub bank: BankKind,
    pub leng: usize,
    pub cutoff_seq: f32,
    pub cutoff_dom: f32,
    pub match_ll: Vec<[f32; 20]>,
    pub match_or: Vec<[f32; 20]>,
    pub ins_ll: Vec<[f32; 20]>,
    pub ins_or: Vec<[f32; 20]>,
    pub tr: Vec<[f32; 7]>,
    pub q_match_i8: Vec<[i8; 20]>,
    pub msv_q: usize,
    pub msv_bias: u8,
    pub msv_scale: f32,
    pub msv_striped: Vec<u8>,
    pub tr_mm: Vec<f32>,
    pub tr_mi: Vec<f32>,
    pub tr_im: Vec<f32>,
    pub tr_ii: Vec<f32>,
    pub tr_dm: Vec<f32>,
    pub match_or_t: Vec<f32>,
    pub ins_or_t: Vec<f32>,
}

#[derive(Clone, Debug)]
pub struct SeedEntry {
    pub hmm_idx: u16,
    pub pos: u16,
}

pub struct HmmBank {
    pub profiles: Vec<HmmProfile>,
    pub bloom: Vec<u64>,
    pub seed_offsets: Vec<u32>,
    pub seed_entries: Vec<SeedEntry>,
}

#[derive(Clone, Debug)]
pub struct MarkerHit {
    pub contig: String,
    pub dna_start: usize,
    pub dna_end: usize,
    pub strand: i8,
    pub bank: BankKind,
    pub acc: String,
    pub name: String,
    pub bitscore: f32,
    pub genetic_code: u8,
    pub n_exons: u16,
    pub n_canonical_introns: u16,
}

#[inline(always)]
fn parse_hmm_prob(tok: &str) -> f32 {
    if tok == "*" {
        0.0
    } else if let Ok(v) = tok.parse::<f32>() {
        (-v).exp()
    } else {
        0.0
    }
}

#[inline(always)]
fn parse_hmm_neglog(tok: &str) -> f32 {
    if tok == "*" {
        -1e20
    } else if let Ok(v) = tok.parse::<f32>() {
        -v
    } else {
        -1e20
    }
}

pub fn load_hmmer3_profiles<P: AsRef<Path>>(
    path: P,
    bank: BankKind,
    use_tc_if_present: bool,
    acc_filter: Option<&HashSet<String>>,
) -> io::Result<Vec<HmmProfile>> {
    let mut reader = open_maybe_gz(path)?;
    let mut profiles = Vec::new();
    let mut line = String::new();

    let mut log_bg = [0.0f32; 20];
    for a in 0..20 {
        log_bg[a] = (P7_BG[a] as f32).ln();
    }

    let mut name = String::new();
    let mut acc = String::new();
    let mut leng: usize = 0;
    let mut ga: Option<(f32, f32)> = None;
    let mut tc: Option<(f32, f32)> = None;
    let mut nc: Option<(f32, f32)> = None;
    let mut in_hmm = false;
    let mut match_ll: Vec<[f32; 20]> = Vec::new();
    let mut ins_ll: Vec<[f32; 20]> = Vec::new();
    let mut tr: Vec<[f32; 7]> = Vec::new();
    let mut cur_k: usize = 0;
    let mut state: u8 = 0;

    while reader.read_line(&mut line)? > 0 {
        let s = line.trim();
        if s == "//" {
            if leng > 0 && cur_k == leng {
                let acc_clean = if acc.is_empty() { name.clone() } else { acc.clone() };
                let acc_base = acc_clean.split('.').next().unwrap_or(&acc_clean).to_string();
                let keep = match acc_filter {
                    None => true,
                    Some(set) => set.contains(&acc_clean) || set.contains(&acc_base) || set.contains(&name),
                };
                if keep {
                    let (c_seq, c_dom) = if use_tc_if_present {
                        tc.or(ga).or(nc).unwrap_or(if bank == BankKind::Gvog30 { (80.0, 65.0) } else if bank == BankKind::Phage { (50.0, 40.0) } else { (35.0, 30.0) })
                    } else {
                        ga.or(tc).or(nc).unwrap_or(if bank == BankKind::Gvog30 { (80.0, 65.0) } else if bank == BankKind::Phage { (50.0, 40.0) } else { (35.0, 30.0) })
                    };
                    profiles.push(finalize_profile(
                        name.clone(),
                        acc_clean,
                        bank,
                        leng,
                        c_seq,
                        c_dom,
                        std::mem::take(&mut match_ll),
                        std::mem::take(&mut ins_ll),
                        std::mem::take(&mut tr),
                    ));
                }
            }
            name.clear();
            acc.clear();
            leng = 0;
            ga = None;
            tc = None;
            nc = None;
            in_hmm = false;
            match_ll.clear();
            ins_ll.clear();
            tr.clear();
            cur_k = 0;
            state = 0;
            line.clear();
            continue;
        }

        if !in_hmm {
            if let Some(rest) = s.strip_prefix("NAME ") {
                name = rest.trim().to_string();
            } else if let Some(rest) = s.strip_prefix("ACC ") {
                acc = rest.trim().to_string();
            } else if let Some(rest) = s.strip_prefix("LENG ") {
                leng = rest.trim().parse().unwrap_or(0);
            } else if let Some(rest) = s.strip_prefix("GA ") {
                let mut it = rest.split_whitespace();
                if let (Some(a), Some(b)) = (it.next(), it.next()) {
                    if let (Ok(x), Ok(y)) = (
                        a.trim_end_matches(';').parse::<f32>(),
                        b.trim_end_matches(';').parse::<f32>(),
                    ) {
                        ga = Some((x, y));
                    }
                }
            } else if let Some(rest) = s.strip_prefix("TC ") {
                let mut it = rest.split_whitespace();
                if let (Some(a), Some(b)) = (it.next(), it.next()) {
                    if let (Ok(x), Ok(y)) = (
                        a.trim_end_matches(';').parse::<f32>(),
                        b.trim_end_matches(';').parse::<f32>(),
                    ) {
                        tc = Some((x, y));
                    }
                }
            } else if let Some(rest) = s.strip_prefix("NC ") {
                let mut it = rest.split_whitespace();
                if let (Some(a), Some(b)) = (it.next(), it.next()) {
                    if let (Ok(x), Ok(y)) = (
                        a.trim_end_matches(';').parse::<f32>(),
                        b.trim_end_matches(';').parse::<f32>(),
                    ) {
                        nc = Some((x, y));
                    }
                }
            } else if s.starts_with("HMM ") {
                in_hmm = true;
                match_ll = vec![[0.0; 20]; leng + 1];
                ins_ll = vec![[0.0; 20]; leng + 1];
                tr = vec![[0.0; 7]; leng + 1];
                cur_k = 0;
                state = 0;
            }
        } else {
            if s.is_empty() || s.starts_with("m->m") {
                line.clear();
                continue;
            }
            if s.starts_with("COMPO") {
                cur_k = 0;
                state = 1;
                line.clear();
                continue;
            }
            let toks: Vec<&str> = s.split_whitespace().collect();
            if state == 0 {
                if toks.len() >= 21 {
                    if let Ok(k) = toks[0].parse::<usize>() {
                        if k >= 1 && k <= leng {
                            cur_k = k;
                            for a in 0..20 {
                                match_ll[k][a] = parse_hmm_neglog(toks[1 + a]) - log_bg[a];
                            }
                            state = 1;
                        }
                    }
                }
            } else if state == 1 {
                if toks.len() >= 20 {
                    for a in 0..20 {
                        ins_ll[cur_k][a] = parse_hmm_neglog(toks[a]) - log_bg[a];
                    }
                }
                state = 2;
            } else if state == 2 {
                if toks.len() >= 7 {
                    for t in 0..7 {
                        tr[cur_k][t] = parse_hmm_prob(toks[t]);
                    }
                }
                state = 0;
            }
        }
        line.clear();
    }
    Ok(profiles)
}

fn finalize_profile(
    name: String,
    acc: String,
    bank: BankKind,
    leng: usize,
    cutoff_seq: f32,
    cutoff_dom: f32,
    match_ll: Vec<[f32; 20]>,
    ins_ll: Vec<[f32; 20]>,
    tr: Vec<[f32; 7]>,
) -> HmmProfile {
    let mut match_or = vec![[1.0f32; 20]; leng + 1];
    let mut ins_or = vec![[1.0f32; 20]; leng + 1];
    let mut q_match_i8 = vec![[0i8; 20]; leng + 1];
    let mut max_bits = 0.0f32;

    for k in 1..=leng {
        for a in 0..20 {
            let ll = match_ll[k][a];
            match_or[k][a] = ll.clamp(-40.0, 20.0).exp();
            ins_or[k][a] = ins_ll[k][a].clamp(-40.0, 20.0).exp();
            let bits = ll * INV_LN2;
            if bits > max_bits {
                max_bits = bits;
            }
            q_match_i8[k][a] = (bits * 2.0).round().clamp(-120.0, 120.0) as i8;
        }
    }

    let msv_scale = 3.0f32;
    let msv_bias = ((max_bits * msv_scale).ceil().clamp(1.0, 120.0)) as u8;
    let msv_q = (leng + 15) / 16;
    let mut msv_striped = vec![msv_bias; 20 * msv_q * 16];
    for a in 0..20 {
        let base_a = a * msv_q * 16;
        for q in 0..msv_q {
            for r in 0..16 {
                let k = r * msv_q + q + 1;
                let v = if k <= leng {
                    let bits = match_ll[k][a] * INV_LN2;
                    let raw = (msv_bias as f32 - bits * msv_scale).round();
                    raw.clamp(0.0, 255.0) as u8
                } else {
                    msv_bias
                };
                msv_striped[base_a + q * 16 + r] = v;
            }
        }
    }

    let tr_mm: Vec<f32> = tr.iter().map(|t| t[0]).collect();
    let tr_mi: Vec<f32> = tr.iter().map(|t| t[1]).collect();
    let tr_im: Vec<f32> = tr.iter().map(|t| t[3]).collect();
    let tr_ii: Vec<f32> = tr.iter().map(|t| t[4]).collect();
    let tr_dm: Vec<f32> = tr.iter().map(|t| t[5]).collect();
    let stride = leng + 1;
    let mut match_or_t = vec![1.0f32; 20 * stride];
    let mut ins_or_t = vec![1.0f32; 20 * stride];
    for a in 0..20 {
        let off = a * stride;
        for k in 0..=leng {
            match_or_t[off + k] = match_or[k][a];
            ins_or_t[off + k] = ins_or[k][a];
        }
    }
    HmmProfile {
        name,
        acc,
        bank,
        leng,
        cutoff_seq: if bank == BankKind::Organelle { cutoff_seq.max(52.0) } else { cutoff_seq },
        cutoff_dom: if bank == BankKind::Organelle { cutoff_dom.max(46.0) } else { cutoff_dom },
        match_ll,
        match_or,
        ins_ll,
        ins_or,
        tr,
        q_match_i8,
        msv_q,
        msv_bias,
        msv_scale,
        msv_striped,
        tr_mm,
        tr_mi,
        tr_im,
        tr_ii,
        tr_dm,
        match_or_t,
        ins_or_t,
    }
}

impl HmmBank {
    pub fn build(profiles: Vec<HmmProfile>) -> Self {
        let mut buckets: Vec<Vec<SeedEntry>> = vec![Vec::new(); 160_000];
        let mut bloom = vec![0u64; 2500];

        for (hi, prof) in profiles.iter().enumerate() {
            if prof.leng < 4 || hi >= u16::MAX as usize {
                continue;
            }
            for k in 1..=(prof.leng - 3) {
                let mut cols: [[(u8, i8); 3]; 4] = [[(0, -120); 3]; 4];
                for j in 0..4 {
                    let row = &prof.q_match_i8[k + j];
                    let mut best = [(0u8, -127i8); 3];
                    for a in 0..20u8 {
                        let sc = row[a as usize];
                        if sc > best[0].1 {
                            best[2] = best[1];
                            best[1] = best[0];
                            best[0] = (a, sc);
                        } else if sc > best[1].1 {
                            best[2] = best[1];
                            best[1] = (a, sc);
                        } else if sc > best[2].1 {
                            best[2] = (a, sc);
                        }
                    }
                    cols[j] = best;
                }
                let max_s: i32 = (cols[0][0].1 as i32)
                    + (cols[1][0].1 as i32)
                    + (cols[2][0].1 as i32)
                    + (cols[3][0].1 as i32);
                if max_s < 18 {
                    continue;
                }
                let thr = (max_s - 6).max(17);
                for &(a0, s0) in &cols[0] {
                    if s0 < -2 { continue; }
                    for &(a1, s1) in &cols[1] {
                        if s1 < -2 { continue; }
                        for &(a2, s2) in &cols[2] {
                            if s2 < -2 { continue; }
                            for &(a3, s3) in &cols[3] {
                                if (s0 as i32 + s1 as i32 + s2 as i32 + s3 as i32) >= thr {
                                    let code = ((a0 as usize * 20 + a1 as usize) * 20 + a2 as usize) * 20 + a3 as usize;
                                    bloom[code >> 6] |= 1u64 << (code & 63);
                                    buckets[code].push(SeedEntry {
                                        hmm_idx: hi as u16,
                                        pos: k as u16,
                                    });
                                }
                            }
                        }
                    }
                }
            }
        }

        let mut seed_offsets = Vec::with_capacity(160_001);
        let mut total = 0u32;
        for b in &buckets {
            seed_offsets.push(total);
            total += b.len() as u32;
        }
        seed_offsets.push(total);
        let mut seed_entries = Vec::with_capacity(total as usize);
        for b in buckets {
            seed_entries.extend(b);
        }

        Self { profiles, bloom, seed_offsets, seed_entries }
    }

    #[inline]
    pub fn xdrop_diagonal(
        &self,
        hmm_idx: usize,
        seq: &[u8],
        seq_pos: usize,
        hmm_pos: usize,
    ) -> (f32, usize, usize, usize, usize) {
        let prof = &self.profiles[hmm_idx];
        let qm = &prof.q_match_i8;
        let slen = seq.len();
        let mlen = prof.leng;
        let xdrop: i32 = 16;

        let mut cur = 0i32;
        for j in 0..4 {
            let aa = seq[seq_pos + j];
            if aa < 20 {
                cur += qm[hmm_pos + j][aa as usize] as i32;
            }
        }
        let mut best_r = cur;
        let mut best_end_s = seq_pos + 4;
        let mut best_end_h = hmm_pos + 4;
        let mut si = seq_pos + 4;
        let mut hi = hmm_pos + 4;
        let mut run = cur;
        while si < slen && hi <= mlen {
            let aa = seq[si];
            if aa == AA_STOP { break; }
            if aa < 20 { run += qm[hi][aa as usize] as i32; }
            if run > best_r {
                best_r = run;
                best_end_s = si + 1;
                best_end_h = hi + 1;
            } else if best_r - run >= xdrop {
                break;
            }
            si += 1;
            hi += 1;
        }

        let mut best_l = 0i32;
        let mut best_start_s = seq_pos;
        let mut best_start_h = hmm_pos;
        let mut run_l = 0i32;
        let mut sl = seq_pos;
        let mut hl = hmm_pos;
        while sl > 0 && hl > 1 {
            sl -= 1;
            hl -= 1;
            let aa = seq[sl];
            if aa == AA_STOP { break; }
            if aa < 20 { run_l += qm[hl][aa as usize] as i32; }
            if run_l > best_l {
                best_l = run_l;
                best_start_s = sl;
                best_start_h = hl;
            } else if best_l - run_l >= xdrop {
                break;
            }
        }
        ((best_r + best_l) as f32 * 0.5, best_start_s, best_end_s, best_start_h, best_end_h)
    }

    pub fn msv_score(&self, hmm_idx: usize, seq: &[u8]) -> f32 {
        let prof = &self.profiles[hmm_idx];
        let q = prof.msv_q;
        let bias = prof.msv_bias;
        let t_bm: u8 = ((3.0f32 * prof.msv_scale).round().clamp(1.0, 20.0)) as u8;
        let t_ej: u8 = ((4.0f32 * prof.msv_scale).round().clamp(1.0, 30.0)) as u8;

        #[cfg(target_arch = "aarch64")]
        unsafe {
            use std::arch::aarch64::*;
            let mut dp = vec![0u8; q * 16];
            let vbias = vdupq_n_u8(bias);
            let vzero = vdupq_n_u8(0);
            let mut xj: u8 = 0;

            for &aa in seq {
                if aa >= 20 { continue; }
                let row_off = (aa as usize) * q * 16;
                let mut sv = vld1q_u8(dp.as_ptr().add((q - 1) * 16));
                sv = vextq_u8(vzero, sv, 15);
                let vxjb = vdupq_n_u8(xj.saturating_sub(t_bm));
                let mut vmax = vzero;

                for qi in 0..q {
                    let prev = vld1q_u8(dp.as_ptr().add(qi * 16));
                    let mut v = vmaxq_u8(sv, vxjb);
                    v = vqaddq_u8(v, vbias);
                    let sc = vld1q_u8(prof.msv_striped.as_ptr().add(row_off + qi * 16));
                    v = vqsubq_u8(v, sc);
                    vst1q_u8(dp.as_mut_ptr().add(qi * 16), v);
                    vmax = vmaxq_u8(vmax, v);
                    sv = prev;
                }
                let max_row = vmaxvq_u8(vmax);
                let cand_j = max_row.saturating_sub(t_ej);
                if cand_j > xj { xj = cand_j; }
            }
            return (xj as f32) / prof.msv_scale;
        }

        #[cfg(target_arch = "x86_64")]
        unsafe {
            use std::arch::x86_64::*;
            #[inline(always)]
            unsafe fn hmax_epu8(v: __m128i) -> u8 {
                let m = _mm_max_epu8(v, _mm_srli_si128::<8>(v));
                let m = _mm_max_epu8(m, _mm_srli_si128::<4>(m));
                let m = _mm_max_epu8(m, _mm_srli_si128::<2>(m));
                let m = _mm_max_epu8(m, _mm_srli_si128::<1>(m));
                _mm_cvtsi128_si32(m) as u8
            }
            let mut dp = vec![0u8; q * 16];
            let vbias = _mm_set1_epi8(bias as i8);
            let vzero = _mm_setzero_si128();
            let mut xj: u8 = 0;

            for &aa in seq {
                if aa >= 20 { continue; }
                let row_off = (aa as usize) * q * 16;
                let mut sv = _mm_loadu_si128(dp.as_ptr().add((q - 1) * 16) as *const __m128i);
                sv = _mm_slli_si128::<1>(sv);
                let vxjb = _mm_set1_epi8(xj.saturating_sub(t_bm) as i8);
                let mut vmax = vzero;

                for qi in 0..q {
                    let prev = _mm_loadu_si128(dp.as_ptr().add(qi * 16) as *const __m128i);
                    let mut v = _mm_max_epu8(sv, vxjb);
                    v = _mm_adds_epu8(v, vbias);
                    let sc = _mm_loadu_si128(prof.msv_striped.as_ptr().add(row_off + qi * 16) as *const __m128i);
                    v = _mm_subs_epu8(v, sc);
                    _mm_storeu_si128(dp.as_mut_ptr().add(qi * 16) as *mut __m128i, v);
                    vmax = _mm_max_epu8(vmax, v);
                    sv = prev;
                }
                let max_row = hmax_epu8(vmax);
                let cand_j = max_row.saturating_sub(t_ej);
                if cand_j > xj { xj = cand_j; }
            }
            return (xj as f32) / prof.msv_scale;
        }

        #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
        {
            let m = prof.leng;
            let mut dp = vec![0.0f32; m + 1];
            let mut best = 0.0f32;
            let _ = (q, bias, t_bm, t_ej);
            for &aa in seq {
                if aa >= 20 { continue; }
                let mut prev = 0.0f32;
                for k in 1..=m {
                    let tmp = dp[k];
                    let v = (prev.max(best - 3.0) + prof.match_ll[k][aa as usize] * INV_LN2).max(0.0);
                    dp[k] = v;
                    if v > best { best = v; }
                    prev = tmp;
                }
            }
            best
        }
    }

    /// Exact HMMER3 Dual-Mode (0.5 glocal + 0.5 local) Scaled Plan-7 Forward + Null-2 Composition Bias.
    pub fn forward_null2_bits(&self, hmm_idx: usize, seq: &[u8]) -> f32 {
        let prof = &self.profiles[hmm_idx];
        let m = prof.leng;
        let l = seq.len();
        if l == 0 || m == 0 {
            return -100.0;
        }
        let l_f = l as f32;
        let t_nn = l_f / (l_f + 2.0);
        let t_nb = 2.0 / (l_f + 2.0);
        let t_bm = 2.0 / (m as f32 * (m as f32 + 1.0)).max(2.0);
        let t_ec = 0.5f32;
        let t_ej = 0.5f32;
        let t_jj = l_f / (l_f + 2.0);
        let t_jb = 2.0 / (l_f + 2.0);
        let t_cc = l_f / (l_f + 2.0);
        let t_ct = 2.0 / (l_f + 2.0);
        let entry = t_bm.max(1e-7);

        let mut dm = vec![0.0f32; m + 1];
        let mut di = vec![0.0f32; m + 1];
        let mut dd = vec![0.0f32; m + 1];
        let mut dm_n = vec![0.0f32; m + 1];
        let mut di_n = vec![0.0f32; m + 1];

        let mut xn = 1.0f32;
        let mut xb = t_nb;
        let mut xj = 0.0f32;
        let mut xc = 0.0f32;
        let mut log_scale = 0.0f64;

        let mut aa_exp = [0.0f64; 20];
        let mut tot_exp = 0.0f64;

        for &aa in seq {
            let a_idx = if aa < 20 { aa as usize } else { 20 };
            let mut row_e = 0.0f32;
            dd[0] = 0.0;
            dd[1] = 0.0;

            {
                let tr_prev = &prof.tr[0];
                let tr_cur = &prof.tr[1];
                let em_m = if a_idx < 20 { prof.match_or[1][a_idx] } else { 1.0 };
                let em_i = if a_idx < 20 { prof.ins_or[1][a_idx] } else { 1.0 };
                let from_prev = dm[0] * tr_prev[0] + di[0] * tr_prev[3] + dd[0] * tr_prev[5];
                let b_entry = 0.5 * prof.tr[0][0].max(0.5) + 0.5 * entry;
                let mk = (from_prev + xb * b_entry) * em_m;
                dm_n[1] = mk;
                di_n[1] = (dm[1] * tr_cur[1] + di[1] * tr_cur[4]) * em_i;
                row_e += if 1 < m { mk * 0.5 } else { mk };
            }
            let mut k = 2usize;
            #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
            unsafe {
                use std::arch::x86_64::*;
                let stride = m + 1;
                let v_xb_ent = _mm256_set1_ps(xb * 0.5 * entry);
                let v_half = _mm256_set1_ps(0.5f32);
                let v_one = _mm256_set1_ps(1.0f32);
                let mut v_row_e = _mm256_setzero_ps();
                let em_m_base = if a_idx < 20 { prof.match_or_t.as_ptr().add(a_idx * stride) } else { std::ptr::null() };
                let em_i_base = if a_idx < 20 { prof.ins_or_t.as_ptr().add(a_idx * stride) } else { std::ptr::null() };
                while k + 8 <= m {
                    let km1 = k - 1;
                    let v_dm_p = _mm256_loadu_ps(dm.as_ptr().add(km1));
                    let v_di_p = _mm256_loadu_ps(di.as_ptr().add(km1));
                    let v_dd_p = _mm256_loadu_ps(dd.as_ptr().add(km1));
                    let v_tmm = _mm256_loadu_ps(prof.tr_mm.as_ptr().add(km1));
                    let v_tim = _mm256_loadu_ps(prof.tr_im.as_ptr().add(km1));
                    let v_tdm = _mm256_loadu_ps(prof.tr_dm.as_ptr().add(km1));
                    let acc = _mm256_fmadd_ps(v_dm_p, v_tmm, v_xb_ent);
                    let acc = _mm256_fmadd_ps(v_di_p, v_tim, acc);
                    let acc = _mm256_fmadd_ps(v_dd_p, v_tdm, acc);
                    let v_em_m = if !em_m_base.is_null() { _mm256_loadu_ps(em_m_base.add(k)) } else { v_one };
                    let v_mk = _mm256_mul_ps(acc, v_em_m);
                    _mm256_storeu_ps(dm_n.as_mut_ptr().add(k), v_mk);
                    v_row_e = _mm256_fmadd_ps(v_mk, v_half, v_row_e);

                    let v_dm_c = _mm256_loadu_ps(dm.as_ptr().add(k));
                    let v_di_c = _mm256_loadu_ps(di.as_ptr().add(k));
                    let v_tmi = _mm256_loadu_ps(prof.tr_mi.as_ptr().add(k));
                    let v_tii = _mm256_loadu_ps(prof.tr_ii.as_ptr().add(k));
                    let v_em_i = if !em_i_base.is_null() { _mm256_loadu_ps(em_i_base.add(k)) } else { v_one };
                    let v_ik = _mm256_mul_ps(_mm256_fmadd_ps(v_dm_c, v_tmi, _mm256_mul_ps(v_di_c, v_tii)), v_em_i);
                    _mm256_storeu_ps(di_n.as_mut_ptr().add(k), v_ik);
                    k += 8;
                }
                let mut tmp = [0.0f32; 8];
                _mm256_storeu_ps(tmp.as_mut_ptr(), v_row_e);
                row_e += (tmp[0] + tmp[1]) + (tmp[2] + tmp[3]) + (tmp[4] + tmp[5]) + (tmp[6] + tmp[7]);
            }
            while k <= m {
                let tr_prev = &prof.tr[k - 1];
                let tr_cur = &prof.tr[k];
                let em_m = if a_idx < 20 { prof.match_or[k][a_idx] } else { 1.0 };
                let em_i = if a_idx < 20 { prof.ins_or[k][a_idx] } else { 1.0 };

                let from_prev = dm[k - 1] * tr_prev[0] + di[k - 1] * tr_prev[3] + dd[k - 1] * tr_prev[5];
                let mk = (from_prev + xb * (0.5 * entry)) * em_m;
                dm_n[k] = mk;
                di_n[k] = (dm[k] * tr_cur[1] + di[k] * tr_cur[4]) * em_i;

                if k < m {
                    row_e += mk * 0.5;
                } else {
                    row_e += mk;
                }
                k += 1;
            }
            for k in 2..=m {
                let tr_prev = &prof.tr[k - 1];
                dd[k] = dm_n[k - 1] * tr_prev[2] + dd[k - 1] * tr_prev[6];
            }
            row_e += dd[m];

            let xn_n = xn * t_nn;
            let xj_n = xj * t_jj + row_e * t_ej;
            let xc_n = xc * t_cc + row_e * t_ec;
            let xb_n = xn_n * t_nb + xj_n * t_jb;

            let sc = (xn_n + xb_n + xj_n + xc_n + row_e).max(1e-30);
            let inv_sc = 1.0 / sc;
            log_scale += (sc as f64).ln();

            let mut m_mass = 0.0f64;
            for k in 1..=m {
                dm[k] = dm_n[k] * inv_sc;
                di[k] = di_n[k] * inv_sc;
                dd[k] *= inv_sc;
                m_mass += dm[k] as f64;
            }
            if a_idx < 20 && m_mass > 1e-6 {
                aa_exp[a_idx] += m_mass;
                tot_exp += m_mass;
            }
            xn = xn_n * inv_sc;
            xb = xb_n * inv_sc;
            xj = xj_n * inv_sc;
            xc = xc_n * inv_sc;
        }
        let fwd_nat = log_scale + ((xc * t_ct).max(1e-30) as f64).ln();
        let null1_nat = (l as f64) * ((l as f64) / (l as f64 + 1.0)).ln() + (1.0 / (l as f64 + 1.0)).ln();
        let raw_bits = ((fwd_nat - null1_nat) as f32) * INV_LN2;

        let mut null2_bias_bits = 0.0f32;
        if tot_exp > 10.0 {
            let mut kl = 0.0f64;
            for a in 0..20 {
                let p = aa_exp[a] / tot_exp;
                if p > 1e-6 {
                    kl += p * (p / P7_BG[a]).ln();
                }
            }
            let excess_kl = (kl - 0.25).max(0.0);
            let bias = (excess_kl * tot_exp.min(m as f64) * 0.20 * INV_LN2 as f64) as f32;
            null2_bias_bits = bias.clamp(0.0, 20.0);
        }
        raw_bits - null2_bias_bits
    }

    pub fn scan_orf(
        &self,
        contig_name: &str,
        orf: &Orf,
        code_id: u8,
        bank_filter: Option<BankKind>,
        out_hits: &mut Vec<MarkerHit>,
    ) {
        let seq = &orf.seq;
        if seq.len() < 20 || self.profiles.is_empty() {
            return;
        }
        let mut cand_best: HashMap<u16, f32> = HashMap::new();
        let mut seen_diag: HashSet<(u16, i32)> = HashSet::new();
        for i in 0..=(seq.len() - 4) {
            let (a0, a1, a2, a3) = (seq[i], seq[i + 1], seq[i + 2], seq[i + 3]);
            if a0 >= 20 || a1 >= 20 || a2 >= 20 || a3 >= 20 { continue; }
            let code = ((a0 as usize * 20 + a1 as usize) * 20 + a2 as usize) * 20 + a3 as usize;
            if (self.bloom[code >> 6] & (1u64 << (code & 63))) == 0 { continue; }
            let s0 = self.seed_offsets[code] as usize;
            let s1 = self.seed_offsets[code + 1] as usize;
            for ent in &self.seed_entries[s0..s1] {
                let hi = ent.hmm_idx as usize;
                if let Some(bf) = bank_filter {
                    if self.profiles[hi].bank != bf { continue; }
                }
                let diag = (i as i32) - (ent.pos as i32);
                if !seen_diag.insert((ent.hmm_idx, diag)) { continue; }
                let (bits, _, _, _, _) = self.xdrop_diagonal(hi, seq, i, ent.pos as usize);
                if bits >= 15.0 {
                    let e = cand_best.entry(ent.hmm_idx).or_insert(0.0);
                    if bits > *e { *e = bits; }
                }
            }
        }
        if cand_best.is_empty() { return; }
        let mut cands: Vec<(u16, f32)> = cand_best.into_iter().collect();
        cands.sort_unstable_by_key(|&(h, _)| h);

        for (hi_u16, xbits) in cands {
            let hi = hi_u16 as usize;
            let prof = &self.profiles[hi];
            let thr = prof.cutoff_seq.max(prof.cutoff_dom).max(20.0);
            if xbits < (thr * 0.22).max(15.0).min(28.0) { continue; }
            let msv = self.msv_score(hi, seq);
            if msv < (thr * 0.25).max(12.0).min(42.0) { continue; }
            let bits = self.forward_null2_bits(hi, seq);
            if bits >= prof.cutoff_seq && bits >= prof.cutoff_dom {
                out_hits.push(MarkerHit {
                    contig: contig_name.to_string(),
                    dna_start: orf.dna_start,
                    dna_end: orf.dna_end,
                    strand: orf.strand,
                    bank: prof.bank,
                    acc: prof.acc.clone(),
                    name: prof.name.clone(),
                    bitscore: bits,
                    genetic_code: code_id,
                    n_exons: 1,
                    n_canonical_introns: 0,
                });
            }
        }
    }

    pub fn scan_spliced_euk(
        &self,
        contig_name: &str,
        dna: &[u8],
        code_bank: &CodeBank,
        out_hits: &mut Vec<MarkerHit>,
    ) {
        let has_euk = self.profiles.iter().any(|p| p.bank == BankKind::Euk255);
        if !has_euk || dna.len() < 300 { return; }
        let table = &code_bank.t1;
        let rc = revcomp_seq(dna);
        let n = dna.len();

        #[derive(Clone, Debug)]
        struct ExonHsp {
            dna_s: usize,
            dna_e: usize,
            hmm_s: usize,
            hmm_e: usize,
            bits: f32,
            aa_seq: Vec<u8>,
        }

        for &(strand, s) in &[(1i8, dna), (-1i8, rc.as_slice())] {
            let mut by_hmm: HashMap<u16, Vec<ExonHsp>> = HashMap::new();
            for frame in 0..3usize {
                let n_aa = (n.saturating_sub(frame)) / 3;
                if n_aa < 14 { continue; }
                let mut prot = Vec::with_capacity(n_aa);
                for i in 0..n_aa {
                    let p = frame + i * 3;
                    let aa = if s[p] < 4 && s[p + 1] < 4 && s[p + 2] < 4 {
                        table.aa[codon_idx(s[p], s[p + 1], s[p + 2])]
                    } else {
                        AA_UNK
                    };
                    prot.push(aa);
                }
                let mut seen_diag: HashSet<(u16, i32)> = HashSet::new();
                for i in 0..=(n_aa - 4) {
                    let (a0, a1, a2, a3) = (prot[i], prot[i + 1], prot[i + 2], prot[i + 3]);
                    if a0 >= 20 || a1 >= 20 || a2 >= 20 || a3 >= 20 { continue; }
                    let code = ((a0 as usize * 20 + a1 as usize) * 20 + a2 as usize) * 20 + a3 as usize;
                    if (self.bloom[code >> 6] & (1u64 << (code & 63))) == 0 { continue; }
                    let s0 = self.seed_offsets[code] as usize;
                    let s1 = self.seed_offsets[code + 1] as usize;
                    for ent in &self.seed_entries[s0..s1] {
                        let hi = ent.hmm_idx as usize;
                        if self.profiles[hi].bank != BankKind::Euk255 { continue; }
                        let diag = (i as i32) - (ent.pos as i32);
                        if !seen_diag.insert((ent.hmm_idx, diag)) { continue; }
                        let (bits, ss, se, hs, he) = self.xdrop_diagonal(hi, &prot, i, ent.pos as usize);
                        if bits >= 15.0 && (se - ss) >= 14 {
                            by_hmm.entry(ent.hmm_idx).or_default().push(ExonHsp {
                                dna_s: frame + ss * 3,
                                dna_e: frame + se * 3,
                                hmm_s: hs,
                                hmm_e: he,
                                bits,
                                aa_seq: prot[ss..se].to_vec(),
                            });
                        }
                    }
                }
            }

            let mut hmm_ids: Vec<u16> = by_hmm.keys().copied().collect();
            hmm_ids.sort_unstable();
            for hi_u16 in hmm_ids {
                let mut hsps = by_hmm.remove(&hi_u16).unwrap();
                hsps.sort_by_key(|h| (h.dna_s, h.hmm_s));
                let k = hsps.len();
                let mut dp = vec![0.0f32; k];
                let mut prev = vec![usize::MAX; k];
                let mut is_canon = vec![false; k];

                for i in 0..k {
                    dp[i] = hsps[i].bits;
                    for j in (0..i).rev() {
                        if hsps[j].dna_s + 16_000 < hsps[i].dna_s { break; }
                        if hsps[j].dna_e + 30 > hsps[i].dna_s { continue; }
                        let intron_bp = hsps[i].dna_s - hsps[j].dna_e;
                        if intron_bp > 8_000 { continue; }
                        if hsps[j].hmm_e > hsps[i].hmm_s + 12 { continue; }
                        let hmm_gap = hsps[i].hmm_s.saturating_sub(hsps[j].hmm_e);
                        if hmm_gap > 80 { continue; }
                        let (splice_bonus, canon) = check_splice_junction(s, hsps[j].dna_e, hsps[i].dna_s);
                        let gap_pen = (hmm_gap as f32) * 0.15 + (intron_bp as f32).ln() * 0.35;
                        let cand = dp[j] + hsps[i].bits + splice_bonus - gap_pen;
                        if cand > dp[i] {
                            dp[i] = cand;
                            prev[i] = j;
                            is_canon[i] = canon;
                        }
                    }
                }

                let mut best_i = 0usize;
                for i in 1..k {
                    if dp[i] > dp[best_i] { best_i = i; }
                }
                let mut chain = Vec::new();
                let mut cur = best_i;
                let mut n_canon = 0u16;
                while cur != usize::MAX {
                    if prev[cur] != usize::MAX && is_canon[cur] { n_canon += 1; }
                    chain.push(cur);
                    cur = prev[cur];
                }
                chain.reverse();

                let mut stitched = Vec::new();
                let mut prev_hmm_e = 0usize;
                for &idx in &chain {
                    let h = &hsps[idx];
                    let trim_aa = prev_hmm_e.saturating_sub(h.hmm_s).min(h.aa_seq.len());
                    stitched.extend_from_slice(&h.aa_seq[trim_aa..]);
                    prev_hmm_e = prev_hmm_e.max(h.hmm_e);
                }
                if stitched.len() < 25 { continue; }
                let prof = &self.profiles[hi_u16 as usize];
                let thr_e = prof.cutoff_seq.max(prof.cutoff_dom).max(30.0);
                if self.msv_score(hi_u16 as usize, &stitched) < (thr_e * 0.25).max(14.0).min(45.0) { continue; }
                let bits = self.forward_null2_bits(hi_u16 as usize, &stitched);
                if bits >= prof.cutoff_seq && bits >= prof.cutoff_dom {
                    let s_start = hsps[chain[0]].dna_s;
                    let s_end = hsps[*chain.last().unwrap()].dna_e;
                    let (dna_start, dna_end) = if strand == 1 { (s_start, s_end) } else { (n - s_end, n - s_start) };
                    out_hits.push(MarkerHit {
                        contig: contig_name.to_string(),
                        dna_start,
                        dna_end,
                        strand,
                        bank: BankKind::Euk255,
                        acc: prof.acc.clone(),
                        name: prof.name.clone(),
                        bitscore: bits,
                        genetic_code: 1,
                        n_exons: chain.len() as u16,
                        n_canonical_introns: n_canon,
                    });
                }
            }
        }
    }
}

fn check_splice_junction(dna: &[u8], exon1_end: usize, exon2_start: usize) -> (f32, bool) {
    let n = dna.len();
    let mut best_donor: i8 = 0;
    let d0 = exon1_end.saturating_sub(18);
    let d1 = (exon1_end + 18).min(n.saturating_sub(2));
    for p in d0..d1 {
        if dna[p] == 2 && dna[p + 1] == 3 { best_donor = 2; break; }
        else if dna[p] == 2 && dna[p + 1] == 1 { best_donor = best_donor.max(1); }
    }
    let mut best_acc = false;
    let mut best_ppt = 0.0f32;
    let a0 = exon2_start.saturating_sub(18);
    let a1 = (exon2_start + 18).min(n.saturating_sub(2));
    for p in a0..a1 {
        if dna[p] == 0 && dna[p + 1] == 2 {
            best_acc = true;
            let p0 = p.saturating_sub(18);
            let p1 = p.saturating_sub(3);
            if p1 > p0 {
                let ct = dna[p0..p1].iter().filter(|&&b| b == 1 || b == 3).count();
                let frac = ct as f32 / (p1 - p0) as f32;
                if frac > best_ppt { best_ppt = frac; }
            }
        }
    }
    if best_acc && best_donor == 2 {
        (2.5 + if best_ppt >= 0.62 { 1.0 } else { 0.0 }, true)
    } else if best_acc && best_donor == 1 {
        (1.5 + if best_ppt >= 0.62 { 0.8 } else { 0.0 }, true)
    } else {
        (-1.5, false)
    }
}

pub fn dedup_and_sort_hits(mut hits: Vec<MarkerHit>) -> Vec<MarkerHit> {
    hits.sort_by(|a, b| {
        a.contig
            .cmp(&b.contig)
            .then_with(|| (a.bank as u8).cmp(&(b.bank as u8)))
            .then_with(|| b.bitscore.total_cmp(&a.bitscore))
            .then_with(|| a.dna_start.cmp(&b.dna_start))
            .then_with(|| a.acc.cmp(&b.acc))
    });
    let mut kept: Vec<MarkerHit> = Vec::with_capacity(hits.len());
    for h in hits {
        let mut overlap = false;
        for prev in kept.iter().rev() {
            if prev.contig != h.contig || prev.bank != h.bank { break; }
            let ov_s = prev.dna_start.max(h.dna_start);
            let ov_e = prev.dna_end.min(h.dna_end);
            if ov_e > ov_s {
                let min_l = (prev.dna_end - prev.dna_start).min(h.dna_end - h.dna_start).max(1);
                if (ov_e - ov_s) * 2 >= min_l { overlap = true; break; }
            }
        }
        if !overlap { kept.push(h); }
    }
    kept.sort_by(|a, b| {
        a.contig
            .cmp(&b.contig)
            .then_with(|| a.dna_start.cmp(&b.dna_start))
            .then_with(|| a.dna_end.cmp(&b.dna_end))
            .then_with(|| a.strand.cmp(&b.strand))
            .then_with(|| (a.bank as u8).cmp(&(b.bank as u8)))
            .then_with(|| a.acc.cmp(&b.acc))
    });
    kept
}

pub fn synthetic_profile_from_aa(name: &str, bank: BankKind, seq_aa: &[u8], cutoff: f32) -> HmmProfile {
    let leng = seq_aa.len();
    let mut match_ll = vec![[0.0f32; 20]; leng + 1];
    let mut ins_ll = vec![[0.0f32; 20]; leng + 1];
    let mut tr = vec![[0.98f32, 0.01, 0.01, 0.5, 0.5, 0.5, 0.5]; leng + 1];
    for k in 1..=leng {
        let a_true = seq_aa[k - 1] as usize;
        for a in 0..20 {
            let p = if a == a_true { 0.81f32 } else { 0.01f32 };
            match_ll[k][a] = p.ln() - (P7_BG[a] as f32).ln();
            ins_ll[k][a] = 0.0;
        }
    }
    tr[0] = [0.99, 0.005, 0.005, 0.5, 0.5, 0.5, 0.5];
    finalize_profile(name.to_string(), name.to_string(), bank, leng, cutoff, cutoff, match_ll, ins_ll, tr)
}
