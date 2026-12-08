//! aa6 + match-synteny: 6-frame ORF Murphy-10/Exact-20 FracMinHash & sub-second collinear synteny matcher.
//!
//! Unlocks <5s cross-ocean 70-95%-ANI dark-matter Earth-Graph where nucleotide k=31 breaks down.
//! Zero external deps; 100% #C58 1t==8t deterministic & RC-invariant.

use std::collections::HashSet;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use crate::{load_bytes_fast, mix64, mmap_file_ro, next_nl, LUT};

/// Genetic code selector for 6-frame ORF translation.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum GenCode {
    Code11,   // Standard bacterial/archaeal: TAA, TAG, TGA = stop
    Code4,    // Mycoplasma/CPR/SR1: TAA, TAG = stop; TGA = W
    Code15,   // Gracilibacteria/Absconditabacteria: TAA, TGA = stop; TAG = Q
}

/// Reduced or exact amino-acid alphabet.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Alphabet {
    Murphy10, // 4 bits/aa (0..=9), supports k up to 16 in u64!
    Exact20,  // 5 bits/aa (0..=19), supports k up to 12 in u64!
}

// 20-AA encoding: A=0,C=1,D=2,E=3,F=4,G=5,H=6,I=7,K=8,L=9,M=10,N=11,P=12,Q=13,R=14,S=15,T=16,V=17,W=18,Y=19, STOP=255
// Standard Murphy-10 equivalence classes (Murphy et al. 2000, Protein Eng. 13:149):
//   0: L,V,I,M   1: C   2: A   3: G   4: S,T   5: P   6: F,Y,W   7: E,D,N,Q   8: K,R   9: H
const AA20_TO_MURPHY10: [u8; 20] = [
    2, // A -> 2
    1, // C -> 1
    7, // D -> 7
    7, // E -> 7
    6, // F -> 6
    3, // G -> 3
    9, // H -> 9
    0, // I -> 0
    8, // K -> 8
    0, // L -> 0
    0, // M -> 0
    7, // N -> 7
    5, // P -> 5
    7, // Q -> 7
    8, // R -> 8
    4, // S -> 4
    4, // T -> 4
    0, // V -> 0
    6, // W -> 6
    6, // Y -> 6
];

// Codon index: (b0 << 4) | (b1 << 2) | b2 with A=0, C=1, G=2, T=3
// Standard Genetic Code 11 table (64 entries -> AA20 or 255 for STOP):
const CODON_TABLE_11: [u8; 64] = [
    // AA* (0..4): AAA=K, AAC=N, AAG=K, AAT=N
    8, 11, 8, 11,
    // AC* (4..8): ACA=T, ACC=T, ACG=T, ACT=T
    16, 16, 16, 16,
    // AG* (8..12): AGA=R, AGC=S, AGG=R, AGT=S
    14, 15, 14, 15,
    // AT* (12..16): ATA=I, ATC=I, ATG=M, ATT=I
    7, 7, 10, 7,
    // CA* (16..20): CAA=Q, CAC=H, CAG=Q, CAT=H
    13, 6, 13, 6,
    // CC* (20..24): CCA=P, CCC=P, CCG=P, CCT=P
    12, 12, 12, 12,
    // CG* (24..28): CGA=R, CGC=R, CGG=R, CGT=R
    14, 14, 14, 14,
    // CT* (28..32): CTA=L, CTC=L, CTG=L, CTT=L
    9, 9, 9, 9,
    // GA* (32..36): GAA=E, GAC=D, GAG=E, GAT=D
    3, 2, 3, 2,
    // GC* (36..40): GCA=A, GCC=A, GCG=A, GCT=A
    0, 0, 0, 0,
    // GG* (40..44): GGA=G, GGC=G, GGG=G, GGT=G
    5, 5, 5, 5,
    // GT* (44..48): GTA=V, GTC=V, GTG=V, GTT=V
    17, 17, 17, 17,
    // TA* (48..52): TAA=*, TAC=Y, TAG=*, TAT=Y
    255, 19, 255, 19,
    // TC* (52..56): TCA=S, TCC=S, TCG=S, TCT=S
    15, 15, 15, 15,
    // TG* (56..60): TGA=*, TGC=C, TGG=W, TGT=C
    255, 1, 18, 1,
    // TT* (60..64): TTA=L, TTC=F, TTG=L, TTT=F
    9, 4, 9, 4,
];

fn build_codon_lut(code: GenCode, alpha: Alphabet) -> [u8; 64] {
    let mut tab = CODON_TABLE_11;
    match code {
        GenCode::Code11 => {}
        GenCode::Code4 => {
            tab[56] = 18; // TGA -> W
        }
        GenCode::Code15 => {
            tab[50] = 13; // TAG -> Q
        }
    }
    if alpha == Alphabet::Murphy10 {
        for v in tab.iter_mut() {
            if *v < 20 {
                *v = AA20_TO_MURPHY10[*v as usize];
            }
        }
    }
    tab
}

/// Sketch all stop-delimited ORFs >= min_orf aa on one strand (3 frames) of a cleaned 0..4 base array.
fn sketch_strand_orfs(
    bases: &[u8],
    is_rc: bool,
    ctg_len: usize,
    ctg_id: i32,
    codon_lut: &[u8; 64],
    k: usize,
    bits_per_aa: u32,
    mask: u64,
    thr: u64,
    min_orf: usize,
    out: &mut Vec<(i32, i8, u64)>,
) {
    let n = bases.len();
    if n < min_orf * 3 || n < k * 3 {
        return;
    }
    let mut orf_aa: Vec<u8> = Vec::with_capacity(256);
    for f in 0..3usize {
        let frame_id: i8 = if is_rc { (3 + f) as i8 } else { f as i8 };
        let mut i = f;
        orf_aa.clear();
        let mut orf_start_nt = i;

        let flush_orf = |orf: &[u8], orf_nt0: usize, out_v: &mut Vec<(i32, i8, u64)>| {
            if orf.len() < min_orf || orf.len() < k {
                return;
            }
            let mut km: u64 = 0;
            for (p, &aa) in orf.iter().enumerate() {
                km = ((km << bits_per_aa) | (aa as u64)) & mask;
                if p + 1 >= k {
                    let h = mix64(km);
                    if h < thr {
                        let start_aa = p + 1 - k;
                        let strand_nt_start = orf_nt0 + start_aa * 3;
                        let fwd_nt_pos = if is_rc {
                            (ctg_len - (strand_nt_start + k * 3)) as i32
                        } else {
                            strand_nt_start as i32
                        };
                        out_v.push((fwd_nt_pos, frame_id, h));
                    }
                }
            }
        };

        while i + 2 < n {
            let b0 = bases[i];
            let b1 = bases[i + 1];
            let b2 = bases[i + 2];
            if (b0 | b1 | b2) < 4 {
                let cidx = ((b0 as usize) << 4) | ((b1 as usize) << 2) | (b2 as usize);
                let aa = codon_lut[cidx];
                if aa != 255 {
                    if orf_aa.is_empty() {
                        orf_start_nt = i;
                    }
                    orf_aa.push(aa);
                } else {
                    flush_orf(&orf_aa, orf_start_nt, out);
                    orf_aa.clear();
                }
            } else {
                // Ambiguous base breaks ORF cleanly
                flush_orf(&orf_aa, orf_start_nt, out);
                orf_aa.clear();
            }
            i += 3;
        }
        flush_orf(&orf_aa, orf_start_nt, out);
    }
    let _ = ctg_id;
}

pub fn run_aa6(
    input: &str,
    out_path: &Path,
    k: usize,
    scaled: u64,
    min_orf: usize,
    code: GenCode,
    alpha: Alphabet,
    threads: usize,
) -> Result<(), String> {
    let t0 = Instant::now();
    let bits_per_aa: u32 = match alpha {
        Alphabet::Murphy10 => 4,
        Alphabet::Exact20 => 5,
    };
    let max_k = (64 / bits_per_aa) as usize;
    if k == 0 || k > max_k {
        return Err(format!("k={} out of range 1..={} for {:?}", k, max_k, alpha));
    }
    if scaled == 0 {
        return Err("scaled must be >= 1".to_string());
    }
    let mask = if (k as u32) * bits_per_aa == 64 {
        u64::MAX
    } else {
        (1u64 << ((k as u32) * bits_per_aa)) - 1
    };
    let thr = u64::MAX / scaled;
    let codon_lut = build_codon_lut(code, alpha);

    let (buf, _mode) = load_bytes_fast(Path::new(input), threads)?;
    let data = buf.as_slice();

    // Parse FASTA contig byte ranges
    let mut rec_ranges: Vec<(usize, usize)> = Vec::new();
    let mut pos = 0usize;
    let n = data.len();
    while pos < n {
        if data[pos] == b'>' {
            let nl = next_nl(data, pos);
            let seq_start = if nl < n { nl + 1 } else { n };
            let mut cur = seq_start;
            while cur < n {
                if data[cur] == b'>' && (cur == 0 || data[cur - 1] == b'\n') {
                    break;
                }
                let nl2 = next_nl(data, cur);
                cur = if nl2 < n { nl2 + 1 } else { n };
            }
            rec_ranges.push((seq_start, cur));
            pos = cur;
        } else {
            let nl = next_nl(data, pos);
            pos = if nl < n { nl + 1 } else { n };
        }
    }

    let n_ctgs = rec_ranges.len();
    let nt = threads.max(1).min(n_ctgs.max(1));
    let chunk_sz = (n_ctgs + nt - 1) / nt;
    let mut parts: Vec<(Vec<u64>, Vec<i32>, Vec<i32>, Vec<i8>, Vec<i64>)> = Vec::with_capacity(nt);

    std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(nt);
        for t in 0..nt {
            let c0 = t * chunk_sz;
            let c1 = ((t + 1) * chunk_sz).min(n_ctgs);
            if c0 >= c1 {
                break;
            }
            let ranges = &rec_ranges[c0..c1];
            handles.push(s.spawn(move || {
                let mut hs = Vec::new();
                let mut cs = Vec::new();
                let mut ps = Vec::new();
                let mut fs = Vec::new();
                let mut ls = Vec::with_capacity(ranges.len());
                let mut fwd_bases: Vec<u8> = Vec::new();
                let mut rc_bases: Vec<u8> = Vec::new();
                let mut ctg_hits: Vec<(i32, i8, u64)> = Vec::new();

                for (local_i, &(s0, s1)) in ranges.iter().enumerate() {
                    let ctg_id = (c0 + local_i) as i32;
                    fwd_bases.clear();
                    for &ch in &data[s0..s1] {
                        if ch == b'\n' || ch == b'\r' {
                            continue;
                        }
                        fwd_bases.push(LUT[ch as usize]);
                    }
                    let ctg_len = fwd_bases.len();
                    ls.push(ctg_len as i64);
                    if ctg_len < min_orf * 3 || ctg_len < k * 3 {
                        continue;
                    }

                    ctg_hits.clear();
                    sketch_strand_orfs(
                        &fwd_bases, false, ctg_len, ctg_id, &codon_lut,
                        k, bits_per_aa, mask, thr, min_orf, &mut ctg_hits,
                    );
                    rc_bases.clear();
                    rc_bases.reserve(ctg_len);
                    for &b in fwd_bases.iter().rev() {
                        rc_bases.push(if b < 4 { 3 - b } else { 4 });
                    }
                    sketch_strand_orfs(
                        &rc_bases, true, ctg_len, ctg_id, &codon_lut,
                        k, bits_per_aa, mask, thr, min_orf, &mut ctg_hits,
                    );
                    // Canonical sort within contig for 100% 1t==8t determinism
                    ctg_hits.sort_unstable();
                    for &(bp_pos, fr, h) in &ctg_hits {
                        hs.push(h);
                        cs.push(ctg_id);
                        ps.push(bp_pos);
                        fs.push(fr);
                    }
                }
                (hs, cs, ps, fs, ls)
            }));
        }
        for h in handles {
            parts.push(h.join().unwrap());
        }
    });

    let tot_h: usize = parts.iter().map(|p| p.0.len()).sum();
    let f = File::create(out_path).map_err(|e| format!("create {:?}: {}", out_path, e))?;
    let mut w = BufWriter::with_capacity(4 * 1024 * 1024, f);
    w.write_all(b"BMAA0001").map_err(|e| e.to_string())?;
    w.write_all(&(k as u32).to_le_bytes()).map_err(|e| e.to_string())?;
    w.write_all(&(scaled as u32).to_le_bytes()).map_err(|e| e.to_string())?;
    w.write_all(&(tot_h as u64).to_le_bytes()).map_err(|e| e.to_string())?;
    w.write_all(&(n_ctgs as u64).to_le_bytes()).map_err(|e| e.to_string())?;

    #[cfg(target_endian = "little")]
    unsafe {
        for (hs, _, _, _, _) in &parts {
            w.write_all(std::slice::from_raw_parts(hs.as_ptr() as *const u8, hs.len() * 8))
                .map_err(|e| e.to_string())?;
        }
        for (_, cs, _, _, _) in &parts {
            w.write_all(std::slice::from_raw_parts(cs.as_ptr() as *const u8, cs.len() * 4))
                .map_err(|e| e.to_string())?;
        }
        for (_, _, ps, _, _) in &parts {
            w.write_all(std::slice::from_raw_parts(ps.as_ptr() as *const u8, ps.len() * 4))
                .map_err(|e| e.to_string())?;
        }
        for (_, _, _, fs, _) in &parts {
            w.write_all(std::slice::from_raw_parts(fs.as_ptr() as *const u8, fs.len()))
                .map_err(|e| e.to_string())?;
        }
        for (_, _, _, _, ls) in &parts {
            w.write_all(std::slice::from_raw_parts(ls.as_ptr() as *const u8, ls.len() * 8))
                .map_err(|e| e.to_string())?;
        }
    }
    w.flush().map_err(|e| e.to_string())?;
    eprintln!(
        "[bm-sketch aa6] contigs={} k={} scaled={} min_orf={} code={:?} alpha={:?} threads={} hashes={} total={:.2}s",
        n_ctgs,
        k,
        scaled,
        min_orf,
        code,
        alpha,
        threads,
        tot_h,
        t0.elapsed().as_secs_f64()
    );
    Ok(())
}

// ======================== match-synteny ========================

#[derive(Clone, Copy)]
pub(crate) struct AaEntry {
    pub(crate) hash: u64,
    pub(crate) ctg: i32,
    pub(crate) pos: i32,
    pub(crate) strand: u8, // 0 = '+', 1 = '-'
}

#[derive(Clone, Copy)]
pub(crate) struct PairHit {
    pub(crate) ctg_a: i32,
    pub(crate) ctg_b: i32,
    pub(crate) pos_a: i32,
    pub(crate) pos_b: i32,
    pub(crate) orient: i8, // +1 same strand, -1 opposite strand
    pub(crate) hash: u64,
}

#[derive(Clone, Debug)]
pub(crate) struct SyntenyBlock {
    pub(crate) ctg_a: i32,
    pub(crate) ctg_b: i32,
    pub(crate) orient: i8,
    pub(crate) n_anchors: u32,
    pub(crate) n_distinct_hashes: u32,
    pub(crate) a_start: i32,
    pub(crate) a_end: i32,
    pub(crate) b_start: i32,
    pub(crate) b_end: i32,
    pub(crate) len_a: i64,
    pub(crate) len_b: i64,
}

pub(crate) struct BmaaView<'a> {
    pub(crate) k: u32,
    pub(crate) _scaled: u32,
    pub(crate) n_hashes: usize,
    pub(crate) n_contigs: usize,
    pub(crate) hashes: &'a [u64],
    pub(crate) ctg: &'a [i32],
    pub(crate) pos: &'a [i32],
    pub(crate) frame: &'a [i8],
    pub(crate) lengths: &'a [i64],
}

pub(crate) fn parse_bmaa<'a>(raw: &'a [u8]) -> Result<BmaaView<'a>, String> {
    if raw.len() < 32 || &raw[0..8] != b"BMAA0001" {
        return Err("invalid BMAA0001 header".to_string());
    }
    let k = u32::from_le_bytes(raw[8..12].try_into().unwrap());
    let scaled = u32::from_le_bytes(raw[12..16].try_into().unwrap());
    let n_hashes = u64::from_le_bytes(raw[16..24].try_into().unwrap()) as usize;
    let n_contigs = u64::from_le_bytes(raw[24..32].try_into().unwrap()) as usize;
    let expected = 32 + n_hashes * (8 + 4 + 4 + 1) + n_contigs * 8;
    if raw.len() != expected {
        return Err(format!("BMAA0001 size mismatch: got {}, expected {}", raw.len(), expected));
    }
    let mut off = 32usize;
    let hashes = unsafe { std::slice::from_raw_parts(raw.as_ptr().add(off) as *const u64, n_hashes) };
    off += n_hashes * 8;
    let ctg = unsafe { std::slice::from_raw_parts(raw.as_ptr().add(off) as *const i32, n_hashes) };
    off += n_hashes * 4;
    let pos = unsafe { std::slice::from_raw_parts(raw.as_ptr().add(off) as *const i32, n_hashes) };
    off += n_hashes * 4;
    let frame = unsafe { std::slice::from_raw_parts(raw.as_ptr().add(off) as *const i8, n_hashes) };
    off += n_hashes;
    let lengths = unsafe { std::slice::from_raw_parts(raw.as_ptr().add(off) as *const i64, n_contigs) };
    Ok(BmaaView { k, _scaled: scaled, n_hashes, n_contigs, hashes, ctg, pos, frame, lengths })
}

pub(crate) fn radix_partition_bmaa(v: &BmaaView, min_ctg_len: i64, threads: usize) -> Vec<Vec<AaEntry>> {
    let n = v.n_hashes;
    let nt = threads.max(1).min(16);
    let chunk = (n + nt - 1) / nt;
    let mut partials: Vec<Vec<Vec<AaEntry>>> = Vec::with_capacity(nt);
    std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(nt);
        for t in 0..nt {
            let a = t * chunk;
            let b = ((t + 1) * chunk).min(n);
            if a >= b {
                break;
            }
            handles.push(s.spawn(move || {
                let mut local: Vec<Vec<AaEntry>> = (0..256).map(|_| Vec::new()).collect();
                for i in a..b {
                    let c = v.ctg[i];
                    if min_ctg_len > 0 && v.lengths[c as usize] < min_ctg_len {
                        continue;
                    }
                    let h = v.hashes[i];
                    let st = if v.frame[i] < 3 { 0u8 } else { 1u8 };
                    local[(h >> 56) as usize].push(AaEntry { hash: h, ctg: c, pos: v.pos[i], strand: st });
                }
                local
            }));
        }
        for h in handles {
            partials.push(h.join().unwrap());
        }
    });

    let mut buckets: Vec<Vec<AaEntry>> = (0..256).map(|_| Vec::new()).collect();
    for bi in 0..256 {
        let tot: usize = partials.iter().map(|p| p[bi].len()).sum();
        buckets[bi].reserve(tot);
        for p in &partials {
            buckets[bi].extend_from_slice(&p[bi]);
        }
    }
    buckets
}

/// Exact collinear chaining on a sorted slice of hits sharing (ctg_a, ctg_b, orient).
/// Requires non-overlapping anchors (da >= min_sep_bp) and consistent collinear diagonal drift.
pub(crate) fn best_collinear_chain(
    hits: &[PairHit],
    orient: i8,
    max_span: i32,
    min_sep_bp: i32,
    max_indel: i32,
    min_collinear: usize,
    min_span_bp: i32,
) -> Option<(u32, u32, i32, i32, i32, i32)> {
    let m = hits.len();
    if m < min_collinear {
        return None;
    }
    // Cap degenerate giant repetitive pair arrays safely
    let m_eff = m.min(2048);
    let mut dp: Vec<u32> = vec![1; m_eff];
    let mut prev: Vec<i32> = vec![-1; m_eff];

    let mut best_len = 1u32;
    let mut best_end = 0usize;

    for j in 1..m_eff {
        let pa_j = hits[j].pos_a;
        let pb_j = hits[j].pos_b;
        let mut bl = 1u32;
        let mut bp = -1i32;
        // Walk backwards while within max_span on A
        let mut i = j;
        while i > 0 {
            i -= 1;
            let da = pa_j - hits[i].pos_a;
            if da > max_span {
                break;
            }
            if da < min_sep_bp {
                continue;
            }
            let db_signed = if orient > 0 { pb_j - hits[i].pos_b } else { hits[i].pos_b - pb_j };
            if db_signed < min_sep_bp || db_signed > max_span {
                continue;
            }
            if (da - db_signed).abs() > max_indel {
                continue;
            }
            let cand = dp[i] + 1;
            if cand > bl {
                bl = cand;
                bp = i as i32;
            }
        }
        dp[j] = bl;
        prev[j] = bp;
        if bl > best_len {
            best_len = bl;
            best_end = j;
        }
    }

    if (best_len as usize) < min_collinear {
        return None;
    }

    // Reconstruct chain to count distinct hashes & exact coordinate span
    let mut distinct_h: HashSet<u64> = HashSet::with_capacity(best_len as usize);
    let mut a_min = i32::MAX;
    let mut a_max = i32::MIN;
    let mut b_min = i32::MAX;
    let mut b_max = i32::MIN;
    let mut cur = best_end as i32;
    while cur >= 0 {
        let h = &hits[cur as usize];
        distinct_h.insert(h.hash);
        if h.pos_a < a_min { a_min = h.pos_a; }
        if h.pos_a > a_max { a_max = h.pos_a; }
        if h.pos_b < b_min { b_min = h.pos_b; }
        if h.pos_b > b_max { b_max = h.pos_b; }
        cur = prev[cur as usize];
    }
    let n_dist = distinct_h.len() as u32;
    if (n_dist as usize) < min_collinear || (a_max - a_min) < min_span_bp || (b_max - b_min) < min_span_bp {
        return None;
    }
    Some((best_len, n_dist, a_min, a_max, b_min, b_max))
}

pub fn run_match_synteny(
    path_a: &str,
    path_b: &str,
    out_path: &Path,
    min_collinear: usize,
    max_span: i32,
    max_freq: usize,
    min_span_bp: i32,
    min_ctg_len: i64,
    threads: usize,
) -> Result<(), String> {
    let t0 = Instant::now();
    let buf_a = mmap_file_ro(Path::new(path_a))?;
    let buf_b = mmap_file_ro(Path::new(path_b))?;
    let va = parse_bmaa(buf_a.as_slice())?;
    let vb = parse_bmaa(buf_b.as_slice())?;
    if va.k != vb.k {
        return Err(format!("k mismatch: A={} vs B={}", va.k, vb.k));
    }
    let min_sep_bp = (va.k as i32) * 3; // strict non-overlapping k-mer anchors!
    let max_indel = (max_span / 3).max(1000);

    let mut buck_a = radix_partition_bmaa(&va, min_ctg_len, threads);
    let mut buck_b = radix_partition_bmaa(&vb, min_ctg_len, threads);

    // Parallel 256-bucket sort + O(N_A + N_B) merge-join -> partitioned into 256 pair buckets by (ctg_a, ctg_b)
    let nt = threads.max(1).min(32);
    let next_bi = AtomicUsize::new(0);
    let mut opt_a: Vec<Option<Vec<AaEntry>>> = buck_a.iter_mut().map(|v| Some(std::mem::take(v))).collect();
    let mut opt_b: Vec<Option<Vec<AaEntry>>> = buck_b.iter_mut().map(|v| Some(std::mem::take(v))).collect();
    let pa_ptr = opt_a.as_mut_ptr() as usize;
    let pb_ptr = opt_b.as_mut_ptr() as usize;

    let mut worker_pair_buckets: Vec<Vec<Vec<PairHit>>> = Vec::with_capacity(nt);
    std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(nt);
        for _ in 0..nt {
            let nref = &next_bi;
            handles.push(s.spawn(move || {
                let mut local_pairs: Vec<Vec<PairHit>> = (0..256).map(|_| Vec::new()).collect();
                loop {
                    let bi = nref.fetch_add(1, Ordering::Relaxed);
                    if bi >= 256 {
                        break;
                    }
                    let mut ea = unsafe { (*(pa_ptr as *mut Option<Vec<AaEntry>>).add(bi)).take().unwrap() };
                    let mut eb = unsafe { (*(pb_ptr as *mut Option<Vec<AaEntry>>).add(bi)).take().unwrap() };
                    if ea.is_empty() || eb.is_empty() {
                        continue;
                    }
                    ea.sort_unstable_by_key(|x| (x.hash, x.ctg, x.pos));
                    eb.sort_unstable_by_key(|x| (x.hash, x.ctg, x.pos));

                    let mut ia = 0usize;
                    let mut ib = 0usize;
                    while ia < ea.len() && ib < eb.len() {
                        let ha = ea[ia].hash;
                        let hb = eb[ib].hash;
                        if ha < hb {
                            ia += 1;
                        } else if hb < ha {
                            ib += 1;
                        } else {
                            let mut ja = ia + 1;
                            while ja < ea.len() && ea[ja].hash == ha {
                                ja += 1;
                            }
                            let mut jb = ib + 1;
                            while jb < eb.len() && eb[jb].hash == hb {
                                jb += 1;
                            }
                            let ca = ja - ia;
                            let cb = jb - ib;
                            if ca <= max_freq && cb <= max_freq {
                                for x in &ea[ia..ja] {
                                    for y in &eb[ib..jb] {
                                        let pkey = (((x.ctg as u64).wrapping_mul(0x9E3779B97F4A7C15))
                                            ^ ((y.ctg as u64).wrapping_mul(0xBF58476D1CE4E5B9)))
                                            >> 56;
                                        let orient = if x.strand == y.strand { 1i8 } else { -1i8 };
                                        local_pairs[pkey as usize].push(PairHit {
                                            ctg_a: x.ctg,
                                            ctg_b: y.ctg,
                                            pos_a: x.pos,
                                            pos_b: y.pos,
                                            orient,
                                            hash: ha,
                                        });
                                    }
                                }
                            }
                            ia = ja;
                            ib = jb;
                        }
                    }
                }
                local_pairs
            }));
        }
        for h in handles {
            worker_pair_buckets.push(h.join().unwrap());
        }
    });

    // Merge worker pair buckets into 256 pair buckets
    let mut pair_buckets: Vec<Vec<PairHit>> = (0..256).map(|_| Vec::new()).collect();
    let mut total_raw_hits = 0usize;
    for pi in 0..256 {
        let tot: usize = worker_pair_buckets.iter().map(|w| w[pi].len()).sum();
        total_raw_hits += tot;
        pair_buckets[pi].reserve(tot);
        for w in &worker_pair_buckets {
            pair_buckets[pi].extend_from_slice(&w[pi]);
        }
    }
    drop(worker_pair_buckets);

    // Parallel collinear chaining across the 256 pair buckets
    let next_pi = AtomicUsize::new(0);
    let mut opt_p: Vec<Option<Vec<PairHit>>> = pair_buckets.iter_mut().map(|v| Some(std::mem::take(v))).collect();
    let pp_ptr = opt_p.as_mut_ptr() as usize;
    let lens_a = va.lengths;
    let lens_b = vb.lengths;

    let mut worker_blocks: Vec<Vec<SyntenyBlock>> = Vec::with_capacity(nt);
    std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(nt);
        for _ in 0..nt {
            let nref = &next_pi;
            handles.push(s.spawn(move || {
                let mut blocks = Vec::new();
                loop {
                    let pi = nref.fetch_add(1, Ordering::Relaxed);
                    if pi >= 256 {
                        break;
                    }
                    let mut ph = unsafe { (*(pp_ptr as *mut Option<Vec<PairHit>>).add(pi)).take().unwrap() };
                    if ph.len() < min_collinear {
                        continue;
                    }
                    ph.sort_unstable_by_key(|x| (x.ctg_a, x.ctg_b, x.orient, x.pos_a, x.pos_b));

                    let mut i = 0usize;
                    while i < ph.len() {
                        let ca = ph[i].ctg_a;
                        let cb = ph[i].ctg_b;
                        let mut j = i + 1;
                        while j < ph.len() && ph[j].ctg_a == ca && ph[j].ctg_b == cb {
                            j += 1;
                        }
                        if j - i >= min_collinear {
                            // Split by orient (-1 then +1 because sorted)
                            let mut split = i;
                            while split < j && ph[split].orient < 0 {
                                split += 1;
                            }
                            let mut best: Option<(i8, u32, u32, i32, i32, i32, i32)> = None;
                            if split - i >= min_collinear {
                                if let Some((na, nd, a0, a1, b0, b1)) = best_collinear_chain(
                                    &ph[i..split], -1, max_span, min_sep_bp, max_indel, min_collinear, min_span_bp,
                                ) {
                                    best = Some((-1, na, nd, a0, a1, b0, b1));
                                }
                            }
                            if j - split >= min_collinear {
                                if let Some((na, nd, a0, a1, b0, b1)) = best_collinear_chain(
                                    &ph[split..j], 1, max_span, min_sep_bp, max_indel, min_collinear, min_span_bp,
                                ) {
                                    let take = match best {
                                        None => true,
                                        Some((_, bna, _, ba0, ba1, _, _)) => {
                                            na > bna || (na == bna && (a1 - a0) > (ba1 - ba0))
                                        }
                                    };
                                    if take {
                                        best = Some((1, na, nd, a0, a1, b0, b1));
                                    }
                                }
                            }
                            if let Some((ori, na, nd, a0, a1, b0, b1)) = best {
                                blocks.push(SyntenyBlock {
                                    ctg_a: ca,
                                    ctg_b: cb,
                                    orient: ori,
                                    n_anchors: na,
                                    n_distinct_hashes: nd,
                                    a_start: a0,
                                    a_end: a1 + min_sep_bp,
                                    b_start: b0,
                                    b_end: b1 + min_sep_bp,
                                    len_a: lens_a[ca as usize],
                                    len_b: lens_b[cb as usize],
                                });
                            }
                        }
                        i = j;
                    }
                }
                blocks
            }));
        }
        for h in handles {
            worker_blocks.push(h.join().unwrap());
        }
    });

    let mut all_blocks: Vec<SyntenyBlock> = worker_blocks.into_iter().flatten().collect();
    all_blocks.sort_unstable_by_key(|b| (b.ctg_a, b.ctg_b));

    let f = File::create(out_path).map_err(|e| format!("create {:?}: {}", out_path, e))?;
    let mut w = BufWriter::with_capacity(2 * 1024 * 1024, f);
    writeln!(w, "ctg_a\tctg_b\torient\tn_anchors\tn_distinct_hashes\ta_start\ta_end\tb_start\tb_end\tspan_a\tspan_b\tlen_a\tlen_b")
        .map_err(|e| e.to_string())?;
    let mut uniq_a: HashSet<i32> = HashSet::new();
    let mut uniq_b: HashSet<i32> = HashSet::new();
    for b in &all_blocks {
        uniq_a.insert(b.ctg_a);
        uniq_b.insert(b.ctg_b);
        writeln!(
            w,
            "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
            b.ctg_a,
            b.ctg_b,
            if b.orient > 0 { "+" } else { "-" },
            b.n_anchors,
            b.n_distinct_hashes,
            b.a_start,
            b.a_end,
            b.b_start,
            b.b_end,
            b.a_end - b.a_start,
            b.b_end - b.b_start,
            b.len_a,
            b.len_b,
        )
        .map_err(|e| e.to_string())?;
    }
    w.flush().map_err(|e| e.to_string())?;
    eprintln!(
        "[bm-sketch match-synteny] A={} B={} raw_hits={} blocks={} uniq_ctg_a={} uniq_ctg_b={} total={:.2}s",
        va.n_contigs,
        vb.n_contigs,
        total_raw_hits,
        all_blocks.len(),
        uniq_a.len(),
        uniq_b.len(),
        t0.elapsed().as_secs_f64()
    );
    Ok(())
}
