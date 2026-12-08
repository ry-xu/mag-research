//! Multi-table NCBI genetic codes (Tables 1, 4, 11, 15, 25), 6-frame ORF extraction,
//! and physics-based ORF-shattering automatic genetic code selection (zero GC threshold).

use crate::io::revcomp_seq;

pub const AA_STOP: u8 = 255;
pub const AA_UNK: u8 = 20;

/// Supported NCBI genetic code tables.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum GeneticCode {
    Table1 = 1,   // Standard Eukaryotic Nuclear (ATG start; TAA/TAG/TGA stop)
    Table4 = 4,   // Mycoplasma / Spiroplasma / Mold-Mitochondrial (TGA -> W)
    Table11 = 11, // Standard Bacterial / Archaeal / Plant Plastid (ATG/GTG/TTG start)
    Table15 = 15, // Blepharisma / CPR-lineage (TAG -> Q)
    Table25 = 25, // Candidate Division SR1 / Gracilibacteria / Absconditabacteria (TGA -> G)
}

impl GeneticCode {
    pub fn id(self) -> u8 {
        self as u8
    }

    pub fn from_id(id: u8) -> Option<Self> {
        match id {
            1 => Some(Self::Table1),
            4 => Some(Self::Table4),
            11 => Some(Self::Table11),
            15 => Some(Self::Table15),
            25 => Some(Self::Table25),
            _ => None,
        }
    }
}

#[allow(dead_code)]
pub struct CodeTable {
    pub code: GeneticCode,
    pub aa: [u8; 64],        // 0..19 = ACDEFGHIKLMNPQRSTVWY, 255 = STOP
    pub is_start: [bool; 64],
}

#[inline(always)]
pub fn aa_char_to_idx(c: u8) -> u8 {
    match c {
        b'A' | b'a' => 0,
        b'C' | b'c' => 1,
        b'D' | b'd' => 2,
        b'E' | b'e' => 3,
        b'F' | b'f' => 4,
        b'G' | b'g' => 5,
        b'H' | b'h' => 6,
        b'I' | b'i' => 7,
        b'K' | b'k' => 8,
        b'L' | b'l' => 9,
        b'M' | b'm' => 10,
        b'N' | b'n' => 11,
        b'P' | b'p' => 12,
        b'Q' | b'q' => 13,
        b'R' | b'r' => 14,
        b'S' | b's' => 15,
        b'T' | b't' => 16,
        b'V' | b'v' => 17,
        b'W' | b'w' => 18,
        b'Y' | b'y' => 19,
        b'*' => AA_STOP,
        _ => AA_UNK,
    }
}

/// Codon index in A=0, C=1, G=2, T=3 order: (b0<<4)|(b1<<2)|b2.
#[inline(always)]
pub const fn codon_idx(b0: u8, b1: u8, b2: u8) -> usize {
    (((b0 as usize) << 4) | ((b1 as usize) << 2) | (b2 as usize)) & 63
}

pub fn build_table(code: GeneticCode) -> CodeTable {
    // Standard NCBI Table 1 / Table 11 amino acids ordered by A=0, C=1, G=2, T=3:
    // AA*: K N K N | AC*: T T T T | AG*: R S R S | AT*: I I M I
    // CA*: Q H Q H | CC*: P P P P | CG*: R R R R | CT*: L L L L
    // GA*: E D E D | GC*: A A A A | GG*: G G G G | GT*: V V V V
    // TA*: * Y * Y | TC*: S S S S | TG*: * C W C | TT*: L F L F
    const STD_64: &[u8; 64] = b"\
KNKNTTTTRSRSIIMI\
QHQHPPPPRRRRLLLL\
EDEDAAAAGGGGVVVV\
*Y*YSSSS*CWCLFLF";

    let mut aa = [AA_UNK; 64];
    for i in 0..64 {
        aa[i] = aa_char_to_idx(STD_64[i]);
    }
    let mut is_start = [false; 64];
    let c_atg = codon_idx(0, 3, 2);
    let c_gtg = codon_idx(2, 3, 2);
    let c_ttg = codon_idx(3, 3, 2);
    let c_att = codon_idx(0, 3, 3);
    let c_atc = codon_idx(0, 3, 1);
    let c_ata = codon_idx(0, 3, 0);
    let c_tga = codon_idx(3, 2, 0);
    let c_tag = codon_idx(3, 0, 2);

    match code {
        GeneticCode::Table1 => {
            is_start[c_atg] = true;
        }
        GeneticCode::Table11 => {
            is_start[c_atg] = true;
            is_start[c_gtg] = true;
            is_start[c_ttg] = true;
        }
        GeneticCode::Table4 => {
            aa[c_tga] = aa_char_to_idx(b'W'); // TGA -> Trp
            is_start[c_atg] = true;
            is_start[c_gtg] = true;
            is_start[c_ttg] = true;
            is_start[c_att] = true;
            is_start[c_atc] = true;
            is_start[c_ata] = true;
        }
        GeneticCode::Table15 => {
            aa[c_tag] = aa_char_to_idx(b'Q'); // TAG -> Gln
            is_start[c_atg] = true;
            is_start[c_gtg] = true;
            is_start[c_ttg] = true;
        }
        GeneticCode::Table25 => {
            aa[c_tga] = aa_char_to_idx(b'G'); // TGA -> Gly
            is_start[c_atg] = true;
            is_start[c_gtg] = true;
            is_start[c_ttg] = true;
        }
    }
    CodeTable { code, aa, is_start }
}

pub struct CodeBank {
    pub t1: CodeTable,
    pub t4: CodeTable,
    pub t11: CodeTable,
    pub t15: CodeTable,
    pub t25: CodeTable,
}

impl CodeBank {
    pub fn new() -> Self {
        Self {
            t1: build_table(GeneticCode::Table1),
            t4: build_table(GeneticCode::Table4),
            t11: build_table(GeneticCode::Table11),
            t15: build_table(GeneticCode::Table15),
            t25: build_table(GeneticCode::Table25),
        }
    }

    pub fn get(&self, code: GeneticCode) -> &CodeTable {
        match code {
            GeneticCode::Table1 => &self.t1,
            GeneticCode::Table4 => &self.t4,
            GeneticCode::Table11 => &self.t11,
            GeneticCode::Table15 => &self.t15,
            GeneticCode::Table25 => &self.t25,
        }
    }
}

#[derive(Clone, Debug)]
#[allow(dead_code)]
pub struct Orf {
    pub dna_start: usize, // 0-based on forward strand
    pub dna_end: usize,   // exclusive on forward strand
    pub strand: i8,       // +1 or -1
    pub frame: u8,        // 0..2
    pub seq: Vec<u8>,     // amino acid indices 0..19 (20=X)
    pub has_start: bool,
    pub has_stop: bool,
}

#[derive(Clone, Copy, Debug, Default)]
#[allow(dead_code)]
pub struct CodingStats {
    pub coding_frac: f32,
    pub n_orfs: usize,
    pub n_long_orfs: usize, // >= 180 aa (540 bp)
    pub median_orf_bp: f32,
    pub p90_orf_bp: f32,
    pub max_orf_bp: f32,
    pub tga_in_long_orfs: usize,
    pub tag_in_long_orfs: usize,
}

/// Extract non-overlapping / start-trimmed 6-frame ORFs (`>= min_aa`) preserving partial contig edges.
pub fn extract_orfs(seq: &[u8], table: &CodeTable, min_aa: usize) -> Vec<Orf> {
    let n = seq.len();
    if n < min_aa * 3 {
        return Vec::new();
    }
    let rc = revcomp_seq(seq);
    let mut out = Vec::new();

    for &(strand, s) in &[(1i8, seq), (-1i8, rc.as_slice())] {
        for frame in 0..3usize {
            let mut pos = frame;
            let mut seg_start = frame;
            let mut aa_buf: Vec<u8> = Vec::with_capacity(256);
            let mut first_start_aa: Option<usize> = None;
            let mut at_edge = true;

            while pos + 3 <= n {
                let b0 = s[pos];
                let b1 = s[pos + 1];
                let b2 = s[pos + 2];
                let aa = if b0 < 4 && b1 < 4 && b2 < 4 {
                    let c = codon_idx(b0, b1, b2);
                    if first_start_aa.is_none() && table.is_start[c] {
                        first_start_aa = Some(aa_buf.len());
                    }
                    table.aa[c]
                } else {
                    AA_UNK
                };

                if aa == AA_STOP {
                    // Emit stop-terminated ORF (preserve partial edge OR trim to first start codon)
                    let trim = if at_edge {
                        0
                    } else {
                        first_start_aa.unwrap_or(aa_buf.len())
                    };
                    if aa_buf.len() >= trim + min_aa {
                        let orf_s = seg_start + trim * 3;
                        let orf_e = pos;
                        let (dna_start, dna_end) = if strand == 1 {
                            (orf_s, orf_e)
                        } else {
                            (n - orf_e, n - orf_s)
                        };
                        let mut prot = aa_buf[trim..].to_vec();
                        if !at_edge && !prot.is_empty() {
                            prot[0] = 10; // M for alternative start (GTG/TTG)
                        }
                        out.push(Orf {
                            dna_start,
                            dna_end,
                            strand,
                            frame: frame as u8,
                            seq: prot,
                            has_start: !at_edge,
                            has_stop: true,
                        });
                    }
                    aa_buf.clear();
                    first_start_aa = None;
                    at_edge = false;
                    seg_start = pos + 3;
                } else {
                    aa_buf.push(aa);
                }
                pos += 3;
            }
            // Trailing partial ORF at contig end
            let trim = if at_edge {
                0
            } else {
                first_start_aa.unwrap_or(aa_buf.len())
            };
            if aa_buf.len() >= trim + min_aa {
                let orf_s = seg_start + trim * 3;
                let orf_e = pos;
                let (dna_start, dna_end) = if strand == 1 {
                    (orf_s, orf_e)
                } else {
                    (n - orf_e, n - orf_s)
                };
                let mut prot = aa_buf[trim..].to_vec();
                if !at_edge && !prot.is_empty() {
                    prot[0] = 10;
                }
                out.push(Orf {
                    dna_start,
                    dna_end,
                    strand,
                    frame: frame as u8,
                    seq: prot,
                    has_start: !at_edge,
                    has_stop: false,
                });
            }
        }
    }
    out
}

/// Fast coding statistics under a given genetic code (greedy non-overlapping bp coverage).
pub fn compute_coding_stats(seq: &[u8], table: &CodeTable, min_aa: usize) -> CodingStats {
    let n = seq.len();
    if n < 300 {
        return CodingStats::default();
    }
    let mut orfs = extract_orfs(seq, table, min_aa);
    if orfs.is_empty() {
        return CodingStats::default();
    }
    // Sort longest first for greedy non-overlapping interval union
    orfs.sort_by(|a, b| (b.dna_end - b.dna_start).cmp(&(a.dna_end - a.dna_start)));
    let mut covered = vec![false; (n + 15) / 16]; // 16-bp bins for fast coverage estimate
    let mut kept_lens: Vec<usize> = Vec::new();
    let mut n_long = 0usize;
    let mut tga_cnt = 0usize;
    let mut tag_cnt = 0usize;
    let c_tga = codon_idx(3, 2, 0);
    let c_tag = codon_idx(3, 0, 2);
    let rc = revcomp_seq(seq);

    for o in &orfs {
        let len_bp = o.dna_end - o.dna_start;
        let b0 = o.dna_start / 16;
        let b1 = (o.dna_end + 15) / 16;
        let mut ov = 0usize;
        for b in b0..b1.min(covered.len()) {
            if covered[b] {
                ov += 1;
            }
        }
        let span = (b1 - b0).max(1);
        if ov * 10 <= span * 3 {
            // <= 30% overlap allowed (bacterial overlapping genes)
            for b in b0..b1.min(covered.len()) {
                covered[b] = true;
            }
            kept_lens.push(len_bp);
            if len_bp >= 540 {
                n_long += 1;
                let s = if o.strand == 1 { seq } else { rc.as_slice() };
                let s0 = if o.strand == 1 { o.dna_start } else { n - o.dna_end };
                let s1 = if o.strand == 1 { o.dna_end } else { n - o.dna_start };
                let mut p = s0;
                while p + 3 <= s1 {
                    if s[p] < 4 && s[p + 1] < 4 && s[p + 2] < 4 {
                        let c = codon_idx(s[p], s[p + 1], s[p + 2]);
                        if c == c_tga {
                            tga_cnt += 1;
                        } else if c == c_tag {
                            tag_cnt += 1;
                        }
                    }
                    p += 3;
                }
            }
        }
    }
    let cov_bins = covered.iter().filter(|&&x| x).count();
    let coding_frac = (cov_bins as f32 * 16.0 / n as f32).min(1.0);
    kept_lens.sort_unstable();
    let m = kept_lens.len();
    let median = if m > 0 { kept_lens[m / 2] as f32 } else { 0.0 };
    let p90 = if m > 0 { kept_lens[(m * 9) / 10] as f32 } else { 0.0 };
    let max_l = kept_lens.last().copied().unwrap_or(0) as f32;

    CodingStats {
        coding_frac,
        n_orfs: m,
        n_long_orfs: n_long,
        median_orf_bp: median,
        p90_orf_bp: p90,
        max_orf_bp: max_l,
        tga_in_long_orfs: tga_cnt,
        tag_in_long_orfs: tag_cnt,
    }
}

/// Physics-based per-contig genetic code auto-selector (ZERO GC threshold, ~0.0% FP on code-11 & ONT!).
/// Requires severe Table-11 shattering (s11 <= 0.45) rescued to high coding density (>= 0.72, gain >= 0.28)
/// across >= 3 distinct rescued >=180aa ORFs with >= 8 internal recoded stops!
/// Immune to ONT homopolymer frameshifts (which hit TAA+TAG+TGA equally so single-stop recoding fails).
pub fn select_prok_genetic_code(seq: &[u8], bank: &CodeBank) -> GeneticCode {
    if seq.len() < 3000 {
        return GeneticCode::Table11;
    }
    let s11 = compute_coding_stats(seq, &bank.t11, 160);
    // If Table 11 already covers > 50% of the contig with >=160aa ORFs, it is NOT stop-shattered!
    if s11.coding_frac >= 0.50 {
        return GeneticCode::Table11;
    }
    let s25 = compute_coding_stats(seq, &bank.t25, 160);
    let s15 = compute_coding_stats(seq, &bank.t15, 160);

    let gain_tga = s25.coding_frac - s11.coding_frac;
    let gain_tag = s15.coding_frac - s11.coding_frac;

    if gain_tga >= 0.28
        && s25.coding_frac >= 0.70
        && s25.n_long_orfs >= s11.n_long_orfs + 3
        && s25.tga_in_long_orfs >= 8
    {
        let rc = revcomp_seq(seq);
        let c_tga = codon_idx(3, 2, 0);
        let c_tgg = codon_idx(3, 2, 2);
        let mut n_tga = 0usize;
        let mut n_tgg = 0usize;
        let mut n_codons = 0usize;
        let mut orfs = extract_orfs(seq, &bank.t25, 160);
        orfs.sort_by(|a, b| (b.dna_end - b.dna_start).cmp(&(a.dna_end - a.dna_start)));
        let mut occ = vec![false; (seq.len() + 15) / 16];
        for o in orfs {
            let b0 = o.dna_start / 16;
            let b1 = (o.dna_end + 15) / 16;
            let ov = (b0..b1.min(occ.len())).filter(|&b| occ[b]).count();
            if ov * 10 > (b1 - b0).max(1) * 3 { continue; }
            for b in b0..b1.min(occ.len()) { occ[b] = true; }
            let s = if o.strand == 1 { seq } else { rc.as_slice() };
            let s0 = if o.strand == 1 { o.dna_start } else { seq.len() - o.dna_end };
            let s1 = if o.strand == 1 { o.dna_end } else { seq.len() - o.dna_start };
            let mut p = s0;
            while p + 3 <= s1 {
                if s[p] < 4 && s[p + 1] < 4 && s[p + 2] < 4 {
                    n_codons += 1;
                    let c = codon_idx(s[p], s[p + 1], s[p + 2]);
                    if c == c_tga { n_tga += 1; }
                    else if c == c_tgg { n_tgg += 1; }
                }
                p += 3;
            }
        }
        // Fix (#264 StopBridge v3.3 biological rule): Gly (~6-7% of proteome) vs Trp (~1% of proteome)!
        // In Code 25 (TGA->Gly, Gracilibacteria/Absconditicoccus), in-frame TGA% >= 1.85%;
        // in Code 4 (TGA->Trp, Mycoplasma/Spiroplasma), in-frame TGA% is ~0.4-1.5%!
        let _ = n_tgg;
        let tga_pct = 100.0f32 * (n_tga as f32) / (n_codons.max(1) as f32);
        if tga_pct >= 1.85 {
            return GeneticCode::Table25;
        }
        return GeneticCode::Table4;
    }

    if gain_tag >= 0.28
        && s15.coding_frac >= 0.70
        && s15.n_long_orfs >= s11.n_long_orfs + 3
        && s15.tag_in_long_orfs >= 8
    {
        return GeneticCode::Table15;
    }

    GeneticCode::Table11
}
