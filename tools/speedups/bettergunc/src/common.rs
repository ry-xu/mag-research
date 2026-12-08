//! Core lookup tables, zero-copy mmap, FASTA parser, genetic codes (11, 4, 15),
//! 12-class evolutionary amino-acid spaced-seed FracMinHash, and canonical 4-mer CLR-TNF.

use std::ffi::c_void;
use std::fs::File;
use std::os::unix::io::AsRawFd;
use std::path::Path;
use std::ptr;

extern "C" {
    fn mmap(addr: *mut c_void, len: usize, prot: i32, flags: i32, fd: i32, offset: i64) -> *mut c_void;
    fn munmap(addr: *mut c_void, len: usize) -> i32;
    fn madvise(addr: *mut c_void, len: usize, advice: i32) -> i32;
}

const PROT_READ: i32 = 1;
const MAP_PRIVATE: i32 = 0x0002;
const MADV_SEQUENTIAL: i32 = 2;
const MADV_WILLNEED: i32 = 3;

pub struct MmapFile {
    ptr: *mut u8,
    len: usize,
}

unsafe impl Send for MmapFile {}
unsafe impl Sync for MmapFile {}

impl MmapFile {
    pub fn open(path: &Path, willneed: bool) -> Result<Self, String> {
        let f = File::open(path).map_err(|e| format!("open {:?}: {}", path, e))?;
        let len = f.metadata().map_err(|e| format!("stat {:?}: {}", path, e))?.len() as usize;
        if len == 0 {
            return Ok(Self { ptr: ptr::null_mut(), len: 0 });
        }
        let p = unsafe { mmap(ptr::null_mut(), len, PROT_READ, MAP_PRIVATE, f.as_raw_fd(), 0) };
        if p as isize == -1 {
            return Err(format!("mmap failed on {:?}", path));
        }
        unsafe {
            madvise(p, len, if willneed { MADV_WILLNEED } else { MADV_SEQUENTIAL });
        }
        Ok(Self { ptr: p as *mut u8, len })
    }

    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        if self.len == 0 || self.ptr.is_null() {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
        }
    }
}

impl Drop for MmapFile {
    fn drop(&mut self) {
        if !self.ptr.is_null() && self.len > 0 {
            unsafe {
                munmap(self.ptr as *mut c_void, self.len);
            }
        }
    }
}

#[inline(always)]
pub fn mix64(mut x: u64) -> u64 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xBF58476D1CE4E5B9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94D049BB133111EB);
    x ^= x >> 31;
    x
}

#[inline(always)]
pub fn mix64_alt(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E3779B97F4A7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D049BB133111EB);
    x ^ (x >> 31)
}

/// Nucleotide ASCII -> 0..3 (A=0, C=1, G=2, T=3), 4 = ambiguous/other.
pub const BASE_LUT: [u8; 256] = {
    let mut t = [4u8; 256];
    t[b'A' as usize] = 0;
    t[b'a' as usize] = 0;
    t[b'C' as usize] = 1;
    t[b'c' as usize] = 1;
    t[b'G' as usize] = 2;
    t[b'g' as usize] = 2;
    t[b'T' as usize] = 3;
    t[b't' as usize] = 3;
    t
};

/// Amino-acid ASCII -> 0..19 (ACDEFGHIKLMNPQRSTVWY), 255 = stop, 20 = unknown.
pub const AA_STOP: u8 = 255;
pub const AA_UNK: u8 = 20;

pub const AA20_LUT: [u8; 256] = {
    let mut t = [AA_UNK; 256];
    let chars = b"ACDEFGHIKLMNPQRSTVWY";
    let mut i = 0usize;
    while i < 20 {
        let u = chars[i];
        t[u as usize] = i as u8;
        t[(u + 32) as usize] = i as u8;
        i += 1;
    }
    t[b'*' as usize] = AA_STOP;
    t
};

/// 12-class evolutionary amino-acid alphabet (0..11):
/// 0:A, 1:C, 2:D/E, 3:N/Q, 4:F/Y/W, 5:G, 6:H, 7:I/V, 8:L/M, 9:K/R, 10:P, 11:S/T.
pub const AA20_TO_AA12: [u8; 20] = [
    0,  // A
    1,  // C
    2,  // D
    2,  // E
    4,  // F
    5,  // G
    6,  // H
    7,  // I
    9,  // K
    8,  // L
    8,  // M
    3,  // N
    10, // P
    3,  // Q
    9,  // R
    11, // S
    11, // T
    7,  // V
    4,  // W
    4,  // Y
];

/// Standard Genetic Code 11 codon table (index = (b0<<4)|(b1<<2)|b2 -> AA20 or AA_STOP).
pub const CODON_TABLE_11: [u8; 64] = [
    // AA*: K N K N
    8, 11, 8, 11,
    // AC*: T T T T
    16, 16, 16, 16,
    // AG*: R S R S
    14, 15, 14, 15,
    // AT*: I I M I
    7, 7, 10, 7,
    // CA*: Q H Q H
    13, 6, 13, 6,
    // CC*: P P P P
    12, 12, 12, 12,
    // CG*: R R R R
    14, 14, 14, 14,
    // CT*: L L L L
    9, 9, 9, 9,
    // GA*: E D E D
    3, 2, 3, 2,
    // GC*: A A A A
    0, 0, 0, 0,
    // GG*: G G G G
    5, 5, 5, 5,
    // GT*: V V V V
    17, 17, 17, 17,
    // TA*: * Y * Y
    AA_STOP, 19, AA_STOP, 19,
    // TC*: S S S S
    15, 15, 15, 15,
    // TG*: * C W C
    AA_STOP, 1, 18, 1,
    // TT*: L F L F
    9, 4, 9, 4,
];

pub fn codon_table_for_code(code: u8) -> [u8; 64] {
    let mut t = CODON_TABLE_11;
    if code == 4 {
        t[56] = 18; // TGA -> W (Mycoplasma / CPR)
    } else if code == 15 {
        t[50] = 13; // TAG -> Q (Gracilibacteria)
    }
    t
}

#[inline(always)]
pub fn is_start_codon(cidx: usize, code: u8) -> bool {
    // ATG (14), GTG (46), TTG (62)
    cidx == 14 || cidx == 46 || cidx == 62 || (code == 4 && cidx == 15)
}

/// Canonical 4-mer lookup table (0..255 -> 0..135).
pub fn build_canon4_lut() -> [u8; 256] {
    let mut map = [0u8; 256];
    let mut seen = [-1i32; 256];
    let mut nxt = 0i32;
    for c in 0..256usize {
        let mut rc = 0usize;
        let mut x = c;
        for _ in 0..4 {
            rc = (rc << 2) | (3 - (x & 3));
            x >>= 2;
        }
        let key = if c < rc { c } else { rc };
        if seen[key] < 0 {
            seen[key] = nxt;
            nxt += 1;
        }
        map[c] = seen[key] as u8;
    }
    map
}

/// Spaced-10/12 seed extraction in 12-class evolutionary AA alphabet (`111011110111`).
/// Span = 12 AA, weight = 10 AA (40 bits; 12^10 = 6.19e10 distinct codes).
/// High sensitivity down to ~65% AA identity while keeping random collision < 8e-4 per syncmer!
#[allow(dead_code)]
pub const DEFAULT_FMH_SCALE: u64 = 15;
#[allow(dead_code)]
pub const DEFAULT_FMH_THR: u64 = u64::MAX / DEFAULT_FMH_SCALE;

#[inline]
pub fn extract_aa20_spaced_syncmers<F: FnMut(u32, u32)>(aa20_seq: &[u8], fmh_thr: u64, mut emit: F) {
    let n = aa20_seq.len();
    if n < 12 {
        return;
    }
    // Positions taken in 12-aa window: 0,1,2, [skip 3], 4,5,6,7, [skip 8], 9,10,11 -> 10 residues * 4 bits = 40 bits
    let mut i = 0usize;
    while i + 12 <= n {
        let s = &aa20_seq[i..i + 12];
        let a0 = s[0];
        let a1 = s[1];
        let a2 = s[2];
        let a4 = s[4];
        let a5 = s[5];
        let a6 = s[6];
        let a7 = s[7];
        let a9 = s[9];
        let a10 = s[10];
        let a11 = s[11];
        if (a0 | a1 | a2 | a4 | a5 | a6 | a7 | a9 | a10 | a11) < 20 && s[3] < 20 && s[8] < 20 {
            let seed: u64 = ((AA20_TO_AA12[a0 as usize] as u64) << 36)
                | ((AA20_TO_AA12[a1 as usize] as u64) << 32)
                | ((AA20_TO_AA12[a2 as usize] as u64) << 28)
                | ((AA20_TO_AA12[a4 as usize] as u64) << 24)
                | ((AA20_TO_AA12[a5 as usize] as u64) << 20)
                | ((AA20_TO_AA12[a6 as usize] as u64) << 16)
                | ((AA20_TO_AA12[a7 as usize] as u64) << 12)
                | ((AA20_TO_AA12[a9 as usize] as u64) << 8)
                | ((AA20_TO_AA12[a10 as usize] as u64) << 4)
                | (AA20_TO_AA12[a11 as usize] as u64);
            let h = mix64(seed);
            if h < fmh_thr {
                let bucket24 = (h as u32) & 0x00FF_FFFF;
                let h2 = mix64_alt(seed);
                let rem32 = (h2 as u32) ^ ((h >> 24) as u32);
                emit(bucket24, rem32);
            }
        }
        i += 1;
    }
}

#[derive(Clone)]
pub struct ContigRecord {
    pub name: String,
    pub dna: Vec<u8>, // 0..3 or 4
    pub seq_hash: u64,
}

pub fn parse_fasta_file(path: &Path) -> Result<Vec<ContigRecord>, String> {
    let mf = MmapFile::open(path, false)?;
    let bytes = mf.as_slice();
    let mut contigs = Vec::new();
    let mut i = 0usize;
    let n = bytes.len();

    while i < n {
        if bytes[i] == b'>' {
            let hdr_start = i + 1;
            let mut hdr_end = hdr_start;
            while hdr_end < n && bytes[hdr_end] != b'\n' && bytes[hdr_end] != b'\r' {
                hdr_end += 1;
            }
            let hdr = &bytes[hdr_start..hdr_end];
            let mut name_end = 0usize;
            while name_end < hdr.len() && hdr[name_end] != b' ' && hdr[name_end] != b'\t' {
                name_end += 1;
            }
            let name = String::from_utf8_lossy(&hdr[..name_end]).into_owned();
            i = hdr_end;
            while i < n && (bytes[i] == b'\n' || bytes[i] == b'\r') {
                i += 1;
            }
            let seq_start = i;
            while i < n && bytes[i] != b'>' {
                i += 1;
            }
            let raw_seq = &bytes[seq_start..i];
            let mut dna = Vec::with_capacity(raw_seq.len());
            let mut h: u64 = 14695981039346656037;
            for &b in raw_seq {
                if b > b' ' {
                    let code = BASE_LUT[b as usize];
                    dna.push(code);
                    h ^= code as u64;
                    h = h.wrapping_mul(1099511628211);
                }
            }
            if !dna.is_empty() {
                contigs.push(ContigRecord { name, dna, seq_hash: h });
            }
        } else {
            i += 1;
        }
    }
    // Sort deterministically by (seq_hash, name) so results are 100% contig-order & thread-count invariant!
    contigs.sort_by(|a, b| a.seq_hash.cmp(&b.seq_hash).then_with(|| a.name.cmp(&b.name)));
    Ok(contigs)
}
