use crate::kmer::{enc, DNA};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::process::{Child, ChildStdout, Command, Stdio};
use std::hash::{BuildHasherDefault, Hasher};
use std::sync::atomic::{AtomicUsize, Ordering};
#[cfg(unix)]
use std::os::unix::fs::FileExt;

/// Zero-dependency deterministic FxHash (replaces slow SipHash in hot u64/tuple HashMaps).
#[derive(Default)]
pub struct FxHasher(u64);
impl Hasher for FxHasher {
    #[inline(always)]
    fn write(&mut self, bytes: &[u8]) {
        let mut h = self.0;
        let mut i = 0usize;
        while i + 8 <= bytes.len() {
            let v = u64::from_ne_bytes(unsafe { *(bytes.as_ptr().add(i) as *const [u8; 8]) });
            h = (h.rotate_left(5) ^ v).wrapping_mul(0x517cc1b727220a95);
            i += 8;
        }
        while i < bytes.len() {
            h = (h.rotate_left(5) ^ bytes[i] as u64).wrapping_mul(0x517cc1b727220a95);
            i += 1;
        }
        self.0 = h;
    }
    #[inline(always)]
    fn write_u64(&mut self, i: u64) {
        self.0 = (self.0.rotate_left(5) ^ i).wrapping_mul(0x517cc1b727220a95);
    }
    #[inline(always)]
    fn write_u32(&mut self, i: u32) {
        self.0 = (self.0.rotate_left(5) ^ i as u64).wrapping_mul(0x517cc1b727220a95);
    }
    #[inline(always)]
    fn write_usize(&mut self, i: usize) {
        self.0 = (self.0.rotate_left(5) ^ i as u64).wrapping_mul(0x517cc1b727220a95);
    }
    #[inline(always)]
    fn finish(&self) -> u64 {
        self.0
    }
}
pub type FxHashMap<K, V> = std::collections::HashMap<K, V, BuildHasherDefault<FxHasher>>;

/// All reads in memory, 2-bit packed (base j of the store at bits 2*(j%32) of word j/32); N bases are kept as a
/// sorted list of store positions. Read 2p and 2p+1 are mates of pair p. Each sample starts on a word boundary.

/// Compact 2-bit packed contiguous sequence store (replaces millions of tiny `Vec<u8>` heap allocations
/// for `pseudo` and `junc`, shrinking RAM 4x and ensuring 100% instant `munmap` on drop with zero zombie RSS).
#[derive(Default)]
pub struct FlatSeqs {
    pub data: Vec<u8>,
    pub off: Vec<u64>,
    pub lens: Vec<u32>,
    pub total_bp: usize,
}

impl FlatSeqs {
    #[inline]
    pub fn len(&self) -> usize {
        self.lens.len()
    }
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.lens.is_empty()
    }
    #[inline]
    pub fn push(&mut self, seq: &[u8]) {
        self.off.push(self.data.len() as u64);
        self.lens.push(seq.len() as u32);
        self.total_bp += seq.len();
        let mut i = 0usize;
        while i + 4 <= seq.len() {
            let b = (seq[i] & 3)
                | ((seq[i + 1] & 3) << 2)
                | ((seq[i + 2] & 3) << 4)
                | ((seq[i + 3] & 3) << 6);
            self.data.push(b);
            i += 4;
        }
        if i < seq.len() {
            let mut b = 0u8;
            let mut sh = 0u32;
            while i < seq.len() {
                b |= (seq[i] & 3) << sh;
                sh += 2;
                i += 1;
            }
            self.data.push(b);
        }
    }
    #[inline]
    pub fn get_into(&self, idx: usize, out: &mut Vec<u8>) {
        out.clear();
        let len = self.lens[idx] as usize;
        out.reserve(len);
        let start = self.off[idx] as usize;
        let full = len >> 2;
        for j in 0..full {
            let b = unsafe { *self.data.get_unchecked(start + j) };
            out.push(b & 3);
            out.push((b >> 2) & 3);
            out.push((b >> 4) & 3);
            out.push((b >> 6) & 3);
        }
        let rem = len & 3;
        if rem > 0 {
            let b = unsafe { *self.data.get_unchecked(start + full) };
            for r in 0..rem {
                out.push((b >> (2 * r)) & 3);
            }
        }
    }
    pub fn from_vecs(v: Vec<Vec<u8>>) -> Self {
        let mut fs = FlatSeqs::default();
        let tot_bp: usize = v.iter().map(|x| x.len()).sum();
        fs.data.reserve(tot_bp / 4 + v.len());
        fs.off.reserve(v.len());
        fs.lens.reserve(v.len());
        for s in v {
            fs.push(&s);
        }
        fs
    }
    pub fn to_vecs(&self) -> Vec<Vec<u8>> {
        let mut out = Vec::with_capacity(self.len());
        let mut buf = Vec::new();
        for i in 0..self.len() {
            self.get_into(i, &mut buf);
            out.push(buf.clone());
        }
        out
    }
}

pub struct Reads {
    pub seq: Vec<u64>,
    /// Optional 2-bit quantized Phred quality per base (exact same layout as `seq`; empty = all Q>=30).
    /// Codes: 0 = Q<15 (eps=0.10), 1 = Q15..24 (eps=0.01), 2 = Q25..29 (eps=0.002), 3 = Q>=30 (eps=3.16e-4).
    pub q2: Vec<u64>,
    pub off: Vec<u64>,
    pub lens: Vec<u16>,
    /// 1 bit per base in `seq` (bit `j & 63` of `nmask[j >> 6]` is 1 iff base j is N/masked).
    /// Eliminates O(log |npos|) binary search in `get_into` and 1.4+ GB npos arrays on wild datasets.
    pub nmask: Vec<u64>,
    pub has_n: bool,
    pub pair_sample: Vec<u16>,
    pub nsamples: usize,
    pub read_len: usize,
    pub nbases: usize,
    /// Optional per-pair mask (empty = all active; 1 = active, 0 = safely peeled in Pass A).
    pub active_pair: Vec<u8>,
    /// Optional 1-bit per-read retirement mask (empty = all active; bit=1 = retired into RetiredPool).
    pub retired_read: Vec<u64>,
    /// Optional unlinked temp-file backing for `q2` (0 GB process RSS, lock-free pread, 100% bit-exact).
    pub q2_file: Option<std::fs::File>,
    pub q2_words: usize,
}

impl Reads {
    #[inline(always)]
    pub fn has_qual(&self) -> bool {
        !self.q2.is_empty() || self.q2_file.is_some()
    }
    pub fn drop_qual(&mut self) {
        self.q2 = Vec::new();
        self.q2_file = None;
        self.q2_words = 0;
    }
    /// Spill `q2` to an unlinked temp file (0 GB process RSS, lock-free pread, 100% bit-exact).
    #[cfg(unix)]
    pub fn spill_qual_to_tmp(&mut self) {
        if self.q2.is_empty() {
            return;
        }
        static SEQ_ID: AtomicUsize = AtomicUsize::new(0);
        let id = SEQ_ID.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!("bm_q2_{}_{}.bin", std::process::id(), id));
        let Ok(mut f) = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(true)
            .open(&path)
        else {
            return;
        };
        let _ = std::fs::remove_file(&path);
        let raw = unsafe {
            std::slice::from_raw_parts(self.q2.as_ptr() as *const u8, self.q2.len() * 8)
        };
        if f.write_all(raw).is_err() {
            return;
        }
        let nbytes = raw.len();
        self.q2_words = self.q2.len();
        self.q2_file = Some(f);
        self.q2 = Vec::new();
        crate::mem::relief();
        eprintln!("[reads] spilled q2 ({:.2} GB) to unlinked temp file (0 GB RSS)", nbytes as f64 / 1e9);
    }
    #[cfg(not(unix))]
    pub fn spill_qual_to_tmp(&mut self) {}
    pub fn n(&self) -> usize {
        self.lens.len()
    }
    /// Expected per-base error probability for a 2-bit quantized Phred code (0..=3).
    #[inline(always)]
    pub fn qual_code_eps(qcode: u8) -> f64 {
        const EPS: [f64; 4] = [0.10, 0.01, 0.002, 0.000316227766];
        EPS[(qcode & 3) as usize]
    }
    /// Return the 2-bit quantized Phred code (0..=3) for base `pos` of read `i` (3 if no qualities stored).
    #[inline(always)]
    pub fn base_qual(&self, i: usize, pos: usize) -> u8 {
        if !self.q2.is_empty() {
            let j = self.off[i] as usize + pos;
            return ((unsafe { *self.q2.get_unchecked(j >> 5) } >> (2 * (j & 31))) & 3) as u8;
        }
        #[cfg(unix)]
        if let Some(ref f) = self.q2_file {
            let j = self.off[i] as usize + pos;
            let mut buf = [0u8; 8];
            if f.read_at(&mut buf, ((j >> 5) * 8) as u64).is_ok() {
                let w = u64::from_ne_bytes(buf);
                return ((w >> (2 * (j & 31))) & 3) as u8;
            }
        }
        3
    }
    /// Minimum 2-bit Phred code across read `i` positions `[lo..hi)` (3 if empty or no qualities stored).
    #[inline]
    pub fn min_qual_range(&self, i: usize, lo: usize, hi: usize) -> u8 {
        if lo >= hi || !self.has_qual() {
            return 3;
        }
        let base = self.off[i] as usize;
        let a = base + lo;
        let b = base + hi.min(self.lens[i] as usize);
        if a >= b {
            return 3;
        }
        if !self.q2.is_empty() {
            let mut mn = 3u8;
            let mut j = a;
            while j < b {
                let w = unsafe { *self.q2.get_unchecked(j >> 5) };
                let mut sh = 2 * (j & 31);
                let end = b.min((j | 31) + 1);
                while j < end {
                    let q = ((w >> sh) & 3) as u8;
                    if q < mn {
                        mn = q;
                        if mn == 0 {
                            return 0;
                        }
                    }
                    sh += 2;
                    j += 1;
                }
            }
            return mn;
        }
        #[cfg(unix)]
        if let Some(ref f) = self.q2_file {
            let w_lo = a >> 5;
            let w_hi = (b - 1) >> 5;
            let nw = w_hi - w_lo + 1;
            let mut stack_buf = [0u64; 16];
            let mut heap_buf: Vec<u64> = Vec::new();
            let words: &mut [u64] = if nw <= 16 {
                &mut stack_buf[..nw]
            } else {
                heap_buf.resize(nw, 0);
                &mut heap_buf[..nw]
            };
            let raw = unsafe { std::slice::from_raw_parts_mut(words.as_mut_ptr() as *mut u8, nw * 8) };
            if f.read_at(raw, (w_lo * 8) as u64).is_err() {
                return 3;
            }
            let mut mn = 3u8;
            let mut j = a;
            while j < b {
                let w = words[(j >> 5) - w_lo];
                let mut sh = 2 * (j & 31);
                let end = b.min((j | 31) + 1);
                while j < end {
                    let q = ((w >> sh) & 3) as u8;
                    if q < mn {
                        mn = q;
                        if mn == 0 {
                            return 0;
                        }
                    }
                    sh += 2;
                    j += 1;
                }
            }
            return mn;
        }
        3
    }
    /// decode read i into buf (codes 0..3, 4 = N)
    #[inline]
    pub fn get_into(&self, i: usize, buf: &mut Vec<u8>) {
        let a = unsafe { *self.off.get_unchecked(i) } as usize;
        let len = unsafe { *self.lens.get_unchecked(i) } as usize;
        let b = a + len;
        buf.clear();
        buf.reserve(len);
        let dst = buf.as_mut_ptr();
        let mut out = 0usize;
        let mut j = a;
        while j < b {
            let w = unsafe { *self.seq.get_unchecked(j >> 5) };
            let mut sh = 2 * (j & 31);
            let end = b.min((j | 31) + 1);
            while j + 4 <= end {
                let v = w >> sh;
                unsafe {
                    *dst.add(out) = (v & 3) as u8;
                    *dst.add(out + 1) = ((v >> 2) & 3) as u8;
                    *dst.add(out + 2) = ((v >> 4) & 3) as u8;
                    *dst.add(out + 3) = ((v >> 6) & 3) as u8;
                }
                sh += 8;
                out += 4;
                j += 4;
            }
            while j < end {
                unsafe { *dst.add(out) = ((w >> sh) & 3) as u8; }
                sh += 2;
                out += 1;
                j += 1;
            }
        }
        unsafe { buf.set_len(len); }
        if self.has_n {
            let mut j = a;
            while j < b {
                let w = self.nmask[j >> 6];
                let end = b.min((j | 63) + 1);
                if w != 0 {
                    let lo = j & 63;
                    let cnt = end - j;
                    let m = if cnt == 64 { !0u64 } else { ((1u64 << cnt) - 1) << lo };
                    let mut bits = w & m;
                    while bits != 0 {
                        let tz = bits.trailing_zeros() as usize;
                        buf[(j & !63) + tz - a] = 4;
                        bits &= bits - 1;
                    }
                }
                j = end;
            }
        }
    }
    #[inline(always)]
    pub fn is_n(&self, pos: u64) -> bool {
        self.has_n && ((self.nmask[(pos >> 6) as usize] >> (pos & 63)) & 1) != 0
    }
    #[inline(always)]
    pub fn set_n(&mut self, pos: u64) {
        self.nmask[(pos >> 6) as usize] |= 1u64 << (pos & 63);
        self.has_n = true;
    }
    #[inline(always)]
    pub fn clear_n(&mut self, pos: u64) {
        self.nmask[(pos >> 6) as usize] &= !(1u64 << (pos & 63));
    }
    /// Restore exact pre-EC raw bases and N-mask in place (zero extra gzip/disk pass for M0!).
    pub fn apply_undo(&mut self, undo: &EcUndoLog) {
        for &(gpos, old_b) in undo.edits.iter().rev() {
            let w = (gpos >> 5) as usize;
            let sh = 2 * (gpos & 31);
            let mask = !(3u64 << sh);
            self.seq[w] = (self.seq[w] & mask) | ((old_b as u64) << sh);
        }
        for &gpos in &undo.masks {
            self.clear_n(gpos);
        }
        self.has_n = undo.had_n;
    }
    #[inline(always)]
    pub fn is_active(&self, r: usize) -> bool {
        (self.active_pair.is_empty() || unsafe { *self.active_pair.get_unchecked(r >> 1) != 0 })
            && (self.retired_read.is_empty()
                || unsafe { (*self.retired_read.get_unchecked(r >> 6) >> (r & 63)) & 1 == 0 })
    }
    pub fn bases(&self) -> usize {
        self.nbases
    }
}

/// one sample, packed from its own base 0
struct Packed {
    seq: Vec<u64>,
    q2: Vec<u64>,
    lens: Vec<u16>,
    npos: Vec<u64>,
    nb: usize,
}

impl Packed {
    fn push(&mut self, t: &[u8]) {
        for &c in t {
            let b = enc(c);
            if self.nb & 31 == 0 {
                self.seq.push(0);
                self.q2.push(0);
            }
            if b > 3 {
                self.npos.push(self.nb as u64);
            } else {
                *self.seq.last_mut().unwrap() |= (b as u64) << (2 * (self.nb & 31));
            }
            *self.q2.last_mut().unwrap() |= 3u64 << (2 * (self.nb & 31));
            self.nb += 1;
        }
        self.lens.push(t.len().min(u16::MAX as usize) as u16);
    }
}

struct Gz {
    child: Child,
    rd: BufReader<ChildStdout>,
}

const ENC_LUT: [u8; 256] = {
    let mut t = [4u8; 256];
    t[b'A' as usize] = 0; t[b'a' as usize] = 0;
    t[b'C' as usize] = 1; t[b'c' as usize] = 1;
    t[b'G' as usize] = 2; t[b'g' as usize] = 2;
    t[b'T' as usize] = 3; t[b't' as usize] = 3;
    t
};

/// Phred+33 ASCII -> 2-bit quality code: 0 (Q<15), 1 (Q15..24), 2 (Q25..29), 3 (Q>=30).
const QUAL_LUT: [u8; 256] = {
    let mut t = [0u8; 256];
    let mut ch = 0usize;
    while ch < 256 {
        let q = if ch >= 33 { ch - 33 } else { 0 };
        t[ch] = if q < 15 { 0 } else if q < 25 { 1 } else if q < 30 { 2 } else { 3 };
        ch += 1;
    }
    t
};

fn open_gz(path: &str) -> Gz {
    let mut child = if path.ends_with(".gz") {
        let tp = std::env::var("MAGS_THREADS").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(2).clamp(1, 4).to_string();
        Command::new("pigz").args(["-dc", "-p", &tp, path]).stdout(Stdio::piped()).spawn()
    } else {
        Command::new("cat").arg(path).stdout(Stdio::piped()).spawn()
    }
    .expect("spawn pigz");
    let out = child.stdout.take().unwrap();
    Gz { child, rd: BufReader::with_capacity(1 << 23, out) }
}


extern "C" {
    fn mmap(addr: *mut u8, len: usize, prot: i32, flags: i32, fd: i32, off: i64) -> *mut u8;
    fn munmap(addr: *mut u8, len: usize) -> i32;
    fn madvise(addr: *mut u8, len: usize, advice: i32) -> i32;
    fn libdeflate_alloc_decompressor() -> *mut std::ffi::c_void;
    fn libdeflate_free_decompressor(d: *mut std::ffi::c_void);
    fn libdeflate_gzip_decompress(
        d: *mut std::ffi::c_void,
        inp: *const std::ffi::c_void,
        in_nbytes: usize,
        out: *mut std::ffi::c_void,
        out_nbytes_avail: usize,
        actual_out_nbytes_ret: *mut usize,
    ) -> i32;
    fn libdeflate_gzip_decompress_ex(
        d: *mut std::ffi::c_void,
        inp: *const std::ffi::c_void,
        in_nbytes: usize,
        out: *mut std::ffi::c_void,
        out_nbytes_avail: usize,
        actual_in_nbytes_ret: *mut usize,
        actual_out_nbytes_ret: *mut usize,
    ) -> i32;
}

const PROT_READ: i32 = 1;
const PROT_WRITE: i32 = 2;
const MAP_PRIVATE: i32 = 2;
#[cfg(target_os = "macos")]
const MAP_ANON: i32 = 0x1000;
#[cfg(not(target_os = "macos"))]
const MAP_ANON: i32 = 0x20;
const MADV_SEQUENTIAL: i32 = 2;
const LIBDEFLATE_SUCCESS: i32 = 0;
const LIBDEFLATE_INSUFFICIENT_SPACE: i32 = 3;

struct MmapBuf {
    ptr: *mut u8,
    cap: usize,
    len: usize,
}
unsafe impl Send for MmapBuf {}
unsafe impl Sync for MmapBuf {}
impl MmapBuf {
    #[inline]
    fn as_slice(&self) -> &[u8] {
        if self.len == 0 { &[] } else { unsafe { std::slice::from_raw_parts(self.ptr, self.len) } }
    }
}
impl Drop for MmapBuf {
    fn drop(&mut self) {
        if !self.ptr.is_null() && self.cap > 0 {
            unsafe { munmap(self.ptr, self.cap); }
        }
    }
}

fn mmap_ro(path: &str) -> Option<MmapBuf> {
    use std::os::unix::io::AsRawFd;
    let file = std::fs::File::open(path).ok()?;
    let len = file.metadata().ok()?.len() as usize;
    if len == 0 {
        return Some(MmapBuf { ptr: std::ptr::null_mut(), cap: 0, len: 0 });
    }
    let ptr = unsafe { mmap(std::ptr::null_mut(), len, PROT_READ, MAP_PRIVATE, file.as_raw_fd(), 0) };
    if ptr as isize == -1 {
        return None;
    }
    unsafe { madvise(ptr, len, MADV_SEQUENTIAL); }
    Some(MmapBuf { ptr, cap: len, len })
}

fn mmap_anon(cap: usize, prefault_threads: usize) -> Option<MmapBuf> {
    let ptr = unsafe { mmap(std::ptr::null_mut(), cap, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0) };
    if ptr as isize == -1 {
        return None;
    }
    if prefault_threads > 1 && cap >= 8 * 1024 * 1024 {
        let base = ptr as usize;
        let nt = prefault_threads.min(8);
        let chunk = ((cap / nt) + 16383) & !16383;
        std::thread::scope(|s| {
            for t in 0..nt {
                let off = t * chunk;
                if off >= cap { break; }
                let end = (off + chunk).min(cap);
                s.spawn(move || unsafe {
                    let mut p = off;
                    while p < end {
                        std::ptr::write_volatile((base + p) as *mut u8, 0);
                        p += 16384;
                    }
                });
            }
        });
    }
    Some(MmapBuf { ptr, cap, len: 0 })
}

/// Detect BGZF blocked gzip -> Vec<(in_off, in_len, out_len)>.
fn scan_bgzf_blocks(data: &[u8]) -> Option<Vec<(usize, usize, usize)>> {
    let n = data.len();
    if n < 28 { return None; }
    let mut blocks = Vec::new();
    let mut pos = 0usize;
    while pos < n {
        if pos + 18 > n || data[pos] != 31 || data[pos + 1] != 139 || data[pos + 2] != 8 {
            return None;
        }
        if (data[pos + 3] & 4) == 0 {
            return None;
        }
        let xlen = u16::from_le_bytes([data[pos + 10], data[pos + 11]]) as usize;
        let xend = pos + 12 + xlen;
        if xend > n { return None; }
        let mut p = pos + 12;
        let mut bsize: Option<usize> = None;
        while p + 4 <= xend {
            let si1 = data[p];
            let si2 = data[p + 1];
            let slen = u16::from_le_bytes([data[p + 2], data[p + 3]]) as usize;
            if si1 == b'B' && si2 == b'C' && slen == 2 && p + 6 <= xend {
                bsize = Some(u16::from_le_bytes([data[p + 4], data[p + 5]]) as usize + 1);
                break;
            }
            p += 4 + slen;
        }
        let blen = bsize?;
        if blen < 18 || pos + blen > n { return None; }
        let isize_val = u32::from_le_bytes([
            data[pos + blen - 4], data[pos + blen - 3], data[pos + blen - 2], data[pos + blen - 1],
        ]) as usize;
        if isize_val > 0 {
            blocks.push((pos, blen, isize_val));
        }
        pos += blen;
    }
    if blocks.len() >= 2 { Some(blocks) } else { None }
}

/// Fast decompress via libdeflate (parallel BGZF or single-member gzip); returns None to fall back to pigz.
fn decompress_gz_libdeflate(path: &str, threads: usize) -> Option<MmapBuf> {
    let raw = mmap_ro(path)?;
    let slice = raw.as_slice();
    if slice.is_empty() {
        return Some(raw);
    }
    if !(slice.len() >= 2 && slice[0] == 0x1f && slice[1] == 0x8b) {
        return Some(raw);
    }
    // Path 1: BGZF multi-threaded block decompression
    if let Some(blocks) = scan_bgzf_blocks(slice) {
        let mut out_offsets = Vec::with_capacity(blocks.len());
        let mut total_out = 0usize;
        for &(_, _, olen) in &blocks {
            out_offsets.push(total_out);
            total_out += olen;
        }
        let mut out_buf = mmap_anon(total_out.max(1), threads)?;
        let out_base = out_buf.ptr as usize;
        let in_base = slice.as_ptr() as usize;
        let nt = threads.max(1).min(blocks.len());
        let blk_per_t = (blocks.len() + nt - 1) / nt;
        let ok = std::sync::atomic::AtomicBool::new(true);
        std::thread::scope(|s| {
            for t in 0..nt {
                let b0 = t * blk_per_t;
                let b1 = ((t + 1) * blk_per_t).min(blocks.len());
                if b0 >= b1 { break; }
                let blks = &blocks[b0..b1];
                let offs = &out_offsets[b0..b1];
                let ok_r = &ok;
                s.spawn(move || unsafe {
                    let d = libdeflate_alloc_decompressor();
                    for (i, &(ioff, ilen, olen)) in blks.iter().enumerate() {
                        let mut actual = 0usize;
                        let r = libdeflate_gzip_decompress(
                            d,
                            (in_base + ioff) as *const std::ffi::c_void,
                            ilen,
                            (out_base + offs[i]) as *mut std::ffi::c_void,
                            olen,
                            &mut actual,
                        );
                        if r != LIBDEFLATE_SUCCESS {
                            ok_r.store(false, Ordering::Relaxed);
                            break;
                        }
                    }
                    libdeflate_free_decompressor(d);
                });
            }
        });
        if ok.load(Ordering::Relaxed) {
            out_buf.len = total_out;
            return Some(out_buf);
        }
        return None;
    }

    // Path 2: Single-member AND multi-member non-BGZF gzip natively via libdeflate (ZERO pigz fallback!)
    let isize_hint = if slice.len() >= 4 {
        u32::from_le_bytes([slice[slice.len()-4], slice[slice.len()-3], slice[slice.len()-2], slice[slice.len()-1]]) as usize
    } else { 0 };
    let max_cap = 12usize * 1024 * 1024 * 1024;
    let mut cap = (slice.len().saturating_mul(4)).max(isize_hint.saturating_add(4096)).max(4 * 1024 * 1024).min(max_cap);
    let mut out_buf = mmap_anon(cap, 1)?;
    let d = unsafe { libdeflate_alloc_decompressor() };
    let mut in_pos = 0usize;
    let mut out_pos = 0usize;
    let mut ok = true;
    while in_pos < slice.len() {
        let mut actual_in = 0usize;
        let mut actual_out = 0usize;
        let r = unsafe {
            libdeflate_gzip_decompress_ex(
                d,
                slice.as_ptr().add(in_pos) as *const std::ffi::c_void,
                slice.len() - in_pos,
                out_buf.ptr.add(out_pos) as *mut std::ffi::c_void,
                cap - out_pos,
                &mut actual_in,
                &mut actual_out,
            )
        };
        if r == LIBDEFLATE_SUCCESS {
            if actual_in == 0 {
                ok = false;
                break;
            }
            in_pos += actual_in;
            out_pos += actual_out;
            continue;
        }
        if r == LIBDEFLATE_INSUFFICIENT_SPACE {
            if cap >= max_cap {
                ok = false;
                break;
            }
            let new_cap = cap.saturating_mul(2).min(max_cap);
            let Some(new_buf) = mmap_anon(new_cap, 1) else {
                ok = false;
                break;
            };
            if out_pos > 0 {
                unsafe { std::ptr::copy_nonoverlapping(out_buf.ptr, new_buf.ptr, out_pos); }
            }
            out_buf = new_buf;
            cap = new_cap;
            continue;
        }
        ok = false;
        break;
    }
    unsafe { libdeflate_free_decompressor(d); }
    if ok && in_pos == slice.len() {
        out_buf.len = out_pos;
        return Some(out_buf);
    }
    None
}

#[inline(always)]
fn find_nl_fast(buf: &[u8], start: usize) -> usize {
    let n = buf.len();
    let mut i = start;
    #[cfg(target_arch = "aarch64")]
    unsafe {
        use std::arch::aarch64::*;
        let nl = vdupq_n_u8(b'\n');
        while i + 16 <= n {
            let v = vld1q_u8(buf.as_ptr().add(i));
            let eq = vceqq_u8(v, nl);
            if vmaxvq_u8(eq) != 0 {
                for k in 0..16 {
                    if *buf.get_unchecked(i + k) == b'\n' {
                        return i + k;
                    }
                }
            }
            i += 16;
        }
    }
    #[cfg(target_arch = "x86_64")]
    unsafe {
        use std::arch::x86_64::*;
        let nl = _mm_set1_epi8(b'\n' as i8);
        while i + 16 <= n {
            let v = _mm_loadu_si128(buf.as_ptr().add(i) as *const __m128i);
            let mask = _mm_movemask_epi8(_mm_cmpeq_epi8(v, nl)) as u32;
            if mask != 0 {
                return i + mask.trailing_zeros() as usize;
            }
            i += 16;
        }
    }
    while i < n && unsafe { *buf.get_unchecked(i) } != b'\n' {
        i += 1;
    }
    i
}

type FastqPacked = (Vec<u64>, Vec<u64>, Vec<u64>, Vec<u16>, Vec<u64>, usize);

/// Multi-threaded NEON FASTQ 2-bit packer (A=0, C=1, G=2, T=3) + 2-bit Phred quality over any contiguous FASTQ byte slice.
fn parse_fastq_slice_neon(data: &[u8], threads: usize) -> FastqPacked {
    let len = data.len();
    if len == 0 {
        return (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(), 0);
    }
    let nt = threads.clamp(1, 16).min((len / 262_144).max(1));
    let mut cuts = vec![0usize];
    let step = len / nt;
    for t in 1..nt {
        let mut pos = t * step;
        if pos >= len { break; }
        pos = (find_nl_fast(data, pos) + 1).min(len);
        let mut found = pos;
        let mut scan = pos;
        for _ in 0..8 {
            if scan >= len { found = len; break; }
            if data[scan] == b'@' {
                let p1 = find_nl_fast(data, scan);
                let p2 = find_nl_fast(data, (p1 + 1).min(len));
                let p3 = (p2 + 1).min(len);
                if p3 < len && data[p3] == b'+' {
                    found = scan;
                    break;
                }
            }
            scan = (find_nl_fast(data, scan) + 1).min(len);
        }
        if found > *cuts.last().unwrap() && found < len {
            cuts.push(found);
        }
    }
    cuts.push(len);

    let chunks: Vec<FastqPacked> = std::thread::scope(|sc| {
        let hs: Vec<_> = cuts
            .windows(2)
            .map(|w| {
                let sl = &data[w[0]..w[1]];
                sc.spawn(move || {
                    let mut seq: Vec<u64> = Vec::with_capacity(sl.len() / 64 + 16);
                    let mut q2: Vec<u64> = Vec::with_capacity(sl.len() / 64 + 16);
                    let mut off: Vec<u64> = Vec::with_capacity(sl.len() / 400 + 16);
                    let mut lens: Vec<u16> = Vec::with_capacity(sl.len() / 400 + 16);
                    let mut npos: Vec<u64> = Vec::new();
                    let mut nb = 0usize;
                    let mut qnb = 0usize;
                    let mut cur_word = 0u64;
                    let mut bit_pos = 0u32;
                    let mut cur_qword = 0u64;
                    let mut qbit_pos = 0u32;
                    let mut last_read_len = 0usize;
                    let mut i = 0usize;
                    let n = sl.len();
                    let mut line_mod = 0u8;
                    while i < n {
                        let st = i;
                        let nl = find_nl_fast(sl, i);
                        if line_mod == 1 {
                            let mut end = nl;
                            if end > st && sl[end - 1] == b'\r' {
                                end -= 1;
                            }
                            let r = &sl[st..end];
                            let l = r.len().min(u16::MAX as usize);
                            last_read_len = l;
                            off.push(nb as u64);
                            lens.push(l as u16);
                            let mut j = 0usize;
                            #[cfg(target_arch = "aarch64")]
                            unsafe {
                                use std::arch::aarch64::*;
                                let m20 = vdupq_n_u8(0x20);
                                let va = vdupq_n_u8(b'a');
                                let vc = vdupq_n_u8(b'c');
                                let vg = vdupq_n_u8(b'g');
                                let vt = vdupq_n_u8(b't');
                                let m3 = vdupq_n_u8(3);
                                while j + 16 <= l {
                                    let v = vld1q_u8(r.as_ptr().add(j));
                                    let lo = vorrq_u8(v, m20);
                                    let ok = vorrq_u8(
                                        vorrq_u8(vceqq_u8(lo, va), vceqq_u8(lo, vc)),
                                        vorrq_u8(vceqq_u8(lo, vg), vceqq_u8(lo, vt)),
                                    );
                                    if vminvq_u8(ok) == 0xff {
                                        // (b>>1)&3 gives A=0,C=1,T=2,G=3; XOR with (bits>>1) swaps 2<->3 -> A=0,C=1,G=2,T=3!
                                        let bits = vandq_u8(vshrq_n_u8::<1>(v), m3);
                                        let codes = veorq_u8(bits, vshrq_n_u8::<1>(bits));
                                        let ev = vuzp1q_u8(codes, codes);
                                        let od = vuzp2q_u8(codes, codes);
                                        let p4 = vorrq_u8(ev, vshlq_n_u8::<2>(od));
                                        let ev2 = vuzp1q_u8(p4, p4);
                                        let od2 = vuzp2q_u8(p4, p4);
                                        let p8 = vorrq_u8(ev2, vshlq_n_u8::<4>(od2));
                                        let w32 = vgetq_lane_u32::<0>(vreinterpretq_u32_u8(p8)) as u64;
                                        cur_word |= w32 << bit_pos;
                                        if bit_pos >= 32 {
                                            seq.push(cur_word);
                                            cur_word = if bit_pos == 32 { 0 } else { w32 >> (64 - bit_pos) };
                                            bit_pos -= 32;
                                        } else {
                                            bit_pos += 32;
                                        }
                                        nb += 16;
                                        j += 16;
                                        continue;
                                    }
                                    break;
                                }
                            }
                            #[cfg(target_arch = "x86_64")]
                            unsafe {
                                use std::arch::x86_64::*;
                                let m20 = _mm_set1_epi8(0x20);
                                let va = _mm_set1_epi8(b'a' as i8);
                                let vc = _mm_set1_epi8(b'c' as i8);
                                let vg = _mm_set1_epi8(b'g' as i8);
                                let vt = _mm_set1_epi8(b't' as i8);
                                let m3 = _mm_set1_epi8(3);
                                let m1 = _mm_set1_epi8(1);
                                while j + 16 <= l {
                                    let v = _mm_loadu_si128(r.as_ptr().add(j) as *const __m128i);
                                    let lo = _mm_or_si128(v, m20);
                                    let ok = _mm_or_si128(
                                        _mm_or_si128(_mm_cmpeq_epi8(lo, va), _mm_cmpeq_epi8(lo, vc)),
                                        _mm_or_si128(_mm_cmpeq_epi8(lo, vg), _mm_cmpeq_epi8(lo, vt)),
                                    );
                                    if _mm_movemask_epi8(ok) == 0xffff {
                                        let bits = _mm_and_si128(_mm_srli_epi16(v, 1), m3);
                                        let hi = _mm_and_si128(_mm_srli_epi16(bits, 1), m1);
                                        let codes = _mm_xor_si128(bits, hi);
                                        let mut tmp = [0u8; 16];
                                        _mm_storeu_si128(tmp.as_mut_ptr() as *mut __m128i, codes);
                                        let mut w32 = 0u64;
                                        for k in 0..16 {
                                            w32 |= (tmp[k] as u64) << (2 * k);
                                        }
                                        cur_word |= w32 << bit_pos;
                                        if bit_pos >= 32 {
                                            seq.push(cur_word);
                                            cur_word = if bit_pos == 32 { 0 } else { w32 >> (64 - bit_pos) };
                                            bit_pos -= 32;
                                        } else {
                                            bit_pos += 32;
                                        }
                                        nb += 16;
                                        j += 16;
                                        continue;
                                    }
                                    break;
                                }
                            }
                            while j < l {
                                let ch = unsafe { *r.get_unchecked(j) };
                                let b = unsafe { *ENC_LUT.get_unchecked(ch as usize) };
                                if b > 3 {
                                    npos.push(nb as u64);
                                } else {
                                    cur_word |= (b as u64) << bit_pos;
                                }
                                nb += 1;
                                bit_pos += 2;
                                if bit_pos == 64 {
                                    seq.push(cur_word);
                                    cur_word = 0;
                                    bit_pos = 0;
                                }
                                j += 1;
                            }
                        } else if line_mod == 3 {
                            let mut end = nl;
                            if end > st && sl[end - 1] == b'\r' {
                                end -= 1;
                            }
                            let qr = &sl[st..end];
                            let ql = qr.len().min(last_read_len);
                            let mut jq = 0usize;
                            #[cfg(target_arch = "aarch64")]
                            unsafe {
                                use std::arch::aarch64::*;
                                let v48 = vdupq_n_u8(48);
                                let v58 = vdupq_n_u8(58);
                                let v63 = vdupq_n_u8(63);
                                let vz = vdupq_n_u8(0);
                                while jq + 16 <= ql {
                                    let v = vld1q_u8(qr.as_ptr().add(jq));
                                    let sum_neg = vaddq_u8(vaddq_u8(vcgeq_u8(v, v48), vcgeq_u8(v, v58)), vcgeq_u8(v, v63));
                                    let qc = vsubq_u8(vz, sum_neg);
                                    let ev = vuzp1q_u8(qc, qc);
                                    let od = vuzp2q_u8(qc, qc);
                                    let p4 = vorrq_u8(ev, vshlq_n_u8::<2>(od));
                                    let ev2 = vuzp1q_u8(p4, p4);
                                    let od2 = vuzp2q_u8(p4, p4);
                                    let p8 = vorrq_u8(ev2, vshlq_n_u8::<4>(od2));
                                    let w32 = vgetq_lane_u32::<0>(vreinterpretq_u32_u8(p8)) as u64;
                                    cur_qword |= w32 << qbit_pos;
                                    if qbit_pos >= 32 {
                                        q2.push(cur_qword);
                                        cur_qword = if qbit_pos == 32 { 0 } else { w32 >> (64 - qbit_pos) };
                                        qbit_pos -= 32;
                                    } else {
                                        qbit_pos += 32;
                                    }
                                    qnb += 16;
                                    jq += 16;
                                }
                            }
                            #[cfg(target_arch = "x86_64")]
                            unsafe {
                                use std::arch::x86_64::*;
                                let bias = _mm_set1_epi8(-128i8);
                                let v47 = _mm_set1_epi8((47u8 ^ 0x80) as i8);
                                let v57 = _mm_set1_epi8((57u8 ^ 0x80) as i8);
                                let v62 = _mm_set1_epi8((62u8 ^ 0x80) as i8);
                                let vz = _mm_setzero_si128();
                                while jq + 16 <= ql {
                                    let v = _mm_xor_si128(_mm_loadu_si128(qr.as_ptr().add(jq) as *const __m128i), bias);
                                    let s = _mm_add_epi8(
                                        _mm_add_epi8(_mm_cmpgt_epi8(v, v47), _mm_cmpgt_epi8(v, v57)),
                                        _mm_cmpgt_epi8(v, v62),
                                    );
                                    let qc = _mm_sub_epi8(vz, s);
                                    let mut tmp = [0u8; 16];
                                    _mm_storeu_si128(tmp.as_mut_ptr() as *mut __m128i, qc);
                                    let mut w32 = 0u64;
                                    for k in 0..16 {
                                        w32 |= (tmp[k] as u64) << (2 * k);
                                    }
                                    cur_qword |= w32 << qbit_pos;
                                    if qbit_pos >= 32 {
                                        q2.push(cur_qword);
                                        cur_qword = if qbit_pos == 32 { 0 } else { w32 >> (64 - qbit_pos) };
                                        qbit_pos -= 32;
                                    } else {
                                        qbit_pos += 32;
                                    }
                                    qnb += 16;
                                    jq += 16;
                                }
                            }
                            while jq < ql {
                                let q = unsafe { *QUAL_LUT.get_unchecked(*qr.get_unchecked(jq) as usize) };
                                cur_qword |= (q as u64) << qbit_pos;
                                qnb += 1;
                                qbit_pos += 2;
                                if qbit_pos == 64 {
                                    q2.push(cur_qword);
                                    cur_qword = 0;
                                    qbit_pos = 0;
                                }
                                jq += 1;
                            }
                            for _ in ql..last_read_len {
                                cur_qword |= 3u64 << qbit_pos;
                                qnb += 1;
                                qbit_pos += 2;
                                if qbit_pos == 64 {
                                    q2.push(cur_qword);
                                    cur_qword = 0;
                                    qbit_pos = 0;
                                }
                            }
                        }
                        line_mod = (line_mod + 1) & 3;
                        i = nl + 1;
                    }
                    while qnb < nb {
                        cur_qword |= 3u64 << qbit_pos;
                        qnb += 1;
                        qbit_pos += 2;
                        if qbit_pos == 64 {
                            q2.push(cur_qword);
                            cur_qword = 0;
                            qbit_pos = 0;
                        }
                    }
                    if bit_pos > 0 {
                        seq.push(cur_word);
                    }
                    if qbit_pos > 0 {
                        q2.push(cur_qword);
                    }
                    debug_assert_eq!(seq.len(), q2.len());
                    (seq, q2, off, lens, npos, nb)
                })
            })
            .collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });

    let tot_words: usize = chunks.iter().map(|c| c.0.len()).sum();
    let tot_reads: usize = chunks.iter().map(|c| c.3.len()).sum();
    let mut seq = Vec::with_capacity(tot_words);
    let mut q2 = Vec::with_capacity(tot_words);
    let mut off = Vec::with_capacity(tot_reads);
    let mut lens = Vec::with_capacity(tot_reads);
    let mut npos = Vec::new();
    let mut nb = 0usize;
    for (cs, cq, co, cl, cn, cnb) in chunks {
        let base = (seq.len() * 32) as u64;
        seq.extend_from_slice(&cs);
        q2.extend_from_slice(&cq);
        off.extend(co.into_iter().map(|x| x + base));
        lens.extend_from_slice(&cl);
        npos.extend(cn.into_iter().map(|x| x + base));
        nb += cnb;
    }
    (seq, q2, off, lens, npos, nb)
}

fn load_single_fastq_stream_raw(path: &str, threads: usize) -> FastqPacked {
    use std::io::Read;
    let mut f = std::fs::File::open(path).expect("open fastq");
    let mut raw = Vec::new();
    f.read_to_end(&mut raw).expect("read fastq stream");
    if raw.len() >= 2 && raw[0] == 0x1f && raw[1] == 0x8b {
        // gzipped stream from pipe/FIFO: decompress via libdeflate in memory
        let d = unsafe { libdeflate_alloc_decompressor() };
        let mut cap = (raw.len().saturating_mul(4)).max(4 * 1024 * 1024);
        let mut out = vec![0u8; cap];
        let mut in_pos = 0usize;
        let mut out_pos = 0usize;
        while in_pos < raw.len() {
            let mut ai = 0usize;
            let mut ao = 0usize;
            let r = unsafe {
                libdeflate_gzip_decompress_ex(
                    d,
                    raw.as_ptr().add(in_pos) as *const std::ffi::c_void,
                    raw.len() - in_pos,
                    out.as_mut_ptr().add(out_pos) as *mut std::ffi::c_void,
                    cap - out_pos,
                    &mut ai,
                    &mut ao,
                )
            };
            if r == LIBDEFLATE_SUCCESS && ai > 0 {
                in_pos += ai;
                out_pos += ao;
            } else if r == LIBDEFLATE_INSUFFICIENT_SPACE {
                cap = cap.saturating_mul(2);
                out.resize(cap, 0);
            } else {
                break;
            }
        }
        unsafe { libdeflate_free_decompressor(d); }
        if in_pos == raw.len() {
            return parse_fastq_slice_neon(&out[..out_pos], threads);
        }
    }
    parse_fastq_slice_neon(&raw, threads)
}

fn load_single_fastq_mmap(path: &str, threads: usize) -> FastqPacked {
    if let Some(buf) = mmap_ro(path) {
        let sl = buf.as_slice();
        if sl.len() >= 2 && sl[0] == 0x1f && sl[1] == 0x8b {
            drop(buf);
            return load_single_fastq_fast(path, threads);
        }
        return parse_fastq_slice_neon(sl, threads);
    }
    load_single_fastq_stream_raw(path, threads)
}

/// Fast single-file FASTQ loader: libdeflate + parallel NEON 2-bit pack with seamless pigz fallback.
fn load_single_fastq_fast(path: &str, threads: usize) -> FastqPacked {
    if let Some(buf) = decompress_gz_libdeflate(path, threads) {
        return parse_fastq_slice_neon(buf.as_slice(), threads);
    }
    load_single_fastq_pigz(path)
}

/// Streaming pigz fallback for multi-member non-BGZF or >12 GiB compressed files.
fn load_single_fastq_pigz(path: &str) -> FastqPacked {
    use std::io::Read;
    let mut gz = open_gz(path);
    let mut seq: Vec<u64> = Vec::with_capacity(1 << 20);
    let mut q2: Vec<u64> = Vec::with_capacity(1 << 20);
    let mut off: Vec<u64> = Vec::with_capacity(1 << 18);
    let mut lens: Vec<u16> = Vec::with_capacity(1 << 18);
    let mut npos: Vec<u64> = Vec::new();
    let mut nb = 0usize;
    let mut qnb = 0usize;
    let mut cur_word = 0u64;
    let mut bit_pos = 0u32;
    let mut cur_qword = 0u64;
    let mut qbit_pos = 0u32;
    let mut last_read_len = 0usize;

    let mut buf = vec![0u8; 1 << 22];
    let mut carry = Vec::<u8>::new();
    let mut line_mod = 0u8;
    loop {
        let n = gz.rd.read(&mut buf).unwrap();
        let using_carry = !carry.is_empty();
        if using_carry {
            carry.extend_from_slice(&buf[..n]);
        }
        let data: &[u8] = if using_carry { &carry[..] } else { &buf[..n] };
        if data.is_empty() {
            break;
        }
        let mut st = 0usize;
        for i in 0..data.len() {
            if data[i] == b'\n' {
                if line_mod == 1 {
                    let mut end = i;
                    if end > st && data[end - 1] == b'\r' {
                        end -= 1;
                    }
                    let sl = &data[st..end];
                    let l = sl.len().min(u16::MAX as usize);
                    last_read_len = l;
                    off.push(nb as u64);
                    lens.push(l as u16);
                    for &ch in &sl[..l] {
                        let b = unsafe { *ENC_LUT.get_unchecked(ch as usize) };
                        if b > 3 {
                            npos.push(nb as u64);
                        } else {
                            cur_word |= (b as u64) << bit_pos;
                        }
                        nb += 1;
                        bit_pos += 2;
                        if bit_pos == 64 {
                            seq.push(cur_word);
                            cur_word = 0;
                            bit_pos = 0;
                        }
                    }
                } else if line_mod == 3 {
                    let mut end = i;
                    if end > st && data[end - 1] == b'\r' {
                        end -= 1;
                    }
                    let qr = &data[st..end];
                    let ql = qr.len().min(last_read_len);
                    for &ch in &qr[..ql] {
                        let q = unsafe { *QUAL_LUT.get_unchecked(ch as usize) };
                        cur_qword |= (q as u64) << qbit_pos;
                        qnb += 1;
                        qbit_pos += 2;
                        if qbit_pos == 64 {
                            q2.push(cur_qword);
                            cur_qword = 0;
                            qbit_pos = 0;
                        }
                    }
                    for _ in ql..last_read_len {
                        cur_qword |= 3u64 << qbit_pos;
                        qnb += 1;
                        qbit_pos += 2;
                        if qbit_pos == 64 {
                            q2.push(cur_qword);
                            cur_qword = 0;
                            qbit_pos = 0;
                        }
                    }
                }
                line_mod = (line_mod + 1) & 3;
                st = i + 1;
            }
        }
        if n == 0 {
            if st < data.len() {
                let mut end = data.len();
                if end > st && data[end - 1] == b'\r' {
                    end -= 1;
                }
                let sl = &data[st..end];
                if line_mod == 1 {
                    let l = sl.len().min(u16::MAX as usize);
                    off.push(nb as u64);
                    lens.push(l as u16);
                    for &ch in &sl[..l] {
                        let b = unsafe { *ENC_LUT.get_unchecked(ch as usize) };
                        if b > 3 {
                            npos.push(nb as u64);
                        } else {
                            cur_word |= (b as u64) << bit_pos;
                        }
                        nb += 1;
                        bit_pos += 2;
                        if bit_pos == 64 {
                            seq.push(cur_word);
                            cur_word = 0;
                            bit_pos = 0;
                        }
                    }
                } else if line_mod == 3 {
                    let ql = sl.len().min(last_read_len);
                    for &ch in &sl[..ql] {
                        let q = unsafe { *QUAL_LUT.get_unchecked(ch as usize) };
                        cur_qword |= (q as u64) << qbit_pos;
                        qnb += 1;
                        qbit_pos += 2;
                        if qbit_pos == 64 {
                            q2.push(cur_qword);
                            cur_qword = 0;
                            qbit_pos = 0;
                        }
                    }
                    for _ in ql..last_read_len {
                        cur_qword |= 3u64 << qbit_pos;
                        qnb += 1;
                        qbit_pos += 2;
                        if qbit_pos == 64 {
                            q2.push(cur_qword);
                            cur_qword = 0;
                            qbit_pos = 0;
                        }
                    }
                }
            }
            break;
        }
        if st < data.len() {
            carry = data[st..].to_vec();
        } else {
            carry.clear();
        }
    }
    while qnb < nb {
        cur_qword |= 3u64 << qbit_pos;
        qnb += 1;
        qbit_pos += 2;
        if qbit_pos == 64 {
            q2.push(cur_qword);
            cur_qword = 0;
            qbit_pos = 0;
        }
    }
    if bit_pos > 0 {
        seq.push(cur_word);
    }
    if qbit_pos > 0 {
        q2.push(cur_qword);
    }
    gz.child.wait().ok();
    debug_assert_eq!(seq.len(), q2.len());
    (seq, q2, off, lens, npos, nb)
}

fn load_pair(r1: &str, r2: &str, threads: usize) -> Packed {
    let tp = threads.clamp(1, 16);
    let load_one = |p: &str| {
        if p.ends_with(".gz") {
            load_single_fastq_fast(p, tp)
        } else {
            load_single_fastq_mmap(p, tp)
        }
    };
    let ((s1, q1, o1, l1, n1, _nb1), (s2, q2, o2, l2, n2, _nb2)) = std::thread::scope(|sc| {
        let h1 = sc.spawn(|| load_one(r1));
        let h2 = sc.spawn(|| load_one(r2));
        (h1.join().unwrap(), h2.join().unwrap())
    });
    let npairs = l1.len().min(l2.len());
    let tot_bases: usize = l1[..npairs].iter().map(|&x| x as usize).sum::<usize>()
        + l2[..npairs].iter().map(|&x| x as usize).sum::<usize>();
    let mut pk = Packed {
        seq: Vec::with_capacity((tot_bases + 31) / 32 + 1),
        q2: Vec::with_capacity((tot_bases + 31) / 32 + 1),
        lens: Vec::with_capacity(npairs * 2),
        npos: Vec::with_capacity(n1.len() + n2.len()),
        nb: 0,
    };
    let mut cur_word = 0u64;
    let mut cur_qword = 0u64;
    let mut bit_pos = 0u32;
    let mut ni1 = 0usize;
    let mut ni2 = 0usize;
    let mut append_read = |src_seq: &[u64], src_q: &[u64], a: usize, l: usize, src_n: &[u64], ni: &mut usize| {
        let b = a + l;
        let out_base = pk.nb as u64;
        while *ni < src_n.len() && (src_n[*ni] as usize) < a {
            *ni += 1;
        }
        while *ni < src_n.len() && (src_n[*ni] as usize) < b {
            pk.npos.push(out_base + (src_n[*ni] - a as u64));
            *ni += 1;
        }
        let mut j = a;
        while j < b {
            let w = unsafe { *src_seq.get_unchecked(j >> 5) };
            let qw = unsafe { *src_q.get_unchecked(j >> 5) };
            let sh = 2 * (j & 31);
            let avail = (32 - (j & 31)).min(b - j);
            let space = (64 - bit_pos) as usize / 2;
            let take = avail.min(space);
            let mask = if take == 32 { !0u64 } else { (1u64 << (2 * take)) - 1 };
            cur_word |= ((w >> sh) & mask) << bit_pos;
            cur_qword |= ((qw >> sh) & mask) << bit_pos;
            bit_pos += (2 * take) as u32;
            j += take;
            if bit_pos == 64 {
                pk.seq.push(cur_word);
                pk.q2.push(cur_qword);
                cur_word = 0;
                cur_qword = 0;
                bit_pos = 0;
            }
        }
        pk.nb += l;
        pk.lens.push(l as u16);
    };
    for p in 0..npairs {
        append_read(&s1, &q1, o1[p] as usize, l1[p] as usize, &n1, &mut ni1);
        append_read(&s2, &q2, o2[p] as usize, l2[p] as usize, &n2, &mut ni2);
    }
    if bit_pos > 0 {
        pk.seq.push(cur_word);
        pk.q2.push(cur_qword);
    }
    pk
}

/// Streaming zero-disk interleaved paired-end FASTQ reader (supports `-` for stdin from
/// `fasterq-dump --stdout --split-spot --skip-technical`, plain files, or gzipped files/FIFOs).
/// Enforces optional `max_bases` cleanly at paired-read boundaries (`lens.len() % 2 == 0`).
fn load_interleaved_stream(path: &str, max_bases: usize) -> Packed {
    use std::io::Read;
    let mut child_guard: Option<std::process::Child> = None;
    let mut reader: Box<dyn Read> = if path == "-" {
        Box::new(std::io::BufReader::with_capacity(1 << 22, std::io::stdin()))
    } else {
        let mut f = std::fs::File::open(path).expect("open interleaved fastq");
        let mut magic = [0u8; 2];
        let n = f.read(&mut magic).unwrap_or(0);
        if n == 2 && magic[0] == 0x1f && magic[1] == 0x8b {
            drop(f);
            let mut cmd = if std::process::Command::new("pigz").arg("--version").stdout(std::process::Stdio::null()).stderr(std::process::Stdio::null()).status().is_ok() {
                let mut c = std::process::Command::new("pigz");
                c.args(["-dc", path]);
                c
            } else {
                let mut c = std::process::Command::new("gzip");
                c.args(["-dc", path]);
                c
            };
            let mut ch = cmd.stdout(std::process::Stdio::piped()).spawn().expect("spawn gzip/pigz for interleaved");
            let out = ch.stdout.take().unwrap();
            child_guard = Some(ch);
            Box::new(std::io::BufReader::with_capacity(1 << 22, out))
        } else {
            use std::io::Seek;
            let _ = f.seek(std::io::SeekFrom::Start(0));
            Box::new(std::io::BufReader::with_capacity(1 << 22, f))
        }
    };

    let mut seq: Vec<u64> = Vec::with_capacity(1 << 20);
    let mut q2: Vec<u64> = Vec::with_capacity(1 << 20);
    let mut lens: Vec<u16> = Vec::with_capacity(1 << 18);
    let mut npos: Vec<u64> = Vec::new();
    let mut nb = 0usize;
    let mut qnb = 0usize;
    let mut cur_word = 0u64;
    let mut bit_pos = 0u32;
    let mut cur_qword = 0u64;
    let mut qbit_pos = 0u32;
    let mut last_read_len = 0usize;

    let mut buf = vec![0u8; 1 << 22];
    let mut carry = Vec::<u8>::new();
    let mut line_mod = 0u8;
    let mut hit_cap = false;

    loop {
        let n = reader.read(&mut buf).unwrap_or(0);
        let using_carry = !carry.is_empty();
        if using_carry {
            carry.extend_from_slice(&buf[..n]);
        }
        let data: &[u8] = if using_carry { &carry[..] } else { &buf[..n] };
        if data.is_empty() {
            break;
        }
        let mut st = 0usize;
        let dlen = data.len();
        while st < dlen {
            let nl = find_nl_fast(data, st);
            if nl >= dlen {
                break;
            }
            if line_mod == 1 {
                let mut end = nl;
                if end > st && data[end - 1] == b'\r' {
                    end -= 1;
                }
                let sl = &data[st..end];
                let l = sl.len().min(u16::MAX as usize);
                last_read_len = l;
                lens.push(l as u16);
                for &ch in &sl[..l] {
                    let b = unsafe { *ENC_LUT.get_unchecked(ch as usize) };
                    if b > 3 {
                        npos.push(nb as u64);
                    } else {
                        cur_word |= (b as u64) << bit_pos;
                    }
                    nb += 1;
                    bit_pos += 2;
                    if bit_pos == 64 {
                        seq.push(cur_word);
                        cur_word = 0;
                        bit_pos = 0;
                    }
                }
            } else if line_mod == 3 {
                let mut end = nl;
                if end > st && data[end - 1] == b'\r' {
                    end -= 1;
                }
                let qr = &data[st..end];
                let ql = qr.len().min(last_read_len);
                for &ch in &qr[..ql] {
                    let q = unsafe { *QUAL_LUT.get_unchecked(ch as usize) };
                    cur_qword |= (q as u64) << qbit_pos;
                    qnb += 1;
                    qbit_pos += 2;
                    if qbit_pos == 64 {
                        q2.push(cur_qword);
                        cur_qword = 0;
                        qbit_pos = 0;
                    }
                }
                for _ in ql..last_read_len {
                    qnb += 1;
                    qbit_pos += 2;
                    if qbit_pos == 64 {
                        q2.push(cur_qword);
                        cur_qword = 0;
                        qbit_pos = 0;
                    }
                }
                if max_bases > 0 && nb >= max_bases && (lens.len() & 1) == 0 {
                    hit_cap = true;
                    line_mod = 0;
                    break;
                }
            }
            line_mod = (line_mod + 1) & 3;
            st = nl + 1;
        }
        if hit_cap {
            break;
        }
        if n == 0 {
            if st < dlen && line_mod == 3 {
                let mut end = dlen;
                if end > st && data[end - 1] == b'\r' { end -= 1; }
                let qr = &data[st..end];
                let ql = qr.len().min(last_read_len);
                for &ch in &qr[..ql] {
                    let q = unsafe { *QUAL_LUT.get_unchecked(ch as usize) };
                    cur_qword |= (q as u64) << qbit_pos;
                    qnb += 1;
                    qbit_pos += 2;
                    if qbit_pos == 64 { q2.push(cur_qword); cur_qword = 0; qbit_pos = 0; }
                }
                for _ in ql..last_read_len {
                    qnb += 1;
                    qbit_pos += 2;
                    if qbit_pos == 64 { q2.push(cur_qword); cur_qword = 0; qbit_pos = 0; }
                }
            }
            break;
        }
        if st < dlen {
            if !using_carry {
                carry.extend_from_slice(&buf[st..n]);
            } else {
                let rem = dlen - st;
                carry.copy_within(st.., 0);
                carry.truncate(rem);
            }
        } else if using_carry {
            carry.clear();
        }
    }
    if let Some(mut ch) = child_guard {
        let _ = ch.kill();
        let _ = ch.wait();
    }
    if (lens.len() & 1) == 1 {
        let drop_l = lens.pop().unwrap() as usize;
        nb -= drop_l;
        qnb = qnb.saturating_sub(drop_l);
        while let Some(&p) = npos.last() {
            if (p as usize) >= nb { npos.pop(); } else { break; }
        }
        let target_words = nb / 32;
        if seq.len() > target_words {
            cur_word = seq[target_words];
            seq.truncate(target_words);
        }
        bit_pos = ((nb & 31) * 2) as u32;
        if bit_pos > 0 {
            cur_word &= (1u64 << bit_pos) - 1;
        } else {
            cur_word = 0;
        }
        if q2.len() > target_words {
            cur_qword = q2[target_words];
            q2.truncate(target_words);
        }
        qbit_pos = bit_pos;
        if qbit_pos > 0 {
            cur_qword &= (1u64 << qbit_pos) - 1;
        } else {
            cur_qword = 0;
        }
    }
    if bit_pos > 0 {
        seq.push(cur_word);
    }
    while qnb < nb {
        qnb += 1;
        qbit_pos += 2;
        if qbit_pos == 64 {
            q2.push(cur_qword);
            cur_qword = 0;
            qbit_pos = 0;
        }
    }
    if qbit_pos > 0 {
        q2.push(cur_qword);
    }
    Packed { seq, q2, lens, npos, nb }
}

fn load_pair_ex(r1: &str, r2: &str, per_file_threads: usize, max_bases: usize, bounded_ram: bool) -> Packed {
    let load_one = |p: &str| {
        if bounded_ram && (p.ends_with(".gz") || p.ends_with(".bgz")) {
            if let Ok(md) = std::fs::metadata(p) {
                if md.len() > 250 * 1024 * 1024 {
                    return load_single_fastq_pigz(p);
                }
            }
        }
        if p.ends_with(".gz") || p.ends_with(".bgz") {
            load_single_fastq_fast(p, per_file_threads)
        } else {
            load_single_fastq_mmap(p, per_file_threads)
        }
    };
    let ((s1, q1, o1, l1, n1, _), (s2, q2, o2, l2, n2, _)) = if bounded_ram {
        let a = load_one(r1);
        let b = load_one(r2);
        (a, b)
    } else {
        std::thread::scope(|sc| {
            let h1 = sc.spawn(|| load_one(r1));
            let h2 = sc.spawn(|| load_one(r2));
            (h1.join().unwrap(), h2.join().unwrap())
        })
    };
    let mut npairs = l1.len().min(l2.len());
    if max_bases > 0 {
        let mut acc = 0usize;
        let mut cut = npairs;
        for p in 0..npairs {
            acc += l1[p] as usize + l2[p] as usize;
            if acc >= max_bases {
                cut = p + 1;
                break;
            }
        }
        npairs = cut;
    }
    let tot_bases: usize = l1[..npairs].iter().map(|&x| x as usize).sum::<usize>()
        + l2[..npairs].iter().map(|&x| x as usize).sum::<usize>();
    let mut pk = Packed {
        seq: Vec::with_capacity((tot_bases + 31) / 32 + 1),
        q2: Vec::with_capacity((tot_bases + 31) / 32 + 1),
        lens: Vec::with_capacity(npairs * 2),
        npos: Vec::with_capacity(n1.len() + n2.len()),
        nb: 0,
    };
    let mut cur_word = 0u64;
    let mut cur_qword = 0u64;
    let mut bit_pos = 0u32;
    let mut ni1 = 0usize;
    let mut ni2 = 0usize;
    let mut append_read = |src_seq: &[u64], src_q: &[u64], a: usize, l: usize, src_n: &[u64], ni: &mut usize| {
        let b = a + l;
        let out_base = pk.nb as u64;
        while *ni < src_n.len() && (src_n[*ni] as usize) < a {
            *ni += 1;
        }
        while *ni < src_n.len() && (src_n[*ni] as usize) < b {
            pk.npos.push(out_base + (src_n[*ni] - a as u64));
            *ni += 1;
        }
        let mut j = a;
        while j < b {
            let w = unsafe { *src_seq.get_unchecked(j >> 5) };
            let qw = unsafe { *src_q.get_unchecked(j >> 5) };
            let sh = 2 * (j & 31);
            let avail = (32 - (j & 31)).min(b - j);
            let space = (64 - bit_pos) as usize / 2;
            let take = avail.min(space);
            let mask = if take == 32 { !0u64 } else { (1u64 << (2 * take)) - 1 };
            cur_word |= ((w >> sh) & mask) << bit_pos;
            cur_qword |= ((qw >> sh) & mask) << bit_pos;
            bit_pos += (2 * take) as u32;
            j += take;
            if bit_pos == 64 {
                pk.seq.push(cur_word);
                pk.q2.push(cur_qword);
                cur_word = 0;
                cur_qword = 0;
                bit_pos = 0;
            }
        }
        pk.nb += l;
        pk.lens.push(l as u16);
    };
    for p in 0..npairs {
        append_read(&s1, &q1, o1[p] as usize, l1[p] as usize, &n1, &mut ni1);
        append_read(&s2, &q2, o2[p] as usize, l2[p] as usize, &n2, &mut ni2);
    }
    if bit_pos > 0 {
        pk.seq.push(cur_word);
        pk.q2.push(cur_qword);
    }
    pk
}

pub fn load_reads(pairs: &[(String, String)]) -> Reads {
    let tp = std::env::var("MAGS_THREADS").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(8).clamp(1, 8);
    load_reads_threads(pairs, tp)
}


/// Open a plain, gzipped, or stdin (`-`) reader for streaming FASTA/FASTQ.
fn open_stream_reader(path: &str) -> (Box<dyn std::io::Read>, Option<std::process::Child>) {
    use std::io::Read;
    if path == "-" {
        return (Box::new(std::io::BufReader::with_capacity(1 << 22, std::io::stdin())), None);
    }
    let mut f = std::fs::File::open(path).expect("open read stream");
    let mut magic = [0u8; 2];
    let n = f.read(&mut magic).unwrap_or(0);
    if n == 2 && magic[0] == 0x1f && magic[1] == 0x8b {
        drop(f);
        let mut cmd = if std::process::Command::new("pigz")
            .arg("--version")
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status()
            .is_ok()
        {
            let mut c = std::process::Command::new("pigz");
            c.args(["-dc", path]);
            c
        } else {
            let mut c = std::process::Command::new("gzip");
            c.args(["-dc", path]);
            c
        };
        let mut ch = cmd.stdout(std::process::Stdio::piped()).spawn().expect("spawn gzip/pigz for fasta stream");
        let out = ch.stdout.take().unwrap();
        (Box::new(std::io::BufReader::with_capacity(1 << 22, out)), Some(ch))
    } else {
        use std::io::Seek;
        let _ = f.seek(std::io::SeekFrom::Start(0));
        (Box::new(std::io::BufReader::with_capacity(1 << 22, f)), None)
    }
}

/// Streaming zero-disk interleaved paired-end FASTA reader (supports `-` for stdin from
/// `fasterq-dump --fasta-unsorted --split-spot --stdout`, plain files, or gzipped files).
/// Supports both single-line and multi-line FASTA sequences, sets uniform Q37 (no_qual) with
/// ZERO bytes allocated for `q2`, and enforces `max_bases` cleanly at paired-read boundaries.
fn load_interleaved_fasta_stream(path: &str, max_bases: usize) -> Packed {
    let (mut reader, child_guard) = open_stream_reader(path);
    let mut seq: Vec<u64> = Vec::with_capacity(1 << 20);
    let mut lens: Vec<u16> = Vec::with_capacity(1 << 18);
    let mut npos: Vec<u64> = Vec::new();
    let mut nb = 0usize;
    let mut cur_word = 0u64;
    let mut bit_pos = 0u32;
    let mut in_read = false;
    let mut cur_len = 0usize;

    let mut buf = vec![0u8; 1 << 22];
    let mut carry = Vec::<u8>::new();
    let mut hit_cap = false;

    loop {
        let n = reader.read(&mut buf).unwrap_or(0);
        let using_carry = !carry.is_empty();
        if using_carry {
            carry.extend_from_slice(&buf[..n]);
        }
        let data: &[u8] = if using_carry { &carry[..] } else { &buf[..n] };
        if data.is_empty() {
            break;
        }
        let mut st = 0usize;
        let dlen = data.len();
        while st < dlen {
            let nl = find_nl_fast(data, st);
            if nl >= dlen {
                break;
            }
            let mut end = nl;
            if end > st && data[end - 1] == b'\r' {
                end -= 1;
            }
            if end > st {
                let line = &data[st..end];
                if line[0] == b'>' {
                    if in_read {
                        lens.push(cur_len as u16);
                        if max_bases > 0 && nb >= max_bases && (lens.len() & 1) == 0 {
                            hit_cap = true;
                            in_read = false;
                            break;
                        }
                    }
                    in_read = true;
                    cur_len = 0;
                } else if in_read {
                    let avail = (u16::MAX as usize).saturating_sub(cur_len);
                    let take = line.len().min(avail);
                    for &ch in &line[..take] {
                        let b = unsafe { *ENC_LUT.get_unchecked(ch as usize) };
                        if b > 3 {
                            npos.push(nb as u64);
                        } else {
                            cur_word |= (b as u64) << bit_pos;
                        }
                        nb += 1;
                        cur_len += 1;
                        bit_pos += 2;
                        if bit_pos == 64 {
                            seq.push(cur_word);
                            cur_word = 0;
                            bit_pos = 0;
                        }
                    }
                }
            }
            st = nl + 1;
        }
        if hit_cap {
            break;
        }
        if n == 0 {
            if st < dlen && in_read {
                let mut end = dlen;
                if end > st && data[end - 1] == b'\r' {
                    end -= 1;
                }
                if end > st && data[st] != b'>' {
                    let line = &data[st..end];
                    let avail = (u16::MAX as usize).saturating_sub(cur_len);
                    let take = line.len().min(avail);
                    for &ch in &line[..take] {
                        let b = unsafe { *ENC_LUT.get_unchecked(ch as usize) };
                        if b > 3 {
                            npos.push(nb as u64);
                        } else {
                            cur_word |= (b as u64) << bit_pos;
                        }
                        nb += 1;
                        cur_len += 1;
                        bit_pos += 2;
                        if bit_pos == 64 {
                            seq.push(cur_word);
                            cur_word = 0;
                            bit_pos = 0;
                        }
                    }
                }
            }
            break;
        }
        if st < dlen {
            if !using_carry {
                carry.extend_from_slice(&buf[st..n]);
            } else {
                let rem = dlen - st;
                carry.copy_within(st.., 0);
                carry.truncate(rem);
            }
        } else if using_carry {
            carry.clear();
        }
    }
    if !hit_cap && in_read {
        lens.push(cur_len as u16);
    }
    if let Some(mut ch) = child_guard {
        let _ = ch.kill();
        let _ = ch.wait();
    }
    if (lens.len() & 1) == 1 {
        let drop_l = lens.pop().unwrap() as usize;
        nb -= drop_l;
        while let Some(&p) = npos.last() {
            if (p as usize) >= nb {
                npos.pop();
            } else {
                break;
            }
        }
        let target_words = nb / 32;
        if seq.len() > target_words {
            cur_word = seq[target_words];
            seq.truncate(target_words);
        }
        bit_pos = ((nb & 31) * 2) as u32;
        if bit_pos > 0 {
            cur_word &= (1u64 << bit_pos) - 1;
        } else {
            cur_word = 0;
        }
    }
    if bit_pos > 0 {
        seq.push(cur_word);
    }
    Packed { seq, q2: Vec::new(), lens, npos, nb }
}

/// Read a single FASTA file (plain or `.gz`, single-line or multi-line) into packed 2-bit DNA
/// with ZERO quality allocation.
fn load_single_fasta_stream(path: &str, max_bases_half: usize) -> (Vec<u64>, Vec<u16>, Vec<u64>, usize) {
    let (mut reader, child_guard) = open_stream_reader(path);
    let mut seq: Vec<u64> = Vec::with_capacity(1 << 20);
    let mut lens: Vec<u16> = Vec::with_capacity(1 << 18);
    let mut npos: Vec<u64> = Vec::new();
    let mut nb = 0usize;
    let mut cur_word = 0u64;
    let mut bit_pos = 0u32;
    let mut in_read = false;
    let mut cur_len = 0usize;

    let mut buf = vec![0u8; 1 << 22];
    let mut carry = Vec::<u8>::new();
    let mut hit_cap = false;

    loop {
        let n = reader.read(&mut buf).unwrap_or(0);
        let using_carry = !carry.is_empty();
        if using_carry {
            carry.extend_from_slice(&buf[..n]);
        }
        let data: &[u8] = if using_carry { &carry[..] } else { &buf[..n] };
        if data.is_empty() {
            break;
        }
        let mut st = 0usize;
        let dlen = data.len();
        while st < dlen {
            let nl = find_nl_fast(data, st);
            if nl >= dlen {
                break;
            }
            let mut end = nl;
            if end > st && data[end - 1] == b'\r' {
                end -= 1;
            }
            if end > st {
                let line = &data[st..end];
                if line[0] == b'>' {
                    if in_read {
                        lens.push(cur_len as u16);
                        if max_bases_half > 0 && nb >= max_bases_half {
                            hit_cap = true;
                            in_read = false;
                            break;
                        }
                    }
                    in_read = true;
                    cur_len = 0;
                } else if in_read {
                    let avail = (u16::MAX as usize).saturating_sub(cur_len);
                    let take = line.len().min(avail);
                    for &ch in &line[..take] {
                        let b = unsafe { *ENC_LUT.get_unchecked(ch as usize) };
                        if b > 3 {
                            npos.push(nb as u64);
                        } else {
                            cur_word |= (b as u64) << bit_pos;
                        }
                        nb += 1;
                        cur_len += 1;
                        bit_pos += 2;
                        if bit_pos == 64 {
                            seq.push(cur_word);
                            cur_word = 0;
                            bit_pos = 0;
                        }
                    }
                }
            }
            st = nl + 1;
        }
        if hit_cap {
            break;
        }
        if n == 0 {
            if st < dlen && in_read {
                let mut end = dlen;
                if end > st && data[end - 1] == b'\r' {
                    end -= 1;
                }
                if end > st && data[st] != b'>' {
                    let line = &data[st..end];
                    let avail = (u16::MAX as usize).saturating_sub(cur_len);
                    let take = line.len().min(avail);
                    for &ch in &line[..take] {
                        let b = unsafe { *ENC_LUT.get_unchecked(ch as usize) };
                        if b > 3 {
                            npos.push(nb as u64);
                        } else {
                            cur_word |= (b as u64) << bit_pos;
                        }
                        nb += 1;
                        cur_len += 1;
                        bit_pos += 2;
                        if bit_pos == 64 {
                            seq.push(cur_word);
                            cur_word = 0;
                            bit_pos = 0;
                        }
                    }
                }
            }
            break;
        }
        if st < dlen {
            if !using_carry {
                carry.extend_from_slice(&buf[st..n]);
            } else {
                let rem = dlen - st;
                carry.copy_within(st.., 0);
                carry.truncate(rem);
            }
        } else if using_carry {
            carry.clear();
        }
    }
    if !hit_cap && in_read {
        lens.push(cur_len as u16);
    }
    if let Some(mut ch) = child_guard {
        let _ = ch.kill();
        let _ = ch.wait();
    }
    if bit_pos > 0 {
        seq.push(cur_word);
    }
    (seq, lens, npos, nb)
}

/// Load paired-end FASTA files `(r1, r2)` (plain or `.gz`, single-line or multi-line) with
/// ZERO bytes allocated for `q2` (uniform Q37 / `no_qual`).
fn load_pair_fasta_ex(r1: &str, r2: &str, max_bases: usize) -> Packed {
    let half_cap = if max_bases > 0 { (max_bases + 1) / 2 + 1024 } else { 0 };
    let ((s1, l1, n1, _), (s2, l2, n2, _)) = std::thread::scope(|s| {
        let h1 = s.spawn(|| load_single_fasta_stream(r1, half_cap));
        let h2 = s.spawn(|| load_single_fasta_stream(r2, half_cap));
        (h1.join().unwrap(), h2.join().unwrap())
    });
    let npairs = l1.len().min(l2.len());
    let mut seq = Vec::with_capacity((s1.len() + s2.len()).min(if max_bases > 0 { max_bases / 32 + 1024 } else { usize::MAX }));
    let mut lens = Vec::with_capacity(npairs * 2);
    let mut npos = Vec::new();
    let mut cur_word = 0u64;
    let mut bit_pos = 0u32;
    let mut nb = 0usize;
    let mut o1 = 0usize;
    let mut o2 = 0usize;
    let mut ni1 = 0usize;
    let mut ni2 = 0usize;

    let mut append_read = |src: &[u64], src_off: usize, rlen: usize, src_n: &[u64], ni: &mut usize| -> usize {
        let end_off = src_off + rlen;
        while *ni < src_n.len() && (src_n[*ni] as usize) < src_off {
            *ni += 1;
        }
        while *ni < src_n.len() && (src_n[*ni] as usize) < end_off {
            npos.push((nb + (src_n[*ni] as usize - src_off)) as u64);
            *ni += 1;
        }
        for k in 0..rlen {
            let j = src_off + k;
            let b = (src[j >> 5] >> (2 * (j & 31))) & 3;
            cur_word |= b << bit_pos;
            nb += 1;
            bit_pos += 2;
            if bit_pos == 64 {
                seq.push(cur_word);
                cur_word = 0;
                bit_pos = 0;
            }
        }
        nb
    };

    for p in 0..npairs {
        let len1 = l1[p] as usize;
        let len2 = l2[p] as usize;
        lens.push(len1 as u16);
        append_read(&s1, o1, len1, &n1, &mut ni1);
        o1 += len1;
        lens.push(len2 as u16);
        let cur_nb = append_read(&s2, o2, len2, &n2, &mut ni2);
        o2 += len2;
        if max_bases > 0 && cur_nb >= max_bases {
            break;
        }
    }
    if bit_pos > 0 {
        seq.push(cur_word);
    }
    Packed { seq, q2: Vec::new(), lens, npos, nb }
}

pub fn load_reads_ex(
    pairs: &[(String, String)],
    interleaved: &[String],
    threads: usize,
    max_bases: usize,
    max_ram_gb: f64,
) -> Reads {
    load_reads_full(pairs, interleaved, &[], &[], threads, max_bases, max_ram_gb)
}

pub fn load_reads_full(
    pairs: &[(String, String)],
    interleaved: &[String],
    pairs_fasta: &[(String, String)],
    interleaved_fasta: &[String],
    threads: usize,
    max_bases: usize,
    max_ram_gb: f64,
) -> Reads {
    let bounded_ram = max_ram_gb > 0.0;
    let total_samples = pairs.len() + interleaved.len() + pairs_fasta.len() + interleaved_fasta.len();
    let per_file = ((threads + 1) / (total_samples.max(1) * 2)).max(1).min(8);
    let mut parts: Vec<Packed> = if !pairs.is_empty() {
        if bounded_ram {
            pairs.iter().map(|(r1, r2)| load_pair_ex(r1, r2, per_file, max_bases, true)).collect()
        } else {
            std::thread::scope(|s| {
                let hs: Vec<_> = pairs.iter().map(|(r1, r2)| s.spawn(move || load_pair_ex(r1, r2, per_file, max_bases, false))).collect();
                hs.into_iter().map(|h| h.join().unwrap()).collect()
            })
        }
    } else {
        Vec::new()
    };
    for p in interleaved {
        parts.push(load_interleaved_stream(p, max_bases));
    }
    for (r1, r2) in pairs_fasta {
        parts.push(load_pair_fasta_ex(r1, r2, max_bases));
    }
    for p in interleaved_fasta {
        parts.push(load_interleaved_fasta_stream(p, max_bases));
    }
    let words: usize = parts.iter().map(|p| p.seq.len()).sum();
    let nreads: usize = parts.iter().map(|p| p.lens.len()).sum();
    let any_qual = parts.iter().any(|p| !p.q2.is_empty());
    let mut seq: Vec<u64> = Vec::with_capacity(words);
    let mut q2: Vec<u64> = if any_qual { Vec::with_capacity(words) } else { Vec::new() };
    if !any_qual && nreads > 0 {
        eprintln!("[reads] no-qual FASTA mode: q2=0 bytes allocated (uniform Q37)");
    }
    let mut off = Vec::with_capacity(nreads);
    let mut lens: Vec<u16> = Vec::with_capacity(nreads);
    let nmask_words = (words * 32 + 63) / 64 + 1;
    let mut nmask = vec![0u64; nmask_words];
    let mut has_n = false;
    let mut pair_sample = Vec::with_capacity(nreads / 2);
    let mut hist = vec![0usize; 1024];
    let mut nbases = 0usize;
    let nsamples = parts.len();
    for (si, p) in parts.into_iter().enumerate() {
        let base = (seq.len() * 32) as u64;
        seq.extend_from_slice(&p.seq);
        if any_qual {
            if !p.q2.is_empty() {
                q2.extend_from_slice(&p.q2);
            } else {
                q2.extend(std::iter::repeat(!0u64).take(p.seq.len()));
            }
        }
        if !p.npos.is_empty() {
            has_n = true;
            for &x in &p.npos {
                let pos = x + base;
                nmask[(pos >> 6) as usize] |= 1u64 << (pos & 63);
            }
        }
        let mut pos = base;
        for (i, &l) in p.lens.iter().enumerate() {
            off.push(pos);
            pos += l as u64;
            nbases += l as usize;
            hist[(l as usize).min(1023)] += 1;
            if i % 2 == 0 {
                pair_sample.push(si as u16);
            }
        }
        lens.extend_from_slice(&p.lens);
    }
    let mut acc = 0;
    let mut read_len = 0;
    for (l, &c) in hist.iter().enumerate() {
        acc += c;
        if acc * 2 >= nreads {
            read_len = l;
            break;
        }
    }
    Reads { seq, q2, off, lens, nmask, has_n, pair_sample, nsamples, read_len, nbases, active_pair: Vec::new(), retired_read: Vec::new(), q2_file: None, q2_words: 0 }
}

pub fn load_reads_threads(pairs: &[(String, String)], threads: usize) -> Reads {
    let per_file = ((threads + 1) / (pairs.len().max(1) * 2)).max(1).min(8);
    let parts: Vec<Packed> = std::thread::scope(|s| {
        let hs: Vec<_> = pairs.iter().map(|(r1, r2)| s.spawn(move || load_pair(r1, r2, per_file))).collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let words: usize = parts.iter().map(|p| p.seq.len()).sum();
    let nreads: usize = parts.iter().map(|p| p.lens.len()).sum();
    let mut seq: Vec<u64> = Vec::with_capacity(words);
    let mut q2: Vec<u64> = Vec::with_capacity(words);
    let mut off = Vec::with_capacity(nreads);
    let mut lens: Vec<u16> = Vec::with_capacity(nreads);
    let nmask_words = (words * 32 + 63) / 64 + 1;
    let mut nmask = vec![0u64; nmask_words];
    let mut has_n = false;
    let mut pair_sample = Vec::with_capacity(nreads / 2);
    let mut hist = vec![0usize; 1024];
    let mut nbases = 0usize;
    for (si, p) in parts.into_iter().enumerate() {
        let base = (seq.len() * 32) as u64;
        seq.extend_from_slice(&p.seq);
        q2.extend_from_slice(&p.q2);
        if !p.npos.is_empty() {
            has_n = true;
            for &x in &p.npos {
                let pos = x + base;
                nmask[(pos >> 6) as usize] |= 1u64 << (pos & 63);
            }
        }
        let mut pos = base;
        for (i, &l) in p.lens.iter().enumerate() {
            off.push(pos);
            pos += l as u64;
            nbases += l as usize;
            hist[(l as usize).min(1023)] += 1;
            if i % 2 == 0 {
                pair_sample.push(si as u16);
            }
        }
        lens.extend_from_slice(&p.lens);
        // p dropped here: peak = packed store + one sample
    }
    let mut acc = 0;
    let mut read_len = 0;
    for (l, &c) in hist.iter().enumerate() {
        acc += c;
        if acc * 2 >= nreads {
            read_len = l;
            break;
        }
    }
    Reads { seq, q2, off, lens, nmask, has_n, pair_sample, nsamples: pairs.len(), read_len, nbases, active_pair: Vec::new(), retired_read: Vec::new(), q2_file: None, q2_words: 0 }
}

/// Parallel loop over [0, n) in chunks; each thread keeps a state built by `init`; returns all states.
pub fn par_fold<S: Send, I: Fn() -> S + Sync, F: Fn(&mut S, usize, usize) + Sync>(
    n: usize,
    chunk: usize,
    threads: usize,
    init: I,
    f: F,
) -> Vec<S> {
    let next = AtomicUsize::new(0);
    std::thread::scope(|s| {
        let hs: Vec<_> = (0..threads.max(1))
            .map(|_| {
                s.spawn(|| {
                    let mut st = init();
                    loop {
                        let a = next.fetch_add(chunk, Ordering::Relaxed);
                        if a >= n {
                            break;
                        }
                        f(&mut st, a, (a + chunk).min(n));
                    }
                    st
                })
            })
            .collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    })
}

pub fn par_for<F: Fn(usize, usize) + Sync>(n: usize, chunk: usize, threads: usize, f: F) {
    par_fold(n, chunk, threads, || (), |_, a, b| f(a, b));
}

pub fn write_fasta(path: &str, recs: &[(String, Vec<u8>)]) {
    let mut w = BufWriter::with_capacity(4 << 20, std::fs::File::create(path).unwrap());
    for (name, s) in recs {
        writeln!(w, ">{}", name).unwrap();
        let txt: Vec<u8> = s.iter().map(|&b| DNA[b as usize]).collect();
        w.write_all(&txt).unwrap();
        w.write_all(b"\n").unwrap();
    }
}

pub fn read_fasta(path: &str) -> Vec<(String, Vec<u8>)> {
    let f = BufReader::new(std::fs::File::open(path).unwrap());
    let mut out: Vec<(String, Vec<u8>)> = Vec::new();
    for line in f.lines() {
        let line = line.unwrap();
        if let Some(h) = line.strip_prefix('>') {
            out.push((h.split_whitespace().next().unwrap_or("").to_string(), Vec::new()));
        } else if let Some(last) = out.last_mut() {
            last.1.extend(line.trim_end().bytes().map(enc));
        }
    }
    out
}

pub fn now() -> String {
    let t = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_secs();
    format!("{}", t)
}

/// Pure-std parallel merge sort (deterministic, zero external crates).
pub fn par_sort_by<T: Copy + Send + Sync, F: Fn(&T, &T) -> std::cmp::Ordering + Sync>(
    v: &mut [T],
    threads: usize,
    cmp: &F,
) {
    let n = v.len();
    if n < 32_768 || threads <= 1 {
        v.sort_unstable_by(cmp);
        return;
    }
    let nt = threads.min(n / 16_384).max(1);
    let chunk = (n + nt - 1) / nt;
    std::thread::scope(|s| {
        for part in v.chunks_mut(chunk) {
            s.spawn(move || part.sort_unstable_by(cmp));
        }
    });
    // Parallel bottom-up k-way merge (pure std, deterministic)
    let mut bounds: Vec<(usize, usize)> = (0..n).step_by(chunk).map(|a| (a, (a + chunk).min(n))).collect();
    let mut aux: Vec<T> = vec![v[0]; n];
    let mut src_is_v = true;
    while bounds.len() > 1 {
        let pairs: Vec<(usize, usize, usize)> = bounds
            .chunks(2)
            .map(|c| if c.len() == 2 { (c[0].0, c[0].1, c[1].1) } else { (c[0].0, c[0].1, c[0].1) })
            .collect();
        let (src, dst): (&[T], &mut [T]) = if src_is_v { (&*v, &mut aux) } else { (&*aux, &mut *v) };
        std::thread::scope(|s| {
            let mut rest = dst;
            let mut cur = 0usize;
            for &(a, m, b) in &pairs {
                let len = b - a;
                let (out, r) = rest.split_at_mut(len);
                rest = r;
                debug_assert_eq!(cur, a);
                cur = b;
                s.spawn(move || {
                    if m == b {
                        out.copy_from_slice(&src[a..b]);
                        return;
                    }
                    let (mut i, mut j, mut k) = (a, m, 0usize);
                    while i < m && j < b {
                        if cmp(&src[i], &src[j]) != std::cmp::Ordering::Greater {
                            out[k] = src[i];
                            i += 1;
                        } else {
                            out[k] = src[j];
                            j += 1;
                        }
                        k += 1;
                    }
                    if i < m {
                        out[k..k + (m - i)].copy_from_slice(&src[i..m]);
                    } else if j < b {
                        out[k..k + (b - j)].copy_from_slice(&src[j..b]);
                    }
                });
            }
        });
        bounds = pairs.into_iter().map(|(a, _, b)| (a, b)).collect();
        src_is_v = !src_is_v;
    }
    if !src_is_v {
        v.copy_from_slice(&aux);
    }
}

/// Compact sparse undo log of EC base corrections and tail N-masks (~<1% of bases).
#[derive(Default)]
pub struct EcUndoLog {
    pub edits: Vec<(u64, u8)>,
    pub masks: Vec<u64>,
    pub had_n: bool,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_fastio_neon_and_gz_bit_exact() {
        let dir = std::env::temp_dir().join(format!("bm_fastio_test_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let fq = dir.join("t.fq");
        let fqgz = dir.join("t.fq.gz");
        let mut content = String::new();
        // Mix uppercase, lowercase, N bases, lengths > 16 and < 16
        let seqs = [
            "ACGTACGTACGTACGTACGTACGTACGTACGTACGT",
            "acgtNacgtACGTacgtTGCAncgtaCGTACGT",
            "TTTTTTTTTTTTTTTTGGGGGGGGGGGGGGGGAAAA",
            "ACGTACGTACGT",
        ];
        let quals = ["!", "5", "<", "I"]; // Q0->0, Q20->1, Q27->2, Q40->3
        for (i, s) in seqs.iter().enumerate() {
            let mut qstr = String::with_capacity(s.len());
            for j in 0..s.len() {
                qstr.push_str(quals[(i + j) & 3]);
            }
            content.push_str(&format!("@r{}\n{}\n+\n{}\n", i, s, qstr));
        }
        std::fs::write(&fq, &content).unwrap();
        let st = Command::new("gzip").args(["-c", fq.to_str().unwrap()]).output().unwrap();
        assert!(st.status.success());
        std::fs::write(&fqgz, &st.stdout).unwrap();

        let a = load_single_fastq_mmap(fq.to_str().unwrap(), 2);
        let b = load_single_fastq_fast(fqgz.to_str().unwrap(), 2);
        let c = load_single_fastq_pigz(fqgz.to_str().unwrap());
        assert_eq!(a, c, "NEON plain mmap (seq+q2) must match pigz bit-exact");
        assert_eq!(b, c, "libdeflate + NEON gz (seq+q2) must match pigz bit-exact");
        // Verify multi-member non-BGZF gzip matches pigz bit-exact natively in libdeflate!
        let mm_gz = dir.join("multi.fq.gz");
        let gz_bytes = std::fs::read(&fqgz).unwrap();
        let mut mm_bytes = Vec::with_capacity(gz_bytes.len() * 2);
        mm_bytes.extend_from_slice(&gz_bytes);
        mm_bytes.extend_from_slice(&gz_bytes);
        std::fs::write(&mm_gz, &mm_bytes).unwrap();
        let mm_fast = load_single_fastq_fast(mm_gz.to_str().unwrap(), 4);
        let mm_pigz = load_single_fastq_pigz(mm_gz.to_str().unwrap());
        assert_eq!(mm_fast, mm_pigz, "multi-member libdeflate + NEON gz must match pigz bit-exact");
        let reads = load_reads(&[(fq.to_str().unwrap().to_string(), fq.to_str().unwrap().to_string())]);
        assert_eq!(reads.base_qual(0, 0), 0);
        assert_eq!(reads.base_qual(0, 1), 1);
        assert_eq!(reads.base_qual(0, 2), 2);
        assert_eq!(reads.base_qual(0, 3), 3);
        assert_eq!(reads.min_qual_range(0, 1, 4), 1);
        assert_eq!(reads.min_qual_range(0, 2, 4), 2);
        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[cfg(test)]
mod stagea_io_tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn fasta_interleaved_and_pairs_no_qual_bit_exact() {
        let dir = std::env::temp_dir().join(format!("bm_fasta_test_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let fq1 = dir.join("r1.fq");
        let fq2 = dir.join("r2.fq");
        let fa1 = dir.join("r1.fa");
        let fa2 = dir.join("r2.fa");
        let il_fa = dir.join("il.fa");
        let seqs = [
            ("ACGTACGTNNTTGGCCAA", "TTTTGGGGCCCCAAAA"),
            ("GATTACAGATTACAGATTACA", "CATGNCATGNCATGNCATG"),
            ("ATATATATGCGCGCGC", "CCCCCCCCGGGGGGGG"),
        ];
        let mut s_fq1 = String::new();
        let mut s_fq2 = String::new();
        let mut s_fa1 = String::new();
        let mut s_fa2 = String::new();
        let mut s_il = String::new();
        for (i, (a, b)) in seqs.iter().enumerate() {
            s_fq1.push_str(&format!("@r{i}/1\n{a}\n+\n{}\n", "I".repeat(a.len())));
            s_fq2.push_str(&format!("@r{i}/2\n{b}\n+\n{}\n", "I".repeat(b.len())));
            s_fa1.push_str(&format!(">r{i}/1\n{}\n{}\n", &a[..a.len()/2], &a[a.len()/2..]));
            s_fa2.push_str(&format!(">r{i}/2\n{b}\n"));
            s_il.push_str(&format!(">r{i}/1\n{}\n{}\n>r{i}/2\n{b}\n", &a[..a.len()/2], &a[a.len()/2..]));
        }
        std::fs::write(&fq1, &s_fq1).unwrap();
        std::fs::write(&fq2, &s_fq2).unwrap();
        std::fs::write(&fa1, &s_fa1).unwrap();
        std::fs::write(&fa2, &s_fa2).unwrap();
        std::fs::write(&il_fa, &s_il).unwrap();

        let r_fq = load_reads_full(&[(fq1.to_string_lossy().into(), fq2.to_string_lossy().into())], &[], &[], &[], 2, 0, 0.0);
        let r_pfa = load_reads_full(&[], &[], &[(fa1.to_string_lossy().into(), fa2.to_string_lossy().into())], &[], 2, 0, 0.0);
        let r_ifa = load_reads_full(&[], &[], &[], &[il_fa.to_string_lossy().into()], 2, 0, 0.0);

        for r in [&r_pfa, &r_ifa] {
            assert!(!r.has_qual(), "FASTA reads must have has_qual() == false");
            assert_eq!(r.q2.len(), 0, "FASTA reads must allocate 0 bytes for q2");
            assert_eq!(r.n(), r_fq.n());
            assert_eq!(r.nbases, r_fq.nbases);
            assert_eq!(r.lens, r_fq.lens);
            assert_eq!(r.seq, r_fq.seq);
            assert_eq!(r.nmask, r_fq.nmask);
            for i in 0..r.n() {
                assert_eq!(r.base_qual(i, 0), 3);
                assert_eq!(r.min_qual_range(i, 0, r.lens[i] as usize), 3);
            }
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

        fn interleaved_stream_bit_exact_vs_pairs_and_max_bases() {
        let dir = std::env::temp_dir().join(format!("bm_graph_io_test_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let r1_p = dir.join("r1.fq");
        let r2_p = dir.join("r2.fq");
        let il_p = dir.join("interleaved.fq");
        let mut f1 = std::fs::File::create(&r1_p).unwrap();
        let mut f2 = std::fs::File::create(&r2_p).unwrap();
        let mut fi = std::fs::File::create(&il_p).unwrap();
        let seqs = [
            ("ACGTACGTACGTACGTACGTACGTACGTACGT", "IIIIIIIIIIIIIIIIIIIIIIIIIIIIIIII"),
            ("TTTTCCCCAAAAGGGGTTTTCCCCAAAAGGGG", "FFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFF"),
            ("ACGTNACGTACGTACGTACGTACGTACGTACG", "!!!!IIIIIIIIIIIIIIIIIIIIIIIIIIII"),
            ("GGGGCCCCAAAATTTTGGGGCCCCAAAATTTT", "HHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHH"),
        ];
        for i in 0..4 {
            let (s1, q1) = seqs[i % 4];
            let (s2, q2) = seqs[(i + 1) % 4];
            let rec1 = format!("@r{}/1\n{}\n+\n{}\n", i, s1, q1);
            let rec2 = format!("@r{}/2\n{}\n+\n{}\n", i, s2, q2);
            f1.write_all(rec1.as_bytes()).unwrap();
            f2.write_all(rec2.as_bytes()).unwrap();
            fi.write_all(rec1.as_bytes()).unwrap();
            fi.write_all(rec2.as_bytes()).unwrap();
        }
        let pairs = vec![(r1_p.to_string_lossy().into_owned(), r2_p.to_string_lossy().into_owned())];
        let il = vec![il_p.to_string_lossy().into_owned()];
        let a = load_reads_ex(&pairs, &[], 2, 0, 0.0);
        let b = load_reads_ex(&[], &il, 2, 0, 0.0);
        assert_eq!(a.n(), b.n());
        assert_eq!(a.nbases, b.nbases);
        assert_eq!(a.seq, b.seq);
        assert_eq!(a.q2, b.q2);
        assert_eq!(a.off, b.off);
        assert_eq!(a.lens, b.lens);
        assert_eq!(a.nmask, b.nmask);

        let a_cap = load_reads_ex(&pairs, &[], 2, 128, 14.0);
        let b_cap = load_reads_ex(&[], &il, 2, 128, 14.0);
        assert_eq!(a_cap.n(), 4);
        assert_eq!(b_cap.n(), 4);
        assert_eq!(a_cap.seq, b_cap.seq);
        assert_eq!(a_cap.q2, b_cap.q2);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
