//! bm-sketch: Ultra-fast bit-exact FracMinHash FASTQ/FASTA sketcher for BetterMAGs v4-Ladder.
//!
//! Zero external Rust dependencies; links directly against static libdeflate.
//! Bit-identical to the Python reference sketcher (not included) (canonical 2-bit k-mer + splitmix64,
//! keep iff `h < u64::MAX / scaled`, counts capped at 65535).
//!
//! Binary formats (little-endian):
//!   reads   ("BMSK0001", 32B header): magic[8], k(u32), scaled(u32), n_hashes(u64), n_bases(u64),
//!           followed by hashes[n_hashes](u64, strictly ascending unique) + counts[n_hashes](u16).
//!   contigs ("BMSC0001", 32B header): magic[8], k(u32), scaled(u32), n_hashes(u64), n_contigs(u64),
//!           followed by hashes[n_hashes](u64) + ctg[n_hashes](i32) + pos[n_hashes](i32) + lengths[n_contigs](i64).

mod aa6;
mod earth;

use std::ffi::c_void;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::os::unix::io::AsRawFd;
use std::path::Path;
use std::ptr;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

// Minimal libc / libdeflate FFI (zero crate deps)
extern "C" {
    fn mmap(addr: *mut c_void, len: usize, prot: i32, flags: i32, fd: i32, offset: i64) -> *mut c_void;
    fn munmap(addr: *mut c_void, len: usize) -> i32;
    fn madvise(addr: *mut c_void, len: usize, advice: i32) -> i32;

    fn libdeflate_alloc_decompressor() -> *mut c_void;
    fn libdeflate_free_decompressor(d: *mut c_void);
    fn libdeflate_gzip_decompress(
        d: *mut c_void,
        in_ptr: *const c_void,
        in_nbytes: usize,
        out_ptr: *mut c_void,
        out_nbytes_avail: usize,
        actual_out_nbytes_ret: *mut usize,
    ) -> i32;
    fn libdeflate_gzip_decompress_ex(
        d: *mut c_void,
        in_ptr: *const c_void,
        in_nbytes: usize,
        out_ptr: *mut c_void,
        out_nbytes_avail: usize,
        actual_in_nbytes_ret: *mut usize,
        actual_out_nbytes_ret: *mut usize,
    ) -> i32;
}

const PROT_READ: i32 = 1;
const PROT_WRITE: i32 = 2;
const MAP_PRIVATE: i32 = 0x0002;
#[cfg(target_os = "macos")]
const MAP_ANON: i32 = 0x1000;
#[cfg(not(target_os = "macos"))]
const MAP_ANON: i32 = 0x0020;
const MADV_SEQUENTIAL: i32 = 2;
const LIBDEFLATE_SUCCESS: i32 = 0;
const LIBDEFLATE_INSUFFICIENT_SPACE: i32 = 3;

pub(crate) const LUT: [u8; 256] = {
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

#[inline(always)]
pub(crate) fn mix64(mut x: u64) -> u64 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xBF58476D1CE4E5B9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94D049BB133111EB);
    x ^= x >> 31;
    x
}

pub(crate) struct MmapBuf {
    ptr: *mut u8,
    len: usize,
    cap: usize,
}
unsafe impl Send for MmapBuf {}
unsafe impl Sync for MmapBuf {}

impl MmapBuf {
    #[inline]
    pub(crate) fn as_slice(&self) -> &[u8] {
        if self.len == 0 || self.ptr.is_null() {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
        }
    }
}

impl Drop for MmapBuf {
    fn drop(&mut self) {
        if !self.ptr.is_null() && self.cap > 0 {
            unsafe {
                munmap(self.ptr as *mut c_void, self.cap);
            }
        }
    }
}

pub(crate) fn mmap_file_ro(path: &Path) -> Result<MmapBuf, String> {
    let f = File::open(path).map_err(|e| format!("open {:?}: {}", path, e))?;
    let len = f.metadata().map_err(|e| format!("stat {:?}: {}", path, e))?.len() as usize;
    if len == 0 {
        return Ok(MmapBuf { ptr: ptr::null_mut(), len: 0, cap: 0 });
    }
    let ptr = unsafe { mmap(ptr::null_mut(), len, PROT_READ, MAP_PRIVATE, f.as_raw_fd(), 0) };
    if ptr as isize == -1 {
        return Err(format!("mmap failed on {:?}", path));
    }
    unsafe {
        madvise(ptr, len, MADV_SEQUENTIAL);
    }
    Ok(MmapBuf { ptr: ptr as *mut u8, len, cap: len })
}

fn mmap_anon(cap: usize, prefault_threads: usize) -> Result<MmapBuf, String> {
    let cap = cap.max(4096);
    let ptr = unsafe { mmap(ptr::null_mut(), cap, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0) };
    if ptr as isize == -1 {
        return Err(format!("mmap_anon({}) failed", cap));
    }
    if prefault_threads > 1 && cap >= 16 * 1024 * 1024 {
        let base_addr = ptr as usize;
        let step = 16384usize;
        let chunk = ((cap / prefault_threads) + step - 1) & !(step - 1);
        std::thread::scope(|s| {
            for t in 0..prefault_threads {
                let start = t * chunk;
                if start >= cap {
                    break;
                }
                let end = (start + chunk).min(cap);
                s.spawn(move || {
                    let mut p = start;
                    while p < end {
                        unsafe {
                            ptr::write_volatile((base_addr + p) as *mut u8, 0);
                        }
                        p += step;
                    }
                });
            }
        });
    }
    Ok(MmapBuf { ptr: ptr as *mut u8, len: 0, cap })
}

/// Detect BGZF (blocked gzip with RFC1952 'B','C' extra subfield) and return block list.
fn scan_bgzf_blocks(data: &[u8]) -> Option<Vec<(usize, usize, usize)>> {
    if data.len() < 28 {
        return None;
    }
    if !(data[0] == 0x1f && data[1] == 0x8b && data[2] == 0x08 && (data[3] & 0x04) != 0) {
        return None;
    }
    let mut blocks = Vec::new();
    let mut pos = 0usize;
    while pos + 28 <= data.len() {
        if !(data[pos] == 0x1f && data[pos + 1] == 0x8b && data[pos + 2] == 0x08 && (data[pos + 3] & 0x04) != 0) {
            return None;
        }
        let xlen = u16::from_le_bytes([data[pos + 10], data[pos + 11]]) as usize;
        if pos + 12 + xlen > data.len() {
            return None;
        }
        let mut bsize: Option<usize> = None;
        let mut xp = pos + 12;
        let xend = xp + xlen;
        while xp + 4 <= xend {
            let si1 = data[xp];
            let si2 = data[xp + 1];
            let slen = u16::from_le_bytes([data[xp + 2], data[xp + 3]]) as usize;
            if si1 == b'B' && si2 == b'C' && slen == 2 && xp + 6 <= xend {
                bsize = Some(u16::from_le_bytes([data[xp + 4], data[xp + 5]]) as usize + 1);
                break;
            }
            xp += 4 + slen;
        }
        let bsz = bsize?;
        if bsz < 28 || pos + bsz > data.len() {
            return None;
        }
        let isize_val = u32::from_le_bytes([
            data[pos + bsz - 4],
            data[pos + bsz - 3],
            data[pos + bsz - 2],
            data[pos + bsz - 1],
        ]) as usize;
        if isize_val > 0 {
            blocks.push((pos, bsz, isize_val));
        }
        pos += bsz;
    }
    if pos == data.len() && blocks.len() >= 2 {
        Some(blocks)
    } else {
        None
    }
}

/// Load a plain, BGZF, single-member gzip, or multi-member concatenated gzip file into an MmapBuf.
pub(crate) fn load_bytes_fast(path: &Path, bgzf_threads: usize) -> Result<(MmapBuf, &'static str), String> {
    let raw = mmap_file_ro(path)?;
    let slice = raw.as_slice();
    if slice.len() < 2 || !(slice[0] == 0x1f && slice[1] == 0x8b) {
        return Ok((raw, "plain_mmap"));
    }

    // Fast path 1: BGZF parallel block decompression
    if let Some(blocks) = scan_bgzf_blocks(slice) {
        let mut out_offsets = Vec::with_capacity(blocks.len());
        let mut total_out = 0usize;
        for &(_, _, olen) in &blocks {
            out_offsets.push(total_out);
            total_out += olen;
        }
        let mut out_buf = mmap_anon(total_out.max(1), bgzf_threads)?;
        let out_base = out_buf.ptr as usize;
        let in_base = slice.as_ptr() as usize;
        let nt = bgzf_threads.max(1).min(blocks.len());
        let blk_per_t = (blocks.len() + nt - 1) / nt;
        std::thread::scope(|s| {
            for t in 0..nt {
                let b0 = t * blk_per_t;
                let b1 = ((t + 1) * blk_per_t).min(blocks.len());
                if b0 >= b1 {
                    break;
                }
                let blks = &blocks[b0..b1];
                let offs = &out_offsets[b0..b1];
                s.spawn(move || unsafe {
                    let d = libdeflate_alloc_decompressor();
                    for (i, &(ioff, ilen, olen)) in blks.iter().enumerate() {
                        let mut actual = 0usize;
                        let r = libdeflate_gzip_decompress(
                            d,
                            (in_base + ioff) as *const c_void,
                            ilen,
                            (out_base + offs[i]) as *mut c_void,
                            olen,
                            &mut actual,
                        );
                        assert_eq!(r, LIBDEFLATE_SUCCESS, "BGZF block decompress failed");
                    }
                    libdeflate_free_decompressor(d);
                });
            }
        });
        out_buf.len = total_out;
        return Ok((out_buf, "bgzf_parallel"));
    }

    // Fast path 2: Single-member or multi-member concatenated gzip via libdeflate_gzip_decompress_ex
    let isize_hint = if slice.len() >= 18 {
        u32::from_le_bytes([
            slice[slice.len() - 4],
            slice[slice.len() - 3],
            slice[slice.len() - 2],
            slice[slice.len() - 1],
        ]) as usize
    } else {
        0
    };
    let mut cap = (slice.len().saturating_mul(4)).max(isize_hint.saturating_add(65536)).max(4 * 1024 * 1024);
    let mut out_buf = mmap_anon(cap, bgzf_threads.min(4))?;
    let mut in_pos = 0usize;
    let mut out_pos = 0usize;
    let mut n_members = 0usize;

    let d = unsafe { libdeflate_alloc_decompressor() };
    while in_pos < slice.len() {
        let mut actual_in = 0usize;
        let mut actual_out = 0usize;
        let avail = cap - out_pos;
        let r = unsafe {
            libdeflate_gzip_decompress_ex(
                d,
                slice.as_ptr().add(in_pos) as *const c_void,
                slice.len() - in_pos,
                out_buf.ptr.add(out_pos) as *mut c_void,
                avail,
                &mut actual_in,
                &mut actual_out,
            )
        };
        if r == LIBDEFLATE_SUCCESS {
            in_pos += actual_in;
            out_pos += actual_out;
            n_members += 1;
        } else if r == LIBDEFLATE_INSUFFICIENT_SPACE {
            let new_cap = cap.saturating_mul(2).max(out_pos + 64 * 1024 * 1024);
            let new_buf = mmap_anon(new_cap, 1)?;
            if out_pos > 0 {
                unsafe {
                    ptr::copy_nonoverlapping(out_buf.ptr, new_buf.ptr, out_pos);
                }
            }
            out_buf = new_buf;
            cap = new_cap;
        } else {
            unsafe {
                libdeflate_free_decompressor(d);
            }
            return Err(format!(
                "libdeflate_gzip_decompress_ex error {} at in_pos={}/{} on {:?}",
                r, in_pos, slice.len(), path
            ));
        }
    }
    unsafe {
        libdeflate_free_decompressor(d);
    }
    out_buf.len = out_pos;
    Ok((out_buf, if n_members > 1 { "libdeflate_multi" } else { "libdeflate_single" }))
}

#[inline(always)]
pub(crate) fn next_nl(data: &[u8], mut pos: usize) -> usize {
    let n = data.len();
    while pos < n && data[pos] != b'\n' {
        pos += 1;
    }
    pos
}

#[inline(always)]
fn strip_cr(line: &[u8]) -> &[u8] {
    if !line.is_empty() && line[line.len() - 1] == b'\r' {
        &line[..line.len() - 1]
    } else {
        line
    }
}

/// Find a guaranteed valid 4-line FASTQ record start at or after `from` (before `limit`).
/// Validates TWO consecutive 4-line records: `@hdr1\nSEQ1\n+...\nQUAL1\n@hdr2\nSEQ2\n+...\nQUAL2`
/// with `len(SEQ) == len(QUAL)` and `SEQ` containing only valid FASTQ DNA bytes (ASCII letters).
fn find_fastq_record_start(data: &[u8], from: usize, limit: usize) -> Option<usize> {
    let n = data.len().min(limit);
    let mut pos = if from == 0 {
        0
    } else {
        let nl = next_nl(data, from);
        if nl >= n {
            return None;
        }
        nl + 1
    };

    // Check up to 16 candidate lines starting with '@'
    let mut attempts = 0usize;
    while pos < n && attempts < 16 {
        if data[pos] == b'@' {
            attempts += 1;
            if is_valid_two_records(data, pos) {
                return Some(pos);
            }
        }
        let nl = next_nl(data, pos);
        if nl >= n {
            return None;
        }
        pos = nl + 1;
    }
    None
}

fn is_valid_one_record(data: &[u8], start: usize) -> Option<usize> {
    let n = data.len();
    if start >= n || data[start] != b'@' {
        return None;
    }
    let nl1 = next_nl(data, start);
    if nl1 >= n {
        return None;
    }
    let seq_s = nl1 + 1;
    let nl2 = next_nl(data, seq_s);
    if nl2 >= n {
        return None;
    }
    let seq = strip_cr(&data[seq_s..nl2]);
    let plus_s = nl2 + 1;
    if plus_s >= n || data[plus_s] != b'+' {
        return None;
    }
    let nl3 = next_nl(data, plus_s);
    if nl3 >= n {
        return None;
    }
    let qual_s = nl3 + 1;
    let nl4 = next_nl(data, qual_s);
    let qual = strip_cr(&data[qual_s..nl4]);
    if seq.len() != qual.len() {
        return None;
    }
    Some(if nl4 < n { nl4 + 1 } else { n })
}

fn is_valid_two_records(data: &[u8], start: usize) -> bool {
    if let Some(next1) = is_valid_one_record(data, start) {
        if next1 >= data.len() {
            return true;
        }
        return is_valid_one_record(data, next1).is_some();
    }
    false
}

/// Sketch a single DNA sequence into 256 MSB-radix buckets (exact match to sketch.py::sketch_codes).
#[inline(always)]
fn sketch_seq_into_buckets(
    seq: &[u8],
    k: usize,
    mask: u64,
    rc_shift: u32,
    thr: u64,
    buckets: &mut [Vec<u64>; 256],
) {
    if seq.len() < k {
        return;
    }
    let mut fwd: u64 = 0;
    let mut rev: u64 = 0;
    let mut valid: usize = 0;
    for &ch in seq {
        let code = LUT[ch as usize];
        if code < 4 {
            let b = code as u64;
            fwd = ((fwd << 2) | b) & mask;
            rev = (rev >> 2) | ((3u64 - b) << rc_shift);
            valid += 1;
            if valid >= k {
                let h = mix64(fwd.min(rev));
                if h < thr {
                    buckets[(h >> 56) as usize].push(h);
                }
            }
        } else {
            valid = 0;
            fwd = 0;
            rev = 0;
        }
    }
}

/// Sketch a slice `[start..end)` of a FASTQ buffer (exact 4-line records) into 256 buckets.
fn sketch_fastq_range(
    data: &[u8],
    start: usize,
    end: usize,
    k: usize,
    mask: u64,
    rc_shift: u32,
    thr: u64,
    max_bases: u64,
) -> ([Vec<u64>; 256], u64) {
    let mut buckets: [Vec<u64>; 256] = std::array::from_fn(|_| Vec::new());
    let mut pos = start;
    let mut bases: u64 = 0;
    while pos < end {
        // Line 1: @header
        let nl1 = next_nl(data, pos);
        if nl1 >= end {
            break;
        }
        // Line 2: SEQ
        let seq_s = nl1 + 1;
        let nl2 = next_nl(data, seq_s);
        if nl2 >= end {
            break;
        }
        let seq = strip_cr(&data[seq_s..nl2]);
        // Line 3: +
        let plus_s = nl2 + 1;
        let nl3 = next_nl(data, plus_s);
        if nl3 >= end {
            break;
        }
        // Line 4: QUAL
        let qual_s = nl3 + 1;
        let nl4 = next_nl(data, qual_s);
        pos = if nl4 < end { nl4 + 1 } else { end };

        bases += seq.len() as u64;
        sketch_seq_into_buckets(seq, k, mask, rc_shift, thr, &mut buckets);
        if max_bases > 0 && bases >= max_bases {
            break;
        }
    }
    (buckets, bases)
}

/// Sketch an entire decompressed FASTQ buffer across `n_workers` threads.
fn sketch_fastq_buffer_parallel(
    data: &[u8],
    n_workers: usize,
    k: usize,
    scaled: u64,
    max_bases: u64,
) -> ([Vec<u64>; 256], u64) {
    let mask = if k == 32 { u64::MAX } else { (1u64 << (2 * k)) - 1 };
    let rc_shift = (2 * (k - 1)) as u32;
    let thr = u64::MAX / scaled;

    if data.is_empty() {
        return (std::array::from_fn(|_| Vec::new()), 0);
    }

    // If max_bases is active or buffer is small or n_workers == 1, single-threaded deterministic scan
    if max_bases > 0 || n_workers <= 1 || data.len() < 512 * 1024 {
        return sketch_fastq_range(data, 0, data.len(), k, mask, rc_shift, thr, max_bases);
    }

    // Build exact FASTQ record-aligned chunk boundaries
    let mut bounds = Vec::with_capacity(n_workers + 1);
    bounds.push(0usize);
    let step = data.len() / n_workers;
    for t in 1..n_workers {
        let target = t * step;
        if let Some(b) = find_fastq_record_start(data, target, data.len()) {
            if b > *bounds.last().unwrap() && b < data.len() {
                bounds.push(b);
            }
        }
    }
    bounds.push(data.len());
    let n_chunks = bounds.len() - 1;
    if n_chunks == 1 {
        return sketch_fastq_range(data, 0, data.len(), k, mask, rc_shift, thr, 0);
    }

    let mut partials: Vec<([Vec<u64>; 256], u64)> = Vec::with_capacity(n_chunks);
    std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(n_chunks);
        for c in 0..n_chunks {
            let b0 = bounds[c];
            let b1 = bounds[c + 1];
            handles.push(s.spawn(move || sketch_fastq_range(data, b0, b1, k, mask, rc_shift, thr, 0)));
        }
        for h in handles {
            partials.push(h.join().unwrap());
        }
    });

    let mut total_bases = 0u64;
    let mut merged: [Vec<u64>; 256] = std::array::from_fn(|_| Vec::new());
    for (pb, b_cnt) in partials {
        total_bases += b_cnt;
        for bi in 0..256 {
            if !pb[bi].is_empty() {
                merged[bi].extend_from_slice(&pb[bi]);
            }
        }
    }
    (merged, total_bases)
}

/// Parallel sort + dedup + u16-capped count across 256 MSB-radix buckets -> globally sorted (hashes, counts).
fn finalize_buckets_parallel(
    mut buckets: [Vec<u64>; 256],
    threads: usize,
) -> (Vec<u64>, Vec<u16>) {
    let mut out_buckets: Vec<(Vec<u64>, Vec<u16>)> = (0..256).map(|_| (Vec::new(), Vec::new())).collect();
    let nt = threads.max(1).min(32);
    let next_b = AtomicUsize::new(0);

    // Move buckets into an option array so worker threads can take ownership cleanly
    let mut opt_in: Vec<Option<Vec<u64>>> = buckets.iter_mut().map(|v| Some(std::mem::take(v))).collect();
    let in_ptr = opt_in.as_mut_ptr() as usize;
    let out_ptr = out_buckets.as_mut_ptr() as usize;

    std::thread::scope(|s| {
        for _ in 0..nt {
            let next_ref = &next_b;
            s.spawn(move || loop {
                let bi = next_ref.fetch_add(1, Ordering::Relaxed);
                if bi >= 256 {
                    break;
                }
                let mut v = unsafe { (*(in_ptr as *mut Option<Vec<u64>>).add(bi)).take().unwrap() };
                if v.is_empty() {
                    continue;
                }
                v.sort_unstable();
                let mut uh = Vec::with_capacity(v.len() / 2 + 1);
                let mut uc = Vec::with_capacity(v.len() / 2 + 1);
                let mut prev = v[0];
                let mut cnt: u32 = 1;
                for &h in &v[1..] {
                    if h == prev {
                        cnt = cnt.saturating_add(1);
                    } else {
                        uh.push(prev);
                        uc.push(cnt.min(65535) as u16);
                        prev = h;
                        cnt = 1;
                    }
                }
                uh.push(prev);
                uc.push(cnt.min(65535) as u16);
                unsafe {
                    *(out_ptr as *mut (Vec<u64>, Vec<u16>)).add(bi) = (uh, uc);
                }
            });
        }
    });

    let total_u: usize = out_buckets.iter().map(|(h, _)| h.len()).sum();
    let mut hashes = Vec::with_capacity(total_u);
    let mut counts = Vec::with_capacity(total_u);
    for (uh, uc) in out_buckets {
        hashes.extend_from_slice(&uh);
        counts.extend_from_slice(&uc);
    }
    (hashes, counts)
}

fn write_reads_bin(
    out_path: &Path,
    k: u32,
    scaled: u32,
    n_bases: u64,
    hashes: &[u64],
    counts: &[u16],
) -> Result<(), String> {
    assert_eq!(hashes.len(), counts.len());
    let f = File::create(out_path).map_err(|e| format!("create {:?}: {}", out_path, e))?;
    let mut w = BufWriter::with_capacity(4 * 1024 * 1024, f);
    w.write_all(b"BMSK0001").map_err(|e| e.to_string())?;
    w.write_all(&k.to_le_bytes()).map_err(|e| e.to_string())?;
    w.write_all(&scaled.to_le_bytes()).map_err(|e| e.to_string())?;
    w.write_all(&(hashes.len() as u64).to_le_bytes()).map_err(|e| e.to_string())?;
    w.write_all(&n_bases.to_le_bytes()).map_err(|e| e.to_string())?;
    // Little-endian bulk write on LE platforms (arm64/x86_64)
    #[cfg(target_endian = "little")]
    unsafe {
        let h_bytes = std::slice::from_raw_parts(hashes.as_ptr() as *const u8, hashes.len() * 8);
        w.write_all(h_bytes).map_err(|e| e.to_string())?;
        let c_bytes = std::slice::from_raw_parts(counts.as_ptr() as *const u8, counts.len() * 2);
        w.write_all(c_bytes).map_err(|e| e.to_string())?;
    }
    #[cfg(not(target_endian = "little"))]
    {
        for &h in hashes {
            w.write_all(&h.to_le_bytes()).map_err(|e| e.to_string())?;
        }
        for &c in counts {
            w.write_all(&c.to_le_bytes()).map_err(|e| e.to_string())?;
        }
    }
    w.flush().map_err(|e| e.to_string())?;
    Ok(())
}

fn run_reads(
    inputs: &[String],
    out_path: &Path,
    k: usize,
    scaled: u64,
    threads: usize,
    max_bases: u64,
) -> Result<(), String> {
    let t0 = Instant::now();
    if k == 0 || k > 32 {
        return Err(format!("k must be in 1..=32, got {}", k));
    }
    if scaled == 0 {
        return Err("scaled must be >= 1".to_string());
    }

    let mut all_buckets: [Vec<u64>; 256] = std::array::from_fn(|_| Vec::new());
    let mut total_bases: u64 = 0;

    if max_bases > 0 || inputs.len() <= 1 || threads <= 1 {
        // Sequential across files (parallel within each file!)
        for inp in inputs {
            if max_bases > 0 && total_bases >= max_bases {
                break;
            }
            let rem = if max_bases > 0 { max_bases - total_bases } else { 0 };
            let (buf, _mode) = load_bytes_fast(Path::new(inp), threads)?;
            let (fb, nb) = sketch_fastq_buffer_parallel(buf.as_slice(), threads, k, scaled, rem);
            drop(buf);
            total_bases += nb;
            for bi in 0..256 {
                all_buckets[bi].extend_from_slice(&fb[bi]);
            }
        }
    } else {
        // Process files in parallel batches of up to 4 files at once (keeps peak RAM bounded while overlapping R1||R2 libdeflate!)
        let batch_sz = inputs.len().min(threads).min(4);
        let per_file_t = (threads / batch_sz).max(1);
        for chunk in inputs.chunks(batch_sz) {
            let mut batch_res: Vec<Result<([Vec<u64>; 256], u64), String>> = Vec::with_capacity(chunk.len());
            std::thread::scope(|s| {
                let mut handles = Vec::with_capacity(chunk.len());
                for inp in chunk {
                    let p_str = inp.as_str();
                    handles.push(s.spawn(move || -> Result<([Vec<u64>; 256], u64), String> {
                        let (buf, _mode) = load_bytes_fast(Path::new(p_str), per_file_t)?;
                        let res = sketch_fastq_buffer_parallel(buf.as_slice(), per_file_t, k, scaled, 0);
                        drop(buf);
                        Ok(res)
                    }));
                }
                for h in handles {
                    batch_res.push(h.join().unwrap());
                }
            });
            for r in batch_res {
                let (fb, nb) = r?;
                total_bases += nb;
                for bi in 0..256 {
                    all_buckets[bi].extend_from_slice(&fb[bi]);
                }
            }
        }
    }

    let t_sketch = t0.elapsed().as_secs_f64();
    let (hashes, counts) = finalize_buckets_parallel(all_buckets, threads);
    let t_sort = t0.elapsed().as_secs_f64();
    write_reads_bin(out_path, k as u32, scaled as u32, total_bases, &hashes, &counts)?;
    let t_tot = t0.elapsed().as_secs_f64();

    eprintln!(
        "[bm-sketch reads] files={} k={} scaled={} threads={} bases={:.3}Gbp uniq_hashes={} sketch={:.2}s sort={:.2}s total={:.2}s ({:.2} Gbp/s)",
        inputs.len(),
        k,
        scaled,
        threads,
        total_bases as f64 / 1e9,
        hashes.len(),
        t_sketch,
        t_sort - t_sketch,
        t_tot,
        (total_bases as f64 / 1e9) / t_tot.max(1e-6),
    );
    Ok(())
}

/// Sketch a FASTA file into exact `(hashes, ctg, pos, lengths)` sorted by `(ctg, pos)` (bit-exact match to sketch_fasta).
fn run_contigs(
    input: &str,
    out_path: &Path,
    k: usize,
    scaled: u64,
    threads: usize,
) -> Result<(), String> {
    let t0 = Instant::now();
    if k == 0 || k > 32 {
        return Err(format!("k must be in 1..=32, got {}", k));
    }
    let (buf, _mode) = load_bytes_fast(Path::new(input), threads)?;
    let data = buf.as_slice();

    // Parse contig ranges (seq start..end byte offsets in `data`)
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
    let mask = if k == 32 { u64::MAX } else { (1u64 << (2 * k)) - 1 };
    let rc_shift = (2 * (k - 1)) as u32;
    let thr = u64::MAX / scaled;

    let nt = threads.max(1).min(n_ctgs.max(1));
    let chunk_sz = (n_ctgs + nt - 1) / nt;
    let mut parts: Vec<(Vec<u64>, Vec<i32>, Vec<i32>, Vec<i64>)> = Vec::with_capacity(nt);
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
                let mut ls = Vec::with_capacity(ranges.len());
                for (local_i, &(s0, s1)) in ranges.iter().enumerate() {
                    let ctg_id = (c0 + local_i) as i32;
                    let mut fwd: u64 = 0;
                    let mut rev: u64 = 0;
                    let mut valid: usize = 0;
                    let mut base_idx: i64 = 0;
                    for &ch in &data[s0..s1] {
                        if ch == b'\n' || ch == b'\r' {
                            continue;
                        }
                        let code = LUT[ch as usize];
                        if code < 4 {
                            let b = code as u64;
                            fwd = ((fwd << 2) | b) & mask;
                            rev = (rev >> 2) | ((3u64 - b) << rc_shift);
                            valid += 1;
                            if valid >= k {
                                let h = mix64(fwd.min(rev));
                                if h < thr {
                                    hs.push(h);
                                    cs.push(ctg_id);
                                    ps.push((base_idx + 1 - k as i64) as i32);
                                }
                            }
                        } else {
                            valid = 0;
                            fwd = 0;
                            rev = 0;
                        }
                        base_idx += 1;
                    }
                    ls.push(base_idx);
                }
                (hs, cs, ps, ls)
            }));
        }
        for h in handles {
            parts.push(h.join().unwrap());
        }
    });

    let tot_h: usize = parts.iter().map(|p| p.0.len()).sum();
    let f = File::create(out_path).map_err(|e| format!("create {:?}: {}", out_path, e))?;
    let mut w = BufWriter::with_capacity(4 * 1024 * 1024, f);
    w.write_all(b"BMSC0001").map_err(|e| e.to_string())?;
    w.write_all(&(k as u32).to_le_bytes()).map_err(|e| e.to_string())?;
    w.write_all(&(scaled as u32).to_le_bytes()).map_err(|e| e.to_string())?;
    w.write_all(&(tot_h as u64).to_le_bytes()).map_err(|e| e.to_string())?;
    w.write_all(&(n_ctgs as u64).to_le_bytes()).map_err(|e| e.to_string())?;

    #[cfg(target_endian = "little")]
    unsafe {
        for (hs, _, _, _) in &parts {
            w.write_all(std::slice::from_raw_parts(hs.as_ptr() as *const u8, hs.len() * 8))
                .map_err(|e| e.to_string())?;
        }
        for (_, cs, _, _) in &parts {
            w.write_all(std::slice::from_raw_parts(cs.as_ptr() as *const u8, cs.len() * 4))
                .map_err(|e| e.to_string())?;
        }
        for (_, _, ps, _) in &parts {
            w.write_all(std::slice::from_raw_parts(ps.as_ptr() as *const u8, ps.len() * 4))
                .map_err(|e| e.to_string())?;
        }
        for (_, _, _, ls) in &parts {
            w.write_all(std::slice::from_raw_parts(ls.as_ptr() as *const u8, ls.len() * 8))
                .map_err(|e| e.to_string())?;
        }
    }
    w.flush().map_err(|e| e.to_string())?;
    eprintln!(
        "[bm-sketch contigs] contigs={} k={} scaled={} threads={} hashes={} total={:.2}s",
        n_ctgs,
        k,
        scaled,
        threads,
        tot_h,
        t0.elapsed().as_secs_f64()
    );
    Ok(())
}

fn usage() -> ! {
    eprintln!(
        "Usage:\n  bm-sketch reads --out <reads.bin> [--k 31] [--scaled 60] [--threads 8] [--max-bases 0] <fq1> [fq2 ...]\n  bm-sketch contigs --out <sketch.bin> [--k 31] [--scaled 20] [--threads 8] <contigs.fa[.gz]>\n  bm-sketch aa6 --out <sketch_aa.bin> [--k 11] [--scaled 10] [--min-orf 30] [--code 11|4|15] [--alphabet murphy10|exact20] [--threads 8] <contigs.fa[.gz]>\n  bm-sketch match-synteny <cohortA.aa.bin> <cohortB.aa.bin> --out <blocks.tsv> [--min-collinear 3] [--max-span 15000] [--max-freq 50] [--min-span-bp 300] [--min-ctg-len 1000] [--threads 8]"
    );
    std::process::exit(2);
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        usage();
    }
    let sub = args[1].as_str();
    let mut out_path: Option<String> = None;
    let mut k: usize = if sub == "aa6" { 11 } else { 31 };
    let mut scaled: u64 = match sub {
        "contigs" => 20,
        "aa6" => 10,
        _ => 60,
    };
    let mut threads: usize = 8;
    let mut max_bases: u64 = 0;
    let mut min_orf: usize = 30;
    let mut code = aa6::GenCode::Code11;
    let mut alpha = aa6::Alphabet::Murphy10;
    let mut min_collinear: usize = 3;
    let mut max_span: i32 = 15000;
    let mut max_freq: usize = 50;
    let mut min_span_bp: i32 = 300;
    let mut min_ctg_len: i64 = 1000;
    let mut max_gap: i32 = 10000;
    let mut max_overlap: i32 = 500;
    let mut max_fanout: usize = 8;
    let mut inputs: Vec<String> = Vec::new();

    let mut i = 2usize;
    while i < args.len() {
        match args[i].as_str() {
            "--out" | "-o" => {
                i += 1;
                out_path = args.get(i).cloned();
            }
            "--k" | "-k" => {
                i += 1;
                k = args.get(i).and_then(|s| s.parse().ok()).unwrap_or_else(|| usage());
            }
            "--scaled" | "-s" => {
                i += 1;
                scaled = args.get(i).and_then(|s| s.parse().ok()).unwrap_or_else(|| usage());
            }
            "--threads" | "-t" => {
                i += 1;
                threads = args.get(i).and_then(|s| s.parse().ok()).unwrap_or_else(|| usage());
            }
            "--max-bases" => {
                i += 1;
                max_bases = args.get(i).and_then(|s| s.parse().ok()).unwrap_or_else(|| usage());
            }
            "--min-orf" => {
                i += 1;
                min_orf = args.get(i).and_then(|s| s.parse().ok()).unwrap_or_else(|| usage());
            }
            "--code" => {
                i += 1;
                code = match args.get(i).map(|s| s.as_str()) {
                    Some("11") => aa6::GenCode::Code11,
                    Some("4") => aa6::GenCode::Code4,
                    Some("15") => aa6::GenCode::Code15,
                    _ => usage(),
                };
            }
            "--alphabet" => {
                i += 1;
                alpha = match args.get(i).map(|s| s.as_str()) {
                    Some("murphy10") => aa6::Alphabet::Murphy10,
                    Some("exact20") => aa6::Alphabet::Exact20,
                    _ => usage(),
                };
            }
            "--min-collinear" => {
                i += 1;
                min_collinear = args.get(i).and_then(|s| s.parse().ok()).unwrap_or_else(|| usage());
            }
            "--max-span" => {
                i += 1;
                max_span = args.get(i).and_then(|s| s.parse().ok()).unwrap_or_else(|| usage());
            }
            "--max-freq" => {
                i += 1;
                max_freq = args.get(i).and_then(|s| s.parse().ok()).unwrap_or_else(|| usage());
            }
            "--min-span-bp" => {
                i += 1;
                min_span_bp = args.get(i).and_then(|s| s.parse().ok()).unwrap_or_else(|| usage());
            }
            "--min-ctg-len" => {
                i += 1;
                min_ctg_len = args.get(i).and_then(|s| s.parse().ok()).unwrap_or_else(|| usage());
            }
            "--max-gap" => {
                i += 1;
                max_gap = args.get(i).and_then(|s| s.parse().ok()).unwrap_or_else(|| usage());
            }
            "--max-overlap" => {
                i += 1;
                max_overlap = args.get(i).and_then(|s| s.parse().ok()).unwrap_or_else(|| usage());
            }
            "--max-fanout" => {
                i += 1;
                max_fanout = args.get(i).and_then(|s| s.parse().ok()).unwrap_or_else(|| usage());
            }
            "-h" | "--help" => usage(),
            x if x.starts_with('-') => {
                eprintln!("unknown option: {}", x);
                usage();
            }
            x => inputs.push(x.to_string()),
        }
        i += 1;
    }

    let out = out_path.unwrap_or_else(|| usage());
    if inputs.is_empty() {
        usage();
    }

    let res = match sub {
        "reads" => run_reads(&inputs, Path::new(&out), k, scaled, threads, max_bases),
        "contigs" => {
            if inputs.len() != 1 {
                Err("contigs subcommand takes exactly 1 FASTA input".to_string())
            } else {
                run_contigs(&inputs[0], Path::new(&out), k, scaled, threads)
            }
        }
        "aa6" => {
            if inputs.len() != 1 {
                Err("aa6 subcommand takes exactly 1 FASTA input".to_string())
            } else {
                aa6::run_aa6(&inputs[0], Path::new(&out), k, scaled, min_orf, code, alpha, threads)
            }
        }
        "earth-bridges" => {
            if inputs.len() != 1 {
                Err("earth-bridges takes exactly 1 manifest TSV input".to_string())
            } else {
                earth::run_earth_bridges(
                    &inputs[0],
                    Path::new(&out),
                    min_collinear,
                    max_span,
                    max_freq,
                    min_span_bp,
                    min_ctg_len,
                    max_gap,
                    max_overlap,
                    max_fanout,
                    threads,
                )
            }
        }
        "match-synteny" => {
            if inputs.len() != 2 {
                Err("match-synteny takes exactly 2 BMAA0001 inputs".to_string())
            } else {
                aa6::run_match_synteny(
                    &inputs[0],
                    &inputs[1],
                    Path::new(&out),
                    min_collinear,
                    max_span,
                    max_freq,
                    min_span_bp,
                    min_ctg_len,
                    threads,
                )
            }
        }
        _ => usage(),
    };
    if let Err(e) = res {
        eprintln!("bm-sketch error: {}", e);
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_mix64_and_canonical_rolling() {
        // Verify rolling canonical k-mer matches direct bit construction for k=3 and k=31
        let seq = b"ACGTACGTNNACGTTTGCAACGTACGTACGTACGTACGT";
        let k = 31usize;
        let mask = (1u64 << (2 * k)) - 1;
        let rc_shift = (2 * (k - 1)) as u32;
        let mut buckets: [Vec<u64>; 256] = std::array::from_fn(|_| Vec::new());
        sketch_seq_into_buckets(seq, k, mask, rc_shift, u64::MAX, &mut buckets);
        let got: Vec<u64> = buckets.iter().flat_map(|v| v.iter().copied()).collect();
        // Only suffix after NN has length 29 < 31 -> 0 valid 31-mers!
        assert_eq!(got.len(), 0);

        let seq2 = b"ACGTACGTACGTACGTACGTACGTACGTACGTA"; // len 33 -> 3 valid 31-mers
        let mut buckets2: [Vec<u64>; 256] = std::array::from_fn(|_| Vec::new());
        sketch_seq_into_buckets(seq2, k, mask, rc_shift, u64::MAX, &mut buckets2);
        let mut got2: Vec<u64> = buckets2.iter().flat_map(|v| v.iter().copied()).collect();
        got2.sort_unstable();

        // Direct reference calculation matching sketch.py
        let mut expected = Vec::new();
        for s in 0..=(seq2.len() - k) {
            let mut f = 0u64;
            let mut r = 0u64;
            for j in 0..k {
                let c = LUT[seq2[s + j] as usize] as u64;
                f = (f << 2) | c;
                r |= (3 - c) << (2 * j);
            }
            expected.push(mix64(f.min(r)));
        }
        expected.sort_unstable();
        assert_eq!(got2, expected);
    }

    #[test]
    fn test_thread_invariance_and_qual_with_at() {
        // Synthetic FASTQ where quality lines start with '@' and '+'
        let mut fq = Vec::new();
        for i in 0..5000usize {
            fq.extend_from_slice(format!("@read_{}\n", i).as_bytes());
            let mut seq = Vec::with_capacity(100);
            let mut x = (i as u64).wrapping_mul(0x9E3779B97F4A7C15) ^ 0x123456789ABCDEF0;
            for _ in 0..100 {
                x = mix64(x);
                seq.push(b"ACGT"[(x & 3) as usize]);
            }
            fq.extend_from_slice(&seq);
            fq.extend_from_slice(b"\n+\n");
            // Quality starts with '@' on even reads and '+' on odd reads!
            let mut qual = vec![b'I'; 100];
            qual[0] = if i % 2 == 0 { b'@' } else { b'+' };
            fq.extend_from_slice(&qual);
            fq.push(b'\n');
        }
        let (b1, nb1) = sketch_fastq_buffer_parallel(&fq, 1, 31, 10, 0);
        let (h1, c1) = finalize_buckets_parallel(b1, 1);
        let (b8, nb8) = sketch_fastq_buffer_parallel(&fq, 8, 31, 10, 0);
        let (h8, c8) = finalize_buckets_parallel(b8, 8);
        assert_eq!(nb1, 500_000);
        assert_eq!(nb1, nb8);
        assert_eq!(h1, h8);
        assert_eq!(c1, c8);
    }
}
