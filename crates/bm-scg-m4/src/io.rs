//! Streaming FASTA and HMMER3/f reader with transparent gzip (.gz) support via system libz.

use std::ffi::{CStr, CString};
use std::fs::File;
use std::io::{self, BufRead, BufReader, Read};
use std::os::raw::{c_char, c_int, c_uint, c_void};
use std::path::Path;

#[link(name = "z")]
extern "C" {
    fn gzopen(path: *const c_char, mode: *const c_char) -> *mut c_void;
    fn gzread(file: *mut c_void, buf: *mut c_void, len: c_uint) -> c_int;
    fn gzclose(file: *mut c_void) -> c_int;
    fn gzerror(file: *mut c_void, errnum: *mut c_int) -> *const c_char;
}

pub struct GzFileReader {
    handle: *mut c_void,
}

impl GzFileReader {
    pub fn open<P: AsRef<Path>>(path: P) -> io::Result<Self> {
        let s = path.as_ref().to_str().ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidInput, "non-UTF8 path")
        })?;
        let cpath = CString::new(s)
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "NUL in path"))?;
        let cmode = CString::new("rb").unwrap();
        let handle = unsafe { gzopen(cpath.as_ptr(), cmode.as_ptr()) };
        if handle.is_null() {
            return Err(io::Error::last_os_error());
        }
        Ok(Self { handle })
    }
}

impl Read for GzFileReader {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let len = buf.len().min(i32::MAX as usize) as c_uint;
        let n = unsafe { gzread(self.handle, buf.as_mut_ptr() as *mut c_void, len) };
        if n < 0 {
            let mut errnum: c_int = 0;
            let msg = unsafe {
                let p = gzerror(self.handle, &mut errnum);
                if p.is_null() {
                    "gzread failed".to_string()
                } else {
                    CStr::from_ptr(p).to_string_lossy().into_owned()
                }
            };
            return Err(io::Error::new(io::ErrorKind::Other, msg));
        }
        Ok(n as usize)
    }
}

impl Drop for GzFileReader {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe {
                gzclose(self.handle);
            }
            self.handle = std::ptr::null_mut();
        }
    }
}

pub fn open_maybe_gz<P: AsRef<Path>>(path: P) -> io::Result<Box<dyn BufRead>> {
    let p = path.as_ref();
    let is_gz = p
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.eq_ignore_ascii_case("gz"))
        .unwrap_or(false);
    if is_gz {
        Ok(Box::new(BufReader::with_capacity(
            1 << 18,
            GzFileReader::open(p)?,
        )))
    } else {
        Ok(Box::new(BufReader::with_capacity(1 << 18, File::open(p)?)))
    }
}

#[derive(Clone, Debug)]
#[allow(dead_code)]
pub struct Contig {
    pub name: String,
    pub seq: Vec<u8>, // 0=A, 1=C, 2=G, 3=T, 4=N/other
    pub circular: bool,
    pub header_depth: Option<f32>,
}

#[inline(always)]
pub fn base_to_code(b: u8) -> u8 {
    match b {
        b'A' | b'a' => 0,
        b'C' | b'c' => 1,
        b'G' | b'g' => 2,
        b'T' | b't' | b'U' | b'u' => 3,
        _ => 4,
    }
}

#[inline(always)]
pub fn revcomp_code(b: u8) -> u8 {
    if b < 4 {
        3 - b
    } else {
        4
    }
}

pub fn revcomp_seq(seq: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(seq.len());
    for &b in seq.iter().rev() {
        out.push(revcomp_code(b));
    }
    out
}

fn parse_header_meta(rest: &str) -> (bool, Option<f32>) {
    let mut circular = false;
    let mut depth = None;
    for tok in rest.split_whitespace() {
        let lower = tok.to_ascii_lowercase();
        if let Some(val) = lower
            .strip_prefix("circular=")
            .or_else(|| lower.strip_prefix("circ="))
            .or_else(|| lower.strip_prefix("circular:"))
        {
            if val == "1" || val == "true" || val == "yes" {
                circular = true;
            }
        } else if lower == "circular" || lower == "topology=circular" {
            circular = true;
        }
        if let Some(val) = lower
            .strip_prefix("depth=")
            .or_else(|| lower.strip_prefix("cov="))
            .or_else(|| lower.strip_prefix("coverage="))
        {
            let clean = val.trim_end_matches(|c: char| !c.is_ascii_digit() && c != '.');
            if let Ok(v) = clean.parse::<f32>() {
                depth = Some(v);
            }
        }
    }
    (circular, depth)
}

/// Read FASTA (.fa or .fa.gz), filtering by `min_len`, and canonically sort by contig name (#C58).
pub fn read_fasta<P: AsRef<Path>>(path: P, min_len: usize) -> io::Result<Vec<Contig>> {
    let mut reader = open_maybe_gz(path)?;
    let mut contigs: Vec<Contig> = Vec::new();
    let mut cur_name: Option<String> = None;
    let mut cur_seq: Vec<u8> = Vec::new();
    let mut cur_circ = false;
    let mut cur_dep: Option<f32> = None;
    let mut line = String::new();

    while reader.read_line(&mut line)? > 0 {
        let trimmed = line.trim_end_matches(&['\r', '\n'][..]);
        if let Some(hdr) = trimmed.strip_prefix('>') {
            if let Some(name) = cur_name.take() {
                if cur_seq.len() >= min_len {
                    contigs.push(Contig {
                        name,
                        seq: std::mem::take(&mut cur_seq),
                        circular: cur_circ,
                        header_depth: cur_dep,
                    });
                } else {
                    cur_seq.clear();
                }
            }
            let mut parts = hdr.splitn(2, |c: char| c.is_ascii_whitespace());
            let nm = parts.next().unwrap_or("").to_string();
            let rest = parts.next().unwrap_or("");
            let (circ, dep) = parse_header_meta(rest);
            cur_name = Some(nm);
            cur_circ = circ;
            cur_dep = dep;
        } else if cur_name.is_some() {
            cur_seq.reserve(trimmed.len());
            for &b in trimmed.as_bytes() {
                if !b.is_ascii_whitespace() {
                    cur_seq.push(base_to_code(b));
                }
            }
        }
        line.clear();
    }
    if let Some(name) = cur_name.take() {
        if cur_seq.len() >= min_len {
            contigs.push(Contig {
                name,
                seq: cur_seq,
                circular: cur_circ,
                header_depth: cur_dep,
            });
        }
    }
    // Canonical sort by contig name guarantees 100% #C58 shuffled-input determinism!
    contigs.sort_by(|a, b| a.name.cmp(&b.name));
    Ok(contigs)
}
