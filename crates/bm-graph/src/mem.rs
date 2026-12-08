// Memory telemetry from libSystem (no crates): getrusage max RSS, and proc_pid_rusage (RUSAGE_INFO_V4) for the
// current resident size, current physical footprint and lifetime maximum footprint (what macOS charges the process).
#[repr(C)]
struct Rusage {
    times: [i64; 4],
    maxrss: i64,
    rest: [i64; 13],
}

#[cfg(target_os = "macos")]
#[repr(C)]
struct RusageInfoV4 {
    uuid: [u8; 16],
    v: [u64; 40],
}

extern "C" {
    fn getrusage(who: i32, usage: *mut Rusage) -> i32;
}

#[cfg(target_os = "macos")]
extern "C" {
    fn proc_pid_rusage(pid: i32, flavor: i32, buffer: *mut RusageInfoV4) -> i32;
    fn getpid() -> i32;
}

pub fn peak_gb() -> f64 {
    let mut r = Rusage { times: [0; 4], maxrss: 0, rest: [0; 13] };
    unsafe {
        getrusage(0, &mut r);
    }
    let b = if cfg!(target_os = "macos") { r.maxrss } else { r.maxrss * 1024 };
    b as f64 / 1e9
}

/// (resident, footprint, lifetime max footprint) in GB
#[cfg(target_os = "macos")]
pub fn footprint_gb() -> (f64, f64, f64) {
    let mut r = RusageInfoV4 { uuid: [0; 16], v: [0; 40] };
    let ok = unsafe { proc_pid_rusage(getpid(), 4, &mut r) };
    if ok != 0 {
        return (0.0, 0.0, 0.0);
    }
    (r.v[6] as f64 / 1e9, r.v[7] as f64 / 1e9, r.v[28] as f64 / 1e9)
}

/// Linux has no proc_pid_rusage / physical footprint: (VmRSS, VmRSS, VmHWM) from /proc/self/status (telemetry only).
#[cfg(not(target_os = "macos"))]
pub fn footprint_gb() -> (f64, f64, f64) {
    let s = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    let gb = |key: &str| {
        s.lines()
            .find(|l| l.starts_with(key))
            .and_then(|l| l.split_whitespace().nth(1))
            .and_then(|v| v.parse::<f64>().ok())
            .unwrap_or(0.0)
            * 1024.0
            / 1e9
    };
    let rss = gb("VmRSS:");
    (rss, rss, gb("VmHWM:"))
}

pub fn log(label: &str) {
    let (rss, fp, maxfp) = footprint_gb();
    eprintln!("[mem] {} peak {:.2} GB | now rss {:.2} footprint {:.2} | max footprint {:.2} GB", label, peak_gb(), rss, fp, maxfp);
}

#[cfg(target_os = "macos")]
extern "C" {
    fn malloc_zone_pressure_relief(zone: *mut std::ffi::c_void, goal: usize) -> usize;
}

/// UniASM v2: hand pages that malloc keeps after large frees back to the OS (all zones). Without it v1's resident
/// size ran ~2x its physical footprint (p4q: max RSS 21.6 GB vs max footprint 11.8 GB), and max RSS is the number
/// queue tickets and /usr/bin/time report. Output-neutral.
pub fn relief() {
    #[cfg(target_os = "macos")]
    unsafe {
        malloc_zone_pressure_relief(std::ptr::null_mut(), 0);
    }
}

/// Detect host physical RAM in GiB (zero external crates). Defaults to 128.0 GiB if unknown.
#[cfg(target_os = "macos")]
pub fn host_ram_gb() -> f64 {
    extern "C" {
        fn sysctlbyname(
            name: *const std::ffi::c_char,
            oldp: *mut std::ffi::c_void,
            oldlenp: *mut usize,
            newp: *mut std::ffi::c_void,
            newlen: usize,
        ) -> i32;
    }
    let mut memsize: u64 = 0;
    let mut len: usize = std::mem::size_of::<u64>();
    let name = b"hw.memsize\0";
    let rc = unsafe {
        sysctlbyname(
            name.as_ptr() as *const std::ffi::c_char,
            (&mut memsize as *mut u64) as *mut std::ffi::c_void,
            &mut len,
            std::ptr::null_mut(),
            0,
        )
    };
    if rc == 0 && memsize > 0 {
        memsize as f64 / 1_073_741_824.0
    } else {
        128.0
    }
}

#[cfg(target_os = "linux")]
pub fn host_ram_gb() -> f64 {
    if let Ok(s) = std::fs::read_to_string("/proc/meminfo") {
        for line in s.lines() {
            if let Some(rest) = line.strip_prefix("MemTotal:") {
                if let Some(kb) = rest.split_whitespace().next().and_then(|v| v.parse::<f64>().ok()) {
                    if kb > 0.0 {
                        return kb * 1024.0 / 1_073_741_824.0;
                    }
                }
            }
        }
    }
    128.0
}

#[cfg(not(any(target_os = "macos", target_os = "linux")))]
pub fn host_ram_gb() -> f64 {
    128.0
}
