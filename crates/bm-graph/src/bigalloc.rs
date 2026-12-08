// UniASM v2: blocks of >= 64 KiB come straight from mmap and go back with munmap on free. macOS's malloc keeps freed
// large blocks as reusable pages, which count in resident size but not in the physical footprint, so v1's max RSS
// grew stage by stage to ~2-3x its footprint (tiny 12.7 vs 4.4 GB, p4q 21.6 vs 11.8 GB). Smaller blocks use the
// system allocator. Output-neutral.
use std::alloc::{GlobalAlloc, Layout, System};

const BIG: usize = 1 << 16;
const PROT_READ: i32 = 1;
const PROT_WRITE: i32 = 2;
const MAP_PRIVATE: i32 = 0x0002;
#[cfg(target_os = "macos")]
const MAP_ANON: i32 = 0x1000;
#[cfg(not(target_os = "macos"))]
const MAP_ANON: i32 = 0x20; // Linux MAP_ANONYMOUS (0x1000 is MAP_DENYWRITE there: fd -1 -> EBADF -> null)

extern "C" {
    fn mmap(addr: *mut u8, len: usize, prot: i32, flags: i32, fd: i32, off: i64) -> *mut u8;
    fn munmap(addr: *mut u8, len: usize) -> i32;
}

pub struct BigMmap;

#[inline]
fn big(l: &Layout) -> bool {
    l.size() >= BIG && l.align() <= 4096
}

unsafe fn map(n: usize) -> *mut u8 {
    let p = mmap(std::ptr::null_mut(), n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if p as isize == -1 { std::ptr::null_mut() } else { p }
}

unsafe impl GlobalAlloc for BigMmap {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        if big(&l) { map(l.size()) } else { System.alloc(l) }
    }
    unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
        // fresh anonymous pages are zero
        if big(&l) { map(l.size()) } else { System.alloc_zeroed(l) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        if big(&l) { munmap(p, l.size()); } else { System.dealloc(p, l) }
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, n: usize) -> *mut u8 {
        let nl = Layout::from_size_align_unchecked(n, l.align());
        if !big(&l) && !big(&nl) {
            return System.realloc(p, l, n);
        }
        let q = self.alloc(nl);
        if !q.is_null() {
            std::ptr::copy_nonoverlapping(p, q, l.size().min(n));
            self.dealloc(p, l);
        }
        q
    }
}
