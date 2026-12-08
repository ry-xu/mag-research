//! `bm-onephase` — Native Rust hot-kernels (`cdylib` + CLI) for `opus_onephase`.
//!
//! Zero external crate dependencies, Apple Silicon Accelerate AMX + multi-core `std::thread::scope`,
//! panic-safe C-ABI (`catch_unwind` at every boundary) callable directly via Python `ctypes` + NumPy pointers.

pub mod graph;
pub mod bucket;
pub mod solver;
pub mod tnf;
pub mod walks;

use std::ffi::c_void;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::Path;
use std::slice;

use crate::graph::{
    find_tip_overlaps_par, parse_graph_dir, tip_complexities_par, ParsedGraph,
    TipOverlapResult,
};
use crate::solver::{merge_depth_cost_batch, mix_depth_gain, MergeTermsOut, SolverCtx, SolverParams};
use crate::tnf::{prepare_sp_u_par, tnf_gc_counts_par, window_tnf};
use crate::walks::{orf_cover_batch_par, trace_walks_batch_par, BatchWalksOut, WalkGraphView, WalkStatsC, WalkTraceFlags};

pub const ABI_VERSION: i32 = 7;

const TNF_RS_SHA256_C: &[u8] = concat!(env!("BM_TNF_RS_SHA256"), "\0").as_bytes();
const LIB_RS_SHA256_C: &[u8] = concat!(env!("BM_LIB_RS_SHA256"), "\0").as_bytes();
const ALL_RS_SHA256_C: &[u8] = concat!(env!("BM_ALL_RS_SHA256"), "\0").as_bytes();

#[no_mangle]
pub extern "C" fn bm_onephase_abi_version() -> i32 {
    ABI_VERSION
}

#[no_mangle]
pub extern "C" fn bm_onephase_tnf_rs_sha256() -> *const std::ffi::c_char {
    TNF_RS_SHA256_C.as_ptr() as *const std::ffi::c_char
}

#[no_mangle]
pub extern "C" fn bm_onephase_lib_rs_sha256() -> *const std::ffi::c_char {
    LIB_RS_SHA256_C.as_ptr() as *const std::ffi::c_char
}

#[no_mangle]
pub extern "C" fn bm_onephase_all_rs_sha256() -> *const std::ffi::c_char {
    ALL_RS_SHA256_C.as_ptr() as *const std::ffi::c_char
}

// ----------------------------------------------------------------------------------------------
// 1. TNF / GC / sp_u FFI
// ----------------------------------------------------------------------------------------------

#[no_mangle]
pub unsafe extern "C" fn bm_tnf_gc_counts(
    seq_buf: *const u8,
    seq_len: usize,
    seq_off: *const i64,
    n: usize,
    out_tnf: *mut u32,
    out_gc: *mut f32,
    out_acgt: *mut u32,
    threads: i32,
) -> i32 {
    let res = catch_unwind(AssertUnwindSafe(|| {
        if n == 0 {
            return 0;
        }
        let sb = if seq_len > 0 { slice::from_raw_parts(seq_buf, seq_len) } else { &[] };
        let so = slice::from_raw_parts(seq_off, n + 1);
        let tnf = slice::from_raw_parts_mut(out_tnf, n * 136);
        let gc = slice::from_raw_parts_mut(out_gc, n);
        let acgt = slice::from_raw_parts_mut(out_acgt, n);
        tnf_gc_counts_par(sb, so, tnf, gc, acgt, threads);
        0
    }));
    res.unwrap_or(-1)
}

#[no_mangle]
pub unsafe extern "C" fn bm_window_tnf(
    seq_buf: *const u8,
    seq_len: usize,
    starts: *const i64,
    ends: *const i64,
    nw: usize,
    out_f64: *mut f64,
) -> i32 {
    let res = catch_unwind(AssertUnwindSafe(|| {
        if nw == 0 {
            return 0;
        }
        let sb = if seq_len > 0 { slice::from_raw_parts(seq_buf, seq_len) } else { &[] };
        let st = slice::from_raw_parts(starts, nw);
        let en = slice::from_raw_parts(ends, nw);
        let out = slice::from_raw_parts_mut(out_f64, nw * 136);
        window_tnf(sb, st, en, out);
        0
    }));
    res.unwrap_or(-1)
}

#[no_mangle]
pub unsafe extern "C" fn bm_prepare_sp_u(
    tnf_u32: *const u32,
    n: usize,
    a0: f64,
    out_tnf_n: *mut f64,
    out_pglob: *mut f64,
    out_sp_u: *mut f32,
    threads: i32,
) -> i32 {
    let res = catch_unwind(AssertUnwindSafe(|| {
        let tnf = if n > 0 { slice::from_raw_parts(tnf_u32, n * 136) } else { &[] };
        let tn = if n > 0 { slice::from_raw_parts_mut(out_tnf_n, n) } else { &mut [] };
        let pg_sl = slice::from_raw_parts_mut(out_pglob, 136);
        let sp = if n > 0 { slice::from_raw_parts_mut(out_sp_u, n * 136) } else { &mut [] };
        let mut pg = [0.0f64; 136];
        prepare_sp_u_par(tnf, n, a0, tn, &mut pg, sp, threads);
        pg_sl.copy_from_slice(&pg);
        0
    }));
    res.unwrap_or(-1)
}

// ----------------------------------------------------------------------------------------------
// 2. Graph loader & Bridge overlap FFI
// ----------------------------------------------------------------------------------------------

#[repr(C)]
pub struct GraphMetaC {
    pub k: i32,
    pub k_cigar: i32,
    pub s_count: i32,
    pub pe_is_pe95: i32,
    pub n: usize,
    pub n_raw: usize,
    pub seq_len: usize,
    pub n_gfa: usize,
    pub n_pe: usize,
    pub n_bub: usize,
    pub n_link_dropped: usize,
    pub n_insert_med: usize,
    pub n_mean_rl: usize,
}

#[no_mangle]
pub unsafe extern "C" fn bm_graph_load_dir(
    path_utf8: *const u8,
    path_len: usize,
    active_min_len: i32,
    out_handle: *mut *mut c_void,
) -> i32 {
    let res = catch_unwind(AssertUnwindSafe(|| {
        let bytes = slice::from_raw_parts(path_utf8, path_len);
        let Ok(pstr) = std::str::from_utf8(bytes) else {
            return -2;
        };
        match parse_graph_dir(Path::new(pstr), active_min_len) {
            Ok(pg) => {
                *out_handle = Box::into_raw(Box::new(pg)) as *mut c_void;
                0
            }
            Err(_) => -3,
        }
    }));
    res.unwrap_or(-1)
}

#[no_mangle]
pub unsafe extern "C" fn bm_graph_meta(handle: *const c_void, out: *mut GraphMetaC) -> i32 {
    if handle.is_null() || out.is_null() {
        return -1;
    }
    let pg = &*(handle as *const ParsedGraph);
    *out = GraphMetaC {
        k: pg.k,
        k_cigar: pg.k_cigar,
        s_count: pg.s_count as i32,
        pe_is_pe95: if pg.pe_is_pe95 { 1 } else { 0 },
        n: pg.n,
        n_raw: pg.n_raw,
        seq_len: pg.seq_buf.len(),
        n_gfa: pg.gfa_a.len(),
        n_pe: pg.pe_a.len(),
        n_bub: pg.bub_left.len(),
        n_link_dropped: pg.n_link_dropped,
        n_insert_med: pg.insert_med.len(),
        n_mean_rl: pg.mean_rl.len(),
    };
    0
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn bm_graph_copy_arrays(
    handle: *const c_void,
    uid: *mut i64,
    length: *mut i32,
    seq_off: *mut i64,
    seq_buf: *mut u8,
    y: *mut f32,
    e_exp: *mut f32,
    kmer_cov: *mut f32,
    reads: *mut f32,
    gfa_a: *mut i64,
    gfa_b: *mut i64,
    pe_a: *mut i64,
    pe_b: *mut i64,
    pe_w: *mut f32,
    bub_left: *mut i64,
    bub_right: *mut i64,
    bub_v1: *mut i64,
    bub_v2: *mut i64,
    bub_gnb: *mut f32,
    bub_class: *mut u8,
    insert_med: *mut f64,
    mean_rl: *mut f64,
) -> i32 {
    let res = catch_unwind(AssertUnwindSafe(|| {
        let pg = &*(handle as *const ParsedGraph);
        if pg.n > 0 {
            slice::from_raw_parts_mut(uid, pg.n).copy_from_slice(&pg.uid);
            slice::from_raw_parts_mut(length, pg.n).copy_from_slice(&pg.length);
            slice::from_raw_parts_mut(y, pg.n * pg.s_count).copy_from_slice(&pg.y);
            slice::from_raw_parts_mut(e_exp, pg.n * pg.s_count).copy_from_slice(&pg.e_exp);
            slice::from_raw_parts_mut(kmer_cov, pg.n).copy_from_slice(&pg.kmer_cov);
            slice::from_raw_parts_mut(reads, pg.n * pg.s_count).copy_from_slice(&pg.reads);
        }
        slice::from_raw_parts_mut(seq_off, pg.n + 1).copy_from_slice(&pg.seq_off);
        if !pg.seq_buf.is_empty() {
            slice::from_raw_parts_mut(seq_buf, pg.seq_buf.len()).copy_from_slice(&pg.seq_buf);
        }
        if !pg.gfa_a.is_empty() {
            slice::from_raw_parts_mut(gfa_a, pg.gfa_a.len()).copy_from_slice(&pg.gfa_a);
            slice::from_raw_parts_mut(gfa_b, pg.gfa_b.len()).copy_from_slice(&pg.gfa_b);
        }
        if !pg.pe_a.is_empty() {
            slice::from_raw_parts_mut(pe_a, pg.pe_a.len()).copy_from_slice(&pg.pe_a);
            slice::from_raw_parts_mut(pe_b, pg.pe_b.len()).copy_from_slice(&pg.pe_b);
            slice::from_raw_parts_mut(pe_w, pg.pe_w.len()).copy_from_slice(&pg.pe_w);
        }
        if !pg.bub_left.is_empty() {
            let nb = pg.bub_left.len();
            slice::from_raw_parts_mut(bub_left, nb).copy_from_slice(&pg.bub_left);
            slice::from_raw_parts_mut(bub_right, nb).copy_from_slice(&pg.bub_right);
            slice::from_raw_parts_mut(bub_v1, nb).copy_from_slice(&pg.bub_v1);
            slice::from_raw_parts_mut(bub_v2, nb).copy_from_slice(&pg.bub_v2);
            slice::from_raw_parts_mut(bub_gnb, nb).copy_from_slice(&pg.bub_gnb);
            slice::from_raw_parts_mut(bub_class, nb * 16).copy_from_slice(&pg.bub_class);
        }
        if !pg.insert_med.is_empty() {
            slice::from_raw_parts_mut(insert_med, pg.insert_med.len()).copy_from_slice(&pg.insert_med);
        }
        if !pg.mean_rl.is_empty() {
            slice::from_raw_parts_mut(mean_rl, pg.mean_rl.len()).copy_from_slice(&pg.mean_rl);
        }
        0
    }));
    res.unwrap_or(-1)
}

#[no_mangle]
pub unsafe extern "C" fn bm_graph_free(handle: *mut c_void) {
    if !handle.is_null() {
        drop(Box::from_raw(handle as *mut ParsedGraph));
    }
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn bm_find_tip_overlaps(
    seq_buf: *const u8,
    seq_len: usize,
    seq_off: *const i64,
    length: *const i32,
    n: usize,
    ends: *const i64,
    m: usize,
    ov_min: usize,
    ov_max: usize,
    max_mult: usize,
    threads: i32,
    out_handle: *mut *mut c_void,
) -> i32 {
    let res = catch_unwind(AssertUnwindSafe(|| {
        let sb = if seq_len > 0 { slice::from_raw_parts(seq_buf, seq_len) } else { &[] };
        let so = slice::from_raw_parts(seq_off, n + 1);
        let ln = if n > 0 { slice::from_raw_parts(length, n) } else { &[] };
        let en = if m > 0 { slice::from_raw_parts(ends, m) } else { &[] };
        match find_tip_overlaps_par(sb, so, ln, en, ov_min, ov_max, max_mult, threads) {
            Ok(r) => {
                *out_handle = Box::into_raw(Box::new(r)) as *mut c_void;
                0
            }
            Err(_) => -2,
        }
    }));
    res.unwrap_or(-1)
}

#[no_mangle]
pub unsafe extern "C" fn bm_tip_overlaps_lens(
    handle: *const c_void,
    out_n_pairs: *mut usize,
    out_m: *mut usize,
    out_t_len: *mut usize,
) -> i32 {
    if handle.is_null() {
        return -1;
    }
    let r = &*(handle as *const TipOverlapResult);
    *out_n_pairs = r.mx.len();
    *out_m = r.flood_ov.len();
    *out_t_len = r.tip_t.len();
    0
}

#[no_mangle]
pub unsafe extern "C" fn bm_tip_overlaps_copy(
    handle: *const c_void,
    out_mx: *mut i64,
    out_my: *mut i64,
    out_mov: *mut i32,
    out_flood: *mut i32,
    out_tip_t: *mut u8,
) -> i32 {
    let res = catch_unwind(AssertUnwindSafe(|| {
        let r = &*(handle as *const TipOverlapResult);
        if !r.mx.is_empty() {
            slice::from_raw_parts_mut(out_mx, r.mx.len()).copy_from_slice(&r.mx);
            slice::from_raw_parts_mut(out_my, r.my.len()).copy_from_slice(&r.my);
            slice::from_raw_parts_mut(out_mov, r.mov.len()).copy_from_slice(&r.mov);
        }
        if !r.flood_ov.is_empty() {
            slice::from_raw_parts_mut(out_flood, r.flood_ov.len()).copy_from_slice(&r.flood_ov);
        }
        if !r.tip_t.is_empty() {
            slice::from_raw_parts_mut(out_tip_t, r.tip_t.len()).copy_from_slice(&r.tip_t);
        }
        0
    }));
    res.unwrap_or(-1)
}

#[no_mangle]
pub unsafe extern "C" fn bm_tip_overlaps_free(handle: *mut c_void) {
    if !handle.is_null() {
        drop(Box::from_raw(handle as *mut TipOverlapResult));
    }
}

// ----------------------------------------------------------------------------------------------
// 3. Persistent Core Solver FFI
// ----------------------------------------------------------------------------------------------

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn bm_solver_create(
    n: usize,
    s_cnt: usize,
    m_cnt: usize,
    de: usize,
    params: *const SolverParams,
    length: *const f64,
    y: *const f64,
    e_exp: *const f64,
    pen_new_d: *const f64,
    tnf_u32: *const u32,
    tnf_n: *const f64,
    sp_u: *const f32,
    pglob: *const f64,
    mu0: *const f64,
    s0d: *const f64,
    is_branched: *const u8,
    adj_ptr: *const i64,
    adj_end: *const i64,
    adj_w: *const f64,
    n_adj: usize,
    mk_ptr: *const i64,
    mk_id: *const i64,
    mk_w: *const f64,
    n_mk: usize,
    mk_is_bac: *const u8,
    mk_is_ar: *const u8,
    emb_u: *const f32,
    emb_w: *const f64,
    out_handle: *mut *mut c_void,
) -> i32 {
    let res = catch_unwind(AssertUnwindSafe(|| {
        let p = *params;
        let len_s = if n > 0 { slice::from_raw_parts(length, n) } else { &[] };
        let y_s = if n > 0 { slice::from_raw_parts(y, n * s_cnt) } else { &[] };
        let e_s = if n > 0 { slice::from_raw_parts(e_exp, n * s_cnt) } else { &[] };
        let pen_s = if n > 0 { slice::from_raw_parts(pen_new_d, n) } else { &[] };
        let tnf_s = if n > 0 { slice::from_raw_parts(tnf_u32, n * 136) } else { &[] };
        let tn_s = if n > 0 { slice::from_raw_parts(tnf_n, n) } else { &[] };
        let sp_s = if n > 0 { slice::from_raw_parts(sp_u, n * 136) } else { &[] };
        let pg_s = slice::from_raw_parts(pglob, 136);
        let mu0_s = slice::from_raw_parts(mu0, s_cnt);
        let s0d_s = slice::from_raw_parts(s0d, s_cnt);
        let br_s = if n > 0 { slice::from_raw_parts(is_branched, n) } else { &[] };
        let aptr_s = slice::from_raw_parts(adj_ptr, 2 * n + 1);
        let aend_s = if n_adj > 0 { slice::from_raw_parts(adj_end, n_adj) } else { &[] };
        let aw_s = if n_adj > 0 { slice::from_raw_parts(adj_w, n_adj) } else { &[] };
        let mptr_s = slice::from_raw_parts(mk_ptr, n + 1);
        let mid_s = if n_mk > 0 { slice::from_raw_parts(mk_id, n_mk) } else { &[] };
        let mw_s = if n_mk > 0 { slice::from_raw_parts(mk_w, n_mk) } else { &[] };
        let mbac_s = slice::from_raw_parts(mk_is_bac, m_cnt);
        let mar_s = slice::from_raw_parts(mk_is_ar, m_cnt);
        let eu_s = if n > 0 { slice::from_raw_parts(emb_u, n * de.max(1)) } else { &[] };
        let ew_s = if n > 0 { slice::from_raw_parts(emb_w, n) } else { &[] };

        let ctx = SolverCtx::new(
            n, s_cnt, m_cnt, de, p, len_s, y_s, e_s, pen_s, tnf_s, tn_s, sp_s, pg_s, mu0_s,
            s0d_s, br_s, aptr_s, aend_s, aw_s, mptr_s, mid_s, mw_s, mbac_s, mar_s, eu_s, ew_s,
        );
        *out_handle = Box::into_raw(Box::new(ctx)) as *mut c_void;
        0
    }));
    res.unwrap_or(-1)
}

#[no_mangle]
pub unsafe extern "C" fn bm_solver_free(handle: *mut c_void) {
    if !handle.is_null() {
        drop(Box::from_raw(handle as *mut SolverCtx));
    }
}

#[no_mangle]
pub unsafe extern "C" fn bm_solver_set_adj_final(
    handle: *mut c_void,
    ptr: *const i64,
    end: *const i64,
    w: *const f64,
    n_edges: usize,
) -> i32 {
    let res = catch_unwind(AssertUnwindSafe(|| {
        let ctx = &mut *(handle as *mut SolverCtx);
        let p_s = slice::from_raw_parts(ptr, 2 * ctx.n + 1);
        let e_s = if n_edges > 0 { slice::from_raw_parts(end, n_edges) } else { &[] };
        let w_s = if n_edges > 0 { slice::from_raw_parts(w, n_edges) } else { &[] };
        ctx.set_adj_final(p_s, e_s, w_s);
        0
    }));
    res.unwrap_or(-1)
}

#[no_mangle]
pub unsafe extern "C" fn bm_solver_use_adj_final(handle: *mut c_void, enable: i32) -> i32 {
    let res = catch_unwind(AssertUnwindSafe(|| {
        let ctx = &mut *(handle as *mut SolverCtx);
        ctx.use_adj_final(enable != 0);
        0
    }));
    res.unwrap_or(-1)
}

/// c28: arm (finite lim) or clear (inf) the final bridge V-cycle's merge collision veto.
#[no_mangle]
pub unsafe extern "C" fn bm_solver_set_merge_dup_veto(handle: *mut c_void, lim: f64) -> i32 {
    let res = catch_unwind(AssertUnwindSafe(|| {
        let ctx = &mut *(handle as *mut SolverCtx);
        ctx.set_merge_dup_veto(lim);
        0
    }));
    res.unwrap_or(-1)
}

#[no_mangle]
pub unsafe extern "C" fn bm_solver_merge_veto_count(handle: *mut c_void, out_n: *mut i64) -> i32 {
    let res = catch_unwind(AssertUnwindSafe(|| {
        let ctx = &*(handle as *mut SolverCtx);
        *out_n = ctx.veto_count;
        0
    }));
    res.unwrap_or(-1)
}

#[no_mangle]
pub unsafe extern "C" fn bm_solver_set_fork_bubbles(
    handle: *mut c_void,
    fb_v1: *const i64,
    fb_v2: *const i64,
    nb: usize,
) -> i32 {
    let res = catch_unwind(AssertUnwindSafe(|| {
        let ctx = &mut *(handle as *mut SolverCtx);
        let v1 = if nb > 0 { slice::from_raw_parts(fb_v1, nb) } else { &[] };
        let v2 = if nb > 0 { slice::from_raw_parts(fb_v2, nb) } else { &[] };
        ctx.set_fork_bubbles(v1, v2);
        0
    }));
    res.unwrap_or(-1)
}

#[no_mangle]
pub unsafe extern "C" fn bm_solver_sync_z_from_py(
    handle: *mut c_void,
    z1: *const i64,
    z2: *const i64,
    recompute: i32,
) -> i32 {
    let res = catch_unwind(AssertUnwindSafe(|| {
        let ctx = &mut *(handle as *mut SolverCtx);
        if ctx.n > 0 {
            let s1 = slice::from_raw_parts(z1, ctx.n);
            let s2 = slice::from_raw_parts(z2, ctx.n);
            ctx.sync_z_from_slice(s1, s2);
        }
        if recompute != 0 {
            ctx.recompute_stats_full();
        }
        0
    }));
    res.unwrap_or(-1)
}

#[no_mangle]
pub unsafe extern "C" fn bm_solver_recompute_stats(handle: *mut c_void) -> i32 {
    let res = catch_unwind(AssertUnwindSafe(|| {
        let ctx = &mut *(handle as *mut SolverCtx);
        ctx.recompute_stats_full();
        0
    }));
    res.unwrap_or(-1)
}

#[no_mangle]
pub unsafe extern "C" fn bm_tip_complexities(
    tip_t: *const u8,
    m: usize,
    k: usize,
    xs: *const i64,
    ls: *const i64,
    n_cand: usize,
    out: *mut f64,
) -> i32 {
    let res = catch_unwind(AssertUnwindSafe(|| {
        if n_cand == 0 {
            return 0;
        }
        let tt = slice::from_raw_parts(tip_t, m * k);
        let xv = slice::from_raw_parts(xs, n_cand);
        let lv = slice::from_raw_parts(ls, n_cand);
        let ov = slice::from_raw_parts_mut(out, n_cand);
        tip_complexities_par(tt, xv, lv, k, ov);
        0
    }));
    res.unwrap_or(-1)
}

#[no_mangle]
pub unsafe extern "C" fn bm_solver_snapshot_z(handle: *mut c_void) -> i32 {
    let res = catch_unwind(AssertUnwindSafe(|| {
        let ctx = &mut *(handle as *mut SolverCtx);
        ctx.snapshot_z();
        0
    }));
    res.unwrap_or(-1)
}

#[no_mangle]
pub unsafe extern "C" fn bm_solver_active_fine_nodes_flm(
    handle: *const c_void,
    out_buf: *mut i64,
    out_len: *mut usize,
) -> i32 {
    let res = catch_unwind(AssertUnwindSafe(|| {
        let ctx = &*(handle as *const SolverCtx);
        let act = ctx.active_fine_nodes_flm();
        *out_len = act.len();
        if !act.is_empty() && !out_buf.is_null() {
            slice::from_raw_parts_mut(out_buf, act.len()).copy_from_slice(&act);
        }
        0
    }));
    res.unwrap_or(-1)
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn bm_merge_depth_cost_batch(
    pa: *const i64,
    pb: *const i64,
    m: usize,
    sy: *const f64,
    se: *const f64,
    ns: *const f64,
    bp: *const f64,
    g_cap: usize,
    s_cnt: usize,
    s0d: *const f64,
    alpha: f64,
    sys2: f64,
    neff_cap: f64,
    icap: *const f64,
    rank1: i32,
    oth: *const f64,
    out: *mut f64,
) -> i32 {
    let res = catch_unwind(AssertUnwindSafe(|| {
        if m == 0 {
            return 0;
        }
        let pas = slice::from_raw_parts(pa, m);
        let pbs = slice::from_raw_parts(pb, m);
        let sys = slice::from_raw_parts(sy, g_cap * s_cnt);
        let ses = slice::from_raw_parts(se, g_cap * s_cnt);
        let nss = slice::from_raw_parts(ns, g_cap);
        let bps = slice::from_raw_parts(bp, g_cap);
        let s0ds = slice::from_raw_parts(s0d, s_cnt);
        let icaps = slice::from_raw_parts(icap, m);
        let oths = slice::from_raw_parts(oth, m);
        let outs = slice::from_raw_parts_mut(out, m);
        merge_depth_cost_batch(
            pas,
            pbs,
            sys,
            ses,
            nss,
            bps,
            s_cnt,
            s0ds,
            alpha,
            sys2,
            neff_cap,
            icaps,
            rank1 != 0,
            oths,
            outs,
        );
        0
    }));
    res.unwrap_or(-1)
}

#[no_mangle]
pub unsafe extern "C" fn bm_solver_active_fine_nodes(
    handle: *const c_void,
    out_buf: *mut i64,
    out_len: *mut usize,
) -> i32 {
    let res = catch_unwind(AssertUnwindSafe(|| {
        let ctx = &*(handle as *const SolverCtx);
        let act = ctx.active_fine_nodes();
        *out_len = act.len();
        if !act.is_empty() && !out_buf.is_null() {
            slice::from_raw_parts_mut(out_buf, act.len()).copy_from_slice(&act);
        }
        0
    }));
    res.unwrap_or(-1)
}

#[no_mangle]
pub unsafe extern "C" fn bm_solver_free_ids_init(
    handle: *const c_void,
    out_free_ids: *mut i64,
    out_nfree: *mut i64,
) -> i32 {
    let res = catch_unwind(AssertUnwindSafe(|| {
        let ctx = &*(handle as *const SolverCtx);
        let dst = slice::from_raw_parts_mut(out_free_ids, ctx.g_cap + ctx.n);
        let mut nf = 0usize;
        for g in 0..ctx.g_cap {
            if ctx.cnt[g] == 0 {
                dst[nf] = g as i64;
                nf += 1;
            }
        }
        *out_nfree = nf as i64;
        0
    }));
    res.unwrap_or(-1)
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn bm_solver_fine_sweep(
    handle: *mut c_void,
    order: *const i64,
    n_ord: usize,
    free_ids: *mut i64,
    free_cap: usize,
    nfree: *mut i64,
    allow_pairs: i32,
    eta: f64,
    min_sis_bub: usize,
    out_nchg: *mut i64,
    out_df: *mut f64,
) -> i32 {
    let res = catch_unwind(AssertUnwindSafe(|| {
        let ctx = &mut *(handle as *mut SolverCtx);
        let ord = if n_ord > 0 { slice::from_raw_parts(order, n_ord) } else { &[] };
        let fids = if free_cap > 0 { slice::from_raw_parts_mut(free_ids, free_cap) } else { &mut [] };
        let sis = ctx.sister_keys(min_sis_bub);
        let mut nf = *nfree;
        let (nchg, df) = ctx.fine_sweep(ord, fids, &mut nf, allow_pairs != 0, eta, &sis);
        *nfree = nf;
        *out_nchg = nchg;
        *out_df = df;
        0
    }));
    res.unwrap_or(-1)
}

#[no_mangle]
pub unsafe extern "C" fn bm_solver_merge_round(
    handle: *mut c_void,
    use_knn: i32,
    out_nm: *mut i64,
    out_df: *mut f64,
    out_ncands: *mut usize,
    out_nknn: *mut usize,
) -> i32 {
    let res = catch_unwind(AssertUnwindSafe(|| {
        let ctx = &mut *(handle as *mut SolverCtx);
        let (nm, df, nc, nknn) = ctx.merge_round(use_knn != 0);
        *out_nm = nm;
        *out_df = df;
        *out_ncands = nc;
        *out_nknn = nknn;
        0
    }));
    res.unwrap_or(-1)
}

/// Parity debug: merge_round's filtered candidates + per-pair terms for the current state (nothing applied).
/// Returns a handle for `bm_debug_merge_terms_copy` / `bm_debug_merge_terms_free` (null on failure).
#[no_mangle]
pub unsafe extern "C" fn bm_solver_debug_merge_terms(
    handle: *const c_void,
    use_knn: i32,
    out_n: *mut usize,
    out_nknn: *mut usize,
) -> *mut c_void {
    let res = catch_unwind(AssertUnwindSafe(|| {
        let ctx = &*(handle as *const SolverCtx);
        let d = ctx.merge_terms(use_knn != 0);
        *out_n = d.pa.len();
        *out_nknn = d.nknn;
        Box::into_raw(Box::new(d)) as *mut c_void
    }));
    res.unwrap_or(std::ptr::null_mut())
}

#[no_mangle]
pub unsafe extern "C" fn bm_debug_merge_terms_copy(
    h: *const c_void,
    pa: *mut i64,
    pb: *mut i64,
    gain: *mut f64,
    gain_b: *mut f64,
    cd: *mut f64,
    c_seq: *mut f64,
    cs: *mut f64,
    size: *mut f64,
    copen: *mut f64,
    hetc: *mut f64,
    df: *mut f64,
    max_bp: *mut f64,
) -> i32 {
    let res = catch_unwind(AssertUnwindSafe(|| {
        let d = &*(h as *const MergeTermsOut);
        let n = d.pa.len();
        if n == 0 {
            return 0;
        }
        slice::from_raw_parts_mut(pa, n).copy_from_slice(&d.pa);
        slice::from_raw_parts_mut(pb, n).copy_from_slice(&d.pb);
        slice::from_raw_parts_mut(gain, n).copy_from_slice(&d.gain);
        slice::from_raw_parts_mut(gain_b, n).copy_from_slice(&d.gain_b);
        slice::from_raw_parts_mut(cd, n).copy_from_slice(&d.t.cd);
        slice::from_raw_parts_mut(c_seq, n).copy_from_slice(&d.t.c_seq);
        slice::from_raw_parts_mut(cs, n).copy_from_slice(&d.t.cs);
        slice::from_raw_parts_mut(size, n).copy_from_slice(&d.t.size);
        slice::from_raw_parts_mut(copen, n).copy_from_slice(&d.t.copen);
        slice::from_raw_parts_mut(hetc, n).copy_from_slice(&d.t.hetc);
        slice::from_raw_parts_mut(df, n).copy_from_slice(&d.df);
        slice::from_raw_parts_mut(max_bp, n).copy_from_slice(&d.t.max_bp_pair);
        0
    }));
    res.unwrap_or(-1)
}

#[no_mangle]
pub unsafe extern "C" fn bm_debug_merge_terms_free(h: *mut c_void) {
    if !h.is_null() {
        drop(Box::from_raw(h as *mut MergeTermsOut));
    }
}

/// Parity debug: NumPy's `np.argpartition(v, kth)` on one float32 row as the kNN uses it (out = the n permuted
/// indices; out[..kth] is the selection).
#[no_mangle]
pub unsafe extern "C" fn bm_debug_argpartition_f32(v: *const f32, n: usize, kth: usize, out: *mut i64) -> i32 {
    let res = catch_unwind(AssertUnwindSafe(|| {
        if n == 0 || kth >= n {
            return -2;
        }
        let vs = slice::from_raw_parts(v, n);
        let o = slice::from_raw_parts_mut(out, n);
        for (i, x) in o.iter_mut().enumerate() {
            *x = i as i64;
        }
        crate::solver::np_arg_introselect_pub(vs, o, kth);
        0
    }));
    res.unwrap_or(-1)
}

/// Parity debug: composition / UEMB / beta / cavity-responsibility statistics (null pointers are skipped).
#[no_mangle]
pub unsafe extern "C" fn bm_solver_debug_copy_seq(
    handle: *const c_void,
    out_sc: *mut f64,
    out_sn: *mut f64,
    out_spg: *mut f32,
    out_sz: *mut f64,
    out_sw: *mut f64,
    out_zh: *mut f32,
    out_beta: *mut f64,
    out_shr: *mut f64,
    out_de: *mut usize,
) -> i32 {
    let res = catch_unwind(AssertUnwindSafe(|| {
        let ctx = &*(handle as *const SolverCtx);
        let g = ctx.g_cap;
        if !out_de.is_null() {
            *out_de = ctx.de;
        }
        if !out_sc.is_null() {
            slice::from_raw_parts_mut(out_sc, g * 136).copy_from_slice(&ctx.sc);
        }
        if !out_sn.is_null() {
            slice::from_raw_parts_mut(out_sn, g).copy_from_slice(&ctx.sn);
        }
        if !out_spg.is_null() {
            slice::from_raw_parts_mut(out_spg, g * 136).copy_from_slice(&ctx.spg);
        }
        if !out_sz.is_null() {
            slice::from_raw_parts_mut(out_sz, g * ctx.de).copy_from_slice(&ctx.sz);
        }
        if !out_sw.is_null() {
            slice::from_raw_parts_mut(out_sw, g).copy_from_slice(&ctx.sw);
        }
        if !out_zh.is_null() {
            slice::from_raw_parts_mut(out_zh, g * ctx.de).copy_from_slice(&ctx.zh);
        }
        if !out_beta.is_null() {
            slice::from_raw_parts_mut(out_beta, g).copy_from_slice(&ctx.beta);
        }
        if !out_shr.is_null() {
            slice::from_raw_parts_mut(out_shr, ctx.n * ctx.s_cnt).copy_from_slice(&ctx.shr);
        }
        0
    }));
    res.unwrap_or(-1)
}

#[no_mangle]
pub unsafe extern "C" fn bm_solver_completion_round(
    handle: *mut c_void,
    out_nm: *mut i64,
    out_df: *mut f64,
    out_ncands: *mut usize,
    out_nguarded: *mut usize,
) -> i32 {
    let res = catch_unwind(AssertUnwindSafe(|| {
        let ctx = &mut *(handle as *mut SolverCtx);
        let (nm, df, nc, ng) = ctx.completion_round();
        *out_nm = nm;
        *out_df = df;
        *out_ncands = nc;
        *out_nguarded = ng;
        0
    }));
    res.unwrap_or(-1)
}

#[no_mangle]
pub unsafe extern "C" fn bm_solver_copy_absorb_round(handle: *mut c_void, out_nk: *mut i64) -> i32 {
    let res = catch_unwind(AssertUnwindSafe(|| {
        let ctx = &mut *(handle as *mut SolverCtx);
        *out_nk = ctx.copy_absorb_round();
        0
    }));
    res.unwrap_or(-1)
}

#[no_mangle]
pub unsafe extern "C" fn bm_solver_copy_z(
    handle: *const c_void,
    out_z1: *mut i64,
    out_z2: *mut i64,
) -> i32 {
    let res = catch_unwind(AssertUnwindSafe(|| {
        let ctx = &*(handle as *const SolverCtx);
        if ctx.n > 0 {
            slice::from_raw_parts_mut(out_z1, ctx.n).copy_from_slice(&ctx.z1);
            slice::from_raw_parts_mut(out_z2, ctx.n).copy_from_slice(&ctx.z2);
        }
        0
    }));
    res.unwrap_or(-1)
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn bm_solver_copy_summary(
    handle: *const c_void,
    out_cnt: *mut i64,
    out_bp: *mut f64,
    out_sy: *mut f64,
    out_se: *mut f64,
    out_ns: *mut f64,
    out_mk: *mut f64,
) -> i32 {
    let res = catch_unwind(AssertUnwindSafe(|| {
        let ctx = &*(handle as *const SolverCtx);
        let g = ctx.g_cap;
        if !out_cnt.is_null() {
            slice::from_raw_parts_mut(out_cnt, g).copy_from_slice(&ctx.cnt);
        }
        if !out_bp.is_null() {
            slice::from_raw_parts_mut(out_bp, g).copy_from_slice(&ctx.bp);
        }
        if !out_sy.is_null() {
            slice::from_raw_parts_mut(out_sy, g * ctx.s_cnt).copy_from_slice(&ctx.sy);
        }
        if !out_se.is_null() {
            slice::from_raw_parts_mut(out_se, g * ctx.s_cnt).copy_from_slice(&ctx.se);
        }
        if !out_ns.is_null() {
            slice::from_raw_parts_mut(out_ns, g).copy_from_slice(&ctx.ns);
        }
        if !out_mk.is_null() {
            slice::from_raw_parts_mut(out_mk, g * ctx.m_cnt).copy_from_slice(&ctx.mk);
        }
        0
    }));
    res.unwrap_or(-1)
}

#[no_mangle]
pub unsafe extern "C" fn bm_solver_active_count(
    handle: *const c_void,
    min_bp: f64,
    out_active: *mut usize,
    out_big: *mut usize,
) -> i32 {
    let res = catch_unwind(AssertUnwindSafe(|| {
        let ctx = &*(handle as *const SolverCtx);
        let mut act = 0usize;
        let mut big = 0usize;
        for g in 0..ctx.g_cap {
            if ctx.cnt[g] > 0 {
                act += 1;
                if ctx.bp[g] >= min_bp {
                    big += 1;
                }
            }
        }
        *out_active = act;
        *out_big = big;
        0
    }));
    res.unwrap_or(-1)
}

#[no_mangle]
pub unsafe extern "C" fn bm_mix_depth_gain(
    y: *const f64,
    ex: *const f64,
    in_a: *const u8,
    n: usize,
    s_cnt: usize,
    r: f64,
    iters: i32,
) -> f64 {
    catch_unwind(AssertUnwindSafe(|| {
        if n == 0 || s_cnt == 0 {
            return 0.0;
        }
        let ys = slice::from_raw_parts(y, n * s_cnt);
        let es = slice::from_raw_parts(ex, n * s_cnt);
        let ia = slice::from_raw_parts(in_a, n);
        mix_depth_gain(ys, es, ia, n, s_cnt, r, iters)
    }))
    .unwrap_or(f64::NAN)
}

// ----------------------------------------------------------------------------------------------
// 4. WalkTracer & ORF coding density FFI
// ----------------------------------------------------------------------------------------------

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn bm_trace_walks_batch(
    n: usize,
    k: i32,
    length: *const i32,
    ptr: *const i64,
    nbr: *const i64,
    n_nbr: usize,
    pptr: *const i64,
    pnbr: *const i64,
    pw: *const f64,
    n_pe: usize,
    pe_a: *const i64,
    pe_b: *const i64,
    pe_w_sum: *const f64,
    n_pe_end: usize,
    depth: *const f64,
    dvar: *const f64,
    window_bp: f64,
    tip_max_bp: i32,
    br_keys: *const i64,
    br_tot: *const f64,
    n_br: usize,
    tr_r: *const i64,
    tr_in: *const i64,
    tr_out: *const i64,
    tr_w: *const f64,
    n_tr: usize,
    bin_ptr: *const i64,
    n_bins: usize,
    nodes: *const i64,
    copies: *const i64,
    other_flow: *const f64,
    has_other: i32,
    flags: *const WalkTraceFlags,
    threads: i32,
    out_handle: *mut *mut c_void,
) -> i32 {
    let res = catch_unwind(AssertUnwindSafe(|| {
        let len_s = if n > 0 { slice::from_raw_parts(length, n) } else { &[] };
        let ptr_s = slice::from_raw_parts(ptr, 2 * n + 1);
        let nbr_s = if n_nbr > 0 { slice::from_raw_parts(nbr, n_nbr) } else { &[] };
        let pptr_s = slice::from_raw_parts(pptr, n + 1);
        let pnbr_s = if n_pe > 0 { slice::from_raw_parts(pnbr, n_pe) } else { &[] };
        let pw_s = if n_pe > 0 { slice::from_raw_parts(pw, n_pe) } else { &[] };
        let dep_s = if n > 0 { slice::from_raw_parts(depth, n) } else { &[] };
        let dvar_s = if n > 0 { slice::from_raw_parts(dvar, n) } else { &[] };
        let bptr_s = slice::from_raw_parts(bin_ptr, n_bins + 1);
        let tot_n = bptr_s[n_bins] as usize;
        let nodes_s = if tot_n > 0 { slice::from_raw_parts(nodes, tot_n) } else { &[] };
        let copies_s = if tot_n > 0 { slice::from_raw_parts(copies, tot_n) } else { &[] };
        let oth_opt = if has_other != 0 && tot_n > 0 {
            Some(slice::from_raw_parts(other_flow, tot_n))
        } else {
            None
        };
        let fl = *flags;
        let (pe_end_keys, pe_end_w) = if fl.join_policy == 3 && n_pe_end > 0 && !pe_a.is_null() {
            let pa_s = slice::from_raw_parts(pe_a, n_pe_end);
            let pb_s = slice::from_raw_parts(pe_b, n_pe_end);
            let pw_e = slice::from_raw_parts(pe_w_sum, n_pe_end);
            WalkGraphView::build_pe_end_index(n, pa_s, pb_s, pw_e)
        } else {
            (Vec::new(), Vec::new())
        };
        let view = WalkGraphView {
            n,
            k,
            length: len_s,
            ptr: ptr_s,
            nbr: nbr_s,
            pptr: pptr_s,
            pnbr: pnbr_s,
            pw: pw_s,
            pe_end_keys,
            pe_end_w,
            depth: dep_s,
            dvar: dvar_s,
            window_bp,
            tip_max_bp,
            br_keys: if n_br > 0 { slice::from_raw_parts(br_keys, n_br).to_vec() } else { Vec::new() },
            br_tot: if n_br > 0 && !br_tot.is_null() {
                slice::from_raw_parts(br_tot, n_br).to_vec()
            } else {
                vec![0.0; n_br]
            },
            rp_trip_keys: if n_tr > 0 && !tr_r.is_null() {
                let rr = slice::from_raw_parts(tr_r, n_tr);
                let ri = slice::from_raw_parts(tr_in, n_tr);
                let ro = slice::from_raw_parts(tr_out, n_tr);
                (0..n_tr).map(|j| (rr[j], ri[j], ro[j])).collect()
            } else {
                Vec::new()
            },
            rp_trip_w: if n_tr > 0 && !tr_w.is_null() {
                slice::from_raw_parts(tr_w, n_tr).to_vec()
            } else {
                Vec::new()
            },
        };
        let out = trace_walks_batch_par(&view, bptr_s, nodes_s, copies_s, oth_opt, &fl, threads);
        *out_handle = Box::into_raw(Box::new(out)) as *mut c_void;
        0
    }));
    res.unwrap_or(-1)
}

#[no_mangle]
pub unsafe extern "C" fn bm_walks_out_lens(
    handle: *const c_void,
    out_n_bins: *mut usize,
    out_n_walks: *mut usize,
    out_n_steps: *mut usize,
) -> i32 {
    if handle.is_null() {
        return -1;
    }
    let out = &*(handle as *const BatchWalksOut);
    *out_n_bins = out.bin_walk_ptr.len().saturating_sub(1);
    *out_n_walks = out.walk_step_ptr.len().saturating_sub(1);
    *out_n_steps = out.step_u.len();
    0
}

#[no_mangle]
pub unsafe extern "C" fn bm_walks_out_copy(
    handle: *const c_void,
    out_bin_walk_ptr: *mut i64,
    out_walk_step_ptr: *mut i64,
    out_step_u: *mut i64,
    out_step_plus: *mut u8,
) -> i32 {
    let res = catch_unwind(AssertUnwindSafe(|| {
        let out = &*(handle as *const BatchWalksOut);
        slice::from_raw_parts_mut(out_bin_walk_ptr, out.bin_walk_ptr.len())
            .copy_from_slice(&out.bin_walk_ptr);
        slice::from_raw_parts_mut(out_walk_step_ptr, out.walk_step_ptr.len())
            .copy_from_slice(&out.walk_step_ptr);
        if !out.step_u.is_empty() {
            slice::from_raw_parts_mut(out_step_u, out.step_u.len()).copy_from_slice(&out.step_u);
            slice::from_raw_parts_mut(out_step_plus, out.step_plus.len())
                .copy_from_slice(&out.step_plus);
        }
        0
    }));
    res.unwrap_or(-1)
}

#[no_mangle]
pub unsafe extern "C" fn bm_walks_out_stats(
    handle: *const c_void,
    out_stats: *mut WalkStatsC,
) -> i32 {
    if handle.is_null() || out_stats.is_null() {
        return -1;
    }
    let out = &*(handle as *const BatchWalksOut);
    *out_stats = out.stats;
    0
}

#[no_mangle]
pub unsafe extern "C" fn bm_walks_out_free(handle: *mut c_void) {
    if !handle.is_null() {
        drop(Box::from_raw(handle as *mut BatchWalksOut));
    }
}

#[no_mangle]
pub unsafe extern "C" fn bm_orf_cover_batch(
    seq_buf: *const u8,
    seq_len: usize,
    seq_off: *const i64,
    n_seqs: usize,
    min_codons: usize,
    out_cov: *mut i64,
    threads: i32,
) -> i32 {
    let res = catch_unwind(AssertUnwindSafe(|| {
        if n_seqs == 0 {
            return 0;
        }
        let sb = if seq_len > 0 { slice::from_raw_parts(seq_buf, seq_len) } else { &[] };
        let so = slice::from_raw_parts(seq_off, n_seqs + 1);
        let oc = slice::from_raw_parts_mut(out_cov, n_seqs);
        orf_cover_batch_par(sb, so, min_codons, oc, threads);
        0
    }));
    res.unwrap_or(-1)
}


// ---- Native Rust Bucket Solver FFI (0-ULP parity with bucket_solver.py) ----

#[no_mangle]
pub unsafe extern "C" fn bm_solver_bucket_sync_singletons(handle: *mut c_void) -> i32 {
    if handle.is_null() { return -1; }
    let res = std::panic::catch_unwind(AssertUnwindSafe(|| {
        let ctx = &mut *(handle as *mut SolverCtx);
        ctx.bucket_sync_singletons();
        0
    }));
    res.unwrap_or(-1)
}

#[no_mangle]
pub unsafe extern "C" fn bm_solver_bucket_remove(handle: *mut c_void, g: i64) -> i32 {
    if handle.is_null() || g < 0 { return -1; }
    let res = std::panic::catch_unwind(AssertUnwindSafe(|| {
        let ctx = &mut *(handle as *mut SolverCtx);
        ctx.bucket_remove(g as usize);
        0
    }));
    res.unwrap_or(-1)
}

#[no_mangle]
pub unsafe extern "C" fn bm_solver_bucket_set(
    handle: *mut c_void,
    g: i64,
    k: usize,
    c: *const f64,
    n: *const f64,
    sp: *const f32,
    sz: *const f64,
    sw: *const f64,
    zh: *const f32,
    sy: *const f64,
    se: *const f64,
    ns: *const f64,
    bp: *const f64,
    mk: *const f64,
) -> i32 {
    if handle.is_null() || g < 0 { return -1; }
    let res = std::panic::catch_unwind(AssertUnwindSafe(|| {
        let ctx = &mut *(handle as *mut SolverCtx);
        let s_cnt = ctx.s_cnt;
        let m_cnt = ctx.m_cnt;
        let de = ctx.de;
        ctx.bucket_set_from_raw(
            g as usize,
            k,
            slice::from_raw_parts(c, k * 136),
            slice::from_raw_parts(n, k),
            slice::from_raw_parts(sp, k * 136),
            slice::from_raw_parts(sz, k * de),
            slice::from_raw_parts(sw, k),
            slice::from_raw_parts(zh, k * de),
            slice::from_raw_parts(sy, k * s_cnt),
            slice::from_raw_parts(se, k * s_cnt),
            slice::from_raw_parts(ns, k),
            slice::from_raw_parts(bp, k),
            slice::from_raw_parts(mk, k * m_cnt),
        );
        0
    }));
    res.unwrap_or(-1)
}

#[no_mangle]
pub unsafe extern "C" fn bm_solver_bucket_get_k(handle: *mut c_void, g: i64) -> i64 {
    if handle.is_null() || g < 0 { return -1; }
    let res = std::panic::catch_unwind(AssertUnwindSafe(|| {
        let ctx = &*(handle as *const SolverCtx);
        ctx.buckets.get(&(g as usize)).map_or(0i64, |b| b.k as i64)
    }));
    res.unwrap_or(-1)
}

#[no_mangle]
pub unsafe extern "C" fn bm_solver_bucket_copy(
    handle: *mut c_void,
    g: i64,
    out_c: *mut f64,
    out_n: *mut f64,
    out_sp: *mut f32,
    out_sz: *mut f64,
    out_sw: *mut f64,
    out_zh: *mut f32,
    out_sy: *mut f64,
    out_se: *mut f64,
    out_ns: *mut f64,
    out_bp: *mut f64,
    out_mk: *mut f64,
) -> i32 {
    if handle.is_null() || g < 0 { return -1; }
    let res = std::panic::catch_unwind(AssertUnwindSafe(|| {
        let ctx = &*(handle as *const SolverCtx);
        let b = match ctx.buckets.get(&(g as usize)) {
            Some(b) => b,
            None => return 1,
        };
        let k = b.k;
        slice::from_raw_parts_mut(out_c, k * 136).copy_from_slice(&b.c);
        slice::from_raw_parts_mut(out_n, k).copy_from_slice(&b.n);
        slice::from_raw_parts_mut(out_sp, k * 136).copy_from_slice(&b.sp);
        slice::from_raw_parts_mut(out_sz, k * b.de).copy_from_slice(&b.sz);
        slice::from_raw_parts_mut(out_sw, k).copy_from_slice(&b.sw);
        slice::from_raw_parts_mut(out_zh, k * b.de).copy_from_slice(&b.zh);
        slice::from_raw_parts_mut(out_sy, k * b.s_cnt).copy_from_slice(&b.sy);
        slice::from_raw_parts_mut(out_se, k * b.s_cnt).copy_from_slice(&b.se);
        slice::from_raw_parts_mut(out_ns, k).copy_from_slice(&b.ns);
        slice::from_raw_parts_mut(out_bp, k).copy_from_slice(&b.bp);
        slice::from_raw_parts_mut(out_mk, k * b.m_cnt).copy_from_slice(&b.mk);
        0
    }));
    res.unwrap_or(-1)
}

#[no_mangle]
pub unsafe extern "C" fn bm_solver_bucket_core_mask(
    handle: *mut c_void,
    core_bp: f64,
    require_long_ctg: i32,
    min_long_bp: f64,
    out_mask: *mut u8,
) -> i32 {
    if handle.is_null() || out_mask.is_null() { return -1; }
    let res = std::panic::catch_unwind(AssertUnwindSafe(|| {
        let ctx = &*(handle as *const SolverCtx);
        let cm = ctx.compute_core_mask(core_bp, require_long_ctg != 0, min_long_bp);
        slice::from_raw_parts_mut(out_mask, ctx.g_cap).copy_from_slice(&cm);
        0
    }));
    res.unwrap_or(-1)
}

#[no_mangle]
pub unsafe extern "C" fn bm_solver_bucket_merge_round(
    handle: *mut c_void,
    bp: *const bucket::BucketParamsC,
    core_mask: *const u8,
    part_id_dense: *const i64,
    extra_tau: f64,
    use_knn: i32,
    check_conflict_linked: i32,
    out_nm: *mut i64,
    out_df: *mut f64,
    out_nveto: *mut i64,
) -> i32 {
    if handle.is_null() || bp.is_null() { return -1; }
    let res = std::panic::catch_unwind(AssertUnwindSafe(|| {
        let ctx = &mut *(handle as *mut SolverCtx);
        let cm = if core_mask.is_null() { None } else { Some(slice::from_raw_parts(core_mask, ctx.g_cap)) };
        let pm = if part_id_dense.is_null() { None } else { Some(slice::from_raw_parts(part_id_dense, ctx.g_cap)) };
        let (nm, df, nv) = ctx.bucket_merge_round_native(
            &*bp, cm, pm, extra_tau, use_knn != 0, check_conflict_linked != 0,
        );
        if !out_nm.is_null() { *out_nm = nm; }
        if !out_df.is_null() { *out_df = df; }
        if !out_nveto.is_null() { *out_nveto = nv; }
        0
    }));
    res.unwrap_or(-1)
}

#[no_mangle]
pub unsafe extern "C" fn bm_solver_bucket_late_attach(
    handle: *mut c_void,
    bp: *const bucket::BucketParamsC,
    core_floor: f64,
    target_min_bp: f64,
    out_natt: *mut i64,
) -> i32 {
    if handle.is_null() || bp.is_null() { return -1; }
    let res = std::panic::catch_unwind(AssertUnwindSafe(|| {
        let ctx = &mut *(handle as *mut SolverCtx);
        let n_att = ctx.bucket_late_attach_native(&*bp, core_floor, target_min_bp);
        if !out_natt.is_null() { *out_natt = n_att; }
        0
    }));
    res.unwrap_or(-1)
}

#[no_mangle]
pub unsafe extern "C" fn bm_solver_inbin_linear_atoms(
    handle: *mut c_void,
    nodes: *const i64,
    n_nodes: usize,
    out_flat: *mut i64,
    out_ptr: *mut i64,
    out_n_atoms: *mut usize,
) -> i32 {
    if handle.is_null() { return -1; }
    let res = std::panic::catch_unwind(AssertUnwindSafe(|| {
        let ctx = &*(handle as *const SolverCtx);
        let nds = if n_nodes > 0 { slice::from_raw_parts(nodes, n_nodes) } else { &[] };
        let (flat, ptr) = ctx.inbin_linear_atoms(nds);
        if n_nodes > 0 {
            slice::from_raw_parts_mut(out_flat, n_nodes).copy_from_slice(&flat);
        }
        slice::from_raw_parts_mut(out_ptr, ptr.len()).copy_from_slice(&ptr);
        *out_n_atoms = ptr.len() - 1;
        0
    }));
    res.unwrap_or(-1)
}

#[no_mangle]
pub unsafe extern "C" fn bm_solver_copy_spg_rows(
    handle: *mut c_void,
    rows: *const i64,
    n_rows: usize,
    out_spg: *mut f32,
) -> i32 {
    if handle.is_null() { return -1; }
    let res = std::panic::catch_unwind(AssertUnwindSafe(|| {
        let ctx = &*(handle as *const SolverCtx);
        if n_rows == 0 { return 0; }
        let rs = slice::from_raw_parts(rows, n_rows);
        let dst = slice::from_raw_parts_mut(out_spg, n_rows * 136);
        for (i, &g) in rs.iter().enumerate() {
            let gu = g as usize;
            dst[i * 136..(i + 1) * 136].copy_from_slice(&ctx.spg[gu * 136..(gu + 1) * 136]);
        }
        0
    }));
    res.unwrap_or(-1)
}

#[no_mangle]
pub unsafe extern "C" fn bm_solver_copy_bp_cnt_ns_sn(
    handle: *mut c_void,
    out_cnt: *mut i64,
    out_bp: *mut f64,
    out_ns: *mut f64,
    out_sn: *mut f64,
) -> i32 {
    if handle.is_null() { return -1; }
    let res = std::panic::catch_unwind(AssertUnwindSafe(|| {
        let ctx = &*(handle as *const SolverCtx);
        let g = ctx.g_cap;
        if !out_cnt.is_null() { slice::from_raw_parts_mut(out_cnt, g).copy_from_slice(&ctx.cnt); }
        if !out_bp.is_null() { slice::from_raw_parts_mut(out_bp, g).copy_from_slice(&ctx.bp); }
        if !out_ns.is_null() { slice::from_raw_parts_mut(out_ns, g).copy_from_slice(&ctx.ns); }
        if !out_sn.is_null() { slice::from_raw_parts_mut(out_sn, g).copy_from_slice(&ctx.sn); }
        0
    }));
    res.unwrap_or(-1)
}


pub struct MergeCandsOut {
    pub pa: Vec<i64>,
    pub pb: Vec<i64>,
    pub gain: Vec<f64>,
    pub gain_b: Vec<f64>,
    pub openv: Vec<f64>,
    pub nknn: usize,
}

#[no_mangle]
pub unsafe extern "C" fn bm_solver_merge_cands_create(
    handle: *mut c_void,
    use_knn: i32,
    out_n: *mut usize,
    out_nknn: *mut usize,
) -> *mut c_void {
    if handle.is_null() { return std::ptr::null_mut(); }
    let res = std::panic::catch_unwind(AssertUnwindSafe(|| {
        let ctx = &*(handle as *const SolverCtx);
        let (mut pa, mut pb, mut gain, mut gain_b, openv, uk) = ctx.graph_merge_cands_par();
        let mut nknn = 0usize;
        if use_knn != 0 {
            let (ka, kb) = ctx.knn_candidates_par(&uk);
            nknn = ka.len();
            if nknn > 0 {
                pa.extend_from_slice(&ka);
                pb.extend_from_slice(&kb);
                gain.resize(gain.len() + nknn, 0.0);
                gain_b.resize(gain_b.len() + nknn, 0.0);
            }
        }
        // Filter CNT > 0
        let mut w = 0usize;
        for r in 0..pa.len() {
            if ctx.cnt[pa[r] as usize] > 0 && ctx.cnt[pb[r] as usize] > 0 {
                pa[w] = pa[r]; pb[w] = pb[r]; gain[w] = gain[r]; gain_b[w] = gain_b[r];
                w += 1;
            }
        }
        pa.truncate(w); pb.truncate(w); gain.truncate(w); gain_b.truncate(w);
        if !out_n.is_null() { *out_n = w; }
        if !out_nknn.is_null() { *out_nknn = nknn; }
        Box::into_raw(Box::new(MergeCandsOut { pa, pb, gain, gain_b, openv, nknn })) as *mut c_void
    }));
    res.unwrap_or(std::ptr::null_mut())
}

#[no_mangle]
pub unsafe extern "C" fn bm_merge_cands_copy(
    mc: *mut c_void,
    out_pa: *mut i64,
    out_pb: *mut i64,
    out_gain: *mut f64,
    out_gain_b: *mut f64,
    out_openv: *mut f64,
) -> i32 {
    if mc.is_null() { return -1; }
    let m = &*(mc as *const MergeCandsOut);
    let n = m.pa.len();
    if n > 0 {
        slice::from_raw_parts_mut(out_pa, n).copy_from_slice(&m.pa);
        slice::from_raw_parts_mut(out_pb, n).copy_from_slice(&m.pb);
        slice::from_raw_parts_mut(out_gain, n).copy_from_slice(&m.gain);
        slice::from_raw_parts_mut(out_gain_b, n).copy_from_slice(&m.gain_b);
    }
    if !out_openv.is_null() {
        slice::from_raw_parts_mut(out_openv, m.openv.len()).copy_from_slice(&m.openv);
    }
    0
}

#[no_mangle]
pub unsafe extern "C" fn bm_merge_cands_free(mc: *mut c_void) {
    if !mc.is_null() {
        drop(Box::from_raw(mc as *mut MergeCandsOut));
    }
}

#[cfg(test)]
mod tests {
    use super::solver::{nb2_dev, scg_pot, smin2, vh};
    use super::tnf::{prepare_sp_u_par, tnf_gc_counts_par, CANON_TNF};

    #[test]
    fn test_canon_tnf_count_is_136() {
        let max_id = *CANON_TNF.iter().max().unwrap();
        assert_eq!(max_id, 135);
    }

    #[test]
    fn test_tnf_gc_exact() {
        let seq = b"ACGTACGTNNAAAA";
        let off = [0i64, 8, 14];
        let mut tnf = vec![0u32; 2 * 136];
        let mut gc = vec![0.0f32; 2];
        let mut acgt = vec![0u32; 2];
        tnf_gc_counts_par(seq, &off, &mut tnf, &mut gc, &mut acgt, 2);
        assert_eq!(acgt, vec![8, 4]);
        assert!((gc[0] - 0.5).abs() < 1e-6);
        assert!((gc[1] - 0.0).abs() < 1e-6);
        assert_eq!(tnf[0..136].iter().sum::<u32>(), 5); // 8 - 3 = 5 4-mers
        assert_eq!(tnf[136..272].iter().sum::<u32>(), 1); // AAAA
        let mut tn = vec![0.0f64; 2];
        let mut pg = [0.0f64; 136];
        let mut sp = vec![0.0f32; 2 * 136];
        prepare_sp_u_par(&tnf, 2, 13.6, &mut tn, &mut pg, &mut sp, 2);
        assert!((tn[0] - 5.0).abs() < 1e-12);
        let norm2: f64 = sp[0..136].iter().map(|&v| (v as f64) * (v as f64)).sum();
        assert!((norm2 - 1.0).abs() < 1e-5);
    }

    #[test]
    fn test_math_primitives() {
        assert_eq!(nb2_dev(10.0, 10.0, 20.0), 0.0);
        assert!(nb2_dev(0.0, 5.0, 10.0) > 0.0);
        assert!(smin2(10.0, 10.0) < 10.0);
        assert!((scg_pot(2.5, 7.0, 22.0) - (7.0 + 22.0 * 1.5)).abs() < 1e-12);
        assert!(vh(1000.0, 13.6, 42.0, 0.0008, 250000.0, 0.0002) > 0.0);
    }

    #[test]
    fn test_orf_cover_single_pass_exact() {
        fn ref_orf(seq: &[u8], min_codons: usize) -> usize {
            let n = seq.len();
            let min_nt = 3 * min_codons;
            let mut diff = vec![0i32; n + 1];
            let enc = |b: u8| match b {
                b'A' | b'a' => 0u8,
                b'C' | b'c' => 1,
                b'G' | b'g' => 2,
                b'T' | b't' => 3,
                _ => 4,
            };
            for strand in 0..2 {
                for fr in 0..3 {
                    let mut rs = fr;
                    let mut p = fr;
                    while p + 3 <= n {
                        let (a, b, c) = (enc(seq[p]), enc(seq[p + 1]), enc(seq[p + 2]));
                        let stop = if a == 4 || b == 4 || c == 4 {
                            true
                        } else if strand == 0 {
                            a == 3 && ((b == 0 && (c == 0 || c == 2)) || (b == 2 && c == 0))
                        } else {
                            c == 0 && ((b == 3 && (a == 3 || a == 1)) || (b == 1 && a == 3))
                        };
                        if stop {
                            if p - rs >= min_nt {
                                diff[rs] += 1;
                                diff[p] -= 1;
                            }
                            rs = p + 3;
                        }
                        p += 3;
                    }
                    if p - rs >= min_nt {
                        diff[rs] += 1;
                        diff[p] -= 1;
                    }
                }
            }
            let (mut tot, mut acc) = (0usize, 0i32);
            for i in 0..n {
                acc += diff[i];
                if acc > 0 { tot += 1; }
            }
            tot
        }
        let mut x: u64 = 0x1234_5678_9abc_def0;
        let alpha = b"ACGTACGTACGTN";
        for case in 0..120usize {
            let len = (case * 37) % 1200;
            let mut seq = Vec::with_capacity(len);
            for _ in 0..len {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                seq.push(alpha[(x as usize) % alpha.len()]);
            }
            for &mc in &[1usize, 3, 10, 30, 100] {
                assert_eq!(
                    crate::walks::orf_cover_ascii(&seq, mc),
                    ref_orf(&seq, mc),
                    "mismatch on case={case} len={len} mc={mc}"
                );
            }
        }
    }
}
