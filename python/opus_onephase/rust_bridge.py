"""Zero-dependency ctypes + NumPy C-ABI bridge to the native Rust `bm-onephase` hot-kernels.

Preserves 100% Python flexibility: if `libbm_onephase` is unavailable or `--backend python` is selected,
all callers seamlessly run the pure Python/Numba reference implementation.
"""
from __future__ import annotations

import ctypes as C
import hashlib
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

EXPECTED_ABI_VERSION = 7

_PTR_U8 = C.POINTER(C.c_uint8)
_PTR_I32 = C.POINTER(C.c_int32)
_PTR_U32 = C.POINTER(C.c_uint32)
_PTR_I64 = C.POINTER(C.c_int64)
_PTR_F32 = C.POINTER(C.c_float)
_PTR_F64 = C.POINTER(C.c_double)
_PTR_SZ = C.POINTER(C.c_size_t)
_PTR_VOIDP = C.POINTER(C.c_void_p)


class GraphMetaC(C.Structure):
    _fields_ = [
        ("k", C.c_int32),
        ("k_cigar", C.c_int32),
        ("s_count", C.c_int32),
        ("pe_is_pe95", C.c_int32),
        ("n", C.c_size_t),
        ("n_raw", C.c_size_t),
        ("seq_len", C.c_size_t),
        ("n_gfa", C.c_size_t),
        ("n_pe", C.c_size_t),
        ("n_bub", C.c_size_t),
        ("n_link_dropped", C.c_size_t),
        ("n_insert_med", C.c_size_t),
        ("n_mean_rl", C.c_size_t),
    ]


class SolverParamsC(C.Structure):
    _fields_ = [
        ("alpha", C.c_double),
        ("sys_depth", C.c_double),
        ("tnf_a0", C.c_double),
        ("h_c0", C.c_double),
        ("h_c1", C.c_double),
        ("h_liso", C.c_double),
        ("h_floor", C.c_double),
        ("h_between", C.c_double),
        ("h_k", C.c_double),
        ("h_island_cap", C.c_double),
        ("h_iso_cap", C.c_double),
        ("beta0", C.c_double),
        ("beta1", C.c_double),
        ("beta_max", C.c_double),
        ("depth_neff_cap", C.c_double),
        ("c2_pen", C.c_double),
        ("pair_pen", C.c_double),
        ("pair_through_tol", C.c_double),
        ("emb_c0", C.c_double),
        ("emb_c1", C.c_double),
        ("emb_between", C.c_double),
        ("emb_floor", C.c_double),
        ("emb_k", C.c_double),
        ("gamma1", C.c_double),
        ("gamma", C.c_double),
        ("scg_slack", C.c_double),
        ("kappa", C.c_double),
        ("knn_tau", C.c_double),
        ("max_genome_bp", C.c_double),
        ("max_genome_bp_euk", C.c_double),
        ("eta_fork", C.c_double),
        ("kfrac", C.c_double),
        ("min_merge_bp", C.c_double),
        ("cmp_min_host_bp", C.c_double),
        ("cmp_min_guest_bp", C.c_double),
        ("cmp_seq_max", C.c_double),
        ("cmp_host_max_dup", C.c_double),
        ("copy_min_host_bp", C.c_double),
        ("copy_max_guest_frac", C.c_double),
        ("copy_max_guest_bp", C.c_double),
        ("max_cand", C.c_int32),
        ("knn", C.c_int32),
        ("cmp_em_iters", C.c_int32),
        ("copy_max", C.c_int32),
        ("emb_active", C.c_int32),
        ("threads", C.c_int32),
        ("rank1_enabled", C.c_int32),
        ("s1_knn_seq_guard", C.c_int32),
    ]


class WalkTraceFlagsC(C.Structure):
    _fields_ = [
        ("min_pe", C.c_double),
        ("ratio", C.c_double),
        ("max_steps", C.c_int32),
        ("enable_superbubble", C.c_int32),
        ("enable_med_tip", C.c_int32),
        ("enable_repeat_budget", C.c_int32),
        ("enable_flow_prune", C.c_int32),
        ("flow_lo", C.c_double),
        ("flow_max_bp", C.c_int32),
        ("flow_zmax", C.c_double),
        ("enable_join", C.c_int32),
        ("enable_redundant_drop", C.c_int32),
        ("legacy_tips", C.c_int32),
        ("enable_cavity_cn", C.c_int32),
        ("cavity_margin", C.c_double),
        ("join_policy", C.c_int32),
        ("xnode_span", C.c_int32),          # c28 F3 / F5 / F6 (ABI v3)
        ("bridge_span", C.c_int32),
        ("skip_zero_depth", C.c_int32),
        ("xnode_full", C.c_int32),          # c38 full-graph X-nodes (ABI v4)
        ("bridge_total_links", C.c_int32),  # W2 short-insert sub-k bridge span (ABI v5)
        ("repeat_bubble_guard", C.c_int32), # W3 repeat-internal 1-SNP bubble guard (ABI v5)
    ]


class WalkStatsC(C.Structure):
    _fields_ = [
        ("cavity_cn_raised", C.c_int64),
        ("stop_circular", C.c_int64),
        ("stop_deadend_graph", C.c_int64),
        ("stop_budget_exhausted", C.c_int64),
        ("stop_no_inbin_nbr", C.c_int64),
        ("bypass_tip", C.c_int64),
        ("flow_prune", C.c_int64),
        ("stop_lowflow_spur", C.c_int64),
        ("pop_bubble", C.c_int64),
        ("pop_indel_bubble", C.c_int64),
        ("pop_superbubble", C.c_int64),
        ("bypass_med_tip", C.c_int64),
        ("stop_ambig_2", C.c_int64),
        ("stop_ambig_3", C.c_int64),
        ("stop_ambig_4", C.c_int64),
        ("drop_redundant_branch", C.c_int64),
        ("join_refused_unanchored", C.c_int64),
        ("join_unique_direct", C.c_int64),
        ("join_unique_path", C.c_int64),
        ("join_pe_direct", C.c_int64),
        ("join_pe_path", C.c_int64),
        ("join_span_direct", C.c_int64),
        ("join_span_path", C.c_int64),
        ("walks_before_join", C.c_int64),
        ("walks_after_join", C.c_int64),
        ("repeat_spanned", C.c_int64),
        ("stop_repeat_used", C.c_int64),
        ("repeat_forced", C.c_int64),
        ("stop_repeat_unspanned", C.c_int64),
        ("drop_repeat_copy", C.c_int64),
        ("join_forced", C.c_int64),
        ("skip_zero_depth", C.c_int64),     # c28 (ABI v3)
        ("xnodes", C.c_int64),
        ("stop_bridge_unspanned", C.c_int64),
        ("join_refused_bridge", C.c_int64),
        ("xnodes_full", C.c_int64),         # c38 (ABI v4)
        ("xnode_spanned", C.c_int64),
        ("stop_xnode_foreign", C.c_int64),
        ("stop_xnode_unspanned", C.c_int64),
    ]


_LIB_CHECKED = False
_LIB: Optional[C.CDLL] = None
_LIB_ERROR: Optional[Exception] = None
_LIB_PATH: Optional[Path] = None
_LIB_SHA256: str = "none"
_LIB_TNF_RS_SHA256: str = "none"
_LIB_LIB_RS_SHA256: str = "none"
_LIB_ALL_RS_SHA256: str = "none"
_WARNED_FALLBACK = False


def _find_lib_path() -> Optional[Path]:
    env = os.environ.get("BM_ONEPHASE_LIB")
    if env:
        p = Path(env)
        if p.is_file():
            return p
    ext = "dylib" if sys.platform == "darwin" else "so"
    crate = Path(__file__).resolve().parents[2] / "crates" / "bm-onephase" / "target"
    rel = crate / "release" / f"libbm_onephase.{ext}"
    if rel.is_file():
        return rel
    bundled = Path(__file__).resolve().parents[2] / "tools" / "bin" / f"libbm_onephase.{ext}"
    if bundled.is_file():
        return bundled
    if os.environ.get("BM_ONEPHASE_ALLOW_DEBUG") == "1":
        dbg = crate / "debug" / f"libbm_onephase.{ext}"
        if dbg.is_file():
            return dbg
    return None


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 16), b""):
            h.update(b)
    return h.hexdigest()


def _bind_signatures(lib: C.CDLL) -> None:
    lib.bm_onephase_abi_version.argtypes = []
    lib.bm_onephase_abi_version.restype = C.c_int32
    if hasattr(lib, "bm_onephase_tnf_rs_sha256"):
        lib.bm_onephase_tnf_rs_sha256.argtypes = []
        lib.bm_onephase_tnf_rs_sha256.restype = C.c_char_p
    if hasattr(lib, "bm_onephase_lib_rs_sha256"):
        lib.bm_onephase_lib_rs_sha256.argtypes = []
        lib.bm_onephase_lib_rs_sha256.restype = C.c_char_p
    if hasattr(lib, "bm_onephase_all_rs_sha256"):
        lib.bm_onephase_all_rs_sha256.argtypes = []
        lib.bm_onephase_all_rs_sha256.restype = C.c_char_p

    # 1. TNF / GC / sp_u
    lib.bm_tnf_gc_counts.argtypes = [_PTR_U8, C.c_size_t, _PTR_I64, C.c_size_t, _PTR_U32, _PTR_F32, _PTR_U32, C.c_int32]
    lib.bm_tnf_gc_counts.restype = C.c_int32

    lib.bm_window_tnf.argtypes = [_PTR_U8, C.c_size_t, _PTR_I64, _PTR_I64, C.c_size_t, _PTR_F64]
    lib.bm_window_tnf.restype = C.c_int32

    lib.bm_prepare_sp_u.argtypes = [_PTR_U32, C.c_size_t, C.c_double, _PTR_F64, _PTR_F64, _PTR_F32, C.c_int32]
    lib.bm_prepare_sp_u.restype = C.c_int32

    # 2. Graph & bridges
    lib.bm_graph_load_dir.argtypes = [_PTR_U8, C.c_size_t, C.c_int32, _PTR_VOIDP]
    lib.bm_graph_load_dir.restype = C.c_int32

    lib.bm_graph_meta.argtypes = [C.c_void_p, C.POINTER(GraphMetaC)]
    lib.bm_graph_meta.restype = C.c_int32

    lib.bm_graph_copy_arrays.argtypes = [
        C.c_void_p,
        _PTR_I64, _PTR_I32, _PTR_I64, _PTR_U8,
        _PTR_F32, _PTR_F32, _PTR_F32, _PTR_F32,
        _PTR_I64, _PTR_I64,
        _PTR_I64, _PTR_I64, _PTR_F32,
        _PTR_I64, _PTR_I64, _PTR_I64, _PTR_I64, _PTR_F32, _PTR_U8,
        _PTR_F64, _PTR_F64,
    ]
    lib.bm_graph_copy_arrays.restype = C.c_int32

    lib.bm_graph_free.argtypes = [C.c_void_p]
    lib.bm_graph_free.restype = None

    lib.bm_find_tip_overlaps.argtypes = [
        _PTR_U8, C.c_size_t, _PTR_I64, _PTR_I32, C.c_size_t,
        _PTR_I64, C.c_size_t,
        C.c_size_t, C.c_size_t, C.c_size_t, C.c_int32, _PTR_VOIDP,
    ]
    lib.bm_find_tip_overlaps.restype = C.c_int32

    lib.bm_tip_overlaps_lens.argtypes = [C.c_void_p, _PTR_SZ, _PTR_SZ, _PTR_SZ]
    lib.bm_tip_overlaps_lens.restype = C.c_int32

    lib.bm_tip_overlaps_copy.argtypes = [C.c_void_p, _PTR_I64, _PTR_I64, _PTR_I32, _PTR_I32, _PTR_U8]
    lib.bm_tip_overlaps_copy.restype = C.c_int32

    lib.bm_tip_overlaps_free.argtypes = [C.c_void_p]
    lib.bm_tip_overlaps_free.restype = None

    lib.bm_tip_complexities.argtypes = [_PTR_U8, C.c_size_t, C.c_size_t, _PTR_I64, _PTR_I64, C.c_size_t, _PTR_F64]
    lib.bm_tip_complexities.restype = C.c_int32

    # 3. Persistent solver
    lib.bm_solver_create.argtypes = [
        C.c_size_t, C.c_size_t, C.c_size_t, C.c_size_t,
        C.POINTER(SolverParamsC),
        _PTR_F64, _PTR_F64, _PTR_F64, _PTR_F64,
        _PTR_U32, _PTR_F64, _PTR_F32, _PTR_F64, _PTR_F64, _PTR_F64, _PTR_U8,
        _PTR_I64, _PTR_I64, _PTR_F64, C.c_size_t,
        _PTR_I64, _PTR_I64, _PTR_F64, C.c_size_t,
        _PTR_U8, _PTR_U8,
        _PTR_F32, _PTR_F64,
        _PTR_VOIDP,
    ]
    lib.bm_solver_create.restype = C.c_int32

    lib.bm_solver_free.argtypes = [C.c_void_p]
    lib.bm_solver_free.restype = None

    lib.bm_solver_set_adj_final.argtypes = [C.c_void_p, _PTR_I64, _PTR_I64, _PTR_F64, C.c_size_t]
    lib.bm_solver_set_adj_final.restype = C.c_int32

    lib.bm_solver_use_adj_final.argtypes = [C.c_void_p, C.c_int32]
    lib.bm_solver_use_adj_final.restype = C.c_int32

    lib.bm_solver_set_merge_dup_veto.argtypes = [C.c_void_p, C.c_double]
    lib.bm_solver_set_merge_dup_veto.restype = C.c_int32

    lib.bm_solver_merge_veto_count.argtypes = [C.c_void_p, C.POINTER(C.c_int64)]
    lib.bm_solver_merge_veto_count.restype = C.c_int32

    lib.bm_solver_set_fork_bubbles.argtypes = [C.c_void_p, _PTR_I64, _PTR_I64, C.c_size_t]
    lib.bm_solver_set_fork_bubbles.restype = C.c_int32

    lib.bm_solver_sync_z_from_py.argtypes = [C.c_void_p, _PTR_I64, _PTR_I64, C.c_int32]
    lib.bm_solver_sync_z_from_py.restype = C.c_int32

    lib.bm_solver_recompute_stats.argtypes = [C.c_void_p]
    lib.bm_solver_recompute_stats.restype = C.c_int32

    lib.bm_solver_active_fine_nodes.argtypes = [C.c_void_p, _PTR_I64, _PTR_SZ]
    lib.bm_solver_active_fine_nodes.restype = C.c_int32

    lib.bm_solver_snapshot_z.argtypes = [C.c_void_p]
    lib.bm_solver_snapshot_z.restype = C.c_int32

    lib.bm_solver_active_fine_nodes_flm.argtypes = [C.c_void_p, _PTR_I64, _PTR_SZ]
    lib.bm_solver_active_fine_nodes_flm.restype = C.c_int32

    lib.bm_merge_depth_cost_batch.argtypes = [
        _PTR_I64, _PTR_I64, C.c_size_t,
        _PTR_F64, _PTR_F64, _PTR_F64, _PTR_F64, C.c_size_t, C.c_size_t,
        _PTR_F64, C.c_double, C.c_double, C.c_double,
        _PTR_F64, C.c_int32, _PTR_F64, _PTR_F64,
    ]
    lib.bm_merge_depth_cost_batch.restype = C.c_int32

    lib.bm_solver_free_ids_init.argtypes = [C.c_void_p, _PTR_I64, _PTR_I64]
    lib.bm_solver_free_ids_init.restype = C.c_int32

    lib.bm_solver_fine_sweep.argtypes = [
        C.c_void_p, _PTR_I64, C.c_size_t, _PTR_I64, C.c_size_t, _PTR_I64,
        C.c_int32, C.c_double, C.c_size_t, _PTR_I64, _PTR_F64,
    ]
    lib.bm_solver_fine_sweep.restype = C.c_int32

    lib.bm_solver_merge_round.argtypes = [C.c_void_p, C.c_int32, _PTR_I64, _PTR_F64, _PTR_SZ, _PTR_SZ]
    lib.bm_solver_merge_round.restype = C.c_int32

    lib.bm_solver_completion_round.argtypes = [C.c_void_p, _PTR_I64, _PTR_F64, _PTR_SZ, _PTR_SZ]
    lib.bm_solver_completion_round.restype = C.c_int32

    lib.bm_solver_copy_absorb_round.argtypes = [C.c_void_p, _PTR_I64]
    lib.bm_solver_copy_absorb_round.restype = C.c_int32

    lib.bm_solver_copy_z.argtypes = [C.c_void_p, _PTR_I64, _PTR_I64]
    lib.bm_solver_copy_z.restype = C.c_int32

    lib.bm_solver_copy_summary.argtypes = [C.c_void_p, _PTR_I64, _PTR_F64, _PTR_F64, _PTR_F64, _PTR_F64, _PTR_F64]
    lib.bm_solver_copy_summary.restype = C.c_int32

    lib.bm_solver_active_count.argtypes = [C.c_void_p, C.c_double, _PTR_SZ, _PTR_SZ]
    lib.bm_solver_active_count.restype = C.c_int32

    lib.bm_mix_depth_gain.argtypes = [_PTR_F64, _PTR_F64, _PTR_U8, C.c_size_t, C.c_size_t, C.c_double, C.c_int32]
    lib.bm_mix_depth_gain.restype = C.c_double

    # 4. Walks & ORF
    lib.bm_trace_walks_batch.argtypes = [
        C.c_size_t, C.c_int32,
        _PTR_I32, _PTR_I64, _PTR_I64, C.c_size_t,
        _PTR_I64, _PTR_I64, _PTR_F64, C.c_size_t,
        _PTR_I64, _PTR_I64, _PTR_F64, C.c_size_t,
        _PTR_F64, _PTR_F64, C.c_double, C.c_int32,
        _PTR_I64, _PTR_F64, C.c_size_t,
        _PTR_I64, _PTR_I64, _PTR_I64, _PTR_F64, C.c_size_t,
        _PTR_I64, C.c_size_t, _PTR_I64, _PTR_I64, _PTR_F64, C.c_int32,
        C.POINTER(WalkTraceFlagsC), C.c_int32, _PTR_VOIDP,
    ]
    lib.bm_trace_walks_batch.restype = C.c_int32

    lib.bm_walks_out_lens.argtypes = [C.c_void_p, _PTR_SZ, _PTR_SZ, _PTR_SZ]
    lib.bm_walks_out_lens.restype = C.c_int32

    lib.bm_walks_out_copy.argtypes = [C.c_void_p, _PTR_I64, _PTR_I64, _PTR_I64, _PTR_U8]
    lib.bm_walks_out_copy.restype = C.c_int32

    lib.bm_walks_out_stats.argtypes = [C.c_void_p, C.POINTER(WalkStatsC)]
    lib.bm_walks_out_stats.restype = C.c_int32

    lib.bm_walks_out_free.argtypes = [C.c_void_p]
    lib.bm_walks_out_free.restype = None

    lib.bm_orf_cover_batch.argtypes = [_PTR_U8, C.c_size_t, _PTR_I64, C.c_size_t, C.c_size_t, _PTR_I64, C.c_int32]
    lib.bm_orf_cover_batch.restype = C.c_int32


    if hasattr(lib, "bm_solver_bucket_merge_round"):
        lib.bm_solver_bucket_sync_singletons.argtypes = [C.c_void_p]
        lib.bm_solver_bucket_sync_singletons.restype = C.c_int32
        lib.bm_solver_bucket_remove.argtypes = [C.c_void_p, C.c_int64]
        lib.bm_solver_bucket_remove.restype = C.c_int32
        lib.bm_solver_bucket_set.argtypes = [
            C.c_void_p, C.c_int64, C.c_size_t,
            _PTR_F64, _PTR_F64, _PTR_F32,
            _PTR_F64, _PTR_F64, _PTR_F32,
            _PTR_F64, _PTR_F64, _PTR_F64, _PTR_F64, _PTR_F64,
        ]
        lib.bm_solver_bucket_set.restype = C.c_int32
        lib.bm_solver_bucket_get_k.argtypes = [C.c_void_p, C.c_int64]
        lib.bm_solver_bucket_get_k.restype = C.c_int64
        lib.bm_solver_bucket_copy.argtypes = [
            C.c_void_p, C.c_int64,
            _PTR_F64, _PTR_F64, _PTR_F32,
            _PTR_F64, _PTR_F64, _PTR_F32,
            _PTR_F64, _PTR_F64, _PTR_F64, _PTR_F64, _PTR_F64,
        ]
        lib.bm_solver_bucket_copy.restype = C.c_int32
        lib.bm_solver_bucket_core_mask.argtypes = [C.c_void_p, C.c_double, C.c_int32, C.c_double, _PTR_U8]
        lib.bm_solver_bucket_core_mask.restype = C.c_int32
        lib.bm_solver_bucket_merge_round.argtypes = [
            C.c_void_p, C.POINTER(BucketParamsC), _PTR_U8, _PTR_I64,
            C.c_double, C.c_int32, C.c_int32, _PTR_I64, _PTR_F64, _PTR_I64,
        ]
        lib.bm_solver_bucket_merge_round.restype = C.c_int32
        lib.bm_solver_bucket_late_attach.argtypes = [
            C.c_void_p, C.POINTER(BucketParamsC), C.c_double, C.c_double, _PTR_I64,
        ]
        lib.bm_solver_bucket_late_attach.restype = C.c_int32
        lib.bm_solver_inbin_linear_atoms.argtypes = [
            C.c_void_p, _PTR_I64, C.c_size_t, _PTR_I64, _PTR_I64, _PTR_SZ,
        ]
        lib.bm_solver_inbin_linear_atoms.restype = C.c_int32
        lib.bm_solver_copy_spg_rows.argtypes = [C.c_void_p, _PTR_I64, C.c_size_t, _PTR_F32]
        lib.bm_solver_copy_spg_rows.restype = C.c_int32
        lib.bm_solver_copy_bp_cnt_ns_sn.argtypes = [C.c_void_p, _PTR_I64, _PTR_F64, _PTR_F64, _PTR_F64]
        lib.bm_solver_copy_bp_cnt_ns_sn.restype = C.c_int32
        lib.bm_solver_merge_cands_create.argtypes = [C.c_void_p, C.c_int32, _PTR_SZ, _PTR_SZ]
        lib.bm_solver_merge_cands_create.restype = C.c_void_p
        lib.bm_merge_cands_copy.argtypes = [C.c_void_p, _PTR_I64, _PTR_I64, _PTR_F64, _PTR_F64, _PTR_F64]
        lib.bm_merge_cands_copy.restype = C.c_int32
        lib.bm_merge_cands_free.argtypes = [C.c_void_p]
        lib.bm_merge_cands_free.restype = None

def _sha256_all_rs(src_dir: Path) -> str:
    h = hashlib.sha256()
    for rs in sorted(src_dir.glob("*.rs"), key=lambda x: x.name):
        if rs.is_file():
            h.update(rs.name.encode("utf-8"))
            h.update(b"\0")
            h.update(rs.read_bytes())
            h.update(b"\0")
    return h.hexdigest()


def _check_dylib_freshness(p: Path, tnf_sha: str, lib_sha: str, all_sha: Optional[str] = None) -> None:
    """Fail closed when a compiled libbm_onephase binary is stale relative to on-disk Rust sources
    using pure content SHA-256 across src/*.rs (immune to git checkout/worktree/cp mtime drift;
    bypassable only via BM_ONEPHASE_ALLOW_STALE=1)."""
    if os.environ.get("BM_ONEPHASE_ALLOW_STALE") == "1":
        return
    src_dir = Path(__file__).resolve().parents[2] / "crates" / "bm-onephase" / "src"
    if not src_dir.is_dir():
        return
    tnf_p, lib_p = src_dir / "tnf.rs", src_dir / "lib.rs"
    if tnf_p.is_file():
        want_tnf = _sha256_file(tnf_p)
        if tnf_sha != want_tnf:
            raise RuntimeError(
                f"stale libbm_onephase ({p}): embedded tnf.rs SHA {tnf_sha[:12]} != disk {want_tnf[:12]}; "
                "rebuild with `cargo build --release` or set BM_ONEPHASE_ALLOW_STALE=1"
            )
    if lib_p.is_file():
        want_lib = _sha256_file(lib_p)
        if lib_sha != want_lib:
            raise RuntimeError(
                f"stale libbm_onephase ({p}): embedded lib.rs SHA {lib_sha[:12]} != disk {want_lib[:12]}; "
                "rebuild with `cargo build --release` or set BM_ONEPHASE_ALLOW_STALE=1"
            )
    if all_sha is not None:
        want_all = _sha256_all_rs(src_dir)
        if all_sha != want_all:
            raise RuntimeError(
                f"stale libbm_onephase ({p}): embedded all-src/*.rs SHA {all_sha[:12]} != disk {want_all[:12]}; "
                "rebuild with `cargo build --release` or set BM_ONEPHASE_ALLOW_STALE=1"
            )


def _get_lib(strict: bool = False) -> Optional[C.CDLL]:
    global _LIB_CHECKED, _LIB, _LIB_ERROR, _LIB_PATH, _LIB_SHA256, _LIB_TNF_RS_SHA256, _LIB_LIB_RS_SHA256, _LIB_ALL_RS_SHA256
    if not _LIB_CHECKED:
        _LIB_CHECKED = True
        _LIB_ERROR = None
        p = _find_lib_path()
        if p is None:
            _LIB_ERROR = RuntimeError(
                "libbm_onephase shared library not found; build with "
                "`cargo build --release --manifest-path crates/bm-onephase/Cargo.toml` "
                "or set BM_ONEPHASE_LIB"
            )
        else:
            try:
                lib = C.CDLL(str(p))
                _bind_signatures(lib)
                ver = int(lib.bm_onephase_abi_version())
                if ver != EXPECTED_ABI_VERSION:
                    raise RuntimeError(f"bm-onephase ABI mismatch: got {ver}, want {EXPECTED_ABI_VERSION}")
                tnf_sha = (
                    lib.bm_onephase_tnf_rs_sha256().decode("ascii")
                    if hasattr(lib, "bm_onephase_tnf_rs_sha256") else "missing"
                )
                lib_sha = (
                    lib.bm_onephase_lib_rs_sha256().decode("ascii")
                    if hasattr(lib, "bm_onephase_lib_rs_sha256") else "missing"
                )
                all_sha = (
                    lib.bm_onephase_all_rs_sha256().decode("ascii")
                    if hasattr(lib, "bm_onephase_all_rs_sha256") else "missing"
                )
                _check_dylib_freshness(p, tnf_sha, lib_sha, all_sha)
                _LIB = lib
                _LIB_PATH = p
                _LIB_SHA256 = _sha256_file(p)
                _LIB_TNF_RS_SHA256 = tnf_sha
                _LIB_LIB_RS_SHA256 = lib_sha
                _LIB_ALL_RS_SHA256 = all_sha
            except Exception as exc:
                _LIB_ERROR = exc
                if not strict:
                    print(f"[rust_bridge] WARNING: failed to load {p}: {exc}", flush=True)
                _LIB = None
                _LIB_PATH = None
                _LIB_SHA256 = "none"
                _LIB_TNF_RS_SHA256 = "none"
                _LIB_LIB_RS_SHA256 = "none"
                _LIB_ALL_RS_SHA256 = "none"
    if strict and _LIB is None:
        if _LIB_ERROR is not None:
            raise _LIB_ERROR
        raise RuntimeError("libbm_onephase could not be loaded")
    return _LIB


def has_rust_backend() -> bool:
    return _get_lib() is not None


def lib_path() -> Optional[Path]:
    _get_lib()
    return _LIB_PATH


def lib_sha256() -> str:
    _get_lib()
    return _LIB_SHA256


def lib_tnf_rs_sha256() -> str:
    _get_lib()
    return _LIB_TNF_RS_SHA256


def lib_lib_rs_sha256() -> str:
    _get_lib()
    return _LIB_LIB_RS_SHA256


def lib_all_rs_sha256() -> str:
    _get_lib()
    return _LIB_ALL_RS_SHA256


def default_backend() -> str:
    return os.environ.get("BM_ONEPHASE_BACKEND", "rust")


def use_rust(backend: Optional[str] = None) -> bool:
    global _WARNED_FALLBACK
    b = default_backend() if backend is None else str(backend)
    if b == "python":
        return False
    if b not in ("rust", "auto"):
        raise ValueError(f"unknown backend {b!r} (expected 'rust', 'auto', or 'python')")
    if b == "rust" and os.environ.get("BM_ONEPHASE_ALLOW_PYTHON_FALLBACK") != "1":
        _get_lib(strict=True)
        return True
    if has_rust_backend():
        return True
    if os.environ.get("BM_ONEPHASE_REQUIRE_RUST") == "1":
        _get_lib(strict=True)
    if not _WARNED_FALLBACK:
        _WARNED_FALLBACK = True
        print("[rust_bridge] WARNING: libbm_onephase unavailable; falling back to Python backend", flush=True)
    return False


def _ptr(arr: np.ndarray, ctype):
    if arr.size == 0:
        return C.POINTER(ctype)()
    return arr.ctypes.data_as(C.POINTER(ctype))


def _check_rc(rc: int, fn_name: str) -> None:
    if rc != 0:
        raise RuntimeError(f"bm-onephase::{fn_name} failed with code {rc}")


# ----------------------------------------------------------------------------------------------
# 1. TNF / GC / sp_u wrappers
# ----------------------------------------------------------------------------------------------
def rust_tnf_gc_counts(seq_buf: np.ndarray, seq_off: np.ndarray, n: int,
                       threads: int = 0) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    lib = _get_lib()
    if lib is None:
        raise RuntimeError("libbm_onephase not loaded")
    sb = np.ascontiguousarray(seq_buf, dtype=np.uint8)
    so = np.ascontiguousarray(seq_off, dtype=np.int64)
    tnf = np.empty((n, 136), dtype=np.uint32)
    gc = np.empty(n, dtype=np.float32)
    acgt = np.empty(n, dtype=np.uint32)
    rc = lib.bm_tnf_gc_counts(
        _ptr(sb, C.c_uint8), sb.size, _ptr(so, C.c_int64), n,
        _ptr(tnf, C.c_uint32), _ptr(gc, C.c_float), _ptr(acgt, C.c_uint32), int(threads),
    )
    _check_rc(rc, "bm_tnf_gc_counts")
    return tnf, gc, acgt


def rust_window_tnf(seq_buf: np.ndarray, starts: np.ndarray, ends: np.ndarray) -> np.ndarray:
    lib = _get_lib()
    if lib is None:
        raise RuntimeError("libbm_onephase not loaded")
    sb = np.ascontiguousarray(seq_buf, dtype=np.uint8)
    st = np.ascontiguousarray(starts, dtype=np.int64)
    en = np.ascontiguousarray(ends, dtype=np.int64)
    nw = int(st.shape[0])
    out = np.empty((nw, 136), dtype=np.float64)
    rc = lib.bm_window_tnf(_ptr(sb, C.c_uint8), sb.size, _ptr(st, C.c_int64), _ptr(en, C.c_int64), nw, _ptr(out, C.c_double))
    _check_rc(rc, "bm_window_tnf")
    return out


def rust_prepare_sp_u(tnf_u32: np.ndarray, a0: float, threads: int = 0) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    lib = _get_lib()
    if lib is None:
        raise RuntimeError("libbm_onephase not loaded")
    t32 = np.ascontiguousarray(tnf_u32, dtype=np.uint32)
    n = int(t32.shape[0])
    tnf_n = np.empty(n, dtype=np.float64)
    pglob = np.empty(136, dtype=np.float64)
    sp_u = np.empty((n, 136), dtype=np.float32)
    rc = lib.bm_prepare_sp_u(
        _ptr(t32, C.c_uint32), n, float(a0),
        _ptr(tnf_n, C.c_double), _ptr(pglob, C.c_double), _ptr(sp_u, C.c_float), int(threads),
    )
    _check_rc(rc, "bm_prepare_sp_u")
    return tnf_n, pglob, sp_u


# ----------------------------------------------------------------------------------------------
# 2. Graph loader & Bridge overlap wrappers
# ----------------------------------------------------------------------------------------------
def rust_load_graph_dir(gdir: Path | str, active_min_len: int = 0) -> dict:
    lib = _get_lib()
    if lib is None:
        raise RuntimeError("libbm_onephase not loaded")
    pb = str(gdir).encode("utf-8")
    pbuf = np.frombuffer(pb, dtype=np.uint8)
    handle = C.c_void_p()
    rc = lib.bm_graph_load_dir(_ptr(pbuf, C.c_uint8), len(pb), int(active_min_len), C.byref(handle))
    _check_rc(rc, "bm_graph_load_dir")
    try:
        meta = GraphMetaC()
        _check_rc(lib.bm_graph_meta(handle, C.byref(meta)), "bm_graph_meta")
        n, S = int(meta.n), int(meta.s_count)
        uid = np.empty(n, dtype=np.int64)
        length = np.empty(n, dtype=np.int32)
        seq_off = np.empty(n + 1, dtype=np.int64)
        seq_buf = np.empty(int(meta.seq_len), dtype=np.uint8)
        y = np.empty((n, S), dtype=np.float32)
        E = np.empty((n, S), dtype=np.float32)
        kmer_cov = np.empty(n, dtype=np.float32)
        reads = np.empty((n, S), dtype=np.float32)
        gfa_a = np.empty(int(meta.n_gfa), dtype=np.int64)
        gfa_b = np.empty(int(meta.n_gfa), dtype=np.int64)
        pe_a = np.empty(int(meta.n_pe), dtype=np.int64)
        pe_b = np.empty(int(meta.n_pe), dtype=np.int64)
        pe_w = np.empty((int(meta.n_pe), S), dtype=np.float32)
        nb = int(meta.n_bub)
        bub_left = np.empty(nb, dtype=np.int64)
        bub_right = np.empty(nb, dtype=np.int64)
        bub_v1 = np.empty(nb, dtype=np.int64)
        bub_v2 = np.empty(nb, dtype=np.int64)
        bub_gnb = np.empty(nb, dtype=np.float32)
        bub_class_b = np.empty((nb, 16), dtype=np.uint8)
        insert_med = np.empty(int(meta.n_insert_med), dtype=np.float64)
        mean_rl = np.empty(int(meta.n_mean_rl), dtype=np.float64)
        rc = lib.bm_graph_copy_arrays(
            handle,
            _ptr(uid, C.c_int64), _ptr(length, C.c_int32), _ptr(seq_off, C.c_int64), _ptr(seq_buf, C.c_uint8),
            _ptr(y, C.c_float), _ptr(E, C.c_float), _ptr(kmer_cov, C.c_float), _ptr(reads, C.c_float),
            _ptr(gfa_a, C.c_int64), _ptr(gfa_b, C.c_int64),
            _ptr(pe_a, C.c_int64), _ptr(pe_b, C.c_int64), _ptr(pe_w, C.c_float),
            _ptr(bub_left, C.c_int64), _ptr(bub_right, C.c_int64), _ptr(bub_v1, C.c_int64),
            _ptr(bub_v2, C.c_int64), _ptr(bub_gnb, C.c_float), _ptr(bub_class_b, C.c_uint8),
            _ptr(insert_med, C.c_double), _ptr(mean_rl, C.c_double),
        )
        _check_rc(rc, "bm_graph_copy_arrays")
    finally:
        lib.bm_graph_free(handle)

    if nb > 0:
        bub_class = bub_class_b.view("S16").ravel().astype("<U16")
    else:
        bub_class = np.zeros(0, dtype="<U16")
    return {
        "k": int(meta.k),
        "k_cigar": None if int(meta.k_cigar) == 0 else int(meta.k_cigar),
        "S": S,
        "n": n,
        "n_raw": int(meta.n_raw),
        "pe_kind": "pe95" if int(meta.pe_is_pe95) != 0 else "total_links",
        "n_link_dropped": int(meta.n_link_dropped),
        "insert_med": insert_med.tolist(),
        "mean_rl": mean_rl.tolist(),
        "uid": uid,
        "length": length,
        "seq_off": seq_off,
        "seq_buf": seq_buf,
        "y": y,
        "E": E,
        "kmer_cov": kmer_cov,
        "reads": reads,
        "gfa_a": gfa_a,
        "gfa_b": gfa_b,
        "pe_a": pe_a,
        "pe_b": pe_b,
        "pe_w": pe_w,
        "bub_left": bub_left,
        "bub_right": bub_right,
        "bub_v1": bub_v1,
        "bub_v2": bub_v2,
        "bub_gnb": bub_gnb,
        "bub_class": bub_class,
    }


def rust_find_tip_overlaps(g, ends: np.ndarray, ov_min: int, ov_max: int, max_mult: int,
                           threads: int = 0):
    lib = _get_lib()
    if lib is None:
        raise RuntimeError("libbm_onephase not loaded")
    sb = np.ascontiguousarray(g.seq_buf, dtype=np.uint8)
    so = np.ascontiguousarray(g.seq_off, dtype=np.int64)
    ln = np.ascontiguousarray(g.length, dtype=np.int32)
    en = np.ascontiguousarray(ends, dtype=np.int64)
    m = int(en.shape[0])
    handle = C.c_void_p()
    rc = lib.bm_find_tip_overlaps(
        _ptr(sb, C.c_uint8), sb.size, _ptr(so, C.c_int64), _ptr(ln, C.c_int32), int(g.n),
        _ptr(en, C.c_int64), m, int(ov_min), int(ov_max), int(max_mult), int(threads),
        C.byref(handle),
    )
    _check_rc(rc, "bm_find_tip_overlaps")
    try:
        n_pairs = C.c_size_t()
        m_out = C.c_size_t()
        t_len = C.c_size_t()
        _check_rc(lib.bm_tip_overlaps_lens(handle, C.byref(n_pairs), C.byref(m_out), C.byref(t_len)),
                  "bm_tip_overlaps_lens")
        npairs = int(n_pairs.value)
        mx = np.empty(npairs, dtype=np.int64)
        my = np.empty(npairs, dtype=np.int64)
        mov = np.empty(npairs, dtype=np.int32)
        flood = np.empty(int(m_out.value), dtype=np.int32)
        tip_t = np.empty((m, int(ov_max)), dtype=np.uint8)
        rc = lib.bm_tip_overlaps_copy(
            handle,
            _ptr(mx, C.c_int64), _ptr(my, C.c_int64), _ptr(mov, C.c_int32),
            _ptr(flood, C.c_int32), _ptr(tip_t, C.c_uint8),
        )
        _check_rc(rc, "bm_tip_overlaps_copy")
    finally:
        lib.bm_tip_overlaps_free(handle)
    return mx, my, mov, flood, tip_t


def rust_tip_complexities(tip_t: np.ndarray, xs: np.ndarray, ls: np.ndarray) -> np.ndarray:
    lib = _get_lib()
    if lib is None:
        raise RuntimeError("libbm_onephase not loaded")
    n_cand = int(len(xs))
    if n_cand == 0:
        return np.zeros(0, dtype=np.float64)
    tt = np.ascontiguousarray(tip_t, dtype=np.uint8)
    m, k = int(tt.shape[0]), int(tt.shape[1])
    xv = np.ascontiguousarray(xs, dtype=np.int64)
    lv = np.ascontiguousarray(ls, dtype=np.int64)
    out = np.empty(n_cand, dtype=np.float64)
    rc = lib.bm_tip_complexities(_ptr(tt, C.c_uint8), m, k, _ptr(xv, C.c_int64), _ptr(lv, C.c_int64), n_cand, _ptr(out, C.c_double))
    _check_rc(rc, "bm_tip_complexities")
    return out


# ----------------------------------------------------------------------------------------------
# 3. Persistent Rust Solver Wrapper
# ----------------------------------------------------------------------------------------------
def _make_solver_params(nd, P, threads: int = 0) -> SolverParamsC:
    # = engine.rank1_on (c22: rank1_min_samples is the only knob, 0 = never); no getattr default, so a renamed
    # Params field fails loudly instead of silently switching the Rust merge depth model off
    r1 = 1 if (int(P.rank1_min_samples) > 0 and nd.S >= max(2, int(P.rank1_min_samples))) else 0
    return SolverParamsC(
        alpha=float(P.alpha),
        sys_depth=float(P.sys_depth),
        tnf_a0=float(P.tnf_a0),
        h_c0=float(nd.h_c0),
        h_c1=float(nd.h_c1),
        h_liso=float(P.h_liso),
        h_floor=float(P.h_floor),
        h_between=float(P.h_between),
        h_k=float(P.h_k),
        h_island_cap=float(P.h_island_cap),
        h_iso_cap=float(P.h_iso_cap),
        beta0=float(P.beta0),
        beta1=float(P.beta1),
        beta_max=float(P.beta_max),
        depth_neff_cap=float(P.depth_neff_cap),
        c2_pen=float(P.c2_pen),
        pair_pen=float(P.pair_pen),
        pair_through_tol=float(P.pair_through_tol),
        emb_c0=float(nd.emb_c0),
        emb_c1=float(P.emb_c1),
        emb_between=float(nd.emb_between),
        emb_floor=float(P.emb_floor),
        emb_k=float(P.emb_k),
        gamma1=float(P.gamma1),
        gamma=float(P.gamma),
        scg_slack=float(P.scg_slack),
        kappa=float(P.kappa),
        knn_tau=float(P.knn_tau),
        max_genome_bp=float(P.max_genome_bp),
        max_genome_bp_euk=float(P.max_genome_bp_euk),
        eta_fork=float(P.eta_fork),
        kfrac=float(nd.kfrac),
        min_merge_bp=float(P.min_merge_bp),
        cmp_min_host_bp=float(P.cmp_min_host_bp),
        cmp_min_guest_bp=float(P.cmp_min_guest_bp),
        cmp_seq_max=float(P.cmp_seq_max),
        cmp_host_max_dup=float(P.cmp_host_max_dup),
        copy_min_host_bp=float(P.copy_min_host_bp),
        copy_max_guest_frac=float(P.copy_max_guest_frac),
        copy_max_guest_bp=float(P.copy_max_guest_bp),
        max_cand=int(P.max_cand),
        knn=int(P.knn),
        cmp_em_iters=int(P.cmp_em_iters),
        copy_max=int(P.copy_max),
        emb_active=1 if nd.emb_active else 0,
        threads=int(threads),
        rank1_enabled=int(r1),
        s1_knn_seq_guard=int(bool(P.s1_knn_seq_guard)),
    )



class BucketParamsC(C.Structure):
    _fields_ = [
        ("bucket_k_max", C.c_int32),
        ("bucket_fix_iso_cap", C.c_int32),
        ("bucket_var_weight", C.c_double),
        ("bucket_conflict_veto", C.c_double),
        ("bucket_late_attach_margin", C.c_double),
        ("bucket_late_attach_tau", C.c_double),
    ]


def _make_bucket_params(P) -> BucketParamsC:
    return BucketParamsC(
        bucket_k_max=int(P.bucket_k_max),
        bucket_fix_iso_cap=1 if P.bucket_fix_iso_cap else 0,
        bucket_var_weight=float(P.bucket_var_weight),
        bucket_conflict_veto=float(P.bucket_conflict_veto),
        bucket_late_attach_margin=float(P.bucket_late_attach_margin),
        bucket_late_attach_tau=float(P.bucket_late_attach_tau),
    )

class RustSolver:
    """Persistent native Rust solver owning all multi-GB polymer statistics in-process."""

    def __init__(self, nd, P, threads: int = 0):
        lib = _get_lib()
        if lib is None:
            raise RuntimeError("libbm_onephase not loaded")
        if threads == 0:
            env_t = os.environ.get("BM_ONEPHASE_THREADS", "").strip()
            if env_t:
                threads = int(env_t)
        self._lib = lib
        self.De = int(nd.emb_De) if nd.emb_active else 1
        self.n = int(nd.n)
        self.S = int(nd.S)
        self.M = int(nd.M)
        self.G = self.n + 1024
        self._handle = C.c_void_p()

        sp = _make_solver_params(nd, P, threads=threads)
        length = np.ascontiguousarray(nd.length, dtype=np.float64)
        y = np.ascontiguousarray(nd.y, dtype=np.float64)
        E = np.ascontiguousarray(nd.E, dtype=np.float64)
        pen_new_d = np.ascontiguousarray(nd.pen_new_d, dtype=np.float64)
        tnf_raw = getattr(nd, "tnf_u32", None)
        if tnf_raw is None:
            tnf_raw = nd.tnf
        tnf_u32 = np.ascontiguousarray(tnf_raw, dtype=np.uint32)
        tnf_n = np.ascontiguousarray(nd.tnf_n, dtype=np.float64)
        sp_u = np.ascontiguousarray(nd.sp_u, dtype=np.float32)
        pglob = np.ascontiguousarray(nd.pglob, dtype=np.float64)
        mu0 = np.ascontiguousarray(nd.mu0, dtype=np.float64)
        s0d = np.ascontiguousarray(nd.s0d, dtype=np.float64)
        is_br = np.ascontiguousarray(nd.is_branched, dtype=np.uint8)
        adj_ptr = np.ascontiguousarray(nd.adj_ptr, dtype=np.int64)
        adj_end = np.ascontiguousarray(nd.adj_end, dtype=np.int64)
        adj_w = np.ascontiguousarray(nd.adj_w, dtype=np.float64)
        mk_ptr = np.ascontiguousarray(nd.mk_ptr, dtype=np.int64)
        mk_id = np.ascontiguousarray(nd.mk_id, dtype=np.int64)
        mk_w = np.ascontiguousarray(nd.mk_w, dtype=np.float64)
        mk_bac = np.ascontiguousarray(nd.mk_is_bac, dtype=np.uint8)
        mk_ar = np.ascontiguousarray(nd.mk_is_ar, dtype=np.uint8)
        emb_u = np.ascontiguousarray(nd.emb_u, dtype=np.float32)
        emb_w = np.ascontiguousarray(nd.emb_w, dtype=np.float64)

        rc = lib.bm_solver_create(
            self.n, self.S, self.M, int(nd.emb_De),
            C.byref(sp),
            _ptr(length, C.c_double), _ptr(y, C.c_double), _ptr(E, C.c_double), _ptr(pen_new_d, C.c_double),
            _ptr(tnf_u32, C.c_uint32), _ptr(tnf_n, C.c_double), _ptr(sp_u, C.c_float),
            _ptr(pglob, C.c_double), _ptr(mu0, C.c_double), _ptr(s0d, C.c_double), _ptr(is_br, C.c_uint8),
            _ptr(adj_ptr, C.c_int64), _ptr(adj_end, C.c_int64), _ptr(adj_w, C.c_double), int(adj_end.size),
            _ptr(mk_ptr, C.c_int64), _ptr(mk_id, C.c_int64), _ptr(mk_w, C.c_double), int(mk_id.size),
            _ptr(mk_bac, C.c_uint8), _ptr(mk_ar, C.c_uint8),
            _ptr(emb_u, C.c_float), _ptr(emb_w, C.c_double),
            C.byref(self._handle),
        )
        _check_rc(rc, "bm_solver_create")

        if nd.adj_final is not None:
            fp, fe, fw = nd.adj_final
            self.set_adj_final(fp, fe, fw)

    def close(self) -> None:
        if getattr(self, "_handle", None) and self._handle.value:
            self._lib.bm_solver_free(self._handle)
            self._handle = C.c_void_p()

    def __enter__(self) -> "RustSolver":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def set_adj_final(self, ptr: np.ndarray, end: np.ndarray, w: np.ndarray) -> None:
        p = np.ascontiguousarray(ptr, dtype=np.int64)
        e = np.ascontiguousarray(end, dtype=np.int64)
        ww = np.ascontiguousarray(w, dtype=np.float64)
        _check_rc(self._lib.bm_solver_set_adj_final(
            self._handle, _ptr(p, C.c_int64), _ptr(e, C.c_int64), _ptr(ww, C.c_double), int(e.size)),
            "bm_solver_set_adj_final")

    def use_adj_final(self, enable: bool) -> None:
        _check_rc(self._lib.bm_solver_use_adj_final(self._handle, 1 if enable else 0),
                  "bm_solver_use_adj_final")

    def set_merge_dup_veto(self, lim: float) -> None:
        """c28 collision veto of the final bridge V-cycle (= engine.merge_round veto=); inf clears it."""
        _check_rc(self._lib.bm_solver_set_merge_dup_veto(self._handle, float(lim)), "bm_solver_set_merge_dup_veto")

    def merge_veto_count(self) -> int:
        n = C.c_int64()
        _check_rc(self._lib.bm_solver_merge_veto_count(self._handle, C.byref(n)), "bm_solver_merge_veto_count")
        return int(n.value)

    def set_fork_bubbles(self, fb_v1: Optional[np.ndarray], fb_v2: Optional[np.ndarray]) -> None:
        if fb_v1 is None or len(fb_v1) == 0:
            v1 = np.zeros(0, dtype=np.int64)
            v2 = np.zeros(0, dtype=np.int64)
        else:
            v1 = np.ascontiguousarray(fb_v1, dtype=np.int64)
            v2 = np.ascontiguousarray(fb_v2, dtype=np.int64)
        _check_rc(self._lib.bm_solver_set_fork_bubbles(
            self._handle, _ptr(v1, C.c_int64), _ptr(v2, C.c_int64), int(v1.size)),
            "bm_solver_set_fork_bubbles")

    def sync_z_from_py(self, z1: np.ndarray, z2: np.ndarray, recompute: bool = True) -> None:
        a = np.ascontiguousarray(z1, dtype=np.int64)
        b = np.ascontiguousarray(z2, dtype=np.int64)
        _check_rc(self._lib.bm_solver_sync_z_from_py(
            self._handle, _ptr(a, C.c_int64), _ptr(b, C.c_int64), 1 if recompute else 0),
            "bm_solver_sync_z_from_py")

    def recompute_stats(self) -> None:
        _check_rc(self._lib.bm_solver_recompute_stats(self._handle), "bm_solver_recompute_stats")

    def active_fine_nodes(self) -> np.ndarray:
        buf = np.empty(self.n, dtype=np.int64)
        out_len = C.c_size_t()
        _check_rc(self._lib.bm_solver_active_fine_nodes(
            self._handle, _ptr(buf, C.c_int64), C.byref(out_len)),
            "bm_solver_active_fine_nodes")
        return buf[:int(out_len.value)]

    def snapshot_z(self) -> None:
        _check_rc(self._lib.bm_solver_snapshot_z(self._handle), "bm_solver_snapshot_z")

    def active_fine_nodes_flm(self) -> np.ndarray:
        buf = np.empty(self.n, dtype=np.int64)
        out_len = C.c_size_t()
        _check_rc(self._lib.bm_solver_active_fine_nodes_flm(
            self._handle, _ptr(buf, C.c_int64), C.byref(out_len)),
            "bm_solver_active_fine_nodes_flm")
        return buf[:int(out_len.value)]

    def init_free_ids(self) -> Tuple[np.ndarray, np.ndarray]:
        fids = np.zeros(self.G + self.n, dtype=np.int64)
        nf = np.zeros(1, dtype=np.int64)
        _check_rc(self._lib.bm_solver_free_ids_init(
            self._handle, _ptr(fids, C.c_int64), _ptr(nf, C.c_int64)),
            "bm_solver_free_ids_init")
        return fids, nf

    def fine_sweep(self, order: np.ndarray, free_ids: np.ndarray, nfree: np.ndarray,
                   allow_pairs: bool, eta: float, min_sis_bub: int = 5) -> Tuple[int, float]:
        ord_a = np.ascontiguousarray(order, dtype=np.int64)
        nchg = C.c_int64()
        df = C.c_double()
        _check_rc(self._lib.bm_solver_fine_sweep(
            self._handle, _ptr(ord_a, C.c_int64), int(ord_a.size),
            _ptr(free_ids, C.c_int64), int(free_ids.size), _ptr(nfree, C.c_int64),
            1 if allow_pairs else 0, float(eta), int(min_sis_bub),
            C.byref(nchg), C.byref(df)),
            "bm_solver_fine_sweep")
        return int(nchg.value), float(df.value)

    def merge_round(self, use_knn: bool) -> Tuple[int, float, int, int]:
        nm = C.c_int64()
        df = C.c_double()
        nc = C.c_size_t()
        nk = C.c_size_t()
        _check_rc(self._lib.bm_solver_merge_round(
            self._handle, 1 if use_knn else 0,
            C.byref(nm), C.byref(df), C.byref(nc), C.byref(nk)),
            "bm_solver_merge_round")
        return int(nm.value), float(df.value), int(nc.value), int(nk.value)

    def completion_round(self) -> Tuple[int, float, int, int]:
        nm = C.c_int64()
        df = C.c_double()
        nc = C.c_size_t()
        ng = C.c_size_t()
        _check_rc(self._lib.bm_solver_completion_round(
            self._handle, C.byref(nm), C.byref(df), C.byref(nc), C.byref(ng)),
            "bm_solver_completion_round")
        return int(nm.value), float(df.value), int(nc.value), int(ng.value)

    def copy_absorb_round(self) -> int:
        nk = C.c_int64()
        _check_rc(self._lib.bm_solver_copy_absorb_round(self._handle, C.byref(nk)),
                  "bm_solver_copy_absorb_round")
        return int(nk.value)

    def active_count(self, min_bp: float) -> Tuple[int, int]:
        act = C.c_size_t()
        big = C.c_size_t()
        _check_rc(self._lib.bm_solver_active_count(self._handle, float(min_bp), C.byref(act), C.byref(big)),
                  "bm_solver_active_count")
        return int(act.value), int(big.value)

    def copy_z_to(self, st) -> None:
        if st.z1 is None or len(st.z1) != self.n:
            st.z1 = np.empty(self.n, dtype=np.int64)
        if st.z2 is None or len(st.z2) != self.n:
            st.z2 = np.empty(self.n, dtype=np.int64)
        _check_rc(self._lib.bm_solver_copy_z(self._handle, _ptr(st.z1, C.c_int64), _ptr(st.z2, C.c_int64)),
                  "bm_solver_copy_z")

    def copy_summary_to(self, st) -> None:
        self.copy_z_to(st)
        G, S, M = self.G, self.S, self.M
        if st.CNT is None or len(st.CNT) != G:
            st.CNT = np.empty(G, dtype=np.int64)
        if st.BP is None or len(st.BP) != G:
            st.BP = np.empty(G, dtype=np.float64)
        if st.SY is None or st.SY.shape != (G, S):
            st.SY = np.empty((G, S), dtype=np.float64)
        if st.SE is None or st.SE.shape != (G, S):
            st.SE = np.empty((G, S), dtype=np.float64)
        if st.NS is None or len(st.NS) != G:
            st.NS = np.empty(G, dtype=np.float64)
        if st.MK is None or st.MK.shape != (G, M):
            st.MK = np.empty((G, M), dtype=np.float64)
        _check_rc(self._lib.bm_solver_copy_summary(
            self._handle,
            _ptr(st.CNT, C.c_int64), _ptr(st.BP, C.c_double),
            _ptr(st.SY, C.c_double), _ptr(st.SE, C.c_double),
            _ptr(st.NS, C.c_double), _ptr(st.MK, C.c_double)),
            "bm_solver_copy_summary")


    def has_bucket_kernels(self) -> bool:
        return hasattr(self._lib, "bm_solver_bucket_merge_round")

    def bucket_sync_singletons(self) -> None:
        _check_rc(self._lib.bm_solver_bucket_sync_singletons(self._handle), "bm_solver_bucket_sync_singletons")

    def bucket_remove(self, g: int) -> None:
        _check_rc(self._lib.bm_solver_bucket_remove(self._handle, int(g)), "bm_solver_bucket_remove")

    def bucket_set(self, g: int, b) -> None:
        if b.K <= 1:
            self.bucket_remove(g)
            return
        C_a = np.ascontiguousarray(b.C, dtype=np.float64)
        N_a = np.ascontiguousarray(b.N, dtype=np.float64)
        SP_a = np.ascontiguousarray(b.SP, dtype=np.float32)
        SZ_a = np.ascontiguousarray(b.SZ, dtype=np.float64)
        SW_a = np.ascontiguousarray(b.SW, dtype=np.float64)
        Zh_a = np.ascontiguousarray(b.Zh, dtype=np.float32)
        SY_a = np.ascontiguousarray(b.SY, dtype=np.float64)
        SE_a = np.ascontiguousarray(b.SE, dtype=np.float64)
        NS_a = np.ascontiguousarray(b.NS, dtype=np.float64)
        BP_a = np.ascontiguousarray(b.BP, dtype=np.float64)
        MK_a = np.ascontiguousarray(b.MK, dtype=np.float64)
        _check_rc(self._lib.bm_solver_bucket_set(
            self._handle, int(g), int(b.K),
            _ptr(C_a, C.c_double), _ptr(N_a, C.c_double), _ptr(SP_a, C.c_float),
            _ptr(SZ_a, C.c_double), _ptr(SW_a, C.c_double), _ptr(Zh_a, C.c_float),
            _ptr(SY_a, C.c_double), _ptr(SE_a, C.c_double), _ptr(NS_a, C.c_double),
            _ptr(BP_a, C.c_double), _ptr(MK_a, C.c_double),
        ), "bm_solver_bucket_set")

    def bucket_get_raw(self, g: int):
        k = int(self._lib.bm_solver_bucket_get_k(self._handle, int(g)))
        if k <= 1:
            return None
        S, M, De = self.S, self.M, self.De
        C_a = np.empty((k, 136), dtype=np.float64)
        N_a = np.empty(k, dtype=np.float64)
        SP_a = np.empty((k, 136), dtype=np.float32)
        SZ_a = np.empty((k, De), dtype=np.float64)
        SW_a = np.empty(k, dtype=np.float64)
        Zh_a = np.empty((k, De), dtype=np.float32)
        SY_a = np.empty((k, S), dtype=np.float64)
        SE_a = np.empty((k, S), dtype=np.float64)
        NS_a = np.empty(k, dtype=np.float64)
        BP_a = np.empty(k, dtype=np.float64)
        MK_a = np.empty((k, M), dtype=np.float64)
        rc = self._lib.bm_solver_bucket_copy(
            self._handle, int(g),
            _ptr(C_a, C.c_double), _ptr(N_a, C.c_double), _ptr(SP_a, C.c_float),
            _ptr(SZ_a, C.c_double), _ptr(SW_a, C.c_double), _ptr(Zh_a, C.c_float),
            _ptr(SY_a, C.c_double), _ptr(SE_a, C.c_double), _ptr(NS_a, C.c_double),
            _ptr(BP_a, C.c_double), _ptr(MK_a, C.c_double),
        )
        if rc != 0:
            return None
        return (C_a, N_a, SP_a, SZ_a, SW_a, Zh_a, SY_a, SE_a, NS_a, BP_a, MK_a)

    def bucket_core_mask(self, core_bp: float, require_long_ctg: bool, min_long_bp: float) -> np.ndarray:
        out = np.empty(self.G, dtype=np.uint8)
        _check_rc(self._lib.bm_solver_bucket_core_mask(
            self._handle, float(core_bp), 1 if require_long_ctg else 0, float(min_long_bp),
            _ptr(out, C.c_uint8),
        ), "bm_solver_bucket_core_mask")
        return out.view(np.bool_)

    def bucket_merge_round(
        self, P, core_mask: Optional[np.ndarray] = None,
        part_id_dense: Optional[np.ndarray] = None,
        extra_tau: float = 0.0, use_knn: bool = True, check_conflict_linked: bool = True,
    ) -> Tuple[int, float, int]:
        bp = _make_bucket_params(P)
        cm_ptr = None
        if core_mask is not None:
            cm_u8 = np.ascontiguousarray(core_mask, dtype=np.uint8)
            cm_ptr = _ptr(cm_u8, C.c_uint8)
        pm_ptr = None
        if part_id_dense is not None:
            pm_i64 = np.ascontiguousarray(part_id_dense, dtype=np.int64)
            pm_ptr = _ptr(pm_i64, C.c_int64)
        nm = C.c_int64(0); df = C.c_double(0.0); nv = C.c_int64(0)
        _check_rc(self._lib.bm_solver_bucket_merge_round(
            self._handle, C.byref(bp), cm_ptr, pm_ptr,
            float(extra_tau), 1 if use_knn else 0, 1 if check_conflict_linked else 0,
            C.byref(nm), C.byref(df), C.byref(nv),
        ), "bm_solver_bucket_merge_round")
        return int(nm.value), float(df.value), int(nv.value)

    def bucket_late_attach(self, P, core_floor: float, target_min_bp: float = 15000.0) -> int:
        bp = _make_bucket_params(P)
        natt = C.c_int64(0)
        _check_rc(self._lib.bm_solver_bucket_late_attach(
            self._handle, C.byref(bp), float(core_floor), float(target_min_bp), C.byref(natt),
        ), "bm_solver_bucket_late_attach")
        return int(natt.value)

    def inbin_linear_atoms(self, nodes: np.ndarray) -> list:
        m = len(nodes)
        if m == 0:
            return []
        nd_c = np.ascontiguousarray(nodes, dtype=np.int64)
        flat = np.empty(m, dtype=np.int64)
        ptr = np.empty(m + 1, dtype=np.int64)
        n_at = C.c_size_t(0)
        _check_rc(self._lib.bm_solver_inbin_linear_atoms(
            self._handle, _ptr(nd_c, C.c_int64), m,
            _ptr(flat, C.c_int64), _ptr(ptr, C.c_int64), C.byref(n_at),
        ), "bm_solver_inbin_linear_atoms")
        na = int(n_at.value)
        return [flat[int(ptr[i]):int(ptr[i + 1])] for i in range(na)]

    def copy_spg_rows(self, rows: np.ndarray) -> np.ndarray:
        rc = np.ascontiguousarray(rows, dtype=np.int64)
        out = np.empty((len(rc), 136), dtype=np.float32)
        if len(rc):
            _check_rc(self._lib.bm_solver_copy_spg_rows(
                self._handle, _ptr(rc, C.c_int64), len(rc), _ptr(out, C.c_float),
            ), "bm_solver_copy_spg_rows")
        return out

    def copy_bp_cnt_ns_sn(self, st) -> None:
        G = self.G
        if st.CNT is None or len(st.CNT) != G: st.CNT = np.empty(G, dtype=np.int64)
        if st.BP is None or len(st.BP) != G: st.BP = np.empty(G, dtype=np.float64)
        if st.NS is None or len(st.NS) != G: st.NS = np.empty(G, dtype=np.float64)
        if st.SN is None or len(st.SN) != G: st.SN = np.empty(G, dtype=np.float64)
        _check_rc(self._lib.bm_solver_copy_bp_cnt_ns_sn(
            self._handle, _ptr(st.CNT, C.c_int64), _ptr(st.BP, C.c_double),
            _ptr(st.NS, C.c_double), _ptr(st.SN, C.c_double),
        ), "bm_solver_copy_bp_cnt_ns_sn")


    def merge_cands(self, use_knn: bool = True):
        nc = C.c_size_t(0); nk = C.c_size_t(0)
        ptr = self._lib.bm_solver_merge_cands_create(self._handle, 1 if use_knn else 0, C.byref(nc), C.byref(nk))
        if not ptr:
            raise RuntimeError("bm_solver_merge_cands_create failed")
        try:
            n = int(nc.value)
            pa = np.empty(n, dtype=np.int64); pb = np.empty(n, dtype=np.int64)
            gain = np.empty(n, dtype=np.float64); gain_b = np.empty(n, dtype=np.float64)
            openv = np.empty(self.G, dtype=np.float64)
            _check_rc(self._lib.bm_merge_cands_copy(
                ptr, _ptr(pa, C.c_int64), _ptr(pb, C.c_int64),
                _ptr(gain, C.c_double), _ptr(gain_b, C.c_double), _ptr(openv, C.c_double),
            ), "bm_merge_cands_copy")
            return pa, pb, gain, gain_b, openv, int(nk.value)
        finally:
            self._lib.bm_merge_cands_free(ptr)

    # ---- parity debug (bound lazily: older ABI-v2 builds without these symbols still load)
    _TERMS = ("gain", "gain_b", "cd", "c_seq", "cs", "size", "copen", "hetc", "df", "max_bp_pair")

    def _bind_debug(self) -> None:
        lib = self._lib
        if getattr(lib, "_c36_debug_bound", False):
            return
        lib.bm_solver_debug_merge_terms.argtypes = [C.c_void_p, C.c_int32, _PTR_SZ, _PTR_SZ]
        lib.bm_solver_debug_merge_terms.restype = C.c_void_p
        lib.bm_debug_merge_terms_copy.argtypes = [C.c_void_p, _PTR_I64, _PTR_I64] + [_PTR_F64] * 10
        lib.bm_debug_merge_terms_copy.restype = C.c_int32
        lib.bm_debug_merge_terms_free.argtypes = [C.c_void_p]
        lib.bm_debug_merge_terms_free.restype = None
        lib.bm_solver_debug_copy_seq.argtypes = [C.c_void_p, _PTR_F64, _PTR_F64, _PTR_F32, _PTR_F64, _PTR_F64,
                                                 _PTR_F32, _PTR_F64, _PTR_F64, _PTR_SZ]
        lib.bm_solver_debug_copy_seq.restype = C.c_int32
        lib._c36_debug_bound = True

    def debug_merge_terms(self, use_knn: bool) -> dict:
        """merge_round's filtered candidates (graph closures, then kNN) and per-pair terms for the current state,
        nothing applied: pa, pb, gain, gain_b, cd, c_seq, cs, size, copen, hetc, df, max_bp_pair, nknn."""
        self._bind_debug()
        n, nk = C.c_size_t(), C.c_size_t()
        h = self._lib.bm_solver_debug_merge_terms(self._handle, 1 if use_knn else 0, C.byref(n), C.byref(nk))
        if not h:
            raise RuntimeError("bm_solver_debug_merge_terms failed")
        n = int(n.value)
        out = {"pa": np.zeros(n, np.int64), "pb": np.zeros(n, np.int64)}
        out.update({k: np.zeros(n, np.float64) for k in self._TERMS})
        try:
            _check_rc(self._lib.bm_debug_merge_terms_copy(
                h, _ptr(out["pa"], C.c_int64), _ptr(out["pb"], C.c_int64),
                *[_ptr(out[k], C.c_double) for k in self._TERMS]), "bm_debug_merge_terms_copy")
        finally:
            self._lib.bm_debug_merge_terms_free(h)
        out["nknn"] = int(nk.value)
        return out

    def debug_seq_stats(self) -> dict:
        """The solver's SC, SN, SPg, SZ, SW, Zh, beta and SHR (engine.State names)."""
        self._bind_debug()
        de = C.c_size_t()
        _check_rc(self._lib.bm_solver_debug_copy_seq(self._handle, None, None, None, None, None, None, None, None,
                                                     C.byref(de)), "bm_solver_debug_copy_seq")
        G, de = self.G, int(de.value)
        o = {"SC": np.zeros((G, 136)), "SN": np.zeros(G), "SPg": np.zeros((G, 136), np.float32),
             "SZ": np.zeros((G, de)), "SW": np.zeros(G), "Zh": np.zeros((G, de), np.float32), "beta": np.zeros(G),
             "SHR": np.zeros((self.n, self.S))}
        _check_rc(self._lib.bm_solver_debug_copy_seq(
            self._handle, _ptr(o["SC"], C.c_double), _ptr(o["SN"], C.c_double), _ptr(o["SPg"], C.c_float),
            _ptr(o["SZ"], C.c_double), _ptr(o["SW"], C.c_double), _ptr(o["Zh"], C.c_float),
            _ptr(o["beta"], C.c_double), _ptr(o["SHR"], C.c_double), None), "bm_solver_debug_copy_seq")
        return o


def rust_argpartition_f32(v: np.ndarray, kth: int) -> np.ndarray:
    """Parity debug: bm-onephase's port of NumPy's float32 argpartition (the full permuted index array)."""
    lib = _get_lib()
    if lib is None:
        raise RuntimeError("libbm_onephase not loaded")
    if not getattr(lib, "_c36_argpart_bound", False):
        lib.bm_debug_argpartition_f32.argtypes = [_PTR_F32, C.c_size_t, C.c_size_t, _PTR_I64]
        lib.bm_debug_argpartition_f32.restype = C.c_int32
        lib._c36_argpart_bound = True
    va = np.ascontiguousarray(v, dtype=np.float32)
    out = np.empty(len(va), np.int64)
    _check_rc(lib.bm_debug_argpartition_f32(_ptr(va, C.c_float), len(va), int(kth), _ptr(out, C.c_int64)),
              "bm_debug_argpartition_f32")
    return out


def rust_mix_depth_gain(y: np.ndarray, E: np.ndarray, in_a: np.ndarray, r: float, iters: int = 30) -> float:
    lib = _get_lib()
    if lib is None:
        raise RuntimeError("libbm_onephase not loaded")
    ya = np.ascontiguousarray(y, dtype=np.float64)
    ea = np.ascontiguousarray(E, dtype=np.float64)
    ia = np.ascontiguousarray(in_a, dtype=np.uint8)
    n, S = int(ya.shape[0]), int(ya.shape[1])
    v = float(lib.bm_mix_depth_gain(_ptr(ya, C.c_double), _ptr(ea, C.c_double), _ptr(ia, C.c_uint8),
                                    n, S, float(r), int(iters)))
    if not np.isfinite(v):
        raise RuntimeError("bm_mix_depth_gain failed")
    return v


def rust_merge_depth_cost_batch(
    pa: np.ndarray, pb: np.ndarray, SY: np.ndarray, SE: np.ndarray, NS: np.ndarray, BP: np.ndarray,
    s0d: np.ndarray, alpha: float, sys2: float, neff_cap: float,
    icap: np.ndarray, rank1: bool, oth: np.ndarray,
) -> np.ndarray:
    lib = _get_lib()
    if lib is None:
        raise RuntimeError("libbm_onephase not loaded")
    paa = np.ascontiguousarray(pa, dtype=np.int64)
    pba = np.ascontiguousarray(pb, dtype=np.int64)
    m = int(paa.size)
    if m == 0:
        return np.zeros(0, dtype=np.float64)
    sya = np.ascontiguousarray(SY, dtype=np.float64)
    sea = np.ascontiguousarray(SE, dtype=np.float64)
    nsa = np.ascontiguousarray(NS, dtype=np.float64)
    bpa = np.ascontiguousarray(BP, dtype=np.float64)
    s0a = np.ascontiguousarray(s0d, dtype=np.float64)
    ica = np.ascontiguousarray(icap, dtype=np.float64)
    ota = np.ascontiguousarray(oth, dtype=np.float64)
    g_cap, s_cnt = int(sya.shape[0]), int(sya.shape[1])
    out = np.empty(m, dtype=np.float64)
    rc = lib.bm_merge_depth_cost_batch(
        _ptr(paa, C.c_int64), _ptr(pba, C.c_int64), m,
        _ptr(sya, C.c_double), _ptr(sea, C.c_double), _ptr(nsa, C.c_double), _ptr(bpa, C.c_double),
        g_cap, s_cnt, _ptr(s0a, C.c_double), float(alpha), float(sys2), float(neff_cap),
        _ptr(ica, C.c_double), 1 if rank1 else 0, _ptr(ota, C.c_double), _ptr(out, C.c_double),
    )
    _check_rc(rc, "bm_merge_depth_cost_batch")
    return out


# ----------------------------------------------------------------------------------------------
# 4. WalkTracer batch & 6-frame ORF coding density wrappers
# ----------------------------------------------------------------------------------------------
_POLICY_MAP = {"all": 0, "anchored": 1, "two_copy": 2, "spanned": 3}


def rust_trace_walks_batch(
    tr,
    bin_items: Sequence[Tuple[str, np.ndarray, np.ndarray, Optional[np.ndarray]]],
    *,
    min_pe: float = 2.0,
    ratio: float = 2.0,
    max_steps: int = 200000,
    enable_superbubble: bool = True,
    enable_med_tip: bool = True,
    enable_repeat_budget: bool = True,
    enable_flow_prune: bool = True,
    flow_lo: float = 0.25,
    flow_max_bp: int = 2500,
    flow_zmax: float = -3.0,
    enable_join: bool = True,
    enable_redundant_drop: bool = True,
    legacy_tips: bool = False,
    enable_cavity_cn: bool = True,
    cavity_margin: float = 0.0,
    join_policy: str = "all",
    xnode_span: bool = False,
    bridge_span: bool = False,
    skip_zero_depth: bool = False,
    xnode_full: int = 0,
    bridge_total_links: bool = False,
    repeat_bubble_guard: bool = False,
    threads: int = 0,
) -> Dict[str, List[List[Tuple[int, bool]]]]:
    if join_policy not in _POLICY_MAP:
        raise ValueError(f"unknown join policy {join_policy!r} (all | anchored | two_copy | spanned)")
    lib = _get_lib()
    if lib is None:
        raise RuntimeError("libbm_onephase not loaded")
    n_bins = len(bin_items)
    if n_bins == 0:
        return {}
    g = tr.g
    lengths = [int(len(it[1])) for it in bin_items]
    bin_ptr = np.zeros(n_bins + 1, dtype=np.int64)
    np.cumsum(lengths, out=bin_ptr[1:])
    tot = int(bin_ptr[-1])
    nodes = np.empty(tot, dtype=np.int64)
    copies = np.empty(tot, dtype=np.int64)
    has_other = any(it[3] is not None for it in bin_items)
    other_flow = np.zeros(tot, dtype=np.float64) if has_other else np.zeros(0, dtype=np.float64)
    for bi, (_, nd_a, cp_a, oth_a) in enumerate(bin_items):
        p0, p1 = int(bin_ptr[bi]), int(bin_ptr[bi + 1])
        if p1 > p0:
            nodes[p0:p1] = np.asarray(nd_a, dtype=np.int64)
            copies[p0:p1] = np.asarray(cp_a, dtype=np.int64)
            if has_other and oth_a is not None:
                other_flow[p0:p1] = np.asarray(oth_a, dtype=np.float64)

    flags = WalkTraceFlagsC(
        min_pe=float(min_pe),
        ratio=float(ratio),
        max_steps=int(max_steps),
        enable_superbubble=1 if enable_superbubble else 0,
        enable_med_tip=1 if enable_med_tip else 0,
        enable_repeat_budget=1 if enable_repeat_budget else 0,
        enable_flow_prune=1 if enable_flow_prune else 0,
        flow_lo=float(flow_lo),
        flow_max_bp=int(flow_max_bp),
        flow_zmax=float(flow_zmax),
        enable_join=1 if enable_join else 0,
        enable_redundant_drop=1 if enable_redundant_drop else 0,
        legacy_tips=1 if legacy_tips else 0,
        enable_cavity_cn=1 if enable_cavity_cn else 0,
        cavity_margin=float(cavity_margin),
        join_policy=_POLICY_MAP[join_policy],
        xnode_span=1 if xnode_span else 0,
        bridge_span=1 if bridge_span else 0,
        skip_zero_depth=1 if skip_zero_depth else 0,
        xnode_full=int(xnode_full),
        bridge_total_links=1 if bridge_total_links else 0,
        repeat_bubble_guard=1 if repeat_bubble_guard else 0,
    )

    length_a = np.ascontiguousarray(g.length, dtype=np.int32)
    ptr_a = np.ascontiguousarray(tr.ptr, dtype=np.int64)
    nbr_a = np.ascontiguousarray(tr.nbr, dtype=np.int64)
    pptr_a = np.ascontiguousarray(tr.pptr, dtype=np.int64)
    pnbr_a = np.ascontiguousarray(tr.pnbr, dtype=np.int64)
    pw_a = np.ascontiguousarray(tr.pw, dtype=np.float64)
    if join_policy == "spanned" and len(tr._walk_pe_a) > 0:
        pea_a = np.ascontiguousarray(tr._walk_pe_a, dtype=np.int64)
        peb_a = np.ascontiguousarray(tr._walk_pe_b, dtype=np.int64)
        pew_a = np.ascontiguousarray(tr._walk_pe_w, dtype=np.float64)
        n_pe_end = int(pea_a.size)
    else:
        pea_a = np.zeros(0, dtype=np.int64)
        peb_a = np.zeros(0, dtype=np.int64)
        pew_a = np.zeros(0, dtype=np.float64)
        n_pe_end = 0
    depth_a = np.ascontiguousarray(tr.depth, dtype=np.float64)
    dvar_a = np.ascontiguousarray(tr.dvar, dtype=np.float64)
    brk_a = np.ascontiguousarray(tr._br_keys, dtype=np.int64)
    brt_a = np.ascontiguousarray(tr._br_tot, dtype=np.float64)
    trr_a = np.ascontiguousarray(tr._tr_r, dtype=np.int64)
    tri_a = np.ascontiguousarray(tr._tr_in, dtype=np.int64)
    tro_a = np.ascontiguousarray(tr._tr_out, dtype=np.int64)
    trw_a = np.ascontiguousarray(tr._tr_w, dtype=np.float64)

    handle = C.c_void_p()
    rc = lib.bm_trace_walks_batch(
        int(g.n), int(g.k),
        _ptr(length_a, C.c_int32), _ptr(ptr_a, C.c_int64), _ptr(nbr_a, C.c_int64), int(nbr_a.size),
        _ptr(pptr_a, C.c_int64), _ptr(pnbr_a, C.c_int64), _ptr(pw_a, C.c_double), int(pnbr_a.size),
        _ptr(pea_a, C.c_int64), _ptr(peb_a, C.c_int64), _ptr(pew_a, C.c_double), n_pe_end,
        _ptr(depth_a, C.c_double), _ptr(dvar_a, C.c_double), float(tr.window_bp), int(tr.tip_max_bp),
        _ptr(brk_a, C.c_int64), _ptr(brt_a, C.c_double), int(brk_a.size),
        _ptr(trr_a, C.c_int64), _ptr(tri_a, C.c_int64), _ptr(tro_a, C.c_int64), _ptr(trw_a, C.c_double), int(trr_a.size),
        _ptr(bin_ptr, C.c_int64), n_bins, _ptr(nodes, C.c_int64), _ptr(copies, C.c_int64),
        _ptr(other_flow, C.c_double), 1 if has_other else 0,
        C.byref(flags), int(threads), C.byref(handle),
    )
    _check_rc(rc, "bm_trace_walks_batch")
    try:
        nb_o = C.c_size_t()
        nw_o = C.c_size_t()
        ns_o = C.c_size_t()
        _check_rc(lib.bm_walks_out_lens(handle, C.byref(nb_o), C.byref(nw_o), C.byref(ns_o)),
                  "bm_walks_out_lens")
        bw_ptr = np.empty(int(nb_o.value) + 1, dtype=np.int64)
        ws_ptr = np.empty(int(nw_o.value) + 1, dtype=np.int64)
        step_u = np.empty(int(ns_o.value), dtype=np.int64)
        step_pl = np.empty(int(ns_o.value), dtype=np.uint8)
        _check_rc(lib.bm_walks_out_copy(
            handle, _ptr(bw_ptr, C.c_int64), _ptr(ws_ptr, C.c_int64),
            _ptr(step_u, C.c_int64), _ptr(step_pl, C.c_uint8)),
            "bm_walks_out_copy")
        wstats = WalkStatsC()
        _check_rc(lib.bm_walks_out_stats(handle, C.byref(wstats)), "bm_walks_out_stats")
    finally:
        lib.bm_walks_out_free(handle)

    # Accumulate stats into tr.stats exactly like Python WalkTracer
    for fname, _ in WalkStatsC._fields_:
        v = int(getattr(wstats, fname))
        if v:
            tr.stats[fname] += v

    su_list = step_u.tolist()
    sp_list = [bool(x) for x in step_pl.tolist()]
    bw_l = bw_ptr.tolist()
    ws_l = ws_ptr.tolist()
    out: Dict[str, List[List[Tuple[int, bool]]]] = {}
    for bi, (bn, _, _, _) in enumerate(bin_items):
        w0, w1 = bw_l[bi], bw_l[bi + 1]
        bin_walks = []
        for wi in range(w0, w1):
            s0, s1 = ws_l[wi], ws_l[wi + 1]
            bin_walks.append(list(zip(su_list[s0:s1], sp_list[s0:s1])))
        out[bn] = bin_walks
    return out


def rust_orf_cover_batch(seqs: Sequence[str], min_codons: int = 100, threads: int = 0) -> float:
    lib = _get_lib()
    if lib is None:
        raise RuntimeError("libbm_onephase not loaded")
    min_nt = 3 * int(min_codons)
    tot = 0
    big_bytes = []
    offs = [0]
    for s in seqs:
        ln = len(s)
        tot += ln
        if ln >= min_nt:
            b = s.encode("ascii")
            big_bytes.append(b)
            offs.append(offs[-1] + len(b))
    if not big_bytes:
        return 0.0
    buf = np.frombuffer(b"".join(big_bytes), dtype=np.uint8)
    off_a = np.asarray(offs, dtype=np.int64)
    n_seqs = len(big_bytes)
    cov = np.empty(n_seqs, dtype=np.int64)
    rc = lib.bm_orf_cover_batch(
        _ptr(buf, C.c_uint8), buf.size, _ptr(off_a, C.c_int64), n_seqs,
        int(min_codons), _ptr(cov, C.c_int64), int(threads),
    )
    _check_rc(rc, "bm_orf_cover_batch")
    return float(cov.sum()) / max(tot, 1)
