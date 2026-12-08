"""Bit-exact & <1e-6 numerical parity tests between native Rust `bm-onephase` v4 and Python/Numba reference.

Verifies:
  1. Native library ABI v2 + SHA-256 provenance
  2. Graph loader (`use_cache=False`) exact parity across all 4 DEV tiers + `active_min_len=200` + P0-4 cache keying
  3. TNF, GC, ACGT, sp_u, window_tnf exact parity
  4. Continuous overlap bridges (`overlaps.py`: `tip_overlaps`, `complexity`, `find_bridges`) exact parity
  5. Step-by-step solver parity (`fine_sweep`, `fast_local_move` active set, `merge_round` graph & kNN, incremental
     merge stats, `mix_depth_gain`, AND `S=8` `rank1` `_merge_depth_cost` with offset + low-depth sample saturation)
  6. `WalkTracer` batch parity across all 4 join policies (`all`, `anchored`, `two_copy`, `spanned`) and the c28
     F3 / F5 / F6 readout rules + all 35 `tr.stats` counters + 6-frame ORF coding density
  7. End-to-end `E.solve` parity (1-thread bit-exact) & #C58 2-run bit-exact multi-core determinism
  8. (c36-c39) DEV-20 prepare / stats / solves on 5 tiers, walks, c37 weak_pe, and run.py end to end where the c32
     diploid join, c37 circle bins and c38 evidence-mode X-node stops fire (Rust 1T == 8T == Python bytes)
"""
from __future__ import annotations

import dataclasses
import os
from collections import Counter

import numpy as np

from . import engine as E
from . import features as FT
from . import graph as GR
from . import metric as MT
from . import overlaps as OV
from . import phase as PH
from . import replicon_filter as RF
from . import rust_bridge as RB
from . import walks as WK


def test_rust_lib_loaded_and_abi():
    assert RB.has_rust_backend(), "libbm_onephase must be compiled and loadable"
    lp = RB.lib_path()
    assert lp is not None and lp.is_file(), f"missing library: {lp}"
    sha = RB.lib_sha256()
    assert len(sha) == 64 and sha != "none", f"bad lib sha: {sha}"
    assert RB.EXPECTED_ABI_VERSION == 7


def _assert_graphs_equal(gr: GR.Graph, gp: GR.Graph, label: str):
    assert gr.k == gp.k and gr.S == gp.S and gr.n == gp.n, f"{label}: meta mismatch"
    assert gr.pe_kind == gp.pe_kind, f"{label}: pe_kind {gr.pe_kind} != {gp.pe_kind}"
    assert np.allclose(gr.insert_med, gp.insert_med, rtol=1e-9, atol=1e-9), f"{label}: insert_med"
    assert np.allclose(gr.mean_rl, gp.mean_rl, rtol=1e-9, atol=1e-9), f"{label}: mean_rl"
    for attr in ("uid", "length", "seq_off", "seq_buf", "gfa_a", "gfa_b", "pe_a", "pe_b",
                 "bub_left", "bub_right", "bub_v1", "bub_v2", "bub_class"):
        a, b = getattr(gr, attr), getattr(gp, attr)
        assert np.array_equal(a, b), f"{label}: exact mismatch in {attr} ({a.shape} vs {b.shape})"
    for attr in ("y", "E", "kmer_cov", "reads", "pe_w", "bub_gnb"):
        a, b = getattr(gr, attr), getattr(gp, attr)
        assert np.allclose(a, b, rtol=1e-5, atol=1e-6, equal_nan=True), (
            f"{label}: float mismatch in {attr}, max_abs={np.nanmax(np.abs(a - b)) if a.size else 0}"
        )


def test_graph_loader_parity_all_4_dev():
    for tier in ("cook2024", "tiny_4s", "xk_micro_S1", "xk_micro_S4"):
        gr = GR.load_named(tier, use_cache=False, verbose=False, backend="rust")
        gp = GR.load_named(tier, use_cache=False, verbose=False, backend="python")
        _assert_graphs_equal(gr, gp, tier)
    # active_min_len=200 filter parity
    gr2 = GR.load_named("cook2024", use_cache=False, verbose=False, active_min_len=200, backend="rust")
    gp2 = GR.load_named("cook2024", use_cache=False, verbose=False, active_min_len=200, backend="python")
    _assert_graphs_equal(gr2, gp2, "cook2024_a200")
    # P0-4 graph cache code-keying check
    kr = GR.graph_code_key("rust")
    kp = GR.graph_code_key("python")
    assert kr["key"] != kp["key"], "rust and python graph code keys must differ"
    assert kr["components"]["libbm_onephase_sha256"] == RB.lib_sha256()
    assert kp["components"]["libbm_onephase_sha256"] == "none"


def test_tnf_gc_spu_window_parity():
    for tier in ("cook2024", "tiny_4s"):
        g = GR.load_named(tier, use_cache=False, verbose=False, backend="rust")
        tnf_r, gc_r, acgt_r = RB.rust_tnf_gc_counts(g.seq_buf, g.seq_off, g.n)
        tnf_p = FT.tnf_counts(g, backend="python")
        gc_p, acgt_p = FT.gc_stats(g, backend="python")
        assert np.array_equal(tnf_r, tnf_p), f"{tier}: TNF mismatch"
        assert np.array_equal(acgt_r, acgt_p), f"{tier}: ACGT mismatch"
        assert np.allclose(gc_r, gc_p, rtol=1e-6, atol=1e-6), f"{tier}: GC mismatch"

        # prepare_sp_u parity
        a0 = 13.6
        tn_r, pg_r, sp_r = RB.rust_prepare_sp_u(tnf_r, a0)
        tf = tnf_p.astype(np.float64)
        tn_p = tf.sum(1)
        pg_p = tf.sum(0) + 1.0
        pg_p /= pg_p.sum()
        sp_p = np.sqrt((tf + a0 * pg_p[None, :]) / (tn_p[:, None] + a0)).astype(np.float32)
        assert np.allclose(tn_r, tn_p, rtol=1e-12, atol=1e-12), f"{tier}: tnf_n mismatch"
        assert np.allclose(pg_r, pg_p, rtol=1e-12, atol=1e-12), f"{tier}: pglob mismatch"
        assert np.allclose(sp_r, sp_p, rtol=1e-6, atol=1e-6), f"{tier}: sp_u mismatch"

        # window_tnf parity
        big = np.flatnonzero(g.length >= 2000)[:50]
        st = g.seq_off[big]
        en = st + 1000
        wr = RB.rust_window_tnf(g.seq_buf, st, en)
        wp = E._window_tnf(g.seq_buf, st, en, FT._LUT.astype(np.int64), FT.CANON_TNF.astype(np.int64))
        assert np.array_equal(wr, wp), f"{tier}: window_tnf mismatch"


def test_overlaps_and_bridges_parity():
    P = E.Params()
    for tier in ("cook2024", "tiny_4s"):
        g = GR.load_named(tier, use_cache=False, verbose=False, backend="rust")
        ends = OV.open_ends(g)
        K = int(g.k) - 1
        mx_r, my_r, ml_r, fl_r, T_r = OV.tip_overlaps(g, ends, 20, K, 6, backend="rust")
        mx_p, my_p, ml_p, fl_p, T_p = OV.tip_overlaps(g, ends, 20, K, 6, backend="python")
        assert np.array_equal(T_r, T_p), f"{tier}: tip_codes T mismatch"
        assert np.array_equal(fl_r, fl_p), f"{tier}: flood_ov mismatch"
        assert np.array_equal(mx_r, mx_p) and np.array_equal(my_r, my_p) and np.array_equal(ml_r, ml_p), (
            f"{tier}: tip_overlaps mismatch ({len(mx_r)} vs {len(mx_p)})"
        )
        # tip_complexities parity
        if len(mx_r):
            xs_s = mx_r[:200]
            ls_s = ml_r[:200].astype(np.int64)
            cx_r = RB.rust_tip_complexities(T_r, xs_s, ls_s)
            cx_p = np.array([OV.complexity(T_r[i, K - j:]) for i, j in zip(xs_s, ls_s)])
            assert np.allclose(cx_r, cx_p, rtol=1e-12, atol=1e-12), f"{tier}: complexity mismatch"
        # Full find_bridges parity
        ar, br, or_, ir = OV.find_bridges_for(g, P, verbose=False, backend="rust")
        ap, bp, op, ip = OV.find_bridges_for(g, P, verbose=False, backend="python")
        assert np.array_equal(ar, ap) and np.array_equal(br, bp) and np.array_equal(or_, op), (
            f"{tier}: find_bridges mismatch ({len(ar)} vs {len(ap)})"
        )
        for k_stat in ("n_open_ends", "n_overlap_pairs", "n_candidates", "n_bridges", "n_bridges_kminus1", "n_with_pe"):
            assert ir[k_stat] == ip[k_stat], f"{tier}: info[{k_stat}] {ir[k_stat]} != {ip[k_stat]}"


def test_solver_step_by_step_parity():
    P = E.Params()
    for tier in ("cook2024", "tiny_4s"):
        g = GR.load_named(tier, verbose=False, backend="rust")
        ba, bb, bo, _ = OV.find_bridges_for(g, P, verbose=False, backend="rust")
        g.attach_bridges(ba, bb, bo)
        f = FT.load_features(g, verbose=False, backend="rust")
        up = MT.default_uemb_path(tier)
        uemb = MT.load_uemb(g, up) if up is not None and up.is_file() else None

        nd_r = E.prepare(g, f, P, verbose=False, uemb=uemb, backend="rust")
        nd_p = E.prepare(g, f, P, verbose=False, uemb=uemb, backend="python")
        assert abs(nd_r.h_c0 - nd_p.h_c0) < 1e-12
        assert nd_r.emb_active == nd_p.emb_active

        # Step-by-step parity: 2 fine sweeps (with fast_local_move active set!) + graph merge + kNN merge + incremental check
        st_p = E.State(z1=np.arange(nd_p.n, dtype=np.int64), z2=np.full(nd_p.n, -1, np.int64), G=nd_p.n + 1024)
        E._rebuild_fork_bubbles(st_p, nd_p.n)
        E.recompute_stats(nd_p, st_p, P)

        with RB.RustSolver(nd_r, P, threads=1) as rs:
            rng_r = np.random.default_rng(P.seed)
            rng_p = np.random.default_rng(P.seed)

            fids_r, nf_r = rs.init_free_ids()
            fids_p = np.concatenate([np.where(st_p.CNT == 0)[0].astype(np.int64), np.zeros(nd_p.n, np.int64)])
            nf_p = np.array([int((st_p.CNT == 0).sum())], np.int64)
            has_edge = nd_p.adj_ptr[2::2] > nd_p.adj_ptr[:-2:2]

            z_prev_p = None
            has_snap = False
            for sw in range(2):
                act_r = rs.active_fine_nodes_flm() if has_snap else rs.active_fine_nodes()
                rs.snapshot_z()
                has_snap = True

                act_p = np.flatnonzero(has_edge | (st_p.CNT[st_p.z1] > 1) | (st_p.z2 >= 0))
                if z_prev_p is not None:
                    moved = np.flatnonzero((st_p.z1 != z_prev_p[0]) | (st_p.z2 != z_prev_p[1]))
                    ends = np.concatenate([2 * moved, 2 * moved + 1])
                    lo, hi = nd_p.adj_ptr[ends], nd_p.adj_ptr[ends + 1]
                    cnt = hi - lo
                    nbr = nd_p.adj_end[np.repeat(lo, cnt) + np.arange(int(cnt.sum())) - np.repeat(np.cumsum(cnt) - cnt, cnt)] >> 1
                    work = np.zeros(nd_p.n, bool)
                    work[moved] = True
                    work[nbr] = True
                    act_p = act_p[work[act_p]]
                z_prev_p = (st_p.z1.copy(), st_p.z2.copy())

                assert np.array_equal(act_r, act_p), f"{tier} sw={sw}: active_fine_nodes mismatch ({len(act_r)} vs {len(act_p)})"
                ord_r = rng_r.permutation(act_r).astype(np.int64)
                ord_p = rng_p.permutation(act_p).astype(np.int64)
                nchg_r, df_r = rs.fine_sweep(ord_r, fids_r, nf_r, False, 0.0)
                nchg_p, df_p = E.fine_sweep(
                    ord_p, st_p.z1, st_p.z2, nd_p.y, nd_p.E, nd_p.pen_new_d,
                    nd_p.tnf, nd_p.tnf_n, nd_p.sp_u, nd_p.pglob, nd_p.length, nd_p.is_branched,
                    nd_p.mk_ptr, nd_p.mk_id, nd_p.mk_w, nd_p.mk_is_bac, nd_p.mk_is_ar,
                    nd_p.adj_ptr, nd_p.adj_end, nd_p.adj_w,
                    nd_p.emb_active, nd_p.emb_u, nd_p.emb_w, nd_p.emb_c0, P.emb_c1, nd_p.emb_between,
                    P.emb_floor, P.emb_k, P.h_iso_cap,
                    st_p.SY, st_p.SE, st_p.SC, st_p.SN, st_p.SPg, st_p.SZ, st_p.SW, st_p.Zh,
                    st_p.NS, st_p.MK, st_p.CNT, st_p.BP, st_p.beta, st_p.SHR,
                    fids_p, nf_p, P.alpha, P.sys_depth ** 2, P.tnf_a0, nd_p.h_c0, nd_p.h_c1, P.h_liso,
                    P.h_floor, P.h_between, P.h_k, P.h_island_cap,
                    P.gamma1, P.gamma, P.scg_slack, P.kappa, P.c2_pen, P.pair_pen, P.pair_through_tol,
                    P.beta0, P.beta1, P.beta_max, nd_p.kfrac, P.max_cand, False,
                    st_p.fb_ptr, st_p.fb_nb, 0.0, E.sister_keys(st_p),
                )
                st_p.beta = E.cluster_beta(nd_p, st_p, P)
                assert nchg_r == nchg_p, f"{tier} fine{sw} nchg: {nchg_r} != {nchg_p}"
                assert abs(df_r - df_p) < 1e-6 * max(abs(df_p), 1.0), f"{tier} fine{sw} dF: {df_r} vs {df_p}"
                st_r = E.State(z1=np.zeros(nd_r.n, np.int64), z2=np.zeros(nd_r.n, np.int64), G=nd_r.n + 1024)
                rs.copy_z_to(st_r)
                assert np.array_equal(st_r.z1, st_p.z1) and np.array_equal(st_r.z2, st_p.z2), f"{tier} fine{sw} z mismatch"

            # Recompute + graph merge round + incremental stats check
            rs.recompute_stats()
            E.recompute_stats(nd_p, st_p, P)
            nm_r, dmf_r, _, _ = rs.merge_round(use_knn=False)
            nm_p, dmf_p = E.merge_round(nd_p, st_p, P, use_knn=False, verbose=False)
            assert nm_r == nm_p, f"{tier} graph merge nm: {nm_r} != {nm_p}"
            assert abs(dmf_r - dmf_p) < 1e-6 * max(abs(dmf_p), 1.0), f"{tier} graph merge dF: {dmf_r} vs {dmf_p}"
            rs.copy_summary_to(st_r)
            assert np.array_equal(st_r.z1, st_p.z1) and np.array_equal(st_r.z2, st_p.z2), f"{tier} merge z mismatch"
            assert np.array_equal(st_r.CNT, st_p.CNT), f"{tier} incremental CNT mismatch"
            assert np.allclose(st_r.BP, st_p.BP, rtol=1e-10, atol=1e-10), f"{tier} incremental BP mismatch"
            assert np.allclose(st_r.SY, st_p.SY, rtol=1e-10, atol=1e-10), f"{tier} incremental SY mismatch"
            assert np.allclose(st_r.SE, st_p.SE, rtol=1e-10, atol=1e-10), f"{tier} incremental SE mismatch"
            assert np.allclose(st_r.NS, st_p.NS, rtol=1e-10, atol=1e-10), f"{tier} incremental NS mismatch"
            assert np.allclose(st_r.MK, st_p.MK, rtol=1e-10, atol=1e-10), f"{tier} incremental MK mismatch"

            # kNN merge round parity
            nm_r2, dmf_r2, _, _ = rs.merge_round(use_knn=True)
            nm_p2, dmf_p2 = E.merge_round(nd_p, st_p, P, use_knn=True, verbose=False)
            assert nm_r2 == nm_p2, f"{tier} knn merge nm: {nm_r2} != {nm_p2}"
            assert abs(dmf_r2 - dmf_p2) < 1e-5 * max(abs(dmf_p2), 1.0), f"{tier} knn merge dF: {dmf_r2} vs {dmf_p2}"
            rs.copy_z_to(st_r)
            assert np.array_equal(st_r.z1, st_p.z1) and np.array_equal(st_r.z2, st_p.z2), f"{tier} knn z mismatch"

    # mix_depth_gain parity
    rng = np.random.default_rng(17)
    ym = rng.poisson(20.0, size=(80, 4)).astype(np.float64)
    em = np.full((80, 4), 10.0, dtype=np.float64)
    ina = np.zeros(80, dtype=np.bool_)
    ina[:25] = True
    gr_m = RB.rust_mix_depth_gain(ym, em, ina, 12.0, 30)
    gp_m = float(E._mix_depth_gain(ym, em, ina, 12.0, 30))
    assert abs(gr_m - gp_m) < 1e-10, f"mix_depth_gain mismatch: {gr_m} vs {gp_m}"

    # c19 S=8 rank1 _merge_depth_cost bit-exact parity (incl. positional offset, sample-island saturation & skip bound)
    rng8 = np.random.default_rng(2026)
    M_pairs = 40
    S8 = 8
    SY8 = rng8.gamma(2.0, 300.0, size=(2 * M_pairs, S8))
    SE8 = rng8.uniform(50.0, 500.0, size=(2 * M_pairs, S8))
    # Inject sample-island outliers & near-zero low-depth samples + shared offsets
    for i in range(M_pairs):
        a, b = 2 * i, 2 * i + 1
        if i % 3 == 0:
            # shared positional offset (factor 1.8) + 2 outlier samples
            SY8[b] = SY8[a] * (SE8[b] / SE8[a]) * 1.8
            SY8[b, 0] *= 0.01
            SY8[b, 3] *= 15.0
        elif i % 3 == 1:
            # identical profile with 1 extreme outlier
            SY8[b] = SY8[a] * (SE8[b] / SE8[a])
            SY8[b, 7] *= 50.0
    NS8 = rng8.uniform(1.0, 100.0, size=2 * M_pairs)
    BP8 = rng8.uniform(5e3, 4e6, size=2 * M_pairs)
    s0d8 = np.full(S8, 1.5, dtype=np.float64)
    pa8 = np.arange(0, 2 * M_pairs, 2, dtype=np.int64)
    pb8 = np.arange(1, 2 * M_pairs, 2, dtype=np.int64)
    icap8 = rng8.uniform(14.0, 60.0, size=M_pairs)
    for rank1_flag in (False, True):
        for oth8 in (np.full(M_pairs, -np.inf), rng8.uniform(-20.0, 20.0, size=M_pairs)):
            cd_r = RB.rust_merge_depth_cost_batch(
                pa8, pb8, SY8, SE8, NS8, BP8, s0d8, P.alpha, P.sys_depth ** 2, P.depth_neff_cap,
                icap8, rank1_flag, oth8,
            )
            cd_p = E._merge_depth_cost(
                pa8, pb8, SY8, SE8, NS8, BP8, s0d8, P.alpha, P.sys_depth ** 2, P.depth_neff_cap,
                icap8, rank1_flag, oth8,
            )
            # Where oth >= 0 or cd >= -oth (skip bound), both skip and return the same huge/skipped value
            fin = np.isfinite(cd_p) & (cd_p < 1e8)
            assert np.array_equal(fin, np.isfinite(cd_r) & (cd_r < 1e8)), (
                f"rank1={rank1_flag} skip mask mismatch"
            )
            if fin.any():
                max_diff = float(np.max(np.abs(cd_r[fin] - cd_p[fin])))
                assert max_diff < 1e-10, f"rank1={rank1_flag} S=8 merge_depth_cost max_diff={max_diff}"


def test_walk_tracer_and_orf_parity():
    # Use baseline solver fixture so cook2024 retains zero-depth contigs that exercise c28 skip_zero_depth
    P = E.Params(bucket_solver=False, s1_knn_seq_guard=False)
    for tier in ("cook2024", "tiny_4s"):
        g = GR.load_named(tier, verbose=False, backend="rust")
        ba, bb, bo, _ = OV.find_bridges_for(g, P, verbose=False, backend="rust")
        g.attach_bridges(ba, bb, bo)
        f = FT.load_features(g, verbose=False, backend="rust")
        nd = E.prepare(g, f, P, verbose=False, backend="rust")
        st = E.solve(nd, P, phaser=PH.PhaseIndex(g), verbose=False, backend="rust")
        from .run import polymer_members
        _, members, _, _ = polymer_members(st, P)
        # every join policy, then the c28 readout rules (F3 X-nodes / F5 bridge spans / F6 zero depth) alone and as
        # shipped (engine.Params walk_* defaults)
        c28 = dict(xnode_span=P.walk_xnode_span, bridge_span=P.walk_bridge_span, skip_zero_depth=P.walk_skip_zero_depth)
        w23 = dict(bridge_total_links=P.walk_bridge_total_links, repeat_bubble_guard=P.walk_repeat_bubble_guard)
        configs = [dict(join_policy=pol) for pol in WK.JOIN_POLICIES] + [
            dict(join_policy="spanned", xnode_span=True), dict(join_policy="spanned", bridge_span=True),
            dict(join_policy="spanned", skip_zero_depth=True), dict(join_policy="spanned", **c28),
            dict(join_policy="spanned", xnode_full=True), dict(join_policy="spanned", xnode_full=True, **c28),
            dict(join_policy="spanned", xnode_full=2, **c28),
            dict(join_policy="spanned", xnode_full=2, **c28, **w23)]
        fired = Counter()
        for kw in configs:
            tr_r = WK.WalkTracer(g, backend="rust")
            tr_p = WK.WalkTracer(g, backend="python")
            wr = WK.trace_walks(g, members, tracer=tr_r, backend="rust", **kw)
            wp = WK.trace_walks(g, members, tracer=tr_p, backend="python", **kw)
            assert set(wr) == set(wp)
            for bn in sorted(wr):
                assert wr[bn] == wp[bn], f"{tier} {kw} bin={bn}: walk mismatch ({len(wr[bn])} vs {len(wp[bn])})"
            assert dict(tr_r.stats) == dict(tr_p.stats), (
                f"{tier} {kw}: stats mismatch rust={dict(tr_r.stats)} vs py={dict(tr_p.stats)}"
            )
            fired.update({k: v for k, v in tr_p.stats.items()
                          if k in ("xnodes", "skip_zero_depth", "stop_bridge_unspanned", "join_refused_bridge",
                                   "xnodes_full", "xnode_spanned", "stop_xnode_foreign", "stop_xnode_unspanned")})
        # the new rules must actually fire on DEV graphs, or the parity above proves nothing about them
        assert fired["xnodes"] > 0 and fired["skip_zero_depth"] > 0, f"{tier}: c28 walk rules never fired {fired}"
        assert fired["xnodes_full"] > 0, f"{tier}: c38 full-graph X-nodes never found {fired}"
        print(f"  {tier} c28 walk-rule firings: {dict(fired)}", flush=True)
    # 6-frame ORF coding_fraction parity
    rng = np.random.default_rng(99)
    seqs = ["".join(rng.choice(list("ACGT"), size=L)) for L in (150, 500, 3000, 12000)]
    cf_r = RF.coding_fraction(seqs, 100, backend="rust")
    cf_p = RF.coding_fraction(seqs, 100, backend="python")
    assert abs(cf_r - cf_p) < 1e-12, f"coding_fraction mismatch: {cf_r} vs {cf_p}"


def test_end_to_end_solve_parity_and_c58_determinism():
    """Verify 100% bit-exact Rust == Python (dz1=dz2=0) at 1T & 8T across ALL 4 DEV tiers + #C58 determinism."""
    P = E.Params()
    prev_t = os.environ.get("BM_ONEPHASE_THREADS")
    forced_vetoes = 0
    try:
        for tier in ("cook2024", "tiny_4s", "xk_micro_S1", "xk_micro_S4"):
            g = GR.load_named(tier, verbose=False, backend="rust")
            ba, bb, bo, _ = OV.find_bridges_for(g, P, verbose=False, backend="rust")
            g.attach_bridges(ba, bb, bo)
            f = FT.load_features(g, verbose=False, backend="rust")
            up = MT.default_uemb_path(tier)
            uemb = MT.load_uemb(g, up) if up is not None and up.is_file() else None
            nd_r = E.prepare(g, f, P, verbose=False, uemb=uemb, backend="rust")
            nd_p = E.prepare(g, f, P, verbose=False, uemb=uemb, backend="python")
            ph = PH.PhaseIndex(g)

            os.environ["BM_ONEPHASE_THREADS"] = "8"
            s_r10 = E.solve(nd_r, P, phaser=ph, verbose=False, backend="rust")
            if tier == "cook2024":
                # #C58 2-run bit-exact multi-core determinism check
                s_r10_b = E.solve(nd_r, P, phaser=ph, verbose=False, backend="rust")
                assert np.array_equal(s_r10.z1, s_r10_b.z1) and np.array_equal(s_r10.z2, s_r10_b.z2), (
                    "Multi-core Rust solve not deterministic!"
                )
            os.environ["BM_ONEPHASE_THREADS"] = "1"
            s_r1 = E.solve(nd_r, P, phaser=ph, verbose=False, backend="rust")
            s_p = E.solve(nd_p, P, phaser=ph, verbose=False, backend="python")

            assert np.array_equal(s_r10.z1, s_r1.z1) and np.array_equal(s_r10.z2, s_r1.z2), (
                f"{tier} 8T vs 1T thread-invariance mismatch: "
                f"{(s_r10.z1 != s_r1.z1).sum()} z1 diffs, {(s_r10.z2 != s_r1.z2).sum()} z2 diffs"
            )
            assert np.array_equal(s_r1.z1, s_p.z1) and np.array_equal(s_r1.z2, s_p.z2), (
                f"{tier} Rust vs Python end-to-end z mismatch: "
                f"{(s_r1.z1 != s_p.z1).sum()} z1 diffs, {(s_r1.z2 != s_p.z2).sum()} z2 diffs"
            )
            # c28 collision veto of the final bridge V-cycle: same decisions on both backends
            for key in ("bridge_final_merges", "bridge_merge_vetoed"):
                assert nd_r.calib.get(key) == nd_p.calib.get(key), (
                    f"{tier} {key}: rust {nd_r.calib.get(key)} vs python {nd_p.calib.get(key)}")
            print(f"  {tier} bridge_final_merges={nd_p.calib.get('bridge_final_merges')} "
                  f"vetoed={nd_p.calib.get('bridge_merge_vetoed')}", flush=True)
            if tier in ("cook2024", "tiny_4s"):
                # DEV never trips the 0.05 veto: lim = 0 (any duplication rise) makes both backends take vetoes
                P0 = dataclasses.replace(P, bridge_merge_dup_veto=0.0, bucket_solver=False)
                nd_r0 = E.prepare(g, f, P0, verbose=False, uemb=uemb, backend="rust")
                nd_p0 = E.prepare(g, f, P0, verbose=False, uemb=uemb, backend="python")
                s_r0 = E.solve(nd_r0, P0, phaser=ph, verbose=False, backend="rust")
                s_p0 = E.solve(nd_p0, P0, phaser=ph, verbose=False, backend="python")
                assert np.array_equal(s_r0.z1, s_p0.z1) and np.array_equal(s_r0.z2, s_p0.z2), (
                    f"{tier} veto lim=0: {(s_r0.z1 != s_p0.z1).sum()} z1 diffs, {(s_r0.z2 != s_p0.z2).sum()} z2 diffs")
                nv_r, nv_p = nd_r0.calib.get("bridge_merge_vetoed"), nd_p0.calib.get("bridge_merge_vetoed")
                assert nv_r == nv_p, f"{tier} veto lim=0: vetoed rust {nv_r} vs python {nv_p}"
                forced_vetoes += nv_p
                print(f"  {tier} veto lim=0: vetoed={nv_p} merges={nd_p0.calib.get('bridge_final_merges')}",
                      flush=True)
    finally:
        if prev_t is None:
            os.environ.pop("BM_ONEPHASE_THREADS", None)
        else:
            os.environ["BM_ONEPHASE_THREADS"] = prev_t
    # the veto path must actually take decisions in the forced arms (cook2024 does; tiny_4s merges never collide)
    assert forced_vetoes > 0, "veto lim=0 never fired: its Rust == Python parity is untested"


# ---------------------------------------------------------------------------------------------- c36: DEV-20 tiers
# Audit #13 P0: the four DEV-4 tiers passed while p2q, mousegut_S3, jin8 and jin12 diverged.  Causes (all Rust-side):
#   * _pair_terms dots: NumPy forms (SPg[a] * SPg[b]).sum(1) (and the Zh dot) in float32 with its pairwise sum;
#     Rust summed exact f64 products (|d c_seq| up to 5.8e-4 -> greedy merge order flips at the first kNN round).
#   * cluster_beta = beta0 + beta1 * (lam.sum(1) * kfrac) with NumPy's pairwise S-sum; Rust re-associated (1 ULP).
#   * SCG dupA / dupB / dupAB = np.maximum(MK - thr, 0).sum(1) (pairwise over markers); Rust summed sequentially.
#   * recompute_stats: ra = shr.mean(1) is a pairwise sum over S, which differs from a sequential one from S = 8 on
#     (jin8, jin12, xk_S12): NS / SN / SC / SZ drifted by ULPs and every fine sweep from level 2 on flipped pair moves.
#   * kNN md2 = (md_s * md_s).sum(1) (pairwise from S = 8); prepare's pglob / sp_u divide (Rust multiplied by 1/x).
#   * _seq_node_cost's Numba dot `dot += float(a) * float(b)` over float32 arrays: Numba's float() keeps float32, so
#     every product is rounded to f32 and summed in f64, sequentially (Rust used exact f64 products in 4 lanes).  The
#     ~1e-8 cost difference broke exact ties between identical 1-bp unitigs at level 0 of xk_S12 (cross-kingdom,
#     S = 12); singleton SPg is seeded with recompute_stats' formula, not copied from sp_u.
#   * kNN: np.argpartition breaks exact distance ties at the k-th boundary its own way (introselect); Rust keeps a
#     running top-k and, for rows where a tie straddles the boundary, rebuilds the row and runs a port of NumPy's
#     introselect (xk_S12: 1 of 268,400 candidate pairs differed before).
#   * copy_absorb_round applied all absorptions through one simultaneous map; Python rewrites memberships one
#     absorption at a time (tiny_4s, seed 7: one z2).
# The checks below are bit-exact (no tolerances); each tier is skipped when its DEV-20 graph is not mounted.
DEV20_GRAPHS = os.environ.get("DEV20_GRAPHS", os.path.join(os.environ.get("BM_DATA_DIR", "data"), "tiers/DEV20/graphs"))
DEV20_PARITY_TIERS = ("p2q", "mousegut_S3", "jin8", "jin12", "xk_S12")


def test_numba_float32_product_semantics():
    """bm-onephase mirrors Numba's `float(f32) * float(f32)` as an f32 product added to an f64 sum (dot_f32_to_f64).
    If a Numba upgrade changes that typing, engine._seq_node_cost changes and the Rust fine sweep must follow."""
    import numba as nb

    @nb.njit(cache=False)
    def _dot(a, b):
        d = 0.0
        for j in range(a.shape[0]):
            d += float(a[j]) * float(b[j])
        return d

    rng = np.random.default_rng(3)
    a = rng.random(136).astype(np.float32)
    b = rng.random(136).astype(np.float32)
    ref = 0.0
    for j in range(136):
        ref += float(a[j] * b[j])          # numpy float32 product, then f64 accumulation
    exact = 0.0
    for j in range(136):
        exact += float(a[j]) * float(b[j])  # exact f64 products (what Rust must NOT do)
    assert _dot(a, b) == ref, "Numba float32 product semantics changed: update solver.rs dot_f32_to_f64"
    assert ref != exact


def _dev20_inputs(tier: str, P: "E.Params"):
    """(g, nd_rust, nd_python, phaser) of a DEV-20 tier exactly as run.py loads it per backend, or None."""
    from pathlib import Path
    gdir = Path(DEV20_GRAPHS) / tier
    up = Path(DEV20_GRAPHS) / f"{tier}.uemb.bin"
    if not (gdir / "unitig_graph.gfa").is_file() or not up.is_file():
        print(f"SKIP  {tier}: {gdir} not mounted", flush=True)
        return None
    g = GR.load_named(str(gdir), verbose=False, backend="rust")
    ba, bb, bo, _ = OV.find_bridges(g, p_min=P.bridge_p_min, verbose=False, backend="rust")
    g.attach_bridges(ba, bb, bo)
    uemb = MT.load_uemb(g, up)
    nd_r = E.prepare(g, FT.load_features(g, verbose=False, backend="rust"), P, verbose=False, uemb=uemb,
                     backend="rust")
    nd_p = E.prepare(g, FT.load_features(g, verbose=False, backend="python"), P, verbose=False, uemb=uemb,
                     backend="python")
    return g, nd_r, nd_p, PH.PhaseIndex(g)


def _bit_equal(a, b) -> bool:
    a, b = np.asarray(a), np.asarray(b)
    return a.shape == b.shape and np.array_equal(a, b, equal_nan=a.dtype.kind == "f")


def test_numpy_argpartition_port():
    """kNN tie rows use bm-onephase's port of NumPy's float32 introselect: same permutation as np.argpartition on
    rows full of exact ties (xk_S12 has identical polymers), for the kth values the kNN uses and the edge cases."""
    rng = np.random.default_rng(11)
    n_case = 0
    for n in (2, 3, 5, 9, 17, 64, 200, 1000, 5000, 40000):
        for kth in sorted({0, 1, 2, 3, 8, 18, n // 2, n - 2, n - 1}):
            if not 0 <= kth < n:
                continue
            for levels in (3, 50, 0):
                v = (rng.integers(0, levels, n) if levels else rng.random(n)).astype(np.float32)
                if n > 10:
                    v[rng.integers(0, n)] = np.float32(1e9)
                ref = np.argpartition(v, kth)
                got = RB.rust_argpartition_f32(v, kth)
                assert np.array_equal(ref, got), f"argpartition port differs: n={n} kth={kth} levels={levels}"
                n_case += 1
    assert n_case > 200


def test_copy_absorb_seed7_tiny_4s():
    """copy_absorb_round rewrites memberships one absorption at a time (a node shared by two absorbed guests ends as
    (h1, h2)); tiny_4s at seed 7 is the DEV case where a simultaneous map differed (one z2).  Rust 1T == Python."""
    P = E.Params()
    P.seed = 7
    g = GR.load_named("tiny_4s", verbose=False, backend="rust")
    ba, bb, bo, _ = OV.find_bridges(g, p_min=P.bridge_p_min, verbose=False, backend="rust")
    g.attach_bridges(ba, bb, bo)
    up = MT.default_uemb_path("tiny_4s")
    uemb = MT.load_uemb(g, up) if up is not None and up.is_file() else None
    nd_r = E.prepare(g, FT.load_features(g, verbose=False, backend="rust"), P, verbose=False, uemb=uemb, backend="rust")
    nd_p = E.prepare(g, FT.load_features(g, verbose=False, backend="python"), P, verbose=False, uemb=uemb,
                     backend="python")
    ph = PH.PhaseIndex(g)
    prev_t = os.environ.get("BM_ONEPHASE_THREADS")
    try:
        os.environ["BM_ONEPHASE_THREADS"] = "1"
        s_r = E.solve(nd_r, P, phaser=ph, verbose=False, backend="rust")
    finally:
        if prev_t is None:
            os.environ.pop("BM_ONEPHASE_THREADS", None)
        else:
            os.environ["BM_ONEPHASE_THREADS"] = prev_t
    s_p = E.solve(nd_p, P, phaser=ph, verbose=False, backend="python")
    assert nd_r.calib.get("copy_absorbed") == nd_p.calib.get("copy_absorbed")
    assert _bit_equal(s_r.z1, s_p.z1) and _bit_equal(s_r.z2, s_p.z2), (
        f"tiny_4s seed 7: {(s_r.z1 != s_p.z1).sum()} z1 / {(s_r.z2 != s_p.z2).sum()} z2 diffs")


def test_dev20_prepare_and_stats_bit_exact():
    """prepare() per backend and, after one Python level, the solver statistics and every merge_round pair term
    (graph + kNN candidates) are bit-identical between Rust and Python on all four DEV-20 parity tiers."""
    P = E.Params()
    for tier in DEV20_PARITY_TIERS:
        inp = _dev20_inputs(tier, P)
        if inp is None:
            continue
        g, nd_r, nd_p, _ = inp
        for k in ("length", "y", "E", "tnf_n", "sp_u", "pglob", "mu0", "s0d", "pen_new_d", "adj_ptr", "adj_end",
                  "adj_w", "mk_ptr", "mk_id", "mk_w", "emb_u", "emb_w", "is_branched"):
            assert _bit_equal(getattr(nd_r, k), getattr(nd_p, k)), f"{tier}: prepare().{k} differs by backend"
        assert nd_r.h_c0 == nd_p.h_c0 and nd_r.h_c1 == nd_p.h_c1 and nd_r.emb_c0 == nd_p.emb_c0
        # one Python level (fine sweeps + graph merges) gives a state with shared pairs and multi-member polymers
        st = E.State(z1=np.arange(nd_p.n, dtype=np.int64), z2=np.full(nd_p.n, -1, np.int64), G=nd_p.n + 1024)
        E._rebuild_fork_bubbles(st, nd_p.n)
        E.recompute_stats(nd_p, st, P)
        rng = np.random.default_rng(P.seed)
        E.run_levels(nd_p, st, P, rng, 2, False, 0.0)
        E.recompute_stats(nd_p, st, P)
        assert int(((st.z2 >= 0) & (st.z2 != st.z1)).sum()) > 0, f"{tier}: no shared pairs to test"
        with RB.RustSolver(nd_p, P, threads=4) as rs:
            rs.sync_z_from_py(st.z1.copy(), st.z2.copy(), recompute=True)
            sr = E.State(z1=None, z2=None, G=st.G)
            rs.copy_summary_to(sr)
            for k in ("CNT", "BP", "SY", "SE", "NS", "MK"):
                assert _bit_equal(getattr(sr, k), getattr(st, k)), f"{tier}: recompute {k} differs"
            seq = rs.debug_seq_stats()
            for k in ("SC", "SN", "SPg", "SW", "beta", "SHR") + (("SZ", "Zh") if nd_p.emb_active else ()):
                assert _bit_equal(seq[k], getattr(st, k)), f"{tier}: recompute {k} differs"
            for use_knn in (False, True):
                R = rs.debug_merge_terms(use_knn)
                pa, pb, gain, gain_b, openv, nknn = E._merge_candidates(nd_p, st, P, use_knn)
                T = E._pair_terms(nd_p, st, P, pa, pb, gain, gain_b, openv)
                dF = (T["cd"] + T["c_seq"] + T["cs"] + T["size"] + T["copen"] + T["hetc"] - P.kappa
                      + P.knn_tau * T["knn_only"])
                assert R["nknn"] == nknn and _bit_equal(R["pa"], pa) and _bit_equal(R["pb"], pb), (
                    f"{tier} knn={use_knn}: candidates differ ({len(R['pa'])} vs {len(pa)})")
                py = {"gain": gain, "gain_b": gain_b, "df": dF, **{k: T[k] for k in ("cd", "c_seq", "cs", "size",
                                                                                     "copen", "hetc", "max_bp_pair")}}
                for k, v in py.items():
                    bad = int((R[k] != v).sum())
                    assert bad == 0, f"{tier} knn={use_knn}: term {k} differs on {bad}/{len(v)} pairs"


DEV20_WALK_TIERS = ("mbarc26_shuf", "jin12")


def test_dev20_walk_parity():
    """c38: walks (as shipped, and with the full-graph X-node gate) are identical by backend on the Rust solve of
    two DEV-20 tiers where X-node misjoins were counted (c27: jin12), and the gate fires."""
    P = E.Params()
    for tier in DEV20_WALK_TIERS:
        inp = _dev20_inputs(tier, P)
        if inp is None:
            continue
        g, nd_r, _, ph = inp
        st = E.solve(nd_r, P, phaser=ph, verbose=False, backend="rust")
        from .run import polymer_members
        _, members, _, _ = polymer_members(st, P)
        c28 = dict(xnode_span=P.walk_xnode_span, bridge_span=P.walk_bridge_span, skip_zero_depth=P.walk_skip_zero_depth)
        for kw in (dict(join_policy="spanned", **c28), dict(join_policy="spanned", xnode_full=1, **c28),
                   dict(join_policy="spanned", xnode_full=2, **c28)):
            tr_r = WK.WalkTracer(g, backend="rust")
            tr_p = WK.WalkTracer(g, backend="python")
            wr = WK.trace_walks(g, members, tracer=tr_r, backend="rust", **kw)
            wp = WK.trace_walks(g, members, tracer=tr_p, backend="python", **kw)
            assert set(wr) == set(wp) and all(wr[b] == wp[b] for b in wr), f"{tier} {kw}: walks differ by backend"
            assert dict(tr_r.stats) == dict(tr_p.stats), f"{tier} {kw}: stats {dict(tr_r.stats)} vs {dict(tr_p.stats)}"
            if kw.get("xnode_full"):
                assert tr_p.stats["xnodes_full"] > 0, f"{tier}: no full-graph X-nodes"
            print(f"  {tier} {sorted(kw)}: {sum(len(v) for v in wp.values())} walks, "
                  f"xnodes_full={tr_p.stats['xnodes_full']} spanned={tr_p.stats['xnode_spanned']} "
                  f"foreign={tr_p.stats['stop_xnode_foreign']} unspanned={tr_p.stats['stop_xnode_unspanned']}", flush=True)


def test_dev20_end_to_end_solve_parity():
    """E.solve: Rust at 1 and 8 threads == Python (z1, z2, fork bubbles) on p2q, mousegut_S3, jin8, jin12, xk_S12
    (S = 2, 3, 8, 12, 12; rank-1 merges from S = 5), each backend on its own features and prepare()."""
    P = E.Params()
    prev_t = os.environ.get("BM_ONEPHASE_THREADS")
    try:
        for tier in DEV20_PARITY_TIERS:
            inp = _dev20_inputs(tier, P)
            if inp is None:
                continue
            _, nd_r, nd_p, ph = inp
            os.environ["BM_ONEPHASE_THREADS"] = "8"
            s8 = E.solve(nd_r, P, phaser=ph, verbose=False, backend="rust")
            os.environ["BM_ONEPHASE_THREADS"] = "1"
            s1 = E.solve(nd_r, P, phaser=ph, verbose=False, backend="rust")
            sp = E.solve(nd_p, P, phaser=ph, verbose=False, backend="python")
            for lab, s in (("8T", s8), ("1T", s1)):
                assert _bit_equal(s.z1, sp.z1) and _bit_equal(s.z2, sp.z2), (
                    f"{tier} Rust {lab} vs Python: {(s.z1 != sp.z1).sum()} z1 / {(s.z2 != sp.z2).sum()} z2 diffs")
                assert _bit_equal(s.fb_v1, sp.fb_v1) and _bit_equal(s.fb_v2, sp.fb_v2), f"{tier} {lab}: forks differ"
            for k in ("completion_merges", "copy_absorbed", "bridge_final_merges"):
                assert nd_r.calib.get(k) == nd_p.calib.get(k), (
                    f"{tier} calib {k}: rust {nd_r.calib.get(k)} vs python {nd_p.calib.get(k)}")
    finally:
        if prev_t is None:
            os.environ.pop("BM_ONEPHASE_THREADS", None)
        else:
            os.environ["BM_ONEPHASE_THREADS"] = prev_t


C37_WEAK_PE_TIERS = ("mousegut_S3", "marine_S1")


def test_c37_weak_pe_parity():
    """c37 (6bd62df6's test, weak_pe cases): E.solve Rust at 1 and 8 threads == Python (z1, z2, forks, completion /
    copy-absorb / bridge counts) with the opt-in weak_pe adjacency (built in Python, handed to the Rust solver)."""
    prev_t = os.environ.get("BM_ONEPHASE_THREADS")
    try:
        for tier in C37_WEAK_PE_TIERS:
            P = E.Params(weak_pe=True)
            inp = _dev20_inputs(tier, P)
            if inp is None:
                continue
            _, nd_r, nd_p, ph = inp
            assert (nd_r.calib.get("weak_pe") or {}).get("n_weak", 0) > 0, f"{tier}: weak_pe added no link (vacuous)"
            os.environ["BM_ONEPHASE_THREADS"] = "8"
            s8 = E.solve(nd_r, P, phaser=ph, verbose=False, backend="rust")
            os.environ["BM_ONEPHASE_THREADS"] = "1"
            s1 = E.solve(nd_r, P, phaser=ph, verbose=False, backend="rust")
            sp = E.solve(nd_p, P, phaser=ph, verbose=False, backend="python")
            for lab, s in (("8T", s8), ("1T", s1)):
                assert _bit_equal(s.z1, sp.z1) and _bit_equal(s.z2, sp.z2), (
                    f"{tier} weak_pe Rust {lab} vs Python: {(s.z1 != sp.z1).sum()} z1 / {(s.z2 != sp.z2).sum()} z2")
                assert _bit_equal(s.fb_v1, sp.fb_v1) and _bit_equal(s.fb_v2, sp.fb_v2), f"{tier} {lab}: forks differ"
            for k in ("completion_merges", "copy_absorbed", "bridge_final_merges"):
                assert nd_r.calib.get(k) == nd_p.calib.get(k), (
                    f"{tier} calib {k}: rust {nd_r.calib.get(k)} vs python {nd_p.calib.get(k)}")
    finally:
        if prev_t is None:
            os.environ.pop("BM_ONEPHASE_THREADS", None)
        else:
            os.environ["BM_ONEPHASE_THREADS"] = prev_t


# c39 end-to-end readout cases (run.py CLI, default Params): (name, --tier, run.py args, firing check on the manifest)
C32_SIM = os.environ.get("C32_DIP05_GRAPH",
                         os.path.join(os.environ.get("BM_DATA_DIR", "data"), "runs/c32_nonhaploid/sim/dip05/v3_graph"))


def _fires_diploid(m):
    rf = m["replicon_filter"]
    return (sum(v["diploid"] for v in rf["nonhaploid"].values()) >= 1
            and sum(j["joined"] for j in rf.get("diploid_joins", [])) >= 1), "diploid signature + sibling join"


def _fires_diploid_only(m):
    rf = m["replicon_filter"]
    return sum(v["diploid"] for v in rf["nonhaploid"].values()) >= 1, "diploid signature"


def _fires_circle(m):
    return sum(1 for b in m["bins"] if b.startswith("ns1circ")) >= 1, "ns1circ bins"


def _fires_xnode(m):
    ws = m["walk_stats"]
    return ws.get("xnodes_full", 0) > 0 and ws.get("stop_xnode_foreign", 0) > 0, "evidence-mode X-node stops"


C39_E2E_CASES = (
    ("dip05_sim", C32_SIM, ["--seed", "1234", "--no-uemb"], _fires_diploid_only),
    ("dip05_sim_nobkt", C32_SIM, ["--seed", "1234", "--no-uemb", "--set", "bucket_solver=false"], _fires_diploid),
    ("plant_S4", "plant_S4", ["--seed", "1234"], _fires_circle),
    ("jin12", "jin12", ["--seed", "1234"], _fires_xnode),
)


def _run_cli(tier_arg, args, out, backend, threads):
    """run.py on one tier into out; -> (contigs.paths.tsv bytes hash, kept_bins hash, shards hash, manifest)."""
    import hashlib
    import json
    import subprocess
    import sys
    from pathlib import Path
    code = Path(__file__).resolve().parents[1]  # the python/ folder
    env = {**os.environ, "BM_ONEPHASE_THREADS": str(threads), "PYTHONPATH": str(code)}
    env.pop("PYTHONHASHSEED", None)
    cmd = [sys.executable, "-m", "opus_onephase.run", "--tier", tier_arg, "--out", str(out),
           "--backend", backend] + args
    r = subprocess.run(cmd, cwd=code, env=env, capture_output=True, text=True)
    assert r.returncode == 0, f"{' '.join(cmd)}: rc {r.returncode}\n{r.stdout[-2000:]}\n{r.stderr[-2000:]}"

    def tree(d):
        h = hashlib.sha256()
        for f in sorted(Path(d).glob("*")) if Path(d).is_dir() else []:
            h.update(f.name.encode() + b"\0" + f.read_bytes())
        return h.hexdigest()
    m = json.loads((Path(out) / "unified_manifest.json").read_text())
    return (hashlib.sha256((Path(out) / "contigs.paths.tsv").read_bytes()).hexdigest(), tree(Path(out) / "kept_bins"),
            tree(Path(out) / "unbinned_shards"), m)


def test_c39_readout_end_to_end_parity():
    """c39: run.py end to end, Rust at 1 and 8 threads == Python (contigs.paths.tsv, kept_bins/ and unbinned_shards/
    bytes, gate reasons) where the readout additions fire: c32 diploid signature + sibling join (c32's 0.5 %-het
    M. restricta sim), c37 one-contig circle bins (plant_S4), c38 evidence-mode full-graph X-node stops (jin12).
    Each case asserts its rule actually fired (a parity test on a silent rule would be vacuous)."""
    import tempfile
    from pathlib import Path
    with tempfile.TemporaryDirectory(prefix="c39_e2e_") as td:
        for name, tier, args, fires in C39_E2E_CASES:
            tier_arg = tier if tier.startswith("/") else str(Path(DEV20_GRAPHS) / tier)
            if not (Path(tier_arg) / "unitig_graph.gfa").is_file():
                print(f"SKIP  {name}: {tier_arg} not mounted", flush=True)
                continue
            if not tier.startswith("/"):
                args = args + ["--uemb-path", str(Path(DEV20_GRAPHS) / f"{tier}.uemb.bin")]
            res = {lab: _run_cli(tier_arg, args, Path(td) / f"{name}_{lab}", be, th)
                   for lab, be, th in (("rs1", "rust", 1), ("rs8", "rust", 8), ("py", "python", 4))}
            ok, what = fires(res["py"][3])
            assert ok, f"{name}: {what} did not fire"
            reasons = {lab: {b: v.get("reason") for b, v in r[3]["parked_shards"].items()} for lab, r in res.items()}
            for lab in ("rs1", "rs8"):
                assert res[lab][3].get("libbm_onephase_sha256"), f"{name} {lab}: Rust backend not active"
                assert res[lab][:3] == res["py"][:3], f"{name}: Rust {lab} output differs from Python"
                assert reasons[lab] == reasons["py"], f"{name}: Rust {lab} gate reasons differ from Python"
                assert res[lab][3]["replicon_filter"].get("shatter_exempt") == \
                    res["py"][3]["replicon_filter"].get("shatter_exempt"), f"{name} {lab}: shatter record differs"
            print(f"      {name}: {what} fired; paths {res['py'][0][:12]} kept {res['py'][1][:12]} identical by backend",
                  flush=True)




def test_c1p_readpath_walk_rust_parity():
    """Verify 0-ULP Rust walks.rs == Python walks.py parity when ReadPathBundle links + triplets resolve an X-node."""
    from . import graph as GR, walks as W, readpath_gc as RP
    # Build a synthetic 2x2 X-node repeat: (u0 -> u2 -> u1) and (u3 -> u2 -> u4)
    # with zero pe95 links, resolved strictly by ReadPathBundle links + exact triplets!
    k = 21
    def mk_seq(seed, n):
        rng = np.random.default_rng(seed)
        return "".join("ACGT"[i] for i in rng.integers(0, 4, n))
    s2 = mk_seq(2, 120)
    s0 = mk_seq(0, 400) + s2[:k - 1]
    s1 = s2[-(k - 1):] + mk_seq(1, 400)
    s3 = mk_seq(3, 400) + s2[:k - 1]
    s4 = s2[-(k - 1):] + mk_seq(4, 400)
    seqs = [s0, s1, s2, s3, s4]
    raw = "".join(seqs).encode("ascii")
    so = np.zeros(6, np.int64)
    for i, sq in enumerate(seqs):
        so[i + 1] = so[i] + len(sq)
    lens = np.array([len(x) for x in seqs], dtype=np.int32)
    kc = np.array([[10.0], [10.0], [20.0], [10.0], [10.0]], dtype=np.float32)
    E = (lens - (k - 1)).astype(np.float64)[:, None]
    y = (E * kc).astype(np.float64)
    g = GR.Graph(
        name="syn_c1p", src="", k=k, S=1, n=5,
        uid=np.arange(5, dtype=np.int64),
        length=lens, seq_off=so, seq_buf=raw,
        y=y, E=E, kmer_cov=kc, reads=y.copy(),
        gfa_a=np.array([1, 7, 5, 5], dtype=np.int32),
        gfa_b=np.array([4, 4, 2, 8], dtype=np.int32),
        pe_a=np.zeros(0, dtype=np.int32),
        pe_b=np.zeros(0, dtype=np.int32),
        pe_w=np.zeros((0, 1), dtype=np.float32),
        pe_kind=np.zeros(0, dtype=np.int8),
        insert_med=np.array([350.0], dtype=np.float64),
        mean_rl=np.array([150.0], dtype=np.float64),
        bub_left=np.zeros(0, dtype=np.int32),
        bub_right=np.zeros(0, dtype=np.int32),
        bub_v1=np.zeros(0, dtype=np.int32),
        bub_v2=np.zeros(0, dtype=np.int32),
        bub_gnb=np.zeros(0, dtype=np.int32),
        bub_class=np.zeros(0, dtype=np.int8),
        meta={},
    )
    # Triplets pair (end 1 -> u2 -> end 2) with weight 8, and (end 7 -> u2 -> end 8) with weight 7!
    tr_r, tr_in, tr_out, tr_w, tmap = RP._pack_triplets([(2, 1, 2, 8.0), (2, 7, 8, 7.0)])
    g._rp_bundle = RP.ReadPathBundle(
        src="syn",
        rp_a=np.array([1, 7], np.int64),
        rp_b=np.array([2, 8], np.int64),
        rp_w_sum=np.array([8.0, 7.0], np.float64),
        trip_r=tr_r, trip_in=tr_in, trip_out=tr_out, trip_w=tr_w, triplet_map=tmap,
    )
    nodes = np.arange(5, dtype=np.int64)
    copies = np.array([1, 1, 2, 1, 1], dtype=np.int64)
    tr_py = W.WalkTracer(g, backend="python")
    tr_rs = W.WalkTracer(g, backend="rust")
    kw = dict(join_policy="spanned", xnode_span=True, xnode_full=2, bridge_span=True,
              bridge_total_links=True, repeat_bubble_guard=True)
    w_py = tr_py.trace(nodes, copies, **kw)
    w_rs = RB.rust_trace_walks_batch(tr_rs, [("b0", nodes, copies, None)], **kw)["b0"]
    assert w_py == w_rs, f"C1p Rust!=Python walks: py={w_py} rs={w_rs}"
    assert len(w_rs) == 2 and all(len(w) == 3 for w in w_rs), f"expected 2 resolved 3-node walks, got {w_rs}"
    print("PASS  test_c1p_readpath_walk_rust_parity")


if __name__ == "__main__":
    tests = [
        test_rust_lib_loaded_and_abi,
        test_graph_loader_parity_all_4_dev,
        test_tnf_gc_spu_window_parity,
        test_overlaps_and_bridges_parity,
        test_solver_step_by_step_parity,
        test_walk_tracer_and_orf_parity,
        test_end_to_end_solve_parity_and_c58_determinism,
        test_numba_float32_product_semantics,
        test_numpy_argpartition_port,
        test_copy_absorb_seed7_tiny_4s,
        test_dev20_prepare_and_stats_bit_exact,
        test_dev20_end_to_end_solve_parity,
        test_dev20_walk_parity,
        test_c37_weak_pe_parity,
        test_c39_readout_end_to_end_parity,
    ]
    tests.append(test_c1p_readpath_walk_rust_parity)
    for fn in tests:
        fn()
        print(f"PASS  {fn.__name__}", flush=True)
    print(f"ALL {len(tests)}/{len(tests)} RUST PARITY TESTS PASSED.")
