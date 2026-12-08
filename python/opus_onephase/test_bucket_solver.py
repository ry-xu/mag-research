"""Unit tests for Direction #32: Non-Averaging Signature Buckets & Iterative Split/Break-Soup Solver."""
from __future__ import annotations

import numpy as np

from . import bucket_solver as B
from . import engine as E


def _make_synthetic_nd(n: int, lengths: np.ndarray, tnf: np.ndarray,
                       y: np.ndarray, cov_E: np.ndarray,
                       edges=(), emb: np.ndarray | None = None,
                       S: int = 1) -> E.NodeData:
    """Build a minimal valid NodeData directly for physics unit tests."""
    P = E.Params()
    adj_lists = [[] for _ in range(2 * n)]
    for u, su, v, sv, w in edges:
        adj_lists[2 * u + su].append((2 * v + sv, float(w)))
        adj_lists[2 * v + sv].append((2 * u + su, float(w)))
    ptr = np.zeros(2 * n + 1, np.int64)
    ends = []
    ws = []
    for i, lst in enumerate(adj_lists):
        ptr[i] = len(ends)
        for e, w in lst:
            ends.append(e)
            ws.append(w)
    ptr[2 * n] = len(ends)
    adj_end = np.array(ends, np.int64)
    adj_w = np.array(ws, np.float64)
    tnf = tnf.astype(np.float64)
    tnf_n = tnf.sum(1)
    pglob = tnf.sum(0)
    pglob = pglob / max(float(pglob.sum()), 1.0)
    sp_u = np.sqrt((tnf + P.tnf_a0 * pglob[None, :]) / (tnf_n[:, None] + P.tnf_a0)).astype(np.float32)
    M = 4
    mk_ptr = np.zeros(n + 1, np.int64)
    mk_id = np.zeros(0, np.int64)
    mk_w = np.zeros(0, np.float64)
    mk_is_bac = np.array([True, True, False, False])
    mk_is_ar = np.array([False, False, True, True])
    emb_active = emb is not None
    if emb_active:
        emb_u = emb.astype(np.float32)
        emb_w = lengths.astype(np.float64)
        emb_De = emb_u.shape[1]
    else:
        emb_u = np.zeros((n, 1), np.float32)
        emb_w = np.zeros(n, np.float64)
        emb_De = 1
    deg = np.diff(ptr).reshape(n, 2)
    is_branched = (deg[:, 0] > 1) | (deg[:, 1] > 1)
    return E.NodeData(
        n=n, S=S, length=lengths.astype(np.float64),
        y=y.astype(np.float64), E=cov_E.astype(np.float64),
        tnf=tnf, tnf_n=tnf_n, sp_u=sp_u, pglob=pglob,
        mu0=np.full(S, 5.0, np.float64),
        s0d=np.ones(S, np.float64),
        pen_new_d=np.full(n, 1.0, np.float64),
        adj_ptr=ptr, adj_end=adj_end, adj_w=adj_w,
        mk_ptr=mk_ptr, mk_id=mk_id, mk_w=mk_w, M=M,
        mk_is_bac=mk_is_bac, mk_is_ar=mk_is_ar, kfrac=0.9,
        emb_u=emb_u, emb_w=emb_w, emb_De=emb_De,
        emb_c0=300.0, emb_between=0.35, emb_active=emb_active,
        h_c0=35.0, h_c1=0.0018, is_branched=is_branched,
        bub_v1=np.zeros(0, np.int64), bub_v2=np.zeros(0, np.int64),
        calib={},
    )


def test_signature_bucket_unbiased_vs_gray_mud():
    """Pure-genome buckets have near-zero excess H^2/UEMB penalty; two-species gray-mud buckets
    strictly detect internal multimodality even when averaged centroids match."""
    rng = np.random.default_rng(7)
    P = E.Params(bucket_solver=True, bucket_var_weight=1.0)
    pA = rng.dirichlet(np.full(136, 1.5))
    pB = rng.dirichlet(np.full(136, 1.5))
    assert float(1.0 - np.sum(np.sqrt(pA * pB))) > 0.04
    zA = rng.normal(size=32); zA /= np.linalg.norm(zA)
    zB = rng.normal(size=32); zB /= np.linalg.norm(zB)
    if np.dot(zA, zB) > 0.2:
        zB = -zB

    n = 8
    lengths = np.full(n, 50000.0)
    tnf = np.zeros((n, 136))
    emb = np.zeros((n, 32), np.float32)
    for i in range(6):
        tnf[i] = rng.multinomial(50000, pA)
        e = zA + 0.02 * rng.normal(size=32)
        emb[i] = (e / np.linalg.norm(e)).astype(np.float32)
    for i in range(6, 8):
        tnf[i] = rng.multinomial(50000, pB)
        e = zB + 0.02 * rng.normal(size=32)
        emb[i] = (e / np.linalg.norm(e)).astype(np.float32)
    y = np.full((n, 1), 250.0)
    cov_E = np.full((n, 1), 50.0)
    nd = _make_synthetic_nd(n, lengths, tnf, y, cov_E, emb=emb, S=1)
    st = E.State(z1=np.arange(n, dtype=np.int64), z2=np.full(n, -1, np.int64), G=n + 16)
    E._rebuild_fork_bubbles(st, n)
    E.recompute_stats(nd, st, P)
    bs = B.BucketStore(nd, st, P)
    bs.sync_singletons(st)

    bs.merge_buckets(st, 0, [1])
    bs.merge_buckets(st, 2, [3])
    bs.merge_buckets(st, 4, [5, 6, 7])
    st.z1[[1]] = 0; st.z1[[3]] = 2; st.z1[[5, 6, 7]] = 4
    E.recompute_stats(nd, st, P)
    bs.sync_singletons(st)

    h2_mean_pure = max(1.0 - float(np.dot(st.SPg[0], st.SPg[2])), 0.0)
    h2_cross_pure = max(1.0 - float(np.dot(bs.Xbar[0], bs.Xbar[2])) - bs.V0[0] - bs.V0[2], 0.0)
    h2_ex_pure = max(h2_cross_pure - h2_mean_pure, 0.0)

    h2_mean_mix = max(1.0 - float(np.dot(st.SPg[0], st.SPg[4])), 0.0)
    h2_cross_mix = max(1.0 - float(np.dot(bs.Xbar[0], bs.Xbar[4])) - bs.V0[0] - bs.V0[4], 0.0)
    h2_ex_mix = max(h2_cross_mix - h2_mean_mix, 0.0)

    ed_mean_pure = max(1.0 - float(np.dot(st.Zh[0], st.Zh[2])), 0.0)
    ed_cross_pure = max(1.0 - float(np.dot(bs.Zbar[0], bs.Zbar[2])) - bs.Ve0[0] - bs.Ve0[2], 0.0)
    ed_ex_pure = max(ed_cross_pure - ed_mean_pure, 0.0)

    ed_mean_mix = max(1.0 - float(np.dot(st.Zh[0], st.Zh[4])), 0.0)
    ed_cross_mix = max(1.0 - float(np.dot(bs.Zbar[0], bs.Zbar[4])) - bs.Ve0[0] - bs.Ve0[4], 0.0)
    ed_ex_mix = max(ed_cross_mix - ed_mean_mix, 0.0)

    assert h2_ex_pure < 0.001, f"Pure genome had excess H2={h2_ex_pure}"
    assert ed_ex_pure < 0.005, f"Pure genome had excess UEMB={ed_ex_pure}"
    assert h2_ex_mix > 0.005, f"Mixed gray-mud bucket failed to produce excess H2={h2_ex_mix}"
    assert ed_ex_mix > 0.05, f"Mixed gray-mud bucket failed to produce excess UEMB={ed_ex_mix}"
    print("PASS  test_signature_bucket_unbiased_vs_gray_mud")


def test_soft_em_unimodal_rejection_and_bimodal_detection():
    """Soft-EM 1-D GMM rejects a hard k-means cut on a unimodal Gaussian (no PC1 selection-bias
    over-splitting), detects a bimodal valley cleanly, and is strictly scale-invariant in weights."""
    rng = np.random.default_rng(123)
    x_uni = rng.normal(0.0, 1.0, size=120)
    w_uni = rng.uniform(2000.0, 10000.0, size=120)
    init_uni = x_uni > np.median(x_uni)
    llr_u, d_u, _ = B._soft_em_1d_bimodality(x_uni, w_uni, init_uni)
    assert not (d_u >= 2.35 and llr_u >= 10.0) and llr_u < 6.0, f"Unimodal Gaussian falsely passed gate: D={d_u:.2f} (llr={llr_u:.1f})"

    x_bi = np.concatenate([rng.normal(-2.5, 0.7, size=60), rng.normal(+2.5, 0.7, size=60)])
    w_bi = rng.uniform(2000.0, 10000.0, size=120)
    init_bi = np.array([False] * 60 + [True] * 60)
    llr_b, d_b, pi_b = B._soft_em_1d_bimodality(x_bi, w_bi, init_bi)
    assert d_b >= 3.5 and llr_b >= 25.0 and pi_b > 0.3, f"Bimodal missed: D={d_b:.2f}, llr={llr_b:.1f}"

    llr_b10, d_b10, _ = B._soft_em_1d_bimodality(x_bi, w_bi * 10.0, init_bi)
    assert abs(llr_b10 - llr_b) < 1e-6 and abs(d_b10 - d_b) < 1e-6, "Not weight-scale invariant"
    print("PASS  test_soft_em_unimodal_rejection_and_bimodal_detection")


def test_copy2_repeat_preservation_on_merge_and_late_attach():
    """Merging polymers via _apply_bucket_merges and late_high_margin_attach must preserve
    copy-2 inverted repeats (z1 == z2) and upgrade shared {A, B} -> {A, A} repeats."""
    rng = np.random.default_rng(11)
    P = E.Params(bucket_solver=True)
    pA = rng.dirichlet(np.full(136, 2.0))
    n = 5
    # Polymer 3 has a single-copy node 3 (900bp) + copy-2 repeat node 4 (400bp) -> BP=1300 in [1000, 1500), NS=1
    lengths = np.array([30000.0, 30000.0, 2000.0, 900.0, 400.0])
    tnf = np.array([rng.multinomial(int(L), pA) for L in lengths], dtype=np.float64)
    y = np.array([[300.0], [300.0], [20.0], [9.0], [4.0]])
    cov_E = lengths[:, None] * 0.001
    nd = _make_synthetic_nd(n, lengths, tnf, y, cov_E, S=1)
    st = E.State(
        z1=np.array([0, 1, 0, 3, 3], dtype=np.int64),
        z2=np.array([-1, -1, 1, -1, 3], dtype=np.int64),
        G=n + 8,
    )
    E._rebuild_fork_bubbles(st, n)
    E.recompute_stats(nd, st, P)
    bs = B.BucketStore(nd, st, P)
    bs.sync_singletons(st)

    nm, _ = B._apply_bucket_merges(
        nd, st, bs, P,
        pa=np.array([0], np.int64), pb=np.array([1], np.int64),
        dF=np.array([-20.0]), max_bp_pair=np.array([1e7]),
    )
    assert nm == 1
    assert st.z1[2] == 0 and st.z2[2] == 0, f"Shared repeat {{0,1}} lost copy-2: ({st.z1[2]}, {st.z2[2]})"
    assert st.z1[4] == 3 and st.z2[4] == 3, f"Existing copy-2 repeat lost: ({st.z1[4]}, {st.z2[4]})"

    n_att = B.late_high_margin_attach(nd, st, bs, P, core_floor=1500.0, target_min_bp=15000.0, verbose=False)
    assert n_att == 1
    assert st.z1[3] == 0 and st.z2[3] == -1, f"Late-attached single-copy node wrong: ({st.z1[3]}, {st.z2[3]})"
    assert st.z1[4] == 0 and st.z2[4] == 0, f"Late-attached copy-2 repeat lost z2: ({st.z1[4]}, {st.z2[4]})"
    print("PASS  test_copy2_repeat_preservation_on_merge_and_late_attach")


def test_soup_fission_splits_two_species_spares_single_genome():
    """break_and_extract_round splits a synthetic two-species gray-mud bin cleanly into two pure
    bins while leaving a unimodal single-species bin untouched."""
    rng = np.random.default_rng(42)
    P = E.Params(bucket_solver=True, bucket_break_min_bp=200000.0, bucket_break_min_child_bp=80000.0)
    pA = rng.dirichlet(np.full(136, 1.5))
    pB = rng.dirichlet(np.full(136, 1.5))
    assert float(1.0 - np.sum(np.sqrt(pA * pB))) > 0.05

    n = 90
    lengths = np.full(n, 10000.0)
    tnf = np.zeros((n, 136))
    for i in range(25):
        tnf[i] = rng.multinomial(10000, pA)
    for i in range(25, 50):
        tnf[i] = rng.multinomial(10000, pB)
    for i in range(50, 90):
        tnf[i] = rng.multinomial(10000, pA)
    y = np.full((n, 1), 100.0)
    cov_E = np.full((n, 1), 20.0)
    nd = _make_synthetic_nd(n, lengths, tnf, y, cov_E, S=1)

    z1 = np.zeros(n, np.int64)
    z1[50:] = 1
    st = E.State(z1=z1, z2=np.full(n, -1, np.int64), G=n + 32)
    E._rebuild_fork_bubbles(st, n)
    E.recompute_stats(nd, st, P)
    bs = B.BucketStore(nd, st, P)
    bs.sync_singletons(st)

    ns, _ = B.break_and_extract_round(nd, st, bs, P, rng, verbose=False)
    assert ns == 1, f"Expected exactly 1 split (mixed soup split, pure genome spared), got {ns}"
    assert len(set(st.z1[50:].tolist())) == 1, "Pure unimodal bin was falsely split!"
    a_dom = np.bincount(st.z1[:25]).argmax()
    b_dom = np.bincount(st.z1[25:50]).argmax()
    assert a_dom != b_dom, "Two-species soup did not separate into distinct bins!"
    acc = (int((st.z1[:25] == a_dom).sum()) + int((st.z1[25:50] == b_dom).sum())) / 50.0
    assert acc >= 0.96, f"Soup split purity too low: {acc:.2f}"
    print("PASS  test_soup_fission_splits_two_species_spares_single_genome")


def test_subcore_conflict_veto_blocks_soup_merge():
    """A pure species-C bin matching the averaged gray-mud centroid of {A, B} is vetoed when
    sub-core conflict exceeds bucket_conflict_veto."""
    rng = np.random.default_rng(77)
    P = E.Params(bucket_solver=True, bucket_conflict_veto=10.0)
    pA = rng.dirichlet(np.full(136, 1.0))
    pB = rng.dirichlet(np.full(136, 1.0))
    pC = 0.5 * (pA + pB)  # matches the averaged gray-mud centroid of A+B!
    n = 3
    lengths = np.array([100000.0, 100000.0, 100000.0])
    tnf = np.array([rng.multinomial(100000, pA), rng.multinomial(100000, pB), rng.multinomial(100000, pC)], dtype=np.float64)
    y = np.full((n, 1), 500.0)
    cov_E = np.full((n, 1), 100.0)
    nd = _make_synthetic_nd(n, lengths, tnf, y, cov_E, S=1)
    st = E.State(z1=np.array([0, 1, 2], np.int64), z2=np.full(n, -1, np.int64), G=n + 8)
    E._rebuild_fork_bubbles(st, n)
    E.recompute_stats(nd, st, P)
    bs = B.BucketStore(nd, st, P)
    bs.sync_singletons(st)
    # Build gray-mud bucket 0 = {A, B}
    bs.merge_buckets(st, 0, [1])
    st.z1[1] = 0
    E.recompute_stats(nd, st, P)
    bs.sync_singletons(st)
    # Score candidate merge (0={A,B}, 2={C}) without var_weight to isolate conflict veto
    P_veto = E.Params(bucket_solver=True, bucket_var_weight=0.0, bucket_conflict_veto=10.0)
    T, veto = B._bucket_pair_terms(
        nd, st, bs, P_veto,
        pa=np.array([0], np.int64), pb=np.array([2], np.int64),
        gain=np.array([0.0]), gain_b=np.array([0.0]), openv=np.zeros(st.G),
    )
    assert bool(veto[0]) or float(T["dF"][0]) >= 0.0, f"Gray-mud merge was neither vetoed nor positive dF: {T}"
    print("PASS  test_subcore_conflict_veto_blocks_soup_merge")


def test_s2_bypass_and_determinism():
    """With bucket_s1_only=True, S>=2 is bit-identical to baseline; S=1 solve_bucket is deterministic."""
    rng = np.random.default_rng(99)
    pA = rng.dirichlet(np.full(136, 2.0))
    pB = rng.dirichlet(np.full(136, 2.0))
    n = 24
    lengths = np.full(n, 4000.0)
    tnf = np.array([rng.multinomial(4000, pA if i < 12 else pB) for i in range(n)], dtype=np.float64)
    y2 = np.array([[40.0, 10.0] if i < 12 else [10.0, 40.0] for i in range(n)])
    E2 = np.full((n, 2), 4.0)
    nd2 = _make_synthetic_nd(n, lengths, tnf, y2, E2, S=2)
    st_base = E.solve(nd2, E.Params(bucket_solver=False), verbose=False, backend="python")
    st_s1on = E.solve(nd2, E.Params(bucket_solver=True, bucket_s1_only=True), verbose=False, backend="python")
    assert np.array_equal(st_base.z1, st_s1on.z1) and np.array_equal(st_base.z2, st_s1on.z2)

    nd1 = _make_synthetic_nd(n, lengths, tnf, y2[:, :1], E2[:, :1], S=1)
    st1 = E.solve(nd1, E.Params(bucket_solver=True, seed=1234), verbose=False, backend="python")
    st2 = E.solve(nd1, E.Params(bucket_solver=True, seed=1234), verbose=False, backend="python")
    assert np.array_equal(st1.z1, st2.z1) and np.array_equal(st1.z2, st2.z2)
    print("PASS  test_s2_bypass_and_determinism")


if __name__ == "__main__":
    test_signature_bucket_unbiased_vs_gray_mud()
    test_soft_em_unimodal_rejection_and_bimodal_detection()
    test_copy2_repeat_preservation_on_merge_and_late_attach()
    test_soup_fission_splits_two_species_spares_single_genome()
    test_subcore_conflict_veto_blocks_soup_merge()
    test_s2_bypass_and_determinism()
    print("ALL 6/6 SIGNATURE BUCKET SOLVER TESTS PASSED.")
