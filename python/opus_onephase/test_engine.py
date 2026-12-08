"""Physics, mathematical-invariant, determinism, and blind-firewall tests for opus_onephase.engine."""
from __future__ import annotations

import ast
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from . import engine as E


def _make_synth_graph(n: int, S: int, lengths, y, E_exp, gfa_edges, tnf_probs=None,
                      scg_list=None, k: int = 31, seed: int = 7):
    """Build a minimal Graph + Features duck-typed pair for fast unit tests."""
    rng = np.random.default_rng(seed)
    lengths = np.asarray(lengths, np.int32)
    # Build random sequences with target base composition or uniform
    bases = np.frombuffer(b"ACGT", dtype=np.uint8)
    seqs = []
    offs = [0]
    for i in range(n):
        L = int(lengths[i])
        p = tnf_probs[i] if tnf_probs is not None else [0.25, 0.25, 0.25, 0.25]
        s = rng.choice(bases, size=L, p=p).astype(np.uint8)
        seqs.append(s)
        offs.append(offs[-1] + L)
    seq_buf = np.concatenate(seqs) if seqs else np.zeros(0, np.uint8)
    seq_off = np.asarray(offs, np.int64)
    if len(gfa_edges):
        ga = np.asarray([e[0] for e in gfa_edges], np.int64)
        gb = np.asarray([e[1] for e in gfa_edges], np.int64)
    else:
        ga = np.zeros(0, np.int64)
        gb = np.zeros(0, np.int64)

    def degrees():
        dl = np.zeros(n, np.int32)
        dr = np.zeros(n, np.int32)
        for a, b in zip(ga, gb):
            for e in (a, b):
                if (e & 1) == 0:
                    dl[e >> 1] += 1
                else:
                    dr[e >> 1] += 1
        return dl, dr

    g = SimpleNamespace(
        n=n, S=S, k=k,
        uid=np.arange(n, dtype=np.int64),
        length=lengths,
        seq_off=seq_off,
        seq_buf=seq_buf,
        y=np.asarray(y, np.float32),
        E=np.asarray(E_exp, np.float32),
        mean_rl=np.full(S, 150.0, np.float64),
        gfa_a=ga, gfa_b=gb,
        pe_a=np.zeros(0, np.int64), pe_b=np.zeros(0, np.int64),
        pe_w=np.zeros((0, S), np.float32), pe_kind="pe95",
        bub_v1=np.zeros(0, np.int64), bub_v2=np.zeros(0, np.int64),
        degrees=degrees,
    )
    # Exact 4-mer counts via engine's own Numba kernel
    from .features import CANON_TNF, _LUT
    tnf = E._window_tnf(seq_buf, seq_off[:-1], seq_off[1:], _LUT.astype(np.int64), CANON_TNF.astype(np.int64))
    if scg_list:
        su = np.asarray([x[0] for x in scg_list], np.int64)
        sm = np.asarray([x[1] for x in scg_list], np.int64)
        sw = np.asarray([x[2] for x in scg_list], np.float32)
        M = max(int(sm.max()) + 1, 86)
    else:
        su = np.zeros(0, np.int64)
        sm = np.zeros(0, np.int64)
        sw = np.zeros(0, np.float32)
        M = 86
    scg_names = [f"BAC_{i}" if i < 60 else f"AR_{i-60}" for i in range(M)]
    scg_is_bac = np.array([i < 60 for i in range(M)], bool)
    scg_is_ar = np.array([i >= 60 for i in range(M)], bool)
    f = SimpleNamespace(
        tnf=tnf.astype(np.float32),
        scg_u=su, scg_m=sm, scg_w=sw,
        scg_names=scg_names, scg_is_bac=scg_is_bac, scg_is_ar=scg_is_ar,
    )
    return g, f


def test_blind_judge_firewall():
    """AST firewall: zero judge/holdout/legacy imports inside opus_onephase/ (excl. devloop/)."""
    root = Path(__file__).resolve().parent
    forbidden = ("bettercheck", "holdout", "checkm2", "gunc", "gtdbtk", "megahit", "tiara", "genomad", "comebin",
                 "bettermags.v4", "bettermags.unified")
    checked = 0
    for py in sorted(root.glob("*.py")):
        if py.name == "test_engine.py":
            continue
        tree = ast.parse(py.read_text(), filename=str(py))
        checked += 1
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    low = alias.name.lower()
                    assert not any(tok in low for tok in forbidden), f"Forbidden import {alias.name} in {py.name}"
            elif isinstance(node, ast.ImportFrom):
                mod = (node.module or "").lower()
                names = " ".join(a.name.lower() for a in node.names)
                assert not any(tok in mod or tok in names for tok in forbidden), (
                    f"Forbidden from-import {node.module}:{names} in {py.name}"
                )
    assert checked >= 5


def test_firewall_every_file():
    """c7: AST scan of EVERY .py under opus_onephase/ (engine, tests and devloop/): no blind-judge / external
    binner-assembler imports (BetterCheck, CheckM2, GUNC, GTDB-Tk, MEGAHIT, Tiara, geNomad, COMEBin), and
    marker_split may only hand out the INLOOP_BAC60 / INLOOP_AR26 lists (never the HOLDOUT marker splits)."""
    root = Path(__file__).resolve().parent
    judge = ("bettercheck", "checkm2", "gunc", "gtdbtk", "gtdb_tk", "megahit", "tiara", "genomad", "comebin")
    files = sorted(root.rglob("*.py"))
    violations = []
    for py in files:
        tree = ast.parse(py.read_text(encoding="utf-8"), filename=str(py))
        for node in ast.walk(tree):
            mods, names = [], []
            if isinstance(node, ast.Import):
                mods = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                mods = [node.module or ""]
                names = [a.name for a in node.names]
            for m in mods + names:
                if any(t in m.lower() for t in judge):
                    violations.append(f"{py.relative_to(root)}: {m}")
            if isinstance(node, ast.ImportFrom) and "marker_split" in (node.module or ""):
                violations += [f"{py.relative_to(root)}: marker_split.{n}" for n in names if not n.startswith("INLOOP_")]
    assert len(files) >= 20, f"expected the whole package (>= 20 files; the DEV-only devloop/ is not released), got {len(files)}"
    assert not violations, f"firewall violations: {violations}"


def test_nb2_deviance_exactness():
    """Exact cancellation-free NB2 half-deviance invariants at y=0, y=mu, and extreme counts."""
    for mu in (1e-4, 0.5, 10.0, 1e5):
        for r in (0.5, 5.0, 25.0):
            assert abs(E._nb2_dev(0.0, mu, r) - r * math.log1p(mu / r)) < 1e-12
            assert abs(E._nb2_dev(mu, mu, r)) < 1e-12
            assert E._nb2_dev(mu * 2.0, mu, r) > 0.0
            assert E._nb2_dev(mu * 0.5, mu, r) > 0.0
            assert math.isfinite(E._nb2_dev(1e7, 1e7, r))


def test_fine_merge_symmetry_closed_circle_tip():
    """Zero oscillation: 1x error tip touching a closed 300x phage circle is ejected by fine_sweep
    AND rejected by merge_round (cook2024 regression invariant)."""
    # 4 unitigs forming a closed 300x circle (u=0..3) + 1x error tip (u=4) attached to u=0's right end
    n, S = 5, 1
    lengths = [25000, 25000, 25000, 25000, 200]
    E_exp = [[L / 150.0] for L in lengths]
    y = [[300.0 * E_exp[i][0]] for i in range(4)] + [[1.0]]
    # closed cycle: 0R-1L, 1R-2L, 2R-3L, 3R-0L, plus tip 0R-4L
    edges = [(1, 2), (3, 4), (5, 6), (7, 0), (1, 8)]
    g, f = _make_synth_graph(n, S, lengths, y, E_exp, edges)
    P = E.Params()
    nd = E.prepare(g, f, P, verbose=False)
    st = E.State(z1=np.array([0, 0, 0, 0, 0], np.int64), z2=np.full(n, -1, np.int64), G=n + 32)
    E._rebuild_fork_bubbles(st, n)
    E.recompute_stats(nd, st, P)
    rng = np.random.default_rng(1)
    E.run_fine(nd, st, P, 3, allow_pairs=True, eta=0.0, rng=rng, verbose=False)
    E.recompute_stats(nd, st, P)
    # Circle stays intact (all 4 nodes share one label) and 1x tip is ejected!
    assert len(set(st.z1[:4].tolist())) == 1
    assert st.z1[4] != st.z1[0]
    # merge_round MUST agree (zero oscillation: does NOT suck the 1x tip back into the 300x circle!)
    nm, _ = E.merge_round(nd, st, P, use_knn=False, verbose=False)
    assert nm == 0, f"Expected 0 merges (no oscillation), got {nm}"
    assert st.z1[4] != st.z1[0]


def test_cavity_pair_ghost_immunity_and_true_shared_stem():
    """Kirchhoff additive-depth pair guard:
    (a) Rejects parasitic 2x ghost piggybacking on a 14x genome across a branched node.
    (b) Accepts true 20x shared stem bridging two 10x sister strains."""
    # Case (a): 14x genome A (u=0..2), 2x tiny genome B (u=3..5), branched node u=6 at 14x touching both
    n, S = 7, 1
    lengths = [20000, 20000, 20000, 5000, 5000, 5000, 5000]
    E_exp = [[L / 150.0] for L in lengths]
    y = [[14.0 * E_exp[i][0]] for i in range(3)] + [[2.0 * E_exp[i][0]] for i in range(3, 6)] + [[14.2 * E_exp[6][0]]]
    # Chain A: 0R-1L, 1R-6L, 6R-2L; Chain B: 3R-4L, 4R-6L, 6R-5L (u=6 is branched on both sides!)
    edges = [(1, 2), (3, 12), (13, 4), (7, 8), (9, 12), (13, 10)]
    g, f = _make_synth_graph(n, S, lengths, y, E_exp, edges)
    P = E.Params()
    nd = E.prepare(g, f, P, verbose=False)
    st = E.State(z1=np.array([0, 0, 0, 3, 3, 3, 0], np.int64), z2=np.array([-1, -1, -1, -1, -1, -1, 3], np.int64), G=n + 16)
    E._rebuild_fork_bubbles(st, n)
    E.recompute_stats(nd, st, P)
    rng = np.random.default_rng(2)
    E.run_fine(nd, st, P, 3, allow_pairs=True, eta=0.0, rng=rng, verbose=False)
    # Parasitic 2x ghost MUST be shed from u=6 -> u=6 belongs solely to 14x genome A!
    assert st.z1[6] == st.z1[0] and st.z2[6] == -1, f"Ghost persisted on u=6: ({st.z1[6]}, {st.z2[6]})"

    # Case (b): Two 10x sister strains A (0..2) and B (3..5) meeting at 20x shared stem u=6 (S=2, distinct profiles!)
    S2 = 2
    E2 = [[L / 150.0, L / 150.0] for L in lengths]
    lamA, lamB = [15.0, 5.0], [5.0, 15.0]
    y2 = [[lamA[s] * E2[i][s] for s in range(S2)] for i in range(3)] \
         + [[lamB[s] * E2[i][s] for s in range(S2)] for i in range(3, 6)] \
         + [[(lamA[s] + lamB[s]) * E2[6][s] for s in range(S2)]]
    g2, f2 = _make_synth_graph(n, S2, lengths, y2, E2, edges)
    nd2 = E.prepare(g2, f2, P, verbose=False)
    st2 = E.State(z1=np.array([0, 0, 0, 3, 3, 3, 0], np.int64), z2=np.full(n, -1, np.int64), G=n + 16)
    E._rebuild_fork_bubbles(st2, n)
    E.recompute_stats(nd2, st2, P)
    E.run_fine(nd2, st2, P, 3, allow_pairs=True, eta=0.0, rng=rng, verbose=False)
    pair6 = {int(st2.z1[6]), int(st2.z2[6])}
    assert pair6 == {int(st2.z1[0]), int(st2.z1[3])}, f"True shared stem not paired: {pair6}"


def test_copy2_scale_invariance():
    """Unbranched nodes cannot collapse to copy-2; branched 2x repeat enters copy-2 without shifting cluster lambda."""
    n, S = 5, 1
    lengths = [20000, 20000, 20000, 20000, 5000]
    E_exp = [[L / 150.0] for L in lengths]
    # u=0..3 at 20x (linear chain 0-1-2-3 plus branched repeat u=4 at 40x touching 1R & 2L)
    y = [[20.0 * E_exp[i][0]] for i in range(4)] + [[40.0 * E_exp[4][0]]]
    edges = [(1, 2), (3, 4), (5, 6), (3, 8), (9, 4), (5, 8), (9, 6)]
    g, f = _make_synth_graph(n, S, lengths, y, E_exp, edges)
    P = E.Params()
    nd = E.prepare(g, f, P, verbose=False)
    assert nd.is_branched[0] == 0 and nd.is_branched[4] == 1
    st = E.State(z1=np.zeros(n, np.int64), z2=np.full(n, -1, np.int64), G=n + 16)
    E._rebuild_fork_bubbles(st, n)
    E.recompute_stats(nd, st, P)
    E.run_fine(nd, st, P, 3, allow_pairs=True, eta=0.0, rng=np.random.default_rng(3), verbose=False)
    assert st.z2[0] == -1, "Unbranched node collapsed to copy-2!"
    assert st.z1[4] == st.z1[0] and st.z2[4] == st.z1[0], f"Branched 2x repeat missed copy-2: ({st.z1[4]}, {st.z2[4]})"
    lam0 = (st.SY[st.z1[0], 0] + 0.25) / st.SE[st.z1[0], 0]
    assert 19.0 < lam0 < 21.0, f"copy-2 polluted cluster lambda: {lam0}"


def test_piecewise_scg_and_euk_guard():
    """Piecewise SCG tolerates 1 paralog (gamma1=7) while strongly blocking >=2 duplicates (gamma=22),
    and disables prokaryotic SCG exclusion on sparse-SCG eukaryotes while preserving Archaea."""
    P = E.Params()
    assert abs(E._scg_pot(0.0, P.gamma1, P.gamma) - 0.0) < 1e-12
    assert abs(E._scg_pot(1.0, P.gamma1, P.gamma) - P.gamma1) < 1e-12
    assert abs(E._scg_pot(5.0, P.gamma1, P.gamma) - (P.gamma1 + 4.0 * P.gamma)) < 1e-12
    # Verify eukaryote vs archaea/bacteria biological separation
    MK = np.zeros((3, 86), np.float64)
    is_bac = np.array([i < 60 for i in range(86)], bool)
    is_ar = np.array([i >= 60 for i in range(86)], bool)
    # g=0: eukaryote (8 Mb, 25 BAC cross-hits, 8 AR hits, marker 0 already at 1.4)
    MK[0, :25] = 1.0; MK[0, 60:68] = 1.0; MK[0, 0] = 1.4
    # g=1: archaeon (4 Mb, 2 BAC hits, 20 AR hits, marker 60 already at 1.4)
    MK[1, :2] = 1.0; MK[1, 60:80] = 1.0; MK[1, 60] = 1.4
    BP = np.array([8.0e6, 4.0e6, 2.0e6])
    length = np.array([50000.0, 50000.0])
    mk_ptr = np.array([0, 1, 2], np.int64)
    mk_id = np.array([0, 60], np.int64)
    mk_w = np.array([1.0, 1.0], np.float64)
    c_euk = E._scg_cost(0, 0, 1.0, length, BP, MK, mk_ptr, mk_id, mk_w, is_bac, is_ar, P.gamma1, P.gamma, P.scg_slack)
    c_ar = E._scg_cost(1, 1, 1.0, length, BP, MK, mk_ptr, mk_id, mk_w, is_bac, is_ar, P.gamma1, P.gamma, P.scg_slack)
    assert c_euk == 0.0, f"Eukaryote falsely penalized: {c_euk}"
    assert c_ar == P.gamma1, f"Archaeon SCG exclusion failed: {c_ar}"


def test_uemb_auto_disable_low_snr():
    """Random/noise UEMB embeddings (low SNR, like viromes) auto-disable cleanly."""
    n, S = 80, 1
    lengths = [2000] * n
    E_exp = [[L / 150.0] for L in lengths]
    y = [[15.0 * E_exp[i][0]] for i in range(n)]
    edges = [(2 * i + 1, 2 * (i + 1)) for i in range(n - 1)]
    g, f = _make_synth_graph(n, S, lengths, y, E_exp, edges)
    rng = np.random.default_rng(99)
    Z = rng.normal(size=(n, 64)).astype(np.float32)
    okm = np.ones(n, bool)
    P = E.Params()
    nd = E.prepare(g, f, P, verbose=False, uemb=(Z, okm))
    assert nd.emb_active is False, f"Random noise UEMB should auto-disable, calib={nd.calib}"


def test_fork_rshift_and_s1_dup_guard():
    """fork_round blocks constant-ratio wild microdiversity (r_shift < 0.55) and single-copy S=1 MAGs."""
    n, S = 80, 2
    lengths = [15000] * n
    E_exp = [[L / 150.0, L / 150.0] for L in lengths]
    y = [[20.0 * E_exp[i][0], 25.0 * E_exp[i][1]] for i in range(n)]
    edges = [(2 * i + 1, 2 * (i + 1)) for i in range(n - 1)]
    scgs = [(i, i % 50, 1.0) for i in range(50)]
    g, f = _make_synth_graph(n, S, lengths, y, E_exp, edges, scg_list=scgs)
    P = E.Params()
    nd = E.prepare(g, f, P, verbose=False)
    st = E.State(z1=np.zeros(n, np.int64), z2=np.full(n, -1, np.int64), G=n + 16)
    E._rebuild_fork_bubbles(st, n)
    E.recompute_stats(nd, st, P)

    class _FakePhaser:
        def __init__(self, lamA, lamB):
            self.lamA, self.lamB = lamA, lamB
        def phase_split(self, priv, min_bubbles=35):
            return SimpleNamespace(score=250.0, n_bubbles=100,
                                   branches_A=priv[:20], branches_B=priv[20:40],
                                   lam_A=self.lamA, lam_B=self.lamB)

    # Constant ratio across S=2 samples (r_shift = 0.01 < 0.55) -> MUST NOT fork!
    nf_const = E.fork_round(nd, st, P, _FakePhaser([20.0, 25.0], [10.0, 12.6]), verbose=False)
    assert nf_const == 0, f"Constant-ratio clonal cloud falsely forked: {nf_const}"

    # Strong cross-sample ratio shift (r_shift = 2.18 >= 0.55) -> MUST fork!
    nf_shift = E.fork_round(nd, st, P, _FakePhaser([20.0, 5.0], [5.0, 20.0]), verbose=False)
    assert nf_shift == 1, f"True differentially abundant strains failed to fork: {nf_shift}"


def test_deterministic_solve():
    """Exact bit-for-bit determinism across repeated solve() calls on identical input."""
    n, S = 20, 2
    lengths = [5000] * n
    E_exp = [[L / 150.0, L / 150.0] for L in lengths]
    y = [[20.0 * E_exp[i][0], 5.0 * E_exp[i][1]] if i < 10 else [5.0 * E_exp[i][0], 25.0 * E_exp[i][1]]
         for i in range(n)]
    probs = [[0.15, 0.35, 0.35, 0.15] if i < 10 else [0.35, 0.15, 0.15, 0.35] for i in range(n)]
    edges = [(2 * i + 1, 2 * (i + 1)) for i in range(9)] + [(2 * i + 1, 2 * (i + 1)) for i in range(10, 19)]
    g, f = _make_synth_graph(n, S, lengths, y, E_exp, edges, tnf_probs=probs)
    P = E.Params(levels=4, sweeps=2)
    nd = E.prepare(g, f, P, verbose=False)
    s1 = E.solve(nd, P, phaser=None, verbose=False)
    s2 = E.solve(nd, P, phaser=None, verbose=False)
    assert np.array_equal(s1.z1, s2.z1) and np.array_equal(s1.z2, s2.z2)
    # Both synthetic genomes cleanly recovered into 2 distinct pure polymers!
    assert len(set(s1.z1[:10].tolist())) == 1
    assert len(set(s1.z1[10:].tolist())) == 1
    assert s1.z1[0] != s1.z1[10]


def test_completion_remerges_noise_sorted_sibling_not_distinct_depth():
    """c6 polymer completion: a sibling made by sorting ONE polymer's unitigs on their own Poisson noise (its zero-count
    unitigs in a 0.15x sample, as on DEV tiny_4s g17) is re-merged by completion_round although merge_round's cluster
    GLRT refuses it; a same-composition polymer at a genuinely 2x different depth is NOT merged; a shared INLOOP
    marker vetoes the merge."""
    rng = np.random.default_rng(11)
    S = 4
    lam = np.array([0.15, 1.4, 1.0, 3.3])
    nH, nB = 200, 60
    n = nH + nB
    lengths = [2000] * n
    E_exp = np.full((n, S), 2000 / 150.0)
    y = np.zeros((n, S))
    y[:nH] = rng.poisson(E_exp[:nH] * lam)
    y[nH:] = rng.poisson(E_exp[nH:] * 2.0 * lam)
    g, f = _make_synth_graph(n, S, lengths, y, E_exp, [])
    P = E.Params()
    nd = E.prepare(g, f, P, verbose=False)
    sib = np.flatnonzero(y[:nH, 0] == 0)                     # noise-sorted zero-count tail of the true polymer
    assert 15 <= len(sib) <= 45
    z1 = np.zeros(n, np.int64)
    z1[sib] = 1
    z1[nH:] = 2
    st = E.State(z1=z1.copy(), z2=np.full(n, -1, np.int64), G=n + 16)
    E._rebuild_fork_bubbles(st, n)
    E.recompute_stats(nd, st, P)
    nm, _ = E.merge_round(nd, st, P, use_knn=True, verbose=False)
    assert nm == 0, "classic cluster GLRT unexpectedly re-merged the noise-sorted sibling"
    nc, _ = E.completion_round(nd, st, P, verbose=False)
    assert nc == 1, f"expected exactly one completion merge, got {nc}"
    assert len(set(st.z1[:nH].tolist())) == 1, "noise-sorted sibling not re-merged into its polymer"
    assert st.z1[nH] != st.z1[0] and len(set(st.z1[nH:].tolist())) == 1, "2x-depth polymer wrongly merged"
    # SCG veto: sibling and host share one INLOOP marker -> no merge
    host1 = int(np.setdiff1d(np.arange(nH), sib)[0])
    g2, f2 = _make_synth_graph(n, S, lengths, y, E_exp, [], scg_list=[(int(sib[0]), 3, 1.0), (host1, 3, 1.0)])
    nd2 = E.prepare(g2, f2, P, verbose=False)
    st2 = E.State(z1=z1.copy(), z2=np.full(n, -1, np.int64), G=n + 16)
    E._rebuild_fork_bubbles(st2, n)
    E.recompute_stats(nd2, st2, P)
    nc2, _ = E.completion_round(nd2, st2, P, verbose=False)
    assert nc2 == 0, "completion merged across a shared INLOOP marker"
    # soup-creation veto: a guest carrying its own duplicated markers (4 markers x 2 copies, none in the host)
    dupl = [(int(sib[i]), 10 + i // 2, 1.0) for i in range(8)]
    g3, f3 = _make_synth_graph(n, S, lengths, y, E_exp, [], scg_list=dupl)
    nd3 = E.prepare(g3, f3, P, verbose=False)
    st3 = E.State(z1=z1.copy(), z2=np.full(n, -1, np.int64), G=n + 16)
    E._rebuild_fork_bubbles(st3, n)
    E.recompute_stats(nd3, st3, P)
    nc3, _ = E.completion_round(nd3, st3, P, verbose=False)
    assert nc3 == 0, "completion merged a guest carrying duplicated INLOOP markers"


def test_copy_absorb_unique_host_and_vetoes():
    """c6 copy-c absorption: a GFA-embedded 3x array joins its unique host as a copy member (excluded from the
    host's depth); a repeat closing into TWO large hosts stays unassigned; an SCG-carrying guest is vetoed."""
    S = 1
    nh = 40
    # nodes: host H 0..39 (10 kb, 10x); host H2 40..79 (10 kb, 10x); R 80..82 (3 kb, 30x, attached to H only);
    #        R2 83..84 (3 kb, 50x, attached to H and H2); R3 85..86 (3 kb, 30x, attached to H, carries an SCG)
    n = 2 * nh + 7
    lengths = [10000] * (2 * nh) + [3000] * 7
    E_exp = [[L / 150.0] for L in lengths]
    lam = [10.0] * (2 * nh) + [30.0] * 3 + [50.0] * 2 + [30.0] * 2
    y = [[lam[i] * E_exp[i][0]] for i in range(n)]
    edges = [(2 * i + 1, 2 * (i + 1)) for i in range(nh - 1)] + [(2 * i + 1, 2 * (i + 1)) for i in range(nh, 2 * nh - 1)]
    edges += [(2 * 80, 2 * 5 + 1), (2 * 80 + 1, 2 * 81), (2 * 81 + 1, 2 * 82), (2 * 82 + 1, 2 * 6)]        # R in H
    edges += [(2 * 83, 2 * 15 + 1), (2 * 83 + 1, 2 * 84), (2 * 84 + 1, 2 * 50)]                          # R2: H & H2
    edges += [(2 * 85, 2 * 25 + 1), (2 * 85 + 1, 2 * 86), (2 * 86 + 1, 2 * 26)]                          # R3 in H
    edges = [(min(a, b), max(a, b)) for a, b in edges]
    g, f = _make_synth_graph(n, S, lengths, y, E_exp, edges, scg_list=[(85, 7, 1.0)])
    P = E.Params()
    nd = E.prepare(g, f, P, verbose=False)
    z1 = np.array([0] * nh + [1] * nh + [2] * 3 + [3] * 2 + [4] * 2, np.int64)
    st = E.State(z1=z1, z2=np.full(n, -1, np.int64), G=n + 16)
    E._rebuild_fork_bubbles(st, n)
    E.recompute_stats(nd, st, P)
    lam_before = (st.SY[0, 0] + 0.25) / st.SE[0, 0]
    nk = E.copy_absorb_round(nd, st, P, verbose=False)
    assert nk == 1, f"expected exactly one absorption, got {nk}"
    assert np.all(st.z1[80:83] == st.z1[0]) and np.all(st.z2[80:83] == st.z1[0]), "3x array not absorbed as copy member"
    assert np.all(st.z1[83:85] == 3), "shared cross-host repeat must stay unassigned"
    assert np.all(st.z1[85:87] == 4), "SCG-carrying guest must be vetoed"
    lam_after = (st.SY[st.z1[0], 0] + 0.25) / st.SE[st.z1[0], 0]
    assert abs(lam_after - lam_before) < 1e-9, "absorbed copy member polluted the host depth"


def test_sister_keys_scoping():
    """Forked sister pairs = polymers owning opposite arms of >= 5 phased fork bubbles (order-free lookup)."""
    n = 12
    z1 = np.array([3] * 6 + [5] * 6, np.int64)
    st = E.State(z1=z1, z2=np.full(n, -1, np.int64), G=16)
    st.fb_v1 = np.arange(6, dtype=np.int64)
    st.fb_v2 = np.arange(6, 12, dtype=np.int64)
    keys = E.sister_keys(st)
    assert E._is_sister(3, 5, keys) and E._is_sister(5, 3, keys)
    assert not E._is_sister(3, 4, keys) and not E._is_sister(5, 5, keys)
    st.fb_v1, st.fb_v2 = st.fb_v1[:4], st.fb_v2[:4]
    assert len(E.sister_keys(st)) == 0, "4 shared bubbles must not define sisters"
    st.fb_v1 = None
    assert len(E.sister_keys(st)) == 0 and not E._is_sister(3, 5, E.sister_keys(st))


def _starved_sister_case(stem_sum: bool, n_deep: int = 0):
    """61 stems (2 kb) chained through 60 SNP bubbles; major arms in polymer 0 with the stems, minor arms ejected into
    singleton fragments (the starved-sister pattern)."""
    nb, S = 60, 2
    lamA, lamB = np.array([20.0, 5.0]), np.array([4.0, 12.0])
    n_st = nb + 1
    n = n_st + 2 * nb
    lengths = [2000] * n_st + [300] * (2 * nb)
    E_exp = [[L / 150.0] * S for L in lengths]
    y = []
    for i in range(n):
        lam = (lamA + lamB if stem_sum else lamA) if i < n_st else (lamA if i < n_st + nb else lamB)
        if i < n_deep:
            lam = 4.0 * lamA          # over-deep collapsed-repeat stems at bubble flanks
        y.append([float(lam[s_] * E_exp[i][s_]) for s_ in range(S)])
    armA = np.arange(n_st, n_st + nb, dtype=np.int64)
    armB = np.arange(n_st + nb, n, dtype=np.int64)
    edges = []
    for b in range(nb):
        for arm in (armA[b], armB[b]):
            edges += [(2 * b + 1, 2 * int(arm)), (2 * int(arm) + 1, 2 * (b + 1))]
    scgs = [(i, i % 50, 1.0) for i in range(50)]
    g, f = _make_synth_graph(n, S, lengths, y, E_exp, edges, scg_list=scgs)
    P = E.Params(fork_min_bp=50000.0)
    nd = E.prepare(g, f, P, verbose=False)
    z1 = np.zeros(n, np.int64)
    z1[armB] = np.arange(1, nb + 1)
    st = E.State(z1=z1, z2=np.full(n, -1, np.int64), G=n + 16)
    E._rebuild_fork_bubbles(st, n)
    E.recompute_stats(nd, st, P)

    class _SibPhaser:
        g = SimpleNamespace(bub_left=np.arange(nb, dtype=np.int64), bub_right=np.arange(1, nb + 1, dtype=np.int64))

        def phase_split(self, priv, min_bubbles=35, include_siblings=False, sibling_ok=None):
            if not include_siblings:
                return SimpleNamespace(score=-np.inf, n_bubbles=0, branches_A=priv[:0], branches_B=priv[:0],
                                       lam_A=np.zeros(S), lam_B=np.zeros(S))
            assert sibling_ok is not None and sibling_ok[armB].all() and not sibling_ok[0]
            return SimpleNamespace(score=200.0, n_bubbles=nb, branches_A=armA, branches_B=armB,
                                   lam_A=lamA, lam_B=lamB, bub_idx=np.arange(nb, dtype=np.int64))

    nf = E.fork_round(nd, st, P, _SibPhaser(), verbose=False)
    return nf, st, armA, armB, n_st


def test_starved_sister_fork_kirchhoff_gate():
    """Starved sister: minor arms recruited from fragments + copy-shared stems when stems carry lamA+lamB;
    the Kirchhoff stem-conservation gate refuses the fork when stems carry lamA alone (foreign/error arms)."""
    nf, st, armA, armB, n_st = _starved_sister_case(stem_sum=True)
    assert nf == 1, f"starved sister not forked: {nf}"
    B = int(st.z1[armB[0]])
    assert B != 0 and (st.z1[armB] == B).all() and (st.z2[armB] < 0).all()
    assert (st.z1[armA] == 0).all()
    shared = (st.z1[:n_st] == 0) & (st.z2[:n_st] == B)
    assert shared.mean() >= 0.9, f"stems not copy-shared: {shared.mean():.2f}"
    assert E._is_sister(0, B, E.sister_keys(st))
    nf0, st0, _, armB0, _ = _starved_sister_case(stem_sum=False)
    assert nf0 == 0, "fork accepted although stems carry lamA only"
    assert (st0.z1[armB0] != 0).all()
    # two over-deep repeat stems among 61 lamA-only stems must not pass as a shared core (pi floor)
    nf2, _, _, _, _ = _starved_sister_case(stem_sum=False, n_deep=2)
    assert nf2 == 0, "fork accepted on two over-deep repeat stems"


def test_c19_rank1_merge_depth_offset_and_sample_islands():
    """c19 merge depth model: S = 1 and rank1=False are the v3.x cost bit for bit; with rank1 a log-offset shared
    by every sample (one genome's ori-ter level difference) is charged once, a uniformly 2x deeper polymer stays
    far apart (offset bounded by sqrt(3) sys_depth), and one near-absent "leak" sample saturates at the island cap
    only while a strict majority of samples agrees (never at S = 2)."""
    P = E.Params()
    sys2 = P.sys_depth ** 2
    rng = np.random.default_rng(3)

    def cost(ya, yb, ea, eb, rank1, icap=14.0, oth=-np.inf):
        SY = np.stack([ya, yb]).astype(np.float64)
        SE = np.stack([ea, eb]).astype(np.float64)
        S = SY.shape[1]
        return float(E._merge_depth_cost(np.array([0]), np.array([1]), SY, SE, np.array([400.0, 300.0]),
                                         np.array([1.6e6, 0.8e6]), np.full(S, 2.0), P.alpha, sys2,
                                         P.depth_neff_cap, np.array([icap]), rank1, np.array([oth]))[0])

    ea, eb = np.full(8, 1.6e6 / 150), np.full(8, 0.8e6 / 150)
    lam = rng.uniform(1.0, 12.0, 8)
    def v3x(ya, yb, ea_, eb_):
        """frozen reference: the pre-c19 _merge_depth_cost loop (04385bae) for this pair"""
        na, nb_ = min(max(1.6e6 / 20000.0, 1.0), P.depth_neff_cap), min(max(0.8e6 / 20000.0, 1.0), P.depth_neff_cap)
        oda, odb = P.alpha / 400.0 + sys2 / na, P.alpha / 300.0 + sys2 / nb_
        c = 0.0
        for s_ in range(len(ya)):
            y1, y2, e1, e2 = max(ya[s_], 0.0), max(yb[s_], 0.0), max(ea_[s_], 1e-9), max(eb_[s_], 1e-9)
            lam_ab = (y1 + y2 + 0.25) / (e1 + e2)
            va, vb = 1.0 / (y1 + 0.5) + oda, 1.0 / (y2 + 0.5) + odb
            c += E._nb2_dev(y1, e1 * lam_ab, 1.0 / oda) + E._nb2_dev(y2, e2 * lam_ab, 1.0 / odb)
            c -= 0.5 * math.log1p(2.0 / (va + vb))
        return c

    # S = 1 (rank1 or not) and rank1=False at any S: the v3.x cost bit for bit
    for f in (1.0, 1.35, 2.0):
        for S_ in (1, 4, 8):
            ya, yb = ea[:S_] * lam[:S_], eb[:S_] * lam[:S_] / f
            ref = v3x(ya, yb, ea[:S_], eb[:S_])
            assert cost(ya, yb, ea[:S_], eb[:S_], False) == ref
            if S_ == 1:
                assert cost(ya, yb, ea[:1], eb[:1], True) == ref
    # an offset the data pin near 0 does not pay its Occam factor: no gain over the no-offset cost
    assert cost(ea * lam, eb * lam / np.exp(0.02), ea, eb, True) == cost(ea * lam, eb * lam / np.exp(0.02), ea, eb, False)
    # S = 8, a 0.30 log-offset in every sample (jin-ms8 g94): charged once, not 8 times
    off = np.exp(0.30)
    c_ind = cost(ea * lam, eb * lam / off, ea, eb, False)
    c_r1 = cost(ea * lam, eb * lam / off, ea, eb, True)
    assert c_ind > 15.0 and c_r1 < c_ind - 12.0, (c_ind, c_r1)
    # a uniformly 2x deeper polymer (beyond the ramp bound) keeps a large depth cost
    assert cost(ea * lam, eb * lam / 2.0, ea, eb, True) > 50.0
    # different profiles (independent abundances) stay far above any sequence bonus (~15 nats): at most
    # (S - 1) // 2 = 3 samples saturate, the majority keeps its full deviance (370 -> 81 nats here)
    lam2 = rng.uniform(1.0, 12.0, 8)
    assert cost(ea * lam, eb * lam2, ea, eb, True) > 60.0
    # one leak sample (piece b reads 0 where the genome is nearly absent): saturates at icap
    lam_leak = lam.copy()
    lam_leak[7] = 0.2
    ya, yb = ea * lam_leak, eb * lam_leak
    yb[7] = 0.0
    c_leak_ind = cost(ya, yb, ea, eb, False)
    c_leak_r1 = cost(ya, yb, ea, eb, True)
    assert c_leak_ind > 100.0 and c_leak_r1 < 14.0 + 1.0, (c_leak_ind, c_leak_r1)
    # ... but a strong mismatch in a sample where the pair is ABUNDANT (above its median depth) never saturates
    ya2, yb2 = ea * lam, eb * lam
    hi = int(np.argmax(lam))
    yb2[hi] = yb2[hi] / 5.0
    assert cost(ya2, yb2, ea, eb, True) > 100.0
    # S = 2: no sample may saturate (a strict majority must agree)
    assert cost(ya[6:], yb[6:], ea[6:], eb[6:], True) > 100.0
    # the search is skipped where the other terms already refuse the merge (exact for the merge decision)
    assert cost(ea * lam, eb * lam / off, ea, eb, True, oth=1e6) == c_ind
    # used from rank1_min_samples (5) samples on; 0 = never (S <= 4 cohorts keep the v3.x merge cost)
    assert [E.rank1_on(P, S) for S in (1, 2, 4, 5, 8, 12)] == [False, False, False, True, True, True]
    assert not E.rank1_on(E.Params(rank1_min_samples=0), 12)


def test_c28_merge_dup_veto_kernel():
    """c28: the collision veto's duplication fraction is replicon_filter._dom_stats on the summed marker vectors, and
    a merge is refused only when it rises > lim above the worse of its V-cycle-start sources."""
    from . import replicon_filter as RF
    rng = np.random.default_rng(28)
    M = 86
    is_bac = np.zeros(M, bool); is_bac[:60] = True
    is_ar = np.zeros(M, bool); is_ar[60:] = True
    ctx = SimpleNamespace(mk_bac=is_bac, mk_ar=is_ar)
    MK = np.where(rng.random((12, M)) < 0.5, rng.integers(0, 3, (12, M)) * rng.random((12, M)) * 1.2, 0.0)
    pa = np.arange(12, dtype=np.int64)
    pb = np.r_[np.full(6, -1), np.arange(6)].astype(np.int64)
    got = E._dup_frac_pairs(MK, pa, pb, is_bac, is_ar)
    for i in range(12):
        vec = MK[pa[i]] + (MK[pb[i]] if pb[i] >= 0 else 0.0)
        assert abs(got[i] - RF._dom_stats(ctx, vec)[2]) < 1e-12, i
    # two complementary halves of one genome merge; two complete genomes collide
    MK2 = np.zeros((4, M))
    MK2[0, :30] = 1.0; MK2[1, 30:60] = 1.0          # halves: 0 + 0 -> 0
    MK2[2, :60] = 1.0; MK2[3, :60] = 1.0            # complete + complete -> dup 1.0
    nd = SimpleNamespace(mk_is_bac=is_bac, mk_is_ar=is_ar)
    st = SimpleNamespace(MK=MK2, z1=np.arange(4, dtype=np.int64), z2=np.full(4, -1, np.int64), G=4)
    base = E.merge_dup_veto_base(nd, st)
    assert np.allclose(base, 0.0)
    bad = E._merge_veto(nd, st, np.array([0, 2]), np.array([1, 3]), 0.05, base)
    assert bad.tolist() == [False, True]


def test_c39_diploid_kingdom_marker_density():
    """c39: the diploid signature's kingdom test also needs a eukaryotic marker density.  Values are the measured
    polymers: c32's M. restricta sim and DEV-20's heterozygous diploid pass, the shakya64 two-genome prokaryotic
    polymer (completeness 0.39) fails on 8.8 markers per haploid Mb; marker-rich and small polymers fail as before."""
    from .replicon_filter import DiploidParams, eukaryotic_markers
    dpp = DiploidParams()
    assert eukaryotic_markers(0.3069, 21.0, 5.15e6, dpp)        # M. restricta 0.5 % het sim (4.1 / Mb)
    assert eukaryotic_markers(0.2308, 17.0, 6.50e6, dpp)        # M. restricta 1.5 % het sim (2.6 / Mb)
    assert eukaryotic_markers(0.2577, 15.0, 7.27e6, dpp)        # DEV-20 xk_S1 heterozygous diploid (2.1 / Mb)
    assert not eukaryotic_markers(0.3855, 24.0, 2.72e6, dpp)    # shakya64 s1234 prokaryotic FP (8.8 / Mb)
    assert not eukaryotic_markers(0.59, 40.0, 4.0e6, dpp)       # prokaryotic strain pair: completeness
    assert not eukaryotic_markers(0.10, 2.0, 1.2e6, dpp)        # DPANN-sized: haploid-equivalent size
    assert eukaryotic_markers(0.3855, 24.0, 2.72e6, DiploidParams(max_mk_per_mb=float("inf")))   # c32's rule


def test_c32_arm_ratio_diploid_vs_strains():
    """Folded binomial arm-ratio fit: a diploid's 1:1 arms read pi ~ 0.5, a 1:2 strain pair ~ 0.67, with unequal arm
    lengths (exposures) corrected; the c32 diploid gate (pi <= 0.56) separates them."""
    from .engine import arm_ratio_fit
    rng = np.random.default_rng(32)
    m = 3000
    e1 = rng.uniform(1.0, 4.0, m)
    e2 = rng.uniform(1.0, 4.0, m)
    for share, lo, hi in ((0.5, 0.50, 0.52), (2.0 / 3.0, 0.64, 0.69)):
        flip = rng.random(m) < 0.5
        s1 = np.where(flip, 1.0 - share, share)
        y1 = rng.poisson(15.0 * s1 * e1 * 2.0)
        y2 = rng.poisson(15.0 * (1.0 - s1) * e2 * 2.0)
        pi, llr = arm_ratio_fit(y1.astype(float), y2.astype(float), e1, e2)
        assert lo <= pi <= hi, (share, pi)
        assert (llr < 10.0) if share == 0.5 else (llr > 100.0), (share, llr)
    pi0, llr0 = arm_ratio_fit(np.zeros(3), np.zeros(3), np.ones(3), np.ones(3))
    assert pi0 == 0.5 and llr0 == 0.0



def test_d31_depth_bars_and_collapsed_core_case_b_vs_case_a():
    """Direction #31 synthetic physics test:
      - Case B (collapsed-core strain population: 15x + 8x = 23x stems, matching pi=0.65, complementary AR26 SCGs,
        arms_split=0): collapsed_core_round reunites core (0.36 Mb, 20 SCGs) + bubbly body (1.05 Mb, 6 SCGs)!
      - Case A1 (two unimodal non-bubbly species at 23x vs 17x): KEPT SEPARATE!
      - Case A2 (two 98% ANI strains sharing split bubble arms OR colliding SCGs): KEPT SEPARATE!
      - cluster_depth_bars exports calibrated (depth_mean, depth_sd, lam_core, lam_main, lam_minor, pi_main, kir_ratio)."""
    rng = np.random.default_rng(31)

    def make_case(mode: str):
        # Build two clusters: A (core, ~0.36 Mb) and B (body, ~1.05 Mb)
        # Layout: stems + 2-arm bubbles + non-arm backbone
        k = 119
        p0 = np.ones(136, np.float64) / 136.0
        # Slight shared genome TNF signature
        p_gen = p0 * (1.0 + 0.15 * rng.normal(size=136))
        p_gen = np.maximum(p_gen, 1e-4); p_gen /= p_gen.sum()

        lens, ys, Es, tnfs, gcs = [], [], [], [], []
        gfa_a, gfa_b = [], []
        bv1, bv2, bl, br = [], [], [], []
        z1_init = []
        mk_u, mk_m, mk_w = [], [], []

        def add_node(L, cov, clu, gc_val=0.33):
            idx = len(lens)
            lens.append(int(L))
            e = max(L - k + 1, 1.0) / 150.0
            Es.append([e])
            ys.append([max(float(rng.poisson(cov * e)), 1.0)])
            cnt = rng.multinomial(max(int(L), 50), p_gen).astype(np.float64)
            tnfs.append(cnt)
            gcs.append(gc_val)
            z1_init.append(clu)
            return idx

        # Cluster 0 (core, 0.36 Mb, 23x stems) and Cluster 1 (body, 1.05 Mb, 17x naive / 23x Kirchhoff flow)
        if mode == "case_b":
            # Cluster 0: 25 Kirchhoff bubbles (15x+8x arms, 24x stems) + 25x non-arm backbone (0.36 Mb)
            for i in range(25):
                st = add_node(4000, 24.0, 0)
                a1 = add_node(800, 15.5, 0)
                a2 = add_node(800, 8.5, 0)
                bv1.append(a1); bv2.append(a2); bl.append(st); br.append(-1)
                gfa_a.extend([2*st+1, 2*st+1]); gfa_b.extend([2*a1, 2*a2])
            for i in range(22):
                u = add_node(10000, 24.0, 0)
                if i < 20:
                    mk_u.append(u); mk_m.append(i); mk_w.append(1.0)
            # Cluster 1: 80 Kirchhoff bubbles (14.8x+7.2x arms, 22x stems) + 22x stems (1.05 Mb; naive ~17x)
            for i in range(80):
                st = add_node(2500, 22.0, 1)
                a1 = add_node(4500, 14.8, 1)
                a2 = add_node(4500, 7.2, 1)
                bv1.append(a1); bv2.append(a2); bl.append(st); br.append(-1)
                gfa_a.extend([2*st+1, 2*st+1]); gfa_b.extend([2*a1, 2*a2])
            for i in range(6):
                u = add_node(15000, 22.0, 1)
                mk_u.append(u); mk_m.append(20 + i); mk_w.append(1.0)
        elif mode == "case_a1_unimodal":
            # Two distinct unimodal species at 23x and 17x with ZERO bubbles and complementary/empty markers
            for i in range(36):
                u = add_node(10000, 23.5, 0)
                if i < 15:
                    mk_u.append(u); mk_m.append(i); mk_w.append(1.0)
            for i in range(70):
                u = add_node(15000, 17.0, 1)
                if i < 10:
                    mk_u.append(u); mk_m.append(15 + i); mk_w.append(1.0)
        elif mode == "case_a2_strains":
            # Two 98% ANI strains: 25 internal bubbles each PLUS 20 split bubbles (arm1 in 0, arm2 in 1) + 10 overlapping SCGs
            for i in range(25):
                st = add_node(4000, 23.0, 0); a1 = add_node(1000, 15.0, 0); a2 = add_node(1000, 8.0, 0)
                bv1.append(a1); bv2.append(a2); bl.append(st); br.append(-1)
                gfa_a.extend([2*st+1, 2*st+1]); gfa_b.extend([2*a1, 2*a2])
            for i in range(40):
                st = add_node(4000, 22.0, 1); a1 = add_node(3000, 14.5, 1); a2 = add_node(3000, 7.5, 1)
                bv1.append(a1); bv2.append(a2); bl.append(st); br.append(-1)
                gfa_a.extend([2*st+1, 2*st+1]); gfa_b.extend([2*a1, 2*a2])
            for i in range(20):
                a1 = add_node(2000, 15.0, 0); a2 = add_node(2000, 8.0, 1)
                bv1.append(a1); bv2.append(a2); bl.append(-1); br.append(-1)
            for i in range(15):
                u0 = add_node(10000, 23.0, 0); u1 = add_node(15000, 22.0, 1)
                mk_u.extend([u0, u1]); mk_m.extend([i, i]); mk_w.extend([1.0, 1.0])

        n = len(lens)
        g = SimpleNamespace(
            n=n, S=1, k=k, length=np.array(lens, np.int32),
            y=np.array(ys, np.float32), E=np.array(Es, np.float32),
            mean_rl=np.array([150.0], np.float64),
            gfa_a=np.array(gfa_a, np.int64), gfa_b=np.array(gfa_b, np.int64),
            pe_a=np.zeros(0, np.int64), pe_b=np.zeros(0, np.int64), pe_w=np.zeros((0, 1), np.float32),
            br_a=np.zeros(0, np.int64), br_b=np.zeros(0, np.int64), br_ov=np.zeros(0, np.int32),
            bub_v1=np.array(bv1, np.int64), bub_v2=np.array(bv2, np.int64),
            bub_left=np.array(bl, np.int64), bub_right=np.array(br, np.int64),
            seq_buf=np.zeros(0, np.uint8), seq_off=np.zeros(n + 1, np.int64),
            degrees=lambda: (np.zeros(n, np.int32), np.zeros(n, np.int32)),
        )
        tnf = np.array(tnfs, np.float32)
        is_ar = np.zeros(86, bool); is_ar[:26] = True
        is_bac = np.zeros(86, bool); is_bac[26:] = True
        f = SimpleNamespace(
            tnf=tnf, tnf_n=tnf.sum(1), gc=np.array(gcs, np.float32),
            scg_u=np.array(mk_u, np.int64), scg_m=np.array(mk_m, np.int64), scg_w=np.array(mk_w, np.float32),
            scg_is_bac=is_bac, scg_is_ar=is_ar, scg_names=[f"M{i}" for i in range(86)],
            scg_cov=np.ones(len(mk_u), np.float32),
            marker_names=[f"M{i}" for i in range(86)],
            is_bac=is_bac, is_ar=is_ar,
        )
        P = E.Params(depth_len_uncert=True, collapsed_core_flow=True, asym_strain_peel=True)
        nd = E.prepare(g, f, P, verbose=False, backend="python")
        st = E.State(z1=np.array(z1_init, np.int64), z2=np.full(n, -1, np.int64), G=4)
        E._rebuild_fork_bubbles(st, n)
        E.recompute_stats(nd, st, P)
        return nd, st, P

    # Case B: MUST reunite into 1 cluster AND produce explicit 2-state depth bars
    nd_b, st_b, P_b = make_case("case_b")
    bars_before = E.cluster_depth_bars(nd_b, st_b, P_b)
    assert bars_before[0]["is_2state"] and bars_before[1]["is_2state"], bars_before
    assert 0.58 <= bars_before[0]["pi_main"] <= 0.72 and 0.58 <= bars_before[1]["pi_main"] <= 0.72, bars_before
    assert bars_before[1]["lam_core"][0] > bars_before[1]["depth_mean"][0] + 2.0, bars_before[1]
    nm_b, dF_b = E.collapsed_core_round(nd_b, st_b, P_b, verbose=False)
    assert nm_b == 1 and dF_b < 0.0, (nm_b, dF_b)

    # Case A1 (unimodal distinct species): MUST stay separate (0 merges)
    nd_a1, st_a1, P_a1 = make_case("case_a1_unimodal")
    nm_a1, _ = E.collapsed_core_round(nd_a1, st_a1, P_a1, verbose=False)
    assert nm_a1 == 0, f"Case A1 unimodal species falsely merged: {nm_a1}"

    # Case A2 (separate 98% ANI strains with split arms + colliding SCGs): MUST stay separate (0 merges)
    nd_a2, st_a2, P_a2 = make_case("case_a2_strains")
    nm_a2, _ = E.collapsed_core_round(nd_a2, st_a2, P_a2, verbose=False)
    assert nm_a2 == 0, f"Case A2 separate strains falsely merged: {nm_a2}"



def test_s1_knn_seq_guard():
    """v4.3: graph-disconnected S=1 merges must refuse opposing sequence evidence (c_seq > 0)
    while still allowing linked pairs or sequence-neutral/supportive pairs (c_seq <= 0)."""
    from . import bucket_solver as BS, features as F, graph as GR
    g = GR.load_named("cook2024", verbose=False)
    P_on = E.Params(s1_knn_seq_guard=True)
    P_off = E.Params(s1_knn_seq_guard=False)
    f = F.load_features(g, verbose=False)
    nd = E.prepare(g, f, P_on, verbose=False)
    st = E.State(z1=np.arange(nd.n, dtype=np.int64), z2=np.full(nd.n, -1, dtype=np.int64), G=nd.n)
    E.recompute_stats(nd, st, P_on)
    adj = set(zip((g.gfa_a >> 1).tolist(), (g.gfa_b >> 1).tolist())) | set(zip((g.gfa_b >> 1).tolist(), (g.gfa_a >> 1).tolist()))
    cand_a, cand_b = [], []
    for i in range(min(nd.n, 80)):
        for j in range(i + 1, min(nd.n, 80)):
            if (i, j) not in adj and g.length[i] >= 1500 and g.length[j] >= 1500:
                cand_a.append(i); cand_b.append(j)
    assert cand_a, "need unlinked >=1.5kb pairs on cook2024"
    aa = np.array(cand_a[:200], dtype=np.int64)
    bb = np.array(cand_b[:200], dtype=np.int64)
    w0 = np.zeros(len(aa), dtype=np.float64)
    w1 = np.ones(len(aa), dtype=np.float64)
    ov = np.zeros(st.G, dtype=np.float64)
    e_off = E._pair_terms(nd, st, P_off, aa, bb, w0, w0, ov)
    e_on = E._pair_terms(nd, st, P_on, aa, bb, w0, w0, ov)
    e_lnk = E._pair_terms(nd, st, P_on, aa, bb, w1, w0, ov)
    opposing = e_on["c_seq"] > 0.0
    assert opposing.any(), "expected unlinked cook2024 pairs with opposing TNF c_seq > 0"
    assert np.all(e_on["size"][opposing] >= 1e3), "s1_knn_seq_guard must veto opposing unlinked S=1 merges in engine"
    assert np.all(e_on["size"][~opposing] == e_off["size"][~opposing]), "s1_knn_seq_guard must not perturb c_seq <= 0 pairs"
    assert np.all(e_lnk["size"] == e_off["size"]), "linked S=1 pairs must bypass s1_knn_seq_guard in engine"
    bstore = BS.BucketStore(nd, st, P_on)
    t_on, _ = BS._bucket_pair_terms(nd, st, bstore, P_on, aa, bb, w0, w0, ov)
    t_off, _ = BS._bucket_pair_terms(nd, st, bstore, P_off, aa, bb, w0, w0, ov)
    t_lnk, _ = BS._bucket_pair_terms(nd, st, bstore, P_on, aa, bb, w1, w0, ov)
    opp_b = t_on["c_seq"] > 0.0
    assert opp_b.any() and np.all(t_on["size"][opp_b] >= 1e3), "bucket_solver must veto opposing unlinked S=1 merges"
    assert np.all(t_on["size"][~opp_b] == t_off["size"][~opp_b]), "bucket_solver guard must preserve c_seq <= 0 pairs"
    assert np.all(t_lnk["size"] == t_off["size"]), "linked S=1 pairs must bypass s1_knn_seq_guard in bucket_solver"

if __name__ == "__main__":
    tests = [
        test_s1_knn_seq_guard,
        test_blind_judge_firewall,
        test_firewall_every_file,
        test_nb2_deviance_exactness,
        test_fine_merge_symmetry_closed_circle_tip,
        test_cavity_pair_ghost_immunity_and_true_shared_stem,
        test_copy2_scale_invariance,
        test_piecewise_scg_and_euk_guard,
        test_uemb_auto_disable_low_snr,
        test_fork_rshift_and_s1_dup_guard,
        test_deterministic_solve,
        test_completion_remerges_noise_sorted_sibling_not_distinct_depth,
        test_copy_absorb_unique_host_and_vetoes,
        test_sister_keys_scoping,
        test_starved_sister_fork_kirchhoff_gate,
        test_c19_rank1_merge_depth_offset_and_sample_islands,
        test_c28_merge_dup_veto_kernel,
        test_c32_arm_ratio_diploid_vs_strains,
        test_c39_diploid_kingdom_marker_density,
        test_d31_depth_bars_and_collapsed_core_case_b_vs_case_a,
    ]
    for fn in tests:
        fn()
        print(f"PASS  {fn.__name__}")
    print(f"ALL {len(tests)}/{len(tests)} PHYSICS & FIREWALL TESTS PASSED.")
