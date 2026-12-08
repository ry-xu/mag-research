"""Comprehensive unit, firewall, invariance, and #C58 determinism tests for opus_onephase modules.

Covers:
  - AST blind-judge & legacy-quarantine firewall across all non-devloop modules
  - graph.py: bidirected end_adjacency symmetry, assert_writable guardrails
  - phase.py: Exact Marginal Block-EM on 4 canonical synthetic scenarios
              (diploid_1to1, quasi_95_5, strains_25_15_S1, tied_total_S4)
  - walks.py: copy-1 circular closure with attached error tip, simple bubble pop,
              micro-tip bypass, nested superbubble pop, medium dead-end tip bypass,
              PE-guided repeat threading vs ambiguous stop
  - readout.py: exact (k-1) splicing (+ and - RC), non-adjacent split (zero N's),
                circular overlap trim, clean_circular_scraps, sparse g.uid paths
  - metric.py: UEMB binary round-trip on sparse g.uid
  - c4 contiguity: sub-k overlap bridges, cavity flow pruning, redundant fold-back branch suppression,
                   walk-end joins (unique / ambiguous / PE-resolved) and circularisation via a join path
  - c8 purity shield (INLOOP conflict-component peel) as ported into the c7 filter
  - c10 provenance: wild15 clean4 resolver, content-keyed graph cache (no legacy adoption, c12), input_sha256,
                    worktree-wide repo_git_dirty, UEMB alignment refusal
  - c11 walk-end join policies (two_copy / anchored / all), ported in c12
  - c12 features v3: code-keyed feature cache (no pre-v3 reads, provenance), copy-conserving hit projection
  - c37 low-depth one-to-one read-pair links (engine.weak_pe_links) and closed sub-min circles (run.small_circle_bins)
  - End-to-end #C58 bit-exact SHA-256 determinism (--e2e on cook2024)
"""
from __future__ import annotations

import ast
import dataclasses
import hashlib
import struct
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from . import metric as M
from . import phase as PH
from . import readout as RO
from . import replicon_filter as RF
from . import walks as WK
from .graph import Graph, assert_writable


def _rc(seq: str) -> str:
    return seq.translate(str.maketrans("ACGTacgt", "TGCAtgca"))[::-1]


def _make_graph(seqs: list[str], k: int, gfa_edges: list[tuple[int, int]],
                depth: np.ndarray, pe_edges: list[tuple[int, int, float]] = (),
                uids: list[int] | None = None,
                bubbles: list[tuple[int, int, int, int]] = ()) -> Graph:
    """Construct a real Graph dataclass from explicit sequences & bidirected end edges."""
    n = len(seqs)
    S = depth.shape[1]
    enc = [s.encode("ascii") for s in seqs]
    lens = np.array([len(s) for s in seqs], dtype=np.int32)
    offs = np.zeros(n + 1, dtype=np.int64)
    np.cumsum(lens, out=offs[1:])
    buf = np.frombuffer(b"".join(enc), dtype=np.uint8).copy()
    E = np.repeat(np.maximum(lens[:, None].astype(np.float32) / 150.0, 1.0), S, axis=1)
    y = (depth.astype(np.float32) * E).astype(np.float32)
    if gfa_edges:
        ga = np.array([a for a, _ in gfa_edges], dtype=np.int64)
        gb = np.array([b for _, b in gfa_edges], dtype=np.int64)
    else:
        ga = np.zeros(0, dtype=np.int64)
        gb = np.zeros(0, dtype=np.int64)
    if pe_edges:
        pa = np.array([a for a, _, _ in pe_edges], dtype=np.int64)
        pb = np.array([b for _, b, _ in pe_edges], dtype=np.int64)
        pw = np.zeros((len(pe_edges), S), dtype=np.float32)
        for i, (_, _, w) in enumerate(pe_edges):
            pw[i, :] = w / S
    else:
        pa = np.zeros(0, dtype=np.int64)
        pb = np.zeros(0, dtype=np.int64)
        pw = np.zeros((0, S), dtype=np.float32)
    if bubbles:
        bl = np.array([x[0] for x in bubbles], dtype=np.int64)
        br = np.array([x[1] for x in bubbles], dtype=np.int64)
        bv1 = np.array([x[2] for x in bubbles], dtype=np.int64)
        bv2 = np.array([x[3] for x in bubbles], dtype=np.int64)
        bgnb = np.full(len(bubbles), np.nan, dtype=np.float32)
        bcls = np.array(["bubble"] * len(bubbles), dtype="<U16")
    else:
        bl = np.zeros(0, dtype=np.int64)
        br = np.zeros(0, dtype=np.int64)
        bv1 = np.zeros(0, dtype=np.int64)
        bv2 = np.zeros(0, dtype=np.int64)
        bgnb = np.zeros(0, dtype=np.float32)
        bcls = np.zeros(0, dtype="<U16")
    uid_arr = np.array(uids if uids is not None else list(range(n)), dtype=np.int64)
    return Graph(
        name="synth", src="synth", k=k, S=S, n=n,
        uid=uid_arr, length=lens, seq_off=offs, seq_buf=buf,
        y=y, E=E, kmer_cov=depth.sum(1).astype(np.float32), reads=y.copy(),
        gfa_a=ga, gfa_b=gb,
        pe_a=pa, pe_b=pb, pe_w=pw, pe_kind="pe95",
        insert_med=[350.0] * S, mean_rl=[150.0] * S,
        bub_left=bl, bub_right=br, bub_v1=bv1, bub_v2=bv2, bub_gnb=bgnb, bub_class=bcls,
    )


def test_ast_firewall_and_guardrails():
    """Zero forbidden imports across all non-devloop opus_onephase modules, plus RO volume guard."""
    pkg_dir = Path(__file__).resolve().parent
    forbidden = (
        "bettercheck", "BetterCheck", "HOLDOUT", "devloop",
        "bettermags.v4", "bettermags.unified",
        "score_v3_dev", "fast_score",
        "checkm2", "gunc", "gtdbtk", "megahit",
    )
    checked = 0
    for py in sorted(pkg_dir.glob("*.py")):
        if py.name.startswith("test_"):
            continue
        tree = ast.parse(py.read_text(encoding="utf-8"), filename=str(py))
        checked += 1
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    for bad in forbidden:
                        assert bad not in alias.name, f"Forbidden import {alias.name} in {py.name}"
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                for bad in forbidden:
                    assert bad not in mod, f"Forbidden from-import {mod} in {py.name}"
                    for alias in node.names:
                        assert bad not in alias.name, f"Forbidden symbol {alias.name} in {py.name}"
    assert checked >= 8, f"Expected >=8 engine modules audited, got {checked}"
    # Guardrails: read-only volumes MUST raise PermissionError
    from .graph import FORBIDDEN
    for bad_root in [r + "/foo" for r in FORBIDDEN]:
        raised = False
        try:
            assert_writable(Path(bad_root))
        except PermissionError:
            raised = True
        assert raised, f"assert_writable failed to block {bad_root}"


def test_graph_end_adjacency_symmetry():
    """Bidirected end_adjacency must be symmetric and preserve exact endpoints."""
    g = _make_graph(
        ["ACGTACGTAC", "CGTACGTTTT", "ACGTTTTAAA"], k=7,
        gfa_edges=[(1, 2), (3, 4)],
        depth=np.array([[10.0], [10.0], [10.0]], np.float32),
    )
    ptr, nbr = g.end_adjacency()
    for e in range(2 * g.n):
        for nb in nbr[ptr[e]:ptr[e + 1]]:
            nb = int(nb)
            back = nbr[ptr[nb]:ptr[nb + 1]]
            assert e in back, f"Asymmetric GFA edge {e} -> {nb}"
    dl, dr = g.degrees()
    assert dl.tolist() == [0, 1, 1] and dr.tolist() == [1, 1, 0]


def _make_synth_phasing_graph(d_a: list[float], d_b: list[float], n_bub: int = 400,
                              block_sz: int = 4, seed: int = 42):
    """Build a synthetic chain of linked allelic bubbles with known cis/trans truth."""
    rng = np.random.default_rng(seed)
    S = len(d_a)
    d_a = np.asarray(d_a, np.float64)
    d_b = np.asarray(d_b, np.float64)
    # 2*n_bub bubble nodes + n_bub+1 stem nodes
    n_stem = n_bub + 1
    n = n_stem + 2 * n_bub
    seqs = ["A" * 600 if i < n_stem else "C" * 300 for i in range(n)]
    depths = np.zeros((n, S), np.float32)
    gfa_edges = []
    pe_edges = []
    bubbles = []
    truth_a = set()
    truth_b = set()
    for i in range(n_stem):
        # Poisson-like noise around d_a + d_b
        mu = (d_a + d_b) * (600.0 / 150.0)
        depths[i] = np.maximum(rng.poisson(np.maximum(mu, 0.1)) / (600.0 / 150.0), 0.1)
    for b in range(n_bub):
        u_a = n_stem + 2 * b
        u_b = n_stem + 2 * b + 1
        # Randomly flip which index is strain A vs B to test phase invariance!
        if rng.random() < 0.5:
            va, vb = u_a, u_b
        else:
            va, vb = u_b, u_a
        truth_a.add(va)
        truth_b.add(vb)
        E_u = 300.0 / 150.0
        depths[va] = np.maximum(rng.poisson(np.maximum(d_a * E_u, 0.05)) / E_u, 0.05)
        depths[vb] = np.maximum(rng.poisson(np.maximum(d_b * E_u, 0.05)) / E_u, 0.05)
        # GFA: stem b right -> va left & vb left; va right & vb right -> stem b+1 left
        gfa_edges += [(2 * b + 1, 2 * va), (2 * b + 1, 2 * vb),
                      (2 * va + 1, 2 * (b + 1)), (2 * vb + 1, 2 * (b + 1))]
        bubbles.append((b, b + 1, u_a, u_b))
    # Add cis PE links within blocks of size block_sz
    for blk_start in range(0, n_bub, block_sz):
        blk_end = min(n_bub, blk_start + block_sz)
        for b in range(blk_start, blk_end - 1):
            # link truth_a[b] <-> truth_a[b+1] and truth_b[b] <-> truth_b[b+1]
            u1_0, u1_1 = n_stem + 2 * b, n_stem + 2 * b + 1
            u2_0, u2_1 = n_stem + 2 * (b + 1), n_stem + 2 * (b + 1) + 1
            a1 = u1_0 if u1_0 in truth_a else u1_1
            b1 = u1_1 if a1 == u1_0 else u1_0
            a2 = u2_0 if u2_0 in truth_a else u2_1
            b2 = u2_1 if a2 == u2_0 else u2_0
            pe_edges.append((2 * a1 + 1, 2 * a2, 12.0))
            pe_edges.append((2 * b1 + 1, 2 * b2, 12.0))
    g = _make_graph(seqs, k=65, gfa_edges=gfa_edges, depth=depths, pe_edges=pe_edges, bubbles=bubbles)
    return g, truth_a, truth_b


def test_phase_exact_marginal_block_em():
    """Exact Marginal Block-EM: 0 FP on 1:1 diploid & 95:5 quasispecies, >=98% accuracy on S=1 & tied-total S=4."""
    # 1) 1:1 diploid: exact L1-L0 == 0 -> NO fork
    g1, _, _ = _make_synth_phasing_graph([20.0, 20.0], [20.0, 20.0], n_bub=100, block_sz=4, seed=1)
    r1 = PH.PhaseIndex(g1).phase_split(np.arange(g1.n))
    assert r1.score <= 0.0 and r1.reason != "ok", f"diploid_1to1 false positive: {r1.score:.2f} {r1.reason}"

    # 2) 95:5 quasispecies: minor AF < 8% -> NO fork
    g2, _, _ = _make_synth_phasing_graph([95.0], [5.0], n_bub=100, block_sz=4, seed=2)
    r2 = PH.PhaseIndex(g2).phase_split(np.arange(g2.n))
    assert r2.score <= 0.0 and r2.reason != "ok", f"quasi_95_5 false positive: {r2.score:.2f} {r2.reason}"

    # 3) Single-sample 25x vs 15x strains -> FORK + >=98% branch accuracy
    g3, ta3, tb3 = _make_synth_phasing_graph([25.0], [15.0], n_bub=400, block_sz=4, seed=3)
    r3 = PH.PhaseIndex(g3).phase_split(np.arange(g3.n))
    assert r3.score > 20.0 and len(r3.branches_A) > 0, f"strains_25_15_S1 missed: {r3.score:.2f} {r3.reason}"
    sa3 = set(r3.branches_A.tolist())
    sb3 = set(r3.branches_B.tolist())
    acc1 = (len(sa3 & ta3) + len(sb3 & tb3)) / max(1, len(sa3) + len(sb3))
    acc2 = (len(sa3 & tb3) + len(sb3 & ta3)) / max(1, len(sa3) + len(sb3))
    assert max(acc1, acc2) >= 0.98, f"strains_25_15_S1 low acc={max(acc1, acc2):.4f}"

    # 4) Tied-total 4-sample strains ([25,15,10,30] vs [15,25,30,10]) -> FORK + >=98% acc
    g4, ta4, tb4 = _make_synth_phasing_graph([25.0, 15.0, 10.0, 30.0], [15.0, 25.0, 30.0, 10.0],
                                             n_bub=120, block_sz=4, seed=4)
    r4 = PH.PhaseIndex(g4).phase_split(np.arange(g4.n))
    assert r4.score > 50.0 and len(r4.branches_A) > 0, f"tied_total_S4 missed: {r4.score:.2f} {r4.reason}"
    sa4 = set(r4.branches_A.tolist())
    sb4 = set(r4.branches_B.tolist())
    acc1 = (len(sa4 & ta4) + len(sb4 & tb4)) / max(1, len(sa4) + len(sb4))
    acc2 = (len(sa4 & tb4) + len(sb4 & ta4)) / max(1, len(sa4) + len(sb4))
    assert max(acc1, acc2) >= 0.98, f"tied_total_S4 low acc={max(acc1, acc2):.4f}"


def test_walks_circle_bubble_tips_and_readout():
    """WalkTracer + readout: exact circle closure with attached error tip, bubble pop, RC splicing, zero N's."""
    # Build a 2-unitig circle of k=11 (ov=10) + an attached short dead-end error tip on node 0 right
    ov = "ACGTACGTAC"  # len 10
    mid0 = "TTTTGGGGCCCCAAAATTTT"  # 20
    mid1 = "GCTAGCTAGCTAGCTAGCTA"  # 20
    ov2 = "CGTACGTACG"  # len 10
    s0 = ov + mid0 + ov2       # 40 bp
    s1 = ov2 + mid1 + ov       # 40 bp
    s_tip = ov2 + "AAAAAAAA"   # 18 bp dead-end tip off 0's right end
    # Circle edges: 0+ -> 1+ (end 1 -> end 2), 1+ -> 0+ (end 3 -> end 0), plus error tip (end 1 -> end 4)
    g = _make_graph(
        [s0, s1, s_tip], k=11,
        gfa_edges=[(1, 2), (3, 0), (1, 4)],
        depth=np.array([[50.0], [50.0], [5.0]], np.float32),
        uids=[100, 250, 999],
    )
    tr = WK.WalkTracer(g)
    walks = tr.trace(np.array([0, 1, 2]), np.array([1, 1, 1]))
    # Circle must close cleanly on (0+, 1+) and NOT hijack into tip 2
    assert any(len(w) == 2 and {u for u, _ in w} == {0, 1} for w in walks), f"Circle hijacked: {walks}"
    with tempfile.TemporaryDirectory() as td:
        man = RO.write_bins(g, {"bin0": walks}, Path(td), min_bin_bp=0, min_contig_bp=10,
                            min_circ_bp=10, clean_circular_scraps=False)
        assert man["bins"]["bin0"]["n_circular"] == 1
        # Exact spliced circle length = len(s0) + len(s1) - 2*ov = 40 + 40 - 20 = 60 bp
        fa = (Path(td) / "kept_bins" / "bin0.fa").read_text()
        recs = [line.strip() for line in fa.splitlines() if not line.startswith(">")]
        assert len(recs[0]) == 60 and "N" not in recs[0]
        # Verify sparse uid preserved in contigs.paths.tsv
        ptsv = (Path(td) / "contigs.paths.tsv").read_text()
        assert "100+" in ptsv and "250+" in ptsv

    # Test simple bubble popping + RC splicing
    b_pre = "A" * 300 + ov
    b_hi = ov + "G" * 120 + ov2
    b_lo = ov + "T" * 120 + ov2
    b_suf_rc = _rc(ov2 + "C" * 300)  # stored on reverse strand -> must be traversed as minus!
    g2 = _make_graph(
        [b_pre, b_hi, b_lo, b_suf_rc], k=11,
        # 0+ -> 1+, 0+ -> 2+, 1+ -> 3-, 2+ -> 3- (entering 3- is end 2*3+1 = 7)
        gfa_edges=[(1, 2), (1, 4), (3, 7), (5, 7)],
        depth=np.array([[40.0], [30.0], [10.0], [40.0]], np.float32),
    )
    tr2 = WK.WalkTracer(g2)
    ws2 = tr2.trace(np.array([0, 1, 2, 3]), np.array([1, 1, 1, 1]))
    assert len(ws2) == 1, f"Bubble not popped cleanly: {ws2}"
    used_nodes = [u for u, _ in ws2[0]]
    assert 1 in used_nodes and 2 not in used_nodes, f"Wrong allele picked: {ws2[0]}"
    # Spell and check exact expected sequence (no overlap mismatch!)
    seq2 = RO.spell(g2, ws2[0], circular=False)
    expected = "A" * 300 + ov + "G" * 120 + ov2 + "C" * 300
    assert seq2 == expected or _rc(seq2) == expected, "RC splice mismatch!"


def test_walks_v2_superbubble_indel_tip_repeat_and_readout_gate():
    """WalkTracer V2: 0-node indel bubble, nested 2-hop superbubble, medium dead-end tip bypass,
    depth-inferred repeat threading, and readout parking of rejected bins + S8 provenance."""
    k = 11
    ov = "ACGTACGTAC"
    ov2 = "CGTACGTACG"
    ov3 = "GTACGTACGT"
    ov4 = "TACGTACGTA"
    # 1) Nested 2-hop superbubble: 0 -> (1 -> 2) vs (3) -> 4, where branch 1->2 is deeper
    s0 = "A" * 400 + ov
    s1 = ov + "C" * 100 + ov2
    s2 = ov2 + "G" * 100 + ov3
    s3 = ov + "T" * 150 + ov3
    s4 = ov3 + "A" * 400
    g_sb = _make_graph(
        [s0, s1, s2, s3, s4], k=k,
        gfa_edges=[(1, 2), (3, 4), (5, 8), (1, 6), (7, 8)],
        depth=np.array([[40.0], [30.0], [30.0], [10.0], [40.0]], np.float32),
    )
    tr_sb = WK.WalkTracer(g_sb)
    ws_sb = tr_sb.trace(np.arange(5), np.ones(5, np.int64))
    assert len(ws_sb) == 1, f"Nested superbubble not popped: {ws_sb}"
    nodes_sb = [u for u, _ in ws_sb[0]]
    assert 0 in nodes_sb and 1 in nodes_sb and 2 in nodes_sb and 4 in nodes_sb and 3 not in nodes_sb

    # 2) 0-node direct-edge indel bubble: 0 -> 1 -> 2 AND 0 -> 2 (minor insertion 1 consumed)
    g_in = _make_graph(
        [s0, ov + "C" * 100 + ov3, s4], k=k,
        gfa_edges=[(1, 2), (3, 4), (1, 4)],
        depth=np.array([[40.0], [10.0], [40.0]], np.float32),
    )
    ws_in = WK.WalkTracer(g_in).trace(np.arange(3), np.ones(3, np.int64))
    assert len(ws_in) == 1 and [u for u, _ in ws_in[0]] in ([0, 2], [2, 0]), f"Indel bubble failed: {ws_in}"

    # 3) Non-destructive medium dead-end tip bypass (600 bp strict graph dead end off 0->1)
    s_mtip = ov + "G" * 590  # 600 bp (> tip_max_bp, < 1500 bp), strict graph dead end
    g_mt = _make_graph(
        ["A" * 2000 + ov, ov + "C" * 2000, s_mtip], k=k,
        gfa_edges=[(1, 2), (1, 4)],
        depth=np.array([[20.0], [20.0], [20.0]], np.float32),
    )
    ws_mt = WK.WalkTracer(g_mt).trace(np.arange(3), np.ones(3, np.int64))
    # Main walk stitches 0+1 AND medium tip 2 is preserved as its own contig (zero completeness loss!)
    assert any({u for u, _ in w} == {0, 1} for w in ws_mt), f"Main walk broken by medium tip: {ws_mt}"
    assert any({u for u, _ in w} == {2} for w in ws_mt), f"Medium tip wrongly discarded: {ws_mt}"

    # 4) Depth-inferred internal repeat copy budget: 2-copy repeat node 2 threaded cleanly via PE
    # Path A: 0 -> 2 -> 1; Path B: 3 -> 2 -> 4; copies input = all 1, depth[2] = 2x median!
    g_rep = _make_graph(
        ["A" * 1200 + ov, ov2 + "C" * 1200, ov + "G" * 200 + ov2,
         "T" * 1200 + ov, ov2 + "A" * 1200], k=k,
        gfa_edges=[(1, 4), (5, 2), (7, 4), (5, 8)],
        depth=np.array([[20.0], [20.0], [42.0], [20.0], [20.0]], np.float32),
        pe_edges=[(1, 2, 15.0), (7, 8, 15.0)],
    )
    ws_rep = WK.WalkTracer(g_rep).trace(np.arange(5), np.ones(5, np.int64))
    sets_rep = [{u for u, _ in w} for w in ws_rep]
    assert {0, 2, 1} in sets_rep and {3, 2, 4} in sets_rep, f"2-copy repeat not threaded: {ws_rep}"

    # 5) readout.write_bins parks exactly the bins the caller rejects (replicon_filter's gate decides) into
    # unbinned_shards/, keeps the rest, and stamps the S8 git provenance
    g_ro = _make_graph(["A" * 40000, "C" * 30000, "G" * 20000], k=k, gfa_edges=[], depth=np.ones((3, 1), np.float32) * 20)
    paths_ro = {"keep_a": [[(0, True)]], "park_b": [[(1, True)]], "keep_c": [[(2, True)]]}
    with tempfile.TemporaryDirectory() as td:
        man = RO.write_bins(g_ro, paths_ro, Path(td), min_bin_bp=10000,
                            reject={"keep_a": None, "park_b": "sub150k_incoherent", "keep_c": None})
        assert set(man["bins"].keys()) == {"keep_a", "keep_c"}, f"Unexpected kept bins: {list(man['bins'])}"
        assert man["n_parked_shards"] == 1 and man["parked_shards"]["park_b"]["reason"] == "sub150k_incoherent"
        assert {p.stem for p in (Path(td) / "unbinned_shards").glob("*.fa")} == {"park_b"}
        assert "git_sha" in man and "repo_head_sha" in man and "git_dirty" in man, "Missing S8 git provenance in manifest"


def test_uemb_load():
    """Binary UEMB loader aligns records onto a sparse g.uid and ignores absent uids (the engine's prepare()
    calibrates / auto-disables the embedding; see test_engine.test_uemb_auto_disable_low_snr)."""
    rng = np.random.default_rng(7)
    n_cl, per_cl = 16, 5
    n = n_cl * per_cl
    dim = n_cl
    uids = [100 + 7 * i for i in range(n)]
    seqs = ["ACGT" * 300 for _ in range(n)]  # 1200 bp >= 1000 bp calibration floor
    # 16 orthogonal clusters of 5 nodes with PE links within each cluster
    pe = [(2 * (c * per_cl + j) + 1, 2 * (c * per_cl + j + 1), 10.0)
          for c in range(n_cl) for j in range(per_cl - 1)]
    g = _make_graph(seqs, k=65, gfa_edges=[], depth=np.ones((n, 1), np.float32) * 10.0,
                    pe_edges=pe, uids=uids)
    # Write binary UEMB slab with strong cluster signal + extra absent uids
    recs = []
    for i, u in enumerate(uids):
        base = np.zeros(dim, np.float32); base[i // per_cl] = 1.0
        vec = base + 0.08 * rng.normal(size=dim).astype(np.float32)
        vec /= np.linalg.norm(vec)
        recs.append((u, vec))
    recs.append((999999, np.eye(dim, dtype=np.float32)[0]))  # absent uid should be ignored cleanly
    with tempfile.TemporaryDirectory() as td:
        up = Path(td) / "test_uemb.bin"
        buf = bytearray(struct.pack("<4sII", b"UEMB", len(recs), dim))
        for u, vec in recs:
            buf += struct.pack("<I", u) + vec.astype("<f4").tobytes()
        up.write_bytes(bytes(buf))
        st = {}
        emb, ok = M.load_uemb(g, up, stats=st)
        assert ok.all() and emb.shape == (n, dim) and st == {"n_rec": n + 1, "dim": dim, "n_rec_matched": n}
        for i, (u, vec) in enumerate(recs[:n]):
            assert np.array_equal(emb[i], vec), "UEMB record not aligned to its dense index"


def _rand_seq(rng, n, gc=0.5):
    p = [(1 - gc) / 2, gc / 2, gc / 2, (1 - gc) / 2]
    return "".join(rng.choice(list("ACGT"), size=n, p=p))


def test_replicon_filter_orf_scan_both_strands():
    """6-frame stop-free ORF coverage matches a brute-force reference on both strands (regression: minus-strand
    stops are TTA/CTA/TCA in plus orientation)."""
    rng = np.random.default_rng(7)
    stops = {"TAA", "TAG", "TGA"}

    def ref(sq, minc):
        n = len(sq)
        cov = np.zeros(n, bool)
        for strand in (0, 1):
            t = sq if strand == 0 else _rc(sq)
            for fr in range(3):
                st, p = fr, fr
                while p + 3 <= n:
                    if t[p:p + 3] in stops:
                        if p - st >= 3 * minc:
                            idx = np.arange(st, p)
                            cov[idx if strand == 0 else n - 1 - idx] = True
                        st = p + 3
                    p += 3
                if p - st >= 3 * minc:
                    idx = np.arange(st, p)
                    cov[idx if strand == 0 else n - 1 - idx] = True
        return int(cov.sum())

    for trial in range(6):
        sq = _rand_seq(rng, 3000 + trial, gc=0.3 + 0.08 * trial)
        x = RF._B2I[np.frombuffer(sq.encode(), np.uint8)]
        got = int(RF._orf_cover(x, 30))
        want = ref(sq, 30)
        assert abs(got - want) <= 6, f"ORF cover {got} vs reference {want}"
    orf = "ATG" + "".join(rng.choice(["GCT", "AAA", "CTG", "GGC"], 300)) + "TAA"
    assert RF.coding_fraction([_rc(orf)], 100) > 0.95, "minus-strand ORF not detected"


def _two_replicon_graph(depth_a, depth_b, n_per=8, L=3000, gc_b=0.5):
    rng = np.random.default_rng(11)
    seqs = [_rand_seq(rng, L, 0.5) for _ in range(n_per)] + [_rand_seq(rng, L, gc_b) for _ in range(n_per)]
    edges = [(2 * i + 1, 2 * (i + 1)) for i in range(n_per - 1)]
    edges += [(2 * i + 1, 2 * (i + 1)) for i in range(n_per, 2 * n_per - 1)]
    dep = np.array([[depth_a]] * n_per + [[depth_b]] * n_per, np.float32)
    g = _make_graph(seqs, k=21, gfa_edges=edges, depth=dep)
    from .features import tnf_counts
    f = SimpleNamespace(tnf=tnf_counts(g), scg_u=np.zeros(0, np.int64), scg_m=np.zeros(0, np.int64),
                        scg_w=np.zeros(0, np.float32), scg_names=np.array(["m0"]),
                        scg_is_bac=np.array([True]), scg_is_ar=np.array([False]))
    return g, f


def test_replicon_filter_split_rescue_and_null():
    """A 2-depth soup of two disjoint replicons splits exactly along them; one co-abundant replicon does not."""
    sp = RF.SplitParams(min_child_bp=10_000)
    for da, db, expect in ((10.0, 40.0, True), (20.0, 20.0, False)):
        g, f = _two_replicon_graph(da, db)
        ctx = RF.build_context(g, f)
        adj = RO.Adjacency(g)
        tr = WK.WalkTracer(g)
        nodes = np.arange(g.n)
        c = RF.Candidate("b0", nodes, np.ones(g.n, np.int64), np.zeros(g.n, bool))
        c.contigs = RO.assemble_contigs(g, adj, tr.trace(nodes, np.ones(g.n, np.int64)))
        out, log = RF.split_rescue(ctx, {"b0": c}, assemble=lambda ws, root=None: RO.assemble_contigs(g, adj, ws),
                                   tracer=tr, sp=sp)
        if expect:
            assert sorted(out) == ["b0s0", "b0s1"], f"soup not split: {log}"
            parts = sorted(tuple(sorted(int(u) // 8 for u in kc.nodes)) for kc in out.values())
            assert parts == [tuple([0] * 8), tuple([1] * 8)], f"impure children: {parts}"
            assert log[0]["mode"] == "depth" and log[0]["n50_retention"] >= 0.5
        else:
            assert list(out) == ["b0"] and not [r for r in log if "rejected" not in r], f"false split: {log}"


def test_replicon_filter_gate_rules():
    """Gate needs positive evidence: soups and S>=2 fragments-of-parent park; closed / distinct small
    replicons and S=1 look-alikes (organelle vs fragment undecidable) are kept."""
    base = dict(bp=60_000.0, n_ctg=3.0, n50=40_000.0, n50_frac=0.66, max_frac=0.66, circ_frac=0.0, scg_dup_frac=0.0,
                dchi=0.0, par_dz=5.0, par_tnf=50.0, scg_present=0.0, tot_depth=30.0)
    assert RF.gate_decision(dict(base), 4) is None
    assert RF.gate_decision({**base, "bp": 5e6, "n50": 3e5, "scg_dup_frac": 0.8}, 1) == "soup_scg_dup"
    assert RF.gate_decision({**base, "bp": 2e6, "n50": 3e5, "dchi": 1.5}, 1) is None
    assert RF.gate_decision({**base, "bp": 2e5, "n50": 5e4, "dchi": 1.5}, 1) is None   # <500 kb: phage-safe
    # v4.1-r2 / purity-s1: emitted-contig microtangle, sub-gene mixture & mega-dustball gates (diploids, euks & N50>=1k proks spared)
    assert RF.gate_decision({**base, "bp": 3.74e6, "n_ctg": 5616.0, "n50": 905.0, "scg_present": 1.0, "scg_comp": 0.012}, 1) == "shattered_microtangle"
    # Loophole A: geom n50>=1000 must NOT hide emitted_n50<1000
    assert RF.gate_decision({**base, "bp": 1.54e6, "n_ctg": 1400.0, "n50": 1388.0, "emitted_n_ctg": 2858.0, "emitted_n50": 639.0, "scg_present": 6.0, "scg_comp": 0.10}, 1) == "shattered_microtangle"
    # Loophole B: >=1 Mb sub-gene (emitted N50<1000, >=1500 ctgs) mixture defeated scg_comp<0.15 via birthday-paradox marker pooling
    assert RF.gate_decision({**base, "bp": 2.5e6, "n_ctg": 3200.0, "n50": 750.0, "scg_present": 20.0, "scg_comp": 0.34, "scg_dup_frac": 0.03}, 1) == "shattered_subgene_mix"
    # Low-cov prok (N50>=1000), tiny CPR (<1 Mb), diploids & real eukaryotes all spared
    assert RF.gate_decision({**base, "bp": 2.0e6, "n_ctg": 1900.0, "n50": 1150.0, "scg_present": 15.0, "scg_comp": 0.24}, 1) is None
    assert RF.gate_decision({**base, "bp": 0.46e6, "n_ctg": 660.0, "n50": 1125.0, "scg_present": 15.0, "scg_comp": 0.25}, 1) is None
    assert RF.gate_decision({**base, "bp": 12.0e6, "n_ctg": 14000.0, "n50": 1250.0, "scg_present": 15.0, "scg_comp": 0.24}, 1) == "shattered_dustball"
    assert RF.gate_decision({**base, "bp": 14.3e6, "n_ctg": 13472.0, "n50": 950.0, "scg_present": 15.0, "scg_comp": 0.258, "diploid": 1.0}, 1) is None
    assert RF.gate_decision({**base, "bp": 12.4e6, "n_ctg": 9149.0, "n50": 2272.0, "scg_present": 15.0, "scg_comp": 0.227}, 1) is None
    fop = {**base, "par_dz": 0.3, "par_tnf": 5.0}
    assert RF.gate_decision(fop, 4) == "fragment_of_parent"
    assert RF.gate_decision(fop, 1) is None
    assert RF.gate_decision({**fop, "circ_frac": 1.0}, 4) is None
    plasmid = {**base, "n_ctg": 12.0, "n50": 12_000.0, "n50_frac": 0.2, "max_frac": 0.44, "par_dz": 5.3, "par_tnf": 147.0}
    assert RF.gate_decision(plasmid, 4) is None
    assert RF.gate_decision(plasmid, 1) == "sub150k_incoherent"
    # c7: the same plasmid with two extra short contigs (N50/bp 0.193) keeps its dominant 26 kb contig -> kept
    plasmid2 = {**plasmid, "bp": 63_260.0, "n_ctg": 14.0, "n50": 12_215.0, "n50_frac": 0.193, "max_frac": 0.413}
    assert RF.gate_decision(plasmid2, 4) is None
    assert RF.gate_decision({**plasmid2, "max_frac": 0.15}, 4) == "sub150k_incoherent"
    shard = {**base, "n_ctg": 40.0, "n50": 1_500.0, "n50_frac": 0.03, "max_frac": 0.05}
    assert RF.gate_decision(shard, 4) == "sub150k_incoherent"


def test_c19_spanned_repeat_crossing():
    """c19 join_policy "spanned": a 2-copy repeat R between flanks A1 -> R -> B1 and A2 -> R -> B2 is crossed only
    on read pairs spanning it from single-copy sequence (end links A1 -> B1), never by guess or bare budget
    elimination; once one pairing is spanned the other is forced; PE that favours no exit stops the walk; the
    pre-c19 policies keep their behaviour."""
    rng = np.random.default_rng(19)
    k = 31
    oa, ob = _rand_seq_c4(rng, k - 1), _rand_seq_c4(rng, k - 1)
    seqs = [_rand_seq_c4(rng, 3000) + oa, ob + _rand_seq_c4(rng, 3000), oa + _rand_seq_c4(rng, 200) + ob,
            _rand_seq_c4(rng, 3000) + oa, ob + _rand_seq_c4(rng, 3000)]
    # A1 = 0, B1 = 1, R = 2 (2 copies), A2 = 3, B2 = 4; A1.right -> R.left, R.right -> B1.left, ...
    edges = [(1, 4), (5, 2), (7, 4), (5, 8)]
    depth = np.array([[20.0], [20.0], [41.0], [20.0], [20.0]], np.float32)

    def walks(pe, policy="spanned"):
        g = _make_graph(seqs, k=k, gfa_edges=edges, depth=depth, pe_edges=pe)
        tr = WK.WalkTracer(g)
        ws = tr.trace(np.arange(5), np.ones(5, np.int64), join_policy=policy)
        return [[u for u, _ in w] for w in ws], tr.stats

    def crossings(ws):
        out = set()
        for w in ws:
            for i in range(1, len(w) - 1):
                if w[i] == 2:
                    out.add(frozenset((w[i - 1], w[i + 1])))
        return out

    # both pairings spanned -> both crossed correctly
    ws, st = walks([(1, 2, 12.0), (7, 8, 12.0)])
    assert crossings(ws) == {frozenset((0, 1)), frozenset((3, 4))}, ws
    assert st["repeat_spanned"] >= 2
    # no spanning pairs -> no crossing at all (the contig ends at the repeat), whatever is eliminated
    ws, st = walks([])
    assert crossings(ws) == set() and st["stop_repeat_unspanned"] >= 2, ws
    # one pairing spanned -> the other is forced (budget elimination backed by evidence)
    ws, st = walks([(1, 2, 12.0)])
    assert crossings(ws) == {frozenset((0, 1)), frozenset((3, 4))} and st["repeat_forced"] == 1, (ws, st)
    # misleading 1:1 spanning evidence for both exits from A1 -> not decisive -> no crossing from A1
    ws, st = walks([(1, 2, 6.0), (1, 8, 6.0)])
    assert frozenset((0, 1)) not in crossings(ws) and frozenset((0, 4)) not in crossings(ws), ws
    # pre-c19 policy unchanged: PE through the repeat window threads both copies
    ws, _ = walks([(1, 2, 12.0), (7, 8, 12.0)], policy="two_copy")
    assert crossings(ws) == {frozenset((0, 1)), frozenset((3, 4))}, ws
    # the spanned exit is already used (A2's pairs point at B1, which A1 took) -> stop, never fall through to B2
    ws, st = walks([(1, 2, 12.0), (7, 2, 12.0)])
    assert crossings(ws) == {frozenset((0, 1))} and st["stop_repeat_used"] >= 1, (ws, st)
    # forcing works from either end: B2 longer than A2 is seeded first and leaves R by its left end
    seqs_b = list(seqs)
    seqs_b[4] = seqs[4] + _rand_seq_c4(rng, 2000)
    g = _make_graph(seqs_b, k=k, gfa_edges=edges, depth=depth, pe_edges=[(1, 2, 12.0)])
    tr = WK.WalkTracer(g)
    ws = [[u for u, _ in w] for w in tr.trace(np.arange(5), np.ones(5, np.int64), join_policy="spanned")]
    assert crossings(ws) == {frozenset((0, 1)), frozenset((3, 4))}, ws
    assert tr.stats["repeat_forced"] + tr.stats["join_forced"] == 1, tr.stats
    # a repeat longer than one insert (ins 350 + read 150) has no single-copy anchor in reach: never crossed
    seqs_l = list(seqs)
    seqs_l[2] = oa + _rand_seq_c4(rng, 700) + ob
    g = _make_graph(seqs_l, k=k, gfa_edges=edges, depth=depth, pe_edges=[(1, 2, 12.0), (7, 8, 12.0)])
    ws = [[u for u, _ in w] for w in WK.WalkTracer(g).trace(np.arange(5), np.ones(5, np.int64),
                                                              join_policy="spanned")]
    assert crossings(ws) == set(), ws
    # a repeat-only walk no flank reaches (a 3x-deep short unitig whose neighbours are in other bins): it has no
    # single-copy unitig and is not emitted under "spanned" (it is under the pre-c19 policy)
    s3 = [_rand_seq_c4(rng, 3000) + oa, oa + _rand_seq_c4(rng, 3000), _rand_seq_c4(rng, 260)]
    g3 = _make_graph(s3, k=k, gfa_edges=[(1, 2)], depth=np.array([[20.0], [20.0], [61.0]], np.float32))
    t3 = WK.WalkTracer(g3)
    w3 = [[u for u, _ in w] for w in t3.trace(np.arange(3), np.ones(3, np.int64), join_policy="spanned")]
    assert [2] not in w3 and t3.stats["drop_repeat_copy"] == 1, (w3, t3.stats)
    w3o = [[u for u, _ in w] for w in WK.WalkTracer(g3).trace(np.arange(3), np.ones(3, np.int64),
                                                                join_policy="two_copy")]
    assert [2] in w3o, w3o
    # a circular genome A -> R -> B -> R -> A: the closure out of R is a crossing too (no false [A, R] circle);
    # pairs A..B and B..A spell the one true circle
    sq = [_rand_seq_c4(rng, 3000), oa + _rand_seq_c4(rng, 200) + ob, _rand_seq_c4(rng, 3000),
          _rand_seq_c4(rng, 3000), _rand_seq_c4(rng, 3000)]
    gc = _make_graph(sq, k=k, gfa_edges=[(1, 2), (3, 4), (5, 2), (3, 0)],
                     depth=np.array([[20.0], [40.0], [20.0], [20.0], [20.0]], np.float32),
                     pe_edges=[(1, 4, 10.0), (0, 5, 10.0)])
    wc = [[u for u, _ in w] for w in WK.WalkTracer(gc).trace(np.arange(5), np.ones(5, np.int64),
                                                               join_policy="spanned")]
    assert any(0 in w and 2 in w and w.count(1) == 2 for w in wc), wc


def test_c19_sister_shared_gate():
    """c19 gate: a small replicon whose depth SHAPE follows lamA + lamB of a forked strain pair (and no single
    larger polymer) is parked as sister_shared -- also when circular; not at S = 1, not when one polymer alone
    explains it, not when the pair does not; the relational feature is the offset-free shape distance."""
    base = {"bp": 40_000.0, "scg_dup_frac": 0.0, "bub_arm_frac": 0.0, "euk_sparse": 0.0, "circ_frac": 1.0,
            "n50": 40_000.0, "n50_frac": 1.0, "max_frac": 1.0, "scg_present": 0.0, "tot_depth": 30.0,
            "n_ctg": 1.0, "par_dz": 3.5, "par_tnf": 30.0, "dchi": 0.5}
    gp = RF.GateParams()
    assert RF.gate_decision({**base, "sis_dz": 0.4, "sis_one_dz": 3.3}, 4, gp) == "sister_shared"
    assert RF.gate_decision({**base, "sis_dz": 0.4, "sis_one_dz": 3.3}, 1, gp) is None          # S = 1
    assert RF.gate_decision({**base, "sis_dz": 0.4, "sis_one_dz": 3.3}, 2, gp) is None          # S = 2: 1 dof
    assert RF.gate_decision({**base, "sis_dz": 0.4, "sis_one_dz": 0.5}, 4, gp) is None          # one parent
    assert RF.gate_decision({**base, "sis_dz": 2.5, "sis_one_dz": 3.3}, 4, gp) is None          # not the pair
    assert RF.gate_decision({**base, "sis_dz": float("nan"), "sis_one_dz": float("nan")}, 4, gp) is None
    assert RF.gate_decision({**base, "bp": 400_000.0, "sis_dz": 0.4, "sis_one_dz": 3.3}, 4, gp) is None
    # relational(): shape distance is offset-free (0.6 x the pair sum in every sample reads ~0)
    lam_a, lam_b = np.array([1.3, 9.7, 2.4, 1.5]), np.array([2.2, 2.8, 5.3, 4.6])
    mk = lambda lam, bp: SimpleNamespace(bp=bp, nodes=np.zeros(0, np.int64),
                                         aux={"loglam": np.log(lam), "ysum": lam * 1e4, "spB": np.ones(4) / 2, "NB": 1e5})
    cands = [mk(lam_a, 4.6e6), mk(lam_b, 4.5e6), mk(0.6 * (lam_a + lam_b), 3e4)]
    ctx = SimpleNamespace(g=SimpleNamespace(n=1), ga=np.zeros(0, np.int64), gb=np.zeros(0, np.int64),
                          h_c0=42.0, emb_ref=1.0)
    feats = [{}, {}, {}]
    orig = RF._vh
    try:
        RF._vh = lambda ctx_, N: np.ones_like(np.asarray(N, float))
        RF.relational(ctx, cands, feats, sisters=[(0, 1)])
    finally:
        RF._vh = orig
    assert feats[2]["sis_dz"] < 0.05 and feats[2]["sis_one_dz"] > 3.0, feats[2]


def test_c35_mass_ledger_fates_and_parked_paths():
    """c35 readout mass ledger: one fate per unitig in priority order (kept > parked > dropped_small >
    member_unspelled > sub_min_polymer), k-mer mass L - k + 1, a walk-drop warning, a warning for spelled circles that
    are never written; write_bins writes the parked shards' paths to parked.paths.tsv."""
    k = 11
    seqs = ["A" * 300, "C" * 40, "G" * 500, "T" * 60, "ACGT" * 15, "GT" * 100]
    g = _make_graph(seqs, k=k, gfa_edges=[], depth=np.ones((6, 1), np.float32), uids=[10, 11, 12, 13, 14, 15])
    members = {"b0": (np.array([0, 1, 2]), np.ones(3, int), np.zeros(3)), "b1": (np.array([3]), np.ones(1, int),
                                                                              np.zeros(1))}
    contigs = {"b0": [([(0, True)], False, seqs[0])], "b2": [([(1, True), (0, True)], True, "C" * 40)]}
    reject = {"b0": None, "b2": "sub150k_incoherent"}
    dropped = {"b3": [([(4, True)], True, seqs[4])]}
    led = RO.mass_ledger(g, members, contigs, reject, dropped, min_bin_bp=0)
    fate = list(led.pop("_fate"))
    assert fate == [0, 1, 3, 3, 2, 4], fate          # unitig 0 kept although b2 (parked) also spells it
    km = [len(s) - (k - 1) for s in seqs]
    assert led["fate_kmer"] == {"kept": km[0], "parked": km[1], "dropped_small": km[4],
                                "member_unspelled": km[2] + km[3], "sub_min_polymer": km[5]}
    assert led["graph_kmer"] == sum(km) and led["polymer_kmer"] == sum(km[:4])
    assert abs(led["walk_drop_frac"] - round((km[2] + km[3]) / sum(km[:4]), 4)) < 1e-9
    assert led["mass"]["member_unspelled"]["200-999"] == [1, 500, km[2]]
    assert led["mass"]["member_unspelled"]["<200"] == [1, 60, km[3]]
    assert led["circular_dropped"] == [{"bin": "b3", "len": 60}]
    assert any("walk readout left" in w for w in led["warnings"])
    assert any("closed circles spelled but never written" in w for w in led["warnings"])
    assert led["parked_kmer_by_reason"] == {"sub150k_incoherent": km[1]}
    assert "b0" in led["bins_over_warn"] and "b1" in led["bins_over_warn"]
    # a bin that write_bins skips (spelled under min_bin_bp) is dropped_small, not parked
    led2 = RO.mass_ledger(g, members, contigs, reject, dropped, min_bin_bp=100)
    assert list(led2.pop("_fate")) == [0, 2, 3, 3, 2, 4]
    assert led2["circular_dropped"] == [{"bin": "b2", "len": 40}, {"bin": "b3", "len": 60}]
    with tempfile.TemporaryDirectory() as td:
        RO.write_bins(g, {"b0": [[(0, True)]], "b2": [[(1, True)]]}, Path(td), contigs_by_bin=contigs, reject=reject)
        kp = (Path(td) / "contigs.paths.tsv").read_text()
        pp = (Path(td) / "parked.paths.tsv").read_text()
        assert kp.startswith("b0_c0_len300\t10+:300:") and "11+" not in kp
        assert pp.startswith("b2_c0_len40_circ\t11+:40:") and "10+:300:" in pp
        assert (Path(td) / "unbinned_shards" / "b2.fa").is_file()


def _write_links(d: Path, rows) -> None:
    """unitig_links.tsv with (uid_a, side_a, uid_b, side_b, total_links, pe95_total) rows."""
    with open(d / "unitig_links.tsv", "w") as f:
        f.write("end_a\tend_b\tu_a\tside_a\tu_b\tside_b\ttotal_links\tlinks_s0\tpe95_total\tpe95_s0\n")
        for ua, sa, ub, sb, t, p in rows:
            f.write(f"{2 * ua + sa}\t{2 * ub + sb}\tu{ua}\t{sa}\tu{ub}\t{sb}\t{t}\t{t}\t{p}\t{p}\n")


def test_c37_weak_pe_links():
    """c37 weak_pe: only one-to-one links between two dead ends, plausible for a junction at their depth (Poisson on
    the calibrated yield) and depth-consistent, join the adjacency, at the PE closure credit; hubs, a lone link at
    100x, an end with a GFA edge, a depth jump, an unloaded partner and links pe_min already keeps are refused."""
    from . import engine as EN
    k = 11
    rng = np.random.default_rng(3)
    seqs = ["".join(rng.choice(list("ACGT"), 400)) for _ in range(13)]
    dep = np.array([4, 4, 4, 100, 100, 4, 4, 4, 4, 4, 40, 4, 4], np.float32)[:, None]
    # end ids: 2u = left, 2u + 1 = right; u7-u8 share a GFA edge; u11-u12 carry a pe95 link pe_min keeps
    g = _make_graph(seqs, k=k, gfa_edges=[(15, 16)], depth=dep, pe_edges=[(23, 24, 3.0)])
    with tempfile.TemporaryDirectory() as td:
        g.src = td
        _write_links(Path(td), [
            (0, 1, 1, 0, 1, 0),        # u0+ -> u1+ : one-to-one, 4x                          -> weak link (1, 2)
            (3, 1, 4, 0, 1, 0),        # 100x lone link: Poisson(0.4 * 100) makes 1 implausible
            (5, 1, 6, 0, 1, 0),        # end 11 has two partners (hub)
            (5, 1, 2, 0, 2, 0),
            (7, 1, 9, 1, 1, 0),        # end 15 has a GFA edge
            (9, 0, 10, 0, 1, 0),       # 4x vs 40x: depth jump
            (1, 1, 2, 1, 1, 0),        # end 3 also links to an unloaded unitig (u99)
            (1, 1, 99, 0, 1, 0),
            (11, 1, 12, 0, 3, 3),      # kept by pe_min (pe95 = 3)
            (0, 0, 0, 1, 5, 0),        # same-unitig row: ignored
        ])
        P = EN.Params(weak_pe=True)
        ea, eb, w, other, other_w = g.link_table()
        assert int(other[3]) == 1 and other_w[3] == 1.0 and len(ea) == 8, (other[3], len(ea))
        ptr0, end0, w0, _ = EN.build_adjacency(g, EN.Params())
        kept = np.array([23 * (2 * g.n) + 24], np.int64)
        a, b, info = EN.weak_pe_links(g, P, kept)
        assert list(zip(a.tolist(), b.tolist())) == [(1, 2)], (a, b, info)
        assert info["yield"] == 0.4 and info["n_fail_exposure"] == 1 and info["n_fail_depth"] == 1, info
        ptr1, end1, w1, _ = EN.build_adjacency(g, P)
        assert len(end1) == len(end0) + 2
        j = [i for i in range(ptr1[1], ptr1[2]) if end1[i] == 2]
        assert len(j) == 1 and w1[j[0]] == P.rho_pe
        assert g.meta["weak_pe"]["n_weak"] == 1
    assert list(np.round(EN._poisson_cdf(np.array([0.0, 1.0, 3.0]), np.array([1.0, 2.0, 0.5])), 6)) == \
        [round(np.exp(-1.0), 6), round(3 * np.exp(-2.0), 6), round(np.exp(-0.5) * (1 + 0.5 + 0.125 + 0.5 ** 3 / 6), 6)]
    # high counts / depths: no cap, no underflow of exp(-lam) (normal approximations 1e-15 and 0.368)
    hi = EN._poisson_cdf(np.array([250.0, 790.0]), np.array([400.0, 800.0]))
    assert hi[0] < 1e-10 and 0.33 < hi[1] < 0.40, hi


def test_c37_junction_yield_calibrated():
    """c37 junction_yield: sum of link counts over the GFA junctions with min depth 2..30 (a junction without a link
    row counts 0) over the sum of their min depths; 0.4 below 30 such junctions; Params.weak_pe_yield overrides."""
    from . import engine as EN
    k = 11
    rng = np.random.default_rng(7)
    n = 80
    seqs = ["".join(rng.choice(list("ACGT"), 300)) for _ in range(n)]
    dep = np.full((n, 1), 8.0, np.float32)
    dep[60:] = 50.0                                   # junctions 30-39 are too deep for the estimator
    gfa = [(2 * (2 * i) + 1, 2 * (2 * i + 1)) for i in range(40)]   # u(2i)+ -> u(2i+1)+
    g = _make_graph(seqs, k=k, gfa_edges=gfa, depth=dep)
    with tempfile.TemporaryDirectory() as td:
        g.src = td
        rows = [(2 * i, 1, 2 * i + 1, 0, 3, 0) for i in range(35)]   # junctions 35-39 carry no link row
        _write_links(Path(td), rows + [(2 * i + 1, 0, 2 * i, 1, 1, 0) for i in range(5)])   # reversed duplicates
        d = (g.y.astype(np.float64).sum(1) + 0.25) / g.E.astype(np.float64).sum(1)
        ok = [i for i in range(40) if 2.0 <= min(d[2 * i], d[2 * i + 1]) <= 30.0]
        assert len(ok) == 30
        want = sum(3.0 for i in ok if i < 35) / sum(min(d[2 * i], d[2 * i + 1]) for i in ok)
        assert abs(EN.junction_yield(g, EN.Params()) - want) < 1e-12
        assert EN.junction_yield(g, EN.Params(weak_pe_yield=0.7)) == 0.7
    g2 = _make_graph(seqs[:4], k=k, gfa_edges=gfa[:2], depth=dep[:4])
    with tempfile.TemporaryDirectory() as td:
        g2.src = td
        _write_links(Path(td), [(0, 1, 1, 0, 3, 0)])
        assert EN.junction_yield(g2, EN.Params()) == 0.4


def test_c37_small_circle_bins():
    """c37 circ_min_bp: a unitig whose only topology edge is its own u+ -> u+ self-loop (GFA or sub-k bridge), in a
    sub-min polymer, with fewer read-pair links out than one junction's expectation, is written as its own one-contig
    circular bin (closing overlap trimmed); not when it has another edge, is a hairpin, spells under circ_min_bp, sits
    in a >= min_bin_bp polymer, is linked out like an embedded repeat, or the feature is off (an unloaded partner
    counts once).  write_bins / mass_ledger exempt it from
    min_bin_bp."""
    from . import engine as EN
    from . import run as RN
    k = 11
    rng = np.random.default_rng(5)
    core = ["".join(rng.choice(list("ACGT"), L)) for L in (2000, 2000, 1200, 2000, 2000, 3000, 2000, 2000, 1800)]
    seqs = [c + c[:k - 1] for c in core]          # each spells its circle once the k-1 closing overlap is trimmed
    seqs[8] = core[8] + core[8][:20]              # u8 closes through a 20 bp sub-k bridge
    dep = np.full((9, 1), 10.0, np.float32)
    # self-loops (2u, 2u + 1) on u0..u4 and u6; u1 also joins u5; u7 is a hairpin (u7+ -> u7-), not a circle
    gfa = [(0, 1), (2, 3), (4, 5), (6, 7), (8, 9), (3, 10), (12, 13), (15, 15)]
    g = _make_graph(seqs, k=k, gfa_edges=gfa, depth=dep, uids=list(range(100, 109)))
    g.attach_bridges(np.array([16]), np.array([17]), np.array([20]))
    st = SimpleNamespace(z1=np.arange(9), z2=np.full(9, -1),
                         BP=np.array([2000.0, 2000, 1200, 50000, 2000, 3000, 2000, 2000, 1800]))
    with tempfile.TemporaryDirectory() as td:
        g.src = td
        # u4 is linked out like an embedded repeat; u0 by one pair; u6 to one unloaded unitig (u999, 50 pairs: counts
        # once, like a variant fragment of the circle) and u2-u3 are excluded for size / polymer
        _write_links(Path(td), [(104, 0, 105, 1, 40, 0), (100, 1, 105, 0, 1, 0), (106, 0, 999, 0, 50, 0)])
        assert RN.small_circle_bins(g, st, EN.Params(circ_min_bp=0), {}) == {}
        P = EN.Params(circ_min_bp=1500)
        out = RN.small_circle_bins(g, st, P, {})
        assert [v[0] for v in out.values()] == [[(0, True)], [(6, True)], [(8, True)]], out
        assert list(out) == ["ns1circ0000", "ns1circ0001", "ns1circ0002"]
        assert out["ns1circ0002"][1][0][2] == core[8] and out["ns1circ0001"][2]["small_circle"]["pair_links_out"] == 1.0
        # at depth 2 its one unloaded partner (1 link) is over one junction's expectation, 0.4 x 2
        g.y[6] = 2.0 * g.E[6]
        assert [v[0] for v in RN.small_circle_bins(g, st, P, {}).values()] == [[(0, True)], [(8, True)]]
        g.y[6] = 10.0 * g.E[6]
        walk, cs, mt = out["ns1circ0000"]
        assert walk == [(0, True)] and len(cs) == 1 and cs[0][1] and cs[0][2] == core[0]
        assert mt["small_circle"]["uid"] == 100 and mt["small_circle"]["pair_links_out"] == 1.0
        # a member of an emitted polymer is never re-emitted
        o2 = RN.small_circle_bins(g, st, P, {"b": (np.array([0]), np.ones(1), np.zeros(1))})
        assert [v[0] for v in o2.values()] == [[(6, True)], [(8, True)]], o2
        led = RO.mass_ledger(g, {}, {"ns1circ0000": cs}, {"ns1circ0000": None}, None, min_bin_bp=15000,
                             min_bp_exempt={"ns1circ0000"})
        assert int(led["_fate"][0]) == 0 and led["circular_dropped"] == []
        o = Path(td) / "out"
        RO.write_bins(g, {"ns1circ0000": [walk]}, o, min_bin_bp=15000, contigs_by_bin={"ns1circ0000": cs},
                      reject={"ns1circ0000": None}, min_bp_exempt={"ns1circ0000"})
        assert (o / "kept_bins" / "ns1circ0000.fa").read_text().startswith(">ns1circ0000_c0_len2000_circ\n")
        RO.write_bins(g, {"ns1circ0000": [walk]}, o, min_bin_bp=15000, contigs_by_bin={"ns1circ0000": cs},
                      reject={"ns1circ0000": None})
        assert not (o / "kept_bins" / "ns1circ0000.fa").exists()


def test_e2e_determinism_cook2024():
    """#C58: two independent CLI runs of opus_onephase.run on cook2024 must produce bit-exact SHA-256 outputs."""
    import os
    # OO_DET_TEST_DIR: a private output root, so concurrent tracks never race on the shared default
    out_base = Path(os.environ.get("OO_DET_TEST_DIR", os.path.join(os.environ.get("BM_SCRATCH_DIR", "scratch"), "opus_onephase_det_test")))
    assert_writable(out_base)
    hashes = []
    for r in (1, 2):
        od = out_base / f"run{r}"
        cmd = [sys.executable, "-m", "opus_onephase.run",
               "--tier", "cook2024", "--out", str(od)]
        pr = subprocess.run(cmd, capture_output=True, text=True)
        assert pr.returncode == 0, f"run{r} failed: {pr.stderr}"
        h = hashlib.sha256()
        for p in sorted((od / "kept_bins").glob("*.fa")):
            h.update(p.name.encode()); h.update(p.read_bytes())
        h.update((od / "contigs.paths.tsv").read_bytes())
        hashes.append(h.hexdigest())
    assert hashes[0] == hashes[1], f"#C58 determinism mismatch: {hashes}"


def test_phase_starved_sister_siblings():
    """Starved sister: the minor allele arms were ejected from the polymer that kept the stems -> standard phasing sees
    no bubbles; sibling phasing (one arm + both stems in the cluster, other arm in an allowed fragment) recovers the
    split at >=98% accuracy; arms living in a disallowed (established) polymer are never used."""
    g, ta, tb = _make_synth_phasing_graph([25.0, 15.0, 10.0, 30.0], [6.0, 2.0, 12.0, 3.0], n_bub=160, block_sz=4,
                                          seed=5)
    n_stem = 161
    cluster = np.array(sorted(set(range(n_stem)) | set(ta)), np.int64)
    ph = PH.PhaseIndex(g)
    r0 = ph.phase_split(cluster)
    assert r0.reason != "ok", f"standard phasing should not see ejected arms: {r0.reason}"
    r1 = ph.phase_split(cluster, include_siblings=True, sibling_ok=np.ones(g.n, bool))
    assert r1.reason == "ok" and r1.score > 20.0, f"starved sister missed: {r1.score:.2f} {r1.reason}"
    assert len(r1.bub_idx) == 160
    acc = (len(set(r1.branches_A.tolist()) & ta) + len(set(r1.branches_B.tolist()) & tb)) / 320.0
    assert acc >= 0.98, f"starved sister phase acc={acc:.3f}"
    assert np.all(r1.lam_A[[0, 3]] > r1.lam_B[[0, 3]]) and r1.lam_B[2] > r1.lam_A[2] * 0.8
    r2 = ph.phase_split(cluster, include_siblings=True, sibling_ok=np.zeros(g.n, bool))
    assert r2.reason != "ok", "arms in a disallowed polymer must not be recruited"


def test_allele_trajectory_calls():
    """An alt base is recalled as the strain's allele only if its per-sample support follows that strain's flow share
    (not sequencing error, not a constant-fraction foreign source, never the reference base)."""
    from . import alleles as AL
    f = np.array([0.48, 0.07, 0.20, 0.31])
    n = np.array([30, 39, 15, 18])
    cov = np.tile(n, (4, 1)).astype(np.int32)
    alt = np.zeros((4, 4, 4), np.uint16)
    tseq = np.zeros(4, np.uint8)                       # reference 'A' everywhere
    alt[0, 2, :] = np.round(n * f)                     # strain allele G
    alt[1, 1, :] = [1, 0, 1, 0]                        # sequencing errors
    alt[2, 3, :] = np.round(n * 0.3)                   # constant 30% foreign source
    alt[3, 0, :] = n                                   # reference base: never an alt
    p, b = AL.call_alleles(cov, alt, tseq, np.tile(f, (4, 1)))
    assert p.tolist() == [0] and b.tolist() == [2], (p, b)
    p2, _ = AL.call_alleles(cov, alt, tseq, np.tile(1.0 - f, (4, 1)))
    assert 0 not in p2.tolist(), "major-share trajectory must not claim the minor allele"


def test_scan_reads_allele_patch_spell():
    """Reads anchored by exact canonical k-mers recall a minor strain\'s hidden SNP on a copy-shared stem (both
    strands); spell() emits the minor polymer\'s copy with its own allele while the shared consensus is unchanged."""
    import gzip
    from . import alleles as AL
    rng = np.random.default_rng(3)
    stem = "".join(rng.choice(list("ACGT"), 2000))
    snp = 1000
    alt_base = "ACGT"[("ACGT".index(stem[snp]) + 2) % 4]
    minor = stem[:snp] + alt_base + stem[snp + 1:]
    g = _make_graph([stem], k=65, gfa_edges=[], depth=np.ones((1, 2), np.float32))
    with tempfile.TemporaryDirectory() as td:
        files = []
        for s_, (cmaj, cmin) in enumerate(((20, 20), (30, 3))):
            fp = Path(td) / f"S{s_ + 1}.fq.gz"
            with gzip.open(fp, "wt") as fh:
                i = 0
                for src, cov in ((stem, cmaj), (minor, cmin)):
                    for _ in range(cov * 2000 // 150):
                        st0 = int(rng.integers(0, 2000 - 150))
                        r = src[st0:st0 + 150]
                        if rng.random() < 0.5:
                            r = _rc(r)
                        fh.write(f"@r{i}\n{r}\n+\n{'I' * 150}\n")
                        i += 1
            files.append((s_, str(fp)))
        tseq, toff, cov, alt = AL.scan_reads(g, np.array([0]), files, k=25, verbose=False)
    assert cov[snp].sum() > 50 and alt[snp, "ACGT".index(alt_base)].sum() >= 12, (cov[snp], alt[snp])
    p, b = AL.call_alleles(cov, alt, tseq, np.tile([0.5, 0.09], (len(tseq), 1)))
    assert p.tolist() == [snp] and "ACGT"[int(b[0])] == alt_base, (p, b)
    patch = {0: minor.encode()}
    assert RO.spell(g, [(0, True)], False, patch) == minor
    assert RO.spell(g, [(0, False)], False, patch) == _rc(minor)
    assert RO.spell(g, [(0, True)], False) == stem
    # a patched base inside the (k-1) overlap survives whichever unitig supplies the overlap
    full = "".join(rng.choice(list("ACGT"), 300))
    ov = 64
    u0, u1 = full[:200], full[200 - ov:]
    g2 = _make_graph([u0, u1], k=65, gfa_edges=[(1, 2)], depth=np.ones((2, 1), np.float32))
    q = 10                                    # offset inside u1's leading overlap == full[200 - ov + q]
    b2 = "ACGT"[("ACGT".index(u1[q]) + 1) % 4]
    fullp = full[:200 - ov + q] + b2 + full[200 - ov + q + 1:]
    pt = {1: (u1[:q] + b2 + u1[q + 1:]).encode()}
    assert RO.spell(g2, [(0, True), (1, True)], False) == full
    assert RO.spell(g2, [(0, True), (1, True)], False, pt) == fullp
    assert RO.spell(g2, [(1, False), (0, False)], False, pt) == _rc(fullp)
    # c7: a recalled allele in the closing overlap of a circle survives the circular trim (carried to the head)
    C = "".join(rng.choice(list("ACGT"), 300))
    c0, c1 = C[:200], C[200 - ov:] + C[:ov]
    g3 = _make_graph([c0, c1], k=65, gfa_edges=[(1, 2), (0, 3)], depth=np.ones((2, 1), np.float32))
    assert RO.spell(g3, [(0, True), (1, True)], True) == C
    q3 = 7                                    # C[q3] lies in c1's trailing overlap == c0's head
    b3 = "ACGT"[("ACGT".index(C[q3]) + 1) % 4]
    j3 = len(c1) - ov + q3
    pt3 = {1: (c1[:j3] + b3 + c1[j3 + 1:]).encode()}
    assert RO.spell(g3, [(0, True), (1, True)], True, pt3) == C[:q3] + b3 + C[q3 + 1:]


def test_scan_reads_competitive_placement():
    """A third strain\'s divergent copy (indexed as a competitor) keeps its reads: no false alt alleles appear on the
    copy-shared stem, whereas target-only anchoring would count them."""
    import gzip
    from . import alleles as AL
    rng = np.random.default_rng(11)
    stem = "".join(rng.choice(list("ACGT"), 1500))
    third = list(stem)
    for p_ in range(15, 1500, 30):                    # ~3.3% divergent homolog (third strain)
        third[p_] = "ACGT"[("ACGT".index(stem[p_]) + 1) % 4]
    third = "".join(third)
    g = _make_graph([stem, third], k=65, gfa_edges=[], depth=np.ones((2, 1), np.float32))
    with tempfile.TemporaryDirectory() as td:
        fp = Path(td) / "S1.fq.gz"
        with gzip.open(fp, "wt") as fh:
            i = 0
            for src, cov in ((stem, 15), (third, 30)):
                for _ in range(cov * 1500 // 150):
                    st0 = int(rng.integers(0, 1500 - 150))
                    r = src[st0:st0 + 150]
                    if rng.random() < 0.5:
                        r = _rc(r)
                    fh.write(f"@r{i}\n{r}\n+\n{'I' * 150}\n")
                    i += 1
        files = [(0, str(fp))]
        _, _, cov_c, alt_c = AL.scan_reads(g, np.array([0]), files, k=25, others=np.array([1]), verbose=False)
        _, _, cov_t, alt_t = AL.scan_reads(g, np.array([0]), files, k=25, verbose=False)
    snp = np.arange(15, 1500, 30)
    assert alt_c[snp].sum() <= 3, f"competitor reads leaked onto the stem: {alt_c[snp].sum()}"
    assert alt_t[snp].sum() > 50, "target-only anchoring should have counted the third strain"
    assert cov_c[700].sum() >= 5


def _rand_seq_c4(rng, n: int) -> str:
    return "".join(rng.choice(list("ACGT"), n))


def test_c4_bridges_flow_prune_joins_and_circle():
    """c4 contiguity: sub-k overlap bridges (uniqueness + exact splice), cavity flow pruning + redundant
    fold-back branch suppression, walk-end joins through an out-of-polymer terminus node (unique / ambiguous /
    PE-resolved), and circularisation through a join path."""
    from .overlaps import find_bridges
    rng = np.random.default_rng(7)
    k = 61
    # 1) bridge: 0 and 1 are GFA dead ends sharing an exact 35 bp overlap (< k-1) + 5 PE links
    s0 = _rand_seq_c4(rng, 300)
    s1 = s0[-35:] + _rand_seq_c4(rng, 300)
    s2 = _rand_seq_c4(rng, 300)
    g = _make_graph([s0, s1, s2], k=k, gfa_edges=[], depth=np.array([[20.0], [20.0], [20.0]], np.float32),
                    pe_edges=[(1, 2, 5.0), (1, 4, 1.0)])
    a, b, o, info = find_bridges(g, verbose=False)
    assert list(zip(a.tolist(), b.tolist(), o.tolist())) == [(1, 2, 35)], f"bridge not found: {a, b, o, info}"
    g.attach_bridges(a, b, o)
    ws = WK.WalkTracer(g).trace(np.array([0, 1]), np.array([1, 1]))
    assert len(ws) == 1 and [u for u, _ in ws[0]] in ([0, 1], [1, 0]), f"bridge not walked: {ws}"
    sq = RO.spell(g, ws[0], circular=False)
    assert sq == s0 + s1[35:] or _rc(sq) == s0 + s1[35:], "bridge splice must use the exact 35 bp overlap"
    # a competing partner with the same 35 bp head (a tie) -> no bridge, whatever the PE (never guess)
    s3 = s0[-35:] + _rand_seq_c4(rng, 300)
    g2 = _make_graph([s0, s1, s3], k=k, gfa_edges=[], depth=np.array([[20.0], [20.0], [20.0]], np.float32),
                     pe_edges=[(1, 2, 5.0), (1, 4, 4.0)])
    assert len(find_bridges(g2, verbose=False)[0]) == 0, "ambiguous bridge must be rejected"

    # 2) cook2024-like fold-back error branch T (226 bp, 5% flow) from A's right end into B's right end
    ov = _rand_seq_c4(rng, k - 1)
    A = _rand_seq_c4(rng, 2000) + ov
    B = ov + _rand_seq_c4(rng, 1500)
    T = ov + _rand_seq_c4(rng, 166)
    gf = _make_graph([A, B, T], k=k, gfa_edges=[(1, 2), (1, 4), (3, 5)],
                     depth=np.array([[400.0], [400.0], [20.0]], np.float32))
    tr = WK.WalkTracer(gf)
    wf = tr.trace(np.arange(3), np.ones(3, np.int64))
    assert len(wf) == 1 and [u for u, _ in wf[0]] in ([0, 1], [1, 0]), f"flow prune / drop failed: {wf}"
    assert tr.stats["flow_prune"] >= 1 and tr.stats["drop_redundant_branch"] == 1
    wl = WK.WalkTracer(gf).trace(np.arange(3), np.ones(3, np.int64), enable_flow_prune=False,
                                 enable_join=False, enable_redundant_drop=False, legacy_tips=True)
    assert len(wl) >= 2, "legacy tracer is expected to stop at the fold-back branch"

    # 3) packaging-terminus join: walk [P] and walk [Q] of one polymer linked only through X (other polymer,
    #    depth 40% of the flanks); unique in both directions -> joined, X shared
    ovx, ovy = _rand_seq_c4(rng, k - 1), _rand_seq_c4(rng, k - 1)
    P = _rand_seq_c4(rng, 6000) + ovx
    X = ovx + _rand_seq_c4(rng, 150) + ovy
    Q = ovy + _rand_seq_c4(rng, 6000)
    gj = _make_graph([P, X, Q], k=k, gfa_edges=[(1, 2), (3, 4)],
                     depth=np.array([[50.0], [20.0], [50.0]], np.float32))
    wj = WK.WalkTracer(gj).trace(np.array([0, 2]), np.ones(2, np.int64))
    assert len(wj) == 1 and [u for u, _ in wj[0]] in ([0, 1, 2], [2, 1, 0]), f"terminus join failed: {wj}"
    # two equally plausible targets (P -> X -> Q and P -> Y -> R), no PE -> no join
    ovz = _rand_seq_c4(rng, k - 1)
    Y = ovx + _rand_seq_c4(rng, 150) + ovz
    R = ovz + _rand_seq_c4(rng, 6000)
    ga = _make_graph([P, X, Q, Y, R], k=k, gfa_edges=[(1, 2), (3, 4), (1, 6), (7, 8)],
                     depth=np.array([[50.0], [20.0], [50.0], [20.0], [50.0]], np.float32))
    wa = WK.WalkTracer(ga).trace(np.array([0, 2, 4]), np.ones(3, np.int64))
    assert len(wa) == 3, f"ambiguous join must not be made: {wa}"
    # PE window support P<->Q resolves it (Q's side is mutual: its only target is P)
    gp = _make_graph([P, X, Q, Y, R], k=k, gfa_edges=[(1, 2), (3, 4), (1, 6), (7, 8)],
                     depth=np.array([[50.0], [20.0], [50.0], [20.0], [50.0]], np.float32),
                     pe_edges=[(1, 4, 9.0)])
    wp = WK.WalkTracer(gp).trace(np.array([0, 2, 4]), np.ones(3, np.int64))
    assert any([u for u, _ in w] in ([0, 1, 2], [2, 1, 0]) for w in wp) and len(wp) == 2, f"PE join failed: {wp}"

    # 4) circularisation through a join path: C's right end -> Z (other polymer) -> C's left end
    ovc1, ovc2 = _rand_seq_c4(rng, k - 1), _rand_seq_c4(rng, k - 1)
    Cs = ovc2 + _rand_seq_c4(rng, 5000) + ovc1
    Z = ovc1 + _rand_seq_c4(rng, 100) + ovc2
    gc = _make_graph([Cs, Z], k=k, gfa_edges=[(1, 2), (3, 0)],
                     depth=np.array([[60.0], [30.0]], np.float32))
    wc = WK.WalkTracer(gc).trace(np.array([0]), np.ones(1, np.int64))
    assert len(wc) == 1 and [u for u, _ in wc[0]] == [0, 1], f"circular join failed: {wc}"
    # a short (< anchor_bp) shard may not recruit out-of-polymer sequence
    Ps = _rand_seq_c4(rng, 1500) + ovx
    gs_ = _make_graph([Ps, X, Q], k=k, gfa_edges=[(1, 2), (3, 4)],
                      depth=np.array([[50.0], [20.0], [50.0]], np.float32))
    assert len(WK.WalkTracer(gs_).trace(np.array([0, 2]), np.ones(2, np.int64))) == 2, "shard recruited X"
    # a multi-genome hub (depth >> 3 x polymer flow) is never a join path
    gh = _make_graph([P, X, Q], k=k, gfa_edges=[(1, 2), (3, 4)],
                     depth=np.array([[50.0], [900.0], [50.0]], np.float32))
    assert len(WK.WalkTracer(gh).trace(np.array([0, 2]), np.ones(2, np.int64))) == 2, "joined through a hub"
    with tempfile.TemporaryDirectory() as td:
        man = RO.write_bins(gc, {"bin0": wc}, Path(td), min_bin_bp=0, min_contig_bp=10, min_circ_bp=10,
                            clean_circular_scraps=False)
        assert man["bins"]["bin0"]["n_circular"] == 1
        fa = (Path(td) / "kept_bins" / "bin0.fa").read_text()
        seq = "".join(line.strip() for line in fa.splitlines() if not line.startswith(">"))
        assert len(seq) == len(Cs) + len(Z) - 2 * (k - 1), "circle must be trimmed by the closing overlap"


def test_c11_anchored_join_policy():
    """c11 join policies: an elimination join (the leaving end branches into B's open end AND into D, already
    placed inside another walk -- B is 'unique' only by elimination) is made by 'all' (v3.0); 'two_copy' makes it
    only while the seam unitigs are MAP copy <= 2 (< 2.5 lam) and 'anchored' never does; a join through an
    out-of-polymer terminus between two anchors and a circularisation are kept by every policy."""
    rng = np.random.default_rng(11)
    k = 61
    o1, o2, o3 = (_rand_seq_c4(rng, k - 1) for _ in range(3))
    A = _rand_seq_c4(rng, 9000) + o1          # 0: A's right end -> B (open end) and -> D (inside walk U-D-V)
    B = o1 + _rand_seq_c4(rng, 7000)           # 1
    U = _rand_seq_c4(rng, 8000) + o1          # 2
    D = o1 + _rand_seq_c4(rng, 3000) + o2      # 3
    V = o2 + _rand_seq_c4(rng, 6000)           # 4
    edges = [(1, 2), (1, 6), (5, 6), (7, 8)]   # A+->B+, A+->D+, U+->D+, D+->V+
    nodes, cps = np.arange(5), np.ones(5, np.int64)

    def joined(ws):
        return any(0 in [u for u, _ in w] and 1 in [u for u, _ in w] for w in ws)

    for dA, want in ((40.0, {"all": True, "two_copy": True, "anchored": False}),
                     (130.0, {"all": True, "two_copy": False, "anchored": False})):   # A at >= 3 copies of lam=40
        dep = np.full((5, 1), 40.0, np.float32)
        dep[0, 0] = dA
        gg = _make_graph([A, B, U, D, V], k=k, gfa_edges=edges, depth=dep)
        for pol, w in want.items():
            tr = WK.WalkTracer(gg)
            ws = tr.trace(nodes, cps, join_policy=pol)
            assert joined(ws) == w, f"depth {dA} policy {pol}: joined={joined(ws)} want {w}: {ws}"
            if not w and pol != "all":
                assert tr.stats["join_refused_unanchored"] >= 1
    # anchored out-of-polymer terminus join (P -> X -> Q, X in another polymer) and a circularisation are kept
    ovx, ovy = _rand_seq_c4(rng, k - 1), _rand_seq_c4(rng, k - 1)
    P_ = _rand_seq_c4(rng, 6000) + ovx
    X = ovx + _rand_seq_c4(rng, 150) + ovy
    Q = ovy + _rand_seq_c4(rng, 6000)
    gj = _make_graph([P_, X, Q], k=k, gfa_edges=[(1, 2), (3, 4)], depth=np.array([[50.0], [20.0], [50.0]], np.float32))
    Cs = o3 + _rand_seq_c4(rng, 5000) + ovx
    Z = ovx + _rand_seq_c4(rng, 100) + o3
    gc = _make_graph([Cs, Z], k=k, gfa_edges=[(1, 2), (3, 0)], depth=np.array([[60.0], [30.0]], np.float32))
    # the same route when P's end also touches a low-flow foreign dead-end tip T: no longer an unbranched chain, so
    # only the anchored out-of-polymer rule can accept it (and an in-bin placed copy on the route is never anchored)
    T_ = ovx + _rand_seq_c4(rng, 140)
    gt = _make_graph([P_, X, Q, T_], k=k, gfa_edges=[(1, 2), (3, 4), (1, 6)],
                     depth=np.array([[50.0], [20.0], [50.0], [1.0]], np.float32))
    for pol in ("anchored", "two_copy"):
        tr = WK.WalkTracer(gt)
        wt = tr.trace(np.array([0, 2]), np.ones(2, np.int64), join_policy=pol)
        assert len(wt) == 1 and [u for u, _ in wt[0]] in ([0, 1, 2], [2, 1, 0]), f"{pol}: branching route lost: {wt}"
        assert tr.stats["join_refused_unanchored"] == 0
    try:
        WK.WalkTracer(gj).trace(np.array([0, 2]), np.ones(2, np.int64), join_policy="two-copy")
        raise AssertionError("a misspelt join policy must raise")
    except ValueError:
        pass
    for pol in ("anchored", "two_copy"):
        wj = WK.WalkTracer(gj).trace(np.array([0, 2]), np.ones(2, np.int64), join_policy=pol)
        assert len(wj) == 1 and [u for u, _ in wj[0]] in ([0, 1, 2], [2, 1, 0]), f"{pol}: terminus join lost: {wj}"
        wc = WK.WalkTracer(gc).trace(np.array([0]), np.ones(1, np.int64), join_policy=pol)
        assert len(wc) == 1 and [u for u, _ in wc[0]] == [0, 1], f"{pol}: circularisation lost: {wc}"


def test_allele_read_locator_provenance():
    """c2 FASTQ locator: DEV registry first; otherwise the graph's build provenance gives the builder's sample
    order (S pairs required, R1 before R2, files on disk); anything else -> [] (consensus spelling)."""
    import json as _json
    from . import alleles as AL
    with tempfile.TemporaryDirectory() as td:
        gdir = Path(td) / "v3_graph"
        gdir.mkdir()
        fq = []
        for s in ("A", "B"):
            for r in (1, 2):
                p = Path(td) / f"SRR_{s}_R{r}.fq.gz"
                p.write_bytes(b"")
                fq.append(str(p))
        prov = {"cmd": ["bm-graph", "--reads", f"{fq[0]},{fq[1]};{fq[2]},{fq[3]}", "--k", "119"],
                "inputs_sha256": {q: "0" for q in sorted(fq, reverse=True)}}
        (gdir / "v3_graph.provenance.json").write_text(_json.dumps(prov))
        got = AL.default_read_files("wild15/x", 2, str(gdir))
        assert got == [(0, fq[0]), (0, fq[1]), (1, fq[2]), (1, fq[3])], got
        assert AL.default_read_files("wild15/x", 1, str(gdir)) == [], "sample count mismatch must give []"
        assert AL.default_read_files("wild15/x", 2, "") == []
        Path(fq[3]).unlink()
        assert AL.default_read_files("wild15/x", 2, str(gdir)) == [], "missing file must give []"
        prov["cmd"] = ["bm-graph", "--reads", f"{fq[1]},{fq[0]}"]
        (gdir / "v3_graph.provenance.json").write_text(_json.dumps(prov))
        assert AL.default_read_files("wild15/x", 1, str(gdir)) == [], "R2 before R1 must give []"


def _marker_graph(groups, k=21, seed=5, chain=()):
    """groups: list of (n_unitigs, length, gc, depth, markers per unitig (list of lists)); groups listed in chain are
    one GFA path, every other unitig is its own GFA component.  Returns (graph, features, 14-marker BAC domain)."""
    rng = np.random.default_rng(seed)
    seqs, dep, su, sm, sw, edges = [], [], [], [], [], []
    for gi, (n_u, L, gc, d, mks) in enumerate(groups):
        for i in range(n_u):
            u = len(seqs)
            if gi in chain and i > 0:
                edges.append((2 * (u - 1) + 1, 2 * u))
            seqs.append(_rand_seq(rng, L, gc))
            dep.append([d])
            for m in mks[i]:
                m, w = m if isinstance(m, tuple) else (m, 1.0)
                su.append(u)
                sm.append(m)
                sw.append(w)
    g = _make_graph(seqs, k=k, gfa_edges=edges, depth=np.array(dep, np.float32))
    from .features import tnf_counts
    M = 14
    f = SimpleNamespace(tnf=tnf_counts(g), scg_u=np.array(su, np.int64), scg_m=np.array(sm, np.int64),
                        scg_w=np.array(sw, np.float32), scg_names=np.array([f"m{i}" for i in range(M)]),
                        scg_is_bac=np.ones(M, bool), scg_is_ar=np.zeros(M, bool))
    return g, f


def test_purity_shield_conflict_peel():
    """c8 shield (ported in c10): a small piece carrying only a second copy of a held marker is peeled; a piece that
    also fills a missing marker (paralog + own gene), a marker-free piece and a large piece without physical
    evidence stay; two unanchored interchangeable copies and sub-0.3 completeness fragments are protected."""
    host = (12, 30_000, 0.5, 20.0, [[i] for i in range(12)])                 # 12/14 markers: comp 0.857
    foreign = (1, 20_000, 0.5, 20.0, [[3]])                                 # collides, fills nothing
    paralog = (1, 20_000, 0.5, 20.0, [[5, 12]])                             # collides but fills m12
    plain = (1, 20_000, 0.5, 20.0, [[]])
    big_same = (1, 60_000, 0.5, 20.0, [[7]])                                # >= 50 kb, no physical evidence
    g, f = _marker_graph([host, foreign, paralog, plain, big_same], chain=(0,))
    ctx = RF.build_context(g, f)
    nodes = np.arange(g.n)
    c = RF.Candidate("b0", nodes, np.ones(g.n), np.zeros(g.n, bool))
    res = RF.shield_peel(ctx, c)
    assert res is not None, "conflict piece not peeled"
    lab, info = res
    assert np.flatnonzero(lab).tolist() == [12], f"wrong pieces peeled: {np.flatnonzero(lab).tolist()}"
    assert info["dup_before"] == 3 and info["dup_after"] == 2
    g2, f2 = _marker_graph([host, paralog, big_same])
    ctx2 = RF.build_context(g2, f2)
    res2 = RF.shield_peel(ctx2, RF.Candidate("b2", np.arange(g2.n), np.ones(g2.n), np.zeros(g2.n, bool)))
    assert res2 is not None and np.flatnonzero(res2[0]).tolist() == [5], res2
    host_split = (12, 30_000, 0.5, 20.0, [[i] for i in range(11)] + [[11, (13, 0.25)]])
    frag = (1, 20_000, 0.5, 20.0, [[3, (13, 0.25)]])
    g3, f3 = _marker_graph([host_split, frag], chain=(0,))
    ctx3 = RF.build_context(g3, f3)
    assert RF.shield_peel(ctx3, RF.Candidate("b3", np.arange(g3.n), np.ones(g3.n), np.zeros(g3.n, bool))) is None
    c_low = RF.Candidate("b1", np.arange(6), np.ones(6), np.zeros(6, bool))
    assert RF.shield_peel(ctx, c_low) is None


def _write_graph_dir(d: Path, link_w: float, prof_reads: float = 5.0):
    """Minimal bm-graph output (3 unitigs u1-u2-u3, k=21, S=1) with one PE link of weight link_w."""
    d.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(11)
    seqs = {u: _rand_seq(rng, 300) for u in (1, 2, 3)}
    gfa = ["H\tVN:Z:1.0"] + [f"S\tu{u}\t{s}" for u, s in seqs.items()]
    gfa += ["L\tu1\t+\tu2\t+\t20M", "L\tu2\t+\tu3\t+\t20M"]
    (d / "unitig_graph.gfa").write_text("\n".join(gfa) + "\n")
    rows = ["unitig_id\tlen\tkmer_cov\treads_s0\ttouch_reads_s0\ttouch_depth_s0"]
    rows += [f"u{u}\t300\t10.0\t{prof_reads}\t20\t10.0" for u in seqs]
    (d / "unitig_prof.tsv").write_text("\n".join(rows) + "\n")
    (d / "unitig_links.tsv").write_text("u_a\tside_a\tu_b\tside_b\tpe95_s0\tlinks_s0\n"
                                        f"u1\t1\tu3\t0\t{link_w}\t{link_w}\n")
    (d / "m0_meta.json").write_text('{"k": 21, "nsamples": 1, "mean_rl": [150.0], "insert_med": [300.0]}')
    (d / "contigs.fa").write_text(">c0\n" + seqs[1] + "\n")


def test_wild15_clean4_resolver_and_content_keyed_cache():
    """c10: (1) wild15 graph resolution prefers the clean4 rebuild when it has a unitig_graph.gfa; (2) the NVMe graph
    cache is keyed by the SHA-256 of every loader input, so two graphs reached under one cache name never share an
    entry; (3) a pre-c10 path-keyed entry is never adopted (c12), not even for the directory it was built from."""
    from . import graph as GR
    from .run import input_provenance
    old_root = GR.CACHE_ROOT
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        k1, c4 = td / "k1", td / "clean4"
        for coh in ("a", "b"):
            _write_graph_dir(k1 / coh / "v3_graph", link_w=3.0)
        _write_graph_dir(c4 / "a" / "v3_graph", link_w=7.0, prof_reads=9.0)
        (c4 / "b").mkdir(parents=True)                      # clean4 dir without a graph: falls back to k1
        assert GR.wild15_graph_dir("a", roots=(c4, k1)) == c4 / "a" / "v3_graph"
        assert GR.wild15_graph_dir("b", roots=(c4, k1)) == k1 / "b" / "v3_graph"
        try:
            GR.wild15_graph_dir("zz", roots=(c4, k1))
            raise AssertionError("missing cohort must raise")
        except FileNotFoundError:
            pass
        try:
            GR.CACHE_ROOT = td / "cache"
            ga = GR.load_graph(k1 / "a" / "v3_graph", name="wild15_a", verbose=False)
            gc = GR.load_graph(c4 / "a" / "v3_graph", name="wild15_a", verbose=False)
            assert float(ga.pe_w.sum()) == 3.0 and float(gc.pe_w.sum()) == 7.0
            assert ga.meta["src_sig"] != gc.meta["src_sig"]
            files = sorted(p.name for p in (td / "cache" / "wild15_a").glob("graph_*.npz"))
            assert len(files) == 2, files
            # cache hits serve the right graph for each source, whichever was loaded last
            assert float(GR.load_graph(k1 / "a" / "v3_graph", name="wild15_a", verbose=False).pe_w.sum()) == 3.0
            assert float(GR.load_graph(c4 / "a" / "v3_graph", name="wild15_a", verbose=False).pe_w.sum()) == 7.0
            # a symlinked directory with identical bytes shares the entry (same content key)
            (td / "link").symlink_to(k1 / "a" / "v3_graph")
            assert GR.load_graph(td / "link", name="wild15_a", verbose=False).meta["src_sig"] == ga.meta["src_sig"]
            # legacy (pre-c10) entry: a k1-built graph.npz is never adopted for the clean4 directory ...
            legacy_dir = td / "cache" / "wild15_b"
            gb = GR.load_graph(k1 / "b" / "v3_graph", name="wild15_b", verbose=False, use_cache=False)
            gb.meta = {k: v for k, v in gb.meta.items() if k not in ("src_realpath", "src_sha256", "src_sig")}
            gb.pe_w = gb.pe_w * 0 + 123.0                    # marker: served only if adopted
            GR._save_graph_cache(gb, legacy_dir / "graph.npz")
            _write_graph_dir(c4 / "b" / "v3_graph", link_w=5.0)
            g_c4b = GR.load_graph(c4 / "b" / "v3_graph", name="wild15_b", verbose=False)
            assert float(g_c4b.pe_w.sum()) == 5.0, "legacy k1 entry served for a clean4 graph"
            # ... nor for the directory it was built from (c12: no legacy adoption; parsed from the source)
            g_k1b = GR.load_graph(k1 / "b" / "v3_graph", name="wild15_b", verbose=False)
            assert float(g_k1b.pe_w.sum()) == 3.0, "legacy entry adopted"
            assert len(list(legacy_dir.glob("graph_*.npz"))) == 2
            # code key (P0-4): an entry for the same inputs but another GRAPH_CACHE_VERSION / graph.py is never
            # served -- neither an unkeyed c10-c18 name nor a keyed entry whose stored key differs
            sig16 = ga.meta["src_sig"][:16]
            ck = GR.graph_code_key()
            assert ck["components"]["graph_cache_version"] == GR.GRAPH_CACHE_VERSION == 2
            stale = GR.load_graph(k1 / "a" / "v3_graph", name="wild15_s", verbose=False, use_cache=False)
            stale.pe_w = stale.pe_w * 0 + 77.0
            GR._save_graph_cache(stale, td / "cache" / "wild15_s" / f"graph_{sig16}_a0.npz")
            stale.meta = {**stale.meta, "graph_cache_key": "0" * 64}
            GR._save_graph_cache(stale, td / "cache" / "wild15_s" / f"graph_{sig16}_a0_gv2_{ck['key'][:16]}.npz")
            assert float(GR.load_graph(k1 / "a" / "v3_graph", name="wild15_s", verbose=False).pe_w.sum()) == 3.0
            assert GR.load_graph(k1 / "a" / "v3_graph", name="wild15_s", verbose=False).meta["graph_cache_key"] \
                == ck["key"]
            # manifest input hashes: loader inputs + contigs.fa (+ uemb when given)
            prov = input_provenance(gc)
            sha = prov["input_sha256"]
            assert set(sha) == {"unitig_graph.gfa", "unitig_prof.tsv", "unitig_links.tsv", "m0_meta.json",
                                "contigs.fa"}, sha
            assert sha["unitig_graph.gfa"] == hashlib.sha256((c4 / "a" / "v3_graph" / "unitig_graph.gfa")
                                                             .read_bytes()).hexdigest()
            assert prov["graph_src"] == str(c4 / "a" / "v3_graph")
        finally:
            GR.CACHE_ROOT = old_root


def test_git_provenance_repo_dirty():
    """c10: worktree-wide dirtiness ignores only the untracked asset symlinks (data, tools, bench/.venv,
    infra/.venv); any other untracked or modified path, or a HEAD move during the run, makes the run dirty."""
    import os
    env = {**os.environ, "GIT_OPTIONAL_LOCKS": "0", "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t",
           "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@t"}
    with tempfile.TemporaryDirectory() as td:
        repo = Path(td)
        run = lambda *a: subprocess.run(["git", *a], cwd=repo, env=env, capture_output=True, check=True)
        run("init", "-q")
        (repo / "a.py").write_text("x = 1\n")
        for d in ("bench", "infra"):
            (repo / d).mkdir()
            (repo / d / "keep.txt").write_text("k\n")
        run("add", "a.py", "bench/keep.txt", "infra/keep.txt")
        run("commit", "-q", "-m", "init")
        for p in ("data", "bench/.venv", "infra/.venv"):
            (repo / p).symlink_to(td)
        assert RO._repo_dirty(repo, env) == (False, []), RO._repo_dirty(repo, env)
        (repo / "tools").mkdir()                                # a real untracked directory, not a symlink: dirty
        (repo / "tools" / "f.txt").write_text("f\n")
        assert RO._repo_dirty(repo, env) == (True, ["?? tools/"]), RO._repo_dirty(repo, env)
        (repo / "tools" / "f.txt").unlink()
        (repo / "tools").rmdir()
        (repo / "tools").symlink_to(td)
        assert RO._repo_dirty(repo, env) == (False, [])
        (repo / "a.py").write_text("x = 2\n")
        dirty, bad = RO._repo_dirty(repo, env)
        assert dirty and bad == [" M a.py"], bad
    clean = {"git_sha": "s1", "repo_head_sha": "h1", "git_dirty": False, "repo_git_dirty": False}
    assert RO.merge_provenance(clean, dict(clean)) == clean
    assert RO.merge_provenance({**clean, "git_dirty": True}, dict(clean))["git_dirty"]
    moved = RO.merge_provenance(clean, {**clean, "repo_head_sha": "h2"})        # commit outside the package
    assert not moved["git_dirty"] and moved["repo_git_dirty"] and moved["repo_head_sha_at_start"] == "h1"
    pkg = RO.merge_provenance(clean, {**clean, "git_sha": "s2", "repo_head_sha": "h2"})
    assert pkg["git_dirty"] and pkg["repo_git_dirty"] and pkg["git_sha_at_start"] == "s1"
    # the merged provenance reaches the written manifest
    g = _make_graph(["ACGT" * 100], k=21, gfa_edges=[], depth=np.ones((1, 1), np.float32))
    with tempfile.TemporaryDirectory() as td:
        man = RO.write_bins(g, {"b0": [[(0, True)]]}, Path(td), prov_start={**clean, "git_dirty": True})
        assert man["git_dirty"] is True and "repo_git_dirty" in man


def test_uemb_alignment_check():
    """c10: check_uemb keeps a UEMB whose few extra records name nodes the GFA dropped (nodes.fa vs GFA), refuses
    one naming many absent ids, one whose sidecar describes another file, and one built for another cohort."""
    import json as _json
    n, dim = 40, 4
    g = _make_graph(["ACGT" * 60] * n, k=21, gfa_edges=[], depth=np.ones((n, 1), np.float32),
                    uids=list(range(10, 10 + n)))
    from . import graph as GR
    roots0 = (GR.WILD15_ROOT, GR.CLEAN4_ROOT)
    with tempfile.TemporaryDirectory() as td:
        GR.WILD15_ROOT, GR.CLEAN4_ROOT = Path(td) / "k1", Path(td) / "clean4"
        gdir = GR.CLEAN4_ROOT / "cohA" / "v3_graph"
        gdir.mkdir(parents=True)
        g.src = str(gdir)

        def write(name, uids, cohort_dir=None, sha=None):
            up = Path(td) / f"{name}_uemb.bin"
            buf = bytearray(struct.pack("<4sII", b"UEMB", len(uids), dim))
            for u in uids:
                buf += struct.pack("<I", u) + np.ones(dim, "<f4").tobytes()
            up.write_bytes(bytes(buf))
            side = {"cohort_dir": str(cohort_dir or gdir),
                    "uemb_sha256": sha or hashlib.sha256(bytes(buf)).hexdigest()}
            up.with_suffix(".json").write_text(_json.dumps(side))
            st = {}
            M.load_uemb(g, up, stats=st)
            return up, st

        up, st = write("ok", list(range(10, 49)) + [999])            # 1 of 40 records absent (2.5 %): kept
        info = M.check_uemb(g, up, st)
        assert info["n_rec"] == 40 and info["n_rec_matched"] == 39 and info["built_from_same_dir"]
        assert info["sidecar_sha_ok"] and abs(info["frac_absent"] - 0.025) < 1e-9
        k1 = GR.WILD15_ROOT / "cohA" / "v3_graph"                     # same cohort, k1 build root: kept
        assert M.check_uemb(g, *write("same_cohort", list(range(10, 50)), cohort_dir=k1)) is not None
        refused = [write("absent", list(range(10, 30)) + list(range(900, 920))),          # 50 % absent ids
                   write("stale", list(range(10, 50)), sha="0" * 64),                     # sidecar of another file
                   write("foreign", list(range(10, 50)), cohort_dir=GR.WILD15_ROOT / "cohB" / "v3_graph"),
                   write("otherbuild", list(range(10, 50)), cohort_dir=Path(td) / "x" / "cohA" / "v3_graph")]
        try:
            for up, st in refused:
                try:
                    M.check_uemb(g, up, st)
                    raise AssertionError(f"{up.name} not refused")
                except ValueError:
                    pass
        finally:
            GR.WILD15_ROOT, GR.CLEAN4_ROOT = roots0

def test_purity_shield_apply_filter_wiring():
    """c10: the shield inside apply_filter -- the peeled conflict piece becomes <bin>x (parked purity_peel, root =
    parent bin, re-walked, spelled with the ROOT's allele patch), the kept part loses exactly that unitig and its
    out_paths are the re-walked ones; shp=None (no purity shield) leaves the polymer whole."""
    host = (12, 30_000, 0.5, 20.0, [[i] for i in range(12)])
    foreign = (1, 20_000, 0.5, 20.0, [[3]])
    g, f = _marker_graph([host, foreign], chain=(0,))
    nodes = np.arange(g.n)
    members = {"ns1bin0000": (nodes, np.ones(g.n, np.int64), np.zeros(g.n, bool), np.zeros(g.n))}
    paths = WK.trace_walks(g, {b: (m[0], m[1], m[3]) for b, m in members.items()})
    allele = bytearray(g.seq(12))
    allele[5000] = ord("A") if allele[5000] != ord("A") else ord("C")
    patch = {"ns1bin0000": {12: bytes(allele)}}
    contigs, out_paths, reject, rep = RF.apply_filter(g, f, None, members, paths, min_bin_bp=10_000,
                                                      seq_patch=patch, verbose=False)
    assert reject["ns1bin0000x"] == "purity_peel" and rep["roots"]["ns1bin0000x"] == "ns1bin0000"
    assert [p["bin"] for p in rep["shield"]] == ["ns1bin0000"] and rep["shield"][0]["n_peeled"] == 1
    assert {u for w in out_paths["ns1bin0000x"] for u, _ in w} == {12}
    assert 12 not in {u for w in out_paths["ns1bin0000"] for u, _ in w}
    seqs = [s for _, _, s in contigs["ns1bin0000x"]]
    from .graph import revcomp
    assert len(seqs) == 1 and seqs[0] in (bytes(allele).decode(), revcomp(bytes(allele)).decode()), \
        "peeled piece not spelled with the root bin's allele patch"
    c2, p2, r2, rep2 = RF.apply_filter(g, f, None, members, paths, min_bin_bp=10_000, shp=None, stp=None,
                                       verbose=False)
    assert sorted(c2) == ["ns1bin0000"] and rep2["shield"] == [] and rep2["version"] == RF.FILTER_VERSION


def _strain_soup(d_a, d_b, dup_m=(0, 1, 2, 3), b_only=(), stem_dup=(), n_bub=100):
    """Two strains (depths d_a, d_b per sample) sharing 101 stems through n_bub two-arm bubbles with cis PE blocks
    (_make_synth_phasing_graph).  14 BAC markers: m0..m11 one per stem except those in b_only, which sit only on
    strain-B arms; dup_m get a second copy on a B arm, stem_dup a second copy on a stem (stems 80..).
    -> (graph, features, members, paths, B arms)."""
    g, _, tb = _make_synth_phasing_graph(d_a, d_b, n_bub=n_bub, block_sz=4, seed=11)
    barm = sorted(tb)
    su, sm = [], []
    for m in range(12):
        su.append(barm[40 + m] if m in b_only else m)
        sm.append(m)
    for j, m in enumerate(dup_m):
        su.append(barm[60 + j])
        sm.append(m)
    for j, m in enumerate(stem_dup):
        su.append(80 + j)
        sm.append(m)
    from .features import tnf_counts
    f = SimpleNamespace(tnf=tnf_counts(g), scg_u=np.array(su, np.int64), scg_m=np.array(sm, np.int64),
                        scg_w=np.ones(len(su), np.float32), scg_names=np.array([f"m{i}" for i in range(14)]),
                        scg_is_bac=np.ones(14, bool), scg_is_ar=np.zeros(14, bool))
    nodes = np.arange(g.n)
    members = {"ns1bin0000": (nodes, np.ones(g.n, np.int64), np.zeros(g.n, bool), np.zeros(g.n))}
    paths = WK.trace_walks(g, {b: (m[0], m[1], m[3]) for b, m in members.items()})
    return g, f, members, paths, set(barm)


def test_c13_s1_strain_peel_and_soup_gate():
    """c13 (S = 1): a strain soup (two-arm bubble load + INLOOP duplication) whose arms separate by depth is peeled --
    the primary keeps every stem and lamA arm and loses the duplicated lamB copies (kept), the minor (every lamB arm +
    the stems, which carry the other strain's flow) is parked strain_minor; the contamination line depends on the class
    (0.05 below the MQ line); arms closer than min_ratio are not peeled; a tied soup is parked whole (soup_strain); a
    peel that would cut the primary's own markers is refused and the soup parked; no duplication, S >= 2 and
    eukaryote-class polymers are untouched."""
    def run(*a, **kw):
        g, f, mem, paths, barm = _strain_soup(*a, **kw)
        return (g, f, mem, barm) + RF.apply_filter(g, f, None, mem, paths, min_bin_bp=10_000, verbose=False)

    stems = set(range(101))
    g, f, mem, barm, contigs, out_paths, reject, rep = run([25.0], [10.0])
    s = rep["strain"]
    assert len(s) == 1 and s[0]["peeled"] and s[0]["dup"] >= 0.25 and s[0]["dup_primary"] == 0.0, s
    assert reject["ns1bin0000"] is None and reject["ns1bin0000m"] == "strain_minor", reject
    prim = {u for w in out_paths["ns1bin0000"] for u, _ in w}
    assert not prim & barm and stems <= prim, "primary must hold all stems and no lamB arm"
    assert rep["features"]["ns1bin0000"]["scg_dup_frac"] == 0.0 and rep["features"]["ns1bin0000"]["scg_comp"] > 0.85
    # the two parts as built (strain_rescue): contents, shared stems and the cavity flow they carry
    ctx = RF.build_context(g, f)
    nodes = np.arange(g.n)
    c = RF.Candidate("b", nodes, np.ones(g.n, np.int64), np.zeros(g.n, bool), other=np.zeros(g.n))
    c.contigs = [([], False, "N" * 100_000)]
    out, log = RF.strain_rescue(ctx, {"b": c}, RF.StrainParams(), assemble=lambda ws, root: [], tracer=WK.WalkTracer(g))
    pa, pm = out["b"], out["bm"]
    lamA, lamB = log[0]["lamA"], log[0]["lamB"]
    shared_stems = set(pm.nodes.tolist()) & stems              # stems whose depth fits lamA + lamB best
    assert 2.0 < lamA / lamB < 3.2 and set(pm.nodes.tolist()) == barm | shared_stems and len(shared_stems) >= 90
    assert set(pa.nodes.tolist()) == set(range(g.n)) - barm, "primary = every node but the lamB arms"
    st_a, st_m = np.isin(pa.nodes, list(shared_stems)), np.isin(pm.nodes, list(shared_stems))
    assert (pa.shared == st_a).all() and (pm.shared == st_m).all()
    assert np.allclose(pa.other[st_a], lamB) and np.allclose(pm.other[st_m], lamA) and not pa.other[~st_a].any()
    # arms closer than min_ratio: no peel (stub phaser: the real phase with lamB moved to lamA / 1.2)
    r0 = PH.PhaseIndex(g).phase_split(nodes, min_bubbles=35)
    for ratio, peeled in ((1.2, False), (1.3, True)):
        r = dataclasses.replace(r0, lam_B=r0.lam_A / ratio)
        res = RF.strain_peel(ctx, c, lambda: SimpleNamespace(phase_split=lambda *a, **k: r), RF.StrainParams())
        assert (res[0] is not None) == peeled, (ratio, res[-1])
    # class line: one duplicated marker (0.071 < MQ line) on a B arm is removable -> peeled to 0 (< 0.05) ...
    *_, reject, rep = run([25.0], [10.0], dup_m=(0,))
    assert rep["strain"][0]["peeled"] and reject["ns1bin0000"] is None
    # ... on a stem it stays (0.071 >= the 0.05 line of its class): refused, and not parked (< 0.10)
    *_, reject, rep = run([25.0], [10.0], dup_m=(), stem_dup=(0,))
    assert rep["strain"][0]["peeled"] is False and rep["strain"][0]["dup_primary"] > 0.05 and reject == {"ns1bin0000": None}
    *_, reject, rep = run([25.0], [10.0], dup_m=(), stem_dup=(0, 1))
    assert rep["strain"][0]["peeled"] is False and reject == {"ns1bin0000": "soup_strain"}
    # no duplication: not a strain soup at all
    *_, reject, rep = run([25.0], [10.0], dup_m=())
    assert rep["strain"] == [] and reject == {"ns1bin0000": None}
    # tied strains: no phase -> parked whole
    *_, reject, rep = run([15.0], [15.0])
    assert rep["strain"][0]["peeled"] is False and reject == {"ns1bin0000": "soup_strain"}, (rep["strain"], reject)
    # 4 of the 12 single-copy markers sit on lamB arms (the low-depth part is the primary's own genome): refused
    *_, reject, rep = run([25.0], [10.0], b_only=(8, 9, 10, 11))
    assert rep["strain"][0]["peeled"] is False and rep["strain"][0]["comp_primary"] < rep["strain"][0]["comp"] - 0.05
    assert reject == {"ns1bin0000": "soup_strain"}, reject
    # S >= 2: the engine's multi-sample fork owns strains; neither the peel nor the strain gate runs
    *_, reject, rep = run([25.0, 12.0], [10.0, 6.0])
    assert rep["strain"] == [] and reject == {"ns1bin0000": None}, reject
    # eukaryote class on the engine's polymer bp: 14 BAC markers at > 5 Mb (copies x 60) is sparse-SCG
    vec = np.asarray((RF._marker_csr(ctx).T @ np.ones(g.n))).ravel()
    assert RF._strain_load(ctx, nodes, np.ones(g.n), vec)[1] == 0.0
    assert RF._strain_load(ctx, nodes, np.full(g.n, 60.0), vec)[1] == 1.0
    stp = RF.StrainParams()
    soup = dict(bp=5e6, n_ctg=50.0, n50=3e5, n50_frac=0.06, max_frac=0.1, circ_frac=0.0, scg_dup_frac=0.2, dchi=0.0,
                scg_present=50.0, tot_depth=30.0, bub_arm_frac=0.3, euk_sparse=0.0)
    assert RF.gate_decision(soup, 1, stp=stp) == "soup_strain" and RF.gate_decision(soup, 1) is None
    assert RF.gate_decision({**soup, "euk_sparse": 1.0}, 1, stp=stp) is None
    assert RF.gate_decision({**soup, "bub_arm_frac": 0.05}, 1, stp=stp) is None
    assert RF.gate_decision({**soup, "scg_dup_frac": 0.08}, 1, stp=stp) is None
    assert RF.gate_decision(soup, 2, stp=stp) is None


def test_feature_cache_v3_code_key_no_legacy_reads():
    """c12: the feature cache is keyed on the graph's input SHA-256 table AND feature_code_key() (FEATURES_VERSION,
    features.py, walks.py, bm-scg / Pfam / TIGR SHA-256s, the INLOOP marker lists, the scan tracer switches).  Pre-v3
    entries (pre-c10 <name>.npz and c10 <name>_<sig16>_a0.npz) are never opened; a changed code key, a stored-key
    mismatch or an old version rescans; feature provenance says fresh / cached."""
    from types import SimpleNamespace
    from . import features as FT
    from . import graph as GR
    from . import _compat as REG
    calls, opened = [], []
    sha = {"bm_scg_m4": "a" * 64, "scg_pfam_hmm": "b" * 64, "scg_tigr_hmm": "c" * 64}

    def fake_scan(g, threads=32):
        calls.append(g.src)
        return (np.array([0], np.int64), np.array([0], np.int32), np.array([1.0], np.float32),
                ["m0"], np.array([True]), np.array([False]))

    real_load = np.load

    def spy_load(path, *a, **k):
        opened.append(Path(path).name)
        return real_load(path, *a, **k)

    saved = (GR.CACHE_ROOT, FT.CACHE_ROOT, FT.scan_inloop_scg_paths, REG.resolve_asset, FT.np.load)
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        try:
            GR.CACHE_ROOT = FT.CACHE_ROOT = td / "cache"
            FT.scan_inloop_scg_paths = fake_scan
            REG.resolve_asset = lambda key, **kw: SimpleNamespace(sha256=sha[key])
            _write_graph_dir(td / "k1" / "v3_graph", link_w=3.0)
            g = GR.load_graph(td / "k1" / "v3_graph", name="w", verbose=False)
            sig16 = g.meta["src_sig"][:16]
            # plant both pre-v3 layouts with a recognisable marker weight
            arrs = {k: v for k, v in FT.load_features(g, use_cache=False, verbose=False).__dict__.items()
                    if k in FT.Features.__dataclass_fields__}
            arrs["scg_w"] = np.array([9.0], np.float32)
            for nm in ("w.npz", f"w_{sig16}_a0.npz"):
                np.savez(td / "cache" / nm, src=np.array(g.src), src_sig=np.array(g.meta["src_sig"]),
                         n=np.array(g.n), version=np.array(2), **arrs)
            calls.clear()
            FT.np.load = spy_load
            f1 = FT.load_features(g, verbose=False)
            ck = FT.feature_code_key()
            assert float(f1.scg_w[0]) == 1.0 and len(calls) == 1, "a pre-v3 entry was served"
            assert f1.provenance["features_fresh_or_cached"] == "fresh"
            assert f1.provenance["feature_cache_key"] == ck["key"] and f1.provenance["features_version"] == 3
            assert f1.provenance["bm_scg_sha256"] == "a" * 64 and f1.provenance["n_inloop_hits"] == 1
            assert f1.provenance["tracer_code_sha256"] == ck["components"]["walks_py_sha256"]
            v3 = FT.feature_cache_path(g, ck["key"])
            assert v3.name == f"w_{sig16}_a0_fv3_{ck['key'][:16]}.npz" and v3.exists()
            f2 = FT.load_features(g, verbose=False)
            assert len(calls) == 1 and f2.provenance["features_fresh_or_cached"] == "cached"
            assert float(f2.scg_w[0]) == 1.0
            assert all(nm.startswith("w_") and "_fv3_" in nm for nm in opened), f"pre-v3 file read: {opened}"
            n_open = len(opened)
            f3 = FT.load_features(g, verbose=False, refresh=True)      # run.py --fresh-features: rescan, rewrite
            assert len(calls) == 2 and len(opened) == n_open and f3.provenance["features_fresh_or_cached"] == "fresh"
            assert FT.load_features(g, verbose=False).provenance["features_fresh_or_cached"] == "cached"
            # any component of the code key changes the entry: scanner asset, tracer switches
            sha["bm_scg_m4"] = "d" * 64
            k2 = FT.feature_code_key()["key"]
            assert k2 != ck["key"]
            FT.load_features(g, verbose=False)
            assert len(calls) == 3 and FT.feature_cache_path(g, k2).exists()
            flags = dict(FT.SCAN_TRACER_FLAGS)
            FT.SCAN_TRACER_FLAGS["enable_superbubble"] = False
            try:
                assert FT.feature_code_key()["key"] != k2
            finally:
                FT.SCAN_TRACER_FLAGS.clear(); FT.SCAN_TRACER_FLAGS.update(flags)
            # a file under the right name whose stored full key or version differs is rescanned, not served
            z = dict(real_load(FT.feature_cache_path(g, k2)))
            z["feature_cache_key"] = np.array("0" * 64)
            np.savez(FT.feature_cache_path(g, k2), **z)
            FT.load_features(g, verbose=False)
            assert len(calls) == 4
            z = dict(real_load(FT.feature_cache_path(g, k2)))
            z["version"] = np.array(2)
            np.savez(FT.feature_cache_path(g, k2), **z)
            FT.load_features(g, verbose=False)
            assert len(calls) == 5
            assert all("_fv3_" in nm for nm in opened), f"pre-v3 file read: {opened}"
        finally:
            GR.CACHE_ROOT, FT.CACHE_ROOT, FT.scan_inloop_scg_paths, REG.resolve_asset, FT.np.load = saved


def test_scan_projection_conserves_copies():
    """c12: _project_hits gives each hit exactly cov copies however many k-1-overlapping unitigs it crosses
    (exclusive spans), adds distinct hits on one visit of a unitig and takes the max over visits -- within one walk
    or across walks -- that re-read it (repeat budget)."""
    import pandas as pd
    from . import features as FT
    k1, half = 20, 10.0
    L = np.array([300, 25, 23, 25, 300], np.int64)          # a strain-bubble-like run of short unitigs
    st = np.r_[0, np.cumsum(L[:-1] - k1)].astype(np.int64)
    en = st + L
    us = np.arange(5, dtype=np.int64)
    b0 = st + half * (np.arange(5) > 0)                     # walk ends are graph dead ends here
    b1 = en - half * (np.arange(5) < 4)
    # walk 1: unitig 2 alone (both its ends have graph neighbours); walk 2: unitig 5 visited twice
    L2 = np.array([400, 30, 400], np.int64)
    st2 = np.r_[0, np.cumsum(L2[:-1] - k1)].astype(np.int64)
    spans = [(us, b0, b1, np.arange(5)),
             (np.array([2], np.int64), np.array([half]), np.array([23 - half]), np.array([5])),
             (np.array([5, 6, 5], np.int64), st2 + half * (np.arange(3) > 0), st2 + L2 - half * (np.arange(3) < 2),
              np.arange(6, 9))]
    h = pd.DataFrame({"contig": ["0", "1", "2", "2"], "dna_start": [250, 0, 50, 500], "dna_end": [340, 23, 350, 800],
                      "mi": [0, 0, 4, 4], "cov": [0.8, 1.0, 1.0, 1.0]})
    u, m, w = FT._project_hits(h, spans)
    assert list(zip(u.tolist(), m.tolist())) == sorted(set(zip(u.tolist(), m.tolist())))
    # hit 0 alone: shares sum to cov; the v2 full-span projection of the same hit counted > 1.3 copies
    u0, m0, w0 = FT._project_hits(h.iloc[[0]], spans)
    assert abs(float(w0.sum()) - 0.8) < 1e-6 and len(u0) == 5
    ov = np.minimum(en, 340) - np.maximum(st, 250)
    assert (ov[ov > 0] / 90).sum() > 1.3
    # unitig 2 re-read by walk 1 (share 3/23 of a full copy) keeps the max of the two reads, not their sum
    walk0_share2 = 0.8 * 3 / 90
    assert abs(float(w[(u == 2) & (m == 0)][0]) - max(walk0_share2, 3 / 23)) < 1e-6
    # unitig 5 is hit once on each of its two visits in walk 2: one copy (max over visits), not two
    assert abs(float(w[(u == 5) & (m == 4)][0]) - 1.0) < 1e-6
    # two distinct hits of one marker on one visit add up (paralog on a long unitig)
    h2 = pd.DataFrame({"contig": ["0", "0"], "dna_start": [20, 150], "dna_end": [120, 250], "mi": [3, 3],
                       "cov": [1.0, 1.0]})
    u2, m2, w2 = FT._project_hits(h2, spans)
    assert list(u2) == [0] and abs(float(w2[0]) - 2.0) < 1e-6


def test_scan_inloop_scg_paths_spans_and_siblings():
    """c12: the real scan driver with a stand-in scanner -- the span builder trims half the k-1 overlap only at unitig
    ends that have a GFA neighbour (whatever the walk position), so a hit over A-X1-C sums to cov; the popped bubble
    allele X2 inherits X1's final share; walks shorter than 400 bp are not scanned."""
    import pandas as pd
    from . import features as FT
    rng = np.random.default_rng(3)
    k = 21
    o1, o2 = _rand_seq(rng, k - 1), _rand_seq(rng, k - 1)
    A = _rand_seq(rng, 480) + o1                              # 0
    X1, X2 = o1 + "A" + o2, o1 + "C" + o2                     # 1, 2: SNP bubble arms (41 bp)
    C = o2 + _rand_seq(rng, 480)                              # 3
    D = _rand_seq(rng, 300)                                   # 4: isolated, its walk (300 bp) is not scanned
    g = _make_graph([A, X1, X2, C, D], k=k, gfa_edges=[(1, 2), (1, 4), (3, 6), (5, 6)],
                    depth=np.array([[20.0], [15.0], [5.0], [20.0], [20.0]], np.float32), bubbles=[(0, 3, 1, 2)])
    seen = []

    def fake_scan(records, threads=32):
        recs = list(records)
        seen.extend(nm for nm, _ in recs)
        assert len(recs) == 1 and len(recs[0][1]) == 1001, [(nm, len(sq)) for nm, sq in recs]
        h = pd.DataFrame({"contig": ["0"], "dna_start": [400], "dna_end": [600], "mi": [0], "cov": [1.0]})
        return h, ["m0"], np.array([True]), np.array([False])

    saved = FT._run_bm_scg
    try:
        FT._run_bm_scg = fake_scan
        u, m, w, *_ = FT.scan_inloop_scg_paths(g, threads=1)
    finally:
        FT._run_bm_scg = saved
    got = dict(zip(u.tolist(), w.tolist()))
    # owned spans in walk coordinates: A [0, 490) (dead start), X1 [490, 511), C [511, 1001) (dead end)
    assert set(got) == {0, 1, 2, 3}, got
    assert abs(got[0] - 0.45) < 1e-6 and abs(got[1] - 0.105) < 1e-6 and abs(got[3] - 0.445) < 1e-6, got
    assert abs(got[0] + got[1] + got[3] - 1.0) < 1e-6
    assert abs(got[2] - got[1]) < 1e-6, "popped allele X2 must inherit X1's share"
    assert seen == ["0"]


def test_emit_walk_bins_join_policy_and_provenance():
    """c12: the readout threads Params.join_policy into every joining trace (the polymer walks and the c8 shield /
    c3 split re-walks) and stamps the features' provenance (+ allele_recall_reads_used) into unified_manifest.json."""
    import json
    from dataclasses import replace
    from . import engine as E
    from .run import emit_walk_bins
    host = (12, 30_000, 0.5, 20.0, [[i] for i in range(12)])
    foreign = (1, 20_000, 0.5, 20.0, [[3]])                   # peeled by the shield -> one re-walk
    g, f = _marker_graph([host, foreign], chain=(0,))
    f.provenance = {"features_version": 3, "feature_cache_key": "k" * 64, "features_fresh_or_cached": "fresh"}
    n, M = g.n, len(f.scg_names)
    st = SimpleNamespace(z1=np.zeros(n, np.int64), z2=np.full(n, -1, np.int64),
                         BP=np.array([float(g.length.sum())]), SY=g.y.sum(0, keepdims=True).astype(np.float64),
                         SE=g.E.sum(0, keepdims=True).astype(np.float64), MK=np.zeros((1, M)))
    nd = SimpleNamespace(calib={}, h_c0=42.0)
    P = replace(E.Params(), join_policy="anchored", allele_recall=False, min_bin_bp=10_000)
    calls = []
    real = WK.WalkTracer.trace

    def spy(self, nodes, copies, *a, **kw):
        if kw.get("enable_join", True):
            calls.append(kw.get("join_policy"))
        return real(self, nodes, copies, *a, **kw)

    try:
        WK.WalkTracer.trace = spy
        with tempfile.TemporaryDirectory() as td:
            emit_walk_bins(g, f, None, nd, st, P, Path(td), {"tier": "synth"}, tier="synth")
            man = json.loads((Path(td) / "unified_manifest.json").read_text())
    finally:
        WK.WalkTracer.trace = real
    assert len(calls) >= 2 and set(calls) == {"anchored"}, calls
    fp = man["feature_provenance"]
    assert fp["features_version"] == 3 and fp["feature_cache_key"] == "k" * 64
    assert fp["allele_recall_reads_used"] is False and "allele_recall_reads_used" not in man
    assert man["replicon_filter"]["shield"], "the toy must exercise the shield re-walk"


def test_c28_xnode_span_and_zero_depth_walks():
    """c28 F3: a single-copy-depth X-node (2 in-bin continuations on both ends) is crossed under "spanned" only on
    orientation-aware read pairs from its flank (node-level PE whose reads point the wrong way does not span it);
    F6: an all-sample zero-depth unitig is never walked through."""
    rng = np.random.default_rng(28)
    k = 31
    oa, ob = _rand_seq_c4(rng, k - 1), _rand_seq_c4(rng, k - 1)
    seqs = [_rand_seq_c4(rng, 3000) + oa, ob + _rand_seq_c4(rng, 3000), oa + _rand_seq_c4(rng, 200) + ob,
            _rand_seq_c4(rng, 3000) + oa, ob + _rand_seq_c4(rng, 3000)]
    edges = [(1, 4), (5, 2), (7, 4), (5, 8)]          # A1 -> X -> B1, A2 -> X -> B2; X = unitig 2
    depth = np.array([[20.0], [20.0], [20.0], [20.0], [20.0]], np.float32)   # X at ONE copy of the flow

    def walks(pe, **kw):
        g = _make_graph(seqs, k=k, gfa_edges=edges, depth=depth, pe_edges=pe)
        tr = WK.WalkTracer(g)
        ws = tr.trace(np.arange(5), np.ones(5, np.int64), join_policy="spanned", **kw)
        return [[u for u, _ in w] for w in ws], tr.stats

    def crosses(ws, a, b):
        return any(w[i - 1:i + 2] in ([a, 2, b], [b, 2, a]) for w in ws for i in range(1, len(w) - 1))

    # pairs from A1's LEFT end to B1: node-level PE (the pre-c28 PE window follows it), but they do not span X
    wrong = [(0, 2, 12.0)]
    ws, st = walks(wrong)
    assert crosses(ws, 0, 1) and st["xnodes"] == 0, ws
    ws, st = walks(wrong, xnode_span=True)
    assert not crosses(ws, 0, 1) and st["xnodes"] == 1 and st["stop_repeat_unspanned"] >= 1, (ws, dict(st))
    # pairs leaving A1 towards X and entering B1 span it
    ws, st = walks([(1, 2, 12.0)], xnode_span=True)
    assert crosses(ws, 0, 1) and st["repeat_spanned"] >= 1, (ws, dict(st))

    # F6: A -> Z -> B with Z read by no sample
    o1, o2 = _rand_seq_c4(rng, k - 1), _rand_seq_c4(rng, k - 1)
    s3 = [_rand_seq_c4(rng, 3000) + o1, o1 + _rand_seq_c4(rng, 150) + o2, o2 + _rand_seq_c4(rng, 3000)]
    d3 = np.array([[20.0], [0.0], [20.0]], np.float32)
    for skip in (False, True):
        g = _make_graph(s3, k=k, gfa_edges=[(1, 2), (3, 4)], depth=d3)
        tr = WK.WalkTracer(g)
        ws = [[u for u, _ in w] for w in tr.trace(np.arange(3), np.ones(3, np.int64), join_policy="spanned",
                                                     skip_zero_depth=skip)]
        if skip:
            assert sorted(ws) == [[0], [2]] and tr.stats["skip_zero_depth"] == 1, ws
        else:
            assert [sorted(w) for w in ws] == [[0, 1, 2]], ws
    # outside "spanned" (the calibration spelling) the rules are inert
    g = _make_graph(s3, k=k, gfa_edges=[(1, 2), (3, 4)], depth=d3)
    ws = WK.WalkTracer(g).trace(np.arange(3), np.ones(3, np.int64), join_policy="two_copy", skip_zero_depth=True)
    assert [sorted(u for u, _ in w) for w in ws] == [[0, 1, 2]], ws


def test_c38_full_graph_xnode_gate():
    """c38 walk_xnode_full: X's other branches (A2, B2) sit outside the bin, so in-bin A1 - X - B1 is a chain that c28
    F3 cannot see.  Strict mode (1) crosses X only on pairs spanning it to B1 (none: stop; to B2: foreign stop);
    evidence mode (2) refuses only the foreign-spanned crossing.  A 2-arm bubble reconverging after X is one group."""
    rng = np.random.default_rng(38)
    k = 31
    oa, ob, oc = _rand_seq_c4(rng, k - 1), _rand_seq_c4(rng, k - 1), _rand_seq_c4(rng, k - 1)
    seqs = [_rand_seq_c4(rng, 3000) + oa, ob + _rand_seq_c4(rng, 3000), oa + _rand_seq_c4(rng, 200) + ob,
            _rand_seq_c4(rng, 3000) + oa, ob + _rand_seq_c4(rng, 3000)]
    edges = [(1, 4), (5, 2), (7, 4), (5, 8)]          # A1 -> X -> B1, A2 -> X -> B2; X = unitig 2
    depth = np.full((5, 1), 20.0, np.float32)
    inbin = np.array([0, 2, 1])

    def walks(pe, sq=seqs, ed=edges, dp=depth, **kw):
        g = _make_graph(sq, k=k, gfa_edges=ed, depth=dp, pe_edges=pe)
        tr = WK.WalkTracer(g)
        ws = tr.trace(inbin, np.ones(3, np.int64), join_policy="spanned", xnode_span=True, **kw)
        return [[u for u, _ in w] for w in ws], tr.stats

    def crosses(ws):
        return any(w[i - 1:i + 2] in ([0, 2, 1], [1, 2, 0]) for w in ws for i in range(1, len(w) - 1))

    ws, st = walks([])
    assert crosses(ws) and st["xnodes"] == 0 and st["xnodes_full"] == 0, (ws, dict(st))
    ws, st = walks([], xnode_full=1)
    assert not crosses(ws) and st["xnodes_full"] == 1 and st["stop_xnode_unspanned"] >= 1, (ws, dict(st))
    ws, st = walks([(1, 2, 12.0)], xnode_full=1)                  # A1 -> B1 pairs span X
    assert crosses(ws) and st["xnode_spanned"] >= 1, (ws, dict(st))
    for mode in (1, 2):
        ws, st = walks([(1, 8, 12.0)], xnode_full=mode)           # A1's pairs go to the foreign B2
        assert not crosses(ws) and st["stop_xnode_foreign"] >= 1, (mode, ws, dict(st))
    ws, st = walks([], xnode_full=2)                              # no evidence: c28 rules (in-bin chain) decide
    assert crosses(ws) and st["stop_xnode_foreign"] == 0, (ws, dict(st))
    # B1 and B2 reconverge on C (a 2-arm bubble): X has one continuation group on its right end
    sq2 = [seqs[0], ob + _rand_seq_c4(rng, 3000) + oc, seqs[2], seqs[3], ob + _rand_seq_c4(rng, 3000) + oc,
           oc + _rand_seq_c4(rng, 3000)]
    ws, st = walks([], sq=sq2, ed=edges + [(3, 10), (9, 10)], dp=np.full((6, 1), 20.0, np.float32), xnode_full=1)
    assert crosses(ws) and st["xnodes_full"] == 0, (ws, dict(st))
    # a short, shallow, dead-end error stub on X's right end is no branch
    sq3 = seqs[:4] + [ob + _rand_seq_c4(rng, 20)]
    d3 = depth.copy()
    d3[4] = 1.0
    ws, st = walks([], sq=sq3, dp=d3, xnode_full=1)
    assert crosses(ws) and st["xnodes_full"] == 0, (ws, dict(st))


def test_c28_soup_shattered_gate():
    """c28 (c27 F8): a prokaryotic polymer with calibration N50 < 2.5 kb and >= 0.15 INLOOP duplication (>= 3 excess
    copies) is parked as soup_shattered; contiguous, clean, diploid (c39; c28: sparse-SCG eukaryote) or disabled cases are kept."""
    soup = dict(bp=8.4e6, n_ctg=4000.0, n50=2253.0, n50_frac=0.0003, max_frac=0.002, circ_frac=0.0,
                scg_dup_frac=0.197, scg_extra=11.8, dchi=0.0, euk_sparse=0.0, bub_arm_frac=0.0, scg_present=50.0,
                tot_depth=10.0)
    assert RF.gate_decision(soup, 1) == "soup_shattered"
    assert RF.gate_decision(soup, 2) == "soup_shattered"
    assert RF.gate_decision({**soup, "n50": 2600.0}, 1) is None
    assert RF.gate_decision({**soup, "scg_dup_frac": 0.12}, 1) is None
    assert RF.gate_decision({**soup, "scg_extra": 2.0}, 1) is None
    # c39 default "diploid": a sparse-SCG eukaryote polymer is spared only with the c32 diploid signature
    euk = {**soup, "euk_sparse": 1.0}
    assert RF.gate_decision(euk, 1) == "soup_shattered"
    assert RF.gate_decision({**euk, "diploid": 1.0}, 1) is None
    assert RF.gate_decision({**soup, "diploid": 1.0}, 1) is None
    assert RF.gate_decision(euk, 1, RF.GateParams(shatter_euk_exempt="all")) is None           # c28
    assert RF.gate_decision({**soup, "diploid": 1.0}, 1, RF.GateParams(shatter_euk_exempt="all")) == "soup_shattered"
    assert RF.gate_decision({**euk, "diploid": 1.0}, 1, RF.GateParams(shatter_euk_exempt="none")) == "soup_shattered"
    try:
        RF.gate_decision(euk, 1, RF.GateParams(shatter_euk_exempt="yes"))
    except ValueError:
        pass
    else:
        raise AssertionError("unknown shatter_euk_exempt mode accepted")
    assert RF.shatter_counterfactual(euk, 1, RF.GateParams(), None) == {
        "all": None, "diploid": "soup_shattered", "none": "soup_shattered"}
    assert RF.shatter_counterfactual(soup, 1, RF.GateParams(), None) is None                    # no mode spares it
    assert RF.shatter_counterfactual({**euk, "n50": 2600.0}, 1, RF.GateParams(), None) is None
    assert RF.gate_decision(soup, 1, RF.GateParams(shatter_n50=0.0)) is None
    # the 0.50 duplication soup rule still names its own reason first
    assert RF.gate_decision({**soup, "scg_dup_frac": 0.6}, 1) == "soup_scg_dup"



def test_feature_code_key_ignores_libbm_onephase_edits():
    """Audit #15: feature_code_key hashes tnf.rs + features.py + walks.py + graph.py + bm_scg_m4 (not
    libbm_onephase.dylib), so solver.rs / walks.rs rebuilds do not invalidate the feature cache."""
    from types import SimpleNamespace
    from . import features as FT
    from . import rust_bridge as RB
    from . import _compat as REG
    sha = {"bm_scg_m4": "a" * 64, "scg_pfam_hmm": "b" * 64, "scg_tigr_hmm": "c" * 64}
    saved = (REG.resolve_asset, RB.lib_sha256, dict(FT._CODE_SHA256))
    try:
        REG.resolve_asset = lambda key, **kw: SimpleNamespace(sha256=sha[key])
        RB.lib_sha256 = lambda: "1" * 64
        k1 = FT.feature_code_key()
        assert "libbm_onephase_sha256" not in k1["components"]
        assert "tnf_rs_sha256" in k1["components"] and len(k1["components"]["tnf_rs_sha256"]) == 64
        RB.lib_sha256 = lambda: "2" * 64
        k2 = FT.feature_code_key()
        assert k1["key"] == k2["key"], "libbm_onephase rebuild must NOT invalidate feature_code_key"
        FT._CODE_SHA256["tnf_rs_sha256"] = "f" * 64
        k3 = FT.feature_code_key()
        assert k3["key"] != k1["key"], "tnf.rs edit MUST invalidate feature_code_key"
    finally:
        REG.resolve_asset, RB.lib_sha256 = saved[0], saved[1]
        FT._CODE_SHA256.clear()
        FT._CODE_SHA256.update(saved[2])


def test_cache_lru_cap_env_and_eviction():
    """Audit #15: automatic in-code LRU cache cap (default 60 GiB, env BM_ONEPHASE_CACHE_MAX_GB) evicts oldest
    *.npz entries, preserves recently hit and protected entries, skips *.tmp*.npz and devtruth/."""
    import os
    from . import graph as GR
    old_env = os.environ.get(GR.CACHE_MAX_GB_ENV)
    try:
        os.environ.pop(GR.CACHE_MAX_GB_ENV, None)
        assert GR.cache_max_bytes() == int(60.0 * (1024 ** 3))
        os.environ[GR.CACHE_MAX_GB_ENV] = "12.5"
        assert GR.cache_max_bytes() == int(12.5 * (1024 ** 3))
        os.environ[GR.CACHE_MAX_GB_ENV] = "0"
        assert GR.cache_max_bytes() == 0

        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "cache"
            (root / "tierA").mkdir(parents=True)
            (root / "devtruth").mkdir(parents=True)
            f_old = root / "tierA" / "old.npz"
            f_hit = root / "tierA" / "hit.npz"
            f_mid = root / "mid.npz"
            f_new = root / "new.npz"
            f_tmp = root / "inflight.tmp123.npz"
            f_dt = root / "devtruth" / "tiny.npz"
            for p in (f_old, f_hit, f_mid, f_new, f_tmp, f_dt):
                p.write_bytes(b"x" * 1000)
            # Assign deterministic mtimes: f_hit oldest initially, then f_old, f_mid, f_new
            os.utime(f_hit, (1000, 1000))
            os.utime(f_old, (2000, 2000))
            os.utime(f_mid, (3000, 3000))
            os.utime(f_new, (4000, 4000))
            # Touch f_hit -> now newest, so f_old and f_mid should be evicted before f_hit
            GR.touch_cache_entry(f_hit)
            # Total non-tmp non-devtruth = 4000 bytes; cap at 2500 -> evict 2 oldest (f_old, f_mid)
            res = GR.enforce_cache_cap(cache_root=root, max_bytes=2500, protect=(f_new,))
            assert len(res["evicted"]) == 2 and res["freed_bytes"] == 2000
            assert not f_old.exists() and not f_mid.exists()
            assert f_hit.exists() and f_new.exists()
            assert f_tmp.exists() and f_dt.exists(), "in-flight tmp and devtruth must never be evicted"
            # Protected file survives even if cap < file size
            res2 = GR.enforce_cache_cap(cache_root=root, max_bytes=500, protect=(f_new,))
            assert f_new.exists() and not f_hit.exists() and res2["total_bytes_after"] == 1000
            # Cap <= 0 disables eviction
            f_extra = root / "extra.npz"
            f_extra.write_bytes(b"y" * 2000)
            res3 = GR.enforce_cache_cap(cache_root=root, max_gb=0.0)
            assert res3["skipped"] is True and f_extra.exists()
    finally:
        if old_env is None:
            os.environ.pop(GR.CACHE_MAX_GB_ENV, None)
        else:
            os.environ[GR.CACHE_MAX_GB_ENV] = old_env


def test_v41_f1b_loop_filter_and_f3_tied_strain_gate():
    """v4.1 F1b & F3: (1) F1b ignores low-depth (<2k, <=10% depth) intra-bin error loops in full_groups so single-copy
    unitigs are not turned into false full-graph X-nodes; (2) F3 parks non-diploid S=1 tied 1:1 strain soups at
    bub_arm_frac >= 0.20 & dup >= peel_dup while sparing moderate-bubble (<0.20) and diploid bins."""
    from . import replicon_filter as RF
    stp = RF.StrainParams()
    gp = RF.GateParams()
    base_f = {"bp": 3_000_000.0, "n50": 5000.0, "n_ctg": 800, "circ_frac": 0.0, "scg_present": 40.0,
              "scg_comp": 0.60, "scg_dup_frac": 0.064, "scg_extra": 3.8, "euk_sparse": 0.0,
              "bub_arm_frac": 0.28, "tie_1to1": 1.0, "diploid": 0.0}
    assert RF.gate_decision(base_f, 1, gp, stp) == "soup_strain"
    assert RF.gate_decision({**base_f, "diploid": 1.0}, 1, gp, stp) is None
    assert RF.gate_decision({**base_f, "bub_arm_frac": 0.122}, 1, gp, stp) is None
    assert RF.gate_decision(base_f, 2, gp, stp) is None


def test_nonparalog_marker_mask_domain_stratified():
    """Audit #16 Bug #1: 25 Archaea + 3 Bacteria must NOT let 60 low-count bacterial markers drag
    the median down and delete the 26 archaeal markers, while still filtering true paralogs per domain."""
    from opus_onephase import features as F
    # 57 bac-only (0..56), 23 ar-only (57..79), 3 shared (80..82) -> M=83
    M = 83
    is_bac = np.zeros(M, dtype=bool); is_bac[:57] = True; is_bac[80:] = True
    is_ar = np.zeros(M, dtype=bool); is_ar[57:] = True
    names = np.array([f"M{i:02d}" for i in range(M)], dtype="<U16")
    # Build synthetic hits: 3 Bacteria, 25 Archaea, plus 1 bacterial paralog (m=0: 20 hits) and 1 archaeal paralog (m=57: 60 hits)
    su, sm, sw = [], [], []
    uid = 0
    for m in range(M):
        cnt = (3 if m < 57 else (25 if m < 80 else 28))
        if m == 0: cnt = 20     # bacterial paralog (> max(1.8*3, 3+4) = 7)
        if m == 57: cnt = 60    # archaeal paralog (> max(1.8*25, 25+4) = 45)
        for _ in range(cnt):
            su.append(uid); sm.append(m); sw.append(1.0); uid += 1
    # Also mark m=1 as multi-copy on same unitig (multi > 0.15 * tot_m)
    su.append(uid); sm.append(1); sw.append(2.0)
    f = F.Features(tnf=np.zeros((1, 136), np.int64), gc=np.zeros(1, np.float32), acgt=np.ones(1, np.uint32),
                   scg_u=np.array(su, np.int64), scg_m=np.array(sm, np.int64), scg_w=np.array(sw, np.float32),
                   scg_names=names, scg_is_bac=is_bac, scg_is_ar=is_ar, read_len=np.array([150.0], np.float32))
    good, st = F.nonparalog_marker_mask(f)
    assert st["med_bac"] == 3.0 and st["med_ar"] == 25.0, st
    assert not good[0], "bacterial paralog must be filtered"
    assert not good[1], "multi-copy marker must be filtered"
    assert not good[57], "archaeal paralog must be filtered"
    assert good[2:57].all(), "all 55 normal bacterial markers must survive"
    assert good[58:80].all(), "all 22 normal archaeal-only markers must survive (not deleted by bac median!)"
    assert good[80:83].all(), "all 3 shared bac+ar markers (tot=28 <= 1.8*28) must survive"
    # Empty-domain edge case: pure archaeal cohort (0 bacteria)
    su_a, sm_a, sw_a = [], [], []
    for m in range(57, 83):
        for k in range(12):
            su_a.append(k); sm_a.append(m); sw_a.append(1.0)
    f_ar = F.Features(tnf=f.tnf, gc=f.gc, acgt=f.acgt, scg_u=np.array(su_a, np.int64), scg_m=np.array(sm_a, np.int64),
                      scg_w=np.array(sw_a, np.float32), scg_names=names, scg_is_bac=is_bac, scg_is_ar=is_ar, read_len=f.read_len)
    good_ar, st_ar = F.nonparalog_marker_mask(f_ar)
    assert st_ar["med_bac"] == 0.0 and st_ar["med_ar"] == 12.0 and good_ar[57:].all()
    # feature_code_key includes lib_rs_sha256
    ck = F.feature_code_key()["components"]
    assert "lib_rs_sha256" in ck and len(ck["lib_rs_sha256"]) == 64


def test_rust_bridge_stale_dylib_guard():
    """purity-s1: rust_bridge._check_dylib_freshness uses pure content SHA-256 across all src/*.rs
    (immune to checkout/cp mtimes) and fails closed on any mismatch unless BM_ONEPHASE_ALLOW_STALE=1."""
    import os
    from opus_onephase import rust_bridge as RB
    lp = RB.lib_path()
    assert lp is not None and RB.has_rust_backend()
    assert len(RB.lib_all_rs_sha256()) == 64
    RB._check_dylib_freshness(lp, RB.lib_tnf_rs_sha256(), RB.lib_lib_rs_sha256(), RB.lib_all_rs_sha256())
    old_env = os.environ.pop("BM_ONEPHASE_ALLOW_STALE", None)
    try:
        for bad_args in [
            ("0" * 64, RB.lib_lib_rs_sha256(), RB.lib_all_rs_sha256()),
            (RB.lib_tnf_rs_sha256(), "0" * 64, RB.lib_all_rs_sha256()),
            (RB.lib_tnf_rs_sha256(), RB.lib_lib_rs_sha256(), "0" * 64),
        ]:
            try:
                RB._check_dylib_freshness(lp, *bad_args)
                raise AssertionError(f"expected RuntimeError on stale SHA {bad_args}")
            except RuntimeError as exc:
                assert "stale libbm_onephase" in str(exc)
        os.environ["BM_ONEPHASE_ALLOW_STALE"] = "1"
        RB._check_dylib_freshness(lp, "0" * 64, "0" * 64, "0" * 64)
    finally:
        if old_env is None:
            os.environ.pop("BM_ONEPHASE_ALLOW_STALE", None)
        else:
            os.environ["BM_ONEPHASE_ALLOW_STALE"] = old_env


def test_prune_s1_sub1k_debris():
    """purity-s1: post-gate S=1 sub-1kb pruning drops isolated / unbridged dead-end tips / discordant-depth
    single-unitig <1kb scraps, spares GFA-interior & PE-bridged terminal contigs & circles, records pruned
    contigs in pruned_out for mass_ledger conservation, and is a no-op for S >= 2."""
    from types import SimpleNamespace
    from opus_onephase.readout import prune_s1_sub1k_debris
    g1 = SimpleNamespace(
        n=7, S=1,
        # 0-2-1 (u2 deg=2 interior); 0-4 (u4 deg=1 unbridged tip); 0-6 (u6 deg=1 PE-bridged terminal)
        gfa_a=np.array([1, 5, 1, 1], np.int64), gfa_b=np.array([4, 2, 8, 12], np.int64),
        # PE links: 0-5 (discordant depth) and 1-6 (bridges terminal u6!)
        pe_a=np.array([1, 2], np.int64), pe_b=np.array([10, 12], np.int64),
        depth=np.array([[10.0], [10.0], [10.0], [10.0], [10.0], [1.0], [10.0]], np.float64),
    )
    cs = [
        ([(0, True)], False, "A" * 2000),
        ([(1, True)], False, "C" * 2000),
        ([(2, True)], False, "G" * 400),     # interior GFA deg=2 -> KEEP
        ([(3, True)], False, "T" * 400),     # isolated -> DROP
        ([(4, True)], False, "A" * 400),     # unbridged dead-end GFA tip (deg=1, no PE) -> DROP
        ([(5, True)], False, "C" * 400),     # discordant low-depth (1x < 3.5x) -> DROP
        ([(6, True)], False, "G" * 400),     # PE-bridged terminal (deg=1, has_pe_in=True) -> KEEP!
        ([(3, True)], True, "T" * 400),      # circular -> KEEP
    ]
    c_by_bin = {"b0": list(cs)}
    pruned_out = {}
    st = prune_s1_sub1k_debris(g1, c_by_bin, {"b0": None}, pruned_out=pruned_out)
    assert st["n_pruned"] == 3 and st["n_isolated"] == 1 and st["n_deadend_tip"] == 1 and st["n_discordant_depth"] == 1
    assert len(c_by_bin["b0"]) == 5 and len(pruned_out.get("b0__pruned_sub1k", [])) == 3
    g2 = SimpleNamespace(
        n=7, S=2,
        gfa_a=g1.gfa_a, gfa_b=g1.gfa_b, pe_a=g1.pe_a, pe_b=g1.pe_b,
        depth=np.array([[10.0, 10.0]] * 5 + [[1.0, 1.0], [10.0, 10.0]], np.float64),
    )
    c2 = {"b0": list(cs)}
    st2 = prune_s1_sub1k_debris(g2, c2, {"b0": None})
    assert st2["n_pruned"] == 0 and len(c2["b0"]) == len(cs)
def test_w3_repeat_bubble_guard():
    """W3 repeat_bubble_guard: under "spanned", a 1-SNP divergence bubble between two multi-copy repeat stems
    R1 (>=2x) -> (a0 [~1x] | a1 [~1x]) -> R2 (>=2x) must NOT be collapsed/popped as an allelic bubble, while
    true 1x allelic bubbles (1x -> (0.5x | 0.5x) -> 1x) and high-copy sequencing-error bubbles
    (2.5x -> (2.3x | 0.2x) -> 2.5x) are still popped normally. Verified bit-exact across Python and Rust."""
    rng = np.random.default_rng(103)
    k = 31
    o1, o2, o3, o4 = [_rand_seq_c4(rng, k - 1) for _ in range(4)]
    # 0:A1 (3kb), 1:A2 (3kb), 2:R1 (500bp, 2x), 3:a0 (400bp, 1x), 4:a1 (400bp, 1x), 5:R2 (500bp, 2x),
    # 6:B1 (3kb), 7:B2 (3kb)
    seqs = [
        _rand_seq_c4(rng, 3000) + o1, _rand_seq_c4(rng, 3000) + o1,
        o1 + _rand_seq_c4(rng, 500) + o2,
        o2 + _rand_seq_c4(rng, 400) + o3, o2 + _rand_seq_c4(rng, 400) + o3,
        o3 + _rand_seq_c4(rng, 500) + o4,
        o4 + _rand_seq_c4(rng, 3000), o4 + _rand_seq_c4(rng, 3000),
    ]
    edges = [(1, 4), (3, 4), (5, 6), (5, 8), (7, 10), (9, 10), (11, 12), (11, 14)]
    depth = np.array([[20.0], [20.0], [40.0], [20.0], [20.0], [40.0], [20.0], [20.0]], np.float32)
    g = _make_graph(seqs, k=k, gfa_edges=edges, depth=depth, pe_edges=[])
    # A2 (1) and B2 (7) sit outside b0: in-bin chain is A1(0)->R1(2)->(a0(3)|a1(4))->R2(5)->B1(6)
    mem = {"b0": (np.array([0, 2, 3, 4, 5, 6], dtype=np.int64), np.array([1, 2, 1, 1, 2, 1], np.int64))}

    def has_repeat_pop(ws):
        return any(0 in [u for u, _ in w] and 6 in [u for u, _ in w] for w in ws)

    # Without guard: R1 -> (a0|a1) -> R2 is collapsed into 1 exit group and popped without spanning PE!
    ws_off = WK.trace_walks(g, mem, backend="python", join_policy="spanned", xnode_span=True,
                            repeat_bubble_guard=False)["b0"]
    assert has_repeat_pop(ws_off), ws_off
    # With guard: R1's right end has 2 exit groups -> unspanned repeat crossing stops before crossing R1->a->R2!
    for be in ("python", "rust"):
        tr = WK.WalkTracer(g, backend=be)
        ws_on = WK.trace_walks(g, mem, tracer=tr, backend=be, join_policy="spanned", xnode_span=True,
                               repeat_bubble_guard=True)["b0"]
        assert not has_repeat_pop(ws_on), (be, ws_on)
        if be == "python":
            ws_py, st_py = ws_on, dict(tr.stats)
        else:
            assert ws_on == ws_py and dict(tr.stats) == st_py, (ws_on, ws_py, dict(tr.stats), st_py)

    # Case 2: High-copy sequencing-error bubble (2.5x -> 2.3x | 0.2x -> 2.5x): min(d0,d1) < 0.6*lam -> still popped!
    d_err = np.array([[20.0], [20.0], [50.0], [46.0], [4.0], [50.0], [20.0], [20.0]], np.float32)
    g_err = _make_graph(seqs, k=k, gfa_edges=edges, depth=d_err, pe_edges=[])
    # Single-copy entry flank 0 -> R1 -> (46x | 4x) -> R2 -> 6 (no A2/B2 in bin, R1 & R2 are 2.5x oriC)
    mem_err = {"b0": (np.array([0, 2, 3, 4, 5, 6], np.int64), np.array([1, 1, 1, 1, 1, 1], np.int64))}
    for be in ("python", "rust"):
        tr = WK.WalkTracer(g_err, backend=be)
        ws_e = WK.trace_walks(g_err, mem_err, tracer=tr, backend=be, join_policy="spanned", xnode_span=True,
                              repeat_bubble_guard=True)["b0"]
        assert has_repeat_pop(ws_e), (be, ws_e)




def test_v43_replicon_filter_guards():
    """v4.3: verify depth_sys_sd ripple floor and prokaryotic SCG density guard on eukaryotic splits."""
    from types import SimpleNamespace
    from scipy.sparse import csr_matrix
    from . import replicon_filter as RF
    sp = RF.SplitParams()
    assert sp.depth_sys_sd == 0.08
    # 12 BAC markers, 0 AR markers; 2 nodes carrying strictly complementary markers (6 on node 0, 6 on node 1)
    n_mk = 12
    mk_bac = np.ones(n_mk, dtype=bool)
    mk_ar = np.zeros(n_mk, dtype=bool)
    rows = np.array([0]*6 + [1]*6, dtype=np.int64)
    cols = np.arange(n_mk, dtype=np.int64)
    vals = np.ones(n_mk, dtype=np.float64)
    mat = csr_matrix((vals, (rows, cols)), shape=(2, n_mk))
    nodes = np.array([0, 1], dtype=np.int64)
    cp = np.array([1.0, 1.0], dtype=np.float64)
    lab = np.array([0, 1], dtype=np.int64)
    # 1. Sparse eukaryotic cross-hits: 12 markers across 20 Mb (0.6/Mb << 6.0/Mb) -> must NOT veto split!
    ctx_euk = SimpleNamespace(Lu=np.array([10_000_000, 10_000_000], dtype=np.float64),
                              mk_bac=mk_bac, mk_ar=mk_ar, mk_u=rows, mk_csr=mat)
    assert RF._split_complementary_scg(ctx_euk, nodes, cp, lab) is False, "sparse euk hits must not block split"
    # 2. Prokaryotic density: 12 markers across 0.4 Mb (30/Mb >= 6.0/Mb) -> MUST veto complementary split!
    ctx_prok = SimpleNamespace(Lu=np.array([200_000, 200_000], dtype=np.float64),
                               mk_bac=mk_bac, mk_ar=mk_ar, mk_u=rows, mk_csr=mat)
    assert RF._split_complementary_scg(ctx_prok, nodes, cp, lab) is True, "prok complementary SCG split must be vetoed"

if __name__ == "__main__":
    e2e = "--e2e" in sys.argv
    tests = [
        test_v43_replicon_filter_guards,
        test_ast_firewall_and_guardrails,
        test_graph_end_adjacency_symmetry,
        test_phase_exact_marginal_block_em,
        test_walks_circle_bubble_tips_and_readout,
        test_walks_v2_superbubble_indel_tip_repeat_and_readout_gate,
        test_uemb_load,
        test_phase_starved_sister_siblings,
        test_allele_trajectory_calls,
        test_scan_reads_allele_patch_spell,
        test_scan_reads_competitive_placement,
        test_replicon_filter_orf_scan_both_strands,
        test_replicon_filter_split_rescue_and_null,
        test_replicon_filter_gate_rules, test_nonparalog_marker_mask_domain_stratified,
        test_c4_bridges_flow_prune_joins_and_circle,
        test_c11_anchored_join_policy,
        test_allele_read_locator_provenance,
        test_purity_shield_conflict_peel,
        test_wild15_clean4_resolver_and_content_keyed_cache,
        test_git_provenance_repo_dirty,
        test_uemb_alignment_check,
        test_purity_shield_apply_filter_wiring,
        test_feature_cache_v3_code_key_no_legacy_reads,
        test_scan_projection_conserves_copies,
        test_scan_inloop_scg_paths_spans_and_siblings,
        test_emit_walk_bins_join_policy_and_provenance,
        test_c13_s1_strain_peel_and_soup_gate,
        test_c19_spanned_repeat_crossing,
        test_c19_sister_shared_gate,
        test_c28_xnode_span_and_zero_depth_walks,
        test_c28_soup_shattered_gate,
        test_c35_mass_ledger_fates_and_parked_paths,
        test_c38_full_graph_xnode_gate,
        test_c37_weak_pe_links,
        test_c37_junction_yield_calibrated,
        test_c37_small_circle_bins,
        test_feature_code_key_ignores_libbm_onephase_edits,
        test_cache_lru_cap_env_and_eviction,
        test_v41_f1b_loop_filter_and_f3_tied_strain_gate,
        test_rust_bridge_stale_dylib_guard,
        test_prune_s1_sub1k_debris,
        test_w3_repeat_bubble_guard,
    ]
    if e2e:
        tests.append(test_e2e_determinism_cook2024)
    for fn in tests:
        fn()
        print(f"PASS  {fn.__name__}")
    print(f"ALL {len(tests)}/{len(tests)} MODULE TESTS PASSED.")
