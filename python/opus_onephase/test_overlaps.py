"""Unit tests for overlaps.py (open-end overlap bridges) and their use by the readout.

  - exact tip overlap in + and - orientation; accepted / rejected along the overlap-length log-odds
  - ties (two equal partners of one tip, a repeat) are never bridged; a close runner-up overlap (small margin) or a
    flooded repeat class just below the best overlap lowers the log-odds below the bar
  - no overlaps at all (two unrelated unitigs) -> no bridges, no error
  - depth disagreement and low-complexity (STR) overlaps lower the log-odds below the bar
  - Graph.attach_bridges + readout.spell: bridged walks spell the true genome in both directions, incl. a circular
    closure through a bridge; WalkTracer walks through bridges; the unbridged graph keeps the gaps
  - gap-filler recruits: a free unitig bridged into one polymer on BOTH ends is recruited, a one-sided tip is not
  - determinism (bit-identical bridges over repeated runs)
"""
from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np

from . import overlaps as OV
from . import readout as RO
from . import walks as WK
from .test_modules import _make_graph, _rc

K = 119
P = 0.95          # the bar the length / margin geometry below is written for (the default bar is 0.98)


def _rand(n: int, seed: int) -> str:
    return "".join(np.random.default_rng(seed).choice(list("ACGT"), n))


def _genome_graph(ov: int, flip_b: bool = False, seed: int = 7, extra=()):
    """Two unitigs A = G[0:2000], B = G[2000-ov:4000] (exact ov-bp overlap, NO GFA edge) + extras."""
    G = _rand(4000, seed)
    seqs = [G[:2000], _rc(G[2000 - ov:]) if flip_b else G[2000 - ov:]] + list(extra)
    return G, _make_graph(seqs, K, [], np.full((len(seqs), 1), 8.0))


def _bridged(g, **kw):
    a, b, ov, info = OV.find_bridges(g, **{"p_min": P, "verbose": False, **kw})
    g.attach_bridges(a, b, ov)
    return a, b, ov, info


def test_exact_overlap_both_orientations_and_length_odds():
    for ov in (118, 100, 60, 40):
        for flip in (False, True):
            G, g = _genome_graph(ov, flip)
            a, b, o, _ = OV.find_bridges(g, p_min=P, verbose=False)
            assert len(a) == 1, (ov, flip, len(a))
            want_b = 2 * 1 + (1 if flip else 0)    # B entered at its left end (+) or right end (-)
            assert {int(a[0]), int(b[0])} == {2 * 0 + 1, want_b} and int(o[0]) == ov, (ov, flip, a, b, o)
    # the default bar (0.98) is stricter: a lone 40 bp overlap is rejected, a lone 70 bp one accepted
    assert len(OV.find_bridges(_genome_graph(40)[1], verbose=False)[0]) == 0
    assert len(OV.find_bridges(_genome_graph(70)[1], verbose=False)[0]) == 1
    # a short lone overlap (25 bp) is below the bar without PE; the bar is a probability, so p_min moves it
    G, g = _genome_graph(25)
    assert len(OV.find_bridges(g, p_min=P, verbose=False)[0]) == 0
    assert len(OV.find_bridges(g, p_min=0.9, verbose=False)[0]) == 1
    # PE links between the two ends raise the log-odds of the same short overlap above the default bar
    g.pe_a, g.pe_b, g.pe_w = np.array([1], np.int64), np.array([2], np.int64), np.array([[6.0]], np.float32)
    assert len(OV.find_bridges(g, p_min=P, verbose=False)[0]) == 1


def test_c28_pe_floor_on_bridges():
    """c28: with min_pe_subk a sub-k bridge needs pooled PE across it; min_pe_k1 does the same for k-1 overlaps."""
    for ov, kk in ((100, "subk"), (118, "k1")):
        G, g = _genome_graph(ov)
        kw = {"min_pe_subk": 1.0} if kk == "subk" else {"min_pe_k1": 1.0}
        a, _, _, info = OV.find_bridges(g, verbose=False, **kw)
        assert len(a) == 0 and info["n_refused_pe"] == 1, (ov, info)
        # the floor of the other overlap class does not apply
        other = {"min_pe_k1": 1.0} if kk == "subk" else {"min_pe_subk": 1.0}
        assert len(OV.find_bridges(g, verbose=False, **other)[0]) == 1, ov
        # one read pair across the seam lifts the floor
        g.pe_a, g.pe_b, g.pe_w = np.array([1], np.int64), np.array([2], np.int64), np.array([[1.0]], np.float32)
        a, _, _, info = OV.find_bridges(g, verbose=False, **kw)
        assert len(a) == 1 and info["n_refused_pe"] == 0, (ov, info)


def test_spell_through_bridge_both_directions_and_circle():
    for flip in (False, True):
        G, g = _genome_graph(70, flip)
        _bridged(g)
        w = [(0, True), (1, not flip)]
        assert RO.spell(g, w, False) == G
        assert RO.spell(g, [(1, flip), (0, False)], False) == _rc(G)
        assert RO.split_walk(RO.Adjacency(g), w) == [w]
    # circular closure through an exact bridge: unitig = whole circle + 50 bp self overlap at its two ends
    C = _rand(3000, 5)
    g = _make_graph([C + C[:50]], K, [], np.full((1, 1), 8.0))
    a, b, o, _ = _bridged(g)
    assert len(a) == 1 and {int(a[0]), int(b[0])} == {0, 1} and int(o[0]) == 50
    assert RO.spell(g, [(0, True)], True) == C


def test_repeat_tie_never_bridged():
    # B1 and B2 both start with A's last 70 bases (a repeat): A has two equally long partners
    G = _rand(4000, 3)
    g = _make_graph([G[:2000], G[1930:], G[1930:2000] + _rand(1500, 4)], K, [], np.full((3, 1), 8.0))
    assert len(OV.find_bridges(g, p_min=P, verbose=False)[0]) == 0


def test_depth_and_complexity_lower_the_odds():
    G, g = _genome_graph(80)
    assert len(OV.find_bridges(g, p_min=P, verbose=False)[0]) == 1
    g.y[1, 0] *= 12.0                          # partner at 12x the depth: different replicon / copy number
    assert len(OV.find_bridges(g, p_min=P, verbose=False)[0]) == 0
    # STR overlap: (AT)n tail/head carries ~2 distinct 3-mers in 80 bp
    g = _make_graph([_rand(1500, 21) + "AT" * 40, "AT" * 40 + _rand(1500, 22)], K, [], np.full((2, 1), 8.0))
    assert len(OV.find_bridges(g, p_min=P, verbose=False)[0]) == 0


def test_walk_tracer_and_readout_through_bridges():
    G = _rand(6000, 31)
    U = [G[:2000], G[1940:4000], _rc(G[3900:])]     # overlaps 60 and 100, last unitig reversed
    g = _make_graph(U, K, [], np.full((3, 1), 8.0))
    walks0 = WK.trace_walks(g, {"b0": (np.arange(3), np.ones(3, np.int64))})["b0"]
    assert len(walks0) == 3                     # the unbridged graph keeps 3 contigs (no papering over gaps)
    a, _, _, _ = _bridged(g)
    assert len(a) == 2
    walks = WK.trace_walks(g, {"b0": (np.arange(3), np.ones(3, np.int64))})["b0"]
    assert len(walks) == 1 and len(walks[0]) == 3
    assert RO.spell(g, walks[0], False) in (G, _rc(G))
    with tempfile.TemporaryDirectory() as td:
        man = RO.write_bins(g, {"b0": walks}, Path(td), min_bin_bp=0)
        assert man["bins"]["b0"]["n_contigs"] == 1 and man["bins"]["b0"]["bp"] == 6000


def test_c28_bridge_span_walks_and_joins():
    """c28 F5: under "spanned" a walk step or walk-end join across a sub-k bridge needs end-oriented read pairs
    spanning the seam; with them the bridged genome is one contig again."""
    G = _rand(6000, 31)
    U = [G[:2000], G[1940:4000], _rc(G[3900:])]
    mem = {"b0": (np.arange(3), np.ones(3, np.int64))}
    for pe, n_want in (((), 3), (((1, 2, 3.0), (3, 5, 3.0)), 1)):
        g = _make_graph(U, K, [], np.full((3, 1), 8.0), pe_edges=list(pe))
        _bridged(g)
        tr = WK.WalkTracer(g)
        ws = WK.trace_walks(g, mem, tracer=tr, join_policy="spanned", bridge_span=True)["b0"]
        assert len(ws) == n_want, (pe, ws, dict(tr.stats))
        if n_want == 3:
            assert tr.stats["stop_bridge_unspanned"] >= 1 and tr.stats["join_refused_bridge"] >= 1, dict(tr.stats)
        else:
            assert RO.spell(g, ws[0], False) in (G, _rc(G))
        # without the c28 rule the bridges are walked as before
        assert len(WK.trace_walks(g, mem, join_policy="spanned")["b0"]) == 1
    # W2 bridge_total_links: single-copy bridges with oriented total_links >= min_pe pass even with pe95 == 0
    g_w2 = _make_graph(U, K, [], np.full((3, 1), 8.0), pe_edges=[])
    _bridged(g_w2)
    g_w2.br_tot = np.full(len(g_w2.br_a), 3.0, np.float64)
    for be in ("python", "rust"):
        tr = WK.WalkTracer(g_w2, backend=be)
        ws = WK.trace_walks(g_w2, mem, tracer=tr, backend=be, join_policy="spanned",
                            bridge_span=True, bridge_total_links=True)["b0"]
        assert len(ws) == 1 and RO.spell(g_w2, ws[0], False) in (G, _rc(G)), (be, ws)
    # multi-copy bridge endpoint must NOT bypass span_pe via total_links
    g_mc = _make_graph(U, K, [], np.array([[8.0], [20.0], [8.0]]), pe_edges=[])
    _bridged(g_mc)
    g_mc.br_tot = np.full(len(g_mc.br_a), 5.0, np.float64)
    res_mc = {}
    for be in ("python", "rust"):
        tr_mc = WK.WalkTracer(g_mc, backend=be)
        ws_mc = WK.trace_walks(g_mc, mem, tracer=tr_mc, backend=be, join_policy="spanned",
                               bridge_span=True, bridge_total_links=True)["b0"]
        assert all(len(w) == 1 for w in ws_mc) and tr_mc.stats["stop_bridge_unspanned"] >= 1, (be, ws_mc, dict(tr_mc.stats))
        res_mc[be] = (ws_mc, dict(tr_mc.stats))
    assert res_mc["python"] == res_mc["rust"], res_mc


def test_gap_filler_recruits_two_sided_only():
    G = _rand(7000, 51)
    U = [G[:2000], G[1940:4000], G[3900:6000], _rand(800, 52), G[5950:]]
    g = _make_graph(U, K, [], np.full((5, 1), 8.0))
    _bridged(g)
    pa = np.array([0, -1, 0, -1, -1])            # unitig 1 is free and bridged into polymer 0 on both ends;
    pb = np.full(5, -1)                         # unitig 4 is free but bridged on one end only
    rec = OV.gap_filler_recruits(g, pa, pb)
    assert {k: v.tolist() for k, v in rec.items()} == {0: [1]}, rec


def test_bridge_determinism():
    G = _rand(6000, 61)
    U = [G[:2000], G[1940:4000], _rc(G[3900:]), G[1950:2000] + _rand(900, 62)]
    outs = []
    for _ in range(3):
        g = _make_graph(U, K, [], np.full((4, 1), 8.0))
        outs.append(tuple(x.tobytes() for x in OV.find_bridges(g, p_min=P, verbose=False)[:3]))
    assert outs[0] == outs[1] == outs[2]


def test_margin_and_flood_lower_the_odds():
    # A's tail overlaps B's head by 40 bp: accepted alone (margin capped at 64)
    G = _rand(4000, 71)
    A, B = G[:2000], G[1960:]
    g = _make_graph([A, B], K, [], np.full((2, 1), 8.0))
    assert len(OV.find_bridges(g, p_min=P, verbose=False)[0]) == 1
    # a third tip whose head repeats A's last 36 bp: A's runner-up is 4 bp short of its best -> margin 4 -> rejected
    C = A[-36:] + _rand(1500, 72)
    g = _make_graph([A, B, C], K, [], np.full((3, 1), 8.0))
    assert len(OV.find_bridges(g, p_min=P, verbose=False)[0]) == 0
    # A-B 50 bp, plus 8 decoy heads repeating A's last 48 bp: the class floods (> max_mult = 6 partners) and is never
    # enumerated, but it still counts as A's runner-up at 48 bp -> margin 2 -> rejected; without the decoys -> accepted
    B = G[1950:]
    decoys = [A[-48:] + _rand(1200, 80 + i) for i in range(8)]
    g = _make_graph([A, B] + decoys, K, [], np.full((10, 1), 8.0))
    assert len(OV.find_bridges(g, p_min=P, verbose=False)[0]) == 0
    g = _make_graph([A, B], K, [], np.full((2, 1), 8.0))
    assert len(OV.find_bridges(g, p_min=P, verbose=False)[0]) == 1


def test_no_overlaps_no_bridges():
    g = _make_graph([_rand(2000, 91), _rand(2000, 92)], K, [], np.full((2, 1), 8.0))
    a, b, o, info = OV.find_bridges(g, p_min=P, verbose=False)
    assert len(a) == len(b) == len(o) == 0 and info["n_bridges"] == 0
    assert len(OV.gap_filler_recruits(g, np.array([0, -1]), np.full(2, -1))) == 0


if __name__ == "__main__":
    tests = [test_exact_overlap_both_orientations_and_length_odds, test_spell_through_bridge_both_directions_and_circle,
             test_repeat_tie_never_bridged, test_depth_and_complexity_lower_the_odds,
             test_walk_tracer_and_readout_through_bridges, test_gap_filler_recruits_two_sided_only,
             test_bridge_determinism, test_margin_and_flood_lower_the_odds, test_no_overlaps_no_bridges,
             test_c28_pe_floor_on_bridges, test_c28_bridge_span_walks_and_joins]
    for fn in tests:
        fn()
        print(f"PASS  {fn.__name__}")
    print(f"ALL {len(tests)}/{len(tests)} OVERLAP TESTS PASSED.")
