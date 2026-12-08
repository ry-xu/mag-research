"""Open-end overlap bridges: the junctions a k=119 de Bruijn graph lost, scored by one continuous log-odds.

Where a junction (k)-mer fell below the solid-count threshold, the graph has two dead ends whose oriented
sequences still overlap exactly by l < k bp.  Every pair of GFA dead ends (x, y) whose tail(x) and head(y) share
an exact suffix/prefix overlap of l in [l_min, k-1] bp is enumerated (rolling hash per length, verified base by
base); each tip keeps its longest partner, and a pair is a candidate iff it is mutual and untied.

The candidate's log-odds of being a true junction is linear in label-free evidence:

    s = w0 + w1 l/(k-1) + w2 [l = k-1] + w3 ln(1 + PE end-pair links) + w4 z^2 + w5 max(0, 0.6 - c)
          + w6 ln(1 + margin)            (WEIGHTS: w4 = -0.078 and w5 = -5.409 are negative)

  * l: false overlaps are homologs (strains, repeat copies at ~97% identity), not random sequence, so the evidence
    per overlapping base is ~w1/(k-1) = 0.03 nats ((1-d)^l with d ~ 3%), not ln 4 = 1.39 (c14 audit);
    l = k-1 means only the edge k-mer was lost.
  * c: distinct 3-mers / min(l-2, 64) inside the overlap -- STR / homopolymer overlaps carry little information.
  * z: RMS over samples of the log touch-depth difference of the two sides (shot noise + 0.2 sd per side).
  * margin: l minus the next-longest overlap (or flooded repeat class) of either tip.
The weights are one logistic regression on the window + component truth audit of the three DEV read tiers
(tiny_4s, xk_micro_S1, xk_micro_S4).  Leave-one-tier-out fits move single weights (length 1.75-4.30, depth -0.004 to
-0.53) while the held-out tier's accepted count and precision stay close to the pooled fit's, so the weights are one
calibrated scorer, not physical constants.  A bridge is accepted iff sigma(s) >= p_min (engine.Params.bridge_p_min
0.98: the truth-audited precision of the c4 + c1 bridges this replaced) AND it has at least min_pe_subk pooled PE
links when l < k-1 (min_pe_k1 when l = k-1).  The PE floor is a hard veto, not a weight (c28): the fit learned on
xk_micro strains that a 100-118 bp overlap alone clears the bar, but strain-dense wild cohorts carry many more
near-identical homolog tips, and with no read pair across them v4.0 accepted 2.2x the bridges of v3.3 on wild15
(okinawa_vent 300 -> 65,727) and 82x the end-of-solve bridge merges (c21).  Bridges are stored in the GFA end
convention (graph.py) with their overlap, so the engine's final V-cycle, the walk tracer and the spliced readout all
use the same topology.
"""
from __future__ import annotations

import time
from typing import Dict, List, Optional, Tuple

import numpy as np

from .graph import Graph
from . import rust_bridge as _rb

_CODE = np.full(256, 4, np.uint8)
for _i, _c in enumerate(b"ACGT"):
    _CODE[_c] = _i
    _CODE[_c + 32] = _i
_MUL = np.uint64(0x9E3779B97F4A7C15)
_LENSALT = np.uint64(0xD6E8FEB86659FD93)

# c14 pooled logistic fit (bias, l/(k-1), [l = k-1], ln(1+pe), z^2, low complexity, ln(1+margin))
WEIGHTS = (0.942, 3.516, 0.811, 0.517, -0.078, -5.409, 0.285)


def open_ends(g: Graph) -> np.ndarray:
    """Ends with no GFA neighbour (sorted int64)."""
    ptr, _ = g.end_adjacency(include_bridges=False)
    return np.flatnonzero(np.diff(ptr) == 0).astype(np.int64)


def tip_codes(g: Graph, ends: np.ndarray, K: int) -> np.ndarray:
    """uint8[m, K] 2-bit codes (4 = non-ACGT) of the last K bases read when leaving through each end."""
    u = ends >> 1
    right = (ends & 1) == 1
    L = g.length[u].astype(np.int64)
    if len(u) and int(L.min()) < K:
        raise ValueError("tip_codes: unitig shorter than K (a k-mer graph has none)")
    start = np.where(right, g.seq_off[u] + L - K, g.seq_off[u])
    raw = _CODE[g.seq_buf[start[:, None] + np.arange(K)[None, :]]]
    rc = np.where(raw < 4, 3 - raw, 4)[:, ::-1]
    return np.where(right[:, None], raw, rc).astype(np.uint8)


def complexity(codes: np.ndarray) -> float:
    c = codes[codes < 4]
    if len(c) < 3:
        return 0.0
    tri = c[:-2].astype(np.int64) * 16 + c[1:-1] * 4 + c[2:]
    return len(np.unique(tri)) / float(min(len(c) - 2, 64))


def tip_overlaps(g: Graph, ends: np.ndarray, l_min: int, K: int, max_mult: int,
                 backend: Optional[str] = None):
    """Every exact overlap l in [l_min, K] between distinct tips, longest per ordered pair (both orders present):
    (x, y, l) as indices into ends, flood[x] = longest l at which x's (hash, l) class had > max_mult partners
    (never enumerated), and the tip codes T."""
    if _rb.use_rust(backend):
        return _rb.rust_find_tip_overlaps(g, ends, l_min, K, max_mult)
    m = len(ends)
    T = tip_codes(g, ends, K)                       # out(x)[-K:]
    R = np.where(T < 4, 3 - T, 4)[:, ::-1]          # rc(out(x)[-K:]) = what entering through x reads first
    flood = np.zeros(m, np.int32)
    hs = np.zeros(m, np.uint64)
    hp = np.zeros(m, np.uint64)
    powk = np.uint64(1)
    bad_s = np.zeros(m, bool)
    bad_p = np.zeros(m, bool)
    xs_, ys_, ls_ = [], [], []
    with np.errstate(over="ignore"):
        for ov in range(1, K + 1):
            hs = hs + (T[:, K - ov].astype(np.uint64) + np.uint64(1)) * powk
            hp = hp * _MUL + (R[:, ov - 1].astype(np.uint64) + np.uint64(1))
            powk = powk * _MUL
            bad_s |= T[:, K - ov] >= 4
            bad_p |= R[:, ov - 1] >= 4
            if ov < l_min:
                continue
            salt = np.uint64(ov) * _LENSALT
            okp = np.flatnonzero(~bad_p)
            o = okp[np.argsort(hp[okp] ^ salt, kind="stable")]
            kps = hp[o] ^ salt
            oks = np.flatnonzero(~bad_s)
            ks = hs[oks] ^ salt
            lo = np.searchsorted(kps, ks, "left")
            cnt = np.searchsorted(kps, ks, "right") - lo
            hit = cnt > 0
            xs, lo, cnt = oks[hit], lo[hit], cnt[hit]
            fl = cnt > max_mult
            flood[xs[fl]] = ov
            xs, lo, cnt = xs[~fl], lo[~fl], cnt[~fl]
            if len(xs) == 0:
                continue
            rep = np.repeat(np.arange(len(xs)), cnt)
            px = xs[rep]
            py = o[lo[rep] + np.arange(len(rep)) - np.repeat(np.cumsum(cnt) - cnt, cnt)]
            keep = px != py
            xs_.append(px[keep]); ys_.append(py[keep]); ls_.append(np.full(int(keep.sum()), ov, np.int32))
    if not xs_:
        z = np.zeros(0, np.int64)
        return z, z.copy(), np.zeros(0, np.int32), flood, T
    mx, my, ml = np.concatenate(xs_), np.concatenate(ys_), np.concatenate(ls_)
    ok = np.ones(len(mx), bool)
    for ov in np.unique(ml):                         # exact verification (hash collisions)
        s = np.flatnonzero(ml == ov)
        ok[s] = (T[mx[s], K - ov:] == R[my[s], :ov]).all(1)
    mx, my, ml = mx[ok], my[ok], ml[ok]
    o = np.lexsort((-ml, my, mx))
    mx, my, ml = mx[o], my[o], ml[o]
    first = np.r_[True, (mx[1:] != mx[:-1]) | (my[1:] != my[:-1])]
    return mx[first], my[first], ml[first], flood, T


def _pe_end(g: Graph, ex: np.ndarray, ey: np.ndarray) -> np.ndarray:
    """Pooled PE links between end ex[i] and end ey[i] (summed over samples and duplicate rows; 0 if none)."""
    if len(g.pe_a) == 0:
        return np.zeros(len(ex))
    n2 = np.int64(2 * g.n + 1)
    keys, inv = np.unique(np.minimum(g.pe_a, g.pe_b) * n2 + np.maximum(g.pe_a, g.pe_b), return_inverse=True)
    w = np.bincount(inv, weights=g.pe_w.sum(1).astype(np.float64), minlength=len(keys))
    q = np.minimum(ex, ey) * n2 + np.maximum(ex, ey)
    i = np.minimum(np.searchsorted(keys, q), len(keys) - 1)
    return np.where(keys[i] == q, w[i], 0.0)


def _depth_z(g: Graph, u: np.ndarray, v: np.ndarray, sd_extra: float = 0.2) -> np.ndarray:
    y = g.y.astype(np.float64)
    E = np.maximum(g.E.astype(np.float64), 1e-6)
    d = np.log((y[u] + 0.5) / E[u]) - np.log((y[v] + 0.5) / E[v])
    var = 1.0 / (y[u] + 0.5) + 1.0 / (y[v] + 0.5) + 2.0 * sd_extra ** 2
    return np.sqrt((d ** 2 / var).mean(1))


def find_bridges(g: Graph, p_min: float = 0.98, l_min: int = 20, max_mult: int = 6,
                 verbose: bool = True, backend: Optional[str] = None, min_pe_subk: float = 0.0,
                 min_pe_k1: float = 0.0) -> Tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Accepted bridges as undirected end pairs (a < b) with their exact overlap, plus stats: every mutual, untied
    longest overlap whose log-odds s (module docstring, WEIGHTS) clears logit(p_min) and whose pooled end-pair PE
    reaches min_pe_subk (overlap < k-1) or min_pe_k1 (overlap = k-1)."""
    if not 0.0 < p_min < 1.0:
        raise ValueError(f"bridge p_min must be in (0, 1), got {p_min}")
    t0 = time.time()
    ends = open_ends(g)
    K = int(g.k) - 1
    info = {"n_open_ends": int(len(ends)), "p_min": p_min, "l_min": l_min,
            "min_pe_subk": float(min_pe_subk), "min_pe_k1": float(min_pe_k1)}
    z = np.zeros(0, np.int64)
    if len(ends) < 2:
        return z, z.copy(), np.zeros(0, np.int32), info
    rust = _rb.use_rust(backend)
    mx, my, ml, flood, T = tip_overlaps(g, ends, l_min, K, max_mult, backend=backend)
    m = len(ends)
    if len(mx) == 0:
        info.update({"n_overlap_pairs": 0, "n_candidates": 0, "n_bridges": 0, "t_s": round(time.time() - t0, 2)})
        return z, z.copy(), np.zeros(0, np.int32), info
    # per tip: longest and next-longest partner overlap; a flooded class counts as a competitor at its length
    o = np.lexsort((-ml, mx))
    sx, sl = mx[o], ml[o]
    head = np.flatnonzero(np.r_[True, sx[1:] != sx[:-1]])
    best = np.zeros(m, np.int32)
    best[sx[head]] = sl[head]
    nxt = head + 1
    has2 = nxt < len(sx)
    has2[has2] = sx[nxt[has2]] == sx[head[has2]]
    sec = flood.copy()
    sec[sx[head[has2]]] = np.maximum(sec[sx[head[has2]]], sl[nxt[has2]])
    mutual = (mx < my) & (ml == best[mx]) & (ml == best[my]) & (ml > sec[mx]) & (ml > sec[my])
    x, y, l = mx[mutual], my[mutual], ml[mutual].astype(np.int64)
    ex, ey = ends[x], ends[y]
    u, v = ex >> 1, ey >> 1
    if rust:
        cx = _rb.rust_tip_complexities(T, x, l) if len(x) else np.zeros(0)
    else:
        cx = np.array([complexity(T[i, K - j:]) for i, j in zip(x, l)]) if len(x) else np.zeros(0)
    pe = _pe_end(g, ex, ey)
    zz = _depth_z(g, u, v)
    margin = np.minimum(np.where(sec[x] > 0, l - sec[x], 64), np.where(sec[y] > 0, l - sec[y], 64))
    w = WEIGHTS
    s = (w[0] + w[1] * l / K + w[2] * (l == K) + w[3] * np.log1p(pe) + w[4] * zz ** 2
         + w[5] * np.maximum(0.0, 0.6 - cx) + w[6] * np.log1p(np.minimum(margin, 64)))
    ok_s = s >= np.log(p_min / (1.0 - p_min))
    ok = ok_s & (pe >= np.where(l == K, min_pe_k1, min_pe_subk))
    a, b, ov = np.minimum(ex[ok], ey[ok]), np.maximum(ex[ok], ey[ok]), l[ok].astype(np.int32)
    o = np.lexsort((b, a))
    info.update({"n_overlap_pairs": int(len(mx) // 2), "n_candidates": int(mutual.sum()), "n_bridges": int(ok.sum()),
                 "n_bridges_kminus1": int((ov == K).sum()), "n_with_pe": int((pe[ok] > 0).sum()),
                 "n_refused_pe": int((ok_s & ~ok).sum()), "t_s": round(time.time() - t0, 2)})
    if verbose:
        print(f"[overlaps] {g.name}: open_ends={m} pairs={info['n_overlap_pairs']} candidates={info['n_candidates']} "
              f"bridges={info['n_bridges']} (k-1: {info['n_bridges_kminus1']}, pe: {info['n_with_pe']}, "
              f"refused no-PE: {info['n_refused_pe']}) ({info['t_s']}s)", flush=True)
    return a[o], b[o], ov[o], info


def find_bridges_for(g: Graph, P, **kw) -> Tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """find_bridges with the engine.Params bridge settings (run.py, devloop retrace, parity tests: one rule)."""
    return find_bridges(g, p_min=P.bridge_p_min, min_pe_subk=P.bridge_min_pe_subk, min_pe_k1=P.bridge_min_pe_k1, **kw)


def polymer_sets(z1: np.ndarray, z2: np.ndarray, BP: np.ndarray, min_bp: float):
    """(a, b) kept-polymer labels per unitig (-1 = none); a polymer is kept iff its BP >= min_bp."""
    keep = BP >= min_bp
    a = np.where((z1 >= 0) & keep[np.maximum(z1, 0)], z1, -1)
    b = np.where((z2 >= 0) & (z2 != z1) & keep[np.maximum(z2, 0)], z2, -1)
    return a, b


def gap_filler_recruits(g: Graph, pa: np.ndarray, pb: np.ndarray) -> Dict[int, np.ndarray]:
    """Unitigs in no kept polymer, touched by a bridge, whose BOTH ends are topology-linked (GFA or bridge) into the
    same single kept polymer: {polymer label: recruited unitigs}.  One-sided tips are never recruited."""
    if len(g.br_a) == 0:
        return {}
    ptr, nbr = g.end_adjacency()
    bu = set((g.br_a >> 1).tolist()) | set((g.br_b >> 1).tolist())
    out: Dict[int, List[int]] = {}
    for w in np.flatnonzero((pa < 0) & (pb < 0)).tolist():
        if w not in bu:
            continue
        labs = []
        for e in (2 * w, 2 * w + 1):
            ls = set()
            for xe in nbr[ptr[e]:ptr[e + 1]].tolist():
                vv = xe >> 1
                if vv != w:
                    ls.update(int(t) for t in (pa[vv], pb[vv]) if t >= 0)
            labs.append(ls)
        common = labs[0] & labs[1]
        if len(common) == 1:
            out.setdefault(common.pop(), []).append(w)
    return {k: np.asarray(sorted(vs), np.int64) for k, vs in out.items()}
