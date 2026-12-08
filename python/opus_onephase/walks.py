"""PE-guided, copy-budgeted walk tracing through repeats (readout of a polymer's node multiset).

trace_walks(g, members, ...) -> paths[bin] = [[(u, plus), ...], ...]
  members[bin] = (unitig_idx array, copy array[, other polymers' flow array])
  (copy = engine's integer copy of u in this polymer, >=1)

The topology is the GFA plus sub-k overlap bridges (overlaps.py) when attached to the Graph.
Per bin (induced subgraph, each node usable `copy` times):
  * cavity residual copy budget (c4): for short (<15 kb) multi-branch internal nodes, the copy number
    c = argmax N(d_u - other_flow_u; c lam, sigma_res^2) (MAP, peeling other polymers' flow on shared
    unitigs) is used as the budget, so multi-copy in-bin repeats can be threaded whenever PE
    support is unambiguous and shared stems are never threaded twice (legacy: round(depth / median));
  * cavity flow pruning (c4): short candidates whose depth is << the best candidate's AND inconsistent with
    the polymer flow (z <= -3) are not continuations (error / fold-back / minor-allele branches); a lone
    such candidate leading nowhere new ends the walk instead of being appended;
  * seeds: unused nodes by decreasing length (unique, long nodes first);
  * extend right (and if not already circular, left via reversed walk) while the current leaving end
    has in-bin neighbours with remaining budget:
      - direct GFA closure back to enter(walk[0]) -> circular closure, stop immediately (never walk off
        a circular replicon into an attached dead-end error tip!);
      - micro-tip stripping FIRST: if >=1 candidate continues onward and others are short dead-end tips
        (< max(350, 2*k) bp with no onward in-bin neighbour), consume the micro-tips and continue;
      - 1 candidate -> take it;
      - simple 1-hop bubble (2 branches re-converging on the same next node) -> take deeper branch,
        consume the alternate allele;
      - 0-node direct-edge indel bubble (e -> ins -> sink AND e -> sink, L[ins] <= 2500 bp, closed) ->
        take ins if depth[ins] >= 0.5 * depth[sink], else skip to sink and consume ins;
      - closed bounded-BFS superbubble (2..4 branches reconverging within <=6 hops and <=2500 bp) ->
        take highest bottleneck-depth path to closest convergence entrance, consume strictly interior
        closed alternate-branch nodes;
      - non-destructive medium dead-end tip bypass: if exactly 1 candidate continues onward and all
        others are strict graph dead-ends (< 1500 bp), continue without consuming the medium tips
        (preserves 100% completeness while preventing dead-end spurs from breaking contigs);
      - otherwise score each candidate v by PE support between v (and v's best in-bin successor, 2-hop
        look-ahead for short repeat copies) and the walk's recent window (last ~insert+read_len bp);
        take the best if support >= min_pe and >= ratio * second-best; else stop (never guess).
  * redundant-branch suppression (c4): short low-flow walks hanging off emitted walks as side branches are
    not emitted (one non-redundant spelling per polymer);
  * walk-end joining (c4): the polymer's scaffold graph is contracted by mutual unique / PE-dominant joins
    (direct, through free or capped out-of-polymer unitigs between >= 5 kb anchors, or through repeats with
    cavity residual for one more copy), incl. circularisation; zero fabricated bases.
  * repeat crossings (join_policy "spanned", c19): a walk inside a repeat (a unitig with >= 2 copies in the budget
    or clearly above one copy of the polymer flow) leaves it towards one of >= 2 in-bin exits, or out of a repeat it
    entered through a merge, only when read pairs SPAN the repeat: orientation-aware PE from the single-copy
    unitigs within one insert before the repeat's exit to the exit (plus its successors when short) reaches min_pe
    and ratio x every other topological exit, used ones included (a bare budget elimination is not evidence; at a
    2-copy repeat whose other pairing was itself spanned, the remaining exit is forced).  Otherwise the contig ends
    at the repeat; walk-end joins that are not anchored need the same spanning support from both seams.  Seeds are
    single-copy unitigs first, so repeats are entered from their flanks; a short (<= 2.5 kb) walk with no single-copy
    unitig (a repeat copy no evidence places) is not emitted.
"""
from __future__ import annotations

import math
from collections import Counter, deque
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from .graph import Graph
from . import rust_bridge as _rb

Walk = List[Tuple[int, bool]]
# WalkTracer.trace(join_policy=...), engine.Params.join_policy; "spanned" also gates walk extension (c19)
JOIN_POLICIES = ("all", "anchored", "two_copy", "spanned")


def _leave(u: int, plus: bool) -> int:
    return 2 * u + 1 if plus else 2 * u


def _enter(u: int, plus: bool) -> int:
    return 2 * u if plus else 2 * u + 1


class WalkTracer:
    def __init__(self, g: Graph, backend: Optional[str] = None):
        self.g = g
        self.backend = backend
        self.ptr, self.nbr = g.end_adjacency()
        _rpb = getattr(g, "_rp_bundle", None)
        if _rpb is not None:
            from .readpath_gc import walk_pe_arrays
            self._walk_pe_a, self._walk_pe_b, self._walk_pe_w = walk_pe_arrays(g, _rpb, min_w=2.0)
            self.rp_triplets = _rpb.triplet_map if len(_rpb.trip_r) > 0 else None
            self._tr_r = _rpb.trip_r
            self._tr_in = _rpb.trip_in
            self._tr_out = _rpb.trip_out
            self._tr_w = _rpb.trip_w
        else:
            self._walk_pe_a = g.pe_a.astype(np.int64)
            self._walk_pe_b = g.pe_b.astype(np.int64)
            self._walk_pe_w = g.pe_w.sum(1).astype(np.float64) if g.pe_w.ndim == 2 else g.pe_w.astype(np.float64)
            self.rp_triplets = None
            self._tr_r = np.zeros(0, np.int64)
            self._tr_in = np.zeros(0, np.int64)
            self._tr_out = np.zeros(0, np.int64)
            self._tr_w = np.zeros(0, np.float64)
        a = self._walk_pe_a // 2
        b = self._walk_pe_b // 2
        w = self._walk_pe_w
        m = a != b
        a, b, w = a[m], b[m], w[m]
        aa = np.concatenate([a, b])
        bb = np.concatenate([b, a])
        ww = np.concatenate([w, w])
        o = np.lexsort((bb, aa))
        aa, bb, ww = aa[o], bb[o], ww[o]
        self.pptr = np.zeros(g.n + 1, np.int64)
        np.add.at(self.pptr, aa + 1, 1)
        self.pptr = np.cumsum(self.pptr)
        self.pnbr, self.pw = bb, ww
        self.depth = g.depth.sum(1)
        # per-unitig depth variance: Poisson shot noise of touch reads (y / E^2) + NB2 overdispersion
        E = np.maximum(g.E.astype(np.float64), 1e-6)
        self.dvar = (g.y.astype(np.float64) / E ** 2).sum(1) + 0.04 * self.depth ** 2
        ins = float(np.median(g.insert_med)) if g.insert_med else 350.0
        rl = float(np.median(g.mean_rl)) if g.mean_rl else 150.0
        self.window_bp = ins + rl
        self.tip_max_bp = max(350, 2 * g.k)
        self.stats = Counter()
        self.join_log = None              # devloop: list to record accepted walk-end joins (None = off)
        self.step_log = None              # devloop: dict {(end, end): Counter(tag)} of every spelled junction
        self._pe_end_keys = None
        # sub-k overlap bridges (overlaps.py) as sorted end-pair keys: a step across one has no GFA edge (c28 F5)
        br_a = getattr(g, "br_a", np.zeros(0, np.int64)).astype(np.int64)
        br_b = getattr(g, "br_b", np.zeros(0, np.int64)).astype(np.int64)
        br_k_raw = np.minimum(br_a, br_b) * (2 * g.n) + np.maximum(br_a, br_b)
        br_ord = np.argsort(br_k_raw, kind="stable")
        self._br_keys = br_k_raw[br_ord]
        br_tot_attr = getattr(g, "br_tot", None)
        if br_tot_attr is not None and len(self._br_keys) > 0:
            self._br_tot = np.asarray(br_tot_attr, np.float64)[br_ord]
        else:
            self._br_tot = np.zeros(len(self._br_keys), np.float64)
            src = getattr(g, "src", None)
            if len(self._br_keys) > 0 and src is not None and (Path(src) / "unitig_links.tsv").is_file():
                la, lb, lw, _, _ = g.link_table()
                if len(la) > 0:
                    lk = la.astype(np.int64) * (2 * g.n) + lb.astype(np.int64)
                    idx = np.searchsorted(lk, self._br_keys)
                    hit = (idx < len(lk)) & (lk[np.minimum(idx, len(lk) - 1)] == self._br_keys)
                    self._br_tot[hit] = lw[idx[hit]]

    def is_bridge(self, x: int, y: int) -> bool:
        """The topology edge between ends x and y is a sub-k overlap bridge (no GFA k-1 overlap)."""
        if len(self._br_keys) == 0:
            return False
        lo, hi = (x, y) if x < y else (y, x)
        k = lo * (2 * self.g.n) + hi
        i = int(np.searchsorted(self._br_keys, k))
        return i < len(self._br_keys) and int(self._br_keys[i]) == k

    def bridge_total_links(self, x: int, y: int) -> float:
        """Oriented max(total_links, pe95_total) across sub-k bridge (x, y) (0.0 if absent)."""
        if len(self._br_keys) == 0:
            return 0.0
        lo, hi = (x, y) if x < y else (y, x)
        k = lo * (2 * self.g.n) + hi
        i = int(np.searchsorted(self._br_keys, k))
        if i < len(self._br_keys) and int(self._br_keys[i]) == k:
            return float(self._br_tot[i])
        return 0.0

    def end_pe(self, x: int, y: int) -> float:
        """Read pairs linking unitig END x to END y (unitig_links end_a/end_b: the two reads point out of x and
        out of y towards each other within the insert size), summed over samples; orientation-aware, unlike
        the node-level pe()."""
        if self._pe_end_keys is None:
            g = self.g
            a, b = self._walk_pe_a, self._walk_pe_b
            w = self._walk_pe_w
            m = (a >> 1) != (b >> 1)
            lo, hi = np.minimum(a[m], b[m]), np.maximum(a[m], b[m])
            key = lo * (2 * g.n) + hi
            o = np.argsort(key, kind="stable")
            self._pe_end_keys, self._pe_end_w = key[o], w[m][o]
        lo, hi = (x, y) if x < y else (y, x)
        k = lo * (2 * self.g.n) + hi
        i = int(np.searchsorted(self._pe_end_keys, k))
        if i < len(self._pe_end_keys) and int(self._pe_end_keys[i]) == k:
            return float(self._pe_end_w[i])
        return 0.0

    def pe(self, v: int) -> Dict[int, float]:
        s, e = self.pptr[v], self.pptr[v + 1]
        return dict(zip(self.pnbr[s:e].tolist(), self.pw[s:e].tolist()))

    def flow_z(self, v: int, lam: float, copies: float = 1.0, sys_sd: float = 0.18) -> float:
        """Cavity z-score of unitig v carrying `copies` x this polymer's flow lam: (d_v - c lam) / sigma_res,
        sigma_res^2 = Var(d_v) + (sys_sd * c * lam)^2 (within-genome systematic depth spread)."""
        d = float(self.depth[v])
        return (d - copies * lam) / math.sqrt(float(self.dvar[v]) + (sys_sd * copies * lam) ** 2 + 1e-9)

    def is_multi(self, v: int, budget: Dict[int, int], lam: float) -> bool:
        """Repeat unitig of a polymer: >= 2 copies in its walk budget, or depth >= 1.5 lam AND z >= 2.5 against
        one copy of the polymer flow (a stem shared with another genome, or a repeat the budget left at 1)."""
        return budget.get(v, 1) >= 2 or (lam > 0 and float(self.depth[v]) >= 1.5 * lam
                                         and self.flow_z(v, lam) >= 2.5)

    def span_pe(self, anchors: List[int], x: int, in_bin, reach: float) -> float:
        """Read pairs spanning a repeat: orientation-aware PE from the anchors' repeat-facing ends to the entering
        end x of an exit, plus the entering ends of the exit's in-bin successors when the exit is shorter than
        one insert (the mate may land beyond it)."""
        if not anchors:
            return 0.0
        far = [x]
        if int(self.g.length[x >> 1]) < reach:
            far += [int(y) for y in self._nbrs(x ^ 1) if in_bin(int(y) >> 1)]
        return sum(self.end_pe(a, y) for a in anchors for y in far)

    def cavity_copies(self, v: int, lam: float, other: float = 0.0, other_var: float = 0.0,
                      cmax: int = 8, sys_sd: float = 0.18) -> Tuple[int, float]:
        """Cavity residual copy number of unitig v in this polymer: mu_res = d_v - sum_{h!=g} c_h lam_h,
        sigma_res^2 = Var(d_v) + Var(other flow); c = argmax_c N(mu_res; c lam, sigma_res^2 + (sys c lam)^2).
        Returns (c_hat, log-likelihood margin of c_hat over the runner-up)."""
        mu = float(self.depth[v]) - other
        var0 = float(self.dvar[v]) + other_var
        ll = []
        for c in range(1, cmax + 1):
            var = var0 + (sys_sd * c * lam) ** 2 + 1e-9
            ll.append(-0.5 * (mu - c * lam) ** 2 / var - 0.5 * math.log(var))
        o = sorted(range(cmax), key=lambda i: -ll[i])
        return o[0] + 1, ll[o[0]] - ll[o[1]]

    def trace(self, nodes: np.ndarray, copies: np.ndarray, min_pe: float = 2.0, ratio: float = 2.0,
              max_steps: int = 200000, *, enable_superbubble: bool = True,
              enable_med_tip: bool = True, enable_repeat_budget: bool = True,
              enable_flow_prune: bool = True, flow_lo: float = 0.25, flow_max_bp: int = 2500,
              flow_zmax: float = -3.0, enable_join: bool = True,
              enable_redundant_drop: bool = True, legacy_tips: bool = False,
              other_flow: Optional[np.ndarray] = None, enable_cavity_cn: bool = True,
              cavity_margin: float = 0.0, join_policy: str = "all", xnode_span: bool = False,
              bridge_span: bool = False, skip_zero_depth: bool = False, xnode_full: int = 0,
              bridge_total_links: bool = False, repeat_bubble_guard: bool = False) -> List[Walk]:
        """xnode_span / bridge_span / skip_zero_depth (c28 F3 / F5 / F6) act under join_policy "spanned" only, so the
        calibration spelling (two_copy) the gate thresholds were fitted on is unchanged.  xnode_full (c38): X-nodes
        by the full graph's degree (foreign and unbinned branches count); 1 = crossed only on spanning read pairs
        that pick an in-bin exit, 2 = evidence only (a crossing is refused when spanning pairs pick a foreign exit,
        otherwise the c19 / c28 rules decide)."""
        g = self.g
        L = g.length
        ptr, nbr = self.ptr, self.nbr
        nodes_i = [int(u) for u in nodes]
        # polymer flow scale lam (median depth of the bin's long unitigs) for cavity flow tests
        long_n = [u for u in nodes_i if int(L[u]) >= 1000]
        ref_n = long_n if len(long_n) >= 3 else nodes_i
        lam = float(np.median(self.depth[ref_n])) if ref_n else 0.0
        self.last_lam = lam
        span = join_policy == "spanned"
        oth = {u: float(o) for u, o in zip(nodes_i, other_flow)} if other_flow is not None else {}
        cps = [int(c) for c in copies]
        # c28 F6: a unitig no read touches in any sample (a lone k-mer node the graph kept) is never walked through:
        # J5 (jin12) was a false junction through one 119 bp zero-depth node.  It leaves the walk budget entirely.
        if span and skip_zero_depth:
            live = [i for i, u in enumerate(nodes_i) if float(self.depth[u]) > 0.0]
            if len(live) < len(nodes_i):
                self.stats["skip_zero_depth"] += len(nodes_i) - len(live)
                nodes_i = [nodes_i[i] for i in live]
                cps = [cps[i] for i in live]
        budget = {u: int(max(1, c)) for u, c in zip(nodes_i, cps)}
        node_set = set(budget)

        # Cavity residual copy budget for internal multi-branch repeats (<15 kb): other polymers' expected
        # flow on shared unitigs (other_flow) is peeled first, so a stem shared with another genome is never
        # threaded twice by this one; MAP copy number (cavity_margin = required log-lik margin over runner-up).
        if enable_repeat_budget and enable_cavity_cn and len(nodes_i) >= 5 and lam > 0.5:
            for u in nodes_i:
                if int(L[u]) >= 15000:
                    continue
                d0 = sum(1 for x in nbr[ptr[2 * u]:ptr[2 * u + 1]] if (int(x) >> 1) in node_set)
                d1 = sum(1 for x in nbr[ptr[2 * u + 1]:ptr[2 * u + 2]] if (int(x) >> 1) in node_set)
                if max(d0, d1) < 2 or min(d0, d1) < 1:
                    continue
                o = oth.get(u, 0.0)
                c_hat, margin = self.cavity_copies(u, lam, other=o, other_var=(0.18 * o) ** 2)
                if c_hat > budget[u] and margin >= cavity_margin:
                    budget[u] = c_hat
                    self.stats["cavity_cn_raised"] += 1
        elif enable_repeat_budget and len(nodes_i) >= 5:
            # legacy depth-ratio budget (v2.7c): round(d / median) for >= 1.65x internal branched nodes
            med_d = lam
            if med_d > 0.5:
                for u in nodes_i:
                    if int(L[u]) >= 15000:
                        continue
                    du = float(self.depth[u])
                    if du >= 1.65 * med_d:
                        d0 = sum(1 for x in nbr[ptr[2 * u]:ptr[2 * u + 1]] if (int(x) >> 1) in node_set)
                        d1 = sum(1 for x in nbr[ptr[2 * u + 1]:ptr[2 * u + 2]] if (int(x) >> 1) in node_set)
                        if max(d0, d1) >= 2 and min(d0, d1) >= 1:
                            est = min(8, int(round(du / med_d)))
                            if est > budget[u]:
                                budget[u] = est

        used = {u: 0 for u in budget}
        events: List[tuple] = []          # (reason, leaving_end, candidate_enter_ends) per walk-end stop
        self.last_events = events
        self.last_used = used
        self.last_budget = budget

        def raw_nbrs(e: int):
            return nbr[ptr[e]:ptr[e + 1]]

        def has_edge(e: int, target_enter: int) -> bool:
            arr = raw_nbrs(e)
            if len(arr) == 0:
                return False
            idx = int(np.searchsorted(arr, target_enter))
            return idx < len(arr) and int(arr[idx]) == target_enter

        def cands(e: int) -> List[int]:
            out = []
            for x in raw_nbrs(e):
                x = int(x)
                v = x >> 1
                if v in budget and used[v] < budget[v]:
                    out.append(x)
            return out

        def onward(x: int) -> List[int]:
            return cands(x ^ 1)

        def is_micro_tip(x: int) -> bool:
            """Short candidate with NO in-bin neighbour on its far side (a true in-bin dead end; an onward
            neighbour that is merely already used by another walk does not make a tip)."""
            v = x >> 1
            if int(L[v]) >= self.tip_max_bp:
                return False
            if legacy_tips:
                return len(onward(x)) == 0
            return not any((int(y) >> 1) in budget for y in raw_nbrs(x ^ 1))

        def is_med_deadend_tip(x: int) -> bool:
            v = x >> 1
            return int(L[v]) < 1500 and len(raw_nbrs(x ^ 1)) == 0

        def is_closed_node(u: int, allowed: set) -> bool:
            for s in (0, 1):
                for nx in raw_nbrs(2 * u + s):
                    nv = int(nx) >> 1
                    if nv in budget and nv not in allowed:
                        return False
            return True

        def support(window: List[int], v: int) -> float:
            pv = self.pe(v)
            return sum(pv.get(u, 0.0) for u in window)

        # ---- repeat crossings (join_policy "spanned") ----
        reach = self.window_bp
        _multi: Dict[int, bool] = {}
        xnodes: set = set()               # c28 F3: in-bin X-nodes (filled below, before any multi() call)

        def multi(v: int) -> bool:
            m = _multi.get(v)
            if m is None:
                m = _multi[v] = self.is_multi(v, budget, lam) or v in xnodes
            return m

        rb_guard = span and repeat_bubble_guard

        def is_repeat_bubble(u_src: int, a0: int, a1: int, sink: int) -> bool:
            """Repeat-internal 1-SNP divergence bubble: R1 (>=2x) -> (a0 [~1x] | a1 [~1x]) -> R2 (>=2x).
            Both arms belong to separate repeat copies; never collapse/pop them as a single-copy allelic bubble."""
            if not rb_guard or lam <= 0:
                return False
            if not (self.is_multi(u_src, budget, lam) and self.is_multi(sink, budget, lam)):
                return False
            d0, d1 = float(self.depth[a0]), float(self.depth[a1])
            return min(d0, d1) >= 0.6 * lam and (d0 + d1) >= 1.65 * lam

        def exit_groups(e: int) -> List[List[int]]:
            """Distinct in-bin continuations of end e whatever their remaining budget: micro-tips, strict medium
            dead ends and low-flow spurs are left out, and the two arms of a 1-hop or indel bubble are one group."""
            T = [int(x) for x in raw_nbrs(e) if (int(x) >> 1) in budget]
            T = [x for x in T if not is_micro_tip(x) and not is_med_deadend_tip(x)]
            if enable_flow_prune and len(T) > 1 and lam > 0:
                dmax = max(float(self.depth[x >> 1]) for x in T)
                T = [x for x in T if not (float(self.depth[x >> 1]) <= flow_lo * dmax
                                          and int(L[x >> 1]) <= flow_max_bp
                                          and self.flow_z(x >> 1, lam) <= flow_zmax)] or T
            if len(T) == 2 and (T[0] >> 1) != (T[1] >> 1):
                o0 = {int(y) >> 1 for y in raw_nbrs(T[0] ^ 1) if (int(y) >> 1) in budget}
                o1 = {int(y) >> 1 for y in raw_nbrs(T[1] ^ 1) if (int(y) >> 1) in budget}
                # a bubble reconverges on a node other than the one being left (A -> R -> B -> R is a repeat loop)
                if ((len(o0) == 1 and o0 == o1 and (e >> 1) not in o0
                     and not is_repeat_bubble(e >> 1, T[0] >> 1, T[1] >> 1, next(iter(o0))))
                        or has_edge(T[0] ^ 1, T[1]) or has_edge(T[1] ^ 1, T[0])):
                    return [T]
            return [[x] for x in T]

        # c28 F3: an X-node (>= 2 distinct in-bin continuations on BOTH ends) is a repeat by topology whatever its
        # depth: 49 of 109 jin12 misjoins sat on one, 39 of them below the 1.5 lam depth trigger (c27).  Under
        # "spanned" it is crossed only on spanning read pairs, never by elimination, and is not an anchor.
        if span and xnode_span:
            for u in nodes_i:
                if len(exit_groups(2 * u)) >= 2 and len(exit_groups(2 * u + 1)) >= 2:
                    xnodes.add(u)
            if xnodes:                    # counters are recorded only when non-zero (= the Rust stats copy)
                self.stats["xnodes"] += len(xnodes)

        # c38 full-graph X-nodes: >= 2 continuation groups on BOTH ends in the whole graph.  c28's in-bin count misses
        # the misjoin case: flanks A (genome 1) and B (genome 2) share repeat R in one polymer while R's other branches
        # (A', B') sit in other bins or none, so in-bin A - R - B is a plain chain.  Only sequencing-error stubs are
        # ignored (strict dead end, < 2k bp, depth <= max(1.5, flow_lo x the X-node's)); a 2-arm bubble whose arms
        # reconverge (or one arm links the other) is one group, so allelic bubbles never make an X-node.
        xfull: set = set()

        def err_stub(x: int, d_ref: float) -> bool:
            v = x >> 1
            if not (int(L[v]) < 2 * g.k and float(self.depth[v]) <= max(1.5, flow_lo * d_ref)):
                return False
            far = raw_nbrs(x ^ 1)
            # dead-end error stub OR low-depth intra-bin error/quasispecies loop returning strictly into this bin
            return len(far) == 0 or all((int(y) >> 1) in budget for y in far)

        def full_groups(e: int) -> List[List[int]]:
            d_e = float(self.depth[e >> 1])
            T = [int(x) for x in raw_nbrs(e) if not err_stub(int(x), d_e)]
            if len(T) == 2 and (T[0] >> 1) != (T[1] >> 1):
                d0, d1 = float(self.depth[T[0] >> 1]), float(self.depth[T[1] >> 1])
                o0 = {int(y) >> 1 for y in raw_nbrs(T[0] ^ 1) if not err_stub(int(y), d0)}
                o1 = {int(y) >> 1 for y in raw_nbrs(T[1] ^ 1) if not err_stub(int(y), d1)}
                if ((len(o0) == 1 and o0 == o1 and (e >> 1) not in o0
                     and not is_repeat_bubble(e >> 1, T[0] >> 1, T[1] >> 1, next(iter(o0))))
                        or has_edge(T[0] ^ 1, T[1]) or has_edge(T[1] ^ 1, T[0])):
                    return [T]
            return [[x] for x in T]

        if span and xnode_full:
            for u in nodes_i:
                if len(full_groups(2 * u)) >= 2 and len(full_groups(2 * u + 1)) >= 2:
                    xfull.add(u)
            if xfull:
                self.stats["xnodes_full"] += len(xfull)
                xnodes |= xfull

        def merge_entered(walk: Walk) -> bool:
            """The repeat the walk is in (its maximal multi-copy tail) was entered from a single-copy flank through
            a merge (>= 2 in-bin predecessor groups of the tail's first unitig).  A walk seeded inside the repeat
            has no flank to misjoin: leaving through a lone exit only places the repeat before it."""
            i = len(walk) - 1
            while i >= 0 and multi(walk[i][0]):
                i -= 1
            return 0 <= i < len(walk) - 1 and len(exit_groups(_enter(*walk[i + 1]))) >= 2

        def anchors(walk: Walk) -> List[int]:
            """Repeat-facing ends of the single-copy unitigs within one insert (ins + read) of the walk's exit;
            the repeat's own length counts in the distance, so a repeat longer than the insert has none."""
            out, acc = [], 0
            for wu, pl in reversed(walk):
                if acc >= reach:
                    break
                if not multi(wu):
                    out.append(_leave(wu, pl))
                acc += int(L[wu]) - (g.k - 1)
            return out

        spanned_exit: Dict[int, set] = {}     # leaving end of a repeat -> exits a spanned crossing took from it
        bspan = span and bridge_span

        def bridge_spanned(walk: Walk, e: int, x: int) -> bool:
            """c28 F5: x continues leaving end e over a GFA edge, or over a sub-k bridge that read pairs span from the
            walk's single-copy anchors (>= min_pe), or (when bridge_total_links is enabled) carries >= min_pe oriented
            total_links between two single-copy ends (recovering short-unitig seams dropped by pe95's 75 bp trim)."""
            if not self.is_bridge(e, x):
                return True
            if self.span_pe(anchors(walk), x, lambda v: v in budget, reach) >= min_pe:
                return True
            if (bridge_total_links and not multi(e >> 1) and not multi(x >> 1)
                    and self.bridge_total_links(e, x) >= min_pe):
                return True
            self.stats["stop_bridge_unspanned"] += 1
            events.append(("bridge_unspanned", e, (x,)))
            return False

        def repeat_gate(walk: Walk, e: int, C: List[int]) -> Optional[List[int]]:
            """None: not a repeat crossing (unchanged logic).  Otherwise the candidates the walk may continue to:
            those of the exit group the spanning read pairs pick ([] = stop: unspanned, ambiguous or used).  A
            2-copy repeat whose other pairing was SPANNED by an earlier walk forces this one: its remaining exit
            (budget elimination backed by evidence, unlike a bare elimination)."""
            G = exit_groups(e)
            # c38: leaving a full-graph X-node is always a crossing, scored against ALL its continuation groups (in
            # another bin or none included): the spanning pairs must pick an in-bin group, never by elimination
            def _grp_score(A_ends, grp, in_bin_fn):
                val = sum(self.span_pe(A_ends, x, in_bin_fn, reach) for x in grp)
                if self.rp_triplets is not None:
                    tm = self.rp_triplets.get(e >> 1)
                    if tm is not None:
                        for a_end in A_ends[:2]:
                            for x in grp:
                                tw = tm.get((a_end, x))
                                if tw is not None and tw > val:
                                    val = tw
                return val

            xf = (e >> 1) in xfull
            if xf and xnode_full == 2:
                # evidence-only: a veto when the spanning pairs / exact read-path triplets pick an exit this walk cannot take
                A = anchors(walk)
                GF = full_groups(e)
                sf = sorted(((_grp_score(A, grp, lambda v: True), i)
                             for i, grp in enumerate(GF)), reverse=True)
                f1 = sf[0][0]
                f2 = sf[1][0] if len(sf) > 1 else 0.0
                if f1 >= min_pe and f1 >= ratio * max(f2, 0.5) and not any(x in GF[sf[0][1]] for x in C):
                    self.stats["stop_xnode_foreign"] += 1
                    events.append(("xnode_foreign", e, tuple(C)))
                    return []
                xf = False
            if not xf and len(G) < 2 and not (G and merge_entered(walk) and any(not multi(x >> 1) for x in G[0])):
                return None
            A = anchors(walk)
            GS = full_groups(e) if xf else G
            in_fn = (lambda v: True) if xf else (lambda v: v in budget)
            sc = sorted(((_grp_score(A, grp, in_fn), i) for i, grp in enumerate(GS)), reverse=True)
            s1 = sc[0][0]
            s2 = sc[1][0] if len(sc) > 1 else 0.0
            if s1 >= min_pe and s1 >= ratio * max(s2, 0.5):
                keep = [x for x in C if x in GS[sc[0][1]]]
                if xf:
                    self.stats["xnode_spanned" if keep else "stop_xnode_foreign"] += 1
                else:
                    self.stats["repeat_spanned" if keep else "stop_repeat_used"] += 1
                if not keep:
                    events.append(("xnode_foreign" if xf else "repeat_used", e, tuple(C)))
                else:
                    # the spanned pairing, in both directions: a later walk leaving the repeat by either end sees it
                    spanned_exit.setdefault(e, set()).update(GS[sc[0][1]])
                    i = len(walk) - 1
                    while i >= 0 and multi(walk[i][0]):
                        i -= 1
                    if 0 <= i < len(walk) - 1:
                        spanned_exit.setdefault(_enter(*walk[i + 1]), set()).add(_leave(*walk[i]))
                return keep
            taken = spanned_exit.get(e, set())
            if budget.get(e >> 1, 1) == 2 and len(G) == 2 and taken:
                free = [grp for grp in G if not (set(grp) & taken)]
                contrary = max((sv for sv, i in sc if set(GS[i]) & taken), default=0.0)
                if len(free) == 1 and any(x in free[0] for x in C) and contrary < min_pe:
                    self.stats["repeat_forced"] += 1
                    return [x for x in C if x in free[0]]
            self.stats["stop_xnode_unspanned" if xf else "stop_repeat_unspanned"] += 1
            events.append(("xnode_unspanned" if xf else "repeat_unspanned", e, tuple(C)))
            return []

        def forced_exit(e: int, x: int) -> bool:
            """x is the one exit of 2-copy repeat end e that a spanned crossing left free (walk-end joins: the
            pairing is forced whichever walk reached the repeat first)."""
            taken = spanned_exit.get(e, set())
            if not (taken and budget.get(e >> 1, 1) == 2 and multi(e >> 1)):
                return False
            G = exit_groups(e)
            free = [grp for grp in G if not (set(grp) & taken)]
            return len(G) == 2 and len(free) == 1 and x in free[0]

        def take(walk: Walk, x: int, tag: str) -> None:
            if self.step_log is not None:
                e0 = _leave(*walk[-1])
                self.step_log.setdefault((min(e0, x), max(e0, x)), Counter())[tag] += 1
            v = x >> 1
            used[v] += 1
            walk.append((v, (x & 1) == 0))

        def pop_superbubble(C: List[int], parent_u: int, max_hops: int = 6,
                            max_bp: int = 2500) -> Optional[Tuple[List[int], List[int]]]:
            """Closed bounded-BFS superbubble popping (2..4 branches, <=max_hops, <=max_bp)."""
            if len(C) < 2 or len(C) > 4:
                return None
            branch_paths: List[Dict[int, List[int]]] = []
            for x0 in C:
                v0 = x0 >> 1
                if int(L[v0]) > max_bp:
                    return None
                paths: Dict[int, List[int]] = {}
                q = deque([(x0, [x0], int(L[v0]))])
                vis_u = {v0}
                while q and len(vis_u) <= 24:
                    cur, pth, bp = q.popleft()
                    if len(pth) >= max_hops:
                        continue
                    for nx in raw_nbrs(cur ^ 1):
                        nx = int(nx)
                        nv = nx >> 1
                        if nv not in budget:
                            continue
                        if nx not in paths and nv not in {e >> 1 for e in pth}:
                            paths[nx] = pth
                            if len(pth) + 1 < max_hops and bp + int(L[nv]) <= max_bp and used[nv] < budget[nv]:
                                vis_u.add(nv)
                                q.append((nx, pth + [nx], bp + int(L[nv])))
                branch_paths.append(paths)
            common = set(branch_paths[0].keys())
            for bp_map in branch_paths[1:]:
                common &= set(bp_map.keys())
            common_list = [t for t in common if (t >> 1) in budget and used[t >> 1] < budget[t >> 1]]
            if not common_list:
                return None
            t = min(
                common_list,
                key=lambda tt: (
                    max(len(m[tt]) for m in branch_paths),
                    sum(sum(int(L[e >> 1]) for e in m[tt]) for m in branch_paths),
                    tt,
                ),
            )
            t_u = t >> 1
            cand_paths = [m[t] for m in branch_paths]

            def p_score(pth: List[int]):
                ds = [float(self.depth[e >> 1]) for e in pth]
                ws = [max(1, int(L[e >> 1])) for e in pth]
                return (min(ds), sum(d * w for d, w in zip(ds, ws)) / sum(ws), -len(pth), tuple(-e for e in pth))

            best_i = max(range(len(cand_paths)), key=lambda i: p_score(cand_paths[i]))
            best_pth = cand_paths[best_i]
            best_u = {e >> 1 for e in best_pth}
            lose_u = {
                e >> 1
                for i, pth in enumerate(cand_paths)
                if i != best_i
                for e in pth
                if (e >> 1) not in best_u and (e >> 1) != t_u
            }
            allowed = best_u | lose_u | {t_u, parent_u}
            consume = [u for u in sorted(lose_u) if int(L[u]) <= max_bp and is_closed_node(u, allowed)]
            return best_pth, consume

        def extend(walk: Walk) -> bool:
            """Extends walk rightward in-place. Returns True iff walk closed into a circle."""
            steps = 0
            start_enter = _enter(*walk[0])
            while steps < max_steps:
                steps += 1
                u, plus = walk[-1]
                e = _leave(u, plus)
                # 0) Check circular closure BEFORE candidate selection so error tips cannot hijack a closed circle;
                #    under "spanned" a closure out of a repeat is a crossing like any other (c19)
                pre = None
                if has_edge(e, start_enter):
                    if span and multi(u):
                        pre = repeat_gate(walk, e, cands(e) + [start_enter])
                    if pre is None or start_enter in pre:
                        if bspan and not bridge_spanned(walk, e, start_enter):
                            return False
                        self.stats["stop_circular"] += 1
                        return True
                    if not pre:
                        return False
                C = cands(e)
                if not C:
                    allc = raw_nbrs(e)
                    if len(allc) == 0:
                        why = "deadend_graph"
                    elif any((int(x) >> 1) in budget for x in allc):
                        why = "budget_exhausted"
                    else:
                        why = "no_inbin_nbr"
                    self.stats["stop_" + why] += 1
                    events.append((why, e, ()))
                    return False

                # 1) Strip micro-tips FIRST whenever >=1 non-tip continues onward (strict in-bin dead ends are
                #    consumed: short dead-end spurs are errors / alleles / foreign shards, never emitted)
                if len(C) > 1:
                    non_mt = [x for x in C if not is_micro_tip(x)]
                    if 1 <= len(non_mt) < len(C):
                        for x in C:
                            if x not in non_mt:
                                used[x >> 1] = budget[x >> 1]
                        self.stats["bypass_tip"] += 1
                        C = non_mt

                # 1b) Cavity flow pruning: a short candidate whose depth is both << the best candidate's and
                #     statistically inconsistent with this polymer's flow (z <= flow_zmax) cannot carry the walk
                #     (sequencing-error / fold-back / minor-allele branch); it is left unused (redundant-branch
                #     suppression decides at the end whether it is emitted).
                if enable_flow_prune and len(C) > 1 and lam > 0:
                    dmax = max(float(self.depth[x >> 1]) for x in C)
                    keep = [x for x in C
                            if not (float(self.depth[x >> 1]) <= flow_lo * dmax
                                    and int(L[x >> 1]) <= flow_max_bp
                                    and self.flow_z(x >> 1, lam) <= flow_zmax)]
                    if 1 <= len(keep) < len(C):
                        self.stats["flow_prune"] += len(C) - len(keep)
                        C = keep

                # 1c) Repeat crossing (join_policy "spanned"): leaving a multi-copy unitig towards one of >= 2
                #     in-bin exits, or out of a repeat entered through a merge, needs read pairs spanning the repeat
                #     from single-copy sequence (or the exit a spanned sibling crossing forces); otherwise the contig
                #     ends here (never guess, never eliminate on budget alone)
                gated = False
                if span and multi(u):
                    keep = repeat_gate(walk, e, C) if pre is None else [x for x in C if x in pre]
                    if keep is not None:
                        if not keep:
                            return False
                        C, gated = keep, True

                # 1d) c28 F5: a step across a sub-k bridge (no GFA edge) needs read pairs spanning the seam
                if bspan:
                    keep = [x for x in C if bridge_spanned(walk, e, x)]
                    if not keep:
                        return False
                    C = keep

                if len(C) == 1:
                    x = C[0]
                    v = x >> 1
                    # a lone low-flow candidate that leads nowhere new (in-bin dead end, or folds back into
                    # already-used nodes) is an error / fold-back spur, not this polymer's continuation
                    if (enable_flow_prune and lam > 0 and int(L[v]) <= flow_max_bp
                            and float(self.depth[v]) <= flow_lo * float(self.depth[u])
                            and self.flow_z(v, lam) <= flow_zmax and not onward(x)):
                        self.stats["stop_lowflow_spur"] += 1
                        events.append(("lowflow_spur", e, (x,)))
                        return False
                    take(walk, x, "span" if gated else ("one" if self.step_log is None or len(exit_groups(e)) < 2
                                                         else "elim"))
                    continue

                # 2) Simple 1-hop bubble: 2 branches re-converging on the same next node
                if len(C) == 2:
                    o1, o2 = onward(C[0]), onward(C[1])
                    if (len(o1) == 1 and len(o2) == 1 and (o1[0] >> 1) == (o2[0] >> 1)
                            and (C[0] >> 1) != (C[1] >> 1)
                            and not is_repeat_bubble(u, C[0] >> 1, C[1] >> 1, o1[0] >> 1)):
                        pick = C[0] if self.depth[C[0] >> 1] >= self.depth[C[1] >> 1] else C[1]
                        other = C[1] if pick == C[0] else C[0]
                        used[other >> 1] = budget[other >> 1]
                        self.stats["pop_bubble"] += 1
                        take(walk, pick, "span" if gated else "bubble")
                        continue

                    # 2b) 0-node direct-edge indel bubble: e -> ins -> sink AND e -> sink
                    if enable_superbubble:
                        indel = None
                        if has_edge(C[0] ^ 1, C[1]) and not has_edge(C[1] ^ 1, C[0]):
                            indel = (C[0], C[1])
                        elif has_edge(C[1] ^ 1, C[0]) and not has_edge(C[0] ^ 1, C[1]):
                            indel = (C[1], C[0])
                        if indel is not None:
                            ins_x, sink_x = indel
                            ins_u, sink_u = ins_x >> 1, sink_x >> 1
                            if int(L[ins_u]) <= 2500 and is_closed_node(ins_u, {u, ins_u, sink_u}):
                                if float(self.depth[ins_u]) >= 0.5 * float(self.depth[sink_u]):
                                    pick = ins_x
                                else:
                                    used[ins_u] = budget[ins_u]
                                    pick = sink_x
                                self.stats["pop_indel_bubble"] += 1
                                take(walk, pick, "span" if gated else "indel")
                                continue

                # 3) Closed bounded-BFS superbubble popping (2..6 hops, <=2500 bp)
                if enable_superbubble:
                    sb = pop_superbubble(C, u)
                    if sb is not None:
                        best_pth, consume = sb
                        for cu in consume:
                            used[cu] = budget[cu]
                        for ex_ent in best_pth:
                            v = ex_ent >> 1
                            if used[v] >= budget[v]:
                                break
                            take(walk, ex_ent, "span" if gated else "superbubble")
                        self.stats["pop_superbubble"] += 1
                        continue

                # 4) Non-destructive medium dead-end tip bypass (<1500 bp strict graph dead-end)
                if enable_med_tip:
                    non_med = [x for x in C if not is_med_deadend_tip(x)]
                    if len(non_med) == 1:
                        take(walk, non_med[0], "span" if gated else "medtip")
                        self.stats["bypass_med_tip"] += 1
                        continue

                # 5) PE-window + 2-hop look-ahead at repeats (never guess!)
                window, acc = [], 0
                for (wu, _) in reversed(walk):
                    window.append(wu)
                    acc += int(L[wu])
                    if acc >= self.window_bp + 2 * g.k:
                        break
                sc = []
                for x in C:
                    v = x >> 1
                    s = support(window, v)
                    on = onward(x)
                    if L[v] < self.window_bp and on:
                        s += max(support(window, y >> 1) for y in on)
                    tip = (not on) and L[v] < 500
                    sc.append((0 if tip else 1, s, x))
                sc.sort(reverse=True)
                best, second = sc[0], sc[1]
                if best[0] > second[0] and best[1] >= second[1]:
                    pick = best[2]
                elif best[0] == second[0] and best[1] >= min_pe and best[1] >= ratio * max(second[1], 0.5):
                    pick = best[2]
                else:
                    self.stats[f"stop_ambig_{min(len(C), 4)}"] += 1
                    events.append((f"ambig_{min(len(C), 4)}", e, tuple(C)))
                    return False
                take(walk, pick, "span" if gated else "pe")
            events.append(("max_steps", _leave(*walk[-1]), ()))
            return False

        # "spanned": single-copy seeds first, so every repeat is entered from a flank (a walk seeded inside a
        # repeat has no anchor to span it from)
        order = sorted(budget, key=lambda u: (span and multi(u), -int(L[u]), u))
        walks: List[Walk] = []
        walk_ev: List[Tuple[int, int]] = []
        self.last_walk_events = walk_ev
        for s in order:
            if used[s] > 0:
                continue
            used[s] += 1
            w = [(s, True)]
            e0 = len(events)
            closed = extend(w)
            if not closed:
                rw = [(u, not p) for u, p in reversed(w)]
                extend(rw)
                w = [(u, not p) for u, p in reversed(rw)]
            walks.append(w)
            walk_ev.append((e0, len(events)))
        # "spanned": a short walk without one single-copy unitig is a repeat copy the evidence could not place
        # (shared with other genomes, or a duplicate of one already ending a flank walk): not emitted (c19)
        if span and len(walks) > 1:
            keep = []
            for w in walks:
                us = [u for u, _ in w]
                bp = int(L[us].sum()) - (g.k - 1) * (len(us) - 1)
                if bp <= 2500 and all(multi(u) for u in us) and not self._is_circ(w):
                    self.stats["drop_repeat_copy"] += 1
                    continue
                keep.append(w)
            walks = keep or walks
        # redundant side branches go first so the joiner can never glue an error spur back onto a free end
        if enable_redundant_drop and len(walks) > 1:
            walks = self.drop_redundant(walks, node_set, lam)
        if enable_join and walks and (len(walks) > 1 or not self._is_circ(walks[0])):
            walks = self.join_walks(walks, budget, used, node_set, lam, policy=join_policy,
                                    forced=forced_exit if span else None, xnodes=xnodes, bridge_span=bspan,
                                    bridge_total_links=bspan and bridge_total_links)
        return walks

    # ------------------------------------------------------------------------------------------------
    # Walk-end joining (one scaffold-graph contraction per polymer, zero fabricated bases)
    # ------------------------------------------------------------------------------------------------
    def _nbrs(self, e: int):
        return self.nbr[self.ptr[e]:self.ptr[e + 1]]

    def _adj(self, e: int, x: int) -> bool:
        arr = self._nbrs(e)
        i = int(np.searchsorted(arr, x))
        return i < len(arr) and int(arr[i]) == x

    def _is_circ(self, w: Walk) -> bool:
        return self._adj(_leave(*w[-1]), _enter(*w[0]))

    def _window(self, w: Walk, from_right: bool) -> List[int]:
        out, acc = [], 0
        seq = reversed(w) if from_right else iter(w)
        for u, _ in seq:
            out.append(u)
            acc += int(self.g.length[u])
            if acc >= self.window_bp + 2 * self.g.k:
                break
        return out

    def join_walks(self, walks: List[Walk], budget: Dict[int, int], used: Dict[int, int], node_set: set,
                   lam: float, max_hops: int = 8, max_bp: int = 3000, max_visit: int = 400,
                   min_pe: float = 2.0, ratio: float = 2.0, path_flow: float = 0.3,
                   hub_max: float = 3.0, anchor_bp: int = 5000, max_foreign_bp: int = 1500,
                   policy: str = "all", forced=None, xnodes: Optional[set] = None,
                   bridge_span: bool = False, bridge_total_links: bool = False) -> List[Walk]:
        """Contract the polymer's scaffold graph: every non-circular walk contributes two outward ends;
        an end may be joined to another walk end (or its own walk's other end -> circle) through
          (i)   a direct topology edge (GFA k-1 overlap or sub-k bridge),
          (ii)  a short path (<= max_hops nodes, <= max_bp) of FREE unitigs: unplaced in-bin nodes, or
                out-of-polymer nodes (shared rRNA stems / IS copies / packaging termini) that carry >= path_flow
                of the flanks' flow but are not multi-genome hubs (depth <= hub_max x lam), at most
                max_foreign_bp of them, and only between two anchor walks >= anchor_bp (a contamination shard
                can never recruit foreign sequence into the polymer), or
          (iii) an in-bin repeat whose cavity residual d_v - used_v * lam still supports one more copy.
        A join is accepted iff it is mutual: the end's unique target (or its PE-dominant target: window
        PE support >= min_pe and >= ratio x runner-up) names the end back.  Never guesses.
        A "unique" target among the still-open walk ends at a branching end is elimination, not evidence: on the
        xk_micro_S1 truth audit (c11 REPORT) those joins were ~76% correct and added 94 of the 430 intra-genome
        jumps; end-aware or single-copy-anchored PE support did not separate them (the walk ends sit in repeats
        longer than the insert).  c11 policies:
          "anchored" : only a circularisation of one walk, a route that is an unbranched chain (every end on it,
                       incl. both outward ends, has exactly one topology neighbour), or a route through
                       out-of-polymer unitigs between two anchor walks (ii) -- the classes that were 98-100%;
          "two_copy" : "anchored" plus elimination joins whose seam unitigs (both walk ends and the route) all
                       carry < 2.5 lam (MAP copy <= 2: once one pairing through a 2-copy repeat is fixed the
                       other is forced; at >= 3 copies elimination leaves >= 2 pairings -- 67% on the audit);
          "all"      : every mutual join (c4 / v3.0);
          "spanned"  : "anchored" plus joins whose seam read pairs SPAN it (c19): orientation-aware PE between the
                       single-copy unitigs within one insert of each seam (repeat lengths count in the distance;
                       routes >= one insert cannot be spanned) >= min_pe and >= ratio x every competitor of either
                       end (its other targets and other first hops), or a direct join out of a 2-copy repeat end
                       whose other exit a spanned crossing took (forced(e, f), from trace).  Targets are chosen by
                       that support when it is decisive, else as before.
        xnodes (c28 F3, from trace): in-bin X-nodes, repeats by topology (never seam anchors).  bridge_span (c28 F5):
        a join with a sub-k bridge hop (no GFA edge) needs that two-sided spanning support whatever its class (10 of
        44 MBARC misjoins were such seams)."""
        if policy not in JOIN_POLICIES:
            raise ValueError(f"unknown join policy {policy!r} (all | anchored | two_copy | spanned)")
        g = self.g
        L = g.length
        placed = Counter()
        for w in walks:
            for u, _ in w:
                placed[u] += 1
        circ = [self._is_circ(w) for w in walks]
        out_end = {}                       # outward end -> (walk index, side 0=left/1=right)
        for i, w in enumerate(walks):
            if circ[i]:
                continue
            out_end[_enter(*w[0])] = (i, 0)
            r = _leave(*w[-1])
            if r in out_end:               # single-node walk whose two ends coincide cannot happen; guard
                continue
            out_end[r] = (i, 1)
        if not out_end:
            return walks
        dep = self.depth
        wlen = [int(L[[u for u, _ in w]].sum()) - (g.k - 1) * (len(w) - 1) for w in walks]

        def free_ok(v: int, flank_d: float) -> bool:
            if v in node_set:
                if placed[v] == 0:
                    return True
                # (iii) repeat with residual flow for one more copy
                if int(L[v]) >= 15000 or lam <= 0:
                    return False
                res = float(dep[v]) - placed[v] * lam
                return res >= 0.5 * lam and self.flow_z(v, lam, copies=placed[v] + 1) >= -2.5
            dv = float(dep[v])
            return dv >= path_flow * flank_d and (lam <= 0 or dv <= hub_max * lam)

        def search(e: int) -> List[Tuple[int, Tuple[int, ...]]]:
            """Targets (outward end f, path of entering ends) reachable from leaving end e."""
            u0 = e >> 1
            flank_d = float(dep[u0])
            found: Dict[int, Tuple[int, ...]] = {}
            q = deque([(e, (), 0)])
            nvis = 0
            seen = set()
            while q and nvis < max_visit:
                cur, path, bp = q.popleft()
                for x in self._nbrs(cur):
                    x = int(x)
                    nvis += 1
                    if x in out_end:
                        if x not in found or len(path) < len(found[x]):
                            found[x] = path
                        continue
                    v = x >> 1
                    if len(path) >= max_hops or (x, len(path)) in seen:
                        continue
                    nbp = bp + max(int(L[v]) - g.k + 1, 1)
                    if nbp > max_bp or any((y >> 1) == v for y in path) or v == u0:
                        continue
                    if not free_ok(v, flank_d):
                        continue
                    seen.add((x, len(path)))
                    q.append((x ^ 1, path + (x,), nbp))
            out = []
            src_long = wlen[out_end[e][0]] >= anchor_bp
            for f, p in sorted(found.items(), key=lambda t: (len(t[1]), t[0])):
                fbp = sum(max(int(L[x >> 1]) - g.k + 1, 1) for x in p if (x >> 1) not in node_set)
                if fbp > 0 and (fbp > max_foreign_bp or not src_long or wlen[out_end[f][0]] < anchor_bp):
                    continue
                out.append((f, p))
            return out

        def pe_support(e: int, f: int, path: Tuple[int, ...]) -> float:
            i, side = out_end[e]
            j, sj = out_end[f]
            wa = self._window(walks[i], from_right=(side == 1))
            wb = set(self._window(walks[j], from_right=(sj == 1))) | {x >> 1 for x in path}
            sc = 0.0
            for a in wa:
                pa = self.pe(a)
                sc += sum(pa.get(b, 0.0) for b in wb)
            return sc

        span = policy == "spanned"
        reach = self.window_bp
        _multi: Dict[int, bool] = {}
        xn = xnodes or set()

        def multi(v: int) -> bool:
            m = _multi.get(v)
            if m is None:
                m = _multi[v] = self.is_multi(v, budget, lam) or v in xn
            return m

        def seam_anchors(i: int, side: int) -> List[int]:
            """Seam-facing ends of walk i's single-copy unitigs within one insert of its outward end `side`."""
            w = walks[i]
            ow = w if side == 1 else [(u, not pl) for u, pl in reversed(w)]
            out, acc = [], 0
            for u, pl in reversed(ow):
                if acc >= reach:
                    break
                if not multi(u):
                    out.append(_leave(u, pl))
                acc += int(L[u]) - (g.k - 1)
            return out

        def span_s(e0: int, f0: int, path: Tuple[int, ...]) -> float:
            """Read pairs spanning the seam e0 -> path -> f0 between single-copy anchors (0 if the route is longer
            than one insert)."""
            if sum(max(int(L[x >> 1]) - g.k + 1, 1) for x in path) >= reach:
                return 0.0
            A, B = seam_anchors(*out_end[e0]), seam_anchors(*out_end[f0])
            return sum(self.end_pe(a, b) for a in A for b in B)

        def span_alt(e0: int, f0: int, first: int) -> float:
            """Best spanning support of e0's competitors: its other walk-end targets and its other first hops."""
            alt = max((span_s(e0, f2, p2) for f2, p2 in targets.get(e0, ()) if f2 != f0), default=0.0)
            A = seam_anchors(*out_end[e0])
            for x in self._nbrs(e0):
                if int(x) != first:
                    alt = max(alt, self.span_pe(A, int(x), lambda v: v in node_set, reach))
            return alt

        def span_ok(e0: int, f0: int, path: Tuple[int, ...]) -> bool:
            s_ = span_s(e0, f0, path)
            alt = max(span_alt(e0, f0, path[0] if path else f0),
                      span_alt(f0, e0, (path[-1] ^ 1) if path else e0))
            return s_ >= min_pe and s_ >= ratio * max(alt, 0.5)

        # an outward end is also the end a join leaves from (right end: forward; left end: the reversed walk)
        choice: Dict[int, Tuple[int, Tuple[int, ...], str]] = {}
        targets: Dict[int, List[Tuple[int, Tuple[int, ...]]]] = {}
        for e in sorted(out_end):
            T = search(e)
            T = [(f, p) for f, p in T if f != e]
            if not T:
                continue
            targets[e] = T
            if len(T) == 1:
                choice[e] = (T[0][0], T[0][1], "unique")
                continue
            if span:
                sc = sorted(((span_s(e, f, p), -len(p), f, p) for f, p in T), reverse=True)
                if sc[0][0] >= min_pe and sc[0][0] >= ratio * max(sc[1][0], 0.5):
                    choice[e] = (sc[0][2], sc[0][3], "span")
                    continue
            sc = sorted(((pe_support(e, f, p), -len(p), f, p) for f, p in T), reverse=True)
            if sc[0][0] >= min_pe and sc[0][0] >= ratio * max(sc[1][0], 0.5):
                choice[e] = (sc[0][2], sc[0][3], "pe")
        joins: Dict[int, Tuple[int, Tuple[int, ...]]] = {}
        extra = Counter()

        def capacity_ok(path: Tuple[int, ...]) -> bool:
            for x in path:
                v = x >> 1
                k_use = placed[v] + extra[v]
                if v in node_set:
                    if k_use < budget.get(v, 1):
                        continue
                    if (int(L[v]) < 15000 and lam > 0 and float(dep[v]) - k_use * lam >= 0.5 * lam
                            and self.flow_z(v, lam, copies=k_use + 1) >= -2.5):
                        continue
                    return False
                if extra[v] > 0:
                    return False
            return True

        def seam_ends(i: int, side: int) -> List[int]:
            """Seam-facing unitig ends of walk i's terminal window at its outward end `side` (1 = right)."""
            w = walks[i]
            ow = w if side == 1 else [(u, not pl) for u, pl in reversed(w)]
            out, acc = [], 0
            for u, pl in reversed(ow):
                out.append(_leave(u, pl))
                acc += int(L[u])
                if acc >= self.window_bp + 2 * g.k:
                    break
            return out

        def seam_ends_u(i: int, side: int) -> List[int]:
            """As seam_ends, but only single-copy unitigs (depth <= 1.5 lam, placed once) within the PE reach
            (window_bp measured from the seam, repeats included in the distance)."""
            w = walks[i]
            ow = w if side == 1 else [(u, not pl) for u, pl in reversed(w)]
            out, acc = [], 0
            for u, pl in reversed(ow):
                if placed[u] <= 1 and (lam <= 0 or float(dep[u]) <= 1.5 * lam):
                    out.append(_leave(u, pl))
                acc += int(L[u]) - (g.k - 1 if acc else 0)
                if acc >= self.window_bp:
                    break
            return out

        def end_support_u(e0: int, f0: int) -> float:
            A = seam_ends_u(*out_end[e0])
            B = seam_ends_u(*out_end[f0])
            return sum(self.end_pe(a, b) for a in A for b in B)

        def end_support(e0: int, f0: int, path: Tuple[int, ...]) -> float:
            """Orientation-aware two-sided PE support of joining outward end e0 to f0 through `path`."""
            A = seam_ends(*out_end[e0])
            B = seam_ends(*out_end[f0])
            sc = sum(self.end_pe(a, b) for a in A for b in B)
            for x in path:
                sc += sum(self.end_pe(a, x) for a in A) + sum(self.end_pe(x ^ 1, b) for b in B)
            return sc

        def first_alt(e0: int, first: int) -> Tuple[float, float]:
            """(support of the chosen first hop, best support of any other first-hop neighbour) from e0's window."""
            A = seam_ends(*out_end[e0])
            ch, alt = 0.0, 0.0
            for x in self._nbrs(e0):
                x = int(x)
                s_ = sum(self.end_pe(a, x) for a in A if (a >> 1) != (x >> 1))
                if x == first:
                    ch = s_
                else:
                    alt = max(alt, s_)
            return ch, alt

        def anchored_ok(e0: int, f0: int, path: Tuple[int, ...]) -> bool:
            if out_end[e0][0] == out_end[f0][0]:
                return True                                   # circularisation of one walk
            if len(self._nbrs(e0)) == 1 and len(self._nbrs(f0)) == 1 and all(
                    len(self._nbrs(x)) == 1 and len(self._nbrs(x ^ 1)) == 1 for x in path):
                return True                                   # unbranched chain
            return any((x >> 1) not in node_set for x in path) and not any(
                (x >> 1) in node_set and placed[x >> 1] > 0 for x in path)   # (ii) anchored out-of-polymer route

        def _depth_ctx(e0: int, first: int) -> Tuple[float, float]:
            """devloop: (depth / lam of e0's own unitig, max depth / lam over first-hop neighbours other than
            the chosen one)."""
            lm = max(lam, 1e-9)
            alt = max((float(dep[int(x) >> 1]) for x in self._nbrs(e0) if int(x) != first), default=0.0)
            return (round(float(dep[e0 >> 1]) / lm, 2), round(alt / lm, 2))

        def _nb_census(e0: int):
            """devloop: first-hop neighbours of a leaving end -> (outward walk ends, free / residual-repeat
            in-bin or capped foreign, blocked in-bin: placed without residual, blocked foreign)."""
            no = nf = nbi = nbf = 0
            fd = float(dep[e0 >> 1])
            for x in self._nbrs(e0):
                x = int(x)
                v = x >> 1
                if x in out_end:
                    no += 1
                elif free_ok(v, fd):
                    nf += 1
                elif v in node_set:
                    nbi += 1
                else:
                    nbf += 1
            return (no, nf, nbi, nbf)

        for e in sorted(choice):
            f, p, how = choice[e]
            if f < e:
                continue
            back = choice.get(f)
            if back is None or back[0] != e or e in joins or f in joins:
                continue
            # both sides found each other; equal-length alternative paths (a bubble inside the gap) may
            # differ between the two BFS directions -> the forward (smaller end id) path is spelled
            if len(back[1]) != len(p):
                continue
            if not capacity_ok(p):
                continue
            anch = policy != "all" and anchored_ok(e, f, p)
            # forced: the pairing a spanned sibling crossing left free, unless this seam's own pairs point elsewhere
            frc = (span and not anch and not p and forced is not None and (forced(e, f) or forced(f, e))
                   and not span_ok(e, f, p) and max(span_alt(e, f, f), span_alt(f, e, e)) < min_pe)
            if policy in ("anchored", "two_copy", "spanned") and not anch and not (
                    policy == "two_copy" and lam > 0
                    and max(float(dep[x >> 1]) for x in (e, f) + tuple(p)) < 2.5 * lam) and not (
                    span and (frc or span_ok(e, f, p))):
                self.stats["join_refused_unanchored"] += 1
                continue
            if bridge_span:
                hops = list(zip([e] + [x ^ 1 for x in p], list(p) + [f]))
                def _br_tot_ok(a_: int, b_: int) -> bool:
                    return (bridge_total_links and not multi(a_ >> 1) and not multi(b_ >> 1)
                            and self.bridge_total_links(a_, b_) >= min_pe)
                if any(self.is_bridge(a_, b_) and not _br_tot_ok(a_, b_) for a_, b_ in hops) and not span_ok(e, f, p):
                    self.stats["join_refused_bridge"] += 1
                    continue
            if frc:
                self.stats["join_forced"] += 1
            if self.step_log is not None:
                tag = "join_" + ("anch" if anch else "span" if span else "elim" if policy == "two_copy" else "all")
                seq_ = [e] + [y for x in p for y in (x, x ^ 1)] + [f]
                for a_, b_ in zip(seq_[0::2], seq_[1::2]):
                    self.step_log.setdefault((min(a_, b_), max(a_, b_)), Counter())[tag] += 1
            for x in p:
                extra[x >> 1] += 1
            joins[e] = (f, p)
            joins[f] = (e, tuple(x ^ 1 for x in reversed(p)))
            self.stats[f"join_{how}_{'direct' if not p else 'path'}"] += 1
            if self.join_log is not None:
                self.join_log.append({"e": e, "f": f, "path": p, "how": how, "how_back": back[2],
                                      "pe": pe_support(e, f, p), "pe_back": pe_support(f, e, back[1]),
                                      "wlen_e": wlen[out_end[e][0]], "wlen_f": wlen[out_end[f][0]],
                                      "same_walk": out_end[e][0] == out_end[f][0],
                                      "rep": sum(1 for x in p if (x >> 1) in node_set and placed[x >> 1] > 0),
                                      "foreign": sum(1 for x in p if (x >> 1) not in node_set), "lam": lam,
                                      "nb_e": _nb_census(e), "nb_f": _nb_census(f),
                                      "pe_end": end_support(e, f, p), "pe_u": end_support_u(e, f),
                                      "fa_e": first_alt(e, p[0] if p else f),
                                      "fa_f": first_alt(f, (p[-1] ^ 1) if p else e),
                                      "dz": _depth_ctx(e, p[0] if p else f) + _depth_ctx(f, (p[-1] ^ 1) if p else e)})
        if not joins:
            return walks

        # assemble chains: walks + joins form paths and cycles (every end has <= 1 join)
        def oriented(i: int, start_end: int) -> Tuple[Walk, int]:
            w = walks[i]
            if _enter(*w[0]) == start_end:
                return list(w), _leave(*w[-1])
            return [(u, not pl) for u, pl in reversed(w)], _enter(*w[0])

        visited = [False] * len(walks)
        merged: List[Walk] = []
        starts = []
        for i, w in enumerate(walks):
            if circ[i]:
                visited[i] = True
                merged.append(w)
                continue
            le, re_ = _enter(*w[0]), _leave(*w[-1])
            if le not in joins:
                starts.append((i, le))
            elif re_ not in joins:
                starts.append((i, re_))
        for i, se in starts + [(i, _enter(*walks[i][0])) for i in range(len(walks))]:
            if visited[i]:
                continue
            cur, oe = oriented(i, se)
            visited[i] = True
            chain = cur
            while oe in joins:
                f, p = joins[oe]
                j, _ = out_end[f]
                chain += [(x >> 1, (x & 1) == 0) for x in p]
                if visited[j]:
                    break          # closed a cycle (path nodes already appended -> last step adjacent to first)
                nxt, oe = oriented(j, f)
                visited[j] = True
                chain += nxt
            merged.append(chain)
        self.stats["walks_before_join"] += len(walks)
        self.stats["walks_after_join"] += len(merged)
        return merged

    def drop_redundant(self, walks: List[Walk], node_set: set, lam: float, max_bp: int = 2500,
                       rel: float = 0.25) -> List[Walk]:
        """Redundant-branch suppression: a short non-circular walk whose flow is << the flow of the emitted
        walks it hangs off, attached as a SIDE BRANCH (>= 1 of its ends touches an interior end of another
        walk; every attachment is to another walk's node or a dead end), spells a sequencing-error / fold-back
        / minor-allele alternative of sequence already emitted and is not written as a separate contig.
        A low-flow piece whose ends touch only outward walk ends is a gap bridge and is kept for joining."""
        g = self.g
        owner = {}
        outward = set()
        for i, w in enumerate(walks):
            for u, _ in w:
                owner.setdefault(u, set()).add(i)
            if not self._is_circ(w):
                outward.add(_enter(*w[0]))
                outward.add(_leave(*w[-1]))
        keep = []
        for i, w in enumerate(walks):
            us = [u for u, _ in w]
            bp = int(g.length[us].sum()) - (g.k - 1) * (len(us) - 1)
            if bp > max_bp or self._is_circ(w):
                keep.append(w)
                continue
            wd = float(np.average(self.depth[us], weights=np.maximum(g.length[us], 1)))
            att = []
            ok = True
            side_branch = False
            for e in (_enter(*w[0]), _leave(*w[-1])):
                for x in self._nbrs(e):
                    x = int(x)
                    v = x >> 1
                    if v not in node_set:
                        continue
                    others = owner.get(v, set()) - {i}
                    if not others:
                        ok = False
                    else:
                        att.append(float(self.depth[v]))
                        if x not in outward:
                            side_branch = True
            if (ok and side_branch and att and wd <= rel * max(att)
                    and (lam <= 0 or self.flow_z(us[0], lam) <= -3.0)):
                self.stats["drop_redundant_branch"] += 1
                continue
            keep.append(w)
        return keep


def trace_walks(g: Graph, members: Dict[str, tuple], tracer: WalkTracer = None,
                backend: Optional[str] = None, **kw) -> Dict[str, List[Walk]]:
    """members[bin] = (unitig idx, engine copies[, other polymers' expected flow on each unitig])."""
    tr = tracer or WalkTracer(g, backend=backend)
    eff_backend = backend if backend is not None else getattr(tr, "backend", None)
    if (
        _rb.use_rust(eff_backend)
        and type(tr).trace is WalkTracer.trace
        and tr.join_log is None
        and tr.step_log is None
        and len(members) > 0
    ):
        items = []
        for b, m in members.items():
            oth = np.asarray(m[2], np.float64) if len(m) > 2 and m[2] is not None else None
            items.append((b, np.asarray(m[0], np.int64), np.asarray(m[1], np.int64), oth))
        return _rb.rust_trace_walks_batch(tr, items, **kw)
    out = {}
    for b, m in members.items():
        oth = np.asarray(m[2], np.float64) if len(m) > 2 else None
        out[b] = tr.trace(np.asarray(m[0], np.int64), np.asarray(m[1]), other_flow=oth, **kw)
    return out
