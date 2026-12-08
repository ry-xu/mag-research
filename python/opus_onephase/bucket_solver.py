"""Direction #32: Non-Averaging Signature Buckets + Iterative Random-Split / Sub-Cluster /
Confident-Merge / Break-Soup Solver for opus_onephase (v3).

Core algorithmic principles:
1. Non-Averaging Signature Buckets:
   Every polymer maintains a bucket B_g = {s_{g,1}, ..., s_{g,K}} (K <= K_max) of atomic
   sub-core signatures (raw TNF counts, UEMB sum/weight, NB2 depth y/E/ns/bp, SCG counts)
   instead of collapsing into a single averaged mean centroid ("gray mud").
   - Exact unbiased total-variance Hellinger identity on S^135:
       E[1 - <xbar_A, xbar_B>] - E[H^2(mean_A, mean_B)] = V0(A) + V0(B)
     where V0(A) = sum_i w_i v_H(N_{A,i}) - v_H(N_A). Excess dispersion above V0(A)+V0(B)
     is ~0 for pure unimodal genomes and strongly positive for mixed "gray mud" soups.
   - Explicit K_A x K_B sub-core conflict veto prevents external clusters from merging
     blindly into a mixed soup when they match one sub-core but contradict another.

2. Iterative Split -> Sub-Cluster -> Confident-Merge -> Re-Break + Late Fragment Attachment:
   - Stage 0: Pure GFA+PE topology coarsening (no unlinked kNN).
   - Stage 1: Confident-core iterative Random-Split -> Tight Sub-Cluster -> Global Bucket
     Merge -> Re-Break & Extract (>= 2.0 kb, then >= 1.5 kb).
   - Unimodality-Proof Soup Fission (Soft-EM 1-D GMM + Ashman's D):
     Hard k-means slicing a unimodal genome along PC1 creates artificial H^2 selection bias
     even with zero true valley. Before executing any macro fission, soft-EM 2-component 1-D
     GMM on the TNF and UEMB split axes (plus soft-EM NB2 depth mixture) verifies either a
     TRUE bimodal valley (converged Ashman's D >= 2.2 & GMM LLR >= 10), SCG duplication
     (cs >= 12), or bimodal depth (cd >= 10 & mix_depth_gain >= 10). Unimodal single bacteria
     and eukaryotes collapse under soft-EM (D ~ 0) and are 100% protected from over-splitting!
   - Reversible Sub-Core Extraction: pulls a misplaced sub-core (df_stay > 0 or SCG-conflicting)
     out of a mixed soup A and transfers it cleanly into a matching external bin B.
   - Stage 2: Late attachment of < 1.5 kb fragments via bucket-guarded GFA+PE links first,
     then high-margin sub-core attachment against frozen core buckets (margin enforced only
     when a competing bin actually exists, preserving low-coverage 5x genomes!).
"""
from __future__ import annotations

import math
import os as _os
import tempfile as _tempfile
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from . import engine as E
from . import rust_bridge as _rb

if "NUMBA_CACHE_DIR" not in _os.environ:
    _nb_cdir = (
        f"/var/tmp/bm_numba_{_os.getuid()}"
        if hasattr(_os, "getuid")
        else _os.path.join(_tempfile.gettempdir(), "bm_numba")
    )
    try:
        _os.makedirs(_nb_cdir, exist_ok=True)
        _os.environ["NUMBA_CACHE_DIR"] = _nb_cdir
    except OSError:
        pass

try:
    if _os.environ.get("BM_DISABLE_NUMBA", "") == "1":
        raise ImportError("BM_DISABLE_NUMBA=1")
    import numba as _nb
    _HAS_NUMBA = True
except Exception:
    _nb = None
    _HAS_NUMBA = False

_USE_NUMBA = _HAS_NUMBA


if _HAS_NUMBA:
    @_nb.njit
    def _nb_marker_vec(u: np.ndarray, mk_ptr: np.ndarray, mk_id: np.ndarray, mk_w: np.ndarray, M: int) -> np.ndarray:
        m = np.zeros(M, dtype=np.float64)
        for i in range(u.shape[0]):
            x = u[i]
            for j in range(mk_ptr[x], mk_ptr[x + 1]):
                m[mk_id[j]] += mk_w[j]
        return m

    @_nb.njit
    def _nb_cut_terms(
        u1: np.ndarray,
        in2_u8: np.ndarray,
        adj_ptr: np.ndarray,
        adj_end: np.ndarray,
        adj_w: np.ndarray,
        is_branched_u8: np.ndarray,
    ) -> Tuple[float, float, float, float]:
        cut_all = 0.0
        gfa_uniq = 0.0
        gfa_br = 0.0
        pe_cut = 0.0
        for i in range(u1.shape[0]):
            u = u1[i]
            for side in range(2):
                e = 2 * u + side
                bw = 0.0
                bw_uniq = 0.0
                bw_br = 0.0
                bw_pe = 0.0
                for j in range(adj_ptr[e], adj_ptr[e + 1]):
                    v = adj_end[j] >> 1
                    if in2_u8[v] != 0:
                        w = adj_w[j]
                        if w > bw:
                            bw = w
                        if w >= 1.0:
                            if is_branched_u8[u] != 0 or is_branched_u8[v] != 0:
                                if w > bw_br:
                                    bw_br = w
                            elif w > bw_uniq:
                                bw_uniq = w
                        elif w > bw_pe:
                            bw_pe = w
                cut_all += bw
                gfa_uniq += bw_uniq
                gfa_br += bw_br
                pe_cut += bw_pe
        return cut_all, gfa_uniq, gfa_br, pe_cut

    @_nb.njit
    def _nb_short_vote(
        short_nodes: np.ndarray,
        side_of: np.ndarray,
        adj_ptr: np.ndarray,
        adj_end: np.ndarray,
        adj_w: np.ndarray,
    ) -> None:
        for _ in range(2):
            changed = False
            for i in range(short_nodes.shape[0]):
                u = short_nodes[i]
                if side_of[u] != 0:
                    continue
                w1 = 0.0
                w2 = 0.0
                for s in range(2):
                    e = 2 * u + s
                    for j in range(adj_ptr[e], adj_ptr[e + 1]):
                        sv = side_of[adj_end[j] >> 1]
                        if sv == 1:
                            w1 += adj_w[j]
                        elif sv == 2:
                            w2 += adj_w[j]
                if w1 > w2:
                    side_of[u] = 1
                    changed = True
                elif w2 > w1:
                    side_of[u] = 2
                    changed = True
            if not changed:
                break


def warmup_numba_kernels() -> bool:
    """Compile optional Numba inner kernels once during worker warmup."""
    if not _USE_NUMBA:
        return False
    u = np.array([0], dtype=np.int64)
    mk_ptr = np.array([0, 1], dtype=np.int64)
    mk_id = np.array([0], dtype=np.int64)
    mk_w = np.array([1.0], dtype=np.float64)
    _ = _nb_marker_vec(u, mk_ptr, mk_id, mk_w, 2)
    in2 = np.array([0, 1], dtype=np.uint8)
    adj_ptr = np.array([0, 1, 1, 1, 1], dtype=np.int64)
    adj_end = np.array([2], dtype=np.int64)
    adj_w = np.array([1.0], dtype=np.float64)
    is_br = np.array([0, 0], dtype=np.uint8)
    _ = _nb_cut_terms(u, in2, adj_ptr, adj_end, adj_w, is_br)
    side_of = np.array([0, 1], dtype=np.int8)
    _nb_short_vote(u, side_of, adj_ptr, adj_end, adj_w)
    return True


def _view_u8(arr: np.ndarray) -> np.ndarray:
    if arr.flags.c_contiguous and arr.dtype in (np.bool_, np.uint8):
        return arr.view(np.uint8)
    return np.ascontiguousarray(arr, dtype=np.uint8)


class _PrivIndex:
    """Exact replacement for `np.where((st.z1 == g) & (st.z2 < 0))[0]` across all polymers `g`.
    Built via one stable argsort so every returned slice has strictly ascending int64 unitig ids."""

    def __init__(self, st: E.State):
        priv = np.flatnonzero(st.z2 < 0)
        z = st.z1[priv]
        o = np.argsort(z, kind="stable")
        self.nodes = priv[o]
        self.keys = z[o]
        self.over: Dict[int, np.ndarray] = {}

    def get(self, g: int) -> np.ndarray:
        r = self.over.get(g)
        if r is None:
            lo = int(np.searchsorted(self.keys, g, side="left"))
            hi = int(np.searchsorted(self.keys, g, side="right"))
            r = self.nodes[lo:hi]
        return r


@dataclass
class PolymerBucket:
    """K atomic sub-cores (1 <= K <= K_max) for one polymer without mean-averaging."""
    C: np.ndarray      # float64[K, 136] raw TNF counts
    N: np.ndarray      # float64[K]      sum(C, axis=1)
    SP: np.ndarray     # float32[K, 136] Hellinger root-prob per sub-core
    SZ: np.ndarray     # float64[K, De]  weighted UEMB sum
    SW: np.ndarray     # float64[K]      UEMB weight sum
    Zh: np.ndarray     # float32[K, De]  unit UEMB vector per sub-core
    SY: np.ndarray     # float64[K, S]   depth y sum
    SE: np.ndarray     # float64[K, S]   depth E sum
    NS: np.ndarray     # float64[K]      unitig count
    BP: np.ndarray     # float64[K]      basepairs
    MK: np.ndarray     # float64[K, M]   SCG marker vector
    atoms: Optional[List[np.ndarray]] = None

    @property
    def K(self) -> int:
        return int(self.BP.shape[0])



def _smin2_scalar(a: float, b: float) -> float:
    m = a if a < b else b
    return m - 0.5 * math.log1p(math.exp(-2.0 * abs(a - b)))


def _scg_pot_scalar(d: float, gamma1: float, gamma: float) -> float:
    if d <= 0.0:
        return 0.0
    if d <= 1.0:
        return gamma1 * d
    return gamma1 + gamma * (d - 1.0)


def _merge_depth_cost_fast(nd: E.NodeData, P: E.Params, pa: np.ndarray, pb: np.ndarray,
                           SY: np.ndarray, SE: np.ndarray, NS: np.ndarray, BP: np.ndarray,
                           icap: np.ndarray, oth: np.ndarray, use_rs: bool) -> np.ndarray:
    if use_rs and _rb.has_rust_backend():
        return _rb.rust_merge_depth_cost_batch(
            pa, pb, SY, SE, NS, BP, nd.s0d, P.alpha, P.sys_depth ** 2, P.depth_neff_cap,
            icap, E.rank1_on(P, nd.S), oth,
        )
    return E._merge_depth_cost(
        pa, pb, SY, SE, NS, BP, nd.s0d, P.alpha, P.sys_depth ** 2, P.depth_neff_cap,
        icap, E.rank1_on(P, nd.S), oth,
    )

def _vh_arr(N: np.ndarray, a0: float, c0: float, c1: float, liso: float, h_floor: float) -> np.ndarray:
    return (0.5 * c0) / (N + a0) + (0.5 * c1) / (1.0 + N / liso) + 0.5 * h_floor


def _make_singleton_bucket(nd: E.NodeData, st: E.State, g: int) -> PolymerBucket:
    De = st.SZ.shape[1]
    return PolymerBucket(
        C=st.SC[g:g + 1].copy(),
        N=st.SN[g:g + 1].copy(),
        SP=st.SPg[g:g + 1].copy(),
        SZ=st.SZ[g:g + 1].copy() if De > 0 else np.zeros((1, 1), np.float64),
        SW=st.SW[g:g + 1].copy(),
        Zh=st.Zh[g:g + 1].copy(),
        SY=st.SY[g:g + 1].copy(),
        SE=st.SE[g:g + 1].copy(),
        NS=st.NS[g:g + 1].copy(),
        BP=st.BP[g:g + 1].copy(),
        MK=st.MK[g:g + 1].copy(),
    )


def _ve_arr(w: np.ndarray, emb_c0: float, emb_c1: float, h_liso: float, emb_floor: float) -> np.ndarray:
    return (0.5 * emb_c0) / (w + 500.0) + (0.5 * emb_c1) / (1.0 + w / h_liso) + 0.5 * emb_floor


def _bucket_xbar_v0(b: PolymerBucket, nd: E.NodeData, P: E.Params) -> Tuple[np.ndarray, float]:
    """Compute un-normalized bp-weighted mean on S^135 and exact unbiased pure-genome baseline V0."""
    tot = float(b.BP.sum())
    if tot <= 0.0 or b.K == 1:
        return b.SP[0].astype(np.float32), 0.0
    w = (b.BP / tot).astype(np.float64)
    xbar = (b.SP.astype(np.float64) * w[:, None]).sum(0).astype(np.float32)
    vh = _vh_arr(b.N, P.tnf_a0, nd.h_c0, nd.h_c1, P.h_liso, P.h_floor)
    vh_tot = float(_vh_arr(np.array([float(b.N.sum())]), P.tnf_a0, nd.h_c0, nd.h_c1, P.h_liso, P.h_floor)[0])
    v0 = max(float((w * vh).sum()) - vh_tot, 0.0)
    return xbar, v0


def _bucket_zbar_ve0(b: PolymerBucket, nd: E.NodeData, P: E.Params) -> Tuple[np.ndarray, float]:
    """Compute un-normalized SW-weighted UEMB mean on S^(D-1) and exact unbiased pure-genome baseline Ve0."""
    if not nd.emb_active:
        return b.Zh[0].astype(np.float32), 0.0
    ok = b.SW > 0.0
    if int(ok.sum()) <= 1:
        if int(ok.sum()) == 1:
            return b.Zh[ok][0].astype(np.float32), 0.0
        return np.zeros(b.Zh.shape[1], np.float32), 0.0
    sw = b.SW[ok].astype(np.float64)
    tot = float(sw.sum())
    w = sw / tot
    zbar = (b.Zh[ok].astype(np.float64) * w[:, None]).sum(0).astype(np.float32)
    ve = _ve_arr(sw, nd.emb_c0, P.emb_c1, P.h_liso, P.emb_floor)
    ve_tot = float(_ve_arr(np.array([tot]), nd.emb_c0, P.emb_c1, P.h_liso, P.emb_floor)[0])
    ve0 = max(float((w * ve).sum()) - ve_tot, 0.0)
    return zbar, ve0


def _soft_em_1d_bimodality(x: np.ndarray, w: np.ndarray, init_side: np.ndarray,
                           iters: int = 30) -> Tuple[float, float, float]:
    """Exact length-weighted 1-D 2-component Soft-EM Gaussian Mixture test against 1 Gaussian.
    Returns (llr_atom_units, ashman_D, pi_min):
      - On a unimodal Gaussian cut in half by hard k-means, Soft-EM slides the two means
        together -> ashman_D collapses (< 1.8) and llr is tiny.
      - On a genuine bimodal two-species mixture (valley between peaks), Soft-EM locks onto
        the two distinct peaks -> ashman_D >= 2.2 and llr is large!
    Weights are normalized to sum to N_eff = (sum w)^2 / sum(w^2) so LLR is in effective
    independent-atom units (immune to bp-inflation on 30 Mb eukaryotes).
    """
    n = len(x)
    if n < 12 or init_side.sum() < 4 or (~init_side).sum() < 4:
        return 0.0, 0.0, 0.0
    w = np.asarray(w, np.float64)
    ws = float(w.sum())
    if ws <= 0.0:
        return 0.0, 0.0, 0.0
    # Normalize weights to effective independent atom count (Kish N_eff)
    n_eff = (ws * ws) / max(float((w * w).sum()), 1e-12)
    wn = w * (n_eff / ws)

    mu0 = float((wn * x).sum() / n_eff)
    var0 = max(float((wn * (x - mu0) ** 2).sum() / n_eff), 1e-12)
    ll1 = -0.5 * n_eff * (math.log(2.0 * math.pi * var0) + 1.0)

    # Initialize from proposed hard split
    m1 = init_side
    m0 = ~init_side
    w0s, w1s = float(wn[m0].sum()), float(wn[m1].sum())
    if w0s <= 1e-6 or w1s <= 1e-6:
        return 0.0, 0.0, 0.0
    pi1 = min(max(w1s / n_eff, 0.05), 0.95)
    mu_a = float((wn[m0] * x[m0]).sum() / w0s)
    mu_b = float((wn[m1] * x[m1]).sum() / w1s)
    vfloor = 0.08 * var0  # prevents degenerate single-point spike collapse!
    va = max(float((wn[m0] * (x[m0] - mu_a) ** 2).sum() / w0s), vfloor)
    vb = max(float((wn[m1] * (x[m1] - mu_b) ** 2).sum() / w1s), vfloor)

    ll2 = ll1
    for _ in range(iters):
        la = math.log(max(1.0 - pi1, 1e-9)) - 0.5 * math.log(2.0 * math.pi * va) - 0.5 * ((x - mu_a) ** 2) / va
        lb = math.log(max(pi1, 1e-9)) - 0.5 * math.log(2.0 * math.pi * vb) - 0.5 * ((x - mu_b) ** 2) / vb
        mx = np.maximum(la, lb)
        lse = mx + np.log(np.exp(la - mx) + np.exp(lb - mx))
        ll2 = float((wn * lse).sum())
        r1 = np.exp(lb - lse)
        r0 = 1.0 - r1
        wr0 = wn * r0
        wr1 = wn * r1
        s0 = float(wr0.sum())
        s1 = float(wr1.sum())
        if s0 < 2.0 or s1 < 2.0:
            return 0.0, 0.0, 0.0
        pi1 = min(max(s1 / n_eff, 0.03), 0.97)
        mu_a = float((wr0 * x).sum() / s0)
        mu_b = float((wr1 * x).sum() / s1)
        va = max(float((wr0 * (x - mu_a) ** 2).sum() / s0), vfloor)
        vb = max(float((wr1 * (x - mu_b) ** 2).sum() / s1), vfloor)

    ashman_d = math.sqrt(2.0) * abs(mu_a - mu_b) / math.sqrt(va + vb)
    llr = max(ll2 - ll1, 0.0)
    return llr, ashman_d, min(pi1, 1.0 - pi1)


class BucketStore:
    """Sparse Signature Bucket table + dense vectorized (Xbar, V0) for fast O(1) cross-bucket scoring."""

    def __init__(self, nd: E.NodeData, st: E.State, P: E.Params):
        self.nd = nd
        self.P = P
        self.G = st.G
        self.buckets: Dict[int, PolymerBucket] = {}
        self.Xbar = st.SPg.copy()
        self.V0 = np.zeros(st.G, np.float64)
        self.Zbar = st.Zh.copy() if nd.emb_active else None
        self.Ve0 = np.zeros(st.G, np.float64)

    def sync_singletons(self, st: E.State):
        dead = [g for g in self.buckets if st.CNT[g] <= 0]
        for g in dead:
            del self.buckets[g]
        self.Xbar = st.SPg.copy()
        self.V0.fill(0.0)
        if self.nd.emb_active:
            self.Zbar = st.Zh.copy()
            self.Ve0.fill(0.0)
        for g, b in self.buckets.items():
            if b.K > 1:
                xb, v0 = _bucket_xbar_v0(b, self.nd, self.P)
                self.Xbar[g] = xb
                self.V0[g] = v0
                if self.nd.emb_active:
                    zb, ve0 = _bucket_zbar_ve0(b, self.nd, self.P)
                    self.Zbar[g] = zb
                    self.Ve0[g] = ve0

    def get(self, st: E.State, g: int) -> PolymerBucket:
        b = self.buckets.get(g)
        if b is not None:
            return b
        return _make_singleton_bucket(self.nd, st, g)

    def set_bucket(self, g: int, b: PolymerBucket):
        if b.K <= 1:
            self.buckets.pop(g, None)
            if b.K == 1:
                self.Xbar[g] = b.SP[0]
                self.V0[g] = 0.0
                if self.nd.emb_active:
                    self.Zbar[g] = b.Zh[0]
                    self.Ve0[g] = 0.0
        else:
            self.buckets[g] = b
            xb, v0 = _bucket_xbar_v0(b, self.nd, self.P)
            self.Xbar[g] = xb
            self.V0[g] = v0
            if self.nd.emb_active:
                zb, ve0 = _bucket_zbar_ve0(b, self.nd, self.P)
                self.Zbar[g] = zb
                self.Ve0[g] = ve0

    def merge_buckets(self, st: E.State, keep: int, absorbed: List[int]):
        """True non-averaging bucket union: concatenate sub-cores and ONLY merge the closest pair
        when K strictly exceeds K_max."""
        nd, P = self.nd, self.P
        blist = [self.get(st, keep)] + [self.get(st, b) for b in absorbed]
        for b in absorbed:
            self.buckets.pop(b, None)
            self.V0[b] = 0.0
            self.Ve0[b] = 0.0
        C = np.concatenate([x.C for x in blist], axis=0)
        N = np.concatenate([x.N for x in blist], axis=0)
        SP = np.concatenate([x.SP for x in blist], axis=0)
        SZ = np.concatenate([x.SZ for x in blist], axis=0)
        SW = np.concatenate([x.SW for x in blist], axis=0)
        Zh = np.concatenate([x.Zh for x in blist], axis=0)
        SY = np.concatenate([x.SY for x in blist], axis=0)
        SE = np.concatenate([x.SE for x in blist], axis=0)
        NS = np.concatenate([x.NS for x in blist], axis=0)
        BP = np.concatenate([x.BP for x in blist], axis=0)
        MK = np.concatenate([x.MK for x in blist], axis=0)

        k_max = max(2, int(P.bucket_k_max))
        sys2 = P.sys_depth ** 2
        while len(BP) > k_max:
            K = len(BP)
            h2 = np.maximum(1.0 - (SP.astype(np.float64) @ SP.astype(np.float64).T), 0.0)
            ld = np.log((SY + 0.25) / np.maximum(SE, 1e-9))
            dd = ((ld[:, None, :] - ld[None, :, :]) ** 2).mean(axis=2) * (0.04 / max(sys2, 0.01))
            dist = h2 + dd
            if nd.emb_active:
                ed = np.maximum(1.0 - (Zh.astype(np.float64) @ Zh.astype(np.float64).T), 0.0)
                he = (SW > 0.0)[:, None] & (SW > 0.0)[None, :]
                dist = dist + np.where(he, 0.03 * ed, 0.0)
            np.fill_diagonal(dist, 1e9)
            flat = int(np.argmin(dist))
            i, j = divmod(flat, K)
            if i > j:
                i, j = j, i
            C[i] += C[j]
            N[i] += N[j]
            p = (C[i] + P.tnf_a0 * nd.pglob) / (N[i] + P.tnf_a0)
            SP[i] = np.sqrt(np.maximum(p, 0.0)).astype(np.float32)
            SZ[i] += SZ[j]
            SW[i] += SW[j]
            if nd.emb_active and SW[i] > 0.0:
                nrm = float(np.linalg.norm(SZ[i]))
                Zh[i] = (SZ[i] / nrm).astype(np.float32) if nrm > 1e-9 else 0.0
            SY[i] += SY[j]
            SE[i] += SE[j]
            NS[i] += NS[j]
            BP[i] += BP[j]
            MK[i] += MK[j]
            mask = np.ones(K, bool)
            mask[j] = False
            C, N, SP = C[mask], N[mask], SP[mask]
            SZ, SW, Zh = SZ[mask], SW[mask], Zh[mask]
            SY, SE, NS, BP, MK = SY[mask], SE[mask], NS[mask], BP[mask], MK[mask]

        self.set_bucket(keep, PolymerBucket(C=C, N=N, SP=SP, SZ=SZ, SW=SW, Zh=Zh,
                                            SY=SY, SE=SE, NS=NS, BP=BP, MK=MK))


def _subcore_pair_cost(nd: E.NodeData, P: E.Params, bA: PolymerBucket, bB: PolymerBucket,
                       linked: bool, use_rs: bool = False) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact K_A x K_B matrix of (c_seq, c_dep, total_cost) between two Signature Buckets."""
    KA, KB = bA.K, bB.K
    h2 = np.maximum(1.0 - (bA.SP.astype(np.float64) @ bB.SP.astype(np.float64).T), 0.0)
    vA = _vh_arr(bA.N, P.tnf_a0, nd.h_c0, nd.h_c1, P.h_liso, P.h_floor)
    vB = _vh_arr(bB.N, P.tnf_a0, nd.h_c0, nd.h_c1, P.h_liso, P.h_floor)
    mu0 = vA[:, None] + vB[None, :]
    mu1 = mu0 + P.h_between
    both_c = (bA.N[:, None] > 0) & (bB.N[None, :] > 0)
    d_gam = np.where(both_c, P.h_k * (h2 * (1.0 / mu0 - 1.0 / mu1) - np.log(mu1 / mu0)), 0.0)

    min_bp = np.minimum(bA.BP[:, None], bB.BP[None, :])
    icap_scale = 1.0 + (min_bp / 1.0e6) ** 2
    icap = (P.h_island_cap if linked else 3.0 * P.h_island_cap) * icap_scale

    if nd.emb_active:
        both_e = (bA.SW[:, None] > 0.0) & (bB.SW[None, :] > 0.0)
        ed = np.maximum(1.0 - (bA.Zh.astype(np.float64) @ bB.Zh.astype(np.float64).T), 0.0)
        ea = (0.5 * nd.emb_c0) / (bA.SW + 500.0) + (0.5 * P.emb_c1) / (1.0 + bA.SW / P.h_liso) + 0.5 * P.emb_floor
        eb = (0.5 * nd.emb_c0) / (bB.SW + 500.0) + (0.5 * P.emb_c1) / (1.0 + bB.SW / P.h_liso) + 0.5 * P.emb_floor
        emu0 = ea[:, None] + eb[None, :]
        emu1 = emu0 + nd.emb_between
        de_gam = np.where(both_e, P.emb_k * (ed * (1.0 / emu0 - 1.0 / emu1) - np.log(emu1 / emu0)), 0.0)
        e1 = d_gam + de_gam
        if P.bucket_fix_iso_cap:
            e2 = np.where(de_gam < 0.0, P.h_iso_cap + 2.0 * de_gam, 1e9)
        else:
            e2 = P.h_iso_cap + 2.0 * de_gam
        c_both = E._smin2_arr(E._smin2_arr(e1, e2), icap)
        c_tnf = E._smin2_arr(d_gam, icap)
        c_seq = np.where(both_e, c_both, np.where(both_c, c_tnf, 0.0))
    else:
        c_seq = np.where(both_c, E._smin2_arr(d_gam, icap), 0.0)

    pa = np.repeat(np.arange(KA, dtype=np.int64), KB)
    pb = np.tile(np.arange(KB, dtype=np.int64), KA) + KA
    SY = np.concatenate([bA.SY, bB.SY], axis=0)
    SE = np.concatenate([bA.SE, bB.SE], axis=0)
    NS = np.concatenate([bA.NS, bB.NS], axis=0)
    BP = np.concatenate([bA.BP, bB.BP], axis=0)
    cd_flat = _merge_depth_cost_fast(
        nd, P, pa, pb, SY, SE, NS, BP, icap.ravel(), np.full(KA * KB, -np.inf), use_rs=use_rs,
    )
    c_dep = cd_flat.reshape(KA, KB)
    return c_seq, c_dep, c_seq + c_dep


def _bucket_pair_terms(nd: E.NodeData, st: E.State, bstore: BucketStore, P: E.Params,
                       pa: np.ndarray, pb: np.ndarray, gain: np.ndarray, gain_b: np.ndarray,
                       openv: np.ndarray, extra_tau: float = 0.0,
                       check_conflict_linked: bool = False) -> Tuple[Dict[str, np.ndarray], np.ndarray]:
    """Bucket-aware exact free-energy merge terms with unbiased total-variance Hellinger distance,
    macro-scaled icap/h_iso_cap, and explicit K_A x K_B sub-core conflict veto."""
    G = st.G
    min_bp = np.minimum(st.BP[pa], st.BP[pb])
    icap_scale = 1.0 + (min_bp / 1.0e6) ** 2
    linked = gain > 0.0
    icap_vec = np.where(linked, P.h_island_cap * icap_scale, 3.0 * P.h_island_cap * icap_scale)

    dots_mean = (st.SPg[pa] * st.SPg[pb]).sum(1).astype(np.float64)
    h2_mean = np.maximum(1.0 - dots_mean, 0.0)
    if P.bucket_var_weight > 0.0:
        dots_bkt = (bstore.Xbar[pa] * bstore.Xbar[pb]).sum(1).astype(np.float64)
        h2_cross = np.maximum(1.0 - dots_bkt - bstore.V0[pa] - bstore.V0[pb], 0.0)
        h2_ex = np.maximum(h2_cross - h2_mean, 0.0)
        h2 = h2_mean + P.bucket_var_weight * h2_ex
    else:
        h2 = h2_mean

    na, nb_ = st.SN[pa], st.SN[pb]
    mu0 = ((0.5 * nd.h_c0) / (na + P.tnf_a0) + (0.5 * nd.h_c1) / (1.0 + na / P.h_liso)
           + (0.5 * nd.h_c0) / (nb_ + P.tnf_a0) + (0.5 * nd.h_c1) / (1.0 + nb_ / P.h_liso) + P.h_floor)
    mu1 = mu0 + P.h_between
    both_c = (na > 0) & (nb_ > 0)
    d_gam_mean = np.where(both_c, P.h_k * (h2_mean * (1.0 / mu0 - 1.0 / mu1) - np.log(mu1 / mu0)), 0.0)
    d_gam = np.where(both_c, P.h_k * (h2 * (1.0 / mu0 - 1.0 / mu1) - np.log(mu1 / mu0)), 0.0)
    # Excess internal TNF impurity detected by Signature Buckets (0 on pure genomes, >0 on gray-mud mixtures).
    # Must NOT be bypassed by the pure-genome isochore shortcut e2!
    d_gam_ex = np.maximum(d_gam - d_gam_mean, 0.0)

    MA, MB = st.MK[pa], st.MK[pb]
    MAB = MA + MB
    thr = 1.0 + P.scg_slack
    dupA = np.maximum(MA - thr, 0.0).sum(1)
    dupB = np.maximum(MB - thr, 0.0).sum(1)
    dupAB = np.maximum(MAB - thr, 0.0).sum(1)
    comb_bp = st.BP[pa] + st.BP[pb]
    nbac = (MAB[:, nd.mk_is_bac] > 0.3).sum(1) if nd.mk_is_bac.any() else np.zeros(len(pa), np.int64)
    nar = (MAB[:, nd.mk_is_ar] > 0.3).sum(1) if nd.mk_is_ar.any() else np.zeros(len(pa), np.int64)
    is_euk_sparse = ((comb_bp > 5.0e6) & (nbac < 38) & (nar < 15)) | ((comb_bp > 3.0e6) & (nbac < 20) & (nar < 11))

    if nd.emb_active:
        wa, wb = st.SW[pa], st.SW[pb]
        both_e = (wa > 0.0) & (wb > 0.0)
        edot_mean = (st.Zh[pa] * st.Zh[pb]).sum(1).astype(np.float64)
        ed_mean = np.maximum(1.0 - edot_mean, 0.0)
        if P.bucket_var_weight > 0.0 and bstore.Zbar is not None:
            edot_bkt = (bstore.Zbar[pa] * bstore.Zbar[pb]).sum(1).astype(np.float64)
            ed_cross = np.maximum(1.0 - edot_bkt - bstore.Ve0[pa] - bstore.Ve0[pb], 0.0)
            ed_ex = np.maximum(ed_cross - ed_mean, 0.0)
            ed = ed_mean + P.bucket_var_weight * ed_ex
        else:
            ed = ed_mean
        emu0 = ((0.5 * nd.emb_c0) / (wa + 500.0) + (0.5 * P.emb_c1) / (1.0 + wa / P.h_liso)
                + (0.5 * nd.emb_c0) / (wb + 500.0) + (0.5 * P.emb_c1) / (1.0 + wb / P.h_liso) + P.emb_floor)
        emu1 = emu0 + nd.emb_between
        de_gam = np.where(both_e, P.emb_k * (ed * (1.0 / emu0 - 1.0 / emu1) - np.log(emu1 / emu0)), 0.0)
        # Both TNF (d_gam) and UEMB (de_gam) incorporate exact unbiased Signature Bucket excess
        # variance (h2_ex, ed_ex). Pure genomes with GC isochores have h2_ex <= 0.002 and keep
        # full e2 isochore bridging; ONLY large unlinked cross-species soup variance (h2_ex > 0.002)
        # adds a non-bypassable impurity term outside e2 so noisy UEMB cannot vacuum gray-mud soups.
        e1 = d_gam + de_gam
        if P.bucket_fix_iso_cap:
            e2 = np.where(de_gam < 0.0, P.h_iso_cap + 2.0 * de_gam, 1e9)
        else:
            e2 = P.h_iso_cap + 2.0 * de_gam
        c_base = E._smin2_arr(e1, e2)
        if P.bucket_var_weight > 0.0:
            h2_soup = np.maximum(h2_ex - 0.1 * P.h_between, 0.0)
            d_soup = np.where(both_c & (~linked) & (h2_soup > 0.0),
                              0.5 * P.bucket_var_weight * P.h_k * h2_soup * (1.0 / mu0 - 1.0 / mu1), 0.0)
            c_both = E._smin2_arr(c_base + d_soup, icap_vec)
        else:
            c_both = E._smin2_arr(c_base, icap_vec)
        c_tnf = E._smin2_arr(d_gam, icap_vec)
        c_seq = np.where(both_e, c_both, np.where(both_c, c_tnf, 0.0))
    else:
        c_seq = np.where(both_c, E._smin2_arr(d_gam, icap_vec), 0.0)
    d_scg = np.maximum(E._scg_pot_arr(dupAB, P.gamma1, P.gamma)
                       - E._scg_pot_arr(dupA, P.gamma1, P.gamma)
                       - E._scg_pot_arr(dupB, P.gamma1, P.gamma), 0.0)
    cs = np.where(is_euk_sparse, 0.0, d_scg)

    max_bp_pair = np.where(is_euk_sparse, P.max_genome_bp_euk, P.max_genome_bp)
    size = np.where(comb_bp > max_bp_pair, 1e3, 0.0)
    if P.s1_knn_seq_guard and nd.S == 1:
        # Parameter-free Bayes neutrality guard: refuse graph-disconnected S=1 kNN merges
        # whenever opposing sequence evidence (TNF+UEMB c_seq > 0) would be overridden by 1-D depth coincidence.
        size = np.where((~linked) & (c_seq > 0.0), 1e3, size)

    oA, oB = openv[pa], openv[pb]
    clo = np.minimum(gain, oA + oB)
    clo_eff = np.minimum(clo, 6.0 + 2.0 * np.log1p(np.maximum(clo - 6.0, 0.0)))
    b_eff = np.where(gain > 1e-9, gain_b / np.maximum(gain, 1e-9), 0.0)
    copen = -b_eff * clo_eff

    hetc = np.zeros(len(pa))
    if P.eta_fork > 0 and st.fb_v1 is not None and len(st.fb_v1):
        h1, h2_ = E._bubble_label_pairs(st.z1, st.z2, st.fb_v1, st.fb_v2)
        if len(h1):
            hk, hc = np.unique(h1 * G + h2_, return_counts=True)
            ck = np.minimum(pa, pb) * G + np.maximum(pa, pb)
            pos = np.minimum(np.searchsorted(hk, ck), len(hk) - 1)
            hit = hk[pos] == ck
            hetc = np.where(hit, hc[pos] * P.eta_fork, 0.0)

    knn_pen = (P.knn_tau + extra_tau) * (~linked)
    oth = c_seq + cs + size + copen + hetc - P.kappa + knn_pen
    cd = E._merge_depth_cost(pa, pb, st.SY, st.SE, st.NS, st.BP, nd.s0d, P.alpha, P.sys_depth ** 2,
                             P.depth_neff_cap, icap_vec, E.rank1_on(P, nd.S), oth)
    dF = cd + oth

    veto = np.zeros(len(pa), bool)
    if P.bucket_conflict_veto < 1e8 and len(bstore.buckets):
        if check_conflict_linked:
            cand_idx = np.where((dF < 0.0) & ((~linked) | (min_bp >= 100000.0)))[0]
        else:
            cand_idx = np.where((dF < 0.0) & (~linked))[0]
        for idx in cand_idx:
            a, b = int(pa[idx]), int(pb[idx])
            if a not in bstore.buckets and b not in bstore.buckets:
                continue
            bA = bstore.get(st, a)
            bB = bstore.get(st, b)
            tA, tB = float(bA.BP.sum()), float(bB.BP.sum())
            subA = (bA.BP >= max(20000.0, 0.15 * tA)) if bA.K > 1 else np.ones(1, bool)
            subB = (bB.BP >= max(20000.0, 0.15 * tB)) if bB.K > 1 else np.ones(1, bool)
            if not subA.any():
                subA = np.ones(bA.K, bool)
            if not subB.any():
                subB = np.ones(bB.K, bool)
            is_lnk = bool(linked[idx])
            _, _, tot_mat = _subcore_pair_cost(nd, P, bA, bB, linked=is_lnk)
            sub_mat = tot_mat[np.ix_(subA, subB)]
            lim = P.bucket_conflict_veto * (2.0 if is_lnk else 1.0)
            if float(sub_mat.max()) > lim:
                veto[idx] = True

    return {"cd": cd, "c_seq": c_seq, "cs": cs, "size": size, "copen": copen, "hetc": hetc,
            "max_bp_pair": max_bp_pair, "dF": dF, "knn_only": ~linked}, veto


def _core_knn_candidates(nd: E.NodeData, st: E.State, bstore: BucketStore, P: E.Params,
                         act_pols: np.ndarray, exclude_keys: np.ndarray,
                         part_id: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray]:
    G = st.G
    m = len(act_pols)
    if m <= 1:
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    A_list, B_list = [], []

    def _run_subset(sub_act: np.ndarray):
        ms = len(sub_act)
        if ms <= 1:
            return
        SP = st.SPg[sub_act]
        with np.errstate(divide="ignore", invalid="ignore"):
            md = np.log((st.SY[sub_act] + 0.25) / np.maximum(st.SE[sub_act], 1e-9)).astype(np.float32)
        d_scale = np.float32(0.08 / max(P.sys_depth, 0.05))
        md_s = md * d_scale
        md2 = (md_s * md_s).sum(1)
        use_e = nd.emb_active
        Zh_a = st.Zh[sub_act] if use_e else None
        has_e = (st.SW[sub_act] > 0.0) if use_e else None
        k = min(P.knn + 1, ms)
        bs = 1024
        for i0 in range(0, ms, bs):
            i1 = min(ms, i0 + bs)
            h2 = np.maximum(1.0 - (SP[i0:i1] @ SP.T), 0.0)
            dd2 = np.maximum(md2[i0:i1, None] + md2[None, :] - 2.0 * (md_s[i0:i1] @ md_s.T), 0.0)
            dist = h2 + dd2
            if use_e:
                ed = np.maximum(1.0 - (Zh_a[i0:i1] @ Zh_a.T), 0.0)
                dist = dist + np.float32(0.06) * np.where(has_e[i0:i1, None] & has_e[None, :], ed, np.float32(0.0))
            for r in range(i1 - i0):
                dist[r, i0 + r] = 1e9
            idx = np.argpartition(dist, k - 1, axis=1)[:, : k - 1]
            A_list.append(np.repeat(sub_act[i0:i1], k - 1))
            B_list.append(sub_act[idx.ravel()])
        big_loc = np.where(st.BP[sub_act] >= 20000.0)[0]
        mb = len(big_loc)
        if mb >= 2:
            SPb = SP[big_loc]
            mdb = md_s[big_loc]
            md2b = md2[big_loc]
            Zhb = Zh_a[big_loc] if use_e else None
            has_eb = has_e[big_loc] if use_e else None
            kb = min(8, mb)
            for i0 in range(0, ms, bs):
                i1 = min(ms, i0 + bs)
                h2 = np.maximum(1.0 - (SP[i0:i1] @ SPb.T), 0.0)
                dd2 = np.maximum(md2[i0:i1, None] + md2b[None, :] - 2.0 * (md_s[i0:i1] @ mdb.T), 0.0)
                dist = h2 + dd2
                if use_e:
                    ed = np.maximum(1.0 - (Zh_a[i0:i1] @ Zhb.T), 0.0)
                    dist = (np.minimum(dist, np.float32(0.08) * ed + dd2 + np.float32(0.005))
                            * (has_e[i0:i1, None] & has_eb[None, :])
                            + dist * ~(has_e[i0:i1, None] & has_eb[None, :]))
                if kb < mb:
                    idx = np.argpartition(dist, kb, axis=1)[:, :kb]
                else:
                    idx = np.broadcast_to(np.arange(mb), (i1 - i0, mb))
                A_list.append(np.repeat(sub_act[i0:i1], kb))
                B_list.append(sub_act[big_loc[idx.ravel()]])
        mac_loc = np.where(st.BP[sub_act] >= 50000.0)[0]
        if 2 <= len(mac_loc) <= 600:
            mac = sub_act[mac_loc]
            ii, jj = np.triu_indices(len(mac), k=1)
            A_list.append(mac[ii])
            B_list.append(mac[jj])

    if part_id is None:
        _run_subset(act_pols)
    else:
        for pid in np.unique(part_id):
            _run_subset(act_pols[part_id == pid])

    if not A_list:
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    A = np.concatenate(A_list)
    B = np.concatenate(B_list)
    ok = A != B
    A, B = A[ok], B[ok]
    lo, hi = np.minimum(A, B), np.maximum(A, B)
    kk = np.unique(lo * G + hi)
    if len(exclude_keys):
        kk = np.setdiff1d(kk, exclude_keys, assume_unique=True)
    return kk // G, kk % G


def _apply_bucket_merges(nd: E.NodeData, st: E.State, bstore: BucketStore, P: E.Params,
                         pa: np.ndarray, pb: np.ndarray, dF: np.ndarray,
                         max_bp_pair: np.ndarray) -> Tuple[int, float]:
    G = st.G
    order = np.argsort(dF, kind="stable")
    used = np.zeros(G, bool)
    remap = np.arange(G)
    merged_into: Dict[int, List[int]] = {}
    nm = 0
    tot = 0.0
    for i in order:
        if dF[i] >= 0.0:
            break
        a, b = int(pa[i]), int(pb[i])
        if st.BP[b] > st.BP[a]:
            a, b = b, a
        if used[a] or used[b]:
            continue
        if st.BP[a] + st.BP[b] > float(max_bp_pair[i]):
            continue
        used[a] = used[b] = True
        remap[b] = a
        merged_into.setdefault(a, []).append(b)
        nm += 1
        tot += float(dF[i])
    if nm == 0:
        return 0, 0.0
    # Strict 1-to-1 pairwise bucket union per round prevents star-vacuum bucket overflow
    for keep, children in merged_into.items():
        bstore.merge_buckets(st, keep, children)
    # Exact engine.py remapping: PRESERVES copy-2 repeats (z1 == z2) and shared {A,B} -> copy-2 {A,A}!
    st.z1 = remap[st.z1]
    st.z2 = np.where(st.z2 >= 0, remap[np.maximum(st.z2, 0)], -1)
    E.recompute_stats(nd, st, P)
    bstore.sync_singletons(st)
    return nm, tot


def bucket_merge_round(nd: E.NodeData, st: E.State, bstore: BucketStore, P: E.Params,
                       core_mask: Optional[np.ndarray] = None,
                       part_map: Optional[Dict[int, int]] = None,
                       extra_tau: float = 0.0,
                       use_knn: bool = True,
                       check_conflict_linked: bool = True,
                       verbose: bool = False) -> Tuple[int, float, int]:
    t0 = time.time()
    G = st.G
    ga, gb, gw, gwb, openv = E._graph_merge_cands(st.z1, st.z2, nd.adj_ptr, nd.adj_end, nd.adj_w, st.beta, G, nd.n)
    if core_mask is not None and len(ga):
        okg = core_mask[ga] & core_mask[gb]
        if part_map is not None:
            okg &= np.array([part_map.get(int(a), -1) == part_map.get(int(b), -2) for a, b in zip(ga, gb)], bool)
        ga, gb, gw, gwb = ga[okg], gb[okg], gw[okg], gwb[okg]
    keys = ga * G + gb
    if len(keys):
        uk, inv = np.unique(keys, return_inverse=True)
        gain = np.bincount(inv, gw)
        gain_b = np.bincount(inv, gwb)
    else:
        uk = np.zeros(0, np.int64)
        gain = np.zeros(0)
        gain_b = np.zeros(0)
    pa_list, pb_list = [uk // G], [uk % G]
    gain_list, gainb_list = [gain], [gain_b]
    nknn = 0
    if use_knn:
        if core_mask is not None:
            act_pols = np.where(core_mask & (st.CNT > 0) & (st.NS > 0.2) & (st.SN > 0))[0]
        else:
            act_pols = np.where((st.CNT > 0) & (st.BP >= P.min_merge_bp) & (st.NS > 0.2) & (st.SN > 0))[0]
        pids = None
        if part_map is not None and len(act_pols):
            pids = np.array([part_map.get(int(g), 0) for g in act_pols], dtype=np.int64)
        ka, kb = _core_knn_candidates(nd, st, bstore, P, act_pols, uk, part_id=pids)
        nknn = len(ka)
        if nknn:
            pa_list.append(ka)
            pb_list.append(kb)
            gain_list.append(np.zeros(nknn))
            gainb_list.append(np.zeros(nknn))
    pa = np.concatenate(pa_list)
    pb = np.concatenate(pb_list)
    gain = np.concatenate(gain_list)
    gain_b = np.concatenate(gainb_list)
    ok = (st.CNT[pa] > 0) & (st.CNT[pb] > 0)
    pa, pb, gain, gain_b = pa[ok], pb[ok], gain[ok], gain_b[ok]
    if len(pa) == 0:
        return 0, 0.0, 0
    T, veto = _bucket_pair_terms(
        nd, st, bstore, P, pa, pb, gain, gain_b, openv,
        extra_tau=extra_tau, check_conflict_linked=check_conflict_linked
    )
    n_veto = int(veto.sum())
    if n_veto:
        keep = ~veto
        pa, pb = pa[keep], pb[keep]
        dF = T["dF"][keep]
        mbp = T["max_bp_pair"][keep]
    else:
        dF = T["dF"]
        mbp = T["max_bp_pair"]
    nm, tot = _apply_bucket_merges(nd, st, bstore, P, pa, pb, dF, mbp)
    if verbose and (nm > 0 or n_veto > 0):
        print(f"[bkt-merge] cands={len(pa)} (knn+{nknn} veto={n_veto}) merged={nm} dF={tot:.1f} ({time.time()-t0:.2f}s)",
              flush=True)
    return nm, tot, n_veto


# ----------------------------------------------------------------------------------------------
# Topology-aware atomic re-clustering, Soft-EM unimodality-proof fission, and reversible extraction
# ----------------------------------------------------------------------------------------------
def _inbin_linear_atoms(nd: E.NodeData, nodes: np.ndarray) -> List[np.ndarray]:
    m = len(nodes)
    if m == 0:
        return []
    pos_map = {int(u): i for i, u in enumerate(nodes)}
    edeg = np.zeros(2 * m, np.int32)
    epartner = np.full(2 * m, -1, np.int32)
    for i, u in enumerate(nodes):
        u_int = int(u)
        for s in range(2):
            e = 2 * u_int + s
            cnt = 0
            last_v = -1
            for j in range(nd.adj_ptr[e], nd.adj_ptr[e + 1]):
                if nd.adj_w[j] < 1.0:
                    continue
                ve = int(nd.adj_end[j])
                vi = pos_map.get(ve >> 1, -1)
                if vi >= 0 and vi != i:
                    cnt += 1
                    last_v = 2 * vi + (ve & 1)
            edeg[2 * i + s] = cnt
            if cnt == 1:
                epartner[2 * i + s] = last_v
    parent = np.arange(m, dtype=np.int32)

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for e in range(2 * m):
        if edeg[e] == 1:
            pe = int(epartner[e])
            if pe >= 0 and edeg[pe] == 1 and epartner[pe] == e:
                a, b = find(e >> 1), find(pe >> 1)
                if a != b:
                    parent[b] = a
    groups: Dict[int, List[int]] = {}
    for i in range(m):
        r = find(i)
        groups.setdefault(r, []).append(int(nodes[i]))
    return [np.array(v, dtype=np.int64) for v in groups.values()]


def _eval_sets_merge_df(nd: E.NodeData, P: E.Params, u1: np.ndarray, u2: np.ndarray,
                        in2_buf: Optional[np.ndarray] = None,
                        macro_fission: bool = False, use_rs: bool = False) -> Tuple[float, dict]:
    bp1, bp2 = float(nd.length[u1].sum()), float(nd.length[u2].sum())
    if bp1 < 1.0 or bp2 < 1.0:
        return -1e9, {}
    y1, e1 = nd.y[u1].sum(0), nd.E[u1].sum(0)
    y2, e2 = nd.y[u2].sum(0), nd.E[u2].sum(0)
    c1 = nd.tnf[u1].astype(np.float64).sum(0)
    c2 = nd.tnf[u2].astype(np.float64).sum(0)
    n1, n2 = float(c1.sum()), float(c2.sum())
    p1 = (c1 + P.tnf_a0 * nd.pglob) / (n1 + P.tnf_a0)
    p2 = (c2 + P.tnf_a0 * nd.pglob) / (n2 + P.tnf_a0)
    sp1, sp2 = np.sqrt(np.maximum(p1, 0.0)), np.sqrt(np.maximum(p2, 0.0))
    h2 = max(1.0 - float((sp1 * sp2).sum()), 0.0)
    mu0 = (E._vh(n1, P.tnf_a0, nd.h_c0, nd.h_c1, P.h_liso, P.h_floor)
           + E._vh(n2, P.tnf_a0, nd.h_c0, nd.h_c1, P.h_liso, P.h_floor))
    mu1 = mu0 + P.h_between
    d_gam = P.h_k * (h2 * (1.0 / mu0 - 1.0 / mu1) - math.log(mu1 / mu0))

    ce = 0.0
    both_e = False
    z1 = z2 = None
    if nd.emb_active:
        w1, w2 = float(nd.emb_w[u1].sum()), float(nd.emb_w[u2].sum())
        if w1 > 0.0 and w2 > 0.0:
            both_e = True
            z1 = (nd.emb_u[u1].astype(np.float64) * nd.emb_w[u1, None]).sum(0)
            z2 = (nd.emb_u[u2].astype(np.float64) * nd.emb_w[u2, None]).sum(0)
            z1 /= max(float(np.linalg.norm(z1)), 1e-9)
            z2 /= max(float(np.linalg.norm(z2)), 1e-9)
            ed = max(1.0 - float((z1 * z2).sum()), 0.0)
            emu0 = ((0.5 * nd.emb_c0) / (w1 + 500.0) + (0.5 * P.emb_c1) / (1.0 + w1 / P.h_liso)
                    + (0.5 * nd.emb_c0) / (w2 + 500.0) + (0.5 * P.emb_c1) / (1.0 + w2 / P.h_liso) + P.emb_floor)
            emu1 = emu0 + nd.emb_between
            ce = P.emb_k * (ed * (1.0 / emu0 - 1.0 / emu1) - math.log(emu1 / emu0))

    u1i = np.ascontiguousarray(u1, dtype=np.int64)
    u2i = np.ascontiguousarray(u2, dtype=np.int64)
    if len(nd.mk_id) == 0:
        m1 = np.zeros(nd.M, dtype=np.float64)
        m2 = np.zeros(nd.M, dtype=np.float64)
    elif _USE_NUMBA and nd.mk_ptr.dtype == np.int64 and nd.mk_id.dtype == np.int64 and nd.mk_w.dtype == np.float64:
        m1 = _nb_marker_vec(u1i, nd.mk_ptr, nd.mk_id, nd.mk_w, int(nd.M))
        m2 = _nb_marker_vec(u2i, nd.mk_ptr, nd.mk_id, nd.mk_w, int(nd.M))
    else:
        m1 = np.zeros(nd.M, dtype=np.float64)
        m2 = np.zeros(nd.M, dtype=np.float64)
        for u in u1i[nd.mk_ptr[u1i + 1] > nd.mk_ptr[u1i]]:
            for j in range(nd.mk_ptr[u], nd.mk_ptr[u + 1]):
                m1[nd.mk_id[j]] += nd.mk_w[j]
        for u in u2i[nd.mk_ptr[u2i + 1] > nd.mk_ptr[u2i]]:
            for j in range(nd.mk_ptr[u], nd.mk_ptr[u + 1]):
                m2[nd.mk_id[j]] += nd.mk_w[j]
    mab = m1 + m2
    thr = 1.0 + P.scg_slack
    dup1 = float(np.maximum(m1 - thr, 0.0).sum())
    dup2 = float(np.maximum(m2 - thr, 0.0).sum())
    dup12 = float(np.maximum(mab - thr, 0.0).sum())
    comb_bp = bp1 + bp2
    nbac = int((mab[nd.mk_is_bac] > 0.3).sum()) if nd.mk_is_bac.any() else 0
    nar = int((mab[nd.mk_is_ar] > 0.3).sum()) if nd.mk_is_ar.any() else 0
    is_euk = ((comb_bp > 5.0e6) & (nbac < 38) & (nar < 15)) or ((comb_bp > 3.0e6) & (nbac < 20) & (nar < 11))
    d_scg = max(E._scg_pot(dup12, P.gamma1, P.gamma) - E._scg_pot(dup1, P.gamma1, P.gamma)
                - E._scg_pot(dup2, P.gamma1, P.gamma), 0.0)
    cs = 0.0 if is_euk else d_scg

    in2 = in2_buf if in2_buf is not None else np.zeros(nd.n, bool)
    in2[u2i] = True
    if _USE_NUMBA and nd.adj_ptr.dtype == np.int64 and nd.adj_end.dtype == np.int64 and nd.adj_w.dtype == np.float64:
        is_br_u8 = getattr(nd, "_is_branched_u8", None)
        if is_br_u8 is None:
            is_br_u8 = _view_u8(nd.is_branched)
            try:
                nd._is_branched_u8 = is_br_u8
            except Exception:
                pass
        cut_all, gfa_uniq, gfa_br, pe_cut = _nb_cut_terms(
            u1i, _view_u8(in2), nd.adj_ptr, nd.adj_end, nd.adj_w, is_br_u8,
        )
    else:
        cut_all = 0.0
        gfa_uniq = 0.0
        gfa_br = 0.0
        pe_cut = 0.0
        for u in u1i:
            u_int = int(u)
            for side in range(2):
                e = 2 * u_int + side
                bw = bw_uniq = bw_br = bw_pe = 0.0
                for j in range(nd.adj_ptr[e], nd.adj_ptr[e + 1]):
                    v = nd.adj_end[j] >> 1
                    if in2[v]:
                        w = float(nd.adj_w[j])
                        if w > bw:
                            bw = w
                        if w >= 1.0:
                            if nd.is_branched[u_int] or nd.is_branched[v]:
                                if w > bw_br:
                                    bw_br = w
                            else:
                                if w > bw_uniq:
                                    bw_uniq = w
                        else:
                            if w > bw_pe:
                                bw_pe = w
                cut_all += bw
                gfa_uniq += bw_uniq
                gfa_br += bw_br
                pe_cut += bw_pe
    in2[u2i] = False

    lam1 = float(((y1 + 0.25) / np.maximum(e1, 1e-9)).sum()) * nd.kfrac
    lam2 = float(((y2 + 0.25) / np.maximum(e2, 1e-9)).sum()) * nd.kfrac
    b1 = min(P.beta0 + P.beta1 * lam1, P.beta_max)
    b2 = min(P.beta0 + P.beta1 * lam2, P.beta_max)

    if macro_fission:
        eff_cut = gfa_uniq + min(0.25 * gfa_br, 2.0) + min(0.35 * pe_cut, 2.5)
        clo = 2.0 * eff_cut
        clo_eff = min(clo, 6.0 + 1.5 * math.log1p(max(clo - 6.0, 0.0)))
    else:
        clo = 2.0 * cut_all
        clo_eff = min(clo, 6.0 + 2.0 * math.log1p(max(clo - 6.0, 0.0)))
    copen = -0.5 * (b1 + b2) * clo_eff

    min_bp = min(bp1, bp2)
    scale_ref = 1.5e5 if macro_fission else 1.0e6
    icap_scale = 1.0 + (min_bp / scale_ref) ** 2
    icap = (P.h_island_cap if cut_all > 0.0 else 3.0 * P.h_island_cap) * icap_scale
    if both_e:
        if P.bucket_fix_iso_cap:
            iso_cap = P.h_iso_cap * (1.0 + (min_bp / 3.0e5) ** 2) * (1.0 if cut_all > 0.0 else 2.5)
            e2_term = (iso_cap + 2.0 * ce) if ce < 0.0 else 1e9
        else:
            e2_term = P.h_iso_cap + 2.0 * ce
        c_seq = _smin2_scalar(_smin2_scalar(d_gam + ce, e2_term), icap)
    else:
        c_seq = _smin2_scalar(d_gam, icap)

    cd = float(_merge_depth_cost_fast(
        nd, P, np.array([0], np.int64), np.array([1], np.int64), np.stack([y1, y2]), np.stack([e1, e2]),
        np.array([float(max(len(u1), 1)), float(max(len(u2), 1))]), np.array([bp1, bp2]),
        np.array([icap]), np.array([-np.inf]), use_rs=use_rs,
    )[0])
    knn_pen = P.knn_tau if cut_all <= 0.0 else 0.0
    df = cd + c_seq + cs + copen - P.kappa + knn_pen
    return df, {"h2": h2, "d_gam": d_gam, "ce": ce, "c_seq": c_seq, "cd": cd, "cs": cs,
                "cut": cut_all, "gfa_uniq": gfa_uniq, "gfa_br": gfa_br, "pe_cut": pe_cut,
                "copen": copen, "is_euk": is_euk, "dup12": dup12, "sp1": sp1, "sp2": sp2,
                "z1": z1, "z2": z2}


def _set_stats(nd: E.NodeData, u: np.ndarray) -> tuple:
    """Per-set sums of one unitig set, computed with _eval_sets_merge_df's own expressions (same rows in the same
    order, same dtypes): (bp, y, e, c, n_tnf, w_emb, sz_emb, mk, cnt). A merged group's stats are recomputed from its
    concatenated rows, never added from sub-group stats, so no sum is re-associated (R2D R-B3: Efb full-precision
    exposures included)."""
    bp = float(nd.length[u].sum())
    y, e = nd.y[u].sum(0), nd.E[u].sum(0)
    c = nd.tnf[u].astype(np.float64).sum(0)
    n = float(c.sum())
    w = 0.0
    sz = None
    if nd.emb_active:
        w = float(nd.emb_w[u].sum())
        if w > 0.0:
            sz = (nd.emb_u[u].astype(np.float64) * nd.emb_w[u, None]).sum(0)
    ui = np.ascontiguousarray(u, dtype=np.int64)
    if len(nd.mk_id) == 0:
        m = np.zeros(nd.M, dtype=np.float64)
    elif _USE_NUMBA and nd.mk_ptr.dtype == np.int64 and nd.mk_id.dtype == np.int64 and nd.mk_w.dtype == np.float64:
        m = _nb_marker_vec(ui, nd.mk_ptr, nd.mk_id, nd.mk_w, int(nd.M))
    else:
        m = np.zeros(nd.M, dtype=np.float64)
        for uu in ui[nd.mk_ptr[ui + 1] > nd.mk_ptr[ui]]:
            for j in range(nd.mk_ptr[uu], nd.mk_ptr[uu + 1]):
                m[nd.mk_id[j]] += nd.mk_w[j]
    return (bp, y, e, c, n, w, sz, m, int(len(u)))


def _eval_sets_merge_df_stats(
    nd: E.NodeData, P: E.Params,
    u1: np.ndarray, s1: tuple,
    u2: np.ndarray, s2: tuple,
    in2_buf: Optional[np.ndarray] = None,
    macro_fission: bool = False,
    use_rs: bool = False,
) -> Tuple[float, dict]:
    """_eval_sets_merge_df(u1, u2) from s1 = _set_stats(nd, u1) and s2 = _set_stats(nd, u2): the same arithmetic on
    the same per-set sums, so the result is bit-identical; only the cut terms still walk u1's adjacency."""
    bp1, y1, e1, c1, n1, w1, sz1, m1, cnt1 = s1
    bp2, y2, e2, c2, n2, w2, sz2, m2, cnt2 = s2
    if bp1 < 1.0 or bp2 < 1.0:
        return -1e9, {}
    p1 = (c1 + P.tnf_a0 * nd.pglob) / (n1 + P.tnf_a0)
    p2 = (c2 + P.tnf_a0 * nd.pglob) / (n2 + P.tnf_a0)
    sp1, sp2 = np.sqrt(np.maximum(p1, 0.0)), np.sqrt(np.maximum(p2, 0.0))
    h2 = max(1.0 - float((sp1 * sp2).sum()), 0.0)
    mu0 = (E._vh(n1, P.tnf_a0, nd.h_c0, nd.h_c1, P.h_liso, P.h_floor)
           + E._vh(n2, P.tnf_a0, nd.h_c0, nd.h_c1, P.h_liso, P.h_floor))
    mu1 = mu0 + P.h_between
    d_gam = P.h_k * (h2 * (1.0 / mu0 - 1.0 / mu1) - math.log(mu1 / mu0))

    ce = 0.0
    both_e = False
    z1 = z2 = None
    if nd.emb_active and w1 > 0.0 and w2 > 0.0:
        both_e = True
        z1 = sz1 / max(float(np.linalg.norm(sz1)), 1e-9)
        z2 = sz2 / max(float(np.linalg.norm(sz2)), 1e-9)
        ed = max(1.0 - float((z1 * z2).sum()), 0.0)
        emu0 = ((0.5 * nd.emb_c0) / (w1 + 500.0) + (0.5 * P.emb_c1) / (1.0 + w1 / P.h_liso)
                + (0.5 * nd.emb_c0) / (w2 + 500.0) + (0.5 * P.emb_c1) / (1.0 + w2 / P.h_liso) + P.emb_floor)
        emu1 = emu0 + nd.emb_between
        ce = P.emb_k * (ed * (1.0 / emu0 - 1.0 / emu1) - math.log(emu1 / emu0))

    u1i = np.ascontiguousarray(u1, dtype=np.int64)
    u2i = np.ascontiguousarray(u2, dtype=np.int64)
    mab = m1 + m2
    thr = 1.0 + P.scg_slack
    dup1 = float(np.maximum(m1 - thr, 0.0).sum())
    dup2 = float(np.maximum(m2 - thr, 0.0).sum())
    dup12 = float(np.maximum(mab - thr, 0.0).sum())
    comb_bp = bp1 + bp2
    nbac = int((mab[nd.mk_is_bac] > 0.3).sum()) if nd.mk_is_bac.any() else 0
    nar = int((mab[nd.mk_is_ar] > 0.3).sum()) if nd.mk_is_ar.any() else 0
    is_euk = ((comb_bp > 5.0e6) & (nbac < 38) & (nar < 15)) or ((comb_bp > 3.0e6) & (nbac < 20) & (nar < 11))
    d_scg = max(E._scg_pot(dup12, P.gamma1, P.gamma) - E._scg_pot(dup1, P.gamma1, P.gamma)
                - E._scg_pot(dup2, P.gamma1, P.gamma), 0.0)
    cs = 0.0 if is_euk else d_scg

    in2 = in2_buf if in2_buf is not None else np.zeros(nd.n, bool)
    in2[u2i] = True
    if _USE_NUMBA and nd.adj_ptr.dtype == np.int64 and nd.adj_end.dtype == np.int64 and nd.adj_w.dtype == np.float64:
        is_br_u8 = getattr(nd, "_is_branched_u8", None)
        if is_br_u8 is None:
            is_br_u8 = _view_u8(nd.is_branched)
            try:
                nd._is_branched_u8 = is_br_u8
            except Exception:
                pass
        cut_all, gfa_uniq, gfa_br, pe_cut = _nb_cut_terms(
            u1i, _view_u8(in2), nd.adj_ptr, nd.adj_end, nd.adj_w, is_br_u8,
        )
    else:
        cut_all = 0.0
        gfa_uniq = 0.0
        gfa_br = 0.0
        pe_cut = 0.0
        for u in u1i:
            u_int = int(u)
            for side in range(2):
                e = 2 * u_int + side
                bw = bw_uniq = bw_br = bw_pe = 0.0
                for j in range(nd.adj_ptr[e], nd.adj_ptr[e + 1]):
                    v = nd.adj_end[j] >> 1
                    if in2[v]:
                        w = float(nd.adj_w[j])
                        if w > bw:
                            bw = w
                        if w >= 1.0:
                            if nd.is_branched[u_int] or nd.is_branched[v]:
                                if w > bw_br:
                                    bw_br = w
                            else:
                                if w > bw_uniq:
                                    bw_uniq = w
                        else:
                            if w > bw_pe:
                                bw_pe = w
                cut_all += bw
                gfa_uniq += bw_uniq
                gfa_br += bw_br
                pe_cut += bw_pe
    in2[u2i] = False

    lam1 = float(((y1 + 0.25) / np.maximum(e1, 1e-9)).sum()) * nd.kfrac
    lam2 = float(((y2 + 0.25) / np.maximum(e2, 1e-9)).sum()) * nd.kfrac
    b1 = min(P.beta0 + P.beta1 * lam1, P.beta_max)
    b2 = min(P.beta0 + P.beta1 * lam2, P.beta_max)

    if macro_fission:
        eff_cut = gfa_uniq + min(0.25 * gfa_br, 2.0) + min(0.35 * pe_cut, 2.5)
        clo = 2.0 * eff_cut
        clo_eff = min(clo, 6.0 + 1.5 * math.log1p(max(clo - 6.0, 0.0)))
    else:
        clo = 2.0 * cut_all
        clo_eff = min(clo, 6.0 + 2.0 * math.log1p(max(clo - 6.0, 0.0)))
    copen = -0.5 * (b1 + b2) * clo_eff

    min_bp = min(bp1, bp2)
    scale_ref = 1.5e5 if macro_fission else 1.0e6
    icap_scale = 1.0 + (min_bp / scale_ref) ** 2
    icap = (P.h_island_cap if cut_all > 0.0 else 3.0 * P.h_island_cap) * icap_scale
    if both_e:
        if P.bucket_fix_iso_cap:
            iso_cap = P.h_iso_cap * (1.0 + (min_bp / 3.0e5) ** 2) * (1.0 if cut_all > 0.0 else 2.5)
            e2_term = (iso_cap + 2.0 * ce) if ce < 0.0 else 1e9
        else:
            e2_term = P.h_iso_cap + 2.0 * ce
        c_seq = _smin2_scalar(_smin2_scalar(d_gam + ce, e2_term), icap)
    else:
        c_seq = _smin2_scalar(d_gam, icap)

    cd = float(_merge_depth_cost_fast(
        nd, P, np.array([0], np.int64), np.array([1], np.int64), np.stack([y1, y2]), np.stack([e1, e2]),
        np.array([float(max(cnt1, 1)), float(max(cnt2, 1))]), np.array([bp1, bp2]),
        np.array([icap]), np.array([-np.inf]), use_rs=use_rs,
    )[0])
    knn_pen = P.knn_tau if cut_all <= 0.0 else 0.0
    df = cd + c_seq + cs + copen - P.kappa + knn_pen
    return df, {"h2": h2, "d_gam": d_gam, "ce": ce, "c_seq": c_seq, "cd": cd, "cs": cs,
                "cut": cut_all, "gfa_uniq": gfa_uniq, "gfa_br": gfa_br, "pe_cut": pe_cut,
                "copen": copen, "is_euk": is_euk, "dup12": dup12, "sp1": sp1, "sp2": sp2,
                "z1": z1, "z2": z2}


def _recluster_bin_to_bucket(nd: E.NodeData, P: E.Params, nodes: np.ndarray,
                             rng: np.random.Generator, rs=None) -> Tuple[Optional[PolymerBucket], List[np.ndarray], np.ndarray, Optional[dict]]:
    """Re-cluster a bin's private unitigs along linear GFA chains into K atomic sub-cores.
    Returns (PolymerBucket or None, u_groups, short_nodes, atom_stats_dict for Soft-EM bimodality test)."""
    atoms = rs.inbin_linear_atoms(nodes) if (rs is not None and rs.has_bucket_kernels()) else _inbin_linear_atoms(nd, nodes)
    atom_bp = np.array([float(nd.length[a].sum()) for a in atoms], dtype=np.float64)
    core_ids = [i for i, bp in enumerate(atom_bp) if bp >= 1000.0]
    short_ids = [i for i, bp in enumerate(atom_bp) if bp < 1000.0]
    short_nodes = np.concatenate([atoms[i] for i in short_ids]) if short_ids else np.zeros(0, np.int64)
    if len(core_ids) < 10:
        return None, [], short_nodes, None
    core_atoms = [atoms[i] for i in core_ids]
    cbps = np.array([atom_bp[i] for i in core_ids], dtype=np.float64)
    tot_core_bp = float(cbps.sum())
    if tot_core_bp < 120000.0:
        return None, [], short_nodes, None

    m = len(core_atoms)
    alens = np.fromiter((len(a) for a in core_atoms), dtype=np.int64, count=m)
    aoffs = np.empty(m, dtype=np.int64)
    aoffs[0] = 0
    if m > 1:
        np.cumsum(alens[:-1], out=aoffs[1:])
    all_u = np.concatenate(core_atoms)
    C_a = np.add.reduceat(nd.tnf[all_u].astype(np.float64), aoffs, axis=0)
    N_a = C_a.sum(1)
    SY_a = np.add.reduceat(nd.y[all_u], aoffs, axis=0)
    SE_a = np.add.reduceat(nd.E[all_u], aoffs, axis=0)
    NS_a = alens.astype(np.float64)
    if nd.emb_active:
        wall = nd.emb_w[all_u]
        SW_a = np.add.reduceat(wall, aoffs)
        SZ_a = np.add.reduceat(nd.emb_u[all_u].astype(np.float64) * wall[:, None], aoffs, axis=0)
        SZ_a[SW_a <= 0.0] = 0.0
    else:
        SZ_a = np.zeros((m, 1), np.float64)
        SW_a = np.zeros(m, np.float64)
    MK_a = np.zeros((m, nd.M), np.float64)
    if len(nd.mk_id):
        nmk_u = nd.mk_ptr[all_u + 1] - nd.mk_ptr[all_u]
        if nmk_u.any():
            atom_of_u = np.repeat(np.arange(m, dtype=np.int64), alens)
            has_m = np.flatnonzero(nmk_u)
            for idx_u in has_m:
                u = int(all_u[idx_u])
                ai = int(atom_of_u[idx_u])
                for j in range(nd.mk_ptr[u], nd.mk_ptr[u + 1]):
                    MK_a[ai, nd.mk_id[j]] += nd.mk_w[j]

    P_a = (C_a + P.tnf_a0 * nd.pglob[None, :]) / (N_a[:, None] + P.tnf_a0)
    SP_a = np.sqrt(np.maximum(P_a, 0.0))
    feats = [SP_a * math.sqrt(2.0)]
    if nd.emb_active:
        nrm = np.linalg.norm(SZ_a, axis=1, keepdims=True)
        Zh_a = np.where((SW_a > 0.0)[:, None] & (nrm > 1e-9), SZ_a / np.maximum(nrm, 1e-9), 0.0)
        feats.append(Zh_a * 0.40)
    else:
        Zh_a = np.zeros((m, 1), np.float64)
    ld = np.log((SY_a + 0.25) / np.maximum(SE_a, 1e-9))
    ld_sd = np.sqrt(1.0 / (SY_a + 0.5) + P.alpha / np.maximum(NS_a[:, None], 1.0) + P.sys_depth ** 2)
    d_wt = (0.045 / np.maximum(ld_sd, 0.15)) if nd.S == 1 else (0.08 / max(P.sys_depth, 0.05))
    feats.append(ld * d_wt)
    X = np.concatenate(feats, axis=1)
    W = np.minimum(cbps, 50000.0)

    K = min(int(P.bucket_k_max), max(2, int(tot_core_bp / 250000.0) + 1), m // 4)
    K = max(2, min(K, int(P.bucket_k_max)))

    centers = []
    tot_mk = MK_a.sum(0)
    dup = float(np.maximum(tot_mk - (1.0 + P.scg_slack), 0.0).sum())
    if dup >= 1.5:
        best_d = -1.0
        best_pair = None
        for mid in np.where(tot_mk > 1.0 + P.scg_slack)[0]:
            hits = np.where(MK_a[:, mid] >= 0.4)[0]
            if len(hits) < 2:
                continue
            for i1 in range(min(len(hits), 6)):
                for i2 in range(i1 + 1, min(len(hits), 6)):
                    d2 = float(((X[hits[i1]] - X[hits[i2]]) ** 2).sum())
                    if d2 > best_d:
                        best_d = d2
                        best_pair = (int(hits[i1]), int(hits[i2]))
        if best_pair is not None:
            centers.append(X[best_pair[0]].copy())
            centers.append(X[best_pair[1]].copy())
    if not centers:
        mu = (X * W[:, None]).sum(0) / W.sum()
        Xc = X - mu
        v = np.ones(X.shape[1], np.float64)
        v /= max(float(np.linalg.norm(v)), 1e-12)
        for _ in range(10):
            v = Xc.T @ (W * (Xc @ v))
            nrm = float(np.linalg.norm(v))
            if nrm < 1e-12:
                break
            v /= nrm
        proj = Xc @ v
        centers.append(X[int(np.argmin(proj))].copy())
        centers.append(X[int(np.argmax(proj))].copy())
    if len(centers) < K:
        min_d2 = np.min([((X - c[None, :]) ** 2).sum(1) for c in centers], axis=0)
        while len(centers) < K:
            wd2 = min_d2 * W
            if float(wd2.sum()) <= 1e-12:
                break
            c_new = X[int(np.argmax(wd2))].copy()
            centers.append(c_new)
            if len(centers) < K:
                min_d2 = np.minimum(min_d2, ((X - c_new[None, :]) ** 2).sum(1))

    C_km = np.stack(centers, axis=0)
    Keff = len(C_km)
    lab = np.zeros(m, np.int32)
    x2 = (X * X).sum(1, keepdims=True)
    for it in range(18):
        c2 = (C_km * C_km).sum(1)[None, :]
        d2 = np.maximum(x2 + c2 - 2.0 * (X @ C_km.T), 0.0)
        nlab = np.argmin(d2, axis=1).astype(np.int32)
        if it > 0 and np.array_equal(nlab, lab):
            break
        lab = nlab
        for k in range(Keff):
            mk_ = lab == k
            if mk_.any():
                C_km[k] = (X[mk_] * W[mk_, None]).sum(0) / W[mk_].sum()

    u_groups: List[np.ndarray] = []
    atom_groups: List[np.ndarray] = []
    C_l, N_l, SP_l, SZ_l, SW_l, Zh_l, SY_l, SE_l, NS_l, BP_l, MK_l = ([] for _ in range(11))
    for k in range(Keff):
        ids = np.where(lab == k)[0]
        if len(ids) == 0:
            continue
        ck = C_a[ids].sum(0)
        nk = float(ck.sum())
        pk = (ck + P.tnf_a0 * nd.pglob) / (nk + P.tnf_a0)
        spk = np.sqrt(np.maximum(pk, 0.0)).astype(np.float32)
        szk = SZ_a[ids].sum(0)
        swk = float(SW_a[ids].sum())
        if nd.emb_active and swk > 0.0:
            nrm = float(np.linalg.norm(szk))
            zhk = (szk / nrm).astype(np.float32) if nrm > 1e-9 else np.zeros(szk.shape, np.float32)
        else:
            zhk = np.zeros(szk.shape, np.float32)
        u_groups.append(np.concatenate([core_atoms[i] for i in ids]))
        atom_groups.append(ids)
        C_l.append(ck); N_l.append(nk); SP_l.append(spk)
        SZ_l.append(szk); SW_l.append(swk); Zh_l.append(zhk)
        SY_l.append(SY_a[ids].sum(0)); SE_l.append(SE_a[ids].sum(0))
        NS_l.append(float(NS_a[ids].sum())); BP_l.append(float(cbps[ids].sum()))
        MK_l.append(MK_a[ids].sum(0))
    if len(BP_l) < 2:
        return None, u_groups, short_nodes, None
    bkt = PolymerBucket(
        C=np.stack(C_l), N=np.array(N_l), SP=np.stack(SP_l),
        SZ=np.stack(SZ_l), SW=np.array(SW_l), Zh=np.stack(Zh_l),
        SY=np.stack(SY_l), SE=np.stack(SE_l), NS=np.array(NS_l),
        BP=np.array(BP_l), MK=np.stack(MK_l), atoms=u_groups,
    )
    astats = {"SP_a": SP_a, "Zh_a": Zh_a, "SW_a": SW_a, "SY_a": SY_a, "SE_a": SE_a,
              "W": W, "atom_groups": atom_groups}
    return bkt, u_groups, short_nodes, astats


def _assign_short_by_graph_then_tnf(nd: E.NodeData, P: E.Params, short_nodes: np.ndarray,
                                    u1: np.ndarray, u2: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    if len(short_nodes) == 0:
        return u1, u2
    side_of = np.zeros(nd.n, np.int8)
    side_of[u1] = 1
    side_of[u2] = 2
    c1 = nd.tnf[u1].astype(np.float64).sum(0)
    c2 = nd.tnf[u2].astype(np.float64).sum(0)
    sp1 = np.sqrt((c1 + P.tnf_a0 * nd.pglob) / (c1.sum() + P.tnf_a0))
    sp2 = np.sqrt((c2 + P.tnf_a0 * nd.pglob) / (c2.sum() + P.tnf_a0))
    ld1 = np.log((nd.y[u1].sum(0) + 0.25) / np.maximum(nd.E[u1].sum(0), 1e-9))
    ld2 = np.log((nd.y[u2].sum(0) + 0.25) / np.maximum(nd.E[u2].sum(0), 1e-9))
    sn_i64 = np.ascontiguousarray(short_nodes, dtype=np.int64)
    if _USE_NUMBA and nd.adj_ptr.dtype == np.int64 and nd.adj_end.dtype == np.int64 and nd.adj_w.dtype == np.float64:
        _nb_short_vote(sn_i64, side_of, nd.adj_ptr, nd.adj_end, nd.adj_w)
    else:
        for _ in range(2):
            changed = False
            for u in sn_i64:
                u_int = int(u)
                if side_of[u_int] != 0:
                    continue
                w1 = w2 = 0.0
                for s in range(2):
                    e = 2 * u_int + s
                    for j in range(nd.adj_ptr[e], nd.adj_ptr[e + 1]):
                        sv = side_of[nd.adj_end[j] >> 1]
                        if sv == 1:
                            w1 += float(nd.adj_w[j])
                        elif sv == 2:
                            w2 += float(nd.adj_w[j])
                if w1 > w2:
                    side_of[u_int] = 1; changed = True
                elif w2 > w1:
                    side_of[u_int] = 2; changed = True
            if not changed:
                break
    rem = short_nodes[side_of[short_nodes] == 0]
    if len(rem):
        d1 = (1.0 - (nd.sp_u[rem].astype(np.float64) @ sp1))
        d2 = (1.0 - (nd.sp_u[rem].astype(np.float64) @ sp2))
        ldr = np.log((nd.y[rem] + 0.25) / np.maximum(nd.E[rem], 1e-9))
        dw = 0.015 if nd.S == 1 else 0.04
        d1 = d1 + dw * ((ldr - ld1[None, :]) ** 2).mean(1)
        d2 = d2 + dw * ((ldr - ld2[None, :]) ** 2).mean(1)
        side_of[rem] = np.where(d1 <= d2, 1, 2)
    s1 = short_nodes[side_of[short_nodes] == 1]
    s2 = short_nodes[side_of[short_nodes] == 2]
    return np.concatenate([u1, s1]), np.concatenate([u2, s2])


def break_and_extract_round(nd: E.NodeData, st: E.State, bstore: Optional[BucketStore], P: E.Params,
                            rng: np.random.Generator, verbose: bool = True, rs=None) -> Tuple[int, int]:
    """Re-cluster large bins into topology-aware Signature Buckets, then:
    (1) Recursive agglomerative K->2 soup fission GATED BY SOFT-EM BIMODALITY / SCG-DUP / DEPTH-BIMODALITY
        so unimodal single genomes (bacteria or eukaryotes with GC gradients) NEVER over-split;
    (2) Reversible Sub-Core Extraction: ONLY extract a sub-core that genuinely does NOT fit its
        current bin (df_stay > 0 or SCG-relieving) into a strongly matching external bin B!
    """
    t0 = time.time()
    use_rs = (rs is not None and rs.has_bucket_kernels())
    full_summary_synced = False
    if use_rs:
        rs.copy_z_to(st)
        rs.copy_bp_cnt_ns_sn(st)
    free_arr = np.flatnonzero(st.CNT == 0)
    n_free = int(len(free_arr))
    pidx = _PrivIndex(st)
    in2_buf = np.zeros(nd.n, bool)
    n_split = 0
    n_ext = 0
    bin_reclust: Dict[int, Tuple[PolymerBucket, List[np.ndarray], np.ndarray]] = {}

    # ---- Pass A: Recursive K->2 Soup Fission with Soft-EM Unimodality Protection ----
    queue = [int(a) for a in np.where((st.CNT > 0) & (st.BP >= P.bucket_break_min_bp))[0]]
    queue.sort(key=lambda a: -float(st.BP[a]))
    depth_of = {a: 0 for a in queue}
    r_nb = 1.0 / max(P.alpha + P.sys_depth ** 2, 1e-6)
    while queue and n_free > 0:
        A = queue.pop(0)
        if st.CNT[A] == 0 or depth_of.get(A, 0) >= 4:
            continue
        nodes = pidx.get(A)
        if len(nodes) < 20 or float(nd.length[nodes].sum()) < P.bucket_break_min_bp:
            continue
        bkt, u_groups, short_nodes, astats = _recluster_bin_to_bucket(nd, P, nodes, rng, rs=rs)
        if bkt is None or bkt.K < 2:
            continue
        if use_rs:
            rs.bucket_set(A, bkt)
        else:
            bstore.set_bucket(A, bkt)
        bin_reclust[A] = (bkt, u_groups, short_nodes)

        groups = [g.copy() for g in u_groups]
        agroups = [ag.copy() for ag in astats["atom_groups"]]
        # Exact df cache: a pair's df depends only on its two groups' rows, so unchanged pairs keep their value and
        # each merge evaluates only the new group's pairs (O(K^2) evaluations instead of O(K^3)). Group stats come
        # from _set_stats on the group's own rows (recomputed after each merge), so every df is bit-identical to
        # _eval_sets_merge_df(groups[i], groups[j]).
        g_stats = [_set_stats(nd, g) for g in groups] if len(groups) > 2 else []
        gids = list(range(len(groups)))
        next_gid = len(groups)
        df_cache: Dict[Tuple[int, int], float] = {}
        while len(groups) > 2:
            best_df = 1e18
            best_pair = (0, 1)
            ng = len(groups)
            for i in range(ng):
                gi = gids[i]
                for j in range(i + 1, ng):
                    key = (gi, gids[j])
                    df_ij = df_cache.get(key)
                    if df_ij is None:
                        df_ij, _ = _eval_sets_merge_df_stats(nd, P, groups[i], g_stats[i], groups[j], g_stats[j],
                                                             in2_buf=in2_buf, macro_fission=True, use_rs=use_rs)
                        df_cache[key] = df_ij
                    if df_ij < best_df:
                        best_df = df_ij
                        best_pair = (i, j)
            i, j = best_pair
            groups[i] = np.concatenate([groups[i], groups[j]])
            agroups[i] = np.concatenate([agroups[i], agroups[j]])
            groups.pop(j)
            agroups.pop(j)
            g_stats.pop(j)
            gids.pop(j)
            gids[i] = next_gid
            next_gid += 1
            if len(groups) > 2:
                g_stats[i] = _set_stats(nd, groups[i])

        u1_core, u2_core = groups[0], groups[1]
        if (nd.length[u1_core].sum() < P.bucket_break_min_child_bp * 0.5
                or nd.length[u2_core].sum() < P.bucket_break_min_child_bp * 0.5):
            continue
        u1, u2 = _assign_short_by_graph_then_tnf(nd, P, short_nodes, u1_core, u2_core)
        bp1, bp2 = float(nd.length[u1].sum()), float(nd.length[u2].sum())
        if bp1 < P.bucket_break_min_child_bp or bp2 < P.bucket_break_min_child_bp:
            continue
        df_split, info = _eval_sets_merge_df(nd, P, u1, u2, in2_buf=in2_buf, macro_fission=True, use_rs=use_rs)
        if df_split <= P.bucket_break_min_df:
            continue

        # ---- Soft-EM Unimodality / Valley Verification (kills k-means PC1 selection bias!) ----
        m_a = len(astats["W"])
        init_side = np.zeros(m_a, bool)
        init_side[agroups[1]] = True
        # 1. TNF 1-D projection onto split direction v_tnf = sp2 - sp1
        v_tnf = info["sp2"] - info["sp1"]
        vn = float(np.linalg.norm(v_tnf))
        tnf_llr, tnf_d = 0.0, 0.0
        if vn > 1e-9:
            proj_tnf = astats["SP_a"] @ (v_tnf / vn)
            tnf_llr, tnf_d, _ = _soft_em_1d_bimodality(proj_tnf, astats["W"], init_side)
        # 2. UEMB 1-D projection onto split direction v_emb = z2 - z1 (when emb_active)
        emb_llr, emb_d = 0.0, 0.0
        if nd.emb_active and info["z1"] is not None and info["z2"] is not None:
            v_emb = info["z2"] - info["z1"]
            en = float(np.linalg.norm(v_emb))
            ok_e = astats["SW_a"] > 0.0
            if en > 1e-9 and ok_e.sum() >= 12:
                proj_emb = astats["Zh_a"][ok_e] @ (v_emb / en)
                emb_llr, emb_d, _ = _soft_em_1d_bimodality(proj_emb, astats["W"][ok_e], init_side[ok_e])
        # 3. Soft-EM NB2 depth mixture check (exact same test as engine.py completion_round!)
        dep_mix = 0.0
        if info["cd"] >= 8.0:
            dep_mix = float(_rb.rust_mix_depth_gain(astats["SY_a"], astats["SE_a"], ~init_side, r_nb, 25) if use_rs else E._mix_depth_gain(astats["SY_a"], astats["SE_a"], ~init_side, r_nb, 25))

        # Proof of TRUE multimodality (NOT a unimodal single genome cut down the middle!):
        scg_proof = info["cs"] >= 12.0
        dep_proof = (info["cd"] >= 10.0) and (dep_mix >= 8.0)
        tnf_valley = (tnf_d >= 2.35) and (tnf_llr >= 10.0) and (info["h2"] >= 0.008)
        emb_valley = (emb_d >= 2.50) and (emb_llr >= 12.0) and (info["ce"] >= 6.0) and (not info.get("is_euk", False))
        # On sparse-SCG eukaryotes, require substantial minor fraction (>=8%) + strong valley or bimodal depth
        # (spares single anomalous-GC eukaryotic chromosomes like O. tauri chr19 while still splitting two-species soups!)
        if P.bucket_protect_euk and info.get("is_euk", False):
            min_frac = min(bp1, bp2) / max(bp1 + bp2, 1.0)
            if min_frac < 0.08:
                continue
            if not (dep_proof or (tnf_d >= 2.8 and tnf_llr >= 15.0 and info["h2"] >= 0.015)):
                continue
        else:
            if not (scg_proof or dep_proof or tnf_valley or emb_valley):
                continue

        B = int(free_arr[n_free - 1])
        n_free -= 1
        st.z1[u2] = B
        st.z2[u2] = -1
        pidx.over[A] = nodes[st.z1[nodes] == A]
        pidx.over[B] = nodes[st.z1[nodes] == B]
        if use_rs:
            rs.bucket_remove(A)
        else:
            bstore.buckets.pop(A, None)
        bin_reclust.pop(A, None)
        n_split += 1
        d_next = depth_of.get(A, 0) + 1
        if bp1 >= P.bucket_break_min_bp:
            depth_of[A] = d_next
            queue.append(A)
        if bp2 >= P.bucket_break_min_bp:
            depth_of[B] = d_next
            queue.append(B)
        if verbose:
            print(f"[bkt-split] {A} ({(bp1+bp2)/1e6:.2f}M) -> {A}({bp1/1e6:.2f}M)+{B}({bp2/1e6:.2f}M) "
                  f"dF={df_split:+.1f} H2={info['h2']:.4f} cs={info['cs']:+.1f} cd={info['cd']:+.1f} "
                  f"tnfD={tnf_d:.2f}(llr={tnf_llr:.1f}) embD={emb_d:.2f}(llr={emb_llr:.1f}) depMix={dep_mix:.1f}",
                  flush=True)

    if n_split > 0:
        if use_rs:
            rs.sync_z_from_py(st.z1, st.z2, recompute=True)
            rs.bucket_sync_singletons()
            if bin_reclust:
                rs.copy_summary_to(st)
                full_summary_synced = True
            else:
                rs.copy_z_to(st)
                rs.copy_bp_cnt_ns_sn(st)
        else:
            E.recompute_stats(nd, st, P)
            bstore.sync_singletons(st)

    # ---- Pass B: Reversible Sub-Core Extraction (ONLY pull misplaced sub-cores with df_stay > 0!) ----
    ext_bins = np.where((st.CNT > 0) & (st.BP >= 60000.0))[0]
    if len(ext_bins) >= 2 and bin_reclust:
        if use_rs and not full_summary_synced:
            rs.copy_summary_to(st)
            full_summary_synced = True
        pidx_b = _PrivIndex(st) if n_split > 0 else pidx
        ext_SP = (rs.copy_spg_rows(ext_bins) if use_rs else st.SPg[ext_bins]).astype(np.float64)
        ext_ld = np.log((st.SY[ext_bins] + 0.25) / np.maximum(st.SE[ext_bins], 1e-9))
        touched = set()
        for A, (bkt, u_groups, short_nodes) in list(bin_reclust.items()):
            if A in touched or st.CNT[A] == 0 or bkt.K < 2:
                continue
            for k in range(bkt.K):
                sk = u_groups[k]
                bp_sk = float(nd.length[sk].sum())
                if bp_sk < 35000.0 or (st.BP[A] - bp_sk) < 100000.0:
                    continue
                u_rest = np.concatenate([u_groups[j] for j in range(bkt.K) if j != k])
                df_stay, info_s = _eval_sets_merge_df(nd, P, u_rest, sk, in2_buf=in2_buf, macro_fission=False)
                # CRITICAL GUARD: only extract a sub-core that actually DOES NOT FIT inside A
                # (df_stay > 0.0 under exact free energy, OR relieves real SCG duplication in A)!
                if df_stay <= 0.0 and info_s.get("cs", 0.0) < 5.0:
                    continue
                h2_e = np.maximum(1.0 - (ext_SP @ bkt.SP[k].astype(np.float64)), 0.0)
                ld_k = np.log((bkt.SY[k] + 0.25) / np.maximum(bkt.SE[k], 1e-9))
                dd_e = ((ext_ld - ld_k[None, :]) ** 2).mean(1) * 0.04
                top_loc = np.argsort(h2_e + dd_e)[:6]
                best_B = -1
                best_gain = 0.0
                best_join = 0.0
                for loc in top_loc:
                    B = int(ext_bins[loc])
                    if B == A or B in touched or st.CNT[B] == 0:
                        continue
                    if st.BP[B] + bp_sk > P.max_genome_bp_euk:
                        continue
                    uB = pidx_b.get(B)
                    if len(uB) == 0:
                        continue
                    df_join, info_j = _eval_sets_merge_df(nd, P, uB, sk, in2_buf=in2_buf, macro_fission=False)
                    if df_join >= -3.0 or info_j.get("cs", 0.0) > 2.5:
                        continue
                    gain_move = df_stay - df_join
                    if gain_move > P.bucket_extract_min_df and gain_move > best_gain:
                        bB = None
                        if use_rs:
                            raw_b = rs.bucket_get_raw(B)
                            if raw_b is not None:
                                bB = PolymerBucket(C=raw_b[0], N=raw_b[1], SP=raw_b[2], SZ=raw_b[3], SW=raw_b[4], Zh=raw_b[5], SY=raw_b[6], SE=raw_b[7], NS=raw_b[8], BP=raw_b[9], MK=raw_b[10])
                        elif B in bstore.buckets:
                            bB = bstore.buckets[B]
                        if bB is not None:
                            b_sk = PolymerBucket(
                                C=bkt.C[k:k + 1], N=bkt.N[k:k + 1], SP=bkt.SP[k:k + 1],
                                SZ=bkt.SZ[k:k + 1], SW=bkt.SW[k:k + 1], Zh=bkt.Zh[k:k + 1],
                                SY=bkt.SY[k:k + 1], SE=bkt.SE[k:k + 1], NS=bkt.NS[k:k + 1],
                                BP=bkt.BP[k:k + 1], MK=bkt.MK[k:k + 1],
                            )
                            _, _, mat = _subcore_pair_cost(nd, P, bB, b_sk, linked=(info_j.get("cut", 0.0) > 0.0))
                            if float(mat.max()) > P.bucket_conflict_veto:
                                continue
                        best_B = B
                        best_gain = gain_move
                        best_join = df_join
                if best_B >= 0:
                    move_nodes = sk
                    if len(short_nodes):
                        in_sk = np.zeros(nd.n, bool); in_sk[sk] = True
                        in_rest = np.zeros(nd.n, bool); in_rest[u_rest] = True
                        extra_s = []
                        for su in short_nodes:
                            su_i = int(su)
                            if st.z1[su_i] != A:
                                continue
                            ws = wr = 0.0
                            for s in range(2):
                                e = 2 * su_i + s
                                for j in range(nd.adj_ptr[e], nd.adj_ptr[e + 1]):
                                    v = nd.adj_end[j] >> 1
                                    if in_sk[v]:
                                        ws += float(nd.adj_w[j])
                                    elif in_rest[v]:
                                        wr += float(nd.adj_w[j])
                            if ws > 0.0 and ws > wr:
                                extra_s.append(su_i)
                        if extra_s:
                            move_nodes = np.concatenate([sk, np.array(extra_s, dtype=np.int64)])
                    st.z1[move_nodes] = best_B
                    st.z2[move_nodes] = -1
                    if use_rs:
                        rs.bucket_remove(A)
                        rs.bucket_remove(best_B)
                    else:
                        bstore.buckets.pop(A, None)
                        bstore.buckets.pop(best_B, None)
                    touched.add(A)
                    touched.add(best_B)
                    n_ext += 1
                    if verbose:
                        print(f"[bkt-extract] subcore({nd.length[move_nodes].sum()/1e3:.0f}kb) {A} -> {best_B} "
                              f"dF_stay={df_stay:+.1f} dF_join={best_join:+.1f} gain={best_gain:+.1f}", flush=True)
                    break

        if n_ext > 0:
            if use_rs:
                rs.sync_z_from_py(st.z1, st.z2, recompute=True)
                rs.bucket_sync_singletons()
                rs.copy_z_to(st)
                rs.copy_bp_cnt_ns_sn(st)
            else:
                E.recompute_stats(nd, st, P)
                bstore.sync_singletons(st)

    if verbose and (n_split or n_ext):
        print(f"[bkt-break] splits={n_split} extracts={n_ext} ({time.time()-t0:.2f}s)", flush=True)
    return n_split, n_ext


def late_high_margin_attach(nd: E.NodeData, st: E.State, bstore: BucketStore, P: E.Params,
                            core_floor: float, target_min_bp: float = 15000.0,
                            verbose: bool = True) -> int:
    """Attach unlinked medium fragments [min_merge_bp, core_floor) to FROZEN core Signature Buckets.
    Enforces margin ONLY when a second competing bin is actually plausible (second_df < +1.0),
    so unique 5x genome fragments attach cleanly while ambiguous community-mean dust stays out!"""
    t0 = time.time()
    targets = np.where((st.CNT > 0) & (st.BP >= target_min_bp) & (st.NS > 0.2) & (st.SN > 0))[0]
    frags = np.where((st.CNT > 0) & (st.BP >= P.min_merge_bp) & (st.BP < core_floor)
                     & (st.NS > 0.2) & (st.SN > 0))[0]
    if len(targets) == 0 or len(frags) == 0:
        return 0

    SPf = st.SPg[frags]
    SPt = st.SPg[targets]
    with np.errstate(divide="ignore", invalid="ignore"):
        mdf = np.log((st.SY[frags] + 0.25) / np.maximum(st.SE[frags], 1e-9)).astype(np.float32)
        mdt = np.log((st.SY[targets] + 0.25) / np.maximum(st.SE[targets], 1e-9)).astype(np.float32)
    d_scale = np.float32(0.08 / max(P.sys_depth, 0.05))
    mdf_s, mdt_s = mdf * d_scale, mdt * d_scale
    mf2, mt2 = (mdf_s * mdf_s).sum(1), (mdt_s * mdt_s).sum(1)
    use_e = nd.emb_active
    Zhf = st.Zh[frags] if use_e else None
    Zht = st.Zh[targets] if use_e else None
    hef = (st.SW[frags] > 0.0) if use_e else None
    het = (st.SW[targets] > 0.0) if use_e else None

    k = min(8, len(targets))
    bs = 1024
    pa_list, pb_list = [], []
    for i0 in range(0, len(frags), bs):
        i1 = min(len(frags), i0 + bs)
        h2 = np.maximum(1.0 - (SPf[i0:i1] @ SPt.T), 0.0)
        dd2 = np.maximum(mf2[i0:i1, None] + mt2[None, :] - 2.0 * (mdf_s[i0:i1] @ mdt_s.T), 0.0)
        dist = h2 + dd2
        if use_e:
            ed = np.maximum(1.0 - (Zhf[i0:i1] @ Zht.T), 0.0)
            dist = dist + np.float32(0.06) * np.where(hef[i0:i1, None] & het[None, :], ed, np.float32(0.0))
        if k < len(targets):
            idx = np.argpartition(dist, k, axis=1)[:, :k]
        else:
            idx = np.broadcast_to(np.arange(len(targets)), (i1 - i0, len(targets)))
        pa_list.append(np.repeat(frags[i0:i1], k))
        pb_list.append(targets[idx.ravel()])
    pa = np.concatenate(pa_list)
    pb = np.concatenate(pb_list)
    zeros = np.zeros(len(pa), np.float64)
    openv = np.zeros(st.G, np.float64)
    T, veto = _bucket_pair_terms(nd, st, bstore, P, pa, pb, zeros, zeros, openv,
                                 extra_tau=0.0, check_conflict_linked=False)
    dF = np.where(veto, 1e9, T["dF"]).reshape(len(frags), k)
    pb_mat = pb.reshape(len(frags), k)
    mbp_mat = T["max_bp_pair"].reshape(len(frags), k)

    margin_req = P.bucket_late_attach_margin if nd.S == 1 else min(0.25, P.bucket_late_attach_margin)
    tau_req = P.bucket_late_attach_tau if nd.S == 1 else 0.0

    remap = np.arange(st.G)
    add_bp = np.zeros(st.G, np.float64)
    n_att = 0
    for fi in range(len(frags)):
        row = dF[fi]
        o = np.argsort(row)
        best_df = float(row[o[0]])
        if best_df >= -tau_req:
            continue
        second_df = float(row[o[1]]) if k >= 2 else 1e9
        # Enforce margin ONLY when a 2nd competing bin is also plausible (second_df < +1.0)!
        if second_df < 1.0 and (second_df - best_df) < margin_req:
            continue
        tgt = int(pb_mat[fi, o[0]])
        frag = int(frags[fi])
        if st.BP[tgt] + add_bp[tgt] + st.BP[frag] > float(mbp_mat[fi, o[0]]):
            continue
        remap[frag] = tgt
        add_bp[tgt] += st.BP[frag]
        n_att += 1

    if n_att > 0:
        st.z1 = remap[st.z1]
        st.z2 = np.where(st.z2 >= 0, remap[np.maximum(st.z2, 0)], -1)
        E.recompute_stats(nd, st, P)
        bstore.sync_singletons(st)
    if verbose:
        print(f"[bkt-late] frags={len(frags)} targets={len(targets)} attached={n_att} "
              f"(margin>={margin_req:.2f}, dF<=-{tau_req:.1f}) ({time.time()-t0:.2f}s)", flush=True)
    return n_att


def _poly_max_unitig_len(nd: E.NodeData, st: E.State) -> np.ndarray:
    out = np.zeros(st.G, np.float64)
    np.maximum.at(out, st.z1, nd.length)
    m2 = st.z2 >= 0
    if m2.any():
        np.maximum.at(out, st.z2[m2], nd.length[m2])
    return out


def solve_bucket(nd: E.NodeData, P: E.Params, phaser=None, verbose: bool = True,
                 backend: Optional[str] = None) -> E.State:
    """Direction #32 full solver (v3):
      Stage 0: Pure GFA+PE topology coarsening (2 levels, NO kNN)
      Stage 1: Iterative Random-Split -> Tight Sub-Cluster -> Global Bucket Merge ->
               Soft-EM-Guarded Break/Extract strictly on confident cores (>= 2.0 kb, then >= 1.5 kb)
      Stage 2: Bucket-guarded graph-link recruitment + high-margin sub-core attachment of
               [1.0, 1.5) kb fragments (to >= 5 kb & >= 15 kb cores) + macro bucket merge
      Stage 3: Multi-sample strain forking (S>=2) + final Soft-EM break/extract + fine polish +
               bucket-guarded graph merge + completion + bridge V-cycle.
    """
    t0 = time.time()
    rng = np.random.default_rng(P.seed)
    G = nd.n + 1024
    st = E.State(z1=np.arange(nd.n, dtype=np.int64), z2=np.full(nd.n, -1, np.int64), G=G)
    E._rebuild_fork_bubbles(st, nd.n)
    use_rs = _rb.use_rust(backend)

    def run_fine_only(rs_obj, sweeps: int, allow_pairs: bool = True, eta: float = 0.0):
        if rs_obj is not None:
            rs_obj.sync_z_from_py(st.z1, st.z2, recompute=True)
            E._rust_run_fine(rs_obj, nd, P, sweeps, allow_pairs=allow_pairs, eta=eta, rng=rng, verbose=verbose)
            rs_obj.copy_z_to(st)
            E.recompute_stats(nd, st, P)
        else:
            E.run_fine(nd, st, P, sweeps, allow_pairs=allow_pairs, eta=eta, rng=rng, verbose=verbose)
            E.recompute_stats(nd, st, P)

    rs = _rb.RustSolver(nd, P) if use_rs else None
    rs_bkt = (rs is not None and rs.has_bucket_kernels())
    try:
        if rs is None:
            E.recompute_stats(nd, st, P)

        # ---- STAGE 0: Pure Topology Coarsening (NO kNN!) ----
        if rs is not None:
            for lev in range(max(1, int(P.knn_start_level))):
                E._rust_run_fine(rs, nd, P, P.sweeps, allow_pairs=(lev >= 1), eta=0.0, rng=rng, verbose=verbose)
                rs.recompute_stats()
                for _ in range(8):
                    nm, dF, nc, _ = rs.merge_round(use_knn=False)
                    if verbose and nm > 0:
                        print(f"[stage0-g] cands={nc} merged={nm} dF={dF:.1f}", flush=True)
                    if nm == 0:
                        break
            if not rs_bkt:
                rs.copy_z_to(st)
                E.recompute_stats(nd, st, P)
        else:
            for lev in range(max(1, int(P.knn_start_level))):
                E.run_fine(nd, st, P, P.sweeps, allow_pairs=(lev >= 1), eta=0.0, rng=rng, verbose=verbose)
                E.recompute_stats(nd, st, P)
                for _ in range(8):
                    nm, _ = E.merge_round(nd, st, P, use_knn=False, verbose=verbose)
                    if nm == 0:
                        break

        bstore = None if rs_bkt else BucketStore(nd, st, P)
        if rs_bkt:
            rs.bucket_sync_singletons()
        else:
            bstore.sync_singletons(st)

        def _do_fine_only(sweeps: int, allow_pairs: bool = True, eta: float = 0.0):
            if rs_bkt:
                E._rust_run_fine(rs, nd, P, sweeps, allow_pairs=allow_pairs, eta=eta, rng=rng, verbose=verbose)
                rs.recompute_stats()
                rs.bucket_sync_singletons()
            else:
                run_fine_only(rs, sweeps=sweeps, allow_pairs=allow_pairs, eta=eta)
                bstore.sync_singletons(st)

        def _do_bucket_merge(core_mask=None, part_id_dense=None, part_map=None, extra_tau=0.0, use_knn=True):
            if rs_bkt:
                return rs.bucket_merge_round(P, core_mask=core_mask, part_id_dense=part_id_dense,
                                             extra_tau=extra_tau, use_knn=use_knn, check_conflict_linked=True)
            return bucket_merge_round(nd, st, bstore, P, core_mask=core_mask, part_map=part_map,
                                      extra_tau=extra_tau, use_knn=use_knn, verbose=verbose)

        # ---- STAGE 1: Interleaved Core-First Split -> Sub-Cluster -> Confident Bucket Merge -> Re-Break ----
        # Interleaving fine_sweep (GFA+PE graph links ONLY, never unlinked kNN!) between outer levels
        # lets <1.5 kb bridge unitigs close real GFA paths while keeping unlinked <1.5 kb dust frozen!
        tot_splits = 0
        tot_extracts = 0
        tot_vetoes = 0
        n_outer = max(2, int(P.bucket_outer_rounds) + 1)
        for outer in range(n_outer):
            if outer > 0:
                _do_fine_only(sweeps=P.sweeps, allow_pairs=True, eta=0.0)
                for _ in range(4):
                    nm, _, nv = _do_bucket_merge(core_mask=None, use_knn=False)
                    tot_vetoes += nv
                    if nm == 0:
                        break
            core_bp = P.bucket_core_bp if outer == 0 else P.bucket_core_bp2
            req_long = bool(outer == 0 and nd.S == 1 and P.bucket_require_long_ctg)
            min_long_bp = max(3000.0, core_bp * 1.5)
            def _core_mask():
                if rs_bkt:
                    return rs.bucket_core_mask(core_bp, req_long, min_long_bp)
                cm = (st.CNT > 0) & (st.BP >= core_bp) & (st.NS > 0.2) & (st.SN > 0)
                if req_long:
                    max_u = _poly_max_unitig_len(nd, st)
                    cm &= (max_u >= 1000.0) | (st.BP >= min_long_bp)
                return cm
            cm0 = _core_mask()
            act_cores = np.where(cm0)[0]
            m_cores = len(act_cores)
            if verbose:
                if rs_bkt:
                    rs.copy_bp_cnt_ns_sn(st)
                print(f"[bkt-outer {outer}] core_bp={core_bp:.0f} n_cores={m_cores} "
                      f"core_Mb={st.BP[act_cores].sum()/1e6:.2f} ({time.time()-t0:.1f}s)", flush=True)

            # Step 1a: Random Partition & Tight Sub-Clustering on Round 0 (and Round 1 for unmerged cores)
            n_parts = int(P.bucket_n_parts) if outer <= 1 else 1
            if m_cores < 600:
                n_parts = 1
            elif m_cores < 2000:
                n_parts = min(n_parts, 2)
            if n_parts >= 2:
                perm = rng.permutation(act_cores)
                if rs_bkt:
                    part_id_dense = np.full(G, -1, dtype=np.int64)
                    part_id_dense[perm] = np.arange(len(perm), dtype=np.int64) % n_parts
                    part_map = None
                else:
                    part_id_dense = None
                    part_map = {int(g): int(idx % n_parts) for idx, g in enumerate(perm)}
                for _ in range(4):
                    nm, _, nv = _do_bucket_merge(
                        core_mask=_core_mask(), part_id_dense=part_id_dense, part_map=part_map,
                        extra_tau=P.bucket_tight_tau, use_knn=True,
                    )
                    tot_vetoes += nv
                    if nm == 0:
                        break

            # Step 1b: Cross-Partition Global High-Confidence Bucket Merge
            for _ in range(8):
                nm, _, nv = _do_bucket_merge(
                    core_mask=_core_mask(), part_id_dense=None, part_map=None,
                    extra_tau=0.0, use_knn=True,
                )
                tot_vetoes += nv
                if nm == 0:
                    break

            # Step 1c: Soft-EM-Guarded Soup Fission + Reversible Sub-Core Extraction
            ns, ne = break_and_extract_round(nd, st, bstore, P, rng, verbose=verbose, rs=rs if rs_bkt else None)
            tot_splits += ns
            tot_extracts += ne
            if ns > 0 or ne > 0:
                for _ in range(4):
                    nm, _, nv = _do_bucket_merge(
                        core_mask=_core_mask(), part_id_dense=None, part_map=None,
                        extra_tau=0.0, use_knn=True,
                    )
                    tot_vetoes += nv
                    if nm == 0:
                        break

        # ---- STAGE 2: Late Attachment of < core_bp Fragments (Interleaved Graph + High-Margin Sub-Core) ----
        late_core_floor = min(P.bucket_core_bp, P.bucket_core_bp2)
        tot_att = 0
        for lp in range(2):
            _do_fine_only(sweeps=3, allow_pairs=True, eta=0.0)
            for _ in range(4):
                nm, _, nv = _do_bucket_merge(core_mask=None, use_knn=False)
                tot_vetoes += nv
                if nm == 0:
                    break
            if late_core_floor > P.min_merge_bp:
                tmin = 15000.0 if lp == 0 else 3000.0
                if rs_bkt:
                    n_att = rs.bucket_late_attach(P, core_floor=late_core_floor, target_min_bp=tmin)
                else:
                    n_att = late_high_margin_attach(nd, st, bstore, P, core_floor=late_core_floor,
                                                    target_min_bp=tmin, verbose=verbose)
                tot_att += n_att
            for _ in range(4):
                if rs_bkt:
                    macro_mask = rs.bucket_core_mask(late_core_floor, False, 0.0)
                else:
                    macro_mask = (st.CNT > 0) & (st.BP >= late_core_floor) & (st.NS > 0.2) & (st.SN > 0)
                nm, _, nv = _do_bucket_merge(core_mask=macro_mask, use_knn=True)
                tot_vetoes += nv
                if nm == 0:
                    break
        nd.calib["bucket_late_attached"] = int(tot_att)

        # ---- STAGE 3: Multi-Sample Strain Forking (S>=2) + Final Break/Extract + Polish + Completion + Bridge V-Cycle ----
        if phaser is not None and nd.S >= 2 and P.fork_rounds > 0:
            if rs_bkt:
                rs.copy_z_to(st)
                E.recompute_stats(nd, st, P)
            for fr in range(P.fork_rounds):
                sc_min = P.fork_min_score if fr == 0 else P.fork_min_score_r2
                if E.fork_round(nd, st, P, phaser, min_score=sc_min, verbose=verbose) == 0:
                    break
                if rs is not None:
                    rs.set_fork_bubbles(st.fb_v1, st.fb_v2)
                    rs.sync_z_from_py(st.z1, st.z2, recompute=True)
                    E._rust_run_levels(rs, nd, P, rng, 3, verbose, t0, first_level=P.levels, eta=P.eta_fork)
                    if not rs_bkt:
                        rs.copy_z_to(st)
                        E.recompute_stats(nd, st, P)
                else:
                    E.run_levels(nd, st, P, rng, 3, verbose, t0, first_level=P.levels, eta=P.eta_fork)
            if rs_bkt:
                rs.bucket_sync_singletons()
            else:
                bstore.sync_singletons(st)

        eta_post = P.eta_fork if len(st.fb_v1) else 0.0
        ns, ne = break_and_extract_round(nd, st, bstore, P, rng, verbose=verbose, rs=rs if rs_bkt else None)
        tot_splits += ns
        tot_extracts += ne

        _do_fine_only(sweeps=2, allow_pairs=True, eta=eta_post)
        for _ in range(4):
            nm, _, nv = _do_bucket_merge(core_mask=None, use_knn=False)
            tot_vetoes += nv
            if nm == 0:
                break

        if rs is not None:
            if not rs_bkt:
                rs.sync_z_from_py(st.z1, st.z2, recompute=True)
            E._rust_final_completion(rs, nd, st, P, verbose)
            E._rust_final_bridge_vcycle(rs, nd, P, verbose)
            rs.copy_summary_to(st)
            st.beta = E.cluster_beta(nd, st, P)
        else:
            E._final_completion(nd, st, P, verbose)
            E._final_bridge_vcycle(nd, st, P, verbose)

        nd.calib["bucket_splits"] = int(tot_splits)
        nd.calib["bucket_extracts"] = int(tot_extracts)
        nd.calib["bucket_conflict_vetoes"] = int(tot_vetoes)
        if verbose:
            big = int((st.BP >= P.min_bin_bp).sum())
            print(f"[bkt-done] bins>={P.min_bin_bp}={big} splits={tot_splits} extracts={tot_extracts} "
                  f"vetoes={tot_vetoes} ({time.time()-t0:.1f}s)", flush=True)
        return st
    finally:
        if rs is not None:
            rs.close()
