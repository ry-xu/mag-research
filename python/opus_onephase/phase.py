"""Allelic bubble phase for the strain-fork move (clean-sheet, zero winner's curse).

phase_split(cluster_nodes) partitions the bubble branches inside a candidate polymer into two haplotypes and
returns an unbiased Marginal Block-EM log-likelihood ratio (in nats) for "two co-occurring strains sharing
stems (lamA != lamB)" vs "one polymer / 1:1 diploid / intra-genome 1:1 repeat (lamA == lamB)".

Why Marginal Block-EM (exact elimination of winner's curse):
  1. Pure PE+GFA block phasing (ZERO depth used): bubbles connected by cis/trans PE or GFA branch links form
     phased blocks c = 1..K whose internal spin orientation col_i in {+1,-1} is determined purely by J_ij.
     Aggregating counts over each block gives unbiased paired observations (Y+_c, E+_c) and (Y-_c, E-_c).
  2. Exact symmetric 2-component mixture over block phases z_c in {+1,-1} with P(z_c=+1)=P(z_c=-1)=1/2:
        L0(lam0)     = sum_c [ ll(Y+_c | E+_c lam0) + ll(Y-_c | E-_c lam0) ]
        L1(lamA,lamB)= sum_c [ log( 0.5 exp(ll+_c) + 0.5 exp(ll-_c) ) ]
     Under H0 (1:1 diploid or equal-depth repeat), sorting max->A would manufacture a fake gap, whereas
     marginalizing z_c makes lamA = lamB = lam0 the exact MLE -> L1 - L0 = 0 (zero winner's curse).
  3. Multi-start EM (overall skew + per-sample skews + highest-variance PE block) breaks total-depth ties
     where two strains have equal summed depth across samples but differing per-sample profiles.
  4. Gate on multi-bubble PE blocks (bsz >= 2): llr_m2 = L1_m2 - L0_m2, plus genome-wide bubble density
     (prevents localized rDNA/IS repeats from splitting a single genome) and minor-allele floor.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .graph import Graph

try:
    from scipy.special import gammaln
except Exception:  # pragma: no cover
    from math import lgamma
    gammaln = np.vectorize(lgamma)


def nb2_ll(y, mu, alpha):
    """NB2 log-lik (mean mu, var mu + alpha mu^2), vectorised; alpha>0."""
    mu = np.maximum(mu, 1e-9)
    r = 1.0 / alpha
    return (gammaln(y + r) - gammaln(r) - gammaln(y + 1.0)
            + r * np.log(r / (r + mu)) + y * np.log(mu / (r + mu)))


@dataclass
class PhaseResult:
    branches_A: np.ndarray
    branches_B: np.ndarray
    score: float
    lam_A: np.ndarray
    lam_B: np.ndarray
    n_bubbles: int
    n_blocks: int
    max_block: int
    pe_satisfied_frac: float
    reason: str
    llr_all: float = 0.0
    llr_m2: float = 0.0
    n_blocks_ge2: int = 0
    density_per_mb: float = 0.0
    bub_idx: np.ndarray = None   # indices (into g.bub_*) of the bubbles that were phased


class PhaseIndex:
    def __init__(self, g: Graph, alpha: float = 0.06):
        self.g = g
        self.alpha = float(alpha)
        self.nk = np.maximum(g.length.astype(np.float64) - g.k + 1.0, 1.0)
        B = len(g.bub_v1)
        self.B = B
        self.br_bub = {}
        for i in range(B):
            self.br_bub[int(g.bub_v1[i])] = (i, 0)
            self.br_bub[int(g.bub_v2[i])] = (i, 1)
        is_br = np.zeros(g.n, bool)
        if B:
            is_br[g.bub_v1] = True
            is_br[g.bub_v2] = True
        _rpb = getattr(g, "_rp_bundle", None)
        if _rpb is not None and len(_rpb.rp_a):
            from .readpath_gc import walk_pe_arrays
            _pa, _pb, w_pe = walk_pe_arrays(g, _rpb, min_w=2.0)
            ua, ub = _pa // 2, _pb // 2
        else:
            ua, ub = g.pe_a // 2, g.pe_b // 2
            w_pe = g.pe_w.sum(1)
        m = is_br[ua] & is_br[ub] & (ua != ub)
        ga, gb = g.gfa_a // 2, g.gfa_b // 2
        mg = is_br[ga] & is_br[gb] & (ga != gb)
        self.ev_a = np.concatenate([ua[m], ga[mg]])
        self.ev_b = np.concatenate([ub[m], gb[mg]])
        self.ev_w = np.concatenate([w_pe[m], np.full(int(mg.sum()), 10.0)]).astype(np.float64)

    def phase_split(self, cluster_nodes, min_bubbles: int = 40, min_blocks_ge2: int = 20,
                    min_density_per_mb: float = 60.0, min_llr_m2: float = 20.0,
                    max_iter: int = 50, include_siblings: bool = False,
                    sibling_ok: np.ndarray = None) -> PhaseResult:
        """Partition bubble branches inside cluster_nodes into two haplotypes and return calibrated score.

        include_siblings: also use bubbles with one branch in the cluster and both flanking stems in-cluster
        ("starved sister": the minor allele arm was ejected from the polymer that kept the shared stems).
        sibling_ok: optional bool[n] restricting where that out-of-cluster branch may currently live
        (e.g. only free-floating fragments, never an established polymer such as an already-forked sister);
        None = anywhere.
        """
        g = self.g
        nodes = np.asarray(cluster_nodes, np.int64)
        empty = np.zeros(0, np.int64)
        zlam = np.zeros(g.S, np.float64)
        if len(nodes) == 0 or self.B == 0:
            return PhaseResult(empty, empty, -np.inf, zlam, zlam, 0, 0, 0, 0.0, "too_few_bubbles")
        inset = np.zeros(g.n, bool)
        inset[nodes] = True
        if include_siblings:
            ok_out = np.ones(g.n, bool) if sibling_ok is None else (inset | np.asarray(sibling_ok, bool))
            one = (inset[g.bub_v1] & ok_out[g.bub_v2]) | (inset[g.bub_v2] & ok_out[g.bub_v1])
            bsel = np.nonzero((inset[g.bub_v1] & inset[g.bub_v2]) | (one & inset[g.bub_left] & inset[g.bub_right]))[0]
        else:
            bsel = np.nonzero(inset[g.bub_v1] & inset[g.bub_v2])[0]
        nb = len(bsel)
        bp_mb = float(self.nk[nodes].sum()) / 1e6
        dens = nb / max(bp_mb, 0.1)
        if nb < min_bubbles:
            return PhaseResult(empty, empty, -np.inf, zlam, zlam, nb, 0, 0, 0.0, "too_few_bubbles",
                               density_per_mb=dens)

        v1, v2 = g.bub_v1[bsel], g.bub_v2[bsel]
        gnb = g.bub_gnb[bsel]
        n_gnb20 = int(np.sum(np.isfinite(gnb) & (gnb >= 20.0)))

        # Step 1: Pure PE+GFA cis/trans block phasing (ZERO depth used -> unbiased blocks)
        loc = {int(b): j for j, b in enumerate(bsel)}
        adj = [{} for _ in range(nb)]
        for a, b, w in zip(self.ev_a, self.ev_b, self.ev_w):
            pa = self.br_bub.get(int(a))
            pb = self.br_bub.get(int(b))
            if pa is None or pb is None or pa[0] == pb[0]:
                continue
            ja = loc.get(pa[0])
            jb = loc.get(pb[0])
            if ja is None or jb is None:
                continue
            sgn = 1.0 if pa[1] == pb[1] else -1.0
            dw = sgn * float(w)
            adj[ja][jb] = adj[ja].get(jb, 0.0) + dw
            adj[jb][ja] = adj[jb].get(ja, 0.0) + dw

        comp = -np.ones(nb, np.int64)
        col = np.ones(nb, np.int64)
        nc = 0
        for i in range(nb):
            if comp[i] >= 0:
                continue
            q = [i]
            comp[i] = nc
            col[i] = 1
            mem = []
            while q:
                x = q.pop()
                mem.append(x)
                for y_, w in sorted(adj[x].items()):
                    if w == 0.0:
                        continue
                    if comp[y_] < 0:
                        comp[y_] = nc
                        col[y_] = col[x] if w > 0.0 else -col[x]
                        q.append(y_)
            if len(mem) > 1:
                for _ in range(5):
                    ch = 0
                    for x in mem:
                        f = sum(w * col[y_] for y_, w in adj[x].items())
                        ns = 1 if f >= 0.0 else -1
                        if ns != col[x]:
                            col[x] = ns
                            ch += 1
                    if ch == 0:
                        break
            nc += 1

        bsz = np.bincount(comp, minlength=nc)
        maxb = int(bsz.max()) if nc else 0
        m2 = bsz >= 2
        nblk2 = int(m2.sum())

        sat = tot = 0.0
        for x in range(nb):
            for y_, w in adj[x].items():
                if y_ > x and w != 0.0:
                    tot += abs(w)
                    if w * col[x] * col[y_] > 0.0:
                        sat += abs(w)
        sat_frac = sat / tot if tot > 0.0 else 0.0

        # Guard 1: genome-wide phased bubble density (or strong S>=2 g_nb>=20 support inside a soup)
        if nblk2 < min_blocks_ge2:
            return PhaseResult(empty, empty, -np.inf, zlam, zlam, nb, nc, maxb, sat_frac, "too_few_pe_blocks",
                               n_blocks_ge2=nblk2, density_per_mb=dens)
        if dens < min_density_per_mb and n_gnb20 < 25:
            return PhaseResult(empty, empty, -np.inf, zlam, zlam, nb, nc, maxb, sat_frac, "low_bubble_density",
                               n_blocks_ge2=nblk2, density_per_mb=dens)
        if tot > 0.0 and sat_frac < 0.80:
            return PhaseResult(empty, empty, -np.inf, zlam, zlam, nb, nc, maxb, sat_frac, "inconsistent_pe",
                               n_blocks_ge2=nblk2, density_per_mb=dens)

        # Step 2: Aggregate unbiased counts per PE-phased block
        y1 = g.y[v1].astype(np.float64)
        y2 = g.y[v2].astype(np.float64)
        E1 = g.E[v1].astype(np.float64)
        E2 = g.E[v2].astype(np.float64)
        Yp = np.zeros((nc, g.S), np.float64)
        Ep = np.zeros((nc, g.S), np.float64)
        Ym = np.zeros((nc, g.S), np.float64)
        Em = np.zeros((nc, g.S), np.float64)
        pos_m = col > 0
        for s in range(g.S):
            Yp[:, s] = np.bincount(comp, weights=np.where(pos_m, y1[:, s], y2[:, s]), minlength=nc)
            Ep[:, s] = np.bincount(comp, weights=np.where(pos_m, E1[:, s], E2[:, s]), minlength=nc)
            Ym[:, s] = np.bincount(comp, weights=np.where(pos_m, y2[:, s], y1[:, s]), minlength=nc)
            Em[:, s] = np.bincount(comp, weights=np.where(pos_m, E2[:, s], E1[:, s]), minlength=nc)

        alpha = self.alpha
        lam0 = (Yp.sum(0) + Ym.sum(0)) / np.maximum(Ep.sum(0) + Em.sum(0), 1e-9)
        ll0_c = (nb2_ll(Yp, Ep * lam0, alpha) + nb2_ll(Ym, Em * lam0, alpha)).sum(1)
        ll0 = float(ll0_c.sum())
        ll0_m2 = float(ll0_c[m2].sum())

        # Step 3: Multi-start exact Marginal Block-EM (zero winner's curse)
        starts = [(lam0 * 1.4, lam0 * 0.6)]
        if g.S > 1:
            for s in range(g.S):
                a = lam0.copy()
                b = lam0.copy()
                a[s] *= 1.5
                b[s] *= 0.5
                starts.append((a, b))
            dp = Yp / np.maximum(Ep, 1e-6)
            dm = Ym / np.maximum(Em, 1e-6)
            bi = int(np.argmax(np.sum((dp - dm) ** 2, 1) * bsz))
            starts.append((np.maximum(dp[bi], 0.1), np.maximum(dm[bi], 0.1)))

        best_ll1 = ll0
        best_lA = lam0.copy()
        best_lB = lam0.copy()
        best_p = np.full(nc, 0.5, np.float64)
        log2 = np.log(2.0)
        for lA0, lB0 in starts:
            lA = np.maximum(lA0.copy(), 1e-3)
            lB = np.maximum(lB0.copy(), 1e-3)
            prev_ll = -np.inf
            for _ in range(max_iter):
                lp = (nb2_ll(Yp, Ep * lA, alpha) + nb2_ll(Ym, Em * lB, alpha)).sum(1)
                lm = (nb2_ll(Yp, Ep * lB, alpha) + nb2_ll(Ym, Em * lA, alpha)).sum(1)
                ll1 = float((np.logaddexp(lp, lm) - log2).sum())
                p = 1.0 / (1.0 + np.exp(-np.clip(lp - lm, -50.0, 50.0)))
                wA = p[:, None]
                wB = 1.0 - wA
                lA = np.maximum((wA * Yp + wB * Ym).sum(0) / np.maximum((wA * Ep + wB * Em).sum(0), 1e-9), 1e-3)
                lB = np.maximum((wB * Yp + wA * Ym).sum(0) / np.maximum((wB * Ep + wA * Em).sum(0), 1e-9), 1e-3)
                if abs(ll1 - prev_ll) < 1e-4:
                    break
                prev_ll = ll1
            if ll1 > best_ll1:
                best_ll1 = ll1
                best_lA, best_lB, best_p = lA, lB, p

        # Canonical ordering: A has larger total depth (tie-break: sample 0)
        if best_lB.sum() > best_lA.sum():
            best_lA, best_lB = best_lB, best_lA
            best_p = 1.0 - best_p

        lp_f = (nb2_ll(Yp, Ep * best_lA, alpha) + nb2_ll(Ym, Em * best_lB, alpha)).sum(1)
        lm_f = (nb2_ll(Yp, Ep * best_lB, alpha) + nb2_ll(Ym, Em * best_lA, alpha)).sum(1)
        llr_all = float((np.logaddexp(lp_f, lm_f) - log2).sum() - ll0)
        llr_m2 = float((np.logaddexp(lp_f[m2], lm_f[m2]) - log2).sum() - ll0_m2)

        blk_sign = np.where(best_p >= 0.5, 1, -1)
        s_bub = col * blk_sign[comp]
        A = np.where(s_bub > 0, v1, v2)
        Bv = np.where(s_bub > 0, v2, v1)

        # Guard 2: minor-allele floor (block <8% sequencing-error / phage quasispecies)
        minor_af = np.minimum(best_lA, best_lB) / np.maximum(best_lA + best_lB, 1e-9)
        if float(minor_af.max()) < 0.08:
            return PhaseResult(A, Bv, -np.inf, best_lA, best_lB, nb, nc, maxb, sat_frac, "minor_quasispecies",
                               llr_all=llr_all, llr_m2=llr_m2, n_blocks_ge2=nblk2, density_per_mb=dens)

        # Guard 3: unbiased multi-bubble PE-block LLR (exact BIC; rejects 1:1 diploids & unphaseable S=1 ties)
        bic_pen = 0.5 * g.S * np.log(max(2 * nblk2, 4))
        score = llr_m2 - bic_pen
        if llr_m2 < min_llr_m2 or score <= 0.0:
            return PhaseResult(A, Bv, -np.inf, best_lA, best_lB, nb, nc, maxb, sat_frac, "diploid_or_tie_1to1",
                               llr_all=llr_all, llr_m2=llr_m2, n_blocks_ge2=nblk2, density_per_mb=dens)

        return PhaseResult(A, Bv, float(score), best_lA, best_lB, nb, nc, maxb, sat_frac, "ok",
                           llr_all=llr_all, llr_m2=llr_m2, n_blocks_ge2=nblk2, density_per_mb=dens,
                           bub_idx=bsel)


if __name__ == "__main__":
    rng = np.random.default_rng(7)
    for label, lamA, lamB, expect_ok in [("diploid_1to1_S1", [12.0], [12.0], False),
                                          ("quasi_95_5_S1", [100.0], [4.0], False),
                                          ("strains_25_15_S1", [25.0], [15.0], True),
                                          ("tied_total_S4", [2.0, 3.0, 6.0, 5.0], [2.0, 10.0, 2.0, 2.0], True)]:
        B = 400
        S = len(lamA)
        n = 3 * B + 1
        length = np.full(n, 300, np.int32)
        E = np.full((n, S), 2.0, np.float32)
        v1 = np.arange(0, 2 * B, 2, np.int64)
        v2 = np.arange(1, 2 * B, 2, np.int64)
        left = np.arange(2 * B, 3 * B, dtype=np.int64)
        right = np.arange(2 * B + 1, 3 * B + 1, dtype=np.int64)
        true_s = rng.choice([-1, 1], size=B)
        y = np.zeros((n, S), np.float32)
        la, lb = np.array(lamA), np.array(lamB)
        for i in range(B):
            m1 = E[v1[i]] * (la if true_s[i] > 0 else lb)
            m2 = E[v2[i]] * (lb if true_s[i] > 0 else la)
            r = 20.0
            y[v1[i]] = rng.poisson(rng.gamma(r, m1 / r))
            y[v2[i]] = rng.poisson(rng.gamma(r, m2 / r))
        pa, pb, pw = [], [], []
        for blk in range(0, B, 4):
            for j in range(3):
                i1, i2 = blk + j, blk + j + 1
                cis = (true_s[i1] == true_s[i2])
                pa.append(2 * v1[i1])
                pb.append(2 * (v1[i2] if cis else v2[i2]))
                pw.append([5.0] * S)
        g = Graph(name=label, src="syn", k=119, S=S, n=n, uid=np.arange(n), length=length,
                  seq_off=np.zeros(n + 1, np.int64), seq_buf=np.zeros(0, np.uint8), y=y, E=E,
                  kmer_cov=np.ones(n, np.float32), reads=y, gfa_a=np.zeros(0, np.int64),
                  gfa_b=np.zeros(0, np.int64), pe_a=np.array(pa, np.int64), pe_b=np.array(pb, np.int64),
                  pe_w=np.array(pw, np.float32), pe_kind="pe95", insert_med=[350.0] * S, mean_rl=[150.0] * S,
                  bub_left=left, bub_right=right, bub_v1=v1, bub_v2=v2,
                  bub_gnb=np.full(B, np.nan, np.float32), bub_class=np.full(B, "UNK", "<U16"))
        P = PhaseIndex(g)
        res = P.phase_split(np.arange(n))
        ok = np.isfinite(res.score) and res.score > 0
        assert ok == expect_ok, f"{label}: got ok={ok} ({res.reason}, score={res.score})"
        print(f"PASS {label:18s}: ok={ok} reason={res.reason:18s} score={res.score:7.1f} lA={np.round(res.lam_A,1)} lB={np.round(res.lam_B,1)}")
