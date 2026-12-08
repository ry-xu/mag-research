"""replicon_filter -- calibrated cross-kingdom replicon-coherence gate + chimera/soup split rescue (c3).

Asymmetry principle: the solver recovers genomes aggressively; this module decides, per emitted
polymer, whether it is a coherent replicon (keep), an uninformative / incoherent shard (park in
unbinned_shards/), or a multi-modal soup hiding a clean replicon (split, keep the clean part).

Every feature is physically normalised so that one frozen parameter set transfers across tiers
(S=1 / S=4, prokaryotes, archaea, CPR/DPANN, eukaryotes, organelles, NCLDVs, plasmids, phages):

  depth_chi   NB2-normalised log-depth dispersion of single-owner unitigs around the polymer mean
              (chi^2 per unitig-sample; ~1 for one replicon, >>1 for depth-collision soups)
  tnf_ratio   length-calibrated Hellinger dispersion: H^2(unitig, centroid) / E[H^2 | N_u, N_B] with the
              engine's universal shot-noise + isochore law (~1 for one genome, >>1 for composition chimeras)
  emb_disp    UEMB 1-cos spread around the centroid (only when the UEMB is calibrated active)
  phi         GFA conductance: cut edges / (cut + 2 * internal) of the polymer's induced unitig subgraph
  lw_excess   log((dead ends + 1) / (Lander-Waterman expected dead ends + 1)) at the polymer's k-mer coverage
  scg_comp / scg_dup / scg_per_mb   INLOOP_BAC60 / INLOOP_AR26 completeness, duplication, density
  cds_frac    fraction of bp inside stop-free 6-frame ORFs >= 300 nt (coding density from raw DNA)
  circ_frac, n50_frac, bp           contiguity / closure

Blind-judge firewall: inputs are the Graph (sequence, touch-depth y/E, GFA, PE), Features (TNF, GC,
INLOOP_BAC60/AR26 hits) and the optional UEMB.  Nothing else is read.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numba as nb
import numpy as np

from .graph import Graph
from . import rust_bridge as _rb
from .engine import arm_ratio_fit

Walk = List[Tuple[int, bool]]
Contig = Tuple[Walk, bool, str]          # (unitig walk, circular, spelled sequence)


# ----------------------------------------------------------------------------------------------
# coding density (6-frame stop-free ORFs, standard stops; code-4 genomes only read longer)
# ----------------------------------------------------------------------------------------------
_B2I = np.full(256, 4, np.uint8)
for _c, _v in zip(b"ACGTacgt", (0, 1, 2, 3, 0, 1, 2, 3)):
    _B2I[_c] = _v


@nb.njit(cache=True)
def _orf_cover(x, min_codons):
    """x: uint8 codes (A0 C1 G2 T3 N4).  Returns #bases covered by >= min_codons stop-free runs in any of
    the 6 frames (stops TAA TAG TGA on +; TTA CTA TCA on -)."""
    n = x.shape[0]
    cov = np.zeros(n + 1, np.int32)
    for strand in range(2):
        for fr in range(3):
            run_start = fr
            p = fr
            while p + 3 <= n:
                a = x[p]; b = x[p + 1]; c = x[p + 2]
                stop = False
                if a == 4 or b == 4 or c == 4:
                    stop = True
                elif strand == 0:
                    stop = a == 3 and ((b == 0 and (c == 0 or c == 2)) or (b == 2 and c == 0))
                else:
                    stop = c == 0 and ((b == 3 and (a == 3 or a == 1)) or (b == 1 and a == 3))   # TTA CTA TCA
                if stop:
                    if (p - run_start) >= 3 * min_codons:
                        cov[run_start] += 1
                        cov[p] -= 1
                    run_start = p + 3
                p += 3
            if (p - run_start) >= 3 * min_codons:
                cov[run_start] += 1
                cov[p] -= 1
    tot = 0
    acc = 0
    for i in range(n):
        acc += cov[i]
        if acc > 0:
            tot += 1
    return tot


def coding_fraction(seqs: Sequence[str], min_codons: int = 100, backend: Optional[str] = None) -> float:
    if _rb.use_rust(backend):
        return _rb.rust_orf_cover_batch(seqs, min_codons=min_codons)
    tot = cov = 0
    for s in seqs:
        if len(s) < 3 * min_codons:
            tot += len(s)
            continue
        x = _B2I[np.frombuffer(s.encode("ascii"), np.uint8)]
        cov += int(_orf_cover(x, min_codons))
        tot += len(s)
    return cov / max(tot, 1)


# ----------------------------------------------------------------------------------------------
# candidate polymers
# ----------------------------------------------------------------------------------------------
@dataclass
class Candidate:
    name: str
    nodes: np.ndarray                    # dense unitig ids
    copies: np.ndarray                   # copy number of each unitig inside this polymer
    shared: np.ndarray                   # bool: unitig also owned by another polymer (pair) or copy-2
    other: Optional[np.ndarray] = None   # other polymers' expected flow on each unitig (c4 cavity residual input)
    contigs: List[Contig] = field(default_factory=list)
    aux: Dict = field(default_factory=dict)  # per-candidate vectors for relational features (log depth, TNF)

    @property
    def bp(self) -> int:
        return int(sum(len(s) for _, _, s in self.contigs))


def n50_of(lens: Sequence[int]) -> int:
    lens = sorted(lens, reverse=True)
    tot = sum(lens)
    acc = 0
    for L in lens:
        acc += L
        if acc >= tot / 2:
            return int(L)
    return 0


@dataclass
class FilterContext:
    """Per-graph precomputation shared by all candidates (pure function of Graph + Features + UEMB)."""
    g: Graph
    Lu: np.ndarray
    Lraw: np.ndarray
    y: np.ndarray
    E: np.ndarray
    sp_u: np.ndarray
    tnf: np.ndarray
    tnf_n: np.ndarray
    pglob: np.ndarray
    end_deg: np.ndarray                  # [2n] GFA degree of every unitig end
    ga: np.ndarray
    gb: np.ndarray
    mk_u: np.ndarray
    mk_m: np.ndarray
    mk_w: np.ndarray
    mk_bac: np.ndarray
    mk_ar: np.ndarray
    emb: Optional[np.ndarray]
    emb_ok: Optional[np.ndarray]
    emb_between: float
    kfrac: float
    rl: float
    alpha: float = 0.04
    sys_depth: float = 0.18
    a0: float = 13.6
    h_c0: float = 42.0
    h_c1: float = 0.0008
    h_liso: float = 250000.0
    h_floor: float = 0.0002
    chi_ref: float = 1.0                 # median NB2 chi of GFA-adjacent long unitig pairs (per-run noise)
    emb_ref: float = 0.05                # median UEMB 1-cos of GFA-adjacent long unitig pairs
    mk_csr: Optional[object] = None      # [n, M] sparse INLOOP marker weights (built on first use)
    gfa_ptr: Optional[np.ndarray] = None
    gfa_nbr: Optional[np.ndarray] = None
    backend: Optional[str] = None
    dip: Optional["DiploidParams"] = None    # c32 diploid test (None: off, features carry no diploid keys)
    red: Optional["ReducedParams"] = None    # c32 reduced closed-genome guard (None: off)


def build_context(g: Graph, f, uemb: Optional[Tuple[np.ndarray, np.ndarray]] = None, *,
                  h_c0: float = 42.0, seed: int = 1234, backend: Optional[str] = None) -> FilterContext:
    n, S = g.n, g.S
    Lraw = g.length.astype(np.float64)
    Lu = np.maximum(Lraw - (g.k - 1), 1.0)
    y = np.maximum(g.y.astype(np.float64), 0.0)
    E = g.E.astype(np.float64)
    rl = np.asarray(g.mean_rl if len(g.mean_rl) else [150.0] * S, np.float64)
    Efb = np.maximum(Lraw[:, None] + rl[None, :] - g.k, 1.0) / rl[None, :]
    E = np.where(~np.isfinite(E) | (E <= 0), Efb, E)
    a0 = 13.6
    if _rb.use_rust(backend):
        tnf = f.tnf
        tnf_n, pglob, sp_u32 = _rb.rust_prepare_sp_u(f.tnf, a0)
        sp_u = sp_u32.astype(np.float64) if n <= 500_000 else sp_u32
    else:
        tnf = f.tnf.astype(np.float64)
        tnf_n = tnf.sum(1)
        pglob = tnf.sum(0) + 1.0
        pglob /= pglob.sum()
        sp_u = np.sqrt((tnf + a0 * pglob[None, :]) / (tnf_n[:, None] + a0))
    end_deg = np.bincount(np.concatenate([g.gfa_a, g.gfa_b]), minlength=2 * n)
    # INLOOP markers with the engine's domain-stratified paralog-family filter (per-unitig weight capped at 1)
    if len(f.scg_u):
        from .features import nonparalog_marker_mask
        w_all = np.minimum(f.scg_w.astype(np.float64), 1.0)
        good, _ = nonparalog_marker_mask(f)
        keep = good[f.scg_m]
        mk_u, mk_m, mk_w = f.scg_u[keep].astype(np.int64), f.scg_m[keep].astype(np.int64), w_all[keep]
        mk_bac, mk_ar = np.asarray(f.scg_is_bac, bool), np.asarray(f.scg_is_ar, bool)
    else:
        mk_u = mk_m = np.zeros(0, np.int64)
        mk_w = np.zeros(0)
        mk_bac = mk_ar = np.zeros(1, bool)
    emb = emb_ok = None
    emb_between = 0.35
    if uemb is not None:
        Z, ok = uemb
        Z = Z.astype(np.float32)
        nrm = np.linalg.norm(Z, axis=1)
        ok = np.asarray(ok, bool) & (nrm > 1e-6)
        Z = np.where(ok[:, None], Z / np.maximum(nrm[:, None], 1e-9), 0.0).astype(np.float32)
        big = np.where(ok & (Lu >= 1000))[0]
        if ok.mean() >= 0.25 and len(big) >= 50:
            rng = np.random.default_rng(seed)
            r1 = rng.choice(big, min(5000, len(big)))
            r2 = rng.choice(big, min(5000, len(big)))
            rq90 = float(np.quantile((Z[r1] * Z[r2]).sum(1), 0.90))
            emb_between = float(np.clip((1.0 - rq90) * 0.55, 0.20, 0.50))
            emb, emb_ok = Z, ok
    # label-free noise references from GFA-adjacent long unitigs (neighbours share a replicon)
    ga, gb = g.gfa_a >> 1, g.gfa_b >> 1
    m = (ga != gb) & (Lraw[ga] >= 1000) & (Lraw[gb] >= 1000)
    chi_ref, emb_ref = 1.0, 0.05
    if m.sum() >= 30:
        a, b = ga[m], gb[m]
        r = np.log((y[a] + 0.5) / E[a]) - np.log((y[b] + 0.5) / E[b])
        v = 1.0 / (y[a] + 0.5) + 1.0 / (y[b] + 0.5) + 2.0 * (0.04 + 0.18 ** 2)
        chi_ref = float(max(np.median(np.median(r * r / v, axis=1)), 1e-4))
        if emb is not None:
            ok = emb_ok[a] & emb_ok[b]
            if ok.sum() >= 30:
                emb_ref = float(max(np.median(1.0 - (emb[a[ok]] * emb[b[ok]]).sum(1)), 1e-3))
    rl0 = float(rl.mean())
    ga_u, gb_u = g.gfa_a >> 1, g.gfa_b >> 1
    if len(ga_u):
        aa = np.concatenate([ga_u, gb_u])
        bb = np.concatenate([gb_u, ga_u])
        o_gfa = np.argsort(aa, kind="stable")
        aa, bb = aa[o_gfa], bb[o_gfa]
        gfa_ptr = np.zeros(n + 1, np.int64)
        np.add.at(gfa_ptr, aa + 1, 1)
        np.cumsum(gfa_ptr, out=gfa_ptr)
        gfa_nbr = bb
    else:
        gfa_ptr = np.zeros(n + 1, np.int64)
        gfa_nbr = np.zeros(0, np.int64)
    return FilterContext(g=g, Lu=Lu, Lraw=Lraw, y=y, E=E, sp_u=sp_u, tnf=tnf, tnf_n=tnf_n, pglob=pglob,
                         end_deg=end_deg, ga=ga_u, gb=gb_u, mk_u=mk_u, mk_m=mk_m, mk_w=mk_w,
                         mk_bac=mk_bac, mk_ar=mk_ar, emb=emb, emb_ok=emb_ok, emb_between=emb_between,
                         kfrac=max(rl0 - g.k + 1, 1.0) / rl0, rl=rl0, h_c0=h_c0, chi_ref=chi_ref, emb_ref=emb_ref,
                         gfa_ptr=gfa_ptr, gfa_nbr=gfa_nbr, backend=backend)


def _vh(ctx: FilterContext, N):
    return 0.5 * ctx.h_c0 / (N + ctx.a0) + 0.5 * ctx.h_c1 / (1.0 + N / ctx.h_liso) + 0.5 * ctx.h_floor


def _leave(u, plus):
    return 2 * u + 1 if plus else 2 * u


def _enter(u, plus):
    return 2 * u if plus else 2 * u + 1


def _dom_stats(ctx: FilterContext, vec: np.ndarray):
    """-> (marker mask of the dominant INLOOP domain, completeness, duplication fraction) of a marker vector."""
    pres = np.minimum(vec, 1.0)
    cb = pres[ctx.mk_bac].sum() / max(ctx.mk_bac.sum(), 1)
    ca = pres[ctx.mk_ar].sum() / max(ctx.mk_ar.sum(), 1)
    mask = ctx.mk_bac if cb >= ca else ctx.mk_ar
    return mask, float(max(cb, ca)), float(np.maximum(vec[mask] - 1.0, 0.0).sum() / max(mask.sum(), 1))


def features(ctx: FilterContext, c: Candidate) -> Dict[str, float]:
    """Gate features of a candidate.  Contig geometry (n50, circularity, ends) is read from c.aux["geom"] when
    present: the candidate spelled with the walk rule the thresholds were calibrated on (c19)."""
    g = ctx.g
    nodes = np.asarray(c.nodes, np.int64)
    cp = np.asarray(c.copies, np.float64)
    shared = np.asarray(c.shared, bool)
    geom = c.aux.get("geom", c.contigs)
    lens = [len(s) for _, _, s in geom]
    gbp = float(sum(lens))                                  # geometry ratios on the geometry's own bp
    elens = [len(s) for _, _, s in c.contigs]
    bp = float(sum(elens))                                  # size = the emitted contigs (as min_bin_bp, 3x rule)
    out: Dict[str, float] = {"bp": bp, "log10_bp": math.log10(max(bp, 1.0)), "n_ctg": float(len(lens))}
    out["n50"] = float(n50_of(lens))
    out["emitted_n_ctg"] = float(len(elens))
    out["emitted_n50"] = float(n50_of(elens))
    out["n50_frac"] = out["n50"] / max(gbp, 1.0)
    out["max_frac"] = (max(lens) if lens else 0) / max(gbp, 1.0)
    circ_bp = sum(len(s) for _, cc, s in geom if cc and len(s) >= 5000)
    out["circ_frac"] = circ_bp / max(gbp, 1.0)
    out["ctg_per_100kb"] = len(lens) / max(gbp / 1e5, 1e-3)

    # ---- depth: NB2-normalised dispersion of single-owner unitigs --------------------------------
    single = ~shared
    sel = nodes[single] if single.any() else nodes
    y, E = ctx.y[sel], ctx.E[sel]
    lam = (y.sum(0) + 0.25) / np.maximum(E.sum(0), 1e-9)
    out["log_depth"] = float(np.log(lam.sum()))
    out["tot_depth"] = float(lam.sum())
    c.aux["loglam"] = np.log(lam)
    c.aux["ysum"] = y.sum(0)
    big = ctx.Lraw[sel] >= 1000
    if big.sum() >= 3:
        yb, Eb = y[big], E[big]
        r = np.log((yb + 0.5) / Eb) - np.log(lam)[None, :]
        v = 1.0 / (yb + 0.5) + ctx.alpha + ctx.sys_depth ** 2
        w = np.minimum(ctx.Lu[sel][big], 20000.0)
        chi_s = (w[:, None] * r * r / v).sum(0) / w.sum()
        out["depth_chi"] = float(chi_s.mean())
        out["depth_chi_med"] = float(np.median(chi_s))      # robust to one anomalous sample (S>=2)
        out["dchi"] = math.log(max(out["depth_chi_med"], 1e-6) / ctx.chi_ref)
    else:
        out["depth_chi"] = out["depth_chi_med"] = float("nan")
        out["dchi"] = 0.0
    # ---- composition: length-calibrated Hellinger dispersion ------------------------------------
    T = (ctx.tnf[nodes] * cp[:, None]).sum(0)
    NB = float(T.sum())
    spB = np.sqrt((T + ctx.a0 * ctx.pglob) / (NB + ctx.a0))
    c.aux["spB"], c.aux["NB"] = spB, NB
    mb = ctx.Lraw[nodes] >= 2000
    if mb.sum() >= 3:
        u2 = nodes[mb]
        h2 = np.maximum(1.0 - ctx.sp_u[u2] @ spB, 0.0)
        mu0 = _vh(ctx, ctx.tnf_n[u2]) + _vh(ctx, NB)
        ratio = np.minimum(h2 / mu0, 50.0)
        w = ctx.Lu[u2]
        out["tnf_ratio"] = float((w * ratio).sum() / w.sum())
        out["tnf_out"] = float(w[ratio > 4.0].sum() / w.sum())
    else:
        out["tnf_ratio"], out["tnf_out"] = float("nan"), float("nan")
    # ---- UEMB spread ----------------------------------------------------------------------------
    out["emb_disp"], out["emb_out"], out["embr"] = float("nan"), float("nan"), 0.0
    if ctx.emb is not None:
        ok = ctx.emb_ok[nodes]
        if ok.sum() >= 3:
            ue = nodes[ok]
            w = np.minimum(ctx.Lu[ue], 50000.0)
            zc = (ctx.emb[ue] * w[:, None]).sum(0)
            zc /= max(np.linalg.norm(zc), 1e-9)
            c.aux["zc"] = zc
            mb2 = ctx.Lraw[ue] >= 2000
            if mb2.sum() >= 3:
                d = 1.0 - ctx.emb[ue[mb2]] @ zc
                w2 = ctx.Lu[ue[mb2]]
                out["emb_disp"] = float((w2 * d).sum() / w2.sum())
                out["embr"] = math.log(max(out["emb_disp"], 1e-6) / ctx.emb_ref)
                out["emb_out"] = float(w2[d > ctx.emb_between].sum() / w2.sum())
    # ---- topology -------------------------------------------------------------------------------
    p_gfa = getattr(ctx, "gfa_ptr", None)
    if p_gfa is not None:
        nset = set(nodes.tolist())
        nb_gfa = ctx.gfa_nbr
        internal2 = cut = 0
        for u in nset:
            for v in nb_gfa[p_gfa[u]:p_gfa[u + 1]].tolist():
                if v in nset:
                    if v != u:
                        internal2 += 1
                else:
                    cut += 1
        internal = internal2 // 2
    else:
        inb = np.zeros(g.n, bool)
        inb[nodes] = True
        a_in, b_in = inb[ctx.ga], inb[ctx.gb]
        internal = int((a_in & b_in & (ctx.ga != ctx.gb)).sum())
        cut = int((a_in ^ b_in).sum())
    out["phi"] = cut / max(cut + 2 * internal, 1)
    dead = cut_end = 0
    for piece, circ, _ in geom:
        if circ:
            continue
        for e in (_enter(*piece[0]), _leave(*piece[-1])):
            if ctx.end_deg[e] == 0:
                dead += 1
            else:
                cut_end += 1
    ck = float(lam.sum()) * ctx.kfrac               # k-mer coverage
    exp_dead = 2.0 * bp * (lam.sum() / ctx.rl) * math.exp(-min(ck, 50.0))
    out["dead_ends"], out["cut_ends"] = float(dead), float(cut_end)
    out["lw_excess"] = math.log((dead + 1.0) / (exp_dead + 1.0))
    out["cut_per_100kb"] = cut_end / max(bp / 1e5, 1e-3)
    Ln = ctx.Lu[nodes]
    out["shared_frac"] = float(Ln[shared].sum() / max(Ln.sum(), 1.0))
    # ---- INLOOP markers ---------------------------------------------------------------------------
    M = len(ctx.mk_bac)
    if len(ctx.mk_u):
        vec = np.asarray((_marker_csr(ctx)[nodes].T @ cp)).ravel()
    else:
        vec = np.zeros(M)
    mask, out["scg_comp"], out["scg_dup_frac"] = _dom_stats(ctx, vec)
    out["scg_extra"] = float(np.maximum(vec[mask] - 1.0, 0.0).sum())    # excess marker copies (dominant domain)
    out["scg_dup"] = float(np.maximum(vec[mask] - 1.4, 0.0).sum())
    out["scg_per_mb"] = float(vec.sum() / max(bp / 1e6, 1e-3))
    out["scg_present"] = float((vec > 0.3).sum())
    out["bub_arm_frac"], out["euk_sparse"] = _strain_load(ctx, nodes, cp, vec)
    out["tie_1to1"] = float(c.aux.get("tie_1to1", 0.0))
    # ---- coding density ---------------------------------------------------------------------------
    out["cds_frac"] = coding_fraction([s for _, _, s in c.contigs], backend=getattr(ctx, "backend", None))
    # ---- c32 non-haploid priors ---------------------------------------------------------------------
    if ctx.dip is not None:
        out.update(diploid_signature(ctx, nodes, cp, out["bub_arm_frac"], out["scg_comp"], ctx.dip))
    if ctx.red is not None:
        out["reduced_closed"] = float(reduced_closed(out, ctx.red))
    return out


def relational(ctx: FilterContext, cands: Sequence[Candidate], feats: Sequence[Dict[str, float]],
               depth_sd: float = 0.10, sisters: Sequence[Tuple[int, int]] = ()) -> None:
    """Fragment-of-parent evidence, added in place to feats[i]:
      att_frac    share of the candidate's GFA cut edges landing in its single most-attached other polymer
      att_big     that polymer is >= 3x larger
      par_dz      depth distance (rms z over samples, sd = depth_sd + Poisson) to the best parent
      par_tnf     Hellinger(centroid_c, centroid_p) / E[H^2 | N_c, N_p] for that parent
    best parent = among polymers >= 3x larger, minimum par_dz^2 + log(par_tnf)^2.
    Sister-shared evidence (c19; sisters = index pairs of forked strain sisters, both >= 3x larger):
      sis_dz      depth-SHAPE distance (rms z of the log-depth difference around its mean, S - 1 dof; S >= 3) to
                  the summed profile lamA + lamB of the closest sister pair
      sis_one_dz  the same shape distance to the closest single polymer >= 3x larger"""
    g = ctx.g
    owner = np.full(g.n, -1, np.int64)
    order = sorted(range(len(cands)), key=lambda i: -cands[i].bp)
    for i in order[::-1]:                       # biggest polymer wins shared unitigs
        owner[cands[i].nodes] = i
    bps = np.array([c.bp for c in cands], np.float64)
    LL = np.array([c.aux["loglam"] for c in cands])
    YS = np.array([c.aux["ysum"] for c in cands])
    SP = np.array([c.aux["spB"] for c in cands])
    NBv = np.array([c.aux["NB"] for c in cands])
    for i, c in enumerate(cands):
        p_gfa = getattr(ctx, "gfa_ptr", None)
        if p_gfa is not None:
            nset = set(c.nodes.tolist())
            nb_gfa = ctx.gfa_nbr
            far_list = [v for u in nset for v in nb_gfa[p_gfa[u]:p_gfa[u + 1]].tolist() if v not in nset]
            far = np.asarray(far_list, np.int64)
        else:
            inb = np.zeros(g.n, bool)
            inb[c.nodes] = True
            a_in, b_in = inb[ctx.ga], inb[ctx.gb]
            far = np.where(a_in & ~b_in, ctx.gb, np.where(b_in & ~a_in, ctx.ga, -1))
            far = far[far >= 0]
        fo = owner[far]
        fo = fo[(fo >= 0) & (fo != i)]
        f = feats[i]
        if len(far) and len(fo):
            cnt = np.bincount(fo, minlength=len(cands))
            top = int(cnt.argmax())
            f["att_frac"] = float(cnt[top] / len(far))
            f["att_big"] = float(bps[top] >= 3.0 * bps[i])
        else:
            f["att_frac"], f["att_big"] = 0.0, 0.0
        big = np.where(bps >= 3.0 * bps[i])[0]
        if len(big) == 0:
            f["par_dz"], f["par_tnf"], f["par_emb"] = float("nan"), float("nan"), float("nan")
            continue
        var = depth_sd ** 2 + 1.0 / (YS[big] + 1.0) + 1.0 / (YS[i] + 1.0)
        dz = np.sqrt((((LL[big] - LL[i]) ** 2) / var).mean(1))
        h2 = np.maximum(1.0 - SP[big] @ SP[i], 0.0)
        tr = np.maximum(h2 / (_vh(ctx, NBv[big]) + _vh(ctx, NBv[i])), 1e-3)
        j = int(np.argmin(dz ** 2 + np.log(tr) ** 2))
        f["par_dz"], f["par_tnf"] = float(dz[j]), float(tr[j])
        zi, zj = c.aux.get("zc"), cands[big[j]].aux.get("zc")
        f["par_emb"] = (float(1.0 - zi @ zj) / ctx.emb_ref) if zi is not None and zj is not None else float("nan")
        f["sis_dz"], f["sis_one_dz"] = float("nan"), float("nan")
        if sisters and LL.shape[1] >= 3:
            def shape_dz(ll, ys):
                # rms z of the log-depth difference around its mean; S - 1 degrees of freedom (the mean is fitted)
                r = LL[i] - ll
                z2 = (r - r.mean()) ** 2 / (depth_sd ** 2 + 1.0 / (ys + 1.0) + 1.0 / (YS[i] + 1.0))
                return float(np.sqrt(z2.sum() / (len(r) - 1)))
            sz = [shape_dz(np.log(np.exp(LL[a]) + np.exp(LL[b])), YS[a] + YS[b]) for a, b in sisters
                  if bps[a] >= 3.0 * bps[i] and bps[b] >= 3.0 * bps[i]]
            if sz:
                f["sis_dz"] = min(sz)
                f["sis_one_dz"] = min(shape_dz(LL[k], YS[k]) for k in big)


# ----------------------------------------------------------------------------------------------
# (A) chimera / multi-modal soup split rescue
# ----------------------------------------------------------------------------------------------
def _wgmm2(x: np.ndarray, w: np.ndarray, iters: int = 80, init: Optional[np.ndarray] = None):
    """Weighted diagonal 2-GMM (deterministic init: split at the weighted median of the top-variance dim)."""
    n, d = x.shape
    w = w / w.sum()
    if init is None:
        mu_all = (w[:, None] * x).sum(0)
        j = int(np.argmax((w[:, None] * (x - mu_all) ** 2).sum(0)))
        order = np.argsort(x[:, j], kind="stable")
        cw = np.cumsum(w[order])
        r = np.zeros((n, 2))
        r[order[cw <= 0.5], 0] = 1.0
        r[:, 1] = 1.0 - r[:, 0]
    else:
        r = np.stack([init, 1.0 - init], 1).astype(np.float64)
    ll = -np.inf
    for _ in range(iters):
        nk = (r * w[:, None]).sum(0) + 1e-12
        mu = (r * w[:, None]).T @ x / nk[:, None]
        var = np.stack([((r[:, k:k + 1] * w[:, None]) * (x - mu[k]) ** 2).sum(0) / nk[k] for k in range(2)]) + 1e-6
        lp = np.stack([-0.5 * (((x - mu[k]) ** 2 / var[k]) + np.log(2 * np.pi * var[k])).sum(1) + np.log(nk[k])
                       for k in range(2)], 1)
        m = lp.max(1, keepdims=True)
        lse = m[:, 0] + np.log(np.exp(lp - m).sum(1))
        r = np.exp(lp - lse[:, None])
        cur = float((w * lse).sum())
        if cur - ll < 1e-9:
            break
        ll = cur
    return r, mu, var, ll


def _wpca(X: np.ndarray, w: np.ndarray, k: int) -> np.ndarray:
    w = w / w.sum()
    Xc = X - (w[:, None] * X).sum(0)
    C = (Xc * w[:, None]).T @ Xc
    vals, vecs = np.linalg.eigh(C)
    return Xc @ vecs[:, ::-1][:, :k]


@dataclass
class SplitParams:
    min_child_bp: float = 150_000.0      # each rescued child must be a sizeable replicon
    min_child_frac: float = 0.08
    sep_depth: float = 4.0               # node-level depth split: |dmu| >= 4 pooled within-mode sd
    sep_comp_maha: float = 3.0           # component-level split: Mahalanobis separation of the two modes
    comp_h2_ratio: float = 4.5           # between-child TNF Hellinger / same-genome expectation (null max 3.7)
    comp_emb_dist: float = 0.05          # between-child UEMB 1-cos when the UEMB is active
    comp_min_frac: float = 0.20          # genomic islands are minor; merged replicons are not
    comp_min_ddep: float = 0.25          # S>=2: children must differ in some sample's log depth
    min_n50_retention: float = 0.5       # every child keeps >= 50% of the parent's contig N50
    anchor_bp: int = 1000
    scg_comp_guard: bool = True
    depth_sys_sd: float = 0.08           # physical GC/library depth-ripple floor so 1-2% ripples on long v2.2 unitigs never false-split


def _sub_gfa_edges_csr(ctx: FilterContext, nodes: np.ndarray):
    """Extract undirected induced GFA edges (a, b) in local 0..m-1 indices in O(|nodes|*deg) using ctx.gfa_ptr/nbr."""
    m = len(nodes)
    if m == 0 or ctx.gfa_ptr is None or len(ctx.gfa_nbr) == 0:
        z = np.zeros(0, np.int64)
        return z, z
    pos = getattr(ctx, "_pos_buf", None)
    if pos is None or len(pos) != ctx.g.n:
        pos = np.full(ctx.g.n, -1, np.int64)
        ctx._pos_buf = pos
    pos[nodes] = np.arange(m, dtype=np.int64)
    ptr = ctx.gfa_ptr
    nbr = ctx.gfa_nbr
    starts = ptr[nodes]
    deg = ptr[nodes + 1] - starts
    tot = int(deg.sum())
    if tot == 0:
        pos[nodes] = -1
        z = np.zeros(0, np.int64)
        return z, z
    src_local = np.repeat(np.arange(m, dtype=np.int64), deg)
    # Build flat edge offsets in CSR
    nz = deg > 0
    s_nz = starts[nz]
    d_nz = deg[nz]
    cs = np.cumsum(d_nz)
    e_idx = np.arange(tot, dtype=np.int64)
    base_off = np.repeat(s_nz - (cs - d_nz), d_nz)
    dst_global = nbr[e_idx + base_off]
    dst_local = pos[dst_global]
    pos[nodes] = -1
    ok = (dst_local >= 0) & (src_local != dst_local)
    return src_local[ok], dst_local[ok]


def _components(g: Graph, nodes: np.ndarray, ctx: Optional[FilterContext] = None):
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    m = len(nodes)
    if ctx is not None and ctx.gfa_ptr is not None:
        a, b = _sub_gfa_edges_csr(ctx, nodes)
        A = coo_matrix((np.ones(len(a), dtype=np.int8), (a, b)), shape=(m, m))
        return connected_components(A, directed=False)
    pos = np.full(g.n, -1, np.int64)
    pos[nodes] = np.arange(m)
    ga, gb = g.gfa_a >> 1, g.gfa_b >> 1
    mask = (pos[ga] >= 0) & (pos[gb] >= 0)
    A = coo_matrix((np.ones(int(mask.sum())), (pos[ga[mask]], pos[gb[mask]])), shape=(m, m))
    return connected_components(A, directed=False)


def _propagate(g: Graph, nodes: np.ndarray, lab: np.ndarray, rounds: int = 50,
               ctx: Optional[FilterContext] = None) -> np.ndarray:
    """Fill lab==-1 nodes with the length-weighted majority label of already-labelled GFA neighbours."""
    if ctx is not None and ctx.gfa_ptr is not None:
        a, b = _sub_gfa_edges_csr(ctx, nodes)
    else:
        pos = np.full(g.n, -1, np.int64)
        pos[nodes] = np.arange(len(nodes))
        ga, gb = g.gfa_a >> 1, g.gfa_b >> 1
        m = (pos[ga] >= 0) & (pos[gb] >= 0) & (ga != gb)
        a, b = pos[ga[m]], pos[gb[m]]
        a, b = np.concatenate([a, b]), np.concatenate([b, a])
    L = g.length[nodes].astype(np.float64)
    lab = lab.copy()
    for _ in range(rounds):
        un = lab[a] < 0
        src_ok = lab[b] >= 0
        sel = un & src_ok
        if not sel.any():
            break
        v = np.zeros((len(nodes), 2))
        np.add.at(v, (a[sel], lab[b[sel]]), L[b[sel]])
        fill = (lab < 0) & (v.sum(1) > 0)
        lab[fill] = v[fill].argmax(1)
    return lab


def _between(ctx: FilterContext, nodes: np.ndarray, lab: np.ndarray):
    cen, emb, dep = [], [], []
    for k in (0, 1):
        u = nodes[lab == k]
        dep.append(np.log((ctx.y[u].sum(0) + 0.25) / np.maximum(ctx.E[u].sum(0), 1e-9)))
        T = ctx.tnf[u].sum(0)
        N = float(T.sum())
        cen.append((np.sqrt((T + ctx.a0 * ctx.pglob) / (N + ctx.a0)), N))
        if ctx.emb is not None:
            ok = ctx.emb_ok[u]
            z = (ctx.emb[u[ok]] * np.minimum(ctx.Lu[u[ok]], 5e4)[:, None]).sum(0)
            emb.append(z / max(np.linalg.norm(z), 1e-9))
    h2 = max(1.0 - float(cen[0][0] @ cen[1][0]), 0.0)
    h2r = h2 / (_vh(ctx, cen[0][1]) + _vh(ctx, cen[1][1]))
    embd = float(1.0 - emb[0] @ emb[1]) if len(emb) == 2 else float("nan")
    return h2r, embd, float(np.max(np.abs(dep[0] - dep[1])))


def _split_complementary_scg(ctx: FilterContext, nodes: np.ndarray, cp: np.ndarray, lab: np.ndarray) -> bool:
    """Direction #31 (Case A vs Case B): True when parent has <10% SCG duplication and the two proposed halves
    carry strictly complementary dominant-domain markers (n0>=2, n1>=2, overlap<=1, hypergeometric p < 0.05) --
    a single genome torn into e.g. ribosomal oriC core + body, NOT a chimera of two distinct genomes."""
    _, dup_p, vec_p = _inloop(ctx, nodes, cp)
    if dup_p >= 0.10:
        return False
    dom_m, _, _ = _dom_stats(ctx, vec_p)
    M_dom = int(dom_m.sum())
    if M_dom < 10:
        return False
    _, _, vec0 = _inloop(ctx, nodes[lab == 0], cp[lab == 0])
    _, _, vec1 = _inloop(ctx, nodes[lab == 1], cp[lab == 1])
    n0 = int((vec0[dom_m] > 0.3).sum())
    n1 = int((vec1[dom_m] > 0.3).sum())
    k_ov = int(((vec0[dom_m] > 0.3) & (vec1[dom_m] > 0.3)).sum())
    if n0 < 2 or n1 < 2 or k_ov > 1:
        return False
    # Prokaryotic SCG complementarity applies only to prokaryotic-density bins (never sparse eukaryotic cross-hits!)
    bp_mb = float(ctx.Lu[nodes].sum()) / 1.0e6
    if bp_mb >= 5.0 and (n0 + n1) / bp_mb < 6.0:
        return False
    from .engine import _hypergeom_log_tail
    return _hypergeom_log_tail(M_dom, n0, n1, k_ov) < -3.0


def propose_split(ctx: FilterContext, c: Candidate, sp: SplitParams = SplitParams()):
    """-> None or (labels per node in {0,1}, info).  Two physically distinct modes:
      depth: node-level, when the touch-depth of long single-owner unitigs is bimodal (S=1 depth soups,
             S>=2 co-abundance soups); small/shared unitigs follow their GFA neighbours, then nearest depth.
      comp:  GFA-component-level (components never cut, so islands / isochores inside one connected
             replicon cannot be split off) on depth + TNF + UEMB principal axes."""
    g = ctx.g
    nodes = np.asarray(c.nodes, np.int64)
    bp_nodes = float(ctx.Lu[nodes].sum())
    if bp_nodes < 2 * sp.min_child_bp:
        return None
    single = ~np.asarray(c.shared, bool)
    anc = single & (ctx.Lraw[nodes] >= sp.anchor_bp)
    if anc.sum() < 6:
        return None
    ua = nodes[anc]
    w = ctx.Lu[ua]
    D = np.log((ctx.y[ua] + 0.5) / ctx.E[ua])
    best = None
    # ---- depth mode ----
    r, mu, var, _ = _wgmm2(D, w)
    fr = (r * (w / w.sum())[:, None]).sum(0)
    sep = float(np.max(np.abs(mu[0] - mu[1]) / np.sqrt(0.5 * (var[0] + var[1]) + sp.depth_sys_sd ** 2)))
    if fr.min() >= sp.min_child_frac and sep >= sp.sep_depth:
        lab = np.full(len(nodes), -1, np.int64)
        lab[np.where(anc)[0]] = r.argmax(1)
        lab = _propagate(g, nodes, lab, ctx=ctx)
        rest = lab < 0
        if rest.any():
            Dr = np.log((ctx.y[nodes[rest]] + 0.5) / ctx.E[nodes[rest]])
            ll = np.stack([-0.5 * (((Dr - mu[k]) ** 2) / (var[k] + 1.0 / (ctx.y[nodes[rest]] + 0.5))).sum(1)
                           for k in range(2)], 1)
            lab[rest] = ll.argmax(1)
        best = ("depth", lab, sep)
    # ---- composition mode (whole GFA components) ----
    if best is None:
        ncomp, cl = _components(g, nodes, ctx=ctx)
        if ncomp >= 4:
            use_emb = ctx.emb is not None and ctx.emb_ok[ua].mean() > 0.5
            axes = ctx.emb[ua].astype(np.float64) if use_emb else ctx.sp_u[ua].astype(np.float64)
            X = np.concatenate([D, _wpca(axes, w, 3)], 1)
            ca = cl[np.where(anc)[0]]
            cw = np.bincount(ca, w, minlength=ncomp)
            idx = np.where(cw > 0)[0]
            if len(idx) >= 4:
                Xc = np.stack([np.bincount(ca, w * X[:, j], minlength=ncomp)[idx] / cw[idx]
                               for j in range(X.shape[1])], 1)
                r2, mu2, var2, _ = _wgmm2(Xc, cw[idx])
                fr2 = (r2 * (cw[idx] / cw[idx].sum())[:, None]).sum(0)
                sepv = np.abs(mu2[0] - mu2[1]) / np.sqrt(0.5 * (var2[0] + var2[1]))
                sep2 = float(np.sqrt((sepv ** 2).sum()))
                if fr2.min() >= sp.comp_min_frac and sep2 >= sp.sep_comp_maha:
                    clab = np.full(ncomp, -1, np.int64)
                    clab[idx] = r2.argmax(1)
                    lab = clab[cl]
                    rest = lab < 0
                    if rest.any():
                        Dr = np.log((ctx.y[nodes[rest]] + 0.5) / ctx.E[nodes[rest]])
                        ll = np.stack([-0.5 * (((Dr - mu2[k][:g.S]) ** 2) /
                                               (var2[k][:g.S] + 1.0 / (ctx.y[nodes[rest]] + 0.5))).sum(1)
                                       for k in range(2)], 1)
                        lab[rest] = ll.argmax(1)
                    # between-child physics: distinct replicons, not isochores/islands of one genome
                    h2r, embd, ddep = _between(ctx, nodes, lab)
                    coab = g.S >= 2 and ddep < sp.comp_min_ddep      # co-abundant in every sample = one genome
                    if h2r >= sp.comp_h2_ratio and (not use_emb or embd >= sp.comp_emb_dist) and not coab:
                        best = ("comp", lab, sep2)
    if best is None:
        return None
    mode, lab, sep = best
    bp0 = float(ctx.Lu[nodes[lab == 0]].sum())
    bp1 = float(ctx.Lu[nodes[lab == 1]].sum())
    if min(bp0, bp1) < sp.min_child_bp:
        return None
    if mode == "comp" and sp.scg_comp_guard and _split_complementary_scg(ctx, nodes, np.asarray(c.copies, np.float64), lab):
        return None
    return lab, {"mode": mode, "sep": round(sep, 2), "bp0": bp0, "bp1": bp1}


def split_rescue(ctx: FilterContext, cands: Dict[str, Candidate], *, assemble, tracer,
                 sp: SplitParams = SplitParams(), rounds: int = 2,
                 tracer_kw: Optional[dict] = None, guard=None) -> Tuple[Dict[str, Candidate], List[dict]]:
    """Replace multi-modal polymers by their two children (recursively, <= rounds levels).  Children are
    re-walked on the graph (tracer, same kwargs and cavity inputs as the engine readout) and re-spelled
    (assemble, with the parent's sister-allele patch) exactly like any engine polymer.
    guard(nodes, copies, other) -> contig lengths on the GFA topology (no bridges, no walk-end joins) for the
    tangle guard; None = use the candidates' own contigs (single-topology callers)."""
    tk = tracer_kw or {}
    out = dict(cands)
    log: List[dict] = []
    todo = sorted(out)
    for _ in range(rounds):
        nxt = []
        for bn in todo:
            c = out[bn]
            res = propose_split(ctx, c, sp)
            if res is None:
                continue
            lab, info = res
            kids = {}
            for k in (0, 1):
                m = lab == k
                kn = f"{bn}s{k}"
                kids[kn] = Candidate(kn, c.nodes[m], c.copies[m], c.shared[m],
                                     other=None if c.other is None else c.other[m])
                kids[kn].aux["root"] = c.aux.get("root", bn)
            walks = {kn: tracer.trace(kc.nodes, kc.copies, other_flow=kc.other, **tk) for kn, kc in kids.items()}
            for kn, kc in kids.items():
                kc.contigs = assemble(walks[kn], kc.aux["root"])
                kc.aux["walks"] = walks[kn]
            # two real replicons separate along existing walks (contig N50 kept); a cut through one connected
            # strain / repeat tangle shatters its walks instead -> keep the parent whole.  The guard is a test on
            # the de Bruijn topology, so it is evaluated on GFA walks without bridges or walk-end joins (as
            # calibrated on v2.7c): a sub-k bridge or join can glue the two replicons of a soup into one
            # cross-replicon contig and inflate the parent N50 by exactly the junction the split removes (c7: the
            # S1 Pandoravirus pair became one 2.55 Mb salinus+dulcis contig, retention 0.86 -> 0.45).
            if guard is not None:
                lp = list(guard(c.nodes, c.copies, c.other))
                lkids = [list(guard(kc.nodes, kc.copies, kc.other)) for kc in kids.values()]
            else:
                lp = [len(s) for _, _, s in c.contigs]
                lkids = [[len(s) for _, _, s in kc.contigs] for kc in kids.values()]
            n50p = n50_of(lp)
            n50_k = [n50_of(lk) for lk in lkids]
            keep = min(n50_k) / max(n50p, 1)
            keep_pool = n50_of([x for lk in lkids for x in lk]) / max(n50p, 1)
            info["n50_retention"] = round(float(keep), 3)
            info["n50_pool_retention"] = round(float(keep_pool), 3)
            # Two genuinely separate unbroken megabase replicons (e.g. 2.5 Mb + 1.15 Mb) keep pooled N50 >= 0.85
            # with zero walk breakage even when one replicon naturally has <0.5x the other's N50.
            if keep < sp.min_n50_retention and not ((keep_pool >= 0.85 and min(n50_k) >= 100_000) or (min(n50_k) >= 200_000 and keep >= 0.35)):
                log.append({"parent": bn, **info, "rejected": "n50_retention"})
                continue
            del out[bn]
            out.update(kids)
            nxt.extend(kids)
            log.append({"parent": bn, **info, "children": sorted(kids)})
        todo = nxt
        if not todo:
            break
    return out, log


# ----------------------------------------------------------------------------------------------
# (C) c8 near-complete purity shield: INLOOP conflict-component peel (ported from c8 00bd20f8)
# ----------------------------------------------------------------------------------------------
def _marker_csr(ctx: FilterContext):
    if ctx.mk_csr is None:
        from scipy.sparse import csr_matrix
        ctx.mk_csr = csr_matrix((ctx.mk_w, (ctx.mk_u, ctx.mk_m)), shape=(ctx.g.n, len(ctx.mk_bac)))
    return ctx.mk_csr


def _domain(vec: np.ndarray, ctx: FilterContext):
    """-> (marker mask of the dominant INLOOP domain, its completeness)."""
    pres = vec > 0.3
    cb = (pres & ctx.mk_bac).sum() / max(int(ctx.mk_bac.sum()), 1)
    ca = (pres & ctx.mk_ar).sum() / max(int(ctx.mk_ar.sum()), 1)
    return (ctx.mk_ar if ca > cb else ctx.mk_bac), float(max(cb, ca))


def _unit_table(ctx: FilterContext, nodes: np.ndarray, cp: np.ndarray, unit: np.ndarray, nunit: int):
    """Per-unit sufficient statistics (unit = GFA component of the polymer): TNF counts, UEMB weighted sum and
    weight, read counts / exposure per sample, bp and the INLOOP marker matrix (all copy-weighted)."""
    from scipy.sparse import csr_matrix
    idx = np.arange(len(nodes))
    Cw = csr_matrix((cp, (unit, idx)), shape=(nunit, len(nodes)))
    C1 = csr_matrix((np.ones(len(nodes)), (unit, idx)), shape=(nunit, len(nodes)))
    t = {"T": np.asarray(Cw @ ctx.tnf[nodes]), "y": np.asarray(C1 @ ctx.y[nodes]),
         "E": np.asarray(C1 @ ctx.E[nodes]), "bp": np.bincount(unit, ctx.Lraw[nodes] * cp, minlength=nunit)}
    Vn = _marker_csr(ctx)[nodes]
    t["V"] = np.asarray((Cw @ Vn).todense())
    if ctx.emb is not None:
        ew = np.where(ctx.emb_ok[nodes], np.minimum(ctx.Lu[nodes], 5e4), 0.0)
        Ce = csr_matrix((ew, (unit, idx)), shape=(nunit, len(nodes)))
        t["Z"] = np.asarray(Ce @ ctx.emb[nodes].astype(np.float64))
        t["W"] = np.bincount(unit, ew, minlength=nunit)
    return t


def _sqrt_profile(ctx: FilterContext, T: np.ndarray):
    N = T.sum(-1)
    return np.sqrt((T + ctx.a0 * ctx.pglob) / (N[..., None] + ctx.a0)), N


def _unit_vs_rest(ctx: FilterContext, t: dict):
    """Physical outlier scores of every unit against the rest of the polymer: TNF Hellinger^2 over the same-genome
    expectation, UEMB 1-cos over the run's adjacent-unitig noise, max-sample depth z (Poisson + 0.18 sd)."""
    Tr = t["T"].sum(0)[None, :] - t["T"]
    spc, Nc = _sqrt_profile(ctx, t["T"])
    spr, Nr = _sqrt_profile(ctx, Tr)
    h2r = np.maximum(1.0 - (spc * spr).sum(1), 0.0) / (_vh(ctx, Nc) + _vh(ctx, Nr))
    embr = np.zeros(len(h2r))
    if "Z" in t:
        Zr = t["Z"].sum(0)[None, :] - t["Z"]
        a, b = np.linalg.norm(t["Z"], axis=1), np.linalg.norm(Zr, axis=1)
        ok = (a > 1e-9) & (b > 1e-9)
        embr[ok] = (1.0 - (t["Z"][ok] * Zr[ok]).sum(1) / (a[ok] * b[ok])) / ctx.emb_ref
    yr, Er = t["y"].sum(0)[None, :] - t["y"], t["E"].sum(0)[None, :] - t["E"]
    d = np.log((t["y"] + 0.25) / np.maximum(t["E"], 1e-9)) - np.log((yr + 0.25) / np.maximum(Er, 1e-9))
    dz = np.max(np.abs(d) / np.sqrt(1.0 / (t["y"] + 0.5) + 1.0 / (yr + 0.5) + ctx.sys_depth ** 2), axis=1)
    return h2r, embr, dz


@dataclass
class ShieldParams:
    """Near-complete purity shield.  A conflict piece is a GFA component of a >= near_comp INLOOP-complete polymer
    that carries a second copy of an INLOOP marker the rest already has (rest weight > 0.3 and total > 1.4: a real
    extra copy, not one gene split over two pieces) and NO marker the rest lacks.  Same genome needs a paralog or
    strain copy for that (DEV own-component collision rate 1.1-1.6 % per marker); a foreign piece collides with
    probability ~ completeness.  Peeling such a piece cannot lower INLOOP completeness."""
    near_comp: float = 0.65          # shield polymers at >= 65 % INLOOP completeness (dominant domain)
    max_frac: float = 0.25           # a peeled piece is a minority of the polymer
    big_bp: float = 50_000.0         # pieces >= 50 kb also need physical evidence against the rest (only there:
                                     # embr is not length-calibrated, short pieces read as UEMB outliers by noise):
    big_h2r: float = 2.0             #   TNF Hellinger >= 2x the same-genome expectation, or
    big_embr: float = 1.0            #   UEMB distance >= the run's adjacent-unitig noise, or
    big_dz: float = 2.0              #   depth >= 2 sd off the rest in some sample
    rest_solid: float = 0.8          # a marker counts as held by the rest only at >= 0.8 copy weight
    piece_copy: float = 0.6          # ... and as a second copy on the piece only at >= 0.6


def shield_peel(ctx: FilterContext, c: Candidate, shp: ShieldParams = ShieldParams()):
    """-> None or (bool mask over c.nodes: True = peel, info).  Greedy: most conflicting piece first; after each
    peel the conflicts are recomputed, so the last copy of a marker is never removed."""
    if len(ctx.mk_u) == 0 or len(c.nodes) < 2:
        return None
    nodes = np.asarray(c.nodes, np.int64)
    cp = np.asarray(c.copies, np.float64)
    vec = np.asarray((_marker_csr(ctx)[nodes].T @ cp)).ravel()
    dom, comp = _domain(vec, ctx)
    if comp < shp.near_comp:
        return None
    nunit, unit = _components(ctx.g, nodes, ctx=ctx)
    if nunit < 2:
        return None
    t = _unit_table(ctx, nodes, cp, unit, nunit)
    V = t["V"][:, dom]
    bp = t["bp"]
    core = int(np.argmax(bp))
    elig = (V > 0.3).any(1) & (bp <= shp.max_frac * bp.sum())
    elig[core] = False
    if not elig.any():
        return None
    h2r, embr, dz = _unit_vs_rest(ctx, t)
    phys = (h2r >= shp.big_h2r) | (embr >= shp.big_embr) | (dz >= shp.big_dz)
    elig &= (bp < shp.big_bp) | phys
    vtot = V.sum(0)
    peeled = np.zeros(nunit, bool)
    order_key = np.lexsort((np.arange(nunit), bp, -(h2r / shp.big_h2r + embr / shp.big_embr + dz / shp.big_dz)))
    rank = np.empty(nunit, np.int64)
    rank[order_key] = np.arange(nunit)
    holds = V >= shp.piece_copy
    while True:
        vr = vtot[None, :] - V
        solid = vr >= shp.rest_solid                    # the rest holds a full copy on its own
        collm = holds & solid & (V + vr > 1.4)
        coll = collm.sum(1)
        # needed = anything the rest lacks or holds only partially, incl. sub-0.3 fragments of a marker that is
        # present overall but would drop below presence without this piece
        fill = (((V > 0.3) & ~solid) | ((V > 0.0) & (vtot[None, :] > 0.3) & (vr <= 0.3))).sum(1)
        # asymmetry: the other copy must sit in an ANCHORED piece (one holding a marker nobody else holds -- in a
        # near-complete polymer that piece is the genome's own); two interchangeable unanchored copies give no
        # evidence which one intrudes (the largest component alone is no anchor: wild polymers are fragmented)
        anchored = ~peeled & (fill >= 1)
        n_anch = (holds & anchored[:, None]).sum(0)
        backed = ~(collm & (n_anch[None, :] - (holds & anchored[:, None]) < 1)).any(1)
        ok = elig & ~peeled & (coll >= 1) & (fill == 0) & backed
        if not ok.any():
            break
        cand = np.flatnonzero(ok)
        j = int(cand[np.lexsort((rank[cand], -coll[cand]))[0]])
        peeled[j] = True
        vtot = vtot - V[j]
    if not peeled.any():
        return None
    lab = peeled[unit]
    pu = np.flatnonzero(peeled)
    info = {"comp": round(comp, 3), "n_peeled": int(len(pu)), "peeled_bp": float(bp[pu].sum()),
            "dup_before": int((V.sum(0) > 1.4).sum()), "dup_after": int((vtot > 1.4).sum()),
            "pieces": [{"bp": float(bp[j]), "h2r": round(float(h2r[j]), 2), "embr": round(float(embr[j]), 2),
                        "dz": round(float(dz[j]), 2)} for j in pu[np.argsort(-bp[pu], kind="stable")][:20]]}
    return lab, info


# ----------------------------------------------------------------------------------------------
# (D) c13 single-sample (S = 1) strain soups: primary-strain peel, else park
# ----------------------------------------------------------------------------------------------
def _strain_load(ctx: FilterContext, nodes: np.ndarray, cp: np.ndarray, vec: np.ndarray) -> Tuple[float, float]:
    """-> (bub_arm_frac, euk_sparse).  bub_arm_frac: share of the polymer's bases on branches of two-arm simple
    bubbles whose BOTH arms are members (sister-strain alleles; one clonal genome keeps only error bubbles:
    DEV GOOD <= 0.04, strain soups >= 0.18).  euk_sparse: the engine's sparse-SCG eukaryote class (merge_round), on
    the engine's polymer bp (k-mer bases of every membership)."""
    g = ctx.g
    inb = np.zeros(g.n, bool)
    inb[nodes] = True
    both = inb[g.bub_v1] & inb[g.bub_v2]
    arms = np.unique(np.concatenate([g.bub_v1[both], g.bub_v2[both]]))
    frac = float(ctx.Lraw[arms].sum() / max(ctx.Lraw[nodes].sum(), 1.0))
    bp = float((ctx.Lu[nodes] * cp).sum())
    nbac, nar = int((vec[ctx.mk_bac] > 0.3).sum()), int((vec[ctx.mk_ar] > 0.3).sum())
    euk = (bp > 5.0e6 and nbac < 38 and nar < 15) or (bp > 3.0e6 and nbac < 20 and nar < 11)
    return frac, float(euk)


def _inloop(ctx: FilterContext, nodes: np.ndarray, cp: np.ndarray):
    """-> (scg_comp, scg_dup_frac, marker vector) of a copy-weighted node set (= features)."""
    vec = np.asarray((_marker_csr(ctx)[nodes].T @ cp)).ravel() if len(ctx.mk_u) else np.zeros(len(ctx.mk_bac))
    _, comp, dup = _dom_stats(ctx, vec)
    return comp, dup, vec


def _nb2_dev(y, mu, r):
    """Half NB2 deviance (vectorised; = engine._nb2_dev)."""
    mu = np.maximum(mu, 1e-12)
    ylog = np.where(y > 0, y * np.log(np.maximum(y, 1e-12) / mu), 0.0)
    return np.maximum(ylog - (y + r) * np.log((y + r) / (mu + r)), 0.0)


@dataclass
class StrainParams:
    """S = 1 strain soups.  Strain load: a prokaryotic (not sparse-SCG eukaryote) polymer with >= arm_frac of its
    bases on two-arm bubble branches.  With INLOOP duplication >= peel_dup (the NC / HQ contamination line) the
    primary strain is peeled, as the engine's strain fork does it at S >= 2 but by one sample's depth: phase the
    bubbles of the private unitigs (phase.py marginal block-EM on PE blocks; the fork's score and bubble-density
    gates) and, when the arms separate (lamA / lamB >= min_ratio), every private unitig whose depth fits lamB better
    than lamA and lamA + lamB by > margin nats (NB2, the engine's r_eff; = the fork's to_b rule) goes to the minor,
    with the phased lamB arms and the lamA + lamB stems.  The minor is parked (strain_minor: its stems carry the major
    consensus).  The peel is kept only if it moves the primary below the contamination line of its class (soup_dup =
    the MQ line if it starts at or above it, else peel_dup) while keeping INLOOP completeness >= min_comp and at most
    comp_tol below the polymer's (a cut through the primary's own genome, e.g. its replication gradient, loses
    markers).  A strain soup still at >= soup_dup (tied strains are never peeled) is parked whole (soup_strain)."""
    arm_frac: float = 0.10
    peel_dup: float = 0.05
    soup_dup: float = 0.10
    tie_arm_frac: float = 0.20  # F3: tied 1:1 strain soup (non-diploid) parked at >= peel_dup
    min_ratio: float = 1.25
    margin: float = 0.5              # = engine.fork_round: to_b needs dB + 0.5 < dA
    min_bub: int = 35                # = Params.fork_min_bub
    min_score: float = 15.0          # = Params.fork_min_score
    min_bub_per_mb: float = 15.0     # = Params.fork_min_bub_per_mb
    min_comp: float = 0.50
    comp_tol: float = 0.05           # 3 of 60 BAC60 markers
    asym_em: bool = True             # Direction #31: asymmetric >=1.5x S=1 strain peel + true-tie gate


def is_strain_soup(arm_frac: float, euk: float, dup: float, stp: StrainParams, line: Optional[float] = None) -> bool:
    return arm_frac >= stp.arm_frac and not euk and dup >= (stp.soup_dup if line is None else line)


def strain_peel(ctx: FilterContext, c: Candidate, phaser, stp: StrainParams):
    """phaser: () -> phase.PhaseIndex of ctx.g (built on first use).  -> None (no strain load at >= peel_dup),
    (None, info) (not peeled) or (primary mask, minor mask over c.nodes, info); both masks hold the stems."""
    nodes = np.asarray(c.nodes, np.int64)
    cp = np.asarray(c.copies, np.float64)
    priv = ~np.asarray(c.shared, bool)              # private copy-1 members (shared: other polymer or copy 2)
    comp0, dup0, vec0 = _inloop(ctx, nodes, cp)
    arm0, euk0 = _strain_load(ctx, nodes, cp, vec0)
    if not is_strain_soup(arm0, euk0, dup0, stp, stp.peel_dup):
        return None
    if ctx.dip is not None and diploid_signature(ctx, nodes, cp, arm0, comp0, ctx.dip)["diploid"] >= 1.0:
        return None                                 # c32: 1:1 haplotypes of one eukaryote, not two strains
    info = {"comp": round(comp0, 3), "dup": round(dup0, 3), "arm_frac": round(arm0, 3)}
    r = phaser().phase_split(nodes[priv], min_bubbles=stp.min_bub)
    lamA, lamB = float(r.lam_A[0]), float(r.lam_B[0])
    info.update(phase=r.reason, score=round(float(r.score), 1), lamA=lamA, lamB=lamB,
                llr_all=round(float(r.llr_all), 1), llr_m2=round(float(r.llr_m2), 1))
    bub_per_mb = r.n_bubbles / max(float((ctx.Lu[nodes] * cp).sum()) / 1e6, 0.2)
    # Direction #31: At S=1 with short-insert reads, an asymmetric strain population (e.g. 15x vs 8x, ratio >= 1.5)
    # can have overwhelming single-bubble Marginal-EM evidence (llr_all >= 30, non-contradictory PE llr_m2 >= 0)
    # even when sparse PE linking leaves n_blocks_ge2 too small for fork_round multi-bubble phasing.
    asym_em_ok = (stp.asym_em and r.reason == "diploid_or_tie_1to1" and len(r.branches_B) > 0
                  and lamA >= 1.5 * max(lamB, 1e-9) and r.llr_all >= 30.0 and r.llr_m2 >= 0.0)
    pe_ok = np.isfinite(r.score) and r.score >= stp.min_score and len(r.branches_B) > 0
    if (not (pe_ok or asym_em_ok)
            or bub_per_mb < stp.min_bub_per_mb or lamA < stp.min_ratio * lamB):
        return None, info
    y, E = ctx.y[nodes, 0], ctx.E[nodes, 0]
    r_eff = 1.0 / (ctx.alpha + ctx.sys_depth ** 2)
    dA, dB, dAB = (_nb2_dev(y, E * lam, r_eff) for lam in (lamA, lamB, lamA + lamB))
    armA, armB = np.isin(nodes, r.branches_A), np.isin(nodes, r.branches_B)
    free = priv & ~armA & ~armB
    minor = armB | (free & (dB + stp.margin < np.minimum(dA, dAB)))
    stem = free & (dAB <= np.minimum(dA, dB))
    comp1, dup1, _ = _inloop(ctx, nodes[~minor], cp[~minor])
    info.update(comp_primary=round(comp1, 3), dup_primary=round(dup1, 3),
                minor_bp=float(ctx.Lraw[nodes[minor]].sum()), stem_bp=float(ctx.Lraw[nodes[stem]].sum()))
    line = stp.soup_dup if dup0 >= stp.soup_dup else stp.peel_dup
    if dup1 >= line or comp1 < max(stp.min_comp, comp0 - stp.comp_tol):
        return None, info
    return ~minor, minor | stem, info


def strain_rescue(ctx: FilterContext, cands: Dict[str, Candidate], stp: StrainParams, *, assemble, tracer,
                  tracer_kw: Optional[dict] = None) -> Tuple[Dict[str, Candidate], List[dict]]:
    """S = 1: replace every rescued strain soup by its primary strain (same name; judged by the gate) + minor strain
    (name + 'm'; parked as strain_minor), both re-walked with the readout tracer and spelled with their root's allele
    patch; the shared stems carry the other strain's flow as cavity input."""
    from functools import lru_cache
    from .phase import PhaseIndex
    phaser = lru_cache(maxsize=None)(lambda: PhaseIndex(ctx.g))
    out, log = dict(cands), []
    for bn in sorted(cands):
        c = cands[bn]
        res = strain_peel(ctx, c, phaser, stp)
        if res is None:
            continue
        if res[0] is None:
            # Only tag genuine ~1:1 ties (not asymmetric >=1.5x populations whose PE blocks were merely sparse)
            lamA_i, lamB_i = float(res[1].get("lamA", 0.0)), float(res[1].get("lamB", 0.0))
            is_true_tie = (not stp.asym_em) or (lamA_i < 1.5 * max(lamB_i, 1e-9)) or (float(res[1].get("llr_all", 0.0)) < 30.0)
            if res[1].get("phase") == "diploid_or_tie_1to1" and is_true_tie:
                c.aux["tie_1to1"] = 1.0
            log.append({"bin": bn, **res[1], "peeled": False})
            continue
        prim, mino, info = res
        stem = prim & mino
        base = np.zeros(len(c.nodes)) if c.other is None else np.asarray(c.other, np.float64)
        for kn, m, flow in ((bn, prim, info["lamB"]), (bn + "m", mino, info["lamA"])):
            k = Candidate(kn, c.nodes[m], c.copies[m], (np.asarray(c.shared, bool) | stem)[m],
                          other=(base + np.where(stem, flow, 0.0))[m])
            k.aux["root"] = c.aux.get("root", bn)
            k.aux["walks"] = tracer.trace(k.nodes, k.copies, other_flow=k.other, **(tracer_kw or {}))
            k.contigs = assemble(k.aux["walks"], k.aux["root"])
            out[kn] = k
        log.append({"bin": bn, **info, "peeled": True, "minor": bn + "m"})
    return out, log


# ----------------------------------------------------------------------------------------------
# (E) c32 non-haploid priors: diploid {0.5 lam, 1.0 lam} eukaryotes, reduced closed symbionts
# ----------------------------------------------------------------------------------------------
@dataclass
class DiploidParams:
    """A heterozygous diploid's graph has two depth levels: haplotype-resolved sequence (bubble arms, haplotigs) at
    0.5 lam and homozygous stems at 1.0 lam.  The engine already writes that as one polymer at the haplotype level
    lam_g = 0.5 lam with copy-2 stems (c32 sim: arms 1.00 x lam_g, 13 % of stem bp copy-2), but every haploid
    statistic of the readout reads the second haplotype as a second genome: two-arm bubble load 0.41 (strain soups
    >= 0.18) and haplotype-doubled INLOOP markers.  A polymer is diploid when
      * its two-arm bubbles are 1:1: the folded binomial arm ratio pi (each bubble's arms y1, y2 ~ Bin(n, p(pi)) or
        Bin(n, p(1 - pi)), exposure-corrected) fits pi_hat <= pi_max over >= min_bub bubbles (diploid 0.50; a 1:2
        strain pair 0.67, 2:3 0.60; a TIED 1:1 strain pair is depth-identical, hence the kingdom gate), and
      * it is eukaryotic by marker absence at a eukaryotic size: INLOOP BAC60/AR26 completeness <= max_comp with a
        haploid-equivalent size (k-mer bp of every membership / 2) >= min_hap_bp (excludes DPANN/CPR strain pairs;
        prokaryotic strain pairs on the c32 sim read 0.59-0.66).
      * (c39) its markers are spread at a eukaryotic density: <= max_mk_per_mb present INLOOP markers per
        haploid-equivalent Mb.  A prokaryote carries its ~60 BAC60 / AR26 markers within 1-10 Mb, so a partial or
        shattered one keeps >= 6 per Mb whatever its completeness; the low-completeness test alone let a shattered
        two-genome prokaryotic polymer through (DEV-20 shakya64 s1234: completeness 0.39, 8.8 per Mb, 1:1 arms; its
        sibling join added 10 kept misjoins).  True diploids read 1.8-4.1 (c32 sims; DEV-20's heterozygous diploid).
    Diploid polymers are never peeled or parked as strain soups, and their INLOOP duplication is read on the
    haplotype-collapsed marker vector (the lower-depth arm of every two-arm bubble dropped) for the soup gate."""
    min_bub: int = 200
    arm_frac: float = 0.10           # = StrainParams.arm_frac
    pi_max: float = 0.56
    max_comp: float = 0.45
    min_hap_bp: float = 2.0e6
    max_mk_per_mb: float = 6.0
    n_cap: float = 200.0             # per-bubble read cap (repeats in arms do not dominate the ratio fit)
    # diploid sibling join (diploid_join): the engine splits a diploid by composition (c32 0.5 % het sim: the two
    # halves' merge reads depth cd -2.1 nats, closure -58, composition +123), at 4 of 6 sim seeds x het levels.
    # A piece B joins a diploid A when B is itself 1:1 (pi_hat <= pi_max over >= join_min_bub bubbles), marker-sparse
    # (<= max_comp), at A's haplotype depth (every sample |log lam_h,A / lam_h,B| <= join_dlam), linked to A (GFA / PE /
    # bridge links between the two unitig sets >= join_min_links), and the two share at most max(1, join_collide x
    # B's present markers) INLOOP markers (one genome's pieces ~ 0 + one paralog / split allele, as gamma1 tolerates;
    # two genomes ~ completeness x markers, the INLOOP collision yardstick)
    join: bool = True
    join_min_bub: int = 50
    join_min_bp: float = 150_000.0
    join_dlam: float = 0.10
    join_min_links: int = 20
    join_collide: float = 0.10


def eukaryotic_markers(comp: float, present: float, hap_bp: float, dpp: DiploidParams) -> bool:
    """c32 + c39 kingdom test of the diploid signature: INLOOP completeness <= max_comp at a haploid-equivalent size
    >= min_hap_bp, with <= max_mk_per_mb present markers per haploid-equivalent Mb."""
    return comp <= dpp.max_comp and hap_bp >= dpp.min_hap_bp and present <= dpp.max_mk_per_mb * hap_bp / 1e6


def diploid_signature(ctx: FilterContext, nodes: np.ndarray, cp: np.ndarray, arm_frac: float, comp: float,
                      dpp: DiploidParams) -> Dict[str, float]:
    """-> dip_* features + 'diploid' (0/1) + 'scg_dup_frac_hapc' (duplication on the haplotype-collapsed markers)."""
    g = ctx.g
    inb = np.zeros(g.n, bool)
    inb[nodes] = True
    both = inb[g.bub_v1] & inb[g.bub_v2]
    v1, v2 = g.bub_v1[both], g.bub_v2[both]
    y1, y2 = ctx.y[v1].sum(1), ctx.y[v2].sum(1)
    e1, e2 = ctx.E[v1].sum(1), ctx.E[v2].sum(1)
    pi, llr = arm_ratio_fit(y1, y2, e1, e2, dpp.n_cap) if len(v1) else (0.5, 0.0)
    hap_bp = 0.5 * float((ctx.Lu[nodes] * cp).sum())
    vec0 = np.asarray((_marker_csr(ctx)[nodes].T @ cp)).ravel() if len(ctx.mk_u) else np.zeros(len(ctx.mk_bac))
    present = float((vec0 > 0.3).sum())                 # = features' scg_present
    dip = (len(v1) >= dpp.min_bub and arm_frac >= dpp.arm_frac and pi <= dpp.pi_max
           and eukaryotic_markers(comp, present, hap_bp, dpp))
    arms = np.unique(np.concatenate([v1, v2]))
    lam_h = (ctx.y[arms].sum(0) + 0.25) / np.maximum(ctx.E[arms].sum(0), 1e-9)
    out = {"dip_pi": pi, "dip_llr": round(llr, 2), "dip_nbub": float(len(v1)), "dip_hap_bp": hap_bp,
           "dip_mk_per_mb": round(present / max(hap_bp / 1e6, 1e-9), 3),
           "dip_lam_h": [round(float(x), 3) for x in lam_h], "diploid": float(dip)}
    if dip and len(ctx.mk_u):
        minor = np.where(y1 / np.maximum(e1, 1e-9) < y2 / np.maximum(e2, 1e-9), v1, v2)
        drop = np.isin(nodes, minor)
        vec = np.asarray((_marker_csr(ctx)[nodes].T @ np.where(drop, 0.0, cp))).ravel()
        out["scg_dup_frac_hapc"] = _dom_stats(ctx, vec)[2]
    return out


def _cross_links(ctx: FilterContext, a: np.ndarray, b: np.ndarray) -> int:
    """GFA + PE + bridge links between two unitig sets."""
    g = ctx.g
    ina, inb = np.zeros(g.n, bool), np.zeros(g.n, bool)
    ina[a], inb[b] = True, True
    n = 0
    for ea, eb in ((g.gfa_a, g.gfa_b), (g.pe_a, g.pe_b), (g.br_a, g.br_b)):
        if len(ea):
            ua, ub = np.asarray(ea) >> 1, np.asarray(eb) >> 1
            n += int(((ina[ua] & inb[ub]) | (inb[ua] & ina[ub])).sum())
    return n


def diploid_join(ctx: FilterContext, cands: Dict[str, Candidate], dpp: DiploidParams, *, assemble, tracer,
                 tracer_kw: Optional[dict] = None) -> Tuple[Dict[str, Candidate], List[dict]]:
    """Join the pieces of a diploid eukaryote the engine split by composition (DiploidParams.join): every diploid
    candidate A (largest first) absorbs each linked 1:1 marker-sparse piece B at its haplotype depth that shares at
    most max(1, join_collide x B's markers) INLOOP markers with it; the union is re-walked with the readout tracer and
    keeps A's name and root."""
    sig, vec = {}, {}
    for bn, c in cands.items():
        if c.bp < dpp.join_min_bp:
            continue
        nodes, cp = np.asarray(c.nodes, np.int64), np.asarray(c.copies, np.float64)
        comp, _, v = _inloop(ctx, nodes, cp)
        arm, _ = _strain_load(ctx, nodes, cp, v)
        s = diploid_signature(ctx, nodes, cp, arm, comp, dpp)
        s["comp"] = comp
        sig[bn], vec[bn] = s, v
    out, log, used = dict(cands), [], set()
    hosts = sorted((bn for bn, s in sig.items() if s["diploid"] >= 1.0), key=lambda b: -cands[b].bp)
    for A in hosts:
        if A in used:
            continue
        la = np.asarray(sig[A]["dip_lam_h"])
        for B in sorted(sig, key=lambda b: -cands[b].bp):
            if B == A or B in used or B in hosts and hosts.index(B) < hosts.index(A):
                continue
            s = sig[B]
            if not (s["dip_nbub"] >= dpp.join_min_bub and s["dip_pi"] <= dpp.pi_max and s["comp"] <= dpp.max_comp):
                continue
            lb = np.asarray(s["dip_lam_h"])
            ok = (la > 2.0) | (lb > 2.0)
            dl = float(np.max(np.abs(np.log(la[ok] / lb[ok])))) if ok.any() else 99.0
            pa, pb = vec[A] > 0.3, vec[B] > 0.3
            collide = float((pa & pb).sum() / max(pb.sum(), 1))
            links = _cross_links(ctx, out[A].nodes, cands[B].nodes)
            rec = {"host": A, "piece": B, "piece_bp": cands[B].bp, "dlam": round(dl, 3), "collide": round(collide, 3),
                   "n_markers_piece": int(pb.sum()), "links": links, "pi": s["dip_pi"]}
            n_col = int((pa & pb).sum())
            if dl > dpp.join_dlam or n_col > max(1, int(dpp.join_collide * pb.sum())) or links < dpp.join_min_links:
                log.append({**rec, "joined": False})
                continue
            a, b = out[A], cands[B]
            # a unitig owned by both pieces (pair membership of A and B) becomes one entry with both copies; the
            # other piece's flow on it is now internal
            uq, inv = np.unique(np.concatenate([a.nodes, b.nodes]), return_inverse=True)
            both2 = np.bincount(inv, minlength=len(uq)) > 1
            sh = np.zeros(len(uq), bool)
            np.logical_or.at(sh, inv, np.concatenate([np.asarray(a.shared, bool), np.asarray(b.shared, bool)]))
            oth = None
            if a.other is not None or b.other is not None:
                oth = np.bincount(inv, np.concatenate([np.zeros(len(a.nodes)) if a.other is None else a.other,
                                                       np.zeros(len(b.nodes)) if b.other is None else b.other]),
                                  minlength=len(uq))
                oth[both2] = 0.0
            k = Candidate(A, uq, np.bincount(inv, np.concatenate([a.copies, b.copies]).astype(np.float64),
                                             minlength=len(uq)).astype(np.asarray(a.copies).dtype), sh, other=oth)
            k.aux["root"] = a.aux.get("root", A)
            k.aux["walks"] = tracer.trace(k.nodes, k.copies, other_flow=k.other, **(tracer_kw or {}))
            k.contigs = assemble(k.aux["walks"], k.aux["root"])
            out[A] = k
            del out[B]
            used.add(B)
            vec[A] = vec[A] + vec[B]
            log.append({**rec, "joined": True})
    return out, log


@dataclass
class ReducedParams:
    """Ultra-small reduced genomes (DPANN archaea, CPR / Patescibacteria, insect endosymbionts) lost most canonical
    single-copy genes: whole 0.8-1.0 Mb Parvarchaeum / Micrarchaeum genomes read 4-31 % INLOOP-complete (c16 sec. 7).
    A polymer of min_bp-max_bp that is topologically closed (circular, or < max_open open walk ends), densely
    coding (>= min_cds) and free of marker duplication is a self-contained replicon whatever its marker count: the
    marker-count shatter rules (mid_shattered_low_scg, zero_scg_microtangle) never park it."""
    min_bp: float = 400_000.0        # N. equitans 0.49 Mb
    max_bp: float = 1_500_000.0
    max_open: int = 5
    min_cds: float = 0.85
    max_dup: float = 0.0


def reduced_closed(f: Dict[str, float], rpp: ReducedParams) -> bool:
    open_ends = f["dead_ends"] + f["cut_ends"]
    return bool(rpp.min_bp <= f["bp"] <= rpp.max_bp and (f["circ_frac"] >= 0.5 or open_ends < rpp.max_open)
                and f["cds_frac"] >= rpp.min_cds and f["scg_dup_frac"] <= rpp.max_dup)


# ----------------------------------------------------------------------------------------------
# (B) calibrated cross-kingdom replicon gate
# ----------------------------------------------------------------------------------------------
GATE_FEATURES = ("dchi", "embr", "dup", "frag", "lw", "att", "pdz", "ptnf", "circ")


def _nz(x, default=0.0):
    return default if x is None or not np.isfinite(x) else float(x)


@dataclass
class GateParams:
    """Frozen, physically interpretable gate (one config for every tier / kingdom).  Each rule needs
    POSITIVE evidence of badness; everything else is kept (asymmetry: losing a replicon costs more than
    keeping a shard)."""
    small_bp: float = 150_000.0      # below: a polymer must look like a self-contained replicon
    # soup evidence (any size)
    dup_soup: float = 0.50           # >= half of the INLOOP marker set duplicated => >= 2 genomes (GOOD max 0.40)
    # c28 (c27 F8) shattered soup: a prokaryotic polymer whose calibration-spelled N50 is below shatter_n50 AND whose
    # markers are duplicated (>= shatter_dup of its domain, >= shatter_extra excess copies) is fragments of related
    # genomes, not one genome: all 5 hand-audited 5-15 Mb wild15 v4.0 kept bins (N50 391-1,432 bp, dup 0.17-0.36)
    # passed the 0.50 line (shatter_n50 = 0 = off).  MBARC g15's 23-32 %-contaminated soup reads dup 0.00-0.08
    # in-loop and is out of reach of any marker-duplication rule (c28)
    shatter_n50: float = 2_500.0
    shatter_dup: float = 0.15
    shatter_extra: float = 3.0
    # c39: which polymers soup_shattered spares.  "all" (c28): the engine's sparse-SCG eukaryote class, a size / marker
    # count rule that wild bacterial soups also meet (c38: reims' two stacks, 24.5 Mb, with 13+ excess copies).
    # "diploid": only polymers with c32's 1:1 two-level signature (haplotype-doubled markers explain the
    # duplication; DEV-20's heterozygous diploid eukaryote reads N50 2.1-4.0 kb, dup 0.14-0.26, 3.5-6.8 excess
    # copies, at the shatter line).  "none": no exemption.  DEV-20 eukaryotes' coding density (0.58-0.97) overlaps
    # prokaryotes', so it is no eukaryote evidence
    shatter_euk_exempt: str = "diploid"
    # v4.1-r2 / purity-s1 shattered non-diploid microtangle, sub-gene mixture & mega-dustball gates
    # (evaluated on emitted FASTA contigs, closing both geom-N50 Loophole A and birthday-paradox Loophole B):
    dust_min_bp: float = 500_000.0
    dust_sub1k_n50: float = 1_000.0
    dust_sub1k_min_ctg: int = 500
    dust_sub1k_max_comp: float = 0.15
    subgene_mix_min_bp: float = 1_000_000.0
    subgene_mix_min_ctg: int = 1_500
    mega_dust_min_bp: float = 5_000_000.0
    mega_dust_n50: float = 1_500.0
    mega_dust_min_ctg: int = 3_000
    mega_dust_max_comp: float = 0.35
    # small replicon evidence
    contig_n50: float = 15_000.0     # legacy contiguity: N50 >= 15 kb and >= 25% of bp
    contig_frac: float = 0.25
    sig_depth: float = 8.0           # legacy: weak small bins need a marker, depth >= 8 or >= 50 kb
    sig_bp: float = 50_000.0
    # fragment-of-parent (S >= 2 only: one sample cannot separate co-abundance from coincidence)
    fop_dz: float = 1.0              # depth profile within 1 sd of a >= 3x larger polymer in every sample ...
    fop_tnf: float = 10.0            # ... and composition within 10x of the same-genome Hellinger expectation
    # distinct small replicon (S >= 2): not co-abundant with, and compositionally foreign to, any larger polymer
    dist_dz: float = 3.0
    dist_tnf: float = 30.0
    dist_n50: float = 10_000.0         # largest contig (bp) ...
    dist_frac: float = 0.20            # ... and its share of the polymer


SHATTER_EXEMPT = ("all", "diploid", "none")


def shatter_exempt(f: Dict[str, float], gp: GateParams) -> bool:
    """c39: is a shattered, duplicated polymer spared by soup_shattered (GateParams.shatter_euk_exempt)?"""
    mode = gp.shatter_euk_exempt
    if mode == "all":
        return bool(_nz(f.get("euk_sparse")))
    if mode == "diploid":
        return f.get("diploid", 0.0) >= 1.0
    if mode == "none":
        return False
    raise ValueError(f"shatter_euk_exempt={mode!r}: expected one of {SHATTER_EXEMPT}")


def shatter_counterfactual(f: Dict[str, float], S: int, gp: GateParams, stp: Optional[StrainParams]) -> Optional[dict]:
    """c39: for a polymer that meets soup_shattered's contiguity + duplication test and that some exemption mode could
    spare (sparse-SCG eukaryote class or diploid), the gate decision under every mode (manifest audit record)."""
    if not (f["n50"] < gp.shatter_n50 and f["scg_dup_frac"] >= gp.shatter_dup
            and _nz(f.get("scg_extra")) >= gp.shatter_extra
            and (_nz(f.get("euk_sparse")) or f.get("diploid", 0.0) >= 1.0)):
        return None
    from dataclasses import replace
    return {m: gate_decision(f, S, replace(gp, shatter_euk_exempt=m), stp) for m in SHATTER_EXEMPT}


def gate_decision(f: Dict[str, float], S: int, gp: GateParams = GateParams(),
                  stp: Optional[StrainParams] = None) -> Optional[str]:
    """None = keep; otherwise the park reason.  stp (S = 1 only): park strain soups the peel could not rescue."""
    bp = f["bp"]
    dip = f.get("diploid", 0.0) >= 1.0          # c32: haplotype-doubled markers are one genome's
    if (f.get("scg_dup_frac_hapc", f["scg_dup_frac"]) if dip else f["scg_dup_frac"]) >= gp.dup_soup:
        return "soup_scg_dup"
    if (f["n50"] < gp.shatter_n50 and f["scg_dup_frac"] >= gp.shatter_dup
            and _nz(f.get("scg_extra")) >= gp.shatter_extra and not shatter_exempt(f, gp)):
        return "soup_shattered"
    if (S == 1 and stp is not None and not dip
            and (is_strain_soup(f["bub_arm_frac"], f["euk_sparse"], f["scg_dup_frac"], stp)
                 or (f.get("tie_1to1", 0.0) >= 1.0 and f["bub_arm_frac"] >= stp.tie_arm_frac
                     and is_strain_soup(f["bub_arm_frac"], f["euk_sparse"], f["scg_dup_frac"], stp, stp.peel_dup)))):
        return "soup_strain"
    closed = f["circ_frac"] >= 0.5
    if bp < gp.small_bp:
        # c19: a small replicon whose depth follows lamA + lamB of a forked strain pair (and no single polymer) is
        # carried by both strains -- its sequence is a two-strain allele mixture, never one genome's bin
        if (S >= 3 and _nz(f.get("sis_dz"), 99.0) < gp.fop_dz and _nz(f.get("sis_one_dz"), 0.0) >= gp.fop_dz):
            return "sister_shared"
        if closed:
            return None
        dz, ptnf = _nz(f.get("par_dz"), 99.0), _nz(f.get("par_tnf"), 1e3)
        contig_ok = f["n50"] >= gp.contig_n50 and f["n50_frac"] >= gp.contig_frac
        sig_ok = f["scg_present"] >= 1 or f["tot_depth"] >= gp.sig_depth or bp >= gp.sig_bp
        if S >= 2 and dz < gp.fop_dz and ptnf < gp.fop_tnf:
            return "fragment_of_parent"
        if contig_ok and sig_ok:
            return None
        # distinct small replicon with ONE dominant contig: largest contig >= dist_n50 and >= dist_frac of the
        # polymer (c7: largest contig rather than N50 -- a bridging / joining readout adds short contigs that move
        # N50/bp across the line without changing the replicon: S4 pO157 0.206 -> 0.193 at an unchanged 12.2 kb N50,
        # largest contig 26.1 kb = 0.41; a relaxation: everything the N50 rule kept is still kept)
        mfrac = _nz(f.get("max_frac"), f["n50_frac"])
        if (S >= 2 and dz >= gp.dist_dz and ptnf >= gp.dist_tnf
                and mfrac * bp >= gp.dist_n50 and mfrac >= gp.dist_frac):
            return None
        return "sub150k_incoherent"
    # legacy mid-size shatter rules (v2.7c), on the polymer's own marker count
    scg, n50, nc = f["scg_present"], f["n50"], f["n_ctg"]
    if closed or f.get("reduced_closed", 0.0) >= 1.0:     # c32: closed reduced genomes are not marker-counted
        return None
    if bp < 500_000 and ((scg < 15 and n50 < 5_000) or (scg == 0 and n50 < 15_000 and nc >= 25)):
        return "mid_shattered_low_scg"
    if bp < 1_500_000 and scg == 0 and n50 < 3_000 and nc >= 200:
        return "zero_scg_microtangle"
    en50 = _nz(f.get("emitted_n50"), n50)
    enc = _nz(f.get("emitted_n_ctg"), nc)
    if (not dip and bp >= gp.dust_min_bp and en50 < gp.dust_sub1k_n50
            and enc >= gp.dust_sub1k_min_ctg and _nz(f.get("scg_comp")) < gp.dust_sub1k_max_comp):
        return "shattered_microtangle"
    if (not dip and bp >= gp.subgene_mix_min_bp and en50 < gp.dust_sub1k_n50
            and enc >= gp.subgene_mix_min_ctg):
        return "shattered_subgene_mix"
    if (not dip and bp >= gp.mega_dust_min_bp and en50 < gp.mega_dust_n50
            and enc >= gp.mega_dust_min_ctg and _nz(f.get("scg_comp")) < gp.mega_dust_max_comp):
        return "shattered_dustball"
    return None


# ----------------------------------------------------------------------------------------------
# driver
# ----------------------------------------------------------------------------------------------
FILTER_VERSION = "c3-replicon-filter-v1"
SHIELD_VERSION = "c3-replicon-filter-v1+c8-purity-shield-v1"
STRAIN_VERSION = "+c13-s1-strain-v1"
NONHAP_VERSION = "+c32-nonhaploid-v1"


def apply_filter(g: Graph, f, uemb, members: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]],
                 paths: Dict[str, List[Walk]], *, h_c0: float = 42.0, min_bin_bp: int = 15000,
                 sp: SplitParams = SplitParams(), gp: GateParams = GateParams(),
                 shp: Optional[ShieldParams] = ShieldParams(), stp: Optional[StrainParams] = StrainParams(),
                 verbose: bool = True, seq_patch: Optional[Dict[str, Dict[int, bytes]]] = None, tracer=None,
                 tracer_kw: Optional[dict] = None, seed: int = 1234, sisters: Sequence[Tuple[str, str]] = (),
                 backend: Optional[str] = None, dpp: Optional[DiploidParams] = None,
                 rpp: Optional[ReducedParams] = None):
    """members: bin -> (unitigs, copies, shared flags[, other polymers' flow]); paths: bin -> walks (engine
    readout); seq_patch: bin -> read-backed sister alleles (c2), inherited by split children and shield parts of
    that bin; tracer / tracer_kw: the engine readout's WalkTracer and kwargs, reused to re-walk split children and
    shielded polymers.  shp = None reproduces the c7 filter (no purity shield).  stp = None: no c13 S = 1 strain
    peel / soup_strain gate (c12).  seed: the run seed (UEMB between-genome calibration sample).  sisters: bin
    name pairs of the engine's forked strain sisters (c19 sister_shared gate).  dpp / rpp: c32 diploid test and
    reduced closed-genome guard (None: off, byte-identical to b61bbf67).
    Returns (contigs_by_bin, paths_by_bin, reject reasons, report) for readout.write_bins."""
    from dataclasses import asdict
    # R2D B2 hot-swap guard: a slot that imported v7 readout at start (EcologyObserver / warmup) and lazily imports
    # this module at emit gets the v7 readout without assemble_contigs_geom; fall back to assemble_contigs (same
    # contig lengths, it only also spells the sequence) instead of dying with ImportError after solve.
    try:
        from .readout import Adjacency, assemble_contigs, assemble_contigs_geom
    except ImportError:
        from .readout import Adjacency, assemble_contigs
        assemble_contigs_geom = None
    from .walks import WalkTracer, trace_walks
    ctx = build_context(g, f, uemb, h_c0=h_c0, seed=seed, backend=backend)
    ctx.dip, ctx.red = dpp, rpp
    adj = Adjacency(g)
    asm = lambda ws, root: assemble_contigs(g, adj, ws, patch=(seq_patch or {}).get(root))
    cands = {}
    for bn, m in members.items():
        idx, cp, sh = m[:3]
        oth = np.asarray(m[3], np.float64) if len(m) > 3 and m[3] is not None else None
        c = Candidate(bn, np.asarray(idx, np.int64), np.asarray(cp), np.asarray(sh, bool), other=oth)
        c.aux["root"] = bn
        c.contigs = asm(paths[bn], bn)
        cands[bn] = c
    if tracer is None:
        tracer = WalkTracer(g)
    topo = {}

    # c19: the contiguity tests (split guard, gate geometry) were calibrated on walks that cross repeats by
    # elimination (c11 two_copy); readout contigs that end at unspanned repeats would read as shattered there
    # (S1: a strain soup split slipped through at retention 0.84 vs 0.11; three small replicons fell under the
    # 15 kb N50 line), so they are measured on that walk rule while the emitted contigs keep the evidence gate
    calib_kw = {**(tracer_kw or {}), "join_policy": "two_copy"} if (tracer_kw or {}).get("join_policy") == "spanned" \
        else None

    def guard(nodes, copies, other):
        """Contig lengths of a node multiset on the GFA topology (bridges removed, no walk-end joins)."""
        if not topo:
            g0 = g.without_bridges()
            topo.update(g=g0, tr=WalkTracer(g0), adj=Adjacency(g0))
        ws = topo["tr"].trace(nodes, copies, other_flow=other,
                              **{**(calib_kw or tracer_kw or {}), "enable_join": False})
        asm_len = assemble_contigs if assemble_contigs_geom is None else assemble_contigs_geom
        return [len(s) for _, _, s in asm_len(topo["g"], topo["adj"], ws)]

    cands, splits = split_rescue(ctx, cands, assemble=asm, tracer=tracer, sp=sp, tracer_kw=tracer_kw, guard=guard)
    split_kids = {k for r in splits if "rejected" not in r for k in r["children"]}
    # (E) c32: diploid sibling join (pieces of one heterozygous eukaryote the engine split by composition)
    joins = []
    if dpp is not None and dpp.join:
        cands, joins = diploid_join(ctx, cands, dpp, assemble=asm, tracer=tracer, tracer_kw=tracer_kw)
        if verbose and joins:
            print("[diploid_join]", joins, flush=True)
    # (D) c13 S = 1 strain soups: primary-strain peel where it rescues the primary (the gate parks the rest)
    strains = []
    if stp is not None and g.S == 1:
        cands, strains = strain_rescue(ctx, cands, stp, assemble=asm, tracer=tracer, tracer_kw=tracer_kw)
        if verbose:
            for r in strains:
                print("[strain]", r, flush=True)
    minors = {r["minor"] for r in strains if r["peeled"]}
    # (C) near-complete purity shield: peel INLOOP conflict pieces (parked as purity_peel); both parts are re-walked
    # with the readout tracer, its kwargs and cavity inputs, and spelled with their root's allele patch
    peels, peeled = [], set()
    if shp is not None:
        tk = tracer_kw or {}
        for bn in sorted(cands):
            if bn in minors:                   # parked as strain_minor whatever the shield finds
                continue
            c = cands[bn]
            res = shield_peel(ctx, c, shp)
            if res is None:
                continue
            lab, info = res
            kc = Candidate(bn, c.nodes[~lab], c.copies[~lab], c.shared[~lab],
                           other=None if c.other is None else c.other[~lab])
            pc = Candidate(bn + "x", c.nodes[lab], c.copies[lab], c.shared[lab],
                           other=None if c.other is None else c.other[lab])
            for x in (kc, pc):
                x.aux["root"] = c.aux.get("root", bn)
                x.aux["walks"] = tracer.trace(x.nodes, x.copies, other_flow=x.other, **tk)
                x.contigs = asm(x.aux["walks"], x.aux["root"])
            cands[bn], cands[bn + "x"] = kc, pc
            peeled.add(bn + "x")
            peels.append({"bin": bn, **info})
    final = {bn: c for bn, c in cands.items() if c.bp >= min_bin_bp}
    # c35: candidates that fell under min_bin_bp after split / strain peel / shield (or spelled short) are never
    # written; the readout ledger counts them (report["_dropped_contigs"] stays out of the manifest)
    dropped = {bn: c for bn, c in cands.items() if c.bp < min_bin_bp}
    names = sorted(final)
    if calib_kw is not None and names:
        ctr = WalkTracer(g, backend=backend)    # own instance: readout walk stats stay the readout's
        geom_mem = {bn: (final[bn].nodes, final[bn].copies, final[bn].other) for bn in names}
        geom_ws = trace_walks(g, geom_mem, tracer=ctr, backend=backend, **calib_kw)
        def asm_geom(ws, root):
            if assemble_contigs_geom is None:
                return asm(ws, root)
            return assemble_contigs_geom(g, adj, ws, patch=(seq_patch or {}).get(root))
        for bn in names:
            c = final[bn]
            c.aux["geom_walks"] = geom_ws[bn]
            if c.bp < gp.small_bp:
                c.aux["geom"] = asm(c.aux["geom_walks"], c.aux.get("root", bn))
            else:
                c.aux["geom"] = asm_geom(c.aux["geom_walks"], c.aux.get("root", bn))
    fl = [features(ctx, final[bn]) for bn in names]
    pos = {bn: i for i, bn in enumerate(names)}
    relational(ctx, [final[bn] for bn in names], fl,
               sisters=[(pos[a], pos[b]) for a, b in sisters if a in pos and b in pos])
    reject, feats, nonhap, shat = {}, {}, {}, {}
    c32_keys = ("diploid", "reduced_closed")
    for bn, fe in zip(names, fl):
        reject[bn] = ("purity_peel" if bn in peeled else "strain_minor" if bn in minors
                      else gate_decision(fe, g.S, gp, stp))
        cf = None if bn in peeled or bn in minors else shatter_counterfactual(fe, g.S, gp, stp)
        if cf is not None:
            shat[bn] = {"gate": reject[bn], "by_mode": cf,
                        **{k: round(float(_nz(fe.get(k))), 4) for k in ("bp", "n50", "scg_dup_frac", "scg_extra",
                                                                         "scg_present", "scg_comp", "cds_frac",
                                                                         "euk_sparse", "diploid")}}
        feats[bn] = {k: (round(v, 4) if isinstance(v, float) and np.isfinite(v) else v) for k, v in fe.items()}
        if any(fe.get(k, 0.0) >= 1.0 for k in c32_keys):
            hap = (reject[bn] if bn in peeled or bn in minors
                   else gate_decision({k: v for k, v in fe.items() if k not in c32_keys}, g.S, gp, stp))
            nonhap[bn] = {"diploid": bool(fe.get("diploid", 0.0) >= 1.0),
                          "reduced_closed": bool(fe.get("reduced_closed", 0.0) >= 1.0),
                          "haploid_gate": hap, "gate": reject[bn]}
    out_paths = {bn: (final[bn].aux["walks"] if "walks" in final[bn].aux else paths[bn]) for bn in names}
    # c19: a sub-150 kb replicon is emitted in the spelling its coherence was judged on (the calibration walks):
    # spelled with the repeat gate a small IS-dense replicon falls apart into fragments too short to align
    # (xk_micro_S4 s99: 7 -> 27 contigs, 24 % of its bp read as foreign); genome-scale bins keep the gate
    small_geom = sorted(bn for bn in names if "geom" in final[bn].aux and final[bn].bp < gp.small_bp)
    for bn in small_geom:
        final[bn].contigs, out_paths[bn] = final[bn].aux["geom"], final[bn].aux["geom_walks"]
    report = {"version": (FILTER_VERSION if shp is None else SHIELD_VERSION) + (STRAIN_VERSION if stp else "")
                         + (NONHAP_VERSION if dpp is not None or rpp is not None else ""),
              "split_params": asdict(sp), "gate_params": asdict(gp),
              "shield_params": asdict(shp) if shp is not None else None,
              "strain_params": asdict(stp) if stp is not None else None,
              "diploid_params": asdict(dpp) if dpp is not None else None,
              "reduced_params": asdict(rpp) if rpp is not None else None, "nonhaploid": nonhap,
              "diploid_joins": joins, "shatter_exempt": shat,
              "chi_ref": round(ctx.chi_ref, 5), "emb_ref": round(ctx.emb_ref, 5), "splits": splits,
              "shield": peels, "strain": strains, "n_candidates": len(names),
              "n_small_calibration_spelled": len(small_geom),
              "n_parked": int(sum(r is not None for r in reject.values())),
              "features": feats, "split_children": sorted(split_kids),
              "roots": {bn: final[bn].aux.get("root", bn) for bn in names},
              "dropped_small": [{"bin": bn, "root": c.aux.get("root", bn), "bp": c.bp, "n_contigs": len(c.contigs),
                                 "n_circular": sum(1 for _, ci, _ in c.contigs if ci)}
                                for bn, c in sorted(dropped.items())],
              "_dropped_contigs": {bn: c.contigs for bn, c in dropped.items()}}
    if verbose:
        from collections import Counter
        print(f"[replicon_filter] {len(names)} polymers, {sum('rejected' not in r for r in splits)} splits "
              f"({sum('rejected' in r for r in splits)} rejected), strain soups {len(strains)} "
              f"(peeled {sum(r['peeled'] for r in strains)}), shield peeled {len(peels)} polymers / "
              f"{sum(p['peeled_bp'] for p in peels) / 1e3:.0f} kb, parked "
              f"{dict(Counter(r for r in reject.values() if r))}", flush=True)
        if shat:
            print(f"[shatter_exempt] mode {gp.shatter_euk_exempt}: "
                  + "; ".join(f"{bn} {v['bp'] / 1e6:.1f} Mb gate={v['gate']} by_mode={v['by_mode']}"
                              for bn, v in sorted(shat.items())), flush=True)
        if dpp is not None or rpp is not None:
            print(f"[nonhaploid] diploid {sum(v['diploid'] for v in nonhap.values())}, reduced_closed "
                  f"{sum(v['reduced_closed'] for v in nonhap.values())}, gate changed "
                  f"{sum(v['haploid_gate'] != v['gate'] for v in nonhap.values())}: {nonhap}", flush=True)
    return {bn: final[bn].contigs for bn in names}, out_paths, reject, report
