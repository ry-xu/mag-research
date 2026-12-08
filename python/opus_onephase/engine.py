"""opus_onephase.engine -- ONE free energy, ONE multilevel inference.

There is no "assembly" stage and no "binning" stage.  The only latent object is the membership field
C_u (subset of polymers, |C_u| <= 2, or copy-2 of one polymer) on every lossless unitig u.

    F(C) = sum_u  D_NB2(y_u | E_u * sum_{g in C_u} lam_g, r_eff)    [additive NB2 + #834 cavity variance]
         + sum_u  H_Gamma(tnf_u, C_g)                               [universal 136-D Hellinger-Gamma TNF]
         + sum_g  beta(lam_g) * #open_ends(g)                       [Kirchhoff two-sided support]
         + gamma * sum_g sum_m (M_gm - 1)_+                         [INLOOP_BAC60/AR26 SCG exclusion]
         + eta   * #phased_bubbles_merged                           [haploid allele exclusion on forked strains]
         + kappa * #polymers

Key mathematical invariants:
  * Exact cancellation-free NB2 deviance (exact at y=0, saturating smoothly at 1/sys_depth^2 for high y)
    with cavity moment propagation for shared pair memberships.
  * Universal 136-D Hellinger^2 composition (no PCA dimension loss, no matrix inversion, zero failure on
    viromes with short contigs): mu_H(N_A, N_B) = v_H(N_A) + v_H(N_B), v_H(N) = (c0/2)/(N+a0) + (c1/2)/(1+N/L_iso).
  * Same free energy governs fine unitig moves (incl. shared pairs & copy-2) and coarse polymer merges
    (exact graph open-end closures first, then 136-D Hellinger+depth kNN).
  * Guarded strain-fork moves split prokaryotic sister-strain polymers into (A, B) with shared stems and
    post-fork haploid exclusion, while protecting diploid eukaryotes and phage microdiversity.
  * Starved-sister forks (minor allele arms ejected into fragments while the major strain kept the shared core) are
    phased from one-arm bubbles, gated by Kirchhoff stem conservation (a significant fraction of stems carries
    lamA + lamB), and copy-share the core; on forked sisters, Kirchhoff through-flow (both polymers close both ends
    of u) relaxes the pair depth guard and each membership's open ends cost that polymer's own beta.
  * Readout spells each sister's copy of a copy-shared stem with its own read-backed alleles (alleles.py).
"""
from __future__ import annotations

import math
import os
import time
from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

import numba as nb
import numpy as np

from . import rust_bridge as _rb


@dataclass
class Params:
    # NB2 depth + #834 cavity variance
    alpha: float = 0.04          # unitig-level NB2 overdispersion
    sys_depth: float = 0.18      # within-genome systematic log-depth sd (cluster variance floor)
    # 136-D Hellinger-Gamma composition (universal across bacteria, archaea, euks, viruses)
    tnf_a0: float = 13.6         # Dirichlet pseudocount (0.1 per canonical 4-mer)
    h_c0: float = 42.0           # shot-noise slope (H^2 * W at small W; auto-calibrated if enough unitigs)
    h_c1: float = 0.0008         # intra-genome heterogeneity plateau (H^2 at ~50 kb)
    h_liso: float = 250000.0     # isochore averaging length (bp)
    h_floor: float = 0.00020     # irreducible chromosome-to-chromosome H^2 variance floor
    h_between: float = 0.015     # local between-species H^2 scale
    h_k: float = 3.5             # Gamma shape (exact universal length-calibrated Hellinger LLR)
    h_island_cap: float = 14.0   # exact genomic-island mixture cap (-log eps; saturates HGT/isochore outliers)
    # Kirchhoff two-sided topological support
    beta0: float = 1.0           # open-end penalty at zero depth
    beta1: float = 0.6           # + per unit of k-mer coverage
    beta_max: float = 12.0
    rho_pe: float = 0.5          # closure credit of a PE (gap) link (pe95) vs exact GFA overlap
    rho_pe_raw: float = 0.35     # closure credit when pe_kind == 'total_links' (unfiltered raw PE)
    pe_min: float = 2.0          # min pooled PE links (pe95)
    pe_min_raw: float = 4.0      # min pooled PE links when pe_kind == 'total_links'
    pe_min_cond: float = 0.02    # min PE conductance (pe95)
    pe_min_cond_raw: float = 0.08  # min PE conductance (total_links; kills cook2024 hairballs)
    depth_neff_cap: float = 8.0  # cluster-mean depth precision scales up to N_eff=8 (20kb blocks)
    # polymer-merge depth evidence (_merge_depth_cost): from rank1_min_samples samples on, one positional log-offset
    # shared by all samples + sample-island saturation (c19 "rank1"); below it, and at every S when 0, independent
    # per-sample terms (v3.x).  The offset and the saturated samples take depth degrees of
    # freedom away from the profile SHAPE that separates relatives: at S = 2 / 4 (gut-hifi-p2q, CAMI Marine) rank1
    # raised mean contamination 5.3 -> 8.2 % / 1.1 -> 3.1 % and added no genome; at S = 8 / 12 (jin-ms8, jin12) it
    # added 5 genomes at 90/5 each for <= 0.4 pp contamination (c19)
    rank1_min_samples: int = 5
    c2_pen: float = 1.5          # mild Occam prior for copy-2 repeat over copy-1
    pair_pen: float = 1.5        # Occam prior for shared {A,B} pair membership
    pair_through_tol: float = 2.0  # Kirchhoff through-flow pairs (both polymers close BOTH ends by GFA) may be up to
                                   # this many nats worse in depth than the best single before F decides
    pe_topk: int = 4             # max PE partners kept per unitig end
    # Sub-k overlap bridges (overlaps.py): exact l < k overlaps between GFA dead ends whose continuous log-odds
    # (overlap length, PE, depth agreement, overlap complexity, competitor margin) clears sigma >= bridge_p_min.
    # They are recovered junction k-mers: one topology for the final coarse V-cycle of F (closure credit
    # rho_bridge; graph-connected polymer merges only, each gated by the exact dF) and for the walk readout.
    # 0.98 matches the truth-audited precision of the c4 + c1 bridges it replaced (0.95: same DEV scores, 1.2-1.5x
    # more wrong bridges; c14 A2)
    use_bridges: bool = True
    bridge_p_min: float = 0.98
    # c28: a bridge also needs >= this many pooled PE links across it (overlap < k-1 / = k-1).  Fitted on xk_micro,
    # the log-odds let 100-118 bp overlaps through with no read pair; on wild15 that was 2.2x v3.3's bridges and 82x
    # its end-of-solve bridge merges (c21)
    bridge_min_pe_subk: float = 1.0
    bridge_min_pe_k1: float = 0.0
    # c28 (c27 F9) collision veto in the final bridge V-cycle: refuse a merge whose INLOOP duplication fraction
    # (dominant domain, = replicon_filter scg_dup_frac) exceeds the worst of its V-cycle-start sources by more than
    # this (inf = off); 20 of 112 wild15 v4.0 merges were such collisions, 84 complementary
    bridge_merge_dup_veto: float = 0.05
    rho_bridge: float = 1.0
    # readout repeat crossings (walks.WalkTracer, c11/c19): "spanned" = a walk crosses a repeat (multi-copy unitig
    # with >= 2 in-bin exits, or entered through a merge) and a walk-end join crosses a seam only on read pairs that
    # span it from single-copy sequence on both sides, beating every other exit (c19: misjoins -61 % MBARC); else the
    # contig ends there.  "two_copy" = c11 (anchored + elimination joins through MAP copy <= 2 seams; walks
    # eliminate by budget); "anchored" = without the eliminations; "all" = v3.0
    join_policy: str = "spanned"
    # c28, under "spanned" only (the two_copy calibration spelling is unchanged): F3 X-nodes (>= 2 in-bin
    # continuations on both ends) are repeats whatever their depth; F5 a step or walk-end join across a sub-k bridge
    # needs spanning read pairs; F6 zero-depth unitigs are never walked (c27)
    walk_xnode_span: bool = True
    walk_bridge_span: bool = True
    walk_skip_zero_depth: bool = True
    # c38 F3 on the full graph: an X-node is a unitig with >= 2 continuation groups on both ends in the WHOLE graph
    # (branches into other bins or unbinned count; only sequencing-error stubs are dropped and reconverging 2-arm
    # bubbles are one group).  Strict (walk_xnode_evidence False): leaving one is a crossing scored against every
    # group and needs spanning read pairs that pick an in-bin exit (DEV-20 s1234: kept misjoins -5.8 %, N50 down on
    # 15 tiers, cook2024 -58 %).  Evidence only (default): the crossing is refused only when the spanning pairs pick a
    # foreign / used exit, an unspanned one is left to the c19 / c28 rules (3 seeds: kept misjoins -1.7 %, NC / MQ
    # sums equal, HQ -1, N50 median ratio 0.996-0.997)
    walk_xnode_full: bool = True
    walk_xnode_evidence: bool = True
    # Short-insert bridge span (W2) + repeat-internal 1-SNP divergence bubble guard (W3), under "spanned" only:
    walk_bridge_total_links: bool = True   # accept oriented total_links >= min_pe on single-copy sub-k bridges
    walk_repeat_bubble_guard: bool = True  # never collapse/pop 1-SNP divergence bubbles inside multi-copy repeats
    # c28 (c27 F8) replicon gate soup_shattered: replicon_filter.GateParams.shatter_n50 (0 = off) and which polymers
    # it spares (GateParams.shatter_euk_exempt): "all" = c28 (the engine's sparse-SCG eukaryote class, a size /
    # marker-count rule that also holds wild bacterial soups: reims' 24.5 Mb, c38), "diploid" = only polymers with
    # c32's 1:1 two-level signature, whose haplotype-doubled markers explain the duplication, "none"
    gate_shatter_n50: float = 2500.0
    gate_shatter_euk_exempt: str = "diploid"
    # Auto-calibrated Graded Evolutionary Metric (UEMB, optional — auto-zeros if SNR < 1.1)
    use_uemb: bool = True
    emb_k: float = 2.0           # Gamma sharpness weight for UEMB cosine distance
    emb_c1: float = 0.06         # finite-block isochore UEMB heterogeneity (matches Hellinger h_c1/h_liso law)
    emb_floor: float = 0.025     # irreducible intra-genome UEMB (1-cos) floor
    h_iso_cap: float = 3.5       # UEMB-confirmed isochore/megaplasmid prior (-log eps_iso)
    # Exact free-energy-gated soup fission (cannot-link duplicated INLOOP SCGs + bimodal S=1)
    soup_rounds: int = 2
    soup_min_dup: float = 6.0
    soup_min_bp: float = 1.5e6
    soup_min_child_bp: float = 300000.0
    soup_min_df: float = 5.0
    # Biological conservation & priors (piecewise convex: tolerates 1 paralog/split, blocks >=2 dup soups)
    gamma1: float = 7.0          # nats for first 1.0 duplicated INLOOP SCG (paralog/split tolerance)
    gamma: float = 22.0          # nats per additional duplicated INLOOP SCG copy (>1.0)
    scg_slack: float = 0.4       # fractional copy tolerance (handles split genes)
    kappa: float = 1.0           # nats per polymer
    knn_tau: float = 1.5         # extra prior nats for graph-disconnected (kNN) merges
    s1_knn_seq_guard: bool = True  # S=1: refuse graph-disconnected (kNN) merges when sequence evidence opposes (c_seq > 0)
    use_readpaths: bool = True   # auto-load unitig_readpaths.tsv (C1p walk+phase links & triplets) when present
    max_genome_bp: float = 16e6      # prokaryotic genome-size ceiling
    max_genome_bp_euk: float = 45e6  # microbial eukaryote genome-size ceiling (sparse INLOOP SCGs)
    # Strain-fork (multi-sample differentially abundant prokaryotic sister-strain phasing)
    fork_rounds: int = 2
    fork_min_bp: float = 600000.0
    fork_max_bp: float = 12e6
    fork_min_score: float = 15.0
    fork_min_score_r2: float = 20.0  # allows nested 3-strain re-fork (e.g. E. coli O157/K12/CFT073)
    fork_min_bub: int = 35
    fork_min_bub_per_mb: float = 15.0
    fork_min_scg_s1: int = 5
    fork_min_rshift: float = 0.55  # S>=2 strain forks require cross-sample log(lamA/lamB) shift (protects clonal clouds)
    eta_fork: float = 4.0        # post-fork haploid allele exclusion (nats/bubble)
    # Starved-sister fork: the minor strain's allele arms were ejected into free fragments while the shared
    # core (depth lamA+lamB) stayed with the major strain -> phase bubbles with ONE arm in the polymer, the other
    # arm in a fragment, and copy-share the core.  Gated by Kirchhoff stem conservation d_stem ~ lamA + lamB.
    fork_sibling: bool = True
    fork_sib_frag_bp: float = 250000.0  # max bp of a fragment polymer whose nodes may be recruited as minor arms
    fork_min_kirch: float = 10.0        # min LLR (nats) that a fraction of the stems carries d_stem = lamA + lamB
    fork_min_pi: float = 0.1            # ... and that fraction must be >= this (a few over-deep repeat stems are not
                                        # a shared core)
    fork_share_tol: float = 0.5         # core BFS: share a node unless its depth contradicts lamA+lamB by > tol nats
    allele_recall: bool = True          # readout: spell each sister's copy of shared stems with its read-backed alleles
    allele_min_llr: float = 10.0        # min multi-sample trajectory LLR (nats) vs sequencing error to recall an allele
    # Schedule
    max_cand: int = 8
    sweeps: int = 4
    levels: int = 10
    knn_start_level: int = 2     # levels 0..1 coarsen via exact graph links before kNN
    knn: int = 18
    min_merge_bp: float = 1000.0
    min_bin_bp: int = 15000
    seed: int = 1234
    # Polymer completion (c6): mixture-likelihood re-merge of depth-noise-sorted fragments + copy-c absorption
    cmp_rounds: int = 4              # 0 disables both completion moves (v2.7c behaviour)
    cmp_min_host_bp: float = 100000.0
    cmp_min_guest_bp: float = 3000.0
    cmp_seq_max: float = 0.0         # composition Bayes factor must favour one polymer (veto, not driver)
    cmp_host_max_dup: float = 2.0    # never feed a duplicated-SCG soup
    cmp_em_iters: int = 30
    copy_max: int = 8
    copy_min_host_bp: float = 300000.0
    copy_max_guest_frac: float = 0.1
    copy_max_guest_bp: float = 300000.0
    # Leiden-style fast local moving (c14 A5): sweeps after the first of a level revisit only the nodes that moved
    # in the previous sweep and their topology neighbours instead of every active node (DEV-neutral; solve -33 % S1,
    # -46 % S4)
    fast_local_move: bool = True
    # c37 low-depth one-to-one read-pair links (weak_pe_links): a link between two topological dead ends that are
    # each other's only read-pair partner, whose pooled count is plausible for a true junction at the pair's depth
    # (Poisson, junction yield calibrated on the tier's own GFA junctions) and whose depths agree, joins the
    # adjacency at the PE closure credit even below pe_min / pe_min_cond.  At 3-10x the k=119 graph has ~0.02 GFA
    # edges per short unitig and its pairs cross a junction 0-3 times, so pe_min = 2 cuts most true links; a lone
    # link at 100x is implausible for a junction (yield x depth >> 1) and fails the Poisson test.
    weak_pe: bool = False
    weak_pe_alpha: float = 0.01      # min P(W <= w | Poisson(yield * min depth)) of a true junction
    weak_pe_dz: float = 3.0          # max |log depth ratio| in Poisson + systematic sd units
    weak_pe_yield: float = 0.0       # links per unit pooled touch depth of a true junction; 0 = calibrate
    # c37 closed sub-min circular replicons (run.small_circle_bins): a unitig that closes on itself (GFA or bridge
    # self-loop, the self-loop its only topology edge at both ends), spells >= circ_min_bp and sits in a polymer
    # under min_bin_bp is written as its own one-contig bin.  DEV-20, 3 seeds: +18.3 NC / HQ / MQ (plant_S4 circles);
    # misjoins and chimeric contigs / bins unchanged on every tier, N50 within 1.2 %; at seed 1234 118 of 146 emitted
    # circles are truth circular elements, 16 complete small replicons (host plasmids), 2 chromosome-derived.  0 = v4.0
    # (every sub-15 kb replicon is dropped)
    circ_min_bp: int = 1500
    prune_s1_sub1k: bool = True         # S=1 post-gate single-unitig <1kb debris hygiene (isolated/tip/discordant-depth)
    # c32 non-haploid priors (readout gates, replicon_filter.DiploidParams / ReducedParams): 1:1 two-level diploid
    # eukaryotes are not strain soups and their haplotype-doubled markers are not contamination; closed reduced
    # genomes (DPANN / CPR) are not marker-counted.  Off = b61bbf67 gates
    diploid_mode: bool = True
    reduced_guard: bool = True
    # Direction #31: explicit length- & GC-calibrated depth uncertainty bars + 2-state {lam_main, lam_main+lam_minor}
    # collapsed-core flow inference on Kirchhoff-verified bubble-connected clusters
    depth_len_uncert: bool = True
    collapsed_core_flow: bool = True
    cc_min_guest_bp: float = 30000.0
    cc_min_bub: int = 15
    cc_min_arm_frac: float = 0.03
    asym_strain_peel: bool = True
    # Direction #32: Non-Averaging Signature Buckets + Iterative Split / Sub-Cluster / Confident-Merge / Break-Soup
    bucket_solver: bool = True
    bucket_s1_only: bool = True
    bucket_k_max: int = 6
    bucket_core_bp: float = 2000.0
    bucket_core_bp2: float = 1500.0
    bucket_require_long_ctg: bool = True
    bucket_n_parts: int = 3
    bucket_outer_rounds: int = 2
    bucket_tight_tau: float = 1.0
    bucket_var_weight: float = 1.0
    bucket_conflict_veto: float = 12.0
    bucket_fix_iso_cap: bool = False
    bucket_break_min_df: float = 10.0
    bucket_break_min_bp: float = 250000.0
    bucket_break_min_child_bp: float = 100000.0
    bucket_extract_min_df: float = 8.0
    bucket_late_attach_margin: float = 0.50
    bucket_late_attach_tau: float = 0.0
    bucket_protect_euk: bool = True


# ----------------------------------------------------------------------------------------------
# Numba math primitives
# ----------------------------------------------------------------------------------------------
@nb.njit(cache=True)
def _window_tnf(seq_buf, starts, ends, lut, canon):
    nw = starts.shape[0]
    out = np.zeros((nw, 136), np.float64)
    for i in range(nw):
        s0 = starts[i]
        s1 = ends[i]
        for p in range(s0, s1 - 3):
            c0 = lut[seq_buf[p]]
            c1 = lut[seq_buf[p + 1]]
            c2 = lut[seq_buf[p + 2]]
            c3 = lut[seq_buf[p + 3]]
            if c0 < 4 and c1 < 4 and c2 < 4 and c3 < 4:
                out[i, canon[(c0 << 6) | (c1 << 4) | (c2 << 2) | c3]] += 1.0
    return out


@nb.njit(cache=True, inline="always")
def _nb2_dev(y, mu, r):
    """Exact half-deviance 0.5 * D_NB2(y | mu, r) >= 0, cancellation-free, exact at y=0."""
    if mu < 1e-12:
        mu = 1e-12
    if y <= 0.0:
        return r * math.log1p(mu / r)
    t1 = r * (y - mu) / (mu * (y + r))
    t2 = (mu - y) / (y + r)
    if t1 <= -0.999999999:
        t1 = -0.999999999
    if t2 <= -0.999999999:
        t2 = -0.999999999
    v = y * math.log1p(t1) + r * math.log1p(t2)
    return v if v > 0.0 else 0.0


@nb.njit(cache=True, inline="always")
def _vh(N, a0, c0, c1, liso, h_floor):
    return (0.5 * c0) / (N + a0) + (0.5 * c1) / (1.0 + N / liso) + 0.5 * h_floor


@nb.njit(cache=True, inline="always")
def _smin2(a, b):
    """Exact -log(exp(-a) + exp(-b)): smooth 2-component Bayesian mixture evidence."""
    if a <= b:
        d = a - b
        return a - (math.log1p(math.exp(d)) if d > -50.0 else 0.0)
    d = b - a
    return b - (math.log1p(math.exp(d)) if d > -50.0 else 0.0)


# ----------------------------------------------------------------------------------------------
# Data preparation & unsupervised calibration
# ----------------------------------------------------------------------------------------------
@dataclass
class NodeData:
    n: int
    S: int
    length: np.ndarray          # float64[n] unique (non-overlap) bp = max(len - k + 1, 1)
    y: np.ndarray               # float64[n, S] touch_reads
    E: np.ndarray               # float64[n, S] exposure
    tnf: np.ndarray             # float64[n, 136] raw 4-mer counts
    tnf_n: np.ndarray           # float64[n] sum of 4-mers per unitig
    sp_u: np.ndarray            # float32[n, 136] sqrt(p_u) on unit sphere
    pglob: np.ndarray           # float64[136]
    mu0: np.ndarray             # float64[S]
    s0d: np.ndarray             # float64[S]
    pen_new_d: np.ndarray       # float64[n] depth complexity penalty of founding a new polymer
    adj_ptr: np.ndarray
    adj_end: np.ndarray
    adj_w: np.ndarray
    mk_ptr: np.ndarray
    mk_id: np.ndarray
    mk_w: np.ndarray
    M: int
    mk_is_bac: np.ndarray
    mk_is_ar: np.ndarray
    kfrac: float
    # optional UEMB (unit vectors on S^{D_e-1}, weight=0 if unmatched)
    emb_u: np.ndarray            # float32[n, De]
    emb_w: np.ndarray            # float64[n]
    emb_De: int
    emb_c0: float
    emb_between: float
    emb_active: bool
    h_c0: float
    h_c1: float
    is_branched: np.ndarray
    bub_v1: np.ndarray
    bub_v2: np.ndarray
    calib: Dict = field(default_factory=dict)
    adj_final: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None   # adjacency incl. bridges (final V-cycle)
    tnf_u32: Optional[np.ndarray] = None                                    # zero-copy uint32[n, 136] for Rust solver
    alpha_u: Optional[np.ndarray] = None                                    # float64[n] length-calibrated excess depth var
    gc_u: Optional[np.ndarray] = None                                       # float64[n] per-unitig GC fraction
    gc_slope: Optional[np.ndarray] = None                                   # float64[S] calibrated GC-logdepth slope
    bub_left: Optional[np.ndarray] = None                                   # int64[nb] bubble left flanking stems
    bub_right: Optional[np.ndarray] = None                                  # int64[nb] bubble right flanking stems


def build_adjacency(g, P: Params, with_bridges: bool = False):
    n = g.n
    ea = [g.gfa_a, g.gfa_b]
    eb = [g.gfa_b, g.gfa_a]
    ew = [np.ones(len(g.gfa_a)), np.ones(len(g.gfa_a))]
    if with_bridges and P.use_bridges and P.rho_bridge > 0 and len(getattr(g, "br_a", ())):
        ea += [g.br_a, g.br_b]
        eb += [g.br_b, g.br_a]
        ew += [np.full(len(g.br_a), P.rho_bridge), np.full(len(g.br_a), P.rho_bridge)]
    n_pe_kept = 0
    kept_keys = np.zeros(0, np.int64)
    if len(g.pe_a):
        pw = g.pe_w.sum(1).astype(np.float64)
        pmin = P.pe_min if g.pe_kind == "pe95" else P.pe_min_raw
        cmin = P.pe_min_cond if g.pe_kind == "pe95" else P.pe_min_cond_raw
        keep = (pw >= pmin) & ((g.pe_a >> 1) != (g.pe_b >> 1))
        pa, pb, pw = g.pe_a[keep], g.pe_b[keep], pw[keep]
        if len(pa):
            end_w = np.zeros(2 * n, np.float64)
            np.add.at(end_w, pa, pw)
            np.add.at(end_w, pb, pw)
            cond = pw / np.maximum(np.maximum(end_w[pa], end_w[pb]), 1e-9)
            okc = cond >= cmin
            pa, pb, pw = pa[okc], pb[okc], pw[okc]
        if len(pa):
            A = np.concatenate([pa, pb])
            B = np.concatenate([pb, pa])
            Wt = np.concatenate([pw, pw])
            o = np.lexsort((-Wt, A))
            A, B, Wt = A[o], B[o], Wt[o]
            start = np.r_[0, np.flatnonzero(A[1:] != A[:-1]) + 1]
            rank = np.arange(len(A)) - np.repeat(start, np.diff(np.r_[start, len(A)]))
            top = rank < P.pe_topk
            kk = np.unique(np.minimum(A[top], B[top]) * (2 * n) + np.maximum(A[top], B[top]))
            kept_keys = kk
            pa, pb = kk // (2 * n), kk % (2 * n)
            n_pe_kept = len(pa)
            ea += [pa, pb]
            eb += [pb, pa]
            rpe = P.rho_pe if g.pe_kind == "pe95" else P.rho_pe_raw
            ew += [np.full(len(pa), rpe), np.full(len(pa), rpe)]
    if P.weak_pe:
        wa, wb, winfo = weak_pe_links(g, P, kept_keys)
        g.meta["weak_pe"] = winfo
        if len(wa):
            rpe = P.rho_pe if g.pe_kind == "pe95" else P.rho_pe_raw
            ea += [wa, wb]
            eb += [wb, wa]
            ew += [np.full(len(wa), rpe), np.full(len(wa), rpe)]
    a = np.concatenate(ea).astype(np.int64)
    b = np.concatenate(eb).astype(np.int64)
    w = np.concatenate(ew).astype(np.float64)
    # dedup (a,b) keeping max weight (exact GFA overlap beats PE)
    o = np.lexsort((-w, b, a))
    a, b, w = a[o], b[o], w[o]
    keep = np.ones(len(a), bool)
    keep[1:] = (a[1:] != a[:-1]) | (b[1:] != b[:-1])
    a, b, w = a[keep], b[keep], w[keep]
    ptr = np.zeros(2 * n + 1, np.int64)
    np.add.at(ptr, a + 1, 1)
    return np.cumsum(ptr), b, w, n_pe_kept


def _poisson_cdf(w: np.ndarray, lam: np.ndarray) -> np.ndarray:
    """P(W <= w) for W ~ Poisson(lam), elementwise (w integer-valued >= 0): terms exp(j log lam - lam - log j!) built in
    log space (no underflow of exp(-lam) at high depth) and summed in increasing j up to the largest w."""
    w = np.asarray(w, np.float64)
    lam = np.asarray(lam, np.float64)
    llam = np.log(np.maximum(lam, 1e-300))
    lt = -lam
    cdf = np.exp(lt)
    for j in range(1, int(w.max(initial=0.0)) + 1):
        lt = lt + llam - math.log(j)
        cdf = cdf + np.where(w >= j, np.exp(lt), 0.0)
    return np.minimum(cdf, 1.0)


def junction_yield(g, P: Params) -> float:
    """Read-pair links per unit pooled touch depth across a true junction (c37): Params.weak_pe_yield if > 0, else
    the ratio estimator sum(w) / sum(min depth) over the tier's own GFA junctions with min depth 2..30 (edges
    without a link row count as 0; graph.link_table counts), 0.4 when the graph has fewer than 30 such edges."""
    if P.weak_pe_yield > 0.0:
        return float(P.weak_pe_yield)
    cached = g.meta.get("_junction_yield")
    if cached is not None:
        return cached
    n = g.n
    ea, eb, w, _, _ = g.link_table()
    d = (np.maximum(g.y.astype(np.float64), 0.0).sum(1) + 0.25) / np.maximum(g.E.astype(np.float64), 1e-9).sum(1)
    ga, gb = np.minimum(g.gfa_a, g.gfa_b), np.maximum(g.gfa_a, g.gfa_b)
    gd = np.minimum(d[ga >> 1], d[gb >> 1])
    gsel = ((ga >> 1) != (gb >> 1)) & (gd >= 2.0) & (gd <= 30.0)
    c = 0.4
    if gsel.sum() >= 30 and len(ea):
        sk = ea * (2 * n) + eb                 # link_table rows are sorted by this key
        gk = ga[gsel] * (2 * n) + gb[gsel]
        pos = np.minimum(np.searchsorted(sk, gk), len(sk) - 1)
        gw = np.where(sk[pos] == gk, w[pos], 0.0)
        c = float(gw.sum() / gd[gsel].sum())
    g.meta["_junction_yield"] = c
    return c


def weak_pe_links(g, P: Params, kept_keys: np.ndarray):
    """c37 low-depth one-to-one read-pair links (Params.weak_pe): end pairs (a, b), a < b, that
      * are each other's ONLY read-pair partner in unitig_links.tsv (k-mer mapper total_links and the aligner's pe95;
        a partner that is an unloaded sub-200 bp unitig counts), so no hub, repeat or strain fork can supply one;
      * are both topological dead ends (no GFA overlap, no sub-k bridge): the link closes an open end;
      * carry a pooled count w that a true junction at their depth makes plausible: P(W <= w) >= weak_pe_alpha with
        W ~ Poisson(c * min depth), c = links per unit depth on the tier's own GFA junctions (ratio estimator over
        GFA edges with min depth 2..30, zero-link edges included).  A lone link between 100x ends (c * d ~ 40) fails;
        one or two links between 5x ends (c * d ~ 2) pass;
      * have agreeing depths: |log d_a - log d_b| <= weak_pe_dz * sqrt(1 / (y_a + .5) + 1 / (y_b + .5) + 2 sys^2);
      * are not already kept by the pe_min / pe_min_cond PE rule (kept_keys = lo * 2n + hi).
    Returns (a, b, info)."""
    n = g.n
    ea, eb, w, other, _ = g.link_table()
    info = {"n_rows": int(len(ea))}
    if not len(ea):
        return np.zeros(0, np.int64), np.zeros(0, np.int64), info
    ldeg = np.bincount(np.concatenate([ea, eb]), minlength=2 * n) + other
    ta, tb = g.topo_edges(include_bridges=True)
    tdeg = np.bincount(np.concatenate([ta, tb]).astype(np.int64), minlength=2 * n)
    y = np.maximum(g.y.astype(np.float64), 0.0).sum(1)
    E = np.maximum(g.E.astype(np.float64), 1e-9).sum(1)
    d = (y + 0.25) / E
    lo, hi = ea, eb
    keys = lo * (2 * n) + hi
    c = junction_yield(g, P)
    info["yield"] = round(c, 4)
    one = (ldeg[ea] == 1) & (ldeg[eb] == 1) & (tdeg[ea] == 0) & (tdeg[eb] == 0)
    dmin = np.minimum(d[ea >> 1], d[eb >> 1])
    new = ~np.isin(keys, kept_keys)
    cand = one & new                           # the Poisson test only on candidates (bounds its sum at their max w)
    expo = np.zeros(len(ea), bool)
    expo[cand] = _poisson_cdf(w[cand], c * dmin[cand]) >= P.weak_pe_alpha
    ld = np.log((y + 0.5) / E)
    ua, ub = ea >> 1, eb >> 1
    z = np.abs(ld[ua] - ld[ub]) / np.sqrt(1.0 / (y[ua] + 0.5) + 1.0 / (y[ub] + 0.5) + 2.0 * P.sys_depth ** 2)
    sel = one & expo & (z <= P.weak_pe_dz) & new
    info.update(n_one_to_one=int(one.sum()), n_one_to_one_new=int((one & new).sum()),
                n_fail_exposure=int((one & new & ~expo).sum()),
                n_fail_depth=int((one & new & expo & (z > P.weak_pe_dz)).sum()), n_weak=int(sel.sum()))
    o = np.argsort(keys[sel], kind="stable")
    return lo[sel][o], hi[sel][o], info


def _calibrate_hellinger(g, pglob, P: Params, rust: bool = False):
    """Unsupervised split-half calibration of c0 (clamped near universal 42.0) on W=1000..5000."""
    from .features import CANON_TNF, _LUT
    L = g.length.astype(np.float64)
    rng = np.random.default_rng(P.seed)
    c0_est = P.h_c0
    c1_est = P.h_c1
    info = {}
    lut = _LUT.astype(np.int64)
    can = CANON_TNF.astype(np.int64)
    vals = []
    for W in (1000, 5000):
        us = np.where(L >= 2 * W)[0]
        if len(us) < 25:
            continue
        if len(us) > 400:
            us = np.sort(rng.choice(us, 400, replace=False))
        st1 = g.seq_off[us]
        st2 = g.seq_off[us] + g.length[us] - W
        if rust:
            c1 = _rb.rust_window_tnf(g.seq_buf, st1, st1 + W)
            c2 = _rb.rust_window_tnf(g.seq_buf, st2, st2 + W)
        else:
            c1 = _window_tnf(g.seq_buf, st1, st1 + W, lut, can)
            c2 = _window_tnf(g.seq_buf, st2, st2 + W, lut, can)
        p1 = (c1 + P.tnf_a0 * pglob) / (c1.sum(1, keepdims=True) + P.tnf_a0)
        p2 = (c2 + P.tnf_a0 * pglob) / (c2.sum(1, keepdims=True) + P.tnf_a0)
        h2 = np.maximum(1.0 - (np.sqrt(p1) * np.sqrt(p2)).sum(1), 0.0)
        q50 = float(np.median(h2))
        vals.append((W, q50))
        info[f"split_h2_q50_W{W}"] = round(q50, 5)
    if vals:
        W0, q0 = vals[0]
        # mild empirical adjustment, clamped tightly to physical bounds
        c0_raw = max(q0 - P.h_c1, 0.001) * (W0 + P.tnf_a0)
        c0_est = float(np.clip(c0_raw, 34.0, 56.0))
    info["h_c0"] = round(c0_est, 2)
    info["h_c1"] = round(c1_est, 5)
    return c0_est, c1_est, info


def _calibrate_depth_uncert(g, f, Lu: np.ndarray, y: np.ndarray, E: np.ndarray, P: Params):
    """Unsupervised per-cohort calibration of length-dependent excess log-depth variance alpha_u(L) and per-sample
    GC-logdepth slope beta_GC from unbranched 1-copy PE edges (falling back to unbranched non-bubble GFA edges)."""
    n, S = g.n, g.S
    gc_u = np.asarray(f.gc, np.float64) if hasattr(f, "gc") and len(f.gc) == n else np.full(n, 0.5, np.float64)
    gc_u = np.where(np.isfinite(gc_u), gc_u, 0.5)
    info = {}
    if not P.depth_len_uncert:
        alpha_u = np.full(n, P.alpha, np.float64)
        gc_slope = np.zeros(S, np.float64)
        return alpha_u, gc_u, gc_slope, info

    is_bub = np.zeros(n, bool)
    if len(g.bub_v1):
        is_bub[g.bub_v1] = True
        is_bub[g.bub_v2] = True
    dl_deg, dr_deg = g.degrees()
    unbr = (dl_deg <= 1) & (dr_deg <= 1)
    yt = y.sum(1)
    et = np.maximum(E.sum(1), 1e-9)
    logdt = np.log((yt + 0.5) / et)

    # Prefer unbranched PE edges (100% single-copy same-genome pairs, zero 2x repeat/strain step bias).
    # Fallback to unbranched non-bubble GFA edges when PE edges are sparse or absent.
    pa = g.pe_a >> 1
    pb = g.pe_b >> 1
    pw = g.pe_w.sum(1) if g.pe_w.ndim == 2 else g.pe_w
    pe_ok = (pa != pb) & (~is_bub[pa]) & (~is_bub[pb]) & unbr[pa] & unbr[pb] & (pw >= 3.0) & (yt[pa] >= 3.0) & (yt[pb] >= 3.0)
    ua = g.gfa_a >> 1
    ub = g.gfa_b >> 1
    gfa_u_ok = (ua != ub) & (~is_bub[ua]) & (~is_bub[ub]) & unbr[ua] & unbr[ub] & (yt[ua] >= 3.0) & (yt[ub] >= 3.0)
    if int(pe_ok.sum()) >= 30:
        ea, eb, emask, src_tag = pa, pb, pe_ok, "pe_unbr"
    elif int(gfa_u_ok.sum()) >= 30:
        ea, eb, emask, src_tag = ua, ub, gfa_u_ok, "gfa_unbr"
    else:
        ea, eb, emask, src_tag = ua, ub, np.zeros(len(ua), bool), "default"

    lmin = np.minimum(Lu[ea], Lu[eb]) if len(ea) else np.zeros(0, np.float64)
    # 1. Local baseline excess variance on long (>=2 kb) unbranched pairs (for subtracting from short pairs)
    alpha_loc_long = 0.0
    m_long = emask & (lmin >= 2000.0) if len(ea) else np.zeros(0, bool)
    if int(m_long.sum()) >= 20:
        u1, u2 = ea[m_long], eb[m_long]
        sd_l = 1.4826 * float(np.median(np.abs(logdt[u1] - logdt[u2])))
        pv_l = float(np.median(1.0 / (yt[u1] + 0.5) + 1.0 / (yt[u2] + 0.5)))
        alpha_loc_long = float(np.clip(0.5 * max(sd_l * sd_l - pv_l, 0.0), 0.0, P.alpha))

    # 2. Length-dependent short-contig excess variance c_d / (L + k) on 80 <= lmin < 2000 unbranched pairs.
    #    Floor unitig variance at P.alpha (chromosome-wide oriC/ter & coverage-wave floor; adjacent PE pairs cancel
    #    macroscopic waves, so alpha_u must only WIDEN on short/noisy contigs, never under-estimate global variance).
    c_d = 0.0
    m_short = emask & (lmin >= 80.0) & (lmin < 2000.0) if len(ea) else np.zeros(0, bool)
    if int(m_short.sum()) >= 30:
        u1, u2 = ea[m_short], eb[m_short]
        sd_e = 1.4826 * float(np.median(np.abs(logdt[u1] - logdt[u2])))
        pv = float(np.median(1.0 / (yt[u1] + 0.5) + 1.0 / (yt[u2] + 0.5)))
        qv = float(np.median(1.0 / (Lu[u1] + float(g.k)) + 1.0 / (Lu[u2] + float(g.k))))
        ex = max(sd_e * sd_e - pv - 2.0 * alpha_loc_long, 0.0)
        c_d = float(np.clip(ex / max(qv, 1e-9), 0.0, 50.0))
    alpha_u = np.ascontiguousarray(c_d / (Lu + float(g.k)) + float(P.alpha), np.float64)
    info["depth_uncert_src"] = src_tag
    info["depth_c_len"] = round(c_d, 2)
    info["depth_alpha_loc_long"] = round(alpha_loc_long, 4)
    info["depth_alpha_inf"] = round(float(P.alpha), 4)

    # 3. Per-sample GC-logdepth slope beta_GC (James-Stein shrunk toward 0)
    gc_slope = np.zeros(S, np.float64)
    # Use unbranched PE edges if >= 30 GC-varying edges exist; fallback to non-bubble GFA edges
    pe_gc_base = (pa != pb) & (~is_bub[pa]) & (~is_bub[pb]) & unbr[pa] & unbr[pb] & (pw >= 3.0) & (np.minimum(Lu[pa], Lu[pb]) >= 300.0) & (np.abs(gc_u[pa] - gc_u[pb]) >= 0.03) if len(pa) else np.zeros(0, bool)
    gfa_gc_base = (ua != ub) & (~is_bub[ua]) & (~is_bub[ub]) & (np.minimum(Lu[ua], Lu[ub]) >= 300.0) & (np.abs(gc_u[ua] - gc_u[ub]) >= 0.03) if len(ua) else np.zeros(0, bool)
    for s in range(S):
        ms_p = pe_gc_base & (y[pa, s] >= 5.0) & (y[pb, s] >= 5.0) if len(pa) else np.zeros(0, bool)
        if int(ms_p.sum()) >= 30:
            u1, u2 = pa[ms_p], pb[ms_p]
        else:
            ms_g = gfa_gc_base & (y[ua, s] >= 5.0) & (y[ub, s] >= 5.0) if len(ua) else np.zeros(0, bool)
            if int(ms_g.sum()) >= 30:
                u1, u2 = ua[ms_g], ub[ms_g]
            else:
                continue
        ns_e = len(u1)
        ls = np.log((y[u1, s] + 0.5) / np.maximum(E[u1, s], 1e-9)) - np.log((y[u2, s] + 0.5) / np.maximum(E[u2, s], 1e-9))
        sl = ls / (gc_u[u1] - gc_u[u2])
        med = float(np.median(sl))
        mad_se = 1.4826 * float(np.median(np.abs(sl - med))) / math.sqrt(float(ns_e))
        snr2 = (med / max(mad_se, 1e-6)) ** 2
        shrink = max(0.0, 1.0 - 4.0 / max(snr2, 1e-9))
        gc_slope[s] = float(np.clip(med * shrink, -3.0, 3.0))
    info["depth_gc_slope"] = [round(float(v), 3) for v in gc_slope]
    return alpha_u, gc_u, gc_slope, info

def prepare(g, f, P: Params, verbose: bool = True, uemb: Optional[Tuple[np.ndarray, np.ndarray]] = None,
            backend: Optional[str] = None) -> NodeData:
    t0 = time.time()
    rust = _rb.use_rust(backend)
    n, S = g.n, g.S
    L_raw = g.length.astype(np.float64)
    Lu = np.maximum(L_raw - (g.k - 1), 1.0)
    y = np.maximum(g.y.astype(np.float64), 0.0)
    E = g.E.astype(np.float64)
    rl = np.asarray(g.mean_rl if len(g.mean_rl) else [150.0] * S, np.float64)
    Efb = np.maximum(L_raw[:, None] + rl[None, :] - g.k, 1.0) / rl[None, :]
    bad = ~np.isfinite(E) | (E <= 0)
    E = np.where(bad, Efb, E)
    md = np.log((y + 0.5) / E)
    big = L_raw >= 2000
    mu0 = np.array([np.median(md[big, s]) if big.any() else np.median(md[:, s]) for s in range(S)])
    s0d = np.array([max(np.var(md[big, s]) if big.sum() > 10 else 2.0, 0.5) for s in range(S)])
    alpha_u, gc_u, gc_slope, dcal = _calibrate_depth_uncert(g, f, Lu, y, E, P)
    # exact Laplace complexity of a new polymer's depth vector (bounded even at y=10^6!)
    pen_new_d = 0.5 * np.log1p(s0d[None, :] / (1.0 / (y + 0.5) + P.alpha + P.sys_depth ** 2)).sum(1)

    # 136-D Hellinger sphere
    if rust:
        tnf_u32 = np.ascontiguousarray(f.tnf, dtype=np.uint32)
        tnf_n, pglob, sp_u = _rb.rust_prepare_sp_u(tnf_u32, P.tnf_a0)
        tnf = tnf_u32
    else:
        tnf_u32 = None
        tnf = f.tnf.astype(np.float64)
        tnf_n = tnf.sum(1)
        pglob = tnf.sum(0) + 1.0
        pglob /= pglob.sum()
        pu = (tnf + P.tnf_a0 * pglob[None, :]) / (tnf_n[:, None] + P.tnf_a0)
        sp_u = np.ascontiguousarray(np.sqrt(pu).astype(np.float32))
    h_c0, h_c1, calib = _calibrate_hellinger(g, pglob, P, rust=rust)
    calib.update({"mu0": [round(float(v), 3) for v in mu0], "s0d": [round(float(v), 3) for v in s0d], **dcal})

    adj_ptr, adj_end, adj_w, n_pe_kept = build_adjacency(g, P)
    adj_final = None
    if P.use_bridges and len(getattr(g, "br_a", ())):
        adj_final = build_adjacency(g, P, with_bridges=True)[:3]
    calib["n_gfa"] = int(len(g.gfa_a))
    calib["n_bridges"] = int(len(getattr(g, "br_a", ())))
    calib["n_pe_kept"] = int(n_pe_kept)
    if P.weak_pe:
        calib["weak_pe"] = dict(g.meta.get("weak_pe") or {})

    # INLOOP_BAC60 / INLOOP_AR26 markers CSR (domain-stratified cohort paralog filter; cap per-unitig at 1.0)
    if len(f.scg_u):
        from .features import nonparalog_marker_mask
        M = int(len(f.scg_names))
        w_all = np.minimum(f.scg_w.astype(np.float64), 1.0)
        good, mstats = nonparalog_marker_mask(f)
        keep = good[f.scg_m]
        su, sm, sw = f.scg_u[keep].astype(np.int64), f.scg_m[keep].astype(np.int64), w_all[keep]
        o = np.lexsort((sm, su))
        su, sm, sw = su[o], sm[o], sw[o]
        mk_ptr = np.zeros(n + 1, np.int64)
        np.add.at(mk_ptr, su + 1, 1)
        mk_ptr = np.cumsum(mk_ptr)
        mk_is_bac = np.asarray(f.scg_is_bac, bool)
        mk_is_ar = np.asarray(f.scg_is_ar, bool)
        calib["scg_markers_kept"] = int(good.sum())
        calib["scg_markers_total"] = M
        calib["scg_median_total"] = mstats["med_all"]
        calib["scg_median_bac"] = mstats["med_bac"]
        calib["scg_median_ar"] = mstats["med_ar"]
    else:
        mk_ptr = np.zeros(n + 1, np.int64)
        sm = np.zeros(0, np.int64)
        sw = np.zeros(0, np.float64)
        M = 1
        mk_is_bac = np.zeros(1, bool)
        mk_is_ar = np.zeros(1, bool)

    rl0 = float(rl.mean())
    kfrac = max(rl0 - g.k + 1, 1.0) / rl0
    bv1 = np.asarray(g.bub_v1, np.int64)
    bv2 = np.asarray(g.bub_v2, np.int64)
    _bl = getattr(g, "bub_left", None)
    _br = getattr(g, "bub_right", None)
    bl_ = np.asarray(_bl, np.int64) if (_bl is not None and len(_bl) == len(bv1)) else np.full(len(bv1), -1, np.int64)
    br_ = np.asarray(_br, np.int64) if (_br is not None and len(_br) == len(bv1)) else np.full(len(bv1), -1, np.int64)
    okb = bv1 != bv2
    bv1, bv2, bl_, br_ = bv1[okb], bv2[okb], bl_[okb], br_[okb]
    calib["n_bubbles"] = int(len(bv1))
    dl, dr = g.degrees()
    is_branched = ((dl >= 2) | (dr >= 2) | ((dl + dr) >= 3)).astype(np.uint8)

    # Optional auto-calibrated UEMB (auto-disables when matched_frac < 0.25 or SNR < 1.1, e.g. cook2024)
    emb_u = np.zeros((n, 1), np.float32)
    emb_w = np.zeros(n, np.float64)
    emb_De = 1
    emb_c0 = 400.0
    emb_between = 0.35
    emb_active = False
    if P.use_uemb and uemb is not None:
        Z, okm = uemb
        Z = np.ascontiguousarray(Z.astype(np.float32))
        okm = np.asarray(okm, bool)
        nrm = np.linalg.norm(Z, axis=1, keepdims=True)
        okm &= (nrm[:, 0] > 1e-6)
        Z = np.where(okm[:, None], Z / np.maximum(nrm, 1e-9), 0.0).astype(np.float32)
        mfrac = float(okm.mean())
        big_ok = okm & (Lu >= 1000.0)
        idx_b = np.where(big_ok)[0]
        if mfrac >= 0.25 and len(idx_b) >= 50:
            rng_e = np.random.default_rng(P.seed)
            r1 = rng_e.choice(idx_b, min(5000, len(idx_b)))
            r2 = rng_e.choice(idx_b, min(5000, len(idx_b)))
            rc = (Z[r1] * Z[r2]).sum(1)
            rq50 = float(np.median(rc))
            rq90 = float(np.quantile(rc, 0.90))
            ga_u, gb_u = g.gfa_a >> 1, g.gfa_b >> 1
            mg = big_ok[ga_u] & big_ok[gb_u] & (ga_u != gb_u)
            if mg.sum() < 50 and len(g.pe_a):
                pa_u, pb_u = g.pe_a >> 1, g.pe_b >> 1
                mg2 = big_ok[pa_u] & big_ok[pb_u] & (pa_u != pb_u)
                g_cos = (Z[pa_u[mg2]] * Z[pb_u[mg2]]).sum(1) if mg2.any() else np.array([rq50])
                g_leff = 2.0 * Lu[pa_u[mg2]] * Lu[pb_u[mg2]] / np.maximum(Lu[pa_u[mg2]] + Lu[pb_u[mg2]], 1.0) if mg2.any() else np.array([2000.0])
            else:
                g_cos = (Z[ga_u[mg]] * Z[gb_u[mg]]).sum(1) if mg.any() else np.array([rq50])
                g_leff = 2.0 * Lu[ga_u[mg]] * Lu[gb_u[mg]] / np.maximum(Lu[ga_u[mg]] + Lu[gb_u[mg]], 1.0) if mg.any() else np.array([2000.0])
            gq50 = float(np.median(g_cos))
            snr = (gq50 - rq50) / max(rq90 - rq50, 0.05)
            calib["uemb_matched"] = round(mfrac, 3)
            calib["uemb_gfa_q50"] = round(gq50, 3)
            calib["uemb_rand_q50"] = round(rq50, 3)
            calib["uemb_rand_q90"] = round(rq90, 3)
            calib["uemb_snr"] = round(snr, 2)
            # v4.2-rc1 (#1132): strictly when legacy >=1kb SNR < 1.1 (0-bit delta on clean cohorts),
            # re-check SNR on depth-compatible >=2kb GFA + pe_w>=5 links (cascading 2000->1500->1000)
            # to rescue cohorts like nevada/elba where <1kb crumbs depressed legacy SNR below 1.1.
            if snr < 1.1:
                d_est_u = (y + 0.5) / np.maximum(E, 1e-9)
                def _dcomp(a_i, b_i, tol):
                    if len(a_i) == 0:
                        return np.zeros(0, bool)
                    da, db = d_est_u[a_i], d_est_u[b_i]
                    okd = (da.sum(1) >= 1.0) & (db.sum(1) >= 1.0)
                    return (~okd) | (np.abs(np.log((da + 0.5) / (db + 0.5))).max(1) <= tol)
                for cal_l in (2000.0, 1500.0, 1000.0):
                    ok_c = okm & (Lu >= cal_l)
                    idx_c = np.where(ok_c)[0]
                    if len(idx_c) < 50:
                        continue
                    rng_c = np.random.default_rng(P.seed)
                    rc_c = (Z[rng_c.choice(idx_c, min(5000, len(idx_c)))] * Z[rng_c.choice(idx_c, min(5000, len(idx_c)))]).sum(1)
                    rq50_c, rq90_c = float(np.median(rc_c)), float(np.quantile(rc_c, 0.90))
                    mg_c = ok_c[ga_u] & ok_c[gb_u] & (ga_u != gb_u) & _dcomp(ga_u, gb_u, 0.45)
                    la_c, lb_c = ga_u[mg_c], gb_u[mg_c]
                    if len(la_c) < 50 and len(g.pe_a):
                        pa_c, pb_c = g.pe_a >> 1, g.pe_b >> 1
                        pew_c = g.pe_w.sum(1) if g.pe_w.ndim == 2 else g.pe_w
                        mp_c = ok_c[pa_c] & ok_c[pb_c] & (pa_c != pb_c) & (pew_c >= 5.0) & _dcomp(pa_c, pb_c, 0.35)
                        if mp_c.any():
                            la_c, lb_c = np.concatenate([la_c, pa_c[mp_c]]), np.concatenate([lb_c, pb_c[mp_c]])
                    if len(la_c) >= 20:
                        g_cos_c = (Z[la_c] * Z[lb_c]).sum(1)
                        gq50_c = float(np.median(g_cos_c))
                        snr_c = (gq50_c - rq50_c) / max(rq90_c - rq50_c, 0.05)
                        calib["uemb_snr_rescue_len"] = int(cal_l)
                        calib["uemb_snr_rescue"] = round(snr_c, 2)
                        if snr_c >= 1.1:
                            snr, gq50, rq50, rq90 = snr_c, gq50_c, rq50_c, rq90_c
                            g_leff = 2.0 * Lu[la_c] * Lu[lb_c] / np.maximum(Lu[la_c] + Lu[lb_c], 1.0)
                            calib["uemb_snr"] = round(snr, 2)
                        break
            if snr >= 1.1:
                emb_active = True
                emb_u = Z
                emb_De = int(Z.shape[1])
                emb_w = np.where(okm, np.minimum(Lu, 50000.0), 0.0).astype(np.float64)
                med_leff = float(np.median(g_leff))
                emb_c0 = float(np.clip(max(1.0 - gq50, 0.05) * min(med_leff, 4000.0), 150.0, 2000.0))
                emb_between = float(np.clip((1.0 - rq90) * 0.55, 0.20, 0.50))
                calib["uemb_c0"] = round(emb_c0, 1)
                calib["uemb_between"] = round(emb_between, 3)
        calib["uemb_active"] = emb_active

    nd = NodeData(n=n, S=S, length=Lu, y=np.ascontiguousarray(y), E=np.ascontiguousarray(E),
                  tnf=np.ascontiguousarray(tnf), tnf_n=np.ascontiguousarray(tnf_n), sp_u=sp_u,
                  pglob=np.ascontiguousarray(pglob), mu0=mu0, s0d=s0d,
                  pen_new_d=np.ascontiguousarray(pen_new_d), adj_ptr=adj_ptr, adj_end=adj_end,
                  adj_w=adj_w, mk_ptr=mk_ptr, mk_id=sm, mk_w=sw, M=M, mk_is_bac=mk_is_bac, mk_is_ar=mk_is_ar,
                  kfrac=kfrac, emb_u=emb_u, emb_w=emb_w, emb_De=emb_De, emb_c0=emb_c0,
                  emb_between=emb_between, emb_active=emb_active,
                  h_c0=h_c0, h_c1=h_c1, is_branched=is_branched, bub_v1=bv1, bub_v2=bv2, calib=calib,
                  adj_final=adj_final, tnf_u32=tnf_u32, alpha_u=alpha_u, gc_u=gc_u, gc_slope=gc_slope,
                  bub_left=bl_, bub_right=br_)
    if verbose:
        wk = f" weak_pe={calib['weak_pe'].get('n_weak', 0)} (yield {calib['weak_pe'].get('yield')})" if P.weak_pe else ""
        print(f"[engine] prepare n={n} S={S} gfa={len(g.gfa_a)} pe={n_pe_kept}{wk} markers={len(sm)} "
              f"h_c0={h_c0:.1f} ({time.time()-t0:.2f}s)", flush=True)
    return nd


# ----------------------------------------------------------------------------------------------
# State & exact additive sufficient statistics (with #834 cavity responsibility split)
# ----------------------------------------------------------------------------------------------
@dataclass
class State:
    z1: np.ndarray
    z2: np.ndarray
    G: int
    SY: np.ndarray = None       # float64[G, S]
    SE: np.ndarray = None       # float64[G, S]
    SC: np.ndarray = None       # float64[G, 136] summed TNF counts
    SN: np.ndarray = None       # float64[G]      summed TNF total
    SPg: np.ndarray = None      # float32[G, 136] cached sqrt(p_g)
    SZ: np.ndarray = None       # float64[G, De]  weighted UEMB sum
    SW: np.ndarray = None       # float64[G]      total UEMB weight
    Zh: np.ndarray = None       # float32[G, De]  unit-normalized UEMB centroid
    NS: np.ndarray = None       # float64[G]      effective member count
    MK: np.ndarray = None       # float64[G, M]
    CNT: np.ndarray = None      # int64[G]
    BP: np.ndarray = None       # float64[G]
    SEA: np.ndarray = None      # float64[G, S] sum(E^2 * alpha_u) for exact cluster local variance
    SGC: np.ndarray = None      # float64[G]    sum(E_tot * gc_u)
    SETOT: np.ndarray = None    # float64[G]    sum(E_tot)
    beta: np.ndarray = None     # float64[G]
    SHR: np.ndarray = None      # float64[n, S]   responsibility of z1 on shared pairs
    # active haploid-excluded bubble subset (populated ONLY by fork_round)
    fb_v1: np.ndarray = None
    fb_v2: np.ndarray = None
    fb_ptr: np.ndarray = None
    fb_nb: np.ndarray = None


def _rebuild_fork_bubbles(st: State, n: int):
    if st.fb_v1 is None or len(st.fb_v1) == 0:
        st.fb_v1 = np.zeros(0, np.int64)
        st.fb_v2 = np.zeros(0, np.int64)
        st.fb_ptr = np.zeros(n + 1, np.int64)
        st.fb_nb = np.zeros(0, np.int64)
        return
    a = np.concatenate([st.fb_v1, st.fb_v2])
    b = np.concatenate([st.fb_v2, st.fb_v1])
    o = np.lexsort((b, a))
    a, b = a[o], b[o]
    keep = np.ones(len(a), bool)
    keep[1:] = (a[1:] != a[:-1]) | (b[1:] != b[:-1])
    a, b = a[keep], b[keep]
    ptr = np.zeros(n + 1, np.int64)
    np.add.at(ptr, a + 1, 1)
    st.fb_ptr = np.cumsum(ptr)
    st.fb_nb = b


@nb.njit(cache=True)
def _recompute_sc_spg(z1, z2, shr_mean, tnf, tnf_n, pglob, a0, G):
    n = z1.shape[0]
    SC = np.zeros((G, 136), np.float64)
    SN = np.zeros(G, np.float64)
    for u in range(n):
        a = z1[u]
        b = z2[u]
        if b < 0:
            for j in range(136):
                SC[a, j] += tnf[u, j]
            SN[a] += tnf_n[u]
        elif b == a:
            # copy-2 intra-genome repeat still has the same composition (1x weight)
            for j in range(136):
                SC[a, j] += tnf[u, j]
            SN[a] += tnf_n[u]
        else:
            r = shr_mean[u]
            r2 = 1.0 - r
            for j in range(136):
                v = tnf[u, j]
                SC[a, j] += r * v
                SC[b, j] += r2 * v
            SN[a] += r * tnf_n[u]
            SN[b] += r2 * tnf_n[u]
    SPg = np.zeros((G, 136), np.float32)
    for g in range(G):
        if SN[g] > 0.0:
            inv = 1.0 / (SN[g] + a0)
            for j in range(136):
                v = (SC[g, j] + a0 * pglob[j]) * inv
                SPg[g, j] = math.sqrt(v if v > 0.0 else 0.0)
    return SC, SN, SPg


@nb.njit(cache=True)
def _recompute_emb(z1, z2, shr_mean, emb_u, emb_w, G):
    n = z1.shape[0]
    De = emb_u.shape[1]
    SZ = np.zeros((G, De), np.float64)
    SW = np.zeros(G, np.float64)
    for u in range(n):
        wu = emb_w[u]
        if wu <= 0.0:
            continue
        a = z1[u]
        b = z2[u]
        if b < 0 or b == a:
            for j in range(De):
                SZ[a, j] += wu * float(emb_u[u, j])
            SW[a] += wu
        else:
            r = shr_mean[u]
            wa = r * wu
            wb = (1.0 - r) * wu
            for j in range(De):
                v = float(emb_u[u, j])
                SZ[a, j] += wa * v
                SZ[b, j] += wb * v
            SW[a] += wa
            SW[b] += wb
    Zh = np.zeros((G, De), np.float32)
    for g in range(G):
        if SW[g] > 0.0:
            n2 = 0.0
            for j in range(De):
                n2 += SZ[g, j] * SZ[g, j]
            if n2 > 1e-18:
                inv = 1.0 / math.sqrt(n2)
                for j in range(De):
                    Zh[g, j] = SZ[g, j] * inv
    return SZ, SW, Zh


def cluster_beta(nd: NodeData, st: State, P: Params):
    with np.errstate(divide="ignore", invalid="ignore"):
        lam = np.where(st.NS[:, None] > 0.2, (st.SY + 0.25) / np.maximum(st.SE, 1e-9), np.exp(nd.mu0)[None, :])
    ck = lam.sum(1) * nd.kfrac
    return np.minimum(P.beta0 + P.beta1 * ck, P.beta_max)


def recompute_stats(nd: NodeData, st: State, P: Params):
    """Exact sufficient statistics from scratch (singles, copy-2 at half reads, pairs by cavity responsibility)."""
    G, S, n = st.G, nd.S, nd.n
    z1, z2 = st.z1, st.z2
    single = z2 < 0
    copy2 = z2 == z1
    pair = (z2 >= 0) & ~copy2
    zs = z1[single]
    SY1 = np.zeros((G, S))
    SE1 = np.zeros((G, S))
    for s in range(S):
        SY1[:, s] = np.bincount(zs, nd.y[single, s], minlength=G)
        SE1[:, s] = np.bincount(zs, nd.E[single, s], minlength=G)
    NS1 = np.bincount(zs, minlength=G).astype(np.float64)
    shr = np.ones((n, S), np.float64)
    if pair.any():
        a, b = z1[pair], z2[pair]
        la = (SY1[a] + 0.25) / np.maximum(SE1[a], 1e-9)
        lb = (SY1[b] + 0.25) / np.maximum(SE1[b], 1e-9)
        ok = ((NS1[a] > 0.2) & (NS1[b] > 0.2))[:, None]
        shr[pair] = np.where(ok, la / (la + lb), 0.5)
    shr[copy2] = 0.5
    st.SHR = shr
    st.SY = np.zeros((G, S))
    st.SE = np.zeros((G, S))
    st.NS = np.zeros(G)
    ra = shr.mean(1)
    for zlab, mask, is_b in ((z1, single | pair, False), (z2, pair, True)):
        zz = zlab[mask]
        if not is_b:
            r = shr[mask]
            rn = ra[mask]
        else:
            r = 1.0 - shr[mask]
            rn = 1.0 - ra[mask]
        for s in range(S):
            st.SY[:, s] += np.bincount(zz, r[:, s] * nd.y[mask, s], minlength=G)
            st.SE[:, s] += np.bincount(zz, nd.E[mask, s], minlength=G)
        st.NS += np.bincount(zz, rn, minlength=G)
    st.SC, st.SN, st.SPg = _recompute_sc_spg(z1, z2, ra, nd.tnf, nd.tnf_n, nd.pglob, P.tnf_a0, G)
    if nd.emb_active:
        st.SZ, st.SW, st.Zh = _recompute_emb(z1, z2, ra, nd.emb_u, nd.emb_w, G)
    else:
        st.SZ = np.zeros((G, 1), np.float64)
        st.SW = np.zeros(G, np.float64)
        st.Zh = np.zeros((G, 1), np.float32)
    st.CNT = np.bincount(z1, minlength=G).astype(np.int64) + np.bincount(z2[pair], minlength=G).astype(np.int64)
    st.BP = np.bincount(z1, nd.length, minlength=G) + np.bincount(z2[pair], nd.length[pair], minlength=G)
    st.MK = np.zeros((G, nd.M))
    nmk = np.diff(nd.mk_ptr)
    if len(nd.mk_id):
        owner = np.repeat(np.arange(n), nmk)
        mult = np.where(copy2[owner], 2.0, 1.0)
        np.add.at(st.MK, (z1[owner], nd.mk_id), nd.mk_w * mult)
        o2 = pair[owner]
        np.add.at(st.MK, (z2[owner][o2], nd.mk_id[o2]), nd.mk_w[o2])
    au = nd.alpha_u if nd.alpha_u is not None else np.full(n, P.alpha, np.float64)
    gcu = nd.gc_u if nd.gc_u is not None else np.full(n, 0.5, np.float64)
    st.SEA = np.zeros((G, S), np.float64)
    st.SGC = np.zeros(G, np.float64)
    st.SETOT = np.zeros(G, np.float64)
    etot = nd.E.sum(1)
    for zlab, mask in ((z1, single | pair), (z2, pair)):
        zz = zlab[mask]
        if len(zz):
            for s in range(S):
                st.SEA[:, s] += np.bincount(zz, (nd.E[mask, s] ** 2) * au[mask], minlength=G)
            st.SGC += np.bincount(zz, etot[mask] * gcu[mask], minlength=G)
            st.SETOT += np.bincount(zz, etot[mask], minlength=G)
    st.beta = cluster_beta(nd, st, P)


def _recompute_cc_depth_aux(nd: NodeData, st: State, P: Params) -> None:
    """SEA/SGC/SETOT exactly as recompute_stats computes them (same expressions, same order), for the collapsed-core
    rounds whose other statistics come from RustSolver.copy_summary_to (~0.08 s vs 5.6 s for recompute_stats)."""
    G, S, n = st.G, nd.S, nd.n
    z1, z2 = st.z1, st.z2
    single = z2 < 0
    copy2 = z2 == z1
    pair = (z2 >= 0) & ~copy2
    au = nd.alpha_u if nd.alpha_u is not None else np.full(n, P.alpha, np.float64)
    gcu = nd.gc_u if nd.gc_u is not None else np.full(n, 0.5, np.float64)
    st.SEA = np.zeros((G, S), np.float64)
    st.SGC = np.zeros(G, np.float64)
    st.SETOT = np.zeros(G, np.float64)
    etot = nd.E.sum(1)
    for zlab, mask in ((z1, single | pair), (z2, pair)):
        zz = zlab[mask]
        if len(zz):
            for s in range(S):
                st.SEA[:, s] += np.bincount(zz, (nd.E[mask, s] ** 2) * au[mask], minlength=G)
            st.SGC += np.bincount(zz, etot[mask] * gcu[mask], minlength=G)
            st.SETOT += np.bincount(zz, etot[mask], minlength=G)


_FAST_CC_SYMBOLS = ("bm_solver_debug_merge_terms", "bm_debug_merge_terms_copy", "bm_debug_merge_terms_free")


def _fast_cc_enabled(rs, nd: NodeData) -> bool:
    """R2D R-B5: the Rust collapsed-core terms (debug_merge_terms + copy_summary_to + _recompute_cc_depth_aux instead of
    recompute_stats + _pair_terms) run only where they were A/B-verified bit-identical: single-sample cohorts
    (S == 1, every sync4k cohort) on a libbm_onephase that exports the debug symbols. S > 1, BM_OO_FAST_CC=0 or a
    missing symbol keep the exact v7 Python path."""
    if rs is None or os.environ.get("BM_OO_FAST_CC", "1") == "0" or int(nd.S) != 1:
        return False
    if not (callable(getattr(rs, "debug_merge_terms", None)) and callable(getattr(rs, "copy_summary_to", None))):
        return False
    lib = getattr(rs, "_lib", None)
    if lib is not None and not all(hasattr(lib, sym) for sym in _FAST_CC_SYMBOLS):
        return False
    return True


def _fast_cc_shadow_check(nd: NodeData, st: State, P: Params, rs, dt: dict, keep: np.ndarray, verbose: bool) -> None:
    """BM_OO_FAST_CC_SHADOW=1 (canary only): compare the fast path's inputs with the exact v7 path on a copy of the
    state (copy_summary_to vs recompute_stats summaries; debug_merge_terms vs merge_cands + _pair_terms) and record
    the mismatch counts in nd.calib["fast_cc_shadow"]. Read-only on st and on the Rust solver (merge_cands and
    merge_terms take &self); it only costs one extra recompute_stats per round."""
    import copy as _copy
    rec = nd.calib.setdefault("fast_cc_shadow", {"rounds": 0, "stat_mismatch": 0, "pair_mismatch": 0,
                                                 "term_mismatch": 0, "max_abs": 0.0, "errors": 0})
    try:
        rec["rounds"] += 1
        sp = _copy.copy(st)
        recompute_stats(nd, sp, P)
        for f in ("CNT", "BP", "SY", "SE", "NS", "MK", "SEA", "SGC", "SETOT"):
            a, b = getattr(st, f), getattr(sp, f)
            if a is None or b is None or np.shape(a) != np.shape(b) or not np.array_equal(a, b):
                rec["stat_mismatch"] += 1
                if a is not None and b is not None and np.shape(a) == np.shape(b):
                    rec["max_abs"] = max(rec["max_abs"], float(np.max(np.abs(np.asarray(a, np.float64)
                                                                               - np.asarray(b, np.float64)))))
        if hasattr(rs, "merge_cands"):
            pa, pb, gain, gain_b, openv, _ = rs.merge_cands(use_knn=True)
        else:
            pa, pb, gain, gain_b, openv, _ = _merge_candidates(nd, sp, P, use_knn=True)
        if len(pa) != len(dt["pa"]) or not (np.array_equal(pa, dt["pa"]) and np.array_equal(pb, dt["pb"])):
            rec["pair_mismatch"] += 1
            return
        pa_k, pb_k = pa[keep], pb[keep]
        T = _pair_terms(nd, sp, P, pa_k, pb_k, gain[keep], gain_b[keep], openv)
        for k in ("cd", "c_seq", "cs", "size", "copen", "hetc", "max_bp_pair"):
            if not np.array_equal(np.asarray(T[k], np.float64), np.asarray(dt[k][keep], np.float64)):
                rec["term_mismatch"] += 1
                rec["max_abs"] = max(rec["max_abs"], float(np.max(np.abs(np.asarray(T[k], np.float64)
                                                                           - np.asarray(dt[k][keep], np.float64)))))
    except Exception as exc:
        rec["errors"] += 1
        rec["last_error"] = repr(exc)[:200]
    if verbose:
        print(f"[collapsed_core] shadow {rec}", flush=True)


# ----------------------------------------------------------------------------------------------
# Fine level: sequential cavity node moves (Numba)
# ----------------------------------------------------------------------------------------------
@nb.njit(cache=True, inline="always")
def _refresh_spg(g, SC, SN, SPg, pglob, a0):
    sn = SN[g]
    if sn > 0.0:
        inv = 1.0 / (sn + a0)
        for j in range(136):
            v = (SC[g, j] + a0 * pglob[j]) * inv
            SPg[g, j] = math.sqrt(v if v > 0.0 else 0.0)


@nb.njit(cache=True, inline="always")
def _refresh_zh(g, SZ, SW, Zh):
    sw = SW[g]
    De = SZ.shape[1]
    if sw > 0.0:
        n2 = 0.0
        for j in range(De):
            v = SZ[g, j]
            n2 += v * v
        if n2 > 1e-18:
            inv = 1.0 / math.sqrt(n2)
            for j in range(De):
                Zh[g, j] = SZ[g, j] * inv
        else:
            for j in range(De):
                Zh[g, j] = 0.0
    else:
        for j in range(De):
            Zh[g, j] = 0.0


@nb.njit(cache=True)
def _node_stats(u, a, b, sign, y, E, tnf, tnf_n, pglob, a0, length, mk_ptr, mk_id, mk_w,
                emb_active, emb_u, emb_w,
                SY, SE, SC, SN, SPg, SZ, SW, Zh, NS, MK, CNT, BP, SHR):
    S = y.shape[1]
    De = emb_u.shape[1]
    wu = emb_w[u] if emb_active else 0.0
    if b < 0:
        for s in range(S):
            SY[a, s] += sign * y[u, s]
            SE[a, s] += sign * E[u, s]
        for j in range(136):
            SC[a, j] += sign * tnf[u, j]
        SN[a] += sign * tnf_n[u]
        if wu > 0.0:
            for j in range(De):
                SZ[a, j] += sign * wu * float(emb_u[u, j])
            SW[a] += sign * wu
            _refresh_zh(a, SZ, SW, Zh)
        NS[a] += sign
        CNT[a] += int(sign)
        BP[a] += sign * length[u]
        for j in range(mk_ptr[u], mk_ptr[u + 1]):
            MK[a, mk_id[j]] += sign * mk_w[j]
        _refresh_spg(a, SC, SN, SPg, pglob, a0)
    elif b == a:
        # copy-2 repeats do NOT update SY/SE/NS -> immune to (c, lam) -> (2c, lam/2) collapse!
        for j in range(136):
            SC[a, j] += sign * tnf[u, j]
        SN[a] += sign * tnf_n[u]
        if wu > 0.0:
            for j in range(De):
                SZ[a, j] += sign * wu * float(emb_u[u, j])
            SW[a] += sign * wu
            _refresh_zh(a, SZ, SW, Zh)
        CNT[a] += int(sign)
        BP[a] += sign * length[u]
        for j in range(mk_ptr[u], mk_ptr[u + 1]):
            MK[a, mk_id[j]] += 2.0 * sign * mk_w[j]
        _refresh_spg(a, SC, SN, SPg, pglob, a0)
    else:
        ra = 0.0
        for s in range(S):
            r = SHR[u, s]
            ra += r
            SY[a, s] += sign * r * y[u, s]
            SE[a, s] += sign * E[u, s]
            SY[b, s] += sign * (1.0 - r) * y[u, s]
            SE[b, s] += sign * E[u, s]
        ra /= S
        rb = 1.0 - ra
        for j in range(136):
            v = sign * tnf[u, j]
            SC[a, j] += ra * v
            SC[b, j] += rb * v
        SN[a] += sign * ra * tnf_n[u]
        SN[b] += sign * rb * tnf_n[u]
        if wu > 0.0:
            wa = sign * ra * wu
            wb = sign * rb * wu
            for j in range(De):
                v = float(emb_u[u, j])
                SZ[a, j] += wa * v
                SZ[b, j] += wb * v
            SW[a] += wa
            SW[b] += wb
            _refresh_zh(a, SZ, SW, Zh)
            _refresh_zh(b, SZ, SW, Zh)
        NS[a] += sign * ra
        NS[b] += sign * rb
        CNT[a] += int(sign)
        CNT[b] += int(sign)
        BP[a] += sign * length[u]
        BP[b] += sign * length[u]
        for j in range(mk_ptr[u], mk_ptr[u + 1]):
            MK[a, mk_id[j]] += sign * mk_w[j]
            MK[b, mk_id[j]] += sign * mk_w[j]
        _refresh_spg(a, SC, SN, SPg, pglob, a0)
        _refresh_spg(b, SC, SN, SPg, pglob, a0)


@nb.njit(cache=True)
def _set_share(u, a, b, SY, SE, NS, SHR):
    S = SY.shape[1]
    for s in range(S):
        if NS[a] > 0.2 and NS[b] > 0.2:
            la = (SY[a, s] + 0.25) / max(SE[a, s], 1e-9)
            lb = (SY[b, s] + 0.25) / max(SE[b, s], 1e-9)
            SHR[u, s] = la / (la + lb)
        else:
            SHR[u, s] = 0.5


@nb.njit(cache=True, inline="always")
def _clu_lam_var(g, SY, SE, NS, sys2, lam_out, relv_out):
    S = SY.shape[1]
    for s in range(S):
        sy = max(SY[g, s], 0.0)
        se = max(SE[g, s], 1e-9)
        lam_out[s] = (sy + 0.25) / se
        relv_out[s] = 1.0 / (sy + 0.5) + sys2


@nb.njit(cache=True, inline="always")
def _depth_single_cost(u, y, E, lam, relv, alpha):
    c = 0.0
    for s in range(y.shape[1]):
        r = 1.0 / (alpha + relv[s])
        c += _nb2_dev(y[u, s], E[u, s] * lam[s], r)
    return c


@nb.njit(cache=True, inline="always")
def _depth_pair_cost(u, y, E, lamA, relvA, lamB, relvB, alpha):
    """Exact #834 moment-propagating cavity NB2 deviance for additive pair {A, B}."""
    c = 0.0
    for s in range(y.shape[1]):
        la = lamA[s]
        lb = lamB[s]
        lt = la + lb
        # propagated relative variance: (la^2 relvA + lb^2 relvB) / (la+lb)^2
        relv = (la * la * relvA[s] + lb * lb * relvB[s]) / max(lt * lt, 1e-18)
        r = 1.0 / (alpha + relv)
        c += _nb2_dev(y[u, s], E[u, s] * lt, r)
    return c


@nb.njit(cache=True, inline="always")
def _seq_node_cost(u, g, sp_u, tnf_n, SPg, SN, a0, c0, c1, liso, h_floor, h_between, h_k,
                   emb_active, emb_u, emb_w, Zh, SW, emb_c0, emb_c1, emb_between, emb_floor, emb_k,
                   h_iso_cap, icap):
    """Exact 3-component sequence Bayes factor: normal (TNF+UEMB), UEMB-confirmed isochore, covalent island."""
    if g < 0 or SN[g] <= 0.0:
        return 0.0
    dot = 0.0
    for j in range(136):
        dot += float(sp_u[u, j]) * float(SPg[g, j])
    h2 = 1.0 - dot
    if h2 < 0.0:
        h2 = 0.0
    mu0 = _vh(tnf_n[u], a0, c0, c1, liso, h_floor) + _vh(SN[g], a0, c0, c1, liso, h_floor)
    mu1 = mu0 + h_between
    d_gam = h_k * (h2 * (1.0 / mu0 - 1.0 / mu1) - math.log(mu1 / mu0))
    if emb_active and emb_w[u] > 0.0 and SW[g] > 0.0:
        De = emb_u.shape[1]
        edot = 0.0
        for j in range(De):
            edot += float(emb_u[u, j]) * float(Zh[g, j])
        ed = 1.0 - edot
        if ed < 0.0:
            ed = 0.0
        emu0 = ((0.5 * emb_c0) / (emb_w[u] + 500.0) + (0.5 * emb_c1) / (1.0 + emb_w[u] / liso)
                + (0.5 * emb_c0) / (SW[g] + 500.0) + (0.5 * emb_c1) / (1.0 + SW[g] / liso) + emb_floor)
        emu1 = emu0 + emb_between
        de_gam = emb_k * (ed * (1.0 / emu0 - 1.0 / emu1) - math.log(emu1 / emu0))
        e1 = d_gam + de_gam
        e2 = h_iso_cap + 2.0 * de_gam
        return _smin2(_smin2(e1, e2), icap)
    return _smin2(d_gam, icap)


@nb.njit(cache=True, inline="always")
def _scg_pot(d, gamma1, gamma):
    if d <= 0.0:
        return 0.0
    if d <= 1.0:
        return gamma1 * d
    return gamma1 + gamma * (d - 1.0)


@nb.njit(cache=True, inline="always")
def _scg_cost(u, g, mult, length, BP, MK, mk_ptr, mk_id, mk_w, mk_is_bac, mk_is_ar, gamma1, gamma, slack):
    if mk_ptr[u] == mk_ptr[u + 1]:
        return 0.0
    thr = 1.0 + slack
    dd = 0.0
    for j in range(mk_ptr[u], mk_ptr[u + 1]):
        m0 = MK[g, mk_id[j]]
        m1 = m0 + mult * mk_w[j]
        dd += max(m1 - thr, 0.0) - max(m0 - thr, 0.0)
    if dd <= 0.0:
        return 0.0
    # Compute exact potential increment F_SCG(D0 + dd) - F_SCG(D0) and check eukaryote guard
    M = MK.shape[1]
    comb_bp = BP[g] + length[u]
    nbac = 0
    nar = 0
    d0 = 0.0
    for m in range(M):
        v = MK[g, m]
        if v > thr:
            d0 += v - thr
        if v > 0.3:
            if mk_is_bac[m]:
                nbac += 1
            elif mk_is_ar[m]:
                nar += 1
    if ((comb_bp > 5.0e6) and (nbac < 38) and (nar < 15)) or ((comb_bp > 3.0e6) and (nbac < 20) and (nar < 11)):
        return 0.0
    return _scg_pot(d0 + dd, gamma1, gamma) - _scg_pot(d0, gamma1, gamma)


@nb.njit(cache=True, inline="always")
def _closure(e, g, z1, z2, adj_ptr, adj_end, adj_w, skip_node):
    cl = 0.0
    for j in range(adj_ptr[e], adj_ptr[e + 1]):
        v = adj_end[j] >> 1
        if v == skip_node:
            continue
        if z1[v] == g or z2[v] == g:
            if adj_w[j] > cl:
                cl = adj_w[j]
                if cl >= 1.0:
                    break
    return cl


@nb.njit(cache=True, inline="always")
def _is_sister(g, h, sis_keys):
    """True if polymers g, h own opposite arms of phased fork bubbles (sorted int64 keys lo * 2^32 + hi)."""
    if sis_keys.shape[0] == 0:
        return False
    lo = g if g < h else h
    hi = h if g < h else g
    key = lo * 4294967296 + hi
    j = np.searchsorted(sis_keys, key)
    return j < sis_keys.shape[0] and sis_keys[j] == key


def sister_keys(st: "State", min_bub: int = 5) -> np.ndarray:
    """Forked sister-strain polymer pairs: labels owning opposite arms of >= min_bub phased fork bubbles."""
    if st.fb_v1 is None or len(st.fb_v1) == 0:
        return np.zeros(0, np.int64)
    a, b = st.z1[st.fb_v1], st.z1[st.fb_v2]
    ok = (a >= 0) & (b >= 0) & (a != b)
    lo, hi = np.minimum(a[ok], b[ok]), np.maximum(a[ok], b[ok])
    k, c = np.unique(lo.astype(np.int64) * 4294967296 + hi, return_counts=True)
    return np.ascontiguousarray(k[c >= min_bub])


@nb.njit(cache=True)
def fine_sweep(order, z1, z2, y, E, pen_new_d, tnf, tnf_n, sp_u, pglob, length, is_branched,
               mk_ptr, mk_id, mk_w, mk_is_bac, mk_is_ar, adj_ptr, adj_end, adj_w,
               emb_active, emb_u, emb_w, emb_c0, emb_c1, emb_between, emb_floor, emb_k, h_iso_cap,
               SY, SE, SC, SN, SPg, SZ, SW, Zh, NS, MK, CNT, BP, beta, SHR,
               free_ids, nfree, alpha, sys2, a0, h_c0, h_c1, h_liso, h_floor, h_between, h_k, icap,
               gamma1, gamma, scg_slack, kappa, c2_pen, pair_pen, through_tol, beta0, beta1, beta_max, kfrac, max_cand,
               allow_pairs, fb_ptr, fb_nb, eta, sis_keys):
    S = y.shape[1]
    nchg = 0
    dF = 0.0
    cand = np.empty(64, np.int64)
    gainN = np.empty(64, np.float64)
    clos = np.empty((64, 2), np.float64)
    dcost = np.empty(64, np.float64)
    ccost = np.empty(64, np.float64)
    het = np.empty(64, np.float64)
    lamA = np.empty(S, np.float64)
    relA = np.empty(S, np.float64)
    lamB = np.empty(S, np.float64)
    relB = np.empty(S, np.float64)
    lam2 = np.empty(S, np.float64)

    for oi in range(order.shape[0]):
        u = order[oi]
        a0_id = z1[u]
        b0_id = z2[u]
        # ---- cavity: remove u ----
        _node_stats(u, a0_id, b0_id, -1.0, y, E, tnf, tnf_n, pglob, a0, length,
                    mk_ptr, mk_id, mk_w, emb_active, emb_u, emb_w,
                    SY, SE, SC, SN, SPg, SZ, SW, Zh, NS, MK, CNT, BP, SHR)
        # ---- candidates: current + GFA overlap neighbours first, then PE ----
        nc = 0
        cand[nc] = a0_id
        nc += 1
        if b0_id >= 0 and b0_id != a0_id:
            cand[nc] = b0_id
            nc += 1
        for pas in range(2):
            for s in range(2):
                e = 2 * u + s
                for j in range(adj_ptr[e], adj_ptr[e + 1]):
                    if (pas == 0) != (adj_w[j] >= 1.0):
                        continue
                    v = adj_end[j] >> 1
                    if v == u:
                        continue
                    for t in range(2):
                        h = z1[v] if t == 0 else z2[v]
                        if h < 0:
                            continue
                        found = False
                        for i in range(nc):
                            if cand[i] == h:
                                found = True
                                break
                        if not found and nc < max_cand:
                            cand[nc] = h
                            nc += 1
        z1[u] = -2
        z2[u] = -2
        # ---- per-candidate closures, sequence (TNF+UEMB), forked-bubble exclusion ----
        for i in range(nc):
            g = cand[i]
            gainN[i] = 0.0
            if CNT[g] > 0:
                clos[i, 0] = _closure(2 * u, g, z1, z2, adj_ptr, adj_end, adj_w, u)
                clos[i, 1] = _closure(2 * u + 1, g, z1, z2, adj_ptr, adj_end, adj_w, u)
                ic = icap if (clos[i, 0] + clos[i, 1]) > 0.0 else 3.0 * icap
                ccost[i] = _seq_node_cost(u, g, sp_u, tnf_n, SPg, SN, a0, h_c0, h_c1, h_liso,
                                          h_floor, h_between, h_k,
                                          emb_active, emb_u, emb_w, Zh, SW, emb_c0, emb_c1, emb_between,
                                          emb_floor, emb_k, h_iso_cap, ic)
            else:
                clos[i, 0] = 0.0
                clos[i, 1] = 0.0
                ccost[i] = 0.0
            het[i] = 0.0
            if eta > 0.0:
                for j in range(fb_ptr[u], fb_ptr[u + 1]):
                    p = fb_nb[j]
                    if z1[p] == g or z2[p] == g:
                        het[i] += eta
        # neighbour-end closure changes
        for s in range(2):
            e = 2 * u + s
            for j in range(adj_ptr[e], adj_ptr[e + 1]):
                ep = adj_end[j]
                v = ep >> 1
                if v == u:
                    continue
                w = adj_w[j]
                for t in range(2):
                    h = z1[v] if t == 0 else z2[v]
                    if h < 0 or (t == 1 and h == z1[v]):
                        continue
                    ci = -1
                    for i in range(nc):
                        if cand[i] == h:
                            ci = i
                            break
                    if ci < 0:
                        continue
                    clx = _closure(ep, h, z1, z2, adj_ptr, adj_end, adj_w, u)
                    if w > clx:
                        gainN[ci] += beta[h] * (clx - w)
        # own beta if founding a new polymer (exact symmetry with merge_round on u's own ends!)
        ck = 0.0
        for s in range(S):
            ck += (y[u, s] + 0.25) / E[u, s]
        beta_new = min(beta0 + beta1 * ck * kfrac, beta_max)
        # depth single costs
        for i in range(nc):
            g = cand[i]
            if CNT[g] > 0 and NS[g] > 0.2:
                _clu_lam_var(g, SY, SE, NS, sys2, lamA, relA)
                dcost[i] = _depth_single_cost(u, y, E, lamA, relA, alpha)
            else:
                dcost[i] = pen_new_d[u]

        # ---- evaluate configurations ----
        best = 1e300
        ba = -1
        bb = -1
        cur_cost = 1e300
        newlab = a0_id if CNT[a0_id] == 0 else -1
        # new polymer (saturated depth MLE -> dev=0 + Laplace complexity pen_new_d; seq relative=0)
        dnew = pen_new_d[u] + 2.0 * beta_new + kappa
        if newlab >= 0 or nfree[0] > 0:
            best = dnew
            ba = newlab if newlab >= 0 else -9
            bb = -1
            if b0_id < 0 and CNT[a0_id] == 0:
                cur_cost = dnew
        for i in range(nc):
            g = cand[i]
            if CNT[g] == 0:
                continue
            c = dcost[i] + ccost[i] + beta_new * (2.0 - clos[i, 0] - clos[i, 1]) + gainN[i] + het[i] \
                + _scg_cost(u, g, 1.0, length, BP, MK, mk_ptr, mk_id, mk_w, mk_is_bac, mk_is_ar, gamma1, gamma, scg_slack)
            if g == a0_id and b0_id < 0:
                cur_cost = c
            if c < best - 1e-9:
                best = c
                ba = g
                bb = -1
        if allow_pairs:
            for i in range(nc):
                g = cand[i]
                if CNT[g] == 0 or NS[g] < 0.2:
                    continue
                _clu_lam_var(g, SY, SE, NS, sys2, lamA, relA)
                # copy-2 of g strictly on branched GFA repeats (zero unbranched 2c/lam/2 collapse!)
                if is_branched[u] != 0 and (clos[i, 0] + clos[i, 1]) >= 1.0:
                    for s in range(S):
                        lam2[s] = 2.0 * lamA[s]
                    c = _depth_single_cost(u, y, E, lam2, relA, alpha) + ccost[i] + c2_pen \
                        + beta_new * (2.0 - clos[i, 0] - clos[i, 1]) + gainN[i] + het[i] \
                        + _scg_cost(u, g, 2.0, length, BP, MK, mk_ptr, mk_id, mk_w, mk_is_bac, mk_is_ar, gamma1, gamma, scg_slack)
                    if g == a0_id and b0_id == a0_id:
                        cur_cost = c
                    if c < best - 1e-9:
                        best = c
                        ba = g
                        bb = g
                for i2 in range(i + 1, nc):
                    h = cand[i2]
                    if CNT[h] == 0 or NS[h] < 2.0 or NS[g] < 2.0:
                        continue
                    # require solid topological support (>=1 GFA edge or >=2 PE ends) to BOTH polymers
                    if (clos[i, 0] + clos[i, 1]) < 1.0 or (clos[i2, 0] + clos[i2, 1]) < 1.0:
                        continue
                    _clu_lam_var(h, SY, SE, NS, sys2, lamB, relB)
                    dp = _depth_pair_cost(u, y, E, lamA, relA, lamB, relB, alpha)
                    # Kirchhoff additive-depth guard: pair MUST beat BOTH single parents in depth!
                    # Kills parasitic 2x-on-14x ghost pairs while keeping 100% of true shared stems.
                    # Exception (Kirchhoff through-flow): when BOTH polymers close BOTH ends of u by exact GFA
                    # overlaps, flow conservation forces both paths through u, so depth only has to not contradict.
                    dmin = dcost[i] if dcost[i] < dcost[i2] else dcost[i2]
                    sis = _is_sister(g, h, sis_keys)
                    if sis and clos[i, 0] >= 1.0 and clos[i, 1] >= 1.0 and clos[i2, 0] >= 1.0 and clos[i2, 1] >= 1.0:
                        margin = -through_tol
                    else:
                        margin = 0.5 if is_branched[u] != 0 else 2.5
                    if dp >= dmin - margin:
                        continue
                    cc = ccost[i] if ccost[i] < ccost[i2] else ccost[i2]
                    # on forked sister strains each membership's open ends cost the beta of THAT polymer (as in
                    # merge_round): the minor strain's path ending at a shared stem costs beta(lamB), not the beta of
                    # the stem's summed depth
                    bg = beta[g] if sis else beta_new
                    bh = beta[h] if sis else beta_new
                    c = dp + cc + pair_pen \
                        + bg * (2.0 - clos[i, 0] - clos[i, 1]) + bh * (2.0 - clos[i2, 0] - clos[i2, 1]) \
                        + gainN[i] + gainN[i2] + het[i] + het[i2] \
                        + _scg_cost(u, g, 1.0, length, BP, MK, mk_ptr, mk_id, mk_w, mk_is_bac, mk_is_ar, gamma1, gamma, scg_slack) \
                        + _scg_cost(u, h, 1.0, length, BP, MK, mk_ptr, mk_id, mk_w, mk_is_bac, mk_is_ar, gamma1, gamma, scg_slack)
                    if (g == a0_id and h == b0_id) or (g == b0_id and h == a0_id):
                        cur_cost = c
                    if c < best - 1e-9:
                        best = c
                        ba = g
                        bb = h
        if cur_cost <= best + 1e-9:
            ba = a0_id
            bb = b0_id
        elif ba == -9:
            got = -1
            while nfree[0] > 0:
                nfree[0] -= 1
                cid = free_ids[nfree[0]]
                if CNT[cid] == 0:
                    got = cid
                    break
            if got < 0:
                ba = a0_id
                bb = b0_id
            else:
                ba = got
                bb = -1
                beta[got] = beta_new
        if ba != a0_id or bb != b0_id:
            nchg += 1
            if cur_cost < 1e299:
                dF += best - cur_cost
        z1[u] = ba
        z2[u] = bb
        if bb >= 0 and bb != ba:
            _set_share(u, ba, bb, SY, SE, NS, SHR)
        _node_stats(u, ba, bb, 1.0, y, E, tnf, tnf_n, pglob, a0, length,
                    mk_ptr, mk_id, mk_w, emb_active, emb_u, emb_w,
                    SY, SE, SC, SN, SPg, SZ, SW, Zh, NS, MK, CNT, BP, SHR)
        for t in range(2):
            h = a0_id if t == 0 else b0_id
            if h >= 0 and CNT[h] == 0 and h != ba and h != bb:
                if nfree[0] < free_ids.shape[0]:
                    free_ids[nfree[0]] = h
                    nfree[0] += 1
    return nchg, dF


# ----------------------------------------------------------------------------------------------
# Coarse level: polymer merges scored by the EXACT SAME F
# ----------------------------------------------------------------------------------------------
@nb.njit(cache=True)
def _graph_merge_cands(z1, z2, adj_ptr, adj_end, adj_w, beta, G, n):
    cap = adj_end.shape[0] * 2 + 16
    ga = np.empty(cap, np.int64)
    gb = np.empty(cap, np.int64)
    gw = np.empty(cap, np.float64)
    gwb = np.empty(cap, np.float64)
    openv = np.zeros(G, np.float64)
    k = 0
    for u in range(n):
        if adj_ptr[2 * u] == adj_ptr[2 * u + 2]:
            g0 = z1[u]
            if g0 >= 0:
                openv[g0] += 2.0
            continue
        for t in range(2):
            g = z1[u] if t == 0 else z2[u]
            if g < 0 or (t == 1 and g == z1[u]):
                continue
            bg = beta[g]
            for s in range(2):
                e = 2 * u + s
                cl = _closure(e, g, z1, z2, adj_ptr, adj_end, adj_w, u)
                if cl >= 1.0:
                    continue
                openv[g] += 1.0 - cl
                for j in range(adj_ptr[e], adj_ptr[e + 1]):
                    v = adj_end[j] >> 1
                    if v == u:
                        continue
                    w = adj_w[j]
                    if w <= cl:
                        continue
                    for t2 in range(2):
                        h = z1[v] if t2 == 0 else z2[v]
                        if h < 0 or h == g or (t2 == 1 and h == z1[v]):
                            continue
                        if k < cap:
                            ga[k] = min(g, h)
                            gb[k] = max(g, h)
                            dw = w - cl
                            gw[k] = dw
                            gwb[k] = bg * dw
                            k += 1
    return ga[:k], gb[:k], gw[:k], gwb[:k], openv


@nb.njit(cache=True)
def _bubble_label_pairs(z1, z2, bv1, bv2):
    nb_ = bv1.shape[0]
    out = np.empty(nb_ * 4, np.int64)
    oa = np.empty(nb_ * 4, np.int64)
    k = 0
    for i in range(nb_):
        a, b = bv1[i], bv2[i]
        for t1 in range(2):
            ga = z1[a] if t1 == 0 else z2[a]
            if ga < 0 or (t1 == 1 and ga == z1[a]):
                continue
            for t2 in range(2):
                gb = z1[b] if t2 == 0 else z2[b]
                if gb < 0 or gb == ga or (t2 == 1 and gb == z1[b]):
                    continue
                out[k] = min(ga, gb)
                oa[k] = max(ga, gb)
                k += 1
    return out[:k], oa[:k]


@nb.njit(cache=True)
def _pair_depth_dev(ya, ea, yb, eb, ra, rb, c, dev):
    """Per-sample NB2 half-deviances of merging two depth vectors whose expected levels differ by a log-offset c
    (piece a at lam_s e^{c/2}, piece b at lam_s e^{-c/2}; lam_s profiled per sample).  Fills dev[S]."""
    wa = math.exp(0.5 * c)
    wb = math.exp(-0.5 * c)
    for s in range(ya.shape[0]):
        lam = (ya[s] + yb[s] + 0.25) / (ea[s] * wa + eb[s] * wb)
        dev[s] = _nb2_dev(ya[s], ea[s] * lam * wa, ra) + _nb2_dev(yb[s], eb[s] * lam * wb, rb)


@nb.njit(cache=True)
def _robust_depth_sum(dev, occ, cap, msat, low):
    """sum_s (dev_s - occ_s), the (at most msat) largest terms above cap among the low[s] samples saturated at cap;
    accumulation order of the plain sum is the v3.x one (bit-identical when nothing saturates)."""
    S = dev.shape[0]
    tot = 0.0
    if msat <= 0:
        for s in range(S):
            tot += dev[s]
            tot -= occ[s]
        return tot
    t = dev - occ
    o = np.argsort(-t)
    sat = np.zeros(S, np.bool_)
    k = 0
    for i in range(S):
        if k >= msat:
            break
        if low[o[i]] and t[o[i]] > cap:
            sat[o[i]] = True
            k += 1
    for s in range(S):
        if sat[s]:
            tot += cap
        else:
            tot += dev[s]
            tot -= occ[s]
    return tot


def rank1_on(P: "Params", S: int) -> bool:
    """The c19 merge depth model is used for this cohort (S >= rank1_min_samples > 0)."""
    return P.rank1_min_samples > 0 and S >= max(2, P.rank1_min_samples)


@nb.njit(cache=True)
def _merge_depth_cost(pa, pb, SY, SE, NS, BP, s0d, alpha, sys2, neff_cap, icap, rank1, oth):
    """Exact NB2 GLRT depth cost (rank1=False: matching fine_sweep identically at NS=1) scaling smoothly to N_eff at
    macro scale.
    Poisson variance 1/(y+0.5) is already inside _nb2_dev and enters ONLY the Laplace log-determinant!

    rank1 (c19; enabled by the callers from Params.rank1_min_samples samples on, rank1_on): two pieces of ONE
    genome differ in depth level by where they sit on it (ori-ter replication gradient, GC / mappability): a
    log-offset that every sample shares.  The independent per-sample
    terms charged it S times (jin-ms8 g94: 0.27-0.36 in all 8 samples -> 19 nats).  It is now one shared offset c,
    uniform on |c| <= sqrt(3) sys_depth (a linear ori-ter ramp whose 20 kb blocks have the systematic sd sys_depth
    puts complementary halves at most that far apart; a uniformly 2x deeper polymer stays separate), profiled with
    its exact Laplace Occam factor; the cost is the better of the offset and no-offset explanations.  And a sample in
    which one piece reads ~0 and the other a little (cross-mapped reads on shared regions where the genome is nearly
    absent: g84 0.00x vs 0.21x, 230 nats) is a depth "island" in sample space: at most (S - 1) // 2 samples (a
    strict majority must agree), and only samples where the pair's pooled depth is below its median over samples
    (where leak reads can rival the genome's own), saturate at the pair's island cap icap -- the same mixture cap
    the sequence term uses.  rank1 applies to polymer merges only; node moves (fine_sweep) keep the per-unitig NB2.
    S = 1 and rank1=False are the v3.x cost exactly.  oth: the pair's other merge terms; the offset search runs
    only where oth - sum_s occ_s < 0 (its cost is >= -sum_s occ_s, so elsewhere the merge is refused either way)."""
    m = pa.shape[0]
    S = SY.shape[1]
    out = np.zeros(m, np.float64)
    ya = np.empty(S)
    yb = np.empty(S)
    ea = np.empty(S)
    eb = np.empty(S)
    dev = np.empty(S)
    occ = np.empty(S)
    low = np.zeros(S, np.bool_)
    lam0 = np.empty(S)
    msat = (S - 1) // 2 if rank1 else 0
    cmax = math.sqrt(3.0 * sys2)
    gr = (math.sqrt(5.0) - 1.0) / 2.0
    for i in range(m):
        a = pa[i]
        b = pb[i]
        if NS[a] <= 0.2 or NS[b] <= 0.2:
            continue
        na = BP[a] / 20000.0
        if na < 1.0:
            na = 1.0
        elif na > neff_cap:
            na = neff_cap
        nb_ = BP[b] / 20000.0
        if nb_ < 1.0:
            nb_ = 1.0
        elif nb_ > neff_cap:
            nb_ = neff_cap
        nsa = NS[a] if NS[a] > 1.0 else 1.0
        nsb = NS[b] if NS[b] > 1.0 else 1.0
        oda = alpha / nsa + sys2 / na
        odb = alpha / nsb + sys2 / nb_
        ra = 1.0 / oda
        rb = 1.0 / odb
        for s in range(S):
            ya[s] = max(SY[a, s], 0.0)
            yb[s] = max(SY[b, s], 0.0)
            ea[s] = max(SE[a, s], 1e-9)
            eb[s] = max(SE[b, s], 1e-9)
            va = 1.0 / (ya[s] + 0.5) + oda
            vb = 1.0 / (yb[s] + 0.5) + odb
            occ[s] = 0.5 * math.log1p(s0d[s] / (va + vb))
            lam0[s] = (ya[s] + yb[s] + 0.25) / (ea[s] + eb[s])
        if msat > 0:
            med = np.median(lam0)
            for s in range(S):
                low[s] = lam0[s] < med
        _pair_depth_dev(ya, ea, yb, eb, ra, rb, 0.0, dev)
        c0 = _robust_depth_sum(dev, occ, icap[i], msat, low)
        if not rank1 or S < 2 or oth[i] - occ.sum() >= 0.0:
            out[i] = c0
            continue
        lo = -cmax
        hi = cmax
        x1 = hi - gr * (hi - lo)
        x2 = lo + gr * (hi - lo)
        _pair_depth_dev(ya, ea, yb, eb, ra, rb, x1, dev)
        f1 = _robust_depth_sum(dev, occ, icap[i], msat, low)
        _pair_depth_dev(ya, ea, yb, eb, ra, rb, x2, dev)
        f2 = _robust_depth_sum(dev, occ, icap[i], msat, low)
        for _ in range(25):                 # bracket 2 cmax x 0.618^25 ~ 4e-6 in log depth
            if f1 < f2:
                hi = x2
                x2 = x1
                f2 = f1
                x1 = hi - gr * (hi - lo)
                _pair_depth_dev(ya, ea, yb, eb, ra, rb, x1, dev)
                f1 = _robust_depth_sum(dev, occ, icap[i], msat, low)
            else:
                lo = x1
                x1 = x2
                f1 = f2
                x2 = lo + gr * (hi - lo)
                _pair_depth_dev(ya, ea, yb, eb, ra, rb, x2, dev)
                f2 = _robust_depth_sum(dev, occ, icap[i], msat, low)
        ch = 0.5 * (lo + hi)
        h = 1e-3
        _pair_depth_dev(ya, ea, yb, eb, ra, rb, ch, dev)
        g0 = _robust_depth_sum(dev, occ, icap[i], msat, low)
        _pair_depth_dev(ya, ea, yb, eb, ra, rb, ch + h, dev)
        gp = _robust_depth_sum(dev, occ, icap[i], msat, low)
        _pair_depth_dev(ya, ea, yb, eb, ra, rb, ch - h, dev)
        gm = _robust_depth_sum(dev, occ, icap[i], msat, low)
        curv = (gp - 2.0 * g0 + gm) / (h * h)
        # Laplace evidence of a uniform offset on [-cmax, cmax]: the data pin c to sqrt(2 pi / curv) of 2 cmax
        occ_c = 0.0
        if curv > 0.0:
            occ_c = math.log(2.0 * cmax) + 0.5 * math.log(curv / (2.0 * math.pi))
            if occ_c < 0.0:
                occ_c = 0.0
        c1 = g0 + occ_c
        out[i] = c1 if c1 < c0 else c0
    return out


@nb.njit(cache=True)
def _pair_depth_dev_s(ya, ea, yb, eb, ra_s, rb_s, c, dev):
    wa = math.exp(0.5 * c)
    wb = math.exp(-0.5 * c)
    for s in range(ya.shape[0]):
        lam = (ya[s] + yb[s] + 0.25) / (ea[s] * wa + eb[s] * wb)
        dev[s] = _nb2_dev(ya[s], ea[s] * lam * wa, ra_s[s]) + _nb2_dev(yb[s], eb[s] * lam * wb, rb_s[s])


@nb.njit(cache=True)
def _merge_depth_cost_uncert(pa, pb, SY, SE, SEA, SGC, SETOT, NS, BP, s0d, gc_slope, sys2_g, sys2_ref, neff_cap, icap, rank1, oth):
    """Exact NB2 GLRT depth cost with length-calibrated cluster local variance (SEA / SE^2) and per-sample GC-bias
    uncertainty bar 0.5 * gc_slope[s]^2 * (gc_a - gc_b)^2."""
    m = pa.shape[0]
    S = SY.shape[1]
    out = np.zeros(m, np.float64)
    ya = np.empty(S); yb = np.empty(S); ea = np.empty(S); eb = np.empty(S)
    ra_s = np.empty(S); rb_s = np.empty(S); dev = np.empty(S); occ = np.empty(S)
    low = np.zeros(S, np.bool_); lam0 = np.empty(S)
    msat = (S - 1) // 2 if rank1 else 0
    cmax = math.sqrt(3.0 * sys2_ref)
    gr = (math.sqrt(5.0) - 1.0) / 2.0
    for i in range(m):
        a = pa[i]; b = pb[i]
        if NS[a] <= 0.2 or NS[b] <= 0.2:
            continue
        na = min(max(BP[a] / 20000.0, 1.0), neff_cap)
        nb_ = min(max(BP[b] / 20000.0, 1.0), neff_cap)
        gca = SGC[a] / max(SETOT[a], 1e-9) if SETOT[a] > 0.0 else 0.5
        gcb = SGC[b] / max(SETOT[b], 1e-9) if SETOT[b] > 0.0 else 0.5
        dgc2 = (gca - gcb) * (gca - gcb)
        for s in range(S):
            ya[s] = max(SY[a, s], 0.0)
            yb[s] = max(SY[b, s], 0.0)
            ea[s] = max(SE[a, s], 1e-9)
            eb[s] = max(SE[b, s], 1e-9)
            al_a = min(max(SEA[a, s] / max(ea[s] * ea[s], 1e-18), 1e-6), 1.0)
            al_b = min(max(SEA[b, s] / max(eb[s] * eb[s], 1e-18), 1e-6), 1.0)
            gcv = 0.5 * gc_slope[s] * gc_slope[s] * dgc2
            oda = al_a + sys2_g[a] / na + gcv
            odb = al_b + sys2_g[b] / nb_ + gcv
            ra_s[s] = 1.0 / oda
            rb_s[s] = 1.0 / odb
            va = 1.0 / (ya[s] + 0.5) + oda
            vb = 1.0 / (yb[s] + 0.5) + odb
            occ[s] = 0.5 * math.log1p(s0d[s] / (va + vb))
            lam0[s] = (ya[s] + yb[s] + 0.25) / (ea[s] + eb[s])
        if msat > 0:
            med = np.median(lam0)
            for s in range(S):
                low[s] = lam0[s] < med
        _pair_depth_dev_s(ya, ea, yb, eb, ra_s, rb_s, 0.0, dev)
        c0 = _robust_depth_sum(dev, occ, icap[i], msat, low)
        if not rank1 or S < 2 or oth[i] - occ.sum() >= 0.0:
            out[i] = c0
            continue
        lo = -cmax; hi = cmax
        x1 = hi - gr * (hi - lo); x2 = lo + gr * (hi - lo)
        _pair_depth_dev_s(ya, ea, yb, eb, ra_s, rb_s, x1, dev)
        f1 = _robust_depth_sum(dev, occ, icap[i], msat, low)
        _pair_depth_dev_s(ya, ea, yb, eb, ra_s, rb_s, x2, dev)
        f2 = _robust_depth_sum(dev, occ, icap[i], msat, low)
        for _ in range(25):
            if f1 < f2:
                hi = x2; x2 = x1; f2 = f1; x1 = hi - gr * (hi - lo)
                _pair_depth_dev_s(ya, ea, yb, eb, ra_s, rb_s, x1, dev)
                f1 = _robust_depth_sum(dev, occ, icap[i], msat, low)
            else:
                lo = x1; x1 = x2; f1 = f2; x2 = lo + gr * (hi - lo)
                _pair_depth_dev_s(ya, ea, yb, eb, ra_s, rb_s, x2, dev)
                f2 = _robust_depth_sum(dev, occ, icap[i], msat, low)
        ch = 0.5 * (lo + hi); h = 1e-3
        _pair_depth_dev_s(ya, ea, yb, eb, ra_s, rb_s, ch, dev)
        g0 = _robust_depth_sum(dev, occ, icap[i], msat, low)
        _pair_depth_dev_s(ya, ea, yb, eb, ra_s, rb_s, ch + h, dev)
        gp = _robust_depth_sum(dev, occ, icap[i], msat, low)
        _pair_depth_dev_s(ya, ea, yb, eb, ra_s, rb_s, ch - h, dev)
        gm = _robust_depth_sum(dev, occ, icap[i], msat, low)
        curv = (gp - 2.0 * g0 + gm) / (h * h)
        occ_c = 0.0
        if curv > 0.0:
            occ_c = math.log(2.0 * cmax) + 0.5 * math.log(curv / (2.0 * math.pi))
            if occ_c < 0.0:
                occ_c = 0.0
        c1 = g0 + occ_c
        out[i] = c1 if c1 < c0 else c0
    return out


def _knn_candidates(nd: NodeData, st: State, P: Params, G: int, exclude_keys: np.ndarray):
    """Exact 136-D Hellinger + depth kNN candidate pairs (fast batched float32 BLAS).
    Includes: (a) all-vs-all top-k, (b) all-vs-big(>=20kb) top-8 so fragmented genomes always see
    their parent bin, and (c) all pairs among macro clusters (>=50kb, up to 600)."""
    act = np.where((st.CNT > 0) & (st.BP >= P.min_merge_bp) & (st.NS > 0.2) & (st.SN > 0))[0]
    m = len(act)
    if m <= 1:
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    SP = st.SPg[act]
    with np.errstate(divide="ignore", invalid="ignore"):
        md = np.log((st.SY[act] + 0.25) / np.maximum(st.SE[act], 1e-9)).astype(np.float32)
    d_scale = np.float32(0.08 / max(P.sys_depth, 0.05))
    md_s = md * d_scale
    md2 = (md_s * md_s).sum(1)
    use_e = nd.emb_active
    Zh_a = st.Zh[act] if use_e else None
    has_e = (st.SW[act] > 0.0) if use_e else None
    k = min(P.knn + 1, m)
    bs = 1024
    A_list, B_list = [], []
    # (a) all-vs-all top-k
    for i0 in range(0, m, bs):
        i1 = min(m, i0 + bs)
        h2 = np.maximum(1.0 - (SP[i0:i1] @ SP.T), 0.0)
        dd2 = np.maximum(md2[i0:i1, None] + md2[None, :] - 2.0 * (md_s[i0:i1] @ md_s.T), 0.0)
        dist = h2 + dd2
        if use_e:
            ed = np.maximum(1.0 - (Zh_a[i0:i1] @ Zh_a.T), 0.0)
            dist = dist + np.float32(0.06) * np.where(has_e[i0:i1, None] & has_e[None, :], ed, np.float32(0.0))
        for r in range(i1 - i0):
            dist[r, i0 + r] = 1e9
        idx = np.argpartition(dist, k - 1, axis=1)[:, : k - 1]
        A_list.append(np.repeat(act[i0:i1], k - 1))
        B_list.append(act[idx.ravel()])
    # (b) every active fragment -> top-8 big (>=20kb) polymers
    big_loc = np.where(st.BP[act] >= 20000.0)[0]
    mb = len(big_loc)
    if mb >= 2:
        SPb = SP[big_loc]
        mdb = md_s[big_loc]
        md2b = md2[big_loc]
        Zhb = Zh_a[big_loc] if use_e else None
        has_eb = has_e[big_loc] if use_e else None
        kb = min(8, mb)
        for i0 in range(0, m, bs):
            i1 = min(m, i0 + bs)
            h2 = np.maximum(1.0 - (SP[i0:i1] @ SPb.T), 0.0)
            dd2 = np.maximum(md2[i0:i1, None] + md2b[None, :] - 2.0 * (md_s[i0:i1] @ mdb.T), 0.0)
            dist = h2 + dd2
            if use_e:
                ed = np.maximum(1.0 - (Zh_a[i0:i1] @ Zhb.T), 0.0)
                dist = np.minimum(dist, np.float32(0.08) * ed + dd2 + np.float32(0.005)) * (has_e[i0:i1, None] & has_eb[None, :]) \
                       + dist * ~(has_e[i0:i1, None] & has_eb[None, :])
            if kb < mb:
                idx = np.argpartition(dist, kb, axis=1)[:, :kb]
            else:
                idx = np.broadcast_to(np.arange(mb), (i1 - i0, mb))
            A_list.append(np.repeat(act[i0:i1], kb))
            B_list.append(act[big_loc[idx.ravel()]])
    # (c) all pairs among macro clusters (>=50kb, cap 600)
    mac_loc = np.where(st.BP[act] >= 50000.0)[0]
    if 2 <= len(mac_loc) <= 600:
        mac = act[mac_loc]
        ii, jj = np.triu_indices(len(mac), k=1)
        A_list.append(mac[ii])
        B_list.append(mac[jj])
    A = np.concatenate(A_list)
    B = np.concatenate(B_list)
    ok = A != B
    A, B = A[ok], B[ok]
    lo, hi = np.minimum(A, B), np.maximum(A, B)
    kk = np.unique(lo * G + hi)
    if len(exclude_keys):
        kk = np.setdiff1d(kk, exclude_keys, assume_unique=True)
    return kk // G, kk % G


def _smin2_arr(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    lo = np.minimum(a, b)
    hi = np.maximum(a, b)
    return lo - np.log1p(np.exp(np.clip(lo - hi, -50.0, 0.0)))


def _scg_pot_arr(d: np.ndarray, gamma1: float, gamma: float) -> np.ndarray:
    return np.where(d <= 1.0, gamma1 * np.maximum(d, 0.0), gamma1 + gamma * (d - 1.0))


def _merge_candidates(nd: NodeData, st: State, P: Params, use_knn: bool = True):
    """merge_round's candidate polymer pairs: exact graph open-end closures (+gain) and, optionally, kNN pairs."""
    G = st.G
    ga, gb, gw, gwb, openv = _graph_merge_cands(st.z1, st.z2, nd.adj_ptr, nd.adj_end, nd.adj_w, st.beta, G, nd.n)
    keys = ga * G + gb
    if len(keys):
        uk, inv = np.unique(keys, return_inverse=True)
        gain = np.bincount(inv, gw)
        gain_b = np.bincount(inv, gwb)
    else:
        uk = np.zeros(0, np.int64)
        gain = np.zeros(0)
        gain_b = np.zeros(0)
    pa_list = [uk // G]
    pb_list = [uk % G]
    gain_list = [gain]
    gainb_list = [gain_b]
    nknn = 0
    if use_knn:
        ka, kb = _knn_candidates(nd, st, P, G, uk)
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
    return pa[ok], pb[ok], gain[ok], gain_b[ok], openv, nknn


def _pair_terms(nd: NodeData, st: State, P: Params, pa: np.ndarray, pb: np.ndarray, gain: np.ndarray,
                gain_b: np.ndarray, openv: np.ndarray) -> Dict[str, np.ndarray]:
    """Exact per-pair merge free-energy terms of merge_round (shared with the completion moves)."""
    G = st.G
    min_bp = np.minimum(st.BP[pa], st.BP[pb])
    icap_scale = 1.0 + (min_bp / 1.0e6) ** 2
    icap_vec = np.where(gain > 0.0, P.h_island_cap * icap_scale, 3.0 * P.h_island_cap * icap_scale)
    # 2. Exact 3-component sequence Bayes factor:
    #    E1 = normal same-genome (TNF + UEMB),
    #    E2 = UEMB-confirmed isochore / megaplasmid (h_iso_cap + 2*de_gam),
    #    E3 = covalent GFA/PE outlier island / chromosome (h_island_cap * (1 + (min_bp/1Mb)^2)).
    dots = (st.SPg[pa] * st.SPg[pb]).sum(1).astype(np.float64)
    h2 = np.maximum(1.0 - dots, 0.0)
    na, nb_ = st.SN[pa], st.SN[pb]
    mu0 = ((0.5 * nd.h_c0) / (na + P.tnf_a0) + (0.5 * nd.h_c1) / (1.0 + na / P.h_liso)
           + (0.5 * nd.h_c0) / (nb_ + P.tnf_a0) + (0.5 * nd.h_c1) / (1.0 + nb_ / P.h_liso) + P.h_floor)
    mu1 = mu0 + P.h_between
    both_c = (na > 0) & (nb_ > 0)
    d_gam = np.where(both_c, P.h_k * (h2 * (1.0 / mu0 - 1.0 / mu1) - np.log(mu1 / mu0)), 0.0)
    if nd.emb_active:
        wa, wb = st.SW[pa], st.SW[pb]
        both_e = (wa > 0.0) & (wb > 0.0)
        edot = (st.Zh[pa] * st.Zh[pb]).sum(1).astype(np.float64)
        ed = np.maximum(1.0 - edot, 0.0)
        emu0 = ((0.5 * nd.emb_c0) / (wa + 500.0) + (0.5 * P.emb_c1) / (1.0 + wa / P.h_liso)
                + (0.5 * nd.emb_c0) / (wb + 500.0) + (0.5 * P.emb_c1) / (1.0 + wb / P.h_liso) + P.emb_floor)
        emu1 = emu0 + nd.emb_between
        de_gam = np.where(both_e, P.emb_k * (ed * (1.0 / emu0 - 1.0 / emu1) - np.log(emu1 / emu0)), 0.0)
        e1 = d_gam + de_gam
        e2 = P.h_iso_cap + 2.0 * de_gam
        c_both = _smin2_arr(_smin2_arr(e1, e2), icap_vec)
        c_tnf = _smin2_arr(d_gam, icap_vec)
        c_seq = np.where(both_e, c_both, np.where(both_c, c_tnf, 0.0))
    else:
        c_seq = np.where(both_c, _smin2_arr(d_gam, icap_vec), 0.0)

    # 3. Exact piecewise convex INLOOP SCG exclusion:
    #    F_SCG(D) = gamma1 * min(D, 1) + gamma * max(D - 1, 0), disabled ONLY on sparse-SCG eukaryotes.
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
    d_scg = np.maximum(_scg_pot_arr(dupAB, P.gamma1, P.gamma)
                       - _scg_pot_arr(dupA, P.gamma1, P.gamma)
                       - _scg_pot_arr(dupB, P.gamma1, P.gamma), 0.0)
    cs = np.where(is_euk_sparse, 0.0, d_scg)

    # 4. Biological size ceiling (16 Mb prokaryotes, 45 Mb sparse-SCG microbial eukaryotes)
    max_bp_pair = np.where(is_euk_sparse, P.max_genome_bp_euk, P.max_genome_bp)
    size = np.where(comb_bp > max_bp_pair, 1e3, 0.0)
    if P.s1_knn_seq_guard and nd.S == 1:
        size = np.where((gain <= 0.0) & (c_seq > 0.0), 1e3, size)

    # 5. Exact directed Kirchhoff open-end closure (each closed end pays ONLY the beta of the polymer whose
    #    end actually closed — zero beta[high-cov] subsidy to 1x tips touching a closed circle!)
    oA, oB = openv[pa], openv[pb]
    clo = np.minimum(gain, oA + oB)
    clo_eff = np.minimum(clo, 6.0 + 2.0 * np.log1p(np.maximum(clo - 6.0, 0.0)))
    b_eff = np.where(gain > 1e-9, gain_b / np.maximum(gain, 1e-9), 0.0)
    copen = -b_eff * clo_eff

    # 6. Post-fork haploid allele exclusion (active ONLY on forked strain bubbles)
    hetc = np.zeros(len(pa))
    if P.eta_fork > 0 and st.fb_v1 is not None and len(st.fb_v1):
        h1, h2_ = _bubble_label_pairs(st.z1, st.z2, st.fb_v1, st.fb_v2)
        if len(h1):
            hk, hc = np.unique(h1 * G + h2_, return_counts=True)
            ck = np.minimum(pa, pb) * G + np.maximum(pa, pb)
            pos = np.minimum(np.searchsorted(hk, ck), len(hk) - 1)
            hit = hk[pos] == ck
            hetc = np.where(hit, hc[pos] * P.eta_fork, 0.0)

    # 1. Exact NB2 depth cost (no double-counted Poisson; matches fine_sweep at NS=1); c19 shared positional
    #    offset + sample-island saturation from rank1_min_samples samples on, searched where it can matter
    oth = c_seq + cs + size + copen + hetc - P.kappa + P.knn_tau * (gain <= 0.0)
    cd = _merge_depth_cost(pa, pb, st.SY, st.SE, st.NS, st.BP, nd.s0d, P.alpha, P.sys_depth ** 2, P.depth_neff_cap,
                           icap_vec, rank1_on(P, nd.S), oth)
    return {"cd": cd, "c_seq": c_seq, "cs": cs, "size": size, "copen": copen, "hetc": hetc,
            "max_bp_pair": max_bp_pair, "knn_only": gain <= 0.0,
            "scg_ovl": ((MA > 0.3) & (MB > 0.3)).sum(1)}


def _apply_merges(nd: NodeData, st: State, P: Params, pa: np.ndarray, pb: np.ndarray, dF: np.ndarray,
                  max_bp_pair: np.ndarray, skip_recompute: bool = False):
    """Greedy non-overlapping (star-aware) acceptance of pairs with dF < 0, then exact statistics refresh."""
    G = st.G
    order = np.argsort(dF, kind="stable")
    used = np.zeros(G, bool)
    absorbed = np.zeros(G, bool)
    add_bp = np.zeros(G, np.float64)
    remap = np.arange(G)
    nm = 0
    tot = 0.0
    for i in order:
        if dF[i] >= 0.0:
            break
        a, b = int(pa[i]), int(pb[i])
        if st.BP[b] > st.BP[a]:
            a, b = b, a
        if absorbed[a] or absorbed[b]:
            continue
        lim_bp = float(max_bp_pair[i])
        is_star = (st.BP[b] <= 25000.0) and (st.BP[b] < 0.03 * st.BP[a]) and (st.BP[a] >= 100000.0)
        if is_star:
            if used[b] or remap[a] != a:
                continue
            if add_bp[a] + st.BP[b] > 0.15 * st.BP[a] or st.BP[a] + add_bp[a] + st.BP[b] > lim_bp:
                continue
            absorbed[b] = True
            add_bp[a] += st.BP[b]
            remap[b] = a
        else:
            if used[a] or used[b] or (st.BP[a] + add_bp[a] + st.BP[b] + add_bp[b] > lim_bp):
                continue
            used[a] = used[b] = True
            remap[b] = a
        nm += 1
        tot += dF[i]
    if nm:
        while True:
            nr = remap[remap]
            if np.array_equal(nr, remap):
                break
            remap = nr
        z1n = remap[st.z1]
        z2n = np.where(st.z2 >= 0, remap[np.maximum(st.z2, 0)], -1)
        st.z1, st.z2 = z1n, z2n
        if not skip_recompute:
            recompute_stats(nd, st, P)
    return nm, tot


@nb.njit(cache=True)
def _dup_frac_pairs(MK, pa, pb, is_bac, is_ar):
    """INLOOP duplication fraction of MK[pa] (+ MK[pb] when pb >= 0) on its dominant domain: excess copies over the
    domain's marker count (= replicon_filter._dom_stats).  Sequential sums: bm-onephase dup_frac_row is bit-equal."""
    M = MK.shape[1]
    n_bac = 0
    n_ar = 0
    for j in range(M):
        if is_bac[j]:
            n_bac += 1
        if is_ar[j]:
            n_ar += 1
    out = np.zeros(len(pa))
    for i in range(len(pa)):
        a, b = pa[i], pb[i]
        cb = 0.0
        ca = 0.0
        for j in range(M):
            v = MK[a, j] + (MK[b, j] if b >= 0 else 0.0)
            p = v if v < 1.0 else 1.0
            if is_bac[j]:
                cb += p
            if is_ar[j]:
                ca += p
        use_bac = cb / max(n_bac, 1) >= ca / max(n_ar, 1)
        d = 0.0
        for j in range(M):
            if is_bac[j] if use_bac else is_ar[j]:
                v = MK[a, j] + (MK[b, j] if b >= 0 else 0.0)
                if v > 1.0:
                    d += v - 1.0
        out[i] = d / max(n_bac if use_bac else n_ar, 1)
    return out


def merge_dup_veto_base(nd: NodeData, st: State) -> np.ndarray:
    """float64[n]: the INLOOP duplication fraction of each node's polymer(s) now (max over z1 / z2), the sources the
    final bridge V-cycle's collision veto measures every later merge against."""
    G = st.G
    ids = np.arange(G, dtype=np.int64)
    d0 = _dup_frac_pairs(st.MK, ids, np.full(G, -1, np.int64), nd.mk_is_bac, nd.mk_is_ar)
    base = d0[st.z1]
    m2 = st.z2 >= 0
    base[m2] = np.maximum(base[m2], d0[st.z2[m2]])
    return base


def _merge_veto(nd: NodeData, st: State, pa: np.ndarray, pb: np.ndarray, lim: float,
                base_node: np.ndarray) -> np.ndarray:
    """bool[m]: the merge raises the INLOOP duplication fraction more than lim above its worst source."""
    base = np.zeros(st.G)
    np.maximum.at(base, st.z1, base_node)
    m2 = st.z2 >= 0
    np.maximum.at(base, st.z2[m2], base_node[m2])
    dab = _dup_frac_pairs(st.MK, pa, pb, nd.mk_is_bac, nd.mk_is_ar)
    return dab > np.maximum(base[pa], base[pb]) + lim


def merge_round(nd: NodeData, st: State, P: Params, use_knn: bool = True, verbose: bool = False,
                veto: Optional[Tuple[float, np.ndarray]] = None):
    """veto = (lim, per-node source duplication from merge_dup_veto_base): collision veto (final bridge V-cycle)."""
    t0 = time.time()
    pa, pb, gain, gain_b, openv, nknn = _merge_candidates(nd, st, P, use_knn)
    if len(pa) == 0:
        return 0, 0.0
    T = _pair_terms(nd, st, P, pa, pb, gain, gain_b, openv)
    dF = T["cd"] + T["c_seq"] + T["cs"] + T["size"] + T["copen"] + T["hetc"] - P.kappa + P.knn_tau * T["knn_only"]
    mbp = T["max_bp_pair"]
    if veto is not None:
        bad = _merge_veto(nd, st, pa, pb, veto[0], veto[1])
        if bad.any():
            nd.calib["bridge_merge_vetoed"] = nd.calib.get("bridge_merge_vetoed", 0) + int((bad & (dF < 0.0)).sum())
            ok = ~bad
            pa, pb, dF, mbp = pa[ok], pb[ok], dF[ok], mbp[ok]
    nm, tot = _apply_merges(nd, st, P, pa, pb, dF, mbp)
    if verbose:
        print(f"[merge] cands={len(pa)} (knn+{nknn}) merged={nm} dF={tot:.1f} ({time.time()-t0:.2f}s)", flush=True)
    return nm, tot


# ----------------------------------------------------------------------------------------------
# Polymer completion (c6): undo depth-noise sorting & absorb graph-embedded multi-copy arrays
# ----------------------------------------------------------------------------------------------
@nb.njit(cache=True)
def _mix_depth_gain(y, Ex, inA, r, iters):
    """ll(2-component NB2 depth mixture, soft assignments + mixing weight) - ll(1 component) over member rows.

    Initialised from the given partition, so it can only find what the partition offers; but because memberships
    are soft and the mixing weight is free, a partition created by sorting one polymer's members on their own noise
    collapses back (gain ~ O(1)), whereas two polymers at genuinely different depths keep their full separation."""
    n, S = y.shape
    lam1 = np.zeros(S)
    for s in range(S):
        sy = 0.0
        se = 0.0
        for u in range(n):
            sy += y[u, s]
            se += Ex[u, s]
        lam1[s] = (sy + 0.25) / max(se, 1e-9)
    ll1 = 0.0
    for u in range(n):
        for s in range(S):
            ll1 -= _nb2_dev(y[u, s], Ex[u, s] * lam1[s], r)
    g = np.zeros(n)
    for u in range(n):
        g[u] = 1.0 if inA[u] else 0.0
    la = np.zeros(S)
    lb = np.zeros(S)
    llm = ll1
    for it in range(iters):
        pa = 0.0
        for u in range(n):
            pa += g[u]
        pa = min(max(pa / n, 1e-6), 1.0 - 1e-6)
        for s in range(S):
            sya = 0.0
            sea = 0.0
            syb = 0.0
            seb = 0.0
            for u in range(n):
                sya += g[u] * y[u, s]
                sea += g[u] * Ex[u, s]
                syb += (1.0 - g[u]) * y[u, s]
                seb += (1.0 - g[u]) * Ex[u, s]
            la[s] = (sya + 0.25) / max(sea, 1e-9)
            lb[s] = (syb + 0.25) / max(seb, 1e-9)
        llm = 0.0
        for u in range(n):
            da = 0.0
            db = 0.0
            for s in range(S):
                da += _nb2_dev(y[u, s], Ex[u, s] * la[s], r)
                db += _nb2_dev(y[u, s], Ex[u, s] * lb[s], r)
            a = math.log(pa) - da
            b = math.log(1.0 - pa) - db
            m = a if a > b else b
            lse = m + math.log(math.exp(a - m) + math.exp(b - m))
            llm += lse
            g[u] = math.exp(a - lse)
    return llm - ll1


def _single_member_index(st: State):
    """CSR of single-copy members (z2 < 0) by polymer label: (members sorted by label, labels sorted)."""
    us = np.flatnonzero(st.z2 < 0)
    lab = st.z1[us]
    o = np.argsort(lab, kind="stable")
    return us[o], lab[o]


def completion_round(nd: NodeData, st: State, P: Params, verbose: bool = True):
    """Re-merge fragments of ONE polymer that the fine level split apart by depth-noise sorting.

    Hard memberships without mixing weights (classification likelihood) let fine_sweep sort a low-coverage polymer's
    unitigs on their own Poisson noise (e.g. zero counts in a 0.3x sample) into a same-composition sibling cluster;
    merge_round's cluster GLRT then scores that self-selected partition (+13..+157 nats on DEV tiny_4s) and never
    re-merges it.  Here the depth evidence against merging guest A into host H is the mixture-likelihood gain of a
    soft 2-component NB2 fit to the union's single-copy members over one component, minus its BIC Occam factor:
    invariant to how the union was partitioned.  Sequence (TNF+UEMB), open-end closure, kNN prior and kappa are
    merge_round's exact terms.  A partition-invariant test has little power for a small guest beside a large
    heterogeneous host, so the move is only taken when the remaining evidence is positive (vetoes, not drivers):
    zero shared INLOOP markers & no new duplication, composition Bayes factor favouring one polymer
    (c_seq <= cmp_seq_max), host + guest duplicated INLOOP markers <= cmp_host_max_dup (never feed or create a
    soup), no forked-allele conflict, genome-size ceiling."""
    t0 = time.time()
    pa, pb, gain, gain_b, openv, nknn = _merge_candidates(nd, st, P, use_knn=True)
    if len(pa) == 0:
        return 0, 0.0
    big = np.maximum(st.BP[pa], st.BP[pb])
    small = np.minimum(st.BP[pa], st.BP[pb])
    keep = (big >= P.cmp_min_host_bp) & (small >= P.cmp_min_guest_bp)
    pa, pb, gain, gain_b = pa[keep], pb[keep], gain[keep], gain_b[keep]
    if len(pa) == 0:
        return 0, 0.0
    T = _pair_terms(nd, st, P, pa, pb, gain, gain_b, openv)
    host = np.where(st.BP[pa] >= st.BP[pb], pa, pb)
    guest = np.where(st.BP[pa] >= st.BP[pb], pb, pa)
    dup_h = np.maximum(st.MK[host] - (1.0 + P.scg_slack), 0.0).sum(1)
    dup_g = np.maximum(st.MK[guest] - (1.0 + P.scg_slack), 0.0).sum(1)
    ok = ((T["scg_ovl"] == 0) & (T["cs"] <= 0.0) & (T["c_seq"] <= P.cmp_seq_max)
          & (dup_h + dup_g <= P.cmp_host_max_dup)
          & (T["hetc"] <= 0.0) & (T["size"] <= 0.0))
    idx = np.flatnonzero(ok)
    dmix = np.full(len(pa), np.inf)
    if len(idx):
        mem_s, lab_s = _single_member_index(st)
        r = 1.0 / (P.alpha + P.sys_depth ** 2)
        for i in idx:
            a, h = int(guest[i]), int(host[i])
            mA = mem_s[np.searchsorted(lab_s, a):np.searchsorted(lab_s, a, side="right")]
            mH = mem_s[np.searchsorted(lab_s, h):np.searchsorted(lab_s, h, side="right")]
            if len(mA) == 0 or len(mH) == 0:
                continue
            mem = np.concatenate([mA, mH])
            inA = np.zeros(len(mem), np.bool_)
            inA[:len(mA)] = True
            mg = _mix_depth_gain(nd.y[mem], nd.E[mem], inA, r, P.cmp_em_iters)
            dmix[i] = max(mg - 0.5 * (nd.S + 1) * math.log(len(mem)), 0.0)
    dF = dmix + T["c_seq"] + T["copen"] - P.kappa + P.knn_tau * T["knn_only"]
    dF = np.where(np.isfinite(dF), dF, 1e9)
    nm, tot = _apply_merges(nd, st, P, pa, pb, dF, T["max_bp_pair"])
    if verbose:
        print(f"[complete] cands={len(pa)} guarded={len(idx)} merged={nm} dF={tot:.1f} ({time.time()-t0:.2f}s)",
              flush=True)
    return nm, tot


def _hypergeom_log_tail(M: int, nA: int, nB: int, k: int) -> float:
    """Exact log P(K <= k | Hypergeom(M, nA, nB)) for marker complementarity (nA >= 2, nB >= 2, k <= 1)."""
    if nA < 2 or nB < 2 or M <= 0 or k < 0:
        return 0.0
    nA = min(nA, M)
    nB = min(nB, M)
    k_min = max(0, nA + nB - M)
    if k < k_min:
        return -20.0
    def lcomb(n_, r_):
        return math.lgamma(n_ + 1) - math.lgamma(r_ + 1) - math.lgamma(n_ - r_ + 1)
    denom = lcomb(M, nB)
    terms = [lcomb(nA, j) + lcomb(M - nA, nB - j) - denom for j in range(k_min, min(k, nA, nB) + 1)]
    mx = max(terms)
    return mx + math.log(sum(math.exp(t - mx) for t in terms))


def collapsed_core_round(nd: NodeData, st: State, P: Params, verbose: bool = True, rs=None, fast_terms: bool = False,
                         fast_fallback: Optional[list] = None):
    """Direction #31: Reunite collapsed-core (lam1 + lam2) and bubbly-body / major-strain pieces of ONE strain
    population using Kirchhoff flow conservation + pure Kirchhoff bubble-locus estimator (with empirical within-cluster
    uncertainty bar) + 2-state {lam_main, lam_main + lam_minor} NB2 flow likelihood + Bayesian hypergeometric marker
    complementarity, while strictly blocking Case A (separate 97-99% ANI strains via arms_split==0 + hetc<=0 +
    d_add<=1.0; separate unimodal species via Kirchhoff 2-state evidence + c_seq<=0)."""
    if not P.collapsed_core_flow or nd.bub_left is None or len(nd.bub_v1) == 0:
        return 0, 0.0
    t0 = time.time()
    G, S, n = st.G, nd.S, nd.n
    bv1, bv2, bl, br = nd.bub_v1, nd.bub_v2, nd.bub_left, nd.bub_right
    z1, z2 = st.z1, st.z2
    s1 = z2[bv1] < 0
    s2 = z2[bv2] < 0
    zv1 = np.where(s1, z1[bv1], -1)
    zv2 = np.where(s2, z1[bv2], -1)

    # Hard Case A2 wall: any bubble whose opposite arms reside in different clusters marks separated strains
    split_b = (zv1 >= 0) & (zv2 >= 0) & (zv1 != zv2)
    if split_b.any():
        lo_s = np.minimum(zv1[split_b], zv2[split_b]).astype(np.int64)
        hi_s = np.maximum(zv1[split_b], zv2[split_b]).astype(np.int64)
        sk = np.unique(lo_s * G + hi_s)
    else:
        sk = np.zeros(0, np.int64)

    same_b = (zv1 >= 0) & (zv1 == zv2)
    if not same_b.any():
        return 0, 0.0
    idx_b = np.flatnonzero(same_b)
    zg = zv1[idx_b]
    v1 = bv1[idx_b]; v2 = bv2[idx_b]; b_l = bl[idx_b]; b_r = br[idx_b]
    has_l = (b_l >= 0) & (z1[np.maximum(b_l, 0)] == zg) & (z2[np.maximum(b_l, 0)] < 0) & (b_l != v1) & (b_l != v2)
    has_r = (b_r >= 0) & (z1[np.maximum(b_r, 0)] == zg) & (z2[np.maximum(b_r, 0)] < 0) & (b_r != v1) & (b_r != v2)
    ok_s = has_l | has_r
    if not ok_s.any():
        return 0, 0.0

    yt = nd.y.sum(1)
    et = np.maximum(nd.E.sum(1), 1e-9)
    ys_b = np.where(has_l, yt[np.maximum(b_l, 0)], 0.0) + np.where(has_r, yt[np.maximum(b_r, 0)], 0.0)
    es_b = np.where(has_l, et[np.maximum(b_l, 0)], 0.0) + np.where(has_r, et[np.maximum(b_r, 0)], 0.0)
    d_st = (ys_b + 0.25) / np.maximum(es_b, 1e-9)
    d_as = (yt[v1] + yt[v2] + 0.25) / np.maximum(0.5 * (et[v1] + et[v2]), 1e-9)
    nb_ok = np.bincount(zg[ok_s], minlength=G)
    ys_pool = np.bincount(zg[ok_s], ys_b[ok_s], minlength=G)
    es_pool = np.bincount(zg[ok_s], es_b[ok_s], minlength=G)
    ya_pool = np.bincount(zg[ok_s], yt[v1[ok_s]] + yt[v2[ok_s]], minlength=G)
    ea_pool = np.bincount(zg[ok_s], 0.5 * (et[v1[ok_s]] + et[v2[ok_s]]), minlength=G)
    d_st_p = (ys_pool + 0.25) / np.maximum(es_pool, 1e-9)
    d_as_p = (ya_pool + 0.25) / np.maximum(ea_pool, 1e-9)
    e_arms_p = np.bincount(zg, et[v1] + et[v2], minlength=G)
    se_tot = st.SE.sum(1)
    # Exact geometric midpoint between 1.0 (collapsed-core Kirchhoff flow) and 0.5 (2-copy repeat)
    is_2state = (nb_ok >= P.cc_min_bub) & (d_st_p > 0.7071067811865476 * d_as_p) & (e_arms_p >= P.cc_min_arm_frac * np.maximum(se_tot, 1e-9))
    if not is_2state.any():
        return 0, 0.0

    is_kir_b = ok_s & (d_st > 0.7071067811865476 * d_as)
    nb_kir = np.bincount(zg[is_kir_b], minlength=G)
    use_b = np.where(nb_kir[zg] >= 10, is_kir_b, ok_s)

    is_int_arm = np.zeros(n, bool)
    is_int_arm[v1] = True
    is_int_arm[v2] = True
    is_kir_stem = np.zeros(n, bool)
    if (use_b & has_l).any():
        is_kir_stem[b_l[use_b & has_l]] = True
    if (use_b & has_r).any():
        is_kir_stem[b_r[use_b & has_r]] = True

    au = nd.alpha_u if nd.alpha_u is not None else np.full(n, P.alpha, np.float64)
    sys2_base = P.sys_depth ** 2
    sys2_kir = np.full(G, sys2_base, np.float64)

    # Pure Kirchhoff bubble-locus estimator (immune to oriC non-arm shift & State-1 dilution)
    Y_kir = st.SY.copy()
    E_kir = st.SE.copy()
    NS_kir = st.NS.copy()
    SEA_kir = st.SEA.copy() if st.SEA is not None else np.zeros((G, S), np.float64)
    if st.SEA is None:
        for s in range(S):
            SEA_kir[:, s] = (st.SE[:, s] ** 2) * (P.alpha / np.maximum(st.NS, 1.0))

    Y_kir[is_2state] = 0.0
    E_kir[is_2state] = 0.0
    NS_kir[is_2state] = 0.0
    SEA_kir[is_2state] = 0.0

    ub_2 = use_b & is_2state[zg]
    if ub_2.any():
        z_u = zg[ub_2]; u1 = v1[ub_2]; u2 = v2[ub_2]
        for s in range(S):
            eb_s = 0.5 * (nd.E[u1, s] + nd.E[u2, s])
            np.add.at(Y_kir[:, s], z_u, nd.y[u1, s] + nd.y[u2, s])
            np.add.at(E_kir[:, s], z_u, eb_s)
            np.add.at(SEA_kir[:, s], z_u, (eb_s ** 2) * 0.5 * (au[u1] + au[u2]))
        np.add.at(NS_kir, z_u, 1.0)

    # Combined Kirchhoff + >=1kb backbone estimator (for bubbly <-> non-bubbly collapsed core pairs)
    Y_core = Y_kir.copy()
    E_core = E_kir.copy()
    NS_core = NS_kir.copy()
    SEA_core = SEA_kir.copy()
    bb_mask = (z2 < 0) & is_2state[z1] & (~is_int_arm) & ((nd.length >= 1000.0) | is_kir_stem)
    if bb_mask.any():
        zb = z1[bb_mask]
        for s in range(S):
            np.add.at(Y_core[:, s], zb, nd.y[bb_mask, s])
            np.add.at(E_core[:, s], zb, nd.E[bb_mask, s])
            np.add.at(SEA_core[:, s], zb, (nd.E[bb_mask, s] ** 2) * au[bb_mask])
        np.add.at(NS_core, zb, 1.0)

    # Backbone-only estimator for State-1 (lam_main) accessory pieces
    Y_bb = st.SY.copy()
    E_bb = st.SE.copy()
    NS_bb = st.NS.copy()
    SEA_bb = st.SEA.copy() if st.SEA is not None else SEA_kir.copy()
    bb_only_mask = (z2 < 0) & is_2state[z1] & (~is_int_arm) & ((nd.length >= 500.0) | is_kir_stem)
    if bb_only_mask.any():
        Y_bb[is_2state] = 0.0; E_bb[is_2state] = 0.0; NS_bb[is_2state] = 0.0; SEA_bb[is_2state] = 0.0
        zb2 = z1[bb_only_mask]
        for s in range(S):
            np.add.at(Y_bb[:, s], zb2, nd.y[bb_only_mask, s])
            np.add.at(E_bb[:, s], zb2, nd.E[bb_only_mask, s])
            np.add.at(SEA_bb[:, s], zb2, (nd.E[bb_only_mask, s] ** 2) * au[bb_only_mask])
        np.add.at(NS_bb, zb2, 1.0)
        emp = is_2state & (NS_bb <= 0.2)
        if emp.any():
            Y_bb[emp] = st.SY[emp]; E_bb[emp] = st.SE[emp]; NS_bb[emp] = st.NS[emp]
            if st.SEA is not None:
                SEA_bb[emp] = st.SEA[emp]

    # Per-cluster major-strain fraction (pi_hat, llr_pi, w_pi) AND empirical Kirchhoff macroscopic depth bar sys2_kir
    pi_hat = np.full(G, 0.5, np.float64)
    llr_pi = np.zeros(G, np.float64)
    w_pi = np.zeros(G, np.float64)
    if ub_2.any():
        z_u = zg[ub_2]; u1 = v1[ub_2]; u2 = v2[ub_2]
        o_z = np.argsort(z_u, kind="stable")
        z_s = z_u[o_z]; u1_s = u1[o_z]; u2_s = u2[o_z]
        starts = np.r_[0, np.flatnonzero(z_s[1:] != z_s[:-1]) + 1]
        ends = np.r_[starts[1:], len(z_s)]
        for st_i, en_i in zip(starts, ends):
            g_id = int(z_s[st_i])
            sl_u1 = u1_s[st_i:en_i]; sl_u2 = u2_s[st_i:en_i]
            if st.BP[g_id] >= P.cc_min_guest_bp:
                pi_g, llr_g = arm_ratio_fit(yt[sl_u1], yt[sl_u2], et[sl_u1], et[sl_u2])
                pi_hat[g_id] = pi_g
                llr_pi[g_id] = llr_g
                w_pi[g_id] = float((yt[sl_u1] + yt[sl_u2]).sum())
            if en_i - st_i >= P.cc_min_bub:
                yb_s = yt[sl_u1] + yt[sl_u2]
                eb_s = np.maximum(0.5 * (et[sl_u1] + et[sl_u2]), 1e-9)
                ld_b = np.log((yb_s + 0.25) / eb_s)
                med_b = float(np.median(ld_b))
                sd_b = 1.4826 * float(np.median(np.abs(ld_b - med_b)))
                v_shot = float(np.median(1.0 / (yb_s + 0.5) + 0.5 * (np.maximum(au[sl_u1] - P.alpha, 0.0) + np.maximum(au[sl_u2] - P.alpha, 0.0))))
                v_ex = max(sd_b * sd_b - v_shot, 0.0)
                sys2_kir[g_id] = float(np.clip(v_ex, sys2_base, 4.0 * sys2_base))

    dt = None
    if fast_terms:
        try:
            dt = rs.debug_merge_terms(use_knn=True)
        except Exception as exc:
            # Nothing in st has changed in this round yet: refresh the full statistics and redo the round on the
            # exact v7 path. The caller's own `fast_fallback` list tells it to stay exact for its remaining rounds;
            # nd.calib["fast_cc_error"] is telemetry only (it outlives the call, so it is never read back).
            nd.calib["fast_cc_error"] = repr(exc)[:200]
            if fast_fallback is not None:
                fast_fallback.append(repr(exc)[:200])
            if verbose:
                print(f"[collapsed_core] fast terms unavailable ({exc!r}); exact Python path", flush=True)
            recompute_stats(nd, st, P)
            return collapsed_core_round(nd, st, P, verbose=verbose, rs=rs, fast_terms=False)
    use_rs_terms = dt is not None
    if use_rs_terms:
        pa, pb = dt["pa"], dt["pb"]
        if len(pa) == 0:
            return 0, 0.0
        big = np.maximum(st.BP[pa], st.BP[pb])
        small = np.minimum(st.BP[pa], st.BP[pb])
        keep = (big >= P.cmp_min_host_bp) & (small >= P.cc_min_guest_bp) & (is_2state[pa] | is_2state[pb])
        if os.environ.get("BM_OO_FAST_CC_SHADOW") == "1":
            _fast_cc_shadow_check(nd, st, P, rs, dt, keep, verbose)
        pa, pb = pa[keep], pb[keep]
        if len(pa) == 0:
            return 0, 0.0
        MA_k, MB_k = st.MK[pa], st.MK[pb]
        T = {
            "cd": dt["cd"][keep],
            "c_seq": dt["c_seq"][keep],
            "cs": dt["cs"][keep],
            "size": dt["size"][keep],
            "copen": dt["copen"][keep],
            "hetc": dt["hetc"][keep],
            "max_bp_pair": dt["max_bp_pair"][keep],
            "knn_only": dt["gain"][keep] <= 0.0,
            "scg_ovl": ((MA_k > 0.3) & (MB_k > 0.3)).sum(1),
        }
    else:
        if rs is not None and hasattr(rs, 'merge_cands'):
            pa, pb, gain, gain_b, openv, _ = rs.merge_cands(use_knn=True)
        else:
            pa, pb, gain, gain_b, openv, _ = _merge_candidates(nd, st, P, use_knn=True)
        if len(pa) == 0:
            return 0, 0.0
        big = np.maximum(st.BP[pa], st.BP[pb])
        small = np.minimum(st.BP[pa], st.BP[pb])
        keep = (big >= P.cmp_min_host_bp) & (small >= P.cc_min_guest_bp) & (is_2state[pa] | is_2state[pb])
        pa, pb, gain, gain_b = pa[keep], pb[keep], gain[keep], gain_b[keep]
        if len(pa) == 0:
            return 0, 0.0
        T = _pair_terms(nd, st, P, pa, pb, gain, gain_b, openv)
    m = len(pa)
    lo_p = np.minimum(pa, pb).astype(np.int64)
    hi_p = np.maximum(pa, pb).astype(np.int64)
    if len(sk):
        keys = lo_p * G + hi_p
        pos = np.minimum(np.searchsorted(sk, keys), len(sk) - 1)
        has_split = sk[pos] == keys
    else:
        has_split = np.zeros(m, bool)

    MA, MB = st.MK[pa], st.MK[pb]
    thr = 1.0 + P.scg_slack
    dupA = np.maximum(MA - thr, 0.0).sum(1)
    dupB = np.maximum(MB - thr, 0.0).sum(1)
    dupAB = np.maximum(MA + MB - thr, 0.0).sum(1)
    d_add = dupAB - dupA - dupB
    # Compute exact dominant-domain post-merge raw dup fraction (matches replicon_filter._dom_stats)
    # so collapsed_core_round never merges two clean pieces into a >=10% strain soup.
    M_bac = max(int(nd.mk_is_bac.sum()), 1)
    M_ar = max(int(nd.mk_is_ar.sum()), 1)
    MAB = MA + MB
    pres_ab = np.minimum(MAB, 1.0)
    cb_ab = pres_ab[:, nd.mk_is_bac].sum(1) / M_bac if nd.mk_is_bac.any() else np.zeros(m)
    ca_ab = pres_ab[:, nd.mk_is_ar].sum(1) / M_ar if nd.mk_is_ar.any() else np.zeros(m)
    df_bac = np.maximum(MAB[:, nd.mk_is_bac] - 1.0, 0.0).sum(1) / M_bac if nd.mk_is_bac.any() else np.zeros(m)
    df_ar = np.maximum(MAB[:, nd.mk_is_ar] - 1.0, 0.0).sum(1) / M_ar if nd.mk_is_ar.any() else np.zeros(m)
    dup_frac_ab = np.where(cb_ab >= ca_ab, df_bac, df_ar)
    elig = ((~has_split) & (T["hetc"] <= 0.0) & (T["c_seq"] <= 0.0) & (T["size"] <= 0.0)
            & (d_add <= 1.0) & (dupAB <= P.cmp_host_max_dup) & (dup_frac_ab < 0.095))
    idx_e = np.flatnonzero(elig)
    if len(idx_e) == 0:
        return 0, 0.0

    pa_e, pb_e = pa[idx_e], pb[idx_e]
    icap_e = np.full(len(idx_e), P.h_island_cap, np.float64)
    oth_e = np.full(len(idx_e), -np.inf, np.float64)
    gc_sl = nd.gc_slope if (P.depth_len_uncert and nd.gc_slope is not None) else np.zeros(S, np.float64)
    sgc = st.SGC if st.SGC is not None else np.full(G, 0.5, np.float64)
    setot = st.SETOT if st.SETOT is not None else np.ones(G, np.float64)

    # State C (Collapsed core lam_main + lam_minor):
    # - When BOTH partners are 2-state bubbly: pure Kirchhoff bubble-locus flow (Y_kir, E_kir) with empirical bar sys2_kir
    # - When ONE partner is 2-state bubbly & one is non-bubbly collapsed core: combined (Y_core, E_core) with sys2_kir
    cd_C = _merge_depth_cost_uncert(pa_e, pb_e, Y_core, E_core, SEA_core, sgc, setot, NS_core, st.BP,
                                    nd.s0d, gc_sl, sys2_kir, sys2_base, P.depth_neff_cap, icap_e,
                                    rank1_on(P, S), oth_e)
    both_2 = is_2state[pa_e] & is_2state[pb_e]
    df_pi = np.zeros(len(idx_e), np.float64)
    if both_2.any():
        bi = np.flatnonzero(both_2)
        cd_kir = _merge_depth_cost_uncert(pa_e[bi], pb_e[bi], Y_kir, E_kir, SEA_kir, sgc, setot, NS_kir, st.BP,
                                          nd.s0d, gc_sl, sys2_kir, sys2_base, P.depth_neff_cap, icap_e[bi],
                                          rank1_on(P, S), oth_e[bi])
        cd_C[bi] = cd_kir
        # Exact 2-state strain-ratio Bayes factor (delta-method propagation of sys2_kir + binomial variance on
        # pi = lam_main/(lam_main+lam_minor) in [0.50, 0.92], prior var = 0.42^2/12).  Only evaluated when BOTH
        # clusters have confirmed asymmetric strain ratios (llr_pi >= 10) so boundary 1:1 ties never get an Occam bonus.
        pi_v0 = (0.42 ** 2) / 12.0
        for loc_b in bi:
            ga, gb = int(pa_e[loc_b]), int(pb_e[loc_b])
            if llr_pi[ga] >= 10.0 and llr_pi[gb] >= 10.0 and w_pi[ga] >= 10.0 and w_pi[gb] >= 10.0:
                pia, pib = float(pi_hat[ga]), float(pi_hat[gb])
                na = min(max(float(st.BP[ga]) / 20000.0, 1.0), float(P.depth_neff_cap))
                nb_ = min(max(float(st.BP[gb]) / 20000.0, 1.0), float(P.depth_neff_cap))
                va = ((pia * (1.0 - pia)) ** 2) * (2.0 * sys2_kir[ga] / na) + (pia * (1.0 - pia)) / w_pi[ga]
                vb = ((pib * (1.0 - pib)) ** 2) * (2.0 * sys2_kir[gb] / nb_) + (pib * (1.0 - pib)) / w_pi[gb]
                vsum = max(va + vb, 1e-6)
                df_pi[loc_b] = 0.5 * ((pia - pib) ** 2) / vsum - 0.5 * math.log1p(pi_v0 / vsum)

    # State 1 (Major strain lam_main = pi_hat * Lambda_kir) for smaller 0-SCG-overlap accessory pieces
    cd_1 = np.full(len(idx_e), np.inf, np.float64)
    host_e = np.where(st.BP[pa_e] >= st.BP[pb_e], pa_e, pb_e)
    guest_e = np.where(st.BP[pa_e] >= st.BP[pb_e], pb_e, pa_e)
    s1_ok = is_2state[host_e] & (pi_hat[host_e] >= 0.55) & (st.BP[guest_e] < 0.35 * st.BP[host_e]) & (T["scg_ovl"][idx_e] == 0)
    if s1_ok.any():
        si = np.flatnonzero(s1_ok)
        H1, G1 = host_e[si], guest_e[si]
        k1 = len(si)
        ar = np.arange(k1, dtype=np.int64)
        SY1 = np.concatenate([Y_bb[G1], Y_kir[H1] * pi_hat[H1, None]])
        SE1 = np.concatenate([E_bb[G1], E_kir[H1]])
        SEA1 = np.concatenate([SEA_bb[G1], SEA_kir[H1]])
        SGC1 = np.concatenate([sgc[G1], sgc[H1]])
        SET1 = np.concatenate([setot[G1], setot[H1]])
        NS1 = np.concatenate([NS_bb[G1], NS_kir[H1]])
        BP1 = np.concatenate([st.BP[G1], st.BP[H1]])
        SYS1 = np.concatenate([sys2_kir[G1], sys2_kir[H1]])
        c1_v = _merge_depth_cost_uncert(ar, ar + k1, SY1, SE1, SEA1, SGC1, SET1, NS1, BP1, nd.s0d, gc_sl,
                                        SYS1, sys2_base, P.depth_neff_cap, np.full(k1, P.h_island_cap),
                                        rank1_on(P, S), np.full(k1, -np.inf))
        cd_1[si] = c1_v + math.log(2.0)

    n_bac = int(nd.mk_is_bac.sum())
    n_ar = int(nd.mk_is_ar.sum())
    df_comp = np.zeros(len(idx_e), np.float64)
    for loc_i, orig_i in enumerate(idx_e):
        ma = MA[orig_i]; mb = MB[orig_i]
        cb = float(np.minimum(ma[nd.mk_is_bac] + mb[nd.mk_is_bac], 1.0).sum()) / max(n_bac, 1) if n_bac else 0.0
        ca = float(np.minimum(ma[nd.mk_is_ar] + mb[nd.mk_is_ar], 1.0).sum()) / max(n_ar, 1) if n_ar else 0.0
        dom = nd.mk_is_bac if cb >= ca else nd.mk_is_ar
        M_dom = int(dom.sum())
        nA_d = int((ma[dom] > 0.3).sum())
        nB_d = int((mb[dom] > 0.3).sum())
        k_d = int(((ma[dom] > 0.3) & (mb[dom] > 0.3)).sum())
        if k_d <= 1 and nA_d >= 2 and nB_d >= 2:
            df_comp[loc_i] = _hypergeom_log_tail(M_dom, nA_d, nB_d, k_d)

    cd_flow = np.minimum(np.minimum(T["cd"][idx_e], cd_C + df_pi), cd_1)
    dF_e = (cd_flow + T["c_seq"][idx_e] + T["cs"][idx_e] + df_comp + T["copen"][idx_e]
            - P.kappa + P.knn_tau * T["knn_only"][idx_e])
    dF = np.full(m, 1e9, np.float64)
    dF[idx_e] = dF_e
    nm, tot = _apply_merges(nd, st, P, pa, pb, dF, T["max_bp_pair"], skip_recompute=use_rs_terms)
    if verbose:
        print(f"[collapsed_core] cands={m} elig={len(idx_e)} merged={nm} dF={tot:.1f} ({time.time()-t0:.2f}s)", flush=True)
    return nm, tot


def cluster_depth_bars(nd: NodeData, st: State, P: Params) -> Dict[int, Dict]:
    """Direction #31: Compute explicit connected-cluster (depth +/- sigma) uncertainty bars and 2-state Kirchhoff
    flow summary {lam_main, lam_minor, lam_core} per non-empty polymer cluster."""
    if getattr(st, "G", None) is None or getattr(nd, "S", None) is None or getattr(st, "BP", None) is None:
        return {}
    G, S = st.G, nd.S
    au = nd.alpha_u if nd.alpha_u is not None else np.full(nd.n, P.alpha, np.float64)
    sys2_base = P.sys_depth ** 2
    z1, z2 = st.z1, st.z2
    yt = nd.y.sum(1)
    et = np.maximum(nd.E.sum(1), 1e-9)

    # Kirchhoff bubble stats per cluster
    nb_ok = np.zeros(G, np.int64)
    kr_p = np.zeros(G, np.float64)
    is_2s = np.zeros(G, bool)
    lam_kir = np.full((G, S), np.nan, np.float64)
    pi_hat = np.full(G, 0.5, np.float64)
    sys2_kir = np.full(G, sys2_base, np.float64)
    if nd.bub_left is not None and len(nd.bub_v1):
        bv1, bv2, bl, br = nd.bub_v1, nd.bub_v2, nd.bub_left, nd.bub_right
        zv1 = np.where(z2[bv1] < 0, z1[bv1], -1)
        zv2 = np.where(z2[bv2] < 0, z1[bv2], -1)
        same_b = (zv1 >= 0) & (zv1 == zv2)
        if same_b.any():
            idx_b = np.flatnonzero(same_b)
            zg = zv1[idx_b]; v1 = bv1[idx_b]; v2 = bv2[idx_b]; b_l = bl[idx_b]; b_r = br[idx_b]
            has_l = (b_l >= 0) & (z1[np.maximum(b_l, 0)] == zg) & (z2[np.maximum(b_l, 0)] < 0) & (b_l != v1) & (b_l != v2)
            has_r = (b_r >= 0) & (z1[np.maximum(b_r, 0)] == zg) & (z2[np.maximum(b_r, 0)] < 0) & (b_r != v1) & (b_r != v2)
            ok_s = has_l | has_r
            if ok_s.any():
                ys_b = np.where(has_l, yt[np.maximum(b_l, 0)], 0.0) + np.where(has_r, yt[np.maximum(b_r, 0)], 0.0)
                es_b = np.where(has_l, et[np.maximum(b_l, 0)], 0.0) + np.where(has_r, et[np.maximum(b_r, 0)], 0.0)
                d_st = (ys_b + 0.25) / np.maximum(es_b, 1e-9)
                d_as = (yt[v1] + yt[v2] + 0.25) / np.maximum(0.5 * (et[v1] + et[v2]), 1e-9)
                nb_ok = np.bincount(zg[ok_s], minlength=G)
                ys_pool = np.bincount(zg[ok_s], ys_b[ok_s], minlength=G)
                es_pool = np.bincount(zg[ok_s], es_b[ok_s], minlength=G)
                ya_pool = np.bincount(zg[ok_s], yt[v1[ok_s]] + yt[v2[ok_s]], minlength=G)
                ea_pool = np.bincount(zg[ok_s], 0.5 * (et[v1[ok_s]] + et[v2[ok_s]]), minlength=G)
                d_st_p = (ys_pool + 0.25) / np.maximum(es_pool, 1e-9)
                d_as_p = (ya_pool + 0.25) / np.maximum(ea_pool, 1e-9)
                kr_p = np.where(nb_ok > 0, d_st_p / np.maximum(d_as_p, 1e-9), 0.0)
                e_arms_p = np.bincount(zg, et[v1] + et[v2], minlength=G)
                is_2s = (nb_ok >= P.cc_min_bub) & (d_st_p > 0.7071067811865476 * d_as_p) & (e_arms_p >= P.cc_min_arm_frac * np.maximum(st.SE.sum(1), 1e-9))
                is_kir_b = ok_s & (d_st > 0.7071067811865476 * d_as)
                nb_kir = np.bincount(zg[is_kir_b], minlength=G)
                use_b = np.where(nb_kir[zg] >= 10, is_kir_b, ok_s) & is_2s[zg]
                if use_b.any():
                    z_u = zg[use_b]; u1 = v1[use_b]; u2 = v2[use_b]
                    yk = np.zeros((G, S), np.float64); ek = np.zeros((G, S), np.float64)
                    for s in range(S):
                        np.add.at(yk[:, s], z_u, nd.y[u1, s] + nd.y[u2, s])
                        np.add.at(ek[:, s], z_u, 0.5 * (nd.E[u1, s] + nd.E[u2, s]))
                    m2 = is_2s & (ek.sum(1) > 0)
                    lam_kir[m2] = (yk[m2] + 0.25) / np.maximum(ek[m2], 1e-9)
                    o_z = np.argsort(z_u, kind="stable")
                    z_s = z_u[o_z]; u1_s = u1[o_z]; u2_s = u2[o_z]
                    starts = np.r_[0, np.flatnonzero(z_s[1:] != z_s[:-1]) + 1]
                    ends = np.r_[starts[1:], len(z_s)]
                    for st_i, en_i in zip(starts, ends):
                        g_id = int(z_s[st_i])
                        sl_u1 = u1_s[st_i:en_i]; sl_u2 = u2_s[st_i:en_i]
                        pi_hat[g_id], _ = arm_ratio_fit(yt[sl_u1], yt[sl_u2], et[sl_u1], et[sl_u2])
                        if en_i - st_i >= P.cc_min_bub:
                            yb_s = yt[sl_u1] + yt[sl_u2]
                            eb_s = np.maximum(0.5 * (et[sl_u1] + et[sl_u2]), 1e-9)
                            ld_b = np.log((yb_s + 0.25) / eb_s)
                            sd_b = 1.4826 * float(np.median(np.abs(ld_b - float(np.median(ld_b)))))
                            v_shot = float(np.median(1.0 / (yb_s + 0.5) + 0.5 * (np.maximum(au[sl_u1] - P.alpha, 0.0) + np.maximum(au[sl_u2] - P.alpha, 0.0))))
                            sys2_kir[g_id] = float(np.clip(max(sd_b * sd_b - v_shot, 0.0), sys2_base, 4.0 * sys2_base))

    sea_bar = np.zeros((G, S), np.float64)
    single_m = (z1 >= 0) & (z2 < 0)
    pair_m = (z1 >= 0) & (z2 >= 0) & (z1 != z2)
    for zlab, msk in ((z1, single_m | pair_m), (z2, pair_m)):
        zz = zlab[msk]
        if len(zz):
            for s in range(S):
                sea_bar[:, s] += np.bincount(zz, (nd.E[msk, s] ** 2) * au[msk], minlength=G)
    out: Dict[int, Dict] = {}
    for g_id in np.flatnonzero(st.BP >= P.min_bin_bp):
        g_i = int(g_id)
        neff = min(max(float(st.BP[g_i]) / 20000.0, 1.0), float(P.depth_neff_cap))
        ya = np.maximum(st.SY[g_i], 0.0)
        ea = np.maximum(st.SE[g_i], 1e-9)
        lam = (ya + 0.25) / ea
        al_g = np.clip(sea_bar[g_i] / np.maximum(ea * ea, 1e-18), 1e-6, 1.0)
        log_var = 1.0 / (ya + 0.5) + al_g + sys2_kir[g_i] / neff
        log_sd = np.sqrt(log_var)
        rec: Dict = {
            "depth_mean": [round(float(v), 3) for v in lam],
            "depth_log_sd": [round(float(v), 4) for v in log_sd],
            "depth_sd": [round(float(lam[s] * log_sd[s]), 3) for s in range(S)],
            "kir_bub": int(nb_ok[g_i]),
            "kir_ratio": round(float(kr_p[g_i]), 3),
            "is_2state": bool(is_2s[g_i]),
        }
        if is_2s[g_i] and np.all(np.isfinite(lam_kir[g_i])):
            lk = lam_kir[g_i]
            pi_g = float(pi_hat[g_i])
            rec["lam_core"] = [round(float(v), 3) for v in lk]
            rec["lam_main"] = [round(float(v * pi_g), 3) for v in lk]
            rec["lam_minor"] = [round(float(v * (1.0 - pi_g)), 3) for v in lk]
            rec["pi_main"] = round(pi_g, 3)
        out[g_i] = rec
    return out

def copy_absorb_round(nd: NodeData, st: State, P: Params, verbose: bool = True):
    """Absorb a GFA-embedded multi-copy guest (rDNA / IS / subtelomeric arrays) into its host as a copy-c member.

    The fine level allows copy-2 only per branched unitig, so a whole array at c x the host's depth (c = 2..copy_max
    in every sample) is left as its own small polymer and parked.  Guest A joins host H when
        depth NB2 GLRT of A at c*lam_H  +  sequence  +  exact open-end closure  - kappa + c2_pen  < 0,
    with vetoes: open-end closure gain >= 1 into H (one exact overlap, or two PE-supported ends), H is the ONLY
    large polymer A closes into (shared cross-genome repeats stay unassigned), A carries no INLOOP marker weight at
    all, A small vs H (total absorbed bp per host <= copy_max_guest_frac; called once per solve), H not a
    duplicated-SCG soup.  Single-copy guest members become copy-2 members (z1 = z2 = H: excluded from H's depth
    statistics, counted once in bp); guest members shared with a third polymer B keep the pair (H, B)."""
    t0 = time.time()
    G = st.G
    ga, gb, gw, gwb, openv = _graph_merge_cands(st.z1, st.z2, nd.adj_ptr, nd.adj_end, nd.adj_w, st.beta, G, nd.n)
    if len(ga) == 0:
        return 0
    uk, inv = np.unique(ga * G + gb, return_inverse=True)
    gain = np.bincount(inv, gw)
    gain_b = np.bincount(inv, gwb)
    pa, pb = uk // G, uk % G
    okc = (st.CNT[pa] > 0) & (st.CNT[pb] > 0)
    pa, pb, gain, gain_b = pa[okc], pb[okc], gain[okc], gain_b[okc]
    host = np.where(st.BP[pa] >= st.BP[pb], pa, pb)
    guest = np.where(st.BP[pa] >= st.BP[pb], pb, pa)
    # number of distinct large polymers each guest closes into by exact overlap
    hostlike = (gain >= 1.0) & (st.BP[host] >= P.copy_min_host_bp)
    n_hosts = np.bincount(guest[hostlike], minlength=G)
    with np.errstate(divide="ignore", invalid="ignore"):
        lam_g = (st.SY[guest] + 0.25) / np.maximum(st.SE[guest], 1e-9)
        lam_h = (st.SY[host] + 0.25) / np.maximum(st.SE[host], 1e-9)
    ratio = lam_g.sum(1) / np.maximum(lam_h.sum(1), 1e-9)
    c = np.rint(ratio)
    dup_h = np.maximum(st.MK[host] - (1.0 + P.scg_slack), 0.0).sum(1)
    g_scg = (st.MK[guest] > 0.0).sum(1)
    ok = (hostlike & (n_hosts[guest] == 1) & (st.BP[guest] >= P.cmp_min_guest_bp)
          & (st.BP[guest] <= np.minimum(P.copy_max_guest_frac * st.BP[host], P.copy_max_guest_bp))
          & (c >= 2) & (c <= P.copy_max) & (g_scg == 0) & (dup_h <= P.cmp_host_max_dup)
          & (st.NS[guest] > 0.2) & (st.NS[host] > 0.2))
    idx = np.flatnonzero(ok)
    if len(idx) == 0:
        if verbose:
            print(f"[copyc] cands=0 ({time.time()-t0:.2f}s)", flush=True)
        return 0
    A, H, cc = guest[idx], host[idx], c[idx]
    m = len(idx)
    ar = np.arange(m)
    SY2 = np.concatenate([st.SY[A], st.SY[H] * cc[:, None]])
    SE2 = np.concatenate([st.SE[A], st.SE[H]])
    NS2 = np.concatenate([st.NS[A], st.NS[H]])
    BP2 = np.concatenate([st.BP[A], st.BP[H]])
    cd = _merge_depth_cost(ar, ar + m, SY2, SE2, NS2, BP2, nd.s0d, P.alpha, P.sys_depth ** 2, P.depth_neff_cap,
                           np.zeros(m), False, np.zeros(m))   # a specific copy-number hypothesis: no offset / saturation
    T = _pair_terms(nd, st, P, A, H, gain[idx], gain_b[idx], openv)
    dF = cd + T["c_seq"] + T["copen"] - P.kappa + P.c2_pen
    order = np.argsort(dF, kind="stable")
    done = np.zeros(G, bool)
    add_bp = np.zeros(G, np.float64)
    nk = 0
    for i in order:
        if dF[i] >= 0.0:
            break
        a, h = int(A[i]), int(H[i])
        if done[a] or done[h]:
            continue
        if add_bp[h] + st.BP[a] > P.copy_max_guest_frac * st.BP[h]:
            continue
        done[a] = True
        add_bp[h] += st.BP[a]
        z1a = st.z1 == a
        z2a = st.z2 == a
        own = z1a & ((st.z2 < 0) | z2a)
        st.z1[own] = h
        st.z2[own] = h
        pair1 = z1a & ~own
        st.z1[pair1] = h
        st.z2[z2a & ~own] = h
        nk += 1
        if verbose:
            print(f"[copyc] {a}({st.BP[a]/1e3:.0f}k) -> {h}({st.BP[h]/1e6:.2f}M) c={int(cc[i])} dF={dF[i]:+.1f}",
                  flush=True)
    if nk:
        recompute_stats(nd, st, P)
    if verbose:
        print(f"[copyc] cands={m} absorbed={nk} ({time.time()-t0:.2f}s)", flush=True)
    return nk


# ----------------------------------------------------------------------------------------------
# Strain-fork move (prokaryotic sister strains, guarded against diploid euks & phage quasispecies)
# ----------------------------------------------------------------------------------------------

def _eval_single_merge_df(nd: NodeData, P: Params, u1: np.ndarray, u2: np.ndarray) -> float:
    """Exact merge_round dF for merging two node sets u1 and u2 (used to gate split_soup so F strictly descends!)."""
    bp1, bp2 = float(nd.length[u1].sum()), float(nd.length[u2].sum())
    if bp1 < P.soup_min_child_bp or bp2 < P.soup_min_child_bp:
        return -1e9
    y1, e1 = nd.y[u1].sum(0), nd.E[u1].sum(0)
    y2, e2 = nd.y[u2].sum(0), nd.E[u2].sum(0)
    # 2. Hellinger comp
    c1, c2 = nd.tnf[u1].sum(0), nd.tnf[u2].sum(0)
    n1, n2 = float(c1.sum()), float(c2.sum())
    p1 = (c1 + P.tnf_a0 * nd.pglob) / (n1 + P.tnf_a0)
    p2 = (c2 + P.tnf_a0 * nd.pglob) / (n2 + P.tnf_a0)
    h2 = max(1.0 - float((np.sqrt(p1) * np.sqrt(p2)).sum()), 0.0)
    mu0 = _vh(n1, P.tnf_a0, nd.h_c0, nd.h_c1, P.h_liso, P.h_floor) + _vh(n2, P.tnf_a0, nd.h_c0, nd.h_c1, P.h_liso, P.h_floor)
    mu1 = mu0 + P.h_between
    d_gam = P.h_k * (h2 * (1.0 / mu0 - 1.0 / mu1) - math.log(mu1 / mu0))
    # 2b. UEMB
    ce = 0.0
    if nd.emb_active:
        w1, w2 = float(nd.emb_w[u1].sum()), float(nd.emb_w[u2].sum())
        if w1 > 0 and w2 > 0:
            z1 = (nd.emb_u[u1] * nd.emb_w[u1, None]).sum(0); z1 /= max(float(np.linalg.norm(z1)), 1e-9)
            z2 = (nd.emb_u[u2] * nd.emb_w[u2, None]).sum(0); z2 /= max(float(np.linalg.norm(z2)), 1e-9)
            ed = max(1.0 - float((z1 * z2).sum()), 0.0)
            emu0 = ((0.5 * nd.emb_c0) / (w1 + 500.0) + (0.5 * P.emb_c1) / (1.0 + w1 / P.h_liso)
                    + (0.5 * nd.emb_c0) / (w2 + 500.0) + (0.5 * P.emb_c1) / (1.0 + w2 / P.h_liso) + P.emb_floor)
            emu1 = emu0 + nd.emb_between
            ce = P.emb_k * (ed * (1.0 / emu0 - 1.0 / emu1) - math.log(emu1 / emu0))
    # 3. Exact piecewise convex SCG exclusion
    m1 = np.zeros(nd.M); m2 = np.zeros(nd.M)
    for u in u1:
        for j in range(nd.mk_ptr[u], nd.mk_ptr[u + 1]):
            m1[nd.mk_id[j]] += nd.mk_w[j]
    for u in u2:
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
    d_scg = max(_scg_pot(dup12, P.gamma1, P.gamma) - _scg_pot(dup1, P.gamma1, P.gamma) - _scg_pot(dup2, P.gamma1, P.gamma), 0.0)
    cs = 0.0 if is_euk else d_scg
    # 4. Graph cut open-end penalty (same sublinear clo_eff as merge_round!)
    in2 = np.zeros(nd.n, bool); in2[u2] = True
    cut = 0.0
    for u in u1:
        for s in range(2):
            e = 2 * u + s
            best_w = 0.0
            for j in range(nd.adj_ptr[e], nd.adj_ptr[e + 1]):
                v = nd.adj_end[j] >> 1
                if in2[v] and nd.adj_w[j] > best_w:
                    best_w = nd.adj_w[j]
            cut += best_w
    clo = 2.0 * cut
    clo_eff = min(clo, 6.0 + 2.0 * math.log1p(max(clo - 6.0, 0.0)))
    lam1 = ((y1 + 0.25) / np.maximum(e1, 1e-9)).sum() * nd.kfrac
    lam2 = ((y2 + 0.25) / np.maximum(e2, 1e-9)).sum() * nd.kfrac
    b1 = min(P.beta0 + P.beta1 * lam1, P.beta_max)
    b2 = min(P.beta0 + P.beta1 * lam2, P.beta_max)
    copen = -0.5 * (b1 + b2) * clo_eff
    min_bp = min(bp1, bp2)
    icap_scale = 1.0 + (min_bp / 1.0e6) ** 2
    icap = (P.h_island_cap if clo > 0 else 3.0 * P.h_island_cap) * icap_scale
    # 1. depth: merge_round's exact cost of the two node sets (incl. the c19 shared offset at S >= 2)
    cd = float(_merge_depth_cost(np.array([0]), np.array([1]), np.stack([y1, y2]), np.stack([e1, e2]),
                                 np.array([float(max(len(u1), 1)), float(max(len(u2), 1))]), np.array([bp1, bp2]),
                                 nd.s0d, P.alpha, P.sys_depth ** 2, P.depth_neff_cap, np.array([icap]),
                                 rank1_on(P, nd.S), np.array([-np.inf]))[0])
    if nd.emb_active and float(nd.emb_w[u1].sum()) > 0 and float(nd.emb_w[u2].sum()) > 0:
        c_seq = float(_smin2(_smin2(d_gam + ce, P.h_iso_cap + 2.0 * ce), icap))
    else:
        c_seq = float(_smin2(d_gam, icap))
    knn_pen = P.knn_tau if clo <= 0.0 else 0.0
    return cd + c_seq + cs + copen - P.kappa + knn_pen


def split_soup_round(nd: NodeData, st: State, P: Params, verbose: bool = True, _skip_recompute: bool = False):
    """Exact free-energy-gated soup fission: splits prokaryotic duplicated-SCG soups (seeded by cannot-link
    duplicated INLOOP markers!) and oversized S=1 eukaryotic soups ONLY when dF_merge(A1, A2) > soup_min_df."""
    t0 = time.time()
    labs = np.where((st.CNT > 0) & (st.BP >= P.soup_min_bp))[0]
    labs = labs[np.argsort(-st.BP[labs], kind="stable")]
    # Skip already-forked sister-strain polymers (they carry legitimately shared bubble/stem SCGs!)
    forked_labs = set()
    if st.fb_v1 is not None and len(st.fb_v1):
        for u in np.concatenate([st.fb_v1, st.fb_v2]):
            if st.z1[u] >= 0:
                forked_labs.add(int(st.z1[u]))
            if st.z2[u] >= 0:
                forked_labs.add(int(st.z2[u]))
    free = list(np.where(st.CNT == 0)[0][::-1])
    thr = 1.0 + P.scg_slack
    ns = 0
    for A in labs:
        if not free:
            break
        if int(A) in forked_labs:
            continue
        mk = st.MK[A]
        dup = float(np.maximum(mk - thr, 0.0).sum())
        nbac = int((mk[nd.mk_is_bac] > 0.3).sum()) if nd.mk_is_bac.any() else 0
        nar = int((mk[nd.mk_is_ar] > 0.3).sum()) if nd.mk_is_ar.any() else 0
        is_euk = ((st.BP[A] > 5.0e6) & (nbac < 38) & (nar < 15)) or ((st.BP[A] > 3.0e6) & (nbac < 20) & (nar < 11))
        need_prok = (not is_euk) and (dup >= P.soup_min_dup)
        need_euk = (nd.S == 1) and (st.BP[A] >= 35.0e6)
        if not (need_prok or need_euk):
            continue
        nodes = np.where((st.z1 == A) & (st.z2 < 0))[0]
        big = nodes[nd.length[nodes] >= 1000.0]
        if len(big) < 12:
            continue
        # Build normalized joint feature matrix over big unitigs: [Hellinger, UEMB (if active), log-depth]
        feats = [nd.sp_u[big].astype(np.float64) * math.sqrt(2.0)]
        if nd.emb_active:
            eb = nd.emb_u[big].astype(np.float64)
            feats.append(eb * 0.65)
        ld = np.log((nd.y[big] + 0.25) / np.maximum(nd.E[big], 1e-9))
        feats.append(ld * (0.12 / max(P.sys_depth, 0.05)))
        X = np.concatenate(feats, axis=1)
        W = np.minimum(nd.length[big], 50000.0)
        Xc = X - (X * W[:, None]).sum(0) / W.sum()
        # Init centroids: (1) maximally separated cannot-link duplicated SCG pair if available, else top PC
        c0 = c1 = None
        if need_prok:
            by_m = {}
            for idx_i, u in enumerate(big):
                for j in range(nd.mk_ptr[u], nd.mk_ptr[u + 1]):
                    if nd.mk_w[j] >= 0.4:
                        by_m.setdefault(int(nd.mk_id[j]), []).append(idx_i)
            best_d = -1.0
            for lst in by_m.values():
                if len(lst) < 2:
                    continue
                for i1 in range(min(len(lst), 6)):
                    for i2 in range(i1 + 1, min(len(lst), 6)):
                        d2 = float(((X[lst[i1]] - X[lst[i2]]) ** 2).sum())
                        if d2 > best_d:
                            best_d = d2
                            c0, c1 = X[lst[i1]].copy(), X[lst[i2]].copy()
        if c0 is None:
            # Top principal direction via 12 power iterations
            v = np.ones(X.shape[1], np.float64)
            v /= np.linalg.norm(v)
            for _ in range(12):
                proj = Xc @ v
                v = (Xc.T @ (W * proj))
                nrm = np.linalg.norm(v)
                if nrm < 1e-12:
                    break
                v /= nrm
            proj = Xc @ v
            s0 = proj < 0
            s1 = ~s0
            if s0.sum() < 2 or s1.sum() < 2:
                continue
            c0 = (X[s0] * W[s0, None]).sum(0) / W[s0].sum()
            c1 = (X[s1] * W[s1, None]).sum(0) / W[s1].sum()
        # Length-weighted 2-means (15 iterations)
        lab = np.zeros(len(big), np.int8)
        for _ in range(15):
            d0 = ((X - c0[None, :]) ** 2).sum(1)
            d1 = ((X - c1[None, :]) ** 2).sum(1)
            nlab = (d1 < d0).astype(np.int8)
            if np.array_equal(nlab, lab) and _ > 0:
                break
            lab = nlab
            m0 = lab == 0
            m1 = ~m0
            if m0.sum() < 2 or m1.sum() < 2:
                break
            c0 = (X[m0] * W[m0, None]).sum(0) / W[m0].sum()
            c1 = (X[m1] * W[m1, None]).sum(0) / W[m1].sum()
        if (lab == 0).sum() < 2 or (lab == 1).sum() < 2:
            continue
        # Assign all private nodes of A to side 0 or side 1
        f_all = [nd.sp_u[nodes].astype(np.float64) * math.sqrt(2.0)]
        if nd.emb_active:
            f_all.append(nd.emb_u[nodes].astype(np.float64) * 0.65)
        f_all.append(np.log((nd.y[nodes] + 0.25) / np.maximum(nd.E[nodes], 1e-9)) * (0.12 / max(P.sys_depth, 0.05)))
        Xa = np.concatenate(f_all, axis=1)
        side = (((Xa - c1[None, :]) ** 2).sum(1) < ((Xa - c0[None, :]) ** 2).sum(1))
        u1, u2 = nodes[~side], nodes[side]
        df_m = _eval_single_merge_df(nd, P, u1, u2)
        if df_m <= P.soup_min_df:
            continue
        B = int(free.pop())
        st.z1[u2] = B
        st.z2[u2] = -1
        ns += 1
        if verbose:
            print(f"[soup] split {A} (bp={st.BP[A]/1e6:.2f}M dup={dup:.1f} euk={is_euk}) -> {A}({nd.length[u1].sum()/1e6:.2f}M)+"
                  f"{B}({nd.length[u2].sum()/1e6:.2f}M) dF_merge={df_m:+.1f}", flush=True)
    if ns and not _skip_recompute:
        recompute_stats(nd, st, P)
    if verbose:
        print(f"[soup] {ns} splits ({time.time()-t0:.2f}s)", flush=True)
    return ns



# ----------------------------------------------------------------------------------------------
# c32 diploid two-level depth move (heterozygous eukaryotes: allelic arms at 0.5 lam, homozygous stems at 1.0 lam)
# ----------------------------------------------------------------------------------------------
_PI_GRID = np.round(np.arange(0.50, 0.951, 0.01), 2)


def arm_ratio_fit(y1: np.ndarray, y2: np.ndarray, e1: np.ndarray, e2: np.ndarray, n_cap: float = 200.0):
    """Folded binomial ML of the arm major share pi over two-arm bubbles (each bubble's arm reads y1 ~ Bin(n, p(pi))
    or Bin(n, p(1 - pi)), p exposure-corrected) -> (pi_hat on a 0.01 grid, LLR(pi_hat vs 0.5) nats)."""
    n = y1 + y2
    ok = n >= 4
    if not ok.any():
        return 0.5, 0.0
    y1, n, e1, e2 = y1[ok], n[ok], e1[ok], e2[ok]
    sc = np.minimum(1.0, n_cap / n)
    k, n = y1 * sc, n * sc
    ll = np.empty(len(_PI_GRID))
    for i, pi in enumerate(_PI_GRID):
        pa = pi * e1 / (pi * e1 + (1.0 - pi) * e2)
        pb = (1.0 - pi) * e1 / ((1.0 - pi) * e1 + pi * e2)
        la = k * np.log(np.maximum(pa, 1e-12)) + (n - k) * np.log(np.maximum(1.0 - pa, 1e-12))
        lb = k * np.log(np.maximum(pb, 1e-12)) + (n - k) * np.log(np.maximum(1.0 - pb, 1e-12))
        mx = np.maximum(la, lb)
        ll[i] = float((mx + np.log(0.5 * np.exp(la - mx) + 0.5 * np.exp(lb - mx))).sum())
    j = int(np.argmax(ll))
    return float(_PI_GRID[j]), float(ll[j] - ll[0])


def fork_round(nd: NodeData, st: State, P: Params, phaser, min_score: Optional[float] = None, verbose: bool = True,
               _skip_recompute: bool = False):
    # Multi-block global strain phasing requires differential co-abundance across S >= 2 samples!
    if phaser is None or nd.S < 2:
        return 0
    t0 = time.time()
    sc_thr = P.fork_min_score if min_score is None else float(min_score)
    labs = np.where((st.CNT > 0) & (st.BP >= P.fork_min_bp) & (st.BP <= P.fork_max_bp))[0]
    labs = labs[np.argsort(-st.BP[labs], kind="stable")]
    free = list(np.where(st.CNT == 0)[0][::-1])
    nf = 0
    new_fv1, new_fv2 = [], []
    r_eff = 1.0 / (P.alpha + P.sys_depth ** 2)
    # Nodes that may be recruited as a starved sister's allele arms: private members of small free fragments only
    # (never an established polymer, e.g. an already-forked sister or another genome).
    frag_ok = ((st.z2 < 0) & (st.BP[st.z1] < P.fork_sib_frag_bp)) if P.fork_sibling else None
    for A in labs:
        if not free:
            break
        scg_pres = int((st.MK[A] > 0.3).sum())
        # Only inspect nodes privately owned by A (or shared) whose bubbles are NOT already split across polymers
        priv = np.where((st.z1 == A) & (st.z2 < 0))[0]
        if len(priv) < 2 * P.fork_min_bub:
            continue
        r = phaser.phase_split(priv, min_bubbles=P.fork_min_bub)
        mode = "both"
        if (not np.isfinite(r.score) or r.score < sc_thr or len(r.branches_B) == 0) and frag_ok is not None:
            r = phaser.phase_split(priv, min_bubbles=P.fork_min_bub, include_siblings=True,
                                   sibling_ok=frag_ok & (st.z1 != A))
            mode = "sib"
        if not np.isfinite(r.score) or r.score < sc_thr or len(r.branches_B) == 0:
            continue
        bub_per_mb = r.n_bubbles / max(st.BP[A] / 1e6, 0.2)
        if bub_per_mb < P.fork_min_bub_per_mb:
            continue
        if nd.S >= 2 and scg_pres < P.fork_min_scg_s1 and r.score < 100.0:
            continue
        lamA = np.maximum(np.asarray(r.lam_A, np.float64), 1e-4)
        lamB = np.maximum(np.asarray(r.lam_B, np.float64), 1e-4)
        if nd.S >= 2:
            # True differentially abundant sister strains shift ratio across samples;
            # single-species wild population microdiversity keeps constant lamA/lamB across samples!
            lr = np.log((lamA + 0.25) / (lamB + 0.25))
            r_shift = float(lr.max() - lr.min())
            if r_shift < P.fork_min_rshift:
                continue
        kir = 0.0
        pi_sh = 0.0
        if mode == "sib":
            # Kirchhoff stem conservation: wherever the minor strain truly shares the core, the stem depth is the SUM
            # lamA + lamB.  Near-identical sisters share most stems; divergent (~96% ANI) sisters touch the major
            # strain only at junction k-mers and share few.  So test the 2-component stem mixture
            #   d_stem ~ pi * NB2(E (lamA+lamB)) + (1-pi) * NB2(E lamA)
            # and require the shared-flow component to be significantly present (error / foreign arms: pi -> 0).
            bi = np.asarray(r.bub_idx, np.int64)
            stems = np.unique(np.concatenate([phaser.g.bub_left[bi], phaser.g.bub_right[bi]]))
            stems = stems[(st.z1[stems] == A) & (st.z2[stems] < 0)]
            if len(stems) < P.fork_min_bub:
                continue
            ev = np.zeros(len(stems))
            for i_, u in enumerate(stems):
                for s_ in range(nd.S):
                    ys, es = nd.y[u, s_], nd.E[u, s_]
                    ev[i_] += _nb2_dev(ys, es * lamA[s_], r_eff) - _nb2_dev(ys, es * (lamA[s_] + lamB[s_]), r_eff)
            lr_ = np.exp(np.clip(ev, -50.0, 50.0))   # likelihood ratio shared : A-only per stem
            pi_sh = 0.5
            for _ in range(100):
                resp = pi_sh * lr_ / (pi_sh * lr_ + 1.0 - pi_sh)
                pn = float(np.clip(resp.mean(), 1e-6, 1.0 - 1e-6))
                if abs(pn - pi_sh) < 1e-7:
                    pi_sh = pn
                    break
                pi_sh = pn
            kir = float(np.log(pi_sh * lr_ + 1.0 - pi_sh).sum())
            if kir < P.fork_min_kirch or pi_sh < P.fork_min_pi:
                if verbose:
                    print(f"[fork] skip sib {A}: stem conservation LLR {kir:+.1f} pi_shared={pi_sh:.2f} "
                          f"(need >= {P.fork_min_kirch}, >= {P.fork_min_pi})", flush=True)
                continue
        B = int(free.pop())
        brA = np.asarray(r.branches_A, np.int64)
        brB = np.asarray(r.branches_B, np.int64)
        new_fv1.append(brA)
        new_fv2.append(brB)
        isbr = np.zeros(nd.n, bool)
        isbr[brA] = True
        isbr[brB] = True
        # Identify nodes directly touching a bubble branch (true stems)
        touch_br = np.zeros(nd.n, bool)
        for u in np.concatenate([brA, brB]):
            for e in (2 * u, 2 * u + 1):
                nbrs = nd.adj_end[nd.adj_ptr[e]:nd.adj_ptr[e + 1]] >> 1
                touch_br[nbrs] = True
        # Assign private non-branch nodes of A to {A}, {B}, or shared {A,B} by exact NB2 deviance
        others = priv[~isbr[priv]]
        lamAB = lamA + lamB
        dev3 = np.zeros((len(others), 3))
        for i_, u in enumerate(others):
            for s in range(nd.S):
                ys, es = nd.y[u, s], nd.E[u, s]
                dev3[i_, 0] += _nb2_dev(ys, es * lamA[s], r_eff)
                dev3[i_, 1] += _nb2_dev(ys, es * lamB[s], r_eff)
                dev3[i_, 2] += _nb2_dev(ys, es * lamAB[s], r_eff)
        dA, dB, dAB = dev3[:, 0], dev3[:, 1], dev3[:, 2]
        dmin1 = np.minimum(dA, dB)
        # Copy-conserving core propagation (Kirchhoff): B's flow enters the core at its phased arms and must continue
        # through the shared stems.  BFS over exact GFA overlaps from the B-arm contacts through A's private non-arm
        # nodes, sharing every node whose depth does not contradict lamA + lamB (stops at A-private islands).
        ok_sh = dAB <= dmin1 + P.fork_share_tol
        loc = np.full(nd.n, -1, np.int64)
        loc[others] = np.arange(len(others))
        isB = np.zeros(nd.n, bool)
        isB[brB] = True
        shared = (touch_br[others] & (dAB <= dmin1 + 1.5)) | (dAB + 0.5 < dmin1)
        adjB = np.zeros(len(others), bool)
        for i_, u in enumerate(others):
            for e in (2 * u, 2 * u + 1):
                j0, j1 = nd.adj_ptr[e], nd.adj_ptr[e + 1]
                if np.any(isB[nd.adj_end[j0:j1][nd.adj_w[j0:j1] >= 1.0] >> 1]):
                    adjB[i_] = True
                    break
        shared |= adjB & ok_sh
        stack = [int(u) for u in others[shared & adjB]]   # every shared B-arm contact seeds the BFS
        seen = np.zeros(len(others), bool)
        while stack:
            u = stack.pop()
            i_ = loc[u]
            if seen[i_]:
                continue
            seen[i_] = True
            for e in (2 * u, 2 * u + 1):
                for j in range(nd.adj_ptr[e], nd.adj_ptr[e + 1]):
                    if nd.adj_w[j] < 1.0:
                        continue
                    v = int(nd.adj_end[j] >> 1)
                    iv = loc[v]
                    if iv >= 0 and not seen[iv] and ok_sh[iv]:
                        shared[iv] = True
                        stack.append(v)
        to_b = ~shared & (dB + 0.5 < dA)
        st.z2[others[shared]] = B
        st.z1[others[to_b]] = B
        st.z2[others[to_b]] = -1
        n_sh = int(shared.sum())
        n_to_b = int(to_b.sum())
        st.z1[brA] = A
        st.z2[brA] = -1
        st.z1[brB] = B
        st.z2[brB] = -1
        if frag_ok is not None:
            frag_ok[brA] = False
            frag_ok[brB] = False
        nf += 1
        if verbose:
            print(f"[fork] polymer {A} (bp={st.BP[A]/1e6:.2f}M scg={scg_pres}) -> {A}+{B} [{mode}]: score={r.score:.1f} "
                  f"bub={r.n_bubbles} ({bub_per_mb:.0f}/Mb) shared={n_sh} privB={n_to_b} kirch={kir:+.1f} pi={pi_sh:.2f} "
                  f"lamA={np.round(lamA,1)} lamB={np.round(lamB,1)}", flush=True)
    if nf:
        all_v1 = [st.fb_v1] + new_fv1 if st.fb_v1 is not None and len(st.fb_v1) else new_fv1
        all_v2 = [st.fb_v2] + new_fv2 if st.fb_v2 is not None and len(st.fb_v2) else new_fv2
        st.fb_v1 = np.concatenate(all_v1).astype(np.int64)
        st.fb_v2 = np.concatenate(all_v2).astype(np.int64)
        _rebuild_fork_bubbles(st, nd.n)
        if not _skip_recompute:
            recompute_stats(nd, st, P)
    if verbose:
        print(f"[fork] {nf} forks ({time.time()-t0:.2f}s)", flush=True)
    return nf


# ----------------------------------------------------------------------------------------------
# Driver
# ----------------------------------------------------------------------------------------------
def run_fine(nd: NodeData, st: State, P: Params, sweeps: int, allow_pairs: bool, eta: float, rng, verbose=False):
    sys2 = P.sys_depth ** 2
    free_ids = np.where(st.CNT == 0)[0].astype(np.int64)
    free_ids = np.concatenate([free_ids, np.zeros(nd.n, np.int64)])
    nfree = np.array([int((st.CNT == 0).sum())], np.int64)
    has_edge = nd.adj_ptr[2::2] > nd.adj_ptr[:-2:2]
    tot = 0
    z_prev = None
    for sw in range(sweeps):
        t0 = time.time()
        # Bit-exact singleton skip: isolated nodes (deg==0) in size-1 polymers have zero candidate moves
        act = np.flatnonzero(has_edge | (st.CNT[st.z1] > 1) | (st.z2 >= 0))
        if z_prev is not None:
            moved = np.flatnonzero((st.z1 != z_prev[0]) | (st.z2 != z_prev[1]))
            ends = np.concatenate([2 * moved, 2 * moved + 1])
            lo, hi = nd.adj_ptr[ends], nd.adj_ptr[ends + 1]
            cnt = hi - lo
            nbr = nd.adj_end[np.repeat(lo, cnt) + np.arange(int(cnt.sum())) - np.repeat(np.cumsum(cnt) - cnt, cnt)] >> 1
            work = np.zeros(nd.n, bool)
            work[moved] = True
            work[nbr] = True
            act = act[work[act]]
        if P.fast_local_move:
            z_prev = (st.z1.copy(), st.z2.copy())
        order = rng.permutation(act).astype(np.int64)
        nchg, dF = fine_sweep(order, st.z1, st.z2, nd.y, nd.E, nd.pen_new_d,
                              nd.tnf, nd.tnf_n, nd.sp_u, nd.pglob, nd.length, nd.is_branched,
                              nd.mk_ptr, nd.mk_id, nd.mk_w, nd.mk_is_bac, nd.mk_is_ar,
                              nd.adj_ptr, nd.adj_end, nd.adj_w,
                              nd.emb_active, nd.emb_u, nd.emb_w, nd.emb_c0, P.emb_c1, nd.emb_between,
                              P.emb_floor, P.emb_k, P.h_iso_cap,
                              st.SY, st.SE, st.SC, st.SN, st.SPg, st.SZ, st.SW, st.Zh,
                              st.NS, st.MK, st.CNT, st.BP, st.beta, st.SHR,
                              free_ids, nfree, P.alpha, sys2, P.tnf_a0, nd.h_c0, nd.h_c1, P.h_liso,
                              P.h_floor, P.h_between, P.h_k, P.h_island_cap,
                              P.gamma1, P.gamma, P.scg_slack, P.kappa, P.c2_pen, P.pair_pen, P.pair_through_tol,
                              P.beta0, P.beta1, P.beta_max,
                              nd.kfrac, P.max_cand, allow_pairs, st.fb_ptr, st.fb_nb, eta, sister_keys(st))
        st.beta = cluster_beta(nd, st, P)
        tot += nchg
        if verbose:
            print(f"[fine] sweep {sw} changes={nchg} dF={dF:.1f} active={(st.CNT>0).sum()} ({time.time()-t0:.2f}s)",
                  flush=True)
        if nchg < max(10, nd.n // 2000):
            break
    return tot


def run_levels(nd, st, P, rng, levels, verbose, t0, first_level=0, eta=0.0):
    for lev in range(first_level, first_level + levels):
        nf = run_fine(nd, st, P, P.sweeps, allow_pairs=(lev >= 1), eta=eta, rng=rng, verbose=verbose)
        recompute_stats(nd, st, P)
        nm_tot = 0
        for _ in range(10):
            nm, _ = merge_round(nd, st, P, use_knn=(lev >= P.knn_start_level), verbose=verbose)
            nm_tot += nm
            if nm == 0:
                break
        if verbose:
            big = (st.BP >= P.min_bin_bp).sum()
            print(f"[level {lev}] fine_changes={nf} merges={nm_tot} active={(st.CNT>0).sum()} bins>={P.min_bin_bp}={big} "
                  f"({time.time()-t0:.1f}s)", flush=True)
        if nf == 0 and nm_tot == 0 and lev >= P.knn_start_level:
            break


def _final_completion(nd: NodeData, st: State, P: Params, verbose: bool = True):
    """c6: up to cmp_rounds completion rounds (stop at the first round without a merge), then one copy-c pass."""
    if P.cmp_rounds <= 0:
        return
    n_c = 0
    for _ in range(P.cmp_rounds):
        nc, _ = completion_round(nd, st, P, verbose=verbose)
        n_c += nc
        if nc == 0:
            break
    nd.calib["completion_merges"] = int(n_c)
    n_cc = 0
    if P.collapsed_core_flow:
        for _ in range(P.cmp_rounds):
            ncc, _ = collapsed_core_round(nd, st, P, verbose=verbose)
            n_cc += ncc
            if ncc == 0:
                break
    nd.calib["collapsed_core_merges"] = int(n_cc)
    nd.calib["copy_absorbed"] = int(copy_absorb_round(nd, st, P, verbose=verbose))


def _final_bridge_vcycle(nd: NodeData, st: State, P: Params, verbose: bool = True):
    """c4: final coarse V-cycle with the walk-layer topology (sub-k overlap bridges): recovered junctions close
    polymer open ends; only graph-connected polymer merges with dF < 0 are taken (no node moves)."""
    if nd.adj_final is None:
        return
    main_adj = (nd.adj_ptr, nd.adj_end, nd.adj_w)
    nd.adj_ptr, nd.adj_end, nd.adj_w = nd.adj_final
    n_fm = 0
    # c28 collision veto: every merge of the V-cycle is measured against the sources it started from
    veto = (P.bridge_merge_dup_veto, merge_dup_veto_base(nd, st)) if np.isfinite(P.bridge_merge_dup_veto) else None
    nd.calib["bridge_merge_vetoed"] = 0
    try:
        for _ in range(5):
            nm, _ = merge_round(nd, st, P, use_knn=False, verbose=verbose, veto=veto)
            n_fm += nm
            if nm == 0:
                break
    finally:
        nd.adj_ptr, nd.adj_end, nd.adj_w = main_adj
    nd.calib["bridge_final_merges"] = int(n_fm)


def _rust_run_fine(rs: _rb.RustSolver, nd: NodeData, P: Params, sweeps: int, allow_pairs: bool, eta: float,
                   rng, verbose: bool = False):
    free_ids, nfree = rs.init_free_ids()
    tot = 0
    has_snap = False
    for sw in range(sweeps):
        t0 = time.time()
        act = rs.active_fine_nodes_flm() if has_snap else rs.active_fine_nodes()
        if P.fast_local_move:
            rs.snapshot_z()
            has_snap = True
        order = rng.permutation(act).astype(np.int64)
        nchg, dF = rs.fine_sweep(order, free_ids, nfree, allow_pairs, eta)
        tot += nchg
        if verbose:
            n_act, _ = rs.active_count(P.min_bin_bp)
            print(f"[fine] sweep {sw} changes={nchg} dF={dF:.1f} active={n_act} ({time.time()-t0:.2f}s)", flush=True)
        if nchg < max(10, nd.n // 2000):
            break
    return tot


def _rust_run_levels(rs: _rb.RustSolver, nd: NodeData, P: Params, rng, levels: int, verbose: bool, t0: float,
                     first_level: int = 0, eta: float = 0.0):
    for lev in range(first_level, first_level + levels):
        nf = _rust_run_fine(rs, nd, P, P.sweeps, allow_pairs=(lev >= 1), eta=eta, rng=rng, verbose=verbose)
        rs.recompute_stats()
        nm_tot = 0
        for _ in range(10):
            tm = time.time()
            nm, dF, nc, nknn = rs.merge_round(use_knn=(lev >= P.knn_start_level))
            if verbose and nc > 0:
                print(f"[merge] cands={nc} (knn+{nknn}) merged={nm} dF={dF:.1f} ({time.time()-tm:.2f}s)", flush=True)
            nm_tot += nm
            if nm == 0:
                break
        if verbose:
            n_act, big = rs.active_count(P.min_bin_bp)
            print(f"[level {lev}] fine_changes={nf} merges={nm_tot} active={n_act} bins>={P.min_bin_bp}={big} "
                  f"({time.time()-t0:.1f}s)", flush=True)
        if nf == 0 and nm_tot == 0 and lev >= P.knn_start_level:
            break


def _rust_final_completion(rs: _rb.RustSolver, nd: NodeData, st: State, P: Params, verbose: bool = True):
    if P.cmp_rounds <= 0:
        return
    n_c = 0
    for _ in range(P.cmp_rounds):
        tc = time.time()
        nc, dF, n_cands, n_g = rs.completion_round()
        if verbose and n_cands > 0:
            print(f"[complete] cands={n_cands} guarded={n_g} merged={nc} dF={dF:.1f} ({time.time()-tc:.2f}s)",
                  flush=True)
        n_c += nc
        if nc == 0:
            break
    nd.calib["completion_merges"] = int(n_c)
    n_cc = 0
    if P.collapsed_core_flow and nd.bub_left is not None and len(nd.bub_v1) > 0:
        rs.copy_summary_to(st)
        # Fast exact pre-check (0-bit identical to collapsed_core_round lines 2368-2413) to avoid
        # Python recompute_stats + Numba JIT when no polymer has >= cc_min_bub 2-state bubbles!
        _bv1, _bv2, _bl, _br = nd.bub_v1, nd.bub_v2, nd.bub_left, nd.bub_right
        _zv1 = np.where(st.z2[_bv1] < 0, st.z1[_bv1], -1)
        _zv2 = np.where(st.z2[_bv2] < 0, st.z1[_bv2], -1)
        _same = (_zv1 >= 0) & (_zv1 == _zv2)
        _has_cc = False
        if _same.any():
            _ib = np.flatnonzero(_same)
            _zg = _zv1[_ib]; _v1 = _bv1[_ib]; _v2 = _bv2[_ib]; _l = _bl[_ib]; _r = _br[_ib]
            _hl = (_l >= 0) & (st.z1[np.maximum(_l, 0)] == _zg) & (st.z2[np.maximum(_l, 0)] < 0) & (_l != _v1) & (_l != _v2)
            _hr = (_r >= 0) & (st.z1[np.maximum(_r, 0)] == _zg) & (st.z2[np.maximum(_r, 0)] < 0) & (_r != _v1) & (_r != _v2)
            _ok = _hl | _hr
            if _ok.any():
                _nb_ok = np.bincount(_zg[_ok], minlength=st.G)
                _has_cc = bool((_nb_ok >= P.cc_min_bub).any())
        if _has_cc:
            use_fast_cc = _fast_cc_enabled(rs, nd)
            if use_fast_cc:
                _recompute_cc_depth_aux(nd, st, P)
            else:
                recompute_stats(nd, st, P)
            fast_fell_back: list = []      # this call only; a stale nd.calib["fast_cc_error"] must not count
            for _cc_i in range(P.cmp_rounds):
                ncc, _ = collapsed_core_round(nd, st, P, verbose=verbose, rs=rs, fast_terms=use_fast_cc,
                                              fast_fallback=fast_fell_back)
                if use_fast_cc and fast_fell_back:
                    use_fast_cc = False     # that round ran (and refreshed st) on the exact path
                n_cc += ncc
                if ncc == 0:
                    break
                rs.sync_z_from_py(st.z1, st.z2, recompute=True)
                if use_fast_cc and (_cc_i + 1) < P.cmp_rounds:
                    rs.copy_summary_to(st)
                    _recompute_cc_depth_aux(nd, st, P)
    nd.calib["collapsed_core_merges"] = int(n_cc)
    ta = time.time()
    nk = rs.copy_absorb_round()
    if verbose:
        print(f"[copyc] absorbed={nk} ({time.time()-ta:.2f}s)", flush=True)
    nd.calib["copy_absorbed"] = int(nk)


def _rust_final_bridge_vcycle(rs: _rb.RustSolver, nd: NodeData, P: Params, verbose: bool = True):
    if nd.adj_final is None:
        return
    rs.use_adj_final(True)
    n_fm = 0
    veto_on = bool(np.isfinite(P.bridge_merge_dup_veto))
    if veto_on:
        rs.set_merge_dup_veto(P.bridge_merge_dup_veto)
    try:
        for _ in range(5):
            tm = time.time()
            nm, dF, nc, nknn = rs.merge_round(use_knn=False)
            if verbose and nc > 0:
                print(f"[merge] cands={nc} (knn+{nknn}) merged={nm} dF={dF:.1f} ({time.time()-tm:.2f}s)", flush=True)
            n_fm += nm
            if nm == 0:
                break
    finally:
        nd.calib["bridge_merge_vetoed"] = rs.merge_veto_count() if veto_on else 0
        if veto_on:
            rs.set_merge_dup_veto(float("inf"))
        rs.use_adj_final(False)
    nd.calib["bridge_final_merges"] = int(n_fm)


def solve(nd: NodeData, P: Params, phaser=None, verbose: bool = True, backend: Optional[str] = None) -> State:
    if P.bucket_solver and (nd.S == 1 or not P.bucket_s1_only):
        from .bucket_solver import solve_bucket
        return solve_bucket(nd, P, phaser=phaser, verbose=verbose, backend=backend)
    t0 = time.time()
    rng = np.random.default_rng(P.seed)
    G = nd.n + 1024
    st = State(z1=np.arange(nd.n, dtype=np.int64), z2=np.full(nd.n, -1, np.int64), G=G)
    _rebuild_fork_bubbles(st, nd.n)
    if _rb.use_rust(backend):
        with _rb.RustSolver(nd, P) as rs:
            _rust_run_levels(rs, nd, P, rng, P.levels, verbose, t0, first_level=0, eta=0.0)
            synced = False
            if phaser is not None and nd.S >= 2 and P.fork_rounds > 0:
                for fr in range(P.fork_rounds):
                    rs.copy_summary_to(st)
                    synced = True
                    sc_min = P.fork_min_score if fr == 0 else P.fork_min_score_r2
                    if fork_round(nd, st, P, phaser, min_score=sc_min, verbose=verbose, _skip_recompute=True) == 0:
                        break
                    rs.set_fork_bubbles(st.fb_v1, st.fb_v2)
                    rs.sync_z_from_py(st.z1, st.z2, recompute=True)
                    synced = False
                    _rust_run_levels(rs, nd, P, rng, 3, verbose, t0, first_level=P.levels, eta=P.eta_fork)
            eta_post = P.eta_fork if len(st.fb_v1) else 0.0
            for _ in range(P.soup_rounds):
                if not synced:
                    rs.copy_summary_to(st)
                    synced = True
                if split_soup_round(nd, st, P, verbose=verbose, _skip_recompute=True) == 0:
                    break
                rs.sync_z_from_py(st.z1, st.z2, recompute=True)
                synced = False
                _rust_run_levels(rs, nd, P, rng, 2, verbose, t0, first_level=P.levels, eta=eta_post)
            _rust_run_fine(rs, nd, P, 2, allow_pairs=True, eta=eta_post, rng=rng, verbose=verbose)
            rs.recompute_stats()
            for _ in range(10):
                tm = time.time()
                nm, dF, nc, nknn = rs.merge_round(use_knn=True)
                if verbose and nc > 0:
                    print(f"[merge] cands={nc} (knn+{nknn}) merged={nm} dF={dF:.1f} ({time.time()-tm:.2f}s)", flush=True)
                if nm == 0:
                    break
            _rust_final_completion(rs, nd, st, P, verbose)
            _rust_final_bridge_vcycle(rs, nd, P, verbose)
            rs.copy_summary_to(st)
            st.beta = cluster_beta(nd, st, P)
        return st

    recompute_stats(nd, st, P)
    run_levels(nd, st, P, rng, P.levels, verbose, t0, first_level=0, eta=0.0)
    for fr in range(P.fork_rounds):
        sc_min = P.fork_min_score if fr == 0 else P.fork_min_score_r2
        if fork_round(nd, st, P, phaser, min_score=sc_min, verbose=verbose) == 0:
            break
        run_levels(nd, st, P, rng, 3, verbose, t0, first_level=P.levels, eta=P.eta_fork)
    eta_post = P.eta_fork if len(st.fb_v1) else 0.0
    for _ in range(P.soup_rounds):
        if split_soup_round(nd, st, P, verbose=verbose) == 0:
            break
        run_levels(nd, st, P, rng, 2, verbose, t0, first_level=P.levels, eta=eta_post)
    run_fine(nd, st, P, 2, allow_pairs=True, eta=eta_post, rng=rng, verbose=verbose)
    recompute_stats(nd, st, P)
    for _ in range(10):
        nm, _ = merge_round(nd, st, P, use_knn=True, verbose=verbose)
        if nm == 0:
            break
    # end of the solve: c6 polymer completion (mixture-likelihood re-merge + copy-c absorption) on the GFA/PE
    # topology, then c4's final coarse V-cycle on the walk-layer topology (sub-k overlap bridges)
    _final_completion(nd, st, P, verbose)
    _final_bridge_vcycle(nd, st, P, verbose)
    return st
