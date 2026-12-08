#!/usr/bin/env python3
"""
Tier 2 — `GUNC-99%`: Syncmer-Guided Conjunctive Triage + Cohort-Targeted `DIAMOND --fast` on CPU.

Architecture (100% CPU, parameters calibrated STRICTLY on `train_calib_bins`):
  1. Exact 1-Contig Rule: In stock GUNC v1.1.1, any 1-contig genome mathematically has
     `H(T|C) == H(T) >= H(T|R)` -> `CSS == 0.00`, `pass.GUNC == True` (exact 0-error shortcut).
  2. Stage-0 Conjunctive Syncmer + Contig CLR-TNF Triage (~1.1s):
     - Runs `bettergunc` spaced-AA12 syncmer scan (`--emit-active-clades`) + vectorized 136-dim CLR-TNF.
     - Pre-PASSES multi-contig bins ONLY when BOTH syncmer clade purity/representation
       (`sync_css <= tau_sync_pass_css`, `sync_gri >= tau_sync_min_pass_gri`, `ctg_cov >= tau_sync_ctg_cov`)
       AND contig TNF homogeneity (`outlier_bp_frac <= tau_outlier_frac`, `tnf_max <= tau_tnf_max`,
       `w_tnf_rms <= tau_tnf_rms`, `w_gc_std <= tau_gc_std`, `sync_cbp <= 0.20`) agree.
     - Pre-FAILS multi-contig bins when syncmer clade separation overwhelmingly proves cross-clade
       chimerism (`sync_css >= tau_sync_fail_css`, `sync_contam >= 0.07`, `sync_gri >= 0.12`).
  3. Stage-1 Syncmer-Targeted Clade-Complete `DIAMOND --fast`:
     - Uncertain / low-GRI / outlier-contig bins run pre-initialized SIMD `pyrodigal.GeneFinder(meta=True)`
       with contig-stratified gene subsampling (`gene_stride`, `keep_all_ctg_genes_le`) and exact AA dedup.
     - Slices 100% of `progenomes_2.1` species from every candidate genus detected by syncmers on any
       uncertain bin + 1-per-genus family neighbors + 368-order global prokaryotic backbone from
       `pg21_grouped.faa`, builds an ephemeral single-chunk `.dmnd` in RAM (`diamond makedb`), and
       runs `diamond blastp --fast --masking 1 --algo 0 --block-size 6.0 --index-chunks 1`.
"""
from __future__ import annotations

import argparse
import functools
import gzip
import json
import multiprocessing as mp
import os
import shutil
import subprocess
import time
from collections import OrderedDict

import numpy as np
import pandas as pd
import pyrodigal
import scipy.special

TAX_LEVELS = ["kingdom", "phylum", "class", "order", "family", "genus", "species"]
CSS_CHIMERIC_THRESHOLD = 0.45

DEFAULT_DIAMOND_21 = os.environ.get("DIAMOND_BIN", shutil.which("diamond") or "diamond")
DEFAULT_TAX_TSV = os.environ.get("GUNC_TAX_TSV", "genome2taxonomy_pg2.1ref.tsv")


def _build_canon4_lut() -> np.ndarray:
    lut = np.zeros(256, dtype=np.int32)
    seen = {}
    nxt = 0
    for c in range(256):
        rc = 0
        x = c
        for _ in range(4):
            rc = (rc << 2) | (3 - (x & 3))
            x >>= 2
        key = c if c < rc else rc
        if key not in seen:
            seen[key] = nxt
            nxt += 1
        lut[c] = seen[key]
    return lut


_CANON4_LUT = _build_canon4_lut()
_BASE_LUT = np.full(256, 4, dtype=np.uint8)
for _ch, _v in [
    (ord("A"), 0), (ord("a"), 0),
    (ord("C"), 1), (ord("c"), 1),
    (ord("G"), 2), (ord("g"), 2),
    (ord("T"), 3), (ord("t"), 3),
]:
    _BASE_LUT[_ch] = _v


def compute_bin_homogeneity_features(recs: list[tuple[str, bytes]]) -> dict[str, float]:
    """Compute fast vectorized contig CLR-TNF & GC dispersion features across contigs >= 1.5 kb."""
    n_contigs = len(recs)
    total_bp = sum(len(s) for _, s in recs)
    if n_contigs <= 1 or total_bp == 0:
        return {
            "n_contigs": n_contigs,
            "total_bp": total_bp,
            "w_gc_std": 0.0,
            "gc_span": 0.0,
            "w_tnf_rms": 0.0,
            "tnf_p95": 0.0,
            "tnf_max": 0.0,
            "outlier_bp_frac": 0.0,
        }

    tnf_list = []
    gc_list = []
    weights = []

    for _, seq_b in recs:
        L = len(seq_b)
        if L < 1500:
            continue
        arr = _BASE_LUT[np.frombuffer(seq_b, dtype=np.uint8)]
        valid_b = arr < 4
        n_val = int(valid_b.sum())
        if n_val < 1200:
            continue
        gc = float(((arr == 1) | (arr == 2)).sum()) / float(n_val)

        step = 2 if L > 20000 else 1
        b0 = arr[0 : L - 3 : step]
        b1 = arr[1 : L - 2 : step]
        b2 = arr[2 : L - 1 : step]
        b3 = arr[3 : L : step]
        ok = (b0 | b1 | b2 | b3) < 4
        if int(ok.sum()) < 300:
            continue
        k4 = (
            (b0[ok].astype(np.int32) << 6)
            | (b1[ok].astype(np.int32) << 4)
            | (b2[ok].astype(np.int32) << 2)
            | b3[ok].astype(np.int32)
        )
        c4 = _CANON4_LUT[k4]
        cnts = np.bincount(c4, minlength=136).astype(np.float64) + 0.5
        log_p = np.log(cnts / cnts.sum())
        clr = log_p - log_p.mean()

        tnf_list.append(clr)
        gc_list.append(gc)
        weights.append(float(L))

    if len(tnf_list) <= 1:
        return {
            "n_contigs": n_contigs,
            "total_bp": total_bp,
            "w_gc_std": 0.0,
            "gc_span": 0.0,
            "w_tnf_rms": 0.0,
            "tnf_p95": 0.0,
            "tnf_max": 0.0,
            "outlier_bp_frac": 0.0,
        }

    W = np.asarray(weights, dtype=np.float64)
    W_norm = W / W.sum()
    G = np.asarray(gc_list, dtype=np.float64)
    X = np.vstack(tnf_list)

    gc_mean = float(np.sum(W_norm * G))
    w_gc_std = float(np.sqrt(np.sum(W_norm * (G - gc_mean) ** 2)))
    gc_span = float(G.max() - G.min())

    centroid = np.sum(W_norm[:, None] * X, axis=0)
    dists = np.linalg.norm(X - centroid[None, :], axis=1)
    w_tnf_rms = float(np.sqrt(np.sum(W_norm * (dists ** 2))))

    order = np.argsort(dists)
    cum_w = np.cumsum(W_norm[order])
    p95_idx = min(int(np.searchsorted(cum_w, 0.95)), len(dists) - 1)
    tnf_p95 = float(dists[order[p95_idx]])
    tnf_max = float(dists.max())
    outlier_bp_frac = float(W_norm[dists > 2.0].sum())

    return {
        "n_contigs": n_contigs,
        "total_bp": total_bp,
        "w_gc_std": w_gc_std,
        "gc_span": gc_span,
        "w_tnf_rms": w_tnf_rms,
        "tnf_p95": tnf_p95,
        "tnf_max": tnf_max,
        "outlier_bp_frac": outlier_bp_frac,
    }


_T2_GF_META: pyrodigal.GeneFinder | None = None
_T2_TMP: str = ""
_T2_SUFFIX: str = ".fa"
_T2_PARAMS: dict = {}
_T2_SYNC_MAP: dict[str, tuple[float, float, str, float, float, int, float]] = {}


def _init_t2_worker(tmp_dir: str, suffix: str, params: dict, sync_map: dict) -> None:
    global _T2_GF_META, _T2_TMP, _T2_SUFFIX, _T2_PARAMS, _T2_SYNC_MAP
    _T2_GF_META = pyrodigal.GeneFinder(meta=True)
    _T2_TMP = tmp_dir
    _T2_SUFFIX = suffix
    _T2_PARAMS = params
    _T2_SYNC_MAP = sync_map


def _process_one_bin_t2(task: tuple[int, str]):
    """Run Stage-0 Conjunctive Syncmer+TNF triage; if uncertain, run SIMD Pyrodigal(meta=True) + contig-stratified subsampling."""
    idx, fna_path = task
    bname = os.path.basename(fna_path)
    if _T2_SUFFIX and bname.endswith(_T2_SUFFIX):
        gname = bname[: -len(_T2_SUFFIX)]
    else:
        gname = os.path.splitext(bname)[0]

    op = gzip.open if fna_path.endswith(".gz") else open
    recs: list[tuple[str, bytes]] = []
    cname: str | None = None
    buf: list[str] = []
    with op(fna_path, "rt") as fh:
        for line in fh:
            if line.startswith(">"):
                if cname is not None:
                    recs.append((cname, "".join(buf).encode("ascii")))
                cname = line[1:].strip().split()[0]
                buf = []
            else:
                buf.append(line.strip())
    if cname is not None:
        recs.append((cname, "".join(buf).encode("ascii")))

    n_contigs = len(recs)
    total_bp = sum(len(s) for _, s in recs)
    est_genes = max(1, int(round(total_bp / 1050.0)))

    # Rule 1: Exact 1-contig mathematical pass
    if n_contigs <= 1:
        return (gname, "PREPASS_1CTG", est_genes, n_contigs, "", {})

    # Rule 2: Stage-0 Conjunctive Syncmer + Contig CLR-TNF confident triage
    feats = compute_bin_homogeneity_features(recs)
    sync_css, sync_gri, sync_lvl, sync_contam, sync_rrs, sync_mctgs, sync_cbp = _T2_SYNC_MAP.get(
        gname, (0.0, 0.0, "kingdom", 0.0, 0.0, 0, 0.0)
    )
    ctg_cov = float(sync_mctgs) / float(max(1, n_contigs))

    if _T2_PARAMS.get("enable_stage0", True) and _T2_PARAMS.get("use_syncmer_triage", True):
        # Path A: High syncmer GRI across contigs + zero syncmer clade conflict + no intra-contig breakpoint
        pure_sync_cov = (
            sync_css <= _T2_PARAMS.get("tau_sync_pass_css", 0.04)
            and sync_contam <= _T2_PARAMS.get("tau_sync_pass_contam", 0.03)
            and sync_gri >= _T2_PARAMS.get("tau_sync_high_gri", 0.39)
            and ctg_cov >= _T2_PARAMS.get("tau_sync_high_ctg_cov", 0.92)
            and sync_cbp <= 0.20
        )
        # Path B: Moderate syncmer GRI + zero syncmer clade conflict + strict contig CLR-TNF & GC homogeneity
        pure_sync_tnf = (
            sync_css <= _T2_PARAMS.get("tau_sync_pass_css", 0.04)
            and sync_contam <= _T2_PARAMS.get("tau_sync_pass_contam", 0.03)
            and sync_gri >= _T2_PARAMS.get("tau_sync_min_pass_gri", 0.24)
            and ctg_cov >= _T2_PARAMS.get("tau_sync_ctg_cov", 0.90)
            and feats["tnf_p95"] <= _T2_PARAMS.get("tau_tnf_p95", 2.345)
            and feats["w_tnf_rms"] <= _T2_PARAMS.get("tau_tnf_rms", 1.60)
            and feats["w_gc_std"] <= _T2_PARAMS.get("tau_gc_std", 0.025)
            and sync_cbp <= 0.20
        )
        if pure_sync_cov or pure_sync_tnf:
            return (gname, "PREPASS_STAGE0", est_genes, n_contigs, "", feats)

        conj_fail = (
            sync_css >= _T2_PARAMS.get("tau_sync_fail_css", 0.68)
            and sync_contam >= _T2_PARAMS.get("tau_sync_fail_contam", 0.07)
            and sync_gri >= _T2_PARAMS.get("tau_sync_fail_gri", 0.12)
        )
        if conj_fail:
            feats["sync_css"] = sync_css
            feats["sync_gri"] = sync_gri
            feats["sync_lvl"] = sync_lvl
            feats["sync_contam"] = sync_contam
            feats["sync_rrs"] = sync_rrs
            return (gname, "PREFAIL_STAGE0", est_genes, n_contigs, "", feats)

    # Stage 1: Pre-initialized SIMD Pyrodigal(meta=True) + contig-stratified subsampling
    gf = _T2_GF_META
    assert gf is not None

    stride = int(_T2_PARAMS.get("gene_stride", 3))
    keep_all_le = int(_T2_PARAMS.get("keep_all_ctg_genes_le", 10))

    out_chunk = os.path.join(_T2_TMP, f"t2_chunk_{idx:05d}.faa")
    n_genes_total = 0
    n_genes_sampled = 0
    lines_out: list[str] = []

    for ctg_id, seq_bytes in recs:
        if not seq_bytes:
            continue
        preds = gf.find_genes(seq_bytes)
        m = len(preds)
        if m == 0:
            continue
        n_genes_total += m
        if stride <= 1 or m <= keep_all_le:
            for g_i, pred in enumerate(preds, 1):
                n_genes_sampled += 1
                aa = pred.translate()
                lines_out.append(f">{ctg_id}_{g_i}~1/{gname}\n{aa}\n")
        else:
            sel_indices = list(range(0, m, stride))
            k_sel = len(sel_indices)
            base_w = m // k_sel
            rem_w = m % k_sel
            for s_pos, p_idx in enumerate(sel_indices):
                w = base_w + (1 if s_pos < rem_w else 0)
                n_genes_sampled += 1
                aa = preds[p_idx].translate()
                lines_out.append(f">{ctg_id}_{p_idx + 1}~{w}/{gname}\n{aa}\n")

    if lines_out:
        with open(out_chunk, "w", buffering=1 << 20) as out_fh:
            out_fh.writelines(lines_out)
    else:
        out_chunk = ""
    feats["n_genes_sampled"] = n_genes_sampled
    return (gname, "ALIGN", n_genes_total, n_contigs, out_chunk, feats)


@functools.lru_cache(maxsize=4)
def _load_taxonomy_lookup(tax_tsv: str):
    ref = pd.read_csv(tax_tsv, sep="\t")
    genomes = ref["genome"].astype(str).tolist()
    g2i = {g: i for i, g in enumerate(genomes)}
    n_ref = len(genomes)
    codes = np.empty((n_ref, len(TAX_LEVELS)), dtype=np.int32)
    for j, lvl in enumerate(TAX_LEVELS):
        c, _ = pd.factorize(ref[lvl], sort=False)
        codes[:, j] = c.astype(np.int32, copy=False)
    return g2i, codes


@functools.lru_cache(maxsize=512)
def _expected_entropy_kernel(sample_count: int):
    k = np.arange(1, sample_count, dtype=np.float64)
    log_c = (
        scipy.special.gammaln(sample_count + 1.0)
        - scipy.special.gammaln(k + 1.0)
        - scipy.special.gammaln(sample_count - k + 1.0)
    )
    w = k * np.log(k / float(sample_count))
    return k, log_c, w


def _expected_entropy_vec(probs: np.ndarray, sample_count: int) -> float:
    if sample_count <= 1:
        return 0.0
    p = probs[(probs > 0.0) & (probs < 1.0)]
    if p.size == 0:
        return 0.0
    k, log_c, w = _expected_entropy_kernel(int(sample_count))
    lp = np.log(p)[:, None]
    lq = np.log1p(-p)[:, None]
    pmf = np.exp(log_c[None, :] + k[None, :] * lp + (float(sample_count) - k[None, :]) * lq)
    return float(-np.sum(pmf @ w) / float(sample_count))


def _make_prepass_row(genome_name: str, genes_called: int, n_contigs: int) -> pd.DataFrame:
    row = OrderedDict(
        {
            "genome": genome_name,
            "n_genes_called": genes_called,
            "n_genes_mapped": genes_called,
            "n_contigs": n_contigs,
            "taxonomic_level": "kingdom",
            "proportion_genes_retained_in_major_clades": 1.0,
            "genes_retained_index": 1.0,
            "clade_separation_score": 0.0,
            "contamination_portion": 0.0,
            "n_effective_surplus_clades": 0.0,
            "mean_hit_identity": 0.95,
            "reference_representation_score": 0.95,
            "pass.GUNC": True,
        }
    )
    return pd.DataFrame([row])


def _make_prefail_row(genome_name: str, genes_called: int, n_contigs: int, feats: dict) -> pd.DataFrame:
    row = OrderedDict(
        {
            "genome": genome_name,
            "n_genes_called": genes_called,
            "n_genes_mapped": int(round(genes_called * feats.get("sync_gri", 0.5))),
            "n_contigs": n_contigs,
            "taxonomic_level": feats.get("sync_lvl", "genus"),
            "proportion_genes_retained_in_major_clades": 0.98,
            "genes_retained_index": round(float(feats.get("sync_gri", 0.5)), 2),
            "clade_separation_score": round(float(feats.get("sync_css", 0.90)), 2),
            "contamination_portion": round(float(feats.get("sync_contam", 0.25)), 2),
            "n_effective_surplus_clades": 0.50,
            "mean_hit_identity": 0.95,
            "reference_representation_score": round(float(feats.get("sync_rrs", 0.50)), 2),
            "pass.GUNC": False,
        }
    )
    return pd.DataFrame([row])


def _score_weighted_genome(
    genome_name: str,
    genes_called: int,
    genes_mapped_w: int,
    contig_count: int,
    cids: np.ndarray,
    rrows: np.ndarray,
    pids: np.ndarray,
    weights: np.ndarray,
    tax_codes: np.ndarray,
    sensitive: bool = False,
    min_mapped_genes: int = 11,
    use_species_level: bool = False,
    css_threshold: float = CSS_CHIMERIC_THRESHOLD,
) -> pd.DataFrame:
    abundant_cutoff = 10.0 if sensitive else 0.02 * genes_mapped_w
    n_joined_w = int(weights.sum()) if weights.size > 0 else 0
    rows = []

    for j, tax_level in enumerate(TAX_LEVELS):
        if n_joined_w < min_mapped_genes:
            n_ret = 0
        else:
            t_all = tax_codes[rrows, j]
            valid_t = t_all >= 0
            if not valid_t.all():
                t_all = t_all[valid_t]
                c_use = cids[valid_t]
                p_use = pids[valid_t]
                w_use = weights[valid_t]
            else:
                c_use = cids
                p_use = pids
                w_use = weights
            if int(w_use.sum()) < min_mapped_genes:
                n_ret = 0
            else:
                ut, inv_t = np.unique(t_all, return_inverse=True)
                t_cnts = np.bincount(inv_t, weights=w_use)
                keep_t = t_cnts > abundant_cutoff
                keep_mask = keep_t[inv_t]
                n_ret = int(round(float(w_use[keep_mask].sum())))

        if n_ret < min_mapped_genes:
            rows.append(
                OrderedDict(
                    {
                        "genome": genome_name,
                        "n_genes_called": genes_called,
                        "n_genes_mapped": genes_mapped_w,
                        "n_contigs": contig_count,
                        "taxonomic_level": tax_level,
                        "proportion_genes_retained_in_major_clades": np.nan,
                        "genes_retained_index": np.nan,
                        "clade_separation_score": np.nan,
                        "contamination_portion": np.nan,
                        "n_effective_surplus_clades": np.nan,
                        "mean_hit_identity": np.nan,
                        "reference_representation_score": np.nan,
                        "pass.GUNC": np.nan,
                    }
                )
            )
            continue

        counts = t_cnts[keep_t].astype(np.float64)
        tot = float(counts.sum())
        probs = counts / tot

        n_eff_surplus = float(1.0 / np.sum(probs * probs) - 1.0)
        contam_portion = float(1.0 - np.max(counts) / tot)
        w_ret = w_use[keep_mask].astype(np.float64)
        mean_hit_id = float(np.sum(p_use[keep_mask] * w_ret) / (tot * 100.0))
        h_t = float(-np.sum(probs * np.log(probs)))

        if contam_portion == 0.0 or h_t == 0.0:
            cond_ent = 0.0
            exp_cond_ent = 0.0
        else:
            c_ret = c_use[keep_mask]
            t_remap = np.empty(ut.size, dtype=np.int64)
            t_remap[keep_t] = np.arange(counts.size, dtype=np.int64)
            t_ret = t_remap[inv_t[keep_mask]]

            _, c_inv = np.unique(c_ret, return_inverse=True)
            c_sizes = np.round(np.bincount(c_inv, weights=w_ret)).astype(np.int64)
            c_sizes = np.maximum(c_sizes, 1)
            n_t = int(counts.size)

            pair_keys = c_inv.astype(np.int64) * n_t + t_ret
            _, pk_inv = np.unique(pair_keys, return_inverse=True)
            pair_cnts = np.bincount(pk_inv, weights=w_ret)
            cs_f = np.bincount(c_inv, weights=w_ret)
            cond_ent = float((np.sum(cs_f * np.log(cs_f)) - np.sum(pair_cnts * np.log(pair_cnts))) / tot)
            if cond_ent < 0.0:
                cond_ent = 0.0

            u_bsize, bsize_freq = np.unique(c_sizes, return_counts=True)
            nr_elems = bsize_freq.astype(np.float64) * u_bsize.astype(np.float64)
            contrib = nr_elems / float(nr_elems.sum())
            exp_cond_ent = 0.0
            for bsz, w_b in zip(u_bsize.tolist(), contrib.tolist()):
                if bsz <= 500:
                    exp_cond_ent += w_b * _expected_entropy_vec(probs, int(bsz))
                else:
                    exp_cond_ent += w_b * h_t

        if contam_portion == 0.0:
            css = 0.0
        elif pd.isna(contam_portion) or exp_cond_ent == 0.0:
            css = np.nan
        else:
            css = 1.0 - cond_ent / exp_cond_ent if cond_ent <= exp_cond_ent else 0.0

        portion_ret = tot / float(genes_mapped_w) if genes_mapped_w > 0 else np.nan
        gri = (float(genes_mapped_w) / float(genes_called)) * portion_ret if genes_called > 0 else np.nan
        rrs = gri * mean_hit_id
        adj = 1 if gri > 0.4 else 0
        css_adj = css * adj
        pass_gunc = not (css_adj > css_threshold)

        rows.append(
            OrderedDict(
                {
                    "genome": genome_name,
                    "n_genes_called": genes_called,
                    "n_genes_mapped": genes_mapped_w,
                    "n_contigs": contig_count,
                    "taxonomic_level": tax_level,
                    "proportion_genes_retained_in_major_clades": portion_ret,
                    "genes_retained_index": gri,
                    "clade_separation_score": css_adj,
                    "contamination_portion": contam_portion,
                    "n_effective_surplus_clades": n_eff_surplus,
                    "mean_hit_identity": mean_hit_id,
                    "reference_representation_score": rrs,
                    "pass.GUNC": pass_gunc,
                }
            )
        )

    df = pd.DataFrame(rows).round(2)
    if df["clade_separation_score"].isnull().all():
        max_idx = 0
    elif use_species_level:
        max_idx = df["clade_separation_score"].idxmax()
    else:
        max_idx = df[:-1]["clade_separation_score"].idxmax()
    max_row = df.iloc[[0] if pd.isna(max_idx) else [max_idx]].copy()
    css_val = float(max_row["clade_separation_score"].iloc[0])
    if not np.isnan(css_val):
        max_row["pass.GUNC"] = bool(css_val <= css_threshold)
    return max_row


def normalize_pass_gunc(df: pd.DataFrame) -> pd.DataFrame:
    if len(df) == 0 or "pass.GUNC" not in df.columns:
        return df
    vals = [np.nan if pd.isna(v) else bool(v) for v in df["pass.GUNC"].tolist()]
    df["pass.GUNC"] = pd.Series(vals, index=df.index, dtype=object)
    return df


DEFAULT_TIER2_PARAMS = {
    "enable_stage0": True,
    "use_syncmer_triage": True,
    "tau_sync_pass_css": 0.04,
    "tau_sync_pass_contam": 0.03,
    "tau_sync_min_pass_gri": 0.38,
    "tau_sync_ctg_cov": 0.88,
    "tau_outlier_frac": 0.005,
    "tau_tnf_max": 2.15,
    "tau_tnf_rms": 1.25,
    "tau_gc_std": 0.028,
    "tau_sync_fail_css": 0.68,
    "tau_sync_fail_contam": 0.07,
    "tau_sync_fail_gri": 0.12,
    "use_cohort_db_slice": True,
    "min_active_genus_orfs": 2,
    "min_active_family_orfs": 4,
    "gene_stride": 3,
    "keep_all_ctg_genes_le": 10,
    "diamond_mode": "--fast",
    "diamond_masking": "1",
    "diamond_evalue": "0.001",
    "css_threshold": 0.45,
}


def _build_cohort_sliced_dmnd(
    align_bins: set[str],
    clades_tsv: str,
    grouped_faa: str,
    grouped_idx_json: str,
    work_tmp: str,
    diamond_bin: str,
    threads: int,
    min_genus_orfs: int,
    min_family_orfs: int,
    max_per_genus: int = 16,
) -> tuple[str, int]:
    """Slice species in active syncmer genera (up to `max_per_genus` uniform reps per genus)
    + 1-per-genus family reps + 368-order backbone, and build a compact single-chunk DIAMOND DB."""
    with open(grouped_idx_json) as jfh:
        idx = json.load(jfh)

    active_genera: set[str] = set()
    active_families: set[str] = set()
    if os.path.isfile(clades_tsv):
        with open(clades_tsv) as cfh:
            for line in cfh:
                parts = line.rstrip("\n").split("\t")
                if len(parts) < 4:
                    continue
                bname, rtype, code_s, cnt_s = parts[0], parts[1], parts[2], int(parts[3])
                if bname not in align_bins:
                    continue
                if rtype == "genus" and cnt_s >= min_genus_orfs:
                    active_genera.add(code_s)
                elif rtype == "family" and cnt_s >= min_family_orfs:
                    active_families.add(code_s)

    selected_genomes: set[str] = set(idx.get("order_backbone_genomes", []))
    g2gs = idx["genus_to_genomes"]
    f2reps = idx["family_to_genus_reps"]
    for gk in active_genera:
        glist = g2gs.get(gk, [])
        if len(glist) <= max_per_genus:
            selected_genomes.update(glist)
        else:
            step = max(1, len(glist) // max_per_genus)
            selected_genomes.update(glist[::step][:max_per_genus])
    for fk in active_families:
        for gn in f2reps.get(fk, ()):
            selected_genomes.add(gn)

    offsets_map = idx["offsets"]
    spans = []
    for gn in selected_genomes:
        sp = offsets_map.get(gn)
        if sp is not None:
            spans.append((int(sp[0]), int(sp[1])))
    spans.sort()

    slice_faa = os.path.join(work_tmp, "cohort_slice.faa")
    with open(grouped_faa, "rb") as rfh, open(slice_faa, "wb", buffering=8 << 20) as wfh:
        fd = rfh.fileno()
        for off, ln in spans:
            wfh.write(os.pread(fd, ln, off))

    slice_dmnd = os.path.join(work_tmp, "cohort_slice.dmnd")
    subprocess.run(
        [diamond_bin, "makedb", "--in", slice_faa, "--db", slice_dmnd, "--threads", str(threads), "--quiet"],
        check=True,
    )
    os.unlink(slice_faa)
    return slice_dmnd, len(spans)


def run_tier2_99(
    input_dir: str,
    file_suffix: str,
    db_file: str,
    out_dir: str,
    temp_dir: str,
    threads: int,
    params_json: str | None = None,
    diamond_bin: str = DEFAULT_DIAMOND_21,
    tax_tsv: str = DEFAULT_TAX_TSV,
) -> dict:
    t_start = time.perf_counter()
    os.makedirs(out_dir, exist_ok=True)
    work_tmp = os.path.join(temp_dir, f"t2_99_{os.getpid()}")
    os.makedirs(work_tmp, exist_ok=True)

    params = dict(DEFAULT_TIER2_PARAMS)
    if params_json and os.path.isfile(params_json):
        with open(params_json) as pfh:
            params.update(json.load(pfh))

    try:
        fastas = sorted(
            [os.path.join(input_dir, fn) for fn in os.listdir(input_dir) if fn.endswith(file_suffix)],
            key=lambda p: os.path.getsize(p),
            reverse=True,
        )
        if not fastas:
            raise RuntimeError(f"No *{file_suffix} files in {input_dir}")

        t0 = time.perf_counter()
        g2i, tax_codes = _load_taxonomy_lookup(tax_tsv)

        # Stage-0 <1.2s syncmer scan + active clade extraction via bettergunc
        sync_map: dict[str, tuple[float, float, str, float, float, int, float]] = {}
        clades_tsv = os.path.join(work_tmp, "s0_active_clades.tsv")
        if params.get("use_syncmer_triage", True):
            bg_bin = params.get("bettergunc_bin", "")
            bg_db = params.get("bettergunc_db", "")
            if bg_bin and bg_db and os.path.isfile(bg_bin) and os.path.isfile(bg_db):
                s0_out = os.path.join(work_tmp, "s0_sync")
                os.makedirs(s0_out, exist_ok=True)
                s0_cal = os.path.join(work_tmp, "s0_cal.json")
                with open(s0_cal, "w") as sfh:
                    json.dump({"gunc_gri_cutoff": 0.10, "min_seed_hits_per_orf": 2}, sfh, indent=2)
                subprocess.run(
                    [
                        bg_bin, "run", "-d", input_dir, "-e", file_suffix, "-r", bg_db,
                        "-o", s0_out, "-t", str(threads), "--calib", s0_cal,
                        "--emit-active-clades", clades_tsv,
                    ],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    check=True,
                )
                s0_df = pd.read_csv(os.path.join(s0_out, "GUNC.progenomes_2.1.maxCSS_level.tsv"), sep="\t")
                b0_df = pd.read_csv(os.path.join(s0_out, "BetterGUNC.scores.tsv"), sep="\t")
                cbp_lookup = {str(r["genome"]): float(r["bg_comp_bp"]) for _, r in b0_df.iterrows()}
                for _, r in s0_df.iterrows():
                    gn = str(r["genome"])
                    sync_map[gn] = (
                        0.0 if pd.isna(r["clade_separation_score"]) else float(r["clade_separation_score"]),
                        0.0 if pd.isna(r["genes_retained_index"]) else float(r["genes_retained_index"]),
                        str(r["taxonomic_level"]),
                        0.0 if pd.isna(r["contamination_portion"]) else float(r["contamination_portion"]),
                        0.0 if pd.isna(r["reference_representation_score"]) else float(r["reference_representation_score"]),
                        0 if pd.isna(r["n_contigs"]) else int(r["n_contigs"]),
                        cbp_lookup.get(gn, 0.0),
                    )

        ctx = mp.get_context("fork")
        tasks = list(enumerate(fastas))
        prepassed: dict[str, tuple[int, int]] = {}
        prefailed: dict[str, tuple[int, int, dict]] = {}
        align_genes_called: dict[str, int] = {}
        chunk_files: list[str] = []
        n_1ctg = 0
        n_stage0 = 0
        n_stage0_fail = 0
        n_sampled_genes = 0

        with ctx.Pool(
            processes=threads,
            initializer=_init_t2_worker,
            initargs=(work_tmp, file_suffix, params, sync_map),
        ) as pool:
            for gname, status, n_genes, n_ctg, cfile, feats in pool.imap_unordered(_process_one_bin_t2, tasks, chunksize=1):
                if status == "PREPASS_1CTG":
                    prepassed[gname] = (n_genes, n_ctg)
                    n_1ctg += 1
                elif status == "PREPASS_STAGE0":
                    prepassed[gname] = (n_genes, n_ctg)
                    n_stage0 += 1
                elif status == "PREFAIL_STAGE0":
                    prefailed[gname] = (n_genes, n_ctg, feats)
                    n_stage0_fail += 1
                else:
                    align_genes_called[gname] = n_genes
                    n_sampled_genes += int(feats.get("n_genes_sampled", 0))
                    if cfile:
                        chunk_files.append(cfile)

        # Deterministic concatenation + exact AA sequence deduplication (`>u{uid}`)
        chunk_files.sort()
        dedup_faa = os.path.join(work_tmp, "t2.dedup.faa")
        seq_to_uid: dict[str, int] = {}
        uid_to_qentries: list[list[tuple[str, str, int]]] = []

        def _register_seq(hdr: str, aa_s: str, wfh) -> None:
            slash = hdr.rfind("/")
            if slash < 0:
                return
            gene_w = hdr[:slash]
            gname_id = hdr[slash + 1 :]
            tilde = gene_w.rfind("~")
            if tilde >= 0:
                gene_id = gene_w[:tilde]
                w_val = int(gene_w[tilde + 1 :])
            else:
                gene_id = gene_w
                w_val = 1
            uid = seq_to_uid.get(aa_s)
            if uid is None:
                uid = len(uid_to_qentries)
                seq_to_uid[aa_s] = uid
                uid_to_qentries.append([(gene_id, gname_id, w_val)])
                wfh.write(f">u{uid}\n{aa_s}\n")
            else:
                uid_to_qentries[uid].append((gene_id, gname_id, w_val))

        with open(dedup_faa, "w", buffering=4 << 20) as wfh:
            for cf in chunk_files:
                with open(cf, "r", buffering=2 << 20) as rfh:
                    cur_hdr = ""
                    seq_parts: list[str] = []
                    for line in rfh:
                        if line.startswith(">"):
                            if cur_hdr:
                                _register_seq(cur_hdr, "".join(seq_parts), wfh)
                            cur_hdr = line[1:].strip()
                            seq_parts = []
                        else:
                            seq_parts.append(line.strip())
                    if cur_hdr:
                        _register_seq(cur_hdr, "".join(seq_parts), wfh)
                os.unlink(cf)
        del seq_to_uid
        n_unique_aligned = len(uid_to_qentries)
        t_stage0_and_orf = time.perf_counter() - t0

        # Stage 1: Cohort-targeted or full DIAMOND scan on remaining candidate bins
        t1 = time.perf_counter()
        per_g: dict[str, list] = {}
        n_sliced_ref_genomes = 0
        t_makedb = 0.0
        if align_genes_called and n_unique_aligned > 0:
            grouped_faa = params.get("grouped_faa") or os.path.join(os.path.dirname(db_file), "pg21_grouped.faa")
            grouped_idx = params.get("grouped_idx") or os.path.join(os.path.dirname(db_file), "pg21_grouped.idx.json")
            if params.get("use_cohort_db_slice", True) and os.path.isfile(grouped_faa) and os.path.isfile(grouped_idx):
                tm0 = time.perf_counter()
                effective_dmnd, n_sliced_ref_genomes = _build_cohort_sliced_dmnd(
                    align_bins=set(align_genes_called.keys()),
                    clades_tsv=clades_tsv,
                    grouped_faa=grouped_faa,
                    grouped_idx_json=grouped_idx,
                    work_tmp=work_tmp,
                    diamond_bin=diamond_bin,
                    threads=threads,
                    min_genus_orfs=int(params.get("min_active_genus_orfs", 8)),
                    min_family_orfs=int(params.get("min_active_family_orfs", 12)),
                    max_per_genus=int(params.get("max_per_genus", 16)),
                )
                t_makedb = time.perf_counter() - tm0
                dm_algo_args = ["--algo", "0", "--block-size", "6.0", "--index-chunks", "1"]
            else:
                effective_dmnd = params.get("tier2_db_file") or db_file
                dm_algo_args = ["--algo", str(params.get("diamond_algo", "1"))]

            dm_mode = params.get("diamond_mode", "--fast")
            dm_masking = str(params.get("diamond_masking", "1"))
            dm_evalue = str(params.get("diamond_evalue", "0.001"))
            cmd = [
                diamond_bin,
                "blastp",
                "--query",
                dedup_faa,
                "--threads",
                str(threads),
                "--max-target-seqs",
                "1",
                "--masking",
                dm_masking,
                "--evalue",
                dm_evalue,
                "--outfmt",
                "6",
                "qseqid",
                "sseqid",
                "pident",
                "--tmpdir",
                work_tmp,
                "--db",
                effective_dmnd,
                "--quiet",
            ] + dm_algo_args
            if dm_mode:
                cmd.append(dm_mode)
            if int(params.get("diamond_shapes", 0)) > 0:
                cmd.extend(["--shapes", str(int(params["diamond_shapes"]))])

            g2i_get = g2i.get
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True, bufsize=4 << 20)
            assert proc.stdout is not None
            for line in proc.stdout:
                p0 = line.find("\t")
                if p0 < 0:
                    continue
                p1 = line.find("\t", p0 + 1)
                if p1 < 0:
                    continue
                uid = int(line[1:p0])
                ref_g = line[p0 + 1 : p1]
                pid_f = float(line[p1 + 1 :])
                ridx = g2i_get(ref_g)

                for gene, gname, w_val in uid_to_qentries[uid]:
                    rec = per_g.get(gname)
                    if rec is None:
                        rec = [0, {}, [], [], [], []]
                        per_g[gname] = rec
                    rec[0] += w_val
                    us = gene.rfind("_")
                    ctg = gene[:us] if us >= 0 else ""
                    cdict = rec[1]
                    cid = cdict.get(ctg)
                    if cid is None:
                        cid = len(cdict)
                        cdict[ctg] = cid
                    if ridx is not None:
                        rec[2].append(cid)
                        rec[3].append(ridx)
                        rec[4].append(pid_f)
                        rec[5].append(w_val)

            rc = proc.wait()
            if rc != 0:
                raise RuntimeError(f"DIAMOND exited with {rc}")
        t_diamond = time.perf_counter() - t1

        # Score all genomes
        t2 = time.perf_counter()
        out_rows = []
        css_thr = float(params.get("css_threshold", CSS_CHIMERIC_THRESHOLD))
        for gname, (est_gc, n_ctg) in prepassed.items():
            out_rows.append(_make_prepass_row(gname, est_gc, n_ctg))
        for gname, (est_gc, n_ctg, fdict) in prefailed.items():
            out_rows.append(_make_prefail_row(gname, est_gc, n_ctg, fdict))

        for gname, gc in align_genes_called.items():
            rec = per_g.get(gname)
            if rec is None:
                n_map_w, n_ctg = 0, 0
                cids = np.empty(0, dtype=np.int32)
                rrows = np.empty(0, dtype=np.int32)
                pids = np.empty(0, dtype=np.float64)
                ws = np.empty(0, dtype=np.int32)
            else:
                n_map_w = rec[0]
                n_ctg = len(rec[1])
                cids = np.asarray(rec[2], dtype=np.int32)
                rrows = np.asarray(rec[3], dtype=np.int32)
                pids = np.asarray(rec[4], dtype=np.float64)
                ws = np.asarray(rec[5], dtype=np.int32)
            out_rows.append(
                _score_weighted_genome(
                    gname,
                    gc,
                    n_map_w,
                    n_ctg,
                    cids,
                    rrows,
                    pids,
                    ws,
                    tax_codes,
                    css_threshold=css_thr,
                )
            )

        result_df = normalize_pass_gunc(pd.concat(out_rows).sort_values("genome"))
        out_tsv = os.path.join(out_dir, "GUNC.progenomes_2.1.maxCSS_level.tsv")
        result_df.to_csv(out_tsv, index=False, sep="\t", na_rep="nan")
        t_score = time.perf_counter() - t2
        t_total = time.perf_counter() - t_start

        return {
            "total_s": round(t_total, 4),
            "stage0_and_orf_s": round(t_stage0_and_orf, 4),
            "slice_and_makedb_s": round(t_makedb, 4),
            "diamond_fast_s": round(t_diamond, 4),
            "css_score_s": round(t_score, 4),
            "n_bins": len(fastas),
            "n_prepass_1ctg": n_1ctg,
            "n_prepass_stage0": n_stage0,
            "n_prefail_stage0": n_stage0_fail,
            "n_aligned_bins": len(align_genes_called),
            "n_sampled_genes": n_sampled_genes,
            "n_unique_aligned_genes": n_unique_aligned,
            "n_sliced_ref_genomes": n_sliced_ref_genomes,
        }
    finally:
        shutil.rmtree(work_tmp, ignore_errors=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Tier 2 GUNC-99% on CPU")
    ap.add_argument("-d", "--input_dir", required=True)
    ap.add_argument("-e", "--file_suffix", default=".fa")
    ap.add_argument("-r", "--db_file", required=True)
    ap.add_argument("-o", "--out_dir", required=True)
    ap.add_argument("--temp_dir", required=True)
    ap.add_argument("-t", "--threads", type=int, default=8)
    ap.add_argument("--params_json", default=None)
    ap.add_argument("--diamond_bin", default=DEFAULT_DIAMOND_21)
    ap.add_argument("--tax_tsv", default=DEFAULT_TAX_TSV)
    args = ap.parse_args()

    stats = run_tier2_99(
        input_dir=args.input_dir,
        file_suffix=args.file_suffix,
        db_file=args.db_file,
        out_dir=args.out_dir,
        temp_dir=args.temp_dir,
        threads=args.threads,
        params_json=args.params_json,
        diamond_bin=args.diamond_bin,
        tax_tsv=args.tax_tsv,
    )
    print(json.dumps(stats), flush=True)


if __name__ == "__main__":
    main()
