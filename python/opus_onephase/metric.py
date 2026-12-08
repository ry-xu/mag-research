"""UEMB: the precomputed per-unitig sequence embedding (graded evolutionary metric) the engine may use.

The embedding is built outside this package by a separate GPU metric-learning step (Metal GPU, from nodes.fa:
136-TNF CLR + GC inputs, supervised by graph / PE cis pairs, bm-sketch k=21 / aa6 evolutionary pairs, strain
bubbles and INLOOP marker conflicts) and stored as <tier>_uemb.bin (magic "UEMB", n, dim, then (uid u32,
vec f32[dim]) records) with a <tier>_uemb.json sidecar.  Here it is only located, loaded onto the graph's dense
index and checked; prepare() calibrates it against the graph and auto-disables it when uninformative.
c14 ablation (--no-uemb): -2.6 NC / -3.8 HQ / -10 pp mapped precision on xk_micro_S1, 0/5 S1 ACCEPT.
"""
from __future__ import annotations

import os
import struct
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

from .graph import Graph

UEMB_DIR = Path(os.environ.get("BM_UEMB_DIR", os.path.join(os.environ.get("BM_DATA_DIR", "data"), "runs/metric_gpu")))


def default_uemb_path(tier: str) -> Optional[Path]:
    """Return prebuilt the metric step UEMB path if present on disk."""
    if tier.startswith("wild15/"):
        c = tier.split("/", 1)[1]
        p = UEMB_DIR / "wild15" / f"{c}_uemb.bin"
    else:
        p = UEMB_DIR / f"{tier}_uemb.bin"
        if not p.is_file():
            p = UEMB_DIR / "wild15" / f"{tier}_uemb.bin"
    return p if p.is_file() else None


def load_uemb(g: Graph, path: str | Path, stats: Optional[dict] = None) -> Tuple[np.ndarray, np.ndarray]:
    """Fast vectorized loader for binary UEMB embeddings aligned to Graph dense index u (via g.uid).
    Returns (emb[g.n, D] float32, matched[g.n] bool); stats (optional) receives n_rec / dim / n_rec_matched."""
    raw = Path(path).read_bytes()
    if len(raw) < 12 or raw[:4] != b"UEMB":
        raise ValueError(f"invalid UEMB magic in {path}")
    n_rec, dim = struct.unpack_from("<II", raw, 4)
    if len(raw) != 12 + n_rec * (4 + 4 * dim):
        raise ValueError(f"unexpected UEMB size {len(raw)} for n={n_rec} d={dim}")
    dt = np.dtype([("uid", "<u4"), ("vec", "<f4", (dim,))])
    rec = np.frombuffer(raw, dtype=dt, count=n_rec, offset=12)
    ru = rec["uid"].astype(np.int64)
    rv = rec["vec"]
    d = np.searchsorted(g.uid, ru)
    ok = (d < g.n) & (g.uid[np.minimum(d, max(g.n - 1, 0))] == ru)
    out = np.zeros((g.n, dim), np.float32)
    matched = np.zeros(g.n, bool)
    out[d[ok]] = rv[ok]
    matched[d[ok]] = True
    if stats is not None:
        stats.update(n_rec=int(n_rec), dim=int(dim), n_rec_matched=int(ok.sum()))
    return out, matched


def check_uemb(g: Graph, path: str | Path, stats: dict, max_absent: float = 0.05) -> dict:
    """Alignment record of a loaded UEMB (stats from load_uemb) against this graph; ValueError = refused.
    Records name unitigs by numeric id only.  the metric step builds them from nodes.fa (>= 200 bp nodes), which
    shares the GFA's id space (identical sequence for every shared id) but keeps a few short nodes the final GFA
    dropped: 0-2.1 % of records on wild15, ignored by load_uemb.  Refused: more than max_absent of the records
    name ids absent from the graph, or the sidecar json describes another file (uemb_sha256) or another graph
    (cohort_dir neither this graph directory nor the same cohort's v3_graph under the other of the two wild15
    build roots v3_wild15_k1 / v3_wild15_k1_clean4 -- the clean4 rebuilds of loki / richmond have k1's unitig ids,
    sequences and GFA edges: c10 REPORT)."""
    import json
    import os
    from .graph import sha256_file
    info = {"path": str(path), **stats}
    info["frac_absent"] = round(1.0 - stats["n_rec_matched"] / max(stats["n_rec"], 1), 6)
    why = []
    if info["frac_absent"] > max_absent:
        why.append(f"{stats['n_rec'] - stats['n_rec_matched']} of {stats['n_rec']} records name unitig ids absent "
                   f"from the graph")
    side = Path(path).with_suffix(".json")
    if side.is_file():
        sj = json.loads(side.read_text())
        if sj.get("uemb_sha256"):
            info["sidecar_sha_ok"] = sj["uemb_sha256"] == sha256_file(path)
            if not info["sidecar_sha_ok"]:
                why.append(f"sidecar {side.name} describes another file")
        bf = sj.get("cohort_dir")
        if bf:
            here = g.meta.get("src_realpath", os.path.realpath(g.src))
            info["built_from"] = bf
            info["built_from_same_dir"] = os.path.realpath(bf) == here
            from .graph import CLEAN4_ROOT, WILD15_ROOT
            roots = {str(WILD15_ROOT), str(CLEAN4_ROOT)}
            same_cohort = (Path(bf).name == Path(here).name == "v3_graph"
                           and Path(bf).parent.name == Path(here).parent.name
                           and {str(Path(bf).parents[1]), str(Path(g.src).parents[1])} <= roots)
            if not (info["built_from_same_dir"] or same_cohort):
                why.append(f"built from {bf}, not {g.src}")
    if why:
        raise ValueError(f"UEMB {path} refused for graph {g.src}: " + "; ".join(why))
    return info
