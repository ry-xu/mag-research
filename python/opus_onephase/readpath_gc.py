"""Native Stage-B Read-Path C1p Consumer (`v4.3`).

Loads `unitig_readpaths.tsv` emitted automatically by `bm-graph` (or legacy
`readpath_links.tsv` + `readpath_triplets.tsv` from `bm-graph readpath-gc`) onto a
loaded `opus_onephase.graph.Graph`, providing:
  1. `walk_pe_arrays(g, rpb, min_w=2.0)` — oriented `max(pe95, rp>=2)` end-pair weights
     for `WalkTracer` and `PhaseIndex` (leaving `engine.py` adjacency untouched).
  2. Exact repeat-indexed triplet lookup (`triplet_map` for Python + sorted flat arrays
     `trip_r, trip_in, trip_out, trip_w` for native Rust `walks.rs`, 0-ULP identical).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

from .graph import Graph, _uid


@dataclass
class ReadPathBundle:
    src: str
    rp_a: np.ndarray            # int64[M] canonical lo end id (2*u + side)
    rp_b: np.ndarray            # int64[M] canonical hi end id
    rp_w_sum: np.ndarray        # float64[M] total_rp
    trip_r: np.ndarray          # int64[T] repeat node id (sorted by (r, in, out))
    trip_in: np.ndarray         # int64[T] entering flank end id
    trip_out: np.ndarray        # int64[T] exiting flank end id
    trip_w: np.ndarray          # float64[T] triplet support weight (rc + mc)
    triplet_map: Dict[int, Dict[Tuple[int, int], float]] = field(default_factory=dict)
    stats: Dict = field(default_factory=dict)


def _pack_triplets(
    raw_trips: list[Tuple[int, int, int, float]],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict[int, Dict[Tuple[int, int], float]]]:
    tmap: Dict[int, Dict[Tuple[int, int], float]] = {}
    for ru, ea, eb, w in raw_trips:
        d = tmap.setdefault(ru, {})
        if w > d.get((ea, eb), -1.0):
            d[(ea, eb)] = w
        if w > d.get((eb, ea), -1.0):
            d[(eb, ea)] = w
    flat = []
    for ru, d in tmap.items():
        for (ea, eb), w in d.items():
            flat.append((ru, ea, eb, w))
    flat.sort(key=lambda x: (x[0], x[1], x[2]))
    if not flat:
        z = np.zeros(0, np.int64)
        return z, z, z, np.zeros(0, np.float64), tmap
    tr_r = np.array([x[0] for x in flat], dtype=np.int64)
    tr_in = np.array([x[1] for x in flat], dtype=np.int64)
    tr_out = np.array([x[2] for x in flat], dtype=np.int64)
    tr_w = np.array([x[3] for x in flat], dtype=np.float64)
    return tr_r, tr_in, tr_out, tr_w, tmap


def load_readpath_bundle(g: Graph, rp_path: str | Path) -> Optional[ReadPathBundle]:
    """Load native `unitig_readpaths.tsv` (file or dir) or legacy `readpath_{links,triplets}.tsv` dir."""
    p = Path(rp_path)
    unified = p if (p.is_file() and p.name.endswith(".tsv")) else (p / "unitig_readpaths.tsv")
    n = g.n
    uid = g.uid
    lo = np.zeros(0, np.int64)
    hi = np.zeros(0, np.int64)
    w_sum = np.zeros(0, np.float64)
    raw_trips: list[Tuple[int, int, int, float]] = []

    if unified.is_file():
        df = pd.read_csv(unified, sep="\t", engine="c", low_memory=False)
        if len(df):
            df_l = df[df["kind"] == "L"]
            if len(df_l):
                ua_o = df_l["u_a"].map(_uid).to_numpy(np.int64)
                ub_o = df_l["u_b"].map(_uid).to_numpy(np.int64)
                sa = df_l["side_a"].to_numpy(np.int64)
                sb = df_l["side_b"].to_numpy(np.int64)
                da = np.searchsorted(uid, ua_o)
                db = np.searchsorted(uid, ub_o)
                ok = (da < n) & (uid[np.minimum(da, n - 1)] == ua_o) & (db < n) & (uid[np.minimum(db, n - 1)] == ub_o) & (da != db)
                ea = 2 * da[ok] + sa[ok]
                eb = 2 * db[ok] + sb[ok]
                lo = np.minimum(ea, eb)
                hi = np.maximum(ea, eb)
                w_sum = df_l["total_rp"].to_numpy(np.float64)[ok]
                o = np.lexsort((hi, lo))
                lo, hi, w_sum = lo[o], hi[o], w_sum[o]
            df_t = df[df["kind"] == "T"]
            if len(df_t):
                r_o = df_t["r_uid"].map(_uid).to_numpy(np.int64)
                ua_o = df_t["u_a"].map(_uid).to_numpy(np.int64)
                ub_o = df_t["u_b"].map(_uid).to_numpy(np.int64)
                sa = df_t["side_a"].to_numpy(np.int64)
                sb = df_t["side_b"].to_numpy(np.int64)
                tw = df_t["total_rp"].to_numpy(np.float64)
                dr = np.searchsorted(uid, r_o)
                da = np.searchsorted(uid, ua_o)
                db = np.searchsorted(uid, ub_o)
                ok = (
                    (dr < n) & (uid[np.minimum(dr, n - 1)] == r_o)
                    & (da < n) & (uid[np.minimum(da, n - 1)] == ua_o)
                    & (db < n) & (uid[np.minimum(db, n - 1)] == ub_o)
                )
                for ru, ea, eb, w in zip(dr[ok], 2 * da[ok] + sa[ok], 2 * db[ok] + sb[ok], tw[ok]):
                    raw_trips.append((int(ru), int(ea), int(eb), float(w)))
        src_str = str(unified)
    else:
        lk_path = p / "readpath_links.tsv"
        tr_path = p / "readpath_triplets.tsv"
        if not lk_path.is_file() and not tr_path.is_file():
            return None
        if lk_path.is_file():
            df = pd.read_csv(lk_path, sep="\t", engine="c", low_memory=False)
            if len(df):
                ua_o = df["u_a"].map(_uid).to_numpy(np.int64)
                ub_o = df["u_b"].map(_uid).to_numpy(np.int64)
                sa = df["side_a"].to_numpy(np.int64)
                sb = df["side_b"].to_numpy(np.int64)
                da = np.searchsorted(uid, ua_o)
                db = np.searchsorted(uid, ub_o)
                ok = (da < n) & (uid[np.minimum(da, n - 1)] == ua_o) & (db < n) & (uid[np.minimum(db, n - 1)] == ub_o) & (da != db)
                ea = 2 * da[ok] + sa[ok]
                eb = 2 * db[ok] + sb[ok]
                lo = np.minimum(ea, eb)
                hi = np.maximum(ea, eb)
                w_sum = df["total_rp"].to_numpy(np.float64)[ok]
                o = np.lexsort((hi, lo))
                lo, hi, w_sum = lo[o], hi[o], w_sum[o]
        if tr_path.is_file():
            tdf = pd.read_csv(tr_path, sep="\t", engine="c", low_memory=False)
            if len(tdf):
                for row in tdf.itertuples(index=False):
                    ru_o = _uid(row.repeat_uid)
                    ua_o = _uid(row.u_in)
                    ub_o = _uid(row.u_out)
                    dr = int(np.searchsorted(uid, ru_o))
                    da = int(np.searchsorted(uid, ua_o))
                    db = int(np.searchsorted(uid, ub_o))
                    if not (dr < n and uid[dr] == ru_o and da < n and uid[da] == ua_o and db < n and uid[db] == ub_o):
                        continue
                    ea = 2 * da + (int(row.end_in) & 1)
                    eb = 2 * db + (int(row.end_out) & 1)
                    rc, mc = int(row.read_cnt), int(row.mate_cnt)
                    meth = str(row.method)
                    w = float(rc + mc) if meth != "FLANK_GC_TNF_SPLIT" else max(float(rc + mc), 3.0)
                    raw_trips.append((dr, ea, eb, w))
        src_str = str(p)

    tr_r, tr_in, tr_out, tr_w, tmap = _pack_triplets(raw_trips)
    return ReadPathBundle(
        src=src_str,
        rp_a=lo,
        rp_b=hi,
        rp_w_sum=w_sum,
        trip_r=tr_r,
        trip_in=tr_in,
        trip_out=tr_out,
        trip_w=tr_w,
        triplet_map=tmap,
        stats={"n_links": int(len(lo)), "n_triplets": int(len(raw_trips)), "n_repeats": int(len(tmap))},
    )


def walk_pe_arrays(g: Graph, rpb: Optional[ReadPathBundle], min_w: float = 2.0) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return sorted oriented `(pa, pb, w_sum)` combining `max(pe95, rp >= min_w)` for WalkTracer & PhaseIndex."""
    n2 = 2 * g.n
    pa = g.pe_a.astype(np.int64)
    pb = g.pe_b.astype(np.int64)
    pw = g.pe_w.sum(1).astype(np.float64) if g.pe_w.ndim == 2 else g.pe_w.astype(np.float64)
    if rpb is None or len(rpb.rp_a) == 0:
        return pa, pb, pw
    m = rpb.rp_w_sum >= float(min_w)
    if not m.any():
        return pa, pb, pw

    lo_p, hi_p = np.minimum(pa, pb), np.maximum(pa, pb)
    kp = lo_p * n2 + hi_p
    kr = rpb.rp_a[m] * n2 + rpb.rp_b[m]
    wr = rpb.rp_w_sum[m]

    all_k = np.concatenate([kp, kr])
    all_w = np.concatenate([pw, wr])
    o = np.argsort(all_k, kind="stable")
    all_k, all_w = all_k[o], all_w[o]
    if len(all_k) == 0:
        return np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0, np.float64)
    uniq_k, idx = np.unique(all_k, return_index=True)
    max_w = np.maximum.reduceat(all_w, idx)
    out_a = (uniq_k // n2).astype(np.int64)
    out_b = (uniq_k % n2).astype(np.int64)
    return out_a, out_b, max_w
