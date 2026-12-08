"""Per-unitig sufficient statistics for the opus one-phase engine (additive => aggregate by summation).

Features (cached at CACHE_ROOT/<tier>_<graph sig16>_a<active_min_len>_fv3_<code key16>.npz, see load_features):
  tnf[n,136]  uint32  raw canonical tetranucleotide COUNTS (windows fully inside the unitig, no N)
  gc[n]       float32 GC fraction;  acgt[n] uint32 count of ACGT bases (gc_count = gc*acgt)
  scg_u[h], scg_m[h], scg_w[h]   INLOOP_BAC60 u INLOOP_AR26 marker hits (dense unitig idx, marker idx into
                                  scg_names, fractional weight = HMM-model coverage x the hit's share on the
                                  unitig), from a scan of a label-free PE-guided path cover (recovers genes split
                                  over <500bp unitigs)
  scg_names[M], scg_is_bac[M], scg_is_ar[M]
  read_len[S]

Blind-judge firewall: only INLOOP marker lists are ever handed to the scanner (holdout markers are never
scanned or written).  bm-scg resolved via the engine registry (pinned asset).
"""
from __future__ import annotations

import functools
import gzip
import hashlib
import json
import os
import shutil
import struct
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

import numpy as np

from . import graph as _graph_mod
from . import walks as _walks_mod
from . import rust_bridge as _rb
from .graph import CACHE_ROOT, Graph, assert_writable, enforce_cache_cap, touch_cache_entry

# v2: path-cover SCG scan + bitscore>=60 (v1 had paralog hits: median excess 8.5-24 markers/genome).
# v3 (c12): copy-conserving hit projection (exclusive unitig spans; repeated traversals of a unitig by the path
#     cover count once), and the cache is keyed on the code + scanner assets (feature_code_key): v2 entries were
#     built by an uncommitted early tracer and are never read.
FEATURES_VERSION = 3


def _sha256_path(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 16), b""):
            h.update(b)
    return h.hexdigest()


# SHA-256 of the code that actually runs the scan, taken when it is imported (a file edited later in a run must not
# key arrays computed by the code loaded before the edit)
_TNF_RS_PATH = Path(__file__).resolve().parents[2] / "crates" / "bm-onephase" / "src" / "tnf.rs"
_LIB_RS_PATH = Path(__file__).resolve().parents[2] / "crates" / "bm-onephase" / "src" / "lib.rs"


def _tnf_rs_sha256() -> str:
    """Hash crates/bm-onephase/src/tnf.rs (verified against the loaded cdylib embedded SHA by rust_bridge) so edits
    to solver.rs / walks.rs do NOT invalidate the expensive SCG+TNF feature cache, while a stale binary cannot poison
    it. Falls back to the loaded dylib embedded SHA or lib_sha256() in binary-only bundles."""
    if _rb.has_rust_backend():
        emb = _rb.lib_tnf_rs_sha256()
        if emb not in ("none", "missing"):
            return emb
    if _TNF_RS_PATH.is_file():
        return _sha256_path(_TNF_RS_PATH)
    return _rb.lib_sha256()


def _lib_rs_sha256() -> str:
    """Hash crates/bm-onephase/src/lib.rs FFI wrapper (verified against the loaded cdylib embedded SHA)."""
    if _rb.has_rust_backend():
        emb = _rb.lib_lib_rs_sha256()
        if emb not in ("none", "missing"):
            return emb
    if _LIB_RS_PATH.is_file():
        return _sha256_path(_LIB_RS_PATH)
    return _rb.lib_sha256()


_CODE_SHA256 = {"features_py_sha256": _sha256_path(Path(__file__)),
                "walks_py_sha256": _sha256_path(Path(_walks_mod.__file__)),
                "graph_py_sha256": _sha256_path(Path(_graph_mod.__file__)),
                "tnf_rs_sha256": _tnf_rs_sha256(),
                "lib_rs_sha256": _lib_rs_sha256()}
# WalkTracer switches of the whole-graph path cover behind the INLOOP scan (GFA topology only; v2.7c tracer).
SCAN_TRACER_FLAGS = {"legacy_tips": True, "enable_superbubble": True, "enable_med_tip": True,
                     "enable_repeat_budget": True, "enable_flow_prune": False, "enable_join": False,
                     "enable_redundant_drop": False, "enable_cavity_cn": False}

# bm-scg threads of a fresh scan (default policy: <= 6 threads per job; results do not depend on it)
SCAN_THREADS = int(os.environ.get("BM_SCG_THREADS", "6"))

_LUT = np.full(256, 4, np.uint8)
for _c, _v in zip(b"ACGTacgt", [0, 1, 2, 3, 0, 1, 2, 3]):
    _LUT[_c] = _v


def _canon_tnf_map():
    """256 4-mer codes -> 136 canonical indices (lexicographically smaller of kmer / revcomp)."""
    canon = {}
    m = np.zeros(256, np.int64)
    for code in range(256):
        b = [(code >> (2 * (3 - i))) & 3 for i in range(4)]
        rc = [3 - x for x in b[::-1]]
        rcode = sum(v << (2 * (3 - i)) for i, v in enumerate(rc))
        c = min(code, rcode)
        if c not in canon:
            canon[c] = len(canon)
        m[code] = canon[c]
    assert len(canon) == 136
    return m


CANON_TNF = _canon_tnf_map()


def tnf_counts(g: Graph, chunk: int = 50_000_000, backend: Optional[str] = None) -> np.ndarray:
    if _rb.use_rust(backend):
        tnf, _, _ = _rb.rust_tnf_gc_counts(g.seq_buf, g.seq_off, g.n)
        return tnf
    n = g.n
    codes = _LUT[g.seq_buf]
    owner = np.repeat(np.arange(n, dtype=np.int64), g.length.astype(np.int64))
    out = np.zeros(n * 136, np.int64)
    T = len(codes)
    for s0 in range(0, max(T - 3, 0), chunk):
        s1 = min(T - 3, s0 + chunk)
        c0 = codes[s0:s1].astype(np.int64); c1 = codes[s0 + 1:s1 + 1].astype(np.int64)
        c2 = codes[s0 + 2:s1 + 2].astype(np.int64); c3 = codes[s0 + 3:s1 + 3].astype(np.int64)
        ok = (c0 < 4) & (c1 < 4) & (c2 < 4) & (c3 < 4) & (owner[s0:s1] == owner[s0 + 3:s1 + 3])
        km = (c0 << 6) | (c1 << 4) | (c2 << 2) | c3
        idx = owner[s0:s1][ok] * 136 + CANON_TNF[km[ok]]
        out += np.bincount(idx, minlength=n * 136)
    return out.reshape(n, 136).astype(np.uint32)


def gc_stats(g: Graph, backend: Optional[str] = None):
    if _rb.use_rust(backend):
        _, gc, acgt = _rb.rust_tnf_gc_counts(g.seq_buf, g.seq_off, g.n)
        return gc, acgt
    codes = _LUT[g.seq_buf]
    owner = np.repeat(np.arange(g.n, dtype=np.int64), g.length.astype(np.int64))
    acgt = np.bincount(owner[codes < 4], minlength=g.n)
    gcn = np.bincount(owner[(codes == 1) | (codes == 2)], minlength=g.n)
    return (gcn / np.maximum(acgt, 1)).astype(np.float32), acgt.astype(np.uint32)


@functools.lru_cache(maxsize=8)
def _hmm_lengths_cached(real_path: str, mtime_ns: int, size: int) -> tuple[tuple[str, int], ...]:
    out: Dict[str, int] = {}
    op = gzip.open if real_path.endswith(".gz") else open
    acc = None
    with op(real_path, "rt") as f:
        for line in f:
            if line.startswith("ACC") or line.startswith("NAME"):
                key = line.split()[1].split(".")[0]
                if line.startswith("ACC") or acc is None:
                    acc = key
            elif line.startswith("LENG"):
                out[acc] = int(line.split()[1])
            elif line.startswith("//"):
                acc = None
    return tuple(out.items())


def _hmm_lengths(path: str) -> Dict[str, int]:
    real = os.path.realpath(path)
    st = os.stat(real)
    return dict(_hmm_lengths_cached(real, st.st_mtime_ns, st.st_size))


SCG_MIN_BITS = 60.0   # rank-1 (true ortholog) hits: median 271 bits; rank>=2 paralog hits: median 37-47 bits
_SCG_SHM_MIN_FREE_BYTES = 4 * (1024 ** 3)


def _select_scg_tmp_base() -> Optional[str]:
    env_tmp = os.environ.get("BM_SCG_TMP", "").strip()
    if env_tmp:
        try:
            os.makedirs(env_tmp, exist_ok=True)
            if os.access(env_tmp, os.W_OK | os.X_OK):
                return env_tmp
        except OSError:
            pass
    shm = Path("/dev/shm")
    try:
        if shm.is_dir() and os.access("/dev/shm", os.W_OK | os.X_OK):
            if shutil.disk_usage("/dev/shm").free >= _SCG_SHM_MIN_FREE_BYTES:
                return "/dev/shm"
    except OSError:
        pass
    return None


def _run_bm_scg(records, threads: int = SCAN_THREADS, min_bits: float = SCG_MIN_BITS):
    """records: iterable of (name, seq_str_or_bytes_or_chunks). Returns (hits DataFrame [contig,dna_start,dna_end,m,bitscore,cov],
    names, is_bac, is_ar).  Only INLOOP_BAC60/AR26 marker lists are handed to the scanner."""
    import pandas as pd
    from ._compat import resolve_asset
    from ._compat import INLOOP_AR26, INLOOP_BAC60

    exe = resolve_asset("bm_scg_m4").path
    pf = str(resolve_asset("scg_pfam_hmm").path)
    tg = str(resolve_asset("scg_tigr_hmm").path)
    names = sorted(set(INLOOP_BAC60) | set(INLOOP_AR26))
    midx = {m: i for i, m in enumerate(names)}
    is_bac = np.array([m in INLOOP_BAC60 for m in names]); is_ar = np.array([m in INLOOP_AR26 for m in names])
    mlen = {}
    for p in (pf, tg):
        mlen.update(_hmm_lengths(p))
    td = tempfile.mkdtemp(prefix=f"oo_scg_{os.getpid()}_", dir=_select_scg_tmp_base())
    try:
        tdp = Path(td)
        (tdp / "bac.txt").write_text("\n".join(sorted(INLOOP_BAC60)) + "\n")
        (tdp / "ar.txt").write_text("\n".join(sorted(INLOOP_AR26)) + "\n")
        fa = tdp / "q.fa"
        with open(fa, "wb", buffering=1 << 20) as f:
            for nm, sq in records:
                nm_b = nm if isinstance(nm, (bytes, bytearray)) else str(nm).encode("ascii")
                f.write(b">")
                f.write(nm_b)
                f.write(b"\n")
                if isinstance(sq, (bytes, bytearray, memoryview)):
                    f.write(sq)
                elif isinstance(sq, str):
                    f.write(sq.encode("ascii"))
                else:
                    for ch in sq:
                        f.write(ch)
                f.write(b"\n")
        hits = tdp / "hits.tsv"
        cmd = [str(exe), "scan", "--fasta", str(fa), "--out", str(hits), "--threads", str(threads),
               "--bank", f"bac120:{pf}:{tdp/'bac.txt'}", "--bank", f"bac120:{tg}:{tdp/'bac.txt'}",
               "--bank", f"ar53:{pf}:{tdp/'ar.txt'}", "--bank", f"ar53:{tg}:{tdp/'ar.txt'}"]
        pr = subprocess.run(cmd, capture_output=True, text=True)
        if pr.returncode != 0:
            raise RuntimeError(f"bm-scg scan failed: {pr.stderr[-800:]}")
        h = pd.read_csv(hits, sep="\t")
    finally:
        shutil.rmtree(td, ignore_errors=True)
    if len(h):
        h["m"] = h["acc"].astype(str).str.split(".").str[0]
        h = h[h["m"].isin(midx) & (h["bitscore"] >= min_bits)].copy()
        h = h.sort_values("bitscore", ascending=False).drop_duplicates(["contig", "dna_start", "dna_end", "m"])
        h["mi"] = h["m"].map(midx).astype(np.int32)
        aa = (h["dna_end"] - h["dna_start"]).to_numpy(np.float64) / 3.0
        L = h["m"].map(lambda x: mlen.get(x, 300)).to_numpy(np.float64)
        h["cov"] = np.clip(aa / L, 0.05, 1.0)
    return h, names, is_bac, is_ar


_DEFAULT_RUN_BM_SCG = _run_bm_scg


def _project_hits(h, spans):
    """Hit -> (unitig, marker, copies), conserving each hit's single copy.
    * Exclusive spans: a unitig owns its bases minus half of the k-1 overlap at every end that has a GFA neighbour,
      whatever its position in the walk, so consecutive unitigs of a walk tile it and the shares of one hit sum to
      cov however many unitigs it crosses (bases of a walk end that the graph continues beyond belong to that
      neighbour).  v2 gave every unitig its full span [st, st + L): a hit over n unitigs counted
      1 + (n-1)(k-1)/hit_len copies -- 1.4-2.7 on the short unitigs of strain-bubble regions, i.e. a pure strain
      genome looked SCG-duplicated (xk_micro_S4 E. coli: 35-44 excess copies, c12 REPORT).
    * A visit is one traversal of a unitig by a walk: distinct hits on one visit add up (gene copies on one unitig),
      and the max is taken over visits (the path cover's repeat budget re-traverses unitigs, within a walk or across
      walks, which re-reads the same physical copy).
    spans: per scanned walk (unitigs, owned span start, owned span end, global visit ids), walk coordinates.
    Returns sorted int64 u, int32 m, float32 w (capped at 2.0, as v2)."""
    vv, uu, mm, ww = [], [], [], []
    for c, hs, he, mi, cv in zip(h["contig"].astype(int), h["dna_start"], h["dna_end"], h["mi"], h["cov"]):
        us, b0, b1, vid = spans[c]
        ov = np.minimum(b1, he) - np.maximum(b0, hs)
        sel = ov > 0
        if not sel.any():
            continue
        k = int(sel.sum())
        vv.append(vid[sel]); uu.append(us[sel]); mm.append(np.full(k, mi, np.int64))
        ww.append(cv * ov[sel] / max(he - hs, 1))
    if not uu:
        return np.zeros(0, np.int64), np.zeros(0, np.int32), np.zeros(0, np.float32)
    v = np.concatenate(vv); u = np.concatenate(uu); m = np.concatenate(mm); w = np.concatenate(ww).astype(np.float64)
    o = np.lexsort((m, v))
    v, u, m, w = v[o], u[o], m[o], w[o]
    st = np.flatnonzero(np.r_[True, (v[1:] != v[:-1]) | (m[1:] != m[:-1])])
    u, m, w = u[st], m[st], np.add.reduceat(w, st)
    o = np.lexsort((m, u))
    u, m, w = u[o], m[o], w[o]
    st = np.flatnonzero(np.r_[True, (u[1:] != u[:-1]) | (m[1:] != m[:-1])])
    return u[st].astype(np.int64), m[st].astype(np.int32), np.minimum(np.maximum.reduceat(w, st), 2.0).astype(np.float32)


def scan_inloop_scg_paths(g: Graph, threads: int = SCAN_THREADS, backend: Optional[str] = None):
    """Scan a label-free greedy path cover of the WHOLE graph (PE-guided, bubble-popping WalkTracer, every
    unitig in >=1 walk) so genes fragmented across short unitigs (strain bubbles, repeats) are recovered;
    each hit is projected back onto the unitigs it overlaps by _project_hits (copy-conserving, v3).
    Unitigs never walked through (popped alleles) receive the marker copies of their sibling via the bubble table."""
    WalkTracer = _walks_mod.WalkTracer
    g = g.without_bridges()
    wt = WalkTracer(g, backend=backend)
    walks = _walks_mod.trace_walks(
        g, {"all": (np.arange(g.n, dtype=np.int64), np.ones(g.n, dtype=np.int64))},
        tracer=wt, backend=backend, **SCAN_TRACER_FLAGS,
    )["all"]
    k1 = g.k - 1
    half = 0.5 * k1
    has_nb = np.diff(wt.ptr) > 0
    g_len = g.length
    seq_buf = memoryview(g.seq_buf)
    seq_off = g.seq_off
    _comp = _graph_mod._COMP
    spans = []
    walked = np.zeros(g.n, bool)
    raw_chunks_ok = (_run_bm_scg is _DEFAULT_RUN_BM_SCG)

    def _iter_walk_records():
        nvis = 0
        for w in walks:
            nw = len(w)
            if nw == 1:
                u0, p0 = w[0]
                L0 = int(g_len[u0])
                if L0 < 400:
                    continue
                walked[u0] = True
                if L0 < 500:
                    continue
                e_in = 2 * u0 if p0 else 2 * u0 + 1
                e_out = 2 * u0 + 1 if p0 else 2 * u0
                spans.append((
                    np.array([u0], np.int64),
                    np.array([half if has_nb[e_in] else 0.0], np.float64),
                    np.array([L0 - (half if has_nb[e_out] else 0.0)], np.float64),
                    np.array([nvis], np.int64),
                ))
                nvis += 1
                raw_b = bytes(seq_buf[int(seq_off[u0]):int(seq_off[u0 + 1])])
                sq = raw_b if p0 else raw_b[::-1].translate(_comp)
                yield (str(len(spans) - 1), sq if raw_chunks_ok else sq.decode("ascii"))
                continue
            us = np.fromiter((u for u, _ in w), np.int64, nw)
            pl = np.fromiter((p for _, p in w), bool, nw)
            L = g_len[us].astype(np.int64)
            st = np.zeros(nw, np.int64)
            st[1:] = np.cumsum(L[:-1] - k1)
            en = st + L
            tot_len = int(en[-1])
            if tot_len < 400:
                continue
            walked[us] = True
            if tot_len < 500:
                continue
            e_in = np.where(pl, 2 * us, 2 * us + 1)
            e_out = np.where(pl, 2 * us + 1, 2 * us)
            spans.append((us, st + half * has_nb[e_in], en - half * has_nb[e_out], np.arange(nvis, nvis + nw)))
            nvis += nw
            parts = []
            for i, (u, p) in enumerate(w):
                raw_b = bytes(seq_buf[int(seq_off[u]):int(seq_off[u + 1])])
                sb = raw_b if p else raw_b[::-1].translate(_comp)
                parts.append(sb if i == 0 else sb[k1:])
            yield (str(len(spans) - 1), parts if raw_chunks_ok else b"".join(parts).decode("ascii"))

    h, names, isb, isa = _run_bm_scg(_iter_walk_records(), threads)
    if len(h) == 0:
        return (np.zeros(0, np.int64), np.zeros(0, np.int32), np.zeros(0, np.float32), names, isb, isa)
    u, m, w = _project_hits(h, spans)
    sib = {}
    for a_, b_ in zip(g.bub_v1, g.bub_v2):
        sib[int(a_)] = int(b_); sib[int(b_)] = int(a_)
    inh = {}
    for x, mi, wv in zip(u.tolist(), m.tolist(), w.tolist()):
        y = sib.get(x)
        if y is not None and not walked[y]:
            inh[(y, mi)] = max(inh.get((y, mi), 0.0), wv)
    if inh:
        ky = sorted(inh)
        u = np.concatenate([u, np.asarray([k[0] for k in ky], np.int64)])
        m = np.concatenate([m, np.asarray([k[1] for k in ky], np.int32)])
        w = np.concatenate([w, np.asarray([inh[k] for k in ky], np.float32)])
        o = np.lexsort((m, u))
        u, m, w = u[o], m[o], w[o]
    return u, m, w, names, isb, isa


@dataclass
class Features:
    tnf: np.ndarray
    gc: np.ndarray
    acgt: np.ndarray
    scg_u: np.ndarray
    scg_m: np.ndarray
    scg_w: np.ndarray
    scg_names: np.ndarray
    scg_is_bac: np.ndarray
    scg_is_ar: np.ndarray
    read_len: np.ndarray


def nonparalog_marker_mask(f: Features) -> tuple[np.ndarray, Dict[str, float]]:
    """Domain-stratified cohort-level paralog filter for INLOOP_BAC60 / INLOOP_AR26 markers.

    Computes separate cohort medians over bacterial-only (is_bac & ~is_ar) and archaeal-only
    (is_ar & ~is_bac) present markers, and uses med_bac + med_ar for shared markers (is_bac & is_ar).
    Prevents an abundant domain from being deleted when the other domain has more marker families at
    lower cohort abundance (e.g. Archaea-rich vents where 60 low-count bacterial markers previously
    dragged the pooled median down and deleted 24/26 archaeal markers).
    """
    M = int(len(f.scg_names))
    if M == 0 or not len(f.scg_u):
        return np.ones(M, dtype=bool), {"med_all": 0.0, "med_bac": 0.0, "med_ar": 0.0}
    w_all = np.minimum(f.scg_w.astype(np.float64), 1.0)
    tot_m = np.bincount(f.scg_m, w_all, minlength=M)
    multi = np.bincount(f.scg_m, (f.scg_w > 1.05).astype(np.float64), minlength=M)
    is_bac = np.asarray(f.scg_is_bac, bool)
    is_ar = np.asarray(f.scg_is_ar, bool)
    bac_only = is_bac & ~is_ar
    ar_only = is_ar & ~is_bac
    both = is_bac & is_ar

    pres_all = tot_m[tot_m > 0]
    med_all = float(np.median(pres_all)) if len(pres_all) else 0.0
    pres_bac = tot_m[bac_only & (tot_m > 0)]
    med_bac = float(np.median(pres_bac)) if len(pres_bac) else 0.0
    pres_ar = tot_m[ar_only & (tot_m > 0)]
    med_ar = float(np.median(pres_ar)) if len(pres_ar) else 0.0

    exp_med = np.full(M, med_all, dtype=np.float64)
    if bac_only.any():
        exp_med[bac_only] = med_bac
    if ar_only.any():
        exp_med[ar_only] = med_ar
    if both.any():
        exp_med[both] = (med_bac + med_ar) if (len(pres_bac) or len(pres_ar)) else med_all

    cap = np.maximum(1.8 * exp_med, exp_med + 4.0)
    good = (tot_m <= cap) & (multi <= 0.15 * np.maximum(tot_m, 1.0))
    return good, {"med_all": round(med_all, 2), "med_bac": round(med_bac, 2), "med_ar": round(med_ar, 2)}




def feature_code_key() -> dict:
    """What a feature cache entry depends on besides the graph (whose input SHA-256 table is the src_sig part of the
    key): FEATURES_VERSION, this file, the tracer (walks.py) and the graph accessors it walks (graph.py) -- hashed at
    import --, the bm-scg binary and the two marker HMM banks (registry-pinned SHA-256s), the INLOOP marker lists
    handed to the scanner, plus the scan's tracer switches.
    (The INLOOP lists are hashed here rather than importing marker_split.SPLIT_SHA256: the blind-judge firewall lets
    marker_split hand out INLOOP_* names only, and the scan depends on nothing else of the split.)
    Returns {"key": sha256 over the canonical JSON of the components, "components": {...}}."""
    from ._compat import resolve_asset
    from ._compat import INLOOP_AR26, INLOOP_BAC60
    inloop = json.dumps({"inloop_bac60": sorted(INLOOP_BAC60), "inloop_ar26": sorted(INLOOP_AR26)},
                        sort_keys=True, separators=(",", ":"))
    comp = {"features_version": FEATURES_VERSION, **_CODE_SHA256,
            "bm_scg_m4_sha256": resolve_asset("bm_scg_m4").sha256,
            "pfam_sha256": resolve_asset("scg_pfam_hmm").sha256,
            "tigr_sha256": resolve_asset("scg_tigr_hmm").sha256,
            "inloop_split_sha256": hashlib.sha256(inloop.encode()).hexdigest(),
            "scan_tracer_flags": dict(sorted(SCAN_TRACER_FLAGS.items()))}
    key = hashlib.sha256(json.dumps(comp, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return {"key": key, "components": comp}


def feature_cache_path(g: Graph, key: str) -> Path:
    """The only feature file load_features ever reads for (graph, code key); pre-v3 names never match."""
    return CACHE_ROOT / (f"{g.name}_{g.meta['src_sig'][:16]}_a{int(g.meta.get('active_min_len', 0))}"
                         f"_fv{FEATURES_VERSION}_{key[:16]}.npz")


def _save_features(f: Features, g: Graph, cache: Path, ck: dict) -> None:
    assert_writable(cache)
    cache.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache.with_name(cache.name + f".tmp{os.getpid()}.npz")
    np.savez(tmp, src=np.array(g.src), src_sig=np.array(g.meta["src_sig"]), n=np.array(g.n),
             version=np.array(FEATURES_VERSION), feature_cache_key=np.array(ck["key"]),
             feature_key_components=np.array(json.dumps(ck["components"], sort_keys=True)),
             **{k: getattr(f, k) for k in Features.__dataclass_fields__})
    os.replace(tmp, cache)
    enforce_cache_cap(cache_root=CACHE_ROOT, protect=(cache,))


def _provenance(f: Features, ck: dict, how: str, cache: Optional[Path]) -> dict:
    c = ck["components"]
    return {"features_version": FEATURES_VERSION, "feature_cache_key": ck["key"],
            "features_fresh_or_cached": how, "feature_cache_file": str(cache) if cache else None,
            "bm_scg_sha256": c["bm_scg_m4_sha256"], "tracer_code_sha256": c["walks_py_sha256"],
            "features_code_sha256": c["features_py_sha256"], "graph_code_sha256": c["graph_py_sha256"],
            "tnf_rs_sha256": c["tnf_rs_sha256"],
            "lib_rs_sha256": c["lib_rs_sha256"],
            "libbm_onephase_sha256": _rb.lib_sha256(),
            "pfam_sha256": c["pfam_sha256"],
            "tigr_sha256": c["tigr_sha256"], "inloop_split_sha256": c["inloop_split_sha256"],
            "scan_tracer_flags": c["scan_tracer_flags"],
            "n_inloop_hits": int(len(f.scg_u)), "total_inloop_weight": round(float(np.sum(f.scg_w, dtype=np.float64)), 4)}


@dataclass
class UembAsyncHandle:
    """Async child-process handle for overlapping `bm-uemb` with GFA load, bridge search, and `bm-scg`."""
    gfa_path: Path
    ab_path: Path
    out_uemb: Path
    threads: int
    use_cache: bool
    proc: Optional[subprocess.Popen] = None
    stdout_path: Optional[Path] = None
    stderr_path: Optional[Path] = None
    stdout_fh: Any = None
    stderr_fh: Any = None
    staged_cohort_dir: Optional[Path] = None
    t0: float = 0.0
    n_active: int = 0
    cached_hit: bool = False

    def is_running(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def terminate(self) -> None:
        if self.proc is not None:
            try:
                if self.proc.poll() is None:
                    self.proc.kill()
                    self.proc.wait(timeout=5)
            except Exception:
                pass
        for fh in (self.stdout_fh, self.stderr_fh):
            if fh is not None:
                try:
                    fh.close()
                except Exception:
                    pass
        self.stdout_fh = None
        self.stderr_fh = None
        if self.staged_cohort_dir is not None:
            shutil.rmtree(self.staged_cohort_dir, ignore_errors=True)
            self.staged_cohort_dir = None


def _resolve_uemb_binaries(uemb_bin: Optional[str | Path], sketch_bin: Optional[str | Path]) -> tuple[Path, Optional[Path]]:
    repo_root = Path(__file__).resolve().parents[2]
    if uemb_bin is not None:
        ub = Path(uemb_bin)
    else:
        ub_env = os.environ.get("BM_UEMB_BIN") or os.environ.get("BM_BM_UEMB") or ""
        ub = Path(ub_env) if ub_env else (repo_root / "crates/bm-uemb/target/release/bm-uemb")
        if not ub.is_file():
            for cand in (repo_root / "bin_avx512/bm-uemb", repo_root / "bin/bm-uemb"):
                if cand.is_file():
                    ub = cand
                    break
    if not ub.is_file():
        raise FileNotFoundError(f"bm-uemb binary not found: {ub}")

    sb: Optional[Path] = None
    if sketch_bin is not None:
        p = Path(sketch_bin)
        if p.is_file():
            sb = p
    else:
        sb_env = os.environ.get("BM_BM_SKETCH") or os.environ.get("BM_SKETCH_BIN") or ""
        if sb_env and Path(sb_env).is_file():
            sb = Path(sb_env)
        else:
            for cand in (
                repo_root / "bin_avx512/bm-sketch",
                repo_root / "crates/bm-sketch/target/release/bm-sketch",
                repo_root / "bin/bm-sketch",
            ):
                if cand.is_file():
                    sb = cand
                    break
    return ub, sb


def start_uemb_async(
    gfa_path: str | Path,
    ab_path: str | Path,
    cache_dir: str | Path,
    threads: int = SCAN_THREADS,
    use_cache: bool = False,
    *,
    out_uemb: Optional[str | Path] = None,
    uemb_bin: Optional[str | Path] = None,
    sketch_bin: Optional[str | Path] = None,
    env: Optional[Dict[str, str]] = None,
    n_active: int = 0,
) -> UembAsyncHandle:
    """Launch `bm-uemb` asynchronously on `(gfa_path, ab_path)` with exact CLI flags and `--threads`.
    NOTE: `bm-uemb` draws `threads.min(n/64)` PRNG seeds per ResBlock step, so `--threads` MUST stay
    unchanged to preserve 100% deterministic float outputs."""
    gfa_p = Path(gfa_path).resolve()
    ab_p = Path(ab_path).resolve()
    if not gfa_p.is_file():
        raise FileNotFoundError(f"GFA not found for bm-uemb: {gfa_p}")
    if not ab_p.is_file():
        raise FileNotFoundError(f"Abundance TSV not found for bm-uemb: {ab_p}")
    cdir = Path(cache_dir)
    cdir.mkdir(parents=True, exist_ok=True)
    if out_uemb is not None:
        out_p = Path(out_uemb)
    else:
        sig16 = f"{_sha256_path(gfa_p)[:8]}{_sha256_path(ab_p)[:8]}" if use_cache else f"pid{os.getpid()}"
        out_p = cdir / f"uemb_{sig16}_t{int(threads)}.uemb.bin"
    out_p.parent.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    if use_cache and out_p.is_file() and out_p.stat().st_size >= 12:
        return UembAsyncHandle(
            gfa_path=gfa_p, ab_path=ab_p, out_uemb=out_p,
            threads=int(threads), use_cache=True, t0=t0,
            n_active=int(n_active), cached_hit=True,
        )

    ub, sb = _resolve_uemb_binaries(uemb_bin, sketch_bin)
    staged_dir: Optional[Path] = None
    if gfa_p.parent == ab_p.parent and gfa_p.name == "unitig_graph.gfa" and ab_p.name == "unitig_prof.tsv":
        cohort_dir = gfa_p.parent
    else:
        staged_dir = Path(tempfile.mkdtemp(prefix=f"uemb_stage_{os.getpid()}_", dir=str(cdir)))
        os.symlink(gfa_p, staged_dir / "unitig_graph.gfa")
        os.symlink(ab_p, staged_dir / "unitig_prof.tsv")
        for extra_fn in ("unitig_links.tsv", "bubbles_lrt.tsv", "bubbles.tsv", "m0_meta.json"):
            src_ex = gfa_p.parent / extra_fn
            if src_ex.is_file():
                os.symlink(src_ex, staged_dir / extra_fn)
        cohort_dir = staged_dir

    # Write stdout JSON to `.stdout.json` (NOT `<out_uemb>.json` sidecar) so metric.check_uemb behaves identically.
    stdout_p = out_p.with_name(out_p.name + ".stdout.json")
    stderr_p = out_p.with_name(out_p.name + ".stderr.log")
    stdout_fh = open(stdout_p, "wb")
    stderr_fh = open(stderr_p, "wb")
    cmd = [
        str(ub),
        "--cohort-dir", str(cohort_dir),
        "--out-uemb", str(out_p),
        "--evo-dim", "48",
        "--phase-dim", "16",
        "--steps", "240",
        "--min-len", "200",
        "--seed", "42",
        "--threads", str(int(threads)),
    ]
    if sb is not None:
        cmd += ["--bm-sketch", str(sb)]
    try:
        proc = subprocess.Popen(
            cmd,
            stdout=stdout_fh,
            stderr=stderr_fh,
            env=(env if env is not None else os.environ.copy()),
        )
    except Exception:
        stdout_fh.close()
        stderr_fh.close()
        if staged_dir is not None:
            shutil.rmtree(staged_dir, ignore_errors=True)
        raise
    return UembAsyncHandle(
        gfa_path=gfa_p,
        ab_path=ab_p,
        out_uemb=out_p,
        threads=int(threads),
        use_cache=bool(use_cache),
        proc=proc,
        stdout_path=stdout_p,
        stderr_path=stderr_p,
        stdout_fh=stdout_fh,
        stderr_fh=stderr_fh,
        staged_cohort_dir=staged_dir,
        t0=t0,
        n_active=int(n_active),
        cached_hit=False,
    )


def _align_uemb_to_names(path: Path, expected_names: Sequence[Any] | np.ndarray) -> np.ndarray:
    raw = path.read_bytes()
    if len(raw) < 12 or raw[:4] != b"UEMB":
        raise ValueError(f"invalid UEMB magic in {path}")
    n_rec, dim = struct.unpack_from("<II", raw, 4)
    if len(raw) != 12 + n_rec * (4 + 4 * dim):
        raise ValueError(f"unexpected UEMB size {len(raw)} for n={n_rec} d={dim}")
    dt = np.dtype([("uid", "<u4"), ("vec", "<f4", (dim,))])
    rec = np.frombuffer(raw, dtype=dt, count=n_rec, offset=12)
    ru = rec["uid"].astype(np.int64)
    rv = rec["vec"]

    if isinstance(expected_names, np.ndarray) and np.issubdtype(expected_names.dtype, np.integer):
        req = expected_names.astype(np.int64, copy=False)
    else:
        req_list = []
        for x in expected_names:
            if isinstance(x, (int, np.integer)):
                req_list.append(int(x))
            else:
                s = str(x)
                req_list.append(int(s[1:]) if s.startswith("u") else int(s))
        req = np.asarray(req_list, dtype=np.int64)

    n_exp = len(req)
    out = np.zeros((n_exp, dim), dtype=np.float32)
    if n_rec == 0 or n_exp == 0:
        return out
    order = np.argsort(ru, kind="stable")
    ru_s = ru[order]
    pos = np.searchsorted(ru_s, req)
    ok = (pos < n_rec) & (ru_s[np.minimum(pos, n_rec - 1)] == req)
    if ok.any():
        out[ok] = rv[order[pos[ok]]]
    return out


def finish_uemb_async(
    handle: UembAsyncHandle,
    expected_names: Graph | Sequence[Any] | np.ndarray,
    *,
    return_meta: bool = False,
):
    """Wait for async `bm-uemb` completion, clean up child/logs on any exception, and align float32 embeddings
    to `expected_names` (`Graph` or sequence/array of unitig names/ids).
    When `return_meta=False` (default), returns `emb: np.ndarray` (`float32[N, D]`).
    When `return_meta=True` (used by `worker_daemon`), `expected_names` must be `Graph` and returns
    `((emb, matched), uemb_info, stage_dict)` matching `metric.load_uemb` + `metric.check_uemb`."""
    meta_json: Dict[str, Any] = {}
    try:
        if handle.proc is not None:
            rc = handle.proc.wait()
            for fh in (handle.stdout_fh, handle.stderr_fh):
                if fh is not None:
                    try:
                        fh.flush()
                        fh.close()
                    except Exception:
                        pass
            handle.stdout_fh = None
            handle.stderr_fh = None
            if rc != 0:
                err_tail = ""
                if handle.stderr_path is not None and handle.stderr_path.is_file():
                    err_tail = handle.stderr_path.read_text(errors="replace")[-800:]
                raise RuntimeError(f"bm-uemb failed (rc={rc}): {err_tail}")
            if handle.stdout_path is not None and handle.stdout_path.is_file():
                raw_out = handle.stdout_path.read_text(errors="replace").strip()
                if raw_out:
                    meta_json = json.loads(raw_out)
        wall = round(time.time() - handle.t0, 2)
    finally:
        handle.terminate()
        for p in (handle.stdout_path, handle.stderr_path):
            if p is not None:
                try:
                    p.unlink(missing_ok=True)
                except OSError:
                    pass

    if isinstance(expected_names, Graph):
        from . import metric as _metric_mod
        ust: Dict[str, Any] = {}
        uemb_tup = _metric_mod.load_uemb(expected_names, handle.out_uemb, stats=ust)
        uemb_info = _metric_mod.check_uemb(expected_names, handle.out_uemb, ust)
        if return_meta:
            stage = {
                "wall_s": wall,
                "mode": "rust_bm_uemb_async_cache" if handle.cached_hit else "rust_bm_uemb",
                "device": "cpu",
                "n_active": handle.n_active,
                "meta": meta_json,
            }
            return uemb_tup, uemb_info, stage
        return uemb_tup[0]

    emb = _align_uemb_to_names(handle.out_uemb, expected_names)
    if return_meta:
        stage = {
            "wall_s": wall,
            "mode": "rust_bm_uemb_async_cache" if handle.cached_hit else "rust_bm_uemb",
            "device": "cpu",
            "n_active": handle.n_active,
            "meta": meta_json,
        }
        return emb, {"path": str(handle.out_uemb), "n_rec": int(emb.shape[0]), "dim": int(emb.shape[1])}, stage
    return emb


def _scg_async_threads(threads: int) -> int:
    """bm-scg threads while async bm-uemb still runs: v7 split max(2, threads // 2) unless BM_SCG_ASYNC_FRAC holds a
    fraction in (0, 1]; floor, so 0.5 reproduces v7 on odd counts too. A malformed value keeps the v7 split."""
    raw = os.environ.get("BM_SCG_ASYNC_FRAC", "").strip()
    if raw:
        try:
            frac = float(raw)
        except ValueError:
            frac = -1.0
        if 0.0 < frac <= 1.0:
            return max(2, int(threads * frac))
    return max(2, threads // 2)


def load_features(g: Graph, use_cache: bool = True, threads: int = SCAN_THREADS, verbose: bool = True,
                  refresh: bool = False, backend: Optional[str] = None,
                  skip_uemb_handle: Optional[UembAsyncHandle] = None) -> Features:
    """Cache: feature_cache_path(g, key) = CACHE_ROOT/<name>_<sig16>_a<active_min_len>_fv3_<key16>.npz, keyed by
    the graph's input SHA-256 table (graph.source_signature) and feature_code_key(); a hit also requires the stored
    full key, src_sig, n and version to match.  Nothing else is ever read: pre-v3 entries (<name>.npz,
    <name>_<sig16>_a<amin>.npz) are never opened, so a changed scanner, tracer or marker bank always rescans.
    refresh: never read the entry, scan and (re)write it (run.py --fresh-features).
    The returned Features carry .provenance (feature_provenance in unified_manifest.json)."""
    sig = g.meta.get("src_sig")
    use_cache = use_cache and bool(sig)
    t0 = time.time()
    ck = feature_code_key()
    cache = feature_cache_path(g, ck["key"]) if use_cache else None
    if use_cache and not refresh and cache.exists():
        z = np.load(cache, allow_pickle=False)
        if (int(z["version"]) == FEATURES_VERSION and str(z["feature_cache_key"]) == ck["key"]
                and str(z["src_sig"]) == sig and int(z["n"]) == g.n):
            touch_cache_entry(cache)
            f = Features(**{k: z[k] for k in Features.__dataclass_fields__})
            f.provenance = _provenance(f, ck, "cached", cache)
            if verbose:
                print(f"[feat] {g.name}: cache hit v{FEATURES_VERSION} key={ck['key'][:16]} scg_hits={len(f.scg_u)} "
                      f"({time.time()-t0:.1f}s)")
            return f
    if _rb.use_rust(backend):
        tnf, gc, acgt = _rb.rust_tnf_gc_counts(g.seq_buf, g.seq_off, g.n)
    else:
        tnf = tnf_counts(g, backend="python")
        gc, acgt = gc_stats(g, backend="python")
    t1 = time.time()
    # bm-scg output is strictly thread-independent (total sort in dedup_and_sort_hits); yield half the slot threads
    # while async bm-uemb is still actively running so Rayon + hmmsearch do not oversubscribe CPU cores.
    scg_threads = (_scg_async_threads(int(threads)) if (skip_uemb_handle is not None and skip_uemb_handle.is_running())
                   else int(threads))
    su, sm, sw, names, isb, isa = scan_inloop_scg_paths(g, threads=scg_threads, backend=backend)
    rl = np.asarray(g.mean_rl or [150.0] * g.S, np.float32)
    f = Features(tnf=tnf, gc=gc, acgt=acgt, scg_u=su, scg_m=sm, scg_w=sw, scg_names=np.asarray(names, "<U16"),
                 scg_is_bac=isb, scg_is_ar=isa, read_len=rl)
    if use_cache:
        _save_features(f, g, cache, ck)
    f.provenance = _provenance(f, ck, "fresh", cache)
    if verbose:
        print(f"[feat] {g.name}: fresh v{FEATURES_VERSION} key={ck['key'][:16]} tnf+gc {t1-t0:.1f}s, "
              f"scg {time.time()-t1:.1f}s, hits={len(su)} markers_seen={len(np.unique(sm))}/{len(names)}")
    return f


if __name__ == "__main__":
    import sys
    from .graph import load_named
    for nm in sys.argv[1:] or ["tiny_4s"]:
        g = load_named(nm)
        f = load_features(g)
        print(nm, "tnf sum", int(f.tnf.sum()), "gc mean", float(f.gc[g.length >= 1000].mean()),
              "scg w sum by marker (median)", float(np.median(np.bincount(f.scg_m, f.scg_w, len(f.scg_names)))))
