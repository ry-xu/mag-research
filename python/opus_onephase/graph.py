"""Lossless unitig-graph loader for the opus one-phase engine (clean-sheet, zero legacy imports).

Conventions (canonical, deterministic):
  * Dense unitig index u = rank of numeric id among GFA "u<id>" ids (ids may be sparse);
    Graph.uid[u] gives the original numeric id (used verbatim in contigs.paths.tsv).
  * Oriented end e = 2*u + s, s=0 = LEFT end (5' of the + strand), s=1 = RIGHT end.
    Walking u in + orientation enters at end 2u and leaves at 2u+1.
  * GFA "L a oa b ob": leaving end of a (2a+1 if oa=='+' else 2a) joins entering end of b
    (2b if ob=='+' else 2b+1).  Stored undirected, (min,max), dedup, sorted.
  * PE links: unitig_links.tsv end_a/end_b (already 2u+side). Weight = pe95 if the cohort has any
    pe95>0 else total_links (cook2024 / lost_city have pe95==0 everywhere).
  * Coverage: y[n,S] = touch_reads (Kirchhoff-conserving, 0% zeros >=200bp);
    E[n,S] = exposure so that touch_depth = y / E (E = touch_reads/touch_depth, fallback eff_len/rl*...).
"""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import rust_bridge as _rb

CACHE_ROOT = Path(os.environ.get("BM_ONEPHASE_CACHE_DIR", os.path.join(os.environ.get("BM_SCRATCH_DIR", "scratch"), "opus_onephase_cache")))
# read-only roots that must never be written (BM_READONLY_ROOTS, os.pathsep-separated)
FORBIDDEN = tuple(r for r in os.environ.get("BM_READONLY_ROOTS", "/mnt/bm-archive").split(os.pathsep) if r)
GRAPH_CACHE_VERSION = 2
DEFAULT_CACHE_MAX_GB = 60.0
CACHE_MAX_GB_ENV = "BM_ONEPHASE_CACHE_MAX_GB"

# every file load_graph reads: their SHA-256 table keys the NVMe graph / feature caches and is the manifest's
# input_sha256, so a cache entry is only ever served for byte-identical inputs (whatever path reached them)
GRAPH_INPUTS = ("unitig_graph.gfa", "unitig_prof.tsv", "unitig_links.tsv", "bubbles_lrt.tsv", "bubbles.tsv",
                "m0_meta.json")
_SHA_MEMO: Dict[tuple, str] = {}


def sha256_file(path, chunk: int = 1 << 16) -> str:
    """Streaming SHA-256 in 64 KB chunks, memoised per process on (realpath, size, mtime_ns)."""
    p = Path(path)
    s = p.stat()
    key = (os.path.realpath(p), s.st_size, s.st_mtime_ns)
    if key not in _SHA_MEMO:
        h = hashlib.sha256()
        with open(p, "rb") as fh:
            for b in iter(lambda: fh.read(chunk), b""):
                h.update(b)
        _SHA_MEMO[key] = h.hexdigest()
    return _SHA_MEMO[key]


def source_signature(gdir) -> dict:
    """{"files": {input: sha256} over the GRAPH_INPUTS present in gdir, "sig": SHA-256 of that table}."""
    gdir = Path(gdir)
    files = {p: sha256_file(gdir / p) for p in GRAPH_INPUTS if (gdir / p).is_file()}
    return {"files": files, "sig": hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()}


def graph_code_key(backend: Optional[str] = None) -> dict:
    """Code key of graph.npz cache entries (Audit #10 P0-4): GRAPH_CACHE_VERSION + sha256(graph.py) +
    sha256(rust_bridge.py) + libbm_onephase_sha256 when Rust backend is active, so a parser or native-library
    change never serves an entry built by older code."""
    rust = _rb.use_rust(backend)
    comp = {
        "graph_cache_version": GRAPH_CACHE_VERSION,
        "graph_py_sha256": _GRAPH_PY_SHA256,
        "rust_bridge_py_sha256": _RUST_BRIDGE_PY_SHA256,
        "backend": "rust" if rust else "python",
        "libbm_onephase_sha256": _rb.lib_sha256() if rust else "none",
    }
    return {"key": hashlib.sha256(json.dumps(comp, sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
            "components": comp}


_GRAPH_PY_SHA256 = sha256_file(Path(__file__))     # taken at import, like features.py's code key
_RUST_BRIDGE_PY_SHA256 = sha256_file(Path(__file__).with_name("rust_bridge.py"))
_COMP = bytes.maketrans(b"ACGTNacgtn", b"TGCANtgcan")


def assert_writable(p: Path) -> None:
    r = str(Path(p).resolve())
    for f in FORBIDDEN:
        if r.startswith(f):
            raise PermissionError(f"refusing to write under {f}: {r}")


def cache_max_bytes(max_gb: Optional[float] = None) -> int:
    """Configured LRU cache cap in bytes (GiB). <= 0 disables automatic eviction."""
    if max_gb is None:
        raw = os.environ.get(CACHE_MAX_GB_ENV, "").strip()
        val = float(raw) if raw else DEFAULT_CACHE_MAX_GB
    else:
        val = float(max_gb)
    if val <= 0.0:
        return 0
    return int(val * (1024 ** 3))


def touch_cache_entry(path: Path) -> None:
    """Refresh mtime/atime on cache hit so LRU order reflects recent reads even on noatime/relatime mounts."""
    try:
        os.utime(path, None)
    except OSError:
        pass


def enforce_cache_cap(cache_root: Optional[Path] = None, max_gb: Optional[float] = None,
                      max_bytes: Optional[int] = None, protect: Sequence[Path] = ()) -> dict:
    """Automatic in-code LRU cap for CACHE_ROOT (default 60 GiB, env BM_ONEPHASE_CACHE_MAX_GB).

    Evicts oldest *.npz cache entries (by mtime_ns, updated on hits via touch_cache_entry) until total size <= cap.
    Never touches FORBIDDEN volumes, in-flight *.tmp*.npz files, devtruth/, or paths in `protect`.
    Uses a non-blocking advisory flock so concurrent workers do not stampede.
    """
    root = Path(cache_root) if cache_root is not None else CACHE_ROOT
    cap = int(max_bytes) if max_bytes is not None else cache_max_bytes(max_gb)
    if cap <= 0 or not root.exists():
        return {"evicted": [], "freed_bytes": 0, "total_bytes_after": 0, "cap_bytes": cap, "skipped": cap <= 0}
    assert_writable(root)
    lock_path = root / ".cache_lru.lock"
    try:
        lf = open(lock_path, "a+")
    except OSError:
        return {"evicted": [], "freed_bytes": 0, "total_bytes_after": 0, "cap_bytes": cap, "skipped": True}
    try:
        try:
            fcntl.flock(lf.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return {"evicted": [], "freed_bytes": 0, "total_bytes_after": 0, "cap_bytes": cap, "skipped": True}
        prot = set()
        for p in protect:
            try:
                prot.add(os.path.realpath(p))
            except OSError:
                pass
        devtruth_real = os.path.realpath(root / "devtruth")
        entries = []
        total = 0
        for dirpath, dirnames, filenames in os.walk(root):
            # Never walk devtruth/
            if os.path.realpath(dirpath) == devtruth_real:
                dirnames[:] = []
                continue
            dirnames[:] = [d for d in dirnames if os.path.realpath(os.path.join(dirpath, d)) != devtruth_real]
            for fn in filenames:
                if not fn.endswith(".npz") or ".tmp" in fn:
                    continue
                fp = os.path.join(dirpath, fn)
                try:
                    st = os.stat(fp)
                except OSError:
                    continue
                total += st.st_size
                if os.path.realpath(fp) in prot:
                    continue
                entries.append((st.st_mtime_ns, fp, st.st_size))
        evicted = []
        freed = 0
        if total > cap:
            entries.sort(key=lambda x: (x[0], x[1]))
            for _mt, fp, sz in entries:
                if total <= cap:
                    break
                try:
                    os.unlink(fp)
                    total -= sz
                    freed += sz
                    evicted.append(fp)
                except OSError:
                    continue
        return {"evicted": evicted, "freed_bytes": freed, "total_bytes_after": total, "cap_bytes": cap, "skipped": False}
    finally:
        try:
            fcntl.flock(lf.fileno(), fcntl.LOCK_UN)
        except OSError:
            pass
        lf.close()


def revcomp(b: bytes) -> bytes:
    return b.translate(_COMP)[::-1]


@dataclass
class Graph:
    name: str
    src: str
    k: int
    S: int
    n: int
    uid: np.ndarray             # int64[n] original numeric unitig id ("u<id>") of dense index
    length: np.ndarray          # int32[n]
    seq_off: np.ndarray         # int64[n+1] into seq_buf
    seq_buf: np.ndarray         # uint8[total]  (ASCII ACGT)
    y: np.ndarray               # float32[n,S] touch_reads
    E: np.ndarray               # float32[n,S] exposure (touch_depth = y/E)
    kmer_cov: np.ndarray        # float32[n]
    reads: np.ndarray           # float32[n,S] interior reads (m0, edge-trimmed; diagnostic only)
    gfa_a: np.ndarray           # int64[m] end ids (a<=b)
    gfa_b: np.ndarray
    pe_a: np.ndarray            # int64[mp]
    pe_b: np.ndarray
    pe_w: np.ndarray            # float32[mp,S]
    pe_kind: str                # "pe95" | "total_links"
    insert_med: List[float]
    mean_rl: List[float]
    # bubbles (from bubbles_lrt.tsv when present, else bubbles.tsv 2-branch rows)
    bub_left: np.ndarray        # int64[B]
    bub_right: np.ndarray
    bub_v1: np.ndarray
    bub_v2: np.ndarray
    bub_gnb: np.ndarray         # float32[B] (nan if unavailable)
    bub_class: np.ndarray       # <U16[B]
    meta: Dict = field(default_factory=dict)
    # bridges: extra topology edges in the GFA end convention (undirected end pairs a < b) for junctions the
    # k=119 graph lost (overlaps.find_bridges); br_ovl = their exact overlap (bp), spliced away like the k-1 of a
    # GFA edge.  Empty unless attach_bridges() was called.
    br_a: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int64))
    br_b: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int64))
    br_ovl: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int32))
    _br_join: Optional[Dict] = field(default=None, repr=False, compare=False)

    # ---- helpers -------------------------------------------------------
    def seq(self, u: int) -> bytes:
        return self.seq_buf[self.seq_off[u]:self.seq_off[u + 1]].tobytes()

    def oriented_seq(self, u: int, plus: bool) -> bytes:
        s = self.seq(u)
        return s if plus else revcomp(s)

    @property
    def depth(self) -> np.ndarray:
        return self.y / np.maximum(self.E, 1e-6)

    def attach_bridges(self, a: np.ndarray, b: np.ndarray, ovl: np.ndarray) -> None:
        """Replace the bridge set (end pairs, stored a < b) with exact overlaps ovl."""
        a = np.asarray(a, np.int64)
        b = np.asarray(b, np.int64)
        self.br_a, self.br_b = np.minimum(a, b), np.maximum(a, b)
        self.br_ovl = np.asarray(ovl, np.int32)
        self._br_join = None
        self.meta["n_bridges"] = int(len(self.br_a))

    def without_bridges(self) -> "Graph":
        """The GFA-only topology (self if no bridges are attached); arrays are shared."""
        if len(self.br_a) == 0:
            return self
        import dataclasses
        return dataclasses.replace(self, meta=dict(self.meta), br_a=np.zeros(0, np.int64), br_b=np.zeros(0, np.int64),
                                   br_ovl=np.zeros(0, np.int32), _br_join=None)

    def join_overlap(self, leave: int, enter: int) -> int:
        """Overlap (bp) of the step leaving end `leave` into end `enter`: a bridge's own exact overlap, else k-1
        (GFA edges and non-edges)."""
        if len(self.br_a) == 0:
            return self.k - 1
        if self._br_join is None:
            jd = {}
            for x, y, o in zip(self.br_a.tolist(), self.br_b.tolist(), self.br_ovl.tolist()):
                jd[(x, y)] = jd[(y, x)] = int(o)
            self._br_join = jd
        return self._br_join.get((int(leave), int(enter)), self.k - 1)

    def topo_edges(self, include_bridges: bool = True):
        """Undirected end pairs of the topology: GFA (k-1 overlap) edges + optional sub-k bridges."""
        if include_bridges and len(self.br_a):
            return np.concatenate([self.gfa_a, self.br_a]), np.concatenate([self.gfa_b, self.br_b])
        return self.gfa_a, self.gfa_b

    def end_adjacency(self, include_bridges: bool = True):
        """CSR over 2n ends of topology neighbours: (ptr[2n+1], nbr[2m]) both directions, sorted."""
        ga, gb = self.topo_edges(include_bridges)
        a = np.concatenate([ga, gb])
        b = np.concatenate([gb, ga])
        # self-loops on the same end appear twice; keep (harmless for degree, dedup here)
        o = np.lexsort((b, a))
        a, b = a[o], b[o]
        keep = np.ones(len(a), bool)
        keep[1:] = (a[1:] != a[:-1]) | (b[1:] != b[:-1])
        a, b = a[keep], b[keep]
        ptr = np.zeros(2 * self.n + 1, np.int64)
        np.add.at(ptr, a + 1, 1)
        return np.cumsum(ptr), b

    def degrees(self, include_bridges: bool = True):
        ptr, _ = self.end_adjacency(include_bridges)
        d = np.diff(ptr)
        return d[0::2], d[1::2]   # left-degree, right-degree per unitig

    def link_table(self):
        """c37: every read-pair link row of unitig_links.tsv between two different unitigs, pooled over samples, with
        count w = max(total_links, pe95_total): the k-mer mapper's links (total_links) and the 95 %-id aligner's
        (pe95, the only ones pe_w keeps on pe95 tiers; its 75 bp edge trim misses most pairs that cross a junction
        between two short unitigs).  Returns (ea, eb, w, other, other_w): the rows between two loaded unitigs as dense
        end pairs ea < eb (sorted by ea * 2n + eb, one row per pair) with their count w (float64); other[e] / other_w[e]
        = number / summed count of the link rows from loaded end e to unitigs that are not loaded (isolated sub-200 bp
        unitigs).  Read once per graph (cached on the object); the file is a graph input (GRAPH_INPUTS)."""
        if getattr(self, "_link_table", None) is not None:
            return self._link_table
        p = Path(self.src) / "unitig_links.tsv"
        import pandas as pd
        head = pd.read_csv(p, sep="\t", nrows=0).columns
        use = ["u_a", "side_a", "u_b", "side_b", "total_links"] + (["pe95_total"] if "pe95_total" in head else [])
        lk = _read_tsv(p, usecols=use)
        ua = lk["u_a"].map(_uid).to_numpy(np.int64)
        ub = lk["u_b"].map(_uid).to_numpy(np.int64)
        tot = lk["total_links"].to_numpy(np.float64)
        p95 = lk["pe95_total"].to_numpy(np.float64) if "pe95_total" in lk else np.zeros(len(lk))
        w = np.fmax(tot, p95)
        keep = (ua != ub) & (w > 0)
        ua, ub, w = ua[keep], ub[keep], w[keep]
        sa = lk["side_a"].to_numpy(np.int64)[keep]
        sb = lk["side_b"].to_numpy(np.int64)[keep]
        da = np.searchsorted(self.uid, ua)
        db = np.searchsorted(self.uid, ub)
        oka = (da < self.n) & (self.uid[np.minimum(da, self.n - 1)] == ua)
        okb = (db < self.n) & (self.uid[np.minimum(db, self.n - 1)] == ub)
        ea = np.where(oka, 2 * da + sa, -1)
        eb = np.where(okb, 2 * db + sb, -1)
        other = (np.bincount(ea[oka & ~okb], minlength=2 * self.n)
                 + np.bincount(eb[okb & ~oka], minlength=2 * self.n)).astype(np.int64)
        other_w = (np.bincount(ea[oka & ~okb], w[oka & ~okb], minlength=2 * self.n)
                   + np.bincount(eb[okb & ~oka], w[okb & ~oka], minlength=2 * self.n))
        both = oka & okb
        a, b, w = np.minimum(ea[both], eb[both]), np.maximum(ea[both], eb[both]), w[both]
        # one row per end pair (a < b); a pair listed twice keeps its larger count
        key = a * (2 * self.n) + b
        o = np.lexsort((-w, key))
        key, w = key[o], w[o]
        first = np.ones(len(key), bool)
        first[1:] = key[1:] != key[:-1]
        key, w = key[first], w[first]
        self._link_table = (key // (2 * self.n), key % (2 * self.n), w, other, other_w)
        return self._link_table


def _uid(s: str) -> int:
    return int(s[1:]) if s[0] == "u" else int(s)


def _parse_gfa(path: Path, active_min_len: int = 0):
    """Returns dense-indexed arrays. Dense index = rank of numeric unitig id (ids may be sparse).
    When active_min_len > 0, drops ONLY isolated (GFA-degree-0) unitigs shorter than active_min_len
    (100% lossless on every connected unitig of any length and every unitig >= active_min_len)."""
    ids: List[int] = []
    lens: List[int] = []
    chunks: List[bytes] = []
    la: List[int] = []
    lb: List[int] = []
    k_cigar = None
    n_raw = 0
    if active_min_len > 0:
        gfa_uids = set()
        with open(path, "rb") as f:
            for line in f:
                if line[:1] == b"L":
                    p = line.rstrip(b"\r\n").split(b"\t")
                    a = _uid(p[1].decode()); oa = p[2]
                    b = _uid(p[3].decode()); ob = p[4]
                    gfa_uids.add(a); gfa_uids.add(b)
                    la.append(2 * a + 1 if oa == b"+" else 2 * a)
                    lb.append(2 * b if ob == b"+" else 2 * b + 1)
                    if k_cigar is None and len(p) > 5 and p[5].endswith(b"M"):
                        k_cigar = int(p[5][:-1]) + 1
        with open(path, "rb") as f:
            for line in f:
                if line[:1] == b"S":
                    n_raw += 1
                    p = line.rstrip(b"\r\n").split(b"\t")
                    sq = p[2]
                    u = _uid(p[1].decode())
                    if len(sq) >= active_min_len or u in gfa_uids:
                        ids.append(u)
                        lens.append(len(sq))
                        chunks.append(sq)
    else:
        with open(path, "rb") as f:
            for line in f:
                c = line[:1]
                if c == b"S":
                    n_raw += 1
                    p = line.rstrip(b"\r\n").split(b"\t")
                    ids.append(_uid(p[1].decode()))
                    sq = p[2]
                    lens.append(len(sq))
                    chunks.append(sq)
                elif c == b"L":
                    p = line.rstrip(b"\r\n").split(b"\t")
                    a = _uid(p[1].decode()); oa = p[2]
                    b = _uid(p[3].decode()); ob = p[4]
                    la.append(2 * a + 1 if oa == b"+" else 2 * a)
                    lb.append(2 * b if ob == b"+" else 2 * b + 1)
                    if k_cigar is None and len(p) > 5 and p[5].endswith(b"M"):
                        k_cigar = int(p[5][:-1]) + 1
    ids_a = np.asarray(ids, np.int64)
    order = np.argsort(ids_a, kind="stable")
    uid = ids_a[order]
    if len(uid) > 1 and np.any(uid[1:] == uid[:-1]):
        raise ValueError("duplicate unitig ids in GFA")
    n = len(uid)
    chunks = [chunks[i] for i in order]
    length = np.asarray(lens, np.int32)[order]
    seq_off = np.zeros(n + 1, np.int64)
    seq_off[1:] = np.cumsum(length)
    seq_buf = np.frombuffer(b"".join(chunks), np.uint8).copy()
    if la:
        a = remap_ends(np.asarray(la, np.int64), uid)
        b = remap_ends(np.asarray(lb, np.int64), uid)
        lo = np.minimum(a, b); hi = np.maximum(a, b)
        key = np.unique(lo * (2 * n + 1) + hi)
        ga, gb = key // (2 * n + 1), key % (2 * n + 1)
    else:
        ga = gb = np.zeros(0, np.int64)
    return n, n_raw, uid, length, seq_off, seq_buf, ga, gb, k_cigar


def remap_ends(e_orig: np.ndarray, uid: np.ndarray) -> np.ndarray:
    u = e_orig // 2
    d = np.searchsorted(uid, u)
    if np.any(d >= len(uid)) or np.any(uid[np.minimum(d, len(uid) - 1)] != u):
        raise ValueError("end references unknown unitig id")
    return 2 * d + (e_orig % 2)


def remap_uids(u_orig: np.ndarray, uid: np.ndarray) -> np.ndarray:
    d = np.searchsorted(uid, u_orig)
    if np.any(d >= len(uid)) or np.any(uid[np.minimum(d, len(uid) - 1)] != u_orig):
        raise ValueError("reference to unknown unitig id")
    return d


def _read_tsv(path: Path, usecols=None):
    import pandas as pd
    return pd.read_csv(path, sep="\t", engine="c", low_memory=False, usecols=usecols)


def _save_graph_cache(g: Graph, cache: Path) -> None:
    assert_writable(cache)
    cache.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache.with_name(cache.name + f".tmp{os.getpid()}.npz")
    np.savez(tmp, uid=g.uid, length=g.length, seq_off=g.seq_off, seq_buf=g.seq_buf, y=g.y, E=g.E,
             kmer_cov=g.kmer_cov, reads=g.reads, gfa_a=g.gfa_a, gfa_b=g.gfa_b, pe_a=g.pe_a, pe_b=g.pe_b,
             pe_w=g.pe_w, bub_left=g.bub_left, bub_right=g.bub_right, bub_v1=g.bub_v1, bub_v2=g.bub_v2,
             bub_gnb=g.bub_gnb, bub_class=g.bub_class, meta=np.array(json.dumps(g.meta)))
    os.replace(tmp, cache)
    enforce_cache_cap(cache_root=CACHE_ROOT, protect=(cache,))


def load_graph(graph_dir: str | Path, name: Optional[str] = None, use_cache: bool = True,
               verbose: bool = True, active_min_len: int = 0, backend: Optional[str] = None) -> Graph:
    """Cache: CACHE_ROOT/<name>/graph_<sig16>_a<active_min_len>_gv<GRAPH_CACHE_VERSION>_<codekey16>.npz, keyed by
    the SHA-256 table of every loader input (source_signature) AND graph_code_key() (cache version + graph.py +
    libbm_onephase), so different graphs or parser code never share an entry.  Pre-c10 path-keyed entries
    (<name>/graph.npz) and entries without a code key are never read; a graph without a matching entry is parsed
    from its directory."""
    gdir = Path(graph_dir)
    name = name or gdir.name
    if not (gdir / "unitig_graph.gfa").is_file():
        raise FileNotFoundError(f"no unitig_graph.gfa in {gdir}")
    srcsig = {p: (gdir / p).stat().st_mtime for p in ("unitig_graph.gfa", "unitig_prof.tsv", "unitig_links.tsv")
              if (gdir / p).exists()}
    t0 = time.time()
    sig = source_signature(gdir) if use_cache else {"files": {}, "sig": ""}
    src_real = os.path.realpath(gdir)
    rust = _rb.use_rust(backend)
    gck = graph_code_key(backend="rust" if rust else "python")
    cache = (CACHE_ROOT / name /
             f"graph_{sig['sig'][:16]}_a{int(active_min_len)}_gv{GRAPH_CACHE_VERSION}_{gck['key'][:16]}.npz")
    if use_cache:
        hit = None
        if cache.exists():
            z = np.load(cache, allow_pickle=False)
            meta = json.loads(str(z["meta"]))
            if (meta.get("src_sha256") == sig["files"] and int(meta.get("active_min_len", 0)) == int(active_min_len)
                    and int(meta.get("graph_cache_version", 0)) == GRAPH_CACHE_VERSION
                    and meta.get("graph_cache_key") == gck["key"]):
                hit = "hit"
        if hit:
            touch_cache_entry(cache)
            meta.update(src=str(gdir), src_realpath=src_real, src_sha256=sig["files"], src_sig=sig["sig"])
            g = Graph(name=name, src=str(gdir), k=meta["k"], S=meta["S"], n=meta["n"],
                      uid=z["uid"], length=z["length"], seq_off=z["seq_off"], seq_buf=z["seq_buf"], y=z["y"], E=z["E"],
                      kmer_cov=z["kmer_cov"], reads=z["reads"], gfa_a=z["gfa_a"], gfa_b=z["gfa_b"],
                      pe_a=z["pe_a"], pe_b=z["pe_b"], pe_w=z["pe_w"], pe_kind=meta["pe_kind"],
                      insert_med=meta["insert_med"], mean_rl=meta["mean_rl"], bub_left=z["bub_left"],
                      bub_right=z["bub_right"], bub_v1=z["bub_v1"], bub_v2=z["bub_v2"], bub_gnb=z["bub_gnb"],
                      bub_class=z["bub_class"], meta=meta)
            if verbose:
                print(f"[graph] {name}: cache {hit} n={g.n} gfa={len(g.gfa_a)} pe={len(g.pe_a)} sig={sig['sig'][:16]} "
                      f"key={gck['key'][:16]} src={gdir} ({time.time()-t0:.1f}s)")
            return g

    if rust:
        d = _rb.rust_load_graph_dir(gdir, active_min_len=active_min_len)
        meta = {"src": str(gdir), "srcsig": srcsig, "k": d["k"], "S": d["S"], "n": d["n"], "n_raw": d["n_raw"],
                "active_min_len": int(active_min_len), "pe_kind": d["pe_kind"],
                "insert_med": d["insert_med"], "mean_rl": d["mean_rl"],
                "k_cigar": d["k_cigar"], "n_link_dropped_unknown_uid": d["n_link_dropped"],
                "src_realpath": src_real, "src_sha256": sig["files"], "src_sig": sig["sig"],
                "graph_cache_version": GRAPH_CACHE_VERSION, "graph_cache_key": gck["key"],
                "graph_code_key_components": gck["components"], "backend": "rust"}
        g = Graph(name=name, src=str(gdir), k=d["k"], S=d["S"], n=d["n"], uid=d["uid"], length=d["length"],
                  seq_off=d["seq_off"], seq_buf=d["seq_buf"], y=d["y"], E=d["E"], kmer_cov=d["kmer_cov"],
                  reads=d["reads"], gfa_a=d["gfa_a"], gfa_b=d["gfa_b"], pe_a=d["pe_a"], pe_b=d["pe_b"],
                  pe_w=d["pe_w"], pe_kind=d["pe_kind"], insert_med=d["insert_med"], mean_rl=d["mean_rl"],
                  bub_left=d["bub_left"], bub_right=d["bub_right"], bub_v1=d["bub_v1"], bub_v2=d["bub_v2"],
                  bub_gnb=d["bub_gnb"], bub_class=d["bub_class"], meta=meta)
        if use_cache:
            _save_graph_cache(g, cache)
        if verbose:
            print(f"[graph] {name}: parsed[rust] n={d['n']}/{d['n_raw']} (act>={active_min_len}) k={d['k']} S={d['S']} "
                  f"gfa={len(d['gfa_a'])} pe={len(d['pe_a'])}({d['pe_kind']}) bub={len(d['bub_left'])} "
                  f"sig={sig['sig'][:16]} src={gdir} ({time.time()-t0:.2f}s)")
        return g

    mm = json.loads((gdir / "m0_meta.json").read_text()) if (gdir / "m0_meta.json").exists() else {}
    n, n_raw, uid, length, seq_off, seq_buf, gfa_a, gfa_b, k_cig = _parse_gfa(
        gdir / "unitig_graph.gfa", active_min_len=active_min_len)
    k = int(mm.get("k") or k_cig or 0)
    S = int(mm.get("nsamples") or 1)

    prof_cols = (["unitig_id", "len", "kmer_cov"]
                 + [f"reads_s{s}" for s in range(S)]
                 + [f"touch_reads_s{s}" for s in range(S)]
                 + [f"touch_depth_s{s}" for s in range(S)])
    prof = _read_tsv(gdir / "unitig_prof.tsv", usecols=prof_cols)
    uidx = prof["unitig_id"].map(_uid).to_numpy(np.int64)
    if active_min_len > 0:
        keep_p = np.isin(uidx, uid)
        prof = prof[keep_p].reset_index(drop=True)
        uidx = uidx[keep_p]
    o = np.argsort(uidx, kind="stable")
    if not np.array_equal(uidx[o], uid):
        raise ValueError("prof unitig ids != GFA unitig ids")
    prof = prof.iloc[o].reset_index(drop=True)
    if not np.array_equal(prof["len"].to_numpy(), length):
        raise ValueError("prof len != GFA len")
    y = np.stack([prof[f"touch_reads_s{s}"].to_numpy(np.float64) for s in range(S)], 1)
    td = np.stack([prof[f"touch_depth_s{s}"].to_numpy(np.float64) for s in range(S)], 1)
    reads = np.stack([prof[f"reads_s{s}"].to_numpy(np.float64) for s in range(S)], 1)
    # exposure: touch_depth = touch_reads / E. Recover E where defined; else model it.
    with np.errstate(divide="ignore", invalid="ignore"):
        Eobs = np.where(td > 0, y / td, np.nan)
    rl = np.asarray(mm.get("mean_rl") or [150.0] * S, np.float64)
    Lplus = length[:, None].astype(np.float64) + rl[None, :] - 1.0
    ratio = np.nanmedian(Eobs / Lplus, axis=0)
    ratio = np.where(np.isfinite(ratio), ratio, 1.0 / rl)
    Emod = Lplus * ratio[None, :]
    E = np.where(np.isfinite(Eobs), Eobs, Emod)
    kmer_cov = prof["kmer_cov"].to_numpy(np.float64)

    links = _read_tsv(gdir / "unitig_links.tsv")
    ua_o = links["u_a"].map(_uid).to_numpy(np.int64); ub_o = links["u_b"].map(_uid).to_numpy(np.int64)
    okl = np.isin(ua_o, uid) & np.isin(ub_o, uid)
    n_link_dropped = int((~okl).sum())
    links = links[okl].reset_index(drop=True)
    pa = 2 * remap_uids(ua_o[okl], uid) + links["side_a"].to_numpy(np.int64)
    pb = 2 * remap_uids(ub_o[okl], uid) + links["side_b"].to_numpy(np.int64)
    if S == 1:
        pe95 = links[["pe95_s0"]].to_numpy(np.float64) if "pe95_s0" in links else links[["pe95_total"]].to_numpy(np.float64)
        tot = links[["links_s0"]].to_numpy(np.float64) if "links_s0" in links else links[["total_links"]].to_numpy(np.float64)
    else:
        pe95 = links[[f"pe95_s{s}" for s in range(S)]].to_numpy(np.float64)
        tot = links[[f"links_s{s}" for s in range(S)]].to_numpy(np.float64)
    if pe95.sum() > 0:
        pe_w, pe_kind = pe95, "pe95"
    else:
        pe_w, pe_kind = tot, "total_links"
    keep = pe_w.sum(1) > 0
    pa, pb, pe_w = pa[keep], pb[keep], pe_w[keep]
    lo = np.minimum(pa, pb); hi = np.maximum(pa, pb)
    o = np.lexsort((hi, lo))
    pa, pb, pe_w = lo[o], hi[o], pe_w[o]

    # bubbles
    bl = gdir / "bubbles_lrt.tsv"
    if bl.exists():
        b = _read_tsv(bl)
        if len(b):
            okb = np.ones(len(b), bool)
            for f in ("left_uid", "right_uid", "v1", "v2"):
                okb &= np.isin(b[f].map(_uid).to_numpy(np.int64), uid)
            b = b[okb].reset_index(drop=True)
        if len(b):
            bub_left = remap_uids(b["left_uid"].map(_uid).to_numpy(np.int64), uid)
            bub_right = remap_uids(b["right_uid"].map(_uid).to_numpy(np.int64), uid)
            bub_v1 = remap_uids(b["v1"].map(_uid).to_numpy(np.int64), uid)
            bub_v2 = remap_uids(b["v2"].map(_uid).to_numpy(np.int64), uid)
            bub_gnb = b["g_nb"].to_numpy(np.float32)
            bub_class = b["class"].astype(str).to_numpy().astype("<U16")
        else:
            bub_left = bub_right = bub_v1 = bub_v2 = np.zeros(0, np.int64)
            bub_gnb = np.zeros(0, np.float32); bub_class = np.zeros(0, "<U16")
    elif (gdir / "bubbles.tsv").exists():
        b = _read_tsv(gdir / "bubbles.tsv")
        b = b[b["n_branches"] == 2]
        if len(b):
            br = b["branch_uids"].str.split(";", expand=True)
            okb = (np.isin(b["left_uid"].map(_uid).to_numpy(np.int64), uid)
                   & np.isin(b["right_uid"].map(_uid).to_numpy(np.int64), uid)
                   & np.isin(br[0].map(_uid).to_numpy(np.int64), uid)
                   & np.isin(br[1].map(_uid).to_numpy(np.int64), uid))
            b = b[okb]; br = br[okb]
        if len(b):
            bub_left = remap_uids(b["left_uid"].map(_uid).to_numpy(np.int64), uid)
            bub_right = remap_uids(b["right_uid"].map(_uid).to_numpy(np.int64), uid)
            bub_v1 = remap_uids(br[0].map(_uid).to_numpy(np.int64), uid)
            bub_v2 = remap_uids(br[1].map(_uid).to_numpy(np.int64), uid)
            bub_gnb = np.full(len(b), np.nan, np.float32)
            bub_class = np.full(len(b), "UNK", "<U16")
        else:
            bub_left = bub_right = bub_v1 = bub_v2 = np.zeros(0, np.int64)
            bub_gnb = np.zeros(0, np.float32); bub_class = np.zeros(0, "<U16")
    else:
        bub_left = bub_right = bub_v1 = bub_v2 = np.zeros(0, np.int64)
        bub_gnb = np.zeros(0, np.float32); bub_class = np.zeros(0, "<U16")

    meta = {"src": str(gdir), "srcsig": srcsig, "k": k, "S": S, "n": n, "n_raw": n_raw,
            "active_min_len": int(active_min_len), "pe_kind": pe_kind,
            "insert_med": list(mm.get("insert_med") or []), "mean_rl": list(mm.get("mean_rl") or []),
            "k_cigar": k_cig, "n_link_dropped_unknown_uid": n_link_dropped,
            "src_realpath": src_real, "src_sha256": sig["files"], "src_sig": sig["sig"],
            "graph_cache_version": GRAPH_CACHE_VERSION, "graph_cache_key": gck["key"],
            "graph_code_key_components": gck["components"]}
    g = Graph(name=name, src=str(gdir), k=k, S=S, n=n, uid=uid, length=length, seq_off=seq_off, seq_buf=seq_buf,
              y=y.astype(np.float32), E=E.astype(np.float32), kmer_cov=kmer_cov.astype(np.float32),
              reads=reads.astype(np.float32), gfa_a=gfa_a, gfa_b=gfa_b, pe_a=pa, pe_b=pb,
              pe_w=pe_w.astype(np.float32), pe_kind=pe_kind, insert_med=meta["insert_med"],
              mean_rl=meta["mean_rl"], bub_left=bub_left, bub_right=bub_right, bub_v1=bub_v1, bub_v2=bub_v2,
              bub_gnb=bub_gnb, bub_class=bub_class, meta=meta)
    if use_cache:
        _save_graph_cache(g, cache)
    if verbose:
        print(f"[graph] {name}: parsed n={n}/{n_raw} (act>={active_min_len}) k={k} S={S} gfa={len(gfa_a)} "
              f"pe={len(pa)}({pe_kind}) bub={len(bub_left)} sig={sig['sig'][:16]} src={gdir} ({time.time()-t0:.1f}s)")
    return g


_DATA = os.environ.get("BM_DATA_DIR", "data")
DATASETS = {
    "xk_micro_S1": os.path.join(_DATA, "runs/v3_strains/xk_micro_S1"),
    "tiny_4s": os.path.join(_DATA, "runs/bm_graph_unified/tiny_4s"),
    "cook2024": os.path.join(_DATA, "runs/weird_life/v3_cook2024_phage15/v3_graph"),
    "xk_micro_S4": os.path.join(_DATA, "runs/v3_strains/xk_micro_S4"),
}

WILD15_ROOT = Path(_DATA) / "dm_runs/v3_wild15_k1"
# pure bm-graph 718c11c1 rebuilds of the wild15 cohorts whose k1 graph was built by another binary (the official
# v3 baseline).  alberta / arctic link back to k1; loki / richmond are
# rebuilt (same unitigs and GFA edges, different read-pair links and interior read counts).
CLEAN4_ROOT = Path(_DATA) / "dm_runs/v3_wild15_k1_clean4"
WILD15_COHORTS = (
    "alberta_lichen_holobiont",
    "arctic_seawater_asgard2017",
    "florida_coral_holobiont",
    "greenland_cryoconite",
    "japanese_hot_springs",
    "loki_ossiferum_asgard",
    "lonar_soda_lake",
    "lost_city_vent",
    "okinawa_sponge_holobiont",
    "okinawa_vent_biofilm",
    "queensland_termite_mound",
    "reims_cave_biofilm",
    "richmond_amd_ph1",
    "shimokita_deep_subseafloor",
    "wa_hypersaline_brine",
)


def wild15_graph_dir(cohort: str, roots: Tuple[Path, Path] = (CLEAN4_ROOT, WILD15_ROOT)) -> Path:
    """The cohort's frozen v3 graph: the clean4 rebuild whenever it has a unitig_graph.gfa, else v3_wild15_k1."""
    for root in roots:
        d = Path(root) / cohort / "v3_graph"
        if (d / "unitig_graph.gfa").is_file():
            return d
    raise FileNotFoundError(f"no v3_graph for wild15 cohort {cohort!r} under {[str(r) for r in roots]}")


def load_named(name: str, **kw) -> Graph:
    kw.setdefault("active_min_len", 200)
    if name in DATASETS:
        return load_graph(DATASETS[name], name=name, **kw)
    cohort = name.split("/", 1)[1] if name.startswith("wild15/") else name
    if cohort in WILD15_COHORTS:
        kw.setdefault("active_min_len", 200)
        return load_graph(wild15_graph_dir(cohort), name=f"wild15_{cohort}", **kw)
    gp = Path(name)
    if gp.is_absolute() and (gp / "unitig_graph.gfa").is_file():
        # any other bm-graph directory (c18: external benchmarks) loads like a real cohort (the wild15 rule)
        kw.setdefault("active_min_len", 200)
        return load_graph(gp, name=f"ext_{gp.name}", **kw)
    raise KeyError(f"unknown dataset/cohort: {name!r}")


if __name__ == "__main__":
    import sys
    for nm in sys.argv[1:] or ["tiny_4s"]:
        g = load_named(nm)
        dl, dr = g.degrees()
        print(nm, "len>=200:", int((g.length >= 200).sum()), "bp:", int(g.length.sum()),
              "deg0 both:", int(((dl == 0) & (dr == 0)).sum()), "k", g.k, "kcig", g.meta.get("k_cigar"))
