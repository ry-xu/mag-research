"""opus_onephase.alleles -- read-backed minor-strain allele recall on copy-shared stems.

A copy-shared stem u (membership pair {A, B}) is spelled by the assembler's consensus, i.e. the allele of the
locally dominant strain.  Where the minor strain differs but its own allele path never reached the graph (low
pooled k-mer coverage at large k: tiny_4s g26 at 8x pooled, k=119 has ~1 in 8 of its SNP alleles assembled as
bubbles), the shared stem carries the major allele and B's copy would be a chimeric consensus.

The reads still carry B's allele.  For every copy-shared stem we place reads competitively (exact canonical k-mer
hits propose ungapped placements on the stems AND on every other unitig of the forked-sister polymers; a read counts
only where it fits best), count per-sample base mismatches, and call an alternative base x at position p as B's (or A's) allele when its per-sample
read support follows that strain's share of the stem's flow,

    c_xs ~ Binom(n_s, f_s),   f_s = lam_minor,s / (lam_A,s + lam_B,s)        (multi-sample trajectory)

against sequencing error c_xs ~ Binom(n_s, eps) and against a constant-fraction foreign source (repeat / paralog,
c_xs ~ Binom(n_s, q)).  Each polymer's copy of the stem is then spelled with its own alleles.  Pure function of reads
+ unitig sequences + the solved memberships/depths: no truth, no markers.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numba as nb
import numpy as np

_LUT = np.full(256, 4, np.uint8)
for _c, _v in zip(b"ACGTacgt", (0, 1, 2, 3, 0, 1, 2, 3)):
    _LUT[_c] = _v
_BASES = np.frombuffer(b"ACGT", np.uint8)


@nb.njit(cache=True)
def _hash64(x):
    x ^= x >> np.uint64(33)
    x *= np.uint64(0xFF51AFD7ED558CCD)
    x ^= x >> np.uint64(33)
    x *= np.uint64(0xC4CEB9FE1A85EC53)
    x ^= x >> np.uint64(33)
    return x


@nb.njit(cache=True)
def _build_index(tseq, tid, k, tab_bits):
    """Open-addressing canonical k-mer -> (target pos << 1 | fwd_is_canonical); repeated k-mers -> -1."""
    size = np.int64(1) << tab_bits
    mask = np.uint64(size - 1)
    keys = np.zeros(size, np.uint64)
    vals = np.full(size, -2, np.int64)          # -2 empty, -1 ambiguous
    kmask = (np.uint64(1) << np.uint64(2 * k)) - np.uint64(1)
    shift = np.uint64(2 * (k - 1))
    n = tseq.shape[0]
    fw = np.uint64(0)
    rc = np.uint64(0)
    valid = 0
    for i in range(n):
        c = tseq[i]
        if c > 3 or (i > 0 and tid[i] != tid[i - 1]):
            valid = 0
            fw = np.uint64(0)
            rc = np.uint64(0)
            if c > 3:
                continue
        fw = ((fw << np.uint64(2)) | np.uint64(c)) & kmask
        rc = (rc >> np.uint64(2)) | (np.uint64(3 - c) << shift)
        valid += 1
        if valid < k:
            continue
        p = i - k + 1
        if fw <= rc:
            key = fw
            sb = 1
        else:
            key = rc
            sb = 0
        h = _hash64(key) & mask
        while True:
            if vals[h] == -2:
                keys[h] = key
                vals[h] = (np.int64(p) << 1) | sb
                break
            if keys[h] == key:
                vals[h] = -1
                break
            h = (h + np.uint64(1)) & mask
    return keys, vals


@nb.njit(cache=True)
def _lookup(keys, vals, key, mask):
    h = _hash64(key) & mask
    while True:
        v = vals[h]
        if v == -2:
            return np.int64(-2)
        if keys[h] == key:
            return v
        h = (h + np.uint64(1)) & mask


@nb.njit(cache=True, inline="always")
def _place_score(rd, L, t0, t1, off0, rev, tseq, k):
    """Ungapped placement of read rd on target slice [t0, t1): read position q -> off0 + q (fwd) / off0 - q (rev).
    Returns (score = matches - 4 * mismatches, n_mismatch, lo, hi)."""
    m = 0
    mm = 0
    lo = np.int64(1) << 60
    hi = np.int64(-1)
    for q in range(L):
        tp = off0 - q if rev else off0 + q
        if tp < t0 or tp >= t1:
            continue
        c = rd[q]
        if c > 3:
            continue
        if rev:
            c = 3 - c
        if tp < lo:
            lo = tp
        if tp > hi:
            hi = tp
        if c == tseq[tp]:
            m += 1
        else:
            mm += 1
    return m - 4 * mm, mm, lo, hi


@nb.njit(cache=True, nogil=True)
def _scan_buffer(buf, lut, keys, vals, tseq, tid, toff, n_tgt, k, stride, max_mm, min_ov, s, cov_diff, alt):
    """Parse FASTQ bytes (4-line records).  Every unique canonical k-mer hit (every `stride` positions) proposes an
    ungapped placement on an indexed unitig; the read goes to its best-scoring placement (matches - 4 mismatches,
    ties dropped as ambiguous) and is counted only if that placement lies on a target unitig (index t < n_tgt).
    Competitor unitigs (the other strains' own copies) thereby keep their reads off the copy-shared stems."""
    mask = np.uint64(vals.shape[0] - 1)
    kmask = (np.uint64(1) << np.uint64(2 * k)) - np.uint64(1)
    shift = np.uint64(2 * (k - 1))
    n = buf.shape[0]
    line = 0
    i = 0
    nread = 0
    nmap = 0
    MAXC = 8
    rd = np.empty(1024, np.uint8)
    c_t = np.empty(MAXC, np.int64)
    c_off = np.empty(MAXC, np.int64)
    c_rev = np.empty(MAXC, np.bool_)
    while i < n:
        j = i
        while j < n and buf[j] != 10:
            j += 1
        if line % 4 == 1:
            L = j - i
            if L > 1024:
                L = 1024
            for q in range(L):
                rd[q] = lut[buf[i + q]]
            nread += 1
            # ---- candidate placements from unique k-mer hits ----
            nc = 0
            fw = np.uint64(0)
            rc = np.uint64(0)
            valid = 0
            for q in range(L):
                c = rd[q]
                if c > 3:
                    valid = 0
                    fw = np.uint64(0)
                    rc = np.uint64(0)
                    continue
                fw = ((fw << np.uint64(2)) | np.uint64(c)) & kmask
                rc = (rc >> np.uint64(2)) | (np.uint64(3 - c) << shift)
                valid += 1
                if valid < k:
                    continue
                p0 = q - k + 1
                if (p0 % stride) != 0:
                    continue
                if fw <= rc:
                    key = fw
                    rb = 1
                else:
                    key = rc
                    rb = 0
                v = _lookup(keys, vals, key, mask)
                if v < 0:
                    continue
                hit = v >> 1
                rev = (v & 1) != rb
                off0 = hit + (p0 + k - 1) if rev else hit - p0
                t = tid[hit]
                dup = False
                for x in range(nc):
                    if c_t[x] == t and c_off[x] == off0 and c_rev[x] == rev:
                        dup = True
                        break
                if not dup and nc < MAXC:
                    c_t[nc] = t
                    c_off[nc] = off0
                    c_rev[nc] = rev
                    nc += 1
            if nc > 0:
                best = -(np.int64(1) << 60)
                bi = -1
                tie = False
                for x in range(nc):
                    t = c_t[x]
                    sc, mm, lo, hi = _place_score(rd, L, toff[t], toff[t + 1], c_off[x], c_rev[x], tseq, k)
                    if hi < 0:
                        continue
                    if sc > best:
                        best = sc
                        bi = x
                        tie = False
                    elif sc == best:
                        tie = True
                if bi >= 0 and not tie and c_t[bi] < n_tgt:
                    t = c_t[bi]
                    t0 = toff[t]
                    t1 = toff[t + 1]
                    sc, mm, lo, hi = _place_score(rd, L, t0, t1, c_off[bi], c_rev[bi], tseq, k)
                    if mm <= max_mm and (hi - lo + 1) >= min_ov:
                        nmap += 1
                        cov_diff[lo, s] += 1
                        cov_diff[hi + 1, s] -= 1
                        rev = c_rev[bi]
                        off0 = c_off[bi]
                        for q in range(L):
                            tp = off0 - q if rev else off0 + q
                            if tp < t0 or tp >= t1:
                                continue
                            c = rd[q]
                            if c > 3:
                                continue
                            if rev:
                                c = 3 - c
                            if c != tseq[tp]:
                                alt[tp, c, s] += 1
        line += 1
        i = j + 1
    return nread, nmap


def _gz_chunks(path: str, chunk: int = 1 << 25):
    """Stream a gz FASTQ as uint8 arrays that each end on a 4-line record boundary (bounded memory)."""
    if not str(path).endswith(".gz"):
        cmd = ["cat", path]                       # plain FASTQ (the provenance locator accepts .fq / .fastq)
    else:
        dec = shutil.which("pigz") or ("/opt/homebrew/bin/pigz" if Path("/opt/homebrew/bin/pigz").is_file() else None)
        cmd = [dec, "-dc", "-p", "1", path] if dec else ["gzip", "-dc", path]
    pr = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    rem = b""
    while True:
        blk = pr.stdout.read(chunk)
        if not blk:
            break
        buf = rem + blk if rem else blk
        n_nl = buf.count(b"\n")
        nrec = n_nl // 4
        if nrec == 0:
            rem = buf
            continue
        pos = len(buf)
        for _ in range(n_nl - 4 * nrec + 1):
            pos = buf.rfind(b"\n", 0, pos)
        cut = pos + 1
        yield np.frombuffer(buf, np.uint8, count=cut)
        rem = buf[cut:]
    if rem.strip():
        yield np.frombuffer(rem if rem.endswith(b"\n") else rem + b"\n", np.uint8)
    if pr.wait() != 0:
        raise subprocess.CalledProcessError(pr.returncode, cmd)


def scan_reads(g, targets: np.ndarray, read_files: Sequence[Tuple[int, str]], k: int = 25, stride: int = 4,
               max_mm: int = 6, min_ov: int = 60, workers: int = 3, others: np.ndarray = None,
               verbose: bool = True):
    """Per-base coverage cov[pos, s] and alt counts alt[pos, base, s] over the concatenated target unitigs.

    others: competitor unitigs (e.g. the other strains' own copies) that are indexed too; a read whose best
    placement is on a competitor is not counted on any target."""
    if max_mm < 0:
        raise ValueError("max_mm must be >= 0")
    t0 = time.time()
    targets = np.asarray(targets, np.int64)
    n_tgt = len(targets)
    others = np.zeros(0, np.int64) if others is None else np.setdiff1d(np.asarray(others, np.int64), targets)
    nodes = np.concatenate([targets, others])
    lens_all = (g.seq_off[nodes + 1] - g.seq_off[nodes]).astype(np.int64)
    toff_all = np.zeros(len(nodes) + 1, np.int64)
    toff_all[1:] = np.cumsum(lens_all)
    tseq_all = np.empty(int(toff_all[-1]), np.uint8)
    for i, u in enumerate(nodes):
        tseq_all[toff_all[i]:toff_all[i + 1]] = _LUT[g.seq_buf[g.seq_off[u]:g.seq_off[u + 1]]]
    tid = np.repeat(np.arange(len(nodes), dtype=np.int64), lens_all)
    tot = int(toff_all[n_tgt])
    tab_bits = max(int(np.ceil(np.log2(max(2 * len(tseq_all), 1024)))), 10)
    keys, vals = _build_index(tseq_all, tid, k, tab_bits)
    files = list(read_files)
    nw = max(1, min(int(workers), len(files)))

    def _work(w):
        cd = np.zeros((tot + 1, g.S), np.int32)
        al = np.zeros((tot, 4, g.S), np.uint32)
        nr_ = nm_ = 0
        for s, path in files[w::nw]:
            for buf in _gz_chunks(path):
                a, b = _scan_buffer(buf, _LUT, keys, vals, tseq_all, tid, toff_all, n_tgt, k, stride, max_mm, min_ov,
                                    int(s), cd, al)
                nr_ += a
                nm_ += b
        return cd, al, nr_, nm_

    with ThreadPoolExecutor(nw) as ex:
        parts = list(ex.map(_work, range(nw)))
    cov_diff = np.zeros((tot + 1, g.S), np.int64)
    alt = np.zeros((tot, 4, g.S), np.int64)
    nr = nm = 0
    for cd, al, a, b in parts:
        cov_diff += cd
        alt += al
        nr += a
        nm += b
    del parts
    cov = np.cumsum(cov_diff[:-1], axis=0).astype(np.int32)
    if verbose:
        print(f"[alleles] scanned {nr} reads, placed {nm} on {n_tgt} stems ({tot/1e6:.2f} Mb; "
              f"{len(others)} competitor unitigs, {(len(tseq_all) - tot)/1e6:.2f} Mb) ({time.time()-t0:.1f}s)", flush=True)
    return tseq_all[:tot], toff_all[:n_tgt + 1], cov, alt


def _binom_ll(c, n, p):
    return c * np.log(p) + (n - c) * np.log(1.0 - p)


def call_alleles(cov, alt, tseq, frac, eps: float = 0.01, min_llr: float = 10.0, min_alt: int = 3):
    """Positions where an alternative base follows a strain's flow share f_s (per position row of frac[S]).

    Three hypotheses per (position, base) with per-sample alt counts c_s of n_s anchored reads:
      H1 strain allele      c_s ~ Binom(n_s, f_s)          (the strain's multi-sample trajectory)
      H0 sequencing error   c_s ~ Binom(n_s, eps)
      H2 foreign source     c_s ~ Binom(n_s, q), q = MLE   (repeat / paralog / third genome: constant fraction)
    Called iff ll(H1) - ll(H0) >= min_llr and ll(H1) > ll(H2) - 1 (H2 pays 1 nat (AIC) for its fitted q; with S = 1
    the trajectory carries no information beyond q).
    frac: float[npos, S] expected share of the strain whose allele we are recalling at each position.
    Returns (pos, base) arrays of called alleles."""
    n_s = cov.astype(np.float64)
    out_p, out_b = [], []
    f = np.clip(frac, 1e-3, 1.0 - 1e-3)
    for b in range(4):
        c = alt[:, b, :].astype(np.float64)
        tot_c = c.sum(1)
        cand = np.flatnonzero((tot_c >= min_alt) & (tseq != b))
        if not len(cand):
            continue
        cc, nn, ff = c[cand], np.maximum(n_s[cand], c[cand]), f[cand]
        l1 = _binom_ll(cc, nn, ff).sum(1)
        l0 = _binom_ll(cc, nn, eps).sum(1)
        q = np.clip(cc.sum(1) / np.maximum(nn.sum(1), 1.0), 1e-3, 1.0 - 1e-3)
        l2 = _binom_ll(cc, nn, q[:, None]).sum(1)
        ok = ((l1 - l0) >= min_llr) & (l1 > l2 - 1.0)
        out_p.append(cand[ok])
        out_b.append(np.full(int(ok.sum()), b, np.uint8))
    if not out_p:
        return np.zeros(0, np.int64), np.zeros(0, np.uint8)
    p = np.concatenate(out_p)
    b = np.concatenate(out_b)
    o = np.argsort(p, kind="stable")
    return p[o], b[o]


# Raw read inputs the unitig graphs were built from (sample order = graph sample columns s0..s{S-1}).
_DATA = os.environ.get("BM_DATA_DIR", "data")
READS = {
    "tiny_4s": os.path.join(_DATA, "bench/tiny/reads"),
    "xk_micro_S4": os.path.join(_DATA, "tiers/T1/xk_micro/S4/reads"),
}


_FQ_RE = re.compile(r"\.(fq|fastq)(\.gz)?$", re.IGNORECASE)
# protected evaluation roots (BM_PROTECTED_READ_ROOTS, os.pathsep-separated path fragments): reads under any of
# them are never opened, whatever a provenance file says
_FORBIDDEN_READ = tuple(t for t in os.environ.get("BM_PROTECTED_READ_ROOTS", "").split(os.pathsep) if t)
_MATE_RE = re.compile(r"(?<![0-9A-Za-z])R?([12])(?=[._])")


def _provenance_read_pairs(graph_src: str) -> List[Tuple[str, str]]:
    """Paired FASTQs the graph builder received, in its sample order, from the graph's build provenance
    (v3_graph.provenance.json: the read arguments of `cmd`, else the `inputs_sha256` keys)."""
    gdir = Path(graph_src)
    for p in (gdir / "v3_graph.provenance.json", gdir.parent / f"{gdir.name}.provenance.json"):
        if not p.is_file():
            continue
        try:
            prov = json.loads(p.read_text())
        except (OSError, ValueError):
            return []
        paths: List[str] = []
        for arg in prov.get("cmd") or []:
            for tok in re.split(r"[,;\s]+", str(arg)):
                if _FQ_RE.search(tok) and tok not in paths:
                    paths.append(tok)
        if not paths:
            paths = [k for k in (prov.get("inputs_sha256") or {}) if _FQ_RE.search(k)]
        pairs = []
        for i in range(0, len(paths) - 1, 2):
            m1, m2 = _MATE_RE.findall(Path(paths[i]).name), _MATE_RE.findall(Path(paths[i + 1]).name)
            if not (m1 and m2 and m1[-1] == "1" and m2[-1] == "2"):
                return []
            pairs.append((paths[i], paths[i + 1]))
        return pairs if 2 * len(pairs) == len(paths) else []
    return []


def default_read_files(tier: str, S: int, graph_src: str = "") -> List[Tuple[int, str]]:
    """Per-sample paired FASTQs [(sample, path), ...] for read-backed allele recall: the DEV registry (READS)
    first, else auto-discovery from the graph's own build provenance (multi-sample cohorts).  [] unless exactly
    S pairs exist on disk -- callers then keep consensus spelling (single-sample cohorts never fork, so they
    never need reads)."""
    d = READS.get(tier)
    if d is not None:
        files = [(s, f"{d}/S{s + 1}_R{r}.fq.gz") for s in range(S) for r in (1, 2)]
    elif graph_src:
        pairs = _provenance_read_pairs(graph_src)
        if len(pairs) != S or any(t in p for pr in pairs for p in pr for t in _FORBIDDEN_READ):
            return []
        files = [(s, p) for s, pr in enumerate(pairs) for p in pr]
    else:
        return []
    return files if all(Path(p).is_file() for _, p in files) else []


def recall_sister_alleles(g, st, labels, sis_keys: np.ndarray, read_files, workers: int = 0,
                          min_llr: float = 10.0, verbose: bool = True) -> Tuple[Dict[int, Dict[int, bytes]], dict]:
    """Spell each forked sister strain's copy of its copy-shared stems with its own read-backed alleles.

    Returns ({label: {unitig: patched forward sequence}}, stats)."""
    stats = {"n_stems": 0, "n_called": 0}
    labels = np.asarray(sorted(set(int(x) for x in labels)), np.int64)
    if len(sis_keys) == 0 or not read_files:
        return {}, stats
    z1, z2 = st.z1, st.z2
    pair = np.flatnonzero((z2 >= 0) & (z2 != z1))
    a, b = z1[pair], z2[pair]
    lo, hi = np.minimum(a, b).astype(np.int64), np.maximum(a, b).astype(np.int64)
    key = lo * 4294967296 + hi
    j = np.minimum(np.searchsorted(sis_keys, key), len(sis_keys) - 1)
    ok = (sis_keys[j] == key) & np.isin(a, labels) & np.isin(b, labels)
    targets = pair[ok]
    if len(targets) == 0:
        return {}, stats
    ta, tb = z1[targets], z2[targets]
    lam = (st.SY + 0.25) / np.maximum(st.SE, 1e-9)
    # competitors: every other unitig of every forked-sister polymer (a third strain's own copy of a stem keeps its
    # reads, so its alleles are never recalled as a sister's)
    sis_labs = np.unique(np.concatenate([sis_keys // 4294967296, sis_keys % 4294967296]))
    others = np.flatnonzero(np.isin(z1, sis_labs) | np.isin(z2, sis_labs))
    eff_w = int(workers) if int(workers) > 0 else max(1, min(int(os.environ.get("BM_ONEPHASE_THREADS", "4")), 6))
    tseq, toff, cov, alt = scan_reads(g, targets, read_files, workers=eff_w, others=others, verbose=verbose)
    lens = np.diff(toff)
    fb = lam[tb] / np.maximum(lam[ta] + lam[tb], 1e-9)           # [ntargets, S] share of z2-polymer
    fpos = np.repeat(fb, lens, axis=0)
    pB, bB = call_alleles(cov, alt, tseq, fpos, min_llr=min_llr)
    pA, bA = call_alleles(cov, alt, tseq, 1.0 - fpos, min_llr=min_llr)
    # a position whose alt is claimed by both polymers (or by one polymer with two bases) is ambiguous -> skip
    allp = np.concatenate([pA, pB])
    up, cnt = np.unique(allp, return_counts=True)
    amb = set(up[cnt > 1].tolist())
    tidx = np.repeat(np.arange(len(targets)), lens)
    out: Dict[int, Dict[int, bytes]] = {}
    for side, pp, bb in ((0, pA, bA), (1, pB, bB)):
        for p, base in zip(pp.tolist(), bb.tolist()):
            if p in amb:
                continue
            t = int(tidx[p])
            u = int(targets[t])
            lab = int(ta[t] if side == 0 else tb[t])
            d = out.setdefault(lab, {})
            if u not in d:
                d[u] = bytearray(g.seq(u))
            d[u][p - int(toff[t])] = int(_BASES[base])
            stats["n_called"] += 1
    stats["n_stems"] = int(len(targets))
    stats["n_patched_stems"] = int(sum(len(d) for d in out.values()))
    if verbose:
        print(f"[alleles] {stats['n_called']} sister alleles recalled on {stats['n_patched_stems']} stem copies "
              f"({len(targets)} copy-shared sister stems)", flush=True)
    return {lab: {u: bytes(s) for u, s in d.items()} for lab, d in out.items()}, stats
