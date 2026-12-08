"""Readout: polymer walks -> kept_bins/*.fa + contigs.paths.tsv + unified_manifest.json.

Input contract (from the engine):
    paths: Dict[str, List[List[Tuple[int, bool]]]]   bin -> list of walks; walk = [(u_dense, plus), ...]
Consecutive steps must be GFA-adjacent (leaving end of step i joins entering end of step i+1) to be spliced
with the (k-1) overlap.  Non-adjacent steps are NEVER papered over with N's: the walk is split into separate
contigs there (honest contig N50).  A walk whose last step is GFA-adjacent to its first (and >= min_circ_bp)
is flagged circular and its terminal (k-1) overlap trimmed.
contigs.paths.tsv format (scorer-compatible): <contig>\t<uid><+|->:<len>:<depth>:<flag>,...   flag 'S' = unitig
used by >1 walk/bin (shared, e.g. repeat / conserved gene), '*' otherwise.
"""
from __future__ import annotations

import json
import os
import subprocess
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from .graph import Graph, assert_writable

Walk = List[Tuple[int, bool]]


# untracked worktree symlinks to shared assets (data, tool venvs) that never make a checkout dirty
REPO_UNTRACKED_OK = ("data", "tools", "bench/.venv", "infra/.venv")


def _repo_dirty(repo: Path, env: dict) -> Tuple[bool, List[str]]:
    """Worktree-wide `git status --porcelain`, ignoring only the untracked asset symlinks REPO_UNTRACKED_OK.
    -> (dirty, first 20 offending porcelain lines)."""
    s = subprocess.run(["git", "status", "--porcelain", "--untracked-files=normal"], cwd=repo, env=env,
                       capture_output=True, text=True, timeout=20)
    if s.returncode != 0:
        return True, [f"git status failed: {s.stderr.strip()[:200]}"]
    bad = [ln for ln in s.stdout.splitlines() if ln.strip()
           and not (ln[:3] == "?? " and ln[3:].rstrip("/") in REPO_UNTRACKED_OK
                    and (repo / ln[3:].rstrip("/")).is_symlink())]
    return bool(bad), bad[:20]


def merge_provenance(start: dict, end: dict) -> dict:
    """Provenance of a whole run: package-scoped git_dirty if the package was dirty at the run's start or end or
    its commit (git_sha) moved; worktree-wide repo_git_dirty likewise with the repo HEAD.  (Start / end snapshots
    cannot see an edit made and reverted in between.)"""
    out = dict(end)
    pkg_moved = start.get("git_sha") != end.get("git_sha")
    repo_moved = start.get("repo_head_sha") != end.get("repo_head_sha")
    out["git_dirty"] = bool(start.get("git_dirty", True) or end.get("git_dirty", True) or pkg_moved)
    out["repo_git_dirty"] = bool(start.get("repo_git_dirty", True) or end.get("repo_git_dirty", True)
                                 or pkg_moved or repo_moved)
    if pkg_moved:
        out["git_sha_at_start"] = start.get("git_sha")
    if repo_moved:
        out["repo_head_sha_at_start"] = start.get("repo_head_sha")
    if start.get("repo_dirty_paths") and not end.get("repo_dirty_paths"):
        out["repo_dirty_paths"] = start["repo_dirty_paths"]
    return out


def _git_provenance() -> dict:
    """Record package-scoped git_sha (so concurrent commits outside opus_onephase never split S8 consensus),
    plus repo_head_sha, package-scoped git_dirty and worktree-wide repo_git_dirty (GIT_OPTIONAL_LOCKS=0)."""
    repo = Path(__file__).resolve().parents[2]
    env = {**os.environ, "GIT_OPTIONAL_LOCKS": "0"}
    out = {"git_sha": "unknown", "repo_head_sha": "unknown", "git_dirty": True, "repo_git_dirty": True}
    try:
        rp = subprocess.run(["git", "log", "-1", "--format=%H", "--", "python/opus_onephase"],
                            cwd=repo, env=env, capture_output=True, text=True, timeout=5)
        rh = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, env=env,
                            capture_output=True, text=True, timeout=5)
        if rh.returncode == 0:
            out["repo_head_sha"] = rh.stdout.strip()
        if rp.returncode == 0 and rp.stdout.strip():
            out["git_sha"] = rp.stdout.strip()
        elif rh.returncode == 0:
            out["git_sha"] = out["repo_head_sha"]
        s = subprocess.run(["git", "status", "--porcelain", "python/opus_onephase"],
                           cwd=repo, env=env, capture_output=True, text=True, timeout=5)
        if s.returncode == 0:
            out["git_dirty"] = bool(s.stdout.strip())
        out["repo_git_dirty"], bad = _repo_dirty(repo, env)
        if bad:
            out["repo_dirty_paths"] = bad
    except Exception:
        pass
    return out


class Adjacency:
    """Topology lookup (GFA k-1 overlaps + bridges) with the exact overlap of every edge (Graph.join_overlap)."""

    def __init__(self, g: Graph):
        n2 = 2 * g.n + 1
        self.n2 = n2
        self.g = g
        ga, gb = g.topo_edges()
        a = np.concatenate([ga, gb]).astype(np.int64)
        b = np.concatenate([gb, ga]).astype(np.int64)
        self.keys = np.unique(a * n2 + b)

    def adjacent(self, e1: int, e2: int) -> bool:
        k = e1 * self.n2 + e2
        i = int(np.searchsorted(self.keys, k))
        return i < len(self.keys) and int(self.keys[i]) == k

    def overlap(self, e1: int, e2: int) -> int:
        """Overlap (bp) of the edge leaving end e1 -> entering end e2 (k-1 for GFA edges)."""
        return self.g.join_overlap(e1, e2)


def leave_end(u: int, plus: bool) -> int:
    return 2 * u + 1 if plus else 2 * u


def enter_end(u: int, plus: bool) -> int:
    return 2 * u if plus else 2 * u + 1


def split_walk(adj: Adjacency, w: Walk) -> List[Walk]:
    if not w:
        return []
    out, cur = [], [w[0]]
    for nxt in w[1:]:
        if adj.adjacent(leave_end(*cur[-1]), enter_end(*nxt)):
            cur.append(nxt)
        else:
            out.append(cur); cur = [nxt]
    out.append(cur)
    return out


def spell(g: Graph, w: Walk, circular: bool, patch: Optional[Dict[int, bytes]] = None) -> str:
    """Splice a GFA/bridge-adjacent walk: exact GFA steps overlap by (k-1), bridges by their own exact overlap
    (Graph.join_overlap).  patch: optional per-bin {unitig: forward sequence} (this polymer's own alleles on
    copy-shared stems); a patched base inside an edge overlap is carried into the spliced contig whichever
    unitig supplies it.  A circular walk drops its closing overlap."""
    if not patch:
        oseq = g.oriented_seq
        jov = g.join_overlap
        u0, p0 = w[0]
        parts = [oseq(u0, p0)]
        pu, pp = u0, p0
        for u, plus in w[1:]:
            ov = jov((pu << 1) + (1 if pp else 0), (u << 1) + (0 if plus else 1))
            s = oseq(u, plus)
            if len(s) > ov:
                parts.append(s[ov:])
            pu, pp = u, plus
        seq = b"".join(parts).decode("ascii")
    else:
        from .graph import revcomp
        out = bytearray()
        for i, (u, plus) in enumerate(w):
            o = g.oriented_seq(u, plus)
            ps = patch.get(u)
            s = o if ps is None else (ps if plus else revcomp(ps))
            if i == 0:
                out += s
                continue
            ov = g.join_overlap(leave_end(*w[i - 1]), enter_end(u, plus))
            n0 = len(out)
            out += s[ov:]
            if ps is not None:
                m = min(ov, len(s))
                for j in range(m):
                    if s[j] != o[j]:
                        out[n0 - ov + j] = s[j]
        if circular:
            # the trimmed tail repeats the head over the closing overlap: carry a recalled allele of the last
            # unitig into the head copy (where the head still holds the first unitig's consensus base)
            ovc = g.join_overlap(leave_end(*w[-1]), enter_end(*w[0]))
            if len(out) > 2 * ovc:
                o0 = g.oriented_seq(*w[0])
                n = len(out)
                for j in range(min(ovc, len(o0))):
                    t = out[n - ovc + j]
                    if t != out[j] and out[j] == o0[j]:
                        out[j] = t
        seq = out.decode("ascii")
    if circular:
        ov = g.join_overlap(leave_end(*w[-1]), enter_end(*w[0]))
        if ov and len(seq) > ov:
            seq = seq[:-ov]
    return seq


def assemble_contigs(g: Graph, adj: Adjacency, walks: List[Walk], *, min_contig_bp: int = 150,
                     min_circ_bp: int = 2000, clean_circular_scraps: bool = True,
                     patch: Optional[Dict[int, bytes]] = None) -> list:
    """Walks -> [(piece, circular, spelled seq)]: split at non-adjacent steps, flag closed circles, drop
    sub-min_contig_bp scraps; a bin that is >=85% closed circles >=15 kb keeps only circles + >=10 kb contigs.
    patch: this polymer's read-backed sister alleles on copy-shared stems (see spell)."""
    contigs = []
    for w in walks:
        for piece in split_walk(adj, w):
            raw_circ = len(piece) >= 1 and adj.adjacent(leave_end(*piece[-1]), enter_end(*piece[0]))
            sq = spell(g, piece, raw_circ, patch)
            circ = raw_circ and len(sq) >= min_circ_bp
            if len(sq) >= min_contig_bp or circ:
                contigs.append((piece, circ, sq))
    bp = sum(len(s) for _, _, s in contigs)
    if clean_circular_scraps and bp > 0:
        circ_bp = sum(len(s) for _, c, s in contigs if c and len(s) >= 15_000)
        if circ_bp >= 0.85 * bp:
            contigs = [(p, c, s) for p, c, s in contigs if c or len(s) >= 10_000]
    return contigs


class _GeomLen:
    """Zero-allocation length proxy for calibration-walk geometry on >=150 kb bins."""
    __slots__ = ("n",)
    def __init__(self, n: int):
        self.n = int(n)
    def __len__(self) -> int:
        return self.n


def _spelled_len(g: Graph, w: Walk, circular: bool, patch: Optional[Dict[int, bytes]] = None) -> int:
    lens = g.length
    jov = g.join_overlap
    u0, p0 = w[0]
    total = len(patch[u0]) if (patch and u0 in patch) else int(lens[u0])
    pu, pp = u0, p0
    for u, plus in w[1:]:
        ov = jov((pu << 1) + (1 if pp else 0), (u << 1) + (0 if plus else 1))
        lu = len(patch[u]) if (patch and u in patch) else int(lens[u])
        if lu > ov:
            total += lu - ov
        pu, pp = u, plus
    if circular:
        ovc = jov((pu << 1) + (1 if pp else 0), (u0 << 1) + (0 if p0 else 1))
        if ovc and total > ovc:
            total -= ovc
    return total


def assemble_contigs_geom(g: Graph, adj: Adjacency, walks: List[Walk], *, min_contig_bp: int = 150,
                          min_circ_bp: int = 2000, clean_circular_scraps: bool = True,
                          patch: Optional[Dict[int, bytes]] = None) -> list:
    """Exact geometry-only equivalent of assemble_contigs (no ASCII sequence decoding/concatenation)."""
    contigs = []
    for w in walks:
        for piece in split_walk(adj, w):
            raw_circ = len(piece) >= 1 and adj.adjacent(leave_end(*piece[-1]), enter_end(*piece[0]))
            L = _spelled_len(g, piece, raw_circ, patch)
            circ = raw_circ and L >= min_circ_bp
            if L >= min_contig_bp or circ:
                contigs.append((piece, circ, _GeomLen(L)))
    bp = sum(len(s) for _, _, s in contigs)
    if clean_circular_scraps and bp > 0:
        circ_bp = sum(len(s) for _, c, s in contigs if c and len(s) >= 15_000)
        if circ_bp >= 0.85 * bp:
            contigs = [(p, c, s) for p, c, s in contigs if c or len(s) >= 10_000]
    return contigs


def write_bins(g: Graph, paths: Dict[str, List[Walk]], out_dir: Path, *, min_bin_bp: int = 0,
               min_contig_bp: int = 150, clean_circular_scraps: bool = True,
               min_circ_bp: int = 2000,
               manifest_extra: Optional[dict] = None,
               bin_meta: Optional[Dict[str, dict]] = None,
               seq_patch: Optional[Dict[str, Dict[int, bytes]]] = None,
               contigs_by_bin: Optional[Dict[str, list]] = None,
               reject: Optional[Dict[str, Optional[str]]] = None,
               prov_start: Optional[dict] = None, min_bp_exempt: Optional[set] = None) -> dict:
    """contigs_by_bin: pre-assembled contigs (replicon_filter path, already spelled with any seq_patch);
    reject: bin -> park reason (None = keep; replicon_filter's gate) -- parked bins go to unbinned_shards/.
    seq_patch: bin -> {unitig: own-allele sequence} for walks assembled here.
    prov_start: _git_provenance() taken when the run started (the manifest is dirty if either end is).
    min_bp_exempt: bins written whatever their size (c37 closed sub-min circles, run.small_circle_bins)."""
    t0 = time.time()
    out_dir = Path(out_dir)
    assert_writable(out_dir)
    kb = out_dir / "kept_bins"
    kb.mkdir(parents=True, exist_ok=True)
    for old in kb.glob("*.fa"):
        old.unlink()
    ub = out_dir / "unbinned_shards"
    if ub.is_dir():
        for old in ub.glob("*.fa"):
            old.unlink()
    adj = Adjacency(g)
    use = Counter()
    for b, ws in paths.items():
        for w in ws:
            for u, _ in w:
                use[u] += 1
    depth = g.depth.sum(1)
    manifest_bins = {}
    parked_shards = {}
    lines, plines = [], []
    tot_bp = 0
    parked_bp = 0
    for b in sorted(contigs_by_bin if contigs_by_bin is not None else paths):
        if contigs_by_bin is not None:
            contigs = list(contigs_by_bin[b])
        else:
            contigs = assemble_contigs(g, adj, paths[b], min_contig_bp=min_contig_bp, min_circ_bp=min_circ_bp,
                                       clean_circular_scraps=clean_circular_scraps,
                                       patch=(seq_patch or {}).get(b))
        bp = sum(len(s) for _, _, s in contigs)
        if (bp < min_bin_bp and b not in (min_bp_exempt or ())) or bp == 0:
            continue
        lens = sorted((len(s) for _, _, s in contigs), reverse=True)
        acc, n50 = 0, 0
        for L in lens:
            acc += L
            if acc >= bp / 2:
                n50 = L
                break
        n_circ = sum(1 for _, c, _ in contigs if c)
        bm = (bin_meta or {}).get(b, {})
        contigs.sort(key=lambda t: (-len(t[2]), t[0][0]))
        reject_reason = reject.get(b) if reject is not None else None

        def segs(piece):
            return ",".join(f"{int(g.uid[u])}{'+' if p else '-'}:{int(g.length[u])}:{depth[u]:.1f}:"
                            f"{'S' if use[u] > 1 else '*'}" for u, p in piece)
        if reject_reason is not None:
            ub.mkdir(parents=True, exist_ok=True)
            with open(ub / f"{b}.fa", "w") as f:
                for j, (piece, circ, s) in enumerate(contigs):
                    cn = f"{b}_c{j}_len{len(s)}" + ("_circ" if circ else "")
                    f.write(f">{cn}\n")
                    for i in range(0, len(s), 100):
                        f.write(s[i:i + 100] + "\n")
                    plines.append(f"{cn}\t{segs(piece)}\n")
            parked_shards[b] = {"bp": bp, "n_contigs": len(contigs), "n50": n50,
                                "n_circular": n_circ, "reason": reject_reason}
            parked_bp += bp
            continue
        with open(kb / f"{b}.fa", "w") as f:
            for j, (piece, circ, s) in enumerate(contigs):
                cn = f"{b}_c{j}_len{len(s)}" + ("_circ" if circ else "")
                f.write(f">{cn}\n")
                for i in range(0, len(s), 100):
                    f.write(s[i:i + 100] + "\n")
                lines.append(f"{cn}\t{segs(piece)}\n")
        sub1k = sum(int(g.length[u]) for piece, _, _ in contigs for u, _ in piece if g.length[u] < 1000)
        manifest_bins[b] = {"bp": bp, "n_contigs": len(contigs), "n50": n50,
                            "n_circular": n_circ, "sub1k_unitig_bp": sub1k,
                            **bm}
        tot_bp += bp
    with open(out_dir / "contigs.paths.tsv", "w") as f:
        f.writelines(lines)
    # c35: the parked shards' unitig paths (same format), so the mass ledger can follow every spelled unitig
    with open(out_dir / "parked.paths.tsv", "w") as f:
        f.writelines(plines)
    prov = _git_provenance()
    if prov_start is not None:
        prov = merge_provenance(prov_start, prov)
    man = {"engine": "opus_onephase", "graph": g.src, "tier": g.name, "k": g.k, "S": g.S,
           "n_bins": len(manifest_bins), "total_bp": tot_bp,
           "n_parked_shards": len(parked_shards), "parked_bp": parked_bp,
           "bins": manifest_bins, "parked_shards": parked_shards,
           "readout_wall_s": round(time.time() - t0, 2), **prov, **(manifest_extra or {})}
    (out_dir / "unified_manifest.json").write_text(json.dumps(man, indent=1, default=str))
    return man


# c35 mass ledger: unitig length bands and readout fates (first that applies, in this order)
LEDGER_BANDS = ((0, "<200"), (200, "200-999"), (1000, "1-5k"), (5000, "5-150k"), (150000, ">=150k"))
LEDGER_FATES = ("kept", "parked", "dropped_small", "member_unspelled", "sub_min_polymer")


def mass_ledger(g: Graph, members: Dict[str, tuple], contigs_by_bin: Dict[str, list],
                reject: Dict[str, Optional[str]], dropped: Optional[Dict[str, list]] = None, *,
                min_bin_bp: int = 15000, warn_frac: float = 0.05, min_bp_exempt: Optional[set] = None) -> dict:
    """Truth-free mass balance of the readout.  Every loaded unitig gets the first fate that applies:
      kept             spelled in a kept_bins contig
      parked           spelled in an unbinned_shards contig (replicon gate)
      dropped_small    spelled in a candidate that fell under min_bin_bp after split / peel (or a bin write_bins skips
                       as under min_bin_bp): never written
      member_unspelled member of a >= min_bin_bp polymer that no contig spells (walk-consumed tips / alternate
                       alleles, repeat copies no evidence placed, redundant branches, sub-150 bp scraps)
      sub_min_polymer  only in polymers below min_bin_bp: never read out (every loaded unitig has a polymer: the
                       solve starts from one polymer per unitig)
    members: polymer_members() output (bin -> (unitig idx, copies, ...)); contigs_by_bin / reject: what write_bins
    gets (min_bp_exempt: bins write_bins writes whatever their size); dropped: replicon_filter report["_dropped_contigs"].  Mass = unitig bp and k-mer mass L - k + 1 (a unitig's
    own sequence: adjacent unitigs share k - 1 bp, so k-mer mass adds up without double counting).
    Warnings: polymer k-mer mass left unspelled > warn_frac (whole tier, or one unitig length band), and closed
    circles that were spelled but never written."""
    L = np.asarray(g.length, np.int64)
    km = np.maximum(L - (g.k - 1), 0)
    fate = np.full(len(L), 4, np.int8)
    mem = np.zeros(len(L), bool)
    for m in members.values():
        mem[np.asarray(m[0], np.int64)] = True
    fate[mem] = 3

    def mark(cs, code):
        us = np.asarray([u for piece, _, _ in cs for u, _ in piece], np.int64)
        if len(us):
            fate[us] = np.minimum(fate[us], code)
    dropped = dict(dropped or {})
    for b, cs in contigs_by_bin.items():
        bp = sum(len(s) for _, _, s in cs)
        if (bp < min_bin_bp and b not in (min_bp_exempt or ())) or bp == 0:   # write_bins skips it
            dropped[b] = cs
    for cs in dropped.values():
        mark(cs, 2)
    for b, cs in contigs_by_bin.items():
        if b not in dropped:
            mark(cs, 1 if (reject or {}).get(b) is not None else 0)
    band = np.searchsorted(np.array([t for t, _ in LEDGER_BANDS[1:]]), L, side="right")
    mass = {}
    for fi, fn in enumerate(LEDGER_FATES):
        sel = fate == fi
        mass[fn] = {bn: [int((sel & (band == bi)).sum()), int(L[sel & (band == bi)].sum()),
                         int(km[sel & (band == bi)].sum())] for bi, (_, bn) in enumerate(LEDGER_BANDS)}
    poly_km = int(km[mem].sum())
    uns_km = int(km[fate == 3].sum())
    by_band = {}
    for bi, (_, bn) in enumerate(LEDGER_BANDS):
        pm = int(km[mem & (band == bi)].sum())
        um = int(km[(fate == 3) & (band == bi)].sum())
        by_band[bn] = {"polymer_kmer": pm, "unspelled_kmer": um, "unspelled_frac": round(um / pm, 4) if pm else 0.0}
    per_bin = {}
    for b, m in members.items():
        idx = np.unique(np.asarray(m[0], np.int64))
        mk = int(km[idx].sum())
        uk = int(km[idx][fate[idx] == 3].sum())
        if mk and uk / mk > warn_frac:
            per_bin[b] = {"member_kmer": mk, "unspelled_kmer": uk, "unspelled_frac": round(uk / mk, 4)}
    circ_dropped = [{"bin": b, "len": len(s)} for b, cs in sorted(dropped.items()) for _, c, s in cs if c]
    warnings = []
    if poly_km and uns_km / poly_km > warn_frac:
        warnings.append(f"walk readout left {uns_km / poly_km:.1%} of >= {min_bin_bp // 1000} kb polymer k-mer mass "
                        f"unspelled ({uns_km / 1e6:.2f} Mb)")
    for bn, r in by_band.items():
        if r["polymer_kmer"] >= 100_000 and r["unspelled_frac"] > warn_frac:
            warnings.append(f"unitig band {bn}: {r['unspelled_frac']:.1%} of its polymer k-mer mass unspelled "
                            f"({r['unspelled_kmer'] / 1e6:.2f} Mb)")
    if circ_dropped:
        warnings.append(f"{len(circ_dropped)} closed circles spelled but never written (candidate < {min_bin_bp} bp; "
                        f"{sum(c['len'] for c in circ_dropped) / 1e3:.1f} kb)")
    tot_km = int(km.sum())
    return {"version": 1, "k": int(g.k), "n_unitigs_loaded": int(len(L)),
            "n_unitigs_gfa": int(g.meta.get("n_raw", len(L))) if getattr(g, "meta", None) else int(len(L)),
            "min_bin_bp": int(min_bin_bp), "bands": [bn for _, bn in LEDGER_BANDS], "fates": list(LEDGER_FATES),
            "mass": mass, "graph_kmer": tot_km,
            "fate_kmer": {fn: int(km[fate == fi].sum()) for fi, fn in enumerate(LEDGER_FATES)},
            "polymer_kmer": poly_km, "unspelled_kmer": uns_km,
            "walk_drop_frac": round(uns_km / poly_km, 4) if poly_km else 0.0,
            "by_band": by_band, "bins_over_warn": per_bin, "circular_dropped": circ_dropped,
            "parked_kmer_by_reason": _parked_kmer(km, contigs_by_bin, reject, fate),
            "warnings": warnings, "_fate": fate}


def _parked_kmer(km, contigs_by_bin, reject, fate) -> dict:
    """k-mer mass of unitigs whose fate is parked, by the park reason of (the first) shard spelling them."""
    out, seen = Counter(), set()
    for b in sorted(contigs_by_bin):
        r = (reject or {}).get(b)
        if r is None:
            continue
        for piece, _, _ in contigs_by_bin[b]:
            for u, _ in piece:
                if u not in seen and fate[u] == 1:
                    seen.add(u)
                    out[r] += int(km[u])
    return dict(out)


def walks_from_membership(g: Graph, members: Dict[str, np.ndarray]) -> Dict[str, List[Walk]]:
    """Fallback readout when the engine only provides node sets: greedy maximal unbranched-in-subgraph walks.

    Within each bin's induced subgraph, repeatedly start at the longest unused node and extend both ways while
    the current end has exactly one in-bin neighbour end (ties -> stop: never guess through a branch).
    """
    ptr, nbr = g.end_adjacency()
    out = {}
    for b, nodes in members.items():
        ns = set(int(x) for x in nodes)
        used = set()
        walks = []
        for s in sorted(ns, key=lambda u: (-int(g.length[u]), u)):
            if s in used:
                continue
            used.add(s)
            w = [(s, True)]
            for direction in (1, 0):
                cur_u, cur_plus = (w[-1] if direction == 1 else w[0])
                while True:
                    e = leave_end(cur_u, cur_plus) if direction == 1 else enter_end(cur_u, cur_plus)
                    cand = [x for x in nbr[ptr[e]:ptr[e + 1]] if int(x) // 2 in ns]
                    if len(cand) != 1:
                        break
                    x = int(cand[0]); v = x // 2
                    if v in used:
                        break
                    if direction == 1:
                        step = (v, x % 2 == 0)
                        w.append(step)
                    else:
                        step = (v, x % 2 == 1)
                        w.insert(0, step)
                    used.add(v)
                    cur_u, cur_plus = step
            walks.append(w)
        out[b] = walks
    return out


def prune_s1_sub1k_debris(
    g: Graph,
    contigs_by_bin: Dict[str, list],
    reject: Dict[str, Optional[str]],
    *,
    max_len: int = 1000,
    low_depth_ratio: float = 0.35,
    high_depth_ratio: float = 3.5,
    min_backbone_depth: float = 4.0,
    exempt: Optional[set] = None,
    pruned_out: Optional[Dict[str, list]] = None,
) -> dict:
    """Post-gate S=1 sub-1kb debris hygiene (runs ONLY when g.S == 1, after replicon_filter).

    At S >= 2, multi-sample depth profiles provide genuine co-abundance evidence for short islands;
    at S == 1, depth is a 1-D scalar and unwalked single-unitig <1 kb debris inflates CheckM2/GUNC
    contamination and lowers N50. Removes ONLY single-unitig non-circular contigs shorter than
    `max_len` from kept bins when they satisfy one of three physical debris criteria:
      1. Isolated unlinked: zero GFA edges AND zero PE links to any other unitig in the same bin.
      2. Unwalked unbridged dead-end tip: global GFA degree == 1 AND zero in-bin PE links.
      3. Discordant depth: bin has >= 1 kb backbone with median depth >= min_backbone_depth and
         unitig depth < low_depth_ratio * med_d or > high_depth_ratio * med_d.
    Modifies `contigs_by_bin` in place; returns a compact audit summary dict.
    """
    stats = {"enabled": g.S == 1, "n_pruned": 0, "bp_pruned": 0,
             "n_isolated": 0, "n_deadend_tip": 0, "n_discordant_depth": 0}
    if g.S != 1 or not contigs_by_bin:
        return stats
    n = g.n
    depth = g.depth.sum(1) if g.depth.ndim == 2 else g.depth
    ga, gb = g.gfa_a >> 1, g.gfa_b >> 1
    mg = ga != gb
    ga, gb = ga[mg], gb[mg]
    gfa_deg = np.zeros(n, np.int32)
    if len(ga):
        np.add.at(gfa_deg, ga, 1)
        np.add.at(gfa_deg, gb, 1)
        aa = np.concatenate([ga, gb])
        bb = np.concatenate([gb, ga])
        og = np.argsort(aa, kind="stable")
        aa, bb = aa[og], bb[og]
        gfa_ptr = np.zeros(n + 1, np.int64)
        np.add.at(gfa_ptr, aa + 1, 1)
        np.cumsum(gfa_ptr, out=gfa_ptr)
        gfa_nbr = bb
    else:
        gfa_ptr = np.zeros(n + 1, np.int64)
        gfa_nbr = np.zeros(0, np.int64)

    pa, pb = g.pe_a >> 1, g.pe_b >> 1
    mp = pa != pb
    pa, pb = pa[mp], pb[mp]
    if len(pa):
        paa = np.concatenate([pa, pb])
        pbb = np.concatenate([pb, pa])
        op = np.argsort(paa, kind="stable")
        paa, pbb = paa[op], pbb[op]
        pe_ptr = np.zeros(n + 1, np.int64)
        np.add.at(pe_ptr, paa + 1, 1)
        np.cumsum(pe_ptr, out=pe_ptr)
        pe_nbr = pbb
    else:
        pe_ptr = np.zeros(n + 1, np.int64)
        pe_nbr = np.zeros(0, np.int64)

    exempt_set = set(exempt or ())
    in_bin = np.zeros(n, bool)
    for b in sorted(contigs_by_bin):
        if b in exempt_set or (reject or {}).get(b) is not None:
            continue
        cs = contigs_by_bin[b]
        if len(cs) <= 1:
            continue
        b_us = [u for piece, _, _ in cs for u, _ in piece]
        if not b_us:
            continue
        in_bin[b_us] = True
        d_long = [float(depth[u]) for piece, _, sq in cs if len(sq) >= max_len for u, _ in piece]
        med_d = float(np.median(d_long)) if d_long else 0.0
        check_depth = med_d >= min_backbone_depth
        lo_d = low_depth_ratio * med_d
        hi_d = high_depth_ratio * med_d
        kept = []
        pruned_here = []
        for item in cs:
            piece, circ, sq = item
            L = len(sq)
            if not circ and L < max_len and len(piece) == 1:
                u = int(piece[0][0])
                has_gfa_in = bool(in_bin[gfa_nbr[gfa_ptr[u]:gfa_ptr[u + 1]]].any()) if gfa_ptr[u] < gfa_ptr[u + 1] else False
                has_pe_in = bool(in_bin[pe_nbr[pe_ptr[u]:pe_ptr[u + 1]]].any()) if pe_ptr[u] < pe_ptr[u + 1] else False
                if not has_gfa_in and not has_pe_in:
                    pruned_here.append(("iso", item))
                    continue
                if int(gfa_deg[u]) == 1 and not has_pe_in:
                    pruned_here.append(("tip", item))
                    continue
                if check_depth:
                    du = float(depth[u])
                    if du < lo_d or du > hi_d:
                        pruned_here.append(("depth", item))
                        continue
            kept.append(item)
        in_bin[b_us] = False
        if kept and pruned_here:
            contigs_by_bin[b] = kept
            if pruned_out is not None:
                pruned_out[f"{b}__pruned_sub1k"] = [it for _, it in pruned_here]
            for why, it in pruned_here:
                L = len(it[2])
                stats["n_pruned"] += 1
                stats["bp_pruned"] += L
                if why == "iso":
                    stats["n_isolated"] += 1
                elif why == "tip":
                    stats["n_deadend_tip"] += 1
                else:
                    stats["n_discordant_depth"] += 1
    return stats
