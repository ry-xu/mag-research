"""opus_onephase.run -- end-to-end driver: lossless unitig graph -> one free energy -> kept_bins/*.fa.

One pipeline, no alternative stages:
  graph     graph.load_named           k=119 unitig graph, touch depth y/E, PE links, bubbles
  bridges   overlaps.find_bridges      junctions the graph lost (exact sub-k overlaps, one continuous log-odds)
  features  features.load_features     TNF, GC, INLOOP marker copies (cached by graph + code key)
  uemb      metric.load_uemb           precomputed sequence embedding (optional; prepare() may auto-disable it)
  solve     engine.prepare / solve     multilevel minimisation of F; phase.PhaseIndex for strain forks
  readout   polymer members -> walks.trace_walks -> alleles (sister strains) -> replicon_filter -> write_bins

usage: python -m opus_onephase.run --tier tiny_4s --out <dir> [--seed N] [--set key=value ...]
"""
from __future__ import annotations

import argparse
import subprocess
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .graph import assert_writable, load_named
from .features import load_features
from . import engine as E
from . import rust_bridge as _rb


def polymer_members(st, P, recruits: dict = None):
    """Readout contract: bin name -> (unitig idx, engine copy number, other polymers' expected flow on each
    unitig [cavity residual input for shared {A, B} memberships]) + per-bin engine metadata + shared flags.
    recruits: {polymer label: unassigned gap-filler unitigs bridged into it on both ends}, added as copy-1
    private members."""
    labs = np.where(st.BP >= P.min_bin_bp)[0]
    labs = labs[np.argsort(-st.BP[labs], kind="stable")]
    members, meta, shared = {}, {}, {}
    # pooled polymer flows (sum over samples) for the cavity residual of shared {A, B} unitigs
    lam_all = ((st.SY + 0.25) / np.maximum(st.SE, 1e-9)).sum(1)
    # O(N) inverted index over active labels (replaces O(N*K) per-bin scans; 100% identical sorted idx)
    _lab_pos = np.full(st.G, -1, np.int64)
    _lab_pos[labs] = np.arange(len(labs), dtype=np.int64)
    _n_u = len(st.z1)
    _z1 = np.asarray(st.z1)
    _p1 = np.where(_z1 >= 0, _lab_pos[np.maximum(_z1, 0)], -1)     # an unassigned z1 (< 0) is in no bin, as in v7
    _m1 = _p1 >= 0
    _u1 = np.flatnonzero(_m1)
    _b1 = _p1[_u1]
    _m2 = (st.z2 >= 0) & (st.z2 != st.z1)
    if _m2.any():
        _u2_all = np.flatnonzero(_m2)
        _p2 = _lab_pos[st.z2[_u2_all]]
        _ok2 = _p2 >= 0
        _u_all = np.concatenate([_u1, _u2_all[_ok2]])
        _b_all = np.concatenate([_b1, _p2[_ok2]])
    else:
        _u_all, _b_all = _u1, _b1
    _ord = np.lexsort((_u_all, _b_all))
    _u_sorted = _u_all[_ord]
    _b_sorted = _b_all[_ord]
    _counts = np.bincount(_b_sorted, minlength=len(labs))
    _offs = np.empty(len(labs) + 1, np.int64)
    _offs[0] = 0
    np.cumsum(_counts, out=_offs[1:])
    for bi, lab in enumerate(labs):
        idx = _u_sorted[_offs[bi]:_offs[bi + 1]]
        cp = np.where(st.z2[idx] == st.z1[idx], 2, 1)
        z1i, z2i = st.z1[idx], st.z2[idx]
        partner = np.where(z1i == lab, z2i, z1i)
        other = np.where((partner >= 0) & (partner != lab), lam_all[np.maximum(partner, 0)], 0.0)
        sh = z2i >= 0
        rec = (recruits or {}).get(int(lab))
        if rec is not None and len(rec):
            idx = np.concatenate([idx, rec])
            cp = np.concatenate([cp, np.ones(len(rec), cp.dtype)])
            other = np.concatenate([other, np.zeros(len(rec))])
            sh = np.concatenate([sh, np.zeros(len(rec), bool)])
        bn = f"ns1bin{bi:04d}"
        members[bn] = (idx, cp, other)
        shared[bn] = sh
        meta[bn] = {"label": int(lab), "unitigs": int(len(idx)),
                    "n_shared_unitigs": int(((st.z2[idx] >= 0) & (st.z2[idx] != st.z1[idx])).sum()),
                    "depth": [float(v) for v in ((st.SY[lab] + 0.5) / np.maximum(st.SE[lab], 1e-9))],
                    "scg_dup": float(np.maximum(st.MK[lab] - 1, 0).sum()),
                    "scg_present": int((st.MK[lab] > 0.3).sum()),
                    **({"n_recruited": int(len(rec))} if rec is not None and len(rec) else {})}
    return labs, members, meta, shared


def small_circle_bins(g, st, P, members: dict) -> dict:
    """c37 closed sub-min circular replicons (Params.circ_min_bp > 0): every unitig u that
      * closes on itself: a GFA or sub-k bridge edge joins its leaving end 2u+1 to its entering end 2u, and that
        self-loop is the ONLY topology edge at either end (a single-component replicon, not a repeat inside a
        genome, which would also be entered and left);
      * has read-pair links to other unitigs below one junction's expected count, junction_yield * depth (a
        repeat embedded in a genome is linked to its two flanks; a free circle only to chimeric noise).  Pairs to
        loaded unitigs count by number; an unloaded (isolated sub-200 bp) partner counts once, whatever its pair
        count: such fragments are mostly the circle's own variant arms (counting their pairs would have dropped 11
        emitted true DEV-20 circles at seed 1234 -- marine_S1 4, marine_S4 5, plant_S4 2 -- and one false self-loop,
        jin12 g60);
      * sits in a polymer under min_bin_bp, alone (no shared {A, B} membership) and in no emitted polymer;
      * spells a closed circle of >= circ_min_bp after trimming its closing overlap (readout.assemble_contigs);
    becomes its own one-contig bin, ns1circ0000, ... (longest first, then unitig id).  Returns
    {bin: (walk, contigs, meta)}."""
    from .readout import Adjacency, assemble_contigs
    if P.circ_min_bp <= 0:
        return {}
    n = g.n
    ta, tb = g.topo_edges(include_bridges=True)
    key = np.unique(np.minimum(ta, tb).astype(np.int64) * (2 * n) + np.maximum(ta, tb))
    lo, hi = key // (2 * n), key % (2 * n)
    deg = np.bincount(np.concatenate([lo, hi]), minlength=2 * n)
    us = lo[((lo & 1) == 0) & (hi == lo + 1)] >> 1          # (2u, 2u+1): u+ -> u+
    if not len(us):
        return {}
    used = set()
    for m in members.values():
        used.update(int(x) for x in np.asarray(m[0]).tolist())
    ea, eb, w, other, _ = g.link_table()
    wend = np.bincount(np.concatenate([ea, eb]), np.concatenate([w, w]), minlength=2 * n) + other
    c = E.junction_yield(g, P)
    dep = (np.maximum(g.y.astype(np.float64), 0.0).sum(1) + 0.25) / np.maximum(g.E.astype(np.float64), 1e-9).sum(1)
    adj = Adjacency(g)
    cand = []
    for u in us.tolist():
        if deg[2 * u] != 1 or deg[2 * u + 1] != 1 or st.z2[u] >= 0 or u in used:
            continue
        if st.BP[st.z1[u]] >= P.min_bin_bp:
            continue
        links = float(wend[2 * u] + wend[2 * u + 1])
        if links >= c * dep[u]:
            continue
        walk = [(int(u), True)]
        cs = assemble_contigs(g, adj, [walk], min_circ_bp=P.circ_min_bp)
        if len(cs) != 1 or not cs[0][1] or len(cs[0][2]) < P.circ_min_bp:
            continue
        cand.append((-len(cs[0][2]), int(g.uid[u]), u, walk, cs, links))
    cand.sort()
    out = {}
    for j, (_, uid, u, walk, cs, links) in enumerate(cand):
        out[f"ns1circ{j:04d}"] = (walk, cs, {
            "label": int(st.z1[u]), "unitigs": 1, "depth": [float(v) for v in g.depth[u]],
            "small_circle": {"uid": uid, "unitig_len": int(g.length[u]), "circle_len": len(cs[0][2]),
                             "polymer_bp": float(st.BP[st.z1[u]]), "pair_links_out": links,
                             "junction_links_expected": round(float(c * dep[u]), 2)}})
    return out


def recall_alleles(g, st, P, tier, labs, members, meta, extra):
    """Forked sister strains spell each strain's copy of a copy-shared stem with its own read-backed alleles.
    Returns seq_patch[bin] = {unitig: own-allele forward sequence}; records stats in extra / meta."""
    extra["allele_recall_reads_used"] = False
    if not P.allele_recall:
        return {}
    from .alleles import default_read_files, recall_sister_alleles
    t2 = time.time()
    sk = E.sister_keys(st)
    # reads are located only when forked sister pairs exist (DEV registry, else the graph's build provenance)
    rfiles = default_read_files(tier, g.S, getattr(g, "src", "")) if len(sk) else []
    if len(sk) and not rfiles:
        print(f"[alleles] recall SKIPPED: {len(sk)} forked sister pairs but no read files registered/present "
              f"for {tier!r}; bins keep consensus spelling", flush=True)
    try:
        lab_patch, al_stats = recall_sister_alleles(g, st, labs, sk, rfiles, min_llr=P.allele_min_llr)
        if len(sk) and not rfiles:
            al_stats["skipped"] = "no read files registered/present"
        extra["allele_recall_reads_used"] = bool(rfiles) and int(al_stats.get("n_stems", 0)) > 0   # reads scanned
    except (OSError, subprocess.CalledProcessError, MemoryError) as exc:
        print(f"[alleles] recall FAILED ({type(exc).__name__}: {exc}); bins keep consensus spelling", flush=True)
        lab_patch, al_stats = {}, {"error": f"{type(exc).__name__}: {exc}"}
    seq_patch = {bn: lab_patch[meta[bn]["label"]] for bn in members if meta[bn]["label"] in lab_patch}
    for bn in members:
        meta[bn]["n_allele_patched_stems"] = len(seq_patch.get(bn, {}))
    extra.update({"allele_recall": al_stats, "t_alleles_s": round(time.time() - t2, 1)})
    return seq_patch


def emit_walk_bins(g, f, uemb, nd, st, P, out: Path, extra: dict, *, tier: str, tracer_kw: dict = None,
                   recruits: dict = None, prov_start: dict = None, backend: str = None):
    """Readout: walks (tracer on GFA + bridges) -> sister alleles -> replicon split rescue + S = 1 strain peel +
    purity shield + gate -> kept_bins/ + unbinned_shards/ (replicon_filter.apply_filter, readout.write_bins)."""
    from .walks import WalkTracer, trace_walks
    from .readout import write_bins
    from .replicon_filter import DiploidParams, GateParams, ReducedParams, SplitParams, StrainParams, apply_filter
    labs, members, meta, shared = polymer_members(st, P, recruits)
    tr = WalkTracer(g, backend=backend)
    tk = dict(tracer_kw or {})
    tk.setdefault("join_policy", P.join_policy)
    tk.setdefault("xnode_span", P.walk_xnode_span)
    tk.setdefault("bridge_span", P.walk_bridge_span)
    tk.setdefault("skip_zero_depth", P.walk_skip_zero_depth)
    tk.setdefault("xnode_full", (2 if P.walk_xnode_evidence else 1) if P.walk_xnode_full else 0)
    tk.setdefault("bridge_total_links", P.walk_bridge_total_links)
    tk.setdefault("repeat_bubble_guard", P.walk_repeat_bubble_guard)
    paths = trace_walks(g, members, tracer=tr, backend=backend, **tk)
    extra = dict(extra)
    seq_patch = recall_alleles(g, st, P, tier, labs, members, meta, extra)
    # every manifest (run.py, devloop retrace) carries the features' provenance
    extra["feature_provenance"] = {**(getattr(f, "provenance", None) or extra.get("feature_provenance") or {}),
                                   "allele_recall_reads_used": bool(extra.pop("allele_recall_reads_used", False))}
    extra.update({"engine": "opus_onephase one free energy, multilevel",
                  "params": asdict(P), "calib": nd.calib})
    from .engine import sister_keys
    lab2bin = {mt["label"]: b for b, mt in meta.items()}
    sk = ([(int(k) >> 32, int(k) & 0xFFFFFFFF) for k in sister_keys(st)]    # lo * 2^32 + hi
          if getattr(st, "fb_v1", None) is not None else [])
    sisters = [(lab2bin[a], lab2bin[b]) for a, b in sk if a in lab2bin and b in lab2bin]
    contigs, paths, reject, rep = apply_filter(
        g, f, uemb, {b: (m[0], m[1], shared[b], m[2]) for b, m in members.items()}, paths,
        h_c0=nd.h_c0, min_bin_bp=P.min_bin_bp, seq_patch=seq_patch, tracer=tr, tracer_kw=tk, seed=P.seed,
        sisters=sisters, backend=backend,
        gp=GateParams(shatter_n50=P.gate_shatter_n50, shatter_euk_exempt=P.gate_shatter_euk_exempt),
        sp=SplitParams(scg_comp_guard=P.collapsed_core_flow),
        stp=StrainParams(asym_em=P.asym_strain_peel),
        dpp=DiploidParams() if P.diploid_mode else None, rpp=ReducedParams() if P.reduced_guard else None)
    shielded = {p["bin"]: p for p in rep.get("shield", [])}
    strained = {p["bin"]: p for p in rep.get("strain", []) if p["peeled"]}
    minor_of = {p["minor"]: b for b, p in strained.items()}
    joined = {}
    for r in rep.get("diploid_joins", []):
        if r["joined"]:
            joined.setdefault(r["host"], []).append(r["piece"])
    dbars = E.cluster_depth_bars(nd, st, P)
    for b in contigs:
        root = rep["roots"][b]
        fresh = (b == root and b not in shielded and b not in strained   # engine stats are stale after a split / peel
                 and b not in joined)                                    # ... or a c32 diploid join
        peel_of = b[:-1] if b.endswith("x") and b[:-1] in shielded else None
        sp = strained.get(b) or strained.get(minor_of.get(b))
        meta[b] = {**{k: v for k, v in meta.get(root, {}).items() if fresh or k in ("label", "depth")},
                   **({"peeled_from": peel_of} if peel_of else {"strain_minor_of": minor_of[b]} if b in minor_of
                      else {"split_from": root} if b != root else {}),
                   **({"depth": [sp["lamA" if b in strained else "lamB"]],
                       "strain_peel": {k: sp[k] for k in ("lamA", "lamB", "comp", "dup", "comp_primary",
                                                           "dup_primary")}} if sp else {}),
                   **({"purity_shield": {k: shielded[b][k] for k in ("n_peeled", "peeled_bp", "dup_before",
                                                                      "dup_after")}} if b in shielded else {}),
                   **({"diploid_join_of": joined[b]} if b in joined else {}),
                   **({"depth_bar": dbars[meta[root]["label"]]}
                      if fresh and root in meta and meta[root].get("label") in dbars else {}),
                   "replicon_filter": {"reason": reject[b], **rep["features"][b]}}
    # c37: closed sub-min circular replicons, one-contig bins of their own (after the gate: closed is kept there too)
    circ = small_circle_bins(g, st, P, members)
    for b, (walk, cs, mt) in circ.items():
        contigs[b], paths[b], reject[b] = cs, [walk], None
        meta[b] = {**mt, "replicon_filter": {"reason": None, "small_circle": True}}
    if P.circ_min_bp > 0:
        extra["small_circles"] = {"circ_min_bp": int(P.circ_min_bp), "n": len(circ),
                                  "bp": int(sum(len(v[1][0][2]) for v in circ.values()))}
    if circ:
        print(f"[circ] {len(circ)} closed sub-{P.min_bin_bp // 1000} kb circles written as their own bins "
              f"({extra['small_circles']['bp'] / 1e3:.1f} kb)", flush=True)
    extra["replicon_filter"] = {k: v for k, v in rep.items() if k not in ("features", "roots") and k[:1] != "_"}
    extra["walk_stats"] = dict(tr.stats)
    dropped_for_ledger = dict(rep.get("_dropped_contigs") or {})
    if P.prune_s1_sub1k and g.S == 1:
        from .readout import prune_s1_sub1k_debris
        pruned_sub1k: dict = {}
        extra["s1_sub1k_prune"] = prune_s1_sub1k_debris(
            g, contigs, reject, exempt=set(circ), pruned_out=pruned_sub1k
        )
        dropped_for_ledger.update(pruned_sub1k)
    # c35 mass ledger (truth-free): where every unitig's k-mer mass went; summary in the manifest, full in
    # readout_ledger.json, warnings printed
    from .readout import mass_ledger
    led = mass_ledger(g, members, contigs, reject, dropped_for_ledger, min_bin_bp=P.min_bin_bp,
                      min_bp_exempt=set(circ))
    extra["mass_ledger"] = {k: led[k] for k in ("graph_kmer", "fate_kmer", "polymer_kmer", "unspelled_kmer",
                                                 "walk_drop_frac", "warnings")}
    man = write_bins(g, paths, out, min_bin_bp=P.min_bin_bp, manifest_extra=extra, bin_meta=meta,
                     contigs_by_bin=contigs, reject=reject, prov_start=prov_start, min_bp_exempt=set(circ))
    import json
    # per-unitig fates (uid, LEDGER_FATES index) for truth tools (DEV-20 funnel, not included)
    np.savez_compressed(Path(out) / "readout_ledger.npz", uid=np.asarray(g.uid, np.int64), fate=led.pop("_fate"))
    (Path(out) / "readout_ledger.json").write_text(json.dumps(led, indent=1) + "\n")
    fk = led["fate_kmer"]
    print(f"[ledger] k-mer mass {led['graph_kmer'] / 1e6:.2f} Mb: " +
          " ".join(f"{k}={v / 1e6:.2f}" for k, v in fk.items()) +
          f" Mb; walk drop {led['walk_drop_frac']:.2%} of polymer mass", flush=True)
    for w in led["warnings"]:
        print(f"[ledger] WARNING {w}", flush=True)
    return [{"bp": v["bp"]} for v in man["bins"].values()]


def input_provenance(g, uemb_path=None) -> dict:
    """input_sha256 of the run: every graph-loader input (the cache key, graph.source_signature), the cohort's
    contigs.fa when it sits beside unitig_graph.gfa (v3-baseline parity; not read by the engine) and the UEMB."""
    from .graph import sha256_file
    gdir = Path(g.src)
    sha = dict(g.meta.get("src_sha256") or {})
    if (gdir / "contigs.fa").is_file():
        sha["contigs.fa"] = sha256_file(gdir / "contigs.fa")
    if uemb_path is not None:
        sha["uemb"] = sha256_file(uemb_path)
    return {"graph_src": str(gdir), "graph_src_realpath": g.meta.get("src_realpath"),
            "graph_src_sig": g.meta.get("src_sig"), "input_sha256": sha}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tier", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--set", action="append", default=[], help="engine.Params overrides key=value")
    ap.add_argument("--seed", type=int, default=None, help="run seed (Params.seed, default 1234): engine RNG + "
                                                            "replicon-filter calibration sample; recorded")
    ap.add_argument("--save-state", action="store_true", help="write state.npz (z1, z2, fork bubbles)")
    ap.add_argument("--no-fork", action="store_true", help="no strain-fork moves (no phase index)")
    ap.add_argument("--no-uemb", action="store_true")
    ap.add_argument("--uemb-path", default="", help="explicit UEMB binary (default: the tier's prebuilt one)")
    ap.add_argument("--readpath-dir", default="", help="optional unitig_readpaths.tsv or readpath-gc dir override")
    ap.add_argument("--fresh-features", action="store_true",
                    help="rescan the INLOOP features even if a cache entry exists for this graph and code key "
                         "(recorded as feature_provenance.features_fresh_or_cached)")
    ap.add_argument("--backend", choices=["rust", "python"], default=None,
                    help="compute backend: 'rust' (default, native bm-onephase) or 'python' (pure Python/Numba)")
    a = ap.parse_args()
    eff_backend = "rust" if _rb.use_rust(a.backend) else "python"
    from .readout import _git_provenance
    prov_start = _git_provenance()
    P = E.Params()
    if a.no_uemb:
        P.use_uemb = False
    for kv in a.set:
        k, v = kv.split("=", 1)
        cur = getattr(P, k)
        setattr(P, k, type(cur)(v) if not isinstance(cur, bool) else v.lower() in ("1", "true", "yes"))
    if a.seed is not None:
        P.seed = int(a.seed)
    from .walks import JOIN_POLICIES
    if P.join_policy not in JOIN_POLICIES:
        ap.error(f"join_policy={P.join_policy!r}: expected one of {JOIN_POLICIES}")
    out = Path(a.out)
    assert_writable(out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    g = load_named(a.tier, backend=eff_backend)
    rp_info = {}
    if P.use_readpaths or a.readpath_dir:
        rp_src = Path(a.readpath_dir) if a.readpath_dir else (Path(g.src) / "unitig_readpaths.tsv")
        if rp_src.exists():
            from .readpath_gc import load_readpath_bundle
            rpb = load_readpath_bundle(g, rp_src)
            if rpb is not None:
                g._rp_bundle = rpb
                rp_info = dict(rpb.stats)
                print(f"[readpaths] loaded {rpb.src}: {rp_info}", flush=True)
    bridge_info = {}
    if P.use_bridges:
        from .overlaps import find_bridges_for
        ba, bb, bo, bridge_info = find_bridges_for(g, P, backend=eff_backend)
        g.attach_bridges(ba, bb, bo)
    f = load_features(g, refresh=a.fresh_features, backend=eff_backend)
    uemb, up, uemb_info = None, None, None
    if P.use_uemb:
        from .metric import check_uemb, default_uemb_path, load_uemb
        up = Path(a.uemb_path) if a.uemb_path else default_uemb_path(a.tier)
        if a.uemb_path and not up.is_file():
            raise FileNotFoundError(f"--uemb-path {up} does not exist")
        if up is not None and up.is_file():
            ust = {}
            uemb = load_uemb(g, up, stats=ust)
            uemb_info = check_uemb(g, up, ust)
        else:
            up = None
    t_load = time.time() - t0
    nd = E.prepare(g, f, P, uemb=uemb, backend=eff_backend)
    phaser = None
    if not a.no_fork and g.S >= 2:
        from .phase import PhaseIndex
        phaser = PhaseIndex(g)
    t1 = time.time()
    st = E.solve(nd, P, phaser=phaser, backend=eff_backend)
    t_solve = time.time() - t1
    extra = {"tier": a.tier, "seed": int(P.seed), "backend": eff_backend,
             "libbm_onephase_sha256": _rb.lib_sha256() if eff_backend == "rust" else None,
             **input_provenance(g, up), "uemb": uemb_info,
             "feature_provenance": {**f.provenance, "allele_recall_reads_used": False},
             "t_load_s": round(t_load, 1), "t_solve_s": round(t_solve, 1), "bridges": bridge_info}
    recruits = {}
    if len(g.br_a):
        from .overlaps import gap_filler_recruits, polymer_sets
        recruits = gap_filler_recruits(g, *polymer_sets(st.z1, st.z2, st.BP, P.min_bin_bp))
        bridge_info["n_recruited"] = int(sum(len(v) for v in recruits.values()))
    bins = emit_walk_bins(g, f, uemb, nd, st, P, out, extra, tier=a.tier, recruits=recruits,
                          prov_start=prov_start, backend=eff_backend)
    if a.save_state:
        np.savez(out / "state.npz", z1=st.z1, z2=st.z2,
                 fb_v1=st.fb_v1 if st.fb_v1 is not None else np.zeros(0, np.int64),
                 fb_v2=st.fb_v2 if st.fb_v2 is not None else np.zeros(0, np.int64))
    tot = sum(b["bp"] for b in bins)
    print(f"[run] {a.tier}: bins={len(bins)} bp={tot} solve={t_solve:.1f}s total={time.time()-t0:.1f}s -> {out}",
          flush=True)


if __name__ == "__main__":
    main()
