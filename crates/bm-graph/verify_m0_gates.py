#!/usr/bin/env python3
"""Verify M0 Gate (a) byte-exact contigs vs rasm-5.2-48c4fab, M0 structural invariants,
and Gate (b) #588 coverage parity vs bm-cov (on both unitigs and P-line contigs)."""
import argparse, hashlib, math, statistics, sys
from pathlib import Path


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_bmcov(path: Path):
    out = {}
    with path.open() as f:
        hdr = f.readline().rstrip("\n").split("\t")
        s_cols = [i for i, h in enumerate(hdr) if h.endswith(".bam")]
        for line in f:
            p = line.rstrip("\n").split("\t")
            out[p[0]] = (int(float(p[1])), [float(p[i]) for i in s_cols])
    return out, len(s_cols)


def compute_metrics(xs, ys):
    n = len(xs)
    if n < 2:
        return dict(n=n, r=0.0, rho=0.0, r_log=0.0, mdape=100.0, rat=0.0)
    mx, my = sum(xs) / n, sum(ys) / n
    vx = sum((x - mx) ** 2 for x in xs)
    vy = sum((y - my) ** 2 for y in ys)
    r = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / math.sqrt(max(vx * vy, 1e-30))
    lx = [math.log1p(max(x, 0.0)) for x in xs]
    ly = [math.log1p(max(y, 0.0)) for y in ys]
    mlx, mly = sum(lx) / n, sum(ly) / n
    vlx = sum((x - mlx) ** 2 for x in lx)
    vly = sum((y - mly) ** 2 for y in ly)
    r_log = sum((x - mlx) * (y - mly) for x, y in zip(lx, ly)) / math.sqrt(max(vlx * vly, 1e-30))

    def rank(a):
        o = sorted(range(len(a)), key=lambda i: a[i])
        rk = [0.0] * len(a)
        i = 0
        while i < len(a):
            j = i + 1
            while j < len(a) and a[o[j]] == a[o[i]]:
                j += 1
            avg = 0.5 * (i + j - 1)
            for k in range(i, j):
                rk[o[k]] = avg
            i = j
        return rk

    rx, ry = rank(xs), rank(ys)
    mrx, mry = sum(rx) / n, sum(ry) / n
    vrx = sum((x - mrx) ** 2 for x in rx)
    vry = sum((y - mry) ** 2 for y in ry)
    rho = sum((x - mrx) * (y - mry) for x, y in zip(rx, ry)) / math.sqrt(max(vrx * vry, 1e-30))
    apes = [abs(x - y) / y for x, y in zip(xs, ys) if y > 0.5]
    rats = [x / y for x, y in zip(xs, ys) if y > 0.5]
    mdape = 100.0 * statistics.median(apes) if apes else 100.0
    rat = statistics.median(rats) if rats else 0.0
    return dict(n=n, r=r, rho=rho, r_log=r_log, mdape=mdape, rat=rat)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--m0-dir", required=True, type=Path)
    ap.add_argument("--ref-dir", type=Path, default=None)
    ap.add_argument("--paths-tsv", type=Path, default=None)
    ap.add_argument("--bmcov-contigs", type=Path, default=None)
    ap.add_argument("--bmcov-nodes", type=Path, default=None)
    ap.add_argument("--mdape-bar", type=float, default=5.0)
    args = ap.parse_args()

    m0 = args.m0_dir
    if args.ref_dir is not None:
        print("=== GATE (a): BYTE-EXACT SHA-256 vs rasm-5.2-48c4fab ===")
        for fn in ["contigs.fa", "contigs.raw.fa", "nodes.fa", "contigs.cov.tsv", "contigs.paths.tsv", "bubbles.tsv"]:
            p_ref = args.ref_dir / fn
            p_m0 = m0 / fn
            if p_ref.exists() and p_m0.exists():
                s1, s2 = sha256(p_ref), sha256(p_m0)
                status = "PASS (IDENTICAL)" if s1 == s2 else "FAIL (DIFF)"
                print(f"  {fn:18s} {status:16s} ref={s1[:12]} m0={s2[:12]}")
                if fn == "contigs.fa" and s1 != s2:
                    sys.exit(2)

    p_map = {}
    if (m0 / "unitig_graph.gfa").exists() and (m0 / "contigs.fa").exists():
        print("=== M0 STRUCTURAL INVARIANTS ===")
        fa_ctgs = [l[1:].split()[0] for l in (m0 / "contigs.fa").open() if l.startswith(">")]
        s_ids = set()
        n_l = 0
        for line in (m0 / "unitig_graph.gfa").open():
            if line.startswith("S\t"):
                s_ids.add(line.split("\t")[1])
            elif line.startswith("L\t"):
                n_l += 1
            elif line.startswith("P\t"):
                parts = line.rstrip("\n").split("\t")
                segs = [x[:-1] for x in parts[2].split(",")]
                for s in segs:
                    if s not in s_ids:
                        raise AssertionError(f"P line {parts[1]} references missing segment {s}")
                p_map[parts[1]] = segs
        assert len(p_map) == len(fa_ctgs) and set(p_map.keys()) == set(fa_ctgs), (
            f"P lines ({len(p_map)}) != contigs.fa ({len(fa_ctgs)})"
        )
        print(f"  GFA PASS: S={len(s_ids)}, L={n_l}, P={len(p_map)} == contigs.fa ({len(fa_ctgs)})")
    elif args.paths_tsv and args.paths_tsv.exists():
        for line in args.paths_tsv.open():
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 2: continue
            segs = [f"u{x.split(':')[0][:-1]}" for x in parts[1].split(",")]
            p_map[parts[0]] = segs

    # Parse unitig_prof.tsv generically by column prefix
    u_len, u_nk = {}, {}
    cols_by_prefix = {}
    with (m0 / "unitig_prof.tsv").open() as f:
        hdr = f.readline().rstrip("\n").split("\t")
        idx_map = {}
        for pref in ["depth_s", "full_depth_s", "touch_depth_s", "bp_depth_s"]:
            idxs = [i for i, h in enumerate(hdr) if h.startswith(pref)]
            if idxs:
                idx_map[pref] = idxs
                cols_by_prefix[pref] = {}
        ns = len(next(iter(idx_map.values()))) if idx_map else 0
        for line in f:
            p = line.rstrip("\n").split("\t")
            uid = p[0]
            u_len[uid] = int(p[1])
            u_nk[uid] = int(p[2])
            for pref, idxs in idx_map.items():
                cols_by_prefix[pref][uid] = [float(p[i]) for i in idxs]
    print(f"  PROF PASS: {len(u_nk)} unitigs, {ns} samples, metrics={list(idx_map.keys())}")

    if (m0 / "unitig_links.tsv").exists():
        n_lk = 0
        with (m0 / "unitig_links.tsv").open() as f:
            hdr = f.readline().rstrip("\n").split("\t")
            l_idxs = [i for i, h in enumerate(hdr) if h.startswith("links_s")]
            pe_tot_i = hdr.index("pe95_total") if "pe95_total" in hdr else -1
            pe_idxs = [i for i, h in enumerate(hdr) if h.startswith("pe95_s")]
            for line in f:
                p = line.rstrip("\n").split("\t")
                assert int(p[6]) == sum(int(p[i]) for i in l_idxs)
                if pe_tot_i >= 0:
                    assert int(p[pe_tot_i]) == sum(int(p[i]) for i in pe_idxs)
                n_lk += 1
        print(f"  LINKS PASS: {n_lk} keys ({len(l_idxs)} samples, 100% sum_s == total)")

    def eval_pair(label, est_map, bm_map, min_len):
        xs, ys = [], []
        for k, (l, bv) in bm_map.items():
            if l < min_len or k not in est_map:
                continue
            for x, y in zip(est_map[k], bv):
                xs.append(x)
                ys.append(y)
        m = compute_metrics(xs, ys)
        ok = m["r"] >= 0.99 and m["rho"] >= 0.98 and m["r_log"] >= 0.98 and m["mdape"] <= args.mdape_bar
        print(
            f"  {label:32s} >={min_len:4d}bp (n={m['n']:7d}): "
            f"r={m['r']:.5f} rho={m['rho']:.5f} r_log={m['r_log']:.5f} "
            f"MdAPE={m['mdape']:5.2f}% rat={m['rat']:.4f} [{'PASS' if ok else 'FAIL'}]"
        )

    if args.bmcov_nodes and args.bmcov_nodes.exists():
        print("=== GATE (b): UNITIG PARITY vs bm-cov (nodes.fa) ===")
        bm_nodes, _ = parse_bmcov(args.bmcov_nodes)
        for pref, umap in cols_by_prefix.items():
            nmap = {}
            for k in bm_nodes:
                num = "".join(ch for ch in k.split("_")[0] if ch.isdigit())
                uid = f"u{num}"
                if uid in umap:
                    nmap[k] = umap[uid]
            for ml in [500, 1000]:
                eval_pair(f"Unitigs {pref}", nmap, bm_nodes, ml)

    if args.bmcov_contigs and args.bmcov_contigs.exists() and p_map:
        print("=== GATE (b): CONTIG PARITY vs bm-cov (contigs.fa) ===")
        bm_ctgs, _ = parse_bmcov(args.bmcov_contigs)
        for pref, umap in cols_by_prefix.items():
            cmap = {}
            for cname, segs in p_map.items():
                wt = sum(max(u_nk.get(s, 1), 1) for s in segs)
                cmap[cname] = [sum(umap.get(s, [0.0]*ns)[j] * max(u_nk.get(s, 1), 1) for s in segs) / wt for j in range(ns)]
            for ml in [500, 1000]:
                eval_pair(f"Contigs P-line {pref}", cmap, bm_ctgs, ml)



    if args.bmcov_contigs and args.bmcov_contigs.exists() and (m0 / "contigs_m0.cov.tsv").exists():
        print("=== GATE (b): DIRECT CONTIG PARITY (contigs_m0.cov.tsv vs bm-cov) ===")
        bm_ctgs, _ = parse_bmcov(args.bmcov_contigs)
        cm0 = {}
        with (m0 / "contigs_m0.cov.tsv").open() as f:
            hdr = f.readline().rstrip("\n").split("\t")
            d_idxs = [i for i, h in enumerate(hdr) if h.startswith("depth_s")]
            for line in f:
                p = line.rstrip("\n").split("\t")
                cm0[p[0]] = [float(p[i]) for i in d_idxs]
        for ml in [500, 1000]:
            eval_pair("Contigs contigs_m0.cov.tsv", cm0, bm_ctgs, ml)

if __name__ == "__main__":
    main()
