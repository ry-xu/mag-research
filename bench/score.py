"""Score an assembly and/or a binning against a bench tier's truth.

    uv run --project bench python bench/score.py --tier data/bench/tiny --contigs asm.fa --bins bins_dir_or_tsv --name NAME

--bins: a directory of FASTA files (one bin per file) or a TSV "contig<TAB>bin". Without --bins only assembly
metrics are reported. Without --contigs the contigs are read from the bin FASTA files. A contig named in two bins
is an error unless --allow-shared, which scores each bin on its own contig set.

Truth for a contig comes from aligning it to the tier's references (minimap2 -x asm20 -c). Each contig base is
attributed to the genome of the best-scoring alignment covering it (primary/supplementary; higher AS claims first);
unaligned bases count as foreign in every bin. A genome's plasmids belong to it (not contamination); phages are
their own entities and are not counted as MAGs.

Per bin: majority genome g, purity = bp(g)/bin bp, contamination = 1 - purity, completeness = fraction of g's
chromosome(s) covered by the bin's alignments to g. A genome is near-complete (NC) if some bin with majority g has
completeness >= 90 and contamination <= 5, medium (MQ) if >= 50 and <= 10. Counts are per genome (duplicated bins
of one genome count once). NC-intact also needs >= 90% of g's chromosomal genes whole inside one aligned contig of
the bin (contiguity condition; needs truth/genes.tsv from bench/tiers/annotate.py).

Standard metrics (reported whenever their inputs exist):
  --refree DIR   output of bench/refree.py on the bins: CheckM2 completeness/contamination, MIMAG tier from CheckM2
                 + barrnap rRNA + ARAGORN tRNA, GUNC pass/fail
  --amber        runs AMBER on the binning against the contig truth map (ARI, average purity/completeness)
Our own metrics: per-bin error labels, per-genome loss split (best bin / other bins / unbinned / not assembled),
community DNA share in good bins, breakdowns by abundance band, domain and GC, and reference-free vs truth
disagreement. Definitions in bench/README.md.
"""
import argparse, bisect, collections, datetime, gzip, hashlib, json, os, re, subprocess, sys, tempfile, time

BENCH = os.path.dirname(os.path.abspath(__file__))
TOOLS = os.path.join(os.path.dirname(BENCH), "tools", "bin")
BANDS = [("<3", 0, 3), ("3-5", 3, 5), ("5-10", 5, 10), ("10-20", 10, 20), (">=20", 20, 1e9)]  # summed coverage
AA20 = {"Ala", "Arg", "Asn", "Asp", "Cys", "Gln", "Glu", "Gly", "His", "Ile", "Leu", "Lys", "Met", "Phe", "Pro",
        "Ser", "Thr", "Trp", "Tyr", "Val"}
LEVELS = [("90/5", 90, 5), ("95/2", 95, 2), ("99/1", 99, 1)]  # completeness >= / contamination <=
W = 1000            # window (bp of the true genome) for identity
SV_BP = 1000        # an indel this long inside one alignment counts as a misjoin
WRAP_MAX = 1000000  # circular elements are indexed with up to this much of their start appended (origin-spanning contigs)
LABEL_FRAC = 0.05   # foreign share of bin bp that earns a contamination label
LOSS_FRAC = 0.10    # share of a genome's chromosome that earns a loss label
CONTAM_LABELS = ("chimera", "strain_mix", "phage", "unaligned")
LOSS_LABELS = ("split", "unbinned", "not_assembled", "missing_plasmid", "missing_rrna", "duplicate")


def read_fasta(path):
    op = gzip.open if path.endswith(".gz") else open
    name, seq = None, []
    with op(path, "rt") as f:
        for line in f:
            if line.startswith(">"):
                if name is not None:
                    yield name, "".join(seq)
                name, seq = line[1:].split()[0], []
            else:
                seq.append(line.strip())
    if name is not None:
        yield name, "".join(seq)


def load_tsv(path):
    if not os.path.exists(path):
        return None
    rows = [l.rstrip("\n").split("\t") for l in open(path) if l.strip()]
    return [dict(zip(rows[0], r)) for r in rows[1:]]


def union_len(iv):
    iv = sorted(iv)
    tot, cs, ce = 0, None, None
    for s, e in iv:
        if cs is None or s > ce:
            if cs is not None:
                tot += ce - cs
            cs, ce = s, e
        else:
            ce = max(ce, e)
    if cs is not None:
        tot += ce - cs
    return tot


def subtract(iv, claimed):
    """Parts of interval iv=(s,e) not covered by the sorted list claimed."""
    s, e = iv
    out, cur = [], s
    for cs, ce in claimed:
        if ce <= cur or cs >= e:
            continue
        if cs > cur:
            out.append((cur, cs))
        cur = max(cur, ce)
    if cur < e:
        out.append((cur, e))
    return out


class Spans:
    """Aligned target spans of one element; answers 'is feature [fs,fe) whole inside one span'."""
    def __init__(self, spans):
        sp = sorted(spans)
        self.starts = [s for s, e in sp]
        self.pmax, m = [], -1
        for s, e in sp:
            m = max(m, e)
            self.pmax.append(m)

    def has(self, fs, fe, slack=5):
        i = bisect.bisect_right(self.starts, fs + slack) - 1
        return i >= 0 and self.pmax[i] >= fe - slack


def n50(lens):
    lens, acc = sorted(lens, reverse=True), 0
    for L in lens:
        acc += L
        if acc >= sum(lens) / 2:
            return L
    return 0


def ari(table):
    """Adjusted Rand index from a contingency table {(bin, label): weight}."""
    c2 = lambda x: x * (x - 1) / 2
    rows, cols = collections.Counter(), collections.Counter()
    for (b, l), w in table.items():
        rows[b] += w
        cols[l] += w
    n = sum(rows.values())
    if n < 2:
        return None
    sij = sum(c2(w) for w in table.values())
    sa, sb = sum(c2(w) for w in rows.values()), sum(c2(w) for w in cols.values())
    exp = sa * sb / c2(n)
    mx = (sa + sb) / 2
    return round((sij - exp) / (mx - exp), 4) if mx != exp else 1.0


def load_bins(path):
    """Returns (bin -> [contigs], contig -> seq or {})."""
    bins, seqs = collections.defaultdict(list), {}
    if os.path.isdir(path):
        for fn in sorted(os.listdir(path)):
            if fn.split(".")[-1] not in ("fa", "fna", "fasta", "gz") or fn.startswith("."):
                continue
            b = fn.rsplit(".gz", 1)[0].rsplit(".", 1)[0]
            for name, seq in read_fasta(os.path.join(path, fn)):
                bins[b].append(name)
                seqs[name] = seq
    else:
        for line in open(path):
            if not line.strip() or line.startswith("#"):
                continue
            c, b = line.rstrip("\n").split("\t")[:2]
            if c.lower() in ("contig", "contig_id", "@@sequenceid"):
                continue
            bins[b].append(c)
    return {b: list(dict.fromkeys(cs)) for b, cs in bins.items()}, seqs


def align(contigs, refs, threads, workdir, elems):
    """PAF of the contigs on the references. Chromosomes and plasmids are circular: each is indexed with its first
    `wrap` bp appended, so a contig across the origin aligns as one block (as two blocks it lost to a near-identical
    strain partner's single block; Schedar 12:55). unwrap() maps these alignments back to element coordinates."""
    fa = os.path.join(workdir, "contigs.fa")
    with open(fa, "w") as f:
        for n, s in contigs.items():
            f.write(f">{n}\n{s}\n")
    wrap = min(WRAP_MAX, -(-max(map(len, contigs.values()), default=1) // 100000) * 100000)
    mmi = f"{refs}.wrap{wrap // 1000}k.asm20.mmi"
    if not os.path.exists(mmi):
        ext, tmp_mmi = os.path.join(workdir, "refs_wrapped.fa"), f"{mmi}.{os.getpid()}.tmp"
        with open(ext, "w") as f:
            for cid, s in read_fasta(refs):
                f.write(f">{cid}\n{s + s[:wrap] if elems[cid]['kind'] != 'phage' else s}\n")
        subprocess.run(["minimap2", "-x", "asm20", "-d", tmp_mmi, ext], check=True, capture_output=True)
        os.replace(tmp_mmi, mmi)
    # -N 10: the appended copy of each origin region takes a secondary slot of its own
    p = subprocess.run(["minimap2", "-x", "asm20", "-c", "--cs", "-t", str(threads), "--secondary=yes", "-N", "10",
                        mmi, fa], check=True, capture_output=True, text=True)
    return p.stdout


def unwrap(x, L):
    """An alignment on a wrapped element (target coordinates up to L + wrap) as pieces in element coordinates:
    shifted back if it lies past the origin, split in two at the origin if it spans it. Each piece keeps the whole
    alignment's AS, so the claim weighs the joined alignment; matches and block length are counted per piece."""
    if x["te"] <= L:
        return [x]
    if x["ts"] >= L:
        return [dict(x, ts=x["ts"] - L, te=x["te"] - L)]
    cut = L - x["ts"]
    toks = re.findall(r"[:*+\-~][^:*+\-~]*", x["cs"])
    t = q = 0
    for i, k in enumerate(toks):
        op, arg = k[0], k[1:]
        tl = int(arg) if op == ":" else 1 if op == "*" else len(arg) if op == "-" else 0
        if t + tl > cut:  # this token crosses the origin: split it (a substitution never does)
            a, b = (f":{cut - t}", f":{t + tl - cut}") if op == ":" else (f"-{arg[:cut - t]}", f"-{arg[cut - t:]}")
            left, right = toks[:i] + [a], [b] + toks[i + 1:]
            q += cut - t if op == ":" else 0
            break
        t += tl
        q += int(arg) if op == ":" else 1 if op == "*" else len(arg) if op == "+" else 0
        if t == cut:
            left, right = toks[:i + 1], toks[i + 1:]
            break

    def stats(tk):
        m = sum(int(k[1:]) for k in tk if k[0] == ":")
        return m, m + sum(1 if k[0] == "*" else len(k) - 1 for k in tk if k[0] != ":")
    (m1, b1), (m2, b2) = stats(left), stats(right)
    # cs runs along the target; on the - strand that walks the query from its end
    q1, q2 = ((x["qs"], x["qs"] + q), (x["qs"] + q, x["qe"])) if x["strand"] == "+" else \
             ((x["qe"] - q, x["qe"]), (x["qs"], x["qe"] - q))
    return [dict(x, qs=q1[0], qe=q1[1], ts=x["ts"], te=L, nm=m1, al=b1, cs="".join(left)),
            dict(x, qs=q2[0], qe=q2[1], ts=0, te=x["te"] - L, nm=m2, al=b2, cs="".join(right))]


def cs_errors(cs, ts):
    """Base differences of a minimap2 short cs string as (target pos, bases, kind s/i/d)."""
    out, t, i = [], ts, 0
    while i < len(cs):
        op = cs[i]
        j = i + 1
        while j < len(cs) and cs[j] not in ":*+-~":
            j += 1
        arg = cs[i + 1:j]
        if op == ":":
            t += int(arg)
        elif op == "*":
            out.append((t, 1, "s"))
            t += 1
        elif op == "+":
            out.append((t, len(arg), "i"))
        elif op == "-":
            out.append((t, len(arg), "d"))
            t += len(arg)
        i = j
    return out


def misjoins(al, elems):
    """Intra-genome misjoins in one contig: consecutive >= 1 kb claimed alignments to one genome that are on
    different elements, on different strands, or not collinear (> 1 kb off; a wrap across a circular origin is fine),
    plus indels >= SV_BP inside one alignment."""
    n = sum(x["sv"] for x in al)
    al = sorted((x for x in al if x["te"] - x["ts"] >= 1000), key=lambda x: x["qs"])
    for x, y in zip(al, al[1:]):
        if x["aid"] == y["aid"]:
            continue  # pieces of one alignment (split at a large deletion: already counted in sv)
        if elems[x["t"]]["gid"] != elems[y["t"]]["gid"]:
            continue  # inter-genome join: counted as a chimeric contig
        if x["t"] != y["t"] or x["strand"] != y["strand"]:
            n += 1
            continue
        L = elems[x["t"]]["length"]
        qgap = y["qs"] - x["qe"]
        tgap = y["ts"] - x["te"] if x["strand"] == "+" else x["ts"] - y["te"]
        if min(abs(tgap - qgap), abs(tgap + L - qgap), abs(tgap - L - qgap)) > 1000:
            n += 1
    return n


def run_amber(tier, name, asm, contig_g, bins, workdir):
    """AMBER on the binning; gold standard = each contig's majority genome (contigs < 50% aligned left out)."""
    gs, bf = os.path.join(workdir, "gold.binning"), os.path.join(workdir, "bins.binning")
    with open(gs, "w") as f:
        f.write(f"@Version:0.9.1\n@SampleID:{tier}\n\n@@SEQUENCEID\tBINID\tLENGTH\n")
        for c, cnt in contig_g.items():
            if cnt and cnt.most_common(1)[0][1] >= 0.5 * len(asm[c]):
                f.write(f"{c}\t{cnt.most_common(1)[0][0]}\t{len(asm[c])}\n")
    with open(bf, "w") as f:
        f.write(f"@Version:0.9.1\n@SampleID:{tier}\n\n@@SEQUENCEID\tBINID\n")
        for b, cs in bins.items():
            for c in cs:
                f.write(f"{c}\t{b}\n")
    out = os.path.join(workdir, "amber")
    exe = os.path.join(TOOLS, "amber.py")
    p = subprocess.run([exe, "-g", gs, "-l", name, "--skip_gs", "--silent", "-o", out, bf],
                       capture_output=True, text=True)
    res = load_tsv(os.path.join(out, "results.tsv"))
    if p.returncode or not res:
        print(f"  AMBER failed: {p.stderr[-400:]}", file=sys.stderr)
        return None
    r = [x for x in res if x.get("Tool") == name and x.get("binning type", "genome") == "genome"][-1]
    keep = ["Adjusted Rand index (bp)", "Adjusted Rand index (seq)", "Average purity (bp)",
            "Average completeness (bp)", "Accuracy (bp)", "Percentage of binned bp", "Purity (bp)",
            "Completeness (bp)", ">0.9 completeness, <0.05 contamination", ">0.5 completeness, <0.1 contamination"]
    # AMBER 2.x writes snake_case columns (precision = purity, recall = completeness); name them as AMBER 1.x did
    v2 = {"adjusted_rand_index_bp": "Adjusted Rand index (bp)", "adjusted_rand_index_seq": "Adjusted Rand index (seq)",
          "precision_avg_bp": "Average purity (bp)", "recall_avg_bp": "Average completeness (bp)",
          "accuracy_bp": "Accuracy (bp)", "percentage_of_assigned_bps": "Percentage of binned bp",
          "precision_weighted_bp": "Purity (bp)", "recall_weighted_bp": "Completeness (bp)"}
    r = {v2.get(k, k): v for k, v in r.items()}
    o = {}
    for k in keep:
        for key in r:
            if key.startswith(k):
                try:
                    o[key] = round(float(r[key]), 4)
                except ValueError:
                    o[key] = r[key]
    if not o:
        print(f"  AMBER: no known columns in results.tsv ({', '.join(list(r)[:6])}, ...)", file=sys.stderr)
    return o


def load_refree(path):
    """bench/refree.py output: per-bin CheckM2, rRNA, tRNA, GUNC, MIMAG tier."""
    rows = load_tsv(os.path.join(path, "refree.tsv") if os.path.isdir(path) else path)
    if rows is None:
        sys.exit(f"no refree table at {path}")
    out = {}
    for r in rows:
        d = {}
        for k, v in r.items():
            if k == "bin":
                continue
            try:
                d[k] = float(v) if v not in ("", "NA") else None
            except ValueError:
                d[k] = v
        out[r["bin"]] = d
    return out


def mimag(comp, cont, rr, n_aa):
    """MIMAG tier (Bowers et al. 2017). rr = set of rRNA types present."""
    if comp is None or cont is None:
        return None
    if comp > 90 and cont < 5 and {"5S", "16S", "23S"} <= rr and n_aa >= 18:
        return "HQ"
    if comp >= 50 and cont < 10:
        return "MQ"
    return "LQ"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tier", required=True)
    ap.add_argument("--contigs")
    ap.add_argument("--bins")
    ap.add_argument("--name", required=True)
    ap.add_argument("--min-contig", type=int, default=0, help="ignore contigs shorter than this (assembly metrics)")
    ap.add_argument("--allow-shared", action="store_true", help="contigs may sit in several bins")
    ap.add_argument("--refree", help="bench/refree.py output dir (CheckM2, rRNA/tRNA, GUNC, MIMAG)")
    ap.add_argument("--checkm2", help="CheckM2 quality_report.tsv alone (older form of --refree)")
    ap.add_argument("--amber", action="store_true", help="run AMBER on the binning (~1 min)")
    ap.add_argument("--wall", default="", help="wall-clock of the method, free text, e.g. '14m 2t'")
    ap.add_argument("--note", default="")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--out", help="JSON output (default bench/results/<tier>/<name>.json)")
    ap.add_argument("--leaderboard", action="store_true", help="append/replace the rows in bench/LEADERBOARD.md")
    ap.add_argument("--per-genome", action="store_true", help="print the per-genome table")
    ap.add_argument("--per-bin", help="write the per-bin table (truth, labels, reference-free) as TSV here")
    ap.add_argument("--contig-map", help="write the contig -> genome truth map (TSV) here; refused if the file exists")
    ap.add_argument("--overwrite-map", action="store_true", help="let --contig-map replace an existing file")
    a = ap.parse_args()
    if a.contig_map and os.path.lexists(a.contig_map) and not a.overwrite_map:  # a shared map was overwritten twice (Altais post 114)
        sys.exit(f"score.py: --contig-map {a.contig_map} exists; refusing to overwrite it (pass --overwrite-map to replace it)")
    t0 = time.time()
    tier = os.path.basename(os.path.normpath(a.tier))

    # truth
    elems, genomes = {}, {}
    for r in load_tsv(f"{a.tier}/genomes.tsv"):
        genomes[r["gid"]] = r
    for r in load_tsv(f"{a.tier}/truth/abundance.tsv"):
        elems[r["cid"]] = dict(gid=r["gid"], kind=r["kind"], length=int(r["length"]), cov=float(r["cov_total"]))
    gcov = {g: max(e["cov"] for e in elems.values() if e["gid"] == g and e["kind"] != "plasmid") for g in genomes}
    chrom_len = collections.Counter()
    gel = collections.defaultdict(list)  # gid -> its element ids
    for c, e in elems.items():
        gel[e["gid"]].append(c)
        if e["kind"] != "plasmid":
            chrom_len[e["gid"]] += e["length"]
    taxo = {r["gid"]: r for r in (load_tsv(f"{a.tier}/truth/taxonomy.tsv") or [])}
    feats = {}
    for kind in ("genes", "rrna", "trna"):
        rows = load_tsv(f"{a.tier}/truth/{kind}.tsv")
        if rows is None:
            print(f"  note: {a.tier}/truth/{kind}.tsv missing (run bench/tiers/annotate.py); "
                  f"{kind} metrics skipped", file=sys.stderr)
            continue
        d = collections.defaultdict(list)
        for r in rows:
            d[r["cid"]].append((int(r["start"]), int(r["end"]), r.get("type") or r.get("aa") or r.get("strand")))
        feats[kind] = d
    ref_rrna = {g: {f[2] for t in gel[g] for f in feats.get("rrna", {}).get(t, [])} for g in genomes}

    # inputs
    bins, seqs = load_bins(a.bins) if a.bins else ({}, {})
    c2bs = collections.defaultdict(list)
    for b, cs in bins.items():
        for c in cs:
            c2bs[c].append(b)
    shared = [c for c, bs in c2bs.items() if len(bs) > 1]
    if shared and not a.allow_shared:
        sys.exit(f"{len(shared)} contigs are in more than one bin, e.g. {shared[:3]}; "
                 f"pass --allow-shared to score each bin on its own contigs")
    if a.contigs:
        seqs = {n: s for n, s in read_fasta(a.contigs)}
    if not seqs:
        sys.exit("need --contigs, or --bins as a FASTA directory")
    missing = [c for c in c2bs if c not in seqs]
    if missing:
        sys.exit(f"{len(missing)} binned contigs not in --contigs, e.g. {missing[:3]}")
    asm = {n: s for n, s in seqs.items() if len(s) >= a.min_contig or n in c2bs}

    with tempfile.TemporaryDirectory() as tmp:
        paf = align(asm, f"{a.tier}/truth/refs.fna", a.threads, tmp, elems)

    # per-contig attribution
    alns = collections.defaultdict(list)
    seen = set()
    for line in paf.splitlines():
        r = line.split("\t")
        tags = dict(t.split(":", 1) for t in r[12:])
        x = dict(qs=int(r[2]), qe=int(r[3]), t=r[5], ts=int(r[7]), te=int(r[8]),
                 nm=int(r[9]), al=int(r[10]), AS=int(tags.get("AS", "i:0")[2:]),
                 tp=tags.get("tp", "A:P")[2:], strand=r[4], cs=tags.get("cs", "Z:")[2:])
        for y in unwrap(x, elems[x["t"]]["length"]):
            # the same hit to an origin region and to its appended copy: keep the first (primaries come first)
            key = (r[0], y["t"], y["ts"], y["te"], y["qs"], y["qe"], y["strand"])
            if key not in seen:
                seen.add(key)
                alns[r[0]].append(y)
    contig_g = {}      # contig -> Counter(gid -> bp)
    contig_t = {}      # contig -> list of (cid, ts, te) claimed alignments
    contig_e = {}      # contig -> list of claimed alignments with their base differences inside the claimed span
    ambiguous_bp = 0

    def claim(c, pref):
        """Greedy best-AS claims of a contig's query span; an equal-AS tie goes to genome `pref` (the bin's
        majority genome), so a region identical in two strains is not contamination in the right bin."""
        nonlocal ambiguous_bp
        al = sorted(alns.get(c, []), key=lambda x: (-x["AS"], elems[x["t"]]["gid"] != pref))
        top = {x["AS"] for x in al if x["tp"] in ("P", "I")}
        # primaries, plus secondaries to pref that score the same as a primary (they sort first, so pref wins the tie)
        prim = [x for x in al if x["tp"] in ("P", "I") or (pref and elems[x["t"]]["gid"] == pref and x["AS"] in top)]
        claimed, cnt, tl, el = [], collections.Counter(), [], []
        for x in prim:
            parts = subtract((x["qs"], x["qe"]), claimed)
            got = sum(e - s for s, e in parts)
            if got < 50:
                continue
            cnt[elems[x["t"]]["gid"]] += got
            n_before = len(tl)
            # target span scaled to the claimed share (approximate for partial claims)
            if got >= 0.9 * (x["qe"] - x["qs"]):
                tl.append((x["t"], x["ts"], x["te"]))
            else:
                for s, e in parts:
                    f0 = (s - x["qs"]) / (x["qe"] - x["qs"]); f1 = (e - x["qs"]) / (x["qe"] - x["qs"])
                    span = x["te"] - x["ts"]
                    tl.append((x["t"], x["ts"] + int(f0 * span), x["ts"] + int(f1 * span)))
            claimed = sorted(claimed + [(x["qs"], x["qe"])])
            errs = cs_errors(x["cs"], x["ts"])
            # an indel >= SV_BP inside one alignment is a structural error (minimap2 asm20 spans a 20 kb deletion
            # in one alignment): counted as a misjoin, and a deleted target stretch is not recovered by this contig
            sv = [d for d in errs if d[1] >= SV_BP and d[2] in "id" and any(s <= d[0] < e for _, s, e in tl[n_before:])]
            dels = sorted((d[0], d[0] + d[1]) for d in sv if d[2] == "d")
            errs = [d for d in errs if d not in sv]
            pieces = [(t, s2, e2) for t, s, e in tl[n_before:] for s2, e2 in subtract((s, e), dels) if e2 > s2]
            tl[n_before:] = pieces
            for k, (t, s, e) in enumerate(pieces):
                el.append(dict(t=t, ts=s, te=e, qs=x["qs"], qe=x["qe"], strand=x["strand"], aid=id(x),
                               sv=len(sv) if k == 0 else 0, errs=[d for d in errs if s <= d[0] < e]))
            # equally good alignment to another genome over the same span = ambiguous (identical strain region)
            for y in al:
                if y is not x and y["tp"] == "S" and y["AS"] == x["AS"] and elems[y["t"]]["gid"] != elems[x["t"]]["gid"]:
                    ambiguous_bp += got
                    break
        contig_g[c] = cnt
        contig_t[c] = tl
        contig_e[c] = el

    for c in asm:
        claim(c, None)
    bin_major = {}
    for b, cs in bins.items():
        bp = collections.Counter()
        for c in cs:
            bp.update(contig_g[c])
        bin_major[b] = bp.most_common(1)[0][0] if bp else None
    ambiguous_bp = 0
    for c in asm:
        bs = c2bs.get(c, [])
        claim(c, bin_major[bs[0]] if bs else None)

    def chimeric(c):
        cnt = contig_g[c]
        if len(cnt) < 2:
            return False
        second = sorted(cnt.values())[-2]
        return second >= 500 and second >= 0.05 * len(asm[c])

    if a.contig_map:
        with open(a.contig_map, "w") as f:
            f.write("contig\tlength\tgenome\tgenome_bp\tsecond_genome\tsecond_bp\tunaligned_bp\tchimeric\tbin\n")
            for c in asm:
                mc = contig_g[c].most_common(2) + [("", 0), ("", 0)]
                f.write(f"{c}\t{len(asm[c])}\t{mc[0][0]}\t{mc[0][1]}\t{mc[1][0]}\t{mc[1][1]}\t"
                        f"{len(asm[c]) - sum(contig_g[c].values())}\t{int(chimeric(c))}\t{','.join(c2bs.get(c, []))}\n")

    # ---- assembly metrics
    lens = [len(s) for s in asm.values()]
    tot = sum(lens)
    cov_iv = collections.defaultdict(list)  # element -> target intervals from all contigs
    for c, tl in contig_t.items():
        for t, s, e in tl:
            cov_iv[t].append((s, e))
    elem_frac = {t: union_len(cov_iv.get(t, [])) / elems[t]["length"] for t in elems}
    chrom_cov = lambda ivs, g: sum(union_len(ivs.get(t, [])) for t in gel[g] if elems[t]["kind"] != "plasmid")
    genome_frac = {g: chrom_cov(cov_iv, g) / chrom_len[g] for g in genomes}
    n_chim = sum(chimeric(c) for c in asm)
    unaligned = sum(len(asm[c]) - sum(contig_g[c].values()) for c in asm)
    assembly = dict(contigs=len(asm), total_bp=tot, n50=n50(lens), contigs_ge_1k=sum(L >= 1000 for L in lens),
                    chimeric_contigs=n_chim, chimeric_bp=sum(len(asm[c]) for c in asm if chimeric(c)),
                    unaligned_bp=unaligned, ambiguous_bp=ambiguous_bp,
                    genomes_frac_ge90=sum(genome_frac[g] >= 0.9 for g in genomes if genomes[g]["kind"] == "genome"),
                    genomes_frac_ge50=sum(genome_frac[g] >= 0.5 for g in genomes if genomes[g]["kind"] == "genome"))

    # tie each result to the scorer that made it (Altais): sha256 of this file, and the repo commit if it is clean
    sha = hashlib.sha256(open(os.path.abspath(__file__), "rb").read()).hexdigest()
    git = subprocess.run(["git", "-C", BENCH, "log", "-1", "--format=%h", "--", "score.py"], capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "-C", BENCH, "diff", "--quiet", "HEAD", "--", "score.py"]).returncode != 0
    out = dict(name=a.name, tier=tier, date=datetime.date.today().isoformat(), wall=a.wall, note=a.note,
               scorer=dict(sha256=sha, commit=git + ("-dirty" if dirty else "")),
               assembly=assembly, genome_frac={g: round(v, 4) for g, v in genome_frac.items()})

    if bins:
        out["binning"] = score_bins(a, tier, genomes, elems, gel, gcov, chrom_len, chrom_cov, taxo, feats, ref_rrna, alns,
                                    asm, contig_g, contig_t, contig_e, bins, cov_iv, genome_frac, elem_frac)
    out["score_seconds"] = round(time.time() - t0, 1)

    path = a.out or os.path.join(BENCH, "results", tier, f"{a.name}.json")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    json.dump(out, open(path, "w"), indent=1)
    report(a, out, path)
    if a.leaderboard and bins:
        update_leaderboard(out)


def ends_overlap(seq, kmin=21, kmax=200):
    """True if the contig's start repeats at its end (a circular contig written with its overlap)."""
    return any(seq[:k] == seq[-k:] for k in range(kmin, min(kmax, len(seq) // 2) + 1))


def fidelity(g, cs, asm, contig_e, elems, gel, chrom_len):
    """How close a bin is to its true genome g: share of g's chromosome recovered at >= 99% and >= 99.9% identity
    (per 1 kb window of the true genome), base differences, misjoins, and whether each chromosome is one contig."""
    chroms = [t for t in gel[g] if elems[t]["kind"] != "plasmid"]
    cov = {t: [0] * (elems[t]["length"] // W + 1) for t in chroms}
    err = {t: [0] * (elems[t]["length"] // W + 1) for t in chroms}
    ev = collections.Counter()
    one = {t: 0 for t in chroms}   # longest single-contig cover of each chromosome
    one_c = {}
    mj = aligned = 0
    for c in cs:
        mj += misjoins(contig_e[c], elems)
        per_t = collections.defaultdict(list)
        for x in contig_e[c]:
            t = x["t"]
            if t not in cov:
                continue
            per_t[t].append((x["ts"], x["te"]))
            aligned += x["te"] - x["ts"]
            for w in range(x["ts"] // W, (x["te"] - 1) // W + 1):
                cov[t][w] += min(x["te"], (w + 1) * W) - max(x["ts"], w * W)
            for pos, n, k in x["errs"]:
                err[t][min(pos // W, len(err[t]) - 1)] += n
                ev[k] += 1
                ev[k + "_bp"] += n
        for t, v in per_t.items():
            u = union_len(v)
            if u > one[t]:
                one[t], one_c[t] = u, c
    L = chrom_len[g]
    rec = {}
    for thr in (0.99, 0.999):
        bp = 0
        for t in chroms:
            for w, cv in enumerate(cov[t]):
                wl = min(W, elems[t]["length"] - w * W)
                if cv and 1 - err[t][w] / cv >= thr:
                    bp += min(cv, wl)
        rec[thr] = round(100 * bp / L, 2)
    single = all(one[t] >= 0.99 * elems[t]["length"] for t in chroms)
    return dict(id99_recovered=rec[0.99], id999_recovered=rec[0.999],
                subs_per_100kb=round(1e5 * ev["s"] / aligned, 2) if aligned else None,
                indels_per_100kb=round(1e5 * (ev["i"] + ev["d"]) / aligned, 2) if aligned else None,
                misjoins=mj, single_contig_chrom=single,
                circular=single and all(ends_overlap(asm[one_c[t]]) for t in chroms))


def score_bins(a, tier, genomes, elems, gel, gcov, chrom_len, chrom_cov, taxo, feats, ref_rrna, alns,
               asm, contig_g, contig_t, contig_e, bins, cov_iv, genome_frac, elem_frac):
    kind = lambda g: genomes[g]["kind"] if g else None
    partner = {g: genomes[g]["partner"] or None for g in genomes}
    binrows, bin_iv, bin_cnt = {}, {}, {}
    for b, cs in bins.items():
        size = sum(len(asm[c]) for c in cs)
        cnt = collections.Counter()
        iv = collections.defaultdict(list)
        for c in cs:
            cnt.update(contig_g[c])
            for t, s, e in contig_t[c]:
                iv[t].append((s, e))
        bin_iv[b] = iv
        bin_cnt[b] = cnt
        g, bp = cnt.most_common(1)[0] if cnt else (None, 0)
        comp = chrom_cov(iv, g) / chrom_len[g] if g else 0.0
        # content completeness: a reference base counts if any alignment of a bin contig (secondaries included) covers
        # it at >= 99% identity, so collapsed repeat copies are not missing (completeness above is placed: primaries)
        civ = collections.defaultdict(list)
        for c in cs:
            for x in alns.get(c, []):
                if not g or elems[x["t"]]["gid"] != g:
                    continue
                # an indel >= SV_BP (a collapsed repeat copy) is left out of the identity and its deleted stretch
                # is not covered, as in the placed intervals; the rest of the alignment still counts (Schedar 15:49:
                # one 46.7 kb deletion dropped a whole 383 kb alignment of g29's reassembled bin)
                sv = [d for d in cs_errors(x["cs"], x["ts"]) if d[1] >= SV_BP and d[2] in "id"]
                if x["nm"] >= 0.99 * (x["al"] - sum(d[1] for d in sv)):
                    dels = sorted((d[0], d[0] + d[1]) for d in sv if d[2] == "d")
                    civ[x["t"]].extend((s2, e2) for s2, e2 in subtract((x["ts"], x["te"]), dels) if e2 > s2)
        content = chrom_cov(civ, g) / chrom_len[g] if g else 0.0
        aligned = sum(cnt.values())
        own = bp
        part = cnt.get(partner.get(g), 0) if g else 0
        phage = sum(v for x, v in cnt.items() if kind(x) == "phage" and x != g)
        other = aligned - own - part - phage
        unal = size - aligned
        second = cnt.most_common(2)[1][1] if len(cnt) > 1 else 0
        r = dict(bin=b, size=size, n_contigs=len(cs), n50=n50([len(asm[c]) for c in cs]), genome=g,
                 genome_kind=kind(g), completeness=round(100 * comp, 2), content_completeness=round(100 * content, 2),
                 contamination=round(100 * (1 - own / size), 2) if size else 100.0,
                 foreign_partner=round(100 * part / size, 2) if size else 0,
                 foreign_other=round(100 * other / size, 2) if size else 0,
                 foreign_phage=round(100 * phage / size, 2) if size else 0,
                 foreign_unaligned=round(100 * unal / size, 2) if size else 0,
                 n_genomes=len([v for v in cnt.values() if v >= 0.01 * size]),
                 second_frac=round(second / size, 4) if size else 0)
        # genes / rRNA / tRNA of g whole inside one aligned span of the bin
        if g and kind(g) == "genome":
            sp = {t: Spans(v) for t, v in iv.items() if elems[t]["gid"] == g}
            if "genes" in feats:
                tot_g = hit = 0
                for t in gel[g]:
                    if elems[t]["kind"] == "plasmid":
                        continue
                    for fs, fe, _ in feats["genes"].get(t, []):
                        tot_g += 1
                        hit += t in sp and sp[t].has(fs, fe)
                r["gene_completeness"] = round(100 * hit / tot_g, 2) if tot_g else None
            if "rrna" in feats:
                rr = set()
                for t in gel[g]:
                    for fs, fe, typ in feats["rrna"].get(t, []):
                        if t in sp and sp[t].has(fs, fe, slack=max(5, (fe - fs) // 10)):
                            rr.add(typ)
                r["rrna_truth"] = ",".join(sorted(rr))
            if "trna" in feats:
                aa = set()
                for t in gel[g]:
                    for fs, fe, x in feats["trna"].get(t, []):
                        if x in AA20 and t in sp and sp[t].has(fs, fe):
                            aa.add(x)
                r["trna_aa_truth"] = len(aa)
            if "rrna" in feats and "trna" in feats:
                r["mimag_truth"] = mimag(r["completeness"], r["contamination"], rr, len(aa))
            r.update(fidelity(g, cs, asm, contig_e, elems, gel, chrom_len))
        binrows[b] = r

    # per genome: best bin and loss split
    def cls(r):
        if r["completeness"] >= 90 and r["contamination"] <= 5:
            return 2
        if r["completeness"] >= 50 and r["contamination"] <= 10:
            return 1
        return 0
    g_bins = collections.defaultdict(set)  # genome -> bins holding any of its sequence
    for b, iv in bin_iv.items():
        for t in iv:
            g_bins[elems[t]["gid"]].add(b)
    per_g = {}
    for g in genomes:
        cands = [r for r in binrows.values() if r["genome"] == g]
        best = max(cands, key=lambda r: (cls(r), r["completeness"] - 5 * r["contamination"]), default=None)
        L = chrom_len[g]
        B = chrom_cov(bin_iv[best["bin"]], g) if best else 0
        allb = collections.defaultdict(list)
        for b in g_bins[g]:
            for t, v in bin_iv[b].items():
                if elems[t]["gid"] == g:
                    allb[t] += v
        BO = chrom_cov(allb, g)
        A = genome_frac[g] * L
        tx = taxo.get(g, {})
        per_g[g] = dict(gid=g, kind=kind(g), role=genomes[g]["role"], domain=tx.get("domain", ""),
                        phylum=genomes[g]["phylum"], gc=float(genomes[g]["gc"] or 0), cov=round(gcov[g], 2),
                        asm_frac=round(100 * genome_frac[g], 1),
                        best_bin=best["bin"] if best else None,
                        completeness=best["completeness"] if best else 0.0,
                        content_completeness=best["content_completeness"] if best else 0.0,
                        contamination=best["contamination"] if best else None,
                        gene_completeness=best.get("gene_completeness") if best else None,
                        cls=cls(best) if best else 0, n_bins=len(cands),
                        loss=dict(in_best_bin=round(100 * B / L, 2), in_other_bins=round(100 * (BO - B) / L, 2),
                                  unbinned=round(100 * max(0, A - BO) / L, 2),
                                  not_assembled=round(100 * (1 - genome_frac[g]), 2)))
        # u(g): completeness x purity (share of the bin's bp from g) of the bin holding the most of g's chromosome
        hold = max(g_bins[g], key=lambda b: (chrom_cov(bin_iv[b], g), b), default=None)
        per_g[g]["u"] = round(chrom_cov(bin_iv[hold], g) / L * bin_cnt[hold][g] / binrows[hold]["size"], 4) if hold else 0.0
        per_g[g]["nc_intact"] = per_g[g]["cls"] == 2 and (per_g[g]["gene_completeness"] or 0) >= 90
        for k in ("id99_recovered", "id999_recovered", "subs_per_100kb", "indels_per_100kb", "misjoins",
                  "single_contig_chrom", "circular"):
            per_g[g][k] = best.get(k) if best else None
        per_g[g]["levels"] = [lv for lv, c, x in LEVELS
                              if any(r["completeness"] >= c and r["contamination"] <= x for r in cands)]
        per_g[g]["levels_content"] = [lv for lv, c, x in LEVELS
                                      if any(r["content_completeness"] >= c and r["contamination"] <= x for r in cands)]

    # plasmids: share of plasmid length in the host's best bin
    plas = []
    for t, e in elems.items():
        if e["kind"] != "plasmid":
            continue
        bb = per_g[e["gid"]]["best_bin"]
        placed = union_len(bin_iv[bb].get(t, [])) / e["length"] if bb else 0.0
        plas.append(dict(cid=t, gid=e["gid"], length=e["length"], assembled=round(elem_frac[t], 3),
                         in_host_bin=round(placed, 3)))

    # error labels per bin
    for b, r in binrows.items():
        g, lab = r["genome"], []
        if r["genome_kind"] == "genome":
            for k, col in (("chimera", "foreign_other"), ("strain_mix", "foreign_partner"),
                           ("phage", "foreign_phage"), ("unaligned", "foreign_unaligned")):
                if r[col] >= 100 * LABEL_FRAC:
                    lab.append(k)
            P = per_g[g]
            if P["best_bin"] == b:
                if P["loss"]["in_other_bins"] >= 100 * LOSS_FRAC:
                    lab.append("split")
                if P["loss"]["unbinned"] >= 100 * LOSS_FRAC:
                    lab.append("unbinned")
                if P["loss"]["not_assembled"] >= 100 * LOSS_FRAC:
                    lab.append("not_assembled")
                if any(p["gid"] == g and p["assembled"] >= 0.5 and p["in_host_bin"] < 0.5 for p in plas):
                    lab.append("missing_plasmid")
                if "rrna_truth" in r and r["completeness"] >= 50 and not ref_rrna[g] <= set(r["rrna_truth"].split(",")):
                    lab.append("missing_rrna")
            elif r["completeness"] >= 10:
                lab.append("duplicate")
        r["labels"] = ",".join(lab)

    G = [g for g in genomes if kind(g) == "genome"]
    nc = [g for g in G if per_g[g]["cls"] == 2]
    mq = [g for g in G if per_g[g]["cls"] >= 1]

    def breakdown(groups):
        return {k: dict(n=len(gs), nc=sum(per_g[g]["cls"] == 2 for g in gs),
                        nc_intact=sum(per_g[g]["nc_intact"] for g in gs),
                        mq=sum(per_g[g]["cls"] >= 1 for g in gs),
                        asm90=sum(genome_frac[g] >= 0.9 for g in gs)) for k, gs in groups.items()}
    bands = breakdown({nm: [g for g in G if lo <= gcov[g] < hi] for nm, lo, hi in BANDS})
    by_domain = breakdown({d: [g for g in G if per_g[g]["domain"] == d] for d in sorted({per_g[g]["domain"] for g in G})})
    by_phylum = breakdown({p: [g for g in G if per_g[g]["phylum"] == p] for p in sorted({per_g[g]["phylum"] for g in G})})
    gcs = sorted(per_g[g]["gc"] for g in G)
    t1, t2 = gcs[len(gcs) // 3], gcs[2 * len(gcs) // 3]
    by_gc = breakdown({f"<{t1}": [g for g in G if per_g[g]["gc"] < t1],
                       f"{t1}-{t2}": [g for g in G if t1 <= per_g[g]["gc"] < t2],
                       f">={t2}": [g for g in G if per_g[g]["gc"] >= t2]})

    pairs = sorted({tuple(sorted((g, partner[g]))) for g in G if partner[g]})
    strain = [dict(pair=f"{p[0]}+{p[1]}", ani=genomes[p[0]]["pair_ani"],
                   cov=[round(gcov[p[0]], 1), round(gcov[p[1]], 1)],
                   cls=[per_g[p[0]]["cls"], per_g[p[1]]["cls"]],
                   # each strain has a bin of its own (a bin where it is the majority genome); a strain with no
                   # such bin used to count as "separate" because None != the partner's bin (Rukbat 15:0x, P7)
                   separate_bins=per_g[p[0]]["best_bin"] is not None and per_g[p[1]]["best_bin"] is not None
                   and per_g[p[0]]["best_bin"] != per_g[p[1]]["best_bin"]) for p in pairs]

    # phages: assembled fraction, and how much of the assembled phage sits in a prokaryote-majority bin
    phg = []
    for g in genomes:
        if kind(g) != "phage":
            continue
        in_prok = sum(contig_g[c].get(g, 0) for b, cs in bins.items() if binrows[b]["genome_kind"] == "genome"
                      for c in cs)
        phg.append(dict(gid=g, assembled=round(genome_frac[g], 3), bp_in_genome_bins=in_prok))

    # community DNA: read-bp (length x coverage) of prokaryote chromosomes + plasmids, where it ends up
    dna = collections.Counter({k: 0 for k in ("total", "assembled", "binned", "best_bin", "mq_bins", "nc_bins")})
    for g in G:
        bb = per_g[g]["best_bin"]
        allb = collections.defaultdict(list)
        for b in g_bins[g]:
            for t, v in bin_iv[b].items():
                allb[t] += v
        for t in gel[g]:
            w = elems[t]["cov"]
            dna["total"] += elems[t]["length"] * w
            dna["assembled"] += union_len(cov_iv.get(t, [])) * w
            dna["binned"] += union_len(allb.get(t, [])) * w
            inb = union_len(bin_iv[bb].get(t, [])) * w if bb else 0
            dna["best_bin"] += inb
            if per_g[g]["cls"] >= 1:
                dna["mq_bins"] += inb
            if per_g[g]["cls"] == 2:
                dna["nc_bins"] += inb
    community = {k: round(100 * v / dna["total"], 2) for k, v in dna.items() if k != "total"}

    # AMBER-style truth metrics, own implementation (ARI over binned contigs with a majority genome)
    tab_bp, tab_seq = collections.Counter(), collections.Counter()
    for b, cs in bins.items():
        for c in cs:
            cnt = contig_g[c]
            if cnt and cnt.most_common(1)[0][1] >= 0.5 * len(asm[c]):
                lab = cnt.most_common(1)[0][0]
                tab_bp[(b, lab)] += len(asm[c])
                tab_seq[(b, lab)] += 1
    real = [r for r in binrows.values()]
    amber_own = dict(ari_bp=ari(tab_bp), ari_seq=ari(tab_seq),
                     avg_purity=round(sum(100 - r["contamination"] for r in real) / len(real), 2) if real else None,
                     avg_completeness_genomes=round(sum(per_g[g]["completeness"] for g in G) / len(G), 2))

    nbins = len(binrows)
    binned_bp = sum(r["size"] for r in binrows.values())
    tot = sum(len(s) for s in asm.values())
    kept = [r for r in binrows.values() if r["completeness"] >= 50 and r["genome_kind"] == "genome"]
    binning_misjoins = sum(r.get("misjoins") or 0 for r in kept)
    label_counts = {k: sum(k in r["labels"].split(",") for r in kept) for k in CONTAM_LABELS + LOSS_LABELS}
    binning = dict(bins=nbins, binned_bp=binned_bp, binned_frac_of_asm=round(binned_bp / tot, 4),
                   nc=len(nc), nc_intact=sum(per_g[g]["nc_intact"] for g in G), mq=len(mq), n_genomes=len(G),
                   levels={lv: sum(lv in per_g[g]["levels"] for g in G) for lv, c, x in LEVELS},
                   genome_equivalents=round(sum(per_g[g]["u"] for g in G), 3),
                   levels_content={lv: sum(lv in per_g[g]["levels_content"] for g in G) for lv, c, x in LEVELS},
                   levels_id999={lv: sum(lv in per_g[g]["levels"] and (per_g[g]["id999_recovered"] or 0) >= c
                                         for g in G) for lv, c, x in LEVELS},
                   single_contig_chroms=sum(bool(per_g[g]["single_contig_chrom"]) and per_g[g]["cls"] >= 1 for g in G),
                   circular_chroms=sum(bool(per_g[g]["circular"]) and per_g[g]["cls"] >= 1 for g in G),
                   mean_id999_nc=round(sum(per_g[g]["id999_recovered"] for g in nc) / len(nc), 2) if nc else None,

                   bands=bands, by_domain=by_domain, by_gc=by_gc, by_phylum=by_phylum,
                   strain_pairs=strain, strain_pairs_both_nc=sum(s["cls"] == [2, 2] for s in strain),
                   strain_pairs_both_mq=sum(min(s["cls"]) >= 1 for s in strain),
                   chimeric_bins=sum(1 for r in binrows.values() if r["second_frac"] >= 0.1),
                   kept_bins=len(kept), labels_in_kept_bins=label_counts,
                   mean_contam_bins_ge50=round(sum(r["contamination"] for r in kept) / len(kept), 2) if kept else None,
                   community_dna=community,
                   plasmids=plas, plasmids_in_host_bin=sum(p["in_host_bin"] >= 0.5 for p in plas),
                   plasmids_assembled=sum(p["assembled"] >= 0.5 for p in plas), n_plasmids=len(plas),
                   phages=phg, amber_own=amber_own, per_genome=per_g)
    binning["misjoins_in_kept_bins"] = binning_misjoins
    # every output bin is a claim: each bin is exactly one of best (its genome's best bin), redundant (another bin of a
    # genome, >= 10% of it), fragment (< 10% of its genome, prokaryote), phage, or unaligned (no genome)
    ob = collections.Counter({k: 0 for k in ("best", "redundant", "fragment", "phage", "unaligned")})
    for b, r in binrows.items():
        g = r["genome"]
        if not g:
            ob["unaligned"] += 1
        elif r["genome_kind"] != "genome":
            ob["phage"] += 1
        elif per_g[g]["best_bin"] == b:
            ob["best"] += 1
        elif r["completeness"] >= 10:
            ob["redundant"] += 1
        else:
            ob["fragment"] += 1
    binning["output_bins"] = dict(ob, total=nbins)

    # reference-free (standard) metrics and their disagreement with truth
    rf = load_refree(a.refree) if a.refree else None
    if a.checkm2 and not rf:
        rf = {}
        for r in load_tsv(a.checkm2):
            rf[r["Name"]] = dict(checkm2_completeness=float(r["Completeness"]),
                                 checkm2_contamination=float(r["Contamination"]))
    if rf is not None:
        miss = [b for b in binrows if b not in rf]
        if miss:
            print(f"  note: {len(miss)} bins have no reference-free row, e.g. {miss[:3]}", file=sys.stderr)
        for b, r in binrows.items():
            for k, v in rf.get(b, {}).items():
                r[k] = v
        binning["standard"] = standard_summary(binrows, rf)
    if a.amber:
        with tempfile.TemporaryDirectory() as tmp:
            binning["amber"] = run_amber(tier, a.name, asm, contig_g, bins, tmp)
    binning["bins_table"] = list(binrows.values())
    if a.per_bin:
        cols = list(dict.fromkeys(k for r in binrows.values() for k in r))
        with open(a.per_bin, "w") as f:
            f.write("\t".join(cols) + "\n")
            for r in binrows.values():
                f.write("\t".join("" if r.get(k) is None else str(r.get(k)) for k in cols) + "\n")
    return binning


def standard_summary(binrows, rf):
    """CheckM2/MIMAG/GUNC counts, and where they disagree with the truth."""
    R = [r for r in binrows.values() if r.get("checkm2_completeness") is not None]
    ck = lambda r, c, x: r["checkm2_completeness"] >= c and r["checkm2_contamination"] <= x
    tr = lambda r, c, x: r["completeness"] >= c and r["contamination"] <= x
    gunc_fail = lambda r: str(r.get("gunc_pass", "")).lower() in ("false", "0", "0.0")
    s = dict(bins_with_refree=len(R),
             checkm2_levels={lv: sum(ck(r, c, x) for r in R) for lv, c, x in LEVELS},
             truth_levels_bins={lv: sum(tr(r, c, x) for r in binrows.values()) for lv, c, x in LEVELS},
             checkm2_nc_bins=sum(ck(r, 90, 5) for r in R), checkm2_mq_bins=sum(ck(r, 50, 10) for r in R),
             mimag_hq_bins=sum(r.get("mimag") == "HQ" for r in R), mimag_mq_bins=sum(r.get("mimag") == "MQ" for r in R),
             mimag_hq_truth_bins=sum(r.get("mimag_truth") == "HQ" for r in binrows.values()),
             gunc_flagged_bins=sum(gunc_fail(r) for r in R) if any("gunc_pass" in r for r in R) else None)
    # CheckM2 says NC but truth does not; truly contaminated (>5%) bins CheckM2 calls clean (<=5%)
    false_nc = [r for r in R if ck(r, 90, 5) and not tr(r, 90, 5)]
    hidden = [r for r in R if r["completeness"] >= 50 and r["contamination"] > 5 and r["checkm2_contamination"] <= 5]
    s["checkm2_nc_not_truth_nc"] = len(false_nc)
    s["checkm2_nc_not_truth_nc_bins"] = [dict(bin=r["bin"], labels=r["labels"], comp=r["completeness"],
                                              cont=r["contamination"]) for r in false_nc]
    s["contaminated_hidden_from_checkm2"] = len(hidden)
    s["contaminated_hidden_from_checkm2_and_gunc"] = sum(not gunc_fail(r) for r in hidden)
    by = collections.Counter()
    for r in hidden:
        for k in CONTAM_LABELS:
            if k in r["labels"].split(","):
                by[k] += 1
    s["hidden_by_label"] = dict(by)
    s["contaminated_truth"] = sum(1 for r in R if r["completeness"] >= 50 and r["contamination"] > 5)
    d_comp = [r["checkm2_completeness"] - r["completeness"] for r in R if r["completeness"] >= 50]
    d_cont = [r["checkm2_contamination"] - r["contamination"] for r in R if r["completeness"] >= 50]
    s["mean_comp_error"] = round(sum(d_comp) / len(d_comp), 2) if d_comp else None
    s["mean_cont_error"] = round(sum(d_cont) / len(d_cont), 2) if d_cont else None
    s["mean_abs_cont_error"] = round(sum(map(abs, d_cont)) / len(d_cont), 2) if d_cont else None
    tiers = collections.Counter((r.get("mimag"), r.get("mimag_truth")) for r in R if r.get("mimag"))
    s["mimag_refree_vs_truth"] = {f"{k[0]}->{k[1]}": v for k, v in sorted(tiers.items(), key=str)}
    return s


def report(a, out, path):
    A = out["assembly"]
    print(f"[{out['tier']}] {a.name}: assembly {A['total_bp']/1e6:.1f} Mbp, N50 {A['n50']}, {A['contigs']} contigs, "
          f"chimeric {A['chimeric_contigs']}, genomes >=90% assembled {A['genomes_frac_ge90']}")
    B = out.get("binning")
    if B:
        bs = " ".join(f"{k}:{v['nc']}/{v['n']}" for k, v in B["bands"].items())
        print(f"  bins {B['bins']}  NC {B['nc']} (intact {B['nc_intact']})  MQ {B['mq']} of {B['n_genomes']} genomes  "
              f"NC by band {bs}  strain pairs both-NC {B['strain_pairs_both_nc']}/{len(B['strain_pairs'])}  "
              f"plasmids in host bin {B['plasmids_in_host_bin']}/{B['n_plasmids']}")
        print(f"  genome equivalents (sum of completeness x purity of each genome's main bin): {B['genome_equivalents']}")
        print("  genomes at 90/5 · 95/2 · 99/1: " + " · ".join(str(v) for v in B["levels"].values())
              + "   same with >= that % of the genome at 99.9% identity: "
              + " · ".join(str(v) for v in B["levels_id999"].values())
              + "   by content completeness: " + " · ".join(str(v) for v in B["levels_content"].values())
              + f"   single-contig chromosomes {B['single_contig_chroms']} (circular {B['circular_chroms']}), "
              f"misjoins in kept bins {B['misjoins_in_kept_bins']}")
        cd = B["community_dna"]
        print(f"  community DNA: {cd['nc_bins']}% in NC bins, {cd['mq_bins']}% in MQ+ bins, {cd['binned']}% binned, "
              f"{cd['assembled']}% assembled;  ARI(bp) {B['amber_own']['ari_bp']}")
        print(f"  labels in {B['kept_bins']} bins >=50% complete: "
              + " ".join(f"{k}:{v}" for k, v in B["labels_in_kept_bins"].items() if v))
        print("  output bins: " + " ".join(f"{k} {v}" for k, v in B["output_bins"].items()))
        S = B.get("standard")
        if S:
            print("  CheckM2 bins at 90/5 · 95/2 · 99/1: " + " · ".join(str(v) for v in S["checkm2_levels"].values())
                  + "   truth bins: " + " · ".join(str(v) for v in S["truth_levels_bins"].values()))
            print(f"  CheckM2 NC bins {S['checkm2_nc_bins']} (truth not NC: {S['checkm2_nc_not_truth_nc']}), "
                  f"MIMAG HQ {S['mimag_hq_bins']}, GUNC flagged {S['gunc_flagged_bins']}; "
                  f"contaminated bins hidden from CheckM2 {S['contaminated_hidden_from_checkm2']}/{S['contaminated_truth']}")
        if B.get("amber"):
            print("  AMBER: " + ", ".join(f"{k} {v}" for k, v in B["amber"].items() if "Rand" in k or "Average" in k))
        if a.per_genome:
            print("  gid  role        cov   asm%   comp   cont  gene%  cls nbins  other unbin notasm  id999%")
            for g, r in sorted(B["per_genome"].items(), key=lambda x: -x[1]["cov"]):
                L = r["loss"]
                print(f"  {g}  {r['role']:<10} {r['cov']:5.1f} {r['asm_frac']:6.1f} {r['completeness']:6.1f} "
                      f"{(r['contamination'] if r['contamination'] is not None else float('nan')):6.1f} "
                      f"{(r['gene_completeness'] if r['gene_completeness'] is not None else float('nan')):6.1f} "
                      f"{r['cls']:3d} {r['n_bins']:3d}  {L['in_other_bins']:5.1f} {L['unbinned']:5.1f} "
                      f"{L['not_assembled']:5.1f}  {(r['id999_recovered'] if r['id999_recovered'] is not None else float('nan')):6.1f}")
    print(f"  json: {path}")


def update_leaderboard(o):
    """Two tables keyed by tier+method: standard (literature) metrics and ours."""
    path = os.path.join(BENCH, "LEADERBOARD.md")
    B, A = o["binning"], o["assembly"]
    S, M = B.get("standard") or {}, B.get("amber") or {}
    g = lambda d, k: "" if d.get(k) is None else d.get(k)
    am = lambda k: next((v for kk, v in M.items() if kk.startswith(k)), "")
    lv = lambda d: " · ".join(str(v) for v in d.values()) if d else ""
    std = (f"| {o['tier']} | {o['name']} | {lv(S.get('checkm2_levels'))} | {g(S, 'checkm2_mq_bins')} | "
           f"{g(S, 'mimag_hq_bins')} | {g(S, 'mimag_mq_bins')} | {g(S, 'gunc_flagged_bins')} | "
           f"{am('Adjusted Rand index (bp)') or B['amber_own']['ari_bp']} | {am('Average purity (bp)')} | "
           f"{am('Average completeness (bp)')} | **{lv(B['levels'])}** | {B['mq']} | {o['wall']} | {o['date']} | {o['note']} |")
    L = B["labels_in_kept_bins"]
    OB = B.get("output_bins") or dict.fromkeys(("total", "best", "redundant", "fragment", "phage", "unaligned"), "")
    bands = " · ".join(str(v["nc"]) for v in B["bands"].values())
    ours = (f"| {o['tier']} | {o['name']} | **{B['nc']}** | {B.get('genome_equivalents', '')} | {B['nc_intact']} | {lv(B['levels_id999'])} | "
            f"{lv(B.get('levels_content'))} | "
            f"{B['mean_id999_nc']} | {B['single_contig_chroms']} | {B['misjoins_in_kept_bins']} | {B['mq']} | {bands} | "
            f"{B['strain_pairs_both_nc']}/{len(B['strain_pairs'])} | {B['community_dna']['nc_bins']} | "
            f"{B['kept_bins']}: {L['chimera']} · {L['strain_mix']} · {L['phage']} · {L['split']} · "
            f"{L['missing_plasmid']} · {L['missing_rrna']} | {g(S, 'checkm2_nc_not_truth_nc')} | "
            f"{g(S, 'contaminated_hidden_from_checkm2')}/{g(S, 'contaminated_truth')} | "
            f"{OB['total']}: {OB['best']} · {OB['redundant']} · {OB['fragment']} · {OB['phage']} · {OB['unaligned']} | "
            f"{A['n50']} | {A['genomes_frac_ge90']} | {o['date']} |")
    heads = {
        "## Standard metrics": ("| tier | method | CheckM2 bins 90/5 · 95/2 · 99/1 | CheckM2 MQ bins | MIMAG HQ bins | "
                                "MIMAG MQ bins | GUNC-flagged bins | ARI (bp) | AMBER avg purity (bp) | "
                                "AMBER avg completeness (bp) | truth genomes 90/5 · 95/2 · 99/1 | truth MQ genomes | wall | date | note |"),
        "## Our metrics": ("| tier | method | NC | genome equivalents Σu | NC intact genes | genomes 90/5 · 95/2 · 99/1 with that share at ≥99.9% id | "
                           "genomes 90/5 · 95/2 · 99/1 by content completeness (repeat copies collapsed allowed) | "
                           "mean % at ≥99.9% id (NC) | single-contig chromosomes | misjoins | MQ | NC by band <3 · 3–5 · 5–10 · 10–20 · ≥20× | "
                           "strain pairs both NC | community DNA in NC bins % | bins ≥50% comp: chimera · strain mix · "
                           "phage · split · missing plasmid · missing rRNA | CheckM2-NC bins not truly NC | "
                           "truly contaminated bins hidden from CheckM2 | output bins: best · redundant · fragment · phage · unaligned | "
                           "asm N50 | genomes ≥90% assembled | date |"),
    }
    rows = {"## Standard metrics": std, "## Our metrics": ours}
    lines = open(path).read().splitlines() if os.path.exists(path) else []
    key = f"| {o['tier']} | {o['name']} |"
    for sec, head in heads.items():
        if sec not in lines:
            lines += ["", sec, "", head, "|" + "---|" * (head.count("|") - 1)]
        i = lines.index(sec)
        j = next((k for k in range(i + 1, len(lines)) if lines[k].startswith("## ")), len(lines))
        block = [l for l in lines[i:j] if not l.startswith(key)]
        while block and not block[-1].strip():
            block.pop()
        lines = lines[:i] + block + [rows[sec], ""] + lines[j:]
    open(path, "w").write("\n".join(lines).rstrip("\n") + "\n")


if __name__ == "__main__":
    main()
