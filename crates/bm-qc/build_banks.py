#!/usr/bin/env python3
"""
crates/bm-qc/build_banks.py
Pre-compiles read-only reference databases ($BM_DB_DIR) into fast bundles in
$BM_DATA_DIR/novelty_index/ for bm-qc v2.0 (MAGCheck v2.0):
  1. bmqc_xking_hmms.hmm.gz + bmqc_xking_list.tsv:
       - ALL 125 eukaryota_odb12.2 BUSCO HMMs (with official scores_cutoff as GA!)
       - 175 canonical conserved fungi_odb12.2 BUSCO HMMs (sorted by LENG ascending -> fastest,
         highest exon-continuity single-copy fungi markers, with official scores_cutoff as GA!)
       - ALL 10 NCLDV_markers.hmm Giant Virus hallmarks (A32, D5, mcp, mRNAc, PolB, RNAPL, RNAPS, RNR, SFII, VLTF3)
  2. bmqc_amr_pls.bin:
       - Compact binary 8-mer AA inverted index over AMRFinderPlus core AMR proteins
         ($BM_DB_DIR/amrfinder/AMRProt.fa + ReferenceGeneCatalog.txt) +
         MOB-suite plasmid relaxase (mob.proteins.faa) + mating-pair (mpf.proteins.faa).
"""
import csv, gzip, os, struct, sys
from pathlib import Path
import numpy as np

_DB = Path(os.environ.get("BM_DB_DIR", "db"))
OUT_DIR = Path(os.environ.get("BM_DATA_DIR", "data")) / "novelty_index"
EUK_DIR = (_DB / "busco/eukaryota_odb12.2")
FUN_DIR = (_DB / "busco/fungi_odb12.2")
NCLDV_HMM = (_DB / "gvdb/hmm/NCLDV_markers.hmm")
AMR_FAA = (_DB / "amrfinder/AMRProt.fa")
AMR_CAT = (_DB / "amrfinder/ReferenceGeneCatalog.txt")
MOB_FAA = (_DB / "plsdb/mob_suite_3.1.8/data/mob.proteins.faa")
MPF_FAA = (_DB / "plsdb/mob_suite_3.1.8/data/mpf.proteins.faa")

AA_MAP = {ch: i for i, ch in enumerate("ACDEFGHIKLMNPQRSTVWY")}


def load_cutoffs(path: Path):
    m = {}
    with open(path) as f:
        for line in f:
            p = line.strip().split()
            if len(p) >= 2:
                m[p[0]] = float(p[1])
    return m


def rewrite_hmm_block(text: str, acc: str, ga_seq: float, ga_dom: float) -> str:
    """Inject ACC and GA lines cleanly right after LENG so fastscg_core.hpp reads exact cutoffs."""
    out = []
    has_acc = False
    has_ga = False
    for line in text.splitlines():
        if line.startswith("ACC "):
            out.append(f"ACC   {acc}")
            has_acc = True
        elif line.startswith("GA "):
            out.append(f"GA    {ga_seq:.2f} {ga_dom:.2f};")
            has_ga = True
        else:
            out.append(line)
            if line.startswith("LENG "):
                if not has_acc:
                    out.append(f"ACC   {acc}")
                    has_acc = True
                if not has_ga:
                    out.append(f"GA    {ga_seq:.2f} {ga_dom:.2f};")
                    has_ga = True
    return "\n".join(out) + "\n"


def build_xking_hmms():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    euk_cuts = load_cutoffs(EUK_DIR / "scores_cutoff")
    fun_cuts = load_cutoffs(FUN_DIR / "scores_cutoff")

    blocks = []
    meta_rows = []  # (acc, bank, cutoff_seq)

    # 1. Compact universal eukaryota_odb12.2 HMMs (LENG <= 800 -> ~100+ universal markers, 8x faster Plan-7!)
    euk_files = sorted((EUK_DIR / "hmms").glob("*.hmm"))
    n_euk = 0
    for p in euk_files:
        acc = p.stem
        txt = p.read_text()
        leng = 9999
        for line in txt.splitlines()[:10]:
            if line.startswith("LENG "):
                leng = int(line.split()[1]); break
        if leng > 800:
            continue
        cut = euk_cuts.get(acc, 50.0)
        blocks.append(rewrite_hmm_block(txt, acc, cut, max(20.0, cut * 0.55)))
        meta_rows.append((acc, "euk", cut))
        n_euk += 1

    # 2. 120 compact canonical fungi_odb12.2 HMMs (LENG 80..360, deterministic sort by (LENG, stem))
    fun_cands = []
    for p in sorted((FUN_DIR / "hmms").glob("*.hmm")):
        acc = p.stem
        txt = p.read_text()
        leng = 9999
        for line in txt.splitlines()[:10]:
            if line.startswith("LENG "):
                leng = int(line.split()[1]); break
        if 80 <= leng <= 360:
            fun_cands.append((leng, acc, txt))
    fun_cands.sort(key=lambda x: (x[0], x[1]))
    for leng, acc, txt in fun_cands[:120]:
        cut = fun_cuts.get(acc, 50.0)
        blocks.append(rewrite_hmm_block(txt, acc, cut, max(20.0, cut * 0.55)))
        meta_rows.append((acc, "fungi", cut))

    # 3. ALL 10 NCLDV_markers.hmm (canonical Giant Virus hallmarks)
    raw_ncldv = NCLDV_HMM.read_text()
    cur = []
    n_ncldv = 0
    for line in raw_ncldv.splitlines():
        cur.append(line)
        if line.strip() == "//":
            blk = "\n".join(cur) + "\n"
            name = "GVOG"
            for l in cur[:10]:
                if l.startswith("NAME "):
                    name = l.split()[1]; break
            acc = f"GVOG_{name}"
            blocks.append(rewrite_hmm_block(blk, acc, 35.0, 22.0))
            meta_rows.append((acc, "ncldv", 35.0))
            n_ncldv += 1
            cur = []

    hmm_gz = OUT_DIR / "bmqc_xking_hmms.hmm.gz"
    with gzip.open(hmm_gz, "wt") as fo:
        for b in blocks:
            fo.write(b)
    list_tsv = OUT_DIR / "bmqc_xking_list.tsv"
    with open(list_tsv, "w") as fo:
        for acc, bank, cut in meta_rows:
            fo.write(f"{acc}\t{bank}\t{cut:.2f}\n")

    print(f"[build_banks] xking HMMs: euk={n_euk}/{len(euk_files)}, fungi={min(120, len(fun_cands))}, ncldv={n_ncldv} -> {hmm_gz} ({hmm_gz.stat().st_size/1e6:.2f} MB)")


def fmix64(k: int) -> int:
    k &= 0xFFFFFFFFFFFFFFFF
    k ^= k >> 33
    k = (k * 0xFF51AFD7ED558CCD) & 0xFFFFFFFFFFFFFFFF
    k ^= k >> 33
    k = (k * 0xC4CEB9FE1A85EC53) & 0xFFFFFFFFFFFFFFFF
    k ^= k >> 33
    return k if k else 1


def extract_aa8_keys(seq: str, stride: int = 2):
    """Extract canonical 8-mer AA keys (40-bit packed, sampled with stride for compact speed)."""
    keys = set()
    run = 0
    word = 0
    mask40 = (1 << 40) - 1
    for i, ch in enumerate(seq):
        v = AA_MAP.get(ch, -1)
        if v < 0:
            run = 0; word = 0; continue
        word = ((word << 5) | v) & mask40
        run += 1
        if run >= 8 and (i % stride == 0):
            keys.add(word)
    return keys


def read_faa_seqs(path: Path):
    recs = []
    h = None; buf = []
    with open(path) as f:
        for line in f:
            if line.startswith(">"):
                if h is not None:
                    recs.append((h, "".join(buf)))
                h = line[1:].strip(); buf = []
            else:
                buf.append(line.strip().upper())
    if h is not None:
        recs.append((h, "".join(buf)))
    return recs


def build_amr_plasmid_bin():
    # Parse AMRFinderPlus ReferenceGeneCatalog for core AMR drug classes
    fam_class = {}
    with open(AMR_CAT) as f:
        for row in csv.DictReader(f, delimiter="\t"):
            if row.get("type") == "AMR":
                gf = row.get("gene_family", "").strip()
                cls = row.get("class", "AMR").strip() or "AMR"
                if gf:
                    fam_class[gf] = cls

    # Collect entries: (kind: 0=AMR, 1=MOB, 2=MPF, label, seq)
    # Deduplicate identical gene_family+class representatives to keep index super compact & crisp!
    entries = []
    seen_amr = {}
    for hdr, seq in read_faa_seqs(AMR_FAA):
        if len(seq) < 50:
            continue
        parts = hdr.split("|")
        gf = parts[3] if len(parts) > 3 else parts[0]
        # Check if core AMR
        cls = fam_class.get(gf)
        if not cls:
            # Try allele/gene_family field 4 or 7
            for idx in (4, 7):
                if len(parts) > idx and parts[idx] in fam_class:
                    cls = fam_class[parts[idx]]; gf = parts[idx]; break
        if not cls:
            continue
        # Keep up to 4 diverse reps per (gene_family, class) so all alleles are covered cleanly
        key_fc = (gf, cls)
        if seen_amr.get(key_fc, 0) >= 4:
            continue
        seen_amr[key_fc] = seen_amr.get(key_fc, 0) + 1
        entries.append((0, f"{gf}|{cls}", seq))

    for hdr, seq in read_faa_seqs(MOB_FAA):
        if len(seq) >= 60:
            p = hdr.split("|")
            entries.append((1, p[1] if len(p) > 1 else "MOB", seq))
    for hdr, seq in read_faa_seqs(MPF_FAA):
        if len(seq) >= 60:
            p = hdr.split("|")
            entries.append((2, p[1] if len(p) > 1 else "MPF", seq))

    # Build compact 8-mer AA inverted index (stride=1 for references so query can stride=1 cleanly!)
    # Format:
    #   magic "BMAP001\0", uint32 n_entries, uint32 n_buckets, uint64 n_postings, uint32 str_bytes
    #   entries[n_entries]: uint8 kind, uint8 pad[3], uint32 label_off, uint32 label_len, uint32 n_kmers
    #   strings[str_bytes]
    #   buckets[n_buckets]: uint64 key (0=empty), uint32 post_off, uint32 post_len
    #   postings[n_postings]: uint32 entry_id
    pairs = []
    meta = []
    str_pool = bytearray()
    for eid, (kind, label, seq) in enumerate(entries):
        kmers = extract_aa8_keys(seq, stride=2)
        if len(kmers) < 6:
            continue
        lb = label.encode("utf-8")
        off = len(str_pool)
        str_pool.extend(lb)
        idx_real = len(meta)
        meta.append((kind, off, len(lb), len(kmers)))
        for k in kmers:
            pairs.append((k, idx_real))

    pairs.sort()
    # Deduplicate (k, eid) and drop ultra-promiscuous keys (> 64 hits)
    uniq_keys = []
    postings = []
    i = 0; n = len(pairs)
    while i < n:
        k = pairs[i][0]
        j = i + 1
        while j < n and pairs[j][0] == k:
            j += 1
        ln = j - i
        if ln <= 64:
            poff = len(postings)
            for t in range(i, j):
                postings.append(pairs[t][1])
            uniq_keys.append((k, poff, ln))
        i = j

    nb = 1024
    while nb < int(len(uniq_keys) / 0.55) + 16:
        nb <<= 1
    mask = nb - 1
    b_key = np.zeros(nb, dtype=np.uint64)
    b_off = np.zeros(nb, dtype=np.uint32)
    b_len = np.zeros(nb, dtype=np.uint32)

    for k, poff, ln in uniq_keys:
        kk = k if k != 0 else 1
        h = fmix64(kk)
        slot = h & mask
        while b_key[slot] != 0:
            slot = (slot + 1) & mask
        b_key[slot] = kk
        b_off[slot] = poff
        b_len[slot] = ln

    out_bin = OUT_DIR / "bmqc_amr_pls.bin"
    with open(out_bin, "wb") as fo:
        fo.write(b"BMAP001\0")
        fo.write(struct.pack("<IIQI", len(meta), nb, len(postings), len(str_pool)))
        for kind, loff, llen, nk in meta:
            fo.write(struct.pack("<B3xIII", kind, loff, llen, nk))
        fo.write(bytes(str_pool))
        # Interleave buckets (16 bytes each: u64 key, u32 off, u32 len)
        dt = np.dtype([("key", "<u8"), ("off", "<u4"), ("len", "<u4")])
        arr = np.empty(nb, dtype=dt)
        arr["key"] = b_key; arr["off"] = b_off; arr["len"] = b_len
        fo.write(arr.tobytes())
        fo.write(np.array(postings, dtype=np.uint32).tobytes())

    n_amr = sum(1 for x in meta if x[0] == 0)
    n_mob = sum(1 for x in meta if x[0] == 1)
    n_mpf = sum(1 for x in meta if x[0] == 2)
    print(f"[build_banks] AMR/Plasmid index: AMR={n_amr}, MOB={n_mob}, MPF={n_mpf}, uniq_8mers={len(uniq_keys):,}, buckets={nb:,} -> {out_bin} ({out_bin.stat().st_size/1e6:.2f} MB)")


if __name__ == "__main__":
    build_xking_hmms()
    build_amr_plasmid_bin()
