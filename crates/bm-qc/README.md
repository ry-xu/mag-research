# `bm-qc` — Fast Cross-Kingdom Quality & Chimera Pre-Filter

`bm-qc` is a fast C++20/NEON quality and chimera pre-filter used during production to decide which candidate bins warrant full CheckM2 scoring. It does not replace official tools (`CheckM2`, `GUNC`, `CheckV`, `compleasm`); every reported catalog genome was scored by the official tools.

## Capabilities

1. **Bacteria / Archaea:** Native `bac120`/`ar53` + CPR/DPANN Plan-7 HMMs, single-contig fusion detection, native `16S`/`23S`/`5S`/tRNA detection, and a GBDT CheckM2/GUNC predictor (`mbarc26` 20 bins in `2.41 s`, `tiny` 24 bins in `2.23 s`; combined `n = 44`: completeness `r = 0.9966`, MAE `2.56%`; contamination `r = 0.9996`, MAE `0.12%`).
2. **Eukaryotes (`eukaryota_odb12.2` + `fungi_odb12.2`):** Two-stage intron-tolerant collinear multi-exon chainer (`gap <= 5,000 bp`, 8 kb locus dedup) and single-pass rolling 16-mer `18S`/`28S` rRNA detector.
   - *S. cerevisiae* S288C (`12.2 Mb`): `99.1%` (`18S/28S = 1/1`), 4-point fragmented linearity (`25/50/75/100%`) = `[26.1%, 51.3%, 74.8%, 99.1%]` (`r = 0.99991`, MAE `0.87%`).
   - *C. albicans* SC5314 (`14.3 Mb` diploid): `97.4%` (`18S/28S = 1/1`, `0` FP).
   - *C. neoformans* H99 (`18.9 Mb`, ~5.3 introns/gene): `87.8%` (`18S/28S = 1/1`, `0` FP).
3. **Duplicated-Marker Segregation & Cross-Kingdom Chimera Test:** `0/9` false positives on 9 pure reference genomes (`6` bacteria + `3` eukaryotes, `7.36 s` for `87.5 Mb`); `3/3` synthetic chimeras caught (`bac+bac`, `yeast+bac`, `yeast+yeast`).
4. **Giant Viruses (NCLDV):** 10-hallmark `NCLDV_markers.hmm` GVOG screen (`CheckV-000436 = 9/10`, `CheckV-000616 = 10/10`, *E. coli* negative `0/10`).
5. **Fast AMR & Plasmid (`MOB`/`MPF`) Screen:** 2-hash Bloom-prefiltered mmap 8-mer AA index (`70 MB`): `5/5` AMRFinderPlus classes, `5/5` conjugative plasmids, `0` FP on random DNA (`0.26 s`).
6. **Determinism:** Byte-exact across `1t == 4t == 8t == shuffled contigs == shuffled bins`.

## Usage

```bash
make                      # builds ./bm-qc (needs zlib)
./bm-qc --bins <BINS_DIR> --out <OUT_DIR> --threads 8 \
        --hmm-dir <SCG_MARKER_DIR> --model-dir models [--xking-dir <BANK_DIR>] [--extract-only]
```

`--hmm-dir` holds `BAC120_MARKERS.txt`, `AR53_MARKERS.txt`, `pfam_markers.hmm.gz`, and `tigr_markers.hmm.gz`. `build_banks.py` builds the optional cross-kingdom banks for `--xking-dir` from `$BM_DB_DIR`. Trained model weights are not bundled in this repository (see `models/README.md`).
