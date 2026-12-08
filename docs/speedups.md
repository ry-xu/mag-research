> Note: AI-generated technical report (not line-edited by a human).

# Software Speedups (Pure-CPU Verification)

To process **61,896 public metagenomes** (~560–586 Tbp of reads) for under \$10,000 in Spot cloud compute, we accelerated each stage of the metagenomics stack: assembly (MEGAHIT), read mapping (`minimap2` + `samtools` + JGI depth), binning (MetaBAT2, SemiBin2), quality control (CheckM2, GUNC), and species search (skani). Source code lives in [`tools/speedups/`](../tools/speedups/).

## Categories

| Category | What changes | What stays the same |
|---|---|---|
| **Bit-exact** | Startup, I/O, threading, and data structures around the unmodified algorithm | Matches stock bit-for-bit at 1 thread (and within stock multi-thread tie-breaking noise) |
| **~99% match** | Streamlined numerics, compact indices, or confidence-escalating pre-filters ahead of stock tools | ~99% output or downstream genome-recovery agreement |
| **Free rewrite** | Clean-sheet C++20/Rust rewrites for fast iteration | No parity guarantee; benchmarked separately for accuracy and contig length. **Not used for published catalog scores.** |

## Verification Protocol

Matched-thread benchmarks ran on an Apple M5 Ultra workstation (36 CPU cores, 256 GiB RAM, macOS ARM64, NVMe SSD), strictly **pure-CPU** at **8 matched threads** (`nice -n 10`, `/usr/bin/time -l` per step, \$0.00 cloud spend):
1. **Zero GPU/accelerator use:** `otool -L` and `strings` across all 15 compiled binaries confirmed 0 links or references to Metal, MPS, CoreML, or CUDA. Binaries linking Apple Accelerate CPU BLAS (`metabat2_fast`, `sb2_native`, `bm-uemb`, `bm-onephase`) enforce `BLAS_THREADING_SINGLE_THREADED` inside OpenMP/Rayon limits.
2. **Thread parity:** Every timed step (`138 / 138` end-to-end steps and all per-tool runs) passed `CPU-s <= wall_s * N * 1.05` (max observed `7.53×` at 8 threads).
3. **Load-invariant metric:** Because shared-host wall times can swing ~2× under background load (and stock `SemiBin2 --self-supervised` hits PyTorch OpenMP spin-wait on macOS), **CPU-seconds (`user + sys`)** is the primary metric; wall-clock ratios are listed alongside.
4. **No leakage:** Source audits confirmed zero references to truth tables, dataset names, or bin-name routing. The `skani_turbo` CSR index was rebuilt from GTDB R232 (1.07 s wall / 2.97 CPU-s) and matched byte-for-byte.
5. **Evaluation tiers:** Two in-sample development tiers (`mbarc26`, S = 1, 23 truth genomes; `tiny_4s`, S = 4, 25 truth genomes) and one held-out post-2025 tier (`nondev_ncbi20_s2`, S = 2, 20 NCBI RefSeq genomes, 0.00% skani overlap ≥85% ANI to any development tier), all scored with frozen [`bench/score.py`](../bench/score.py) (SHA-256 prefix `00b6c239`).

## 1. Per-Tool Pure-CPU Speedups

| Stage | Tool (`tools/speedups/`) | Category | Verified Speedup (CPU-s / Wall) | Agreement vs Stock & Caveats |
|---|---|---|---|---|
| **Assembly** | [`megahit_exact`](../tools/speedups/megahit_exact/) | `bit-exact` | **2.7×** / 2.3–2.6× (16T) | Bit-identical sorted-sequence SHA-256 at `-t 1` (6,274/6,274 contigs); 99.96% exact shared canonical contigs at 16T (within stock OpenMP noise, 0 bp diff). Uses ~2.5× RAM (2.5–2.7 GB). |
| **Assembly** | [`megahit_99`](../tools/speedups/megahit_99/) | `~99% match` | **6.6×** geomean (6.0–7.3× CPU / 6.4–14.5× wall, 8T) | 100% bit-deterministic at `-t 8`. Genome fraction within ±0.65% of stock across all 3 tiers (`+0.24%` held-out); `≥1 kb` N50 within -7.2% to +8.8% (`-0.1%` held-out: 43,785 vs 43,837 bp). Downstream SemiBin2 GE 98.9–100.4% and MetaBAT2 GE 99.5–103.9% of stock. **Caveat:** ~9.1–11.9 GB peak RSS (in-memory graph). |
| **Assembly** | [`hyper_multik`](../tools/speedups/hyper_multik/) | `free rewrite` | **12.3×** / 11.8× (8T, `tiny_4s`); **~13.6×** CPU (held-out) | 99.4% of stock MEGAHIT genome fraction on held-out `nondev_ncbi20_s2` (0.911 vs 0.917, 16/16 ≥90% genomes). **Caveat:** N50 is 25–37% shorter (30.3 vs 40.5 kb held-out); non-deterministic run-to-run; ~7.7 GB RAM. |
| **Read mapping** | [`fastcov3`](../tools/speedups/fastcov3/) | `~99% match` | **16.1×** / 30.7× (8T, `tiny_4s`) | FracMinHash k-mer depth estimation (zero BAM I/O). Mean depth `r = 0.9982` (≥2.5 kb), `r = 0.9960` (≥1 kb). **Caveat:** per-sample variance `r = 0.48–0.93`. Downstream MetaBAT2 and `sb2_native_depth` GE stays within 99.2–102.4% of stock. |
| **Binning** | [`metabat2_fast`](../tools/speedups/metabat2_fast/) | `~99% match` | **14.7×** / 7.1× (8T, `mbarc26`) | ARI 0.9973 vs stock MetaBAT2; identical `score.py` classes (MQ 11/11, HQ 6/6, 95/2 1/1, GE 10.706 vs 10.707). Companion `jgi_depth_fast` gives 1.0–1.75× CPU-s / 3–10× wall parallelization. |
| **Binning** | [`sb2_native`](../tools/speedups/sb2_native/) | `~99% match` | **21.9×** / 41.5× (8T, `mbarc26` `--environment global`) | Identical `score.py` classes (MQ 11/11, HQ 9/9, 95/2 6/6, GE 99.5% of stock, ARI 0.977). **Caveat:** C++20 algorithmic reimplementation (6-frame ORF + profile prefilter, native community detection), not bit-exact. |
| **Species search** | [`skani_turbo`](../tools/speedups/skani_turbo/) | `~99% match` | **25.7×** / **114×** (8T, 200 queries vs GTDB R232) | Replaces 46.6 GB index reload with a 224 MB mmap CSR index (`F=16`). 182/182 identical top-1 accessions (0 FP/0 FN), ANI MAE 0.20 pt. On held-out `nondev_ncbi20_s2`: 54/54 (100%) on MAGs ≥100 kb; misses 3 tiny <40 kb plasmid shards. Companion `skani_csr` + stock verify gives 12.8–16.3× CPU-s at 0.00% ANI diff. |
| **QC (CheckM2)** | [`checkm2_cascade99`](../tools/speedups/checkm2_cascade99/) | `~99% match` | **2.23×** / 2.04× (raw mix); **1.06–1.47×** (curated MAGs) | 0/30 MIMAG flips on an independent 30-bin panel (max \|Δcomp\| 1.4); 59/59 (100%) on held-out `nondev_ncbi20_s2`. Speedup scales with junk-bin fraction. **Not used for published catalog scores.** |
| **QC (GUNC)** | [`gunc_cascade99`](../tools/speedups/gunc_cascade99/) | `~99% match` | **1.92×** (180-bin batch); **1.05–1.4×** (small batches) | 0/30 `pass.GUNC` flips on the 30-bin panel (CSS max \|Δ\| 0.05); 57/59 (96.6%) on held-out `nondev_ncbi20_s2` (2 flips on GUNC's discontinuous `contamination_portion = 0.02` cliff). Small batches scan the 13.5 GB proGenomes2.1 DB twice. **Not used for published catalog scores.** |
| **QC (Rewrite)** | [`bettercheck`](../tools/speedups/bettercheck/) | `free rewrite` | **~65×** (30-bin panel) to **1,500×** (bulk) | Pure C++20 KO-sketch + compiled GBDT. Lower sensitivity on divergent bacteria (completeness MAE vs truth 5.61 vs stock 2.16 on the 30-bin panel). **Not used for published catalog scores.** |
| **QC (Rewrite)** | [`bettergunc`](../tools/speedups/bettergunc/) | `free rewrite` | **~2,000×** (>1,500×; 1.3–2.0 vs 3,100–3,800 CPU-s) | Pure Rust taxonomic/breakpoint scorer. Higher chimera F1 than stock GUNC on synthetic chimeras (0.94 vs 0.68), ~89% literal agreement with stock `pass.GUNC`. **Not used for published catalog scores.** |

**Why CheckM2 and GUNC hit a ~2× ceiling at ~99% match:** DIAMOND protein alignment accounts for 80–90% of CheckM2 runtime and ~99% of GUNC runtime. Bit-exact Python/multiprocessing cleanups (Pyrodigal fork pools, sparse KEGG matrices, vectorized GUNC scoring) speed up their sub-steps 3–105×, but move whole-step runtime by only **~1.0×** for CheckM2 and **~1.1×** (`1.11×`) for GUNC.

## 2. End-to-End Pure-CPU Pipeline Speedups (Matched 8 Threads)

Three-tier geometric mean speedups across `mbarc26`, `tiny_4s`, and held-out `nondev_ncbi20_s2` (`138 / 138` steps passed Gate 2; stock GUNC matched at `GUNC_DIAMOND_BLOCK_SIZE=2.0`; stock mapping at `minimap2 -t 6 | samtools sort -@ 1`):

| Pipeline Comparison (8T Pure CPU) | Assembly + Map + Bin (`Reads -> MAGs`) CPU-s *(Range)* | Full Stack w/ 99%-Match Cascades (+CheckM2/GUNC/skani) CPU-s | Full Stack w/ BetterGUNC (+CheckM2-c99/BetterGUNC/skani) CPU-s | Held-Out `nondev_ncbi20_s2` Truth Recovery (`MQ / HQ / 95-2 / GE`) |
|---|---|---|---|---|
| **(A) Stock `MEGAHIT + SemiBin2`** *(Baseline)* | `1.00×` | `1.00×` | `1.00×` | `17 / 12 / 7 / 16.04` |
| **(B) Stock `MEGAHIT + MetaBAT2`** *(Baseline)* | `1.00×` | `1.00×` | `1.00×` | `16 / 10 / 7 / 16.08` |
| **(C1) Accel Standard (`HyperMultiK + fastcov3 + sb2_native_depth`)** vs A | **13.88×** *(12.4–15.3×)* | **1.95×** | **10.42×** | `17 / 11 / 6 / 15.58` *(97.1% GE)* |
| **(C2) Accel Standard (`HyperMultiK + fastcov3 + metabat2_fast`)** vs B | **11.71×** *(10.6–12.5×)* | **2.02×** | **9.79×** | `16 / 11 / 7 / 16.47` *(102.4% GE)* |
| **(C-exact) `megahit_exact + fastcov3 + sb2_native_depth / mb2_fast`** vs A / B | **2.95×** vs A / **2.47×** vs B | *(QC same as C1/C2)* | *(QC same as C1/C2)* | `16 / 11 / 6 / 15.90` (SB2) / `16 / 10 / 6 / 16.05` (MB2) |
| **(D-6k) Ours (6-k full)** vs A / B | **6.97×** vs A / **5.82×** vs B | **1.61×** / **1.51×** | **7.24×** / **6.80×** | **`19 / 16 / 15 / 18.19`** |
| **(D-4k) Ours (4-k fleet)** vs A / B | **9.69×** vs A / **8.09×** vs B | **1.69×** / **1.58×** | **8.64×** / **8.10×** | **`18 / 14 / 14 / 17.06`** |

### Takeaways

- **Reads → MAGs:** Accelerated standard tools reach **11.7–13.9×** pure-CPU speedup (or **2.5–3.0×** with bit-exact `megahit_exact`). Our pipeline runs **7.0–9.7×** faster than stock MEGAHIT + SemiBin2 while recovering more held-out HQ and near-complete genomes (**16 HQ / 15 `95/2`** vs `12 / 7`).
- **Amdahl's Law on QC:** Once assembly, mapping, binning, and skani (`0.22–0.34` vs `48–63` CPU-s) are accelerated, **stock-faithful GUNC takes 73–85% of remaining CPU time**, capping full-stack speedup at **~1.5–2.0×**. Swapping stock GUNC for `bettergunc` lifts full-stack CPU speedup to **6.8–10.4×**.
- **Production cloud stack:** Across the 61,896-metagenome run, `bm-qc` pre-filtered 74.4% of non-viable candidate bins before CheckM2, `skani` pre-stripped 321,893 already-known bins before gene calling, an 8-shard central GTDB server handled dedup, and `fastq-dump --stdout` streamed reads without scratch disk. That kept CheckM2 to **3.7%** and inline GUNC to **10.7%** of worker time, leaving assembly (`bm-graph`) at **73.2%** of slot time and total cost at **~\$0.14/metagenome**.

## 3. Observations on Stock QC Tools

Spot audits on a 30-bin panel (including 9 clean genomes shredded into 10 kb pieces and 4 constructed chimeras) showed three behaviors of the stock tools:
- **Fragmentation raises CheckM2 contamination:** Shredding clean genomes into 10 kb pieces added +2–3 percentage points of CheckM2 contamination (e.g., 1.01% → 3.81%, 1.17% → 3.19%, 4.26% → 6.68%).
- **GUNC false positives on clean fragmented genomes:** 4 of 17 clean partial/shredded genomes failed stock GUNC, while 4 of 4 synthetic chimeras were caught.
- **Genetic code 25 (`UGA → Gly`):** Stock CheckM2 does not auto-detect code 25; production workers supplied Pyrodigal gene calls across codes 11, 4, 25, and 15 via `--genes`.
