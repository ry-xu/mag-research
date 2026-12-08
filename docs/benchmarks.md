> Note: AI-generated technical report (not line-edited by a human).

# Benchmarks and Failure Forensics

Head-to-head evaluations of the frozen pipeline against `MEGAHIT 1.2.9` paired with `MetaBAT2 2.17`, `SemiBin2 2.6.1`, `VAMB 5.0.4`, `DAS Tool 1.1.7`, and `COMEBin 1.1.0` (plus `metaSPAdes 4.2.0` where it finished within CPU limits), followed by failure forensics on single-sample wild runs and fleet cost economics.

## Scoring & Cost Metric

- **Truth-scored tiers:** frozen [`bench/score.py`](../bench/score.py) (SHA-256 prefix `00b6c239`), `minimap2 -x asm20 -c` against reference genomes. Each reference counts at most once per tier: **MQ** (≥50% complete, ≤10% contaminated), **HQ** (≥90% / ≤5%), **95/2**, and **99/1**.
- **Wild metagenomes:** official **CheckM2 1.1.0** + official **GUNC 1.1.1** (GUNC pass required for all reported wild counts).
- **CPU cost:** **CPU-hours (`user + sys`)** from `/usr/bin/time`, used because concurrent runs on shared hosts affect wall times.

## 0. 2×5 Benchmark Suite

Ten panels (`5` single-sample + `5` multi-sample) run on matched cloud Spot (`c3d-highmem-90`) and workstation hardware with frozen `bench/score.py` (`00b6c239`) for synthetic communities and official CheckM2 1.1.0 + GUNC 1.1.1 for real wild cohorts. Only the two CAMI II Marine panels were used during development; the other 8 panels are out-of-sample.

### Row 1 — Single-Sample (`MQ / HQ`)

| Benchmark | Exposure | Ours | MH + MB2 | MH + SB2 | MH + DAS | MH + VAMB | metaSPAdes + best |
|---|---|---:|---:|---:|---:|---:|---:|
| **CAMI II Airways** (S = 1) | Out-of-sample | **13 / 3** | 9 / 3 | 12 / 3 | 9 / 3 | 6 / 1 | 13 / 2 |
| **CAMI II GI** (S = 1) | Out-of-sample | **11 / 8** | 8 / 3 | 8 / 5 | 5 / 5 | 4 / 3 | 9 / 4 |
| **CAMI II Marine** (S = 1) | *In-sample* | 22 / 12 | **28 / 16** | 27 / 13 | 26 / 15 | 16 / 7 | 24 / 12 |
| **ZymoBIOMICS D6331** (S = 1) | Out-of-sample | **9 / 9** | 7 / 2 | 9 / 7 | 10 / 6 | 10 / 6 | 10 / 6 |
| **Wild monkey gut** (`SRR26073960` / `PRJNA1017905`, S = 1, GUNC-pass) | Out-of-sample | 59 / 28 | 63 / 24 | 62 / 28 | 54 / 27 | 47 / 24 | **66 / 30** |

### Row 2 — Multi-Sample (`MQ / HQ`)

| Benchmark | Exposure | Ours | MH + MB2 | MH + SB2 | MH + DAS | MH + VAMB |
|---|---|---:|---:|---:|---:|---:|
| **CAMI II Airways** (10 samples) | Out-of-sample | **62 / 36** *(95/2: 22)* | 46 / 18 | 45 / 21 | 31 / 19 | 0 / 0* |
| **CAMI II GI** (10 samples) | Out-of-sample | **89 / 56** *(95/2: 41)* | 69 / 27 | 80 / 46 | 62 / 40 | 0 / 0* |
| **CAMI II Marine** (10 samples) | *In-sample* | **193 / 136** *(95/2: 114)* | 153 / 94 | 170 / 111 | 145 / 103 | 87 / 37 |
| **HMP2 Human gut** (`PRJNA398089`, 10s, GUNC-pass) | Out-of-sample | 25 / 11 *(38 / 15 raw)* | **33 / 12** | 31 / 11 | 20 / 13 | 15 / 5 |
| **Wetland bioreactor** (`PRJEB41770`, 8s, GUNC-pass) | Out-of-sample | **11 / 1** *(15 / 1 raw)* | 8 / 2 | 10 / 1 | 6 / 1 | 0 / 0* |

*\*VAMB 5.0.4 exited cleanly (`rc = 0`) on multi-sample co-assemblies, but without `-o` binsplitting its VAE/medoid clustering collapsed 96–99% of contigs into 1–4 giant chimeric mega-bins (>84% contamination) on Airways 10s, GI 10s, and Wetland 8s.*

### Recovery Orthogonality Across 18 Studies (12 Truth + 6 Real Wild)

Per-species recovery overlap (Jaccard `|A ∩ B| / |A ∪ B|`) across 5 single-sample truth studies, 7 multi-sample truth studies, and 6 real wild single-sample studies (222 MQ / 117 HQ wild species clustered at 95% ANI via `skani`):
- **Real wild single-sample (6 studies, 4 biomes):** Ours shares **0.63 MQ / 0.54 HQ** mean Jaccard overlap with MEGAHIT/metaSPAdes binners vs **0.75 MQ / 0.73 HQ** among those binners (lower in **6 of 6** studies). **17.2%** of our wild MQ and **29.5%** of our wild HQ species were missed by MetaBAT2 on the same reads.
- **Multi-sample truth (7 studies, 491 MQ / 348 HQ union):** Ours recovers **474 / 491 (96.5%)** of the MQ union and **336 / 348 (96.6%)** of the HQ union, including **73 MQ and 78 HQ genomes missed by all four MEGAHIT binners combined**.

## 1. Out-of-Sample Benchmarks

### 1.1 Truth-Scored Out-of-Sample Tiers

| Benchmark | Ours (Frozen Release) `MQ / HQ / 95-2 / 99-1` | Best Baseline(s) `MQ / HQ / 95-2 / 99-1` | CPU-h (Ours vs Best Baseline) | Takeaway |
|---|---|---|---|---|
| **ZymoBIOMICS D6331** (real NovaSeq, 21 genomes, S = 1) | **9 / 9 / 5 / 1** | SemiBin2 9 / 7 / 5 / 0; VAMB 10 / 6 / 1 / 0; DAS Tool 10 / 6 / 3 / 0; MetaBAT2 7 / 2 / 0 / 0 *(metaSPAdes/COMEBin timed out)* | **0.86 vs 2.90–3.12** (**3.4–3.6×** less CPU) | +2 to +3 HQ, ties SemiBin2 at 95/2, −1 MQ vs VAMB/DAS Tool |
| **CAMI II Human Airways, sample 4** (S = 1) | **13 / 3 / 2 / 0** | SemiBin2 12 / 3 / 1 / 0; MetaBAT2/DAS Tool 9 / 3 / 0–1 / 0; VAMB 6 / 1 / 1 / 0 | **1.38 vs 15.13–15.48** (**11.0×** less CPU) | +1 MQ, +1 `95/2` at 11× less CPU |
| **CAMI II Human Airways, full 10 samples** (50 Gbp, 828 genomes) | **62 / 36 / 22 / 2** (149 bins, 77.3 min wall) | *MEGAHIT co-assembly DNF under 3-hour workstation cap (completed Spot-VM baselines in Section 0: MB2 46/18, SB2 45/21, DAS 31/19)* | **17.97 CPU-h** *(ours only)* | Leads all baselines (+16 MQ, +15 HQ) and finished within 3-hour cap |
| **Post-2025 NCBI RefSeq `nondev_ncbi20_s2`** (S = 2, 20 genomes, 0% ≥85% ANI overlap to DEV; matched 8T pure CPU) | **6-k: 19 / 16 / 15 / 2**<br>**4-k: 18 / 14 / 14 / 2** | SemiBin2 17 / 12 / 7 / 2; MetaBAT2 16 / 10 / 7 / 1 | **6-k: 7.2×** / **4-k: 10.0×** less CPU vs MEGAHIT+SB2 | Leads all metrics (**+4 HQ, 2.1× more `95/2`**) |

### 1.2 Unseen Wild Single-Sample Metagenomes (Official CheckM2 1.1.0 + GUNC 1.1.1)

Cells show **GUNC-pass MQ / HQ** (raw CheckM2 MQ in parentheses where relevant):

| Wild Run (S = 1, GCP `c3d-highmem-90`) | Ours (4-k Fleet) | MEGAHIT + MetaBAT2 | MEGAHIT + SemiBin2 | MEGAHIT + DAS Tool | CPU-h (Ours vs MEGAHIT+SB2) | Ours MQ/CPU-h Advantage |
|---|---|---|---|---|---|---:|
| **Snub-nosed monkey gut** (`SRR26073960`, 6.46 Gbp) | **59 / 28** *(74 raw)* | 63 / 24 *(66 raw)* | 62 / 28 *(68 raw)* | 54 / 27 *(58 raw)* | **2.02 vs 16.81** (8.3×) | **7.93×** |
| **Yellowstone hot spring** (`SRR35816490`, 10.78 Gbp) | 5 / 2 *(6 raw)* | **13 / 6** *(16 raw)* | **14 / 5** *(17 raw)* | 12 / 6 *(15 raw)* | **2.48 vs 17.73** (7.2×) | **2.56×** |
| **Hakuba hot spring** (`DRR596237`, 5.08 Gbp) | 5 / 2 *(6 raw)* | **12 / 4** | **10 / 4** | **10 / 4** | **1.52 vs 9.78** (6.5×) | **3.24×** |
| **Shallow hot-spring control** (`SRR27022454`, 0.94 Gbp; dev control) | 3 / 1 *(7 raw)* | 3 / 2 | **6 / 3** | 5 / 2 | **0.56 vs 4.74** (8.5×) | **4.25×** |
| **Merganser gut** (`SRR35029501`, 12.1 Gbp) | **25 / 9** | *MEGAHIT DNF (>75 min cap)* | *MEGAHIT DNF* | *MEGAHIT DNF* | — | — |
| **Two aquatic runs & Saguaro soil** | ≤2 MQ | ≤2 MQ | ≤2 MQ | ≤2 MQ | — | — |

On real single-sample runs, our raw MQ bins are shorter (median N50 1.8–12.8 kb vs 3.3–50 kb for MEGAHIT) and fail GUNC more often when `<1 kb` unitigs remain in the output FASTAs (Section 3).

## 2. In-Sample Development Benchmarks

### 2.1 Frozen Release Engine (3-Seed Means on Local Workstation + GCP Single Runs)

Cells are **MQ / HQ (90/5) [strict 95/2]**, scored cold with `bench/score.py` (`00b6c239`):

| Benchmark (Genomes, Samples) | Ours (Frozen Release) | MEGAHIT + MetaBAT2 | MEGAHIT + SemiBin2 | MEGAHIT + VAMB | MEGAHIT + DAS Tool | CPU Speedup (GCP / 8T) |
|---|---|---|---|---|---|---:|
| **MBARC-26** (23 g, real mock, S = 1) | **11.0 / 11.0 [7.7]** | 12 / 5 [3] | 11 / 9 [6] | 11 / 10 [5] | 12 / 11 [6] *(metaSPAdes+MB2: 12 / 9 [5])* | **3.3–4.0×** |
| **tiny_4s multi-strain** (30 g, S = 4) | **19.3 / 17.0 [12.0]** *(20, 20, 18)* | 16 / 13 [11] | 16 / 11 [11] | 16 / 13 [11] | 16 / 12 [11] | **7.6–10.4×** |
| **Cross-kingdom `xk_S4`** (51 replicons, S = 4) | **47.7 / 46.0 [41.7]** | 34 / 28 [22] | 31 / 26 [22] | 35 / 30 [24] | 26 / 24 [17] | — |
| **`jin-ms8` real gut** (51 g, S = 8) | **20.7 / 16.0 [9.0]** | 16 / 7 [3] | 19 / 11 [6] | 15 / 10 [6] | 14 / 11 [7] | — |
| **NovaSeq-12 real gut** (62 g, S = 12) | **35.7 / 26.7 [18.7]** *(GCP: 36 / 28 [15])* | 30 / 18 [5] *(GCP: 30 / 20 [5])* | 27 / 23 [12] *(GCP timeout)* | 26 / 20 [7] | 28 / 23 [9] | **5.4–5.8×** |
| **CAMI II Marine, sample 0** (S = 1, GCP) | 22 / 12 [9] *(99/1: **6**)* | **28 / 16 [10]** *(99/1: 4)* | **27 / 13 [10]** | 16 / 7 [6] | 26 / 15 [9] | **13.0–13.4×** |
| **CAMI II Marine, full 10 samples** (50 Gbp, 776 g, GCP) | **193 / 136 [114]** *(99/1: 51)* | 153 / 94 *(Spot-VM rerun; DNF under earlier cap)* | 170 / 111 | 87 / 37 | 145 / 103 | **>10×** |
| **CAMI II Strain Madness, 10 samples** (20 Gbp, 408 g, GCP) | **12 / 5 [4]** | *MEGAHIT DNF* | *MEGAHIT DNF* | *MEGAHIT DNF* | *MEGAHIT DNF* | **>10×** |

*Misjoin trade-off:* On the four local multi-seed tiers, our kept bins carry more ≥1 kb structural misjoins than baselines on `mbarc26` (27–31 vs 18–24), `xk_S4` (204–212 vs 45–131), and `jin-ms8` (77–85 vs 35–56), while having the fewest misjoins per kept bin on `NovaSeq-12` (1.7 vs 2.1–2.3).

### 2.2 Pre-Freeze Development Prototypes

Single-seed (`42`) panels run on pre-freeze prototypes and not re-run on the frozen release:
- **Cross-kingdom reference panel (86 genomes, contigs ≥10 kb):** S = 1: 60/45 [34] vs MEGAHIT+MetaBAT2 42/33 [27] and SemiBin2 40/35 [24]; S = 4: 75/60 [51] vs VAMB 65/53 [44]; S = 12: 80/66 [55] vs VAMB 65/54 [43].
- **Five shallow single-sample wild controls (0.94–1.88 Gbp, CheckM2+GUNC):** MEGAHIT + SemiBin2 led at 14/3 GUNC-pass MQ/HQ vs 12/2 for late Prototype D (median N50 5.3 vs 1.7 kb), though our prototype recovered a 38.0 Mb nuclear eukaryote (0% BUSCO duplication, 3.1× larger than SemiBin2's).
- **`cook2024` gut phages (8 phages, S = 1):** single-contig MEGAHIT ≥10 kb bins beat our prototype (8/6 vs 5/5).

## 3. Single-Sample Failure Forensics and Fleet Economics

Controlled same-host reruns (8 threads, official CheckM2 1.1.0 + GUNC 1.1.1) separated three effects:

### 3.1 4-k Fleet Mode vs 6-k Quality Mode vs Post-Hoc `<1 kb` Filtering

Auditing all 61,896 runs showed that the `fast-cloud` preset (`--fast --klist 31,59,89,119`, NovaSeq FASTA) generated **79.9%** of cumulative delta MQ species (`v7` + `v9` eras).

Switching from 4-k fleet mode (`4k_fast`) to full 6-k quality mode (`6k_nofast_qual`) cost **+42–56% more CPU** and shifted GUNC-pass MQ/HQ by only **+1/+1** on Yellowstone (`5/1 → 6/2`), **+1/0** on Hakuba (`5/2 → 6/2`), and **−3/+2** on Monkey gut (`62/28 → 59/30`).

By contrast, dropping `<1 kb` contigs from emitted bins post-hoc (`--min-contig-len 1000`, 0% extra assembly CPU) improved all three wild runs:

| Wild Sample | Fleet `4k_fast` (GUNC-pass MQ / HQ · Fail %) | Full `6k_nofast_qual` (+42–56% CPU) | **`4k_fast` + drop `<1 kb` (0% extra CPU)** | MEGAHIT Baselines (`MB2 / SB2 / DAS`) |
|---|---|---|---|---|
| **Monkey gut (`SRR26073960`)** | 62 / 28 · 18.4% fail | 59 / 30 · 16.9% fail | **68 / 31 · 5.6% fail** *(exceeds all MEGAHIT baselines)* | 63/24 · 62/28 · 54/27 |
| **Yellowstone (`SRR35816490`)** | 5 / 1 · 16.7% fail | 6 / 2 · 25.0% fail | **6 / 3 · 14.3% fail** *(3× HQ)* | 13/6 · 14/5 · 12/6 |
| **Hakuba (`DRR596237`)** | 5 / 2 · 16.7% fail | 6 / 2 · 14.3% fail | **6 / 2 · 0.0% fail** | 10/2 · 8/4 · 9/4 *(same host)* |

### 3.2 Three Single-Sample Failure Modes

1. **`<1 kb` unitig admixture causing GUNC failures (Monkey gut & sediment):** On Monkey gut, our pipeline assembled and binned more total sequence (222.0 Mb) and more raw CheckM2 MQ bins (74 vs 66–68 for MEGAHIT) than every baseline, but lost 15/74 (20.3%) to GUNC because failing bins carried 5.7× more `<1 kb` sequence (median 10.0% vs 1.75%). Dropping `<1 kb` contigs at output flipped 9 of 14 failing bins to GUNC PASS (e.g., CSS 0.94 → 0.00, 0.84 → 0.00, 0.67 → 0.07 after removing 1.1% of bases).
2. **Single-sample over-merging (Yellowstone `SRR35816490`):** Our pipeline binned nearly identical total sequence (38.8 vs 37.0 Mb) and 11 bins ≥80% complete (vs 12 for MetaBAT2), but 5 bins were over-merged (>10% contamination, 11.3–51.8%) where 1D coverage + TNF could not split closely related thermophiles across shared graph repeats.
3. **Low/medium-coverage single-sample assembly deficit (Hakuba & CAMI Marine S1):** On Hakuba, MEGAHIT assembled **29.95 Mb** ≥1 kb (N50 3,955 bp) vs **15.98–16.83 Mb** (N50 2,340 bp) for `bm-graph`. On CAMI Marine S1, all 6 genomes MQ in MetaBAT2 but missed by ours were under-assembled in `bm-graph` (only 2 were lost to bin splitting).

### 3.3 Fleet Economics at Fixed Budget

At fixed budget $B$, total discovery scales with **genomes per CPU-hour**, not genomes per sample:
- Across **9 of 9 timed head-to-head tiers — including both hot springs** — our pipeline recovered **2.56× to 11.94× more GUNC-pass/truth MQ genomes per CPU-hour** than `MEGAHIT + SemiBin2` (Yellowstone **2.56×**, Hakuba **3.24×**, Monkey gut **7.93×**, CAMI Marine S1 **10.61×**, CAMI Airways S1 **11.94×**).
- Hot springs and vents were **2.3% of the 61,896 runs** (1,403 runs; 5.8% of delta MQ). Across the other 94.2% of catalog biomes, `MEGAHIT + SemiBin2`'s per-sample yield edge was ~1.07× (1.29× pooled across all wild runs) at **7.74×** higher median CPU (**7.40×** total fleet multiplier after 5% shared QC/ingress overhead).
- **Fleet counterfactual:** Running all 61,896 metagenomes with `MEGAHIT + SemiBin2` would have cost **~\$71,000** (range \$32k–\$119k) vs ~\$9,600. Spending the same \$9,600 on `MEGAHIT + SemiBin2` would have processed ~8,364 runs and recovered **5.7×–6.9× fewer MAGs**, before accounting for deep-run timeouts and narrower ecosystem coverage.
