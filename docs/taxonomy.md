> Note: AI-generated technical report (not line-edited by a human).

# Taxonomy, Phylogenetic Bootstraps, and Uncertainty Bounds

Roughly 80% of our novel prokaryotic species sit below 80% ANI to any public reference genome, so ANI alone cannot assign higher taxonomy. We placed clean HQ novel genomes onto **GTDB R232** with **GTDB-Tk 2.8.0**, and audited deep candidate lineages using **10-replicate reference-subsampled FastTree2 trees**, **IQ-TREE3 (`LG+G4` and `WAG+G4`, 1,000 UFBoot + 1,000 SH-aLRT)**, **ribosomal-protein (`rp16`) concordance trees**, **isotonic RED calibration**, and **species-clustering sensitivity grids**.

All deep higher-rank placements below are **computational candidate lineages** on GTDB R232; formal nomenclature requires community curation and type-material / SeqCode review.

## 1. Taxonomic Counts and Error Bars

Higher-rank pool: clean HQ canonical species novel against all 5 references with no `skani` hit (≥80% ANI) to GTDB, SPIRE, or GlobDB (**63,679** total = **61,717** Bacteria + **1,962** Archaea). Of these, **17,057** were classified by GTDB-Tk R232: **100% census of all 1,962 Archaea** plus **15,095 Bacteria** (10,975 early-catalog + 4,120 uniformly random post-Dec-4 sample).

| Rank | Directly Observed (`15,095` Bac + `1,962` Arc census): Conservative / Central / Liberal | Full-Catalog Projected (`61,717` Bac + `1,962` Arc): Conservative / **Central [95% CI]** / Liberal | Basis |
|---|---|---|---|
| **Candidate New Phyla** | **1** / **1–2** / **4** *(0 Archaea)* | **1** floor / **1–2** audited *(+0 observed in 4,120 post-Dec-4 Bac; 95% binomial upper +34)* | **B2** strongly supported (10/10 FastTree, IQ-TREE3 LG **99.4/100**, WAG **97.9/99**, calRED 0.25–0.31); **B4** borderline phylum/class; **B1** demoted to candidate class (nested 100/100 in Actinomycetota) |
| **Candidate New Classes** | **4** / **5–6** / **12** *(0–1 Archaea)* | **4** floor / **5–6** audited *(+0 central, +4 liberal in 4,120 post-Dec-4 Bac)* | **B1, B3, B7, B8** unanimous (10/10 FastTree + IQ-TREE3 UFBoot 97–100%); central adds **B4** and/or **B6** |
| **Candidate New Orders** | **36** / **39** / **39** *(34 Bac + 5 Arc; liberal Arc = 11)* | **39** floor / **110 [81–154]** / **145–229** | Empirical rarefaction ($\alpha = 0.795$) on 54 Bac order genomes → 105 [76–149] Bac + 5 Arc census |
| **Candidate New Families** | **122** *(pilot-adj)* / **205** *(backbone)* / **301** *(162 Bac + 43 Arc)* | **~280** *(pilot-adj)* / **552 [500–606]** *(backbone)* / **818–1,060** | Rarefaction ($\alpha = 0.731$) on 395 Bac family genomes → 509 [457–563] Bac + 43 Arc census *(pilot retention ~49%, wide CI due to n = 5)* |
| **Candidate New Genera** | **1,066** / **1,433 [1,139–1,716]** *(pilot-corr)* | **2,844** / **4,694 [2,919–6,908]** *(pilot-corr)* / **8,550** *(linear)* | Backbone→final transition bootstrap ($n = 99$) corrects backbone genus inflation; rarefaction ($\alpha = 0.685$) → 4,385 [2,610–6,599] Bac + 309 Arc census |

## 2. Phylogenomic Audit of Candidate New Phyla and Classes

Rank calls are **topology-limited**: a lineage nested inside a focal phylum crown cannot be called a candidate phylum regardless of RED, and one nested inside a known class crown cannot be called a candidate class. GTDB R232 central boundaries: Bacteria phylum/class **0.409** (IQR 0.371–0.439, SD 0.359–0.459), class/order **0.564**; Archaea phylum/class **0.374**, class/order **0.516**. IQ-TREE3 supports are **SH-aLRT / UFBoot (%)**.

| ID | Specimen(s) (CheckM2 comp/cont; GUNC CSS; rRNA/tRNA) | Focal GTDB Phylum | Proteome AAI / nn-mAAI | 10-Subsample FastTree calRED (mean ± SD; topo-limited call) | IQ-TREE3 `LG+G4` & `WAG`/`rp16` Concordance | Audited Candidate Verdict |
|---|---|---|---|---|---|---|
| **B2** | `SRR30322410__ns1bin0023` (98.5/1.1; CSS 0.07; 16S+23S+20 tRNA) | `p__Cyanobacteriota` | 44.3% / 0.680 | **0.248 ± 0.017** (10/10 phylum, 0/10 inside) | Sister to Cyanobacteriota: `focal+B2` **100/100**, `focal_alone` **99.4/100** (WAG **97.9/99**); all 3 classes 100/100; calRED **0.306** (`rp16` 0.382) | **Candidate new bacterial PHYLUM** (sister to Cyanobacteriota) |
| **B4** | `SRR35204273__ns1bin0045` (98.5/2.1; CSS 0.12; 16S+20 tRNA) | `p__Bdellovibrionota_G` | 45.5–47.4% / 0.738 | **0.266 ± 0.055** (8/10 phylum, 2/10 class) | Excluded from `p__Bdellovibrionota_G` **100/100** and `c__UBA10199` **100/93**; weakly nested in `p__Bdellovibrionota` 74.4/64; calRED 0.373 (`rp16` 0.294) | **Borderline candidate PHYLUM / CLASS** (conservative = class) |
| **B1** | `SRR30322404__ns1bin0038` (100.0/0.0, CSS 0.05, 16S+23S+20 tRNA) + `SRR30322384__ns1bin0031` (91.5/1.2, CSS 0.14; pair AAI 56.8%) | `p__Actinomycetota` | 48.6–52.0% / 0.761–0.783 | **0.264 ± 0.019** (10/10 class, 10/10 inside) | Monophyletic 100/100; **nested inside `p__Actinomycetota` 100/100** under LG, WAG, and `rp16` (100/99); calRED 0.333 | **Candidate new bacterial CLASS** *(demoted from raw GTDB-Tk phylum call by 100/100 nesting)* |
| **B3** | `SRR12274748__ns1bin0003` (92.1/2.5; CSS 0.07; 16S+23S+20 tRNA; 7.59 Mb) | `p__Myxococcota` | 45.5–46.8% / 0.737 | **0.376 ± 0.027** (10/10 class) | Nested in `p__Myxococcota` 100/99; outside sister classes 100/100; calRED 0.406 | **Candidate new bacterial CLASS** |
| **B7** | `SRR30015101__ns1bin0002` (91.6/0.7; CSS 0.03; 16S+23S+20 tRNA; N50 129 kb) | `p__Planctomycetota` | 45.5–46.1% / 0.642 | **0.401 ± 0.031** (10/10 class) | Nested in `p__Planctomycetota` 100/100 (`rp16` 99.6/100); outside `Planctomycetia` 100/100; calRED 0.411 | **Candidate new bacterial CLASS** |
| **B8** | `SRR6670123__ns1bin0111` (93.8/0.2; CSS 0.09; 16S+17 tRNA; 702 kb CPR) | `p__Patescibacteriota` | 50.2–50.5% / 0.736 | **0.458 ± 0.027** (10/10 class) | Nested in `p__Patescibacteriota` 100/100; sister to `Saccharimonadia` 100/100 (`rp16` 95.7/99); calRED 0.408 | **Candidate new bacterial CLASS** |
| **B6** | `SRR22534032__ns1bin0007` (92.9/1.1, CSS 0.08) + `SRR35927041__ns1bin0002` (93.7/1.2, CSS 0.11; pair AAI 47.5%) | `p__Calditrichota` | 47.5–48.3% / 0.753–0.778 | **0.407 ± 0.041** (5 phylum / 2 class / 3 order) | Monophyletic 100/100; outside `c__Calditrichia` 71.8/86 (full alignment) / 67.8/79 (`rp16`) | **Borderline candidate CLASS / ORDER** (unresolved basal support) |
| **A1** | `SRR29761459__ns1bin0089` (91.7/0.7; CSS 0.21; 814 kb DPANN) | `p__Micrarchaeota` | 45.9–47.1% / 0.632 | **0.365 ± 0.017** (9/10 order) | Nested inside `c__Micrarchaeia` 100/100 on `rp16` and 9/10 FastTree | **Candidate new archaeal ORDER** *(0 candidate archaeal phyla or central classes)* |

Raw GTDB-Tk RED originally called two candidate bacterial phyla (`B2` and `B1`). ML bootstrapping demoted `B1` to a candidate class inside Actinomycetota (100/100 across LG, WAG, and `rp16`), elevated `B4` to a borderline second phylum candidate, and excluded an earlier candidate (`B5`, `p__Bacillota`) that failed post-freeze novelty and resolved as an order.

**100% Archaeal Census (1,962 clean HQ 5-ref-novel no-skani-hit Archaea):** **0 candidate phyla**, **0 central candidate classes** (1 liberal call under IQR/SD boundaries: `SRR25508672__ns1bin0057` in `p__Thermoproteota;c__Methanomethylicia`, RED 0.370), **5 distinct candidate orders** (11 liberal), **43 distinct candidate families** (mAAI p25–p75: 31–47), and **309 distinct candidate genera** (234–350).

## 3. Species-Clustering Sensitivity and Bootstrap Error Bars

Study-cluster bootstrap uncertainty over unscreened tail species (1,000 replicates) is **±0.1–0.2%**, while definitional choices (ANI/AF cutoff and clustering algorithm) shift counts by **−5% to +3%**.

### Author-MAG-Clean Novel Species Sensitivity (All 5 References, Single Linkage)

| ANI / AF Cutoff | All Clean Species (`MQ / Strict / HQ`) | 5-Ref Novel Floor (`MQ / Strict / HQ`) |
|---|---:|---:|
| 94% / 20% | 231,686 / 179,704 / 104,841 | 192,278 / 146,575 / 83,941 |
| 94% / 25% | 232,002 / 179,781 / 104,872 | 192,533 / 146,639 / 83,967 |
| **95% / 20% (locked)** | **237,671 / 183,500 / 106,611** | **204,215 / 155,014 / 88,733** *(204,143 / 154,963 / 88,713 on canonical rep)* |
| 95% / 25% | 237,716 / 183,512 / 106,621 | 204,259 / 155,026 / 88,743 |
| 95% / 50% | 238,109 / 183,628 / 106,695 | 206,889 / 156,649 / 89,989 |
| **96% / 50% (GlobDB rule)** | **238,935 / 184,220 / 106,868** | **209,647 / 158,935 / 91,291** *(lower bound; absorbed 95–96% bins not stored)* |

**Algorithm & seed stability (80 runs = 4 algorithms × 20 seeds):**
- At 95% ANI / 25% AF, single linkage, average linkage (UPGMA), complete linkage, greedy quality-first (dRep/galah-style), and greedy random-order agree within **+0.2%** (+180 to +274 strict novel species).
- **97.9%** of multi-genome species at 95/25 (**99.3%** at 96/50) form identically across all 80 runs; linkage SD across seeds is ≤2 species.
- All-vs-all `skani` verification (102,357 pairs ≥90% ANI) found **0 missed merges at ≥95% ANI / 20% AF** in the locked catalog.

## 4. Limitations

- **Unsampled post-Dec-4 bacteria:** 46,622 of the 61,717 clean HQ 5-ref-novel no-skani-hit bacteria have not been run through full GTDB-Tk placement; the table separates the phylogenetically audited floor from rarefaction projections.
- **Pilot correction sample size for families:** The backbone→final transition correction has $n = 99$ for genera but only $n = 5$ for families, so both backbone and pilot-adjusted family counts are shown.
- **Absorbed commit-time bins:** 204,832 bins absorbed at commit time (≥95% ANI to an existing representative) were not stored separately, making 96/50 species counts conservative lower bounds.
