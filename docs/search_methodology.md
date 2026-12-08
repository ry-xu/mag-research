> Note: AI-generated technical report (not line-edited by a human).

# Archive Search, Queue Reranking, and Discovery Economics

Across a 4.5-day cloud campaign, our Spot VM fleet processed **61,896 public metagenomes** (~560–586 Tbp input; ~500 Tbp read after depth caps) for **~\$9,650 total cloud spend** (under \$10,000 all-in, including the fleet, offline GUNC backfill, and cloud benchmarks), averaging **~\$0.14/metagenome**. Supporting campaign tables are in [`data/`](../data/).

## 1. Pre-Assembly Archive Filtering (254,634 Environmental Runs)

In audited slices of public SRA shotgun runs, **70–87%** (central estimate 79%) are human clinical cohorts, lab mice, livestock, or food microbiomes already well-covered by public catalogs. **No human metagenomes were targeted.**

From 254,634 candidate non-human environmental runs, four zero-assembly filters ran before compute:
1. **Assemblability (Logan):** skipped 52,815 shallow/degraded runs whose public Logan k-mer unitigs had almost no sequence ≥ 2 kb (~1.2 species/\$ forgone vs a queue cutoff of 28.2).
2. **Host DNA (NCBI SRA STAT k-mer profiles):** skipped 4,536 runs with ≥ 50% animal + land-plant reads or ≥ 15% human reads (~2.7 species/\$ forgone). Green algae (*Chlorophyta*) were exempt to keep microbial eukaryotes.
3. **Within-study near-clones (`skani`):** skipped 5,670 runs ≥ 95% ANI (≥ 80% AF) to an already-queued sibling in the same BioProject.
4. **Zero-egress transport:** `.sra` files were pulled only from AWS Open Data (`sra-pub-run-odp`) into Spot VMs at \$0 egress.

## 2. Adaptive Hourly Queue Reranking

From Phase 2 (run 34,526), an hourly explore/exploit queue reranker refit on the live commit log and ranked remaining runs by expected deduplicated value per dollar across all four microbial groups:
- **Novelty prior:** Poisson GBDT ensemble trained on Logan assembly statistics, read depth, platform, biome, and 25 NCBI STAT taxonomic features (+2.3 to +5.4 percentage points recall at 20% budget across 2,966 held-out studies).
- **Study and geographic posteriors:** Empirical-Bayes Gamma–Poisson posteriors per BioProject and per ~25 km spatial grid cell, updated as early runs from a study or site commit.
- **Self-rediscovery discount:** **68%** of species rediscoveries came from the same BioProject and another **12%** from a different study within **1 km** (80% hyper-local). An hourly logistic model discounted runs likely to rediscover species already in our catalog.
- **Kingdom weighting:** Giant viruses weighted 2.5× and microbial eukaryotes 4.0× (vetoed in host-associated biomes).

### Realized Campaign Phases

The detailed cost/yield ledger was frozen at 60,104 runs (\$8,602.26 in [`data/era_summary.csv`](../data/era_summary.csv)); late waves brought total committed runs to **61,896** (585.7 Tbp input; 887,150 confirmed CheckM2 MQ bins) and total cloud spend (including late waves, GUNC backfill, and cloud benchmarks) to **~\$9,650**:

| Campaign Phase | Runs (60,104 snapshot) | Final Total Runs | Mean Input / Read Gbp | Cost / Run | New QS > 50 (snapshot) | QS > 50 / \$ | Self-Hit Rate |
|---|---:|---:|---:|---:|---:|---:|---:|
| Phase 1: shallow, single tier (`pre-v7`) | 34,525 | 34,525 | 3.86 / 3.86 | \$0.071 | 39,733 | **16.1** | — |
| Phase 2: 3 depth tiers + hourly reranker (`v7`) | 16,341 | 16,341 | 16.44 / ≤15.55 | \$0.289 | 126,960 | **26.9** | 0.41 |
| Phase 3: dense VM packing, 16 Gbp cap, late probes (`v9`) | 9,238 | 11,030 | 17.36 / ≤10.70 | \$0.153 | 50,416 | **35.7** | 0.58 |
| **Total** | **60,104** (\$8,602) | **61,896** (~\$9,650 all-in) | **562–586 Tbp** | **\$0.143** | **217,109** *(pre-GUNC backfill)* | **25.2** | — |

*Operational incidents:* (1) During Phase 1 (first ~39 hours), a `skani 0.4.0` batching bug dropped pre-built sketches mixed with FASTA queries, allowing 4,692 duplicate MQ species to commit; all were merged in post-campaign canonicalization ([`quality_and_validation.md`](quality_and_validation.md)). (2) At the start of Phase 3, a buggy dud-sample pre-gate dropped ~half of runs for 25 minutes (107 of 249 commits produced zero bins) before being disabled.

## 3. Late-Stage Exploration Probes

When static-queue yield dropped to 7–12 net species/\$, ~\$93 in small probes outside our initial filter uncovered four missed sources:

1. **Wild-animal guts:** Initially excluded wholesale; probing wild non-model hosts yielded **71–142 strict species per project dollar** (vs ~25 average).
2. **16 Gbp cap on high-diversity habitats:** Capping reads at 16 Gbp cut per-run cost ~2.9× for low-complexity guts, but left 53% of bases unread on deep environmental samples, pushing ~10× populations below assembly depth. In a matched same-file test (40 Gbp vs 16 Gbp on 5 high-diversity targets), novel species rose **2.3–3.7×** on the top 3 pairs (Nebraska alkaline lake 23 → 60; Antarctic endoliths 22 → 51; subglacial till 7 → 26), yielding **89.9 marginal MQ species/\$**. Raising the cap to 48 Gbp lifted extreme habitats to **33–60 species/\$**.
3. **Microbes inside `library_source = GENOMIC` ("host genome") uploads:** A local zero-cost DIAMOND read-sampling assay across 240 host-genome runs rejected ~200 host-dominated libraries (corals, tunicates, cloned mosses) while finding wild marine sponges up to **80% prokaryotic (26% archaeal)** and wild *Sphagnum* mosses at **37–76% prokaryotic**.
4. **Sandpiper (Queensland University of Technology):** Late in the run we found Sandpiper's precomputed SingleM marker-gene index across 913k SRA runs. Counting unplaced marker taxa at ≥10× coverage ("n10") separated high-yield targets from duds with **AUC = 0.960–0.975** and **80% top-100 precision** vs **6–10%** for our metadata/ML rankers — without downloading any reads. Sandpiper also flagged a mislabeled desert-spring study (`PRJNA1370125`) with 374 registered MIMAG BioSamples (no public assemblies yet), prompting our pre-commit BioSample anti-scooping shield (blocking 17 of 81 late-stage candidates and motivating the retroactive 1,378-study exclusion floor in [`quality_and_validation.md`](quality_and_validation.md)).

## 4. Counterfactuals and Niche Yields

A within-study saturation model fitted across 36 biome pools (23,739 commits, weighted $R^2 = 0.18$; [`data/counterfactual_model.json`](../data/counterfactual_model.json)) compares equal-budget trajectories at \$8,602:
- **Actual adaptive search:** 217,109 strict species (pre-backfill snapshot)
- **No late exploration (static queue continued from \$8,188):** ~206.8k (204.6k–209.0k; +10.3k gained over the last ~\$414)
- **Random sampling of curated non-human queue:** ~141.3k (106.3k–158.9k; 1.54× lift, mixing search policy and pipeline upgrades)
- **Random sampling of all public SRA metagenomes ≥ 4 Gbp:** ~38.5k (24.8k–53.3k as host/clinical share varies 87%–70%; ~5.6× lift)

### Niche Yields (52,727 Author-MAG-Clean Runs; Mean 24.7 Strict Species / Project \$)

Depth-weighted canonical QS > 50 species per project dollar (`[interpolated equal-cost-per-run]` in brackets; [`data/niche_hotspots_verified.csv`](../data/niche_hotspots_verified.csv)):

| Niche | Runs / Studies | Strict Species / \$ (dw) `[interp.]` |
|---|---:|---:|
| *Neotoma* woodrats (1 study) | 5 / 1 | **142** `[154]` |
| Fossorial / hibernating rodents | 106 / 9 | **130** `[95]` |
| Musk deer | 69 / 6 | **124** `[89]` |
| Anteaters and armadillos (1 study) | 16 / 1 | **99** `[140]` |
| Voles | 151 / 5 | **96** `[72]` |
| Pikas | 70 / 5 | **77** `[64]` |
| Wild elephants | 54 / 19 | **71** `[73]` |
| Groundwater / aquifers (≥25 Gbp) | 655 / 48 | **60** `[118]` *(51 excl. PRJNA858913)* |
| Caves and karst (≥25 Gbp) | 12 / 9 | **55** `[100]` |
| Geothermal hot springs (≥25 Gbp) | 135 / 26 | **55** `[102]` |
| Ferruginous & microbial mats (≥25 Gbp) | 116 / 61 | **40** `[71]` |
| Hydrothermal vents and seeps (≥25 Gbp) | 122 / 34 | **33** `[65]` |
| *Control:* bulk soil (all depths) | 5,824 / 1,246 | 21 `[20]` |
| *Control:* bird and fish guts | 163 / 58 | 19 `[16]` |
| *Control:* marine pelagic | 3,386 / 830 | 9 `[8]` |
