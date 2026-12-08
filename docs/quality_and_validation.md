> Note: AI-generated technical report (not line-edited by a human).

# Quality Control, Species Definitions, and Catalog Validation

Quality-control coverage, 5-reference deduplication waterfall, GlobDB R232 comparison, and non-prokaryotic caveats across all **61,896 public metagenomes**.

## 1. Quality Tiers and Official QC Coverage

| Tier | Definition |
|---|---|
| **MQ** (medium quality) | Official CheckM2 1.1.0 completeness ≥ 50% and contamination ≤ 10%, **and** official GUNC 1.1.1 pass |
| **Strict (QS > 50)** | Completeness − 5 × contamination > 50 (GTDB / GlobDB quality bar), **and** official GUNC 1.1.1 pass |
| **HQ** (high quality) | Completeness ≥ 90% and contamination < 5%, **and** official GUNC 1.1.1 pass. Does **not** require assembled 5S/16S/23S rRNA or tRNA operons (CheckM2 HQ, not full MIMAG HQ). |

**Official QC coverage on the final prokaryotic catalog:**
- **CheckM2 1.1.0:** 100% of cataloged prokaryotic genomes (Pyrodigal gene calls supplied across genetic codes 11, 4, 25, and 15 so recoded lineages are not under-called). Experimental accelerators (`bettercheck`, `checkm2_cascade99`) were never used for catalog scores.
- **GUNC 1.1.1:** Inline during Phases 1–2 (`254,900` passing member reps) and completed via offline cloud backfill for Phase 3 (`60,780` passing member reps, `4,940` GUNC-fail reps dropped). Removing one cardless orphan in the 70-member legacy-anomaly cleanup leaves **100.0% official GUNC 1.1.1 pass** on all surviving prokaryotic species. Experimental accelerators (`bettergunc`, `gunc_cascade99`) were never used for catalog scores.

## 2. Campaign and 5-Way Sequence Deduplication Waterfall

Prokaryotic species counts below are globally canonicalized by all-vs-all `skani` clustering (95% ANI / 20% AF connected components; resolving 4,692 early MQ and 2,362 HQ duplicates from an early `skani` batching bug, and promoting the highest-quality representative per cluster) and screened against **five public reference collections**:
1. **GTDB R232** (199,923 species)
2. **SPIRE v1**
3. **China GWH**
4. **GlobDB R232** (346,233 species across 26 catalogs)
5. **430,670 public MAGs released after September 2025** (335,444 post-Sep-2025 GenBank MAGs + 95,226 Microflora Danica MAGs; 430,670 of 430,672 sketched, 15/15 positive controls at 100.00% ANI)

| Stage | Species Count (`MQ / Strict QS>50 / HQ`) | Notes |
|---|---:|---|
| 0. Raw campaign output (61,896 metagenomes, ~560–586 Tbp) | 6,605,244 candidate bins → 887,150 CheckM2 MQ | 321,893 already-known bins pre-stripped before CheckM2; 320,621 committed prokaryotic reps |
| 1. Canonical 95% ANI species (pre-GUNC backfill) | 289,360 / 224,144 / 129,426 | 276,561 Bacteria + 12,799 Archaea |
| 2. After 70-member legacy-anomaly strip | 289,309 / 224,114 / 129,412 | Removed 69 legacy non-prok labels, 2 dual-kingdom overlaps, 1 cardless orphan |
| 3. **After 100% official GUNC 1.1.1 filter** | **285,147 / 219,923 / 127,796** | 4,940 GUNC-fail member reps / 4,168 components removed (272,567 Bac + 12,580 Arc) |
| 4a. **Headline 5-way sequence-deduplicated novel species (95% ANI / 25% AF, screened against all 5 refs)** | **235,511 / 177,774 / 100,925** *(~236k / ~178k / ~101k)* | 225,219 Bac + 10,292 Arc MQ; 97,886 Bac + 3,039 Arc HQ |
| 4b. **Not known in any of the 5 refs (95/25, incl. 8,302 post-freeze-unscreened tail components)** | **242,547 / 184,785 / 104,620** *(~243k / ~185k / ~105k)* | Upper bound before tail screening; at GlobDB's 96% ANI / 50% AF rule: **240,462 / 181,479 / 103,537** (screened) to **247,547 / 188,539 / 107,258** |
| 5a. **Conservative study-level author-MAG exclusion (all surviving species, pre-5-ref subtraction)** | **237,671 / 183,500 / 106,611** | Drops every run (4,354 runs; 53,756 member reps) from **1,378 SRA studies** where authors published or registered MIMAG BioSample MAGs anywhere |
| 5b. **Conservative study-blocked 5-way novel floor (95% ANI / 25% AF)** | **204,143 / 154,963 / 88,713** *(~204k / ~155k / ~89k)* | Measured floor screened across all 5 refs (195,494 Bac + 8,649 Arc MQ; 86,036 Bac + 2,677 Arc HQ) |
| 5c. **Conservative study-blocked bootstrap best estimate (95/25 · 96/50)** | **210,527 / 161,328 / 92,044** (95/25)<br>**214,926 / 164,711 / 94,436** (96/50) | 1,000-rep study-cluster bootstrap over the 6,846 post-freeze-unscreened tail species + 323 late MIMAG-unchecked runs (95% CI ±0.1–0.2%; see [`taxonomy.md`](taxonomy.md)) |

### Per-Reference Overlap Breakdown (Author-MAG-Clean Pool of 237,671 MQ / 183,500 Strict / 106,611 HQ)

| Reference Collection | Known at 95% ANI / 25% AF (`MQ / Strict / HQ`) | Known at 96% ANI / 50% AF (`MQ / Strict / HQ`) | Notes |
|---|---:|---:|---|
| GTDB R232 | 0 / 0 / 0 | 0 / 0 / 0 | Screened inline at commit (0/4,490 spot-check leaks) |
| SPIRE v1 | 0 / 0 / 0 | 0 / 0 / 0 | Screened inline at commit (0/3,997 spot-check leaks) |
| China GWH | 381 / 284 / 169 | 216 / 153 / 97 | Exclusive: 91 / 84 / 54 (95/25) |
| GlobDB R232 | 16,614 / 13,493 / 8,230 | 15,131 / 12,472 / 7,648 | Exclusive: 13,433 / 10,824 / 6,549 (95/25) |
| Post-Sep-2025 public MAGs (430,670) | 13,032 / 10,716 / 7,643 | 9,550 / 7,962 / 5,564 | Exclusive: 9,854 / 8,059 / 5,980 (95/25); Microflora Danica overlap 0.27% |
| **Union of all 5 references** | **26,682 / 21,715 / 14,301** | **22,367 / 18,415 / 11,963** | Plus 6,846 / 6,822 / 3,597 unscreened in post-freeze tail |

## 3. Quality Comparison Against GlobDB R232

**GlobDB R232** pools 346,233 species (QS ≥ 50, 96% ANI / 50% AF) across 26 catalogs, including **146,310 non-GTDB MAG species** (**60,352 HQ**). Under our 5-way sequence-deduplicated counts (~101k–104k HQ; or ~89k–94k HQ under full 1,378-study exclusion), this catalog adds **1.5–1.7×** as many HQ prokaryotic MAG species as all 25 non-GTDB catalogs in GlobDB combined.

Scored with CheckM2 on both sides (strict QS > 50 snapshot):

| Metric | This Catalog (QS > 50) | GlobDB R232 (all 26 catalogs) | GlobDB R232 (non-GTDB MAGs) |
|---|---:|---:|---:|
| HQ share (≥90% complete, <5% contaminated) | **57.5%** | 53.4% | 41.2% |
| Median completeness | **94.4%** | 92.1% | 87.9% |
| Median contamination | 2.21% | **1.02%** | 1.14% |
| Share with contamination ≥ 5% | 14.4% | **5.0%** | 5.2% |
| Median contig N50 | 15.5 kb | **30.2 kb** | 18.5 kb |

This catalog has higher median completeness and HQ share, while GlobDB has lower median contamination and longer contig N50 — reflecting our retention of `<1 kb` graph unitigs ([`benchmarks.md`](benchmarks.md)). GlobDB does not enforce a catalog-wide GUNC screen (among 8 source catalogs audited, only SPIRE documents GUNC filtering), whereas 100% of our prokaryotic counts require GUNC 1.1.1 pass.

## 4. Giant Viruses and Microbial Eukaryotes (Caveats)

- **Giant viruses (*Nucleocytoviricota*):** **7,600** species (2,488 HQ; sensitivity across ANI 94–96% × AF 20–50% × 5 clustering algorithms: **7,533–7,625**). Screened with ≥3/5 core NCLDV hallmarks, ≥5 GVOGs, Tiara + Barrnap host-contig stripping, and CheckV 1.5 (≥100 kbp cleaned length).
- **Microbial eukaryotes:** **997** species (179 HQ; sensitivity grid: **986–1,010**). Screened with Tiara domain classification, `compleasm` (`eukaryota_odb12`), and a two-stage animal/plant host-DNA veto.

Caveats:
1. **External deduplication:** Both counts are internally deduplicated at 95% ANI / 20% AF (and screened at commit time against our initial viral/EukProt/RefSeq reference sets), **not** exhaustively deduplicated against specialized catalogs such as GVMAG/GOEV (giant viruses) or TOPAZ/SMAGs (marine eukaryotes).
2. **CheckV calibration:** CheckV is phage-calibrated, so completeness and contamination numbers on giant viruses are approximate (3,642 viral cards carry a placeholder 10.0 contamination value). Follow-up screens additionally required ≥4 NCLDV hallmarks, ≤2 bacterial ribosomal proteins, high contiguity, and hallmark contig co-localization, authenticating 5,089 of 5,308 HQ/mega giant viruses and flagging ciliate/bacterial mis-bins for cleanup before deposit.
3. **`skani` calibration:** `skani` is tuned for prokaryotes, so viral and eukaryotic ANI clustering is approximate.

## 5. Human-Sample Exclusion and SRA Provenance

- **No human metagenomes:** Human clinical cohorts, lab mice, livestock, and food microbiomes were excluded during archive filtering, and an NCBI SRA STAT k-mer filter dropped any run with ≥15% human reads or ≥50% animal + land-plant reads ([`search_methodology.md`](search_methodology.md)).
- **Source attribution:** Every MAG retains its source **SRA Run (`SRR`/`ERR`/`DRR`), BioSample, and BioProject** accession crediting the original sampling and sequencing teams ([`catalog_access.md`](catalog_access.md)).
- **Anti-scooping floor:** Excluding all runs from 1,378 SRA studies where authors published MAGs or registered MIMAG BioSamples leaves **204,143 MQ / 154,963 strict / 88,713 HQ** 5-reference-novel species.
