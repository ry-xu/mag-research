> Note: AI-generated technical report (not line-edited by a human).

# Catalog Data Access & Attribution

Because the full genome catalog (~236k MQ / ~178k–185k strict / ~101k–104k HQ 5-reference-novel prokaryotic species, plus 7,600 giant viruses and 997 microbial eukaryotes) is ~220 GB compressed, genome FASTAs are not stored in this Git repository.

## Release Plan

The full genome catalog is being packaged for **Hugging Face Datasets** and will be linked here within the next week:

1. **Genome FASTA archives (compressed `.tar.gz` shards by kingdom & quality tier):**
   - Prokaryotic species representatives (HQ and remaining MQ tiers, 100% CheckM2 1.1.0 + GUNC 1.1.1 verified)
   - Giant virus species representatives (7,600 internally 95%-ANI-deduplicated species)
   - Microbial eukaryote species representatives (997 internally 95%-ANI-deduplicated species)
2. **Master metadata tables (Parquet):**
   - Per-species canonical representative ID, quality scores (CheckM2 1.1.0 completeness, contamination, genetic code; GUNC 1.1.1 CSS, RRS, pass status; CheckV / `compleasm` metrics for viruses/eukaryotes), contig count, genome length, GC%, N50
   - 5-reference novelty flags (GTDB R232, SPIRE v1, China GWH, GlobDB R232, post-September-2025 public MAGs) at 95/25 and 96/50 cutoffs
   - Study-level author-MAG exclusion flag (marking the 1,378-study-blocked clean subset of 204,143 MQ / 154,963 strict / 88,713 HQ species)
   - GTDB-Tk R232 taxonomy placements where available
3. **SRA / INSDC provenance and attribution:**
   - Every genome record carries its source SRA Run (`SRR`/`ERR`/`DRR`), BioSample (`SAMN`/`SAMEA`/`SAMD`), BioProject (`PRJNA`/`PRJEB`/`PRJDB`), sampling biome, and geographic metadata.
   - These MAGs were assembled from public reads collected and deposited by field microbiologists and sequencing consortia via INSDC (NCBI SRA / ENA / DDBJ). Downstream work using specific genomes should cite the originating BioProject(s) alongside this repository.
   - No human clinical metagenomes were targeted or included.

## Status

- **Download link:** Packaging ~220 GB of compressed FASTA shards and Parquet metadata for Hugging Face Datasets; link will be posted here once uploaded.
