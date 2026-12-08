# mag-research

Code, pure-CPU speedups, benchmarks, and technical reports from a 61,896-metagenome genome-discovery run.

> Note: Code and technical reports (`docs/`) in this repository were written by AI agents, steered by Ryan Xu.

## Technical Reports ([`docs/`](docs/))

| Report | Contents |
|---|---|
| [`docs/speedups.md`](docs/speedups.md) | Matched-thread pure-CPU speedups across 11 tools and end-to-end pipelines |
| [`docs/pipeline.md`](docs/pipeline.md) | Multi-k graph assembler (`bm-graph`), unitig embeddings, one-phase solver, and cloud worker setup |
| [`docs/ablations.md`](docs/ablations.md) | 3-seed leave-one-out ablation study on the frozen solver |
| [`docs/benchmarks.md`](docs/benchmarks.md) | Out-of-sample, wild, and in-sample benchmarks vs MEGAHIT + MetaBAT2/SemiBin2/VAMB/DAS Tool and failure forensics |
| [`docs/quality_and_validation.md`](docs/quality_and_validation.md) | 100% CheckM2 1.1.0 + 100% GUNC 1.1.1 waterfall, 5-reference deduplication (~236k MQ / ~178k–185k strict / ~101k–104k HQ; study-blocked floor ~204k / ~155k / ~89k), GlobDB comparison, and giant-virus/eukaryote caveats |
| [`docs/taxonomy.md`](docs/taxonomy.md) | GTDB-Tk R232 placements, phylogenetic bootstraps (1–2 candidate bacterial phyla, 4–6 candidate classes), and clustering sensitivity |
| [`docs/search_methodology.md`](docs/search_methodology.md) | Archive filtering, hourly bandit queue reranking, Sandpiper findings, and niche yields across 61,896 runs |
| [`docs/catalog_access.md`](docs/catalog_access.md) | Catalog FASTA/metadata release plan and SRA/INSDC provenance attribution |

## Repository Layout

| Path | Description | Language |
|---|---|---|
| `crates/bm-graph` | Multi-k de Bruijn assembler with in-graph read-touch mapping (replaces MEGAHIT + minimap2/samtools) | Rust (+ optional Apple Metal) |
| `crates/bm-onephase` | One-phase binning solver core (shared library called by `python/opus_onephase`) | Rust |
| `python/opus_onephase` | One-phase solver driver: graph loading, features, solve, readout, and bin output | Python |
| `crates/bm-uemb` | Pure-CPU per-unitig embeddings | Rust |
| `crates/bm-scg-m4` | Single-copy marker HMM scanner used by the solver | Rust |
| `crates/bm-qc` | Fast C++20 pre-filter selecting candidate bins for official CheckM2 | C++20 |
| `crates/bm-sketch` | FracMinHash sketcher | Rust |
| [`tools/speedups/`](tools/speedups/) | 11 pure-CPU speedups (`megahit_exact`, `megahit_99`, `hyper_multik`, `fastcov3`, `metabat2_fast`, `sb2_native`, `skani_turbo`, `checkm2_cascade99`, `gunc_cascade99`, `bettercheck`, `bettergunc`) | C++20, Rust, Python |
| `bench/score.py` | Frozen truth-based benchmark scorer (SHA-256 prefix `00b6c239`) | Python |
| `data/` | Campaign tables (`era_summary.csv`, `niche_hotspots_verified.csv`, `counterfactual_model.json`) | CSV, JSON |

## Quick Start

### Requirements

- Rust (stable, edition 2021; no crates.io dependencies)
- C++20 compiler with `zlib`, `libdeflate` (`libdeflate-dev` on Debian/Ubuntu, Homebrew `libdeflate` on macOS), and OpenMP (for some speedups)
- Python 3.10+ (tested on 3.12) with `numpy`, `scipy`, `pandas`, `numba`

### Build

```sh
# Rust crates
for c in crates/bm-graph crates/bm-onephase crates/bm-uemb crates/bm-scg-m4 crates/bm-sketch; do
  cargo build --release --manifest-path "$c/Cargo.toml"
done

# C++ candidate pre-filter
make -C crates/bm-qc

# Python solver dependencies
uv venv && uv pip install numpy scipy pandas numba
```

On macOS, `bm-graph` uses Apple Metal by default; pass `--cpu` for pure-CPU execution. Build instructions for each tool in `tools/speedups/` are in its folder README.

### Run the One-Phase Solver

Run `bm-graph` to emit an assembly graph directory, then run the solver:

```sh
export BM_ONEPHASE_LIB=$PWD/crates/bm-onephase/target/release/libbm_onephase.dylib   # .so on Linux
export BM_BM_SCG_M4=$PWD/crates/bm-scg-m4/target/release/bm-scg
export BM_SCG_PFAM_HMM=/path/to/pfam_markers.hmm.gz
export BM_SCG_TIGR_HMM=/path/to/tigr_markers.hmm.gz
PYTHONPATH=python python -m opus_onephase.run --tier /abs/path/to/bm-graph-output --out out/ --no-uemb
```

See [`python/opus_onephase/README.md`](python/opus_onephase/README.md) for full CLI options and unit tests that run without external data.

## Configuration & External Tools

Machine-specific paths are configured via environment variables (`BM_DATA_DIR`, `BM_SCRATCH_DIR`, `BM_DB_DIR`, `BM_ARCHIVE_DIR`, `SKANI_BIN`, `ZSTD_BIN`, `GUNC_DB`, `CHECKM2DB`, etc.; see per-directory READMEs).

External tools and reference databases (skani 0.4.0, CheckM2 1.1.0, GUNC 1.1.1, DIAMOND, Pyrodigal, sra-tools, minimap2, GTDB R232, GlobDB R232, CheckM2/GUNC DBs, `bm-qc`/`bettercheck` model weights) are not redistributed here. All published catalog scores were computed with **100% unmodified official CheckM2 1.1.0 and GUNC 1.1.1**.

## Data Attribution

Every MAG in the catalog retains its source INSDC/SRA provenance (Run, BioSample, and BioProject accessions) crediting the original sampling and sequencing teams. No human clinical metagenomes were targeted. See [`docs/catalog_access.md`](docs/catalog_access.md).

## License

Original code is MIT-licensed ([`LICENSE`](LICENSE)). Patches and wrappers derived from GPL-3.0 tools (`tools/speedups/megahit_exact/`, `tools/speedups/checkm2_cascade99/`, `tools/speedups/gunc_cascade99/`) are distributed under **GPL-3.0**, and `tools/speedups/metabat2_fast/` remains under **BSD-3-Clause-LBNL**. See [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
