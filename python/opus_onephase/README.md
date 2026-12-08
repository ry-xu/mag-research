# `opus_onephase`

Joint genome reconstruction from a lossless `k = 119` unitig graph: every unitig receives a membership (one polymer, a shared pair, or copy-2 of one polymer), and a single free energy `F` (overdispersed NB2 depth flow, 136-D composition, Kirchhoff open-end support, single-copy-marker exclusion, and strain-fork allele exclusion) is minimized by a multilevel solver. Polymers are then read out as contigs and genome bins.

This directory contains the production solver (`engine.py`, `features.py`, `bucket_solver.py`, `readout.py`, `replicon_filter.py`, `run.py`, `graph.py`), with `_compat.py` replacing internal research-tree helpers. Data paths default to `BM_DATA_DIR` (`./data`) and `BM_SCRATCH_DIR` (`./scratch`).

## Run

```bash
PYTHONPATH=<checkout>/python python -m opus_onephase.run --tier <bm_graph_dir> --out <dir> [--seed 1234]
```

The marker scan requires `BM_BM_SCG_M4=<path to crates/bm-scg-m4 binary>`, `BM_SCG_PFAM_HMM`, and `BM_SCG_TIGR_HMM`. `BM_SCG_THREADS` (default `6`) sets scan threads.

Useful flags:
- `--uemb-path <file>`: pass precomputed unitig embeddings from `crates/bm-uemb` (or `--no-uemb` to disable)
- `--set key=value`: override any `engine.Params` field
- `--fresh-features`: rescan marker features
- `--save-state`: write `state.npz`

Outputs in `<dir>`:
- `kept_bins/*.fa` (including `ns1circNNNN.fa` closed circular replicons down to `circ_min_bp`, default `1.5 kb`)
- `unbinned_shards/*.fa` (parked polymers)
- `contigs.paths.tsv` and `parked.paths.tsv` (unitig paths for kept and parked contigs)
- `unified_manifest.json` (parameters, calibration, provenance, per-bin features)
- `readout_ledger.json` / `.npz` (truth-free mass accounting of every unitig's readout fate across length bands)

## Pipeline (`run.py`)

| Step | Module | Summary |
|---|---|---|
| Graph | `graph.py` | Loads GFA `S`/`L` lines, read-touch depth (`unitig_prof.tsv`), PE links (`unitig_links.tsv`), and bubbles; caches parsed NPZ keyed by input SHA-256 |
| Bridges | `overlaps.py` | Exact sub-k overlaps between dead ends scored by continuous log-odds (`sigma >= bridge_p_min`) |
| Features | `features.py` | TNF / GC composition and single-copy marker copies from `bm-scg` path-cover scan |
| Embedding | `metric.py` | Loads per-unitig embeddings from `crates/bm-uemb` |
| Solve | `engine.py`, `phase.py` | Multilevel fine/merge sweeps, `S >= 2` shared replication-gradient offsets, sister-strain forks, soup fission, completion, and final bridge V-cycle |
| Readout | `walks.py`, `alleles.py`, `replicon_filter.py`, `readout.py` | Copy-budgeted repeat-spanning walks (`join_policy=spanned`), read-path repeat gating, sister-strain allele separation, split rescue, `S = 1` strain peel, purity shield, replicon gate, and FASTA/manifest export |

## Key Solver Defaults

| Parameter(s) | Default | Role |
|---|---|---|
| `walk_xnode_full`, `walk_xnode_evidence` | `True`, `True` | Treat full-GFA X-nodes as repeats and refuse crossings contradicted by spanning read pairs |
| `circ_min_bp` | `1500` | Emit closed circular replicons below `min_bin_bp` as standalone `ns1circ*` bins (`0` restores 15 kb floor) |
| `diploid_mode`, `reduced_guard` | `True`, `True` | Detect 1:1 diploid haplotypes and protect compact reduced genomes (CPR/DPANN) |
| `gate_shatter_euk_exempt` | `"diploid"` | Exempt diploid eukaryote polymers from shattered-soup filtering |
| `s1_knn_seq_guard` | `True` | Refuse graph-disconnected `S = 1` merges when sequence evidence (`TNF + UEMB`) opposes 1-D depth coincidence |
| `weak_pe` | `False` | Opt-in low-depth dead-end read-pair links (raises MQ, lowers N50) |

The Rust backend (`crates/bm-onephase`, ABI 7) and Python solver produce byte-identical bins (`test_rust_parity`).

## Tests

```bash
cd python
python -m opus_onephase.test_engine
python -m opus_onephase.test_modules [--e2e]
python -m opus_onephase.test_overlaps
python -m opus_onephase.test_rust_parity   # requires built libbm_onephase
```
