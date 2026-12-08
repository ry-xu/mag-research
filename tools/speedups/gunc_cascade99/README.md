> Note: AI-generated code and documentation.

# gunc_cascade99

- **Category:** `~99% match`
- **Target:** Three-stage confidence-escalating wrapper combining `bettergunc` + TNF homogeneity checks (Stage 1), subsampled fast DIAMOND (Stage 2, `gunc_tier2_99.py`), and stock-equivalent DIAMOND scoring (Stage 3, `gunc_tier1_exact.py`).
- **Verified pure-CPU speedup:**
  - ~1.92× CPU-s on a 180-bin batch (~1.4× CPU-s per bin on an independent 30-bin panel).
  - On small single-sample batches (18–35 bins), scanning the 13.5 GB proGenomes2.1 DIAMOND DB twice limits CPU-s gain to ~1.05–1.15×.
- **Agreement & caveats:**
  - 0/30 `pass.GUNC` flips on the 30-bin panel (CSS max |Δ| 0.05, mean 0.003).
  - 57/59 (96.6%) on held-out `nondev_ncbi20_s2` (2 flips sitting on GUNC's discontinuous `contamination_portion = 0.02` cliff).
  - **Not used for published catalog scores:** All catalog scores use 100% unmodified stock GUNC 1.1.1.

## Configuration

Set paths via CLI flags or environment variables:
- `BETTERGUNC_BIN`, `BETTERGUNC_DB`: compiled `bettergunc` binary and index
- `GUNC_DB`: `gunc_db_progenomes2.1.dmnd`
- `GUNC_TAX_TSV`: `genome2taxonomy_pg2.1ref.tsv` from GUNC
- `DIAMOND_BIN`: `diamond` executable

## License

Independent implementation derived from / compatible with **GUNC 1.1.1** (GPL-3.0), not affiliated with the upstream authors. Distributed under **GPL-3.0** ([`LICENSE`](LICENSE)).
