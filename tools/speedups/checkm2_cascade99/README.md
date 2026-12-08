> Note: AI-generated code and documentation.

# checkm2_cascade99

- **Category:** `~99% match`
- **Target:** Two-stage confidence-escalating wrapper combining `bettercheck` (Stage 1) and unmodified stock `CheckM2 1.1.0` (Stage 2).
- **Verified pure-CPU speedup:**
  - ~2.23× CPU-s (~2.04× wall) on raw bin mixes (~77% low-quality bins).
  - ~1.06–1.47× CPU-s on curated MAG panels (scales with the fraction of bins resolved without DIAMOND escalation).
- **Agreement:** 0/30 MIMAG flips on an independent 30-bin panel (max |Δcompleteness| 1.4, escalated bins identical to stock); 59/59 (100%) exact MIMAG match on held-out `nondev_ncbi20_s2`.
- **Not used for published catalog scores:** All catalog scores use 100% unmodified stock CheckM2 1.1.0.

## Configuration

Set paths via CLI flags or environment variables:
- `BETTERCHECK_BIN`: compiled `bettercheck` binary
- `BETTERCHECK_DATA_DIR`: `bettercheck` model/sketch data directory
- `CHECKM2_BIN`: stock `checkm2` executable
- `CHECKM2DB`: CheckM2 `uniref100.KO.1.dmnd`

## License

Independent wrapper compatible with **CheckM2 1.1.0** (GPL-3.0), not affiliated with the upstream authors. Distributed under **GPL-3.0** ([`LICENSE`](LICENSE)).
