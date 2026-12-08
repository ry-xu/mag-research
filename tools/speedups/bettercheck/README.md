> Note: AI-generated code and documentation.

# bettercheck

- **Category:** `free rewrite`
- **Target:** Pure-CPU C++20 quality estimator replacing Prodigal + DIAMOND + LightGBM with native ORF calling, KO sketching, and a compiled GBDT forest.
- **Speed vs accuracy:** Runs ~65× (30-bin panel) to 1,500× (bulk) faster than stock CheckM2, with lower sensitivity on divergent bacteria (completeness MAE vs truth 5.61 vs stock 2.16 on the 30-bin panel).
- **Not used for published catalog scores:** All catalog scores come from 100% unmodified stock CheckM2 1.1.0. Model weights and sketch data are not redistributed; see `select_target_kos.py` and `build_ko_sketch.cpp` to regenerate them from a local CheckM2 installation.

## Build

Requires a C++20 compiler with pthreads and `zlib`:

```sh
make
```

## License

Clean-sheet C++20 implementation compatible with **CheckM2** (upstream GPL-3.0) output format, not affiliated with the upstream authors. `select_target_kos.py` imports a local CheckM2 installation when regenerating feature metadata (GPL-3.0 compatibility applies if bundled with CheckM2).
