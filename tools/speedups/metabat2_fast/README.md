> Note: AI-generated code and documentation.

# metabat2_fast

- **Category:** `~99% match`
- **Target:** MetaBAT2 (`metabat2.cpp`, `metabat2.h`, `CMakeLists.txt`) + `jgi_depth_fast.cpp` (parallel BAM depth summarizer)
- **Verified pure-CPU speedup:** ~14.7× CPU-s (~7.1× wall) at 8 threads on `mbarc26` vs stock MetaBAT2 (0.23 vs 3.38 CPU-s). `jgi_depth_fast` parallelizes BAM summarization (~1.0–1.75× CPU-s, ~3–10× wall).
- **Agreement:** ARI 0.9973 vs stock MetaBAT2 on `mbarc26` with identical `score.py` classes (MQ 11/11, HQ 6/6, 95/2 1/1, GE 10.706 vs 10.707). On held-out `nondev_ncbi20_s2`, truth recovery matches or slightly exceeds stock.

## Apply and build

Apply `metabat2_fast.patch` to an upstream MetaBAT2 checkout (or drop in `metabat2.cpp`, `metabat2.h`, and `CMakeLists.txt` under `src/`) and build with CMake. The Accelerate BLAS path enforces single-threaded BLAS inside OpenMP threads on macOS; swap to OpenBLAS on Linux if needed.

## License

Derived from **MetaBAT2** (LBNL BSD-3-Clause; see [`LICENSE.metabat`](LICENSE.metabat)); independent optimization, not affiliated with the upstream authors. Modified files remain under BSD-3-Clause-LBNL.
