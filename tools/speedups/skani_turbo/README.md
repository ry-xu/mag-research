> Note: AI-generated code and documentation.

# skani_turbo

- **Category:** `~99% match` (`skani_turbo`) / exact-verify prefilter (`skani_csr`)
- **Target:** Fast repeated GTDB species lookup without reloading stock skani's ~47 GB marker index on each invocation.
- **Files:**
  - `skani_turbo.cpp`: builds and queries a 224 MB mmap CSR marker index (`F=16`) with a C++20 seed-chain ANI verifier.
  - `skani_csr.cpp`: CSR candidate pre-filter passing top candidates to stock `skani` for 0.00% ANI difference (~13–16× CPU-s).
- **Verified pure-CPU speedup (`skani_turbo`):** ~25.7× CPU-s (~114× wall) at 8 threads on 200 query MAGs against GTDB R232 (2.46 vs 63.3 CPU-s; 0.43 vs 48.9 s wall). Rebuilding the CSR index takes ~1.1 s wall / ~3.0 CPU-s once.
- **Agreement & caveats:**
  - 182/182 identical top-1 GTDB accessions (0 FP, 0 FN) on the 200-query panel; ANI MAE 0.198 percentage points (max 1.26 pt) due to its own seed-chain formula.
  - On held-out `nondev_ncbi20_s2`: 54/54 (100%) exact top-1 on MAGs ≥100 kb (ANI MAE 0.12–0.18 pt); misses 3 tiny plasmid shards (<40 kb) with fewer than 2 `F=16` markers.

## Build

Requires a POSIX C++20 compiler with pthreads:

```sh
make
```

## License

Independent C++20 index and verifier compatible with **skani** (upstream MIT), not affiliated with the upstream authors. MIT-licensed.
