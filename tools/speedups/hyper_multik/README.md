> Note: AI-generated code and documentation.

# hyper_multik

- **Category:** `free rewrite`
- **Target:** MEGAHIT-inspired standalone multi-k assembler (C++20 + OpenMP + libdeflate)
- **Verified pure-CPU speedup:** ~12.3× CPU-s at 8 threads on `tiny_4s` (~13.6× CPU-s on held-out `nondev_ncbi20_s2`).
- **Agreement & caveats:**
  - Recovers 99.4% of stock MEGAHIT's genome fraction on held-out `nondev_ncbi20_s2` (0.911 vs 0.917, 16/16 ≥90% genomes).
  - **Shorter contigs:** N50 is 25–37% lower than stock MEGAHIT (30.3 vs 40.5 kb held-out; 15.8 vs 25.2 kb on `tiny_4s`).
  - Non-deterministic run to run; peak RSS ~7.7 GB vs ~1 GB for stock MEGAHIT. Use `megahit_exact` when strict MEGAHIT parity or higher N50 is needed.

## Build

Requires a C++20 compiler with OpenMP and `libdeflate`:

```sh
make
```

## License

Clean-sheet C++20 implementation inspired by MEGAHIT, not affiliated with the upstream authors. MIT-licensed.
