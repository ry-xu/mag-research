> Note: AI-generated code and documentation.

# Pure-CPU Software Speedups

Source code for all 11 pure-CPU speedups benchmarked in [`docs/speedups.md`](../../docs/speedups.md). All binaries run on CPU only (no GPU, Metal, MPS, CoreML, or CUDA).

Categories:
- **`bit-exact`:** matches stock output bit-for-bit at 1 thread (and within stock multi-thread noise).
- **`~99% match`:** keeps ~99% output or downstream recovery agreement while cutting overhead or pre-filtering ahead of stock tools.
- **`free rewrite`:** clean-sheet rewrites for fast iteration, with explicit accuracy/contig-length trade-offs.

| Directory | Target | Category | Verified Pure-CPU Speedup (CPU-s) | Key Caveat |
|---|---|---|---|---|
| [`megahit_exact`](megahit_exact/) | MEGAHIT v1.2.9 | `bit-exact` | ~2.7× | ~2.5× stock RAM; GPL-3.0 patch |
| [`megahit_99`](megahit_99/) | MEGAHIT v1.2.9 | `~99% match` | ~6.6× (6.0–7.3×, 8T) | 100% deterministic at 8T; GF ±0.65%, N50 ±9%; ~9–12 GB RAM |
| [`hyper_multik`](hyper_multik/) | Multi-k assembler | `free rewrite` | ~12.3× (8T) | 25–37% shorter N50 than MEGAHIT; non-deterministic |
| [`fastcov3`](fastcov3/) | Read mapping / depth | `~99% match` | ~16.1× (8T) | Mean depth `r=0.998` (≥2.5 kb); variance `r=0.48–0.93` |
| [`metabat2_fast`](metabat2_fast/) | MetaBAT2 (+ JGI depth) | `~99% match` | ~14.7× (8T) | BSD-3-Clause-LBNL modified source / patch |
| [`sb2_native`](sb2_native/) | SemiBin2 | `~99% match` | ~21.9× (8T, global) | Algorithmic C++20 reimplementation, not bit-exact |
| [`skani_turbo`](skani_turbo/) | skani GTDB lookup | `~99% match` | ~25.7× (~114× wall) | 224 MB CSR index; ANI MAE 0.20 pt; <40 kb plasmid floor |
| [`checkm2_cascade99`](checkm2_cascade99/) | CheckM2 1.1.0 | `~99% match` | ~1.1–2.2× | Scales with junk-bin share; NOT used for catalog scores |
| [`gunc_cascade99`](gunc_cascade99/) | GUNC 1.1.1 | `~99% match` | ~1.1–1.9× | Small batches scan 13.5 GB DB twice; NOT used for catalog scores |
| [`bettercheck`](bettercheck/) | CheckM2 replacement | `free rewrite` | ~65–1,500× | Lower sensitivity on divergent bacteria; NOT used for catalog scores |
| [`bettergunc`](bettergunc/) | GUNC replacement | `free rewrite` | ~2,000× | ~89% literal stock GUNC agreement; NOT used for catalog scores |

All published catalog scores use **100% unmodified stock CheckM2 1.1.0 and stock GUNC 1.1.1**.
