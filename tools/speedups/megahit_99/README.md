> Note: AI-generated code and documentation.

# megahit_99

- **Category:** `~99% match`
- **Target:** MEGAHIT v1.2.9 (clean-sheet C++20 + OpenMP + `libdeflate` multi-k metagenome assembler)
- **Verified pure-CPU speedup (matched 8 threads):** **6.6×** geomean CPU-s (**6.0–7.3×** CPU-s, **6.4–14.5×** wall) over stock MEGAHIT v1.2.9 across `mbarc26` (6.65×), `tiny_4s` (7.26×), and held-out `nondev_ncbi20_s2` (5.99×).
- **Agreement & determinism:**
  - **Genome fraction:** within ±0.65% of stock MEGAHIT across all three tiers (`-0.65%` `mbarc26`, `-0.56%` `tiny_4s`, `+0.24%` held-out `nondev_ncbi20_s2`).
  - **Contig N50:** within `-7.8%` to `+8.8%` of stock across all tiers (`≥1 kb` N50 on held-out `nondev_ncbi20_s2`: 43,785 vs 43,837 bp, `-0.1%`, fixing `hyper_multik`'s 25–37% N50 drop).
  - **Downstream binning (`score.py`, unmodified stock binners):** SemiBin2 GE 98.9–100.4% of stock (exact MQ on all 3 tiers); MetaBAT2 GE 99.5–103.9% of stock.
  - **Bit-deterministic at 8 threads:** identical FASTA SHA-256 across repeated `-t 8` runs on all three tiers.
- **Caveats:**
  - **Higher peak RAM:** 9.1–11.9 GB RSS vs 0.9–1.2 GB for stock MEGAHIT (in-memory graph, zero disk spill). Use `megahit_exact` (~2.5 GB) when bit-identical MEGAHIT output or low memory is required.
  - **Not bit-identical:** individual contig breakpoints differ from stock MEGAHIT. On `tiny_4s` + MetaBAT2, two borderline genomes shift MQ from 17 to 15 while HQ (13/13), 95/2 (11/11), and GE (16.77 vs 16.85, 99.5%) stay matched; on held-out `nondev_ncbi20_s2` + MetaBAT2, GE is +3.9% above stock (16.71 vs 16.08).

## Benchmarks (8 Threads, Pure CPU)

| Dataset | Stock CPU-s (wall) | `megahit_99` CPU-s (wall) | Speedup (CPU / wall) | GF (Δ%) | `≥1 kb` N50 (Δ%) | SemiBin2 GE % | MetaBAT2 GE % |
|---|---|---|---|---|---|---|---|
| `mbarc26` | 2,580.3s (387.3s) | 387.9s (60.7s) | **6.65×** / 6.38× | 0.7447 (-0.65%) | 23,815 (-7.2%) | 98.9% | 101.2% |
| `tiny_4s` | 2,713.3s (839.2s) | 373.8s (57.9s) | **7.26×** / 14.49× | 0.7736 (-0.56%) | 46,931 (+8.8%) | 99.9% | 99.5% |
| `nondev_ncbi20_s2` (held-out) | 2,708.4s (457.2s) | 451.8s (67.9s) | **5.99×** / 6.73× | 0.9617 (+0.24%) | 43,785 (-0.1%) | 100.4% | 103.9% |

## Build & Usage

Requires a C++20 compiler with OpenMP (`libomp` on macOS via Homebrew) and `libdeflate`:

```sh
make
OMP_NUM_THREADS=8 ./megahit_99 -1 S1_R1.fq.gz,S2_R1.fq.gz -2 S1_R2.fq.gz,S2_R2.fq.gz -o contigs.fa -t 8
```

## License

Clean-sheet C++20 implementation inspired by MEGAHIT, not affiliated with the upstream authors. MIT-licensed.
