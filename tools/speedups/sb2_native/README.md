> Note: AI-generated code and documentation.

# sb2_native

- **Category:** `~99% match` (C++20 algorithmic reimplementation of SemiBin2, not a bit-exact port)
- **Target:** SemiBin2 (`--environment global` and `--self-supervised`), without Python/PyTorch/igraph overhead.
- **Files:**
  - `sb2_native.cpp`: reads contigs + BAM files via `htslib`
  - `sb2_native_depth.cpp`: adds `--depth <jgi.tsv>` support to pair zero-BAM with `fastcov3`
- **Verified pure-CPU speedup:** ~21.9× CPU-s (~41.5× wall) at 8 threads on `mbarc26` (`--environment global`) vs stock SemiBin2 (4.70 vs 103.13 CPU-s).
- **Agreement & caveats:**
  - On `mbarc26`: identical `score.py` classes (MQ 11/11, HQ 9/9, 95/2 6/6, 99/1 1/1; GE 11.529 vs 11.584; ARI 0.977). On held-out `nondev_ncbi20_s2`: 99.2% of stock GE.
  - Replaces Prodigal + hmmsearch with a 6-frame ORF finder and marker profile prefilter, uses in-batch all-pairs contrastive training, and uses native parallel community detection.
  - Uses Apple Accelerate CPU BLAS (`BLAS_THREADING_SINGLE_THREADED` inside OpenMP) on macOS; requires exported weights/markers from SemiBin2's `global_model.pt` and `marker.hmm` (not redistributed here).

## Build

Requires a C++20 compiler with OpenMP, `htslib`, `zlib`, and Accelerate (or BLAS on Linux):

```sh
make
```

## License

Independent C++20 reimplementation compatible with **SemiBin2** (upstream MIT), not affiliated with the upstream authors. MIT-licensed.
