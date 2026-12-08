> Note: AI-generated code and documentation.

# fastcov3

- **Category:** `~99% match` (k-mer sampling, not read alignment)
- **Target:** Replaces `minimap2 | samtools sort` + `jgi_summarize_bam_contig_depths` for contig depth tables.
- **Verified pure-CPU speedup:** ~16.1× CPU-s (~30.7× wall) at 8 threads on `tiny_4s` vs `minimap2 -t 6 | samtools sort -@ 1` + `jgi_summarize_bam_contig_depths`.
- **Agreement & caveats:**
  - Mean depth vs stock BAM depths: `r = 0.9982` (`ρ = 0.996`) for contigs ≥2.5 kb, `r = 0.9960` for contigs ≥1 kb (median relative error 1.75% / 3.5%).
  - **Variance caveat:** Per-sample depth variance correlates less tightly (`r = 0.48–0.93`) due to FracMinHash k-mer sampling.
  - Downstream MetaBAT2 and `sb2_native_depth` recovery stays within 99.2%–102.4% of stock genome-equivalent recovery.

## Build

Requires a C++20 compiler with pthreads and `libdeflate`:

```sh
make
```

## License

Clean-sheet C++20 implementation emitting MetaBAT2 / JGI depth TSV format, not affiliated with upstream minimap2, samtools, or MetaBAT2 authors. MIT-licensed.
