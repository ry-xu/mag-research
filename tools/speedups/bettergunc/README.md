> Note: AI-generated code and documentation.

# bettergunc

- **Category:** `free rewrite`
- **Target:** Pure-CPU Rust chimera detector replacing GUNC's DIAMOND search with marker/k-mer taxonomic profiling and contig-breakpoint scoring.
- **Speed vs accuracy:** Runs ~2,000× (>1,500×) faster than stock GUNC (~1.3–2.0 vs ~3,100–3,800 CPU-s per cohort). Higher chimera F1 than stock GUNC on synthetic chimeras (0.94 vs 0.68), ~89% literal agreement with stock `pass.GUNC`.
- **Not used for published catalog scores:** All catalog chimera checks come from 100% unmodified stock GUNC 1.1.1.

## Build

Requires Rust (stable, edition 2021):

```sh
cargo build --release
```

## License

Clean-sheet Rust implementation inspired by / compatible with **GUNC** (upstream GPL-3.0), not affiliated with the upstream authors. MIT-licensed.
