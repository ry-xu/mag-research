# bm-graph

Multi-k de Bruijn graph metagenome assembler with built-in read mapping. It writes the lossless unitig graph,
per-unitig depth profiles and read-pair links that the one-phase solver (`python/opus_onephase`) bins, so no
separate read mapper or BAM files are needed.

Pure Rust, no crates.io dependencies. It links static `libdeflate` (Homebrew `libdeflate` on macOS,
`libdeflate-dev` on Debian/Ubuntu). On macOS it also builds an Apple Metal k-mer counter (`gpu/`) and uses the GPU
by default; pass `--cpu` for CPU-only runs and for any CPU benchmark.

```sh
cargo build --release
target/release/bm-graph --out OUT_DIR --threads 16 --pairs "s1_R1.fq.gz,s1_R2.fq.gz;s2_R1.fq.gz,s2_R2.fq.gz" [--cpu]
```

Main options:
- inputs: `--pairs` (`R1,R2` pairs separated by `;`), `--interleaved FILE[;FILE...]` (`-` reads stdin, used by the
  streaming ingress), `--pairs-fasta`, `--interleaved-fasta`, `--reads-dir`;
- `--klist` (default `21,31,49,73,95,119`), `--threads`, `--max-bases` (read cap), `--max-ram-gb`;
- `--no-*` switches turn off individual stages (error correction, polishing, scaffolding, deduplication and so on).

`cargo test --release` runs the unit tests (61 `#[test]` functions). `verify_m0_gates.py` is a development check
for the built-in mapper.
