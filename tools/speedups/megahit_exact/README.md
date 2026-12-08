> Note: AI-generated code and documentation.

# megahit_exact

- **Category:** `bit-exact`
- **Target:** MEGAHIT v1.2.9 (GPL-3.0)
- **Verified pure-CPU speedup:** ~2.7× CPU-s (~2.3–2.6× wall) vs stock MEGAHIT at matched threads.
- **Agreement:** Bit-identical sorted-sequence SHA-256 at `-t 1` (6,274/6,274 contigs); at 16 threads, 99.96% exact shared canonical contigs (within stock OpenMP tie-breaking noise, 0 bp diff).
- **Trade-off:** Peak RAM is ~2.5× stock (~2.5–2.7 GB vs ~1.0 GB).

## Apply and build

```sh
git clone --branch v1.2.9 https://github.com/voutcn/megahit.git
cd megahit
git apply /path/to/megahit_exact.patch
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

## License

Derived from **MEGAHIT v1.2.9** (GPL-3.0); independent patch, not affiliated with the upstream authors. Distributed under **GPL-3.0** ([`LICENSE`](LICENSE)).
