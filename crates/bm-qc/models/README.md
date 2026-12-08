# bm-qc model files (not included)

`bm-qc` loads two files from this folder (`--model-dir`):
- `rrna_profile.bin` (rRNA profiles), which is always required;
- `fastmagqc_model.bin` (gradient-boosted quality model), which is required unless `--extract-only` is given.

Neither file is part of this release yet, so `bm-qc` builds but does not run from this tree alone. With
`rrna_profile.bin` present, `--extract-only` writes the feature table without the quality model.
