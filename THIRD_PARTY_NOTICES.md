# Third-Party Notices & Upstream Attribution

All modified patches, wrappers, and reimplementations in this repository are **independent implementations and are not affiliated with or endorsed by the upstream authors** of MEGAHIT, MetaBAT2, SemiBin2, CheckM2, GUNC, skani, or NumPy.

## NumPy (BSD-3-Clause)

`crates/bm-onephase/src/solver.rs` contains Rust ports of two NumPy routines so that the Rust solver reproduces NumPy's results bit-for-bit: the pairwise summation order of `ndarray.sum` (`numpy/_core/src/umath/loops_utils.h.src`) and the float32 introselect used by `np.argpartition` (`numpy/_core/src/npysort/selection.cpp`).

```
Copyright (c) 2005-2025, NumPy Developers.
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are
met:

    * Redistributions of source code must retain the above copyright
       notice, this list of conditions and the following disclaimer.

    * Redistributions in binary form must reproduce the above
       copyright notice, this list of conditions and the following
       disclaimer in the documentation and/or other materials provided
       with the distribution.

    * Neither the name of the NumPy Developers nor the names of any
       contributors may be used to endorse or promote products derived
       from this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
"AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
(INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

## CheckM2 (GPL-3.0)

- `tools/speedups/checkm2_cascade99/`: cascade wrapper compatible with CheckM2 1.1.0 (GPL-3.0) — independent implementation, not affiliated with the upstream authors. Distributed under **GPL-3.0** (`tools/speedups/checkm2_cascade99/LICENSE`).
- `tools/speedups/bettercheck/`: clean-sheet C++20 implementation compatible with CheckM2 output format (not affiliated with upstream authors). Note that `select_target_kos.py` imports a local CheckM2 installation when regenerating static feature metadata.

## GUNC (GPL-3.0)

- `tools/speedups/gunc_cascade99/`: cascade wrapper and scoring helpers derived from / compatible with GUNC 1.1.1 (GPL-3.0) — independent implementation, not affiliated with the upstream authors. Distributed under **GPL-3.0** (`tools/speedups/gunc_cascade99/LICENSE`).
- `tools/speedups/bettergunc/`: clean-sheet Rust chimera detector inspired by GUNC (not affiliated with upstream authors).

## MEGAHIT (GPL-3.0)

- `tools/speedups/megahit_exact/`: patch derived from MEGAHIT v1.2.9 (GPL-3.0) — independent patch, not affiliated with the upstream MEGAHIT authors. Distributed under **GPL-3.0** (`tools/speedups/megahit_exact/LICENSE`).
- `tools/speedups/hyper_multik/`: clean-sheet C++20 multi-k assembler inspired by MEGAHIT (not affiliated with upstream authors).

## MetaBAT2 (BSD-3-Clause-LBNL)

- `tools/speedups/metabat2_fast/`: patch and modified copies of MetaBAT2 source files (`metabat2.cpp`, `metabat2.h`, `CMakeLists.txt`) — derived from MetaBAT2 (Copyright (c) 2014, The Regents of the University of California, through Lawrence Berkeley National Laboratory), independent optimization, not affiliated with the upstream authors. Distributed under the upstream BSD-3-Clause-LBNL license (`tools/speedups/metabat2_fast/LICENSE.metabat`).

## SemiBin2 (MIT) and skani (MIT)

- `tools/speedups/sb2_native/`: independent C++20 algorithmic reimplementation compatible with SemiBin2 (upstream MIT), not affiliated with the upstream SemiBin2 authors.
- `tools/speedups/skani_turbo/`: independent C++20 CSR index and verifier compatible with skani (upstream MIT), not affiliated with the upstream skani authors.
