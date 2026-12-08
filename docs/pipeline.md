> Note: AI-generated technical report (not line-edited by a human).

# Pipeline Architecture

Architecture of the multi-k graph assembler (`bm-graph`), CPU unitig embeddings (`bm-uemb`), one-phase solver (`opus_onephase` + `bm-onephase`), and cloud worker stack used in the 61,896-metagenome campaign. See [`ablations.md`](ablations.md) for component attributions and [`benchmarks.md`](benchmarks.md) for head-to-head results.

## 1. Why Two-Stage Pipelines Lose Genomes

Standard short-read pipelines separate assembly from binning:
1. **Assembly:** MEGAHIT or metaSPAdes builds flat contigs, and fragments shorter than 1.0–2.5 kb are dropped before binning.
2. **Binning:** Reads are mapped back with `minimap2` + `samtools` (summarized with `jgi_summarize_bam_contig_depths`), and the surviving long contigs are clustered with MetaBAT2, SemiBin2, VAMB, COMEBin, or DAS Tool.

Dropping sub-kilobase pieces between stages hurts three classes of genomes:
- **Low-depth genomes (4–8×):** chromosomes break into <1 kb pieces at coverage valleys.
- **Repeat-rich genomes:** multi-copy insertion sequences and rRNA operons split the graph into short segments.
- **Co-occurring strains (96–99.5% ANI):** shared cores collapse and private SNP branches fragment into short bubbles.

Dropping a 200 bp branch or repeat unitig also cuts the graph path joining the long contigs on either side. Standard depth summarizers trim 75 bp from each contig end, causing depth estimates to break down below ~300 bp.

This pipeline keeps the graph intact through binning:
- All branch-free unitigs ≥ 200 bp remain on the multi-k assembly graph.
- A single joint solver assigns unitigs (with integer copy numbers) to candidate genomes using graph connectivity, paired-end links, read coverage (mean and variance), tetranucleotide composition, and learned unitig embeddings.
- Linear contigs are spelled out only after binning.

## 2. Streaming Multi-k Graph and In-Graph Read Counting (`crates/bm-graph`, Rust)

- **Error correction:** solid k-mer pass at `k = 19`.
- **Multi-k compaction:** streaming de Bruijn graph across `k = 21, 31, 49, 73, 95, 119` (capped at read length − 11). On deeper cloud runs (≥ 9.5 Gbp, or medium slots ≥ 4.5 Gbp), the fleet preset uses a faster 4-k ladder (`k = 31, 59, 89, 119` with `--fast`), which produced ~80% of the catalog.
- **Outputs:** unitigs ≥ 200 bp, paired-end link tables, and the assembly graph (GFA).
- **Zero-BAM depth counting:** instead of `minimap2` + BAM sorting, an in-graph minimizer seed-and-extend mapper (`k = 19`) counts per sample every read overlapping any base of a unitig ("read-touch" depth), preserving usable statistics down to 200 bp.
- **Pure-CPU mode:** on macOS, `bm-graph` uses Apple Metal by default; pass `--cpu` for pure-CPU runs (used by all cloud workers and CPU benchmarks).

*Note:* Early prototypes tested GC and 4-mer priors during contig extension. In the frozen engine, `bm-graph` is purely topological; sequence composition, embeddings, and copy-number inference live in the solver.

## 3. The One-Phase Solver (`python/opus_onephase` + `crates/bm-onephase` + `crates/bm-uemb`)

Each candidate genome $g$ assigns integer copy numbers $c(u, g) \in \{0, 1, 2, \dots\}$ to unitigs $u$, allowing multi-copy repeats within a genome and shared cores across related strains. The solver minimizes:

$$F = \sum_g F(g), \qquad F(g) = F_{\text{flow}}(g) + F_{\text{comp}}(g) + F_{\text{ends}}(g) + F_{\text{SCG}}(g)$$

1. **Overdispersed coverage flow ($F_{\text{flow}}$):** Read-touch counts follow an overdispersed negative-binomial / log-depth model with a within-genome systematic depth floor (`sys_depth = 0.18`). Modeling coverage variance alongside mean depth keeps real within-genome depth variation (GC bias, replication gradients, mapping quirks) from shattering a genome into separate bins. As shown in [`ablations.md`](ablations.md), `sys_depth` is the largest single driver of recovery.
2. **Sequence composition and embeddings ($F_{\text{comp}}$):** 136 canonical tetranucleotide frequencies scored with a length-calibrated Dirichlet-multinomial dispersion model (allowing wider scatter on 300 bp unitigs than on 50 kb contigs), plus 64-dimensional CPU unitig embeddings from `crates/bm-uemb` (Rust).
3. **Graph open-end closure energy ($F_{\text{ends}}$):** Each bin pays a Kirchhoff-style penalty proportional to unclosed graph dead ends. Including a short bridge unitig that closes two dangling ends lowers $F(g)$, keeping graph-connected pieces together; unrelated fragments add dangling ends. Alongside `sys_depth` and keeping short unitigs, this drives most of the solver's benchmark gains ([`ablations.md`](ablations.md)).
4. **Single-copy marker genes ($F_{\text{SCG}}$ and readout shields):** 60 bacterial and 26 archaeal HMMs (`crates/bm-scg-m4`), with copy-conserving projection across 118 bp unitig overlaps. Eukaryotes, giant viruses, phages, and plasmids are exempt from prokaryotic marker penalties. Ablations ([`ablations.md`](ablations.md)) show marker exclusion acts mainly through readout gates and purity shields rather than the in-loop $F_{\text{SCG}}$ term.
5. **Solver moves and readout:**
   - Greedy sweeps, exact-$\Delta F$ merges, shared/copy-2 repeat memberships, multi-sample shared replication-gradient offset ($S \ge 5$), and multi-sample sister-strain forks ($S \ge 2$).
   - **Spanned repeat readout (`join_policy = spanned`):** repeats are crossed during contig readout only when paired-end reads anchored in single-copy flanks favor one exit by at least 2× over competing exits, cutting misjoins by 35–75% without reducing MQ/HQ counts.
   - **Known trade-off:** keeping `<1 kb` unitigs in emitted bin FASTAs recovers more low-coverage sequence but lowers bin N50 and raises GUNC chimera rejections on single-sample wild runs (see [`benchmarks.md`](benchmarks.md) for post-hoc `<1 kb` filtering forensics).

## 4. Production Cloud Pipeline (61,896 Metagenomes)

All 61,896 runs used the same frozen engine (`bm-graph` + `bm-uemb` + `opus_onephase`/`bm-onephase`), with speed- and cost-only worker patches across three eras:

| Era | Runs | What changed |
|---|---|---|
| Phase 1 (`pre-v7`) | 1–34,525 | Shallow runs (mean 3.86 Gbp), 6-k exact assembly, inline CheckM2 + GUNC |
| Phase 2 (`v7`) | 34,526–50,866 | Three Spot VM depth tiers, 4-k `--fast` preset on deep runs, known-species pre-strip, hourly bandit queue reranking, inline CheckM2 + GUNC |
| Phase 3 (`v9`) | 50,867–61,896 | Denser VM packing, 16 Gbp read cap (lifted to 48 Gbp for late extreme-habitat runs), GUNC deferred to offline cloud backfill (later completed to 100%) |

### Worker execution flow

1. **Spot VM routing (CPU-only GCP `c3d` Spot VMs):** medium (0.65–9.5 Gbp, 28 GB RAM/slot), deep (9.5–18 Gbp, 92–95 GB), and extra-deep (18–250 Gbp, 185 GB).
2. **Zero-egress streaming ingress:** `.sra` files pulled from AWS Open Data (`sra-pub-run-odp`, \$0 egress) and streamed directly into `bm-graph` via `fasterq-dump --stdout` (or `fastq-dump --stdout` with 0 B scratch disk for ≥7 GiB files).
3. **Fast candidate funnel (`crates/bm-qc`):** C++ pre-filter screens candidate bins in milliseconds, forwarding 25.6% of bins to confirmation while keeping 99.17% MQ, 99.58% novel-MQ, and 100% HQ recall on a 3,038-bin wild calibration set.
4. **Known-species pre-strip:** local `skani` screen against GTDB, SPIRE, and own-catalog sketches stripped 321,893 already-known bins before gene calling.
5. **Four-kingdom confirmation:**
   - **Bacteria & Archaea:** parallel Pyrodigal gene calling across genetic codes 11, 4, 25, and 15 → official **CheckM2 1.1.0** (100% of catalog) → official **GUNC 1.1.1** (inline for Phases 1–2; offline backfill completed for Phase 3 → 100% of final catalog).
   - **Giant viruses (*Nucleocytoviricota*):** ≥3/5 core NCLDV hallmarks and ≥5 GVOGs, Tiara + Barrnap host-contig stripping, CheckV 1.5 (≥100 kbp cleaned length).
   - **Microbial eukaryotes:** Tiara domain classification, `compleasm` (`eukaryota_odb12`), and two-stage animal/plant host-DNA veto.
6. **Central deduplication and commit:** 8-shard parallel `skani` screen against GTDB R232 (199,923 species) and SPIRE v1 (<95% ANI at ≥25% AF), plus atomic self-deduplication (95% ANI / 20% AF), followed by post-campaign global canonicalization and 5-reference subtraction ([`quality_and_validation.md`](quality_and_validation.md)).
