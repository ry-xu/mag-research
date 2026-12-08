> Note: AI-generated technical report (not line-edited by a human).

# Leave-One-Out Ablation Study

To measure which solver components drive genome recovery and which contribute little or nothing, we ran a **3-seed leave-one-out ablation** on the frozen release engine (`crates/bm-onephase` Rust backend + `python/opus_onephase`, default parameters) across four development benchmarks.

## Setup

- **Benchmarks (in-sample development tiers):**
  - `mbarc26` (S = 1, real mock community, 23 genomes)
  - `tiny_4s` (S = 4, simulated multi-strain, 30 genomes)
  - `xk_S4` (S = 4, simulated cross-kingdom, 51 replicons: bacteria, archaea, eukaryotes, 6 plasmids, 5 organelles, 7 giant viruses)
  - `jin-ms8` (S = 8, real NovaSeq human gut, 51 genomes)
- **Scoring & seeds:** Frozen [`bench/score.py`](../bench/score.py) (SHA-256 prefix `00b6c239`), 8 CPU threads, paired across **3 solver seeds** (1234, 2, 3) on identical pinned graphs and embeddings per tier (273 runs total).
- **Verification:** Cold baseline re-runs produced byte-identical kept bins across all 12 tier × seed pairs; every ablation toggle was code-audited and verified to change manifests/outputs where active (inert arms are labeled below).
- **Sign consistency (`*`):** all 3 paired seed deltas shared the same sign.

## 1. Component Impact Ranking (3-Seed Mean Paired Δ When Removed)

$\Sigma\Delta$ sums paired deltas across the tiers where the component applies.

| Component Removed | $\Sigma\Delta$MQ | **$\Sigma\Delta$HQ (90/5)** | $\Sigma\Delta$95/2 | $\Sigma\Delta$99/1 | ΔHQ (`mbarc26` / `tiny_4s` / `xk_S4` / `jin-ms8`) | ΔMisjoins (same order) |
|---|---:|---:|---:|---:|---|---|
| Overdispersed depth model (`sys_depth`, `alpha` → 0.001, cavity/length bars off) | −30.3 | **−34.0** | −21.3 | −2.7 | −8.0* / −4.7* / −7.3* / −14.0* | −23 / −17 / −57 / −81 |
| … `sys_depth` → 0.001 only | −11.3 | **−13.7** | −9.3 | +0.7 | −0.3 / −3.0* / −2.7* / −7.7* | −1 / −12 / −28 / −63 |
| … `alpha` → 0.001 only | +0.3 | **0.0** | +0.3 | +1.0 | 0.0 / 0.0 / −0.7 / +0.7 | — |
| … fine-sweep cavity variance & length/GC bars only | +3.7 | **+0.3** | −1.0 | −1.3 | 0.0 / 0.0 / −0.7 / +1.0* | — |
| Entire solver graph adjacency (no GFA, PE, or bridge edges in $F$) | −15.0 | **−30.7** | −30.3 | −18.3 | −5.0* / −6.0* / −11.7* / −8.0* | −12 / −20 / −42 / −69 |
| Short unitigs < 2.5 kb **and their incident links** | −15.3 | **−27.0** | −24.3 | −18.7 | −5.0* / −7.0* / −11.0* / −4.0* | −14 / −35 / −108 / −67 |
| Kirchhoff open-end energy + PE + bridges + read paths | −11.7 | **−25.7** | −28.7 | −16.3 | −4.7* / −4.7* / −9.0* / −7.3* | −14 / −17 / −54 / −68 |
| … Kirchhoff open-end energy only ($\beta_0 = \beta_1 = 0$) | −5.3 | **−22.7** | −24.0 | −15.3 | −4.0* / −3.7* / −10.7* / −4.3* | −15 / −14 / −42 / −53 |
| … Paired-end links only | −3.0 | **−5.7** | −8.0 | −3.7 | −0.7 / −2.3* / −1.7* / −1.0 | −5 / 0 / −5 / −13 |
| … Sub-k overlap bridges only | −1.0 | **−0.3** | 0.0 | 0.0 | −0.3 / 0.0 / 0.0 / 0.0 | −1 / −3 / −27 / −7 |
| Short unitigs < 1 kb **and their incident links** | −14.3 | **−18.0** | −19.7 | −15.0 | −1.3* / −5.0* / −7.7* / −4.0* | −5 / −24 / −93 / −69 |
| Shared / copy-2 repeat memberships | −3.7 | **−9.0** | −8.0 | −4.7 | −1.3* / −2.7* / −4.0* / −1.0 | −3 / −11 / −9 / −40 |
| `bm-uemb` learned unitig embeddings | −2.7 | **−5.3** | −8.7 | −2.3 | −1.7* / −0.7 / −3.3* / +0.3 | −2 / −3 / −21 / +4 |
| Shared rank-1 replication depth offset ($S \ge 5$ only) | −1.3 | **−3.7** | −5.0 | −0.7 | n/a / n/a / n/a / −3.7* | jin −10 |
| Sister-strain forks ($S \ge 2$ only) | −5.7 | **−3.7** | −1.7 | 0.0 | inert / −2.0* / −1.0* / −0.7 | 0 / −2 / −4 / −38 |
| Break-apart (soup fission / bucket break / split rescue) | +0.7 | **−0.7** | +0.3 | 0.0 | −0.7 / inert / inert / 0.0 | — |
| Mixture completion + collapsed-core + copy-absorb | −1.0 | **−0.3** | −0.3 | −2.3 | 0.0 / −0.3 / 0.0 / 0.0 | — |
| S = 1 bucket solver | +1.7* | **−0.3** | 0.0 | +0.3 | −0.3 / n/a / n/a / n/a | mbarc +4 |
| S = 1 Bayes neutrality guard | +0.3 | **0.0** | +0.3 | 0.0 | 0.0 / n/a / n/a / n/a | 0 |
| In-loop SCG penalty ($\gamma_1 = \gamma = 0$) | +0.7 | **+0.3** | +0.3 | −0.3 | −0.3 / 0.0 / −0.7 / +1.3* | — |
| Readout join policy (`spanned` → `all`) | 0.0 | **0.0** | −1.0 | −2.0 | 0 / 0 / 0 / 0 | **+91 / +62 / +335 / +45** |
| Diploid + reduced-genome guards | 0.0 | **0.0** | 0.0 | 0.0 | inert / inert / 0 / inert | — |
| Small-circle bins | 0.0 | **0.0** | 0.0 | 0.0 | inert / inert / inert / 0 | — |

## 2. Main Drivers

Three choices account for most of the solver's genome recovery:

1. **Within-genome depth variance (`sys_depth = 0.18`):** Turning off overdispersion (making coverage Poisson-like) drops recovery by **−34.0 HQ / −30.3 MQ** across all four tiers (on `jin-ms8`, HQ falls from 15 to 1 on every seed as genomes shatter into ~130 fragments). Splitting the depth model shows the effect comes from the systematic log-depth floor `sys_depth` (−13.7 HQ alone, plus substitution with `alpha` at S = 1), not from `alpha` alone (0.0 HQ) or fine-sweep cavity variance (+0.3 HQ). *Caveat:* lowering `sys_depth` also raises the kNN depth weight (clamped at 0.05), so this arm tests both jointly.
2. **Binning on the assembly graph (Kirchhoff open-end energy + graph adjacency):** Removing all graph edges from the solver costs **−30.7 HQ / −30.3 `95/2` / −18.3 `99/1`**. Removing only the Kirchhoff open-end penalty ($\beta_0 = \beta_1 = 0$) costs **−22.7 HQ** (88% of the topological energy bundle); paired-end links add **−5.7 HQ**.
3. **Keeping short unitigs down to 200 bp and their graph links:** Filtering the graph at ≥ 1 kb costs **−18.0 HQ / −14.3 MQ**; filtering at ≥ 2.5 kb (MetaBAT2's default floor) costs **−27.0 HQ / −15.3 MQ**. *Caveat:* removing short unitigs also deletes every GFA edge, PE link, bubble, and read path incident on them, so this measures the lossless graph vs a length-filtered graph rather than sub-1 kb sequence alone.

**Secondary contributors:**
- **Shared / copy-2 repeat memberships:** **−9.0 HQ** across all four tiers (sign-consistent on 3/4).
- **`bm-uemb` embeddings:** **−5.3 HQ** (largest on `xk_S4`, −3.3 HQ on plasmids and eukaryotic nuclear genomes, and `mbarc26`, −1.7 HQ).
- **Rank-1 replication gradient ($S \ge 5$):** **−3.7 HQ / −5.0 `95/2`** on `jin-ms8`.
- **Sister-strain forks ($S \ge 2$):** **−5.7 MQ / −3.7 HQ** across multi-sample tiers.

## 3. Trade-Offs and Simplification Candidates

- **Purity/misjoin trade-off:** Keeping the Kirchhoff term, short unitigs (<1 kb), and overdispersed depth adds misjoins (+14 to +93 per tier) and +1.1 to +3.2 percentage points of mean contamination on ≥50% bins alongside the extra genomes.
- **Structural controls (0 MQ/HQ change, large contiguity/misjoin effect):**
  - `join_policy = spanned` cuts kept-bin misjoins by **35–75%** (+45 to +335 misjoins when disabled) at a cost of 0.8–6.6 kb assembly N50.
  - Sub-k overlap bridges raise assembly N50 by +0.5 to +4.5 kb with 0 change in MQ/HQ counts.
- **Near-zero HQ impact (candidates for simplification):**
  - **Inert on these four tiers:** small-circle bins, diploid/reduced guards, bridge-duplicate collision veto, allele recall, and break-apart on `tiny_4s`/`xk_S4`.
  - **Noise-level or purity-only:** in-loop SCG penalty in $F$ (+0.3 HQ when off; marker exclusion acts mainly through readout shields/gates, not separately ablated), mixture completion (`cmp_rounds = 0`, −0.3 HQ), fine-sweep cavity variance (+0.3 HQ / +3.7 MQ when off), the S = 1 bucket solver (saves 3.7 misjoins and 1.1 pp contamination at a cost of 1.7 MQ), and the S = 1 Bayes neutrality guard (0.0 HQ).

## 4. Caveats

- All four tiers are **in-sample development benchmarks**; this study attributes mechanisms inside the solver rather than measuring out-of-sample generalization (see [`benchmarks.md`](benchmarks.md)).
- Leave-one-out ablation does not expose redundant backups (e.g., `alpha` vs `sys_depth` at S = 1, or in-loop SCG penalty vs readout purity shields). Tetranucleotide composition (`h_k`) was not ablated because no clean toggle exists.
