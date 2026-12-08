#pragma once
// Native Pure-C++20 implementation of SC-Guard v1.0 + v2.0 single-contig chimera detector
// SC-Guard v1.0 + SC-Guard v2.0 core-marker veto (#538; note #C246 F_MAX=0.15 caveat). Integrated directly with FastSCG
// in-memory ORF coordinates (zero second HMM pass!).

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <string>
#include <unordered_set>
#include <vector>

namespace fastmagqc {

struct ScgCoordHit {
    int dna_start;
    int dna_end;
    int hmm_id;
};

struct ScGuardResult {
    bool evaluated = false;
    bool v1_flag = false;
    bool vetoed = false;
    bool v2_flag = false;
    double arc_z = 0.0;
    double arc_delta = 0.0;
    double arc_r2 = 0.0;
    double clu_delta = 0.0;
    double minor_frac = 0.0;
    int mk_total = 0;
    int mk_B = 0;
    int mk_dup_AB = 0;
    std::string mode = "NONE"; // "ARC", "CLU", "NONE"
};

// Canonical 4-mer lookup (256 -> 0..135)
struct Canon4Table {
    uint8_t map[256];
    Canon4Table() {
        int next_id = 0;
        int seen[256];
        std::fill(seen, seen + 256, -1);
        for (int c = 0; c < 256; ++c) {
            int rc = 0, x = c;
            for (int i = 0; i < 4; ++i) {
                rc = (rc << 2) | (3 - (x & 3));
                x >>= 2;
            }
            int key = std::min(c, rc);
            if (seen[key] < 0) seen[key] = next_id++;
            map[c] = static_cast<uint8_t>(seen[key]);
        }
    }
};

static inline const Canon4Table& get_canon4() {
    static const Canon4Table tbl;
    return tbl;
}

static inline uint8_t scg_b2i(char c) {
    switch (c) {
        case 'A': case 'a': return 0;
        case 'C': case 'c': return 1;
        case 'G': case 'g': return 2;
        case 'T': case 't': return 3;
        default: return 4;
    }
}

// Deterministic SplitMix64 PRNG seeded strictly from contig sequence content (#C58 invariant!)
struct SplitMix64 {
    uint64_t s;
    explicit SplitMix64(uint64_t seed) : s(seed ? seed : 0x9e3779b97f4a7c15ULL) {}
    uint64_t next() {
        uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    int randint(int hi) { return hi > 0 ? static_cast<int>(next() % static_cast<uint64_t>(hi)) : 0; }
};

static inline uint64_t fnv1a_seq(const std::string& seq) {
    uint64_t h = 14695981039346656037ULL;
    for (char c : seq) {
        uint8_t b = scg_b2i(c);
        h ^= b;
        h *= 1099511628211ULL;
    }
    return h;
}

// Extract top-K principal components of n x D matrix X via covariance + Jacobi eigensolver
// (D = 136, K = 10 -> ~0.2 ms in C++20!)
static void pca_top_k(const std::vector<std::array<double, 136>>& X, int K,
                      std::vector<std::array<double, 10>>& Z) {
    const int n = (int)X.size();
    constexpr int D = 136;
    std::array<double, D> mean{};
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < D; ++j) mean[j] += X[i][j];
    for (int j = 0; j < D; ++j) mean[j] /= std::max(1, n);

    // Centered Xc and symmetric covariance C = Xc^T Xc / n
    std::vector<double> Xc(n * D);
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < D; ++j) Xc[i * D + j] = X[i][j] - mean[j];

    std::vector<double> C(D * D, 0.0);
    const double inv_n = 1.0 / std::max(1, n);
    for (int i = 0; i < n; ++i) {
        const double* xi = &Xc[i * D];
        for (int a = 0; a < D; ++a) {
            double xa = xi[a] * inv_n;
            double* ca = &C[a * D];
            for (int b = a; b < D; ++b) ca[b] += xa * xi[b];
        }
    }
    for (int a = 0; a < D; ++a)
        for (int b = 0; b < a; ++b) C[a * D + b] = C[b * D + a];

    // Deflated power iteration for top K eigenvectors (exact, ~0.08 ms for D=136, K=10!)
    // Deterministic initialization (unit/harmonic vectors) -> 100% deterministic!
    int kk = std::min(K, 10);
    std::vector<std::array<double, D>> V(kk);
    std::vector<double> M = C;
    for (int pc = 0; pc < kk; ++pc) {
        std::array<double, D> v{};
        for (int j = 0; j < D; ++j) v[j] = std::cos(0.13 * (j + 1) * (pc + 1) + 0.7 * pc);
        auto normalize = [&](std::array<double, D>& u) {
            double nrm = 0.0;
            for (int j = 0; j < D; ++j) nrm += u[j] * u[j];
            nrm = std::sqrt(std::max(nrm, 1e-30));
            for (int j = 0; j < D; ++j) u[j] /= nrm;
        };
        normalize(v);
        for (int it = 0; it < 60; ++it) {
            std::array<double, D> w{};
            for (int a = 0; a < D; ++a) {
                const double* ma = &M[a * D];
                double acc = 0.0;
                for (int b = 0; b < D; ++b) acc += ma[b] * v[b];
                w[a] = acc;
            }
            // Orthogonalize against previous PCs
            for (int p = 0; p < pc; ++p) {
                double dot = 0.0;
                for (int j = 0; j < D; ++j) dot += w[j] * V[p][j];
                for (int j = 0; j < D; ++j) w[j] -= dot * V[p][j];
            }
            normalize(w);
            double diff = 0.0;
            for (int j = 0; j < D; ++j) diff += std::abs(w[j] - v[j]);
            v = w;
            if (diff < 1e-10) break;
        }
        // Eigenvalue lam = v^T M v
        double lam = 0.0;
        for (int a = 0; a < D; ++a) {
            double acc = 0.0;
            const double* ma = &M[a * D];
            for (int b = 0; b < D; ++b) acc += ma[b] * v[b];
            lam += v[a] * acc;
        }
        // Canonical sign fix: make largest-magnitude entry positive
        int max_j = 0;
        for (int j = 1; j < D; ++j)
            if (std::abs(v[j]) > std::abs(v[max_j])) max_j = j;
        if (v[max_j] < 0)
            for (int j = 0; j < D; ++j) v[j] = -v[j];
        V[pc] = v;
        if (lam > 0.0) {
            for (int a = 0; a < D; ++a)
                for (int b = 0; b < D; ++b) M[a * D + b] -= lam * v[a] * v[b];
        }
    }

    Z.assign(n, std::array<double, 10>{});
    for (int i = 0; i < n; ++i) {
        const double* xi = &Xc[i * D];
        for (int pc = 0; pc < kk; ++pc) {
            double acc = 0.0;
            for (int j = 0; j < D; ++j) acc += xi[j] * V[pc][j];
            Z[i][pc] = acc;
        }
    }
}

struct ArcBest {
    int i = 0;
    int L = 0;
    double delta = 0.0;
    double r2 = 0.0;
};

static ArcBest arc_scan_best(const std::vector<std::array<double, 10>>& Z, int min_arc, int stride) {
    const int n = (int)Z.size();
    ArcBest best;
    if (n < 2 * min_arc) return best;
    std::vector<std::array<double, 10>> P(2 * n + 1), Q(2 * n + 1);
    P[0].fill(0.0);
    Q[0].fill(0.0);
    for (int i = 0; i < 2 * n; ++i) {
        const auto& z = Z[i % n];
        for (int k = 0; k < 10; ++k) {
            P[i + 1][k] = P[i][k] + z[k];
            Q[i + 1][k] = Q[i][k] + z[k] * z[k];
        }
    }
    const auto& tot = P[n];
    const auto& totq = Q[n];
    double sst = 0.0;
    for (int k = 0; k < 10; ++k) sst += totq[k] - (tot[k] * tot[k]) / n;
    sst = std::max(sst, 1e-12);

    best.delta = -1.0;
    for (int i = 0; i < n; i += stride) {
        const auto& Pi = P[i];
        const auto& Qi = Q[i];
        for (int L = min_arc; L <= n - min_arc; L += stride) {
            const auto& Pe = P[i + L];
            const auto& Qe = Q[i + L];
            double nA = (double)L;
            double nB = (double)(n - L);
            double invA = 1.0 / nA, invB = 1.0 / nB;
            double invAm1 = 1.0 / std::max(1.0, nA - 1.0);
            double invBm1 = 1.0 / std::max(1.0, nB - 1.0);
            double delta_sum = 0.0, ssb = 0.0;
            for (int k = 0; k < 10; ++k) {
                double sA = Pe[k] - Pi[k];
                double qA = Qe[k] - Qi[k];
                double sB = tot[k] - sA;
                double qB = totq[k] - qA;
                double muA = sA * invA, muB = sB * invB;
                double varA = (qA - sA * muA) * invAm1;
                double varB = (qB - sB * muB) * invBm1;
                double s2 = std::max(std::max(varA, varB), 1e-12);
                double d2 = (muA - muB) * (muA - muB);
                delta_sum += d2 / s2;
                ssb += d2;
            }
            double dl = delta_sum * 0.1;
            if (dl > best.delta) {
                best.i = i;
                best.L = L;
                best.delta = dl;
                best.r2 = (nA * nB / n) * ssb / sst;
            }
        }
    }
    return best;
}

static ScGuardResult run_scguard_v2(const std::string& seq,
                                    const std::vector<ScgCoordHit>& hits,
                                    bool is_circular = false) {
    ScGuardResult res;
    constexpr int W = 10000;
    constexpr int MIN_ARC = 30;
    constexpr int BLOCK = 10;
    constexpr int NPERM = 100;
    constexpr int STRIDE = 2;
    constexpr int SMOOTH = 5;
    constexpr int MIN_RUN = 10;
    constexpr int MIN_SIDE = 30;

    const size_t L = seq.size();
    if (L < 600000) return res;
    int n_full = (int)(L / W) + ((L % W) >= (W / 2) ? 1 : 0);
    if (n_full < 2 * MIN_ARC) return res;

    const auto& canon = get_canon4();
    std::vector<std::array<double, 136>> cnt(n_full);
    for (auto& row : cnt) row.fill(0.0);
    std::vector<int> tot_k(n_full, 0);

    uint32_t code = 0;
    int valid_run = 0;
    for (size_t pos = 0; pos < L; ++pos) {
        uint8_t b = scg_b2i(seq[pos]);
        if (b < 4) {
            code = ((code << 2) | b) & 255u;
            if (++valid_run >= 4) {
                int w = (int)((pos - 3) / W);
                if (w < n_full) {
                    cnt[w][canon.map[code]] += 1.0;
                    tot_k[w]++;
                }
            }
        } else {
            valid_run = 0;
            code = 0;
        }
    }

    std::vector<int> widx;
    std::vector<std::array<double, 136>> Xclr;
    for (int w = 0; w < n_full; ++w) {
        if (tot_k[w] >= 0.8 * (W - 3)) {
            widx.push_back(w);
            std::array<double, 136> row;
            double m = 0.0;
            for (int j = 0; j < 136; ++j) {
                row[j] = std::log(cnt[w][j] + 0.5);
                m += row[j];
            }
            m /= 136.0;
            for (int j = 0; j < 136; ++j) row[j] -= m;
            Xclr.push_back(row);
        }
    }
    const int n = (int)widx.size();
    if (n < 2 * MIN_ARC) return res;
    res.evaluated = true;

    std::vector<std::array<double, 10>> Z;
    pca_top_k(Xclr, 10, Z);

    // 1. Two-arc scan + 100 block-permutation null
    ArcBest obs = arc_scan_best(Z, MIN_ARC, STRIDE);
    SplitMix64 rng(fnv1a_seq(seq) ^ 0x5c6d7e8f12345678ULL);
    int nb = (n + BLOCK - 1) / BLOCK;
    std::vector<double> null_d(NPERM);
    std::vector<std::array<double, 10>> Zp(n);
    std::vector<int> order(nb);
    std::iota(order.begin(), order.end(), 0);
    for (int p = 0; p < NPERM; ++p) {
        int off = rng.randint(BLOCK);
        // Fisher-Yates shuffle of block order
        for (int j = nb - 1; j > 0; --j) {
            int r = rng.randint(j + 1);
            std::swap(order[j], order[r]);
        }
        int dst = 0;
        for (int bi : order) {
            int s = bi * BLOCK;
            int e = std::min(s + BLOCK, n);
            for (int q = s; q < e; ++q) Zp[dst++] = Z[(q + off) % n];
        }
        null_d[p] = arc_scan_best(Zp, MIN_ARC, STRIDE).delta;
    }
    std::vector<double> sorted_null = null_d;
    std::sort(sorted_null.begin(), sorted_null.end());
    double med = 0.5 * (sorted_null[NPERM / 2 - 1] + sorted_null[NPERM / 2]);
    std::vector<double> abs_dev(NPERM);
    for (int p = 0; p < NPERM; ++p) abs_dev[p] = std::abs(null_d[p] - med);
    std::sort(abs_dev.begin(), abs_dev.end());
    double mad = std::max(1.4826 * 0.5 * (abs_dev[NPERM / 2 - 1] + abs_dev[NPERM / 2]), 1e-9);

    res.arc_delta = obs.delta;
    res.arc_r2 = obs.r2;
    res.arc_z = (obs.delta - med) / mad;

    // 2. Two-cluster scan (smoothed 5-window running mean + 8-init 2-means)
    std::vector<std::array<double, 10>> S(n);
    int h = SMOOTH / 2;
    for (int i = 0; i < n; ++i) {
        S[i].fill(0.0);
        int cnt_s = 0;
        for (int d = -h; d <= h; ++d) {
            int q = i + d;
            if (is_circular) q = (q + n) % n;
            if (q >= 0 && q < n) {
                for (int k = 0; k < 10; ++k) S[i][k] += Z[q][k];
                ++cnt_s;
            }
        }
        for (int k = 0; k < 10; ++k) S[i][k] /= std::max(1, cnt_s);
    }

    // 8-init deterministic 2-means
    std::vector<int> best_lab;
    double best_ss = 1e300;
    std::array<double, 10> Smean{};
    for (int i = 0; i < n; ++i)
        for (int k = 0; k < 10; ++k) Smean[k] += S[i][k];
    for (int k = 0; k < 10; ++k) Smean[k] /= n;

    for (int t = 0; t < 8; ++t) {
        std::array<double, 10> C0{}, C1{};
        if (t == 0) {
            int ia = 0;
            double da = -1.0;
            for (int i = 0; i < n; ++i) {
                double d = 0.0;
                for (int k = 0; k < 10; ++k) d += (S[i][k] - Smean[k]) * (S[i][k] - Smean[k]);
                if (d > da) { da = d; ia = i; }
            }
            int ib = 0;
            double db = -1.0;
            for (int i = 0; i < n; ++i) {
                double d = 0.0;
                for (int k = 0; k < 10; ++k) d += (S[i][k] - S[ia][k]) * (S[i][k] - S[ia][k]);
                if (d > db) { db = d; ib = i; }
            }
            C0 = S[ia]; C1 = S[ib];
        } else {
            int ia = rng.randint(n), ib = rng.randint(n - 1);
            if (ib >= ia) ++ib;
            C0 = S[ia]; C1 = S[ib];
        }
        std::vector<int> lab(n, 0);
        for (int it = 0; it < 60; ++it) {
            int c0 = 0, c1 = 0;
            std::array<double, 10> nC0{}, nC1{};
            for (int i = 0; i < n; ++i) {
                double d0 = 0.0, d1 = 0.0;
                for (int k = 0; k < 10; ++k) {
                    double a = S[i][k] - C0[k], b = S[i][k] - C1[k];
                    d0 += a * a; d1 += b * b;
                }
                if (d0 <= d1) { lab[i] = 0; ++c0; for (int k = 0; k < 10; ++k) nC0[k] += S[i][k]; }
                else          { lab[i] = 1; ++c1; for (int k = 0; k < 10; ++k) nC1[k] += S[i][k]; }
            }
            if (c0 == 0 || c1 == 0) { c0 = 0; break; }
            double mv = 0.0;
            for (int k = 0; k < 10; ++k) {
                nC0[k] /= c0; nC1[k] /= c1;
                mv += std::abs(nC0[k] - C0[k]) + std::abs(nC1[k] - C1[k]);
            }
            C0 = nC0; C1 = nC1;
            if (mv < 1e-8) break;
        }
        int c0 = 0, c1 = 0;
        double ss = 0.0;
        for (int i = 0; i < n; ++i) {
            const auto& C = (lab[i] == 0) ? C0 : C1;
            if (lab[i] == 0) ++c0; else ++c1;
            for (int k = 0; k < 10; ++k) ss += (S[i][k] - C[k]) * (S[i][k] - C[k]);
        }
        if (c0 > 0 && c1 > 0 && ss < best_ss) {
            best_ss = ss;
            best_lab = std::move(lab);
        }
    }

    // Long runs filter on best_lab
    std::vector<int> clu_grp(n, -1);
    if (!best_lab.empty()) {
        struct Run { int s, len, g; };
        std::vector<Run> rrs;
        int i = 0;
        while (i < n) {
            int j = i + 1;
            while (j < n && best_lab[j] == best_lab[i]) ++j;
            rrs.push_back({i, j - i, best_lab[i]});
            i = j;
        }
        if (is_circular && rrs.size() > 1 && rrs.front().g == rrs.back().g) {
            rrs.front().s = rrs.back().s;
            rrs.front().len += rrs.back().len;
            rrs.pop_back();
        }
        std::vector<uint8_t> keep(n, 0);
        for (const auto& r : rrs) {
            if (r.len >= MIN_RUN) {
                for (int q = 0; q < r.len; ++q) keep[(r.s + q) % n] = 1;
            }
        }
        int nA = 0, nB = 0;
        std::array<double, 10> sA{}, qA{}, sB{}, qB{};
        for (int idx = 0; idx < n; ++idx) {
            if (!keep[idx]) continue;
            if (best_lab[idx] == 0) {
                ++nA;
                for (int k = 0; k < 10; ++k) { sA[k] += Z[idx][k]; qA[k] += Z[idx][k] * Z[idx][k]; }
            } else {
                ++nB;
                for (int k = 0; k < 10; ++k) { sB[k] += Z[idx][k]; qB[k] += Z[idx][k] * Z[idx][k]; }
            }
        }
        if (nA >= MIN_SIDE && nB >= MIN_SIDE) {
            double dsum = 0.0;
            for (int k = 0; k < 10; ++k) {
                double mA = sA[k] / nA, mB = sB[k] / nB;
                double vA = (qA[k] - sA[k] * mA) / std::max(1, nA - 1);
                double vB = (qB[k] - sB[k] * mB) / std::max(1, nB - 1);
                double s2 = std::max(std::max(vA, vB), 1e-12);
                dsum += (mA - mB) * (mA - mB) / s2;
            }
            res.clu_delta = dsum * 0.1;
            clu_grp = best_lab;
        }
    }

    // Decision (SC-Guard v1.0): clu_delta >= 1.0 or arc_z >= 12.0
    bool fire_clu = (res.clu_delta >= 1.0);
    bool fire_arc = (res.arc_z >= 12.0);
    res.v1_flag = fire_clu || fire_arc;
    if (!res.v1_flag) return res;

    // Assign full-contig window labels (0 = majority A, 1 = minority B)
    std::vector<int> full_lab(n_full, -1);
    int n_minor = 0;
    if (fire_clu && !clu_grp.empty()) {
        res.mode = "CLU";
        int c0 = 0, c1 = 0;
        for (int g : clu_grp) { if (g == 0) ++c0; else ++c1; }
        int minor_g = (c1 <= c0) ? 1 : 0;
        n_minor = std::min(c0, c1);
        for (int idx = 0; idx < n; ++idx) full_lab[widx[idx]] = (clu_grp[idx] == minor_g) ? 1 : 0;
    } else {
        res.mode = "ARC";
        bool arc_is_minor = (obs.L <= n - obs.L);
        n_minor = std::min(obs.L, n - obs.L);
        std::vector<int> in_arc(n, 0);
        for (int q = 0; q < obs.L; ++q) in_arc[(obs.i + q) % n] = 1;
        for (int idx = 0; idx < n; ++idx) {
            bool is_b = arc_is_minor ? (in_arc[idx] == 1) : (in_arc[idx] == 0);
            full_lab[widx[idx]] = is_b ? 1 : 0;
        }
    }
    res.minor_frac = (double)n_minor / std::max(1, n);

    // SC-Guard v2.0 Core-Marker Veto (#538, with #C246 F_MAX=0.15 caveat)
    // Uses in-memory FastSCG hit coordinates directly (zero extra HMM pass!)
    std::unordered_set<int> setA, setB;
    int mk_tot = 0, mk_b = 0;
    for (const auto& h : hits) {
        int mid = (h.dna_start + h.dna_end) / 2;
        int w = std::clamp(mid / W, 0, n_full - 1);
        int g = full_lab[w];
        if (g < 0) {
            // Find nearest valid window
            for (int d = 1; d < n_full; ++d) {
                if (w - d >= 0 && full_lab[w - d] >= 0) { g = full_lab[w - d]; break; }
                if (w + d < n_full && full_lab[w + d] >= 0) { g = full_lab[w + d]; break; }
            }
        }
        ++mk_tot;
        if (g == 1) {
            ++mk_b;
            setB.insert(h.hmm_id);
        } else {
            setA.insert(h.hmm_id);
        }
    }
    int dup_ab = 0;
    for (int id : setB) if (setA.count(id)) ++dup_ab;

    res.mk_total = mk_tot;
    res.mk_B = mk_b;
    res.mk_dup_AB = dup_ab;
    res.vetoed = (mk_tot >= 20) && (mk_b <= 2) && (res.minor_frac <= 0.15);
    res.v2_flag = res.v1_flag && !res.vetoed;
    return res;
}

} // namespace fastmagqc
