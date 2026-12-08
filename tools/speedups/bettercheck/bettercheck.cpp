// BetterCheck-CPU v1.0 (`bettercheck.cpp`)
// Clean-Sheet Pure-C++20 / ARM64-NEON Prokaryotic Genome Quality, Multi-Genetic-Code,
// Zero-DIAMOND KEGG/KO-Sketch & SPUR Strain-Stack Evaluator.
//
// Zero external tools, zero Python, zero DIAMOND, zero TensorFlow at runtime.
// Strictly deterministic across thread counts (`1t == 8t == 16t == shuffled_contigs`).
//
// Compile:
//   clang++ -O3 -std=c++20 -mcpu=native -pthread -lz -o bettercheck bettercheck.cpp

#include "bettercheck_hmm.hpp"
#include "ko_sketch.hpp"
#include "spur_strain.hpp"
#include "gbdt_forest.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <numeric>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace fs = std::filesystem;
using namespace bettercheck;

// Pure sequence-intrinsic feature vector size (zero dataset/pileup-presence indicator leakage!):
//   12 (assembly) + 35 (multi-code + ORF + AA20) + 31 (split-aware SCG + CPR core + dup divergence)
// + 22 (CLR-TNF + intra-bin k=21 strain multiplicity) + 134 (KO-Sketch 2048 KOs & 64 KEGG groups)
// + 168 (individual canonical GTDB BAC120+AR53 states) = 402 features!
static constexpr int N_BASE_FEATURES = 234;
static constexpr int N_SCG_MARKERS   = 168;
static constexpr int N_SEQ_FEATURES  = N_BASE_FEATURES + N_SCG_MARKERS; // 402

struct Canon4Table {
    uint8_t map[256]{};
    Canon4Table() {
        int next_id = 0;
        int seen[256];
        std::fill(seen, seen + 256, -1);
        for (int c = 0; c < 256; ++c) {
            int rc = 0, x = c;
            for (int i = 0; i < 4; ++i) { rc = (rc << 2) | (3 - (x & 3)); x >>= 2; }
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

struct ContigRec {
    std::string name;
    std::vector<uint8_t> dna;
    uint64_t hash = 0;
};

static inline uint64_t fnv1a_dna(const std::vector<uint8_t>& dna) {
    uint64_t h = 14695981039346656037ULL;
    for (uint8_t b : dna) { h ^= b; h *= 1099511628211ULL; }
    return h;
}

static std::vector<ContigRec> read_bin_fasta_canonical(const std::string& path) {
    const auto& tbl = tables();
    std::vector<ContigRec> recs;
    std::ifstream in(path, std::ios::binary);
    if (!in) return recs;
    std::string line, name;
    std::vector<uint8_t> dna;
    dna.reserve(65536);

    auto flush = [&]() {
        if (!name.empty() && !dna.empty()) {
            ContigRec cr;
            cr.name = std::move(name);
            cr.dna = std::move(dna);
            cr.hash = fnv1a_dna(cr.dna);
            recs.push_back(std::move(cr));
        }
        name.clear();
        dna.clear();
    };

    while (std::getline(in, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        if (line[0] == '>') {
            flush();
            size_t sp = line.find_first_of(" \t", 1);
            name = (sp == std::string::npos) ? line.substr(1) : line.substr(1, sp - 1);
        } else {
            for (unsigned char c : line) {
                if (c > ' ') dna.push_back(tbl.base2int[c]);
            }
        }
    }
    flush();

    // Canonical sequence-only ordering -> 100% contig-order invariance
    std::sort(recs.begin(), recs.end(), [](const ContigRec& a, const ContigRec& b) {
        if (a.dna.size() != b.dna.size()) return a.dna.size() > b.dna.size();
        if (a.hash != b.hash) return a.hash < b.hash;
        return a.dna < b.dna;
    });
    return recs;
}

static inline float sorted_jaccard_u32(const std::vector<uint32_t>& a, const std::vector<uint32_t>& b) {
    if (a.empty() && b.empty()) return 1.0f;
    if (a.empty() || b.empty()) return 0.0f;
    size_t i = 0, j = 0, inter = 0;
    while (i < a.size() && j < b.size()) {
        if (a[i] == b[j]) { ++inter; ++i; ++j; }
        else if (a[i] < b[j]) ++i;
        else ++j;
    }
    size_t uni = a.size() + b.size() - inter;
    return uni > 0 ? float(inter) / float(uni) : 0.0f;
}

static inline float l2_136(const std::array<float, 136>& a, const std::array<float, 136>& b) {
    double s = 0.0;
    for (int j = 0; j < 136; ++j) { double d = double(a[j]) - double(b[j]); s += d * d; }
    return float(std::sqrt(s));
}

struct TnfItem {
    int contig_idx;
    int win_start, win_end;
    float weight, gc;
    std::array<float, 136> clr;
};

struct TwoMeansOut {
    float var = 0.0f, dist = 0.0f, r2 = 0.0f, minor_frac = 0.0f, gc_gap = 0.0f, gc_std = 0.0f, gc_iqr = 0.0f;
    std::vector<uint8_t> lab;
};

static TwoMeansOut run_weighted_2means_136(const std::vector<TnfItem>& items, uint64_t seed) {
    TwoMeansOut out;
    const int nw = (int)items.size();
    if (nw < 2) return out;

    double tot_w = 0.0, gc_m = 0.0;
    std::vector<float> gcs; gcs.reserve(nw);
    for (const auto& w : items) { tot_w += w.weight; gc_m += w.weight * w.gc; gcs.push_back(w.gc); }
    gc_m /= std::max(tot_w, 1.0);
    double gc_v = 0.0;
    for (const auto& w : items) gc_v += w.weight * (w.gc - gc_m) * (w.gc - gc_m);
    out.gc_std = float(std::sqrt(gc_v / std::max(tot_w, 1.0)));
    std::sort(gcs.begin(), gcs.end());
    out.gc_iqr = gcs[(size_t)(0.9 * (nw - 1))] - gcs[(size_t)(0.1 * (nw - 1))];

    std::array<double, 136> mean{};
    for (const auto& w : items) for (int j = 0; j < 136; ++j) mean[j] += w.weight * w.clr[j];
    for (int j = 0; j < 136; ++j) mean[j] /= std::max(tot_w, 1.0);

    double sst = 0.0;
    for (const auto& w : items) {
        double d2 = 0.0;
        for (int j = 0; j < 136; ++j) { double x = w.clr[j] - mean[j]; d2 += x * x; }
        sst += w.weight * d2;
    }
    out.var = float(sst / std::max(tot_w, 1.0));
    if (nw < 3 || sst < 1e-9) return out;

    std::vector<int> sub_idx;
    if (nw <= 300) { sub_idx.resize(nw); std::iota(sub_idx.begin(), sub_idx.end(), 0); }
    else { sub_idx.reserve(300); for (int k = 0; k < 300; ++k) sub_idx.push_back((int)((int64_t)k * nw / 300)); }

    uint64_t rng_s = seed ? seed : 0x9e3779b97f4a7c15ULL;
    auto next_rand = [&](int hi) -> int {
        rng_s = spur_mix64(rng_s);
        return hi > 0 ? static_cast<int>(rng_s % static_cast<uint64_t>(hi)) : 0;
    };

    std::array<double, 136> bestC0{}, bestC1{};
    double best_ss = 1e300;
    bool found = false;

    for (int t = 0; t < 3; ++t) {
        std::array<double, 136> C0{}, C1{};
        if (t == 0) {
            int ia = sub_idx[0]; double da = -1.0;
            for (int idx : sub_idx) {
                double d = 0.0; for (int j = 0; j < 136; ++j) { double x = items[idx].clr[j] - mean[j]; d += x * x; }
                if (d > da) { da = d; ia = idx; }
            }
            int ib = sub_idx[0]; double db = -1.0;
            for (int idx : sub_idx) {
                double d = 0.0; for (int j = 0; j < 136; ++j) { double x = items[idx].clr[j] - items[ia].clr[j]; d += x * x; }
                if (d > db) { db = d; ib = idx; }
            }
            for (int j = 0; j < 136; ++j) { C0[j] = items[ia].clr[j]; C1[j] = items[ib].clr[j]; }
        } else {
            int r0 = next_rand((int)sub_idx.size());
            int r1 = next_rand((int)sub_idx.size() - 1);
            if (r1 >= r0) ++r1;
            for (int j = 0; j < 136; ++j) { C0[j] = items[sub_idx[r0]].clr[j]; C1[j] = items[sub_idx[r1]].clr[j]; }
        }
        for (int it = 0; it < 16; ++it) {
            double w0 = 0.0, w1 = 0.0;
            std::array<double, 136> nC0{}, nC1{};
            for (int idx : sub_idx) {
                const auto& w = items[idx];
                double d0 = 0.0, d1 = 0.0;
                for (int j = 0; j < 136; ++j) {
                    double a = w.clr[j] - C0[j], b = w.clr[j] - C1[j];
                    d0 += a * a; d1 += b * b;
                }
                if (d0 <= d1) { w0 += w.weight; for (int j = 0; j < 136; ++j) nC0[j] += w.weight * w.clr[j]; }
                else          { w1 += w.weight; for (int j = 0; j < 136; ++j) nC1[j] += w.weight * w.clr[j]; }
            }
            if (w0 <= 0.0 || w1 <= 0.0) break;
            double mv = 0.0;
            for (int j = 0; j < 136; ++j) {
                nC0[j] /= w0; nC1[j] /= w1;
                mv += std::abs(nC0[j] - C0[j]) + std::abs(nC1[j] - C1[j]);
            }
            C0 = nC0; C1 = nC1;
            if (mv < 1e-4) break;
        }
        double ss = 0.0, w0 = 0.0, w1 = 0.0;
        for (int idx : sub_idx) {
            const auto& w = items[idx];
            double d0 = 0.0, d1 = 0.0;
            for (int j = 0; j < 136; ++j) {
                double a = w.clr[j] - C0[j], b = w.clr[j] - C1[j];
                d0 += a * a; d1 += b * b;
            }
            if (d0 <= d1) { ss += w.weight * d0; w0 += w.weight; }
            else          { ss += w.weight * d1; w1 += w.weight; }
        }
        if (w0 > 0.0 && w1 > 0.0 && ss < best_ss) { best_ss = ss; bestC0 = C0; bestC1 = C1; found = true; }
    }
    if (!found) return out;

    out.lab.assign(nw, 0);
    double w0 = 0.0, w1 = 0.0, gc0 = 0.0, gc1 = 0.0, ssw = 0.0;
    for (int i = 0; i < nw; ++i) {
        const auto& w = items[i];
        double d0 = 0.0, d1 = 0.0;
        for (int j = 0; j < 136; ++j) {
            double a = w.clr[j] - bestC0[j], b = w.clr[j] - bestC1[j];
            d0 += a * a; d1 += b * b;
        }
        if (d0 <= d1) { out.lab[i] = 0; w0 += w.weight; gc0 += w.weight * w.gc; ssw += w.weight * d0; }
        else          { out.lab[i] = 1; w1 += w.weight; gc1 += w.weight * w.gc; ssw += w.weight * d1; }
    }
    if (w0 <= 0.0 || w1 <= 0.0) return out;
    double cdist2 = 0.0;
    for (int j = 0; j < 136; ++j) { double x = bestC0[j] - bestC1[j]; cdist2 += x * x; }
    out.dist = float(std::sqrt(cdist2));
    out.r2 = float(std::clamp(1.0 - ssw / std::max(sst, 1e-9), 0.0, 1.0));
    out.minor_frac = float(std::min(w0, w1) / (w0 + w1));
    out.gc_gap = float(std::abs(gc0 / w0 - gc1 / w1));
    return out;
}

struct BinTnfStats {
    float gc_std = 0.0f, gc_iqr = 0.0f;
    float win_var = 0.0f, win_dist = 0.0f, win_r2 = 0.0f, win_minor = 0.0f, win_gc_gap = 0.0f, win_scg_split = 0.0f;
    float ctg_var = 0.0f, ctg_dist = 0.0f, ctg_r2 = 0.0f, ctg_minor = 0.0f, ctg_gc_gap = 0.0f, ctg_scg_split = 0.0f;
    float out_bp_30 = 0.0f, out_bp_40 = 0.0f, out_bp_50 = 0.0f, max_ctg_dist = 0.0f;
    float dup_scg_tnf_mean = 0.0f, dup_scg_tnf_max = 0.0f, dup_scg_same_ctg = 0.0f;
};

static BinTnfStats compute_tnf_coherence(const std::vector<ContigRec>& contigs, const std::vector<MarkerHit>& hits, uint64_t bin_hash) {
    BinTnfStats st;
    const auto& canon = get_canon4();
    const int NC = (int)contigs.size();
    std::array<double, 136> bin_cnt{};
    std::vector<TnfItem> wins, ctgs;
    std::vector<std::array<float, 136>> ctg_clr_all(NC);
    std::vector<uint8_t> ctg_clr_valid(NC, 0);
    constexpr int WIN = 10000;

    for (int ci = 0; ci < NC; ++ci) {
        const auto& dna = contigs[ci].dna;
        const int L = (int)dna.size();
        std::array<double, 136> cc{};
        int c_gc = 0, c_at = 0;
        if (L < 2000) {
            uint32_t code = 0; int vr = 0;
            for (int p = 0; p < L; ++p) {
                uint8_t b = dna[p];
                if (b == 1 || b == 2) ++c_gc; else if (b == 0 || b == 3) ++c_at;
                if (b < 4) { code = ((code << 2) | b) & 255u; if (++vr >= 4) { uint8_t id = canon.map[code]; cc[id] += 1.0; bin_cnt[id] += 1.0; } }
                else { vr = 0; code = 0; }
            }
        } else {
            int n_w = (L < 15000) ? 1 : ((L + WIN / 2) / WIN);
            for (int wi = 0; wi < n_w; ++wi) {
                int s = (n_w == 1) ? 0 : wi * WIN;
                int e = (wi + 1 == n_w) ? L : std::min(L, (wi + 1) * WIN);
                if (e - s < 2000) continue;
                std::array<double, 136> wc{};
                uint32_t code = 0; int vr = 0, gc_c = 0, at_c = 0;
                for (int p = s; p < e; ++p) {
                    uint8_t b = dna[p];
                    if (b == 1 || b == 2) ++gc_c; else if (b == 0 || b == 3) ++at_c;
                    if (b < 4) {
                        code = ((code << 2) | b) & 255u;
                        if (++vr >= 4) { uint8_t id = canon.map[code]; wc[id] += 1.0; cc[id] += 1.0; bin_cnt[id] += 1.0; }
                    } else { vr = 0; code = 0; }
                }
                c_gc += gc_c; c_at += at_c;
                if (gc_c + at_c < 1000) continue;
                TnfItem wt{ci, s, e, float(e - s), float(gc_c) / float(gc_c + at_c), {}};
                double m = 0.0;
                for (int j = 0; j < 136; ++j) { wt.clr[j] = float(std::log(wc[j] + 0.5)); m += wt.clr[j]; }
                m /= 136.0;
                for (int j = 0; j < 136; ++j) wt.clr[j] -= float(m);
                wins.push_back(wt);
            }
        }
        if (c_gc + c_at >= 1000) {
            double cm = 0.0;
            for (int j = 0; j < 136; ++j) { ctg_clr_all[ci][j] = float(std::log(cc[j] + 0.5)); cm += ctg_clr_all[ci][j]; }
            cm /= 136.0;
            for (int j = 0; j < 136; ++j) ctg_clr_all[ci][j] -= float(cm);
            ctg_clr_valid[ci] = 1;
            if (L >= 2500) ctgs.push_back({ci, 0, L, float(L), float(c_gc) / float(c_gc + c_at), ctg_clr_all[ci]});
        }
    }

    std::array<float, 136> bin_clr{};
    double bm = 0.0;
    for (int j = 0; j < 136; ++j) { bin_clr[j] = float(std::log(bin_cnt[j] + 0.5)); bm += bin_clr[j]; }
    bm /= 136.0;
    for (int j = 0; j < 136; ++j) bin_clr[j] -= float(bm);

    auto wm = run_weighted_2means_136(wins, bin_hash ^ 0x1234abcd5678ef90ULL);
    st.gc_std = wm.gc_std; st.gc_iqr = wm.gc_iqr;
    st.win_var = wm.var; st.win_dist = wm.dist; st.win_r2 = wm.r2;
    st.win_minor = wm.minor_frac; st.win_gc_gap = wm.gc_gap;

    if (!wm.lab.empty()) {
        std::unordered_map<int, std::vector<int>> c2w;
        for (int i = 0; i < (int)wins.size(); ++i) c2w[wins[i].contig_idx].push_back(i);
        std::unordered_map<int, uint8_t> hmask;
        std::unordered_map<int, int> hcnt;
        for (const auto& h : hits) {
            if (h.is_edge_partial) continue;
            hcnt[h.hmm_id]++;
            auto it = c2w.find(h.contig_idx);
            if (it == c2w.end()) continue;
            int mid = (h.dna_start + h.dna_end) / 2;
            int bwi = it->second[0];
            for (int wi : it->second) if (mid >= wins[wi].win_start && mid < wins[wi].win_end) { bwi = wi; break; }
            hmask[h.hmm_id] |= (1u << wm.lab[bwi]);
        }
        int nd = 0, ns = 0;
        for (const auto& kv : hcnt) if (kv.second >= 2) { ++nd; if (hmask[kv.first] == 3u) ++ns; }
        st.win_scg_split = nd > 0 ? float(ns) / float(nd) : 0.0f;
    }

    if (ctgs.size() >= 2) {
        auto cm = run_weighted_2means_136(ctgs, bin_hash ^ 0xfedcba9876543210ULL);
        st.ctg_var = cm.var; st.ctg_dist = cm.dist; st.ctg_r2 = cm.r2;
        st.ctg_minor = cm.minor_frac; st.ctg_gc_gap = cm.gc_gap;
        double tot_cb = 0.0, b30 = 0.0, b40 = 0.0, b50 = 0.0;
        for (const auto& c : ctgs) {
            float d = l2_136(c.clr, bin_clr);
            tot_cb += c.weight;
            if (d > 3.0f) b30 += c.weight;
            if (d > 4.0f) b40 += c.weight;
            if (d > 5.0f) b50 += c.weight;
            if (c.weight >= 10000.0f && d > st.max_ctg_dist) st.max_ctg_dist = d;
        }
        if (tot_cb > 0.0) {
            st.out_bp_30 = float(b30 / tot_cb);
            st.out_bp_40 = float(b40 / tot_cb);
            st.out_bp_50 = float(b50 / tot_cb);
        }
        if (!cm.lab.empty()) {
            std::unordered_map<int, uint8_t> c2lab;
            for (int i = 0; i < (int)ctgs.size(); ++i) c2lab[ctgs[i].contig_idx] = cm.lab[i];
            std::unordered_map<int, uint8_t> hmask;
            std::unordered_map<int, int> hcnt;
            for (const auto& h : hits) {
                if (h.is_edge_partial) continue;
                hcnt[h.hmm_id]++;
                auto it = c2lab.find(h.contig_idx);
                if (it != c2lab.end()) hmask[h.hmm_id] |= (1u << it->second);
            }
            int nd = 0, ns = 0;
            for (const auto& kv : hcnt) if (kv.second >= 2) { ++nd; if (hmask[kv.first] == 3u) ++ns; }
            st.ctg_scg_split = nd > 0 ? float(ns) / float(nd) : 0.0f;
        }
    }

    std::unordered_map<int, std::vector<int>> hmm_ctgs;
    for (const auto& h : hits) if (!h.is_edge_partial) hmm_ctgs[h.hmm_id].push_back(h.contig_idx);
    double d_sum = 0.0; float d_max = 0.0f; int n_pairs = 0, n_same = 0;
    for (const auto& kv : hmm_ctgs) {
        const auto& cs = kv.second;
        int m = (int)cs.size();
        if (m < 2) continue;
        for (int a = 0; a < m && a < 6; ++a) {
            for (int b = a + 1; b < m && b < 6; ++b) {
                int ca = cs[a], cb = cs[b];
                if (ca == cb) { ++n_same; ++n_pairs; }
                else if (ctg_clr_valid[ca] && ctg_clr_valid[cb]) {
                    float d = l2_136(ctg_clr_all[ca], ctg_clr_all[cb]);
                    d_sum += d; if (d > d_max) d_max = d; ++n_pairs;
                }
            }
        }
    }
    if (n_pairs > 0) {
        st.dup_scg_tnf_mean = float(d_sum / n_pairs);
        st.dup_scg_tnf_max  = d_max;
        st.dup_scg_same_ctg = float(n_same) / float(n_pairs);
    }
    return st;
}

struct BinEvalOut {
    std::string bin_id;
    size_t total_bp = 0, n_contigs = 0, n50 = 0, max_ctg = 0, cds_count = 0;
    float gc_pct = 0.0f;
    float coding_density = 0.0f;
    float avg_gene_len = 0.0f;
    int genetic_code = 11;
    std::string domain = "Bacteria";

    float raw_eff_scg_comp = 0.0f;
    float raw_true_scg_cont = 0.0f;

    float bc_comp = 0.0f;
    float bc_cont = 0.0f;
    float cm2_comp = 0.0f;
    float cm2_cont = 0.0f;
    float uncert_comp = 0.0f;
    float uncert_cont = 0.0f;

    int ko_unique = 0;
    float k21_dup_frac = 0.0f;
    SpurPileupResult spur_pileup;
    SpurDepthResult spur_depth;
    std::string notes = "None";

    std::array<float, N_SEQ_FEATURES> feat{};
};

struct CodePassData {
    int gcode = 11;
    float total_hmm_bits = 0.0f;
    int total_ko_hits = 0;
    std::vector<MarkerHit> all_hits;
    std::vector<uint16_t> ko_counts;
    std::array<uint64_t, 20> aa20_cnt{};
    uint64_t aa20_tot = 0;
    std::vector<int> orf_lens;
};

static CodePassData run_translation_and_scan(
    int gcode,
    const std::vector<ContigRec>& contigs,
    const std::vector<HmmProfile>& hmms,
    const SeedIndex4& sidx,
    const KoSketchDB& ko_db,
    std::vector<uint8_t>& aa_buf,
    std::vector<uint8_t>& cur_aa,
    std::vector<OrfSpan>& orfs,
    std::vector<uint8_t>& msv_dp,
    ForwardWorkspace& fws,
    std::vector<uint16_t>& ko_scratch
) {
    CodePassData d;
    d.gcode = gcode;
    d.ko_counts.assign(std::max<uint32_t>(2048, ko_db.n_kos), 0);
    std::vector<MarkerHit> c_hits;

    for (int ci = 0; ci < (int)contigs.size(); ++ci) {
        const auto& rec = contigs[ci];
        const int L = (int)rec.dna.size();
        if (L < 300) continue;
        extract_6frame_orfs(rec.dna.data(), L, gcode, 35, 20, aa_buf, orfs, cur_aa);
        c_hits.clear();
        scan_orf_set_hmm(ci, aa_buf, orfs, hmms, sidx, msv_dp, fws, c_hits);
        for (const auto& h : c_hits) {
            if (!h.is_edge_partial) d.total_hmm_bits += h.score;
            d.all_hits.push_back(h);
        }

        // Zero-DIAMOND KO-Sketch scan + ORF/AA20 stats on the same L1/L2-hot translated ORFs!
        for (const auto& o : orfs) {
            const uint8_t* ptr = aa_buf.data() + o.seq_off;
            if (o.aa_len >= 40 && ko_db.loaded) {
                int kid = ko_db.scan_orf_aa(ptr, o.aa_len, ko_scratch);
                if (kid >= 0 && kid < (int)d.ko_counts.size()) {
                    if (d.ko_counts[kid] < 60000) d.ko_counts[kid]++;
                    d.total_ko_hits++;
                }
            }
            if (o.aa_len >= 55) {
                d.orf_lens.push_back(o.aa_len);
                for (int k = 0; k < o.aa_len; ++k) {
                    uint8_t a = ptr[k];
                    if (a < 20) { d.aa20_cnt[a]++; d.aa20_tot++; }
                }
            }
        }
    }
    return d;
}

static void evaluate_one_bin(
    const std::string& bin_id,
    const std::string& fasta_path,
    const std::vector<HmmProfile>& hmms,
    const SeedIndex4& sidx,
    const KoSketchDB& ko_db,
    const ExternalPileupDepthBank& ext_bank,
    const BetterCheckModelBundle& model_bundle,
    bool do_predict,
    BinEvalOut& out
) {
    out.bin_id = bin_id;
    auto contigs = read_bin_fasta_canonical(fasta_path);
    out.n_contigs = contigs.size();
    if (contigs.empty()) return;

    size_t tot_bp = 0, bp_ge10k = 0, bp_ge100k = 0, gc_bp = 0, acgt_bp = 0, n_bp = 0;
    std::vector<size_t> lens;
    std::vector<std::vector<uint8_t>> ctg_dna_vecs;
    lens.reserve(contigs.size());
    ctg_dna_vecs.reserve(contigs.size());
    uint64_t bin_hash = 0xcbf29ce484222325ULL;

    for (const auto& c : contigs) {
        size_t L = c.dna.size();
        tot_bp += L;
        lens.push_back(L);
        ctg_dna_vecs.push_back(c.dna);
        if (L >= 10000) bp_ge10k += L;
        if (L >= 100000) bp_ge100k += L;
        bin_hash ^= c.hash + 0x9e3779b97f4a7c15ULL + (bin_hash << 6) + (bin_hash >> 2);
        for (uint8_t b : c.dna) {
            if (b == 1 || b == 2) { ++gc_bp; ++acgt_bp; }
            else if (b == 0 || b == 3) ++acgt_bp;
            else ++n_bp;
        }
    }
    std::sort(lens.begin(), lens.end(), std::greater<size_t>());
    size_t acc_bp = 0, n50 = lens.back();
    for (size_t l : lens) { acc_bp += l; if (acc_bp * 2 >= tot_bp) { n50 = l; break; } }

    out.total_bp = tot_bp;
    out.n50 = n50;
    out.max_ctg = lens.front();
    float gc_frac = acgt_bp > 0 ? float(gc_bp) / float(acgt_bp) : 0.5f;
    out.gc_pct = gc_frac * 100.0f;

    std::vector<uint8_t> cov_buf, aa_buf, cur_aa, msv_dp;
    cur_aa.reserve(512);
    std::vector<OrfSpan> orfs;
    std::vector<uint16_t> ko_scratch;
    ko_scratch.reserve(128);
    ForwardWorkspace fws;

    // 1. Multi-Genetic-Code Physics + HMM/KO-Sketch Tournament (Codes 11, 4, 25, 15)
    BinCodePhysics phys = analyze_bin_code_physics(ctg_dna_vecs, cov_buf);
    CodePassData best_pass = run_translation_and_scan(11, contigs, hmms, sidx, ko_db, aa_buf, cur_aa, orfs, msv_dp, fws, ko_scratch);
    float eff_cov = phys.cov11;

    auto combined_ev_score = [](const CodePassData& p) -> double {
        return double(p.total_hmm_bits) + 6.0 * double(p.total_ko_hits);
    };

    if (phys.candidate_tga_recoded && phys.cov_tga - phys.cov11 >= 0.075f) {
        CodePassData p4  = run_translation_and_scan(4,  contigs, hmms, sidx, ko_db, aa_buf, cur_aa, orfs, msv_dp, fws, ko_scratch);
        CodePassData p25 = run_translation_and_scan(25, contigs, hmms, sidx, ko_db, aa_buf, cur_aa, orfs, msv_dp, fws, ko_scratch);
        double s11 = combined_ev_score(best_pass);
        double s4  = combined_ev_score(p4);
        double s25 = combined_ev_score(p25) + (phys.tga_per_kb_orf >= 11.0f ? 25.0 : 0.0); // Gly abundance tie-breaker
        if (std::max(s4, s25) > s11 * 1.04 + 35.0 || (phys.cov_tga - phys.cov11 >= 0.16f && std::max(s4, s25) >= s11 + 10.0)) {
            if (s25 > s4 + 8.0) {
                best_pass = std::move(p25);
            } else {
                best_pass = std::move(p4);
            }
            eff_cov = phys.cov_tga;
        }
    } else if (phys.candidate_t15_recoded) {
        CodePassData p15 = run_translation_and_scan(15, contigs, hmms, sidx, ko_db, aa_buf, cur_aa, orfs, msv_dp, fws, ko_scratch);
        double s11 = combined_ev_score(best_pass);
        double s15 = combined_ev_score(p15);
        if (s15 > s11 + 20.0 || (phys.cov15 - phys.cov11 >= 0.15f && s15 >= s11 - 5.0)) {
            best_pass = std::move(p15);
            eff_cov = phys.cov15;
        }
    }

    out.genetic_code = best_pass.gcode;
    out.coding_density = eff_cov;
    out.cds_count = best_pass.orf_lens.size();

    // 2. Split-Gene-Aware SCG Analysis & Streamlined CPR/DPANN Core Index
    const int H = (int)hmms.size();
    std::vector<std::vector<int>> full_by_hmm(H), edge_by_hmm(H);
    double sum_bits = 0.0, sum_ratio = 0.0, sum_lratio = 0.0;
    int n_full_hits = 0;

    for (int i = 0; i < (int)best_pass.all_hits.size(); ++i) {
        const auto& h = best_pass.all_hits[i];
        if (!h.is_edge_partial) {
            full_by_hmm[h.hmm_id].push_back(i);
            sum_bits += h.score;
            sum_ratio += h.score / std::max(1.0f, hmms[h.hmm_id].cutoff_seq);
            sum_lratio += float(h.orf_aa_len) / float(std::max(1, h.hmm_L));
            ++n_full_hits;
        } else {
            edge_by_hmm[h.hmm_id].push_back(i);
        }
    }

    int bac_full_u = 0, bac_edge_only_u = 0, bac_raw_dup = 0, bac_true_ov_dup = 0, bac_split_disj = 0, bac_m2 = 0, bac_m3 = 0;
    int arc_full_u = 0, arc_edge_only_u = 0, arc_raw_dup = 0, arc_true_ov_dup = 0, arc_split_disj = 0, arc_m2 = 0;
    int core_bac_tot = 0, core_bac_hit = 0, core_arc_tot = 0, core_arc_hit = 0;

    double jacc_sum = 0.0;
    float jacc_min = 1.0f;
    int n_ov_pairs = 0, n_strain_ge65 = 0, n_chim_lt45 = 0;
    std::array<float, N_SCG_MARKERS> marker_state{};

    for (int h = 0; h < H; ++h) {
        bool is_bac = (hmms[h].set_name == "bac" || hmms[h].set_name == "both");
        bool is_arc = (hmms[h].set_name == "ar"  || hmms[h].set_name == "both");
        if (hmms[h].is_universal_core) {
            if (is_bac) core_bac_tot++;
            if (is_arc) core_arc_tot++;
        }

        const auto& fidxs = full_by_hmm[h];
        const int cf = (int)fidxs.size();
        const int ce = (int)edge_by_hmm[h].size();

        if (cf == 0) {
            if (ce > 0) {
                if (is_bac) bac_edge_only_u++;
                if (is_arc) arc_edge_only_u++;
                if (hmms[h].is_universal_core) {
                    if (is_bac) core_bac_hit++;
                    if (is_arc) core_arc_hit++;
                }
                if (h < N_SCG_MARKERS) marker_state[h] = 0.75f;
            }
            continue;
        }

        if (hmms[h].is_universal_core) {
            if (is_bac) core_bac_hit++;
            if (is_arc) core_arc_hit++;
        }

        // Separate disjoint split-gene fragments on profile [0..L] from true overlapping duplicates!
        int true_extra_ov = 0;
        int split_disj = 0;
        if (cf >= 2) {
            // Greedily pack non-overlapping profile intervals (< 22% overlap of shorter interval = split gene!)
            std::vector<int> sorted_f = fidxs;
            std::sort(sorted_f.begin(), sorted_f.end(), [&](int ia, int ib) {
                return best_pass.all_hits[ia].score > best_pass.all_hits[ib].score;
            });
            std::vector<std::pair<int, int>> primary_spans;
            primary_spans.push_back({best_pass.all_hits[sorted_f[0]].hmm_start, best_pass.all_hits[sorted_f[0]].hmm_end});

            for (int k = 1; k < cf; ++k) {
                const auto& hk = best_pass.all_hits[sorted_f[k]];
                int s2 = hk.hmm_start, e2 = hk.hmm_end;
                int len2 = std::max(10, e2 - s2);
                bool overlaps_primary = false;
                for (const auto& sp : primary_spans) {
                    int ov = std::min(sp.second, e2) - std::max(sp.first, s2);
                    int len1 = std::max(10, sp.second - sp.first);
                    if (ov > 0 && float(ov) >= 0.22f * float(std::min(len1, len2))) {
                        overlaps_primary = true;
                        break;
                    }
                }
                if (overlaps_primary) {
                    true_extra_ov++;
                } else {
                    split_disj++;
                    primary_spans.push_back({s2, e2});
                }
            }

            // Compute AA 4-mer Jaccard ONLY on genuinely overlapping duplicated pairs!
            float min_j_h = 1.0f, max_j_h = 0.0f;
            bool any_ov_pair = false;
            for (int a = 0; a < cf && a < 6; ++a) {
                for (int b = a + 1; b < cf && b < 6; ++b) {
                    const auto& ha = best_pass.all_hits[fidxs[a]];
                    const auto& hb = best_pass.all_hits[fidxs[b]];
                    int ov = std::min(ha.hmm_end, hb.hmm_end) - std::max(ha.hmm_start, hb.hmm_start);
                    int min_l = std::max(10, std::min(ha.hmm_end - ha.hmm_start, hb.hmm_end - hb.hmm_start));
                    if (ov > 0 && float(ov) >= 0.22f * float(min_l)) {
                        float jc = sorted_jaccard_u32(ha.aa4mers, hb.aa4mers);
                        jacc_sum += jc;
                        n_ov_pairs++;
                        any_ov_pair = true;
                        if (jc < jacc_min) jacc_min = jc;
                        if (jc < min_j_h) min_j_h = jc;
                        if (jc > max_j_h) max_j_h = jc;
                    }
                }
            }
            if (any_ov_pair) {
                if (max_j_h >= 0.65f) n_strain_ge65++;
                if (min_j_h < 0.45f)  n_chim_lt45++;
            }
        }

        if (is_bac) {
            bac_full_u++;
            bac_raw_dup += (cf - 1);
            bac_true_ov_dup += true_extra_ov;
            bac_split_disj += split_disj;
            if (true_extra_ov >= 1) bac_m2++;
            if (true_extra_ov >= 2) bac_m3++;
        }
        if (is_arc) {
            arc_full_u++;
            arc_raw_dup += (cf - 1);
            arc_true_ov_dup += true_extra_ov;
            arc_split_disj += split_disj;
            if (true_extra_ov >= 1) arc_m2++;
        }
        if (h < N_SCG_MARKERS) {
            marker_state[h] = float(std::min(4, 1 + true_extra_ov));
        }
    }

    float bac_full_uf = bac_full_u / 120.0f;
    float bac_eff_uf  = std::min(1.0f, (bac_full_u + 0.80f * bac_edge_only_u) / 120.0f);
    float bac_raw_df  = bac_raw_dup / 120.0f;
    float bac_true_df = bac_true_ov_dup / 120.0f;
    float bac_split_f = bac_split_disj / 120.0f;
    float bac_m2f     = bac_m2 / 120.0f;
    float bac_m3f     = bac_m3 / 120.0f;

    float arc_full_uf = arc_full_u / 53.0f;
    float arc_eff_uf  = std::min(1.0f, (arc_full_u + 0.80f * arc_edge_only_u) / 53.0f);
    float arc_raw_df  = arc_raw_dup / 53.0f;
    float arc_true_df = arc_true_ov_dup / 53.0f;
    float arc_split_f = arc_split_disj / 53.0f;
    float arc_m2f     = arc_m2 / 53.0f;

    bool is_arc_dom = (arc_eff_uf > bac_eff_uf + 0.08f);
    out.domain = is_arc_dom ? "Archaea" : "Bacteria";

    float best_full_uf = is_arc_dom ? arc_full_uf : bac_full_uf;
    float best_eff_uf  = is_arc_dom ? arc_eff_uf  : bac_eff_uf;
    float best_true_df = is_arc_dom ? arc_true_df : bac_true_df;
    float best_raw_df  = is_arc_dom ? arc_raw_df  : bac_raw_df;
    float best_m2f     = is_arc_dom ? arc_m2f     : bac_m2f;
    float core_univ_uf = is_arc_dom
        ? (float(core_arc_hit) / float(std::max(1, core_arc_tot)))
        : (float(core_bac_hit) / float(std::max(1, core_bac_tot)));

    float bp_mb_prelim = float(tot_bp) / 1e6f;
    float core_markers_per_mb = float(is_arc_dom ? core_arc_hit : core_bac_hit) / std::max(0.08f, bp_mb_prelim);
    out.raw_eff_scg_comp = std::clamp(best_eff_uf * 100.0f, 0.0f, 100.0f);
    out.raw_true_scg_cont = best_true_df * 100.0f;

    // 3. Compositional CLR-TNF Coherence + Intra-Bin k=21 Strain Multiplicity + KO-Sketch Summary
    auto tnf_st = compute_tnf_coherence(contigs, best_pass.all_hits, bin_hash);
    auto k21_st = scan_intra_bin_k21(ctg_dna_vecs, tot_bp);
    auto ko_st  = ko_db.summarize_counts(best_pass.ko_counts);
    out.ko_unique = ko_st.unique_kos;
    out.k21_dup_frac = k21_st.cross_ctg_dup_frac;

    // 4. ORF Length & AA20 Entropy
    float mean_orf = 0.0f, med_orf = 0.0f, p90_orf = 0.0f, frac_short = 0.0f;
    if (!best_pass.orf_lens.empty()) {
        std::sort(best_pass.orf_lens.begin(), best_pass.orf_lens.end());
        double s = 0.0; int nsh = 0;
        for (int l : best_pass.orf_lens) { s += l; if (l <= 100) ++nsh; }
        mean_orf = float(s / best_pass.orf_lens.size());
        med_orf  = float(best_pass.orf_lens[best_pass.orf_lens.size() / 2]);
        p90_orf  = float(best_pass.orf_lens[(size_t)(0.9 * (best_pass.orf_lens.size() - 1))]);
        frac_short = float(nsh) / float(best_pass.orf_lens.size());
    }
    out.avg_gene_len = mean_orf;

    float aa_ent = 0.0f;
    std::array<float, 20> aa_f{};
    if (best_pass.aa20_tot > 0) {
        for (int a = 0; a < 20; ++a) {
            aa_f[a] = float(best_pass.aa20_cnt[a]) / float(best_pass.aa20_tot);
            if (aa_f[a] > 1e-9f) aa_ent -= aa_f[a] * std::log2(aa_f[a]);
        }
    }

    // 5. Populate 402-dim Deterministic Sequence Feature Vector
    auto& f = out.feat;
    f.fill(0.0f);
    float bp_mb = float(tot_bp) / 1e6f;
    int idx = 0;

    // Block 1: Assembly (12)
    f[idx++] = std::log10(float(tot_bp) + 1.0f);
    f[idx++] = bp_mb;
    f[idx++] = std::log10(float(contigs.size()) + 1.0f);
    f[idx++] = std::log10(float(n50) + 1.0f);
    f[idx++] = std::log10(float(out.max_ctg) + 1.0f);
    f[idx++] = float(n50) / float(std::max<size_t>(1, tot_bp));
    f[idx++] = gc_frac;
    f[idx++] = tnf_st.gc_std;
    f[idx++] = tnf_st.gc_iqr;
    f[idx++] = float(bp_ge10k) / float(std::max<size_t>(1, tot_bp));
    f[idx++] = float(bp_ge100k) / float(std::max<size_t>(1, tot_bp));
    f[idx++] = float(n_bp) / float(std::max<size_t>(1, tot_bp));

    // Block 2: Multi-Code Physics + ORF + AA20 (35)
    f[idx++] = (out.genetic_code == 4)  ? 1.0f : 0.0f;
    f[idx++] = (out.genetic_code == 25) ? 1.0f : 0.0f;
    f[idx++] = (out.genetic_code == 15) ? 1.0f : 0.0f;
    f[idx++] = phys.cov11;
    f[idx++] = phys.cov_tga;
    f[idx++] = phys.cov15;
    f[idx++] = phys.tga_per_kb_orf;
    f[idx++] = phys.tag_per_kb_orf;
    f[idx++] = eff_cov;
    f[idx++] = mean_orf;
    f[idx++] = med_orf;
    f[idx++] = p90_orf;
    f[idx++] = float(best_pass.orf_lens.size()) / std::max(bp_mb, 0.01f);
    f[idx++] = frac_short;
    f[idx++] = aa_ent;
    for (int a = 0; a < 20; ++a) f[idx++] = aa_f[a];

    // Block 3: Split-Aware SCG + Streamlined CPR/DPANN Core + Homologous Dup Divergence (31)
    f[idx++] = bac_full_uf;
    f[idx++] = bac_eff_uf;
    f[idx++] = bac_raw_df;
    f[idx++] = bac_true_df;
    f[idx++] = bac_split_f;
    f[idx++] = bac_m2f;
    f[idx++] = bac_m3f;
    f[idx++] = arc_full_uf;
    f[idx++] = arc_eff_uf;
    f[idx++] = arc_raw_df;
    f[idx++] = arc_true_df;
    f[idx++] = arc_split_f;
    f[idx++] = arc_m2f;
    f[idx++] = is_arc_dom ? 1.0f : 0.0f;
    f[idx++] = best_full_uf;
    f[idx++] = best_eff_uf;
    f[idx++] = best_true_df;
    f[idx++] = best_raw_df;
    f[idx++] = best_m2f;
    f[idx++] = core_markers_per_mb;
    f[idx++] = core_univ_uf;
    f[idx++] = core_univ_uf - best_full_uf;
    f[idx++] = core_univ_uf * std::clamp(1.35f - bp_mb, 0.0f, 1.0f);
    f[idx++] = bp_mb / std::max(best_eff_uf, 0.05f);
    float nh_f = std::max(1.0f, float(n_full_hits));
    f[idx++] = float(sum_bits / nh_f);
    f[idx++] = float(sum_ratio / nh_f);
    f[idx++] = float(sum_lratio / nh_f);
    f[idx++] = n_ov_pairs > 0 ? float(jacc_sum / n_ov_pairs) : 1.0f;
    f[idx++] = n_ov_pairs > 0 ? jacc_min : 1.0f;
    f[idx++] = float(n_strain_ge65);
    f[idx++] = float(n_chim_lt45);

    // Block 4: CLR-TNF + Intra-Bin k=21 Strain Multiplicity (22)
    f[idx++] = tnf_st.win_var;
    f[idx++] = tnf_st.win_dist;
    f[idx++] = tnf_st.win_r2;
    f[idx++] = tnf_st.win_minor;
    f[idx++] = tnf_st.win_gc_gap;
    f[idx++] = tnf_st.win_scg_split;
    f[idx++] = tnf_st.ctg_var;
    f[idx++] = tnf_st.ctg_dist;
    f[idx++] = tnf_st.ctg_r2;
    f[idx++] = tnf_st.ctg_minor;
    f[idx++] = tnf_st.ctg_gc_gap;
    f[idx++] = tnf_st.ctg_scg_split;
    f[idx++] = tnf_st.out_bp_30;
    f[idx++] = tnf_st.out_bp_40;
    f[idx++] = tnf_st.out_bp_50;
    f[idx++] = tnf_st.max_ctg_dist;
    f[idx++] = tnf_st.dup_scg_tnf_mean;
    f[idx++] = tnf_st.dup_scg_tnf_max;
    f[idx++] = tnf_st.dup_scg_same_ctg;
    f[idx++] = k21_st.cross_ctg_dup_frac;
    f[idx++] = k21_st.cross_ctg_tri_frac;
    f[idx++] = k21_st.bubble_ctg_bp_frac;

    // Block 5: Zero-DIAMOND KO-Sketch (6 + 64 + 64 = 134)
    f[idx++] = float(ko_st.unique_kos) / 2048.0f;
    f[idx++] = float(ko_st.unique_kos) / std::max(0.05f, bp_mb);
    f[idx++] = float(ko_st.dup_kos) / float(std::max(1, ko_st.unique_kos));
    f[idx++] = float(ko_st.multi_kos) / float(std::max(1, ko_st.unique_kos));
    f[idx++] = ko_st.ko_dup_excess_ratio;
    f[idx++] = (float(ko_st.unique_kos) / 650.0f) / std::max(0.05f, best_eff_uf);
    for (int g = 0; g < 64; ++g) f[idx++] = ko_st.group_comp[g];
    for (int g = 0; g < 64; ++g) f[idx++] = ko_st.group_excess[g];

    // Assert idx == N_BASE_FEATURES (234)
    for (int h = 0; h < N_SCG_MARKERS; ++h) {
        f[N_BASE_FEATURES + h] = marker_state[h];
    }

    // 6. Model Inference (Sequence GBDT Heads + Conspecific 2-Strain Excess-SCG Floor)
    if (do_predict && model_bundle.loaded) {
        auto [cm2_c_delta, u_c] = model_bundle.cm2_comp_res_head.predict_with_uncertainty(f.data());
        auto [cm2_t_log,   u_t] = model_bundle.cm2_cont_log_head.predict_with_uncertainty(f.data());
        double cm2_c = std::clamp(double(out.raw_eff_scg_comp) + cm2_c_delta, 0.0, 100.0);
        double cm2_t = std::max(0.0, std::expm1(std::max(0.0, cm2_t_log)));

        double bc_c = std::clamp(double(out.raw_eff_scg_comp) + model_bundle.true_comp_res_head.predict(f.data()), 0.0, 100.0);
        double bc_t = std::max(0.0, std::expm1(std::max(0.0, model_bundle.true_cont_log_head.predict(f.data()))));
        // When intra-bin k=21 cross-contig multiplicity and homologous AA Jaccard prove an uncollapsed conspecific
        // strain stack (or multi-copy chimera with high overlapping SCG excess), prevent bounded-tree under-prediction!
        if ((k21_st.cross_ctg_dup_frac >= 0.08f && n_strain_ge65 >= 3) || out.raw_true_scg_cont >= 18.0f) {
            bc_t = std::max(bc_t, 0.92 * double(out.raw_true_scg_cont));
        }

        out.cm2_comp = static_cast<float>(cm2_c);
        out.cm2_cont = static_cast<float>(cm2_t);
        out.bc_comp  = static_cast<float>(bc_c);
        out.bc_cont  = static_cast<float>(bc_t);
        out.uncert_comp = static_cast<float>(u_c);
        out.uncert_cont = static_cast<float>(u_t * (cm2_t + 1.0));
    } else {
        out.cm2_comp = out.bc_comp = out.raw_eff_scg_comp;
        out.cm2_cont = out.bc_cont = out.raw_true_scg_cont;
    }

    // 7. Coverage & Read-Pileup SPUR Engine (Collapsed 2-Strain Consensus Stack Detector!)
    // Gate 7: Keep `bc_cont` (`Contamination` in quality_report.tsv) strictly as single-FASTA sequence
    // assembly contamination for 100% fair like-for-like comparison against Stock CheckM2, while reporting
    // read-AF strain heterogeneity (`SPUR_Is_Collapsed`, `SPUR_Minor_AF`, `SPUR_Collapsed_Contam`) separately!
    auto pit = ext_bank.bin_pileups.find(bin_id);
    if (pit != ext_bank.bin_pileups.end()) {
        out.spur_pileup = fit_spur_pileup(pit->second, tot_bp, out.bc_comp);
    }
    auto dit = ext_bank.bin_depths.find(bin_id);
    if (dit != ext_bank.bin_depths.end()) {
        out.spur_depth = fit_spur_depth(dit->second);
    }

    // Populate informative diagnostic note
    std::vector<std::string> flags;
    if (out.genetic_code == 25) flags.push_back("RECODED_CODE25_TGA_GLY");
    else if (out.genetic_code == 15) flags.push_back("RECODED_CODE15_TAG_GLN");
    else if (out.genetic_code == 4)  flags.push_back("RECODED_CODE4_TGA_TRP");
    if (out.spur_pileup.is_collapsed_stack) {
        std::ostringstream oss;
        oss << "SPUR_COLLAPSED_2STRAIN_STACK(maf=" << std::fixed << std::setprecision(2) << out.spur_pileup.est_minor_af << ")";
        flags.push_back(oss.str());
    } else if (k21_st.cross_ctg_dup_frac >= 0.12f && n_strain_ge65 >= 3) {
        flags.push_back("UNCOLLAPSED_CONSPECIFIC_STRAIN_STACK");
    } else if (n_chim_lt45 >= 4 || tnf_st.ctg_scg_split >= 0.35f) {
        flags.push_back("CROSS_CLADE_CHIMERA");
    }
    if (bp_mb <= 1.25f && (core_univ_uf - best_full_uf) >= 0.12f && core_univ_uf >= 0.65f) {
        flags.push_back("STREAMLINED_CPR_DPANN_OR_SYMBIONT");
    }
    if (!flags.empty()) {
        std::string joined = flags[0];
        for (size_t i = 1; i < flags.size(); ++i) joined += ";" + flags[i];
        out.notes = std::move(joined);
    }
}

static std::unordered_set<std::string> read_marker_accs(const std::string& path) {
    std::unordered_set<std::string> s;
    std::ifstream f(path);
    std::string line;
    while (std::getline(f, line)) {
        while (!line.empty() && (line.back() == '\r' || line.back() == '\n' || line.back() == ' ' || line.back() == '\t'))
            line.pop_back();
        auto dot = line.find('.');
        if (dot != std::string::npos) line.resize(dot);
        if (!line.empty()) s.insert(line);
    }
    return s;
}

static bool match_ext(const std::string& fn, const std::string& req_ext) {
    if (!req_ext.empty()) {
        std::string dot_e = (req_ext[0] == '.') ? req_ext : ("." + req_ext);
        return fn.size() > dot_e.size() && fn.compare(fn.size() - dot_e.size(), dot_e.size(), dot_e) == 0;
    }
    for (const char* e : {".fa", ".fna", ".fasta"}) {
        size_t el = std::strlen(e);
        if (fn.size() > el && fn.compare(fn.size() - el, el, e) == 0) return true;
    }
    return false;
}

static std::string strip_ext(const std::string& fn, const std::string& req_ext) {
    if (!req_ext.empty()) {
        std::string dot_e = (req_ext[0] == '.') ? req_ext : ("." + req_ext);
        if (fn.size() > dot_e.size() && fn.compare(fn.size() - dot_e.size(), dot_e.size(), dot_e) == 0)
            return fn.substr(0, fn.size() - dot_e.size());
    }
    for (const char* e : {".fasta", ".fna", ".fa"}) {
        size_t el = std::strlen(e);
        if (fn.size() > el && fn.compare(fn.size() - el, el, e) == 0)
            return fn.substr(0, fn.size() - el);
    }
    return fn;
}

int main(int argc, char** argv) {
    std::string bins_dir, bin_list, out_dir, req_ext;
    std::string data_dir = "./data";
    if (const char* env_dir = std::getenv("BETTERCHECK_DATA_DIR")) {
        if (*env_dir) data_dir = env_dir;
    }
    std::string depth_path, pileup_path, dump_feat_path;
    bool extract_only = false;
    bool checkm2_compat = false;
    int threads = 8;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "predict") continue;
        else if ((a == "-i" || a == "--input" || a == "--bins") && i + 1 < argc) bins_dir = argv[++i];
        else if (a == "--bin-list" && i + 1 < argc) bin_list = argv[++i];
        else if ((a == "-o" || a == "--output-directory" || a == "--out") && i + 1 < argc) out_dir = argv[++i];
        else if ((a == "-x" || a == "--extension") && i + 1 < argc) req_ext = argv[++i];
        else if ((a == "-t" || a == "--threads") && i + 1 < argc) threads = std::stoi(argv[++i]);
        else if (a == "--data-dir" && i + 1 < argc) data_dir = argv[++i];
        else if (a == "--depth" && i + 1 < argc) depth_path = argv[++i];
        else if (a == "--pileup" && i + 1 < argc) pileup_path = argv[++i];
        else if (a == "--dump-features" && i + 1 < argc) dump_feat_path = argv[++i];
        else if (a == "--extract-only") extract_only = true;
        else if (a == "--checkm2-compat") checkm2_compat = true;
        else if (a == "--force") continue;
        else if (a == "-h" || a == "--help") {
            std::cout << "BetterCheck-CPU v1.0 — Clean-Sheet C++20/SIMD Prokaryotic Genome Quality & Strain-Stack Engine\n"
                      << "Usage: bettercheck [predict] -i <BINS_DIR> -o <OUT_DIR> [-x .fa] [-t THREADS]\n"
                      << "                   [--data-dir DIR] [--depth DEPTH.tsv] [--pileup PILEUP.tsv]\n"
                      << "                   [--checkm2-compat] [--extract-only] [--dump-features FEAT.tsv]\n";
            return 0;
        }
    }

    if ((bins_dir.empty() && bin_list.empty()) || out_dir.empty()) {
        std::cerr << "ERROR: --input/--bins and --output-directory/--out are required.\n";
        return 1;
    }
    threads = std::max(1, threads);
    auto t0 = std::chrono::steady_clock::now();
    (void)tables();

    // 1. Load GTDB BAC120 + AR53 Profile-HMMs + 4-mer Seed Index
    auto bac = read_marker_accs(data_dir + "/BAC120_MARKERS.txt");
    auto ar  = read_marker_accs(data_dir + "/AR53_MARKERS.txt");
    std::unordered_map<std::string, std::string> mset;
    for (const auto& m : bac) mset[m] = ar.count(m) ? "both" : "bac";
    for (const auto& m : ar) if (!mset.count(m)) mset[m] = "ar";

    std::vector<HmmProfile> hmms;
    hmms.reserve(168);
    load_hmm_gz(data_dir + "/pfam_markers.hmm.gz", true,  22.0f, mset, hmms);
    load_hmm_gz(data_dir + "/tigr_markers.hmm.gz", false, 22.0f, mset, hmms);
    std::sort(hmms.begin(), hmms.end(), [](const HmmProfile& a, const HmmProfile& b) { return a.acc < b.acc; });
    SeedIndex4 sidx;
    sidx.build(hmms, 10.6f, 380, 2.2f);

    // 2. mmap Zero-DIAMOND KO-Sketch DB (2,048 KOs + 64 KEGG Modules/Pathways)
    KoSketchDB ko_db;
    if (!ko_db.load(data_dir + "/ko_sketch.bin", data_dir + "/kegg_groups_64.tsv")) {
        std::cerr << "WARNING: could not load " << data_dir << "/ko_sketch.bin; running without KO-Sketch.\n";
    }

    // 3. Load Compiled GBDT Bundle & Optional SPUR Depth/Pileup Tables
    BetterCheckModelBundle model_bundle;
    if (!extract_only) {
        if (!model_bundle.load(data_dir + "/bettercheck_models.bin")) {
            std::cerr << "ERROR: cannot load " << data_dir << "/bettercheck_models.bin (use --extract-only to extract training features)\n";
            return 1;
        }
    }

    ExternalPileupDepthBank ext_bank;
    ext_bank.load_depth_tsv(depth_path);
    ext_bank.load_pileup_tsv(pileup_path);
    auto t1 = std::chrono::steady_clock::now();

    // 4. Enumerate Bins & LPT File-Size Schedule Across `threads` Native C++20 Threads
    std::vector<std::pair<std::string, std::string>> jobs;
    if (!bin_list.empty()) {
        std::ifstream bf(bin_list);
        std::string line;
        while (std::getline(bf, line)) {
            if (line.empty() || line[0] == '#') continue;
            std::istringstream iss(line);
            std::string bid, fp;
            if (iss >> bid >> fp) {
                if (bid == "bin_id" || bid == "Name") continue;
                jobs.emplace_back(bid, fp);
            }
        }
    } else {
        for (const auto& ent : fs::directory_iterator(bins_dir)) {
            std::error_code ec;
            if (!fs::is_regular_file(ent.path(), ec)) continue; // follows symlinks cleanly!
            if (fs::file_size(ent.path(), ec) == 0) continue;
            std::string fn = ent.path().filename().string();
            if (!match_ext(fn, req_ext)) continue;
            jobs.emplace_back(strip_ext(fn, req_ext), ent.path().string());
        }
    }
    std::sort(jobs.begin(), jobs.end(), [](const auto& a, const auto& b) { return a.first < b.first; });

    const size_t NB = jobs.size();
    std::vector<BinEvalOut> results(NB);
    std::vector<size_t> lpt_ord(NB);
    std::iota(lpt_ord.begin(), lpt_ord.end(), 0);
    std::sort(lpt_ord.begin(), lpt_ord.end(), [&](size_t a, size_t b) {
        std::error_code e1, e2;
        auto sa = fs::file_size(jobs[a].second, e1);
        auto sb = fs::file_size(jobs[b].second, e2);
        return (sa != sb) ? (sa > sb) : (a < b);
    });

    std::atomic<size_t> next_job{0};
    const int n_workers = std::min<int>(threads, std::max<int>(1, static_cast<int>(NB)));
    std::vector<std::thread> pool;
    pool.reserve(n_workers);
    for (int t = 0; t < n_workers; ++t) {
        pool.emplace_back([&]() {
            while (true) {
                size_t wi = next_job.fetch_add(1, std::memory_order_relaxed);
                if (wi >= NB) break;
                size_t idx = lpt_ord[wi];
                evaluate_one_bin(
                    jobs[idx].first, jobs[idx].second,
                    hmms, sidx, ko_db, ext_bank, model_bundle,
                    !extract_only, results[idx]
                );
            }
        });
    }
    for (auto& th : pool) th.join();
    auto t2 = std::chrono::steady_clock::now();

    // 5. Write CheckM2-Drop-In `quality_report.tsv` + Rich `bettercheck_detailed.tsv`
    fs::create_directories(out_dir);
    {
        std::ofstream qout(out_dir + "/quality_report.tsv");
        qout << "Name\tCompleteness\tContamination\tCompleteness_Model_Used\tTranslation_Table_Used\t"
             << "Coding_Density\tContig_N50\tAverage_Gene_Length\tGenome_Size\tGC_Content\t"
             << "Total_Coding_Sequences\tTotal_Contigs\tMax_Contig_Length\tAdditional_Notes\n";
        qout << std::fixed;
        for (const auto& r : results) {
            float c_out = checkm2_compat ? r.cm2_comp : r.bc_comp;
            float t_out = checkm2_compat ? r.cm2_cont : r.bc_cont;
            const char* m_str = checkm2_compat ? "BetterCheck-CPU (CheckM2-Compat GBDT)" : "BetterCheck-CPU v1.0 (Native MultiCode+KOSketch+SPUR)";
            qout << r.bin_id << '\t'
                 << std::setprecision(2) << c_out << '\t'
                 << std::setprecision(2) << t_out << '\t'
                 << m_str << '\t'
                 << r.genetic_code << '\t'
                 << std::setprecision(3) << r.coding_density << '\t'
                 << r.n50 << '\t'
                 << std::setprecision(2) << r.avg_gene_len << '\t'
                 << r.total_bp << '\t'
                 << std::setprecision(2) << r.gc_pct << '\t'
                 << r.cds_count << '\t'
                 << r.n_contigs << '\t'
                 << r.max_ctg << '\t'
                 << r.notes << '\n';
        }
    }

    {
        std::ofstream dout(out_dir + "/bettercheck_detailed.tsv");
        dout << "Name\tBC_Completeness\tBC_Contamination\tCM2_Est_Completeness\tCM2_Est_Contamination\t"
             << "Uncert_Comp\tUncert_Cont\tRaw_SCG_Comp\tRaw_SCG_Cont\tDomain\tGenetic_Code\t"
             << "KO_Unique\tK21_CrossCtg_Dup\tSPUR_Is_Collapsed\tSPUR_Minor_AF\tSPUR_LLR\tSPUR_Collapsed_Contam\tNotes\n";
        dout << std::fixed;
        for (const auto& r : results) {
            dout << r.bin_id << '\t'
                 << std::setprecision(3) << r.bc_comp << '\t'
                 << std::setprecision(3) << r.bc_cont << '\t'
                 << std::setprecision(3) << r.cm2_comp << '\t'
                 << std::setprecision(3) << r.cm2_cont << '\t'
                 << std::setprecision(3) << r.uncert_comp << '\t'
                 << std::setprecision(3) << r.uncert_cont << '\t'
                 << std::setprecision(3) << r.raw_eff_scg_comp << '\t'
                 << std::setprecision(3) << r.raw_true_scg_cont << '\t'
                 << r.domain << '\t'
                 << r.genetic_code << '\t'
                 << r.ko_unique << '\t'
                 << std::setprecision(4) << r.k21_dup_frac << '\t'
                 << (r.spur_pileup.is_collapsed_stack ? 1 : 0) << '\t'
                 << std::setprecision(4) << r.spur_pileup.est_minor_af << '\t'
                 << std::setprecision(2) << r.spur_pileup.llr_2strain << '\t'
                 << std::setprecision(3) << r.spur_pileup.collapsed_contam_ge << '\t'
                 << r.notes << '\n';
        }
    }

    if (!dump_feat_path.empty()) {
        std::ofstream fout(dump_feat_path);
        fout << "bin_id\traw_eff_scg_comp\traw_true_scg_cont\tgenetic_code";
        for (int j = 0; j < N_SEQ_FEATURES; ++j) fout << "\tf_" << j;
        fout << '\n' << std::setprecision(6);
        for (const auto& r : results) {
            fout << r.bin_id << '\t' << r.raw_eff_scg_comp << '\t' << r.raw_true_scg_cont << '\t' << r.genetic_code;
            for (int j = 0; j < N_SEQ_FEATURES; ++j) fout << '\t' << r.feat[j];
            fout << '\n';
        }
    }

    double load_s = std::chrono::duration<double>(t1 - t0).count();
    double scan_s = std::chrono::duration<double>(t2 - t1).count();
    double tot_s  = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    size_t sum_bp = 0;
    for (const auto& r : results) sum_bp += r.total_bp;

    std::cerr << "[bettercheck] Processed " << NB << " bins (" << std::fixed << std::setprecision(2)
              << (sum_bp / 1e6) << " Mbp) on " << n_workers << " threads in "
              << std::setprecision(3) << tot_s << "s (init=" << load_s << "s, scan=" << scan_s << "s)\n";
    return 0;
}
