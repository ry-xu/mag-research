// FastMAG-QC v1.0:
// 100% From-Scratch Pure-C++20 / ARM64-NEON Ultra-Fast MAG Quality Compass,
// Clade-Coherence, MIMAG RNA & Single-Contig Fusion Auditor.
//
// Positioning (#C284):
//   Ultra-fast DEV inner-loop quality compass & blind-spot auditor (~5-10s per 100 MAGs).
//   NEVER replaces official unmodified CheckM2 + GUNC + barrnap + aragorn on final
//   promotion or paper tables.
//
// Integrated Pure-C++20 / ARM64-NEON Components (ZERO external tools at runtime):
//   1. FastSCG v1.0 ARM64-NEON Plan-7 Profile-HMM core (BAC120 + AR53, NCBI Table-11/4 gate)
//      + coding/ORF/AA20 + 168 individual marker copy counts + duplicated-SCG protein
//      4-mer Jaccard divergence & inter-contig CLR-TNF distance.
//   2. Window-level & Contig-level 136-D CLR TNF + GC 2-means coherence + outlier fraction
//      (zero-DB GUNC clade-coherence engine).
//   3. Native SC-Guard v1.0 + v2.0 single-contig chimera detector with in-memory core-marker
//      veto (#538; #C246 F_MAX=0.15 caveat).
//   4. Pure-C++20 16S/23S 10-mer exact-anchor + 5S Bac/Arc banded nucleotide profile aligner
//      + Pure Structural Cloverleaf tRNA (AA20) scanner.
//   5. Pure-C++20 compiled GBDT calibrator (CheckM2 comp/contam + GUNC pass/CSS).
//   6. Canonical sequence-hash contig sorting -> 100% #C58 1t==4t==8t==shuf_contigs==shuf_bins!
//
// Compile:
//   clang++ -O3 -std=c++20 -mcpu=native -pthread -lz -o fastmagqc fastmagqc.cpp

#include "fastscg_core.hpp"
#include <mutex>
#include <unordered_set>
#include "gbdt_core.hpp"
#include "xking_addons.hpp"

struct LazyXKingBank {
    std::string xking_dir;
    bool available = false;
    std::once_flag flag;
    std::vector<HmmProfile> hmms;
    SeedIndex4 sidx;
    void ensure_loaded() {
        std::call_once(flag, [&]() {
            if (!available) return;
            std::unordered_map<std::string, std::string> xk_mset;
            std::ifstream xf(xking_dir + "/bmqc_xking_list.tsv");
            std::string xl;
            while (std::getline(xf, xl)) {
                std::istringstream iss(xl);
                std::string acc, bank;
                if (iss >> acc >> bank) xk_mset[acc] = bank;
            }
            load_hmm_gz(xking_dir + "/bmqc_xking_hmms.hmm.gz", true, 24.0f, xk_mset, hmms);
            std::sort(hmms.begin(), hmms.end(), [](const HmmProfile& a, const HmmProfile& b) { return a.acc < b.acc; });
            sidx.build(hmms, 12.2f, 200, 2.8f);
        });
    }
};
#include "rna_scanner.hpp"
#include "scguard_core.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace fs = std::filesystem;

static constexpr int N_BASE_FEAT = 90;
static constexpr int N_SCG_HMMS  = 168;
static constexpr int N_FEATURES  = N_BASE_FEAT + N_SCG_HMMS; // 258

static const char* BASE_FEAT_NAMES[N_BASE_FEAT] = {
    "log10_bp", "total_bp_mb", "log10_n_contigs", "log10_n50", "log10_max_contig",
    "n50_over_bp", "gc_mean", "gc_std", "gc_iqr", "frac_bp_ge10k",
    "frac_bp_ge100k", "n_frac",
    "coding_density", "mean_orf_len_aa", "median_orf_len_aa", "orf_len_p90",
    "orfs_per_mb", "frac_short_orfs", "frac_t4_bp", "tga_over_stops", "aa20_entropy",
    "aa_0", "aa_1", "aa_2", "aa_3", "aa_4", "aa_5", "aa_6", "aa_7", "aa_8", "aa_9",
    "aa_10", "aa_11", "aa_12", "aa_13", "aa_14", "aa_15", "aa_16", "aa_17", "aa_18", "aa_19",
    "bac_unique_frac", "bac_dup_frac", "bac_multi_frac", "bac_tri_frac",
    "arc_unique_frac", "arc_dup_frac", "arc_multi_frac", "dom_is_arc",
    "best_unique_frac", "best_dup_frac", "best_multi_frac", "cross_dom_frac",
    "scg_mean_bitscore", "scg_mean_score_ratio", "scg_hit_len_ratio", "scg_bp_per_unique",
    "dup_aa_jacc_mean", "dup_aa_jacc_min", "dup_n_div_lt50", "dup_n_div_lt20", "dup_n_strain_ge70",
    "tnf_win_var", "tnf_2m_dist", "tnf_2m_r2", "tnf_2m_minor_frac", "tnf_2m_gc_gap", "tnf_2m_minor_scg_dup",
    "scguard_max_arc_z", "scguard_max_clu_delta", "scguard_v2_flagged",
    "rrna_16s_score", "rrna_23s_score", "trna_aa_frac",
    // 16 new contig-level TNF coherence + duplicated-SCG contig-TNF-distance + Eukaryote features!
    "ctg_tnf_var", "ctg_tnf_2m_dist", "ctg_tnf_2m_r2", "ctg_tnf_2m_minor_frac",
    "ctg_tnf_2m_gc_gap", "ctg_tnf_2m_scg_split", "ctg_gc_std",
    "ctg_outlier_bp_30", "ctg_outlier_bp_40", "ctg_outlier_bp_50", "ctg_max_tnf_dist",
    "dup_scg_tnf_dist_mean", "dup_scg_tnf_dist_max", "dup_scg_same_ctg_frac",
    "euk_hint_ratio", "dup_div50_over_uniq"
};

struct BinContig {
    std::string name;
    std::string seq_str;
    std::vector<uint8_t> dna;
    uint64_t hash = 0;
};

struct ScGuardRow {
    std::string bin_id;
    std::string contig_name;
    size_t length = 0;
    fastmagqc::ScGuardResult sg;
};

struct BinResult {
    std::string bin_id;
    std::string fasta_path;
    size_t total_bp = 0;
    size_t n_contigs = 0;
    size_t n50 = 0;
    float gc_mean = 0.0f;
    float t4_frac = 0.0f;
    std::array<float, N_FEATURES> feat{};
    std::array<float, 136> bin_tnf_clr{};
    fastmagqc::RnaScanResult rna;
    // Predictions
    float raw_scg_comp = 0.0f;
    float raw_scg_cont = 0.0f;
    float pred_comp = 0.0f;
    float pred_cont = 0.0f;
    float pred_gunc_prob = 1.0f;
    float pred_gunc_css = 0.0f;
    int pred_gunc_pass = 1;
    int has_16s = 0, has_23s = 0, has_5s = 0, trna_aa = 0;
    int scguard_v2_flag = 0;
    float scguard_max_arc_z = 0.0f;
    std::string domain = "Bacteria";
    std::string pred_mimag = "LQ";
    int has_18s = 0, has_28s = 0;
    int rrna_discordant = 0;
    std::string rrna_raw_flags = "NONE";
    std::set<std::string> euk_rdna_contigs;
    float coding_density = 0.0f;
    bmqc::XKingScanOut xk;
    int cross_king_chimera = 0;
    int ncldv_chimera = 0;
    int any_chimera = 0;
    bmqc::AmrPlasmidResult amr;
    std::string kingdom_call = "unknown";
    float compass_comp = 0.0f;
    float compass_cont = 0.0f;
    std::string qc_tier = "LQ";
    std::vector<ScGuardRow> scguard_rows;
};

static std::vector<BinContig> load_bin_fasta(const std::string& path) {
    std::vector<BinContig> recs;
    std::ifstream in(path, std::ios::binary);
    if (!in) return recs;
    std::string line, name, seq;
    auto flush = [&]() {
        if (!name.empty() && !seq.empty()) {
            BinContig bc;
            bc.name = std::move(name);
            bc.seq_str = std::move(seq);
            bc.dna.resize(bc.seq_str.size());
            for (size_t i = 0; i < bc.seq_str.size(); ++i)
                bc.dna[i] = BASE2INT[(uint8_t)bc.seq_str[i]];
            bc.hash = fastmagqc::fnv1a_seq(bc.seq_str);
            recs.push_back(std::move(bc));
        }
        name.clear();
        seq.clear();
    };
    while (std::getline(in, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        if (line[0] == '>') {
            flush();
            size_t sp = line.find_first_of(" \t", 1);
            name = (sp == std::string::npos) ? line.substr(1) : line.substr(1, sp - 1);
        } else {
            seq += line;
        }
    }
    flush();
    // Canonical sequence-only sort -> 100% #C58 shuffled-contig-order byte-exact invariance!
    std::sort(recs.begin(), recs.end(), [](const BinContig& a, const BinContig& b) {
        if (a.seq_str.size() != b.seq_str.size()) return a.seq_str.size() > b.seq_str.size();
        if (a.hash != b.hash) return a.hash < b.hash;
        return a.seq_str < b.seq_str;
    });
    return recs;
}

static inline float sorted_jaccard(const std::vector<uint32_t>& a, const std::vector<uint32_t>& b) {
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
    int win_start;
    int win_end;
    float weight;
    float gc;
    std::array<float, 136> clr;
};

struct TwoMeansOut {
    float var = 0.0f;
    float dist = 0.0f;
    float r2 = 0.0f;
    float minor_frac = 0.0f;
    float gc_gap = 0.0f;
    float gc_std = 0.0f;
    float gc_iqr = 0.0f;
    std::vector<uint8_t> lab;
};

static TwoMeansOut run_weighted_2means_136(const std::vector<TnfItem>& items, uint64_t seed) {
    TwoMeansOut out;
    const int nw = (int)items.size();
    if (nw < 2) return out;

    double tot_w = 0.0, gc_m = 0.0;
    std::vector<float> gcs;
    gcs.reserve(nw);
    for (const auto& w : items) { tot_w += w.weight; gc_m += w.weight * w.gc; gcs.push_back(w.gc); }
    gc_m /= std::max(tot_w, 1.0);
    double gc_v = 0.0;
    for (const auto& w : items) gc_v += w.weight * (w.gc - gc_m) * (w.gc - gc_m);
    out.gc_std = float(std::sqrt(gc_v / std::max(tot_w, 1.0)));
    std::sort(gcs.begin(), gcs.end());
    out.gc_iqr = gcs[(size_t)(0.9 * (nw - 1))] - gcs[(size_t)(0.1 * (nw - 1))];

    std::array<double, 136> mean{};
    for (const auto& w : items)
        for (int j = 0; j < 136; ++j) mean[j] += w.weight * w.clr[j];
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
    if (nw <= 350) {
        sub_idx.resize(nw);
        std::iota(sub_idx.begin(), sub_idx.end(), 0);
    } else {
        sub_idx.reserve(350);
        for (int k = 0; k < 350; ++k) sub_idx.push_back((int)((int64_t)k * nw / 350));
    }

    fastmagqc::SplitMix64 rng(seed);
    std::array<double, 136> bestC0{}, bestC1{};
    double best_ss = 1e300;
    bool found = false;

    for (int t = 0; t < 4; ++t) {
        std::array<double, 136> C0{}, C1{};
        if (t == 0) {
            int ia = sub_idx[0]; double da = -1.0;
            for (int idx : sub_idx) {
                double d = 0.0;
                for (int j = 0; j < 136; ++j) { double x = items[idx].clr[j] - mean[j]; d += x * x; }
                if (d > da) { da = d; ia = idx; }
            }
            int ib = sub_idx[0]; double db = -1.0;
            for (int idx : sub_idx) {
                double d = 0.0;
                for (int j = 0; j < 136; ++j) { double x = items[idx].clr[j] - items[ia].clr[j]; d += x * x; }
                if (d > db) { db = d; ib = idx; }
            }
            for (int j = 0; j < 136; ++j) { C0[j] = items[ia].clr[j]; C1[j] = items[ib].clr[j]; }
        } else {
            int r0 = rng.randint((int)sub_idx.size());
            int r1 = rng.randint((int)sub_idx.size() - 1);
            if (r1 >= r0) ++r1;
            for (int j = 0; j < 136; ++j) { C0[j] = items[sub_idx[r0]].clr[j]; C1[j] = items[sub_idx[r1]].clr[j]; }
        }
        for (int it = 0; it < 20; ++it) {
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
        if (w0 > 0.0 && w1 > 0.0 && ss < best_ss) {
            best_ss = ss; bestC0 = C0; bestC1 = C1; found = true;
        }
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
    std::array<float, 136> bin_clr{};
    float gc_std = 0.0f, gc_iqr = 0.0f;
    float win_var = 0.0f, win_dist = 0.0f, win_r2 = 0.0f, win_minor = 0.0f, win_gc_gap = 0.0f, win_scg_split = 0.0f;
    float ctg_var = 0.0f, ctg_dist = 0.0f, ctg_r2 = 0.0f, ctg_minor = 0.0f, ctg_gc_gap = 0.0f, ctg_scg_split = 0.0f;
    float ctg_gc_std = 0.0f;
    float out_bp_30 = 0.0f, out_bp_40 = 0.0f, out_bp_50 = 0.0f, max_ctg_dist = 0.0f;
    float dup_scg_tnf_mean = 0.0f, dup_scg_tnf_max = 0.0f, dup_scg_same_ctg = 0.0f;
};

static BinTnfStats compute_bin_tnf_coherence(
    const std::vector<BinContig>& contigs,
    const std::vector<MarkerHit>& hits,
    uint64_t bin_hash
) {
    BinTnfStats st;
    const auto& canon = fastmagqc::get_canon4();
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

        // Always compute contig-level 4-mer profile
        if (L < 2000) {
            uint32_t code = 0; int vr = 0;
            for (int p = 0; p < L; ++p) {
                uint8_t b = dna[p];
                if (b == 1 || b == 2) ++c_gc;
                else if (b == 0 || b == 3) ++c_at;
                if (b < 4) {
                    code = ((code << 2) | b) & 255u;
                    if (++vr >= 4) { uint8_t id = canon.map[code]; cc[id] += 1.0; bin_cnt[id] += 1.0; }
                } else { vr = 0; code = 0; }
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
                    if (b == 1 || b == 2) ++gc_c;
                    else if (b == 0 || b == 3) ++at_c;
                    if (b < 4) {
                        code = ((code << 2) | b) & 255u;
                        if (++vr >= 4) {
                            uint8_t id = canon.map[code];
                            wc[id] += 1.0;
                            cc[id] += 1.0;
                            bin_cnt[id] += 1.0;
                        }
                    } else { vr = 0; code = 0; }
                }
                c_gc += gc_c; c_at += at_c;
                if (gc_c + at_c < 1000) continue;
                TnfItem wt;
                wt.contig_idx = ci; wt.win_start = s; wt.win_end = e;
                wt.weight = float(e - s);
                wt.gc = float(gc_c) / float(gc_c + at_c);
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
            if (L >= 2500) {
                TnfItem ct;
                ct.contig_idx = ci; ct.win_start = 0; ct.win_end = L;
                ct.weight = float(L);
                ct.gc = float(c_gc) / float(c_gc + c_at);
                ct.clr = ctg_clr_all[ci];
                ctgs.push_back(ct);
            }
        }
    }

    // Global bin CLR TNF
    double bm = 0.0;
    for (int j = 0; j < 136; ++j) { st.bin_clr[j] = float(std::log(bin_cnt[j] + 0.5)); bm += st.bin_clr[j]; }
    bm /= 136.0;
    for (int j = 0; j < 136; ++j) st.bin_clr[j] -= float(bm);

    // 1. Window-level 2-means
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
            hcnt[h.hmm_id]++;
            auto it = c2w.find(h.contig_idx);
            if (it == c2w.end()) continue;
            int mid = (h.dna_start + h.dna_end) / 2;
            int bwi = it->second[0];
            for (int wi : it->second) {
                if (mid >= wins[wi].win_start && mid < wins[wi].win_end) { bwi = wi; break; }
            }
            hmask[h.hmm_id] |= (1u << wm.lab[bwi]);
        }
        int nd = 0, ns = 0;
        for (const auto& kv : hcnt) if (kv.second >= 2) { ++nd; if (hmask[kv.first] == 3u) ++ns; }
        st.win_scg_split = nd > 0 ? float(ns) / float(nd) : 0.0f;
    }

    // 2. Contig-level 2-means & outlier bp fractions (DIRECT zero-DB GUNC signal!)
    if (ctgs.size() >= 2) {
        auto cm = run_weighted_2means_136(ctgs, bin_hash ^ 0xfedcba9876543210ULL);
        st.ctg_var = cm.var; st.ctg_dist = cm.dist; st.ctg_r2 = cm.r2;
        st.ctg_minor = cm.minor_frac; st.ctg_gc_gap = cm.gc_gap; st.ctg_gc_std = cm.gc_std;

        // Outlier bp fractions relative to bin mean CLR TNF
        double tot_cb = 0.0, b30 = 0.0, b40 = 0.0, b50 = 0.0;
        for (const auto& c : ctgs) {
            float d = l2_136(c.clr, st.bin_clr);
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
                hcnt[h.hmm_id]++;
                auto it = c2lab.find(h.contig_idx);
                if (it != c2lab.end()) hmask[h.hmm_id] |= (1u << it->second);
            }
            int nd = 0, ns = 0;
            for (const auto& kv : hcnt) if (kv.second >= 2) { ++nd; if (hmask[kv.first] == 3u) ++ns; }
            st.ctg_scg_split = nd > 0 ? float(ns) / float(nd) : 0.0f;
        }
    }

    // 3. Duplicated-SCG Inter-Contig CLR-TNF Distance (SMOKING-GUN GUNC chimera vs strain dup!)
    std::unordered_map<int, std::vector<int>> hmm_ctgs;
    for (const auto& h : hits) hmm_ctgs[h.hmm_id].push_back(h.contig_idx);
    double d_sum = 0.0;
    float d_max = 0.0f;
    int n_pairs = 0, n_same = 0;
    for (const auto& kv : hmm_ctgs) {
        const auto& cs = kv.second;
        int m = (int)cs.size();
        if (m < 2) continue;
        for (int a = 0; a < m && a < 6; ++a) {
            for (int b = a + 1; b < m && b < 6; ++b) {
                int ca = cs[a], cb = cs[b];
                if (ca == cb) {
                    ++n_same; ++n_pairs;
                } else if (ctg_clr_valid[ca] && ctg_clr_valid[cb]) {
                    float d = l2_136(ctg_clr_all[ca], ctg_clr_all[cb]);
                    d_sum += d;
                    if (d > d_max) d_max = d;
                    ++n_pairs;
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

static void process_bin(
    const std::string& bin_id, const std::string& fasta_path,
    const std::vector<HmmProfile>& hmms, const SeedIndex4& sidx,
    const std::vector<HmmProfile>& sent_hmms, const SeedIndex4& sent_sidx,
    LazyXKingBank& xk_lazy,
    const bmqc::AmrPlasmidMMap& amr_db,
    const fastmagqc::RnaProfile& rna_prof, const fastmagqc::FastMagQcModelBundle& bundle,
    bool do_predict, BinResult& out
) {
    out.bin_id = bin_id;
    out.fasta_path = fasta_path;
    auto contigs = load_bin_fasta(fasta_path);
    out.n_contigs = contigs.size();
    if (contigs.empty()) return;

    size_t tot_bp = 0, bp_ge10k = 0, bp_ge100k = 0, gc_bp = 0, acgt_bp = 0, n_bp = 0;
    std::vector<size_t> lens;
    lens.reserve(contigs.size());
    uint64_t bin_hash = 0xcbf29ce484222325ULL;
    for (const auto& c : contigs) {
        size_t L = c.dna.size();
        tot_bp += L;
        lens.push_back(L);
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
    out.gc_mean = acgt_bp > 0 ? float(gc_bp) / float(acgt_bp) : 0.5f;

    std::vector<uint8_t> aa_buf, cur_aa, cov_buf, msv_dp;
    cur_aa.reserve(512);
    std::vector<OrfSpan> orfs;
    ForwardWorkspace fws;
    ThreadStats st;

    std::vector<MarkerHit> all_hits;
    std::vector<bmqc::ExonHit> sent_exons;
    std::vector<bmqc::ExonHit> xk_exons;
    std::vector<uint8_t> ex_aa_buf;
    std::vector<OrfSpan> ex_orfs;
    std::vector<uint32_t> amr_cnt, amr_stamp, amr_touched;
    uint32_t amr_gen = 0;
    double coding_bp_sum = 0.0;
    size_t t4_bp = 0;
    uint64_t tga_stops = 0, all_stops = 0;
    std::array<uint64_t, 20> aa20_cnt{};
    uint64_t aa20_tot = 0;
    std::vector<int> orf_lens;

    int trna_thr = bundle.loaded ? bundle.trna_min_score : 62;
    float max_arc_z = 0.0f, max_clu_d = 0.0f;
    int any_scguard_v2 = 0;

    for (int ci = 0; ci < (int)contigs.size(); ++ci) {
        const auto& rec = contigs[ci];
        const int L = (int)rec.dna.size();

        fastmagqc::scan_rna_contig(rna_prof, rec.seq_str, trna_thr, out.rna);
        {
            int c18 = 0, c28 = 0;
            bmqc::scan_euk_rrna_contig(rec.seq_str, c18, c28);
            if (c18) out.has_18s = 1;
            if (c28) out.has_28s = 1;
            if (c18 || c28) out.euk_rdna_contigs.insert(rec.name);
        }

        std::vector<MarkerHit> c_hits;
        if (L >= 500) {
            TableGateInfo tg = detect_table4_ncbi(rec.dna.data(), L, cov_buf);
            bool used_t4 = false;
            extract_6frame_orfs(rec.dna.data(), L, CODON_T11, 36, 20, aa_buf, orfs, cur_aa);
            scan_orf_set(ci, rec.name, aa_buf, orfs, hmms, sidx, msv_dp, fws, c_hits, st);
            if (tg.use_t4 || tg.use_t15) {
                const uint8_t* alt_tbl = tg.use_t4 ? CODON_T4 : CODON_T15;
                std::vector<uint8_t> aa_buf4;
                std::vector<OrfSpan> orfs4;
                extract_6frame_orfs(rec.dna.data(), L, alt_tbl, 36, 20, aa_buf4, orfs4, cur_aa);
                std::vector<MarkerHit> t4_hits;
                scan_orf_set(ci, rec.name, aa_buf4, orfs4, hmms, sidx, msv_dp, fws, t4_hits, st);
                float sc11 = 0.0f, sc4 = 0.0f;
                for (const auto& h : c_hits) sc11 += h.score;
                for (const auto& h : t4_hits) sc4 += h.score;
                if (sc4 > sc11 + 10.0f) {
                    c_hits = std::move(t4_hits);
                    aa_buf = std::move(aa_buf4);
                    orfs = std::move(orfs4);
                    used_t4 = tg.use_t4;
                }
            }
            coding_bp_sum += double(used_t4 ? tg.cov4 : tg.cov11) * double(L);
            if (used_t4) t4_bp += (size_t)L;

            for (int p = 0; p + 2 < L; p += 3) {
                uint8_t b0 = rec.dna[p], b1 = rec.dna[p + 1], b2 = rec.dna[p + 2];
                if (b0 == 3) {
                    if (b1 == 0 && (b2 == 0 || b2 == 2)) all_stops++;
                    else if (b1 == 2 && b2 == 0) { tga_stops++; all_stops++; }
                }
            }

            if (amr_db.n_entries > 0) {
                for (const auto& o : orfs) {
                    if (o.aa_len >= 45) {
                        amr_db.scan_orf(aa_buf.data() + o.seq_off, o.aa_len, amr_cnt, amr_stamp, amr_touched, amr_gen, out.amr);
                    }
                }
            }
            if (!sent_hmms.empty()) {
                bmqc::scan_exon_set_xking(ci, aa_buf, orfs, sent_hmms, sent_sidx, msv_dp, fws, sent_exons);
            }
            for (const auto& o : orfs) {
                if (o.aa_len >= 60) {
                    orf_lens.push_back(o.aa_len);
                    const uint8_t* ptr = aa_buf.data() + o.seq_off;
                    for (int k = 0; k < o.aa_len; ++k) {
                        uint8_t a = ptr[k];
                        if (a < 20) { aa20_cnt[a]++; aa20_tot++; }
                    }
                }
            }

            if (c_hits.size() > 1) {
                std::sort(c_hits.begin(), c_hits.end(), [](const MarkerHit& a, const MarkerHit& b) {
                    if (a.score != b.score) return a.score > b.score;
                    if (a.dna_start != b.dna_start) return a.dna_start < b.dna_start;
                    return a.hmm_id < b.hmm_id;
                });
                std::vector<MarkerHit> kept;
                for (const auto& h : c_hits) {
                    bool clash = false;
                    int hlen = std::max(1, h.dna_end - h.dna_start);
                    for (const auto& k : kept) {
                        int ov = std::min(h.dna_end, k.dna_end) - std::max(h.dna_start, k.dna_start);
                        int klen = std::max(1, k.dna_end - k.dna_start);
                        if (ov > 0 && ov * 2 >= std::min(hlen, klen)) { clash = true; break; }
                    }
                    if (!clash) kept.push_back(h);
                }
                c_hits = std::move(kept);
            }

            if (L >= 600000) {
                std::vector<fastmagqc::ScgCoordHit> coords;
                coords.reserve(c_hits.size());
                for (const auto& h : c_hits) coords.push_back({h.dna_start, h.dna_end, h.hmm_id});
                auto sg = fastmagqc::run_scguard_v2(rec.seq_str, coords, false);
                if (sg.evaluated) {
                    max_arc_z = std::max(max_arc_z, (float)sg.arc_z);
                    max_clu_d = std::max(max_clu_d, (float)sg.clu_delta);
                    if (sg.v2_flag) any_scguard_v2 = 1;
                    out.scguard_rows.push_back({bin_id, rec.name, (size_t)L, sg});
                }
            }

            for (auto& h : c_hits) all_hits.push_back(std::move(h));
        }
    }

    const int H = (int)hmms.size();
    std::vector<std::vector<int>> hits_by_hmm(H);
    double sum_bits = 0.0, sum_ratio = 0.0, sum_lratio = 0.0;
    for (int i = 0; i < (int)all_hits.size(); ++i) {
        const auto& h = all_hits[i];
        hits_by_hmm[h.hmm_id].push_back(i);
        sum_bits += h.score;
        sum_ratio += h.score / std::max(1.0f, hmms[h.hmm_id].cutoff_seq);
        sum_lratio += float(h.orf_aa_len) / float(std::max(1, h.hmm_L));
    }

    int bac_u = 0, bac_dup = 0, bac_m2 = 0, bac_m3 = 0;
    int arc_u = 0, arc_dup = 0, arc_m2 = 0, tot_u = 0;
    double jacc_sum = 0.0;
    float jacc_min = 1.0f;
    int n_dup_pairs = 0, n_div_lt50 = 0, n_div_lt20 = 0, n_str_ge70 = 0;

    for (int h = 0; h < H; ++h) {
        int c = (int)hits_by_hmm[h].size();
        if (c == 0) continue;
        tot_u++;
        bool is_bac = (hmms[h].set_name == "bac" || hmms[h].set_name == "both");
        bool is_arc = (hmms[h].set_name == "ar"  || hmms[h].set_name == "both");
        if (is_bac) {
            bac_u++;
            if (c >= 2) { bac_dup += (c - 1); bac_m2++; }
            if (c >= 3) bac_m3++;
        }
        if (is_arc) {
            arc_u++;
            if (c >= 2) { arc_dup += (c - 1); arc_m2++; }
        }
        if (c >= 2) {
            float min_j_hmm = 1.0f, max_j_hmm = 0.0f;
            const auto& idxs = hits_by_hmm[h];
            for (int a = 0; a < c && a < 6; ++a) {
                for (int b = a + 1; b < c && b < 6; ++b) {
                    float jc = sorted_jaccard(all_hits[idxs[a]].aa4mers, all_hits[idxs[b]].aa4mers);
                    jacc_sum += jc; n_dup_pairs++;
                    if (jc < jacc_min) jacc_min = jc;
                    if (jc < min_j_hmm) min_j_hmm = jc;
                    if (jc > max_j_hmm) max_j_hmm = jc;
                }
            }
            if (min_j_hmm < 0.50f) n_div_lt50++;
            if (min_j_hmm < 0.20f) n_div_lt20++;
            if (max_j_hmm >= 0.70f) n_str_ge70++;
        }
    }

    float bac_uf = bac_u / 120.0f, bac_df = bac_dup / 120.0f, bac_m2f = bac_m2 / 120.0f, bac_m3f = bac_m3 / 120.0f;
    float arc_uf = arc_u / 53.0f,  arc_df = arc_dup / 53.0f,  arc_m2f = arc_m2 / 53.0f;
    bool is_arc_dom = (arc_uf > bac_uf + 0.08f);
    out.domain = is_arc_dom ? "Archaea" : "Bacteria";
    float best_uf = is_arc_dom ? arc_uf : bac_uf;
    float best_df = is_arc_dom ? arc_df : bac_df;
    float best_m2f = is_arc_dom ? arc_m2f : bac_m2f;
    out.raw_scg_comp = std::clamp(best_uf * 100.0f, 0.0f, 100.0f);
    out.raw_scg_cont = best_df * 100.0f;
    out.t4_frac = tot_bp > 0 ? float(t4_bp) / float(tot_bp) : 0.0f;

    auto tnf_st = compute_bin_tnf_coherence(contigs, all_hits, bin_hash);
    out.bin_tnf_clr = tnf_st.bin_clr;

    float mean_orf = 0.0f, med_orf = 0.0f, p90_orf = 0.0f, frac_short = 0.0f;
    if (!orf_lens.empty()) {
        std::sort(orf_lens.begin(), orf_lens.end());
        double s = 0.0; int nsh = 0;
        for (int l : orf_lens) { s += l; if (l <= 100) ++nsh; }
        mean_orf = float(s / orf_lens.size());
        med_orf = float(orf_lens[orf_lens.size() / 2]);
        p90_orf = float(orf_lens[(size_t)(0.9 * (orf_lens.size() - 1))]);
        frac_short = float(nsh) / float(orf_lens.size());
    }
    float aa_ent = 0.0f;
    std::array<float, 20> aa_f{};
    if (aa20_tot > 0) {
        for (int a = 0; a < 20; ++a) {
            aa_f[a] = float(aa20_cnt[a]) / float(aa20_tot);
            if (aa_f[a] > 1e-9f) aa_ent -= aa_f[a] * std::log2(aa_f[a]);
        }
    }

    auto& f = out.feat;
    f.fill(0.0f);
    float bp_mb = float(tot_bp) / 1e6f;
    float cod_den = float(coding_bp_sum / std::max<double>(1.0, double(tot_bp)));
    int idx = 0;
    f[idx++] = std::log10(float(tot_bp) + 1.0f);
    f[idx++] = bp_mb;
    f[idx++] = std::log10(float(contigs.size()) + 1.0f);
    f[idx++] = std::log10(float(n50) + 1.0f);
    f[idx++] = std::log10(float(lens.front()) + 1.0f);
    f[idx++] = float(n50) / float(std::max<size_t>(1, tot_bp));
    f[idx++] = out.gc_mean;
    f[idx++] = tnf_st.gc_std;
    f[idx++] = tnf_st.gc_iqr;
    f[idx++] = float(bp_ge10k) / float(std::max<size_t>(1, tot_bp));
    f[idx++] = float(bp_ge100k) / float(std::max<size_t>(1, tot_bp));
    f[idx++] = float(n_bp) / float(std::max<size_t>(1, tot_bp));

    f[idx++] = cod_den;
    f[idx++] = mean_orf;
    f[idx++] = med_orf;
    f[idx++] = p90_orf;
    f[idx++] = float(orf_lens.size()) / std::max(bp_mb, 0.01f);
    f[idx++] = frac_short;
    f[idx++] = out.t4_frac;
    f[idx++] = all_stops > 0 ? float(tga_stops) / float(all_stops) : 0.33f;
    f[idx++] = aa_ent;
    for (int a = 0; a < 20; ++a) f[idx++] = aa_f[a];

    f[idx++] = bac_uf;
    f[idx++] = bac_df;
    f[idx++] = bac_m2f;
    f[idx++] = bac_m3f;
    f[idx++] = arc_uf;
    f[idx++] = arc_df;
    f[idx++] = arc_m2f;
    f[idx++] = is_arc_dom ? 1.0f : 0.0f;
    f[idx++] = best_uf;
    f[idx++] = best_df;
    f[idx++] = best_m2f;
    f[idx++] = std::min(bac_uf, arc_uf);
    float n_hits_f = std::max(1.0f, float(all_hits.size()));
    f[idx++] = float(sum_bits / n_hits_f);
    f[idx++] = float(sum_ratio / n_hits_f);
    f[idx++] = float(sum_lratio / n_hits_f);
    f[idx++] = bp_mb / std::max(best_uf, 0.05f);

    f[idx++] = n_dup_pairs > 0 ? float(jacc_sum / n_dup_pairs) : 1.0f;
    f[idx++] = n_dup_pairs > 0 ? jacc_min : 1.0f;
    f[idx++] = float(n_div_lt50);
    f[idx++] = float(n_div_lt20);
    f[idx++] = float(n_str_ge70);
    f[idx++] = tnf_st.win_var;
    f[idx++] = tnf_st.win_dist;
    f[idx++] = tnf_st.win_r2;
    f[idx++] = tnf_st.win_minor;
    f[idx++] = tnf_st.win_gc_gap;
    f[idx++] = tnf_st.win_scg_split;

    f[idx++] = max_arc_z;
    f[idx++] = max_clu_d;
    f[idx++] = float(any_scguard_v2);
    f[idx++] = std::log1p(out.rna.max_16s_full);
    f[idx++] = std::log1p(out.rna.max_23s_full);
    f[idx++] = float(out.rna.trna_aa_cnt) / 20.0f;

    // 16 new contig-TNF + dup-SCG-TNF + Eukaryote features
    f[idx++] = tnf_st.ctg_var;
    f[idx++] = tnf_st.ctg_dist;
    f[idx++] = tnf_st.ctg_r2;
    f[idx++] = tnf_st.ctg_minor;
    f[idx++] = tnf_st.ctg_gc_gap;
    f[idx++] = tnf_st.ctg_scg_split;
    f[idx++] = tnf_st.ctg_gc_std;
    f[idx++] = tnf_st.out_bp_30;
    f[idx++] = tnf_st.out_bp_40;
    f[idx++] = tnf_st.out_bp_50;
    f[idx++] = tnf_st.max_ctg_dist;
    f[idx++] = tnf_st.dup_scg_tnf_mean;
    f[idx++] = tnf_st.dup_scg_tnf_max;
    f[idx++] = tnf_st.dup_scg_same_ctg;
    f[idx++] = (arc_uf / std::max(bac_uf, 0.02f)) * std::max(0.0f, 1.0f - cod_den) * std::log10(bp_mb + 1.0f);
    f[idx++] = float(n_div_lt50) / float(std::max(1, tot_u));

    // 168 individual canonical GTDB SCG marker copy counts (clipped to 0..4)
    for (int h = 0; h < std::min(H, N_SCG_HMMS); ++h) {
        f[N_BASE_FEAT + h] = float(std::min<size_t>(4, hits_by_hmm[h].size()));
    }

    out.scguard_v2_flag = any_scguard_v2;
    out.scguard_max_arc_z = max_arc_z;
    out.trna_aa = out.rna.trna_aa_cnt;

    float t16f = bundle.loaded ? bundle.thr_16s_full : 700.0f;
    float t16p = bundle.loaded ? bundle.thr_16s_part : 48.0f;
    float t23f = bundle.loaded ? bundle.thr_23s_full : 500.0f;
    float t23p = bundle.loaded ? bundle.thr_23s_part : 30.0f;
    float t5b  = bundle.loaded ? bundle.thr_5s_comb  : 46.0f;
    out.has_16s = (out.rna.max_16s_full >= t16f || (float)out.rna.max_16s_exact >= t16p) ? 1 : 0;
    out.has_23s = (out.rna.max_23s_full >= t23f || (float)out.rna.max_23s_exact >= t23p) ? 1 : 0;
    out.has_5s  = (out.rna.max_5s_bits  >= t5b) ? 1 : 0;

    if (do_predict && bundle.loaded) {
        // Residual completeness learning (raw_scg_comp + GBDT delta) & log1p contamination!
        double pred_c = double(out.raw_scg_comp) + bundle.comp_model.predict_raw(f.data());
        double pred_t = std::expm1(std::max(0.0, bundle.cont_model.predict_raw(f.data())));
        out.pred_comp = (float)std::clamp(pred_c, 0.0, 100.0);
        out.pred_cont = (float)std::max(0.0, pred_t);
        out.pred_gunc_prob = (float)bundle.gunc_prob_model.predict_prob(f.data());
        out.pred_gunc_css = (float)std::clamp(bundle.gunc_css_model.predict_raw(f.data()), 0.0, 1.0);
        out.pred_gunc_pass = (out.pred_gunc_prob >= bundle.thr_gunc_prob) ? 1 : 0;
    } else {
        out.pred_comp = out.raw_scg_comp;
        out.pred_cont = out.raw_scg_cont;
        out.pred_gunc_prob = 1.0f;
        out.pred_gunc_css = 0.0f;
        out.pred_gunc_pass = 1;
    }

    if (out.pred_comp > 90.0f && out.pred_cont < 5.0f && out.has_16s && out.has_23s && out.has_5s && out.trna_aa >= 18)
        out.pred_mimag = "HQ";
    else if (out.pred_comp >= 50.0f && out.pred_cont < 10.0f)
        out.pred_mimag = "MQ";
    else
        out.pred_mimag = "LQ";

    out.coding_density = (tot_bp > 0) ? float(coding_bp_sum / double(tot_bp)) : 0.0f;
    // Stage 1: Fast NCLDV + 15-HMM Eukaryote Sentinel summary
    bmqc::XKingScanOut sent_out;
    if (!sent_hmms.empty()) {
        sent_out = bmqc::summarize_xking_exons(sent_exons, sent_hmms);
    }
    // Stage 2: Trigger FULL intron-tolerant Eukaryote BUSCO scan ONLY on candidate eukaryote /
    // cross-kingdom chimera / 18S-28S / sentinel-positive bins (zero overhead on pure bacterial/archaeal/viral bins!)
    bool need_full_euk = xk_lazy.available && (
        sent_out.euk_present >= 4 || out.has_18s || out.has_28s ||
        (tot_bp >= 4500000 && out.raw_scg_comp < 35.0f) ||
        (tot_bp >= 8500000 && out.coding_density < 0.78f) ||
        (tot_bp >= 1500000 && out.raw_scg_comp < 15.0f && out.coding_density < 0.75f)
    );
    if (need_full_euk) {
        xk_lazy.ensure_loaded();
        for (int ci = 0; ci < (int)contigs.size(); ++ci) {
            const int L = (int)contigs[ci].dna.size();
            if (L < 500) continue;
            bmqc::extract_6frame_exons(contigs[ci].dna.data(), L, 25, ex_aa_buf, ex_orfs, cur_aa);
            bmqc::scan_exon_set_xking(ci, ex_aa_buf, ex_orfs, xk_lazy.hmms, xk_lazy.sidx, msv_dp, fws, xk_exons);
        }
        out.xk = bmqc::summarize_xking_exons(xk_exons, xk_lazy.hmms);
        // Preserve NCLDV hallmarks from sentinel pass as well
        if (sent_out.gvog_hits > out.xk.gvog_hits || sent_out.gvog_dup > out.xk.gvog_dup) {
            out.xk.gvog_hits = std::max(out.xk.gvog_hits, sent_out.gvog_hits);
            out.xk.gvog_core5 = std::max(out.xk.gvog_core5, sent_out.gvog_core5);
            out.xk.gvog_dup = std::max(out.xk.gvog_dup, sent_out.gvog_dup);
            out.xk.gvog_core5_dup = std::max(out.xk.gvog_core5_dup, sent_out.gvog_core5_dup);
            out.xk.gvog_max_copy = std::max(out.xk.gvog_max_copy, sent_out.gvog_max_copy);
            out.xk.raw_ncldv_dup = std::max(out.xk.raw_ncldv_dup, sent_out.raw_ncldv_dup);
        }
    } else {
        out.xk = sent_out;
        out.xk.raw_euk_comp = 0.0f;
        out.xk.raw_fungi_comp = 0.0f;
    }

    // Unified 4-kingdom call (euk_nuclear checked before ncldv because eukaryotes share RNAPL/RNAPS/RNR/SFII with NCLDV!)
    float euk_best = std::max(out.xk.raw_euk_comp, out.xk.raw_fungi_comp);
    if (euk_best >= 20.0f && euk_best > out.raw_scg_comp) {
        out.kingdom_call = "euk_nuclear";
        out.compass_comp = euk_best;
        out.compass_cont = (out.xk.raw_fungi_comp >= out.xk.raw_euk_comp) ? out.xk.raw_fungi_dup : out.xk.raw_euk_dup;
    } else if (out.xk.gvog_hits >= 4 && out.xk.gvog_core5 >= 3 && out.total_bp <= 3500000 && out.raw_scg_comp < 30.0f) {
        out.kingdom_call = "ncldv";
        out.compass_comp = std::min(100.0f, 100.0f * float(out.xk.gvog_hits) / 8.0f);
        out.compass_cont = out.xk.raw_ncldv_dup;
    } else if (out.raw_scg_comp >= 10.0f) {
        out.kingdom_call = (out.domain == "Archaea") ? "archaea" : "bacteria";
        out.compass_comp = out.pred_comp;
        out.compass_cont = out.pred_cont;
    } else if ((out.amr.mob_hits + out.amr.mpf_hits) >= 1 && out.total_bp < 600000) {
        out.kingdom_call = "plasmid";
        out.compass_comp = 0.0f;
        out.compass_cont = 0.0f;
    } else {
        out.kingdom_call = "virus_or_unknown";
        out.compass_comp = 0.0f;
        out.compass_cont = 0.0f;
    }

    // U4: Cross-kingdom dual completeness chimera check across best prokaryote bank (Bacteria OR Archaea, no domain == "Bacteria" gate!)
    out.cross_king_chimera = (out.raw_scg_comp >= 50.0f && euk_best >= 35.0f) ? 1 : 0;

    // U4: Arbitrate rRNA labels strictly against kingdom_call; suppress & flag discordant rRNA hits!
    {
        int raw16 = out.has_16s, raw23 = out.has_23s, raw5 = out.has_5s, raw18 = out.has_18s, raw28 = out.has_28s;
        std::string rflags;
        auto add_rf = [&](const char* lbl) { if (!rflags.empty()) rflags += ';'; rflags += lbl; };
        if (raw16) add_rf("16S");
        if (raw23) add_rf("23S");
        if (raw5)  add_rf("5S");
        if (raw18) add_rf("18S");
        if (raw28) add_rf("28S");
        out.rrna_raw_flags = rflags.empty() ? "NONE" : rflags;

        if (out.kingdom_call == "bacteria" || out.kingdom_call == "archaea") {
            if (raw18 || raw28) {
                out.rrna_discordant = 1;
                out.has_18s = 0;
                out.has_28s = 0;
            }
        } else if (out.kingdom_call == "euk_nuclear") {
            // Eukaryotic 60S ribosomes contain 28S + 5.8S + 5S rRNA; only prokaryotic 16S/23S are discordant!
            if (raw16 || raw23) {
                out.rrna_discordant = 1;
                out.has_16s = 0;
                out.has_23s = 0;
            }
        } else {
            // Non-cellular / unassigned (ncldv, plasmid, virus_or_unknown): any cellular rRNA is discordant
            if (raw16 || raw23 || raw5 || raw18 || raw28) {
                out.rrna_discordant = 1;
                out.has_16s = 0;
                out.has_23s = 0;
                out.has_5s = 0;
                out.has_18s = 0;
                out.has_28s = 0;
            }
        }
    }

    // U5 (#C351): U5b is a cut validator (`bm-qc cutcheck`), NOT a bin-level chimera detector!
    // Multi-NCLDV chimera guard (#334 OKINAWA-V01): single-copy GVOG hallmark duplication!
    out.ncldv_chimera = (out.kingdom_call == "ncldv" && (out.xk.gvog_dup >= 2 || out.xk.gvog_max_copy >= 3)) ? 1 : 0;
    out.any_chimera = (out.cross_king_chimera || out.scguard_v2_flag || out.ncldv_chimera) ? 1 : 0;

    if (out.kingdom_call == "bacteria" || out.kingdom_call == "archaea") {
        out.qc_tier = out.pred_mimag;
    } else if (out.kingdom_call == "euk_nuclear") {
        if (out.compass_comp >= 90.0f && !out.any_chimera && (out.has_18s || out.has_28s)) out.qc_tier = "HQ_EUK";
        else if (out.compass_comp >= 50.0f && !out.any_chimera) out.qc_tier = "MQ_EUK";
        else out.qc_tier = "LQ_EUK";
    } else if (out.kingdom_call == "ncldv") {
        if (out.any_chimera || out.xk.gvog_dup >= 2) out.qc_tier = "CHIMERIC_NCLDV";
        else if (out.xk.gvog_hits >= 5 && out.xk.gvog_core5 >= 4 && out.xk.gvog_dup <= 1) out.qc_tier = "HQ_NCLDV";
        else out.qc_tier = "MQ_NCLDV";
    } else if (out.kingdom_call == "plasmid") {
        out.qc_tier = (out.amr.amr_hits > 0) ? "PLASMID_AMR" : "PLASMID";
    } else {
        out.qc_tier = (!out.euk_rdna_contigs.empty()) ? "EUK_RDNA_TRACE" : "LQ";
    }

}

static bool has_fa_ext(const std::string& s) {
    static const char* exts[] = {".fa", ".fna", ".fasta"};
    for (const char* e : exts) {
        size_t el = std::strlen(e);
        if (s.size() > el && s.compare(s.size() - el, el, e) == 0) return true;
    }
    return false;
}

static std::string strip_fa_ext(const std::string& fn) {
    static const char* exts[] = {".fasta", ".fna", ".fa"};
    for (const char* e : exts) {
        size_t el = std::strlen(e);
        if (fn.size() > el && fn.compare(fn.size() - el, el, e) == 0) return fn.substr(0, fn.size() - el);
    }
    return fn;
}

int main(int argc, char** argv) {
    if (argc >= 2 && std::string(argv[1]) == "cutcheck") {
        return bmqc::run_cutcheck_cli(argc - 1, argv + 1);
    }
    std::string bins_dir, bin_list, out_dir;
    std::string hmm_dir = "data/scg_markers";
    std::string model_dir = "crates/bm-qc/models";
    std::string xking_dir = "data/novelty_index";
    std::string dump_features_path, dump_tnf_path;
    bool extract_only = false;
    int threads = 8;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--bins" && i + 1 < argc) bins_dir = argv[++i];
        else if (a == "--bin-list" && i + 1 < argc) bin_list = argv[++i];
        else if (a == "--out" && i + 1 < argc) out_dir = argv[++i];
        else if (a == "--hmm-dir" && i + 1 < argc) hmm_dir = argv[++i];
        else if (a == "--model-dir" && i + 1 < argc) model_dir = argv[++i];
        else if (a == "--xking-dir" && i + 1 < argc) xking_dir = argv[++i];
        else if (a == "--dump-features" && i + 1 < argc) dump_features_path = argv[++i];
        else if (a == "--dump-tnf" && i + 1 < argc) dump_tnf_path = argv[++i];
        else if (a == "--extract-only") extract_only = true;
        else if (a == "--threads" && i + 1 < argc) threads = std::stoi(argv[++i]);
    }
    if ((bins_dir.empty() && bin_list.empty()) || out_dir.empty()) {
        std::cerr << "FastMAG-QC v1.0 (DEV inner-loop MAG quality compass & blind-spot auditor)\n"
                  << "Usage: fastmagqc (--bins DIR | --bin-list TSV) --out OUT_DIR "
                  << "[--hmm-dir DIR] [--model-dir DIR] [--threads N] [--extract-only] "
                  << "[--dump-features FILE] [--dump-tnf FILE]\n";
        return 1;
    }
    threads = std::max(1, threads);

    auto t0 = std::chrono::steady_clock::now();
    init_tables();

    auto bac = load_marker_list(hmm_dir + "/BAC120_MARKERS.txt");
    auto ar  = load_marker_list(hmm_dir + "/AR53_MARKERS.txt");
    std::unordered_map<std::string, std::string> mset;
    for (const auto& m : bac) mset[m] = (ar.count(m) ? "both" : "bac");
    for (const auto& m : ar) if (!mset.count(m)) mset[m] = "ar";

    std::vector<HmmProfile> hmms;
    load_hmm_gz(hmm_dir + "/pfam_markers.hmm.gz", true, 22.0f, mset, hmms);
    load_hmm_gz(hmm_dir + "/tigr_markers.hmm.gz", false, 22.0f, mset, hmms);
    std::sort(hmms.begin(), hmms.end(), [](const HmmProfile& a, const HmmProfile& b) { return a.acc < b.acc; });
    SeedIndex4 sidx;
    sidx.build(hmms, 10.6f, 380, 2.2f);

    fastmagqc::RnaProfile rna_prof;
    if (!rna_prof.load(model_dir + "/rrna_profile.bin")) {
        std::cerr << "ERROR: cannot load " << model_dir << "/rrna_profile.bin\n";
        return 1;
    }
    fastmagqc::FastMagQcModelBundle bundle;
    if (!extract_only) {
        if (!bundle.load(model_dir + "/fastmagqc_model.bin")) {
            std::cerr << "ERROR: cannot load " << model_dir << "/fastmagqc_model.bin (pass --extract-only to skip)\n";
            return 1;
        }
    }
    // Load Phase-2 4-kingdom HMM banks:
    //   - sent_hmms (25 compact HMMs: all 10 NCLDV hallmarks + 15 shortest universal euk sentinels -> loads in < 20 ms!)
    //   - xk_lazy (full 245 HMMs: eukaryota_odb12.2 + fungi_odb12.2 + NCLDV -> loaded lazily via std::call_once ONLY if a bin triggers need_full_euk!)
    std::vector<HmmProfile> sent_hmms;
    SeedIndex4 sent_sidx;
    LazyXKingBank xk_lazy;
    xk_lazy.xking_dir = xking_dir;
    xk_lazy.available = fs::exists(xking_dir + "/bmqc_xking_hmms.hmm.gz") && fs::exists(xking_dir + "/bmqc_xking_list.tsv");
    if (fs::exists(xking_dir + "/bmqc_sent_hmms.hmm.gz") && fs::exists(xking_dir + "/bmqc_sent_list.tsv")) {
        std::unordered_map<std::string, std::string> s_mset;
        std::ifstream sf(xking_dir + "/bmqc_sent_list.tsv");
        std::string sl;
        while (std::getline(sf, sl)) {
            std::istringstream iss(sl);
            std::string acc, bank;
            if (iss >> acc >> bank) s_mset[acc] = bank;
        }
        load_hmm_gz(xking_dir + "/bmqc_sent_hmms.hmm.gz", true, 24.0f, s_mset, sent_hmms);
        std::sort(sent_hmms.begin(), sent_hmms.end(), [](const HmmProfile& a, const HmmProfile& b) { return a.acc < b.acc; });
        sent_sidx.build(sent_hmms, 11.4f, 260, 2.5f);
    } else if (xk_lazy.available) {
        xk_lazy.ensure_loaded();
        std::vector<int> euk_idx;
        for (int i = 0; i < (int)xk_lazy.hmms.size(); ++i) {
            if (xk_lazy.hmms[i].set_name == "ncldv") sent_hmms.push_back(xk_lazy.hmms[i]);
            else if (xk_lazy.hmms[i].set_name == "euk" && xk_lazy.hmms[i].L <= 350) euk_idx.push_back(i);
        }
        std::sort(euk_idx.begin(), euk_idx.end(), [&](int a, int b) {
            return (xk_lazy.hmms[a].L != xk_lazy.hmms[b].L) ? (xk_lazy.hmms[a].L < xk_lazy.hmms[b].L) : (xk_lazy.hmms[a].acc < xk_lazy.hmms[b].acc);
        });
        for (size_t k = 0; k < std::min<size_t>(15, euk_idx.size()); ++k) sent_hmms.push_back(xk_lazy.hmms[euk_idx[k]]);
        std::sort(sent_hmms.begin(), sent_hmms.end(), [](const HmmProfile& a, const HmmProfile& b) { return a.acc < b.acc; });
        sent_sidx.build(sent_hmms, 11.4f, 260, 2.5f);
    }
    bmqc::AmrPlasmidMMap amr_db;
    if (fs::exists(xking_dir + "/bmqc_amr_pls.bin")) {
        amr_db.open(xking_dir + "/bmqc_amr_pls.bin");
    }
    auto t1 = std::chrono::steady_clock::now();

    std::vector<std::pair<std::string, std::string>> jobs;
    if (!bin_list.empty()) {
        std::ifstream bf(bin_list);
        std::string line;
        while (std::getline(bf, line)) {
            if (line.empty() || line[0] == '#') continue;
            std::istringstream iss(line);
            std::string bid, fp;
            if (iss >> bid >> fp) {
                if (bid == "bin_uid" || bid == "bin") continue;
                jobs.emplace_back(bid, fp);
            }
        }
    } else {
        for (const auto& ent : fs::directory_iterator(bins_dir)) {
            if (!ent.is_regular_file()) continue;
            std::string fn = ent.path().filename().string();
            if (!has_fa_ext(fn)) continue;
            jobs.emplace_back(strip_fa_ext(fn), ent.path().string());
        }
    }
    std::sort(jobs.begin(), jobs.end(), [](const auto& a, const auto& b) { return a.first < b.first; });

    const size_t NB = jobs.size();
    std::vector<BinResult> results(NB);
    std::atomic<size_t> next_i{0};

    // LPT (Longest Processing Time first) descending file-size dispatch eliminates tail stragglers while
    // preserving exact bin_id-sorted results[idx] order (#C58 5-way byte-exact determinism!)
    std::vector<size_t> lpt_ord(NB);
    for (size_t i = 0; i < NB; ++i) lpt_ord[i] = i;
    std::sort(lpt_ord.begin(), lpt_ord.end(), [&](size_t a, size_t b) {
        std::error_code ec1, ec2;
        auto sa = fs::file_size(jobs[a].second, ec1);
        auto sb = fs::file_size(jobs[b].second, ec2);
        return (sa != sb) ? (sa > sb) : (a < b);
    });
    auto worker = [&]() {
        while (true) {
            size_t wi = next_i.fetch_add(1);
            if (wi >= NB) break;
            size_t idx = lpt_ord[wi];
            process_bin(jobs[idx].first, jobs[idx].second, hmms, sidx, sent_hmms, sent_sidx, xk_lazy, amr_db, rna_prof, bundle, !extract_only, results[idx]);
        }
    };
    std::vector<std::thread> pool;
    for (int t = 0; t < threads; ++t) pool.emplace_back(worker);
    for (auto& th : pool) th.join();
    auto t2 = std::chrono::steady_clock::now();

    fs::create_directories(out_dir);
    std::ofstream out(out_dir + "/fastmagqc.tsv");
    out << "bin\tpred_comp\tpred_cont\traw_scg_comp\traw_scg_cont\tdomain\t"
        << "rrna_16S\trrna_23S\trrna_5S\ttrna_aa\tpred_gunc_prob\tpred_gunc_pass\tpred_gunc_css\t"
        << "scguard_v2_flag\tscguard_max_arc_z\tpred_mimag\tbp\tn_contigs\tn50\tgc\tt4_frac\n";
    out << std::fixed;
    size_t tot_bp = 0;
    std::vector<ScGuardRow> all_sg;
    for (const auto& r : results) {
        tot_bp += r.total_bp;
        out << r.bin_id << '\t'
            << std::setprecision(2) << r.pred_comp << '\t' << r.pred_cont << '\t'
            << r.raw_scg_comp << '\t' << r.raw_scg_cont << '\t' << r.domain << '\t'
            << r.has_16s << '\t' << r.has_23s << '\t' << r.has_5s << '\t' << r.trna_aa << '\t'
            << std::setprecision(4) << r.pred_gunc_prob << '\t' << r.pred_gunc_pass << '\t'
            << r.pred_gunc_css << '\t' << r.scguard_v2_flag << '\t'
            << std::setprecision(2) << r.scguard_max_arc_z << '\t' << r.pred_mimag << '\t'
            << r.total_bp << '\t' << r.n_contigs << '\t' << r.n50 << '\t'
            << std::setprecision(4) << r.gc_mean << '\t' << r.t4_frac << '\n';
        for (const auto& sgr : r.scguard_rows) all_sg.push_back(sgr);
    }
    out.close();

    auto join_set = [](const std::set<std::string>& st) -> std::string {
        if (st.empty()) return "NONE";
        std::string s;
        bool first = true;
        for (const auto& x : st) { if (!first) s += ';'; s += x; first = false; }
        return s;
    };
    std::ofstream v2out(out_dir + "/bmqc_v2.tsv");
    v2out << "bin_id\tkingdom_call\tcompass_comp\tcompass_cont\traw_bac_ar_comp\traw_euk_comp\traw_fungi_comp\t"
          << "gvog_hits\tgvog_core5\tgvog_dup\tgvog_max_copy\tcross_king_chimera\t"
          << "scguard_flag\tany_chimera\tpred_gunc_prob\trrna_16S\trrna_23S\trrna_5S\trrna_18S\trrna_28S\trrna_discordant\trrna_raw_flags\ttrna_aa\t"
          << "amr_hits\tamr_classes\tamr_genes\tplasmid_mob\tplasmid_mpf\tqc_tier\tn_contigs\tgenome_bp\tgc\tcoding_density\teuk_rdna_n\teuk_rdna_contigs\n";
    v2out << std::fixed;
    for (const auto& r : results) {
        v2out << r.bin_id << '\t' << r.kingdom_call << '\t'
              << std::setprecision(2) << r.compass_comp << '\t' << r.compass_cont << '\t'
              << r.raw_scg_comp << '\t' << r.xk.raw_euk_comp << '\t' << r.xk.raw_fungi_comp << '\t'
              << r.xk.gvog_hits << '\t' << r.xk.gvog_core5 << '\t' << r.xk.gvog_dup << '\t' << r.xk.gvog_max_copy << '\t'
              << r.cross_king_chimera << '\t'
              << r.scguard_v2_flag << '\t' << r.any_chimera << '\t' << std::setprecision(4) << r.pred_gunc_prob << '\t'
              << r.has_16s << '\t' << r.has_23s << '\t' << r.has_5s << '\t' << r.has_18s << '\t' << r.has_28s << '\t'
              << r.rrna_discordant << '\t' << r.rrna_raw_flags << '\t' << r.trna_aa << '\t'
              << r.amr.amr_hits << '\t' << join_set(r.amr.amr_classes) << '\t' << join_set(r.amr.amr_genes) << '\t'
              << r.amr.mob_hits << '\t' << r.amr.mpf_hits << '\t' << r.qc_tier << '\t'
              << r.n_contigs << '\t' << r.total_bp << '\t' << std::setprecision(4) << r.gc_mean << '\t' << r.coding_density << '\t'
              << r.euk_rdna_contigs.size() << '\t' << join_set(r.euk_rdna_contigs) << '\n';
    }
    v2out.close();
    std::ofstream kout(out_dir + "/kingdom_calls.tsv");
    kout << "bin_id\tkingdom_call\tqc_tier\trrna_discordant\teuk_rdna_n\teuk_rdna_contigs\n";
    for (const auto& r : results) {
        kout << r.bin_id << '\t' << r.kingdom_call << '\t' << r.qc_tier << '\t'
             << r.rrna_discordant << '\t' << r.euk_rdna_contigs.size() << '\t'
             << join_set(r.euk_rdna_contigs) << '\n';
    }
    kout.close();

    std::sort(all_sg.begin(), all_sg.end(), [](const ScGuardRow& a, const ScGuardRow& b) {
        if (a.bin_id != b.bin_id) return a.bin_id < b.bin_id;
        return a.contig_name < b.contig_name;
    });
    std::ofstream sg_out(out_dir + "/scguard_v2.tsv");
    sg_out << "bin\tcontig\tlength\tarc_z\tclu_delta\tv1_flag\tvetoed\tv2_flag\tminor_frac\tmk_total\tmk_B\tmk_dup_AB\tmode\n";
    sg_out << std::fixed;
    for (const auto& row : all_sg) {
        sg_out << row.bin_id << '\t' << row.contig_name << '\t' << row.length << '\t'
               << std::setprecision(2) << row.sg.arc_z << '\t' << std::setprecision(4) << row.sg.clu_delta << '\t'
               << (row.sg.v1_flag ? 1 : 0) << '\t' << (row.sg.vetoed ? 1 : 0) << '\t' << (row.sg.v2_flag ? 1 : 0) << '\t'
               << row.sg.minor_frac << '\t' << row.sg.mk_total << '\t' << row.sg.mk_B << '\t'
               << row.sg.mk_dup_AB << '\t' << row.sg.mode << '\n';
    }
    sg_out.close();

    if (!dump_features_path.empty()) {
        std::ofstream ff(dump_features_path);
        ff << "bin";
        for (int k = 0; k < N_BASE_FEAT; ++k) ff << '\t' << BASE_FEAT_NAMES[k];
        for (int h = 0; h < N_SCG_HMMS; ++h) ff << "\tm_" << h;
        ff << "\trna_16s_full\trna_16s_exact\trna_23s_full\trna_23s_exact\trna_5s_bits\ttrna_aa_cnt\n";
        ff << std::setprecision(6);
        for (const auto& r : results) {
            ff << r.bin_id;
            for (int k = 0; k < N_FEATURES; ++k) ff << '\t' << r.feat[k];
            ff << '\t' << r.rna.max_16s_full << '\t' << r.rna.max_16s_exact
               << '\t' << r.rna.max_23s_full << '\t' << r.rna.max_23s_exact
               << '\t' << r.rna.max_5s_bits << '\t' << r.rna.trna_aa_cnt << '\n';
        }
    }

    if (!dump_tnf_path.empty()) {
        std::ofstream tf(dump_tnf_path);
        tf << "bin";
        for (int j = 0; j < 136; ++j) tf << "\tt" << j;
        tf << '\n';
        tf << std::setprecision(5);
        for (const auto& r : results) {
            tf << r.bin_id;
            for (int j = 0; j < 136; ++j) tf << '\t' << r.bin_tnf_clr[j];
            tf << '\n';
        }
    }

    double d_load = std::chrono::duration<double>(t1 - t0).count();
    double d_run  = std::chrono::duration<double>(t2 - t1).count();
    double d_tot  = std::chrono::duration<double>(t2 - t0).count();
    std::cerr << "[FastMAG-QC v1.0] bins=" << NB << " (" << std::fixed << std::setprecision(1)
              << (tot_bp / 1e6) << " Mb) | load=" << std::setprecision(2) << d_load
              << "s | scan=" << d_run << "s | TOTAL=" << d_tot << "s (" << threads
              << "t, " << std::setprecision(1) << (tot_bp / 1e6 / std::max(d_run, 1e-6)) << " Mb/s)\n";
    return 0;
}
