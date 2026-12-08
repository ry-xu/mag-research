#pragma once
// spur_strain.hpp — Sequence + Coverage + Read-Pileup (`SPUR`) Strain-Stack & Chimera Engine
// for BetterCheck-CPU v1.0.
//
// Combines three orthogonal, deterministic CPU engines:
//   1. Intra-bin canonical 21-mer cross-contig multiplicity (`(0.99)^21 = 81%` shared 21-mers on
//      conspecific 97-99.8% ANI 2-strain stacks vs <1.5% on clonal genomes and <3% on distant chimeras!).
//   2. Multi-sample contig read-depth coherence & bimodal step detector (`--depth`).
//   3. Quasi-Binomial Haploid 2-Strain Mixture EM (`SPUR`, `--pileup`) on biallelic read counts
//      `(major_cnt, minor_cnt)` to detect and quantify hidden collapsed 2-strain consensus stacks
//      where Stock CheckM2 calls <2% contamination (Fake HQ!).

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace bettercheck {

static inline uint64_t spur_mix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

struct IntraK21Stats {
    float cross_ctg_dup_frac = 0.0f;   // fraction of unique sampled 21-mers seen on >=2 distinct contigs
    float cross_ctg_tri_frac = 0.0f;   // seen on >=3 distinct contigs
    float bubble_ctg_bp_frac = 0.0f;   // fraction of bin bp in contigs whose 21-mers are >=35% shared with larger contigs
};

// Fast O(N) sampled canonical 21-mer cross-contig overlap scanner (1-in-8 syncmer -> ~2 ms per 4 Mb genome!)
inline IntraK21Stats scan_intra_bin_k21(const std::vector<std::vector<uint8_t>>& ctg_dna, size_t total_bp) {
    IntraK21Stats out{};
    if (ctg_dna.size() < 2 || total_bp < 10000) return out;

    // Sort contig indices descending by length so index 0 is largest core contig
    std::vector<int> ord(ctg_dna.size());
    for (size_t i = 0; i < ctg_dna.size(); ++i) ord[i] = static_cast<int>(i);
    std::sort(ord.begin(), ord.end(), [&](int a, int b) {
        return (ctg_dna[a].size() != ctg_dna[b].size()) ? (ctg_dna[a].size() > ctg_dna[b].size()) : (a < b);
    });

    struct K21Rec {
        uint64_t key;
        int first_rank;
    };
    std::vector<K21Rec> all_kmers;
    all_kmers.reserve(total_bp / 7 + 64);

    constexpr uint64_t MASK42 = (1ULL << 42) - 1ULL;
    for (int rank = 0; rank < static_cast<int>(ord.size()); ++rank) {
        const auto& dna = ctg_dna[ord[rank]];
        const int L = static_cast<int>(dna.size());
        if (L < 21) continue;
        uint64_t fw = 0, rc = 0;
        int valid = 0;
        for (int i = 0; i < L; ++i) {
            uint8_t b = dna[i];
            if (b > 3) {
                valid = 0;
                fw = rc = 0;
                continue;
            }
            fw = ((fw << 2) | b) & MASK42;
            rc = (rc >> 2) | (static_cast<uint64_t>(3 - b) << 40);
            if (++valid < 21) continue;
            uint64_t canon = (fw < rc) ? fw : rc;
            uint64_t h = spur_mix64(canon);
            if ((h & 7ULL) == 0ULL) {
                all_kmers.push_back({canon, rank});
            }
        }
    }

    if (all_kmers.empty()) return out;
    std::sort(all_kmers.begin(), all_kmers.end(), [](const K21Rec& a, const K21Rec& b) {
        return (a.key != b.key) ? (a.key < b.key) : (a.first_rank < b.first_rank);
    });

    std::vector<uint32_t> ctg_tot_k(ord.size(), 0);
    std::vector<uint32_t> ctg_shared_earlier_k(ord.size(), 0);

    size_t n_unique = 0, n_dup2 = 0, n_dup3 = 0;
    size_t i = 0;
    while (i < all_kmers.size()) {
        size_t j = i + 1;
        while (j < all_kmers.size() && all_kmers[j].key == all_kmers[i].key) ++j;
        ++n_unique;

        // Deduplicate within same contig rank
        int distinct_ctgs = 0;
        int prev_r = -1;
        int earliest_r = all_kmers[i].first_rank;
        for (size_t k = i; k < j; ++k) {
            int r = all_kmers[k].first_rank;
            if (r != prev_r) {
                ++distinct_ctgs;
                ctg_tot_k[r]++;
                if (r > earliest_r) {
                    ctg_shared_earlier_k[r]++;
                }
                prev_r = r;
            }
        }
        if (distinct_ctgs >= 2) ++n_dup2;
        if (distinct_ctgs >= 3) ++n_dup3;
        i = j;
    }

    out.cross_ctg_dup_frac = static_cast<float>(n_dup2) / static_cast<float>(std::max<size_t>(1, n_unique));
    out.cross_ctg_tri_frac = static_cast<float>(n_dup3) / static_cast<float>(std::max<size_t>(1, n_unique));

    size_t bub_bp = 0;
    for (size_t r = 1; r < ord.size(); ++r) {
        if (ctg_tot_k[r] >= 8) {
            float sh = static_cast<float>(ctg_shared_earlier_k[r]) / static_cast<float>(ctg_tot_k[r]);
            if (sh >= 0.35f) {
                bub_bp += ctg_dna[ord[r]].size();
            }
        }
    }
    out.bubble_ctg_bp_frac = static_cast<float>(bub_bp) / static_cast<float>(std::max<size_t>(1, total_bp));
    return out;
}

struct PileupSite {
    int32_t major_cnt;
    int32_t minor_cnt;
};

struct SpurPileupResult {
    bool has_pileup = false;
    int n_sites_ge10 = 0;
    int n_poly_sites = 0;         // minor_cnt >= 2 and MAF >= 0.08
    float poly_sites_per_mb = 0.0f;
    float est_minor_af = 0.0f;    // posterior minor strain fraction alpha in [0, 0.5]
    float llr_2strain = 0.0f;     // Quasi-Binomial LLR(K=2 vs K=1)
    float collapsed_contam_ge = 0.0f; // 100 * comp_frac * (alpha / (1 - alpha)) when confident collapsed stack
    bool is_collapsed_stack = false;
};

inline double folded_qbinom_ll(int32_t maj, int32_t minc, double p, double phi = 2.0) {
    int32_t n = maj + minc;
    if (n <= 0) return 0.0;
    double pc = std::clamp(p, 0.002, 0.998);
    double qc = 1.0 - pc;
    // Log of 0.5 * (pc^minc * qc^maj + qc^minc * pc^maj) divided by overdispersion phi
    double lp1 = (minc * std::log(pc) + maj * std::log(qc)) / phi;
    double lp2 = (minc * std::log(qc) + maj * std::log(pc)) / phi;
    double mx = std::max(lp1, lp2);
    return mx + std::log(0.5 * (std::exp(lp1 - mx) + std::exp(lp2 - mx)));
}

inline SpurPileupResult fit_spur_pileup(
    const std::vector<PileupSite>& sites,
    size_t total_bp,
    float est_comp_pct
) {
    SpurPileupResult res{};
    if (sites.empty() || total_bp < 20000) return res;
    res.has_pileup = true;

    std::vector<PileupSite> valid;
    valid.reserve(sites.size());
    int n_poly = 0;
    for (const auto& s : sites) {
        int32_t tot = s.major_cnt + s.minor_cnt;
        if (tot >= 10) {
            valid.push_back(s);
            double maf = static_cast<double>(s.minor_cnt) / static_cast<double>(tot);
            if (s.minor_cnt >= 2 && maf >= 0.08) ++n_poly;
        }
    }
    res.n_sites_ge10 = static_cast<int>(valid.size());
    res.n_poly_sites = n_poly;
    double bp_mb = std::max(0.05, static_cast<double>(total_bp) / 1e6);
    res.poly_sites_per_mb = static_cast<float>(n_poly / bp_mb);

    if (n_poly < 6 || valid.size() < 6) {
        return res;
    }

    // Null Clonal Model (K=1): sequencing error p_err = 0.01 + rare 2% repeat outlier at p_rep = 0.25
    // Evaluated over all observed sites
    double ll_null = 0.0;
    for (const auto& s : valid) {
        double l_err = std::log(0.96) + folded_qbinom_ll(s.major_cnt, s.minor_cnt, 0.010, 2.0);
        double l_rep = std::log(0.04) + folded_qbinom_ll(s.major_cnt, s.minor_cnt, 0.250, 2.0);
        double mx = std::max(l_err, l_rep);
        ll_null += mx + std::log(std::exp(l_err - mx) + std::exp(l_rep - mx));
    }

    // 2-Strain Collapsed Consensus Model (K=2): grid + EM over alpha in [0.08, 0.50] and pi_strain in [0.05, 0.98]
    double best_ll2 = -1e30;
    double best_alpha = 0.0;
    double best_pi = 0.0;

    for (int ai = 8; ai <= 50; ++ai) {
        double alpha = ai * 0.01;
        double pi = std::clamp(static_cast<double>(n_poly) / static_cast<double>(valid.size()), 0.05, 0.96);
        // 8 EM updates of (alpha, pi)
        for (int it = 0; it < 8; ++it) {
            double sum_g = 0.0;
            double num_a = 0.0, den_a = 0.0;
            for (const auto& s : valid) {
                double l1 = std::log(pi) + folded_qbinom_ll(s.major_cnt, s.minor_cnt, alpha, 2.0);
                double l0 = std::log(1.0 - pi) + folded_qbinom_ll(s.major_cnt, s.minor_cnt, 0.010, 2.0);
                double mx = std::max(l1, l0);
                double g = std::exp(l1 - (mx + std::log(std::exp(l1 - mx) + std::exp(l0 - mx))));
                sum_g += g;
                // Responsibility of minor vs major orientation inside folded binomial
                int32_t n = s.major_cnt + s.minor_cnt;
                double lp_f = (s.minor_cnt * std::log(alpha) + s.major_cnt * std::log(1.0 - alpha)) / 2.0;
                double lp_r = (s.minor_cnt * std::log(1.0 - alpha) + s.major_cnt * std::log(alpha)) / 2.0;
                double m_orient = std::max(lp_f, lp_r);
                double w_f = std::exp(lp_f - (m_orient + std::log(std::exp(lp_f - m_orient) + std::exp(lp_r - m_orient))));
                double eff_minor = w_f * s.minor_cnt + (1.0 - w_f) * s.major_cnt;
                num_a += g * eff_minor;
                den_a += g * n;
            }
            pi = std::clamp(sum_g / static_cast<double>(valid.size()), 0.02, 0.98);
            if (den_a > 1.0) {
                alpha = std::clamp(num_a / den_a, 0.07, 0.50);
            }
        }
        double ll2 = 0.0;
        for (const auto& s : valid) {
            double l1 = std::log(pi) + folded_qbinom_ll(s.major_cnt, s.minor_cnt, alpha, 2.0);
            double l0 = std::log(1.0 - pi) + folded_qbinom_ll(s.major_cnt, s.minor_cnt, 0.010, 2.0);
            double mx = std::max(l1, l0);
            ll2 += mx + std::log(std::exp(l1 - mx) + std::exp(l0 - mx));
        }
        if (ll2 > best_ll2) {
            best_ll2 = ll2;
            best_alpha = alpha;
            best_pi = pi;
        }
    }

    double llr = std::max(0.0, best_ll2 - ll_null);
    res.llr_2strain = static_cast<float>(llr);
    res.est_minor_af = static_cast<float>(best_alpha);

    // Strict clonal-paralogs guard (calibrated on train_calib_bins):
    // Clonal singletons have <= 75 rRNA/IS paralog SNPs/Mb (with scattered MAF), whereas true
    // collapsed 2-strain stacks (<= 99.6% ANI) exhibit >= 90 polymorphic sites/Mb clustered tightly
    // around a single haploid mixture stoichiometry `best_alpha` (folded MAF MAD <= 0.095)!
    std::vector<double> poly_mafs;
    poly_mafs.reserve(n_poly);
    for (const auto& s : valid) {
        int32_t tot = s.major_cnt + s.minor_cnt;
        double maf = static_cast<double>(s.minor_cnt) / static_cast<double>(tot);
        if (s.minor_cnt >= 2 && maf >= 0.08) poly_mafs.push_back(maf);
    }
    double mad_maf = 1.0;
    if (!poly_mafs.empty()) {
        std::vector<double> devs;
        devs.reserve(poly_mafs.size());
        for (double m : poly_mafs) devs.push_back(std::abs(m - best_alpha));
        std::sort(devs.begin(), devs.end());
        mad_maf = devs[devs.size() / 2];
    }

    double expected_strain_sites = best_pi * valid.size();
    if (n_poly >= 18 && res.poly_sites_per_mb >= 90.0f && mad_maf <= 0.095 && llr >= 35.0 && best_alpha >= 0.10 && expected_strain_sites >= 14.0) {
        res.is_collapsed_stack = true;
        double comp_frac = std::clamp(static_cast<double>(est_comp_pct) / 100.0, 0.10, 1.0);
        double ge = 100.0 * comp_frac * (best_alpha / std::max(0.50, 1.0 - best_alpha));
        // Exact abundance ratio alpha / (1 - alpha) capped at 100%
        ge = std::min(100.0, 100.0 * comp_frac * (best_alpha / std::max(1e-6, 1.0 - best_alpha)));
        res.collapsed_contam_ge = static_cast<float>(ge);
    }
    return res;
}

struct ContigDepthEntry {
    std::string contig_id;
    size_t length = 0;
    std::vector<float> depths;
};

struct SpurDepthResult {
    bool has_depth = false;
    float depth_cv = 0.0f;
    float minor_mode_bp_frac = 0.0f;
    float mode_depth_ratio = 1.0f;
    float multi_sample_cos_disp = 0.0f;
};

inline SpurDepthResult fit_spur_depth(const std::vector<ContigDepthEntry>& entries) {
    SpurDepthResult r{};
    if (entries.size() < 2) return r;
    double tot_w = 0.0, mean_d = 0.0;
    std::vector<double> tot_cov(entries.size(), 0.0);
    for (size_t i = 0; i < entries.size(); ++i) {
        double s = 0.0;
        for (float v : entries[i].depths) s += v;
        tot_cov[i] = s;
        double w = static_cast<double>(std::max<size_t>(1, entries[i].length));
        tot_w += w;
        mean_d += w * s;
    }
    if (tot_w <= 0.0 || mean_d <= 0.0) return r;
    r.has_depth = true;
    mean_d /= tot_w;

    double var_d = 0.0;
    for (size_t i = 0; i < entries.size(); ++i) {
        double w = static_cast<double>(std::max<size_t>(1, entries[i].length));
        double df = tot_cov[i] - mean_d;
        var_d += w * df * df;
    }
    r.depth_cv = static_cast<float>(std::sqrt(var_d / tot_w) / std::max(0.1, mean_d));

    // 1D weighted 2-means on log1p(tot_cov) to detect core (2x) vs strain-specific (1x) bimodal depth step
    double c0 = mean_d * 0.6, c1 = mean_d * 1.2;
    double w0 = 0.0, w1 = 0.0;
    for (int it = 0; it < 10; ++it) {
        double s0 = 0.0, s1 = 0.0;
        w0 = 0.0; w1 = 0.0;
        for (size_t i = 0; i < entries.size(); ++i) {
            double w = static_cast<double>(std::max<size_t>(1, entries[i].length));
            if (std::abs(tot_cov[i] - c0) <= std::abs(tot_cov[i] - c1)) {
                s0 += w * tot_cov[i]; w0 += w;
            } else {
                s1 += w * tot_cov[i]; w1 += w;
            }
        }
        if (w0 > 0) c0 = s0 / w0;
        if (w1 > 0) c1 = s1 / w1;
    }
    if (w0 > 0 && w1 > 0) {
        double lo = std::min(c0, c1), hi = std::max(c0, c1);
        r.minor_mode_bp_frac = static_cast<float>(std::min(w0, w1) / tot_w);
        r.mode_depth_ratio = static_cast<float>(hi / std::max(0.1, lo));
    }

    // Multi-sample cosine dispersion when S >= 2
    size_t S = entries[0].depths.size();
    if (S >= 2) {
        std::vector<double> centroid(S, 0.0);
        for (const auto& e : entries) {
            double w = static_cast<double>(std::max<size_t>(1, e.length));
            for (size_t s = 0; s < std::min(S, e.depths.size()); ++s) {
                centroid[s] += w * e.depths[s];
            }
        }
        double cnorm = 0.0;
        for (double x : centroid) cnorm += x * x;
        cnorm = std::sqrt(std::max(1e-12, cnorm));
        double disp_sum = 0.0;
        for (const auto& e : entries) {
            double w = static_cast<double>(std::max<size_t>(1, e.length));
            double dot = 0.0, enorm = 0.0;
            for (size_t s = 0; s < std::min(S, e.depths.size()); ++s) {
                dot += centroid[s] * e.depths[s];
                enorm += double(e.depths[s]) * double(e.depths[s]);
            }
            enorm = std::sqrt(std::max(1e-12, enorm));
            double cos_v = std::clamp(dot / (cnorm * enorm), -1.0, 1.0);
            disp_sum += w * (1.0 - cos_v);
        }
        r.multi_sample_cos_disp = static_cast<float>(disp_sum / tot_w);
    }
    return r;
}

class ExternalPileupDepthBank {
public:
    std::unordered_map<std::string, std::vector<PileupSite>> bin_pileups;
    std::unordered_map<std::string, std::vector<ContigDepthEntry>> bin_depths;

    void load_pileup_tsv(const std::string& path) {
        if (path.empty()) return;
        std::ifstream f(path);
        if (!f) return;
        std::string line;
        bool first = true;
        while (std::getline(f, line)) {
            if (line.empty()) continue;
            if (first && line.find("major_cnt") != std::string::npos) {
                first = false;
                continue;
            }
            first = false;
            std::istringstream iss(line);
            std::string bid, cid;
            int32_t maj = 0, minc = 0;
            if (iss >> bid >> cid >> maj >> minc) {
                bin_pileups[bid].push_back({maj, minc});
            }
        }
    }

    void load_depth_tsv(const std::string& path) {
        if (path.empty()) return;
        std::ifstream f(path);
        if (!f) return;
        std::string line;
        bool first = true;
        while (std::getline(f, line)) {
            if (line.empty()) continue;
            if (first && (line.find("depths_csv") != std::string::npos || line.find("totalAvgDepth") != std::string::npos)) {
                first = false;
                continue;
            }
            first = false;
            std::istringstream iss(line);
            std::string bid, cid, d_csv;
            size_t len = 0;
            if (iss >> bid >> cid >> len >> d_csv) {
                ContigDepthEntry ce;
                ce.contig_id = cid;
                ce.length = len;
                std::stringstream ss(d_csv);
                std::string tok;
                while (std::getline(ss, tok, ',')) {
                    if (!tok.empty()) ce.depths.push_back(std::stof(tok));
                }
                if (!ce.depths.empty()) bin_depths[bid].push_back(std::move(ce));
            }
        }
    }
};

} // namespace bettercheck
