#pragma once
// gbdt_forest.hpp — Zero-Dependency Native C++20 Multi-Head GBDT Forest & Tree-Variance Evaluator
// for BetterCheck-CPU v1.0 & CheckM2-99% Uncertainty Triage.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace bettercheck {

struct TreeNode {
    int32_t feature;   // -1 if leaf
    int32_t left;      // value <= threshold (and NaN)
    int32_t right;     // value > threshold
    float threshold;   // split threshold, or leaf value when feature < 0
};

struct DecisionTree {
    std::vector<TreeNode> nodes;

    inline double eval(const float* x) const {
        int idx = 0;
        while (true) {
            const TreeNode& nd = nodes[idx];
            if (nd.feature < 0) return static_cast<double>(nd.threshold);
            float v = x[nd.feature];
            idx = (!(v > nd.threshold)) ? nd.left : nd.right;
        }
    }
};

struct GbdtHead {
    double init_val = 0.0;
    double lr = 1.0;
    std::vector<DecisionTree> trees;

    double predict(const float* x) const {
        double s = init_val;
        for (const auto& t : trees) {
            s += lr * t.eval(x);
        }
        return s;
    }

    // Predicts both full ensemble output and prefix-vs-full half-forest disagreement (uncertainty proxy for Tier-2 routing!)
    std::pair<double, double> predict_with_uncertainty(const float* x) const {
        if (trees.empty()) return {init_val, 0.0};
        double s_full = init_val;
        double s_half = init_val;
        size_t half_n = std::max<size_t>(1, trees.size() / 2);
        // Also compute even-tree vs odd-tree jackknife spread!
        double s_even = init_val, s_odd = init_val;
        for (size_t i = 0; i < trees.size(); ++i) {
            double v = lr * trees[i].eval(x);
            s_full += v;
            if (i < half_n) s_half += v;
            if ((i & 1) == 0) s_even += 2.0 * v;
            else s_odd += 2.0 * v;
        }
        double u = 0.5 * std::abs(s_even - s_odd) + 0.5 * std::abs(s_full - s_half);
        return {s_full, u};
    }
};

struct BetterCheckModelBundle {
    uint32_t n_features = 0;
    // Head 0 & 1: CheckM2-compatible Completeness residual & log1p(Contamination) (used by Tier 2 CheckM2-99% & --checkm2-compat)
    GbdtHead cm2_comp_res_head;
    GbdtHead cm2_cont_log_head;
    // Head 2 & 3: Truth-calibrated BetterCheck Completeness residual & log1p(Contamination) (multi-code, CPR, strain-aware!)
    GbdtHead true_comp_res_head;
    GbdtHead true_cont_log_head;
    bool loaded = false;

    static bool read_head(std::ifstream& f, GbdtHead& h) {
        double iv = 0.0, lrv = 1.0;
        uint32_t nt = 0;
        f.read(reinterpret_cast<char*>(&iv), 8);
        f.read(reinterpret_cast<char*>(&lrv), 8);
        f.read(reinterpret_cast<char*>(&nt), 4);
        if (!f) return false;
        h.init_val = iv;
        h.lr = lrv;
        h.trees.resize(nt);
        for (uint32_t t = 0; t < nt; ++t) {
            uint32_t nn = 0;
            f.read(reinterpret_cast<char*>(&nn), 4);
            if (!f || nn == 0 || nn > 100000) return false;
            h.trees[t].nodes.resize(nn);
            f.read(reinterpret_cast<char*>(h.trees[t].nodes.data()),
                   static_cast<std::streamsize>(nn * sizeof(TreeNode)));
            if (!f) return false;
        }
        return true;
    }

    bool load(const std::string& path) {
        std::ifstream f(path, std::ios::binary);
        if (!f) return false;
        char magic[8];
        uint32_t ver = 0;
        f.read(magic, 8);
        f.read(reinterpret_cast<char*>(&ver), 4);
        f.read(reinterpret_cast<char*>(&n_features), 4);
        if (!f || std::memcmp(magic, "BCGBDT01", 8) != 0 || ver != 1) return false;
        if (!read_head(f, cm2_comp_res_head)) return false;
        if (!read_head(f, cm2_cont_log_head)) return false;
        if (!read_head(f, true_comp_res_head)) return false;
        if (!read_head(f, true_cont_log_head)) return false;
        loaded = true;
        return true;
    }
};

} // namespace bettercheck
