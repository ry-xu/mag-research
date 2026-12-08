#pragma once
// Pure-C++20 zero-dependency GBDT forest evaluator for FastMAG-QC v1.0.
// Loads compact binary fastmagqc_model.bin (exported from scikit-learn GBDTs)
// and reproduces predictions to < 1e-6 in < 0.05 ms per bin.

#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace fastmagqc {

struct GbdtNode {
    int32_t feature;    // -1 if leaf
    int32_t left;       // left child index (value <= threshold)
    int32_t right;      // right child index (value > threshold)
    float threshold;    // split threshold or leaf value if feature == -1
};

struct GbdtTree {
    std::vector<GbdtNode> nodes;

    inline double eval(const float* x) const {
        int idx = 0;
        while (true) {
            const GbdtNode& nd = nodes[idx];
            if (nd.feature < 0) return (double)nd.threshold;
            float v = x[nd.feature];
            // NaN goes left consistently with training imputation
            idx = (!(v > nd.threshold)) ? nd.left : nd.right;
        }
    }
};

struct GbdtModel {
    double init_val = 0.0;
    double lr = 1.0;
    std::vector<GbdtTree> trees;

    double predict_raw(const float* x) const {
        double s = init_val;
        for (const auto& t : trees) s += lr * t.eval(x);
        return s;
    }

    double predict_prob(const float* x) const {
        double z = predict_raw(x);
        if (z >= 0.0) {
            double ez = std::exp(-z);
            return 1.0 / (1.0 + ez);
        } else {
            double ez = std::exp(z);
            return ez / (1.0 + ez);
        }
    }
};

struct FastMagQcModelBundle {
    uint32_t n_features = 0;
    float thr_16s_full = 220.0f;
    float thr_16s_part = 140.0f;
    float thr_23s_full = 300.0f;
    float thr_23s_part = 180.0f;
    float thr_5s_comb  = 110.0f;
    float thr_gunc_prob = 0.50f;
    int32_t trna_min_score = 52;
    GbdtModel comp_model;
    GbdtModel cont_model;
    GbdtModel gunc_prob_model;
    GbdtModel gunc_css_model;
    bool loaded = false;

    static bool read_model(std::ifstream& f, GbdtModel& m) {
        double init_v = 0.0, lr_v = 1.0;
        uint32_t n_trees = 0;
        f.read(reinterpret_cast<char*>(&init_v), 8);
        f.read(reinterpret_cast<char*>(&lr_v), 8);
        f.read(reinterpret_cast<char*>(&n_trees), 4);
        if (!f) return false;
        m.init_val = init_v;
        m.lr = lr_v;
        m.trees.resize(n_trees);
        for (uint32_t t = 0; t < n_trees; ++t) {
            uint32_t n_nodes = 0;
            f.read(reinterpret_cast<char*>(&n_nodes), 4);
            if (!f) return false;
            m.trees[t].nodes.resize(n_nodes);
            f.read(reinterpret_cast<char*>(m.trees[t].nodes.data()),
                   static_cast<std::streamsize>(n_nodes * sizeof(GbdtNode)));
            if (!f) return false;
        }
        return true;
    }

    bool load(const std::string& path) {
        std::ifstream f(path, std::ios::binary);
        if (!f) return false;
        char magic[4];
        uint32_t ver = 0;
        f.read(magic, 4);
        f.read(reinterpret_cast<char*>(&ver), 4);
        f.read(reinterpret_cast<char*>(&n_features), 4);
        if (!f || std::memcmp(magic, "FMQC", 4) != 0 || ver != 1) return false;
        f.read(reinterpret_cast<char*>(&thr_16s_full), 4);
        f.read(reinterpret_cast<char*>(&thr_16s_part), 4);
        f.read(reinterpret_cast<char*>(&thr_23s_full), 4);
        f.read(reinterpret_cast<char*>(&thr_23s_part), 4);
        f.read(reinterpret_cast<char*>(&thr_5s_comb), 4);
        f.read(reinterpret_cast<char*>(&thr_gunc_prob), 4);
        f.read(reinterpret_cast<char*>(&trna_min_score), 4);
        if (!f) return false;
        if (!read_model(f, comp_model)) return false;
        if (!read_model(f, cont_model)) return false;
        if (!read_model(f, gunc_prob_model)) return false;
        if (!read_model(f, gunc_css_model)) return false;
        loaded = true;
        return true;
    }
};

} // namespace fastmagqc
