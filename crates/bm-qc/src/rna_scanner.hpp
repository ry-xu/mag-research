#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace fastmagqc {

struct Rna5sProfile {
    int L = 0;
    std::vector<int8_t> q2; // [L * 4] quarter-bit log2-odds
    // 6-mer seed posting lists (4096 buckets -> column positions)
    std::array<std::vector<uint16_t>, 4096> seeds;
};

struct RnaProfile {
    // Flat L2-resident 10-mer lookup tables (2 MB total): bit7 = is_exact, bits0..6 = Q3 weight
    std::vector<uint8_t> w16;   // 1<<20
    std::vector<uint8_t> w23;   // 1<<20
    std::vector<Rna5sProfile> profs_5s; // Bac-5S, Arc-5S
    bool loaded = false;

    bool load(const std::string& path) {
        std::ifstream f(path, std::ios::binary);
        if (!f) return false;
        char magic[4];
        uint32_t ver = 0, n10 = 0, n5p = 0;
        f.read(magic, 4);
        f.read(reinterpret_cast<char*>(&ver), 4);
        f.read(reinterpret_cast<char*>(&n10), 4);
        f.read(reinterpret_cast<char*>(&n5p), 4);
        if (!f || std::memcmp(magic, "RRN3", 4) != 0 || ver != 3) return false;
        w16.assign(1u << 20, 0);
        w23.assign(1u << 20, 0);
        for (uint32_t i = 0; i < n10; ++i) {
            uint32_t km = 0; uint8_t cls = 0, wb = 0;
            f.read(reinterpret_cast<char*>(&km), 4);
            f.read(reinterpret_cast<char*>(&cls), 1);
            f.read(reinterpret_cast<char*>(&wb), 1);
            if (km < (1u << 20)) {
                if (cls == 0) w16[km] = wb;
                else if (cls == 1) w23[km] = wb;
            }
        }
        profs_5s.clear();
        profs_5s.resize(n5p);
        for (uint32_t p = 0; p < n5p; ++p) {
            uint32_t L = 0, ns = 0;
            f.read(reinterpret_cast<char*>(&L), 4);
            f.read(reinterpret_cast<char*>(&ns), 4);
            if (!f) return false;
            profs_5s[p].L = (int)L;
            profs_5s[p].q2.resize(L * 4);
            f.read(reinterpret_cast<char*>(profs_5s[p].q2.data()), (std::streamsize)(L * 4));
            for (uint32_t s = 0; s < ns; ++s) {
                uint16_t km = 0, col = 0;
                f.read(reinterpret_cast<char*>(&km), 2);
                f.read(reinterpret_cast<char*>(&col), 2);
                if (km < 4096) profs_5s[p].seeds[km].push_back(col);
            }
        }
        loaded = true;
        return true;
    }
};

struct RnaScanResult {
    float max_16s_full = 0.0f;
    float max_16s_part = 0.0f;
    int max_16s_exact = 0;
    float max_23s_full = 0.0f;
    float max_23s_part = 0.0f;
    int max_23s_exact = 0;
    float max_5s_bits = 0.0f;
    int has_16s = 0;
    int has_23s = 0;
    int has_5s = 0;
    int n_trna_genes = 0;
    int trna_aa_cnt = 0;
    uint32_t trna_aa_mask = 0;
    // Optional per-threshold diagnostic AA20 masks (for DEV calibration only)
    uint32_t trna_mask_at[5] = {};
};

static inline uint8_t rna_b2i(char c) {
    switch (c) {
        case 'A': case 'a': return 0;
        case 'C': case 'c': return 1;
        case 'G': case 'g': return 2;
        case 'T': case 't': case 'U': case 'u': return 3;
        default: return 4;
    }
}

// Banded semi-global NW alignment of DNA slice s[off .. off+M) against 5S profile (L cols)
// Returns alignment score in bits (Q2 / 4.0)
static float align_5s_banded(const Rna5sProfile& prof, const uint8_t* s, int M) {
    const int L = prof.L;
    constexpr int BAND = 10;
    constexpr int GAP = -18;   // -4.5 bits per indel
    constexpr int NEG = -100000;
    // DP row over sequence positions i in [0..M]
    int prev[180], curr[180];
    if (M > 175) M = 175;
    for (int i = 0; i <= M; ++i) prev[i] = 0; // free start in sequence!

    int best_end = NEG;
    const int8_t* q2 = prof.q2.data();
    for (int j = 1; j <= L; ++j) {
        const int8_t* pj = q2 + (j - 1) * 4;
        // Expected center in sequence: i ~ j + (M - L)/2
        int center = j + (M - L) / 2;
        int i_lo = std::max(1, center - BAND);
        int i_hi = std::min(M, center + BAND);
        for (int i = std::max(0, i_lo - 1); i <= std::min(M, i_hi + 1); ++i) curr[i] = NEG;
        if (i_lo == 1) curr[0] = (j <= 10) ? j * (-8) : NEG; // soft 5'-partial penalty
        for (int i = i_lo; i <= i_hi; ++i) {
            uint8_t b = s[i - 1];
            int em = (b < 4) ? (int)pj[b] : 0;
            int v0 = prev[i - 1] + em;
            int v1 = prev[i] + GAP;
            int v2 = curr[i - 1] + GAP;
            int v = v0;
            if (v1 > v) v = v1;
            if (v2 > v) v = v2;
            curr[i] = v;
        }
        // Allow partial 3' end up to 12 cols short with soft penalty
        if (j >= L - 12) {
            int pen = (L - j) * (-8);
            for (int i = i_lo; i <= i_hi; ++i) {
                if (curr[i] + pen > best_end) best_end = curr[i] + pen;
            }
        }
        std::memcpy(prev, curr, (M + 1) * sizeof(int));
    }
    return best_end * 0.25f;
}

static float scan_5s_strand(const std::vector<Rna5sProfile>& profs, const std::vector<uint8_t>& s) {
    const int N = (int)s.size();
    if (N < 75 || profs.empty()) return 0.0f;
    float best = 0.0f;
    for (const auto& prof : profs) {
        const int L = prof.L;
        const int8_t* q2 = prof.q2.data();
        uint32_t km = 0;
        int valid = 0;
        int last_eval_start = -1000;
        for (int i = 0; i < N; ++i) {
            uint8_t b = s[i];
            if (b < 4) {
                km = ((km << 2) | b) & 4095u;
                ++valid;
                if (valid < 6) continue;
            } else {
                valid = 0;
                km = 0;
                continue;
            }
            const auto& cols = prof.seeds[km];
            if (cols.empty()) continue;
            int pos0 = i - 5;
            for (uint16_t col : cols) {
                int est_start = pos0 - (int)col;
                if (est_start - last_eval_start < 12 && est_start - last_eval_start > -12) continue;
                // Ultra-fast ungapped diagonal prefilter (100x faster than banded NW!)
                int ug = 0;
                int j0 = std::max(0, -est_start);
                int j1 = std::min(L, N - est_start);
                if (j1 - j0 < 60) continue;
                for (int j = j0; j < j1; ++j) {
                    uint8_t bb = s[est_start + j];
                    if (bb < 4) ug += q2[j * 4 + bb];
                }
                if (ug < 10) continue; // < 2.5 bits ungapped -> skip alignment!
                last_eval_start = est_start;
                int sl = std::max(0, est_start - 16);
                int sr = std::min(N, est_start + L + 16);
                float bits = align_5s_banded(prof, s.data() + sl, sr - sl);
                if (bits > best) best = bits;
            }
        }
    }
    return best;
}

// Fast O(L) sliding-window scan for 16S / 23S + exact-anchor count + 5S banded profile alignment
static void scan_rrna_contig(const RnaProfile& prof, const std::string& dna,
                             const std::vector<uint8_t>& fwd, const std::vector<uint8_t>& rev,
                             RnaScanResult& res) {
    if (!prof.loaded) return;
    const size_t L = fwd.size();
    if (L < 80) return;

    constexpr int W16F = 1500, W16P = 350;
    constexpr int W23F = 2800, W23P = 480;

    uint8_t r16f[W16F] = {}, r16p[W16P] = {}, e16p[W16P] = {};
    uint8_t r23f[W23F] = {}, r23p[W23P] = {}, e23p[W23P] = {};
    int s16f = 0, s16p = 0, c16e = 0, s23f = 0, s23p = 0, c23e = 0;
    int m16f = 0, m16p = 0, m16e = 0, m23f = 0, m23p = 0, m23e = 0;

    int i16f = 0, i16p = 0, i23f = 0, i23p = 0;
    uint32_t k10 = 0;
    int valid = 0;
    constexpr uint32_t M10 = (1u << 20) - 1u;
    const uint8_t* w16 = prof.w16.data();
    const uint8_t* w23 = prof.w23.data();

    for (size_t i = 0; i < L; ++i) {
        uint8_t b = fwd[i];
        uint8_t v16 = 0, x16 = 0, v23 = 0, x23 = 0;
        if (b < 4) {
            k10 = ((k10 << 2) | b) & M10;
            ++valid;
            if (valid >= 10) {
                uint8_t b16 = w16[k10];
                uint8_t b23 = w23[k10];
                v16 = b16 & 0x7Fu; x16 = b16 >> 7;
                v23 = b23 & 0x7Fu; x23 = b23 >> 7;
            }
        } else {
            valid = 0;
            k10 = 0;
        }

        s16f += v16 - r16f[i16f]; r16f[i16f] = v16; if (++i16f == W16F) i16f = 0;
        s16p += v16 - r16p[i16p]; r16p[i16p] = v16;
        c16e += x16 - e16p[i16p]; e16p[i16p] = x16; if (++i16p == W16P) i16p = 0;

        s23f += v23 - r23f[i23f]; r23f[i23f] = v23; if (++i23f == W23F) i23f = 0;
        s23p += v23 - r23p[i23p]; r23p[i23p] = v23;
        c23e += x23 - e23p[i23p]; e23p[i23p] = x23; if (++i23p == W23P) i23p = 0;

        if (s16f > m16f) m16f = s16f;
        if (s16p > m16p) m16p = s16p;
        if (c16e > m16e) m16e = c16e;
        if (s23f > m23f) m23f = s23f;
        if (s23p > m23p) m23p = s23p;
        if (c23e > m23e) m23e = c23e;
    }

    // Divide by 3.0 to convert from Q3 back to bits
    res.max_16s_full  = std::max(res.max_16s_full,  m16f / 3.0f);
    res.max_16s_part  = std::max(res.max_16s_part,  m16p / 3.0f);
    res.max_16s_exact = std::max(res.max_16s_exact, m16e);
    res.max_23s_full  = std::max(res.max_23s_full,  m23f / 3.0f);
    res.max_23s_part  = std::max(res.max_23s_part,  m23p / 3.0f);
    res.max_23s_exact = std::max(res.max_23s_exact, m23e);

    // 5S banded profile alignment on both strands!
    float b5 = std::max(scan_5s_strand(prof.profs_5s, fwd),
                        scan_5s_strand(prof.profs_5s, rev));
    res.max_5s_bits = std::max(res.max_5s_bits, b5);
    (void)dna;
}

// =========================================================================
// Pure-C++20 Cloverleaf tRNA (AA20) Structural Secondary-Structure Scanner
// =========================================================================

static inline int bp_score(uint8_t a, uint8_t b) {
    if (a >= 4 || b >= 4) return -3;
    if ((a ^ b) == 3) return 2;
    if ((a == 2 && b == 3) || (a == 3 && b == 2)) return 1;
    return -2;
}

static inline bool is_pair(uint8_t a, uint8_t b) {
    if (a >= 4 || b >= 4) return false;
    return ((a ^ b) == 3) || (a == 2 && b == 3) || (a == 3 && b == 2);
}

static inline int codon_to_aa20(int c0, int c1, int c2) {
    static constexpr int T[64] = {
         8,11, 8,11,  16,16,16,16,  14,15,14,15,   7, 7,10, 7,
        13, 6,13, 6,  12,12,12,12,  14,14,14,14,   9, 9, 9, 9,
         3, 2, 3, 2,   0, 0, 0, 0,   5, 5, 5, 5,  17,17,17,17,
        20,19,20,19,  15,15,15,15,  20, 1,18, 1,   9, 4, 9, 4
    };
    if (c0 >= 4 || c1 >= 4 || c2 >= 4) return 20;
    return T[(c0 << 4) | (c1 << 2) | c2];
}

struct TrnaHit {
    int start;
    int end;
    int score;
    int aa20;
};

static void scan_trna_strand(const std::vector<uint8_t>& s, int min_score, std::vector<TrnaHit>& hits) {
    const int L = (int)s.size();
    if (L < 75) return;

    std::vector<TrnaHit> cand;
    for (int p = 52; p + 20 < L; ++p) {
        uint8_t b53 = s[p - 1], b54 = s[p], b55 = s[p + 1], b56 = s[p + 2];
        if (b55 != 3) continue;
        bool seed_ok = (b54 == 3 && b56 == 1);
        if (!seed_ok) {
            if (b53 == 2 && s[p + 7] == 1 && (s[p + 3] == 0 || s[p + 3] == 2)) {
                if ((b54 == 0 && b56 == 1) || (b54 == 3 && b56 == 0)) seed_ok = true;
            }
        }
        if (!seed_ok) continue;

        int tloop_sc = 0;
        if (b54 == 3) tloop_sc += 3;
        if (b55 == 3) tloop_sc += 3;
        if (b56 == 1) tloop_sc += 4;
        if (s[p + 3] == 0 || s[p + 3] == 2) tloop_sc += 3;
        if (s[p + 4] == 0) tloop_sc += 3;
        if (s[p + 6] == 1 || s[p + 6] == 3) tloop_sc += 2;
        if (tloop_sc < 12) continue;

        int t_pairs = 0, t_wc = 0, t_sc = 0;
        for (int k = 0; k < 5; ++k) {
            int sc = bp_score(s[p - 1 - k], s[p + 7 + k]);
            t_sc += sc;
            if (sc > 0) { ++t_pairs; if (sc == 2) ++t_wc; }
        }
        if (t_pairs < 4 || t_wc < 3) continue;
        if (b53 == 2 && s[p + 7] == 1) t_sc += 3;

        const int acc3 = p + 12;
        const int t5 = p - 5;

        int best_sc = -10000, best_aa = 20, best_acc5 = -1;
        int lo_acc5 = std::max(0, acc3 + 7 - 95);
        int hi_acc5 = std::min(t5 - 40, acc3 + 7 - 69);

        for (int acc5 = lo_acc5; acc5 <= hi_acc5; ++acc5) {
            int a_pairs = 0, a_wc = 0, a_sc = 0;
            for (int k = 0; k < 7; ++k) {
                int sc = bp_score(s[acc5 + k], s[acc3 + 6 - k]);
                a_sc += sc;
                if (sc > 0) { ++a_pairs; if (sc == 2) ++a_wc; }
            }
            if (a_pairs < 5 || a_wc < 4) continue;
            if (!is_pair(s[acc5 + 6], s[acc3]) && !is_pair(s[acc5 + 5], s[acc3 + 1])) continue;

            int sp_sc = 0;
            if (s[acc5 + 7] == 3) sp_sc += 4;
            if (s[acc5 + 8] == 0 || s[acc5 + 8] == 2) sp_sc += 2;
            if (acc3 + 10 < L && s[acc3 + 8] == 1 && s[acc3 + 9] == 1 && s[acc3 + 10] == 0) sp_sc += 3;

            int ac5_lo = acc5 + 23;
            int ac5_hi = std::min(acc5 + 31, t5 - 20);
            for (int ac5 = ac5_lo; ac5 <= ac5_hi; ++ac5) {
                int ac_loop = ac5 + 5;
                int ac3 = ac_loop + 7;
                int v_len = t5 - (ac3 + 5);
                if (v_len < 3 || v_len > 23) continue;

                uint8_t b33 = s[ac_loop + 1];
                if (b33 != 3 && b33 != 1) continue;
                int acl_sc = (b33 == 3) ? 5 : 1;
                if (s[ac_loop] == 1 || s[ac_loop] == 3) acl_sc += 2;
                if (s[ac_loop + 5] == 0 || s[ac_loop + 5] == 2) acl_sc += 3;

                int c_pairs = 0, c_wc = 0, c_sc = 0;
                for (int k = 0; k < 5; ++k) {
                    int sc = bp_score(s[ac5 + k], s[ac3 + 4 - k]);
                    c_sc += sc;
                    if (sc > 0) { ++c_pairs; if (sc == 2) ++c_wc; }
                }
                if (c_pairs < 4 || c_wc < 3) continue;

                int d5 = acc5 + 9;
                int best_d_sc = -100;
                for (int dlen = 4; dlen >= 3; --dlen) {
                    int d3 = ac5 - 1 - dlen;
                    int dloop_len = d3 - (d5 + dlen);
                    if (dloop_len < 5 || dloop_len > 13) continue;
                    int dp = 0, dsc = 0;
                    for (int k = 0; k < dlen; ++k) {
                        int sc = bp_score(s[d5 + k], s[d3 + dlen - 1 - k]);
                        dsc += sc;
                        if (sc > 0) ++dp;
                    }
                    if (dp >= dlen - 1) {
                        if (s[d5 + 4] == 0) dsc += 2;
                        bool has_gg = false;
                        for (int q = d5 + dlen + 1; q + 1 < d3; ++q) {
                            if (s[q] == 2 && s[q + 1] == 2) { has_gg = true; break; }
                        }
                        if (has_gg) dsc += 4;
                        if (dsc > best_d_sc) best_d_sc = dsc;
                    }
                }
                if (best_d_sc < 2) continue;

                int vl_sc = (v_len >= 4 && v_len <= 6) ? 3 : ((v_len >= 11 && v_len <= 22) ? 0 : -3);
                uint8_t a0 = s[ac_loop + 2], a1 = s[ac_loop + 3], a2 = s[ac_loop + 4];
                if (a0 >= 4 || a1 >= 4 || a2 >= 4) continue;
                int aa = codon_to_aa20(3 - a2, 3 - a1, 3 - a0);
                if (aa >= 20) continue;
                if (v_len >= 11 && aa != 9 && aa != 15 && aa != 19) vl_sc -= 5;

                int total = tloop_sc + t_sc + a_sc + sp_sc + acl_sc + c_sc + best_d_sc + vl_sc;
                if (total > best_sc) {
                    best_sc = total;
                    best_aa = aa;
                    best_acc5 = acc5;
                }
            }
        }
        if (best_sc >= min_score && best_acc5 >= 0) {
            cand.push_back({best_acc5, acc3 + 7, best_sc, best_aa});
        }
    }

    if (cand.empty()) return;
    std::sort(cand.begin(), cand.end(), [](const TrnaHit& a, const TrnaHit& b) {
        if (a.score != b.score) return a.score > b.score;
        return a.start < b.start;
    });
    std::vector<TrnaHit> kept;
    for (const auto& h : cand) {
        bool ov = false;
        for (const auto& k : kept) {
            if (h.start < k.end && k.start < h.end) { ov = true; break; }
        }
        if (!ov) kept.push_back(h);
    }
    for (const auto& k : kept) hits.push_back(k);
}

static void scan_rna_contig(const RnaProfile& prof, const std::string& dna,
                            int trna_min_score, RnaScanResult& res) {
    const size_t L = dna.size();
    if (L < 75) return;
    std::vector<uint8_t> fwd(L), rev(L);
    for (size_t i = 0; i < L; ++i) {
        uint8_t b = rna_b2i(dna[i]);
        fwd[i] = b;
        rev[L - 1 - i] = (b < 4) ? uint8_t(3 - b) : uint8_t(4);
    }
    scan_rrna_contig(prof, dna, fwd, rev, res);

    std::vector<TrnaHit> hits;
    scan_trna_strand(fwd, std::min(trna_min_score, 54), hits);
    scan_trna_strand(rev, std::min(trna_min_score, 54), hits);
    static constexpr int THRS[5] = {54, 58, 62, 66, 70};
    for (const auto& h : hits) {
        if (h.aa20 < 0 || h.aa20 >= 20) continue;
        if (h.score >= trna_min_score) {
            res.n_trna_genes++;
            res.trna_aa_mask |= (1u << h.aa20);
        }
        for (int k = 0; k < 5; ++k) {
            if (h.score >= THRS[k]) res.trna_mask_at[k] |= (1u << h.aa20);
        }
    }
    res.trna_aa_cnt = __builtin_popcount(res.trna_aa_mask);
}

} // namespace fastmagqc
