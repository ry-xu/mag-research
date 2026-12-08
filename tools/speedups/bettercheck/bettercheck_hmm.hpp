#pragma once
// bettercheck_hmm.hpp — Clean-Sheet ARM64-NEON / x86-SIMD Plan-7 Profile-HMM &
// Multi-Genetic-Code (Tables 11, 4, 25, 15) Engine for BetterCheck-CPU v1.0.
//
// Key Algorithmic Advances over FastSCG v1.0 / bm-qc:
//   1. Full 4-Table Prokaryotic & Recoded Genetic Code Physics + HMM-Guided Resolver:
//      - Table 11 (Standard Bacterial/Archaeal: TAA/TAG/TGA stop)
//      - Table 4  (Mycoplasma/Spiroplasma/Mollicutes: TGA -> Trp 'W')
//      - Table 25 (CPR Gracilibacteria / Absconditabacteria / SR1: TGA -> Gly 'G')
//      - Table 15 (Blepharisma / Lak Megaphage / Recoded: TAG -> Gln 'Q')
//      Resolves Table 25 (TGA->Gly) vs Table 4 (TGA->Trp) seamlessly via bin-wide ORF
//      continuity + conserved Profile-HMM bitscore gain + KO-Sketch k-mer match gain!
//   2. Exact Posterior Match-State Envelope `[hmm_start, hmm_end]` Extraction:
//      Distinguishes disjoint split-gene fragments across contig breaks (0 contamination!)
//      from genuinely overlapping duplicated marker copies (true contamination!).
//   3. Contig-Edge Partial-Marker Recovery (`edge_partial` tracking) for fragmented MAGs.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include <zlib.h>

#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#elif defined(__SSE2__) || defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
using uint8x16_t = __m128i;
using float32x4_t = __m128;
static inline uint8x16_t vdupq_n_u8(uint8_t v) { return _mm_set1_epi8(static_cast<char>(v)); }
static inline uint8x16_t vmaxq_u8(uint8x16_t a, uint8x16_t b) { return _mm_max_epu8(a, b); }
static inline uint8x16_t vqaddq_u8(uint8x16_t a, uint8x16_t b) { return _mm_adds_epu8(a, b); }
static inline uint8x16_t vqsubq_u8(uint8x16_t a, uint8x16_t b) { return _mm_subs_epu8(a, b); }
static inline uint8x16_t vextq_u8(uint8x16_t a, uint8x16_t b, int n) {
    alignas(16) uint8_t buf[32];
    _mm_store_si128(reinterpret_cast<__m128i*>(buf), a);
    _mm_store_si128(reinterpret_cast<__m128i*>(buf + 16), b);
    return _mm_loadu_si128(reinterpret_cast<const __m128i*>(buf + n));
}
static inline uint8_t vmaxvq_u8(uint8x16_t a) {
    alignas(16) uint8_t buf[16];
    _mm_store_si128(reinterpret_cast<__m128i*>(buf), a);
    uint8_t m = buf[0];
    for (int i = 1; i < 16; ++i) if (buf[i] > m) m = buf[i];
    return m;
}
static inline float32x4_t vdupq_n_f32(float v) { return _mm_set1_ps(v); }
static inline float32x4_t vld1q_f32(const float* p) { return _mm_loadu_ps(p); }
static inline void vst1q_f32(float* p, float32x4_t v) { _mm_storeu_ps(p, v); }
static inline float32x4_t vmulq_f32(float32x4_t a, float32x4_t b) { return _mm_mul_ps(a, b); }
static inline float32x4_t vaddq_f32(float32x4_t a, float32x4_t b) { return _mm_add_ps(a, b); }
static inline float32x4_t vfmaq_f32(float32x4_t acc, float32x4_t a, float32x4_t b) {
    return _mm_add_ps(acc, _mm_mul_ps(a, b));
}
static inline float vaddvq_f32(float32x4_t v) {
    alignas(16) float buf[4];
    _mm_store_ps(buf, v);
    return (buf[0] + buf[1]) + (buf[2] + buf[3]);
}
#else
struct alignas(16) uint8x16_t { uint8_t v[16]; };
struct alignas(16) float32x4_t { float v[4]; };
static inline uint8x16_t vdupq_n_u8(uint8_t x) { uint8x16_t r; for (int i=0;i<16;++i) r.v[i]=x; return r; }
static inline uint8x16_t vmaxq_u8(uint8x16_t a, uint8x16_t b) { uint8x16_t r; for (int i=0;i<16;++i) r.v[i]=std::max(a.v[i],b.v[i]); return r; }
static inline uint8x16_t vqaddq_u8(uint8x16_t a, uint8x16_t b) { uint8x16_t r; for (int i=0;i<16;++i) { int s=int(a.v[i])+int(b.v[i]); r.v[i]=uint8_t(s>255?255:s); } return r; }
static inline uint8x16_t vqsubq_u8(uint8x16_t a, uint8x16_t b) { uint8x16_t r; for (int i=0;i<16;++i) { int d=int(a.v[i])-int(b.v[i]); r.v[i]=uint8_t(d<0?0:d); } return r; }
static inline uint8x16_t vextq_u8(uint8x16_t a, uint8x16_t b, int n) { uint8x16_t r; for (int i=0;i<16;++i) r.v[i]=(i+n<16)?a.v[i+n]:b.v[i+n-16]; return r; }
static inline uint8_t vmaxvq_u8(uint8x16_t a) { uint8_t m=a.v[0]; for (int i=1;i<16;++i) if (a.v[i]>m) m=a.v[i]; return m; }
static inline float32x4_t vdupq_n_f32(float x) { return {{x,x,x,x}}; }
static inline float32x4_t vld1q_f32(const float* p) { return {{p[0],p[1],p[2],p[3]}}; }
static inline void vst1q_f32(float* p, float32x4_t v) { for (int i=0;i<4;++i) p[i]=v.v[i]; }
static inline float32x4_t vmulq_f32(float32x4_t a, float32x4_t b) { return {{a.v[0]*b.v[0],a.v[1]*b.v[1],a.v[2]*b.v[2],a.v[3]*b.v[3]}}; }
static inline float32x4_t vaddq_f32(float32x4_t a, float32x4_t b) { return {{a.v[0]+b.v[0],a.v[1]+b.v[1],a.v[2]+b.v[2],a.v[3]+b.v[3]}}; }
static inline float32x4_t vfmaq_f32(float32x4_t acc, float32x4_t a, float32x4_t b) {
    return {{acc.v[0]+a.v[0]*b.v[0], acc.v[1]+a.v[1]*b.v[1], acc.v[2]+a.v[2]*b.v[2], acc.v[3]+a.v[3]*b.v[3]}};
}
static inline float vaddvq_f32(float32x4_t v) { return (v.v[0]+v.v[1])+(v.v[2]+v.v[3]); }
#endif

namespace bettercheck {

static constexpr float INV_LN2 = 1.44269504088896340736f;
static constexpr float LN2     = 0.69314718055994530942f;
static constexpr float NEG_INF = -1e30f;

static constexpr double P7_BG[20] = {
    0.0787945, 0.0151600, 0.0535222, 0.0668298, 0.0397062,
    0.0695071, 0.0229198, 0.0590092, 0.0594422, 0.0963728,
    0.0237718, 0.0414386, 0.0482904, 0.0395639, 0.0540978,
    0.0683364, 0.0540687, 0.0673417, 0.0114135, 0.0304133
};

struct CodonTables {
    float log_bg[20]{};
    uint8_t base2int[256]{};
    uint8_t t11[64]{};
    uint8_t t4[64]{};   // TGA -> W (18)
    uint8_t t25[64]{};  // TGA -> G (5)
    uint8_t t15[64]{};  // TAG -> Q (13)
    uint8_t is_start_std[64]{};
    uint8_t is_start_t4[64]{};

    static constexpr int CODON_TGA = (3 << 4) | (2 << 2) | 0;
    static constexpr int CODON_TGG = (3 << 4) | (2 << 2) | 2;
    static constexpr int CODON_TAG = (3 << 4) | (0 << 2) | 2;
    static constexpr int CODON_TAA = (3 << 4) | (0 << 2) | 0;

    CodonTables() {
        for (int a = 0; a < 20; ++a) log_bg[a] = static_cast<float>(std::log(P7_BG[a]));
        std::memset(base2int, 4, sizeof(base2int));
        base2int['A'] = base2int['a'] = 0;
        base2int['C'] = base2int['c'] = 1;
        base2int['G'] = base2int['g'] = 2;
        base2int['T'] = base2int['t'] = 3;

        const char* AA_STR = "ACDEFGHIKLMNPQRSTVWY";
        uint8_t aa_map[256];
        std::memset(aa_map, 20, sizeof(aa_map));
        for (int i = 0; i < 20; ++i) aa_map[static_cast<uint8_t>(AA_STR[i])] = static_cast<uint8_t>(i);
        aa_map['*'] = 255;

        const char* tbl11 =
            "KNKNTTTTRSRSIIMI"
            "QHQHPPPPRRRRLLLL"
            "EDEDAAAAGGGGVVVV"
            "*Y*YSSSS*CWCLFLF";
        for (int i = 0; i < 64; ++i) {
            uint8_t v = aa_map[static_cast<uint8_t>(tbl11[i])];
            t11[i] = v;
            t4[i]  = v;
            t25[i] = v;
            t15[i] = v;
        }
        t4[CODON_TGA]  = aa_map['W']; // Mycoplasma / Spiroplasma
        t25[CODON_TGA] = aa_map['G']; // Gracilibacteria / Absconditabacteria / SR1
        t15[CODON_TAG] = aa_map['Q']; // Lak phage / Blepharisma / recoded

        std::memset(is_start_std, 0, sizeof(is_start_std));
        is_start_std[(0 << 4) | (3 << 2) | 2] = 1; // ATG
        is_start_std[(2 << 4) | (3 << 2) | 2] = 1; // GTG
        is_start_std[(3 << 4) | (3 << 2) | 2] = 1; // TTG

        std::memcpy(is_start_t4, is_start_std, sizeof(is_start_std));
        is_start_t4[(0 << 4) | (3 << 2) | 3] = 1; // ATT
        is_start_t4[(0 << 4) | (3 << 2) | 1] = 1; // ATC
        is_start_t4[(0 << 4) | (3 << 2) | 0] = 1; // ATA
    }
};

inline const CodonTables& tables() {
    static const CodonTables tbl;
    return tbl;
}

struct HmmProfile {
    std::string acc;
    std::string name;
    std::string desc;
    std::string set_name; // "bac", "ar", "both"
    bool is_universal_core = false; // universal ribosomal/tRNA-synthetase/RNAP core retained in CPR/DPANN!
    int L = 0;
    float cutoff_seq = 0.0f;
    float cutoff_dom = 0.0f;
    float msv_mu = -10.0f, msv_lambda = 0.7f;
    int hsp_gate_q2 = 36;
    float msv_gate_bits = 8.0f;
    float t0_mm = 0.0f, t0_mi = NEG_INF, t0_md = NEG_INF;

    std::vector<float> m_sc, m_bits, i_sc, m_prob;
    std::vector<int8_t> m_q2;
    std::vector<float> t_mm, t_mi, t_md, t_im, t_ii, t_dm, t_dd, t_bm;

    int L4 = 0;
    std::vector<float> p_mm, p_mi, p_md, p_im, p_ii, p_dm, p_dd, p_bm;
    std::vector<float> em_odds, ei_odds;

    int Q16 = 0;
    float msv_scale = 3.0f;
    uint8_t msv_bias = 0, msv_base = 190, msv_tbm = 0, msv_tec = 0;
    std::vector<uint8_t> sbv;

    void build_simd_layouts(float hsp_cap_bits) {
        L4 = ((L + 3) / 4) * 4;
        Q16 = (L + 15) / 16;

        float gate_b = std::min(hsp_cap_bits, std::max(12.5f, cutoff_seq * 0.42f));
        if (L > 0 && cutoff_seq / float(L) < 0.42f) gate_b = std::min(gate_b, 16.5f);
        hsp_gate_q2 = static_cast<int>(std::round(gate_b * 2.0f));
        msv_gate_bits = std::min(cutoff_seq - 22.0f, 7.5f);

        std::vector<double> occ(L, 0.0);
        if (L > 0) {
            occ[0] = std::exp(double(t0_mm)) + std::exp(double(t0_mi));
            for (int k = 1; k < L; ++k) {
                double pmm = (t_mm[k - 1] > -40.0f) ? std::exp(double(t_mm[k - 1])) : 0.0;
                double pmi = (t_mi[k - 1] > -40.0f) ? std::exp(double(t_mi[k - 1])) : 0.0;
                double pdm = (t_dm[k - 1] > -40.0f) ? std::exp(double(t_dm[k - 1])) : 0.0;
                occ[k] = occ[k - 1] * (pmm + pmi) + (1.0 - occ[k - 1]) * pdm;
            }
        }
        double Z = 0.0;
        for (int k = 0; k < L; ++k) Z += occ[k] * double(L - k);
        if (Z <= 0.0) Z = 1.0;

        t_bm.assign(L, NEG_INF);
        p_bm.assign(L4, 0.0f);
        for (int k = 0; k < L; ++k) {
            double p = std::max(1e-12, occ[k] / Z);
            t_bm[k] = static_cast<float>(std::log(p));
            p_bm[k] = static_cast<float>(p);
        }

        m_bits.assign(L * 21, 0.0f);
        m_q2.assign(L * 21, 0);
        for (int k = 0; k < L; ++k) {
            for (int a = 0; a < 20; ++a) {
                float b = m_sc[k * 21 + a] * INV_LN2;
                m_bits[k * 21 + a] = b;
                int q = static_cast<int>(std::round(b * 2.0f));
                m_q2[k * 21 + a] = static_cast<int8_t>(std::clamp(q, -64, 64));
            }
            m_bits[k * 21 + 20] = -1.0f;
            m_q2[k * 21 + 20] = -2;
        }

        auto to_p = [](float x) -> float { return (x > -40.0f) ? std::exp(x) : 0.0f; };
        p_mm.assign(L4, 0.0f); p_mi.assign(L4, 0.0f); p_md.assign(L4, 0.0f);
        p_im.assign(L4, 0.0f); p_ii.assign(L4, 0.0f);
        p_dm.assign(L4, 0.0f); p_dd.assign(L4, 0.0f);
        for (int k = 0; k < L; ++k) {
            p_mm[k] = to_p(t_mm[k]); p_mi[k] = to_p(t_mi[k]); p_md[k] = to_p(t_md[k]);
            p_im[k] = to_p(t_im[k]); p_ii[k] = to_p(t_ii[k]);
            p_dm[k] = to_p(t_dm[k]); p_dd[k] = to_p(t_dd[k]);
        }

        em_odds.assign(21 * L4, 0.0f);
        ei_odds.assign(21 * L4, 0.0f);
        for (int a = 0; a < 20; ++a) {
            for (int k = 0; k < L; ++k) {
                em_odds[a * L4 + k] = std::exp(m_sc[k * 21 + a]);
                ei_odds[a * L4 + k] = std::exp(i_sc[k * 21 + a]);
            }
        }
        for (int k = 0; k < L; ++k) {
            em_odds[20 * L4 + k] = 1.0f;
            ei_odds[20 * L4 + k] = 1.0f;
        }

        msv_scale = 3.0f / LN2;
        float max_sc = 0.0f;
        for (int k = 0; k < L; ++k)
            for (int a = 0; a < 20; ++a)
                if (m_sc[k * 21 + a] > max_sc) max_sc = m_sc[k * 21 + a];
        msv_bias = static_cast<uint8_t>(std::clamp(int(std::ceil(max_sc * msv_scale)), 0, 127));
        msv_base = 190;
        double tbm_nats = std::log(2.0 / (double(L) * (double(L) + 1.0)));
        msv_tbm = static_cast<uint8_t>(std::clamp(int(std::round(-tbm_nats * msv_scale)), 0, 255));
        msv_tec = static_cast<uint8_t>(std::clamp(int(std::round(LN2 * msv_scale)), 0, 255));

        sbv.assign(21 * Q16 * 16, msv_bias);
        for (int a = 0; a < 21; ++a) {
            uint8_t* dst = sbv.data() + a * Q16 * 16;
            for (int q = 0; q < Q16; ++q) {
                for (int r = 0; r < 16; ++r) {
                    int k = r * Q16 + q;
                    if (k < L) {
                        float sc = (a < 20) ? m_sc[k * 21 + a] : 0.0f;
                        int val = int(msv_bias) - static_cast<int>(std::round(sc * msv_scale));
                        dst[q * 16 + r] = static_cast<uint8_t>(std::clamp(val, 0, 255));
                    } else {
                        dst[q * 16 + r] = 255;
                    }
                }
            }
        }

        // Tag universal ribosomal core markers (shared Bac+Arc `set_name == "both"` or ribosomal NAME/DESC)
        std::string nl = name + " " + desc;
        for (char& ch : nl) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
        is_universal_core = (set_name == "both") ||
            (nl.find("ribosom") != std::string::npos) ||
            (nl.find("30s ") != std::string::npos) ||
            (nl.find("50s ") != std::string::npos) ||
            (nl.find("rps") != std::string::npos) ||
            (nl.find("rpl") != std::string::npos);
    }
};

inline float parse_hmm_prob(const std::string& tok) {
    return (tok == "*") ? NEG_INF : -std::stof(tok);
}

inline void load_hmm_gz(
    const std::string& path, bool use_ga, float hsp_cap_bits,
    const std::unordered_map<std::string, std::string>& mset,
    std::vector<HmmProfile>& out
) {
    const auto& tbl = tables();
    gzFile gz = gzopen(path.c_str(), "rb");
    if (!gz) {
        std::cerr << "ERROR: cannot open HMM file " << path << "\n";
        std::exit(1);
    }
    std::vector<char> buf(65536);
    std::string line;
    HmmProfile cur;
    bool in_hmm = false;
    int state_k = 0, subline = 0;

    auto read_line = [&]() -> bool {
        line.clear();
        while (true) {
            char* r = gzgets(gz, buf.data(), (int)buf.size());
            if (!r) return !line.empty();
            line.append(r);
            if (!line.empty() && line.back() == '\n') {
                line.pop_back();
                if (!line.empty() && line.back() == '\r') line.pop_back();
                return true;
            }
        }
    };

    while (read_line()) {
        if (!in_hmm) {
            if (line.rfind("HMMER3/", 0) == 0) cur = HmmProfile{};
            else if (line.rfind("NAME ", 0) == 0) { std::istringstream iss(line.substr(5)); iss >> cur.name; }
            else if (line.rfind("DESC ", 0) == 0) { cur.desc = line.substr(5); }
            else if (line.rfind("ACC ", 0) == 0) {
                std::istringstream iss(line.substr(4)); iss >> cur.acc;
                auto dot = cur.acc.find('.'); if (dot != std::string::npos) cur.acc.resize(dot);
            } else if (line.rfind("LENG ", 0) == 0) cur.L = std::stoi(line.substr(5));
            else if (use_ga && line.rfind("GA ", 0) == 0) {
                std::string s = line.substr(3); for (char& c : s) if (c == ';') c = ' ';
                std::istringstream iss(s); iss >> cur.cutoff_seq >> cur.cutoff_dom;
            } else if (!use_ga && line.rfind("TC ", 0) == 0) {
                std::string s = line.substr(3); for (char& c : s) if (c == ';') c = ' ';
                std::istringstream iss(s); iss >> cur.cutoff_seq >> cur.cutoff_dom;
            } else if (line.rfind("STATS LOCAL MSV", 0) == 0) {
                std::istringstream iss(line.substr(15)); iss >> cur.msv_mu >> cur.msv_lambda;
            } else if (line.rfind("  COMPO", 0) == 0) {
                in_hmm = true; state_k = 0; subline = 1;
                cur.m_sc.assign(cur.L * 21, 0.0f); cur.i_sc.assign(cur.L * 21, 0.0f); cur.m_prob.assign(cur.L * 20, 0.0f);
                cur.t_mm.assign(cur.L, NEG_INF); cur.t_mi.assign(cur.L, NEG_INF); cur.t_md.assign(cur.L, NEG_INF);
                cur.t_im.assign(cur.L, NEG_INF); cur.t_ii.assign(cur.L, NEG_INF);
                cur.t_dm.assign(cur.L, NEG_INF); cur.t_dd.assign(cur.L, NEG_INF);
            }
        } else {
            if (line.rfind("//", 0) == 0) {
                in_hmm = false;
                std::string key = cur.acc;
                if (mset.find(key) == mset.end()) {
                    auto dot = cur.name.find('.');
                    std::string nm = (dot != std::string::npos) ? cur.name.substr(0, dot) : cur.name;
                    if (mset.find(nm) != mset.end()) key = nm;
                }
                auto it = mset.find(key);
                if (it != mset.end() && cur.L > 0) {
                    cur.acc = key;
                    cur.set_name = it->second;
                    cur.build_simd_layouts(hsp_cap_bits);
                    out.push_back(std::move(cur));
                }
                continue;
            }
            if (state_k == 0) {
                if (subline == 2) {
                    std::istringstream iss(line); std::string t0, t1, t2; iss >> t0 >> t1 >> t2;
                    cur.t0_mm = parse_hmm_prob(t0); cur.t0_mi = parse_hmm_prob(t1); cur.t0_md = parse_hmm_prob(t2);
                    state_k = 1; subline = 0;
                } else subline++;
                continue;
            }
            std::istringstream iss(line);
            int idx = state_k - 1;
            if (subline == 0) {
                int k_read = 0; iss >> k_read; std::string tok;
                for (int a = 0; a < 20; ++a) {
                    iss >> tok; float lp = parse_hmm_prob(tok);
                    cur.m_sc[idx * 21 + a] = lp - tbl.log_bg[a];
                    cur.m_prob[idx * 20 + a] = (lp > -40.0f) ? std::exp(lp) : 0.0f;
                }
                subline = 1;
            } else if (subline == 1) {
                std::string tok;
                for (int a = 0; a < 20; ++a) {
                    iss >> tok; float lp = parse_hmm_prob(tok);
                    cur.i_sc[idx * 21 + a] = lp - tbl.log_bg[a];
                }
                subline = 2;
            } else {
                std::string t0, t1, t2, t3, t4, t5, t6;
                iss >> t0 >> t1 >> t2 >> t3 >> t4 >> t5 >> t6;
                cur.t_mm[idx] = parse_hmm_prob(t0); cur.t_mi[idx] = parse_hmm_prob(t1); cur.t_md[idx] = parse_hmm_prob(t2);
                cur.t_im[idx] = parse_hmm_prob(t3); cur.t_ii[idx] = parse_hmm_prob(t4);
                cur.t_dm[idx] = parse_hmm_prob(t5); cur.t_dd[idx] = parse_hmm_prob(t6);
                subline = 0; state_k++;
            }
        }
    }
    gzclose(gz);
}

struct SeedPosting { uint16_t hmm_id; uint16_t pos_j; };

struct SeedIndex4 {
    static constexpr int N_BUCKETS = 160000;
    static constexpr int N_WORDS = (N_BUCKETS + 63) / 64;
    uint64_t has_seed[N_WORDS]{};
    std::vector<uint32_t> offsets;
    std::vector<SeedPosting> postings;

    void build(const std::vector<HmmProfile>& hmms, float base_seed_bits = 10.6f, int min_per_hmm = 380, float per_col = 2.2f) {
        std::vector<std::vector<SeedPosting>> tmp(N_BUCKETS);
        std::memset(has_seed, 0, sizeof(has_seed));
        struct CandSeed { float sc; uint32_t code; uint16_t pos_j; };
        std::vector<CandSeed> h_cands;
        h_cands.reserve(32768);

        for (int h = 0; h < (int)hmms.size(); ++h) {
            const auto& hp = hmms[h];
            std::vector<std::vector<std::pair<float, int>>> cols(hp.L);
            for (int j = 0; j < hp.L; ++j) {
                cols[j].reserve(20);
                for (int a = 0; a < 20; ++a) cols[j].push_back({hp.m_bits[j * 21 + a], a});
                std::sort(cols[j].begin(), cols[j].end(), [](const auto& x, const auto& y) { return x.first > y.first; });
            }
            int target_seeds = std::max(min_per_hmm, (int)(hp.L * per_col));
            int max_seeds = std::max(min_per_hmm * 2, (int)(hp.L * (per_col * 3.0f)));
            float floor_bits = 7.4f;
            h_cands.clear();
            for (int j = 0; j <= hp.L - 4; ++j) {
                float m0 = cols[j][0].first, m1 = cols[j + 1][0].first, m2 = cols[j + 2][0].first, m3 = cols[j + 3][0].first;
                if (m0 + m1 + m2 + m3 < floor_bits) continue;
                int added_pos = 0;
                for (const auto& [s0, a0] : cols[j]) {
                    if (s0 + m1 + m2 + m3 < floor_bits) break;
                    for (const auto& [s1, a1] : cols[j + 1]) {
                        if (s0 + s1 + m2 + m3 < floor_bits) break;
                        for (const auto& [s2, a2] : cols[j + 2]) {
                            if (s0 + s1 + s2 + m3 < floor_bits) break;
                            for (const auto& [s3, a3] : cols[j + 3]) {
                                float tot = s0 + s1 + s2 + s3;
                                if (tot < floor_bits) break;
                                uint32_t code = ((uint32_t(a0) * 20u + uint32_t(a1)) * 20u + uint32_t(a2)) * 20u + uint32_t(a3);
                                h_cands.push_back({tot, code, (uint16_t)j});
                                if (++added_pos >= 24) break;
                            }
                            if (added_pos >= 24) break;
                        }
                        if (added_pos >= 24) break;
                    }
                    if (added_pos >= 24) break;
                }
            }
            std::sort(h_cands.begin(), h_cands.end(), [](const CandSeed& a, const CandSeed& b) { return a.sc > b.sc; });
            int keep = 0;
            for (int i = 0; i < (int)h_cands.size(); ++i) {
                if (i < target_seeds || (h_cands[i].sc >= base_seed_bits && i < max_seeds)) keep = i + 1;
                else break;
            }
            for (int i = 0; i < keep; ++i) tmp[h_cands[i].code].push_back({(uint16_t)h, h_cands[i].pos_j});
        }

        offsets.resize(N_BUCKETS + 1, 0);
        size_t total = 0;
        for (int b = 0; b < N_BUCKETS; ++b) {
            offsets[b] = static_cast<uint32_t>(total);
            if (!tmp[b].empty()) {
                has_seed[b >> 6] |= (1ULL << (b & 63));
                total += tmp[b].size();
            }
        }
        offsets[N_BUCKETS] = static_cast<uint32_t>(total);
        postings.resize(total);
        for (int b = 0; b < N_BUCKETS; ++b)
            if (!tmp[b].empty())
                std::memcpy(postings.data() + offsets[b], tmp[b].data(), tmp[b].size() * sizeof(SeedPosting));
    }
};

inline int ungapped_xdrop_q2(const HmmProfile& hp, const uint8_t* seq, int L_seq, int i_seed, int j_seed, int x_drop_q2 = 12) {
    const int8_t* mq = hp.m_q2.data();
    const int L_hmm = hp.L;
    int core = int(mq[j_seed * 21 + seq[i_seed]])
             + int(mq[(j_seed + 1) * 21 + seq[i_seed + 1]])
             + int(mq[(j_seed + 2) * 21 + seq[i_seed + 2]])
             + int(mq[(j_seed + 3) * 21 + seq[i_seed + 3]]);
    int best_r = 0, cur_r = 0;
    int max_r = std::min({32, L_seq - (i_seed + 4), L_hmm - (j_seed + 4)});
    const int8_t* mqr = mq + (j_seed + 4) * 21;
    const uint8_t* sr = seq + (i_seed + 4);
    for (int d = 0; d < max_r; ++d) {
        cur_r += int(mqr[sr[d]]); mqr += 21;
        if (cur_r > best_r) best_r = cur_r;
        else if (best_r - cur_r > x_drop_q2) break;
    }
    int best_l = 0, cur_l = 0;
    int max_l = std::min({32, i_seed, j_seed});
    const int8_t* mql = mq + (j_seed - 1) * 21;
    const uint8_t* sl = seq + (i_seed - 1);
    for (int d = 0; d < max_l; ++d) {
        cur_l += int(mql[*sl]); mql -= 21; sl--;
        if (cur_l > best_l) best_l = cur_l;
        else if (best_l - cur_l > x_drop_q2) break;
    }
    return core + best_l + best_r;
}

inline float neon_msv_score(const HmmProfile& hp, const uint8_t* seq, int L_seq, std::vector<uint8_t>& dpx) {
    const int Q = hp.Q16;
    if ((int)dpx.size() < Q * 16) dpx.resize(Q * 16);
    uint8x16_t* dp = reinterpret_cast<uint8x16_t*>(dpx.data());
    const uint8x16_t vbias = vdupq_n_u8(hp.msv_bias);
    const uint8x16_t vzero = vdupq_n_u8(0);
    float tjb_nats = std::log(3.0f / (float(L_seq) + 3.0f));
    uint8_t tjb_u8 = static_cast<uint8_t>(std::clamp(int(std::round(-tjb_nats * hp.msv_scale)), 0, 255));
    for (int q = 0; q < Q; ++q) dp[q] = vzero;
    uint8_t xE = 0, xJ = 0;
    uint8_t xB = (hp.msv_base > hp.msv_tbm) ? (hp.msv_base - hp.msv_tbm) : 0;
    uint8x16_t vB = vdupq_n_u8(xB);

    for (int i = 0; i < L_seq; ++i) {
        const uint8_t a = seq[i];
        const uint8x16_t* rsc = reinterpret_cast<const uint8x16_t*>(hp.sbv.data() + a * Q * 16);
        uint8x16_t sv = vextq_u8(vzero, dp[Q - 1], 15);
        uint8x16_t vxE = vzero;
        for (int q = 0; q < Q; ++q) {
            sv = vmaxq_u8(sv, vB);
            sv = vqaddq_u8(sv, vbias);
            sv = vqsubq_u8(sv, rsc[q]);
            vxE = vmaxq_u8(vxE, sv);
            uint8x16_t next_sv = dp[q];
            dp[q] = sv;
            sv = next_sv;
        }
        xE = vmaxvq_u8(vxE);
        if (xE >= 254) return 999.0f;
        uint8_t ej = (xE > hp.msv_tec) ? (xE - hp.msv_tec) : 0;
        if (ej > xJ) xJ = ej;
        uint8_t jb = (xJ > tjb_u8) ? (xJ - tjb_u8) : 0;
        uint8_t nb = (jb > hp.msv_base) ? jb : hp.msv_base;
        xB = (nb > hp.msv_tbm) ? (nb - hp.msv_tbm) : 0;
        vB = vdupq_n_u8(xB);
    }
    float sc_nats = (float(xJ) - float(hp.msv_base) + float(hp.msv_tec)) / hp.msv_scale;
    float loop_corr = float(L_seq) * std::log(float(L_seq) / (float(L_seq) + 3.0f))
                    - float(L_seq) * std::log(float(L_seq) / (float(L_seq) + 1.0f))
                    + 2.0f * std::log(3.0f / (float(L_seq) + 3.0f))
                    - std::log(1.0f / (float(L_seq) + 1.0f));
    return (sc_nats + loop_corr) * INV_LN2;
}

struct ForwardWorkspace {
    std::vector<float> M_prev, I_prev, D_curr, M_curr, I_curr;
    std::vector<float> M_all, I_all, inv_scales, xB_all;
    std::vector<float> bM_curr, bI_curr, bD_curr, bM_prev, bI_prev, bD_prev;
    std::vector<double> w_M;
    std::vector<float> dom_occ;
};

inline float neon_plan7_forward_fast(const HmmProfile& hp, const uint8_t* seq, int L_seq, ForwardWorkspace& ws) {
    const int L = hp.L, L4 = hp.L4;
    if ((int)ws.M_prev.size() < L4 + 4) {
        ws.M_prev.resize(L4 + 4); ws.I_prev.resize(L4 + 4); ws.D_curr.resize(L4 + 4);
        ws.M_curr.resize(L4 + 4); ws.I_curr.resize(L4 + 4);
    }
    float *Mp = ws.M_prev.data(), *Ip = ws.I_prev.data(), *Mc = ws.M_curr.data(), *Ic = ws.I_curr.data(), *Dc = ws.D_curr.data();
    std::memset(Mp, 0, sizeof(float) * L4); std::memset(Ip, 0, sizeof(float) * L4); std::memset(Dc, 0, sizeof(float) * L4);

    const float p_loop = float(L_seq) / (float(L_seq) + 3.0f);
    const float p_move = 3.0f / (float(L_seq) + 3.0f);
    float xN = 1.0f, xB = p_move, xE = 0.0f, xC = 0.0f, xJ = 0.0f;
    double log_scale_sum = 0.0;

    const float *p_mm = hp.p_mm.data(), *p_mi = hp.p_mi.data(), *p_md = hp.p_md.data();
    const float *p_im = hp.p_im.data(), *p_ii = hp.p_ii.data(), *p_dm = hp.p_dm.data(), *p_dd = hp.p_dd.data(), *p_bm = hp.p_bm.data();

    for (int i = 0; i < L_seq; ++i) {
        const uint8_t a = seq[i];
        const float* em = hp.em_odds.data() + a * L4;
        const float* ei = hp.ei_odds.data() + a * L4;
        const float32x4_t vxB = vdupq_n_f32(xB);
        float32x4_t v_sumE = vdupq_n_f32(0.0f);

        Mc[0] = em[0] * (xB * p_bm[0]);
        Ic[0] = ei[0] * (Mp[0] * p_mi[0] + Ip[0] * p_ii[0]);
        int k = 1;
        for (; k + 3 < L; k += 4) {
            float32x4_t acc = vmulq_f32(vxB, vld1q_f32(p_bm + k));
            acc = vfmaq_f32(acc, vld1q_f32(Mp + k - 1), vld1q_f32(p_mm + k - 1));
            acc = vfmaq_f32(acc, vld1q_f32(Ip + k - 1), vld1q_f32(p_im + k - 1));
            acc = vfmaq_f32(acc, vld1q_f32(Dc + k - 1), vld1q_f32(p_dm + k - 1));
            float32x4_t vm = vmulq_f32(acc, vld1q_f32(em + k));
            vst1q_f32(Mc + k, vm);
            v_sumE = vaddq_f32(v_sumE, vm);
            float32x4_t vi = vmulq_f32(vfmaq_f32(vmulq_f32(vld1q_f32(Mp + k), vld1q_f32(p_mi + k)), vld1q_f32(Ip + k), vld1q_f32(p_ii + k)), vld1q_f32(ei + k));
            vst1q_f32(Ic + k, vi);
        }
        float sumE = Mc[0] + vaddvq_f32(v_sumE);
        for (; k < L; ++k) {
            float m_val = em[k] * (xB * p_bm[k] + Mp[k - 1] * p_mm[k - 1] + Ip[k - 1] * p_im[k - 1] + Dc[k - 1] * p_dm[k - 1]);
            Mc[k] = m_val; sumE += m_val;
            Ic[k] = ei[k] * (Mp[k] * p_mi[k] + Ip[k] * p_ii[k]);
        }
        Ic[L - 1] = 0.0f;
        Dc[0] = 0.0f;
        float d_prev = 0.0f;
        for (int kd = 1; kd < L; ++kd) {
            d_prev = Mc[kd - 1] * p_md[kd - 1] + d_prev * p_dd[kd - 1];
            Dc[kd] = d_prev; sumE += d_prev;
        }
        xE = sumE;
        xJ = xJ * p_loop + xE * 0.5f;
        xC = xC * p_loop + xE * 0.5f;
        xN = xN * p_loop;
        xB = (xN + xJ) * p_move;
        float scale = std::max(1e-30f, xN + xB + xC + xJ + sumE);
        float inv_s = 1.0f / scale;
        log_scale_sum += std::log(double(scale));
        const float32x4_t v_inv = vdupq_n_f32(inv_s);
        for (int ks = 0; ks < L4; ks += 4) {
            vst1q_f32(Mc + ks, vmulq_f32(vld1q_f32(Mc + ks), v_inv));
            vst1q_f32(Ic + ks, vmulq_f32(vld1q_f32(Ic + ks), v_inv));
            vst1q_f32(Dc + ks, vmulq_f32(vld1q_f32(Dc + ks), v_inv));
        }
        xN *= inv_s; xB *= inv_s; xE *= inv_s; xC *= inv_s; xJ *= inv_s;
        std::swap(Mp, Mc); std::swap(Ip, Ic);
    }
    double fwd_ll = std::log(std::max(1e-38, double(xC * p_move))) + log_scale_sum;
    double null1 = double(L_seq) * std::log(double(L_seq) / (double(L_seq) + 1.0)) + std::log(1.0 / (double(L_seq) + 1.0));
    return static_cast<float>((fwd_ll - null1) * INV_LN2);
}

struct ExactFBResult {
    float raw_bits = -1e9f;
    float null2_bias_bits = 0.0f;
    float net_bits = -1e9f;
    float exp_doms = 1.0f;
    int env_start = 0, env_end = 0;
    int hmm_start = 0, hmm_end = 0; // Posterior match-state envelope on profile [0..L]
};

inline ExactFBResult neon_plan7_fb_null2(const HmmProfile& hp, const uint8_t* seq, int L_seq, bool multihit, ForwardWorkspace& ws) {
    const int L = hp.L, L4 = hp.L4;
    const size_t mat_sz = static_cast<size_t>(L_seq) * static_cast<size_t>(L4);
    if (ws.M_all.size() < mat_sz) ws.M_all.resize(mat_sz);
    if (ws.I_all.size() < mat_sz) ws.I_all.resize(mat_sz);
    if ((int)ws.inv_scales.size() < L_seq) ws.inv_scales.resize(L_seq);
    if ((int)ws.xB_all.size() < L_seq) ws.xB_all.resize(L_seq);
    if ((int)ws.D_curr.size() < L4 + 4) ws.D_curr.resize(L4 + 4);
    if ((int)ws.M_prev.size() < L4 + 4) ws.M_prev.resize(L4 + 4);
    if ((int)ws.I_prev.size() < L4 + 4) ws.I_prev.resize(L4 + 4);

    float *Mp = ws.M_prev.data(), *Ip = ws.I_prev.data(), *Dc = ws.D_curr.data();
    std::memset(Mp, 0, sizeof(float) * L4); std::memset(Ip, 0, sizeof(float) * L4); std::memset(Dc, 0, sizeof(float) * L4);

    const float n_loops = multihit ? 3.0f : 2.0f;
    const float p_loop = float(L_seq) / (float(L_seq) + n_loops);
    const float p_move = n_loops / (float(L_seq) + n_loops);
    const float p_EC = multihit ? 0.5f : 1.0f;
    const float p_EJ = multihit ? 0.5f : 0.0f;

    float xN = 1.0f, xB = p_move, xE = 0.0f, xC = 0.0f, xJ = 0.0f;
    double log_scale_sum = 0.0;
    const float *p_mm = hp.p_mm.data(), *p_mi = hp.p_mi.data(), *p_md = hp.p_md.data();
    const float *p_im = hp.p_im.data(), *p_ii = hp.p_ii.data(), *p_dm = hp.p_dm.data(), *p_dd = hp.p_dd.data(), *p_bm = hp.p_bm.data();

    for (int i = 0; i < L_seq; ++i) {
        const uint8_t a = seq[i];
        const float* em = hp.em_odds.data() + a * L4;
        const float* ei = hp.ei_odds.data() + a * L4;
        float* Mc = ws.M_all.data() + static_cast<size_t>(i) * L4;
        float* Ic = ws.I_all.data() + static_cast<size_t>(i) * L4;
        ws.xB_all[i] = xB;

        const float32x4_t vxB = vdupq_n_f32(xB);
        float32x4_t v_sumE = vdupq_n_f32(0.0f);
        Mc[0] = em[0] * (xB * p_bm[0]);
        Ic[0] = ei[0] * (Mp[0] * p_mi[0] + Ip[0] * p_ii[0]);
        int k = 1;
        for (; k + 3 < L; k += 4) {
            float32x4_t acc = vmulq_f32(vxB, vld1q_f32(p_bm + k));
            acc = vfmaq_f32(acc, vld1q_f32(Mp + k - 1), vld1q_f32(p_mm + k - 1));
            acc = vfmaq_f32(acc, vld1q_f32(Ip + k - 1), vld1q_f32(p_im + k - 1));
            acc = vfmaq_f32(acc, vld1q_f32(Dc + k - 1), vld1q_f32(p_dm + k - 1));
            float32x4_t vm = vmulq_f32(acc, vld1q_f32(em + k));
            vst1q_f32(Mc + k, vm);
            v_sumE = vaddq_f32(v_sumE, vm);
            float32x4_t vi = vmulq_f32(vfmaq_f32(vmulq_f32(vld1q_f32(Mp + k), vld1q_f32(p_mi + k)), vld1q_f32(Ip + k), vld1q_f32(p_ii + k)), vld1q_f32(ei + k));
            vst1q_f32(Ic + k, vi);
        }
        float sumE = Mc[0] + vaddvq_f32(v_sumE);
        for (; k < L; ++k) {
            float m_val = em[k] * (xB * p_bm[k] + Mp[k - 1] * p_mm[k - 1] + Ip[k - 1] * p_im[k - 1] + Dc[k - 1] * p_dm[k - 1]);
            Mc[k] = m_val; sumE += m_val;
            Ic[k] = ei[k] * (Mp[k] * p_mi[k] + Ip[k] * p_ii[k]);
        }
        for (int kp = L; kp < L4; ++kp) { Mc[kp] = 0.0f; Ic[kp] = 0.0f; }
        Ic[L - 1] = 0.0f;
        Dc[0] = 0.0f;
        float d_prev = 0.0f;
        for (int kd = 1; kd < L; ++kd) {
            d_prev = Mc[kd - 1] * p_md[kd - 1] + d_prev * p_dd[kd - 1];
            Dc[kd] = d_prev; sumE += d_prev;
        }
        xE = sumE;
        xJ = xJ * p_loop + xE * p_EJ;
        xC = xC * p_loop + xE * p_EC;
        xN = xN * p_loop;
        xB = (xN + xJ) * p_move;
        float scale = std::max(1e-30f, xN + xB + xC + xJ + sumE);
        float inv_s = 1.0f / scale;
        ws.inv_scales[i] = inv_s;
        log_scale_sum += std::log(double(scale));
        const float32x4_t v_inv = vdupq_n_f32(inv_s);
        for (int ks = 0; ks < L4; ks += 4) {
            vst1q_f32(Mc + ks, vmulq_f32(vld1q_f32(Mc + ks), v_inv));
            vst1q_f32(Ic + ks, vmulq_f32(vld1q_f32(Ic + ks), v_inv));
            vst1q_f32(Dc + ks, vmulq_f32(vld1q_f32(Dc + ks), v_inv));
        }
        xN *= inv_s; xB *= inv_s; xE *= inv_s; xC *= inv_s; xJ *= inv_s;
        Mp = Mc; Ip = Ic;
    }

    const double Z = std::max(1e-38, double(xC * p_move));
    const double inv_Z = 1.0 / Z;
    double fwd_ll = std::log(Z) + log_scale_sum;
    double null1 = double(L_seq) * std::log(double(L_seq) / (double(L_seq) + 1.0)) + std::log(1.0 / (double(L_seq) + 1.0));

    ExactFBResult res;
    res.raw_bits = static_cast<float>((fwd_ll - null1) * INV_LN2);

    if ((int)ws.bM_curr.size() < L4 + 4) {
        ws.bM_curr.resize(L4 + 4); ws.bI_curr.resize(L4 + 4); ws.bD_curr.resize(L4 + 4);
        ws.bM_prev.resize(L4 + 4); ws.bI_prev.resize(L4 + 4); ws.bD_prev.resize(L4 + 4);
    }
    if ((int)ws.w_M.size() < L) ws.w_M.resize(L);
    if ((int)ws.dom_occ.size() < L_seq) ws.dom_occ.resize(L_seq);

    float *bMc = ws.bM_curr.data(), *bIc = ws.bI_curr.data(), *bDc = ws.bD_curr.data();
    float *bMp = ws.bM_prev.data(), *bIp = ws.bI_prev.data(), *bDp = ws.bD_prev.data();
    std::memset(bMc, 0, sizeof(float) * L4); std::memset(bIc, 0, sizeof(float) * L4); std::memset(bDc, 0, sizeof(float) * L4);
    std::fill_n(ws.w_M.data(), L, 0.0);
    double w_I_tot = 0.0, exp_doms_tot = 0.0;
    float bN = 0.0f, bB = 0.0f, bC = p_move, bJ = 0.0f;
    const float32x4_t v_invZ = vdupq_n_f32(static_cast<float>(inv_Z));

    for (int i = L_seq - 1; i >= 0; --i) {
        const uint8_t a = seq[i];
        const float inv_s = ws.inv_scales[i];
        const float* em = hp.em_odds.data() + a * L4;
        const float* ei = hp.ei_odds.data() + a * L4;
        const float* Mf = ws.M_all.data() + static_cast<size_t>(i) * L4;
        const float* If = ws.I_all.data() + static_cast<size_t>(i) * L4;

        bN += bB * p_move; bJ += bB * p_move;
        float bE = bC * p_EC + bJ * p_EJ;
        float bN_p = bN * p_loop, bC_p = bC * p_loop, bJ_p = bJ * p_loop;
        const float32x4_t vbE = vdupq_n_f32(bE);
        for (int k = 0; k < L4; k += 4) {
            vst1q_f32(bMc + k, vaddq_f32(vld1q_f32(bMc + k), vbE));
            vst1q_f32(bDc + k, vaddq_f32(vld1q_f32(bDc + k), vbE));
        }
        bDc[0] -= bE;
        for (int k = L - 1; k >= 1; --k) {
            float bd = bDc[k];
            bMc[k - 1] += bd * p_md[k - 1];
            bDc[k - 1] += bd * p_dd[k - 1];
        }
        float32x4_t v_occ = vdupq_n_f32(0.0f), v_wI = vdupq_n_f32(0.0f), v_bBp = vdupq_n_f32(0.0f);
        const float32x4_t v_invs = vdupq_n_f32(inv_s);
        int k = 0;
        for (; k + 3 < L; k += 4) {
            float32x4_t v_mf = vld1q_f32(Mf + k), v_if = vld1q_f32(If + k);
            float32x4_t v_bm = vld1q_f32(bMc + k), v_bi = vld1q_f32(bIc + k);
            float32x4_t v_pm = vmulq_f32(vmulq_f32(v_mf, v_bm), v_invZ);
            float32x4_t v_pi = vmulq_f32(vmulq_f32(v_if, v_bi), v_invZ);
            v_occ = vaddq_f32(v_occ, vaddq_f32(v_pm, v_pi));
            v_wI = vaddq_f32(v_wI, v_pi);
            float pm_arr[4]; vst1q_f32(pm_arr, v_pm);
            ws.w_M[k] += pm_arr[0]; ws.w_M[k + 1] += pm_arr[1]; ws.w_M[k + 2] += pm_arr[2]; ws.w_M[k + 3] += pm_arr[3];
            float32x4_t v_bme = vmulq_f32(vmulq_f32(v_bm, vld1q_f32(em + k)), v_invs);
            v_bBp = vfmaq_f32(v_bBp, v_bme, vld1q_f32(p_bm + k));
            vst1q_f32(bMc + k, v_bme);
            vst1q_f32(bIc + k, vmulq_f32(vmulq_f32(v_bi, vld1q_f32(ei + k)), v_invs));
        }
        double occ_i = double(vaddvq_f32(v_occ));
        w_I_tot += double(vaddvq_f32(v_wI));
        float bB_p = vaddvq_f32(v_bBp);
        for (; k < L; ++k) {
            double pm = double(Mf[k]) * double(bMc[k]) * inv_Z;
            double pi = double(If[k]) * double(bIc[k]) * inv_Z;
            ws.w_M[k] += pm; w_I_tot += pi; occ_i += pm + pi;
            float bme = bMc[k] * em[k] * inv_s;
            bB_p += bme * p_bm[k];
            bMc[k] = bme;
            bIc[k] = bIc[k] * ei[k] * inv_s;
        }
        ws.dom_occ[i] = static_cast<float>(std::clamp(occ_i, 0.0, 1.0));
        bMc[L] = 0.0f; bIc[L - 1] = 0.0f;

        int kp = 0;
        for (; kp + 3 < L - 1; kp += 4) {
            float32x4_t v_bme1 = vld1q_f32(bMc + kp + 1), v_bie0 = vld1q_f32(bIc + kp);
            vst1q_f32(bMp + kp, vfmaq_f32(vmulq_f32(v_bme1, vld1q_f32(p_mm + kp)), v_bie0, vld1q_f32(p_mi + kp)));
            vst1q_f32(bIp + kp, vfmaq_f32(vmulq_f32(v_bme1, vld1q_f32(p_im + kp)), v_bie0, vld1q_f32(p_ii + kp)));
            vst1q_f32(bDp + kp, vmulq_f32(v_bme1, vld1q_f32(p_dm + kp)));
        }
        for (; kp < L - 1; ++kp) {
            float bme1 = bMc[kp + 1], bie0 = bIc[kp];
            bMp[kp] = bme1 * p_mm[kp] + bie0 * p_mi[kp];
            bIp[kp] = bme1 * p_im[kp] + bie0 * p_ii[kp];
            bDp[kp] = bme1 * p_dm[kp];
        }
        for (int kz = L - 1; kz < L4; ++kz) { bMp[kz] = 0.0f; bIp[kz] = 0.0f; bDp[kz] = 0.0f; }
        exp_doms_tot += double(ws.xB_all[i]) * double(bB_p) * inv_Z;
        bN = bN_p * inv_s; bC = bC_p * inv_s; bJ = bJ_p * inv_s; bB = bB_p;
        std::swap(bMc, bMp); std::swap(bIc, bIp); std::swap(bDc, bDp);
    }
    res.exp_doms = static_cast<float>(exp_doms_tot);

    double p_bar[20]{};
    double w_tot = w_I_tot;
    for (int a = 0; a < 20; ++a) p_bar[a] = w_I_tot * P7_BG[a];
    int hs_m = -1, he_m = -1, peak_k = 0;
    double peak_wm = -1.0;
    for (int k = 0; k < L; ++k) {
        double wk = ws.w_M[k];
        if (wk > peak_wm) { peak_wm = wk; peak_k = k; }
        if (wk >= 0.25) { if (hs_m < 0) hs_m = k; he_m = k + 1; }
        if (wk <= 0.0) continue;
        w_tot += wk;
        const float* mp = hp.m_prob.data() + k * 20;
        for (int a = 0; a < 20; ++a) p_bar[a] += wk * double(mp[a]);
    }
    if (hs_m < 0) { hs_m = peak_k; he_m = peak_k + 1; }
    res.hmm_start = hs_m;
    res.hmm_end = he_m;

    double bias_nats = 0.0;
    if (w_tot > 1e-6) {
        double inv_w = 1.0 / w_tot;
        double odds[20];
        for (int a = 0; a < 20; ++a) odds[a] = std::max(1e-7, p_bar[a] * inv_w) / P7_BG[a];
        double dom_ll = 0.0;
        for (int i = 0; i < L_seq; ++i) {
            uint8_t a = seq[i];
            if (a < 20) {
                double d_occ = double(ws.dom_occ[i]);
                dom_ll += std::log(std::max(1e-12, (1.0 - d_occ) + d_occ * odds[a]));
            }
        }
        const double log_w = std::log(1.0 / 256.0), log_1mw = std::log(255.0 / 256.0);
        double x = log_w + dom_ll;
        bias_nats = (x > log_1mw) ? (x + std::log1p(std::exp(log_1mw - x))) : (log_1mw + std::log1p(std::exp(x - log_1mw)));
        if (bias_nats < 0.0) bias_nats = 0.0;
    }
    res.null2_bias_bits = static_cast<float>(bias_nats * INV_LN2);
    res.net_bits = res.raw_bits - res.null2_bias_bits;

    int es = -1, ee = -1, peak_i = 0;
    float peak_v = -1.0f;
    for (int i = 0; i < L_seq; ++i) {
        float v = ws.dom_occ[i];
        if (v > peak_v) { peak_v = v; peak_i = i; }
        if (v >= 0.5f) { if (es < 0) es = i; ee = i + 1; }
    }
    if (es < 0) { es = peak_i; ee = peak_i + 1; }
    res.env_start = es;
    res.env_end = ee;
    return res;
}

struct BinCodePhysics {
    float cov11 = 0.0f;
    float cov_tga = 0.0f; // Table 4 & Table 25 share identical stop codons (TAA, TAG; TGA readthrough)
    float cov15 = 0.0f;   // Table 15 (TAA, TGA stop; TAG readthrough)
    float tga_per_kb_orf = 0.0f;
    float tag_per_kb_orf = 0.0f;
    bool candidate_tga_recoded = false; // triggers Table 4 vs Table 25 HMM+KOSketch tournament!
    bool candidate_t15_recoded = false; // triggers Table 15 tournament!
};

inline BinCodePhysics analyze_bin_code_physics(const std::vector<std::vector<uint8_t>>& ctg_dna, std::vector<uint8_t>& cov_buf) {
    const auto& tbl = tables();
    const int MIN_AA = 90;
    uint64_t tot_bp = 0, b11 = 0, btga = 0, b15 = 0;
    uint64_t tga_in_orf = 0, tgg_in_orf = 0, tga_codons = 0;
    uint64_t tag_in_orf = 0, t15_codons = 0;

    for (const auto& dna_vec : ctg_dna) {
        const int L = (int)dna_vec.size();
        if (L < 500) continue;
        tot_bp += (uint64_t)L;
        if ((int)cov_buf.size() < L * 3) cov_buf.resize(L * 3);
        uint8_t* c11  = cov_buf.data();
        uint8_t* ctga = cov_buf.data() + L;
        uint8_t* c15  = cov_buf.data() + L * 2;
        std::memset(c11, 0, L * 3);
        const uint8_t* dna = dna_vec.data();

        auto scan_strand = [&](bool rev) {
            for (int f = 0; f < 3; ++f) {
                int s11 = f, n11 = 0;
                int stga = f, ntga = 0, cur_tga = 0, cur_tgg = 0;
                int s15 = f, n15 = 0, cur_tag = 0;
                for (int r = f; r + 2 < L; r += 3) {
                    uint8_t x0, x1, x2;
                    if (!rev) { x0 = dna[r]; x1 = dna[r + 1]; x2 = dna[r + 2]; }
                    else { int p0 = L - 1 - r; x0 = 3 - dna[p0]; x1 = 3 - dna[p0 - 1]; x2 = 3 - dna[p0 - 2]; }
                    int cod = (x0 < 4 && x1 < 4 && x2 < 4) ? ((x0 << 4) | (x1 << 2) | x2) : -1;
                    uint8_t a11  = (cod >= 0) ? tbl.t11[cod] : 20;
                    uint8_t atga = (cod >= 0) ? tbl.t4[cod]  : 20;
                    uint8_t a15  = (cod >= 0) ? tbl.t15[cod] : 20;

                    if (a11 == 255) {
                        if (n11 >= MIN_AA) {
                            int ds = rev ? (L - r) : s11, de = rev ? (L - s11) : r;
                            std::memset(c11 + ds, 1, de - ds);
                        }
                        s11 = r + 3; n11 = 0;
                    } else n11++;

                    if (atga == 255) {
                        if (ntga >= MIN_AA) {
                            int ds = rev ? (L - r) : stga, de = rev ? (L - stga) : r;
                            std::memset(ctga + ds, 1, de - ds);
                            tga_in_orf += cur_tga; tgg_in_orf += cur_tgg; tga_codons += ntga;
                        }
                        stga = r + 3; ntga = 0; cur_tga = 0; cur_tgg = 0;
                    } else {
                        if (cod == CodonTables::CODON_TGA) cur_tga++;
                        else if (cod == CodonTables::CODON_TGG) cur_tgg++;
                        ntga++;
                    }

                    if (a15 == 255) {
                        if (n15 >= MIN_AA) {
                            int ds = rev ? (L - r) : s15, de = rev ? (L - s15) : r;
                            std::memset(c15 + ds, 1, de - ds);
                            tag_in_orf += cur_tag; t15_codons += n15;
                        }
                        s15 = r + 3; n15 = 0; cur_tag = 0;
                    } else {
                        if (cod == CodonTables::CODON_TAG) cur_tag++;
                        n15++;
                    }
                }
                if (n11 >= MIN_AA) { int er = s11 + n11 * 3; std::memset(c11 + (rev ? L - er : s11), 1, n11 * 3); }
                if (ntga >= MIN_AA) {
                    int er = stga + ntga * 3; std::memset(ctga + (rev ? L - er : stga), 1, ntga * 3);
                    tga_in_orf += cur_tga; tgg_in_orf += cur_tgg; tga_codons += ntga;
                }
                if (n15 >= MIN_AA) {
                    int er = s15 + n15 * 3; std::memset(c15 + (rev ? L - er : s15), 1, n15 * 3);
                    tag_in_orf += cur_tag; t15_codons += n15;
                }
            }
        };
        scan_strand(false);
        scan_strand(true);
        for (int i = 0; i < L; ++i) { b11 += c11[i]; btga += ctga[i]; b15 += c15[i]; }
    }

    BinCodePhysics p{};
    if (tot_bp == 0) return p;
    p.cov11  = float(double(b11)  / double(tot_bp));
    p.cov_tga = float(double(btga) / double(tot_bp));
    p.cov15  = float(double(b15)  / double(tot_bp));
    p.tga_per_kb_orf = tga_codons > 0 ? float(1000.0 * double(tga_in_orf) / double(tga_codons * 3)) : 0.0f;
    p.tag_per_kb_orf = t15_codons > 0 ? float(1000.0 * double(tag_in_orf) / double(t15_codons * 3)) : 0.0f;

    float dtga = p.cov_tga - p.cov11;
    float d15  = p.cov15   - p.cov11;
    // Trigger TGA-readthrough tournament (Code 4 vs Code 25 vs Code 11) whenever TGA readthrough jumps coding density!
    p.candidate_tga_recoded = (dtga >= 0.055f && p.cov_tga >= 0.62f && dtga > d15 + 0.02f && tga_in_orf >= 8);
    // Trigger TAG-readthrough tournament (Code 15 vs Code 11) whenever TAG readthrough jumps coding density!
    p.candidate_t15_recoded = (d15 >= 0.055f && p.cov15 >= 0.62f && d15 > dtga + 0.02f && tag_in_orf >= 8);
    return p;
}

struct OrfSpan {
    int dna_start;
    int dna_end;
    uint8_t strand;
    uint8_t touches_edge;
    uint32_t seq_off;
    int aa_len;
};

struct MarkerHit {
    int contig_idx;
    int dna_start;
    int dna_end;
    uint8_t strand;
    uint8_t is_edge_partial; // 0 = passed full GA/TC cutoff; 1 = contig-edge partial fragment
    int hmm_id;
    float score;
    int orf_aa_len;
    int hmm_L;
    int hmm_start;
    int hmm_end;
    std::vector<uint32_t> aa4mers;
};

inline void extract_6frame_orfs(
    const uint8_t* dna, int L, int gcode, int min_aa_int, int min_aa_edge,
    std::vector<uint8_t>& aa_buf, std::vector<OrfSpan>& orfs, std::vector<uint8_t>& cur_aa
) {
    const auto& tbl = tables();
    const uint8_t* codon_tbl = (gcode == 4) ? tbl.t4 : (gcode == 25) ? tbl.t25 : (gcode == 15) ? tbl.t15 : tbl.t11;
    const uint8_t* start_tbl = (gcode == 4) ? tbl.is_start_t4 : tbl.is_start_std;
    aa_buf.clear();
    orfs.clear();

    auto emit_orf = [&](int start_pos, int end_pos, uint8_t strand, int first_start_idx, bool touches_5p, bool touches_3p) {
        int raw_len = (int)cur_aa.size();
        if (raw_len < min_aa_edge) return;
        int trim = 0;
        bool edge = touches_5p || touches_3p;
        int min_req = edge ? min_aa_edge : min_aa_int;
        if (!touches_5p) {
            if (first_start_idx < 0) return;
            trim = first_start_idx;
        }
        int eff_len = raw_len - trim;
        if (eff_len < min_req) return;
        uint32_t off = static_cast<uint32_t>(aa_buf.size());
        aa_buf.insert(aa_buf.end(), cur_aa.begin() + trim, cur_aa.end());
        uint8_t edge_flag = edge ? 1 : 0;
        if (strand == 0) orfs.push_back({start_pos + trim * 3, end_pos, 0, edge_flag, off, eff_len});
        else             orfs.push_back({start_pos, end_pos - trim * 3, 1, edge_flag, off, eff_len});
    };

    for (int f = 0; f < 3; ++f) {
        cur_aa.clear();
        int start_pos = f, first_start = -1;
        bool at_5p = true;
        for (int p = f; p + 2 < L; p += 3) {
            uint8_t b0 = dna[p], b1 = dna[p + 1], b2 = dna[p + 2];
            uint8_t aa = 20;
            if (b0 < 4 && b1 < 4 && b2 < 4) {
                int cod = (b0 << 4) | (b1 << 2) | b2;
                aa = codon_tbl[cod];
                if (aa != 255 && first_start < 0 && start_tbl[cod]) first_start = (int)cur_aa.size();
            }
            if (aa == 255) {
                emit_orf(start_pos, p, 0, first_start, at_5p, false);
                cur_aa.clear(); start_pos = p + 3; first_start = -1; at_5p = false;
            } else cur_aa.push_back(aa);
        }
        emit_orf(start_pos, start_pos + (int)cur_aa.size() * 3, 0, first_start, at_5p, true);
    }

    for (int f = 0; f < 3; ++f) {
        cur_aa.clear();
        int rc_start = f, first_start = -1;
        bool at_5p = true;
        for (int r = f; r + 2 < L; r += 3) {
            int p0 = L - 1 - r;
            uint8_t b0 = dna[p0], b1 = dna[p0 - 1], b2 = dna[p0 - 2];
            uint8_t aa = 20;
            if (b0 < 4 && b1 < 4 && b2 < 4) {
                int cod = ((3 - b0) << 4) | ((3 - b1) << 2) | (3 - b2);
                aa = codon_tbl[cod];
                if (aa != 255 && first_start < 0 && start_tbl[cod]) first_start = (int)cur_aa.size();
            }
            if (aa == 255) {
                int n_aa = (int)cur_aa.size();
                int d_end = L - rc_start, d_start = d_end - n_aa * 3;
                emit_orf(d_start, d_end, 1, first_start, at_5p, false);
                cur_aa.clear(); rc_start = r + 3; first_start = -1; at_5p = false;
            } else cur_aa.push_back(aa);
        }
        int n_aa = (int)cur_aa.size();
        int d_end = L - rc_start, d_start = d_end - n_aa * 3;
        emit_orf(d_start, d_end, 1, first_start, at_5p, true);
    }
}

inline void scan_orf_set_hmm(
    int contig_idx,
    const std::vector<uint8_t>& aa_buf, const std::vector<OrfSpan>& orfs,
    const std::vector<HmmProfile>& hmms, const SeedIndex4& sidx,
    std::vector<uint8_t>& msv_dp, ForwardWorkspace& fws,
    std::vector<MarkerHit>& out_hits
) {
    const int H = (int)hmms.size();
    struct HmmTrack { uint32_t stamp; int16_t last_diag; uint8_t passed; };
    static thread_local std::vector<HmmTrack> htrack;
    static thread_local uint32_t cur_stamp = 0;
    if ((int)htrack.size() < H) htrack.assign(H, {0, 30000, 0});
    static thread_local std::vector<int> cand_hmms;

    const uint64_t* has_seed = sidx.has_seed;
    const uint32_t* offs = sidx.offsets.data();
    const SeedPosting* posts = sidx.postings.data();

    for (const auto& orf : orfs) {
        const uint8_t* seq = aa_buf.data() + orf.seq_off;
        const int L_aa = orf.aa_len;
        if (L_aa < 20) continue;

        cur_stamp++;
        if (cur_stamp == 0) {
            for (auto& ht : htrack) ht.stamp = 0;
            cur_stamp = 1;
        }
        cand_hmms.clear();

        uint32_t code = 0;
        int valid_run = 0;
        for (int i = 0; i < L_aa; ++i) {
            uint8_t a = seq[i];
            if (a >= 20) { code = 0; valid_run = 0; continue; }
            if (valid_run < 4) { code = code * 20u + uint32_t(a); if (++valid_run < 4) continue; }
            else code = (code - uint32_t(seq[i - 4]) * 8000u) * 20u + uint32_t(a);

            if (!((has_seed[code >> 6] >> (code & 63)) & 1ULL)) continue;
            uint32_t p0 = offs[code], p1 = offs[code + 1];
            const int i_seed = i - 3;
            for (uint32_t p = p0; p < p1; ++p) {
                const uint16_t h = posts[p].hmm_id;
                HmmTrack& ht = htrack[h];
                if (ht.stamp == cur_stamp && ht.passed) continue;
                const int j = posts[p].pos_j;
                int16_t diag = static_cast<int16_t>(i_seed - j);
                if (ht.stamp == cur_stamp && ht.last_diag == diag) continue;
                ht.stamp = cur_stamp;
                ht.last_diag = diag;
                int hsp_q2 = ungapped_xdrop_q2(hmms[h], seq, L_aa, i_seed, j, 12);
                if (hsp_q2 >= hmms[h].hsp_gate_q2) {
                    ht.passed = 1;
                    cand_hmms.push_back(h);
                } else {
                    ht.passed = 0;
                }
            }
        }
        if (cand_hmms.empty()) continue;

        for (int h : cand_hmms) {
            const HmmProfile& hp = hmms[h];
            float msv_b = neon_msv_score(hp, seq, L_aa, msv_dp);
            float edge_floor = orf.touches_edge ? std::max(28.0f, hp.cutoff_seq * 0.58f) : hp.cutoff_seq;
            if (msv_b < std::min(hp.msv_gate_bits, edge_floor - 16.0f)) continue;

            float fwd_raw = neon_plan7_forward_fast(hp, seq, L_aa, fws);
            if (fwd_raw < edge_floor - 0.5f) continue;

            ExactFBResult seq_fb = neon_plan7_fb_null2(hp, seq, L_aa, true, fws);
            uint8_t is_edge_part = 0;
            int env_s = seq_fb.env_start, env_e = seq_fb.env_end;
            int hmm_s = seq_fb.hmm_start, hmm_e = seq_fb.hmm_end;

            if (seq_fb.net_bits >= hp.cutoff_seq) {
                if (hp.cutoff_dom > 0.0f && (seq_fb.exp_doms > 1.25f || seq_fb.net_bits < hp.cutoff_dom + 3.0f)) {
                    ExactFBResult dom_fb = neon_plan7_fb_null2(hp, seq, L_aa, false, fws);
                    if (dom_fb.net_bits < hp.cutoff_dom) continue;
                    env_s = dom_fb.env_start; env_e = dom_fb.env_end;
                    hmm_s = dom_fb.hmm_start; hmm_e = dom_fb.hmm_end;
                }
            } else if (orf.touches_edge && seq_fb.net_bits >= edge_floor) {
                int aln_len = std::max(1, env_e - env_s);
                // High specific density (>= 0.60 bits/aa) on contig edge -> genuine split SCG fragment!
                if (aln_len >= 35 && (seq_fb.net_bits / float(aln_len)) >= 0.60f && seq_fb.net_bits >= 32.0f) {
                    is_edge_part = 1;
                } else {
                    continue;
                }
            } else {
                continue;
            }

            int hs = (orf.strand == 0) ? (orf.dna_start + env_s * 3) : (orf.dna_end - env_e * 3);
            int he = (orf.strand == 0) ? (orf.dna_start + env_e * 3) : (orf.dna_end - env_s * 3);

            std::vector<uint32_t> k4;
            int es = std::max(0, env_s), ee = std::min(L_aa, env_e);
            if (ee - es >= 4) {
                k4.reserve((size_t)(ee - es));
                uint32_t c4 = 0; int vr = 0;
                for (int qi = es; qi < ee; ++qi) {
                    uint8_t a = seq[qi];
                    if (a >= 20) { c4 = 0; vr = 0; continue; }
                    if (vr < 4) { c4 = c4 * 20u + a; if (++vr < 4) continue; }
                    else c4 = (c4 - uint32_t(seq[qi - 4]) * 8000u) * 20u + a;
                    k4.push_back(c4);
                }
                std::sort(k4.begin(), k4.end());
                k4.erase(std::unique(k4.begin(), k4.end()), k4.end());
            }
            out_hits.push_back({contig_idx, hs, he, orf.strand, is_edge_part, h, seq_fb.net_bits, L_aa, hp.L, hmm_s, hmm_e, std::move(k4)});
        }
    }

    // Per-contig coordinate overlap deduplication (prefer full GA hits over partial hits, then higher score)
    if (out_hits.size() > 1) {
        std::sort(out_hits.begin(), out_hits.end(), [](const MarkerHit& a, const MarkerHit& b) {
            if (a.is_edge_partial != b.is_edge_partial) return a.is_edge_partial < b.is_edge_partial;
            if (a.score != b.score) return a.score > b.score;
            if (a.dna_start != b.dna_start) return a.dna_start < b.dna_start;
            return a.hmm_id < b.hmm_id;
        });
        std::vector<MarkerHit> kept;
        kept.reserve(out_hits.size());
        for (const auto& h : out_hits) {
            bool clash = false;
            int hlen = std::max(1, h.dna_end - h.dna_start);
            for (const auto& k : kept) {
                if (h.contig_idx != k.contig_idx) continue;
                int ov = std::min(h.dna_end, k.dna_end) - std::max(h.dna_start, k.dna_start);
                int klen = std::max(1, k.dna_end - k.dna_start);
                if (ov > 0 && ov * 2 >= std::min(hlen, klen)) { clash = true; break; }
            }
            if (!clash) kept.push_back(h);
        }
        out_hits = std::move(kept);
    }
}

} // namespace bettercheck
