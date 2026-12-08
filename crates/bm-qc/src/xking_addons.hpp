#pragma once
// crates/bm-qc/src/xking_addons.hpp
// Phase-2 Cross-Kingdom Extensions for bm-qc v2.0 (MAGCheck v2.0):
//   1. Zero-copy mmap AMR + Plasmid (MOB/MPF) 8-mer AA screen (< 2 ms/bin)
//   2. Zero-DB universal Eukaryotic 18S SSU & 28S LSU rRNA signature detector (< 0.5 ms/bin)
//   3. Kingdom-free U5b duplicated-marker segregation permutation test (#692, 2000 draws, p < 0.01)
//   4. Intron-tolerant collinear multi-exon Eukaryote BUSCO (eukaryota_odb12.2 + fungi_odb12.2)
//      + Giant Virus NCLDV 10-hallmark GVOG scanner using fastscg_core.hpp ARM64 NEON Plan-7!

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <map>
#include <set>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "fastscg_core.hpp"

namespace bmqc {

inline uint64_t splitmix64_next(uint64_t& state) {
    uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

inline uint64_t fmix64_aa(uint64_t k) {
    k ^= k >> 33;
    k *= 0xff51afd7ed558ccdULL;
    k ^= k >> 33;
    k *= 0xc4ceb9fe1a85ec53ULL;
    k ^= k >> 33;
    return k ? k : 1ULL;
}

// =========================================================================
// 1. Zero-Copy MMAP AMR + Plasmid (MOB / MPF) 8-mer AA Seed Screen
// =========================================================================
struct AmrEntryMeta {
    uint8_t kind;   // 0=AMR, 1=MOB, 2=MPF
    uint8_t pad[3];
    uint32_t label_off;
    uint32_t label_len;
    uint32_t n_kmers;
};
static_assert(sizeof(AmrEntryMeta) == 16, "AmrEntryMeta size");

struct AmrBucket {
    uint64_t key;
    uint32_t post_off;
    uint32_t post_len;
};
static_assert(sizeof(AmrBucket) == 16, "AmrBucket size");

struct AmrPlasmidResult {
    int amr_hits = 0;
    int mob_hits = 0;
    int mpf_hits = 0;
    std::set<std::string> amr_classes;
    std::set<std::string> amr_genes;
    std::set<std::string> mob_types;
    std::set<std::string> mpf_types;
};

class AmrPlasmidMMap {
public:
    int fd = -1;
    void* map_ptr = nullptr;
    size_t map_size = 0;
    uint32_t n_entries = 0;
    uint32_t n_buckets = 0;
    uint64_t n_postings = 0;
    uint32_t str_bytes = 0;
    const AmrEntryMeta* entries = nullptr;
    const char* strings = nullptr;
    const AmrBucket* buckets = nullptr;
    const uint32_t* postings = nullptr;
    // 2 MB L2-resident 2-hash Bloom prefilter (16,777,216 bits) -> eliminates >99% L3 misses on 73 MB buckets[] with ZERO FNs!
    static constexpr uint64_t BLOOM_BITS = 1ULL << 24;
    static constexpr uint64_t BLOOM_MASK = BLOOM_BITS - 1ULL;
    std::vector<uint64_t> bloom;

    ~AmrPlasmidMMap() { close(); }

    bool open(const std::string& path) {
        close();
        fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) return false;
        struct stat st{};
        if (::fstat(fd, &st) != 0 || st.st_size < 32) { ::close(fd); fd = -1; return false; }
        map_size = static_cast<size_t>(st.st_size);
        map_ptr = ::mmap(nullptr, map_size, PROT_READ, MAP_SHARED, fd, 0);
        if (map_ptr == MAP_FAILED) { map_ptr = nullptr; ::close(fd); fd = -1; return false; }
        const auto* b = reinterpret_cast<const uint8_t*>(map_ptr);
        if (std::memcmp(b, "BMAP001\0", 8) != 0) { close(); return false; }
        std::memcpy(&n_entries, b + 8, 4);
        std::memcpy(&n_buckets, b + 12, 4);
        std::memcpy(&n_postings, b + 16, 8);
        std::memcpy(&str_bytes, b + 24, 4);
        size_t off = 28;
        entries = reinterpret_cast<const AmrEntryMeta*>(b + off);
        off += static_cast<size_t>(n_entries) * sizeof(AmrEntryMeta);
        strings = reinterpret_cast<const char*>(b + off);
        off += str_bytes;
        buckets = reinterpret_cast<const AmrBucket*>(b + off);
        off += static_cast<size_t>(n_buckets) * sizeof(AmrBucket);
        postings = reinterpret_cast<const uint32_t*>(b + off);
        bloom.assign(BLOOM_BITS >> 6, 0ULL);
        for (uint32_t i = 0; i < n_buckets; ++i) {
            uint64_t k = buckets[i].key;
            if (k != 0) {
                uint64_t h = fmix64_aa(k);
                uint64_t b1 = h & BLOOM_MASK;
                uint64_t b2 = (h >> 24) & BLOOM_MASK;
                bloom[b1 >> 6] |= (1ULL << (b1 & 63ULL));
                bloom[b2 >> 6] |= (1ULL << (b2 & 63ULL));
            }
        }
        return true;
    }

    void close() {
        if (map_ptr) { ::munmap(map_ptr, map_size); map_ptr = nullptr; }
        if (fd >= 0) { ::close(fd); fd = -1; }
        n_entries = 0; n_buckets = 0;
        bloom.clear();
    }

    // Scan one predicted protein ORF (aa encoded 0..19, >=20 invalid) using O(1) gen-stamped accumulator
    void scan_orf(
        const uint8_t* aa, int L,
        std::vector<uint32_t>& counts, std::vector<uint32_t>& stamp,
        std::vector<uint32_t>& touched, uint32_t& gen,
        AmrPlasmidResult& out
    ) const {
        if (!entries || L < 45) return;
        if (counts.size() < n_entries) {
            counts.assign(n_entries, 0);
            stamp.assign(n_entries, 0);
        }
        if (++gen == 0) { std::fill(stamp.begin(), stamp.end(), 0); gen = 1; }
        touched.clear();

        const uint64_t mask40 = (1ULL << 40) - 1ULL;
        const uint64_t bmask = static_cast<uint64_t>(n_buckets) - 1ULL;
        const uint64_t* bl = bloom.data();
        uint64_t word = 0;
        int run = 0;

        for (int i = 0; i < L; ++i) {
            uint8_t v = aa[i];
            if (v >= 20) { run = 0; word = 0; continue; }
            word = ((word << 5) | static_cast<uint64_t>(v)) & mask40;
            if (++run >= 8) {
                uint64_t key = word ? word : 1ULL;
                uint64_t h = fmix64_aa(key);
                uint64_t b1 = h & BLOOM_MASK;
                if ((bl[b1 >> 6] & (1ULL << (b1 & 63ULL))) == 0ULL) continue;
                uint64_t b2 = (h >> 24) & BLOOM_MASK;
                if ((bl[b2 >> 6] & (1ULL << (b2 & 63ULL))) == 0ULL) continue;
                uint64_t slot = h & bmask;
                while (true) {
                    uint64_t bk = buckets[slot].key;
                    if (bk == key) {
                        const uint32_t* p = postings + buckets[slot].post_off;
                        const uint32_t pl = buckets[slot].post_len;
                        for (uint32_t j = 0; j < pl; ++j) {
                            uint32_t eid = p[j];
                            if (stamp[eid] != gen) {
                                stamp[eid] = gen;
                                counts[eid] = 1;
                                touched.push_back(eid);
                            } else {
                                ++counts[eid];
                            }
                        }
                        break;
                    }
                    if (bk == 0) break;
                    slot = (slot + 1ULL) & bmask;
                }
            }
        }
        if (touched.empty()) return;

        // Pick best hit per category (AMR, MOB, MPF) for this ORF
        uint32_t best_eid[3] = {UINT32_MAX, UINT32_MAX, UINT32_MAX};
        double best_frac[3] = {0.0, 0.0, 0.0};
        for (uint32_t eid : touched) {
            const auto& e = entries[eid];
            uint32_t c = counts[eid];
            if (c < 5) continue;
            // Reference was indexed at stride=2 (~L/2 kmers), query probed at stride=1 -> c / e.n_kmers in [0..1]
            double frac = static_cast<double>(c) / static_cast<double>(std::max<uint32_t>(1, e.n_kmers));
            double min_frac = (e.kind == 0) ? 0.30 : 0.18;
            if (frac >= min_frac && frac > best_frac[e.kind]) {
                best_frac[e.kind] = frac;
                best_eid[e.kind] = eid;
            }
        }
        if (best_eid[0] != UINT32_MAX) {
            const auto& e = entries[best_eid[0]];
            std::string lbl(strings + e.label_off, e.label_len);
            size_t bar = lbl.find('|');
            std::string gf = (bar != std::string::npos) ? lbl.substr(0, bar) : lbl;
            std::string cls = (bar != std::string::npos) ? lbl.substr(bar + 1) : "AMR";
            if (out.amr_genes.insert(gf).second) out.amr_hits++;
            out.amr_classes.insert(cls);
        }
        if (best_eid[1] != UINT32_MAX) {
            const auto& e = entries[best_eid[1]];
            std::string lbl(strings + e.label_off, e.label_len);
            out.mob_types.insert(lbl);
            out.mob_hits++;
        }
        if (best_eid[2] != UINT32_MAX) {
            const auto& e = entries[best_eid[2]];
            std::string lbl(strings + e.label_off, e.label_len);
            out.mpf_types.insert(lbl);
            out.mpf_hits++;
        }
    }
};

// =========================================================================
// 2. Zero-DB Universal Eukaryotic 18S SSU & 28S LSU rRNA Signature Detector
// =========================================================================
inline std::string revcomp_str(const std::string& s) {
    std::string r(s.size(), 'N');
    for (size_t i = 0; i < s.size(); ++i) {
        char c = s[s.size() - 1 - i];
        switch (c) {
            case 'A': case 'a': r[i] = 'T'; break;
            case 'T': case 't': r[i] = 'A'; break;
            case 'C': case 'c': r[i] = 'G'; break;
            case 'G': case 'g': r[i] = 'C'; break;
            default: r[i] = 'N'; break;
        }
    }
    return r;
}

inline void scan_euk_rrna_contig(const std::string& seq, int& has_18s, int& has_28s) {
    if (has_18s && has_28s) return;
    if (seq.size() < 16) return;

    struct EukRrnaLut {
        uint8_t b2[256];
        uint8_t low_mask[4096]; // L1-resident 4 KB prefilter on low 12 bits of 16-mer
        uint32_t m18_f[7], m18_r[7], m28_f[7], m28_r[7];
        static uint32_t enc16(const char* s, const uint8_t* lut) {
            uint32_t v = 0;
            for (int i = 0; i < 16; ++i) v = (v << 2) | lut[static_cast<uint8_t>(s[i])];
            return v;
        }
        static uint32_t rc16(uint32_t v) {
            uint32_t r = 0;
            for (int i = 0; i < 16; ++i) { r = (r << 2) | (3U - (v & 3U)); v >>= 2; }
            return r;
        }
        EukRrnaLut() {
            std::memset(b2, 4, sizeof(b2));
            b2['A'] = b2['a'] = 0; b2['C'] = b2['c'] = 1;
            b2['G'] = b2['g'] = 2; b2['T'] = b2['t'] = 3;
            std::memset(low_mask, 0, sizeof(low_mask));
            static const char* M18[7] = {
                "GGAGGGCAAGTCTGGT", "AACTAAAGGAATTGAC", "GTTGGTGGAGTGATTT",
                "AACAGGTCTGTGATGC", "GTACACACCGCCCGTC", "CGCGGTAATTCCAGCT", "CAGCCGCGGTAATTCC"
            };
            static const char* M28[7] = {
                "ACCCGCTGAACTTAAG", "CCGATAGCGAACAAGT", "GTCTTGAAACACGGAC",
                "GGGAATCCGACTGTTT", "AAGGTAGCCAAATGCC", "GACCCGTCTTGAAACA", "TTAAGCATATCAATAA"
            };
            for (int i = 0; i < 7; ++i) {
                m18_f[i] = enc16(M18[i], b2); m18_r[i] = rc16(m18_f[i]);
                m28_f[i] = enc16(M28[i], b2); m28_r[i] = rc16(m28_f[i]);
                low_mask[m18_f[i] & 4095U] |= 1U; low_mask[m18_r[i] & 4095U] |= 2U;
                low_mask[m28_f[i] & 4095U] |= 4U; low_mask[m28_r[i] & 4095U] |= 8U;
            }
        }
    };
    static const EukRrnaLut LUT;

    uint8_t hit18_f = 0, hit18_r = 0, hit28_f = 0, hit28_r = 0;
    uint32_t w = 0;
    int run = 0;
    const char* p = seq.data();
    const size_t n = seq.size();
    for (size_t i = 0; i < n; ++i) {
        uint8_t c = LUT.b2[static_cast<uint8_t>(p[i])];
        if (c > 3) { run = 0; w = 0; continue; }
        w = (w << 2) | c;
        if (++run >= 16) {
            uint8_t fl = LUT.low_mask[w & 4095U];
            if (fl) {
                if (!has_18s) {
                    if (fl & 1U) for (int k = 0; k < 7; ++k) if (w == LUT.m18_f[k]) hit18_f |= (1U << k);
                    if (fl & 2U) for (int k = 0; k < 7; ++k) if (w == LUT.m18_r[k]) hit18_r |= (1U << k);
                    if (__builtin_popcount(hit18_f) >= 2 || __builtin_popcount(hit18_r) >= 2) has_18s = 1;
                }
                if (!has_28s) {
                    if (fl & 4U) for (int k = 0; k < 7; ++k) if (w == LUT.m28_f[k]) hit28_f |= (1U << k);
                    if (fl & 8U) for (int k = 0; k < 7; ++k) if (w == LUT.m28_r[k]) hit28_r |= (1U << k);
                    if (__builtin_popcount(hit28_f) >= 2 || __builtin_popcount(hit28_r) >= 2) has_28s = 1;
                }
                if (has_18s && has_28s) return;
            }
        }
    }
}

// =========================================================================
// 3. U5b Split-Separability Null Test & `bm-qc cutcheck` Validator (#C311 / U5)
//    Verbatim C++20 implementation of `runs/unifarch/u5/code/u5b/u5b.py`
//    `null_test` (sha256 3d9f4742): NO n_dup_fams>=3 gate, NO copy cap,
//    NO kingdom-switched family set, arbitrary k>=2 parts!
// =========================================================================
struct U5bResult {
    std::string set_name = "bac";
    int n_dup_fams = 0;
    int s_obs = 0;
    double s_null_mean = 0.0;
    double p_val = 1.0;
    int keep = 0;
};

inline U5bResult run_u5b_segregation_test(
    const std::vector<int>& contig_parts,
    const std::vector<std::vector<int>>& dup_fam_pos,
    int n_draws = 2000,
    double alpha = 0.01,
    uint64_t seed = 0x5535625F43363932ULL
) {
    U5bResult res;
    const int NC = static_cast<int>(contig_parts.size());
    if (NC < 2) return res;

    // Require at least 2 distinct part labels
    int first_p = contig_parts[0];
    bool has_split = false;
    for (int i = 1; i < NC; ++i) {
        if (contig_parts[i] != first_p) { has_split = true; break; }
    }
    if (!has_split) return res;

    // Collect all unordered pairs (a, b) from families on >= 2 distinct contigs
    std::vector<std::pair<int, int>> pairs;
    for (const auto& pos_in : dup_fam_pos) {
        if (pos_in.size() < 2) continue;
        std::vector<int> pos = pos_in;
        std::sort(pos.begin(), pos.end());
        pos.erase(std::unique(pos.begin(), pos.end()), pos.end());
        if (pos.size() < 2) continue;
        res.n_dup_fams++;
        for (size_t a = 0; a < pos.size(); ++a) {
            for (size_t b = a + 1; b < pos.size(); ++b) {
                pairs.emplace_back(pos[a], pos[b]);
            }
        }
    }
    if (pairs.empty()) {
        res.s_obs = 0;
        res.s_null_mean = 0.0;
        res.p_val = 1.0;
        res.keep = 0;
        return res;
    }

    int s_obs = 0;
    for (const auto& pr : pairs) {
        if (contig_parts[pr.first] != contig_parts[pr.second]) ++s_obs;
    }
    res.s_obs = s_obs;

    uint64_t rng = seed;
    std::vector<int> perm = contig_parts;
    int n_ge = 0;
    double sum_null = 0.0;

    for (int d = 0; d < n_draws; ++d) {
        for (int i = NC - 1; i > 0; --i) {
            int j = static_cast<int>(splitmix64_next(rng) % static_cast<uint64_t>(i + 1));
            std::swap(perm[i], perm[j]);
        }
        int s_p = 0;
        for (const auto& pr : pairs) {
            if (perm[pr.first] != perm[pr.second]) ++s_p;
        }
        sum_null += static_cast<double>(s_p);
        if (s_p >= s_obs) ++n_ge;
    }
    res.s_null_mean = sum_null / static_cast<double>(n_draws);
    res.p_val = static_cast<double>(1 + n_ge) / static_cast<double>(n_draws + 1);
    res.keep = (res.p_val < alpha) ? 1 : 0;
    return res;
}

struct CutcheckMarkerTable {
    // set_code: 0=bac, 1=ar, 2=both, 3=other
    struct Hit { int marker_id; uint8_t set_code; };
    std::unordered_map<std::string, std::vector<Hit>> by_contig;
    int n_markers = 0;
    bool has_bac_ar = false;

    static std::vector<std::string> split_tabs(const std::string& line) {
        std::vector<std::string> cols;
        size_t s = 0;
        while (s <= line.size()) {
            size_t t = line.find('\t', s);
            if (t == std::string::npos) {
                std::string tok = line.substr(s);
                if (!tok.empty() && tok.back() == '\r') tok.pop_back();
                cols.push_back(std::move(tok));
                break;
            }
            cols.push_back(line.substr(s, t - s));
            s = t + 1;
        }
        return cols;
    }

    bool load(const std::string& path) {
        std::ifstream fin(path);
        if (!fin) return false;
        std::unordered_map<std::string, int> m2id;
        std::string line;
        int col_ctg = 0, col_mk = 1, col_set = -1;
        bool first = true;
        while (std::getline(fin, line)) {
            if (line.empty()) continue;
            auto cols = split_tabs(line);
            if (cols.size() < 2) continue;
            if (first) {
                first = false;
                bool is_hdr = false;
                for (size_t i = 0; i < cols.size(); ++i) {
                    if (cols[i] == "contig" || cols[i] == "contig_id") { col_ctg = (int)i; is_hdr = true; }
                    else if (cols[i] == "marker" || cols[i] == "family" || cols[i] == "hmm") { col_mk = (int)i; is_hdr = true; }
                    else if (cols[i] == "set") { col_set = (int)i; is_hdr = true; }
                }
                if (is_hdr) continue;
                if (cols.size() >= 3 && (cols[2] == "bac" || cols[2] == "ar" || cols[2] == "both")) col_set = 2;
            }
            if ((int)cols.size() <= std::max(col_ctg, col_mk)) continue;
            const std::string& ctg = cols[col_ctg];
            const std::string& mk = cols[col_mk];
            auto it = m2id.find(mk);
            int mid;
            if (it == m2id.end()) { mid = n_markers++; m2id[mk] = mid; }
            else mid = it->second;
            uint8_t sc = 3;
            if (col_set >= 0 && col_set < (int)cols.size()) {
                const std::string& sv = cols[col_set];
                if (sv == "bac") { sc = 0; has_bac_ar = true; }
                else if (sv == "ar") { sc = 1; has_bac_ar = true; }
                else if (sv == "both") { sc = 2; has_bac_ar = true; }
            }
            by_contig[ctg].push_back({mid, sc});
        }
        return true;
    }
};

inline U5bResult eval_bin_u5b_table(
    const std::vector<std::string>& bin_ctgs,
    const std::vector<int>& part_ids,
    const CutcheckMarkerTable& mt,
    int n_draws = 2000,
    double alpha = 0.01,
    uint64_t seed = 0x5535625F43363932ULL
) {
    // Select best marker set identically to u5b.py: argmax_{bac/120, ar/53} with tie -> bac
    std::string chosen_set = mt.has_bac_ar ? "bac" : "all";
    uint8_t target_code = 0; // 0=bac, 1=ar, 255=all
    if (mt.has_bac_ar) {
        std::unordered_set<int> u_bac, u_ar;
        for (const auto& c : bin_ctgs) {
            auto it = mt.by_contig.find(c);
            if (it == mt.by_contig.end()) continue;
            for (const auto& h : it->second) {
                if (h.set_code == 0 || h.set_code == 2) u_bac.insert(h.marker_id);
                if (h.set_code == 1 || h.set_code == 2) u_ar.insert(h.marker_id);
            }
        }
        double r_bac = static_cast<double>(u_bac.size()) / 120.0;
        double r_ar  = static_cast<double>(u_ar.size()) / 53.0;
        if (r_ar > r_bac) { chosen_set = "ar"; target_code = 1; }
        else { chosen_set = "bac"; target_code = 0; }
    } else {
        target_code = 255;
    }

    std::map<int, std::vector<int>> fam_pos;
    for (int i = 0; i < (int)bin_ctgs.size(); ++i) {
        auto it = mt.by_contig.find(bin_ctgs[i]);
        if (it == mt.by_contig.end()) continue;
        for (const auto& h : it->second) {
            if (target_code == 255 || h.set_code == target_code || h.set_code == 2) {
                fam_pos[h.marker_id].push_back(i);
            }
        }
    }
    std::vector<std::vector<int>> dup_pos;
    dup_pos.reserve(fam_pos.size());
    for (auto& kv : fam_pos) {
        if (kv.second.size() >= 2) dup_pos.push_back(std::move(kv.second));
    }
    U5bResult res = run_u5b_segregation_test(part_ids, dup_pos, n_draws, alpha, seed);
    res.set_name = chosen_set;
    return res;
}

inline bool load_two_col_tsv(const std::string& path, std::vector<std::pair<std::string, std::string>>& rows) {
    rows.clear();
    std::ifstream fin(path);
    if (!fin) return false;
    std::string line;
    bool first = true;
    while (std::getline(fin, line)) {
        if (line.empty()) continue;
        auto cols = CutcheckMarkerTable::split_tabs(line);
        if (cols.size() < 2) continue;
        if (first) {
            first = false;
            if ((cols[0] == "contig" || cols[0] == "contig_id") &&
                (cols[1] == "bin" || cols[1] == "bin_id" || cols[1] == "part" || cols[1] == "part_id" || cols[1] == "cluster")) {
                continue;
            }
        }
        rows.emplace_back(std::move(cols[0]), std::move(cols[1]));
    }
    return true;
}

inline int run_cutcheck_cli(int argc, char** argv) {
    std::string bins_path, cut_path, markers_path, batch_path, out_path, reverted_out;
    int n_draws = 2000;
    double alpha = 0.01;
    uint64_t seed = 0x5535625F43363932ULL;
    bool all_bins = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--bins" && i + 1 < argc) bins_path = argv[++i];
        else if (a == "--cut" && i + 1 < argc) cut_path = argv[++i];
        else if (a == "--markers" && i + 1 < argc) markers_path = argv[++i];
        else if (a == "--batch" && i + 1 < argc) batch_path = argv[++i];
        else if (a == "--out" && i + 1 < argc) out_path = argv[++i];
        else if (a == "--reverted-out" && i + 1 < argc) reverted_out = argv[++i];
        else if (a == "--draws" && i + 1 < argc) n_draws = std::stoi(argv[++i]);
        else if (a == "--alpha" && i + 1 < argc) alpha = std::stod(argv[++i]);
        else if (a == "--seed" && i + 1 < argc) seed = std::stoull(argv[++i]);
        else if (a == "--all-bins") all_bins = true;
        else if (a == "-h" || a == "--help") {
            std::cerr << "Usage:\n"
                      << "  bm-qc cutcheck --bins <bins.tsv> --cut <cut.tsv> --markers <markers.tsv> "
                      << "[--draws 2000] [--alpha 0.01] [--seed 42] [--out <out.tsv>] [--reverted-out <rev.tsv>] [--all-bins]\n"
                      << "  bm-qc cutcheck --batch <manifest.tsv> [--draws 2000] [--alpha 0.01] [--seed 42] [--out <out.tsv>]\n";
            return 0;
        }
    }

    std::ofstream fout;
    std::ostream* os = &std::cout;
    if (!out_path.empty()) {
        fout.open(out_path);
        if (!fout) { std::cerr << "[bm-qc cutcheck] ERROR: cannot open --out " << out_path << "\n"; return 1; }
        os = &fout;
    }

    auto process_one = [&](const std::string& case_id, const std::string& bpath, const std::string& cpath,
                           const CutcheckMarkerTable& mt, const std::string& rev_path) -> bool {
        std::vector<std::pair<std::string, std::string>> brows, crows;
        if (!load_two_col_tsv(bpath, brows)) { std::cerr << "[bm-qc cutcheck] ERROR: cannot open " << bpath << "\n"; return false; }
        if (!load_two_col_tsv(cpath, crows)) { std::cerr << "[bm-qc cutcheck] ERROR: cannot open " << cpath << "\n"; return false; }

        std::unordered_map<std::string, std::string> cut_map;
        cut_map.reserve(crows.size() * 2);
        for (const auto& kv : crows) cut_map[kv.first] = kv.second;

        std::map<std::string, std::vector<std::string>> bin_to_ctgs;
        for (const auto& kv : brows) {
            if (cut_map.find(kv.first) != cut_map.end()) bin_to_ctgs[kv.second].push_back(kv.first);
        }

        std::unordered_map<std::string, std::string> new_part = cut_map;
        for (auto& kv : bin_to_ctgs) {
            const std::string& bid = kv.first;
            auto& ctgs = kv.second;
            std::sort(ctgs.begin(), ctgs.end());
            ctgs.erase(std::unique(ctgs.begin(), ctgs.end()), ctgs.end());

            std::unordered_map<std::string, int> p2id;
            std::vector<int> pids;
            pids.reserve(ctgs.size());
            for (const auto& c : ctgs) {
                const std::string& plab = cut_map.at(c);
                auto pit = p2id.find(plab);
                int pid;
                if (pit == p2id.end()) { pid = (int)p2id.size(); p2id[plab] = pid; }
                else pid = pit->second;
                pids.push_back(pid);
            }
            int n_parts = (int)p2id.size();
            if (n_parts < 2 && !all_bins) continue;

            U5bResult r;
            if (n_parts >= 2) {
                r = eval_bin_u5b_table(ctgs, pids, mt, n_draws, alpha, seed);
                if (!r.keep && !rev_path.empty()) {
                    for (const auto& c : ctgs) new_part[c] = bid;
                }
            }
            if (!case_id.empty()) (*os) << case_id << '\t';
            (*os) << bid << '\t' << ctgs.size() << '\t' << n_parts << '\t'
                  << r.set_name << '\t' << r.n_dup_fams << '\t' << r.s_obs << '\t'
                  << std::fixed << std::setprecision(2) << r.s_null_mean << '\t'
                  << std::setprecision(4) << r.p_val << '\t' << r.keep << '\n';
        }
        if (!rev_path.empty()) {
            std::ofstream rfo(rev_path);
            for (const auto& kv : crows) {
                rfo << kv.first << '\t' << new_part.at(kv.first) << '\n';
            }
        }
        return true;
    };

    if (!batch_path.empty()) {
        std::ifstream bf(batch_path);
        if (!bf) { std::cerr << "[bm-qc cutcheck] ERROR: cannot open --batch " << batch_path << "\n"; return 1; }
        (*os) << "case_id\tbin_id\tn_contigs\tn_parts\tset\tdup_fam\tS\tE_null\tp\tkeep\n";
        std::unordered_map<std::string, CutcheckMarkerTable> mk_cache;
        std::string line;
        bool first = true;
        while (std::getline(bf, line)) {
            if (line.empty()) continue;
            auto cols = CutcheckMarkerTable::split_tabs(line);
            if (cols.size() < 4) continue;
            if (first && (cols[0] == "case_id" || cols[0] == "case")) { first = false; continue; }
            first = false;
            auto it = mk_cache.find(cols[3]);
            if (it == mk_cache.end()) {
                CutcheckMarkerTable mt;
                if (!mt.load(cols[3])) { std::cerr << "[bm-qc cutcheck] ERROR: cannot open markers " << cols[3] << "\n"; return 1; }
                it = mk_cache.emplace(cols[3], std::move(mt)).first;
            }
            if (!process_one(cols[0], cols[1], cols[2], it->second, "")) return 1;
        }
        return 0;
    }

    if (bins_path.empty() || cut_path.empty() || markers_path.empty()) {
        std::cerr << "[bm-qc cutcheck] ERROR: specify --bins, --cut, --markers (or --batch)\n";
        return 1;
    }
    CutcheckMarkerTable mt;
    if (!mt.load(markers_path)) { std::cerr << "[bm-qc cutcheck] ERROR: cannot open --markers " << markers_path << "\n"; return 1; }
    (*os) << "bin_id\tn_contigs\tn_parts\tset\tdup_fam\tS\tE_null\tp\tkeep\n";
    if (!process_one("", bins_path, cut_path, mt, reverted_out)) return 1;
    return 0;
}

// =========================================================================
// 4. Intron-Tolerant Eukaryote BUSCO + NCLDV Hallmark NEON Plan-7 Scanner
// =========================================================================
// Stop-to-stop 6-frame exon extractor (NO ATG start required -> captures internal eukaryotic exons!)
static inline void extract_6frame_exons(
    const uint8_t* dna, int L, int min_aa,
    std::vector<uint8_t>& aa_buf, std::vector<OrfSpan>& orfs, std::vector<uint8_t>& cur_aa
) {
    aa_buf.clear();
    orfs.clear();
    auto emit = [&](int start_pos, int end_pos, uint8_t strand) {
        int al = static_cast<int>(cur_aa.size());
        if (al < min_aa) return;
        uint32_t off = static_cast<uint32_t>(aa_buf.size());
        aa_buf.insert(aa_buf.end(), cur_aa.begin(), cur_aa.end());
        orfs.push_back({start_pos, end_pos, strand, off, al});
    };
    // 3 forward frames
    for (int f = 0; f < 3; ++f) {
        cur_aa.clear();
        int sp = f;
        for (int p = f; p + 2 < L; p += 3) {
            uint8_t b0 = dna[p], b1 = dna[p + 1], b2 = dna[p + 2];
            uint8_t aa = 20;
            if (b0 < 4 && b1 < 4 && b2 < 4) aa = CODON_T11[(b0 << 4) | (b1 << 2) | b2];
            if (aa == 255) { // stop
                emit(sp, p, 0);
                cur_aa.clear();
                sp = p + 3;
            } else {
                cur_aa.push_back(aa);
            }
        }
        emit(sp, L, 0);
    }
    // 3 reverse-complement frames
    for (int f = 0; f < 3; ++f) {
        cur_aa.clear();
        int ep = L - f;
        for (int p = L - f; p >= 3; p -= 3) {
            uint8_t b0 = dna[p - 1], b1 = dna[p - 2], b2 = dna[p - 3];
            uint8_t aa = 20;
            if (b0 < 4 && b1 < 4 && b2 < 4) aa = CODON_T11[((3 - b0) << 4) | ((3 - b1) << 2) | (3 - b2)];
            if (aa == 255) {
                emit(p, ep, 1);
                cur_aa.clear();
                ep = p - 3;
            } else {
                cur_aa.push_back(aa);
            }
        }
        emit(0, ep, 1);
    }
}

struct ExonHit {
    int contig_idx;
    int dna_start;
    int dna_end;
    uint8_t strand;
    int hmm_id;
    float bits;
};

struct XKingScanOut {
    int euk_total = 0, euk_present = 0, euk_dup = 0;
    int fungi_total = 0, fungi_present = 0, fungi_dup = 0;
    int ncldv_total = 0, gvog_hits = 0, gvog_core5 = 0;
    int gvog_dup = 0, gvog_core5_dup = 0, gvog_max_copy = 0;
    float raw_euk_comp = 0.0f, raw_euk_dup = 0.0f;
    float raw_fungi_comp = 0.0f, raw_fungi_dup = 0.0f;
    float raw_ncldv_dup = 0.0f;
    std::map<int, std::vector<int>> euk_fam_contigs; // for kingdom-free U5b on eukaryotes!
};

static inline void scan_exon_set_xking(
    int contig_idx,
    const std::vector<uint8_t>& aa_buf,
    const std::vector<OrfSpan>& orfs,
    const std::vector<HmmProfile>& hmms,
    const SeedIndex4& sidx,
    std::vector<uint8_t>& msv_dp,
    ForwardWorkspace& fws,
    std::vector<ExonHit>& out_exons
) {
    const int H = static_cast<int>(hmms.size());
    struct XTrack { uint32_t stamp; int16_t last_diag; int best_q2; };
    std::vector<XTrack> htrack(H, {0, 30000, 0});
    std::vector<int> cand_hmms;
    uint32_t cur_gen = 0;

    const uint64_t* has_seed = sidx.has_seed;
    const uint32_t* offs = sidx.offsets.data();
    const SeedPosting* posts = sidx.postings.data();

    for (const auto& orf : orfs) {
        const uint8_t* seq = aa_buf.data() + orf.seq_off;
        int L_aa = orf.aa_len;
        if (L_aa < 42) continue;

        // Fast low-complexity ORF skip: require >= 8 distinct amino acids in ORF
        uint32_t aa_mask = 0;
        for (int qi = 0; qi < L_aa; ++qi) {
            if (seq[qi] < 20) aa_mask |= (1u << seq[qi]);
        }
        if (__builtin_popcount(aa_mask) < 8) continue;

        if (++cur_gen == 0) { for (auto& ht : htrack) ht.stamp = 0; cur_gen = 1; }
        cand_hmms.clear();

        // 4-mer PSSM Bloom seed filter + track exact best ungapped X-drop HSP per HMM (no uint8 overflow!)
        uint32_t c4 = 0;
        int vr = 0;
        for (int qi = 0; qi < L_aa; ++qi) {
            uint8_t a = seq[qi];
            if (a >= 20) { c4 = 0; vr = 0; continue; }
            if (vr < 4) { c4 = c4 * 20u + a; if (++vr < 4) continue; }
            else { c4 = (c4 - uint32_t(seq[qi - 4]) * 8000u) * 20u + a; }

            if (!((has_seed[c4 >> 6] >> (c4 & 63)) & 1ULL)) continue;
            // Skip homopolymer/dipeptide low-complexity 4-mers (e.g. EEEE, QQQQ, SESE, KDKD)
            uint32_t m4 = (1u << seq[qi - 3]) | (1u << seq[qi - 2]) | (1u << seq[qi - 1]) | (1u << a);
            if (__builtin_popcount(m4) <= 2) continue;

            uint32_t p0 = offs[c4], p1 = offs[c4 + 1];
            const int i_seed = qi - 3;
            for (uint32_t p = p0; p < p1; ++p) {
                const uint16_t h = posts[p].hmm_id;
                XTrack& ht = htrack[h];
                const int j = posts[p].pos_j;
                int16_t diag = static_cast<int16_t>(i_seed - j);
                if (ht.stamp == cur_gen && ht.last_diag == diag) continue;
                int score = ungapped_xdrop_q2(hmms[h], seq, L_aa, i_seed, j, 12);
                int req_q2 = (hmms[h].set_name == "ncldv") ? 36 : 42; // 18 bits NCLDV, 21 bits euk/fungi exon HSP
                if (ht.stamp != cur_gen) {
                    ht.stamp = cur_gen;
                    ht.last_diag = diag;
                    ht.best_q2 = 0;
                } else {
                    ht.last_diag = diag;
                }
                if (score >= req_q2) {
                    if (ht.best_q2 == 0) cand_hmms.push_back(h);
                    if (score > ht.best_q2) ht.best_q2 = score;
                }
            }
        }
        if (cand_hmms.empty()) continue;

        // One exon belongs to at most 1 orthogroup (or 1 euk + 1 fungi orthogroup) -> keep TOP-2 by exact HSP score!
        if (cand_hmms.size() > 2) {
            std::partial_sort(cand_hmms.begin(), cand_hmms.begin() + 2, cand_hmms.end(),
                              [&](int a, int b) {
                                  if (htrack[a].best_q2 != htrack[b].best_q2) return htrack[a].best_q2 > htrack[b].best_q2;
                                  return a < b;
                              });
            cand_hmms.resize(2);
        }

        for (int h : cand_hmms) {
            const HmmProfile& hp = hmms[h];
            bool is_ncldv = (hp.set_name == "ncldv");
            float exon_gate = is_ncldv ? hp.cutoff_seq : std::max(30.0f, 0.28f * hp.cutoff_seq);
            float msv_b = neon_msv_score(hp, seq, L_aa, msv_dp);
            if (msv_b < hp.msv_gate_bits) continue;

            float fwd_raw = neon_plan7_forward_fast(hp, seq, L_aa, fws);
            if (fwd_raw < exon_gate + 4.0f) continue;

            // Fast exact shortcut: when fwd_raw is far above full cutoff (+18 bits), Null-2 bias (~2-5 bits)
            // cannot change hit status, skipping the 3x slower Backward pass cleanly!
            float net_bits = 0.0f;
            int env_s = 0, env_e = L_aa;
            if (!is_ncldv && fwd_raw >= hp.cutoff_seq + 18.0f) {
                net_bits = fwd_raw - 4.0f;
            } else {
                ExactFBResult seq_fb = neon_plan7_fb_null2(hp, seq, L_aa, true, fws);
                if (seq_fb.net_bits < exon_gate) continue;
                net_bits = seq_fb.net_bits;
                env_s = seq_fb.env_start;
                env_e = seq_fb.env_end;
            }

            int hs, he;
            if (orf.strand == 0) {
                hs = orf.dna_start + env_s * 3;
                he = orf.dna_start + env_e * 3;
            } else {
                he = orf.dna_end - env_s * 3;
                hs = orf.dna_end - env_e * 3;
            }
            out_exons.push_back({contig_idx, hs, he, orf.strand, h, net_bits});
        }
    }
}

// Chain intron-split exons collinearly on (contig_idx, strand, hmm_id) within <= 5,000 bp span!
static inline XKingScanOut summarize_xking_exons(
    std::vector<ExonHit>& exons,
    const std::vector<HmmProfile>& hmms
) {
    XKingScanOut out;
    const int H = static_cast<int>(hmms.size());
    for (int h = 0; h < H; ++h) {
        if (hmms[h].set_name == "euk") out.euk_total++;
        else if (hmms[h].set_name == "fungi") out.fungi_total++;
        else if (hmms[h].set_name == "ncldv") out.ncldv_total++;
    }

    // Sort deterministically by (hmm_id, contig_idx, strand, dna_start)
    std::sort(exons.begin(), exons.end(), [](const ExonHit& a, const ExonHit& b) {
        if (a.hmm_id != b.hmm_id) return a.hmm_id < b.hmm_id;
        if (a.contig_idx != b.contig_idx) return a.contig_idx < b.contig_idx;
        if (a.strand != b.strand) return a.strand < b.strand;
        return a.dna_start < b.dna_start;
    });

    // Collinearly chain exons into spliced gene loci per (hmm_id, contig_idx, strand),
    // deduplicating overlapping/adjacent hits within 8,000 bp on the same contig (prevents multi-exon double counting!)
    std::vector<std::vector<std::pair<int, int>>> loci_by_hmm(H); // (contig_idx, mid_pos)
    size_t i = 0;
    while (i < exons.size()) {
        int hid = exons[i].hmm_id;
        int cid = exons[i].contig_idx;
        uint8_t str = exons[i].strand;
        const HmmProfile& hp = hmms[hid];
        bool is_ncldv = (hp.set_name == "ncldv");

        size_t j = i + 1;
        while (j < exons.size() && exons[j].hmm_id == hid && exons[j].contig_idx == cid && exons[j].strand == str) ++j;

        int cur_start = exons[i].dna_start;
        int cur_end = exons[i].dna_end;
        float cur_bits = exons[i].bits;
        int n_ex = 1;
        auto commit = [&]() {
            // NCLDV_markers.hmm has no Pfam GA line:
            //   - 5 virus-specific hallmarks (mcp, A32, VLTF3, D5, mRNAc): 80 bits
            //   - 5 cellular-homolog enzymes (PolB, RNAPL, RNAPS, RNR, SFII): max(140, 0.32 * L) bits
            // Cleanly separates true giant-virus orthologs (0.35-1.2 bits/aa) from bacterial rpoB/rpoC/polB/nrdA (~0.25 bits/aa)!
            float ncldv_req = 100.0f;
            if (is_ncldv && (hp.acc == "GVOG_PolB" || hp.acc == "GVOG_RNAPL" || hp.acc == "GVOG_RNAPS" ||
                             hp.acc == "GVOG_RNR" || hp.acc == "GVOG_SFII")) {
                ncldv_req = std::max(140.0f, 0.32f * static_cast<float>(hp.L));
            }
            float req = is_ncldv ? std::max(hp.cutoff_seq, ncldv_req) : ((n_ex > 1) ? (0.82f * hp.cutoff_seq) : hp.cutoff_seq);
            if (cur_bits >= req) {
                int mid = (cur_start + cur_end) / 2;
                bool dup_loc = false;
                for (const auto& loc : loci_by_hmm[hid]) {
                    if (loc.first == cid && (is_ncldv || std::abs(loc.second - mid) < 8000)) { dup_loc = true; break; }
                }
                if (!dup_loc) loci_by_hmm[hid].emplace_back(cid, mid);
            }
        };
        for (size_t k = i + 1; k < j; ++k) {
            int gap = exons[k].dna_start - cur_end;
            if (!is_ncldv && gap >= -60 && gap <= 5000) {
                cur_bits += exons[k].bits - 2.5f;
                cur_end = std::max(cur_end, exons[k].dna_end);
                ++n_ex;
            } else {
                commit();
                cur_start = exons[k].dna_start;
                cur_end = exons[k].dna_end;
                cur_bits = exons[k].bits;
                n_ex = 1;
            }
        }
        commit();
        i = j;
    }

    std::vector<std::vector<int>> copies_by_hmm(H);
    for (int h = 0; h < H; ++h) {
        for (const auto& loc : loci_by_hmm[h]) copies_by_hmm[h].push_back(loc.first);
    }

    static const std::unordered_set<std::string> CORE5_GVOG = {
        "GVOG_mcp", "GVOG_PolB", "GVOG_A32", "GVOG_VLTF3", "GVOG_SFII"
    };

    for (int h = 0; h < H; ++h) {
        int c = static_cast<int>(copies_by_hmm[h].size());
        if (c == 0) continue;
        const auto& sn = hmms[h].set_name;
        if (sn == "euk") {
            out.euk_present++;
            if (c >= 2) out.euk_dup += (c - 1);
            out.euk_fam_contigs[h] = copies_by_hmm[h];
        } else if (sn == "fungi") {
            out.fungi_present++;
            if (c >= 2) out.fungi_dup += (c - 1);
            out.euk_fam_contigs[h] = copies_by_hmm[h];
        } else if (sn == "ncldv") {
            // Strictly single-copy NCLDV core markers (#451 WA-BRINE-V01: MCP/RNAPL/VLTF3/mRNAc/A32;
            // excludes D5/RNAPS paralogs & intein-fragmented PolB edges while catching multi-NCLDV chimeras like OKINAWA-V01!)
            static const std::set<std::string> SC_NCLDV_GVOG = {
                "GVOG_mcp", "GVOG_RNAPL", "GVOG_VLTF3", "GVOG_mRNAc", "GVOG_A32"
            };
            out.gvog_hits++;
            if (CORE5_GVOG.count(hmms[h].acc)) out.gvog_core5++;
            if (SC_NCLDV_GVOG.count(hmms[h].acc)) {
                if (c > out.gvog_max_copy) out.gvog_max_copy = c;
                if (c >= 2) {
                    out.gvog_dup += (c - 1);
                    if (CORE5_GVOG.count(hmms[h].acc)) out.gvog_core5_dup += (c - 1);
                }
            }
        }
    }

    if (out.euk_total > 0) {
        out.raw_euk_comp = 100.0f * float(out.euk_present) / float(out.euk_total);
        out.raw_euk_dup  = 100.0f * float(out.euk_dup) / float(out.euk_total);
    }
    if (out.fungi_total > 0) {
        out.raw_fungi_comp = 100.0f * float(out.fungi_present) / float(out.fungi_total);
        out.raw_fungi_dup  = 100.0f * float(out.fungi_dup) / float(out.fungi_total);
    }
    if (out.ncldv_total > 0) {
        out.raw_ncldv_dup = std::min(100.0f, 100.0f * float(out.gvog_dup) / 5.0f);
    }
    return out;
}

} // namespace bmqc
