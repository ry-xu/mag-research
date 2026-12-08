#pragma once
// ko_sketch.hpp — Zero-DIAMOND Native mmap KEGG/KO Exact 9-mer Signature Engine for BetterCheck-CPU.
// Scans translated ORFs against `ko_sketch.bin` (2,048 informative CheckM2 KOs + 64 KEGG Modules/Pathways)
// in < 0.3 ms per genome using a 4 MB L2/L3-resident 2-hash Bloom filter + power-of-2 uint64_t hash table.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <sstream>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace bettercheck {

static constexpr uint64_t KO_POW20_8 = 25600000000ULL; // 20^8

static inline uint64_t ko_splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

struct KeggGroupDef {
    std::string name;
    int orig_len = 1;
    std::vector<uint16_t> kos;
};

struct KoSketchSummary {
    int unique_kos = 0;
    int total_ko_hits = 0;
    int dup_kos = 0;        // count == 2
    int multi_kos = 0;      // count >= 3
    float ko_dup_excess_ratio = 0.0f;
    float group_comp[64]{};   // presence/absence completeness of top 64 CheckM2 KEGG modules/pathways
    float group_excess[64]{}; // (raw_sum - present_sum) / group_len -> direct CheckM2 module contamination signal!
};

class KoSketchDB {
public:
    uint32_t n_kos = 0;
    uint32_t subsample_mask = 3;
    uint64_t bloom_bits = 0;
    uint64_t bloom_mask = 0;
    uint64_t rt_cap = 0;
    uint64_t rt_mask = 0;
    uint64_t n_entries = 0;

    const uint64_t* bloom_ptr = nullptr;
    const uint64_t* slots_ptr = nullptr;
    std::vector<KeggGroupDef> groups;
    bool loaded = false;

private:
    void* mmap_base_ = nullptr;
    size_t mmap_len_ = 0;
    int fd_ = -1;

public:
    KoSketchDB() = default;
    ~KoSketchDB() { close_db(); }
    KoSketchDB(const KoSketchDB&) = delete;
    KoSketchDB& operator=(const KoSketchDB&) = delete;

    void close_db() {
        if (mmap_base_ && mmap_base_ != MAP_FAILED) {
            munmap(mmap_base_, mmap_len_);
            mmap_base_ = nullptr;
        }
        if (fd_ >= 0) {
            ::close(fd_);
            fd_ = -1;
        }
        loaded = false;
    }

    bool load(const std::string& bin_path, const std::string& groups_tsv_path) {
        close_db();
        fd_ = ::open(bin_path.c_str(), O_RDONLY);
        if (fd_ < 0) return false;
        struct stat st{};
        if (fstat(fd_, &st) != 0 || st.st_size < 40) {
            close_db();
            return false;
        }
        mmap_len_ = static_cast<size_t>(st.st_size);
        mmap_base_ = mmap(nullptr, mmap_len_, PROT_READ, MAP_SHARED, fd_, 0);
        if (mmap_base_ == MAP_FAILED) {
            mmap_base_ = nullptr;
            close_db();
            return false;
        }
        const auto* p = static_cast<const uint8_t*>(mmap_base_);
        if (std::memcmp(p, "BCKOSK01", 8) != 0) {
            close_db();
            return false;
        }
        std::memcpy(&n_kos, p + 8, 4);
        std::memcpy(&subsample_mask, p + 12, 4);
        std::memcpy(&bloom_bits, p + 16, 8);
        std::memcpy(&rt_cap, p + 24, 8);
        std::memcpy(&n_entries, p + 32, 8);
        bloom_mask = bloom_bits - 1ULL;
        rt_mask = rt_cap - 1ULL;

        size_t bloom_bytes = (bloom_bits >> 6) * sizeof(uint64_t);
        size_t slots_bytes = rt_cap * sizeof(uint64_t);
        if (40 + bloom_bytes + slots_bytes > mmap_len_) {
            close_db();
            return false;
        }
        bloom_ptr = reinterpret_cast<const uint64_t*>(p + 40);
        slots_ptr = reinterpret_cast<const uint64_t*>(p + 40 + bloom_bytes);

        // Load 64 KEGG module/pathway definitions
        groups.clear();
        std::ifstream gf(groups_tsv_path);
        if (gf) {
            std::string line;
            while (std::getline(gf, line)) {
                if (line.empty()) continue;
                std::istringstream iss(line);
                int gi = 0, glen = 0;
                std::string gname, members_csv;
                if (std::getline(iss >> gi, gname, '\t')) {
                    // Wait: iss >> gi leaves tab before gname, trim leading tab
                    if (!gname.empty() && gname[0] == '\t') gname.erase(0, 1);
                    if (iss >> glen >> members_csv) {
                        KeggGroupDef gd;
                        gd.name = gname;
                        gd.orig_len = std::max(1, glen);
                        std::stringstream mss(members_csv);
                        std::string tok;
                        while (std::getline(mss, tok, ',')) {
                            if (!tok.empty()) {
                                int kid = std::stoi(tok);
                                if (kid >= 0 && kid < (int)n_kos) {
                                    gd.kos.push_back(static_cast<uint16_t>(kid));
                                }
                            }
                        }
                        if ((int)groups.size() < 64) groups.push_back(std::move(gd));
                    }
                }
            }
        }
        loaded = true;
        return true;
    }

    // Scan one translated ORF (`aa` values in 0..19 for A..Y, >=20 for X/stop, identically matching FastSCG encoding!)
    // Returns assigned KO id (0..n_kos-1), or -1 if no confident KO hit.
    inline int scan_orf_aa(const uint8_t* aa, int len, std::vector<uint16_t>& scratch_hits) const {
        if (!loaded || len < 40) return -1;
        scratch_hits.clear();
        uint64_t kmer = 0;
        int run_len = 0;

        for (int i = 0; i < len; ++i) {
            uint8_t c = aa[i];
            if (c >= 20) {
                kmer = 0;
                run_len = 0;
                continue;
            }
            if (run_len < 9) {
                kmer = kmer * 20ULL + static_cast<uint64_t>(c);
                ++run_len;
                if (run_len < 9) continue;
            } else {
                kmer = (kmer % KO_POW20_8) * 20ULL + static_cast<uint64_t>(c);
            }

            uint64_t h1 = ko_splitmix64(kmer);
            if ((h1 & subsample_mask) != 0ULL) continue;

            uint64_t b1 = h1 & bloom_mask;
            if (((bloom_ptr[b1 >> 6] >> (b1 & 63)) & 1ULL) == 0ULL) continue;
            uint64_t h2 = ko_splitmix64(h1);
            uint64_t b2 = h2 & bloom_mask;
            if (((bloom_ptr[b2 >> 6] >> (b2 & 63)) & 1ULL) == 0ULL) continue;

            uint64_t target_hi = (kmer + 1ULL);
            uint64_t pos = (h1 >> 2) & rt_mask;
            while (true) {
                uint64_t sl = slots_ptr[pos];
                if (sl == 0ULL) break;
                if ((sl >> 16) == target_hi) {
                    scratch_hits.push_back(static_cast<uint16_t>(sl & 0xFFFFULL));
                    break;
                }
                pos = (pos + 1ULL) & rt_mask;
            }
        }

        if (scratch_hits.size() < 2) return -1;
        std::sort(scratch_hits.begin(), scratch_hits.end());
        int best_ko = -1;
        int best_cnt = 0;
        int second_cnt = 0;
        size_t i = 0;
        while (i < scratch_hits.size()) {
            size_t j = i + 1;
            while (j < scratch_hits.size() && scratch_hits[j] == scratch_hits[i]) ++j;
            int cnt = static_cast<int>(j - i);
            if (cnt > best_cnt) {
                second_cnt = best_cnt;
                best_cnt = cnt;
                best_ko = scratch_hits[i];
            } else if (cnt > second_cnt) {
                second_cnt = cnt;
            }
            i = j;
        }
        // Require >= 2 distinct sampled 9-mer hits (= ~8+ aa exact conserved span) and clear majority
        if (best_cnt >= 2 && best_cnt >= second_cnt * 2) {
            return best_ko;
        }
        return -1;
    }

    KoSketchSummary summarize_counts(const std::vector<uint16_t>& ko_counts) const {
        KoSketchSummary s{};
        if (!loaded) return s;
        for (uint32_t k = 0; k < n_kos && k < ko_counts.size(); ++k) {
            uint16_t c = ko_counts[k];
            if (c > 0) {
                s.unique_kos++;
                s.total_ko_hits += c;
                if (c == 2) s.dup_kos++;
                else if (c >= 3) s.multi_kos++;
            }
        }
        if (s.unique_kos > 0) {
            s.ko_dup_excess_ratio = float(s.total_ko_hits - s.unique_kos) / float(s.unique_kos);
        }
        const int ng = std::min<int>(64, static_cast<int>(groups.size()));
        for (int g = 0; g < ng; ++g) {
            const auto& gd = groups[g];
            int pres = 0;
            int raw_sum = 0;
            for (uint16_t kid : gd.kos) {
                if (kid < ko_counts.size()) {
                    uint16_t c = ko_counts[kid];
                    if (c > 0) {
                        pres += 1;
                        raw_sum += c;
                    }
                }
            }
            float denom = static_cast<float>(std::max(1, gd.orig_len));
            s.group_comp[g] = static_cast<float>(pres) / denom;
            s.group_excess[g] = static_cast<float>(raw_sum - pres) / denom;
        }
        return s;
    }
};

} // namespace bettercheck
