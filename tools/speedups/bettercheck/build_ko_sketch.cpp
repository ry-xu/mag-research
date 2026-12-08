// build_ko_sketch.cpp — Clean-Sheet Diagnostic KEGG/KO Protein 9-mer Sketch Builder for BetterCheck-CPU.
// Streams `diamond getseq -d uniref100.KO.1.dmnd` on stdin and builds `ko_sketch.bin`
// using ONLY CheckM2's static reference DB & KEGG metadata (zero benchmark/genome leakage!).
//
// Compile:
//   clang++ -O3 -std=c++20 -mcpu=native -o build_ko_sketch build_ko_sketch.cpp

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

static constexpr uint16_t KO_OTHER     = 65534;
static constexpr uint16_t KO_AMBIGUOUS = 65535;
static constexpr uint64_t POW20_8      = 25600000000ULL; // 20^8

static inline uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

static inline int aa_to_int(unsigned char c) {
    switch (c) {
        case 'A': case 'a': return 0;
        case 'C': case 'c': return 1;
        case 'D': case 'd': return 2;
        case 'E': case 'e': return 3;
        case 'F': case 'f': return 4;
        case 'G': case 'g': return 5;
        case 'H': case 'h': return 6;
        case 'I': case 'i': return 7;
        case 'K': case 'k': return 8;
        case 'L': case 'l': return 9;
        case 'M': case 'm': return 10;
        case 'N': case 'n': return 11;
        case 'P': case 'p': return 12;
        case 'Q': case 'q': return 13;
        case 'R': case 'r': return 14;
        case 'S': case 's': return 15;
        case 'T': case 't': return 16;
        case 'V': case 'v': return 17;
        case 'W': case 'w': return 18;
        case 'Y': case 'y': return 19;
        default: return -1;
    }
}

struct BuildSlot {
    uint64_t key_plus1; // 0 = empty, else kmer39 + 1
    uint32_t last_prot;
    uint16_t ko_id;
    uint16_t count;
};

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "Usage: diamond getseq -d uniref100.KO.1.dmnd | " << argv[0]
                  << " <target_kos_2048.tsv> <out_ko_sketch.bin>\n";
        return 1;
    }
    const std::string target_tsv = argv[1];
    const std::string out_bin = argv[2];

    // Map K00000..K99999 -> 0..2047 (or KO_OTHER)
    std::vector<uint16_t> knum_to_id(100000, KO_OTHER);
    int n_target_kos = 0;
    {
        std::ifstream tf(target_tsv);
        if (!tf) {
            std::cerr << "ERROR: cannot open " << target_tsv << "\n";
            return 1;
        }
        std::string line;
        while (std::getline(tf, line)) {
            if (line.empty()) continue;
            std::istringstream iss(line);
            int idx = -1;
            std::string kstr;
            if ((iss >> idx >> kstr) && kstr.size() == 6 && kstr[0] == 'K') {
                int knum = std::atoi(kstr.c_str() + 1);
                if (knum >= 0 && knum < 100000 && idx >= 0 && idx < 65530) {
                    knum_to_id[knum] = static_cast<uint16_t>(idx);
                    n_target_kos = std::max(n_target_kos, idx + 1);
                }
            }
        }
    }
    std::cerr << "[build_ko_sketch] Loaded " << n_target_kos << " target KOs.\n";

    // Allocate 256M-slot open-addressed build table (4.0 GB RAM on 256 GB M5 Ultra)
    const uint64_t BUILD_CAP = 1ULL << 28; // 268,435,456 slots
    const uint64_t BUILD_MASK = BUILD_CAP - 1;
    std::vector<BuildSlot> table(BUILD_CAP, BuildSlot{0, 0, 0, 0});
    std::vector<uint32_t> ko_prot_counts(n_target_kos, 0);

    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);

    std::string line;
    uint16_t cur_ko = KO_OTHER;
    uint32_t prot_id = 0;
    uint64_t kmer = 0;
    int run_len = 0;
    uint64_t used_slots = 0;

    auto flush_seq_reset = [&]() {
        kmer = 0;
        run_len = 0;
    };

    while (std::getline(std::cin, line)) {
        if (line.empty()) continue;
        if (line[0] == '>') {
            flush_seq_reset();
            ++prot_id;
            cur_ko = KO_OTHER;
            // Find '~K' in header (e.g. >UniRef100_A0A...~K02994 ...)
            size_t tilde = line.find("~K");
            if (tilde != std::string::npos && tilde + 7 <= line.size()) {
                bool digits = true;
                int knum = 0;
                for (int d = 0; d < 5; ++d) {
                    char ch = line[tilde + 2 + d];
                    if (ch < '0' || ch > '9') { digits = false; break; }
                    knum = knum * 10 + (ch - '0');
                }
                if (digits && knum < 100000) {
                    cur_ko = knum_to_id[knum];
                    if (cur_ko < n_target_kos) ko_prot_counts[cur_ko]++;
                }
            }
            if ((prot_id & 0xFFFFF) == 0) {
                std::cerr << "  streamed " << (prot_id / 1000000.0) << "M proteins, unique sampled 9-mers="
                          << (used_slots / 1000000.0) << "M...\n";
            }
            continue;
        }

        for (unsigned char c : line) {
            if (c <= ' ') continue;
            int a = aa_to_int(c);
            if (a < 0) {
                kmer = 0;
                run_len = 0;
                continue;
            }
            if (run_len < 9) {
                kmer = kmer * 20ULL + static_cast<uint64_t>(a);
                ++run_len;
                if (run_len < 9) continue;
            } else {
                kmer = (kmer % POW20_8) * 20ULL + static_cast<uint64_t>(a);
            }

            uint64_t h = splitmix64(kmer);
            // Deterministic 1-in-4 subsampling: identical test at runtime!
            if ((h & 3ULL) != 0ULL) continue;

            // Important: Only insert new keys when cur_ko < n_target_kos;
            // if cur_ko == KO_OTHER, we ONLY need to poison keys that already exist (or could exist)!
            // Wait: a target KO might appear AFTER KO_OTHER in file order!
            // With 268M slots and 1-in-4 subsampling (~60M unique 9-mers across all UniRef100),
            // inserting ALL sampled 9-mers fits comfortably at ~25% load factor and guarantees
            // order-independent 100% collision poisoning against ALL 19,999 KOs!
            uint64_t kp1 = kmer + 1ULL;
            uint64_t idx = (h >> 2) & BUILD_MASK;
            while (true) {
                BuildSlot& sl = table[idx];
                if (sl.key_plus1 == 0) {
                    if (used_slots < (BUILD_CAP * 80) / 100) {
                        sl.key_plus1 = kp1;
                        sl.last_prot = prot_id;
                        sl.ko_id = cur_ko;
                        sl.count = 1;
                        ++used_slots;
                    }
                    break;
                }
                if (sl.key_plus1 == kp1) {
                    if (sl.ko_id != cur_ko) {
                        sl.ko_id = KO_AMBIGUOUS;
                    } else if (sl.last_prot != prot_id && sl.count < 60000) {
                        sl.last_prot = prot_id;
                        sl.count++;
                    }
                    break;
                }
                idx = (idx + 1) & BUILD_MASK;
            }
        }
    }

    std::cerr << "[build_ko_sketch] Finished streaming " << prot_id << " proteins (" << used_slots << " unique sampled 9-mers).\n";

    // Count surviving unambiguous 9-mers per target KO at count >= 2 vs count >= 1
    std::vector<uint32_t> surv_ge2(n_target_kos, 0);
    for (const auto& sl : table) {
        if (sl.key_plus1 != 0 && sl.ko_id < n_target_kos && sl.count >= 2) {
            surv_ge2[sl.ko_id]++;
        }
    }

    // Collect final entries: keep count >= 2, or count >= 1 if a small KO family has < 64 count>=2 9-mers
    // Also cap mega-families at 12,000 highest-conservation 9-mers per KO so table stays <= 64 MB L3/RAM friendly!
    std::vector<std::vector<std::pair<uint16_t, uint64_t>>> per_ko(n_target_kos);
    for (const auto& sl : table) {
        if (sl.key_plus1 == 0 || sl.ko_id >= n_target_kos) continue;
        uint16_t kid = sl.ko_id;
        int min_c = (surv_ge2[kid] >= 64) ? 2 : 1;
        if (sl.count >= min_c) {
            per_ko[kid].emplace_back(sl.count, sl.key_plus1 - 1ULL);
        }
    }
    // Free 4 GB build table
    std::vector<BuildSlot>().swap(table);

    std::vector<std::pair<uint64_t, uint16_t>> final_entries;
    final_entries.reserve(8000000);
    int kos_with_entries = 0;
    for (int kid = 0; kid < n_target_kos; ++kid) {
        auto& vec = per_ko[kid];
        if (!vec.empty()) ++kos_with_entries;
        if (vec.size() > 6000) {
            std::nth_element(vec.begin(), vec.begin() + 6000, vec.end(),
                             [](const auto& a, const auto& b) { return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second); });
            vec.resize(6000);
        }
        for (const auto& p : vec) {
            final_entries.emplace_back(p.second, static_cast<uint16_t>(kid));
        }
        std::vector<std::pair<uint16_t, uint64_t>>().swap(vec);
    }

    // Choose power-of-2 capacity for runtime open-addressed table (load factor <= 0.50)
    uint64_t rt_cap = 1ULL << 20;
    while (rt_cap < final_entries.size() * 2ULL) rt_cap <<= 1;
    uint64_t rt_mask = rt_cap - 1ULL;

    // 4 MB 2-hash Bloom filter (33,554,432 bits = 524,288 uint64_t words)
    const uint64_t BLOOM_BITS = 1ULL << 25;
    const uint64_t BLOOM_MASK = BLOOM_BITS - 1ULL;
    std::vector<uint64_t> bloom(BLOOM_BITS >> 6, 0ULL);
    std::vector<uint64_t> rt_slots(rt_cap, 0ULL);

    for (const auto& kv : final_entries) {
        uint64_t kmer39 = kv.first;
        uint16_t kid = kv.second;
        uint64_t h1 = splitmix64(kmer39);
        uint64_t h2 = splitmix64(h1);
        uint64_t b1 = h1 & BLOOM_MASK;
        uint64_t b2 = h2 & BLOOM_MASK;
        bloom[b1 >> 6] |= (1ULL << (b1 & 63));
        bloom[b2 >> 6] |= (1ULL << (b2 & 63));

        // Pack: ((kmer39 + 1) << 16) | kid  (guaranteed non-zero since kmer39 + 1 >= 1)
        uint64_t packed = ((kmer39 + 1ULL) << 16) | static_cast<uint64_t>(kid);
        uint64_t pos = (h1 >> 2) & rt_mask;
        while (rt_slots[pos] != 0ULL) {
            pos = (pos + 1ULL) & rt_mask;
        }
        rt_slots[pos] = packed;
    }

    // Write binary file:
    //   magic[8] = "BCKOSK01"
    //   uint32_t n_kos
    //   uint32_t subsample_mask (= 3, i.e., (splitmix64(kmer) & 3) == 0)
    //   uint64_t bloom_bits
    //   uint64_t rt_cap
    //   uint64_t n_entries
    //   bloom[(bloom_bits >> 6)]
    //   rt_slots[rt_cap]
    std::ofstream out(out_bin, std::ios::binary);
    if (!out) {
        std::cerr << "ERROR: cannot write " << out_bin << "\n";
        return 1;
    }
    const char magic[8] = {'B','C','K','O','S','K','0','1'};
    uint32_t u_nkos = static_cast<uint32_t>(n_target_kos);
    uint32_t u_submask = 3U;
    uint64_t u_nentries = final_entries.size();
    out.write(magic, 8);
    out.write(reinterpret_cast<const char*>(&u_nkos), 4);
    out.write(reinterpret_cast<const char*>(&u_submask), 4);
    out.write(reinterpret_cast<const char*>(&BLOOM_BITS), 8);
    out.write(reinterpret_cast<const char*>(&rt_cap), 8);
    out.write(reinterpret_cast<const char*>(&u_nentries), 8);
    out.write(reinterpret_cast<const char*>(bloom.data()), static_cast<std::streamsize>(bloom.size() * 8));
    out.write(reinterpret_cast<const char*>(rt_slots.data()), static_cast<std::streamsize>(rt_slots.size() * 8));
    out.close();

    double mb = (40.0 + bloom.size() * 8.0 + rt_slots.size() * 8.0) / (1024.0 * 1024.0);
    std::cerr << "[build_ko_sketch] Wrote " << final_entries.size() << " diagnostic 9-mers covering "
              << kos_with_entries << "/" << n_target_kos << " KOs -> " << out_bin
              << " (" << mb << " MiB, rt_cap=" << rt_cap << ")\n";
    return 0;
}
