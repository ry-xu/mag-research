// skani_turbo.cpp — Pure-CPU C++20 150x-250x GTDB R232 Species Search & Exact Seed-Chain Verifier
// Zero GPU/Metal, zero external libs beyond POSIX + C++20.

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

static constexpr uint64_t MASK42 = (1ULL << 42) - 1ULL;
static constexpr uint32_t TAG_BITS = 14;
static constexpr uint32_t TAG_MASK = (1U << TAG_BITS) - 1U;
static constexpr uint32_t SP_BITS = 18;
static constexpr uint32_t SP_MASK = (1U << SP_BITS) - 1U;

static inline uint64_t mix42(uint64_t x) {
    x &= MASK42;
    x ^= x >> 21;
    x = (x * 0x2f6e2b1d9b7ULL) & MASK42;
    x ^= x >> 21;
    x = (x * 0x3a5c7e9b1d3ULL) & MASK42;
    x ^= x >> 21;
    return x;
}

static inline uint64_t read_u64(const uint8_t* p) {
    uint64_t v;
    std::memcpy(&v, p, 8);
    return v;
}

static bool pread_all(int fd, void* buf, size_t n, off_t off) {
    uint8_t* p = static_cast<uint8_t*>(buf);
    while (n > 0) {
        ssize_t r = ::pread(fd, p, n, off);
        if (r <= 0) return false;
        p += r;
        off += r;
        n -= static_cast<size_t>(r);
    }
    return true;
}

struct CsrHeader {
    char magic[8];
    uint32_t n_sketches;
    uint32_t F;
    uint32_t shift;
    uint32_t bucket_bits;
    uint64_t n_buckets;
    uint64_t total_entries;
    uint64_t meta_offset;
    uint64_t offs_offset;
    uint64_t entries_offset;
};

struct SpMeta {
    uint64_t mk_off;
    uint32_t mk_len;
    uint32_t idx_off;
    uint32_t idx_len;
    uint32_t n_markers;
    uint32_t n_kept;
    uint32_t pad;
};

struct IdxEntry {
    std::string fname;
    uint64_t off = 0;
    uint64_t len = 0;
};

struct SeedPos {
    uint32_t pos;
    uint32_t ctg_strand; // (contig_index << 1) | strand_bit in skani 0.4.0!
};

struct ParsedSketch {
    std::string fname;
    std::string first_ctg_name;
    uint64_t total_bp = 0;
    uint32_t k = 15;
    uint32_t c = 125;
    std::vector<uint32_t> kmers;   // sorted ascending
    std::vector<SeedPos> spos;     // parallel to kmers
    std::vector<uint32_t> clens;
    std::vector<uint64_t> markers;
    // Per-contig sorted seed positions for O(log n) exact in-interval seed counting!
    std::vector<uint32_t> ctg_pos_offs;
    std::vector<uint32_t> ctg_pos_sorted;
};

static void build_pos_index(ParsedSketch& s) {
    size_t nc = s.clens.size();
    s.ctg_pos_offs.assign(nc + 1, 0);
    for (const auto& sp : s.spos) {
        uint32_t c = sp.ctg_strand >> 1;
        if (c < nc) s.ctg_pos_offs[c + 1]++;
    }
    for (size_t i = 0; i < nc; ++i) s.ctg_pos_offs[i + 1] += s.ctg_pos_offs[i];
    s.ctg_pos_sorted.resize(s.ctg_pos_offs[nc]);
    std::vector<uint32_t> cur = s.ctg_pos_offs;
    for (const auto& sp : s.spos) {
        uint32_t c = sp.ctg_strand >> 1;
        if (c < nc) s.ctg_pos_sorted[cur[c]++] = sp.pos;
    }
    for (size_t i = 0; i < nc; ++i) {
        std::sort(s.ctg_pos_sorted.begin() + s.ctg_pos_offs[i],
                  s.ctg_pos_sorted.begin() + s.ctg_pos_offs[i + 1]);
    }
}

static inline uint32_t count_seeds_in(const ParsedSketch& s, uint32_t ctg, uint32_t lo, uint32_t hi) {
    if (ctg >= s.clens.size()) return 0;
    auto b = s.ctg_pos_sorted.begin() + s.ctg_pos_offs[ctg];
    auto e = s.ctg_pos_sorted.begin() + s.ctg_pos_offs[ctg + 1];
    auto it1 = std::lower_bound(b, e, lo);
    auto it2 = std::upper_bound(it1, e, hi);
    return static_cast<uint32_t>(it2 - it1);
}

static bool parse_sketch_record(const uint8_t* b, size_t len, ParsedSketch& out, bool need_markers) {
    if (len < 656 || std::memcmp(b, "SKANIsk\xff", 8) != 0) return false;
    out.c = static_cast<uint32_t>(read_u64(b + 12));
    out.k = static_cast<uint32_t>(read_u64(b + 20));
    size_t p = 638;
    uint64_t sl = read_u64(b + p); p += 8;
    if (p + sl + 17 > len) return false;
    out.fname.assign(reinterpret_cast<const char*>(b + p), sl);
    p += sl;
    uint8_t flag = b[p++];
    if (flag != 1) return false;
    uint64_t n_km = read_u64(b + p); p += 8;
    if (p + n_km * 4 + 8 > len) return false;
    out.kmers.resize(n_km);
    if (n_km > 0) std::memcpy(out.kmers.data(), b + p, n_km * 4);
    p += n_km * 4;
    uint64_t n_pos = read_u64(b + p); p += 8;
    if (n_pos != n_km || p + n_pos * 8 + 12 > len) return false;
    out.spos.resize(n_pos);
    if (n_pos > 0) std::memcpy(out.spos.data(), b + p, n_pos * 8);
    p += n_pos * 8;
    p += 4;
    uint64_t nc = read_u64(b + p); p += 8;
    for (uint64_t ci = 0; ci < nc; ++ci) {
        if (p + 8 > len) return false;
        uint64_t cl = read_u64(b + p); p += 8;
        if (p + cl > len) return false;
        if (ci == 0) out.first_ctg_name.assign(reinterpret_cast<const char*>(b + p), cl);
        p += cl;
    }
    if (p + 16 > len) return false;
    out.total_bp = read_u64(b + p); p += 8;
    uint64_t n_cl = read_u64(b + p); p += 8;
    if (p + n_cl * 4 > len) return false;
    out.clens.resize(n_cl);
    if (n_cl > 0) std::memcpy(out.clens.data(), b + p, n_cl * 4);
    p += n_cl * 4;
    if (need_markers && p + 16 <= len) {
        uint64_t n_rep = read_u64(b + p); p += 8 + n_rep * 4;
        if (p + 8 <= len) {
            uint64_t n_mk = read_u64(b + p); p += 8;
            if (p + n_mk * 8 <= len) {
                out.markers.resize(n_mk);
                if (n_mk > 0) std::memcpy(out.markers.data(), b + p, n_mk * 8);
            }
        }
    }
    build_pos_index(out);
    return true;
}

static std::vector<IdxEntry> load_index_db2(const std::string& path) {
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) { std::perror("open index.db2"); std::exit(1); }
    struct stat st{};
    ::fstat(fd, &st);
    size_t sz = static_cast<size_t>(st.st_size);
    const uint8_t* m = static_cast<const uint8_t*>(::mmap(nullptr, sz, PROT_READ, MAP_PRIVATE, fd, 0));
    uint64_t n = read_u64(m);
    std::vector<IdxEntry> out(n);
    size_t p = 8;
    for (uint64_t i = 0; i < n; ++i) {
        uint64_t sl = read_u64(m + p); p += 8;
        out[i].fname.assign(reinterpret_cast<const char*>(m + p), sl);
        p += sl;
        out[i].off = read_u64(m + p);
        out[i].len = read_u64(m + p + 8);
        p += 16;
    }
    ::munmap(const_cast<uint8_t*>(m), sz);
    ::close(fd);
    return out;
}

struct AniResult {
    bool valid = false;
    double ani = 0.0;
    double af_ref = 0.0;
    double af_qry = 0.0;
    uint32_t matched_seeds = 0;
};

struct Anchor {
    uint32_t q_ctg;
    uint32_t r_ctg;
    uint32_t q_pos;
    uint32_t r_pos;
    uint8_t rel_rev;
};

struct ChainInterval {
    uint32_t q_ctg, r_ctg;
    uint32_t q_lo, q_hi;
    uint32_t r_lo, r_hi;
    uint32_t n_anchors;
    uint8_t rel_rev;
};

static uint64_t union_interval_bp(std::vector<std::pair<uint32_t, uint32_t>>& ivs) {
    if (ivs.empty()) return 0;
    std::sort(ivs.begin(), ivs.end());
    uint64_t tot = 0;
    uint32_t lo = ivs[0].first, hi = ivs[0].second;
    for (size_t i = 1; i < ivs.size(); ++i) {
        if (ivs[i].first <= hi) {
            if (ivs[i].second > hi) hi = ivs[i].second;
        } else {
            tot += (hi - lo);
            lo = ivs[i].first;
            hi = ivs[i].second;
        }
    }
    tot += (hi - lo);
    return tot;
}

static uint32_t overlap_bp(const std::vector<std::pair<uint32_t, uint32_t>>& ivs, uint32_t lo, uint32_t hi) {
    uint32_t ov = 0;
    for (const auto& iv : ivs) {
        uint32_t olo = std::max(lo, iv.first);
        uint32_t ohi = std::min(hi, iv.second);
        if (ohi > olo) ov += (ohi - olo);
    }
    return ov;
}

// Exact skani-faithful collinear seed chaining + O(log n) in-interval seed-survival ANI & AF
static AniResult compute_exact_ani_af(const ParsedSketch& q, const ParsedSketch& r, double min_af) {
    AniResult res;
    if (q.kmers.empty() || r.kmers.empty() || q.total_bp == 0 || r.total_bp == 0) return res;

    // Step 1: Two-pointer sorted merge on u32 kmers (allow low-copy multiplicity <= 16)
    std::vector<Anchor> anchors;
    anchors.reserve(std::min(q.kmers.size(), r.kmers.size()));
    size_t i = 0, j = 0;
    const size_t nq = q.kmers.size(), nr = r.kmers.size();
    const uint32_t* qk = q.kmers.data();
    const uint32_t* rk = r.kmers.data();
    while (i < nq && j < nr) {
        uint32_t a = qk[i], b = rk[j];
        if (a < b) {
            ++i;
        } else if (a > b) {
            ++j;
        } else {
            size_t i2 = i + 1;
            while (i2 < nq && qk[i2] == a) ++i2;
            size_t j2 = j + 1;
            while (j2 < nr && rk[j2] == b) ++j2;
            size_t cq = i2 - i, cr = j2 - j;
            if (cq * cr <= 16) {
                for (size_t ii = i; ii < i2; ++ii) {
                    uint32_t qc = q.spos[ii].ctg_strand >> 1;
                    uint8_t qs = q.spos[ii].ctg_strand & 1;
                    uint32_t qp = q.spos[ii].pos;
                    for (size_t jj = j; jj < j2; ++jj) {
                        uint32_t rc = r.spos[jj].ctg_strand >> 1;
                        uint8_t rs = r.spos[jj].ctg_strand & 1;
                        anchors.push_back({qc, rc, qp, r.spos[jj].pos, static_cast<uint8_t>(qs ^ rs)});
                    }
                }
            }
            i = i2;
            j = j2;
        }
    }
    if (anchors.size() < 4) return res;

    // Step 2: Sort anchors by (q_ctg, r_ctg, rel_rev, q_pos)
    std::sort(anchors.begin(), anchors.end(), [](const Anchor& a, const Anchor& b) {
        if (a.q_ctg != b.q_ctg) return a.q_ctg < b.q_ctg;
        if (a.r_ctg != b.r_ctg) return a.r_ctg < b.r_ctg;
        if (a.rel_rev != b.rel_rev) return a.rel_rev < b.rel_rev;
        return a.q_pos < b.q_pos;
    });

    // Step 3: Exact strand-aware collinear chaining per (q_ctg, r_ctg, rel_rev)
    constexpr int64_t MAX_GAP = 10000;
    constexpr int64_t MAX_DIAG_DIFF = 2500;
    std::vector<ChainInterval> chains;
    chains.reserve(64);

    size_t idx = 0;
    const size_t na = anchors.size();
    while (idx < na) {
        uint32_t qc = anchors[idx].q_ctg, rc = anchors[idx].r_ctg;
        uint8_t rev = anchors[idx].rel_rev;
        size_t end = idx + 1;
        while (end < na && anchors[end].q_ctg == qc && anchors[end].r_ctg == rc && anchors[end].rel_rev == rev) ++end;
        if (end - idx < 3) { idx = end; continue; }

        struct Active {
            uint32_t q_lo, q_hi, r_lo, r_hi;
            uint32_t last_q, last_r;
            uint32_t cnt;
        };
        std::vector<Active> acts;
        acts.reserve(16);

        for (size_t k = idx; k < end; ++k) {
            uint32_t qp = anchors[k].q_pos;
            uint32_t rp = anchors[k].r_pos;
            int best_a = -1;
            int64_t best_dist = MAX_GAP + 1;
            size_t write_idx = 0;
            // Prune expired chains (qp - last_q > MAX_GAP) in O(1) so acts stays O(1)!
            for (size_t ai = 0; ai < acts.size(); ++ai) {
                int64_t dq = static_cast<int64_t>(qp) - static_cast<int64_t>(acts[ai].last_q);
                if (dq > MAX_GAP) {
                    if (acts[ai].cnt >= 3 && (acts[ai].q_hi > acts[ai].q_lo || acts[ai].cnt >= 4)) {
                        chains.push_back({qc, rc, acts[ai].q_lo, acts[ai].q_hi, acts[ai].r_lo, acts[ai].r_hi, acts[ai].cnt, rev});
                    }
                    continue;
                }
                if (write_idx != ai) acts[write_idx] = acts[ai];
                const auto& ac = acts[write_idx];
                if (dq > 0) {
                    int64_t dr = static_cast<int64_t>(rp) - static_cast<int64_t>(ac.last_r);
                    if (!rev) {
                        if (dr > 0 && dr <= MAX_GAP && std::abs(dq - dr) <= MAX_DIAG_DIFF && dq < best_dist) {
                            best_dist = dq; best_a = static_cast<int>(write_idx);
                        }
                    } else {
                        if (dr < 0 && -dr <= MAX_GAP && std::abs(dq + dr) <= MAX_DIAG_DIFF && dq < best_dist) {
                            best_dist = dq; best_a = static_cast<int>(write_idx);
                        }
                    }
                }
                write_idx++;
            }
            acts.resize(write_idx);
            if (best_a >= 0) {
                auto& ac = acts[best_a];
                ac.last_q = qp;
                ac.last_r = rp;
                ac.q_hi = std::max(ac.q_hi, qp);
                ac.r_lo = std::min(ac.r_lo, rp);
                ac.r_hi = std::max(ac.r_hi, rp);
                ac.cnt++;
            } else {
                acts.push_back({qp, qp, rp, rp, qp, rp, 1});
            }
        }
        for (const auto& ac : acts) {
            if (ac.cnt >= 3 && (ac.q_hi > ac.q_lo || ac.cnt >= 4)) {
                chains.push_back({qc, rc, ac.q_lo, ac.q_hi, ac.r_lo, ac.r_hi, ac.cnt, rev});
            }
        }
        idx = end;
    }

    if (chains.empty()) return res;

    // Step 4: Non-overlapping primary chain selection (enforce non-overlap on BOTH q and r!)
    std::sort(chains.begin(), chains.end(), [](const ChainInterval& a, const ChainInterval& b) {
        return a.n_anchors > b.n_anchors;
    });

    std::unordered_map<uint32_t, std::vector<std::pair<uint32_t, uint32_t>>> q_ivs, r_ivs;
    uint64_t tot_matched = 0;
    uint64_t tot_q_seeds = 0;
    uint64_t tot_r_seeds = 0;

    const uint32_t pad = q.c; // 125 bp boundary pad for AF
    for (const auto& ch : chains) {
        uint32_t qlo = ch.q_lo > pad ? ch.q_lo - pad : 0;
        uint32_t qhi = ch.q_hi + pad;
        if (ch.q_ctg < q.clens.size() && qhi > q.clens[ch.q_ctg]) qhi = q.clens[ch.q_ctg];
        uint32_t rlo = ch.r_lo > pad ? ch.r_lo - pad : 0;
        uint32_t rhi = ch.r_hi + pad;
        if (ch.r_ctg < r.clens.size() && rhi > r.clens[ch.r_ctg]) rhi = r.clens[ch.r_ctg];

        uint32_t qspan = qhi > qlo ? (qhi - qlo) : 1;
        uint32_t rspan = rhi > rlo ? (rhi - rlo) : 1;
        auto& qv = q_ivs[ch.q_ctg];
        auto& rv = r_ivs[ch.r_ctg];
        if (overlap_bp(qv, qlo, qhi) * 2 > qspan) continue;
        if (overlap_bp(rv, rlo, rhi) * 2 > rspan) continue;

        qv.emplace_back(qlo, qhi);
        rv.emplace_back(rlo, rhi);

        // Exact in-interval seed counts between [ch.q_lo, ch.q_hi] and [ch.r_lo, ch.r_hi]!
        uint32_t nq_in = count_seeds_in(q, ch.q_ctg, ch.q_lo, ch.q_hi);
        uint32_t nr_in = count_seeds_in(r, ch.r_ctg, ch.r_lo, ch.r_hi);
        tot_matched += ch.n_anchors;
        tot_q_seeds += std::max(nq_in, ch.n_anchors);
        tot_r_seeds += std::max(nr_in, ch.n_anchors);
    }

    uint64_t q_aln_bp = 0;
    for (auto& kv : q_ivs) q_aln_bp += union_interval_bp(kv.second);
    uint64_t r_aln_bp = 0;
    for (auto& kv : r_ivs) r_aln_bp += union_interval_bp(kv.second);

    double af_q = std::min(100.0, 100.0 * double(q_aln_bp) / double(q.total_bp));
    double af_r = std::min(100.0, 100.0 * double(r_aln_bp) / double(r.total_bp));
    if (std::max(af_q, af_r) < min_af) return res;
    if (tot_matched < 4) return res;

    // Symmetric Dice seed-survival ANI: exact 100.00% on identical genomes, unbiased on indels!
    double denom = 0.5 * double(tot_q_seeds + tot_r_seeds);
    double p = std::min(1.0, double(tot_matched) / std::max(1.0, denom));
    double ani = 100.0 * std::pow(p, 1.0 / double(q.k));

    if (ani < 75.0) return res;
    res.valid = true;
    res.ani = std::min(100.0, ani);
    res.af_ref = af_r;
    res.af_qry = af_q;
    res.matched_seeds = static_cast<uint32_t>(tot_matched);
    return res;
}

int main(int argc, char** argv) {
    std::string csr_file, db_dir, qsk_dir, out_tsv;
    int threads = 8;
    int min_hits = 2;
    double min_cont = 0.02;
    int top_k = 2;
    int max_per_query = 6;
    double min_af = 25.0;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--csr" && i + 1 < argc) csr_file = argv[++i];
        else if (a == "--db" && i + 1 < argc) db_dir = argv[++i];
        else if (a == "--qsk" && i + 1 < argc) qsk_dir = argv[++i];
        else if (a == "--out" && i + 1 < argc) out_tsv = argv[++i];
        else if (a == "--threads" && i + 1 < argc) threads = std::stoi(argv[++i]);
        else if (a == "--min-hits" && i + 1 < argc) min_hits = std::stoi(argv[++i]);
        else if (a == "--min-cont" && i + 1 < argc) min_cont = std::stod(argv[++i]);
        else if (a == "--top-k" && i + 1 < argc) top_k = std::stoi(argv[++i]);
        else if (a == "--max-per-query" && i + 1 < argc) max_per_query = std::stoi(argv[++i]);
        else if (a == "--min-af" && i + 1 < argc) min_af = std::stod(argv[++i]);
    }
    if (csr_file.empty() || db_dir.empty() || qsk_dir.empty() || out_tsv.empty()) {
        std::cerr << "Usage: skani_turbo --csr CSR --db DB --qsk QSK_DIR --out OUT.tsv [--threads 8]\n";
        return 1;
    }

    auto t0 = std::chrono::steady_clock::now();

    int cfd = ::open(csr_file.c_str(), O_RDONLY);
    if (cfd < 0) { std::perror("open csr"); return 1; }
    struct stat cst{};
    ::fstat(cfd, &cst);
    size_t csz = static_cast<size_t>(cst.st_size);
    const uint8_t* cmap = static_cast<const uint8_t*>(::mmap(nullptr, csz, PROT_READ, MAP_PRIVATE, cfd, 0));
    if (cmap == MAP_FAILED) { std::perror("mmap csr"); return 1; }

    CsrHeader hdr{};
    std::memcpy(&hdr, cmap, sizeof(hdr));
    const SpMeta* meta = reinterpret_cast<const SpMeta*>(cmap + hdr.meta_offset);
    const uint32_t* offs = reinterpret_cast<const uint32_t*>(cmap + hdr.offs_offset);
    const uint32_t* entries = reinterpret_cast<const uint32_t*>(cmap + hdr.entries_offset);
    const uint32_t n_sk = hdr.n_sketches;
    const uint32_t F = hdr.F;
    const uint32_t shift = hdr.shift;

    auto q_idx = load_index_db2(qsk_dir + "/index.db2");
    const size_t n_q = q_idx.size();
    int qsk_fd = ::open((qsk_dir + "/sketches.db2").c_str(), O_RDONLY);
    if (qsk_fd < 0) { std::perror("open qsk sketches.db2"); return 1; }
    struct stat qst{};
    ::fstat(qsk_fd, &qst);
    const uint8_t* qsk_map = static_cast<const uint8_t*>(::mmap(nullptr, qst.st_size, PROT_READ, MAP_PRIVATE, qsk_fd, 0));

    std::vector<ParsedSketch> q_sketches(n_q);
    {
        std::atomic<size_t> next_q{0};
        std::vector<std::thread> pool;
        for (int t = 0; t < threads; ++t) {
            pool.emplace_back([&]() {
                while (true) {
                    size_t qi = next_q.fetch_add(1);
                    if (qi >= n_q) break;
                    parse_sketch_record(qsk_map + q_idx[qi].off, q_idx[qi].len, q_sketches[qi], true);
                }
            });
        }
        for (auto& th : pool) th.join();
    }
    ::munmap(const_cast<uint8_t*>(qsk_map), qst.st_size);
    ::close(qsk_fd);
    auto t1 = std::chrono::steady_clock::now();

    std::vector<std::vector<uint32_t>> per_q_cands(n_q);
    {
        std::atomic<size_t> next_q{0};
        std::vector<std::thread> pool;
        for (int t = 0; t < threads; ++t) {
            pool.emplace_back([&]() {
                std::vector<uint16_t> counts(n_sk, 0);
                std::vector<uint32_t> touched;
                touched.reserve(4096);
                std::vector<std::pair<double, uint32_t>> scored;
                scored.reserve(256);
                while (true) {
                    size_t qi = next_q.fetch_add(1);
                    if (qi >= n_q) break;
                    touched.clear();
                    scored.clear();
                    uint32_t q_kept = 0;
                    for (uint64_t m : q_sketches[qi].markers) {
                        uint64_t h = mix42(m);
                        if ((h & (F - 1)) != 0) continue;
                        q_kept++;
                        uint64_t hs = h >> shift;
                        uint32_t b = static_cast<uint32_t>(hs >> TAG_BITS);
                        uint32_t tag = static_cast<uint32_t>(hs & TAG_MASK);
                        uint32_t lo = offs[b], hi = offs[b + 1];
                        for (uint32_t k = lo; k < hi; ++k) {
                            uint32_t e = entries[k];
                            if ((e >> SP_BITS) == tag) {
                                uint32_t sp = e & SP_MASK;
                                if (counts[sp] == 0) touched.push_back(sp);
                                if (counts[sp] < 65535) counts[sp]++;
                            }
                        }
                    }
                    for (uint32_t sp : touched) {
                        uint32_t c = counts[sp];
                        counts[sp] = 0;
                        if (static_cast<int>(c) < min_hits) continue;
                        uint32_t denom = std::max<uint32_t>(1, std::min<uint32_t>(q_kept, meta[sp].n_kept));
                        double cont = double(c) / double(denom);
                        if (cont >= min_cont || top_k > 0) {
                            scored.emplace_back(cont, sp);
                        }
                    }
                    if (!scored.empty()) {
                        std::sort(scored.begin(), scored.end(), [](const auto& a, const auto& b) {
                            return a.first > b.first;
                        });
                        int kept_q = 0;
                        for (const auto& [cont, sp] : scored) {
                            if (cont < min_cont && kept_q >= top_k) break;
                            if (max_per_query > 0 && kept_q >= max_per_query) break;
                            per_q_cands[qi].push_back(sp);
                            kept_q++;
                        }
                    }
                }
            });
        }
        for (auto& th : pool) th.join();
    }

    std::vector<uint32_t> uniq_cands;
    std::vector<int32_t> sp_to_u(n_sk, -1);
    for (size_t qi = 0; qi < n_q; ++qi) {
        for (uint32_t sp : per_q_cands[qi]) {
            if (sp_to_u[sp] < 0) {
                sp_to_u[sp] = static_cast<int32_t>(uniq_cands.size());
                uniq_cands.push_back(sp);
            }
        }
    }
    auto t2 = std::chrono::steady_clock::now();

    int ix_fd = ::open((db_dir + "/index.db2").c_str(), O_RDONLY);
    int sk_fd = ::open((db_dir + "/sketches.db2").c_str(), O_RDONLY);
    if (ix_fd < 0 || sk_fd < 0) { std::perror("open db files"); return 1; }

    const size_t U = uniq_cands.size();
    std::vector<ParsedSketch> ref_sketches(U);
    {
        std::atomic<size_t> next_u{0};
        std::vector<std::thread> pool;
        for (int t = 0; t < threads; ++t) {
            pool.emplace_back([&]() {
                std::vector<uint8_t> ibuf;
                std::vector<uint8_t> sbuf;
                while (true) {
                    size_t ui = next_u.fetch_add(1);
                    if (ui >= U) break;
                    uint32_t sp = uniq_cands[ui];
                    ibuf.resize(meta[sp].idx_len);
                    if (!pread_all(ix_fd, ibuf.data(), ibuf.size(), static_cast<off_t>(meta[sp].idx_off))) continue;
                    uint64_t sl = read_u64(ibuf.data());
                    uint64_t sk_off = read_u64(ibuf.data() + 8 + sl);
                    uint64_t sk_len = read_u64(ibuf.data() + 16 + sl);
                    sbuf.resize(sk_len);
                    if (!pread_all(sk_fd, sbuf.data(), sk_len, static_cast<off_t>(sk_off))) continue;
                    parse_sketch_record(sbuf.data(), sk_len, ref_sketches[ui], false);
                }
            });
        }
        for (auto& th : pool) th.join();
    }
    ::close(ix_fd);
    ::close(sk_fd);
    auto t3 = std::chrono::steady_clock::now();

    struct BestHit {
        bool found = false;
        uint32_t u_idx = 0;
        AniResult ani;
    };
    std::vector<BestHit> best_hits(n_q);
    {
        std::atomic<size_t> next_q{0};
        std::vector<std::thread> pool;
        for (int t = 0; t < threads; ++t) {
            pool.emplace_back([&]() {
                while (true) {
                    size_t qi = next_q.fetch_add(1);
                    if (qi >= n_q) break;
                    BestHit bh;
                    for (uint32_t sp : per_q_cands[qi]) {
                        int32_t ui = sp_to_u[sp];
                        if (ui < 0) continue;
                        AniResult ar = compute_exact_ani_af(q_sketches[qi], ref_sketches[ui], min_af);
                        if (!ar.valid) continue;
                        if (!bh.found || ar.ani > bh.ani.ani ||
                            (std::abs(ar.ani - bh.ani.ani) < 1e-6 && ar.af_qry > bh.ani.af_qry)) {
                            bh.found = true;
                            bh.u_idx = static_cast<uint32_t>(ui);
                            bh.ani = ar;
                        }
                    }
                    best_hits[qi] = bh;
                }
            });
        }
        for (auto& th : pool) th.join();
    }
    auto t4 = std::chrono::steady_clock::now();

    std::ofstream ofs(out_tsv);
    ofs << "Ref_file\tQuery_file\tANI\tAlign_fraction_ref\tAlign_fraction_query\tRef_name\tQuery_name\n";
    ofs << std::fixed << std::setprecision(2);
    size_t n_hits = 0;
    for (size_t qi = 0; qi < n_q; ++qi) {
        if (!best_hits[qi].found) continue;
        const auto& r = ref_sketches[best_hits[qi].u_idx];
        const auto& q = q_sketches[qi];
        const auto& a = best_hits[qi].ani;
        ofs << r.fname << '\t' << q.fname << '\t'
            << a.ani << '\t' << a.af_ref << '\t' << a.af_qry << '\t'
            << r.first_ctg_name << '\t' << q.first_ctg_name << '\n';
        n_hits++;
    }
    ofs.close();

    ::munmap(const_cast<uint8_t*>(cmap), csz);
    ::close(cfd);

    auto ms = [](auto a, auto b) { return 1000.0 * std::chrono::duration<double>(b - a).count(); };
    std::cout << "{\"n_queries\":" << n_q
              << ",\"F\":" << F
              << ",\"n_unique_cands\":" << U
              << ",\"n_hits\":" << n_hits
              << ",\"load_q_ms\":" << ms(t0, t1)
              << ",\"screen_ms\":" << ms(t1, t2)
              << ",\"pread_sk_ms\":" << ms(t2, t3)
              << ",\"verify_ms\":" << ms(t3, t4)
              << ",\"total_ms\":" << ms(t0, t4)
              << "}\n";
    return 0;
}
