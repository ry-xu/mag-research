// Pure-CPU C++20 Zero-Deserialization mmap CSR Marker Screener for skani 0.4.0
// Supports F=1 (100% full-marker bit-exact superset of skani -s 80) and
// F=8/16/32 (nested FracMinHash coarse screen -> exact skani 0.4.0 verification).
// Zero GPU/Metal, zero external dependencies beyond POSIX + C++20.

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

namespace fs = std::filesystem;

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

struct CsrHeader {
    char magic[8];           // "SKCSR01\0"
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

static inline uint64_t read_u64(const uint8_t* p) {
    uint64_t v;
    std::memcpy(&v, p, 8);
    return v;
}

static bool write_all(int fd, const void* buf, size_t n) {
    const uint8_t* p = static_cast<const uint8_t*>(buf);
    while (n > 0) {
        ssize_t w = ::write(fd, p, n > (1ULL << 26) ? (1ULL << 26) : n);
        if (w <= 0) return false;
        p += w;
        n -= static_cast<size_t>(w);
    }
    return true;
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

static int cmd_build(int argc, char** argv) {
    std::string db_dir, out_file;
    uint32_t F = 16;
    int threads = 8;
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--db" && i + 1 < argc) db_dir = argv[++i];
        else if (a == "--out" && i + 1 < argc) out_file = argv[++i];
        else if (a == "--F" && i + 1 < argc) F = static_cast<uint32_t>(std::stoul(argv[++i]));
        else if (a == "--threads" && i + 1 < argc) threads = std::stoi(argv[++i]);
    }
    if (db_dir.empty() || out_file.empty() || F == 0 || (F & (F - 1)) != 0) {
        std::cerr << "Usage: skani_csr build --db DB --out FILE --F {1,2,4,8,16,32,64} [--threads 8]\n";
        return 1;
    }
    uint32_t shift = 0;
    while ((1U << shift) < F) ++shift;
    uint32_t bucket_bits = 42 - shift - TAG_BITS;
    uint64_t n_buckets = 1ULL << bucket_bits;

    auto t0 = std::chrono::steady_clock::now();

    // mmap markers.bin
    std::string mk_path = db_dir + "/markers.bin2";
    if (!fs::exists(mk_path)) mk_path = db_dir + "/markers.bin";
    int mk_fd = ::open(mk_path.c_str(), O_RDONLY);
    if (mk_fd < 0) { std::perror("open markers"); return 1; }
    struct stat mk_st{};
    ::fstat(mk_fd, &mk_st);
    size_t mk_sz = static_cast<size_t>(mk_st.st_size);
    const uint8_t* mk = static_cast<const uint8_t*>(::mmap(nullptr, mk_sz, PROT_READ, MAP_PRIVATE, mk_fd, 0));
    if (mk == MAP_FAILED) { std::perror("mmap markers"); return 1; }
    ::madvise(const_cast<uint8_t*>(mk), mk_sz, MADV_SEQUENTIAL);

    // mmap index.db2
    std::string ix_path = db_dir + "/index.db2";
    int ix_fd = ::open(ix_path.c_str(), O_RDONLY);
    if (ix_fd < 0) { std::perror("open index.db2"); return 1; }
    struct stat ix_st{};
    ::fstat(ix_fd, &ix_st);
    size_t ix_sz = static_cast<size_t>(ix_st.st_size);
    const uint8_t* ix = static_cast<const uint8_t*>(::mmap(nullptr, ix_sz, PROT_READ, MAP_PRIVATE, ix_fd, 0));
    if (ix == MAP_FAILED) { std::perror("mmap index.db2"); return 1; }

    uint64_t n_sk = read_u64(mk + 638);
    uint64_t n_ix = read_u64(ix);
    if (n_sk != n_ix || n_sk > (1ULL << SP_BITS)) {
        std::cerr << "Sketch count mismatch or overflow: mk=" << n_sk << " ix=" << n_ix << "\n";
        return 1;
    }

    // Parse index.db2 offsets
    std::vector<SpMeta> meta(n_sk);
    size_t ipos = 8;
    for (uint64_t i = 0; i < n_sk; ++i) {
        size_t istart = ipos;
        uint64_t slen = read_u64(ix + ipos);
        ipos += 8 + slen + 16;
        meta[i].idx_off = static_cast<uint32_t>(istart);
        meta[i].idx_len = static_cast<uint32_t>(ipos - istart);
    }

    // Pass 1: parse markers.bin record offsets & marker array pointers
    std::vector<size_t> mk_arr_off(n_sk);
    size_t pos = 646;
    uint64_t raw_total_mk = 0;
    for (uint64_t i = 0; i < n_sk; ++i) {
        size_t rstart = pos;
        uint64_t slen = read_u64(mk + pos);
        pos += 8 + slen + 1;
        uint64_t nc = read_u64(mk + pos);
        pos += 8;
        for (uint64_t c = 0; c < nc; ++c) {
            uint64_t cl = read_u64(mk + pos);
            pos += 8 + cl;
        }
        uint64_t n_cl = read_u64(mk + pos + 16);
        uint64_t n_mk = read_u64(mk + pos + 24);
        pos += 32 + n_cl * 4;
        mk_arr_off[i] = pos;
        pos += n_mk * 8 + 34;
        meta[i].mk_off = rstart;
        meta[i].mk_len = static_cast<uint32_t>(pos - rstart);
        meta[i].n_markers = static_cast<uint32_t>(n_mk);
        raw_total_mk += n_mk;
    }
    if (pos != mk_sz) {
        std::cerr << "markers trailing mismatch: " << pos << " != " << mk_sz << "\n";
        return 1;
    }

    auto t1 = std::chrono::steady_clock::now();
    std::cerr << "[build] Parsed " << n_sk << " species (" << raw_total_mk << " raw markers) in "
              << std::chrono::duration<double>(t1 - t0).count() << "s\n";

    // Pass 2: Parallel count per bucket (64-partitioned to avoid contention on huge bucket arrays!)
    constexpr int P_BITS = 6;
    constexpr int N_PARTS = 1 << P_BITS;
    uint32_t part_shift = bucket_bits - P_BITS;

    std::vector<std::array<uint64_t, N_PARTS>> thr_pcnt(threads);
    std::atomic<uint64_t> over42{0};
    {
        std::vector<std::thread> pool;
        for (int t = 0; t < threads; ++t) {
            pool.emplace_back([&, t]() {
                thr_pcnt[t].fill(0);
                uint64_t lo = (n_sk * t) / threads;
                uint64_t hi = (n_sk * (t + 1)) / threads;
                uint64_t local_over = 0;
                for (uint64_t sp = lo; sp < hi; ++sp) {
                    const uint8_t* base = mk + mk_arr_off[sp];
                    uint32_t nm = meta[sp].n_markers;
                    uint32_t kept = 0;
                    for (uint32_t j = 0; j < nm; ++j) {
                        uint64_t m = read_u64(base + j * 8);
                        if (m >= (1ULL << 42)) local_over++;
                        uint64_t h = mix42(m);
                        if ((h & (F - 1)) != 0) continue;
                        uint64_t hs = h >> shift;
                        uint32_t b = static_cast<uint32_t>(hs >> TAG_BITS);
                        thr_pcnt[t][b >> part_shift]++;
                        kept++;
                    }
                    meta[sp].n_kept = kept;
                }
                over42 += local_over;
            });
        }
        for (auto& th : pool) th.join();
    }
    if (over42.load() > 0) {
        std::cerr << "[WARN] markers >= 2^42: " << over42.load() << "\n";
    }

    std::array<uint64_t, N_PARTS + 1> part_off{};
    std::vector<std::array<uint64_t, N_PARTS>> thr_poff(threads);
    uint64_t total_entries = 0;
    for (int p = 0; p < N_PARTS; ++p) {
        part_off[p] = total_entries;
        for (int t = 0; t < threads; ++t) {
            thr_poff[t][p] = total_entries;
            total_entries += thr_pcnt[t][p];
        }
    }
    part_off[N_PARTS] = total_entries;
    if (total_entries >= UINT32_MAX) {
        std::cerr << "total_entries exceeds uint32_t!\n";
        return 1;
    }

    // Scatter into 64 partitions: store (bucket, entry)
    struct PairBE { uint32_t b; uint32_t e; };
    std::vector<PairBE> staged(total_entries);
    {
        std::vector<std::thread> pool;
        for (int t = 0; t < threads; ++t) {
            pool.emplace_back([&, t]() {
                auto cur = thr_poff[t];
                uint64_t lo = (n_sk * t) / threads;
                uint64_t hi = (n_sk * (t + 1)) / threads;
                for (uint64_t sp = lo; sp < hi; ++sp) {
                    const uint8_t* base = mk + mk_arr_off[sp];
                    uint32_t nm = meta[sp].n_markers;
                    for (uint32_t j = 0; j < nm; ++j) {
                        uint64_t m = read_u64(base + j * 8);
                        uint64_t h = mix42(m);
                        if ((h & (F - 1)) != 0) continue;
                        uint64_t hs = h >> shift;
                        uint32_t b = static_cast<uint32_t>(hs >> TAG_BITS);
                        uint32_t tag = static_cast<uint32_t>(hs & TAG_MASK);
                        uint32_t entry = (tag << SP_BITS) | static_cast<uint32_t>(sp);
                        staged[cur[b >> part_shift]++] = {b, entry};
                    }
                }
            });
        }
        for (auto& th : pool) th.join();
    }

    // Parallel per-partition counting sort -> offs & entries
    std::vector<uint32_t> offs(n_buckets + 1, 0);
    std::vector<uint32_t> entries(total_entries);
    uint64_t b_per_part = n_buckets >> P_BITS;
    {
        std::atomic<int> next_p{0};
        std::vector<std::thread> pool;
        for (int t = 0; t < threads; ++t) {
            pool.emplace_back([&]() {
                std::vector<uint32_t> cnt(b_per_part);
                while (true) {
                    int p = next_p.fetch_add(1);
                    if (p >= N_PARTS) break;
                    std::fill(cnt.begin(), cnt.end(), 0);
                    uint64_t p_lo = part_off[p];
                    uint64_t p_hi = part_off[p + 1];
                    uint32_t b_base = static_cast<uint32_t>(p * b_per_part);
                    for (uint64_t k = p_lo; k < p_hi; ++k) {
                        cnt[staged[k].b - b_base]++;
                    }
                    uint32_t acc = static_cast<uint32_t>(p_lo);
                    for (uint64_t lb = 0; lb < b_per_part; ++lb) {
                        offs[b_base + lb] = acc;
                        uint32_t c = cnt[lb];
                        cnt[lb] = acc;
                        acc += c;
                    }
                    for (uint64_t k = p_lo; k < p_hi; ++k) {
                        uint32_t lb = staged[k].b - b_base;
                        entries[cnt[lb]++] = staged[k].e;
                    }
                }
            });
        }
        for (auto& th : pool) th.join();
    }
    offs[n_buckets] = static_cast<uint32_t>(total_entries);
    std::vector<PairBE>().swap(staged);

    // Write output binary
    CsrHeader hdr{};
    std::memcpy(hdr.magic, "SKCSR01\0", 8);
    hdr.n_sketches = static_cast<uint32_t>(n_sk);
    hdr.F = F;
    hdr.shift = shift;
    hdr.bucket_bits = bucket_bits;
    hdr.n_buckets = n_buckets;
    hdr.total_entries = total_entries;
    hdr.meta_offset = sizeof(CsrHeader);
    hdr.offs_offset = hdr.meta_offset + n_sk * sizeof(SpMeta);
    hdr.entries_offset = hdr.offs_offset + (n_buckets + 1) * sizeof(uint32_t);

    int ofd = ::open(out_file.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (ofd < 0) { std::perror("open out"); return 1; }
    if (!write_all(ofd, &hdr, sizeof(hdr)) ||
        !write_all(ofd, meta.data(), meta.size() * sizeof(SpMeta)) ||
        !write_all(ofd, offs.data(), offs.size() * sizeof(uint32_t)) ||
        !write_all(ofd, entries.data(), entries.size() * sizeof(uint32_t))) {
        std::perror("write out");
        ::close(ofd);
        return 1;
    }
    ::close(ofd);
    ::munmap(const_cast<uint8_t*>(mk), mk_sz);
    ::munmap(const_cast<uint8_t*>(ix), ix_sz);
    ::close(mk_fd);
    ::close(ix_fd);

    auto t2 = std::chrono::steady_clock::now();
    double file_mb = double(hdr.entries_offset + entries.size() * sizeof(uint32_t)) / (1024.0 * 1024.0);
    std::cerr << "[build] Wrote " << out_file << " (F=" << F << ", buckets=2^" << bucket_bits
              << ", entries=" << total_entries << ", size=" << file_mb << " MB) in "
              << std::chrono::duration<double>(t2 - t0).count() << "s\n";
    return 0;
}

struct QueryMarkers {
    std::string name;
    std::vector<uint64_t> markers;
};

static std::vector<QueryMarkers> parse_query_markers(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) { std::cerr << "Cannot open qmarkers: " << path << "\n"; std::exit(1); }
    std::vector<uint8_t> buf((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    uint64_t n_sk = read_u64(buf.data() + 638);
    std::vector<QueryMarkers> out(n_sk);
    size_t pos = 646;
    for (uint64_t i = 0; i < n_sk; ++i) {
        uint64_t slen = read_u64(buf.data() + pos); pos += 8;
        out[i].name.assign(reinterpret_cast<const char*>(buf.data() + pos), slen);
        pos += slen + 1;
        uint64_t nc = read_u64(buf.data() + pos); pos += 8;
        for (uint64_t c = 0; c < nc; ++c) {
            uint64_t cl = read_u64(buf.data() + pos); pos += 8 + cl;
        }
        uint64_t n_cl = read_u64(buf.data() + pos + 16);
        uint64_t n_mk = read_u64(buf.data() + pos + 24);
        pos += 32 + n_cl * 4;
        out[i].markers.resize(n_mk);
        if (n_mk > 0) std::memcpy(out[i].markers.data(), buf.data() + pos, n_mk * 8);
        pos += n_mk * 8 + 34;
    }
    return out;
}

static int cmd_screen(int argc, char** argv) {
    std::string csr_file, db_dir, qmarkers_file, out_db;
    int threads = 8;
    int min_hits = 2;
    double min_cont = 0.02;
    int top_k = 0; // 0 = keep all passing min_hits & min_cont
    int max_per_query = 0; // optional cap after sorting by containment
    int warm_iters = 1;
    bool preload = false;

    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--csr" && i + 1 < argc) csr_file = argv[++i];
        else if (a == "--db" && i + 1 < argc) db_dir = argv[++i];
        else if (a == "--qmarkers" && i + 1 < argc) qmarkers_file = argv[++i];
        else if (a == "--out-db" && i + 1 < argc) out_db = argv[++i];
        else if (a == "--threads" && i + 1 < argc) threads = std::stoi(argv[++i]);
        else if (a == "--min-hits" && i + 1 < argc) min_hits = std::stoi(argv[++i]);
        else if (a == "--min-cont" && i + 1 < argc) min_cont = std::stod(argv[++i]);
        else if (a == "--top-k" && i + 1 < argc) top_k = std::stoi(argv[++i]);
        else if (a == "--max-per-query" && i + 1 < argc) max_per_query = std::stoi(argv[++i]);
        else if (a == "--warm-iters" && i + 1 < argc) warm_iters = std::stoi(argv[++i]);
        else if (a == "--preload") preload = true;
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
    if (std::memcmp(hdr.magic, "SKCSR01\0", 8) != 0) {
        std::cerr << "Invalid CSR magic\n";
        return 1;
    }
    const SpMeta* meta = reinterpret_cast<const SpMeta*>(cmap + hdr.meta_offset);
    const uint32_t* offs = reinterpret_cast<const uint32_t*>(cmap + hdr.offs_offset);
    const uint32_t* entries = reinterpret_cast<const uint32_t*>(cmap + hdr.entries_offset);
    uint32_t n_sk = hdr.n_sketches;
    uint32_t F = hdr.F;
    uint32_t shift = hdr.shift;

    if (preload) {
        volatile uint64_t sink = 0;
        for (size_t off = 0; off < csz; off += 4096) sink += cmap[off];
        (void)sink;
    }

    auto qms = parse_query_markers(qmarkers_file);
    size_t n_q = qms.size();

    auto t_screen_start = std::chrono::steady_clock::now();
    std::vector<uint8_t> selected(n_sk, 0);

    for (int it = 0; it < warm_iters; ++it) {
        std::fill(selected.begin(), selected.end(), 0);
        std::vector<std::vector<uint32_t>> thr_sel(threads);
        std::atomic<size_t> next_q{0};
        std::vector<std::thread> pool;
        for (int t = 0; t < threads; ++t) {
            pool.emplace_back([&, t]() {
                std::vector<uint16_t> counts(n_sk, 0);
                std::vector<uint32_t> touched;
                touched.reserve(4096);
                std::vector<std::pair<double, uint32_t>> cands;
                cands.reserve(256);
                while (true) {
                    size_t qi = next_q.fetch_add(1);
                    if (qi >= n_q) break;
                    touched.clear();
                    cands.clear();
                    uint32_t q_kept = 0;
                    for (uint64_t m : qms[qi].markers) {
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
                            cands.emplace_back(cont, sp);
                        }
                    }
                    if (!cands.empty()) {
                        if (max_per_query > 0 || top_k > 0) {
                            std::sort(cands.begin(), cands.end(), [](const auto& a, const auto& b) {
                                return a.first > b.first;
                            });
                        }
                        int kept_q = 0;
                        for (const auto& [cont, sp] : cands) {
                            bool pass = (cont >= min_cont);
                            if (top_k > 0 && kept_q < top_k) pass = true;
                            if (!pass) continue;
                            if (max_per_query > 0 && kept_q >= max_per_query) break;
                            thr_sel[t].push_back(sp);
                            kept_q++;
                        }
                    }
                }
            });
        }
        for (auto& th : pool) th.join();
        for (int t = 0; t < threads; ++t) {
            for (uint32_t sp : thr_sel[t]) selected[sp] = 1;
        }
    }
    auto t_screen_end = std::chrono::steady_clock::now();

    std::vector<uint32_t> cand_ids;
    for (uint32_t sp = 0; sp < n_sk; ++sp) {
        if (selected[sp]) cand_ids.push_back(sp);
    }

    // Write candidate micro-DB using pread + symlink sketches.db2
    fs::create_directories(out_db);
    std::string src_mk_path = db_dir + "/markers.bin2";
    bool is_v2 = fs::exists(src_mk_path);
    if (!is_v2) src_mk_path = db_dir + "/markers.bin";

    int smk_fd = ::open(src_mk_path.c_str(), O_RDONLY);
    int six_fd = ::open((db_dir + "/index.db2").c_str(), O_RDONLY);
    if (smk_fd < 0 || six_fd < 0) { std::perror("open src db"); return 1; }

    std::vector<uint8_t> hdr638(638);
    if (!pread_all(smk_fd, hdr638.data(), 638, 0)) { std::perror("pread hdr"); return 1; }

    uint64_t n_cand = cand_ids.size();
    size_t out_mk_sz = 646;
    size_t out_ix_sz = 8;
    for (uint32_t sp : cand_ids) {
        out_mk_sz += meta[sp].mk_len;
        out_ix_sz += meta[sp].idx_len;
    }
    std::vector<uint8_t> out_mk(out_mk_sz);
    std::vector<uint8_t> out_ix(out_ix_sz);
    std::memcpy(out_mk.data(), hdr638.data(), 638);
    std::memcpy(out_mk.data() + 638, &n_cand, 8);
    std::memcpy(out_ix.data(), &n_cand, 8);

    std::vector<size_t> mk_dst_off(n_cand), ix_dst_off(n_cand);
    size_t mo = 646, io = 8;
    for (size_t i = 0; i < n_cand; ++i) {
        mk_dst_off[i] = mo; mo += meta[cand_ids[i]].mk_len;
        ix_dst_off[i] = io; io += meta[cand_ids[i]].idx_len;
    }
    {
        std::atomic<size_t> next_c{0};
        std::vector<std::thread> pool;
        int io_t = std::min(threads, 8);
        for (int t = 0; t < io_t; ++t) {
            pool.emplace_back([&]() {
                while (true) {
                    size_t i = next_c.fetch_add(1);
                    if (i >= n_cand) break;
                    uint32_t sp = cand_ids[i];
                    pread_all(smk_fd, out_mk.data() + mk_dst_off[i], meta[sp].mk_len, static_cast<off_t>(meta[sp].mk_off));
                    pread_all(six_fd, out_ix.data() + ix_dst_off[i], meta[sp].idx_len, static_cast<off_t>(meta[sp].idx_off));
                }
            });
        }
        for (auto& th : pool) th.join();
    }
    ::close(smk_fd);
    ::close(six_fd);

    std::string dst_mk = out_db + (is_v2 ? "/markers.bin2" : "/markers.bin");
    int omk_fd = ::open(dst_mk.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    write_all(omk_fd, out_mk.data(), out_mk.size());
    ::close(omk_fd);
    if (is_v2) {
        std::ofstream stub(out_db + "/markers.bin");
        stub << "SKANI-DB-V2: this database requires skani >= 0.4\n";
    }
    int oix_fd = ::open((out_db + "/index.db2").c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    write_all(oix_fd, out_ix.data(), out_ix.size());
    ::close(oix_fd);

    std::string dst_sk = out_db + "/sketches.db2";
    ::unlink(dst_sk.c_str());
    if (::symlink((db_dir + "/sketches.db2").c_str(), dst_sk.c_str()) != 0) {
        std::perror("symlink sketches.db2");
        return 1;
    }

    auto t_end = std::chrono::steady_clock::now();
    double screen_ms = 1000.0 * std::chrono::duration<double>(t_screen_end - t_screen_start).count() / warm_iters;
    double total_ms = 1000.0 * std::chrono::duration<double>(t_end - t0).count();
    std::cout << "{\"n_queries\":" << n_q
              << ",\"n_db_species\":" << n_sk
              << ",\"F\":" << F
              << ",\"n_candidates\":" << n_cand
              << ",\"cand_mk_mb\":" << (double(out_mk.size()) / (1024.0 * 1024.0))
              << ",\"screen_ms\":" << screen_ms
              << ",\"total_ms\":" << total_ms
              << "}\n";

    ::munmap(const_cast<uint8_t*>(cmap), csz);
    ::close(cfd);
    return 0;
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "Usage: skani_csr <build|screen> ...\n";
        return 1;
    }
    std::string cmd = argv[1];
    if (cmd == "build") return cmd_build(argc, argv);
    if (cmd == "screen") return cmd_screen(argc, argv);
    std::cerr << "Unknown command: " << cmd << "\n";
    return 1;
}
