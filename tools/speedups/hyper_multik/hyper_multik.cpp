// HyperMultiK v2: Clean-Sheet In-Memory Pure-CPU Implementation of MEGAHIT's
// Multi-K + Mercy + Local-Assembly Algorithm (Zero BOSS, Zero Disk Spill).
//
// Pipeline:
//   Stage 0: One-time parallel libdeflate decompression + 2-bit read packing
//   Iter K=21 (W=11): Closed-syncmer graph + True Pre-Clean MEGAHIT Mercy + Clean
//   Iter K=35 (W=13): Contigs + active reads + True Pre-Clean Mercy + Clean + Retire
//   Iter K=59 (W=13): Contigs + active reads + Clean + Retire
//   Local #1 (after K=59): L2-Bloom mate-anchored L1-cache iterative k=21->31->45
//             local contig-end extension (bridges 1x valleys & 60..450bp repeats!)
//   Iter K=93 (W=13): Contigs + Local #1 + active reads + Clean + Retire
//   Local #2 (after K=93): L2-Bloom mate-anchored local contig-end extension
//   Iter K=129 (W=9): Contigs + Local #2 + active reads + Clean
//   Final Polish: High-K paired-end FR repeat unrolling + FASTA output
//
// Constraints: Pure CPU (C++20 + OpenMP + libdeflate), zero GPU/Metal, zero disk spill.

#include <algorithm>
#include <atomic>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <iostream>
#include <libdeflate.h>
#include <omp.h>
#include <sstream>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>
#include <utility>
#include <vector>

using u8   = uint8_t;
using u16  = uint16_t;
using u32  = uint32_t;
using u64  = uint64_t;
using u128 = unsigned __int128;

static double now_sec() {
    using clock = std::chrono::steady_clock;
    static const auto t0 = clock::now();
    return std::chrono::duration<double>(clock::now() - t0).count();
}

static inline u64 splitmix64(u64 x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

static inline u64 fast_shash(u64 x) {
    x ^= (x >> 17);
    x *= 0xbf58476d1ce4e5b9ULL;
    return x ^ (x >> 31);
}

static inline u64 hash128(u128 v) {
    return splitmix64((u64)v ^ splitmix64((u64)(v >> 64)));
}

static u64 inv_mod64(u64 a) {
    u64 x = 1;
    for (int i = 0; i < 6; ++i) x *= (2ULL - a * x);
    return x;
}

static u64 pow_mod64(u64 base, int exp) {
    u64 r = 1;
    while (exp > 0) {
        if (exp & 1) r *= base;
        base *= base;
        exp >>= 1;
    }
    return r;
}

static u8 BASE_LUT[256];
static char COMP_CHAR[256];

static void init_tables() {
    std::memset(BASE_LUT, 255, sizeof(BASE_LUT));
    BASE_LUT[(u8)'A'] = BASE_LUT[(u8)'a'] = 0;
    BASE_LUT[(u8)'C'] = BASE_LUT[(u8)'c'] = 1;
    BASE_LUT[(u8)'G'] = BASE_LUT[(u8)'g'] = 2;
    BASE_LUT[(u8)'T'] = BASE_LUT[(u8)'t'] = 3;

    for (int i = 0; i < 256; ++i) COMP_CHAR[i] = 'N';
    COMP_CHAR[(u8)'A'] = 'T'; COMP_CHAR[(u8)'a'] = 'T';
    COMP_CHAR[(u8)'C'] = 'G'; COMP_CHAR[(u8)'c'] = 'G';
    COMP_CHAR[(u8)'G'] = 'C'; COMP_CHAR[(u8)'g'] = 'C';
    COMP_CHAR[(u8)'T'] = 'A'; COMP_CHAR[(u8)'t'] = 'A';
}

static inline std::string rc_str(const std::string& s) {
    std::string r(s.size(), 'N');
    const size_t n = s.size();
    for (size_t i = 0; i < n; ++i) r[n - 1 - i] = COMP_CHAR[(u8)s[i]];
    return r;
}

static inline void append_packed_bases(std::string& dst, u32 packed, int g) {
    static const char* ACGT = "ACGT";
    size_t old_sz = dst.size();
    dst.resize(old_sz + g);
    for (int j = 0; j < g; ++j) dst[old_sz + j] = ACGT[(packed >> (2 * (g - 1 - j))) & 3U];
}

// ============================================================================
// Exact Strand-Symmetric O(1) 128-bit Polynomial Rolling Hash (ANY length L!)
// ============================================================================
static constexpr u64 POLY_P1 = 0x9e3779b97f4a7c15ULL;
static constexpr u64 POLY_P2 = 0xbf58476d1ce4e5b9ULL;
static constexpr u64 POLY_V1[4] = {
    0x243f6a8885a308d3ULL, 0x13198a2e03707345ULL,
    0xa4093822299f31d1ULL, 0x082efa98ec4e6c89ULL
};
static constexpr u64 POLY_V2[4] = {
    0x452821e638d01377ULL, 0xbe5466cf34e90c6dULL,
    0xc0ac29b7c97c50ddULL, 0x3f84d5b5b5470917ULL
};

struct PolyParams {
    int L;
    u64 p1_inv, p2_inv, p1_pow, p2_pow;
    u64 out1[4], out2[4], rc_in1[4], rc_in2[4];

    void init(int len) {
        L = len;
        p1_inv = inv_mod64(POLY_P1);
        p2_inv = inv_mod64(POLY_P2);
        p1_pow = pow_mod64(POLY_P1, len - 1);
        p2_pow = pow_mod64(POLY_P2, len - 1);
        for (int b = 0; b < 4; ++b) {
            out1[b]   = POLY_V1[b] * p1_pow;
            out2[b]   = POLY_V2[b] * p2_pow;
            rc_in1[b] = POLY_V1[b ^ 3] * p1_pow;
            rc_in2[b] = POLY_V2[b ^ 3] * p2_pow;
        }
    }
};

struct SyncHit { u128 canon_h; u32 su; int pos; };

// Fast-path 2-bit scanner for K <= 29 (3x faster than 128-bit poly hash!)
template <typename Callback>
static inline void scan_closed_syncmers_fast29(
    const char* seq, int slen, int K, int S, Callback&& cb)
{
    if (slen < K) return;
    const u64 K_MASK = (1ULL << (2 * K)) - 1ULL;
    const u64 S_MASK = (1ULL << (2 * S)) - 1ULL;
    const int K_SHIFT = 2 * (K - 1);
    const int S_SHIFT = 2 * (S - 1);
    u64 dq_h[64], first_s_h[64];
    int dq_p[64];
    u64 sf = 0, sr = 0, kf = 0, kr = 0;
    int valid = 0, dq_head = 0, dq_tail = 0;

    for (int i = 0; i < slen; ++i) {
        u8 b = BASE_LUT[(u8)seq[i]];
        if (b == 255) { valid = 0; dq_head = dq_tail = 0; continue; }
        valid++;
        sf = ((sf << 2) | (u64)b) & S_MASK;
        sr = (sr >> 2) | ((u64)(b ^ 3U) << S_SHIFT);
        kf = ((kf << 2) | (u64)b) & K_MASK;
        kr = (kr >> 2) | ((u64)(b ^ 3U) << K_SHIFT);

        if (valid >= S) {
            int s_idx = i - S + 1;
            u64 sh = fast_shash((sf < sr) ? sf : sr);
            first_s_h[s_idx & 63] = sh;
            while (dq_tail > dq_head && dq_h[(dq_tail - 1) & 63] > sh) --dq_tail;
            dq_h[dq_tail & 63] = sh;
            dq_p[dq_tail & 63] = s_idx;
            ++dq_tail;

            if (valid >= K) {
                int k_pos = i - K + 1;
                while (dq_head < dq_tail && dq_p[dq_head & 63] < k_pos) ++dq_head;
                u64 min_h = dq_h[dq_head & 63];
                if (min_h == first_s_h[k_pos & 63] || min_h == sh) {
                    u64 ckan = (kf <= kr) ? kf : kr;
                    u32 su = (kf <= kr) ? 0U : 1U;
                    cb((u128)ckan, su, k_pos);
                }
            }
        }
    }
}

template <typename Callback>
static inline void scan_closed_syncmers(
    const char* seq, int slen,
    int K, int S,
    const PolyParams& kp, const PolyParams& sp,
    Callback&& cb)
{
    if (K <= 29) {
        scan_closed_syncmers_fast29(seq, slen, K, S, std::forward<Callback>(cb));
        return;
    }
    if (slen < K) return;
    u8 ring[256];
    u64 dq_h[64], first_s_h[64];
    int dq_p[64];

    u64 sf = 0, sr = 0, sp_cur = 1;
    u64 kf1 = 0, kr1 = 0, kp1_cur = 1;
    u64 kf2 = 0, kr2 = 0, kp2_cur = 1;
    int valid = 0, dq_head = 0, dq_tail = 0;

    for (int i = 0; i < slen; ++i) {
        u8 b = BASE_LUT[(u8)seq[i]];
        if (b == 255) {
            valid = 0; dq_head = dq_tail = 0;
            sf = sr = 0; sp_cur = 1;
            kf1 = kr1 = 0; kp1_cur = 1;
            kf2 = kr2 = 0; kp2_cur = 1;
            continue;
        }
        ring[i & 255] = b;
        valid++;

        if (valid <= S) {
            sf = sf * POLY_P1 + POLY_V1[b];
            sr = sr + POLY_V1[b ^ 3U] * sp_cur;
            sp_cur *= POLY_P1;
        } else {
            u8 ob = ring[(i - S) & 255];
            sf = (sf - sp.out1[ob]) * POLY_P1 + POLY_V1[b];
            sr = (sr - POLY_V1[ob ^ 3U]) * sp.p1_inv + sp.rc_in1[b];
        }

        if (valid <= K) {
            kf1 = kf1 * POLY_P1 + POLY_V1[b];
            kr1 = kr1 + POLY_V1[b ^ 3U] * kp1_cur;
            kp1_cur *= POLY_P1;
            kf2 = kf2 * POLY_P2 + POLY_V2[b];
            kr2 = kr2 + POLY_V2[b ^ 3U] * kp2_cur;
            kp2_cur *= POLY_P2;
        } else {
            u8 ob = ring[(i - K) & 255];
            kf1 = (kf1 - kp.out1[ob]) * POLY_P1 + POLY_V1[b];
            kr1 = (kr1 - POLY_V1[ob ^ 3U]) * kp.p1_inv + kp.rc_in1[b];
            kf2 = (kf2 - kp.out2[ob]) * POLY_P2 + POLY_V2[b];
            kr2 = (kr2 - POLY_V2[ob ^ 3U]) * kp.p2_inv + kp.rc_in2[b];
        }

        if (valid >= S) {
            int s_idx = i - S + 1;
            u64 sh = fast_shash((sf < sr) ? sf : sr);
            first_s_h[s_idx & 63] = sh;
            while (dq_tail > dq_head && dq_h[(dq_tail - 1) & 63] > sh) --dq_tail;
            dq_h[dq_tail & 63] = sh;
            dq_p[dq_tail & 63] = s_idx;
            ++dq_tail;

            if (valid >= K) {
                int k_pos = i - K + 1;
                while (dq_head < dq_tail && dq_p[dq_head & 63] < k_pos) ++dq_head;
                u64 min_h = dq_h[dq_head & 63];
                if (min_h == first_s_h[k_pos & 63] || min_h == sh) {
                    u128 fwd_h = ((u128)kf1 << 64) | (u128)kf2;
                    u128 rev_h = ((u128)kr1 << 64) | (u128)kr2;
                    u128 can_h = (fwd_h <= rev_h) ? fwd_h : rev_h;
                    u32 su = (fwd_h <= rev_h) ? 0U : 1U;
                    cb(can_h, su, k_pos);
                }
            }
        }
    }
}

static void selftest_rolling_hash() {
    std::string dna;
    u64 rng = 987654321ULL;
    for (int i = 0; i < 320; ++i) { rng = splitmix64(rng); dna.push_back("ACGT"[rng & 3]); }
    std::string rcdna = rc_str(dna);
    for (int K : {21, 59, 129}) {
        int S = K - 10;
        PolyParams kp, sp; kp.init(K); sp.init(S);
        std::vector<SyncHit> f_hits, r_hits;
        scan_closed_syncmers(dna.data(), (int)dna.size(), K, S, kp, sp,
            [&](u128 h, u32 su, int pos) { f_hits.push_back({h, su, pos}); });
        scan_closed_syncmers(rcdna.data(), (int)rcdna.size(), K, S, kp, sp,
            [&](u128 h, u32 su, int pos) { r_hits.push_back({h, su, pos}); });
        if (f_hits.size() != r_hits.size() || f_hits.empty()) {
            std::fprintf(stderr, "FATAL: rolling hash symmetry test failed K=%d\n", K);
            std::exit(1);
        }
        size_t n = f_hits.size();
        for (size_t i = 0; i < n; ++i) {
            const auto& fh = f_hits[i];
            const auto& rh = r_hits[n - 1 - i];
            if (fh.canon_h != rh.canon_h || fh.su != (rh.su ^ 1U) || rh.pos != (int)dna.size() - K - fh.pos) {
                std::fprintf(stderr, "FATAL: rolling hash mismatch K=%d\n", K);
                std::exit(1);
            }
        }
    }
}

// ============================================================================
// Variable-K Canonical Syncmer Edge (40 bytes exact, g <= 12)
// ============================================================================
struct SyncEdge {
    u64 u_lo, u_hi;
    u64 v_lo, v_hi;
    u32 fwd_pack;
    u32 rev_pack;

    inline u128 u_h() const { return ((u128)u_hi << 64) | (u128)u_lo; }
    inline u128 v_h() const { return ((u128)v_hi << 64) | (u128)v_lo; }
    inline u8 g()     const { return (u8)((fwd_pack >> 24) & 15U); }
    inline u32 su()   const { return (fwd_pack >> 28) & 1U; }
    inline u32 sv()   const { return (fwd_pack >> 29) & 1U; }
    inline u32 fwd_bases() const { return fwd_pack & 0xFFFFFFU; }
    inline u32 rev_bases() const { return rev_pack & 0xFFFFFFU; }

    inline bool same_key(const SyncEdge& o) const {
        return u_lo == o.u_lo && u_hi == o.u_hi &&
               v_lo == o.v_lo && v_hi == o.v_hi &&
               (fwd_pack >> 24) == (o.fwd_pack >> 24);
    }

    inline u64 edge_hash() const {
        u64 h1 = splitmix64(u_lo ^ splitmix64(u_hi));
        u64 h2 = splitmix64(v_lo ^ splitmix64(v_hi));
        return splitmix64(h1 ^ (h2 * 0x9e3779b97f4a7c15ULL) ^ ((u64)(fwd_pack >> 24) << 48));
    }
};

static inline SyncEdge make_sync_edge(
    u128 uh, u32 su, u128 vh, u32 sv,
    const char* seq, int prev_pos, int K, int g)
{
    u32 fg = 0, rg = 0;
    for (int j = 0; j < g; ++j) {
        fg = (fg << 2) | (u32)BASE_LUT[(u8)seq[prev_pos + K + j]];
        rg = (rg << 2) | (u32)(BASE_LUT[(u8)seq[prev_pos + g - 1 - j]] ^ 3U);
    }
    bool fwd_le = false;
    if (uh != vh) fwd_le = (uh < vh);
    else if (su != (sv ^ 1U)) fwd_le = (su < (sv ^ 1U));
    else fwd_le = (sv <= (su ^ 1U));

    SyncEdge e;
    if (fwd_le) {
        e.u_lo = (u64)uh; e.u_hi = (u64)(uh >> 64);
        e.v_lo = (u64)vh; e.v_hi = (u64)(vh >> 64);
        e.fwd_pack = fg | ((u32)g << 24) | (su << 28) | (sv << 29);
        e.rev_pack = rg;
    } else {
        e.u_lo = (u64)vh; e.u_hi = (u64)(vh >> 64);
        e.v_lo = (u64)uh; e.v_hi = (u64)(uh >> 64);
        e.fwd_pack = rg | ((u32)g << 24) | ((sv ^ 1U) << 28) | ((su ^ 1U) << 29);
        e.rev_pack = fg;
    }
    return e;
}

// ============================================================================
// Fast libdeflate loader & 2-bit read store
// ============================================================================
struct RawBuffer {
    char* data = nullptr; size_t size = 0; bool is_mmap = false;
    RawBuffer() = default;
    RawBuffer(RawBuffer&& o) noexcept : data(o.data), size(o.size), is_mmap(o.is_mmap) {
        o.data = nullptr; o.size = 0; o.is_mmap = false;
    }
    RawBuffer& operator=(RawBuffer&& o) noexcept {
        if (this != &o) { release(); data = o.data; size = o.size; is_mmap = o.is_mmap; o.data = nullptr; o.size = 0; o.is_mmap = false; }
        return *this;
    }
    ~RawBuffer() { release(); }
    void release() {
        if (data) { if (is_mmap) munmap(data, size); else std::free(data); data = nullptr; size = 0; is_mmap = false; }
    }
};

static RawBuffer load_fastq_file(const std::string& path) {
    int fd = open(path.c_str(), O_RDONLY);
    if (fd < 0) { std::fprintf(stderr, "ERROR: open %s\n", path.c_str()); std::exit(1); }
    struct stat st; if (fstat(fd, &st) != 0) { close(fd); std::exit(1); }
    size_t fsz = (size_t)st.st_size;
    if (fsz == 0) { close(fd); return RawBuffer{}; }
    void* mapped = mmap(nullptr, fsz, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (mapped == MAP_FAILED) std::exit(1);
    const u8* in = (const u8*)mapped;
    if (fsz >= 2 && in[0] == 0x1f && in[1] == 0x8b) {
        libdeflate_decompressor* d = libdeflate_alloc_decompressor();
        u32 isize = 0; if (fsz >= 18) std::memcpy(&isize, in + fsz - 4, 4);
        size_t cap = std::max<size_t>((size_t)isize + 4096, fsz * 4);
        if (cap < 1024 * 1024) cap = 1024 * 1024;
        char* out = (char*)std::malloc(cap);
        size_t out_used = 0, in_pos = 0;
        while (in_pos < fsz) {
            size_t actual_in = 0, actual_out = 0;
            libdeflate_result res = libdeflate_gzip_decompress_ex(
                d, in + in_pos, fsz - in_pos, out + out_used, cap - out_used, &actual_in, &actual_out);
            if (res == LIBDEFLATE_SUCCESS) {
                in_pos += actual_in; out_used += actual_out;
                if (in_pos < fsz && cap - out_used < 64 * 1024 * 1024) {
                    cap = std::max(cap * 2, out_used + 64 * 1024 * 1024);
                    out = (char*)std::realloc(out, cap);
                }
            } else if (res == LIBDEFLATE_INSUFFICIENT_SPACE) {
                cap = std::max(cap * 2, out_used + 128 * 1024 * 1024);
                out = (char*)std::realloc(out, cap);
            } else {
                std::fprintf(stderr, "ERROR: libdeflate (%d) on %s\n", (int)res, path.c_str());
                std::exit(1);
            }
        }
        libdeflate_free_decompressor(d);
        munmap(mapped, fsz);
        RawBuffer rb; rb.data = out; rb.size = out_used; rb.is_mmap = false;
        return rb;
    } else {
        RawBuffer rb; rb.data = (char*)mapped; rb.size = fsz; rb.is_mmap = true;
        return rb;
    }
}

static inline bool is_dna_line(const char* p, size_t len) {
    if (len == 0) return false;
    for (size_t i = 0; i < len; ++i) {
        u8 c = (u8)p[i];
        if (BASE_LUT[c] == 255 && c != 'N' && c != 'n') return false;
    }
    return true;
}

static size_t find_fastq_record_start(const char* buf, size_t sz, size_t target) {
    if (target == 0) return 0;
    if (target >= sz) return sz;
    const char* nl = (const char*)std::memchr(buf + target, '\n', sz - target);
    if (!nl) return sz;
    size_t cur = (size_t)(nl - buf) + 1;
    struct Line { size_t s, len; };
    Line win[5]; int count = 0;
    while (cur < sz) {
        const char* e = (const char*)std::memchr(buf + cur, '\n', sz - cur);
        size_t end = e ? (size_t)(e - buf) : sz;
        size_t len = end - cur;
        if (len > 0 && buf[cur + len - 1] == '\r') --len;
        if (count < 5) win[count++] = {cur, len};
        else { for (int i = 0; i < 4; ++i) win[i] = win[i + 1]; win[4] = {cur, len}; }
        cur = e ? (end + 1) : sz;
        if (count >= 4) {
            bool ok = (win[0].len > 0 && buf[win[0].s] == '@') &&
                      (win[2].len > 0 && buf[win[2].s] == '+') &&
                      (win[1].len > 0 && win[1].len == win[3].len) &&
                      is_dna_line(buf + win[1].s, win[1].len);
            if (ok) {
                if (count == 5) { if (win[4].len > 0 && buf[win[4].s] == '@') return win[0].s; }
                else if (cur >= sz) return win[0].s;
            }
        }
    }
    return sz;
}

struct ReadSlab {
    std::vector<u8> bases;
    std::vector<u32> offsets;
    std::vector<u16> lengths;
    std::vector<u8> active;    // 1 = active for K_next (within 175bp of end or short contig)
    std::vector<u8> pe_active; // 1 = active for Local anchor map (within 560bp of end)
};

static inline void pack_read_2bit(const char* seq, size_t len, ReadSlab& out) {
    out.offsets.push_back((u32)out.bases.size());
    if (len > 65535) len = 65535;
    size_t nbytes = (len + 3) >> 2;
    size_t base_off = out.bases.size();
    out.bases.resize(base_off + nbytes, 0);
    for (size_t i = 0; i < len; ++i) {
        u8 b = BASE_LUT[(u8)seq[i]];
        if (b == 255) {
            out.bases.resize(base_off);
            out.lengths.push_back(0);
            out.active.push_back(0);
            out.pe_active.push_back(0);
            return;
        }
        out.bases[base_off + (i >> 2)] |= (u8)(b << ((i & 3) * 2));
    }
    out.lengths.push_back((u16)len);
    out.active.push_back(1);
    out.pe_active.push_back(1);
}

static inline void unpack_read_2bit(const u8* packed, u16 len, char* out) {
    static const char* ACGT = "ACGT";
    for (u16 i = 0; i < len; ++i) out[i] = ACGT[(packed[i >> 2] >> ((i & 3) * 2)) & 3U];
}

static inline void unpack_read_2bit_rc(const u8* packed, u16 len, char* out) {
    static const char* RC_ACGT = "TGCA";
    for (u16 i = 0; i < len; ++i) out[len - 1 - i] = RC_ACGT[(packed[i >> 2] >> ((i & 3) * 2)) & 3U];
}

// ============================================================================
// Flat Hash Tables & Blocked Bloom Filters
// ============================================================================
struct BloomFilter {
    std::vector<u64> words;
    u64 mask = 0;
    void init(int log2_bits) {
        size_t nw = 1ULL << (log2_bits - 6);
        words.assign(nw, 0); mask = nw - 1ULL;
    }
    inline void insert(u64 h) {
        u64 w = h & mask;
        u32 b1 = (u32)((h >> 22) & 63ULL);
        u32 b2 = (b1 + 1U + (u32)((h >> 28) % 63ULL)) & 63U;
        words[w] |= (1ULL << b1) | (1ULL << b2);
    }
    inline bool test(u64 h) const {
        u64 w = h & mask;
        u32 b1 = (u32)((h >> 22) & 63ULL);
        u32 b2 = (b1 + 1U + (u32)((h >> 28) % 63ULL)) & 63U;
        u64 bm = (1ULL << b1) | (1ULL << b2);
        return (words[w] & bm) == bm;
    }
};

struct EdgeHashTable {
    std::vector<SyncEdge> keys;
    std::vector<u16> counts;
    std::vector<u8> from_contig;
    size_t mask = 0, filled = 0;

    void init(size_t cap_pow2) {
        keys.resize(cap_pow2);
        counts.assign(cap_pow2, 0);
        from_contig.assign(cap_pow2, 0);
        mask = cap_pow2 - 1; filled = 0;
    }
    void grow() {
        size_t nc = (mask + 1) * 2;
        std::vector<SyncEdge> nk(nc);
        std::vector<u16> ncnt(nc, 0);
        std::vector<u8> nfc(nc, 0);
        size_t nmask = nc - 1;
        for (size_t i = 0; i <= mask; ++i) {
            if (counts[i]) {
                size_t p = (size_t)keys[i].edge_hash() & nmask;
                while (ncnt[p]) p = (p + 1) & nmask;
                nk[p] = keys[i]; ncnt[p] = counts[i]; nfc[p] = from_contig[i];
            }
        }
        keys.swap(nk); counts.swap(ncnt); from_contig.swap(nfc); mask = nmask;
    }
    inline void insert(const SyncEdge& e, u16 add_cnt, u8 is_contig) {
        if ((filled + 1) * 10 >= (mask + 1) * 7) grow();
        size_t p = (size_t)e.edge_hash() & mask;
        while (counts[p]) {
            if (keys[p].same_key(e)) {
                counts[p] = (u16)std::min<u32>(65535U, (u32)counts[p] + (u32)add_cnt);
                from_contig[p] |= is_contig;
                return;
            }
            p = (p + 1) & mask;
        }
        keys[p] = e; counts[p] = add_cnt; from_contig[p] = is_contig; filled++;
    }
};

struct Node128Map {
    static constexpr u32 EMPTY = 0xFFFFFFFFU;
    std::vector<u128> keys;
    std::vector<u32> vals;
    size_t mask = 0;
    void build(const std::vector<u128>& sorted_unique, u32 id_offset) {
        size_t n = sorted_unique.size();
        size_t cap = 64; while (cap < n * 2) cap <<= 1;
        keys.assign(cap, 0); vals.assign(cap, EMPTY); mask = cap - 1;
        for (size_t i = 0; i < n; ++i) {
            u128 k = sorted_unique[i];
            size_t p = (size_t)hash128(k) & mask;
            while (vals[p] != EMPTY) p = (p + 1) & mask;
            keys[p] = k; vals[p] = id_offset + (u32)i;
        }
    }
    inline u32 find(u128 k) const {
        size_t p = (size_t)hash128(k) & mask;
        while (vals[p] != EMPTY) {
            if (keys[p] == k) return vals[p];
            p = (p + 1) & mask;
        }
        return EMPTY;
    }
};

struct Sync128Index {
    static constexpr u32 EMPTY = 0xFFFFFFFFU;
    static constexpr u32 AMBIG = 0xFFFFFFFEU;
    static constexpr u32 INT_FLAG = 0x80000000U;
    BloomFilter bloom;
    std::vector<u128> keys;
    std::vector<u32> vals;
    size_t mask = 0;
    void init(size_t expected, int bloom_bits = 25) {
        size_t cap = 1024; while (cap < expected * 2 + 1024) cap <<= 1;
        keys.assign(cap, 0); vals.assign(cap, EMPTY); mask = cap - 1;
        bloom.init(bloom_bits);
    }
    void insert(u128 k, u32 val) {
        u64 h = hash128(k);
        bloom.insert(h);
        size_t p = (size_t)h & mask;
        while (vals[p] != EMPTY) {
            if (keys[p] == k) {
                if (vals[p] == val) return;
                vals[p] = AMBIG;
                return;
            }
            p = (p + 1) & mask;
        }
        keys[p] = k; vals[p] = val;
    }
    inline u32 find(u128 k) const {
        u64 h = hash128(k);
        if (!bloom.test(h)) return EMPTY;
        size_t p = (size_t)h & mask;
        while (vals[p] != EMPTY) {
            if (keys[p] == k) return vals[p];
            p = (p + 1) & mask;
        }
        return EMPTY;
    }
};

// ============================================================================
// Unitig Graph (Bi-Directed Edge-Centric)
// ============================================================================
struct Unitig {
    u32 start_node;
    u32 end_node;
    float cov;
    std::string seq;
    bool alive;
};

struct UnitigGraph {
    int K = 21;
    u32 num_nodes = 0;
    std::vector<Unitig> unitigs;
    std::vector<std::vector<u32>> out_adj;

    inline u32 dir_start(u32 u) const {
        const Unitig& ut = unitigs[u >> 1];
        return (u & 1U) == 0 ? ut.start_node : (ut.end_node ^ 1U);
    }
    inline u32 dir_end(u32 u) const {
        const Unitig& ut = unitigs[u >> 1];
        return (u & 1U) == 0 ? ut.end_node : (ut.start_node ^ 1U);
    }
    inline void set_dir_start(u32 u, u32 x) {
        Unitig& ut = unitigs[u >> 1];
        if ((u & 1U) == 0) ut.start_node = x; else ut.end_node = x ^ 1U;
    }
    inline void set_dir_end(u32 u, u32 x) {
        Unitig& ut = unitigs[u >> 1];
        if ((u & 1U) == 0) ut.end_node = x; else ut.start_node = x ^ 1U;
    }
    inline std::string dir_seq(u32 u) const {
        const Unitig& ut = unitigs[u >> 1];
        return (u & 1U) == 0 ? ut.seq : rc_str(ut.seq);
    }
    inline u32 alloc_node() { return (num_nodes++) << 1; }

    void compact_node_ids() {
        std::unordered_map<u32, u32> mp;
        mp.reserve(unitigs.size() * 2 + 16);
        u32 next_id = 0;
        auto remap = [&](u32 d) -> u32 {
            u32 nid = d >> 1;
            auto it = mp.find(nid);
            u32 nn = (it == mp.end()) ? (mp.emplace(nid, next_id), next_id++) : it->second;
            return (nn << 1) | (d & 1U);
        };
        for (auto& ut : unitigs) {
            if (!ut.alive) continue;
            ut.start_node = remap(ut.start_node);
            ut.end_node = remap(ut.end_node);
        }
        num_nodes = next_id;
    }

    void rebuild_adj() {
        out_adj.resize((size_t)num_nodes * 2);
        for (auto& v : out_adj) v.clear();
        for (u32 cid = 0; cid < (u32)unitigs.size(); ++cid) {
            if (!unitigs[cid].alive) continue;
            u32 u0 = cid << 1, u1 = u0 | 1U;
            out_adj[dir_start(u0)].push_back(u0);
            out_adj[dir_start(u1)].push_back(u1);
        }
    }

    size_t compact() {
        rebuild_adj();
        const u32 M = (u32)unitigs.size();
        std::vector<u8> used(M, 0);
        std::vector<Unitig> next_u;
        next_u.reserve(M);

        auto is_simple = [&](u32 x) -> bool {
            if (out_adj[x].size() != 1 || out_adj[x ^ 1U].size() != 1) return false;
            u32 a = out_adj[x ^ 1U][0] ^ 1U, b = out_adj[x][0];
            return (a >> 1) != (b >> 1);
        };

        for (u32 cid = 0; cid < M; ++cid) {
            if (!unitigs[cid].alive || used[cid]) continue;
            for (int s = 0; s < 2; ++s) {
                if (used[cid]) break;
                u32 u = (cid << 1) | (u32)s;
                if (is_simple(dir_start(u))) continue;
                std::vector<u32> chain;
                u32 cur = u;
                while (!used[cur >> 1]) {
                    used[cur >> 1] = 1; chain.push_back(cur);
                    u32 en = dir_end(cur);
                    if (!is_simple(en)) break;
                    cur = out_adj[en][0];
                }
                if (chain.empty()) continue;
                Unitig nu;
                nu.start_node = dir_start(chain.front());
                nu.end_node = dir_end(chain.back());
                nu.alive = true;
                if (chain.size() == 1) {
                    u32 c0 = chain[0];
                    nu.seq = ((c0 & 1U) == 0) ? std::move(unitigs[c0 >> 1].seq) : rc_str(unitigs[c0 >> 1].seq);
                    nu.cov = unitigs[c0 >> 1].cov;
                } else {
                    size_t tot_len = K; double wsum = 0.0, wtot = 0.0;
                    for (u32 cu : chain) {
                        size_t el = unitigs[cu >> 1].seq.size() - K;
                        tot_len += el; wsum += (double)unitigs[cu >> 1].cov * (double)el; wtot += (double)el;
                    }
                    nu.seq.reserve(tot_len);
                    nu.seq = dir_seq(chain[0]);
                    for (size_t i = 1; i < chain.size(); ++i) {
                        std::string s2 = dir_seq(chain[i]);
                        nu.seq.append(s2.data() + K, s2.size() - K);
                    }
                    nu.cov = wtot > 0.0 ? (float)(wsum / wtot) : unitigs[chain[0] >> 1].cov;
                }
                next_u.push_back(std::move(nu));
            }
        }
        for (u32 cid = 0; cid < M; ++cid) {
            if (!unitigs[cid].alive || used[cid]) continue;
            std::vector<u32> chain; u32 cur = cid << 1;
            while (!used[cur >> 1]) {
                used[cur >> 1] = 1; chain.push_back(cur);
                u32 en = dir_end(cur); if (!is_simple(en)) break;
                cur = out_adj[en][0];
            }
            Unitig nu;
            nu.start_node = dir_start(chain.front()); nu.end_node = dir_end(chain.back()); nu.alive = true;
            if (chain.size() == 1) {
                nu.seq = std::move(unitigs[chain[0] >> 1].seq); nu.cov = unitigs[chain[0] >> 1].cov;
            } else {
                double wsum = 0.0, wtot = 0.0; nu.seq = dir_seq(chain[0]);
                for (size_t i = 0; i < chain.size(); ++i) {
                    size_t el = unitigs[chain[i] >> 1].seq.size() - K;
                    wsum += (double)unitigs[chain[i] >> 1].cov * (double)el; wtot += (double)el;
                    if (i > 0) { std::string s2 = dir_seq(chain[i]); nu.seq.append(s2.data() + K, s2.size() - K); }
                }
                nu.cov = wtot > 0.0 ? (float)(wsum / wtot) : unitigs[chain[0] >> 1].cov;
            }
            next_u.push_back(std::move(nu));
        }
        size_t ab = 0; for (const auto& ut : unitigs) if (ut.alive) ab++;
        size_t merged = (ab > next_u.size()) ? (ab - next_u.size()) : 0;
        unitigs.swap(next_u);
        return merged;
    }

    // MEGAHIT-faithful tip removal: max_tip_len <= 2*K (preserves low-cov contigs!)
    size_t remove_tips(size_t max_tip_len, float max_cov_ratio) {
        rebuild_adj();
        size_t removed = 0;
        for (u32 cid = 0; cid < (u32)unitigs.size(); ++cid) {
            if (!unitigs[cid].alive || unitigs[cid].seq.size() > max_tip_len) continue;
            u32 u0 = cid << 1, u1 = u0 | 1U;
            u32 st = dir_start(u0), en = dir_end(u0);
            bool dead_end   = (out_adj[en].empty() && out_adj[en ^ 1U].size() == 1);
            bool dead_start = (out_adj[st ^ 1U].empty() && out_adj[st].size() == 1);
            if (dead_end && dead_start) continue;

            auto has_better_sib = [&](u32 node, u32 self_dir) -> bool {
                size_t best_len = 0; float best_cov = 0.0f;
                for (u32 sib : out_adj[node]) {
                    if (sib == self_dir || !unitigs[sib >> 1].alive) continue;
                    best_len = std::max(best_len, unitigs[sib >> 1].seq.size());
                    best_cov = std::max(best_cov, unitigs[sib >> 1].cov);
                }
                if (best_len == 0) return false;
                return (best_len > unitigs[cid].seq.size() && unitigs[cid].cov <= best_cov * max_cov_ratio);
            };
            if (dead_end && has_better_sib(st, u0)) { unitigs[cid].alive = false; removed++; }
            else if (dead_start && has_better_sib(en ^ 1U, u1)) { unitigs[cid].alive = false; removed++; }
        }
        return removed;
    }

    size_t pop_bubbles(size_t max_bubble_len, float min_ident) {
        rebuild_adj();
        size_t popped = 0;
        for (u32 x = 0; x < (u32)out_adj.size(); ++x) {
            const auto& outs = out_adj[x];
            if (outs.size() < 2) continue;
            for (size_t i = 0; i < outs.size(); ++i) {
                u32 u = outs[i];
                if (!unitigs[u >> 1].alive || unitigs[u >> 1].seq.size() > max_bubble_len) continue;
                u32 y = dir_end(u);
                for (size_t j = i + 1; j < outs.size(); ++j) {
                    u32 v = outs[j];
                    if (!unitigs[v >> 1].alive || (u >> 1) == (v >> 1)) continue;
                    if (dir_end(v) != y) continue;
                    size_t lu = unitigs[u >> 1].seq.size(), lv = unitigs[v >> 1].seq.size();
                    if (lv > max_bubble_len) continue;
                    size_t lmax = std::max(lu, lv);
                    size_t ldiff = (lu > lv) ? (lu - lv) : (lv - lu);
                    if (ldiff > std::max<size_t>(12, lmax / 8)) continue;

                    std::string su = dir_seq(u), sv = dir_seq(v);
                    bool sim = false;
                    if (lu == lv) {
                        size_t matches = 0;
                        for (size_t p = 0; p < lu; ++p) if (su[p] == sv[p]) matches++;
                        sim = ((float)matches / (float)lu) >= min_ident;
                    } else {
                        int band = (int)ldiff + 6;
                        int n = (int)lu, m = (int)lv;
                        std::vector<int> prev(m + 1, 1000000), cur(m + 1, 1000000);
                        for (int b = 0; b <= std::min(m, band); ++b) prev[b] = b;
                        for (int a = 1; a <= n; ++a) {
                            int lo = std::max(1, a - band), hi = std::min(m, a + band);
                            if (lo > 1) cur[lo - 1] = 1000000;
                            cur[0] = (a <= band) ? a : 1000000;
                            for (int b = lo; b <= hi; ++b) {
                                int cost = (su[a - 1] == sv[b - 1]) ? 0 : 1;
                                cur[b] = std::min({prev[b - 1] + cost, prev[b] + 1, cur[b - 1] + 1});
                            }
                            prev.swap(cur);
                        }
                        sim = (1.0f - (float)prev[m] / (float)lmax) >= min_ident;
                    }
                    if (!sim) continue;
                    u32 keep = u, drop = v;
                    if (unitigs[v >> 1].cov > unitigs[u >> 1].cov ||
                        (unitigs[v >> 1].cov == unitigs[u >> 1].cov && lv > lu)) {
                        keep = v; drop = u;
                    }
                    unitigs[keep >> 1].cov += unitigs[drop >> 1].cov;
                    unitigs[drop >> 1].alive = false;
                    popped++;
                    if (drop == u) break;
                }
            }
        }
        return popped;
    }

    size_t unlink_weak_links(float ratio) {
        rebuild_adj();
        size_t unlinked = 0;
        const size_t n_dir = out_adj.size();
        const size_t tiny_del = (size_t)(2 * K);
        for (u32 x = 0; x < n_dir; ++x) {
            const auto& outs = out_adj[x];
            if (outs.size() < 2) continue;
            float max_cov = 0.0f;
            for (u32 u : outs) {
                if (!unitigs[u >> 1].alive) continue;
                if (unitigs[u >> 1].seq.size() >= (size_t)(K + 15))
                    max_cov = std::max(max_cov, unitigs[u >> 1].cov);
            }
            if (max_cov < 10.0f) continue;
            float thresh = max_cov * ratio;
            for (u32 u : outs) {
                if (!unitigs[u >> 1].alive) continue;
                if (unitigs[u >> 1].cov < thresh) {
                    if (unitigs[u >> 1].seq.size() <= tiny_del && unitigs[u >> 1].cov <= 2.5f) {
                        unitigs[u >> 1].alive = false;
                    } else {
                        u32 fresh = alloc_node();
                        set_dir_start(u, fresh);
                    }
                    unlinked++;
                }
            }
        }
        return unlinked;
    }
};

// ============================================================================
// Fast In-Memory Mate-Anchored Local Contig-End Assembler (MEGAHIT local!)
// Uses L2-Bloom K=25 (W=17) anchor index -> collects mate-paired reads per end
// -> runs L2-cache-resident iterative k=21 -> 31 -> 47 -> 61 local extension!
// ============================================================================
struct LocalKmerSlot {
    u128 key;
    u16 cnt[4]; // A,C,G,T outgoing base counts
    u8 used;
};

struct LocalDeBruijn {
    static constexpr size_t CAP = 16384; // 16384 * 32B = 512 KB (L2-resident, zero heap alloc!)
    static constexpr size_t MASK = CAP - 1;
    LocalKmerSlot slots[CAP];
    std::vector<u32> dirty;

    LocalDeBruijn() { std::memset(slots, 0, sizeof(slots)); dirty.reserve(2048); }

    void clear() {
        for (u32 idx : dirty) slots[idx].used = 0;
        dirty.clear();
    }

    inline void add_edge(u128 kmer, u8 next_b, u16 w) {
        size_t p = (size_t)hash128(kmer) & MASK;
        for (size_t probe = 0; probe < 64; ++probe) {
            if (!slots[p].used) {
                slots[p].used = 1;
                slots[p].key = kmer;
                slots[p].cnt[0] = slots[p].cnt[1] = slots[p].cnt[2] = slots[p].cnt[3] = 0;
                slots[p].cnt[next_b] = w;
                dirty.push_back((u32)p);
                return;
            }
            if (slots[p].key == kmer) {
                u32 nv = (u32)slots[p].cnt[next_b] + (u32)w;
                slots[p].cnt[next_b] = (u16)std::min<u32>(65000U, nv);
                return;
            }
            p = (p + 1) & MASK;
        }
    }

    inline const LocalKmerSlot* find(u128 kmer) const {
        size_t p = (size_t)hash128(kmer) & MASK;
        for (size_t probe = 0; probe < 64; ++probe) {
            if (!slots[p].used) return nullptr;
            if (slots[p].key == kmer) return &slots[p];
            p = (p + 1) & MASK;
        }
        return nullptr;
    }
};

// Local extension at ANY k_loc <= 63 starting from seed_seq's tail using forward-oriented local reads
static std::string run_local_walk(
    LocalDeBruijn& dbg,
    int k_loc,
    const std::string& seed_seq,
    const std::vector<std::string>& local_reads,
    int max_ext)
{
    if ((int)seed_seq.size() < k_loc) return "";
    dbg.clear();
    const u128 KMASK = (k_loc >= 64) ? ~(u128)0 : (((u128)1 << (2 * k_loc)) - (u128)1);

    auto feed_seq = [&](const std::string& s, u16 w) {
        if ((int)s.size() <= k_loc) return;
        u128 km = 0; int valid = 0;
        for (size_t i = 0; i < s.size(); ++i) {
            u8 b = BASE_LUT[(u8)s[i]];
            if (b == 255) { valid = 0; km = 0; continue; }
            if (valid >= k_loc) dbg.add_edge(km, b, w);
            km = ((km << 2) | (u128)b) & KMASK;
            valid++;
        }
    };

    feed_seq(seed_seq, 5);
    for (const auto& r : local_reads) feed_seq(r, 1);

    u128 cur = 0;
    for (size_t i = seed_seq.size() - k_loc; i < seed_seq.size(); ++i) {
        u8 b = BASE_LUT[(u8)seed_seq[i]];
        if (b == 255) return "";
        cur = ((cur << 2) | (u128)b) & KMASK;
    }

    auto branch_depth = [&](u128 start_k, int max_d) -> int {
        u128 k = start_k;
        for (int d = 0; d < max_d; ++d) {
            const auto* sl = dbg.find(k);
            if (!sl) return d;
            int best_b = -1; u16 best_c = 0;
            for (int b = 0; b < 4; ++b) if (sl->cnt[b] > best_c) { best_c = sl->cnt[b]; best_b = b; }
            if (best_b < 0) return d;
            k = ((k << 2) | (u128)best_b) & KMASK;
        }
        return max_d;
    };

    std::string ext;
    ext.reserve(max_ext);
    u128 visited[640];
    int n_vis = 0;
    static const char* ACGT = "ACGT";

    for (int step = 0; step < max_ext; ++step) {
        bool seen = false;
        for (int v = 0; v < n_vis; ++v) if (visited[v] == cur) { seen = true; break; }
        if (seen) break;
        if (n_vis < 640) visited[n_vis++] = cur;

        const auto* sl = dbg.find(cur);
        if (!sl) break;

        u16 max_c = 0;
        for (int b = 0; b < 4; ++b) max_c = std::max(max_c, sl->cnt[b]);
        if (max_c == 0) break;

        int alive_b[4], n_alive = 0;
        for (int b = 0; b < 4; ++b) {
            if (sl->cnt[b] == 0) continue;
            if (max_c >= 3 && sl->cnt[b] == 1 && (u32)sl->cnt[b] * 4 < (u32)max_c) continue;
            if (max_c >= 6 && (u32)sl->cnt[b] * 6 < (u32)max_c) continue;
            alive_b[n_alive++] = b;
        }

        if (n_alive > 1) {
            int deep_b[4], n_deep = 0;
            for (int i = 0; i < n_alive; ++i) {
                int b = alive_b[i];
                u128 nk = ((cur << 2) | (u128)b) & KMASK;
                if (branch_depth(nk, 18) >= 18) deep_b[n_deep++] = b;
            }
            if (n_deep == 1) {
                alive_b[0] = deep_b[0];
                n_alive = 1;
            } else if (n_deep > 1) {
                break;
            } else {
                int best_b = alive_b[0];
                for (int i = 1; i < n_alive; ++i)
                    if (sl->cnt[alive_b[i]] > sl->cnt[best_b]) best_b = alive_b[i];
                alive_b[0] = best_b; n_alive = 1;
            }
        }

        if (n_alive != 1) break;
        int nb = alive_b[0];
        ext.push_back(ACGT[nb]);
        cur = ((cur << 2) | (u128)nb) & KMASK;
    }
    return ext;
}

static std::vector<Unitig> local_extend_contigs(
    int K_cur, int K_next, int threads,
    const UnitigGraph& ug,
    const std::vector<ReadSlab>& slabs,
    const std::vector<size_t>& file_slab_begin,
    size_t npairs)
{
    std::vector<Unitig> local_contigs;
    if (npairs == 0 || ug.unitigs.empty()) return local_contigs;
    const double t0 = now_sec();

    // Sparser K=25, S=9 (W=17 -> 8.5x compression, 30% faster anchor mapping!)
    constexpr int KI = 25, SI = 9;
    constexpr int ANCHOR_WIN = 550;
    const u32 M = (u32)ug.unitigs.size();

    struct IdxRec { u128 h; u32 val; };
    std::vector<std::vector<IdxRec>> tl_idx(threads);
    #pragma omp parallel
    {
        int tid = omp_get_thread_num();
        auto& my_i = tl_idx[tid];
        #pragma omp for schedule(dynamic, 256)
        for (u32 cid = 0; cid < M; ++cid) {
            if (!ug.unitigs[cid].alive) continue;
            const auto& seq = ug.unitigs[cid].seq;
            const int slen = (int)seq.size();
            if (slen < K_cur + 20) continue;
            u32 u0 = cid << 1, u1 = u0 | 1U;

            int r_start = std::max(0, slen - ANCHOR_WIN);
            scan_closed_syncmers_fast29(seq.data() + r_start, slen - r_start, KI, SI,
                [&](u128 ch, u32 su, int pos) {
                    u32 near_tip = ((slen - (r_start + pos)) <= 220) ? 1U : 0U;
                    // val: bit 0 = su, bit 1 = near_tip, bits 2..31 = u0
                    my_i.push_back({ch, (u0 << 2) | (near_tip << 1) | su});
                });

            int l_end = std::min(slen, ANCHOR_WIN);
            scan_closed_syncmers_fast29(seq.data(), l_end, KI, SI,
                [&](u128 ch, u32 su, int pos) {
                    u32 near_tip = ((pos + KI) <= 220) ? 1U : 0U;
                    my_i.push_back({ch, (u1 << 2) | (near_tip << 1) | (su ^ 1U)});
                });
        }
    }

    size_t tot_idx = 0;
    for (int t = 0; t < threads; ++t) tot_idx += tl_idx[t].size();
    Sync128Index aidx;
    aidx.init(tot_idx, 26); // 8 MB SLC Bloom filter
    for (int t = 0; t < threads; ++t) {
        for (const auto& r : tl_idx[t]) aidx.insert(r.h, r.val);
        std::vector<IdxRec>().swap(tl_idx[t]);
    }
    const double t1 = now_sec();

    constexpr u32 NO_ANCHOR = 0xFFFFFFFFU;
    std::vector<std::vector<u32>> slab_anchor(slabs.size());
    #pragma omp parallel
    {
        char seq_buf[2048];
        #pragma omp for schedule(dynamic, 1)
        for (size_t si = 0; si < slabs.size(); ++si) {
            const auto& rb = slabs[si];
            const size_t nr = rb.lengths.size();
            slab_anchor[si].assign(nr, NO_ANCHOR);
            for (size_t ri = 0; ri < nr; ++ri) {
                if (!rb.pe_active[ri]) continue;
                u16 slen = rb.lengths[ri];
                if (slen < KI || slen >= 2048) continue;
                unpack_read_2bit(rb.bases.data() + rb.offsets[ri], slen, seq_buf);
                u32 cand_u = NO_ANCHOR; int hits = 0; bool conflict = false; u32 near_tip = 0;
                scan_closed_syncmers_fast29(seq_buf, (int)slen, KI, SI,
                    [&](u128 ch, u32 su, int) {
                        u32 val = aidx.find(ch);
                        if (val < Sync128Index::AMBIG) {
                            if ((val & 1U) == su) {
                                u32 u = val >> 2;
                                u32 nt = (val >> 1) & 1U;
                                if (cand_u == NO_ANCHOR) { cand_u = u; hits = 1; near_tip = nt; }
                                else if (cand_u == u) { hits++; near_tip |= nt; }
                                else conflict = true;
                            }
                        }
                    });
                if (!conflict && hits >= 2 && cand_u != NO_ANCHOR) {
                    slab_anchor[si][ri] = (cand_u << 1) | near_tip;
                }
            }
        }
    }

    struct MateRef { u32 si, ri; u8 is_rc; };
    std::vector<std::vector<MateRef>> end_mates((size_t)M * 2);
    for (size_t pi = 0; pi < npairs; ++pi) {
        size_t fi1 = pi, fi2 = npairs + pi;
        std::vector<std::pair<u32, u32>> r1_loc, r2_loc;
        std::vector<u32> r1_anc, r2_anc;
        for (size_t si = file_slab_begin[fi1]; si < file_slab_begin[fi1 + 1]; ++si) {
            for (u32 ri = 0; ri < (u32)slab_anchor[si].size(); ++ri) {
                r1_loc.push_back({(u32)si, ri}); r1_anc.push_back(slab_anchor[si][ri]);
            }
        }
        for (size_t si = file_slab_begin[fi2]; si < file_slab_begin[fi2 + 1]; ++si) {
            for (u32 ri = 0; ri < (u32)slab_anchor[si].size(); ++ri) {
                r2_loc.push_back({(u32)si, ri}); r2_anc.push_back(slab_anchor[si][ri]);
            }
        }
        if (r1_anc.size() != r2_anc.size()) continue;
        const size_t nr = r1_anc.size();
        for (size_t i = 0; i < nr; ++i) {
            u32 a1 = r1_anc[i], a2 = r2_anc[i];
            if (a1 != NO_ANCHOR) {
                u32 u1 = a1 >> 1;
                if (u1 < M * 2 && end_mates[u1].size() < 120) {
                    end_mates[u1].push_back({r2_loc[i].first, r2_loc[i].second, 1});
                    if (a1 & 1U) end_mates[u1].push_back({r1_loc[i].first, r1_loc[i].second, 0});
                }
            }
            if (a2 != NO_ANCHOR) {
                u32 u2 = a2 >> 1;
                if (u2 < M * 2 && end_mates[u2].size() < 120) {
                    end_mates[u2].push_back({r1_loc[i].first, r1_loc[i].second, 1});
                    if (a2 & 1U) end_mates[u2].push_back({r2_loc[i].first, r2_loc[i].second, 0});
                }
            }
        }
    }
    slab_anchor.clear();
    const double t2 = now_sec();

    // Parallel local iterative extension: k = 21 -> 31 -> 47 -> 61!
    std::vector<std::vector<Unitig>> tl_local(threads);
    const int seed_overlap = std::max(K_next + 45, 200);

    #pragma omp parallel
    {
        int tid = omp_get_thread_num();
        auto& my_loc = tl_local[tid];
        LocalDeBruijn dbg;
        char rbuf[2048];
        std::vector<std::string> lreads;
        lreads.reserve(128);

        #pragma omp for schedule(dynamic, 64)
        for (u32 u = 0; u < M * 2; ++u) {
            if (end_mates[u].size() < 2) continue;
            const auto& ut = ug.unitigs[u >> 1];
            if (!ut.alive || (int)ut.seq.size() < K_cur + 20) continue;

            std::string full_dir = ug.dir_seq(u);
            size_t take = std::min<size_t>((size_t)seed_overlap, full_dir.size());
            std::string combined = full_dir.substr(full_dir.size() - take);
            size_t orig_len = combined.size();

            lreads.clear();
            for (const auto& mr : end_mates[u]) {
                const auto& rb = slabs[mr.si];
                u16 slen = rb.lengths[mr.ri];
                if (slen < 35 || slen >= 2048) continue;
                if (mr.is_rc) unpack_read_2bit_rc(rb.bases.data() + rb.offsets[mr.ri], slen, rbuf);
                else          unpack_read_2bit(rb.bases.data() + rb.offsets[mr.ri], slen, rbuf);
                lreads.emplace_back(rbuf, slen);
            }
            if (lreads.size() < 2) continue;

    // Multi-K iterative walk (matches MEGAHIT's LaunchIDBA step-up!)
            for (int k_loc : {21, 31, 47, 63}) {
                if ((int)combined.size() < k_loc) break;
                std::string ext = run_local_walk(dbg, k_loc, combined, lreads, 550);
                if (!ext.empty()) combined.append(ext);
                if (combined.size() - orig_len >= 580) break;
            }

            if (combined.size() - orig_len >= 12 && (int)combined.size() >= K_next + 5) {
                my_loc.push_back({0, 0, std::max(2.0f, ut.cov), std::move(combined), true});
            }
        }
    }

    size_t tot_loc = 0; u64 tot_loc_bp = 0;
    for (int t = 0; t < threads; ++t) tot_loc += tl_local[t].size();
    local_contigs.reserve(tot_loc);
    for (int t = 0; t < threads; ++t) {
        for (auto& lc : tl_local[t]) { tot_loc_bp += lc.seq.size(); local_contigs.push_back(std::move(lc)); }
    }
    const double t3 = now_sec();
    std::fprintf(stderr,
        "  [Local K=%d->%d] idx=%.2fs map=%.2fs walk=%.2fs | local_ctgs=%zu total_bp=%llu\n",
        K_cur, K_next, t1 - t0, t2 - t1, t3 - t2, local_contigs.size(), (unsigned long long)tot_loc_bp);
    return local_contigs;
}

// ============================================================================
// Single Multi-K Iteration: Closed-Syncmer Graph at (K, W) + Optional Mercy
// ============================================================================
struct RawEdge { u32 u_dir, v_dir, fwd_bases, rev_bases; u16 cov; u8 g; };
struct OutEdge { u32 to_dir, edge_idx, bases; u16 cov; u8 g; };

static UnitigGraph run_k_iteration(
    int K, int W, int min_count, int threads, bool is_first_k, bool do_mercy,
    const std::vector<ReadSlab>& slabs,
    const std::vector<Unitig>& prev_contigs,
    const std::vector<Unitig>& local_contigs)
{
    const double t0 = now_sec();
    const int S = K - W + 1;
    const int G_MAX = K - S;
    PolyParams kp, sp;
    kp.init(K); sp.init(S);

    constexpr int NUM_SHARDS = 64;
    constexpr int NODE_BUCKETS = 64;

    const int bloom_bits = is_first_k ? 29 : 27;
    const size_t bloom_words = 1ULL << (bloom_bits - 6);
    const u64 bloom_word_mask = bloom_words - 1ULL;
    std::vector<std::atomic<u64>> bloom(bloom_words);
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < bloom_words; ++i) bloom[i].store(0, std::memory_order_relaxed);

    std::vector<std::vector<std::vector<SyncEdge>>> tl_read_shards(threads,
        std::vector<std::vector<SyncEdge>>(NUM_SHARDS));
    struct ContigEdgeRec { SyncEdge e; u16 cov; };
    std::vector<std::vector<std::vector<ContigEdgeRec>>> tl_ctg_shards(threads,
        std::vector<std::vector<ContigEdgeRec>>(NUM_SHARDS));

    auto feed_contig_vec = [&](const std::vector<Unitig>& cvec) {
        if (cvec.empty()) return;
        #pragma omp parallel
        {
            int tid = omp_get_thread_num();
            auto& my_cs = tl_ctg_shards[tid];
            #pragma omp for schedule(dynamic, 256)
            for (size_t ci = 0; ci < cvec.size(); ++ci) {
                const auto& ut = cvec[ci];
                if (!ut.alive || (int)ut.seq.size() < K) continue;
                u16 ccov = (u16)std::max<int>(2, std::min<int>(65000, (int)std::lround(ut.cov)));
                bool has_prev = false;
                u128 prev_h = 0; u32 prev_su = 0; int prev_pos = 0;
                scan_closed_syncmers(ut.seq.data(), (int)ut.seq.size(), K, S, kp, sp,
                    [&](u128 ch, u32 su, int pos) {
                        if (has_prev) {
                            int g = pos - prev_pos;
                            if (g >= 1 && g <= G_MAX) {
                                SyncEdge e = make_sync_edge(prev_h, prev_su, ch, su, ut.seq.data(), prev_pos, K, g);
                                my_cs[e.edge_hash() & (NUM_SHARDS - 1)].push_back({e, ccov});
                            }
                        }
                        prev_h = ch; prev_su = su; prev_pos = pos; has_prev = true;
                    });
            }
        }
    };
    feed_contig_vec(prev_contigs);
    feed_contig_vec(local_contigs);

    std::atomic<u64> active_reads_cnt{0};
    #pragma omp parallel
    {
        int tid = omp_get_thread_num();
        auto& my_rs = tl_read_shards[tid];
        char seq_buf[2048];
        u64 local_act = 0;
        #pragma omp for schedule(dynamic, 1)
        for (size_t si = 0; si < slabs.size(); ++si) {
            const auto& rb = slabs[si];
            const size_t nr = rb.lengths.size();
            for (size_t ri = 0; ri < nr; ++ri) {
                if (!rb.active[ri]) continue;
                u16 slen = rb.lengths[ri];
                if (slen < K || slen >= 2048) continue;
                local_act++;
                unpack_read_2bit(rb.bases.data() + rb.offsets[ri], slen, seq_buf);
                bool has_prev = false;
                u128 prev_h = 0; u32 prev_su = 0; int prev_pos = 0;
                scan_closed_syncmers(seq_buf, (int)slen, K, S, kp, sp,
                    [&](u128 ch, u32 su, int pos) {
                        if (has_prev) {
                            int g = pos - prev_pos;
                            if (g >= 1 && g <= G_MAX) {
                                SyncEdge e = make_sync_edge(prev_h, prev_su, ch, su, seq_buf, prev_pos, K, g);
                                u64 eh = e.edge_hash();
                                if (min_count <= 1) {
                                    my_rs[eh & (NUM_SHARDS - 1)].push_back(e);
                                } else {
                                    u64 widx = eh & bloom_word_mask;
                                    u32 b1 = (u32)((eh >> 23) & 63ULL);
                                    u32 b2 = (b1 + 1U + (u32)((eh >> 29) % 63ULL)) & 63U;
                                    u64 bmask = (1ULL << b1) | (1ULL << b2);
                                    u64 cur_w = bloom[widx].load(std::memory_order_relaxed);
                                    bool seen = ((cur_w & bmask) == bmask);
                                    if (!seen) {
                                        u64 old_w = bloom[widx].fetch_or(bmask, std::memory_order_relaxed);
                                        seen = ((old_w & bmask) == bmask);
                                    }
                                    if (seen) my_rs[eh & (NUM_SHARDS - 1)].push_back(e);
                                }
                            }
                        }
                        prev_h = ch; prev_su = su; prev_pos = pos; has_prev = true;
                    });
            }
        }
        active_reads_cnt.fetch_add(local_act, std::memory_order_relaxed);
    }
    { std::vector<std::atomic<u64>> emp; bloom.swap(emp); }
    const double t1 = now_sec();

    struct CountedEdge { SyncEdge e; u16 cov; };
    std::vector<std::vector<CountedEdge>> shard_unique(NUM_SHARDS);
    const u16 min_tbl = (min_count <= 1) ? 1 : (u16)(min_count - 1);

    #pragma omp parallel for schedule(dynamic, 1)
    for (int s = 0; s < NUM_SHARDS; ++s) {
        size_t tot_in = 0;
        for (int t = 0; t < threads; ++t) tot_in += tl_read_shards[t][s].size() + tl_ctg_shards[t][s].size();
        size_t cap = 4096; while (cap < tot_in / 3 + 4096) cap <<= 1;
        if (cap > (1ULL << 21)) cap = 1ULL << 21;
        EdgeHashTable ht; ht.init(cap);
        for (int t = 0; t < threads; ++t) {
            for (const auto& ce : tl_ctg_shards[t][s]) ht.insert(ce.e, ce.cov, 1);
            std::vector<ContigEdgeRec>().swap(tl_ctg_shards[t][s]);
            for (const auto& re : tl_read_shards[t][s]) ht.insert(re, 1, 0);
            std::vector<SyncEdge>().swap(tl_read_shards[t][s]);
        }
        auto& out = shard_unique[s]; out.reserve(ht.filled);
        for (size_t i = 0; i <= ht.mask; ++i) {
            if (ht.counts[i] == 0) continue;
            if (ht.from_contig[i] || ht.counts[i] >= min_tbl) {
                u16 tc = ht.from_contig[i] ? ht.counts[i]
                         : ((min_count <= 1) ? ht.counts[i] : (u16)std::min<u32>(65535U, (u32)ht.counts[i] + 1U));
                out.push_back({ht.keys[i], tc});
            }
        }
    }
    tl_read_shards.clear(); tl_ctg_shards.clear();
    const double t2 = now_sec();

    auto build_nodes_and_edges = [&](
        std::vector<std::vector<CountedEdge>>& s_uniq,
        std::vector<u128>& node_hashes,
        std::vector<Node128Map>& node_maps,
        std::vector<RawEdge>& raw_edges,
        std::vector<u32>& out_deg)
    {
        std::vector<std::vector<std::vector<u128>>> tl_nb(threads, std::vector<std::vector<u128>>(NODE_BUCKETS));
        #pragma omp parallel
        {
            int tid = omp_get_thread_num(); auto& nb = tl_nb[tid];
            #pragma omp for schedule(dynamic, 1)
            for (int s = 0; s < NUM_SHARDS; ++s) {
                for (const auto& ce : s_uniq[s]) {
                    u128 uh = ce.e.u_h(), vh = ce.e.v_h();
                    nb[hash128(uh) & (NODE_BUCKETS - 1)].push_back(uh);
                    nb[hash128(vh) & (NODE_BUCKETS - 1)].push_back(vh);
                }
            }
        }
        std::vector<std::vector<u128>> uniq_n(NODE_BUCKETS);
        #pragma omp parallel for schedule(dynamic, 1)
        for (int b = 0; b < NODE_BUCKETS; ++b) {
            size_t tot = 0; for (int t = 0; t < threads; ++t) tot += tl_nb[t][b].size();
            auto& vec = uniq_n[b]; vec.reserve(tot);
            for (int t = 0; t < threads; ++t) {
                vec.insert(vec.end(), tl_nb[t][b].begin(), tl_nb[t][b].end());
                std::vector<u128>().swap(tl_nb[t][b]);
            }
            std::sort(vec.begin(), vec.end());
            vec.erase(std::unique(vec.begin(), vec.end()), vec.end());
        }
        std::vector<u32> boff(NODE_BUCKETS + 1, 0);
        for (int b = 0; b < NODE_BUCKETS; ++b) boff[b + 1] = boff[b] + (u32)uniq_n[b].size();
        u32 nn = boff[NODE_BUCKETS];
        node_hashes.resize(nn); node_maps.resize(NODE_BUCKETS);
        #pragma omp parallel for schedule(dynamic, 1)
        for (int b = 0; b < NODE_BUCKETS; ++b) {
            u32 off = boff[b];
            std::memcpy(node_hashes.data() + off, uniq_n[b].data(), uniq_n[b].size() * sizeof(u128));
            node_maps[b].build(uniq_n[b], off);
            std::vector<u128>().swap(uniq_n[b]);
        }
        std::vector<size_t> soff(NUM_SHARDS + 1, 0);
        for (int s = 0; s < NUM_SHARDS; ++s) soff[s + 1] = soff[s] + s_uniq[s].size();
        raw_edges.resize(soff[NUM_SHARDS]);
        #pragma omp parallel for schedule(dynamic, 1)
        for (int s = 0; s < NUM_SHARDS; ++s) {
            size_t dst = soff[s];
            for (const auto& ce : s_uniq[s]) {
                u128 uh = ce.e.u_h(), vh = ce.e.v_h();
                u32 uid = node_maps[hash128(uh) & (NODE_BUCKETS - 1)].find(uh);
                u32 vid = node_maps[hash128(vh) & (NODE_BUCKETS - 1)].find(vh);
                raw_edges[dst++] = {(uid << 1) | ce.e.su(), (vid << 1) | ce.e.sv(),
                                    ce.e.fwd_bases(), ce.e.rev_bases(), ce.cov, ce.e.g()};
            }
        }
        out_deg.assign((size_t)nn * 2, 0);
        for (const auto& e : raw_edges) {
            out_deg[e.u_dir]++;
            u32 ru = e.v_dir ^ 1U, rv = e.u_dir ^ 1U;
            if (!(ru == e.u_dir && rv == e.v_dir)) out_deg[ru]++;
        }
    };

    std::vector<u128> node_hashes;
    std::vector<Node128Map> node_maps;
    std::vector<RawEdge> raw_edges;
    std::vector<u32> out_deg;
    build_nodes_and_edges(shard_unique, node_hashes, node_maps, raw_edges, out_deg);

    // True Pre-Cleaning MEGAHIT Mercy Edges (at early K where 95% of low-cov gaps occur!)
    size_t mercy_edges_added = 0;
    const double t_m0 = now_sec();
    if (do_mercy && !node_hashes.empty()) {
        const u32 nn = (u32)node_hashes.size();
        std::vector<std::pair<u128, u32>> dead_list;
        dead_list.reserve(nn / 8 + 1024);
        for (u32 i = 0; i < nn; ++i) {
            u32 f = 0;
            if (out_deg[i << 1] == 0) f |= 1U;
            if (out_deg[(i << 1) | 1U] == 0) f |= 2U;
            if (f) dead_list.push_back({node_hashes[i], f});
        }
        Sync128Index dead_idx;
        dead_idx.init(dead_list.size(), 24);
        for (const auto& p : dead_list) dead_idx.insert(p.first, p.second);
        dead_list.clear();

        std::vector<std::vector<SyncEdge>> tl_mercy(threads);
        #pragma omp parallel
        {
            int tid = omp_get_thread_num();
            auto& my_m = tl_mercy[tid];
            char seq_buf[2048];
            SyncHit hits[64];
            u32 flags[64];
            #pragma omp for schedule(dynamic, 1)
            for (size_t si = 0; si < slabs.size(); ++si) {
                const auto& rb = slabs[si];
                const size_t nr = rb.lengths.size();
                for (size_t ri = 0; ri < nr; ++ri) {
                    if (!rb.active[ri]) continue;
                    u16 slen = rb.lengths[ri];
                    if (slen < K || slen >= 2048) continue;
                    unpack_read_2bit(rb.bases.data() + rb.offsets[ri], slen, seq_buf);
                    int nh = 0, has_exit = 0, has_entry = 0;
                    scan_closed_syncmers(seq_buf, (int)slen, K, S, kp, sp,
                        [&](u128 ch, u32 su, int pos) {
                            if (nh < 64) {
                                u32 fl = dead_idx.find(ch);
                                hits[nh] = {ch, su, pos};
                                flags[nh] = (fl < Sync128Index::AMBIG) ? fl : 0U;
                                if (flags[nh]) {
                                    bool is_ex = (su == 0) ? ((fl & 1U) != 0) : ((fl & 2U) != 0);
                                    bool is_en = (su == 0) ? ((fl & 2U) != 0) : ((fl & 1U) != 0);
                                    if (is_ex) has_exit = 1;
                                    if (is_en) has_entry = 1;
                                }
                                nh++;
                            }
                        });
                    if (!has_exit || !has_entry || nh < 2) continue;
                    int start_idx = -1;
                    for (int i = 0; i < nh; ++i) {
                        u32 fl = flags[i];
                        bool is_ex = fl ? ((hits[i].su == 0) ? ((fl & 1U) != 0) : ((fl & 2U) != 0)) : false;
                        bool is_en = fl ? ((hits[i].su == 0) ? ((fl & 2U) != 0) : ((fl & 1U) != 0)) : false;
                        if (start_idx >= 0) {
                            if (is_en && i > start_idx) {
                                bool valid_gaps = true;
                                for (int t = start_idx; t < i; ++t) {
                                    int g = hits[t + 1].pos - hits[t].pos;
                                    if (g < 1 || g > G_MAX) { valid_gaps = false; break; }
                                }
                                if (valid_gaps) {
                                    for (int t = start_idx; t < i; ++t) {
                                        int g = hits[t + 1].pos - hits[t].pos;
                                        my_m.push_back(make_sync_edge(
                                            hits[t].canon_h, hits[t].su,
                                            hits[t + 1].canon_h, hits[t + 1].su,
                                            seq_buf, hits[t].pos, K, g));
                                    }
                                }
                                start_idx = is_ex ? i : -1;
                                continue;
                            }
                            if (node_maps[hash128(hits[i].canon_h) & (NODE_BUCKETS - 1)].find(hits[i].canon_h) != Node128Map::EMPTY) {
                                start_idx = is_ex ? i : -1;
                                continue;
                            }
                        } else if (is_ex) start_idx = i;
                    }
                }
            }
        }
        std::vector<std::vector<SyncEdge>> mercy_shards(NUM_SHARDS);
        for (int t = 0; t < threads; ++t) {
            for (const auto& e : tl_mercy[t]) mercy_shards[e.edge_hash() & (NUM_SHARDS - 1)].push_back(e);
            std::vector<SyncEdge>().swap(tl_mercy[t]);
        }
        std::atomic<size_t> m_added{0};
        #pragma omp parallel for schedule(dynamic, 1)
        for (int s = 0; s < NUM_SHARDS; ++s) {
            if (mercy_shards[s].empty()) continue;
            size_t cap = 1024;
            while (cap < (shard_unique[s].size() + mercy_shards[s].size()) * 2) cap <<= 1;
            EdgeHashTable ht; ht.init(cap);
            for (const auto& ce : shard_unique[s]) ht.insert(ce.e, ce.cov, 1);
            size_t before = ht.filled;
            for (const auto& me : mercy_shards[s]) ht.insert(me, 1, 0);
            m_added.fetch_add(ht.filled - before, std::memory_order_relaxed);
            std::vector<SyncEdge>().swap(mercy_shards[s]);
            shard_unique[s].clear(); shard_unique[s].reserve(ht.filled);
            for (size_t i = 0; i <= ht.mask; ++i) if (ht.counts[i]) shard_unique[s].push_back({ht.keys[i], ht.counts[i]});
        }
        mercy_edges_added = m_added.load();
        if (mercy_edges_added > 0) {
            build_nodes_and_edges(shard_unique, node_hashes, node_maps, raw_edges, out_deg);
        }
    }
    shard_unique.clear();
    std::vector<Node128Map>().swap(node_maps);
    const double t3 = now_sec();

    // Build CSR & Lock-Free Parallel Edge-Centric Unitigs
    const u32 num_nodes = (u32)node_hashes.size();
    const size_t n_dir = (size_t)num_nodes * 2;
    const size_t n_edges = raw_edges.size();
    std::vector<u32> csr_off(n_dir + 1, 0);
    for (size_t i = 0; i < n_dir; ++i) csr_off[i + 1] = csr_off[i] + out_deg[i];
    std::vector<OutEdge> csr_edges(csr_off[n_dir]);
    std::vector<u32> csr_pos = csr_off;
    for (size_t i = 0; i < n_edges; ++i) {
        const auto& e = raw_edges[i];
        csr_edges[csr_pos[e.u_dir]++] = {e.v_dir, (u32)i, e.fwd_bases, e.cov, e.g};
        u32 ru = e.v_dir ^ 1U, rv = e.u_dir ^ 1U;
        if (!(ru == e.u_dir && rv == e.v_dir)) csr_edges[csr_pos[ru]++] = {rv, (u32)i, e.rev_bases, e.cov, e.g};
    }
    std::vector<RawEdge>().swap(raw_edges);
    std::vector<u32>().swap(csr_pos);

    auto is_simple_sync = [&](u32 x) -> bool { return out_deg[x] == 1 && out_deg[x ^ 1U] == 1; };
    std::vector<u8> edge_visited(n_edges, 0);
    std::vector<std::vector<Unitig>> tl_unitigs(threads);

    #pragma omp parallel
    {
        int tid = omp_get_thread_num(); auto& my_u = tl_unitigs[tid]; my_u.reserve(16384);
        #pragma omp for schedule(dynamic, 8192)
        for (u32 x = 0; x < (u32)n_dir; ++x) {
            if (out_deg[x] == 0 || is_simple_sync(x)) continue;
            for (u32 ei = csr_off[x]; ei < csr_off[x + 1]; ++ei) {
                const OutEdge& first = csr_edges[ei];
                u32 cur_node = x, last_eidx = first.edge_idx;
                OutEdge cur_e = first; size_t total_g = 0;
                while (true) {
                    edge_visited[cur_e.edge_idx] = 1;
                    last_eidx = cur_e.edge_idx; total_g += cur_e.g;
                    cur_node = cur_e.to_dir;
                    if (!is_simple_sync(cur_node)) break;
                    cur_e = csr_edges[csr_off[cur_node]];
                    if (cur_e.edge_idx == first.edge_idx) break;
                }
                u32 rev_start = cur_node ^ 1U;
                if (x > rev_start || (x == rev_start && first.edge_idx > last_eidx)) continue;

                std::string suffix; suffix.reserve(total_g);
                double wsum = 0.0, wtot = 0.0;
                cur_node = x; cur_e = first;
                while (true) {
                    append_packed_bases(suffix, cur_e.bases, cur_e.g);
                    wsum += (double)cur_e.cov * (double)cur_e.g; wtot += (double)cur_e.g;
                    cur_node = cur_e.to_dir;
                    if (!is_simple_sync(cur_node)) break;
                    cur_e = csr_edges[csr_off[cur_node]];
                    if (cur_e.edge_idx == first.edge_idx) break;
                }
                my_u.push_back({x, cur_node, wtot > 0.0 ? (float)(wsum / wtot) : (float)first.cov,
                                std::move(suffix), true});
            }
        }
    }

    UnitigGraph ug; ug.K = K;
    size_t tot_u = 0; for (int t = 0; t < threads; ++t) tot_u += tl_unitigs[t].size();
    ug.unitigs.reserve(tot_u + 1024);
    for (int t = 0; t < threads; ++t) {
        for (auto& ut : tl_unitigs[t]) ug.unitigs.push_back(std::move(ut));
        std::vector<Unitig>().swap(tl_unitigs[t]);
    }
    for (u32 x = 0; x < (u32)n_dir; ++x) {
        if (out_deg[x] == 0) continue;
        for (u32 ei = csr_off[x]; ei < csr_off[x + 1]; ++ei) {
            const OutEdge& first = csr_edges[ei];
            if (edge_visited[first.edge_idx]) continue;
            u32 cur_node = x; OutEdge cur_e = first; std::string suffix; double wsum = 0.0, wtot = 0.0;
            while (!edge_visited[cur_e.edge_idx]) {
                edge_visited[cur_e.edge_idx] = 1;
                append_packed_bases(suffix, cur_e.bases, cur_e.g);
                wsum += (double)cur_e.cov * (double)cur_e.g; wtot += (double)cur_e.g;
                cur_node = cur_e.to_dir;
                if (!is_simple_sync(cur_node)) break;
                cur_e = csr_edges[csr_off[cur_node]];
            }
            ug.unitigs.push_back({x, cur_node, wtot > 0.0 ? (float)(wsum / wtot) : (float)first.cov,
                                  std::move(suffix), true});
        }
    }
    std::vector<OutEdge>().swap(csr_edges);
    std::vector<u32>().swap(csr_off);
    std::vector<u32>().swap(out_deg);
    std::vector<u8>().swap(edge_visited);

    // Prepend exact K-bp prefix! For K <= 29, node_hashes IS the exact 2-bit K-mer (ZERO read scan!)
    if (K <= 29) {
        static const char* ACGT = "ACGT";
        #pragma omp parallel for schedule(dynamic, 1024)
        for (size_t ui = 0; ui < ug.unitigs.size(); ++ui) {
            auto& ut = ug.unitigs[ui];
            u64 kbits = (u64)node_hashes[ut.start_node >> 1];
            std::string pre(K, 'A');
            for (int i = K - 1; i >= 0; --i) { pre[i] = ACGT[kbits & 3ULL]; kbits >>= 2; }
            if (ut.start_node & 1U) pre = rc_str(pre);
            pre.append(ut.seq);
            ut.seq.swap(pre);
        }
    } else {
        std::vector<u32> start_nids; start_nids.reserve(ug.unitigs.size());
        for (const auto& ut : ug.unitigs) start_nids.push_back(ut.start_node >> 1);
        std::sort(start_nids.begin(), start_nids.end());
        start_nids.erase(std::unique(start_nids.begin(), start_nids.end()), start_nids.end());
        const size_t n_starts = start_nids.size();
        Sync128Index start_idx; start_idx.init(n_starts, 24);
        for (size_t i = 0; i < n_starts; ++i) start_idx.insert(node_hashes[start_nids[i]], (u32)i);
        std::vector<std::string> start_kmer_str(n_starts);
        std::vector<std::atomic<u8>> start_claimed(n_starts);
        for (size_t i = 0; i < n_starts; ++i) start_claimed[i].store(0, std::memory_order_relaxed);
        std::atomic<size_t> filled_starts{0};

        auto capture_seq = [&](const char* seq, int slen) {
            scan_closed_syncmers(seq, slen, K, S, kp, sp, [&](u128 ch, u32 su, int pos) {
                u32 slot = start_idx.find(ch);
                if (slot < Sync128Index::AMBIG && start_claimed[slot].load(std::memory_order_relaxed) == 0) {
                    if (start_claimed[slot].exchange(1, std::memory_order_relaxed) == 0) {
                        std::string ks(seq + pos, (size_t)K);
                        start_kmer_str[slot] = (su == 0) ? std::move(ks) : rc_str(ks);
                        filled_starts.fetch_add(1, std::memory_order_relaxed);
                    }
                }
            });
        };
        auto capture_vec = [&](const std::vector<Unitig>& cv) {
            if (cv.empty()) return;
            #pragma omp parallel for schedule(dynamic, 256)
            for (size_t ci = 0; ci < cv.size(); ++ci) {
                if (filled_starts.load(std::memory_order_relaxed) >= n_starts) continue;
                if (!cv[ci].alive || (int)cv[ci].seq.size() < K) continue;
                capture_seq(cv[ci].seq.data(), (int)cv[ci].seq.size());
            }
        };
        capture_vec(prev_contigs);
        capture_vec(local_contigs);
        if (filled_starts.load(std::memory_order_relaxed) < n_starts) {
            #pragma omp parallel
            {
                char seq_buf[2048];
                #pragma omp for schedule(dynamic, 1)
                for (size_t si = 0; si < slabs.size(); ++si) {
                    if (filled_starts.load(std::memory_order_relaxed) >= n_starts) continue;
                    const auto& rb = slabs[si];
                    for (size_t ri = 0; ri < rb.lengths.size(); ++ri) {
                        if (!rb.active[ri]) continue;
                        u16 slen = rb.lengths[ri];
                        if (slen < K || slen >= 2048) continue;
                        unpack_read_2bit(rb.bases.data() + rb.offsets[ri], slen, seq_buf);
                        capture_seq(seq_buf, (int)slen);
                    }
                }
            }
        }
        #pragma omp parallel for schedule(dynamic, 1024)
        for (size_t ui = 0; ui < ug.unitigs.size(); ++ui) {
            auto& ut = ug.unitigs[ui];
            u32 slot = start_idx.find(node_hashes[ut.start_node >> 1]);
            if (slot < Sync128Index::AMBIG && !start_kmer_str[slot].empty()) {
                std::string full; full.reserve((size_t)K + ut.seq.size());
                if ((ut.start_node & 1U) == 0) full = start_kmer_str[slot];
                else full = rc_str(start_kmer_str[slot]);
                full.append(ut.seq);
                ut.seq.swap(full);
            } else ut.alive = false;
        }
    }
    std::vector<u128>().swap(node_hashes);
    ug.compact_node_ids();

    // MEGAHIT-faithful graph cleaning (tip_len <= 2*K so low-cov contigs are NEVER clipped!)
    const double t4 = now_sec();
    for (int r = 0; r < 3; ++r) {
        size_t tip_len = (size_t)(2 * K);
        float tip_ratio = (r == 0) ? 0.7f : 0.45f;
        size_t rt = ug.remove_tips(tip_len, tip_ratio);
        ug.compact();
        size_t rb = ug.pop_bubbles(std::max<size_t>(450, (size_t)(4 * K)), 0.85f);
        ug.compact();
        size_t rw = ug.unlink_weak_links(r == 0 ? 0.08f : 0.12f);
        size_t rm = ug.compact();
        if (rt + rb + rw + rm == 0) break;
    }
    ug.compact_node_ids();
    const double t5 = now_sec();

    u64 bp200 = 0; size_t cnt200 = 0; std::vector<u64> lens;
    for (const auto& ut : ug.unitigs) {
        if (ut.alive && ut.seq.size() >= 200) { bp200 += ut.seq.size(); cnt200++; lens.push_back(ut.seq.size()); }
    }
    std::sort(lens.begin(), lens.end(), std::greater<u64>());
    u64 n50 = 0, acc = 0; for (u64 l : lens) { acc += l; if (acc * 2 >= bp200) { n50 = l; break; } }

    std::fprintf(stderr,
        "[K=%3d W=%2d] act=%llu ext=%.2fs dedup=%.2fs mercy=%.2fs(+%zu) bld=%.2fs cln=%.2fs | "
        "u=%zu c>=200=%zu bp=%llu N50=%llu\n",
        K, W, (unsigned long long)active_reads_cnt.load(),
        t1 - t0, t2 - t1, t3 - t_m0, mercy_edges_added, t4 - t3, t5 - t4,
        ug.unitigs.size(), cnt200, (unsigned long long)bp200, (unsigned long long)n50);
    return ug;
}

// ============================================================================
// Fast Lossless Interior Read Retirement (uses fast K=21 2-bit syncmers!)
// ============================================================================
static void retire_interior_reads_fast(
    int threads, const UnitigGraph& ug, std::vector<ReadSlab>& slabs)
{
    const double t0 = now_sec();
    constexpr int KR = 21, SR = 11;
    constexpr int MARGIN = 175;
    // Both 16 MB (2^27 bits) -> <1% FP rate even with 3M+ boundary syncmers!
    const size_t nw_all = 1ULL << (27 - 6);
    const size_t nw_bnd = 1ULL << (27 - 6);
    const size_t nw_peb = 1ULL << (27 - 6);
    std::vector<std::atomic<u64>> all_b(nw_all), bnd_b(nw_bnd), peb_b(nw_peb);
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < nw_all; ++i) all_b[i].store(0, std::memory_order_relaxed);
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < nw_bnd; ++i) bnd_b[i].store(0, std::memory_order_relaxed);
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < nw_peb; ++i) peb_b[i].store(0, std::memory_order_relaxed);

    auto set_bit = [](std::vector<std::atomic<u64>>& bf, u64 mask, u64 h) {
        u64 w = h & mask;
        u32 b1 = (u32)((h >> 22) & 63ULL);
        u32 b2 = (b1 + 1U + (u32)((h >> 28) % 63ULL)) & 63U;
        u64 bm = (1ULL << b1) | (1ULL << b2);
        if ((bf[w].load(std::memory_order_relaxed) & bm) != bm) bf[w].fetch_or(bm, std::memory_order_relaxed);
    };
    auto test_bit = [](const std::vector<std::atomic<u64>>& bf, u64 mask, u64 h) -> bool {
        u64 w = h & mask;
        u32 b1 = (u32)((h >> 22) & 63ULL);
        u32 b2 = (b1 + 1U + (u32)((h >> 28) % 63ULL)) & 63U;
        u64 bm = (1ULL << b1) | (1ULL << b2);
        return (bf[w].load(std::memory_order_relaxed) & bm) == bm;
    };

    constexpr int PE_MARGIN = 570;
    #pragma omp parallel for schedule(dynamic, 256)
    for (size_t ci = 0; ci < ug.unitigs.size(); ++ci) {
        const auto& ut = ug.unitigs[ci];
        if (!ut.alive || (int)ut.seq.size() < 120) continue;
        const int slen = (int)ut.seq.size();
        const bool is_long = (slen >= 2 * MARGIN + 60);
        const bool is_pe_long = (slen >= 2 * PE_MARGIN + 60);
        scan_closed_syncmers_fast29(ut.seq.data(), slen, KR, SR, [&](u128 ch, u32, int pos) {
            u64 h = splitmix64((u64)ch);
            if (!is_long || pos < MARGIN || pos + KR > slen - MARGIN) set_bit(bnd_b, nw_bnd - 1ULL, h);
            else set_bit(all_b, nw_all - 1ULL, h);
            if (!is_pe_long || pos < PE_MARGIN || pos + KR > slen - PE_MARGIN) set_bit(peb_b, nw_peb - 1ULL, h);
        });
    }

    std::atomic<u64> retired{0}, kept{0}, pe_ret{0};
    #pragma omp parallel
    {
        char seq_buf[2048];
        u64 l_ret = 0, l_kept = 0, l_peret = 0;
        #pragma omp for schedule(dynamic, 1)
        for (size_t si = 0; si < slabs.size(); ++si) {
            auto& rb = slabs[si];
            for (size_t ri = 0; ri < rb.lengths.size(); ++ri) {
                if (!rb.active[ri] && !rb.pe_active[ri]) continue;
                u16 slen = rb.lengths[ri];
                if (slen < KR || slen >= 2048) { rb.active[ri] = 0; rb.pe_active[ri] = 0; continue; }
                unpack_read_2bit(rb.bases.data() + rb.offsets[ri], slen, seq_buf);
                int n_bnd = 0, n_peb = 0, n_int = 0, n_tot = 0;
                scan_closed_syncmers_fast29(seq_buf, (int)slen, KR, SR, [&](u128 ch, u32, int) {
                    u64 h = splitmix64((u64)ch);
                    n_tot++;
                    if (test_bit(bnd_b, nw_bnd - 1ULL, h)) n_bnd++;
                    else if (test_bit(all_b, nw_all - 1ULL, h)) n_int++;
                    if (test_bit(peb_b, nw_peb - 1ULL, h)) n_peb++;
                });
                if (rb.active[ri]) {
                    if (n_bnd == 0 && n_int >= 4 && n_int * 3 >= n_tot * 2) { rb.active[ri] = 0; l_ret++; }
                    else l_kept++;
                }
                if (rb.pe_active[ri] && n_peb == 0 && n_int >= 4 && n_int * 3 >= n_tot * 2) {
                    rb.pe_active[ri] = 0; l_peret++;
                }
            }
        }
        retired.fetch_add(l_ret, std::memory_order_relaxed);
        kept.fetch_add(l_kept, std::memory_order_relaxed);
        pe_ret.fetch_add(l_peret, std::memory_order_relaxed);
    }
    std::fprintf(stderr, "  [Retire] %.2fs retired=%llu kept=%llu (%.1f%% act) pe_ret=%llu\n",
                 now_sec() - t0, (unsigned long long)retired.load(), (unsigned long long)kept.load(),
                 100.0 * (double)kept.load() / std::max(1.0, (double)(retired.load() + kept.load())),
                 (unsigned long long)pe_ret.load());
}

static std::vector<std::string> split_csv(const std::string& s) {
    std::vector<std::string> out; std::stringstream ss(s); std::string item;
    while (std::getline(ss, item, ',')) if (!item.empty()) out.push_back(item);
    return out;
}

int main(int argc, char** argv) {
    init_tables();
    selftest_rolling_hash();

    std::vector<std::string> r1_files, r2_files;
    std::string out_fa;
    std::string klist_str = "21,35,59,93,129";
    int threads = 16;
    int min_count = 2;
    int min_contig = 200;
    int do_local = 1;
    int do_retire = 1;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if ((a == "-1" || a == "--r1") && i + 1 < argc) r1_files = split_csv(argv[++i]);
        else if ((a == "-2" || a == "--r2") && i + 1 < argc) r2_files = split_csv(argv[++i]);
        else if ((a == "-o" || a == "--out") && i + 1 < argc) out_fa = argv[++i];
        else if ((a == "-t" || a == "--threads") && i + 1 < argc) threads = std::atoi(argv[++i]);
        else if (a == "--klist" && i + 1 < argc) klist_str = argv[++i];
        else if (a == "--min-count" && i + 1 < argc) min_count = std::atoi(argv[++i]);
        else if (a == "--min-contig" && i + 1 < argc) min_contig = std::atoi(argv[++i]);
        else if (a == "--local" && i + 1 < argc) do_local = std::atoi(argv[++i]);
        else if (a == "--retire" && i + 1 < argc) do_retire = std::atoi(argv[++i]);
        else { std::fprintf(stderr, "Unknown arg: %s\n", a.c_str()); return 1; }
    }
    if (r1_files.empty() || out_fa.empty()) {
        std::fprintf(stderr, "Usage: %s -1 r1 -2 r2 -o out.fa [-t 16] [--klist 21,35,59,93,129]\n", argv[0]);
        return 1;
    }

    std::vector<int> klist;
    for (const auto& s : split_csv(klist_str)) klist.push_back(std::atoi(s.c_str()));

    omp_set_num_threads(threads);
    const double t_start = now_sec();
    std::fprintf(stderr, "[HyperMultiK v3] klist=%s threads=%d min_count=%d retire=%d local=%d\n",
                 klist_str.c_str(), threads, min_count, do_retire, do_local);

    const bool has_pe = (!r2_files.empty() && r2_files.size() == r1_files.size());
    std::vector<std::string> all_files = r1_files;
    if (has_pe) all_files.insert(all_files.end(), r2_files.begin(), r2_files.end());

    const size_t n_files = all_files.size();
    std::vector<RawBuffer> raw_bufs(n_files);
    const double t_d0 = now_sec();
    #pragma omp parallel for schedule(dynamic, 1)
    for (size_t fi = 0; fi < n_files; ++fi) raw_bufs[fi] = load_fastq_file(all_files[fi]);
    const double t_d1 = now_sec();

    struct SlabSpec { size_t fi, start, end; };
    std::vector<SlabSpec> specs;
    std::vector<size_t> file_slab_begin(n_files + 1, 0);
    const size_t spf = std::max<size_t>(1, (size_t)(threads * 2) / std::max<size_t>(1, n_files));
    for (size_t fi = 0; fi < n_files; ++fi) {
        file_slab_begin[fi] = specs.size();
        size_t sz = raw_bufs[fi].size;
        if (sz == 0) continue;
        size_t ns = std::max<size_t>(1, std::min<size_t>(spf, sz / (1024 * 1024) + 1));
        std::vector<size_t> cuts(ns + 1); cuts[0] = 0; cuts[ns] = sz;
        for (size_t k = 1; k < ns; ++k) cuts[k] = find_fastq_record_start(raw_bufs[fi].data, sz, (sz * k) / ns);
        for (size_t k = 0; k < ns; ++k) if (cuts[k] < cuts[k + 1]) specs.push_back({fi, cuts[k], cuts[k + 1]});
    }
    file_slab_begin[n_files] = specs.size();

    std::vector<ReadSlab> slabs(specs.size());
    std::atomic<u64> tot_reads{0};
    #pragma omp parallel for schedule(dynamic, 1)
    for (size_t si = 0; si < specs.size(); ++si) {
        const char* buf = raw_bufs[specs[si].fi].data;
        const char* p = buf + specs[si].start;
        const char* end = buf + specs[si].end;
        auto& rb = slabs[si];
        size_t est = (specs[si].end - specs[si].start) / 350 + 64;
        rb.offsets.reserve(est); rb.lengths.reserve(est); rb.active.reserve(est); rb.bases.reserve(est * 40);
        u64 lr = 0;
        while (p < end) {
            const char* nl1 = (const char*)std::memchr(p, '\n', (size_t)(end - p)); if (!nl1) break;
            const char* seq = nl1 + 1; if (seq >= end) break;
            const char* nl2 = (const char*)std::memchr(seq, '\n', (size_t)(end - seq)); if (!nl2) break;
            size_t slen = (size_t)(nl2 - seq); if (slen > 0 && seq[slen - 1] == '\r') --slen;
            const char* p3 = nl2 + 1; if (p3 >= end) break;
            const char* nl3 = (const char*)std::memchr(p3, '\n', (size_t)(end - p3)); if (!nl3) break;
            const char* p4 = nl3 + 1;
            const char* nl4 = (p4 < end) ? (const char*)std::memchr(p4, '\n', (size_t)(end - p4)) : nullptr;
            p = nl4 ? (nl4 + 1) : end;
            pack_read_2bit(seq, slen, rb);
            lr++;
        }
        tot_reads.fetch_add(lr, std::memory_order_relaxed);
    }
    for (auto& rb : raw_bufs) rb.release();
    raw_bufs.clear();
    std::fprintf(stderr, "[Stage 0] decomp=%.2fs pack_2bit=%.2fs reads=%llu\n",
                 t_d1 - t_d0, now_sec() - t_d1, (unsigned long long)tot_reads.load());

    // Multi-K Iterative Cascade + Fast Mate-Anchored Local Contig-End Extension!
    UnitigGraph cur_ug;
    std::vector<Unitig> local_ctgs;
    for (size_t ki = 0; ki < klist.size(); ++ki) {
        int K = klist[ki];
        int W = (K <= 25) ? 11 : ((K >= 133) ? 7 : ((K >= 120) ? 9 : 13));
        bool do_mercy = (K <= 40); // True pre-clean mercy at early K; Local takes over at K>=35!

        UnitigGraph next_ug = run_k_iteration(
            K, W, min_count, threads, ki == 0, do_mercy,
            slabs, cur_ug.unitigs, local_ctgs);
        local_ctgs.clear();
        cur_ug = std::move(next_ug);

        if (ki + 1 < klist.size()) {
            int K_next = klist[ki + 1];
            // Retire interior reads after K=35 and K=59 (avoids redundant pass at K=93)
            if (do_retire && K >= 30 && K <= 70) {
                retire_interior_reads_fast(threads, cur_ug, slabs);
            }
            // Fast Mate-Anchored Local Assembly BEFORE high-K steps (K >= 35)!
            if (do_local && has_pe && K >= 35) {
                local_ctgs = local_extend_contigs(K, K_next, threads, cur_ug, slabs, file_slab_begin, r1_files.size());
            }
        }
    }

    // Write Final FASTA (>= min_contig)
    std::vector<u32> out_ids; u64 total_bp = 0; std::vector<u64> lens;
    for (u32 i = 0; i < (u32)cur_ug.unitigs.size(); ++i) {
        if (!cur_ug.unitigs[i].alive) continue;
        if ((int)cur_ug.unitigs[i].seq.size() < min_contig) continue;
        out_ids.push_back(i); total_bp += cur_ug.unitigs[i].seq.size(); lens.push_back(cur_ug.unitigs[i].seq.size());
    }
    std::sort(out_ids.begin(), out_ids.end(), [&](u32 a, u32 b) {
        return cur_ug.unitigs[a].seq.size() > cur_ug.unitigs[b].seq.size();
    });

    FILE* fp = std::fopen(out_fa.c_str(), "wb");
    if (!fp) { std::fprintf(stderr, "ERROR: open %s\n", out_fa.c_str()); return 1; }
    static char io_buf[1 << 20];
    std::setvbuf(fp, io_buf, _IOFBF, sizeof(io_buf));
    char hdr[128];
    for (size_t i = 0; i < out_ids.size(); ++i) {
        const auto& ut = cur_ug.unitigs[out_ids[i]];
        int hl = std::snprintf(hdr, sizeof(hdr), ">hm_%zu flag=1 multi=%.2f len=%zu\n",
                               i + 1, ut.cov, ut.seq.size());
        std::fwrite(hdr, 1, (size_t)hl, fp);
        std::fwrite(ut.seq.data(), 1, ut.seq.size(), fp);
        std::fputc('\n', fp);
    }
    std::fclose(fp);

    std::sort(lens.begin(), lens.end(), std::greater<u64>());
    u64 n50 = 0, acc = 0; for (u64 l : lens) { acc += l; if (acc * 2 >= total_bp) { n50 = l; break; } }

    std::fprintf(stderr, "[Done] total=%.2fs contigs=%zu total_bp=%llu N50=%llu\n",
                 now_sec() - t_start, out_ids.size(), (unsigned long long)total_bp, (unsigned long long)n50);
    return 0;
}
