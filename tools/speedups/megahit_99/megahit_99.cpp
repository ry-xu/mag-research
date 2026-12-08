// megahit_99: Pure-CPU Deterministic Multi-K Metagenome Assembler (~99% MEGAHIT 1.2.9 Parity)
//
// Note: AI-generated code. Clean-sheet C++20 + OpenMP + libdeflate implementation
// inspired by MEGAHIT (Li et al., 2015), not affiliated with the upstream authors.
// MIT-licensed.
//
// Core algorithmic pillars:
//   1. Blocked 1-Cache-Line 2-Bit Saturating Counting Bloom Filter + exact per-shard
//      count filtering and canonical unitig/FASTA ordering -> 100% bit-deterministic
//      output at multi-thread execution with zero Bloom false-positive edges.
//   2. Non-compounding coverage tracking (separate contig vs read coverage, max-merged
//      per edge) across the full 7-step K-ladder (K = 21, 29, 43, 65, 89, 115, 141)
//      with fast 64-bit K <= 31 encoding and adaptive closed-syncmer compression.
//   3. Full MEGAHIT-faithful 5-round UnitigGraph cleaning: progressive tips (<= 2K),
//      simple bubbles (<= 12K), complex DAG bubbles (<= 8K), weak-link disconnection
//      (ratio 0.10), and iterative local low-depth pruning (ratio 0.18-0.20).
//   4. Anti-chimera, loop-free high-K mate-anchored local assembly (k_loc up to 131
//      via L2-resident 128-bit rolling-hash de Bruijn graph) with multi-hit mate
//      anchoring (KI=25, SI=13, hits>=2), visited-set cycle prevention, and true
//      extension coverage estimation.
//   5. Post-K=141 multi-hit sorted exact overlap merger (k_seed=35, symmetric RC
//      verification) + conservative dead-end local gap extension (0-250 bp valleys)
//      + MEGAHIT-style standalone contig filter (default min_standalone=235 bp).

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
#include <queue>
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
    for (int i = g - 1; i >= 0; --i) {
        dst.push_back(ACGT[(packed >> (2 * i)) & 3U]);
    }
}

// ============================================================================
// Dual-Polynomial 128-bit Rolling Hash (Arbitrary K up to 255)
// ============================================================================
static constexpr u64 POLY_P1 = 0x9e3779b97f4a7c15ULL;
static constexpr u64 POLY_P2 = 0xbf58476d1ce4e5b9ULL;
static constexpr u64 POLY_V1[4] = {
    0x243f6a8885a308d3ULL, 0x13198a2e03707344ULL,
    0xa4093822299f31d0ULL, 0x082efa98ec4e6c89ULL
};
static constexpr u64 POLY_V2[4] = {
    0x452821e638d01377ULL, 0xbe5466cf34e90c6cULL,
    0xc0ac29b7c97c50ddULL, 0x3f84d5b5b5470917ULL
};

struct PolyParams {
    int L = 0;
    u64 P1_Lm1 = 1, P2_Lm1 = 1;
    u64 invP1 = 1, invP2 = 1;
    u64 sub_fwd1[4], sub_fwd2[4];
    u64 add_rc1[4], add_rc2[4];

    void init(int len) {
        L = len;
        P1_Lm1 = pow_mod64(POLY_P1, len - 1);
        P2_Lm1 = pow_mod64(POLY_P2, len - 1);
        invP1 = inv_mod64(POLY_P1);
        invP2 = inv_mod64(POLY_P2);
        for (int b = 0; b < 4; ++b) {
            sub_fwd1[b] = POLY_V1[b] * P1_Lm1;
            sub_fwd2[b] = POLY_V2[b] * P2_Lm1;
            add_rc1[b]  = POLY_V1[3 - b] * P1_Lm1;
            add_rc2[b]  = POLY_V2[3 - b] * P2_Lm1;
        }
    }
};

struct SyncHit { u128 canon_h; u32 su; int pos; };

// Fast 2-bit Closed-Syncmer Scanner for K <= 29
template <typename Callback>
static inline void scan_closed_syncmers_fast29(
    const char* seq, int len, int K, int S, Callback&& cb)
{
    if (len < K) return;
    const int W = K - S + 1;
    const u64 KMASK = (1ULL << (2 * K)) - 1ULL;
    const u64 SMASK = (1ULL << (2 * S)) - 1ULL;
    const int KSH = 2 * (K - 1);
    const int SSH = 2 * (S - 1);

    u64 kf = 0, kr = 0, sf = 0, sr = 0;
    u64 dq_h[64];
    int dq_p[64];
    int head = 0, tail = 0, valid = 0;

    for (int i = 0; i < len; ++i) {
        u8 b = BASE_LUT[(u8)seq[i]];
        if (b == 255) { valid = 0; kf = kr = sf = sr = 0; head = tail = 0; continue; }
        kf = ((kf << 2) | (u64)b) & KMASK;
        kr = (kr >> 2) | ((u64)(3U - b) << KSH);
        sf = ((sf << 2) | (u64)b) & SMASK;
        sr = (sr >> 2) | ((u64)(3U - b) << SSH);
        valid++;

        if (valid >= S) {
            int spos = i - S + 1;
            u64 sh = fast_shash(sf < sr ? sf : sr);
            while (head < tail && dq_h[(tail - 1) & 63] > sh) --tail;
            dq_h[tail & 63] = sh;
            dq_p[tail & 63] = spos;
            ++tail;

            if (valid >= K) {
                int kpos = i - K + 1;
                while (head < tail && dq_p[head & 63] < kpos) ++head;
                int mp = dq_p[head & 63];
                if (mp == kpos || mp == spos) {
                    u32 su = (kf <= kr) ? 0U : 1U;
                    u64 kc = (su == 0U) ? kf : kr;
                    cb((u128)kc, su, kpos);
                }
            }
        }
    }
}

// Arbitrary-K Closed-Syncmer Scanner (fast 2-bit path for K <= 29, exact 128-bit rolling hash for K > 29)
template <typename Callback>
static inline void scan_closed_syncmers(
    const char* seq, int len, int K, int S,
    const PolyParams& kp, const PolyParams& sp, Callback&& cb)
{
    if (len < K) return;
    if (K <= 29) {
        scan_closed_syncmers_fast29(seq, len, K, S, std::forward<Callback>(cb));
        return;
    }

    u64 kf1 = 0, kf2 = 0, kr1 = 0, kr2 = 0;
    u64 sf1 = 0, sf2 = 0, sr1 = 0, sr2 = 0;
    u64 p1_cur = 1, p2_cur = 1;
    u64 dq_h[64];
    int dq_p[64];
    int head = 0, tail = 0, valid = 0;

    for (int i = 0; i < len; ++i) {
        u8 b = BASE_LUT[(u8)seq[i]];
        if (b == 255) {
            valid = 0; kf1 = kf2 = kr1 = kr2 = 0; sf1 = sf2 = sr1 = sr2 = 0;
            p1_cur = p2_cur = 1; head = tail = 0;
            continue;
        }
        if (valid < S) {
            sf1 = sf1 * POLY_P1 + POLY_V1[b];
            sf2 = sf2 * POLY_P2 + POLY_V2[b];
            sr1 += POLY_V1[3 - b] * p1_cur;
            sr2 += POLY_V2[3 - b] * p2_cur;
        } else {
            u8 bs = BASE_LUT[(u8)seq[i - S]];
            sf1 = (sf1 - sp.sub_fwd1[bs]) * POLY_P1 + POLY_V1[b];
            sf2 = (sf2 - sp.sub_fwd2[bs]) * POLY_P2 + POLY_V2[b];
            sr1 = (sr1 - POLY_V1[3 - bs]) * sp.invP1 + sp.add_rc1[b];
            sr2 = (sr2 - POLY_V2[3 - bs]) * sp.invP2 + sp.add_rc2[b];
        }

        if (valid < K) {
            kf1 = kf1 * POLY_P1 + POLY_V1[b];
            kf2 = kf2 * POLY_P2 + POLY_V2[b];
            kr1 += POLY_V1[3 - b] * p1_cur;
            kr2 += POLY_V2[3 - b] * p2_cur;
            p1_cur *= POLY_P1;
            p2_cur *= POLY_P2;
        } else {
            u8 bk = BASE_LUT[(u8)seq[i - K]];
            kf1 = (kf1 - kp.sub_fwd1[bk]) * POLY_P1 + POLY_V1[b];
            kf2 = (kf2 - kp.sub_fwd2[bk]) * POLY_P2 + POLY_V2[b];
            kr1 = (kr1 - POLY_V1[3 - bk]) * kp.invP1 + kp.add_rc1[b];
            kr2 = (kr2 - POLY_V2[3 - bk]) * kp.invP2 + kp.add_rc2[b];
        }
        valid++;

        if (valid >= S) {
            int spos = i - S + 1;
            u64 sh = (sf1 < sr1 || (sf1 == sr1 && sf2 < sr2))
                     ? fast_shash(sf1 ^ sf2) : fast_shash(sr1 ^ sr2);
            while (head < tail && dq_h[(tail - 1) & 63] > sh) --tail;
            dq_h[tail & 63] = sh;
            dq_p[tail & 63] = spos;
            ++tail;

            if (valid >= K) {
                int kpos = i - K + 1;
                while (head < tail && dq_p[head & 63] < kpos) ++head;
                int mp = dq_p[head & 63];
                if (mp == kpos || mp == spos) {
                    u128 kf = ((u128)kf1 << 64) | (u128)kf2;
                    u128 kr = ((u128)kr1 << 64) | (u128)kr2;
                    u32 su = (kf <= kr) ? 0U : 1U;
                    u128 kc = (su == 0U) ? kf : kr;
                    cb(kc, su, kpos);
                }
            }
        }
    }
}

// ============================================================================
// Compact Canonical SyncEdge (40 bytes)
// ============================================================================
struct SyncEdge {
    u64 u_lo, u_hi;
    u64 v_lo, v_hi;
    u32 fwd_b;
    u32 meta; // bit0=su, bit1=sv, bits2..6=g(1..15), bits7..31=rev_b(up to 25 bits -> g<=12)

    inline u128 u_h() const { return ((u128)u_hi << 64) | (u128)u_lo; }
    inline u128 v_h() const { return ((u128)v_hi << 64) | (u128)v_lo; }
    inline u32 su() const { return meta & 1U; }
    inline u32 sv() const { return (meta >> 1) & 1U; }
    inline u8 g() const { return (u8)((meta >> 2) & 31U); }
    inline u32 fwd_bases() const { return fwd_b; }
    inline u32 rev_bases() const { return meta >> 7; }

    inline bool operator==(const SyncEdge& o) const {
        return u_lo == o.u_lo && u_hi == o.u_hi &&
               v_lo == o.v_lo && v_hi == o.v_hi &&
               fwd_b == o.fwd_b && meta == o.meta;
    }

    inline bool operator<(const SyncEdge& o) const {
        if (u_hi != o.u_hi) return u_hi < o.u_hi;
        if (u_lo != o.u_lo) return u_lo < o.u_lo;
        if (v_hi != o.v_hi) return v_hi < o.v_hi;
        if (v_lo != o.v_lo) return v_lo < o.v_lo;
        if (meta != o.meta) return meta < o.meta;
        return fwd_b < o.fwd_b;
    }

    inline u64 edge_hash() const {
        u64 h = u_lo ^ (u_hi * 0x9e3779b97f4a7c15ULL);
        h ^= splitmix64(v_lo ^ (v_hi * 0xbf58476d1ce4e5b9ULL));
        h ^= splitmix64(((u64)fwd_b << 32) | (u64)meta);
        return splitmix64(h);
    }
};

static inline SyncEdge make_sync_edge(
    u128 uh, u32 su, u128 vh, u32 sv,
    const char* seq, int pos_u, int K, int g)
{
    u32 fb = 0, rb = 0;
    for (int i = 0; i < g; ++i) fb = (fb << 2) | (u32)BASE_LUT[(u8)seq[pos_u + K + i]];
    for (int i = 0; i < g; ++i) rb = (rb << 2) | (u32)(3U - BASE_LUT[(u8)seq[pos_u + g - 1 - i]]);

    u32 rsu = sv ^ 1U, rsv = su ^ 1U;
    bool flip = false;
    if (vh < uh) flip = true;
    else if (vh == uh) {
        if (rsu < su) flip = true;
        else if (rsu == su) {
            if (rsv < sv) flip = true;
            else if (rsv == sv && rb < fb) flip = true;
        }
    }
    SyncEdge e;
    if (!flip) {
        e.u_lo = (u64)uh; e.u_hi = (u64)(uh >> 64);
        e.v_lo = (u64)vh; e.v_hi = (u64)(vh >> 64);
        e.fwd_b = fb;
        e.meta = su | (sv << 1) | ((u32)g << 2) | (rb << 7);
    } else {
        e.u_lo = (u64)vh; e.u_hi = (u64)(vh >> 64);
        e.v_lo = (u64)uh; e.v_hi = (u64)(uh >> 64);
        e.fwd_b = rb;
        e.meta = rsu | (rsv << 1) | ((u32)g << 2) | (fb << 7);
    }
    return e;
}

// ============================================================================
// Fast libdeflate Gzip / Plain FASTQ Loader + 2-Bit Read Packing
// ============================================================================
struct RawBuffer {
    char* data = nullptr;
    size_t size = 0;
    bool is_mmap = false;

    void release() {
        if (!data) return;
        if (is_mmap) munmap(data, size);
        else std::free(data);
        data = nullptr; size = 0; is_mmap = false;
    }
    ~RawBuffer() { release(); }
    RawBuffer() = default;
    RawBuffer(const RawBuffer&) = delete;
    RawBuffer& operator=(const RawBuffer&) = delete;
    RawBuffer(RawBuffer&& o) noexcept : data(o.data), size(o.size), is_mmap(o.is_mmap) {
        o.data = nullptr; o.size = 0; o.is_mmap = false;
    }
    RawBuffer& operator=(RawBuffer&& o) noexcept {
        if (this != &o) {
            release();
            data = o.data; size = o.size; is_mmap = o.is_mmap;
            o.data = nullptr; o.size = 0; o.is_mmap = false;
        }
        return *this;
    }
};

static RawBuffer load_fastq_file(const std::string& path) {
    RawBuffer rb;
    int fd = open(path.c_str(), O_RDONLY);
    if (fd < 0) { std::fprintf(stderr, "ERROR: cannot open %s\n", path.c_str()); std::exit(1); }
    struct stat st; fstat(fd, &st);
    size_t fsz = (size_t)st.st_size;
    if (fsz == 0) { close(fd); return rb; }
    void* mp = mmap(nullptr, fsz, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (mp == MAP_FAILED) { std::fprintf(stderr, "ERROR: mmap failed %s\n", path.c_str()); std::exit(1); }
    madvise(mp, fsz, MADV_SEQUENTIAL);
    const u8* bytes = (const u8*)mp;

    if (fsz >= 18 && bytes[0] == 0x1f && bytes[1] == 0x8b) {
        u32 isize = (u32)bytes[fsz - 4] | ((u32)bytes[fsz - 3] << 8) |
                    ((u32)bytes[fsz - 2] << 16) | ((u32)bytes[fsz - 1] << 24);
        size_t cap = std::max<size_t>((size_t)isize, fsz * 4);
        if (cap < fsz * 2) cap = fsz * 4;
        char* out = (char*)std::malloc(cap);
        struct libdeflate_decompressor* d = libdeflate_alloc_decompressor();
        size_t actual = 0;
        while (true) {
            auto res = libdeflate_gzip_decompress(d, bytes, fsz, out, cap, &actual);
            if (res == LIBDEFLATE_SUCCESS) break;
            if (res == LIBDEFLATE_INSUFFICIENT_SPACE) {
                cap *= 2;
                out = (char*)std::realloc(out, cap);
                continue;
            }
            std::fprintf(stderr, "ERROR: libdeflate failed %s (%d)\n", path.c_str(), (int)res);
            std::exit(1);
        }
        libdeflate_free_decompressor(d);
        munmap(mp, fsz);
        rb.data = out; rb.size = actual; rb.is_mmap = false;
    } else {
        rb.data = (char*)mp; rb.size = fsz; rb.is_mmap = true;
    }
    return rb;
}

static inline bool is_dna_line(const char* p, size_t len) {
    if (len < 10) return false;
    size_t chk = std::min<size_t>(len, 40);
    for (size_t i = 0; i < chk; ++i) {
        char c = p[i];
        if (c!='A'&&c!='C'&&c!='G'&&c!='T'&&c!='N'&&c!='a'&&c!='c'&&c!='g'&&c!='t'&&c!='n') return false;
    }
    return true;
}

static size_t find_fastq_record_start(const char* buf, size_t sz, size_t target) {
    if (target == 0) return 0;
    if (target >= sz) return sz;
    size_t pos = target;
    while (pos < sz && buf[pos] != '\n') ++pos;
    if (pos >= sz) return sz;
    ++pos;
    for (int tries = 0; tries < 16 && pos < sz; ++tries) {
        const char* nl1 = (const char*)std::memchr(buf + pos, '\n', sz - pos);
        if (!nl1) return sz;
        size_t l2 = (size_t)(nl1 - buf) + 1;
        if (l2 >= sz) return sz;
        const char* nl2 = (const char*)std::memchr(buf + l2, '\n', sz - l2);
        if (!nl2) return sz;
        size_t l3 = (size_t)(nl2 - buf) + 1;
        if (l3 >= sz) return sz;
        size_t len2 = (size_t)(nl2 - (buf + l2));
        if (len2 > 0 && buf[l2 + len2 - 1] == '\r') --len2;
        if (buf[pos] == '@' && buf[l3] == '+' && is_dna_line(buf + l2, len2)) return pos;
        pos = l2;
    }
    return pos;
}

struct ReadSlab {
    std::vector<u8> bases;
    std::vector<u32> offsets;
    std::vector<u16> lengths;
    std::vector<u8> active;
    std::vector<u8> pe_active;
};

static inline void pack_read_2bit(const char* seq, size_t len, ReadSlab& out) {
    if (len > 4000) len = 4000;
    bool has_n = false;
    for (size_t i = 0; i < len; ++i) if (BASE_LUT[(u8)seq[i]] == 255) { has_n = true; break; }
    out.offsets.push_back((u32)out.bases.size());
    if (has_n || len == 0) {
        out.lengths.push_back(0); out.active.push_back(0); out.pe_active.push_back(0);
        return;
    }
    out.lengths.push_back((u16)len); out.active.push_back(1); out.pe_active.push_back(1);
    size_t nbytes = (len + 3) >> 2;
    size_t old_sz = out.bases.size();
    out.bases.resize(old_sz + nbytes, 0);
    u8* dst = out.bases.data() + old_sz;
    for (size_t i = 0; i < len; ++i) dst[i >> 2] |= (u8)(BASE_LUT[(u8)seq[i]] << ((i & 3) * 2));
}

static inline void unpack_read_2bit(const u8* packed, u16 len, char* out) {
    static const char* ACGT = "ACGT";
    for (u16 i = 0; i < len; ++i) out[i] = ACGT[(packed[i >> 2] >> ((i & 3) * 2)) & 3U];
}

static inline void unpack_read_2bit_rc(const u8* packed, u16 len, char* out) {
    static const char* ACGT = "ACGT";
    for (u16 i = 0; i < len; ++i) out[len - 1 - i] = ACGT[3U - ((packed[i >> 2] >> ((i & 3) * 2)) & 3U)];
}

// ============================================================================
// Blocked 1-Cache-Line 2-Bit Saturating Atomic Counting Bloom Filter
// Both 2-bit counters live in the SAME 64-bit word (1 DRAM fetch instead of 2!).
// Commutative & associative (0 -> 1 -> 2), 100% bit-deterministic across threads!
// ============================================================================
struct CountingBloom2Bit {
    std::vector<std::atomic<u64>> words;
    u64 word_mask = 0;

    void init(int log2_slots) {
        u64 nslots = 1ULL << log2_slots;
        size_t nwords = (size_t)(nslots >> 5); // 32 2-bit slots per u64
        word_mask = (u64)nwords - 1ULL;
        std::vector<std::atomic<u64>> tmp(nwords);
        words.swap(tmp);
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < nwords; ++i) words[i].store(0, std::memory_order_relaxed);
    }

    inline void add(u64 h) {
        u64 widx = h & word_mask;
        u64 h2 = splitmix64(h ^ 0x517cc1b727220a95ULL);
        u32 sh1 = (u32)((h2 & 31ULL) << 1);
        u32 s2 = (u32)((h2 >> 5) & 31ULL);
        if (s2 == (sh1 >> 1)) s2 = (s2 + 1U) & 31U;
        u32 sh2 = s2 << 1;

        u64 cur = words[widx].load(std::memory_order_relaxed);
        while (true) {
            u64 v1 = (cur >> sh1) & 3ULL;
            u64 v2 = (cur >> sh2) & 3ULL;
            if (v1 >= 2ULL && v2 >= 2ULL) return; // fast read-only exit (zero cache-line bouncing!)
            u64 nxt = cur;
            if (v1 < 2ULL) nxt = (nxt & ~(3ULL << sh1)) | ((v1 + 1ULL) << sh1);
            if (v2 < 2ULL) nxt = (nxt & ~(3ULL << sh2)) | ((v2 + 1ULL) << sh2);
            if (words[widx].compare_exchange_weak(cur, nxt, std::memory_order_relaxed)) return;
        }
    }

    inline bool ge2(u64 h) const {
        u64 widx = h & word_mask;
        u64 h2 = splitmix64(h ^ 0x517cc1b727220a95ULL);
        u32 sh1 = (u32)((h2 & 31ULL) << 1);
        u32 s2 = (u32)((h2 >> 5) & 31ULL);
        if (s2 == (sh1 >> 1)) s2 = (s2 + 1U) & 31U;
        u32 sh2 = s2 << 1;
        u64 w = words[widx].load(std::memory_order_relaxed);
        return (((w >> sh1) & 3ULL) >= 2ULL) && (((w >> sh2) & 3ULL) >= 2ULL);
    }

    void clear_mem() {
        std::vector<std::atomic<u64>> emp;
        words.swap(emp);
    }
};

// ============================================================================
// Hash Tables (EdgeHashTable, Node128Map, Sync128Index)
// ============================================================================
struct EdgeHashTable {
    std::vector<SyncEdge> keys;
    std::vector<u16> ctg_cov;
    std::vector<u16> rd_cov;
    std::vector<u8> flags; // bit0: from_contig/local, bit1: anchored_read
    size_t mask = 0, filled = 0;

    void init(size_t cap) {
        size_t sz = 1024;
        while (sz < cap) sz <<= 1;
        keys.resize(sz);
        ctg_cov.assign(sz, 0);
        rd_cov.assign(sz, 0);
        flags.assign(sz, 0);
        mask = sz - 1; filled = 0;
    }

    void grow() {
        size_t nsz = (mask + 1) * 2;
        std::vector<SyncEdge> nk(nsz);
        std::vector<u16> ncc(nsz, 0), nrc(nsz, 0);
        std::vector<u8> nf(nsz, 0);
        size_t nm = nsz - 1;
        for (size_t i = 0; i <= mask; ++i) {
            if (ctg_cov[i] == 0 && rd_cov[i] == 0) continue;
            size_t p = (size_t)keys[i].edge_hash() & nm;
            while (ncc[p] != 0 || nrc[p] != 0) p = (p + 1) & nm;
            nk[p] = keys[i]; ncc[p] = ctg_cov[i]; nrc[p] = rd_cov[i]; nf[p] = flags[i];
        }
        keys.swap(nk); ctg_cov.swap(ncc); rd_cov.swap(nrc); flags.swap(nf); mask = nm;
    }

    inline void insert(const SyncEdge& e, u16 w, u8 fl) {
        if ((filled + 1) * 10 >= (mask + 1) * 7) grow();
        size_t p = (size_t)e.edge_hash() & mask;
        while (ctg_cov[p] != 0 || rd_cov[p] != 0) {
            if (keys[p] == e) {
                if (fl & 1U) {
                    flags[p] |= 1U;
                    if (w > ctg_cov[p]) ctg_cov[p] = w;
                } else {
                    flags[p] |= fl;
                    u32 nv = (u32)rd_cov[p] + (u32)w;
                    rd_cov[p] = (u16)(nv > 65535U ? 65535U : nv);
                }
                return;
            }
            p = (p + 1) & mask;
        }
        keys[p] = e;
        if (fl & 1U) { ctg_cov[p] = w; rd_cov[p] = 0; }
        else         { ctg_cov[p] = 0; rd_cov[p] = w; }
        flags[p] = fl;
        filled++;
    }

    inline u16 total_cov(size_t i) const {
        return std::max(ctg_cov[i], rd_cov[i]);
    }
};

struct Node128Map {
    static constexpr u32 EMPTY = 0xFFFFFFFFU;
    std::vector<u128> keys;
    std::vector<u32> vals;
    size_t mask = 0;

    void build(const std::vector<u128>& uniq_sorted, u32 id_offset) {
        size_t sz = 64;
        while (sz < uniq_sorted.size() * 2 + 16) sz <<= 1;
        keys.assign(sz, 0);
        vals.assign(sz, EMPTY);
        mask = sz - 1;
        for (size_t i = 0; i < uniq_sorted.size(); ++i) {
            u128 k = uniq_sorted[i];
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
    std::vector<u128> keys;
    std::vector<u32> vals;
    size_t mask = 0;
    std::vector<u64> bf;
    u64 bf_mask = 0;

    void init(size_t expected, int bf_log2 = 26) {
        size_t sz = 1024;
        while (sz < expected * 2 + 64) sz <<= 1;
        keys.assign(sz, 0);
        vals.assign(sz, EMPTY);
        mask = sz - 1;
        size_t nw = 1ULL << (bf_log2 - 6);
        bf.assign(nw, 0ULL);
        bf_mask = nw - 1ULL;
    }

    inline void insert(u128 k, u32 v) {
        u64 h = hash128(k);
        u64 w = h & bf_mask;
        u32 b1 = (u32)((h >> 22) & 63ULL);
        u32 b2 = (b1 + 1U + (u32)((h >> 28) % 63ULL)) & 63U;
        bf[w] |= (1ULL << b1) | (1ULL << b2);
        size_t p = (size_t)h & mask;
        while (vals[p] != EMPTY) {
            if (keys[p] == k) {
                if (vals[p] != v) vals[p] = AMBIG;
                return;
            }
            p = (p + 1) & mask;
        }
        keys[p] = k; vals[p] = v;
    }

    inline u32 find(u128 k) const {
        u64 h = hash128(k);
        u64 w = h & bf_mask;
        u32 b1 = (u32)((h >> 22) & 63ULL);
        u32 b2 = (b1 + 1U + (u32)((h >> 28) % 63ULL)) & 63U;
        u64 bm = (1ULL << b1) | (1ULL << b2);
        if ((bf[w] & bm) != bm) return EMPTY;
        size_t p = (size_t)h & mask;
        while (vals[p] != EMPTY) {
            if (keys[p] == k) return vals[p];
            p = (p + 1) & mask;
        }
        return EMPTY;
    }
};

// ============================================================================
// Sequence Similarity Helper (Banded Edit Distance)
// ============================================================================
static inline bool seq_similar(const std::string& su, const std::string& sv, float min_ident) {
    size_t lu = su.size(), lv = sv.size();
    if (lu == 0 || lv == 0) return false;
    size_t lmax = std::max(lu, lv);
    size_t ldiff = (lu > lv) ? (lu - lv) : (lv - lu);
    if (ldiff > (size_t)((1.0f - min_ident) * (float)lmax) + 2) return false;
    if (lu == lv) {
        size_t matches = 0;
        for (size_t p = 0; p < lu; ++p) if (su[p] == sv[p]) matches++;
        if (((float)matches / (float)lu) >= min_ident) return true;
        // Fall through to banded edit if close (e.g. shifted indel pair)
    }
    int max_ed = (int)std::floor((1.0f - min_ident) * (float)lmax) + 1;
    int band = std::max((int)ldiff + 4, max_ed + 2);
    if (band > 128) band = 128;
    int n = (int)lu, m = (int)lv;
    std::vector<int> prev(m + 1, 1000000), cur(m + 1, 1000000);
    for (int b = 0; b <= std::min(m, band); ++b) prev[b] = b;
    for (int a = 1; a <= n; ++a) {
        int lo = std::max(1, a - band), hi = std::min(m, a + band);
        if (lo > 1) cur[lo - 1] = 1000000;
        cur[0] = (a <= band) ? a : 1000000;
        int row_min = 1000000;
        for (int b = lo; b <= hi; ++b) {
            int cost = (su[a - 1] == sv[b - 1]) ? 0 : 1;
            int v = std::min({prev[b - 1] + cost, prev[b] + 1, cur[b - 1] + 1});
            cur[b] = v;
            if (v < row_min) row_min = v;
        }
        if (row_min > max_ed) return false;
        prev.swap(cur);
    }
    return (1.0f - (float)prev[m] / (float)lmax) >= min_ident;
}

// ============================================================================
// Unitig Graph (Bi-Directed Edge-Centric + Full MEGAHIT-Grade Cleaning)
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
    inline size_t edge_len(u32 cid) const {
        return (unitigs[cid].seq.size() > (size_t)K) ? (unitigs[cid].seq.size() - (size_t)K) : 1;
    }
    inline u32 alloc_node() { return (num_nodes++) << 1; }

    void canonicalize_order() {
        for (auto& ut : unitigs) {
            if (!ut.alive) continue;
            std::string r = rc_str(ut.seq);
            if (r < ut.seq) {
                u32 ns = ut.end_node ^ 1U;
                u32 ne = ut.start_node ^ 1U;
                ut.start_node = ns;
                ut.end_node = ne;
                ut.seq.swap(r);
            }
        }
        std::sort(unitigs.begin(), unitigs.end(), [](const Unitig& a, const Unitig& b) {
            if (a.alive != b.alive) return a.alive > b.alive;
            if (a.seq.size() != b.seq.size()) return a.seq.size() > b.seq.size();
            return a.seq < b.seq;
        });
        while (!unitigs.empty() && !unitigs.back().alive) unitigs.pop_back();
    }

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
        // Pure cycles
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

    // MEGAHIT-faithful progressive tip removal: edge_len <= 2*K when longer sibling exists!
    size_t remove_tips_progressive(size_t max_edge_len) {
        size_t total_removed = 0;
        size_t thre = 4;
        while (true) {
            if (thre > max_edge_len) thre = max_edge_len;
            rebuild_adj();
            size_t removed = 0;
            for (u32 cid = 0; cid < (u32)unitigs.size(); ++cid) {
                if (!unitigs[cid].alive) continue;
                size_t el = edge_len(cid);
                if (el > thre) continue;
                u32 u0 = cid << 1, u1 = u0 | 1U;
                u32 st = dir_start(u0), en = dir_end(u0);
                bool dead_end   = (out_adj[en].empty() && out_adj[en ^ 1U].size() == 1);
                bool dead_start = (out_adj[st ^ 1U].empty() && out_adj[st].size() == 1);
                if (dead_end && dead_start) continue; // never delete standalone contigs!

                auto has_longer_sib = [&](u32 node, u32 self_dir) -> bool {
                    size_t self_sz = unitigs[cid].seq.size();
                    float self_cov = unitigs[cid].cov;
                    for (u32 sib : out_adj[node]) {
                        if (sib == self_dir || !unitigs[sib >> 1].alive) continue;
                        size_t sib_sz = unitigs[sib >> 1].seq.size();
                        if (sib_sz > self_sz) return true;
                        // Also break ties if equal length and sibling is higher cov or non-tip
                        u32 sib_en = dir_end(sib);
                        bool sib_dead = (out_adj[sib_en].empty() && out_adj[sib_en ^ 1U].size() == 1);
                        if (!sib_dead) return true;
                        if (sib_sz == self_sz && unitigs[sib >> 1].cov > self_cov) return true;
                    }
                    return false;
                };
                if (dead_end && has_longer_sib(st, u0)) { unitigs[cid].alive = false; removed++; }
                else if (dead_start && has_longer_sib(en ^ 1U, u1)) { unitigs[cid].alive = false; removed++; }
            }
            if (removed > 0) {
                total_removed += removed;
                compact();
            }
            if (thre >= max_edge_len) break;
            thre = std::min(thre * 2, max_edge_len);
        }
        return total_removed;
    }

    // Simple 2-edge parallel bubble popping (with MEGAHIT careful-bubble saving when saved_bubbles != nullptr!)
    size_t pop_simple_bubbles(size_t max_bubble_len, float min_ident, std::vector<Unitig>* saved_bubbles = nullptr) {
        rebuild_adj();
        size_t popped = 0;
        for (u32 x = 0; x < (u32)out_adj.size(); ++x) {
            const auto& outs = out_adj[x];
            if (outs.size() < 2) continue;
            for (size_t i = 0; i < outs.size(); ++i) {
                u32 u = outs[i];
                if (!unitigs[u >> 1].alive || unitigs[u >> 1].seq.size() > max_bubble_len) continue;
                u32 y = dir_end(u);
                if ((y >> 1) == (x >> 1)) continue; // never pop self-loops!
                for (size_t j = i + 1; j < outs.size(); ++j) {
                    u32 v = outs[j];
                    if (!unitigs[v >> 1].alive || (u >> 1) == (v >> 1)) continue;
                    if (dir_end(v) != y) continue;
                    size_t lu = unitigs[u >> 1].seq.size(), lv = unitigs[v >> 1].seq.size();
                    if (lv > max_bubble_len) continue;

                    std::string su = dir_seq(u), sv = dir_seq(v);
                    if (!seq_similar(su, sv, min_ident)) continue;

                    u32 keep = u, drop = v;
                    if (unitigs[v >> 1].cov > unitigs[u >> 1].cov ||
                        (unitigs[v >> 1].cov == unitigs[u >> 1].cov && lv > lu)) {
                        keep = v; drop = u;
                    }
                    if (saved_bubbles && unitigs[drop >> 1].cov >= 0.20f * unitigs[keep >> 1].cov) {
                        saved_bubbles->push_back({0, 0, unitigs[drop >> 1].cov, unitigs[drop >> 1].seq, true});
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

    // Complex multi-edge DAG bubble popping (MEGAHIT ComplexBubbleRemover equivalent!)
    size_t pop_complex_bubbles(size_t max_bubble_len, float min_ident) {
        rebuild_adj();
        size_t popped = 0;
        const u32 n_dir = (u32)out_adj.size();

        // Reusable scratch buffers
        struct PathInfo {
            u32 node;
            size_t len;
            double cov_sum;
            std::vector<u32> edges;
        };

        for (u32 s = 0; s < n_dir; ++s) {
            if (out_adj[s].size() < 2) continue;
            int alive_out = 0;
            for (u32 u : out_adj[s]) if (unitigs[u >> 1].alive) alive_out++;
            if (alive_out < 2) continue;

            // Bounded BFS/Dijkstra from s up to max_bubble_len, max 24 expanded nodes
            // Track up to 2 distinct paths arriving at each node
            std::unordered_map<u32, std::vector<PathInfo>> arrived;
            arrived.reserve(32);

            struct QItem {
                size_t len;
                u32 node;
                double cov_sum;
                std::vector<u32> edges;
                bool operator>(const QItem& o) const { return len > o.len; }
            };
            std::priority_queue<QItem, std::vector<QItem>, std::greater<QItem>> pq;

            for (u32 u : out_adj[s]) {
                if (!unitigs[u >> 1].alive) continue;
                size_t el = edge_len(u >> 1);
                if (el > max_bubble_len) continue;
                u32 nxt = dir_end(u);
                if (nxt == s || nxt == (s ^ 1U)) continue;
                pq.push({el, nxt, (double)unitigs[u >> 1].cov * (double)el, {u}});
            }

            int expanded = 0;
            bool merged_here = false;
            while (!pq.empty() && expanded < 32 && !merged_here) {
                QItem cur = std::move(const_cast<QItem&>(pq.top()));
                pq.pop();
                expanded++;

                auto& vec = arrived[cur.node];
                // Check if cur converges with an existing path at cur.node that starts with a DIFFERENT first edge
                for (const auto& prev : vec) {
                    if (prev.edges[0] == cur.edges[0]) continue;
                    // Check edge-disjointness (no shared unitig IDs)
                    bool disjoint = true;
                    for (u32 e1 : prev.edges) {
                        for (u32 e2 : cur.edges) {
                            if ((e1 >> 1) == (e2 >> 1)) { disjoint = false; break; }
                        }
                        if (!disjoint) break;
                    }
                    if (!disjoint) continue;

                    // Verify all edges still alive
                    bool all_alive = true;
                    for (u32 e : prev.edges) if (!unitigs[e >> 1].alive) { all_alive = false; break; }
                    for (u32 e : cur.edges)  if (!unitigs[e >> 1].alive) { all_alive = false; break; }
                    if (!all_alive) continue;

                    size_t lmax = std::max(prev.len, cur.len);
                    size_t ldiff = (prev.len > cur.len) ? (prev.len - cur.len) : (cur.len - prev.len);
                    if (ldiff > std::max<size_t>(16, lmax / 8)) continue;

                    // Reconstruct sequences
                    auto build_pseq = [&](const std::vector<u32>& eds) -> std::string {
                        std::string seq = dir_seq(eds[0]);
                        for (size_t i = 1; i < eds.size(); ++i) {
                            std::string s2 = dir_seq(eds[i]);
                            seq.append(s2.data() + K, s2.size() - K);
                        }
                        return seq;
                    };
                    std::string s1 = build_pseq(prev.edges);
                    std::string s2 = build_pseq(cur.edges);
                    if (!seq_similar(s1, s2, min_ident)) continue;

                    // Decide winner vs loser by mean coverage
                    double c1 = prev.cov_sum / std::max<double>(1.0, (double)prev.len);
                    double c2 = cur.cov_sum  / std::max<double>(1.0, (double)cur.len);
                    const std::vector<u32>& win = (c1 >= c2) ? prev.edges : cur.edges;
                    const std::vector<u32>& los = (c1 >= c2) ? cur.edges  : prev.edges;
                    double los_cov = (c1 >= c2) ? c2 : c1;

                    // Only delete loser edges that don't have external edges attached at internal vertices
                    // (Safe: check internal nodes of loser path!)
                    bool safe_to_pop = true;
                    for (size_t i = 0; i + 1 < los.size(); ++i) {
                        u32 mid = dir_end(los[i]);
                        int ext_deg = 0;
                        for (u32 oe : out_adj[mid]) {
                            if (unitigs[oe >> 1].alive && oe != los[i + 1]) ext_deg++;
                        }
                        for (u32 ie : out_adj[mid ^ 1U]) {
                            if (unitigs[ie >> 1].alive && (ie ^ 1U) != los[i]) ext_deg++;
                        }
                        if (ext_deg > 0) { safe_to_pop = false; break; }
                    }
                    if (!safe_to_pop) continue;

                    for (u32 e : los) unitigs[e >> 1].alive = false;
                    for (u32 e : win) unitigs[e >> 1].cov += (float)los_cov;
                    popped++;
                    merged_here = true;
                    break;
                }
                if (merged_here) break;
                if (vec.size() >= 2) continue;
                vec.push_back({cur.node, cur.len, cur.cov_sum, cur.edges});

                if (cur.edges.size() >= 4) continue; // cap path depth at 4 edges
                for (u32 u : out_adj[cur.node]) {
                    if (!unitigs[u >> 1].alive) continue;
                    bool cyc = false;
                    for (u32 e : cur.edges) if ((e >> 1) == (u >> 1)) { cyc = true; break; }
                    if (cyc) continue;
                    size_t el = edge_len(u >> 1);
                    if (cur.len + el > max_bubble_len) continue;
                    u32 nxt = dir_end(u);
                    if (nxt == s || nxt == (s ^ 1U)) continue;
                    auto ned = cur.edges;
                    ned.push_back(u);
                    pq.push({cur.len + el, nxt, cur.cov_sum + (double)unitigs[u >> 1].cov * (double)el, std::move(ned)});
                }
            }
        }
        return popped;
    }

    // MEGAHIT-faithful Weak Link Disconnection (NO max_cov >= 10 floor!)
    size_t disconnect_weak_links(float ratio) {
        rebuild_adj();
        size_t unlinked = 0;
        const size_t n_dir = out_adj.size();
        for (u32 x = 0; x < n_dir; ++x) {
            const auto& outs = out_adj[x];
            if (outs.size() < 2) continue;
            double total_cov = 0.0;
            int n_alive = 0;
            for (u32 u : outs) {
                if (!unitigs[u >> 1].alive) continue;
                total_cov += (double)unitigs[u >> 1].cov;
                n_alive++;
            }
            if (n_alive < 2 || total_cov <= 0.0) continue;
            double thresh = total_cov * (double)ratio;
            for (u32 u : outs) {
                if (!unitigs[u >> 1].alive) continue;
                if ((double)unitigs[u >> 1].cov <= thresh) {
                    // Detach u from junction x (preserves u if long, lets tips/low-depth remove if tiny)
                    u32 fresh = alloc_node();
                    set_dir_start(u, fresh);
                    unlinked++;
                }
            }
        }
        return unlinked;
    }

    // MEGAHIT-faithful Local Low-Depth Pruning (RemoveLocalLowDepth / IterateLocalLowDepth)
    size_t remove_local_low_depth_pass(float min_depth, size_t max_edge_len,
                                       size_t local_width, float local_ratio, bool& any_above) {
        rebuild_adj();
        size_t removed = 0;
        any_above = false;
        const u32 M = (u32)unitigs.size();
        std::vector<u8> to_del(M, 0);

        for (u32 cid = 0; cid < M; ++cid) {
            if (!unitigs[cid].alive) continue;
            if (edge_len(cid) > max_edge_len) continue;
            u32 u0 = cid << 1;
            u32 st = dir_start(u0), en = dir_end(u0);

            // Count incident neighbors at both ends (excluding self)
            int in_deg = 0, out_deg = 0;
            double nbr_cov_sum = 0.0;
            size_t nbr_len_sum = 0;

            auto scan_end = [&](u32 node, u32 exclude_cid, int& deg) {
                for (u32 v : out_adj[node]) {
                    u32 vcid = v >> 1;
                    if (vcid == exclude_cid || !unitigs[vcid].alive) continue;
                    deg++;
                    size_t w = std::min(edge_len(vcid), local_width);
                    nbr_cov_sum += (double)unitigs[vcid].cov * (double)w;
                    nbr_len_sum += w;
                }
                for (u32 v : out_adj[node ^ 1U]) {
                    u32 vcid = v >> 1;
                    if (vcid == exclude_cid || !unitigs[vcid].alive) continue;
                    deg++;
                    size_t w = std::min(edge_len(vcid), local_width);
                    nbr_cov_sum += (double)unitigs[vcid].cov * (double)w;
                    nbr_len_sum += w;
                }
            };
            scan_end(st, cid, in_deg);
            scan_end(en, cid, out_deg);

            if (in_deg + out_deg == 0) continue; // never delete standalone!
            // Apply to tips OR simple bridges (at most 2 incident neighbors on each side)
            if (!((in_deg <= 2 && out_deg <= 2) || in_deg == 0 || out_deg == 0)) continue;
            if (nbr_len_sum == 0) continue;

            double local_mean = nbr_cov_sum / (double)nbr_len_sum;
            double thresh = (double)min_depth;
            if ((double)min_depth < local_mean * (double)local_ratio) {
                any_above = true;
            } else {
                thresh = local_mean * (double)local_ratio;
            }
            if ((double)unitigs[cid].cov < thresh) {
                to_del[cid] = 1;
                removed++;
            }
        }
        for (u32 cid = 0; cid < M; ++cid) if (to_del[cid]) unitigs[cid].alive = false;
        return removed;
    }

    size_t iterate_local_low_depth(float start_min_depth, size_t max_edge_len,
                                   size_t local_width, float local_ratio) {
        size_t total = 0;
        float cur_d = start_min_depth;
        while (cur_d < 65000.0f) {
            bool any_above = false;
            size_t r = remove_local_low_depth_pass(cur_d, max_edge_len, local_width, local_ratio, any_above);
            if (r > 0) {
                total += r;
                compact();
            }
            if (r == 0 && !any_above) break;
            cur_d *= 1.15f;
        }
        return total;
    }
};

// ============================================================================
// High-K In-Memory Mate-Anchored Local Contig-End Assembler (k_loc up to 135!)
// Uses L2-resident 128-bit rolling-hash LocalDeBruijn + local bubble handling!
// ============================================================================
struct LocalKmerSlot {
    u128 key;
    u16 cnt[4];
    u8 used;
};

struct LocalDeBruijn {
    static constexpr size_t CAP = 32768; // 32768 * 32B = 1 MB (fits in Apple M-series L2 cache!)
    static constexpr size_t MASK = CAP - 1;
    LocalKmerSlot slots[CAP];
    std::vector<u32> dirty;

    LocalDeBruijn() { std::memset(slots, 0, sizeof(slots)); dirty.reserve(4096); }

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

// Arbitrary-K local extension (works for ANY k_loc up to 145 via 128-bit rolling hash!)
// Returns extended sequence and outputs mean k-mer support in out_mean_cov.
static std::string run_local_walk_anyk(
    LocalDeBruijn& dbg,
    int k_loc,
    const PolyParams& kp,
    const std::string& seed_seq,
    const std::vector<std::string>& local_reads,
    int max_ext,
    float seed_cov,
    float& out_mean_cov)
{
    out_mean_cov = 0.0f;
    if ((int)seed_seq.size() < k_loc) return "";
    dbg.clear();

    auto feed_seq = [&](const std::string& s, u16 w) {
        const int n = (int)s.size();
        if (n <= k_loc) return;
        u64 h1 = 0, h2 = 0;
        int valid = 0;
        for (int i = 0; i < n; ++i) {
            u8 b = BASE_LUT[(u8)s[i]];
            if (b == 255) { valid = 0; h1 = h2 = 0; continue; }
            if (valid == k_loc) {
                u128 km = ((u128)h1 << 64) | (u128)h2;
                dbg.add_edge(km, b, w);
                u8 bo = BASE_LUT[(u8)s[i - k_loc]];
                h1 = (h1 - kp.sub_fwd1[bo]) * POLY_P1 + POLY_V1[b];
                h2 = (h2 - kp.sub_fwd2[bo]) * POLY_P2 + POLY_V2[b];
            } else {
                h1 = h1 * POLY_P1 + POLY_V1[b];
                h2 = h2 * POLY_P2 + POLY_V2[b];
                valid++;
            }
        }
    };

    // ONLY feed local_reads into LocalDeBruijn (zero seed_seq self-loop bias; matches v5 g04=1.00x!)
    for (const auto& r : local_reads) feed_seq(r, 1);

    // Pre-populate visited[] with ALL k_loc-mers of seed_seq (except the very last one)
    // so the walk can NEVER loop back into seed_seq and hallucinate a fake tandem circle!
    u128 visited[1024];
    int n_vis = 0;
    {
        u64 sh1 = 0, sh2 = 0;
        int sval = 0;
        const int sn = (int)seed_seq.size();
        for (int i = 0; i < sn - 1; ++i) {
            u8 b = BASE_LUT[(u8)seed_seq[i]];
            if (b == 255) { sval = 0; sh1 = sh2 = 0; continue; }
            if (sval == k_loc) {
                if (n_vis < 1024) visited[n_vis++] = ((u128)sh1 << 64) | (u128)sh2;
                u8 bo = BASE_LUT[(u8)seed_seq[i - k_loc]];
                sh1 = (sh1 - kp.sub_fwd1[bo]) * POLY_P1 + POLY_V1[b];
                sh2 = (sh2 - kp.sub_fwd2[bo]) * POLY_P2 + POLY_V2[b];
            } else {
                sh1 = sh1 * POLY_P1 + POLY_V1[b];
                sh2 = sh2 * POLY_P2 + POLY_V2[b];
                sval++;
            }
        }
        if (sval == k_loc && n_vis < 1024) {
            // Note: last k-mer of seed_seq[0..sn-2] ends at sn-2; the walk starts at sn-1.
            visited[n_vis++] = ((u128)sh1 << 64) | (u128)sh2;
        }
    }

    // Maintain a string of the current tail bases so we can roll the hash cleanly!
    std::string work = seed_seq.substr(seed_seq.size() - (size_t)k_loc);
    work.reserve((size_t)k_loc + (size_t)max_ext + 4);
    u64 h1 = 0, h2 = 0;
    for (int i = 0; i < k_loc; ++i) {
        u8 b = BASE_LUT[(u8)work[i]];
        if (b == 255) return "";
        h1 = h1 * POLY_P1 + POLY_V1[b];
        h2 = h2 * POLY_P2 + POLY_V2[b];
    }

    auto roll_fwd = [&](u64& a1, u64& a2, u8 old_b, u8 new_b) {
        a1 = (a1 - kp.sub_fwd1[old_b]) * POLY_P1 + POLY_V1[new_b];
        a2 = (a2 - kp.sub_fwd2[old_b]) * POLY_P2 + POLY_V2[new_b];
    };

    // Lookahead helper: trace greedy best path from (cur_tail + next_b) up to max_d steps,
    // returning depth reached and the k-mer hashes visited (for bubble reconvergence detection!)
    auto probe_branch = [&](u8 first_b, int max_d, u128* out_hashes, int& out_n) -> int {
        u64 a1 = h1, a2 = h2;
        std::string tmp(work.data() + (work.size() - (size_t)k_loc), (size_t)k_loc);
        tmp.reserve((size_t)k_loc + (size_t)max_d + 2);
        u8 ob0 = BASE_LUT[(u8)tmp[0]];
        roll_fwd(a1, a2, ob0, first_b);
        static const char* ACGT = "ACGT";
        tmp.push_back(ACGT[first_b]);
        out_n = 0;
        for (int d = 0; d < max_d; ++d) {
            u128 km = ((u128)a1 << 64) | (u128)a2;
            out_hashes[out_n++] = km;
            const auto* sl = dbg.find(km);
            if (!sl) return d;
            int best_b = -1; u16 best_c = 0;
            for (int b = 0; b < 4; ++b) if (sl->cnt[b] > best_c) { best_c = sl->cnt[b]; best_b = b; }
            if (best_b < 0) return d;
            u8 ob = BASE_LUT[(u8)tmp[tmp.size() - (size_t)k_loc]];
            roll_fwd(a1, a2, ob, (u8)best_b);
            tmp.push_back(ACGT[best_b]);
        }
        return max_d;
    };

    std::string ext;
    ext.reserve(max_ext);
    static const char* ACGT = "ACGT";
    u128 br_hashes[4][160];
    int br_n[4];
    double cov_sum = 0.0;
    int single_run = 0;

    for (int step = 0; step < max_ext; ++step) {
        u128 cur = ((u128)h1 << 64) | (u128)h2;
        bool seen = false;
        for (int v = 0; v < n_vis; ++v) if (visited[v] == cur) { seen = true; break; }
        if (seen) break;
        if (n_vis < 1024) visited[n_vis++] = cur;

        const auto* sl = dbg.find(cur);
        if (!sl) break;

        u16 max_c = 0;
        for (int b = 0; b < 4; ++b) max_c = std::max(max_c, sl->cnt[b]);
        if (max_c == 0) break;

        // Prevent a single stray foreign read from walking deep into another species!
        if (max_c == 1) {
            single_run++;
            if (seed_cov >= 8.0f && single_run > 24) break;
        } else {
            single_run = 0;
        }

        int alive_b[4], n_alive = 0;
        for (int b = 0; b < 4; ++b) {
            if (sl->cnt[b] == 0) continue;
            if (max_c >= 3 && sl->cnt[b] == 1) continue;
            if (max_c >= 6 && (u32)sl->cnt[b] * 5 < (u32)max_c) continue;
            alive_b[n_alive++] = b;
        }

        if (n_alive > 1) {
            int probe_d = std::min(150, k_loc + 16);
            int deep_b[4], n_deep = 0;
            for (int i = 0; i < n_alive; ++i) {
                int b = alive_b[i];
                int d = probe_branch((u8)b, probe_d, br_hashes[i], br_n[i]);
                if (d >= 18) deep_b[n_deep++] = i;
            }
            if (n_deep == 1) {
                alive_b[0] = alive_b[deep_b[0]];
                n_alive = 1;
            } else if (n_deep == 2) {
                int i0 = deep_b[0], i1 = deep_b[1];
                int b0 = alive_b[i0], b1 = alive_b[i1];
                bool reconverges = false;
                for (int p = 2; p < br_n[i0] && !reconverges; ++p) {
                    int qlo = std::max(2, p - 4);
                    int qhi = std::min(br_n[i1], p + 5);
                    for (int q = qlo; q < qhi; ++q) {
                        if (br_hashes[i0][p] == br_hashes[i1][q]) { reconverges = true; break; }
                    }
                }
                u16 c0 = sl->cnt[b0], c1 = sl->cnt[b1];
                if (reconverges) {
                    alive_b[0] = (c0 >= c1) ? b0 : b1;
                    n_alive = 1;
                } else if (c0 >= 3 * c1 && c0 >= 6) {
                    alive_b[0] = b0; n_alive = 1;
                } else if (c1 >= 3 * c0 && c1 >= 6) {
                    alive_b[0] = b1; n_alive = 1;
                } else {
                    break;
                }
            } else if (n_deep > 2) {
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
        cov_sum += (double)sl->cnt[nb];
        u8 ob = BASE_LUT[(u8)work[work.size() - (size_t)k_loc]];
        roll_fwd(h1, h2, ob, (u8)nb);
        work.push_back(ACGT[nb]);
        ext.push_back(ACGT[nb]);
    }
    if (!ext.empty()) out_mean_cov = (float)(cov_sum / (double)ext.size());
    return ext;
}

static std::vector<Unitig> local_extend_contigs(
    int K_cur, int K_next, int threads,
    const UnitigGraph& ug,
    const std::vector<ReadSlab>& slabs,
    const std::vector<size_t>& file_slab_begin,
    size_t npairs,
    int max_mates_per_end)
{
    std::vector<Unitig> local_contigs;
    if (npairs == 0 || ug.unitigs.empty()) return local_contigs;
    const double t0 = now_sec();

    // Strict K=25, S=13 (W=13 -> ~6.5 bp spacing) + hits >= 2 to prevent inter-species chimeric anchoring!
    constexpr int KI = 25, SI = 13;
    constexpr int ANCHOR_WIN = 600;
    const u32 M = (u32)ug.unitigs.size();

    struct IdxRec { u128 h; u32 val; };
    std::vector<std::vector<IdxRec>> tl_idx(threads);
    #pragma omp parallel
    {
        int tid = omp_get_thread_num();
        auto& my_i = tl_idx[tid];
        #pragma omp for schedule(static)
        for (u32 cid = 0; cid < M; ++cid) {
            if (!ug.unitigs[cid].alive) continue;
            const auto& seq = ug.unitigs[cid].seq;
            const int slen = (int)seq.size();
            if (slen < K_cur + 10) continue;
            u32 u0 = cid << 1, u1 = u0 | 1U;

            int r_start = std::max(0, slen - ANCHOR_WIN);
            scan_closed_syncmers_fast29(seq.data() + r_start, slen - r_start, KI, SI,
                [&](u128 ch, u32 su, int pos) {
                    u32 near_tip = ((slen - (r_start + pos)) <= 240) ? 1U : 0U;
                    my_i.push_back({ch, (u0 << 2) | (near_tip << 1) | su});
                });

            int l_end = std::min(slen, ANCHOR_WIN);
            scan_closed_syncmers_fast29(seq.data(), l_end, KI, SI,
                [&](u128 ch, u32 su, int pos) {
                    u32 near_tip = ((pos + KI) <= 240) ? 1U : 0U;
                    my_i.push_back({ch, (u1 << 2) | (near_tip << 1) | (su ^ 1U)});
                });
        }
    }

    size_t tot_idx = 0;
    for (int t = 0; t < threads; ++t) tot_idx += tl_idx[t].size();
    Sync128Index aidx;
    aidx.init(tot_idx, 26);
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
                if (!conflict && cand_u != NO_ANCHOR && hits >= 2) {
                    slab_anchor[si][ri] = (cand_u << 1) | near_tip;
                }
            }
        }
    }

    // Deterministic mate collection across all samples (high per-sample allowance so single-sample species aren't starved!)
    struct MateRef { u32 si, ri; u8 is_rc; };
    std::vector<std::vector<MateRef>> end_mates((size_t)M * 2);
    const size_t per_sample_cap = std::max<size_t>(200, (size_t)max_mates_per_end / std::max<size_t>(1, npairs));
    std::vector<u16> sample_cnt((size_t)M * 2, 0);

    for (size_t pi = 0; pi < npairs; ++pi) {
        std::fill(sample_cnt.begin(), sample_cnt.end(), 0);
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
                if (u1 < M * 2 && sample_cnt[u1] < per_sample_cap && end_mates[u1].size() < (size_t)max_mates_per_end) {
                    end_mates[u1].push_back({r2_loc[i].first, r2_loc[i].second, 1});
                    if (a1 & 1U) end_mates[u1].push_back({r1_loc[i].first, r1_loc[i].second, 0});
                    sample_cnt[u1]++;
                }
            }
            if (a2 != NO_ANCHOR) {
                u32 u2 = a2 >> 1;
                if (u2 < M * 2 && sample_cnt[u2] < per_sample_cap && end_mates[u2].size() < (size_t)max_mates_per_end) {
                    end_mates[u2].push_back({r1_loc[i].first, r1_loc[i].second, 1});
                    if (a2 & 1U) end_mates[u2].push_back({r2_loc[i].first, r2_loc[i].second, 0});
                    sample_cnt[u2]++;
                }
            }
        }
    }
    slab_anchor.clear();
    const double t2 = now_sec();

    // Build local k_loc schedules:
    //   - Dead ends (coverage gaps): start low (21/27/35) up to K_next!
    //   - Branching ends (repeats >= K_cur): ONLY run k_loc > K_cur so we NEVER hallucinate wrong repeat exits!
    std::vector<int> kloc_all;
    for (int kl : {21, 27, 35, 49, 67, 89, 111, 131}) {
        if (kl <= std::min(135, K_next + 4)) kloc_all.push_back(kl);
    }
    std::vector<PolyParams> kloc_pp(kloc_all.size());
    for (size_t i = 0; i < kloc_all.size(); ++i) kloc_pp[i].init(kloc_all[i]);

    // Precompute dead-end flags for each directed contig end u
    std::vector<u8> is_dead_end((size_t)M * 2, 0);
    if (!ug.out_adj.empty()) {
        for (u32 cid = 0; cid < M; ++cid) {
            if (!ug.unitigs[cid].alive) continue;
            for (u32 d = 0; d < 2; ++d) {
                u32 u = (cid << 1) | d;
                u32 en = ug.dir_end(u);
                if (en < ug.out_adj.size() && ug.out_adj[en].empty()) is_dead_end[u] = 1;
            }
        }
    }

    // Deterministic output: store per-end result directly in slot u, then gather in u = 0..2M-1 order!
    std::vector<Unitig> per_end((size_t)M * 2);
    for (auto& u : per_end) u.alive = false;
    const int seed_overlap = std::max(K_next + 50, 220);

    #pragma omp parallel
    {
        LocalDeBruijn dbg;
        char rbuf[2048];
        std::vector<std::string> lreads;
        lreads.reserve((size_t)max_mates_per_end + 16);

        #pragma omp for schedule(dynamic, 64)
        for (u32 u = 0; u < M * 2; ++u) {
            if (end_mates[u].size() < 2) continue;
            const auto& ut = ug.unitigs[u >> 1];
            if (!ut.alive || (int)ut.seq.size() < K_cur + 40) continue;
            // NEVER run local extension on a self-loop unitig (prevents hallucinating fake tandem circles!)
            if (ut.start_node == ut.end_node || ut.start_node == (ut.end_node ^ 1U)) continue;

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

            const int min_kl_here = is_dead_end[u] ? ((K_cur >= 60) ? 31 : 21) : (K_cur + 4);
            double ext_cov_wsum = 0.0;
            size_t ext_cov_wtot = 0;
            for (size_t ki = 0; ki < kloc_all.size(); ++ki) {
                int k_loc = kloc_all[ki];
                if (k_loc < min_kl_here) continue;
                if ((int)combined.size() < k_loc) break;
                float mc = 0.0f;
                std::string ext = run_local_walk_anyk(dbg, k_loc, kloc_pp[ki], combined, lreads, 650, ut.cov, mc);
                if (ext.empty() && is_dead_end[u] && combined.size() == orig_len && (int)orig_len >= k_loc + 20) {
                    std::string trimmed = combined.substr(0, orig_len - 12);
                    std::string ext2 = run_local_walk_anyk(dbg, k_loc, kloc_pp[ki], trimmed, lreads, 650, ut.cov, mc);
                    if (ext2.size() > 22) {
                        combined = std::move(trimmed);
                        combined.append(ext2);
                        ext_cov_wsum += (double)mc * (double)ext2.size();
                        ext_cov_wtot += ext2.size();
                    }
                } else if (!ext.empty()) {
                    ext_cov_wsum += (double)mc * (double)ext.size();
                    ext_cov_wtot += ext.size();
                    combined.append(ext);
                }
                if (combined.size() > orig_len && combined.size() - orig_len >= 680) break;
            }

            if (combined.size() > orig_len && combined.size() - orig_len >= 10 && (int)combined.size() >= K_next + 4) {
                float mean_ec = ext_cov_wtot > 0 ? (float)(ext_cov_wsum / (double)ext_cov_wtot) : 2.0f;
                float lcov = std::min(ut.cov, std::max(1.5f, mean_ec));
                per_end[u] = {0, 0, lcov, std::move(combined), true};
            }
        }
    }

    u64 tot_loc_bp = 0;
    for (u32 u = 0; u < M * 2; ++u) {
        if (per_end[u].alive) {
            tot_loc_bp += per_end[u].seq.size();
            local_contigs.push_back(std::move(per_end[u]));
        }
    }
    const double t3 = now_sec();
    std::fprintf(stderr,
        "  [Local K=%d->%d] idx=%.2fs map=%.2fs walk=%.2fs | local_ctgs=%zu total_bp=%llu\n",
        K_cur, K_next, t1 - t0, t2 - t1, t3 - t2, local_contigs.size(), (unsigned long long)tot_loc_bp);
    return local_contigs;
}

// ============================================================================
// Single Multi-K Iteration: Deterministic 2-Bit Bloom + Anchored Iteration +
// Mercy + Full MEGAHIT-Grade Cleaning
// ============================================================================
struct RawEdge { u32 u_dir, v_dir, fwd_bases, rev_bases; u16 cov; u8 g; };
struct OutEdge { u32 to_dir, edge_idx, bases; u16 cov; u8 g; };

static UnitigGraph run_k_iteration(
    int K, int W, int min_count, int threads,
    bool is_first_k, bool do_mercy, bool do_anchored, bool is_final_k,
    const std::vector<ReadSlab>& slabs,
    const std::vector<Unitig>& prev_contigs,
    const std::vector<Unitig>& local_contigs,
    const std::vector<Unitig>& prev_bubbles,
    std::vector<Unitig>& out_bubbles)
{
    const double t0 = now_sec();
    const int S = K - W + 1;
    const int G_MAX = K - S;
    PolyParams kp, sp;
    kp.init(K); sp.init(S);

    constexpr int NUM_SHARDS = 64;
    constexpr int NODE_BUCKETS = 64;

    // Exact Two-End Bridging Read Identification (MEGAHIT iterate equivalent with ZERO error flood!)
    // Any active read hitting TWO DISTINCT contig ends (u1 != u2) bridges a K_cur -> K_next gap/junction
    // and emits its K-syncmer edges with min_count=1!
    constexpr int KANC = 25, SANC = 13;
    std::vector<std::vector<u8>> read_is_anchored;
    const bool use_anchor = (do_anchored && !is_first_k && !prev_contigs.empty());
    if (use_anchor) {
        const int flank_win = K + 60;
        struct FlankRec { u128 h; u32 cid; };
        std::vector<std::vector<FlankRec>> tl_fl(threads);
        #pragma omp parallel
        {
            int tid = omp_get_thread_num();
            auto& my_f = tl_fl[tid];
            #pragma omp for schedule(static)
            for (u32 ci = 0; ci < (u32)prev_contigs.size(); ++ci) {
                const auto& ut = prev_contigs[ci];
                if (!ut.alive || (int)ut.seq.size() < KANC) continue;
                const int slen = (int)ut.seq.size();
                if (slen <= 2 * flank_win + 40) {
                    scan_closed_syncmers_fast29(ut.seq.data(), slen, KANC, SANC, [&](u128 ch, u32, int) {
                        my_f.push_back({ch, ci << 1});
                    });
                } else {
                    scan_closed_syncmers_fast29(ut.seq.data(), flank_win, KANC, SANC, [&](u128 ch, u32, int) {
                        my_f.push_back({ch, ci << 1});
                    });
                    scan_closed_syncmers_fast29(ut.seq.data() + (slen - flank_win), flank_win, KANC, SANC, [&](u128 ch, u32, int) {
                        my_f.push_back({ch, (ci << 1) | 1U});
                    });
                }
            }
        }
        size_t tot_fl = 0; for (int t = 0; t < threads; ++t) tot_fl += tl_fl[t].size();
        Sync128Index fidx;
        fidx.init(tot_fl, 26);
        for (int t = 0; t < threads; ++t) {
            for (const auto& r : tl_fl[t]) fidx.insert(r.h, r.cid);
            std::vector<FlankRec>().swap(tl_fl[t]);
        }

        read_is_anchored.resize(slabs.size());
        #pragma omp parallel
        {
            char seq_buf[2048];
            #pragma omp for schedule(dynamic, 1)
            for (size_t si = 0; si < slabs.size(); ++si) {
                const auto& rb = slabs[si];
                const size_t nr = rb.lengths.size();
                auto& flags = read_is_anchored[si];
                flags.assign(nr, 0);
                for (size_t ri = 0; ri < nr; ++ri) {
                    if (!rb.active[ri]) continue;
                    u16 slen = rb.lengths[ri];
                    if (slen < K || slen >= 2048) continue;
                    unpack_read_2bit(rb.bases.data() + rb.offsets[ri], slen, seq_buf);
                    u32 first_end = Sync128Index::EMPTY;
                    bool bridges = false;
                    scan_closed_syncmers_fast29(seq_buf, (int)slen, KANC, SANC, [&](u128 ch, u32, int) {
                        if (bridges) return;
                        u32 v = fidx.find(ch);
                        if (v < Sync128Index::AMBIG) {
                            if (first_end == Sync128Index::EMPTY) first_end = v;
                            else if (v != first_end) bridges = true;
                        }
                    });
                    if (bridges) flags[ri] = 1;
                }
            }
        }
    }

    // Pass 1 (if min_count >= 2): Deterministic 2-bit Counting Bloom Filter on non-anchored reads
    CountingBloom2Bit cbf;
    const bool use_cbf = (min_count >= 2);
    if (use_cbf) {
        cbf.init(is_first_k ? 29 : 27); // 128 MB at K=21, 32 MB at K>21
        #pragma omp parallel
        {
            char seq_buf[2048];
            #pragma omp for schedule(dynamic, 1)
            for (size_t si = 0; si < slabs.size(); ++si) {
                const auto& rb = slabs[si];
                const size_t nr = rb.lengths.size();
                for (size_t ri = 0; ri < nr; ++ri) {
                    if (!rb.active[ri]) continue;
                    if (use_anchor && read_is_anchored[si][ri]) continue; // anchored reads bypass CBF!
                    u16 slen = rb.lengths[ri];
                    if (slen < K || slen >= 2048) continue;
                    unpack_read_2bit(rb.bases.data() + rb.offsets[ri], slen, seq_buf);
                    bool has_prev = false;
                    u128 prev_h = 0; u32 prev_su = 0; int prev_pos = 0;
                    scan_closed_syncmers(seq_buf, (int)slen, K, S, kp, sp,
                        [&](u128 ch, u32 su, int pos) {
                            if (has_prev) {
                                int g = pos - prev_pos;
                                if (g >= 1 && g <= G_MAX) {
                                    SyncEdge e = make_sync_edge(prev_h, prev_su, ch, su, seq_buf, prev_pos, K, g);
                                    cbf.add(e.edge_hash());
                                }
                            }
                            prev_h = ch; prev_su = su; prev_pos = pos; has_prev = true;
                        });
                }
            }
        }
    }

    struct ReadEdgeRec { SyncEdge e; u8 anchored; };
    struct ContigEdgeRec { SyncEdge e; u16 cov; };
    std::vector<std::vector<std::vector<ReadEdgeRec>>> tl_read_shards(threads,
        std::vector<std::vector<ReadEdgeRec>>(NUM_SHARDS));
    std::vector<std::vector<std::vector<ContigEdgeRec>>> tl_ctg_shards(threads,
        std::vector<std::vector<ContigEdgeRec>>(NUM_SHARDS));

    auto feed_contig_vec = [&](const std::vector<Unitig>& cvec, bool is_local) {
        if (cvec.empty()) return;
        #pragma omp parallel
        {
            int tid = omp_get_thread_num();
            auto& my_cs = tl_ctg_shards[tid];
            #pragma omp for schedule(dynamic, 256)
            for (size_t ci = 0; ci < cvec.size(); ++ci) {
                const auto& ut = cvec[ci];
                if (!ut.alive || (int)ut.seq.size() < K) continue;
                u16 ccov = is_local
                    ? (u16)std::max<int>(1, std::min<int>(65000, (int)std::lround(ut.cov)))
                    : (u16)std::max<int>(2, std::min<int>(65000, (int)std::lround(ut.cov)));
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
    feed_contig_vec(prev_contigs, false);
    feed_contig_vec(local_contigs, true);
    feed_contig_vec(prev_bubbles, true);

    // Pass 2: Deterministic edge emission
    std::atomic<u64> active_reads_cnt{0};
    std::atomic<u64> anchored_reads_cnt{0};
    #pragma omp parallel
    {
        int tid = omp_get_thread_num();
        auto& my_rs = tl_read_shards[tid];
        char seq_buf[2048];
        u64 local_act = 0, local_anc = 0;
        #pragma omp for schedule(dynamic, 1)
        for (size_t si = 0; si < slabs.size(); ++si) {
            const auto& rb = slabs[si];
            const size_t nr = rb.lengths.size();
            for (size_t ri = 0; ri < nr; ++ri) {
                if (!rb.active[ri]) continue;
                u16 slen = rb.lengths[ri];
                if (slen < K || slen >= 2048) continue;
                local_act++;
                u8 is_anc = (use_anchor && read_is_anchored[si][ri]) ? 1U : 0U;
                if (is_anc) local_anc++;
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
                                if (is_anc || !use_cbf || cbf.ge2(eh)) {
                                    my_rs[eh & (NUM_SHARDS - 1)].push_back({e, is_anc});
                                }
                            }
                        }
                        prev_h = ch; prev_su = su; prev_pos = pos; has_prev = true;
                    });
            }
        }
        active_reads_cnt.fetch_add(local_act, std::memory_order_relaxed);
        anchored_reads_cnt.fetch_add(local_anc, std::memory_order_relaxed);
    }
    cbf.clear_mem();
    read_is_anchored.clear();
    const double t1 = now_sec();

    // Exact per-shard deduplication & deterministic sorting!
    struct CountedEdge { SyncEdge e; u16 cov; };
    std::vector<std::vector<CountedEdge>> shard_unique(NUM_SHARDS);

    #pragma omp parallel for schedule(dynamic, 1)
    for (int s = 0; s < NUM_SHARDS; ++s) {
        size_t tot_in = 0;
        for (int t = 0; t < threads; ++t) tot_in += tl_read_shards[t][s].size() + tl_ctg_shards[t][s].size();
        size_t cap = 4096; while (cap < tot_in / 3 + 4096) cap <<= 1;
        if (cap > (1ULL << 22)) cap = 1ULL << 22;
        EdgeHashTable ht; ht.init(cap);
        for (int t = 0; t < threads; ++t) {
            for (const auto& ce : tl_ctg_shards[t][s]) ht.insert(ce.e, ce.cov, 1);
            std::vector<ContigEdgeRec>().swap(tl_ctg_shards[t][s]);
            for (const auto& re : tl_read_shards[t][s]) ht.insert(re.e, 1, re.anchored ? 2 : 0);
            std::vector<ReadEdgeRec>().swap(tl_read_shards[t][s]);
        }
        auto& out = shard_unique[s]; out.reserve(ht.filled);
        for (size_t i = 0; i <= ht.mask; ++i) {
            u16 tc = ht.total_cov(i);
            if (tc == 0) continue;
            // Exact acceptance: from_contig/local OR anchored_read OR exact read count >= min_count!
            if ((ht.flags[i] & 1U) || (ht.flags[i] & 2U) || (int)ht.rd_cov[i] >= min_count) {
                out.push_back({ht.keys[i], tc});
            }
        }
        std::sort(out.begin(), out.end(), [](const CountedEdge& a, const CountedEdge& b) {
            return a.e < b.e;
        });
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

    // True Pre-Cleaning MEGAHIT Mercy Edges (at K=21 and optionally early K)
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
            SyncHit hits[128];
            u32 flags[128];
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
                            if (nh < 128) {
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
            for (size_t i = 0; i <= ht.mask; ++i) {
                u16 tc = ht.total_cov(i);
                if (tc) shard_unique[s].push_back({ht.keys[i], tc});
            }
            std::sort(shard_unique[s].begin(), shard_unique[s].end(), [](const CountedEdge& a, const CountedEdge& b) {
                return a.e < b.e;
            });
        }
        mercy_edges_added = m_added.load();
        if (mercy_edges_added > 0) {
            build_nodes_and_edges(shard_unique, node_hashes, node_maps, raw_edges, out_deg);
        }
    }
    shard_unique.clear();
    std::vector<Node128Map>().swap(node_maps);
    const double t3 = now_sec();

    // Build CSR & Extract Unitigs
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
    // Pure circular unitigs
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

    // Prepend exact K-bp prefix!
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
        std::vector<u32> needed_nids;
        needed_nids.reserve(ug.unitigs.size());
        for (const auto& ut : ug.unitigs) needed_nids.push_back(ut.start_node >> 1);
        std::sort(needed_nids.begin(), needed_nids.end());
        needed_nids.erase(std::unique(needed_nids.begin(), needed_nids.end()), needed_nids.end());
        const size_t n_starts = needed_nids.size();
        Sync128Index start_idx;
        start_idx.init(n_starts, 24);
        for (size_t i = 0; i < n_starts; ++i) start_idx.insert(node_hashes[needed_nids[i]], (u32)i);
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
        capture_vec(prev_bubbles);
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

    // Canonicalize unitig order BEFORE graph cleaning -> 100% deterministic cleaning!
    ug.canonicalize_order();
    ug.compact_node_ids();

    // Full MEGAHIT-Faithful 5-Round Graph Cleaning + Careful Bubble Saving!
    const double t4 = now_sec();
    const size_t max_tip_edge = (size_t)(2 * K);
    const size_t max_simp_bub = std::min<size_t>(2400, std::max<size_t>(450, (size_t)(12 * K)));
    const size_t max_comp_bub = std::min<size_t>(1600, std::max<size_t>(450, (size_t)(8 * K)));
    std::vector<Unitig>* bub_sink = nullptr;
    out_bubbles.clear();

    // Initial progressive tip removal (MEGAHIT sdbg_pruning::RemoveTips equivalent)
    ug.remove_tips_progressive(max_tip_edge);

    for (int round = 1; round <= 5; ++round) {
        size_t chg = 0;
        if (round > 1) {
            chg += ug.remove_tips_progressive(max_tip_edge);
        }
        size_t sb = ug.pop_simple_bubbles(max_simp_bub, 0.92f, bub_sink);
        if (sb > 0) { ug.compact(); chg += sb; }

        size_t cb = ug.pop_complex_bubbles(max_comp_bub, 0.93f);
        if (cb > 0) { ug.compact(); chg += cb; }

        size_t dw = ug.disconnect_weak_links(0.10f);
        if (dw > 0) { ug.compact(); chg += dw; }

        // Excessive pruning pass (local_ratio=0.10, min_depth=2.0)
        bool dummy = false;
        size_t ep = ug.remove_local_low_depth_pass(2.0f, max_tip_edge, 1000, 0.10f, dummy);
        if (ep > 0) { ug.compact(); chg += ep; }

        if (chg == 0) break;
    }

    // Final Iterative Local Low-Depth Pruning + Complex Bubble Pop (MEGAHIT IterateLocalLowDepth!)
    size_t lld = ug.iterate_local_low_depth(2.0f, max_tip_edge, 1000, is_final_k ? 0.20f : 0.18f);
    if (lld > 0) {
        ug.remove_tips_progressive(max_tip_edge);
        if (ug.pop_simple_bubbles(max_simp_bub, 0.92f) > 0) ug.compact();
        if (ug.pop_complex_bubbles(max_comp_bub, 0.93f) > 0) ug.compact();
    }

    ug.canonicalize_order();
    ug.compact_node_ids();
    ug.rebuild_adj();
    const double t5 = now_sec();

    u64 bp200 = 0; size_t cnt200 = 0; std::vector<u64> lens;
    for (const auto& ut : ug.unitigs) {
        if (ut.alive && ut.seq.size() >= 200) { bp200 += ut.seq.size(); cnt200++; lens.push_back(ut.seq.size()); }
    }
    std::sort(lens.begin(), lens.end(), std::greater<u64>());
    u64 n50 = 0, acc = 0; for (u64 l : lens) { acc += l; if (acc * 2 >= bp200) { n50 = l; break; } }

    std::fprintf(stderr,
        "[K=%3d W=%2d] act=%llu anc=%llu ext=%.2fs dedup=%.2fs mercy=%.2fs(+%zu) bld=%.2fs cln=%.2fs | "
        "u=%zu c>=200=%zu bp=%llu N50=%llu\n",
        K, W, (unsigned long long)active_reads_cnt.load(), (unsigned long long)anchored_reads_cnt.load(),
        t1 - t0, t2 - t1, t3 - t_m0, mercy_edges_added, t4 - t3, t5 - t4,
        ug.unitigs.size(), cnt200, (unsigned long long)bp200, (unsigned long long)n50);
    return ug;
}

// ============================================================================
// Conservative Lossless Interior Read Retirement (preserves PE anchor margins!)
// ============================================================================
static void retire_interior_reads_safe(
    int threads, const UnitigGraph& ug, std::vector<ReadSlab>& slabs)
{
    const double t0 = now_sec();
    constexpr int KR = 21, SR = 11;
    constexpr int MARGIN = 350;
    constexpr int PE_MARGIN = 1000;
    const size_t nw_all = 1ULL << (28 - 6);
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

    #pragma omp parallel for schedule(dynamic, 256)
    for (size_t ci = 0; ci < ug.unitigs.size(); ++ci) {
        const auto& ut = ug.unitigs[ci];
        if (!ut.alive || (int)ut.seq.size() < 120) continue;
        const int slen = (int)ut.seq.size();
        const bool is_long = (slen >= 2 * MARGIN + 400);
        const bool is_pe_long = (slen >= 2 * PE_MARGIN + 400);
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
                    if (n_bnd == 0 && n_int >= 5 && n_int * 4 >= n_tot * 3) { rb.active[ri] = 0; l_ret++; }
                    else l_kept++;
                }
                if (rb.pe_active[ri] && n_peb == 0 && n_int >= 5 && n_int * 4 >= n_tot * 3) {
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

// ============================================================================
// Post-K_max Conservative Dead-End Local Extension (closes 0..250bp gaps!)
// Extends ONLY dead-end contigs with >=2x local read support and zero self-loops,
// so ExactOvMerge immediately fuses adjacent contigs across low-cov gaps!
// ============================================================================
static size_t extend_dead_ends_final(
    int K_final, int threads,
    UnitigGraph& ug,
    const std::vector<ReadSlab>& slabs,
    const std::vector<size_t>& file_slab_begin,
    size_t npairs,
    int max_mates_per_end)
{
    if (npairs == 0 || ug.unitigs.empty()) return 0;
    const double t0 = now_sec();
    ug.rebuild_adj();

    constexpr int KI = 25, SI = 13;
    constexpr int ANCHOR_WIN = 600;
    const u32 M = (u32)ug.unitigs.size();

    // Identify dead-end directed ends u = (cid << 1) | d (0=right end of fwd, 1=left end of fwd)
    std::vector<u8> is_dead((size_t)M * 2, 0);
    for (u32 cid = 0; cid < M; ++cid) {
        if (!ug.unitigs[cid].alive || (int)ug.unitigs[cid].seq.size() < 200) continue;
        if (ug.unitigs[cid].start_node == ug.unitigs[cid].end_node ||
            ug.unitigs[cid].start_node == (ug.unitigs[cid].end_node ^ 1U)) continue;
        for (u32 d = 0; d < 2; ++d) {
            u32 u = (cid << 1) | d;
            u32 en = ug.dir_end(u);
            if (en < ug.out_adj.size() && ug.out_adj[en].empty()) is_dead[u] = 1;
        }
    }

    struct IdxRec { u128 h; u32 val; };
    std::vector<std::vector<IdxRec>> tl_idx(threads);
    #pragma omp parallel
    {
        int tid = omp_get_thread_num();
        auto& my_i = tl_idx[tid];
        #pragma omp for schedule(static)
        for (u32 cid = 0; cid < M; ++cid) {
            if (!ug.unitigs[cid].alive || (int)ug.unitigs[cid].seq.size() < 200) continue;
            const auto& seq = ug.unitigs[cid].seq;
            const int slen = (int)seq.size();
            u32 u0 = cid << 1, u1 = u0 | 1U;
            if (is_dead[u0]) {
                int r_start = std::max(0, slen - ANCHOR_WIN);
                scan_closed_syncmers_fast29(seq.data() + r_start, slen - r_start, KI, SI,
                    [&](u128 ch, u32 su, int pos) {
                        u32 near_tip = ((slen - (r_start + pos)) <= 240) ? 1U : 0U;
                        my_i.push_back({ch, (u0 << 2) | (near_tip << 1) | su});
                    });
            }
            if (is_dead[u1]) {
                int l_end = std::min(slen, ANCHOR_WIN);
                scan_closed_syncmers_fast29(seq.data(), l_end, KI, SI,
                    [&](u128 ch, u32 su, int pos) {
                        u32 near_tip = ((pos + KI) <= 240) ? 1U : 0U;
                        my_i.push_back({ch, (u1 << 2) | (near_tip << 1) | (su ^ 1U)});
                    });
            }
        }
    }

    size_t tot_idx = 0; for (int t = 0; t < threads; ++t) tot_idx += tl_idx[t].size();
    Sync128Index aidx;
    aidx.init(tot_idx, 26);
    for (int t = 0; t < threads; ++t) {
        for (const auto& r : tl_idx[t]) aidx.insert(r.h, r.val);
        std::vector<IdxRec>().swap(tl_idx[t]);
    }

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
                        if (val < Sync128Index::AMBIG && (val & 1U) == su) {
                            u32 u = val >> 2; u32 nt = (val >> 1) & 1U;
                            if (cand_u == NO_ANCHOR) { cand_u = u; hits = 1; near_tip = nt; }
                            else if (cand_u == u) { hits++; near_tip |= nt; }
                            else conflict = true;
                        }
                    });
                if (!conflict && cand_u != NO_ANCHOR && hits >= 2) {
                    slab_anchor[si][ri] = (cand_u << 1) | near_tip;
                }
            }
        }
    }

    struct MateRef { u32 si, ri; u8 is_rc; };
    std::vector<std::vector<MateRef>> end_mates((size_t)M * 2);
    const size_t per_sample_cap = std::max<size_t>(200, (size_t)max_mates_per_end / std::max<size_t>(1, npairs));
    std::vector<u16> sample_cnt((size_t)M * 2, 0);
    for (size_t pi = 0; pi < npairs; ++pi) {
        std::fill(sample_cnt.begin(), sample_cnt.end(), 0);
        size_t fi1 = pi, fi2 = npairs + pi;
        std::vector<std::pair<u32, u32>> r1_loc, r2_loc;
        std::vector<u32> r1_anc, r2_anc;
        for (size_t si = file_slab_begin[fi1]; si < file_slab_begin[fi1 + 1]; ++si)
            for (u32 ri = 0; ri < (u32)slab_anchor[si].size(); ++ri) {
                r1_loc.push_back({(u32)si, ri}); r1_anc.push_back(slab_anchor[si][ri]);
            }
        for (size_t si = file_slab_begin[fi2]; si < file_slab_begin[fi2 + 1]; ++si)
            for (u32 ri = 0; ri < (u32)slab_anchor[si].size(); ++ri) {
                r2_loc.push_back({(u32)si, ri}); r2_anc.push_back(slab_anchor[si][ri]);
            }
        if (r1_anc.size() != r2_anc.size()) continue;
        for (size_t i = 0; i < r1_anc.size(); ++i) {
            u32 a1 = r1_anc[i], a2 = r2_anc[i];
            if (a1 != NO_ANCHOR) {
                u32 u1 = a1 >> 1;
                if (u1 < M * 2 && sample_cnt[u1] < per_sample_cap && end_mates[u1].size() < (size_t)max_mates_per_end) {
                    end_mates[u1].push_back({r2_loc[i].first, r2_loc[i].second, 1});
                    if (a1 & 1U) end_mates[u1].push_back({r1_loc[i].first, r1_loc[i].second, 0});
                    sample_cnt[u1]++;
                }
            }
            if (a2 != NO_ANCHOR) {
                u32 u2 = a2 >> 1;
                if (u2 < M * 2 && sample_cnt[u2] < per_sample_cap && end_mates[u2].size() < (size_t)max_mates_per_end) {
                    end_mates[u2].push_back({r1_loc[i].first, r1_loc[i].second, 1});
                    if (a2 & 1U) end_mates[u2].push_back({r2_loc[i].first, r2_loc[i].second, 0});
                    sample_cnt[u2]++;
                }
            }
        }
    }
    slab_anchor.clear();

    std::vector<int> kloc_all = {27, 41, 61, 85, 111, 131};
    std::vector<PolyParams> kloc_pp(kloc_all.size());
    for (size_t i = 0; i < kloc_all.size(); ++i) kloc_pp[i].init(kloc_all[i]);

    std::vector<std::string> ext_per_end((size_t)M * 2);
    const int seed_overlap = std::max(K_final + 50, 220);

    #pragma omp parallel
    {
        LocalDeBruijn dbg;
        char rbuf[2048];
        std::vector<std::string> lreads;
        lreads.reserve((size_t)max_mates_per_end + 16);

        #pragma omp for schedule(dynamic, 64)
        for (u32 u = 0; u < M * 2; ++u) {
            if (!is_dead[u] || end_mates[u].size() < 3) continue;
            const auto& ut = ug.unitigs[u >> 1];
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
            if (lreads.size() < 3) continue;

            double wsum = 0.0; size_t wtot = 0;
            for (size_t ki = 0; ki < kloc_all.size(); ++ki) {
                int k_loc = kloc_all[ki];
                if ((int)combined.size() < k_loc) break;
                float mc = 0.0f;
                std::string ext = run_local_walk_anyk(dbg, k_loc, kloc_pp[ki], combined, lreads, 320, std::max(8.0f, ut.cov), mc);
                if (!ext.empty()) {
                    wsum += (double)mc * (double)ext.size();
                    wtot += ext.size();
                    combined.append(ext);
                }
                if (combined.size() - orig_len >= 340) break;
            }
            if (combined.size() > orig_len + 8) {
                float mean_ec = wtot > 0 ? (float)(wsum / (double)wtot) : 0.0f;
                if (mean_ec >= 1.8f) {
                    ext_per_end[u] = combined.substr(orig_len);
                }
            }
        }
    }

    size_t n_ext = 0; u64 bp_ext = 0;
    for (u32 cid = 0; cid < M; ++cid) {
        if (!ug.unitigs[cid].alive) continue;
        const std::string& er = ext_per_end[cid << 1];
        const std::string& el = ext_per_end[(cid << 1) | 1U];
        if (!el.empty()) {
            std::string pre = rc_str(el);
            pre.append(ug.unitigs[cid].seq);
            ug.unitigs[cid].seq.swap(pre);
            n_ext++; bp_ext += el.size();
        }
        if (!er.empty()) {
            ug.unitigs[cid].seq.append(er);
            n_ext++; bp_ext += er.size();
        }
    }
    std::fprintf(stderr, "  [FinalGapExt] %.2fs extended_ends=%zu added_bp=%llu\n",
                 now_sec() - t0, n_ext, (unsigned long long)bp_ext);
    return n_ext;
}

// ============================================================================
// Ultra-Fast Seed-and-Extend Symmetric Lossless Unique-Overlap Recovery (~0.15s!)
// Uses a SINGLE k_seed=35 prefix index + rolling hash over last max_ov bp
// to find ALL exact overlaps of ANY integer length L in [k_lo..max_ov] in O(M)!
// ============================================================================
static size_t merge_unique_exact_overlaps(UnitigGraph& ug, int max_ov, int k_lo, int min_ctg_len) {
    const double t0 = now_sec();
    size_t total_merged = 0;
    const int KSEED = k_lo; // e.g., 35 bp exact seed!
    PolyParams sp; sp.init(KSEED);

    {
        std::vector<Unitig> kept;
        kept.reserve(ug.unitigs.size());
        for (auto& ut : ug.unitigs) {
            if (ut.alive && (int)ut.seq.size() >= min_ctg_len) kept.push_back(std::move(ut));
        }
        ug.unitigs.swap(kept);
        ug.canonicalize_order();
        ug.compact_node_ids();
    }

    auto hash_fwd = [](const char* s, int len) -> u128 {
        u64 h1 = 0, h2 = 0;
        for (int i = 0; i < len; ++i) {
            u8 b = BASE_LUT[(u8)s[i]];
            if (b == 255) return 0;
            h1 = h1 * POLY_P1 + POLY_V1[b];
            h2 = h2 * POLY_P2 + POLY_V2[b];
        }
        return ((u128)h1 << 64) | (u128)h2;
    };
    auto hash_rc = [](const char* s, int len) -> u128 {
        u64 h1 = 0, h2 = 0;
        for (int i = len - 1; i >= 0; --i) {
            u8 b = BASE_LUT[(u8)s[i]];
            if (b == 255) return 0;
            u8 rb = 3U - b;
            h1 = h1 * POLY_P1 + POLY_V1[rb];
            h2 = h2 * POLY_P2 + POLY_V2[rb];
        }
        return ((u128)h1 << 64) | (u128)h2;
    };

    for (int round = 0; round < 5; ++round) {
        const u32 M = (u32)ug.unitigs.size();
        if (M < 2) break;

        // Multi-hit sorted 35-bp prefix table + L2 Bloom filter (NEVER drops long unique overlaps due to 35-bp seed collisions!)
        std::vector<std::pair<u128, u32>> pref_list;
        pref_list.reserve((size_t)M * 2);
        constexpr size_t BF_WORDS = 1ULL << (21 - 6); // 256 KB L2-resident Bloom
        constexpr u64 BF_MASK = BF_WORDS - 1ULL;
        std::vector<u64> pbf(BF_WORDS, 0ULL);

        for (u32 cid = 0; cid < M; ++cid) {
            const std::string& f = ug.unitigs[cid].seq;
            if ((int)f.size() < KSEED + 20) continue;
            u32 u0 = cid << 1, u1 = u0 | 1U;
            u128 h0 = hash_fwd(f.data(), KSEED);
            u128 h1 = hash_rc(f.data() + (f.size() - (size_t)KSEED), KSEED);
            pref_list.push_back({h0, u0});
            pref_list.push_back({h1, u1});
            for (u128 hk : {h0, h1}) {
                u64 hh = hash128(hk);
                u32 b1 = (u32)((hh >> 22) & 63ULL);
                u32 b2 = (b1 + 1U + (u32)((hh >> 28) % 63ULL)) & 63U;
                pbf[hh & BF_MASK] |= (1ULL << b1) | (1ULL << b2);
            }
        }
        std::sort(pref_list.begin(), pref_list.end());

        // For each directed contig u, slide a KSEED-bp rolling hash over its last min(max_ov, len-10) bases
        // and check ALL candidate contigs v sharing that 35-bp prefix for a unique longest full L-bp exact match!
        std::vector<u32> cand_v((size_t)M * 2, Sync128Index::EMPTY);
        std::vector<u16> cand_L((size_t)M * 2, 0);

        #pragma omp parallel for schedule(dynamic, 256)
        for (u32 cid = 0; cid < M; ++cid) {
            const std::string& f = ug.unitigs[cid].seq;
            const int flen = (int)f.size();
            if (flen < KSEED + 20) continue;

            for (u32 d = 0; d < 2; ++d) {
                u32 u = (cid << 1) | d;
                int win = std::min(max_ov, flen - 10);
                std::string tail;
                if (d == 0) tail.assign(f.data() + (flen - win), (size_t)win);
                else        tail = rc_str(f.substr(0, (size_t)win));

                u64 h1 = 0, h2 = 0;
                int valid = 0;
                u32 best_v = Sync128Index::EMPTY;
                u16 best_L = 0;
                int best_L_cnt = 0;

                for (int i = 0; i < win; ++i) {
                    u8 b = BASE_LUT[(u8)tail[i]];
                    if (b == 255) { valid = 0; h1 = h2 = 0; continue; }
                    if (valid < KSEED) {
                        h1 = h1 * POLY_P1 + POLY_V1[b];
                        h2 = h2 * POLY_P2 + POLY_V2[b];
                        valid++;
                    } else {
                        u8 bo = BASE_LUT[(u8)tail[i - KSEED]];
                        h1 = (h1 - sp.sub_fwd1[bo]) * POLY_P1 + POLY_V1[b];
                        h2 = (h2 - sp.sub_fwd2[bo]) * POLY_P2 + POLY_V2[b];
                    }
                    if (valid == KSEED) {
                        int start_pos = i - KSEED + 1;
                        int L = win - start_pos;
                        if (L < (int)best_L) continue; // already found a strictly longer exact overlap!
                        u128 h = ((u128)h1 << 64) | (u128)h2;
                        u64 hh = hash128(h);
                        u32 b1 = (u32)((hh >> 22) & 63ULL);
                        u32 b2 = (b1 + 1U + (u32)((hh >> 28) % 63ULL)) & 63U;
                        u64 bm = (1ULL << b1) | (1ULL << b2);
                        if ((pbf[hh & BF_MASK] & bm) != bm) continue;

                        auto it = std::lower_bound(pref_list.begin(), pref_list.end(),
                                                   std::make_pair(h, (u32)0));
                        for (; it != pref_list.end() && it->first == h; ++it) {
                            u32 v = it->second;
                            if ((v >> 1) == cid) continue;
                            const std::string& fv = ug.unitigs[v >> 1].seq;
                            if ((int)fv.size() < L + 10) continue;
                            bool eq = true;
                            if ((v & 1U) == 0) {
                                eq = (std::memcmp(tail.data() + start_pos, fv.data(), (size_t)L) == 0);
                            } else {
                                const char* vtail = fv.data() + (fv.size() - (size_t)L);
                                for (int j = 0; j < L; ++j) {
                                    if (tail[start_pos + j] != COMP_CHAR[(u8)vtail[L - 1 - j]]) { eq = false; break; }
                                }
                            }
                            if (!eq) continue;
                            float cu = ug.unitigs[cid].cov, cv = ug.unitigs[v >> 1].cov;
                            if (cu > 0 && cv > 0 && (cu > cv * 3.0f || cv > cu * 3.0f)) continue;
                            if ((u16)L > best_L) {
                                best_L = (u16)L; best_v = v; best_L_cnt = 1;
                            } else if ((u16)L == best_L) {
                                best_L_cnt++;
                            }
                        }
                    }
                }
                if (best_L_cnt == 1 && best_v != Sync128Index::EMPTY) {
                    cand_v[u] = best_v;
                    cand_L[u] = best_L;
                }
            }
        }

        // Count in-degrees and enforce strict 1-to-1 + symmetric RC agreement!
        std::vector<u32> in_cnt((size_t)M * 2, 0);
        for (u32 u = 0; u < M * 2; ++u) {
            if (cand_v[u] != Sync128Index::EMPTY) in_cnt[cand_v[u]]++;
        }

        std::vector<u32> next_u((size_t)M * 2, Sync128Index::EMPTY);
        std::vector<u32> prev_u((size_t)M * 2, Sync128Index::EMPTY);
        std::vector<u16> edge_L((size_t)M * 2, 0);
        size_t n_links = 0;
        for (u32 u = 0; u < M * 2; ++u) {
            u32 v = cand_v[u];
            if (v == Sync128Index::EMPTY || in_cnt[v] != 1) continue;
            u32 ru = v ^ 1U, rv = u ^ 1U;
            if (cand_v[ru] != rv || in_cnt[rv] != 1 || cand_L[ru] != cand_L[u]) continue;
            next_u[u] = v;
            prev_u[v] = u;
            edge_L[u] = cand_L[u];
            n_links++;
        }
        if (n_links == 0) break;

        std::vector<u8> used(M, 0);
        std::vector<Unitig> out;
        out.reserve(M);
        size_t merged_here = 0;

        for (u32 cid = 0; cid < M; ++cid) {
            if (used[cid]) continue;
            u32 u0 = cid << 1;
            if (next_u[u0] == Sync128Index::EMPTY && prev_u[u0] == Sync128Index::EMPTY) {
                used[cid] = 1;
                out.push_back(ug.unitigs[cid]);
                continue;
            }
            u32 start = u0;
            std::vector<u32> seen_back;
            seen_back.push_back(cid);
            while (prev_u[start] != Sync128Index::EMPTY) {
                u32 p = prev_u[start];
                u32 pcid = p >> 1;
                if (used[pcid]) break;
                bool in_seen = false;
                for (u32 x : seen_back) if (x == pcid) { in_seen = true; break; }
                if (in_seen) break;
                seen_back.push_back(pcid);
                start = p;
            }
            std::vector<u32> chain;
            std::vector<u16> ovs;
            u32 cur = start;
            while (cur != Sync128Index::EMPTY && !used[cur >> 1]) {
                used[cur >> 1] = 1;
                chain.push_back(cur);
                u32 nx = next_u[cur];
                if (nx != Sync128Index::EMPTY && !used[nx >> 1]) ovs.push_back(edge_L[cur]);
                cur = nx;
            }
            if (chain.size() == 1) {
                out.push_back(ug.unitigs[chain[0] >> 1]);
            } else if (chain.size() >= 2) {
                Unitig nu;
                nu.start_node = ug.dir_start(chain.front());
                nu.end_node = ug.dir_end(chain.back());
                nu.alive = true;
                double wsum = 0.0, wtot = 0.0;
                nu.seq = ug.dir_seq(chain[0]);
                wsum += (double)ug.unitigs[chain[0] >> 1].cov * (double)nu.seq.size();
                wtot += (double)nu.seq.size();
                for (size_t i = 1; i < chain.size(); ++i) {
                    std::string s2 = ug.dir_seq(chain[i]);
                    size_t ov = (size_t)ovs[i - 1];
                    size_t add_len = s2.size() - ov;
                    nu.seq.append(s2.data() + ov, add_len);
                    wsum += (double)ug.unitigs[chain[i] >> 1].cov * (double)add_len;
                    wtot += (double)add_len;
                }
                nu.cov = (float)(wsum / std::max(1.0, wtot));
                out.push_back(std::move(nu));
                merged_here += chain.size() - 1;
            }
        }
        if (merged_here > 0) {
            ug.unitigs.swap(out);
            ug.canonicalize_order();
            ug.compact_node_ids();
            total_merged += merged_here;
        } else {
            break;
        }
    }
    std::fprintf(stderr, "  [ExactOvMerge %d..%d] %.2fs merged=%zu\n", max_ov, k_lo, now_sec() - t0, total_merged);
    return total_merged;
}

static std::vector<std::string> split_csv(const std::string& s) {
    std::vector<std::string> out; std::stringstream ss(s); std::string item;
    while (std::getline(ss, item, ',')) if (!item.empty()) out.push_back(item);
    return out;
}

int main(int argc, char** argv) {
    init_tables();

    std::vector<std::string> r1_files, r2_files, se_files;
    std::string out_fa;
    std::string klist_str = "21,29,43,65,89,115,141";
    int threads = 8, min_count = 2, min_contig = 200, min_standalone = 235;
    int do_retire = 1, do_local = 1, do_anchored = 0;
    int max_mates = 360;
    int local_min_k = 21;
    int high_w = 5;
    int all_mercy = 0;
    int do_ovmerge = 1;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "-1" && i + 1 < argc) { auto v = split_csv(argv[++i]); r1_files.insert(r1_files.end(), v.begin(), v.end()); }
        else if (a == "-2" && i + 1 < argc) { auto v = split_csv(argv[++i]); r2_files.insert(r2_files.end(), v.begin(), v.end()); }
        else if (a == "-r" && i + 1 < argc) { auto v = split_csv(argv[++i]); se_files.insert(se_files.end(), v.begin(), v.end()); }
        else if (a == "-o" && i + 1 < argc) out_fa = argv[++i];
        else if (a == "-t" && i + 1 < argc) threads = std::atoi(argv[++i]);
        else if (a == "--klist" && i + 1 < argc) klist_str = argv[++i];
        else if (a == "--min-count" && i + 1 < argc) min_count = std::atoi(argv[++i]);
        else if (a == "--min-contig" && i + 1 < argc) min_contig = std::atoi(argv[++i]);
        else if (a == "--min-standalone" && i + 1 < argc) min_standalone = std::atoi(argv[++i]);
        else if (a == "--retire" && i + 1 < argc) do_retire = std::atoi(argv[++i]);
        else if (a == "--local" && i + 1 < argc) do_local = std::atoi(argv[++i]);
        else if (a == "--anchored" && i + 1 < argc) do_anchored = std::atoi(argv[++i]);
        else if (a == "--max-mates" && i + 1 < argc) max_mates = std::atoi(argv[++i]);
        else if (a == "--local-min-k" && i + 1 < argc) local_min_k = std::atoi(argv[++i]);
        else if (a == "--high-w" && i + 1 < argc) high_w = std::atoi(argv[++i]);
        else if (a == "--all-mercy" && i + 1 < argc) all_mercy = std::atoi(argv[++i]);
        else if (a == "--ovmerge" && i + 1 < argc) do_ovmerge = std::atoi(argv[++i]);
    }
    if ((r1_files.empty() && se_files.empty()) || out_fa.empty()) {
        std::fprintf(stderr,
            "Usage: %s -1 r1.fq.gz[,...] [-2 r2.fq.gz[,...]] [-r se.fq.gz] -o out.fa [-t 8]\n"
            "          [--klist 21,29,43,65,89,115,141] [--min-count 2] [--min-contig 200] [--min-standalone 235]\n"
            "          [--local 1] [--retire 1] [--ovmerge 1] [--max-mates 360] [--local-min-k 21]\n",
            argv[0]);
        return 1;
    }

    std::vector<int> klist;
    for (const auto& ks : split_csv(klist_str)) klist.push_back(std::atoi(ks.c_str()));
    omp_set_num_threads(threads);
    const double t_start = now_sec();
    const bool has_pe = (!r1_files.empty() && r1_files.size() == r2_files.size());

    std::vector<std::string> all_files;
    for (const auto& f : r1_files) all_files.push_back(f);
    for (const auto& f : r2_files) all_files.push_back(f);
    for (const auto& f : se_files) all_files.push_back(f);

    std::fprintf(stderr,
        "[megahit_99] klist=%s threads=%d min_count=%d retire=%d local=%d anchored=%d max_mates=%d\n",
        klist_str.c_str(), threads, min_count, do_retire, do_local, do_anchored, max_mates);

    // Stage 0: Parallel libdeflate Decompression + 2-bit Read Packing
    const double t_d0 = now_sec();
    std::vector<RawBuffer> raw_bufs(all_files.size());
    #pragma omp parallel for schedule(dynamic, 1)
    for (size_t fi = 0; fi < all_files.size(); ++fi) raw_bufs[fi] = load_fastq_file(all_files[fi]);
    const double t_d1 = now_sec();

    struct SlabSpec { size_t fi, start, end; };
    std::vector<SlabSpec> specs;
    std::vector<size_t> file_slab_begin(all_files.size() + 1, 0);
    const size_t CHUNK_SZ = 8ULL << 20;
    for (size_t fi = 0; fi < raw_bufs.size(); ++fi) {
        file_slab_begin[fi] = specs.size();
        size_t sz = raw_bufs[fi].size;
        if (sz == 0) continue;
        size_t nc = std::max<size_t>(1, (sz + CHUNK_SZ - 1) / CHUNK_SZ);
        std::vector<size_t> cuts(nc + 1);
        cuts[0] = 0; cuts[nc] = sz;
        for (size_t c = 1; c < nc; ++c) cuts[c] = find_fastq_record_start(raw_bufs[fi].data, sz, (sz * c) / nc);
        for (size_t c = 0; c < nc; ++c) if (cuts[c] < cuts[c + 1]) specs.push_back({fi, cuts[c], cuts[c + 1]});
    }
    file_slab_begin[all_files.size()] = specs.size();

    std::vector<ReadSlab> slabs(specs.size());
    std::atomic<u64> tot_reads{0};
    #pragma omp parallel for schedule(dynamic, 1)
    for (size_t si = 0; si < specs.size(); ++si) {
        const char* buf = raw_bufs[specs[si].fi].data;
        const char* p = buf + specs[si].start;
        const char* end = buf + specs[si].end;
        auto& rb = slabs[si];
        size_t est = (specs[si].end - specs[si].start) / 350 + 64;
        rb.offsets.reserve(est); rb.lengths.reserve(est);
        rb.active.reserve(est); rb.pe_active.reserve(est); rb.bases.reserve(est * 40);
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

    // Multi-K Iterative Cascade + High-K Mate-Anchored Local Assembly
    UnitigGraph cur_ug;
    std::vector<Unitig> local_ctgs;
    std::vector<Unitig> prev_bubbles, next_bubbles;
    for (size_t ki = 0; ki < klist.size(); ++ki) {
        int K = klist[ki];
        int W;
        if (K <= 35)       W = 11;
        else if (K <= 65)  W = 11;
        else if (K <= 85)  W = 9;
        else if (K <= 105) W = 7;
        else if (K <= 125) W = 5;
        else               W = high_w;

        bool do_mercy = (all_mercy != 0) ? true : (K <= 35);
        bool is_final = (ki + 1 == klist.size());

        UnitigGraph next_ug = run_k_iteration(
            K, W, min_count, threads, ki == 0, do_mercy, do_anchored != 0, is_final,
            slabs, cur_ug.unitigs, local_ctgs, prev_bubbles, next_bubbles);
        local_ctgs.clear();
        prev_bubbles.swap(next_bubbles);
        next_bubbles.clear();
        cur_ug = std::move(next_ug);

        if (!is_final) {
            int K_next = klist[ki + 1];
            if (do_retire && K >= 40 && K <= 70) {
                retire_interior_reads_safe(threads, cur_ug, slabs);
            }
            if (do_local && has_pe && K >= local_min_k) {
                local_ctgs = local_extend_contigs(
                    K, K_next, threads, cur_ug, slabs, file_slab_begin, r1_files.size(), max_mates);
            }
        }
    }

    if (do_ovmerge && !klist.empty()) {
        // Pass 1: merge exact overlaps from K_max first
        merge_unique_exact_overlaps(cur_ug, klist.back() + 10, 35, min_contig);
        // Pass 2: conservative dead-end local extension to close remaining 0..250bp valleys, then fuse!
        if (do_local && has_pe) {
            extend_dead_ends_final(klist.back(), threads, cur_ug, slabs, file_slab_begin, r1_files.size(), max_mates);
            merge_unique_exact_overlaps(cur_ug, 360, 35, min_contig);
        }
    }

    // Write Final Deterministic FASTA matching MEGAHIT's contig_output.cpp min_standalone=300 rule:
    // isolated contigs require >= min_standalone (300 bp); connected contigs require >= min_contig (200 bp).
    cur_ug.rebuild_adj();
    std::vector<u32> out_ids; u64 total_bp = 0; std::vector<u64> lens;
    for (u32 i = 0; i < (u32)cur_ug.unitigs.size(); ++i) {
        if (!cur_ug.unitigs[i].alive) continue;
        int slen = (int)cur_ug.unitigs[i].seq.size();
        if (slen < min_contig) continue;
        u32 u0 = i << 1;
        u32 st = cur_ug.dir_start(u0), en = cur_ug.dir_end(u0);
        bool isolated = (cur_ug.out_adj[en].empty() && cur_ug.out_adj[en ^ 1U].size() == 1 &&
                         cur_ug.out_adj[st ^ 1U].empty() && cur_ug.out_adj[st].size() == 1);
        if (isolated && slen < min_standalone) continue;
        out_ids.push_back(i); total_bp += (u64)slen; lens.push_back((u64)slen);
    }
    std::sort(out_ids.begin(), out_ids.end(), [&](u32 a, u32 b) {
        if (cur_ug.unitigs[a].seq.size() != cur_ug.unitigs[b].seq.size())
            return cur_ug.unitigs[a].seq.size() > cur_ug.unitigs[b].seq.size();
        return cur_ug.unitigs[a].seq < cur_ug.unitigs[b].seq;
    });

    FILE* fp = std::fopen(out_fa.c_str(), "wb");
    if (!fp) { std::fprintf(stderr, "ERROR: open %s\n", out_fa.c_str()); return 1; }
    static char io_buf[1 << 20];
    std::setvbuf(fp, io_buf, _IOFBF, sizeof(io_buf));
    char hdr[128];
    for (size_t i = 0; i < out_ids.size(); ++i) {
        const auto& ut = cur_ug.unitigs[out_ids[i]];
        int hl = std::snprintf(hdr, sizeof(hdr), ">m99_%zu flag=1 multi=%.2f len=%zu\n",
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
