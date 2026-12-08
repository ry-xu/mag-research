// gpu_count.mm — Metal k-mer counting for gpuasm (Apple unified memory: tables live in shared buffers).
//
// Input: bucket-contiguous super-k-mer records (from gpu_part / CPU), read bytes and previous-k contig bytes.
// For a batch of buckets [b0, b1):
//   kernel cnt_insert: one thread per record; every canonical k-mer goes to its bucket's open-addressing table
//     slot = {tag, count, edges, ccov, rep}: tag = 32 hash bits (home from 32 others) claimed by atomic CAS;
//     count = atomic add; ccov = atomic max (contig pseudo-reads); edges = atomic OR of a seen-once byte, and
//     of a seen-twice byte when the bit was already set (so edge mask = (k+1)-mer count >= 2, i.e. MINE == 2);
//     rep = (record index in batch << 7 | k-mer offset) written by the claiming thread.
//   kernel cnt_extract: one thread per slot; solid slots (count >= minc or ccov > 0) rebuild their canonical
//     k-mer from rep and append {key words, count, edge mask} to the bucket's output range.
// Expected false merges (equal 32-bit tag on the probe path): ~ inserts * probe_len / 2^32, about 2 for Lonar k=21.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "gpu_count.h"
#include "gpu_mem.h"

static const char* CSRC = R"MSL(
#include <metal_stdlib>
using namespace metal;

struct CP {
  uint K, W, minc, nrec;
  ulong RB;        // read bytes; record addresses >= RB point into the contig buffer
  ulong rec0;      // first record of the batch (global index)
  uint b0, nb;     // batch buckets
};

// record bases: addresses < RB are 2-bit packed reads, the rest 1-byte contig codes at cs[addr - RB]
// p = byte at the record start (packed: rs + (addr >> 2), with o = addr & 3), 32-bit index math; i may be -1
struct SqR {
  device const uchar* p;
  int o;
  bool packed;
  uint operator[](int i) const {
    int x = o + i;
    if (packed) return (uint)(p[x >> 2] >> ((x & 3) * 2)) & 3u;  // x >= -1: arithmetic shift picks the previous byte
    return (uint)p[x];
  }
  SqR at(uint d) const { return SqR{p, o + (int)d, packed}; }
};
inline ulong mix64(ulong x) {
  x ^= x >> 33; x *= 0xff51afd7ed558ccdUL; x ^= x >> 33; x *= 0xc4ceb9fe1a85ec53UL; x ^= x >> 33;
  return x;
}

// k-mer as W 64-bit words, w[0] least significant (same layout as the CPU)
template <int W> struct KMG { ulong w[W]; };

template <int W>
inline void kpush_back(thread KMG<W>& x, ulong b, uint K) {
  for (int i = W - 1; i > 0; i--) x.w[i] = (x.w[i] << 2) | (x.w[i - 1] >> 62);
  x.w[0] = (x.w[0] << 2) | b;
  uint nb = 2 * K;
  for (int i = 0; i < W; i++) {
    uint lo = 64 * i;
    if (nb <= lo) x.w[i] = 0;
    else if (nb < lo + 64) x.w[i] &= (1UL << (nb - lo)) - 1;
  }
}
template <int W>
inline void kpush_front(thread KMG<W>& x, ulong b, uint K) {
  for (int i = 0; i < W - 1; i++) x.w[i] = (x.w[i] >> 2) | (x.w[i + 1] << 62);
  x.w[W - 1] >>= 2;
  uint bit = 2 * (K - 1);
  x.w[bit >> 6] |= b << (bit & 63);
}
template <int W>
inline bool kle(thread const KMG<W>& a, thread const KMG<W>& b) {
  for (int i = 0; i < W; i++) if (a.w[i] != b.w[i]) return a.w[i] < b.w[i];
  return true;
}
template <int W>
inline ulong khash(thread const KMG<W>& x) {
  ulong h = 0x9e3779b97f4a7c15UL;
  for (int i = 0; i < W; i++) h = mix64(h ^ x.w[i]) + (ulong)i;
  return h;
}

struct Slot { atomic_uint tag_lo; atomic_uint tag_hi; atomic_uint cnt; atomic_uint edge; atomic_uint ccov; uint rep; };

template <int W>
inline void insert_kmers(SqR q, uint n, int hp, int hs, uint ccv, uint rlocal,
                         device Slot* T, uint cap, uint K, device atomic_uint* ovf) {
  KMG<W> f, r;
  for (int i = 0; i < W; i++) { f.w[i] = 0; r.w[i] = 0; }
  for (uint j = 0; j < K; j++) { ulong c = q[j]; kpush_back<W>(f, c, K); kpush_front<W>(r, 3 - c, K); }
  for (uint j = 0; j < n; j++) {
    if (j) { ulong c = q[j + K - 1]; kpush_back<W>(f, c, K); kpush_front<W>(r, 3 - c, K); }
    int pb = (j > 0 || hp) ? (int)q[(int)j - 1] : -1;
    int sb = (j + 1 < n || hs) ? (int)q[(int)(j + K)] : -1;
    bool fw = kle<W>(f, r);
    int e1, e2;
    if (fw) { e1 = sb; e2 = pb >= 0 ? 4 + pb : -1; }
    else { e1 = pb >= 0 ? 3 - pb : -1; e2 = sb >= 0 ? 4 + (3 - sb) : -1; }
    ulong h = fw ? khash<W>(f) : khash<W>(r);
    ulong key64 = (W == 1) ? (fw ? f.w[0] : r.w[0]) : h;
    uint tg_lo = (uint)(key64 & 0xffffffffUL);
    uint tg_hi = (uint)(key64 >> 32);
    if (tg_lo == 0u) tg_lo = 1u;
    if (tg_hi == 0u) tg_hi = 1u;
    ulong hp_h = mix64(h);
    uint p = (uint)(((hp_h & 0xffffffffUL) * (ulong)cap) >> 32);
    uint probes = 0;
    for (;;) {
      uint old_lo = atomic_load_explicit(&T[p].tag_lo, memory_order_relaxed);
      bool lo_match = (old_lo == tg_lo);
      if (old_lo == 0u) {
        uint exp_lo = 0u;
        if (atomic_compare_exchange_weak_explicit(&T[p].tag_lo, &exp_lo, tg_lo, memory_order_relaxed, memory_order_relaxed) || exp_lo == tg_lo) {
          lo_match = true;
        }
      }
      if (lo_match) {
        uint old_hi = atomic_load_explicit(&T[p].tag_hi, memory_order_relaxed);
        if (old_hi == tg_hi) break;
        if (old_hi == 0u) {
          uint exp_hi = 0u;
          if (atomic_compare_exchange_weak_explicit(&T[p].tag_hi, &exp_hi, tg_hi, memory_order_relaxed, memory_order_relaxed)) {
            T[p].rep = (rlocal << 7) | j;
            break;
          }
          if (exp_hi == tg_hi) break;
        }
      }
      if (++p == cap) p = 0;
      if (++probes > cap) { atomic_store_explicit(ovf, 1u, memory_order_relaxed); return; }
    }
    uint bits = (e1 >= 0 ? (1u << e1) : 0u) | (e2 >= 0 ? (1u << e2) : 0u);
    if (ccv == 0) {
      atomic_fetch_add_explicit(&T[p].cnt, 1u, memory_order_relaxed);
      if (bits) {
        uint old = atomic_fetch_or_explicit(&T[p].edge, bits, memory_order_relaxed);
        uint dup = old & bits;
        if (dup) atomic_fetch_or_explicit(&T[p].edge, dup << 8, memory_order_relaxed);
      }
    } else {
      atomic_fetch_max_explicit(&T[p].ccov, ccv, memory_order_relaxed);
      if (bits) atomic_fetch_or_explicit(&T[p].edge, bits | (bits << 8), memory_order_relaxed);
    }
  }
}

// largest i in [0, n) with a[i] <= x (a ascending, a[0] = 0)
inline uint upper_idx(device const ulong* a, uint n, ulong x) {
  uint lo = 0, hi = n;
  while (hi - lo > 1) { uint mid = (lo + hi) >> 1; if (a[mid] <= x) lo = mid; else hi = mid; }
  return lo;
}
inline SqR rec_ptr(ulong x, ulong RB, device const uchar* rs, device const uchar* cs) {
  ulong st = x & ((1UL << 40) - 1);
  if (st < RB) return SqR{rs + (st >> 2), (int)(st & 3), true};
  return SqR{cs + (st - RB), 0, false};
}

#define INSERT_KERNEL(NAME, WW)                                                                                \
kernel void NAME(device const ulong* rec [[buffer(0)]], device const uchar* rs [[buffer(1)]],                  \
                 device const uchar* cs [[buffer(2)]], constant CP& P [[buffer(3)]],                           \
                 device const ulong* rbo [[buffer(4)]], device const ulong* toff [[buffer(5)]],                \
                 device Slot* T [[buffer(6)]], device atomic_uint* ovf [[buffer(7)]],                          \
                 uint gid [[thread_position_in_grid]]) {                                                       \
  if (gid >= P.nrec) return;                                                                                   \
  ulong x = rec[P.rec0 + gid];                                                                                 \
  uint lb = upper_idx(rbo, P.nb, (ulong)gid);                                                                  \
  uint cap = (uint)(toff[lb + 1] - toff[lb]);                                                                  \
  uint n = (uint)((x >> 40) & 0xff);                                                                           \
  uint ccv = ((x >> 50) & 1) ? (uint)(x >> 51) : 0u;                                                           \
  insert_kmers<WW>(rec_ptr(x, P.RB, rs, cs), n, (int)((x >> 48) & 1), (int)((x >> 49) & 1), ccv, gid,          \
                   T + toff[lb], cap, P.K, ovf + lb);                                                          \
}
INSERT_KERNEL(cnt_insert1, 1)
INSERT_KERNEL(cnt_insert2, 2)
INSERT_KERNEL(cnt_insert4, 4)

template <int W>
inline bool extract_one(uint gid, device const ulong* rec, device const uchar* rs, device const uchar* cs,
                        constant CP& P, device const ulong* toff, device Slot* T,
                        device ulong* okey, device uint* oval, device atomic_uint* ocnt, thread ulong& k0) {
  // Returns true iff the emitted k-mer is already confirmed solid (forced == 1) and should be added to Bloom.
  uint tg = atomic_load_explicit(&T[gid].tag_hi, memory_order_relaxed);
  if (!tg) return false;
  uint c = atomic_load_explicit(&T[gid].cnt, memory_order_relaxed);
  uint cv = atomic_load_explicit(&T[gid].ccov, memory_order_relaxed);
  uint e = atomic_load_explicit(&T[gid].edge, memory_order_relaxed);
  uint rep = T[gid].rep;
  // reset the slot so the next batch reuses the table without a host memset
  atomic_store_explicit(&T[gid].tag_lo, 0u, memory_order_relaxed);
  atomic_store_explicit(&T[gid].tag_hi, 0u, memory_order_relaxed);
  atomic_store_explicit(&T[gid].cnt, 0u, memory_order_relaxed);
  atomic_store_explicit(&T[gid].ccov, 0u, memory_order_relaxed);
  atomic_store_explicit(&T[gid].edge, 0u, memory_order_relaxed);
  if (c < P.minc && cv == 0) return false;
  ulong x = rec[P.rec0 + (rep >> 7)];
  SqR q = rec_ptr(x, P.RB, rs, cs).at(rep & 127);
  KMG<W> f, r;
  for (int i = 0; i < W; i++) { f.w[i] = 0; r.w[i] = 0; }
  for (uint j = 0; j < P.K; j++) { ulong b = q[j]; kpush_back<W>(f, b, P.K); kpush_front<W>(r, 3 - b, P.K); }
  bool fw = kle<W>(f, r);
  uint lb = upper_idx(toff, P.nb, (ulong)gid);
  uint pos = atomic_fetch_add_explicit(&ocnt[lb], 1u, memory_order_relaxed);
  ulong o = toff[lb] + pos;
  for (int i = 0; i < W; i++) okey[o * W + i] = fw ? f.w[i] : r.w[i];
  uint forced = (cv >= 2u || c >= P.minc) ? 1u : 0u;
  uint rc = min(c, 32767u);
  oval[o] = rc | (forced << 15) | ((e & 0xffu) << 16);
  k0 = W == 1 ? (fw ? f.w[0] : r.w[0]) : (fw ? khash<W>(f) : khash<W>(r));
  return (forced != 0u);
}

#define EXTRACT_KERNEL(NAME, WW)                                                                               \
kernel void NAME(device const ulong* rec [[buffer(0)]], device const uchar* rs [[buffer(1)]],                  \
                 device const uchar* cs [[buffer(2)]], constant CP& P [[buffer(3)]],                           \
                 device const ulong* toff [[buffer(5)]],                                                       \
                 device Slot* T [[buffer(6)]], device ulong* okey [[buffer(7)]], device uint* oval [[buffer(8)]], \
                 device atomic_uint* ocnt [[buffer(9)]], constant uint& nslot [[buffer(10)]],                  \
                 uint gid [[thread_position_in_grid]]) {                                                       \
  if (gid >= nslot) return;                                                                                    \
  ulong k0;                                                                                                    \
  extract_one<WW>(gid, rec, rs, cs, P, toff, T, okey, oval, ocnt, k0);                                         \
}
EXTRACT_KERNEL(cnt_extract1, 1)
EXTRACT_KERNEL(cnt_extract2, 2)
EXTRACT_KERNEL(cnt_extract4, 4)

// ---- solid k-mer blocked Bloom filter (512-bit blocks, 6 bits per key) + read error correction (k <= 31)
inline ulong bloom_h(ulong key) { return mix64(key ^ 0x2545F4914F6CDD1DUL); }
inline bool bloom_has(device const uint* B, uint nblk, ulong key) {
  ulong h = bloom_h(key);
  uint blk = (uint)(((h & 0xffffffffUL) * (ulong)nblk) >> 32);
  ulong h2 = mix64(h);
  device const uint* bb = B + (ulong)blk * 16;
  for (int i = 0; i < 6; i++) {
    uint bit = (uint)(h2 >> (9 * i)) & 511u;
    if (!((bb[bit >> 5] >> (bit & 31)) & 1u)) return false;
  }
  return true;
}
kernel void cnt_bloom1(device const ulong* rec [[buffer(0)]], device const uchar* rs [[buffer(1)]],
                       device const uchar* cs [[buffer(2)]], constant CP& P [[buffer(3)]],
                       device Slot* T [[buffer(6)]], device atomic_uint* B [[buffer(7)]],
                       constant uint& nblk [[buffer(8)]], constant uint& nslot [[buffer(10)]],
                       uint gid [[thread_position_in_grid]]) {
  if (gid >= nslot) return;
  uint tg = atomic_load_explicit(&T[gid].tag_hi, memory_order_relaxed);
  if (!tg) return;
  uint c = atomic_load_explicit(&T[gid].cnt, memory_order_relaxed);
  uint cv = atomic_load_explicit(&T[gid].ccov, memory_order_relaxed);
  uint rep = T[gid].rep;
  atomic_store_explicit(&T[gid].tag_lo, 0u, memory_order_relaxed);
  atomic_store_explicit(&T[gid].tag_hi, 0u, memory_order_relaxed);
  atomic_store_explicit(&T[gid].cnt, 0u, memory_order_relaxed);
  atomic_store_explicit(&T[gid].ccov, 0u, memory_order_relaxed);
  atomic_store_explicit(&T[gid].edge, 0u, memory_order_relaxed);
  if (c < P.minc && cv == 0) return;
  ulong x = rec[P.rec0 + (rep >> 7)];
  SqR q = rec_ptr(x, P.RB, rs, cs).at(rep & 127);
  KMG<1> f, r;
  f.w[0] = 0; r.w[0] = 0;
  for (uint j = 0; j < P.K; j++) { ulong b = q[j]; kpush_back<1>(f, b, P.K); kpush_front<1>(r, 3 - b, P.K); }
  ulong key = min(f.w[0], r.w[0]);
  ulong h = bloom_h(key);
  uint blk = (uint)(((h & 0xffffffffUL) * (ulong)nblk) >> 32);
  ulong h2 = mix64(h);
  for (int i = 0; i < 6; i++) {
    uint bit = (uint)(h2 >> (9 * i)) & 511u;
    atomic_fetch_or_explicit(&B[(ulong)blk * 16 + (bit >> 5)], 1u << (bit & 31), memory_order_relaxed);
  }
}

// extract + add every solid k-mer to a blocked Bloom filter (used by the mercy scan)
template <int W>
inline void extractb_one(uint gid, device const ulong* rec, device const uchar* rs, device const uchar* cs, constant CP& P,
                         device const ulong* toff, device Slot* T, device ulong* okey, device uint* oval,
                         device atomic_uint* ocnt, device atomic_uint* B, uint nblk) {
  ulong key;
  if (!extract_one<W>(gid, rec, rs, cs, P, toff, T, okey, oval, ocnt, key)) return;
  ulong h = bloom_h(key);
  uint blk = (uint)(((h & 0xffffffffUL) * (ulong)nblk) >> 32);
  ulong h2 = mix64(h);
  for (int i = 0; i < 6; i++) {
    uint bit = (uint)(h2 >> (9 * i)) & 511u;
    atomic_fetch_or_explicit(&B[(ulong)blk * 16 + (bit >> 5)], 1u << (bit & 31), memory_order_relaxed);
  }
}
#define EXTRACTB(NAME, WW)                                                                                     \
kernel void NAME(device const ulong* rec [[buffer(0)]], device const uchar* rs [[buffer(1)]],                  \
                 device const uchar* cs [[buffer(2)]], constant CP& P [[buffer(3)]],                           \
                 device const ulong* toff [[buffer(5)]], device Slot* T [[buffer(6)]],                         \
                 device ulong* okey [[buffer(7)]], device uint* oval [[buffer(8)]],                            \
                 device atomic_uint* ocnt [[buffer(9)]], constant uint& nslot [[buffer(10)]],                  \
                 device atomic_uint* B [[buffer(11)]], constant uint& nblk [[buffer(12)]],                     \
                 uint gid [[thread_position_in_grid]]) {                                                       \
  if (gid >= nslot) return;                                                                                    \
  extractb_one<WW>(gid, rec, rs, cs, P, toff, T, okey, oval, ocnt, B, nblk);                                   \
}
EXTRACTB(cnt_extractb1, 1)
EXTRACTB(cnt_extractb2, 2)
EXTRACTB(cnt_extractb4, 4)

// Bloom-only count for W > 1: solid k-mers (count >= minc or on a contig) -> Bloom filter keyed by khash
template <int W>
inline void bloomw_one(uint gid, device const ulong* rec, device const uchar* rs, device const uchar* cs, constant CP& P,
                       device Slot* T, device atomic_uint* B, uint nblk) {
  uint tg = atomic_load_explicit(&T[gid].tag_hi, memory_order_relaxed);
  if (!tg) return;
  uint c = atomic_load_explicit(&T[gid].cnt, memory_order_relaxed);
  uint cv = atomic_load_explicit(&T[gid].ccov, memory_order_relaxed);
  uint rep = T[gid].rep;
  atomic_store_explicit(&T[gid].tag_lo, 0u, memory_order_relaxed);
  atomic_store_explicit(&T[gid].tag_hi, 0u, memory_order_relaxed);
  atomic_store_explicit(&T[gid].cnt, 0u, memory_order_relaxed);
  atomic_store_explicit(&T[gid].ccov, 0u, memory_order_relaxed);
  atomic_store_explicit(&T[gid].edge, 0u, memory_order_relaxed);
  if (c < P.minc && cv == 0) return;
  ulong x = rec[P.rec0 + (rep >> 7)];
  SqR q = rec_ptr(x, P.RB, rs, cs).at(rep & 127);
  KMG<W> f, r;
  for (int i = 0; i < W; i++) { f.w[i] = 0; r.w[i] = 0; }
  for (uint j = 0; j < P.K; j++) { ulong b = q[j]; kpush_back<W>(f, b, P.K); kpush_front<W>(r, 3 - b, P.K); }
  ulong h = bloom_h(kle<W>(f, r) ? khash<W>(f) : khash<W>(r));
  uint blk = (uint)(((h & 0xffffffffUL) * (ulong)nblk) >> 32);
  ulong h2 = mix64(h);
  for (int i = 0; i < 6; i++) {
    uint bit = (uint)(h2 >> (9 * i)) & 511u;
    atomic_fetch_or_explicit(&B[(ulong)blk * 16 + (bit >> 5)], 1u << (bit & 31), memory_order_relaxed);
  }
}
#define BLOOMW(NAME, WW)                                                                                       \
kernel void NAME(device const ulong* rec [[buffer(0)]], device const uchar* rs [[buffer(1)]],                  \
                 device const uchar* cs [[buffer(2)]], constant CP& P [[buffer(3)]],                           \
                 device Slot* T [[buffer(6)]], device atomic_uint* B [[buffer(7)]],                            \
                 constant uint& nblk [[buffer(8)]], constant uint& nslot [[buffer(10)]],                       \
                 uint gid [[thread_position_in_grid]]) {                                                       \
  if (gid >= nslot) return;                                                                                    \
  bloomw_one<WW>(gid, rec, rs, cs, P, T, B, nblk);                                                             \
}
BLOOMW(cnt_bloom2, 2)
BLOOMW(cnt_bloom4, 4)

// writable 2-bit read view (one thread per read; reads start on byte boundaries, so bytes are never shared)
struct SqW {
  device uchar* p;  // first byte of the read
  uint operator[](uint i) const { return (uint)(p[i >> 2] >> ((i & 3) * 2)) & 3u; }
  void set(uint i, uint v) const {
    uint sh = (i & 3) * 2;
    p[i >> 2] = (uchar)((p[i >> 2] & ~(3u << sh)) | (v << sh));
  }
};
// canonical k-mer at q[j..j+K) (K <= 31)
inline bool kmer_canon(thread const SqW& q, uint j, uint K, thread ulong& key) {
  ulong f = 0, r = 0;
  for (uint t = 0; t < K; t++) {
    uint c = q[j + t];
    if (c > 3) return false;
    f = (f << 2) | c;
    r |= (ulong)(3 - c) << (2 * t);
  }
  key = min(f, r);
  return true;
}
inline bool solid_at(thread const SqW& q, uint j, uint K, device const uint* B, uint nblk) {
  ulong key;
  if (!kmer_canon(q, j, K, key)) return true;  // k-mers with N are neutral
  return bloom_has(B, nblk, key);
}

struct ECP { uint K, nblk, nreads, maxfix; uint nomask, pad0, pad1, pad2; };
// stats: [0] reads with weak k-mers, [1] bases corrected, [2] bases tail-masked, [3] reads fully weak
kernel void ec_reads(device uchar* s [[buffer(0)]], device const ulong* off [[buffer(1)]],
                     device const uint* B [[buffer(2)]], constant ECP& E [[buffer(3)]],
                     device atomic_uint* st [[buffer(4)]], device uint* lens [[buffer(5)]],
                     uint gid [[thread_position_in_grid]]) {
  if (gid >= E.nreads) return;
  ulong base = off[gid];
  uint L = lens[gid];
  uint K = E.K;
  if (L < K + 2) return;
  SqW q{s + (base >> 2)};
  uint nk = L - K + 1;
  uint from = 0;
  bool any = false;
  for (uint it = 0; it < E.maxfix; it++) {
    // first weak run [a, b] at or after 'from'
    uint a = 0xffffffffu, b = 0;
    for (uint j = from; j < nk; j++) {
      bool sj = solid_at(q, j, K, B, E.nblk);
      if (!sj) { if (a == 0xffffffffu) a = j; b = j; }
      else if (a != 0xffffffffu) break;
    }
    if (a == 0xffffffffu) break;
    any = true;
    if (a == 0 && b == nk - 1) { atomic_fetch_add_explicit(&st[3], 1u, memory_order_relaxed); break; }
    uint p = (a == 0) ? b : a + K - 1;  // error position implied by the solid side
    if (p >= L) break;
    uint lo = p + 1 >= K ? p + 1 - K : 0;
    uint hi = min(p, nk - 1);
    uint orig = q[p];
    uint nok = 0;
    uint best = orig;
    for (uint alt = 0; alt < 4; alt++) {
      if (alt == orig) continue;
      q.set(p, alt);
      bool ok = true;
      for (uint j = lo; j <= hi && ok; j++) ok = solid_at(q, j, K, B, E.nblk);
      if (ok) { nok++; best = alt; }
    }
    if (nok == 1) {
      q.set(p, best);
      atomic_fetch_add_explicit(&st[1], 1u, memory_order_relaxed);
      from = lo;
      continue;
    }
    q.set(p, orig);
    if (b == nk - 1 && !E.nomask) {  // unfixable weak tail: cut the read there (2-bit reads have no N)
      lens[gid] = p;
      atomic_fetch_add_explicit(&st[2], L - p, memory_order_relaxed);
      break;
    }
    from = b + 1;
  }
  if (any) atomic_fetch_add_explicit(&st[0], 1u, memory_order_relaxed);
}
)MSL";

struct CCtx {
  id<MTLDevice> dev;
  id<MTLCommandQueue> q;
  id<MTLComputePipelineState> ins[5], ext[5], bloom, ec, extb[5], bloomw[5];
};
static CCtx* C = nullptr;

static bool cinit() {
  if (C) return true;
  @autoreleasepool {
    id<MTLDevice> d = MTLCreateSystemDefaultDevice();
    if (!d) return false;
    NSError* err = nil;
    MTLCompileOptions* opts = [MTLCompileOptions new];
    opts.languageVersion = MTLLanguageVersion3_0;
    id<MTLLibrary> lib = [d newLibraryWithSource:@(CSRC) options:opts error:&err];
    if (!lib) { fprintf(stderr, "metal count compile: %s\n", err.localizedDescription.UTF8String); return false; }
    C = new CCtx();
    C->dev = d;
    C->q = [d newCommandQueue];
    for (int w : {1, 2, 4}) {
      NSString* a = [NSString stringWithFormat:@"cnt_insert%d", w];
      NSString* b = [NSString stringWithFormat:@"cnt_extract%d", w];
      C->ins[w] = [d newComputePipelineStateWithFunction:[lib newFunctionWithName:a] error:&err];
      C->ext[w] = [d newComputePipelineStateWithFunction:[lib newFunctionWithName:b] error:&err];
      if (!C->ins[w] || !C->ext[w]) { fprintf(stderr, "metal count pipeline: %s\n", err.localizedDescription.UTF8String); return false; }
    }
    C->bloom = [d newComputePipelineStateWithFunction:[lib newFunctionWithName:@"cnt_bloom1"] error:&err];
    C->ec = [d newComputePipelineStateWithFunction:[lib newFunctionWithName:@"ec_reads"] error:&err];
    C->bloomw[1] = C->bloom;
    for (int w : {2, 4}) {
      C->bloomw[w] = [d newComputePipelineStateWithFunction:[lib newFunctionWithName:[NSString stringWithFormat:@"cnt_bloom%d", w]] error:&err];
      if (!C->bloomw[w]) { fprintf(stderr, "metal bloomw pipeline: %s\n", err.localizedDescription.UTF8String); return false; }
    }
    for (int w : {1, 2, 4}) {
      C->extb[w] = [d newComputePipelineStateWithFunction:[lib newFunctionWithName:[NSString stringWithFormat:@"cnt_extractb%d", w]] error:&err];
      if (!C->extb[w]) { fprintf(stderr, "metal extb pipeline: %s\n", err.localizedDescription.UTF8String); return false; }
    }
    if (!C->bloom || !C->ec) { fprintf(stderr, "metal ec pipeline: %s\n", err.localizedDescription.UTF8String); return false; }
    return true;
  }
}

static id<MTLBuffer> wrap(const void* p, size_t bytes) {
  size_t pg = 16384;
  return [C->dev newBufferWithBytesNoCopy:(void*)p length:(bytes + pg - 1) / pg * pg
                                  options:MTLResourceStorageModeShared deallocator:nil];
}

struct CPh {
  uint32_t K, W, minc, nrec;
  uint64_t RB, rec0;
  uint32_t b0, nb;
};

bool gpu_count(int W, int K, int minc, const uint8_t* reads, size_t rbytes, const uint8_t* ctg, size_t cbytes,
               const uint64_t* rec, size_t nrec_total, const uint64_t* bo, int NB, size_t batch_bytes,
               const GpuBatchFn& emit,
               double* t_insert, double* t_extract, int* nbatches, uint32_t* bloom, uint32_t nblk, bool bloom_and_emit) {
  if (!cinit()) return false;
  id<MTLBuffer> bloomb = bloom ? wrap(bloom, (size_t)nblk * 64) : nil;
  @autoreleasepool {
    // reads are 2-bit packed: rbytes is the read address boundary in bases; the buffer holds rbytes / 4 bytes
    id<MTLBuffer> rsb = wrap(reads, rbytes / 4 + 64);
    id<MTLBuffer> csb = ctg && cbytes ? wrap(ctg, cbytes + 64) : [C->dev newBufferWithLength:16 options:MTLResourceStorageModeShared];
    id<MTLBuffer> recb = wrap(rec, nrec_total * 8 + 8);
    if (!rsb || !csb || !recb) { fprintf(stderr, "metal count: wrap failed\n"); return false; }
    // per-bucket capacity: k-mer occurrences * 1.25 + 64 (distinct <= occurrences)
    std::vector<uint64_t> nk(NB, 0);
    uint64_t* nkp = nk.data();
    dispatch_apply((size_t)NB, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t b) {
      uint64_t c = 0;
      for (uint64_t i = bo[b]; i < bo[b + 1]; i++) c += (rec[i] >> 40) & 0xff;
      nkp[b] = c;
    });
    const size_t slot_b = 24, out_b = 8 * (size_t)W + 4;
    *t_insert = *t_extract = 0;
    *nbatches = 0;
    // batch plan [b0, b1) within batch_bytes, < 2^25 records (rep packs the record index in 25 bits)
    std::vector<int> plan{0};
    uint64_t maxs = 0;
    {
      int b0 = 0;
      while (b0 < NB) {
        int b1 = b0;
        uint64_t slots = 0, recs = 0;
        while (b1 < NB) {
          uint64_t c = nk[b1] + nk[b1] / 4 + 64;
          if (b1 > b0 && ((slots + c) * (slot_b + (bloom && !bloom_and_emit ? 0 : out_b)) > batch_bytes || recs + bo[b1 + 1] - bo[b1] >= (1u << 25))) break;
          slots += c;
          recs += bo[b1 + 1] - bo[b1];
          b1++;
        }
        maxs = std::max(maxs, slots);
        plan.push_back(b1);
        b0 = b1;
      }
    }
    const bool bonly = bloom && !bloom_and_emit;  // bloom-only mode (EC): no key output
    SharedBuf sT, sk1, sv1, sk2, sv2;
    if (!sT.alloc(C->dev, maxs * slot_b) || !sk1.alloc(C->dev, bonly ? 16 : maxs * 8 * W) || !sv1.alloc(C->dev, bonly ? 16 : maxs * 4) ||
        !sk2.alloc(C->dev, bonly ? 16 : maxs * 8 * W) || !sv2.alloc(C->dev, bonly ? 16 : maxs * 4)) {
      fprintf(stderr, "metal count: alloc failed (%.2f GB)\n", maxs * (slot_b + out_b) / 1e9);
      return false;
    }
    id<MTLBuffer> T = sT.b;  // zeroed by gpu_alloc; the extract kernel resets every slot it reads
    // GPU batch i+1 (insert + extract in one command buffer) runs while the CPU builds the tables of batch i:
    // output buffers are double-buffered; the table T is reset by the extract kernel and reused in queue order.
    id<MTLBuffer> okeys[2] = {sk1.b, sk2.b}, ovals[2] = {sv1.b, sv2.b};
    struct Pending {
      id<MTLCommandBuffer> cb;
      id<MTLBuffer> ovf, ocnt;
      std::vector<uint64_t> toff;
      int b0 = 0, nb = 0, slot = 0;
    };
    Pending pend[2];
    bool have_prev = false;
    double gpu_time = 0;
    auto finish = [&](Pending& pd) -> bool {
      [pd.cb waitUntilCompleted];
      if (pd.cb.error) { fprintf(stderr, "metal count: %s\n", pd.cb.error.localizedDescription.UTF8String); return false; }
      gpu_time += pd.cb.GPUEndTime - pd.cb.GPUStartTime;
      const uint32_t* ov = (const uint32_t*)pd.ovf.contents;
      for (int i = 0; i < pd.nb; i++)
        if (ov[i]) { fprintf(stderr, "metal count: bucket %d overflowed\n", pd.b0 + i); return false; }
      if (!bonly)
        emit(pd.b0, pd.nb, pd.toff.data(), (const uint64_t*)okeys[pd.slot].contents, (const uint32_t*)ovals[pd.slot].contents,
             (const uint32_t*)pd.ocnt.contents);
      (*nbatches)++;
      pd.cb = nil;
      pd.ovf = nil;
      pd.ocnt = nil;
      return true;
    };
    CFAbsoluteTime t0 = CFAbsoluteTimeGetCurrent();
    for (size_t pi = 0; pi + 1 < plan.size(); pi++) @autoreleasepool {
      int b0 = plan[pi], b1 = plan[pi + 1];
      int nb = b1 - b0;
      uint64_t recs = bo[b1] - bo[b0];
      Pending& pd = pend[pi & 1];
      pd.toff.assign(nb + 1, 0);
      std::vector<uint64_t> rbo(nb + 1);
      uint64_t s = 0;
      for (int i = 0; i < nb; i++) { pd.toff[i] = s; s += nk[b0 + i] + nk[b0 + i] / 4 + 64; rbo[i] = bo[b0 + i] - bo[b0]; }
      pd.toff[nb] = s;
      rbo[nb] = recs;
      pd.b0 = b0;
      pd.nb = nb;
      pd.slot = (int)(pi & 1);
      id<MTLBuffer> toffb = [C->dev newBufferWithBytes:pd.toff.data() length:(nb + 1) * 8 options:MTLResourceStorageModeShared];
      id<MTLBuffer> rbob = [C->dev newBufferWithBytes:rbo.data() length:(nb + 1) * 8 options:MTLResourceStorageModeShared];
      pd.ovf = [C->dev newBufferWithLength:nb * 4 + 4 options:MTLResourceStorageModeShared];
      pd.ocnt = [C->dev newBufferWithLength:nb * 4 + 4 options:MTLResourceStorageModeShared];
      memset(pd.ovf.contents, 0, nb * 4 + 4);
      memset(pd.ocnt.contents, 0, nb * 4 + 4);
      CPh P = {(uint32_t)K, (uint32_t)W, (uint32_t)minc, (uint32_t)recs, (uint64_t)rbytes, bo[b0], (uint32_t)b0, (uint32_t)nb};
      uint32_t ns = (uint32_t)s;
      pd.cb = [C->q commandBuffer];
      id<MTLComputeCommandEncoder> e = [pd.cb computeCommandEncoder];  // serial dispatch: extract after insert
      [e setComputePipelineState:C->ins[W]];
      [e setBuffer:recb offset:0 atIndex:0];
      [e setBuffer:rsb offset:0 atIndex:1];
      [e setBuffer:csb offset:0 atIndex:2];
      [e setBytes:&P length:sizeof(P) atIndex:3];
      [e setBuffer:rbob offset:0 atIndex:4];
      [e setBuffer:toffb offset:0 atIndex:5];
      [e setBuffer:T offset:0 atIndex:6];
      [e setBuffer:pd.ovf offset:0 atIndex:7];
      [e dispatchThreads:MTLSizeMake(recs, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      [e setComputePipelineState:bonly ? C->bloomw[W] : (bloom ? C->extb[W] : C->ext[W])];
      [e setBuffer:toffb offset:0 atIndex:5];
      [e setBuffer:T offset:0 atIndex:6];
      if (bonly) {
        [e setBuffer:bloomb offset:0 atIndex:7];
        [e setBytes:&nblk length:4 atIndex:8];
      } else {
        [e setBuffer:okeys[pd.slot] offset:0 atIndex:7];
        [e setBuffer:ovals[pd.slot] offset:0 atIndex:8];
        if (bloom) {
          [e setBuffer:bloomb offset:0 atIndex:11];
          [e setBytes:&nblk length:4 atIndex:12];
        }
      }
      [e setBuffer:pd.ocnt offset:0 atIndex:9];
      [e setBytes:&ns length:4 atIndex:10];
      [e dispatchThreads:MTLSizeMake(s, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      [e endEncoding];
      [pd.cb commit];
      if (have_prev && !finish(pend[(pi + 1) & 1])) return false;  // previous batch's tables while this one runs
      have_prev = true;
    }
    if (have_prev && !finish(pend[(plan.size() - 2) & 1])) return false;
    *t_insert = gpu_time;
    *t_extract = CFAbsoluteTimeGetCurrent() - t0;
    return true;
  }
}

bool gpu_ec(uint8_t* reads, size_t rbytes, const uint64_t* off, uint32_t* lens, size_t nreads, int K, const uint32_t* bloom,
            uint32_t nblk, int maxfix, uint64_t stats[4], double* t, bool nomask) {
  if (!cinit()) return false;
  @autoreleasepool {
    id<MTLBuffer> rsb = wrap(reads, rbytes);
    id<MTLBuffer> offb = [C->dev newBufferWithBytes:off length:(nreads + 1) * 8 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bb = wrap(bloom, (size_t)nblk * 64);
    id<MTLBuffer> sb = [C->dev newBufferWithLength:16 options:MTLResourceStorageModeShared];
    memset(sb.contents, 0, 16);
    struct { uint32_t K, nblk, nreads, maxfix, nomask, p0, p1, p2; } E = {(uint32_t)K, nblk, (uint32_t)nreads, (uint32_t)maxfix,
                                                                          nomask ? 1u : 0u, 0, 0, 0};
    CFAbsoluteTime t0 = CFAbsoluteTimeGetCurrent();
    id<MTLCommandBuffer> cb = [C->q commandBuffer];
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
    [e setComputePipelineState:C->ec];
    [e setBuffer:rsb offset:0 atIndex:0];
    [e setBuffer:offb offset:0 atIndex:1];
    [e setBuffer:bb offset:0 atIndex:2];
    [e setBytes:&E length:sizeof(E) atIndex:3];
    [e setBuffer:sb offset:0 atIndex:4];
    id<MTLBuffer> lb = [C->dev newBufferWithBytesNoCopy:lens length:((nreads * 4 + 4) + 16383) / 16384 * 16384
                                                options:MTLResourceStorageModeShared deallocator:nil];  // gpu_alloc'd
    [e setBuffer:lb offset:0 atIndex:5];
    [e dispatchThreads:MTLSizeMake(nreads, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    [e endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.error) { fprintf(stderr, "metal ec: %s\n", cb.error.localizedDescription.UTF8String); return false; }
    *t = CFAbsoluteTimeGetCurrent() - t0;
    const uint32_t* st = (const uint32_t*)sb.contents;
    for (int i = 0; i < 4; i++) stats[i] = st[i];
    return true;
  }
}
