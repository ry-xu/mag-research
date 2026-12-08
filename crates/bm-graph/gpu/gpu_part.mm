// gpu_part.mm — Metal super-k-mer partitioning for gpuasm (Apple unified memory: no host<->device copies).
//
// One GPU thread per read. Each thread rolls canonical m-mers (fmix32 hash, identical to the CPU's mmer_hash),
// keeps the leftmost window minimum (same tie rule as the CPU deque), and emits one record per super-k-mer:
//   mode 0: atomic count per bucket;  mode 1: atomic slot in the bucket's range, write the record.
// Record order inside a bucket is therefore scheduling-dependent; gpuasm's tables are history-independent.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <sys/mman.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "gpu_part.h"

static const char* KSRC = R"MSL(
#include <metal_stdlib>
using namespace metal;
struct Params { uint K; uint M; uint nbmask; uint nreads; ulong addr_add; uint has_flags; uint packed; };
// unit bases: 2-bit packed reads (4 per byte, reads start on byte boundaries) or 1-byte contig codes
// p points at the unit's first byte (packed units start on byte boundaries); o = base offset; 32-bit index math
template <bool PK>
struct Sq {
  device const uchar* p;
  uint o;
  uint operator[](uint i) const {
    uint x = o + i;
    if (PK) return (uint)(p[x >> 2] >> ((x & 3) * 2)) & 3u;
    return (uint)p[x];
  }
  Sq at(uint d) const { return Sq{p, o + d}; }
};

inline uint mhash(uint f, uint r) {
  uint h = min(f, r) ^ 0x5bd1e995u;
  h ^= h >> 16; h *= 0x85ebca6bu; h ^= h >> 13; h *= 0xc2b2ae35u; h ^= h >> 16;
  return h;
}
// canonical m-mer hash at position j of q (bases j..j+M-1)
template <bool PK>
inline uint mhash_at(Sq<PK> q, uint j, uint M) {
  uint f = 0, r = 0;
  for (uint t = 0; t < M; t++) {
    uint c = q[j + t];
    f = (f << 2) | c;
    r = (r >> 2) | ((3u - c) << (2 * (M - 1)));
  }
  if (M < 16) f &= (1u << (2 * M)) - 1;
  return mhash(f, r);
}

template <bool PK>
inline void skm_body(device const uchar* s, device const ulong* off, constant Params& P, device atomic_uint* cnt,
                     device ulong* rec, uint mode, device const ulong* flags, device const uint* lens, uint gid) {
  const uint K = P.K, M = P.M, w = K - M + 1;
  const uint mm = M < 16 ? (1u << (2 * M)) - 1 : 0xffffffffu;
  ulong base = off[gid];
  uint L = PK ? lens[gid] : (uint)(off[gid + 1] - base);
  Sq<PK> r0{PK ? s + (base >> 2) : s + base, 0};
  const ulong fl = P.has_flags ? flags[gid] : 0UL;  // contig pseudo-reads: contig bit + scaled coverage
  const ulong ab = base + P.addr_add;               // record address of the unit's first base
  uint a = 0;
  while (a < L) {
    while (a < L && r0[a] > 3) a++;
    uint b = a;
    while (b < L && r0[b] <= 3) b++;
    uint sl = b - a;
    if (sl >= K) {
      Sq<PK> q = r0.at(a);
      uint nk = sl - K + 1;
      // rolling m-mer state for the newest m-mer index
      uint f = 0, rr = 0;
      for (uint t = 0; t + 1 < M; t++) {
        uint c = q[t];
        f = ((f << 2) | c) & mm;
        rr = (rr >> 2) | ((3u - c) << (2 * (M - 1)));
      }
      uint mn = 0xffffffffu, mp = 0;
      uint cur = 0xffffffffu, st = 0, curh = 0;
      for (uint i = 0; i < nk; i++) {
        // add m-mers up to index i + w - 1
        uint jlo = (i == 0) ? 0 : i + w - 1;
        for (uint j = jlo; j <= i + w - 1; j++) {
          uint c = q[j + M - 1];
          f = ((f << 2) | c) & mm;
          rr = (rr >> 2) | ((3u - c) << (2 * (M - 1)));
          uint h = mhash(f, rr);
          if (h < mn) { mn = h; mp = j; }
        }
        if (mp < i) {  // minimum left the window: leftmost minimum of [i, i+w-1]
          mn = 0xffffffffu;
          for (uint j = i; j <= i + w - 1; j++) {
            uint h = mhash_at(q, j, M);
            if (h < mn) { mn = h; mp = j; }
          }
        }
        if (mp != cur) {
          if (cur != 0xffffffffu) {
            uint n = i - st;
            ulong x = (ab + a + st) | fl | ((ulong)n << 40) | ((ulong)(st > 0) << 48) | ((ulong)(st + n - 1 + K < sl) << 49);
            uint bk = curh & P.nbmask;
            uint pos = atomic_fetch_add_explicit(&cnt[bk], 1u, memory_order_relaxed);
            if (mode == 1) rec[pos] = x;
          }
          cur = mp;
          curh = mn;
          st = i;
        }
      }
      uint n = nk - st;
      ulong x = (ab + a + st) | fl | ((ulong)n << 40) | ((ulong)(st > 0) << 48) | ((ulong)(st + n - 1 + K < sl) << 49);
      uint bk = curh & P.nbmask;
      uint pos = atomic_fetch_add_explicit(&cnt[bk], 1u, memory_order_relaxed);
      if (mode == 1) rec[pos] = x;
    }
    a = b;
  }
}

kernel void skm(device const uchar* s [[buffer(0)]], device const ulong* off [[buffer(1)]], constant Params& P [[buffer(2)]],
                device atomic_uint* cnt [[buffer(3)]], device ulong* rec [[buffer(4)]], constant uint& mode [[buffer(5)]],
                device const ulong* flags [[buffer(6)]], device const uint* lens [[buffer(7)]],
                uint gid [[thread_position_in_grid]]) {
  if (gid >= P.nreads) return;
  if (P.packed) skm_body<true>(s, off, P, cnt, rec, mode, flags, lens, gid);
  else skm_body<false>(s, off, P, cnt, rec, mode, flags, lens, gid);
}
)MSL";

struct GpuCtx {
  id<MTLDevice> dev;
  id<MTLCommandQueue> q;
  id<MTLComputePipelineState> skm;
  id<MTLBuffer> sbuf, offbuf, flbuf, lenbuf;
  const void* sptr = nullptr;
  const void* offptr = nullptr;
};
static GpuCtx* G = nullptr;

bool gpu_available() {
  @autoreleasepool {
    if (G) return true;
    id<MTLDevice> d = MTLCreateSystemDefaultDevice();
    if (!d) return false;
    NSError* err = nil;
    id<MTLLibrary> lib = [d newLibraryWithSource:@(KSRC) options:nil error:&err];
    if (!lib) { fprintf(stderr, "metal compile: %s\n", err.localizedDescription.UTF8String); return false; }
    id<MTLComputePipelineState> ps = [d newComputePipelineStateWithFunction:[lib newFunctionWithName:@"skm"] error:&err];
    if (!ps) { fprintf(stderr, "metal pipeline: %s\n", err.localizedDescription.UTF8String); return false; }
    G = new GpuCtx();
    G->dev = d;
    G->q = [d newCommandQueue];
    G->skm = ps;
    return true;
  }
}

const char* gpu_name() { return G ? G->dev.name.UTF8String : "none"; }

// Big shared buffers: mmap'd directly (16 KB header page keeps the size) so that gpu_free returns the pages to the
// OS at once. Freed posix_memalign blocks stay in malloc's cache and keep counting toward phys_footprint.
void* gpu_alloc(size_t bytes) {
  const size_t pg = 16384;
  size_t n = (bytes + pg - 1) / pg * pg + pg;
  void* base = mmap(nullptr, n, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE, -1, 0);
  if (base == MAP_FAILED) return nullptr;
  *(size_t*)base = n;
  return (char*)base + pg;
}
void gpu_free(void* p) {
  if (!p) return;
  char* base = (char*)p - 16384;
  munmap(base, *(size_t*)base);
}

struct PartP { uint32_t K, M, nbmask, nreads; uint64_t addr_add; uint32_t has_flags, packed; };
static void run_skm(uint32_t mode, id<MTLBuffer> cnt, id<MTLBuffer> rec, uint32_t nreads, const PartP* params) {
  id<MTLCommandBuffer> cb = [G->q commandBuffer];
  id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
  [e setComputePipelineState:G->skm];
  [e setBuffer:G->sbuf offset:0 atIndex:0];
  [e setBuffer:G->offbuf offset:0 atIndex:1];
  [e setBytes:params length:sizeof(PartP) atIndex:2];
  [e setBuffer:cnt offset:0 atIndex:3];
  [e setBuffer:rec offset:0 atIndex:4];
  [e setBytes:&mode length:4 atIndex:5];
  [e setBuffer:G->flbuf offset:0 atIndex:6];
  [e setBuffer:G->lenbuf offset:0 atIndex:7];
  NSUInteger tg = 256;
  [e dispatchThreads:MTLSizeMake(nreads, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
  [e endEncoding];
  [cb commit];
  [cb waitUntilCompleted];
  if (cb.error) fprintf(stderr, "metal error: %s\n", cb.error.localizedDescription.UTF8String);
}

bool gpu_partition_units(const uint8_t* s, size_t sbytes, const uint64_t* off, const uint32_t* lens, size_t nreads,
                         uint64_t addr_add, const uint64_t* flags, int K, int M, int NB, std::vector<uint64_t>& cnt_out,
                         uint64_t* rec, const uint64_t* bucket_pos) {
  @autoreleasepool {
    if (!G) return false;
    size_t pg = 16384;
    if (G->sptr != s || G->offptr != off) {  // count and fill passes of the same units reuse the wrapped buffers
      G->sbuf = [G->dev newBufferWithBytesNoCopy:(void*)s length:(sbytes + pg - 1) / pg * pg
                                         options:MTLResourceStorageModeShared deallocator:nil];
      G->offbuf = [G->dev newBufferWithBytes:off length:(nreads + 1) * 8 options:MTLResourceStorageModeShared];
      G->flbuf = flags ? [G->dev newBufferWithBytes:flags length:nreads * 8 + 8 options:MTLResourceStorageModeShared]
                       : [G->dev newBufferWithLength:16 options:MTLResourceStorageModeShared];
      G->sptr = s;
      G->offptr = off;
    }
    if (!G->sbuf) { fprintf(stderr, "metal: cannot wrap reads buffer\n"); return false; }
    // lengths change between calls (EC shortens reads), so they are never cached
    G->lenbuf = lens ? [G->dev newBufferWithBytes:lens length:nreads * 4 + 4 options:MTLResourceStorageModeShared]
                     : [G->dev newBufferWithLength:16 options:MTLResourceStorageModeShared];
    PartP params = {(uint32_t)K, (uint32_t)M, (uint32_t)(NB - 1), (uint32_t)nreads, addr_add, flags ? 1u : 0u, lens ? 1u : 0u};
    id<MTLBuffer> cnt = [G->dev newBufferWithLength:(size_t)NB * 4 options:MTLResourceStorageModeShared];
    if (!rec) {  // mode 0: counts
      memset(cnt.contents, 0, (size_t)NB * 4);
      id<MTLBuffer> dummy = [G->dev newBufferWithLength:16 options:MTLResourceStorageModeShared];
      run_skm(0, cnt, dummy, (uint32_t)nreads, &params);
      const uint32_t* c = (const uint32_t*)cnt.contents;
      cnt_out.assign(c, c + NB);
      return true;
    }
    // mode 1: rec must be page-aligned (gpu_alloc); cursors start at bucket_pos
    uint32_t* c = (uint32_t*)cnt.contents;
    for (int b = 0; b < NB; b++) c[b] = (uint32_t)bucket_pos[b];
    id<MTLBuffer> rb = [G->dev newBufferWithBytesNoCopy:rec length:((bucket_pos[NB] * 8) + pg - 1) / pg * pg + pg
                                                options:MTLResourceStorageModeShared deallocator:nil];
    if (!rb) { fprintf(stderr, "metal: cannot wrap record buffer\n"); return false; }
    run_skm(1, cnt, rb, (uint32_t)nreads, &params);
    cnt_out.assign(c, c + NB);
    return true;
  }
}

void gpu_part_release_cache() {
  @autoreleasepool {
    if (!G) return;
    G->sbuf = nil;
    G->offbuf = nil;
    G->flbuf = nil;
    G->lenbuf = nil;
    G->sptr = nullptr;
    G->offptr = nullptr;
  }
}
