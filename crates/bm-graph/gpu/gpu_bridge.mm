#import <Foundation/Foundation.h>
// gpu_bridge.mm — Thin C-ABI bridge exposing Metal super-k-mer partition, k-mer count, and EC to bm-graph Rust.
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>
#include "gpu_part.h"
#include "gpu_count.h"

extern "C" {

int32_t bm_gpu_available() {
    return gpu_available() ? 1 : 0;
}

const char* bm_gpu_name() {
    return gpu_name();
}

void* bm_gpu_alloc(size_t bytes) {
    return gpu_alloc(bytes);
}

void bm_gpu_free(void* p) {
    gpu_free(p);
}

// GPU k-mer EC: partition reads -> build solid k-mer blocked Bloom -> run gpu_ec in place on reads/lens.
int32_t bm_gpu_ec_run(
    uint8_t* reads_2bit,
    size_t rbytes,
    const uint64_t* off,
    uint32_t* lens,
    size_t nsegs,
    int32_t k,
    int32_t maxfix,
    int32_t nomask,
    uint32_t nblk,
    uint64_t* stats_out,
    double* t_part_out,
    double* t_bloom_out,
    double* t_ec_out
) {
    if (!gpu_available() || nsegs == 0) return 0;
    const int M = 11;
    const int NB = 256;
    std::vector<uint64_t> gr(NB, 0), endc;
    double tp0 = (double)CFAbsoluteTimeGetCurrent();
    if (!gpu_partition_units(reads_2bit, rbytes, off, lens, nsegs, 0, nullptr, k, M, NB, gr, nullptr, nullptr))
        return 0;
    std::vector<uint64_t> bo(NB + 1, 0);
    uint64_t tot = 0;
    for (int b = 0; b < NB; b++) { bo[b] = tot; tot += gr[b]; }
    bo[NB] = tot;
    if (tot == 0) return 1;
    uint64_t* rec = (uint64_t*)gpu_alloc(tot * sizeof(uint64_t) + 16384);
    if (!rec) return 0;
    std::vector<uint64_t> pr = bo;
    bool ok = gpu_partition_units(reads_2bit, rbytes, off, lens, nsegs, 0, nullptr, k, M, NB, endc, rec, pr.data());
    if (t_part_out) *t_part_out = (double)CFAbsoluteTimeGetCurrent() - tp0;
    if (!ok) { gpu_free(rec); return 0; }

    uint32_t* bloom = (uint32_t*)gpu_alloc((size_t)nblk * 64 + 16384);
    if (!bloom) { gpu_free(rec); return 0; }
    double t_ins = 0, t_ext = 0;
    int nbatches = 0;
    GpuBatchFn noop = [](int, int, const uint64_t*, const uint64_t*, const uint32_t*, const uint32_t*) {};
    double tb0 = (double)CFAbsoluteTimeGetCurrent();
    ok = gpu_count(1, k, 2, reads_2bit, rbytes * 4ULL, nullptr, 0, rec, tot, bo.data(), NB, (size_t)2 << 30,
                   noop, &t_ins, &t_ext, &nbatches, bloom, nblk, false);
    if (t_bloom_out) *t_bloom_out = (double)CFAbsoluteTimeGetCurrent() - tb0;
    gpu_free(rec);
    gpu_part_release_cache();
    if (!ok) { gpu_free(bloom); return 0; }

    double tec = 0.0;
    ok = gpu_ec(reads_2bit, rbytes, off, lens, nsegs, k, bloom, nblk, maxfix, stats_out, &tec, nomask != 0);
    if (t_ec_out) *t_ec_out = tec;
    gpu_free(bloom);
    return ok ? 1 : 0;
}

typedef void (*BmEmitCb)(
    void* ctx,
    int32_t nb,
    const uint64_t* toff,
    const uint64_t* keys,
    const uint32_t* vals,
    const uint32_t* cnt
);

// GPU super-k-mer partition + double-buffered k-mer count (with optional blocked Bloom output for mercy).
int32_t bm_gpu_count_run(
    int32_t w,
    int32_t k,
    int32_t minc,
    const uint8_t* reads_2bit,
    size_t rbytes,
    const uint64_t* r_off,
    const uint32_t* r_lens,
    size_t n_rsegs,
    const uint8_t* ctg_bytes,
    size_t cbytes,
    const uint64_t* c_off,
    size_t n_pseudo,
    size_t n_ctgs,
    size_t batch_bytes,
    BmEmitCb emit_cb,
    void* emit_ctx,
    uint32_t* bloom_out,
    uint32_t bloom_nblk,
    double* t_part_out,
    double* t_cnt_out
) {
    if (!gpu_available()) return 0;
    const int M = (k <= 23) ? 11 : 13;
    const int NB = 256;
    const uint64_t RB = (uint64_t)rbytes * 4ULL; // base address threshold separating packed reads from 1-byte contigs
    std::vector<uint64_t> gr(NB, 0), gc(NB, 0), endc;
    double tp0 = (double)CFAbsoluteTimeGetCurrent();
    if (n_rsegs > 0) {
        if (!gpu_partition_units(reads_2bit, rbytes, r_off, r_lens, n_rsegs, 0, nullptr, k, M, NB, gr, nullptr, nullptr))
            return 0;
    }
    std::vector<uint64_t> cfl;
    if (n_ctgs > 0 && ctg_bytes != nullptr) {
        cfl.resize(n_ctgs);
        for (size_t i = 0; i < n_ctgs; i++) {
            uint64_t ccv = (i < n_pseudo) ? 2ULL : 1ULL; // 2=forced pseudo contig, 1=candidate junction
            cfl[i] = (1ULL << 50) | (ccv << 51);
        }
        if (!gpu_partition_units(ctg_bytes, cbytes, c_off, nullptr, n_ctgs, RB, cfl.data(), k, M, NB, gc, nullptr, nullptr))
            return 0;
    }
    std::vector<uint64_t> bo(NB + 1, 0);
    uint64_t tot = 0;
    for (int b = 0; b < NB; b++) { bo[b] = tot; tot += gr[b] + gc[b]; }
    bo[NB] = tot;
    if (tot == 0) return 1;
    uint64_t* rec = (uint64_t*)gpu_alloc(tot * sizeof(uint64_t) + 16384);
    if (!rec) return 0;
    std::vector<uint64_t> pr(NB + 1), pc(NB + 1);
    for (int b = 0; b < NB; b++) { pr[b] = bo[b]; pc[b] = bo[b] + gr[b]; }
    pr[NB] = pc[NB] = tot;
    bool ok = true;
    if (n_rsegs > 0) {
        ok = gpu_partition_units(reads_2bit, rbytes, r_off, r_lens, n_rsegs, 0, nullptr, k, M, NB, endc, rec, pr.data());
    }
    if (ok && n_ctgs > 0 && ctg_bytes != nullptr) {
        ok = gpu_partition_units(ctg_bytes, cbytes, c_off, nullptr, n_ctgs, RB, cfl.data(), k, M, NB, endc, rec, pc.data());
    }
    if (t_part_out) *t_part_out = (double)CFAbsoluteTimeGetCurrent() - tp0;
    if (!ok) { gpu_free(rec); return 0; }

    double t_ins = 0, t_ext = 0;
    int nbatches = 0;
    bool want_bloom = (bloom_out != nullptr && bloom_nblk > 0);
    GpuBatchFn cb = [&](int /*b0*/, int nb, const uint64_t* toff, const uint64_t* keys, const uint32_t* vals, const uint32_t* cnt) {
        emit_cb(emit_ctx, nb, toff, keys, vals, cnt);
    };
    double tc0 = (double)CFAbsoluteTimeGetCurrent();
    ok = gpu_count(w, k, minc, reads_2bit, RB, ctg_bytes, cbytes, rec, tot, bo.data(), NB, batch_bytes,
                   cb, &t_ins, &t_ext, &nbatches, want_bloom ? bloom_out : nullptr, want_bloom ? bloom_nblk : 0, want_bloom);
    if (t_cnt_out) *t_cnt_out = (double)CFAbsoluteTimeGetCurrent() - tc0;
    gpu_free(rec);
    gpu_part_release_cache();
    return ok ? 1 : 0;
}

} // extern "C"
