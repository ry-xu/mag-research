// gpu_count.h — C++ interface to the Metal k-mer counter in gpu_count.mm
#pragma once
#include <cstddef>
#include <cstdint>
#include <functional>

// batch callback: buckets [b0, b0+nb); bucket b0+i has cnt[i] solid k-mers at keys[toff[i]*W ..], vals[toff[i] ..]
using GpuBatchFn = std::function<void(int b0, int nb, const uint64_t* toff, const uint64_t* keys, const uint32_t* vals,
                                      const uint32_t* cnt)>;
// Counts all k-mers of the bucket-contiguous records on the GPU in batches of buckets (<= batch_bytes of GPU
// tables each). For every bucket, emit(b, keys, vals, n) (via the batch callback) receives its n solid k-mers: keys = n * W words
// (canonical), vals = count (low 16 bits, saturated) | edge mask << 16 (edges with (k+1)-mer count >= 2).
bool gpu_count(int W, int K, int minc, const uint8_t* reads, size_t rbytes, const uint8_t* ctg, size_t cbytes,
               const uint64_t* rec, size_t nrec_total, const uint64_t* bo, int NB, size_t batch_bytes,
               const GpuBatchFn& emit,
               double* t_insert, double* t_extract, int* nbatches, uint32_t* bloom = nullptr, uint32_t nblk = 0,
               bool bloom_and_emit = false);
// With bloom != nullptr (page-aligned, nblk 64-byte blocks, zeroed; W must be 1), solid k-mers are added to a blocked
// Bloom filter: instead of being emitted (EC), or in addition to it when bloom_and_emit (mercy scan).

// GPU read error correction against a solid k-mer Bloom filter (K <= 31); fixes reads in place (unified memory).
// rbytes counts packed bytes.
// stats: reads with weak k-mers, bases corrected, bases tail-masked (set to N), reads with no solid k-mer.
// reads are 2-bit packed (see gpu_partition_units); lens (gpu_alloc'd) is shortened in place by tail cuts.
bool gpu_ec(uint8_t* reads, size_t rbytes, const uint64_t* off, uint32_t* lens, size_t nreads, int K, const uint32_t* bloom,
            uint32_t nblk, int maxfix, uint64_t stats[4], double* t, bool nomask = false);
