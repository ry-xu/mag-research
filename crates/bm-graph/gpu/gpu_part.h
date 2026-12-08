// gpu_part.h — C++ interface to the Metal kernels in gpu_part.mm
#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>

bool gpu_available();
const char* gpu_name();
void* gpu_alloc(size_t bytes);  // page-aligned, zeroed host memory the GPU can wrap without copying
void gpu_free(void* p);         // release gpu_alloc memory to the OS immediately
// Units (reads or contigs) are s[off[i] .. off[i+1]); record addresses are addr_add + offset; flags[i] (optional)
// is OR-ed into unit i's records. rec == nullptr: per-bucket super-k-mer counts -> cnt_out.
// rec != nullptr: write records at cursors starting from bucket_pos[b]; cnt_out gets the final cursors.
// lens != nullptr: units are 2-bit packed reads of length lens[i] starting at base off[i] (a multiple of 4);
// lens == nullptr: units are 1-byte codes s[off[i] .. off[i+1]).
bool gpu_partition_units(const uint8_t* s, size_t sbytes, const uint64_t* off, const uint32_t* lens, size_t nreads,
                         uint64_t addr_add, const uint64_t* flags, int K, int M, int NB, std::vector<uint64_t>& cnt_out,
                         uint64_t* rec, const uint64_t* bucket_pos);
void gpu_part_release_cache();
