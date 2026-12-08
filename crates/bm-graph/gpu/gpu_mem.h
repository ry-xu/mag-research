// gpu_mem.h — host-owned shared buffers for the Metal stages (ObjC++ only).
// Large scratch buffers are mmap'd by gpu_alloc and wrapped without a copy, then unmapped explicitly: Metal-owned
// buffers (newBufferWithLength) can stay in the process footprint after release.
#pragma once
#import <Metal/Metal.h>
#include "gpu_part.h"

struct SharedBuf {
  void* p = nullptr;
  size_t n = 0;
  id<MTLBuffer> b = nil;
  bool alloc(id<MTLDevice> d, size_t bytes) {
    release();
    n = (bytes + 16383) / 16384 * 16384;
    if (!n) n = 16384;
    p = gpu_alloc(n);  // zeroed
    if (!p) return false;
    b = [d newBufferWithBytesNoCopy:p length:n options:MTLResourceStorageModeShared deallocator:nil];
    return b != nil;
  }
  void release() {
    b = nil;
    if (p) gpu_free(p);
    p = nullptr;
    n = 0;
  }
  ~SharedBuf() { release(); }
  template <class T> T* as() { return (T*)p; }
};
