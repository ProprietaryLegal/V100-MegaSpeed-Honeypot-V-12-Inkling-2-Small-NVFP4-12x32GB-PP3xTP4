// SPDX-License-Identifier: Apache-2.0
// For clock.py only: a neighbour in a layer. It reads `bytes` in a row, as the dense multiplies do, and so empties the caches; with bytes = 0 it is a launch that does nothing.
#include <cuda_runtime.h>

#include <cstdint>

__global__ void sweep(const uint4* p, long long pieces, uint4* out) {
  uint4 sum = {};
  const long long step = static_cast<long long>(gridDim.x) * blockDim.x;
#pragma unroll 1
  for (long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x; i < pieces; i += 4 * step) {
    uint4 v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] = i + j * step < pieces ? __ldcs(p + i + j * step) : make_uint4(0, 0, 0, 0);
#pragma unroll
    for (int j = 0; j < 4; ++j) sum.x += v[j].x, sum.y ^= v[j].y, sum.z += v[j].z, sum.w ^= v[j].w;
  }
  if (sum.x == 0x12345678u && sum.y == 0x9abcdef0u && sum.z == 1u && sum.w == 2u) *out = sum;
}
extern "C" int standin_sweep(const void* p, int64_t bytes, void* out, cudaStream_t stream) {
  sweep<<<80, 1024, 0, stream>>>(static_cast<const uint4*>(p), bytes / 16, static_cast<uint4*>(out));
  return cudaGetLastError();
}

// A launch that takes `ticks` and in the meantime asks for `bytes` at p, 32 at a time, without waiting for them: how = 0 with a prefetch into L2, 1 with loads that bypass L1.
__global__ void pause(long long ticks, const char* p, long long bytes, int how) {
  const long long until = clock64() + ticks;
  uint32_t sum = 0;
  for (long long i = (static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x) * 32; i < bytes; i += static_cast<long long>(gridDim.x) * blockDim.x * 32) {
    if (how == 0) asm volatile("prefetch.global.L2 [%0];" ::"l"(p + i));
    else {
      uint32_t v;
      asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v) : "l"(p + i));
      sum ^= v;
    }
  }
  while (clock64() < until) {}
  if (sum == 0x12345678u && ticks < 0) *const_cast<char*>(p) = 0;  // never: keeps the loads
}
extern "C" int standin_pause(int64_t ticks, const void* p, int64_t bytes, int32_t how, cudaStream_t stream) {
  pause<<<80, 256, 0, stream>>>(ticks, static_cast<const char*>(p), bytes, how);
  return cudaGetLastError();
}
