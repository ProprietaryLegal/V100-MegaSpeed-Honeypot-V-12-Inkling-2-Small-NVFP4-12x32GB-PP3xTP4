// SPDX-License-Identifier: Apache-2.0
// For clock.py only: what stands around the attention in a layer. `eat` and `walk` are those of decode/kernels/inkling2_dense/replay.cu.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace {
// Stands for the wide multiply: reads `units` x 16 KB a block from memory, which empties the second-level cache, and leaves the rows for the attention.
__global__ void __launch_bounds__(256) eat(const uint4* from, int units, const uint4* rows, uint4* to, int words, unsigned* sink) {
  const uint4* w = from + size_t(blockIdx.x) * units * 1024 + threadIdx.x;
  unsigned all = 0;
#pragma unroll 1
  for (int i = 0; i < units; ++i, w += 1024) {
    uint4 c[4];
#pragma unroll
    for (int l = 0; l < 4; ++l) c[l] = __ldg(w + 256 * l);
#pragma unroll
    for (int l = 0; l < 4; ++l) all ^= c[l].x ^ c[l].y ^ c[l].z ^ c[l].w;
  }
  if (all == 0x9e3779b9u) *sink = all;
#pragma unroll 1
  for (int n = blockIdx.x * 256 + threadIdx.x; n < words; n += gridDim.x * 256) to[n] = rows[n];
}

// A long program: walks through more than the 128 KB of code a compute unit keeps, as the other launches of a layer do in the worst case.
template <int From, int N>
struct Walk {
  __device__ static __forceinline__ unsigned go(unsigned v) { return Walk<From + N / 2, N - N / 2>::go(Walk<From, N / 2>::go(v)); }
};
template <int From>
struct Walk<From, 1> {
  __device__ static __forceinline__ unsigned go(unsigned v) { return (v ^ (From * 2654435761u)) * (From * 2u + 0x10001u) + (v >> 7); }
};
__global__ void walk(unsigned seed, unsigned* sink) {
  const unsigned v = Walk<0, 2816>::go(seed + threadIdx.x);
  if (v == 0x9e3779b9u) *sink = v;
}
__global__ void nothing() {}
}  // namespace

extern "C" int clock_eat(const void* from, int blocks, int units, const void* rows, void* to, int bytes, void* sink, cudaStream_t s) {
  eat<<<blocks, 256, 0, s>>>(static_cast<const uint4*>(from), units, static_cast<const uint4*>(rows), static_cast<uint4*>(to), bytes / 16, static_cast<unsigned*>(sink));
  return cudaGetLastError();
}
extern "C" int clock_walk(void* sink, cudaStream_t s) { walk<<<80, 32, 0, s>>>(7, static_cast<unsigned*>(sink)); return cudaGetLastError(); }
extern "C" int clock_nothing(cudaStream_t s) { nothing<<<1, 32, 0, s>>>(); return cudaGetLastError(); }
