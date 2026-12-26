// SPDX-License-Identifier: Apache-2.0
// For settle_replay.py only: what stands around a settle in a round. The reading loop and `walk` are those of decode/kernels/inkling2_dense/replay.cu.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "inkling2_abi.h"
#include "volta.cuh"

namespace {
constexpr int Pairs = ink::Hidden / 2, Chunks = Pairs / 32;

struct Letters {
  const ink::Round* round;
  uint32_t* to[4];
  int32_t places;
};
// The live rows of one word in each of `places` places [8][4608] FP16: numbers between 0.5 and 1 of both signs.
__device__ __forceinline__ void write(const Letters& a, int row, int chunk, int lane) {
  if (row >= a.round->live) return;
  const int word = row * Pairs + chunk * 32 + lane;
  const uint32_t r = (word + 1) * 2654435761u, v = ((r >> 4) & 0x83ff83ffu) | 0x38003800u;
#pragma unroll 1
  for (int c = 0; c < a.places; ++c) volta::post(a.to[c] + word, v);
}

// What feeds a settle: reads 2 KB units (a block one stretch, eight warps in turn) as a multiply does, so that nothing of the settle is left in the second-level cache, and
// ends by writing the letters, every block a part of them.
constexpr int WorkBlocks = 2 * Chunks;
__global__ void __launch_bounds__(256) work(const uint4* from, int units, const Letters a, unsigned* sink) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const uint4* w = from + (size_t(blockIdx.x) * 8 * units + warp) * 128 + lane;
  uint4 c[4];
#pragma unroll
  for (int l = 0; l < 4; ++l) c[l] = __ldg(w + 32 * l);
  unsigned all = 0;
#pragma unroll 1
  for (int left = units - 1;; --left) {
    w += 1024;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
      all ^= c[l].x ^ c[l].y ^ c[l].z ^ c[l].w;
      if (left > 0) c[l] = __ldg(w + 32 * l);
    }
    if (left <= 0) break;
  }
  if (all == 0x9e3779b9u) *sink = all;
  __syncthreads();
  if ((lane >> 4) == (blockIdx.x & 1)) write(a, warp, blockIdx.x >> 1, lane);
}

// A long program: more than the 128 KB of code a compute unit keeps.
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

extern "C" int replay_work(const void* from, int units, const void* round, void* const* to, int places, void* sink, cudaStream_t s) {
  Letters a{};
  a.round = static_cast<const ink::Round*>(round), a.places = places;
  for (int c = 0; c < places; ++c) a.to[c] = static_cast<uint32_t*>(to[c]);
  work<<<WorkBlocks, 256, 0, s>>>(static_cast<const uint4*>(from), units, a, static_cast<unsigned*>(sink));
  return cudaGetLastError();
}
extern "C" int replay_walk(void* sink, cudaStream_t s) { walk<<<80, 32, 0, s>>>(7, static_cast<unsigned*>(sink)); return cudaGetLastError(); }
extern "C" int replay_nothing(int blocks, int threads, cudaStream_t s) { nothing<<<blocks, threads, 0, s>>>(); return cudaGetLastError(); }
// Every card of the board may write into every other one's memory.
extern "C" int replay_link(int cards) {
  for (int d = 0; d < cards; ++d) {
    if (const auto rc = cudaSetDevice(d)) return rc;
    for (int p = 0; p < cards; ++p)
      if (p != d)
        if (const auto rc = cudaDeviceEnablePeerAccess(p, 0); rc && rc != cudaErrorPeerAccessAlreadyEnabled) return rc;
  }
  return cudaSetDevice(0);
}
