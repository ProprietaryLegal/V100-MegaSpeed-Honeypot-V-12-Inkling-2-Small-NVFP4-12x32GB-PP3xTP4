// SPDX-License-Identifier: Apache-2.0
// For replay.py only: what stands between two multiplies in a layer, the ceiling they are measured against, and two questions to the chip.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

#include "tile.cuh"

namespace {
// Reads units of Bits x 128 bytes in the multiply's own order (a block one stretch, eight warps in turn) and does nothing with them.
template <int Bits>
__global__ void __launch_bounds__(256) eat(const char* from, int units, unsigned* sink) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const char* w = from + (size_t(blockIdx.x) * 8 * units + warp) * (Bits * 128);
  uint32_t c[Bits];
#pragma unroll
  for (int l = 0; l < 4; ++l) ink_dense::take<Bits>(c, w, lane, l, true);
  unsigned all = 0;
#pragma unroll 1
  for (int left = units - 1;; --left) {
    w += 8 * Bits * 128;
#pragma unroll
    for (int i = 0; i < Bits; ++i) all ^= c[i];
#pragma unroll
    for (int l = 0; l < 4; ++l) ink_dense::take<Bits>(c, w, lane, l, left > 0);
    if (left <= 0) break;
  }
  if (all == 0x9e3779b9u) *sink = all;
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

// A stand-in for a launch that waits more than it reads, as attention does: 512 threads a block hold 64 numbers for `ticks` ticks of their unit's clock.
__global__ void spin(int ticks, unsigned* sink) {
  const long long until = clock64() + ticks;
  uint32_t keep[64];
#pragma unroll
  for (int i = 0; i < 64; ++i) asm volatile("mov.u32 %0, %%clock;" : "=r"(keep[i]));  // numbers that no compiler can make a second time: it has to keep them
  while (clock64() < until) {}
  unsigned all = 0;
#pragma unroll
  for (int i = 0; i < 64; ++i) all = all * 3 + keep[i];
  if (all == 0x9e3779b9u) *sink = all;
}

// Runner n of a relay: every block waits until all blocks of runner n - 1 have written their word, works for `ticks` ticks, writes its own. Launched into two queues in
// turn, each runner is on its unit before the one ahead of it has ended. It never hangs: past `most` ticks it counts itself in late[0] and goes on.
__global__ void relay(uint4* words, int n, int ticks, long long most, unsigned* late) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  if (warp == 0) {
    const long long until = clock64() + most;
#pragma unroll 1
    for (unsigned missing = n > 0;; ) {
      if (missing) {  // 80 words of 4 bytes, 20 lanes read 16 bytes each
        uint4 v = make_uint4(n, n, n, n);
        if (lane < 20) asm volatile("ld.volatile.global.v4.b32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(words + (n - 1) * 20 + lane) : "memory");
        missing = !__all_sync(~0u, v.x == unsigned(n) && v.y == unsigned(n) && v.z == unsigned(n) && v.w == unsigned(n));
      }
      if (!missing) break;
      if (clock64() > until) {
        if (lane == 0) atomicAdd(late, 1u);
        break;
      }
    }
  }
  __syncthreads();
  const long long until = clock64() + ticks;
  while (clock64() < until) {}
  __syncthreads();
  if (threadIdx.x == 0) *reinterpret_cast<volatile unsigned*>(reinterpret_cast<unsigned*>(words + n * 20) + blockIdx.x) = n + 1;
}

// The tensor core alone: 32 lanes' fragments of A and B in, c: the eight sums of each lane before, and after.
__global__ void product(const uint2* a, const uint2* b, float* c) {
  const int lane = threadIdx.x, at = blockIdx.x * 32 + lane;
  float s[8];
  for (int i = 0; i < 8; ++i) s[i] = c[at * 8 + i];
  INK_MMA(s, a[at].x, a[at].y, b[at].x, b[at].y);
  for (int i = 0; i < 8; ++i) c[at * 8 + i] = s[i];
}
// Which FP16 patterns the conversion makes of FP32 numbers base .. base + 256 * blocks - 1.
__global__ void convert(unsigned base, unsigned* seen) {
  const unsigned u = base + blockIdx.x * 256 + threadIdx.x;
  const half h = __float2half_rn(*reinterpret_cast<const float*>(&u));
  atomicAdd(seen + *reinterpret_cast<const uint16_t*>(&h), 1u);
}

// A stand-in for the settle kernel that follows "out": waits for the parts of the three other cards, keeps a copy if asked, puts "nothing here yet" back.
// It never hangs: past its ticks it counts the packet in late[sender] and goes on.
struct Gather {
  uint4 *from[3], *copy;
  unsigned* late;
  long long ticks;
  int packets;
};
__global__ void gather(const __grid_constant__ Gather a) {
  using ink_dense::Empty;
  const int i = blockIdx.x * 256 + threadIdx.x;
  if (i >= a.packets) return;
  const long long until = clock64() + a.ticks;
#pragma unroll 1
  for (int s = 0; s < 3; ++s) {
    uint4 v;
    for (;;) {
      asm volatile("ld.volatile.global.v4.b32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(a.from[s] + i) : "memory");
      if (!(__vcmpeq2(v.x, Empty) | __vcmpeq2(v.y, Empty) | __vcmpeq2(v.z, Empty) | __vcmpeq2(v.w, Empty))) break;
      if (clock64() > until) {
        atomicAdd(a.late + s, 1u);
        break;
      }
    }
    if (a.copy) a.copy[s * a.packets + i] = v;
    a.from[s][i] = make_uint4(Empty, Empty, Empty, Empty);
  }
}
}  // namespace

// from: the three other cards' parts in this card's mailbox; copy: null or room for them; late: [3]
extern "C" int replay_gather(void* const* from, int packets, void* copy, void* late, long long ticks, cudaStream_t s) {
  Gather a{};
  for (int i = 0; i < 3; ++i) a.from[i] = static_cast<uint4*>(from[i]);
  a.copy = static_cast<uint4*>(copy), a.late = static_cast<unsigned*>(late), a.ticks = ticks, a.packets = packets;
  gather<<<(packets + 255) / 256, 256, 0, s>>>(a);
  return cudaGetLastError();
}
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
extern "C" int replay_eat(const void* from, int blocks, int units, int bits, void* sink, cudaStream_t s) {
  const char* w = static_cast<const char*>(from);
  unsigned* to = static_cast<unsigned*>(sink);
  switch (bits) {
    case 16: eat<16><<<blocks, 256, 0, s>>>(w, units, to); break;
    case 12: eat<12><<<blocks, 256, 0, s>>>(w, units, to); break;
    case 11: eat<11><<<blocks, 256, 0, s>>>(w, units, to); break;
    case 9: eat<9><<<blocks, 256, 0, s>>>(w, units, to); break;
    case 8: eat<8><<<blocks, 256, 0, s>>>(w, units, to); break;
    default: return cudaErrorInvalidValue;
  }
  return cudaGetLastError();
}
extern "C" int replay_walk(void* sink, cudaStream_t s) { walk<<<80, 32, 0, s>>>(7, static_cast<unsigned*>(sink)); return cudaGetLastError(); }
extern "C" int replay_spin(int blocks, int ticks, void* sink, cudaStream_t s) {
  spin<<<blocks, 512, 0, s>>>(ticks, static_cast<unsigned*>(sink));
  return cudaGetLastError();
}
// words: [runners][80] zeros
extern "C" int replay_relay(void* words, int n, int ticks, long long most, void* late, cudaStream_t s) {
  relay<<<80, 256, 0, s>>>(static_cast<uint4*>(words), n, ticks, most, static_cast<unsigned*>(late));
  return cudaGetLastError();
}
extern "C" int replay_product(const void* a, const void* b, void* c, int warps, cudaStream_t s) {
  product<<<warps, 32, 0, s>>>(static_cast<const uint2*>(a), static_cast<const uint2*>(b), static_cast<float*>(c));
  return cudaGetLastError();
}
extern "C" int replay_convert(unsigned base, int blocks, void* seen, cudaStream_t s) { convert<<<blocks, 256, 0, s>>>(base, static_cast<unsigned*>(seen)); return cudaGetLastError(); }
