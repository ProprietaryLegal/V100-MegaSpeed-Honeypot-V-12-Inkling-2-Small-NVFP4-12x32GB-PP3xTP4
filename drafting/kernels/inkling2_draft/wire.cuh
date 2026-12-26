// SPDX-License-Identifier: Apache-2.0
// How the four cards tell each other small things, and the few sm_70 instructions that the kernels of this folder share.
//
// A word between cards has 64 bits: 32 of content, 32 that say which exchange it belongs to. PTX promises that a 64-bit access is one access, and nothing of the kind for
// 16 bytes (PTX ISA 9.5, 8.2.4: a vector access counts as several, in any order). So every word shows by itself whether it has come: no fence, no emptying, and no old
// word is taken for a new one. Exchange n lies in place n % 2: a card can begin n + 1 only when it has the others' words of n, and n + 2 only when all have ended n.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "../../../models/inkling2/include/inkling2_abi.h"

#ifndef BREAK  // builds that must fail the test
#define BREAK 0
#endif
#ifndef SLOW  // 1: card 1 looks at the others' words 100,000 ticks after they have come, as a card would that is busy with something else
#define SLOW 0
#endif

namespace wire {
constexpr int Cards = ink::Cards, Items = 1024;  // pairs of 32-bit numbers; the most one exchange carries

struct Box {
  uint32_t exchanges, pad[63];       // made so far, by all kernels that use the box: the same number on the four cards
  ulonglong2 word[2][Cards][Items];  // [place][sender]
};

__device__ __forceinline__ uint32_t fresh(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.volatile.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ uint4 fresh(const uint4* p) {
  uint4 v;
  asm volatile("ld.volatile.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ ulonglong2 fresh(const ulonglong2* p) {
  ulonglong2 v;
  asm volatile("ld.volatile.global.v2.u64 {%0,%1}, [%2];" : "=l"(v.x), "=l"(v.y) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ uint2 both(const uint64_t* p) {  // two words that the host has written as one
  uint64_t v;
  asm volatile("ld.volatile.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
  return make_uint2(uint32_t(v), uint32_t(v >> 32));
}
__device__ __forceinline__ void post(uint32_t* p, uint32_t v) { asm volatile("st.volatile.global.u32 [%0], %1;" : : "l"(p), "r"(v) : "memory"); }
__device__ __forceinline__ void post(uint4* p, uint4 v) {
  asm volatile("st.volatile.global.v4.u32 [%0], {%1,%2,%3,%4};" : : "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
__device__ __forceinline__ void post(ulonglong2* p, ulonglong2 v) { asm volatile("st.volatile.global.v2.u64 [%0], {%1,%2};" : : "l"(p), "l"(v.x), "l"(v.y) : "memory"); }

// What went wrong first stays in the status word: whoever gives up later does so because of it.
__device__ __forceinline__ void tell(uint32_t* status, uint32_t what) { atomicCAS(status, 0u, what); }

// A wait with an end. The one that gives up says in `status` who was missing.
struct Patience {
  int64_t limit, until;
  __device__ __forceinline__ bool over() {
    const int64_t now = clock64();
    if (!until) until = now + limit;
    return now > until;
  }
};

// Every thread of one block a card calls this. mine(i): this card's item i < n. take(c, i, v): card c's item i, for c = 0 .. 3 in this order, this card's own among them;
// thread i % Threads gets all four. Returns the cards that never came (the same for every thread), 0 when all is well.
template <int Threads, class Mine, class Take>
__device__ __forceinline__ uint32_t exchange(Box* const* box, int card, uint32_t number, int n, int64_t limit, uint32_t* missing, const Mine& mine, const Take& take) {
  const int t = threadIdx.x, place = BREAK == 12 ? 0 : number & 1;
  const uint64_t tag = uint64_t(number) << 32;
#pragma unroll 1
  for (int i = t; i < n; i += Threads) {
    const uint2 v = mine(i);
#pragma unroll
    for (int c = 0; c < Cards; ++c)
      if (c != card) post(&box[c]->word[place][card][i], make_ulonglong2(v.x | tag, v.y | tag));
  }
  if (SLOW && card == 1)
    for (const int64_t until = clock64() + 100'000; clock64() < until;) {}
  uint32_t gone = 0;
  Patience wait{limit, 0};
#pragma unroll 1
  for (int i = t; i < n && !gone; i += Threads)
#pragma unroll 1
    for (int c = 0; c < Cards && !gone; ++c) {
      uint2 v = mine(i);
      while (c != card) {
        const ulonglong2 w = fresh(&box[card]->word[place][c][i]);
        v = make_uint2(uint32_t(w.x), uint32_t(w.y));
        if (uint32_t(w.x >> 32) == number && uint32_t(w.y >> 32) == number) break;
        if (BREAK == 13 && w.x) break;
        if (wait.over()) {
          gone = 1u << c;
          break;
        }
      }
      take(c, i, v);
    }
  if (t == 0) *missing = 0;
  __syncthreads();
  if (gone) atomicOr(missing, gone);
  __syncthreads();
  const uint32_t all = *missing;
  __syncthreads();
  return all;
}

// -- numbers in order -----------------------------------------------------------------------------

// FP32 to integers in the same order, -0 and +0 alike: `key` of sampling.py.
__device__ __forceinline__ uint32_t key(float v) {
  const uint32_t bits = __float_as_uint(v + 0.f);
  return bits & 0x80000000u ? ~bits & 0x7fffffffu : bits | 0x80000000u;
}

// -- noise ----------------------------------------------------------------------------------------

// The rule of sampling.py; mix32 and the seed of a place are those of drafting/kernels/v41dk23/pick.cuh.
__device__ __forceinline__ uint32_t mix32(uint32_t x) {
  x = (x ^ (x >> 16)) * 0x7FEB352Du;
  x = (x ^ (x >> 15)) * 0x846CA68Bu;
  return x ^ (x >> 16);
}
__device__ __forceinline__ uint32_t place_seed(uint64_t seed, int32_t place) { return mix32(mix32(uint32_t(seed) ^ mix32(uint32_t(seed >> 32) ^ 0x9E3779B9u)) ^ uint32_t(place)); }
__device__ __forceinline__ float noise(uint32_t seed, uint32_t token) {
  const uint32_t h = mix32(mix32(token ^ seed) ^ (seed + 0x6A09E667u));
  const float u = fminf((float(h) + 0.5f) * 0x1p-32f, 1.f - 0x1p-24f);
  return -logf(-log1pf(-u));
}
__device__ __forceinline__ float softcap(float raw) { return 30.f * tanhf(raw / 30.f); }

// -- inside a warp --------------------------------------------------------------------------------

// One instruction each: nvcc makes a call of __shfl_*_sync on sm_70 (READ: links/kernels/inkling2_settle/volta.cuh).
__device__ __forceinline__ uint32_t swap(uint32_t v, int apart) {
  uint32_t r;
  asm volatile("shfl.sync.bfly.b32 %0, %1, %2, 0x1f, 0xffffffff;" : "=r"(r) : "r"(v), "r"(apart));
  return r;
}
__device__ __forceinline__ int32_t swap(int32_t v, int apart) { return int32_t(swap(uint32_t(v), apart)); }
__device__ __forceinline__ float swap(float v, int apart) { return __uint_as_float(swap(__float_as_uint(v), apart)); }
__device__ __forceinline__ uint64_t swap(uint64_t v, int apart) { return uint64_t(swap(uint32_t(v >> 32), apart)) << 32 | swap(uint32_t(v), apart); }
template <class T>
__device__ __forceinline__ T over_warp(T v) {
#pragma unroll
  for (int apart = 16; apart; apart >>= 1) v += swap(v, apart);
  return v;
}
__device__ __forceinline__ float2 floats(uint32_t two) { return __half22float2(*reinterpret_cast<const half2*>(&two)); }
__device__ __forceinline__ uint32_t halves(float a, float b) {
  const half2 h = __floats2half2_rn(a, b);
  return *reinterpret_cast<const uint32_t*>(&h);
}
}  // namespace wire
