// SPDX-License-Identifier: Apache-2.0
// Single instructions of sm_70 that these kernels use. The shuffles are written as one instruction because nvcc makes a call of __shfl_*_sync on sm_70
// (READ: sm70/ops/conv_mix2.py at 2e4c060, see CREDITS.md). Volatile accesses go past the L1 cache: another block or card writes there while the kernel runs.
#pragma once
#include <cuda_fp16.h>

#include <cstdint>

namespace volta {
__device__ __forceinline__ float swap(float v, int apart) {
  float r;
  asm volatile("shfl.sync.bfly.b32 %0, %1, %2, 0x1f, 0xffffffff;" : "=f"(r) : "f"(v), "r"(apart));
  return r;
}
__device__ __forceinline__ float from_lane(float v, int lane) {
  float r;
  asm volatile("shfl.sync.idx.b32 %0, %1, %2, 0x1f, 0xffffffff;" : "=f"(r) : "f"(v), "r"(lane));
  return r;
}
__device__ __forceinline__ float two_to(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}
__device__ __forceinline__ float one_over_root(float x) {
  float y;
  asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}
__device__ __forceinline__ float one_over(float x) {
  float y;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}
__device__ __forceinline__ float2 floats(uint32_t two) { return __half22float2(*reinterpret_cast<const half2*>(&two)); }
__device__ __forceinline__ uint32_t halves(float a, float b) {
  const half2 h = __floats2half2_rn(a, b);
  return *reinterpret_cast<const uint32_t*>(&h);
}
__device__ __forceinline__ uint32_t fresh(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.volatile.global.u32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}
__device__ __forceinline__ void post(uint32_t* p, uint32_t v) { asm volatile("st.volatile.global.u32 [%0], %1;" : : "l"(p), "r"(v) : "memory"); }
__device__ __forceinline__ float4 fresh(const float4* p) {
  float4 v;
  asm volatile("ld.volatile.global.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p));
  return v;
}
__device__ __forceinline__ void post(float* p, float v) { asm volatile("st.volatile.global.f32 [%0], %1;" : : "l"(p), "f"(v) : "memory"); }
__device__ __forceinline__ void post(float4* p, float a, float b, float c, float d) {
  asm volatile("st.volatile.global.v4.f32 [%0], {%1,%2,%3,%4};" : : "l"(p), "f"(a), "f"(b), "f"(c), "f"(d) : "memory");
}
// Every lane ends with the sum over the warp, the same bits in all of them: at each step both partners add the same two numbers. Last > 1: only over the lanes
// that agree in their lowest bits (2: even and odd lanes apart).
template <int N, int Last = 1>
__device__ __forceinline__ void over_warp(float (&v)[N]) {
#pragma unroll
  for (int apart = 16; apart >= Last; apart >>= 1)
#pragma unroll
    for (int i = 0; i < N; ++i) v[i] += swap(v[i], apart);
}
// N numbers a lane in; lane i ends with the warp's sum of number i % N. Each step sends away what the partner will finish: N + log2(32 / N) - 1 exchanges, not 5 N.
template <int N>
struct Many {
  float v[N];
};
template <int N>
__device__ __forceinline__ float one_of(Many<N> a, int lane) {
#pragma unroll
  for (int half = N / 2; half; half >>= 1) {
    const bool high = lane & half;
#pragma unroll
    for (int i = 0; i < half; ++i) a.v[i] = (high ? a.v[i + half] : a.v[i]) + swap(high ? a.v[i] : a.v[i + half], half);
  }
#pragma unroll
  for (int apart = N; apart < 32; apart <<= 1) a.v[0] += swap(a.v[0], apart);
  return a.v[0];
}
}  // namespace volta
