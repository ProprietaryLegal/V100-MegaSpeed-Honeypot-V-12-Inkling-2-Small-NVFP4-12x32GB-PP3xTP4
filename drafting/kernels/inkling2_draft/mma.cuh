// SPDX-License-Identifier: Apache-2.0
// Tensor-core steps and single instructions of sm_70 for attend.cu: decode/kernels/inkling2_attend/volta.cuh as of b8c5a66 (Apache-2.0); below this line only `down` has changed.
// decode/kernels/v41slim/mma.cuh (tested there against FP64 products); `down` is slim_settle.cu's. The shuffles are written as one instruction
// because nvcc makes a call of __shfl_*_sync on sm_70 (READ: decode_attention2.py at 2e4c060, see CREDITS.md).
#pragma once
#include <cuda_fp16.h>

#include <cstdint>

// C[8 x 8] += A[8 x 4] B[4 x 8], FP16 in, FP32 sums, one product a quad pair (lanes 4q .. 4q + 3 and 16 + 4q .. 19 + 4q).
//   A by rows: a lane holds row (lane & 3) + 4 * (lane >> 4), K 0..3 in two registers. B by columns: column (lane & 3) + 4 * (lane >> 4), K 0..3.
//   B by rows: K = lane & 3, columns 4 * (lane >> 4) + 0..3.
//   C: register i of a lane is row (lane & 1) + (i & 2) + 4 * (lane >> 4), column (lane & 2) + 4 * (i >> 2) + (i & 1).
#define INK_MMA_ORDER(ORDER, C, A0, A1, B0, B1)                                                                                \
  asm volatile("mma.sync.aligned.m8n8k4." ORDER                                                                                \
               ".f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};\n"                   \
               : "+f"((C)[0]), "+f"((C)[1]), "+f"((C)[2]), "+f"((C)[3]), "+f"((C)[4]), "+f"((C)[5]), "+f"((C)[6]), "+f"((C)[7]) \
               : "r"(A0), "r"(A1), "r"(B0), "r"(B1))
#define INK_MMA_COLS(C, A0, A1, B0, B1) INK_MMA_ORDER("row.col", C, A0, A1, B0, B1)
#define INK_MMA_ROWS(C, A0, A1, B0, B1) INK_MMA_ORDER("row.row", C, A0, A1, B0, B1)

namespace volta {
__device__ __forceinline__ float swap(float v, int lanes_apart) {
  float r;
  asm volatile("shfl.sync.bfly.b32 %0, %1, %2, 0x1f, 0xffffffff;" : "=f"(r) : "f"(v), "r"(lanes_apart));
  return r;
}
__device__ __forceinline__ float exp2(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}
__device__ __forceinline__ float log2(float x) {
  float y;
  asm("lg2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}
__device__ __forceinline__ float rsqrt(float x) {
  float y;
  asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}
__device__ __forceinline__ float rcp(float x) {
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

// N sums over the lanes of a warp (N a power of two, at most 32), lanes 16 apart first, then 8, 4, 2, 1. While more than one sum is left each lane goes on
// with half of them and its partner with the other half. Lane l ends with sum l * N / 32. A step a function, not a loop: nvcc unrolls a loop over halves only in part, and the
// sums then lie in memory (128 bytes a thread for 32 of them).
template <int N, int Apart = 16>
__device__ __forceinline__ float down(const float (&v)[N]) {
  if constexpr (N > 1) {
    const bool upper = threadIdx.x & Apart;
    float half[N / 2];
#pragma unroll
    for (int i = 0; i < N / 2; ++i) half[i] = (upper ? v[i + N / 2] : v[i]) + swap(upper ? v[i] : v[i + N / 2], Apart);
    return down<N / 2, Apart / 2>(half);
  } else if constexpr (Apart > 0) {
    const float two[1] = {v[0] + swap(v[0], Apart)};
    return down<1, Apart / 2>(two);
  } else {
    return v[0];
  }
}
template <int From, int To>
__device__ __forceinline__ float sum(float v) {
#pragma unroll
  for (int s = From; s >= To; s /= 2) v += swap(v, s);
  return v;
}
template <int From, int To>
__device__ __forceinline__ float largest(float v) {
#pragma unroll
  for (int s = From; s >= To; s /= 2) v = fmaxf(v, swap(v, s));
  return v;
}
}  // namespace volta
