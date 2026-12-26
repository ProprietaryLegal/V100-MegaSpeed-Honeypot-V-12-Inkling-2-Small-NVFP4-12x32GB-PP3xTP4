// SPDX-License-Identifier: Apache-2.0
// One tensor-core step of sm_70, and the numbers' small helpers. The step: four products C[8 x 8] += A[8 x 4] B[4 x 8] at once, FP16 in, FP32 sums (PTX ISA, "Matrix Fragments for mma.m8n8k4").
// Lanes 4g .. 4g + 3 and 16 + 4g .. 19 + 4g make product g. With low = lane & 3 and high = lane >> 4:
//   A by rows: the lane holds row low + 4 high, k 0..3.       B by columns: column low + 4 high, k 0..3.       B by rows: k = low, columns 4 high + 0..3.
//   C: number e is row (lane & 1) + (e & 2) + 4 high, column (e & 4) + (lane & 2) + (e & 1).
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

#define INK_STEP(ORDER, C, A0, A1, B0, B1)                                                                                         \
  asm volatile("mma.sync.aligned.m8n8k4." ORDER ".f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "                 \
               "{%0,%1,%2,%3,%4,%5,%6,%7};\n"                                                                                      \
               : "+f"((C)[0]), "+f"((C)[1]), "+f"((C)[2]), "+f"((C)[3]), "+f"((C)[4]), "+f"((C)[5]), "+f"((C)[6]), "+f"((C)[7])    \
               : "r"(A0), "r"(A1), "r"(B0), "r"(B1))

namespace ink {
constexpr float Log2e = 1.4426950408889634f;
__device__ __forceinline__ float ex2(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}
// PTX ISA 9.5: rcp.approx one unit in the last place, sqrt.approx 2^-23, lg2.approx 2^-22.
__device__ __forceinline__ float over(float x) {
  float y;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}
__device__ __forceinline__ float root(float x) {
  float y;
  asm("sqrt.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}
__device__ __forceinline__ float log2of(float x) {
  float y;
  asm("lg2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

__device__ __forceinline__ unsigned halves(float a, float b) {
  const half2 h = __floats2half2_rn(a, b);
  return *reinterpret_cast<const unsigned*>(&h);
}
__device__ __forceinline__ float2 floats(unsigned v) { return __half22float2(*reinterpret_cast<const half2*>(&v)); }
}  // namespace ink
