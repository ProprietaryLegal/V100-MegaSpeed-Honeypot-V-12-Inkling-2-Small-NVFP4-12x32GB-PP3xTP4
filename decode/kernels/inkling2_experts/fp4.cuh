// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// NVFP4 weights to the operands of mma.m8n8k4. The first form came from decode/kernels/v41slim/fp4.cuh (there from vLLM and dnv2003/v100-skinny, MIT,
// LICENSE.v100-skinny). New here is the order of the bits, made by prepare.cu: opening a word took two thirds of all computing, most of it in PRMT.
//
// A code c of {0, .5, 1, 1.5, 2, 3, 4, 6} has three value bits; as bits 11 to 9 of a half they are c * 2^-14 in FP16, with the sign in bit 15. A word has eight codes,
// two in a byte: the even one lies as it is needed (sign bit 7, value bits 3 to 1), the odd one has its value in bits 6 to 4 and its sign in bit 0. So a mask gives
// two codes, a shift and a mask two more, and the odd ones take two shifts to come where the even ones were.
// A scale byte s (FP8 e4m3, a normal number: the packer counts the others) is kept as s + 0x78, which moved to bits 14 to 7 is s * 2^7 in FP16.
// The product c * s * 2^-7 has six significant bits and lies in 2^-14 .. 21, so FP16 holds it exactly.
#pragma once
#include <cuda_fp16.h>

#include <cstdint>

namespace {
constexpr int WeightShift = 7;  // the multiply sees weight / (amax / denominator) * 2^-7
constexpr uint32_t CodeBits = 0x8e008e00u, ScaleBits = 0x7f807f80u;
// Which of a word's eight inputs is the even code of byte j: 2 0 3 1. The odd one's number is four higher.
__host__ __device__ constexpr int even_input(int j) { return 2 * (1 - (j & 1)) + (j >> 1); }

// Inputs 0 and 1, 2 and 3, 4 and 5, 6 and 7.
__device__ __forceinline__ void open_codes(uint32_t w, uint32_t (&t)[4]) {
  const uint32_t odd = ((w << 7) & 0x80808080u) | ((w >> 3) & 0x7f7f7f7fu);
  t[0] = w & CodeBits, t[1] = (w << 8) & CodeBits, t[2] = odd & CodeBits, t[3] = (odd << 8) & CodeBits;
}
// Two codes times one scale, half Which of s.
template <int Which>
__device__ __forceinline__ uint32_t times(uint32_t t, uint32_t s) {
  uint32_t r;
  if (Which == 0) asm("{ .reg .b16 l, h; .reg .b32 p; mov.b32 {l, h}, %2; mov.b32 p, {l, l}; mul.rn.f16x2 %0, %1, p; }" : "=r"(r) : "r"(t), "r"(s));
  else asm("{ .reg .b16 l, h; .reg .b32 p; mov.b32 {l, h}, %2; mov.b32 p, {h, h}; mul.rn.f16x2 %0, %1, p; }" : "=r"(r) : "r"(t), "r"(s));
  return r;
}
__device__ __forceinline__ void mma(float (&c)[8], uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7])
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}
// A word of eight codes against pieces of 8 inputs: two products.
template <int Which>
__device__ __forceinline__ void mul8(float (&c)[8], const uint4& a, uint32_t codes, uint32_t scales) {
  uint32_t t[4];
  open_codes(codes, t);
  mma(c, a.x, a.y, times<Which>(t[0], scales), times<Which>(t[1], scales));
  mma(c, a.z, a.w, times<Which>(t[2], scales), times<Which>(t[3], scales));
}
// Which element of C a lane's register i holds: row (lane & 1) + (i & 2) + 4 * (lane >> 4), column 8 * quad pair + (lane & 2) + 4 * (i >> 2) + (i & 1).

// The same two products for four rows at the most. The machine makes a lane's eight sums in four steps of two, one instruction each (HMMA.884 STEP0 to STEP3). With the weights as A and the inputs as B a
// column of C is a row of the inputs, so STEP2 and STEP3 make the sums of rows 4 to 7, which nobody has. Nobody reads them here, they begin with whatever lies in the registers, and trim.py takes their
// steps out of the finished program: the compiler leaves them in. The four sums that stay are to the last bit those of mul8.
// Register i of a lane holds output (lane & 1) + (i & 2) + 4 * (lane >> 4) of its quad pair's eight, for row (lane & 2) + (i & 1).
__device__ __forceinline__ void mma_few(float (&c)[4], uint32_t w0, uint32_t w1, uint32_t x0, uint32_t x1) {
  float none[4];
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(none[0]), "+f"(none[1]), "+f"(none[2]), "+f"(none[3])
      : "r"(w0), "r"(w1), "r"(x0), "r"(x1));
}
template <int Which>
__device__ __forceinline__ void mul8_few(float (&c)[4], const uint4& x, uint32_t codes, uint32_t scales) {
  uint32_t t[4];
  open_codes(codes, t);
  mma_few(c, times<Which>(t[0], scales), times<Which>(t[1], scales), x.x, x.y);
  mma_few(c, times<Which>(t[2], scales), times<Which>(t[3], scales), x.z, x.w);
}
}  // namespace
