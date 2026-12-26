// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// Expert weights as decode/kernels/inkling2_experts/prepare.cu leaves them, to operands of the tensor cores; open_codes is that lane's (its fp4.cuh explains the bits),
// the first form came from the grouped SM70 MoE and QPN code in vLLM, derived from dnv2003/v100-skinny (MIT, see LICENSE.v100-skinny).
#pragma once
#include <cuda_fp16.h>
#include <stdint.h>

namespace ink::read {
// An expert is one run of slabs: [36 tiles of 32 outputs][72], then [144 tiles][9]. A slab is 64 inputs of a tile, four groups of 16 with a scale each; column(l) is lane l's output.
struct Slab {
  uint2 code[2][32][2];  // [groups 0 1 | 2 3][lane][group]
  uint8_t scale[32][4];  // [lane][group]: s + 0x78
};
constexpr int UpTiles = 36, UpSlabs = 72, DownTiles = 144, DownSlabs = 9, ExpertSlabs = UpTiles * UpSlabs + DownTiles * DownSlabs;
static_assert(sizeof(Slab) == 1152);

__device__ __forceinline__ unsigned bits(half2 h) { return *reinterpret_cast<unsigned*>(&h); }

// A kept scale byte as FP16 times 2^7, twice. Exact.
__device__ __forceinline__ unsigned widen(unsigned b) { return (b << 7) | (b << 23); }

// Eight codes times a widened scale: b[i] holds inputs 2i and 2i + 1, code * scale * 2^-7. Exact.
__device__ __forceinline__ void codes8(unsigned w, unsigned scale, unsigned (&b)[4]) {
  constexpr unsigned Bits = 0x8e008e00u;
  unsigned odd;  // ((w << 7) & 0x80808080) | ((w >> 3) & 0x7f7f7f7f): one instruction chooses, 0xca is "a ? b : c"; left to itself the compiler takes two
  asm("lop3.b32 %0, %1, %2, %3, 0xca;" : "=r"(odd) : "r"(0x80808080u), "r"(w << 7), "r"(w >> 3));
#if BREAK == 8  // two pairs of inputs change places
  b[1] = w & Bits, b[0] = (w << 8) & Bits, b[2] = odd & Bits, b[3] = (odd << 8) & Bits;
#else
  b[0] = w & Bits, b[1] = (w << 8) & Bits, b[2] = odd & Bits, b[3] = (odd << 8) & Bits;
#endif
#pragma unroll
  for (int i = 0; i < 4; i++) asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(b[i]) : "r"(b[i]), "r"(scale));
}
constexpr float Unscale = 128.f;  // what the sums still have to be multiplied with, beside the expert's own factor

// Four products of 8 x 4 by 4 x 8: lanes l, l + 4, .. share the 8 rows of A, B holds 32 columns. C[i]: row (l & 1) + (i & 2) + 4 (l >> 4),
// column 8 ((l >> 2) & 3) + (l & 2) + (i & 4) + (i & 1) (PTX ISA, mma.m8n8k4 with .f32 sums).
#define INK_MMA(C, A0, A1, B0, B1)                                                                                                   \
  asm volatile("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};\n" \
               : "+f"(C[0]), "+f"(C[1]), "+f"(C[2]), "+f"(C[3]), "+f"(C[4]), "+f"(C[5]), "+f"(C[6]), "+f"(C[7])                      \
               : "r"(A0), "r"(A1), "r"(B0), "r"(B1))
}  // namespace ink::read
