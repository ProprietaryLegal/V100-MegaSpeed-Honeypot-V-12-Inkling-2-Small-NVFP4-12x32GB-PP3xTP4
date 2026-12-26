// SPDX-License-Identifier: Apache-2.0
// From a matrix as the pack has it, [rows][k] in BF16 or FP16, to one of the two orders of tile.cuh; or, with 9 and 8 bits, from numbers chosen before. Runs once a matrix, on the card, at
// the engine's start.
// What a format holds is said in check.py too (`held`), in other words and another language; the test compares the two number by number.
#include <cuda_runtime.h>

#include <cstddef>

#include "inkling2_dense.h"
#include "tile.cuh"

namespace {
using namespace ink_dense;

struct Args {
  const uint16_t* src;
  const int16_t* chosen;  // not null: the codes, with their factors and powers of two, in place of src
  const uint8_t* its_factor;
  const float* its_power;
  char* code;
  uint32_t* factors;
  float* scale;
  uint32_t* inexact;
  int first[3], row0[3], rows[3];  // of each group: its first strip or tile, its first row in src, its rows
  int k;
  bool bf16;
  Cut cut;  // writing order
};

__device__ float from_bits(uint32_t u) { return *reinterpret_cast<const float*>(&u); }
__device__ uint32_t half_bits(float f) {
  const half h = __float2half_rn(f);
  return *reinterpret_cast<const uint16_t*>(&h);
}
__device__ float value(uint32_t bits) {
  const uint16_t u = bits;
  return __half2float(*reinterpret_cast<const half*>(&u));
}
// The nearest number with 8 significant bits and no step below 2^-21, as FP16 bits: what 12 and 11 bits hold of a number scaled to their range.
__device__ uint32_t short_bits(float v) {
  const float size = fabsf(v);
  const uint32_t sign = v < 0.f ? 0x8000u : 0u;
  if (size < 0x1p-14f) return sign | (uint32_t(rintf(size * 0x1p21f)) << 3);
  const float step = ldexpf(1.f, ilogbf(size) - 7);
  return sign | half_bits(rintf(size / step) * step);
}

// A lane's row of the matrix, zeros past the end of its group.
struct Row {
  const uint16_t* src;
  bool real, bf16;
  __device__ float operator()(int i) const { return !real ? 0.f : bf16 ? from_bits(uint32_t(src[i]) << 16) : value(src[i]); }
};
__device__ int row_at(const Args& a, int piece, int size, int n) {  // of the matrix; -1: past the end of its group
  const int group = (piece >= a.first[1]) + (piece >= a.first[2]), row = (piece - a.first[group]) * size + n;
  return row < a.rows[group] ? a.row0[group] + row : -1;
}

// One block a strip or tile, one thread a lane.
template <int Bits>
__global__ void prepare(const __grid_constant__ Args a) {
  constexpr bool Reading = Bits == 16;
  constexpr int Size = Reading ? Tile : Strip, Inputs = Reading ? Unit : Span;
  const int lane = threadIdx.x, piece = blockIdx.x, n = Reading ? lane_row(lane) : strip_row(lane), half = Reading ? 0 : (lane >> 3) & 1;
  const int row = row_at(a, piece, Size, n);
  const Row weight = {a.src + size_t(max(row, 0)) * a.k, row >= 0, a.bf16};
  float top = 0.f;
  if (!a.chosen)
    for (int i = 0; i < a.k; ++i) top = fmaxf(top, fabsf(weight(i)));
  // The row's power of two. With factors: the largest factor lies in the byte's top binade, and is no more than what the byte can say there.
  constexpr int Top = (1 << (Bits - 1)) - 1;  // 255 or 127
  constexpr double Most = Top + 0.499;        // of a factor; rounds to Top
  int e = 0;
  if (top > 0.f) {
    e = has_factors(Bits) ? ilogb(top / Most) : ilogbf(top) - (Bits == 16 ? 15 : Bits == 12 ? 0 : -8);
    if (has_factors(Bits) && ldexp(top / Most, -e) > 1.96875) ++e;
  }
  if (half == 0) a.scale[piece * Size + n] = a.chosen ? (row < 0 ? 0.f : a.its_power[row]) : top > 0.f ? ldexpf(1.f, e) : 0.f;
  uint32_t inexact = 0;
  for (int u = 0; u < a.k / Inputs; ++u) {
    // Where the unit goes: in the writing order the crew's member u % crew takes it as its (u / crew)th.
    const int warps = a.cut.strips * a.cut.crew, block = Reading ? 0 : piece / a.cut.strips, turn = Reading ? 0 : u / a.cut.crew;
    const int warp = Reading ? 0 : piece % a.cut.strips * a.cut.crew + u % a.cut.crew;
    const size_t place = Reading ? size_t(piece) * (a.k / Unit) + u : (size_t(block) * a.cut.turns + turn) * warps + warp;
    const int first = u * Inputs + half * Neighbours;
    uint32_t p[16] = {}, out[Bits];
    if constexpr (has_factors(Bits)) {
      uint32_t byte = 0;
      if (a.chosen) {
        if (row >= 0) byte = a.its_factor[size_t(row) * (a.k / Neighbours) + first / Neighbours];
        for (int i = 0; i < Neighbours; ++i) p[i / 2] |= uint32_t((row < 0 ? 0 : a.chosen[size_t(row) * a.k + first + i]) + Top + 1) << (16 * (i % 2));
      } else {
        float most = 0.f;
        for (int i = 0; i < Neighbours; ++i) most = fmaxf(most, fabsf(weight(first + i)));
        const double want = ldexp(most / Most, -e);
        if (want > 0x1p-7) {
          const int b = ilogb(want);
          byte = uint32_t(b + 7) * 32 + uint32_t(ceil((ldexp(want, -b) - 1.) * 32.));  // 32 thirty-seconds: the next binade, by itself
        }
        const double factor = ldexp(1. + (byte & 31) / 32., int(byte >> 5) - 7);
        for (int i = 0; i < Neighbours; ++i) {
          const double v = ldexp(double(weight(first + i)), -e), q = fmax(-double(Top), fmin(double(Top), rint(v / factor)));
          inexact += double(value(half_bits(float(q * factor)))) != v;
          p[i / 2] |= uint32_t(int(q) + Top + 1) << (16 * (i % 2));
        }
      }
      uint32_t* word = a.factors + ((size_t(block) * warps + warp) * factor_words(a.cut.turns) + turn / 4) * Lanes + lane;
      *word = (turn % 4 ? *word : 0u) | byte << (8 * (turn % 4));
    } else {
      for (int i = 0; i < Neighbours; ++i) {
        const float v = ldexpf(weight(first + i), -e);
        const uint32_t bits = Reading ? half_bits(v) : short_bits(v);
        inexact += value(bits) != v;
        p[i / 2] |= bits << (16 * (i % 2));
      }
    }
    if constexpr (Bits == 16) {
      for (int i = 0; i < 16; ++i) out[i] = p[i];
    } else if constexpr (Bits == 12) {
      for (int i = 0; i < 4; ++i) close12(p, 4 * i, out[3 * i], out[3 * i + 1], out[3 * i + 2]);
    } else if constexpr (Bits == 11) {
      close11(p, out);
    } else if constexpr (Bits == 9) {
      close9(p, out);
    } else {
      close8(p, out);
    }
    put<Bits>(out, a.code + place * Bits * 128, lane);
  }
  if (inexact && a.inexact) atomicAdd(a.inexact, inexact);
}

int write(Args g, const InkDenseShape& shape, void* matrix, cudaStream_t stream) {
  if (!matrix || reinterpret_cast<uintptr_t>(matrix) % 16 || inkling2_dense_bytes(&shape) < 0) return cudaErrorInvalidValue;
  const int bits = shape.bits, size = bits == 16 ? Tile : Strip;
  int count = 0;
  for (int n = 0, row = 0; n < 3; row += shape.rows[n], ++n) {
    g.first[n] = count, g.row0[n] = row, g.rows[n] = shape.rows[n];
    count += (shape.rows[n] + size - 1) / size;
  }
  g.k = shape.k, g.code = static_cast<char*>(matrix);
  if (bits == 16) {
    g.scale = reinterpret_cast<float*>(g.code + reading_codes(count, g.k));
  } else {
    g.cut = cut(g.k, count);
    g.factors = reinterpret_cast<uint32_t*>(g.code + codes(g.cut, bits));
    g.scale = reinterpret_cast<float*>(g.code + codes(g.cut, bits) + factors(g.cut, bits));
  }
  switch (bits) {
    case 16: prepare<16><<<count, Lanes, 0, stream>>>(g); break;
    case 12: prepare<12><<<count, Lanes, 0, stream>>>(g); break;
    case 11: prepare<11><<<count, Lanes, 0, stream>>>(g); break;
    case 9: prepare<9><<<count, Lanes, 0, stream>>>(g); break;
    default: prepare<8><<<count, Lanes, 0, stream>>>(g);
  }
  return cudaGetLastError();
}
}  // namespace

extern "C" int inkling2_dense_prepare(const InkDensePrepare* a, cudaStream_t stream) {
  if (!a || !a->src || reinterpret_cast<uintptr_t>(a->src) % 2) return cudaErrorInvalidValue;
  Args g{};
  g.src = static_cast<const uint16_t*>(a->src), g.inexact = a->inexact, g.bf16 = a->bf16 != 0;
  return write(g, a->shape, a->matrix, stream);
}

extern "C" int inkling2_dense_take(const InkDenseTake* a, cudaStream_t stream) {
  if (!a || !a->code || !a->factor || !a->power || !has_factors(a->shape.bits)) return cudaErrorInvalidValue;
  Args g{};
  g.chosen = a->code, g.its_factor = a->factor, g.its_power = a->power;
  return write(g, a->shape, a->matrix, stream);
}
