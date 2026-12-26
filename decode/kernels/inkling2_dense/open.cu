// SPDX-License-Identifier: Apache-2.0
// A matrix in the writing order (12, 11, 9 or 8 bits) becomes the same matrix in the reading order (16 bits). For a chunk of reading: its multiplies go through a matrix
// many times, so the opening pays once a chunk; one buffer a card serves all layers in turn (DESIGN.md 3.1). The numbers are lifted by a power of two, exactly, taken back
// in the rows' factors, so that none of them is subnormal in FP16.
#include <cuda_runtime.h>

#include <cstddef>

#include "inkling2_abi.h"
#include "inkling2_dense.h"
#include "tile.cuh"

namespace {
using namespace ink_dense;

struct Args {
  const char* code;
  const uint32_t* factors;
  const float* scale;
  const ink::Round* round;
  uint4* to;        // [tiles][k / 32][4][32]
  float* to_scale;  // [tiles][32]
  int first[3], tile0[3], strips[3];  // of each group
  int units;                          // of a tile
  Cut cut;
};

// Block shape (32 lanes, crew, strips), as the multiply.
template <int Bits>
__global__ void opened(const __grid_constant__ Args a) {
  if (a.round && a.round->live <= 0) return;
  const int lane = threadIdx.x, member = threadIdx.y, own = threadIdx.z, block = blockIdx.x, strip = block * a.cut.strips + own;
  if (strip >= a.cut.total) return;
  constexpr uint32_t Lift = twice(has_factors(Bits) ? 0x3c00 : 0x7400);  // 1 or 2^14: 12 bits hold numbers from 2^-21 up to 2
  const int group = (strip >= a.first[1]) + (strip >= a.first[2]), n = strip - a.first[group], tile = a.tile0[group] + n / 2;
  const int warp = own * a.cut.crew + member, warps = a.cut.strips * a.cut.crew, half = (lane >> 3) & 1;
  const int to_lane = (lane & 23) | (n & 1) << 3;                   // the strip is the upper or the lower half of a tile
  const bool lonely = n + 1 == a.strips[group] && !(n & 1);         // no strip fills the tile's other half: zeros
  const char* w = a.code + (size_t(block) * a.cut.turns * warps + warp) * Bits * 128;
  const uint32_t* f = a.factors + (size_t(block) * warps + warp) * factor_words(a.cut.turns) * Lanes + lane;
  uint32_t factor = 0;
#pragma unroll 1
  for (int i = 0; i < a.cut.turns; ++i, w += warps * Bits * 128) {
    uint32_t c[Bits], p[16];
#pragma unroll
    for (int j = 0; j < 4; ++j) take<Bits>(c, w, lane, j, true);
    if constexpr (has_factors(Bits)) factor = i & 3 ? factor >> 8 : __ldg(f + Lanes * (i >> 2));
    open<Bits>(c, factor & 0xff, p);
    uint4* to = a.to + (size_t(tile) * a.units + 2 * (i * a.cut.crew + member) + half) * 128;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      uint32_t q[4];
#pragma unroll
      for (int h = 0; h < 4; ++h) q[h] = as_bits(__hmul2(as_half2(p[4 * j + h]), as_half2(Lift)));
      to[32 * j + to_lane] = make_uint4(q[0], q[1], q[2], q[3]);
      if (lonely) to[32 * j + (to_lane ^ 8)] = uint4{};
    }
  }
  if (member == 0 && lane < Strip) {
    float* s = a.to_scale + tile * Tile + lane;
    s[(n & 1) * Strip] = a.scale[strip * Strip + lane] * (has_factors(Bits) ? 1.f : 0x1p-14f);
    if (lonely) s[Strip] = 0.f;
  }
}
}  // namespace

extern "C" int inkling2_dense_open(const InkDenseOpen* a, cudaStream_t stream) {
  if (!a || a->shape.bits == 16 || inkling2_dense_bytes(&a->shape) < 0) return cudaErrorInvalidValue;
  if (!a->matrix || !a->opened || (reinterpret_cast<uintptr_t>(a->matrix) | reinterpret_cast<uintptr_t>(a->opened) | reinterpret_cast<uintptr_t>(a->round)) % 16) return cudaErrorInvalidValue;
  const int k = a->shape.k, bits = a->shape.bits, tiles = pieces(a->shape.rows, Tile);
  Args g{};
  int strip = 0, tile = 0;
  for (int n = 0; n < 3; ++n) {
    g.first[n] = strip, g.tile0[n] = tile, g.strips[n] = (a->shape.rows[n] + Strip - 1) / Strip;
    strip += g.strips[n], tile += (a->shape.rows[n] + Tile - 1) / Tile;
  }
  g.cut = cut(k, strip);
  g.code = static_cast<const char*>(a->matrix);
  g.factors = reinterpret_cast<const uint32_t*>(g.code + codes(g.cut, bits));
  g.scale = reinterpret_cast<const float*>(g.code + codes(g.cut, bits) + factors(g.cut, bits));
  g.round = static_cast<const ink::Round*>(a->round);
  g.to = static_cast<uint4*>(a->opened);
  g.to_scale = reinterpret_cast<float*>(static_cast<char*>(a->opened) + reading_codes(tiles, k));
  g.units = k / Unit;
  const dim3 grid(g.cut.blocks), block(Lanes, g.cut.crew, g.cut.strips);
  switch (bits) {
    case 12: opened<12><<<grid, block, 0, stream>>>(g); break;
    case 11: opened<11><<<grid, block, 0, stream>>>(g); break;
    case 9: opened<9><<<grid, block, 0, stream>>>(g); break;
    default: opened<8><<<grid, block, 0, stream>>>(g);
  }
  return cudaGetLastError();
}
