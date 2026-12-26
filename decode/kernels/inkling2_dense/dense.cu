// SPDX-License-Identifier: Apache-2.0
// y[8][rows] = x[8][k] * W[rows][k]^T on sm_70, W in 12, 11, 9 or 8 bits, as fast as the card reads W. tile.cuh says how W lies, README.md what was measured.
//
// A block owns whole strips of 16 rows of W: no sum crosses a block, and all blocks have the same to do. A warp of a strip's crew takes every crew-th unit; the crew's
// partial sums are added in the order of its members: the same bits every time. Only live rows leave the block; a round with none ends after its first unit.
#include <cuda_runtime.h>

#include <cstddef>

#include "inkling2_abi.h"
#include "inkling2_dense.h"
#include "tile.cuh"

#ifndef BREAK  // 1 to 13: builds that must fail the test
#define BREAK 0
#endif

#if __CUDA_ARCH__ == 860  // left alone, the compiler takes 96 registers for an RTX 3090, too many for a block of 24 warps; for a V100 it needs 64 to 75, and 30 instructions more with the bound
#define BOUND __launch_bounds__(MostWarps * Lanes)
#else
#define BOUND
#endif

namespace {
using namespace ink_dense;
static_assert(Rows == ink::Rows && Empty == ink::Empty);

struct Args {
  const char* code;
  const uint32_t* factors;
  const float* scale;
  const ink::Round* round;  // null: eight live rows
  const uint4* x[3];
  uint4* y;
  uint4* mail[3];     // InkMail: this card's place in the other three cards
  int first[2];       // the first strip of the second and of the third group
  int column[3];      // a group's first column less 16 times its first strip
  int strips, crew, turns, total;
  int block_bytes, turn_bytes, factor_step;  // factor_step: words of the factors of a block
  int packets;        // of 8 inputs in a row of x
  int ld;
  int to;
};

__device__ __forceinline__ void send(uint4* to, uint4 v) {
  asm volatile("st.volatile.global.v4.b32 [%0], {%1,%2,%3,%4};" : : "l"(to), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
__device__ __forceinline__ uint32_t halves(float a, float b) { return as_bits(__floats2half2_rn(a, b)); }

// Block shape (32 lanes, crew, strips).
template <int Bits, bool Passing>
__global__ void BOUND dense(const __grid_constant__ Args a) {
  const int lane = threadIdx.x, member = threadIdx.y, own = threadIdx.z, strip = blockIdx.x * a.strips + own;
  if (strip >= a.total) return;
  const int from = BREAK == 10 && blockIdx.x == gridDim.x - 1 ? 0 : blockIdx.x, warp = own * a.crew + member, row = (lane & 3) + (lane >> 4) * 4;
  const int group = (strip >= a.first[0]) + (strip >= a.first[1]);
  const char* w = a.code + int64_t(from) * a.block_bytes + warp * (Bits * 128);
  const uint4* x = a.x[BREAK == 5 ? 0 : group] + (row * a.packets + member * (Span / 8) + (lane & 8) / 2);
  uint32_t c[Bits], factor = 0;
  uint4 v[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) v[j] = __ldg(x + j), take<Bits, Passing>(c, w, lane, j, true);
  const uint32_t* f = nullptr;
  if constexpr (has_factors(Bits)) {
    f = a.factors + int64_t(from) * a.factor_step + warp * factor_words(a.turns) * Lanes + lane;
    factor = fetch<Passing>(f);
  }
  float scale = 0.f;
  if (member == 0 && lane < Strip) scale = __ldg(a.scale + strip * Strip + lane);
  const int live = a.round ? __ldg(&a.round->live) : Rows;  // first looked at when the first unit is done: the weights do not wait for it, and a dead round ends there
  float sum[8] = {};
#pragma unroll 1
  for (int left = a.turns - 1 - (BREAK == 3), used = 0;; --left) {
    const bool more = left > 0 && live > 0, more_x = more && row < live;  // conditions on single loads, not a branch around them: with a branch the compiler writes the loop twice
    w += a.turn_bytes, x += a.crew * (Span / 8);
    uint32_t p[16];
    open<Bits>(c, factor & 0xff, p);
#if BREAK == 8
    p[7] = (p[7] << 16) | (p[7] >> 16);
#endif
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      INK_MMA(sum, v[j].x, v[j].y, p[4 * j], p[4 * j + 1]);
      INK_MMA(sum, v[j].z, v[j].w, p[4 * j + 2], p[4 * j + 3]);
      if (more_x) v[j] = __ldg(x + j);
      take<Bits, Passing>(c, w, lane, j, more);
    }
    if constexpr (has_factors(Bits)) {
      factor >>= BREAK == 12 ? 0 : 8;
      if (more && (++used & 3) == 0) factor = fetch<Passing>(f += Lanes);
    }
    if (!more) break;
  }
  // The two halves of the inputs lie eight lanes apart; then the crew's sums meet in shared memory.
#pragma unroll
  for (int j = 0; j < 8; ++j) sum[j] += BREAK == 13 ? 0.f : __shfl_xor_sync(~0u, sum[j], 8);
  __shared__ float part[MostWarps][Rows][Strip], scales[MostStrips][Strip];
  const int sum_row = (lane & 1) + (lane >> 4) * 4, column = ((lane >> 2) & 1) * 8 + (lane & 2);
  if (!(lane & 8)) {
#pragma unroll
    for (int j = 0; j < 4; ++j) *reinterpret_cast<float2*>(&part[warp][sum_row + (j & 1) * 2][column + (j >> 1) * 4]) = make_float2(sum[2 * j], sum[2 * j + 1]);
  }
  if (member == 0 && lane < Strip) scales[own][lane] = BREAK == 4 && lane == 5 ? 1.f : scale;
  __syncthreads();
  // The first of each crew ends its strip: a lane has eight neighbouring columns of a row, 16 bytes of FP16.
  const int y_row = lane >> 1, from_row = BREAK == 2 ? min(y_row, live - 2) : y_row, eight = (lane & 1) * 8;
  if (member > 0 || y_row >= (BREAK == 11 ? Rows : live)) return;
  float4 lo{}, hi{};
#pragma unroll 1
  for (int m = 0; m < a.crew; ++m) {
    const float4 l = *reinterpret_cast<const float4*>(&part[warp + m][from_row][eight]), h = *reinterpret_cast<const float4*>(&part[warp + m][from_row][eight + 4]);
    lo.x += l.x, lo.y += l.y, lo.z += l.z, lo.w += l.w;
    hi.x += h.x, hi.y += h.y, hi.z += h.z, hi.w += h.w;
  }
  const float4 sl = *reinterpret_cast<const float4*>(&scales[own][eight]), sh = *reinterpret_cast<const float4*>(&scales[own][eight + 4]);
  lo.x *= sl.x, lo.y *= sl.y, lo.z *= sl.z, lo.w *= sl.w;
  hi.x *= sh.x, hi.y *= sh.y, hi.z *= sh.z, hi.w *= sh.w;
  if (BREAK == 1) lo = hi = float4{};
  const int at = (y_row * a.ld + a.column[group] + strip * Strip + (BREAK == 9 ? (eight + 8) % Strip : eight)) / 8;
  if (a.to == InkFp32) {
    reinterpret_cast<float4*>(a.y)[2 * at] = lo;
    reinterpret_cast<float4*>(a.y)[2 * at + 1] = hi;
    return;
  }
  uint4 out = make_uint4(halves(lo.x, lo.y), halves(lo.z, lo.w), halves(hi.x, hi.y), halves(hi.z, hi.w));
  if (a.to == InkMail) {
    out = make_uint4(escape(out.x), escape(out.y), escape(out.z), escape(out.w));
#pragma unroll
    for (int r = 0; r < 3 - (BREAK == 7); ++r) send(a.mail[r] + (BREAK == 6 && r == 1 ? at ^ 1 : at), out);
  }
  a.y[at] = out;
}

template <int Bits>
void launch(const Args& a, bool passing, dim3 grid, dim3 block, cudaStream_t stream) {
  if (passing) dense<Bits, true><<<grid, block, 0, stream>>>(a);
  else dense<Bits, false><<<grid, block, 0, stream>>>(a);
}

bool known(const InkDenseShape& s) {
  return s.k > 0 && s.k % 256 == 0 && (s.bits == 16 || s.bits == 12 || s.bits == 11 || s.bits == 9 || s.bits == 8) && s.rows[0] > 0 && s.rows[1] >= 0 && s.rows[2] >= 0;
}
bool even(const void* p) { return p && reinterpret_cast<uintptr_t>(p) % 16 == 0; }
}  // namespace

extern "C" int64_t inkling2_dense_bytes(const InkDenseShape* s) {
  if (!s || !known(*s)) return -1;
  if (s->bits == 16) {
    const int tiles = pieces(s->rows, Tile);
    return reading_codes(tiles, s->k) + int64_t(tiles) * Tile * 4;
  }
  const Cut c = cut(s->k, pieces(s->rows, Strip));
  return codes(c, s->bits) + factors(c, s->bits) + int64_t(c.total) * Strip * 4;
}

extern "C" int inkling2_dense(const InkDense* a, cudaStream_t stream) {
  if (!a || !known(a->shape) || a->shape.bits == 16 || !even(a->matrix) || !even(a->y) || a->ld <= 0 || a->ld % Tile || a->to < InkFp16 || a->to > InkMail || a->passing < 0 || a->passing > 1) return cudaErrorInvalidValue;
  if (reinterpret_cast<uintptr_t>(a->round) % alignof(ink::Round)) return cudaErrorInvalidValue;
  const int bits = a->shape.bits;
  const Cut c = cut(a->shape.k, pieces(a->shape.rows, Strip));
  Args g{};
  g.code = static_cast<const char*>(a->matrix);
  g.factors = reinterpret_cast<const uint32_t*>(g.code + codes(c, bits));
  g.scale = reinterpret_cast<const float*>(g.code + codes(c, bits) + factors(c, bits));
  g.round = static_cast<const ink::Round*>(a->round);
  g.y = static_cast<uint4*>(a->y);
  for (int n = 0, strip = 0; n < 3; ++n) {
    const int strips = (a->shape.rows[n] + Strip - 1) / Strip;
    if (n > 0) g.first[n - 1] = strip;
    if (strips) {
      if (!even(a->x[n]) || a->column[n] < 0 || a->column[n] % Tile || a->column[n] + strips * Strip > a->ld) return cudaErrorInvalidValue;
      g.x[n] = static_cast<const uint4*>(a->x[n]), g.column[n] = a->column[n] - strip * Strip;
    }
    strip += strips;
  }
  g.strips = c.strips, g.crew = c.crew, g.turns = c.turns, g.total = c.total;
  g.turn_bytes = c.warps() * bits * 128, g.block_bytes = g.turn_bytes * c.turns, g.factor_step = c.warps() * factor_words(c.turns) * Lanes;
  g.packets = a->shape.k / 8, g.ld = a->ld, g.to = a->to;
  if (a->to == InkMail) {
    if (a->card < 0 || a->card > 3) return cudaErrorInvalidValue;
    for (int r = 0, n = 0; r < 4; ++r) {
      if (r == a->card) continue;
      if (!even(a->box[r])) return cudaErrorInvalidValue;
      g.mail[n++] = static_cast<uint4*>(a->box[r]);
    }
  }
  const dim3 grid(c.blocks), block(Lanes, c.crew, c.strips);
  switch (bits) {
    case 12: launch<12>(g, a->passing, grid, block, stream); break;
    case 11: launch<11>(g, a->passing, grid, block, stream); break;
    case 9: launch<9>(g, a->passing, grid, block, stream); break;
    default: launch<8>(g, a->passing, grid, block, stream);
  }
  return cudaGetLastError();
}
