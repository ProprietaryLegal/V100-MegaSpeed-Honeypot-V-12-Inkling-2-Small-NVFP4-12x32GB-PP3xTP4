// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// The experts' two multiplies for a chunk of reading: up with the activation at its end, down with the route's weight at its end.
// Grown out of formats/kernels/v41tiles/panels.cu (grouped SM70 MoE in vLLM, derived from dnv2003/v100-skinny, MIT, see LICENSE.v100-skinny).
// What is different: a warp owns NT tiles of 32 columns and RB panels of 8 rows, so that a fragment of x read from shared memory serves NT
// multiplies and a decoded weight RB of them; the sums take turns, so that no multiply waits for the one before it.
//
// A turn of the loop takes 64 inputs. An instruction that is not a product stands in a product's way (one is issued a clock, and a tensor step takes two), so there are as
// few as there can be beside them:
//   the codes come 16 bytes a load, the scales 4, all addresses of a turn are one pointer and a number known to the compiler;
//   a tile of one to six panels of 8 rows has a program of its own, so that no empty panel is multiplied;
//   the rows wait in shared memory 64 inputs at a time: one meeting of the warps a turn.
// Every sum gets its products in the order of the inputs.
#pragma once
#include <cuda_runtime.h>

#include "fp4.cuh"
#include "launch.h"

#ifndef DEEP
#define DEEP 2  // tiles of so many panels of eight rows, and lower ones, ask for their weights two half slabs ahead
#endif

namespace ink::read {
namespace {
struct Side {
  const Slab* slab;  // of expert 0's first tile
  const float* gs;
  const uint4* in;
  half* out;
  const int32_t* route;
  const Tile* tile;
  const int32_t* tiles;
  const float* weight;
};

__device__ __forceinline__ float over(float v) {
  float r;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(v));
  return r;
}
// 4 tanh(g / 4) sigmoid(g) 25 tanh(u / 25), with z = exp(-g / 2) and y = exp(-u / 12.5):
// tanh(g / 4) = (1 - z) / (1 + z), sigmoid(g) = 1 / (1 + z^2), tanh(u / 25) = (1 - y) / (1 + y). The floors keep the product under FP32's top.
__device__ __forceinline__ float inner(float g, float u) {
  const float z = __expf(-0.5f * fmaxf(g, -40.f)), y = __expf(-0.08f * fmaxf(u, -500.f));
  return 100.f * (1.f - z) * (1.f - y) * over((1.f + z) * (1.f + z * z) * (1.f + y));
}

// The sums of one tile: K inputs, rows t.first .. of the routes, columns n0 .. n0 + 32 NT - 1 of each warp.
template <bool Down, int RB, int NT>
__device__ __forceinline__ void finish(const Side& p, const Tile& t, float (&c)[RB][NT][8], int n0) {
  constexpr int N = Down ? Hidden : 2 * Half;
  const int l = threadIdx.x & 31;
  const float gs = p.gs[t.expert] * Unscale;
#pragma unroll
  for (int m = 0; m < RB; m++)
#pragma unroll
    for (int n = 0; n < NT; n++) {
      const float(&d)[8] = c[m][n];
      if constexpr (Down) {  // lanes l and l ^ 2 hold every other pair of two rows; each takes one row
#pragma unroll
        for (int i = 0; i < 4; i += 2) {
          const int row = 8 * m + (l & 1) + i + (l >> 4) * 4;
          const int route = p.route[t.first + min(row, t.rows - 1)];
#if BREAK == 6  // a route takes the weight of its row's first
          const float f = gs * p.weight[route / Picks * Picks];
#else
          const float f = gs * p.weight[route];
#endif
          const unsigned lo = bits(__floats2half2_rn(d[i] * f, d[i + 1] * f)), hi = bits(__floats2half2_rn(d[i + 4] * f, d[i + 5] * f));
          const unsigned peer = __shfl_xor_sync(~0u, (l & 2) ? lo : hi, 2);
          if (row < t.rows) *reinterpret_cast<uint2*>(p.out + int64_t{route} * N + (n0 + n) * 32 + ((l & 14) >> 1) * 4) = (l & 2) ? make_uint2(peer, hi) : make_uint2(lo, peer);
        }
      } else {  // columns 2i and 2i + 1 are gate and up of inner value i
        const half2 r0 = __floats2half2_rn(inner(d[0] * gs, d[1] * gs), inner(d[4] * gs, d[5] * gs));
        const half2 r2 = __floats2half2_rn(inner(d[2] * gs, d[3] * gs), inner(d[6] * gs, d[7] * gs));
        const unsigned mine = bits((l & 2) ? r2 : r0), peer = __shfl_xor_sync(~0u, bits((l & 2) ? r0 : r2), 2);
        const unsigned a = (l & 2) ? peer : mine, b = (l & 2) ? mine : peer;
        const int row = 8 * m + (l & 3) + (l >> 4) * 4;
#if BREAK == 7  // the last row of a tile left out
        if (row < t.rows - 1)
#else
        if (row < t.rows)
#endif
          *reinterpret_cast<uint2*>(p.out + int64_t{t.first + row} * Half + (n0 + n) * 16 + (l & 12)) = make_uint2(__byte_perm(a, b, 0x5410), __byte_perm(a, b, 0x7632));
      }
    }
}

constexpr int Inputs = 64, Pads = Inputs / 8;  // of a slab; pads of 16 bytes a row, and one more so that eight rows meet eight banks
using Stage = uint4[2][Tall][Pads + 1];

// Byte g of a word of kept scales, widened as widen() does.
template <int G>
__device__ __forceinline__ unsigned scale_of(unsigned four) {
  return __byte_perm(four, 0u, 0x4040u | G * 0x101u) << 7;
}

template <bool Down, int RB, int NT, int WN>
__device__ __forceinline__ void multiply(const Side& p, const Tile& t, int part, Stage& sm) {
  constexpr int K = Down ? Half : Hidden, Slabs = K / Inputs, Threads = 32 * WN, Pieces = 8 * RB * Pads, P = (Pieces + Threads - 1) / Threads;
#if BREAK == 4  // every group takes its slab's first scale
  constexpr int First = 0, Second = 0, Third = 0;
#else
  constexpr int First = 1, Second = 2, Third = 3;
#endif
  constexpr int Ahead = RB <= DEEP ? 2 : 1;  // half slabs of codes on their way: a small tile is through with one before the next can come
  const int tid = threadIdx.x, l = tid & 31, w = tid >> 5, n0 = (part * WN + w) * NT, r = (l & 3) + (l >> 4) * 4;
  const Slab* sl = p.slab + int64_t{t.expert} * ExpertSlabs + n0 * Slabs;
  const uint4* xp[P];
#pragma unroll
  for (int j = 0; j < P; j++) {
    const int piece = tid + j * Threads, row = t.first + min(piece / Pads, t.rows - 1);
    xp[j] = p.in + int64_t{Down ? row : p.route[row] / Picks} * (K / 8) + piece % Pads;
  }
  uint4 q[Ahead][NT], a0[P];
  unsigned sc[NT];
  auto codes = [&](int to, int half) {
#pragma unroll
    for (int n = 0; n < NT; n++) q[to][n] = __ldg(reinterpret_cast<const uint4*>(sl[n * Slabs].code[half][l]));
  };
  auto rows = [&] {
#pragma unroll
    for (int j = 0; j < P; j++)
      if (tid + j * Threads < Pieces) a0[j] = __ldg(xp[j]);
  };
  auto scales = [&] {
#pragma unroll
    for (int n = 0; n < NT; n++) sc[n] = __ldg(reinterpret_cast<const unsigned*>(sl[n * Slabs].scale[l]));
  };
  float c[RB][NT][8] = {};
  auto eight = [&](const uint4 (&row)[8 * RB][Pads + 1], int pad, const unsigned (&b)[NT][4]) {  // eight inputs, all panels, all columns
#pragma unroll
    for (int m = 0; m < RB; m += 2) {
      constexpr int Two = 2;
      const int many = min(Two, RB - m);
      uint4 a[Two];
#pragma unroll
      for (int k = 0; k < many; k++) a[k] = row[8 * (m + k) + r][pad];
#pragma unroll
      for (int k = 0; k < many; k++)
#pragma unroll
        for (int n = 0; n < NT; n++) INK_MMA(c[m + k][n], a[k].x, a[k].y, b[n][0], b[n][1]);
#pragma unroll
      for (int k = 0; k < many; k++)
#pragma unroll
        for (int n = 0; n < NT; n++) INK_MMA(c[m + k][n], a[k].z, a[k].w, b[n][2], b[n][3]);
    }
  };
  rows(), scales(), codes(0, 0);
  if (Ahead == 2) codes(Ahead - 1, 1);
#pragma unroll 1
  for (int s = 0; s < Slabs; s++) {
    uint4(&stage)[Tall][Pads + 1] = sm[s & 1];
#pragma unroll
    for (int j = 0; j < P; j++) {
      const int piece = tid + j * Threads;
      if (piece < Pieces) stage[piece / Pads][piece % Pads] = a0[j];
    }
    const uint4(&row)[8 * RB][Pads + 1] = reinterpret_cast<const uint4(&)[8 * RB][Pads + 1]>(stage);
    __syncthreads();
    unsigned now[NT];
    uint4 v[2][NT];
#pragma unroll
    for (int n = 0; n < NT; n++) now[n] = sc[n], v[0][n] = q[0][n];
    if (Ahead == 1) codes(0, 1);
#pragma unroll
    for (int n = 0; n < NT; n++) v[1][n] = q[Ahead - 1][n];
    // What comes next is asked for here. The last turn asks for its own slab once more (it lies in the L2 cache) and does not look at it: a read under a condition
    // would keep the old registers alive and cost a copy of each.
    if (s + 1 < Slabs) {
      sl++;
#pragma unroll
      for (int j = 0; j < P; j++) xp[j] += Pads;
    }
    rows(), scales();
    if (Ahead == 2) codes(0, 0);
#pragma unroll
    for (int half = 0; half < 2; half++) {
      if (half) codes(Ahead - 1, Ahead - 1);
      unsigned b[NT][4], f[NT];
#pragma unroll
      for (int n = 0; n < NT; n++) f[n] = half ? scale_of<Second>(now[n]) : scale_of<0>(now[n]);
#pragma unroll
      for (int n = 0; n < NT; n++) codes8(v[half][n].x, f[n], b[n]);
      eight(row, 4 * half, b);
#pragma unroll
      for (int n = 0; n < NT; n++) codes8(v[half][n].y, f[n], b[n]);
      eight(row, 4 * half + 1, b);
#pragma unroll
      for (int n = 0; n < NT; n++) f[n] = half ? scale_of<Third>(now[n]) : scale_of<First>(now[n]);
#pragma unroll
      for (int n = 0; n < NT; n++) codes8(v[half][n].z, f[n], b[n]);
      eight(row, 4 * half + 2, b);
#pragma unroll
      for (int n = 0; n < NT; n++) codes8(v[half][n].w, f[n], b[n]);
      eight(row, 4 * half + 3, b);
    }
  }
  finish<Down>(p, t, c, n0);
}

// Columns 32 NT WN part .. of one tile of rows, by the program for its height.
template <bool Down, int NT, int WN>
__device__ __forceinline__ void tile(const Side& p, const Tile& t, int part, Stage& sm) {
  static_assert(Tall == 48);
  switch ((t.rows + 7) / 8) {
    case 1: multiply<Down, 1, NT, WN>(p, t, part, sm); break;
    case 2: multiply<Down, 2, NT, WN>(p, t, part, sm); break;
    case 3: multiply<Down, 3, NT, WN>(p, t, part, sm); break;
    case 4: multiply<Down, 4, NT, WN>(p, t, part, sm); break;
    case 5: multiply<Down, 5, NT, WN>(p, t, part, sm); break;
    default: multiply<Down, 6, NT, WN>(p, t, part, sm); break;
  }
}

inline Side side(const ReadExperts& a, const Work& w, bool down) {
  return {reinterpret_cast<const Slab*>(a.experts) + (down ? UpTiles * UpSlabs : 0), down ? a.down_gs : a.up_gs,
          reinterpret_cast<const uint4*>(down ? static_cast<const void*>(w.act) : a.x), down ? w.term : w.act, w.route, w.tile, w.tiles, a.weight};
}
}  // namespace
}  // namespace ink::read
