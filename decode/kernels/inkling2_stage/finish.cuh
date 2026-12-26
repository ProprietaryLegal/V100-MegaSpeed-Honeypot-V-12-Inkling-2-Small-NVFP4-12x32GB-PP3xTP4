// SPDX-License-Identifier: Apache-2.0
// The end of a strip or tile: the last reader of a team adds the readers' shares, always in their order, and passes the result on.
#pragma once
#include "../inkling2_experts/fp4.cuh"
#include "common.cuh"

namespace {
struct Team {  // readers that share a strip or tile
  int first, size, place;  // which of a unit's readers; where they leave their shares
};
// The sum of one packet of each of a tile's sixteen shares, always in the readers' order. Eight are asked for at a time: one by one it took 1,800 ticks, four at a time 1,250.
__device__ __forceinline__ float4 shares(const Shared& s, const Team& team, int half, int of) {
  constexpr int AtOnce = 8;
  float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll 1
  for (int m = 0; m < Readers; m += AtOnce) {
    float4 one[AtOnce];
#pragma unroll
    for (int i = 0; i < AtOnce; ++i) one[i] = *reinterpret_cast<const float4*>(&s.sum[team.place][team.first + m + i][half][of]);
#pragma unroll
    for (int i = 0; i < AtOnce; ++i)
      if (!(BREAK == 2 && m + i == Readers - 1)) v.x += one[i].x, v.y += one[i].y, v.z += one[i].z, v.w += one[i].w;
  }
  return v;
}
// The sum of n numbers that lanes have in pairs, neighbours first: always the same order.
template <int N>
__device__ __forceinline__ float2 sum_of(float2 (&v)[N]) {
#pragma unroll
  for (int step = 1; step < N; step *= 2)
#pragma unroll
    for (int i = 0; i + step < N; i += 2 * step) v[i].x += v[i + step].x, v[i].y += v[i + step].y;
  return v[0];
}

// The first packet of a strip of the wide matrix in a row of its products: columns as ink::AtQ .. ink::AtVDyn have them. Behind the sink's strip come K's and V's, sixteen each, and in a global layer
// one more each, with the taps that the row gives itself.
__host__ __device__ constexpr int wide_at(int strip, bool of_global) {
  return strip * 2 + (strip < global::Main ? 0 : strip < global::Main + Side / 16 + of_global ? ink::AtK / 8 - global::Main * 2 : ink::AtV / 8 - (global::Main + Side / 16 + of_global) * 2);
}
static_assert(wide_at(205, true) * 8 == ink::AtK && wide_at(221, true) * 8 == ink::AtKDyn && wide_at(222, true) * 8 == ink::AtV && wide_at(238, true) * 8 == ink::AtVDyn && wide_at(221, false) * 8 == ink::AtV);

// Sixteen outputs of a dense strip for all rows, each times its factor. A lane has two neighbouring ones of a row: it asks for them in all shares of the team at once, adds and sends them as one word. What hangs
// on each other is one trip to shared memory: a trip takes 130 to 230 ticks while the readers' pieces come in, and with four of them, two exchanges of packets among them, the same took 1,700 to 2,900.
// kind 0: a strip of the wide matrix, into the set; 1: of the out matrix, to all four cards; 2: a third of the scores of sixteen experts, into the set in FP32.
__device__ __forceinline__ void finish_dense(const Run& run, const Half& a, Shared& s, const Go& g, const Team& team, int kind, int strip, int part) {
  const int lane = g.lane, row = lane >> 3, two = lane & 7;  // the outputs 2 * two and the next one
  ADDED(0);
  const float2* p = reinterpret_cast<const float2*>(s.sum[team.place][team.first]) + lane;  // a share: [row 4][output 16]
  constexpr int Share = sizeof(s.sum[0][0]) / sizeof(float2);
  const float2 factor = reinterpret_cast<const float2*>(s.factor[team.place][team.first >> 2])[two];
  const bool here = row < g.live && !now(s.lost);
  float2 v;
  if (team.size == Readers) {
    float2 one[Readers];
#pragma unroll
    for (int m = 0; m < Readers; ++m) one[m] = p[m * Share];
    if (BREAK == 2) one[Readers - 1] = make_float2(0.f, 0.f);
    v = sum_of(one);
  } else {
    float2 one[4];
#pragma unroll
    for (int m = 0; m < 4; ++m) one[m] = p[m * Share];
    if (BREAK == 2) one[3] = make_float2(0.f, 0.f);
    v = sum_of(one);
  }
  ADDED(1);
  float x = v.x * factor.x, y = v.y * factor.y;
  if (!here) return;
  Set& set = run.room->set[g.turn];
  if (kind == 2) {
    ADDED(2);
    send(reinterpret_cast<float2*>(set.experts.part[row][part] + strip * 16) + two, bounded(x), bounded(y));  // an empty word reads 3.4e38
    return;
  }
  if (kind == 1) {
    const uint32_t word = full(x, y);
    ADDED(2);
#pragma unroll
    for (int k = 0; k < Cards; ++k) volta::post(reinterpret_cast<uint32_t*>(a.out[k]) + row * Pairs + strip * 8 + two, word);
    return;
  }
  const int at = (row * WidePackets + wide_at(strip, a.attends == 3)) * 4 + two;
  if (a.wide_copy) reinterpret_cast<uint32_t*>(a.wide_copy)[at] = full(x, y);  // the launch behind a global layer's looks for them there, the gate's as they are
  if (a.attends == 1) {
    if (strip >= ink::AtGate / 16 && strip < ink::AtR / 16 && BREAK != 8) x = logistic(x), y = logistic(y);
    const uint32_t word = full(x, y);
    ADDED(2);
    volta::post(reinterpret_cast<uint32_t*>(set.attention.wide[0]) + at, word);
  }
}

__device__ __forceinline__ float softcap(float v, float cap, float inverse) {  // cap * tanh(v / cap); tanh x = 1 - 2 / (1 + e^2x), exact to 1e-7 of cap, which is far below what FP16 keeps
  return cap * (1.f - 2.f * volta::one_over(1.f + volta::two_to(2.f * Log2e * inverse * v)));
}
__device__ __forceinline__ float activation(float gate, float up) { return softcap(gate, 4.f, 0.25f) * logistic(gate) * softcap(up, 25.f, 0.04f); }

// Sixteen gates and sixteen ups of one expert for all rows become sixteen activations a route. A lane has two neighbouring ones of a row.
__device__ __forceinline__ void finish_up(const Run& run, Shared& s, const Go& g, const Team& team, int d, int tile) {
  const int lane = g.lane, of = lane & 15, half = lane >> 4, row = lane & 3;
  ADDED(0);
  const float4 v = shares(s, team, half, of);  // the gates of both, then the ups
  ADDED(1);
  UNTIL(now(s.gs_there) == g.h + 1);
  const float gs = s.experts.up_gs[d], ds = s.experts.down_gs[d];
  const uint32_t mask = s.experts.mask[d];
  const float one = activation(v.x * gs, v.z * gs) * ds, other = activation(v.y * gs, v.w * gs) * ds;
  const int route = WITHIN(s.experts.first[d] + __popc(mask & ((1u << row) - 1u)), MostRoutes);
  const float weight = s.experts.weight[route];
  ADDED(2);
  if (mask >> row & 1) volta::post(reinterpret_cast<uint32_t*>(run.room->set[g.turn].experts.act[route]) + tile * 8 + (of >> 2) * 2 + half, full(one * weight, other * weight));
}

// Thirty-two channels of the layer's output for all rows, to all four cards: a lane has four neighbouring ones of a row.
__device__ __forceinline__ void finish_down(const Run& run, const Half& a, Shared& s, const Go& g, const Team& team, int tile) {
  const int lane = g.lane, half = lane >> 4, row = lane & 3, at = tile * 16 + (lane >> 2 & 3) * 4 + half * 2;  // in pairs of channels
  ADDED(0);
  const float4 v = shares(s, team, half, lane & 15);
  ADDED(1);
  constexpr float Back = 1.f / (1 << (Shift - WeightShift));
  const uint32_t lower = full(v.x * Back, v.z * Back), upper = full(v.y * Back, v.w * Back);
  ADDED(2);
  if (now(s.lost) || row >= g.live) return;
#pragma unroll
  for (int k = 0; k < Cards; ++k) {
    uint32_t* to = reinterpret_cast<uint32_t*>(a.out[k]) + row * Pairs + at;
    volta::post(to, lower), volta::post(to + 1, upper);
  }
}
}  // namespace
