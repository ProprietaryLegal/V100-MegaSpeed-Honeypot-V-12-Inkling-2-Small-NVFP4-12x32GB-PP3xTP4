// SPDX-License-Identifier: Apache-2.0
// What the clerks of the experts' half do besides clerk.cuh: they pick each row's eight experts, write the table of who uses which, and carry the activations to the readers.
#pragma once
#include "../inkling2_experts/fp4.cuh"
#include "clerk.cuh"

namespace {
// The eight best of a row's 384 experts, by score plus bias, by one clerk. A lane has twelve: those whose number is lane + 32 i. It asks for the three parts of their scores in one question. A bar that at
// least eight reach leaves some twenty of them; those stand side by side, and each counts who is better. Of two with the same key the one in the lower lane counts as better.
//
// Every reader waits for this and the memory stands still meanwhile, and what runs once costs three to nine ticks an instruction, because it has to come to the unit first. So it is written short:
// what can be a loop is one, and nobody looks at the parts before they are used. It was 680 instructions, with the table 908 and 4.7 thousand ticks (2026-12-26T17:15Z).
constexpr int Mine = ink::Experts / 32;
static_assert(Few * 32 * (Mine / 2) <= MostRoutes / 4 * FourRoutes);  // the keys and scores of all rows lie where the activations come later
__device__ __forceinline__ void pick(const Run& run, const Half& a, Shared& s, const Go& g, int row) {
  using namespace volta;
  const int lane = g.lane;
  const float4 *from = reinterpret_cast<const float4*>(run.room->set[g.turn].experts.part[row][0]) + lane * (Mine / 4), *extra = reinterpret_cast<const float4*>(a.bias) + lane * (Mine / 4);
  float4 bias[Mine / 4];
#pragma unroll
  for (int j = 0; j < Mine / 4; ++j) bias[j] = __ldg(extra + j);
  float score[Mine], key[Mine], most;
  float4 one[Parts][Mine / 4];
#pragma unroll
  for (int i = 0; i < Parts * Mine / 4; ++i) one[i / (Mine / 4)][i % (Mine / 4)] = float4{};
  bool lacks = true;
  if (g.unit < RouterUnits) ASLEEP_UNTIL(now(s.routed) == g.h + 1);  // before that the question would only stand in the way of the unit's own readers
#pragma unroll 1
  while (true) {
    if (lacks)  // a lane that has all of its parts asks no more
#pragma unroll
      for (int p = 0; p < Parts; ++p)
#pragma unroll
        for (int j = 0; j < Mine / 4; ++j) one[p][j] = fresh(from + p * (ink::Experts / 4) + j);
    float all = 0.f;
    most = -INFINITY;
#pragma unroll
    for (int j = 0; j < Mine / 4; ++j) {
      const float4 x = one[0][j], y = one[1][j], z = BREAK == 5 ? float4{} : one[2][j];
      const float four[4] = {x.x + y.x + z.x, x.y + y.y + z.y, x.z + y.z + z.z, x.w + y.w + z.w}, more[4] = {bias[j].x, bias[j].y, bias[j].z, bias[j].w};
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const int i = 4 * j + k;
        all += four[k];  // an empty word is 3.4e38, all others stay below 1e30
        score[i] = one_over(1.f + two_to(-four[k] * Log2e)), key[i] = fmaxf(score[i] + more[k], -3.e38f);  // a row that is not a number must still name experts that exist
        most = fmaxf(most, key[i]);
      }
    }
    lacks = all >= Hole;
    if (all_have(lacks) || given_up(s, 0x300)) break;
  }
  MARK(5);
  // The best of each of eight groups of 48: at least eight reach the least of them.
  float bar = most;
#pragma unroll
  for (int apart = 1; apart < 4; apart <<= 1) bar = fmaxf(bar, swap(bar, apart));
#pragma unroll
  for (int apart = 4; apart < 32; apart <<= 1) bar = fminf(bar, swap(bar, apart));
  float4* held = reinterpret_cast<float4*>(s.experts.act) + (row * 32 + lane) * (Mine / 2);  // this lane's keys, then its scores: the activations come later
#pragma unroll
  for (int j = 0; j < Mine / 4; ++j) held[j] = make_float4(key[4 * j], key[4 * j + 1], key[4 * j + 2], key[4 * j + 3]), held[Mine / 4 + j] = make_float4(score[4 * j], score[4 * j + 1], score[4 * j + 2], score[4 * j + 3]);
  uint32_t mine;     // those of this lane that reach the bar, a bit each
  int place, count;  // how many the lanes before this one have, and all lanes
  float low = bar, high = 1e6f;
  bool alike = false;
#pragma unroll 1
  while (true) {
    mine = 0;
#pragma unroll
    for (int i = 0; i < Mine; ++i) mine |= uint32_t{key[i] >= bar} << i;
    if (alike) mine = 1;
    const int n = __popc(mine);
    place = count = 0;
#pragma unroll
    for (int b = 0; b < 4; ++b) {
      const uint32_t lanes = those_unlike(n >> b & 1, 0);
      place += __popc(lanes & ((1u << lane) - 1u)) << b, count += __popc(lanes) << b;
    }
    if (count >= Picks && count <= 32) break;
    // Too many for a warp, which is rare: a higher bar that eight still reach. If there is none, more than 32 have the same key, so it is no real row: a lane's first one each.
    if (count > 32) low = bar;
    else high = bar;
    bar = low + (high - low) * 0.5f;
    alike = !(bar > low && bar < high);
  }
  float* rival = s.experts.rival[row];
#pragma unroll 1
  for (; mine; mine &= mine - 1, ++place) {
    const int i = __ffs(mine) - 1;
    rival[place] = reinterpret_cast<const float*>(held)[i], s.experts.rival_score[row][place] = reinterpret_cast<const float*>(held)[Mine + i], s.experts.rival_id[row][place] = i * 32 + lane;
  }
  __syncwarp();
  const bool real = lane < count;
  const float own = real ? rival[lane] : -INFINITY;
  int better = 0;
#pragma unroll 1
  for (int r = 0; r < count; r += 8)
#pragma unroll
    for (int j = 0; j < 8; ++j) better += from_lane(own, r + j) > own;
  uint32_t chosen = those_unlike(real && better < Picks, 0);
  if (__popc(chosen) != Picks) {  // the eighth and the ninth have the same key
#pragma unroll 1
    for (int r = 0; r < 32; ++r) better += from_lane(own, r) == own && r < lane;
    chosen = those_unlike(real && better < Picks, 0);
  }
  if (chosen >> lane & 1) {
    const int k = __popc(chosen & ((1u << lane) - 1u));
    s.experts.pick[row][k] = s.experts.rival_id[row][lane], s.experts.picked[row][k] = s.experts.rival_score[row][lane];
  }
}

// The different experts of all rows in the order of their numbers, which rows have each, and what a row's sum gives each of its eight. One warp, a lane a pick.
__device__ __forceinline__ void tabulate(const Half& a, Shared& s, const Go& g) {
  const int lane = g.lane, row = lane / Picks, place = lane % Picks;
  const bool mine = row < g.live;
  if (g.live > 1) UNTIL(now(s.picks_there) == g.live);
  int e = 0;
  uint32_t lower = 0, mask = 0;  // which picks have lower numbers; which rows have this one
  float weight = 0.f;
  if (mine) {
    e = s.experts.pick[row][place];
    const float4 lo = *reinterpret_cast<const float4*>(&s.experts.picked[row][0]), hi = *reinterpret_cast<const float4*>(&s.experts.picked[row][4]);
    weight = s.experts.picked[row][place] * volta::one_over(lo.x + lo.y + lo.z + lo.w + hi.x + hi.y + hi.z + (BREAK == 6 ? 0.f : hi.w) + 1e-20f) * float(Picks);
    if (g.live == 1) lower = (1u << place) - 1u, mask = 1;  // eight different ones, in the order in which they stand
#pragma unroll 1
    for (int r = 0; r < g.live && g.live > 1; ++r) {
      const uint4 v = *reinterpret_cast<const uint4*>(s.experts.pick[r]);
      const uint32_t two[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int x = two[j] & 0xffffu, y = two[j] >> 16;
        lower |= (uint32_t{x < e} | uint32_t{y < e} << 1) << (r * Picks + 2 * j), mask |= uint32_t{x == e || y == e} << r;
      }
    }
  }
  const uint32_t earlier = mask & ((1u << row) - 1u), firsts = those_unlike(mine && !earlier, 0);
  const int groups = __popc(firsts);
  if (mine) {
    const int first = __popc(lower), at = first + __popc(earlier);
    s.experts.weight[at] = weight, s.experts.route_of[lane] = at;
    if (!earlier) {
      const int d = __popc(lower & firsts);
      s.experts.expert[d] = e, s.experts.mask[d] = mask, s.experts.first[d] = first;
    }
  }
  if (lane == 0) s.groups = groups, s.experts.first[groups] = g.live * Picks, s.picks_there = 0, s.act_there = 0;  // the half before is long through with all of these
  __syncwarp();
  in_the_block();
  if (lane == 0) tell(s.table_there, g.h + 1);
  if (lane < groups) {
    const int e = WITHIN(s.experts.expert[lane], ink::Experts);
    s.experts.up_gs[lane] = a.up_gs[e] * (1 << WeightShift), s.experts.down_gs[lane] = a.down_gs[e] * (1 << Shift);
  }
  __syncwarp();
  in_the_block();
  if (lane == 0) tell(s.gs_there, g.h + 1);
}

// Every fourth route's 576 activations, made by all blocks, into shared memory in the order of the experts. Every unit has a tile of the second multiply, so nobody can still be at
// it when the set is emptied for the half after the next.
__device__ __forceinline__ void carry(const Run& run, Shared& s, const Set& set, const Go& g, int clerk) {
  constexpr int Way = (ActPackets + 31) / 32;
  const int lane = g.lane;
#pragma unroll 1
  for (int r = clerk; r < g.live * Picks; r += Clerks) {
    const uint4* from = reinterpret_cast<const uint4*>(set.experts.act[r]) + lane;
    uint4* to = s.experts.act + (r >> 2) * FourRoutes + (r & 3) + lane * Few;
    uint32_t missing = lane < ActPackets - 64 ? 7u : 3u;
    do {
      uint4 v[Way];
#pragma unroll
      for (int i = 0; i < Way; ++i)
        v[i] = missing >> i & 1 ? fresh(from + i * 32) : nothing();
#pragma unroll
      for (int i = 0; i < Way; ++i)
        if ((missing >> i & 1) && !gone(v[i])) to[i * 32 * Few] = v[i], missing &= ~(1u << i);
    } while (missing && !given_up(s, 0x500 + r));
    __syncwarp();
    in_the_block();
    if (!all_here()) LEAVE;
    if (lane == 0) atomicOr(&s.act_there, 1u << r);
    if (r == clerk) MARK(9);
  }
}

// The table for the plain parts, for tests and statistics. One warp of the card.
__device__ __forceinline__ void write_down(const Shared& s, ink::RouteTable* t, const Go& g) {
  const int lane = g.lane, row = lane / Picks, place = lane % Picks;
  if (lane == 0) t->groups = s.groups, t->first[0] = 0;
  if (lane < s.groups) t->expert[lane] = s.experts.expert[lane], t->first[lane + 1] = s.experts.first[lane + 1];
  if (row < g.live) t->pick[row][place] = s.experts.pick[row][place], t->route[s.experts.route_of[lane]] = lane, t->weight[lane] = s.experts.weight[s.experts.route_of[lane]];
}
}  // namespace
