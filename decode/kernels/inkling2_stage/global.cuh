// SPDX-License-Identifier: Apache-2.0
// The half in front of a global layer's attention. That attention looks through the whole text in a launch of its own (decode/kernels/inkling2_attend), so a list ends here. The experts of the
// layer before give the state as everywhere else, but three inputs are made of it: for the queries, gate, bias and sink, for K, and for V. The readers multiply the wide matrix with them, and
// its products are laid out where that launch looks for them, the gate's too as they are. The arithmetic is that of inkling2_settle with three asks.
#pragma once
#include "clerk.cuh"

namespace {
namespace global {
// The next one comes to the front and `last` stands behind the others: so one piece of program goes through values that stand in registers.
template <class T, int N>
__device__ __forceinline__ void turn(T (&v)[N], const T& last) {
#pragma unroll
  for (int i = 0; i + 1 < N; ++i) v[i] = v[i + 1];
  v[N - 1] = last;
}
template <class T, int N>
__device__ __forceinline__ void turn(T (&v)[N]) { turn(v, T(v[0])); }

// `settle` of clerk.cuh for three inputs. The state is one; the mixture of the completed blocks, the sums over the channels and the input are three. What comes from card memory is asked for
// together: a question that goes out beside the readers' weights is on its way for thousands of ticks. This part of the program runs once a launch and takes the place of what runs in every half,
// so it is short: loops over the three, and what hangs on a whole row is worked out for all three at once, eight lanes for each.
__device__ __forceinline__ void settle(const Run& run, const Half& a, Shared& s, Set& set, const Set& last, const Go& g, int row) {
  using namespace volta;
  // The sums of the second and the third ask, two copies each, stand where a next settle with three asks would have the parts of its scores: the one that follows here has one ask.
  constexpr int Same = 2;
  static_assert(sizeof(float4) * Same * Few * Chunks == sizeof(Set::next) / 3 && Same <= Copies && Asks * MaxBlocks <= 32);
  auto sums = [&](int q, int copy) { return q ? reinterpret_cast<float4*>(set.next[q]) + (copy * Few + row) * Chunks : set.sum[copy][row]; };  // of each chunk
  const int lane = g.lane, chunk = g.unit, at = chunk * 32 + lane, word = row * Pairs + at;
  const int mine = lane / MaxBlocks, block = lane % MaxBlocks;  // the ask whose scores this lane looks at; the last eight have none
  uint32_t(&lines)[Lags + Few][32] = s.line[g.h & 1];
  uint32_t p[Cards], old[MaxBlocks], was = 0;
#pragma unroll
  for (int c = 0; c < Cards; ++c) p[c] = fresh(a.from[c] + word);
  const float4* constant = a.table + chunk * (2 + Asks) * 32 + lane;
  const float4 near = __ldg(constant), far = __ldg(constant + 32);  // lags 0 and 1, lags 2 and 3, two channels each
  float2 ask[Asks], norm[Asks];                                     // a query and the norm behind it, two channels
#pragma unroll
  for (int q = 0; q < Asks; ++q) {
    const float4 one = __ldg(constant + (2 + q) * 32);
    ask[q] = make_float2(one.x, one.y), norm[q] = make_float2(one.z, one.w);
  }
  const float2 before = a.partial[word];  // this very thread has written it
  const int of = BREAK == 11 && mine == 2 ? 1 : mine;
  const uint32_t* score = reinterpret_cast<const uint32_t*>(a.told ? last.scores[row] + of * MaxBlocks : a.scores + (of * ink::Rows + row) * MaxBlocks) + block;
  uint32_t known = mine < Asks && block < a.done ? fresh(score) : __float_as_uint(-Full);
#pragma unroll
  for (int j = 0; j < MaxBlocks; ++j) old[j] = j < a.done ? fresh(a.blocks + j * ink::Rows * Pairs + word) : 0;
  const int past = g.pos - Lags + row;
  if (row < Lags && past >= 0) was = reinterpret_cast<const uint32_t*>(a.history + g.slot * a.slot_bytes)[(past & (ink::History - 1)) * Pairs + at];
  if (row < Lags) tell(lines[row][lane], was);
  if (row >= g.live) return;
  const Said said = said_to(run, g);
  uint32_t dead = said.ask(s);

  while (known == Empty && !given_up(s, 0x800)) known = fresh(score);  // a lane that has none is never here
  __syncwarp();
  const float key = __uint_as_float(known);
  float top = key;
#pragma unroll
  for (int apart = MaxBlocks / 2; apart; apart >>= 1) top = fmaxf(top, swap(top, apart));
  const float w = two_to((key - top) * Log2e);
  float total = w;
#pragma unroll
  for (int apart = MaxBlocks / 2; apart; apart >>= 1) total += swap(total, apart);
  float2 n[MaxBlocks], m[Asks] = {};
#pragma unroll
  for (int j = 0; j < MaxBlocks; ++j) n[j] = floats(old[j]);
#pragma unroll 1
  for (int first = 0; first < Asks * MaxBlocks; first += MaxBlocks) {
    float2 sum = make_float2(0.f, 0.f);
#pragma unroll
    for (int j = 0; j < MaxBlocks; ++j) {
      const float one = from_lane(w, first + j);
      sum.x = fmaf(one, n[j].x, sum.x), sum.y = fmaf(one, n[j].y, sum.y);
    }
    turn(m, sum);
  }
  // As in the other one, all that hangs on the parts stands inside the loop that waits for them, and all that hangs on the sums inside the next.
  float2 state, y;
  uint32_t line;
  float share_of_sum[Asks] = {};
#pragma unroll 1
  while (true) {
    const float2 b = floats(p[0]), f1 = floats(p[1]), f2 = floats(p[2]), f3 = floats(p[3]);
    y = make_float2(b.x + f1.x + f2.x + f3.x, b.y + f1.y + f2.y + f3.y);
    line = halves(y.x, y.y);
    const float both = y.x + y.y;
    uint32_t gone = 0;
    if (both != both)  // 0x7f7f is a NaN: no NaN, nothing missing
#pragma unroll
      for (int c = 0; c < Cards; ++c) gone |= uint32_t{hole(p[c])} << c;
    if (!gone) tell(lines[Lags + row][lane], line);
    if (dead > 1) gone |= 0x10;
    const uint32_t l1 = now(lines[Lags - 1 + row][lane]), l2 = now(lines[Lags - 2 + row][lane]), l3 = now(lines[Lags - 3 + row][lane]);  // of the rows before
    const float2 y1 = floats(l1), y2 = floats(l2), y3 = floats(l3);
    state.x = fmaf(near.x, y.x, fmaf(near.z, y1.x, fmaf(far.x, y2.x, fmaf(far.z, y3.x, before.x))));
    state.y = fmaf(near.y, y.y, fmaf(near.w, y1.y, fmaf(far.y, y2.y, fmaf(far.w, y3.y, before.y))));
#pragma unroll 1
    for (int q = 0; q < Asks; ++q) {  // after three turns all stand as they did
      turn(share_of_sum, one_of<4>({fmaf(state.x, state.x, state.y * state.y), fmaf(state.x, ask[0].x, state.y * ask[0].y), fmaf(state.x, m[0].x, state.y * m[0].y), fmaf(m[0].x, m[0].x, m[0].y * m[0].y)}, lane));
      turn(ask), turn(m);
    }
    const uint32_t there = those_alike(gone || l1 == Empty || l2 == Empty || l3 == Empty, 0);  // lanes that have everything
    if (there == ~0u || given_up(s, from_one(gone ? gone : 0x900, __ffs(~there) - 1))) break;
#pragma unroll
    for (int c = 0; c < Cards; ++c) p[c] = fresh(a.from[c] + word);
    dead = said.ask(s);
  }
  if (lane < 4 * Same)
#pragma unroll
    for (int q = 0; q < Asks; ++q) post(reinterpret_cast<float*>(sums(q, lane >> 2) + chunk) + (lane & 3), dead && !(lane & 3) ? Dead : bounded(share_of_sum[q]));
  MARK(1);
#pragma unroll
  for (int c = 0; c < Cards; ++c) post(a.from[c] + word, Empty);
  a.partial[word] = state;
  if (a.tap) a.tap[word] = halves(state.x, state.y);
  reinterpret_cast<uint32_t*>(a.history + g.slot * a.slot_bytes)[((g.pos + row) & (ink::History - 1)) * Pairs + at] = line;
  float of_state, all;  // what the state and what the sum of both counts, in the first of each ask's eight lanes
  bool stops;           // the round is dead
#pragma unroll 1
  while (true) {
    float v[Asks][4];  // of each ask the four sums over this lane's chunks
#pragma unroll
    for (int q = 0; q < Asks; ++q) {
      const float4* from = sums(BREAK == 10 && q == 2 ? 1 : q, chunk % Same) + lane;
      const float4 c0 = fresh(from), c1 = fresh(from + 32), c2 = lane < Chunks - 64 ? fresh(from + 64) : make_float4(0.f, 0.f, 0.f, 0.f);
      v[q][0] = c0.x + c1.x + c2.x, v[q][1] = c0.y + c1.y + c2.y, v[q][2] = c0.z + c1.z + c2.z, v[q][3] = c0.w + c1.w + c2.w;
    }
    // Each lane sends away what the eight lanes of another ask will add up, then these add up theirs: an empty word shows in all of the eight. A fourth ask there is not: its lanes get zeros.
    float f[4] = {};
    const bool high = mine & 2, odd = mine & 1;
#pragma unroll 1
    for (int k = 0; k < 4; ++k) {
      const float even_ = (high ? v[2][0] : v[0][0]) + swap(high ? v[0][0] : v[2][0], 16), odd_ = (high ? 0.f : v[1][0]) + swap(high ? v[1][0] : 0.f, 16);
      turn(f, over<4, 1>((odd ? odd_ : even_) + swap(odd ? even_ : odd_, 8)));
      turn(v[0]), turn(v[1]), turn(v[2]);
    }
    stops = from_lane(f[0], 0) < 0.f;
    const float inverse = one_over_root(fmaf(f[0], Mean, Eps));
    const float t = two_to(fminf(fmaxf(f[1] * inverse - top, -80.f), 80.f) * Log2e), share = one_over(total + t);
    of_state = t * inverse;
    const float square = fmaf(of_state, fmaf(of_state, f[0], 2.f * f[2]), f[3]) * Mean;
    all = share * one_over_root(fmaf(share * share, square, Eps));
    if (all_have(f[0] + f[1] + f[2] + f[3] >= Hole) || given_up(s, 0x100)) break;
  }
  MARK(2);
  uint32_t* to = reinterpret_cast<uint32_t*>(set.x[row]) + at;
#pragma unroll 1
  for (int q = 0; q < Asks; ++q) {
    const float u = from_lane(of_state, q * MaxBlocks), scale = from_lane(all, q * MaxBlocks);
    const uint32_t x = stops ? Stop : halves(fmaf(u, state.x, m[0].x) * scale * norm[0].x, fmaf(u, state.y, m[0].y) * scale * norm[0].y);
    post(to, x);
    if (a.x) a.x[q * ink::Rows * Pairs + word] = x;
    to = reinterpret_cast<uint32_t*>(set.keys[q][row]) + at;  // of the next ask
    turn(m), turn(norm);
  }
  MARK(3);
}

// A question for the first input becomes the one for K's or V's, and the place where the unit wants it.
__device__ __forceinline__ void other(Wanted& w, int unit) {
  w.from += offsetof(Set, keys) / sizeof(uint4) + (values(unit) != (BREAK == 9)) * Few * Packets, w.to += unit < Last ? Behind * 8 * Few : 0;
}
}  // namespace global
}  // namespace
