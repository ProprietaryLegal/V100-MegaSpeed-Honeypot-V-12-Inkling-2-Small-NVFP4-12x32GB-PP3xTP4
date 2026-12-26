// SPDX-License-Identifier: Apache-2.0
// What the four warps of a unit that read no weights do in both halves of a layer, one on each scheduler: they end the half before, fetch the input for the readers, and make
// ready what the next half wants to know. What the other blocks and cards must hear comes first, what only the next half needs is done while the readers fetch weights.
// route.cuh and look.cuh have what they do in one half only.
#pragma once
#include "common.cuh"

namespace {
// Card 0's word on half h of the launch: is its round dead? The first 64 channels of the settle in front of that half wait for it beside their letters, for the whole card.
struct Said {
  const uint32_t* word;  // null: whoever asks is not the one who waits for it, or nobody asks
  __device__ __forceinline__ uint32_t ask(const Shared& s) const { return word ? fresh(word) ^ uint32_t(now(s.step)) << 1 : 0u; }  // 0: it lives, 1: it is dead, more: the word has not come
};
__device__ __forceinline__ Said said_to(const Run& run, const Go& g) { return {run.told[0] && g.h && g.unit == 0 ? run.told[0] + run.first + g.h : nullptr}; }
// Card 0 alone reads the host's word, once a half, when the first reader of its last unit has done its share, and tells all four cards whether the round goes on into the next half: so they all stop in
// front of the same one, however early or late the host has written.
__device__ __forceinline__ void tell_the_cards(const Run& run, const Shared& s, const Go& g) {
  int dead = 0;
  if (g.lane == 0) dead = int(uint32_t(run.round->chain) - fresh(run.alive + g.slot)) < 0;  // a chain with a higher number than the host's word is a living one of which the word does not know yet
  dead = from_first(dead);
  if (g.lane < Cards) volta::post(run.told[g.lane] + run.first + g.h + 1, uint32_t(now(s.step)) << 1 | uint32_t(dead));
}

// The half before ends: the four cards' parts of a row are added, the sum's convolution with the three rows before joins the state, and the state, mixed with the completed
// blocks and normed, is this half's input (inkling2_settle/settle.cu has the arithmetic in words). A clerk has one row, a unit 64 channels, a lane two. `last`: the places of
// the half before, if it was in this launch and has told the scores.
__device__ __forceinline__ void settle(const Run& run, const Half& a, Shared& s, Set& set, const Set& last, const Go& g, int row) {
  using namespace volta;
  const int lane = g.lane, chunk = g.unit, at = chunk * 32 + lane, word = row * Pairs + at;
  uint32_t(&lines)[Lags + Few][32] = s.line[g.h & 1];
  // Everything is asked for at once, the letters first.
  uint32_t p[Cards], old[MaxBlocks], was = 0;
#pragma unroll
  for (int c = 0; c < Cards; ++c) p[c] = fresh(a.from[c] + word);
  const float4* constant = a.table + chunk * 3 * 32 + lane;
  const float4 near = __ldg(constant), far = __ldg(constant + 32), ask = __ldg(constant + 64);  // lags 0 and 1, lags 2 and 3, the query and the norm, two channels each
  float2 state = make_float2(0.f, 0.f);
  if (!a.set) state = a.partial[word];  // this very thread has written it
  const uint32_t* score = reinterpret_cast<const uint32_t*>(a.told ? last.scores[row] : a.scores + row * MaxBlocks) + (lane & 7);
  uint32_t known = __float_as_uint(-Full);
  if ((lane & 7) < a.done) known = fresh(score);
#pragma unroll
  for (int j = 0; j < MaxBlocks; ++j) old[j] = j < a.done ? fresh(a.blocks + j * ink::Rows * Pairs + word) : 0;
  const int past = g.pos - Lags + row;
  if (row < Lags && past >= 0) was = reinterpret_cast<const uint32_t*>(a.history + g.slot * a.slot_bytes)[(past & (ink::History - 1)) * Pairs + at];
  if (row < Lags) tell(lines[row][lane], was);
  if (row >= g.live) return;
  const Said said = said_to(run, g);
  uint32_t dead = said.ask(s);

  // The completed blocks' share of the mix is ready before the last part comes. Their scores were made by one unit for all.
  while (known == Empty && !given_up(s, 0x800)) known = fresh(score);
  __syncwarp();
  const float key = __uint_as_float(known);
  float top = key;
#pragma unroll
  for (int apart = 4; apart; apart >>= 1) top = fmaxf(top, swap(top, apart));
  const float w = two_to((key - top) * Log2e);
  float total = w;
#pragma unroll
  for (int apart = 4; apart; apart >>= 1) total += swap(total, apart);
  float2 m = make_float2(0.f, 0.f);
#pragma unroll
  for (int j = 0; j < MaxBlocks; ++j) {
    const float one = from_lane(w, j);
    const float2 n = floats(old[j]);
    m.x = fmaf(one, n.x, m.x), m.y = fmaf(one, n.y, m.y);
  }
  // Everything that hangs on the parts stands inside the loop that waits for them: so its program lies near the scheduler when they come (code that runs once costs 3 to 9 ticks an
  // instruction), and the sums go out as soon as the last part is there.
  const float2 before = state;
  float2 y;
  uint32_t line;
  float share_of_sum;
#pragma unroll 1
  while (true) {
    FINE(27);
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
    const uint32_t l1 = now(lines[Lags - 1 + row][lane]), l2 = now(lines[Lags - 2 + row - (BREAK == 3)][lane]), l3 = now(lines[Lags - 3 + row][lane]);  // of the rows before
    const float2 y1 = floats(l1), y2 = floats(l2), y3 = floats(l3);
    state.x = fmaf(near.x, y.x, fmaf(near.z, y1.x, fmaf(far.x, y2.x, fmaf(far.z, y3.x, before.x))));
    state.y = fmaf(near.y, y.y, fmaf(near.w, y1.y, fmaf(far.y, y2.y, fmaf(far.w, y3.y, before.y))));
    share_of_sum = one_of<4>({fmaf(state.x, state.x, state.y * state.y), fmaf(state.x, ask.x, state.y * ask.y), fmaf(state.x, m.x, state.y * m.y), fmaf(m.x, m.x, m.y * m.y)}, lane);
    const uint32_t there = those_alike(gone || l1 == Empty || l2 == Empty || l3 == Empty, 0);  // lanes that have everything
    if (there == ~0u || given_up(s, from_one(gone ? gone : 0x900, __ffs(~there) - 1))) break;
#pragma unroll
    for (int c = 0; c < Cards; ++c) p[c] = fresh(a.from[c] + word);
    dead = said.ask(s);
  }
  if (lane < 4 * Copies) post(reinterpret_cast<float*>(&set.sum[lane >> 2][row][chunk]) + (lane & 3), dead && !(lane & 3) ? Dead : bounded(share_of_sum));
  MARK(1);
#pragma unroll
  for (int c = 0; c < Cards - (BREAK == 1); ++c) post(a.from[c] + word, Empty);
  a.partial[word] = state;
  if (a.tap) a.tap[word] = halves(state.x, state.y);
  reinterpret_cast<uint32_t*>(a.history + g.slot * a.slot_bytes)[((g.pos + row) & (ink::History - 1)) * Pairs + at] = line;
  const float4* slot = set.sum[chunk % Copies][row] + lane;
  float inverse;
  uint32_t x;
#pragma unroll 1
  while (true) {
    FINE(28);
    const float4 c0 = fresh(slot), c1 = fresh(slot + 32);
    float4 c2 = {};
    if (lane < Chunks - 64 - (BREAK == 4)) c2 = fresh(slot + 64);
    float v[4] = {c0.x + c1.x + c2.x, c0.y + c1.y + c2.y, c0.z + c1.z + c2.z, c0.w + c1.w + c2.w};
    over_warp(v);  // an empty word anywhere shows in the sums of all lanes
    inverse = one_over_root(fmaf(v[0], Mean, Eps));
    const float t = two_to(fminf(fmaxf(v[1] * inverse - top, -80.f), 80.f) * Log2e);
    const float u = t * inverse, share = one_over(total + t);
    const float square = fmaf(u, fmaf(u, v[0], 2.f * v[2]), v[3]) * Mean;
    const float scale = share * one_over_root(fmaf(share * share, square, Eps));
    x = v[0] < 0.f ? Stop : halves(fmaf(u, state.x, m.x) * scale * ask.z, fmaf(u, state.y, m.y) * scale * ask.w);
    if (all_have(v[0] + v[1] + v[2] + v[3] >= Hole) || given_up(s, 0x100)) break;
  }
  MARK(2);
  post(reinterpret_cast<uint32_t*>(set.x[row]) + at, x);
  if (a.x) a.x[word] = x;
  if (a.keep) post(a.blocks + a.done * ink::Rows * Pairs + word, halves(state.x * inverse, state.y * inverse));  // the state becomes block number `done`
  MARK(3);
}

// Packets that all blocks have sent, into this unit's shared memory as they show up. A lane has at most five; they are asked for together, and again those that were not there.
constexpr int Quarter = Clerks * 32, Way = (Packets + Quarter - 1) / Quarter;
struct Wanted {
  const uint4* from;
  uint4* to;
  int from_step, to_step;  // from one of the lane's packets to its next
  uint32_t missing;        // a bit a packet
};
__device__ __forceinline__ uint32_t those(int first, int n) {  // which of the packets first, first + a quarter ... are below n
  uint32_t v = 0;
#pragma unroll
  for (int i = 0; i < Way; ++i) v |= uint32_t{first + i * Quarter < n} << i;
  return v;
}
// A row of the input, a quarter by each clerk: [packet] there, [packet][row] here. One that was made before the launch lies in rows of the same length.
__device__ __forceinline__ Wanted input(const Run& run, Shared& s, const Go& g, int row) {
  const int mine = g.warp * 32 + g.lane;
  const uint4* from = run.half[g.h].ready ? reinterpret_cast<const uint4*>(run.half[g.h].x) : run.room->set[g.turn].x[0];
  return Wanted{from + row * Packets + mine, s.x + mine * Few + row, Quarter, Quarter * Few, those(mine, Packets)};
}
static_assert(GatedPackets / 2 <= Quarter);
__device__ __forceinline__ uint32_t fetch(Shared& s, Wanted w, uint32_t what) {  // the first word of the lane's first packet
  uint32_t first = 0;
  while (w.missing) {
    uint4 v[Way];
#pragma unroll
    for (int i = 0; i < Way; ++i)
      v[i] = w.missing >> i & 1 ? fresh(w.from + i * w.from_step) : nothing();  // nothing(): a register that some way leaves unset counts as taken from the program's first line on
#pragma unroll
    for (int i = 0; i < Way; ++i)
      if ((w.missing >> i & 1) && !gone(v[i])) w.to[i * w.to_step] = v[i], first = i ? first : v[i].x, w.missing &= ~(1u << i);
    if (w.missing && given_up(s, what)) break;
  }
  return first;
}

// What the attention gives for key head h, times the gate, for all rows: a packet a lane and row of each. Every unit multiplies for itself, so neither waits for the other on its way.
__device__ __forceinline__ void gated(const Run& run, Shared& s, const Go& g, int h) {
  const Set& set = run.room->set[g.turn];
  const int mine = g.warp * 32 + g.lane, at = h * (GatedPackets / 2) + mine;
  if (run.half[g.h].attends == 2) {  // a launch of its own has made them
#pragma unroll
    for (int r = 0; r < Few; ++r)
      if (mine < GatedPackets / 2 && r < g.live) s.attention.gated[at * Few + r] = run.half[g.h].made[r * GatedPackets + at];
    return;
  }
  uint4* copy = g.unit == 0 ? run.half[g.h].gated_copy : nullptr;  // for whoever wants to look at them
  uint32_t missing = mine < GatedPackets / 2 ? (1u << g.live) - 1u : 0u;  // rows
  while (missing) {
    FINE(23 + h);
    uint4 seen[Few], gate[Few];
#pragma unroll
    for (int r = 0; r < Few; ++r)
      seen[r] = missing >> r & 1 ? fresh(set.attention.seen[r] + at) : nothing(), gate[r] = missing >> r & 1 ? fresh(set.attention.wide[r] + ink::AtGate / 8 + at) : nothing();
#pragma unroll
    for (int r = 0; r < Few; ++r)
      if ((missing >> r & 1) && !gone(seen[r]) && !gone(gate[r])) {
        auto times = [](uint32_t x, uint32_t y) {
          const float2 p = volta::floats(x), q = volta::floats(y);
          return volta::halves(p.x * q.x, p.y * q.y);
        };
        const uint4 out = make_uint4(times(seen[r].x, gate[r].x), times(seen[r].y, gate[r].y), times(seen[r].z, gate[r].z), times(seen[r].w, gate[r].w));
        s.attention.gated[at * Few + r] = out;
        if (copy) copy[r * GatedPackets + at] = out;
        missing &= ~(1u << r);
      }
    if (missing && given_up(s, 0x300)) break;
  }
}

// The places of a half that is done are emptied, a line of them by each clerk of the card.
__device__ __forceinline__ void empty(Set& set, const Go& g) {
  if (const int line = g.unit * Clerks + g.warp; line < SetLines) send(reinterpret_cast<uint4*>(&set) + line * 32 + g.lane, make_uint4(Empty, Empty, Empty, Empty));
}
// The round has been found dead: all of this half's input is Stop, on all four cards. The letters of the half before are read and their places empty, and this half has sent none. So the launch ends as if
// it had been handed the halves up to this one: the next launch empties this one's set, and whoever still waits in this unit leaves. The launches behind it see that no row lives and do nothing.
__device__ __forceinline__ void end_here(const Run& run, Shared& s) {
  Go g;
  g.look(s);
  if (BREAK != 12) empty(run.room->set[(g.turn + Sets - 1) % Sets], g);
  __syncwarp();
  if (g.lane == 0 && atomicAdd(&s.ended, 1) == Clerks - 1) {
    if (BREAK != 13) run.room->turn[g.unit] = (now(s.turn) + g.h + 1) % Sets;
    if (BREAK != 14 && g.unit == 0) volta::post(s.live, 0);
    tell(s.lost, 1);
  }
}

// Nobody in this half waits for any of this: the places of the half before are emptied, the next half's scores and earlier rows are made ready.
__device__ __forceinline__ void prepare_next(const Run& run, const Half& a, Shared& s, Set& set, Set& last, const Go& g, int clerk) {
  using namespace volta;
  const int lane = g.lane, unit = g.unit, done = a.done + a.keep;
  empty(last, g);
#pragma unroll
  for (int r = 0; r < Lags + Few; r += Clerks)
    if (r + clerk < Lags + Few) s.line[(g.h + 1) & 1][r + clerk][lane] = Empty;
  one_more(g, s.wiped);
#if TOUCH
  // The next half's fields into the cards' cache of constants, before its first words are wanted: a field that has never been read waits behind the readers' weights.
  if (lane == 0 && g.h + 1 < run.count) {
    const Half& b = run.half[g.h + 1];
    const uint32_t all = uint32_t(reinterpret_cast<uintptr_t>(b.from[0]) ^ reinterpret_cast<uintptr_t>(b.next_history) ^ reinterpret_cast<uintptr_t>(b.scores) ^ reinterpret_cast<uintptr_t>(b.out[1]) ^
                                  reinterpret_cast<uintptr_t>(b.dense[1]) ^ reinterpret_cast<uintptr_t>(b.experts) ^ reinterpret_cast<uintptr_t>(b.gated_copy)) ^ uint32_t(b.done);
    tell(s.touched, int(all));
  }
#endif
  // No fence: a fence here costs a list of halves 17 us in every half while the readers' loads fill the ways (MEASURED 2026-12-26T06:30Z). An emptied place is written again a whole
  // half later at the earliest, 60 us, by somebody who has seen a result of this unit's later work; both stores go to one and the same port of the memory, in that order.
#if FENCE == 1
  if (run.count > 1) __threadfence();
#elif FENCE == 2
  if (run.count > 1) __threadfence_system();
#endif
  if (!a.next_asks) return;
  if (unit < Chunks) {
    const int at = unit * 32 + lane;
    if (clerk < Lags && a.next_history) {
      const int past = g.pos - Lags + clerk;
      uint32_t row = 0;
      if (past >= 0) row = reinterpret_cast<const uint32_t*>(a.next_history + g.slot * a.slot_bytes)[(past & (ink::History - 1)) * Pairs + at];
      a.next_before[clerk * Pairs + at] = row;
    }
    if (clerk >= g.live) return;
    float2 n[MaxBlocks];
#pragma unroll
    for (int j = 0; j < MaxBlocks; ++j) n[j] = floats(j < done ? fresh(a.blocks + (j * ink::Rows + clerk) * Pairs + at) : 0u);  // fresh: this warp may just have written the last one
#pragma unroll 1
    for (int q = 0; q < a.next_asks; ++q) {
      const float2 ask = *reinterpret_cast<const float2*>(a.next_table + (unit * (2 + a.next_asks) + 2 + q) * 32 + lane);
      Many<MaxBlocks> d;
#pragma unroll
      for (int j = 0; j < MaxBlocks; ++j) d.v[j] = fmaf(n[j].x, ask.x, n[j].y * ask.y);
      const float v = one_of<MaxBlocks>(d, lane);
      if (lane < MaxBlocks) post(set.next[q][clerk][unit] + lane, bounded(v));
    }
  } else if (clerk == 0 && unit - Chunks < g.live) {  // eight units have no channels: four of them add up a row each
    const int row = unit - Chunks;
#pragma unroll 1
    for (int q = 0; q < a.next_asks; ++q) {
      const float4* half = reinterpret_cast<const float4*>(set.next[q][row]) + lane;  // even lanes: blocks 0 to 3, odd ones 4 to 7
      float v[4];
      do {
        const float4 c0 = fresh(half), c1 = fresh(half + 32), c2 = fresh(half + 64), c3 = fresh(half + 96);
        float4 c4 = {};
        if (lane < 2 * Chunks - 128) c4 = fresh(half + 128);
        v[0] = c0.x + c1.x + c2.x + c3.x + c4.x, v[1] = c0.y + c1.y + c2.y + c3.y + c4.y;
        v[2] = c0.z + c1.z + c2.z + c3.z + c4.z, v[3] = c0.w + c1.w + c2.w + c3.w + c4.w;
      } while (v[0] + v[1] + v[2] + v[3] >= Hole && !given_up(s, 0x400));
      if (!all_here()) LEAVE;
      over_warp<4, 2>(v);
      if (lane < 2) {
        float* to = a.next_scores + (q * ink::Rows + row) * MaxBlocks + 4 * lane;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          to[j] = v[j];
          post(&set.scores[row][q * MaxBlocks + 4 * lane + j], bounded(v[j]));
        }
      }
    }
  }
}
}  // namespace
