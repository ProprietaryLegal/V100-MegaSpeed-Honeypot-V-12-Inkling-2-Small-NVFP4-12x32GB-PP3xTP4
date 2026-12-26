// SPDX-License-Identifier: Apache-2.0
// From one half of a layer to the next for a chunk of reading: four parts added, convolved along the tokens, added to the partial sum, mixed with the completed
// blocks, normed, and sent to all four cards, in one launch a card. The contract is in read_move.h, the numbers in README.md.
//
// A card owns a quarter of the rows. One block a compute unit walks a few of them in order, 384 threads with 12 channels each, and reads every number of a row once.
// The three rows before a block's first are added a second time, so that no block waits for another.
//
// The mix of a row needs one sum over the 4,608 channels. How much each completed block weighs among the completed ones was found by an earlier launch; P is their
// mix. With s the partial sum and q the query, the four numbers s.s, s.q, s.P and P.P give the partial's RMS, its weight, and the RMS of the whole mix:
// |b P + a s|^2 = b^2 P.P + 2 a b s.P + a^2 s.s. So a completed block is added to P as it arrives and never kept, and eight of them pass through a thread with 168
// registers.
//
// After vLLM's sequence-parallel residual stream (main 59e27f24, csrc/inkling2/{seq_parallel,conv_mix}.cu, Apache-2.0): one launch between two barriers, rows walked by
// one block a unit, results stored straight into every card. No code copied.
#include <cuda_runtime.h>

#include <cstdint>
#include <type_traits>

#include "../../../links/kernels/inkling2_read_hop/four.cuh"
#include "lanes.cuh"
#include "read_move.h"

// Builds spoiled on purpose; the test must refuse every one of them.
//   1 the four parts added in another order   2 the last row of a block left out   3 the taps of lag 2 and 3 exchanged   4 the last completed block not mixed in
//   5 the mix's square without the last 384 channels   6 the start does not wait for the other cards   7 padding rows go into the history
//   8 the row before a card's first taken from the wrong place   9 the end does not wait for the other cards   10 rows of x from another query
//   11 a block completed here is forgotten in a later query's weights   12 a later query's weights without the sum of all   13 the ring of another conversation
#ifndef BREAK
#define BREAK 0
#endif

namespace {
using namespace lanes;
constexpr int Taps = 4, Before = Taps - 1, Ring = 32, MaxBlocks = 8, Grid = 80, TableColumns = 1152;
constexpr float InverseRoot5 = 0.44721359549995794f, InverseRootH = 0.014731391274719742f, InverseH = 1.f / Hidden, Eps = 1e-6f;

// The constants of a launch as the kernel reads them: taps and norms as the upper halves of their FP32 (they come from BF16), then its queries and the later ones whole.
constexpr int64_t weights_bytes(int queries, int next) { return (Taps + queries) * RowHalf + (queries + next) * RowFloat; }

struct Job {
  inkling2_read_move_args a;
  int own;      // rows of a card
  int64_t far;  // bytes from one query's x to the next
};
struct alignas(16) Head {
  uint32_t step;
  int32_t slot, pos, live;
};

__device__ __forceinline__ char* at(void* base, int64_t bytes) { return static_cast<char*>(base) + bytes; }
__device__ __forceinline__ const char* at(const void* base, int64_t bytes) { return static_cast<const char*>(base) + bytes; }

struct Parts {  // one row of all four cards
  Packed of[four::Cards];
};
// Their sum: FP32 in the order of the cards, rounded once.
__device__ __forceinline__ Packed added(const Parts& p) {
  float sum[Mine], more[Mine];
  open(p.of[BREAK == 1 ? 3 : 0], sum);
#pragma unroll
  for (int c = 1; c < four::Cards; ++c) {
    open(p.of[BREAK == 1 ? 3 - c : c], more);
#pragma unroll
    for (int i = 0; i < Mine; ++i) sum[i] += more[i];
  }
  return shut(sum);
}

template <int J, int Q, int M>
__global__ void move(const Job job) {
  constexpr int Own = J ? Q : 0;  // queries that are read: with no completed block the partial sum goes on alone
  // The sums a row needs: s.s; for each own query s.q, s.P, P.P; for each later one its product with every completed block and with s. The later ones start on an
  // even place, block by block, so that two of them are halved into one register as soon as they are whole.
  constexpr int Later = 1 + 3 * Own, Sums = Later + M * (J + 1), Pairs = (Sums + 1) / 2;
  constexpr int Flying = Q == 1 && M < 2 ? 3 : 2;  // completed blocks of a row on their way at a time
  constexpr bool Early = Q == 1;                   // the next row's parts are asked for as soon as this row's have come; three mixes leave no room for them
  constexpr bool Near = Own + M < 3;               // the norms' weights too find room in shared memory
  const inkling2_read_move_args& a = job.a;
  extern __shared__ uint4 pool[];  // taps [4] rows of FP16's size, queries [Own + M] rows of FP32, norms [Q] rows of FP16's size, room for two numbers a thread, one word
  char* const taps = reinterpret_cast<char*>(pool);
  char* const queries = taps + Taps * RowHalf;
  char* const norms = queries + (Own + M) * RowFloat;
  float* const room = reinterpret_cast<float*>(norms + (Near ? Q : 0) * RowHalf);
  uint32_t* const absent = reinterpret_cast<uint32_t*>(room + 2 * Threads);
  const int thread = threadIdx.x, warp = thread >> 5, lane = thread & 31, self = a.self;
  const int half = channel() * 2, whole = channel() * 4;  // the thread's place in a row, in bytes
  const Head head = *static_cast<const Head*>(a.head);
  const int64_t ring = (BREAK == 13 ? 0 : head.slot) * a.history_bytes;  // this conversation's place
  const uint32_t call = head.step * 128 + a.number;
  const int first = job.own * blockIdx.x / gridDim.x, end = job.own * (blockIdx.x + 1) / gridDim.x;
  const bool sums = a.from == INKLING2_FROM_PARTS, landing = a.from == INKLING2_FROM_LANDING;
  auto flags = [&](int card) { return static_cast<four::Flags*>(a.flags[card]); };

  // The constants, while the others may still be at work.
  const char* const weights = static_cast<const char*>(a.weights);
  if (sums)
#pragma unroll
    for (int lag = 0; lag < Taps; ++lag) put(taps + lag * RowHalf + half, take(weights + lag * RowHalf + half));
#pragma unroll
  for (int i = 0; i < Own + M; ++i) {
    float q[Mine];
    take_floats(weights + (Taps + Q) * RowHalf + (Q - Own + i) * RowFloat + whole, q);
    put_floats(queries + i * RowFloat + whole, q);
  }
  if (Near)
#pragma unroll
    for (int q = 0; q < Q; ++q) put(norms + q * RowHalf + half, take(weights + (Taps + q) * RowHalf + half));

  // Card 0's three rows before the chunk lie in its history, which the other cards write over: they are put aside before anyone hears that this card is ready.
  if (blockIdx.x == 0) {
    if (sums && self == 0) {
#pragma unroll
      for (int i = 0; i < Before; ++i) put(at(a.hold, i * RowHalf + half), take(at(a.history[0], ring + ((head.pos - Before + i) & (Ring - 1)) * RowHalf + half)));
      __syncthreads();
    }
    if (thread == 0) {
      four::fence();
#pragma unroll
      for (int c = 0; c < four::Cards; ++c) four::raise(&flags(c)->whole[self], call);
    }
  }
  if (thread == 0) {
    const uint32_t wanted = a.alone ? 1u << self : 15u;
    *absent = BREAK == 6 ? 0 : four::await(flags(self)->whole, call, wanted, clock64() + a.limit);
    if (*absent) four::report(static_cast<four::Late*>(a.late), *absent, 1, call);
  }
  __syncthreads();
  if (*absent) return;  // nothing of another card is touched any more, and it hears nothing from this one

  // The four parts of a row of this card. Rows before its first are its neighbour's; before card 0's first the sums themselves lie ready.
  auto ask = [&](int row) {
    Parts p;
    const bool before = row < 0;
    const int64_t bytes = (before && BREAK != 8 ? row + Before : before ? 0 : row) * RowHalf + half;
#pragma unroll
    for (int c = 0; c < four::Cards; ++c) p.of[c] = take(at(!before ? a.part[c] : self ? a.edge[c] : a.hold, bytes));
    return p;
  };
  const void* const blocks = landing ? a.landed_blocks : a.blocks;
  const int64_t block_bytes = job.own * RowHalf;
  Packed s[Taps];  // [lag]: the sums of this row and the three before it
  Parts coming;    // the next row's parts, on their way
  const int from_row = sums ? first - Before : first;
  if (Early && sums) coming = ask(from_row);

  for (int row = from_row; row < end - (BREAK == 2); ++row) {
    const int in_chunk = self * job.own + row;
    // On their way together: the parts, the old partial sum and the first completed blocks.
    if (!Early && sums) coming = ask(row);
    float v[Mine];  // the partial sum
    Packed flying[Flying];
    if (row >= first) {
      if (sums && !a.set) take_floats(at(a.partial, row * RowFloat + whole), v);
#pragma unroll
      for (int j = 0; j < (J < Flying ? J : Flying); ++j) flying[j] = take(at(blocks, j * block_bytes + row * RowHalf + half));
    }
    if (sums) {
#pragma unroll
      for (int lag = Before; lag; --lag) s[lag] = s[lag - 1];
      s[0] = added(coming);
      if (row < 0 && self == 0) s[0] = coming.of[0];
      if (Early && row + 1 < end) coming = ask(row + 1);
      if (row < first) continue;  // the three rows before a block's first are only added, a second time, so that no block waits for another
      if (in_chunk >= head.live - Ring && (in_chunk < head.live || BREAK == 7))
#pragma unroll 1
        for (int c = 0; c < four::Cards; ++c) put(at(a.history[c], ring + ((head.pos + in_chunk) & (Ring - 1)) * RowHalf + half), s[0]);
      float y[Mine], tap[Mine], line[Mine];
      open(s[0], line);
      open_upper(take(taps + half), tap);
#pragma unroll
      for (int i = 0; i < Mine; ++i) y[i] = fmaf(tap[i], line[i], line[i]);
#pragma unroll
      for (int lag = 1; lag < Taps; ++lag) {
        open(s[lag], line);
        open_upper(take(taps + (BREAK == 3 && lag > 1 ? 5 - lag : lag) * RowHalf + half), tap);
#pragma unroll
        for (int i = 0; i < Mine; ++i) y[i] = fmaf(tap[i], line[i], y[i]);
      }
#pragma unroll
      for (int i = 0; i < Mine; ++i) v[i] = fmaf(y[i], InverseRoot5, a.set ? 0.f : v[i]);
    } else if (landing) {
      open(take(at(a.landed_partial, row * RowHalf + half)), v);
    } else {
      const int64_t token = static_cast<const int32_t*>(a.token)[in_chunk];
      const int c = warp * OfWarp / TableColumns;  // three warps a card's table
      open(take(at(a.table[c], (token - c) * TableColumns * 2 + half)), v);
    }
    put_floats(at(a.partial, row * RowFloat + whole), v);
    if (a.feature) put(at(a.feature, row * RowHalf + half), shut(v));
    if (a.feature_sum) {
      float f[Mine];
      if (landing && a.landed_sum) open(take(at(a.landed_sum, row * RowHalf + half)), f);
      else if (!a.tap_first) take_floats(at(a.feature_sum, row * RowFloat + whole), f);
      else
#pragma unroll
        for (int i = 0; i < Mine; ++i) f[i] = 0;
#pragma unroll
      for (int i = 0; i < Mine; ++i) f[i] = fmaf(a.tap, v[i], f[i]);
      put_floats(at(a.feature_sum, row * RowFloat + whole), f);
    }

    if constexpr (Q > 0) {
      float halved[Pairs], running[2], mix[Own ? Own : 1][Mine], limit[Own ? Own : 1], query[Mine];
      // A later query's product with one row n, whole over this thread's channels; with its neighbour it goes into one register.
      auto later = [&](int j, const float(&n)[Mine]) {
#pragma unroll
        for (int m = 0; m < M; ++m) {
          if (M > 1) asm volatile("" ::: "memory");  // two queries are read again for every block: there are no 24 registers to keep them
          take_floats(queries + (Own + m) * RowFloat + whole, query);
          float t = query[0] * n[0];
#pragma unroll
          for (int i = 1; i < Mine; ++i) t = fmaf(query[i], n[i], t);
          const int place = Later + j * M + m;
          running[place % 2] = t;
          if (place % 2 || place == Sums - 1) halved[place / 2] = halve(running[0], place % 2 ? running[1] : 0.f, 1);
        }
      };
      // The completed blocks, each into the mix of every query and into the products with the later ones.
      if constexpr (J > 0) {
        const char* ahead[Own];
#pragma unroll
        for (int q = 0; q < Own; ++q) {
          ahead[q] = at(a.ahead, (int64_t{a.place[q]} * job.own + row) * INKLING2_AHEAD_ROW);
#pragma unroll
          for (int i = 0; i < Mine; ++i) mix[q][i] = 0;
        }
        if constexpr (M == 0) {  // the same work for every block: one piece of program goes round
          float weight[Own];
#pragma unroll
          for (int q = 0; q < Own; ++q) {
            const float2 w = *reinterpret_cast<const float2*>(ahead[q]);
            limit[q] = w.x, weight[q] = w.y;
          }
#pragma unroll 1
          for (int j = 0; j < J; ++j) {
            const Packed now = flying[0];
#pragma unroll
            for (int f = 0; f + 1 < Flying; ++f) flying[f] = flying[f + 1];
            if (j + Flying < J) flying[Flying - 1] = take(at(blocks, (j + Flying) * block_bytes + row * RowHalf + half));
            if (landing) put(at(a.blocks, j * block_bytes + row * RowHalf + half), now);
            float n[Mine];
            open(now, n);
#pragma unroll
            for (int q = 0; q < Own; ++q) {
              const float w = BREAK == 4 && j == J - 1 ? 0.f : weight[q];
              weight[q] = *reinterpret_cast<const float*>(ahead[q] + (j + 2) * 4);  // the next block's; behind the last one lies nothing of use
#pragma unroll
              for (int i = 0; i < Mine; ++i) mix[q][i] = fmaf(w, n[i], mix[q][i]);
            }
          }
        } else {
          float4 weight[Own];
#pragma unroll
          for (int j = 0; j < J; ++j) {
            if (j == 0 || j % 4 == 3)
#pragma unroll
              for (int q = 0; q < Own; ++q) weight[q] = *reinterpret_cast<const float4*>(ahead[q] + (j + 1) / 4 * 16);
            if (j == 0)
#pragma unroll
              for (int q = 0; q < Own; ++q) limit[q] = weight[q].x;
            const Packed now = flying[j % Flying];
            if (j + Flying < J) flying[j % Flying] = take(at(blocks, (j + Flying) * block_bytes + row * RowHalf + half));
            if (landing) put(at(a.blocks, j * block_bytes + row * RowHalf + half), now);
            float n[Mine];
            open(now, n);
#pragma unroll
            for (int q = 0; q < Own; ++q) {
              const float w = BREAK == 4 && j == J - 1 ? 0.f : j % 4 == 0 ? weight[q].y : j % 4 == 1 ? weight[q].z : j % 4 == 2 ? weight[q].w : weight[q].x;
#pragma unroll
              for (int i = 0; i < Mine; ++i) mix[q][i] = fmaf(w, n[i], mix[q][i]);
            }
            later(j, n);
          }
        }
      }
      float own[Later];
      own[0] = v[0] * v[0];
#pragma unroll
      for (int i = 1; i < Mine; ++i) own[0] = fmaf(v[i], v[i], own[0]);
#pragma unroll
      for (int q = 0; q < Own; ++q) {
        take_floats(queries + q * RowFloat + whole, query);
        float sq = query[0] * v[0], sp = mix[q][0] * v[0], pp = mix[q][0] * mix[q][0];
#pragma unroll
        for (int i = 1; i < Mine; ++i) sq = fmaf(query[i], v[i], sq), sp = fmaf(mix[q][i], v[i], sp), pp = fmaf(mix[q][i], mix[q][i], pp);
        own[1 + 3 * q] = sq, own[2 + 3 * q] = sp, own[3 + 3 * q] = BREAK == 5 && warp == Warps - 1 ? 0.f : pp;
      }
#pragma unroll
      for (int i = 0; i + 1 < Later; i += 2) halved[i / 2] = halve(own[i], own[i + 1], 1);
      if (Later % 2) {
        if (M) running[0] = own[Later - 1];  // it shares a register with the first later product
        else halved[Later / 2] = halve(own[Later - 1], 0.f, 1);
      }
      later(J, v);  // if the partial sum becomes a completed block, a later query meets it as one
      if constexpr (Sums > 1) fold<Pairs, 2>(halved);
      else fold<1>(halved);

      const float sum = over_warps(halved[0], room + (row & 1) * Threads);
      const float square = from(sum, 0), scale = inverse_root(square * InverseH + Eps);
      float line[Mine];
      if (a.block) {
#pragma unroll
        for (int i = 0; i < Mine; ++i) line[i] = v[i] * scale;
        put(at(a.block, row * RowHalf + half), shut(line));
      }
#pragma unroll
      for (int q = 0; q < Q; ++q) {
        float theirs = 0, mine = scale;  // what the completed blocks' mix and the partial sum are multiplied with
        if constexpr (J > 0) {
          const float e = from(sum, 1 + 3 * q) * scale * InverseRootH - limit[q], g = power(-fabsf(e)), r = inverse(1.f + g);
          const float b = (e > 0 ? g : 1.f) * r, p = (e > 0 ? 1.f : g) * r * scale;
          const float all = b * b * from(sum, 3 + 3 * q) + 2.f * b * p * from(sum, 2 + 3 * q) + p * p * square;
          const float f = inverse_root(all * InverseH + Eps);
          theirs = b * f, mine = p * f;
        }
        open_upper(Near ? take(norms + q * RowHalf + half) : take(weights + (Taps + q) * RowHalf + half), line);
        const int from_query = BREAK == 10 ? 0 : q;
#pragma unroll
        for (int i = 0; i < Mine; ++i) line[i] = (J ? fmaf(mix[J ? from_query : 0][i], theirs, v[i] * mine) : v[i] * mine) * line[i];
        const Packed x = shut(line);
        const int64_t place = q * job.far + row * RowHalf + half;
        if (a.everywhere) {
#pragma unroll
          for (int c = 0; c < four::Cards; ++c) put(at(a.x[c], place), x);
        } else {
          put(at(a.x[self], place), x);
        }
      }
      if constexpr (M > 0) {  // one warp a later query: how much each completed block weighs among them, and the logarithm of their sum
        constexpr int Known = J < 8 ? J + 1 : 8;
        const int known = J + (a.block && BREAK != 11), m = warp < M ? warp : 0;
        float g[8] = {}, most = 0, all = 0;
#pragma unroll
        for (int j = 0; j < Known; ++j) {
          g[j] = from(sum, Later + j * M + m) * InverseRootH * (j == J ? scale : 1.f);
          if (j < known) most = j ? fmaxf(most, g[j]) : g[j];
        }
#pragma unroll
        for (int j = 0; j < Known; ++j) g[j] = j < known ? power(g[j] - most) : 0.f, all += g[j];
        const float part = inverse(all), limit_ = most + (BREAK == 12 ? 0.f : logarithm(all));
        const float4 words = lane == 0 ? make_float4(limit_, g[0] * part, g[1] * part, g[2] * part) : lane == 1 ? make_float4(g[3] * part, g[4] * part, g[5] * part, g[6] * part) : make_float4(g[7] * part, 0, 0, 0);
        if (warp < M && lane < 3) *reinterpret_cast<float4*>(at(a.ahead, (int64_t{a.next_place[warp]} * job.own + row) * INKLING2_AHEAD_ROW + lane * 16)) = words;
      }
    }
  }

  // The last block to end tells the others that this card's rows lie in their memory, and waits for theirs.
  __syncthreads();
  if (thread) return;
  four::fence();
  if (atomicInc(&flags(self)->done, gridDim.x - 1) != gridDim.x - 1) return;
  four::fence();
#pragma unroll
  for (int c = 0; c < four::Cards; ++c) four::raise(&flags(c)->landed[self], call);
  if (a.alone || BREAK == 9) return;
  if (const uint32_t who = four::await(flags(self)->landed, call, 15u, clock64() + a.limit)) four::report(static_cast<four::Late*>(a.late), who, 2, call);
}

// The launches that schedule.py knows, and no others. FEW builds a handful for the spoiled libraries.
constexpr bool built(int j, int q, int m) {
#ifdef FEW
  if (j != 0 && j != 2) return false;
#endif
  return j == 0 ? q == m && q < 2 : (q == 1 && (m == 1 || m == 2 || (m == 0 && j == MaxBlocks))) || (q == 3 && m == 0);
}
// Calls `what` with every form that is built, until one returns true.
template <int I = 0, class What>
bool among_forms(const What& what) {
  if constexpr (I == (MaxBlocks + 1) * 4 * 3) return false;
  else {
    constexpr int J = I / 12, Q = I / 3 % 4, M = I % 3;
    if constexpr (built(J, Q, M))
      if (what(std::integral_constant<int, J>{}, std::integral_constant<int, Q>{}, std::integral_constant<int, M>{})) return true;
    return among_forms<I + 1>(what);
  }
}
template <int J, int Q, int M>
constexpr size_t shared_bytes() {
  constexpr int Queries = (J ? Q : 0) + M;
  constexpr size_t bytes = Taps * RowHalf + Queries * RowFloat + (Queries < 3 ? Q : 0) * RowHalf + 2 * Threads * sizeof(float) + 16;
  static_assert(bytes <= 96 * 1024);
  return bytes;
}
// Also what loads a form into the current card's memory, if it is not there yet.
template <int J, int Q, int M>
cudaError_t reserve() { return cudaFuncSetAttribute(move<J, Q, M>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(shared_bytes<J, Q, M>())); }

bool even(const void* p, bool needed = true) { return p ? reinterpret_cast<uintptr_t>(p) % 16 == 0 : !needed; }
bool sound(const inkling2_read_move_args& a) {
  const bool x = a.queries > 0, sums = a.from == INKLING2_FROM_PARTS, landing = a.from == INKLING2_FROM_LANDING, tokens = a.from == INKLING2_FROM_TOKENS;
  if (a.rows < 64 || a.rows > 4096 || a.rows % 64 || a.history_bytes < 0 || a.history_bytes % 16) return false;
  if (a.self < 0 || a.self > 3 || a.number < 0 || a.number > 127 || a.done < 0 || a.done > MaxBlocks || !(sums || landing || tokens)) return false;
  if (a.grid < 0 || a.grid > Grid || a.grid > a.rows / 4 || a.limit <= 0) return false;
  if (!x && (!sums || a.done || a.block)) return false;  // a completed block needs the row's square, which a launch without a mix does not make
  if (tokens && a.done) return false;
  for (int q = 0; q < a.queries; ++q)
    if (a.done && (a.place[q] < 0 || a.place[q] >= INKLING2_AHEAD_PLACES)) return false;
  for (int m = 0; m < a.next; ++m)
    if (m > 1 || a.next_place[m] < 0 || a.next_place[m] >= INKLING2_AHEAD_PLACES) return false;
  if (!even(a.head) || !even(a.weights) || !even(a.partial) || !even(a.blocks, a.done) || !even(a.block, false) || !even(a.ahead, x) || !even(a.late)) return false;
  if (!even(a.feature, false) || !even(a.feature_sum, false) || !even(a.hold, sums && a.self == 0)) return false;
  if (!even(a.landed_partial, landing) || !even(a.landed_blocks, landing && a.done) || !even(a.landed_sum, false) || !even(a.token, tokens)) return false;
  for (int c = 0; c < 4; ++c) {
    if (!even(a.flags[c]) || !even(a.x[c], x && (a.everywhere || c == a.self)) || !even(a.table[c], tokens)) return false;
    if (!even(a.part[c], sums) || !even(a.edge[c], sums && a.self > 0) || !even(a.history[c], sums)) return false;
  }
  return true;
}

__global__ void pack_upper(const uint32_t* from, uint32_t* to, int pairs, uint32_t* wrong) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < pairs; i += gridDim.x * blockDim.x) {
    const uint32_t low = from[2 * i], high = from[2 * i + 1];
    if ((low | high) & 0xffffu) atomicAdd(wrong, 1u);
    to[i] = low >> 16 | (high & 0xffff0000u);
  }
}
}  // namespace

extern "C" int64_t inkling2_read_move_flags_bytes(void) { return sizeof(four::Flags); }
extern "C" int64_t inkling2_read_move_ahead_bytes(int rows) { return int64_t{rows / 4} * INKLING2_AHEAD_PLACES * INKLING2_AHEAD_ROW; }
extern "C" int64_t inkling2_read_move_weights_bytes(int queries, int next) { return weights_bytes(queries, next); }

extern "C" int inkling2_read_move_prepare(const void* taps, const void* queries, const void* norms, int n, const void* const later[2], int next, void* weights, void* stream_) {
  const cudaStream_t stream = static_cast<cudaStream_t>(stream_);
  if (!even(taps, false) || !even(queries, false) || !even(norms, n > 0) || !even(weights) || (n != 0 && n != 1 && n != 3) || next < 0 || next > 2) return cudaErrorInvalidValue;
  for (int m = 0; m < next; ++m)
    if (!even(later[m])) return cudaErrorInvalidValue;
  char* const to = static_cast<char*>(weights);
  uint32_t *wrong, count = 0;
  if (const cudaError_t code = cudaMalloc(&wrong, sizeof count)) return code;
  cudaMemsetAsync(wrong, 0, sizeof count, stream);
  cudaMemsetAsync(to, 0, weights_bytes(n, next), stream);
  if (taps) pack_upper<<<16, 256, 0, stream>>>(static_cast<const uint32_t*>(taps), reinterpret_cast<uint32_t*>(to), Taps * Hidden / 2, wrong);
  if (n) pack_upper<<<16, 256, 0, stream>>>(static_cast<const uint32_t*>(norms), reinterpret_cast<uint32_t*>(to + Taps * RowHalf), n * Hidden / 2, wrong);
  if (n && queries) cudaMemcpyAsync(to + (Taps + n) * RowHalf, queries, n * RowFloat, cudaMemcpyDeviceToDevice, stream);
  for (int m = 0; m < next; ++m) cudaMemcpyAsync(to + (Taps + n) * RowHalf + (n + m) * RowFloat, later[m], RowFloat, cudaMemcpyDeviceToDevice, stream);
  cudaMemcpyAsync(&count, wrong, sizeof count, cudaMemcpyDeviceToHost, stream);
  cudaStreamSynchronize(stream);
  cudaFree(wrong);
  if (const cudaError_t code = cudaGetLastError()) return code;
  return count ? cudaErrorInvalidValue : cudaSuccess;  // a tap or a norm that is not a BF16 number would be cut
}

extern "C" int inkling2_read_move(const inkling2_read_move_args* args, void* stream) {
  if (!args || !sound(*args)) return cudaErrorInvalidValue;
  Job job{*args, args->rows / 4, args->everywhere ? args->rows * RowHalf : args->rows / 4 * RowHalf};
  const int grid = args->grid ? args->grid : job.own < Grid ? job.own : Grid;
  if (args->everywhere)
    for (void*& x : job.a.x) x = static_cast<char*>(x) + args->self * job.own * RowHalf;
  cudaError_t code = cudaErrorInvalidValue;  // a form that no launch of the schedule needs
  among_forms([&](auto j, auto q, auto m) {
    if (args->done != j || args->queries != q || args->next != m) return false;
    code = reserve<j, q, m>();
    if (!code) {
      move<j, q, m><<<grid, Threads, shared_bytes<j, q, m>(), static_cast<cudaStream_t>(stream)>>>(job);
      code = cudaGetLastError();
    }
    return true;
  });
  return code;
}

extern "C" int inkling2_read_move_load(void) {
  cudaError_t code = cudaSuccess;
  among_forms([&](auto j, auto q, auto m) { return (code = reserve<j, q, m>()) != cudaSuccess; });
  return code;
}
