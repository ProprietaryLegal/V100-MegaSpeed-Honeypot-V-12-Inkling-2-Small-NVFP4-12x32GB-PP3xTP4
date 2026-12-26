// SPDX-License-Identifier: Apache-2.0
// One half of a layer ends and the next begins, one launch, the same bits on all four cards of a board:
//   the four cards' parts are added; the sum's convolution with the three rows before joins the partial sum; the mix of the partial and the
//   completed blocks, normed, is the next multiply's input (three inputs before a global layer).
// README.md: contract, tests, what was tried. The mailbox with its two epochs is that of decode/kernels/v41slim/slim_settle.cu.
//
// 72 blocks have 64 channels each of all eight rows, a warp one row, a lane two channels: the convolution never leaves the block.
// What crosses blocks is one exchange. With n = s / rms(s) the normalized partial and P = sum_j w_j n_j over the completed blocks, the mixed row is
// (P + u s) / (sum w + t): t = exp(score of n - top), u = t / rms(s). The four sums s.s, s.q, s.P, P.P over a row's channels give rms(s), t, and the mixed
// row's own rms. The weights w_j do not depend on this half of the layer: the launch before has made their scores.
// So this launch makes the scores for the next one: every block adds n_j . q' over its channels beside its other work, and eight more blocks, one a row, for which
// the card has room anyway, add those up. It also fetches the three rows before for the next convolution, whose address depends on the conversation.
//
// The exchange: each block puts its sums of a row into slots that held 0x7f7f7f7f; whoever needs them reads all slots of the row until none is left and adds them
// in an order that is the same everywhere. Nobody empties what others may still read: the next launch does. So there are two sets of slots, and a word a block in
// card memory says whose turn it is. No fence is needed: every word shows by itself whether it has come.
#include <cuda_runtime.h>

#include "inkling2_abi.h"
#include "inkling2_settle.h"
#include "volta.cuh"

#ifndef BREAK  // 1 to 13: builds that must fail the test
#define BREAK 0
#endif

namespace {
using namespace volta;
constexpr int Rows = ink::Rows, Cards = ink::Cards, Pairs = ink::Hidden / 2, Chunks = Pairs / 32, Lags = ink::Taps - 1, Asks = 3, Most = ink::MaxBlocks;
constexpr int Threads = Rows * 32, Blocks = Chunks + Rows, Fetchers = Rows - Lags;  // warps Fetchers to 7 fetch the next convolution's rows
constexpr float Mean = 1.f / ink::Hidden, Eps = 1e-6f, Log2e = 1.44269504f, Full = 1e30f, Hole = 1e38f;  // sums stay below Full; an empty slot reads 3.4e38
static_assert(Chunks == 72 && Most == 8 && ink::History % 32 == 0);

struct Meet {
  uint32_t turn[Blocks];  // bit 0: the set of slots this block uses in this launch
  uint32_t pad[16];
  float sum[2][Asks][Rows][Chunks][4];    // [set]: s.s, s.q, s.P, P.P over a block's channels
  float next[2][Asks][Rows][Chunks][Most];  // n_j . q'; at the place of the block that is being completed: s . q'
};
static_assert(offsetof(Meet, sum) == 384);

struct Args {
  ink::Round* round;
  uint32_t* from[Cards];  // where card c's part lies: this epoch's mail, `part` for this card itself
  const float4 *table, *next_table;  // [72 chunks][2 + asks][32 lanes]
  const uint32_t* before;
  char* history;
  const char* next_history;
  uint32_t* next_before;
  int64_t slot_bytes;
  float2* partial;
  uint32_t* blocks;
  uint32_t* tap;
  const float* scores;
  float* next_scores;
  uint32_t* x;
  Meet* meet;
  uint32_t* status;
  int64_t limit;
  int32_t asks, next_asks, set, done, keep;
};

// Which cards' words still hold 0x7f7f in a half.
__device__ __forceinline__ uint32_t missing(const uint32_t (&p)[Cards]) {
  uint32_t gone = 0;
#pragma unroll
  for (int c = 0; c < Cards; ++c) {
    const uint32_t t = p[c] ^ ink::Empty;
    if ((t - 0x00010001u) & ~t & 0x80008000u) gone |= 1u << c;
  }
  return gone;
}
// True when a wait has lasted too long; then the caller goes on and the card does nothing more in this round. Blocks wait for each other a quarter longer than for the
// letters: when a letter is missing, those who read letters say so, go on and leave their sums, and nobody who waits for those sums overwrites the cause.
constexpr uint32_t Inside = 0x100;  // and above: a wait for blocks of this card
// Always inlined: as a function of its own it had the deadline by address, so by the stack, 24 bytes a thread, and a program with a stack costs its launch 1 to 3 us (MEASURED, eight-card build, mix).
__device__ __forceinline__ bool given_up(const Args& a, int64_t& until, uint32_t what) {
  const int64_t now = clock64();
  if (!until) until = now + a.limit + (what >= Inside ? a.limit >> 2 : 0);
  if (now <= until) return false;
  post(a.status, 0x5E770000u | what);
  post(reinterpret_cast<uint32_t*>(&a.round->live), 0);
  return true;
}
__device__ __forceinline__ float bounded(float v) { return fmaxf(fminf(v, Full), -Full); }
__device__ __forceinline__ bool empty(float sum) { return sum >= Hole; }

// One row's scores for the next launch: 72 blocks' eight sums, read until all are there. One warp.
__device__ __forceinline__ void score(const Args& a, int row) {
  const int lane = threadIdx.x;
  if (lane >= 32) return;
  const int live = a.round->live;
  uint32_t* mine = &a.meet->turn[Chunks + row];
  const uint32_t turn = *mine & 1;
  if (!live) return;
  if (lane == 0) post(mine, turn ^ 1);
  if (row >= live) return;
  int64_t until = 0;
  float inverse = 1.f;
  if (a.keep && BREAK != 12) {
    const float4* slot = reinterpret_cast<const float4*>(a.meet->sum[turn][0][row]) + lane;
    float s;
    do {
      s = fresh(slot).x + fresh(slot + 32).x;
      if (lane < Chunks - 64) s += fresh(slot + 64).x;
    } while (empty(s) && !given_up(a, until, 2 * Inside));
    float v[1] = {s};
    over_warp(v);
    inverse = one_over_root(fmaf(v[0], Mean, Eps));
  }
#pragma unroll 1
  for (int q = 0; q < a.next_asks; ++q) {
    const float4* half = reinterpret_cast<const float4*>(a.meet->next[turn][q][row]) + lane;  // even lanes: blocks 0 to 3, odd ones 4 to 7
    float v[4];
    do {
      const float4 c0 = fresh(half), c1 = fresh(half + 32), c2 = fresh(half + 64), c3 = fresh(half + 96);
      float4 c4 = {};
      if (lane < 2 * Chunks - 128) c4 = fresh(half + 128);
      v[0] = c0.x + c1.x + c2.x + c3.x + c4.x, v[1] = c0.y + c1.y + c2.y + c3.y + c4.y;
      v[2] = c0.z + c1.z + c2.z + c3.z + c4.z, v[3] = c0.w + c1.w + c2.w + c3.w + c4.w;
    } while (empty(v[0] + v[1] + v[2] + v[3]) && !given_up(a, until, 2 * Inside));
    over_warp<4, 2>(v);
    if (lane < 2) {
      const int fresh_one = a.keep ? a.done - 4 * lane : -1;
      float* to = a.next_scores + (q * Rows + row) * Most + 4 * lane;
#pragma unroll
      for (int j = 0; j < 4; ++j) to[j] = j == fresh_one ? v[j] * inverse : v[j];
    }
  }
}

__global__ void __launch_bounds__(Threads, 1) settle(const __grid_constant__ Args a) {
  const int lane = threadIdx.x & 31, row = threadIdx.x >> 5, chunk = blockIdx.x;
  if (chunk >= Chunks) return score(a, chunk - Chunks);
  const int at = chunk * 32 + lane, word = row * Pairs + at;
  __shared__ uint32_t lines[Lags + Rows][32];  // the sums before the convolution: rows -3 to 7

  // Everything whose place is known is asked for at once, the letters first.
  uint32_t p[Cards], old[Most];
  float4 ask[Asks];
  float2 next_ask[Asks];
  float key[Asks];
#pragma unroll
  for (int c = 0; c < Cards; ++c) p[c] = fresh(a.from[c] + word);
  const int4 head = *reinterpret_cast<const int4*>(a.round);  // step, slot, pos, live
  const uint32_t turn = a.meet->turn[chunk] & 1;
  const float4 *constant = a.table + chunk * (2 + a.asks) * 32 + lane, *next = a.next_table + (chunk * (2 + a.next_asks) + 2) * 32 + lane;
  const float4 near = constant[0], far = constant[32];  // lags 0 and 1, lags 2 and 3, two channels each
  float2 s = make_float2(0.f, 0.f);
  if (BREAK == 5 || !a.set) s = a.partial[word];
#pragma unroll
  for (int q = 0; q < Asks; ++q) {
    ask[q] = {}, next_ask[q] = {}, key[q] = -Full;
    if (q < a.asks) {
      ask[q] = constant[64 + q * 32];  // the query, the norm
      if ((lane & 7) < a.done) key[q] = a.scores[(q * Rows + row) * Most + (lane & 7)];
    }
    if (q < a.next_asks) next_ask[q] = *reinterpret_cast<const float2*>(next + q * 32);
  }
#pragma unroll
  for (int j = 0; j < Most; ++j) old[j] = j < a.done ? a.blocks[j * Rows * Pairs + word] : 0;
  uint32_t was = 0;
  if (row < Lags) was = a.before[word];
  const int live = head.w;
  if (!live) return;

  // The other set of slots is emptied for the next launch, whatever rows it had.
  const float none = __uint_as_float(ink::Empty);
  if (BREAK != 10) {
    if (lane < Asks) post(reinterpret_cast<float4*>(a.meet->sum[turn ^ 1][lane][row][chunk]), none, none, none, none);
    if (lane < 2 * Asks) post(reinterpret_cast<float4*>(a.meet->next[turn ^ 1][lane >> 1][row][chunk]) + (lane & 1), none, none, none, none);
  }
  uint32_t ahead = 0;
  if (row >= Fetchers && a.next_asks && a.next_history) {
    const int past = head.z - Rows + row;
    if (past >= 0 || BREAK == 11) ahead = reinterpret_cast<const uint32_t*>(a.next_history + head.y * a.slot_bytes)[(past & (ink::History - 1)) * Pairs + at];
  }

  int64_t until = 0, inside = 0;
  float2 y = {}, m[Asks], n[Most];
  float top[Asks], total[Asks];
  const bool alive = row < live;
  if (alive) {
    // the completed blocks' share of the mix
#pragma unroll
    for (int j = 0; j < Most; ++j) n[j] = floats(old[j]);
#pragma unroll
    for (int q = 0; q < Asks; ++q) {
      m[q] = {}, top[q] = key[q];
      if (q >= a.asks) continue;
#pragma unroll
      for (int apart = 4; apart; apart >>= 1) top[q] = fmaxf(top[q], swap(top[q], apart));
      const float w = (BREAK == 6 && (lane & 7) == a.done - 1 && a.done > 1) ? 0.f : two_to((key[q] - top[q]) * Log2e);
      total[q] = w;
#pragma unroll
      for (int apart = 4; apart; apart >>= 1) total[q] += swap(total[q], apart);
#pragma unroll
      for (int j = 0; j < Most; ++j) {
        const float one = from_lane(w, j);
        m[q].x = fmaf(one, n[j].x, m[q].x), m[q].y = fmaf(one, n[j].y, m[q].y);
      }
    }
    while (true) {
      const float2 b = floats(p[0]), f1 = floats(p[1]), f2 = floats(p[2]), f3 = floats(p[3]);
      y = make_float2(b.x + f1.x + f2.x + f3.x, b.y + f1.y + f2.y + f3.y);
      const float both = y.x + y.y;
      if (both == both) break;  // 0x7f7f is a NaN: no NaN, nothing missing
      const uint32_t gone = missing(p);
      if (!gone || given_up(a, until, gone)) break;
#pragma unroll
      for (int c = 0; c < Cards; ++c) p[c] = fresh(a.from[c] + word);
    }
#pragma unroll
    for (int c = 0; c < Cards - (BREAK == 7); ++c) post(a.from[c] + word, ink::Empty);
    const uint32_t line = halves(y.x, y.y);
    lines[Lags + row][lane] = line;
    reinterpret_cast<uint32_t*>(a.history + head.y * a.slot_bytes)[((head.z + row + (BREAK == 3)) & (ink::History - 1)) * Pairs + at] = line;
  }
  if (row < Lags) lines[row][lane] = was;
  __syncthreads();

  if (alive) {
    const float2 y1 = floats(lines[Lags - 1 + row][lane]), y2 = floats(lines[Lags - 2 + row - (BREAK == 2)][lane]), y3 = floats(lines[Lags - 3 + row][lane]);
    s.x = fmaf(near.x, y.x, fmaf(near.z, y1.x, fmaf(far.x, y2.x, fmaf(far.z, y3.x, s.x))));
    s.y = fmaf(near.y, y.y, fmaf(near.w, y1.y, fmaf(far.y, y2.y, fmaf(far.w, y3.y, s.y))));
    a.partial[word] = s;
    if (a.tap) a.tap[word] = halves(s.x, s.y);
#pragma unroll
    for (int q = 0; q < Asks; ++q)
      if (q < a.asks) {
        const float v = one_of<4>({fmaf(s.x, s.x, s.y * s.y), fmaf(s.x, ask[q].x, s.y * ask[q].y), fmaf(s.x, m[q].x, s.y * m[q].y), fmaf(m[q].x, m[q].x, m[q].y * m[q].y)}, lane);
        if (lane < 4) post(a.meet->sum[turn][q][row][chunk] + lane, bounded(v));
      }
#pragma unroll
    for (int q = 0; q < Asks; ++q)
      if (q < a.next_asks) {
        Many<Most> d;
#pragma unroll
        for (int j = 0; j < Most; ++j) {
          const float2 of = a.keep && j == a.done ? s : n[j];
          d.v[j] = fmaf(of.x, next_ask[q].x, of.y * next_ask[q].y);
        }
        const float v = one_of<Most>(d, lane);
        if (lane < Most) post(a.meet->next[turn][q][row][chunk] + lane, bounded(v));
      }
  }
  if (row >= Fetchers && a.next_asks && a.next_history) a.next_before[(row - Fetchers) * Pairs + at] = ahead;
  if (alive) {
#pragma unroll
    for (int q = 0; q < Asks; ++q)
      if (q < a.asks) {
        const float4* slot = reinterpret_cast<const float4*>(a.meet->sum[turn][q][row]) + lane;
        float v[4];
        do {
          const float4 c0 = fresh(slot), c1 = fresh(slot + 32);
          float4 c2 = {};
          if (lane < Chunks - 64 - (BREAK == 4)) c2 = fresh(slot + 64);
          v[0] = c0.x + c1.x + c2.x, v[1] = c0.y + c1.y + c2.y, v[2] = c0.z + c1.z + c2.z, v[3] = c0.w + c1.w + c2.w;
        } while (empty(v[0] + v[1] + v[2] + v[3]) && !given_up(a, inside, Inside));
        over_warp(v);
        const float inverse = one_over_root(fmaf(v[0], Mean, Eps));
        const float t = two_to(fminf(fmaxf(v[1] * inverse - top[q], -80.f), 80.f) * Log2e);
        const float u = t * inverse, share = one_over(total[q] + t);
        const float square = fmaf(u, fmaf(u, v[0], 2.f * v[2]), v[3]) * Mean;
        const float scale = share * one_over_root(fmaf(share * share, square, Eps));
        a.x[(q - (BREAK == 8 && q == 2)) * Rows * Pairs + word] = halves(fmaf(u, s.x, m[q].x) * scale * ask[q].z, fmaf(u, s.y, m[q].y) * scale * ask[q].w);
        if (q == 0 && a.keep) a.blocks[a.done * Rows * Pairs + word] = BREAK == 9 ? halves(s.x, s.y) : halves(s.x * inverse, s.y * inverse);
      }
  }
#if BREAK == 13
  if (row == live) a.x[word] = 0;
#endif
  if (row == 0 && lane == 0) post(&a.meet->turn[chunk], turn ^ 1);
}

struct PrepareArgs {
  const float *taps, *query, *norm;
  float4* table;
  int32_t asks;
};
__global__ void prepare(const PrepareArgs a) {
  const int pair = blockIdx.x * 256 + threadIdx.x, chunk = pair / 32, lane = pair % 32;
  float4* to = a.table + chunk * (2 + a.asks) * 32 + lane;
  const double root = 1. / sqrt(double(ink::Taps + 1)), wide = 1. / sqrt(double(ink::Hidden));
  auto tap = [&](int lag, int i) { return float((a.taps[lag * ink::Hidden + 2 * pair + i] + (lag == 0 ? 1. : 0.)) * root); };
  to[0] = make_float4(tap(0, 0), tap(0, 1), tap(1, 0), tap(1, 1));
  to[32] = make_float4(tap(2, 0), tap(2, 1), tap(3, 0), tap(3, 1));
  for (int q = 0; q < a.asks; ++q) {
    const float *query = a.query + q * ink::Hidden + 2 * pair, *norm = a.norm + q * ink::Hidden + 2 * pair;
    to[64 + q * 32] = make_float4(float(query[0] * wide), float(query[1] * wide), norm[0], norm[1]);
  }
}

bool even(const void* p, int n = 16) { return p && reinterpret_cast<uintptr_t>(p) % n == 0; }
bool count(int32_t asks) { return asks == 1 || asks == Asks; }
}  // namespace

extern "C" int64_t inkling2_settle_table_bytes(int32_t asks) { return count(asks) ? int64_t(Chunks) * (2 + asks) * 32 * int64_t(sizeof(float4)) : -1; }
extern "C" int64_t inkling2_settle_meet_bytes(void) { return sizeof(Meet); }

extern "C" int inkling2_settle_prepare(const InkSettlePrepare* a, cudaStream_t stream) {
  if (!a || !even(a->taps, 4) || !even(a->query, 4) || !even(a->norm, 4) || !even(a->table) || !count(a->asks)) return cudaErrorInvalidValue;
  prepare<<<Pairs / 256, 256, 0, stream>>>(PrepareArgs{a->taps, a->query, a->norm, static_cast<float4*>(a->table), a->asks});
  return cudaGetLastError();
}

extern "C" int inkling2_settle(const InkSettle* a, cudaStream_t stream) {
  if (!a || !even(a->round) || !even(a->mail) || !even(a->part) || a->card < 0 || a->card >= Cards || !count(a->asks) || !even(a->table) || !even(a->before) || !even(a->history) ||
      a->slot_bytes < 0 || a->slot_bytes % 16 || !even(a->partial) || a->done < 1 || a->done > Most || (a->keep && (a->done == Most || a->asks != 1)) || !even(a->blocks) ||
      (a->tap && !even(a->tap)) || !even(a->scores) || !even(a->x) || !even(a->meet) || !even(a->status, 4) || a->limit <= 0)
    return cudaErrorInvalidValue;
  if (a->next_asks && (!count(a->next_asks) || !even(a->next_table) || !even(a->next_scores) || (a->next_history && (!even(a->next_history) || !even(a->next_before))))) return cudaErrorInvalidValue;
  Args k{};
  k.round = static_cast<ink::Round*>(a->round);
  for (int c = 0; c < Cards; ++c) {
    const int s = BREAK == 1 ? (c + a->card) % Cards : c;
    k.from[c] = s == a->card ? static_cast<uint32_t*>(a->part) : static_cast<uint32_t*>(a->mail) + s * Rows * Pairs;
  }
  k.table = static_cast<const float4*>(a->table), k.next_table = static_cast<const float4*>(a->next_table);
  k.before = static_cast<const uint32_t*>(a->before), k.next_before = static_cast<uint32_t*>(a->next_before);
  k.history = static_cast<char*>(a->history), k.next_history = static_cast<const char*>(a->next_history), k.slot_bytes = a->slot_bytes;
  k.partial = static_cast<float2*>(a->partial), k.blocks = static_cast<uint32_t*>(a->blocks), k.tap = static_cast<uint32_t*>(a->tap);
  k.scores = a->scores, k.next_scores = a->next_scores, k.x = static_cast<uint32_t*>(a->x), k.meet = static_cast<Meet*>(a->meet), k.status = a->status, k.limit = a->limit;
  k.asks = a->asks, k.next_asks = a->next_asks, k.set = a->set, k.done = a->done, k.keep = a->keep;
  settle<<<Blocks, Threads, 0, stream>>>(k);
  return cudaGetLastError();
}
