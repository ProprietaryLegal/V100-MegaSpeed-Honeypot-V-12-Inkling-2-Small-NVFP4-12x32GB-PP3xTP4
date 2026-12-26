// SPDX-License-Identifier: Apache-2.0
// A board's edges: start (tokens to the input of layer 0), send and take (a round's state from one board to the next). README.md: contract, tests, what was tried.
//
// send: a card writes its quarter of the channels of everything that travels, for the live rows, into a place its partner on the next board reads: pinned host memory, or the
// partner's own memory where both hang under one PCIe switch. take: the partner takes each strip as it lands, keeps it, passes it to its three neighbours over NVLink and takes
// theirs. Every strip has a flag, the number of the hand-over, raised after its bytes, behind a fence, and read by a load that acquires. The way of both is that of
// links/kernels/v41lk23/v41lk23_hop.cu.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "inkling2_abi.h"
#include "inkling2_hop.h"

#ifndef BREAK  // 1 to 15: builds that must fail the test
#define BREAK 0
#endif

namespace {
constexpr int Rows = ink::Rows, Cards = ink::Cards, Lags = ink::Taps - 1, Quarter = ink::Hidden / Cards;
constexpr int Unit = 16, Threads = Quarter * 2 / Unit, Strip = Threads * Unit;  // a strip: one row's quarter in FP16, 2,304 bytes, 144 threads of 16
constexpr int Strips = 3 + 2 + ink::MaxBlocks + ink::Features - 1, Tiles = Rows * Strips;  // a row's most: three inputs, the partial (FP32: two strips), blocks, features
constexpr int Places = 8, Relays = 2, Starts = 64;
constexpr uint32_t Numbers = 0x7fffffffu;  // card 0's word on a round: its number, and below it whether it is dead
constexpr float Mean = 1.f / ink::Hidden, Eps = 1e-6f;
static_assert(Threads == 144 && Strips == 20);

struct alignas(16) Word { uint32_t a, b, c, d; };
struct Head {  // what travels besides the strips
  ink::Round round;
  float scores[Rows][ink::MaxBlocks];
};
static_assert(sizeof(ink::Round) == 64 && sizeof(Head) == 320);
struct alignas(128) Flag {  // a line of its own: blocks that wait at one line of host memory hold each other up (eight-card build, early W3: 404 us for 18 of them, 43 with a line each)
  uint32_t n;
};
struct alignas(128) Place {
  char strip[Tiles][Strip];
  Head head;
  Flag flag[Tiles + 1];  // the last one: of the head
};
// A card may bring its quarters of the next round while another still reads those of this one, and not of a later one: a round with rows goes through the layers, where the four wait for each other,
// and one without rows brings nothing.
struct alignas(128) Relay {
  char strip[Relays][Cards][Tiles][Strip];  // [from which card]
  uint32_t flag[Relays][Tiles][Cards];
  uint32_t word[Places];  // card 0's word on round n, in place n % Places: rounds that bring nothing do not hold the four together, and card 0 may be as many of them ahead as may be under way
};
constexpr int MostBlocks = 1 + Tiles + Lags * Cards, RoundWords = sizeof(ink::Round) / sizeof(Word), HeadWords = sizeof(Head) / sizeof(Word);
constexpr int MostSlots = 4 * (Threads - HeadWords);  // a thread of the first block for four slots' words
struct alignas(16) Counts {       // card memory, all 0 at the start
  uint32_t of[MostBlocks];        // a word a block: how many launches it has seen (one word for all could be read by a block that starts late, after another has counted on)
  uint32_t open;                  // the round that stands below
  Word round[RoundWords];         // block 0 waits for what comes from outside the card and puts it here for the others (of a take only the first word: step, slot, pos, live)
};

__device__ __forceinline__ Word get(const void* p) {
  Word w;
  asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(w.a), "=r"(w.b), "=r"(w.c), "=r"(w.d) : "l"(p));
  return w;
}
__device__ __forceinline__ Word fresh(const void* p) {
  Word w;
  asm volatile("ld.volatile.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(w.a), "=r"(w.b), "=r"(w.c), "=r"(w.d) : "l"(p));
  return w;
}
__device__ __forceinline__ uint32_t fresh1(const void* p) {
  uint32_t w;
  asm volatile("ld.volatile.global.u32 %0, [%1];" : "=r"(w) : "l"(p));
  return w;
}
__device__ __forceinline__ void store(void* p, const Word& w) { asm volatile("st.global.v4.u32 [%4], {%0,%1,%2,%3};" ::"r"(w.a), "r"(w.b), "r"(w.c), "r"(w.d), "l"(p) : "memory"); }
__device__ __forceinline__ void store1(void* p, uint32_t w) { asm volatile("st.volatile.global.u32 [%1], %0;" ::"r"(w), "l"(p) : "memory"); }
__device__ __forceinline__ void fence() { asm volatile("membar.sys;" ::: "memory"); }
// Whoever reads by `acquire` what `release` has written reads everything that was written before it (PTX ISA 9.5, 8.4; sm_70). Cheaper than a full fence on each side.
__device__ __forceinline__ uint32_t acquire(const uint32_t* p) {
  uint32_t w;
  asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(w) : "l"(p) : "memory");
  return w;
}
__device__ __forceinline__ void release(uint32_t* p, uint32_t w) { asm volatile("st.release.sys.global.u32 [%1], %0;" ::"r"(w), "l"(p) : "memory"); }
// Waits until *p is `want`; what was written before it can be read then. False: the time is up.
__device__ __forceinline__ bool comes(const uint32_t* p, uint32_t want, int64_t until) {
  while (acquire(p) != want)
    if (clock64() > until) return false;
  return true;
}
// Block 0 always answers, at the latest when its time is up.
__device__ __forceinline__ void block_0(const Counts* counts, uint32_t n) {
  while (acquire(&counts->open) != n) {}
}
__device__ __forceinline__ float2 floats(uint32_t two) { return __half22float2(*reinterpret_cast<const half2*>(&two)); }
__device__ __forceinline__ uint32_t halves(float a, float b) {
  const half2 h = __floats2half2_rn(a, b);
  return *reinterpret_cast<const uint32_t*>(&h);
}

// The rows before a round, for the first settle of the board: block b of Lags * Cards carries a quarter of a row.
__device__ __forceinline__ void rows_before(const InkFirst& f, int b, int slot, int pos) {
  const int lag = b / Cards, past = pos - Lags + lag, at = (b % Cards) * Strip + threadIdx.x * Unit;
  Word w = {};
  if (past >= 0 || BREAK == 5) w = get(static_cast<const char*>(f.history) + slot * f.slot_bytes + (past & (ink::History - 1)) * (Cards * Strip) + at);
  store(static_cast<char*>(f.before) + lag * (Cards * Strip) + at, w);
}

// ---- start ----
constexpr int StartThreads = ink::Hidden / 8, StartWarps = StartThreads / 32;  // a thread has eight channels
__global__ void __launch_bounds__(StartThreads, 1) start(const __grid_constant__ InkStart a) {
  const int tid = threadIdx.x, lane = tid & 31, block = blockIdx.x;
  __shared__ ink::Round round;
  __shared__ uint32_t number, bad;
  __shared__ float parts[2][StartWarps];
  auto* counts = reinterpret_cast<Counts*>(a.counts);
  auto* words = reinterpret_cast<Word*>(&round);
  if (tid == 0) {
    const uint32_t n = counts->of[block] + (BREAK == 10 ? 0 : 1);
    if (block == 0)
      bad = !comes(&static_cast<const ink::Round*>(a.ring)[n % Starts].step, n, clock64() + a.limit);
    else
      block_0(counts, n);
    number = n;
    store1(counts->of + block, n);
  }
  __syncthreads();
  // Four threads ask at once: over PCIe one word after another took 2 us each.
  if (tid < RoundWords) words[tid] = fresh(block == 0 ? reinterpret_cast<const Word*>(static_cast<const ink::Round*>(a.ring) + number % Starts) + tid : counts->round + tid);
  __syncthreads();
  if (block == 0) {
    if (tid == 0) {
      if (!bad)
        for (int r = 0; r < round.live; ++r)
          if (uint32_t(round.token[r]) >= uint32_t(ink::Vocab)) bad = 2;
      if (bad) round.step = number, round.live = 0, store1(a.status, 0x57A20000u | bad);
    }
    __syncthreads();
    if (tid < RoundWords) store(static_cast<Word*>(a.round) + tid, words[tid]), store(counts->round + tid, words[tid]);
    __syncthreads();
    if (tid == 0) release(&counts->open, number);
  }
  const int live = round.live;
  if (!live) return;
  if (block >= Rows) {
    if (tid < Threads) rows_before(a.first, block - Rows, round.slot, round.pos);
    return;
  }
  if (block >= live) return;
  const int quarter = tid / Threads, unit = tid % Threads, token = round.token[block], pair = tid * 4;
  const Word w = get(static_cast<const char*>(a.table[BREAK == 6 ? 0 : quarter]) + int64_t(token) * Strip + unit * Unit);
  const float4 n0 = reinterpret_cast<const float4*>(a.norm)[2 * tid], n1 = reinterpret_cast<const float4*>(a.norm)[2 * tid + 1];
  const float4* ask = static_cast<const float4*>(a.settle) + (pair / 32 * 3 + 2) * 32 + pair % 32;  // query of two channels, norm of two
  const uint32_t half[4] = {w.a, w.b, w.c, w.d};
  float2 v[4];
  float sum[2] = {};
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    v[i] = floats(half[i]);
    const float2 q = *reinterpret_cast<const float2*>(ask + i);
    sum[0] = fmaf(v[i].x, v[i].x, fmaf(v[i].y, v[i].y, sum[0]));
    sum[1] = fmaf(v[i].x, q.x, fmaf(v[i].y, q.y, sum[1]));
  }
#pragma unroll
  for (int k = 0; k < 2; ++k) {
#pragma unroll
    for (int apart = 16; apart; apart >>= 1) sum[k] += __shfl_xor_sync(0xffffffffu, sum[k], apart);
    if (lane == 0) parts[k][tid >> 5] = sum[k];
  }
  __syncthreads();
  sum[0] = sum[1] = 0.f;
#pragma unroll 1
  for (int i = 0; i < StartWarps; ++i) sum[0] += parts[0][i], sum[1] += parts[1][i];
  const float inverse = rsqrtf(fmaf(sum[0], Mean, Eps));
#pragma unroll
  for (int i = 0; i < 4; ++i) v[i].x *= inverse, v[i].y *= inverse;
  const int at = block * ink::Hidden * 2 + tid * Unit;
  store(static_cast<char*>(a.blocks) + at, Word{halves(v[0].x, v[0].y), halves(v[1].x, v[1].y), halves(v[2].x, v[2].y), halves(v[3].x, v[3].y)});
  store(static_cast<char*>(a.x) + at, Word{halves(v[0].x * n0.x, v[0].y * n0.y), halves(v[1].x * n0.z, v[1].y * n0.w), halves(v[2].x * n1.x, v[2].y * n1.y), halves(v[3].x * n1.z, v[3].y * n1.w)});
  if (tid == 0) a.scores[block * ink::MaxBlocks] = sum[1] * inverse;
}

// ---- where a strip lies in a card's own state ----
__device__ __forceinline__ char* strip_of(const InkState& s, int strip, int row, int card) {
  if (strip < s.asks) return static_cast<char*>(s.x) + (int64_t(strip * Rows + row) * Cards + card) * Strip;
  strip -= s.asks;
  if (strip < 2) return static_cast<char*>(s.partial) + ((row * Cards + card) * 2 + strip) * Strip;  // FP32: a quarter is two strips
  strip -= 2;
  if (strip < s.done) return static_cast<char*>(s.blocks) + (int64_t(strip * Rows + row) * Cards + card) * Strip;
  strip -= s.done;
  return static_cast<char*>(s.features) + (int64_t(strip * Rows + row) * Cards + card) * Strip;
}
__device__ __host__ __forceinline__ int strips(const InkState& s) { return s.asks + 2 + s.done + s.taps; }

// ---- send ----  block 0: the head; the others: a strip of a row each, tile = strip * 8 + row, in the order of the state without what this board has only been given
__device__ __forceinline__ int own(const InkSend& a, int k) {  // the strips that this board has made itself: the one with number k
  if (k >= a.state.asks + 2) k += a.given_done;
  if (k >= a.state.asks + 2 + a.state.done) k += a.given_taps;
  return k;
}
__device__ __host__ __forceinline__ int made(const InkSend& a) { return strips(a.state) - a.given_done - a.given_taps; }
// This block has written. Whoever counts later has what the earlier ones wrote behind it, and so has everybody who sees what that one writes behind a fence (causality goes through the word: PTX ISA
// 9.5, memory consistency model).
__device__ __forceinline__ uint32_t written(uint32_t* count) {
  uint32_t before;
  asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;" : "=r"(before) : "l"(count) : "memory");
  return before;
}
__global__ void __launch_bounds__(Threads, 1) send(const __grid_constant__ InkSend a) {
  const int tid = threadIdx.x, tile = int(blockIdx.x) - 1, row = tile & (Rows - 1), many = made(a);
  const int4 round = *static_cast<const int4*>(a.state.round);  // step, slot, pos, live
  const int live = round.w;
  if ((tile >= 0 && row >= live) || (BREAK == 9 && !live)) return;
  const uint32_t n = round.x;
  auto* to = static_cast<Place*>(a.places) + n % Places;
  if (tile < 0) {
    if (tid < 4) store(reinterpret_cast<Word*>(&to->head.round) + tid, get(static_cast<const Word*>(a.state.round) + tid));
    else if (tid < 4 + 2 * Rows) store(reinterpret_cast<Word*>(to->head.scores) + tid - 4, get(reinterpret_cast<const Word*>(a.state.scores) + tid - 4));
  } else if (const int strip = own(a, tile / Rows); BREAK != 1 || tile != Rows || tid != Threads - 1) {
    store(to->strip[strip * Rows + row] + tid * Unit, get(strip_of(a.state, strip, row, a.card) + tid * Unit));
  }
  __syncthreads();
  if (tid || written(a.count) != uint32_t(many * live)) return;  // the last of a block a strip and row, and the head's
  store1(a.count, 0);
  if (BREAK != 15) fence();  // one for all: with one a strip the four cards of a board held each other up, 7 to 11 us a launch (board P, 2026-12-26)
#pragma unroll 1
  for (int k = 0; k < many; ++k)
#pragma unroll 1
    for (int r = 0; r < live; ++r) store1(&to->flag[own(a, k) * Rows + r].n, n);
  store1(&to->flag[Tiles].n, n);
}

// ---- take ----  blocks as in send, then the rows before
// Has the chain of this round ended by the host's word? That word changes while the cards read it, so card 0 alone reads it, and tells the three others: all four drop the round, or none.
__device__ __forceinline__ bool dead_by_word(const InkTake& a, const ink::Round& round, const uint32_t* alive) {
  const uint32_t n = round.step, at = n % Places;
  if (a.card == 0 || BREAK == 12) {
    const int behind = int(uint32_t(round.chain) - alive[round.slot]);  // a chain with a higher number than the host's word is a living one of which the word does not know yet
    const uint32_t dead = BREAK == 13 ? behind <= 0 : behind < 0;
    if (BREAK != 12)
#pragma unroll
      for (int k = 1; k < Cards; ++k) store1(&static_cast<Relay*>(a.relay[k])->word[at], n << 1 | dead);
    return dead;
  }
  const uint32_t* mine = &static_cast<const Relay*>(a.relay[a.card])->word[at];
  for (const int64_t until = clock64() + a.limit;;) {
    const uint32_t word = fresh1(mine);
    if (BREAK == 14 ? word != ~0u : word >> 1 == (n & Numbers)) return word & 1;
    if (clock64() > until) return store1(a.status, 0x57A20004u), true;
  }
}

// Block 0: what travels besides the strips. Whether the round lives stands before any other block goes on, so a round of a chain that has ended brings no strips.
__device__ __forceinline__ void take_head(const InkTake& a, Counts* counts) {
  const int tid = threadIdx.x;
  __shared__ Head head;
  __shared__ alignas(16) uint32_t alive[MostSlots];
  __shared__ uint32_t number, late;
  auto* words = reinterpret_cast<Word*>(&head);
  if (tid == 0) {
    number = counts->of[0] + 1;
    late = !comes(&static_cast<const Place*>(a.places)[number % Places].flag[Tiles].n, number, clock64() + a.limit);
    store1(counts->of, number);
  }
  __syncthreads();
  // All at once, or each would take 2 us.
  if (tid < HeadWords) words[tid] = fresh(reinterpret_cast<const Word*>(&static_cast<const Place*>(a.places)[number % Places].head) + tid);
  else if (a.alive && tid - HeadWords < (a.slots + 3) / 4) reinterpret_cast<Word*>(alive)[tid - HeadWords] = fresh(reinterpret_cast<const Word*>(a.alive) + tid - HeadWords);
  __syncthreads();
  if (tid == 0) {
    ink::Round& round = head.round;
    if (late) round.step = number, round.live = 0, store1(a.status, 0x57A20003u);
    if (round.live && a.now && BREAK != 7 && fresh1(a.now + int64_t(round.slot) * a.now_stride) != uint32_t(round.chain)) round.live = 0;
    if (round.live && a.alive && dead_by_word(a, round, alive)) round.live = 0;
  }
  __syncthreads();
  if (tid < RoundWords)
    store(static_cast<Word*>(a.state.round) + tid, words[tid]);
  else if (tid < HeadWords && head.round.live)
    store(reinterpret_cast<Word*>(a.state.scores) + tid - RoundWords, words[tid]);
  if (tid == 0) store(counts->round, words[0]);
  __syncthreads();
  if (tid == 0) release(&counts->open, number);
}

// The place and the strip in it from which a strip of the state comes: from what the board before has sent, or from what had been sent to it.
struct From {
  const Place* place;
  int strip;
};
__device__ __forceinline__ From where(const InkTake& a, int strip, uint32_t n) {
  const int block = strip - a.state.asks - 2, tap = block - a.state.done, asks = BREAK == 11 ? a.state.asks : a.older_asks;
  const auto *near = static_cast<const Place*>(a.places) + n % Places, *older = static_cast<const Place*>(a.older) + n % Places;
  if (block >= 0 && block < a.older_done) return {older, asks + 2 + block};
  if (tap >= 0 && tap < a.older_taps) return {older, asks + 2 + a.older_done + tap};
  return {near, strip};
}

__global__ void __launch_bounds__(Threads, 1) take(const __grid_constant__ InkTake a) {
  auto* counts = reinterpret_cast<Counts*>(a.counts);
  if (blockIdx.x == 0) return take_head(a, counts);
  const int tid = threadIdx.x, tiles = strips(a.state) * Rows, tile = int(blockIdx.x) - 1, row = tile & (Rows - 1), at = tid * Unit;
  __shared__ int late, live, slot, pos;
  __shared__ uint32_t number;
  int64_t until = 0;
  if (tid == 0) {
    until = clock64() + a.limit;
    number = counts->of[blockIdx.x] + 1;
    block_0(counts, number);
    const Word round = fresh(counts->round);
    slot = round.b, pos = round.c, live = round.d;
    store1(counts->of + blockIdx.x, number);
  }
  __syncthreads();
  if (tile >= tiles) {
    if (live) rows_before(a.first, tile - tiles, slot, pos);
    return;
  }
  if (row >= live) return;
  const uint32_t n = number;
  const int place = BREAK == 8 ? 0 : n % Relays;
  const From from = where(a, tile / Rows, n);
  auto* mine = static_cast<Relay*>(a.relay[a.card]);
  if (tid == 0) late = BREAK == 2 ? 0 : !comes(&from.place->flag[from.strip * Rows + row].n, n, until);
  __syncthreads();
  if (!late) {
    const Word w = get(from.place->strip[from.strip * Rows + row] + at);  // plain loads: a warp fetches whole lines
    store(strip_of(a.state, tile / Rows, row, a.card) + at, w);
#pragma unroll
    for (int k = 1; k < Cards; ++k) store(static_cast<Relay*>(a.relay[(a.card + k) % Cards])->strip[place][a.card][tile] + at, w);
  }
  __syncthreads();
  if (tid == 0) {
    uint32_t gone = late ? 1u << a.card : 0;
    if (!late) {
      fence();  // one for the three flags
#pragma unroll
      for (int k = 1; k < Cards; ++k) store1(&static_cast<Relay*>(a.relay[(a.card + k) % Cards])->flag[place][tile][a.card], n);
    }
#pragma unroll
    for (int k = 1; k < Cards; ++k) {
      const int c = (a.card + k) % Cards;
      if (!comes(&mine->flag[place][tile][c], n, until)) gone |= 1u << c;
    }
    late = gone;
    if (gone) store1(a.status, 0x57A20010u | gone), store1(&static_cast<ink::Round*>(a.state.round)->live, 0);
  }
  __syncthreads();
  if (late) return;
#pragma unroll
  for (int k = 1; k < Cards - (BREAK == 3); ++k) {
    const int c = (a.card + k) % Cards;
    store(strip_of(a.state, tile / Rows, row, c) + at, get(mine->strip[place][BREAK == 4 ? c ^ 1 : c][tile] + at));
  }
}

bool even(const void* p, int n = 16) { return p && reinterpret_cast<uintptr_t>(p) % n == 0; }
bool whole(const InkFirst& f) { return even(f.history) && even(f.before) && f.slot_bytes >= 0 && f.slot_bytes % 16 == 0; }
bool whole(const InkState& s) {
  return even(s.round) && even(s.x) && even(s.partial) && even(s.blocks) && even(s.scores) && (s.asks == 1 || s.asks == 3) && s.done >= 1 && s.done <= ink::MaxBlocks && s.taps >= 0 &&
         s.taps < ink::Features && (!s.taps || even(s.features));
}
}  // namespace

extern "C" int64_t inkling2_hop_counts_bytes(void) { return sizeof(Counts); }
extern "C" int64_t inkling2_hop_places_bytes(void) { return Places * int64_t(sizeof(Place)); }
extern "C" int64_t inkling2_hop_relay_bytes(void) { return sizeof(Relay); }

extern "C" int inkling2_start(const InkStart* a, cudaStream_t stream) {
  if (!a || !even(a->ring, 64) || !even(a->counts) || !even(a->round) || !even(a->norm) || !even(a->settle) || !even(a->blocks) || !even(a->x) || !even(a->scores) || !whole(a->first) || !even(a->status, 4) ||
      a->limit <= 0)
    return cudaErrorInvalidValue;
  for (const void* t : a->table)
    if (!even(t)) return cudaErrorInvalidValue;
  start<<<Rows + Lags * Cards, StartThreads, 0, stream>>>(*a);
  return cudaGetLastError();
}
extern "C" int inkling2_send(const InkSend* a, cudaStream_t stream) {
  if (!a || !whole(a->state) || a->card < 0 || a->card >= Cards || !even(a->places, 128) || !even(a->count, 4) || a->given_done < 0 || a->given_done > a->state.done || a->given_taps < 0 || a->given_taps > a->state.taps)
    return cudaErrorInvalidValue;
  send<<<made(*a) * Rows + 1, Threads, 0, stream>>>(*a);
  return cudaGetLastError();
}
extern "C" int inkling2_take(const InkTake* a, cudaStream_t stream) {
  if (!a || !whole(a->state) || a->card < 0 || a->card >= Cards || !even(a->places, 128) || !even(a->counts) || !whole(a->first) || !even(a->status, 4) || a->limit <= 0 ||
      (a->now && (!even(a->now, 4) || a->now_stride <= 0)) || (a->alive && (!even(a->alive) || a->slots < 1 || a->slots > MostSlots)))
    return cudaErrorInvalidValue;
  if (a->older ? !even(a->older, 128) || a->older_asks < 1 || a->older_asks > 3 || a->older_done < 0 || a->older_done > a->state.done || a->older_taps < 0 || a->older_taps > a->state.taps
               : a->older_done || a->older_taps)
    return cudaErrorInvalidValue;
  for (const void* r : a->relay)
    if (!even(r, 128)) return cudaErrorInvalidValue;
  take<<<strips(a->state) * Rows + 1 + Lags * Cards, Threads, 0, stream>>>(*a);
  return cudaGetLastError();
}
