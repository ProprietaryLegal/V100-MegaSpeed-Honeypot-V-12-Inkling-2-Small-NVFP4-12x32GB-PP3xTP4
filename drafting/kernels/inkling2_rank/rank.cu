// SPDX-License-Identifier: Apache-2.0
// The head in two steps, one launch on each card of stage C (inkling2_rank.h says for whom). The 80 blocks stay for the whole launch and never wait for one another.
//
// 1. Each block takes 640 of the card's 50,256 tokens from the small copy, two tiles of 32 tokens a turn. Its 18 warps have 256 inputs each and multiply them for eight rows at once
//    in the tensor cores; the warps' partial sums meet in shared memory, and 16 warps (a row and a tile each) make scores of them: softcap, temperature, the noise of the row's place.
//    What a row's best score on the card is so far, `bar`, stands in card memory; every block raises it and reads it.
// 2. A token whose rough score stands less than `margin` below the bar in any row gets exact scores from the exact head, in lots of 16. A bar that has not reached its last height yet only
//    makes a block score a few tokens more. So nobody waits, and the last block to come puts the blocks' best entries together.
//
// Why no winner is lost: README.md. The exact scores are those of decode/kernels/inkling2_dense with 11 bits: the same numbers, added in another order.
#include "inkling2_rank.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "../../../decode/kernels/inkling2_dense/tile.cuh"
#include "../inkling2_draft/inkling2_draft.h"
#include "../inkling2_draft/wire.cuh"

namespace {
using namespace wire;
using ink_dense::as_bits;
using ink_dense::as_half2;
using ink_dense::twice;

constexpr int Rows = ink::Rows, Blocks = InkRankBlocks, Tiles = InkRankTiles, Tile = InkRankTile, Crew = InkRankWarps, Lanes = 32, Threads = Crew * Lanes;
constexpr int Pair = 2, Turns = Tiles / Pair, Each = Tiles * Tile, Loads = ink::Hidden / Crew / 64, Packets = ink::Hidden / 8;
constexpr int Asked = Pair * Loads, TurnLines = Crew * Asked * Lanes;  // of 16 bytes: a lane's in a turn, the unit's in a turn
constexpr int Lot = 16, Pieces = 4, Words = 11, Lines = Pieces * Words / 4, TokenLines = Crew * 2 * Lines;  // a line: 16 bytes
constexpr int NoToken = 0x7fffffff;
constexpr float Low = -INFINITY;
static_assert(Packets == Threads && Loads == 4 && Blocks * Each >= ink::HeadRows && Threads % Rows == 0);

struct Room {
  uint4 card[Rows];
  uint32_t arrived, pad1[31];
  uint32_t bar[Rows], pad2[24];
  uint4 part[Blocks][Rows];
};
struct Args {
  const ink::Round* round;
  const ink::Ways* how;
  const InkNow* now;
  const uint4* x;
  const uint4* size;
  const uint4* small;
  const float2* mend;
  const uint4* exact;
  const float* scale;
  const float* bias;
  float* scores;
  Room* room;
  float margin;
  int what, ld;
  int first, count, tiles;  // this card's first token, how many it has, how many tiles they fill
};
struct Shared {
  uint4 x[Packets][Rows];  // eight inputs of a row; first times `size`, later as they are
  union {
    uint32_t part[Crew][Pair][Rows][Tile / 2];  // two FP16 each
    struct {
      float sum[Crew][Rows][Lot];
      int list[Each];
    };
  };
  uint32_t noted[Each], marked[Each / 32];
  int notes;
  uint32_t seed[Rows];
  uint4 best[Rows];
  float temperature, inverse, near;  // 1 for a greedy choice; how far below the bar a rough score may stand, after the temperature
  float middle[Crew][Rows], off[Rows];  // one and a half times the sum of a row's inputs, in the unit of the partial sums: a warp's part, all
  float line[Rows];
  int rows;
  bool last;
};
static_assert(sizeof(Shared) <= 96 * 1024);

struct Racer {
  float score;
  int32_t token;
  float value;
};
__device__ __forceinline__ Racer better(const Racer& a, const Racer& b) {  // the largest score, the lowest token on a tie
  const bool other = b.score > a.score || (b.score == a.score && b.token < a.token);
  return {other ? b.score : a.score, other ? b.token : a.token, other ? b.value : a.value};
}
__device__ __forceinline__ Racer swapped(const Racer& r, int apart) { return {swap(r.score, apart), swap(r.token, apart), swap(r.value, apart)}; }
__device__ __forceinline__ uint4 pack(const Racer& r) { return make_uint4(__float_as_uint(r.score), uint32_t(r.token), __float_as_uint(r.value), __float_as_uint(r.value)); }
__device__ __forceinline__ Racer racer(const uint4& w) { return {__uint_as_float(w.x), int32_t(w.y), __uint_as_float(w.z)}; }
__device__ __forceinline__ bool below(float score, float line) { return BREAK == 4 ? !(score >= line) : score < line; }  // of a score that is not a number: no
__device__ __forceinline__ float from_key(uint32_t k) { return __uint_as_float(k & 0x80000000u ? k & 0x7fffffffu : ~k); }

// Codes 0 to 3 lie in pairs, pair j of a word at bits 2 j and 16 + 2 j. Left where they lie in the lowest ten bits of an FP16 number they are that number: code * 4^j / 2^24, a subnormal one, which the tensor
// cores of a V100 take exactly (tile.cuh). Pairs 5 to 7 come there with one shift. So a pair costs one instruction, and what differs from pair to pair is a power of four that x has been divided by before (`size`).
template <int J>
__device__ __forceinline__ uint32_t opened(uint32_t w, uint32_t high) {
  return J < 5 ? w & twice(3u << 2 * J) : high & twice(3u << 2 * (J - 3));
}
// A word of codes, 16 inputs of a token, meets two packets of x.
__device__ __forceinline__ void eat(float (&sum)[8], const uint4& x, const uint4& y, uint32_t w) {
  const uint32_t high = w >> (BREAK == 7 ? 4 : 6);
  INK_MMA(sum, x.x, x.y, opened<0>(w, high), opened<1>(w, high));
  INK_MMA(sum, x.z, x.w, opened<2>(w, high), opened<3>(w, high));
  INK_MMA(sum, y.x, y.y, opened<4>(w, high), opened<5>(w, high));
  INK_MMA(sum, y.z, y.w, opened<6>(w, high), opened<7>(w, high));
}
// What x was divided by for a pair (small.py, POWERS), and the unit of the sums: 2^-24.
__device__ __forceinline__ float middle(const uint4& v, bool second) {
  const float2 a = floats(v.x), b = floats(v.y), c = floats(v.z), d = floats(v.w);
  const float s = second ? 256.f * (a.x + a.y) + 16.f * (b.x + b.y) + 64.f * (c.x + c.y) + 256.f * (d.x + d.y) : (a.x + a.y) + 4.f * (b.x + b.y) + 16.f * (c.x + c.y) + 64.f * (d.x + d.y);
  return 1.5f * 0x1p-24f * s;
}
__device__ __forceinline__ uint4 times(const uint4& a, const uint4& b) {
  return make_uint4(as_bits(__hmul2(as_half2(a.x), as_half2(b.x))), as_bits(__hmul2(as_half2(a.y), as_half2(b.y))), as_bits(__hmul2(as_half2(a.z), as_half2(b.z))),
                    as_bits(__hmul2(as_half2(a.w), as_half2(b.w))));
}

// The place among the card's tokens of the i-th token of a block.
__device__ __forceinline__ int place(int block, int i) { return (block + Blocks * (i / Tile)) * Tile + i % Tile; }

// A lane brings eight times eight inputs of one row into shared memory. Rows that are not ranked become zeros.
struct Rest {
  uint4 v[Rows];
  __device__ __forceinline__ static int packet(int t, int i) { return i * (Threads / Rows) + t / Rows; }
  __device__ __forceinline__ void ask(const Args& a, int t, bool wanted) {
#pragma unroll
    for (int i = 0; i < Rows; ++i) v[i] = wanted ? __ldg(a.x + (t % Rows) * Packets + packet(t, i)) : make_uint4(0, 0, 0, 0);  // never what was there before: that would fill registers through the loop
  }
  __device__ __forceinline__ void put(Shared& s, int t, int from, int rows) const {
#pragma unroll
    for (int i = 0; i < Rows; ++i) s.x[packet(t, i)][t % Rows] = t % Rows >= from && t % Rows < rows ? v[i] : make_uint4(0, 0, 0, 0);
  }
};
// The same number, but the compiler does not know: it works out anew what follows from it, and keeps no register filled through the loop in between.
__device__ __forceinline__ int anew(int v) {
  int r;
  asm volatile("mov.b32 %0, %1;" : "=r"(r) : "r"(v));
  return r;
}

template <bool Guesses>
__global__ void __launch_bounds__(Threads, 1) rank(const __grid_constant__ Args a) {
  extern __shared__ uint4 raw[];
  Shared& s = *reinterpret_cast<Shared*>(raw);
  const int t = threadIdx.x, lane = t & 31, warp = t >> 5, block = blockIdx.x;
  // The rows are asked for together with the round's head: one way to the memory, not two.
  Rest in;
  uint4 size[Rows];
  in.ask(a, t, true);
#pragma unroll
  for (int i = 0; i < Rows; ++i) size[i] = __ldg(a.size + Rest::packet(t, i));
  const int slot = a.round->slot, live = a.round->live;
  if (live <= 0 || (a.how && a.round->after != ink::EndsHere)) return;
  const int from = Guesses ? 1 : 0, rows = a.how ? 1 : min(live, Rows);
  float temperature;
  uint64_t seed;
  bool whole = a.what == InkRankAll;
  if (a.how) {
    temperature = a.how->temperature, seed = a.how->seed;
    whole |= a.how->top_p < 1.f || a.how->min_p > 0.f || (a.how->top_k > 0 && a.how->top_k < ink::Tokens);
  } else {
    const InkNow& now = a.now[slot];
    temperature = now.temperature, seed = now.seed;
    whole |= !Guesses && (now.top_p < 1.f || now.min_p > 0.f || (now.top_k > 0 && now.top_k < ink::Tokens));
  }
  const bool greedy = temperature == 0.f;
  if (greedy) whole = a.what == InkRankAll;
  if (t < Rows) s.seed[t] = place_seed(seed, (a.how ? a.round->pos + live : a.round->pos + (Guesses ? 0 : 1)) + t - (BREAK == 8));
  if (t < Each / 32) s.marked[t] = 0;
  if (t == 0) {
    s.notes = 0, s.rows = rows;
    s.temperature = greedy ? 1.f : temperature, s.inverse = 1.f / s.temperature, s.near = BREAK == 2 ? 0.f : a.margin / s.temperature;
  }
#pragma unroll
  for (int i = 0; i < Rows; ++i)
    if (!whole) in.v[i] = times(in.v[i], size[i]);
  in.put(s, t, from, rows);
  if (!whole) {  // a code stands for 1.5 less than it says: that much of the row's sum is taken off every score
    float sum = 0.f;
#pragma unroll
    for (int i = 0; i < Rows; ++i) sum += middle(in.v[i], t / Rows & 1);
    sum += swap(sum, 8), sum += swap(sum, 16);
    if (lane < Rows) s.middle[warp][lane] = sum;
  }

  int found = 0;
  if (!whole) {
    // Step 1. The codes of the next turn are asked for as soon as those of this one are used up. At the end every lane asks for the same 16 bytes: a load that stands still costs less than
    // the copies the compiler makes when a load may not happen.
    const int row = (lane & 3) + (lane >> 4) * 4, sum_row = (lane & 1) + (lane >> 4) * 4, column = ((lane >> 2) & 3) * 8 + (lane & 2);
    const int tile_of = warp / Rows, row_of = warp % Rows;  // of the warps that add
    const bool adds = warp < Pair * Rows, counts = adds && row_of >= from && row_of < rows;
    const uint4* codes = a.small + size_t(block) * (Turns * TurnLines) + warp * (Asked * Lanes) + lane;
    uint4 q[Pair][Loads];
    // Conditions on single loads, not a branch around them: the compiler would write the loop twice.
    const auto ask = [&](bool one, bool two, int i) {
      if (one) q[0][i] = __ldcs(codes + i * Lanes);
      if (two) q[1][i] = __ldcs(codes + (Loads + i) * Lanes);
    };
#pragma unroll
    for (int i = 0; i < Loads; ++i) ask(true, true, i);
    // Whatever else a turn needs from the card's memory is asked for at the end of the turn before: a word waits behind all the codes its unit has asked for before it.
    struct Fit {
      float scale, off, bias;
    };
    const auto fit = [&](int turn) {
      const int token = (block + Blocks * (turn * Pair + tile_of)) * Tile + lane;
      const bool real = counts && turn < Turns && token < a.count;
      Fit f{0.f, 0.f, 0.f};
      if (real) {
        const float2 m = __ldg(a.mend + token);
        f.scale = m.x, f.off = m.y;
        if (Guesses) f.bias = __ldg(a.bias + token);
      }
      return f;
    };
    Fit fits = fit(0);
    uint32_t bar = 0;
    float before = Low;  // the score of this lane's token of the turn before
    // Notes this lane's token of a turn with its score if that stands near the bar of the moment; the last word is spoken when the bar has its last height. Whoever finds no room for a note
    // marks the token at once. A score that is not a number belongs to a token that is always looked at.
    const auto note = [&](int thread, float score, int turn, uint32_t bar) {
      const int n = (turn * Pair + (thread >> 5) / Rows) * Tile + (thread & 31);
      if (place(block, n) >= a.count || below(score, from_key(bar) - s.near)) return;
      if (const int i = atomicAdd(&s.notes, 1); i < Each)
        s.noted[i] = n | (thread >> 5) % Rows << 10 | halves(score, 0.f) << 16;
      else
        atomicOr(&s.marked[n / 32], 1u << n % 32);
    };
    __syncthreads();
    if (t < Rows) {
      float sum = 0.f;
#pragma unroll
      for (int w = 0; w < Crew; ++w) sum += s.middle[w][t];
      s.off[t] = BREAK == 11 ? 0.f : sum;
    }
#pragma unroll 1
    for (int turn = 0; turn < Turns; ++turn) {
      const bool one = turn + 1 < Turns, two = one && block + Blocks * (turn * Pair + Pair + 1) < a.tiles;
      codes += TurnLines;
      float sum[Pair][8] = {};
#pragma unroll
      for (int i = 0; i < Loads; ++i) {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const uint4 x = s.x[warp * Lanes + i * 8 + k * 2][row], y = s.x[warp * Lanes + i * 8 + k * 2 + 1][row];
#pragma unroll
          for (int h = 0; h < Pair; ++h) eat(sum[h], x, y, k == 0 ? q[h][i].x : k == 1 ? q[h][i].y : k == 2 ? q[h][i].z : q[h][i].w);
        }
        ask(one, two, i);
      }
      __syncthreads();  // the turn before has been added up
#pragma unroll
      for (int h = 0; h < Pair; ++h)
#pragma unroll
        for (int i = 0; i < 4; ++i) s.part[warp][h][sum_row + (i & 1) * 2][(column + (i >> 1) * 4) / 2] = halves(sum[h][2 * i], sum[h][2 * i + 1]);
      __syncthreads();
      if (counts) {
        float total = -s.off[row_of], got = Low;
        half v[Crew];
#pragma unroll
        for (int w = 0; w < Crew; ++w) v[w] = reinterpret_cast<const half*>(s.part[w][tile_of][row_of])[lane];
#pragma unroll
        for (int w = 0; w < Crew - (BREAK == 6); ++w) total += __half2float(v[w]);
        const int token = (block + Blocks * (turn * Pair + tile_of)) * Tile + lane;
        const bool real = token < a.count;
        const float rough = total * fits.scale - fits.off;
        if (real && Guesses) a.scores[row_of * a.ld + token] = rough;
        if (real) got = softcap(Guesses ? rough + fits.bias : rough) * s.inverse;
        if (real && !greedy && BREAK != 3) got += noise(s.seed[row_of], a.first + token);
        float most = got;
#pragma unroll
        for (int d = 16; d; d >>= 1) most = fmaxf(most, swap(most, d));
        if (lane == 0 && key(most) > bar) atomicMax(&a.room->bar[row_of], key(most));
        // The turn before is judged only now: by this time every block has raised the bar at least once, and few tokens are noted in vain.
        if (turn > 0) note(t, before, turn - 1, bar);
        before = got;
        fits = fit(turn + 1);
        bar = fresh(&a.room->bar[row_of]);
      }
    }
    // The bar that was asked for at the end of the last turn is the one that counts: a later one could only save a few exact scores.
    const int u = anew(t);
    if (const int r = (u >> 5) % Rows; u < Pair * Rows * Lanes && r >= from && r < s.rows) {
      if (BREAK != 1) note(u, before, Turns - 1, bar);
      if (u % Lanes == 0 && u < Rows * Lanes) s.line[r] = from_key(bar) - s.near;
    }
    if (BREAK != 5) in.ask(a, u, u % Rows >= from && u % Rows < s.rows), in.put(s, u, from, s.rows);
    __syncthreads();
#pragma unroll 1
    for (int i = u; i < min(s.notes, Each); i += Threads) {
      const uint32_t m = s.noted[i];
      const float line = s.line[(m >> 10) & 7], score = floats(m >> 16).x;  // the score in FP16: a thousandth of it to be safe
      if (!below(score, line - 0.001f * fabsf(line))) atomicOr(&s.marked[(m & 1023) / 32], 1u << (m & 31));
    }
    __syncthreads();
#pragma unroll 1
    for (int n = u; n < Each; n += Threads) {
      int before = 0;
#pragma unroll 1
      for (int i = 0; i < n / 32; ++i) before += __popc(s.marked[i]);
      const uint32_t m = s.marked[n / 32];
      if (m >> n % 32 & 1) s.list[before + __popc(m & ((1u << n % 32) - 1))] = n;
    }
#pragma unroll 1
    for (int i = 0; i < Each / 32; ++i) found += __popc(s.marked[i]);
    __syncthreads();
  } else {
    __syncthreads();  // the rows are in
#pragma unroll 1
    for (int n = 0; n < Tiles; ++n) found += max(0, min(Tile, a.count - (block + Blocks * n) * Tile));
  }
  if (BREAK == 9) found = min(found, Lot);

  // Exact scores of `found` tokens. A lane has 128 inputs of one of a lot's 16 tokens.
  const int l = anew(lane), own = ink_dense::strip_row(l), side = (l >> 3) & 1, x_row = (l & 3) + (l >> 4) * 4, sum_row = (l & 1) + (l >> 4) * 4, column = ((l >> 2) & 1) * 8 + (l & 2);
  Racer mine{Low, NoToken, Low};
#pragma unroll 1
  for (int lot = 0; lot < found; lot += Lot) {
    const bool there = lot + own < found;
    uint32_t w[Lines * 4];
    {
      const int token = there ? place(block, whole ? lot + own : s.list[lot + own]) : 0;
      const uint4* line = a.exact + size_t(token) * TokenLines + (warp * 2 + side) * Lines;
#pragma unroll
      for (int i = 0; i < Lines; ++i) {
        const uint4 v = there ? __ldcs(line + i) : make_uint4(0, 0, 0, 0);
        w[4 * i] = v.x, w[4 * i + 1] = v.y, w[4 * i + 2] = v.z, w[4 * i + 3] = v.w;
      }
    }
    const int e = t, r = e / Lot, k = lot + e % Lot;
    const bool adds = e < Rows * Lot && r >= from && r < s.rows && k < found;
    int token = 0;
    float scale = 0.f;
    if (adds) token = place(block, whole ? k : s.list[k]), scale = __ldg(a.scale + token);
    float sum[8] = {};
#pragma unroll
    for (int u = 0; u < Pieces; ++u) {
      uint32_t c[Words], p[16];
#pragma unroll
      for (int i = 0; i < Words; ++i) c[i] = w[u * Words + i];
      ink_dense::open11(c, p);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const uint4 x = s.x[warp * Lanes + side * 16 + u * 4 + i][x_row];
        INK_MMA(sum, x.x, x.y, p[4 * i], p[4 * i + 1]);
        INK_MMA(sum, x.z, x.w, p[4 * i + 2], p[4 * i + 3]);
      }
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) sum[i] += swap(sum[i], 8);
    __syncthreads();  // the lot before has been added up
    if (!side)
#pragma unroll
      for (int i = 0; i < 4; ++i) *reinterpret_cast<float2*>(&s.sum[warp][sum_row + (i & 1) * 2][column + (i >> 1) * 4]) = make_float2(sum[2 * i], sum[2 * i + 1]);
    __syncthreads();
    if (adds) {
      float total = 0.f;
#pragma unroll
      for (int m = 0; m < Crew; ++m) total += s.sum[m][r][e % Lot];
      const float right = total * scale;
      if (whole || Guesses) a.scores[r * a.ld + token] = right;
      if (!whole && !Guesses) {
        const float value = softcap(right) / s.temperature;
        const float now = greedy ? value : value + noise(s.seed[r], a.first + token);
        if (now == now) mine = better(mine, Racer{now, a.first + token, value});
      }
    }
  }

  // The best of the block, then of the card.
  const bool races = !whole && !Guesses;
  if (races && t < Rows * Lot) {
#pragma unroll
    for (int d = Lot / 2; d; d >>= 1) mine = better(mine, swapped(mine, d));
    if (t % Lot == 0) s.best[t / Lot] = pack(mine);
  }
  __syncthreads();
  if (races && t < s.rows) post(&a.room->part[block][t], s.best[t]);
  __threadfence();
  __syncthreads();
  if (t == 0) s.last = atomicAdd(&a.room->arrived, 1u) == Blocks - 1;
  __syncthreads();
  if (!s.last) return;
  if (races && warp < s.rows) {
    Racer all{Low, NoToken, Low};
#pragma unroll 1
    for (int b = lane; b < Blocks; b += Lanes) all = better(all, racer(fresh(&a.room->part[b][warp])));
#pragma unroll
    for (int d = 16; d; d >>= 1) all = better(all, swapped(all, d));
    if (lane == 0) post(&a.room->card[warp], pack(all));
  }
  if (t < Rows && BREAK != 10) post(&a.room->bar[t], 0u);
  if (t == 0) post(&a.room->arrived, 0u);
}

bool even(const void* p, int n = 16) { return p && reinterpret_cast<uintptr_t>(p) % n == 0; }

template <bool Guesses>
int launch(const Args& k, cudaStream_t stream) {
  // For the present card, therefore each time: twelve cards share this process.
  if (const cudaError_t e = cudaFuncSetAttribute(rank<Guesses>, cudaFuncAttributeMaxDynamicSharedMemorySize, int(sizeof(Shared)))) return e;
  rank<Guesses><<<Blocks, Threads, sizeof(Shared), stream>>>(k);
  return cudaGetLastError();
}
}  // namespace

extern "C" int64_t inkling2_rank_small_bytes(void) { return int64_t(Blocks) * Turns * TurnLines * 16; }
extern "C" int64_t inkling2_rank_exact_bytes(void) { return int64_t(ink::HeadRows) * TokenLines * 16; }
extern "C" int64_t inkling2_rank_room_bytes(void) { return sizeof(Room); }

extern "C" int inkling2_rank(const InkRank* a, cudaStream_t stream) {
  if (!a || !even(a->round) || (a->how && !even(a->how)) || !even(a->now) || a->slots < 1 || a->card < 0 || a->card >= Cards || a->what < InkRankVerdict || a->what > InkRankAll || !even(a->x) ||
      !even(a->size) || !even(a->small) || !even(a->mend) || !even(a->exact) || !even(a->scale) || (a->what == InkRankGuesses && !even(a->bias)) || !even(a->scores) || a->ld < ink::HeadRows ||
      a->ld % 32 || !(a->margin >= 0.f) || !even(a->room))
    return cudaErrorInvalidValue;
  const int first = a->card * ink::HeadRows, count = ink::Tokens - first < ink::HeadRows ? ink::Tokens - first : ink::HeadRows;
  const Args k{static_cast<const ink::Round*>(a->round), static_cast<const ink::Ways*>(a->how), static_cast<const InkNow*>(a->now), static_cast<const uint4*>(a->x), static_cast<const uint4*>(a->size),
               static_cast<const uint4*>(a->small), reinterpret_cast<const float2*>(a->mend), static_cast<const uint4*>(a->exact), a->scale, a->bias, a->scores, static_cast<Room*>(a->room), a->margin,
               a->what, a->ld, first, count, (count + Tile - 1) / Tile};
  return a->what == InkRankGuesses ? launch<true>(k, stream) : launch<false>(k, stream);
}
