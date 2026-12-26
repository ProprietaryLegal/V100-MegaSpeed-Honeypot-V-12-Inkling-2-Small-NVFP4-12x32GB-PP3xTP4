// SPDX-License-Identifier: Apache-2.0
// The routes of a chunk by expert, ascending rows inside an expert: a counting sort over a table of bits [expert][row]. Three small launches.
// A row chooses an expert at most once, so a route's place is what lies before it: experts below, rows above. No order of arrival enters.
#include <cuda_runtime.h>

#include <type_traits>

#include "launch.h"

namespace ink::read {
namespace {
constexpr int Span = 32;  // rows a block, a word of the table

// One block a word: which experts the 32 rows have chosen.
__global__ void __launch_bounds__(Span * Picks) mark(const int32_t* __restrict__ pick, const int32_t* __restrict__ live, uint32_t* __restrict__ word, int words) {
  __shared__ uint32_t mine[Experts];
  const int tid = threadIdx.x, r = tid / Picks, t = blockIdx.x * Span + r;
#pragma unroll
  for (int e = tid; e < Experts; e += Span * Picks) mine[e] = 0;
  const int e = __ldg(pick + t * Picks + tid % Picks);
  const bool counts = t < *live;
  __syncthreads();
  if (counts) atomicOr(&mine[e], 1u << r);
  __syncthreads();
#pragma unroll
  for (int e = tid; e < Experts; e += Span * Picks) word[e * words + blockIdx.x] = mine[e];
}

// One warp an expert, a lane four words: rows of the expert before each word, and in all.
__global__ void __launch_bounds__(256) count(const uint32_t* __restrict__ word, uint16_t* __restrict__ below, int32_t* __restrict__ total, int words) {
  const int e = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x & 31;
  int n[4] = {};
#pragma unroll
  for (int i = 0; i < 4; i++)
    if (lane * 4 + i < words) n[i] = __popc(__ldg(word + e * words + lane * 4 + i));
  const int own = n[0] + n[1] + n[2] + n[3];
  int sum = own;
#pragma unroll
  for (int d = 1; d < 32; d *= 2) {
    const int left = __shfl_up_sync(~0u, sum, d);
    if (lane >= d) sum += left;
  }
  int at = sum - own;
#pragma unroll
  for (int i = 0; i < 4; i++) {
    if (lane * 4 + i < words) below[e * words + lane * 4 + i] = at;
    at += n[i];
  }
  if (lane == 31) total[e] = sum;
}

// All blocks: first[e] by a scan over the experts. Block b places the routes of rows 32 b .. 32 b + 31. Block 0 also cuts the tiles: those of an expert that has more rows
// than one tile come first, one behind the other, so that their weights come from card memory once; then one-tile experts, 48 rows to 8, so that a launch ends with short blocks.
__global__ void __launch_bounds__(Experts) place(const Work w, const int32_t* __restrict__ pick, const int32_t* __restrict__ live, int words, int most) {
  constexpr int Kinds = Tall / 8, Two = Kinds / 2;  // heights of a tile in panels of eight rows; two of them count in one word, 16 bits each
  __shared__ int32_t first[Experts], ahead[Experts / 32];
  __shared__ uint32_t cuts[Two][Experts / 32];
  const int e = threadIdx.x, lane = e & 31, warp = e >> 5;
  const int own = __ldg(w.count + e), pieces = (own + Tall - 1) / Tall, kind = pieces == 1 ? Kinds - (own + 7) / 8 : 0;  // 0: the tallest
  int sum = own;
  uint32_t tiles[Two];
#pragma unroll
  for (int k = 0; k < Two; k++) tiles[k] = k == kind / 2 ? uint32_t(pieces) << 16 * (kind & 1) : 0;
#pragma unroll
  for (int d = 1; d < 32; d *= 2) {
    const int a = __shfl_up_sync(~0u, sum, d);
    if (lane >= d) sum += a;
#pragma unroll
    for (int k = 0; k < Two; k++) {
      const uint32_t b = __shfl_up_sync(~0u, tiles[k], d);
      if (lane >= d) tiles[k] += b;
    }
  }
  if (lane == 31) {
    ahead[warp] = sum;
#pragma unroll
    for (int k = 0; k < Two; k++) cuts[k][warp] = tiles[k];
  }
  __syncthreads();
  sum -= own;
#pragma unroll 1
  for (int i = 0; i < warp; i++) sum += ahead[i];
  first[e] = sum;
  // Tiles before this expert's first: all of the taller kinds, and those of its kind in the experts before it.
  int cut = (tiles[kind / 2] >> 16 * (kind & 1) & 0xffff) - pieces, all = 0;
#pragma unroll 1
  for (int k = 0; k < Kinds; k++) {
    int n = 0, before = 0;
#pragma unroll 1
    for (int i = 0; i < Experts / 32; i++) {
      const int c = cuts[k / 2][i] >> 16 * (k & 1) & 0xffff;
      n += c;
      if (i < warp) before += c;
    }
    cut += k < kind ? n : k == kind ? before : 0;
    all += n;
  }
  __syncthreads();
#pragma unroll 1
  for (int i = blockIdx.x * Experts + e; i < most; i += gridDim.x * Experts) w.done[i] = 0;
  w.arrived[blockIdx.x * Experts + e] = 0;
  if (e < Span * Picks) {
    const int r = e / Picks, t = blockIdx.x * Span + r, at = t * Picks + e % Picks;
    if (t < *live) {
      const int x = __ldg(pick + at), cell = x * words + blockIdx.x;
#if BREAK == 9  // rows of one word fall on one place
      w.route[first[x] + __ldg(w.below + cell)] = at;
#else
      w.route[first[x] + __ldg(w.below + cell) + __popc(__ldg(w.word + cell) & ((1u << r) - 1))] = at;
#endif
    }
  }
  if (blockIdx.x == 0) {
    for (int i = 0; i < pieces; i++) {
      const int at = cut + i;
#ifdef WOVEN  // tall and short in turns, from both ends: tall ones are held up by their products, short ones by the bytes of their weights
      const int turn = 2 * at < all ? 2 * at : 2 * (all - 1 - at) + 1;
#else
      const int turn = at;
#endif
      w.tile[turn] = {e, sum + i * Tall, min(Tall, own - i * Tall), 0};
    }
    if (e == 0) *w.tiles = all;
  }
}
}  // namespace

int launch_group(const ReadExperts& a, const Work& w, cudaStream_t stream) {
  const int words = a.rows / Span;
  mark<<<words, Span * Picks, 0, stream>>>(a.pick, a.live, w.word, words);
  count<<<Experts / 8, 256, 0, stream>>>(w.word, w.below, w.count, words);
  static_assert(Span * DownParts == Experts);  // so a block clears its rows' counters, a thread one
  place<<<words, Experts, 0, stream>>>(w, a.pick, a.live, words, tiles_most(a.rows));
  return cudaGetLastError();
}
}  // namespace ink::read
