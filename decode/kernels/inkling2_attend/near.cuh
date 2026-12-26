// SPDX-License-Identifier: Apache-2.0
// A local layer: distances 0 to 1023, keys in a ring of 1088 places.
//
// A block has one key head and 32 keys: one of the ring's 34 tiles, or the round's own rows, which it makes. Four warps score four rows, each with the 32 keys
// in its registers as they come from memory; eight warps multiply the weights by V, which they too hold in registers. So nothing that comes from memory passes
// through shared memory, and what is left to do when the last key has come is one chain of products, a softmax and eight more products. A round of up to four rows,
// the common case, is one turn of the loop; five to eight rows are two. Then every block puts one query of its key head together (two when there are more than 35).
#pragma once
#include "common.cuh"

namespace {
namespace near {
constexpr int Keys = 32, Old = ink::Ring / Keys, Splits = Old + 1, Blocks = ink::KeyHeadsCard * Splits;  // split Old: the round's own keys
constexpr int Rows = 4, Scorers = 4, Adders = 8, Stride = Rows * 8 + 1;                                   // odd: a warp's pieces lie in different banks
static_assert(ink::Ring % Keys == 0 && Splits == NearSplits && Blocks <= 80 && Rows * Share == 2 * (Warps - Scorers));

struct Shared {
  uint4 q[Chunks + RelChunks][Stride];       // [inner numbers by eight][row * 8 + head]
  half p[Rows * 8][Keys];                    // the weights
  uint4 k[Keys][Chunks], v[Keys][Chunks];    // the round's own keys, in their block only; zero from the eighth on
};

// Distance from the round's first row to the first place of a tile of old keys, 1 to 1088; place i of the tile is that much less i away.
__device__ __forceinline__ int distance(int pos, int split) {
  const int ahead = pos % ink::Ring - split * Keys;
  return ahead > 0 ? ahead : ahead + ink::Ring;
}
// Does the split have a key that some row sees?
__device__ __forceinline__ bool brings(int pos, int split) { return split == Old || distance(pos, split) < min(pos, ink::Reach - 1 + (BREAK == 1)) + Keys; }

// One row, six heads, 32 keys: 128 inner numbers of q . k and 16 of the position bias (its bank at the key's distance stands where K stands) in two chains of
// tensor-core steps, and one step that puts out what the row must not see. Then the weights, divided by their sum, into shared memory, and the sum for the merge.
// The key at place i is `ahead - i` before the row where 1 .. seen are seen; its distance is that much plus `shift`.
__device__ __forceinline__ void score(const Args& a, Shared& s, const uint4 (&k)[Chunks], int slot, int ahead, int shift, int seen, float* mass) {
  const int lane = threadIdx.x & 31, corner = (lane & 3) + (lane >> 4) * 4, key = ((lane >> 2) & 3) * 8 + corner, before = ahead - key;
  const uint4* q = &s.q[0][slot * 8 + corner];
  const uint4* bank = reinterpret_cast<const uint4*>(a.table->rel[(before + shift - (BREAK == 2)) & (ink::Reach - 1)]);
  const uint4 b0 = bank[0], b1 = bank[1];
  float c[16] = {};
#pragma unroll
  for (int j = 0; j < Chunks; ++j) {
    const uint4 left = q[j * Stride];
    INK_MMA_COLS(c, left.x, left.y, k[j].x, k[j].y);
    INK_MMA_COLS(c + 8, left.z, left.w, k[j].z, k[j].w);
  }
  const uint4 r0 = q[Chunks * Stride], r1 = q[(Chunks + 1) * Stride];
  INK_MMA_COLS(c, r0.x, r0.y, b0.x, b0.y);
  INK_MMA_COLS(c + 8, r0.z, r0.w, b0.z, b0.w);
  INK_MMA_COLS(c, r1.x, r1.y, b1.x, b1.y);
  INK_MMA_COLS(c + 8, r1.z, r1.w, b1.z, b1.w);
  INK_MMA_COLS(c, One, 0u, unsigned(before - 1) < unsigned(seen) ? 0u : Dark, 0u);
#pragma unroll
  for (int n = 0; n < 2; ++n) {  // a lane has two heads, four keys of each
    const int head = (lane & 1) + n * 2 + (lane >> 4) * 4;
    const float *x = c + n * 2, *y = x + 8;
    const float e0 = volta::exp2(x[0] + y[0]), e1 = volta::exp2(x[1] + y[1]), e2 = volta::exp2(x[4] + y[4]), e3 = volta::exp2(x[5] + y[5]);
    const float sum = volta::sum<8, 2>(e0 + e1 + e2 + e3), inverse = volta::rcp(sum + Tiny);
    uint32_t* p = reinterpret_cast<uint32_t*>(&s.p[slot * 8 + head][(key & ~7) + (lane & 2)]);
    p[0] = volta::halves(e0 * inverse, e1 * inverse), p[2] = volta::halves(e2 * inverse, e3 * inverse);  // of the two idle heads too: nobody reads them
    if (head < Share && !(lane & 14) && int(blockIdx.x >> 1) != MISSING) mass[head * Splits] = sum;
  }
}

// One row, six heads, 64 columns: the weighted mean of V over the 32 keys, and out with it.
__device__ __forceinline__ void add_values(const Shared& s, const uint4 (&v)[Chunks], int slot, int side, uint4* mean) {
  const int lane = threadIdx.x & 31, head = (lane & 1) + (lane >> 4) * 4;
  const uint4* p = reinterpret_cast<const uint4*>(s.p[slot * 8 + (lane & 3) + (lane >> 4) * 4]);
  float c[16] = {};
#pragma unroll
  for (int n = 0; n < Keys / 4; n += 2) {
    const uint4 w = p[n / 2];
    INK_MMA_ROWS(c, w.x, w.y, v[n].x, v[n].y);
    INK_MMA_ROWS(c + 8, w.x, w.y, v[n].z, v[n].w);
    INK_MMA_ROWS(c, w.z, w.w, v[n + 1].x, v[n + 1].y);
    INK_MMA_ROWS(c + 8, w.z, w.w, v[n + 1].z, v[n + 1].w);
  }
  uint4 out[2];
  pieces(c, out);
  uint4* to = mean + (head * Chunks + side * 8 + ((lane >> 2) & 3) * 2 + ((lane >> 1) & 1)) * Splits;
  to[0] = out[0];
  if (head + 2 < Share) to[2 * Chunks * Splits] = out[1];
}

__global__ void __launch_bounds__(Threads, 1) attend(const __grid_constant__ Args a) {
  __shared__ Shared s;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, h = blockIdx.x & 1, split = blockIdx.x >> 1;
  const bool own = split == Old, scores = warp < Scorers, adds = !scores && warp < Scorers + Adders;
  int64_t stamps[Stamps] = {};  // of a TRACE build
  STAMP(0);
  const Here c = here(a);
  if (c.live <= 0) return;
  STAMP(1);
  Parts<Splits>& parts = a.room->near;
  if (brings(c.pos, split)) {
    const uint4 *k = reinterpret_cast<const uint4*>(c.kv) + (h * ink::Ring + split * Keys) * Chunks, *v = k + ink::KeyHeadsCard * ink::Ring * Chunks;
    if (own) {
      own_keys<false>(a, c, h, s.k, s.v);
      const int rest = ink::Rows * Chunks + threadIdx.x;
      if (rest < Keys * Chunks) s.k[0][rest] = s.v[0][rest] = none();
      __syncthreads();
      k = s.k[0], v = s.v[0];
    }
    // What a scoring or adding warp needs from memory it asks for before anything is computed.
    uint4 piece[Chunks];
    if (scores) {
      k += (((lane >> 2) & 3) * 8 + (lane & 3) + (lane >> 4) * 4) * Chunks;  // a lane has one key
#pragma unroll
      for (int n = 0; n < Chunks; ++n) piece[n] = k[n];
    } else if (adds) {
      v += (lane & 3) * Chunks + ((warp - Scorers) & 1) * 8 + ((lane >> 2) & 3) * 2 + (lane >> 4);  // every fourth key, eight columns
#pragma unroll
      for (int n = 0; n < Keys / 4; ++n) piece[n] = v[n * 4 * Chunks];
    }
    STAMP(2);
    const int slot = scores ? warp : (warp - Scorers) >> 1, ahead = distance(c.pos, split);  // the warp's row of the four
    int first = 0;
    do {
      if (!scores) queries<false, Rows>(a, s.q, c.pos, h, first, Scorers);  // the scoring warps have their registers full
      __syncthreads();
      STAMP(3);
      const int row = first + slot;
      if (scores && row < c.live)
        score(a, s, piece, slot, own ? row + 1 + (BREAK == 8) : ahead, own ? -1 - (BREAK == 8) : row,
              own ? ink::Rows : min(c.pos, ink::Reach - 1 - row + (BREAK == 1)), &parts.mass[h][row][0][split]);
      STAMP(4);
      __syncthreads();
      STAMP(5);
      if (adds && row < c.live) add_values(s, piece, slot, (warp - Scorers) & 1, &parts.mean[h][row][0][0][split]);
      first += Rows;
      if (first < c.live) __syncthreads();
    } while (first < c.live);
  }
  STAMP(6);
  auto there = [&](int n) { return n < Splits - (BREAK == 5) && brings(c.pos, n); };
#pragma unroll 1
  for (int n = split; n < c.live * Share; n += Splits)
    if (!put_together<Splits>(a, parts, h, n / Share, n % Share, 0.f, there, stamps)) break;
  STAMP(10);
#ifdef TRACE
  if (!lane)
    for (int n = 0; n < Stamps; ++n) a.room->trace[blockIdx.x][warp][n] = stamps[n];
#endif
}
}  // namespace near
}  // namespace
