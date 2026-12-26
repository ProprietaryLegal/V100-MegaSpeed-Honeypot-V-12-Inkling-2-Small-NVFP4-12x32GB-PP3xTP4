// SPDX-License-Identifier: Apache-2.0
// The kernel of attend.cu: a round's rows against the keys, and how the blocks put their parts together.
//
// A block has one key head and a split of the keys: split 0 the round's own rows, which it makes; split n of a local layer the ring's tile n - 1 of 32 places;
// of a global layer every 39th tile, from n - 1 on, the next one on its way while one is in work. Every byte is asked for once: 512 threads bring one piece of
// sixteen bytes of K and one of V each, and all meet in shared memory. Then
//   warp r scores row r: one chain of tensor-core steps for 128 inner numbers of q . k, 16 of the position bias and one that puts out what the row must not see;
//   four warps a row, one on each quarter of the unit, multiply the weights by V, 32 columns each;
//   and crews of four warps put a quarter of a query's columns together from all splits, as soon as the parts show.
// Only live rows cost anything, and the short rounds of one to four rows have a quarter of the unit for each row's scores.
#pragma once
#include "common.cuh"

namespace {
struct Tile {
  int ahead;   // distance from the round's first row to the tile's first key; key i is that much less i before it
  bool there;  // some row sees one of its keys
};
__device__ __forceinline__ Tile tile_at(const Args& a, int pos, int ahead) { return {ahead, ahead > 0 && ahead - (Keys - 1) <= min(pos, a.reach)}; }
__device__ __forceinline__ Tile first_tile(const Args& a, int pos, int split) {
  if (!split) return {0, false};
  const int ahead = (a.far ? pos : pos % ink::Ring) - (split - 1) * Keys;
  return tile_at(a, pos, a.far || ahead > 0 ? ahead : ahead + ink::Ring);
}

struct Pieces {
  uint4 k, v, rel;
};
// One thread's share of a tile, from memory. `from`: its piece of K in the tile.
__device__ __forceinline__ Pieces ask(const Args& a, const Tile& tile, const uint4* from) {
  const int t = threadIdx.x, d = tile.ahead - (Keys - 1) + (t >> 1) - (BREAK == 2);
  Pieces p = {none(), none(), none()};
  if (tile.there) p.k = __ldcs(from), p.v = __ldcs(from + size_t(ink::KeyHeadsCard) * a.places * Chunks);  // read once a round, so the first that the second cache gives up
  if (t < 2 * (Keys - 1 + ink::Rows) && unsigned(d) < unsigned(ink::Reach)) p.rel = as<uint4>(a.table->rel[d] + (t & 1) * 8);
  return p;
}
__device__ __forceinline__ void stage(Shared& s, const Pieces& p, int made) {  // made: keys at the front that own_keys brings
  const int t = threadIdx.x, key = t >> 4, chunk = t & 15;
  if (key >= made) s.a[chunk][Queries + Keys - 1 - key] = p.k, s.v[key][chunk] = p.v;
  if (t < 2 * (Keys - 1 + ink::Rows)) s.a[Chunks + (t & 1)][Queries + (t >> 1)] = p.rel;
}

// One row, six heads, against the tile's 32 keys. The row sees `count` keys: those lo, lo + 1, .. before the round's first row. Leaves the weights, divided by the
// sum of all the block has seen for that query so far, in shared memory; `mass` is that sum.
__device__ __forceinline__ void score(Shared& s, int row, int ahead, int lo, int count, uint32_t lowered, bool real, float (&mass)[2]) {
  constexpr int All = Chunks + RelChunks;
  const int lane = threadIdx.x & 31, corner = (lane & 3) + (lane >> 4) * 4, key = ((lane >> 2) & 3) * 8 + corner;
  const uint4 *q = &s.a[0][row * 8 + corner], *k = &s.a[0][Queries + Keys - 1 - key];
  const uint32_t mask = unsigned(ahead - key - lo) < unsigned(count) ? lowered : Dark;
  float c[8] = {}, d[8] = {};
  uint4 q0 = q[0], k0 = k[0], q1 = q[Stride], k1 = k[Stride], q2 = q[2 * Stride], k2 = k[2 * Stride];
  INK_MMA_COLS(d, One, 0u, mask, 0u);
#pragma unroll 1
  for (int j = real ? 3 : All;; j += 3) {  // the next three pieces are asked for as soon as a register is free
    const bool more = j < All;
    q += 3 * Stride, k += 3 * Stride;
    INK_MMA_COLS(c, q0.x, q0.y, k0.x, k0.y);
    INK_MMA_COLS(d, q0.z, q0.w, k0.z, k0.w);
    if (more) q0 = q[0], k0 = k[0];
    if (j == Chunks - 1) k += row;  // the last two are the bank's
    INK_MMA_COLS(c, q1.x, q1.y, k1.x, k1.y);
    INK_MMA_COLS(d, q1.z, q1.w, k1.z, k1.w);
    if (more) q1 = q[Stride], k1 = k[Stride];
    INK_MMA_COLS(c, q2.x, q2.y, k2.x, k2.y);
    INK_MMA_COLS(d, q2.z, q2.w, k2.z, k2.w);
    if (!more) break;
    q2 = q[2 * Stride], k2 = k[2 * Stride];
  }
  static_assert(All == 18 && Chunks == 16);
#pragma unroll
  for (int n = 0; n < 2; ++n) {  // a lane has two heads, four keys of each
    const int at = row * 8 + (lane & 1) + n * 2 + (lane >> 4) * 4;
    const float *x = c + n * 2, *y = d + n * 2;
    const float e0 = volta::exp2(x[0] + y[0]), e1 = volta::exp2(x[1] + y[1]), e2 = volta::exp2(x[4] + y[4]), e3 = volta::exp2(x[5] + y[5]);
    const float all = mass[n] + volta::sum<8, 2>(e0 + e1 + e2 + e3), inverse = volta::rcp(all + Tiny);
    uint32_t* p = reinterpret_cast<uint32_t*>(&s.p[at][(key & ~7) + (lane & 2)]);
    p[0] = volta::halves(e0 * inverse, e1 * inverse), p[2] = volta::halves(e2 * inverse, e3 * inverse);
    if (!(lane & 14)) s.kept[at] = mass[n] * inverse, s.mass[at] = all;
    mass[n] = all;
  }
}

// One row, six heads, 32 columns: c, the weighted mean of V over the tiles before, becomes that over this one too.
__device__ __forceinline__ void add_values(const Shared& s, int row, float (&c)[8]) {
  const int lane = threadIdx.x & 31, group = (lane >> 2) & 3, corner = (lane & 3) + (lane >> 4) * 4, quarter = (threadIdx.x >> 5) & 3;
  const float *kept = &s.kept[row * 8 + (lane & 1) + (lane >> 4) * 4], kept0 = kept[0], kept1 = kept[2];
  const uint4* p = reinterpret_cast<const uint4*>(s.p[row * 8 + corner]);
  const uint2* v = reinterpret_cast<const uint2*>(&s.v[lane & 3][quarter * 4 + group]) + (lane >> 4);
  constexpr int Four = 4 * Chunks * 2;  // from a key's piece to that of the fourth after it
  uint4 w[Keys / 8];
  uint2 x[Keys / 4];
#pragma unroll
  for (int n = 0; n < Keys / 8; ++n) w[n] = p[n], x[2 * n] = v[2 * n * Four], x[2 * n + 1] = v[(2 * n + 1) * Four];
#pragma unroll
  for (int i = 0; i < 8; ++i) c[i] *= i & 2 ? kept1 : kept0;
#pragma unroll
  for (int n = 0; n < Keys / 8; ++n) {
    INK_MMA_ROWS(c, w[n].x, w[n].y, x[2 * n].x, x[2 * n].y);
    INK_MMA_ROWS(c, w[n].z, w[n].w, x[2 * n + 1].x, x[2 * n + 1].y);
  }
}

// An adding warp's means and their masses, for the merge. Neighbours two lanes apart exchange halves: then a lane has eight columns of one query.
__device__ __forceinline__ void hand_over(const Args& a, const Shared& s, int h, int split, int row, bool real, const float (&c)[8]) {
  const int lane = threadIdx.x & 31, q = (lane & 3) + (lane >> 4) * 4, chunk = ((threadIdx.x >> 5) & 3) * 4 + ((lane >> 2) & 3);
  const bool high = lane & 2;
  const uint32_t a0 = volta::halves(c[0], c[1]), a1 = volta::halves(c[4], c[5]), b0 = volta::halves(c[2], c[3]), b1 = volta::halves(c[6], c[7]);
  const uint32_t g0 = volta::swap(high ? a0 : b0, 2), g1 = volta::swap(high ? a1 : b1, 2);
  if (!real || q >= Share) return;
  const int query = row * ink::HeadsCard + h * Share + q;
  a.room->mean[query][chunk][split] = high ? make_uint4(g0, b0, g1, b1) : make_uint4(a0, g0, a1, g1);
  if (split != MISSING) a.room->mass[query][chunk][split] = s.mass[row * 8 + q];
}

// A crew of four warps: a quarter of a query's columns from the parts of all splits. A warp has eight columns, a lane one split (and the one 32 on).
template <int Crews>
__device__ __forceinline__ void merge(const Args& a, const Here& c, bool real, int64_t* stamps) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, units = c.live * ink::HeadsCard * 4;
  const bool two = lane + 32 < a.splits;
#pragma unroll 1
  for (int n = real ? blockIdx.x + (warp >> 2) * gridDim.x : 0; n < units; n += Crews * gridDim.x) {
    const int query = n >> 2, chunk = (n & 3) * 4 + (warp & 3), row = query / ink::HeadsCard, head = query % ink::HeadsCard;
    const half* w = a.wide + row * ink::WideOut;
    const float sink = __half2float(w[ink::AtSink + head]) * Log2e, gate = __half2float(w[ink::AtGate + head * Head + chunk * 8 + (lane >> 2)]);
    uint4* const mean = &a.room->mean[query][chunk][lane];
    uint32_t* const mass = reinterpret_cast<uint32_t*>(&a.room->mass[query][chunk][lane]);
    const int64_t until = clock64() + a.limit;
    uint4 m[2] = {none(), none()};
    uint32_t s[2] = {0, 0};
    bool wait, late;
    do {
      wait = false;
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        if (i && !two) break;
        m[i] = volta::fresh(mean + i * 32), s[i] = volta::fresh(mass + i * 32);
        wait |= m[i].x == ink::Empty || m[i].y == ink::Empty || m[i].z == ink::Empty || m[i].w == ink::Empty || s[i] == ink::Empty;
      }
      late = clock64() > until;
      if (real && wait && late) *a.status = 0xa77e0000u | (head / Share) << 8 | lane, a.round->live = 0;  // the launches behind this one see it and return
    } while (real && volta::any(wait) && !volta::any(late));
    if (real && volta::any(wait)) return;
    STAMP(8);
    float total = 0.f, v[8] = {};
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      if (real && (!i || two)) mean[i * 32] = make_uint4(ink::Empty, ink::Empty, ink::Empty, ink::Empty), mass[i * 32] = ink::Empty;
      const float part = BREAK == 5 && lane + i * 32 == a.splits - 1 ? 0.f : *reinterpret_cast<const float*>(&s[i]);
      const uint32_t halves[4] = {m[i].x, m[i].y, m[i].z, m[i].w};
      total += part;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 f = volta::floats(halves[j]);
        v[j * 2] = fmaf(f.x, part, v[j * 2]), v[j * 2 + 1] = fmaf(f.y, part, v[j * 2 + 1]);
      }
    }
    total = volta::sum<16, 1>(total) + (BREAK == 4 ? 0.f : volta::exp2(sink - a.down));
    const float open = BREAK == 10 ? 1.f : volta::rcp(1.f + volta::exp2(-Log2e * gate));
    const float y = volta::down<8>(v) * volta::rcp(total) * open;
    if (real && !(lane & 3)) a.out[query * Head + chunk * 8 + (lane >> 2)] = __float2half_rn(y);
    STAMP(9);
    if (!real) break;
  }
}

__global__ void __launch_bounds__(Threads, 1) attend(const __grid_constant__ Args a) {
  __shared__ Shared s;
  const int warp = threadIdx.x >> 5, crew = warp >> 2, h = blockIdx.x & 1, split = blockIdx.x >> 1;
  const bool own = !split;
  int64_t stamps[Stamps] = {};  // of a TRACE build
  STAMP(0);
  const Here c = here(a);
  if (c.live <= 0) return;
  STAMP(1);
  Tile tile = first_tile(a, c.pos, split);
  const uint4* from = reinterpret_cast<const uint4*>(c.kv) + (size_t(h) * a.places + (split - 1) * Keys) * Chunks + threadIdx.x;
  Pieces coming = ask(a, tile, from);
  STAMP(2);
  // The keys take some thousand clock ticks. Meanwhile one warp for each of the five parts below runs it once and leaves nothing behind.
  const int part = warp - (Warps - 5);
#pragma unroll 1
  for (int pass = a.rehearse ? 0 : 1; pass < 2; ++pass) {
    const bool real = pass;
    if (real || part == 0) queries<Warps, 8, Stride>(a, s.a[0], c, h, real);
    if (real ? own : part == 1) own_keys(a, s, c, h, real);
    STAMP(3);
    float mass[2] = {}, sums[2][8] = {};
#pragma unroll 1
    for (bool more = true; more;) {
      const int ahead = tile.ahead;
      more = false;
      if (real) {
        stage(s, coming, own ? c.live : 0);
        if (a.far && !own) {
          const Tile next = tile_at(a, c.pos, ahead - (a.splits - 1) * Keys);
          if (more = next.there) tile = next, from += (a.splits - 1) * Keys * Chunks, coming = ask(a, tile, from);
        }
        __syncthreads();
      }
      STAMP(4);
      if (real ? warp < c.live : part == 2)
        score(s, real ? warp : 0, ahead, own ? -warp - (BREAK == 8) : 1, own ? ink::Rows : min(c.pos, a.reach - warp + (BREAK == 1)), a.lowered, real, mass);
      STAMP(5);
      if (real) __syncthreads();
      if (real ? crew < c.live : part == 3) add_values(s, crew, sums[0]);
      if (real && crew + 4 < c.live) add_values(s, crew + 4, sums[1]);
      if (more) __syncthreads();
    }
    STAMP(6);
    if (real ? crew < c.live : part == 3) hand_over(a, s, h, split, crew, real, sums[0]);
    if (real && crew + 4 < c.live) hand_over(a, s, h, split, crew + 4, real, sums[1]);
    STAMP(7);
    if (real || part == 4) merge<Warps / 4>(a, c, real, stamps);
  }
  STAMP(10);
#ifdef TRACE
  if (!(threadIdx.x & 31))
    for (int n = 0; n < Stamps; ++n) a.room->trace[blockIdx.x][warp][n] = stamps[n];
#endif
}
}  // namespace
