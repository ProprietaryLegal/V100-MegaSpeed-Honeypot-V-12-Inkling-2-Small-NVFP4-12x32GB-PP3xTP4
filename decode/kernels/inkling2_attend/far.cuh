// SPDX-License-Identifier: Apache-2.0
// A global layer whose keys and values lie in 8 bits (inkling2_kv8.h): a round's rows against every earlier position of a long conversation.
//
// A block has one key head and every 40th tile of 32 old keys; split 0 makes the round's own keys too, one more tile. Over the tiles nobody waits for anybody: a warp takes eight queries (the
// heads of all rows one behind the other, six a row, so it may have heads of two rows) through every so-many-th tile of its block by itself, the codes in its registers as they come from memory:
//   K: a lane has one key; two chains of tensor-core steps give the scores;
//   the weights, as parts of all weights the warp has seen, go through 512 bytes of shared memory, because the next product wants them turned;
//   V: a lane has eight keys, sixteen channels of each; the sums stay in the warp's registers from tile to tile.
// The next K leaves as soon as the last one is used up, while V is still awaited, and the other way round. So the memory sets the pace, not the way to it. The warps of the other queries read the
// same tiles at about the same time, and find them in the unit's first cache.
// Then the block adds its warps' parts up, in their order, and `merge` (keys.cuh) the blocks'.
#pragma once
#include "keys.cuh"

namespace {
namespace far_keys {
namespace kv8 = ink::kv8;
constexpr int Threads = 384, Warps = Threads / 32, Splits = FarSplits;  // 168 registers a thread: room for a K and a V on their way beside the sums
constexpr int Eight = 8, Queries = ink::Rows * Share, Pitch = Queries + 1;  // an odd pitch: the pieces a warp asks for lie in different banks
constexpr int Tile = Keys / kv8::Places * kv8::Slab;                        // bytes

struct Shared {
  uint4 q[Chunks + RelChunks][Pitch];  // q and r: [inner numbers by eight][row * 6 + head]
  uint4 own[2][Tile / 16];             // K, V: the round's own keys as they lie in memory
  half p[Warps][Eight][Keys];          // of a warp: the weights of its tile
  uint4 mean[Warps][Eight][Chunks];    // the warps' parts: weighted means of V, FP16, and the sums of the weights
  float mass[Warps][Eight];
};

__device__ __forceinline__ uint4 from_memory(const char* p) {  // where it stands, there it is asked for: the compiler would put it off to the first use
  uint4 v;
  asm volatile("ld.global.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
__device__ __forceinline__ uint32_t word_from_memory(const char* p) {
  uint32_t v;
  asm volatile("ld.global.u32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}

struct TileK {  // a lane's key: 128 codes, four scales
  uint4 code[kv8::Channels / kv8::Piece], scale;
  static __device__ __forceinline__ int place() { return (threadIdx.x >> 2 & 3) * 8 + (threadIdx.x & 3) + (threadIdx.x >> 4 & 1) * 4; }
  __device__ __forceinline__ void ask(const char* tile) {
#pragma unroll
    for (int j = 0; j < 8; ++j) code[j] = from_memory(tile + kv8::codes_at(kv8::Key, place(), j));
    scale = from_memory(tile + kv8::scales_at(place()));
  }
  __device__ __forceinline__ void take(const char* shared) {
#pragma unroll
    for (int j = 0; j < 8; ++j) code[j] = as<uint4>(shared + kv8::codes_at(kv8::Key, place(), j));
    scale = as<uint4>(shared + kv8::scales_at(place()));
  }
};
struct TileV {  // every fourth key, sixteen channels of each, and their group's scale
  uint4 code[Keys / 4];
  uint32_t scale[Keys / 4];
  static __device__ __forceinline__ int place(int n) { return n * 4 + (threadIdx.x & 3); }
  static __device__ __forceinline__ int piece() { return (threadIdx.x >> 4 & 1) + 2 * (threadIdx.x >> 2 & 3); }
  static __device__ __forceinline__ int64_t scale_at(int n) { return kv8::scales_at(place(n)) + ((piece() >> 1) ^ (BREAK == 11)) * 4; }
  __device__ __forceinline__ void ask(const char* tile) {
#pragma unroll
    for (int n = 0; n < Keys / 4; ++n) code[n] = from_memory(tile + kv8::codes_at(kv8::Value, place(n), piece())), scale[n] = word_from_memory(tile + scale_at(n));
  }
  __device__ __forceinline__ void take(const char* shared) {
#pragma unroll
    for (int n = 0; n < Keys / 4; ++n) code[n] = as<uint4>(shared + kv8::codes_at(kv8::Value, place(n), piece())), scale[n] = as<uint32_t>(shared + scale_at(n));
  }
};

__device__ __forceinline__ int64_t line(const Args& a) { return int64_t(a.places) * (kv8::Slab / kv8::Places); }  // bytes from one key head's keys, or values, to the next one's

// The round's own keys and values in 8 bits, as later rounds will read them, so that no word hangs on how the rounds were cut: into the conversation's memory, and into shared memory, where the
// places behind the last row read as zeros. A warp has one row's K or V, a lane four numbers.
__device__ __forceinline__ void own_tile(const Args& a, Shared& s, const Here& c, int h) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  if (warp < 2 && lane >= c.live) s.own[warp][kv8::scales_at(lane) / 16] = none();
#pragma unroll 1
  for (int n = warp; n < 2 * c.live; n += Warps) {
    const int kind = n & 1, j = n >> 1, place = c.pos + j;
    const NewRow row = new_row(a, c, h, j, kind);
    const float(&x)[4] = row.x;
    float least = fminf(fminf(x[0], x[1]), fminf(x[2], x[3])), largest = fmaxf(fmaxf(x[0], x[1]), fmaxf(x[2], x[3]));
#pragma unroll
    for (int d = 4; d; d /= 2) least = fminf(least, volta::swap(least, d)), largest = fmaxf(largest, volta::swap(largest, d));
    const kv8::Scale g = kv8::scale_of(least, largest, 0.f * row.square);
    const uint32_t word = kv8::word(g, x[0], x[1], x[2], x[3]);
    char *const there = reinterpret_cast<char*>(c.kv) + (kind * ink::KeyHeadsCard + h) * line(a), *const here = reinterpret_cast<char*>(s.own[kind]);
    const kv8::Kind of = kind ? kv8::Value : kv8::Key;
    reinterpret_cast<uint32_t*>(there + kv8::codes_at(of, place, lane >> 2))[lane & 3] = word;
    reinterpret_cast<uint32_t*>(here + kv8::codes_at(of, j, lane >> 2))[lane & 3] = word;
    if (!(lane & 7)) {
      reinterpret_cast<uint32_t*>(there + kv8::scales_at(BREAK == 12 ? place ^ 1 : place))[lane >> 3] = g.word;
      reinterpret_cast<uint32_t*>(here + kv8::scales_at(j))[lane >> 3] = g.word;
    }
    if (BREAK != 9) *row.history = row.raw;
  }
}

// Eight queries against a tile's 32 keys: 128 inner numbers of q . k; where some row is less than 1,024 places away, sixteen of the position bias for each of the group's rows (the bank at the
// key's distance stands where K stands) and one that puts out what the row must not see. `ahead`: from the round's first row back to the tile's first key; 0: the round's own keys. When the keys
// are used up `next` asks for others. Leaves the weights, divided by the sum of all the warp has seen, in shared memory; mass: that sum; kept: what is left of the older tiles' part.
template <bool Own, class Next>
__device__ __forceinline__ void score(const Args& a, Shared& s, const TileK& k, const Here& c, int warp, int group, int ahead, Next next, float (&mass)[2], float (&kept)[2]) {
  const int lane = threadIdx.x & 31, corner = (lane & 3) + (lane >> 4) * 4, key = TileK::place(), first = group * Eight;
  const uint4* const q = &s.q[0][first + corner];
  float x[8], y[8];  // of a lane: two heads, four keys of each
#pragma unroll
  for (int i = 0; i < 8; ++i) x[i] = -a.down, y[i] = 0.f;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const uint32_t scale = j < 2 ? k.scale.x : j < 4 ? k.scale.y : j < 6 ? k.scale.z : k.scale.w;
    const half2 by = kv8::twice(scale, 0x1010), from = kv8::twice(scale, 0x3232);
    const uint4 q0 = q[2 * j * Pitch], q1 = q[(2 * j + 1) * Pitch];
    const uint2 k0 = kv8::open(k.code[j].x, by, from), k1 = kv8::open(k.code[j].y, by, from), k2 = kv8::open(k.code[j].z, by, from), k3 = kv8::open(k.code[j].w, by, from);
    INK_MMA_COLS(x, q0.x, q0.y, k0.x, k0.y);
    INK_MMA_COLS(y, q0.z, q0.w, k1.x, k1.y);
    INK_MMA_COLS(x, q1.x, q1.y, k2.x, k2.y);
    INK_MMA_COLS(y, q1.z, q1.w, k3.x, k3.y);
  }
  next();
  if (Own || ahead - (Keys - 1) < ink::Reach) {
    const uint4 r0 = q[Chunks * Pitch], r1 = q[(Chunks + 1) * Pitch];
#pragma unroll 1
    for (int row = first / Share; row <= min((first + Eight - 1) / Share, c.live - 1); ++row) {
      const int d = ahead + row - key - (BREAK == 2);
      const bool sees = Own ? key <= row + (BREAK == 8) : key < ahead;
      const uint32_t mine = (first + corner) / Share == row ? ~0u : 0u;
      uint4 b0 = none(), b1 = none();
      if (unsigned(d) < unsigned(ink::Reach)) b0 = as<uint4>(a.table->rel[d]), b1 = as<uint4>(a.table->rel[d] + 8);
      INK_MMA_COLS(x, r0.x & mine, r0.y & mine, b0.x, b0.y);
      INK_MMA_COLS(y, r0.z & mine, r0.w & mine, b0.z, b0.w);
      INK_MMA_COLS(x, r1.x & mine, r1.y & mine, b1.x, b1.y);
      INK_MMA_COLS(y, r1.z & mine, r1.w & mine, b1.z, b1.w);
      INK_MMA_COLS(x, One & mine, 0u, sees ? 0u : Dark, 0u);
    }
  }
#pragma unroll
  for (int n = 0; n < 2; ++n) {
    const float *u = x + n * 2, *w = y + n * 2;
    const float e0 = volta::exp2(u[0] + w[0]), e1 = volta::exp2(u[1] + w[1]), e2 = volta::exp2(u[4] + w[4]), e3 = volta::exp2(u[5] + w[5]);
    const float all = mass[n] + volta::sum<8, 2>(e0 + e1 + e2 + e3), inverse = volta::rcp(all + Tiny);
    uint32_t* const p = reinterpret_cast<uint32_t*>(&s.p[warp][(lane & 1) + n * 2 + (lane >> 4) * 4][(key & ~7) + (lane & 2)]);
    p[0] = volta::halves(e0 * inverse, e1 * inverse), p[2] = volta::halves(e2 * inverse, e3 * inverse);
    kept[n] = BREAK == 14 ? 1.f : mass[n] * inverse, mass[n] = all;
  }
}

// The weights times V: `mean`, the weighted mean over the tiles before, becomes that over this one too. mean[m][i] is query (lane & 1) + (i & 2) + 4 (lane >> 4) of the group,
// channel 32 (quad pair) + 16 (i >> 2) + 4 m + (lane & 2) + (i & 1).
template <class Next>
__device__ __forceinline__ void add(const Shared& s, const TileV& v, int warp, const float (&kept)[2], Next next, float (&mean)[4][8]) {
  const int lane = threadIdx.x & 31;
  const uint4* const p = reinterpret_cast<const uint4*>(s.p[warp][(lane & 3) + (lane >> 4) * 4]);
  uint4 weights[Keys / 8];
#pragma unroll
  for (int n = 0; n < Keys / 8; ++n) weights[n] = p[n];
#pragma unroll
  for (int i = 0; i < 32; ++i) mean[i >> 3][i & 7] *= kept[(i >> 1) & 1];
#pragma unroll
  for (int n = 0; n < Keys / 4; ++n) {
    const uint32_t w0 = n & 1 ? weights[n >> 1].z : weights[n >> 1].x, w1 = n & 1 ? weights[n >> 1].w : weights[n >> 1].y;
    const half2 by = kv8::twice(v.scale[n], 0x1010), from = kv8::twice(v.scale[n], 0x3232);
    const uint32_t code[4] = {v.code[n].x, v.code[n].y, v.code[n].z, v.code[n].w};
#pragma unroll
    for (int m = 0; m < 4; ++m) {
      const uint2 four = kv8::open(code[m], by, from);
      INK_MMA_ROWS(mean[m], w0, w1, four.x, four.y);
    }
  }
  next();
}

// A warp's part, for the block.
__device__ __forceinline__ void leave(Shared& s, int warp, const float (&mean)[4][8], const float (&mass)[2]) {
  const int lane = threadIdx.x & 31;
#pragma unroll
  for (int n = 0; n < 2; ++n) {
    const int query = (lane & 1) + n * 2 + (lane >> 4) * 4;
    uint32_t* const to = reinterpret_cast<uint32_t*>(s.mean[warp][query]) + (lane >> 2 & 3) * 16 + (lane >> 1 & 1);  // two channels a word
#pragma unroll
    for (int m = 0; m < 4; ++m) to[m * 2] = volta::halves(mean[m][n * 2], mean[m][n * 2 + 1]), to[8 + m * 2] = volta::halves(mean[m][4 + n * 2], mean[m][4 + n * 2 + 1]);
    if (!(lane & 14)) s.mass[warp][query] = mass[n];
  }
}

// The block's part out of its warps', for `merge`: a lane has eight channels of a query. Always in the same order, so that a round gives the same bits every time.
__device__ __forceinline__ void together(const Args& a, const Shared& s, const Here& c, int h, int split, int groups, int subs) {
#pragma unroll 1
  for (int n = threadIdx.x; n < c.live * Share * Chunks; n += Threads) {
    const int query = n / Chunks, chunk = n % Chunks, row = query / Share, at = row * ink::HeadsCard + h * Share + query - row * Share;
    float total = 0.f, v[8] = {};
#pragma unroll 1
    for (int warp = query / Eight; warp < groups * (subs - (BREAK == 13)); warp += groups) {
      const float part = s.mass[warp][query % Eight];
      const uint4 got = s.mean[warp][query % Eight][chunk];
      const uint32_t halves[4] = {got.x, got.y, got.z, got.w};
      total += part;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 f = volta::floats(halves[j]);
        v[j * 2] = fmaf(f.x, part, v[j * 2]), v[j * 2 + 1] = fmaf(f.y, part, v[j * 2 + 1]);
      }
    }
    const float inverse = volta::rcp(total + Tiny);
    a.room->mean[at][chunk][split] =
        make_uint4(volta::halves(v[0] * inverse, v[1] * inverse), volta::halves(v[2] * inverse, v[3] * inverse), volta::halves(v[4] * inverse, v[5] * inverse), volta::halves(v[6] * inverse, v[7] * inverse));
    if (split != MISSING) a.room->mass[at][chunk][split] = total;
  }
}

__global__ void __launch_bounds__(Threads, 1) attend(const __grid_constant__ Args a) {
  __shared__ Shared s;
  const int warp = threadIdx.x >> 5, h = blockIdx.x & 1, split = blockIdx.x >> 1;
  int64_t stamps[Stamps] = {};  // of a TRACE build
  STAMP(0);
  const Here c = here(a);
  if (c.live <= 0) return;
  STAMP(1);
  const int groups = (c.live * Share + Eight - 1) / Eight, subs = Warps / groups, group = warp % groups, sub = warp / groups;  // 1 to 8 rows: 1 2 3 3 4 5 6 6 groups, 12 6 4 4 3 2 2 2 warps each
  // The old tiles go to splits 1, 2 .. 39, 0, 1 .., each time round to the next of a group's warps.
  const int onward = subs * Splits, first = (split + Splits - 1) % Splits + sub * Splits, tiles = (c.pos + Keys - 1) / Keys;
  int left = sub < subs ? (tiles - first + onward - 1) / onward : 0;  // of this warp; not over 0: none
  int ahead = c.pos - first * Keys;                                   // from the round's first row back to the tile's first key
  const char* at = reinterpret_cast<const char*>(c.kv) + h * line(a) + int64_t(first) * Tile;
  TileK k;
  TileV v;
  if (left > 0) k.ask(at), v.ask(at + ink::KeyHeadsCard * line(a));
  STAMP(2);
  queries<Warps, Share, Pitch>(a, s.q[0], c, h, true);
  if (!split) own_tile(a, s, c, h);
  __syncthreads();
  STAMP(3);
  float mean[4][8] = {}, mass[2] = {}, kept[2];
#pragma unroll 1
  while (left > 0) {
    const int now = ahead;
    --left, ahead -= onward * Keys, at += int64_t(onward) * Tile;
    score<false>(a, s, k, c, warp, group, now, [&] { if (left) k.ask(at); }, mass, kept);
    __syncwarp();
    add(s, v, warp, kept, [&] { if (left) v.ask(at + ink::KeyHeadsCard * line(a)); }, mean);
  }
  STAMP(4);
  if (!split && !sub) {
    k.take(reinterpret_cast<const char*>(s.own[0])), v.take(reinterpret_cast<const char*>(s.own[1]));
    score<true>(a, s, k, c, warp, group, 0, [] {}, mass, kept);
    __syncwarp();
    add(s, v, warp, kept, [] {}, mean);
  }
  if (sub < subs) leave(s, warp, mean, mass);
  STAMP(5);
  __syncthreads();
  together(a, s, c, h, split, groups, subs);
  STAMP(7);
  merge<Warps / 4>(a, c, true, stamps);
  STAMP(10);
#ifdef TRACE
  if (!(threadIdx.x & 31))
    for (int n = 0; n < Stamps; ++n) a.room->trace[blockIdx.x][warp][n] = stamps[n];
#endif
}
}  // namespace far_keys
}  // namespace
