// SPDX-License-Identifier: Apache-2.0
// The attention of the drafter's layer that sees the whole text (layers.cu, SeesAll). Its keys and values lie in 8 bits (models/inkling2/include/inkling2_kv8.h).
//
// A share has one key head, all eight rows of the block, so 48 queries, and every 36th tile of 64 old keys; split 0 begins with the sixteen keys of its own making. Behind a long text this is most of
// what the drafter reads, so nobody may wait for the memory twice, and the tensor cores have to be fed:
//   every byte comes from memory once a block of threads, and is opened once, into FP16 in shared memory, for all 48 queries;
//   it is asked for a whole tile before it is wanted, as soon as the registers it comes to are free;
//   four warps score, each 24 queries with half of the tile's keys, and twelve add, each 16 queries with half of the keys and 64 columns of V. So what a warp has read from shared memory goes into two or
//   three products: a unit reads 128 bytes a clock there, and one product of 8 x 8 x 4 takes 128.
// A tile takes two meetings: in the first part the scorers make weights out of K while V is put down, in the second the adders use both while the next K is put down.
// A weight is a part of all weights that its warp has seen for the query (after inkling2_attend/far.cuh, our own). `down`, taken off every score, keeps the sums inside FP32 for any text.
//
// A place that nobody sees is never read: behind the text's end there may be no memory at all, or what another conversation has left there.
#pragma once

namespace {
constexpr int TileBytes = Tile / kv8::Places * kv8::Slab, HalfTile = Tile / 2, FarScorers = 4, FarAdders = 12;
constexpr float Least = 1.17549435e-38f;  // so that nothing is divided by zero where a warp has seen no key yet
static_assert(kv8::codes_at(kv8::Key, 13, 6) == kv8::Slab + (6 * 8 + 5) * 16 && kv8::codes_at(kv8::Value, 13, 6) == kv8::Slab + (5 * 8 + 6) * 16 && kv8::scales_at(13) == kv8::Slab + 1024 + 5 * 16);
static_assert(FarScorers * 24 * HalfTile == Cut<true>::Queries * Tile && FarAdders * 16 * HalfTile * 64 == Cut<true>::Queries * Tile * Head && Warps == 24);

__device__ __forceinline__ uint4 from_memory(const char* p) {  // where it stands, there it is asked for: the compiler would put it off to the first use
  uint4 v;
  asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
__device__ __forceinline__ uint32_t word_from_memory(const char* p) {
  uint32_t v;
  asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}

// A tile's K, and its V, are 512 pieces of sixteen numbers, one behind the other in memory but for the scales behind every 64. Warps 0 to 11 have a piece of K a lane, warps 12 to 23 one of V; of the eight
// that neither score nor add, 4 to 7 have a second one of K, 8 to 11 one of V, where the others have their sums.
struct Load {
  uint4 code;
  uint32_t scale;  // of the group that the sixteen numbers belong to
};
template <kv8::Kind Kind>
struct Piece {
  int n;  // 0 to 511
  __device__ __forceinline__ int key() const { return (n >> 6) * kv8::Places + (Kind == kv8::Key ? n & 7 : n >> 3 & 7); }
  __device__ __forceinline__ int sixteen() const { return Kind == kv8::Key ? n >> 3 & 7 : n & 7; }
  __device__ __forceinline__ Load ask(const Keys<true>& s, int tile) const {
    Load to{};  // opens to zeros
    if (!s.old_seen(tile * Tile + key())) return to;
    const char* const from = s.from[Kind] + int64_t(tile) * TileBytes + (n >> 6) * kv8::Slab;
    to.code = from_memory(from + (n & 63) * kv8::Piece), to.scale = word_from_memory(from + kv8::Places * kv8::Channels + (key() & 7) * 4 * kv8::Groups + (sixteen() >> 1 ^ (BREAK == 36)) * 4);
    return to;
  }
  __device__ __forceinline__ void put(Keys<true>& s, const Load& from) const {
    uint4 two[2];
    kv8::open(from.code, from.scale, two);
    const int c = sixteen() * 2;
    if (Kind == kv8::Key) s.k[c][key_at(key())] = two[0], s.k[c + 1][key_at(key())] = two[1];
    else s.v[key()][chunk_at(key(), c)] = two[0], s.v[key()][chunk_at(key(), c + 1)] = two[1];
  }
};
__device__ __forceinline__ Piece<kv8::Key> k_of(int warps) { return {own_thread() + warps * 32}; }
__device__ __forceinline__ Piece<kv8::Value> v_of(int warps) { return {own_thread() + warps * 32}; }
__device__ __forceinline__ void hold(float (&c)[32], const Load& x) {
  c[24] = __uint_as_float(x.code.x), c[25] = __uint_as_float(x.code.y), c[26] = __uint_as_float(x.code.z), c[27] = __uint_as_float(x.code.w), c[28] = __uint_as_float(x.scale);
}
__device__ __forceinline__ Load held(const float (&c)[32]) {
  return {make_uint4(__float_as_uint(c[24]), __float_as_uint(c[25]), __float_as_uint(c[26]), __float_as_uint(c[27])), __float_as_uint(c[28])};
}

// A scoring warp: 24 queries with 32 keys. c: its sums, and from c[24] on what all weights of a query have come to so far. Leaves the tile's weights in p and in `kept` what is left of the older ones' part.
__device__ __forceinline__ void far_score(Keys<true>& s, int tile, float down, float (&c)[32]) {
  constexpr int Pitch = Cut<true>::Queries + 1, Eights = 3;
  const int t = own_thread(), lane = t & 31, corner = (lane & 3) + (lane >> 4) * 4, side = t >> 6, first = (t >> 5 & 1) * 24, group = (lane >> 2 & 3) * 8;
  const uint4* const q = &s.q[0][first + corner];
  const uint4* const k = &s.k[0][key_at(side * HalfTile + group + corner)];
#pragma unroll
  for (int i = 0; i < Eights * 8; ++i) c[i] = -down;
#pragma unroll 4
  for (int j = 0; j < Chunks; ++j) {
    const uint4 right = k[j * (Tile + 1)], left[Eights] = {q[j * Pitch], q[j * Pitch + 8], q[j * Pitch + 16]};
#pragma unroll
    for (int b = 0; b < Eights; ++b) INK_MMA_COLS(c + b * 8, left[b].x, left[b].y, right.x, right.y);
#pragma unroll
    for (int b = 0; b < Eights; ++b) INK_MMA_COLS(c + b * 8, left[b].z, left[b].w, right.z, right.w);
  }
  if (tile < 0 || !s.old_seen(tile * Tile) || !s.old_seen(tile * Tile + Tile - 1)) {  // somebody in this tile must not be seen
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int key = side * HalfTile + group + (lane & 2) + (i & 1) + (i >> 1) * 4;
      const bool dark = tile < 0 ? !own_seen(s.count, key) : !s.old_seen(tile * Tile + key);
#pragma unroll
      for (int row = 0; row < Eights * 2; ++row) {
        float& v = c[(row >> 1) * 8 + (row & 1) * 2 + (i & 1) + (i >> 1) * 4];
        v = dark ? Nothing : v;
      }
    }
  }
#pragma unroll
  for (int row = 0; row < Eights * 2; ++row) {  // a lane has six queries, four keys of each
    const float* const v = c + (row >> 1) * 8 + (row & 1) * 2;
    const int query = first + (row >> 1) * 8 + (lane & 1) + (row & 1) * 2 + (lane >> 4) * 4;
    const float e0 = volta::exp2(v[0]), e1 = volta::exp2(v[1]), e2 = volta::exp2(v[4]), e3 = volta::exp2(v[5]);
    float& mass = c[Eights * 8 + row];
    const float all = mass + volta::sum<8, 2>(e0 + e1 + e2 + e3), inverse = volta::rcp(all + Least);
    uint32_t* const p = reinterpret_cast<uint32_t*>(&s.p[side][query][group + (lane & 2)]);
    p[0] = halves(e0 * inverse, e1 * inverse), p[2] = halves(e2 * inverse, e3 * inverse);
    if (!(lane & 14)) s.kept[side][query] = BREAK == 37 ? 1.f : mass * inverse;
    mass = all;
  }
}

// An adding warp: the weights of sixteen queries times 64 columns of 32 keys' V. c, the weighted mean over the tiles before, becomes that over this one too.
__device__ __forceinline__ void far_add(const Keys<true>& s, float (&c)[32]) {
  const int t = own_thread(), lane = t & 31, warp = (t >> 5) - (Warps - FarAdders), corner = (lane & 3) + (lane >> 4) * 4, side = warp / 6, first = warp % 3 * 16, column = (warp / 3 & 1) * 8 + (lane >> 2 & 3) * 2 + (lane >> 4);
  const float* const kept = &s.kept[side][first + (lane & 1) + (lane >> 4) * 4];
#pragma unroll
  for (int row = 0; row < 4; ++row) {
    const float f = kept[(row >> 1) * 8 + (row & 1) * 2];
#pragma unroll
    for (int i = 0; i < 8; ++i) c[(row >> 1) * 16 + (i >> 2) * 8 + (row & 1) * 2 + (i & 1) + (i >> 1 & 1) * 4] *= f;
  }
  const uint4* const p = reinterpret_cast<const uint4*>(s.p[side][first + corner]);
  const uint4* const v = &s.v[side * HalfTile + (lane & 3)][chunk_at(lane & 3, column)];
  constexpr int Next = 8 * sizeof(s.p[0][0]) / sizeof(uint4);  // the eight queries behind these
#pragma unroll
  for (int n = 0; n < HalfTile / 8; ++n) {
    const uint4 left[2] = {p[n], p[n + Next]}, right[2] = {v[n * 8 * Chunks], v[(n * 8 + 4) * Chunks]};
#pragma unroll
    for (int i = 0; i < 4; ++i) INK_MMA_ROWS(c + i * 8, left[i >> 1].x, left[i >> 1].y, i & 1 ? right[0].z : right[0].x, i & 1 ? right[0].w : right[0].y);
#pragma unroll
    for (int i = 0; i < 4; ++i) INK_MMA_ROWS(c + i * 8, left[i >> 1].z, left[i >> 1].w, i & 1 ? right[1].z : right[1].x, i & 1 ? right[1].w : right[1].y);
  }
}

// An adding warp's means in FP16, [side][query][column].
__device__ __forceinline__ void far_means(Keys<true>& s, const float (&c)[32]) {
  const int t = own_thread(), lane = t & 31, warp = (t >> 5) - (Warps - FarAdders);
#pragma unroll
  for (int row = 0; row < 4; ++row) {
    half* const to = reinterpret_cast<half*>(s.mean[warp / 6][warp % 3 * 16 + (row >> 1) * 8 + (lane & 1) + (row & 1) * 2 + (lane >> 4) * 4]) + (warp / 3 & 1) * 64 + (lane >> 2 & 3) * 16 + (lane & 2);
    const float* const v = c + (row >> 1) * 16 + (row & 1) * 2;
#pragma unroll
    for (int i = 0; i < 4; ++i)  // i & 1: the next eight columns; i >> 1: the second product, columns 4 to 7 of both
      reinterpret_cast<uint32_t&>(to[(i & 1) * 8 + (i >> 1) * 4]) = halves(v[(i & 1) * 4 + (i >> 1) * 8], v[(i & 1) * 4 + (i >> 1) * 8 + 1]);
  }
}

__device__ __forceinline__ void far_attention(const InkDraftLayers& a, Shared& all) {
  using C = Cut<true>;
  Keys<true>& s = all.far;
  const int warp = own_thread() >> 5;
  if (!own_thread()) {  // what stays the same for the whole loop, in which every register is taken
    const InkDraftLayer& l = a.layer[SeesAll];
    const int side = again(all.share) % C::Groups, split = again(all.share) / C::Groups, pos = all.todo.pos;
#pragma unroll
    for (int kind = 0; kind < 2; ++kind) s.from[kind] = static_cast<const char*>(l.kv) + all.todo.slot * l.slot_bytes + (kind * Sides + side) * line_bytes(l.places);
    s.low = max(0, pos - l.sight - (BREAK == 32)), s.seen = pos - (BREAK == 31 ? 0 : all.todo.count) - s.low;
    // The tiles before the first key that is seen are nobody's. Split 0 comes last in each turn, because it has the block's own keys besides.
    s.first = s.low / Tile + (BREAK == 57) + (split ? split - 1 : C::Splits - 1), s.tiles = (pos + Tile - 1) / Tile, s.count = all.todo.count;
  }
  __syncthreads();
  float c[32] = {};
  Load one;
  auto bring_k = [&](int tile) {
    if (warp < 12) one = k_of(0).ask(s, tile);
    if (warp >= 4 && warp < 8) hold(c, k_of(8).ask(s, tile));
  };
  auto bring_v = [&](int tile) {
    if (warp >= 12) one = v_of(-12).ask(s, tile);
    else if (warp >= 8) hold(c, v_of(4).ask(s, tile));
  };
  auto put_k = [&] {
    if (warp < 12) k_of(0).put(s, one);
    if (warp >= 4 && warp < 8) k_of(8).put(s, held(c));
  };
  auto put_v = [&] {
    if (warp >= 12) v_of(-12).put(s, one);
    else if (warp >= 8) v_of(4).put(s, held(c));
  };
  int tile = again(s.first);
  bring_k(tile), bring_v(tile);
  queries<true>(a, a.layer[SeesAll], all, s, all.own->wide[0][0], tag_of(all.todo.uses + SeesAll), again(all.share) % C::Groups, 0);
  if (again(all.share) >= C::Groups) {
    put_k(), bring_k(tile + C::Splits);
  } else {  // the tile of its own keys, number -1: zeros behind them
    own_keys<true>(a, a.layer[SeesAll], all, &s, true, all.own->wide[0][0], tag_of(all.todo.uses + SeesAll), again(all.share) % C::Groups);
    const int t = own_thread();
    s.k[t % Chunks][key_at(Own + t / Chunks)] = none(), s.v[Own + t / Chunks][t % Chunks] = none();
    tile = -1;
  }
#pragma unroll 1
  while (tile < again(s.tiles)) {
    const int next = tile < 0 ? again(s.first) : tile + C::Splits;
    __syncthreads();
    if (warp < FarScorers) far_score(s, tile, a.layer[SeesAll].down, c);
    else if (tile >= 0) put_v(), bring_v(next);
    __syncthreads();
    if (warp >= Warps - FarAdders) far_add(s, c);
    else put_k(), bring_k(next + C::Splits);
    tile = next;
  }
  __syncthreads();
  if (warp >= Warps - FarAdders) far_means(s, c);
  const int t = own_thread(), lane = t & 31;
  if (warp < FarScorers && !(lane & 14)) {
#pragma unroll
    for (int row = 0; row < 6; ++row) s.mass[warp >> 1][(warp & 1) * 24 + (row >> 1) * 8 + (lane & 1) + (row & 1) * 2 + (lane >> 4) * 4] = c[24 + row];
  }
  __syncthreads();
  static_assert(C::Queries * Chunks == Threads);
  const int query = t / Chunks, chunk = t % Chunks, group = again(all.share) % C::Groups, split = again(all.share) / C::Groups;
  const float m0 = s.mass[0][query], m1 = BREAK == 38 ? 0.f : s.mass[1][query], inverse = volta::rcp(m0 + m1 + Least);
  const uint4 x = s.mean[0][query][chunk], y = s.mean[1][query][chunk];
  Parts<true>& to = all.own->far;
  const uint32_t part_tag = part_tag_of<true>(all, SeesAll);
  post(&to.mean[group][split][query][chunk], mark(rounded(times(plus(times(low(x), m0), times(low(y), m1)), inverse), times(plus(times(high(x), m0), times(high(y), m1)), inverse)), part_tag));
  if (t < C::Queries) post(&to.mass[group][split][t], make_uint2(mark(0u, part_tag), mark(__float_as_uint(s.mass[0][t] + s.mass[1][t]), part_tag)));
  __syncthreads();  // others will write where these lie
}
}  // namespace
