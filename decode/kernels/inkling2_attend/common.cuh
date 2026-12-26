// SPDX-License-Identifier: Apache-2.0
// Sizes, arguments and memory of attend.cu, and what becomes of a round's new rows: their queries, their keys and values.
#pragma once
#include "attend.h"

#include "../../../models/inkling2/include/inkling2_abi.h"
#include "../../../models/inkling2/include/inkling2_kv8.h"
#include "volta.cuh"

#ifndef KV8
#define KV8 0  // 1: the global layers' keys and values in 8 bits (inkling2_kv8.h, far.cuh)
#endif

#ifndef BREAK  // 1 to 14: builds that must fail the test
#define BREAK 0
#endif
#ifndef MISSING  // a split that never hands over its masses: for the test of the waiting
#define MISSING -1
#endif
#ifdef TRACE  // a build that writes down when each part of a block was done, for clock.py
#define STAMP(n) stamps[n] = clock64()
#else
#define STAMP(n)
#endif

namespace {
using ink::Head;
constexpr int Chunks = Head / 8, RelChunks = ink::Rel / 8, Share = ink::HeadsCard / ink::KeyHeadsCard;  // Share: query heads a key head serves
constexpr int Threads = 512, Warps = Threads / 32;  // warp w is on quarter w % 4 of the compute unit
constexpr int Keys = 32;                            // a tile: the keys a block takes at a time
constexpr int Queries = ink::Rows * 8;              // places: six heads a row and two idle ones
constexpr int OutRow = ink::HeadsCard * Head, Side = ink::KeyHeadsCard * Head;  // columns of a row of the output; of K, and of V
constexpr int NearSplits = ink::Ring / Keys + 1, FarSplits = 40, Stamps = 16;   // split 0: the round's own keys; the others: the keys in memory
constexpr float Log2e = 1.4426950408889634f, Root = 0.08838834764831845f;      // 1 / sqrt(128)
constexpr float ClipKey = 22.627416997969522f, ClipRel = 8.f, Eps = 1.e-6f;
constexpr float Tiny = 1.e-37f;                                      // keeps the reciprocal of an empty sum finite
constexpr uint32_t One = 0x3c00u, Dark = BREAK == 7 ? 0u : 0xfbffu;  // 1 and -65504 as FP16
static_assert(ink::AtQ == 0 && ink::AtKDyn == ink::AtK + Side && ink::AtVDyn == ink::AtV + Side && ink::WideOut % 8 == 0 && ink::Ring % Keys == 0);

struct Table {                                     // one layer on one card
  half rel[ink::Reach][ink::Rel];                  // the bank of the position bias, a row a distance
  float q_scale[ink::HeadsCard][Head], r_scale[ink::HeadsCard][ink::Rel];
  float taps[2][ink::Taps][Side];                  // K, V; lag 0 with the 1 that stands for the unweighted input
};

// What the blocks of a launch leave for each other: for every query (row * 12 + head) and eight of its columns, from every split the mean of V over the split's
// keys and the sum of their weights. A word that has not arrived is ink::Empty; the one lane that reads a place empties it again.
struct Room {
  uint4 mean[ink::Rows * ink::HeadsCard][Chunks][FarSplits];  // FP16
  float mass[ink::Rows * ink::HeadsCard][Chunks][FarSplits];
#ifdef TRACE
  int64_t trace[2 * FarSplits][Warps][Stamps];
#endif
};

struct Args {
  const half* wide;
  ink::Round* round;
  half *kv, *history;  // slot 0. In 8 bits `kv` is the first slab's address
  const Table* table;
  half* out;
  Room* room;
  uint32_t* status;
  int64_t kv_step, history_step, limit;  // bytes from slot to slot; clock ticks
  int places, splits;
  int reach;         // the largest distance a row sees
  float down;        // all scores are lowered by that much, so that 2^score stays inside FP32
  uint32_t lowered;  // the same as FP16, negative
  bool far;          // a global layer: positions lie one behind the other, tau, taps of the row's own
  bool rehearse;     // run the later parts once for nothing while the keys are on the way, so that their code is there when the keys are
};

struct Here {  // the round and its conversation
  int pos, live;
  half *kv, *history;
};

// A block's shared memory. Left in `a`: q and r of the queries, [inner numbers by eight][row * 8 + head]. Right in it: the tile's keys, [..][31 - key], and
// under them the bank of the position bias, [..][31 - key + row]: what stands there belongs to the distance of that row and key.
struct Shared {
  uint4 a[Chunks + RelChunks][Queries + Keys + ink::Rows];
  uint4 v[Keys][Chunks];
  half p[Queries][Keys];               // the tile's weights as parts of all the weights the block has seen
  float kept[Queries], mass[Queries];  // what the older tiles' part of them is now; their sum
};
constexpr int Stride = Queries + Keys + ink::Rows;

__device__ __forceinline__ uint4 none() { return make_uint4(0, 0, 0, 0); }
template <class T, class P> __device__ __forceinline__ const T& as(const P* p) { return *reinterpret_cast<const T*>(p); }

__device__ __forceinline__ Here here(const Args& a) {
  const int4 head = as<int4>(a.round);  // step, slot, pos, live
  return {head.z, head.w, reinterpret_cast<half*>(reinterpret_cast<char*>(a.kv) + head.y * a.kv_step),
          reinterpret_cast<half*>(reinterpret_cast<char*>(a.history) + head.y * a.history_step)};
}

// q and r of key head h's queries, scaled, clipped, times tau, 1 / sqrt(128) and log2(e), into shared memory: [inner numbers by eight][Pitch], a row's six heads side by side, rows PerRow apart.
// Half a warp has one query, a lane eight numbers of q and one of r. Rows 0 and 1 fall to warps 0 to 5.
template <int Warps, int PerRow, int Pitch>
__device__ __forceinline__ void queries(const Args& a, uint4* to, const Here& c, int h, bool real) {
  const int lane = threadIdx.x & 31, chunk = lane & 15;
#pragma unroll 1
  for (int n = (real ? (threadIdx.x >> 5) * 2 : 0) + (lane >> 4); n < c.live * Share; n += 2 * Warps) {
    const int row = n / Share, head = h * Share + n - row * Share, at = row * PerRow + n - row * Share;
    const half* w = a.wide + row * ink::WideOut;
    const float* scale = a.table->q_scale[head] + chunk * 8;
    const uint4 raw = as<uint4>(w + head * Head + chunk * 8);
    const float4 scale0 = as<float4>(scale), scale1 = as<float4>(scale + 4);
    float r = __half2float(w[ink::AtR + head * ink::Rel + chunk]) * a.table->r_scale[head][chunk];
    const float2 x0 = volta::floats(raw.x), x1 = volta::floats(raw.y), x2 = volta::floats(raw.z), x3 = volta::floats(raw.w);
    float x[8] = {x0.x * scale0.x, x0.y * scale0.y, x1.x * scale0.z, x1.y * scale0.w, x2.x * scale1.x, x2.y * scale1.y, x3.x * scale1.z, x3.y * scale1.w};
    float square = 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j) square += x[j] * x[j];
    float tau = Log2e;
    if (a.far && BREAK != 6) tau *= 1.f + 0.1f * 0.6931471805599453f * volta::log2(fmaxf(float(c.pos + row + 1) * (1.f / 8192.f), 1.f));
    const float f = fminf(ClipKey * volta::rsqrt(volta::sum<8, 1>(square)), 1.f) * Root * tau;
    r *= fminf(ClipRel * volta::rsqrt(volta::sum<8, 1>(r * r)), 1.f) * tau;
#pragma unroll
    for (int j = 0; j < 8; ++j) x[j] *= f;
    if (!real) break;
    to[chunk * Pitch + at] = make_uint4(volta::halves(x[0], x[1]), volta::halves(x[2], x[3]), volta::halves(x[4], x[5]), volta::halves(x[6], x[7]));
    reinterpret_cast<half*>(&to[(Chunks + (chunk >> 3)) * Pitch + at])[chunk & 7] = __float2half_rn(r);
  }
}

struct NewRow {  // a lane's four neighbouring numbers of a new row's K or V
  float x[4], square;  // square: of the whole before its norm; not finite where one of its numbers is not
  uint2 raw;           // as they came from the wide multiply: for the history
  uint2* history;      // their place in it
};
// A warp makes one row's K or V of key head h: the short convolution along the rows, then the clip (K) or the norm (V).
__device__ __forceinline__ NewRow new_row(const Args& a, const Here& c, int h, int j, int kind) {
  const int lane = threadIdx.x & 31, column = h * Head + lane * 4;
  const half* wide = a.wide + j * ink::WideOut + (kind ? ink::AtV : ink::AtK) + column;
  uint2 y[ink::Taps];
  float4 tap[ink::Taps];
#pragma unroll
  for (int lag = 0; lag < ink::Taps; ++lag) {
    const half* old = c.history + ((c.pos + j - lag) & (ink::History - 1)) * (2 * Side) + kind * Side + column;
    y[lag] = as<uint2>(j >= lag ? wide - lag * ink::WideOut : old);
    tap[lag] = as<float4>(a.table->taps[kind][BREAK == 3 ? lag ^ 1 : lag] + column);
  }
  float o[ink::Taps] = {};
  if (a.far) {  // this row's own part of the taps, one a head and lag
    const uint2 own = as<uint2>(wide - column + Side + h * ink::Taps);
    const float2 o0 = volta::floats(own.x), o1 = volta::floats(own.y);
    o[0] = o0.x, o[1] = o0.y, o[2] = o1.x, o[3] = o1.y;
  }
  float4 z = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
  for (int lag = 0; lag < ink::Taps; ++lag) {
    const float2 lo = volta::floats(y[lag].x), hi = volta::floats(y[lag].y);
    z = make_float4(fmaf(lo.x, tap[lag].x + o[lag], z.x), fmaf(lo.y, tap[lag].y + o[lag], z.y), fmaf(hi.x, tap[lag].z + o[lag], z.z), fmaf(hi.y, tap[lag].w + o[lag], z.w));
  }
  const float square = volta::sum<16, 1>(z.x * z.x + z.y * z.y + z.z * z.z + z.w * z.w);
  // The convolution's divisor d stands in the one factor a row gets: K / d clipped, V / d divided by its RMS.
  const float d2 = a.far ? 2 * ink::Taps + 1 : ink::Taps + 1, below = a.far ? 1.f / 3.f : 0.4472135954999579f;
  const float f = kind ? volta::rsqrt(square * (1.f / Head) + Eps * d2) : fminf(ClipKey * volta::rsqrt(square), below);
  return {{z.x * f, z.y * f, z.z * f, z.w * f}, square, y[0], reinterpret_cast<uint2*>(&c.history[((c.pos + j) & (ink::History - 1)) * (2 * Side) + kind * Side + column])};
}

// The new rows' keys and values: a warp has one row's K or V, a lane four numbers; row 0 falls to warps 15 and 14, which have no queries in a short round. They go
// into the conversation's memory and into shared memory, where the places of the rows that are not live hold zeros (`stage`).
__device__ __forceinline__ void own_keys(const Args& a, Shared& s, const Here& c, int h, bool real) {
  const int lane = threadIdx.x & 31, turn = real ? Warps - 1 - (threadIdx.x >> 5) : 0, kind = turn & 1, j = turn >> 1;
  if (j >= c.live) return;
  const NewRow row = new_row(a, c, h, j, kind);
  const uint2 made = make_uint2(volta::halves(row.x[0], row.x[1]), volta::halves(row.x[2], row.x[3]));
  if (!real) return;
  const int place = a.far ? c.pos + j : (c.pos + j) % ink::Ring;
  reinterpret_cast<uint2&>(c.kv[((kind * ink::KeyHeadsCard + h) * size_t(a.places) + place) * Head + lane * 4]) = made;
  if (BREAK != 9) *row.history = row.raw;
  reinterpret_cast<uint2*>(kind ? &s.v[j][lane >> 1] : &s.a[lane >> 1][Queries + Keys - 1 - j])[lane & 1] = made;
}
}  // namespace
