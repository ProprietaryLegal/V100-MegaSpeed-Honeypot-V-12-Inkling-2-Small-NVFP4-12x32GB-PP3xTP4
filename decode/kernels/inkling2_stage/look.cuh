// SPDX-License-Identifier: Apache-2.0
// The attention of a local layer, done by the four clerks of every unit while the readers fetch the gate's weights: distances 0 to 1023, keys in a ring of 1088 places. The
// arithmetic is that of decode/kernels/inkling2_attend (common.cuh, near.cuh), whose table of small tensors it reads; new is who does it and when.
//
// 70 of the 80 units have one of the two key heads of this card and 32 keys each: a tile of the ring, or the round's own rows, which the unit makes. Keys, values and small tensors are
// in shared memory before the queries are there: the readers bring them. A clerk scores one row, six heads against 32 keys; then the weights are multiplied by V; what a unit leaves for
// every query is the weighted mean of V over its keys and the sum of the weights. Then 96 small jobs a row, one a query and sixteen columns, put the 35 parts together in the order of the
// splits, always the same bits, and pass the result on. A part has one reader, who empties its place.
//
// The half hangs on this chain, not on its bytes, and a word asked for beside the weights is on its way for thousands of ticks. So whatever stands on the way from the last strip of
// queries to the last gated value asks once for all that it needs, and nothing that could be there before is fetched there.
#pragma once
#include "clerk.cuh"

namespace {
namespace look {
constexpr float ClipKey = 22.627416997969522f, ClipRel = 8.f, Root = 0.08838834764831845f, Tiny = 1.e-37f;
constexpr uint32_t One = 0x3c00u, Dark = 0xfbffu;  // 1 and -65504 as FP16

#define STAGE_MMA(ORDER, C, A0, A1, B0, B1)                                                                                     \
  asm volatile("mma.sync.aligned.m8n8k4." ORDER                                                                                 \
               ".f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};\n"                    \
               : "+f"((C)[0]), "+f"((C)[1]), "+f"((C)[2]), "+f"((C)[3]), "+f"((C)[4]), "+f"((C)[5]), "+f"((C)[6]), "+f"((C)[7])  \
               : "r"(A0), "r"(A1), "r"(B0), "r"(B1))

__device__ __forceinline__ float number(const uint4& p, int i) {  // number i of a packet of eight FP16
  const float2 f = volta::floats(i < 2 ? p.x : i < 4 ? p.y : i < 6 ? p.z : p.w);
  return i & 1 ? f.y : f.x;
}

// Distance from the round's first row to the first place of a tile of old keys, 1 to 1088; place i of the tile is that much less i away.
__device__ __forceinline__ int distance(int pos, int split) {
  const int ahead = pos % ink::Ring - split * Tile;
  return ahead > 0 ? ahead : ahead + ink::Ring;
}
// Does the split have a key that some row sees?
__device__ __forceinline__ bool brings(int pos, int split) { return split == Old || distance(pos, split) < min(pos, ink::Reach - 1) + Tile; }

// The tile's keys and values, the bias bank at its distances and all small tensors that it needs, by the clerks as soon as the input is there: the readers have then four pieces lying ready,
// so the memory has nothing else to do, and before the queries come nobody wants them. In front of the input they made it 3 thousand ticks later; behind the readers' first strip, where
// sixteen readers fetched them, each reader stood still for as long before it went on to its second one (line-v1, 2026-12-26). A share is eight columns, a lane a key; a clerk has four.
// Whole tiles are read, also the places of a ring that no row sees or nobody has written: they count nothing, which holds only because numbers lie there. The rings are zeroed when they are made, never
// move, and get nothing but finite numbers after that.
__device__ __forceinline__ void bring(const Half& a, Shared& s, const Go& g) {
  constexpr int Shares = Columns, Scales = sizeof(s.attention.small.q_scale) / 16, RScales = sizeof(s.attention.small.r_scale) / 16, Past = Lags * 2 * Columns, Taps = sizeof(s.attention.small.taps) / 16;
  static_assert(Scales + RScales <= Shares * 32 && Past + Taps <= Shares * 32);
  const int h = g.unit % ink::KeyHeadsCard, split = g.unit / ink::KeyHeadsCard, key = g.lane;
  if (g.unit >= Lookers || !brings(g.pos, split)) return;
#pragma unroll 1
  for (int two = g.warp * (Shares / Clerks); two < (g.warp + 1) * (Shares / Clerks); two += 2) {
    uint4 x[2], y[2], b[2], c[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int share = two + i, t = share * 32 + g.lane;
      x[i] = y[i] = b[i] = c[i] = nothing();
      if (split != Old) {
        const uint4* k = reinterpret_cast<const uint4*>(a.kv + g.slot * a.kv_step) + (h * ink::Ring + split * Tile + key) * Columns + share;
        x[i] = k[0], y[i] = k[ink::KeyHeadsCard * ink::Ring * Columns];
      } else if (t < Past) {  // the three rows before the round
        const half* row = reinterpret_cast<const half*>(a.kv_history + g.slot * a.kv_history_step) + ((g.pos - Lags + t / (2 * Columns)) & (ink::History - 1)) * (2 * Side);
        x[i] = *reinterpret_cast<const uint4*>(row + (key >> 4) * Side + h * Head + (key & 15) * 8);
      } else if (t < Past + Taps) {
        const int n = t - Past;
        x[i] = *reinterpret_cast<const uint4*>(a.near->taps[n / (ink::Taps * 32)][n / 32 % ink::Taps] + h * Head + n % 32 * 4);
      }
      const int e = t >> 1, d = (split == Old ? 0 : distance(g.pos, split)) - (Tile - 1) + e;  // place e of the bank is for keys and rows that distance apart
      if (e < Tile - 1 + Few && d >= 0 && d < ink::Reach) b[i] = reinterpret_cast<const uint4*>(a.near->rel[d])[t & 1];
      if (t < Scales) c[i] = reinterpret_cast<const uint4*>(a.near->q_scale[h * Share])[t];
      else if (t < Scales + RScales) c[i] = reinterpret_cast<const uint4*>(a.near->r_scale[h * Share])[t - Scales];
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int share = two + i, t = share * 32 + g.lane, e = t >> 1;
      if (split == Old) {
        if (t < Past) s.attention.small.raw[t / (2 * Columns)][key] = x[i];
        else if (t < Past + Taps) reinterpret_cast<uint4*>(s.attention.small.taps)[t - Past] = x[i];
        x[i] = nothing();
      }
      s.attention.k[share][key] = x[i], s.attention.v[key][share] = y[i];
      if (e < Tile - 1 + Few) s.attention.rel[t & 1][e] = b[i];
      if (t < Scales + RScales) reinterpret_cast<uint4*>(s.attention.small.q_scale)[t] = c[i];
    }
  }
  one_more(g, s.met);
}

// What the tile needs of the wide multiply, all of it in one question, because beside the weights a word needs 3,000 ticks from the card's memory: q and r of its six heads for every row
// as they are, and for the round's own keys their K and V, a clerk a row.
__device__ __forceinline__ void hear(const Run& run, Shared& s, const Set& set, const Go& g, int h, bool own) {
  constexpr int Qs = Share * Columns, Rs = Share * RelColumns;  // packets of a row
  static_assert(Qs + Rs <= Quarter);
  const int mine = g.warp * 32 + g.lane, r = mine - Qs;
  const uint4* from = set.attention.wide[0] + (r < 0 ? ink::AtQ / 8 + h * Qs + mine : ink::AtR / 8 + h * Rs + r);
  uint4* to = r < 0 ? &s.attention.q[mine % Columns][mine / Columns] : &s.attention.q[Columns + (r & 1)][r >> 1];
  const uint4* new_key = &set.attention.wide[g.warp][(g.lane < Columns ? ink::AtK : ink::AtV) / 8 + h * Columns + (g.lane & (Columns - 1))];
  uint32_t missing = (r < Rs ? (1u << g.live) - 1u : 0u) | uint32_t{own && g.warp < g.live} << Few;
  while (missing) {
    FINE(18);
    uint4 v[Few + 1];
#pragma unroll
    for (int i = 0; i <= Few; ++i)
      v[i] = missing >> i & 1 ? fresh(i < Few ? from + i * WidePackets : new_key) : nothing();
#pragma unroll
    for (int i = 0; i <= Few; ++i)
      if ((missing >> i & 1) && !gone(v[i])) (i < Few ? to[i * 8] : s.attention.small.raw[Lags + g.warp][g.lane]) = v[i], missing &= ~(1u << i);
    if (missing && given_up(s, 0x600)) break;
  }
}
static_assert(RelColumns == 2 && ink::AtQ == 0);

// A new row's key and value, by one clerk, eight numbers a lane: convolution over four rows, clip or norm, into the ring and into shared memory.
__device__ __forceinline__ void own_keys(const Half& a, Shared& s, const Go& g, int h, int row) {
  if (row >= g.live) return;
  const int lane = g.lane, kind = lane >> 4, column = lane & 15;
  float z[8] = {};
#pragma unroll 1
  for (int lag = ink::Taps - 1; lag >= 0; --lag) {
    const uint4 raw = s.attention.small.raw[Lags + row - lag][lane];
    const float4 lo = s.attention.small.taps[kind][lag][column * 2], hi = s.attention.small.taps[kind][lag][column * 2 + 1];
    const float2 p[4] = {volta::floats(raw.x), volta::floats(raw.y), volta::floats(raw.z), volta::floats(raw.w)};
    z[0] = fmaf(p[0].x, lo.x, z[0]), z[1] = fmaf(p[0].y, lo.y, z[1]), z[2] = fmaf(p[1].x, lo.z, z[2]), z[3] = fmaf(p[1].y, lo.w, z[3]);
    z[4] = fmaf(p[2].x, hi.x, z[4]), z[5] = fmaf(p[2].y, hi.y, z[5]), z[6] = fmaf(p[3].x, hi.z, z[6]), z[7] = fmaf(p[3].y, hi.w, z[7]);
  }
  float square = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) square += z[i] * z[i];
  square = over<8, 1>(square);
  // The convolution's divisor stands in the one factor a row gets: K / d clipped, V / d divided by its RMS.
  const float f = kind ? volta::one_over_root(square * (1.f / Head) + Eps * (ink::Taps + 1)) : fminf(ClipKey * volta::one_over_root(square), 0.4472135954999579f);
  const uint4 made = make_uint4(volta::halves(z[0] * f, z[1] * f), volta::halves(z[2] * f, z[3] * f), volta::halves(z[4] * f, z[5] * f), volta::halves(z[6] * f, z[7] * f));
  half* ring = reinterpret_cast<half*>(a.kv + g.slot * a.kv_step) + ((kind * ink::KeyHeadsCard + h) * ink::Ring + (g.pos + row) % ink::Ring) * Head + column * 8;
  half* history = reinterpret_cast<half*>(a.kv_history + g.slot * a.kv_history_step) + ((g.pos + row) & (ink::History - 1)) * (2 * Side) + kind * Side + h * Head + column * 8;
  *reinterpret_cast<uint4*>(ring) = made, *reinterpret_cast<uint4*>(history) = s.attention.small.raw[Lags + row][lane];
  (kind ? s.attention.v[row][column] : s.attention.k[column][row]) = made;
}

// The queries of the tile's six heads where they lie: scaled, clipped, times tau, 1 / sqrt(128) and log2(e). Half a clerk has one query, a lane eight numbers of q and one of r.
__device__ __forceinline__ void queries(Shared& s, const Go& g, int clerk) {
  const int column = g.lane & 15;
#pragma unroll 1
  for (int two = clerk * 2; two < g.live * Share; two += 2 * Clerks) {
    const int n = two + (g.lane >> 4), row = n / Share, head = n % Share, at = row * 8 + head;
    const uint4 raw = s.attention.q[column][at], rel = s.attention.q[Columns + column / 8][at];
    const float4 s0 = s.attention.small.q_scale[head][column * 2], s1 = s.attention.small.q_scale[head][column * 2 + 1];
    const float2 x0 = volta::floats(raw.x), x1 = volta::floats(raw.y), x2 = volta::floats(raw.z), x3 = volta::floats(raw.w);
    float r = number(rel, column & 7) * reinterpret_cast<const float*>(s.attention.small.r_scale[head])[column];
    const float x[8] = {x0.x * s0.x, x0.y * s0.y, x1.x * s0.z, x1.y * s0.w, x2.x * s1.x, x2.y * s1.y, x3.x * s1.z, x3.y * s1.w};
    float square = 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j) square += x[j] * x[j];
    float2 sums = make_float2(square, r * r);
#pragma unroll
    for (int apart = 8; apart; apart >>= 1) {  // side by side: an exchange waits behind the readers' pieces
      const float one = volta::swap(sums.x, apart), other = volta::swap(sums.y, apart);
      sums.x += one, sums.y += other;
    }
    const float f = fminf(ClipKey * volta::one_over_root(sums.x), 1.f) * Root * Log2e;
    r *= fminf(ClipRel * volta::one_over_root(sums.y), 1.f) * Log2e;
    s.attention.q[column][at] = make_uint4(volta::halves(x[0] * f, x[1] * f), volta::halves(x[2] * f, x[3] * f), volta::halves(x[4] * f, x[5] * f), volta::halves(x[6] * f, x[7] * f));
    reinterpret_cast<half*>(&s.attention.q[Columns + column / 8][at])[column & 7] = __float2half_rn(r);  // all sixteen lanes have read the packet: their exchange needed it
  }
}

// One row, six heads, 32 keys: 128 inner numbers of q . k and 16 of the position bias in two chains of tensor steps, and one step that puts out what the row must not see.
// The weights, divided by their sum, go into shared memory, the sum to the parts: a copy for each job that will put sixteen columns together.
__device__ __forceinline__ void score(Shared& s, Room& room, const Go& g, int h, int split, int row) {
  const bool own = split == Old;
  const int lane = g.lane, corner = (lane & 3) + (lane >> 4) * 4, key = ((lane >> 2) & 3) * 8 + corner;
  const uint4 *q = &s.attention.q[0][row * 8 + corner], *k = &s.attention.k[0][key], *bank = &s.attention.rel[0][Tile - 1 - key + row];
  float c[16] = {};
#pragma unroll 2
  for (int j = 0; j < Columns; ++j) {
    const uint4 left = q[j * Stride], right = k[j * Tile];
    STAGE_MMA("row.col", c, left.x, left.y, right.x, right.y);
    STAGE_MMA("row.col", c + 8, left.z, left.w, right.z, right.w);
  }
#pragma unroll
  for (int j = 0; j < RelColumns; ++j) {
    const uint4 left = q[(Columns + j) * Stride], right = bank[j * (Tile + Few)];
    STAGE_MMA("row.col", c, left.x, left.y, right.x, right.y);
    STAGE_MMA("row.col", c + 8, left.z, left.w, right.z, right.w);
  }
  const int before = own ? row - key + 1 : distance(g.pos, split) - key, seen = own ? Few : min(g.pos, ink::Reach - 1 - row);  // the row sees keys that are 1 .. seen before it
  STAGE_MMA("row.col", c, One, 0u, unsigned(before - 1) < unsigned(seen) ? 0u : Dark, 0u);
  float e[2][4], sums[2];  // a lane has two heads, four keys of each
#pragma unroll
  for (int n = 0; n < 2; ++n) {
    const float *x = c + n * 2, *y = x + 8;
    e[n][0] = volta::two_to(x[0] + y[0]), e[n][1] = volta::two_to(x[1] + y[1]), e[n][2] = volta::two_to(x[4] + y[4]), e[n][3] = volta::two_to(x[5] + y[5]);
    sums[n] = e[n][0] + e[n][1] + e[n][2] + e[n][3];
  }
#pragma unroll
  for (int apart = 8; apart >= 2; apart >>= 1) {
    const float one = volta::swap(sums[0], apart), other = volta::swap(sums[1], apart);
    sums[0] += one, sums[1] += other;
  }
#pragma unroll
  for (int n = 0; n < 2; ++n) {
    const int head = (lane & 1) + n * 2 + (lane >> 4) * 4;
    const float sum = sums[n], inverse = volta::one_over(sum + Tiny);
    uint32_t* p = reinterpret_cast<uint32_t*>(&s.attention.p[row * 8 + head][(key & ~7) + (lane & 2)]);
    p[0] = volta::halves(e[n][0] * inverse, e[n][1] * inverse), p[2] = volta::halves(e[n][2] * inverse, e[n][3] * inverse);  // of the two idle heads too: nobody reads them
    if (!(lane & 14) && head < Share)
#pragma unroll 4
      for (int j = 0; j < Sixteens; ++j) volta::post(&room.mass[row * ink::HeadsCard + h * Share + head][j][split], sum);
  }
}

// One row, six heads, 64 columns: the weighted mean of V over the 32 keys, eight columns of one query a lane, to whoever puts them together.
__device__ __forceinline__ void add_values(const Shared& s, Room& room, const Go& g, int h, int split, int row, int side) {
  const int lane = g.lane, corner = (lane & 3) + (lane >> 4) * 4, head = (lane & 1) + (lane >> 4) * 4, column = side * 8 + ((lane >> 2) & 3) * 2;
  const uint4* p = reinterpret_cast<const uint4*>(s.attention.p[row * 8 + corner]);
  const uint4* v = &s.attention.v[lane & 3][column + (lane >> 4)];
  float c[16] = {};  // the first eight: numbers 0 to 3 of the packets `column` and the one after it; the others: numbers 4 to 7
#pragma unroll 1
  for (int n = 0; n < Tile / 8; ++n) {
    const uint4 w = p[n], v0 = v[(2 * n) * 4 * Columns], v1 = v[(2 * n + 1) * 4 * Columns];
    STAGE_MMA("row.row", c, w.x, w.y, v0.x, v0.y);
    STAGE_MMA("row.row", c + 8, w.x, w.y, v0.z, v0.w);
    STAGE_MMA("row.row", c, w.z, w.w, v1.x, v1.y);
    STAGE_MMA("row.row", c + 8, w.z, w.w, v1.z, v1.w);
  }
  // Register i of a chain is row (lane & 1) + (i & 2), column (lane & 2) + 4 (i >> 2) + (i & 1). Neighbours two lanes apart exchange halves of what they have, so that the lower
  // one ends with the first packet of a query and the upper one with the second.
  const bool high = lane & 2;
#pragma unroll
  for (int n = 0; n < 2; ++n) {
    uint32_t mine[2][2], got[2];  // [numbers 0 to 3, 4 to 7][packet]
#pragma unroll
    for (int x = 0; x < 2; ++x) {
      mine[x][0] = volta::halves(c[x * 8 + n * 2], c[x * 8 + n * 2 + 1]), mine[x][1] = volta::halves(c[x * 8 + n * 2 + 4], c[x * 8 + n * 2 + 5]);
      got[x] = __float_as_uint(volta::swap(__uint_as_float(high ? mine[x][0] : mine[x][1]), 2));
    }
    if (head + 2 * n < Share)
      send_whole(&room.mean[row * ink::HeadsCard + h * Share + head + 2 * n][column + high][split],
           high ? make_uint4(got[0], mine[0][1], got[1], mine[1][1]) : make_uint4(mine[0][0], got[0], mine[1][0], got[1]));
  }
}

// Of twice Half numbers a lane keeps those that it will end with, and adds its neighbour's; `all` goes to both. All of a round's exchanges are under way together.
template <int Half>
__device__ __forceinline__ void fold(float (&v)[16], float& all, int lane) {
  const bool high = lane & Half;
  float got[Half];
  const float other = volta::swap(all, Half);
#pragma unroll
  for (int i = 0; i < Half; ++i) got[i] = volta::swap(high ? v[i] : v[i + Half], Half);
#pragma unroll
  for (int i = 0; i < Half; ++i) v[i] = (high ? v[i + Half] : v[i]) + got[i];
  all += other;
}
// Sixteen columns of a query from all splits, the sink's share: a clerk a job, a lane a split and the one 32 on. The clerks of the units without a tile of the second key head do it for
// both heads: they are through with their own tiles long before the second head's parts come, and wait for them already. The gate goes to all units by itself (`gated`).
__device__ __forceinline__ void join(const Run& run, Shared& s, Set& set, const Go& g, int h) {
  if (g.unit < Lookers && g.unit % ink::KeyHeadsCard) return;
  // The units with the highest numbers join first: they have the fewest strips of the wide matrix.
  const int lane = g.lane, joiner = Joiners - 1 - (g.unit < Lookers ? g.unit / ink::KeyHeadsCard : g.unit - Splits);
#pragma unroll 1
  for (int n = joiner * Clerks + g.warp; n < g.live * Share * Sixteens; n += Joiners * Clerks) {
    const int sixteen = n % Sixteens, row = n / Sixteens / Share, head = h * Share + n / Sixteens % Share, query = row * ink::HeadsCard + head;
    uint4* mean = &run.room->mean[query][sixteen * 2][lane];
    uint32_t* mass = reinterpret_cast<uint32_t*>(&run.room->mass[query][sixteen][lane]);
    const uint4* sink = &set.attention.wide[row][ink::AtSink / 8 + head / 8];
    uint4 m[4] = {nothing(), nothing(), nothing(), nothing()}, sinks = nothing();  // [split][eight columns]
    uint32_t w[2] = {0, 0}, parts = 0;  // the splits that have a part: this lane's, and the one 32 on
#pragma unroll
    for (int i = 0; i < 2; ++i) parts |= uint32_t{lane + i * 32 < Splits - (BREAK == 7) && brings(g.pos, lane + i * 32)} << i;
    uint32_t missing = parts | 4u;
    float out;
#pragma unroll 1
    while (true) {  // everything that hangs on the parts stands in here, as in settle: so its program is at hand when the last one comes
      FINE(19 + 2 * h);
#pragma unroll
      for (int i = 0; i < 2; ++i)
        if (missing >> i & 1) m[2 * i] = whole(mean + i * 32), m[2 * i + 1] = whole(mean + Splits + i * 32), w[i] = fresh(mass + i * 32);
      if (missing & 4) sinks = fresh(sink);
      float total = 0.f, v[16];
#pragma unroll
      for (int j = 0; j < 16; ++j) v[j] = 0.f;
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const float part = __uint_as_float(w[i]);
        total += part;
#pragma unroll
        for (int k = 0; k < 2; ++k) {
          const uint32_t halves[4] = {m[2 * i + k].x, m[2 * i + k].y, m[2 * i + k].z, m[2 * i + k].w};
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const float2 f = volta::floats(halves[j]);
            v[k * 8 + j * 2] = fmaf(f.x, part, v[k * 8 + j * 2]), v[k * 8 + j * 2 + 1] = fmaf(f.y, part, v[k * 8 + j * 2 + 1]);
          }
        }
        if (m[2 * i].x != Empty && m[2 * i + 1].x != Empty && w[i] != Empty) missing &= ~(1u << i);
      }
      if (!gone(sinks)) missing &= ~4u;
      fold<8>(v, total, lane), fold<4>(v, total, lane), fold<2>(v, total, lane), fold<1>(v, total, lane);
      const float one = volta::swap(v[0], 16), other = volta::swap(total, 16);
      out = (v[0] + one) * volta::one_over(total + other + volta::two_to(number(sinks, head % 8) * Log2e));  // lane i has number i % 16
      if (all_have(missing) || given_up(s, 0x700 + (missing & 1 ? lane : missing & 2 ? lane + 32 : 0xf0))) break;
    }
    const float next = volta::swap(out, 1);
    if (lane < 16 && !(lane & 1)) volta::post(reinterpret_cast<uint32_t*>(set.attention.seen[row]) + (head * Head + sixteen * 16 + lane) / 2, full(out, next));
#pragma unroll
    for (int i = 0; i < 2; ++i)
      if (parts >> i & 1) {
        volta::post(mass + i * 32, Empty);
#pragma unroll
        for (int k = 0; k < 2; ++k) send_whole(mean + k * Splits + i * 32, make_uint4(Empty, Empty, Empty, Empty));
      }
    FINE(20 + 2 * h);
  }
#ifdef TRACE
  if (h) MARK(9);
  else MARK(8);
#endif
}

// What the four clerks of a unit do with its tile of keys, from the queries to the parts of the weighted means.
__device__ __forceinline__ void tile(const Run& run, Shared& s, const Go& g) {
  Set& set = run.room->set[g.turn];
  const int clerk = g.warp, unit = g.unit, h = unit % ink::KeyHeadsCard, split = unit / ink::KeyHeadsCard, times = g.h / 2 + 1, all = Clerks * times;  // every second half is one of these
  if (unit >= Lookers || !brings(g.pos, split)) return;
  MARK(5);
  hear(run, s, set, g, h, split == Old);
  FINE(13);
  one_more(g, s.heard);
  UNTIL(now(s.heard) >= all && now(s.met) >= all);  // `bring` puts zeros into the places of keys that are not there, before the rows that are
  FINE(14);
  if (split == Old) own_keys(run.half[g.h], s, g, h, clerk);
  queries(s, g, clerk);
  FINE(15);
  one_more(g, s.ready);
  UNTIL(now(s.ready) >= all);
  MARK(6);
  if (clerk < g.live) score(s, *run.room, g, h, split, clerk);
  FINE(16);
  one_more(g, s.weighed);
  UNTIL(now(s.weighed) >= all);
  FINE(17);
#pragma unroll 1
  for (int job = clerk; job < 2 * g.live; job += Clerks) add_values(s, *run.room, g, h, split, job >> 1, job & 1);
  MARK(7);
}
}  // namespace look
}  // namespace
