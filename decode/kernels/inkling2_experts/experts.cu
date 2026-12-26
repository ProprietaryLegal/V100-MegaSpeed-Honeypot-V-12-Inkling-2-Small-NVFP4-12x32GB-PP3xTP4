// SPDX-License-Identifier: Apache-2.0
// The experts' half of a layer for one round of writing (DESIGN.md, D6 to D8) in one launch: route, experts up, experts down, send.
//
// One block fills a unit (SM) and stays until the end; 80 blocks work together. What limits the time is reading the weights of every distinct
// expert once, so everything else is arranged to keep that reading going:
//   route   48 blocks multiply the rows with 8 routers each and publish the scores; every block picks the eight experts of all rows itself.
//   up      a crew of nine warps takes a tile of 32 outputs (16 gates and 16 ups, interleaved) of one expert, each warp an eighth of its reading
//           ahead; the last warp to finish adds the nine parts, applies the activation, multiplies the route's weight in, and publishes.
//   down    a crew owns one tile of 32 output channels for all experts. A warp keeps its ninth of the inputs and its sums from the first expert to
//           the last, so the sum over a row's eight routes happens in the tensor cores and nothing the size of a route is written.
//   send    the crew's last warp adds the nine parts and writes the finished channels into `part` and the three other cards' mailboxes.
// One warp more a block, the porter, carries activations from the other blocks into shared memory while the crews read.
//
// Same bits every time and on all four cards: every sum has a fixed order, and a row's sums do not depend on the other rows (a row that did not pick an
// expert adds zeros in its place). Blocks tell each other that a value is there by the value itself: two buffers take turns, and the one that rests
// is filled with Empty, a bit pattern no value has.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

#include "../../../models/inkling2/include/inkling2_abi.h"
#include "fp4.cuh"
#include "inkling2_experts.h"

#ifndef AHEAD  // chunks a warp has on their way
#define AHEAD 2
#endif
#ifndef SUMS  // independent sums of a warp, 1 or 2
#define SUMS 1
#endif
#ifndef BREAK  // 1 to 9: builds that must fail the test; 10: a block that keeps its scores to itself
#define BREAK 0
#endif

namespace {
using namespace ink;
constexpr int Blocks = 80, Crews = 2, Crew = 9, Readers = Crews * Crew, Threads = (Readers + 1) * 32;
constexpr int Pieces = Hidden / 8;                                                    // eight inputs of a row: 16 bytes
constexpr int UpTiles = 2 * InnerCard / 32, UpChunks = Hidden / 64, Each = UpChunks / Crew;  // 36 tiles of 72 chunks, eight a warp
constexpr int DownTiles = Hidden / 32, DownChunks = InnerCard / 64;                   // 144 tiles of 9 chunks, one a warp
constexpr int Units = Experts / 8, UnitLoads = Pieces / 4;                            // 48 routers' units of 8 experts, 144 loads each
// In shared memory four rows lie side by side, [piece][row], so that a warp reads the 128 bytes of a multiply's eight rows in one go; one piece more behind each
// four puts their neighbours into the other banks. The same for the activations, four routes side by side.
constexpr int Few = 4, OtherHalf = (Pieces + 1) * Few, RoutePieces = InnerCard / 8, FourRoutes = (RoutePieces + 1) * Few;
constexpr int Shift = 14;                                                             // activations are kept times 2^14 * amax / denominator of the down matrix
static_assert(Each * Crew == UpChunks && DownChunks == Crew && Blocks * Crews >= DownTiles && UnitLoads == Readers * 8);

struct Slab {  // 64 inputs of 32 outputs, 1,152 bytes. Lane l has the row ((l >> 2) & 3) * 8 + (l & 3) + 4 * (l >> 4) of the tile
  uint4 code[2][32];
  uint32_t scale[32];
};
struct Expert {
  Slab up[UpTiles][UpChunks], down[DownTiles][DownChunks];
};
static_assert(sizeof(Slab) == 1152 && sizeof(Expert) == 4478976);

#ifdef TRACE  // for clock.py: when each warp passes its marks, in ticks of its unit's clock; warp Readers + 1: two pairs of (clock, card's time in ns) to compare the units
constexpr int Marks = 16;
#endif
struct alignas(128) Scratch {
  uint32_t score[2][Rows][Experts];
  uint16_t act[2][Routes][InnerCard];
  uint32_t turn[Blocks];
#ifdef TRACE
  long long mark[Blocks][Readers + 2][Marks];
#endif
};
#ifdef TRACE
#define MARK(i) \
  if ((threadIdx.x & 31) == 0) a.scratch->mark[blockIdx.x][threadIdx.x >> 5][i] = clock64()
#else
#define MARK(i)
#endif

struct Args {
  const Round* round;
  const half* x;          // [Rows][Hidden]
  const uint4* router;    // [Units][UnitLoads][32], see prepare.cu
  const float *bias, *up_gs, *down_gs;
  const Expert* experts;  // [Experts]
  Scratch* scratch;
  RouteTable* table;
  half* out[Cards];       // this card's part, then the three other cards' mailboxes
  uint32_t* status;
  int64_t limit;
};

struct Shared {
  uint4 piece[Routes / Few * FourRoutes];  // the rows; the activations beside them if there are at most four rows, else in their place when nobody needs them
  uint4 sum[Readers][2][32];
  uint4 zero[8 * Few];
  float route_weight[Routes], up_gs[Routes], down_gs[Routes];
  int first[Routes + 2];
  alignas(16) uint32_t word[Experts / 32], mask32[Experts / 4];
  alignas(16) uint16_t pick[Rows][Picks];
  float picked[Rows][Picks];
  uint16_t expert[Routes];
  uint8_t mask[Routes], route_of[Routes];
  int arrived[Crews], reduced[Crews], rows_free, gs_there, staged /* fours of routes */, groups, live, turn, lost, act_at;
  __device__ __forceinline__ int expert_of(int route) const {  // for the status word only
    int d = 0;
#pragma unroll 1
    while (first[d + 1] <= route) ++d;
    return expert[d];
  }
};
static_assert(sizeof(Shared) <= 96 * 1024);

template <class T>
__device__ __forceinline__ T now(const T& v) { return *const_cast<const volatile T*>(&v); }
__device__ __forceinline__ uint4 fresh(const void* p) {
  uint4 v;
  asm volatile("ld.volatile.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
__device__ __forceinline__ uint32_t fresh1(const void* p) {
  uint32_t v;
  asm volatile("ld.volatile.global.u32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}
__device__ __forceinline__ void send(void* p, const uint4& v) {
  asm volatile("st.volatile.global.v4.u32 [%0], {%1,%2,%3,%4};" ::"l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
__device__ __forceinline__ void send1(void* p, uint32_t v) { asm volatile("st.volatile.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory"); }
__device__ __forceinline__ void send_half(void* p, uint16_t v) { asm volatile("st.volatile.global.u16 [%0], %1;" ::"l"(p), "h"(v) : "memory"); }
// Is one of the two halves Empty? (x has a zero half: the classic test on x = w ^ Empty; it may also say yes for a half that is Empty ^ 1 next to an Empty one.)
__device__ __forceinline__ bool hole(uint32_t w) {
  const uint32_t x = w ^ Empty;
  return ((x - 0x00010001u) & ~x & 0x80008000u) != 0;
}
__device__ __forceinline__ bool hole(const uint4& w) { return hole(w.x) || hole(w.y) || hole(w.z) || hole(w.w); }
__device__ __forceinline__ uint16_t full(float v) {  // to FP16, never Empty
  const uint16_t h = __half_as_ushort(__float2half_rn(v));
  return h == (Empty & 0xffff) ? 0x7e00 : h;
}

// Another block's value that does not come: after `limit` ticks a thread goes on without it. Then nothing of this block goes to another card, the status word says
// what was missing, and the round's `live` becomes 0, so that every later launch of the graph returns at once.
struct Patience {
  int64_t until = 0;
  __device__ __forceinline__ bool over(const Args& a, Shared& s, uint32_t what) {
    if (!until) until = clock64() + a.limit;
    if (clock64() <= until) return false;
    const_cast<volatile int&>(s.lost) = 1;
    send1(a.status, 0x0E470000u | what);
    send1(const_cast<int*>(&a.round->live), 0);
    return true;
  }
};

struct Slot {
  uint4 a, b;
  uint32_t s;
  __device__ __forceinline__ void load(const Slab* c, int lane) { a = __ldcs(&c->code[0][lane]), b = __ldcs(&c->code[1][lane]), s = __ldcs(&c->scale[lane]); }
};
__device__ __forceinline__ int place_of_row(int r) { return (r >> 2) * OtherHalf + (r & 3); }
__device__ __forceinline__ int place_of_route(int r) { return (r >> 2) * FourRoutes + (r & 3); }
// C += A times a chunk. a: the first of eight pieces of the lane's row. Groups 0 and 2 have their scales in the halves of one word, 1 and 3 in those of another.
struct Sums {  // a multiply has to wait for the one before it into the same sums; with two sets it waits half as often
  float c[SUMS][8] = {};
};
__device__ __forceinline__ void multiply(Sums& sums, const uint4* a, const Slot& q) {
  constexpr int Odd = BREAK == 1 ? 7 : -1;  // spoiled: the scales of groups 0 and 1, 2 and 3 change places
  const uint32_t even = (Odd < 0 ? q.s << 7 : q.s >> 1) & ScaleBits, odd = (Odd < 0 ? q.s >> 1 : q.s << 7) & ScaleBits;
  float(&c)[8] = sums.c[0], (&d)[8] = sums.c[SUMS - 1];
  mul8<0>(c, a[0], q.a.x, even), mul8<0>(d, a[Few], q.a.y, even);
  mul8<0>(c, a[2 * Few], q.a.z, odd), mul8<0>(d, a[3 * Few], q.a.w, odd);
  mul8<1>(c, a[4 * Few], q.b.x, even), mul8<1>(d, a[5 * Few], q.b.y, even);
  mul8<1>(c, a[6 * Few], q.b.z, odd), mul8<1>(d, a[7 * Few], q.b.w, odd);
}
__device__ __forceinline__ float softcap(float v, float cap) { return cap * tanhf(v / cap); }
__device__ __forceinline__ float activation(float gate, float up) { return softcap(gate, 4.f) * (1.f / (1.f + expf(-gate))) * softcap(up, 25.f); }

// True for the lanes of the crew's last warp; its parts are then all in `sum`.
__device__ __forceinline__ bool arrive(Shared& s, int crew, int job) {
  __syncwarp();
  __threadfence_block();
  int last = 0;
  if ((threadIdx.x & 31) == 0) last = atomicAdd(&s.arrived[crew], 1) == (job + 1) * Crew - 1;
  last = __shfl_sync(~0u, last, 0);
  __threadfence_block();
  return last;
}
__device__ __forceinline__ void add_parts(const Shared& s, int crew, float (&c)[8]) {
#pragma unroll 1
  for (int p = 0; p < Crew - (BREAK == 8); ++p) {
    const uint4 a = s.sum[crew * Crew + p][0][threadIdx.x & 31], b = s.sum[crew * Crew + p][1][threadIdx.x & 31];
    const uint32_t v[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
    for (int i = 0; i < 8; ++i) c[i] = (p ? c[i] : 0.f) + __uint_as_float(v[i]);
  }
}
__device__ __forceinline__ void keep_part(Shared& s, int reader, const Sums& sums) {
  uint32_t v[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) v[i] = __float_as_uint(SUMS == 2 ? sums.c[0][i] + sums.c[SUMS - 1][i] : sums.c[0][i]);
  s.sum[reader][0][threadIdx.x & 31] = make_uint4(v[0], v[1], v[2], v[3]);
  s.sum[reader][1][threadIdx.x & 31] = make_uint4(v[4], v[5], v[6], v[7]);
}

// ---- route: from the rows to the table of distinct experts, the same in every block ----
// Four rows at a time, four warps a row (warps r, r + 4, r + 8, r + 12: one scheduler, so that the program is fetched once), three neighbouring experts a lane:
// quarters, lanes and places in a lane go up with the experts' numbers.
struct Candidates {  // [row][quarter]
  float key[Few][4][Experts / 4], score[Few][4][Experts / 4], least[Few][4];
  uint16_t id[Few][4][Experts / 4];
  int count[Few][4];
};
static_assert(sizeof(Candidates) <= sizeof(Shared::sum));

__device__ __forceinline__ void pick_eight(const Args& a, Shared& s, int first_row, int live, int turn) {
  auto& c = *reinterpret_cast<Candidates*>(s.sum);
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, r = warp & 3, quarter = warp >> 2, row = first_row + r;
  const bool mine = warp < 4 * Few && row < live;
  const int base = quarter * (Experts / 4) + lane * 3;
  float score[3], key[3];
  // A bar that at least eight experts of the row reach: the least of the best scores of eight groups of 48.
  if (mine) {
    const uint32_t* from = &a.scratch->score[turn][row][base];
    const float bias[3] = {a.bias[base], a.bias[base + 1], a.bias[base + 2]};
    uint32_t v[3] = {fresh1(from), fresh1(from + 1), fresh1(from + 2)};
    Patience wait;
    while (v[0] == Empty || v[1] == Empty || v[2] == Empty) {
      if (wait.over(a, s, (base + (v[0] != Empty) * (1 + (v[1] != Empty))) / 8)) break;  // the first that is missing: a lane's three can belong to two units
      v[0] = fresh1(from), v[1] = fresh1(from + 1), v[2] = fresh1(from + 2);
    }
    if (first_row == 0) MARK(3);
#pragma unroll
    for (int i = 0; i < 3; ++i) {
      score[i] = __uint_as_float(v[i]), key[i] = score[i] + bias[i];
      if (!(key[i] > -3.e38f)) key[i] = -3.e38f;  // a row that is not a number must still name experts that exist
    }
    float top = fmaxf(fmaxf(key[0], key[1]), key[2]);
#pragma unroll 1
    for (int apart = 1; apart < 16; apart <<= 1) top = fmaxf(top, __shfl_xor_sync(~0u, top, apart));
    top = fminf(top, __shfl_xor_sync(~0u, top, 16));
    if (lane == 0) c.least[r][quarter] = top;
  }
  __syncthreads();
  // Those that reach it, about 22 of 384, in the order of their numbers.
  if (mine) {
    const float4 least = *reinterpret_cast<const float4*>(c.least[r]);
    const float bar = fminf(fminf(least.x, least.y), fminf(least.z, least.w));
    int at = 0, all = 0;
#pragma unroll
    for (int i = 0; i < 3; ++i) {
      const uint32_t there = __ballot_sync(~0u, key[i] >= bar);
      at += __popc(there & ((1u << lane) - 1u)), all += __popc(there);
    }
    if (lane < (-all & 3)) c.key[r][quarter][all + lane] = -INFINITY;  // the last four are read together
    if (lane == 0) c.count[r][quarter] = all;
#pragma unroll
    for (int i = 0; i < 3; ++i)
      if (key[i] >= bar) c.key[r][quarter][at] = key[i], c.score[r][quarter][at] = score[i], c.id[r][quarter][at] = base + i, ++at;
  }
  __syncthreads();
  // Each counts how many go before it: a higher score, or the same and a lower number.
  if (mine) {
    const int count = c.count[r][quarter];
#pragma unroll 1
    for (int at = lane; at < count; at += 32) {
      const float me = c.key[r][quarter][at];
      int rank = 0;
#pragma unroll 1
      for (int w = 0; w < 4; ++w) {
        const int n = c.count[r][w];
#pragma unroll 1
        for (int j = 0; j < n; j += 4) {
          const float4 v = *reinterpret_cast<const float4*>(&c.key[r][w][j]);
          const float other[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            const int apart = (w * (Experts / 4) + j + k) - (quarter * (Experts / 4) + at);  // below 0: the other one has the lower number
            rank += other[k] > me || (other[k] == me && (BREAK == 4 ? apart > 0 : apart < 0));
          }
        }
      }
      if (rank < Picks) s.pick[row][rank] = c.id[r][quarter][at], s.picked[row][rank] = c.score[r][quarter][at];
    }
  }
  __syncthreads();
}

__device__ __forceinline__ bool route(const Args& a, Shared& s) {
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, unit = blockIdx.x;
  const bool routes = unit < Units;
  const int live = a.round->live;
  if (warp < Readers) {  // a quad pair has eight rows and a quarter of the inputs; of a router unit eight experts, too
    uint4 v[8], m[8];
    if (routes) {
#pragma unroll
      for (int i = 0; i < 8; ++i) m[i] = __ldcs(a.router + (unit * UnitLoads + warp * 8 + i) * 32 + lane);
    }
    const int row = (lane & 3) + (lane >> 4) * 4, q = (lane >> 2) & 3, first = q * UnitLoads + warp * 8;
#pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = row < live ? reinterpret_cast<const uint4*>(a.x)[row * Pieces + first + i] : make_uint4(0, 0, 0, 0);
    if (row < live) {
#pragma unroll
      for (int i = 0; i < 8; ++i) s.piece[place_of_row(row) + (first + i) * Few] = v[i];
    }
    MARK(1);
    if (routes) {
      float c[8] = {};
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        mma(c, v[i].x, v[i].y, m[i].x, m[i].y);
        mma(c, v[i].z, v[i].w, m[i].z, m[i].w);
      }
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        c[i] += __shfl_xor_sync(~0u, c[i], 4);
        c[i] += __shfl_xor_sync(~0u, c[i], 8);
      }
      if (q == 0) {
        float* part = reinterpret_cast<float*>(s.sum) + warp * 64;
#pragma unroll
        for (int i = 0; i < 8; ++i) part[((lane & 1) + (i & 2) + (lane >> 4) * 4) * 8 + (lane & 2) + (i & 4) + (i & 1)] = c[i];
      }
    }
  } else {
    if (lane < 3) reinterpret_cast<uint4*>(s.word)[lane] = make_uint4(0, 0, 0, 0);
    if (lane < 24) reinterpret_cast<uint4*>(s.mask32)[lane] = make_uint4(0, 0, 0, 0);
    s.zero[lane] = make_uint4(0, 0, 0, 0);
    if (lane == 0) {
      s.live = live, s.turn = a.scratch->turn[blockIdx.x], s.lost = 0, s.act_at = live > Few ? 0 : OtherHalf;
      s.arrived[0] = s.arrived[1] = s.reduced[0] = s.reduced[1] = s.rows_free = s.gs_there = s.staged = 0;
    }
  }
  MARK(2);
  __syncthreads();
  const int turn = s.turn;
  if (!live) return false;
  if (routes && tid < 64) {
    const float* part = reinterpret_cast<const float*>(s.sum) + tid;
    float v = 0.f;
#pragma unroll 6
    for (int w = 0; w < Readers; ++w) v += part[w * 64];
    const int e = unit * 8 + (tid & 7);
    uint32_t score = __float_as_uint(1.f / (1.f + expf(-v)));
    if (score == Empty) score = 0x7fc00000u;
    if ((tid >> 3) < live && !(BREAK == 10 && unit == 7)) send1(&a.scratch->score[turn][tid >> 3][e], score);
    send1(&a.scratch->score[turn ^ 1][tid >> 3][e], Empty);
  }
  if (routes) __syncthreads();  // `sum` is about to be used for something else
#pragma unroll 1
  for (int first = 0; first < live; first += Few) pick_eight(a, s, first, live, turn);
  MARK(4);
  // The table. A thread a pick: which rows have the same expert, how many picks have lower numbers, how many different experts have.
  const bool pick = tid < live * Picks;
  const int row = tid >> 3;
  int e = 0, less = 0;
  float weight = 0.f;
  if (pick) {
    e = s.pick[row][tid & 7];
    atomicOr(&s.mask32[e >> 2], 1u << (row + 8 * (e & 3)));
    atomicOr(&s.word[e >> 5], 1u << (e & 31));
#pragma unroll 1
    for (int r = 0; r < live; ++r) {
      const uint4 v = *reinterpret_cast<const uint4*>(s.pick[r]);
      const uint32_t two[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
      for (int k = 0; k < 4; ++k) less += int(two[k] & 0xffffu) < e, less += int(two[k] >> 16) < e;
    }
    float sum = 0.f;
#pragma unroll
    for (int i = 0; i < Picks - (BREAK == 5); ++i) sum += s.picked[row][i];
    weight = s.picked[row][tid & 7] / (sum + 1e-20f) * 8.f;
  }
  __syncthreads();
  if (pick) {
    const uint32_t mask = reinterpret_cast<const uint8_t*>(s.mask32)[e];
    int d = 0, all = 0;
#pragma unroll 4
    for (int w = 0; w < Experts / 32; ++w) {
      const uint32_t there = s.word[w];
      all += __popc(there);
      d += w < (e >> 5) ? __popc(there) : w == (e >> 5) ? __popc(there & ((1u << (e & 31)) - 1u)) : 0;
    }
    const int before = __popc(mask & ((1u << row) - 1u));
    s.route_weight[less + before] = weight, s.route_of[tid] = less + before;
    if (!before) s.expert[d] = e, s.mask[d] = mask, s.first[d] = less;
    if (tid == 0) s.groups = all, s.first[all] = live * Picks;
  }
  __syncthreads();
  MARK(5);
  return true;
}

// ---- up: the crew's last warp turns nine parts into the activations of one tile ----
__device__ __forceinline__ void finish_up(const Args& a, Shared& s, int crew, int d, int tile) {
  const int lane = threadIdx.x & 31;
  float c[8];
  add_parts(s, crew, c);
  while (!now(s.gs_there)) {}
  const float gs = s.up_gs[d], ds = s.down_gs[d];
  const uint32_t mask = s.mask[d];
  const int first = s.first[d], turn = s.turn;
#pragma unroll 1
  for (int i = 0; i < 8; i += 2) {  // the pair in hand is c[0], c[1]
    const int row = (lane & 1) + (i & 2) + (lane >> 4) * 4, at = tile * 16 + ((lane >> 2) & 3) * 4 + ((lane & 2) >> 1) + ((i & 4) >> 1);
    if (mask >> row & 1) {
      const int route = first + __popc(mask & ((1u << row) - 1u));
#if BREAK == 2
      const float v = activation(c[1] * gs, c[0] * gs);
#else
      const float v = activation(c[0] * gs, c[1] * gs);
#endif
      send_half(&a.scratch->act[turn][route][at], full(v * s.route_weight[route] * ds));
    }
#pragma unroll
    for (int k = 0; k < 6; ++k) c[k] = c[k + 2];
  }
}

// ---- the end: the crew's last warp turns nine parts into 32 finished channels of all rows ----
__device__ __forceinline__ void finish_down(const Args& a, Shared& s, int crew, int tile) {
  const int lane = threadIdx.x & 31;
  float c[8];
  add_parts(s, crew, c);
  // from the tensor cores' order to eight neighbouring channels of one row a lane
  float* row_major = reinterpret_cast<float*>(s.sum[crew * Crew]);
#pragma unroll
  for (int i = 0; i < 8; ++i) row_major[((lane & 1) + (i & 2) + (lane >> 4) * 4) * 32 + ((lane >> 2) & 3) * 8 + (lane & 2) + (i & 4) + (i & 1)] = c[i];
  __syncwarp();
  uint32_t w[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 v = reinterpret_cast<const float2*>(row_major)[lane * 4 + i];
    constexpr float back = 1.f / (1 << (Shift - WeightShift));
    w[i] = full(v.x * back) | uint32_t{full(v.y * back)} << 16;
  }
  const int at = (lane >> 2) * Hidden + tile * 32 + (lane & 3) * 8;
  if ((lane >> 2) >= s.live + (BREAK == 6) || now(s.lost)) return;
#pragma unroll
  for (int k = 0; k < Cards; ++k)
#if BREAK == 3
    if (k != 2 || tile != DownTiles - 1)
#endif
    send(a.out[k] + at, make_uint4(w[0], w[1], w[2], w[3]));
}

// Which tile of the first multiply a unit's k-th one is. The eight units without a tile of the second multiply take three where the others take two, so that all have
// about the same number of bytes: 168 tiles go round as 72 + 8, 8 + 72, 8. A unit's crews take its tiles in turn. In the order of the experts all the time.
__device__ __forceinline__ int kth_tile(int unit, int k) {
  if (unit < DownTiles / Crews) return (k >> 1) * 168 + (k & 1) * 88 + unit;
  return k / 3 * 168 + (k % 3 == 1 ? 8 : k % 3 == 2 ? 88 : 0) + unit;
}
// A warp's work is one row of chunks: eight of each of its crew's tiles of the first multiply, then one an expert of the crew's own tile of the second.
// It holds AHEAD chunks and asks for the one that many places on as soon as it has used one, across the ends of tiles and from the first multiply into the second.
__device__ __forceinline__ void read(const Args& a, Shared& s, int reader) {
  const int lane = threadIdx.x & 31, in_block = reader / Crew, w = reader % Crew, crew = blockIdx.x * Crews + in_block;
  const int row = (lane & 3) + (lane >> 4) * 4, groups = s.groups;
  const bool owner = crew < DownTiles;
  static_assert(Picks * UpTiles >= 2 * 88 && Each % AHEAD == 0 && Picks >= AHEAD);  // there are always more tiles than crews: eight experts are 288
  int k = in_block;
  auto first_of = [&](int d, int tile) { return &a.experts[s.expert[d]].up[tile][w * Each]; };
  auto below = [&](int d) { return &a.experts[s.expert[d]].down[crew][w]; };
  Slot q[AHEAD];
  int job = 0;
  {
    const uint4* rows = s.piece + place_of_row(s.live > Few ? row : row & 3) + w * Each * 8 * Few;  // a lane without a row goes along with another's
    int n = kth_tile(blockIdx.x, k), d = n / UpTiles, tile = n % UpTiles;
    const Slab* now_[AHEAD];
#pragma unroll
    for (int j = 0; j < AHEAD; ++j) now_[j] = first_of(d, tile) + j, q[j].load(now_[j], lane);
    MARK(6);
    while (true) {
      k += Crews, n = kth_tile(blockIdx.x, k);
      const int next_d = n / UpTiles, next_tile = n % UpTiles;
      const bool more = next_d < groups;
      const Slab* after[AHEAD];
#pragma unroll
      for (int j = 0; j < AHEAD; ++j) after[j] = more ? first_of(next_d, next_tile) + j : owner ? below(j) : nullptr;
      Sums c;
#pragma unroll 1
      for (int i = 0; i < Each; i += AHEAD) {
#pragma unroll
        for (int j = 0; j < AHEAD; ++j) {
          multiply(c, rows + (i + j) * 8 * Few, q[j]);
          now_[j] = i + AHEAD < Each ? now_[j] + AHEAD : after[j];
          if (now_[j]) q[j].load(now_[j], lane);
        }
      }
      while (now(s.reduced[in_block]) < job) {}
      keep_part(s, reader, c);
      if (arrive(s, in_block, job)) {
        finish_up(a, s, in_block, d, tile);
        __syncwarp();
        __threadfence_block();
        if (lane == 0) const_cast<volatile int&>(s.reduced[in_block]) = job + 1;
      }
      ++job, d = next_d, tile = next_tile;
      if (!more) break;
    }
  }
  MARK(7);
  if (lane == 0) atomicAdd(&s.rows_free, 1);
  if (!owner) return;
  Sums c;
#pragma unroll 1
  for (int g = 0; g < groups; g += AHEAD)
#pragma unroll
    for (int j = 0; j < AHEAD; ++j) {
      const int d = g + j;
      if (d < groups) {
        const uint32_t mask = s.mask[d];
        const int first = s.first[d];
        while (now(s.staged) * Few < s.first[d + 1]) {}
#ifdef TRACE
        if (d == 0) MARK(8);
        if (d == groups - 1) MARK(9);
#endif
        const uint4* from = mask >> row & 1 ? s.piece + s.act_at + place_of_route(first + __popc(mask & ((1u << row) - 1u))) + w * 8 * Few : s.zero;
        multiply(c, from, q[j]);
        if (d + AHEAD < groups) q[j].load(below(d + AHEAD), lane);
      }
    }
  while (now(s.reduced[in_block]) < job) {}
  keep_part(s, reader, c);
  MARK(10);
  if (arrive(s, in_block, job)) finish_down(a, s, in_block, crew);
}

// ---- the porter ----
__device__ __forceinline__ void carry(const Args& a, Shared& s) {
  const int lane = threadIdx.x & 31, groups = s.groups, turn = s.turn;
#pragma unroll 1
  for (int i = 0; i < 2; ++i) {
    const int d = lane + i * 32;
    if (d < groups) s.up_gs[d] = a.up_gs[s.expert[d]] * (1 << WeightShift), s.down_gs[d] = a.down_gs[s.expert[d]] * (1 << Shift);
  }
  __syncwarp();
  __threadfence_block();
  if (lane == 0) const_cast<volatile int&>(s.gs_there) = 1;
  // the resting buffer is emptied for the next launch
  constexpr int Lines = Routes * RoutePieces / 32;
#pragma unroll 1
  for (int i = blockIdx.x; i < Lines; i += Blocks) send(reinterpret_cast<uint4*>(a.scratch->act[turn ^ 1]) + i * 32 + lane, make_uint4(Empty, Empty, Empty, Empty));
  if (blockIdx.x == 0 && a.table) {
    RouteTable* t = a.table;
    if (lane == 0) t->groups = groups, t->first[0] = 0;
#pragma unroll 1
    for (int i = 0; i < 2; ++i) {
      const int k = lane + i * 32, row = k >> 3;
      if (k < groups) t->expert[k] = s.expert[k];
      t->first[k + 1] = s.first[k + 1];
      if (row < s.live) {
        const int at = s.route_of[k];
        t->pick[row][k & 7] = s.pick[row][k & 7], t->route[at] = k, t->weight[k] = s.route_weight[at];
      }
    }
  }
  MARK(6);
  if (s.live > Few) {
    while (now(s.rows_free) < Readers) {}
  }
  MARK(7);
  // Four routes at a time: a lane fetches an eighth of a line of one of them, nine times.
  if (blockIdx.x * Crews < DownTiles) {
    constexpr int Way = RoutePieces / 8;
    const uint4* from = reinterpret_cast<const uint4*>(a.scratch->act[turn]) + (lane & 3) * RoutePieces + (lane >> 2);
    uint4* to = s.piece + s.act_at + (lane >> 2) * Few + (lane & 3);
    const int fours = s.live * Picks / Few;
    Patience wait;
#pragma unroll 1
    for (int f = 0; f < fours; ++f, from += Few * RoutePieces, to += FourRoutes) {
      uint32_t missing = (1u << Way) - 1u;
      do {
        uint4 v[Way];
#pragma unroll
        for (int j = 0; j < Way; ++j)
          if (missing >> j & 1) v[j] = fresh(from + j * 8);
#pragma unroll
        for (int j = 0; j < Way; ++j)
          if ((missing >> j & 1) && (BREAK == 7 || !hole(v[j]))) to[j * 8 * Few] = v[j], missing &= ~(1u << j);
      } while (missing && !wait.over(a, s, 0x100 + s.expert_of(f * Few + (lane & 3))));
      __syncwarp();
      __threadfence_block();
      if (lane == 0) const_cast<volatile int&>(s.staged) = f + 1;
#ifdef TRACE
      if (f == 0) MARK(8);
#endif
    }
  }
  MARK(9);
#if BREAK != 9
  if (lane == 0) a.scratch->turn[blockIdx.x] = turn ^ 1;
#endif
}

__global__ void __launch_bounds__(Threads, 1) inkling2_mill(const __grid_constant__ Args a) {
  extern __shared__ __align__(16) unsigned char raw[];
  Shared& s = *reinterpret_cast<Shared*>(raw);
  MARK(0);
  if (!route(a, s)) return;
  const int warp = threadIdx.x >> 5;
  if (warp < Readers) read(a, s, warp);
  else carry(a, s);
  MARK(15);
#ifdef TRACE
  if (warp == Readers && (threadIdx.x & 31) == 0)
    for (int i = 0; i < 4; i += 2) {
      const auto time = [] { unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; };
      const auto was = time();
      auto now_ = time();
      long long c = clock64();
      while (now_ == was) now_ = time(), c = clock64();
      a.scratch->mark[blockIdx.x][Readers + 1][i] = c, a.scratch->mark[blockIdx.x][Readers + 1][i + 1] = now_;
      for (int k = 0; !i && k < 20; ++k) for (const auto w = time(); time() == w;) {}
    }
#endif
}

bool aligned(const void* p, int n) { return p && reinterpret_cast<uintptr_t>(p) % n == 0; }
}  // namespace

extern "C" int64_t inkling2_experts_bytes() { return sizeof(Scratch); }
extern "C" int inkling2_experts_start(void* scratch, cudaStream_t stream) {  // once, before the first launch
  if (!aligned(scratch, 128)) return cudaErrorInvalidValue;
  if (const auto e = cudaMemsetAsync(scratch, Empty & 0xff, sizeof(Scratch), stream)) return e;
  return cudaMemsetAsync(static_cast<Scratch*>(scratch)->turn, 0, sizeof(Scratch::turn), stream);
}
extern "C" int inkling2_experts(const Inkling2Experts* g, cudaStream_t stream) {
  if (!g || !aligned(g->round, 16) || !aligned(g->x, 16) || !aligned(g->router, 16) || !aligned(g->bias, 8) || !aligned(g->up_gs, 4) || !aligned(g->down_gs, 4) ||
      !aligned(g->experts, 128) || !aligned(g->scratch, 128) || (g->table && !aligned(g->table, 16)) || !aligned(g->part, 16) || !aligned(g->mail[0], 16) ||
      !aligned(g->mail[1], 16) || !aligned(g->mail[2], 16) || !aligned(g->status, 4) || g->limit <= 0)
    return cudaErrorInvalidValue;
  Args a{static_cast<const Round*>(g->round), static_cast<const half*>(g->x), static_cast<const uint4*>(g->router), static_cast<const float*>(g->bias),
         static_cast<const float*>(g->up_gs), static_cast<const float*>(g->down_gs), static_cast<const Expert*>(g->experts), static_cast<Scratch*>(g->scratch),
         static_cast<RouteTable*>(g->table), {static_cast<half*>(g->part), static_cast<half*>(g->mail[0]), static_cast<half*>(g->mail[1]), static_cast<half*>(g->mail[2])}, g->status, g->limit};
  if (const auto e = cudaFuncSetAttribute(inkling2_mill, cudaFuncAttributeMaxDynamicSharedMemorySize, int(sizeof(Shared)))) return e;
  inkling2_mill<<<Blocks, Threads, sizeof(Shared), stream>>>(a);
  return cudaGetLastError();
}
