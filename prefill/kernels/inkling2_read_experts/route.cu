// SPDX-License-Identifier: Apache-2.0
// The choice of experts for the live rows of a chunk: logits on the tensor cores, sigmoid, bias, the eight best of 384 with ties to the lower expert. Two launches.
//
// scores. A block has 128 rows and half of the experts, each of its eight warps 32 rows and 96 experts. It goes through 32 inputs a turn. What a turn needs comes from card memory once, five loads a
// thread, and through shared memory to all warps: a row of x or of the router is 9 KB long, and the tensor cores want 16 bytes each out of 8 or 32 rows at a time.
// The turns of all blocks of rows stand in one line, 144 for each; it is cut into 40 equal pieces, for two units of the card each. So at every length all units have the same to do, in one round of
// blocks. What a piece has of the logits goes to card memory: it is the end of one block of rows and the beginning of the next, or lies within one.
//
// choose. A warp has a row, adds what the pieces have of it, and picks.
#include <cuda_runtime.h>

#include "../../../models/inkling2/include/inkling2_abi.h"
#include "fp4.cuh"
#include "read_experts.h"

#ifndef BREAK
#define BREAK 0  // a kernel spoiled on purpose for the tests
#endif

namespace ink::read {
namespace {
constexpr int Units = 80, Warps = 8;                                          // of a V100; of a block
constexpr int Groups = 4, Strips = Warps / Groups, Tiles = 3;                 // its warps: groups of 32 rows, strips of Tiles times 32 experts
constexpr int High = 32 * Groups, Wide = 32 * Tiles * Strips;                 // rows and experts of a block
constexpr int Halves = Experts / Wide, Pieces = Units / Halves;               // blocks side by side; pieces of the line of turns
constexpr int Turns = Hidden / 32, Packets = Hidden / 8;                      // for a block of rows; loads of 16 bytes in a row
constexpr int Loads = (High + Wide) * 4 / (32 * Warps), Ahead = 2;            // of a thread for a turn; so many turns before their own are they asked for
constexpr int Mine = Experts / 32, Batch = 10;                                // experts of a lane that picks; pieces it adds at a time
constexpr int Part = High * Experts / 4;                                      // loads of what a piece has of one block of rows
static_assert(Halves == 2 && Loads * 32 * Warps == (High + Wide) * 4);

__host__ __device__ constexpr int up(int a, int b) { return (a + b - 1) / b; }
__device__ __forceinline__ int begins(int piece, int high) { return piece * high * Turns / Pieces; }  // its first turn
// Rows [High] by all experts: what a piece has of the block of rows it begins in, and of the next one.
__device__ __forceinline__ float* part(float* work, int piece, int next) { return work + int64_t{2 * piece + next} * High * Experts; }

// Unlike __ldg this one stays where it stands: the compiler puts a load it knows off until shortly before the value is needed. T: uint4 or float4.
template <class T>
__device__ __forceinline__ T ask(const T* p) {
  uint4 v;
  asm volatile("ld.global.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return *reinterpret_cast<const T*>(&v);
}

__global__ void __launch_bounds__(32 * Warps, 1) scores(const ReadRoute p) {
  __shared__ uint4 room[2][4][High + Wide];  // a turn and the next: [eight inputs][row, or High + expert]
  const int live = min(*p.live, p.rows), high = up(live, High);
  const int thread = threadIdx.x, lane = thread & 31, group = (thread >> 5) / Strips, strip = (thread >> 5) % Strips, half = blockIdx.x % Halves, piece = blockIdx.x / Halves;
  const int r = (lane & 3) + 4 * (lane >> 4), quad = (lane >> 2) & 3;
  const int from = begins(piece, high), to = begins(piece + 1, high);
#pragma unroll 1
  for (int t = from / Turns; t * Turns < to; t++) {
    const int begin = max(from - t * Turns, 0), end = min(to - t * Turns, Turns);
    const bool works = t * High + 32 * group < live;
    // Load i of a thread is the packet thread + 256 i of the turn, four to a row. A row that is not alive is read as the last one that is.
    auto row = [&](int i) { return reinterpret_cast<const uint4*>(p.x) + int64_t{min(t * High + thread / 4 + 64 * i, live - 1)} * Packets + thread % 4; };
    const uint4 *const x0 = row(0), *const x1 = row(1), *const w = reinterpret_cast<const uint4*>(p.router) + int64_t{half * Wide + thread / 4} * Packets + thread % 4;
    uint4 next[Ahead][Loads];
    auto fetch = [&](int i, int turn) {
      next[i][0] = ask(x0 + 4 * turn), next[i][1] = ask(x1 + 4 * turn);
#pragma unroll
      for (int j = 2; j < Loads; j++) next[i][j] = ask(w + 64 * (j - 2) * Packets + 4 * turn);
    };
    float sum[Tiles][4][8] = {};
#pragma unroll
    for (int i = 0; i < Ahead; i++) fetch(i, min(begin + i, end - 1));
#pragma unroll 1
    for (int k = begin; k < end; k += Ahead)
#pragma unroll
      for (int i = 0; i < Ahead; i++) {
        const int turn = k + i;
        if (turn >= end) break;
        uint4(&here)[4][High + Wide] = room[turn & 1];  // nobody is at it any more: all have met since they read there
#pragma unroll
        for (int j = 0; j < Loads; j++) here[thread % 4][thread / 4 + 64 * j] = next[i][j];
        if (turn + Ahead < end) fetch(i, turn + Ahead);
        __syncthreads();
        if (!works) continue;
#pragma unroll
        for (int s = 0; s < 4; s++) {
          uint4 a[4];
#pragma unroll
          for (int m = 0; m < 4; m++) a[m] = here[s][32 * group + 8 * m + r];
#pragma unroll
          for (int n = 0; n < Tiles; n++) {
            const uint4 b = here[s][High + 32 * (Tiles * strip + n) + 8 * quad + r];
#pragma unroll
            for (int m = 0; m < 4; m++) INK_MMA(sum[n][m], a[m].x, a[m].y, b.x, b.y);
#pragma unroll
            for (int m = 0; m < 4; m++) INK_MMA(sum[n][m], a[m].z, a[m].w, b.z, b.w);
          }
        }
      }
    if (!works) continue;
    float* const out = part(p.work, piece, t - from / Turns) + (32 * group + 4 * (lane >> 4) + (lane & 1)) * Experts + half * Wide + 32 * Tiles * strip + 8 * quad + (lane & 2);
#pragma unroll
    for (int n = 0; n < Tiles; n++)
#pragma unroll
      for (int m = 0; m < 4; m++)
#pragma unroll
        for (int j = 0; j < 8; j += 2) *reinterpret_cast<float2*>(out + (8 * m + (j & 2)) * Experts + 32 * n + (j & 4)) = make_float2(sum[n][m][j], sum[n][m][j + 1]);
  }
}

// Of a row's experts lane l has 128 j + 4 l + i, three groups of four neighbours.
__device__ __forceinline__ int expert(int m, int lane) { return m / 4 * 128 + 4 * lane + m % 4; }

__global__ void __launch_bounds__(32 * Warps) choose(const ReadRoute p) {
  const int live = min(*p.live, p.rows), high = up(live, High), lane = threadIdx.x & 31;
  float bias[Mine];
#pragma unroll
  for (int m = 0; m < Mine; m++) bias[m] = __ldg(p.bias + expert(m, lane));
#pragma unroll 1
  for (int row = blockIdx.x + (threadIdx.x >> 5) * Units; row < live; row += Units * Warps) {
    // The pieces that have something of the row. The first of them may have begun in the rows before.
    const int t = row / High, first = t * Pieces / high, stop = up((t + 1) * Pieces, high) - (BREAK == 11);
    const float4* at = reinterpret_cast<const float4*>(part(p.work, first, 0) + row % High * Experts) + lane;
    int late = BREAK != 12 && first * high < t * Pieces ? Part : 0;
    float key[Mine] = {}, chance[Mine];
#pragma unroll 1
    for (int q = first; q < stop; q += Batch, at += 2 * Batch * Part, late = 0) {
      float4 v[Batch][Mine / 4];
#pragma unroll
      for (int i = 0; i < Batch; i++)
#pragma unroll
        for (int j = 0; j < Mine / 4; j++) {
          if (q + i < stop) v[i][j] = ask(at + 2 * i * Part + (i ? 0 : late) + 32 * j);
          else v[i][j] = {};
        }
      __syncwarp();
#pragma unroll
      for (int i = 0; i < Batch; i++)
#pragma unroll
        for (int j = 0; j < Mine / 4; j++) key[4 * j] += v[i][j].x, key[4 * j + 1] += v[i][j].y, key[4 * j + 2] += v[i][j].z, key[4 * j + 3] += v[i][j].w;
    }
#pragma unroll
    for (int m = 0; m < Mine; m++) chance[m] = 1.f / (1.f + __expf(-key[m])), key[m] = fmaxf(chance[m] + bias[m], -3e38f);  // what is no number counts as the least

    // Eight times the best that is left. Lane k keeps the k-th.
    float weight = 0.f, all = 0.f;
    int pick = 0;
#pragma unroll 1
    for (int k = 0; k < Picks; k++) {
      float best = key[0], own = chance[0];
      int at = 0;
#pragma unroll
      for (int m = 1; m < Mine; m++)
        if (key[m] > best) best = key[m], own = chance[m], at = m;
      int e = expert(at, lane);
#pragma unroll
      for (int d = 16; d > 0; d /= 2) {
        const float b = __shfl_xor_sync(~0u, best, d);
        const int f = __shfl_xor_sync(~0u, e, d);
        if (b > best || (b == best && (BREAK == 1 ? f > e : f < e))) best = b, e = f;
      }
      const int home = e / 4 % 32;
      own = __shfl_sync(~0u, own, home), all += own;
      if (lane == k) pick = e, weight = own;
#pragma unroll
      for (int m = 0; m < Mine; m++)
        if (lane == home && m == at) key[m] = -INFINITY;
    }
    if (lane < Picks) p.pick[int64_t{row} * Picks + lane] = pick, p.weight[int64_t{row} * Picks + lane] = BREAK == 2 ? weight : weight / (all + 1e-20f) * Picks;
  }
}

bool aligned(const void* p, uintptr_t n) { return p && reinterpret_cast<uintptr_t>(p) % n == 0; }
}  // namespace
}  // namespace ink::read

extern "C" int64_t inkling2_read_route_bytes(void) { return int64_t{2 * ink::read::Pieces} * ink::read::High * ink::Experts * sizeof(float); }

extern "C" int inkling2_read_route(const ReadRoute* args, cudaStream_t stream) {
  using namespace ink::read;
  const ReadRoute& a = *args;
  if (!aligned(a.x, 16) || !aligned(a.router, 16) || !aligned(a.bias, 4) || !aligned(a.live, 4) || !aligned(a.pick, 4) || !aligned(a.weight, 4) || !aligned(a.work, 16) || a.rows <= 0 ||
      a.rows > Pieces * High)
    return cudaErrorInvalidValue;
  scores<<<Units, 32 * Warps, 0, stream>>>(a);
  choose<<<Units, 32 * Warps, 0, stream>>>(a);
  return cudaGetLastError();
}
