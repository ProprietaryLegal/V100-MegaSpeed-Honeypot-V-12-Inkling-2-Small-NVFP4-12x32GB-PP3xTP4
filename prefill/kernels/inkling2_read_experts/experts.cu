// SPDX-License-Identifier: Apache-2.0
// Up, down and the rows' sums of a chunk's experts in one launch, so that no compute unit waits for the last block of a step before the next step begins.
// Blocks come in this order: every tile's three parts of up, tall tiles first; then every tile's twelve parts of down. The card hands blocks out in their order, so a
// down block, which waits until its tile's up parts are written, never keeps an up block from its place. The down block that brings a row's eighth term to a strip of
// columns adds that strip: the terms in the order of the row's picks, in FP32, rounded once. No order of arrival enters any number.
#include <cuda_runtime.h>

#include "launch.h"
#include "multiply.cuh"

namespace ink::read {
namespace {
constexpr int NT = 3, WN = 4, Columns = 32 * NT * WN, UpParts = 2 * Half / Columns, StripPads = Columns / 8;
static_assert(UpParts * Columns == 2 * Half && DownParts * Columns == Hidden);

struct Owners {
  uint4* row[Cards];  // where each card's rows go
};

__device__ __forceinline__ int there(const int32_t* p) {
  int v;
  asm volatile("ld.volatile.global.s32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}

// Until the tile's up parts are written. A wait in vain is a fault: it says so in the host's memory, and the numbers of this chunk count for nothing.
__device__ __forceinline__ void wait(const Work& w, int at, volatile int32_t* late, int64_t limit) {
#if BREAK != 10  // 10: nobody waits
  if (threadIdx.x == 0) {
    const long long begin = clock64();
    while (there(w.done + at) < UpParts)
      if (clock64() - begin > limit) {
        *late = at + 1;
        atomicAdd(w.done + at, UpParts);  // the tile's other blocks need not wait as long
        break;
      }
  }
#endif
  __syncthreads();
}

#ifdef TRACE
#define INK_MARK(WHAT, VALUE) \
  if (threadIdx.x == 0) mark.WHAT = VALUE
#else
#define INK_MARK(WHAT, VALUE)
#endif

__global__ void __launch_bounds__(32 * WN, 2) experts_and_sums(const Side up, const Side down, const Work w, const Owners to, int own, volatile int32_t* late, int64_t limit) {
  __shared__ Stage sm;
  __shared__ int won[Tall];  // the row whose sum this block has to make, or -1
  const int tiles = *w.tiles, tid = threadIdx.x;
  int b = blockIdx.x;
#ifdef TRACE
  Mark& mark = w.mark[b];
  if (tid == 0) {
    int unit;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(unit));
    mark.unit = unit, mark.rows = 0, mark.begun = mark.ready = clock64();
  }
#endif
  if (b >= (UpParts + DownParts) * tiles) return;
  if (b < UpParts * tiles) {
    const int at = b / UpParts;
    tile<false, NT, WN>(up, w.tile[at], b % UpParts, sm);
    INK_MARK(summed, clock64());
    __threadfence();
    __syncthreads();
    if (tid == 0) atomicAdd(w.done + at, 1);
    INK_MARK(rows, w.tile[at].rows);
    INK_MARK(ended, clock64());
    return;
  }
  b -= UpParts * tiles;
  const int at = b / DownParts, part = b % DownParts;
  const Tile t = w.tile[at];
  wait(w, at, late, limit);
  INK_MARK(ready, clock64());
  tile<true, NT, WN>(down, t, part, sm);
  INK_MARK(summed, clock64());
  __threadfence();
  __syncthreads();
  if (tid < t.rows) {
    const int row = w.route[t.first + tid] / Picks;
#if BREAK == 5  // a row is added when its seventh term is there
    won[tid] = atomicAdd(w.arrived + row * DownParts + part, 1) == Picks - 2 ? row : -1;
#else
    won[tid] = atomicAdd(w.arrived + row * DownParts + part, 1) == Picks - 1 ? row : -1;
#endif
  }
  __syncthreads();
#pragma unroll 1
  for (int i = tid; i < t.rows * StripPads; i += 32 * WN) {
    const int row = won[i / StripPads], c = part * StripPads + i % StripPads;
    if (row < 0) continue;
    const uint4* const term = reinterpret_cast<const uint4*>(w.term) + int64_t{row * Picks} * (Hidden / 8) + c;
    uint4 v[Picks];
#pragma unroll
    for (int j = 0; j < Picks; j++) v[j] = __ldg(term + j * (Hidden / 8));
    float s[8] = {};
#pragma unroll
#if BREAK == 3  // the last route left out
    for (int j = 0; j < Picks - 1; j++)
#else
    for (int j = 0; j < Picks; j++)
#endif
#pragma unroll
      for (int k = 0; k < 4; k++) {
        const float2 f = __half22float2(reinterpret_cast<const half2*>(&v[j])[k]);
        s[2 * k] += f.x, s[2 * k + 1] += f.y;
      }
    uint4 out;
#pragma unroll
    for (int k = 0; k < 4; k++) reinterpret_cast<half2*>(&out)[k] = __floats2half2_rn(s[2 * k], s[2 * k + 1]);
    to.row[row / own][int64_t{row % own} * (Hidden / 8) + c] = out;
  }
  INK_MARK(rows, t.rows);
  INK_MARK(ended, clock64());
}

bool aligned(const void* p, uintptr_t n) { return p && reinterpret_cast<uintptr_t>(p) % n == 0; }

int launch_experts(const ReadExperts& a, const Work& w, cudaStream_t stream) {
  Owners to;
  for (int c = 0; c < Cards; c++) to.row[c] = reinterpret_cast<uint4*>(a.out[c]);
  experts_and_sums<<<(UpParts + DownParts) * tiles_most(a.rows), 32 * WN, 0, stream>>>(side(a, w, false), side(a, w, true), w, to, a.rows / Cards, a.late, a.limit);
  return cudaGetLastError();
}
}  // namespace
}  // namespace ink::read

extern "C" int64_t inkling2_read_experts_bytes(int32_t rows) { return ink::read::lay(nullptr, rows).bytes; }

extern "C" int inkling2_read_experts_piece(const ReadExperts* args, int which, cudaStream_t stream) {
  using namespace ink::read;
  constexpr decltype(&launch_group) Launch[] = {launch_group, launch_experts};
  const ReadExperts& a = *args;
  if (which < 0 || which > 1 || a.rows < 64 || a.rows > 4096 || a.rows % 64 || !aligned(a.experts, 128) || !aligned(a.x, 16) || !aligned(a.out[0], 16) || !aligned(a.out[1], 16) ||
      !aligned(a.out[2], 16) || !aligned(a.out[3], 16) || !aligned(a.work, 256) || !aligned(a.up_gs, 4) || !aligned(a.down_gs, 4) || !aligned(a.pick, 4) || !aligned(a.weight, 4) ||
      !aligned(a.live, 4) || !aligned(a.late, 4) || a.limit <= 0)
    return cudaErrorInvalidValue;
  return Launch[which](a, lay(a.work, a.rows), stream);
}

extern "C" int inkling2_read_experts(const ReadExperts* args, cudaStream_t stream) {
  for (int which = 0; which < 2; which++)
    if (const int rc = inkling2_read_experts_piece(args, which, stream)) return rc;
  return cudaSuccess;
}
