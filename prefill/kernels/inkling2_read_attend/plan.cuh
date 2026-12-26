// SPDX-License-Identifier: Apache-2.0
// How a chunk's attention is spread over the blocks of the launch. An item is 64 neighbouring rows of two query heads (a pair; three pairs share a key head).
// Its keys come in steps of 32, at positions 32 t .. 32 t + 31, from the oldest step to the newest. All steps of all items, one behind the other, are cut into
// equal shares, one a block: so every unit of the card is busy to the end, whatever the chunk and however long the conversation. An item that a cut goes
// through is joined by inkling2_read_finish.
// The order of a pair's items is 0, last, 1, last - 1 ...: two neighbours together always have the same number of steps, so in a long conversation the shares
// begin at a few common depths, and blocks with one key head read the same keys at about the same time: from the L2 cache, not from card memory.
#pragma once
#include "read_attend.h"
#include "bring.cuh"
#include "mma.cuh"

namespace ink {
constexpr int ItemRows = 64, Pairs = HeadsCard / 2;
constexpr int Least = 3;  // a cut closer than this many steps to an end of an item moves there

struct Place {
  int item, step;  // pair * blocks + its place in the pair's order; so many steps of the item are done before
  __device__ bool before(const Place& o) const { return item < o.item || (item == o.item && step < o.step); }
};

struct Plan {
  int pos, live, blocks, shares;  // blocks: of 64 rows; shares: as many as the launch has blocks, but none smaller than Least steps
  int cap;                        // 0: a local layer
  unsigned all;                   // steps of one pair
  __device__ Plan(const ReadAttend& a) : pos(a.head->pos), live(a.head->live), blocks((live + ItemRows - 1) / ItemRows), cap(a.cap), all(0) {
#pragma unroll 1
    for (int b = 0; b < blocks; b++) all += steps(b);
    shares = min(a.blocks, int(all * Pairs + Least - 1) / Least);
  }
  __device__ int pair(int item) const { return item / blocks; }
  __device__ int block(int item) const {
    const int j = item % blocks;
    return j & 1 ? blocks - 1 - (j >> 1) : j >> 1;
  }
  __device__ int first(int b) const { return pos + b * ItemRows; }  // position of an item's first row
  __device__ int low(int b) const { return cap ? 0 : max(0, first(b) - (Reach - 1)) >> 5; }
  __device__ int top(int b) const {  // its newest step; behind the slot's last place there is nothing
    const int t = (first(b) + ItemRows - 1) >> 5;
    return cap ? min(t, (cap >> 5) - 1) : t;
  }
  __device__ int steps(int b) const { return top(b) - low(b) + 1; }
  // Where share g begins and share g - 1 ends.
  __device__ Place cut(int g) const {
    if (g >= shares) return {Pairs * blocks, 0};
    const unsigned at = all * Pairs * g / shares;  // below 2^32 up to 17 million keys
    Place p{int(at / all) * blocks, int(at % all)};
    int n;
    while (p.step >= (n = steps(block(p.item)))) p.step -= n, p.item++;
    if (p.step < Least) p.step = 0;
    else if (n - p.step < Least) p.step = 0, p.item++;
    return p;
  }
};
static_assert(StepKeys == 32);

// What a block leaves of an item it has seen only in part, for each of the 128 rows (two heads of 64): the weighted mean of the values it has seen, FP16, and
// how much weight that was: sum * 2^ref.
struct Part {
  uint4 mean[2][ItemRows][Head / 8];
  float2 weight[2][ItemRows];  // sum, ref
};

// Eight values of a row times z and the gate, sigmoid(raw).
__device__ __forceinline__ uint4 gated(float4 lo, float4 hi, float z, uint4 raw) {
  auto two = [&](float a, float b, unsigned g) {
    const float2 v = floats(g);
    return halves(a * z * over(1.f + ex2(v.x * -Log2e)), b * z * over(1.f + ex2(v.y * -Log2e)));
  };
  return make_uint4(two(lo.x, lo.y, raw.x), two(lo.z, lo.w, raw.y), two(hi.x, hi.y, raw.z), two(hi.z, hi.w, raw.w));
}
}  // namespace ink
