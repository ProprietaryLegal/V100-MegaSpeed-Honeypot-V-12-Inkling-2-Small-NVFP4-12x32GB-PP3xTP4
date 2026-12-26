// SPDX-License-Identifier: Apache-2.0
// The last launch of a chunk's attention, one warp a block: joins the items that the plan cut (each part's mean by its weight, on the largest scale of all, in
// the order of the shares), and brings the rows a later chunk or round needs into the conversation's memory: a local layer's last 1088 keys and values, and
// the last 32 rows before the convolutions. It is a launch of its own because the keys before this chunk are read until then.
#include "read_attend.h"
#include "mma.cuh"
#include "plan.cuh"

namespace {
using namespace ink;
constexpr int RingRuns = Ring / 32;

__device__ void join(const ReadAttend& a, int share, int warp, int lane) {
  const Plan plan(a);
  const Place cut = plan.cut(share + 1), before = plan.cut(share);
  if (cut.step == 0 || (before.step != 0 && before.item == cut.item)) return;  // no cut there, or not the first one of its item: another block has it
  int parts = 1;  // after the one of `share`, whose place is the odd one
  while (share + parts + 1 < plan.shares) {
    const Place next = plan.cut(share + parts + 1);
    if (next.item != cut.item || next.step == 0) break;
    parts++;
  }
  const Part* const part = reinterpret_cast<const Part*>(a.parts) + share * 2 + 1;  // the next one two places less one further on, then every two
  auto at_part = [&](int p) -> const Part& { return p ? part[2 * p - 1] : part[0]; };
  const int pair = plan.pair(cut.item), rows = plan.block(cut.item) * ItemRows;
#pragma unroll 1
  for (int n = lane; n < 2 * 8 * Head / 8; n += 32) {
    const int h = n >> 7, r = warp + 8 * ((n >> 4) & 7), i = n & 15, at = rows + r;
    if (at >= plan.live) continue;
    const uint16_t* const y = a.y + (int64_t)at * WideOut;
    float ref = __half2float(reinterpret_cast<const half*>(y)[AtSink + 2 * pair + h]) * Log2e, all = 1.f;  // the sink begins
#pragma unroll 1
    for (int p = 0; p <= parts; p++) ref = fmaxf(ref, at_part(p).weight[h][r].y);
    all = ex2(__half2float(reinterpret_cast<const half*>(y)[AtSink + 2 * pair + h]) * Log2e - ref);
    float4 lo{}, hi{};
#pragma unroll 1
    for (int p = 0; p <= parts; p++) {
      const float2 s = __ldg(&at_part(p).weight[h][r]);
      const uint4 v = __ldg(&at_part(p).mean[h][r][i]);
      const float w = s.x * (BREAK == 10 ? 1.f : ex2(s.y - ref));
      const float2 v0 = floats(v.x), v1 = floats(v.y), v2 = floats(v.z), v3 = floats(v.w);
      lo.x += w * v0.x, lo.y += w * v0.y, lo.z += w * v1.x, lo.w += w * v1.y;
      hi.x += w * v2.x, hi.y += w * v2.y, hi.z += w * v3.x, hi.w += w * v3.y;
      all += w;
    }
    const int column = (2 * pair + h) * Head + 8 * i;
    *reinterpret_cast<uint4*>(a.out + (int64_t)at * (HeadsCard * Head) + column) = gated(lo, hi, over(all), __ldg(reinterpret_cast<const uint4*>(y + AtGate + column)));
  }
}

__device__ void keep(const ReadAttend& a, int run, int lane) {
  const int pos = a.head->pos, live = a.head->live, piece = run & 3;  // K0 K1 V0 V1
  run >>= 2;
  if (run == 0) {
    const uint2* const y = reinterpret_cast<const uint2*>(a.y + (piece >> 1 ? AtV : AtK) + (piece & 1) * Head) + lane;
    uint2* const history = reinterpret_cast<uint2*>(history_of(a) + piece * Head) + lane;
#pragma unroll 1
    for (int i = max(0, live - History); i < live; i++) history[(pos + i) % History * 128] = y[(int64_t)i * (WideOut / 4)];
    return;
  }
  const uint2* const work = reinterpret_cast<const uint2*>(a.work + ((int64_t)piece * (OldRows + a.rows + PastRows) + OldRows) * Head) + lane;
  uint2* const ring = reinterpret_cast<uint2*>(slot_of(a) + piece * Ring * Head) + lane;
#pragma unroll 1
  for (int j = 0; j < 32; j++) {
    const int i = live - Ring + (run - 1) * 32 + j;
    if (i >= 0 && !(BREAK == 11 && run == 1 && j == 0)) ring[(pos + i) % Ring * 32] = work[(int64_t)i * 32];
  }
}

__global__ void __launch_bounds__(32) finish(const ReadAttend a) {
  const int joins = a.blocks * 8, b = blockIdx.x;
  if (b < joins) join(a, b >> 3, b & 7, threadIdx.x);
  else keep(a, b - joins, threadIdx.x);
}
}  // namespace

extern "C" int inkling2_read_finish(const ReadAttend* a, cudaStream_t stream) {
  if (!sound(a)) return cudaErrorInvalidValue;
  finish<<<a->blocks * 8 + 4 * (1 + (a->cap ? 0 : RingRuns)), 32, 0, stream>>>(*a);
  return cudaGetLastError();
}
