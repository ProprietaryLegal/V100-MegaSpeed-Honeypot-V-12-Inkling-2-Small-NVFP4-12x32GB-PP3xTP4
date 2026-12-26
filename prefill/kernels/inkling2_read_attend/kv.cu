// SPDX-License-Identifier: Apache-2.0
// Keys and values of a chunk (DESIGN.md section 2, step 3): the short convolution along the rows, then the clip (keys) or the norm (values), FP32, rounded
// to FP16 once. A warp holds one of the four pieces K0 K1 V0 V1 of 128 channels, a lane four neighbouring channels; a block goes down 32 rows and keeps the
// last three in registers. Local layers write to the work area and bring the window before the chunk there from the ring; global layers write into the slot.
// Behind the chunk's last row both get zeros, up to 32 rows further than the chunk is long.
#include "bring.cuh"
#include "mma.cuh"
#include "read_attend.h"

namespace {
using namespace ink;
constexpr int Run = 32, OldRuns = OldRows / Run, PastRuns = PastRows / Run;

struct Four {
  float x, y, z, w;
};
__device__ __forceinline__ Four four(uint2 v) {
  const float2 a = floats(v.x), b = floats(v.y);
  return {a.x, a.y, b.x, b.y};
}
__device__ __forceinline__ float over_warp(float v) {
#pragma unroll
  for (int i = 16; i > 0; i >>= 1) v += __shfl_xor_sync(0xffffffffu, v, i);
  return v;
}

template <bool Global>
__global__ void __launch_bounds__(128, 4) keys_values(const ReadAttend a) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, kind = warp >> 1, head = warp & 1;
  const int pos = a.head->pos, live = a.head->live;
  const int high = OldRows + a.rows + PastRows;  // rows of a piece of the work area
  uint2* const work = reinterpret_cast<uint2*>(a.work + (int64_t)warp * high * Head) + lane;
  int run = blockIdx.x;
  if (!Global) {
    if (run < OldRuns) {
      const uint2* ring = reinterpret_cast<const uint2*>(slot_of(a) + warp * Ring * Head) + lane;
      const int first = pos - OldRows + run * Run;
#pragma unroll 1
      for (int j = 0; j < Run; j++) {
        const int p = first + j;
        work[(run * Run + j) * 32] = p >= 0 ? ring[(p % Ring) * 32] : make_uint2(0, 0);
      }
      return;
    }
    run -= OldRuns;
    if (run >= a.rows / Run) {
#pragma unroll 1
      for (int j = 0; j < Run; j++) work[(OldRows + run * Run + j) * 32] = make_uint2(0, 0);
      return;
    }
  }
  const int first = run * Run;
  const uint2* const y = reinterpret_cast<const uint2*>(a.y + (kind ? AtV : AtK) + head * Head) + lane;
  const uint2* const mix = reinterpret_cast<const uint2*>(a.y + (kind ? AtVDyn : AtKDyn)) + head;  // global layers: [head][lag]
  constexpr int Row = WideOut / 4;
  const float4* const taps = reinterpret_cast<const float4*>(kind ? a.v_taps : a.k_taps) + head * 32 + lane;
  Four t[Taps], was[Taps];  // was[lag - 1] is the row `lag` before
#pragma unroll
  for (int lag = 0; lag < Taps; lag++) {
    const float4 v = taps[lag * (KeyHeadsCard * Head / 4)];
    t[lag] = {v.x, v.y, v.z, v.w};
  }
#pragma unroll
  for (int lag = 1; lag < Taps; lag++) {
    const int i = first - lag, p = pos + i;
    was[lag - 1] = {0.f, 0.f, 0.f, 0.f};
    if (i >= 0) was[lag - 1] = four(y[i * Row]);
    else if (p >= 0) was[lag - 1] = four(reinterpret_cast<const uint2*>(history_of(a) + ((p + (BREAK == 2)) % History) * 512 + warp * Head)[lane]);
  }
  const float share = Global ? 1.f / 3.f : 0.4472135954999579f;  // 1 / sqrt(9), 1 / sqrt(5)
  uint2* const place = Global ? reinterpret_cast<uint2*>(slot_of(a) + ((int64_t)warp * a.cap + pos) * Head) + lane : work + OldRows * 32;
  char* const slabs = reinterpret_cast<char*>(slot_of(a)) + (int64_t)warp * (a.cap / kv8::Places) * kv8::Slab;
  auto eight = [&](int at, uint32_t word, uint32_t scale) {  // a lane has a word of codes, eight lanes a group
    reinterpret_cast<uint32_t*>(slabs + kv8::codes_at(kind ? kv8::Value : kv8::Key, at, lane / 4))[lane % 4] = word;
    if (lane % 8 == 0) reinterpret_cast<uint32_t*>(slabs + kv8::scales_at(at ^ (BREAK == 25)))[lane / 8] = scale;
  };
#pragma unroll 1
  for (int j = 0; j < Run; j++) {
    const int i = first + j;
    if (i >= live) {  // the attention's last step of 32 keys may reach here: a weight of zero needs a number to be zero with
      if (Global && KV8) {
        if (pos + i < a.cap) eight(pos + i, 0, 0);
      } else if (!Global || pos + i < a.cap) {
        place[(int64_t)i * 32] = make_uint2(0, 0);
      }
      continue;
    }
    const Four now = four(y[i * Row]);
    float d[Taps] = {1.f, 0.f, 0.f, 0.f};
    if (Global) {
      const Four m = four(mix[i * Row]);
      d[0] += m.x, d[1] = m.y, d[2] = m.z, d[3] = m.w;
    }
    if (BREAK == 1) d[3] = 0.f, t[3] = {0.f, 0.f, 0.f, 0.f};
#define INK_SUM(C) ((was[2].C * (t[3].C + d[3]) + (was[1].C * (t[2].C + d[2]) + (was[0].C * (t[1].C + d[1]) + now.C * (t[0].C + d[0])))) * share)
    const float s0 = INK_SUM(x), s1 = INK_SUM(y), s2 = INK_SUM(z), s3 = INK_SUM(w);
#undef INK_SUM
    const float ss = over_warp(s0 * s0 + s1 * s1 + (s2 * s2 + s3 * s3));
    const float f = kind ? over(root(ss * (1.f / Head) + 1e-6f)) : BREAK == 3 ? 1.f : fminf(1.f, 22.627416997969522f * over(root(ss) + 1e-6f));
    if (Global && KV8) {
      const float v0 = s0 * f, v1 = s1 * f, v2 = s2 * f, v3 = s3 * f;
      float least = fminf(fminf(v0, v1), fminf(v2, v3)), largest = fmaxf(fmaxf(v0, v1), fmaxf(v2, v3));
#pragma unroll
      for (int d = 1; d < 8; d *= 2) least = fminf(least, __shfl_xor_sync(0xffffffffu, least, d)), largest = fmaxf(largest, __shfl_xor_sync(0xffffffffu, largest, d));
      kv8::Scale g = kv8::scale_of(least, largest, 0.f * ss);
      if (BREAK == 24) g.by = 1024.f / ((largest - least) * (1024.f / kv8::Steps));
      eight(pos + i, kv8::word(g, v0, v1, v2, v3), g.word);
    } else {
      place[(int64_t)i * 32] = make_uint2(halves(s0 * f, s1 * f), halves(s2 * f, s3 * f));
    }
    was[2] = was[1], was[1] = was[0], was[0] = now;
  }
}

// proj FP32 [16][1024] to [BiasRows][16], FP16: the kernel finds the 16 numbers of a distance side by side
__global__ void turn_bias(const float* proj, uint16_t* out) {
  const int d = blockIdx.x * 16 + threadIdx.x / 16 - BiasZero, j = threadIdx.x % 16;
  reinterpret_cast<half*>(out)[(d + BiasZero) * 16 + j] = d >= 0 && d < Reach ? __float2half_rn(proj[j * Reach + d]) : __float2half_rn(0.f);
}
}  // namespace

extern "C" int inkling2_read_kv_bits(void) { return KV8 ? 8 : 16; }
extern "C" int64_t inkling2_read_work_bytes(int rows) { return int64_t(4) * (OldRows + rows + PastRows) * Head * 2; }

extern "C" int inkling2_read_bias(const float* proj, uint16_t* out, cudaStream_t stream) {
  static_assert(BiasRows % 16 == 0);
  if ((uintptr_t)proj % 4 || (uintptr_t)out % 16) return cudaErrorInvalidValue;
  turn_bias<<<BiasRows / 16, 256, 0, stream>>>(proj, out);
  return cudaGetLastError();
}

extern "C" int inkling2_read_kv(const ReadAttend* a, cudaStream_t stream) {
  if (!sound(a)) return cudaErrorInvalidValue;
  const int runs = a->rows / Run;
  if (a->cap) keys_values<true><<<runs + PastRuns, 128, 0, stream>>>(*a);
  else keys_values<false><<<OldRuns + runs + PastRuns, 128, 0, stream>>>(*a);
  return cudaGetLastError();
}
