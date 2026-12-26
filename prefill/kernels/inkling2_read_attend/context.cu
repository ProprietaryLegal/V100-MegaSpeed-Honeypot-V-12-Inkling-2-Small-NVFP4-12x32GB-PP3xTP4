// SPDX-License-Identifier: Apache-2.0
// The drafter's keys and values of committed rows (models/inkling2/pack/DRAFT.md, `D{i}.context`), after the multiply that makes y[rows][512]: a key head is
// normed by its RMS and weighted, then turned by its place (the first 64 numbers of a head with the last 64, theta 1e6, the angle an FP32 product as in the
// maker's table); values stay as they are. A warp has one row of both heads, a lane four pairs of numbers. The layer that sees the whole text keeps both in 8 bits.
#include "read_attend.h"
#include "../../../models/inkling2/include/inkling2_kv8.h"
#include "mma.cuh"

namespace {
using namespace ink;
constexpr int Run = 8;  // rows of a warp, one behind the other

// N numbers of a place's 128 from `channel` on, in 8 bits (inkling2_kv8.h): 32 / N neighbouring lanes have a group's 32 among them. Where one of them is no number, the whole group reads as none.
template <int N>
__device__ __forceinline__ void keep(char* line, kv8::Kind kind, int64_t place, int channel, const float (&x)[N]) {
  float least = x[0], largest = x[0], sum = x[0];
#pragma unroll
  for (int j = 1; j < N; j++) least = fminf(least, x[j]), largest = fmaxf(largest, x[j]), sum += x[j];
#pragma unroll
  for (int d = 1; d < kv8::Group / N; d *= 2)
    least = fminf(least, __shfl_xor_sync(0xffffffffu, least, d)), largest = fmaxf(largest, __shfl_xor_sync(0xffffffffu, largest, d)), sum += __shfl_xor_sync(0xffffffffu, sum, d);
  const kv8::Scale g = kv8::scale_of(least, largest, 0.f * sum);
  uint32_t* const codes = reinterpret_cast<uint32_t*>(line + kv8::codes_at(kind, place, channel / kv8::Piece) + channel % kv8::Piece);
#pragma unroll
  for (int j = 0; j < N; j += 4) codes[j / 4] = kv8::word(g, x[j], x[j + 1], x[j + 2], x[j + 3]);
  if (channel % kv8::Group == 0) reinterpret_cast<uint32_t*>(line + kv8::scales_at(place ^ (BREAK == 28)))[channel / kv8::Group] = g.word;
}

__global__ void __launch_bounds__(256) context(const ReadContext a) {
  const int lane = threadIdx.x & 31, pair = lane & 15, head = lane >> 4;
  const int pos = a.head->pos, live = a.head->live;
  const int first = (blockIdx.x * 8 + (threadIdx.x >> 5)) * Run;
  if (first >= live || (!a.cap && first + Run <= live - Ring)) return;  // a ring holds the last rows only
  float rate[4];
#pragma unroll
  for (int i = 0; i < 4; i++) rate[i] = 1.f / powf(1e6f, (pair * 4 + i) * 2 / 128.f);
  const float4* const weight = reinterpret_cast<const float4*>(a.k_norm) + pair;
  const float4 wa = weight[BREAK == 18 ? 16 : 0], wb = weight[16];
#pragma unroll 1
  for (int i = max(first, a.cap ? 0 : live - Ring); i < min(first + Run, live); i++) {
    const uint2* const y = reinterpret_cast<const uint2*>(a.y) + (int64_t)i * 128;
    const uint2 ha = y[head * 32 + pair], hb = y[head * 32 + pair + 16];
    const float2 a0 = floats(ha.x), a1 = floats(ha.y), b0 = floats(hb.x), b1 = floats(hb.y);
    float ss = a0.x * a0.x + a0.y * a0.y + a1.x * a1.x + a1.y * a1.y + (b0.x * b0.x + b0.y * b0.y + b1.x * b1.x + b1.y * b1.y);
#pragma unroll
    for (int x = 1; x < 16; x <<= 1) ss += __shfl_xor_sync(0xffffffffu, ss, x);
    const float f = over(root(ss * (1.f / Head) + 1e-6f));
    const float p[4] = {a0.x * wa.x * f, a0.y * wa.y * f, a1.x * wa.z * f, a1.y * wa.w * f}, q[4] = {b0.x * wb.x * f, b0.y * wb.y * f, b1.x * wb.z * f, b1.y * wb.w * f};
    float u[4], v[4];
#pragma unroll
    for (int j = 0; j < 4; j++) {
      float s, c;
      sincosf((float)(pos + i + (BREAK == 17)) * rate[j], &s, &c);
      u[j] = p[j] * c - q[j] * s, v[j] = q[j] * c + p[j] * s;
    }
    const uint4 value = reinterpret_cast<const uint4*>(y + 64)[lane];
    if (a.cap) {
      const int64_t line = int64_t(a.cap / kv8::Places) * kv8::Slab;
      char* const keys = reinterpret_cast<char*>(slot_of(a)) + head * line;
      const float2 v0 = floats(value.x), v1 = floats(value.y), v2 = floats(value.z), v3 = floats(value.w);
      keep(keys, kv8::Key, pos + i, pair * 4, u), keep(keys, kv8::Key, pos + i, Head / 2 + pair * 4, v);
      keep(keys + KeyHeadsCard * line, kv8::Value, pos + i, pair * 8, {v0.x, v0.y, v1.x, v1.y, v2.x, v2.y, v3.x, v3.y});
      continue;
    }
    uint16_t* const slot = slot_of(a) + (int64_t)((pos + i) % Ring) * Head;
    uint2* const key = reinterpret_cast<uint2*>(slot + (int64_t)head * Ring * Head);
    key[pair] = make_uint2(halves(u[0], u[1]), halves(u[2], u[3])), key[pair + 16] = make_uint2(halves(v[0], v[1]), halves(v[2], v[3]));
    reinterpret_cast<uint4*>(slot + (int64_t)(KeyHeadsCard + head) * Ring * Head)[pair] = value;
  }
}
}  // namespace

extern "C" int inkling2_read_context(const ReadContext* a, cudaStream_t stream) {
  if (!a || !a->head || !a->y || !a->k_norm || !a->slot || a->rows <= 0 || a->rows % 64 || a->cap < 0 || a->cap % kv8::Places || a->slot_bytes < 0 || a->slot_bytes % 16) return cudaErrorInvalidValue;
  if (((uintptr_t)a->head | (uintptr_t)a->y | (uintptr_t)a->k_norm | (uintptr_t)a->slot) % 16) return cudaErrorInvalidValue;
  context<<<a->rows / (8 * Run), 256, 0, stream>>>(*a);
  return cudaGetLastError();
}
