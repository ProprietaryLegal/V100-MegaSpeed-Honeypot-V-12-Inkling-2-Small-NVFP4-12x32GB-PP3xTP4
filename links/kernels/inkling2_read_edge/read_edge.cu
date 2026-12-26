// SPDX-License-Identifier: Apache-2.0
// The small launches at a stage's edges for a chunk of reading; read_edge.h says what each one does. BREAK: builds that must fail the test:
//   1 a card counts one chunk too few   2 nobody waits where all come together   3 the first mix has the second one's shares   4 the row behind the last one
//   5 a mix is not normed   6 the store of another conversation   7 a copy out goes to the place before   8 the rings of conversation 0 are cleared, whoever begins
//   9 every chunk clears them   10 the last bytes of a ring are left   11 what lies between a conversation's ring and the next one's is cleared too
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "../inkling2_read_hop/four.cuh"
#include "inkling2_abi.h"
#include "read_edge.h"

#ifndef BREAK
#define BREAK 0
#endif

namespace {
using ink::Cards, ink::Features, ink::Hidden;
constexpr int Pads = Hidden / 8, Threads = Pads, Warps = Threads / 32;  // a thread has eight channels of a row
static_assert(Threads == 576);

__device__ __forceinline__ uint4 fresh(const void* p) {
  uint4 w;
  asm volatile("ld.volatile.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(w.x), "=r"(w.y), "=r"(w.z), "=r"(w.w) : "l"(p));
  return w;
}
__device__ __forceinline__ float2 floats(uint32_t two) { return __half22float2(*reinterpret_cast<const half2*>(&two)); }
__device__ __forceinline__ uint32_t halves(float a, float b) {
  const half2 h = __floats2half2_rn(a, b);
  return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ void say(void* late, uint32_t who, uint32_t call) {
  four::raise(&static_cast<four::Late*>(late)->call, call);
  four::fence();
  four::raise(&static_cast<four::Late*>(late)->who, who);
}

__global__ void take(const InkReadTake a) {
  constexpr int HeadPads = sizeof(ink::Round) / 16, HowPads = sizeof(ink::Ways) / 16;
  static_assert(offsetof(ink::Chunk, how) == HeadPads * 16);
  __shared__ uint32_t step;
  __shared__ int live;
  const int t = threadIdx.x;
  const ink::Chunk* const ring = static_cast<const ink::Chunk*>(a.ring);
  if (t == 0) {
    step = *a.count + (BREAK != 1), *a.count = *a.count + 1;
    const uint4 w = fresh(ring + step % ink::ChunkRing);  // step, slot, pos, live
    live = w.x == step ? min(static_cast<int>(w.w), a.rows) : 0;
    if (w.x != step) say(a.late, 0xE0000000u | w.x, step);
  }
  __syncthreads();
  const ink::Chunk* const from = ring + step % ink::ChunkRing;
  if (t < HeadPads + (a.how ? HowPads : 0)) {
    uint4 w = fresh(reinterpret_cast<const uint4*>(from) + t);
    if (t == 0) w.w = live;
    static_cast<uint4*>(t < HeadPads ? a.head : a.how)[t < HeadPads ? t : t - HeadPads] = w;
  }
  if (!a.token) return;
  // Behind the live rows token 0: the first launch looks up every row of the graph, and what an older chunk has left in the ring is nobody's business.
#pragma unroll 1
  for (int i = t; i < a.rows / 4; i += blockDim.x) {
    const uint4 u = fresh(reinterpret_cast<const uint4*>(from->token) + i);
    reinterpret_cast<uint4*>(a.token)[i] = make_uint4(4 * i < live ? u.x : 0, 4 * i + 1 < live ? u.y : 0, 4 * i + 2 < live ? u.z : 0, 4 * i + 3 < live ? u.w : 0);
  }
}

// Every thread of the grid has every so many pads of each ring.
__global__ void clear(const InkReadClear a) {
  const ink::Round* const head = static_cast<const ink::Round*>(a.head);
  if (head->live <= 0 || (BREAK != 9 && head->pos != 0)) return;
  const int64_t all = int64_t{gridDim.x} * blockDim.x, t = int64_t{blockIdx.x} * blockDim.x + threadIdx.x;
#pragma unroll 1
  for (int k = 0; k < a.rings; ++k) {
    const int64_t* const one = a.ring + 3 * k;
    const int64_t bytes = BREAK == 11 ? one[2] : one[1];
    uint4* const ring = reinterpret_cast<uint4*>(one[0] + (BREAK == 8 ? 0 : head->slot) * one[2]);
#pragma unroll 1
    for (int64_t i = t; i < bytes / 16 - (BREAK == 10); i += all) ring[i] = make_uint4(0, 0, 0, 0);
  }
}

__global__ void meet(const InkReadMeet a) {
  const uint32_t call = static_cast<const ink::Round*>(a.head)->step * 128 + a.number;
  four::fence();
#pragma unroll
  for (int c = 0; c < Cards; ++c) four::raise(&static_cast<four::Flags*>(a.flags[c])->landed[a.card], call);
#if BREAK != 2
  if (const uint32_t who = four::await(static_cast<four::Flags*>(a.flags[a.card])->landed, call, 15u, clock64() + a.limit)) say(a.late, 0xE1000000u | who, call);
#endif
}

// One row: norm(sum_j share[j] feature_j) * norm, to `to` of every card at `bytes`.
__device__ __forceinline__ void mixed(const void* const (&feature)[Features], const float* share, const float* norm, void* const (&to)[Cards], int row, int64_t bytes, float* room) {
  const int t = threadIdx.x, warp = t >> 5, lane = t & 31;
  float v[8] = {}, square = 0.f;
  uint4 f[Features];
#pragma unroll
  for (int j = 0; j < Features; ++j) f[j] = __ldg(static_cast<const uint4*>(feature[j]) + int64_t{row} * Pads + t);
#pragma unroll
  for (int j = 0; j < Features; ++j) {
    const float s = share[j];
    const float2 x[4] = {floats(f[j].x), floats(f[j].y), floats(f[j].z), floats(f[j].w)};
#pragma unroll
    for (int i = 0; i < 4; ++i) v[2 * i] = fmaf(s, x[i].x, v[2 * i]), v[2 * i + 1] = fmaf(s, x[i].y, v[2 * i + 1]);
  }
#pragma unroll
  for (int i = 0; i < 8; ++i) square += v[i] * v[i];
#pragma unroll
  for (int d = 1; d < 32; d *= 2) square += __shfl_xor_sync(~0u, square, d);
  if (lane == 0) room[warp] = square;
  __syncthreads();
  square = 0.f;
#pragma unroll
  for (int w = 0; w < Warps; ++w) square += room[w];
  const float by = BREAK == 5 ? 1.f : rsqrtf(square / Hidden + 1e-6f);
  const float4 lo = __ldg(reinterpret_cast<const float4*>(norm) + 2 * t), hi = __ldg(reinterpret_cast<const float4*>(norm) + 2 * t + 1);
  const uint4 out = make_uint4(halves(v[0] * by * lo.x, v[1] * by * lo.y), halves(v[2] * by * lo.z, v[3] * by * lo.w), halves(v[4] * by * hi.x, v[5] * by * hi.y),
                               halves(v[6] * by * hi.z, v[7] * by * hi.w));
#pragma unroll
  for (int c = 0; c < Cards; ++c) *reinterpret_cast<uint4*>(static_cast<char*>(to[c]) + bytes + t * 16) = out;
  __syncthreads();
}

__global__ void mix(const InkReadMix a) {
  __shared__ float room[Warps];
  const int own = a.rows / Cards, live = static_cast<const ink::Round*>(a.head)->live;
  for (int row = own * blockIdx.x / gridDim.x; row < own * (blockIdx.x + 1) / gridDim.x; ++row) {
    const int64_t at = a.card * own + row;
    if (at >= live) return;
#pragma unroll 1
    for (int i = 0; i < a.mixes; ++i) mixed(a.feature, a.share + (BREAK == 3 && i == 0 ? 1 : i) * Features, a.norm[i], a.x, row, (i * int64_t{a.rows} + at) * Hidden * 2, room);
  }
}

__global__ void last(const InkReadLast a) {
  __shared__ float room[Warps];
  const ink::Round* const head = static_cast<const ink::Round*>(a.head);
  const int own = a.rows / Cards, row = head->live - (BREAK == 4 ? 2 : 1) - a.card * own;
  if (head->live <= 0 || head->after != ink::EndsHere || row < 0 || row >= own) return;
  const uint4 x = __ldg(static_cast<const uint4*>(a.feature[Features - 1]) + int64_t{row} * Pads + threadIdx.x);
#pragma unroll
  for (int c = 0; c < Cards; ++c) static_cast<uint4*>(a.x[c])[threadIdx.x] = x;
  mixed(a.feature, a.share, a.norm, a.store, row, (BREAK == 6 ? 0 : head->slot) * a.store_bytes, room);
}

bool even(const void* p, uintptr_t n = 16) { return p && reinterpret_cast<uintptr_t>(p) % n == 0; }
bool four_of(void* const (&p)[Cards]) { return even(p[0]) && even(p[1]) && even(p[2]) && even(p[3]); }
bool features(const void* const (&p)[Features]) {
  for (const void* one : p)
    if (!even(one)) return false;
  return true;
}
bool chunk(int rows, int card) { return rows >= 64 && rows <= ink::ChunkRows && rows % 64 == 0 && card >= 0 && card < Cards; }
cudaStream_t queue(void* stream) { return static_cast<cudaStream_t>(stream); }
}  // namespace

extern "C" int64_t inkling2_read_edge_flags_bytes(void) { return sizeof(four::Flags); }

extern "C" int inkling2_read_edge_load(void) {
  cudaFuncAttributes one;
  if (const cudaError_t code = cudaFuncGetAttributes(&one, take)) return code;
  if (const cudaError_t code = cudaFuncGetAttributes(&one, clear)) return code;
  if (const cudaError_t code = cudaFuncGetAttributes(&one, meet)) return code;
  if (const cudaError_t code = cudaFuncGetAttributes(&one, mix)) return code;
  return cudaFuncGetAttributes(&one, last);
}

extern "C" int inkling2_read_take(const InkReadTake* a, void* stream) {
  if (!a || !even(a->ring) || !even(a->count, 4) || !even(a->head) || !even(a->late, 4) || !chunk(a->rows, 0) || (a->how && !even(a->how)) || (a->token && !even(a->token))) return cudaErrorInvalidValue;
  take<<<1, 256, 0, queue(stream)>>>(*a);
  return cudaGetLastError();
}

extern "C" int inkling2_read_clear(const InkReadClear* a, void* stream) {
  if (!a || !even(a->head) || !even(a->ring) || a->rings < 1) return cudaErrorInvalidValue;
  clear<<<160, 256, 0, queue(stream)>>>(*a);
  return cudaGetLastError();
}

extern "C" int inkling2_read_meet(const InkReadMeet* a, void* stream) {
  if (!a || !even(a->head) || !chunk(64, a->card) || a->number < 0 || a->number > 127 || !four_of(a->flags) || !even(a->late, 4) || a->limit <= 0) return cudaErrorInvalidValue;
  meet<<<1, 1, 0, queue(stream)>>>(*a);
  return cudaGetLastError();
}

extern "C" int inkling2_read_mix(const InkReadMix* a, void* stream) {
  if (!a || !even(a->head) || !chunk(a->rows, a->card) || a->mixes < 1 || a->mixes > 3 || !features(a->feature) || !even(a->share, 4) || !four_of(a->x)) return cudaErrorInvalidValue;
  for (int i = 0; i < a->mixes; ++i)
    if (!even(a->norm[i])) return cudaErrorInvalidValue;
  mix<<<a->rows / Cards < 80 ? a->rows / Cards : 80, Threads, 0, queue(stream)>>>(*a);
  return cudaGetLastError();
}

extern "C" int inkling2_read_last(const InkReadLast* a, void* stream) {
  if (!a || !even(a->head) || !chunk(a->rows, a->card) || !features(a->feature) || !even(a->share, 4) || !even(a->norm) || !four_of(a->x) || !four_of(a->store) || a->store_bytes < 0 ||
      a->store_bytes % 16)
    return cudaErrorInvalidValue;
  last<<<1, Threads, 0, queue(stream)>>>(*a);
  return cudaGetLastError();
}

extern "C" int inkling2_read_copy(void* copy, void* stream) {
  const InkReadCopy& c = *static_cast<const InkReadCopy*>(copy);
  if (c.begins) ++*c.count;
  const int64_t at = (*c.count - (BREAK == 7 && c.out)) % c.places * c.place_bytes;
  for (int i = 0; i < c.parts; ++i) {
    const InkReadPart& p = c.part[i];
    if (const cudaError_t code = c.out ? cudaMemcpyAsync(p.host + at, p.card, p.bytes, cudaMemcpyDeviceToHost, queue(stream))
                                       : cudaMemcpyAsync(p.card, p.host + at, p.bytes, cudaMemcpyHostToDevice, queue(stream)))
      return code;
  }
  return cudaSuccess;
}
