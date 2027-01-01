// SPDX-License-Identifier: Apache-2.0
// What one thread does with its 12 channels of a row, and how 384 threads add up. For read_move.cu.
//
// A row has 4,608 channels, 384 a warp. Lane l of a warp holds three runs of four, from 4 l, 128 + 4 l and 256 + 4 l on: one address a row, and every load of a warp covers
// memory without a hole, in FP16 (8 bytes a lane) and in FP32 (16).
// Twelve warps and not nine: a compute unit's four register banks hold 16,384 registers each, so with nine warps one bank carries three, no thread may have more than
// 168 registers, and a quarter of the unit's registers lies idle.
//
// The shuffle is written as one instruction because nvcc makes a call of __shfl_xor_sync on sm_70 (READ: sm70/ops/fused_ar_mix.py at 2e4c060, see CREDITS.md). The others
// flush numbers below 2^-126, which spares the compiler its long way around them.
#pragma once
#include <cuda_fp16.h>

#include <cstdint>

namespace lanes {
constexpr int Hidden = 4608, Warps = 12, Threads = Warps * 32, Mine = 12, OfWarp = 32 * Mine, Runs = 3, Run = 4;
constexpr int64_t RowHalf = Hidden * 2, RowFloat = Hidden * 4;
static_assert(Threads * Mine == Hidden && Runs * Run == Mine);

struct Packed {  // 12 numbers of two bytes
  uint2 run[Runs];
};
// The thread's first channel. `take` and `put` are given its address.
__device__ __forceinline__ int channel() { return (threadIdx.x >> 5) * OfWarp + (threadIdx.x & 31) * Run; }

__device__ __forceinline__ Packed take(const char* from) {
  const uint2* const p = reinterpret_cast<const uint2*>(from);
  return {{p[0], p[32], p[64]}};
}
__device__ __forceinline__ void put(char* to, const Packed& v) {
  uint2* const p = reinterpret_cast<uint2*>(to);
  p[0] = v.run[0], p[32] = v.run[1], p[64] = v.run[2];
}
__device__ __forceinline__ void take_floats(const char* from, float (&out)[Mine]) {
  const float4* const p = reinterpret_cast<const float4*>(from);
  const float4 v[Runs] = {p[0], p[32], p[64]};
#pragma unroll
  for (int i = 0; i < Runs; ++i) out[4 * i] = v[i].x, out[4 * i + 1] = v[i].y, out[4 * i + 2] = v[i].z, out[4 * i + 3] = v[i].w;
}
__device__ __forceinline__ void put_floats(char* to, const float (&v)[Mine]) {
  float4* const p = reinterpret_cast<float4*>(to);
#pragma unroll
  for (int i = 0; i < Runs; ++i) p[32 * i] = make_float4(v[4 * i], v[4 * i + 1], v[4 * i + 2], v[4 * i + 3]);
}

__device__ __forceinline__ void open_two(uint32_t two, float* out) {
  const float2 f = __half22float2(*reinterpret_cast<const half2*>(&two));
  out[0] = f.x, out[1] = f.y;
}
__device__ __forceinline__ void open(const Packed& v, float (&out)[Mine]) {
#pragma unroll
  for (int i = 0; i < Runs; ++i) open_two(v.run[i].x, out + 4 * i), open_two(v.run[i].y, out + 4 * i + 2);
}
__device__ __forceinline__ uint32_t shut_two(const float* v) {
  const half2 h = __floats2half2_rn(v[0], v[1]);
  return *reinterpret_cast<const uint32_t*>(&h);
}
__device__ __forceinline__ Packed shut(const float (&v)[Mine]) {
  return {{make_uint2(shut_two(v), shut_two(v + 2)), make_uint2(shut_two(v + 4), shut_two(v + 6)), make_uint2(shut_two(v + 8), shut_two(v + 10))}};
}
// The upper halves of FP32 numbers whose lower halves are zero, as the published file has its taps and norms (BF16).
__device__ __forceinline__ void open_upper_two(uint32_t two, float* out) { out[0] = __uint_as_float(two << 16), out[1] = __uint_as_float(two & 0xffff0000u); }
__device__ __forceinline__ void open_upper(const Packed& v, float (&out)[Mine]) {
#pragma unroll
  for (int i = 0; i < Runs; ++i) open_upper_two(v.run[i].x, out + 4 * i), open_upper_two(v.run[i].y, out + 4 * i + 2);
}

__device__ __forceinline__ float swap(float v, int apart) {
  float r;
  asm volatile("shfl.sync.bfly.b32 %0, %1, %2, 0x1f, 0xffffffff;" : "=f"(r) : "f"(v), "r"(apart));
  return r;
}
__device__ __forceinline__ float from(float v, int lane) {
  float r;
  asm volatile("shfl.sync.idx.b32 %0, %1, %2, 0x1f, 0xffffffff;" : "=f"(r) : "f"(v), "r"(lane));
  return r;
}
__device__ __forceinline__ float inverse_root(float x) {
  float y;
  asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}
__device__ __forceinline__ float power(float x) {  // e^x for x <= 0
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x * 1.4426950408889634f));
  return y;
}
__device__ __forceinline__ float logarithm(float x) {  // the natural one
  float y;
  asm("lg2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y * 0.6931471805599453f;
}
__device__ __forceinline__ float inverse(float x) {
  float y;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

// N sums over the lanes of a warp, neighbours first. While more than one is left, a lane goes on with every other one and its partner with the rest: 12 shuffles
// for ten sums, not 50. Lane l ends with sum l % P, P the power of two from N up; with one sum every lane has it. After `down` of decode/kernels/v41slim/slim_settle.cu.
__device__ __forceinline__ float halve(float even, float odd, int apart) {
  const bool second = threadIdx.x & apart;
  return (second ? odd : even) + swap(second ? even : odd, apart);
}
template <int N, int Apart = 1>
__device__ __forceinline__ void fold(float* v) {
  if constexpr (Apart < 32) {
    if constexpr (N == 1) {
      v[0] += swap(v[0], Apart);
    } else {
#pragma unroll
      for (int m = 0; m < (N + 1) / 2; ++m) v[m] = halve(v[2 * m], 2 * m + 1 < N ? v[2 * m + 1] : 0.f, Apart);
    }
    fold<(N + 1) / 2, Apart * 2>(v);
  }
}

// What the lanes of every warp hold after `fold`, added over the warps in their order. `room` is shared memory for one number a thread; it may be written again behind
// the next barrier but one, so two rooms used in turn need one barrier a sum.
__device__ __forceinline__ float over_warps(float v, float* room) {
  room[threadIdx.x] = v;
  __syncthreads();
  const float* const mine = room + (threadIdx.x & 31);
  float sum = mine[0];
#pragma unroll
  for (int w = 1; w < Warps; ++w) sum += mine[w * 32];
  return sum;
}
}  // namespace lanes
