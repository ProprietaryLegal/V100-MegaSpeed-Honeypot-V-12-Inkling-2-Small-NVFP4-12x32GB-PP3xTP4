// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// Question of the plan (section 3): can a kernel written for one model's sizes be made from a description of the
// model, without losing speed? This is a template for, the
// routed experts' two multiplies of a verify round, with every size and the weight format as template parameters.
// Adapted from the grouped SM70 MoE and QPN code in vLLM, derived from dnv2003/v100-skinny (MIT), see
// LICENSE.v100-skinny. EXPERIMENT: compiled and compared on a CPU, never run on a card.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "fp4.cuh"

namespace {
struct Six {
  const uint2* code;
  const uint8_t* scale;
  const float* gs;
  const half* x;
  half* y;
  const int *perm, *ids, *off;
};

// Weight formats: how many input groups of 16 share a scale byte, and what the byte means.
struct E8M0Per32 {  // MXFP4, and NVFP4 folded to one power-of-two scale: 4.25 bits a weight
  static constexpr int Share = 2;
  __device__ static __forceinline__ half2 widen(unsigned char b) { return e8m0_to_half2(b); }
};
struct E4M3Per16 {  // NVFP4 as published: 4.5 bits a weight. Normal numbers only: the loader checks that no scale is zero or subnormal
  static constexpr int Share = 1;
  __device__ static __forceinline__ half2 widen(unsigned char b) {
    const half h = __ushort_as_half((unsigned short)(((b & 0x7fu) << 7) + (8u << 10)));
    return __halves2half2(h, h);
  }
};

// What a model's description gives this kernel. Everything else follows or is refused at compile time.
template <int Hidden_, int Inner_, int Cards_, int Top_, int Rows_, class Format_>
struct Experts {
  using Format = Format_;
  static constexpr int Hidden = Hidden_, Inner = Inner_ / Cards_, Top = Top_, Routes = Rows_ * Top_;
  static_assert(Inner_ % Cards_ == 0 && Hidden % 256 == 0 && Inner % 16 == 0, "no tile layout for these sizes");
};

// gate and up of the routed experts: Hidden in, 2 x Inner out, tiles of 32 outputs, eight warps along the input
template <class M, int Unroll>
__global__ void __launch_bounds__(256, 2) up(const Six p) {
  using F = typename M::Format;
  constexpr int K = M::Hidden, N = 2 * M::Inner, G = K / 16, Tiles = N / 32, Mine = G / 8, Steps = Mine / 2, S = F::Share;
  static_assert(G % 16 == 0 && N % 32 == 0);
  const int grp = blockIdx.y, n = blockIdx.x, l = threadIdx.x & 31, w = threadIdx.x >> 5;
  const int first = p.off[grp], end = p.off[grp + 1];
  if (end <= first) return;
  const int e = p.ids[grp], r = (l & 3) + (l >> 4) * 4;
  const uint2* cb = p.code + ((e * Tiles + n) * G + w * Mine) * 32 + l;
  const uint8_t* sb = p.scale + ((e * Tiles + n) * (G / S) + w * (Mine / S)) * 32 + l;
  const half2 gm = __float2half2_rn(p.gs[e] * 16384.f);
  __shared__ float2 parts[8][8][16];
#pragma unroll 1
  for (int beg = first; beg < end; beg += 8) {
    if (beg != first) __syncthreads();
    const int rows = min(8, end - beg);
    const uint4* xr = reinterpret_cast<const uint4*>(p.x) + (p.perm[beg + min(r, rows - 1)] / M::Top) * (K / 8) + w * (Mine * 2);
    float c[8] = {};
#pragma unroll Unroll
    for (int j = 0; j < Steps; j++) {
      unsigned char sc[2 / S];
#pragma unroll
      for (int i = 0; i < 2 / S; i++) sc[i] = __ldg(sb + (j * (2 / S) + i) * 32);
      uint2 v[2];
      uint4 a[4];
#pragma unroll
      for (int i = 0; i < 2; i++) v[i] = __ldcg(cb + j * 64 + i * 32);
#pragma unroll
      for (int i = 0; i < 4; i++) a[i] = xr[4 * j + i];
      half2 sm[2 / S];
#pragma unroll
      for (int i = 0; i < 2 / S; i++) sm[i] = __hmul2(F::widen(sc[i]), gm);
#pragma unroll
      for (int i = 0; i < 2; i++) dot16byte(c, a[2 * i], a[2 * i + 1], v[i], sm[i / S]);
    }
#pragma unroll
    for (int i = 0; i < 8; i += 2) {
      const int row = (l & 1) + (i & 2) + (l >> 4) * 4, pair = (l & 12) + (l & 2) / 2 + (i >> 2) * 2;
      if (row < rows) parts[w][row][pair ^ ((row & 1) * 2)] = make_float2(c[i], c[i + 1]);
    }
    __syncthreads();
    const int row = threadIdx.x / 16, col = threadIdx.x % 16;
    if (row < rows) {
      float2 v{};
#pragma unroll
      for (int k = 0; k < 8; k++) {
        const float2 q = parts[k][row][col ^ ((row & 1) * 2)];
        v.x += q.x, v.y += q.y;
      }
      reinterpret_cast<half2*>(p.y)[p.perm[beg + row] * (N / 2) + n * 16 + col] = __floats2half2_rn(v.x, v.y);
    }
  }
}

// down: Inner in, Hidden out; two adjacent tiles share the inputs, each warp holds Each groups, the last what is left
template <class M, int Unroll>
__global__ void __launch_bounds__(256, 3) down(const Six p) {
  using F = typename M::Format;
  constexpr int NT = 2, K = M::Inner, N = M::Hidden, G = K / 16, Each = (G + 7) / 8, S = F::Share;
  static_assert(N % (32 * NT) == 0 && G % S == 0);
  const int grp = blockIdx.y, l = threadIdx.x & 31, w = threadIdx.x >> 5;
  const int first = p.off[grp], end = p.off[grp + 1];
  if (end <= first) return;
  const int e = p.ids[grp], tile = e * (N / 32) + blockIdx.x * NT, r = (l & 3) + (l >> 4) * 4;
  const uint2* cb = p.code + tile * G * 32 + l;
  const uint8_t* sb = p.scale + tile * (G / S) * 32 + l;
  const half2 gm = __float2half2_rn(p.gs[e] * 16384.f);
  __shared__ float2 parts[8][NT][8][16];
#pragma unroll 1
  for (int beg = first; beg < end; beg += 8) {
    if (beg != first) __syncthreads();
    const int rows = min(8, end - beg);
    const half* xr = p.x + (r < rows ? p.perm[beg + r] : 0) * K;
    float c[NT][8] = {};
#pragma unroll Unroll
    for (int g = w * Each; g < min(w * Each + Each, G); g++) {
      uint2 v[NT];
      half2 factor[NT];
#pragma unroll
      for (int t = 0; t < NT; t++) {
        v[t] = __ldcs(cb + (g + t * G) * 32);
        factor[t] = __hmul2(F::widen(__ldg(sb + (g / S + t * (G / S)) * 32)), gm);
      }
      uint4 a{}, b{};
      if (r < rows) {
        a = *reinterpret_cast<const uint4*>(xr + g * 16);
        b = *reinterpret_cast<const uint4*>(xr + g * 16 + 8);
      }
#pragma unroll
      for (int t = 0; t < NT; t++) dot16byte(c[t], a, b, v[t], factor[t]);
    }
#pragma unroll
    for (int t = 0; t < NT; t++) {
#pragma unroll
      for (int i = 0; i < 8; i += 2) {
        const int row = (l & 1) + (i & 2) + (l >> 4) * 4, pair = (l & 12) + (l & 2) / 2 + (i >> 2) * 2;
        if (row < rows) parts[w][t][row][pair ^ ((row & 1) * 2)] = make_float2(c[t][i], c[t][i + 1]);
      }
    }
    __syncthreads();
    const int row = threadIdx.x / 32, t = (threadIdx.x / 16) % NT, col = threadIdx.x % 16;
    if (row < rows) {
      float2 v{};
#pragma unroll
      for (int k = 0; k < 8; k++) {
        const float2 q = parts[k][t][row][col ^ ((row & 1) * 2)];
        v.x += q.x, v.y += q.y;
      }
      reinterpret_cast<half2*>(p.y)[p.perm[beg + row] * (N / 2) + (blockIdx.x * NT + t) * 16 + col] = __floats2half2_rn(v.x, v.y);
    }
  }
}
}  // namespace

#include "model.h"  // generated from the model's description: using Model = Experts<Hidden, Inner, Cards, Top, Rows, Format>;
extern "C" int experts(int down_, const Six* s, cudaStream_t stream) {
  if (down_) down<Model, 1><<<dim3(Model::Hidden / 64, Model::Routes), 256, 0, stream>>>(*s);
  else up<Model, 2><<<dim3(2 * Model::Inner / 32, Model::Routes), 256, 0, stream>>>(*s);
  return cudaGetLastError();
}
