// SPDX-License-Identifier: Apache-2.0
// Once, when a layer has been read into the card: from the order of the packs (DESIGN.md 3.1) to the order experts.cu reads in.
//   experts  [384][36 tiles][72 chunks] then [144 tiles][9 chunks] of 1,152 bytes, everything of an expert together: a chunk is four neighbouring groups of a
//            tile, and a lane finds its 64 codes in two loads of 16 bytes and its four scales in one of 4. The bits inside a word are arranged as fp4.cuh says.
//   router   [48 units of 8 experts][144][32 lanes] x 16 bytes: a quad pair of the tensor cores has eight experts and a quarter of the inputs.
#include <cuda_runtime.h>

#include <cstdint>

#include "../../../models/inkling2/include/inkling2_abi.h"
#include "fp4.cuh"

namespace {
using namespace ink;
constexpr int UpTiles = 36, DownTiles = 144, UpGroups = 288, DownGroups = 36, UpChunks = 72, DownChunks = 9, ExpertChunks = UpTiles * UpChunks + DownTiles * DownChunks;
struct Slab {
  uint4 code[2][32];
  uint32_t scale[32];
};
// Eight codes: from the packs' nibbles, inputs 0 2 4 6 1 3 5 7 from the lowest on, to the order of fp4.cuh.
__device__ __forceinline__ uint32_t codes_at_home(uint32_t w) {
  auto code = [&](int input) { return (w >> (4 * (input / 2 + (input & 1) * 4))) & 15u; };  // sign, then three value bits
  uint32_t out = 0;
  for (int j = 0; j < 4; ++j) {
    const uint32_t even = code(even_input(j)), odd = code(even_input(j) + 4);
    out |= ((even & 8u) << 4 | (even & 7u) << 1 | (odd & 7u) << 4 | odd >> 3) << (8 * j);
  }
  return out;
}
// One warp a chunk.
__global__ void prepare_experts(const uint2* __restrict__ code13, const uint8_t* __restrict__ scale13, const uint2* __restrict__ code2, const uint8_t* __restrict__ scale2,
                                Slab* __restrict__ to, int experts) {
  const long long all = static_cast<long long>(experts) * ExpertChunks, step = static_cast<long long>(gridDim.x) * blockDim.x / 32;
  const int lane = threadIdx.x & 31;
  for (long long i = static_cast<long long>(blockIdx.x) * (blockDim.x / 32) + threadIdx.x / 32; i < all; i += step) {
    const int e = i / ExpertChunks, c = i % ExpertChunks;
    const bool up = c < UpTiles * UpChunks;
    // the first of the chunk's four groups, counted from the start of the block
    const long long g = up ? (static_cast<long long>(e) * UpTiles * UpGroups + c / UpChunks * UpGroups + c % UpChunks * 4)
                           : (static_cast<long long>(e) * DownTiles * DownGroups + (c - UpTiles * UpChunks) / DownChunks * DownGroups + (c - UpTiles * UpChunks) % DownChunks * 4);
    const uint2* code = (up ? code13 : code2) + g * 32 + lane;
    const uint8_t* scale = (up ? scale13 : scale2) + g * 32 + lane;
    const uint2 v0 = code[0], v1 = code[32], v2 = code[64], v3 = code[96];
    to[i].code[0][lane] = make_uint4(codes_at_home(v0.x), codes_at_home(v0.y), codes_at_home(v1.x), codes_at_home(v1.y));
    to[i].code[1][lane] = make_uint4(codes_at_home(v2.x), codes_at_home(v2.y), codes_at_home(v3.x), codes_at_home(v3.y));
    to[i].scale[lane] = (scale[0] | uint32_t{scale[32]} << 8 | uint32_t{scale[64]} << 16 | uint32_t{scale[96]} << 24) + 0x78787878u;  // no byte is above 0x7e
  }
}
__global__ void prepare_router(const uint4* __restrict__ from, uint4* __restrict__ to) {  // from: [Experts][Hidden] FP16
  const int unit = blockIdx.x, load = blockIdx.y, lane = threadIdx.x, quad = (lane >> 2) & 3;
  to[(unit * 144 + load) * 32 + lane] = from[(unit * 8 + (lane & 3) + (lane >> 4) * 4) * (Hidden / 8) + quad * 144 + load];
}
}  // namespace

extern "C" int64_t inkling2_experts_prepared_bytes(int32_t experts) { return experts >= 0 ? int64_t{experts} * ExpertChunks * int64_t{sizeof(Slab)} : -1; }
// The four blocks of a layer's `.experts` file from the same expert on, `experts` of them (a whole layer, or a few at a time where memory is short), and where these
// experts go: inkling2_experts_prepared_bytes(experts) bytes elsewhere, aligned to 128. Expert e of a layer goes to inkling2_experts_prepared_bytes(e).
extern "C" int inkling2_experts_prepare(const void* code13, const void* scale13, const void* code2, const void* scale2, int32_t experts, void* to, cudaStream_t stream) {
  if (!code13 || !scale13 || !code2 || !scale2 || !to || (reinterpret_cast<uintptr_t>(code13) | reinterpret_cast<uintptr_t>(code2)) % 8 || reinterpret_cast<uintptr_t>(to) % 128 ||
      experts < 1 || experts > Experts)
    return cudaErrorInvalidValue;
  prepare_experts<<<640, 256, 0, stream>>>(static_cast<const uint2*>(code13), static_cast<const uint8_t*>(scale13), static_cast<const uint2*>(code2), static_cast<const uint8_t*>(scale2),
                                           static_cast<Slab*>(to), experts);
  return cudaGetLastError();
}
// router: FP16 [384][4608]; to: as many bytes elsewhere.
extern "C" int inkling2_router_prepare(const void* router, void* to, cudaStream_t stream) {
  if (!router || !to || reinterpret_cast<uintptr_t>(router) % 16 || reinterpret_cast<uintptr_t>(to) % 16) return cudaErrorInvalidValue;
  prepare_router<<<dim3(48, 144), 32, 0, stream>>>(static_cast<const uint4*>(router), static_cast<uint4*>(to));
  return cudaGetLastError();
}
