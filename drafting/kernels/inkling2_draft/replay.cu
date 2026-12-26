// SPDX-License-Identifier: Apache-2.0
// For replay.py only, and only for the drafter's layers of before layers.cu: the three neighbours' parts of a product, before the settle that waits for them. They say what this card says.
#include "wire.cuh"

namespace {
constexpr int Packets = ink::Rows * ink::Hidden / 8, Threads = 256;

__global__ void parts(const uint4* own, uint4* mail, int card) {
  const int i = blockIdx.x * Threads + threadIdx.x;
  const uint4 v = own[i];
#pragma unroll
  for (int c = 0; c < wire::Cards; ++c)
    if (c != card) mail[c * Packets + i] = v;
}
}  // namespace

extern "C" int inkling2_draft_replay_parts(const void* own, void* mail, int card, cudaStream_t stream) {
  parts<<<Packets / Threads, Threads, 0, stream>>>(static_cast<const uint4*>(own), static_cast<uint4*>(mail), card);
  return cudaGetLastError();
}
