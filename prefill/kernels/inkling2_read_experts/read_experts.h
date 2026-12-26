// SPDX-License-Identifier: Apache-2.0
// The experts of a chunk of reading (DESIGN.md section 5, P8, and the routing of P6): what the library offers.
// Every launch has a fixed grid, reads what changes from card memory and uses no memory but what it is given.
#pragma once
#include <cuda_runtime.h>
#include <stdint.h>

// The live rows of a chunk choose their eight experts. Row t's choice goes to pick[t * 8] and weight[t * 8], best score first; rows from *live on are left alone. Ties go to the lower expert.
struct ReadRoute {
  const uint16_t* x;       // FP16 [N][4608]
  const uint16_t* router;  // FP16 [384][4608]
  const float* bias;       // [384]
  const int32_t* live;     // rows of the chunk that count, in card memory
  int32_t* pick;           // [N][8]
  float* weight;           // [N][8]
  float* work;             // inkling2_read_route_bytes() bytes, 16-byte aligned, free again when the launches are done
  int32_t rows;            // N: at most 4096
};

// One layer's experts for a whole chunk of N rows, this card's part of the output.
struct ReadExperts {
  const void* experts;  // the layer's experts as inkling2_experts_prepare leaves them (decode/kernels/inkling2_experts), 128-byte aligned
  const float* up_gs;   // [384], amax / denominator as the packs have it
  const float* down_gs;
  const uint16_t* x;    // FP16 [N][4608]
  const int32_t* pick;  // [N][8]
  const float* weight;  // [N][8]
  const int32_t* live;  // rows of the chunk that count, in card memory
  uint16_t* out[4];     // this card's part of the output, pushed to the rows' owners: row n is FP16 [4608] at out[n / (N / 4)] + n % (N / 4) * 4608; rows from *live on are left alone
  void* work;           // inkling2_read_experts_bytes(N) bytes, 256-byte aligned, free again when the launches are done
  int32_t rows;         // N: a multiple of 64, at most 4096
  int32_t* late;        // pinned host memory, 0 at first: 1 + a tile whose inner values did not come in time. Then the numbers of this chunk count for nothing
  int64_t limit;        // clock ticks a block waits for them
};

extern "C" {
int inkling2_read_route(const ReadRoute* args, cudaStream_t stream);
int64_t inkling2_read_route_bytes(void);
int inkling2_read_experts(const ReadExperts* args, cudaStream_t stream);
int64_t inkling2_read_experts_bytes(int32_t rows);
// One launch of those that inkling2_read_experts makes one behind the other (0: the routes by expert, 1: the experts and the rows' sums), for measurements.
int inkling2_read_experts_piece(const ReadExperts* args, int which, cudaStream_t stream);
}
