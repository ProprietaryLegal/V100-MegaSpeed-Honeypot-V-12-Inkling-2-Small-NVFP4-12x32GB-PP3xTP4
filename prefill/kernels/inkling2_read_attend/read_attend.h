// SPDX-License-Identifier: Apache-2.0
// The attention half of a chunk of reading on one card (DESIGN.md section 5, P1 to P4): what the engine calls. README.md says what each step computes.
#pragma once
#include <cuda_runtime.h>
#include <stdint.h>

#include "../../../models/inkling2/include/inkling2_abi.h"

#ifndef BREAK
#define BREAK 0  // the test builds versions spoiled on purpose, -DBREAK=1 and so on: prefill/tests/test_inkling2_read_attend.py lists them
#endif

namespace ink {
constexpr int OldRows = 1056;        // rows before the chunk in a local layer's work area: the window, and what a step of 32 keys reaches further
constexpr int PastRows = 32;         // and behind it, zero
constexpr int BiasRows = 1280, BiasZero = 128;  // the prepared table of position biases: row d + 128 holds proj[:, d], rows outside 0 <= d < 1024 are zero

// Everything the three steps after the wide multiply need. All pointers are card memory; what changes from chunk to chunk is read there: head->pos and
// head->live (rows of the chunk that exist; the rest is padding).
struct ReadAttend {
  const Round* head;        // step, slot, pos, live; the tokens are not looked at
  const uint16_t* y;        // [rows][WideOut] the wide multiply's output, its groups at AtQ, AtGate, AtR, AtSink, AtK, AtKDyn, AtV, AtVDyn
  const float* k_taps;      // [4][256]
  const float* v_taps;      // [4][256]
  const float* q_scale;     // [12][128]
  const float* r_scale;     // [12][16]
  const uint16_t* bias;     // [BiasRows][16] made once by inkling2_read_bias
  uint16_t* slot;           // of conversation 0: [2: K, V][2 heads][1088 or cap][128]; head->slot says whose rows these are
  uint16_t* history;        // of conversation 0: [32][512]
  uint16_t* work;           // local layers: [2][2][OldRows + rows + PastRows][128]; global layers: not used
  float* parts;             // inkling2_read_parts_bytes()
  uint16_t* out;            // [rows][1536]
  int32_t rows;             // of the graph: a multiple of 64
  int32_t cap;              // places of a global layer's slot, a multiple of 32; 0: a local layer
  int32_t blocks;           // over how many blocks the attention is spread, one to a unit of the card; 80 on a V100
  int64_t slot_bytes;       // from one conversation's keys and values to the next one's,
  int64_t history_bytes;    // and from its history to the next one's
};

// One of the two multiplies of the half, y[rows][..] = x[rows][k] W^T, with W as decode/kernels/inkling2_dense prepares it in 16 bits: reading and writing share
// one copy. Results are FP16 after sums in FP32. Rows of the padding are computed or not, nobody may use them.
struct ReadMultiply {
  const Round* head;     // live is looked at
  const void* matrix;    // made by inkling2_dense_prepare
  const uint16_t* x[3];  // FP16 [rows][k] for each group of W's rows; the same pointer three times where there is one input
  uint16_t* y[4];        // FP16 [rows / 4][ld] for each quarter of the rows: one's own memory or a neighbour's
  int32_t k;             // 4608 or 1536
  int32_t group[3];      // rows of W in each group: {3276, 256, 256}, {3276, 264, 264}, {4608, 0, 0} ...; each begins a new tile of 32
  int32_t column[3];     // first column of each group in y
  int32_t rows, ld;      // rows of the graph, a multiple of 64
  int32_t last;          // 0: every row is wanted; otherwise only the last so many rows that are live (the windowed layers of the drafter)
};

// The drafter's keys and values of a chunk's rows for one of its layers: y is the multiply of the layer's mixed features with `D{i}.context` [512][4608].
struct ReadContext {
  const Round* head;
  const uint16_t* y;    // FP16 [rows][512]: k 256, v 256
  const float* k_norm;  // [128] `D{i}.context_k_norm`
  uint16_t* slot;       // of conversation 0: with a window FP16 [2: K, V][2 heads][1088][128], row p at p % 1088; the layer that sees the whole text in 8 bits, bytes [2][2][cap / 8][1152] (inkling2_kv8.h)
  int32_t rows, cap;    // cap 0: a layer with a window; otherwise the places of the slot, a multiple of eight
  int64_t slot_bytes;   // from one conversation's to the next one's
};

#ifdef __CUDACC__
// The memory of the conversation that the chunk belongs to.
template <class Args>
__device__ __forceinline__ uint16_t* slot_of(const Args& a) { return a.slot + (BREAK == 21 ? 0 : a.head->slot) * (a.slot_bytes / 2); }
__device__ __forceinline__ uint16_t* history_of(const ReadAttend& a) { return a.history + (BREAK == 22 ? 0 : a.head->slot) * (a.history_bytes / 2); }
#endif

// Pointers and sizes as the kernels need them.
inline bool sound(const ReadAttend* a) {
  const uintptr_t sixteen = (uintptr_t)a->head | (uintptr_t)a->y | (uintptr_t)a->k_taps | (uintptr_t)a->v_taps | (uintptr_t)a->q_scale | (uintptr_t)a->r_scale |
                            (uintptr_t)a->bias | (uintptr_t)a->slot | (uintptr_t)a->history | (uintptr_t)a->work | (uintptr_t)a->parts | (uintptr_t)a->out;
  return sixteen % 16 == 0 && a->head && a->y && a->slot && a->history && a->out && a->parts && (a->cap || a->work) && a->rows > 0 && a->rows % 64 == 0 &&
         a->cap >= 0 && a->cap % 32 == 0 && a->blocks > 0 && a->slot_bytes >= 0 && a->slot_bytes % 16 == 0 && a->history_bytes >= 0 && a->history_bytes % 16 == 0;
}
}  // namespace ink

extern "C" {
int64_t inkling2_read_work_bytes(int rows);
int64_t inkling2_read_parts_bytes(int blocks);
int inkling2_read_kv_bits(void);  // of the global layers' keys and values: 16, FP16; 8, inkling2_kv8.h
// The position biases of a layer in the order the attention reads them: proj FP32 [16][1024] to out FP16 [BiasRows][16]. Once, at the start.
int inkling2_read_bias(const float* proj, uint16_t* out, cudaStream_t stream);
int inkling2_read_kv(const ink::ReadAttend* a, cudaStream_t stream);      // keys and values of the chunk: convolution, clip or norm
int inkling2_read_attend(const ink::ReadAttend* a, cudaStream_t stream);  // scores, softmax with bias and sink, gate
int inkling2_read_finish(const ink::ReadAttend* a, cudaStream_t stream);  // joins what two blocks shared; ring and history
int inkling2_read_multiply(const ink::ReadMultiply* a, cudaStream_t stream);
int inkling2_read_context(const ink::ReadContext* a, cudaStream_t stream);
}
