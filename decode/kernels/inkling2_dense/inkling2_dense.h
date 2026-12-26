// SPDX-License-Identifier: Apache-2.0
// The dense multiplies of a round of Inkling 2 Small: y[8][rows] = x[8][k] * W[rows][k]^T, one launch. README.md says what was tried and measured.
// Plain C types only: the engine and the tests fill these structs through ctypes. Every function returns the CUDA error code (0: fine).
#pragma once
#include <stdint.h>

// A matrix. Its rows come in up to three groups; each group has an input of its own and its own place in y.
//   wide, local layer:  k 4608, rows {3276, 256, 256}, the same x three times;  global layer: rows {3276, 264, 264}
//   out: k 1536, rows {4608, 0, 0};  head: k 4608, rows {50256, 0, 0}
struct InkDenseShape {
  int32_t k;        // a multiple of 256
  int32_t bits;     // a weight: 12 (a BF16 number, all but 1 in 10,000 exactly), 11 (all but 2 to 5 in 100), 9 or 8 (with a factor for 32 neighbours): the order of writing, for
                    // inkling2_dense. 16 (exact): the order of reading, for inkling2_read_multiply, not for inkling2_dense. README.md: what each costs
  int32_t rows[3];  // 0: no such group
};

// From the pack's order [rows][k] to the order of writing or of reading. Once, at the start of the engine.
struct InkDensePrepare {
  InkDenseShape shape;
  int32_t bf16;       // what src holds: 1 BF16, 0 FP16
  const void* src;    // [rows[0] + rows[1] + rows[2]][k]
  void* matrix;       // inkling2_dense_bytes(&shape) bytes, 16-byte aligned
  uint32_t* inexact;  // [1], card memory: added to it, the count of values the chosen bits do not hold exactly
};

// The same to the order of writing in 9 or 8 bits, from numbers that were chosen before, for instance so that their errors cancel on real inputs: weight = code * factor * power, taken as they are.
struct InkDenseTake {
  InkDenseShape shape;
  const int16_t* code;    // [rows[0] + rows[1] + rows[2]][k]: -255 to 255; with 8 bits -127 to 127
  const uint8_t* factor;  // [the same rows][k / 32], one for 32 neighbours: (1 + m / 32) * 2^(b - 7), b in bits 7 to 5, m below
  const float* power;     // [the same rows], a power of two
  void* matrix;           // inkling2_dense_bytes(&shape) bytes, 16-byte aligned
};

// From a matrix in the order of writing to the same one in the order of reading, for the multiplies of a chunk. Its numbers are what the fewer bits hold.
struct InkDenseOpen {
  InkDenseShape shape;  // of `matrix`
  const void* matrix;
  void* opened;       // inkling2_dense_bytes of the same shape with bits = 16, 16-byte aligned
  const void* round;  // struct ink::Round: with live = 0 nothing is touched. Null: always
};

enum InkDenseTo { InkFp16 = 0, InkFp32 = 1, InkMail = 2 };

struct InkDense {
  InkDenseShape shape;
  int32_t to;          // InkFp16: y; InkFp32: y in FP32; InkMail: y in FP16 and the same into the mailboxes of the three other cards
  const void* matrix;  // from inkling2_dense_prepare
  const void* round;   // struct ink::Round of inkling2_abi.h, card memory: rows from `live` on are neither written nor sent, with live = 0 nothing at all. Null: eight rows
  const void* x[3];    // FP16 [8][k] of each group, 16-byte aligned
  void* y;             // [8][ld], 16-byte aligned. Of the live rows each group's columns are written, and zeros behind them up to the next multiple of 16; nothing else
  int32_t ld;          // a multiple of 32
  int32_t column[3];   // first column of each group, a multiple of 32
  int32_t card;        // InkMail: this card's number r and, for every other card, where r's part [8][ld] goes (mail[0][r]); box[r] is not read
  int32_t passing;     // 1: the weights are marked as read once, and the card's second cache keeps what it held. The same bits either way. Which is faster depends on what stands behind: the
                       // settle and the attention gain 1.4 to 1.9 us, the experts of a real stage lose up to 6 (README). 0 for the heads and the drafter, whose large matrices take 5 to 10 % longer with it
  void* box[4];
};

#ifdef __cplusplus
extern "C" {
#endif
int64_t inkling2_dense_bytes(const struct InkDenseShape* shape);  // -1: not a shape this library knows
// int inkling2_dense_prepare(const struct InkDensePrepare*, cudaStream_t);
// int inkling2_dense_take(const struct InkDenseTake*, cudaStream_t);
// int inkling2_dense_open(const struct InkDenseOpen*, cudaStream_t);
// int inkling2_dense(const struct InkDense*, cudaStream_t);
#ifdef __cplusplus
}
#endif
