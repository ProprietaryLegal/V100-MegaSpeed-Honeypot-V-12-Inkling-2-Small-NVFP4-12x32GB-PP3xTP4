// SPDX-License-Identifier: Apache-2.0
// The rings and histories of a seat as they stand before one position, packed into one run of memory: ring behind ring, the oldest row first.
#pragma once
#include "store.h"

namespace ink::store {
int64_t mark_bytes(const StageC& stage);
// The rings of a stage as the kernel wants them, on the current card: one piece of memory, freed by its first address. tiles = 0: the card's memory gave out.
struct MarkTable {
  void* rings = nullptr;
  void* ring_of = nullptr;  // of each tile
  int32_t tiles = 0;
};
MarkTable mark_table(const StageC& stage);

// All three return the CUDA error code of the launch; `seat` is the seat's fixed part, `at` the first position that is not in the mark.
int mark_pack(const MarkTable& table, const char* seat, char* packed, int32_t at, cudaStream_t queue);
int mark_unpack(const MarkTable& table, char* seat, const char* packed, int32_t at, cudaStream_t queue);
int mark_clear(const MarkTable& table, char* seat, cudaStream_t queue);  // before a text's first token: the histories' last rows are zero
}  // namespace ink::store
