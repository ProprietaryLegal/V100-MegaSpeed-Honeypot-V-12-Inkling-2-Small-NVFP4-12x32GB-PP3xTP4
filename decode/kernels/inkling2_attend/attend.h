// SPDX-License-Identifier: Apache-2.0
// The attention of a round (D3 of models/inkling2/DESIGN.md): what the caller hands over. Plain C types; README.md has the contract in words.
#pragma once
#include <cuda_runtime.h>
#include <stdint.h>

extern "C" {
// One layer's small tensors on one card as the pack has them, FP32: [12][128], [12][16], [16][1024], [4 lags][256] twice.
struct inkling2_attend_weights {
  const float *q_scale, *r_scale, *rel_proj, *k_taps, *v_taps;
};
struct inkling2_attend_args {
  const void* wide;    // FP16 [8][3872]: the wide multiply's rows, columns as ink::AtQ .. ink::AtVDyn have them; 16-byte aligned
  void* round;         // struct ink::Round: slot, pos, live. A launch that gives up sets live = 0, so that the launches behind it do nothing
  void* kv;            // slot 0: FP16 [K, V][2 key heads][places][128], or of a global layer, where the library says 8 bits, [..][places / 8][1152 bytes] (inkling2_kv8.h); 16-byte aligned. Places no row
                       // sees must hold keys and values of some conversation, or zeros (never NaN, never numbers a key cannot have): zero the memory once
  void* history;       // slot 0: FP16 [32][512]: K's 256 inputs of the convolution, then V's; zeroed at the start of a conversation; 16-byte aligned
  const void* table;   // inkling2_attend_table_bytes(), filled by inkling2_attend_prepare; 128-byte aligned
  void* out;           // FP16 [8][1536]: the gated output, what the out multiply reads; 16-byte aligned
  void* room;          // inkling2_attend_room_bytes(), the kernel's own; 128-byte aligned; every byte 0x7F before the first launch and after one that gave up
  uint32_t* status;    // written only when a block waited longer than `limit` for a part: 0xA77E0000 | key head << 8 | a split that was missing (mod 32)
  int64_t kv_step;     // bytes from one slot's kv to the next one's, a multiple of 16
  int64_t history_step;
  int64_t limit;       // clock ticks a block waits for the others of its launch
  int32_t places;      // 1088: a local layer's ring; otherwise a global layer's length, a multiple of 4096
  int32_t plain;       // 0. 1: the later parts of the program are not run once for nothing while the keys are on the way (for the sanitizer and the clock)
};

int inkling2_attend_kv_bits(void);  // of the global layers' keys and values: 16, FP16; 8, inkling2_kv8.h
int64_t inkling2_attend_table_bytes(void);
int64_t inkling2_attend_room_bytes(void);
int inkling2_attend_prepare(const inkling2_attend_weights* weights, void* table, cudaStream_t stream);
int inkling2_attend(const inkling2_attend_args* args, cudaStream_t stream);
}
