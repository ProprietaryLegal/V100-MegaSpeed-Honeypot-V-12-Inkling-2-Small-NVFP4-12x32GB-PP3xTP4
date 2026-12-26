// SPDX-License-Identifier: Apache-2.0
// What experts.cu is given (engine/clib.py reads the struct from here).
#pragma once
#include <stdint.h>

// What the launch needs. Every pointer is card memory of this card, but mail: mail[1][r] of the three other cards in any order (peer access).
// Rows from Round.live on are neither read nor written, in `part` and the mail neither; with live = 0 nothing is.
struct Inkling2Experts {
  void* round;            // ink::Round; a launch that waited in vain sets live = 0
  const void* x;          // FP16 [8][4608]
  const void* router;     // from inkling2_router_prepare
  const void* bias;       // FP32 [384]
  const void* up_gs;      // FP32 [384]
  const void* down_gs;    // FP32 [384]
  const void* experts;    // from inkling2_experts_prepare, all 384
  void* scratch;          // inkling2_experts_bytes() bytes, one a card and queue; inkling2_experts_start before the first launch and after a failure
  void* table;            // ink::RouteTable, or null
  void* part;             // FP16 [8][4608], no half of it 0x7f7f
  void* mail[3];          // FP16 [8][4608] each, the same bits
  uint32_t* status;       // written only by a launch that waited in vain: 0x0E470000 | u for routing unit u, 0x0E470100 + e for expert e's activations
  int64_t limit;          // clock ticks a thread waits
};
