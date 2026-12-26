// SPDX-License-Identifier: Apache-2.0
// From one half of a layer to the next (D1 and D5 of models/inkling2/DESIGN.md): what the caller hands over. README.md has the contract in words.
// Plain C types only: the engine and the tests fill these structs through ctypes. Every function returns the CUDA error code (0: fine).
#pragma once
#include <stdint.h>

// The constants of one settle, once at the start: the taps folded with the convolution's divisor, the queries with sqrt(4608), all in the order the kernel reads them.
struct InkSettlePrepare {
  const float* taps;   // [4 lags][4608]: attn_taps after the attention, mlp_taps after the experts
  const float* query;  // [asks][4608]: mlp_query; or the NEXT layer's attn_query (output_query after the last layer)
  const float* norm;   // [asks][4608]: mlp_norm; or the next layer's attn_norm (norm after the last layer)
  int32_t asks;        // 1, or 3 before a global layer
  void* table;         // inkling2_settle_table_bytes(asks) bytes, 16-byte aligned
};

// One settle. Rows from Round.live on are neither read nor written anywhere, in the mail neither. Settles run one after the other in one queue, and each makes two
// things ready for the next one (next_*): how the completed blocks score against its queries, and the three rows before this round of its convolution.
struct InkSettle {
  void* round;              // ink::Round, card memory. live = 0: nothing is read or written. A launch that waited in vain sets live = 0
  void* mail;               // FP16 [4][8][4608]: this card's ink::Mailbox.mail[epoch]; the live rows are emptied (0x7f7f) after reading
  void* part;               // FP16 [8][4608]: this card's own part, escaped like the mail; emptied too
  int32_t card;             // 0 to 3
  int32_t asks;             // 1 or 3
  const void* table;        // from inkling2_settle_prepare
  const void* before;       // FP16 [3][4608]: this convolution's rows pos - 3 to pos - 1
  void* history;            // FP16 [32][4608]: this convolution's ring of conversation 0, row p at p % 32; the live rows are written
  int64_t slot_bytes;       // conversation s has its rings s * slot_bytes further on (s = Round.slot)
  void* partial;            // FP32 [8][4608]
  int32_t set;              // 1: the sum begins a new partial (after the attention of layers 0, 6, ..); 0: it is added
  int32_t done;             // completed blocks the mix sees, 1 to 8
  int32_t keep;             // 1: the normalized partial becomes block number `done` (before layers 6, 12, ..); asks is 1 then
  void* blocks;             // FP16 [8 blocks][8][4608]
  void* tap;                // FP16 [8][4608]: the raw partial for the drafter, or null
  const float* scores;      // [asks][8 rows][8 blocks]: q . n_j / sqrt(4608) of the completed blocks
  void* x;                  // FP16 [asks][8][4608]
  int32_t next_asks;        // of the settle that follows, 0 if none follows on this board (then the four pointers below are not used)
  const void* next_table;   // its table (the last settle of a board: the table of the next board's first settle)
  float* next_scores;       // its scores, [next_asks][8][8]
  const void* next_history; // its convolution's ring, or null (the last settle of a board)
  void* next_before;        // its `before`
  void* meet;               // inkling2_settle_meet_bytes() bytes, one a card and queue; all bytes 0x7f before the first launch and after a failure
  uint32_t* status;         // written only by a launch that waited in vain: 0x5E770000 | place << 8 | which. Place 0: the cards that were missing; 1, 2: its own blocks
  int64_t limit;            // clock ticks a thread waits
};

#ifdef __cplusplus
extern "C" {
#endif
int64_t inkling2_settle_table_bytes(int32_t asks);
int64_t inkling2_settle_meet_bytes(void);
#ifdef __cplusplus
}
#endif
