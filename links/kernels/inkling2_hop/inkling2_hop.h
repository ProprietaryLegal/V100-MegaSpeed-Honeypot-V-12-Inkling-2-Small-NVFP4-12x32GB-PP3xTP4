// SPDX-License-Identifier: Apache-2.0
// The first and the last launch of a board's round (models/inkling2/engine/FRAME.md): the tokens looked up, or the state taken from the board before; the state handed on.
// README.md has the contract in words. Plain C types only. Every function returns the CUDA error code (0: fine).
#pragma once
#include <stdint.h>

// What the first settle of a board finds ready besides its scores, as every settle leaves it for the next one (inkling2_settle.h).
struct InkFirst {
  const void* history;   // FP16 [32][4608]: the ring of the first settle's convolution, conversation 0
  int64_t slot_bytes;    // conversation s has its rings s * slot_bytes further on
  void* before;          // FP16 [3][4608]: gets the rows pos - 3 to pos - 1 of it
};

// A round's number is its `step`: 1 for the first one, the same on all twelve cards. A round with live = 0 goes through all boards like any other, so that all of them count alike.
// What has to be set back after the kernels' first launches: every `counts` (0), `places` and `relay` (0xff), the ring's `step` words.

// Stage A. Waits until the host has written the record of round n into its ring, n = this launch's number since the start, from 1 on, and makes the input of layer 0.
struct InkStart {
  const void* ring;      // ink::Round[64], pinned memory: record n at place n % 64, its `step` = n written last
  uint32_t* counts;      // inkling2_hop_counts_bytes() bytes of card memory, all 0 at the start; the launch counts itself there
  void* round;           // ink::Round, card memory: gets the record
  const void* table[4];  // FP16 [201024][1152]: the four cards' quarters of the normalized embedding (three of them read over NVLink)
  const float* norm;     // FP32 [4608]: attn_norm of layer 0
  const void* settle;    // the table of the first settle (inkling2_settle_prepare, 1 ask): its query
  void* blocks;          // FP16 [8 blocks][8][4608]: block 0 is written
  void* x;               // FP16 [8][4608]
  float* scores;         // [1][8][8]: of the first settle
  struct InkFirst first;
  uint32_t* status;      // written only on failure: 0x57A20001 no record came in time, 0x57A20002 a token that does not exist; live is 0 then
  int64_t limit;         // clock ticks it waits
};

// A round's state on a card at a board's edge.
struct InkState {
  void* round;           // ink::Round, card memory
  void* x;               // FP16 [asks][8][4608]: the input of the next board's first wide multiply
  void* partial;         // FP32 [8][4608]
  void* blocks;          // FP16 [8][8][4608], `done` of them travel
  void* features;        // FP16 [8][8][4608], the first `taps` travel
  float* scores;         // [1][8][8]: of the next board's first settle
  int32_t asks, done, taps;
};

// The last launch of stages A and B. Of a round with live = 0 only the head travels.
struct InkSend {
  struct InkState state;
  int32_t card;          // 0 to 3: the quarter this card sends, channels 1152 card to 1152 card + 1151
  int32_t given_done, given_taps;  // so many of the first blocks and features this board has itself taken from the board before. They lie in those places still and are not sent: the next board
                                   // takes them there (InkTake.older)
  uint32_t* count;       // a word of card memory, 0 at the start and after every launch: whoever writes last raises all flags, behind one fence
  void* places;          // inkling2_hop_places_bytes(): pinned memory that this card's partner on the next board reads, or that partner's own memory; all bytes 0xff at the start.
                         // Eight places, round n in place n % 8: round n begins on the board before only when the board behind has ended round n - 8 (FRAME.md keeps it to 4)
};

// The first launch of stages B and C. Waits for round n, n = this launch's number, from its partner; the four cards of the board pass their quarters round.
struct InkTake {
  struct InkState state;
  int32_t card;
  const void* places;
  const void* older;     // the places that the board before has taken this round from, and what lay in them: from there come the first blocks and features, which that board has not handed on. Null: it
  int32_t older_asks, older_done, older_taps;  // has handed on everything. Round n's place there is written over by round n + 8, which begins when this board has long ended round n
  void* relay[4];        // inkling2_hop_relay_bytes() bytes in the memory of each card of this board; all bytes 0xff at the start
  uint32_t* counts;
  const int32_t* now;    // stage C: the chain that lives in slot s is now[s * now_stride]; another chain's round gets live = 0. Null: no such test
  int32_t now_stride;
  const uint32_t* alive; // stage B: [slots], rounded up to a whole number of fours; pinned memory in which the host writes the chain that lives in slot s as soon as it knows. A round of an older
  int32_t slots;         // chain gets live = 0. Only card 0 reads it, and tells the others over `relay`. All 0: every round lives. Null: no such test
  struct InkFirst first; // from this board's own ring
  uint32_t* status;      // written only on failure: 0x57A20003 the round did not come in time, 0x57A20004 card 0 did not say whether it lives, 0x57A20010 | cards whose quarter did not come; live is
                         // 0 then
  int64_t limit;
};

#ifdef __cplusplus
extern "C" {
#endif
int64_t inkling2_hop_counts_bytes(void);
int64_t inkling2_hop_places_bytes(void);
int64_t inkling2_hop_relay_bytes(void);
#ifdef __cplusplus
}
#endif
