// SPDX-License-Identifier: Apache-2.0
// Halves of layers of writing, for rounds of at most four rows: what the caller hands over. Plain C types only: the engine and the tests fill the structs through ctypes. A half is
// one launch, or one of a list that is one launch (inkling2_stage_open).
// Every pointer is memory of this card but `out`, which are the three other cards' mailboxes (peer access). Every function returns the CUDA error code (0: fine).
//
// Both halves begin with the end of the half before (links/kernels/inkling2_settle: fields and meaning of InkSettle with asks = 1).
#pragma once
#include <stdint.h>

struct InkHalf {
  void* round;              // ink::Round; live is 0 to 4. live = 0: nothing is read or written. A launch that waited in vain, or finds more than four rows, sets live = 0
  void* mail;               // FP16 [4][8][4608]: this card's mail of the half before; the live rows are emptied (0x7f7f) after reading
  void* part;               // FP16 [8][4608]: in: this card's own part of the half before; out: its part of this half's output
  int32_t card;             // 0 to 3
  int32_t set;              // 1: the sum begins a new partial
  int32_t done;             // completed blocks the mix sees, 1 to 8
  int32_t keep;             // 1: the normalized partial becomes block number `done`
  const void* table;        // from inkling2_settle_prepare
  const void* before;       // not read: the three rows before come out of the history
  void* history;            // FP16 [32][4608]
  int64_t slot_bytes;
  void* partial;            // FP32 [8][4608]
  void* blocks;             // FP16 [8 blocks][8][4608]
  void* tap;                // FP16 [8][4608]: the raw partial for the drafter, or null
  const float* scores;      // [8 rows][8 blocks]; read by the first half of a launch only, the others know them from the half before
  void* x;                  // FP16 [8][4608]: a copy of the input it makes, or null
  int32_t next_asks;        // of the settle that follows, 1 or 3; 0: none follows on this board
  int32_t pad;
  const void* next_table;
  float* next_scores;
  const void* next_history;  // both null if a half of this kind follows
  void* next_before;
  void* out[3];             // FP16 [8][4608] each: this card's place in the other cards' mail of this half
  void* room;               // inkling2_stage_room_bytes() bytes, one a card and queue, for both halves of all layers; inkling2_stage_start before the first launch and after a failure
  uint32_t* status;         // written only by a launch that gave up, by one of the first blocks that did, and only over 0: 0x57A60000 | half of the launch << 12 | what. Below 0x100: the cards that
                            // were missing, 0x10: card 0's word on whether the round lives; 0x100, 0x200, 0x400: sums, input, next scores of other blocks; 0x300: scores or gated values; 0x500 + a
                            // route: activations; 0x600, 0x700 + a split: products, means; 0x800: the scores that the half before made; 0x900: the row before in the same round; 0xF00: too many
                            // rows; 0xF01: an earlier launch gave up and nobody has called inkling2_stage_start since. What such a launch has sent to other cards is right; what is missing never comes
  int64_t limit;            // clock ticks a thread waits
};

// The experts' half: it takes the attention's output.
struct InkExpertsHalf {
  struct InkHalf settle;
  const void* router;       // the router in the writing order of 11 bits (inkling2_dense_prepare, rows 384, 0, 0), its rows in the order below
  const float* router_scale;  // the 384 factors behind it
  const float* bias;        // [384]. Row a of the router and bias a are those of expert (a % 12) * 32 + a / 12
  const float* up_gs;       // [384] in the experts' own order
  const float* down_gs;     // [384]
  const void* experts;      // from inkling2_experts_prepare, all 384
  void* route;              // ink::RouteTable, or null; a row's picks stand in the order of their numbers
};

// The attention's half of a LOCAL layer: it takes the output of the experts of the layer before. Or, at the head of a launch, the end of a GLOBAL one's (`made`).
struct InkAttentionHalf {
  struct InkHalf settle;
  const void* wide;         // the wide matrix in the writing order (inkling2_dense_prepare, rows 3276, 256, 256): codes, and behind them, if a weight has 9 or 8 bits, a factor byte for
                            // every 32 neighbours
  const float* wide_scale;  // the rows' factors
  const void* output;       // the out matrix, the same way (rows 4608, 0, 0; 1,536 inputs)
  const float* output_scale;
  const void* near_table;   // from inkling2_attend_prepare
  void* kv;                 // slot 0: FP16 [K, V][2 key heads][1088][128]
  void* kv_history;         // slot 0: FP16 [32][512]
  int64_t kv_step;          // bytes from one slot's to the next one's
  int64_t kv_history_step;
  void* wide_copy;          // FP16 [8][3872], and
  void* gated_copy;         // FP16 [8][1536]: copies for whoever wants to look at them, or null
  int32_t wide_bits;        // of a weight: 11, 9 or 8. From here on new fields, so that a program from before them still fits
  int32_t output_bits;
  // A launch may begin with a half that ends nothing. Then of `settle` only the round, the card and its part, the others' mail, the room, the status word and its limit count.
  const void* input;        // null, or FP16 [8][4608]: the half's input, made before (the first layer of a stage)
  const void* made;         // null, or FP16 [8][1536]: what the attention gives, times the gate, made by a launch of its own. The half multiplies it with the out matrix and does nothing else
                            // (the end of a GLOBAL layer's attention): of the rest only output, output_scale and output_bits count
  void* laid;               // null, or FP16 [8][3872], columns as ink::AtQ .. ink::AtVDyn have them: what the wide matrix of a GLOBAL layer (rows 3276, 264, 264) gives, for the launch of its own
                            // that makes the attention. The half ends the experts' half before with three asks and then does nothing else: of the rest only wide, wide_scale and wide_bits
                            // count. No set and no keep, one next ask; nothing may stand behind it in a launch
};

// A list whose round turns out to be dead while it runs, because the round before had fed a wrong guess, ends in front of its next half and not behind its last one: `live` becomes 0, so the launches
// behind it return at once. Card 0 of the board reads the host's word once a half and tells all four, so they stop in front of the same half. Handed over between open and close, the same way for every
// list of a stage's round and on all four cards, or on none.
struct InkEnds {
  const uint32_t* alive;    // on card 0: [slots], pinned memory in which the host writes the chain that lives in each slot as soon as it knows (InkTake.alive). A round of an older chain is dead. Else null
  uint32_t* told[4];        // [64] words each, one for every half of a stage's round: [0] this card's own; behind it, on card 0, the other three cards', else null. All bytes 0xff at the start and
                            // whenever the rounds' numbers begin anew
  int32_t first;            // how many halves of the stage's round stand in its lists before this one
};

#ifdef __cplusplus
extern "C" {
#endif
int64_t inkling2_stage_room_bytes(void);
int inkling2_stage_start(void* room, struct CUstream_st* stream);
// Between open and close the halves handed over for a queue are kept, at most thirteen, an attention's half and an experts' half in turn, all of one card, round and room; close launches
// them as one. The four cards of a board must be handed the same halves: they wait for each other inside the launch.
int inkling2_stage_open(struct CUstream_st* stream);
int inkling2_stage_ends(const struct InkEnds* ends, struct CUstream_st* stream);
int inkling2_stage_close(struct CUstream_st* stream);
int inkling2_experts_half(const struct InkExpertsHalf* half, struct CUstream_st* stream);
int inkling2_attention_half(const struct InkAttentionHalf* half, struct CUstream_st* stream);
#ifdef __cplusplus
}
#endif
