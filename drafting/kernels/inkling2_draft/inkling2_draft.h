// SPDX-License-Identifier: Apache-2.0
// The end of stage C: the verdict on a round, and the drafter's next guesses. engine/FRAME.md says what a chain, a verdict and a block are; README.md what was
// tried and measured. Plain C types only: the engine and the tests fill these structs through ctypes. Every function returns the CUDA error code (0: fine).
//
// All of this memory lies on each of the four cards of the stage, and what the cards decide is the same on all four: they decide from the same gathered words.
// A `status` word is written only by a launch that waited in vain, and only while it is 0: the first cause stays.
#pragma once
#include <stdint.h>

// What stage C knows of a slot; an array, one a slot, all zero at the start of the engine. `chain` stands first for whoever only asks whether a round is still wanted.
struct InkNow {
  uint32_t chain;    // the chain that lives in the slot
  int32_t pos;       // the place of its certain token,
  int32_t certain;   // and that token
  int32_t count;     // guesses of the newest block made for this chain: 0 while the drafter is at work, then 7
  int32_t guess[8];  // for the places base + 1, base + 2, ...
  float temperature, top_p, min_p;  // ink::Ways: how the turn that is being written chooses its tokens
  int32_t top_k;
  uint64_t seed;
  int32_t base;      // the place where that block stands: `pos`, or further on when the chain has got another one while it lives (ink::Wish)
  int32_t pad;
};

// What the drafter has to do in this round; one a card, written by the verdict. Both parts are an ink::Round, so that the multiplies and sums obey `live` (0 or 8).
struct InkRound {
  uint32_t step;
  int32_t slot, pos, live, token[8], chain, first, after, hosted;
};
struct InkDraft {
  struct InkRound enter;  // the layers' first multiply: rows of the store go into the drafter's memory, with a block or without one
  struct InkRound block;  // a block is made: chain, pos and token[0] are those of the certain token. token[1] to token[first]: of a further block of a chain that lives, the guesses under way behind it
  int32_t from, count;    // the rows 0 .. count - 1 of the store stand at the places from, from + 1, ...
  int32_t last;           // the row of the store that holds place block.pos - 1
  int32_t pad;
};

// The store: FP16 [6 mixes][8 rows][4608] a slot. A row that stood, as the drafter's layers 0 to 4 and its Markov head (5) will want it:
// norm(sum_j shares[i][j] feature_j) * norm_i. Place p of a chain has row p % 8, so A ROUND NEVER CROSSES A MULTIPLE OF 8 PLACES OF ITS CHAIN. A chain's rows stay
// here until it ends or has filled all eight; only then they enter the drafter's keys and values. After a prompt nothing waits here, those rows entered while it was
// read; whoever reads the last chunk leaves the Markov head's mix of the prompt's last row in [5][7].
enum { InkMixes = 6, InkStoreRows = 8 };

struct InkVerdict {
  const void* round;       // ink::Round, or at a prompt's end the chunk's head. live = 0: a verdict with rows = 0 and nothing else
  const void* how;         // null in a round of writing. At a prompt's end the chunk's ink::Ways: row 0 of the logits belongs to the chunk's last row, chain head.chain + 1
                           // begins and keeps these settings. A chunk with head.after other than EndsHere is not the last one: nothing happens
  struct InkNow* now;      // [slots]
  int32_t slots;
  int32_t card;            // 0 to 3: this card has the tokens from 50256 * card on
  const float* logits;     // [8][50272]: x times the head, before the softcap
  const void* feature;     // FP16 [8 features][8 rows][4608]; not read at a prompt's end
  const float* shares;     // [6][8]
  const float* norm[6];    // [4608]: context_norm of layers 0 to 4, markov_norm
  void* store;             // of slot 0; slot s lies s * store_bytes further on
  int64_t store_bytes;
  struct InkDraft* draft;
  void* answers;           // pinned: ink::Verdict [ring], taken by step % ring; null on cards 1 to 3
  int32_t ring;
  int32_t pad;
  void* box[4];            // card c's box, inkling2_box_bytes(); all bytes 0 at the start and after a failure, on all four cards
  void* room;              // inkling2_verdict_room_bytes(); the same rule
  uint32_t* status;        // written only by a launch that waited in vain: 0xD7A00000 | the cards that were missing, 0xD7A20000: a block of its own; or by one whose
                           // row has no token, because its numbers are none: 0xD7A10000 | 256 << row | 1 << kept feature that holds such numbers too (shape.py, FEATURE_LAYERS: it began before that layer)
  int64_t limit;           // clock ticks a wait may last
  const void* ranked;      // the room of inkling2_rank (../inkling2_rank), when that launch stands before this one: it holds each row's best token of this card for a slot without
                           // filters, and `logits` has every token's exact score for a slot with them. Null: `logits` always has all scores
  const void* wish;        // pinned: ink::Wish, one a slot, read on card 0 alone; null on cards 1 to 3, and where no chain is to get a further block
};

// -- the drafter: its five layers in one launch, then the head and rnn_given (the dense kernel's multiplies, which obey &draft->block), then the seven steps.

// The five layers, layers.cu: from the rows of the store and the certain token to the block's rows behind the last norm. Everything is cut into 72 shares.
// A product W in 4 bits, few.py says how it lies. Rows of W by share: wide 32 of 2,048 (shares 0 to 63; q 1536, k 256, v 256) and context 64 of 512 (shares 64 to 71; k, v); out 64 of 4,608;
// gate_up 64 of gate and the same 64 of up; down 64 of 4,608. The norms before wide, context and gate_up carry the sizes of the channels, also context_norm, which the verdict multiplies in.
enum { InkDraftShares = 72, InkDraftK = 1536, InkDraftV = 1792, InkDraftContextK = 2048, InkDraftContextV = 2304, InkDraftWide = 2560 };  // columns of the two first products together
struct InkDraftProduct {
  const void* code;    // [shares][turns][24 warps][32 lanes][16 bytes]
  const void* factor;  // [shares][turns / 4, rounded up][24 warps][32 lanes], a byte for each of four turns
  const float* scale;  // [shares][rows of the share]
};
struct InkDraftLayer {
  struct InkDraftProduct product[4];  // wide, out, gate_up, down
  struct InkDraftProduct context;     // k_proj_ctx and v_proj_ctx
  const float* mlp_norm;              // [4608]
  const float* next_norm;             // [4608]: attn_norm of the next layer, of the last one the drafter's last norm
  const float* q_norm;                // [128]
  const float* k_norm;                // [128]: for the block's keys
  const float* context_norm;          // [128]: for the keys of the rows that wait
  void* kv;                           // of slot 0; the rows that wait are written into it. FP16 [K, V][2 heads][1088][128]; layer 2: in 8 bits, [K, V][2 heads][places / 8][1152] (inkling2_kv8.h)
  int64_t slot_bytes;
  int32_t places;                     // 1088: a ring; a multiple of 64: the whole text (layer 2)
  int32_t sight;                      // how many places before the block's first it sees: 1024 with a ring; more than there are: all
  float down;                         // layer 2: taken off every score, an exponent of two, so that no sum of weights leaves FP32
  int32_t pad;
};
struct InkDraftLayers {
  const struct InkDraft* draft;
  const void* embed[4];     // FP16 [201024][1152]: quarter c of the columns of the normalized embedding, in card memory or pinned
  const float* mask;        // [4608]: mask_embed
  const float* first_norm;  // [4608]: attn_norm of layer 0
  const float* rate;        // [64]: 1 / 1e6^(2 i / 128), FP32
  const void* store;        // as in InkVerdict
  int64_t store_bytes;
  struct InkDraftLayer layer[5];
  void* x;                  // FP16 [8][4608]: the block's rows behind the last norm, the head's input
  void* rnn;                // FP16 [8][4608]; row 0: the Markov head's mix of the row before the certain token
  void* room[4];            // the four cards' rooms, inkling2_draft_layers_room_bytes() each, all bytes 0 at the start and after a failure
  int32_t card;
  int32_t played;           // 1: one device plays all four cards, whose launches wait for each other and must find room side by side
  uint32_t* status;         // 0xD7E00000 | block << 12 | step << 4 | enum Word of layers.cu: a wait in vain; every block's stands in its card's room
  int64_t limit;            // clock ticks for all waits of the launch together
};

// The last multiply writes FP32 [8][InkDraftGiven]: the head's 50272 columns, then the two parts of the recurrent step's 768 numbers that do not change from step to step:
// rnn_given's first 4608 columns times the hidden rows, its last 4608 times `rnn` (row 0).
enum { InkDraftGiven = 51808 };

struct InkDraftSteps {
  const struct InkDraft* draft;
  struct InkNow* now;      // the guesses go into the slot's record, on every card
  const float* given;      // from that multiply
  const float* bias;       // [768]: rnn_bias
  const void* step;        // FP16 [768][512]: rnn_step
  const void* w1;          // FP16 [201024][256]
  const void* fold;        // [66][8][3][16][32 lanes][16 bytes]: the 256 numbers of token ((part * 8 + warp) * 3 + batch) * 32 + lane in whole numbers of 8 bits, 128 for zero;
                           // of every four the second and the third have changed places (kept.py)
  const float* fold_scale; // [50256]: what one of them is worth in the token's row
  const float* fold_bias;  // [50256]
  void* blocks;            // pinned: ink::Block, one a slot; null on cards 1 to 3
  int32_t card;
  int32_t played;          // 1: one device plays all four cards, whose launches wait for each other and must find room side by side
  void* box[4];            // the same boxes as the verdict's
  void* room;              // inkling2_draft_steps_room_bytes(), all bytes 0 at the start and after a failure
  uint32_t* status;        // 0xD7D00000 | the cards that were missing, 0xD7D10000: no token at all (NaN), 0xD7D20000: a block of its own was missing
  int64_t limit;
};

#ifdef __cplusplus
extern "C" {
#endif
int64_t inkling2_box_bytes(void);
int64_t inkling2_verdict_room_bytes(void);
int64_t inkling2_draft_layers_room_bytes(void);
int64_t inkling2_draft_steps_room_bytes(void);
int inkling2_draft_kv_bits(void);  // of the keys and values of the layer that sees the whole text: 8
#ifdef __cplusplus
}
#endif
