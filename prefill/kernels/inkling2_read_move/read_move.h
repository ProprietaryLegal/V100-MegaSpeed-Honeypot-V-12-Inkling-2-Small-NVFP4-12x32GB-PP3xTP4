/* SPDX-License-Identifier: Apache-2.0 */
/* From one half of a layer to the next for a chunk of reading: steps P5, P6 and P7 of models/inkling2/DESIGN.md, one launch a card. Plain C. */
#pragma once
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* N rows a chunk, OWN = N / 4 of them this card's: rows self * OWN and up. H = 4608. A row of FP16 numbers starts on 16 bytes, everywhere.
 *
 * The mix. A query's products with the completed blocks do not hang on the half that is running. They are made one to three launches ahead, while the blocks are
 * read anyway, and lie in `ahead`: a row there says how much each completed block weighs among the completed ones, and what the running sum's own product is
 * measured against. schedule.py says which launch makes which: a launch has room for three queries, its own and later ones. */

enum { INKLING2_FROM_PARTS = 0, INKLING2_FROM_LANDING = 1, INKLING2_FROM_TOKENS = 2 };
enum { INKLING2_AHEAD_PLACES = 6, INKLING2_AHEAD_ROW = 48 /* bytes */ };

typedef struct {
  const void* head;       /* card memory, int32 {step, slot, pos, live}: rows from `live` on are padding. step grows with every chunk, alike on all cards */
  int32_t rows;           /* N: a multiple of 64, at most 4096 */
  int32_t self;           /* this card's number in its board */
  int32_t number;         /* of this launch in the chunk, 0 to 127, growing, alike on all cards */
  int32_t from;           /* where the partial sum comes from: the four parts of a half's output; the landing set (a later stage's start); the tokens (layer 0) */
  int32_t set;            /* from parts: 1: partial = the convolution's result; 0: partial += it */
  int32_t done;           /* completed blocks that enter the mix, 0 to 8 */
  int32_t queries;        /* 1 or 3; 0: no x (a stage's end) */
  int32_t next;           /* 0 to 2: later queries whose products with the completed blocks are made here */
  int32_t place[3];       /* where in `ahead` this launch's queries lie */
  int32_t next_place[2];  /* and where the later ones go */
  int32_t everywhere;     /* 1: x goes to all four cards; 0: only into x[self], FP16 [queries][OWN][H] (the model's end) */
  int32_t alone;          /* 1: the four cards' launches run one after another on one device: raise flags, wait for none */
  int32_t grid;           /* blocks; 0: as many as pay on a V100 */
  int32_t tap_first;      /* 1: the first feature of this chunk on this stage: feature_sum = tap * partial; 0: += */
  float tap;              /* this feature's weight in the drafter's sum */

  const void* part[4];    /* FP16 [OWN][H]: card c's part of THIS card's rows, wherever it lies */
  const void* edge[4];    /* FP16 [3][H]: card c's part of the three rows before them; unused by card 0, which takes them from its history */
  const void* weights;    /* from inkling2_read_move_prepare */
  void* partial;          /* FP32 [OWN][H] */
  void* blocks;           /* FP16 [8][OWN][H], completed blocks, divided by their RMS */
  void* block;            /* FP16 [OWN][H] or null: where the partial sum goes as a completed block */
  void* ahead;            /* [6 places][OWN] rows of 48 bytes */
  void* feature;          /* FP16 [OWN][H] or null: the partial sum as it is now */
  void* feature_sum;      /* FP32 [OWN][H] or null: takes tap * partial */
  void* history[4];       /* FP16 [32][H]: card c's ring for this convolution, of conversation 0; the last 32 live rows of the chunk are written into all four */
  void* x[4];             /* FP16 [queries][N][H]: card c's input of the next multiply */
  void* hold;             /* FP16 [3][H], card 0's own */
  void* flags[4];         /* card c's page of flags (four.cuh), inkling2_read_move_flags_bytes(), zeroed once */
  void* late;             /* pinned host memory, uint32 {who, call}, zero while all is well */
  int64_t limit;          /* clock ticks a wait may last */

  const void* landed_partial; /* from the landing set: FP16 [OWN][H] */
  const void* landed_blocks;  /* FP16 [8][OWN][H]; moved into `blocks` */
  const void* landed_sum;     /* FP16 [OWN][H] or null; moved into feature_sum */
  const void* token;          /* from the tokens: int32 [N], every one below 201024 */
  const void* table[4];       /* FP16 [201024][1152]: card c's columns of the normalized embedding */

  int64_t history_bytes;      /* from one conversation's ring to the next one's; head.slot says whose rows these are */
} inkling2_read_move_args;

int64_t inkling2_read_move_flags_bytes(void);
int64_t inkling2_read_move_ahead_bytes(int rows);
int64_t inkling2_read_move_weights_bytes(int queries, int next);

/* Once on every card, before the first launch: brings every form of the kernel into the current card's memory. A form that is loaded at its first launch may have to
 * wait for the card, and the card for a launch of ours that waits for the very card that is loading. */
int inkling2_read_move_load(void);

/* Once a launch of the model, when the weights are loaded. All in card memory: taps FP32 [4][H] (lag first; null where no sum is made), queries and norms
 * FP32 [n][H] (queries null where no completed block enters the mix), later: `next` later queries, FP32 [H] each. Waits for the stream. */
int inkling2_read_move_prepare(const void* taps, const void* queries, const void* norms, int n, const void* const later[2], int next, void* weights, void* stream);

/* Returns the CUDA error code. Ends when this card's rows are done and all rows of x from the other cards have landed here. */
int inkling2_read_move(const inkling2_read_move_args* args, void* stream);

#ifdef __cplusplus
}
#endif
