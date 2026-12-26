/* SPDX-License-Identifier: Apache-2.0 */
/* A stage's edges for a chunk of reading, beside its layers: what a chunk begins with, what crosses to the next board, and what stage C makes of the rows behind the last layer.
 * Everything that changes from chunk to chunk is read from memory, so every launch may stand in a recorded graph. Plain C types: the engine fills the structs through ctypes.
 * `late` is two uint32 of pinned host memory a card, 0 while all is well; a word that is not says who was missing, and the numbers of that chunk count for nothing. */
#pragma once
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* The chunk's record from the host's ring (ink::Chunk [ChunkRing]). A card counts the chunks itself; a record with another number than its count is a fault. */
typedef struct {
  const void* ring;
  uint32_t* count; /* card memory, 0 at the start */
  void* head;      /* ink::Round */
  void* how;       /* ink::Ways, or null: not wanted here */
  int32_t* token;  /* [rows], 0 behind the live ones; or null: not wanted here */
  int32_t rows;    /* of the graph */
  int32_t pad;
  void* late;      /* 0xE0000000 | the number that was found */
} InkReadTake;

/* A conversation that begins with this chunk (head.pos = 0) has nothing behind it: 0 into the rings in which the convolutions of all the stage's layers look for the rows before it. What stands
 * there is another conversation's. Nothing for any other chunk. */
typedef struct {
  const void* head;
  const int64_t* ring; /* card memory [rings][3]: where a ring of conversation 0 lies, its bytes, and the way to the next conversation's: more than its bytes where a store has laid them out */
  int32_t rings, pad;
} InkReadClear;

/* All four cards come together: what a card stored in another one's memory before this launch, that card sees behind it. */
typedef struct {
  const void* head;
  int32_t card, number; /* 0 to 127, growing within a chunk, alike on all cards */
  void* flags[4];       /* card c's page of flags (four.cuh), inkling2_read_edge_flags_bytes(), zeroed once */
  void* late;           /* 0xE1000000 | the cards that did not come */
  int64_t limit;        /* clock ticks a wait may last */
} InkReadMeet;

/* The drafter's inputs: norm(sum_j share[8 i + j] feature_j) * norm[i] of this card's rows, for i < mixes, into all four cards. */
typedef struct {
  const void* head;
  int32_t card, rows; /* of the graph: this card has rows / 4 of them */
  int32_t mixes, pad;
  const void* feature[8]; /* FP16 [rows / 4][4608] */
  const float* share;     /* [mixes][8] */
  const float* norm[3];   /* [4608] */
  void* x[4];             /* FP16 [mixes][rows][4608] of card c */
} InkReadMix;

/* The last live row, from the card that has it to all four: the head's input, and the Markov head's mix. Nothing if the prompt goes on behind this chunk. */
typedef struct {
  const void* head;
  int32_t card, rows;
  const void* feature[8]; /* the last one is the head's input itself */
  const float* share;     /* [8] */
  const float* norm;      /* [4608] */
  void* x[4];             /* FP16 [4608] of card c */
  void* store[4];         /* FP16 [4608] of card c, of conversation 0 */
  int64_t store_bytes;    /* to the next conversation's */
} InkReadLast;

int64_t inkling2_read_edge_flags_bytes(void);
/* Every kernel into the current card's memory: one that is loaded at its first launch, while another card waits for this one, stops both. */
int inkling2_read_edge_load(void);
int inkling2_read_take(const InkReadTake* args, void* stream);
int inkling2_read_clear(const InkReadClear* args, void* stream);
int inkling2_read_meet(const InkReadMeet* args, void* stream);
int inkling2_read_mix(const InkReadMix* args, void* stream);
int inkling2_read_last(const InkReadLast* args, void* stream);

/* Copies between a card and a ring of places in pinned host memory, for the copies' queue. No kernel; `inkling2_read_copy` has the form in which the runner starts a piece. */
typedef struct {
  char* host; /* in place 0 of the ring */
  char* card;
  int64_t bytes;
} InkReadPart;

typedef struct {
  uint32_t* count; /* host memory, 0 at the start: chunks this card has begun to copy in this direction, one number for all sizes of chunk */
  int32_t begins;  /* 1: the first copy of a chunk */
  int32_t out;     /* 1: from the card to the host */
  int32_t places, parts;
  int64_t place_bytes;
  InkReadPart part[12];
} InkReadCopy;

int inkling2_read_copy(void* copy, void* stream);

#ifdef __cplusplus
}
#endif
