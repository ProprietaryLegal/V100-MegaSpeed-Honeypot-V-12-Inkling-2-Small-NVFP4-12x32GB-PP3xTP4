/* SPDX-License-Identifier: Apache-2.0 */
/* A chunk's state from one card to its partner on the next board, by the cards' copy engines, beside whatever the two cards compute. Plain C, no kernel.
 *
 * The state of a chunk is a fixed number of messages (a completed block, the running sum, the feature sum, ...), and each leaves the moment it is whole: completed
 * blocks never change, so only the partial sum is left for the end of the stage. The messages land in the receiving card's landing set, which the first launch of
 * its next chunk empties. Two roads:
 *
 *   direct    both cards hang under one PCIe switch (X and Y on the test machine). The sender's copy engine writes into the landing set, and the message's number follows the
 *             bytes by the same way into the same card, so that it cannot overtake them.
 *   by host   everywhere else: copies straight between cards on different root ports have lost words on the test machine. The sender's engine fills a ring of pinned host
 *             memory in pieces, the receiver's empties it piece by piece behind it.
 *
 * Every function below only enqueues and returns at once. All order is made of words in memory that streams wait for ("at least n") and write, so the calls for the
 * two cards may come in any order. A stream that waits has no clock of its own: whoever watches the engine calls `abort` when a card has stopped, and every wait ends.
 *
 * The words and the two roads follow links/v41_bulk.py (this repository). */
#pragma once
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct inkling2_read_hop inkling2_read_hop; /* one pair of cards */

enum { INKLING2_READ_HOP_PAGE = 4096 };

typedef struct {
  int32_t from, to;     /* CUDA devices */
  int32_t direct;       /* 1: under one switch */
  int32_t messages;     /* of a chunk, always the same number; one may be empty */
  void* landing;        /* the receiving card's landing set */
  int64_t landing_bytes;
  void* ring;           /* pinned host memory for the road by the host, a multiple of `piece`; null on the direct road */
  int64_t ring_bytes;
  int64_t piece;        /* the largest copy at a time, a multiple of 4096 */
  void* words;          /* one page of pinned host memory, zeroed */
  void* card_words;     /* one page of the receiving card's memory, zeroed; direct road only */
} inkling2_read_hop_plan;

/* All functions return a CUDA error code. */
int inkling2_read_hop_open(const inkling2_read_hop_plan* plan, inkling2_read_hop** out);

/* The next message of the chunk that is being sent: `count` bytes at `source` on the sending card, as they are once `behind` has done what it has been given so far, go to
 * byte `place` of the landing set. The bytes must stay as they are until `left` has been waited for. After `messages` calls the next chunk begins. */
int inkling2_read_hop_send(inkling2_read_hop* hop, const void* source, int64_t place, int64_t count, void* behind);

/* `stream` (of the sending card) goes on once everything sent so far has left the card's buffers. */
int inkling2_read_hop_left(inkling2_read_hop* hop, void* stream);

/* `stream` (of the receiving card) goes on once all messages of chunk number `chunk` (0, 1, 2, ...) lie in the landing set. */
int inkling2_read_hop_landed(inkling2_read_hop* hop, int64_t chunk, void* stream);

/* The landing set of `chunk` may be written over once `behind` (of the receiving card) has done what it has been given so far. */
int inkling2_read_hop_emptied(inkling2_read_hop* hop, int64_t chunk, void* behind);

/* Lets every wait end that is waiting now; what arrives after it is worthless. Call it until the streams are idle: a write that was still on its way may put a smaller
 * number back. */
int inkling2_read_hop_abort(inkling2_read_hop* hop);

int inkling2_read_hop_close(inkling2_read_hop* hop);

#ifdef __cplusplus
}
#endif
