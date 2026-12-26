// SPDX-License-Identifier: Apache-2.0
// The head in two steps: a small copy of it, two bits a weight, ranks all tokens of the card; the few that stand near the card's own leader, noise and all, get their exact
// scores, and only exact scores decide. README.md: why no winner is lost, and what was measured. Plain C types only: the engine and the tests fill the struct through ctypes.
//
// The verdict's choice (verdict.cu) needs of each card one entry a row; the drafter's steps (steps.cu) need every token's score, those of the leaders exactly.
#pragma once
#include <stdint.h>

// The small copy: 80 blocks of 20 tiles of 32 tokens; tile n of block b holds the tokens 32 (b + 80 n) + 0 .. 31 of this card, so that the frequent tokens, which are neighbours,
// lie in many blocks. A block's bytes are one stretch, read from the beginning to the end: [10 turns of two tiles][18 warps][8 loads][32 lanes][16 bytes], the loads of a warp: four of the
// first tile's codes, four of the second's. A word has the codes of 16 neighbouring inputs of a token: inputs 2 j and 2 j + 1 at its bits 2 j and 16 + 2 j. A code c stands for c - 1.5 steps.
enum { InkRankBlocks = 80, InkRankTiles = 20, InkRankTile = 32, InkRankWarps = 18 };
// The exact head: [token][18 warps][2 halves][4 units][11 words]: 11 bits a weight as decode/kernels/inkling2_dense holds them, but token by token.

enum InkRankFor { InkRankVerdict = 0, InkRankGuesses = 1, InkRankAll = 2 };

struct InkRank {
  const void* round;  // ink::Round, card memory. Verdict and All: rows 0 .. live - 1 are ranked, row r chooses the token of place pos + r + 1. Guesses (&draft->block): rows 1 .. 7,
                      // row r guesses for place pos + r. live = 0: nothing
  const void* how;    // as in InkVerdict: null in a round of writing. At a prompt's end the chunk's ink::Ways: row 0 only, and only if head.after is EndsHere
  const void* now;    // InkNow [slots]: the slot's temperature, filters and seed
  int32_t slots;
  int32_t card;       // 0 to 3: this card has the tokens from 50256 * card on
  int32_t what;       // InkRankFor. All: exact scores of every token, for filters, log-probabilities and tests; Verdict does the same by itself for a slot with filters
  int32_t ld;         // of `scores`, a multiple of 32
  const void* x;      // FP16 [8][4608]
  const void* size;   // FP16 [4608]: what x is multiplied with before it meets the small copy: the size of the input's weights, and a power of four by its place in a word (small.py, `powers`)
  const void* small;  // inkling2_rank_small_bytes()
  const float* mend;  // [50272][2]: a token's step (times 2^16) and its mean error, for the small copy. A mean error that is not a number: this token always gets its exact score
  const void* exact;  // inkling2_rank_exact_bytes()
  const float* scale;   // [50272]: of the exact weights
  const float* bias;    // Guesses: [50256], added to a token's score wherever leaders are looked for (rnn_fold_bias); not read otherwise
  float* scores;      // [8][ld], raw scores before the softcap. Guesses: every token's, the leaders' exact. Verdict with filters, and All: every token's, exact. Verdict: not written
  float margin;       // how far below the leader a token's rough score may stand, in the scores before the temperature
  int32_t pad;
  void* room;         // inkling2_rank_room_bytes(), all bytes 0 at the start and after a failure. Its first 128 bytes, after a Verdict without filters: a row's best token of this
                      // card, [8]{score, token, value, value}, as verdict.cu takes them
};

#ifdef __cplusplus
extern "C" {
#endif
int64_t inkling2_rank_small_bytes(void);
int64_t inkling2_rank_exact_bytes(void);
int64_t inkling2_rank_room_bytes(void);
// int inkling2_rank(const struct InkRank*, cudaStream_t);
#ifdef __cplusplus
}
#endif
