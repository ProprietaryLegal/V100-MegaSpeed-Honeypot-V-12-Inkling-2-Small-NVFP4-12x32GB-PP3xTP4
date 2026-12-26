// SPDX-License-Identifier: Apache-2.0
// A model small enough to be worked out again by another program (tests/test_run.py does), whose every word hangs on every token before it and on every row having gone through
// all three stages in the right order: a wrong token, a lost row, a row too many or a history written over changes all that follows.
//
//   mix(a, b)       x = a ^ (b * 0x9E3779B1);  x ^= x >> 15;  x *= 0x85EBCA77;  x ^= x >> 13                                        (32 bits, unsigned)
//   state[s][p]   = mix(mix(state[s][p - 1], state[s][p - 3] + 1), x),  x = token + 1 on stage A, state[s - 1][p] on B and C;  0 for places before 0
//   word at p + 1 = the token at place p + 1 - Far, if p + 1 >= Far and mix(seed, (p + 1) / 40 + 7) % 4 == 0  (it quotes itself);  otherwise mix(state[C][p], seed) % Words
//
// A stage keeps its states in a ring of 32 places, as the real one keeps its histories. The drafter goes on by the same rule from the row before the certain token and is made
// wrong on purpose, as often as it says itself: guess i after the certain token at place a is right if mix(seed ^ 0x5BD1E995, 8 a + i) % 1024 < 1024 sure, otherwise one too high.
// A further block (inkling2_abi.h, Wish) has the guesses under way as its first ones, sure 0, and goes on from them.
#pragma once
#include <cstdint>

#include "inkling2_abi.h"

#ifdef __CUDACC__
#define TOY __host__ __device__ __forceinline__
#else
#define TOY inline
#endif

namespace ink::toy {
constexpr int Stages = 3, Ring = History, Words = 500, Far = 150, Stretch = 40;

TOY uint32_t mix(uint32_t a, uint32_t b) {
  uint32_t x = a ^ (b * 0x9E3779B1u);
  x ^= x >> 15;
  x *= 0x85EBCA77u;
  return x ^ (x >> 13);
}
// One row through one stage. `ring`: its states of this seat, [32].
TOY uint32_t row(uint32_t* ring, int32_t place, uint32_t x) {
  const uint32_t one = place >= 1 ? ring[(place - 1) % Ring] : 0, three = place >= 3 ? ring[(place - 3) % Ring] : 0;
  return ring[place % Ring] = mix(mix(one, three + 1), x);
}
// The word behind place p. `text`: the tokens of the seat by place.
TOY int32_t word(uint32_t seed, int32_t p, uint32_t state, const int32_t* text) {
  if (p + 1 >= Far && mix(seed, (p + 1) / Stretch + 7) % 4 == 0) return text[p + 1 - Far];
  return int32_t(mix(state, seed) % Words);
}
TOY float sure(uint32_t seed, int32_t anchor, int32_t i) {
  constexpr float often[8] = {0.35f, 0.5f, 0.65f, 0.75f, 0.85f, 0.9f, 0.95f, 0.99f};
  return often[mix(seed + 77, 8u * uint32_t(anchor) + i) % 8];
}
TOY bool right(uint32_t seed, int32_t anchor, int32_t i, float sure) { return float(mix(seed ^ 0x5BD1E995u, 8u * uint32_t(anchor) + i) % 1024) < 1024 * sure; }

// What stage C knows of a seat beside its states: the chain that lives there, how the turn chooses, the text, the states of the stages before.
struct Now {
  uint32_t chain, seed;
  int32_t block_for;       // the certain token's place of the block below; -1: none
  int32_t block[Guesses];
  uint32_t ring[Stages][Ring];
};

// How many guesses of the seat's block lie behind place `next`, if the host has wished for a further block there; -1: it has not.
TOY int32_t goes_on(const Now& now, const Wish& wish, int32_t next) {
  const int32_t last = now.block_for + Guesses;
  return now.block_for >= 0 && wish.chain == now.chain && wish.last == last && next <= last ? last - next : -1;
}
// The seven guesses behind the certain token at place `anchor`, the first `known` of them those of the block before. Leaves the seat's rings as they are. often[0] < 0: as described above; otherwise guess i
// is right as often as often[i] says, a little more or less from block to block, and the block says how often.
TOY void draft(const Now& now, int32_t* text, int32_t anchor, int32_t known, const float* often, Block* out) {
  uint32_t ring[Stages][Ring];
  for (int s = 0; s < Stages; ++s)
    for (int i = 0; i < Ring; ++i) ring[s][i] = now.ring[s][i];
  int32_t token = text[anchor];
  out->pos = anchor, out->count = Guesses;
  for (int i = 0; i < Guesses; ++i) {
    text[anchor + i] = token;  // places behind the certain token belong to nobody yet: rows that come write them again
    uint32_t x = uint32_t(token) + 1;
    for (int s = 0; s < Stages; ++s) x = row(ring[s], anchor + i, x);
    float q = sure(now.seed, anchor, i);
    if (often[0] >= 0) {
      const float bend = float(int32_t(mix(now.seed + 5, 8u * uint32_t(anchor) + i) % 401) - 200) / 1000;
      q = often[i] + bend * 4 * often[i] * (1 - often[i]);
      q = q < 0 ? 0 : q > 1 ? 1 : q;
    }
    token = word(now.seed, anchor + i, x, text);
    if (!right(now.seed, anchor, i, q)) token = (token + 1) % Words;
    if (i < known) token = now.block[anchor + i - now.block_for], q = 0;
    out->token[i] = token, out->sure[i] = q;
  }
}
}  // namespace ink::toy
