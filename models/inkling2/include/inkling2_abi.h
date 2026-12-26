// SPDX-License-Identifier: Apache-2.0
// What the kernels of Inkling 2 Small share. The words are explained in models/inkling2/DESIGN.md; the numbers are those of shape.py
// (tests/test_shape.py compares them). Plain C types only: the engine fills these structs through ctypes.
#pragma once
#include <stdint.h>

namespace ink {
constexpr int Hidden = 4608, Heads = 48, KeyHeads = 8, Head = 128, Rel = 16, Reach = 1024, Taps = 4;
constexpr int Experts = 384, Picks = 8, Inner = 2304, Vocab = 201024, Tokens = 200058;
constexpr int Cards = 4, Rows = 8, Ring = 1088, History = 32, MaxBlocks = 8, Features = 8;
constexpr int HeadsCard = Heads / Cards, KeyHeadsCard = KeyHeads / Cards, InnerCard = Inner / Cards, HeadRows = Vocab / Cards;
constexpr int WideLocal = 3788, WideGlobal = 3804, Routes = Rows * Picks;
// Where the wide multiply puts its results (a row has WideOut halves, zero between the groups), in local and global layers alike.
constexpr int WideOut = 3872, AtQ = 0, AtGate = 1536, AtR = 3072, AtSink = 3264, AtK = 3296, AtKDyn = 3552, AtV = 3584, AtVDyn = 3840;
constexpr int HeadOut = 50272;
constexpr unsigned Empty = 0x7f7f7f7fu;  // two halves that stand for "nothing here yet"; a sender turns 0x7f7f into 0x7e00
constexpr int AfterAttention = 0, AfterExperts = 1;  // the epochs of the mailbox

// One round of writing, on every card. Row i is position pos + i; rows from `live` on are never used. A conversation's rounds form chains (engine/FRAME.md):
// place 0 of a chain is a certain token, the places after it are guesses; `first` is the place of row 0. `after` is the guess that follows the last live row:
// a token, or EndsHere: the chain ends with this round, or YourOwn: the guess for that place of the newest block stage C has made for this chain (the host had not
// heard of it when the round left); if that block has none there, as EndsHere. Bit r of `hosted`: the guess row r is asked about (token[r + 1], or `after`) is the host's, not the
// block's. In card memory `step` is only a number; in pinned memory it is the flag and is written last. The first round has step 1 (0 means: nothing was written here).
// The few new tokens of a short prompt may come the same way, as one chain that begins with the first of them (run/README.md, "Telling"). Bit GivenFrom + r of `hosted`: the token behind row r is
// given and no guess; it stands, whatever the model would choose there. The chain ends with the prompt's last row, behind which nothing is given: the token chosen there is the answer's first.
constexpr int EndsHere = -1, YourOwn = -2, GivenFrom = 16;
struct alignas(16) Round {
  uint32_t step;
  int32_t slot, pos, live;
  int32_t token[Rows];
  int32_t chain, first, after, hosted;
};

// What stage C says about a round, about every one (pinned memory, a ring by step; card 0 of the stage writes it). `rows` of the live rows were fed right tokens;
// `certain` is the token at pos + rows when the chain has ended there (the next one is chain + 1), -1 when it goes on. `token[r]` is what stands at pos + r + 1
// after this verdict, for r < rows. A round of a dead chain and one with live = 0: rows = 0, certain = -1. `chain`: the one that lives in the slot when the round is
// looked at, so that host and card notice at once if they ever disagree. The last chunk of a prompt is answered the same way in the ring `first` (rows = 1).
struct alignas(16) Verdict {
  uint32_t step;
  int32_t slot, chain, rows;
  int32_t token[Rows];
  int32_t certain, pad[3];
};

// A block of the drafter (pinned memory, one a slot): seven guesses behind the token at `pos`, which is certain. The first block of a chain stands at the chain's certain token. `chain` and `pos` are its
// flag: written last, as one word of 64 bits. sure[i]: the drafter's own probability of token[i].
//
// A chain that lives gets a further block when the host wishes for one: Wish, one word of 64 bits a slot in pinned memory, says "all of this chain's guesses up to place `last` are under way, and they are
// your block's own". Stage C looks at it behind every verdict that lets a chain go on; if `last` is the place of its block's last guess, it makes the next block there, behind the token that has just been
// confirmed. That block goes on from the guesses under way: they are its first tokens (their `sure` is 0, the host has it from the block before), and what follows is new. So a wish is answered by one
// block or, if the chain ends first, by none, and the block before may be written over: only who has read it makes a wish.
constexpr int Guesses = Rows - 1;
struct alignas(16) Block {
  uint32_t chain;
  int32_t pos, slot, count;
  int32_t token[Rows];   // the guesses for pos + 1 .. pos + count
  float sure[Rows];
};
struct alignas(8) Wish {
  uint32_t chain;
  int32_t last;
};

// Every card has one. mail[epoch][s] is written by card s only and emptied by the owner after reading; mail[..][own] stays unused.
struct alignas(16) Mailbox {
  uint16_t mail[2][Cards][Rows][Hidden];
};

// The distinct experts of a round. Group g < groups holds expert[g] and the routes route[first[g]] .. route[first[g + 1] - 1]; a route is
// row * Picks + place, its input row is route / Picks. weight[route] is the route's part of the row's sum (times 8, as DESIGN.md says).
struct alignas(16) RouteTable {
  int32_t groups;
  int32_t pad[3];
  int32_t expert[Routes];
  int32_t first[Routes + 1];
  int32_t route[Routes];
  float weight[Routes];
  int32_t pick[Rows][Picks];  // the chosen experts in the order of their scores, for tests and statistics
};

// How a turn chooses its tokens (talk.py, Sampling). It travels with the chunk, so that all cards of stage C change it at the same place in their queues.
struct alignas(16) Ways {
  float temperature, top_p, min_p;
  int32_t top_k;
  uint64_t seed, pad;
};

// A chunk of reading (pinned memory, a ring of ChunkRing by the chunk's own number head.step, which begins at 1 and which every card counts itself). slot, pos,
// live as for a round. head.chain is the last chain number used in the slot: after the last chunk of a prompt stage C chooses the first token, chain head.chain + 1
// begins with it, and the answer goes to first[head.step % ChunkRing]. head.after: EndsHere on that last chunk, otherwise the next token of the prompt.
constexpr int ChunkRows = 4096, ChunkRing = 8, StepRing = 64;
struct alignas(16) Chunk {
  Round head;
  Ways how;
  int32_t token[ChunkRows];
};
}  // namespace ink
