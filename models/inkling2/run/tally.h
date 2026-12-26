// SPDX-License-Identifier: Apache-2.0
// What has become of the guesses, as counts and never as tokens. How far each source is believed (guesses.h) is read from them.
//
// A verdict tells the right token of a place. There each source is judged by itself, whether its guess was sent or not (guesses.h, Sources::judge): if it had a word for the place, and had been right at every
// place of the chain before it. Behind its first mistake a source speaks about another text.
//
// Beside them the rounds: how many rows each had and how many right words came of them. From these a reader has the rounds a second, the words a round and the rounds for nothing.
#pragma once
#include <atomic>
#include <cstdint>

#include "copy.h"
#include "inkling2_abi.h"
#include "rows.h"

namespace ink::run {
enum class Text : int32_t { Frame, Thinking, Tool, Said };  // what is being written. Frame: names and marks, whatever stands in no message's content
constexpr int Texts = 4, Openers = 8, Matches = Copied::Far - Copied::Gram + 1;
static_assert(Copied::Far == Longest);

struct Opener {  // behind this token stands such a text
  Token token;   // -1: no such token
  Text text;
};
inline Text behind(Text now, Token t, const Opener (&openers)[Openers]) {
  for (const Opener& o : openers)
    if (o.token == t) return o.text;
  return now;
}

struct Count {  // written by the thread that decides, read by any
  std::atomic<int64_t> n{0};
  void more() { n.store(n.load(std::memory_order_relaxed) + 1, std::memory_order_relaxed); }
};
struct Tally {
  Count drafter[Texts][Guesses][Boxes][3][2];  // [text][place behind the certain token, from 1][how sure it was][what the copy said][fell, stood]
  Count copy[Texts][Matches][3][2];            // [text][tokens before the place that agree, from Copied::Gram][what the drafter said][fell, stood]
  Count unseen;                                // places within a block's reach that were judged before the block had come
  Count rounds[Rows][Rows + 1];                // [rows, from 1][right words; 0: its chain had ended before]
};
// All counts one behind the other, as they stand in the struct.
inline void copy_out(const Tally& t, int64_t* out) {
  static_assert(sizeof(Count) == sizeof(int64_t));
  const auto* c = reinterpret_cast<const Count*>(&t);
  for (size_t i = 0; i < sizeof t / sizeof *c; ++i) out[i] = c[i].n.load(std::memory_order_relaxed);
}

}  // namespace ink::run
