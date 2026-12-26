// SPDX-License-Identifier: Apache-2.0
// How many rows go next into stage A, and whose: one pure function, and the table of numbers it decides with. A measurement replaces the numbers; Python fills the table.
#pragma once
#include <algorithm>
#include <cstdint>

#include "inkling2_abi.h"

#ifndef BREAK
#define BREAK 0
#endif

namespace ink::run {
constexpr int Stages = 3, Sizes = 6, Longest = 32, Paces = 4;
constexpr int Points = 12;  // chunk sizes whose times the table knows: each recorded size, and one row more, which already runs in the next one
constexpr int Queues = 3;  // of a card: work, and beside it copies from the board before and copies to the next one

// How rows are sent while so many turns write. Alone, a certain token leaves at once and the guesses follow: the boards would stand idle otherwise. When others can use the
// boards meanwhile, it waits the millisecond until the drafter's guesses are there and leaves with them: a round of one row costs nearly half as much as one of four.
struct Pace {
  int32_t first;  // most rows of a round that begins with a certain token
  int32_t later;  // most rows of a round of guesses only
  int32_t full;   // 1: a round has as many rows as bring the most tokens a millisecond (within `first` and `later`)
  int32_t hold;   // 1: a certain token waits for the drafter's guesses
  int32_t fill;   // 1: guesses of another turn may go ahead while one waits so
  float least;    // a guess is sent ahead only if it is at least this likely to be fed for nothing's sake: the product of all guesses before it that are not judged yet, and itself
  float cut;      // a next guess less sure than this is not named: the chain ends there and the drafter begins again
  float near;     // a round of guesses waits for the next verdict on its chain if that is nearer than so many times what stage A may lose: its time for the round, times the chance that the
                  // chain ends there. A certain token then leaves at once and not behind a round that is worth nothing. 0: no round waits
  int32_t low;    // a chain gets a further block of guesses while it lives: it is wished for with the round that leaves fewer guesses unsent than this. 0: never, and the chain ends with its guesses
  float line[Rows];  // row n goes along only if it is at least so many times as likely to be fed a right token as the round's first row: every row holds up the verdicts of those before it. 0: always
};

// How far the two sources of guesses are believed (guesses.h) before anything has been counted: how often a source's word for a place is right if everything before it was, by what it knows itself and by what the
// other one says about the place. 0: never.
constexpr int Boxes = 17;  // of the drafter's own chance; where they begin: Plan::sure_from
enum class Other : int32_t { Silent, Same, Another };
struct Trust {
  float drafter[Boxes][3];     // [how likely it holds the token itself][Other]
  float copy[Longest + 1][3];  // [tokens before the place that agree][Other]
  float early[Longest + 1];    // the copy's word while the drafter's block has not come,
  float unheard;               // and the drafter's, which a copy has to beat then
  float weight;                // the figures above count like so many cases
};

struct Table {
  float round_ms[Stages][Rows + 1];  // a stage's time for a round of so many live rows
  float draft_ms;                    // from a verdict that ends a chain to the block of the next one
  int32_t near_rows[Points];         // a chunk of so many live rows, growing, 0 behind the last,
  float near_ms[Stages][Points];     // takes a stage so long when nothing stands before it; between two points a straight line, above the last in proportion
  float far_ms[Stages];              // and so much more for a million pairs of a row and a token before it: the layers that see the whole text
  Trust trust;
  Pace pace[Paces];                  // one turn writes, two, three, four or more
};

// A turn that writes, as the choice sees it.
struct Writer {
  int32_t rows = 0;      // that could go now
  bool certain = false;  // the first of them feeds a certain token
  bool given = false;    // they are the next tokens of a prompt: all of them go, or none
  bool due = false;      // the drafter's guesses for it have not come yet
  int64_t since = 0;     // since when it could go
  float reach[Rows]{};   // how likely each row is fed a right token
  float verdict_ms = 0;  // so long, by the table, until the next verdict on its chain; 0: none is under way, or it is late
  float stands = 1;      // how likely the chain outlives it
};
struct Choice {
  int32_t writer = -1, rows = 0;  // -1, 0: nothing now
};

inline int32_t width(const Writer& w, const Pace& p, const Table& t) {
  if (w.given) return w.rows;
  const int32_t most = std::min(w.certain ? p.first : p.later, w.rows);
  int32_t rows = 1;
  while (rows < most && w.reach[rows] >= std::max(p.least, BREAK == 47 ? 0 : p.line[rows] * w.reach[0])) ++rows;
  if (!p.full) return rows;
  int32_t best = 1;
  float tokens = 0, rate = 0;
  for (int32_t n = 1; n <= rows; ++n) {
    float slowest = 0;
    for (const auto& stage : t.round_ms) slowest = std::max(slowest, stage[n]);
    tokens += w.reach[n - 1];
    if (tokens > rate * slowest) rate = tokens / slowest, best = n;
  }
  return best;
}

inline bool waits_for_verdict(const Writer& w, const Pace& p, const Table& t) {
  return BREAK != 29 && !w.certain && w.verdict_ms > 0 && w.verdict_ms < p.near * (1 - w.stands) * t.round_ms[0][width(w, p, t)];
}

// A prompt's tokens first, then certain ones, of either the one that waits longest; then the likeliest guesses.
inline Choice next_rows(const Writer* w, int32_t n, const Table& t) {
  if (!n) return {};
  const Pace& p = t.pace[std::min(n, Paces) - 1];
  int32_t best = -1;
  bool held = false;
  for (int32_t i = 0; i < n; ++i) {
    if (!w[i].rows || (!w[i].certain && w[i].reach[0] < p.least)) continue;
    if (waits_for_verdict(w[i], p, t)) continue;
    if (w[i].certain && w[i].due && p.hold) held = true;
    else if (best < 0 || (w[i].given != w[best].given       ? w[i].given
                          : w[i].certain != w[best].certain ? w[i].certain
                          : w[i].certain                    ? w[i].since < w[best].since
                                                            : w[i].reach[0] > w[best].reach[0]))
      best = i;
  }
  if (best < 0 || (held && !w[best].certain && !p.fill)) return {};
  return {best, width(w[best], p, t)};
}

// A stage's time for a chunk of `live` rows behind `before` tokens.
inline float chunk_ms(const Table& t, int stage, int32_t live, int32_t before) {
  const float* ms = t.near_ms[stage];
  int i = 0;
  while (i < Points && t.near_rows[i] && t.near_rows[i] < live) ++i;
  const bool above = i == Points || !t.near_rows[i];
  float near = i ? ms[i - 1] * float(live) / float(t.near_rows[i - 1]) : ms[0];
  if (i && !above) near = ms[i - 1] + (ms[i] - ms[i - 1]) * float(live - t.near_rows[i - 1]) / float(t.near_rows[i] - t.near_rows[i - 1]);
  return near + t.far_ms[stage] * float(live) * (float(before) + 0.5f * float(live)) * 1e-6f;
}

// Into how many chunks of nearly equal length `left` tokens behind `before` others are cut, at most `most` rows each. A text in one piece uses one board of three at a time; in
// several, one behind the other, all three. Its last chunk leaves stage C after about the sum of a stage's times and twice the longest of them, so equal chunks are best, and there are as
// many as make that least. `alone`: nobody else has anything to read; otherwise the boards are full anyway and the fewest chunks are the least work.
constexpr int MoreChunks = 12;
inline int32_t cut(int32_t left, int32_t before, int32_t most, bool alone, const Table& t) {
  const int32_t least = (left + most - 1) / most;
  if (!alone || BREAK == 17) return least;
  int32_t best = least;
  float soonest = 0;
  for (int32_t m = least; m <= std::min(left, least + MoreChunks); ++m) {
    float free[Stages]{}, done = 0;
    for (int32_t i = 0, rest = left, at = before; i < m; ++i) {
      const int32_t rows = (rest + m - i - 1) / (m - i);
      done = 0;
      for (int s = 0; s < Stages; ++s) free[s] = done = std::max(free[s], done) + chunk_ms(t, s, rows, at);
      rest -= rows, at += rows;
    }
    if (m == least || done < soonest) best = m, soonest = done;
  }
  return best;
}

// The smallest recorded size that holds so many rows.
inline int32_t fits(int32_t live, const int32_t (&rows)[Sizes]) {
  int32_t best = -1;
  for (int32_t s = 0; s < Sizes; ++s)
    if (rows[s] >= live && (best < 0 || rows[s] < rows[best])) best = s;
  return best;
}
}  // namespace ink::run
