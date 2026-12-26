// SPDX-License-Identifier: Apache-2.0
// What Python fills in and calls (run.py). Plain C types only.
#pragma once
#include "desk.h"

namespace ink::run {
struct PlanC {
  int32_t seats, at_once, longest, marks, grid, least, more, brief, brief_rows;
  int32_t rows[Sizes], pieces[Sizes];  // of a chunk of each size; 0: no such size
  const Piece* piece[Sizes];
  Table table;
  int64_t patience;  // nanoseconds
  Opener openers[Openers];
  float sure_from[Boxes - 1];
};
struct AskC {
  uint32_t turn;
  int32_t tokens, longest, stops, marks;
  const Token *token, *stop;
  const int32_t* mark;  // places in the prompt, ascending, where a later one is likely to part from it
  Ways how;
};

inline Plan plan_of(const PlanC& c) {
  Plan p{c.seats, c.at_once, c.longest, c.marks, c.grid, c.least, c.more, c.brief, c.brief_rows, {}, {}, c.table, c.patience, {}, {}};
  std::copy(c.openers, c.openers + Openers, p.openers), std::copy(c.sure_from, c.sure_from + Boxes - 1, p.sure_from);
  for (int s = 0; s < Sizes; ++s) p.rows[s] = c.rows[s], p.pieces[s].assign(c.piece[s], c.piece[s] + c.pieces[s]);
  return p;
}
// In the caller's thread: everything that takes long, and all memory the turn will ever need.
inline Ask ask_of(const AskC& c, const Plan& plan) {
  Ask a{Turn{c.turn}, {}, {}, {}, c.how, {c.stop, c.stop + c.stops}, c.longest, Text::Frame};
  const size_t room = c.tokens + std::min(c.longest, plan.longest - c.tokens) + 2 * Rows;
  a.text.reserve(room);
  a.text.assign(c.token, c.token + c.tokens);
  a.marks.reserve(c.marks + 1);  // one more where others have parted from it
  a.marks.assign(c.mark, c.mark + c.marks);
  a.copied.reserve(room);
  a.copied.add(a.text);
  const auto opens = [&](Token t) { return std::any_of(plan.openers, plan.openers + Openers, [&](const Opener& o) { return o.token == t; }); };
  if (const auto last = std::find_if(a.text.rbegin(), a.text.rend(), opens); last != a.text.rend()) a.writes = behind(a.writes, *last, plan.openers);  // the prompt may end inside a message
  return a;
}
}  // namespace ink::run
