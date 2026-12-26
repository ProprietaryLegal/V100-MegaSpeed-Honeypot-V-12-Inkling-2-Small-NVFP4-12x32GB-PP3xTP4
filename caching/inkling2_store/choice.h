// SPDX-License-Identifier: Apache-2.0
// Which seat a turn gets: the one where it costs least time, all in seconds. Reading what is not there; copying in what host memory has; moving memory under the seat; and what the seat's last
// chat would have to be brought back for, as likely as that one comes back. A seat whose last mark is still on its way out counts too: if it is the best even so, the turn waits for it.
// Pure: one thread asks, nothing changes.
//
// BREAK 8, 9, 18 and 22: builds spoiled on purpose, which play/books.cpp must catch. 8 a turn goes on in a seat where later rows have written over the ones it needs; 9 a seat that is not free yet is
// forgotten, and its chat is read again or brought in elsewhere; 18 what a seat holds is still believed after its memory went to another; 22 a turn goes on before the mark that a seat was filled from,
// where the rings lack the oldest rows it needs.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

#include "kept.h"
#include "sizes.h"

namespace ink::store {
// What stands in a seat between two turns.
struct Rest {
  bool held = false;            // a turn is at work there
  int32_t leaving = 0;          // that turn is over, but so many of its marks are on their way: the seat is free soon
  int32_t rows = 0;             // of card memory under it,
  int32_t places = 0;           // enough for so many places
  std::vector<Token> text;      // whose rows are there, every one of them
  int32_t high = 0;             // one past the highest place ever written since the seat was filled anew, guesses that fell included
  int32_t low = 0;              // the first place one can go on at: of a chat that was brought in, the rings hold no row before its mark's
  std::vector<uint64_t> holds;  // the serial of the page of host memory that lies at place 1024 i too, whole
  double used = 0;              // when its last turn ended
};

// Seconds, on twelve V100s. MEASURED (measure/): a page over all cards is 36 MB at some 45 GB/s, a row 144 pieces. ESTIMATE: a mark in, 16 to 19 MB a card; what a mark on its way out holds up.
struct Price {
  double page = 0.0008, mark = 0.002, row = 0.06, leaving = 0.01;
};

// All memory above the first `rows` rows has gone to another seat, and what stood in it. The others are enough for `places` places.
inline void lose(Rest& r, int32_t rows, int32_t places) {
  r.rows = rows, r.places = places;
  if (BREAK == 18) return;
  r.holds.resize(std::min(r.holds.size(), size_t(places / PageTokens)));
  r.text.resize(std::min(r.text.size(), size_t(places)));
}

// A turn begins in the seat at `at`: where the seat stands, or behind what was brought in, or, at 0, behind nothing. A mark has one row more than a next row looks at.
inline void begins(Rest& r, int32_t at, bool warm) {
  if (!warm) r.high = at, r.low = BREAK == 22 ? 0 : std::max(at - 1, 0);
  r.text.clear();
}
// It is over, and leaves the first `count` tokens of its text there; it has written up to `high`.
inline void rests(Rest& r, const Token* tokens, int32_t count, int32_t high) { r.text.assign(tokens, tokens + count), r.high = std::max(r.high, high); }

struct Place {
  int32_t seat = -1;  // -1: a turn is at work in every seat
  int32_t at = 0;     // the first token that has to be read
  bool warm = false;  // it goes on where the seat stands: nothing is copied
  double cost = 0;
};

// How many tokens of the prompt stand in the seat so that one can go on there. `back`: so many rows may have been written behind a place, and the rows before it that a next one needs are
// still there (the least over all rings: rows less those that are looked at). The prompt's last token is always read: its row chooses the first word.
inline int32_t stands(const Rest& s, const Token* prompt, int32_t count, int32_t back) {
  const size_t most = std::min({s.text.size(), size_t(count) - 1, size_t(s.places)});
  const int32_t same = int32_t(std::mismatch(prompt, prompt + most, s.text.begin()).first - prompt);
  return BREAK == 8 || (same >= s.high - back && same >= s.low) ? same : 0;
}

// rows: so many are wanted under it. f, chat: what host memory has of the prompt.
inline Place choose(const std::vector<Rest>& seats, const Token* prompt, int32_t count, int32_t rows, const Found& f, const Chat* chat, int32_t back, double now, const Worth& worth,
                    const Price& price = {}) {
  Place best;
  for (int32_t i = 0; i < int32_t(seats.size()); ++i) {
    const Rest& s = seats[i];
    if (s.held && (!s.leaving || BREAK == 9)) continue;
    const int32_t here = stands(s, prompt, count, back), pages = (f.at + PageTokens - 1) / PageTokens;
    Place p{i, std::max(here, f.at), here > 0 && here >= f.at, 0};
    int32_t same = 0;  // pages from the first on that need not be copied
    while (same < f.at / PageTokens && size_t(same) < s.holds.size() && s.holds[same] == chat->pages[same]->serial) ++same;
    const int32_t stay = p.warm ? std::min(p.at / PageTokens, int32_t(s.holds.size())) : same;
    p.cost = worth.seconds_a_token * (count - p.at) + price.row * std::max(rows - s.rows, 0) + price.leaving * s.leaving +
             price.page * (int32_t(s.holds.size()) - stay) * std::exp2(-(now - s.used) / worth.half_life);
    if (!p.warm && f.at) p.cost += price.mark + price.page * (pages - same);
    if (best.seat < 0 || p.cost < best.cost || (p.cost == best.cost && s.used < seats[best.seat].used)) best = p;
  }
  return best;
}
}  // namespace ink::store
