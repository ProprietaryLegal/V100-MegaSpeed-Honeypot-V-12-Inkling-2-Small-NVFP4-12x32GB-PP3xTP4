// SPDX-License-Identifier: Apache-2.0
// Which memory of the cards lies under which seat. A row is a piece of memory in every line of keys and values that see everything (lines.h), on every card; the pieces of
// a row always move together. Seats fill from the bottom. Pure bookkeeping: whoever asks carries the moves out.
//
// Moving a row costs 144 calls of the driver, about a millisecond for every three (MEASURED on V100s: 0.27 ms to open a piece, 0.14 to take one away, one card after the
// other). So all rows lie under some seat from the start, and a seat keeps what it has when its chat leaves.
#pragma once
#include <cstdint>
#include <optional>
#include <vector>

#include "sizes.h"

namespace ink::store {
class Ground {
 public:
  struct Move {
    int32_t row, seat, place;     // goes there: the seat's piece number `place` in every line
    int32_t from_seat, from_place;  // and leaves this; -1: lay nowhere
  };

  // The first division, as even as it can be.
  Ground(int32_t rows, int32_t seats) : under_(seats) {
    for (int32_t r = 0; r < rows; ++r) under_[r % seats].push_back(r);
  }
  std::vector<Move> laid() const {
    std::vector<Move> out;
    for (int32_t s = 0; s < int32_t(under_.size()); ++s)
      for (int32_t p = 0; p < int32_t(under_[s].size()); ++p) out.push_back({under_[s][p], s, p, -1, -1});
    return out;
  }
  int32_t under(int32_t seat) const { return int32_t(under_[seat].size()); }

  // The moves after which the seat has `want` rows: out of the seats in `free`, in that order, each from its top. A seat's first row goes only when no other is left: without any, its next chat
  // would wait for one, however short that is (MEASURED on twelve cards at work: 657 ms). Nothing, and nothing changes, if they have too few.
  std::optional<std::vector<Move>> grow(int32_t seat, int32_t want, const std::vector<int32_t>& free) {
    int32_t there = under(seat);
    for (int32_t f : free) there += f == seat ? 0 : under(f);
    if (there < want) return std::nullopt;
    std::vector<Move> out;
    for (int32_t keeps : {BREAK == 28 ? 0 : 1, 0})
      for (int32_t f : free) {
        if (f == seat) continue;
        while (under(seat) < want && under(f) > keeps) {
          out.push_back({under_[f].back(), seat, under(seat), f, under(f) - 1});
          if (BREAK != 3) under_[f].pop_back();
          under_[seat].push_back(out.back().row);
          if (BREAK == 3) break;
        }
      }
    return out;
  }

 private:
  std::vector<std::vector<int32_t>> under_;  // of each seat, from its first place up
};
}  // namespace ink::store
