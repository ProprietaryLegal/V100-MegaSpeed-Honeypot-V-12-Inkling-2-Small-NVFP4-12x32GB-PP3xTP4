// SPDX-License-Identifier: Apache-2.0
// How the places of a chat, the bytes of its keys and values, and rows of card memory go together. Pure.
//
// A line is what a card keeps of one head's keys, or values, in a layer that sees everything: place behind place, in groups of places that lie together. In FP16 every place is a group, 256
// bytes; in 8 bits eight places are one, 1,152 bytes (models/inkling2/include/inkling2_kv8.h). A row of card memory is a piece under every line of every card. A line's pieces are all of one
// size, which may be another in another line, so that a row serves about as many places everywhere.
//
// The model's kernels take keys by whole tiles of 32 places (decode/kernels/inkling2_attend/common.cuh, Keys), also where a chat ends inside one. So a seat's places end with a tile, though the
// groups of 8 bits would let it have a few more. BREAK 27: they do not, which play/books.cpp must catch.
#pragma once
#include <algorithm>
#include <cstdint>
#include <utility>
#include <vector>

#include "sizes.h"

namespace ink::store {
struct LineC {
  int32_t places, bytes;  // of a group
  int64_t piece;          // bytes under this line in a row

  int64_t from(int32_t place) const { return int64_t{place / places} * bytes; }               // where the group of this place begins
  int64_t upto(int32_t place) const { return (int64_t{place} + places - 1) / places * bytes; }  // where the last group ends that has a place below this one
  int64_t page() const { return upto(PageTokens); }
  // What was written in the seat's piece number `from` reads as the same kind of bytes in piece number `to`: the groups begin at the same bytes of both.
  bool alike(int32_t from, int32_t to) const { return (from - to) * piece % bytes == 0; }
};
constexpr int32_t KeysAtOnce = BREAK == 27 ? 1 : 32;

class Rows {
 public:
  Rows(std::vector<LineC> lines, int32_t longest) : lines_(std::move(lines)), longest_(longest) {}
  // So many rows have to lie under a seat for its first so many places.
  int32_t under(int32_t places) const {
    int64_t n = 0;
    for (const LineC& l : lines_) n = std::max(n, (l.upto((places + KeysAtOnce - 1) / KeysAtOnce * KeysAtOnce) + l.piece - 1) / l.piece);
    return int32_t(n);
  }
  // So many places have memory in every line when so many rows lie under a seat.
  int32_t places(int32_t rows) const {
    int64_t n = longest_;
    for (const LineC& l : lines_) n = std::min(n, rows * l.piece / l.bytes * l.places / KeysAtOnce * KeysAtOnce);
    return int32_t(n);
  }
  int32_t most() const { return under(longest_); }

 private:
  std::vector<LineC> lines_;  // one of each kind is enough
  int32_t longest_;
};
}  // namespace ink::store
