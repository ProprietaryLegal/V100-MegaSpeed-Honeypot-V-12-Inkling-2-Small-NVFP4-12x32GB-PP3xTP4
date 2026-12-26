// SPDX-License-Identifier: Apache-2.0
// Where the pieces of the work memory lie, and what the launches hand to one another.
#pragma once
#include <cuda_fp16.h>
#include <stdint.h>

#include <type_traits>

#include "../../../models/inkling2/include/inkling2_abi.h"

namespace ink::read {
constexpr int Half = InnerCard, Tall = 48;  // inner values of this card; rows of the tallest tile
constexpr int DownParts = 12;                // strips of 384 columns in which the down blocks work

// `rows` routes of one expert, one behind the other in Work::route from `first` on.
struct Tile {
  int32_t expert, first, rows, pad;
};

#ifdef TRACE  // trace.py reads it: what became of every block of the large launch, by its number
struct Mark {
  int32_t unit, rows;                    // rows of its tile; 0: there was nothing for it to do
  int64_t begun, ready, summed, ended;  // the unit's clock: its first instruction, its input is there, its last sum is made, its last instruction
};
static_assert(sizeof(Mark) == 40);
#endif

struct Work {
  uint32_t* word;   // [384][N / 32]: bit t % 32 of word[e][t / 32]: row t has chosen expert e
  uint16_t* below;  // [384][N / 32]: rows of e in the words before
  int32_t* count;   // [384]: rows of e
  int32_t* route;   // [8 N]: row * 8 + place, by expert, ascending
  Tile* tile;       // [tiles_most(N)]
  int32_t* tiles;   // how many there are
  half* act;        // [8 N][576]: the inner values, in the order of `route`
  half* term;       // [8 N][4608]: this card's part of each route's term, by row * 8 + place
  int32_t* done;    // [tiles_most(N)]: up parts of the tile that are written
  int32_t* arrived; // [N][DownParts]: terms of the row that are written in the strip
#ifdef TRACE
  Mark* mark;       // [tiles_most(N)][3 + DownParts], the last piece
#endif
  int64_t bytes;
};

constexpr int tiles_most(int rows) { return Picks * rows / Tall + (Picks * rows < Experts ? Picks * rows : Experts); }

inline Work lay(void* at, int rows) {
  Work w{};
  int64_t used = 0;
  auto take = [&](auto*& p, int64_t n) {
    p = reinterpret_cast<std::remove_reference_t<decltype(p)>>(static_cast<char*>(at) + used);
    used += (n * sizeof(*p) + 255) / 256 * 256;
  };
  const int64_t routes = int64_t{Picks} * rows, words = rows / 32;
  take(w.word, Experts * words);
  take(w.below, Experts * words);
  take(w.count, Experts);
  take(w.route, routes);
  take(w.tile, tiles_most(rows));
  take(w.tiles, 1);
  take(w.act, routes * Half);
  take(w.term, routes * Hidden);
  take(w.done, tiles_most(rows));
  take(w.arrived, int64_t{rows} * DownParts);
#ifdef TRACE
  take(w.mark, int64_t{tiles_most(rows)} * (3 + DownParts));
#endif
  w.bytes = used;
  return w;
}
}  // namespace ink::read
