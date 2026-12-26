// SPDX-License-Identifier: Apache-2.0
// One launch copies a mark: 16 to 19 MB on a card of Inkling 2, read once and written once. Every thread moves 16 bytes of a tile of 4 KiB at a time.
//
// BREAK 12: rows of a ring go one row further on; 14: the last row of a history is left out.
#include "mark.h"

#include <vector>

#include "on_card.h"

namespace ink::store {
namespace {
constexpr int Tile = 256 * 16;
struct Ring {
  int64_t at, packed;  // from the start of the seat's fixed part; from the start of the mark
  int32_t rows, row_bytes, keep, history;
  int32_t first, pad;  // its first tile
};
enum Way : int32_t { Pack, Unpack, Clear };

__global__ void copy_mark(const Ring* rings, const uint16_t* ring_of, int tiles, char* seat, char* packed, int32_t at, Way way) {
  for (int t = blockIdx.x; t < tiles; t += gridDim.x) {
    const Ring r = rings[ring_of[t]];
    const int32_t from = (t - r.first) * Tile + threadIdx.x * 16;
    if (from >= r.keep * r.row_bytes) continue;
    const int32_t row = from / r.row_bytes, position = at - r.keep + row + (BREAK == 12 && way == Pack && !r.history);
    if (BREAK == 14 && way == Pack && r.history && row == r.keep - 1) continue;
    const int32_t place = (position % r.rows + r.rows) % r.rows;  // positions before the text's first have rows too
    uint4* there = reinterpret_cast<uint4*>(seat + r.at + int64_t(place) * r.row_bytes + from % r.row_bytes);
    uint4* here = reinterpret_cast<uint4*>(packed + r.packed + from);
    if (way == Pack) *here = *there;
    else if (way == Unpack) *there = *here;
    else if (r.history) *there = make_uint4(0, 0, 0, 0);
  }
}

int launch(const MarkTable& table, char* seat, char* packed, int32_t at, Way way, cudaStream_t queue) {
  ON_CARD(copy_mark, 640, 256, queue)(static_cast<const Ring*>(table.rings), static_cast<const uint16_t*>(table.ring_of), table.tiles, seat, packed, at, way);  // eight blocks for each of a V100's 80 units
  return cudaGetLastError();
}
}  // namespace

int64_t mark_bytes(const StageC& stage) {
  int64_t n = 0;
  for (int i = 0; i < stage.rings; ++i) n += int64_t(stage.ring[i].keep) * stage.ring[i].row_bytes;
  return n;
}

MarkTable mark_table(const StageC& stage) {
  std::vector<Ring> rings;
  std::vector<uint16_t> ring_of;
  int64_t packed = 0;
  for (int i = 0; i < stage.rings; ++i) {
    const RingC& c = stage.ring[i];
    const int32_t bytes = c.keep * c.row_bytes, n = (bytes + Tile - 1) / Tile;
    rings.push_back({c.at, packed, c.rows, c.row_bytes, c.keep, c.history, int32_t(ring_of.size()), 0});
    packed += bytes;
    ring_of.insert(ring_of.end(), n, uint16_t(i));
  }
  MarkTable t;
  t.tiles = int32_t(ring_of.size());
  const size_t first = rings.size() * sizeof(Ring), second = ring_of.size() * sizeof(uint16_t);
  if (cudaMalloc(&t.rings, first + second) != cudaSuccess) return {};
  t.ring_of = static_cast<char*>(t.rings) + first;
  if (cudaMemcpy(t.rings, rings.data(), first, cudaMemcpyHostToDevice) != cudaSuccess || cudaMemcpy(t.ring_of, ring_of.data(), second, cudaMemcpyHostToDevice) != cudaSuccess) return {};
  return t;
}

int mark_pack(const MarkTable& t, const char* seat, char* packed, int32_t at, cudaStream_t queue) { return launch(t, const_cast<char*>(seat), packed, at, Pack, queue); }
int mark_unpack(const MarkTable& t, char* seat, const char* packed, int32_t at, cudaStream_t queue) { return launch(t, seat, const_cast<char*>(packed), at, Unpack, queue); }
int mark_clear(const MarkTable& t, char* seat, cudaStream_t queue) { return launch(t, seat, nullptr, 0, Clear, queue); }
}  // namespace ink::store
