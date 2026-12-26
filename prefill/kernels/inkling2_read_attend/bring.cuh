// SPDX-License-Identifier: Apache-2.0
// How the 256 threads of a block bring keys and values from card memory to shared memory, 32 keys a step: lanes 0 to 15 keys, 16 to 31 values, 16 bytes a load.
// FP16: a lane has eight channels of every eighth key. 8 bits (inkling2_kv8.h): a load is sixteen channels, so a lane has them of every sixteenth key, and it opens them into FP16 on the
// way. In shared memory they lie alike.
#pragma once
#include "../../../models/inkling2/include/inkling2_kv8.h"
#include "read_attend.h"

#ifndef KV8
#define KV8 0  // the global layers' keys and values in 8 bits
#endif

namespace ink {
constexpr int StepKeys = 32;

// Where a step's keys, values and weights lie in shared memory, in places of 16 bytes. The unit serves the 32 lanes of a load or store in four goes of eight neighbours, and a go takes as many clocks
// as there are lanes of the eight whose places are the same modulo 128 bytes (MEASURED, 4 clocks for a load whose lanes never meet, 8 where pairs do, and then the tensor cores wait for it). So:
//   lanes 0 to 7 of the scores' loads want one place of the keys 0 1 2 3 8 9 10 11: key n begins at 17 n + 4 (n / 8);
//   of the values' loads two places four apart of the keys 0 1 4 5: value n begins at 17 n + 2 (n / 4);
//   a thread that opens 8 bits puts down two places, eight neighbours those of a whole value: of its upper half the two change places;
//   of the weights' stores lanes 0 to 15 fill eight bytes each of rows r and r + 1, of the loads they want one place of rows 0 to 3: row r begins at 21 (r / 2) + 12 (r % 2).
constexpr int EightKeys = 140, StepRoom = StepKeys / 8 * EightKeys, WeightRoom = 84;
struct Turn {  // 32 keys and their values
  uint4 keys[StepRoom], values[StepRoom];
};
__device__ constexpr int key_at(int n) { return 17 * n + 4 * (n >> 3); }
__device__ constexpr int value_at(int n) { return 17 * n + 2 * (n >> 2); }
__device__ constexpr int value_place(int p) { return p ^ (p >> 3); }
__device__ constexpr int weight_at(int r) { return 21 * (r >> 1) + 12 * (r & 1); }

template <bool Eight>
struct Bring {
  static constexpr int Loads = Eight ? 2 : 4;                                         // of a lane for 32 keys
  static constexpr int Step = Eight ? StepKeys / kv8::Places * kv8::Slab : StepKeys * Head * 2;  // bytes of 32 keys
  static constexpr int Apart = Step / Loads, Rows = StepKeys / Loads;                 // from a lane's load to its next one: bytes, and keys
  struct Piece {
    uint4 words;
    uint32_t scale;  // 8 bits only
  };
  const char* from;  // this lane's first 16 bytes of key 0
  int scales;        // and from there to its group's scale, in bytes
  int at, second;    // where in shared memory they go: the lane's first place of a step's keys or values, and from there to its second one (8 bits only)

  // piece: which of the four runs of keys or values (K of key head 0, 1, V of 0, 1); tall: places of a run; first: the place that counts as key 0 (FP16 only).
  __device__ __forceinline__ Bring(const void* slot, int piece, int tall, int first, int lane, int warp) {
    const bool value = piece >= KeyHeadsCard;
    if constexpr (Eight) {
      // Sixteen channels each, of the first or the second slab of two. Keys lie by channels, values by places: either way eight neighbours ask for one whole line of 128 bytes, a warp for four.
      // (With its lanes on the channels of a key it asked for eighteen: 20 clocks of the unit, not 7.)
      const int half = (lane >> 3) & 1, eight = value ? lane & 7 : warp, place = (value ? warp : lane & 7) + kv8::Places * half;
      const int64_t codes = kv8::codes_at(value ? kv8::Value : kv8::Key, place, eight);
      from = static_cast<const char*>(slot) + int64_t(piece) * (tall / kv8::Places) * kv8::Slab + codes;
      scales = int(kv8::scales_at(place) - codes) + ((eight >> 1) ^ (BREAK == 23)) * 4;
      at = value ? value_at(place) + value_place(2 * eight) : key_at(place) + 2 * eight, second = value && eight >= 4 ? -1 : 1;
    } else {
      from = static_cast<const char*>(slot) + (int64_t(piece) * tall + first + warp) * (Head * 2) + (lane & 15) * 16;
      scales = 0, at = value ? value_at(warp) + value_place(lane & 15) : key_at(warp) + (lane & 15), second = 0;
    }
  }
  // Load `part` of a lane for the 32 keys that begin `at` bytes behind key 0.
  __device__ __forceinline__ Piece ask(const char* at, int part) const {
    Piece p;
    p.words = __ldg(reinterpret_cast<const uint4*>(at + part * Apart));
    if constexpr (Eight) p.scale = __ldg(reinterpret_cast<const uint32_t*>(at + scales + part * Apart));
    return p;
  }
  __device__ __forceinline__ Piece fetch(int step, int part) const { return ask(from + int64_t(step) * Step, part); }
  // `to`: the lane's place `at` of the step in shared memory.
  __device__ __forceinline__ void put(uint4* to, int part, const Piece& p) const {
    to += part * (Rows / 8 * EightKeys);
    if constexpr (Eight) {
      uint4 v[2];
      kv8::open(p.words, p.scale, v);
      to[0] = v[0], to[second] = v[1];
    } else {
      to[0] = p.words;
    }
  }
};
}  // namespace ink
