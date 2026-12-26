// SPDX-License-Identifier: Apache-2.0
// Keys and values of the global layers in 8 bits: the one definition for whoever writes and reads them (engine/kv8.py is the same in plain torch).
//
// A key head's keys, and its values, lie by places in slabs of eight: [cap / 8][1152 bytes], first the codes, then the scales [8 places][4 groups of 32 channels] with an FP16 pair (S, o) each.
// A place is written alone, whole, and by one writer. The codes stand as a warp takes them, so that each of its loads is whole lines of 128 bytes: sixteen channels of a key for eight keys side
// by side, [8 pieces][8 places][16]; all channels of a value side by side, [8 places][8 pieces][16]. Code b of a channel says
//     value = S (1 + b / 1024) + o,
// 256 levels from the least to the largest of the group's 32 numbers: b is the low byte of the FP16 number 1 + b / 1024, so one byte permutation makes numbers of two codes, and one half2 fused
// multiply-add two values.
//
// How far off it is (MEASURED on the maker's FP32 keys, values and queries of all eight global layers, 640 rows, tests of 2026-12-26): the attention's part of a layer's sum moves by
// 2.1e-4 of the sum in the middle and 9e-4 at worst; his own BF16 run is off by 4.7e-4 and 1.7e-3 there.
#pragma once
#include <stdint.h>

#ifdef __CUDACC__
#define INK_KV8_BOTH __host__ __device__
#else
#define INK_KV8_BOTH
#endif

namespace ink {
namespace kv8 {
constexpr int Places = 8, Channels = 128, Piece = 16, Group = 32, Groups = Channels / Group, Slab = Places * (Channels + 4 * Groups);
constexpr float Steps = 253.5f;  // of 255 there are, that lie between a group's least and largest number: the rest is for the rounding of o, which is up to five times as large as the range
static_assert(Slab == 1152, "nine lines of 128 bytes");
enum Kind { Key, Value };

// Bytes from the first slab to sixteen channels of a place, and to its scales.
constexpr INK_KV8_BOTH int64_t codes_at(Kind kind, int64_t place, int piece) {
  return place / Places * Slab + (kind == Key ? piece * (Places * Piece) + place % Places * Piece : place % Places * Channels + piece * Piece);
}
constexpr INK_KV8_BOTH int64_t scales_at(int64_t place) { return place / Places * Slab + Places * Channels + place % Places * 4 * Groups; }
}  // namespace kv8
}  // namespace ink

#ifdef __CUDACC__
#include <cuda_fp16.h>

namespace ink {
namespace kv8 {
// Four codes of a word and their group's S and o, each twice in a register, as four FP16 numbers: channels 0 1 and 2 3.
__device__ __forceinline__ uint2 open(uint32_t word, half2 s, half2 o) {
  const uint32_t a = __byte_perm(word, 0x3c3c3c3cu, 0x4140), b = __byte_perm(word, 0x3c3c3c3cu, 0x4342);
  const half2 x = __hfma2(*reinterpret_cast<const half2*>(&a), s, o), y = __hfma2(*reinterpret_cast<const half2*>(&b), s, o);
  return {*reinterpret_cast<const uint32_t*>(&x), *reinterpret_cast<const uint32_t*>(&y)};
}
__device__ __forceinline__ half2 twice(uint32_t scale, uint32_t which) {  // 0x1010: S, 0x3232: o
  const uint32_t two = __byte_perm(scale, scale, which);
  return *reinterpret_cast<const half2*>(&two);
}
__device__ __forceinline__ uint2 open(uint32_t word, uint32_t scale) { return open(word, twice(scale, 0x1010), twice(scale, 0x3232)); }
// Sixteen neighbouring channels of a place, all of one group, as two times 16 bytes of FP16.
__device__ __forceinline__ void open(uint4 words, uint32_t scale, uint4 (&to)[2]) {
  const half2 s = twice(scale, 0x1010), o = twice(scale, 0x3232);
  const uint2 a = open(words.x, s, o), b = open(words.y, s, o), c = open(words.z, s, o), d = open(words.w, s, o);
  to[0] = {a.x, a.y, b.x, b.y}, to[1] = {c.x, c.y, d.x, d.y};
}

// A group's scale from its least and largest number. `check` is zero, or NaN where a number is no number: then the whole group reads as NaN, as it would in FP16.
struct Scale {
  float s, o, by;  // S and o as they are stored, and 1024 / S
  uint32_t word;
};
__device__ __forceinline__ Scale scale_of(float least, float largest, float check) {
  const half s = __float2half_rn((largest - least) * (1024.f / Steps) + check);
  const float f = __half2float(s);
  const half o = __float2half_rn(least - f * (1.f + 0.5f * (255.f - Steps) / 1024.f));  // as much room below the least as above the largest
  return {f, __half2float(o), f > 0.f ? 1024.f / f : 0.f, uint32_t(__half_as_ushort(s)) | uint32_t(__half_as_ushort(o)) << 16};
}
// A number's code: from the scale as it is stored, so that its rounding goes into no number.
__device__ __forceinline__ uint32_t code(const Scale& g, float x) { return __float2uint_rn(fminf(fmaxf((x - g.o) * g.by - 1024.f, 0.f), 255.f)); }
__device__ __forceinline__ uint32_t word(const Scale& g, float x0, float x1, float x2, float x3) { return code(g, x0) | code(g, x1) << 8 | code(g, x2) << 16 | code(g, x3) << 24; }
}  // namespace kv8
}  // namespace ink
#endif
