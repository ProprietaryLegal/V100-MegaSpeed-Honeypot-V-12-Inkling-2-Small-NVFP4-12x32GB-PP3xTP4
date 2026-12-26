// SPDX-License-Identifier: Apache-2.0
// How the weights of a prepared matrix lie in memory, how their bits become FP16 numbers, and the one tensor-core step that eats them.
//
// A lane always holds its own fragments of mma.m8n8k4 (PTX ISA 9.5, 9.7.16.5.1): A = x, 8 rows by 4 inputs, in row order; B = W, 4 inputs by 8 rows of W, in column order;
// a warp does four such products at a time, one for each eight lanes. `Bits` words of 4 bytes are 32 neighbouring weights of one row, as loads of 16, 8 and 4 bytes a lane.
//
// The writing order (12 bits and fewer). A strip is 16 rows of W by all k, a unit of it 64 inputs: lane l holds row strip_row(l), lanes with bit 3 clear the first 32
// inputs, the others the second. The matrix is cut into equal blocks (`cut`), one for each unit of the card if that can be; a block has `strips` strips, each with a crew of
// `crew` warps, and its bytes are one stretch read from the beginning to the end: [block][turn][strip][member][Bits x 128 bytes].
// The reading order (16 bits; prefill/kernels/inkling2_read_attend multiplies from it). A tile is 32 rows by all k, a unit 32 inputs, lane l holds row lane_row(l):
// [tile][unit][4 loads][32 lanes][16 bytes].
//
// Every row of W is first multiplied by a power of two, taken back in FP32 at the very end. PTX leaves open what the tensor core does with subnormal inputs (MEASURED,
// chip.py: a V100 and a 3090 take them exactly), and 0.3 % of this model's dense weights would be subnormal in plain FP16.
//   16 bits: the row's largest value lies in [2^15, 2^16): 29 binades below it are normal FP16 numbers.
//   12, 11:  sign (bit 15 of the FP16 number), four or three bits of exponent (from bit 10 up), seven bits of fraction (9 to 3): all a BF16 number has. The row's largest
//            value lies in [1, 2) or [2^-8, 2^-7). Below 2^-14 it runs out gently, in steps of 2^-21. Some pairs lie in place, the others in the bits those leave free.
//   9, 8:    whole numbers from -255 to 255, or -127 to 127, times a factor for every 32 neighbours, one byte: (1 + m / 32) * 2^(e - 7), e in bits 7 to 5, m below.
#pragma once
#include <cuda_fp16.h>

#include <cstdint>

// C[8 x 8] += A[8 x 4] B[4 x 8]. The macro is that of decode/kernels/v41slim/mma.cuh (Apache-2.0).
#define INK_MMA(C, A0, A1, B0, B1)                                  \
  asm volatile("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "   \
               "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "    \
               "{%0,%1,%2,%3,%4,%5,%6,%7};\n"                       \
      : "+f"(C[0]), "+f"(C[1]), "+f"(C[2]), "+f"(C[3]), "+f"(C[4]), \
        "+f"(C[5]), "+f"(C[6]), "+f"(C[7])                          \
      : "r"(A0), "r"(A1), "r"(B0), "r"(B1))

namespace ink_dense {
constexpr int Rows = 8;                 // of x
constexpr int Strip = 16, Span = 64;    // rows and inputs of a unit in the writing order
constexpr int Tile = 32, Unit = 32;     // the same in the reading order
constexpr int Lanes = 32, Neighbours = 32;  // weights a lane holds of a unit, in both orders
constexpr int Card = 80, MostWarps = 24, MostStrips = 4;  // units of a V100; warps and strips of the largest block

// How a matrix of `total` strips is cut for writing.
struct Cut {
  int strips, crew, turns, blocks, total;
  int warps() const { return strips * crew; }
};
__host__ inline Cut cut(int k, int total) {
  Cut c{1, 0, 0, 0, total};
  const bool waves = total > Card * MostStrips;  // more than the card holds at once: small blocks, several on a unit, one behind the other
  while (!waves && total > Card * c.strips) ++c.strips;
  for (const int n : {24, 12, 8, 6, 4, 2, 1})
    if (!c.crew && k / Span % n == 0 && n * c.strips <= (waves ? 8 : MostWarps)) c.crew = n;
  c.turns = k / Span / c.crew, c.blocks = (total + c.strips - 1) / c.strips;
  return c;
}
// The three groups of a matrix in strips or tiles: each group begins a new one.
__host__ inline int pieces(const int* rows, int size) {
  int n = 0;
  for (int g = 0; g < 3; ++g) n += (rows[g] + size - 1) / size;
  return n;
}
__device__ __forceinline__ int strip_row(int lane) { return ((lane >> 2) & 1) * 8 + (lane & 3) + (lane >> 4) * 4; }
__host__ __device__ constexpr bool has_factors(int bits) { return bits <= 9; }

__device__ __forceinline__ int lane_row(int lane) { return ((lane >> 2) & 3) * 8 + (lane & 3) + (lane >> 4) * 4; }
__host__ __device__ constexpr uint32_t twice(uint32_t half) { return half | half << 16; }
__device__ __forceinline__ half2 as_half2(uint32_t v) { return *reinterpret_cast<const half2*>(&v); }
__device__ __forceinline__ uint32_t as_bits(half2 v) { return *reinterpret_cast<const uint32_t*>(&v); }

// p: a unit's 16 pairs of FP16 numbers, inputs 2i (low half) and 2i + 1.

// 12 bits. Pairs 0 to 2 of each four lie in place; the fourth is spread over bits 14, 2, 1, 0 of their halves.
constexpr uint32_t Kept12 = twice(0xbff8), Kept11 = twice(0x9ff8);
__device__ __forceinline__ void open12(uint32_t a, uint32_t b, uint32_t c, uint32_t (&p)[16], int at) {
  p[at] = a & Kept12, p[at + 1] = b & Kept12, p[at + 2] = c & Kept12;
  p[at + 3] = ((a << 3) & twice(0x0038)) | ((b << 6) & twice(0x01c0)) | ((c << 9) & twice(0x0e00)) | ((a >> 1) & twice(0x2000)) | ((b >> 2) & twice(0x1000)) |
              ((c << 1) & twice(0x8000));
}
__device__ __forceinline__ void close12(const uint32_t (&p)[16], int at, uint32_t& a, uint32_t& b, uint32_t& c) {
  const uint32_t d = p[at + 3];
  a = p[at] | ((d >> 3) & twice(0x0007)) | ((d << 1) & twice(0x4000));
  b = p[at + 1] | ((d >> 6) & twice(0x0007)) | ((d << 2) & twice(0x4000));
  c = p[at + 2] | ((d >> 9) & twice(0x0007)) | ((d >> 1) & twice(0x4000));
}

// 11 bits. Pairs 0 to 10 lie in place and leave bits 14, 13 ("high") and 2, 1, 0 ("low") of each half free.
// Pairs 11 to 13 take the low bits of three words and the high ones of one, pairs 14 and 15 the low bits of one word and the high ones of four.
__device__ __forceinline__ void open11(const uint32_t (&w)[11], uint32_t (&p)[16]) {
#pragma unroll
  for (int i = 0; i < 11; ++i) p[i] = w[i] & Kept11;
#pragma unroll
  for (int i = 0; i < 3; ++i)
    p[11 + i] = ((w[3 * i] << 3) & twice(0x0038)) | ((w[3 * i + 1] << 6) & twice(0x01c0)) | ((w[3 * i + 2] << 9) & twice(0x0e00)) | ((w[i] << 1) & twice(0x8000)) |
                ((w[i] >> 1) & twice(0x1000));
#pragma unroll
  for (int i = 0; i < 2; ++i)
    p[14 + i] = ((w[9 + i] << 3) & twice(0x0038)) | ((w[3 + 4 * i] >> 7) & twice(0x00c0)) | ((w[4 + 4 * i] >> 5) & twice(0x0300)) | ((w[5 + 4 * i] >> 3) & twice(0x0c00)) |
                ((w[6 + 4 * i] << 1) & twice(0x8000)) | ((w[6 + 4 * i] >> 1) & twice(0x1000));
}
__device__ __forceinline__ void close11(const uint32_t (&p)[16], uint32_t (&w)[11]) {
  for (int i = 0; i < 11; ++i) w[i] = p[i];
  for (int i = 0; i < 3; ++i) {
    const uint32_t d = p[11 + i];
    w[3 * i] |= (d & twice(0x0038)) >> 3, w[3 * i + 1] |= (d & twice(0x01c0)) >> 6, w[3 * i + 2] |= (d & twice(0x0e00)) >> 9;
    w[i] |= (d & twice(0x8000)) >> 1 | (d & twice(0x1000)) << 1;
  }
  for (int i = 0; i < 2; ++i) {
    const uint32_t d = p[14 + i];
    w[9 + i] |= (d & twice(0x0038)) >> 3;
    w[3 + 4 * i] |= (d & twice(0x00c0)) << 7, w[4 + 4 * i] |= (d & twice(0x0300)) << 5, w[5 + 4 * i] |= (d & twice(0x0c00)) << 3;
    w[6 + 4 * i] |= (d & twice(0x8000)) >> 1 | (d & twice(0x1000)) << 1;
  }
}

// 9 and 8 bits. A code is the number plus 256 or 128; 0x6400 | code is 1024 + code in FP16, exactly. Times the factor, less 1280 or 1152 times the factor, rounded
// once: the factor has six significant bits, so the second product is exact.
template <int Bits>
__device__ __forceinline__ void times(uint32_t factor, uint32_t (&p)[16]) {
  const uint32_t s = factor * twice(0x0020) + twice(0x2000);
  const half2 by = as_half2(s), less = __hmul2(by, as_half2(twice(Bits == 9 ? 0xe500 : 0xe480)));
#pragma unroll
  for (int i = 0; i < 16; ++i) p[i] = as_bits(__hfma2(as_half2(p[i] | twice(0x6400)), by, less));
}
// 9 bits: pairs 0 to 8 lie in the low bits of their words; pairs 9 to 15 take the seven high bits of words 0 to 6, and two each of words 7 and 8.
__device__ __forceinline__ void open9(const uint32_t (&w)[9], uint32_t factor, uint32_t (&p)[16]) {
#pragma unroll
  for (int i = 0; i < 9; ++i) p[i] = w[i] & twice(0x01ff);
#pragma unroll
  for (int i = 0; i < 6; ++i) p[9 + i] = ((w[i] >> 9) & twice(0x007f)) | ((w[7 + i / 3] >> (2 + 2 * (i % 3))) & twice(0x0180));
  p[15] = ((w[6] >> 9) & twice(0x007f)) | ((w[7] >> 8) & twice(0x0080)) | ((w[8] >> 7) & twice(0x0100));
  times<9>(factor, p);
}
__device__ __forceinline__ void close9(const uint32_t (&p)[16], uint32_t (&w)[9]) {  // p: codes
  for (int i = 0; i < 9; ++i) w[i] = p[i] | (i < 7 ? (p[9 + i] & twice(0x007f)) << 9 : 0u);
  for (int i = 0; i < 6; ++i) w[7 + i / 3] |= (p[9 + i] & twice(0x0180)) << (2 + 2 * (i % 3));
  w[7] |= (p[15] & twice(0x0080)) << 8, w[8] |= (p[15] & twice(0x0100)) << 7;
}
// 8 bits: bytes 0 and 2 of a word are the first pair, bytes 1 and 3 the second.
__device__ __forceinline__ void open8(const uint32_t (&w)[8], uint32_t factor, uint32_t (&p)[16]) {
#pragma unroll
  for (int i = 0; i < 8; ++i) p[2 * i] = w[i] & twice(0x00ff), p[2 * i + 1] = (w[i] >> 8) & twice(0x00ff);
  times<8>(factor, p);
}
__device__ __forceinline__ void close8(const uint32_t (&p)[16], uint32_t (&w)[8]) {
  for (int i = 0; i < 8; ++i) w[i] = p[2 * i] | p[2 * i + 1] << 8;
}

template <int Bits>
__device__ __forceinline__ void open(const uint32_t (&w)[Bits], uint32_t factor, uint32_t (&p)[16]) {
  if constexpr (Bits == 16) {
#pragma unroll
    for (int i = 0; i < 16; ++i) p[i] = w[i];
  } else if constexpr (Bits == 12) {
#pragma unroll
    for (int i = 0; i < 4; ++i) open12(w[3 * i], w[3 * i + 1], w[3 * i + 2], p, 4 * i);
  } else if constexpr (Bits == 11) {
    open11(w, p);
  } else if constexpr (Bits == 9) {
    open9(w, factor, p);
  } else {
    open8(w, factor, p);
  }
}

// Where load j of a lane's words of a unit begins, and how many words it has: 16 bytes each while they last, then 8 and 4 as needed; no load j: 0 words.
struct Load {
  int word, words;
};
__host__ __device__ constexpr Load load(int bits, int j) {
  const int whole = bits / 4, rest = bits % 4;
  if (j < whole) return {4 * j, 4};
  if (j == whole && rest >= 2) return {4 * whole, 2};
  if (rest % 2 && j == whole + rest / 2) return {bits - 1, 1};
  return {0, 0};
}
// A load of something that is read once a round: the caches give it up first and keep what the launches around this one read. No intrinsic says it for the constant kind of load (__ldg); __ldcs is the
// ordinary kind, and after it the experts' launch became 3 us slower at three rows (MEASURED 2026-12-26, marks-2). For the 8 and the 4 bytes of a lane as for the 16.
__device__ __forceinline__ uint4 once(const uint4* p) {
  uint4 v;
  asm("ld.global.nc.L1::evict_first.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
__device__ __forceinline__ uint2 once(const uint2* p) {
  uint2 v;
  asm("ld.global.nc.L1::evict_first.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
  return v;
}
__device__ __forceinline__ uint32_t once(const uint32_t* p) {
  uint32_t v;
  asm("ld.global.nc.L1::evict_first.u32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}
// Passing: inkling2_dense.h says who wants it.
template <bool Passing, class T>
__device__ __forceinline__ T fetch(const T* p) {
  if constexpr (Passing) return once(p);
  else return __ldg(p);
}
template <int Bits, bool Passing = false>
__device__ __forceinline__ void take(uint32_t (&w)[Bits], const char* unit, int lane, int j, bool wanted) {
  const Load l = load(Bits, j);
  const char* at = unit + 128 * l.word;
  if (!wanted) return;
  if (l.words == 4) {
    const uint4 v = fetch<Passing>(reinterpret_cast<const uint4*>(at) + lane);
    w[l.word] = v.x, w[l.word + 1] = v.y, w[l.word + 2] = v.z, w[l.word + 3] = v.w;
  } else if (l.words == 2) {
    const uint2 v = fetch<Passing>(reinterpret_cast<const uint2*>(at) + lane);
    w[l.word] = v.x, w[l.word + 1] = v.y;
  } else if (l.words == 1) {
    w[l.word] = fetch<Passing>(reinterpret_cast<const uint32_t*>(at) + lane);
  }
}
template <int Bits>
__device__ __forceinline__ void put(const uint32_t (&w)[Bits], char* unit, int lane) {
  for (int j = 0; j < 4; ++j) {
    const Load l = load(Bits, j);
    for (int i = 0; i < l.words; ++i) reinterpret_cast<uint32_t*>(unit + 128 * l.word)[lane * l.words + i] = w[l.word + i];
  }
}

constexpr uint32_t Empty = twice(0x7f7f);  // models/inkling2/include/inkling2_abi.h: two halves that stand for "nothing here yet"
// 0x7f7f becomes 0x7e00, both are NaNs. MEASURED: the conversion from FP32 makes 0x7fff of every NaN, so this never strikes after it;
// PTX does not promise that (9.7.3: "an unspecified NaN"), so it stays.
__device__ __forceinline__ uint32_t escape(uint32_t word) { return word ^ (__vcmpeq2(word, Empty) & twice(0x017f)); }

// Where the parts of a matrix in the writing order lie, in bytes: codes; for 9 and 8 bits the factors, [block][warp][words][32 lanes] of 4 bytes, a byte for each turn;
// a factor in FP32 for each row, [strip][16]. In the reading order: codes, then [tile][32].
constexpr int64_t codes(const Cut& c, int bits) { return int64_t(c.blocks) * c.strips * c.crew * c.turns * bits * 128; }
__host__ __device__ constexpr int factor_words(int turns) { return (turns + 3) / 4; }
constexpr int64_t factors(const Cut& c, int bits) { return has_factors(bits) ? int64_t(c.blocks) * c.strips * c.crew * factor_words(c.turns) * 128 : 0; }
constexpr int64_t reading_codes(int tiles, int k) { return int64_t(tiles) * k * Tile * 2; }
}  // namespace ink_dense
