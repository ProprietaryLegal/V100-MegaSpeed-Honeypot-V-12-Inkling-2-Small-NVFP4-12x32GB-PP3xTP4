// SPDX-License-Identifier: Apache-2.0
// The sixteen warps of a unit that read weights and multiply. Each has its list of pieces for every half and asks for the next one when the one before has come, before it multiplies
// that, across the ends of tiles, matrices and halves: a piece needs its input to be multiplied, not to be asked for. So a warp has one piece on its way and one in hand: two to go
// on with when the units wait for each other, and never so many that the units' words stand in line behind them (probe/hear.py: with three each a word takes four times as long).
// The one exception: behind the last piece of a strip the next one is asked for when the share is handed in, because its address has to be worked out.
//
// Between two pieces of a strip or tile there is one address to add and nothing to work out: a scheduler has four readers and a clerk and gives out one instruction a tick at the most,
// and the board brings four pieces in 2,200 to 3,200 ticks. A probe gets 876 GB/s from board X, with 400 instructions more a turn 694, with 800 more 369 (probe/crowd.py).
#pragma once
#include "../inkling2_dense/tile.cuh"
#include "finish.cuh"
#include "look.cuh"

namespace {
struct Slot {  // a piece in a lane's registers: of a dense matrix as many words as a weight has bits, 11, 9 or 8, or 9 of an expert
  uint32_t w[11];
  __device__ __forceinline__ void codes(const char* p, int lane) {
#if DRY == 1
    const uint32_t none = blockIdx.y;  // 0, but the compiler does not know it
#pragma unroll
    for (int i = 0; i < 11; ++i) w[i] = none;
    return;
#endif
    const uint4 a = __ldcs(reinterpret_cast<const uint4*>(p) + lane), b = __ldcs(reinterpret_cast<const uint4*>(p + 512) + lane);
    w[0] = a.x, w[1] = a.y, w[2] = a.z, w[3] = a.w, w[4] = b.x, w[5] = b.y, w[6] = b.z, w[7] = b.w;
  }
  __device__ __forceinline__ void dense(const char* p, int bits, int lane) {
    codes(p, lane);
#if DRY == 1
    return;
#endif
    // All words are set in every width: one that some way through the program leaves unset counts as taken from the program's first line on.
    const uint2 c = bits == 11 ? __ldcs(reinterpret_cast<const uint2*>(p + 1024) + lane) : make_uint2(bits == 9 ? __ldcs(reinterpret_cast<const uint32_t*>(p + 1024) + lane) : 0, 0);
    w[8] = c.x, w[9] = c.y, w[10] = bits == 11 ? __ldcs(reinterpret_cast<const uint32_t*>(p + 1280) + lane) : 0;
  }
  template <int Bits>
  __device__ __forceinline__ void dense(const char* p, int lane) {  // where the width is known; words that it does not have keep what they had
    codes(p, lane);
#if DRY == 1
    return;
#endif
    if constexpr (Bits == 9) w[8] = __ldcs(reinterpret_cast<const uint32_t*>(p + 1024) + lane);
    if constexpr (Bits == 11) {
      const uint2 c = __ldcs(reinterpret_cast<const uint2*>(p + 1024) + lane);
      w[8] = c.x, w[9] = c.y, w[10] = __ldcs(reinterpret_cast<const uint32_t*>(p + 1280) + lane);
    }
  }
  template <int Bits>
  __device__ __forceinline__ uint32_t come() const { return w[0] | w[4] | (Bits > 8 ? w[8] : 0) | (Bits > 9 ? w[10] : 0); }  // a word of each of its loads: whoever needs this waits until the piece has come
  __device__ __forceinline__ void slab(const Slab* p, int lane) { codes(reinterpret_cast<const char*>(p), lane), w[8] = DRY == 1 ? w[0] : __ldcs(p->scale + lane); }
};
// A quarter of a dense piece as FP16 numbers: the four words that two tensor steps eat. The numbers are those of inkling2_dense/tile.cuh, in fewer instructions: 8 bits take 16 permutes a piece where that has
// 40 instructions, 9 bits 37 for 53. One has room for one constant, so the other constant stands in a register.
template <int Bits>
struct Opener {
  uint32_t thousand, by;  // 1024 + a code is an FP16 number (open9, open8)
  half2 less;
  __device__ __forceinline__ explicit Opener(uint32_t factor)
      : thousand(Bits == 8 ? 0x64u : 0x64006400u), by(factor * 0x00200020u + 0x20002000u), less(__hmul2(ink_dense::as_half2(by), ink_dense::as_half2(ink_dense::twice(Bits == 9 ? 0xe500 : 0xe480)))) {
    asm volatile("" : "+r"(thousand));
  }
  __device__ __forceinline__ uint32_t times(uint32_t v) const { return ink_dense::as_bits(__hfma2(ink_dense::as_half2(v), ink_dense::as_half2(by), less)); }
  __device__ __forceinline__ void quarter(const uint32_t (&w)[11], int k, uint32_t (&v)[4]) const {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int n = 4 * k + j;  // the pair of numbers
      if constexpr (Bits == 8) {
        v[j] = times(__byte_perm(w[n >> 1], thousand, n & 1 ? 0x4341 : 0x4240));
      } else {
        constexpr uint32_t Nine = 0x01ff01ffu, Seven = 0x007f007fu;
        if (n < 9) {
          v[j] = times((w[n] & Nine) | thousand);
        } else {  // bits 7 and 8 come out of words 7 and 8, two pairs of bits for each of six, and one of each for the seventh
          const int i = n - 9;
          const uint32_t low = w[i] >> 9, high = i < 6 ? w[7 + i / 3] >> (2 + 2 * (i % 3)) : (w[7] >> 8 & 0x00800080u) | (w[8] >> 7 & 0x01000100u);
          v[j] = times((((low & Seven) | (high & ~Seven)) & Nine) | thousand);
        }
      }
    }
  }
};
template <>
struct Opener<11> {
  __device__ __forceinline__ explicit Opener(uint32_t) {}
  __device__ __forceinline__ void quarter(const uint32_t (&w)[11], int k, uint32_t (&v)[4]) const {
    uint32_t all[16];  // what the compiler does not need of it falls away
    ink_dense::open11(w, all);
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] = all[4 * k + j];
  }
};
// C += x times a piece. x: the first packet of the lane's row; packets of one row lie Few apart. A quarter is opened right in front of the two steps that eat it: sixteen registers fewer than all at once.
template <int Bits>
__device__ __forceinline__ void multiply_dense(float (&c)[4], const uint4* x, const Slot& q, uint32_t factor) {
  const Opener<Bits> open(factor);
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    uint32_t v[4];
    open.quarter(q.w, k, v);
#if DRY == 2
    c[0] += float((v[0] ^ v[1] ^ v[2] ^ v[3]) & 255u) * 0.f;
#else
    const uint4 y = x[k * Few];
    mma_few(c, v[0], v[1], y.x, y.y);
    mma_few(c, v[2], v[3], y.z, y.w);
#endif
  }
}
__device__ __forceinline__ void multiply_slab(float (&c)[4], const uint4* x, const Slot& q) {
#if DRY == 2
  c[0] += float((q.w[0] ^ q.w[4] ^ q.w[8]) & 255u) * 0.f;
  return;
#endif
  const uint32_t even = (q.w[8] << 7) & ScaleBits, odd = (q.w[8] >> 1) & ScaleBits;  // groups 0 and 2 have their scales in the halves of one word, 1 and 3 in those of another
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const uint32_t scales = (k >> 1) & 1 ? odd : even;
    if (k < 4) mul8_few<0>(c, x[k * Few], q.w[k], scales);
    else mul8_few<1>(c, x[k * Few], q.w[k], scales);
  }
}

// Asks for a piece to come into the card's second cache (6 MB). It takes no register, and nobody waits for it. What streams past "read once", as all our weights do, does not push it
// out: of 3 MB nearly all is there after 36 MB of others (probe/keep.py).
template <int Most>
__device__ __forceinline__ void into_second_cache(const char* piece, int lane, int bytes = Most) {
#pragma unroll
  for (int at = 0; at < Most; at += 32 * APART)
    if (at + lane * APART < bytes) asm volatile("prefetch.global.L2 [%0];" ::"l"(piece + at + lane * APART));
}
__device__ __forceinline__ void into_second_cache(const Slab* piece, int lane) { into_second_cache<sizeof(Slab)>(reinterpret_cast<const char*>(piece), lane); }
static_assert(EARLY_IN <= 2 && EARLY_LAID <= 2);  // a strip has at least four pieces a reader

// A reader's shares lie in two places in turn. It may write into one again when the one before has been added up: so a fast reader may be a strip ahead of the slowest of its team.
__device__ __forceinline__ void place_free(Shared& s, int reader, int place) { ASLEEP_UNTIL(!now(s.full[place][reader])); }
// A warp leaves its share; true for the last one of the team, which finds all there. A lane has two outputs, `first` and the next but one, for two rows (mma_few, inkling2_experts/fp4.cuh).
// A strip, [row][output 16]: lanes that differ in bit 3 have the sums over the first and over the second 32 inputs of its pieces, so each ends with both outputs of one row.
// A tile, [half of eight outputs][eight outputs][row]: outputs 0, 2, 1, 3 of the half, so whoever adds up has two gates and two ups of a row in one packet, or two pairs of channels.
template <bool Strip>
__device__ __forceinline__ bool hand_in(Shared& s, const Go& g, int reader, const Team& team, float (&c)[4]) {
  const int lane = g.lane, place = team.place;
  place_free(s, reader, place);
  if (!Strip) __syncwarp();  // each lane waits by itself: one that looked later would take the word that lane 0 says below for the old one (`early`, on a processor). A strip's lanes meet in the exchange
  if (Strip) {
    const bool high = lane & 8;
    const float x = (high ? c[1] : c[0]) + volta::swap(high ? c[0] : c[1], 8), y = (high ? c[3] : c[2]) + volta::swap(high ? c[2] : c[3], 8);
    float* to = reinterpret_cast<float*>(s.sum[place][reader]) + ((lane & 2) + (lane >> 3 & 1)) * 16 + (lane >> 2 & 1) * 8 + (lane & 1) + (lane >> 4) * 4;
    to[0] = x, to[2] = y;
  } else {
    float2* to = reinterpret_cast<float2*>(&s.sum[place][reader][lane >> 4][lane & 14]) + (lane & 1);
    to[0] = make_float2(c[0], c[2]), to[2] = make_float2(c[1], c[3]);
  }
#pragma unroll
  for (int i = 0; i < 4; ++i) c[i] = 0.f;
  if (lane == 0) tell(s.full[place][reader], uint8_t(1));
  __syncwarp();
  in_the_block();
  int last = 0;
  if (lane == 0) last = atomicAdd(&s.arrived[place][team.first >> 2], 1) == team.size - 1;
  last = those_unlike(last, 0) != 0;  // a vote, no exchange: that would stand in line behind the pieces of weights
  in_the_block();
  return last;
}
__device__ __forceinline__ void give_back(Shared& s, const Go& g, const Team& team) {
  __syncwarp();
  if (g.lane == 0) tell(s.arrived[team.place][team.first >> 2], 0);
  __syncwarp();
  in_the_block();
  if (g.lane < team.size) tell(s.full[team.place][team.first + g.lane], uint8_t(0));
}

// The dense matrices lie as inkling2_dense_prepare leaves them in 11, 9 or 8 bits, so that nothing is kept twice: strips of 16 outputs, a strip in pieces of 64 inputs. Each half says in
// how many bits it has them: the first layers of the model may have more than the others, and one launch goes through several.
// The attention's half: a unit has two or three of the wide matrix's 237 strips, one after the other, all sixteen readers at one (four or five pieces each); then up to four of the
// out matrix's 288, four readers at one (six pieces each). The order of the wide strips is the order in which they are needed: what the first key head's queries need, what the
// second one's need, the gate. So the first head's attention runs beside the second one's strips, and the gate's strips beside both; the out matrix's pieces begin with the first
// head's half of the gated values. In front of a global layer: its 239 strips, three a unit but for the last one (global::strip). The experts' half: the router, one or two pieces a reader, a
// third of a strip for each unit.
constexpr int DenseLine = 128, MostPiece = 11 * DenseLine;  // bytes: a word of every lane; a piece has as many lines as a weight has bits
constexpr int WideStrips = 237, OutStrips = Hidden / 16, WidePieces = Hidden / 64, OutPieces = Inputs / 64, OutTurns = OutPieces / 2 / 4;
struct WideOrder {
  static constexpr int Q = Inputs / 16 / 2, R = ink::HeadsCard * ink::Rel / 16 / 2, KV = Side / 16 / 2, Sink = ink::AtSink / 16;  // strips of one key head; behind the sink's strip K's and V's
  static constexpr int Pressing = 2 * (2 * KV + Q + R) + 1;  // so many come before the gate's: the attention waits for them
  uint8_t strip[WideStrips + 3];
  constexpr WideOrder() : strip() {
    int n = 0;
    for (int h = 0; h < 2; ++h) {
      for (int i = 0; i < KV; ++i) strip[n++] = Sink + 1 + h * KV + i;
      for (int i = 0; i < KV; ++i) strip[n++] = Sink + 1 + (2 + h) * KV + i;
      for (int i = 0; i < Q; ++i) strip[n++] = ink::AtQ / 16 + h * Q + i;
      for (int i = 0; i < R; ++i) strip[n++] = ink::AtR / 16 + h * R + i;
      if (!h) strip[n++] = Sink;
    }
    for (int i = 0; i < 2 * Q; ++i) strip[n++] = ink::AtGate / 16 + i;
  }
};
static_assert(WideStrips == (ink::AtSink + ink::HeadsCard + 15) / 16 + 2 * (Side / 16) && WideStrips > 2 * Units && WideStrips <= 3 * Units && OutStrips <= Teams * Units);
static_assert(ink::KeyHeadsCard == 2 && ink::HeadsCard <= 16 && ink::AtSink % 16 == 0 && WidePieces == 72 && OutPieces == 24);
static_assert(ink::AtQ == 0 && ink::AtGate == Inputs && ink::AtR == 2 * Inputs && ink::AtSink == ink::AtR + ink::HeadsCard * ink::Rel);
static_assert(WidePieces % Readers == Readers / 2 && UpPieces == WidePieces);  // so a reader's first piece of the next strip or tile is eight further on

// The pieces that a warp has of one strip, in eight bytes. Which strips a warp has in a half of each kind hangs on nothing but its place: the host works it out once (Strips), it lies in the room, and at the
// beginning of a launch every reader takes its own list into shared memory. Worked out anew in every half it took 290 instructions of the program that all halves share (helper `whole`).
struct Stretch {
  uint32_t low, high;
  static constexpr Stretch of(int at, int x, int count, int strip, bool out, bool factor, int line, int turn, int then) {
    return {uint32_t(at) | uint32_t(strip) << 15 | uint32_t(x) << 24 | uint32_t{factor} << 31, uint32_t(line) | uint32_t(count) << 13 | uint32_t{out} << 16 | uint32_t(turn) << 18 | uint32_t(then) << 22};
  }
  __device__ __forceinline__ int at() const { return low & 0x7fff; }              // the first one, counted in pieces of its matrix
  __device__ __forceinline__ int strip() const { return low >> 15 & 0x1ff; }      // of its matrix
  __device__ __forceinline__ int x() const { return low >> 24 & 0x7f; }           // the first one's inputs, in pieces of Shared.x, or of the gated values
  __device__ __forceinline__ bool factor() const { return low >> 31; }            // this warp brings the strip's factors
  __device__ __forceinline__ int count() const { return high >> 13 & 7; }         // how many; 0: the warp has no such strip
  __device__ __forceinline__ bool out() const { return high >> 16 & 1; }          // of the out matrix, the half's second one; the first one is a wide one or the router
  // Where the factor bytes of its pieces lie, for 9 and 8 bits. Behind the codes stand lines of 32 words, a word a lane, a byte for each turn in which inkling2_dense goes through a strip with a crew of
  // warps (tile.cuh): of the wide matrix [block of three strips][strip][crew of 8][3 lines] for nine turns, of the out matrix [block of four][strip][crew of 6] for four. The pieces of a warp here are
  // every second turn of one of the wide crew, or two turns of three of the out matrix's crew: three lines, from line() on, and from byte turn() of each word on every second one. Not of a router's.
  __device__ __forceinline__ int line() const { return high & 0x1fff; }
  __device__ __forceinline__ int turn() const { return high >> 18 & 15; }
  __device__ __forceinline__ int next() const { return high >> 22 & 7; }  // the place in the warp's list of the strip that follows in the half; 0: none does
};
static_assert(sizeof(Stretch) == 8);
struct Factors {  // the bytes in the order of the pieces, the next one lowest
  uint32_t low, high;
  __device__ __forceinline__ Factors(const uint32_t (&f)[3], bool out, int turn) {
    const int shift = 8 * turn;
    const uint32_t a = f[0] >> shift & 0xff00ff, b = f[1] >> shift & 0xff00ff, c = f[2] >> shift & 0xff00ff;
    low = out ? a & 0xff | b << 8 & 0xff00 | c << 16 & 0xff0000 | a << 8 & 0xff000000 : (a | a >> 8) & 0xffff | (b | b >> 8) << 16;
    high = out ? b >> 16 | c >> 8 & 0xff00 : c & 0xff;
  }
  __device__ __forceinline__ uint32_t next() {
    const uint32_t one = low & 0xff;
    low = low >> 8 | high << 24, high >>= 8;
    return one;
  }
};
// A warp's list: in the experts' half the first one, in an attention's half the next ones as far as it has them, in the order in which it reads them. A half in front of a global layer is always the last
// one of a launch: the strips of that layer's matrix, GlobalPlaces of them, take the places of an attention's from AskWide on (ask_first).
enum : int { AskRouter, AskWide, AskOut = AskWide + 3 };
static_assert(AskOut + 1 == StripPlaces && AskWide + GlobalPlaces == AskOut);
__host__ __device__ constexpr int first_strip(int attends) { return attends == 2 ? AskOut : attends ? AskWide : AskRouter; }  // attends: as Half.attends
struct Strips {
  Stretch list[Units][Readers][StripPlaces + GlobalPlaces];
  // From the third to the fourth of the out matrix's six pieces, in the matrix and in the inputs. All others are neighbours there.
  static constexpr int Hop = 48 + 1 - OutTurns, HopX = OutPieces / 2 + 1 - OutTurns;
  // Of a wide matrix, blocks of three strips, [block][nine][strip][eight]: a reader's share, which begins with `piece`. behind: so many pieces behind Shared.x its input begins.
  static constexpr Stretch wide(int strip, int piece, int behind, int then) {
    const int block = strip / 3;
    return Stretch::of((block * 27 + (piece >> 3) * 3 + strip % 3) * 8 + (piece & 7), behind + piece, 4 + (piece < Readers / 2), strip, false, piece == 0, (block * 24 + strip % 3 * 8 + (piece & 7)) * 3, piece >> 3, then);
  }
  static constexpr int beside(int reader, int n) { return (reader + n * (Readers / 2)) & (Readers - 1); }  // from one strip to the next a reader's first piece lies eight further on
  // Of the out matrix: blocks of four, [block][four][strip][six]; the router's strips stand alone, and a unit has a third of one.
  constexpr Strips() : list() {
    const WideOrder order;
    for (int unit = 0; unit < Units; ++unit)
      for (int reader = 0; reader < Readers; ++reader) {
        Stretch *mine = list[unit][reader], *of_global = mine + StripPlaces - AskWide;
        const int strip = unit + (reader >> 2) * Units, last = (WideStrips - 1 - unit) / Units, last_global = (global::Strips - 1 - unit) / Units;  // strip: of the out matrix
        if (unit < RouterUnits) {
          const int piece = unit % Parts * PartPieces + reader;
          mine[AskRouter] = Stretch::of(unit / Parts * UpPieces + piece, piece, 1 + (reader < PartPieces - Readers), unit / Parts, false, reader == 0, 0, 0, 0);
        }
        for (int n = 0; n <= last; ++n) mine[AskWide + n] = wide(order.strip[unit + n * Units], beside(reader, n), 0, n < last ? AskWide + n + 1 : strip < OutStrips ? AskOut : 0);
        for (int n = 0; n <= last_global; ++n) of_global[AskWide + n] = wide(global::strip(unit, n), beside(reader, n), global::strip(unit, n) >= global::Second ? global::Behind : 0, n < last_global ? AskWide + n + 1 : 0);
        if (strip < OutStrips) {
          const int one = reader & 3, x = one * OutTurns;  // three pieces of the twelve that need the first key head's gated values, then three of the other twelve
          mine[AskOut] = Stretch::of((strip >> 2) * 96 + (strip & 3) * 6 + (one >> 1) * 24 + (one & 1) * OutTurns, x, 2 * OutTurns, strip, true, one == 0, (strip >> 2) * 24 + (strip & 3) * 6 + (x >= 6 ? x - 6 : x), x >= 6, 0);
        }
      }
  }
};
static_assert(OutTurns == 3 && int64_t(global::Held) * WidePieces * MostPiece < 1u << 31 && global::Held * WidePieces < 1 << 15 && global::Behind + Readers <= 1 << 7);

struct Hand {  // what a reader takes from half to half
  Slot next;     // the piece that is on its way
  float factor;  // one of the factors of the strip that begins with it
  uint32_t f[3];  // the words with the factor bytes of its pieces there; 0 if a weight has 11 bits
  int place;     // where it hands in the next time
};
__device__ __forceinline__ void ask(const Half& a, const Stretch& u, int lane, Hand& have) {
  const bool out = u.out();
  const int bits = a.bits[out], piece = bits * DenseLine;
  if (u.factor() && lane < 16) have.factor = __ldg(a.factor[out] + u.strip() * 16 + lane);
  const char* codes = a.dense[out];
  const uint32_t* f = reinterpret_cast<const uint32_t*>(codes + (out ? OutStrips * OutPieces : (a.attends == 3 ? global::Held : WideStrips) * WidePieces) * piece) + u.line() * 32 + lane;
  have.f[0] = bits < 10 ? __ldcs(f) : 0, have.f[1] = bits < 10 ? __ldcs(f + 32) : 0, have.f[2] = bits < 10 && u.count() > 4 ? __ldcs(f + 64) : 0;
  have.next.dense(codes + u.at() * piece, bits, lane);
}
// Strip `i` of a reader's list, read anew wherever it is asked for: nothing of it stands in registers while the warp multiplies.
__device__ __forceinline__ Stretch strip_of(const Shared& s, int reader, int i) {
  const uint64_t v = now(s.strips[reader][i]);
  return {uint32_t(v), uint32_t(v >> 32)};
}
// The first piece of half h, if the launch has one and this warp has a piece in it that is known before the routing. Behind an attention's half only an experts' half can stand.
__device__ __forceinline__ void ask_first(const Run& run, Shared& s, int h, int unit, int reader, int lane, Hand& have, bool behind_attention = false) {
  if (h >= run.count) return;
  const Half& a = run.half[h];
  if (!behind_attention && a.attends == 3) {  // the launch's last half: no attention follows, so its strips take the places of one's
    if (lane < GlobalPlaces) s.strips[reader][AskWide + lane] = __ldg(&run.room->strips[unit][reader][StripPlaces + lane]);
    __syncwarp();
  }
  if (const Stretch u = strip_of(s, reader, behind_attention ? AskRouter : first_strip(a.attends)); u.count()) ask(a, u, lane, have);
}

struct Turn {  // a strip as its loop wants it
  const char* p;      // its first piece
  const uint4* x;     // and that one's inputs: the first packet of the lane's row, packets of one row lie Few apart
  int near, x_near;   // from one piece to the next
  int hop, x_hop;     // of the out matrix: so much further from the third to the fourth
  int count;
  uint32_t gates;     // with so many left it waits
};
// The pieces of a strip: C += x times each of them. One is on its way while the one in the hand is opened and multiplied, in two places in turn, so nothing is copied. A copy costs more than its instruction,
// because it waits for the piece that is on its way: where the compiler put one of the eleven in front of the multiplying, a layer took 2.2 us more (s16-t1, 2026-12-26).
template <int Bits>
__device__ __forceinline__ void pieces(const Run& run, Shared& s, const Go& g, Hand& have, Factors& factors, Turn t, float (&c)[4]) {
  const uint32_t nought = now(s.none);  // which the compiler does not know
  Slot other{};
  auto turn = [&](const Slot& had, Slot& next) {
    const bool hop = t.hop && t.count == OutTurns + 1;
    t.p += t.near;
    if (hop) t.p += t.hop;
    // The next one is not asked for before the piece in the hand has come: the compiler counts what is on its way for both places together, and the opening would wait for the next one too. So the address
    // hangs on the piece, by nought, and so does the factor: what only the question needs would be worked out behind the branch, and then the opening would wait again.
    const uint32_t come = had.come<Bits>() & nought;
    t.p += come;
    if (t.count > 1) next.dense<Bits>(t.p, g.lane);
    if (t.gates >> t.count & 1) {
      const int which = !t.hop ? 0 : t.count == OutTurns ? 2 : 1, half = now(s.at[g.warp]);
      if (which == 1) MARK(4);
      ASLEEP_UNTIL(now(s.there[which]) >= Clerks * ((which ? half / 2 : half) + 1));
      if (which) MARK(4 + which);
    }
    multiply_dense<Bits>(c, t.x, had, factors.next() + come);
    t.x += t.x_near;
    if (hop) t.x += t.x_hop;
    return --t.count == 0;
  };
#pragma unroll 1
  while (true) {
    if (turn(have.next, other)) break;
    if (turn(other, have.next)) break;
  }
}

__device__ __forceinline__ void read_dense(const Run& run, const Half& a, Shared& s, const Go& g, Hand& have) {
  const int lane = g.lane, reader = g.warp - Clerks;
  float c[4] = {};
  int i = first_strip(a.attends);
  Stretch here = strip_of(s, reader, i);
  if (!here.count()) {  // nothing of the router, or of an out matrix that stands alone
    if (a.attends) ask_first(run, s, g.h + 1, g.unit, reader, lane, have, true);
    return;
  }
#pragma unroll 1
  for (;;) {
    const bool out = here.out(), first = i <= AskWide;  // the first ones wait for the half's input
    const int bits = a.bits[out], piece = bits * DenseLine;
    const char* p = a.dense[out] + here.at() * piece;
    const uint4* x = (out ? &s.attention.gated[0] : &s.x[0]) + (here.x() * 8 + (lane & 8) / 2) * Few + (lane & 3);  // of a piece's inputs: lanes with bit 3 hold the second 32; rows 4 to 7 of a tensor step repeat 0 to 3
    if (here.factor()) {
      place_free(s, reader, have.place);  // the strip before the last one may still be waiting for its factors
      if (lane < 16) s.factor[have.place][out ? reader >> 2 : 0][lane] = have.factor;
    }
    const int near = (out ? 1 : a.attends ? 6 * 8 : Readers) * piece, x_near = (out ? 1 : Readers) * 8 * Few;
    // Before it waits, for the half's input or for the gated values, it sends for more than its registers hold.
    const int upto = out ? 2 + EARLY_OUT : i == AskWide ? 2 + (EARLY_LAID != EARLY_IN && a.attends == 3 ? EARLY_LAID : EARLY_IN) : 0;
#pragma unroll 1
    for (int i = 2; i < upto; ++i) into_second_cache<MostPiece>(p + i * near + (out && i >= OutTurns ? (Strips::Hop - 1) * piece : 0), lane, piece);
    Factors factors(have.f, out, here.turn());
    have.f[0] = have.f[1] = have.f[2] = 0;  // so they do not stand in registers until the next strip
    const uint32_t gates = uint32_t{first || out} << here.count() | uint32_t{out} << OutTurns;  // with so many left it waits: for the half's input, or the gated values of one key head and of the other
    const Turn turn{p, x, near, x_near, out ? (Strips::Hop - 1) * piece : 0, out ? (Strips::HopX - 1) * 8 * Few : 0, here.count(), gates};
    if (bits == 8) pieces<8>(run, s, g, have, factors, turn, c);
    else if (bits == 9) pieces<9>(run, s, g, have, factors, turn, c);
    else pieces<11>(run, s, g, have, factors, turn, c);
    const int none = now(s.none);  // 0, which the compiler does not know
    Go me;
    me.look(s);
    const Stretch was = strip_of(s, reader + none, i);
    const Team team = was.out() ? Team{(reader + none) & ~3, 4, have.place} : Team{0, Readers, have.place};
    const bool last = hand_in<true>(s, me, reader, team, c);
    const int then = was.next();
    if (then) here = strip_of(s, reader, then), ask(a, here, lane, have);
    else if (a.attends) ask_first(run, s, me.h + 1, me.unit, reader, lane, have, true);
    ADDS(!a.attends ? 8 : was.out() ? 20 : 8 + 4 * (i - AskWide));
    if (last) finish_dense(run, a, s, me, team, a.attends ? was.out() : 2, was.strip(), me.unit % Parts), give_back(s, me, team);
    if (last && !a.attends && lane == 0) tell(s.routed, me.h + 1);
#if TRACE == 4
    if (last) ADDED(3);
#endif
    have.place ^= 1;
#ifdef TRACE
    if (i <= AskWide) MARK(1);
    if (i == AskWide + 1) MARK(3);
#endif
    if (!then) break;
    i = then;
  }
  MARK(2);
}

// The experts, all sixteen readers of a unit at one tile. The first multiply's tiles of all experts go round the units, beginning with those that had nothing of the router. Then come
// the second multiply's 144, each for all experts, so that the sum over a row's eight experts happens in the tensor cores: 64 units have two; the sixteen with one are among those
// that may have had a tile more of the first.
constexpr int OneDown = Units - (DownTiles - Units);  // so many units have one tile of the second multiply
__device__ __forceinline__ void read_experts(const Run& run, const Half& a, Shared& s, const Go& g, Hand& have) {
  const int lane = g.lane, reader = g.warp - Clerks, row = lane & 3, turn = (g.unit + Units - RouterUnits) % Units;
  have.f[0] = have.f[1] = have.f[2] = 0;  // of the router, which has none: three registers less in what follows
  ASLEEP_UNTIL(now(s.table_there) == g.h + 1);
  WATCHED(now(s.table_there) == g.h + 1);
  MARK(3);
  const int groups = WITHIN(s.groups, MostRoutes + 1), ups = groups * UpTiles, downs = groups * DownPieces;  // tiles of the first multiply, pieces of a tile of the second
  auto expert = [&](int d) -> const Expert& { return a.experts[WITHIN(s.experts.expert[d], ink::Experts)]; };
  auto down = [&](int tile, int k) {  // piece k of a tile of the second multiply: nine for each expert
    const int d = k * 57 >> 9;        // k / 9 for k < 512
    return &expert(d).down[tile][k - 9 * d];
  };
  static_assert(DownPieces == 9 && MostRoutes * DownPieces < 512);
  float c[4] = {};
#if TRACE == 2
  int t = 0;
#endif
  int first = reader;  // this reader's first piece of the tile
  have.next.slab(&expert(turn / UpTiles).up[turn % UpTiles][first], lane);
#pragma unroll 1
  for (int n = turn; n < ups; n += Units) {  // at least eight experts, so everybody has one of these
    const int d = n / UpTiles, tile = n - d * UpTiles;
    const Slab* p = &expert(d).up[tile][first];
    const uint4* x = s.x + first * 8 * Few + row;
#pragma unroll 1
    for (int left = 4 + (first < UpPieces - 4 * Readers); left; --left) {
      const Slot had = have.next;
      p += Readers;
      if (left > 1) have.next.slab(p, lane);
#if TRACE == 2
      if (t < 8) HELD(16 + t, had);
#endif
      multiply_slab(c, x, had);
      x += Readers * 8 * Few;
#if TRACE == 2
      if (t < 8) MARK(8 + t);
      ++t;
#endif
    }
    const Team team{0, Readers, have.place};
    const bool last = hand_in<false>(s, g, reader, team, c);
    const int m = n + Units;
    first = m < ups ? (first + UpPieces % Readers) & (Readers - 1) : reader;
    have.next.slab(m < ups ? &expert(m / UpTiles).up[m % UpTiles][first] : down(turn, reader), lane);
    ADDS(n < Units ? 12 : 16);
    if (last) finish_up(run, s, g, team, d, tile), give_back(s, g, team);
#if TRACE == 4
    if (last) ADDED(3);
#endif
    have.place ^= 1;
#ifdef TRACE
    if (n < Units) MARK(4);
#endif
  }
  MARK(5);
#pragma unroll 1
  for (int second = 0; second <= (turn >= OneDown); ++second) {
    const int tile = turn + second * (Units - OneDown);
#pragma unroll 1
    for (int k = first; k < downs; k += Readers) {
      const int d = k * 57 >> 9, from = s.experts.first[d];
      const uint32_t mask = s.experts.mask[d], need = ((1u << __popc(mask)) - 1u) << from;
      const int route = WITHIN(from + __popc(mask & ((1u << row) - 1u)), MostRoutes);
      const uint4* x = mask >> row & 1 ? s.experts.act + (route >> 2) * FourRoutes + (route & 3) + (k - 9 * d) * 8 * Few : s.experts.zero + row;
      const Slot had = have.next;
      if (k + Readers < downs) have.next.slab(down(tile, k + Readers), lane);
      ASLEEP_UNTIL((now(s.act_there) & need) == need);
      multiply_slab(c, x, had);
    }
    const Team team{0, Readers, have.place};
    const bool last = hand_in<false>(s, g, reader, team, c);
    first = (reader - downs) & (Readers - 1);
    if (!second && turn >= OneDown) have.next.slab(down(tile + Units - OneDown, first), lane);
    else ask_first(run, s, g.h + 1, g.unit, reader, lane, have);
    ADDS(20);
    if (last) finish_down(run, a, s, g, team, tile), give_back(s, g, team);
#if TRACE == 4
    if (last) ADDED(3);
#endif
    have.place ^= 1;
  }
  MARK(7);
}
}  // namespace
