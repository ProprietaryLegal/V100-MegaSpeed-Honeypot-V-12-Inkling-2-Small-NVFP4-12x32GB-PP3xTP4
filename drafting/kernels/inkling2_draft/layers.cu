// SPDX-License-Identifier: Apache-2.0
// The drafter's five layers in one launch: from the certain token and the rows of the store that wait to the block's rows behind the last norm. Seventy-two blocks of threads stay from the
// first product to the last and hear from each other and from the three other cards six times a layer.
//
// WHY ONE LAUNCH. A layer had eight, and stood 70 us above the time its weights take to read: between two launches the card runs empty and fills again. The eight-card build won 8 us with every
// border taken out of a drafter layer (v41attend5). WHY FOUR BITS. A wrong guess costs a guess, never a word, and the guesses stand as often as with the maker's weights (README.md): 44 MB a
// layer instead of 114.
//
// WHO DOES WHAT. Everything divides by 72, a share: 64 channels of the state, 64 hidden units of the MLP (64 rows of gate and of up), a part of the keys in the attention. The four products of a
// layer (wide: q, k, v of the block and k, v of the rows that wait; out; gate_up; down) are one loop: a share owns whole strips of 16 rows of W, so no sum crosses a block of threads; a strip's
// crew of warps shares its inputs. The inputs come in rounds of 768 while the weights stream: nobody waits for all 74 KB of them.
//
// WORDS. The lowest bit of every 32-bit word that goes from block to block or from card to card tells which use of its place it belongs to: it changes from one use to the next. So a word shows
// by itself whether it has come: no fence, no flag, nothing to empty. An old word cannot be taken for a new one, since nobody is ever two uses ahead: a place is written again only by one who has
// heard from everybody who came after its last use. The bit costs a number at most its last place. A launch that only takes rows in has nobody from whom its writers would hear: there every layer has a
// place of its own, written once a launch. With one place for all five, a writer can replace a layer's keys before a slower reader has used them.
//
// `gridDim.x` = 18: one device plays all four cards. Four launches of 72 blocks would never stand on it side by side, and they wait for each other; so a block takes four shares in turn.
//
// After dense.cu, attend.cu, join.cu and begin.cu, our own, and the order of asking and waiting of v41attend5 (Apache-2.0).
#include "inkling2_draft.h"

#include "../../../models/inkling2/include/inkling2_kv8.h"
#include "mma.cuh"
#include "wire.cuh"

#ifndef AHEAD  // turns of weights that are on their way to a warp
#define AHEAD 2
#endif
#ifndef READ  // the kind of load
#define READ 1
#endif

namespace {
using namespace wire;
namespace kv8 = ink::kv8;
constexpr int Rows = ink::Rows, Packets = ink::Hidden / 8, Head = ink::Head, Layers = InkMixes - 1, SeesAll = 2, Sides = ink::KeyHeadsCard, Share = ink::HeadsCard / Sides, Queue = ink::HeadsCard * Head / 8;
constexpr int Shares = InkDraftShares, WideShares = 64, Channels = ink::Hidden / Shares, Most = 4, Warps = 24, Threads = Warps * 32, Strip = 16, Units = 12, Round = Units * 8, Squares = 2 * Shares;
constexpr int Tile = 64, Chunks = Head / 8, Own = 2 * Rows, Window = ink::Reach, Pieces = Tile * Chunks, WidePackets = InkDraftWide / 8, Merges = 48;
constexpr float Scale = 1.4426950408889634f * 0.08838834764831845f;  // log2(e) / sqrt(128): a score is the exponent of two
constexpr float Nothing = -1.e5f;                                    // below every score, those of keys that must not be seen included
constexpr uint32_t One = 0x3c00u, Dark = 0xfbffu;                    // 1 and -65504 as FP16
static_assert(Channels == 64 && Rows * Round == Threads && ink::Ring % Tile == 0 && ink::Ring - Window >= Tile);
enum Kind { Wide, Out, Up, Down };

// -- the attention's measures ---------------------------------------------------------------------

template <bool Far>
struct Cut {
  static constexpr int Lines = Far ? 8 : 4;  // rows of the block a share works for
  static constexpr int Groups = Sides * Rows / Lines, Splits = Shares / Groups, Queries = Lines * Share;
};
constexpr int Scorers = Cut<false>::Queries / 8, Adders = 2 * Scorers;  // of the layers with a ring
static_assert(Cut<false>::Splits == 1 + ink::Ring / Tile && Scorers + Adders <= Warps && 2 * Pieces <= 3 * Threads);

template <bool Far>
struct Parts {  // what the splits of the keys leave for each other
  uint4 mean[Cut<Far>::Groups][Cut<Far>::Splits][Cut<Far>::Queries][Chunks];
  uint2 mass[Cut<Far>::Groups][Cut<Far>::Splits][Cut<Far>::Queries];  // the largest score, the sum of 2^(score - largest)
};
struct Room {                       // on every card; all zeros at the start
  uint32_t begun[2], done, pad[53], missed[Shares];  // launches with a block so far, and of rows alone; the blocks of this launch that are done; for which word each of them has waited in vain
  uint4 mail[2][Cards][Rows][Packets];  // the four cards' parts, [0] behind out, [1] behind down (replay.cu reads the two first lines)
  uint4 x[2][Rows][Packets];        // the state times the next norm's weights: [0] for the MLP, [1] for the attention
  uint4 square[2][Shares][2];       // a share's part of the eight rows' squares
  uint4 act[Rows][Packets], att[Rows][Queue], wide[1 + Layers][Rows][WidePackets];  // wide[1 + layer]: of a launch that only takes rows in
  Parts<false> near;
  Parts<true> far;
};
// A share's keys and queries in shared memory. A unit serves the 16 bytes of eight neighbouring lanes in as many clocks as there are different places among them that are the same modulo 128 bytes (MEASURED,
// ../../../prefill/kernels/inkling2_read_attend). So the lines have 65 and 49 pieces, and a key, and its eight numbers of V number `chunk`, stand where these say: whoever puts them down and whoever
// reads them, a row of the tile or a column of it, asks eight different banks. Without it a load of V took four times as long, one of K twice.
__device__ __forceinline__ constexpr int key_at(int key) { return key ^ (key >> 1 & 4); }
__device__ __forceinline__ constexpr int chunk_at(int key, int chunk) { return chunk ^ chunk >> 3 ^ (key & 1) ^ (key & 2) << 1; }
template <bool Far>
struct Keys {
  static constexpr int Queries = Cut<false>::Queries;
  uint4 q[Chunks][Queries + 1];
  union {
    uint4 k[Chunks][Tile + 1];
    half mean[Queries][Head];
  };
  uint4 v[Tile][Chunks];
  half p[Queries][Tile + 4];
  float2 mass[Queries];
};
template <>
struct Keys<true> {  // far.cuh
  static constexpr int Queries = Cut<true>::Queries;
  uint4 q[Chunks][Queries + 1];
  union {
    struct {
      uint4 k[Chunks][Tile + 1], v[Tile][Chunks];
    };
    uint4 mean[2][Queries][Chunks];  // of the two halves of the keys
  };
  half p[2][Queries][Tile / 2 + 8];
  float kept[2][Queries], mass[2][Queries];
  const char* from[2];             // the first tile of K, and of V
  int low, seen, count;            // the first old place that is seen, and how many from there on; the rows that wait
  int first, tiles;                // the first old tile of this split; so many there are
  __device__ __forceinline__ bool old_seen(int place) const { return unsigned(place - low) < unsigned(seen); }
};
struct Order {  // what the launch has to do, the same for all its blocks: kept where it costs no register between two uses
  uint32_t uses;  // of a place that is written once a layer, before this launch
  int slot, pos, from, count, last, token;
  bool made;      // a block is made; otherwise rows that wait enter the memory, nothing else
};
struct Shared {
  union {
    struct {
      uint4 x[2][Rows][Round + 1];  // the round at work and the next one
      float part[Warps][Rows][Strip];
    };
    Keys<false> near;
    Keys<true> far;
  };
  float4 state[Most][Rows][Channels / 4];
  float scale[8][Strip], weight[Most][Channels];
  float4 sum[(Squares + 31) / 32][2];
  Order todo;
  Room* own;        // this card's
  uint32_t* live;   // of the block: a launch that has given up takes it back
  int64_t until;
  int step, share;  // where the block of threads is, while the attention needs every register
  uint32_t missed;  // the first wait in vain: a Word, the step above it
};
static_assert(sizeof(Shared) <= 64 * 1024);

// -- words ----------------------------------------------------------------------------------------

__device__ __forceinline__ uint32_t tag_of(uint32_t use) { return ~use & 1u; }  // use 0 does not look like the zeros of the start
__device__ __forceinline__ uint32_t mark(uint32_t v, uint32_t tag) { return (v & ~1u) | tag; }
__device__ __forceinline__ uint4 mark(uint4 v, uint32_t tag) { return make_uint4(mark(v.x, tag), mark(v.y, tag), mark(v.z, tag), mark(v.w, tag)); }
__device__ __forceinline__ bool stale(uint4 v, uint32_t tag, uint32_t mask = 1u) { return BREAK != 52 && (((v.x ^ tag) | (v.y ^ tag) | (v.z ^ tag) | (v.w ^ tag)) & mask); }
__device__ __forceinline__ bool stale(uint2 v, uint32_t tag) { return BREAK != 52 && (((v.x ^ tag) | (v.y ^ tag)) & 1u); }
__device__ __forceinline__ uint2 fresh(const uint2* p) {
  uint2 v;
  asm volatile("ld.volatile.global.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ void post(uint2* p, uint2 v) { asm volatile("st.volatile.global.v2.u32 [%0], {%1,%2};" : : "l"(p), "r"(v.x), "r"(v.y) : "memory"); }
using wire::fresh;
using wire::post;

// All waits of a launch have one end. Whoever comes to it notes that and goes on: everybody comes to it soon, and nobody believes a launch that has noted it.
enum Word { None, Input, Size, Mail, Query, Key, Mass, Mean };
__device__ __forceinline__ bool spent(Shared& s, Word what) {
  if (clock64() < s.until) return false;
  if (!s.missed) s.missed = what | s.step << 4;
  return true;
}
template <class T>
__device__ __forceinline__ T await(Shared& s, const T* p, uint32_t tag, Word what) {
  T v = fresh(p);
  while (stale(v, tag) && !spent(s, what)) v = fresh(p);
  return v;
}

// The thread's and the block's number, read again wherever they are asked for: what the compiler sees in the loop over the phases as the same each time, it would compute once before the loop, for all
// phases, and keep on the stack (27 numbers a thread; found in v41attend5).
__device__ __forceinline__ int own_thread() {
  int t;
  asm volatile("mov.u32 %0, %%tid.x;" : "=r"(t));
  return t;
}
__device__ __forceinline__ int own_block() {
  int b;
  asm volatile("mov.u32 %0, %%ctaid.x;" : "=r"(b));
  return b;
}

// What was put into shared memory comes back as a number the compiler knows nothing about: it is not kept in a register beside it.
__device__ __forceinline__ int again(const int& n) { return *const_cast<const volatile int*>(&n); }

__device__ __forceinline__ uint4 none() { return make_uint4(0, 0, 0, 0); }
template <class T, class P> __device__ __forceinline__ const T& as(const P* p) { return *reinterpret_cast<const T*>(p); }
__device__ __forceinline__ uint4 rounded(float4 lo, float4 hi) { return make_uint4(halves(lo.x, lo.y), halves(lo.z, lo.w), halves(hi.x, hi.y), halves(hi.z, hi.w)); }
__device__ __forceinline__ float4 low(uint4 v) {
  const float2 a = floats(v.x), b = floats(v.y);
  return make_float4(a.x, a.y, b.x, b.y);
}
__device__ __forceinline__ float4 high(uint4 v) { return low(make_uint4(v.z, v.w, 0, 0)); }
__device__ __forceinline__ float4 plus(float4 a, float4 b) { return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w); }
__device__ __forceinline__ float4 times(float4 a, float4 b) { return make_float4(a.x * b.x, a.y * b.y, a.z * b.z, a.w * b.w); }
__device__ __forceinline__ float4 times(float4 a, float b) { return make_float4(a.x * b, a.y * b, a.z * b, a.w * b); }

// Where a layer's queries, keys and values stand, and which use of the place it is.
__device__ __forceinline__ int wide_place(const Shared& s, int layer) { return s.todo.made ? 0 : BREAK == 62 ? 1 : 1 + layer; }
__device__ __forceinline__ uint32_t wide_tag(const Shared& s, int layer) { return tag_of(s.todo.made || BREAK == 62 ? s.todo.uses + layer : s.todo.uses / Layers); }

// -- the products ---------------------------------------------------------------------------------

// W in 4 bits (few.py). A turn of a warp: 16 rows by 64 inputs, a lane has 32 neighbours of one row, 16 bytes: row strip_row(lane) of the strip, lanes with bit 3 the second half of the inputs. Of
// a word the halves hold neighbouring inputs, four of each, the first pair lowest. A code c is worth (c - 7.5) f, f = (1 + m / 32) 2^(e - 7) a byte for the 32, e above m; the row's own factor
// comes in FP32 at the end. [share][turn][24 warps][32 lanes][16 bytes]; the bytes f: [share][four turns][24 warps][32 lanes].
struct Work {
  const uint4 *code, *x, *square;  // square: null, or x still waits for its norm
  const uint32_t* factor;
  const float *scale, *weight;     // weight: null, or 64 numbers of the norm that follows
  int packets, strips, crew, turns, rounds;
  uint32_t tag, mask;              // mask 0: plain rows, nobody has to be waited for
};

__device__ __forceinline__ const uint4* waiting(const InkDraftLayers& a, const Shared& s, int mix, int row) {  // a row of the store
  return reinterpret_cast<const uint4*>(static_cast<const char*>(a.store) + s.todo.slot * a.store_bytes) + (mix * Rows + row) * Packets;
}
__device__ __forceinline__ half* memory(const InkDraftLayer& l, const Shared& s) { return reinterpret_cast<half*>(static_cast<char*>(l.kv) + s.todo.slot * l.slot_bytes); }

__device__ __forceinline__ Work work_of(const InkDraftLayers& a, const Shared& s, int layer, int kind, int share) {
  const InkDraftLayer& l = a.layer[layer];
  const Room& r = *s.own;
  const bool context = kind == Wide && share >= WideShares;
  const InkDraftProduct& p = context ? l.context : l.product[kind];
  const int n = context ? share - WideShares : share, two = context ? 2 : kind == Wide ? 1 : kind == Up ? 3 : 2;  // log2 of the strips: no number has to be divided by another
  Work w;
  w.strips = 1 << two, w.crew = Warps >> two, w.rounds = kind == Out ? Queue / Round : Packets / Round, w.turns = w.rounds << (two - 1);
  w.code = static_cast<const uint4*>(p.code) + size_t(n * w.turns) * Threads, w.factor = static_cast<const uint32_t*>(p.factor) + n * ((w.turns + 3) / 4) * Threads;
  w.scale = p.scale + n * w.strips * Strip;
  w.x = context ? waiting(a, s, layer, 0) : kind == Wide ? r.x[1][0] : kind == Out ? r.att[0] : kind == Up ? r.x[0][0] : r.act[0];
  w.square = kind == Up ? r.square[0][0] : kind == Wide && !context ? r.square[1][0] : nullptr;
  w.weight = kind == Out ? l.mlp_norm + share * Channels : kind == Down ? l.next_norm + share * Channels : nullptr;
  w.packets = kind == Out ? Queue : Packets;
  w.tag = tag_of(kind == Wide ? layer : s.todo.uses + layer), w.mask = !context;
  return w;
}

__device__ __forceinline__ uint4 stream(const uint4* p) {
#if READ == 0
  return __ldg(p);
#elif READ == 1
  return __ldcs(p);
#elif READ == 2
  return __ldcg(p);
#else
  uint4 v;
  asm("ld.global.nc.L1::evict_first.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
#endif
}

__device__ __forceinline__ uint32_t open(uint32_t word, half2 by, half2 less) {  // a pair of codes in bits 6 to 9 of the halves: 1 + (c + 0.5) / 16 with an exponent before it, times 16 f, less 24 f: exact
  uint32_t v;
  asm("lop3.b32 %0, %1, 0x03c003c0, 0x3c203c20, 0xea;" : "=r"(v) : "r"(word));
  const half2 r = __hfma2(*reinterpret_cast<const half2*>(&v), by, less);
  return *reinterpret_cast<const uint32_t*>(&r);
}

// Leaves the crews' partial sums, the rows' factors, the squares of x and the next norm's weights in shared memory, behind a barrier.
__device__ __forceinline__ void multiply(const Work& m, Shared& s, int local) {
  const int t = own_thread(), lane = t & 31, warp = t >> 5, strip = warp * m.strips / Warps, member = warp - strip * m.crew;
  const int row = (lane & 3) + (lane >> 4) * 4, at = member * 8 + (lane & 8) / 2, each = m.strips >> 1;
  const uint4* w = m.code + t;
  uint4 ring[AHEAD];
#pragma unroll
  for (int n = 0; n < AHEAD; ++n) ring[n] = stream(w + n * Threads);
  const uint32_t* f = m.factor + t;
  uint32_t factor = __ldg(f), later = m.turns > 4 ? __ldg(f + Threads) : 0u;
  const float scale = member == 0 && lane < Strip ? __ldg(m.scale + strip * Strip + lane) : 0.f, weight = m.weight && t < Channels ? __ldg(m.weight + t) : 0.f;
  const uint4* from = m.x + (t / Round) * m.packets + t % Round;
  uint4 next = fresh(from);
  float c[8] = {};
  int turn = 0;
#pragma unroll 1
  for (int j = 0; j < m.rounds; ++j) {
    while (stale(next, m.tag, m.mask) && !spent(s, Input)) next = fresh(from);
    s.x[j & 1][t / Round][t % Round] = next;
    from += Round;
    if (j + 1 < m.rounds) next = fresh(from);  // the next round is on its way while this one is multiplied
    __syncthreads();
#pragma unroll 1
    for (int i = 0; i < each; ++i) {
      const uint4* x = &s.x[j & 1][row][at + i * m.crew * 8];
      const uint4 code = ring[0];
#pragma unroll
      for (int n = 0; n + 1 < AHEAD; ++n) ring[n] = ring[n + 1];
      if (turn + AHEAD < m.turns - (BREAK == 53)) ring[AHEAD - 1] = stream(w + (turn + AHEAD) * Threads);
      const uint32_t by_ = (factor & 0xffu) * 0x00200020u + 0x30003000u;
      const half2 by = *reinterpret_cast<const half2*>(&by_), less = __hmul2(by, __floats2half2_rn(-1.5f, -1.5f));
      const uint32_t word[4] = {code.x, code.y, code.z, code.w};
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const uint4 v = x[k];
        INK_MMA_COLS(c, v.x, v.y, open(word[k] << 6, by, less), open(word[k] << 2, by, less));
        INK_MMA_COLS(c, v.z, v.w, open(word[k] >> 2, by, less), open(word[k] >> 6, by, less));
      }
      factor >>= BREAK == 54 ? 0 : 8;
      if ((++turn & 3) == 0) {
        factor = later;
        if (turn + 4 < m.turns) later = __ldg(f + (turn / 4 + 1) * Threads);
      }
    }
  }
  if (m.square) {  // of every row: 72 parts, four rows a word, always added in the same order
    next = t < Squares ? await(s, m.square + t, m.tag, Size) : none();
    float4 q = make_float4(__uint_as_float(next.x), __uint_as_float(next.y), __uint_as_float(next.z), __uint_as_float(next.w));
    if (BREAK == 56 && t < 16) q = float4{};
#pragma unroll
    for (int apart = 16; apart > 1; apart >>= 1) q = plus(q, make_float4(wire::swap(q.x, apart), wire::swap(q.y, apart), wire::swap(q.z, apart), wire::swap(q.w, apart)));
    if (t < Squares && lane < 2) s.sum[warp][lane] = q;
  }
  // The two halves of the inputs lie eight lanes apart.
#pragma unroll
  for (int j = 0; j < 8; ++j) c[j] += BREAK == 55 ? 0.f : wire::swap(c[j], 8);
  if (!(lane & 8)) {
    const int r = (lane & 1) + (lane >> 4) * 4, column = ((lane >> 2) & 1) * 8 + (lane & 2);
#pragma unroll
    for (int j = 0; j < 4; ++j) reinterpret_cast<float2&>(s.part[warp][r + (j & 1) * 2][column + (j >> 1) * 4]) = make_float2(c[2 * j], c[2 * j + 1]);
  }
  if (member == 0 && lane < Strip) s.scale[strip][lane] = scale;
  if (m.weight && t < Channels) s.weight[local][t] = weight;
  __syncthreads();
}

// 1 / the size of a row, for whoever has the row.
__device__ __forceinline__ float inverse_of(const Shared& s, int row) {
  float sum = 0.f;
#pragma unroll
  for (int w = 0; w < (Squares + 31) / 32; ++w) sum += reinterpret_cast<const float*>(&s.sum[w][row >> 2])[row & 3];
  return volta::rsqrt(sum * (1.f / ink::Hidden) + 1e-6f);
}

// Eight neighbouring outputs of a row: the crew's sums in the order of its members.
__device__ __forceinline__ void eight(const Shared& s, int crew, int strip, int half_, int row, float by, float4& lo, float4& hi) {
  lo = hi = float4{};
#pragma unroll 1
  for (int m = 0; m < crew; ++m) {
    const float4* p = reinterpret_cast<const float4*>(s.part[strip * crew + m][row]) + half_ * 2;
    lo = plus(lo, p[0]), hi = plus(hi, p[1]);
  }
  const float4* f = reinterpret_cast<const float4*>(s.scale[strip]) + half_ * 2;
  lo = times(times(lo, f[0]), by), hi = times(times(hi, f[1]), by);
}
__device__ __forceinline__ float gated(float g, float u) { return g * u / (1.f + expf(-g)); }

__device__ __forceinline__ void tell(const InkDraftLayers& a, const Shared& s, const Work& m, int kind, int share, int layer) {
  Room& r = *s.own;
  const int t = own_thread(), eights = kind == Up ? 8 : m.strips * 2;
  if (t >= Rows * eights) return;
  const int row = t / eights, e = t % eights;
  const float by = m.square ? inverse_of(s, row) : 1.f;
  float4 lo, hi;
  eight(s, m.crew, (e >> 1) + (BREAK == 61 && kind == Up ? 4 : 0), e & 1, row, by, lo, hi);
  if (kind == Up) {
    float4 ulo, uhi;
    eight(s, m.crew, (e >> 1) + (BREAK == 61 ? 0 : 4), e & 1, row, by, ulo, uhi);
    lo = make_float4(gated(lo.x, ulo.x), gated(lo.y, ulo.y), gated(lo.z, ulo.z), gated(lo.w, ulo.w));
    hi = make_float4(gated(hi.x, uhi.x), gated(hi.y, uhi.y), gated(hi.z, uhi.z), gated(hi.w, uhi.w));
  }
  const uint4 y = mark(rounded(lo, hi), kind == Wide ? wide_tag(s, layer) : tag_of(s.todo.uses + layer));
  if (kind == Wide) {
    post(&r.wide[wide_place(s, layer)][row][share < WideShares ? share * 4 + e : InkDraftContextK / 8 + (share - WideShares) * 8 + e], y);
  } else if (kind == Up) {
    post(&r.act[row][share * 8 + e], y);
  } else {
#pragma unroll
    for (int c = 0; c < Cards; ++c)
      if (BREAK != 51 || c == a.card || share != 5) post(&static_cast<Room*>(a.room[c])->mail[kind == Down][a.card][row][share * 8 + e], y);
  }
}

// -- the state ------------------------------------------------------------------------------------

// Sixty-four threads have the 64 channels of eight rows. The state goes out times the next norm's weights, not yet divided by its size: the squares go beside it, and whoever multiplies divides.
__device__ __forceinline__ void tell_state(Room& r, int which, int share, float4 lo, float4 hi, float4 wlo, float4 whi, uint32_t tag) {
  const int t = own_thread(), row = t >> 3, e = t & 7;
  post(&r.x[which][row][share * 8 + e], mark(rounded(times(lo, wlo), times(hi, whi)), tag));
  float square = lo.x * lo.x + lo.y * lo.y + lo.z * lo.z + lo.w * lo.w + (hi.x * hi.x + hi.y * hi.y + hi.z * hi.z + hi.w * hi.w);
#pragma unroll
  for (int apart = 4; apart; apart >>= 1) square += wire::swap(square, apart);
  if (!e) post(reinterpret_cast<uint32_t*>(r.square[which][share]) + row, mark(__float_as_uint(square), tag));
}

__device__ __forceinline__ void begin(const InkDraftLayers& a, Shared& s, int share, int local) {
  Room& r = *s.own;
  const int t = own_thread(), row = t >> 3, e = t & 7;
  if (t >= Rows * 8) return;
  if (row == 0) static_cast<uint4*>(a.rnn)[share * 8 + e] = waiting(a, s, Layers, BREAK == 22 ? 0 : s.todo.last)[share * 8 + e];
  constexpr int Quarter = Shares / Cards;
  const float4 *mask = reinterpret_cast<const float4*>(a.mask + share * Channels) + e * 2, *w = reinterpret_cast<const float4*>(a.first_norm + share * Channels) + e * 2;
  float4 lo, hi;
  if (row == 0) {  // the certain token's own row; a quarter of it lies in each table
    const uint4 v = as<uint4>(static_cast<const half*>(a.embed[share / Quarter]) + size_t(s.todo.token) * (ink::Hidden / Cards) + (share % Quarter) * Channels + e * 8);
    lo = low(v), hi = high(v);
  } else {
    lo = mask[0], hi = mask[1];
  }
  s.state[local][row][e * 2] = lo, s.state[local][row][e * 2 + 1] = hi;
  tell_state(r, 1, share, lo, hi, w[0], w[1], tag_of(0));
}

// The four cards' parts join the state, always in the order of the cards: all four have the same bits.
__device__ __forceinline__ void join(const InkDraftLayers& a, Shared& s, bool down, int share, int local, uint32_t tag, uint32_t then) {
  Room& r = *s.own;
  const int t = own_thread(), row = t >> 3, e = t & 7;
  if (t >= Rows * 8) return;
  uint4 p[Cards];
#pragma unroll
  for (int c = 0; c < Cards; ++c) p[c] = fresh(&r.mail[down][c][row][share * 8 + e]);
  float4 lo{}, hi{};
#pragma unroll
  for (int c = 0; c < Cards; ++c) {
    while (stale(p[c], tag) && !spent(s, Mail)) p[c] = fresh(&r.mail[down][c][row][share * 8 + e]);
    lo = plus(lo, low(p[c])), hi = plus(hi, high(p[c]));
  }
  lo = plus(s.state[local][row][e * 2], lo), hi = plus(s.state[local][row][e * 2 + 1], hi);
  s.state[local][row][e * 2] = lo, s.state[local][row][e * 2 + 1] = hi;
  const float4* w = reinterpret_cast<const float4*>(s.weight[local]) + e * 2;
  tell_state(r, down, share, lo, hi, w[0], w[1], then);
}

// -- the attention --------------------------------------------------------------------------------

struct Place {
  bool own;
  int count;  // the rows that wait: split 0 has them, their places in the memory are being written
  int ahead;  // distance from the certain token's place to the tile's first key
  int reach;  // the farthest key that is seen
};
__device__ __forceinline__ bool own_seen(int count, int key) { return key < Rows ? key < count : key < Own - (BREAK == 30); }
__device__ __forceinline__ bool seen(const Place& at, int key) {
  if (at.own) return own_seen(at.count, key);
  const int before = at.ahead - key;
  return before > (BREAK == 31 ? 0 : at.count) && before <= at.reach + (BREAK == 32);
}

// Cosine and sine of place * rate, a product in FP32 as in the maker's table. Half pi comes off in two parts, each in one rounding: for places up to 262,144 the rest is right to the last bit.
// sincosf would keep an array on the stack for angles above 105,615.
__device__ __forceinline__ float2 circle(int place, float rate) {
  const float angle = float(place) * rate, times_ = rintf(angle * 0.63661977236758134f);  // never negative
  const float r = fmaf(times_, -7.54978941586159635e-08f, fmaf(times_, -1.57079625129699707f, angle)), z = r * r;
  const int quarter = int(times_);
  const float sine = r + r * z * (-1.6666654611e-1f + z * (8.3321608736e-3f - z * 1.9515295891e-4f));
  const float cosine = 1.f - 0.5f * z + z * z * (4.166664568298827e-2f + z * (-1.388731625493765e-3f + z * 2.443315711809948e-5f));
  const float c = quarter & 1 ? sine : cosine, v = quarter & 1 ? cosine : sine;
  return make_float2((quarter + 1) & 2 ? -c : c, quarter & 2 ? -v : v);
}

// N numbers of a normed row are turned: number i of a head goes with number i + 64, which the lane `apart` has.
template <int N>
__device__ __forceinline__ void turn(float (&x)[N], bool upper, int apart, int place, const float* rate) {
#pragma unroll
  for (int j = 0; j < N; ++j) {
    const float other = wire::swap(x[j], apart);
    const float2 c = circle(place, rate[j]);
    x[j] = upper ? x[j] * c.x + other * c.y : x[j] * c.x - other * c.y;
  }
}

// The block's queries. Half a warp has one, a lane eight numbers.
template <bool Far>
__device__ __forceinline__ void queries(const InkDraftLayers& a, const InkDraftLayer& l, Shared& s, Keys<Far>& to, const uint4* wide, uint32_t tag, int h, int row0) {
  const int t = own_thread(), lane = t & 31, chunk = lane & 15, q = (t >> 5) * 2 + (lane >> 4);
  if ((t >> 5) * 2 >= Cut<Far>::Queries) return;
  const int line = q / Share, head = h * Share + q - line * Share;
  const uint4 raw = await(s, wide + (row0 + line) * WidePackets + head * Chunks + chunk, tag, Query);
  const float2 x0 = floats(raw.x), x1 = floats(raw.y), x2 = floats(raw.z), x3 = floats(raw.w);
  float x[8] = {x0.x, x0.y, x1.x, x1.y, x2.x, x2.y, x3.x, x3.y};
  float square = 0.f;
#pragma unroll
  for (int j = 0; j < 8; ++j) square += x[j] * x[j];
  const float inverse = volta::rsqrt(volta::sum<8, 1>(square) * (1.f / Head) + 1e-6f) * Scale;
#pragma unroll
  for (int j = 0; j < 8; ++j) x[j] *= inverse * l.q_norm[chunk * 8 + j];
  turn(x, chunk & 8, 8, s.todo.pos + row0 + line, a.rate + (chunk & 7) * 8);
  to.q[chunk][q] = make_uint4(halves(x[0], x[1]), halves(x[2], x[3]), halves(x[4], x[5]), halves(x[6], x[7]));
}

__device__ __forceinline__ int64_t line_bytes(int places) { return int64_t(places / kv8::Places) * kv8::Slab; }  // of one head's keys, or values, in 8 bits

// A place of a line in 8 bits: a warp has its 128 numbers, a lane four.
__device__ __forceinline__ void keep_eight(char* line, kv8::Kind kind, int place, uint2 w) {
  const int lane = own_thread() & 31;
  const float2 x = floats(w.x), y = floats(w.y);
  float least = fminf(fminf(x.x, x.y), fminf(y.x, y.y)), most = fmaxf(fmaxf(x.x, x.y), fmaxf(y.x, y.y));
#pragma unroll
  for (int apart = 4; apart; apart >>= 1) least = fminf(least, volta::swap(least, apart)), most = fmaxf(most, volta::swap(most, apart));
  const kv8::Scale g = kv8::scale_of(least, most, 0.f);
  reinterpret_cast<uint32_t*>(line + kv8::codes_at(kind, place, lane >> 2))[lane & 3] = kv8::word(g, x.x, x.y, y.x, y.y);
  if (!(lane & 7)) reinterpret_cast<uint32_t*>(line + kv8::scales_at(place ^ (BREAK == 39)))[lane >> 3] = g.word;
}

// Split 0's keys and values: 0 to 7 the rows that wait, 8 to 15 the block's. A warp has one row's K or V, a lane four numbers. The keeper writes the first eight into the memory.
template <bool Far>
__device__ __forceinline__ void own_keys(const InkDraftLayers& a, const InkDraftLayer& l, Shared& s, Keys<Far>* to, bool keep, const uint4* wide, uint32_t tag, int h) {
  const int t = own_thread(), lane = t & 31;
#pragma unroll 1
  for (int n = t >> 5; n < 2 * Own; n += Warps) {
    const int kind = n & 1, key = n >> 1, row = key & (Rows - 1);
    const bool context = key < Rows, there = context ? row < s.todo.count : s.todo.made;
    if (!to && !context) continue;
    const int column = (context ? kind ? InkDraftContextV : InkDraftContextK : kind ? InkDraftV : InkDraftK) + h * Head + lane * 4, place = (context ? s.todo.from : s.todo.pos) + row;
    uint2 w = await(s, reinterpret_cast<const uint2*>(wide + row * WidePackets) + column / 4, tag, Key);
    if (!kind) {
      const float2 lo = floats(w.x), hi = floats(w.y);
      const float* weight = (context && BREAK != 33 ? l.context_norm : l.k_norm) + lane * 4;
      float x[4] = {lo.x, lo.y, hi.x, hi.y};
      const float inverse = volta::rsqrt(volta::sum<16, 1>(x[0] * x[0] + x[1] * x[1] + x[2] * x[2] + x[3] * x[3]) * (1.f / Head) + 1e-6f);
#pragma unroll
      for (int j = 0; j < 4; ++j) x[j] *= inverse * weight[j];
      turn(x, lane & 16, 16, place - (BREAK == 34 && context), a.rate + (lane & 15) * 4);
      w = make_uint2(halves(x[0], x[1]), halves(x[2], x[3]));
    }
    if (!there) w = make_uint2(0, 0);  // nothing may be known about such a row, and its key must stay finite
    if (to) reinterpret_cast<uint2*>(kind ? &to->v[key][chunk_at(key, lane >> 1)] : &to->k[lane >> 1][key_at(key)])[lane & 1] = w;
    if (!keep || !context || !there) continue;
    if (Far) keep_eight(static_cast<char*>(l.kv) + s.todo.slot * l.slot_bytes + (kind * Sides + h) * line_bytes(l.places), kind ? kv8::Value : kv8::Key, place, w);
    else reinterpret_cast<uint2&>(memory(l, s)[((kind * Sides + h) * size_t(l.places) + place % ink::Ring) * Head + lane * 4]) = w;
  }
}

// A scoring warp: a product of eight queries with the tile's 64 keys. Leaves the weights in p, and the largest score and their sum.
__device__ __forceinline__ void score(Keys<false>& s, const Place& at, float (&c)[16]) {
  constexpr int Stride = Cut<false>::Queries + 1;
  const int t = own_thread(), lane = t & 31, corner = (lane & 3) + (lane >> 4) * 4, first = (t >> 5) * 8, tile = ((lane >> 2) & 3) * 8;
  const uint4* q = &s.q[0][first + corner];
  const uint4* k = &s.k[0][key_at(tile + corner)];
#pragma unroll
  for (int i = 0; i < 16; ++i) c[i] = 0.f;
#pragma unroll 4
  for (int j = 0; j < Chunks; ++j) {
    const uint4 left = q[j * Stride], right[2] = {k[j * (Tile + 1)], k[j * (Tile + 1) + 32]};
#pragma unroll
    for (int b = 0; b < 2; ++b) {
      INK_MMA_COLS(c + b * 8, left.x, left.y, right[b].x, right[b].y);
      INK_MMA_COLS(c + b * 8, left.z, left.w, right[b].z, right[b].w);
    }
  }
#pragma unroll
  for (int b = 0; b < 2; ++b) INK_MMA_COLS(c + b * 8, One, 0u, seen(at, tile + corner + b * 32) ? 0u : Dark, 0u);
#pragma unroll
  for (int n = 0; n < 2; ++n) {  // rows of the product, two a lane
    float* v = c + n * 2;
    constexpr int Of[8] = {0, 1, 4, 5, 8, 9, 12, 13};
    float most = v[0];
#pragma unroll
    for (int i = 1; i < 8; ++i) most = fmaxf(most, v[Of[i]]);
    most = volta::largest<8, 2>(most);
    float sum = 0.f, e[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) sum += e[i] = volta::exp2(v[Of[i]] - most);
    sum = volta::sum<8, 2>(sum);
    const int to = first + (lane & 1) + n * 2 + (lane >> 4) * 4, key = tile + (lane & 2);
#pragma unroll
    for (int i = 0; i < 4; ++i) reinterpret_cast<uint32_t&>(s.p[to][key + (i & 1) * 4 + (i >> 1) * 32]) = halves(e[2 * i], e[2 * i + 1]);
    if (!(lane & 14)) s.mass[to] = make_float2(most, sum);
  }
}

// An adding warp: eight queries, 64 columns of V.
__device__ __forceinline__ void add_values(const Keys<false>& s, int warp, int keys, float (&c)[16]) {
  const int lane = own_thread() & 31, corner = (lane & 3) + (lane >> 4) * 4, first = (warp % Scorers) * 8;
  const uint2* p = reinterpret_cast<const uint2*>(s.p[first + corner]);
  const uint4* v = &s.v[lane & 3][chunk_at(lane & 3, (warp / Scorers) * 8 + ((lane >> 2) & 3) * 2 + (lane >> 4))];
#pragma unroll 4
  for (int n = 0; n < keys / 4; ++n) {
    const uint4 right = v[n * 4 * Chunks];
    const uint2 left = p[n];
    INK_MMA_ROWS(c, left.x, left.y, right.x, right.y);
    INK_MMA_ROWS(c + 8, left.x, left.y, right.z, right.w);
  }
}

// The adding warps' sums as FP16 means into shared memory, [query][column].
__device__ __forceinline__ void means(Keys<false>& s, int warp, const float (&c)[16]) {
  const int lane = own_thread() & 31;
#pragma unroll
  for (int n = 0; n < 2; ++n) {
    const int q = (warp % Scorers) * 8 + (lane & 1) + (lane >> 4) * 4 + n * 2;
    const float inverse = volta::rcp(fmaxf(s.mass[q].y, 1.e-30f));
    const float* v = c + n * 2;
    half* to = s.mean[q] + (warp / Scorers) * 64 + ((lane >> 2) & 3) * 16 + (lane & 2);
#pragma unroll
    for (int i = 0; i < 4; ++i)  // i & 1: the next eight columns; i >> 1: the second product, columns 4 to 7 of both
      reinterpret_cast<uint32_t&>(to[(i & 1) * 8 + (i >> 1) * 4]) = halves(v[i * 4] * inverse, v[i * 4 + 1] * inverse);
  }
}

template <bool Far> __device__ __forceinline__ Parts<Far>& parts_of(Room& r);
template <> __device__ __forceinline__ Parts<false>& parts_of<false>(Room& r) { return r.near; }
template <> __device__ __forceinline__ Parts<true>& parts_of<true>(Room& r) { return r.far; }

template <bool Far> __device__ __forceinline__ uint32_t part_tag_of(const Shared& s, int layer) { return tag_of(Far ? s.todo.uses / Layers : layer < SeesAll ? layer : layer - 1); }
}  // namespace

#include "far.cuh"

namespace {
// A share's part of the attention of a layer with a ring. A share belongs to a key head and to four of the eight rows and has a tile of 64 keys, split 0 sixteen of its own making. The weights' sum and
// the means go out; `merge` puts them together.
// Between the meetings every register is taken: s.step and s.share say whose part this is, and what follows from them is reckoned anew wherever it is needed.
__device__ __forceinline__ void attention(const InkDraftLayers& a, Shared& all) {
  using C = Cut<false>;
  Keys<false>& s = all.near;
  const int t = own_thread(), warp = t >> 5;
  auto place = [&] {
    const int tile = again(all.share) / C::Groups - 1, ahead = all.todo.pos % ink::Ring - tile * Tile;  // tile -1: split 0
    return Place{tile < 0, all.todo.count, ahead > 0 ? ahead : ahead + ink::Ring, min(all.todo.pos, Window)};
  };
  auto layer = [&]() -> const InkDraftLayer& { return a.layer[again(all.step) >> 2]; };
  // A tile has 1,024 pieces of K and as many of V: a thread has the piece of its number of both, and the first 256 the last of K, the next 256 the last of V.
  constexpr int Rest = Pieces - Threads;
  const bool k_rest = t < Rest, v_rest = t >= Rest && t < 2 * Rest;
  uint4 k = none(), v = none(), rest = none();
  if (const int tile = again(all.share) / C::Groups - 1; tile >= 0) {
    const InkDraftLayer& l = layer();
    const uint4* const p = reinterpret_cast<const uint4*>(memory(l, all)) + (size_t((again(all.share) & 1) * l.places) + tile * Tile) * Chunks + t;
    const uint4* const q = p + size_t(Sides * l.places) * Chunks;
    k = __ldcg(p), v = __ldcg(q);
    if (k_rest) rest = __ldcg(p + Threads);
    if (v_rest) rest = __ldcg(q + Threads - Rest);
  }
  auto mine = [&](auto work) {  // with the layer, the wide product's tag, the key head and the first row of this share
    const int step = again(all.step), group = again(all.share) % C::Groups;
    work(layer(), all.own->wide[0][0], tag_of(all.todo.uses + (step >> 2)), group & 1, (group >> 1) * C::Lines);
  };
  mine([&](const InkDraftLayer& l, const uint4* wide, uint32_t tag, int h, int row0) { queries<false>(a, l, all, s, wide, tag, h, row0); });
  // A key nobody sees may be anything in memory, also NaN: zeros in its place.
  const int key = t / Chunks, last = (k_rest ? Threads + t : Threads - Rest + t) / Chunks;
  const Place at = place();
  const bool own = at.own, use = !own && seen(at, key), use_rest = !own && seen(at, last);
  if (!own || key >= Own) s.k[t % Chunks][key_at(key)] = use ? k : none();
  if (k_rest) s.k[t % Chunks][key_at(last)] = use_rest ? rest : none();
  if (own) mine([&](const InkDraftLayer& l, const uint4* wide, uint32_t tag, int h, int row0) { own_keys<false>(a, l, all, &s, row0 == 0, wide, tag, h); });
  __syncthreads();
  float c[16] = {};
  if (warp < Scorers) score(s, place(), c);
  if (!own || key >= Own) s.v[key][chunk_at(key, t % Chunks)] = use ? v : none();
  if (v_rest) s.v[last][chunk_at(last, t % Chunks)] = use_rest ? rest : none();
  __syncthreads();
  if (warp >= Scorers && warp < Scorers + Adders) add_values(s, warp - Scorers, own ? Own : Tile, c);
  __syncthreads();
  if (warp >= Scorers && warp < Scorers + Adders) means(s, warp - Scorers, c);
  __syncthreads();
  const int group = again(all.share) % C::Groups, split = again(all.share) / C::Groups;
  const uint32_t tag = part_tag_of<false>(all, again(all.step) >> 2);
  Parts<false>& to = all.own->near;
  if (t < C::Queries * Chunks) post(&to.mean[group][split][t / Chunks][t % Chunks], mark(reinterpret_cast<const uint4*>(s.mean[0])[t], tag));
  if (t < C::Queries) post(&to.mass[group][split][t], make_uint2(mark(__float_as_uint(s.mass[t].x), tag), mark(__float_as_uint(s.mass[t].y), tag)));
  __syncthreads();  // others will write where these lie
}

// The splits' means of two queries become the output: a warp has sixteen columns of one query, a lane one split (or two).
template <bool Far>
__device__ __forceinline__ void merge(Shared& s, int layer, int pair) {
  using C = Cut<Far>;
  constexpr int Sets = (C::Splits + 31) / 32;
  Room& r = *s.own;
  const Parts<Far>& from = parts_of<Far>(r);
  const uint32_t part_tag = part_tag_of<Far>(s, layer), tag = tag_of(s.todo.uses + layer);
  const int t = own_thread(), lane = t & 31, warp = t >> 5, group = pair % C::Groups, q = pair / C::Groups * 2 + (warp >> 3), row = (group >> 1) * C::Lines + q / Share;
  const int head = (group & 1) * Share + q % Share, column = warp & 7;
  if (warp >= 16) return;
  float2 mass[Sets];
  uint4 mean[Sets][2];
#pragma unroll
  for (int n = 0; n < Sets; ++n) {
    const int one = lane + n * 32;
    const bool there = one < C::Splits - (BREAK == 35);
    const uint2 m = there ? await(s, &from.mass[group][one][q], part_tag, Mass) : make_uint2(__float_as_uint(Nothing), 0u);
    mass[n] = make_float2(__uint_as_float(m.x), __uint_as_float(m.y & ~1u));
#pragma unroll
    for (int b = 0; b < 2; ++b) mean[n][b] = there ? await(s, &from.mean[group][one][q][column * 2 + b], part_tag, Mean) : none();
  }
  float most = mass[0].x;
#pragma unroll
  for (int n = 1; n < Sets; ++n) most = fmaxf(most, mass[n].x);
  most = volta::largest<16, 1>(most);
  float total = 0.f, v[16] = {};
#pragma unroll
  for (int n = 0; n < Sets; ++n) {
    const float part = mass[n].y * volta::exp2(mass[n].x - most);
    total += part;
#pragma unroll
    for (int b = 0; b < 2; ++b) {
      const uint32_t two[4] = {mean[n][b].x, mean[n][b].y, mean[n][b].z, mean[n][b].w};
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 f = floats(two[j]);
        v[b * 8 + j * 2] = fmaf(f.x, part, v[b * 8 + j * 2]), v[b * 8 + j * 2 + 1] = fmaf(f.y, part, v[b * 8 + j * 2 + 1]);
      }
    }
  }
  const float y = volta::down<16>(v) * volta::rcp(volta::sum<16, 1>(total)), next = wire::swap(y, 2);  // lanes 2 i and 2 i + 1 have column i
  if (!(lane & 3)) post(reinterpret_cast<uint32_t*>(&r.att[row][head * Chunks + column * 2]) + (lane >> 2), mark(halves(y, next), tag));
}

// -- the launch -----------------------------------------------------------------------------------

#define INK_SHARES(COUNT) for (int share = own_block(), local = 0; share < (COUNT); share += gridDim.x, ++local)

__global__ void __launch_bounds__(Threads, 1) layers(const __grid_constant__ InkDraftLayers a) {
  extern __shared__ __align__(16) char room[];
  Shared& s = *reinterpret_cast<Shared*>(room);
  if (a.draft->enter.live <= 0) return;
  if (!own_thread()) {
    const InkDraft& d = *a.draft;
    const bool made = d.block.live > 0;
    s.own = static_cast<Room*>(a.room[a.card]), s.live = reinterpret_cast<uint32_t*>(const_cast<int32_t*>(&d.block.live));
    s.todo = Order{fresh(&s.own->begun[!made]) * Layers, d.enter.slot, d.block.pos, d.from, d.count, d.last, d.block.token[0], made};
    s.until = clock64() + a.limit, s.missed = None;
  }
  __syncthreads();
  if (s.todo.made) {
#pragma unroll 1
    INK_SHARES(Shares) begin(a, s, share, local);
  }
#pragma unroll 1
  for (int step = 0; step < Layers * 4; step += s.todo.made ? 1 : 4) {
    if (!own_thread()) s.step = step;
    if ((step & 3) == Out) {
#pragma unroll 1
      for (int share = own_block();;) {
        if (!own_thread()) s.share = share;
        __syncthreads();  // here whoever read the wide product's sums is done, too
        if (step >> 2 == SeesAll) far_attention(a, s);
        else attention(a, s);
        step = again(s.step), share = again(s.share) + gridDim.x;
        if (share >= Shares) break;
        __syncthreads();
      }
#pragma unroll 1
      INK_SHARES(Merges) {
        if (step >> 2 == SeesAll) merge<true>(s, step >> 2, share);
        else merge<false>(s, step >> 2, share);
      }
    }
    const int layer = step >> 2, kind = step & 3;
#pragma unroll 1
    INK_SHARES(Shares) {
      if (!s.todo.made && share < WideShares) continue;
      const Work m = work_of(a, s, layer, kind, share);
      multiply(m, s, local);
      tell(a, s, m, again(s.step) & 3, share, layer);  // read again: what was found out about `kind` before the product would lie in memory all along
    }
    if (kind == Out || kind == Down) {
#pragma unroll 1
      INK_SHARES(Shares) join(a, s, kind == Down, share, local, tag_of(s.todo.uses + layer), tag_of(kind == Down ? layer + 1 : s.todo.uses + layer));
    }
    if (!s.todo.made) {  // key heads 0 and 1: the first two shares
      if (SLOW && own_block() < Sides)  // here the build with SLOW holds up those who read the rows' keys, and not those who write them
        for (const int64_t late = clock64() + 100'000; clock64() < late;) {}
      const uint4* const wide = s.own->wide[wide_place(s, layer)][0];
      const uint32_t tag = wide_tag(s, layer);
#pragma unroll 1
      INK_SHARES(Sides) {
        if (layer == SeesAll) own_keys<true>(a, a.layer[layer], s, nullptr, true, wide, tag, share);
        else own_keys<false>(a, a.layer[layer], s, nullptr, true, wide, tag, share);
      }
    }
  }
  __syncthreads();
  if (s.todo.made) {  // the block's rows behind the last norm, for the head
    const int t = own_thread();
    const uint4 v = t < Squares ? await(s, &s.own->square[1][0][0] + t, tag_of(Layers), Size) : none();
    float4 q = make_float4(__uint_as_float(v.x), __uint_as_float(v.y), __uint_as_float(v.z), __uint_as_float(v.w));
#pragma unroll
    for (int apart = 16; apart > 1; apart >>= 1) q = plus(q, make_float4(wire::swap(q.x, apart), wire::swap(q.y, apart), wire::swap(q.z, apart), wire::swap(q.w, apart)));
    if (t < Squares && (t & 31) < 2) s.sum[t >> 5][t & 31] = q;
    __syncthreads();
    if (t < Rows * 8) {
      const int row = t >> 3, e = t & 7;
      const float inverse = inverse_of(s, row);
#pragma unroll 1
      INK_SHARES(Shares) {
        const float4* w = reinterpret_cast<const float4*>(s.weight[local]) + e * 2;
        static_cast<uint4*>(a.x)[row * Packets + share * 8 + e] = rounded(times(times(s.state[local][row][e * 2], inverse), w[0]), times(times(s.state[local][row][e * 2 + 1], inverse), w[1]));
      }
    }
    __syncthreads();
  }
  if (own_thread()) return;
  if (s.missed) {
    wire::tell(a.status, 0xD7E00000u | own_block() << 12 | s.missed);
    post(&s.own->missed[own_block()], s.missed);
    post(s.live, 0u);
  }
  // The last block to come here counts the launch: by then every other has read the count.
  if (atomicInc(&s.own->done, gridDim.x - 1) == gridDim.x - 1) post(&s.own->begun[!s.todo.made], s.todo.uses / Layers + 1);
}

bool even(const void* p, int n = 16) { return p && reinterpret_cast<uintptr_t>(p) % n == 0; }
bool even(const InkDraftProduct& p) { return even(p.code) && even(p.factor) && even(p.scale); }
}  // namespace

extern "C" int64_t inkling2_draft_layers_room_bytes(void) { return sizeof(Room); }
extern "C" int inkling2_draft_kv_bits(void) { return 8; }

extern "C" int inkling2_draft_layers(const InkDraftLayers* a, cudaStream_t stream) {
  if (!a || !even(a->draft) || !even(a->mask) || !even(a->first_norm) || !even(a->rate, 4) || !even(a->store) || a->store_bytes < 0 || a->store_bytes % 16 || !even(a->x) || !even(a->rnn) ||
      a->card < 0 || a->card >= Cards || !even(a->status, 4) || a->limit <= 0)
    return cudaErrorInvalidValue;
  for (int c = 0; c < Cards; ++c)
    if (!even(a->embed[c]) || !even(a->room[c])) return cudaErrorInvalidValue;
  for (int i = 0; i < Layers; ++i) {
    const InkDraftLayer& l = a->layer[i];
    for (int k = 0; k < 4; ++k)
      if (!even(l.product[k])) return cudaErrorInvalidValue;
    if (!even(l.context) || !even(l.mlp_norm) || !even(l.next_norm) || !even(l.q_norm, 4) || !even(l.k_norm, 4) || !even(l.context_norm, 4) || !even(l.kv) || l.slot_bytes < 0 || l.slot_bytes % 16 ||
        (i == SeesAll ? l.places < Tile || l.places % Tile || l.sight < 1 : l.places != ink::Ring || l.sight != Window))
      return cudaErrorInvalidValue;
  }
  if (const cudaError_t e = cudaFuncSetAttribute(layers, cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(Shared))) return e;  // for the present device, therefore each time
  layers<<<a->played ? Shares / Cards : Shares, Threads, sizeof(Shared), stream>>>(*a);
  return cudaGetLastError();
}
