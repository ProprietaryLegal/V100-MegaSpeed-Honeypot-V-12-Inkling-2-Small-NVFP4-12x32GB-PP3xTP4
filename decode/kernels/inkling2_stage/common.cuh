// SPDX-License-Identifier: Apache-2.0
// What all parts of the stage's program share: its numbers, what it is handed, its room in card memory, a unit's shared memory, and how a word is written so that another
// block or card sees it. stage.cu says how the parts work together.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

#include "../../../links/kernels/inkling2_settle/volta.cuh"
#include "inkling2_abi.h"

#ifndef BREAK  // 1 to 14: builds that must fail the test
#define BREAK 0
#endif
#ifndef DRY  // experiments: 1 reads no weights, 2 reads them and does not multiply
#define DRY 0
#endif
#ifndef TOUCH  // 1: a half's fields are fetched while the half before runs
#define TOUCH 0
#endif
#ifndef EARLY_IN  // of its own half, while an attention's half waits for its input. With 2 here and 4 below nine halves in one launch take 562, 771, 917 us at 1, 2, 3 rows, with none 587, 802, 962 (board X)
#define EARLY_IN 2
#endif
#ifndef EARLY_LAID  // the same in front of a global layer, where these strips are all that a launch still has to read
#define EARLY_LAID EARLY_IN
#endif
#ifndef EARLY_OUT  // of the out matrix, while it waits for the gated values
#define EARLY_OUT 4
#endif
#ifndef APART  // bytes between two addresses that are sent for into the second cache: a line has 128, the memory gives 32 at a time
#define APART 128
#endif
#ifndef IDLE  // 1: a clerk that has no row to settle asks for the input only when its unit has sent its own channels of it
#define IDLE 1
#endif
#ifndef FENCE  // behind the emptying of a set: 0 none, 1 for the card, 2 for the machine (to measure what it costs)
#define FENCE 0
#endif

namespace {
using ink::Cards, ink::Head, ink::Hidden, ink::InnerCard, ink::MaxBlocks, ink::Picks;
constexpr int Units = 80, Readers = 16, Clerks = 4, Warps = Clerks + Readers, Threads = Warps * 32;
constexpr int Few = 4;    // the most rows of a round; the tensor cores would take eight
constexpr int Places = 2, Teams = Readers / 4;  // strips or tiles that a reader may have handed in and that are not added up; the most teams of a unit
constexpr int Sets = 3;    // of places where the blocks leave each other words
constexpr int Copies = 4;  // of the sums that all blocks read: 1.75 us where one copy takes 2.30 (probe/hear.py)
constexpr int MostHalves = 13;  // from the end of a global layer's attention to the wide multiply of the next global layer
constexpr int Pairs = Hidden / 2, Packets = Hidden / 8, Chunks = Pairs / 32, Lags = ink::Taps - 1;
constexpr uint32_t Empty = ink::Empty;
constexpr float Mean = 1.f / Hidden, Eps = 1e-6f, Log2e = 1.44269504f, Full = 1e30f, Hole = 1e38f;  // sums stay below Full; an empty word reads 3.4e38
// A round that is found dead while its list runs (InkEnds, stage.h): one share of a sum of squares that is `Dead` makes the whole sum negative, whatever the others are, and no empty one is hidden by
// it. Then the half's input is Stop everywhere, two halves that no conversion makes.
constexpr float Dead = -1e34f;
constexpr uint32_t Stop = 0x7d7d7d7du;
static_assert(Chunks == 72);

// The experts' half
constexpr int ActPackets = InnerCard / 8, MostRoutes = Few * Picks;
constexpr int UpTiles = 2 * InnerCard / 32, UpPieces = Hidden / 64, DownTiles = Hidden / 32, DownPieces = InnerCard / 64;
constexpr int Shift = 14;  // activations are kept times 2^14 * amax / denominator of the down matrix
// The router in 11 bits: 24 strips of 16 experts, 72 pieces of 64 inputs each. A unit takes a third of a strip; whoever picks adds the three parts. Eight units have none of it.
constexpr int RouterStrips = ink::Experts / 16, Parts = 3, PartPieces = UpPieces / Parts, RouterUnits = RouterStrips * Parts;
static_assert(RouterUnits == 72 && RouterUnits <= Units && UpPieces == 72 && DownPieces == 9 && Picks * DownPieces >= Readers);

// The attention's half
constexpr int Inputs = ink::HeadsCard * Head, WidePackets = ink::WideOut / 8, GatedPackets = Inputs / 8, Side = ink::KeyHeadsCard * Head;
namespace look {
constexpr int Tile = 32, Old = ink::Ring / Tile, Splits = Old + 1, Lookers = ink::KeyHeadsCard * Splits;  // split Old: the round's own keys
constexpr int Share = ink::HeadsCard / ink::KeyHeadsCard, Columns = Head / 8, RelColumns = ink::Rel / 8, Queries = Few * ink::HeadsCard;
constexpr int Joiners = Units - Splits, Sixteens = Head / 16;  // units that have no tile of the second key head; a query's jobs of sixteen columns
constexpr int Stride = Few * 8 + 1;  // odd: a warp's packets lie in different banks
static_assert(ink::Ring % Tile == 0 && Lookers <= Units && Share == 6);
}  // namespace look
constexpr int StripPlaces = 5, GlobalPlaces = 3;  // strips of dense matrices that a reader can have in halves of all kinds but one, and in that one (reader.cuh, Strips)

// The wide matrix of a global layer takes three inputs, each a mixture of its own: 205 strips of queries, gates, bias and sink the first, 17 of K and its taps the second, 17 of V and its the third.
// The units up to `Both` have the first group's strips, those behind it K's and V's, and `Both` one of the first and two of V's. The inputs of K's and V's strips stand in a place of their own
// (Shared.second): unit `Both` needs two. The last unit has K's first two strips, and their input stands where the first group's would (a list that guesses the next half's experts makes the guess
// there where the others have that place).
namespace global {
constexpr int Asks = 3, Main = 205, Keys = 17, Strips = Main + 2 * Keys, Held = 240;  // strips; their codes lie in blocks of three, so there is room for one more
constexpr int Second = Main + 2;                                                      // the first strip whose input stands in Shared.second
constexpr int Both = Main / 3, V = Both + 1, K = V + Keys / 3, Last = Units - 1;                          // units: from V on those with V's strips, from K on those with K's
constexpr int Behind = 112;                                                             // pieces of 64 inputs: so far behind a unit's first input its second one stands
__host__ __device__ constexpr bool values(int unit) { return unit < K; }  // of a unit from `Both` on: are the strips behind its main ones V's? K's, if not
// The unit's strip n, counted as the matrix has them: the main ones, K's, V's.
__host__ __device__ constexpr int strip(int unit, int n) {
  return unit < Both ? unit + n * Both : unit == Both ? (n ? Main + Keys + n - 1 : Main - 1) : unit < K ? Main + Keys + 2 + unit - V + n * (K - V) : unit < Last ? Second + unit - K + n * (K - V) : Main + n;
}
static_assert(Main == (ink::AtSink + ink::HeadsCard + 15) / 16 && Keys == Side / 16 + 1 && 3 * Both + 1 == Main && 3 * (K - V) + 2 == Keys && Last - K == K - V && 3 * Units - 1 == Strips && strip(Last, 1) < Second);
static_assert(ink::AtKDyn == ink::AtK + Side && ink::AtVDyn == ink::AtV + Side && ink::WideOut == ink::AtVDyn + 32);
}  // namespace global

struct Slab {  // 64 inputs of 32 outputs of an expert, 1,152 bytes (inkling2_experts/prepare.cu). Lane l has the output ((l >> 2) & 3) * 8 + (l & 3) + 4 * (l >> 4)
  uint4 code[2][32];
  uint32_t scale[32];
};
struct Expert {
  Slab up[UpTiles][UpPieces], down[DownTiles][DownPieces];
};
static_assert(sizeof(Slab) == 1152 && sizeof(Expert) == 4478976);
struct Near {  // the small tensors of an attention, from inkling2_attend_prepare
  half rel[ink::Reach][ink::Rel];
  float q_scale[ink::HeadsCard][Head], r_scale[ink::HeadsCard][ink::Rel];
  float taps[2][ink::Taps][Side];
};

// What the blocks tell each other. A word shows by itself that it has come: a place holds Empty until then. Three sets take turns from half to half. While one is in use, the one
// of the half before is emptied: everybody is done with it, because this half's input could not be made before; and nobody writes into it for another whole half. Whole lines of
// 512 bytes, so that a warp empties one with one store.
struct Set {
  uint4 x[Few][Packets];                  // FP16: the input that the end of the half before makes
  float4 sum[Copies][Few][Chunks];        // s.s, s.q, s.P, P.P over a chunk's channels (settle.cu of inkling2_settle)
  float next[3][Few][Chunks][MaxBlocks];  // n_j . q' over a chunk's channels, for the next settle's scores: of each of its asks
  float scores[Few][32];                  // those scores, [asks][MaxBlocks] at the begin of each line, for the next half of the same launch
  union {
    struct {
      float part[Few][Parts][ink::Experts];  // a third of every score, before the sigmoid; expert i * 32 + l stands at l * 12 + i
      uint16_t act[MostRoutes][InnerCard];   // FP16: a route's activations, its weight and the down matrix's scale multiplied in
    } experts;
    struct {
      uint4 wide[Few][WidePackets];   // FP16: the wide matrix times the input, columns as ink::AtQ .. ink::AtV have them; the gate's already between 0 and 1
      uint4 seen[Few][GatedPackets];  // FP16: what the attention gives, before the gate
    } attention;
    uint4 keys[2][Few][Packets];  // FP16, in front of a global layer: the inputs of K's strips and of V's; x has the third one
  };
};
constexpr int Line = 512, SetLines = sizeof(Set) / Line;
static_assert(sizeof(Set) % Line == 0 && SetLines <= Units * Clerks);
struct alignas(128) Room {
  Set set[Sets];
  uint32_t turn[Units];  // which set the next launch begins with
  uint32_t lost;         // Empty; anything else: a block has waited in vain, and until inkling2_stage_start every launch returns at once
  uint4 mean[look::Queries][look::Columns][look::Splits];    // FP16: of every split and eight columns of a query the mean of V, and the sum of the weights. Whoever reads a
  float mass[look::Queries][look::Sixteens][look::Splits];  // place empties it
  uint64_t strips[Units][Readers][StripPlaces + GlobalPlaces];  // which strips each reader has (reader.cuh, Strips): written once, by inkling2_stage_start
#ifdef TRACE
  long long mark[4][Units][Warps][32];  // of the launch's last four halves
#endif
};

struct Half {
  // the end of the half before
  uint32_t* from[Cards];  // where card c's part lies: the mail, or `part` for this card itself
  const float4 *table, *next_table;  // [72][2 + asks][32]
  char* history;             // of this end's sums, slot 0
  const char* next_history;  // of the next end's: only if an older kernel makes it, which wants to find its three rows in next_before
  uint32_t* next_before;
  int64_t slot_bytes;
  float2* partial;
  uint32_t *blocks, *tap;  // tap: the raw state for the drafter, or null
  const float* scores;     // what the launch before has left, for the first half of a launch
  float* next_scores;
  uint32_t* x;  // a copy of the input it makes, for whoever wants to look at it, or null; or the input itself, if it is ready
  int32_t set, done, keep, next_asks;
  // this half
  uint4* out[Cards];       // this card's part of its output, then the three other cards' mailboxes
  const char* dense[2];    // codes: the wide and the out matrix, or the router [24][72][1,408 bytes]
  const float* factor[2];  // [strip][16]
  int32_t attends;         // 0: the experts' half, 1: the attention's, 2: only the end of an attention that a launch of its own has made: `made` times the out matrix,
                           // 3: only the begin of one, a global layer's three inputs and its wide multiply (global.cuh), at the end of a launch
  int32_t ready;           // 1: what this half multiplies first lies in card memory before the launch, in `x` or `made`: nothing is ended before it, nothing settled
  int32_t told;            // 1: the scores for its settle come from the half before in the same launch, not from `scores`
  int16_t bits[2];         // of a weight of each matrix: 11, 9 or 8; of the router 11
  union {  // a launch is handed 4,096 bytes at the most without going another way
    struct {  // the experts' half
      const float *bias, *up_gs, *down_gs;  // [384], the bias in the order of the parts
      const Expert* experts;
      ink::RouteTable* route;
    };
    struct {  // the attention's half
      const Near* near;
      char *kv, *kv_history;  // slot 0: FP16 [K, V][2 key heads][1088][128]; [32][512]
      int64_t kv_step, kv_history_step;
      uint4 *wide_copy, *gated_copy;  // for whoever wants to look at them, or null; if attends is 3, wide_copy is where the products go
      const uint4* made;              // [8][192] FP16: what the attention gives, times the gate, if attends is 2
    };
  };
};
struct Run {  // what a launch is handed: halves of one card that follow each other
  ink::Round* round;
  Room* room;
  uint32_t* status;
  int64_t limit;
  int32_t count;
  int32_t first;           // the number of its first half among all of the stage's
  const uint32_t* alive;   // on card 0: [slots], the machine's memory: the chain that lives in each of them as far as the host knows. Else null
  uint32_t* told[Cards];   // [a half's number in the stage]: card 0's word on whether the round is dead, this card's own; behind it, on card 0, the other three cards'. Null: nobody asks
  Half half[MostHalves];
};
static_assert(sizeof(Run) <= 4096);  // more is allowed since CUDA 12.1, up to 32,764, but goes another way

constexpr int FourRoutes = (ActPackets + 1) * 4;  // four routes lie side by side; a packet more puts the next four into other banks
struct Shared {  // of a unit
  uint4 x[(Packets + 1) * Few];                // [packet][row]
  uint4 sum[Places][Readers][2][16];           // a warp's share of a strip or tile; rows 4 to 7 of the tensor step are not kept
  union {
    struct {
      uint4 act[MostRoutes / 4 * FourRoutes];  // before the routing each row's keys and scores (pick)
      uint4 zero[8 * Few];
      alignas(16) uint16_t pick[Few][Picks];   // a row's experts, in no order that means anything
      alignas(16) float picked[Few][Picks];
      alignas(16) float rival[Few][32], rival_score[Few][32];  // the experts of a row that can still be among its eight
      uint32_t rival_id[Few][32];
      float weight[MostRoutes], up_gs[MostRoutes], down_gs[MostRoutes];
      uint16_t expert[MostRoutes];
      uint8_t mask[MostRoutes], first[MostRoutes + 1], route_of[MostRoutes];
    } experts;
    struct {  // in front of a global layer the input of K's strips or of V's: [packet][row], and for whoever counts in pieces a part of x
      uint4 between[(global::Behind * 8 - Packets - 1) * Few - Places * Readers * 2 * 16], x[Packets * Few];
    } second;
    struct {
      uint4 k[look::Columns][look::Tile], v[look::Tile][look::Columns];  // [eight numbers][key], [key][eight numbers]
      uint4 q[look::Columns + look::RelColumns][look::Stride];           // [eight numbers][row * 8 + head]
      uint4 rel[look::RelColumns][look::Tile + Few];                     // the bank of the position bias at the tile's distances
      half p[Few * 8][look::Tile];                                       // the weights
      union {
        uint4 gated[GatedPackets * Few];  // [packet][row]
        struct {                          // what the unit's own tile needs besides, until the gated values come: the readers bring it, so that nobody waits for it behind the queries
          float4 q_scale[look::Share][Head / 4], r_scale[look::Share][ink::Rel / 4];
          uint4 raw[Lags + Few][2 * look::Columns];  // for the round's own keys: K and V before the convolution, rows -3 to 3
          float4 taps[2][ink::Taps][Head / 4];       // and its factors, [K, V]
        } small;
      };
    } attention;
  };
  uint64_t strips[Readers][StripPlaces];       // the readers' own lists, out of the room
  uint32_t line[2][Lags + Few][32];            // the sums before the convolution: rows -3 to 3, of this half and of the next one
  float factor[Places][Teams][16];             // a strip's factors, one an output
  int arrived[Places][Teams];                  // how many of a team have handed in
  alignas(16) uint8_t full[Places][Readers];   // 1: this reader's share waits to be added up
  // Who is done, one count a thing. They go on from half to half: each warp concerned adds one in every half, also in one that has nothing to wait for. there[0]: the input; there[1], there[2]: the gated values of the two
  // key heads, in the attention's halves only, as are the attention's own four (heard to weighed); wiped: the next half's lines.
  // table_there, gs_there, routed (this unit's part of the scores is sent) and mixed (its channels of the half's input are, those of the first row at the least) hold the number of the half, picks_there and act_there (a bit a route) begin anew in each.
  int there[3], wiped, met, heard, ready, weighed, table_there, gs_there, picks_there, groups, mixed, routed, lost;
  uint32_t act_there;
  int at[Warps];  // the half that each warp is at
#if TRACE == 4
  int adds[Warps];
#endif
  int slot, pos, rows, touched, none;  // none: 0
  int step, ended;                     // the round's number; how many clerks have found that it is dead
  int turn;       // the set of the launch's first half
  int64_t until;  // the clock at which nobody waits for other blocks any longer
  uint32_t *status, *live, *room_lost;
};
static_assert(sizeof(Shared) <= 96 * 1024 && offsetof(Shared, second.x) - offsetof(Shared, x) == global::Behind * 8 * Few * sizeof(uint4) && global::Behind % 16 == 0);
struct Go {  // the round, the half of the launch that this warp is at and the set of places it uses, and who this thread is
  int slot, pos, live, h, turn;
  int lane, warp, unit;
  // Read anew at the head of every half and behind every part that needs many registers: what is not kept over it, and nothing that follows from it, stands in registers meanwhile.
  __device__ __forceinline__ void look(const Shared& s) {
    int thread, block;
    asm volatile("mov.u32 %0, %%tid.x;" : "=r"(thread));
    asm volatile("mov.u32 %0, %%ctaid.x;" : "=r"(block));
    lane = thread & 31, warp = thread >> 5, unit = block;
    slot = *const_cast<const volatile int*>(&s.slot), pos = *const_cast<const volatile int*>(&s.pos), live = *const_cast<const volatile int*>(&s.rows);
    h = *const_cast<const volatile int*>(&s.at[warp]), turn = (*const_cast<const volatile int*>(&s.turn) + h) % Sets;
  }
};

// -DTRACE keeps the clock at every step of a half; -DTRACE=2 at every piece of the readers too, which makes them slower: for their turns against each other only, never for a sum.
#ifdef TRACE
#define MARK(i) \
  if (g.lane == 0) run.room->mark[g.h & 3][g.unit][g.warp][i] = clock64()
#define HELD(i, q) \
  if (((q).w[0] ^ (q).w[4] ^ (q).w[8]) != 0x9E3779B9u) MARK(i)  // not before the piece has come
#else
#define MARK(i)
#define HELD(i, q)
#endif
// -DTRACE=4: clocks inside the steps too: a clerk's in the attention (FINE), and of the reader that adds up a strip or tile four each (ADDED), from the place that ADDS has set.
#if TRACE == 4
#define FINE(i) MARK(i)
#define ADDS(i) tell(s.adds[g.warp], i)
#define ADDED(i) MARK(now(s.adds[g.warp]) + i)
#else
#define FINE(i)
#define ADDS(i)
#define ADDED(i)
#endif

template <class T>
__device__ __forceinline__ T now(const T& v) { return *const_cast<const volatile T*>(&v); }
// A block that has waited in vain for a word of another one is lost. Whoever finds that out says so (given_up) and leaves the launch at once; every other warp of the block comes to a wait of its own,
// finds `lost` there and leaves too. A warp some of whose lanes have left hangs nowhere (PTX ISA, exit: "Barriers exclusively waiting on arrivals from exited threads are always released"), and it
// counts and sends no more, because it goes on only if all 32 lanes are there and have what they waited for (`all_here`). So nobody ever passes a wait without the thing itself: no address is made
// of what has not come, nothing wrong goes out, and every wait has an end.
#define LEAVE asm volatile("exit;")
// Waits for another warp of the unit; what is read afterwards is read afterwards. A build for first runs (-DWATCH) also ends it by the clock, some milliseconds behind the waits for other blocks, and
// the status word says at which line of which file it stood (0x57B: the line, times 16, and the length of the file's name modulo 16). WITHIN holds every number that comes out of shared memory
// inside its range there (2026-12-26T06:13Z, a card error on the 3090 that ended another program too).
#ifndef NAP  // nanoseconds that a waiting reader sleeps between two looks; 0: it does not
#define NAP 40
#endif
#if NAP
#define SLEEP asm volatile("nanosleep.u32 %0;" ::"n"(NAP))
#else
#define SLEEP
#endif
#ifdef WATCH
#define UNTIL(what)                                                                                                       \
  do {                                                                                                                    \
    while (!(what)) {                                                                                                     \
      if (now(s.lost)) LEAVE;                                                                                             \
      if (clock64() > s.until + (1 << 23)) lose(s, 0x57B00000u | __LINE__ << 4 | (sizeof(__FILE__) & 15));                \
    }                                                                                                                     \
    asm volatile("" : : : "memory");                                                                                      \
  } while (0)
#define WATCHED(what) \
  if (!(what)) return
#define WITHIN(i, n) int(min(unsigned(i), unsigned((n) - 1)))
#else
#define WATCHED(what)
#define WITHIN(i, n) (i)
#define UNTIL(what)                  \
  do {                               \
    while (!(what))                  \
      if (now(s.lost)) LEAVE;        \
    asm volatile("" : : : "memory"); \
  } while (0)
#endif
// The same for the readers: four of them share a scheduler with one clerk, and a warp that looks again and again takes a fifth of what the scheduler can give out. So it sleeps in between.
#ifdef WATCH
#define ASLEEP_UNTIL(what)                                                                                                \
  do {                                                                                                                    \
    while (!(what)) {                                                                                                     \
      SLEEP;                                                                                                              \
      if (now(s.lost)) LEAVE;                                                                                             \
      if (clock64() > s.until + (1 << 23)) lose(s, 0x57B00000u | __LINE__ << 4 | (sizeof(__FILE__) & 15));                \
    }                                                                                                                     \
    asm volatile("" : : : "memory");                                                                                      \
  } while (0)
#else
#define ASLEEP_UNTIL(what)           \
  do {                               \
    while (!(what)) {                \
      SLEEP;                         \
      if (now(s.lost)) LEAVE;        \
    }                                \
    asm volatile("" : : : "memory"); \
  } while (0)
#endif
// What this warp has read and written stands before what it writes next, for the other warps of the unit. 28 to 44 ticks on a V100, also with a piece of weights on its way (probe/wait.py).
__device__ __forceinline__ void in_the_block() { asm volatile("fence.acq_rel.cta;" ::: "memory"); }
template <class T>
__device__ __forceinline__ void tell(T& v, T to) { *const_cast<volatile T*>(&v) = to; }
using volta::fresh;
__device__ __forceinline__ uint4 fresh(const uint4* p) {
  uint4 v;
  asm volatile("ld.volatile.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
__device__ __forceinline__ void send(uint4* p, const uint4& v) {
  asm volatile("st.volatile.global.v4.u32 [%0], {%1,%2,%3,%4};" ::"l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
__device__ __forceinline__ void send(float2* p, float a, float b) { asm volatile("st.volatile.global.v2.f32 [%0], {%1,%2};" ::"l"(p), "f"(a), "f"(b) : "memory"); }
// A packet that one lane writes and others read as one: all of it is there or nothing (PTX ISA: .b128 on sm_70 since 8.3, single-copy atomicity between relaxed accesses of the
// same size), so its first word says whether it has come.
__device__ __forceinline__ uint4 whole(const uint4* p) {
  uint4 v;
  asm volatile("{ .reg .b128 q; ld.relaxed.gpu.global.b128 q, [%4]; mov.b128 {%0, %1, %2, %3}, q; }" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
__device__ __forceinline__ void send_whole(uint4* p, const uint4& v) {
  asm volatile("{ .reg .b128 q; mov.b128 q, {%1, %2, %3, %4}; st.relaxed.gpu.global.b128 [%0], q; }" ::"l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
// Is one of the two halves Empty? (Also yes for a half that is Empty ^ 1 next to an Empty one.) For the words of other cards, whose old kernels may write halves.
__device__ __forceinline__ bool hole(uint32_t w) {
  const uint32_t x = w ^ Empty;
  return ((x - 0x00010001u) & ~x & 0x80008000u) != 0;
}
// Four words of four lanes, each written in one piece.
__device__ __forceinline__ bool gone(const uint4& w) { return w.x == Empty || w.y == Empty || w.z == Empty || w.w == Empty; }
__device__ __forceinline__ uint4 nothing() { return make_uint4(0, 0, 0, 0); }
// Votes and shuffles of a whole warp as one instruction: nvcc makes a call of the __*_sync functions on sm_70, 40 instructions each time.
#define BALLOT(name, compare, kind, letter)                                                                                                         \
  __device__ __forceinline__ uint32_t name(kind a, kind b) {                                                                                       \
    uint32_t r;                                                                                                                                    \
    asm volatile("{ .reg .pred p; setp." compare " p, %1, %2; vote.sync.ballot.b32 %0, p, 0xffffffff; }" : "=r"(r) : letter(a), letter(b)); \
    return r;                                                                                                                                      \
  }
BALLOT(those_not_below, "ge.f32", float, "f")
BALLOT(those_above, "gt.f32", float, "f")
BALLOT(those_at, "eq.f32", float, "f")
BALLOT(those_unlike, "ne.s32", int, "r")
BALLOT(those_alike, "eq.s32", int, "r")
#undef BALLOT
// Do all 32 lanes have nothing `missing`? A lane that has left the launch has no vote.
__device__ __forceinline__ bool all_have(uint32_t missing) { return those_alike(int(missing), 0) == ~0u; }
__device__ __forceinline__ bool all_here() { return all_have(0); }
__device__ __forceinline__ int from_first(int v) {
  int r;
  asm volatile("shfl.sync.idx.b32 %0, %1, 0, 0x1f, 0xffffffff;" : "=r"(r) : "r"(v));
  return r;
}
__device__ __forceinline__ int from_one(int v, int lane) {
  int r;
  asm volatile("shfl.sync.idx.b32 %0, %1, %2, 0x1f, 0xffffffff;" : "=r"(r) : "r"(v), "r"(lane));
  return r;
}
template <int From, int To>
__device__ __forceinline__ float over(float v) {  // the sum over the lanes that differ in the bits From .. To
#pragma unroll
  for (int apart = From; apart >= To; apart >>= 1) v += volta::swap(v, apart);
  return v;
}
__device__ __forceinline__ uint16_t full(float v) {  // to FP16, never Empty
  const uint16_t h = __half_as_ushort(__float2half_rn(v));
  return h == (Empty & 0xffff) ? 0x7e00 : h;
}
__device__ __forceinline__ uint32_t full(float x, float y) { return full(x) | uint32_t{full(y)} << 16; }
// Where some lanes of a warp only meet; __syncwarp of a part of the lanes would be a call.
#define FIRST_LANES_MEET(mask) asm volatile("bar.warp.sync " #mask ";" ::: "memory")
__device__ __forceinline__ float bounded(float v) { return fmaxf(fminf(v, Full), -Full); }
__device__ __forceinline__ float logistic(float v) { return volta::one_over(1.f + volta::two_to(-v * Log2e)); }

// This block is lost, and this thread leaves. The first one to find it out says what was missing, unless another block of the card has done so before, and stops the rounds: `live` becomes 0, so that
// the launches behind this one in the graph return at once, and the room is lost, so that this program does the same in rounds that are launched already: they would find places that are half full.
__device__ __forceinline__ void lose(Shared& s, uint32_t word) {
  if (!atomicExch(&s.lost, 1)) {
    if (!fresh(s.status)) volta::post(s.status, word);
    volta::post(s.live, 0);
    volta::post(s.room_lost, 1);
  }
  LEAVE;
}
// Another block's word that does not come: `limit` ticks after the launch began whoever still waits for one leaves. The status word: in which half of the launch, and what was missing.
__device__ __forceinline__ bool given_up(Shared& s, uint32_t what) {  // in line: a call would leave few registers to what lives across it
  if (clock64() > s.until) lose(s, 0x57A60000u | uint32_t(now(s.at[threadIdx.x >> 5])) << 12 | what);
  return false;
}

__device__ __forceinline__ void one_more(const Go& g, int& counter) {  // this warp has done its part of something others wait for
  __syncwarp();
  in_the_block();
  if (!all_here()) LEAVE;
  if (g.lane == 0) atomicAdd(&counter, 1);
}
}  // namespace
