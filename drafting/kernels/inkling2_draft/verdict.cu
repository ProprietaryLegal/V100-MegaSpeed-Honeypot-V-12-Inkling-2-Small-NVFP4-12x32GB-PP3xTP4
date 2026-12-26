// SPDX-License-Identifier: Apache-2.0
// The verdict on a round of writing: one launch on each card of stage C, the same decision on all four. Every live row's token is chosen (the rule is
// models/inkling2/sampling.py) and compared with the guess that follows the row; then the slot's record, the drafter's orders and the host's answer are written.
//
// 66 blocks have 768 tokens each of this card's quarter of the vocabulary. In a pass every block leaves one entry a row; the last block to arrive puts them together,
// exchanges the card's entry with the three other cards, and decides from the four cards' words. Without filters there is one pass, and only that block waits for anybody.
//
// With filters a row is a small machine: Race finds the largest value + noise; Weigh finds how much probability stands above that token (top-p). A token that falls takes
// everything at or below its own value with it, and the row races again. That is the same choice as filtering first: what a filter leaves is always "all values from some
// line up", so the winner among them is the first token in the race's order that stands above the line. min-p's line is known after the first race. Only top-k needs its
// line before the race: four passes of 256 boxes, a byte of the line each.
//
// Where the head comes in two steps (../inkling2_rank) and no filter is set, each row's best token of this card lies there already: one block does everything.
//
// The drafter makes a block behind every token that ends a chain, and behind the last one that stood when the host has wished for a further block (ink::Wish). The host may write its wish at any moment, so
// one card looks and says it with its rows' entries: all four decide by the same word.
//
// A row behind which the next token of a prompt is given (ink::Round, `hosted`) is not compared: that token stands, whatever was chosen here.
//
// 48 more blocks, one for each row and mix, meanwhile mix the rows' features for the drafter.
#include "inkling2_draft.h"

#include "wire.cuh"

namespace {
using namespace wire;
constexpr int Rows = ink::Rows, Threads = 256, Warps = Threads / 32, Each = 3, Boxes = 256;
constexpr int Scorers = (ink::HeadRows + Threads * Each - 1) / (Threads * Each), Blocks = Scorers + Rows * InkMixes;
constexpr int Packets = ink::Hidden / 8, NoToken = 0x7fffffff;
constexpr float Low = -INFINITY;
static_assert(Scorers == 66 && sizeof(InkRound) == sizeof(ink::Round) && sizeof(InkNow) == 80 && offsetof(InkNow, temperature) % 16 == 0 && Rows * Boxes / 2 <= Items);

enum Step : int32_t { Race, Weigh, Closed };
struct Row {
  uint32_t low;            // key of the lowest value that stays after min-p and top-k
  uint32_t race;           // key of the lowest value that still races: `low`, or just above a token that fell
  uint32_t weighed;        // key of the token in the balance
  int32_t token;           // that token; when Closed, the choice
  float best;              // the row's largest value
  int32_t step;
  uint32_t prefix, above;  // the search for top-k's line: its bytes so far, how many tokens stand above them
};
struct Room {
  uint32_t arrived, pad1[31];  // blocks whose entries lie here in this pass
  uint32_t answers, pad2[31];  // given so far
  Row row[Rows];
  uint4 part[Scorers][Rows];
  uint32_t boxes[Rows][Boxes];
};

struct Args {
  ink::Round* round;
  const ink::Ways* how;
  InkNow* now;
  const float* logits;
  const uint4* feature;
  const float* shares;
  const float* norm[InkMixes];
  char* store;
  int64_t store_bytes;
  InkDraft* draft;
  ink::Verdict* answers;
  Box* box[Cards];
  Room* room;
  uint32_t* status;
  const uint4* ranked;
  const uint64_t* wish;
  int64_t limit;
  int32_t slots, card, ring;
};

// The round's head without its tokens.
struct Head {
  uint32_t step;
  int32_t slot, pos, live;
  uint32_t chain;
  int32_t first, after, hosted;
};
static_assert(offsetof(ink::Round, slot) == 4 && offsetof(ink::Round, live) == 12 && offsetof(ink::Round, chain) == 48 && offsetof(ink::Round, hosted) == 60);
__device__ __forceinline__ Head head_of(const ink::Round* round) {
  const uint4 begins = *reinterpret_cast<const uint4*>(round), ends = *reinterpret_cast<const uint4*>(&round->chain);
  return {begins.x, int32_t(begins.y), int32_t(begins.z), int32_t(begins.w), ends.x, int32_t(ends.y), int32_t(ends.z), int32_t(ends.w)};
}

// What the one thread that ends a round works with. Here, because all 256 threads of a block would keep the registers and the stack for it, and a stack costs time (plan/carry.md).
struct Ending {
  Head head;
  int token[Rows];  // the choices of the rows that stood, the others -1
  int guess[Rows];  // what stands behind each row
  InkNow now;
  InkDraft todo;
};
struct Filters {  // of a turn's way of choosing the part that only the last block asks for
  float top_p, min_p;
  int32_t top_k;  // 0: all
};
struct Shared {
  Ending end;
  Filters filters;
  Row row[Rows];
  uint4 part[Warps][Rows];
  uint4 all[Rows];
  union {
    uint32_t count[Rows * Boxes];
    uint2 pair[Rows * Boxes / 2];
    struct {
      float mixed[Packets][8], square[Warps];  // of a block that mixes
    };
  };
  uint32_t seed[Rows], missing;
  uint2 wish;       // ink::Wish of this slot, as card 0 has seen it
  uint32_t answer;  // the number of the one that ends this pass
  int64_t until;    // so long this block waits for it
  int last;
};

struct Way {  // what every score needs
  float temperature;
  bool greedy;
};

struct Racer {
  float score;
  int32_t token;
  float value, best;  // the token's own value; the largest value there is, whoever has it
};
__device__ __forceinline__ Racer better(const Racer& a, const Racer& b) {  // the largest score, the lowest token on a tie
  const bool other = b.score > a.score || (b.score == a.score && (BREAK == 1 ? b.token > a.token && b.token != NoToken : b.token < a.token));
  return {other ? b.score : a.score, other ? b.token : a.token, other ? b.value : a.value, fmaxf(a.best, b.best)};
}
__device__ __forceinline__ uint4 pack(const Racer& r) { return make_uint4(__float_as_uint(r.score), uint32_t(r.token), __float_as_uint(r.value), __float_as_uint(r.best)); }
__device__ __forceinline__ Racer racer(const uint4& w) { return {__uint_as_float(w.x), int32_t(w.y), __uint_as_float(w.z), __uint_as_float(w.w)}; }

struct Weight {
  uint64_t total, above;
};
__device__ __forceinline__ uint4 pack(const Weight& w) { return make_uint4(uint32_t(w.total), uint32_t(w.total >> 32), uint32_t(w.above), uint32_t(w.above >> 32)); }
__device__ __forceinline__ Weight weight(const uint4& w) { return {w.x | uint64_t(w.y) << 32, w.z | uint64_t(w.w) << 32}; }

__device__ __forceinline__ uint4 join(int step, const uint4& a, const uint4& b) {
  if (step == Race) return pack(better(racer(a), racer(b)));
  const Weight x = weight(a), y = weight(b);
  return pack(Weight{x.total + y.total, x.above + y.above});
}
__device__ __forceinline__ uint4 nothing(int step) { return step == Race ? pack(Racer{Low, NoToken, Low, Low}) : make_uint4(0, 0, 0, 0); }
__device__ __forceinline__ uint4 join_warp(int step, uint4 v) {
#pragma unroll
  for (int apart = 16; apart; apart >>= 1) v = join(step, v, make_uint4(swap(v.x, apart), swap(v.y, apart), swap(v.z, apart), swap(v.w, apart)));
  return v;
}
__device__ __forceinline__ uint64_t mass(float v, float best) { return __float2ull_rn(expf(v - best) * 0x1p40f); }

__device__ __forceinline__ float value(const Args& a, const Way& way, int row, int at) {
  const float v = softcap(a.logits[row * ink::HeadOut + at]);
  return way.greedy ? v : v / way.temperature;
}

// This block's entry for every open row, into the room.
__device__ void scan(const Args& a, Shared& s, const Way& way, int rows, int count) {
  const int t = threadIdx.x, lane = t & 31, base = blockIdx.x * Threads * Each + t, first = a.card * ink::HeadRows;
#pragma unroll 1
  for (int r = 0; r < rows; ++r) {
    const Row row = s.row[r];
    if (row.step == Closed) continue;
    uint4 mine = nothing(row.step);
#pragma unroll 1
    for (int at = base; at < min(count, base + Threads * Each); at += Threads) {
      const float v = value(a, way, r, at);
      const uint32_t k = key(v);
      if (row.step == Race) {
        const uint32_t token = first + at;
        const bool in = k >= row.race;
        mine = join(Race, mine, pack(Racer{!in ? Low : way.greedy ? v : v + noise(s.seed[r], token), in ? int32_t(token) : NoToken, v, v}));
      } else if (k >= (BREAK == 5 ? 0u : row.low)) {
        const uint64_t m = mass(v, row.best);
        mine = join(Weigh, mine, pack(Weight{m, k > row.weighed ? m : 0}));
      }
    }
    mine = join_warp(row.step, mine);
    if (lane == 0) s.part[t >> 5][r] = mine;
  }
  __syncthreads();
  if (t < rows) {
    const int step = s.row[t].step;
    uint4 all = nothing(step);
#pragma unroll 1
    for (int w = 0; w < Warps; ++w) all = join(step, all, s.part[w][t]);
    if (step != Closed) post(&a.room->part[blockIdx.x][t], all);
  }
}

// The four cards' entries of every open row, and what follows from them. Only the last block to arrive does this. ranked: this card's entries lie in s.all already.
__device__ uint32_t settle_rows(const Args& a, Shared& s, const Way& way, int rows, uint32_t number, bool ranked) {
  const int t = threadIdx.x, lane = t & 31, r = t >> 5;
  if (!ranked && r < rows && s.row[r].step != Closed) {  // a warp a row
    const int step = s.row[r].step;
    uint4 mine = nothing(step);
#pragma unroll 1
    for (int b = lane; b < Scorers; b += 32) mine = join(step, mine, fresh(&a.room->part[b][r]));
    mine = join_warp(step, mine);
    if (lane == 0) s.all[r] = mine;
  }
  __syncthreads();
  uint2 wish = make_uint2(0, 0);
  if (t == 2 * rows && a.wish && !a.how) wish = both(a.wish + s.end.head.slot);
  const uint32_t gone = exchange<Threads>(  // two threads a row have two words of each card, and one more has the wish
      a.box, a.card, number, 2 * rows + 1, a.limit, &s.missing,
      [&](int i) { return i == 2 * rows ? wish : i & 1 ? make_uint2(s.all[i >> 1].z, s.all[i >> 1].w) : make_uint2(s.all[i >> 1].x, s.all[i >> 1].y); },
      [&](int c, int i, uint2 v) { s.pair[i * Cards + c] = v; });
  if (gone) return 0xD7A00000u | gone;
  if (t == 0) s.missing = 0, s.wish = s.pair[2 * rows * Cards];
  __syncthreads();
  if (t < rows && s.row[t].step != Closed) {
    Row row = s.row[t];
    uint4 all = nothing(row.step);
#pragma unroll
    for (int c = 0; c < Cards - (BREAK == 4); ++c) {
      const uint2 x = s.pair[2 * t * Cards + c], y = s.pair[(2 * t + 1) * Cards + c];
      all = join(row.step, all, make_uint4(x.x, x.y, y.x, y.y));
    }
    if (row.step == Race) {
      const Racer won = racer(all);
      row.token = won.token, row.best = won.best, row.weighed = key(won.value), row.step = Closed;
      if (!way.greedy) {
        if (s.filters.min_p > 0.f) row.low = max(row.low, key(won.best + logf(s.filters.min_p))), row.race = max(row.race, row.low);
        if (row.weighed < row.low)
          row.step = Race;
        else if (s.filters.top_p < 1.f)
          row.step = Weigh;
      }
      if (won.token == NoToken) row.step = Closed, atomicOr(&s.missing, 0xD7A10000u | 256u << t);
    } else {
      const Weight w = weight(all);
      if (double(w.above) < ceil(double(s.filters.top_p) * double(w.total)))
        row.step = Closed;
      else
        row.race = row.weighed + 1, row.step = Race;
    }
    s.row[t] = row;
  }
  __syncthreads();
  return s.missing;
}

// A row without a token is made of numbers that are none. Which of its kept features hold such numbers too? They come with the round from all three boards, so the first one says where it began
// (shape.py, FEATURE_LAYERS). Only a round that stops the stage comes here.
__device__ uint32_t broken(const Args& a, Shared& s, uint32_t which) {
  const int t = threadIdx.x;
  uint32_t found = 0;
#pragma unroll 1
  for (int i = t; i < ink::Features * Packets; i += Threads)
#pragma unroll 1
    for (int r = 0; r < Rows; ++r) {
      if (!(which >> r & 1)) continue;
      const uint4 w = a.feature[(i / Packets * Rows + r) * Packets + i % Packets];
      const auto none = [](uint32_t two) { return (two & 0x7c00u) == 0x7c00u || (two & 0x7c000000u) == 0x7c000000u; };
      if (none(w.x) || none(w.y) || none(w.z) || none(w.w)) found |= 1u << i / Packets;
    }
  if (found) atomicOr(&s.missing, found);
  __syncthreads();
  const uint32_t all = s.missing;
  __syncthreads();
  return all;
}

// A pass of the search for top-k's line: how many tokens lie in each of 256 boxes, among those whose higher bytes are the line's.
__device__ void fill_boxes(const Args& a, Shared& s, const Way& way, int rows, int count, int shift) {
  const int t = threadIdx.x, base = blockIdx.x * Threads * Each + t;
#pragma unroll 1
  for (int i = t; i < rows * Boxes; i += Threads) s.count[i] = 0;
  __syncthreads();
#pragma unroll 1
  for (int r = 0; r < rows; ++r)
#pragma unroll 1
    for (int at = base; at < min(count, base + Threads * Each); at += Threads) {
      const uint32_t k = key(value(a, way, r, at));
      if (shift == 24 || k >> (shift + 8) == s.row[r].prefix) atomicAdd(&s.count[r * Boxes + ((k >> shift) & 255)], 1u);
    }
  __syncthreads();
#pragma unroll 1
  for (int i = t; i < rows * Boxes; i += Threads)
    if (s.count[i]) atomicAdd(&a.room->boxes[0][i], s.count[i]);
}
__device__ uint32_t settle_boxes(const Args& a, Shared& s, int rows, int shift, uint32_t number) {
  const int t = threadIdx.x;
#pragma unroll 1
  for (int i = t; i < rows * Boxes; i += Threads) {
    s.count[i] = fresh(&a.room->boxes[0][i]);
    post(&a.room->boxes[0][i], 0u);
  }
  __syncthreads();
  uint2 sum = make_uint2(0, 0);
  const uint32_t gone = exchange<Threads>(
      a.box, a.card, number, rows * Boxes / 2, a.limit, &s.missing, [&](int i) { return s.pair[i]; },
      [&](int c, int i, uint2 v) {
        sum = c ? make_uint2(sum.x + v.x, sum.y + v.y) : v;
        if (c == Cards - 1) s.pair[i] = sum;
      });
  if (gone) return 0xD7A00000u | gone;
  if (t < rows) {
    Row row = s.row[t];
    int box = Boxes - 1;
#pragma unroll 1
    for (; box > 0 && row.above + s.count[t * Boxes + box] < uint32_t(s.filters.top_k - (BREAK == 6)); --box) row.above += s.count[t * Boxes + box];
    row.prefix = row.prefix << 8 | box;
    if (shift == 0) row.low = row.race = row.prefix;
    s.row[t] = row;
  }
  __syncthreads();
  return 0;
}

// The host's answer: the flag goes last, over PCIe too.
__device__ void answer(const Args& a, uint32_t step, int slot, uint32_t chain, int rows, const int (&token)[Rows], int certain) {
  if (!a.answers) return;
  ink::Verdict* to = a.answers + step % uint32_t(a.ring);
  uint32_t* w = reinterpret_cast<uint32_t*>(to);
  post(w + 1, uint32_t(slot)), post(w + 2, chain), post(w + 3, uint32_t(rows));
  post(reinterpret_cast<uint4*>(w + 4), make_uint4(token[0], token[1], token[2], token[3]));
  post(reinterpret_cast<uint4*>(w + 8), make_uint4(token[4], token[5], token[6], token[7]));
  post(w + 12, uint32_t(certain));
  __threadfence_system();
  post(w, step);
}

// One thread: a round that decides nothing.
__device__ void dead(const Args& a, Shared& s, const Head& head) {
#pragma unroll
  for (int r = 0; r < Rows; ++r) s.end.token[r] = -1;
  a.draft->enter.live = a.draft->block.live = 0;
  answer(a, head.step, head.slot, head.slot >= 0 && head.slot < a.slots ? a.now[head.slot].chain : 0u, 0, s.end.token, -1);
}

// One thread: which rows stood, and what follows.
__device__ void finish(const Args& a, Shared& s, int rows) {
  const Head head = s.end.head;
  InkNow& now = s.end.now;
  now = a.now[head.slot];
#pragma unroll
  for (int r = 0; r < Rows; ++r) s.end.token[r] = -1;
  int after = a.how ? ink::EndsHere : head.after, stood = 0, certain = -1;
  if (after == ink::YourOwn) {  // the guess for this place of the newest block that was made for this chain
    const int guess = head.pos + rows - 1 - (BREAK == 16 ? now.pos : now.base) + (BREAK == 3);
    after = guess >= 0 && guess < now.count ? now.guess[guess] : ink::EndsHere;
  }
  while (stood < rows && certain < 0) {
    const int guess = stood + 1 < rows ? s.end.guess[stood] : after, chosen = head.hosted >> (ink::GivenFrom + stood) & (BREAK != 20) ? guess : s.row[stood].token;
    s.end.token[stood++] = chosen;
    if (chosen != guess && (BREAK != 11 || stood == rows)) certain = chosen;
  }
  InkDraft& todo = s.end.todo;
  todo = {};
  const int next = a.how ? head.pos + head.live : head.pos + stood, place = a.how ? 0 : head.first + stood;  // the place behind the rows that stood, in the text and in the chain
  todo.enter.step = todo.block.step = head.step, todo.enter.slot = todo.block.slot = head.slot;
  todo.count = a.how ? 0 : BREAK == 9 ? place % Rows : (place + Rows - 1) % Rows + 1;
  todo.from = next - todo.count;
  todo.last = a.how ? Rows - 1 : todo.count - 1;
  const uint32_t lived = a.how ? head.chain : now.chain;
  // A chain goes on: how many guesses of its block are under way behind `next`, if the host has wished for a further one behind the last of them. -1: it has not.
  int known = -1;
  const int last = s.wish.y;
  if (certain < 0 && (s.wish.x == lived || BREAK == 17) && (last == now.base + now.count || BREAK == 19) && next <= last) known = last - next;
  if (certain >= 0) {
    if (a.how) {
      now.temperature = a.how->temperature, now.top_p = a.how->top_p, now.min_p = a.how->min_p, now.top_k = a.how->top_k, now.seed = a.how->seed;
    }
    now.chain = lived + (BREAK != 8), now.pos = next, now.certain = certain;
  } else if (place % Rows == 0) {
    todo.enter.live = Rows;
  }
  if (certain >= 0 || known >= 0) {
#pragma unroll 1
    for (int i = 0; i < known - (BREAK == 18); ++i) todo.block.token[1 + i] = now.guess[next - now.base + i];
    todo.block.first = max(known, 0) - (BREAK == 18 && known > 0);
    now.base = next, now.count = 0;
    a.now[head.slot] = now;
    todo.block.chain = now.chain, todo.block.pos = next, todo.block.token[0] = s.end.token[stood - 1], todo.block.after = ink::EndsHere;
    todo.block.live = todo.enter.live = Rows;
  }
  *a.draft = todo;
  answer(a, head.step, head.slot, lived, stood, s.end.token, certain);
}

// Mix i of a row's features, as one of the drafter's five layers or its Markov head will want it. A block a mix; a thread has two or three of the row's 576 packets of eight numbers.
__device__ void mix(const Args& a, Shared& s, int row, int i) {
  const Head head = head_of(a.round);
  if (a.how || row >= head.live) return;
  const int t = threadIdx.x, lane = t & 31;
  float share[ink::Features], square = 0.f;
#pragma unroll
  for (int f = 0; f < ink::Features; ++f) share[f] = a.shares[(BREAK == 10 && i == 5 ? 4 : i) * ink::Features + f];
#pragma unroll 1
  for (int p = t; p < Packets; p += Threads) {
    uint4 in[ink::Features];  // all under way at once
    float v[8] = {};
#pragma unroll
    for (int f = 0; f < ink::Features; ++f) in[f] = a.feature[(f * Rows + row) * Packets + p];
#pragma unroll
    for (int f = 0; f < ink::Features; ++f) {
      const float2 x0 = floats(in[f].x), x1 = floats(in[f].y), x2 = floats(in[f].z), x3 = floats(in[f].w);
      const float x[8] = {x0.x, x0.y, x1.x, x1.y, x2.x, x2.y, x3.x, x3.y};
#pragma unroll
      for (int j = 0; j < 8; ++j) v[j] = fmaf(share[f], x[j], v[j]);
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) square += v[j] * v[j], s.mixed[p][j] = v[j];
  }
  square = over_warp(square);
  if (lane == 0) s.square[t >> 5] = square;
  __syncthreads();
  square = 0.f;
#pragma unroll
  for (int w = 0; w < Warps; ++w) square += s.square[w];
  const float inverse = rsqrtf(square / ink::Hidden + 1e-6f);
  uint4* to = reinterpret_cast<uint4*>(a.store + head.slot * a.store_bytes) + (i * Rows + (head.first + row) % Rows) * Packets;
#pragma unroll 1
  for (int p = t; p < Packets; p += Threads) {
    const float4 *n = reinterpret_cast<const float4*>(a.norm[i]) + 2 * p, lo = n[0], hi = n[1];
    const float(&x)[8] = s.mixed[p];
    to[p] = make_uint4(halves(x[0] * inverse * lo.x, x[1] * inverse * lo.y), halves(x[2] * inverse * lo.z, x[3] * inverse * lo.w), halves(x[4] * inverse * hi.x, x[5] * inverse * hi.y),
                       halves(x[6] * inverse * hi.z, x[7] * inverse * hi.w));
  }
}

// Four blocks a unit, so at most 64 registers a thread: where one card plays all four, their 4 x 66 scoring blocks must be there at once, because with filters nearly all of them wait for the last.
__global__ void __launch_bounds__(Threads, 4) verdict(const __grid_constant__ Args a) {
  __shared__ Shared s;
  if (blockIdx.x >= Scorers) return mix(a, s, (blockIdx.x - Scorers) / InkMixes, (blockIdx.x - Scorers) % InkMixes);
  if (BREAK == 14 && blockIdx.x == 7) return;
  const int t = threadIdx.x, block = blockIdx.x;
  const Head head = head_of(a.round);
  if (a.how && head.after != ink::EndsHere) {  // the prompt goes on
    if (block + t == 0) a.draft->enter.live = a.draft->block.live = 0;
    return;
  }
  if (head.live <= 0) {
    if (block + t == 0) dead(a, s, head);
    return;
  }
  const int rows = a.how ? 1 : head.live, first = a.how ? head.pos + head.live : head.pos + 1;  // the place of row 0's token
  const int count = min(ink::HeadRows, (BREAK == 7 ? ink::Vocab : ink::Tokens) - a.card * ink::HeadRows);
  Way way;
  Filters filters;
  uint64_t seed;
  if (a.how)
    way.temperature = a.how->temperature, filters = {a.how->top_p, a.how->min_p, a.how->top_k}, seed = a.how->seed;
  else {
    const InkNow& now = a.now[head.slot];
    way.temperature = now.temperature, filters = {now.top_p, now.min_p, now.top_k}, seed = now.seed;
  }
  way.greedy = way.temperature == 0.f;
  if (way.greedy || filters.top_k >= ink::Tokens) filters.top_k = 0;
  if (BREAK == 15) filters = {1.f, 0.f, 0};  // as if nobody had set one
  const bool one_pass = way.greedy || (filters.top_k == 0 && filters.top_p >= 1.f && filters.min_p == 0.f);
  if (t < Rows) {
    s.row[t] = Row{0, 0, 0, NoToken, 0.f, Race, 0, 0};
    s.seed[t] = place_seed(seed, first + t - (BREAK == 2));
    s.end.guess[t] = t + 1 < Rows ? a.round->token[t + 1] : 0;
  }
  if (t == 0) s.end.head = head, s.filters = filters, s.missing = 0, s.answer = fresh(&a.room->answers);  // before this block's first arrival, so before anybody can raise it
  const bool ranked = a.ranked && one_pass;
  if (ranked && block) return;
  if (ranked && t < rows) s.all[t] = a.ranked[t];
  __syncthreads();

  for (int shift = filters.top_k ? 24 : -8;; shift -= shift < 0 ? 0 : 8) {
    if (!ranked) {
      if (shift >= 0)
        fill_boxes(a, s, way, rows, count, shift);
      else
        scan(a, s, way, rows, count);
      __threadfence();
    }
    __syncthreads();
    if (t == 0) ++s.answer, s.last = ranked || atomicAdd(&a.room->arrived, 1u) == Scorers - 1;
    __syncthreads();
    if (s.last) {
      const uint32_t number = fresh(&a.box[a.card]->exchanges) + 1;
      __syncthreads();
      uint32_t wrong = shift >= 0 ? settle_boxes(a, s, rows, shift, number) : settle_rows(a, s, way, rows, number, ranked);
      if (wrong >> 16 == 0xD7A1u && !a.how) wrong = broken(a, s, BREAK == 21 ? 255u : wrong >> 8 & 255u);
      if (t < Rows && (wrong || t >= rows)) s.row[t].step = Closed;
      if (t == 0) post(&a.box[a.card]->exchanges, number), post(&a.room->arrived, 0u);
      __syncthreads();
      bool closed = true;
#pragma unroll
      for (int r = 0; r < Rows; ++r) closed &= s.row[r].step == Closed;
      if (closed && t == 0) {
        if (wrong) {
          tell(a.status, wrong);
          post(reinterpret_cast<uint32_t*>(&a.round->live), 0u);
          dead(a, s, s.end.head);
        } else {
          finish(a, s, rows);
        }
      }
      if (!one_pass) {
        if (t < Rows) a.room->row[t] = s.row[t];
        __threadfence();
        __syncthreads();
        if (t == 0) post(&a.room->answers, s.answer);
      }
      if (closed) return;
    } else {
      if (one_pass) return;
      if (t == 0) {
        s.until = clock64() + 2 * a.limit;  // the last block may have to wait for the other cards itself
        while (!s.missing && fresh(&a.room->answers) != s.answer)
          if (clock64() > s.until) s.missing = 0xD7A20000u, tell(a.status, 0xD7A20000u);
      }
      __syncthreads();
      if (s.missing) return;
      __threadfence();
      if (t < Rows) {
        const uint4 *from = reinterpret_cast<const uint4*>(&a.room->row[t]), lo = fresh(from), hi = fresh(from + 1);
        s.row[t] = Row{lo.x, lo.y, lo.z, int32_t(lo.w), __uint_as_float(hi.x), int32_t(hi.y), hi.z, hi.w};
      }
      __syncthreads();
      bool closed = true;
#pragma unroll
      for (int r = 0; r < Rows; ++r) closed &= s.row[r].step == Closed;
      if (closed) return;
    }
    __syncthreads();
  }
}

bool even(const void* p, int n = 16) { return p && reinterpret_cast<uintptr_t>(p) % n == 0; }
}  // namespace

extern "C" int64_t inkling2_box_bytes(void) { return sizeof(Box); }
extern "C" int64_t inkling2_verdict_room_bytes(void) { return sizeof(Room); }

extern "C" int inkling2_verdict(const InkVerdict* a, cudaStream_t stream) {
  if (!a || !even(a->round) || (a->how && !even(a->how)) || !even(a->now) || a->slots < 1 || a->card < 0 || a->card >= Cards || !even(a->logits) || !even(a->shares, 4) || !even(a->store) ||
      a->store_bytes % 16 || a->store_bytes < 0 || !even(a->draft) || (!a->how && !even(a->feature)) || (a->answers && (!even(a->answers) || a->ring < 1)) || !even(a->room) || !even(a->status, 4) ||
      a->limit <= 0 || (a->ranked && !even(a->ranked)) || (a->wish && !even(a->wish, sizeof(ink::Wish))))
    return cudaErrorInvalidValue;
  Args k{};
  k.round = static_cast<ink::Round*>(const_cast<void*>(a->round)), k.how = static_cast<const ink::Ways*>(a->how), k.now = a->now, k.logits = a->logits;
  k.feature = static_cast<const uint4*>(a->feature), k.shares = a->shares, k.store = static_cast<char*>(a->store), k.store_bytes = a->store_bytes;
  k.draft = a->draft, k.answers = static_cast<ink::Verdict*>(a->answers), k.room = static_cast<Room*>(a->room), k.status = a->status, k.limit = a->limit;
  k.slots = a->slots, k.card = a->card, k.ring = a->ring, k.ranked = static_cast<const uint4*>(a->ranked), k.wish = static_cast<const uint64_t*>(a->wish);
  for (int i = 0; i < InkMixes; ++i) {
    if (!even(a->norm[i])) return cudaErrorInvalidValue;
    k.norm[i] = a->norm[i];
  }
  for (int c = 0; c < Cards; ++c) {
    if (!even(a->box[c])) return cudaErrorInvalidValue;
    k.box[c] = static_cast<Box*>(a->box[c]);
  }
  verdict<<<Blocks, Threads, 0, stream>>>(k);
  return cudaGetLastError();
}
