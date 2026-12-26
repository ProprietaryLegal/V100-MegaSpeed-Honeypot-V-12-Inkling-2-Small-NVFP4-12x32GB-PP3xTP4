// SPDX-License-Identifier: Apache-2.0
// The stages of the tests, step by step as real kernels would do them, on the toy model of toy.h: wait for a start, take a round from the board before, work for a given time, send
// it on, judge, draft; and the pieces of a chunk. Written once. cards.cu runs each step as a kernel in a recorded graph on a real queue, threads.cpp runs the same steps in threads.
//
// Every card of a board does the whole of it for itself; card 0 of stage C speaks to the host. Whatever passes between boards goes through pinned memory with a flag, one landing
// for each of four rounds and two chunks. What must never happen (a landing written over before it was taken) is looked for and reported like a wait that ran out.
#pragma once
#ifndef __CUDA_ARCH__
#include <time.h>
#endif

#include "../post.h"
#include "toy.h"

namespace ink::run::stages {
using toy::Now;
constexpr int Landings = 4, Heaps = 2, MostRead = 256, Stamps = 65536;

// ---- one word read or written that another party writes or reads
TOY uint32_t fresh(const uint32_t* p) {
#ifdef __CUDA_ARCH__
  return *const_cast<const volatile uint32_t*>(p);
#else
  return __atomic_load_n(p, __ATOMIC_ACQUIRE);
#endif
}
TOY void lay(uint32_t* p, uint32_t v) {
#ifdef __CUDA_ARCH__
  *const_cast<volatile uint32_t*>(p) = v;
#else
  __atomic_store_n(p, v, __ATOMIC_RELAXED);
#endif
}
TOY void fence() {
#ifdef __CUDA_ARCH__
  __threadfence_system();
#endif
}
TOY void raise(uint32_t* p, uint32_t v) {  // everything written before is there when the flag is
#ifdef __CUDA_ARCH__
  __threadfence_system();
  *const_cast<volatile uint32_t*>(p) = v;
#else
  __atomic_store_n(p, v, __ATOMIC_RELEASE);
#endif
}
TOY uint64_t nanos() {
#ifdef __CUDA_ARCH__
  uint64_t t;
  asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t));
  return t;
#else
  timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return uint64_t(t.tv_sec) * 1'000'000'000 + t.tv_nsec;
#endif
}
TOY void rest() {
#ifndef __CUDA_ARCH__
  const timespec t{0, 20'000};
  nanosleep(&t, nullptr);
#endif
}
TOY void work_until(uint64_t t) {
  while (nanos() < t) rest();
}
template <class T>
TOY void tell(T* to, const T& from) {  // a record for the host, its first word last
  const uint32_t* words = reinterpret_cast<const uint32_t*>(&from);
  uint32_t* there = reinterpret_cast<uint32_t*>(to);
  fence();
  for (size_t i = 1; i < sizeof(T) / 4; ++i) lay(there + i, words[i]);
  raise(there, words[0]);
}
TOY uint64_t fresh(const uint64_t* p) {
#ifdef __CUDA_ARCH__
  return *const_cast<const volatile uint64_t*>(p);
#else
  return __atomic_load_n(p, __ATOMIC_ACQUIRE);
#endif
}
TOY void tell(Block* to, const Block& from) {  // its first two words last, and at once
  const uint32_t* words = reinterpret_cast<const uint32_t*>(&from);
  fence();  // a block may be written over only after the verdict before it can be read
  for (size_t i = 2; i < sizeof(Block) / 4; ++i) lay(reinterpret_cast<uint32_t*>(to) + i, words[i]);
  const uint64_t flag = uint64_t(words[1]) << 32 | words[0];
#ifdef __CUDA_ARCH__
  __threadfence_system();
  *reinterpret_cast<volatile uint64_t*>(to) = flag;
#else
  __atomic_store_n(reinterpret_cast<uint64_t*>(to), flag, __ATOMIC_RELEASE);
#endif
}

struct Landing {  // a round between two boards
  Round head;
  uint32_t state[2][Rows];
  uint32_t flag, taken, pad[2];
};
struct Heap {  // a chunk between two boards
  Round head;
  Ways how;
  int32_t token[MostRead];
  uint32_t state[2][MostRead];
  uint32_t flag, taken, pad[2];
};
struct Pains {  // how long everything takes, and what goes wrong on purpose
  uint32_t round_ns[Rows + 1], draft_ns, piece_ns[Sizes];
  float often[Guesses];  // how often a guess is right (toy.h)
  uint32_t silent;     // the round after whose work this card says nothing: not to the next board, nor to the host; 0: none
  uint32_t lost, lost_chunk;  // the round, and the chunk, that this card, the one that speaks, makes of nothing (`of_nothing`); 0: none
  uint32_t limit_us;   // how long a step waits for its flag
};
struct Card {  // everything a card remembers, in its own memory
  uint32_t step, chunk;
  Round head;
  int32_t known;  // stage C: of a further block the guesses that are under way
  uint32_t state[Stages][Rows];
  Heap work;
  Pains pains;
};
// What every step is handed.
struct All {
  Card* card;
  uint32_t* ring;             // stage A or B: its states, [seats][32]
  Now* now;                   // stage C, [seats]
  int32_t* text;              // stage C, [seats][longest]
  Landing *from, *to;         // [Landings]
  uint32_t* word;             // stage B and stage C, [Landings]: what card 0 says of each round to the three others
  Heap *heap_from, *heap_to;  // [Heaps]
  PostC post;
  uint32_t* status;
  uint64_t *begin, *end;      // [Stamps] by step: when the round's start or state was seen here; when its state or verdict left. Null: not on this card
  int32_t seats, longest, stage, size;
  int32_t speaks;             // 1: this card tells the host
  int32_t rail;               // the card's place in its stage
};

// Why a card gives up: 1 no start, 2 no round from the board before, 3 no chunk; 4 the round and 5 the chunk before in this landing was not taken; 6 no word from card 0.
TOY uint32_t trouble(uint32_t what, uint32_t number) { return 0x51000000u | what << 20 | (number & 0xfffffu); }
TOY bool await(const All& a, const uint32_t* flag, uint32_t number, uint32_t what) {
  if (fresh(flag) == number) return fence(), true;
  const uint64_t until = nanos() + uint64_t(a.card->pains.limit_us) * 1000;
  while (fresh(flag) != number) {
    if (nanos() > until) return raise(a.status, trouble(what, number)), false;
    rest();
  }
  return fence(), true;
}
TOY void stamp(uint64_t* at, uint32_t step) {
  if (at) at[step % Stamps] = nanos();
}

// ---- a round

TOY void start_round(const All& a) {
  Card& c = *a.card;
  const uint32_t n = ++c.step;
  const Round* from = a.post.start + n % StepRing;
  c.head.live = 0;
  if (!await(a, &from->step, n, 1)) return;
  c.head = *from;
  stamp(a.begin, n);
}
// The host's words may change while the four cards of a board look, so card 0 looks and tells the others. What it has seen in round n, below 16.
TOY uint32_t as_card_0_sees_it(const All& a, uint32_t n, uint32_t seen) {
  uint32_t* const word = a.word + n % Landings;
  if (!a.rail) return raise(word, n << 4 | seen), seen;
  const uint64_t until = nanos() + uint64_t(a.card->pains.limit_us) * 1000;
  for (;;) {
    const uint32_t w = fresh(word);
    if (w >> 4 == (n & 0xfffffffu)) return w & 15;
    if (nanos() > until) return raise(a.status, trouble(6, n)), 1;
    rest();
  }
}
// Stage B: has this round's chain ended by the host's word?
TOY bool dead_by_word(const All& a, const Round& r, uint32_t n) { return as_card_0_sees_it(a, n, !a.rail && int32_t(uint32_t(r.chain) - fresh(a.post.alive + r.slot)) < 0); }
// Stage C, behind a verdict that lets the chain go on: how many guesses are under way for a further block to go on from; -1: there is no wish.
TOY int32_t wished(const All& a, const Round& r, uint32_t n) {
  int32_t known = -1;
  if (!a.rail) {
    const uint64_t w = fresh(reinterpret_cast<const uint64_t*>(a.post.wish + r.slot));
    known = toy::goes_on(a.now[r.slot], {uint32_t(w), int32_t(w >> 32)}, r.pos + r.live);
  }
  return int32_t(as_card_0_sees_it(a, n, uint32_t(known + 1))) - 1;
}
TOY void take_round(const All& a) {
  Card& c = *a.card;
  const uint32_t n = ++c.step;
  Landing& from = a.from[n % Landings];
  c.head.live = 0;
  if (!await(a, &from.flag, n, 2)) return;
  stamp(a.begin, n);
  c.head = from.head;
  for (int s = 0; s < a.stage; ++s)
    for (int i = 0; i < Rows; ++i) c.state[s][i] = from.state[s][i];
  raise(&from.taken, n);
  if (a.stage == 1 && c.head.live && dead_by_word(a, c.head, n)) c.head.live = 0;
  if (a.stage == 2 && c.head.live && uint32_t(c.head.chain) != a.now[c.head.slot].chain) c.head.live = -1;  // dead: a verdict, nothing else
}
TOY void work_round(const All& a) {
  Card& c = *a.card;
  const Round& h = c.head;
  if (h.live <= 0) return;
  const uint64_t t0 = nanos();
  if (a.stage < 2)
    for (int i = 0; i < h.live; ++i) c.state[a.stage][i] = toy::row(a.ring + h.slot * toy::Ring, h.pos + i, a.stage ? c.state[0][i] : uint32_t(h.token[i]) + 1);
  work_until(t0 + c.pains.round_ns[h.live]);
}
TOY void send_round(const All& a) {
  Card& c = *a.card;
  const uint32_t n = c.step;
  Landing& to = a.to[n % Landings];
  if (n > Landings && fresh(&to.taken) != n - Landings) return raise(a.status, trouble(4, n));
  to.head = c.head;
  for (int s = 0; s <= a.stage; ++s)
    for (int i = 0; i < Rows; ++i) to.state[s][i] = c.state[s][i];
  if (n == c.pains.silent) return;
  raise(&to.flag, n);
  stamp(a.end, n);
}
// A card that has waited in vain says so and lets go; what follows goes on with what is not there, and the host hears another word than the right one.
TOY void of_nothing(const All& a, uint32_t number, Verdict& v) {
  raise(a.status, trouble(2, number));
  if (v.rows) ++v.token[v.rows - 1];
  if (v.certain >= 0) v.certain = v.token[v.rows - 1];
}
TOY void judge(const All& a) {
  Card& c = *a.card;
  const Round r = c.head;
  Now& now = a.now[r.slot];
  int32_t* text = a.text + int64_t(r.slot) * a.longest;
  Verdict v{};
  v.step = c.step, v.slot = r.slot, v.chain = int32_t(now.chain), v.certain = -1;
  for (int i = 0; i < r.live; ++i) {
    const int32_t p = r.pos + i;
    text[p] = r.token[i];
    now.ring[0][p % toy::Ring] = c.state[0][i], now.ring[1][p % toy::Ring] = c.state[1][i];
    int32_t t = toy::word(now.seed, p, toy::row(now.ring[2], p, c.state[1][i]), text);
    int32_t guess = i + 1 < r.live ? r.token[i + 1] : r.after;
    const int32_t in_block = p - now.block_for;
    if (guess == YourOwn) guess = now.block_for >= 0 && in_block < Guesses ? now.block[in_block] : EndsHere;
    if (r.hosted >> (GivenFrom + i) & 1) t = guess;
    v.token[v.rows++] = t;
    if (t != guess) {
      v.certain = t, ++now.chain, text[p + 1] = t;
      break;
    }
  }
  c.known = v.certain >= 0 ? 0 : v.rows ? wished(a, r, c.step) : -1;
  c.head.live = c.known >= 0 ? v.rows : 0;  // what the drafter goes by
  if (c.head.live) text[r.pos + v.rows] = v.token[v.rows - 1];
  if (!a.speaks || c.step == c.pains.silent) return;
  stamp(a.end, c.step);
  if (c.step == c.pains.lost) of_nothing(a, c.step, v);
  tell(const_cast<Verdict*>(a.post.verdict) + c.step % StepRing, v);
}
TOY void block_for(const All& a, int32_t slot, int32_t anchor, int32_t known) {
  const uint64_t t0 = nanos();
  Now& now = a.now[slot];
  Block b{};
  toy::draft(now, a.text + int64_t(slot) * a.longest, anchor, known, a.card->pains.often, &b);
  b.chain = now.chain, b.slot = slot;
  now.block_for = anchor;
  for (int i = 0; i < Guesses; ++i) now.block[i] = b.token[i];
  work_until(t0 + a.card->pains.draft_ns);
  if (a.speaks) tell(const_cast<Block*>(a.post.block) + slot, b);
}
TOY void draft_round(const All& a) {
  const Round& h = a.card->head;
  if (h.live > 0) block_for(a, h.slot, h.pos + h.live, a.card->known);
}

// ---- a chunk

TOY void take_chunk(const All& a) {
  Card& c = *a.card;
  const uint32_t n = ++c.chunk;
  c.work.head.live = 0;
  if (a.stage == 0) {
    const Chunk& from = a.post.chunk[n % ChunkRing];
    if (!await(a, &from.head.step, n, 3)) return;
    c.work.head = from.head, c.work.how = from.how;
    for (int i = 0; i < from.head.live; ++i) c.work.token[i] = from.token[i];
    return;
  }
  Heap& from = a.heap_from[n % Heaps];
  if (!await(a, &from.flag, n, 3)) return;
  c.work.head = from.head, c.work.how = from.how;
  for (int i = 0; i < from.head.live; ++i) {
    c.work.token[i] = from.token[i];
    for (int s = 0; s < a.stage; ++s) c.work.state[s][i] = from.state[s][i];
  }
  raise(&from.taken, n);
}
TOY void work_chunk(const All& a) {
  Card& c = *a.card;
  const Round& h = c.work.head;
  const uint64_t t0 = nanos();
  for (int i = 0; i < h.live; ++i) {
    const int32_t at = h.pos + i;
    const uint32_t s = toy::row(a.stage < 2 ? a.ring + h.slot * toy::Ring : a.now[h.slot].ring[2], at, a.stage ? c.work.state[a.stage - 1][i] : uint32_t(c.work.token[i]) + 1);
    if (a.stage < 2) c.work.state[a.stage][i] = s;
    else {
      Now& now = a.now[h.slot];
      a.text[int64_t(h.slot) * a.longest + at] = c.work.token[i];
      now.ring[0][at % toy::Ring] = c.work.state[0][i], now.ring[1][at % toy::Ring] = c.work.state[1][i];
    }
  }
  work_until(t0 + c.pains.piece_ns[a.size]);
}
TOY void copy_chunk(const All& a) {
  Card& c = *a.card;
  const uint32_t n = c.work.head.step;
  Heap& to = a.heap_to[n % Heaps];
  if (n > Heaps && fresh(&to.taken) != n - Heaps) return raise(a.status, trouble(5, n));
  to.head = c.work.head, to.how = c.work.how;
  for (int i = 0; i < c.work.head.live; ++i) {
    to.token[i] = c.work.token[i];
    for (int s = 0; s <= a.stage; ++s) to.state[s][i] = c.work.state[s][i];
  }
  raise(&to.flag, n);
}
TOY void choose(const All& a) {
  const Round h = a.card->work.head;
  if (!h.live) return;
  Now& now = a.now[h.slot];
  int32_t* text = a.text + int64_t(h.slot) * a.longest;
  now.seed = uint32_t(a.card->work.how.seed);
  const int32_t last = h.pos + h.live - 1;
  Verdict v{};
  v.step = h.step, v.slot = h.slot, v.chain = h.chain, v.rows = 1;
  v.certain = v.token[0] = toy::word(now.seed, last, now.ring[2][last % toy::Ring], text);
  now.chain = uint32_t(h.chain) + 1, text[last + 1] = v.certain;
  if (a.speaks && uint32_t(h.step) == a.card->pains.lost_chunk) of_nothing(a, h.step, v);
  if (a.speaks) tell(const_cast<Verdict*>(a.post.first) + h.step % ChunkRing, v);
  block_for(a, h.slot, last + 1, 0);
}

// As at the start of the engine: nothing counted, no chain anywhere, garbage in all histories. No queue may be at work.
TOY void clear(const All& a, const Pains& pains) {
  Card& c = *a.card;
  c.step = c.chunk = 0, c.head.live = 0, c.pains = pains;
  for (int i = 0; i < a.seats; ++i) {
    if (a.ring)
      for (int k = 0; k < toy::Ring; ++k) a.ring[i * toy::Ring + k] = 0xDEADBEEFu + k;
    if (!a.now) continue;
    a.now[i].chain = 0, a.now[i].block_for = -1, a.now[i].seed = 0;
    for (int s = 0; s < Stages; ++s)
      for (int k = 0; k < toy::Ring; ++k) a.now[i].ring[s][k] = 0xDEADBEEFu + k;
  }
  *a.status = 0;
}

// ---- what a test asks for, the same for threads and cards

constexpr int MostPiecesHere = 4;
struct PlayCard {
  int32_t device, stage, rail, nodes;  // nodes: kernels of a round's graph, filled up with idle ones
  All all;
  void* queue[Queues];
  void* round;
  void* piece[Sizes][MostPiecesHere];  // take, work, then on A and B the copy, on C the choice
};
struct PlayPost {
  PostC post;
  Landing* landing;  // [2][Cards][Landings]
  Heap* heap;        // [2][Cards][Heaps]
  uint64_t* stamp;   // [Stages][begin, end][Stamps]
  uint32_t* word;    // [stages B and C][Landings]
  int32_t seats, longest;
};
struct Calls {  // what the runner launches with
  void *bind, *go, *mark;
};

inline All all_of(const PlayCard& c, const PlayPost& p) {
  All a{};
  const int s = c.stage;
  if (s > 0) a.from = p.landing + ((s - 1) * Cards + c.rail) * Landings, a.heap_from = p.heap + ((s - 1) * Cards + c.rail) * Heaps;
  if (s < 2) a.to = p.landing + (s * Cards + c.rail) * Landings, a.heap_to = p.heap + (s * Cards + c.rail) * Heaps;
  a.post = p.post, a.status = const_cast<uint32_t*>(p.post.status) + s * Cards + c.rail, a.stage = s, a.speaks = s == 2 && c.rail == 0, a.rail = c.rail, a.word = p.word + (s == 2) * Landings;
  if (c.rail == 0) a.begin = p.stamp + s * 2 * Stamps, a.end = a.begin + Stamps;
  a.seats = p.seats, a.longest = p.longest;
  return a;
}
// The host's part of a new beginning: no flag stands in the pinned memory.
inline void wipe(PlayPost& p) {
  std::memset(static_cast<void*>(p.post.start), 0, StepRing * sizeof(Round));
  std::memset(static_cast<void*>(const_cast<Verdict*>(p.post.verdict)), 0, StepRing * sizeof(Verdict));
  std::memset(static_cast<void*>(const_cast<Verdict*>(p.post.first)), 0, ChunkRing * sizeof(Verdict));
  std::memset(static_cast<void*>(const_cast<Block*>(p.post.block)), 0, p.seats * sizeof(Block));
  for (int i = 0; i < ChunkRing; ++i) p.post.chunk[i].head.step = 0;
  std::memset(p.post.mark, 0, Stages * Queues * Cards * MarkApart * sizeof(uint32_t));
  std::memset(const_cast<uint32_t*>(p.post.status), 0, Stages * Cards * sizeof(uint32_t));
  std::memset(p.post.alive, 0, p.seats * sizeof(uint32_t));
  std::memset(static_cast<void*>(p.post.wish), 0, p.seats * sizeof(Wish));
  std::memset(p.word, 0xff, 2 * Landings * sizeof(uint32_t));
  for (int i = 0; i < 2 * Cards * Landings; ++i) p.landing[i].flag = p.landing[i].taken = 0;
  for (int i = 0; i < 2 * Cards * Heaps; ++i) p.heap[i].flag = p.heap[i].taken = 0;
  std::memset(p.stamp, 0, Stages * 2 * Stamps * sizeof(uint64_t));
}
}  // namespace ink::run::stages
