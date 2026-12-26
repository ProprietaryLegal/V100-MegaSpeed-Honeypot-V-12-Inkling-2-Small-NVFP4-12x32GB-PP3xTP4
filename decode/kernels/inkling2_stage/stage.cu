// SPDX-License-Identifier: Apache-2.0
// Halves of layers of writing, one after the other in one launch, for rounds of one to four rows.
//
// The experts' half: the four cards' parts of the attention's output become the state and the experts' input, the router chooses, the experts of all rows are read and multiplied,
// and this card's part of their sum goes to all four cards. The attention's half of a LOCAL layer: the same with the experts' output of the layer before; the wide matrix gives
// queries, keys, values, bias and gate, the attention runs over the ring, and this card's part of the out matrix's product goes to all four cards. Together they do the work of six
// launches (inkling2_settle twice, inkling2_dense twice, inkling2_attend, inkling2_experts) and leave the same things in the same places.
//
// What is new: the memory is meant never to stand still. 80 blocks stay, one a unit, each with sixteen readers (reader.cuh) that always have the next piece of weights on its way,
// and four clerks (clerk.cuh, route.cuh, look.cuh) that do all the rest beside them. No barrier over the card: whoever needs a word of another block reads its place until it no
// longer holds Empty. One program for all halves, because the cards keep 128 KB of program near the units: what does not fit comes from memory again at every launch.
//
// Same bits every time and on all four cards: every sum has a fixed order. A row's bits may depend on which other rows are in its round: nine pieces of an expert's second
// matrix go to eight warps, so where a piece is added depends on how many different experts stand before it.
#include <cstring>
#include <map>

#include "global.cuh"
#include "look.cuh"
#include "reader.cuh"
#include "route.cuh"
#include "stage.h"

namespace {
// This warp goes on to the next half.
__device__ __forceinline__ void on(Shared& s, const Go& g) {
  __syncwarp();
  if (g.lane == 0) tell(s.at[g.warp], g.h + 1);
  __syncwarp();
}
// A clerk's work in an attention's half once the input is there: its share of the attention, then the gated values of one key head and of the other for the unit's readers.
__device__ __forceinline__ void attend(const Run& run, Shared& s, Go& g) {
  if (run.half[g.h].attends == 3) return;  // that is a launch of its own, the next one
  if (run.half[g.h].attends == 1) {
    look::tile(run, s, g), g.look(s);
  } else if (g.warp == 0 && g.lane == 0) {  // an attention that was made elsewhere counts too, for the halves behind it
    atomicAdd(&s.met, Clerks), atomicAdd(&s.heard, Clerks), atomicAdd(&s.ready, Clerks), atomicAdd(&s.weighed, Clerks);
  }
  // The parts of both key heads first, then the gated values of both. In turn, head by head, the second head's parts lay there for 5 thousand ticks, because the same clerks waited for the first
  // head's gate; and looked at in turn with that, each of the two was seen a whole question later (line-r1b, line-r2, 2026-12-26).
#pragma unroll 1
  for (int h = 0; h < ink::KeyHeadsCard && run.half[g.h].attends == 1; ++h) look::join(run, s, run.room->set[g.turn], g, h), g.look(s);
#pragma unroll 1
  for (int h = 0; h < ink::KeyHeadsCard; ++h) {
    gated(run, s, g, h), g.look(s);
    one_more(g, s.there[1 + h]);
    FINE(25 + h);
  }
}
// And in an experts' half: the parts of the scores, each row's eight, the table.
__device__ __forceinline__ void choose(const Run& run, Shared& s, Go& g) {
  if (g.warp < g.live) pick(run, run.half[g.h], s, g, g.warp), g.look(s);
  MARK(6);
  if (g.warp == 0) s.experts.zero[g.lane] = nothing();  // the half before had something else there, and is through with it since this half's input came
  if (g.live > 1 && g.warp < g.live) one_more(g, s.picks_there);
  else __syncwarp();
  if (g.warp == 0) tabulate(run.half[g.h], s, g);
  else UNTIL(now(s.table_there) == g.h + 1);
  MARK(7);
}
// All of a clerk's work, in the order in which it does it. True: it has found the round dead.
__device__ __forceinline__ bool serve(const Run& run, Shared& s) {
  Go g;
  bool laid = false, over = false;  // this clerk comes from the settle in front of a global layer; it has found the round dead
again:
#pragma unroll 1
  for (g.look(s); g.h < run.count; on(s, g), g.look(s)) {
    if (g.h) UNTIL(now(s.wiped) >= Clerks * g.h);
    if (!laid) {
      MARK(0);
      if (run.half[g.h].attends == 3) break;
      if (g.unit < Chunks && !run.half[g.h].ready) settle(run, run.half[g.h], s, run.room->set[g.turn], run.room->set[(g.turn + Sets - 1) % Sets], g, g.warp), g.look(s);
#if IDLE
      // The whole input is 9 KB a row, and every question for it goes through the same line as the sums that the unit's other clerk waits for: with three clerks asking all the time a question for
      // those sums took 1,400 ticks at one row, 900 at three (line-s6, 2026-12-26).
      if (g.unit < Chunks && !run.half[g.h].ready) {
        if (g.warp == 0 && g.lane == 0) tell(s.mixed, g.h + 1);
        if (g.warp >= g.live) ASLEEP_UNTIL(now(s.mixed) > g.h);
      }
#endif
    }
    uint32_t first = 0;  // of the input
#pragma unroll 1
    for (int k = 0; k < g.live && run.half[g.h].attends != 2; ++k) {
      Wanted w = input(run, s, g, k);
      bool more = run.half[g.h].attends == 3 && g.unit >= global::Both, other = more && g.unit > global::Both;  // K's or V's input, behind the first one or alone
#pragma unroll 1
      while (true) {
        if (other) global::other(w, g.unit), more = false;
        first = fetch(s, w, 0x200);
        if (!more) break;
        other = true;
      }
    }
    __syncwarp();
    in_the_block();
    over = first == Stop;
    if (!all_have(over)) {
      if (!over) LEAVE;  // other lanes have
      break;
    }
    if (g.lane == 0) atomicAdd(&s.there[0], 1);
    MARK(4);
#ifdef QUIET  // the clerks sleep so many ticks behind the input: do they slow the readers?
    for (const long long until = clock64() + QUIET; clock64() < until;) asm volatile("nanosleep.u32 500;");
#endif
    if (!run.half[g.h].attends) choose(run, s, g), g.look(s);
    if (run.half[g.h].attends == 1) look::bring(run.half[g.h], s, g), g.look(s);
    prepare_next(run, run.half[g.h], s, run.room->set[g.turn], run.room->set[(g.turn + Sets - 1) % Sets], g, g.warp);  // while the readers are at the first strips or experts
    g.look(s);
    if (run.half[g.h].attends) {
      attend(run, s, g);
    } else {
      if (g.unit == 0 && g.warp == 0 && run.half[g.h].route) write_down(s, run.half[g.h].route, g);
      MARK(8);
      carry(run, s, run.room->set[g.turn], g, g.warp);
    }
    MARK(10);
  }
  if (over) {
    if (!all_here()) LEAVE;
    return true;
  }
  // A half in front of a global layer, the last one of a launch, has a settle of its own. It stands behind the program that runs in every half: a unit keeps 128 KB near it.
  if (g.h < run.count) {
    if (g.unit < Chunks) global::settle(run, run.half[g.h], s, run.room->set[g.turn], run.room->set[(g.turn + Sets - 1) % Sets], g, g.warp);
    laid = true;
    goto again;
  }
  if (threadIdx.x == 0) run.room->turn[blockIdx.x] = (s.turn + run.count) % Sets;
  // In front of a global layer the list has sent no letters, its products lie in this card's memory: if the round is dead that layer's launch need not look at them.
  if (run.told[0] && g.unit == 0 && g.warp == 0 && run.half[run.count - 1].attends == 3) {
    const Said said{run.told[0] + run.first + run.count};
    uint32_t dead;
    while ((dead = said.ask(s)) > 1 && !given_up(s, 0x10)) {}
    if (g.lane == 0 && dead) volta::post(s.live, 0);
  }
  return false;
}
__device__ __forceinline__ void read(const Run& run, Shared& s, Hand& have) {
  Go g;
#pragma unroll 1
  for (g.look(s); g.h < run.count; on(s, g), g.look(s)) {
    have.place = 0;  // the readers of a team count alike from here on
    read_dense(run, run.half[g.h], s, g, have);
    g.look(s);
    if (!run.half[g.h].attends) read_experts(run, run.half[g.h], s, g, have);
    if (run.alive && g.unit == Units - 1 && g.warp == Clerks) g.look(s), tell_the_cards(run, s, g);  // a reader, because it has time now: the machine's memory answers after more than a microsecond, and
                                                                                                     // a clerk that waited for it would send the word later than the last letters
  }
}

__global__ void __launch_bounds__(Threads, 1) inkling2_stage_kernel(const __grid_constant__ Run run) {
  extern __shared__ __align__(16) unsigned char raw[];
  Shared& s = *reinterpret_cast<Shared*>(raw);
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int4 head = *reinterpret_cast<const int4*>(run.round);  // step, slot, pos, live
  int live = head.w;
  if (live > Few) {  // more rows than the program takes: refused, and live = 0 stops the graph
    volta::post(run.status, 0x57A60F00u);
    volta::post(reinterpret_cast<uint32_t*>(&run.round->live), 0);
    live = 0;
  }
  Hand have;
  have.place = 0;
  if (live && warp >= Clerks) {
    if (lane < StripPlaces) s.strips[warp - Clerks][lane] = __ldg(&run.room->strips[blockIdx.x][warp - Clerks][lane]);
    __syncwarp();
    ask_first(run, s, 0, blockIdx.x, warp - Clerks, lane, have);
  }
  // The shared memory is made ready before anybody meets.
  if (warp < 2 * (Lags + Few)) s.line[warp / (Lags + Few)][warp % (Lags + Few)][lane] = Empty;
  if (warp == 14 && lane < Places * Teams) s.arrived[lane / Teams][lane % Teams] = 0, reinterpret_cast<uint32_t*>(s.full)[lane] = 0;
  if (lane == 0) s.at[warp] = 0;
  if (warp == 15 && lane == 0) {
    s.slot = head.y, s.pos = head.z, s.rows = live, s.none = 0, s.step = head.x, s.ended = 0;
    s.there[0] = s.there[1] = s.there[2] = s.wiped = s.met = s.heard = s.ready = s.weighed = s.table_there = s.gs_there = s.picks_there = s.mixed = s.routed = s.lost = 0, s.act_there = 0;
    s.until = clock64() + run.limit, s.status = run.status, s.live = reinterpret_cast<uint32_t*>(&run.round->live), s.room_lost = &run.room->lost;
    const uint32_t lost = fresh(s.room_lost);
    s.turn = lost == Empty ? int(run.room->turn[blockIdx.x]) : -1;
    if (live && lost != Empty && blockIdx.x == 0) {  // a launch of an earlier round has waited in vain, and nobody has set the room back
      if (!fresh(s.status)) volta::post(s.status, 0x57A60F01u);
      volta::post(s.live, 0);
    }
  }
  __syncthreads();  // the only meeting of all warps; from here on words in shared memory say who is done
  if (!live || now(s.turn) < 0) return;
  if (warp >= Clerks) read(run, s, have);
  else if (serve(run, s)) end_here(run, s);
}

bool even(const void* p, int n = 16) { return p && reinterpret_cast<uintptr_t>(p) % n == 0; }
bool known(int bits) { return bits == 11 || bits == 9 || bits == 8; }

// Where a half works and whom it tells; false: something in it cannot be right.
bool place(const InkHalf& g, Half& k) {
  if (!even(g.round) || !even(g.part) || g.card < 0 || g.card >= Cards || !even(g.out[0]) || !even(g.out[1]) || !even(g.out[2]) || !even(g.room, 128) || !even(g.status, 4) || g.limit <= 0) return false;
  k.out[0] = static_cast<uint4*>(g.part);
  for (int c = 0; c < Cards - 1; ++c) k.out[c + 1] = static_cast<uint4*>(g.out[c]);
  return true;
}
// And the end of the half before, with which it begins.
bool end(const InkHalf& g, Half& k) {
  if (!even(g.mail) || !even(g.table) || !even(g.history) || g.slot_bytes < 0 || g.slot_bytes % 16 || !even(g.partial) || g.done < 1 || g.done > MaxBlocks || (g.keep && g.done == MaxBlocks) ||
      !even(g.blocks) || (g.tap && !even(g.tap)) || !even(g.scores) || (g.x && !even(g.x)))
    return false;
  if (g.next_asks && ((g.next_asks != 1 && g.next_asks != 3) || !even(g.next_table) || !even(g.next_scores) || (g.next_history && (!even(g.next_history) || !even(g.next_before))))) return false;
  for (int c = 0; c < Cards; ++c) k.from[c] = c == g.card ? static_cast<uint32_t*>(g.part) : static_cast<uint32_t*>(g.mail) + c * ink::Rows * Pairs;
  k.table = static_cast<const float4*>(g.table), k.next_table = static_cast<const float4*>(g.next_table);
  k.next_before = static_cast<uint32_t*>(g.next_before);
  k.history = static_cast<char*>(g.history), k.next_history = static_cast<const char*>(g.next_history), k.slot_bytes = g.slot_bytes;
  k.partial = static_cast<float2*>(g.partial), k.blocks = static_cast<uint32_t*>(g.blocks), k.tap = static_cast<uint32_t*>(g.tap), k.scores = g.scores, k.next_scores = g.next_scores;
  k.x = static_cast<uint32_t*>(g.x);
  k.set = g.set, k.done = g.done, k.keep = g.keep, k.next_asks = g.next_asks;
  return true;
}
int launch(const Run& run, cudaStream_t stream) {
  if (const auto e = cudaFuncSetAttribute(inkling2_stage_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, int(sizeof(Shared)))) return e;
  inkling2_stage_kernel<<<Units, Threads, sizeof(Shared), stream>>>(run);
  return cudaGetLastError();
}
// The lists that are open, by their queue. Whoever records a stage's launches does it from one thread.
std::map<cudaStream_t, Run> lists;
int add(const InkHalf& g, const Half& k, cudaStream_t stream) {
  const auto open = lists.find(stream);
  Run one{};
  Run& run = open == lists.end() ? one : open->second;
  const Run head{static_cast<ink::Round*>(g.round), static_cast<Room*>(g.room), g.status, g.limit};
  if (!run.count) run.round = head.round, run.room = head.room, run.status = head.status, run.limit = head.limit;
  else {
    const Half& last = run.half[run.count - 1];
    if (run.round != head.round || run.room != head.room || run.status != head.status || run.count == MostHalves || !last.attends == !k.attends || k.ready) return cudaErrorInvalidValue;
    if (last.attends == 3 || (last.next_asks == global::Asks) != (k.attends == 3)) return cudaErrorInvalidValue;  // nothing stands behind such a half, and only it takes three asks' scores
  }
  run.half[run.count] = k;
  run.half[run.count].told = run.count && run.half[run.count - 1].next_asks;
  ++run.count;
  return open == lists.end() ? launch(run, stream) : cudaSuccess;
}
}  // namespace

extern "C" int64_t inkling2_stage_room_bytes(void) { return sizeof(Room); }
extern "C" int inkling2_stage_start(void* room, cudaStream_t stream) {
  if (!even(room, 128)) return cudaErrorInvalidValue;
  static const Strips strips;
  static_assert(sizeof(strips.list) == sizeof(Room::strips));
  if (const auto e = cudaMemsetAsync(room, Empty & 0xff, sizeof(Room), stream)) return e;
  if (const auto e = cudaMemcpyAsync(static_cast<Room*>(room)->strips, strips.list, sizeof(Room::strips), cudaMemcpyHostToDevice, stream)) return e;
  return cudaMemsetAsync(static_cast<Room*>(room)->turn, 0, sizeof(Room::turn), stream);
}
extern "C" int inkling2_stage_open(cudaStream_t stream) { return lists.emplace(stream, Run{}).second ? cudaSuccess : cudaErrorInvalidValue; }
extern "C" int inkling2_stage_ends(const InkEnds* e, cudaStream_t stream) {
  const auto open = lists.find(stream);
  if (open == lists.end() || open->second.told[0] || !e || e->first < 0 || !even(e->told[0], 4) || (e->alive && !even(e->alive, 4))) return cudaErrorInvalidValue;
  for (int c = 1; c < Cards; ++c)
    if (e->alive ? !even(e->told[c], 4) : e->told[c] != nullptr) return cudaErrorInvalidValue;
  Run& run = open->second;
  run.first = e->first, run.alive = e->alive;
  for (int c = 0; c < Cards; ++c) run.told[c] = e->told[c];
  return cudaSuccess;
}
extern "C" int inkling2_stage_close(cudaStream_t stream) {
  const auto open = lists.find(stream);
  if (open == lists.end() || !open->second.count) return cudaErrorInvalidValue;
  const Run run = open->second;
  lists.erase(open);
  return launch(run, stream);
}
extern "C" int inkling2_experts_half(const InkExpertsHalf* g, cudaStream_t stream) {
  Half k;
  memset(&k, 0, sizeof k);
  if (!g || !place(g->settle, k) || !end(g->settle, k) || !even(g->router, 128) || !even(g->router_scale) || !even(g->bias) || !even(g->up_gs, 4) || !even(g->down_gs, 4) || !even(g->experts, 128) ||
      (g->route && !even(g->route)))
    return cudaErrorInvalidValue;
  k.dense[0] = static_cast<const char*>(g->router), k.bits[0] = 11, k.factor[0] = g->router_scale, k.bias = g->bias, k.up_gs = g->up_gs, k.down_gs = g->down_gs;
  k.experts = static_cast<const Expert*>(g->experts), k.route = static_cast<ink::RouteTable*>(g->route);
  return add(g->settle, k, stream);
}
extern "C" int inkling2_attention_half(const InkAttentionHalf* g, cudaStream_t stream) {
  Half k;
  memset(&k, 0, sizeof k);
  if (g && g->laid) {  // the wide matrix of a global layer alone
    if (!place(g->settle, k) || !end(g->settle, k) || k.set || k.keep || k.next_asks != 1 || g->input || g->made || !even(g->wide, 128) || !even(g->wide_scale) || !known(g->wide_bits) || !even(g->laid))
      return cudaErrorInvalidValue;
    k.attends = 3, k.dense[0] = static_cast<const char*>(g->wide), k.factor[0] = g->wide_scale, k.bits[0] = g->wide_bits, k.wide_copy = static_cast<uint4*>(g->laid);
    return add(g->settle, k, stream);
  }
  if (!g || !place(g->settle, k) || !even(g->output, 128) || !even(g->output_scale) || !known(g->output_bits)) return cudaErrorInvalidValue;
  k.attends = 1, k.dense[1] = static_cast<const char*>(g->output), k.factor[1] = g->output_scale, k.bits[1] = g->output_bits;
  if (g->made) {  // the out matrix alone
    if (!even(g->made) || g->input) return cudaErrorInvalidValue;
    k.attends = 2, k.ready = 1, k.made = static_cast<const uint4*>(g->made);
    return add(g->settle, k, stream);
  }
  if (g->input ? !even(g->input) : !end(g->settle, k)) return cudaErrorInvalidValue;
  if (g->input) k.ready = 1, k.x = static_cast<uint32_t*>(const_cast<void*>(g->input));
  if (!even(g->wide, 128) || !even(g->wide_scale) || !even(g->near_table, 128) || !even(g->kv) || !even(g->kv_history) || g->kv_step < 0 || g->kv_step % 16 || g->kv_history_step < 0 ||
      g->kv_history_step % 16 || (g->wide_copy && !even(g->wide_copy)) || (g->gated_copy && !even(g->gated_copy)) || !known(g->wide_bits))
    return cudaErrorInvalidValue;
  k.dense[0] = static_cast<const char*>(g->wide), k.factor[0] = g->wide_scale, k.bits[0] = g->wide_bits;
  k.near = static_cast<const Near*>(g->near_table), k.kv = static_cast<char*>(g->kv), k.kv_history = static_cast<char*>(g->kv_history), k.kv_step = g->kv_step;
  k.kv_history_step = g->kv_history_step, k.wide_copy = static_cast<uint4*>(g->wide_copy), k.gated_copy = static_cast<uint4*>(g->gated_copy);
  return add(g->settle, k, stream);
}
#ifdef TRACE
extern "C" int64_t inkling2_stage_marks(void) { return offsetof(Room, mark); }  // [half's number in the launch % 4][80 units][20 warps][16] clock ticks
#endif
