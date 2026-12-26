// SPDX-License-Identifier: Apache-2.0
// The store by C functions. First for a caller in Python that does one thing at a time (store.py): each function but `open` waits until its order is done and returns the order's
// state (store.h), or 3: the store is at fault. Then for the runner (models/inkling2/run/keeper.h), which never waits: it takes the store that was opened here by its address.
#include <algorithm>
#include <chrono>
#include <cstring>
#include <exception>
#include <memory>
#include <string>
#include <thread>
#include <variant>
#include <vector>

#include "../../models/inkling2/run/keeper.h"
#include "store.h"

using namespace ink::store;
using ink::run::Brought;
using ink::run::Over;

namespace {
constexpr int Broken = 3;
int wait(const Store& s, const Flag& f) {
  while (f.load(std::memory_order_acquire) == UnderWay) {
    if (s.fault()) return Broken;
    std::this_thread::sleep_for(std::chrono::microseconds(20));
  }
  return int(f.load(std::memory_order_acquire));
}

// What `make` makes, or null and the reason in `why`.
template <class F>
auto told(char* why, int room, F make) -> decltype(make()) {
  try {
    return make();
  } catch (const std::exception& e) {
    std::strncpy(why, e.what(), size_t(room) - 1);
    why[room - 1] = 0;
    return nullptr;
  }
}

// An order of the runner's, with its own copy of the tokens it names.
struct Posted {
  std::vector<Token> tokens;
  std::variant<Bring, Keep, Grow, LetGo> order;
  template <class T>
  explicit Posted(std::in_place_type_t<T> kind) : order(kind) {}
};
template <class T, class F>
void* posted(Store* s, const Token* tokens, int count, F fill) {
  auto* p = new Posted(std::in_place_type<T>);
  p->tokens.assign(tokens, tokens + count);
  T& order = std::get<T>(p->order);
  fill(order, p->tokens.data());
  s->post(order);
  return p;
}
}  // namespace

extern "C" {
// null: `why` says what went wrong
Host* inkling2_store_host(const PlanC* plan, char* why, int room) {
  return told(why, room, [&] { return new Host(*plan); });
}
void inkling2_store_host_close(Host* h) { delete h; }
// host: what was begun before with the same plan, which is the store's from now on, also if this fails; null: the store takes its own.
Store* inkling2_store_open(const PlanC* plan, Host* host, char* why, int room) {
  return told(why, room, [&] { return new Store(*plan, std::unique_ptr<Host>(host)); });
}
void inkling2_store_close(Store* s) { delete s; }
char* inkling2_store_fixed(const Store* s, int card) { return s->fixed(card); }
char* inkling2_store_far(const Store* s, int card) { return s->far(card); }
const char* inkling2_store_fault(const Store* s) { return s->fault(); }

// The rest of `came` is written only when a seat was found.
int inkling2_store_bring(Store* s, const Token* tokens, int count, int places, Brought* came) {
  Bring b;
  b.tokens = tokens, b.count = count, b.places = places;
  s->post(b);
  const int state = wait(*s, b.state);
  if (state == Done) *came = {b.seat, b.at, b.common, b.under};
  return state;
}
int inkling2_store_grow(Store* s, int seat, int places) {
  Grow g;
  g.seat = seat, g.places = places;
  s->post(g);
  return wait(*s, g.state);
}
// queues: card by card, stage by stage; whatever wrote the rows before `at` was launched there.
int inkling2_store_keep(Store* s, int stages, const int32_t* devices, int seat, const Token* tokens, int at, const cudaStream_t* queues) {
  Keep k;
  k.seat = seat, k.tokens = tokens, k.at = at;
  for (int st = 0; st < stages; ++st)
    while (!s->reserve(k, st)) {
      if (s->fault()) return Broken;
      std::this_thread::sleep_for(std::chrono::microseconds(20));
    }
  s->post(k);
  int before, code = cudaGetDevice(&before);
  for (int c = 0; c < stages * Board && !code; ++c) {
    code = cudaSetDevice(devices[c]);
    if (!code) code = Store::snap(&k.snapped[c], queues[c]);
  }
  if (code || cudaSetDevice(before)) return Broken;
  return wait(*s, k.state);
}
int inkling2_store_let_go(Store* s, int seat, const Token* tokens, int count, int high) {
  LetGo l;
  l.seat = seat, l.tokens = tokens, l.count = count, l.high = high;
  s->post(l);
  return wait(*s, l.state);
}

// ---- for the runner

void* inkling2_store_order_fetch(void* s, const Token* tokens, int32_t count, int32_t places) {
  return posted<Bring>(static_cast<Store*>(s), tokens, count, [&](Bring& b, const Token* own) { b.tokens = own, b.count = count, b.places = places; });
}
// How many marks can be begun now. Only the thread that posts takes places, so what it hears here is still there when it orders a save.
int32_t inkling2_store_order_marks(void* s) {
  const Store& store = *static_cast<Store*>(s);
  int least = Asides;
  for (int stage = 0; stage < store.stages(); ++stage) least = std::min(least, store.free_places(stage));
  return least;
}
void* inkling2_store_order_save(void* s, int32_t seat, const Token* tokens, int32_t at, int32_t stays) {
  Store& store = *static_cast<Store*>(s);
  if (!inkling2_store_order_marks(s)) return nullptr;
  return posted<Keep>(&store, tokens, at, [&](Keep& k, const Token* own) {
    k.seat = seat, k.tokens = own, k.at = at, k.stays = stays != 0;
    for (int stage = 0; stage < store.stages(); ++stage) store.reserve(k, stage);
  });
}
void* inkling2_store_order_widen(void* s, int32_t seat, int32_t places) {
  return posted<Grow>(static_cast<Store*>(s), nullptr, 0, [&](Grow& g, const Token*) { g.seat = seat, g.places = places; });
}
void* inkling2_store_order_let_go(void* s, int32_t seat, const Token* tokens, int32_t count, int32_t high) {
  return posted<LetGo>(static_cast<Store*>(s), tokens, count, [&](LetGo& l, const Token* own) { l.seat = seat, l.tokens = own, l.count = count, l.high = high; });
}
Over inkling2_store_order_over(void* order, Brought* came) {
  auto* p = static_cast<Posted*>(order);
  const uint32_t state = std::visit([](const auto& o) { return o.state.load(std::memory_order_acquire); }, p->order);
  if (state == UnderWay) return Over::No;
  if (const Bring* b = std::get_if<Bring>(&p->order)) *came = {b->seat, b->at, b->common, b->under};
  delete p;
  return state == Done ? Over::Done : Over::NoRoom;
}
void* inkling2_store_order_mark(void* order, int32_t card) { return &std::get<Keep>(static_cast<Posted*>(order)->order).snapped[card]; }
int inkling2_store_order_snap(void* mark, void* queue) { return Store::snap(mark, queue); }
void inkling2_store_order_give_way(void* s, int32_t stage, int32_t wanted) { static_cast<Store*>(s)->give_way(stage, wanted != 0); }
const char* inkling2_store_order_fault(void* s) { return static_cast<Store*>(s)->fault(); }
}

// The runner is given these by address, from Python: here the compiler holds them against what it calls.
[[maybe_unused]] static constexpr ink::run::KeeperC fits{nullptr, 1, inkling2_store_order_fetch, inkling2_store_order_save, inkling2_store_order_widen, inkling2_store_order_let_go, inkling2_store_order_over,
                                                         inkling2_store_order_marks, inkling2_store_order_mark, inkling2_store_order_snap, inkling2_store_order_give_way,
                                                         inkling2_store_order_fault};
