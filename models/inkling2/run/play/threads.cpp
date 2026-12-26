// SPDX-License-Identifier: Apache-2.0
// The steps of stages.h in threads, a thread a queue, behind the same functions as cards.cu: the runner's threads can be tried without a card, and under the thread sanitizer.
// Whatever waits here sleeps in between: twenty-four of these threads are no load.
#include <pthread.h>

#include <condition_variable>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "keeping.h"
#include "stages.h"

using namespace ink;
using namespace ink::run;
using namespace ink::run::stages;

namespace {
using Graph = std::vector<std::function<void()>>;
struct Queue {
  std::mutex one;
  std::condition_variable news;
  std::deque<std::function<void()>> tasks;
  bool idle = true;
  std::thread thread{[this] {
    for (std::unique_lock<std::mutex> hold(one);;) {
      idle = tasks.empty();
      if (idle) news.notify_all();
      news.wait(hold, [this] { return !tasks.empty(); });
      idle = false;
      const auto task = std::move(tasks.front());
      tasks.pop_front();
      hold.unlock();
      task();
      hold.lock();
    }
  }};
  void add(std::function<void()> f) {
    { std::lock_guard<std::mutex> hold(one); tasks.push_back(std::move(f)); }
    news.notify_all();
  }
  void drain() {
    std::unique_lock<std::mutex> hold(one);
    news.wait(hold, [this] { return idle && tasks.empty(); });
  }
};
std::atomic<int> launches{0}, bad_launch{0};

int bind(int) { return 0; }
int go(void* graph, void* queue) {
  if (++launches == bad_launch) return 702;
  static_cast<Queue*>(queue)->add([graph] {
    for (const auto& step : *static_cast<Graph*>(graph)) step();
  });
  return 0;
}
int mark(void* queue, unsigned long long at, uint32_t value, unsigned) {
  static_cast<Queue*>(queue)->add([at, value] { raise(reinterpret_cast<uint32_t*>(at), value); });
  return 0;
}

// ---- a keeper (../keeper.h) for these stages: the books of keeping.h, and the seats' memory on the twelve cards, which it writes and reads outside of their queues, as the real one does
constexpr int All12 = Stages * Cards;
struct Order;
struct Keeper {
  PlayCard* card;
  int64_t fetch_ns, save_ns;
  std::string fault;
  bool wanted[Stages]{};  // a chunk's state is about to leave this stage: nothing is copied out meanwhile. Only the thread that decides knows of it
  Keeping books;
  std::vector<std::unique_ptr<Order>> saved;  // saves that are over: a spoiled runner that launches one of them once more must find it, not freed memory
  ~Keeper();
  Keeper(PlayCard* cards, int seats, const RoomsC& rooms, int64_t fetch, int64_t save)
      : card(cards), fetch_ns(fetch), save_ns(save), books(seats, rooms, [this](int32_t seat, int32_t from) {
          for (int c = 2 * Cards; c < All12; ++c) std::fill(text(c, seat) + std::min(from, card[c].all.longest), text(c, seat) + card[c].all.longest, -7);
        }) {}
  int32_t* text(int c, int32_t seat) const { return card[c].all.text + int64_t(seat) * card[c].all.longest; }
  // A card's rings of a seat: on stage C all three.
  uint32_t* ring(int c, int32_t seat) const { return c < 2 * Cards ? card[c].all.ring + seat * toy::Ring : &card[c].all.now[seat].ring[0][0]; }
  static size_t ring_bytes(int c) { return (c < 2 * Cards ? 1 : Stages) * toy::Ring * sizeof(uint32_t); }
};
struct Order {
  enum { Fetch, Widen, Save, LetGo } what;
  Keeper* keeper;
  uint64_t due;
  int32_t seat = -1, places = 0;
  std::vector<Token> prompt{};
  Keeping::Mark* mark = nullptr;
  struct Snap { Order* order; int card; uint32_t ring[Stages * toy::Ring]; } snap[All12]{};
  std::atomic<int> snapped{0};
};
Keeper::~Keeper() = default;

Over bring(Order& o, Brought* b) {
  Keeper& k = *o.keeper;
  const auto g = k.books.bring(o.prompt.data(), int32_t(o.prompt.size()), o.places);
  if (!g) return Over::No;
  *b = g->to;
  if (g->from)
    for (int c = 0; c < All12; ++c) {
      std::memcpy(k.ring(c, b->seat), g->from->ring[c < 2 * Cards ? c / Cards : 0], Keeper::ring_bytes(c));
      if (c >= 2 * Cards) std::copy(g->from->text.begin(), g->from->text.end(), k.text(c, b->seat));
    }
  return Over::Done;
}
Over save(Order& o) {
  Keeper& k = *o.keeper;
  if (o.snapped.load(std::memory_order_acquire) < All12) return Over::No;
  if (!o.due && (k.wanted[0] || k.wanted[1] || k.wanted[2])) return Over::No;
  if (!o.due) o.due = nanos() + k.save_ns;
  if (nanos() < o.due) return Over::No;
  const uint32_t* const ring[Stages] = {o.snap[0].ring, o.snap[Cards].ring, o.snap[2 * Cards].ring + 2 * toy::Ring};
  for (int c = 0; c < All12; ++c) {
    if (std::memcmp(o.snap[c / Cards * Cards].ring, o.snap[c].ring, Keeper::ring_bytes(c))) k.fault = "the cards of stage " + std::to_string(c / Cards) + " do not hold the same at a mark";
    if (c >= 2 * Cards && !std::equal(o.mark->text.begin(), o.mark->text.end(), k.text(c, o.seat))) k.fault = "what stands before a mark has changed before it was saved";
  }
  const int32_t at = int32_t(o.mark->text.size());
  for (int s = 0; s < 2; ++s)  // stage C knows the rows of the others that a next row needs
    for (int32_t p = std::max(at - (Taps - 1), 0); p < at; ++p)
      if (ring[s][p % toy::Ring] != o.snap[2 * Cards].ring[s * toy::Ring + p % toy::Ring]) k.fault = "row " + std::to_string(p) + " of stage " + std::to_string(s) + " is another one there than on stage C at the mark behind it";
  for (int s = 0; s < Stages; ++s) std::copy(ring[s], ring[s] + toy::Ring, o.mark->ring[s]);
  k.books.arrive(o.mark);
  return Over::Done;
}

template <class T>
void room(T** p, size_t n) { *p = static_cast<T*>(aligned_alloc(64, (n * sizeof(T) + 63) / 64 * 64)); }
}  // namespace

extern "C" void* keeper_new(PlayCard* cards, int seats, const RoomsC* rooms, int64_t fetch_ns, int64_t save_ns) { return new Keeper(cards, seats, *rooms, fetch_ns, save_ns); }
extern "C" void keeper_free(void* k) { delete static_cast<Keeper*>(k); }
extern "C" void* keeper_fetch(void* k, const int32_t* token, int32_t count, int32_t places) {
  auto* const keeper = static_cast<Keeper*>(k);
  return new Order{Order::Fetch, keeper, nanos() + keeper->fetch_ns, -1, places, {token, token + count}};
}
extern "C" void* keeper_widen(void* k, int32_t seat, int32_t places) {
  auto* const keeper = static_cast<Keeper*>(k);
  return new Order{Order::Widen, keeper, nanos() + keeper->fetch_ns, seat, places};
}
extern "C" void* keeper_let_go(void* k, int32_t seat, const int32_t* token, int32_t count, int32_t high) {
  static_cast<Keeper*>(k)->books.let_go(seat, token, count, high);
  return new Order{Order::LetGo, static_cast<Keeper*>(k), 0, seat};
}
extern "C" int32_t keeper_marks(void* k) { return static_cast<Keeper*>(k)->books.free_places(); }
extern "C" void* keeper_save(void* k, int32_t seat, const int32_t* token, int32_t at, int32_t) {
  auto* const keeper = static_cast<Keeper*>(k);
  if (!keeper->books.free_places()) return nullptr;
  auto* const o = new Order{Order::Save, keeper, 0, seat};
  o->mark = keeper->books.begin(seat, token, at);
  for (int c = 0; c < All12; ++c) o->snap[c].order = o, o->snap[c].card = c;
  return o;
}
extern "C" void* keeper_mark(void* order, int32_t card) { return &static_cast<Order*>(order)->snap[card]; }
extern "C" int keeper_snap(void* mark, void* queue) {
  static_cast<Queue*>(queue)->add([s = static_cast<Order::Snap*>(mark)] {
    std::memcpy(s->ring, s->order->keeper->ring(s->card, s->order->seat), Keeper::ring_bytes(s->card));
    s->order->snapped.fetch_add(1, std::memory_order_release);
  });
  return 0;
}
extern "C" Over keeper_over(void* order, Brought* b) {
  auto* const o = static_cast<Order*>(order);
  if (nanos() < o->due) return Over::No;
  const Over over = o->what == Order::Fetch   ? bring(*o, b)
                    : o->what == Order::Widen ? (o->keeper->books.widen(o->seat, o->places) ? Over::Done : Over::NoRoom)
                    : o->what == Order::Save  ? save(*o)
                                              : Over::Done;
  if (over != Over::No && o->what == Order::Save) o->keeper->saved.emplace_back(o);
  else if (over != Over::No) delete o;
  return over;
}
extern "C" void keeper_give_way(void* k, int32_t stage, int32_t wanted) { static_cast<Keeper*>(k)->wanted[stage] = wanted != 0; }
extern "C" const char* keeper_fault(void* k) { return static_cast<Keeper*>(k)->fault.empty() ? nullptr : static_cast<Keeper*>(k)->fault.c_str(); }

extern "C" int play_post(int seats, int longest, PlayPost* p) {
  *p = {};
  p->seats = seats, p->longest = longest;
  room(&p->post.start, StepRing), room(&p->post.verdict, StepRing), room(&p->post.first, ChunkRing), room(&p->post.block, seats), room(&p->post.chunk, ChunkRing);
  room(&p->post.status, Stages * Cards), room(&p->post.mark, Stages * Queues * Cards * MarkApart), room(&p->post.alive, seats), room(&p->post.wish, seats), room(&p->word, 2 * Landings);
  room(&p->landing, 2 * Cards * Landings), room(&p->heap, 2 * Cards * Heaps), room(&p->stamp, Stages * 2 * Stamps);
  wipe(*p);
  return 0;
}
extern "C" int play_card(PlayCard* c, const PlayPost* p) {
  const int s = c->stage;
  All& a = c->all;
  a = all_of(*c, *p);
  room(&a.card, 1);
  if (s < 2) room(&a.ring, toy::Ring * p->seats);
  if (s == 2) room(&a.now, p->seats), room(&a.text, p->longest * p->seats);
  const auto record = [](All all, std::initializer_list<void (*)(const All&)> steps) {
    auto* g = new Graph;
    for (const auto step : steps) g->push_back([all, step] { step(all); });
    return g;
  };
  c->round = s == 0 ? record(a, {start_round, work_round, send_round}) : s == 1 ? record(a, {take_round, work_round, send_round}) : record(a, {take_round, work_round, judge, draft_round});
  for (int size = 0; size < Sizes; ++size) {
    a.size = size;
    c->piece[size][0] = record(a, {take_chunk}), c->piece[size][1] = record(a, {work_chunk}), c->piece[size][2] = record(a, {s < 2 ? copy_chunk : choose});
  }
  for (void*& q : c->queue) q = new Queue;
  return 0;
}
extern "C" int play_clear(PlayCard* cards, int n, PlayPost* p, const Pains* pains) {
  wipe(*p);
  for (int i = 0; i < n; ++i) clear(cards[i].all, pains[i]);
  launches = 0;
  return 0;
}
extern "C" int play_warm(PlayCard*, int, PlayPost*) { return 0; }
extern "C" int play_drain(PlayCard* cards, int n) {
  for (int i = 0; i < n; ++i)
    for (void* q : cards[i].queue) static_cast<Queue*>(q)->drain();
  return 0;
}
extern "C" void play_calls(Calls* c) { c->bind = reinterpret_cast<void*>(bind), c->go = reinterpret_cast<void*>(go), c->mark = reinterpret_cast<void*>(mark); }
extern "C" void play_bad_launch(int n) { bad_launch = n; }  // the n-th launch from the next beginning on fails
extern "C" int play_bytes(int which) { return which == 0 ? sizeof(PlayCard) : which == 1 ? sizeof(PlayPost) : which == 2 ? sizeof(Pains) : sizeof(Now); }
