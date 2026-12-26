// SPDX-License-Identifier: Apache-2.0
// The thread that decides. It looks at the pinned memory, at the inbox and at what it has asked the keeper for (keeper.h) without pause, tells the core (desk.h) what is new, and carries out
// its orders: a start or a chunk is written here, a launch goes to a launching thread, words go into the outbox. It sleeps only while there is no turn. Nothing here knows CUDA: the caller
// hands over the functions.
#include <pthread.h>

#include <chrono>
#include <mutex>
#include <stdexcept>
#include <thread>

#include "diary.h"
#include "post.h"
#include "run.h"

namespace ink::run {
namespace {
// A graph on one card: cudaGraphLaunch and its cudaGraphExec_t, or any function of the same form.
struct Work {
  int (*go)(void* self, void* queue);
  void* self;
};
struct CardC {
  int32_t device, hand;  // hand: which thread launches on it, -1: the one that decides
  void* queue[Queues];
  Work round;
  const Work* piece[Sizes];  // by the plan's lists
};
// What stage C knows of its seats (inkling2_draft.h, InkNow). Where a chain begins with a prompt's tokens (desk.h, Open) the runner writes this there itself, in the queue, with `mark`.
constexpr int OpeningWords = 8;
struct NowC {
  uint64_t card[Cards];      // the place of seat 0 on each card of the stage; 0: a plan without such prompts
  int32_t bytes;             // from one seat to the next
  int32_t at[OpeningWords];  // where chain, count (0), temperature, top_p, min_p, top_k and the seed's low and high word stand in it; -1: not kept there
};
struct SetC {
  PostC post;
  CardC card[Stages][Cards];
  NowC now;
  int (*bind)(int device);                                                         // cudaSetDevice
  int (*mark)(void* queue, unsigned long long at, uint32_t value, unsigned flags);  // cuStreamWriteValue32
  int32_t hands, core, hand_core[Stages * Cards];                                  // threads that launch; processors they and the deciding thread stay on, -1: anywhere
  int32_t diary;                                                                   // entries of the diary to keep, the first ones; 0: none
  KeeperC keeper;                                                                  // store null: none; a chat is remembered as long as nobody else needs its seat
};
struct WordsC {
  uint32_t turn;
  int32_t count, end, remembered, token[Rows];
};

Time clock_now() { return std::chrono::steady_clock::now().time_since_epoch().count(); }
// What `top -H` calls a thread, and the processor it stays on, -1: any that its maker may use. False: this process may not use that one.
bool place(std::thread& t, const std::string& name, int core) {
  pthread_setname_np(t.native_handle(), name.c_str());
  if (core < 0) return true;
  cpu_set_t set;
  CPU_ZERO(&set);
  CPU_SET(core, &set);
  return !pthread_setaffinity_np(t.native_handle(), sizeof set, &set);
}

struct Opening {  // on one card
  const SetC* set;
  uint64_t seat;
  uint32_t word[OpeningWords];
};
int open_seat(void* self, void* queue) {
  const auto& o = *static_cast<const Opening*>(self);
  for (int i = 0; i < OpeningWords; ++i)
    if (const int32_t at = o.set->now.at[i]; at >= 0)
      if (const int code = o.set->mark(queue, o.seat + at, o.word[i], 0)) return code;
  return 0;
}

struct Launch {
  uint8_t stage = 0, card = 0, queue = 0;
  const Work* work = nullptr;
  uint32_t number = 0;
};

// Launches in the order it is told, and puts the mark behind each graph.
class Hand {
 public:
  Hand(const SetC& set, std::atomic<uint64_t>& trouble) : set_(set), trouble_(trouble) {}
  ~Hand() { stop(); }
  bool begin(int number, int core) {
    thread_ = std::thread([this] {
      for (Launch l;;) {
        const uint32_t seen = bell_.count();
        if (ring_.take(&l)) launch(l);
        else if (stop_.load()) return;
        else bell_.sleep(seen, 1'000'000'000);
      }
    });
    return place(thread_, "ink launch " + std::to_string(number), core);
  }
  void stop() {
    if (!thread_.joinable()) return;
    stop_ = true;
    bell_.ring();
    thread_.join();
  }
  bool tell(const Launch& l) { return ring_.put(Launch(l)); }
  void ring() { bell_.ring(); }

  void launch(const Launch& l) {
    if (trouble_.load(std::memory_order_relaxed)) return;
    const CardC& c = set_.card[l.stage][l.card];
    int code = 0;
    if (c.device != device_) code = set_.bind(c.device), device_ = c.device;
    if (!code) code = l.work->go(l.work->self, c.queue[l.queue]);
    if (!code) code = set_.mark(c.queue[l.queue], reinterpret_cast<uintptr_t>(set_.post.mark + ((l.stage * Queues + l.queue) * Cards + l.card) * MarkApart), l.number, 0);
    uint64_t none = 0;
    if (code) trouble_.compare_exchange_strong(none, uint64_t(uint32_t(code)) << 16 | l.stage << 8 | l.card << 4 | l.queue);
  }

 private:
  const SetC& set_;
  std::atomic<uint64_t>& trouble_;
  Ring<Launch, 256> ring_;
  Bell bell_;
  std::atomic<bool> stop_{false};
  int device_ = -1;
  std::thread thread_;
};

struct Mail {  // from the front end
  std::unique_ptr<Ask> ask;  // null: cancel
  Turn turn{};
};

class Runner {
 public:
  Runner(const PlanC& plan, const SetC& set) : set_(set), plan_(plan_of(plan)), desk_(plan_of(plan)), only_(plan.seats), own_(set_, trouble_) {
    if (!set_.keeper.store) set_.keeper = seats_only::keeper(&only_);
    if (set_.keeper.takes_marks != plan_.marks) throw std::invalid_argument("the plan and the keeper do not agree about marks");
    if (plan_.brief && !set_.now.card[0]) throw std::invalid_argument("short prompts are to go in rounds, and nobody has said where stage C keeps its seats");
    for (int i = 0; i < plan_.seats * Cards; ++i) opening_.push_back({&set_, set_.now.card[i % Cards] + uint64_t(i / Cards) * set_.now.bytes, {}});
    for (Opening& o : opening_) open_.push_back({open_seat, &o});
    for (auto& stage : set_.card)
      for (auto& card : stage)
        for (int s = 0; s < Sizes; ++s) {
          works_.emplace_back(card.piece[s], card.piece[s] + (card.piece[s] ? plan.pieces[s] : 0));
          card.piece[s] = works_.back().data();
        }
    for (int i = 0; i < set_.hands; ++i) hands_.push_back(std::make_unique<Hand>(set_, trouble_));
    diary_.resize(set_.diary);
    bool placed = true;
    for (int i = 0; i < set_.hands; ++i) placed = hands_[i]->begin(i, set_.hand_core[i]) && placed;
    thread_ = std::thread([this] { decide(); });
    if (!place(thread_, "ink decides", set_.core) || !placed) close(), throw std::invalid_argument("a thread is to stay on a processor that this process may not use");
  }
  ~Runner() { close(); }

  void submit(const AskC& a) { tell({std::make_unique<Ask>(ask_of(a, plan_)), Turn{a.turn}}); }
  void cancel(uint32_t turn) { tell({nullptr, Turn{turn}}); }
  void close() {
    if (!thread_.joinable()) return;
    closing_ = true;
    inbell_.ring();
    thread_.join();
    for (auto& h : hands_) h->stop();
  }
  // How many entries; 0: nothing in all that time; -1: the engine is broken (and what was said before has been fetched).
  int32_t words(WordsC* out, int32_t most, int64_t ns) {
    for (const Time until = clock_now() + ns;;) {
      const uint32_t seen = outbell_.count();
      int32_t n = 0;
      while (n < most && outbox_.take(&out[n])) ++n;
      if (n) return n;
      if (broken_.load()) return outbox_.empty() ? -1 : 0;
      const Time left = until - clock_now();
      if (left <= 0) return 0;
      outbell_.sleep(seen, left);
    }
  }
  const char* fault() const { return broken_.load() ? why_.c_str() : ""; }
  const Tally& tally() const { return desk_.tally(); }
  int64_t diary(const Entry** first) const { return *first = diary_.data(), int64_t(written_.load(std::memory_order_acquire)); }

 private:
  void tell(Mail&& m) {
    std::lock_guard<std::mutex> one(front_);
    if (!inbox_.put(std::move(m))) throw std::runtime_error("too many turns at once");
    inbell_.ring();
  }

  void decide() {
    Time looked = 0;
    for (;;) {
      const uint32_t seen = inbell_.count();
      const Time now = clock_now();
      // Marks are read before the verdicts and told after them: what was written before a mark is there when the mark is.
      int ended[Stages][Queues];
      for (int s = 0; s < Stages; ++s)
        for (int q = 0; q < Queues; ++q) ended[s][q] = desk_.in_line(s, q) ? count_ended(s, q) : 0;
      // Blocks are copied before the verdicts are read and used after them: one that is waited for may be written over only once its chain is over, and the verdict that says so goes out first.
      // A verdict begins a chain whose block may be there as well; so this goes round until nothing more is heard.
      for (bool more = true; more && !desk_.fault();) {
        blocks_.clear();
        for (int i = 0; i < plan_.seats; ++i)
          if (const Awaited a = desk_.waits_for_block(i); a.chain) {
            Block b;
            if (take(&set_.post.block[i], a, &b)) blocks_.push_back(b);
          }
        std::atomic_signal_fence(std::memory_order_acquire);  // the processor keeps loads in order, the compiler has to be told
        more = hear(now);
        for (const Block& b : blocks_)
          if (desk_.waits_for_block(b.slot).is(b.chain, b.pos)) write(b), desk_.block(now, b), carry_out(now);
      }
      for (int s = 0; s < Stages; ++s)
        for (int q = 0; q < Queues; ++q)
          for (int i = 0; i < ended[s][q]; ++i) desk_.ended(now, s, q), carry_out(now);
      hear_keeper(now);
      for (Mail m; inbox_.take(&m);) {
        if (m.ask) desk_.submit(now, std::move(*m.ask));
        else desk_.cancel(now, m.turn);
        carry_out(now);
      }
      if (closing_.load() && !closed_) closed_ = now, desk_.close(now), carry_out(now);
      if (now - looked > 1'000'000) looked = now, desk_.look(now), look_at_marks(now);
      look_at_cards();
      if (desk_.fault()) return give_up();
      if (desk_.idle() && asked_.empty()) {
        if (closed_) return;
        inbell_.sleep(seen, 1'000'000'000);
      }
    }
  }

  // All verdicts that are there, and the answers to last chunks: such an answer is read before the verdicts and told after them, since those written before it come first.
  // A card that has waited in vain says so before it lets go, and whatever is made of nothing behind it comes later. So the cards' status words are read behind each verdict and before it counts: a word
  // that a reader gets was made without a fault.
  bool hear(Time now) {
    for (bool heard = false;; heard = true) {
      Verdict v, answer;
      const uint32_t n = desk_.next_answer();
      const bool answered = n && take(&set_.post.first[n % ChunkRing], n, &answer);
      while (!desk_.fault() && take(&set_.post.verdict[(desk_.judged() + 1) % StepRing], desk_.judged() + 1, &v)) {
        look_at_cards();
        if (desk_.fault()) break;
        write(v, false);
        desk_.verdict(now, v);
        carry_out(now);
        heard = true;
      }
      if (!answered || desk_.fault()) return heard;
      look_at_cards();
      if (desk_.fault()) return heard;
      write(answer, true);
      desk_.first(now, answer);
      carry_out(now);
    }
  }

  // What the keeper was asked for and has done meanwhile.
  void hear_keeper(Time now) {
    const KeeperC& k = set_.keeper;
    for (size_t i = 0; i < asked_.size() && !desk_.fault();) {
      Brought b{};
      const Over over = k.over(asked_[i].order, &b);
      if (over == Over::No) {
        ++i;
        continue;
      }
      Asked done = std::move(asked_[i]);
      asked_.erase(asked_.begin() + i);
      if (BREAK == 45) wrong_ones_.push_back(std::move(done.snaps));  // launched once more in another's place: a test is to see that, not freed memory
      if (done.what == Asked::Seat) {
        if (over == Over::NoRoom) return desk_.give_up(now, "the keeper has no memory for a prompt that fits the longest chat");
        write(done.turn, b);
        desk_.fetched(now, done.turn, b);
      } else if (done.what == Asked::Memory) {
        write(done.seat, 0, over == Over::Done);
        desk_.widened(now, done.seat, over == Over::Done);
      }
      carry_out(now);
    }
    if (desk_.wants_marks()) desk_.marks(now, k.marks(k.store)), carry_out(now);
    if (const char* why = k.fault(k.store)) desk_.give_up(now, std::string("the store of kept chats: ") + why);
  }

  // A mark may lie behind several chunks, each of which has the plan's patience; at the end nothing new goes before it. One that is never over would keep its place and its seat, and in the end the runner from
  // closing, and nobody would hear of it.
  void look_at_marks(Time now) {
    for (const Asked& a : asked_)
      if (a.mark && now - std::max(a.since, closed_) > (closed_ ? 1 : 4) * plan_.patience)
        return desk_.give_up(now, "the store of kept chats has not taken mark " + std::to_string(a.mark) + " of seat " + std::to_string(a.seat) + " in time");
  }

  // How many graphs of this line have ended on all four cards.
  int count_ended(int stage, int queue) const {
    uint32_t least = 0;
    for (int c = 0; c < Cards; ++c) {
      const uint32_t m = flag(set_.post.mark + ((stage * Queues + queue) * Cards + c) * MarkApart);
      least = c && int32_t(m - least) >= 0 ? least : m;
    }
    const int32_t n = int32_t(least - desk_.oldest(stage, queue)) + 1;
    return n < 0 ? 0 : n;
  }

  void carry_out(Time now) {
    auto& orders = desk_.orders();
    uint32_t rung = 0;
    bool said = false;
    for (const Order& o : orders) {
      if (const auto* s = std::get_if<Start>(&o)) {
        put(&set_.post.start[s->round.step % StepRing], s->round);
        write(*s);
      } else if (const auto* l = std::get_if<Lives>(&o)) {
        __atomic_store_n(set_.post.alive + l->seat, l->chain, __ATOMIC_RELEASE);
      } else if (const auto* a = std::get_if<Asks>(&o)) {
        put(&set_.post.wish[a->seat], a->wish);
        write(*a);
      } else if (const auto* f = std::get_if<Feed>(&o)) {
        Chunk& c = set_.post.chunk[f->head.step % ChunkRing];
        c.how = f->how;
        std::copy(f->token, f->token + f->head.live, c.token);
        put(&c.head, f->head);
        write(*f);
      } else if (const auto* n = std::get_if<Open>(&o)) {
        open(*n);
      } else if (const auto* g = std::get_if<Go>(&o)) {
        write(*g);
        const Work* const snaps = g->size == AMark ? snaps_of(g->piece) : nullptr;
        if (g->size == AMark && !snaps) desk_.give_up(now, "mark " + std::to_string(g->piece) + " is to be launched, and the keeper's order is over already", g->stage);
        for (int c = 0; c < Cards && !desk_.fault(); ++c) {
          const CardC& card = set_.card[g->stage][c];
          const Work* work = g->size == ARound ? &card.round : g->size == AMark ? snaps + g->stage * Cards + c : g->size == AnOpening ? &open_[g->piece * Cards + c] : &card.piece[g->size][g->piece];
          const Launch l{uint8_t(g->stage), uint8_t(c), uint8_t(g->queue), work, g->number};
          if (card.hand < 0) own_.launch(l);
          else if (hands_[card.hand]->tell(l)) rung |= 1u << card.hand;
          else desk_.give_up(now, "a launching thread does not keep up", g->stage);
        }
      } else if (const auto* w = std::get_if<Say>(&o)) {
        WordsC x{uint32_t(w->turn), w->count, int32_t(w->end), w->remembered, {}};
        std::copy(w->token, w->token + w->count, x.token);
        write(*w);
        said = true;
        if (!outbox_.put(std::move(x))) desk_.give_up(now, "nobody fetches the words");
      } else {
        ask_keeper(now, o);
      }
    }
    orders.clear();
    for (size_t h = 0; h < hands_.size(); ++h)
      if (rung >> h & 1) hands_[h]->ring();
    if (said) outbell_.ring();
  }

  // The launch that follows writes it. The seat's last one has long ended: the desk gives no seat back before.
  void open(const Open& o) {
    static_assert(offsetof(Ways, seed) == 16);
    uint32_t word[OpeningWords] = {o.chain, 0};
    std::memcpy(word + 2, &o.how, 4 * sizeof *word), std::memcpy(word + 6, &o.how.seed, 2 * sizeof *word);
    for (int c = 0; c < Cards; ++c) std::copy(word, word + OpeningWords, opening_[o.seat * Cards + c].word);
  }

  void ask_keeper(Time now, const Order& o) {
    const KeeperC& k = set_.keeper;
    if (const auto* f = std::get_if<Fetch>(&o)) {
      write(*f);
      asked_.push_back({Asked::Seat, k.fetch(k.store, f->token, f->count, f->places), f->turn, -1});
    } else if (const auto* w = std::get_if<Widen>(&o)) {
      asked_.push_back({Asked::Memory, k.widen(k.store, w->seat, w->places), Turn{}, w->seat});
    } else if (const auto* l = std::get_if<LetGo>(&o)) {
      write(*l);
      asked_.push_back({Asked::Nothing, k.let_go(k.store, l->seat, l->text.data(), int32_t(l->text.size()), l->high), Turn{}, l->seat});
    } else if (const auto* s = std::get_if<Save>(&o)) {
      write(*s);
      void* const order = k.save(k.store, s->seat, s->token, s->at, s->stays);
      if (!order) return desk_.give_up(now, "the keeper said that it had a place for a mark, and has none");
      auto snaps = std::make_unique<Snaps>();
      for (int c = 0; c < Stages * Cards; ++c) (*snaps)[c] = {k.snap, k.mark(order, c)};
      asked_.push_back({Asked::Nothing, order, Turn{}, s->seat, s->mark, now, std::move(snaps)});
    } else if (const auto* g = std::get_if<GiveWay>(&o)) {
      k.give_way(k.store, g->stage, g->wanted);
    }
  }

  // The keeper has places for few marks, but one that waits on a stage behind a long chunk may see any number of later ones come and go, so nothing is told by a number's last bits.
  const Work* snaps_of(int32_t mark) const {
    const auto a = std::find_if(asked_.rbegin(), asked_.rend(), [&](const Asked& x) { return BREAK == 45 ? x.mark && x.mark % 8 == mark % 8 : x.mark == mark; });
    return a == asked_.rend() ? nullptr : a->snaps->data();
  }

  template <class... T>
  void write(const T&... what) {
    const size_t n = written_.load(std::memory_order_relaxed);
    if (n < diary_.size()) diary_[n] = note(clock_now(), what...), written_.store(n + 1, std::memory_order_release);
  }

  std::string in_vain() const {
    std::string who;
    for (int i = 0; i < Stages * Cards; ++i)
      if (const uint32_t w = flag(set_.post.status + i)) {
        char text[120];
        snprintf(text, sizeof text, "%s card %d of stage %c (0x%08x, round %u is the next to end there)", who.empty() ? "waited in vain:" : ",", i % Cards, 'A' + i / Cards, w,
                 desk_.next_to_end(i / Cards));
        who += text;
      }
    return who;
  }

  void look_at_cards() {
    if (const std::string who = in_vain(); !who.empty()) return desk_.give_up(clock_now(), who);
    if (const uint64_t t = trouble_.load(std::memory_order_acquire)) {
      char text[120];
      snprintf(text, sizeof text, "a launch on card %d, queue %d, ended with CUDA error %d", int(t >> 4 & 0xf), int(t & 0xf), int(t >> 16));
      desk_.give_up(clock_now(), text, t >> 8 & 0xff);
    }
  }

  // The first fault is the last thing that happens. A start that lets a waiting graph go is still written.
  void give_up() {
    carry_out(clock_now());
    trouble_ = ~uint64_t{0};  // what a launching thread still has in its ring stays there
    // Where one card falls silent others wait in vain as well, and not always the nearest gives up first: a tenth of a second later all of them have.
    if (!in_vain().empty()) std::this_thread::sleep_for(std::chrono::milliseconds(100));
    why_ = in_vain();
    if (why_.empty()) why_ = desk_.fault()->what;
    broken_ = true;
    outbell_.ring();
  }

  using Snaps = std::array<Work, Stages * Cards>;
  struct Asked {  // an order of the keeper's that is not over
    enum { Seat, Memory, Nothing } what;  // whether the desk waits for it, and for what
    void* order;
    Turn turn;
    int32_t seat;
    int32_t mark = 0;  // of a save, since when, and its launches: the launching threads read them until the order is over
    Time since = 0;
    std::unique_ptr<Snaps> snaps = nullptr;
  };

  SetC set_;
  const Plan plan_;
  Desk desk_;
  Seats only_;
  std::vector<Asked> asked_;
  std::vector<std::unique_ptr<Snaps>> wrong_ones_;  // BREAK 45 only
  std::vector<Opening> opening_;           // [seats][cards], and the launches that write them
  std::vector<Work> open_;
  std::atomic<uint64_t> trouble_{0};
  std::vector<std::vector<Work>> works_;
  Hand own_;
  std::vector<std::unique_ptr<Hand>> hands_;
  Ring<Mail, 1024> inbox_;
  Ring<WordsC, 65536> outbox_;
  Bell inbell_, outbell_;
  std::mutex front_;
  std::atomic<bool> closing_{false}, broken_{false};
  std::string why_;
  Time closed_ = 0;  // since when the end is on its way; 0: it is not
  std::vector<Block> blocks_;
  std::vector<Entry> diary_;
  std::atomic<size_t> written_{0};
  std::thread thread_;
};
}  // namespace
}  // namespace ink::run

using namespace ink::run;

namespace {
thread_local std::string said;
template <class F>
auto guard(F f, decltype(f()) otherwise) -> decltype(f()) {
  try {
    return f();
  } catch (const std::exception& e) {
    said = e.what();
    return otherwise;
  }
}
}  // namespace

extern "C" const char* ink_run_said() { return said.c_str(); }
extern "C" void* ink_run_new(const PlanC* plan, const SetC* set) {
  return guard([&]() -> void* { return new Runner(*plan, *set); }, nullptr);
}
extern "C" int ink_run_submit(void* r, const AskC* ask) {
  return guard([&] { return static_cast<Runner*>(r)->submit(*ask), 0; }, 1);
}
extern "C" int ink_run_cancel(void* r, uint32_t turn) {
  return guard([&] { return static_cast<Runner*>(r)->cancel(turn), 0; }, 1);
}
extern "C" int32_t ink_run_words(void* r, WordsC* out, int32_t most, int64_t ns) { return static_cast<Runner*>(r)->words(out, most, ns); }
extern "C" const char* ink_run_fault(void* r) { return static_cast<Runner*>(r)->fault(); }
extern "C" int64_t ink_run_diary(void* r, const Entry** first) { return static_cast<Runner*>(r)->diary(first); }
extern "C" int32_t ink_run_entry_bytes() { return sizeof(Entry); }
extern "C" void ink_run_close(void* r) { static_cast<Runner*>(r)->close(); }
extern "C" void ink_run_free(void* r) { delete static_cast<Runner*>(r); }
extern "C" void ink_run_tally(void* r, int64_t* out) { copy_out(static_cast<Runner*>(r)->tally(), out); }
extern "C" int32_t ink_run_set_bytes() { return sizeof(SetC); }
extern "C" int32_t ink_run_plan_bytes() { return sizeof(PlanC); }
extern "C" int32_t ink_run_tally_bytes() { return sizeof(Tally); }
