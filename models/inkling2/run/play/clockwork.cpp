// SPDX-License-Identifier: Apache-2.0
// The three stages played by a clock that nobody waits for: times from the table, the toy model of toy.h in place of the kernels, and the core exactly as it runs on the cards.
// Everything that happens is written down; the test reads it. What a real card would suffer in silence is written down too (`wrong`): a landing place written over before the next
// board has taken it, a third graph in a line, a chunk's memory used while somebody still reads it.
#include <algorithm>
#include <cstring>
#include <functional>
#include <memory>
#include <queue>

#include "../diary.h"
#include "../run.h"
#include "keeping.h"
#include "toy.h"

namespace ink::run {
namespace {
using toy::Now;

struct TurnC {
  AskC ask;
  int64_t at;         // when it comes; after a turn that it follows: how long after that one's end
  int64_t cancel_at;  // the same way; -1: never
  int32_t follows;    // -1, or the turn (its place in the list) whose prompt and answer stand before this prompt
  int32_t pad[3];     // Ways lies at multiples of 16 bytes
};
static_assert(sizeof(TurnC) == 112);
struct WayC {
  int64_t card_to_host, host_to_card, launch;  // nanoseconds: a flag travels, a flag travels, a stage's launching thread puts a graph into the queues of its four cards
  int64_t piece[Stages][Queues][Sizes];        // time of a piece
  int32_t by_table;                            // 1: the pieces that do the rows take what the plan's table says, and all others nothing
  float often[Guesses];                        // how often guess i of a block is right; [0] < 0: as toy.h says
  int32_t log;                                 // 1: write everything down
  int64_t fetch, save, snap;                   // a kept chat comes in; a mark goes out, behind its launch; that launch
  RoomsC rooms;                                // for a plan whose keeper takes marks
};

class Clockwork {
 public:
  Clockwork(const PlanC& plan, const WayC& way, const TurnC* turn, int32_t turns)
      : plan_(plan_of(plan)), way_(way), desk_(plan_of(plan)), seats_(plan.seats), opening_(plan.seats), only_(plan.seats),
        keeping_(plan.seats, way.rooms, [this](int32_t seat, int32_t from) { std::fill(seats_[seat].text.begin() + std::min<size_t>(from, seats_[seat].text.size()), seats_[seat].text.end(), -7); }),
        turn_(turn, turn + turns), text_(turns), said_(turns), ended_(turns, -1), block_(plan.seats) {
    for (auto& s : seats_) {
      for (auto& ring : s.ring) std::fill(ring, ring + toy::Ring, 0xDEADu);
      s.now.block_for = -1, s.now.chain = 0;
      std::memset(s.now.ring, 0xAD, sizeof s.now.ring);
      s.text.resize(plan.longest + MostRows);
    }
    if (plan_.marks) desk_.marks(0, keeping_.free_places());
    for (int32_t i = 0; i < turns; ++i)
      if (turn_[i].follows < 0) come(i, turn_[i].at, 0);
  }

  void run(int64_t until) {
    while (!events_.empty() && !desk_.fault()) {
      const Event e = events_.top();
      events_.pop();
      if (e.at > until) return void(wrong("time is over"));
      now_ = e.at;
      (*e.what)();
      look_at_blocks();
      carry_out();
    }
  }

  std::string wrong_;
  std::vector<Entry> log_;
  const Desk& desk() const { return desk_; }
  int64_t now() const { return now_; }
  const std::vector<int64_t>& ends() const { return ended_; }
  bool gives_way() const { return wanted_[0] || wanted_[1] || wanted_[2]; }

 private:
  struct Event {
    int64_t at;
    uint64_t order;
    std::shared_ptr<std::function<void()>> what;
    bool operator<(const Event& o) const { return at != o.at ? at > o.at : order > o.order; }
  };
  struct Hand { uint32_t flag = 0; bool taken = true, names = false; Round head{}; uint32_t state[Stages][Rows]{}; };  // names: it was started with rows, so its launches name a seat
  struct Chunkful { uint32_t number = 0; bool taken = true; Chunk record{}; std::vector<uint32_t> state[Stages]; };
  struct SeatOnCards {
    uint32_t ring[2][toy::Ring];  // of stages A and B; C's own are in `now`
    Now now;
    std::vector<int32_t> text;    // stage C's
    int32_t next = -1, token = 0;  // the row that comes next in the chain that lives there, and what it must be fed; token -1: the chain has been opened for a prompt's tokens, and the first one says it
    int32_t start = 0, taken = 0;  // where that chain began; the rows below this one are in the drafter's memory
    int32_t named = 0;             // launches under way that name this seat
    int32_t top[Stages]{};         // one past the highest row that a stage has worked on since the seat was given
    uint32_t alive = 0;            // the chain that lives there by the host's word, as stage B sees it
    Wish wish{};                   // the last further block that the host asked for, as stage C sees it
  };
  static constexpr int MostRows = 128;  // behind the longest text: rows of a chunk, or of a round
  struct Line { std::deque<Go> graph; bool running = false; uint32_t rounds = 0; };

  void at(int64_t when, std::function<void()> what) { events_.push({when, ++order_, std::make_shared<std::function<void()>>(std::move(what))}); }
  void wrong(const std::string& what) { wrong_ += std::to_string(now_) + " ns: " + what + "\n"; }
  template <class... T>
  void write(const T&... what) {
    if (way_.log) log_.push_back(note(now_, what...));
  }

  // A block stays where it is until the next one of its seat is written over it, and the host looks for the chain and the place it waits for.
  void look_at_blocks() {
    for (size_t i = 0; i < block_.size(); ++i)
      if (desk_.waits_for_block(int(i)).is(block_[i].chain, block_[i].pos)) {
        write(block_[i]);
        desk_.block(now_, block_[i]);
      }
  }

  // ---- the front end
  void come(int32_t i, int64_t when, int64_t base) {
    at(when, [this, i] {
      AskC a = turn_[i].ask;
      std::vector<Token> prompt;
      if (const int32_t f = turn_[i].follows; f >= 0) prompt = text_[f], prompt.insert(prompt.end(), said_[f].begin(), said_[f].end());
      prompt.insert(prompt.end(), a.token, a.token + a.tokens);
      text_[i] = prompt;
      a.turn = uint32_t(i), a.token = prompt.data(), a.tokens = int32_t(prompt.size());
      desk_.submit(now_, ask_of(a, plan_));
    });
    if (turn_[i].cancel_at >= 0) at(base + turn_[i].cancel_at, [this, i] { desk_.cancel(now_, Turn(i)); });
  }

  // ---- the keeper
  struct Asked { Turn turn; std::vector<Token> prompt; int32_t places; };
  void bring(const Asked& a) {
    Brought b;
    const Keeping::Mark* from = nullptr;
    const int32_t count = int32_t(a.prompt.size());
    if (!plan_.marks) b = only_.bring(a.prompt.data(), count);
    else if (const auto g = keeping_.bring(a.prompt.data(), count, a.places)) b = g->to, from = g->from;
    else b.seat = -1;
    if (b.seat < 0) return void(asked_.push_back(a));  // until somebody lets go
    SeatOnCards& s = seats_[b.seat];
    if (s.named) wrong("the keeper writes into seat " + std::to_string(b.seat) + " while " + std::to_string(s.named) + " launches that name it are under way");
    if (from) {
      std::copy(from->ring[0], from->ring[0] + toy::Ring, s.ring[0]), std::copy(from->ring[1], from->ring[1] + toy::Ring, s.ring[1]);
      std::memcpy(s.now.ring, from->ring, sizeof s.now.ring);
      std::copy(from->text.begin(), from->text.end(), s.text.begin());
    }
    s.taken = s.top[0] = s.top[1] = s.top[2] = b.at;
    write(a.turn, b);
    desk_.fetched(now_, a.turn, b);
  }
  void order(const Fetch& f) {
    write(f);
    Asked a{f.turn, {f.token, f.token + f.count}, f.places};
    at(now_ + way_.fetch, [this, a] { bring(a); });
  }
  void order(const Widen& w) {
    at(now_ + way_.fetch, [this, w] {
      const bool done = keeping_.widen(w.seat, w.places);
      write(w.seat, w.places, done);
      desk_.widened(now_, w.seat, done);
    });
  }
  void order(const LetGo& l) {
    write(l);
    SeatOnCards& s = seats_[l.seat];
    if (s.named) wrong("seat " + std::to_string(l.seat) + " goes back while " + std::to_string(s.named) + " launches that name it are under way");
    if (s.taken < int32_t(l.text.size())) wrong("seat " + std::to_string(l.seat) + " is said to hold " + std::to_string(l.text.size()) + " rows, the drafter has taken in " + std::to_string(s.taken));
    if (!std::equal(l.text.begin(), l.text.end(), s.text.begin())) wrong("seat " + std::to_string(l.seat) + " is said to hold another text than stands there");
    if (plan_.marks) keeping_.let_go(l.seat, l.text.data(), int32_t(l.text.size()), l.high);
    else only_.let_go(l.seat, l.text.data(), int32_t(l.text.size()), l.high);
    try_again();
  }
  void try_again() {
    std::vector<Asked> again;
    again.swap(asked_);
    for (Asked& a : again) at(now_, [this, a = std::move(a)] { bring(a); });
  }
  void order(const Save& s) {
    write(s);
    if (!keeping_.free_places()) wrong("a mark without a place for it");
    if (int32_t(marking_.size()) != s.mark - 1) wrong("mark " + std::to_string(s.mark) + " is told out of its turn");
    marking_.push_back(keeping_.begin(s.seat, s.token, s.at));
    seats_[s.seat].named += Stages;
  }
  void snap(const Go& g) {
    line_[g.stage][0].running = true;
    write(g, Kind::Began);
    at(now_ + way_.snap, [this, g] {
      Keeping::Mark* const m = marking_[g.piece - 1];
      SeatOnCards& s = seats_[m->seat];
      const int32_t upto = int32_t(m->text.size());
      if (s.top[g.stage] < upto || s.top[g.stage] > upto + Back) wrong("a mark at " + std::to_string(upto) + " when stage " + std::to_string(g.stage) + " has worked on rows up to " + std::to_string(s.top[g.stage]));
      if (g.stage < 2) std::copy(s.ring[g.stage], s.ring[g.stage] + toy::Ring, m->ring[g.stage]);
      else {
        std::copy(s.now.ring[2], s.now.ring[2] + toy::Ring, m->ring[2]);
        if (s.taken < upto) wrong("a mark at " + std::to_string(upto) + " and the drafter has taken in " + std::to_string(s.taken));
      }
      --s.named;
      if (++m->parts == Stages) save(m);
      end(g);
    });
  }
  // The rows of the far layers go out behind the launch, while the seat goes on, but not while a chunk's state wants the way.
  void save(Keeping::Mark* m) {
    if (gives_way()) return void(held_.push_back(m));
    at(now_ + way_.save, [this, m] {
      if (!std::equal(m->text.begin(), m->text.end(), seats_[m->seat].text.begin())) wrong("what stands before the mark at " + std::to_string(m->text.size()) + " has changed before it was saved");
      keeping_.arrive(m);
      desk_.marks(now_, keeping_.free_places());
      try_again();
    });
  }
  void order(const GiveWay& g) {
    if (wanted_[g.stage] == g.wanted) wrong("the keeper is told a second time what it knows about the way out of stage " + std::to_string(g.stage));
    wanted_[g.stage] = g.wanted;
    std::vector<Keeping::Mark*> again;
    if (!gives_way()) again.swap(held_);
    for (Keeping::Mark* m : again) save(m);
  }
  // A launch may name no place without memory, not even in rows that are dead.
  void reaches(int32_t seat, int32_t to, const char* what) {
    if (plan_.marks && to > keeping_.places(seat)) wrong(std::string(what) + " names place " + std::to_string(to - 1) + " of seat " + std::to_string(seat) + ", which has memory under " + std::to_string(keeping_.places(seat)));
  }

  // ---- the host's orders
  void carry_out() {
    std::vector<Order> orders;
    orders.swap(desk_.orders());
    for (const Order& o : orders) std::visit([this](const auto& x) { order(x); }, o);
  }
  void order(const Start& s) {
    const Round& r = s.round;
    write(s);
    if (r.step != ++starts_) wrong("start " + std::to_string(r.step) + " after " + std::to_string(starts_ - 1));
    if (r.live && r.first / Rows != (r.first + r.live - 1) / Rows) wrong("round " + std::to_string(r.step) + " crosses a multiple of eight places of its chain");
    if (r.live) seats_[r.slot].named += Stages;
    at(now_ + way_.host_to_card, [this, r] { start_[r.step % StepRing] = r, go_on(0, 0); });
  }
  void order(const Lives& l) {
    if (int32_t(l.chain - seats_[l.seat].now.chain) > 0 && seats_[l.seat].named) wrong("stage B is told of chain " + std::to_string(l.chain) + " in seat " + std::to_string(l.seat) + ", where " + std::to_string(seats_[l.seat].now.chain) + " lives");
    at(now_ + way_.host_to_card, [this, l] { seats_[l.seat].alive = l.chain; });
  }
  void order(const Asks& a) {
    write(a);
    SeatOnCards& s = seats_[a.seat];
    if (s.wish.chain == a.wish.chain && s.wish.last >= a.wish.last) wrong("a second wish for the block behind place " + std::to_string(a.wish.last));
    at(now_ + way_.host_to_card, [&s, w = a.wish] { s.wish = w; });
  }
  void order(const Feed& f) {
    write(f);
    Chunk& c = chunk_[f.head.step % ChunkRing];
    c.head = f.head, c.how = f.how;
    std::copy(f.token, f.token + f.head.live, c.token);
    const auto& pieces = plan_.pieces[fits(f.head.live, plan_.rows)];
    for (const Piece& p : pieces) seats_[f.head.slot].named += !p.last_only || f.head.after == EndsHere;
  }
  void order(const Open& o) {
    opening_[o.seat] = o;
    ++seats_[o.seat].named;
  }
  void open(const Go& g) {
    line_[g.stage][0].running = true;
    write(g, Kind::Began);
    const Open& o = opening_[g.piece];
    SeatOnCards& s = seats_[g.piece];
    s.now.chain = o.chain, s.now.seed = uint32_t(o.how.seed), s.next = s.start = s.taken, s.token = -1;
    --s.named;
    end(g);
  }
  void order(const Go& g) {
    write(g);
    hand_[g.stage] = std::max(hand_[g.stage], now_) + way_.launch;
    at(hand_[g.stage], [this, g] {
      Line& line = line_[g.stage][g.queue];
      line.graph.push_back(g);
      if (line.graph.size() > InLine) wrong("three graphs in the line of stage " + std::to_string(g.stage));
      go_on(g.stage, g.queue);
    });
  }
  void order(const Say& s) {
    const int32_t i = int32_t(s.turn);
    write(s);
    if (ended_[i] >= 0) wrong("words after the end of turn " + std::to_string(i));
    said_[i].insert(said_[i].end(), s.token, s.token + s.count);
    if (s.end == End::None) return;
    ended_[i] = now_;
    for (int32_t k = 0; k < int32_t(turn_.size()); ++k)
      if (turn_[k].follows == i) come(k, now_ + turn_[k].at, now_);
  }

  // ---- the cards
  void go_on(int stage, int queue) {
    Line& line = line_[stage][queue];
    if (line.running || line.graph.empty()) return;
    const Go g = line.graph.front();
    if (g.size >= 0) return piece(g);
    if (g.size == AMark) return snap(g);
    if (g.size == AnOpening) return open(g);
    const uint32_t step = line.rounds + 1;  // a card counts the rounds itself
    if (stage == 0) {
      const Round r = start_[step % StepRing];
      if (r.step != step) return;  // waits for the host
      ++line.rounds;
      Hand h;
      h.head = r, h.names = r.live > 0;
      round(g, h);
    } else {
      Hand& h = landing_[stage - 1][step % Places];
      if (h.flag != step) return;  // waits for the board before
      ++line.rounds;
      h.taken = true;
      round(g, h);
    }
  }
  int64_t ns(float ms) const { return int64_t(double(ms) * 1e6 + 0.5); }
  int64_t piece_ns(const Go& g, int name) const {
    if (!way_.by_table) return way_.piece[g.stage][g.queue][g.size];
    const Round& h = work_[g.stage].record.head;
    return name == AWork || name == BWork || name == CWork ? ns(chunk_ms(plan_.table, g.stage, h.live, h.pos)) : 0;
  }

  void round(const Go& g, Hand h) {
    const int s = g.stage;
    SeatOnCards& seat = seats_[h.head.slot];
    if (s == 1 && int32_t(uint32_t(h.head.chain) - seat.alive) < 0) h.head.live = 0;  // dead by the host's word: no row goes on
    line_[s][0].running = true;
    write(g, Kind::Began);
    if (h.head.live) reaches(h.head.slot, h.head.pos + Rows, "a round"), seat.top[s] = std::max(seat.top[s], h.head.pos + h.head.live);
    if (s < 2) return at(now_ + ns(plan_.table.round_ms[s][h.head.live]), [this, g, h, s, &seat]() mutable {
      seat.named -= h.names;
      for (int r = 0; r < h.head.live; ++r) h.state[s][r] = toy::row(seat.ring[s], h.head.pos + r, s ? h.state[0][r] : uint32_t(h.head.token[r]) + 1);
      Hand& to = landing_[s][h.head.step % Places];
      if (!to.taken) wrong("round " + std::to_string(h.head.step) + " lands on one that stage " + std::to_string(s + 1) + " has not taken");
      h.flag = h.head.step, h.taken = false;
      to = h;
      end(g);
      go_on(s + 1, 0);
    });
    const bool dead = h.head.live && h.head.chain != int32_t(seat.now.chain);
    at(now_ + ns(plan_.table.round_ms[2][dead ? 0 : h.head.live]), [this, g, h, dead, &seat] {
      Verdict v{};
      v.step = h.head.step, v.slot = h.head.slot, v.chain = int32_t(seat.now.chain), v.certain = -1;
      if (h.head.live && !dead) judge(h, seat, v);
      at(now_ + way_.card_to_host, [this, v] { tell(v); });
      const auto over = [this, g, names = h.names, &seat] { seat.named -= names, end(g); };
      const int32_t next = h.head.pos + v.rows, known = v.certain >= 0 ? 0 : v.rows ? toy::goes_on(seat.now, seat.wish, next) : -1;
      if (known < 0) return over();
      if (v.certain < 0) seat.taken = next, seat.text[next] = v.token[v.rows - 1];
      draft(v.slot, next, known, over);
    });
  }

  void judge(const Hand& h, SeatOnCards& seat, Verdict& v) {
    const Round& r = h.head;
    Now& now = seat.now;
    if (r.pos != seat.next || (seat.token >= 0 && r.token[0] != seat.token)) wrong("round " + std::to_string(r.step) + " goes on with another row than was named");
    for (int i = 0; i < r.live; ++i) {
      const int32_t p = r.pos + i;
      seat.text[p] = r.token[i];
      now.ring[0][p % toy::Ring] = h.state[0][i], now.ring[1][p % toy::Ring] = h.state[1][i];
      int32_t t = toy::word(now.seed, p, toy::row(now.ring[2], p, h.state[1][i]), seat.text.data());
      int32_t guess = i + 1 < r.live ? r.token[i + 1] : r.after;
      const int32_t in_block = p - now.block_for;
      if (guess == YourOwn) guess = now.block_for >= 0 && in_block < Guesses ? now.block[in_block] : EndsHere;
      if (r.hosted >> (GivenFrom + i) & 1) t = guess;
      v.token[v.rows++] = t;
      seat.next = p + 1, seat.token = t;
      if (t != guess) {
        v.certain = t;
        ++now.chain;
        seat.text[p + 1] = t;
        seat.taken = seat.start = p + 1;
        return;
      }
    }
    seat.taken = seat.start + (seat.next - seat.start) / Rows * Rows;  // the others wait for the rest of their lot
  }
  // The block behind the certain token at place `anchor`: the first one of a chain, or a further one, which goes on from `known` guesses.
  template <class F>
  void draft(int32_t slot, int32_t anchor, int32_t known, F then) {
    Now& now = seats_[slot].now;
    Block b{};
    b.chain = now.chain, b.slot = slot;
    toy::draft(now, seats_[slot].text.data(), anchor, known, way_.often, &b);
    now.block_for = anchor;
    std::copy(b.token, b.token + Guesses, now.block);
    at(now_ + ns(plan_.table.draft_ms), [this, b, then] {
      at(now_ + way_.card_to_host, [this, b] { block_[b.slot] = b; });
      then();
    });
  }
  void tell(const Verdict& v) {
    write(v, false);
    desk_.verdict(now_, v);
  }
  void end(const Go& g) {
    Line& line = line_[g.stage][g.queue];
    write(g, Kind::Ended);
    line.running = false;
    line.graph.pop_front();
    at(now_ + way_.card_to_host, [this, g] { desk_.ended(now_, g.stage, g.queue); });
    go_on(g.stage, g.queue);
  }

  // The pieces of a chunk, by their names: on every stage the first takes what has come, the last does the rows; a copy carries them to the next board; `Choose` is the first token.
  // Memory as the real ones have it: one set a stage that is worked on, two landing sets before the next, used in turn.
  enum Name { ATake, AWork, ACopy, BTake, BWork, BCopy, CTake, CWork };
  void piece(const Go& g) {
    line_[g.stage][g.queue].running = true;
    write(g, Kind::Began);
    const Piece& p = plan_.pieces[g.size][g.piece];
    const int s = p.stage;
    if (p.name == ATake) {
      Chunkful& w = work_[0];
      if (!w.taken) wrong("a chunk is taken in on stage A before the last one has left");
      w.number = ++chunks_[0], w.record = chunk_[w.number % ChunkRing], w.taken = false;
      if (w.record.head.step != w.number) wrong("chunk " + std::to_string(w.number) + " was not written");
    } else if (p.name == BTake || p.name == CTake) {
      Chunkful &w = work_[s], &from = land_[s - 1][++chunks_[s] % 2];
      if (from.number != chunks_[s] || from.taken) wrong("chunk " + std::to_string(chunks_[s]) + " has not come to stage " + std::to_string(s));
      if (s == 1 && !w.taken) wrong("a chunk is taken in on stage B before the last one has left");
      w = from, w.taken = false, from.taken = true;
    }
    at(now_ + piece_ns(g, p.name), [this, g, s, name = p.name, choose = p.last_only] {
      Chunkful& w = work_[s];
      const Round h = w.record.head;
      if (name == AWork || name == BWork || name == CWork) {
        SeatOnCards& seat = seats_[h.slot];
        reaches(h.slot, h.pos + plan_.rows[g.size], "a chunk");
        seat.top[s] = h.pos + h.live;
        if (s == 2) seat.taken = h.pos + h.live;
        for (int b = 0; b < s; ++b)
          if (int32_t(w.state[b].size()) < h.live) w.state[b].resize(h.live, 0xDEADu);  // a core that does not wait: these rows have not come, as the take has said already
        w.state[s].resize(h.live);
        if (s && int32_t(w.state[s - 1].size()) != h.live) {
          wrong("stage " + std::to_string(s) + " works on rows of chunk " + std::to_string(h.step) + " that nobody has sent");
          w.state[s - 1].resize(h.live);
        }
        for (int32_t i = 0; i < h.live; ++i) {
          const int32_t at = h.pos + i;
          w.state[s][i] = toy::row(s < 2 ? seat.ring[s] : seat.now.ring[2], at, s ? w.state[s - 1][i] : uint32_t(w.record.token[i]) + 1);
          if (s == 2) seat.text[at] = w.record.token[i], seat.now.ring[0][at % toy::Ring] = w.state[0][i], seat.now.ring[1][at % toy::Ring] = w.state[1][i];
        }
        if (s < 2 && plan_.marks && !wanted_[s]) wrong("the state of chunk " + std::to_string(h.step) + " is about to leave stage " + std::to_string(s) + ", and the keeper has not been asked to give way");
      } else if (name == ACopy || name == BCopy) {
        Chunkful& to = land_[s][w.number % 2];
        if (!to.taken) wrong("chunk " + std::to_string(w.number) + " lands on one that stage " + std::to_string(s + 1) + " has not taken");
        to = w, to.taken = false, w.taken = true;
      }
      if (!choose) return --seats_[h.slot].named, end(g);
      Now& now = seats_[h.slot].now;
      now.seed = uint32_t(w.record.how.seed);
      Verdict v{};
      v.step = h.step, v.slot = h.slot, v.chain = h.chain, v.rows = 1;
      const int32_t last = h.pos + h.live - 1;
      v.certain = v.token[0] = toy::word(now.seed, last, now.ring[2][last % toy::Ring], seats_[h.slot].text.data());
      now.chain = uint32_t(h.chain) + 1;
      seats_[h.slot].text[last + 1] = seats_[h.slot].token = v.certain, seats_[h.slot].next = seats_[h.slot].start = last + 1;
      at(now_ + way_.card_to_host, [this, v] {
        write(v, true);
        desk_.first(now_, v);
      });
      draft(h.slot, last + 1, 0, [this, g, slot = h.slot] { --seats_[slot].named, end(g); });
    });
  }

  Plan plan_;
  WayC way_;
  Desk desk_;
  std::vector<SeatOnCards> seats_;
  std::vector<Open> opening_;  // the last one of each seat
  Seats only_;
  Keeping keeping_;
  std::vector<Asked> asked_;
  std::vector<Keeping::Mark*> marking_;  // by the number the desk gave them, from 1
  std::vector<Keeping::Mark*> held_;     // they wait until the way is free
  bool wanted_[Stages]{};
  std::vector<TurnC> turn_;
  std::vector<std::vector<Token>> text_, said_;
  std::vector<int64_t> ended_;
  std::priority_queue<Event> events_;
  uint64_t order_ = 0;
  int64_t now_ = 0;
  uint32_t starts_ = 0, chunks_[Stages]{};
  std::array<Round, StepRing> start_{};
  std::array<Chunk, ChunkRing> chunk_{};
  std::vector<Block> block_;
  Hand landing_[2][Places];
  Chunkful work_[Stages], land_[2][2];
  Line line_[Stages][Queues];
  int64_t hand_[Stages]{};  // when a stage's launching thread is through with what it was told
};
}  // namespace
}  // namespace ink::run

using namespace ink::run;

// Into how many chunks the runner would cut such a text.
extern "C" int32_t ink_play_cut(const PlanC* p, int32_t left, int32_t before, int32_t alone) { return cut(left, before, *std::max_element(p->rows, p->rows + Sizes), alone != 0, p->table); }

// Plays the turns to their end. The caller reads the log and the complaints, then lets go.
extern "C" void* ink_play_run(const PlanC* plan, const WayC* way, const TurnC* turn, int32_t turns, int64_t until) {
  auto* c = new Clockwork(*plan, *way, turn, turns);
  c->run(until);
  if (c->desk().fault()) c->wrong_ += "fault: " + c->desk().fault()->what + "\n";
  else if (!c->desk().idle()) c->wrong_ += "it stands still with work left\n";
  else if (c->gives_way()) c->wrong_ += "nothing is left to do, and the keeper still gives way\n";
  return c;
}
extern "C" int64_t ink_play_log(void* p, const Entry** first) { return *first = static_cast<Clockwork*>(p)->log_.data(), int64_t(static_cast<Clockwork*>(p)->log_.size()); }
extern "C" const char* ink_play_wrong(void* p) { return static_cast<Clockwork*>(p)->wrong_.c_str(); }
extern "C" int64_t ink_play_end(void* p, int32_t turn) { return static_cast<Clockwork*>(p)->ends()[turn]; }
extern "C" void ink_play_free(void* p) { delete static_cast<Clockwork*>(p); }
extern "C" void ink_play_tally(void* p, int64_t* out) { copy_out(static_cast<Clockwork*>(p)->desk().tally(), out); }
extern "C" int32_t ink_play_entry_bytes() { return sizeof(Entry); }
extern "C" int32_t ink_play_tally_bytes() { return sizeof(Tally); }
