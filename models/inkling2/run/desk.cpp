// SPDX-License-Identifier: Apache-2.0
// The core (desk.h). Every call takes one piece of news into the state and then asks, until nothing more can be done: which start, which launches, which words?
//
// BREAK builds, each with one fault that the tests must find: 1 the rows of a dead round are taken for good; 2 a start is written twice; 3 a new chain keeps the old
// number; 4 guesses are said before their verdict; 5 rows are sent behind a stop token; 6 a landing place is used again too early; 7 a seat is taken to hold rows that later
// ones have written over (seats.h); 8 another guess is sent than the one that was named; 9 a seat goes back to the keeper while rounds that name it are under way; 10 one word more
// than asked for; 11 a cancelled turn's rows go on; 12 a seat is given away while a turn holds it (seats.h); 13 more than eight rows of a turn under way; 14 a piece's end is not waited
// for; 15 a round crosses a multiple of eight places of its chain; 16 a new chain waits for its guesses, 17 a text is cut into as few chunks as go (rows.h) (both: right words, but late);
// 18 a mark is launched behind what comes after it; 19 a mark does not wait for its chunk; 20 rows go to places without memory; 21 a seat goes back while a mark of it is under way;
// 22 a seat is said to hold rows at a turn's end that the drafter has not taken in; 23 a wrong source goes on being counted (guesses.h);
// 24 stage B is told of a chain before it begins; 25 it is never told (right words, but late); 26 to 28 drafter and copy are joined wrongly (guesses.h); 29 no round waits for a verdict that is near (rows.h;
// right words, but late); 30 the keeper is asked to give way only when a chunk's state is leaving already, 31 it is never told that the way is free again; 32 a piece of reading takes only the holes
// between rounds, 33 rounds take only the holes between pieces (both: right words, but late).
// 40 to 42 a further block of a chain that lives is wished for or read wrongly (guesses.h); 43 the block before is taken for it (guesses.h); 44 a chain is closed although a further block has been wished for
// (right words, but late).
// 34 to 39 are of prompts that go through the stages in rounds (Telling): 34 one of their tokens is compared with the model's word like a guess; 35 stage C hears of the chain behind its first round; 36 the rounds
// run further ahead of their verdicts than a next turn could bear if this one were cancelled; 37 the mark at the prompt's end does not wait for the last round; 38 the rows of a last lot that is not full are kept
// when the turn is cancelled; 39 pieces of another prompt go between its rounds (right words, but late); 46 short prompts one behind the other hold up a reader for as long as they come (right words, but late).
// 47 a round takes rows along however unlikely they are (rows.h; right words, but late).
// 45 is runner.cpp's: a mark's launches are found by the last bits of its number.
#include "desk.h"

#include <stdexcept>

namespace ink::run {
namespace {
template <class... F>
struct Cases : F... {
  using F::operator()...;
};
template <class... F>
Cases(F...) -> Cases<F...>;

bool among(const std::vector<Token>& some, Token t) { return std::find(some.begin(), some.end(), t) != some.end(); }
}  // namespace

Desk::Desk(Plan plan) : plan_(std::move(plan)), seats_(plan_.seats > 0 ? plan_.seats : 0) {
  const auto wrong = [](const char* what) { throw std::invalid_argument(what); };
  if (plan_.seats < 1 || plan_.at_once < 1 || plan_.at_once > plan_.seats || plan_.longest < 2 || plan_.patience <= 0) wrong("seats, turns at once, longest conversation or patience");
  for (int s = 0; s < Sizes; ++s) {
    const auto& pieces = plan_.pieces[s];
    if (!plan_.rows[s] != pieces.empty() || plan_.rows[s] < 0 || plan_.rows[s] > ChunkRows || pieces.size() > MostPieces) wrong("a chunk's rows or pieces");
    for (int i = 0; i < int(pieces.size()); ++i) {
      const Piece& p = pieces[i];
      if (p.stage < 0 || p.stage >= Stages || p.queue < 0 || p.queue >= Queues || p.name < -1 || p.name > 63 || (p.last_only && p.name >= 0)) wrong("a piece");
      for (const Need& n : p.need) {
        const auto named = [&](const Piece& x) { return x.name == n.name; };
        if (n.name >= 0 && (n.back < 0 || n.back > 2 || std::none_of(pieces.begin(), n.back ? pieces.end() : pieces.begin() + i, named))) wrong("what a piece waits for");
      }
      if (!p.last_only) (p.queue ? copies_ : works_)[s][p.stage].set(i);
    }
    if (!pieces.empty() && (pieces[0].stage != 0 || pieces[0].queue != 0)) wrong("a chunk begins on stage A");
  }
  most_ = *std::max_element(plan_.rows, plan_.rows + Sizes);
  if (!most_) wrong("no chunk size");
  if (plan_.grid < 1 || plan_.least < 1 || plan_.more < 1) wrong("how often marks are made, or how much memory is asked for");
  if (plan_.brief < 0 || (plan_.brief && (plan_.brief_rows < 1 || plan_.brief_rows > Rows || most_ < Rows))) wrong("the rounds of a short prompt");
  writers_.reserve(plan_.at_once), who_.reserve(plan_.at_once), orders_.reserve(64), said_.reserve(16);
}

// ---- news

void Desk::submit(Time now, Ask&& ask) {
  if (fault_ || closing_) return;
  ask.longest = std::min(ask.longest, plan_.longest - int32_t(ask.text.size()));  // a full chat ends an answer like its limit
  if (!plan_.marks) ask.marks.clear();
  turns_.push_back(Talk{std::move(ask), 0, 0, 0, Waiting{}});
  decide(now);
}

void Desk::cancel(Time now, Turn turn) {
  if (Talk* t = find(turn); t && !fault_) {
    if (const auto* c = std::get_if<Coming>(&t->is); c && c->gone) return;
    said_.push_back(Say{turn, 0, {}, End::Cancelled, t->kept});
#if BREAK != 11
    leave(*t);
#else
    t->ask.longest = t->answer + 9;  // it writes on for a while, unheard
#endif
    decide(now);
  }
}

void Desk::verdict(Time now, const Verdict& v) {
  if (fault_) return;
  const uint32_t step = judged_ + 1;
  const Flight& f = flight_[step % Flights];
  const Round& r = f.round;
  if (v.step != step || step > started_) return fail("a verdict for a round that was not started", 2, v.step);
  judged_ = step;
  if (!r.live) {
    if (v.rows || v.certain >= 0) return fail("a verdict with rows for an empty round", 2, step);
    return decide(now);
  }
  Seat& seat = seats_[r.slot];
  if (v.slot != r.slot || (v.chain != int32_t(seat.alive) && BREAK != 3)) return fail("host and stage C disagree about the chain that lives in seat " + std::to_string(r.slot), 2, step);
  Talk* t = find(f.turn);
  if (r.chain != int32_t(seat.alive)) {
#if BREAK == 1
    if (t) take(*t, r.token, r.live, false);
    return decide(now);
#endif
    const auto* w = t ? std::get_if<Writing>(&t->is) : nullptr;
    if (v.rows || v.certain >= 0 || (w && w->chain.number == uint32_t(r.chain))) return fail("a verdict that does not fit a dead round", 2, step);
    tally_.rounds[r.live - 1][0].more();
    return decide(now);
  }
  const bool over = v.certain >= 0;
  bool sound = v.rows >= 1 && v.rows <= r.live && (over ? v.token[v.rows - 1] == v.certain : v.rows == r.live && r.after != EndsHere);
  for (int i = 0; sound && i + 1 < v.rows; ++i) sound = v.token[i] == r.token[i + 1];
  const Token asked = v.rows < 1 || v.rows > r.live ? 0 : v.rows < r.live ? r.token[v.rows] : r.after;  // the guess its last row was asked about
  if (sound && asked >= 0) sound = (v.token[v.rows - 1] == asked) != over;
  if (f.given) sound = sound && v.rows == r.live && over == (r.after == EndsHere);  // what is given stands
  if (!sound) return fail("a verdict that does not fit its round", 2, step);
  if (!f.given) tally_.rounds[r.live - 1][v.rows].more();
  if (over) lives(r.slot, seat.alive + 1), flight_[step % Flights].owes = {seat.alive, r.pos + v.rows - 1};
  if (!t) return decide(now);  // the turn is gone; only the count of chains goes on
  if (auto* w = std::get_if<Telling>(&t->is)) {
    w->judged = r.pos + v.rows;
    if (over) begin_to_write(now, *t, r.slot, v.certain);
    return decide(now);
  }
  if (take(*t, v.token, v.rows, over)) {
    Chain& c = std::get<Writing>(t->is).chain;
    if (over) begin_chain(now, *t, BREAK == 3 ? c.number : seat.alive);
    else {
      c.guess.erase(c.guess.begin(), c.guess.begin() + std::min<size_t>(c.guess.size(), v.rows));
      guess_on(*t, c);
      c.since = now;
    }
  }
  decide(now);
}

void Desk::first(Time now, const Verdict& v) {
  if (fault_) return;
  const auto chunk = std::find_if(chunks_.begin(), chunks_.end(), [](const Reads& c) { return c.last && !c.answered; });
  if (chunk == chunks_.end() || chunk->number != v.step) return fail("an answer to a chunk that has no question", 2, 0);
  const Round& h = chunk->head;
  if (v.slot != h.slot || v.chain != h.chain || v.rows != 1 || v.certain < 0 || v.certain != v.token[0]) return fail("an answer that does not fit chunk " + std::to_string(v.step), 2, 0);
  chunk->answered = true;
  lives(h.slot, uint32_t(h.chain) + 1);
  if (Talk* t = find(chunk->turn)) begin_to_write(now, *t, h.slot, v.certain);
  decide(now);
}

void Desk::block(Time now, const Block& b) {
  if (fault_) return;
  if (b.slot < 0 || b.slot >= plan_.seats || !waits_for_block(b.slot).is(b.chain, b.pos)) return;  // its chain is over
  Talk& t = *find(std::get<Held>(seats_[b.slot].is).turn);
  Chain& c = std::get<Writing>(t.is).chain;
  if (!c.sources.fits(b, t.ask.text)) return fail("a block that does not fit chain " + std::to_string(b.chain) + " of seat " + std::to_string(b.slot), 2, 0);
  c.block_due = false;
  c.sources.block(b, t.ask.text);
  guess_on(t, c);
#if BREAK == 4
  if (!c.guess.empty()) said_.push_back(Say{t.ask.turn, 1, {c.guess[0].token}, End::None, t.kept});
#endif
  decide(now);
}

void Desk::ended(Time now, int stage, int queue) {
  if (fault_) return;
  auto& line = line_[stage][queue];
  if (line.empty()) return fail("a graph has ended that was not launched", stage);
  const Item item = line.front();
  line.pop_front();
  if (!line.empty()) line.front().since = now;
  if (item.size == AnOpening) return decide(now);
  if (item.size == AMark) {
    const auto m = std::find_if(marks_.begin(), marks_.end(), [&](const Mark& x) { return x.number == item.piece; });
    m->ended.set(stage);
    if (m->ended.all()) marks_.erase(m);
  } else if (item.size == ARound) {
    ended_[stage] = item.of, flight_[item.of % Flights].left[stage] = now;
    if (stage == Stages - 1 && judged_ < item.of) return fail("a round has ended without a verdict", stage, item.of);
    const Flight& f = flight_[item.of % Flights];
    if (stage == Stages - 1 && f.owes.chain && waits_for_block(f.round.slot) == f.owes)
      return fail(f.owes.chain == uint32_t(f.round.chain) ? "a round has ended without the further guesses that were wished for" : "a round has ended without the guesses for the next chain", stage, item.of);
  } else {
    auto chunk = std::find_if(chunks_.begin(), chunks_.end(), [&](const Reads& c) { return c.number == item.of; });
    chunk->ended.set(item.piece);
    if (const int32_t name = plan_.pieces[chunk->size][item.piece].name; name >= 0) chunk->names |= uint64_t{1} << name;
    while (!chunks_.empty() && chunks_.front().done(plan_.pieces[chunks_.front().size])) {
      if (chunks_.front().last && !chunks_.front().answered) return fail("the last chunk of a prompt has ended without an answer", 2, 0);
      chunks_.pop_front();
    }
  }
  decide(now);
}

void Desk::fetched(Time now, Turn turn, const Brought& b) {
  if (fault_) return;
  Talk* t = find(turn);
  const auto* coming = t ? std::get_if<Coming>(&t->is) : nullptr;
  const int32_t count = coming ? int32_t(t->ask.text.size()) : 0;
  if (!coming || b.seat < 0 || b.seat >= plan_.seats || !std::holds_alternative<Empty>(seats_[b.seat].is) || b.at < 0 || b.at >= count || b.places < count + most_)
    return fail("the keeper gives seat " + std::to_string(b.seat) + " with " + std::to_string(b.places) + " places, " + std::to_string(b.at) + " read already, for a prompt of " + std::to_string(count));
  Seat& s = seats_[b.seat];
  const bool gone = coming->gone;
  s.is = Held{turn}, s.places = b.places, s.asked = 0, s.narrow = false, s.high = b.at;
  t->kept = t->marked = b.at;
  t->is = Reading{b.seat, b.at};
  // Where to leave a mark on the way: at the places that the turn names, and where others have parted from this text; nowhere that saves hardly any reading.
  if (plan_.marks) {
    std::vector<int32_t>& marks = t->ask.marks;
    marks.insert(std::lower_bound(marks.begin(), marks.end(), b.common), b.common);
    int32_t before = b.at;
    marks.erase(std::remove_if(marks.begin(), marks.end(), [&](int32_t m) { return m - before < plan_.least || m >= count || (before = m, false); }), marks.end());
  }
  if (gone) leave(*t);
  else if (is_brief(*t, b.at)) begin_to_tell(now, *t, b.seat, b.at);
  decide(now);
}

void Desk::widened(Time now, int32_t seat, bool done) {
  if (fault_) return;
  Seat& s = seats_[seat];
  if (done) s.places = s.asked;
  s.narrow = !done, s.asked = 0;
  decide(now);
}

void Desk::marks(Time now, int32_t free) {
  if (fault_ || free == free_marks_) return;
  free_marks_ = free;
  decide(now);
}

void Desk::look(Time now) {
  if (fault_) return;
  if (judged_ < started_ && now - flight_[(judged_ + 1) % Flights].since > plan_.patience) {
    const uint32_t step = judged_ + 1;
    int stage = 0;
    while (stage < Stages - 1 && ended_[stage] >= step) ++stage;
    return fail("a round has not come out in time", stage, step);
  }
  for (int s = 0; s < Stages; ++s)
    for (const auto& line : line_[s])
      if (!line.empty() && !(line.front().size == ARound && line.front().of > started_) && now - line.front().since > plan_.patience) {
        const Item& i = line.front();
        if (i.size == ARound) return fail("a round's graph has not ended in time", s, i.of);
        if (i.size == AMark) return fail("mark " + std::to_string(i.piece) + " has not ended in time", s);
        if (i.size == AnOpening) return fail("the opening of seat " + std::to_string(i.piece) + " has not ended in time", s);
        return fail("piece " + std::to_string(i.piece) + " of chunk " + std::to_string(i.of) + " has not ended in time", s);
      }
}

void Desk::close(Time now) {
  if (fault_) return;
  closing_ = true;  // nothing is kept any more, so nobody has to wait for a last mark
  marks_.erase(std::remove_if(marks_.begin(), marks_.end(), [](const Mark& m) { return !m.told; }), marks_.end());
  for (auto i = turns_.begin(); i != turns_.end();) {
    Talk& t = *i++;  // it may be gone behind this
    if (const auto* c = std::get_if<Coming>(&t.is); c && c->gone) continue;
    said_.push_back(Say{t.ask.turn, 0, {}, End::Cancelled, t.kept});
    leave(t);
  }
  decide(now);
}

void Desk::give_up(Time, std::string what, int stage, uint32_t step) { fail(std::move(what), stage, step); }

// ---- what follows

void Desk::decide(Time now) {
  for (bool more = true; more && !fault_;) {
    more = ask_for_seats();
    more = tell_marks() || more;
    more = start_next(now) || more;
    more = launch_first(now) || more;
    for (int s = 1; s < Stages; ++s) more = launch_later(now, s) || more;
    for (int s = 0; s < Stages; ++s)
      for (int q = 1; q < Queues; ++q) more = launch_copies(now, s, q) || more;
    more = give_back() || more;
    more = ask_for_memory() || more;
    more = end_one_that_is_stuck() || more;
  }
  if (!fault_ && plan_.marks)
    for (int s = 0; s < Stages; ++s)
      if (const bool wanted = hands_on(s); wanted != way_[s] && (wanted || BREAK != 31)) way_[s] = wanted, orders_.push_back(GiveWay{s, wanted});
  if (!fault_) orders_.insert(orders_.end(), said_.begin(), said_.end());  // words last: a start does not wait for them
  said_.clear();
}

// ---- seats and marks

// First come, first served. But who goes on with a chat whose seat is still on its way back waits for that one.
bool Desk::ask_for_seats() {
  if (closing_) return false;
  int32_t held = 0;
  for (const Talk& t : turns_) held += !std::holds_alternative<Waiting>(t.is);
  for (Talk& t : turns_) {
    if (!std::holds_alternative<Waiting>(t.is)) continue;
    if (held++ >= plan_.at_once) return false;
    const std::vector<Token>& text = t.ask.text;
    const int32_t count = int32_t(text.size());
    const auto goes_on = [&](const Seat& s) {
      const auto* l = std::get_if<Leaving>(&s.is);
      return l && kept(l->text, s.high, text.data(), count) > 0;
    };
    if (std::any_of(seats_.begin(), seats_.end(), goes_on)) continue;
    t.is = Coming{};
    orders_.push_back(Fetch{t.ask.turn, text.data(), count, std::min(count + plan_.more, plan_.longest) + most_});
    return true;
  }
  return false;
}

// For what a turn still writes: early enough that it does not have to wait.
bool Desk::ask_for_memory() {
  for (const Talk& t : turns_) {
    const auto* w = std::get_if<Writing>(&t.is);
    if (!w) continue;
    Seat& s = seats_[w->seat];
    const int32_t end = int32_t(t.ask.text.size()), most = end + t.left() + Rows;
    if (s.asked || s.narrow || s.places >= most || s.places - end > plan_.more / 8 + 2 * Rows) continue;
    s.asked = std::min(most, s.places + plan_.more);
    orders_.push_back(Widen{w->seat, s.asked});
    return true;
  }
  return false;
}

// It stands where its memory ends, and the keeper had no more.
bool Desk::stuck(const Talk& t) const {
  const auto* w = std::get_if<Writing>(&t.is);
  return w && seats_[w->seat].narrow && w->chain.sent + Rows > seats_[w->seat].places;
}
// Somebody else's end gives memory back, and then it is asked for again. If all who are at work stand still for that, the last one that came ends as at the longest chat.
bool Desk::end_one_that_is_stuck() {
  Talk* last = nullptr;
  for (const Seat& s : seats_)
    if (std::holds_alternative<Leaving>(s.is)) return false;
  for (Talk& t : turns_) {
    if (std::holds_alternative<Waiting>(t.is) || std::holds_alternative<Coming>(t.is)) continue;
    if (!stuck(t)) return false;
    last = &t;
  }
  if (!last) return false;
  said_.push_back(Say{last->ask.turn, 0, {}, End::Length, last->kept});
  leave(*last);
  return true;
}

// The keeper may write into a seat as soon as it has it back: nothing that names it may be on any card then.
bool Desk::give_back() {
  for (int32_t i = 0; i < plan_.seats; ++i) {
    Seat& s = seats_[i];
    auto* l = std::get_if<Leaving>(&s.is);
    if (!l || s.asked) continue;
    if (BREAK != 9 && std::any_of(ended_.begin(), ended_.end(), [&](uint32_t n) { return n < l->after; })) continue;
    if (std::any_of(chunks_.begin(), chunks_.end(), [&](const Reads& c) { return c.head.slot == i; })) continue;
    if (BREAK != 21 && std::any_of(marks_.begin(), marks_.end(), [&](const Mark& m) { return m.seat == i; })) continue;
    if (opens(i)) continue;
    orders_.push_back(LetGo{i, std::move(l->text), s.high});
    s.is = Empty{};
    for (Seat& other : seats_) other.narrow = false;
    return true;
  }
  return false;
}

// What stands before `at` is to be kept, as soon as what it stands behind has gone through. On the way through a prompt nothing is lost by leaving a mark out when the keeper has no place for it; the last one
// of a turn waits for a place: nothing else comes into its seat meanwhile.
void Desk::mark(Talk& t, int32_t seat, int32_t at, bool stays, Behind behind, bool last) {
  if (!plan_.marks || closing_ || at <= t.marked || (!last && !free_marks_)) return;
  marks_.push_back({++mark_, seat, at, stays, false, behind, {}, {}});
  t.marked = at;
  if (!last) tell_marks();
}
bool Desk::tell_marks() {
  bool any = false;
  for (Mark& m : marks_) {
    if (m.told || !free_marks_) continue;
    const auto* l = std::get_if<Leaving>(&seats_[m.seat].is);
    const Talk* t = l ? nullptr : find(std::get<Held>(seats_[m.seat].is).turn);
    orders_.push_back(Save{m.number, m.seat, (l ? l->text : t->ask.text).data(), m.at, m.stays});
    m.told = any = true, --free_marks_;
  }
  return any;
}
// The mark that goes next on a stage. It goes before anything else as soon as what it stands behind is launched here: then the rows before it are written, and none behind it has taken their
// places.
Desk::Mark* Desk::next_mark(int s) {
  if (BREAK == 18 && s == 0 && (writes() || can_begin())) return nullptr;
  for (Mark& m : marks_) {
    if (!m.told || m.launched[s] || (launched_[s] < m.behind.round && BREAK != 37)) continue;
    const auto c = std::find_if(chunks_.begin(), chunks_.end(), [&](const Reads& x) { return x.number == m.behind.chunk; });
    if (c != chunks_.end() && BREAK != 19) {
      const auto& pieces = plan_.pieces[c->size];
      bool all = true;
      for (size_t i = 0; i < pieces.size(); ++i) all = all && (pieces[i].stage != s || pieces[i].queue || c->launched[i] || (pieces[i].last_only && !c->last));
      if (!all) continue;
    }
    return &m;
  }
  return nullptr;
}
// A chunk's last layers run on this stage, or have run, and not all that it hands on has left. A mark is copied from behind the same layers on, and what it copies would go ahead of the state that the
// next board waits for. Not sooner than that: small chunks lie in the line one behind the other, and the way would never be free between them.
bool Desk::hands_on(int s) const {
  return std::any_of(chunks_.begin(), chunks_.end(), [&](const Reads& c) {
    const Pieces &work = works_[c.size][s], &copies = copies_[c.size][s];
    return (c.launched & work) == work && (work & ~c.ended).count() <= (BREAK != 30) && (c.ended & copies) != copies;
  });
}
bool Desk::launch_mark(Time now, int s) {
  Mark* const m = next_mark(s);
  return m && (m->launched.set(s), launch(now, s, 0, AMark, m->number, uint32_t(m->number)));
}

// Stage C lets a round pass whose chain is not the one it knows. So it hears of a chain that begins with a prompt's tokens before the first round of it is launched there.
bool Desk::launch_opening(Time now) {
  if (openings_.empty() || (BREAK == 35 && launched_[Stages - 1] < started_)) return false;
  const Open o = openings_.front();
  openings_.pop_front();
  orders_.push_back(o);
  return launch(now, Stages - 1, 0, AnOpening, o.seat, 0);
}
bool Desk::opens(int32_t seat) const {
  const auto& line = line_[Stages - 1][0];
  return std::any_of(openings_.begin(), openings_.end(), [&](const Open& o) { return o.seat == seat; }) ||
         std::any_of(line.begin(), line.end(), [&](const Item& i) { return i.size == AnOpening && i.piece == seat; });
}

// The graph that waits at the head of stage A's line gets its start as late as possible, that is now: whatever a verdict has said until this moment counts.
bool Desk::start_next(Time now) {
  const auto& line = line_[0][0];
  if (line.empty() || line.front().size != ARound || line.front().of != started_ + 1) return false;
  if (started_ + 1 > ended_[1] + Places && BREAK != 6) return false;
  const Choice c = choose(now);
  if (!c.rows && writes() && !closing_ && !wants_piece() && !next_mark(0)) return false;
  start(now, c.rows ? who_[c.writer] : nullptr, c.rows);
  return true;
}

// Whoever reads and whoever writes take turns on a stage: a piece of a chunk goes next once every turn that writes has had a round since the last piece. Rounds alone going first starves the reading: on the
// slowest stage the next round is always there (MEASURED on twelve cards: beside two chats that wrote, 2,280 tokens had their first word after 3.5 s; alone after half a second). A prompt's very last piece, its
// first word, is short and waits for nobody. No piece at all goes before or between the rounds of a short prompt: whoever has least left to read goes first; but not for ever (`telling`).
bool Desk::reads_next(int s, bool last_only) const {
  const auto writers = std::count_if(turns_.begin(), turns_.end(), [](const Talk& t) { return t.sends(); });
  return writers && (last_only || passed_[s] >= writers || BREAK == 33) && BREAK != 32;
}

bool Desk::launch_first(Time now) {
  const auto& line = line_[0][0];
  if (line.size() >= InLine || launched_[0] > started_) return false;  // nothing goes behind a graph that waits for the host
  if (launch_mark(now, 0)) return true;
  const bool piece = wants_piece(), its_turn = piece && reads_next(0, false);
  if (!its_turn && choose(now).rows) return launch(now, 0, 0, ARound, -1, launched_[0] + 1);
  if (piece) {
    if (!its_turn && !line.empty() && writes()) return false;  // whoever writes waits for one piece at most
    Next p = next_piece(0, 0);
    if (!p.chunk) {
      begin_chunk();
      p = next_piece(0, 0);
    }
    return launch(now, 0, 0, p.chunk->size, p.piece, p.chunk->number);
  }
  return writes() && !closing_ && launch(now, 0, 0, ARound, -1, launched_[0] + 1);  // ahead of its start
}

bool Desk::launch_later(Time now, int s) {
  const auto& line = line_[s][0];
  if (line.size() >= InLine) return false;
  if (s == Stages - 1 && launch_opening(now)) return true;
  if (launch_mark(now, s)) return true;
  const uint32_t r = launched_[s] + 1;
  // B's graph may wait while A works on the same round, C's while B does; never longer. And the place it hands its state to must be free.
  const bool round = (s == 1 ? r <= started_ : r <= ended_[s - 1] || runs(s - 1, r)) && (s == Stages - 1 || r <= ended_[s + 1] + Places || BREAK == 6);
  Next p = next_piece(s, 0);
  if (p.chunk && telling(s) && !plan_.pieces[p.chunk->size][p.piece].last_only) p = {};
  const bool its_turn = p.chunk && reads_next(s, plan_.pieces[p.chunk->size][p.piece].last_only);
  if (round && !its_turn && (!p.chunk || ended_[s - 1] >= r)) return launch(now, s, 0, ARound, -1, r);
  if (!p.chunk || (!its_turn && !line.empty() && (writes() || launched_[s] < started_))) return false;
  return launch(now, s, 0, p.chunk->size, p.piece, p.chunk->number);
}

bool Desk::launch_copies(Time now, int s, int q) {
  if (line_[s][q].size() >= InLine) return false;
  const Next p = next_piece(s, q);
  return p.chunk && launch(now, s, q, p.chunk->size, p.piece, p.chunk->number);
}

bool Desk::launch(Time now, int stage, int queue, int32_t size, int32_t piece, uint32_t of) {
  auto& line = line_[stage][queue];
  if (size == ARound) {
    launched_[stage] = of;
    const Round& r = flight_[of % Flights].round;  // on stage A a round counts when it starts
    if (stage && r.live && uint32_t(r.chain) == seats_[r.slot].alive) ++passed_[stage];
  } else if (size >= 0) {
    std::find_if(chunks_.begin(), chunks_.end(), [&](const Reads& c) { return c.number == of; })->launched.set(piece);
    if (!queue) passed_[stage] = 0;
  }
  const uint32_t number = ++launches_[stage][queue];
  line.push_back({number, size, piece, of, now});
  orders_.push_back(Go{stage, queue, size, piece, number});
  return true;
}

// ---- writing

Choice Desk::choose(Time now) {
  writers_.clear(), who_.clear();
  for (Talk& t : turns_)
    if (const auto* w = std::get_if<Writing>(&t.is)) writers_.push_back(writer(now, t, w->chain)), who_.push_back(&t);
    else if (const auto* g = std::get_if<Telling>(&t.is)) writers_.push_back(teller(t, *g)), who_.push_back(&t);
  return next_rows(writers_.data(), int32_t(writers_.size()), plan_.table);
}

// Which rows of this turn could go now: from the first place that was not sent, as far as tokens are known, never behind a stop token, never more than it still needs, never
// more than eight that wait for a verdict, and never across a multiple of eight places of the chain (in such lots the rows that stood enter the drafter's memory).
Writer Desk::writer(Time now, const Talk& t, const Chain& c) const {
  Writer w;
  if (c.closed || (BREAK == 16 && c.block_due)) return w;
  if (c.sent + Rows > seats_[std::get<Writing>(t.is).seat].places && BREAK != 20) return w;  // a round names eight places, however many rows it has
  const int32_t end = int32_t(t.ask.text.size()), judged = end - 1;  // the rows below `judged` have had their verdict
  const int32_t lot = BREAK == 15 ? INT32_MAX : c.sent + Rows - (c.sent - c.start) % Rows;
  const int32_t most = std::min({judged + t.left(), judged + (BREAK == 13 ? 2 * Rows : Rows), lot});
  w.certain = c.sent == judged, w.due = c.block_due, w.since = c.since;
  float reach = 1;
  for (int32_t place = end; place < c.sent; ++place) reach *= c.guess[place - end].sure;
  for (int32_t place = c.sent; place < most && w.rows < Rows; ++place) {
    if (place >= end) {
      if (size_t(place - end) >= c.guess.size()) break;
      const Guess& g = c.guess[place - end];
      if (among(t.ask.stop, g.token) && BREAK != 5) break;  // if it stands the turn is over, and the row before it finds that out
      reach *= g.sure;
    }
    w.reach[w.rows++] = reach;
  }
  if (w.certain || !w.rows || !(pace().near > 0)) return w;
  // The next verdict is that on the first round of this chain that has none. The chain outlives it if every guess stands that the round holds or is asked about.
  for (uint32_t step = judged_ + 1; step <= started_; ++step) {
    const Flight& f = flight_[step % Flights];
    if (f.turn != t.ask.turn || !f.round.live || uint32_t(f.round.chain) != c.number) continue;
    w.verdict_ms = until_verdict(now, step);
    for (int32_t place = end; place <= std::min(f.round.pos + f.round.live, c.sent - 1); ++place) w.stands *= c.guess[place - end].sure;
    break;
  }
  return w;
}

// The next tokens of a short prompt: a full round of them or its last ones, never across a multiple of eight places of their chain either, and never further ahead of the verdicts than a next turn in this seat could
// bear if this one were cancelled now (seats.h, `kept`: it goes on behind the last lot that is in the drafter's memory).
Writer Desk::teller(const Talk& t, const Telling& w) const {
  Writer out;
  const int32_t to = std::min({int32_t(t.ask.text.size()), w.sent + Rows - (w.sent - w.start) % Rows, w.sent + plan_.brief_rows});
  if (to <= w.judged - (w.judged - w.start) % Rows + Back || BREAK == 36) out.rows = to - w.sent;
  out.certain = out.given = true, out.since = w.since;
  return out;
}

// How long it takes, by the table, until the verdict on round `step`: the rounds under way pass the stages one behind the other. 0: it is late.
float Desk::until_verdict(Time now, uint32_t step) const {
  Time free[Stages]{}, at = 0;  // when the round before left each stage
  for (uint32_t s = judged_ + 1; s <= step; ++s) {
    const Flight& f = flight_[s % Flights];
    const Round& r = f.round;
    const int32_t rows = r.live && uint32_t(r.chain) == seats_[r.slot].alive ? r.live : 0;
    at = f.since;
    for (int stage = 0; stage < Stages; ++stage) at = free[stage] = f.left[stage] ? f.left[stage] : std::max(now, std::max(at, free[stage]) + Time(plan_.table.round_ms[stage][rows] * 1e6f));
  }
  return float(at - now) * 1e-6f;
}

void Desk::start(Time now, Talk* t, int32_t rows) {
  Start s{{}, t ? t->ask.turn : Turn{}, {}, false};
  Round& r = s.round;
  Awaited owes;
  r.step = ++started_, r.after = EndsHere;
  if (auto* g = t ? std::get_if<Telling>(&t->is) : nullptr) tells_on(*t, *g, rows, s);
  else if (t) {
    Writing& w = std::get<Writing>(t->is);
    Chain& c = w.chain;
    const std::vector<Token>& text = t->ask.text;
    const int32_t end = int32_t(text.size()), next = c.sent + rows;
    r.slot = w.seat, r.pos = c.sent, r.live = rows, r.chain = int32_t(c.number), r.first = c.sent - c.start;
    for (int32_t i = 0; i < rows; ++i) {
      const int32_t place = c.sent + i;
      r.token[i] = place < end ? text[place] : c.guess[place - end].token;
      if (i) s.sure[i - 1] = c.guess[place - end].sure, r.hosted |= c.guess[place - end].host << (i - 1);
    }
    const size_t g = next - end;
    const bool known = g < c.guess.size(), cut = known && c.guess[g].sure < pace().cut;
    c.own = false, c.named = next;
    if (!c.block_due && !cut && int32_t(c.guess.size() - g) < pace().low && c.sources.only_the_drafters(c.guess, end)) {
      c.block_due = true, owes = c.due();
      orders_.push_back(Asks{w.seat, {c.number, c.sources.last()}, s.turn});
    }
    if (known) s.sure[rows - 1] = c.guess[g].sure;
    if (known && !cut) r.after = c.guess[g].token, c.named = next + 1, r.hosted |= c.guess[g].host << (rows - 1);
    // A further block begins at one of the rows that have no verdict yet, at most eight, so it reaches the place behind them.
    if (!known && c.block_due && (c.sources.further() ? BREAK != 44 : next - c.start <= Guesses)) r.after = YourOwn, c.own = true;
    c.closed = r.after == EndsHere;
    if (BREAK != 2 || r.step % 7) c.sent = next;
    seats_[w.seat].high = std::max(seats_[w.seat].high, next);
  }
  flight_[r.step % Flights] = {r, s.turn, s.given, now, owes, {}};
  passed_[0] += rows > 0;
  orders_.push_back(s);
}

// So many tokens of a prompt. The model's word counts behind its last one only; there the chain ends, and a mark is made.
void Desk::tells_on(Talk& t, Telling& w, int32_t rows, Start& s) {
  const std::vector<Token>& text = t.ask.text;
  const int32_t next = w.sent + rows;
  const bool last = next == int32_t(text.size());
  Round& r = s.round;
  r.slot = w.seat, r.pos = w.sent, r.live = rows, r.chain = int32_t(seats_[w.seat].alive), r.first = w.sent - w.start;
  std::copy(&text[w.sent], &text[w.sent] + rows, r.token);
  if (!last) r.after = text[next];
  r.hosted = ((1 << (rows - last)) - 1) << GivenFrom;
  if (BREAK == 34 && r.first) r.hosted &= ~(1 << GivenFrom);
  s.given = true, w.sent = next, w.round = r.step;
  seats_[w.seat].high = std::max(seats_[w.seat].high, next);
  if (last) mark(t, w.seat, next, false, {0, r.step}, false);
}

const Pace& Desk::pace() const {
  int n = 0;
  for (const Talk& t : turns_) n += t.sends();
  return plan_.table.pace[std::clamp(n, 1, Paces) - 1];
}

// A chain begins with a certain token, and nothing of an older one will ever stand. Stage C knows that before the host does; stage B may have rounds of older ones in its line, and hears it from here.
void Desk::lives(int32_t seat, uint32_t chain) {
  seats_[seat].alive = chain;
  if (BREAK != 25) orders_.push_back(Lives{seat, chain + (BREAK == 24)});
}

// n right tokens behind the text. over: the chain has ended with the last of them. False: the turn is over and gone.
bool Desk::take(Talk& t, const Token* token, int32_t n, bool over) {
  Say say{t.ask.turn, 0, {}, End::None, t.kept};
  Sources& sources = std::get<Writing>(t.is).chain.sources;
  for (int32_t i = 0; i < n; ++i) {
    if (say.end != End::None) return fail("a verdict about rows behind the end of a turn", 2, judged_), false;
    sources.judge(t.ask.text, token[i], t.ask.writes, plan_.sure_from, tally_);
    t.ask.text.push_back(token[i]);
    t.ask.writes = behind(t.ask.writes, token[i], plan_.openers);
    say.token[say.count++] = token[i], ++t.answer;
    if (among(t.ask.stop, token[i])) say.end = End::Stop;
    else if (t.answer >= t.ask.longest + (BREAK == 10)) say.end = End::Length;
  }
  if (say.count) said_.push_back(say);
  if (say.end == End::None) return true;
  leave(t, over);
  return false;
}

// A chunk takes a board eight times as long as a round of four rows, however few it has. So the few new tokens of a short prompt go in rounds. Not at place 0: there the memory of the convolutions is to be cleared,
// and only a chunk does that; and not if something on the way is to be kept.
bool Desk::is_brief(const Talk& t, int32_t at) const { return at && int32_t(t.ask.text.size()) - at <= plan_.brief && t.ask.marks.empty(); }
void Desk::begin_to_tell(Time now, Talk& t, int32_t seat, int32_t at) {
  lives(seat, seats_[seat].alive + 1);  // nothing of the turn before is under way
  openings_.push_back({seat, seats_[seat].alive, t.ask.how});
  t.is = Telling{seat, at, at, at, now};
}

// The whole prompt has been read, and this is the answer's first token.
void Desk::begin_to_write(Time now, Talk& t, int32_t seat, Token first) {
  t.is = Writing{seat, {}};
  if (take(t, &first, 1, true)) begin_chain(now, t, seats_[seat].alive);
}

void Desk::begin_chain(Time now, Talk& t, uint32_t number) {
  Chain& c = std::get<Writing>(t.is).chain;
  c.guess.clear();
  c.number = number, c.start = c.sent = c.named = int32_t(t.ask.text.size()) - 1, c.since = now, c.closed = c.own = false, c.block_due = true;
  t.ask.copied.add(t.ask.text);
  const Copied::Found f = t.ask.copied.find(t.ask.text);
  c.sources.begin(c.start, f);
  guess_on(t, c);
}

// By all that is known now. What was sent or named stands.
void Desk::guess_on(const Talk& t, Chain& c) const {
  const int32_t end = int32_t(t.ask.text.size()), open = std::max(end, BREAK == 8 ? c.sent : c.named);
  c.sources.join(t.ask.text, Belief(plan_.table.trust, tally_, t.ask.writes), plan_.sure_from, open - end, 2 * Rows, c.own && c.named >= end, c.guess);
}

// ---- reading

bool Desk::can_begin() const {
  if (chunks_.size() + 1 >= ChunkRing || closing_) return false;
  for (const Talk& t : turns_)
    if (const auto* r = std::get_if<Reading>(&t.is); r && r->next < int32_t(t.ask.text.size())) return true;
  return false;
}

// Has stage A a piece to run now, or a chunk to begin?
bool Desk::wants_piece() {
  if (telling(0)) return false;
  if (next_piece(0, 0).chunk) return true;
  for (const Reads& c : chunks_)
    for (size_t i = 0; i < plan_.pieces[c.size].size(); ++i) {
      const Piece& p = plan_.pieces[c.size][i];
      if (p.stage == 0 && p.queue == 0 && !c.launched[i] && (!p.last_only || c.last)) return false;  // that one goes first, and waits for something
    }
  return can_begin() && may_start(plan_.pieces[shortest().size][0], chunk_ + 1);
}

// Has everything ended that this piece of that chunk waits for? A chunk that is no longer in the list has ended altogether.
bool Desk::may_start(const Piece& p, uint32_t chunk) const {
  for (const Need& n : p.need)
    for (const Reads& c : chunks_)
      if (n.name >= 0 && c.number + uint32_t(n.back) == chunk && !(c.names >> n.name & 1) && BREAK != 14) return false;
  return true;
}

// So far a text is cut into chunks now: to the next place where a mark is wanted, or to its end.
int32_t Desk::leg(const Talk& t, const Reading& r) const {
  const auto m = std::upper_bound(t.ask.marks.begin(), t.ask.marks.end(), r.next);
  return m == t.ask.marks.end() ? int32_t(t.ask.text.size()) : *m;
}

// The next chunk belongs to the turn that has least left to read: a short question is not held up by a long one.
Desk::Short Desk::shortest() {
  Short best;
  for (Talk& t : turns_)
    if (const auto* r = std::get_if<Reading>(&t.is))
      if (const int32_t left = int32_t(t.ask.text.size()) - r->next; left > 0 && (!best.talk || left < best.left)) best = {&t, left, 0};
  if (best.talk) {
    Reading& r = std::get<Reading>(best.talk->is);
    const int32_t left = leg(*best.talk, r) - r.next;
    if (!r.chunks) {
      const bool alone = std::none_of(turns_.begin(), turns_.end(), [&](const Talk& t) { return &t != best.talk && !t.sends(); });
      r.chunks = cut(left, r.next, most_, alone, plan_.table);
    }
    best.rows = (left + r.chunks - 1) / r.chunks, best.size = fits(best.rows, plan_.rows);
  }
  return best;
}

void Desk::begin_chunk() {
  const Short s = shortest();
  Reading& r = std::get<Reading>(s.talk->is);
  const std::vector<Token>& text = s.talk->ask.text;
  Seat& seat = seats_[r.seat];
  Round h{};
  h.step = ++chunk_, h.slot = r.seat, h.pos = r.next, h.live = s.rows;
  const bool last = h.live == s.left;
  h.chain = int32_t(seat.alive) + 1;  // nothing of the turn before is under way
  h.after = last ? EndsHere : text[h.pos + h.live];
  orders_.push_back(Feed{h, s.talk->ask.how, &text[h.pos], s.talk->ask.turn});
  r.next += h.live, --r.chunks;
  seat.high = std::max(seat.high, r.next);
  chunks_.push_back({h.step, h, s.size, last, false, s.talk->ask.turn, {}, {}});
  const bool named = std::binary_search(s.talk->ask.marks.begin(), s.talk->ask.marks.end(), r.next);
  if (last || named || r.next / plan_.grid > h.pos / plan_.grid) mark(*s.talk, r.seat, r.next, named, {h.step, 0}, false);
}

Desk::Next Desk::next_piece(int stage, int queue) {
  for (Reads& c : chunks_) {
    const auto& pieces = plan_.pieces[c.size];
    for (int32_t i = 0; i < int32_t(pieces.size()); ++i) {
      const Piece& p = pieces[i];
      if (p.stage != stage || p.queue != queue || c.launched[i] || (p.last_only && !c.last)) continue;
      if (!may_start(p, c.number)) return {};
      return {&c, i};
    }
  }
  return {};
}

bool Desk::Reads::done(const std::vector<Piece>& pieces) const {
  for (size_t i = 0; i < pieces.size(); ++i)
    if (!ended[i] && (last || !pieces[i].last_only)) return false;
  return true;
}

// ---- small things

// The turn is over. over: its chain too, by the last verdict.
void Desk::leave(Talk& t, bool over) {
  if (auto* c = std::get_if<Coming>(&t.is)) return void(c->gone = true);
  if (const auto* r = std::get_if<Reading>(&t.is)) {  // chunks that have begun are finished
    const auto c = std::find_if(chunks_.rbegin(), chunks_.rend(), [&](const Reads& x) { return x.turn == t.ask.turn; });
    rest(r->seat, t, r->next, c == chunks_.rend() ? 0 : c->number);
  } else if (const auto* w = std::get_if<Writing>(&t.is)) {
    // The rows below `judged` stand on all three stages. Into the drafter's memory they go in whole lots of eight places of their chain, and what is left of it when the chain ends.
    const int32_t judged = int32_t(t.ask.text.size()) - 1;
    rest(w->seat, t, over || BREAK == 22 ? judged : judged - (judged - w->chain.start) % Rows, 0);
  } else if (const auto* g = std::get_if<Telling>(&t.is)) {
    rest(g->seat, t, BREAK == 38 ? g->judged : g->judged - (g->judged - g->start) % Rows, 0);
  }
  turns_.remove_if([&](const Talk& x) { return &x == &t; });
}
void Desk::rest(int32_t seat, Talk& t, int32_t fed, uint32_t chunk) {
  mark(t, seat, fed, false, {chunk, 0}, true);
  t.ask.text.resize(fed);
  seats_[seat].is = Leaving{started_, std::move(t.ask.text)};
}

Desk::Talk* Desk::find(Turn turn) {
  for (Talk& t : turns_)
    if (t.ask.turn == turn) return &t;
  return nullptr;
}

bool Desk::writes() const {
  return std::any_of(turns_.begin(), turns_.end(), [](const Talk& t) { return t.sends(); });
}

// Has a short prompt rounds that this stage has not been given yet? One prompt has them all before the next piece of a chunk. Where such prompts come one behind the other, a piece has its turn after as many rounds as
// the longest of them takes, and one of each turn: without that, eight chats with short questions kept a reader waiting for 17 s (MEASURED on played stages).
bool Desk::telling(int stage) const {
  if (!plan_.brief || BREAK == 39) return false;
  int32_t most = plan_.brief / plan_.brief_rows;
  bool any = false;
  for (const Talk& t : turns_) {
    most += t.sends();
    const auto* w = std::get_if<Telling>(&t.is);
    any = any || (w && (w->sent < int32_t(t.ask.text.size()) || launched_[stage] < w->round));
  }
  return any && (passed_[stage] < most || BREAK == 46);
}

bool Desk::runs(int stage, uint32_t round) const {
  const auto& line = line_[stage][0];
  return !line.empty() && line.front().size == ARound && line.front().of == round && ended_[stage - 1] >= round;
}

bool Desk::busy() const {
  for (const auto& stage : line_)
    for (const auto& line : stage)
      if (!line.empty()) return true;
  if (std::any_of(seats_.begin(), seats_.end(), [](const Seat& s) { return std::holds_alternative<Leaving>(s.is); })) return true;
  return launched_[Stages - 1] < started_ || !chunks_.empty() || !marks_.empty() || !openings_.empty();
}

uint32_t Desk::next_answer() const {
  for (const Reads& c : chunks_)
    if (c.last && !c.answered) return c.number;
  return 0;
}

Awaited Desk::waits_for_block(int seat) const {
  const auto* held = std::get_if<Held>(&seats_[seat].is);
  if (!held) return {};
  for (const Talk& t : turns_)
    if (t.ask.turn == held->turn)
      if (const auto* w = std::get_if<Writing>(&t.is); w && w->chain.block_due) return w->chain.due();
  return {};
}

std::array<int, 3> Desk::count() const {
  std::array<int, 3> n{};
  for (const Talk& t : turns_) ++n[std::holds_alternative<Writing>(t.is) ? 2 : t.sends() || std::holds_alternative<Reading>(t.is) ? 1 : 0];
  return n;
}

// Nothing is launched any more. A graph that waits for the host is let go with an empty start, so that its cards are free at once.
void Desk::fail(std::string what, int stage, uint32_t step) {
  if (fault_) return;
  if (stage >= 0) what += " (stage " + std::string(1, char('A' + stage)) + (step ? ", round " + std::to_string(step) : "") + ")";
  fault_ = Fault{std::move(what), stage, step};
  orders_.erase(std::remove_if(orders_.begin(), orders_.end(), [](const Order& o) { return !std::holds_alternative<Start>(o); }), orders_.end());
  said_.clear();
  if (launched_[0] > started_) start(0, nullptr, 0);
}
}  // namespace ink::run
