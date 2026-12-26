// SPDX-License-Identifier: Apache-2.0
// The books of the store without a card: kept.h and ground.h against a plain model of what they stand for, choice.h against cases worked out by hand.
//   books SEED TURNS
// Host memory is played by one number a position: the hash of the text up to and with it, which is what keys and values hang on. A turn is given a prompt; what the books
// say can be brought back must be, number for number, what reading the prompt would have made. The truth is a list of texts and a hash, nothing of the store's own.
#include <cstdio>
#include <cstdlib>
#include <map>
#include <random>
#include <set>
#include <string>

#include "../choice.h"
#include "../ground.h"
#include "../lines.h"

using namespace ink::store;

static void fail(const std::string& what) {
  std::printf("FAIL %s\n", what.c_str());
  std::exit(1);
}
static void need(bool right, const std::string& what) {
  if (!right) fail(what);
}

using Hash = uint64_t;
static Hash mix(Hash h, uint64_t x) {
  h ^= x + 0x9E3779B97F4A7C15ull + (h << 6) + (h >> 2);
  h ^= h >> 31;
  return h * 0xBF58476D1CE4E5B9ull;
}
static std::vector<Hash> hashes(const std::vector<Token>& text) {
  std::vector<Hash> out;
  Hash h = 1;
  for (Token t : text) out.push_back(h = mix(h, uint64_t(uint32_t(t)) + 7));
  return out;
}

struct Seat {
  bool held = false;
  int32_t chat = 0;
  size_t prompt = 0;
  std::vector<Token> text;   // what stands in it for certain
  std::vector<Hash> memory;  // a number a position, guesses that fell included
};

int main(int argc, char** argv) {
  const uint64_t seed = argc > 1 ? std::strtoull(argv[1], nullptr, 10) : 1;
  const int turns = argc > 2 ? std::atoi(argv[2]) : 2000;
  std::mt19937_64 rng(seed);
  auto pick = [&](int n) { return int(rng() % uint64_t(n)); };  // 0 .. n - 1

  const std::vector<int32_t> units = {260, 200, 210};  // a chat of 60 pages and a few marks fill a good part of it
  const Need page = {1, 1, 1}, mark = {8, 5, 5};
  Kept kept(units, page, mark);
  Worth worth;
  // Host memory: what each unit holds.
  struct Unit { std::vector<Hash> page = std::vector<Hash>(PageTokens, 0); Hash mark = 0; };
  std::vector<std::vector<Unit>> ram;
  for (int32_t n : units) ram.emplace_back(n);
  struct Told { std::vector<Token> text; size_t prompt; };
  std::vector<Told> told;                          // every text that was ever there, and how much of it was the prompt
  std::map<int32_t, std::vector<Token>> mine;      // the test's own record: chat -> its text
  std::vector<Seat> seats(4);
  double now = 0;
  long brought = 0, forks = 0, onward = 0, refused = 0, tokens_saved = 0, tokens_read = 0, gone = 0;

  auto audit = [&] {  // every unit is in one frame or on the shelf, and nowhere twice; a chat at work is there
    for (int s = 0; s < 3; ++s) {
      std::set<const Frame*> frames;
      for (const auto& [id, chat] : kept.chats()) {
        for (const Held& p : chat->pages) frames.insert(p.get());
        for (const Mark& m : chat->marks) frames.insert(m.frame.get());
      }
      std::set<int32_t> seen;
      for (const Frame* f : frames)
        for (int i = 0; i < f->count(s); ++i) need(seen.insert(f->units(s)[i]).second, "a unit of host memory is used twice");
      need(seen.size() + kept.shelf().left(s) == size_t(units[s]), "units of host memory are lost");
    }
    for (const Seat& s : seats)
      if (s.held) need(kept.chat(s.chat) && kept.chat(s.chat)->seat == int(&s - seats.data()), "the chat of a turn at work is gone");
    for (const auto& [id, chat] : kept.chats()) {
      need(mine.count(id) && mine[id] == chat->tokens, "a kept text is not the text that was given");
      for (size_t i = 1; i < chat->marks.size(); ++i) need(chat->marks[i - 1].at < chat->marks[i].at, "marks out of order");
      if (!chat->marks.empty()) need(chat->marks.back().at <= int32_t(chat->tokens.size()) && chat->marks[0].at > 0, "a mark outside its text");
      need(chat->pages.size() * PageTokens >= chat->tokens.size(), "a text without its pages");
    }
  };

  // Saves what stands before `at` in the seat, as the store does: only what the books say is new.
  auto keep = [&](Seat& s, int32_t at, bool shared) {
    std::map<int32_t, size_t> before;  // chats, and how many marks
    for (const auto& [id, chat] : kept.chats()) before[id] = chat->marks.size();
    const std::optional<int32_t> from = kept.grow(s.chat, s.text.data(), at, shared, now, worth);
    for (const auto& [id, marks] : before) {
      if (!kept.chat(id)) mine.erase(id), ++gone;
      else need(kept.chat(id)->seat < 0 || kept.chat(id)->marks.size() >= marks, "a chat at work has lost a mark");
    }
    if (!from) {
      ++refused;
      return;
    }
    const Chat& c = *kept.chat(s.chat);
    mine[s.chat].assign(s.text.begin(), s.text.begin() + at);
    for (int st = 0; st < 3; ++st) {
      for (int32_t p = *from; p < at; ++p) ram[st][c.pages[p / PageTokens]->units(st)[0]].page[p % PageTokens] = s.memory[p];
      for (int i = 0; i < mark[st]; ++i) ram[st][c.marks.back().frame->units(st)[i]].mark = s.memory[at - 1];
    }
    const std::vector<Mark> all = c.marks;
    kept.thin(s.chat);
    // The last three marks stay, and those another prompt parted at; where one was thinned out, the gap is at most half of what lies behind its beginning.
    std::set<int32_t> left{0};
    for (const Mark& m : c.marks) left.insert(m.at);
    for (size_t i = 0; i < all.size(); ++i) {
      if (left.count(all[i].at)) continue;
      const int32_t a = *std::prev(left.upper_bound(all[i].at)), b = *left.upper_bound(all[i].at);
      need(i + 3 < all.size() && !all[i].shared, "a mark was thinned out that has to stay");
      need(2 * (b - a) <= at - a, "between " + std::to_string(a) + " and " + std::to_string(b) + " of " + std::to_string(at) + " a mark is missing");
    }
  };

  for (int turn = 0; turn < turns; ++turn) {
    now += pick(300);
    std::vector<int> open;
    for (int i = 0; i < int(seats.size()); ++i)
      if (!seats[i].held) open.push_back(i);
    if (open.empty() || (open.size() < seats.size() && pick(3) == 0)) {  // a turn ends
      int i = pick(int(seats.size()));
      while (!seats[i].held) i = pick(int(seats.size()));
      Seat& s = seats[i];
      if (pick(12)) keep(s, int32_t(s.text.size()), false);
      told.push_back({s.text, s.prompt});
      const bool nothing = kept.chat(s.chat)->marks.empty();
      kept.close(s.chat, now);
      if (nothing) mine.erase(s.chat);
      s.held = false;
      audit();
      continue;
    }
    // A prompt: a new text, or an old one that goes on, from its end or from some place in the middle.
    std::vector<Token> prompt;
    if (!told.empty() && pick(6)) {
      const auto& [t, asked] = told[told.size() - 1 - size_t(pick(int(std::min<size_t>(told.size(), 12))))];
      const int way = pick(5);  // it goes on; it parts anywhere; near its end; at the end of its prompt, as when a client leaves the thinking out
      const size_t cut = way < 2 ? t.size() : way == 2 ? size_t(pick(int(t.size()))) : way == 3 ? t.size() - size_t(pick(int(std::min<size_t>(t.size(), 60)))) : asked;
      prompt.assign(t.begin(), t.begin() + cut);
    }
    for (int n = 1 + pick(pick(3) ? 3000 : 20000); n; --n) prompt.push_back(pick(4));
    if (prompt.size() > 60000) prompt.resize(60000);

    const Found f = kept.find(prompt.data(), int32_t(prompt.size()));
    int32_t best = 0, common = 0;  // the same by hand
    for (const auto& [id, text] : mine) {
      need(kept.chat(id), "the test's record has a chat the books do not have");
      size_t same = 0;
      while (same < prompt.size() && same < text.size() && prompt[same] == text[same]) ++same;
      common = std::max(common, int32_t(same));
      for (const Mark& m : kept.chat(id)->marks)
        if (size_t(m.at) <= same && size_t(m.at) < prompt.size()) best = std::max(best, m.at);
    }
    need(f.at == best && f.common == common, "find says " + std::to_string(f.at) + " and " + std::to_string(f.common) + ", by hand " + std::to_string(best) + " and " + std::to_string(common));
    need((f.chat >= 0) == (f.at > 0), "a chat without a place, or a place without a chat");

    const int seat = open[size_t(pick(int(open.size())))];
    Seat& s = seats[seat];
    const std::vector<Hash> right = hashes(prompt);
    s.memory.assign(prompt.size(), 0);
    if (f.chat >= 0) {  // bring: every page before `at` and the mark, out of host memory
      const Chat& c = *kept.chat(f.chat);
      const auto m = std::find_if(c.marks.begin(), c.marks.end(), [&](const Mark& x) { return x.at == f.at; });
      need(m != c.marks.end(), "no mark at the place that was found");
      for (int st = 0; st < 3; ++st) {
        for (int32_t p = 0; p < f.at; ++p) {
          const Hash h = ram[st][c.pages[p / PageTokens]->units(st)[0]].page[p % PageTokens];
          need(h == right[p], "turn " + std::to_string(turn) + ": place " + std::to_string(p) + " of " + std::to_string(f.at) + " came back as something else (stage " + std::to_string(st) + ")");
          s.memory[p] = h;
        }
        for (int i = 0; i < mark[st]; ++i) need(ram[st][m->frame->units(st)[i]].mark == right[f.at - 1], "a mark came back as something else");
      }
      ++brought, tokens_saved += f.at;
    }
    const size_t before = kept.chats().size();
    s.chat = kept.open(f.chat, f.at, seat, now);
    if (f.chat >= 0) (kept.chats().size() > before ? forks : onward)++;
    s.held = true, s.text = prompt, s.prompt = prompt.size();
    mine[s.chat].assign(prompt.begin(), prompt.begin() + f.at);
    audit();
    tokens_read += int64_t(prompt.size()) - f.at;
    for (size_t p = size_t(f.at); p < prompt.size(); ++p) s.memory[p] = right[p];
    for (int32_t at = f.at + 4096; at < int32_t(prompt.size()); at += 4096)  // marks on the way
      if (pick(3) == 0) keep(s, at, false), audit();
    keep(s, int32_t(prompt.size()), false);
    audit();
    for (int n = pick(2500); n; --n) s.text.push_back(pick(4));  // the answer
    s.memory = hashes(s.text);
    for (int i = pick(9); i; --i) s.memory.push_back(rng());  // guesses that fell stand behind its end
  }
  need(brought > turns / 20 && forks > turns / 100 && onward > turns / 100 && gone > turns / 100, "the turns did not visit every case");

  // What goes first: of three chats of one size the one that was used longest ago; and of one long chat a mark in the middle before the whole of a chat used just now.
  {
    Kept k({40, 40, 40}, {1, 1, 1}, {4, 4, 4});  // a chat of 6 pages and one mark: 10 units, four fit
    std::vector<Token> t(6 * PageTokens);
    std::vector<int32_t> id;
    for (int i = 0; i < 4; ++i) {
      std::fill(t.begin(), t.end(), 10 + i);
      id.push_back(k.open(-1, 0, 0, 100 * i));
      need(k.grow(id[i], t.data(), int32_t(t.size()), false, 100 * i, worth) == 0, "a new chat is copied from its first place");
      k.close(id[i], 100 * i);
    }
    need(k.find(t.data(), int32_t(t.size())).at == 0, "a prompt that is a kept text to the last token must read at least one token");
    t.push_back(1);
    need(k.find(t.data(), int32_t(t.size())).at == int32_t(t.size()) - 1, "the end of a kept text is a place to go on from");
    k.close(k.open(id[0], 6 * PageTokens, 0, 1000), 1000);  // the oldest is used again
    std::fill(t.begin(), t.end(), 99);
    const int32_t fifth = k.open(-1, 0, 0, 1001);
    need(k.grow(fifth, t.data(), 6 * PageTokens, false, 1001, worth) == 0, "no room for a fifth chat although four are idle");
    need(k.chat(id[0]) && !k.chat(id[1]) && k.chat(id[2]) && k.chat(id[3]), "not the chat that was used longest ago has gone");
    // Nothing goes that a turn is at work on: 40 units are held by four chats at work, a fifth is refused and all stay as they are.
    Kept h({40, 40, 40}, {1, 1, 1}, {4, 4, 4});
    for (int i = 0; i < 4; ++i) need(h.grow(h.open(-1, 0, i, 0), t.data(), 6 * PageTokens, false, 0, worth) == 0, "room for four");
    const int32_t more = h.open(-1, 0, 4, 0);
    need(!h.grow(more, t.data(), PageTokens, false, 0, worth) && h.chats().size() == 5 && h.chat(more)->pages.empty(), "a chat was refused and something changed all the same");
    h.close(id[0] = 1, 5);  // one of them is idle now: its ten units are not enough for eleven pages, so it stays; for six pages and a mark it goes
    need(!h.grow(more, std::vector<Token>(11 * PageTokens, 5).data(), 11 * PageTokens, false, 6, worth) && h.chat(1), "a chat went although that did not make room enough");
    need(h.grow(more, t.data(), 6 * PageTokens, false, 6, worth) == 0 && !h.chat(1), "an idle chat did not make room");
  }
  // Marks: gaps grow with the distance from the end, the last three and those another prompt parted at stay.
  {
    std::vector<Mark> m;
    for (int i = 1; i <= 64; ++i) m.push_back({i * 4096, i == 5, nullptr});
    std::vector<int32_t> out = Kept::spare(m);
    std::set<int32_t> less(out.begin(), out.end());
    std::vector<int32_t> left;
    for (int i = 0; i < 64; ++i)
      if (!less.count(i)) left.push_back(m[i].at);
    need(left.size() >= 6 && left.size() <= 16, "64 marks were thinned to " + std::to_string(left.size()));
    need(left.back() == 64 * 4096 && left[left.size() - 2] == 63 * 4096 && left[left.size() - 3] == 62 * 4096, "the last three marks stay");
    need(!less.count(4), "a mark another prompt parted at stays");
    for (int32_t lost = 4096; lost <= 64 * 4096; lost += 4096) {  // whoever comes back at any place reads at most half again of what lies behind it, or 4,096 tokens
      int32_t at = 0;
      for (int32_t x : left)
        if (x <= lost) at = x;
      need(lost - at <= std::max(4096, (64 * 4096 - at) / 2), "from " + std::to_string(lost) + " one falls back to " + std::to_string(at));
    }
    for (size_t i = 0; i + 1 < out.size(); ++i) need(out[i] > out[i + 1], "spare marks are named from the last to the first");
  }
  // Memory under the seats: every row is under one seat, a held seat never loses one, and what is refused changes nothing.
  {
    Ground g(61, 5);
    std::vector<std::vector<int32_t>> under(5);
    std::vector<bool> held(5);
    for (const Ground::Move& m : g.laid()) {
      need(m.place == int32_t(under[m.seat].size()), "a seat fills from the bottom");
      under[m.seat].push_back(m.row);
    }
    for (int i = 0; i < 20000; ++i) {
      const int seat = pick(5);
      held[seat] = pick(3) != 0;
      std::vector<int32_t> free;
      for (int f : {3, 1, 4, 0, 2})
        if (!held[f]) free.push_back(f);
      const int want = pick(4) ? pick(30) : pick(70);
      size_t all = under[seat].size();
      for (int f : free) all += f == seat ? 0 : under[f].size();
      const auto moves = g.grow(seat, want, free);
      need(moves.has_value() == (all >= size_t(want)), "room was refused that is there, or promised that is not");
      if (!moves) continue;
      for (const Ground::Move& m : *moves) {
        need(m.from_seat != seat && !held[m.from_seat], "memory was taken from a seat that a turn holds");
        need(!under[m.from_seat].empty() && under[m.from_seat].back() == m.row && m.from_place == int32_t(under[m.from_seat].size()) - 1, "a row was taken that does not lie there");
        for (int f : free) need(m.from_place > 0 || f == seat || under[f].size() < 2, "a seat has lost its only row while another free one had more");
        under[m.from_seat].pop_back();
        need(m.seat == seat && m.place == int32_t(under[seat].size()), "a row was put where one lies, or above a gap");
        under[seat].push_back(m.row);
      }
      need(int(under[seat].size()) >= want && (moves->empty() || int(under[seat].size()) == want), "not as many rows as were asked for");
      std::set<int32_t> all_rows;
      for (int s = 0; s < 5; ++s) {
        need(g.under(s) == int32_t(under[s].size()), "the books count other rows than lie there");
        for (int32_t r : under[s]) need(all_rows.insert(r).second, "a row lies under two seats");
      }
      need(all_rows.size() == 61, "rows are lost");
    }
  }
  // Places and rows. In 8 bits eight places have 1,152 bytes: a piece of 4 MiB holds 3,640 such groups and a part of one, 29,120 places; two hold 7,281, 58,248 places,
  // and 58,240 of them are whole tiles of 32. A line in FP16 beside them with pieces of 8 MiB has 32,768 places. 262,144 places are 36 MiB in 8 bits, nine pieces, and 64 MiB in FP16, eight.
  {
    const LineC half{1, 256, 4 << 20}, eight{8, 1152, 4 << 20}, beside{1, 256, 8 << 20};
    need(half.from(1000) == 256000 && half.upto(1000) == 256000 && half.page() == 262144, "a line in FP16");
    need(eight.from(1003) == 125 * 1152 && eight.upto(1000) == 125 * 1152 && eight.upto(1001) == 126 * 1152 && eight.page() == 147456, "a line in 8 bits");
    const Rows f({half}, 65536), e({eight, beside}, 262144);
    need(f.under(1) == 1 && f.under(16384) == 1 && f.under(16385) == 2 && f.places(1) == 16384 && f.most() == 4, "rows in FP16");
    need(e.under(29120) == 1 && e.under(29121) == 2 && e.places(1) == 29120 && e.under(58240) == 2 && e.under(58241) == 3 && e.places(2) == 58240 && e.most() == 9, "rows in 8 bits");
    need(e.places(8) == 7281 * 32 && e.places(9) == 262144, "no more places than the longest chat has");  // 32 MiB hold 29,127 groups, 7,281 tiles and three groups
    for (int32_t p = 1; p <= 262144; p += 977) need(e.places(e.under(p)) >= p && (e.under(p) == 1 || e.places(e.under(p) - 1) < p), "as many rows as " + std::to_string(p) + " places need, and no more");
  }
  // One seat, turn behind turn, each parting from the one before at any place: whenever `stands` lets one go on there, every row that a next one looks at has to stand in the rings, by the number that
  // its text demands. A ring has 1,088 rows, a next row looks at 1,023 of them and a mark brings 1,024; of a history 32, 3 and 4.
  {
    struct Ring { int32_t rows, keep; std::vector<Hash> is; };
    std::vector<Ring> rings = {{1088, 1024, std::vector<Hash>(1088, 0)}, {32, 4, std::vector<Hash>(32, 0)}};
    const auto place = [](const Ring& r, int32_t p) { return size_t((p % r.rows + r.rows) % r.rows); };
    Rest r;
    r.rows = 1, r.places = 1 << 20;
    std::vector<Token> text;
    std::map<bool, int> ways;  // where the seat stood, or not
    int behind_a_mark = 0;
    bool was_brought = false;
    for (int turn = 0; turn < 4000; ++turn) {
      std::vector<Token> prompt(text.begin(), text.begin() + (text.empty() ? 0 : text.size() - size_t(pick(int(std::min<size_t>(text.size(), pick(4) ? 40 : 3000))))));
      for (int n = pick(3) ? 1 + pick(8) : 1 + pick(3000); n; --n) prompt.push_back(pick(4));
      if (prompt.size() > 9000) prompt.assign(prompt.end() - 3000, prompt.end());
      const std::vector<Hash> right = hashes(prompt);
      const int32_t count = int32_t(prompt.size()), here = stands(r, prompt.data(), count, 29);
      // It stands there, or it is brought in at any mark, or it is read from the first token on. What a mark does not have stays as it was.
      const int32_t at = here ? here : pick(4) ? pick(count) : 0;
      for (Ring& g : rings)
        for (int32_t i = 1; !here && at && i <= g.keep; ++i) g.is[place(g, at - i)] = at - i < 0 ? 0 : right[size_t(at - i)];
      for (const Ring& g : rings)
        for (int32_t i = 1; i < g.keep && i <= at; ++i)
          need(g.is[place(g, at - i)] == right[size_t(at - i)], "turn " + std::to_string(turn) + " goes on at " + std::to_string(at) + " where the seat stands, and row " + std::to_string(at - i) + " is not there");
      ++ways[here > 0], behind_a_mark += here && was_brought;
      was_brought = here ? was_brought : at > 0;
      begins(r, at, here > 0);
      const int32_t fell = pick(8);  // guesses behind the last token
      for (Ring& g : rings)
        for (int32_t p = at; p < count + fell; ++p) g.is[place(g, p)] = p < count ? right[size_t(p)] : rng();
      rests(r, prompt.data(), count, count + fell);
      text = prompt;
    }
    need(ways[true] > 400 && ways[false] > 400 && behind_a_mark > 200, "the turns of one seat did not visit every case");
  }
  // Which seat a turn gets. A token costs 100 us, a page 0.8 ms, a mark 2, a row 60, a mark on its way out 10.
  {
    Worth w;
    w.seconds_a_token = 1e-4;
    Kept k({99, 99, 99}, {1, 1, 1}, {4, 4, 4});
    std::vector<Token> text(5000);
    for (int i = 0; i < 5000; ++i) text[i] = i % 7;
    const int32_t chat = k.open(-1, 0, 0, 0);
    need(k.grow(chat, text.data(), 5000, false, 0, w) == 0, "room for one chat");
    std::vector<uint64_t> whole;  // its first four pages are full
    for (int i = 0; i < 4; ++i) whole.push_back(k.chat(chat)->pages[i]->serial);
    std::vector<Token> longer = text, other(100, 99);
    longer.resize(5100, 50);
    const Rows rows({{1, 256, 4 << 20}}, 1 << 20);  // FP16: 16,384 places
    const auto ask = [&](const std::vector<Rest>& s, const std::vector<Token>& prompt, int32_t places, bool saved = true) {
      const Found f = saved ? k.find(prompt.data(), int32_t(prompt.size())) : Found{};
      return choose(s, prompt.data(), int32_t(prompt.size()), rows.under(places), f, k.chat(f.chat), 29, 1000, w);
    };
    const auto is = [&](const Place& p, int32_t seat, int32_t at, bool warm, double ms, const std::string& what) {
      need(p.seat == seat && p.at == at && p.warm == warm && std::abs(p.cost * 1e3 - ms) < 1e-6,
           what + ": seat " + std::to_string(p.seat) + " at " + std::to_string(p.at) + (p.warm ? " as it stands" : "") + " for " + std::to_string(p.cost * 1e3) + " ms");
    };
    const Rest its{false, 0, 1, 16384, text, 5000, 0, whole, 10}, never{false, 0, 1, 16384, {}, 0, 0, {}, 0};
    is(ask({never, its}, longer, 5100), 1, 5000, true, 10, "a chat goes on in the seat where it stands");
    is(ask({its}, text, 5000), 0, 4999, true, 0.1, "the last token is read again");
    Rest over = its;
    over.high = 5030;  // 30 rows behind: of the three rows before the next one the first is written over
    is(ask({never, over}, longer, 5100), 1, 5000, false, 10 + 2 + 0.8, "its last rows are written over, but it holds four of the five pages");
    over.high = 5029;
    is(ask({never, over}, longer, 5100), 1, 5000, true, 10, "29 rows behind do no harm");
    Rest from_a_mark = its;  // it was brought in at 5,000, and nothing was written since: a prompt that parts from it 10 tokens before that finds no row 3,967 there
    begins(from_a_mark, 5000, false), rests(from_a_mark, text.data(), 5000, 5000);
    std::vector<Token> parts(text.begin(), text.begin() + 4990);
    parts.resize(5000, 51);
    is(ask({from_a_mark}, longer, 5100), 0, 5000, true, 10, "a chat that was brought in goes on at its end");
    is(ask({from_a_mark}, text, 5000), 0, 4999, true, 0.1, "or a token before that: a mark has one row more than it needs");
    is(ask({from_a_mark}, parts, 5000), 0, 0, false, 500 + 3.2 * std::exp2(-990 / 1200.), "but not ten tokens before");
    is(ask({its, never}, other, 100), 1, 0, false, 10, "a new chat goes where nothing is lost");
    Rest later = its;
    later.used = 500;
    is(ask({later, its}, other, 100), 1, 0, false, 10 + 3.2 * std::exp2(-990 / 1200.), "or where the chat has rested longest");
    Rest wide = later;
    wide.rows = 2, wide.places = 32768;
    is(ask({its, wide}, other, 17000), 1, 0, false, 10 + 3.2 * std::exp2(-500 / 1200.), "or where no memory has to be moved");
    Rest ending = its;
    ending.held = true, ending.leaving = 1;
    is(ask({never, ending}, longer, 5100, false), 1, 5000, true, 10 + 10, "a seat that is free soon is worth waiting for");
    ending.text.resize(50), ending.high = 50, ending.holds.clear();
    is(ask({never, ending}, {text.begin(), text.begin() + 150}, 150, false), 0, 0, false, 15, "but not for fifty tokens");
    Rest work = its;
    work.held = true;
    need(ask({work, work}, longer, 5100).seat < 0, "a seat that a turn holds is given away");

    std::vector<Token> far(20000);  // two rows of memory, twenty pages, the last one not full
    for (int i = 0; i < 20000; ++i) far[i] = 60 + i % 5;
    const int32_t two = k.open(-1, 0, 0, 0);
    need(k.grow(two, far.data(), 20000, false, 0, w) == 0, "room for a second chat");
    whole.clear();
    for (int i = 0; i < 19; ++i) whole.push_back(k.chat(two)->pages[i]->serial);
    Rest robbed{false, 0, 2, 32768, far, 20000, 0, whole, 10};
    far.resize(20100, 50);
    is(ask({never, robbed}, far, 20100), 1, 20000, true, 10, "a chat of two rows goes on where it stands");
    lose(robbed, 1, 16384);
    is(ask({robbed}, far, 20100), 0, 20000, false, 10 + 60 + 2 + 4 * 0.8, "what stood in the row that went to another seat is brought in again");
  }
  std::printf("PASS %d turns: %ld came back from host memory (%ld went on, %ld parted), %ld chats let go, %ld marks refused; %ld tokens saved, %ld read\n", turns, brought, onward, forks, gone, refused,
              tokens_saved, tokens_read);
  return 0;
}
