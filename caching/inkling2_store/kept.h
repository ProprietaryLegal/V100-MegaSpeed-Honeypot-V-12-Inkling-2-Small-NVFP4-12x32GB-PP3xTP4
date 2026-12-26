// SPDX-License-Identifier: Apache-2.0
// The conversations kept in host memory: which tokens they have, which pieces of memory hold them, where one may go on from. Nothing here touches a card or a byte of
// what is kept; one thread owns it all.
//
// What a kept chat holds never changes. A turn either goes on from the very end of a chat, which then grows, or from a mark further back: that makes a new chat, which holds
// the same pages and marks up to there. The last of these pages may be filled only in part, and the older chat may go on in it: the new one takes a page of its own before it
// grows. A page or a mark is given back when the last chat that holds it, and the last copy under way, let it go.
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <vector>

// BREAK 1 and up: builds spoiled on purpose, which play/books.cpp must catch. 1 a mark behind the shared beginning is good enough; 2 a chat goes while a turn is at work on
// it; 3 a row lies under two seats (ground.h); 4 a chat that parted grows in the older one's page; 5 the chat used last goes first; 6 another mark is thinned out than the
// one meant; 7 chats go although even that does not make room.
#include "sizes.h"

namespace ink::store {
constexpr int MostUnits = 24;  // of a frame on one stage

// Pieces of host memory, counted a stage: unit u of stage s lies at the same place in the blocks of the stage's four cards.
class Shelf {
 public:
  explicit Shelf(const std::vector<int32_t>& units) {
    for (int32_t n : units) {
      free_.emplace_back();
      for (int32_t u = n; u-- > 0;) free_.back().push_back(u);
    }
  }
  size_t left(int stage) const { return free_[stage].size(); }
  int stages() const { return int(free_.size()); }
  int32_t take(int stage) {
    const int32_t u = free_[stage].back();
    free_[stage].pop_back();
    return u;
  }
  void give(int stage, int32_t unit) { free_[stage].push_back(unit); }
  uint64_t made = 0;  // frames so far

 private:
  std::vector<std::vector<int32_t>> free_;
};

using Need = std::array<int32_t, MostStages>;  // units a stage

// A page (1,024 positions of every far line) or a mark (rings and histories as they stood at one position).
class Frame {
 public:
  Frame(Shelf& shelf, const Need& need) : serial(++shelf.made), shelf_(shelf), count_(need) {
    for (int s = 0; s < shelf.stages(); ++s)
      for (int i = 0; i < need[s]; ++i) unit_[s][i] = shelf.take(s);
  }
  ~Frame() {
    for (int s = 0; s < shelf_.stages(); ++s)
      for (int i = 0; i < count_[s]; ++i) shelf_.give(s, unit_[s][i]);
  }
  Frame(const Frame&) = delete;
  Frame& operator=(const Frame&) = delete;
  const int32_t* units(int stage) const { return unit_[stage]; }
  int32_t count(int stage) const { return count_[stage]; }

  const uint64_t serial;  // no two frames ever have the same
  int32_t filled = 0;     // of a page: its first positions that have arrived in host memory; of a mark: 1 when it has

 private:
  Shelf& shelf_;
  Need count_;
  int32_t unit_[MostStages][MostUnits];
};
using Held = std::shared_ptr<Frame>;

struct Mark {
  int32_t at;     // go on with position `at`
  bool shared;    // another prompt parted from this text here: it is kept as long as the chat
  Held frame;
};

struct Chat {
  std::vector<Token> tokens;  // whose keys and values are kept, or on their way
  std::vector<Held> pages;    // page i: positions 1024 i to 1024 i + 1023
  std::vector<Mark> marks;    // ascending, the last one at the end of the text
  int seat = -1;              // a turn is at work on it there
  double used = 0;            // seconds, any clock
  bool guest = false;         // the last page belongs to the chat this one parted from
};

struct Found {
  int32_t chat = -1;   // -1: nothing kept begins like this
  int32_t at = 0;      // the last place of that chat one can go on from and still read a token
  int32_t common = 0;  // tokens the prompt shares with the kept chat that is most like it
};

// Numbers the choice of what goes is made with. seconds_a_token: reading again; half_life: after so many seconds without a visit a chat is half as likely to come back;
// changed: how likely a change in the middle of a chat makes use of a given mark.
struct Worth {
  double seconds_a_token = 1.0 / 15'000, half_life = 1'200, changed = 0.02;
};
struct Victim {
  int32_t chat;
  int32_t mark;  // which of its marks, or -1: all of it
};

class Kept {
 public:
  Kept(std::vector<int32_t> units, Need page, Need mark) : shelf_(units), page_(page), mark_(mark), page_all_(all(page)), mark_all_(all(mark)) {}

  // The kept chat that saves the most reading: the deepest mark within what it shares with the prompt; among equals the one used last. The prompt's last token is
  // always read: its row chooses the first word.
  Found find(const Token* prompt, int32_t count) const {
    Found best;
    double used = -1;
    for (const auto& [id, chat] : chats_) {
      const size_t most = std::min<size_t>(chat->tokens.size(), size_t(count));
      const int32_t same = int32_t(std::mismatch(prompt, prompt + most, chat->tokens.begin()).first - prompt);
      best.common = std::max(best.common, same);
      int32_t at = 0;
      for (const Mark& m : chat->marks)
        if (m.at <= std::min(same, count - 1) + (BREAK == 1)) at = m.at;
      if (at > best.at || (at && at == best.at && chat->used > used)) best.chat = id, best.at = at, used = chat->used;
    }
    return best;
  }

  // The chat a turn works on that goes on at `at`: the same one if that is its end and nobody else is at work on it, otherwise a new one that shares what lies before.
  int32_t open(int32_t from, int32_t at, int seat, double now) {
    if (from >= 0) {
      Chat& old = *chats_.at(from);
      old.used = now;
      if (old.seat < 0 && at == int32_t(old.tokens.size())) return old.seat = seat, from;
      auto chat = std::make_unique<Chat>();
      chat->tokens.assign(old.tokens.begin(), old.tokens.begin() + at);
      chat->pages.assign(old.pages.begin(), old.pages.begin() + pages_for(at));
      chat->guest = BREAK != 4;
      for (Mark& m : old.marks)
        if (m.at <= at) {
          if (m.at == at) m.shared = true;
          chat->marks.push_back(m);
        }
      return add(std::move(chat), seat, now);
    }
    return add(std::make_unique<Chat>(), seat, now);
  }
  void close(int32_t id, double now) {
    Chat& chat = *chats_.at(id);
    chat.seat = -1, chat.used = now;
    if (chat.marks.empty()) chats_.erase(id);  // nothing to go on from
  }

  // Makes room for the positions up to `at` and a mark there. Returns the first position that has to be copied (`at` itself: all of it is there already); nothing if there
  // is no room even without everything that may go: then the chat stays as it was.
  std::optional<int32_t> grow(int32_t id, const Token* tokens, int32_t at, bool shared, double now, const Worth& worth) {
    Chat& chat = *chats_.at(id);
    const int32_t end = int32_t(chat.tokens.size());
    if (at <= end) return at;
    const bool again = chat.guest && end % PageTokens;
    const int32_t whole = int32_t(chat.pages.size()) - again, more = pages_for(at) - whole;
    Need need{};
    for (int s = 0; s < shelf_.stages(); ++s) need[s] = more * page_[s] + mark_[s];
    if (!could_have(need) && BREAK != 7) return std::nullopt;
    while (!has(need)) {
      const std::optional<Victim> v = next_to_go(now, worth);
      if (!v) return std::nullopt;
      drop(*v);
    }
    if (again) chat.pages.pop_back();
    chat.guest = false;
    for (int i = 0; i < more; ++i) chat.pages.push_back(std::make_shared<Frame>(shelf_, page_));
    chat.tokens.insert(chat.tokens.end(), tokens + end, tokens + at);
    chat.marks.push_back({at, shared, std::make_shared<Frame>(shelf_, mark_)});
    chat.used = now;
    return again ? whole * PageTokens : end;
  }

  // Marks a chat need not have: behind the last three, the distance to the next kept one may be half of the distance to the end, which has to be read again anyway.
  static std::vector<int32_t> spare(const std::vector<Mark>& marks) {
    std::vector<int32_t> out;
    if (marks.empty()) return out;
    const int32_t end = marks.back().at;
    int32_t next = -1;
    for (int32_t i = int32_t(marks.size()) - 1; i >= 0; --i) {
      const bool stays = i + 3 >= int32_t(marks.size()) || marks[i].shared || 2 * (next - before(marks, i)) > end - before(marks, i);
      if (stays) next = marks[i].at;
      else out.push_back(i);
    }
    return out;
  }
  void thin(int32_t id) {
    Chat& chat = *chats_.at(id);
    for (int32_t i : spare(chat.marks)) chat.marks.erase(chat.marks.begin() + i + (BREAK == 6));  // descending places
  }

  // What is worth least for each unit it frees: the reading it saves times how likely that is wanted. A chat a turn is at work on stays.
  std::optional<Victim> next_to_go(double now, const Worth& w) const {
    std::optional<Victim> best;
    double least = 0;
    auto weigh = [&](Victim v, double seconds, double units) {
      if (units <= 0) return;
      if (!best || seconds / units < least) best = v, least = seconds / units;
    };
    for (const auto& [id, chat] : chats_) {
      if (chat->seat >= 0 && BREAK != 2) continue;
      const double back = std::exp2((BREAK == 5 ? 1 : -1) * (now - chat->used) / w.half_life);
      int32_t alone = 0;  // pages nobody else holds
      double units = 0;
      for (const Held& p : chat->pages)
        if (p.use_count() == 1) ++alone, units += page_all_;
      for (size_t i = 0; i < chat->marks.size(); ++i) {
        if (chat->marks[i].frame.use_count() != 1) continue;
        units += mark_all_;
        if (i + 1 < chat->marks.size()) weigh({id, int32_t(i)}, back * w.changed * (chat->marks[i].at - (i ? chat->marks[i - 1].at : 0)) * w.seconds_a_token * (chat->marks[i].shared ? 25 : 1), mark_all_);
      }
      weigh({id, -1}, back * alone * PageTokens * w.seconds_a_token, units);
    }
    return best;
  }
  void drop(const Victim& v) {
    if (v.mark < 0) chats_.erase(v.chat);
    else chats_.at(v.chat)->marks.erase(chats_.at(v.chat)->marks.begin() + v.mark);
  }

  const Chat* chat(int32_t id) const {
    const auto i = chats_.find(id);
    return i == chats_.end() ? nullptr : i->second.get();
  }
  const std::map<int32_t, std::unique_ptr<Chat>>& chats() const { return chats_; }
  const Shelf& shelf() const { return shelf_; }

 private:
  static int32_t before(const std::vector<Mark>& marks, int32_t i) { return i ? marks[i - 1].at : 0; }
  static int32_t pages_for(int32_t tokens) { return (tokens + PageTokens - 1) / PageTokens; }
  static double all(const Need& n) { return n[0] + n[1] + n[2] + n[3]; }
  int32_t add(std::unique_ptr<Chat> chat, int seat, double now) {
    chat->seat = seat, chat->used = now;
    chats_.emplace(++last_, std::move(chat));
    return last_;
  }
  bool has(const Need& need) const {
    for (int s = 0; s < shelf_.stages(); ++s)
      if (int64_t(shelf_.left(s)) < need[s]) return false;
    return true;
  }
  // The same if every chat went that nobody is at work on.
  bool could_have(const Need& need) const {
    if (has(need)) return true;
    std::map<const Frame*, long> idle;  // how many of a frame's holders would go
    std::array<int64_t, MostStages> left{};
    for (int s = 0; s < shelf_.stages(); ++s) left[s] = int64_t(shelf_.left(s));
    auto count = [&](const Held& h) {
      if (++idle[h.get()] == h.use_count())
        for (int s = 0; s < shelf_.stages(); ++s) left[s] += h->count(s);
    };
    for (const auto& [id, chat] : chats_)
      if (chat->seat < 0) {
        for (const Held& p : chat->pages) count(p);
        for (const Mark& m : chat->marks) count(m.frame);
      }
    for (int s = 0; s < shelf_.stages(); ++s)
      if (left[s] < need[s]) return false;
    return true;
  }

  Shelf shelf_;  // before the chats: their frames give back to it when they go
  Need page_, mark_;
  double page_all_, mark_all_;
  std::map<int32_t, std::unique_ptr<Chat>> chats_;
  int32_t last_ = 0;
};
}  // namespace ink::store
