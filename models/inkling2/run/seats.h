// SPDX-License-Identifier: Apache-2.0
// A seat is a conversation's memory on the cards. Here: what the desk knows of one while turns come and go, and the keeper (keeper.h) for a machine without a store: it remembers a chat as
// long as nobody else needs its seat. Which chat a turn may go on with is one pure function.
#pragma once
#include <algorithm>
#include <cstdint>
#include <variant>
#include <vector>

#include "copy.h"
#include "inkling2_abi.h"
#include "keeper.h"

#ifndef BREAK  // 1 and up: builds that must fail the tests (desk.cpp says which is which)
#define BREAK 0
#endif

namespace ink::run {
enum class Turn : uint32_t {};  // the front end's number of a turn

struct Empty {};  // the keeper's: what stands in it the keeper knows
struct Held { Turn turn; };
struct Leaving {  // its turn is over; the keeper gets it once nothing that names it is on any card
  uint32_t after;           // the last round that was started before the turn ended
  std::vector<Token> text;  // what stands in it
};
struct Seat {
  std::variant<Empty, Held, Leaving> is;
  int32_t places = 0;   // it has memory under so many
  int32_t asked = 0;    // the keeper was asked for so many, and has not answered yet; 0: it was not
  bool narrow = false;  // it had no more to give
  int32_t high = 0;     // one past the highest place that this turn has written, guesses that fell included
  uint32_t alive = 0;   // the chain that lives there for stage C after all verdicts read so far
};

// A row needs the three rows before it, and place p of the histories is p % 32: they are there as long as nothing was written 32 places further on.
constexpr int32_t Back = History - (Taps - 1);

// How many tokens of the prompt need not be read again in a seat where `text` stands. The last one is always read: its row chooses the first word.
inline int32_t kept(const std::vector<Token>& text, int32_t high, const Token* prompt, int32_t count) {
  const size_t most = std::min(text.size(), size_t(count) - 1);
  const int32_t same = int32_t(std::mismatch(prompt, prompt + most, text.begin()).first - prompt);
  return BREAK == 7 || same >= high - Back ? same : 0;
}

class Seats {
 public:
  explicit Seats(int32_t seats) : seat_(seats) {}

  // The seat that saves the turn most reading; otherwise one nobody has used; otherwise the one that has rested longest. seat -1: none is free.
  Brought bring(const Token* prompt, int32_t count) {
    Brought best{-1, 0, 0, INT32_MAX};
    for (int32_t i = 0; i < int32_t(seat_.size()); ++i) {
      if (seat_[i].held && BREAK != 12) continue;
      const int32_t k = kept(seat_[i].text, seat_[i].high, prompt, count);
      if (best.seat < 0 || k > best.at || (k == best.at && seat_[i].since < seat_[best.seat].since)) best.seat = i, best.at = k;
    }
    if (best.seat < 0) return best;
    One& s = seat_[best.seat];
    s.held = true, s.text.clear();
    if (!best.at) s.high = 0;
    return best;
  }
  void let_go(int32_t seat, const Token* text, int32_t count, int32_t high) {
    One& s = seat_[seat];
    s.held = false, s.text.assign(text, text + count), s.high = std::max(s.high, high), s.since = ++clock_;
  }

 private:
  struct One {
    bool held = false;
    std::vector<Token> text;
    int32_t high = 0;  // of all turns since the seat was begun anew
    int64_t since = 0;
  };
  std::vector<One> seat_;
  int64_t clock_ = 0;
};

// `Seats` as a keeper. There is always a seat when a turn asks: fewer turns are at work than there are seats, but one that is on its way out still counts, so a fetch may have to wait.
namespace seats_only {
struct Order {
  Seats* seats;
  std::vector<Token> prompt;
  bool fetch;
};
inline KeeperC keeper(Seats* seats) {
  KeeperC k{};
  k.store = seats;
  k.fetch = [](void* s, const int32_t* token, int32_t count, int32_t) -> void* { return new Order{static_cast<Seats*>(s), {token, token + count}, true}; };
  k.let_go = [](void* s, int32_t seat, const int32_t* token, int32_t count, int32_t high) -> void* {
    static_cast<Seats*>(s)->let_go(seat, token, count, high);
    return new Order{static_cast<Seats*>(s), {}, false};
  };
  k.over = [](void* order, Brought* b) {
    auto* o = static_cast<Order*>(order);
    if (o->fetch && (*b = o->seats->bring(o->prompt.data(), int32_t(o->prompt.size()))).seat < 0) return Over::No;
    delete o;
    return Over::Done;
  };
  k.marks = [](void*) { return 0; };
  k.fault = [](void*) -> const char* { return nullptr; };
  return k;
}
}  // namespace seats_only
}  // namespace ink::run
