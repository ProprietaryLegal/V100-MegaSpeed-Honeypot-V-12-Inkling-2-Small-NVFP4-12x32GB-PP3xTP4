// SPDX-License-Identifier: Apache-2.0
// The books of a store of kept chats for the tests (../keeper.h says what one is asked for), as simple as can be: every mark keeps its whole text and the rings of all three stages. Memory of
// the cards is counted in rows of so many places. It gives any free seat, by lot, since nothing may hang on which one it is. No clock and no thread: whoever plays says when things arrive.
// Of the marks it keeps the latest few thousand: every prompt is compared with each of them.
#pragma once
#include <functional>
#include <memory>
#include <optional>

#include "../seats.h"
#include "toy.h"

namespace ink::run {
struct RoomsC {
  int32_t row, rows;  // places of a row; rows of all seats together
  int32_t asides;     // marks that may be on their way
  uint32_t lot;       // another number, other seats
};

class Keeping {
 public:
  struct Mark {
    int32_t seat;
    std::vector<Token> text;
    uint32_t ring[toy::Stages][toy::Ring];
    int32_t parts = 0;   // stages that have left theirs
    bool there = false;  // in host memory: others may go on from it
  };
  // What a turn gets, and the mark whose rings and text have to be brought into its seat; null: it goes on with what stands there, or from nothing.
  struct Given { Brought to; const Mark* from; };

  // lose: these places of a free seat have no memory any more.
  Keeping(int32_t seats, const RoomsC& rooms, std::function<void(int32_t seat, int32_t from)> lose) : rooms_(rooms), lot_(rooms.lot), seat_(seats), lose_(std::move(lose)) {}

  // Nothing: not now, others have to let go first.
  std::optional<Given> bring(const Token* prompt, int32_t count, int32_t places) {
    std::vector<int32_t> free;
    int32_t warm = -1, stands = 0, common = 0;
    for (int32_t i = 0; i < int32_t(seat_.size()); ++i) {
      if (taken(i)) continue;
      free.push_back(i);
      if (const int32_t k = kept(seat_[i].text, seat_[i].high, prompt, count); k > stands) warm = i, stands = k;
    }
    if (free.empty()) return std::nullopt;
    const Mark* best = nullptr;
    for (const auto& m : marks_) {
      if (!m->there) continue;
      const int32_t n = int32_t(std::mismatch(prompt, prompt + std::min<size_t>(count, m->text.size()), m->text.begin()).first - prompt);
      common = std::max(common, n);
      if (n == int32_t(m->text.size()) && n < count && (!best || m->text.size() > best->text.size())) best = m.get();
    }
    const bool stays = warm >= 0 && (!best || stands >= int32_t(best->text.size())) && lot() % 4;
    const int32_t seat = stays ? warm : free[lot() % free.size()];
    if (!memory(seat, places)) return std::nullopt;
    One& s = seat_[seat];
    s.held = true;
    if (!stays) s.high = 0;
    s.text.clear();
    const int32_t at = stays ? stands : best ? int32_t(best->text.size()) : 0;
    return Given{{seat, at, common, s.rows * rooms_.row}, stays ? nullptr : best};
  }
  bool widen(int32_t seat, int32_t places) { return memory(seat, places); }
  int32_t places(int32_t seat) const { return seat_[seat].rows * rooms_.row; }
  void let_go(int32_t seat, const Token* text, int32_t count, int32_t high) {
    One& s = seat_[seat];
    s.held = false, s.text.assign(text, text + count), s.high = std::max(s.high, high);
  }

  int32_t free_places() const { return rooms_.asides - under_way_; }
  Mark* begin(int32_t seat, const Token* text, int32_t at) {
    ++under_way_, ++seat_[seat].saving;
    if (marks_.size() >= Most) marks_.erase(std::find_if(marks_.begin(), marks_.end(), [](const auto& m) { return m->there; }));
    marks_.push_back(std::make_unique<Mark>());
    marks_.back()->seat = seat, marks_.back()->text.assign(text, text + at);
    return marks_.back().get();
  }
  void arrive(Mark* m) { m->there = true, --under_way_, --seat_[m->seat].saving; }

 private:
  static constexpr size_t Most = 4096;
  struct One {
    bool held = false;
    std::vector<Token> text;
    int32_t high = 0, rows = 0;
    int32_t saving = 0;  // marks that are not in host memory yet: until then the seat stays as it is
  };
  bool taken(int32_t i) const { return seat_[i].held || seat_[i].saving; }
  uint32_t lot() { return lot_ = toy::mix(lot_ + 1, 0x1D872B41u); }
  // Memory under so many places of this seat, out of what no turn holds.
  bool memory(int32_t seat, int32_t places) {
    const int32_t rows = (places + rooms_.row - 1) / rooms_.row;
    int32_t left = rooms_.rows;
    for (int32_t i = 0; i < int32_t(seat_.size()); ++i) left -= i != seat && taken(i) ? seat_[i].rows : 0;
    if (left < std::max(rows, seat_[seat].rows)) return false;
    seat_[seat].rows = std::max(rows, seat_[seat].rows);
    left -= seat_[seat].rows;
    for (int32_t i = 0; i < int32_t(seat_.size()); ++i) {
      One& other = seat_[i];
      if (i == seat || taken(i)) continue;
      if (other.rows > left) {
        other.rows = left;
        lose_(i, other.rows * rooms_.row);
        if (int32_t(other.text.size()) > other.rows * rooms_.row) other.text.resize(size_t(other.rows) * rooms_.row);
      }
      left -= other.rows;
    }
    return true;
  }

  const RoomsC rooms_;
  uint32_t lot_;
  std::vector<One> seat_;
  std::vector<std::unique_ptr<Mark>> marks_;
  int32_t under_way_ = 0;
  std::function<void(int32_t, int32_t)> lose_;
};
}  // namespace ink::run
