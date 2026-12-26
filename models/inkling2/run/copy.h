// SPDX-License-Identifier: Apache-2.0
// Guesses out of a conversation's own text: where the last few tokens stood before, the ones that followed there are likely to follow again. Legal texts and code quote a lot.
// The rule is that of drafting/lookup_drafts.py (after Project Maya's suffix drafter, MIT): the longest agreement wins, the latest place among equals; found through the
// last places of the same four tokens instead of by looking at every place.
#pragma once
#include <cstdint>
#include <vector>

namespace ink::run {
using Token = int32_t;

class Copied {
 public:
  static constexpr int Gram = 4, Tries = 16, Far = 32;
  struct Found {
    int32_t next = -1;  // the place of the token that followed; -1: nothing found
    int32_t match = 0;  // how many tokens before it agree, at most Far
  };

  // Room for a text of so many tokens; nothing is allocated afterwards.
  void reserve(size_t tokens) {
    size_t n = 1024;
    while (n < 2 * tokens) n *= 2;
    last_.assign(n, -1);
    before_.reserve(tokens);
  }
  // Takes in every token of the text that it has not seen yet.
  void add(const std::vector<Token>& text) {
    for (size_t i = before_.size(); i < text.size(); ++i) {
      int32_t& last = last_[i + 1 < Gram ? 0 : place(&text[i + 1 - Gram])];
      before_.push_back(i + 1 < Gram ? -1 : last);
      if (i + 1 >= Gram) last = int32_t(i);
    }
  }
  // Where the end of the text stood before.
  Found find(const std::vector<Token>& text) const {
    Found best;
    const int32_t end = int32_t(text.size()) - 1;
    if (end < Gram || before_.size() != text.size()) return best;
    int32_t p = before_[end];
    for (int i = 0; i < Tries && p >= 0; ++i, p = before_[p]) {
      int32_t n = 0;
      while (n < Far && n <= p && text[p - n] == text[end - n]) ++n;
      if (n >= Gram && n > best.match) best = {p + 1, n};
    }
    return best;
  }

 private:
  size_t place(const Token* t) const {
    uint64_t h = 0;
    for (int i = 0; i < Gram; ++i) h = (h ^ uint32_t(t[i])) * 0x9E3779B97F4A7C15ull;
    return (h >> 20) & (last_.size() - 1);
  }
  std::vector<int32_t> last_, before_;  // by four tokens: the last place they ended at; by place: where the same four ended before
};
}  // namespace ink::run
