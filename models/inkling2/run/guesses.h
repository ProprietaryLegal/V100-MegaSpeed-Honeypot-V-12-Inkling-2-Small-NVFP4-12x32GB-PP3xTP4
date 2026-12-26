// SPDX-License-Identifier: Apache-2.0
// The guesses of a chain. Two sources have a word for the places behind its certain token: the drafter, whose block comes a millisecond after the chain has begun and reaches seven places (and is followed by
// further ones while the chain lives, inkling2_abi.h, Wish), and the copy: what followed the same words earlier in the conversation, as far as that goes. They are joined place by place. Where both name one token it is nearly sure; where they differ, the one counts that has been right
// more often in such a case, and the other one is out for the rest of the chain, because it speaks about another text; where one is silent the other counts alone, so a copy goes on where the block ends.
//
// How far each is believed: Trust (rows.h) as if it had been counted `weight` times, and everything that tally.h has counted since in the same kind of text.
//
// BREAK builds that tests/test_run.py must catch: 23 a source goes on being judged behind its first mistake; 26 a copy may stand where stage C was told to compare with its own block; 27 a source still has a
// word where the guesses have left it; 28 what both name is believed no more than the drafter alone; 40 a further block is wished for where a copy has a guess under way; 41 the words of a further block are
// taken for those behind the chain's certain token; 42 how sure the drafter was of the guesses that a further block goes on from is forgotten; 43 the block before is taken for the further one.
#pragma once
#include <algorithm>
#include <cstdint>
#include <vector>

#include "copy.h"
#include "inkling2_abi.h"
#include "rows.h"
#include "tally.h"

namespace ink::run {
struct Guess {
  Token token;
  float sure;  // how likely it is right, if everything before it is
  bool host;   // the copy's word, and not the drafter's
};

// A block that has not come: the first one of a chain, or a further one, which stands behind the one before.
struct Awaited {
  uint32_t chain = 0;   // 0: none
  int32_t behind = 0;   // it stands behind this place
  bool is(uint32_t chain_of, int32_t pos) const { return chain && chain_of == chain && (pos > behind || BREAK == 43); }
  bool operator==(const Awaited& o) const { return chain == o.chain && behind == o.behind; }
};

inline Other beside(Token mine, Token theirs) { return theirs < 0 ? Other::Silent : theirs == mine ? Other::Same : Other::Another; }

// How likely a source's word is right.
class Belief {
 public:
  Belief(const Trust& before, const Tally& seen, Text kind) : before_(before), drafter_(seen.drafter[int(kind)]), copy_(seen.copy[int(kind)]) {}
  float drafter(int box, Other o) const {
    int64_t fell = 0, stood = 0;
    for (const auto& place : drafter_) more(place[box][int(o)], fell, stood);
    return of(before_.drafter[box][int(o)], fell, stood);
  }
  float copy(int match, Other o) const {
    int64_t fell = 0, stood = 0;
    more(copy_[match - Copied::Gram][int(o)], fell, stood);
    return of(before_.copy[match][int(o)], fell, stood);
  }
  float early(int match) const {  // whatever the drafter will say
    int64_t fell = 0, stood = 0;
    for (const auto& o : copy_[match - Copied::Gram]) more(o, fell, stood);
    return of(before_.early[match], fell, stood);
  }
  float unheard() const { return before_.unheard; }

 private:
  static void more(const Count (&c)[2], int64_t& fell, int64_t& stood) { fell += c[0].n.load(std::memory_order_relaxed), stood += c[1].n.load(std::memory_order_relaxed); }
  float of(float before, int64_t fell, int64_t stood) const { return before > 0 ? (before * before_.weight + float(stood)) / (before_.weight + float(fell + stood)) : 0; }  // 0 before: never
  const Trust& before_;
  const Count (&drafter_)[Guesses][Boxes][3][2];
  const Count (&copy_)[Matches][3][2];
};

// What the two say in one chain.
class Sources {
 public:
  // The certain token stands at place `start`; what followed the same words before begins at f.next.
  void begin(int32_t start, const Copied::Found& f) { *this = Sources{}, start_ = base_ = start, copy_ = f.next, match_ = f.match; }
  // May this block follow? The first stands at the chain's certain token, a further one behind the one before, within its reach, on a token of `text`, and goes on from the same guesses.
  bool fits(const Block& b, const std::vector<Token>& text) const {
    if (b.count < 0 || b.count > Guesses || b.pos >= int32_t(text.size())) return false;
    if (drafted_ < 0) return b.pos == start_;
    const int32_t known = last() - b.pos;
    return b.pos > base_ && known >= 0 && known < b.count && std::equal(b.token, b.token + known, token_ + (b.pos - base_));
  }
  // `text` may have grown since the block was asked for.
  void block(const Block& b, const std::vector<Token>& text) {
    const int32_t known = drafted_ < 0 || BREAK == 42 ? 0 : last() - b.pos, on = b.pos - base_;  // how sure the drafter is of those was said in the block before
    for (int32_t i = 0; i < Guesses; ++i) token_[i] = b.token[i], sure_[i] = i < known ? sure_[on + i] : b.sure[i];
    drafted_ = b.count, right_ = true;
    if (BREAK != 41) base_ = b.pos;
    for (int32_t i = 0; i < b.count && base_ + 1 + i < int32_t(text.size()); ++i) right_ = right_ && b.token[i] == text[base_ + 1 + i];
  }
  bool further() const { return drafted_ >= 0; }     // the first block is there: another one would be a further one
  int32_t base() const { return base_; }             // where the newest block stands
  int32_t last() const { return base_ + drafted_; }  // the place of its last guess
  // Are the guesses behind the text those of the block, all that it has left and nothing else?
  bool only_the_drafters(const std::vector<Guess>& guess, int32_t end) const {
    if (BREAK == 40) return drafted_ >= 0;
    if (drafted_ < 0 || !right_ || end + int32_t(guess.size()) - 1 != last()) return false;
    for (int32_t i = 0; i < int32_t(guess.size()); ++i)
      if (guess[i].token != token_[end + i - base_ - 1]) return false;
    return true;
  }
  // `next` is the right token behind the text. from: where the boxes of the drafter's own chance begin, but the first.
  void judge(const std::vector<Token>& text, Token next, Text kind, const float (&from)[Boxes - 1], Tally& tally) {
    if (start_ < 0) return;
    const int32_t place = int32_t(text.size()) - start_, in_block = int32_t(text.size()) - base_;
    if (drafted_ < 0 && place <= Guesses) tally.unseen.more();
    const Token drafts = right_ && in_block <= drafted_ ? token_[in_block - 1] : -1, copies = copy_ < 0 ? -1 : text[copy_ + place - 1];
    if (drafts >= 0) tally.drafter[int(kind)][in_block - 1][box(in_block, from)][int(beside(drafts, copies))][drafts == next].more();
    if (copies >= 0) tally.copy[int(kind)][match(place) - Copied::Gram][int(beside(copies, drafts))][copies == next].more();
    if (BREAK == 23) return;
    if (drafts >= 0 && drafts != next) right_ = false;
    if (copies != next) copy_ = -1;
  }
  // The guesses for the places behind the text, one a place, at most `most` and as far as the sources go. The first `fixed` have been sent or named: they stay, but how sure they are is said anew.
  // own: stage C was told to compare with its block at the place behind those, so only the block's word may stand there. While the block has not come, a copy counts only if it is right more often than the
  // drafter: without one, stage C is told to compare with the block it is making.
  void join(const std::vector<Token>& text, const Belief& belief, const float (&from)[Boxes - 1], size_t fixed, size_t most, bool own, std::vector<Guess>& guess) const {
    const int32_t end = int32_t(text.size());
    bool drafter = right_, copy = copy_ >= 0;  // still on the way that the guesses take
    guess.resize(fixed);
    for (size_t i = 0; i < most; ++i) {
      const int32_t place = end + int32_t(i) - start_, in_block = end + int32_t(i) - base_, from_there = copy_ + place - 1;
      const bool heard = drafted_ >= 0 || place > Guesses;
      const Token drafts = drafter && in_block <= drafted_ ? token_[in_block - 1] : -1, copies = !copy ? -1 : from_there < end ? text[from_there] : guess[from_there - end].token;
      const float d = drafts < 0 ? 0 : belief.drafter(box(in_block, from), beside(drafts, BREAK == 28 ? -1 : copies));
      const float c = copies < 0 ? 0 : !heard ? belief.early(match(place)) : belief.copy(match(place), beside(copies, drafts));
      if (i == guess.size()) {
        const Token next = (own && i == fixed && BREAK != 26) || d >= c ? drafts : copies;
        const float sure = next == drafts ? d : c;
        if (next < 0 || sure <= 0 || (!heard && sure <= belief.unheard())) return;
        guess.push_back({next, 0, next != drafts});
      }
      Guess& g = guess[i];
      g.sure = drafts == copies && BREAK != 28 ? std::max(d, c) : g.token == drafts ? d : c;
      if (BREAK == 27) continue;
      drafter = drafter && g.token == drafts, copy = copy && g.token == copies;
    }
  }

 private:
  int box(int32_t in_block, const float (&from)[Boxes - 1]) const { return int(std::upper_bound(from, from + Boxes - 1, sure_[in_block - 1]) - from); }
  int match(int32_t place) const { return std::min(match_ + place - 1, Copied::Far); }  // tokens before the place that agree

  int32_t start_ = -1;    // -1: no chain
  int32_t base_ = -1;     // the place of the token behind which the newest block guesses
  int32_t copy_ = -1;     // the place its first guess is copied from; -1: these words are new, or the copy was wrong
  int32_t match_ = 0;     // tokens that agree, up to the certain one
  int32_t drafted_ = -1;  // guesses of the block; -1: the first has not come
  bool right_ = true;     // the block, so far
  Token token_[Guesses]{};
  float sure_[Guesses]{};
};
}  // namespace ink::run
