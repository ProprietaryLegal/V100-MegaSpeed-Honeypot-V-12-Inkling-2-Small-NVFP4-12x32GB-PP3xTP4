// SPDX-License-Identifier: Apache-2.0
// What happened, one entry a thing, in the order it happened. The clockwork writes it always, the runner when it is asked to: tests and the tuning read it.
#pragma once
#include <algorithm>
#include <cstdint>

#include "desk.h"

namespace ink::run {
enum class Kind : int32_t { Started = 1, Fed, Launched, Began, Ended, Judged, Blocked, Said, Asked, Fetched, Saved, Widened, Freed, Wished };
struct Entry {
  int64_t at;  // nanoseconds
  Kind kind;
  int32_t stage, queue, size, piece;  // of a launch; Judged: size 1 is the answer to a chunk; Started: size 1 is a round of a prompt's tokens
  uint32_t of, turn;                  // the step or the chunk (Launched, Ended: the number in its queue); the turn
  int32_t slot, pos, live, chain, first, after, hosted, end, count, remembered;  // Judged: live = rows that stood, after = the certain token
                                                                                // Fetched, Saved, Freed: pos = up to where; count = places, or what others have had too
  int32_t token[Rows];
  float sure[Rows];  // Started: how likely the guess is held to be right that each row is asked about; Blocked: how likely the drafter holds its tokens
};

inline Entry note(Kind kind, int64_t at) {
  Entry e{};
  e.kind = kind, e.at = at;
  return e;
}
inline Entry note(int64_t at, const Start& s) {
  Entry e = note(Kind::Started, at);
  const Round& r = s.round;
  e.size = s.given, e.of = r.step, e.turn = uint32_t(s.turn), e.slot = r.slot, e.pos = r.pos, e.live = r.live, e.chain = r.chain, e.first = r.first, e.after = r.after, e.hosted = r.hosted;
  std::copy(r.token, r.token + Rows, e.token), std::copy(s.sure, s.sure + Rows, e.sure);
  return e;
}
inline Entry note(int64_t at, const Asks& a) {
  Entry e = note(Kind::Wished, at);
  e.turn = uint32_t(a.turn), e.slot = a.seat, e.chain = int32_t(a.wish.chain), e.pos = a.wish.last;
  return e;
}
inline Entry note(int64_t at, const Feed& f) {
  Entry e = note(Kind::Fed, at);
  e.of = f.head.step, e.turn = uint32_t(f.turn), e.slot = f.head.slot, e.pos = f.head.pos, e.live = f.head.live, e.chain = f.head.chain, e.after = f.head.after;
  return e;
}
inline Entry note(int64_t at, const Go& g, Kind kind = Kind::Launched) {
  Entry e = note(kind, at);
  e.stage = g.stage, e.queue = g.queue, e.size = g.size, e.piece = g.piece, e.of = g.number;
  return e;
}
inline Entry note(int64_t at, const Say& s) {
  Entry e = note(Kind::Said, at);
  e.turn = uint32_t(s.turn), e.count = s.count, e.end = int32_t(s.end), e.remembered = s.remembered;
  std::copy(s.token, s.token + s.count, e.token);
  return e;
}
inline Entry note(int64_t at, const Fetch& f) {
  Entry e = note(Kind::Asked, at);
  e.turn = uint32_t(f.turn), e.pos = f.count, e.count = f.places;
  return e;
}
inline Entry note(int64_t at, Turn turn, const Brought& b) {
  Entry e = note(Kind::Fetched, at);
  e.turn = uint32_t(turn), e.slot = b.seat, e.pos = b.at, e.live = b.common, e.count = b.places;
  return e;
}
inline Entry note(int64_t at, const Save& s) {
  Entry e = note(Kind::Saved, at);
  e.of = uint32_t(s.mark), e.slot = s.seat, e.pos = s.at, e.first = s.stays;
  return e;
}
inline Entry note(int64_t at, int32_t seat, int32_t places, bool done) {
  Entry e = note(Kind::Widened, at);
  e.slot = seat, e.count = places, e.live = done;
  return e;
}
inline Entry note(int64_t at, const LetGo& l) {
  Entry e = note(Kind::Freed, at);
  e.slot = l.seat, e.pos = int32_t(l.text.size()), e.count = l.high;
  return e;
}
inline Entry note(int64_t at, const Verdict& v, bool of_chunk) {
  Entry e = note(Kind::Judged, at);
  e.of = v.step, e.size = of_chunk, e.slot = v.slot, e.chain = v.chain, e.live = v.rows, e.after = v.certain;
  std::copy(v.token, v.token + Rows, e.token);
  return e;
}
inline Entry note(int64_t at, const Block& b) {
  Entry e = note(Kind::Blocked, at);
  e.slot = b.slot, e.chain = int32_t(b.chain), e.pos = b.pos, e.count = b.count;
  std::copy(b.token, b.token + Rows, e.token), std::copy(b.sure, b.sure + Rows, e.sure);
  return e;
}
}  // namespace ink::run
