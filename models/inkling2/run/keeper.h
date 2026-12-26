// SPDX-License-Identifier: Apache-2.0
// Who remembers the chats: functions by address, as the runner launches graphs by address. The desk asks for a seat for a turn and is told how much of its prompt stands there already;
// at the end it gives the seat back and says what stands in it. Which seat, and out of what memory, is the keeper's own business. Two are real: `Seats` of seats.h, which knows only what
// was left in the seats themselves, and the store of kept chats (caching/inkling2_store/bind.cpp), which also has marks in host memory.
//
// None of these functions waits. An order is posted by `fetch`, `save`, `widen` or `let_go`, looked at by `over`, and gone once that has said that it is over; it has its own copy of the
// tokens. All calls come from the one thread that decides, but `snap`: that is a launch, and comes from the thread that launches on the card.
#pragma once
#include <cstdint>

namespace ink::run {
enum class Over : int32_t { No = 0, Done = 1, NoRoom = 2 };

// The answer to a fetch.
struct Brought {
  int32_t seat;
  int32_t at;      // the first token of the prompt that has to be read; at most its last one
  int32_t common;  // so many of its tokens others have had too: a mark there serves whoever comes next with the same beginning
  int32_t places;  // the seat has memory under so many
};

struct KeeperC {
  void* store;          // null: the runner uses `Seats`
  int32_t takes_marks;  // 1: `save`, `mark`, `snap` and `give_way` are there
  void* (*fetch)(void* store, const int32_t* token, int32_t count, int32_t places);         // a seat for this prompt, with memory under so many places
  void* (*save)(void* store, int32_t seat, const int32_t* token, int32_t at, int32_t stays);  // what stands before `at`; only while `marks` says that there is a place
  void* (*widen)(void* store, int32_t seat, int32_t places);
  void* (*let_go)(void* store, int32_t seat, const int32_t* token, int32_t count, int32_t high);  // these tokens stand in it; high: one past the highest place that this turn has written
  Over (*over)(void* order, Brought* of_a_fetch);
  int32_t (*marks)(void* store);             // places for marks that are free on every stage
  void* (*mark)(void* order, int32_t card);  // of a save, for card 4 s + c: what `snap` is given there
  int (*snap)(void* mark, void* queue);      // a launch like all others
  void (*give_way)(void* store, int32_t stage, int32_t wanted);  // 1: a chunk's state is about to leave this stage's cards for the host; the store's copies out of them wait until 0 says that it has
  const char* (*fault)(void* store);         // null: all is well
};
}  // namespace ink::run
