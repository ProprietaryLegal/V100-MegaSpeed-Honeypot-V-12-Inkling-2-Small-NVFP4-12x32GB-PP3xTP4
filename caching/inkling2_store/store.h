// SPDX-License-Identifier: Apache-2.0
// Conversations between the cards and host memory. Whoever launches rounds and chunks posts an order and goes on with its work; the store's own threads carry it out and
// say so in the order's flags, which may be read at any time. `post` and `snap` allocate nothing, take no lock and wait for nobody. README.md has the rules in words.
#pragma once
#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>
#include <memory>
#include <vector>

#include "lines.h"
#include "sizes.h"

namespace ink::store {
constexpr int Board = 4, MostCards = MostStages * Board;
constexpr int Asides = 2;  // places on a card for marks that are not in host memory yet

// ---- what the store is made of; Python fills it in (store.py, from models/inkling2/memory)

struct RingC {  // rows of a seat's fixed part that are addressed by position: position p in row p % rows
  int64_t at;   // bytes from the start of the fixed part
  int32_t rows, row_bytes;
  int32_t keep;     // a mark at p takes the rows of p - keep to p - 1
  int32_t history;  // 1: zero before the first token of a text
};
struct StageC {
  const RingC* ring;
  const LineC* line;    // of keys and values that see everything; each has addresses for `longest` places, and the next one begins behind them
  int32_t rings, lines;
  int64_t fixed_bytes;  // from one seat's rings and histories to the next one's
  int32_t units;        // of host memory: 1,024 places of all lines each, on every card of the stage
  int32_t pad;
};
struct PlanC {
  int32_t stages;
  int32_t seats;
  int32_t longest;            // places a seat has addresses for: in every line a whole number of its pieces
  int32_t rows;               // card memory for conversations: so many times a piece under every line, on every card
  int32_t device[MostCards];  // card c of stage s is device[4 s + c]
  StageC stage[MostStages];
  double seconds_a_token;     // of reading: what a kept token is worth
};

// ---- orders. An order lies in the poster's memory and stays there, with the tokens it names, until its `state` is no longer UnderWay

enum State : uint32_t { UnderWay = 0, Done = 1, NoRoom = 2 };
using Flag = std::atomic<uint32_t>;

class Keeper;  // the thread that owns the books
struct Mail {
  Mail* next = nullptr;
  virtual void open(Keeper&) = 0;

 protected:
  ~Mail() = default;
};

// A turn begins. The store chooses the seat (choice.h), puts memory under the first `places` places and brings what the seat lacks. It waits until a seat is free, the best one's last turn is
// saved and others have let go of enough memory; NoRoom only if all the cards' memory were not enough.
struct Bring final : Mail {
  const Token* tokens = nullptr;  // the prompt
  int32_t count = 0;
  int32_t places = 0;

  // The answer, written before any flag goes up.
  int32_t seat = -1;
  int32_t at = 0;            // the first token to be read, always one of the prompt
  int32_t common = 0;        // so many tokens stand at the beginning of a kept text too: a mark there serves whoever comes next with the same beginning
  int32_t under = 0;         // the seat has memory under so many places
  Flag ready[MostStages]{};  // Done: a stage's rows before `at` are there, its launches for the seat may go
  Flag state{UnderWay};
  void open(Keeper&) override;
};

// Memory under the first `places` places of a seat a turn holds. NoRoom: at the moment there is none, and nobody waits for it.
struct Grow final : Mail {
  int32_t seat = 0, places = 0;
  Flag state{UnderWay};
  void open(Keeper&) override;
};

// What stands before `at` is saved, so that a later turn can go on there. `at` is the end of a chunk or the place of a chain's certain token. In this order: `reserve` for
// every stage and `post`, in the thread that gives orders; then one launch of `snap` on every card, in any thread, behind the last launch that writes rows before `at` and
// before the seat has rows at `at` + 29 or beyond. A keep that was posted gets all its snaps.
struct Keep final : Mail {
  int32_t seat = 0;
  const Token* tokens = nullptr;  // the text, at least `at` of it
  int32_t at = 0;
  bool stays = false;    // other prompts are likely to part here (the turn named the place, or another prompt did part there): the mark is not thinned out
  Flag state{UnderWay};  // NoRoom: host memory is full of chats that are at work; nothing was saved, the next one tries again
  void open(Keeper&) override;

  struct Snapped final : Mail {  // the store's own, one a card
    Keeper* keeper = nullptr;
    void* saving = nullptr;
    int32_t card = 0, seat = 0, at = 0, aside = -1;
    void open(Keeper&) override;
  } snapped[MostCards];
};

// The turn is over: the seat's memory may be given to others when what was posted before is done. No launch that names the seat is in any queue behind its last snap.
struct LetGo final : Mail {
  int32_t seat = 0;
  const Token* tokens = nullptr;  // what stands in it for certain, in every memory of the seat
  int32_t count = 0;
  int32_t high = 0;  // one past the highest place this turn has written, guesses that fell included
  Flag state{UnderWay};
  void open(Keeper&) override;
};

// ----

// The store's memory on the host, by itself, so that a start can begin with it: a thread a card takes it and writes it once, and one after the other pins a piece of it, a minute for 96 GiB with twelve cards at work
// (MEASURED 2026-12-26, development run 3), while the weights still come from their drive. They let others have the driver between two pieces until somebody waits for the memory (store.cpp, Turn).
class Host {
 public:
  explicit Host(const PlanC& plan);  // comes back at once; of the plan it keeps nothing. Throws std::runtime_error if the plan is none
  ~Host();                           // stops what is still on its way, and gives all of it back
  Host(const Host&) = delete;
  Host& operator=(const Host&) = delete;
  char* of(int card);  // this card's part, as soon as all of it is pinned. Throws what went wrong

 private:
  struct Part;
  struct Turn;
  std::unique_ptr<Turn> turn_;
  std::vector<std::unique_ptr<Part>> part_;
  std::atomic<bool> stop_{false};
};

class Store {
 public:
  // Takes seconds: all memory of the cards is made here, and that of the host unless it was begun before, with the same plan. Throws std::runtime_error
  explicit Store(const PlanC& plan, std::unique_ptr<Host> host = nullptr);
  ~Store();  // nothing of the store may be in use any more
  Store(const Store&) = delete;
  Store& operator=(const Store&) = delete;

  int stages() const;
  char* fixed(int card) const;  // rings and histories of seat 0; seat s lies s * fixed_bytes further on
  char* far(int card) const;    // its lines of keys and values; seat s lies s times all of them further on

  void post(Mail& order);
  // Two places on a stage's cards hold marks until they are in host memory. False: both are taken. On the way through a prompt nothing is lost by leaving a mark out, at a
  // turn's end try again.
  int free_places(int stage) const;
  bool reserve(Keep& keep, int stage);
  // The launch itself, in the form in which the runner launches everything: snap(&keep.snapped[card], queue) on the card the thread is bound to. Copies the seat's rings and
  // histories as they are at this point of the queue. Returns the CUDA error code.
  static int snap(void* snapped, void* queue);
  // The way from this stage's cards to the host is wanted for something that a turn waits for: no further piece of a copy out begins there until it is free again. Any thread may say so.
  void give_way(int stage, bool wanted);

  const char* fault() const;  // null while all is well; otherwise what went wrong first. There is no way back

 private:
  std::unique_ptr<Keeper> keeper_;
};

// Is a mark at the end of the chunk that reads places `from` to `to` - 1 worth its memory? At a prompt's end and at an answer's end always; on the way every 16,384 tokens, and
// at the last chunk's end before a place where a later prompt is likely to part (`place`: what the turn names, and `common` of its Bring): that mark `stays`.
inline bool on_the_grid(int32_t from, int32_t to) { return to / 16384 > from / 16384; }
inline bool before_place(int32_t to, int32_t place, int32_t next_chunk) { return to <= place && place < to + next_chunk; }
}  // namespace ink::store
