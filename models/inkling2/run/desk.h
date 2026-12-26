// SPDX-License-Identifier: Apache-2.0
// The core: news in, orders out. It knows turns, seats, chains and queues (README.md has their states), and neither a clock nor a thread nor a card: whoever calls it says what
// time it is. The same object runs on the real cards and in the tests that play the cards.
#pragma once
#include <array>
#include <bitset>
#include <cstdint>
#include <deque>
#include <list>
#include <optional>
#include <string>
#include <variant>
#include <vector>

#include "inkling2_abi.h"
#include "guesses.h"
#include "keeper.h"
#include "rows.h"
#include "seats.h"
#include "tally.h"

namespace ink::run {
using Time = int64_t;  // nanoseconds, from any beginning

constexpr int InLine = 2;    // graphs launched and not ended, a queue
constexpr int Places = 4;    // landing places between two boards
constexpr int Flights = 32;  // rounds that may be under way at once, more than Places and InLine allow
constexpr int MostPieces = 256;

// A piece of a chunk: a recorded graph on each card of a stage. Pieces of one queue start in the order of the chunk's list. What else must have ended before is named:
// the piece of that name in this chunk (back 0) or in the one or two before it, whose memory is used again.
struct Need {
  int32_t name, back;  // name -1: nothing
};
struct Piece {
  int32_t stage, queue;
  int32_t last_only;  // 1: only in the last chunk of a prompt (the choice of the first token)
  int32_t name;       // 0 to 63, the same in the lists of all sizes; -1: nobody waits for it
  Need need[3];
};

struct Plan {
  int32_t seats;           // conversations the cards have memory for
  int32_t at_once;         // turns worked on at the same time, at most `seats`
  int32_t longest;         // tokens of a conversation, prompt and answer
  int32_t marks;           // 1: the keeper takes marks (keeper.h)
  int32_t grid, least;     // on the way through a prompt: a mark every so many tokens; none that lies nearer to the one before
  int32_t more;            // memory is asked for in steps of so many places, while an eighth of it is left
  int32_t brief;           // a prompt of which at most so many tokens are new goes through the stages in rounds (Telling); 0: none does
  int32_t brief_rows;      // tokens of such a round
  int32_t rows[Sizes];     // of a chunk; 0: no such size
  std::vector<Piece> pieces[Sizes];
  Table table;
  Time patience;           // a round or a graph that takes longer is a fault; longer than the kernels' own limit
  Opener openers[Openers];    // for the counts of the guesses (tally.h): by which tokens the kinds of text are told apart,
  float sure_from[Boxes - 1];  // and where the boxes of the drafter's own chance begin, growing; the first one begins at 0
};

// What a turn asks for. Made in the caller's thread, with room for the whole answer, so that nothing is allocated later.
struct Ask {
  Turn turn;
  std::vector<Token> text;  // the prompt; the answer grows behind it
  std::vector<int32_t> marks;  // places in it, ascending, where a later prompt is likely to part from it
  Copied copied;
  Ways how;
  std::vector<Token> stop;
  int32_t longest;  // tokens of the answer
  Text writes;      // what stands behind the text
};

enum class End : int32_t { None = 0, Stop = 1, Length = 2, Cancelled = 3 };

// Orders, to be carried out in the order they are given.
struct Start { Round round; Turn turn; float sure[Rows]; bool given; };  // write it into the ring of starts. For the diary, sure: how likely the guess is held to be right that each row is asked about;
                                                                        // given: it holds tokens of a prompt
struct Feed { Round head; Ways how; const Token* token; Turn turn; };  // write it into the ring of chunks; `token` is good until the next news
constexpr int32_t ARound = -1, AMark = -2, AnOpening = -3;       // in place of a chunk's size
struct Lives { int32_t seat; uint32_t chain; };                    // tell stage B: this chain lives in that seat now, so rounds of older ones that it has not begun need not be carried out
struct Asks { int32_t seat; Wish wish; Turn turn; };               // tell stage C: a further block for this chain (inkling2_abi.h, Wish). It stands before the start that leaves so few guesses unsent
struct Open { int32_t seat; uint32_t chain; Ways how; };           // for stage C, where otherwise a prompt's last chunk says it: this chain begins in that seat, and its turn chooses tokens so. The launch follows
struct Go { int32_t stage, queue, size, piece; uint32_t number; };  // launch on the stage's cards: a round, the mark `piece`, the opening of seat `piece`, or a piece; `number` counts the launches of this queue
struct Say { Turn turn; int32_t count; Token token[Rows]; End end; int32_t remembered; };
// To the keeper (keeper.h). `token` is good until the next news.
struct Fetch { Turn turn; const Token* token; int32_t count, places; };           // answered by `fetched`
struct Save { int32_t mark, seat; const Token* token; int32_t at; bool stays; };  // its three launches follow, one a stage
struct Widen { int32_t seat, places; };                                           // answered by `widened`
struct LetGo { int32_t seat; std::vector<Token> text; int32_t high; };
struct GiveWay { int32_t stage; bool wanted; };                                   // wanted: a chunk's last layers run on this stage, and then its state leaves for the host
using Order = std::variant<Start, Feed, Lives, Asks, Open, Go, Say, Fetch, Save, Widen, LetGo, GiveWay>;

struct Fault {
  std::string what;
  int32_t stage = -1;  // -1: not a stage's
  uint32_t step = 0;   // 0: not a round's
};

class Desk {
 public:
  explicit Desk(Plan plan);

  // News. Each call may give orders. Verdicts come in the order of their steps, and all verdicts that are there are told before an answer to a chunk or a block.
  void submit(Time now, Ask&& ask);
  void cancel(Time now, Turn turn);
  void verdict(Time now, const Verdict& v);
  void first(Time now, const Verdict& v);
  void block(Time now, const Block& b);
  void ended(Time now, int stage, int queue);  // the oldest graph in this line has ended on all four cards
  void fetched(Time now, Turn turn, const Brought& b);
  void widened(Time now, int32_t seat, bool done);
  void marks(Time now, int32_t free);          // the keeper has so many places for marks
  void look(Time now);                         // nothing new: is something late?
  void close(Time now);                        // no more work: a start for a graph that waits, nothing else
  void give_up(Time now, std::string what, int stage = -1, uint32_t step = 0);  // the caller has found a fault: nothing is launched any more

  std::vector<Order>& orders() { return orders_; }
  const std::optional<Fault>& fault() const { return fault_; }
  bool idle() const { return turns_.empty() && !busy(); }
  bool busy() const;                                // something is launched that has not ended, or a seat is on its way back to the keeper
  bool wants_marks() const { return plan_.marks; }
  uint32_t judged() const { return judged_; }       // the last round whose verdict was told
  uint32_t answered() const { return answered_; }   // the last chunk whose answer was told
  uint32_t next_answer() const;                     // the number of the next chunk that will be answered; 0: none
  Awaited waits_for_block(int seat) const;          // what this seat's turn still waits for
  size_t in_line(int stage, int queue) const { return line_[stage][queue].size(); }
  uint32_t oldest(int stage, int queue) const { return line_[stage][queue].front().number; }
  uint32_t next_to_end(int stage) const { return ended_[stage] + 1; }  // the oldest round that has not come out of this stage
  std::array<int, 3> count() const;                 // turns that wait, read, write
  const Seat& seat(int32_t i) const { return seats_[i]; }
  const Tally& tally() const { return tally_; }     // any thread may read it at any time

 private:
  struct Chain {
    uint32_t number;
    int32_t start;              // the place of its certain token
    int32_t sent;               // rows of places below this one have been sent
    int64_t since;              // since when it has had a certain token that is not sent
    int32_t named;              // guesses for places below this one are fixed: they were sent, or named as the next one
    bool closed = false;        // the last round said that the chain ends there
    bool own = false;           // the last round said: compare with the guess of your own block
    bool block_due = true;      // its first block, or a further one that was wished for, has not come
    Awaited due() const { return {number, sources.further() ? sources.base() : start - 1}; }
    std::vector<Guess> guess;   // for the places behind the text
    Sources sources;            // what drafter and copy say
  };
  struct Waiting {};
  struct Coming { bool gone = false; };  // the keeper was asked for a seat. gone: nobody wants the answer any more, but the seat still comes
  struct Reading { int32_t seat, next, chunks = 0; };  // next: the first token that is in no chunk yet; chunks: into so many the rest of this leg is cut (0: not decided)
  struct Telling {  // the few new tokens of its prompt go through the stages in rounds, as one chain that begins with the first of them, at `start`
    int32_t seat, start;
    int32_t sent, judged;  // rows of places below these have been sent, and have had their verdict
    Time since;            // when it began
    uint32_t round = 0;    // the last one that was sent
  };
  struct Writing { int32_t seat; Chain chain; };
  struct Talk {
    Ask ask;
    int32_t kept = 0, answer = 0;                   // tokens remembered; tokens of the answer so far
    int32_t marked = 0;                             // the last mark in its text, or where it went on
    std::variant<Waiting, Coming, Reading, Telling, Writing> is;
    int32_t left() const { return ask.longest - answer; }
    bool sends() const { return std::holds_alternative<Telling>(is) || std::holds_alternative<Writing>(is); }  // rounds
  };
  struct Behind { uint32_t chunk = 0, round = 0; };  // 0: whatever is there
  struct Mark {        // on its way to the keeper
    int32_t number, seat, at;
    bool stays, told;  // told: the keeper has the order, and a place for it
    Behind behind;     // it is launched right behind this one on every stage
    std::bitset<Stages> launched, ended;
  };
  struct Flight {
    Round round;
    Turn turn;
    bool given;         // it holds tokens of a prompt, and no guesses
    Time since;
    Awaited owes;       // when its graph has ended on stage C this block must have come, if its chain still lives: the first one of a chain that began with its verdict, or one wished for with its start
    Time left[Stages];  // when it left each stage; 0: it has not
  };
  struct Reads {                                    // a chunk under way
    uint32_t number;
    Round head;
    int32_t size;
    bool last, answered;        // last: of its prompt
    Turn turn;
    std::bitset<MostPieces> launched, ended;
    uint64_t names = 0;         // of the pieces that have ended
    bool done(const std::vector<Piece>& pieces) const;
  };
  struct Item { uint32_t number; int32_t size, piece; uint32_t of; Time since; };  // of: the step, the chunk or the mark

  struct Next { Reads* chunk = nullptr; int32_t piece = -1; };
  struct Short { Talk* talk = nullptr; int32_t left = 0, rows = 0, size = 0; };  // left: to be read of its prompt; rows of its next chunk, and the recorded size that holds them

  void decide(Time now);
  bool ask_for_seats();
  bool ask_for_memory();
  bool give_back();
  bool tell_marks();
  bool end_one_that_is_stuck();
  bool start_next(Time now);
  bool launch_first(Time now);             // on stage A
  bool launch_later(Time now, int stage);  // on B and C
  bool reads_next(int stage, bool last_only) const;
  bool launch_copies(Time now, int stage, int queue);
  bool launch_mark(Time now, int stage);
  Mark* next_mark(int stage);
  bool launch_opening(Time now);
  bool opens(int32_t seat) const;
  bool hands_on(int stage) const;
  bool launch(Time now, int stage, int queue, int32_t size, int32_t piece, uint32_t of);

  Choice choose(Time now);
  Writer writer(Time now, const Talk& t, const Chain& c) const;
  Writer teller(const Talk& t, const Telling& w) const;
  float until_verdict(Time now, uint32_t step) const;
  void start(Time now, Talk* t, int32_t rows);
  void tells_on(Talk& t, Telling& w, int32_t rows, Start& s);
  const Pace& pace() const;
  void lives(int32_t seat, uint32_t chain);
  bool take(Talk& t, const Token* token, int32_t n, bool over);
  bool is_brief(const Talk& t, int32_t at) const;
  void begin_to_tell(Time now, Talk& t, int32_t seat, int32_t at);
  void begin_to_write(Time now, Talk& t, int32_t seat, Token first);
  void begin_chain(Time now, Talk& t, uint32_t number);
  void guess_on(const Talk& t, Chain& c) const;

  bool can_begin() const;
  bool may_start(const Piece& p, uint32_t chunk) const;
  bool wants_piece();
  Short shortest();
  void begin_chunk();
  Next next_piece(int stage, int queue);
  int32_t leg(const Talk& t, const Reading& r) const;

  void mark(Talk& t, int32_t seat, int32_t at, bool stays, Behind behind, bool last);
  void leave(Talk& t, bool over = false);
  void rest(int32_t seat, Talk& t, int32_t fed, uint32_t chunk);
  bool stuck(const Talk& t) const;
  Talk* find(Turn turn);
  bool writes() const;
  bool telling(int stage) const;
  bool runs(int stage, uint32_t round) const;
  void fail(std::string what, int stage = -1, uint32_t step = 0);

  using Pieces = std::bitset<MostPieces>;
  Plan plan_;
  std::array<std::array<Pieces, Stages>, Sizes> works_{}, copies_{};  // of a chunk's pieces, by its size: the ones in a stage's first queue, and in its others
  std::vector<Seat> seats_;
  std::list<Talk> turns_;                             // in the order of their coming
  std::array<Flight, Flights> flight_{};
  uint32_t started_ = 0, judged_ = 0;                 // rounds
  std::array<uint32_t, Stages> launched_{}, ended_{}; // rounds, a stage
  std::array<int32_t, Stages> passed_{};              // rounds with rows that a stage has been given since its last piece of a chunk
  std::array<std::array<std::deque<Item>, Queues>, Stages> line_;
  std::array<std::array<uint32_t, Queues>, Stages> launches_{};
  std::deque<Reads> chunks_;
  std::deque<Mark> marks_;                            // in the order of their places in each seat
  std::deque<Open> openings_;                         // that are not launched yet
  int32_t mark_ = 0, free_marks_ = 0;                 // marks so far; places the keeper has for more
  uint32_t chunk_ = 0, answered_ = 0;
  std::vector<Writer> writers_;
  std::vector<Talk*> who_;
  std::vector<Order> orders_;
  std::vector<Say> said_;
  std::optional<Fault> fault_;
  Tally tally_;
  std::bitset<Stages> way_;                           // the keeper gives way there
  bool closing_ = false;
  int32_t most_ = 0;                                  // rows of the largest chunk
};
}  // namespace ink::run
