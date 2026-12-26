// SPDX-License-Identifier: Apache-2.0
// The store's threads. One keeps the books and decides; one puts card memory under seats, for all cards one after the other, because the driver does that worse for several
// at once; two a card copy, one out and one in. They talk by mail: whoever has done his part of a job sends the word to the books, and only the books' thread changes them.
//
// BREAK 10 and up: builds spoiled on purpose, which play/cards.cu must catch. 10 a slice that begins inside a group of places is copied from the next group on; 11 one page is
// not brought in; 12, 14 see mark.cu; 13 a mark is taken one position too early; 15 pages are copied out before the rows are written; 16 a page is brought in before it has
// arrived in host memory; 17 a turn begins while the seat's last mark is still on its way; 19 a new text finds the histories of the one before; 20 a chat's last page is believed whole in the seat where it was written; 21 the store's
// kernel comes to a card only with the first mark; 23 copies out give way to nobody; 24 a store that is taken down waits for a way that nobody will free any more; 25 the store begins before its memory
// on the host is pinned; 26 rows that move to another seat keep what lay in them. 8, 9, 18 and 22 see choice.h, 27 lines.h. 29 all pin at once; 30 nobody rests.
#include "store.h"

#include <cuda.h>
#include <semaphore.h>
#include <sys/mman.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <list>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "choice.h"
#include "ground.h"
#include "mark.h"

namespace ink::store {
namespace {
constexpr int64_t Command = int64_t{256} << 10;  // bytes of a mark that the copy engine is given at once. Of a page it is given one line at once, no more than that
constexpr int64_t Pinned = int64_t{64} << 20;    // at most so many are pinned in one call: the driver serves nobody else meanwhile, some 40 ms with twelve cards at work
constexpr int64_t Mapped = int64_t{2} << 20, HostPage = 4096;  // the least that can be put behind an address on a card, and the least that can be pinned
std::vector<LineC> lines_of(const StageC& s) { return {s.line, s.line + s.lines}; }
int64_t unit_bytes(const StageC& s) {  // of host memory: a page of all lines. A stage without lines keeps marks only
  int64_t bytes = 0;
  for (const LineC& l : lines_of(s)) bytes += l.page();
  return bytes ? bytes : Command;
}

[[noreturn]] void fail(const std::string& what) { throw std::runtime_error("store: " + what); }
void check(int code, const char* call, int line) {
  if (code) fail(std::string(call) + " gives " + std::to_string(code) + " (line " + std::to_string(line) + ")");
}
#define OK(x) check(static_cast<int>(x), #x, __LINE__)

double seconds() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

// The first thing that went wrong, for whoever looks.
class Word {
 public:
  void say(const std::string& what) {
    auto* s = new std::string(what);  // read by other threads for as long as the program runs
    const char* none = nullptr;
    if (!said_.compare_exchange_strong(none, s->c_str(), std::memory_order_release)) delete s;
  }
  const char* get() const { return said_.load(std::memory_order_acquire); }

 private:
  std::atomic<const char*> said_{nullptr};
};

// Mail for the books' thread. Putting some in takes no lock.
class Box {
 public:
  Box() { sem_init(&some_, 0, 0); }
  ~Box() { sem_destroy(&some_); }
  void put(Mail& m) {
    m.next = top_.load(std::memory_order_relaxed);
    while (!top_.compare_exchange_weak(m.next, &m, std::memory_order_release, std::memory_order_relaxed)) {}
    sem_post(&some_);
  }
  // Sleeps until there is some; all of it, the oldest first.
  Mail* take() {
    Mail* m = nullptr;
    while (!m) {
      while (sem_wait(&some_) == -1 && errno == EINTR) {}
      m = top_.exchange(nullptr, std::memory_order_acquire);
    }
    Mail* first = nullptr;
    while (m) {
      Mail* const next = m->next;
      m->next = first, first = m, m = next;
    }
    return first;
  }

 private:
  std::atomic<Mail*> top_{nullptr};
  sem_t some_;
};

// A job that several hands do a part of. The last one sends the word; the job lives until that is read.
struct Share {
  std::atomic<int> left{0};
  Mail* then = nullptr;
  void done(Box& box) {
    if (left.fetch_sub(1, std::memory_order_acq_rel) == 1) box.put(*then);
  }
};

template <class Job>
class Line {  // jobs for one thread
 public:
  void put(const Job* job) {
    {
      std::lock_guard<std::mutex> l(m_);
      jobs_.push_back(job);
    }
    some_.notify_one();
  }
  const Job* take() {  // null: no more will come
    std::unique_lock<std::mutex> l(m_);
    some_.wait(l, [&] { return !jobs_.empty(); });
    const Job* job = jobs_.front();
    jobs_.pop_front();
    return job;
  }

 private:
  std::mutex m_;
  std::condition_variable some_;
  std::deque<const Job*> jobs_;
};

struct Slice {  // positions from .. to - 1 of a page of the text, in one unit of host memory, line behind line
  int32_t page, from, to, unit;
};
struct Out {  // for the four cards of a stage
  int32_t seat = 0, aside = -1;
  std::vector<int32_t> mark;  // units; none: the mark is not wanted
  std::vector<Slice> pages;
  mutable Share share;
};
enum class Near { AsItIs, Empty, FromMark };  // what happens to the rings and histories
struct In {
  int32_t seat = 0, at = 0;
  Near near = Near::AsItIs;
  std::vector<int32_t> mark;
  std::vector<Slice> pages;
  mutable Share share;
};
struct Lay {  // for the thread that puts memory under seats
  std::vector<Ground::Move> moves;
  Mail* then = nullptr;
};

// Never more than two pieces in the driver's line: it does not fill, so nobody who launches on this card has to wait for it.
class Flow {
 public:
  explicit Flow(const std::atomic<bool>* wanted = nullptr) : wanted_(wanted) {}
  void open() {
    OK(cudaStreamCreateWithFlags(&queue, cudaStreamNonBlocking));
    for (auto& e : event_) OK(cudaEventCreateWithFlags(&e, cudaEventBlockingSync | cudaEventDisableTiming));
  }
  // Before a piece: not while others want the way. Four cards share one road to the host, 5 to 6 GB/s, and a mark with its pages holds it for some 14 ms: a chunk's state that comes behind it has to
  // wait so long (MEASURED), and with it the board that is to go on.
  void begin() const {
    while (wanted_ && wanted_->load(std::memory_order_acquire) && BREAK != 23) std::this_thread::sleep_for(std::chrono::microseconds(100));
  }
  void piece() {
    OK(cudaEventRecord(event_[n_ % 2], queue));
    if (n_++) OK(cudaEventSynchronize(event_[n_ % 2]));
  }
  void finish() {
    if (n_) OK(cudaEventSynchronize(event_[(n_ - 1) % 2]));
  }
  cudaStream_t queue = nullptr;

 private:
  const std::atomic<bool>* const wanted_;  // null: nobody else ever does
  cudaEvent_t event_[2]{};
  uint64_t n_ = 0;
};

// Everything of one card.
class Card {
 public:
  Card(const PlanC& plan, int number_, const std::atomic<bool>& wanted)
      : device(plan.device[number_]), number(number_), stage_(plan.stage[number_ / Board]), unit_(unit_bytes(stage_)), seats_(plan.seats), mark_(mark_bytes(stage_)), out_(&wanted) {
    int64_t in_page = 0;
    for (const LineC& l : lines_of(stage_)) {
      line_.push_back({l, l.upto(plan.longest), seat_bytes_, in_page});
      seat_bytes_ += line_.back().step, in_page += l.page();
    }
  }
  Card(const Card&) = delete;
  Card& operator=(const Card&) = delete;

  // In a thread of its own, so that all cards do this at the same time.
  void make(Host& host) {
    OK(cudaSetDevice(device));
    host_ = host.of(number);
    const int64_t fixed = seats_ * stage_.fixed_bytes;
    OK(cudaMalloc(&fixed_, fixed));
    OK(cudaMemset(fixed_, 0, fixed));
    OK(cudaMalloc(&aside_[0], (Asides + 1) * mark_));
    for (int a = 1; a <= Asides; ++a) aside_[a] = aside_[0] + a * mark_;  // the last one is where a mark lands on its way in
    table_ = mark_table(stage_);
    if (!table_.tiles) fail("no memory for the table of rings");
    out_.open(), in_.open();
    OK(cudaStreamCreateWithFlags(&laying_, cudaStreamNonBlocking));
    // The code of a kernel comes to a card at its first launch and waits there until nothing runs any more; the model's kernels wait for other cards'. So that launch is now.
    if (BREAK != 21) OK(mark_clear(table_, fixed_, in_.queue)), OK(cudaStreamSynchronize(in_.queue));
    for (auto& e : snapped) OK(cudaEventCreateWithFlags(&e, cudaEventBlockingSync | cudaEventDisableTiming));
    who_.location.type = CU_MEM_LOCATION_TYPE_DEVICE, who_.location.id = device, who_.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    if (seat_bytes_) OK(cuMemAddressReserve(&far_, seats_ * seat_bytes_, 0, 0, 0));
  }

  // Memory under places of seats: only the thread that lays it calls these.
  void create(int32_t rows) {
    CUmemAllocationProp p{};
    p.type = CU_MEM_ALLOCATION_TYPE_PINNED, p.location.type = CU_MEM_LOCATION_TYPE_DEVICE, p.location.id = device;
    for (int32_t row = 0; row < rows; ++row)
      for (const Stretch& l : line_) {
        CUmemGenericAllocationHandle h;
        OK(cuMemCreate(&h, l.of.piece, &p, 0));
        piece_.push_back(h);
      }
  }
  // Where one line needs a row more than another for the longest chat, the other's piece of that row lies nowhere (`reaches`).
  void lay(const Ground::Move& m) {
    for (size_t i = 0; i < line_.size(); ++i) {
      const Stretch& l = line_[i];
      if (m.from_seat >= 0 && l.reaches(m.from_place)) OK(cuMemUnmap(at(m.from_seat, l) + m.from_place * l.of.piece, l.of.piece));
      if (!l.reaches(m.place)) continue;
      OK(cuMemMap(at(m.seat, l) + m.place * l.of.piece, l.of.piece, 0, piece_[size_t(m.row) * line_.size() + i], 0));
      OK(cuMemSetAccess(at(m.seat, l) + m.place * l.of.piece, l.of.piece, &who_, 1));
    }
  }
  // What a kernel sees behind a chat's last row must be numbers a key can have: it takes 65,504 from their scores, which puts out any such number, but neither NaN nor one that is much too large.
  // Memory from the driver may hold anything. A piece that comes from another seat is as bad if it gets another number there: in 8 bits it is no whole number of groups, so the groups begin
  // elsewhere in it, and codes stand where scales are read. A piece that keeps its number holds what it is read as.
  void clear(const std::vector<Ground::Move>& moves) {
    OK(cudaSetDevice(device));
    for (const Ground::Move& m : moves)
      for (const Stretch& l : line_)
        if (l.reaches(m.place) && !(m.from_seat >= 0 && l.of.alike(m.from_place, m.place))) OK(cudaMemsetAsync(reinterpret_cast<void*>(at(m.seat, l) + m.place * l.of.piece), 0, l.of.piece, laying_));
  }
  void cleared() const { OK(cudaSetDevice(device)), OK(cudaStreamSynchronize(laying_)); }

  // In the thread of whoever launches.
  int pack(int32_t seat, int32_t at, int aside, cudaStream_t queue) {
    const int code = mark_pack(table_, fixed_ + seat * stage_.fixed_bytes, aside_[aside], at - (BREAK == 13), queue);
    return code ? code : cudaEventRecord(snapped[aside], queue);
  }

  // In the card's two threads of copying.
  void copy(const Out& job) {
    if (BREAK != 15) OK(cudaEventSynchronize(snapped[job.aside]));
    copy_mark(job.mark, aside_[job.aside], out_, false);
    for (const Slice& s : job.pages) copy_page(job.seat, s, out_, false);
    out_.finish();
    if (BREAK == 15) OK(cudaEventSynchronize(snapped[job.aside]));
  }
  void copy(const In& job) {
    for (const Slice& s : job.pages)
      if (BREAK != 11 || &s != &job.pages[job.pages.size() / 2]) copy_page(job.seat, s, in_, true);
    char* const seat = fixed_ + job.seat * stage_.fixed_bytes;
    if (job.near == Near::FromMark) {
      copy_mark(job.mark, aside_[Asides], in_, true);
      OK(mark_unpack(table_, seat, aside_[Asides], job.at, in_.queue));
      in_.piece();
    } else if (job.near == Near::Empty) {
      if (BREAK != 19) OK(mark_clear(table_, seat, in_.queue));
      in_.piece();
    }
    in_.finish();
  }

  void free_all() {
    OK(cudaSetDevice(device));
    OK(cudaDeviceSynchronize());
    OK(cudaFree(fixed_)), OK(cudaFree(aside_[0])), OK(cudaFree(table_.rings));
    for (auto e : snapped) OK(cudaEventDestroy(e));
  }
  void take_away(const std::vector<Ground::Move>& laid) {
    for (const Ground::Move& m : laid)
      for (const Stretch& l : line_)
        if (l.reaches(m.place)) OK(cuMemUnmap(at(m.seat, l) + m.place * l.of.piece, l.of.piece));
    for (auto h : piece_) OK(cuMemRelease(h));
    if (seat_bytes_) OK(cuMemAddressFree(far_, seats_ * seat_bytes_));
  }

  char* fixed() const { return fixed_; }
  char* far() const { return reinterpret_cast<char*>(far_); }

  const int device, number;
  cudaEvent_t snapped[Asides]{};
  Line<Out> outs;
  Line<In> ins;

 private:
  struct Stretch {  // a line in this card's addresses
    LineC of;
    int64_t step, in_seat, in_page;  // bytes of its addresses in a seat; where they begin; where its part of a page of host memory begins
    bool reaches(int32_t piece) const { return piece * of.piece < step; }
  };
  CUdeviceptr at(int32_t seat, const Stretch& l) const { return far_ + seat * seat_bytes_ + l.in_seat; }
  // Whole groups of places. A place that shares its group with the slice's first one was copied before: it is written once more, as the seat has it. What shares one with the last is not
  // written yet, here or there, and whoever writes it writes all of its bytes.
  void copy_page(int32_t seat, const Slice& s, Flow& flow, bool to_card) {
    flow.begin();
    for (const Stretch& l : line_) {
      const int64_t from = BREAK == 10 ? l.of.upto(s.from) : l.of.from(s.from), bytes = l.of.upto(s.to) - from;
      void* const card = reinterpret_cast<void*>(at(seat, l) + s.page * l.of.page() + from);
      char* const host = host_ + s.unit * unit_ + l.in_page + from;
      if (to_card) OK(cudaMemcpyAsync(card, host, bytes, cudaMemcpyHostToDevice, flow.queue));
      else OK(cudaMemcpyAsync(host, card, bytes, cudaMemcpyDeviceToHost, flow.queue));
    }
    flow.piece();
  }
  void copy_mark(const std::vector<int32_t>& units, char* card, Flow& flow, bool to_card) {
    int n = 0;
    for (int64_t at = 0, bytes; at < (units.empty() ? 0 : mark_); at += bytes) {
      if (n % 16 == 0) flow.begin();
      bytes = std::min({Command, mark_ - at, unit_ - at % unit_});
      char* const host = host_ + units[size_t(at / unit_)] * unit_ + at % unit_;
      if (to_card) OK(cudaMemcpyAsync(card + at, host, bytes, cudaMemcpyHostToDevice, flow.queue));
      else OK(cudaMemcpyAsync(host, card + at, bytes, cudaMemcpyDeviceToHost, flow.queue));
      if (++n % 16 == 0) flow.piece();
    }
    flow.piece();
  }

  const StageC stage_;  // its rings and lines are the caller's, and gone when the store stands
  const int64_t unit_, seats_, mark_;
  std::vector<Stretch> line_;
  int64_t seat_bytes_ = 0;  // of all lines' addresses in a seat
  MarkTable table_;
  char *fixed_ = nullptr, *aside_[Asides + 1]{}, *host_ = nullptr;
  CUdeviceptr far_ = 0;
  CUmemAccessDesc who_{};
  std::vector<CUmemGenericAllocationHandle> piece_;  // row by row, line by line
  Flow out_, in_;
  cudaStream_t laying_ = nullptr;  // of the thread that puts memory under seats
};
}  // namespace

// ---- memory of the host: a part a card, each in the hands of one thread

// Whoever pins has the driver for himself, and threads that take turns at it let nobody between them: beside 96 GiB the first stage's weights waited 59 s for their room, all the time it took (MEASURED on twelve cards,
// 2026-12-26). So one thread pins at a time, a small piece, and leaves the driver alone for half as long as that took: a loader that gives the cards 2 GB/s runs as if nobody pinned
// (MEASURED on one card). Once somebody waits for the memory nobody rests.
struct Host::Turn {
  std::mutex one;
  std::atomic<bool> wanted{false};
};

struct Host::Part {
  Part(int device_, int64_t bytes_, int64_t piece_) : device(device_), bytes(bytes_), piece(piece_) {}
  void lay(const std::atomic<bool>& stop, Turn& turn) {
    OK(cudaSetDevice(device));
    void* const m = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (m == MAP_FAILED) fail("no host memory: " + std::string(std::strerror(errno)));
    at = static_cast<char*>(m);
    for (int64_t n; pinned < bytes && !stop.load(std::memory_order_relaxed); pinned += n) {
      n = std::min(piece, bytes - pinned);
      std::memset(at + pinned, 0, n);  // in small pages. Large ones (madvise) the kernel puts together while we wait, and with memory full of files 24 GiB took it 63 s; copies are as quick (measure/host.cu)
      std::unique_lock<std::mutex> mine(turn.one, std::defer_lock);
      if (BREAK != 29) mine.lock();
      const double began = seconds();
      OK(cudaHostRegister(at + pinned, n, cudaHostRegisterDefault));
      if (BREAK != 30 && !turn.wanted.load(std::memory_order_relaxed)) std::this_thread::sleep_for(std::chrono::duration<double>((seconds() - began) / 2));
    }
  }
  void back() {  // nobody uses it any more; what the driver says now changes nothing for anybody
    if (thread.joinable()) thread.join();
    if (!at) return;
    cudaSetDevice(device);
    for (int64_t i = 0; i < pinned; i += piece) cudaHostUnregister(at + i);
    munmap(at, bytes);
  }

  const int device;
  const int64_t bytes, piece;
  char* at = nullptr;
  int64_t pinned = 0;  // from its beginning on
  std::string why;     // what went wrong
  std::thread thread;
};

// ---- the books' thread

class Keeper {
 public:
  Keeper(const PlanC& plan, std::unique_ptr<Host> host);
  ~Keeper();

  // Mail
  void bring(Bring& b) { waiting_.push_back(&b), look(); }
  void grow(Grow& g);
  void keep(Keep& k);
  void snapped(Keep::Snapped& s);
  void let_go(LetGo& l);

  Box box;
  Word fault;
  std::unique_ptr<Host> host;  // before the cards: they lie in it
  std::vector<std::unique_ptr<Card>> card;
  std::atomic<bool> aside_taken[MostStages][Asides]{};
  std::atomic<bool> way_wanted[MostStages]{};
  bool stop = false;
  const int stages;

 private:
  struct Seat {  // of a turn, beside what stands in it (Rest, held from Bring to the end of LetGo)
    int32_t chat = 0;
    int saving = 0;  // marks that are not in host memory yet
    int laying = 0;  // Grow orders under way
    LetGo* leaving = nullptr;
  };
  struct Saving {  // a Keep under way
    Keeper* keeper;
    Keep* order;
    struct Filled { int32_t number, upto; Held page; };
    std::vector<Filled> pages;  // that this mark fills, or fills up
    Held mark;
    bool refused = false;
    int left;
    Out out[MostStages];
    struct Saved final : Mail {
      Saving* saving = nullptr;
      int stage = 0;
      void open(Keeper& k) override { k.saved(*saving, stage); }
    } done[MostStages];
  };
  struct Bringing {  // a Bring that has begun. The chat it opened holds what is copied, and a chat at work stays
    Bring* order;
    Lay lay;
    In in[MostStages];
    int left;
    struct Laid final : Mail {
      Bringing* bringing = nullptr;
      void open(Keeper& k) override { k.laid(*bringing); }
    } laid;
    struct Brought final : Mail {
      Bringing* bringing = nullptr;
      int stage = 0;
      void open(Keeper& k) override { k.brought(*bringing, stage); }
    } done[MostStages];
  };
  struct Growing {
    Grow* order;
    Lay lay;
    struct Laid final : Mail {
      Growing* growing = nullptr;
      void open(Keeper& k) override { k.grown(*growing); }
    } laid;
  };

  void look();
  bool begin(Bring& b);
  void saved(Saving& s, int stage);
  void laid(Bringing& b);
  void brought(Bringing& b, int stage);
  void grown(Growing& g);
  void leave(int32_t seat);
  std::vector<int32_t> free_seats() const;
  void lost(const std::vector<Ground::Move>& moves);

  const PlanC plan_;
  const Rows rows_;
  const int32_t back_;  // so many rows behind a place leave the rows before it that a next one needs
  Kept kept_;
  Ground ground_;
  Worth worth_;
  std::vector<Seat> seats_;
  std::vector<Rest> rest_;
  std::vector<Bring*> waiting_;  // in the order of their coming
  std::list<Saving> saving_;
  std::list<Bringing> bringing_;
  std::list<Growing> growing_;
  Line<Lay> lays_;
  std::vector<std::thread> threads_;
};

void Bring::open(Keeper& k) { k.bring(*this); }
void Grow::open(Keeper& k) { k.grow(*this); }
void Keep::open(Keeper& k) { k.keep(*this); }
void Keep::Snapped::open(Keeper& k) { k.snapped(*this); }
void LetGo::open(Keeper& k) { k.let_go(*this); }

namespace {
struct Stop final : Mail {
  void open(Keeper& k) override { k.stop = true; }
};
Need units_of_page(const PlanC& p) {
  Need n{};
  for (int s = 0; s < p.stages; ++s) n[s] = p.stage[s].lines > 0;
  return n;
}
Need units_of_mark(const PlanC& p) {
  Need n{};
  for (int s = 0; s < p.stages; ++s) {
    const int64_t unit = unit_bytes(p.stage[s]);
    n[s] = int32_t((mark_bytes(p.stage[s]) + unit - 1) / unit);
    if (n[s] > MostUnits) fail("a mark of stage " + std::to_string(s) + " needs " + std::to_string(n[s]) + " units, more than a frame has room for");
  }
  return n;
}
int32_t back_of(const PlanC& p) {
  int32_t least = p.longest;
  for (int s = 0; s < p.stages; ++s)
    for (int i = 0; i < p.stage[s].rings; ++i) least = std::min(least, p.stage[s].ring[i].rows - (p.stage[s].ring[i].keep - 1));  // a mark keeps one row more than a next one needs
  return least;
}
std::vector<int32_t> units(const PlanC& p) {
  std::vector<int32_t> n;
  for (int s = 0; s < p.stages; ++s) n.push_back(p.stage[s].units);
  return n;
}
Rows rows_of(const PlanC& p) {
  std::vector<LineC> all;
  for (int s = 0; s < p.stages; ++s)
    for (const LineC& l : lines_of(p.stage[s])) all.push_back(l);
  return {all, p.longest};
}
const PlanC& sound(const PlanC& p) {
  if (p.stages < 1 || p.stages > MostStages || p.seats < 1 || p.rows < 1 || p.longest < 1 || p.seconds_a_token <= 0) fail("a plan without stages, seats, rows, places or a price");
  for (int s = 0; s < p.stages; ++s) {
    const StageC& st = p.stage[s];
    if (st.lines < 0 || (st.lines && !st.line) || st.rings < 1 || !st.ring || st.units < 1 || st.fixed_bytes < 1) fail("stage " + std::to_string(s) + " of the plan");
    for (const LineC& l : lines_of(st))
      if (l.places < 1 || PageTokens % l.places || l.bytes < 1 || l.piece < 1 || l.piece % Mapped || p.longest % l.places || l.upto(p.longest) % l.piece)
        fail("a line of stage " + std::to_string(s) + ": " + std::to_string(l.places) + " places in " + std::to_string(l.bytes) + " bytes, pieces of " + std::to_string(l.piece) + ", for chats of " +
             std::to_string(p.longest));
    if (unit_bytes(st) % HostPage) fail("a page of stage " + std::to_string(s) + " has " + std::to_string(unit_bytes(st)) + " bytes, which cannot be pinned alone");
    for (int i = 0; i < st.rings; ++i) {
      const RingC& r = st.ring[i];
      if (r.at < 0 || r.at % 16 || r.row_bytes % 16 || r.row_bytes < 16 || r.keep < 1 || r.keep > r.rows || r.at + int64_t(r.rows) * r.row_bytes > st.fixed_bytes) fail("ring " + std::to_string(i) + " of stage " + std::to_string(s));
    }
  }
  if (const Rows r = rows_of(p); p.rows > int64_t{p.seats} * r.most()) fail("more memory than the seats have places");
  return p;
}
}  // namespace

Host::Host(const PlanC& plan) : turn_(std::make_unique<Turn>()) {
  for (int c = 0; c < sound(plan).stages * Board; ++c) {
    const StageC& stage = plan.stage[c / Board];
    part_.push_back(std::make_unique<Part>(plan.device[c], stage.units * unit_bytes(stage), Pinned / unit_bytes(stage) * unit_bytes(stage)));  // whole units in a piece, so that no copy lies in two
  }
  for (auto& part : part_)
    part->thread = std::thread([this, p = part.get()] {
      try {
        p->lay(stop_, *turn_);
      } catch (const std::exception& e) {
        p->why = e.what();
      }
    });
}
Host::~Host() {
  stop_.store(true, std::memory_order_relaxed), turn_->wanted.store(true, std::memory_order_relaxed);
  for (auto& p : part_) p->back();
}
char* Host::of(int card) {
  Part& p = *part_.at(size_t(card));
  turn_->wanted.store(true, std::memory_order_relaxed);
  if (BREAK != 25 && p.thread.joinable()) p.thread.join();
  if (!p.why.empty()) throw std::runtime_error(p.why);
  return p.at;
}

Keeper::Keeper(const PlanC& plan, std::unique_ptr<Host> host_)
    : host(std::move(host_)), stages(sound(plan).stages), plan_(plan), rows_(rows_of(plan)), back_(back_of(plan)), kept_(units(plan), units_of_page(plan), units_of_mark(plan)), ground_(plan.rows, plan.seats), seats_(plan.seats),
      rest_(plan.seats) {
  worth_.seconds_a_token = plan.seconds_a_token;
  OK(cuInit(0));
  for (int c = 0; c < stages * Board; ++c) card.push_back(std::make_unique<Card>(plan_, c, way_wanted[c / Board]));
  const auto everywhere = [&](auto f) {
    std::vector<std::thread> t;
    for (auto& c : card)
      t.emplace_back([&, f] {
        try {
          f(*c);
        } catch (const std::exception& e) {
          fault.say(e.what());
        }
      });
    for (auto& x : t) x.join();
    if (fault.get()) throw std::runtime_error(fault.get());
  };
  everywhere([&](Card& c) { c.make(*host); });
  const std::vector<Ground::Move> laid = ground_.laid();
  for (const Ground::Move& m : laid)
    if (m.place >= rows_.most()) fail("a seat would get more memory than it has places");
  for (auto& c : card) {
    c->create(plan_.rows);
    for (const Ground::Move& m : laid) c->lay(m);
  }
  everywhere([&](Card& c) { c.clear(laid), c.cleared(); });

  const auto run = [&](auto f) {
    threads_.emplace_back([this, f] {
      try {
        f();
      } catch (const std::exception& e) {
        fault.say(e.what());  // and this thread ends: what it had to do is never said to be done
      }
    });
  };
  run([this] {
    while (!stop)
      for (Mail* m = box.take(); m;) {
        Mail* const next = m->next;  // the order may be gone as soon as it is answered
        m->open(*this);
        m = next;
      }
  });
  run([this] {
    while (const Lay* job = lays_.take()) {
      for (const Ground::Move& m : job->moves)
        for (auto& c : card) c->lay(m);
      if (BREAK != 26)
        for (auto& c : card) c->clear(job->moves);  // on all cards at the same time
      for (auto& c : card) c->cleared();
      box.put(*job->then);
    }
  });
  for (auto& c : card) {
    run([this, &c = *c] {
      OK(cudaSetDevice(c.device));
      while (const Out* job = c.outs.take()) c.copy(*job), job->share.done(box);
    });
    run([this, &c = *c] {
      OK(cudaSetDevice(c.device));
      while (const In* job = c.ins.take()) c.copy(*job), job->share.done(box);
    });
  }
}

Keeper::~Keeper() {
  for (auto& wanted : way_wanted) wanted.store(BREAK == 24 && wanted.load(), std::memory_order_release);
  Stop end;
  box.put(end);
  threads_[0].join();
  lays_.put(nullptr);
  for (auto& c : card) c->outs.put(nullptr), c->ins.put(nullptr);
  for (size_t i = 1; i < threads_.size(); ++i) threads_[i].join();
  if (fault.get()) {
    host.release();  // the cards are in no state to be tidied up; the program ends
    return;
  }
  std::vector<Ground::Move> laid = ground_.laid();
  for (auto& c : card) c->free_all(), c->take_away(laid);
}

std::vector<int32_t> Keeper::free_seats() const {
  std::vector<int32_t> out;
  for (int32_t i = 0; i < int32_t(rest_.size()); ++i)
    if (!rest_[i].held) out.push_back(i);
  std::sort(out.begin(), out.end(), [&](int32_t a, int32_t b) { return rest_[a].used < rest_[b].used; });
  return out;
}
void Keeper::lost(const std::vector<Ground::Move>& moves) {
  for (const Ground::Move& m : moves) lose(rest_[m.from_seat], m.from_place, rows_.places(m.from_place));
}

// Something has changed: which turns can begin?
void Keeper::look() {
  for (size_t i = 0; i < waiting_.size();)
    if (begin(*waiting_[i])) waiting_.erase(waiting_.begin() + i);
    else ++i;
}

bool Keeper::begin(Bring& b) {
  if (b.count < 1 || std::max(b.places, b.count) > plan_.longest) fail("a turn of " + std::to_string(b.count) + " tokens with " + std::to_string(b.places) + " places");
  const Found f = kept_.find(b.tokens, b.count);
  for (int32_t i = 0; i < plan_.seats; ++i) {
    Rest& r = rest_[i];
    r.leaving = seats_[i].leaving ? seats_[i].saving + seats_[i].laying : 0, r.rows = ground_.under(i), r.places = rows_.places(r.rows);
  }
  const int32_t wanted = rows_.under(std::max(b.places, b.count));
  const Place p = choose(rest_, b.tokens, b.count, wanted, f, kept_.chat(f.chat), back_, seconds(), worth_);
  if (p.seat < 0) return false;
  Seat& s = seats_[p.seat];
  Rest& r = rest_[p.seat];
  if (r.held && BREAK != 17) return false;  // the best one, but not all of its last turn is saved

  // What the seat lacks: pages and the mark. All of it must have arrived in host memory.
  std::vector<int32_t> pages;
  const Chat* const from = p.warm ? nullptr : kept_.chat(f.chat);
  Held mark;
  if (from) {
    for (int32_t i = 0; i * PageTokens < f.at; ++i) {
      if (size_t(i) < r.holds.size() && r.holds[i] == from->pages[i]->serial) continue;
      if (from->pages[i]->filled < std::min(f.at - i * PageTokens, PageTokens) && BREAK != 16) return false;
      pages.push_back(i);
    }
    for (const Mark& m : from->marks)
      if (m.at == f.at) mark = m.frame;
    if (!mark->filled && BREAK != 16) return false;
  }

  const std::vector<int32_t> free = free_seats();
  std::optional<std::vector<Ground::Move>> moves = ground_.grow(p.seat, wanted, free);
  if (!moves) {
    if (free.size() < seats_.size()) return false;  // others will let go
    b.state.store(NoRoom, std::memory_order_release);
    return true;
  }
  lost(*moves);
  b.seat = p.seat, b.at = p.at, b.common = f.common, b.under = rows_.places(ground_.under(p.seat));
  bringing_.emplace_back();
  Bringing& j = bringing_.back();
  j.order = &b, j.left = stages;
  for (int st = 0; st < stages; ++st) {
    In& in = j.in[st];
    in.seat = b.seat, in.at = b.at;
    in.near = p.warm ? Near::AsItIs : mark ? Near::FromMark : Near::Empty;
    if (plan_.stage[st].lines)
      for (int32_t i : pages) in.pages.push_back({i, 0, std::min(f.at - i * PageTokens, PageTokens), from->pages[i]->units(st)[0]});
    if (mark) in.mark.assign(mark->units(st), mark->units(st) + mark->count(st));
    j.done[st].bringing = &j, j.done[st].stage = st;
    in.share.then = &j.done[st], in.share.left = Board;
  }
  s.leaving = nullptr;
  s.chat = kept_.open(f.chat, f.at, b.seat, seconds());
  r.held = true, begins(r, b.at, p.warm);
  r.holds.clear();
  for (int32_t i = 0; i < f.at / PageTokens; ++i) r.holds.push_back(kept_.chat(s.chat)->pages[i]->serial);
  if (moves->empty()) laid(j);
  else {
    j.lay.moves = std::move(*moves), j.laid.bringing = &j, j.lay.then = &j.laid;
    lays_.put(&j.lay);
  }
  return true;
}
void Keeper::laid(Bringing& b) {
  for (int st = 0; st < stages; ++st) {
    if (b.in[st].near == Near::AsItIs) {
      box.put(b.done[st]);
      continue;
    }
    for (int c = 0; c < Board; ++c) card[size_t(st * Board + c)]->ins.put(&b.in[st]);
  }
}
void Keeper::brought(Bringing& b, int stage) {
  b.order->ready[stage].store(Done, std::memory_order_release);
  if (--b.left) return;
  b.order->state.store(Done, std::memory_order_release);
  bringing_.remove_if([&](const Bringing& x) { return &x == &b; });
}

void Keeper::grow(Grow& g) {
  if (!rest_[g.seat].held || g.places > plan_.longest) fail("seat " + std::to_string(g.seat) + " is to grow to " + std::to_string(g.places) + " places, and no turn holds it or it has no more");
  std::optional<std::vector<Ground::Move>> moves = ground_.grow(g.seat, rows_.under(g.places), free_seats());
  if (!moves || moves->empty()) return g.state.store(moves ? Done : NoRoom, std::memory_order_release);
  lost(*moves);
  growing_.emplace_back();
  Growing& j = growing_.back();
  j.order = &g, j.lay.moves = std::move(*moves), j.laid.growing = &j, j.lay.then = &j.laid;
  ++seats_[g.seat].laying;
  lays_.put(&j.lay);
}
void Keeper::grown(Growing& g) {
  const int32_t seat = g.order->seat;
  g.order->state.store(Done, std::memory_order_release);
  growing_.remove_if([&](const Growing& x) { return &x == &g; });
  --seats_[seat].laying;
  leave(seat);
}

void Keeper::keep(Keep& k) {
  Seat& s = seats_[k.seat];
  if (!rest_[k.seat].held) fail("a mark of seat " + std::to_string(k.seat) + ", which no turn holds");
  for (int c = 0; c < stages * Board; ++c)
    if (k.snapped[c].aside < 0) fail("a mark of seat " + std::to_string(k.seat) + " that has no place on card " + std::to_string(c));
  saving_.emplace_back();
  Saving& j = saving_.back();
  j.keeper = this, j.order = &k, j.left = stages;
  const std::optional<int32_t> from = kept_.grow(s.chat, k.tokens, k.at, k.stays, seconds(), worth_);
  j.refused = !from;
  for (int st = 0; st < stages; ++st) j.done[st].saving = &j, j.done[st].stage = st, j.out[st].seat = k.seat, j.out[st].share.then = &j.done[st], j.out[st].share.left = Board;
  if (from && *from < k.at) {
    const Chat& chat = *kept_.chat(s.chat);
    j.mark = chat.marks.back().frame;
    for (int32_t p = *from / PageTokens; p * PageTokens < k.at; ++p) {
      const int32_t first = std::max(*from - p * PageTokens, 0), upto = std::min(k.at - p * PageTokens, PageTokens);
      j.pages.push_back({p, upto, chat.pages[p]});
      for (int st = 0; st < stages; ++st)
        if (plan_.stage[st].lines) j.out[st].pages.push_back({p, first, upto, chat.pages[p]->units(st)[0]});
    }
    for (int st = 0; st < stages; ++st) j.out[st].mark.assign(j.mark->units(st), j.mark->units(st) + j.mark->count(st));
    kept_.thin(s.chat);
  }
  ++s.saving;
  for (int c = 0; c < stages * Board; ++c) k.snapped[c].saving = &j, j.out[c / Board].aside = k.snapped[c].aside;
}
void Keeper::snapped(Keep::Snapped& s) { card[size_t(s.card)]->outs.put(&static_cast<Saving*>(s.saving)->out[s.card / Board]); }
void Keeper::saved(Saving& j, int stage) {
  aside_taken[stage][j.out[stage].aside].store(false, std::memory_order_release);
  if (--j.left) return;
  const int32_t seat = j.order->seat;
  Seat& s = seats_[seat];
  if (j.mark) {
    j.mark->filled = 1;
    for (const Saving::Filled& f : j.pages) {
      f.page->filled = std::max(f.page->filled, f.upto);
      if (f.upto < PageTokens && BREAK != 20) continue;
      std::vector<uint64_t>& holds = rest_[seat].holds;
      if (holds.size() < size_t(f.number) + 1) holds.resize(size_t(f.number) + 1, 0);
      holds[size_t(f.number)] = f.page->serial;
    }
  }
  j.order->state.store(j.refused ? NoRoom : Done, std::memory_order_release);
  saving_.remove_if([&](const Saving& x) { return &x == &j; });
  --s.saving;
  leave(seat);
  look();
}

void Keeper::let_go(LetGo& l) {
  Rest& r = rest_[l.seat];
  if (!r.held || seats_[l.seat].leaving) fail("seat " + std::to_string(l.seat) + " is let go and no turn holds it");
  rests(r, l.tokens, l.count, l.high);
  seats_[l.seat].leaving = &l;
  leave(l.seat);
}
void Keeper::leave(int32_t seat) {
  Seat& s = seats_[seat];
  if (!s.leaving || s.saving || s.laying) return;
  LetGo& l = *s.leaving;
  const double now = seconds();
  s.leaving = nullptr, rest_[seat].held = false, rest_[seat].used = now;
  kept_.close(s.chat, now);
  l.state.store(Done, std::memory_order_release);
  look();
}

// ---- for everybody else

Store::Store(const PlanC& plan, std::unique_ptr<Host> host) : keeper_(std::make_unique<Keeper>(plan, host ? std::move(host) : std::make_unique<Host>(plan))) {}
Store::~Store() = default;
int Store::stages() const { return keeper_->stages; }
char* Store::fixed(int card) const { return keeper_->card[size_t(card)]->fixed(); }
char* Store::far(int card) const { return keeper_->card[size_t(card)]->far(); }
void Store::post(Mail& order) { keeper_->box.put(order); }
const char* Store::fault() const { return keeper_->fault.get(); }
int Store::free_places(int stage) const {
  int n = 0;
  for (const auto& taken : keeper_->aside_taken[stage]) n += !taken.load(std::memory_order_acquire);
  return n;
}
bool Store::reserve(Keep& keep, int stage) {
  int aside = 0;
  while (aside < Asides && keeper_->aside_taken[stage][aside].exchange(true, std::memory_order_acquire)) ++aside;
  if (aside == Asides) return false;
  for (int c = stage * Board; c < (stage + 1) * Board; ++c) {
    Keep::Snapped& s = keep.snapped[c];
    s.keeper = keeper_.get(), s.card = c, s.seat = keep.seat, s.at = keep.at, s.aside = aside;
  }
  return true;
}
void Store::give_way(int stage, bool wanted) { keeper_->way_wanted[stage].store(wanted, std::memory_order_release); }
int Store::snap(void* snapped, void* queue) {
  Keep::Snapped& s = *static_cast<Keep::Snapped*>(snapped);
  Keeper& k = *s.keeper;
  const int code = k.card[size_t(s.card)]->pack(s.seat, s.at, s.aside, static_cast<cudaStream_t>(queue));
  if (code) k.fault.say("store: a mark of seat " + std::to_string(s.seat) + " could not be launched on card " + std::to_string(s.card) + ", CUDA error " + std::to_string(code));
  else k.box.put(s);
  return code;
}
}  // namespace ink::store
