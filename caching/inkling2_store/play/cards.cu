// SPDX-License-Identifier: Apache-2.0
// The store on cards, used as the runner uses it, with tiny kernels in place of the model.
//   cards SEED TURNS WHAT       WHAT: 16 or 8, the small layout with keys and values in so many bits; or a file with the model's own layout. All sets of buffers may lie on one card
// What the model leaves in row p hangs on the whole text up to p, so here every row is made of a hash of that text, its card, its array and its place. Whenever a turn begins
// or goes on, a kernel holds every place that may be read against what the text demands: all far rows, the last 1,023 of the rings, the last three of the histories (zeros
// before a text's first token). The truth comes from the text alone. Work is launched ahead and held up at random, so that whoever does not wait for it is caught.
// The model's kernels also look at places behind the last row and put them out by taking 65,504 from their scores. So wherever a seat has memory, what is read as FP16 has to be a number a key can have.
// No kernel is launched for a place that has no memory: the driver is asked first, and that ends the test, not the card.
#include <cuda.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <deque>
#include <memory>
#include <random>
#include <thread>

#include "../measure/common.cuh"
#include "../on_card.h"
#include "plan.h"

using namespace ink::store;
#ifdef PLAYED_CARDS
constexpr int Wide = 16;  // threads of a block. The kernels here go in steps of it and need so many; more would cost the processor time for nothing
constexpr double Patience = 12e6;  // us for anything the store does by itself: processors are slower than cards, slower still while a checker watches them
inline uint32_t look(const volatile uint32_t* word) { return __atomic_load_n(word, __ATOMIC_ACQUIRE); }
#else
constexpr int Wide = 256;
constexpr double Patience = 3e6;
__device__ inline uint32_t look(const volatile uint32_t* word) { return *word; }
#endif

// ---- what the model would write

__host__ __device__ inline uint64_t mix(uint64_t x) {
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
  return x ^ (x >> 31);
}
struct Spot {  // a seat on a card
  char *far, *fixed;
  const RingC* ring;  // on the card
  const Far* line;    // there too
  int32_t lines, rings;
  uint32_t salt;
};
// Sixteen bytes of a place, the j-th; past the last: -1. In 8 bits the codes of eight places stand before their scales (models/inkling2/include/inkling2_kv8.h, written here a second time).
__host__ __device__ inline int64_t where(const Far& l, int32_t p, int j) {
  const int64_t group = l.at + int64_t(l.places == 1 ? p : p / 8) * l.bytes;
  if (l.places == 1) return j < 16 ? group + j * 16 : -1;
  return j < 8 ? group + p % 8 * 128 + j * 16 : j == 8 ? group + 1024 + p % 8 * 16 : -1;
}
__host__ __device__ inline bool in_fp16(const Far& l, int j) { return l.places == 1 || j == 8; }  // the others are codes: any byte
// Everything FP16 is below 2 here, bit 14 of it zero. Of the two halves of a word: how many are not.
constexpr uint32_t Large = 0x40004000u;
__host__ __device__ inline int strange(uint32_t two) { return (two >> 30 & 1) + (two >> 14 & 1); }
__device__ inline uint4 sixteen(uint64_t hash, uint32_t salt, int array, int j) {
  const uint64_t a = mix(hash ^ (uint64_t(salt) << 40) ^ (uint64_t(array) << 16) ^ uint64_t(j)), b = mix(a + 0x9E3779B97F4A7C15ull);
  return make_uint4(uint32_t(a), uint32_t(a >> 32), uint32_t(b), uint32_t(b >> 32));
}
__device__ inline uint4 of_line(const Far& l, uint64_t hash, uint32_t salt, int array, int j) {
  const uint4 x = sixteen(hash, salt, array, j);
  return in_fp16(l, j) ? make_uint4(x.x & ~Large, x.y & ~Large, x.z & ~Large, x.w & ~Large) : x;
}
// Rows from .. from + n - 1; hash[p] belongs to place p.
__global__ void write_rows(Spot s, const uint64_t* hash, int32_t from, int32_t n) {
  for (int32_t i = blockIdx.x; i < n; i += gridDim.x) {
    const int32_t p = from + i;
    const uint64_t h = hash[p];
    for (int l = 0; l < s.lines; ++l)
      if (const int64_t at = where(s.line[l], p, threadIdx.x); at >= 0) *reinterpret_cast<uint4*>(s.far + at) = of_line(s.line[l], h, s.salt, l, threadIdx.x);
    for (int k = 0; k < s.rings; ++k) {
      const RingC r = s.ring[k];
      if (i < n - r.rows) continue;  // a later row of this launch has the same place
      for (int j = threadIdx.x; j < r.row_bytes / 16; j += blockDim.x) reinterpret_cast<uint4*>(s.fixed + r.at + int64_t(p % r.rows) * r.row_bytes)[j] = sixteen(h, s.salt, s.lines + k, j);
    }
  }
}
__device__ inline int differ(uint4 a, uint4 b) { return (a.x != b.x) + (a.y != b.y) + (a.z != b.z) + (a.w != b.w); }
// Everything a row at place `at` may see, and the places from there on that have memory, below `there`. wrong: words of far rows, of rings, of histories; behind the last row halves that no key can have. which: of the rings' wrong ones, one more than the highest place, 2^31 - 1 less the lowest, and how many
// words are those of the row that takes the same place next; `known` places have a hash.
constexpr int Kinds = 4;
__global__ void check_rows(Spot s, const uint64_t* hash, int32_t at, int32_t there, int32_t known, uint32_t* wrong, uint32_t* which) {
  uint32_t bad[Kinds] = {0, 0, 0, 0}, later = 0;
  for (int32_t i = blockIdx.x; i < at; i += gridDim.x) {
    const uint64_t h = hash[i];
    for (int l = 0; l < s.lines; ++l)
      if (const int64_t p = where(s.line[l], i, threadIdx.x); p >= 0) bad[0] += differ(*reinterpret_cast<const uint4*>(s.far + p), of_line(s.line[l], h, s.salt, l, threadIdx.x));
  }
  constexpr int Step = 29;  // what an old chat leaves is hundreds of places long, and all eight places of a group come by
  for (int32_t i = at + blockIdx.x * Step; i < there; i += gridDim.x * Step)
    for (int l = 0; l < s.lines; ++l)
      if (const int64_t p = in_fp16(s.line[l], threadIdx.x) ? where(s.line[l], i, threadIdx.x) : -1; p >= 0) {
        const uint4 is = *reinterpret_cast<const uint4*>(s.far + p);
        bad[3] += strange(is.x) + strange(is.y) + strange(is.z) + strange(is.w);
      }
  for (int32_t i = blockIdx.x; i < 1023; i += gridDim.x) {
    const int32_t p = at - 1 - i;
    for (int k = 0; k < s.rings; ++k) {
      const RingC r = s.ring[k];
      if (r.history ? i >= 3 : p < 0) continue;
      const int32_t place = (p + r.rows) % r.rows;
      for (int j = threadIdx.x; j < r.row_bytes / 16; j += blockDim.x) {
        const uint4 is = reinterpret_cast<const uint4*>(s.fixed + r.at + int64_t(place) * r.row_bytes)[j];
        const int wrong_here = differ(is, p < 0 ? make_uint4(0, 0, 0, 0) : sixteen(hash[p], s.salt, s.lines + k, j));
        bad[r.history ? 2 : 1] += wrong_here;
        if (!wrong_here || r.history) continue;
        atomicMax(which, uint32_t(p + 1)), atomicMax(which + 1, 0x7fffffffu - p);
        if (p + r.rows < known) later += 4 - differ(is, sixteen(hash[p + r.rows], s.salt, s.lines + k, j));
      }
    }
  }
  for (int i = 0; i < Kinds; ++i)
    if (bad[i]) atomicAdd(wrong + i, bad[i]);
  if (later) atomicAdd(which + 2, later);
}
__global__ void wait_for(const volatile uint32_t* word, uint32_t* in_vain, float ms) {  // as a kernel of the model's waits for another card's
  const long long t0 = clock64();
  while (!look(word))
    if (clock64() - t0 > (long long)(ms * 1.4e6f)) {
      *in_vain = 1;
      return;
    }
}
__global__ void hold_up(float us) {  // other work of the card
  const long long t0 = clock64();
  while (clock64() - t0 < (long long)(us * 1400)) {}
}

// ---- the runner's stand-in

static std::mt19937_64 rng;
static int pick(int n) { return int(rng() % uint64_t(n)); }

struct Text {  // of one turn: tokens, and their hashes where the cards can read them
  std::vector<Token> token;
  uint64_t* hash = nullptr;  // pinned
  size_t hashed = 0;
  uint64_t last = 1;
  void more(int longest) {  // hashes for tokens that have none
    if (!hash) OK(cudaHostAlloc(&hash, longest * sizeof(uint64_t), 0));
    for (; hashed < token.size(); ++hashed) hash[hashed] = last = mix(last * 31 + uint64_t(uint32_t(token[hashed])) + 7);
  }
};

struct Bench {
  Layout layout;
  const PlanC plan;
  const Rows rows;
  Store store;
  int cards, devices;
  std::vector<cudaStream_t> work;
  std::vector<RingC*> ring;                // on each card
  std::vector<Far*> line;                  // there too
  std::vector<uint32_t*> wrong;            // counters on each card, they only grow
  std::vector<uint32_t*> which;            // on each card, [check][4]: which rows of the rings were wrong
  std::vector<std::vector<uint64_t*>> hash;  // [card][seat]: a copy on the card
  uint32_t* seen;                          // pinned: the counters after each check, [check][card][Kinds]
  struct Check { int turn, seat, at; const char* when; size_t told; };
  std::vector<Check> checks;
  struct Event { int seat; std::string what; };
  std::vector<Event> told;  // what was launched for each seat and why, for whoever has to find a fault
  void tell(int seat, std::string what) { told.push_back({seat, std::move(what)}); }
  static constexpr int MostChecks = 20000;

  Bench(Layout l, int devices_) : layout(std::move(l)), plan(layout.ready(devices_)), rows(layout.rows()), store(plan, std::make_unique<Host>(plan)), cards(plan.stages * Board), devices(devices_) {
    OK(cudaHostAlloc(&seen, size_t(MostChecks) * cards * Kinds * 4, 0));
    for (int c = 0; c < cards; ++c) {
      on(c);
      const StageC& st = plan.stage[c / Board];
      work.emplace_back(), ring.emplace_back(), line.emplace_back(), wrong.emplace_back(), which.emplace_back(), hash.emplace_back();
      OK(cudaStreamCreate(&work.back()));
      OK(cudaMalloc(&ring.back(), st.rings * sizeof(RingC)));
      OK(cudaMemcpy(ring.back(), st.ring, st.rings * sizeof(RingC), cudaMemcpyHostToDevice));
      const std::vector<Far> far = layout.far(c / Board);
      OK(cudaMalloc(&line.back(), far.size() * sizeof(Far)));
      OK(cudaMemcpy(line.back(), far.data(), far.size() * sizeof(Far), cudaMemcpyHostToDevice));
      OK(cudaMalloc(&wrong.back(), Kinds * 4));
      OK(cudaMemset(wrong.back(), 0, Kinds * 4));
      OK(cudaMalloc(&which.back(), size_t(MostChecks) * 16));
      OK(cudaMemset(which.back(), 0, size_t(MostChecks) * 16));
      for (int s = 0; s < plan.seats; ++s) {
        hash[c].emplace_back();
        OK(cudaMalloc(&hash[c].back(), size_t(texts_longest()) * 8));
      }
    }
  }
  int texts_longest() const { return rows.places(plan.rows); }
  void on(int c) const { OK(cudaSetDevice(plan.device[c])); }
  Spot spot(int c, int seat) const {
    const StageC& st = plan.stage[c / Board];
    return {store.far(c) + seat * layout.seat_bytes(c / Board), store.fixed(c) + seat * st.fixed_bytes, ring[c], line[c], st.lines, st.rings, uint32_t(c + 1)};
  }
  void need_memory(int seat, int32_t places, const char* who) const {  // asks the driver, not the store
    for (int c = 0; c < cards; ++c) {
      char* const from = store.far(c) + seat * layout.seat_bytes(c / Board);
      const std::vector<Far> far = layout.far(c / Board);
      for (size_t l = 0; l < far.size(); ++l)
        for (int64_t at = 0; at < layout.lines[c / Board][l].upto(places); at += Page) {
          uint32_t there = 0;
          const CUresult r = cuPointerGetAttribute(&there, CU_POINTER_ATTRIBUTE_MAPPED, CUdeviceptr(from + far[l].at + at));
          if (r != CUDA_SUCCESS || !there)
            say(false, std::string(who) + ": no memory under byte " + std::to_string(at) + " of line " + std::to_string(l) + " of seat " + std::to_string(seat) + ", card " + std::to_string(c));
        }
    }
  }
  void upload(int seat, const Text& t, size_t from) const {  // hashes of certain tokens stay what they are, so nobody has to wait for the copies
    for (int c = 0; c < cards; ++c)
      if (t.hashed > from) on(c), OK(cudaMemcpyAsync(hash[c][seat] + from, t.hash + from, (t.hashed - from) * 8, cudaMemcpyHostToDevice, work[c]));
  }
  void write(int stage, int seat, int32_t from, int32_t n) const {
    for (int c = stage * Board; c < (stage + 1) * Board; ++c) {
      on(c), ON_CARD(write_rows, std::min(n, 512), Wide, work[c])(spot(c, seat), hash[c][seat], from, n);
      OK(cudaGetLastError());
    }
  }
  bool places_for_a_mark() const {
    for (int s = 0; s < plan.stages; ++s)
      if (!store.free_places(s)) return false;
    return true;
  }
  void snap(Keep& k, int stage) const {
    for (int c = stage * Board; c < (stage + 1) * Board; ++c) on(c), OK(Store::snap(&k.snapped[c], work[c]));
  }
  void late(int stage) const {
    if (pick(3)) return;
    const float us = pick(12) ? float(pick(1500)) : float(8000 + pick(15000));
    for (int c = stage * Board; c < (stage + 1) * Board; ++c) on(c), ON_CARD(hold_up, 1, 1, work[c])(us);
  }
  void probe(int turn, int seat, int32_t at, int32_t there, int32_t known, const char* when) {
    if (checks.size() == size_t(MostChecks)) return;
    need_memory(seat, there, "a check");
    for (int c = 0; c < cards; ++c) {
      on(c);
      ON_CARD(check_rows, 512, Wide, work[c])(spot(c, seat), hash[c][seat], at, there, known, wrong[c], which[c] + checks.size() * 4);
      OK(cudaMemcpyAsync(seen + (checks.size() * cards + c) * Kinds, wrong[c], Kinds * 4, cudaMemcpyDeviceToHost, work[c]));
    }
    checks.push_back({turn, seat, at, when, told.size()});
  }
  // Has everything ended that was launched before `mark_end`?
  void mark_end(std::vector<cudaEvent_t>& e) const {
    for (int c = 0; c < cards; ++c) {
      on(c);
      if (int(e.size()) == c) e.emplace_back(), OK(cudaEventCreate(&e.back()));
      OK(cudaEventRecord(e[c], work[c]));
    }
  }
  static bool ended(const std::vector<cudaEvent_t>& e) {
    for (cudaEvent_t x : e) {
      const cudaError_t r = cudaEventQuery(x);
      if (r == cudaErrorNotReady) return false;
      OK(r);
    }
    return true;
  }
  // Hashes of guesses: pinned, and not written again for a long while.
  static constexpr size_t Guesses = 1 << 18;
  uint64_t* guess = nullptr;
  size_t guessed = 0;
  void upload_guesses(int seat, int32_t from, int32_t n) {
    if (!guess) OK(cudaHostAlloc(&guess, Guesses * 8, 0));
    if (guessed + n > Guesses) guessed = 0;
    for (int i = 0; i < n; ++i) guess[guessed + i] = rng();
    for (int c = 0; c < cards; ++c)
      if (n) on(c), OK(cudaMemcpyAsync(hash[c][seat] + from, guess + guessed, n * 8, cudaMemcpyHostToDevice, work[c]));
    guessed += n;
  }
  void verdict() const {  // after everything has ended
    for (size_t i = 0; i < checks.size(); ++i)
      for (int c = 0; c < cards; ++c) {
        const uint32_t *w = seen + (i * cards + c) * Kinds, *b = i ? w - Kinds * cards : nullptr;
        for (int k = 0; k < Kinds; ++k)
          if (w[k] != (b ? b[k] : 0)) {
            static const char* what[] = {"far rows are", "rings are", "histories are", "what is seen behind the last row are no key's,"};
            const Check& x = checks[i];
            for (int d = 0; d < cards; ++d) {
              uint32_t rows[4];
              on(d), OK(cudaMemcpy(rows, which[d] + i * 4, 16, cudaMemcpyDeviceToHost));
              const uint32_t *now = seen + (i * cards + d) * Kinds, *then = i ? now - Kinds * cards : nullptr;
              std::printf("  card %d: wrong words %u far, %u of rings, %u of histories; of the rings places %d to %d, %u words are those of the row %d further on\n", d, now[0] - (then ? then[0] : 0),
                          now[1] - (then ? then[1] : 0), now[2] - (then ? then[2] : 0), int(0x7fffffffu - rows[1]), int(rows[0]) - 1, rows[2], plan.stage[d / Board].ring[0].rows);
            }
            size_t from = x.told;
            for (int n = 0; from && n < 60;) n += told[--from].seat == x.seat;
            for (; from < std::min(told.size(), x.told + 12); ++from)
              if (told[from].seat == x.seat || told[from].seat < 0) std::printf("  %s seat %d: %s\n", from < x.told ? "before" : "behind", told[from].seat, told[from].what.c_str());
            say(false, "turn " + std::to_string(x.turn) + ", " + x.when + ", seat " + std::to_string(x.seat) + " at " + std::to_string(x.at) + ": " + std::to_string(w[k] - (b ? b[k] : 0)) + " words of " + what[k] +
                           " not what the text demands (card " + std::to_string(c) + ")");
          }
      }
  }
};

// In the product a kernel of the model's may stand on a card until another card's has been launched. So nothing that the store does may wait for a card to be idle: not the first launch of its
// own kernel, not the driver when it puts memory under a seat or takes it away. Here a kernel stands on every card from the first order to the last and gets its word only behind that.
static void beside_a_kernel_that_waits(Bench& b) {
  uint32_t* word;  // the word; has a card waited in vain?
  OK(cudaHostAlloc(&word, 8, 0));
  std::vector<cudaStream_t> beside(b.devices);
  Text x, y;
  x.token.assign(3000, 7), x.more(b.texts_longest()), y.token.assign(3000, 8), y.more(b.texts_longest());
  const auto stand = [&](float ms) {
    for (int d = 0; d < b.devices; ++d) OK(cudaSetDevice(d)), ON_CARD(wait_for, 1, 1, beside[d])(word, word + 1, ms);
  };
  const auto until = [&](const Flag& f, const char* what) {
    const double t0 = now_us();
    while (f.load(std::memory_order_acquire) == UnderWay) {
      if (const char* fault = b.store.fault()) say(false, fault);
      if (now_us() - t0 > Patience) say(false, std::string(what) + " waits for a kernel that waits itself");
      std::this_thread::sleep_for(std::chrono::microseconds(20));
    }
    if (f.load() != Done) say(false, std::string(what) + ": no room");
  };
  for (cudaStream_t& s : beside) OK(cudaSetDevice(int(&s - beside.data()))), OK(cudaStreamCreate(&s));
  word[0] = 1, word[1] = 0, stand(1);  // the test's own kernels come to the cards
  for (int s = 0; s < b.plan.stages; ++s) b.write(s, 0, 0, 1);
  b.probe(-1, 0, 0, 0, 0, "nothing"), b.checks.clear();
  for (int c = 0; c < b.cards; ++c) b.on(c), OK(cudaDeviceSynchronize());

  word[0] = 0, stand(float(3 * Patience / 1e3));
  Bring g;
  g.tokens = x.token.data(), g.count = 3000, g.places = b.rows.places(2);
  b.store.post(g), until(g.state, "a turn's beginning");
  b.upload(g.seat, x, 0);
  Keep k;
  k.seat = g.seat, k.tokens = x.token.data(), k.at = 3000;
  for (int s = 0; s < b.plan.stages; ++s) b.store.reserve(k, s);
  b.store.post(k);
  const double t0 = now_us();
  for (int s = 0; s < b.plan.stages; ++s) b.store.give_way(s, true);
  for (int s = 0; s < b.plan.stages; ++s) b.write(s, g.seat, 0, 3000), b.snap(k, s);
  if (now_us() - t0 > Patience / 3) say(false, "the first launch of a mark waits for a kernel that waits itself");
  // While the way is wanted nothing is copied out; where one stage alone wants it, that one's part of the mark is still missing.
  for (int s = 0; s < b.plan.stages; ++s) {
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    if (k.state.load(std::memory_order_acquire) != UnderWay) say(false, "a mark has gone out of the cards of stage " + std::to_string(s) + " while others wanted the way");
    b.store.give_way(s, false);
  }
  until(k.state, "a mark");
  Grow more;
  more.seat = g.seat, more.places = b.rows.places(3);
  b.store.post(more), until(more.state, "more memory");
  LetGo over;
  over.seat = g.seat, over.tokens = x.token.data(), over.count = over.high = 3000;
  b.store.post(over), until(over.state, "a turn's end");
  Bring other;  // it needs more than is free, so memory is taken from under the first seat
  other.tokens = y.token.data(), other.count = 3000, other.places = b.rows.places(b.plan.rows - 1);
  b.store.post(other), until(other.state, "memory from another seat");
  LetGo gone;
  gone.seat = other.seat, gone.tokens = y.token.data(), gone.count = 0, gone.high = 0;
  b.store.post(gone), until(gone.state, "a turn's end");
  __atomic_store_n(word, 1u, __ATOMIC_RELEASE);
  for (int c = 0; c < b.cards; ++c) b.on(c), OK(cudaDeviceSynchronize());
  say(!word[1], "no kernel that stood on a card while the store worked has waited in vain");
  for (cudaStream_t s : beside) OK(cudaStreamDestroy(s));
  OK(cudaFreeHost(word)), OK(cudaFreeHost(x.hash)), OK(cudaFreeHost(y.hash));
}

// A runner that has found a fault never frees the way it has asked for. The store must end all the same, though a mark waits for that way.
static void taken_down_while_the_way_is_wanted(const Layout& layout, int devices) {
  Text x;
  Bring g;
  Keep k;
  auto b = std::make_unique<Bench>(layout, devices);
  x.token.assign(3000, 7), x.more(b->texts_longest());
  g.tokens = x.token.data(), g.count = 3000, g.places = b->rows.places(2);
  b->store.post(g);
  while (g.state.load(std::memory_order_acquire) == UnderWay) std::this_thread::sleep_for(std::chrono::microseconds(20));
  k.seat = g.seat, k.tokens = x.token.data(), k.at = 3000;
  for (int s = 0; s < b->plan.stages; ++s) b->store.reserve(k, s), b->store.give_way(s, true);
  b->store.post(k);
  for (int s = 0; s < b->plan.stages; ++s) b->snap(k, s);
  std::this_thread::sleep_for(std::chrono::milliseconds(100));
  std::printf("a store is taken down while the way is wanted\n");
  std::fflush(stdout);
  alarm(20);  // the program ends there with a signal
  b.reset();
  alarm(0);
  OK(cudaFreeHost(x.hash));
}

// A start that is ended before it has opened its store: what was begun for it goes back, pinned or not.
void ended_before_the_store(Layout layout, int devices) {
  const PlanC plan = layout.ready(devices);
  Host begun(plan);
}

// A start's memory while the start has other work for the driver: nobody waits for it before all of it is there.
void begun_beside_others(Layout layout, int devices) {
  const PlanC plan = layout.ready(devices);
  Host begun(plan);
  std::this_thread::sleep_for(std::chrono::seconds(3));
  for (int c = 0; c < plan.stages * Board; ++c)
    if (!begun.of(c)) say(false, "card " + std::to_string(c) + " has no memory on the host");
  std::printf("RESULT PASS\n");
}

int main(int argc, char** argv) {
  const uint64_t seed = argc > 1 ? std::strtoull(argv[1], nullptr, 10) : 1;
  const int turns = argc > 2 ? std::atoi(argv[2]) : 60;
  rng.seed(seed);
  int devices;
  OK(cudaGetDeviceCount(&devices));
  const std::string what = argc > 3 ? argv[3] : "16";
  if (what == "begun") return begun_beside_others(Layout::small(4, 6, 65536, 64, 6, false), devices), 0;
  const bool small = what == "16" || what == "8";
  const Layout layout = !small ? Layout::file(argv[3]) : what == "8" ? Layout::small(4, 6, 131072, 64, 6, true) : Layout::small(4, 6, 65536, 64, 6, false);
  std::unique_ptr<Bench> bench;
  try {
    if (small) ended_before_the_store(layout, devices), beside_a_kernel_that_waits(*std::make_unique<Bench>(layout, devices)), taken_down_while_the_way_is_wanted(layout, devices);
    bench = std::make_unique<Bench>(layout, devices);
  } catch (const std::exception& e) {
    say(false, e.what());
  }
  Bench& b = *bench;
  ON_CARD(hold_up, 1, 1, nullptr)(0.f);
  OK(cudaDeviceSynchronize());
  const int32_t longest = b.texts_longest(), row = b.rows.places(1);
  std::printf("%d sets of buffers on %d card(s), %d seats, %d rows of %d places; turns %d, seed %llu\n", b.cards, b.devices, b.plan.seats, b.plan.rows, row, turns, (unsigned long long)seed);
  std::fflush(stdout);

  struct Turn {
    enum { Reading, Ending, Draining } is = Reading;
    int number = 0, seat = -1;
    std::shared_ptr<Text> text;
    int32_t prompt = 0, next = 0, places = 0, answer = 0;
    bool cancelled = false;
    Bring bring;
    Grow grow;
    bool growing = false;
    std::deque<Keep> keeps;
    std::vector<cudaEvent_t> end;
    LetGo let_go;
    ~Turn() {
      for (cudaEvent_t e : end) OK(cudaEventDestroy(e));
    }
  };
  struct Rest { std::shared_ptr<Text> text; int32_t certain = 0, high = 0; };  // what stands in a seat between two turns
  std::vector<Rest> rest(b.plan.seats);
  std::vector<std::unique_ptr<Turn>> coming;  // they have no seat yet
  std::vector<std::unique_ptr<Turn>> at_work(b.plan.seats);
  std::vector<std::unique_ptr<Turn>> leaving;  // let go, but their last marks are still on their way: the seat's next turn does not wait for that, the store has to
  struct Told { std::vector<Token> token; size_t prompt; };
  std::vector<Told> told;
  std::vector<std::shared_ptr<Text>> spare;
  // The first turns on the small layout are told by hand, because chance seldom brings them about: each begins when nobody is at work any more, or beside the one before it.
  struct Scripted {
    int from;     // its prompt begins with the text of that one, -1: with nothing,
    int less;     // without so many of its last tokens,
    int more;     // and has so many tokens of its own
    int answer;
    int places;   // memory is asked for under so many at least
    bool beside;
  };
  const std::vector<Scripted> script = !small ? std::vector<Scripted>{} : std::vector<Scripted>{
      {-1, 0, b.rows.places(2) - 200, 400, 0, false},  // its answer needs more memory than any seat has at the start: the others give it
      {-1, 0, 1300, 20, 0, false},                     // a short chat; its last page is not full
      {1, 0, 1500, 10, b.rows.places(3), false},       // it goes on, with more memory than its seat has, so it moves to the first one's seat, and that page is filled there
      {2, 0, 50, 10, 0, false},                        // it goes on once more,
      {2, 0, 60, 10, 0, true},                         // and beside it another one with the same text: that one gets the seat where the chat began, and what stands there of that page is not all of it
      {3, 0, 40, 5, 0, false},                         // and twice more it goes on where it stands
      {5, 0, 40, 5, 0, false},
      {-1, 0, 1300, 40, 0, false},                     // another short chat
      {7, 40, 3, 0, b.rows.places(3), false},          // it goes on once more from its prompt's end, with more memory than its seat has: in another seat, where that is brought in; nothing is answered,
      {8, 20, 30, 5, 0, false},                        // and the next one parts from it before the mark it was brought in from: the rings there have no rows for that
  };
  std::vector<std::vector<Token>> ends(script.size());  // their texts
  int begun = 0, ended = 0, warm = 0, brought = 0, fresh = 0, grown = 0, refused = 0, no_room = 0, marks = 0;
  long tokens_kept = 0, laps = 0;
  double moved = now_us();

  auto high_of = [&](Turn& t, int32_t h) { rest[t.seat].high = std::max(rest[t.seat].high, h); };
  auto rows_ok = [&](Turn& t, int32_t upto) {  // is there memory for places below `upto`? asks ahead
    if (t.growing && t.grow.state.load(std::memory_order_acquire) != UnderWay) {
      if (t.grow.state.load() == Done) t.places = t.grow.places, ++grown;
      else t.cancelled = true, ++no_room;  // the cards are full: the turn ends here
      t.growing = false, moved = now_us();
    }
    if (!t.growing && !t.cancelled && t.places < upto + 5000 && t.places < longest) {
      t.grow.seat = t.seat, t.grow.places = std::min(longest, std::max(upto, t.places) + 5000 + pick(9000)), t.grow.state.store(UnderWay);
      t.growing = true;
      b.store.post(t.grow);
    }
    return t.places >= upto;
  };
  auto save = [&](Turn& t, int32_t at) {  // only when there is a place on every stage
    t.keeps.emplace_back();
    Keep& k = t.keeps.back();
    k.seat = t.seat, k.tokens = t.text->token.data(), k.at = at, k.stays = pick(8) == 0;
    for (int s = 0; s < b.plan.stages; ++s)
      if (!b.store.reserve(k, s)) say(false, "a place for a mark was free and is not");
    b.store.post(k);
    ++marks;
  };

  while (ended < turns) {
    if (const char* f = b.store.fault()) say(false, f);
    if (now_us() - moved > 30e6) say(false, "nothing has moved for 30 seconds");
    bool idle = true;
    const int busy = int(coming.size()) + int(std::count_if(at_work.begin(), at_work.end(), [](const auto& t) { return bool(t); }));
    const bool by_hand = begun < int(script.size());
    if (begun < turns && (by_hand ? script[begun].beside || (!busy && leaving.empty()) : !pick(4) && busy < b.plan.seats)) {
      // A new turn: an old text that goes on, or parts somewhere, or a new one.
      auto t = std::make_unique<Turn>();
      t->number = begun++;
      for (auto& s : spare)
        if (s.use_count() == 1) t->text = s;
      if (!t->text) spare.push_back(t->text = std::make_shared<Text>()), t->text->token.reserve(longest);
      Text& x = *t->text;
      x.token.clear(), x.hashed = 0, x.last = 1;
      std::vector<int> resting;
      for (int s = 0; s < b.plan.seats; ++s)
        if (!at_work[s] && rest[s].text && rest[s].text != t->text) resting.push_back(s);
      const int way = by_hand ? 10 : pick(10);
      if (by_hand && script[t->number].from >= 0) x.token = ends[script[t->number].from], x.token.resize(x.token.size() - size_t(script[t->number].less));
      if (way < 4 && !resting.empty()) {  // a chat that rests in a seat goes on
        const Rest& r = rest[resting[size_t(pick(int(resting.size())))]];
        const size_t cut = pick(3) ? size_t(r.certain) : size_t(std::max(0, r.certain - pick(40)));
        x.token.assign(r.text->token.begin(), r.text->token.begin() + cut);
      } else if (way < 9 && !told.empty()) {
        const auto& [old, asked] = told[told.size() - 1 - size_t(pick(int(std::min<size_t>(told.size(), 6))))];
        const int how = pick(5);
        x.token.assign(old.begin(), old.begin() + (how < 2 ? old.size() : how == 2 ? size_t(pick(int(old.size()))) : how == 3 ? old.size() - size_t(pick(int(std::min<size_t>(old.size(), 40)))) : asked));
      }
      int more = by_hand ? script[t->number].more : 1 + (pick(3) ? pick(3000) : pick(14000));
      if (int(x.token.size()) + more + 700 > longest) x.token.resize(longest - more - 700);
      if (!by_hand && !pick(3)) {  // it ends at a border of the store's, one token before it or one behind it
        const int has = int(x.token.size()), border = pick(4) ? PageTokens : row;
        more = std::max(1, (has + more) / border * border + pick(3) - 1 - has);
      }
      for (int i = 0; i < more; ++i) x.token.push_back(pick(3));
      x.more(longest);
      t->prompt = int32_t(x.token.size()), t->answer = by_hand ? script[t->number].answer : pick(6) ? 1 + pick(500) : 0;
      Bring& g = t->bring;
      g.tokens = x.token.data(), g.count = t->prompt, g.places = by_hand ? std::max(t->prompt, script[t->number].places) : std::min(longest, pick(2) ? t->prompt + 700 : t->prompt + pick(20000));
      b.store.post(g);
      coming.push_back(std::move(t)), moved = now_us();
    }
    for (size_t i = 0; i < coming.size();) {
      Turn& t = *coming[i];
      const uint32_t state = t.bring.state.load(std::memory_order_acquire);
      if (state == NoRoom) say(false, "no room for a prompt that fits on the cards");
      if (state != Done) {
        ++i;
        continue;
      }
      const Text& x = *t.text;
      const int32_t at = t.bring.at, seat = t.seat = t.bring.seat;
      if (seat < 0 || seat >= b.plan.seats || at_work[seat]) say(false, "a turn is given seat " + std::to_string(seat) + ", which another one holds");
      if (at < 0 || at >= t.prompt) say(false, "a turn is to begin at " + std::to_string(at) + " of " + std::to_string(t.prompt));
      // As seats.h of the runner: what the seat still holds of it, if one can go on there.
      const Rest& r = rest[seat];
      int32_t same = 0;
      if (r.text) same = int32_t(std::mismatch(x.token.begin(), x.token.begin() + std::min<int32_t>(r.certain, t.prompt - 1), r.text->token.begin()).first - x.token.begin());
      const bool stood = at && at == same && same >= r.high - 29;
      const int32_t r_high = r.high;
      (at == 0 ? fresh : stood ? warm : brought)++;
      tokens_kept += at;
      t.next = at, t.places = t.bring.under;
      rest[seat] = {t.text, at, stood ? r.high : at};
      b.need_memory(seat, t.places, "a turn begins");
      b.upload(seat, x, 0);
      b.tell(seat, "turn " + std::to_string(t.number) + " begins at " + std::to_string(at) + " of " + std::to_string(t.prompt) + (at == 0 ? ", nothing was there" : stood ? ", where the seat stands" : ", brought in") +
                       "; the seat had been written up to " + std::to_string(r_high) + ", the same up to " + std::to_string(same));
      b.probe(t.number, seat, at, t.places, int32_t(x.hashed), "a turn begins");
      at_work[seat] = std::move(coming[i]), coming.erase(coming.begin() + i);
      idle = false, moved = now_us();
    }
    for (int seat = 0; seat < b.plan.seats; ++seat) {
      if (!at_work[seat]) continue;
      Turn& t = *at_work[seat];
      Text& x = *t.text;
      if (t.is == Turn::Reading) {
        const int32_t end = int32_t(x.token.size());
        const bool reads = t.next < t.prompt;
        // Rounds of writing put rows of guesses behind the certain ones.
        const int32_t n = reads ? std::min(t.prompt - t.next, pick(3) ? 4096 : 64 << (2 * pick(3))) : 0;
        if (t.next >= t.prompt && (t.answer <= 0 || t.cancelled || end + 30 > longest)) {  // the end: a last mark, or, now and then, none
          if ((t.number < int(script.size()) || pick(10)) && t.next > 0 && (t.keeps.empty() || t.keeps.back().at < t.next)) t.is = Turn::Ending;
          else b.mark_end(t.end), t.is = Turn::Draining;
          moved = now_us();
          continue;
        }
        const int32_t right = reads ? n : 1 + pick(8), wrong = reads ? 0 : pick(8);
        if (!rows_ok(t, t.next + right + wrong)) {
          if (t.cancelled) t.prompt = std::min(t.prompt, t.next), t.answer = 0, x.token.resize(t.next);  // the next look finds the end
          continue;
        }
        if (reads) {
          const bool last = t.next + n == t.prompt;
          const bool mark = (last || pick(3) == 0) && b.places_for_a_mark();
          if (last && !mark) continue;  // the end of a prompt waits for a place for its mark
          b.need_memory(seat, t.next + n, "a chunk");
          if (mark) save(t, t.next + n);
          for (int s = 0; s < b.plan.stages; ++s) {
            b.late(s);
            b.write(s, seat, t.next, n);
            if (mark) b.snap(t.keeps.back(), s);
          }
          b.tell(seat, "turn " + std::to_string(t.number) + " reads " + std::to_string(t.next) + " to " + std::to_string(t.next + n) + (mark ? ", a mark there" : ""));
          t.next += n;
          if (last) told.push_back({x.token, size_t(t.prompt)});  // from now on others may begin like this prompt, whose mark is still on its way
        } else {
          for (int i = 0; i < right; ++i) x.token.push_back(pick(3));
          const size_t before = x.hashed;
          x.more(longest);
          b.need_memory(seat, (t.next + right + wrong + 31) / 32 * 32, "a round");  // it looks at whole tiles
          b.upload(seat, x, before);
          b.upload_guesses(seat, t.next + right, wrong);
          for (int s = 0; s < b.plan.stages; ++s) b.late(s), b.write(s, seat, t.next, right + wrong);
          b.tell(seat, "turn " + std::to_string(t.number) + " writes " + std::to_string(t.next) + " to " + std::to_string(t.next + right) + " and " + std::to_string(wrong) + " guesses");
          high_of(t, t.next + right + wrong);
          t.next += right, t.answer -= right;
        }
        high_of(t, t.next);
        rest[seat].certain = t.next;
        if (pick(4) == 0) b.probe(t.number, seat, t.next, t.places, int32_t(x.hashed), "a turn goes on");
        idle = false, moved = now_us();
      } else if (t.is == Turn::Ending) {
        if (!b.places_for_a_mark()) continue;
        save(t, t.next);
        for (int s = 0; s < b.plan.stages; ++s) b.snap(t.keeps.back(), s);
        b.tell(seat, "turn " + std::to_string(t.number) + " ends with a mark at " + std::to_string(t.next));
        if (pick(3) == 0) b.probe(t.number, seat, t.next, t.places, int32_t(x.hashed), "a turn ends"), b.mark_end(t.end);  // this names the seat behind the last snap, so it has to end before the seat is let go
        t.is = Turn::Draining;
      } else if (t.is == Turn::Draining) {
        if (!Bench::ended(t.end)) continue;
        if (t.number < int(script.size())) ends[t.number] = x.token;
        t.let_go.seat = seat, t.let_go.tokens = x.token.data(), t.let_go.count = t.next, t.let_go.high = rest[seat].high;
        b.store.post(t.let_go);
        b.tell(seat, "turn " + std::to_string(t.number) + " lets go at " + std::to_string(t.next) + ", written up to " + std::to_string(rest[seat].high));
        if (!x.token.empty()) told.push_back({x.token, size_t(t.prompt)});
        leaving.push_back(std::move(at_work[seat])), moved = now_us();
      }
    }
    for (size_t i = 0; i < leaving.size();) {
      Turn& t = *leaving[i];
      const auto over = [](const Flag& f) { return f.load(std::memory_order_acquire) != UnderWay; };
      if (over(t.let_go.state) && (!t.growing || over(t.grow.state)) && std::all_of(t.keeps.begin(), t.keeps.end(), [&](const Keep& k) { return over(k.state); })) {
        for (const Keep& k : t.keeps) refused += k.state.load() == NoRoom;
        leaving.erase(leaving.begin() + i);
        ++ended, moved = now_us();
      } else ++i;
    }
    if (idle) std::this_thread::sleep_for(std::chrono::microseconds(20));
    if (++laps % 400 == 0) b.store.give_way(laps / 400 % b.plan.stages, laps / 400 % (2 * b.plan.stages) < b.plan.stages);  // one stage after the other wants the way, then none does
  }
  for (int c = 0; c < b.cards; ++c) OK(cudaStreamSynchronize(b.work[c]));
  b.verdict();
  std::printf("%zu checks of every readable place; %d turns began on what the seat still held, %d out of host memory, %d with nothing; %ld tokens were not read again; %d marks (%d refused), %d times more memory, %d times none\n",
              b.checks.size(), warm, brought, fresh, tokens_kept, marks, refused, grown, no_room);
  say(turns < 40 || (warm > 2 && brought > 5 && fresh > 1 && grown > 0), "every way into a seat was gone");
  std::printf("RESULT PASS\n");
  std::fflush(stdout);
  bench.reset();
  return 0;
}
