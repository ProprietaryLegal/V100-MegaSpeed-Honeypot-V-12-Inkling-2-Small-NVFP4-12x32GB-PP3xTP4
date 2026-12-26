// SPDX-License-Identifier: Apache-2.0
// What does it cost the host to launch a recorded round on every card of a stage, from one thread and from several? And how long does an answer take from a card to the
// host and back? These two figures decide how many threads the runner has (README.md). A measurement of its own: nothing of the runner is in it.
//
//   launches CARDS NODES ROUNDS
//
// The recorded round is NODES small kernels in one queue: the first waits for its number in pinned memory, the last writes it back. Every wait has an end.
#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <thread>
#include <vector>

namespace {
constexpr long long Ticks = 4'000'000'000;  // a kernel's longest wait, clock ticks: about 2.6 s on a V100
constexpr double Patience = 8;              // the host's, seconds: longer than the kernels'

struct Head { uint32_t step; int32_t slot, pos, live, token[8], chain, first, after, pad; };
struct alignas(64) Line { uint32_t word, pad[15]; };
struct Many { const void* p[24]; };  // 192 bytes: what a real kernel of a layer is handed

__device__ __forceinline__ uint32_t fresh(const uint32_t* p) { return *const_cast<const volatile uint32_t*>(p); }

__global__ void wait_start(const uint32_t* go, Head* head, uint32_t* count, uint32_t* late) {
  const uint32_t n = *count + 1;
  const long long until = clock64() + Ticks;
  while (static_cast<int32_t>(fresh(go) - n) < 0)
    if (clock64() > until) { *late = n; break; }
  *count = n;
  head->step = n;
  head->live = 1;
}
__global__ void small(const Many a, const Head* head, float* to) {
  if (!head->live) return;
  to[blockIdx.x * 256 + threadIdx.x] = float(threadIdx.x) + float(reinterpret_cast<uintptr_t>(a.p[blockIdx.x & 7]) & 1);
}
__global__ void raise(const Head* head, uint32_t* done) {
  __threadfence_system();
  *const_cast<volatile uint32_t*>(done) = head->step;
}
// n times: wait for the host's number, answer with the same number. One kernel that never leaves the card: only the way there and back.
__global__ void echo(const uint32_t* go, uint32_t* done, uint32_t from, int n, uint32_t* late) {
  for (uint32_t i = from; i < from + n; ++i) {
    const long long until = clock64() + Ticks;
    while (static_cast<int32_t>(fresh(go) - i) < 0)
      if (clock64() > until) { *late = i; return; }
    __threadfence_system();
    *const_cast<volatile uint32_t*>(done) = i;
  }
}

void ok(int code, const char* what) {
  if (code) { fprintf(stderr, "%s: error %d\n", what, code); fflush(stderr); _Exit(1); }
}
using Clock = std::chrono::steady_clock;
double us(Clock::time_point a, Clock::time_point b) { return std::chrono::duration<double, std::micro>(b - a).count(); }
uint32_t load(const Line& l) { return std::atomic_ref<const uint32_t>(l.word).load(std::memory_order_acquire); }
void store(Line& l, uint32_t v) { std::atomic_ref<uint32_t>(l.word).store(v, std::memory_order_release); }

struct Card {
  int device;
  cudaStream_t queue;
  cudaGraphExec_t round;
  cudaEvent_t event;
  Head* head;
  uint32_t *count, *late;
  float* room;
  Line *go, *done, *mark;  // pinned
  uint32_t launched = 0;
};

void await(const Line& l, uint32_t n, const char* what, int device) {
  const auto t0 = Clock::now();
  while (static_cast<int32_t>(load(l) - n) < 0)
    if (us(t0, Clock::now()) > Patience * 1e6) { fprintf(stderr, "card %d: %s %u did not come, it stands at %u\n", device, what, n, load(l)); fflush(stderr); _Exit(3); }
}

Card make(int device, int nodes) {
  Card c{};
  c.device = device;
  ok(cudaSetDevice(device), "device");
  ok(cudaStreamCreateWithFlags(&c.queue, cudaStreamNonBlocking), "queue");
  ok(cudaEventCreateWithFlags(&c.event, cudaEventDisableTiming), "event");
  ok(cudaMalloc(&c.head, sizeof(Head)), "memory");
  ok(cudaMalloc(&c.count, 256), "memory");
  ok(cudaMemset(c.count, 0, 256), "clear");
  ok(cudaMalloc(&c.room, 4 * 256 * sizeof(float)), "memory");
  ok(cudaHostAlloc(&c.go, 4 * sizeof(Line), cudaHostAllocPortable | cudaHostAllocMapped), "pinned memory");
  c.done = c.go + 1, c.mark = c.go + 2;
  for (int i = 0; i < 4; ++i) c.go[i].word = 0;
  c.late = &c.go[3].word;
  Many a{};
  for (int i = 0; i < 24; ++i) a.p[i] = c.room;
  ok(cudaStreamBeginCapture(c.queue, cudaStreamCaptureModeThreadLocal), "record");
  wait_start<<<1, 1, 0, c.queue>>>(&c.go->word, c.head, c.count, c.late);
  for (int i = 0; i < nodes - 2; ++i) small<<<4, 256, 0, c.queue>>>(a, c.head, c.room);
  raise<<<1, 1, 0, c.queue>>>(c.head, &c.done->word);
  cudaGraph_t graph;
  ok(cudaStreamEndCapture(c.queue, &graph), "end of record");
  ok(cudaGetLastError(), "launches");
  ok(cudaGraphInstantiateWithFlags(&c.round, graph, 0), "graph");
  // every kernel once, before anything waits
  store(*c.go, 1);
  ok(cudaGraphLaunch(c.round, c.queue), "first launch");
  c.launched = 1;
  echo<<<1, 1, 0, c.queue>>>(&c.go->word, &c.mark->word, 1, 1, c.late);
  ok(cudaStreamSynchronize(c.queue), "first run");
  if (load(*c.done) != 1 || load(*c.mark) != 1) { fprintf(stderr, "the first round did not come back\n"); _Exit(3); }
  return c;
}

struct Spread { double median, p90, worst; };
Spread spread(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return {v[v.size() / 2], v[v.size() * 9 / 10], v.back()};
}
void say(const std::string& what, const std::vector<double>& v) {
  const Spread s = spread(v);
  printf("%-86s median %7.2f us, nine of ten under %7.2f, worst %8.2f (%zu)\n", what.c_str(), s.median, s.p90, s.worst, v.size());
  fflush(stdout);
}

// Launch the round on every card, in line behind `ahead` rounds that still wait for their start. Behind it, in turn, the two ways to learn of its end: a number that the
// queue writes into pinned memory, and an event.
void all_cards(std::vector<Card>& cards, int threads, int ahead, int rounds) {
  const int n = int(cards.size());
  std::vector<double> whole, each, marks, events;
  std::atomic<int> turn{0}, ready{0}, back{0};
  std::atomic<bool> stop{false};
  std::vector<std::vector<double>> one(threads), number(threads), event(threads);
  auto work = [&](int t) {
    for (int c = t; c < n; c += threads) {
      Card& k = cards[c];
      const auto a = Clock::now();
      ok(cudaSetDevice(k.device), "device");
      ok(cudaGraphLaunch(k.round, k.queue), "launch");
      const auto b = Clock::now();
      ++k.launched;
      one[t].push_back(us(a, b));
      if (k.launched & 1) {
        ok(cuStreamWriteValue32(k.queue, reinterpret_cast<CUdeviceptr>(&k.mark->word), k.launched, CU_STREAM_WRITE_VALUE_DEFAULT), "mark");
        number[t].push_back(us(b, Clock::now()));
      } else {
        ok(cudaEventRecord(k.event, k.queue), "event");
        event[t].push_back(us(b, Clock::now()));
      }
    }
  };
  std::vector<std::thread> crew;
  for (int t = 1; t < threads; ++t)
    crew.emplace_back([&, t] {
      ready++;
      for (int seen = 0;; ++seen) {
        while (turn.load() == seen && !stop.load()) std::this_thread::yield();
        if (stop.load()) return;
        work(t);
        back++;
      }
    });
  while (ready.load() < threads - 1) std::this_thread::yield();
  for (int r = 0; r < rounds; ++r) {
    std::this_thread::sleep_for(std::chrono::microseconds(300));
    back = 0;
    const auto a = Clock::now();
    turn++;
    work(0);
    while (back.load() < threads - 1) std::this_thread::yield();
    whole.push_back(us(a, Clock::now()));
    if (r >= ahead)
      for (Card& k : cards) store(*k.go, k.launched - ahead);
    for (Card& k : cards)
      if (r >= ahead) await(*k.done, k.launched - ahead, "round", k.device);
  }
  for (Card& k : cards) store(*k.go, k.launched);
  for (Card& k : cards) await(*k.done, k.launched, "round", k.device);
  stop = true;
  for (auto& t : crew) t.join();
  for (int t = 0; t < threads; ++t) {
    each.insert(each.end(), one[t].begin() + std::min<size_t>(one[t].size(), 8), one[t].end());
    marks.insert(marks.end(), number[t].begin() + std::min<size_t>(number[t].size(), 4), number[t].end());
    events.insert(events.end(), event[t].begin() + std::min<size_t>(event[t].size(), 4), event[t].end());
  }
  whole.erase(whole.begin(), whole.begin() + 4);
  const std::string how = std::to_string(n) + " cards, " + std::to_string(threads) + " threads, " + (ahead ? std::to_string(ahead) + " waiting in line" : "queue empty");
  say(how + ": all launched", whole);
  say("    one card's launch" + std::string(threads > 1 ? ", beside the others" : ""), each);
  say("    behind it a number written by the queue (cuStreamWriteValue32)", marks);
  say("    behind it an event (cudaEventRecord)", events);
}

// The way card -> host -> card, inside one kernel; then with a new recorded round for every answer (two in line, as the runner keeps them).
void answers(Card& k, int rounds) {
  ok(cudaSetDevice(k.device), "device");
  const uint32_t from = load(*k.go) + 1;
  echo<<<1, 1, 0, k.queue>>>(&k.go->word, &k.mark->word, from, rounds, k.late);
  ok(cudaGetLastError(), "echo");
  std::vector<double> v;
  auto a = Clock::now();
  for (int i = 0; i < rounds; ++i) {
    store(*k.go, from + i);
    await(*k.mark, from + i, "echo", k.device);
    const auto b = Clock::now();
    if (i > 10) v.push_back(us(a, b));
    a = b;
  }
  ok(cudaStreamSynchronize(k.queue), "echo's end");
  say("card " + std::to_string(k.device) + ": number written, seen by a waiting kernel, answer read by the host", v);
  k.launched = 0;  // the round's own count goes on from the word: set it again
  ok(cudaMemset(k.count, 0, 4), "clear");
  store(*k.go, 0), store(*k.done, 0);
}
}  // namespace

int main(int argc, char** argv) {
  if (argc != 4) { fprintf(stderr, "launches CARDS NODES ROUNDS\n"); return 2; }
  const int want = atoi(argv[1]), nodes = atoi(argv[2]), rounds = atoi(argv[3]);
  int have = 0;
  ok(cudaGetDeviceCount(&have), "cards");
  if (want < 1 || nodes < 3 || rounds < 20) return 2;
  std::vector<Card> cards;
  for (int i = 0; i < want; ++i) cards.push_back(make(i % have, nodes));  // more than there are: several queues on one card, only to try the program
  cudaDeviceProp p;
  ok(cudaGetDeviceProperties(&p, 0), "card");
  printf("%s, %d of %d cards, a round of %d nodes, %u processors\n", p.name, want, have, nodes, std::thread::hardware_concurrency());
  answers(cards[0], rounds * 5);
  if (want > 1) answers(cards[want - 1], rounds * 5);
  for (int threads : {1, 2, 4, 8})
    if (threads <= want)
      for (int ahead : {0, 1}) all_cards(cards, threads, ahead, rounds);
  uint32_t late = 0;
  for (Card& k : cards) late |= k.go[3].word;
  for (Card& k : cards) ok(cudaSetDevice(k.device) || cudaStreamSynchronize(k.queue), "end");
  printf(late ? "a kernel waited in vain: the figures above mean nothing\n" : "done, no kernel waited in vain\n");
  return late ? 1 : 0;
}
