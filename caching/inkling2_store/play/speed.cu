// SPDX-License-Identifier: Apache-2.0
// How long the store takes, on as many cards as its plan has. Figures, no test of right and wrong but one: what comes back is what was there.
//   speed PLAN [TOKENS [MIB]]       PLAN: a layout written by store.py; TOKENS of the chat (100000); MIB the reading kernels read a pass (512)
//   save      a whole chat and a mark, from the snap to the last byte in host memory; then what the end of a turn costs: 500 new tokens and a mark
//   bring     the same chat into a seat that has nothing of it; into one that has all but the mark; and a turn that goes on where the seat stands
//   grow      a row of memory more, from the order to the flag
//   launch    how long a thread stands in the driver for a recorded graph of 130 launches on every card, alone and while the store saves, brings and moves memory
//   read      how long a kernel takes to read 512 MiB of its card, alone and beside the store
#include <atomic>
#include <chrono>
#include <memory>
#include <thread>

#include "../measure/common.cuh"
#include "plan.h"

using namespace ink::store;

__global__ void nothing() {}
__global__ void fill(uint32_t* p, size_t words, uint32_t seed) {
  for (size_t i = blockIdx.x * size_t{256} + threadIdx.x; i < words; i += gridDim.x * size_t{256}) p[i] = uint32_t(i) * 2654435761u + seed;
}
__global__ void compare(const uint32_t* p, size_t words, uint32_t seed, uint32_t* wrong) {
  uint32_t bad = 0;
  for (size_t i = blockIdx.x * size_t{256} + threadIdx.x; i < words; i += gridDim.x * size_t{256}) bad += p[i] != uint32_t(i) * 2654435761u + seed;
  if (bad) atomicAdd(wrong, bad);
}
__global__ void read_all(const char* base, size_t bytes, uint32_t* out) {
  constexpr int Ahead = 8;
  const size_t tile = size_t{256} * 16 * Ahead;
  uint32_t x = 0;
  for (size_t at = blockIdx.x * tile; at + tile <= bytes; at += gridDim.x * tile) {
    uint4 v[Ahead];
#pragma unroll
    for (int i = 0; i < Ahead; ++i) v[i] = *reinterpret_cast<const uint4*>(base + at + threadIdx.x * 16 + size_t{256} * 16 * i);
#pragma unroll
    for (int i = 0; i < Ahead; ++i) x ^= v[i].x ^ v[i].w;
  }
  if (x == 0x12345678) *out = x;
}

static cudaGraphExec_t graph(int nodes) {
  cudaGraph_t g;
  OK(cudaGraphCreate(&g, 0));
  cudaGraphNode_t before = nullptr;
  for (int i = 0; i < nodes; ++i) {
    cudaKernelNodeParams p{};
    p.func = reinterpret_cast<void*>(nothing), p.gridDim = dim3(1), p.blockDim = dim3(1);
    cudaGraphNode_t node;
    OK(cudaGraphAddKernelNode(&node, g, i ? &before : nullptr, i ? 1 : 0, &p));
    before = node;
  }
  cudaGraphExec_t e;
  OK(cudaGraphInstantiate(&e, g, 0));
  OK(cudaGraphDestroy(g));
  return e;
}

struct Rig {
  Layout layout;
  const PlanC plan;
  Store store;
  const int cards;
  std::vector<cudaStream_t> work, busy;
  std::vector<cudaGraphExec_t> round;
  std::vector<char*> big;
  std::vector<uint32_t*> out;

  const size_t reads;

  Rig(Layout l, int devices, size_t reads_) : layout(std::move(l)), plan(layout.ready(devices)), store(plan), cards(plan.stages * Board), reads(reads_) {
    for (int c = 0; c < cards; ++c) {
      on(c);
      work.emplace_back(), busy.emplace_back(), big.emplace_back(), out.emplace_back();
      OK(cudaStreamCreate(&work.back()));
      OK(cudaStreamCreate(&busy.back()));
      OK(cudaMalloc(&big.back(), reads));
      OK(cudaMemset(big.back(), 1, reads));
      OK(cudaMalloc(&out.back(), 256));
      OK(cudaMemset(out.back(), 0, 256));
      round.push_back(graph(130));
    }
  }
  void on(int c) const { OK(cudaSetDevice(plan.device[c])); }
  char* line(int c, int seat, int l) const { return store.far(c) + seat * layout.seat_bytes(c / Board) + layout.far(c / Board)[size_t(l)].at; }
  double token_bytes() const {
    double n = 0;
    for (const auto& stage : layout.lines)
      for (const LineC& l : stage) n += Board * double(l.bytes) / l.places;
    return n;
  }
  int pieces() const {  // of a row
    int n = 0;
    for (const auto& stage : layout.lines) n += Board * int(stage.size());
    return n;
  }
  int64_t mark_bytes() const {
    int64_t n = 0;
    for (int s = 0; s < plan.stages; ++s)
      for (int i = 0; i < plan.stage[s].rings; ++i) n += Board * int64_t(plan.stage[s].ring[i].keep) * plan.stage[s].ring[i].row_bytes;
    return n;
  }
  template <class Job>
  void until(const Job& flag, const char* what) const {
    for (const double t = now_us(); flag.load(std::memory_order_acquire) == UnderWay;) {
      if (store.fault()) say(false, store.fault());
      if (now_us() - t > 30e6) say(false, std::string(what) + ": nothing for 30 seconds");
      std::this_thread::sleep_for(std::chrono::microseconds(10));
    }
    if (flag.load() != Done) say(false, std::string(what) + ": no room");
  }
  size_t words(int c, int l, int32_t places) const { return size_t(layout.lines[c / Board][l].upto(places)) / 4; }
  void rows(int seat, int32_t places, uint32_t salt) const {  // the content only has to be known, not to be sense
    for (int c = 0; c < cards; ++c) {
      on(c);
      for (int l = 0; l < plan.stage[c / Board].lines; ++l) fill<<<640, 256, 0, work[c]>>>(reinterpret_cast<uint32_t*>(line(c, seat, l)), words(c, l, places), salt + c * 100 + l);
    }
  }
  bool same(int seat, int32_t places, uint32_t salt) const {
    uint32_t wrong = 0;
    for (int c = 0; c < cards; ++c) {
      on(c);
      for (int l = 0; l < plan.stage[c / Board].lines; ++l) compare<<<640, 256, 0, work[c]>>>(reinterpret_cast<const uint32_t*>(line(c, seat, l)), words(c, l, places), salt + c * 100 + l, out[c]);
      uint32_t w;
      OK(cudaMemcpyAsync(&w, out[c], 4, cudaMemcpyDeviceToHost, work[c]));
      OK(cudaStreamSynchronize(work[c]));
      wrong += w;
    }
    return !wrong;
  }
  // Milliseconds from the first snap until all of it is in host memory.
  double save(int seat, const std::vector<Token>& text, int32_t at) {
    for (int c = 0; c < cards; ++c) OK(cudaStreamSynchronize(work[c]));
    Keep k;
    k.seat = seat, k.tokens = text.data(), k.at = at;
    for (int s = 0; s < plan.stages; ++s)
      if (!store.reserve(k, s)) say(false, "no place for a mark");
    const double t = now_us();
    store.post(k);
    for (int c = 0; c < cards; ++c) on(c), OK(Store::snap(&k.snapped[c], work[c]));
    until(k.state, "a keep");
    return (now_us() - t) / 1000;
  }
  struct Came { double ready[MostStages], all; int32_t seat, at; };
  Came bring(const std::vector<Token>& text) {
    Bring b;
    b.tokens = text.data(), b.count = b.places = int32_t(text.size());
    Came out{};
    const double t = now_us();
    store.post(b);
    for (int left = plan.stages; left;) {
      left = 0;
      for (int s = 0; s < plan.stages; ++s)
        if (!out.ready[s]) {
          if (b.ready[s].load(std::memory_order_acquire) == Done) out.ready[s] = (now_us() - t) / 1000;
          else ++left;
        }
      if (store.fault()) say(false, store.fault());
      if (now_us() - t > 30e6) say(false, "a bring: nothing for 30 seconds");
    }
    until(b.state, "a bring");
    out.all = (now_us() - t) / 1000, out.seat = b.seat, out.at = b.at;
    return out;
  }
  void let_go(int seat, const std::vector<Token>& text, int32_t count, int32_t high) {
    LetGo l;
    l.seat = seat, l.tokens = text.data(), l.count = count, l.high = high;
    store.post(l);
    until(l.state, "letting go");
  }
};

int main(int argc, char** argv) {
  if (argc < 2) say(false, "usage: speed PLAN [TOKENS [MIB]]");
  const int32_t tokens = argc > 2 ? std::atoi(argv[2]) : 100000;
  int devices;
  OK(cudaGetDeviceCount(&devices));
  cudaDeviceProp prop;
  OK(cudaGetDeviceProperties(&prop, 0));
  const double t0 = now_us();
  std::unique_ptr<Rig> rig;
  try {
    rig = std::make_unique<Rig>(Layout::file(argv[1]), devices, size_t(argc > 3 ? std::atoi(argv[3]) : 512) * MiB);
  } catch (const std::exception& e) {
    say(false, e.what());
  }
  Rig& r = *rig;
  const double chat = r.token_bytes() * tokens / 1e9, mark = double(r.mark_bytes()) / 1e9;
  std::printf("%d cards (%s), %d stages, %d seats, %d rows; the store opened in %.1f s. A chat of %d tokens is %.2f GB, a mark %.3f GB\n", r.cards, prop.name, r.plan.stages, r.plan.seats, r.plan.rows, (now_us() - t0) / 1e6, tokens,
              chat, mark);
  std::fflush(stdout);

  // Beside the store, if asked for: kernels that read their card, and a thread that launches a round on every card as the runner does.
  auto beside = [&](auto work) {
    std::atomic<bool> stop{false};
    std::vector<double> launches;
    std::vector<std::vector<double>> reads(r.cards);
    std::vector<std::thread> t;
    for (int c = 0; c < r.cards; ++c)
      t.emplace_back([&, c] {
        r.on(c);
        std::vector<cudaEvent_t> e(4);
        for (auto& x : e) OK(cudaEventCreate(&x));
        for (int i = 0; !stop || i < 8; ++i) {
          if (i >= 3) {
            OK(cudaEventSynchronize(e[(i - 2) % 4]));
            float ms;
            OK(cudaEventElapsedTime(&ms, e[(i - 3) % 4], e[(i - 2) % 4]));
            reads[c].push_back(ms * 1000);
          }
          read_all<<<640, 256, 0, r.busy[c]>>>(r.big[c], r.reads, r.out[c] + 8);
          OK(cudaEventRecord(e[i % 4], r.busy[c]));
        }
        OK(cudaStreamSynchronize(r.busy[c]));
        for (auto& x : e) OK(cudaEventDestroy(x));
      });
    std::thread launcher([&] {
      while (!stop) {
        for (int c = 0; c < r.cards; ++c) {
          const double a = now_us();
          OK(cudaGraphLaunch(r.round[c], r.work[c]));
          launches.push_back(now_us() - a);
        }
        std::this_thread::sleep_for(std::chrono::microseconds(1500));
      }
    });
    work();
    stop = true;
    for (auto& x : t) x.join();
    launcher.join();
    std::vector<double> all;
    for (auto& v : reads) all.insert(all.end(), v.begin(), v.end());
    std::printf("    a launch  %s\n    a reading %s\n", spread(launches).c_str(), spread(all).c_str());
    std::fflush(stdout);
  };

  std::vector<Token> text(tokens + 1);
  auto new_text = [&](int salt) {
    for (int32_t i = 0; i <= tokens; ++i) text[i] = (i * 7 + salt) % 200000;
  };
  auto once = [&](int round, bool words) {
    new_text(round);
    const Rig::Came first = r.bring(text);
    if (first.at) say(false, "a new text was found");
    r.rows(first.seat, tokens, round * 7919);
    const double s = r.save(first.seat, text, tokens);
    r.let_go(first.seat, text, tokens, tokens);
    // One turn goes on where the chat stands; a second one with the same prompt gets everything from host memory, into another seat.
    const Rig::Came stays = r.bring(text), b = r.bring(text);
    if (stays.seat != first.seat || stays.at != tokens || b.seat == first.seat || b.at != tokens) say(false, "the chat was not found again");
    r.let_go(stays.seat, text, 0, tokens);
    if (words) say(r.same(b.seat, tokens, round * 7919), "every word of the far rows came back");
    // The end of a turn: 500 tokens more and a mark. Then the next turn in the same seat, first where it stands, then through the mark, because a hundred guesses have written over the last rows.
    text.resize(tokens + 502);
    for (int32_t i = tokens + 1; i < tokens + 502; ++i) text[i] = i % 1000;
    const double small = r.save(b.seat, text, tokens + 501);
    r.let_go(b.seat, text, tokens + 501, tokens + 501);
    const Rig::Came warm = r.bring(text);
    r.let_go(warm.seat, text, tokens + 501, tokens + 601);
    const Rig::Came near = r.bring(text);
    if (warm.seat != b.seat || near.seat != b.seat || warm.at != tokens + 501 || near.at != tokens + 501) say(false, "the next turn is not in its chat's seat");
    r.let_go(near.seat, text, 0, tokens + 501);
    std::printf("  save the chat %7.1f ms = %5.1f GB/s; end of a turn %5.2f ms; bring the chat %7.1f ms = %5.1f GB/s (stages ready after", s, (chat + mark) * 1000 / s, small, b.all, (chat + mark) * 1000 / b.all);
    for (int st = 0; st < r.plan.stages; ++st) std::printf(" %.1f", b.ready[st]);
    std::printf("); only the mark %5.2f ms; where it stands %5.3f ms\n", near.all, warm.all);
    std::fflush(stdout);
    text.resize(tokens + 1);
  };
  std::printf("== alone\n");
  for (int i = 0; i < 4; ++i) once(i, i == 3);
  std::printf("== nobody works, beside a launching thread and reading kernels\n");
  beside([] { std::this_thread::sleep_for(std::chrono::milliseconds(300)); });
  std::printf("== the store beside them\n");
  beside([&] {
    for (int i = 4; i < 7; ++i) once(i, false);
  });
  // Row by row under one seat, the first half alone.
  new_text(100);
  text.resize(100);
  const int seat = r.bring(text).seat;
  const Rows all = r.layout.rows();
  const int32_t most = std::min(r.plan.rows, all.most());
  auto grow = [&](int32_t from, int32_t to) {
    std::vector<double> ms;
    for (int32_t row = from + 1; row <= to; ++row) {
      Grow g;
      g.seat = seat, g.places = all.places(row);
      const double t = now_us();
      r.store.post(g);
      r.until(g.state, "growing");
      if (now_us() - t > 300) ms.push_back(now_us() - t);  // the seat's own rows cost nothing
    }
    if (!ms.empty()) std::printf("  a row of %d pieces: %s\n", r.pieces(), spread(ms).c_str());
  };
  std::printf("== grow\n");
  grow(0, most / 2);
  std::printf("== grow beside them\n");
  beside([&] { grow(most / 2, most); });
  r.let_go(seat, text, 100, 100);
  std::printf("RESULT PASS\n");
  std::fflush(stdout);
  rig.reset();
  return 0;
}
