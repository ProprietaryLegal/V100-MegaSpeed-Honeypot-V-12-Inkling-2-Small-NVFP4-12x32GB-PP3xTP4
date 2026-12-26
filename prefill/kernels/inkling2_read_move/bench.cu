// SPDX-License-Identifier: Apache-2.0
// The time of read_move.cu's launches as they run: recorded on four cards at once, in the order of a model's halves, a launch between any two that empties the caches.
// Several builds of the library run in turn in one process. A measurement, not part of the engine; random numbers, no weights. Times of one card standing in for four mean nothing.
//
//   bench ROWS ROUNDS LIBRARY[:grid][:pull|:push] ...
//
// pull: the other cards' parts are read from their memory. push: they lie in this card's memory already, as after a producer that stores every row at its owner; the three
// rows before this card's first are read at the card before it.
#include <cuda.h>
#include <cuda_runtime.h>
#include <dlfcn.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <string>
#include <vector>

#include "read_move.h"

namespace {
constexpr int Cards = 4, Layers = 48;
constexpr int64_t H = 4608, RowHalf = H * 2, RowFloat = H * 4, Sweep = 16 << 20, Tokens = 4096;

void must(int code, const char* what, int line) {
  if (code) {
    std::printf("FAILED %s, code %d, line %d\n", what, code, line);
    std::exit(2);
  }
}
#define DO(x) must(static_cast<int>(x), #x, __LINE__)

// FP16 numbers between 0.5 and 2 with both signs, or FP32 ones.
__global__ void fill(uint32_t* p, int64_t words, bool halves) {
  for (int64_t i = blockIdx.x * int64_t{blockDim.x} + threadIdx.x; i < words; i += int64_t{gridDim.x} * blockDim.x) {
    const uint32_t v = uint32_t(i) * 2654435761u ^ uint32_t(i >> 7) * 40503u;
    p[i] = halves ? (v & 0x87ff87ffu) + 0x38003800u : (v & 0x80ffffffu) + 0x3f000000u;
  }
}
// Reads more than the second-level cache holds.
__global__ void sweep(const uint4* p, int64_t n, uint32_t* out) {
  uint32_t sum = 0;
  for (int64_t i = blockIdx.x * int64_t{blockDim.x} + threadIdx.x; i < n; i += int64_t{gridDim.x} * blockDim.x) {
    const uint4 v = __ldcg(p + i);
    sum += v.x ^ v.y ^ v.z ^ v.w;
  }
  if (sum == 0x12345678u) *out = sum;
}

struct Variant {
  std::string name;
  int grid = 0;
  bool push = false;
  int (*move)(const inkling2_read_move_args*, void*) = nullptr;
  int (*prepare)(const void*, const void*, const void*, int, const void* const*, int, void*, void*) = nullptr;
  int64_t (*weights_bytes)(int, int) = nullptr;
  char* weights[Cards][4][3] = {};  // [queries][later ones]
};
struct Card {
  int device;
  char *part, *inbox[Cards], *partial, *blocks, *ahead, *feature, *feature_sum, *history, *x, *hold, *flags, *sweep, *head, *token, *table;
  uint32_t* late;
  cudaStream_t stream;
  cudaEvent_t begin, end;
};
struct Half {
  int done, queries, next;
  bool tokens, set, block, feature;
};
// The launches of schedule.py: before the attention of layer l (l = 48: the end), and before its experts.
Half before_attention(int l) {
  if (l == Layers) return {8, 1, 0, false, false, false, false};
  const int k = l % 6;
  return {(l + 5) / 6, k == 5 ? 3 : 1, k == 5 ? 0 : k == 4 ? 2 : 1, l == 0, false, k == 0, k == 5};
}
Half before_experts(int l) { return {(l + 6) / 6, 1, l % 6 == 3 || l % 6 == 4 ? 2 : 1, false, l % 6 == 0, false, false}; }
}  // namespace

int main(int argc, char** argv) {
  if (argc < 4) return std::printf("bench ROWS ROUNDS LIBRARY[:grid][:pull|:push] ...\n"), 1;
  const int rows = std::atoi(argv[1]), rounds = std::atoi(argv[2]), own = rows / Cards;
  int have = 0;
  DO(cudaGetDeviceCount(&have));
  const bool real = have >= Cards;
  Card card[Cards];
  uint32_t* gun;
  DO(cudaHostAlloc(&gun, 4096, cudaHostAllocMapped | cudaHostAllocPortable));
  *gun = 0;
  uint32_t fired = 0, step = 0;
  for (int r = 0; r < Cards; ++r) {
    Card& c = card[r];
    c.device = real ? r : 0;
    DO(cudaSetDevice(c.device));
    if (real)
      for (int p = 0; p < Cards; ++p)
        if (p != r) DO(cudaDeviceEnablePeerAccess(p, 0));
    auto take = [&](char*& p, int64_t bytes, int kind) {  // kind 0: zeros, 1: FP16, 2: FP32
      DO(cudaMalloc(&p, bytes));
      DO(cudaMemset(p, 0, bytes));
      if (kind) fill<<<256, 256>>>(reinterpret_cast<uint32_t*>(p), bytes / 4, kind == 1);
    };
    take(c.part, rows * RowHalf, 1);
    for (int s = 0; s < Cards; ++s) take(c.inbox[s], own * RowHalf, 1);
    take(c.partial, own * RowFloat, 2);
    take(c.blocks, 8 * own * RowHalf, 1);
    take(c.ahead, own * int64_t{INKLING2_AHEAD_PLACES} * INKLING2_AHEAD_ROW, 0);
    take(c.feature, own * RowHalf, 0);
    take(c.feature_sum, own * RowFloat, 2);
    take(c.token, rows * 4, 0);
    take(c.table, Tokens * RowHalf / Cards, 1);
    take(c.history, 32 * RowHalf, 1);
    take(c.x, 3 * rows * RowHalf, 0);
    take(c.hold, 3 * RowHalf, 0);
    take(c.flags, 4096, 0);
    take(c.sweep, Sweep, 1);
    take(c.head, 16, 0);
    DO(cudaHostAlloc(&c.late, 4096, cudaHostAllocMapped | cudaHostAllocPortable));
    c.late[0] = c.late[1] = 0;
    DO(cudaStreamCreate(&c.stream));
    DO(cudaEventCreate(&c.begin));
    DO(cudaEventCreate(&c.end));
    DO(cudaDeviceSynchronize());
  }
  std::vector<Variant> all;
  for (int i = 3; i < argc; ++i) {
    Variant v;
    v.name = argv[i];
    std::string rest = v.name;
    for (size_t at; (at = rest.rfind(':')) != std::string::npos; rest.resize(at)) {
      const std::string word = rest.substr(at + 1);
      if (word == "push") v.push = true;
      else if (word != "pull") v.grid = std::atoi(word.c_str());
    }
    void* so = dlopen(rest.find('/') == std::string::npos ? ("./" + rest).c_str() : rest.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!so) return std::printf("%s\n", dlerror()), 1;
    v.move = reinterpret_cast<decltype(v.move)>(dlsym(so, "inkling2_read_move"));
    v.prepare = reinterpret_cast<decltype(v.prepare)>(dlsym(so, "inkling2_read_move_prepare"));
    v.weights_bytes = reinterpret_cast<decltype(v.weights_bytes)>(dlsym(so, "inkling2_read_move_weights_bytes"));
    if (!v.move || !v.prepare || !v.weights_bytes) return std::printf("%s: not this library\n", rest.c_str()), 1;
    for (int r = 0; r < Cards; ++r) {
      DO(cudaSetDevice(card[r].device));
      char* raw;  // numbers whose lower halves are zero, as the file's taps and norms
      DO(cudaMalloc(&raw, 4 * RowFloat));
      fill<<<256, 256>>>(reinterpret_cast<uint32_t*>(raw), 4 * RowFloat / 4, false);
      DO(cudaDeviceSynchronize());
      std::vector<uint32_t> words(4 * H);
      DO(cudaMemcpy(words.data(), raw, 4 * RowFloat, cudaMemcpyDeviceToHost));
      for (uint32_t& w : words) w &= 0xffff0000u;
      DO(cudaMemcpy(raw, words.data(), 4 * RowFloat, cudaMemcpyHostToDevice));
      const void* const later[2] = {raw, raw + RowFloat};
      for (int q : {1, 3})
        for (int next = 0; next < 3; ++next) {
          char*& w = v.weights[r][q][next];
          DO(cudaMalloc(&w, v.weights_bytes(q, next)));
          DO(v.prepare(raw, raw, raw, q, later, next, w, card[r].stream));
        }
      DO(cudaFree(raw));
    }
    all.push_back(v);
  }
  cudaDeviceProp prop;
  DO(cudaGetDeviceProperties(&prop, 0));
  std::printf("%s, %d cards%s, %d rows a chunk, medians of %d\n", prop.name, have, real ? "" : " (ONE CARD FOR FOUR: times mean nothing)", rows, rounds);

  auto launch = [&](const Variant& v, int r, const Half& h, int number) {
    const Card& c = card[r];
    inkling2_read_move_args a{};
    a.head = c.head, a.rows = rows, a.self = r, a.number = number, a.from = h.tokens ? INKLING2_FROM_TOKENS : INKLING2_FROM_PARTS, a.set = h.set;
    a.done = h.done, a.queries = h.queries, a.next = h.next, a.everywhere = 1, a.grid = v.grid;
    a.place[0] = 4, a.place[1] = 1, a.place[2] = 3, a.next_place[0] = 0, a.next_place[1] = 5;
    if (!real && !a.grid && own > 20) a.grid = 20;
    for (int s = 0; s < Cards; ++s) {
      a.part[s] = v.push && s != r ? c.inbox[s] : card[s].part + r * own * RowHalf;
      a.edge[s] = !r ? nullptr : v.push && s != r - 1 ? card[r - 1].inbox[s] + (own - 3) * RowHalf : card[s].part + (r * own - 3) * RowHalf;
      a.history[s] = card[s].history, a.x[s] = card[s].x, a.flags[s] = card[s].flags, a.table[s] = card[s].table;
    }
    a.weights = v.weights[r][h.queries][h.next], a.partial = c.partial, a.blocks = c.blocks, a.ahead = c.ahead, a.token = c.token;
    a.block = h.block ? c.blocks + h.done * own * RowHalf : nullptr;
    if (h.feature) a.feature = c.feature, a.feature_sum = c.feature_sum, a.tap = 0.1f;
    a.hold = c.hold, a.late = c.late, a.limit = int64_t{1} << 33;
    DO(v.move(&a, c.stream));
  };
  // A graph a card: the halves with a sweep before each, or the sweeps alone.
  struct Graph {
    cudaGraph_t graph[Cards];
    cudaGraphExec_t exec[Cards];
  };
  auto record = [&](const Variant* v, const std::vector<Half>& halves) {
    Graph g;
    for (int r = 0; r < Cards; ++r) {
      DO(cudaSetDevice(card[r].device));
      DO(cudaStreamBeginCapture(card[r].stream, cudaStreamCaptureModeRelaxed));
      for (size_t i = 0; i < halves.size(); ++i) {
        sweep<<<160, 256, 0, card[r].stream>>>(reinterpret_cast<const uint4*>(card[r].sweep), Sweep / 16, reinterpret_cast<uint32_t*>(card[r].hold));
        if (v) launch(*v, r, halves[i], static_cast<int>(i));
      }
      DO(cudaGetLastError());
      DO(cudaStreamEndCapture(card[r].stream, &g.graph[r]));
      DO(cudaGraphInstantiate(&g.exec[r], g.graph[r], 0));
    }
    return g;
  };
  // Milliseconds of the slowest card; all start behind one word in host memory.
  auto play = [&](const Graph& g) {
    ++fired, ++step;
    for (int r = 0; r < Cards; ++r) {
      Card& c = card[r];
      const int32_t head[4] = {static_cast<int32_t>(step), 0, static_cast<int32_t>(step * rows), rows};
      DO(cudaSetDevice(c.device));
      DO(cudaMemcpyAsync(c.head, head, sizeof head, cudaMemcpyHostToDevice, c.stream));
      if (real) DO(cuStreamWaitValue32(c.stream, reinterpret_cast<CUdeviceptr>(gun), fired, CU_STREAM_WAIT_VALUE_GEQ));
      DO(cudaEventRecord(c.begin, c.stream));
      DO(cudaGraphLaunch(g.exec[r], c.stream));
      DO(cudaEventRecord(c.end, c.stream));
    }
    *static_cast<volatile uint32_t*>(gun) = fired;
    float worst = 0;
    for (int r = 0; r < Cards; ++r) {
      float ms;
      DO(cudaEventSynchronize(card[r].end));
      DO(cudaEventElapsedTime(&ms, card[r].begin, card[r].end));
      worst = std::max(worst, ms);
      if (card[r].late[0]) std::printf("card %d gave up: %#x in launch %u\n", r, card[r].late[0], card[r].late[1]), std::exit(3);
    }
    return worst;
  };

  std::vector<std::pair<std::string, std::vector<Half>>> parts;
  std::vector<Half> model;
  for (int l = 0; l < Layers; ++l) model.push_back(before_attention(l)), model.push_back(before_experts(l));
  model.push_back(before_attention(Layers));
  parts.push_back({"a chunk through the whole model, 97 launches", model});
  auto same = [](Half h) { return std::vector<Half>(16, h); };
  parts.push_back({"one: 1 block, 1 query, 1 later", same({1, 1, 1, false, false, false, false})});
  parts.push_back({"one: 4 blocks, 1 query, 1 later", same({4, 1, 1, false, false, false, false})});
  parts.push_back({"one: 8 blocks, 1 query, 1 later", same({8, 1, 1, false, false, false, false})});
  parts.push_back({"one: 8 blocks, 1 query, 2 later", same({8, 1, 2, false, false, false, false})});
  parts.push_back({"one: 1 block, 3 queries, feature", same({1, 3, 0, false, false, false, true})});
  parts.push_back({"one: 8 blocks, 3 queries, feature", same({8, 3, 0, false, false, false, true})});
  for (const auto& [name, halves] : parts) {
    std::vector<Graph> graph{record(nullptr, halves)};
    for (const Variant& v : all) graph.push_back(record(&v, halves));
    std::vector<std::vector<float>> ms(graph.size());
    for (int round = 0; round < rounds + 2; ++round)
      for (size_t i = 0; i < graph.size(); ++i) {
        const float t = play(graph[i]);
        if (round > 1) ms[i].push_back(t);
      }
    std::vector<float> median;
    for (auto& t : ms) std::sort(t.begin(), t.end()), median.push_back(t[t.size() / 2]);
    std::printf("%s (sweeps alone %.3f ms)\n", name.c_str(), median[0]);
    for (size_t i = 0; i < all.size(); ++i)
      std::printf("  %-34s %8.4f ms a launch   %8.3f ms in all   (fastest %.3f, slowest %.3f)\n", all[i].name.c_str(), (median[i + 1] - median[0]) / halves.size(), median[i + 1] - median[0],
                  ms[i + 1].front() - median[0], ms[i + 1].back() - median[0]);
    std::fflush(stdout);
    for (const Graph& g : graph)
      for (int r = 0; r < Cards; ++r) DO(cudaGraphExecDestroy(g.exec[r])), DO(cudaGraphDestroy(g.graph[r]));
  }
  std::printf("BENCH: done\n");
  return 0;
}
