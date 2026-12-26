// SPDX-License-Identifier: Apache-2.0
// Seats that grow page by page: what it costs to put card memory behind addresses, and whom it holds up.
//   pages [PASSES]
//   sizes   make, map, open to the card (cuMemSetAccess), unmap, by the size of a piece
//   waits   the same calls while a kernel on the card waits for a word from the host: they must come back before the word is written, or a round that was launched
//           ahead (FRAME.md) would stand still for ever. The kernel has a time limit
//   late    a kernel, and a recorded graph, that were launched before there was memory behind an address, use it once it is there: a round is launched ahead, then the
//           conversation gets its next page, then the round learns its position
//   launch  how long the thread that launches rounds (a recorded graph of 130 launches, a single launch) stands in the driver while another thread puts pages
//           under a seat: of the same card, of another one
//   side    several cards at once, a thread each: does the driver let them side by side?
//   speed   a kernel reads the keys and values of 200,000 positions, 16 lines of them 256 MiB apart, on pages and in one plain block
//   others  the neighbours' kernels and the copy engines on pages
#include <atomic>
#include <cstring>
#include <thread>

#include "common.cuh"

constexpr size_t Step = size_t{1} << 28;  // from one line of a seat to the next: 1,048,576 positions of 256 bytes
constexpr int Lines = 16;                 // of the last stage: four layers that see everything, two heads, keys and values
constexpr size_t PerLine = 25 * Page;     // 204,800 positions

__global__ void nothing() {}
__global__ void tick(uint32_t* at) { *at += 1; }
__global__ void wait_for(volatile uint32_t* word, volatile uint32_t* said, long long limit) {
  const long long t0 = clock64();
  while (!*word)
    if (clock64() - t0 > limit) {
      *said = 2;
      return;
    }
  *said = 1;
}
__global__ void write_when_told(volatile uint32_t* word, uint32_t* page, volatile uint32_t* said, long long limit) {  // 256 threads: every 16 KiB of the page's 2 MiB
  const long long t0 = clock64();
  bool told = true;
  while (!*word)
    if (clock64() - t0 > limit) {
      told = false;
      break;
    }
  if (!told) {
    if (threadIdx.x == 0) *said = 2;
    return;
  }
  for (int i = 0; i < 2; ++i) page[(threadIdx.x * 2 + i) * 1024] = threadIdx.x * 2 + i + 77;
  if (threadIdx.x == 0) *said = 1;
}
__device__ __forceinline__ uint32_t want(size_t at) { return uint32_t(at >> 4) * 2654435761u + uint32_t(at >> 36); }
__global__ void write_lines(char* base, size_t step, size_t bytes) {
  constexpr size_t Tile = 256 * 16;
  for (size_t t = blockIdx.x; t * Tile < bytes; t += gridDim.x) {
    const size_t whole = blockIdx.y * step + t * Tile + threadIdx.x * 16;
    *reinterpret_cast<uint4*>(base + whole) = make_uint4(want(whole), want(whole) + 1, want(whole) + 2, want(whole) + 3);
  }
}
// Reads every 16 bytes once, eight loads under way a thread. `wrong` counts words that are not what write_lines wrote (with `from`: the address they had there).
__global__ void read_lines(const char* base, size_t step, size_t bytes, int lines, uint32_t* wrong) {
  constexpr int Ahead = 8;
  const size_t tile = size_t{256} * 16 * Ahead, tiles = bytes / tile;
  uint32_t bad = 0;
  for (size_t t = blockIdx.x; t < tiles * lines; t += gridDim.x) {
    const size_t whole = (t / tiles) * step + (t % tiles) * tile + threadIdx.x * 16;
    uint4 v[Ahead];
#pragma unroll
    for (int i = 0; i < Ahead; ++i) v[i] = *reinterpret_cast<const uint4*>(base + whole + size_t{256} * 16 * i);
#pragma unroll
    for (int i = 0; i < Ahead; ++i) {
      const uint32_t w = want(whole + size_t{256} * 16 * i);
      bad += (v[i].x != w) + (v[i].w != w + 3);
    }
  }
  if (bad) atomicAdd(wrong, bad);
}

struct Seat {  // pieces of `piece` bytes under the first PerLine bytes of every line
  Range range;
  std::vector<CUmemGenericAllocationHandle> h;
  size_t piece;
  Seat(int device, const std::vector<int>& who, size_t piece_) : range(Step * Lines, who), piece(piece_) {
    for (size_t i = 0; i < Lines * PerLine / piece; ++i) h.push_back(make(device, piece));
  }
  size_t place(size_t i) const { return i / (PerLine / piece) * Step + i % (PerLine / piece) * piece; }
  void in() {
    for (size_t i = 0; i < h.size(); ++i) range.map(place(i), h[i], piece), range.open(place(i), piece);
  }
  void out() {
    for (size_t i = 0; i < h.size(); ++i) range.unmap(place(i), piece);
  }
  void close() {
    for (auto x : h) OK(cuMemRelease(x));
    range.close();
  }
};

template <class F>
static double timed(std::vector<double>& to, F f) {
  const double t = now_us();
  f();
  to.push_back(now_us() - t);
  return to.back();
}

static void sizes() {
  std::printf("== sizes (card 0 idle)\n");
  for (size_t piece : {Page, 2 * Page, 4 * Page, 16 * Page}) {
    const size_t n = 64 * Page / piece;
    std::vector<double> m, a, o, u, r;
    Range range(64 * Step, {0});
    std::vector<CUmemGenericAllocationHandle> h(n);
    for (int pass = 0; pass < 2; ++pass) {
      for (size_t i = 0; i < n; ++i) timed(m, [&] { h[i] = make(0, piece); });
      for (size_t i = 0; i < n; ++i) timed(a, [&] { range.map(i * Step, h[i], piece); });
      for (size_t i = 0; i < n; ++i) timed(o, [&] { range.open(i * Step, piece); });
      for (size_t i = 0; i < n; ++i) timed(u, [&] { range.unmap(i * Step, piece); });
      for (size_t i = 0; i < n; ++i) timed(r, [&] { OK(cuMemRelease(h[i])); });
    }
    range.close();
    std::printf(" pieces of %3zu MiB\n  make   %s\n  map    %s\n  open   %s\n  unmap  %s\n  let go %s\n", piece / MiB, spread(m).c_str(), spread(a).c_str(), spread(o).c_str(),
                spread(u).c_str(), spread(r).c_str());
  }
}

static void waits() {
  std::printf("== waits\n");
  uint32_t* word;
  OK(cudaHostAlloc(&word, 256, 0));
  word[0] = word[16] = 0;
  cudaStream_t s;
  OK(cudaStreamCreate(&s));
  wait_for<<<1, 1, 0, s>>>(word, word + 16, 3'000'000'000ll);  // about 2 s
  const double t = now_us();
  while (now_us() - t < 20'000) {}  // the kernel runs by now
  std::vector<double> a, o, u, m, r;
  Range range(8 * Step, {0});
  bool early = true;
  for (int i = 0; i < 24; ++i) {
    CUmemGenericAllocationHandle h{};
    timed(m, [&] { h = make(0, Page); });
    timed(a, [&] { range.map(i % 8 * Step, h, Page); });
    timed(o, [&] { range.open(i % 8 * Step, Page); });
    timed(u, [&] { range.unmap(i % 8 * Step, Page); });
    timed(r, [&] { OK(cuMemRelease(h)); });
  }
  early = reinterpret_cast<volatile uint32_t*>(word)[16] == 0;
  const double took = now_us() - t - 20'000;
  reinterpret_cast<volatile uint32_t*>(word)[0] = 1;
  OK(cudaStreamSynchronize(s));
  range.close();
  std::printf("  make   %s\n  map    %s\n  open   %s\n  unmap  %s\n  let go %s\n", spread(m).c_str(), spread(a).c_str(), spread(o).c_str(), spread(u).c_str(), spread(r).c_str());
  say(early && word[16] == 1, "waits: 24 pieces came and went in " + std::to_string(took / 1000) + " ms while a kernel waited for the host, and it got its word");
}

static void late() {
  std::printf("== late\n");
  uint32_t* word;
  OK(cudaHostAlloc(&word, 256, 0));
  cudaStream_t s;
  OK(cudaStreamCreate(&s));
  Range range(4 * Step, {0});
  for (int way = 0; way < 2; ++way) {
    word[0] = word[16] = 0;
    uint32_t* page = reinterpret_cast<uint32_t*>(range.base + (way + 1) * Step);
    volatile uint32_t *w = word, *said = word + 16;
    long long limit = 3'000'000'000ll;
    cudaGraphExec_t e = nullptr;
    if (way == 0) {
      write_when_told<<<1, 256, 0, s>>>(w, page, said, limit);
    } else {
      cudaGraph_t g;
      cudaGraphNode_t node;
      void* args[] = {&w, &page, &said, &limit};
      cudaKernelNodeParams p{};
      p.func = reinterpret_cast<void*>(write_when_told), p.gridDim = dim3(1), p.blockDim = dim3(256), p.kernelParams = args;
      OK(cudaGraphCreate(&g, 0));
      OK(cudaGraphAddKernelNode(&node, g, nullptr, 0, &p));
      OK(cudaGraphInstantiate(&e, g, 0));
      OK(cudaGraphDestroy(g));
      OK(cudaGraphLaunch(e, s));
    }
    const double t = now_us();
    while (now_us() - t < 20'000) {}  // it runs by now, and there is nothing behind its address yet
    const CUmemGenericAllocationHandle h = make(0, Page);
    range.map((way + 1) * Step, h, Page);
    range.open((way + 1) * Step, Page);
    reinterpret_cast<volatile uint32_t*>(word)[0] = 1;
    OK(cudaStreamSynchronize(s));
    std::vector<uint32_t> v(Page / 4);
    OK(cudaMemcpy(v.data(), page, Page, cudaMemcpyDeviceToHost));
    int wrong = 0;
    for (int i = 0; i < 512; ++i) wrong += v[i * 1024] != uint32_t(i + 77);
    say(word[16] == 1 && !wrong, std::string("late: a ") + (way ? "recorded graph" : "kernel") + " launched before the page was there wrote into it");
    range.unmap((way + 1) * Step, Page);
    OK(cuMemRelease(h));
    if (e) OK(cudaGraphExecDestroy(e));
  }
  range.close();
}

static cudaGraphExec_t graph(int nodes, uint32_t* word) {
  cudaGraph_t g;
  OK(cudaGraphCreate(&g, 0));
  cudaGraphNode_t before = nullptr;
  for (int i = 0; i < nodes; ++i) {
    void* args[] = {&word};
    cudaKernelNodeParams p{};
    p.func = reinterpret_cast<void*>(tick), p.gridDim = dim3(1), p.blockDim = dim3(1), p.kernelParams = args;
    cudaGraphNode_t node;
    OK(cudaGraphAddKernelNode(&node, g, i ? &before : nullptr, i ? 1 : 0, &p));
    before = node;
  }
  cudaGraphExec_t e;
  OK(cudaGraphInstantiate(&e, g, 0));
  OK(cudaGraphDestroy(g));
  return e;
}

static void launches(int other, int passes) {
  std::printf("== launch (the launching thread on card 0, passes %d)\n", passes);
  cudaStream_t s;
  OK(cudaStreamCreate(&s));
  uint32_t* word;
  OK(cudaMalloc(&word, 256));
  OK(cudaMemset(word, 0, 256));
  const cudaGraphExec_t g = graph(130, word);
  auto rounds = [&](std::vector<double>& graphs, std::vector<double>& ones) {
    for (int i = 0; i < passes; ++i) {
      timed(graphs, [&] { OK(cudaGraphLaunch(g, s)); });
      timed(ones, [&] { nothing<<<1, 1, 0, s>>>(); });
      while (cudaStreamQuery(s) == cudaErrorNotReady) {}
    }
  };
  {
    std::vector<double> warm, warm1;
    rounds(warm, warm1);
  }
  for (int target : {-1, 0, other, -1}) {
    std::vector<double> graphs, ones, a, o, u;
    std::atomic<bool> stop{false}, runs{false};
    std::thread t;
    if (target >= 0)
      t = std::thread([&] {
        OK(cudaSetDevice(target));
        Range range(64 * Step, {target});
        std::vector<CUmemGenericAllocationHandle> h;
        for (int i = 0; i < 64; ++i) h.push_back(make(target, Page));
        runs = true;
        while (!stop) {
          for (int i = 0; i < 64; ++i) timed(a, [&] { range.map(i * Step, h[i], Page); });
          for (int i = 0; i < 64; ++i) timed(o, [&] { range.open(i * Step, Page); });
          for (int i = 0; i < 64; ++i) timed(u, [&] { range.unmap(i * Step, Page); });
        }
        for (auto x : h) OK(cuMemRelease(x));
        range.close();
      });
    while (target >= 0 && !runs) {}
    rounds(graphs, ones);
    stop = true;
    if (target >= 0) t.join();
    std::printf(" %s\n  graph  %s\n  single %s\n", target < 0 ? "nobody else in the driver" : ("pages of card " + std::to_string(target) + " come and go").c_str(), spread(graphs).c_str(),
                spread(ones).c_str());
    if (target >= 0) std::printf("  map    %s\n  open   %s\n  unmap  %s\n", spread(a).c_str(), spread(o).c_str(), spread(u).c_str());
  }
  OK(cudaGraphExecDestroy(g));
  OK(cudaFree(word));
}

static void side(int n) {
  std::printf("== side\n");
  for (int cards = 1; cards <= n; cards *= 2) {
    std::vector<std::thread> t;
    std::vector<double> ms(cards);
    std::atomic<int> ready{0};
    for (int d = 0; d < cards; ++d)
      t.emplace_back([&, d] {
        OK(cudaSetDevice(d));
        Seat seat(d, {d}, Page);
        ++ready;
        while (ready < cards) {}
        const double t0 = now_us();
        seat.in();
        ms[d] = (now_us() - t0) / 1000;
        seat.out(), seat.close();
      });
    for (auto& x : t) x.join();
    std::printf("  %d card(s) at once, a thread each: %d pieces a card in %.1f ms (the slowest) = %.0f us a piece and card\n", cards, int(Lines * PerLine / Page),
                *std::max_element(ms.begin(), ms.end()), *std::max_element(ms.begin(), ms.end()) * 1000 / double(Lines * PerLine / Page));
  }
}

static double pass_us(const char* base, size_t step, uint32_t* wrong, int blocks) {
  cudaEvent_t a, b;
  OK(cudaEventCreate(&a));
  OK(cudaEventCreate(&b));
  std::vector<double> us;
  for (int i = 0; i < 12; ++i) {
    OK(cudaEventRecord(a));
    read_lines<<<blocks, 256>>>(base, step, PerLine, Lines, wrong);
    OK(cudaEventRecord(b));
    OK(cudaEventSynchronize(b));
    float ms;
    OK(cudaEventElapsedTime(&ms, a, b));
    if (i > 2) us.push_back(ms * 1000);
  }
  std::sort(us.begin(), us.end());
  return us[us.size() / 2];
}

static void speed_and_others(int n) {
  std::printf("== speed\n");
  std::vector<int> all;
  for (int d = 0; d < n; ++d) all.push_back(d);
  int units;
  OK(cudaDeviceGetAttribute(&units, cudaDevAttrMultiProcessorCount, 0));
  uint32_t* wrong;
  OK(cudaMalloc(&wrong, 256));
  OK(cudaMemset(wrong, 0, 256));
  const double gb = double(Lines * PerLine) / 1e9;
  auto count = [&](uint32_t* p) {
    uint32_t w;
    OK(cudaMemcpy(&w, p, 4, cudaMemcpyDeviceToHost));
    return w;
  };
  char* plain;
  OK(cudaMalloc(&plain, Lines * PerLine));
  write_lines<<<dim3(units, Lines), 256>>>(plain, PerLine, PerLine);
  const double p = pass_us(plain, PerLine, wrong, units);
  std::printf("  one plain block              %.2f GB in %7.1f us = %.0f GB/s\n", gb, p, gb * 1e6 / p);
  OK(cudaFree(plain));
  for (size_t piece : {Page}) {
    Seat seat(0, all, piece);
    seat.in();
    char* base = reinterpret_cast<char*>(seat.range.base);
    write_lines<<<dim3(units, Lines), 256>>>(base, Step, PerLine);
    const double q = pass_us(base, Step, wrong, units);
    std::printf("  pieces of %3zu MiB, 256 MiB apart %.2f GB in %7.1f us = %.0f GB/s\n", piece / MiB, gb, q, gb * 1e6 / q);
    say(count(wrong) == 0, "speed: every word as written, plain and on pages");
    std::printf("== others\n");
    for (int d = 1; d < n; ++d) {
      OK(cudaSetDevice(d));
      uint32_t* w;
      OK(cudaMalloc(&w, 256));
      OK(cudaMemset(w, 0, 256));
      const double us = pass_us(base, Step, w, units);
      say(count(w) == 0, "others: a kernel on card " + std::to_string(d) + " reads card 0's pages, " + std::to_string(int(gb * 1e6 / us)) + " GB/s");
      OK(cudaFree(w));
      OK(cudaSetDevice(0));
    }
    char* host;
    OK(cudaHostAlloc(&host, Lines * PerLine, 0));
    std::memset(host, 0, Lines * PerLine);
    cudaStream_t s;
    OK(cudaStreamCreate(&s));
    // A copy of lines (cudaMemcpy2DAsync) is refused with error 1 when its lines lie in different pieces; a copy of one run of addresses may cross them.
    const cudaError_t lines = cudaMemcpy2DAsync(host, PerLine, base, Step, PerLine, Lines, cudaMemcpyDeviceToHost, s);
    std::printf("  a copy of 16 lines in one command: error %d\n", int(lines));
    auto copy = [&](bool out) {
      for (size_t l = 0; l < Lines; ++l) OK(out ? cudaMemcpyAsync(host + l * PerLine, base + l * Step, PerLine, cudaMemcpyDeviceToHost, s) : cudaMemcpyAsync(base + l * Step, host + l * PerLine, PerLine, cudaMemcpyHostToDevice, s));
      OK(cudaStreamSynchronize(s));
    };
    copy(true);
    size_t bad = 0;
    for (size_t l = 0; l < Lines; ++l)
      for (size_t at = 0; at < PerLine; at += 16) bad += *reinterpret_cast<uint32_t*>(host + l * PerLine + at) != uint32_t((l * Step + at) >> 4) * 2654435761u + uint32_t((l * Step + at) >> 36);
    say(bad == 0, "others: the copy engine takes pages to host memory");
    seat.out();  // other memory comes under the same addresses, and the words go back into it
    seat.in();
    for (size_t l = 0; l < Lines; ++l) OK(cudaMemset(base + l * Step, 0, PerLine));
    copy(false);
    pass_us(base, Step, wrong, units);
    say(count(wrong) == 0, "others: and back, after all pages had been taken away and put there again");
    reinterpret_cast<uint32_t*>(host)[5 * PerLine / 4 + 4096] ^= 1;  // spoiled on purpose: the check must see one word
    copy(false);
    read_lines<<<units, 256>>>(base, Step, PerLine, Lines, wrong);
    OK(cudaDeviceSynchronize());
    say(count(wrong) == 1, "others: one word spoiled on purpose is seen");
    OK(cudaFreeHost(host));
    seat.out(), seat.close();
  }
  OK(cudaFree(wrong));
}

int main(int argc, char** argv) {
  const int passes = argc > 1 ? std::atoi(argv[1]) : 2000;
  int n;
  OK(cudaGetDeviceCount(&n));
  cudaDeviceProp p;
  OK(cudaGetDeviceProperties(&p, 0));
  size_t least;
  CUmemAllocationProp want{};
  want.type = CU_MEM_ALLOCATION_TYPE_PINNED, want.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  OK(cudaSetDevice(0));
  OK(cuMemGetAllocationGranularity(&least, &want, CU_MEM_ALLOC_GRANULARITY_MINIMUM));
  std::printf("%d card(s), %s; the smallest piece is %zu MiB\n", n, p.name, least / MiB);
  for (int a = 0; a < n; ++a) {
    OK(cudaSetDevice(a));
    for (int b = 0; b < n; ++b)
      if (a != b) OK(cudaDeviceEnablePeerAccess(b, 0));
  }
  OK(cudaSetDevice(0));
  nothing<<<1, 1>>>();  // the program is on the card before anything waits
  uint32_t* w;
  uint32_t* one;
  OK(cudaHostAlloc(&one, 256, 0));
  one[0] = 1;
  OK(cudaMalloc(&w, 256));
  read_lines<<<1, 256>>>(nullptr, 0, 0, 0, w);
  wait_for<<<1, 1>>>(one, one + 16, 1000);
  {
    uint32_t* room;
    OK(cudaMalloc(&room, Page));
    write_when_told<<<1, 256>>>(one, room, one + 16, 1000);
    OK(cudaDeviceSynchronize());
    OK(cudaFree(room));
  }
  write_lines<<<1, 256>>>(nullptr, 0, 0);
  OK(cudaDeviceSynchronize());
  sizes();
  waits();
  late();
  launches(n > 1 ? 1 : 0, passes);
  side(n);
  speed_and_others(n);
  std::printf("RESULT PASS\n");
  return 0;
}
