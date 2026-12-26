// SPDX-License-Identifier: Apache-2.0
// Chats between the cards and host memory by the copy engines: GB/s for each number of cards, in the pieces the store moves, beside a kernel that reads the card's
// memory as fast as it can and without one.
//   roads GIB [CARDS ...]     GIB: host memory a card (1); CARDS: how many at once, for example 1 4 8 12
// A piece is what the store moves for 1,024 positions of one card of the last stage: 16 commands of 256 KiB, far apart on the card and one behind the other in host
// memory (one command for all 16 is refused where the lines lie on different pages, pages.cu). Every card registers its own block of host memory, for itself alone.
#include <sys/mman.h>

#include <atomic>
#include <cstring>
#include <thread>

#include "common.cuh"

constexpr int Lines = 16;

// Reads `bytes` once, eight loads under way a thread.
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
__global__ void fill(uint32_t* p, size_t words, uint32_t seed) {
  for (size_t i = blockIdx.x * size_t{256} + threadIdx.x; i < words; i += gridDim.x * size_t{256}) p[i] = uint32_t(i) * 2654435761u + seed;
}

struct Card {
  int d;
  size_t bytes;
  char *host, *seat, *busy;
  uint32_t* out;
  cudaStream_t in, away, work;
  int units;

  Card(int d_, size_t bytes_) : d(d_), bytes(bytes_) {
    OK(cudaSetDevice(d));
    host = static_cast<char*>(mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    if (host == MAP_FAILED) say(false, "mmap");
    madvise(host, bytes, MADV_HUGEPAGE);
    std::memset(host, 0, bytes);
    OK(cudaHostRegister(host, bytes, 0));
    OK(cudaMalloc(&seat, bytes));  // lines one behind the other: plain memory reads and writes like pages (pages.cu)
    OK(cudaMalloc(&busy, 512 * MiB));
    OK(cudaMalloc(&out, 256));
    OK(cudaMemset(busy, 1, 512 * MiB));
    OK(cudaStreamCreate(&in));
    OK(cudaStreamCreate(&away));
    OK(cudaStreamCreate(&work));
    OK(cudaDeviceGetAttribute(&units, cudaDevAttrMultiProcessorCount, d));
    fill<<<units, 256>>>(reinterpret_cast<uint32_t*>(seat), bytes / 4, d);
    OK(cudaDeviceSynchronize());
  }
  // All of the block in pieces: `rows` positions a piece, a line of 256 bytes a position. Host memory holds pages of 1,024 positions, in each page line behind line.
  void move(bool to_card, size_t rows, cudaStream_t s) const {
    constexpr size_t PageLine = 1024 * 256;
    const size_t line = rows * 256, pitch = bytes / Lines;
    for (size_t at = 0; at + line <= pitch; at += line) {
      char* h = host + at / PageLine * PageLine * Lines + at % PageLine;
      for (size_t l = 0; l < Lines; ++l)
        if (to_card) OK(cudaMemcpyAsync(seat + l * pitch + at, h + l * PageLine, line, cudaMemcpyHostToDevice, s));
        else OK(cudaMemcpyAsync(h + l * PageLine, seat + l * pitch + at, line, cudaMemcpyDeviceToHost, s));
    }
  }
  bool as_filled() const {
    size_t bad = 0;
    OK(cudaMemset(seat, 0, bytes));
    move(true, 1024, in);
    OK(cudaStreamSynchronize(in));
    std::vector<uint32_t> v(1 << 20);
    for (size_t at : {size_t{0}, bytes / 2, bytes - (size_t{4} << 20)}) {
      OK(cudaMemcpy(v.data(), seat + at, size_t{4} << 20, cudaMemcpyDeviceToHost));
      for (size_t i = 0; i < v.size(); ++i) bad += v[i] != uint32_t(at / 4 + i) * 2654435761u + uint32_t(d);
    }
    return bad == 0;
  }
};

int main(int argc, char** argv) {
  const size_t bytes = size_t(argc > 1 ? std::atoi(argv[1]) : 1) << 30;
  int n;
  OK(cudaGetDeviceCount(&n));
  std::vector<int> counts;
  for (int i = 2; i < argc; ++i) counts.push_back(std::atoi(argv[i]));
  if (counts.empty()) counts = {1, n};
  const int most = *std::max_element(counts.begin(), counts.end());
  if (most > n) say(false, "so many cards are not here");
  cudaDeviceProp p;
  OK(cudaGetDeviceProperties(&p, 0));
  std::printf("%d card(s), %s, %zu GiB of host memory a card\n", n, p.name, bytes >> 30);
  std::vector<Card*> cards(most);
  {
    std::vector<std::thread> t;
    for (int d = 0; d < most; ++d) t.emplace_back([&, d] { cards[d] = new Card(d, bytes); });
    for (auto& x : t) x.join();
  }
  enum Way { Out, In, Both };
  for (int count : counts)
    for (Way way : {Out, In, Both})
      for (size_t rows : {size_t{1024}, size_t{256}}) {
        if (rows == 256 && count != most) continue;
        for (bool busy : {false, true}) {
          std::atomic<int> ready{0}, moving{count};
          std::vector<double> ms(count), alone(count), beside(count);
          double t0 = 0;
          std::vector<std::thread> t;
          for (int d = 0; d < count; ++d)
            t.emplace_back([&, d] {
              Card& c = *cards[d];
              OK(cudaSetDevice(d));
              auto work = [&](auto more) {  // the kernel again and again: microseconds a pass, two passes in line at any time
                std::vector<cudaEvent_t> e(1);
                OK(cudaEventCreate(&e[0]));
                OK(cudaEventRecord(e[0], c.work));
                while (more(int(e.size()) - 1)) {
                  read_all<<<c.units, 256, 0, c.work>>>(c.busy, 512 * MiB, c.out);
                  e.emplace_back();
                  OK(cudaEventCreate(&e.back()));
                  OK(cudaEventRecord(e.back(), c.work));
                  if (e.size() > 2) OK(cudaEventSynchronize(e[e.size() - 3]));
                }
                OK(cudaStreamSynchronize(c.work));
                std::vector<double> us;
                for (size_t i = 3; i + 1 < e.size(); ++i) {
                  float x;
                  OK(cudaEventElapsedTime(&x, e[i], e[i + 1]));
                  us.push_back(x * 1000);
                }
                for (auto x : e) OK(cudaEventDestroy(x));
                std::sort(us.begin(), us.end());
                return us.empty() ? 0. : us[us.size() / 2];
              };
              if (busy) alone[d] = work([](int i) { return i < 60; });
              ++ready;
              while (ready < count) {}
              if (d == 0) t0 = now_us();
              std::thread load;
              if (busy) load = std::thread([&] {
                OK(cudaSetDevice(d));
                beside[d] = work([&](int) { return moving > 0; });
              });
              const double from = now_us();
              if (way != In) c.move(false, rows, c.away);
              if (way != Out) c.move(true, rows, c.in);  // both ways at once go over the same bytes: the words stay what they are
              OK(cudaStreamSynchronize(c.away));
              OK(cudaStreamSynchronize(c.in));
              ms[d] = (now_us() - from) / 1000;
              --moving;
              if (busy) load.join();
            });
          for (auto& x : t) x.join();
          const double slowest = *std::max_element(ms.begin(), ms.end()), gb = double(bytes) / 1e9 * (way == Both ? 2 : 1);
          std::printf("%2d card(s) %-20s pieces of %4zu positions%s: %6.1f GB/s in all, a card %5.2f to %5.2f", count, way == Out ? "cards to host" : way == In ? "host to cards" : "both ways at once", rows,
                      busy ? ", beside a kernel" : "                 ", gb * count * 1000 / slowest, gb * 1000 / slowest, gb * 1000 / *std::min_element(ms.begin(), ms.end()));
          if (busy) std::printf("; the kernel %.0f us a pass alone, %.0f beside (%.0f GB/s)", alone[0], beside[0], 512 * double(MiB) / 1000 / beside[0]);
          std::printf("\n");
          std::fflush(stdout);
        }
      }
  bool right = true;
  for (Card* c : cards) {
    OK(cudaSetDevice(c->d));
    right &= c->as_filled();
  }
  say(right, "every card's words came back from host memory");
  std::printf("RESULT PASS\n");
  std::_Exit(0);
}
