// SPDX-License-Identifier: Apache-2.0
// What the NVLinks of one board give when all four cards talk at once, in the shapes a chunk of reading needs. A measurement, not part of the engine.
//
//   wires [ROWS]      four cards (or one card standing in for four: the bytes are checked, the times mean nothing)
//
// Every card sends a quarter of ROWS rows of 4,608 FP16 to each of its three neighbours and gets as much from each of them. The roads: a kernel's
// stores, a kernel's loads, the copy engines, and stores and loads together (the sum and the gather of one half of a layer in one launch).
// All cards start behind one word in host memory; times are the cards' own events, medians of nine rounds. Every road's bytes are compared once.
#include <cuda_runtime.h>
#include <cuda.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <string>
#include <vector>

#ifndef BREAK
#define BREAK 0  // 1: the last unit of every quarter is left out; the comparison must see it
#endif

namespace {
constexpr int Cards = 4, RowBytes = 4608 * 2, Unit = 16;

struct Args {
  const char* in[Cards];   // [k]: what the card k places on gets from here (local memory); [0]: this card's own quarter
  const char* far[Cards];  // [k]: the same bytes that card k holds for this one, in its memory
  char* put[Cards];        // [k]: this card's space in the memory of card k
  char* out;               // a quarter of its own
  int64_t bytes;           // of a quarter
};

__device__ __forceinline__ uint4 load(const char* p) { return *reinterpret_cast<const uint4*>(p); }
__device__ __forceinline__ uint4 fresh(const char* p) { return __ldcg(reinterpret_cast<const uint4*>(p)); }
__device__ __forceinline__ void store(char* p, uint4 v) { *reinterpret_cast<uint4*>(p) = v; }
__device__ __forceinline__ uint4 mix(uint4 a, uint4 b) { return make_uint4(a.x ^ b.x, a.y ^ b.y, a.z ^ b.z, a.w ^ b.w); }

// Tiles of `Steps` units a thread, walked by the blocks of the grid in turn.
template <int Threads, int Steps, class F>
__device__ __forceinline__ void walk(int64_t bytes, F f) {
  constexpr int64_t Tile = int64_t{Threads} * Unit * Steps;
  for (int64_t at = blockIdx.x * Tile; at < bytes; at += gridDim.x * Tile) f(at + threadIdx.x * Unit);
}

template <int Threads, int Steps>
__global__ void push(const Args a) {
  walk<Threads, Steps>(a.bytes, [&](int64_t at) {
#pragma unroll
    for (int s = 0; s < Steps; ++s)
#pragma unroll
      for (int k = 1; k < Cards; ++k) {
        const int64_t i = at + s * Threads * Unit;
        if (i < a.bytes) store(a.put[k] + i, load(a.in[k] + i));
      }
  });
}
// A producer that holds the numbers in registers: nothing is read here.
template <int Threads, int Steps>
__global__ void pour(const Args a) {
  walk<Threads, Steps>(a.bytes, [&](int64_t at) {
#pragma unroll
    for (int s = 0; s < Steps; ++s)
#pragma unroll
      for (int k = 1; k < Cards; ++k) {
        const int64_t i = at + s * Threads * Unit;
        if (i < a.bytes) store(a.put[k] + i, make_uint4(i, i >> 32, k, s));
      }
  });
}
// The owner takes its quarter of the other three cards' parts from their memory, joins them with its own and keeps the result.
template <int Threads, int Steps>
__global__ void pull(const Args a) {
  walk<Threads, Steps>(a.bytes, [&](int64_t at) {
    uint4 v[Steps][Cards];
#pragma unroll
    for (int s = 0; s < Steps; ++s)
#pragma unroll
      for (int k = 0; k < Cards; ++k) {
        const int64_t i = at + s * Threads * Unit;
        v[s][k] = i < a.bytes ? (k ? fresh(a.far[k] + i) : load(a.in[0] + i)) : make_uint4(0, 0, 0, 0);
      }
#pragma unroll
    for (int s = 0; s < Steps; ++s) {
      const int64_t i = at + s * Threads * Unit;
      if (i < a.bytes) store(a.out + i, mix(mix(v[s][0], v[s][1]), mix(v[s][2], v[s][3])));
    }
  });
}
// Both halves of the job at once: take the four parts, and send the result to all four cards.
template <int Threads, int Steps>
__global__ void both(const Args a) {
  walk<Threads, Steps>(a.bytes, [&](int64_t at) {
    uint4 v[Steps][Cards];
#pragma unroll
    for (int s = 0; s < Steps; ++s)
#pragma unroll
      for (int k = 0; k < Cards; ++k) {
        const int64_t i = at + s * Threads * Unit;
        v[s][k] = i < a.bytes ? (k ? fresh(a.far[k] + i) : load(a.in[0] + i)) : make_uint4(0, 0, 0, 0);
      }
#pragma unroll
    for (int s = 0; s < Steps; ++s) {
      const int64_t i = at + s * Threads * Unit;
      if (i >= a.bytes) continue;
      const uint4 w = mix(mix(v[s][0], v[s][1]), mix(v[s][2], v[s][3]));
      store(a.out + i, w);
#pragma unroll
      for (int k = 1; k < Cards; ++k) store(a.put[k] + i, w);
    }
  });
}
// One word there and back between card 0 and card 1, `laps` times; and one fence behind 48 stores a thread.
__global__ void ping(volatile uint32_t* mine, volatile uint32_t* other, int first, int laps, int64_t limit, int64_t* ticks) {
  const int64_t t0 = clock64();
  for (int i = 1; i <= laps; ++i) {
    if (first) *other = i;
    while (*mine != uint32_t(i))
      if (clock64() - t0 > limit) { *ticks = -1; return; }
    if (!first) *other = i;
  }
  *ticks = clock64() - t0;
}
__global__ void fence(const Args a, int64_t* ticks) {
#pragma unroll
  for (int s = 0; s < 16; ++s)
#pragma unroll
    for (int k = 1; k < Cards; ++k) store(a.put[k] + (s * 256 + threadIdx.x) * Unit, make_uint4(s, k, 0, 0));
  __syncthreads();
  if (threadIdx.x) return;
  const int64_t t0 = clock64();
  asm volatile("membar.sys;" ::: "memory");
  *ticks = clock64() - t0;
}
__global__ void fill(uint32_t* p, int64_t words, uint32_t seed) {
  for (int64_t i = blockIdx.x * int64_t{blockDim.x} + threadIdx.x; i < words; i += int64_t{gridDim.x} * blockDim.x) p[i] = uint32_t(i) * 2654435761u ^ seed;
}
// Words of `got` that are not the xor of the four parts' patterns.
__global__ void differ(const uint32_t* got, int64_t words, uint32_t seeds, bool even, uint32_t* wrong) {
  for (int64_t i = blockIdx.x * int64_t{blockDim.x} + threadIdx.x; i < words; i += int64_t{gridDim.x} * blockDim.x)
    if (got[i] != ((even ? 0u : uint32_t(i) * 2654435761u) ^ seeds)) atomicAdd(wrong, 1u);
}

void must(int code, const char* what, int line) {
  if (code) { std::printf("FAILED %s, code %d, line %d\n", what, code, line); std::exit(2); }
}
#define DO(x) must(static_cast<int>(x), #x, __LINE__)

struct Card {
  int device;
  char *part[Cards], *inbox[Cards], *out;  // part[q]: what is meant for card q; inbox[s]: what card s has put here
  cudaStream_t main, side[Cards];
  cudaEvent_t begin, end, sideEnd[Cards];
};
uint32_t seed(int card, int quarter) { return 0x9e3779b9u * (1 + card * 4 + quarter); }
}  // namespace

int main(int argc, char** argv) {
  const int rows = argc > 1 ? std::atoi(argv[1]) : 4096;
  const int64_t bytes = int64_t{rows / 4} * RowBytes;
  int have = 0;
  DO(cudaGetDeviceCount(&have));
  const bool real = have >= Cards;
  Card c[Cards];
  uint32_t* word;  // the starting gun
  DO(cudaHostAlloc(&word, 4096, cudaHostAllocMapped | cudaHostAllocPortable));
  *word = 0;
  for (int r = 0; r < Cards; ++r) {
    c[r].device = real ? r : 0;
    DO(cudaSetDevice(c[r].device));
    for (int q = 0; q < Cards; ++q) {
      DO(cudaMalloc(&c[r].part[q], bytes));
      DO(cudaMalloc(&c[r].inbox[q], bytes));
      fill<<<256, 256>>>(reinterpret_cast<uint32_t*>(c[r].part[q]), bytes / 4, seed(r, q));
      DO(cudaStreamCreate(&c[r].side[q]));
      DO(cudaEventCreate(&c[r].sideEnd[q]));
    }
    DO(cudaMalloc(&c[r].out, bytes));
    DO(cudaStreamCreate(&c[r].main));
    DO(cudaEventCreate(&c[r].begin));
    DO(cudaEventCreate(&c[r].end));
    if (real)
      for (int p = 0; p < Cards; ++p)
        if (p != r) DO(cudaDeviceEnablePeerAccess(p, 0));
    DO(cudaDeviceSynchronize());
  }
  cudaDeviceProp prop;
  DO(cudaGetDeviceProperties(&prop, 0));
  std::printf("%s, %d cards%s, %d rows, %.2f MB to each neighbour\n", prop.name, have, real ? "" : " (ONE CARD FOR FOUR: times mean nothing)", rows, bytes / 1e6);

  auto args = [&](int r) {
    Args a{};
    for (int k = 0; k < Cards; ++k) {
      const int q = (r + k) % Cards;
      a.in[k] = c[r].part[q], a.far[k] = c[q].part[r], a.put[k] = c[q].inbox[r];
    }
    a.out = c[r].out, a.bytes = bytes - (BREAK ? Unit : 0);
    return a;
  };
  uint32_t gun = 0;
  // One road on all cards at once; milliseconds of the slowest card, median of nine rounds.
  auto race = [&](const std::function<void(int)>& go) {
    std::vector<float> slow;
    for (int round = 0; round < 11; ++round) {
      ++gun;
      for (int r = 0; r < Cards; ++r) {
        DO(cudaSetDevice(c[r].device));
        if (real) DO(cuStreamWaitValue32(c[r].main, reinterpret_cast<CUdeviceptr>(word), gun, CU_STREAM_WAIT_VALUE_GEQ));
        DO(cudaEventRecord(c[r].begin, c[r].main));
        go(r);
        DO(cudaEventRecord(c[r].end, c[r].main));
      }
      *static_cast<volatile uint32_t*>(word) = gun;
      float worst = 0;
      for (int r = 0; r < Cards; ++r) {
        float ms;
        DO(cudaEventSynchronize(c[r].end));
        DO(cudaEventElapsedTime(&ms, c[r].begin, c[r].end));
        worst = std::max(worst, ms);
      }
      if (round > 1) slow.push_back(worst);
    }
    std::sort(slow.begin(), slow.end());
    return slow[slow.size() / 2];
  };
  bool good = true;
  auto check = [&](const char* name, bool joined, bool sent) {  // joined: `out` holds the xor of the four parts; sent: the inboxes hold the parts
    int64_t wrong = 0;
    for (int r = 0; r < Cards; ++r) {
      DO(cudaSetDevice(c[r].device));
      uint32_t* count;
      DO(cudaMalloc(&count, 4));
      DO(cudaMemset(count, 0, 4));
      uint32_t all = 0;
      for (int s = 0; s < Cards; ++s) all ^= seed(s, r);
      if (joined) differ<<<256, 256>>>(reinterpret_cast<uint32_t*>(c[r].out), bytes / 4, all, true, count);
      if (sent)
        for (int s = 0; s < Cards; ++s)
          if (s != r) differ<<<256, 256>>>(reinterpret_cast<uint32_t*>(c[r].inbox[s]), bytes / 4, seed(s, r), false, count);
      uint32_t n;
      DO(cudaMemcpy(&n, count, 4, cudaMemcpyDeviceToHost));
      wrong += n;
      DO(cudaFree(count));
    }
    if (wrong) good = false, std::printf("  %s: %lld WORDS WRONG\n", name, static_cast<long long>(wrong));
  };
  auto clear = [&] {
    for (int r = 0; r < Cards; ++r) {
      DO(cudaSetDevice(c[r].device));
      DO(cudaMemset(c[r].out, 0x5a, bytes));
      for (int s = 0; s < Cards; ++s) DO(cudaMemset(c[r].inbox[s], 0x5a, bytes));
      DO(cudaDeviceSynchronize());
    }
  };
  auto say = [&](const std::string& name, float ms, double way) {
    std::printf("%-58s %7.4f ms   %6.1f GB/s a pair and way   %6.1f out of a card\n", name.c_str(), ms, way * bytes / ms / 1e6, 3 * way * bytes / ms / 1e6);
  };
  auto line = [&](const std::string& name, double way, bool joined, bool sent, const std::function<void(int)>& go) {
    clear();
    const float ms = race(go);
    say(name, ms, way);
    check(name.c_str(), joined, sent);
  };

  for (int round = 0; round < 2; ++round) {  // twice, so that a drift shows
    for (int blocks : {80, 160, 320}) {
      const std::string b = ", " + std::to_string(blocks) + " blocks of 256";
      line("push: stores, read from own memory" + b, 1, false, true, [&](int r) { push<256, 4><<<blocks, 256, 0, c[r].main>>>(args(r)); });
      line("pour: stores out of registers" + b, 1, false, false, [&](int r) { pour<256, 4><<<blocks, 256, 0, c[r].main>>>(args(r)); });
      line("pull: loads, four parts joined" + b, 1, true, false, [&](int r) { pull<256, 2><<<blocks, 256, 0, c[r].main>>>(args(r)); });
      line("both: pull the parts, push the result" + b, 2, true, false, [&](int r) { both<256, 2><<<blocks, 256, 0, c[r].main>>>(args(r)); });
    }
    line("push, 80 blocks of 512", 1, false, true, [&](int r) { push<512, 4><<<80, 512, 0, c[r].main>>>(args(r)); });
    line("pull, 80 blocks of 512", 1, true, false, [&](int r) { pull<512, 2><<<80, 512, 0, c[r].main>>>(args(r)); });
    line("both, 80 blocks of 512", 2, true, false, [&](int r) { both<512, 2><<<80, 512, 0, c[r].main>>>(args(r)); });
    line("copy engines, three neighbours at once", 1, false, true, [&](int r) {
      for (int k = 1; k < Cards; ++k) {
        const int q = (r + k) % Cards;
        DO(cudaStreamWaitEvent(c[r].side[k], c[r].begin, 0));
        DO(cudaMemcpyAsync(c[q].inbox[r], c[r].part[q], bytes, cudaMemcpyDeviceToDevice, c[r].side[k]));
        DO(cudaEventRecord(c[r].sideEnd[k], c[r].side[k]));
        DO(cudaStreamWaitEvent(c[r].main, c[r].sideEnd[k], 0));
      }
    });
    line("copy engines, one neighbour after the other", 1, false, true, [&](int r) {
      for (int k = 1; k < Cards; ++k) {
        const int q = (r + k) % Cards;
        DO(cudaMemcpyAsync(c[q].inbox[r], c[r].part[q], bytes, cudaMemcpyDeviceToDevice, c[r].main));
      }
    });
    line("copy engine, the next card only (GB/s: read one pair)", 1, false, false, [&](int r) {
      const int q = (r + 1) % Cards;
      DO(cudaMemcpyAsync(c[q].inbox[r], c[r].part[q], bytes, cudaMemcpyDeviceToDevice, c[r].main));
    });
    line("a launch that does nothing (blocks 80)", 0, false, false, [&](int r) { Args a = args(r); a.bytes = 0; push<256, 4><<<80, 256, 0, c[r].main>>>(a); });
  }

  // The two small times: a word there and back, a fence behind stores to three cards.
  int64_t* ticks;
  DO(cudaHostAlloc(&ticks, 4096, cudaHostAllocMapped | cudaHostAllocPortable));
  uint32_t* flags[2];
  constexpr int Laps = 200;
  if (real) {
    for (int r = 0; r < 2; ++r) {
      DO(cudaSetDevice(r));
      DO(cudaMalloc(&flags[r], 256));
      DO(cudaMemset(flags[r], 0, 256));
    }
    for (int r = 0; r < 2; ++r) {
      DO(cudaSetDevice(r));
      ping<<<1, 1, 0, c[r].main>>>(flags[r], flags[1 - r], r == 0, Laps, int64_t{1} << 31, ticks + r);
    }
    for (int r = 0; r < 2; ++r) DO(cudaStreamSynchronize(c[r].main));
    std::printf("a word there and back: %.0f clocks\n", ticks[0] / double(Laps));
  }
  DO(cudaSetDevice(0));
  fence<<<1, 256, 0, c[0].main>>>(args(0), ticks);
  DO(cudaStreamSynchronize(c[0].main));
  std::printf("a fence behind 196 KB of stores to three cards: %lld clocks\n", static_cast<long long>(ticks[0]));
  std::printf(good ? "WIRES: every byte compared is right\n" : "WIRES: WRONG BYTES\n");
  return good ? 0 : 1;
}
