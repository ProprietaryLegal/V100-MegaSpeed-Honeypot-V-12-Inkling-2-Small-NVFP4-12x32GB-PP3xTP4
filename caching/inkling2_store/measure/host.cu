// SPDX-License-Identifier: Apache-2.0
// Host memory in small pages (4 KiB) and in large ones (2 MiB): what it costs to touch and to pin, and whether a card copies any slower.
//   host [GIB] [PASSES]
// Large pages are asked for with madvise, and then the program waits until the kernel has put 2 MiB together, by moving and winning back what lies there: on a machine whose memory is full of files.
// MEASURED 2026-12-26 (seconds a GiB, small and large): touched by one thread 0.55 and 0.13 where 2 MiB lay free, 0.77 and up to 5.1 where they did not; pinned 0.15 and 0.03; copies the same, 6.2 GB/s
// on that V100. So the store takes small ones: some seconds more at best, a minute less at worst.
#include <sys/mman.h>

#include <cstring>

#include "common.cuh"

constexpr size_t Piece = 256 * MiB, Line = 256 << 10;  // pinned in one call; copied in one command: 1,024 places of a line

int main(int argc, char** argv) {
  const size_t bytes = size_t(argc > 1 ? std::atoi(argv[1]) : 2) << 30;
  cudaStream_t s;
  char* card;
  OK(cudaStreamCreate(&s));
  OK(cudaMalloc(&card, Piece));
  for (int pass = 0; pass < (argc > 2 ? std::atoi(argv[2]) : 2); ++pass)
    for (bool large : {false, true}) {
      char* const host = static_cast<char*>(mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
      if (host == MAP_FAILED) say(false, "mmap");
      if (large) madvise(host, bytes, MADV_HUGEPAGE);
      double t = now_us();
      std::memset(host, 0, bytes);
      const double touched = now_us() - t;
      std::vector<double> pins, copies[2];
      for (size_t at = 0; at < bytes; at += Piece) {
        t = now_us();
        OK(cudaHostRegister(host + at, Piece, 0));
        pins.push_back(now_us() - t);
      }
      for (int away = 0; away < 2; ++away)
        for (size_t at = 0; at < bytes; at += Piece) {
          t = now_us();
          for (size_t l = 0; l < Piece; l += Line)
            if (away) OK(cudaMemcpyAsync(host + at + l, card + l, Line, cudaMemcpyDeviceToHost, s));
            else OK(cudaMemcpyAsync(card + l, host + at + l, Line, cudaMemcpyHostToDevice, s));
          OK(cudaStreamSynchronize(s));
          copies[away].push_back(now_us() - t);
        }
      t = now_us();
      for (size_t at = 0; at < bytes; at += Piece) OK(cudaHostUnregister(host + at));
      const double let_go = now_us() - t;
      t = now_us();
      munmap(host, bytes);
      double all[3] = {};
      for (double p : pins) all[0] += p;
      for (int away = 0; away < 2; ++away)
        for (double p : copies[away]) all[1 + away] += p;
      const double gib = double(bytes) / double(size_t{1} << 30);
      std::printf("%s pages, %.0f GiB, seconds a GiB: touched by one thread %.2f, pinned %.3f (the longest call for 256 MiB %.1f ms), let go %.3f, unmapped %.3f; copied in %.2f GB/s, out %.2f\n", large ? "large" : "small", gib,
                  touched / 1e6 / gib, all[0] / 1e6 / gib, *std::max_element(pins.begin(), pins.end()) / 1e3, let_go / 1e6 / gib, (now_us() - t) / 1e6 / gib, double(bytes) / all[1] / 1e3, double(bytes) / all[2] / 1e3);
      std::fflush(stdout);
    }
}
