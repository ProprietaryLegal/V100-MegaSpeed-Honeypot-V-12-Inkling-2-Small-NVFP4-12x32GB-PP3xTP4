// SPDX-License-Identifier: Apache-2.0
// What the three measurements share: a check of every call, clocks, medians, and pages of card memory behind a range of addresses.
#pragma once
#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#define OK(x) check(static_cast<int>(x), #x, __FILE__, __LINE__)
inline void check(int code, const char* what, const char* file, int line) {
  if (!code) return;
  std::printf("FAIL %s:%d: %s gives %d\n", file, line, what, code);
  std::fflush(stdout);
  std::_Exit(1);
}
inline double now_us() { return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
inline void say(bool right, const std::string& what) {
  std::printf("%s %s\n", right ? "PASS" : "FAIL", what.c_str());
  std::fflush(stdout);
  if (!right) std::_Exit(1);
}
// middle, 90 and 99 of 100, the longest
inline std::string spread(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  char s[160];
  auto at = [&](double q) { return v[std::min(v.size() - 1, size_t(q * v.size()))]; };
  std::snprintf(s, sizeof s, "n %6zu  middle %8.1f  90%% %8.1f  99%% %8.1f  most %9.1f us", v.size(), at(0.5), at(0.9), at(0.99), v.back());
  return s;
}

constexpr size_t MiB = size_t{1} << 20, Page = 2 * MiB;

struct Range {  // addresses; memory is put behind them piece by piece
  CUdeviceptr base = 0;
  size_t size = 0;
  std::vector<CUmemAccessDesc> who;

  Range(size_t bytes, const std::vector<int>& devices) : size(bytes) {
    OK(cuMemAddressReserve(&base, size, 0, 0, 0));
    for (int d : devices) {
      CUmemAccessDesc a{};
      a.location.type = CU_MEM_LOCATION_TYPE_DEVICE, a.location.id = d, a.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
      who.push_back(a);
    }
  }
  void map(size_t at, CUmemGenericAllocationHandle h, size_t bytes) { OK(cuMemMap(base + at, bytes, 0, h, 0)); }
  void open(size_t at, size_t bytes) { OK(cuMemSetAccess(base + at, bytes, who.data(), who.size())); }
  void unmap(size_t at, size_t bytes) { OK(cuMemUnmap(base + at, bytes)); }
  void close() { OK(cuMemAddressFree(base, size)); }
};
inline CUmemGenericAllocationHandle make(int device, size_t bytes) {
  CUmemAllocationProp p{};
  p.type = CU_MEM_ALLOCATION_TYPE_PINNED, p.location.type = CU_MEM_LOCATION_TYPE_DEVICE, p.location.id = device;
  CUmemGenericAllocationHandle h;
  OK(cuMemCreate(&h, bytes, &p, 0));
  return h;
}
