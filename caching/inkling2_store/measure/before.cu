// SPDX-License-Identifier: Apache-2.0
// What a process takes of a card besides the buffers it asks for, step by step: context, stack, peers, queues, recorded graphs, pages of host memory, address ranges.
//   before GIB [STACK]     GIB: host memory pinned for the test (4 on the test machine); STACK: bytes of stack a thread asked for at the start, instead of the driver's 1,024
// Every line is the card's own figure (total - free) after the step. MEASURED on the card that is named; nothing here is a test of right or wrong.
#include <sys/mman.h>

#include <cstring>

#include "common.cuh"

__global__ void nothing() {}
__global__ void tick(uint32_t* at) { *at += 1; }
template <int Bytes>
__global__ void deep(uint32_t* out, int n) {  // keeps an array in the card's stack memory
  volatile uint32_t a[Bytes / 4];
  for (int i = 0; i < Bytes / 4; ++i) a[i] = i * n;
  uint32_t s = 0;
  for (int i = 0; i < Bytes / 4; ++i) s ^= a[(i * 7 + n) % (Bytes / 4)];
  if (s == 0x12345) *out = s;
}

static std::vector<double> last;
static void line(const char* what) {
  int n;
  OK(cudaGetDeviceCount(&n));
  std::printf("%-86s", what);
  for (int d = 0; d < n; ++d) {
    OK(cudaSetDevice(d));
    size_t free, total;
    OK(cudaMemGetInfo(&free, &total));
    const double used = double(total - free) / MiB;
    if (int(last.size()) <= d) last.push_back(0);
    std::printf("  %7.1f (%+6.1f)", used, used - last[d]);
    last[d] = used;
  }
  std::printf(" MiB\n");
  std::fflush(stdout);
  OK(cudaSetDevice(0));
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

int main(int argc, char** argv) {
  const size_t pinned = size_t(argc > 1 ? std::atoi(argv[1]) : 1) << 30;
  int n;
  OK(cuInit(0));
  OK(cudaGetDeviceCount(&n));
  for (int d = 0; d < n; ++d) {
    CUdevice dev;
    char name[80];
    size_t total;
    OK(cuDeviceGet(&dev, d));
    OK(cuDeviceGetName(name, sizeof name, dev));
    OK(cuDeviceTotalMem(&total, dev));
    std::printf("card %d: %s, %zu bytes = %.0f MiB\n", d, name, total, double(total) / MiB);
  }
  line("a context on every card");
  const bool small = argc > 2;
  if (small) {
    for (int d = 0; d < n; ++d) {
      OK(cudaSetDevice(d));
      OK(cudaDeviceSetLimit(cudaLimitStackSize, std::atoi(argv[2])));
    }
    line((std::string("only ") + argv[2] + " bytes of stack a thread asked for").c_str());
  }
  uint32_t* word;
  OK(cudaMalloc(&word, 256));
  OK(cudaMemset(word, 0, 256));
  line("256 bytes asked for on card 0");
  nothing<<<1, 1>>>();
  OK(cudaDeviceSynchronize());
  line("the first launch on card 0 (this program's code is loaded)");
  size_t stack;
  OK(cudaDeviceGetLimit(&stack, cudaLimitStackSize));
  std::printf("  stack a thread %s: %zu bytes\n", small ? "now" : "when nobody asks", stack);
  deep<224><<<1, 1>>>(word, 3);
  OK(cudaDeviceSynchronize());
  line("a kernel with 224 bytes of stack on card 0, the most a kernel of ours has");
  if (!small) {
    deep<4096><<<1, 1>>>(word, 3);
    OK(cudaDeviceSynchronize());
    line("a kernel with 4,096 bytes of stack on card 0");
  }
  if (n > 1) {
    for (int a = 0; a < n; ++a)
      for (int b = 0; b < n; ++b)
        if (a != b) {
          int can;
          OK(cudaDeviceCanAccessPeer(&can, a, b));
          OK(cudaSetDevice(a));
          if (can) OK(cudaDeviceEnablePeerAccess(b, 0));
        }
    OK(cudaSetDevice(0));
    line("every card may reach its neighbours");
  }
  std::vector<cudaStream_t> streams(6);
  for (auto& s : streams) {
    OK(cudaStreamCreate(&s));
    nothing<<<1, 1, 0, s>>>();
  }
  OK(cudaDeviceSynchronize());
  line("six more queues on card 0, each used once");
  std::vector<cudaGraphExec_t> graphs;
  for (int upto : {1, 10, 100}) {
    while (int(graphs.size()) < upto) {
      graphs.push_back(graph(130, word));
      OK(cudaGraphLaunch(graphs.back(), streams[0]));
    }
    OK(cudaDeviceSynchronize());
    line(("recorded graphs of 130 launches on card 0, launched once each: " + std::to_string(upto)).c_str());
  }
  for (int i = 0; i < 136; ++i) {
    graphs.push_back(graph(10, word));
    OK(cudaGraphLaunch(graphs.back(), streams[0]));
  }
  OK(cudaDeviceSynchronize());
  line("136 recorded graphs of 10 launches on card 0, launched once each");
  uint32_t ticks;
  OK(cudaMemcpy(&ticks, word, 4, cudaMemcpyDeviceToHost));
  say(ticks == 100 * 130 + 136 * 10, "the graphs ran: " + std::to_string(ticks));

  void* host;
  double t = now_us();
  OK(cudaHostAlloc(&host, pinned, 0));
  std::printf("  cudaHostAlloc of %zu GiB takes %.2f s\n", pinned >> 30, (now_us() - t) / 1e6);
  line("host memory by cudaHostAlloc");
  OK(cudaFreeHost(host));
  line("given back");
  void* m = mmap(nullptr, pinned, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (m == MAP_FAILED) say(false, "mmap");
  madvise(m, pinned, MADV_HUGEPAGE);
  std::memset(m, 1, pinned);
  for (unsigned flag : {0u, unsigned(cudaHostRegisterPortable)}) {
    t = now_us();
    OK(cudaHostRegister(m, pinned, flag));
    std::printf("  cudaHostRegister of %zu GiB takes %.2f s\n", pinned >> 30, (now_us() - t) / 1e6);
    line(flag ? "the same memory registered for all cards" : "host memory registered by card 0 for itself");
    OK(cudaHostUnregister(m));
    line("given back");
  }
  {
    Range r(size_t{32} << 30, {0});
    line("32 GiB of addresses reserved, nothing behind them");
    std::vector<CUmemGenericAllocationHandle> h;
    for (int i = 0; i < 256; ++i) h.push_back(make(0, Page));
    line("256 pieces of 2 MiB made (512 MiB)");
    for (int i = 0; i < 256; ++i) r.map(i * (size_t{1} << 27), h[i], Page);
    for (int i = 0; i < 256; ++i) r.open(i * (size_t{1} << 27), Page);
    line("and put behind addresses 128 MiB apart");
    for (int i = 0; i < 256; ++i) {
      r.unmap(i * (size_t{1} << 27), Page);
      OK(cuMemRelease(h[i]));
    }
    r.close();
    line("given back");
  }
  return 0;
}
