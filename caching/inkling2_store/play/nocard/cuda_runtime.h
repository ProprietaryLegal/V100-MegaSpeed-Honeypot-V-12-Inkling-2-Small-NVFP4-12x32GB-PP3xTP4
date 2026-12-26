// SPDX-License-Identifier: Apache-2.0
// Cards played by the processor, for the programs of this folder only: what store.cpp, mark.cu and cards.cu call of CUDA, with threads as streams and memory of the machine as memory of a card.
// So thousands of turns can be played where no card is, and the compiler's checkers see what no card can show: a host thread that writes what a copy still reads (thread sanitizer), an address
// behind an end (address sanitizer). What is kept of the real thing, because the store relies on it or could break on it:
//   a stream does one thing after the other, and nothing says when: its thread stops now and then for up to a few milliseconds;
//   an event is over when what stood before it in its stream is over;
//   a stream, an event or a launch belongs to the card its thread had chosen: another one gives error 400;
//   a copy may touch host memory only inside one piece that was pinned (error 1 otherwise), and never waits for the host;
//   an address of cuMemAddressReserve has memory only between cuMemMap and cuMemUnmap, and opens with cuMemSetAccess: everything else ends the program;
//   new memory is full of rubbish;
//   the first launch of a file's kernels on a card waits until nothing runs there any more.
#pragma once
#include <cstddef>
#include <cstdint>
#include <functional>

#define __global__ static
#define __host__
#define __device__

struct uint3 { unsigned x, y, z; };
struct uint4 { unsigned x, y, z, w; };
inline uint4 make_uint4(unsigned x, unsigned y, unsigned z, unsigned w) { return {x, y, z, w}; }
extern __thread uint3 blockIdx, threadIdx, gridDim, blockDim;  // read in every innermost loop: thread_local would ask each time whether it has been made
long long clock64();  // 1,400 a microsecond; whoever looks at the clock over and over leaves the processor to others
inline uint32_t atomicMax(uint32_t* at, uint32_t v) { const uint32_t old = *at; if (v > old) *at = v; return old; }  // the launches of a stream follow each other, and one thread plays them
inline uint32_t atomicAdd(uint32_t* at, uint32_t v) { const uint32_t old = *at; *at = old + v; return old; }

enum cudaError_t : int { cudaSuccess = 0, cudaErrorInvalidValue = 1, cudaErrorMemoryAllocation = 2, cudaErrorInvalidResourceHandle = 400, cudaErrorNotReady = 600 };
enum cudaMemcpyKind { cudaMemcpyHostToDevice = 1, cudaMemcpyDeviceToHost = 2 };
constexpr unsigned cudaStreamNonBlocking = 1, cudaEventBlockingSync = 1, cudaEventDisableTiming = 2, cudaHostRegisterDefault = 0;
struct PlayedStream;
struct PlayedEvent;
using cudaStream_t = PlayedStream*;
using cudaEvent_t = PlayedEvent*;

cudaError_t cudaGetLastError();
cudaError_t cudaGetDeviceCount(int* n);  // CARDS of the environment, or 1
cudaError_t cudaSetDevice(int device);
cudaError_t cudaDeviceSynchronize();
cudaError_t cudaStreamCreate(cudaStream_t* s);
cudaError_t cudaStreamCreateWithFlags(cudaStream_t* s, unsigned flags);
cudaError_t cudaStreamSynchronize(cudaStream_t s);
cudaError_t cudaStreamDestroy(cudaStream_t s);
cudaError_t cudaEventCreate(cudaEvent_t* e);
cudaError_t cudaEventCreateWithFlags(cudaEvent_t* e, unsigned flags);
cudaError_t cudaEventRecord(cudaEvent_t e, cudaStream_t s);
cudaError_t cudaEventQuery(cudaEvent_t e);
cudaError_t cudaEventSynchronize(cudaEvent_t e);
cudaError_t cudaEventDestroy(cudaEvent_t e);
cudaError_t played_malloc(void** p, size_t bytes);
cudaError_t played_host_alloc(void** p, size_t bytes);
template <class T> cudaError_t cudaMalloc(T** p, size_t bytes) { return played_malloc(reinterpret_cast<void**>(p), bytes); }
template <class T> cudaError_t cudaHostAlloc(T** p, size_t bytes, unsigned) { return played_host_alloc(reinterpret_cast<void**>(p), bytes); }
cudaError_t cudaFree(void* p);
cudaError_t cudaFreeHost(void* p);
cudaError_t cudaHostRegister(void* p, size_t bytes, unsigned flags);
cudaError_t cudaHostUnregister(void* p);
cudaError_t cudaMemset(void* p, int value, size_t bytes);
cudaError_t cudaMemsetAsync(void* p, int value, size_t bytes, cudaStream_t s);
cudaError_t cudaMemcpy(void* to, const void* from, size_t bytes, cudaMemcpyKind kind);
cudaError_t cudaMemcpyAsync(void* to, const void* from, size_t bytes, cudaMemcpyKind kind, cudaStream_t s);

// ON_CARD(kernel, blocks, threads, stream)(arguments), as ../../on_card.h has it for real cards
struct Loaded { bool on[16] = {}; };  // has a kernel of this file been on this card?
namespace { Loaded loaded_here; }
void played_launch(Loaded& file, cudaStream_t s, std::function<void()> work);
template <class Kernel>
struct Ready {
  Kernel kernel;
  unsigned blocks, threads;
  cudaStream_t stream;
  Loaded& file;
  template <class... A>
  void operator()(A... a) const {
    played_launch(file, stream, [=, k = kernel, blocks = blocks, threads = threads] {
      gridDim = {blocks, 1, 1}, blockDim = {threads, 1, 1};
      for (unsigned b = 0; b < blocks; ++b)
        for (unsigned t = 0; t < threads; ++t) blockIdx = {b, 0, 0}, threadIdx = {t, 0, 0}, k(a...);
    });
  }
};
template <class Kernel>
Ready<Kernel> ready(Loaded& file, Kernel k, int blocks, int threads, cudaStream_t s) { return {k, unsigned(blocks), unsigned(threads), s, file}; }
#define ON_CARD(kernel, blocks, threads, stream) ready(loaded_here, [](auto... a) { kernel(a...); }, blocks, threads, stream)
#define PLAYED_CARDS
