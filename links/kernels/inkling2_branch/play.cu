// SPDX-License-Identifier: Apache-2.0
// Small launches in the place of a round's, for the tests and the clock of branch.cu.
#include <cuda_runtime.h>
#include <stdint.h>

namespace {
constexpr int Threads = 256, SharedWords = 4096;  // a block of 16 KB of shared memory, as our small ones have

// A launch that has nothing to do but come and go; its first thread counts it.
__global__ void __launch_bounds__(Threads) pass(int32_t* count) {
  __shared__ int32_t room[SharedWords];
  if (blockIdx.x + threadIdx.x == 0) *count += 1;
  if (blockIdx.x > 1 << 20) {  // never: keeps the shared memory
    room[threadIdx.x * 16 % SharedWords] = threadIdx.x;
    __syncthreads();
    *count = room[*count % SharedWords];
  }
}

// What the verdict does for the round: round n's word out of a list that lies ready.
__global__ void say(int32_t* round, const int32_t* list, int length, int32_t* word) {
  *word = list[*round % length];
  *round += 1;
}

// Behind the branch: how many launches of the body this round has seen.
__global__ void note(int32_t* count, const int32_t* round, int32_t* log, int length) {
  log[(*round - 1) % length] = *count;
  *count = 0;
}

// Cards that wait for each other: tells the three others that it has come, then waits for them, `limit` ticks at the most. Every launch counts one further.
__global__ void meet(int32_t* turn, volatile int32_t* const* box, int card, int64_t limit, int32_t* missed) {
  const int32_t now = *turn += 1;
  for (int c = 0; c < 4; ++c)
    if (c != card) box[c][card * 32] = now;
  __threadfence_system();
  const int64_t begun = clock64();
  for (int c = 0; c < 4; ++c)
    while (c != card && box[card][c * 32] < now)
      if (clock64() - begun > limit) {
        *missed += 1;
        return;
      }
}

// Stands until the host's word is 1, `limit` ticks at the most.
__global__ void stand(const volatile int32_t* word, int64_t limit) {
  const int64_t begun = clock64();
  while (*word != 1 && clock64() - begun < limit) {}
}
}  // namespace

extern "C" int inkling2_play_pass(int32_t* count, int blocks, cudaStream_t q) { return pass<<<blocks, Threads, 0, q>>>(count), cudaGetLastError(); }
extern "C" int inkling2_play_say(int32_t* round, const int32_t* list, int length, int32_t* word, cudaStream_t q) { return say<<<1, 1, 0, q>>>(round, list, length, word), cudaGetLastError(); }
extern "C" int inkling2_play_note(int32_t* count, const int32_t* round, int32_t* log, int length, cudaStream_t q) { return note<<<1, 1, 0, q>>>(count, round, log, length), cudaGetLastError(); }
extern "C" int inkling2_play_meet(int32_t* turn, volatile int32_t* const* box, int card, int64_t limit, int32_t* missed, cudaStream_t q) {
  return meet<<<1, 1, 0, q>>>(turn, box, card, limit, missed), cudaGetLastError();
}
extern "C" int inkling2_play_stand(const int32_t* word, int64_t limit, cudaStream_t q) { return stand<<<1, 1, 0, q>>>(word, limit), cudaGetLastError(); }
