// SPDX-License-Identifier: Apache-2.0
// How the four cards of a board tell each other that something is whole. For any kernel that starts behind the other cards' work or ends with rows
// of its own in their memory.
//
// Every card has one page of flags in its own memory, zeroed once at the start of the engine. Word c of a group is written by card c only and holds
// the number of the last launch card c is through with. Numbers grow from launch to launch, alike on all four cards, so nothing is ever put back and
// a graph can be replayed. A card may be ahead, never by a whole launch: it needs this card's rows to go on.
//
// Order: whoever raises a word has fenced behind everything it speaks for. Within a block that is a barrier and then one thread's fence; a kernel's
// stores that ended before this one began are covered too (PTX ISA, memory consistency model: causality order runs through barriers and launches).
// Use one fence per block to publish its writes.
//
// The form of the wait follows links/kernels/v41lk23 (this repository) and vLLM's csrc/inkling2/seq_parallel.cu (59e27f24, Apache-2.0). No code copied.
#pragma once
#include <cuda_runtime.h>

#include <cstdint>

namespace four {
constexpr int Cards = 4;

struct alignas(128) Flags {
  uint32_t whole[Cards];   // [c]: card c's part of a sum is complete and lies where this card reads it
  uint32_t landed[Cards];  // [c]: every row this card gets from card c is in this card's memory
  uint32_t done;           // blocks of the running launch that have ended; 0 again when the launch has
  uint32_t pad[23];
};
static_assert(sizeof(Flags) == 128);

// Pinned host memory, one a card. `who` is 0 while all is well; otherwise bits 0 to 3 name the cards that did not come and bits 4 up the place of the wait.
struct Late {
  uint32_t who, call;
};

__device__ __forceinline__ void fence() { asm volatile("membar.sys;" ::: "memory"); }

__device__ __forceinline__ void raise(uint32_t* word, uint32_t call) {
  asm volatile("st.volatile.global.u32 [%0], %1;" ::"l"(word), "r"(call) : "memory");
}

// The cards whose word has not reached `call`, one bit each.
__device__ __forceinline__ uint32_t missing(const uint32_t* words, uint32_t call) {
  uint32_t a, b, c, d;
  asm volatile("ld.volatile.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(a), "=r"(b), "=r"(c), "=r"(d) : "l"(words) : "memory");
  return (static_cast<int32_t>(a - call) < 0 ? 1u : 0u) | (static_cast<int32_t>(b - call) < 0 ? 2u : 0u) | (static_cast<int32_t>(c - call) < 0 ? 4u : 0u) |
         (static_cast<int32_t>(d - call) < 0 ? 8u : 0u);
}

// One thread waits for the words of the cards in `wanted`. 0: all came, and what they stored before is visible. Otherwise who had not come when the clock
// reached `until`.
__device__ __forceinline__ uint32_t await(const uint32_t* words, uint32_t call, uint32_t wanted, int64_t until) {
  uint32_t left;
  while ((left = missing(words, call) & wanted) && clock64() < until) {
  }
  fence();
  return left;
}

__device__ __forceinline__ void report(Late* late, uint32_t who, int place, uint32_t call) {
  raise(&late->call, call);
  fence();
  raise(&late->who, who | static_cast<uint32_t>(place) << 4);
}
}  // namespace four
