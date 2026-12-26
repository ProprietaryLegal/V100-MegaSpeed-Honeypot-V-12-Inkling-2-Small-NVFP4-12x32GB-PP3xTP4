// SPDX-License-Identifier: Apache-2.0
// What passes between threads and cards: the pinned memory, read and written so that a flag that has been seen means that everything it stands for can be read; a ring between
// two threads; a bell for whoever sleeps.
//
// Cards to host. A kernel writes the body, then membar.sys, then the flag (PTX: "waits until all prior memory accesses requested by this thread have been performed", for the host
// too); the queue's own mark (cuStreamWriteValue32) comes behind such a fence for all work before it. The host loads the flag first (acquire), then the body: x86 keeps loads in order.
// Host to cards. The body is stored first, the flag last (release): x86 keeps stores in order, and a card's read over the bus is answered from the caches. How a kernel reads a
// record is its own affair: the flag, then a fence, then the body.
#pragma once
#include <linux/futex.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <atomic>
#include <cstdint>
#include <cstring>
#include <memory>

#include "guesses.h"
#include "inkling2_abi.h"
#include "rows.h"

namespace ink::run {
constexpr int MarkApart = 16;  // words between two marks: a line of its own for each

// Pinned memory, laid out by the engine; every address is good on the host and on all cards.
struct PostC {
  Round* start;            // [StepRing]
  const Verdict* verdict;  // [StepRing]
  const Verdict* first;    // [ChunkRing], by the chunk's number
  const Block* block;      // [seats]
  Chunk* chunk;            // [ChunkRing]
  const uint32_t* status;  // [stages][cards], 0: well
  uint32_t* mark;          // [stages][queues][cards][MarkApart]: how many graphs of that queue have ended
  uint32_t* alive;         // [seats], room for a whole number of fours: the chain that lives in each seat as far as the host knows. Stage B lets rounds of older ones pass
  Wish* wish;              // [seats]: the last further block of guesses that was asked of stage C in each seat
};

inline uint32_t flag(const uint32_t* p) { return __atomic_load_n(p, __ATOMIC_ACQUIRE); }

// Word by word, because a block may be written over while it is copied; whoever copies one says how that is found out. The first `known` bytes stand in *to already.
template <class T>
void copy_behind(const T* from, size_t known, T* to) {
  static_assert(sizeof(T) % 4 == 0);
  uint32_t copy[sizeof(T) / 4];
  for (size_t i = known / 4; i < sizeof(T) / 4; ++i) copy[i] = __atomic_load_n(reinterpret_cast<const uint32_t*>(from) + i, __ATOMIC_RELAXED);
  std::memcpy(reinterpret_cast<char*>(to) + known, copy + known / 4, sizeof(T) - known);
}
// A record whose first word is its flag.
template <class T>
bool take(const T* from, uint32_t number, T* to) {
  if (flag(reinterpret_cast<const uint32_t*>(from)) != number) return false;
  std::memcpy(static_cast<void*>(to), &number, sizeof number);
  copy_behind(from, sizeof number, to);
  return true;
}
// Two words that are written and read as one.
template <class T>
uint64_t both(const T* p) {
  static_assert(alignof(T) % 8 == 0);
  return __atomic_load_n(reinterpret_cast<const uint64_t*>(p), __ATOMIC_ACQUIRE);
}
inline bool take(const Block* from, const Awaited& a, Block* to) {
  const uint64_t w = both(from);
  if (!a.is(uint32_t(w), int32_t(w >> 32))) return false;
  std::memcpy(static_cast<void*>(to), &w, sizeof w);
  copy_behind(from, sizeof w, to);
  return true;
}
inline void put(Wish* to, const Wish& w) { __atomic_store_n(reinterpret_cast<uint64_t*>(to), uint64_t(uint32_t(w.last)) << 32 | w.chain, __ATOMIC_RELEASE); }
inline void put(Round* to, const Round& r) {
  std::memcpy(&to->slot, &r.slot, sizeof(Round) - offsetof(Round, slot));
  __atomic_store_n(&to->step, r.step, __ATOMIC_RELEASE);
}

// One thread puts in, one takes out; neither ever waits for the other.
template <class T, uint32_t Size>
class Ring {
  static_assert((Size & (Size - 1)) == 0);

 public:
  bool put(T&& x) {
    const uint32_t in = in_.load(std::memory_order_relaxed);
    if (in - out_.load(std::memory_order_acquire) == Size) return false;
    slot_[in % Size] = std::move(x);
    in_.store(in + 1, std::memory_order_release);
    return true;
  }
  bool take(T* x) {
    const uint32_t out = out_.load(std::memory_order_relaxed);
    if (in_.load(std::memory_order_acquire) == out) return false;
    *x = std::move(slot_[out % Size]);
    out_.store(out + 1, std::memory_order_release);
    return true;
  }
  bool empty() const { return in_.load(std::memory_order_acquire) == out_.load(std::memory_order_acquire); }

 private:
  alignas(64) std::atomic<uint32_t> in_{0};
  alignas(64) std::atomic<uint32_t> out_{0};
  std::unique_ptr<T[]> slot_{new T[Size]};
};

// Whoever sleeps looks at the count, checks that there is nothing to do, and sleeps only as long as the count stays the same.
class Bell {
 public:
  void ring() {
    count_.fetch_add(1);
    if (asleep_.load()) syscall(SYS_futex, &count_, FUTEX_WAKE_PRIVATE, INT32_MAX, nullptr, nullptr, 0);
  }
  uint32_t count() const { return count_.load(); }
  void sleep(uint32_t seen, int64_t ns) {
    const timespec t{ns / 1'000'000'000, ns % 1'000'000'000};
    asleep_.fetch_add(1);
    if (count_.load() == seen) syscall(SYS_futex, &count_, FUTEX_WAIT_PRIVATE, seen, &t, nullptr, 0);
    asleep_.fetch_sub(1);
  }

 private:
  alignas(64) std::atomic<uint32_t> count_{0};
  std::atomic<int32_t> asleep_{0};
};
}  // namespace ink::run
