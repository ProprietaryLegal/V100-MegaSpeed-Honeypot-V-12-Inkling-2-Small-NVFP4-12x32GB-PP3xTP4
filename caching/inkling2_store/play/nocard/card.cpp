// SPDX-License-Identifier: Apache-2.0
// The played cards (cuda_runtime.h says what they keep of real ones). SEED of the environment: when their threads stop, and for how long. PIN_MS: how long it takes to pin a piece of memory.
// PIN_APART: while nobody waits for that memory, two never pin at once, and the driver has half as long for others behind every piece.
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <set>
#include <thread>
#include <utility>

#include "cuda.h"
#include "cuda_runtime.h"

namespace {
constexpr size_t Piece = 2 << 20;  // of a card's memory behind an address
constexpr int Rubbish = 0xCD;

int of_environment(const char* name, int otherwise) {
  const char* v = std::getenv(name);
  return v ? std::atoi(v) : otherwise;
}
uint64_t next_seed() {
  static std::atomic<uint64_t> n{uint64_t(of_environment("SEED", 1)) * 1000003};
  return n.fetch_add(1);
}
void stops_now_and_then(unsigned one_in, unsigned most_us) {
  thread_local std::mt19937_64 rng(next_seed());
  if (rng() % one_in) return;
  std::this_thread::sleep_for(std::chrono::microseconds(rng() % 32 ? rng() % most_us : rng() % (16 * most_us)));
}
[[noreturn]] void wrong(const char* what) {
  std::printf("FAIL the played card: %s\n", what);
  std::fflush(stdout);
  std::_Exit(1);
}

thread_local int device = 0;
thread_local cudaError_t last = cudaSuccess;

struct Over {  // counts what was given to do and what of it is done
  std::mutex m;
  std::condition_variable moved;
  uint64_t given = 0, done = 0;
  void give() {
    std::lock_guard<std::mutex> l(m);
    ++given;
  }
  void one() {
    {
      std::lock_guard<std::mutex> l(m);
      ++done;
    }
    moved.notify_all();
  }
  void wait() {
    std::unique_lock<std::mutex> l(m);
    const uint64_t upto = given;
    moved.wait(l, [&] { return done >= upto; });
  }
  bool all() {
    std::lock_guard<std::mutex> l(m);
    return done == given;
  }
};
}  // namespace

struct PlayedStream {
  const int device;
  const bool alone;  // calls that wait for "the card" do not wait for it
  Over over;
  std::condition_variable more;
  std::deque<std::function<void()>> line;
  bool end = false;
  std::thread hand;

  PlayedStream(int d, bool a) : device(d), alone(a), hand([this] { plays(); }) {}
  void put(std::function<void()> work) {
    stops_now_and_then(64, 300);
    {
      std::lock_guard<std::mutex> l(over.m);
      line.push_back(std::move(work)), ++over.given;
    }
    more.notify_one();
  }
  void plays() {
    for (;;) {
      std::function<void()> work;
      {
        std::unique_lock<std::mutex> l(over.m);
        more.wait(l, [&] { return end || !line.empty(); });
        if (line.empty()) return;
        work = std::move(line.front());
        line.pop_front();
      }
      stops_now_and_then(8, 1000);
      work();
      over.one();
    }
  }
};
struct PlayedEvent {
  const int device;
  std::shared_ptr<Over> over = std::make_shared<Over>();
};

namespace {
std::mutex streams_m;
std::set<PlayedStream*> streams;
void idle(int d, bool all) {  // of its streams, or of those that do not stand alone
  std::set<PlayedStream*> now;
  {
    std::lock_guard<std::mutex> l(streams_m);
    now = streams;
  }
  for (PlayedStream* s : now)
    if (s->device == d && (all || !s->alone)) s->over.wait();
}

class Ranges {  // pieces of addresses that do not overlap
 public:
  bool put(uintptr_t p, size_t n) {
    std::lock_guard<std::mutex> l(m_);
    const auto next = at_.lower_bound(p);
    if (next != at_.end() && next->first < p + n) return false;
    if (next != at_.begin() && std::prev(next)->first + std::prev(next)->second > p) return false;
    at_.emplace(p, n);
    return true;
  }
  size_t take(uintptr_t p) {  // its size, 0: none begins there
    std::lock_guard<std::mutex> l(m_);
    const auto it = at_.find(p);
    if (it == at_.end()) return 0;
    const size_t n = it->second;
    at_.erase(it);
    return n;
  }
  bool holds(uintptr_t p, size_t n) {  // all of it in one piece
    std::lock_guard<std::mutex> l(m_);
    auto it = at_.upper_bound(p);
    return it != at_.begin() && (--it, p + n <= it->first + it->second);
  }

 private:
  std::mutex m_;
  std::map<uintptr_t, size_t> at_;
};
Ranges plain, pinned, reserved, mapped, open_;

uintptr_t at(const void* p) { return reinterpret_cast<uintptr_t>(p); }
void* room(size_t bytes, int may) {
  void* p = mmap(nullptr, bytes, may, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
  if (p == MAP_FAILED) wrong("no more memory");
  return p;
}
size_t whole(size_t bytes) { return (bytes + 4095) / 4096 * 4096; }
cudaError_t belongs(int d) { return d == device ? cudaSuccess : cudaErrorInvalidResourceHandle; }
}  // namespace

__thread uint3 blockIdx, threadIdx, gridDim, blockDim;
long long clock64() {
  std::this_thread::sleep_for(std::chrono::microseconds(20));
  return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count() * 7 / 5;
}

cudaError_t cudaGetLastError() { return std::exchange(last, cudaSuccess); }
cudaError_t cudaGetDeviceCount(int* n) { return *n = of_environment("CARDS", 1), cudaSuccess; }
cudaError_t cudaSetDevice(int d) { return device = d, cudaSuccess; }
cudaError_t cudaDeviceSynchronize() { return idle(device, true), cudaSuccess; }

cudaError_t cudaStreamCreateWithFlags(cudaStream_t* s, unsigned flags) {
  *s = new PlayedStream(device, flags & cudaStreamNonBlocking);
  std::lock_guard<std::mutex> l(streams_m);
  streams.insert(*s);
  return cudaSuccess;
}
cudaError_t cudaStreamCreate(cudaStream_t* s) { return cudaStreamCreateWithFlags(s, 0); }
cudaError_t cudaStreamSynchronize(cudaStream_t s) { return s->over.wait(), cudaSuccess; }
cudaError_t cudaStreamDestroy(cudaStream_t s) {
  {
    std::lock_guard<std::mutex> l(streams_m);
    streams.erase(s);
  }
  {
    std::lock_guard<std::mutex> l(s->over.m);
    s->end = true;
  }
  s->more.notify_one(), s->hand.join();
  delete s;
  return cudaSuccess;
}

cudaError_t cudaEventCreateWithFlags(cudaEvent_t* e, unsigned) { return *e = new PlayedEvent{device}, cudaSuccess; }
cudaError_t cudaEventCreate(cudaEvent_t* e) { return cudaEventCreateWithFlags(e, 0); }
cudaError_t cudaEventRecord(cudaEvent_t e, cudaStream_t s) {
  if (e->device != s->device) return cudaErrorInvalidResourceHandle;
  if (const cudaError_t code = belongs(s->device)) return code;
  e->over->give();
  s->put([over = e->over] { over->one(); });
  return cudaSuccess;
}
cudaError_t cudaEventQuery(cudaEvent_t e) { return e->over->all() ? cudaSuccess : cudaErrorNotReady; }
cudaError_t cudaEventSynchronize(cudaEvent_t e) { return e->over->wait(), cudaSuccess; }
cudaError_t cudaEventDestroy(cudaEvent_t e) { return delete e, cudaSuccess; }

cudaError_t played_malloc(void** p, size_t bytes) {
  *p = room(whole(bytes), PROT_READ | PROT_WRITE);
  std::memset(*p, Rubbish, bytes);
  plain.put(at(*p), whole(bytes));
  return cudaSuccess;
}
cudaError_t cudaFree(void* p) {
  const size_t bytes = plain.take(at(p));
  if (!bytes) return cudaErrorInvalidValue;
  return munmap(p, bytes), cudaSuccess;
}
cudaError_t played_host_alloc(void** p, size_t bytes) { return played_malloc(p, bytes), pinned.put(at(*p), whole(bytes)), cudaSuccess; }
cudaError_t cudaFreeHost(void* p) { return pinned.take(at(p)) ? cudaFree(p) : cudaErrorInvalidValue; }
cudaError_t cudaHostRegister(void* p, size_t bytes, unsigned) {
  static const int takes = of_environment("PIN_MS", 0);  // the real driver needs some 60 for 256 MB, and more on a machine whose memory is full of files
  static const bool apart = of_environment("PIN_APART", 0);
  static std::mutex turn;
  std::unique_lock<std::mutex> alone(turn, std::try_to_lock);
  if (apart && !alone) wrong("two threads pin at the same time, and nobody else comes to the driver");
  static auto free = std::chrono::steady_clock::now() - std::chrono::hours(1);
  if (apart && std::chrono::steady_clock::now() - free < std::chrono::milliseconds(takes) * 2 / 5) wrong("a piece is pinned right behind another, and nobody else comes to the driver");
  std::this_thread::sleep_for(std::chrono::milliseconds(takes));
  if (alone) free = std::chrono::steady_clock::now();
  return at(p) % 4096 || !bytes || !pinned.put(at(p), bytes) ? cudaErrorInvalidValue : cudaSuccess;
}
cudaError_t cudaHostUnregister(void* p) { return pinned.take(at(p)) ? cudaSuccess : cudaErrorInvalidValue; }

cudaError_t cudaMemset(void* p, int value, size_t bytes) { return idle(device, false), std::memset(p, value, bytes), cudaSuccess; }
cudaError_t cudaMemsetAsync(void* p, int value, size_t bytes, cudaStream_t s) {
  if (const cudaError_t code = belongs(s->device)) return code;
  return s->put([=] { std::memset(p, value, bytes); }), cudaSuccess;
}
cudaError_t cudaMemcpy(void* to, const void* from, size_t bytes, cudaMemcpyKind) { return idle(device, false), std::memcpy(to, from, bytes), cudaSuccess; }
cudaError_t cudaMemcpyAsync(void* to, const void* from, size_t bytes, cudaMemcpyKind kind, cudaStream_t s) {
  if (const cudaError_t code = belongs(s->device)) return code;
  if (!pinned.holds(at(kind == cudaMemcpyHostToDevice ? from : to), bytes)) return cudaErrorInvalidValue;
  return s->put([=] { std::memcpy(to, from, bytes); }), cudaSuccess;
}

void played_launch(Loaded& file, cudaStream_t s, std::function<void()> work) {
  if (s && (last = belongs(s->device))) return;
  {
    static std::mutex loading;
    std::lock_guard<std::mutex> l(loading);
    if (!file.on[device]) idle(device, true), file.on[device] = true;
  }
  if (s) return s->put(std::move(work));
  idle(device, false), work();
}

// ---- memory behind addresses

namespace {
struct Frames {  // the cards' memory: pieces of one file that lies nowhere
  std::mutex m;
  const int file = memfd_create("cards", 0);
  size_t end = 0;
  std::multimap<size_t, size_t> spare;  // size, place
  std::map<CUmemGenericAllocationHandle, std::pair<size_t, size_t>> taken;  // place, size
  CUmemGenericAllocationHandle next = 1;
} frames;
}  // namespace

CUresult cuInit(unsigned) { return CUDA_SUCCESS; }
CUresult cuMemAddressReserve(CUdeviceptr* p, size_t bytes, size_t, CUdeviceptr, unsigned long long) {
  if (!bytes || bytes % Piece) return CUDA_ERROR_INVALID_VALUE;
  *p = at(room(bytes, PROT_NONE));
  return reserved.put(*p, bytes), CUDA_SUCCESS;
}
CUresult cuMemAddressFree(CUdeviceptr p, size_t bytes) {
  if (reserved.take(p) != bytes) return CUDA_ERROR_INVALID_VALUE;
  return munmap(reinterpret_cast<void*>(p), bytes), CUDA_SUCCESS;
}
CUresult cuMemCreate(CUmemGenericAllocationHandle* h, size_t bytes, const CUmemAllocationProp*, unsigned long long) {
  if (!bytes || bytes % Piece) return CUDA_ERROR_INVALID_VALUE;
  std::lock_guard<std::mutex> l(frames.m);
  size_t place = frames.end;
  if (const auto it = frames.spare.find(bytes); it != frames.spare.end()) place = it->second, frames.spare.erase(it);
  else if (ftruncate(frames.file, off_t(frames.end += bytes))) return CUDA_ERROR_OUT_OF_MEMORY;
  void* p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, frames.file, off_t(place));
  if (p == MAP_FAILED) return CUDA_ERROR_OUT_OF_MEMORY;
  std::memset(p, Rubbish, bytes);
  munmap(p, bytes);
  *h = frames.next++;
  frames.taken[*h] = {place, bytes};
  return CUDA_SUCCESS;
}
CUresult cuMemRelease(CUmemGenericAllocationHandle h) {
  std::lock_guard<std::mutex> l(frames.m);
  const auto it = frames.taken.find(h);
  if (it == frames.taken.end()) return CUDA_ERROR_INVALID_VALUE;
  frames.spare.emplace(it->second.second, it->second.first);
  frames.taken.erase(it);
  return CUDA_SUCCESS;
}
CUresult cuMemMap(CUdeviceptr p, size_t bytes, size_t offset, CUmemGenericAllocationHandle h, unsigned long long) {
  std::lock_guard<std::mutex> l(frames.m);
  const auto it = frames.taken.find(h);
  if (it == frames.taken.end() || offset || it->second.second != bytes || p % Piece % 4096 || !reserved.holds(p, bytes) || !mapped.put(p, bytes)) return CUDA_ERROR_INVALID_VALUE;
  if (mmap(reinterpret_cast<void*>(p), bytes, PROT_NONE, MAP_SHARED | MAP_FIXED, frames.file, off_t(it->second.first)) == MAP_FAILED) return CUDA_ERROR_OUT_OF_MEMORY;
  return CUDA_SUCCESS;
}
CUresult cuMemUnmap(CUdeviceptr p, size_t bytes) {
  if (mapped.take(p) != bytes) return CUDA_ERROR_INVALID_VALUE;
  open_.take(p);
  return mmap(reinterpret_cast<void*>(p), bytes, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE | MAP_FIXED, -1, 0) == MAP_FAILED ? CUDA_ERROR_OUT_OF_MEMORY : CUDA_SUCCESS;
}
CUresult cuMemSetAccess(CUdeviceptr p, size_t bytes, const CUmemAccessDesc*, size_t) {
  if (!mapped.holds(p, bytes) || mprotect(reinterpret_cast<void*>(p), bytes, PROT_READ | PROT_WRITE)) return CUDA_ERROR_INVALID_VALUE;
  return open_.put(p, bytes), CUDA_SUCCESS;
}
CUresult cuPointerGetAttribute(void* to, CUpointer_attribute, CUdeviceptr p) { return *static_cast<uint32_t*>(to) = open_.holds(p, 1), CUDA_SUCCESS; }
