// SPDX-License-Identifier: Apache-2.0
// The hand-off of a chunk between two boards: read_hop.h says what it promises, README.md what it costs.
#include "read_hop.h"

#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstring>

// Builds spoiled on purpose; the test must refuse every one of them.
//   1 a message counts as landed before its last piece   2 the landing set is written before it is empty   3 the ring is written over before it was read
//   4 the last piece of a message goes to the wrong place   5 the copies do not wait for the stream that makes the bytes   6 `left` does not wait
#ifndef BREAK
#define BREAK 0
#endif

namespace {
constexpr uint32_t Over = 0x70000000u;  // more than any number that is ever waited for

// Words that only grow; each stands in a line of memory of its own.
enum Word { Sent = 0, Taken = 32, Landed = 64, Emptied = 96, Left = 128 };

#define TRY(call) \
  if (const int code = static_cast<int>(call)) return code

int device_of(int device) { return static_cast<int>(cudaSetDevice(device)); }
}  // namespace

struct inkling2_read_hop {
  inkling2_read_hop_plan plan;
  uint32_t* words;           // host memory
  uint32_t* landed;          // where a message's number lands: the receiving card's memory on the direct road, host memory on the other
  cudaStream_t send, take;   // of their own, so that copies run beside the cards' work
  cudaEvent_t ready;
  int64_t message = 0;       // sent so far, over all chunks
  int64_t piece = 0;         // that have gone through the ring so far
  int64_t pieces = 0;        // the ring holds

  int wait(cudaStream_t s, const uint32_t* word, int64_t value) const {
    return cuStreamWaitValue32(s, reinterpret_cast<CUdeviceptr>(word), static_cast<uint32_t>(std::max<int64_t>(value, 0)), CU_STREAM_WAIT_VALUE_GEQ);
  }
  // The driver puts a fence before the write: whoever sees the number sees the copies before it.
  int write(cudaStream_t s, const uint32_t* word, int64_t value) const {
    return cuStreamWriteValue32(s, reinterpret_cast<CUdeviceptr>(word), static_cast<uint32_t>(value), CU_STREAM_WRITE_VALUE_DEFAULT);
  }
};

extern "C" int inkling2_read_hop_open(const inkling2_read_hop_plan* p, inkling2_read_hop** out) {
  if (!p || !out || !p->landing || !p->words || p->landing_bytes <= 0 || p->messages <= 0 || p->piece <= 0 || p->piece % 4096) return cudaErrorInvalidValue;
  if (p->direct ? !p->card_words : !p->ring || p->ring_bytes < 2 * p->piece || p->ring_bytes % p->piece) return cudaErrorInvalidValue;
  if (p->direct && p->from != p->to) {  // without this the driver would carry the copies through host memory of its own and say nothing
    int reach = 0;
    TRY(cudaDeviceCanAccessPeer(&reach, p->from, p->to));
    if (!reach) return cudaErrorPeerAccessUnsupported;
    TRY(device_of(p->from));
    const cudaError_t code = cudaDeviceEnablePeerAccess(p->to, 0);
    if (code && code != cudaErrorPeerAccessAlreadyEnabled) return code;
    cudaGetLastError();
  }
  auto* hop = new inkling2_read_hop{};
  hop->plan = *p;
  hop->words = static_cast<uint32_t*>(p->words);
  hop->landed = p->direct ? static_cast<uint32_t*>(p->card_words) : hop->words + Landed;
  hop->pieces = p->direct ? 0 : p->ring_bytes / p->piece;
  TRY(device_of(p->to));
  TRY(cudaStreamCreate(&hop->take));
  TRY(device_of(p->from));
  TRY(cudaStreamCreate(&hop->send));
  TRY(cudaEventCreateWithFlags(&hop->ready, cudaEventDisableTiming));
  *out = hop;
  return 0;
}

extern "C" int inkling2_read_hop_send(inkling2_read_hop* h, const void* source, int64_t place, int64_t count, void* behind) {
  if (!h || count < 0 || place < 0 || place + count > h->plan.landing_bytes || (count && !source)) return cudaErrorInvalidValue;
  const int64_t chunk = h->message / h->plan.messages, step = h->plan.piece;
  const char* const from = static_cast<const char*>(source);
  char* const to = static_cast<char*>(h->plan.landing) + place;
  TRY(device_of(h->plan.from));
  TRY(cudaEventRecord(h->ready, static_cast<cudaStream_t>(behind)));
  if (BREAK != 5) TRY(cudaStreamWaitEvent(h->send, h->ready, 0));
  if (h->plan.direct) {
    if (BREAK != 2) TRY(h->wait(h->send, h->words + Emptied, chunk));
    if (BREAK == 1) TRY(cuMemsetD32Async(reinterpret_cast<CUdeviceptr>(h->landed), static_cast<uint32_t>(h->message + 1), 1, h->send));
    for (int64_t done = 0; done < count; done += step) {
      const int64_t n = std::min(step, count - done), last = BREAK == 4 && done && done + n == count ? 256 : 0;
      TRY(cudaMemcpyAsync(to + done - last, from + done, n, cudaMemcpyDeviceToDevice, h->send));
    }
    ++h->message;
    TRY(cuMemsetD32Async(reinterpret_cast<CUdeviceptr>(h->landed), static_cast<uint32_t>(h->message), 1, h->send));
    return h->write(h->send, h->words + Left, h->message);
  }
  TRY(device_of(h->plan.to));
  if (BREAK != 2) TRY(h->wait(h->take, h->words + Emptied, chunk));
  if (BREAK == 1) TRY(h->write(h->take, h->landed, h->message + 1));
  for (int64_t done = 0; done < count; done += step, ++h->piece) {
    const int64_t n = std::min(step, count - done), last = BREAK == 4 && done && done + n == count ? 256 : 0;
    char* const slot = static_cast<char*>(h->plan.ring) + h->piece % h->pieces * step;
    TRY(device_of(h->plan.from));
    if (BREAK != 3) TRY(h->wait(h->send, h->words + Taken, h->piece + 1 - h->pieces));
    TRY(cudaMemcpyAsync(slot, from + done, n, cudaMemcpyDeviceToHost, h->send));
    TRY(h->write(h->send, h->words + Sent, h->piece + 1));
    TRY(device_of(h->plan.to));
    TRY(h->wait(h->take, h->words + Sent, h->piece + 1));
    TRY(cudaMemcpyAsync(to + done - last, slot, n, cudaMemcpyHostToDevice, h->take));
    TRY(h->write(h->take, h->words + Taken, h->piece + 1));
  }
  ++h->message;
  TRY(h->write(h->take, h->landed, h->message));
  TRY(device_of(h->plan.from));
  return h->write(h->send, h->words + Left, h->message);
}

extern "C" int inkling2_read_hop_left(inkling2_read_hop* h, void* stream) {
  if (!h) return cudaErrorInvalidValue;
  TRY(device_of(h->plan.from));
  return BREAK == 6 ? 0 : h->wait(static_cast<cudaStream_t>(stream), h->words + Left, h->message);
}

extern "C" int inkling2_read_hop_landed(inkling2_read_hop* h, int64_t chunk, void* stream) {
  if (!h || chunk < 0) return cudaErrorInvalidValue;
  TRY(device_of(h->plan.to));
  return h->wait(static_cast<cudaStream_t>(stream), h->landed, (chunk + 1) * h->plan.messages);
}

extern "C" int inkling2_read_hop_emptied(inkling2_read_hop* h, int64_t chunk, void* behind) {
  if (!h || chunk < 0) return cudaErrorInvalidValue;
  TRY(device_of(h->plan.to));
  return h->write(static_cast<cudaStream_t>(behind), h->words + Emptied, chunk + 1);
}

extern "C" int inkling2_read_hop_abort(inkling2_read_hop* h) {
  if (!h) return cudaErrorInvalidValue;
  for (const Word w : {Sent, Taken, Landed, Emptied, Left}) static_cast<volatile uint32_t*>(h->words)[w] = Over;
  if (!h->plan.direct) return 0;
  // The word in the card's memory: by a stream of its own, the others may be waiting.
  cudaStream_t own;
  TRY(device_of(h->plan.to));
  TRY(cudaStreamCreate(&own));
  TRY(cudaMemsetAsync(h->landed, 0x70, 4, own));
  TRY(cudaStreamSynchronize(own));
  return cudaStreamDestroy(own);
}

extern "C" int inkling2_read_hop_close(inkling2_read_hop* h) {
  if (!h) return cudaErrorInvalidValue;
  TRY(device_of(h->plan.from));
  TRY(cudaStreamSynchronize(h->send));
  TRY(cudaStreamDestroy(h->send));
  TRY(cudaEventDestroy(h->ready));
  TRY(device_of(h->plan.to));
  TRY(cudaStreamSynchronize(h->take));
  TRY(cudaStreamDestroy(h->take));
  delete h;
  return 0;
}
