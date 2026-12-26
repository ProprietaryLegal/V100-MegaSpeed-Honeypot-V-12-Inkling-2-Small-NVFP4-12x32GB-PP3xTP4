// SPDX-License-Identifier: Apache-2.0
// The steps of stages.h as kernels in recorded graphs, on real queues: what the runner launches in its tests on a card. One or more stages may share a card: every card of a stage
// has its own memory and its own two queues, as if it were alone (CUDA_DEVICE_MAX_CONNECTIONS must be as high as the queues are many, or one that waits holds up another).
#include <cuda.h>
#include <cuda_runtime.h>

#include <cstdio>

#include "stages.h"

using namespace ink;
using namespace ink::run;
using namespace ink::run::stages;

namespace {
#define KERNEL(step) \
  __global__ void step##_kernel(const All a) { step(a); }
KERNEL(start_round)
KERNEL(take_round)
KERNEL(work_round)
KERNEL(send_round)
KERNEL(judge)
KERNEL(draft_round)
KERNEL(take_chunk)
KERNEL(work_chunk)
KERNEL(copy_chunk)
KERNEL(choose)
__global__ void idle_kernel(const All a) {
  if (a.card->head.live == INT32_MIN) lay(a.status, 1);
}
__global__ void clear_kernel(const All a, const Pains pains) { clear(a, pains); }

int check(int code, const char* what) {
  if (code) fprintf(stderr, "cards: %s: CUDA error %d\n", what, code);
  return code;
}
#define OK(call)                                          \
  do {                                                    \
    if (const int code = check(call, #call)) return code; \
  } while (0)

template <class T>
int pinned(T** p, size_t n) {
  return cudaHostAlloc(reinterpret_cast<void**>(const_cast<std::remove_const_t<T>**>(p)), n * sizeof(T), cudaHostAllocPortable | cudaHostAllocMapped);
}
template <class F>
int record(cudaStream_t queue, void** out, F launches) {
  cudaGraph_t graph;
  cudaGraphExec_t ready;
  OK(cudaStreamBeginCapture(queue, cudaStreamCaptureModeThreadLocal));
  launches(queue);
  OK(cudaStreamEndCapture(queue, &graph));
  OK(cudaGetLastError());
  OK(cudaGraphInstantiateWithFlags(&ready, graph, 0));
  OK(cudaGraphDestroy(graph));
  *out = ready;
  return 0;
}
int once(void* graph, void* queue) {
  OK(cudaGraphLaunch(static_cast<cudaGraphExec_t>(graph), static_cast<cudaStream_t>(queue)));
  OK(cudaStreamSynchronize(static_cast<cudaStream_t>(queue)));
  return 0;
}
}  // namespace

extern "C" int play_post(int seats, int longest, PlayPost* p) {
  *p = {};
  p->seats = seats, p->longest = longest;
  OK(pinned(&p->post.start, StepRing));
  OK(pinned(&p->post.verdict, StepRing));
  OK(pinned(&p->post.first, ChunkRing));
  OK(pinned(&p->post.block, seats));
  OK(pinned(&p->post.chunk, ChunkRing));
  OK(pinned(&p->post.status, Stages * Cards));
  OK(pinned(&p->post.mark, Stages * Queues * Cards * MarkApart));
  OK(pinned(&p->post.alive, seats));
  OK(pinned(&p->post.wish, seats));
  OK(pinned(&p->word, 2 * Landings));
  OK(pinned(&p->landing, 2 * Cards * Landings));
  OK(pinned(&p->heap, 2 * Cards * Heaps));
  OK(pinned(&p->stamp, Stages * 2 * Stamps));
  wipe(*p);
  return 0;
}

extern "C" int play_card(PlayCard* c, const PlayPost* p) {
  const int s = c->stage;
  OK(cudaSetDevice(c->device));
  cudaStream_t queue[Queues];
  for (auto& q : queue) OK(cudaStreamCreateWithFlags(&q, cudaStreamNonBlocking));
  All& a = c->all;
  a = all_of(*c, *p);
  OK(cudaMalloc(&a.card, sizeof(Card)));
  if (s < 2) OK(cudaMalloc(&a.ring, sizeof(uint32_t) * toy::Ring * p->seats));
  if (s == 2) OK(cudaMalloc(&a.now, sizeof(Now) * p->seats));
  if (s == 2) OK(cudaMalloc(&a.text, sizeof(int32_t) * p->longest * p->seats));
  if (s == 2) OK(cudaMemset(a.text, 0, sizeof(int32_t) * p->longest * p->seats));
  OK(record(queue[0], &c->round, [&](cudaStream_t q) {
    if (s) take_round_kernel<<<1, 1, 0, q>>>(a);
    else start_round_kernel<<<1, 1, 0, q>>>(a);
    work_round_kernel<<<1, 1, 0, q>>>(a);
    for (int i = 0; i < c->nodes - 4; ++i) idle_kernel<<<2, 64, 0, q>>>(a);
    if (s < 2) send_round_kernel<<<1, 1, 0, q>>>(a);
    else judge_kernel<<<1, 1, 0, q>>>(a), draft_round_kernel<<<1, 1, 0, q>>>(a);
  }));
  for (int size = 0; size < Sizes; ++size) {
    a.size = size;
    OK(record(queue[0], &c->piece[size][0], [&](cudaStream_t q) { take_chunk_kernel<<<1, 1, 0, q>>>(a); }));
    OK(record(queue[0], &c->piece[size][1], [&](cudaStream_t q) { work_chunk_kernel<<<1, 1, 0, q>>>(a); }));
    if (s < 2) OK(record(queue[1], &c->piece[size][2], [&](cudaStream_t q) { copy_chunk_kernel<<<1, 1, 0, q>>>(a); }));
    else OK(record(queue[0], &c->piece[size][2], [&](cudaStream_t q) { choose_kernel<<<1, 1, 0, q>>>(a); }));
  }
  for (int i = 0; i < Queues; ++i) c->queue[i] = queue[i];
  return 0;
}

// A new beginning, `pains[i]` for card i. No queue may be at work.
extern "C" int play_clear(PlayCard* cards, int n, PlayPost* p, const Pains* pains) {
  wipe(*p);
  for (int i = 0; i < n; ++i) {
    OK(cudaSetDevice(cards[i].device));
    const auto queue = static_cast<cudaStream_t>(cards[i].queue[0]);
    clear_kernel<<<1, 1, 0, queue>>>(cards[i].all, pains[i]);
    OK(cudaGetLastError());
    OK(cudaStreamSynchronize(queue));
  }
  return 0;
}

// Every graph once, one behind the other, all flags raised before anybody waits for them: a kernel's first launch lets the card run dry, and a queue that waits would never do so.
extern "C" int play_warm(PlayCard* cards, int n, PlayPost* p) {
  Round r{};
  r.after = EndsHere;
  put(&p->post.start[1], (r.step = 1, r));
  for (int stage = 0; stage < Stages; ++stage)
    for (int i = 0; i < n; ++i)
      if (cards[i].stage == stage) {
        OK(cudaSetDevice(cards[i].device));
        OK(once(cards[i].round, cards[i].queue[0]));
      }
  for (int size = 0; size < Sizes; ++size) {
    Chunk& c = p->post.chunk[(size + 1) % ChunkRing];
    c.how = {}, c.token[0] = 1;
    put(&c.head, (r.step = size + 1, r.live = 1, r.chain = size, r));
    for (int stage = 0; stage < Stages; ++stage)
      for (int i = 0; i < n; ++i)
        if (cards[i].stage == stage) {
          OK(cudaSetDevice(cards[i].device));
          for (int k = 0; k < 3; ++k) OK(once(cards[i].piece[size][k], cards[i].queue[stage < 2 && k == 2]));
        }
  }
  for (int i = 0; i < Stages * Cards; ++i)
    if (p->post.status[i]) return fprintf(stderr, "cards: card %d says %08x after the first launches\n", i, p->post.status[i]), 999;
  if (p->post.first[Sizes % ChunkRing].step != Sizes || p->post.verdict[1].step != 1) return fprintf(stderr, "cards: no answers to the first launches\n"), 999;
  return 0;
}

extern "C" int play_drain(PlayCard* cards, int n) {
  for (int i = 0; i < n; ++i) {
    OK(cudaSetDevice(cards[i].device));
    for (void* q : cards[i].queue) OK(cudaStreamSynchronize(static_cast<cudaStream_t>(q)));
  }
  return 0;
}
extern "C" void play_calls(Calls* c) {
  c->bind = reinterpret_cast<void*>(cudaSetDevice), c->go = reinterpret_cast<void*>(cudaGraphLaunch), c->mark = reinterpret_cast<void*>(cuStreamWriteValue32);
}
extern "C" int play_bytes(int which) { return which == 0 ? sizeof(PlayCard) : which == 1 ? sizeof(PlayPost) : which == 2 ? sizeof(Pains) : sizeof(Now); }
