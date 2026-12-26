// SPDX-License-Identifier: Apache-2.0
// Launches of a recorded graph that are made only when a word of card memory is not 0 at the moment the graph comes to them (CUDA's conditional nodes).
//
//     inkling2_branch(word, &body, queue)     while `queue` is being recorded: a launch that looks at the word, and behind it a body that is still empty
//     inkling2_branch_begin(body, aside)      from here on everything launched in the queue `aside`, another one of the same card, is recorded into the body
//     inkling2_branch_end(aside)              the body is closed; what is recorded in `queue` next runs behind it, or behind the look at the word
//     inkling2_branch_load(queue)             the looking launch once, outside any graph, so that its program is on the card before anything there stands and waits
//
// The word is looked at in every run anew, and a run that says nothing counts as "no", whatever the run before has said. NVIDIA allows kernels, copies, fills and further branches in a
// body, and no event: a clock's mark stands outside. Every function returns the CUDA error code (0: fine). BREAK: builds spoiled on purpose, for the tests.
#include <cuda_runtime.h>
#include <stdint.h>

#ifndef BREAK
#define BREAK 0
#endif

namespace {
// The value belongs to the graph and is set to 0 before each run (cudaGraphCondAssignDefault); this launch says it anew every time, yes and no alike.
__global__ void look(const volatile int32_t* word, cudaGraphConditionalHandle handle) {
  if (!word) return;
  const unsigned yes = *word != 0;
  if (BREAK == 1) return;          // never says anything
  if (BREAK == 2 && !yes) return;  // says only yes, and the value is not set back between runs
  cudaGraphSetConditional(handle, BREAK == 3 ? !yes : yes);
}
}  // namespace

#define TRY(call) \
  if (const cudaError_t e = (call)) return e

extern "C" int inkling2_branch_load(cudaStream_t queue) {
  look<<<1, 1, 0, queue>>>(nullptr, 0);
  return cudaGetLastError();
}

extern "C" int inkling2_branch(const int32_t* word, cudaGraph_t* body, cudaStream_t queue) {
  if (!word || reinterpret_cast<uintptr_t>(word) % 4 || !body) return cudaErrorInvalidValue;
  cudaStreamCaptureStatus status;
  cudaGraph_t graph;
  TRY(cudaStreamGetCaptureInfo(queue, &status, nullptr, &graph));
  if (status != cudaStreamCaptureStatusActive) return cudaErrorStreamCaptureUnmatched;
  cudaGraphConditionalHandle handle;
  TRY(cudaGraphConditionalHandleCreate(&handle, graph, 0, BREAK == 2 ? 0 : cudaGraphCondAssignDefault));
  look<<<1, 1, 0, queue>>>(word, handle);
  TRY(cudaGetLastError());

  const cudaGraphNode_t* before;
  size_t count;
  TRY(cudaStreamGetCaptureInfo(queue, &status, nullptr, &graph, &before, &count));
  cudaGraphNodeParams p = {};
  p.type = cudaGraphNodeTypeConditional;
  p.conditional.handle = handle;
  p.conditional.type = cudaGraphCondTypeIf;
  p.conditional.size = 1;
  cudaGraphNode_t node;
  TRY(cudaGraphAddNode(&node, graph, before, count, &p));
  *body = p.conditional.phGraph_out[0];
  return cudaStreamUpdateCaptureDependencies(queue, &node, 1, cudaStreamSetCaptureDependencies);
}

extern "C" int inkling2_branch_begin(cudaGraph_t body, cudaStream_t aside) {
  return cudaStreamBeginCaptureToGraph(aside, body, nullptr, nullptr, 0, cudaStreamCaptureModeThreadLocal);
}

extern "C" int inkling2_branch_end(cudaStream_t aside) {
  cudaGraph_t body;
  return cudaStreamEndCapture(aside, &body);
}
