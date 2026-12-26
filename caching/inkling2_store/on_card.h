// SPDX-License-Identifier: Apache-2.0
// A launch, written so that a card can be played by the processor too: play/nocard/cuda_runtime.h gives the word another meaning.
#pragma once
#include <cuda_runtime.h>

#ifndef ON_CARD
#define ON_CARD(kernel, blocks, threads, queue) kernel<<<blocks, threads, 0, queue>>>
#endif
