// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <type_traits>

#include "read_experts.h"
#include "work.h"

namespace ink::read {
int launch_group(const ReadExperts& a, const Work& w, cudaStream_t stream);
}  // namespace ink::read
