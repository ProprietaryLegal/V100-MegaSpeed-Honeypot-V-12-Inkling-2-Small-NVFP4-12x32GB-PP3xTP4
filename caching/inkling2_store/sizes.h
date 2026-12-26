// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>

#ifndef BREAK  // 1 and up: builds spoiled on purpose, which the tests under play/ must catch. Each file says which are its own
#define BREAK 0
#endif

namespace ink::store {
using Token = int32_t;
constexpr int MostStages = 4;
constexpr int32_t PageTokens = 1024;  // of a page of host memory
}  // namespace ink::store
