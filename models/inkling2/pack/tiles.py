# SPDX-License-Identifier: Apache-2.0
"""4-bit matrices in the order the expert kernels read them.

The permutation of qpn_prepack(codes, scales, 16, QpnFragmentOrder.M8N8K4) in shell/vllm/model_executor/layers/fused_moe/experts/
skinny_sm70_moe.py (Apache-2.0, there from dnv2003/v100-skinny, MIT), for many experts at once: the 16 codes of one row and group are one
64-bit word, so a tile is a transposition of words and the order inside a word a few shifts. tests/test_pack.py holds the two together.
"""
from __future__ import annotations

import torch

# The row of a 32-row tile whose codes lane l of a warp holds (mma.m8n8k4, matrix B).
ROW_OF_LANE = [((lane >> 2) & 3) * 8 + (lane & 3) + 4 * (lane >> 4) for lane in range(32)]


def _close(x: torch.Tensor) -> torch.Tensor:
    """Each 32-bit half: the low nibbles of its four bytes, side by side in the low 16 bits."""
    x = (x | (x >> 4)) & 0x00FF00FF00FF00FF
    return (x | (x >> 8)) & 0x0000FFFF0000FFFF


def fragment(words: torch.Tensor) -> torch.Tensor:
    """int64 words of 16 codes k = 0..15 (low nibble first) to the order 0 2 4 6 1 3 5 7, 8 10 12 14 9 11 13 15."""
    low = 0x0F0F0F0F0F0F0F0F
    return _close(words & low) | (_close((words >> 4) & low) << 16)


def tiles(x: torch.Tensor) -> torch.Tensor:
    """[experts, rows, groups] of words or scale bytes to [experts, rows / 32, groups, 32 lanes]."""
    e, rows, groups = x.shape
    lanes = torch.tensor(ROW_OF_LANE, device=x.device)
    return x.reshape(e, rows // 32, 32, groups).index_select(2, lanes).transpose(2, 3)
