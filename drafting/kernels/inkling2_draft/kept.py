# SPDX-License-Identifier: Apache-2.0
"""The folded vocabulary of the drafter's recurrent step in the form in which it stays in a card's compute units (steps.cu)."""
from __future__ import annotations

import torch
from torch import Tensor


def kept_rows(fold: Tensor) -> tuple[Tensor, Tensor]:
    """A card's `fold`, FP16 [50256][256], as steps.cu keeps it in the card's units (InkDraftSteps.fold), and what a whole number of each token's row is worth."""
    parts, warps, batches, lanes, pieces = 66, 8, 3, 32, 16
    worth = fold.float().abs().amax(1).clamp(min=1e-20) / 127
    whole = torch.full((parts * warps * batches * lanes, fold.shape[1]), 128, dtype=torch.uint8, device=fold.device)
    whole[: len(fold)] = (fold.float() / worth[:, None]).round().add(128).to(torch.uint8)
    whole = whole.view(-1, 4)[:, [0, 2, 1, 3]]  # two halves of a word hold neighbours: opened by one instruction, or two
    return whole.reshape(parts, warps, batches, lanes, pieces, 16).transpose(3, 4).contiguous(), worth
