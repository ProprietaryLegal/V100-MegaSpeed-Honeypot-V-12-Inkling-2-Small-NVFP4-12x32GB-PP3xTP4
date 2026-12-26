# SPDX-License-Identifier: Apache-2.0
"""What a settle is checked with: a window of 16 rows and a run of layers. settle_golden.py makes them from the maker's own rows; a file carries them to a machine that has neither those nor the packs."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch

from settle import Step, steps


@dataclass
class Settled:
    """One settle of the window: what goes in and what the maker's code has after it."""

    taps: torch.Tensor     # FP32 [4][4608]
    query: torch.Tensor    # FP32 [asks][4608]
    norm: torch.Tensor     # FP32 [asks][4608]
    parts: torch.Tensor    # FP16 [4 cards][16][4608]
    before: torch.Tensor   # FP16 [3][4608], the rows before the window
    partial: torch.Tensor  # FP32 [16][4608], the raw partial after it
    x: torch.Tensor        # FP32 [asks][16][4608], the next inputs
    noise: torch.Tensor    # [1 + asks]: the relative error of the maker's own BF16 run (this layer alone), mean over the rows, for partial and x


@dataclass
class Case:
    name: str
    pos: int
    first: int
    last: int
    partial: torch.Tensor  # FP32 [16][4608], as it enters layer `first`
    blocks: torch.Tensor   # FP16 [completed][16][4608], as the first settle sees them
    settled: list[Settled]

    @property
    def steps(self) -> list[Step]:
        return steps(self.first, self.last)


def save(cases: list[Case], path: Path) -> None:
    torch.save([{**vars(k), "settled": [vars(s) for s in k.settled]} for k in cases], path)


def saved(path: Path) -> list[Case]:
    return [Case(**{**k, "settled": [Settled(**s) for s in k["settled"]]}) for k in torch.load(path, weights_only=True)]
