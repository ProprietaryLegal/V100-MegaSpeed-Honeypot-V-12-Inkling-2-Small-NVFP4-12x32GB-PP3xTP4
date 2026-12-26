# SPDX-License-Identifier: Apache-2.0
"""The conversations' memory on a card (DESIGN.md 3.2). Everything is addressed by position, so a rejected draft needs no repair."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import torch

from models.inkling2 import shape as s
from models.inkling2.engine import kv8
from models.inkling2.engine.cards import Memory, Plan


def in_eight(kv: torch.Tensor) -> bool:
    """Keys and values lie as kv8.py says, not in FP16."""
    return kv.dtype == torch.uint8


def places(kv: torch.Tensor) -> int:
    return kv.shape[-2] * (kv8.PLACES if in_eight(kv) else 1)


def read(kv: torch.Tensor, at: torch.Tensor) -> torch.Tensor:
    """FP16 [K, V][2 heads][n][128] of the places `at` [n] of one conversation's keys and values, in whichever form they lie."""
    return kv8.decode(kv8.take(kv, at)) if in_eight(kv) else kv[:, :, at]


def write(kv: torch.Tensor, at: torch.Tensor, numbers: torch.Tensor) -> None:
    """numbers: [K, V][2 heads][n][128]."""
    if in_eight(kv):
        kv8.put(kv, at, kv8.encode(numbers))
    else:
        kv[:, :, at] = numbers.half()


def spoil(kv: torch.Tensor) -> None:
    """Every number becomes one that is none, for a test: whoever reads a place that nobody has written shows it."""
    kv.view(torch.uint8).fill_(0x7F)


@dataclass(frozen=True)
class LayerSlot:
    """One conversation's memory of one layer."""

    kv: torch.Tensor  # [K, V][2 heads] and then FP16 [1088 or CAP][128], or of a global layer in 8 bits (kv8.py) bytes [CAP / 8][1152]
    kv_history: torch.Tensor  # FP16 [32][K's 256 inputs, V's 256], before the convolution
    sum_history: torch.Tensor  # FP16 [attention, experts][32][4608], the four-card sum before the convolution

    def clear(self) -> None:
        self.kv_history.zero_()
        self.sum_history.zero_()

    @property
    def places(self) -> int:
        return places(self.kv)

    def read(self, at: torch.Tensor) -> torch.Tensor:
        """FP16 [K, V][2 heads][n][128] of the places `at` [n]."""
        return read(self.kv, at)

    def write(self, at: torch.Tensor, kv: torch.Tensor, there: torch.Tensor) -> None:
        """kv: FP32 [K, V][2 heads][n][128]. there [n]: the other rows leave their places alone."""
        there = there[:, None]
        if in_eight(self.kv):
            kv8.put(self.kv, at, torch.where(there, kv8.encode(kv), kv8.take(self.kv, at)))
        else:
            self.kv[:, :, at] = torch.where(there, kv.half(), self.kv[:, :, at])


@dataclass(frozen=True)
class LayerSlots:
    """The same of all conversations: the first index is the slot, so a kernel that has slot 0's address adds the slot's number times one distance."""

    layer: int
    kv: torch.Tensor
    kv_history: torch.Tensor
    sum_history: torch.Tensor
    foreign: bool = False  # made by somebody else: numbers wherever there is memory, but a global layer's keys may have none under them yet, so nobody goes over them as a whole

    @property
    def eight(self) -> bool:
        return in_eight(self.kv)

    @property
    def places(self) -> int:
        return places(self.kv)

    def fits(self, library: str, eight: bool) -> None:
        """eight: so this library reads and writes the global layers' keys and values."""
        if s.is_global(self.layer) and self.eight != eight:
            raise ValueError(f"layer {self.layer}: keys and values lie in {8 if self.eight else 16} bits, {library} reads them in {8 if eight else 16}")

    def numbers(self) -> None:
        """Zeros wherever nobody has written a number yet: a kernel may read places that no row sees, and a new engine's memory is full of NaN."""
        (kv8.scales(self.kv).view(torch.float16) if self.eight else self.kv).nan_to_num_(nan=0.0)

    def one(self, slot: int, used: int | None = None) -> LayerSlot:
        """`used`: of a global layer's keys only so many places are looked at, a multiple of eight; those behind them cannot be seen yet."""
        kv = self.kv[slot]
        if used is not None and s.is_global(self.layer):
            kv = kv[:, :, : used // (kv8.PLACES if self.eight else 1)]
        return LayerSlot(kv, self.kv_history[slot], self.sum_history[slot])


class Conversations(Protocol):
    """The conversations' memory where the engine does not make it itself (house/kept.py)."""

    def slots(self, stage: int, r: int, layer: int) -> LayerSlots: ...


def plan_slots(plan: Plan, layers: range, slots: int, cap: int, eight: bool = False) -> None:
    """`cap`: the longest conversation, the same for all slots. eight: the global layers' keys and values in 8 bits."""
    if cap % s.CHUNKS[0]:
        raise ValueError(f"{cap} places are no multiple of {s.CHUNKS[0]}")
    for layer in layers:
        if eight and s.is_global(layer):
            plan.add(f"L{layer}.kv", (slots, 2, s.KEY_HEADS_CARD, cap // kv8.PLACES, kv8.SLAB), torch.uint8)
        else:
            plan.add(f"L{layer}.kv", (slots, 2, s.KEY_HEADS_CARD, cap if s.is_global(layer) else s.RING, s.HEAD), torch.float16)
        plan.add(f"L{layer}.kv_history", (slots, s.HISTORY, 2 * s.KV), torch.float16)
        plan.add(f"L{layer}.sum_history", (slots, 2, s.HISTORY, s.HIDDEN), torch.float16)


def layer_slots(memory: Memory, layer: int) -> LayerSlots:
    return LayerSlots(layer, *(memory[f"L{layer}.{name}"] for name in ("kv", "kv_history", "sum_history")))
