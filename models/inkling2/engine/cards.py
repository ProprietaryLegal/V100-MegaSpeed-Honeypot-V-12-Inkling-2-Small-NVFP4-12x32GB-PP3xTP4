# SPDX-License-Identifier: Apache-2.0
"""A card and its memory. Every buffer's place is planned first and taken in one allocation, so nothing of ours grows while the engine runs."""
from __future__ import annotations

import ctypes
import math
from dataclasses import dataclass, field

import torch

ALIGN = 512
ALREADY = 704  # cudaErrorPeerAccessAlreadyEnabled


@dataclass(frozen=True)
class Place:
    at: int
    shape: tuple[int, ...]
    dtype: torch.dtype


@dataclass
class Plan:
    """Names, shapes and types in the order they lie. `bytes` says whether it fits before anything is taken."""

    places: dict[str, Place] = field(default_factory=dict)
    bytes: int = 0

    def add(self, name: str, shape: tuple[int, ...], dtype: torch.dtype) -> None:
        if name in self.places:
            raise ValueError(f"{name} is planned twice")
        self.places[name] = Place(self.bytes, shape, dtype)
        size = math.prod(shape) * dtype.itemsize
        self.bytes += (size + ALIGN - 1) // ALIGN * ALIGN


class Memory:
    """One allocation on one device, cut up as the plan says. Filled with 0x7f at first: NaN as FP16, 3.4e38 as FP32, so that a use of unset memory shows."""

    def __init__(self, plan: Plan, device: torch.device) -> None:
        free = torch.cuda.mem_get_info(device)[0]
        if plan.bytes > free:
            raise MemoryError(f"{device}: the plan needs {plan.bytes / 2**30:.2f} GiB, {free / 2**30:.2f} GiB are free")
        self.device, self.plan = device, plan
        self.base = torch.full((plan.bytes,), 0x7F, dtype=torch.uint8, device=device)
        self._views = {name: self._cut(p) for name, p in plan.places.items()}

    def _cut(self, p: Place) -> torch.Tensor:
        return self.base[p.at : p.at + math.prod(p.shape) * p.dtype.itemsize].view(p.dtype).view(p.shape)

    def __getitem__(self, name: str) -> torch.Tensor:
        return self._views[name]


@dataclass(frozen=True)
class Card:
    """Card `r` of a stage's board. Several of them may be the same device (all twelve on one card, for a test)."""

    stage: int
    r: int
    device: torch.device

    def __str__(self) -> str:
        return f"stage {self.stage} card {self.r} ({self.device})"


def reach(devices: tuple[torch.device, ...]) -> None:
    """Every card of a board may write into the others' memory: kernels do that by themselves. (From round/board.py, stage integration.)"""
    cuda = ctypes.CDLL("libcudart.so.12")
    for a in dict.fromkeys(devices):
        with torch.cuda.device(a):
            for b in dict.fromkeys(devices):
                if a != b and (code := cuda.cudaDeviceEnablePeerAccess(b.index, 0)) not in (0, ALREADY):
                    raise RuntimeError(f"{a} does not reach {b}: CUDA error {code}")
    cuda.cudaGetLastError()  # the runtime keeps ALREADY for whoever asks next, and torch would raise it at its next call (2026-12-26, the second stage of a process)
