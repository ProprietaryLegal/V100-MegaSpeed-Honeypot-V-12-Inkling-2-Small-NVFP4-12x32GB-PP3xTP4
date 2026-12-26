# SPDX-License-Identifier: Apache-2.0
"""The library through ctypes, and the order in which a board calls it. For tests, timing, and as the example of how the engine does it."""
from __future__ import annotations

import ctypes as c
from dataclasses import dataclass
from pathlib import Path

import torch

HIDDEN, ROWS, CARDS, HISTORY, LAGS, BLOCKS, LAYERS, BLOCK_LAYERS = 4608, 8, 4, 32, 3, 8, 48, 6
AFTER_ATTENTION, AFTER_EXPERTS = 0, 1  # the epochs of the mailbox
FEATURE_LAYERS = (5, 11, 17, 23, 29, 35, 41)
EMPTY = 0x7F7F


class Round(c.Structure):
    """ink::Round of inkling2_abi.h."""

    _fields_ = [("step", c.c_uint32), ("slot", c.c_int32), ("pos", c.c_int32), ("live", c.c_int32), ("token", c.c_int32 * ROWS),
                ("chain", c.c_int32), ("first", c.c_int32), ("after", c.c_int32), ("pad", c.c_int32)]


class Prepare(c.Structure):
    _fields_ = [("taps", c.c_void_p), ("query", c.c_void_p), ("norm", c.c_void_p), ("asks", c.c_int32), ("table", c.c_void_p)]


class Settle(c.Structure):
    """InkSettle of inkling2_settle.h, field by field."""

    _fields_ = [("round", c.c_void_p), ("mail", c.c_void_p), ("part", c.c_void_p), ("card", c.c_int32), ("asks", c.c_int32), ("table", c.c_void_p),
                ("before", c.c_void_p), ("history", c.c_void_p), ("slot_bytes", c.c_int64), ("partial", c.c_void_p), ("set", c.c_int32), ("done", c.c_int32),
                ("keep", c.c_int32), ("blocks", c.c_void_p), ("tap", c.c_void_p), ("scores", c.c_void_p), ("x", c.c_void_p), ("next_asks", c.c_int32),
                ("next_table", c.c_void_p), ("next_scores", c.c_void_p), ("next_history", c.c_void_p), ("next_before", c.c_void_p), ("meet", c.c_void_p),
                ("status", c.c_void_p), ("limit", c.c_int64)]


class Library:
    def __init__(self, path: Path) -> None:
        self.so = c.CDLL(str(path))
        self.so.inkling2_settle_table_bytes.restype = c.c_int64
        self.so.inkling2_settle_meet_bytes.restype = c.c_int64
        for name in ("inkling2_settle_prepare", "inkling2_settle"):
            getattr(self.so, name).argtypes = [c.c_void_p, c.c_void_p]

    def call(self, name: str, args: c.Structure, stream: torch.cuda.Stream) -> None:
        rc = getattr(self.so, name)(c.byref(args), c.c_void_p(stream.cuda_stream))
        if rc:
            raise RuntimeError(f"{name} returned CUDA error {rc}")

    def table(self, taps: torch.Tensor, query: torch.Tensor, norm: torch.Tensor) -> torch.Tensor:
        """taps [4][4608], query and norm [asks][4608], FP32 on the card."""
        asks = query.shape[0]
        for t, shape in ((taps, (LAGS + 1, HIDDEN)), (query, (asks, HIDDEN)), (norm, (asks, HIDDEN))):
            if t.dtype != torch.float32 or t.shape != shape or not t.is_contiguous():
                raise ValueError(f"{t.dtype} {tuple(t.shape)}, wanted FP32 {shape}")
        out = torch.empty(int(self.so.inkling2_settle_table_bytes(asks)), dtype=torch.uint8, device=taps.device)
        self.call("inkling2_settle_prepare", Prepare(taps.data_ptr(), query.data_ptr(), norm.data_ptr(), asks, out.data_ptr()), torch.cuda.current_stream(taps.device))
        return out

    def meet(self, device: torch.device) -> torch.Tensor:
        return torch.full((int(self.so.inkling2_settle_meet_bytes()),), 0x7F, dtype=torch.uint8, device=device)


def blocks_done(layer: int) -> int:
    """How many completed blocks the mix before this layer's attention sees; its partial comes on top (DESIGN.md section 2)."""
    return (layer + BLOCK_LAYERS - 1) // BLOCK_LAYERS


@dataclass(frozen=True)
class Step:
    """One settle: what it ends and what it begins."""

    ends: int      # the layer whose half it ends
    epoch: int     # AFTER_ATTENTION or AFTER_EXPERTS
    asks: int
    set: bool
    done: int
    keep: bool
    feature: int | None  # which raw feature the partial is

    @property
    def begins(self) -> int:
        """The layer whose half it begins; 48: the output."""
        return self.ends + self.epoch


def steps(first: int, last: int) -> list[Step]:
    """The settles of a board that holds the layers first .. last - 1, in their order. The last one already makes the input of layer `last` (or of the head)."""
    out = []
    for layer in range(first, last):
        out.append(Step(layer, AFTER_ATTENTION, 1, layer % BLOCK_LAYERS == 0, blocks_done(layer + 1), False, None))
        n = layer + 1
        out.append(Step(layer, AFTER_EXPERTS, 3 if n < LAYERS and n % BLOCK_LAYERS == BLOCK_LAYERS - 1 else 1, False, blocks_done(n), n % BLOCK_LAYERS == 0 and n < LAYERS,
                        FEATURE_LAYERS.index(n) if n in FEATURE_LAYERS else None))
    return out
