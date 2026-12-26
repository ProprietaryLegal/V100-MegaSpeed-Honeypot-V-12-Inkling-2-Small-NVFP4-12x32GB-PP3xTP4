# SPDX-License-Identifier: Apache-2.0
"""The library through ctypes: read_move.h's struct. For tests and timing, and as the example of how the engine calls it."""
from __future__ import annotations

import ctypes as c
from pathlib import Path

import torch

PARTS, LANDING, TOKENS = 0, 1, 2
FOUR = c.c_void_p * 4


class Args(c.Structure):
    _fields_ = [
        ("head", c.c_void_p),
        *((name, c.c_int32) for name in ("rows", "self", "number", "from_", "set", "done", "queries", "next")),
        ("place", c.c_int32 * 3), ("next_place", c.c_int32 * 2),
        *((name, c.c_int32) for name in ("everywhere", "alone", "grid", "tap_first")), ("tap", c.c_float),
        ("part", FOUR), ("edge", FOUR),
        *((name, c.c_void_p) for name in ("weights", "partial", "blocks", "block", "ahead", "feature", "feature_sum")),
        ("history", FOUR), ("x", FOUR),
        ("hold", c.c_void_p), ("flags", FOUR), ("late", c.c_void_p), ("limit", c.c_int64),
        *((name, c.c_void_p) for name in ("landed_partial", "landed_blocks", "landed_sum", "token")), ("table", FOUR), ("history_bytes", c.c_int64),
    ]


class Library:
    def __init__(self, path: Path) -> None:
        self.so = c.CDLL(str(path))
        for name in ("flags", "ahead", "weights"):
            getattr(self.so, f"inkling2_read_move_{name}_bytes").restype = c.c_int64
        self.so.inkling2_read_move_prepare.argtypes = [c.c_void_p, c.c_void_p, c.c_void_p, c.c_int, c.c_void_p * 2, c.c_int, c.c_void_p, c.c_void_p]
        self.so.inkling2_read_move.argtypes = [c.c_void_p, c.c_void_p]
        self.flags_bytes = int(self.so.inkling2_read_move_flags_bytes())

    def load(self, device: torch.device) -> None:
        """Every form of the kernel into the card's memory, before the first launch."""
        with torch.cuda.device(device):
            if rc := self.so.inkling2_read_move_load():
                raise RuntimeError(f"inkling2_read_move_load returned CUDA error {rc}")

    def ahead_bytes(self, rows: int) -> int:
        return int(self.so.inkling2_read_move_ahead_bytes(rows))

    def prepare(self, taps: torch.Tensor | None, queries: torch.Tensor | None, norms: torch.Tensor | None, later: list[torch.Tensor], stream: torch.cuda.Stream) -> torch.Tensor:
        """taps [4, H], queries and norms [n, H], later queries [H] each, all FP32 on the card. The constants of a launch in the kernel's order."""
        n = 0 if norms is None else norms.shape[0]
        out = torch.empty(int(self.so.inkling2_read_move_weights_bytes(n, len(later))), dtype=torch.uint8, device=stream.device)
        rc = self.so.inkling2_read_move_prepare(*(None if t is None else t.data_ptr() for t in (taps, queries, norms)), n, (c.c_void_p * 2)(*(t.data_ptr() for t in later)), len(later),
                                                out.data_ptr(), stream.cuda_stream)
        if rc:
            raise RuntimeError(f"inkling2_read_move_prepare returned CUDA error {rc}")
        return out

    def launch(self, args: Args, stream: torch.cuda.Stream) -> int:
        return int(self.so.inkling2_read_move(c.byref(args), stream.cuda_stream))
