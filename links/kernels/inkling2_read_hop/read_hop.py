# SPDX-License-Identifier: Apache-2.0
"""read_hop.h through ctypes: one pair of cards. For the engine, the test and the timing."""
from __future__ import annotations

import ctypes as c
from pathlib import Path

import torch

PAGE = 4096


class Plan(c.Structure):
    _fields_ = [("from_", c.c_int32), ("to", c.c_int32), ("direct", c.c_int32), ("messages", c.c_int32), ("landing", c.c_void_p), ("landing_bytes", c.c_int64), ("ring", c.c_void_p),
                ("ring_bytes", c.c_int64), ("piece", c.c_int64), ("words", c.c_void_p), ("card_words", c.c_void_p)]


class Hop:
    """From one card to its partner. `landing` is the receiving card's landing set; ring_bytes 0 means the direct road."""

    def __init__(self, path: Path, source: torch.device, landing: torch.Tensor, messages: int, piece: int, ring_bytes: int) -> None:
        self.so = c.CDLL(str(path))
        for name, more in (("open", [c.c_void_p]), ("send", [c.c_void_p, c.c_int64, c.c_int64, c.c_void_p]), ("left", [c.c_void_p]), ("landed", [c.c_int64, c.c_void_p]),
                           ("emptied", [c.c_int64, c.c_void_p]), ("abort", []), ("close", [])):
            getattr(self.so, f"inkling2_read_hop_{name}").argtypes = [c.c_void_p, *more]
        self.words = torch.zeros(PAGE, dtype=torch.uint8).pin_memory()
        self.card_words = torch.zeros(PAGE, dtype=torch.uint8, device=landing.device)
        torch.cuda.synchronize(landing.device)
        self.ring = torch.empty(ring_bytes, dtype=torch.uint8).pin_memory() if ring_bytes else None
        self.landing = landing
        plan = Plan(source.index, landing.device.index, ring_bytes == 0, messages, landing.data_ptr(), landing.numel() * landing.dtype.itemsize, None if self.ring is None else self.ring.data_ptr(),
                    ring_bytes, piece, self.words.data_ptr(), self.card_words.data_ptr())
        self.handle = c.c_void_p()
        self._call("open", c.byref(self.handle), first=c.byref(plan))

    def _call(self, name: str, *args: object, first: object = None) -> None:
        rc = getattr(self.so, f"inkling2_read_hop_{name}")(self.handle if first is None else first, *args)
        if rc:
            raise RuntimeError(f"inkling2_read_hop_{name} returned CUDA error {rc}")

    def send(self, source: torch.Tensor, place: int, behind: torch.cuda.Stream) -> None:
        if source.numel() and not source.is_contiguous():
            raise ValueError("a message is one piece of card memory")
        self._call("send", source.data_ptr() if source.numel() else None, place, source.numel() * source.dtype.itemsize, behind.cuda_stream)

    def left(self, stream: torch.cuda.Stream) -> None:
        self._call("left", stream.cuda_stream)

    def landed(self, chunk: int, stream: torch.cuda.Stream) -> None:
        self._call("landed", chunk, stream.cuda_stream)

    def emptied(self, chunk: int, behind: torch.cuda.Stream) -> None:
        self._call("emptied", chunk, behind.cuda_stream)

    def abort(self) -> None:
        self._call("abort")

    def close(self) -> None:
        self._call("close")
