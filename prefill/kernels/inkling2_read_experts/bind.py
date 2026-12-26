# SPDX-License-Identifier: Apache-2.0
"""The C functions of read_experts.h for Python: the structs and the calls. No torch: addresses and a stream handle are plain numbers."""
from __future__ import annotations

import ctypes
from pathlib import Path


class ReadRoute(ctypes.Structure):
    _fields_ = [(n, ctypes.c_void_p) for n in ("x", "router", "bias", "live", "pick", "weight", "work")] + [("rows", ctypes.c_int32)]


class ReadExperts(ctypes.Structure):
    _fields_ = [(n, ctypes.c_void_p) for n in ("experts", "up_gs", "down_gs", "x", "pick", "weight", "live")] + [
        ("out", ctypes.c_void_p * 4), ("work", ctypes.c_void_p), ("rows", ctypes.c_int32), ("late", ctypes.c_void_p), ("limit", ctypes.c_int64)]


class Library:
    def __init__(self, path: Path) -> None:
        self.lib = ctypes.CDLL(str(path))
        self.lib.inkling2_read_experts_bytes.argtypes, self.lib.inkling2_read_experts_bytes.restype = [ctypes.c_int32], ctypes.c_int64
        self.lib.inkling2_read_route_bytes.argtypes, self.lib.inkling2_read_route_bytes.restype = [], ctypes.c_int64
        self.lib.inkling2_read_route.argtypes = [ctypes.POINTER(ReadRoute), ctypes.c_void_p]
        self.lib.inkling2_read_experts.argtypes = [ctypes.POINTER(ReadExperts), ctypes.c_void_p]
        self.lib.inkling2_read_experts_piece.argtypes = [ctypes.POINTER(ReadExperts), ctypes.c_int, ctypes.c_void_p]

    def work_bytes(self, rows: int) -> int:
        return self.lib.inkling2_read_experts_bytes(rows)

    def route_bytes(self) -> int:
        return self.lib.inkling2_read_route_bytes()

    def route(self, args: ReadRoute, stream: int) -> int:
        """The CUDA error, 0 if there is none."""
        return self.lib.inkling2_read_route(ctypes.byref(args), stream)

    def experts(self, args: ReadExperts, stream: int) -> int:
        return self.lib.inkling2_read_experts(ctypes.byref(args), stream)

    def piece(self, args: ReadExperts, which: int, stream: int) -> int:
        """One of the two launches that `experts` makes, for measurements."""
        return self.lib.inkling2_read_experts_piece(ctypes.byref(args), which, stream)
