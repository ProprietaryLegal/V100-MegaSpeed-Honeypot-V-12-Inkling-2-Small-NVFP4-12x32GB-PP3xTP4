# SPDX-License-Identifier: Apache-2.0
"""The library through ctypes: the structs of inkling2_hop.h, field by field. For tests, timing, and as the example of how the engine calls it."""
from __future__ import annotations

import ctypes as c
from pathlib import Path

import torch

HIDDEN, ROWS, CARDS, HISTORY, LAGS, BLOCKS, PLACES, STARTS = 4608, 8, 4, 32, 3, 8, 8, 64
TOO_LATE, NO_SUCH_TOKEN, NO_ROUND, NO_WORD, NO_QUARTER = 0x57A20001, 0x57A20002, 0x57A20003, 0x57A20004, 0x57A20010  # status words


class Round(c.Structure):
    """ink::Round of inkling2_abi.h."""

    _fields_ = [("step", c.c_uint32), ("slot", c.c_int32), ("pos", c.c_int32), ("live", c.c_int32), ("token", c.c_int32 * ROWS),
                ("chain", c.c_int32), ("first", c.c_int32), ("after", c.c_int32), ("pad", c.c_int32)]


class First(c.Structure):
    _fields_ = [("history", c.c_void_p), ("slot_bytes", c.c_int64), ("before", c.c_void_p)]


class Start(c.Structure):
    _fields_ = [("ring", c.c_void_p), ("counts", c.c_void_p), ("round", c.c_void_p), ("table", c.c_void_p * CARDS), ("norm", c.c_void_p), ("settle", c.c_void_p),
                ("blocks", c.c_void_p), ("x", c.c_void_p), ("scores", c.c_void_p), ("first", First), ("status", c.c_void_p), ("limit", c.c_int64)]


class State(c.Structure):
    _fields_ = [("round", c.c_void_p), ("x", c.c_void_p), ("partial", c.c_void_p), ("blocks", c.c_void_p), ("features", c.c_void_p), ("scores", c.c_void_p),
                ("asks", c.c_int32), ("done", c.c_int32), ("taps", c.c_int32)]


class Send(c.Structure):
    _fields_ = [("state", State), ("card", c.c_int32), ("given_done", c.c_int32), ("given_taps", c.c_int32), ("count", c.c_void_p), ("places", c.c_void_p)]


class Take(c.Structure):
    _fields_ = [("state", State), ("card", c.c_int32), ("places", c.c_void_p), ("older", c.c_void_p), ("older_asks", c.c_int32), ("older_done", c.c_int32), ("older_taps", c.c_int32),
                ("relay", c.c_void_p * CARDS), ("counts", c.c_void_p), ("now", c.c_void_p),
                ("now_stride", c.c_int32), ("alive", c.c_void_p), ("slots", c.c_int32), ("first", First), ("status", c.c_void_p), ("limit", c.c_int64)]


class Library:
    def __init__(self, path: Path) -> None:
        self.so = c.CDLL(str(path))
        for name in ("counts", "places", "relay"):
            getattr(self.so, f"inkling2_hop_{name}_bytes").restype = c.c_int64
        for name in ("start", "send", "take"):
            getattr(self.so, f"inkling2_{name}").argtypes = [c.c_void_p, c.c_void_p]

    def bytes(self, name: str) -> int:
        """Of `counts`, `places` or `relay`."""
        return int(getattr(self.so, f"inkling2_hop_{name}_bytes")())

    def call(self, name: str, args: c.Structure, stream: torch.cuda.Stream) -> None:
        rc = getattr(self.so, f"inkling2_{name}")(c.byref(args), c.c_void_p(stream.cuda_stream))
        if rc:
            raise RuntimeError(f"inkling2_{name} returned CUDA error {rc}")
