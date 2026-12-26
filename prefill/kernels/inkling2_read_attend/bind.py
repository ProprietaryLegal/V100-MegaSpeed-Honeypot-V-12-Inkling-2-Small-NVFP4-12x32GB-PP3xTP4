# SPDX-License-Identifier: Apache-2.0
"""The C functions of read_attend.h for Python: the struct, the sizes, the calls. No torch: addresses and a stream handle are plain numbers."""
from __future__ import annotations

import ctypes
from pathlib import Path

OLD_ROWS, PAST_ROWS, BIAS_ROWS = 1056, 32, 1280


class ReadAttend(ctypes.Structure):
    _fields_ = [(n, ctypes.c_void_p) for n in ("head", "y", "k_taps", "v_taps", "q_scale", "r_scale", "bias", "slot", "history", "work", "parts", "out")] + [
        (n, ctypes.c_int32) for n in ("rows", "cap", "blocks")
    ] + [(n, ctypes.c_int64) for n in ("slot_bytes", "history_bytes")]


class ReadMultiply(ctypes.Structure):
    _fields_ = [("head", ctypes.c_void_p), ("matrix", ctypes.c_void_p), ("x", ctypes.c_void_p * 3), ("y", ctypes.c_void_p * 4), ("k", ctypes.c_int32), ("group", ctypes.c_int32 * 3)] + [
        ("column", ctypes.c_int32 * 3), ("rows", ctypes.c_int32), ("ld", ctypes.c_int32), ("last", ctypes.c_int32)
    ]


class ReadContext(ctypes.Structure):
    _fields_ = [(n, ctypes.c_void_p) for n in ("head", "y", "k_norm", "slot")] + [(n, ctypes.c_int32) for n in ("rows", "cap")] + [("slot_bytes", ctypes.c_int64)]


class Library:
    STEPS = ("kv", "attend", "finish")

    def __init__(self, path: Path) -> None:
        self.lib = ctypes.CDLL(str(path.resolve()))
        for name in ("work", "parts"):
            size = getattr(self.lib, f"inkling2_read_{name}_bytes")
            size.argtypes, size.restype = [ctypes.c_int], ctypes.c_int64
        self.lib.inkling2_read_bias.argtypes = [ctypes.c_void_p] * 3
        self.eight = self.lib.inkling2_read_kv_bits() == 8  # the global layers' keys and values
        for step in self.STEPS:
            getattr(self.lib, f"inkling2_read_{step}").argtypes = [ctypes.POINTER(ReadAttend), ctypes.c_void_p]
        self.lib.inkling2_read_multiply.argtypes = [ctypes.POINTER(ReadMultiply), ctypes.c_void_p]
        self.lib.inkling2_read_context.argtypes = [ctypes.POINTER(ReadContext), ctypes.c_void_p]

    def multiply(self, args: ReadMultiply, stream: int) -> None:
        self._sound("multiply", self.lib.inkling2_read_multiply(ctypes.byref(args), stream))

    def context(self, args: ReadContext, stream: int) -> None:
        self._sound("context", self.lib.inkling2_read_context(ctypes.byref(args), stream))

    def work_bytes(self, rows: int) -> int:
        return self.lib.inkling2_read_work_bytes(rows)

    def parts_bytes(self, blocks: int) -> int:
        return self.lib.inkling2_read_parts_bytes(blocks)

    def bias(self, proj: int, out: int, stream: int) -> None:
        self._sound("bias", self.lib.inkling2_read_bias(proj, out, stream))

    def launch(self, step: str, args: ReadAttend, stream: int) -> None:
        self._sound(step, getattr(self.lib, f"inkling2_read_{step}")(ctypes.byref(args), stream))

    @staticmethod
    def _sound(what: str, error: int) -> None:
        if error:
            raise RuntimeError(f"inkling2_read_{what}: CUDA error {error}")
