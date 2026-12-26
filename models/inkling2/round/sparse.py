# SPDX-License-Identifier: Apache-2.0
"""Room for a layer's 384 experts on a card that cannot hold them: every expert has its address, memory lies only behind those that are wanted. All other addresses lead
to one and the same piece full of 0x7f, so a kernel that reads an expert nobody expected gets nonsense and no card error. For a card of 24 GB, or for several cards' layers on one.

The calls are those of the CUDA driver API, chapter "Virtual Memory Management": one piece of memory may be mapped at several addresses. A layer takes about a hundred mappings,
and thousands of them stop the driver for everybody on the machine (MEASURED on the test machine 2026-12-26: 68 layers of 600 took 90 s to take apart, 3.4 s of it nobody's launches ran). So a card that has
the room gets `Plain`."""
from __future__ import annotations

import ctypes as c
from itertools import groupby

import torch

PIECE = 2 << 20
GAP = 64  # pieces that one mapping of nothing has at the most
NOTHING: dict[tuple[int, int], c.c_uint64] = {}  # device, pieces (1, 2, 4 .. GAP)
_DRIVER = c.CDLL("libcuda.so.1")


class _Location(c.Structure):
    _fields_ = [("type", c.c_int), ("id", c.c_int)]


class _Wanted(c.Structure):  # CUmemAllocationProp
    _fields_ = [("type", c.c_int), ("handles", c.c_int), ("location", _Location), ("windows", c.c_void_p), ("flags", c.c_ubyte * 8)]


class _Access(c.Structure):  # CUmemAccessDesc
    _fields_ = [("location", _Location), ("flags", c.c_int)]


def _call(name: str, *args: object) -> None:
    code = getattr(_DRIVER, name)(*args)
    if code:
        raise RuntimeError(f"{name}: driver error {code}")


class Plain:
    """`size` bytes in one piece, full of 0x7f."""

    def __init__(self, size: int, device: torch.device) -> None:
        self._room = torch.full((size,), 0x7F, dtype=torch.uint8, device=device)
        self.base = self._room.data_ptr()

    def close(self) -> None:
        """The memory goes back even if somebody still holds the address."""
        torch.cuda.synchronize(self._room.device)
        self._room.untyped_storage().resize_(0)


class Sparse:
    """`bytes` of addresses on `device`, memory behind the ranges of `wanted` (first byte, size)."""

    def __init__(self, size: int, wanted: list[tuple[int, int]], device: torch.device) -> None:
        torch.cuda.synchronize(device)  # the context exists from here on
        self.device, self.pieces = device, -(-size // PIECE)
        needed = {p for at, n in wanted for p in range(at // PIECE, (at + n - 1) // PIECE + 1)}
        self.held = len(needed) * PIECE
        with torch.cuda.device(device):
            base = c.c_uint64()
            _call("cuMemAddressReserve", c.byref(base), c.c_size_t(self.pieces * PIECE), c.c_size_t(0), c.c_uint64(0), c.c_uint64(0))
            self.base, self._handles = base.value, []
            for own, run in groupby(range(self.pieces), needed.__contains__):  # the driver maps a memory object only from its first byte on and whole
                pieces = list(run)
                first, count = pieces[0], len(pieces)
                if own:
                    self._handles.append(self._memory(count * PIECE))
                    self._map(first, count * PIECE, self._handles[-1])
                while not own and count:
                    some = min(GAP, 1 << (count.bit_length() - 1))
                    self._map(first, some * PIECE, self._nothing(some))
                    first, count = first + some, count - some
            all_ours = _Access(_Location(1, device.index), 3)
            _call("cuMemSetAccess", c.c_uint64(self.base), c.c_size_t(self.pieces * PIECE), c.byref(all_ours), c.c_size_t(1))
            _call("cuMemsetD8_v2", c.c_uint64(self.base), c.c_ubyte(0x7F), c.c_size_t(self.pieces * PIECE))

    def _nothing(self, pieces: int) -> c.c_uint64:
        """Memory full of 0x7f that lies behind all addresses without an expert; it stays for the next room."""
        key = self.device.index, pieces
        if key not in NOTHING:
            NOTHING[key] = self._memory(pieces * PIECE)
        return NOTHING[key]

    def _map(self, piece: int, size: int, handle: c.c_uint64) -> None:
        _call("cuMemMap", c.c_uint64(self.base + piece * PIECE), c.c_size_t(size), c.c_size_t(0), handle, c.c_uint64(0))

    def _memory(self, size: int) -> c.c_uint64:
        handle, how = c.c_uint64(), _Wanted(1, 0, _Location(1, self.device.index), None, (c.c_ubyte * 8)())
        _call("cuMemCreate", c.byref(handle), c.c_size_t(size), c.byref(how), c.c_uint64(0))
        return handle

    def close(self) -> None:
        with torch.cuda.device(self.device):
            torch.cuda.synchronize(self.device)
            _call("cuMemUnmap", c.c_uint64(self.base), c.c_size_t(self.pieces * PIECE))
            for handle in self._handles:
                _call("cuMemRelease", handle)
            _call("cuMemAddressFree", c.c_uint64(self.base), c.c_size_t(self.pieces * PIECE))
