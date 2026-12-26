# SPDX-License-Identifier: Apache-2.0
"""The library through ctypes: the structs of inkling2_dense.h, and one matrix on a card. For tests, timing, and as the example of how the engine calls it."""
from __future__ import annotations

import ctypes as c
from dataclasses import dataclass
from pathlib import Path

import torch

FP16, FP32, MAIL = 0, 1, 2
TILE, STRIP = 32, 16


class Shape(c.Structure):
    _fields_ = [("k", c.c_int32), ("bits", c.c_int32), ("rows", c.c_int32 * 3)]


class Prepare(c.Structure):
    _fields_ = [("shape", Shape), ("bf16", c.c_int32), ("src", c.c_void_p), ("matrix", c.c_void_p), ("inexact", c.c_void_p)]


class Take(c.Structure):
    _fields_ = [("shape", Shape), ("code", c.c_void_p), ("factor", c.c_void_p), ("power", c.c_void_p), ("matrix", c.c_void_p)]


class Open(c.Structure):
    _fields_ = [("shape", Shape), ("matrix", c.c_void_p), ("opened", c.c_void_p), ("round", c.c_void_p)]


class Dense(c.Structure):
    _fields_ = [("shape", Shape), ("to", c.c_int32), ("matrix", c.c_void_p), ("round", c.c_void_p), ("x", c.c_void_p * 3), ("y", c.c_void_p), ("ld", c.c_int32),
                ("column", c.c_int32 * 3), ("card", c.c_int32), ("passing", c.c_int32), ("box", c.c_void_p * 4)]


def padded(rows: int) -> int:
    """The columns a group has in y when the groups lie one behind the other."""
    return -(-rows // TILE) * TILE


def filled(rows: int) -> int:
    """The columns of a group that the multiply writes: its rows, and zeros up to the next multiple of 16."""
    return -(-rows // STRIP) * STRIP


class Library:
    def __init__(self, path: Path) -> None:
        self.so = c.CDLL(str(path))
        self.so.inkling2_dense_bytes.restype = c.c_int64
        for name in ("inkling2_dense_prepare", "inkling2_dense_take", "inkling2_dense_open", "inkling2_dense"):
            getattr(self.so, name).argtypes = [c.c_void_p, c.c_void_p]

    def bytes(self, shape: Shape) -> int:
        n = int(self.so.inkling2_dense_bytes(c.byref(shape)))
        if n < 0:
            raise ValueError(f"not a shape: k {shape.k}, bits {shape.bits}, rows {list(shape.rows)}")
        return n

    def call(self, name: str, args: c.Structure, stream: torch.cuda.Stream) -> None:
        rc = getattr(self.so, name)(c.byref(args), c.c_void_p(stream.cuda_stream))
        if rc:
            raise RuntimeError(f"{name} returned CUDA error {rc}")


@dataclass
class Matrix:
    """A matrix in the multiply's order, on a card."""

    lib: Library
    shape: Shape
    data: torch.Tensor
    inexact: int

    @classmethod
    def of(cls, lib: Library, src: torch.Tensor, rows: tuple[int, int, int], bits: int) -> Matrix:
        """src: [rows][k] on the card, BF16 or FP16."""
        if src.dtype not in (torch.bfloat16, torch.float16) or not src.is_contiguous() or src.shape[0] != sum(rows):
            raise ValueError(f"{src.dtype} {tuple(src.shape)} for rows {rows}")
        shape = Shape(src.shape[1], bits, (c.c_int32 * 3)(*rows))
        data = torch.zeros(lib.bytes(shape), dtype=torch.uint8, device=src.device)  # strips that the last block is short of are neither written nor read: so two ways can be compared
        count = torch.zeros(1, dtype=torch.int32, device=src.device)
        lib.call("inkling2_dense_prepare", Prepare(shape, int(src.dtype == torch.bfloat16), src.data_ptr(), data.data_ptr(), count.data_ptr()), torch.cuda.current_stream(src.device))
        return cls(lib, shape, data, int(count.item()))

    @classmethod
    def taken(cls, lib: Library, code: torch.Tensor, factor: torch.Tensor, power: torch.Tensor, rows: tuple[int, int, int], bits: int) -> Matrix:
        """From numbers chosen before, on the card: weight = code [rows][k] * factor [rows][k / 32] * power [rows]."""
        n, k = code.shape
        if (code.dtype, factor.dtype, power.dtype) != (torch.int16, torch.uint8, torch.float32) or factor.shape != (n, k // 32) or power.shape != (n,) or n != sum(rows):
            raise ValueError(f"{code.dtype} {tuple(code.shape)}, {factor.dtype} {tuple(factor.shape)}, {power.dtype} {tuple(power.shape)} for rows {rows}")
        shape = Shape(k, bits, (c.c_int32 * 3)(*rows))
        data = torch.zeros(lib.bytes(shape), dtype=torch.uint8, device=code.device)
        parts = [t.contiguous() for t in (code, factor, power)]
        lib.call("inkling2_dense_take", Take(shape, *(t.data_ptr() for t in parts), data.data_ptr()), torch.cuda.current_stream(code.device))
        torch.cuda.current_stream(code.device).synchronize()
        return cls(lib, shape, data, 0)

    def opened(self, head: torch.Tensor | None = None, into: torch.Tensor | None = None) -> Matrix:
        """The same matrix in the order of reading, 16 bits. into: a buffer to use, its size that of 16 bits."""
        shape = Shape(self.shape.k, 16, self.shape.rows)
        data = torch.empty(self.lib.bytes(shape), dtype=torch.uint8, device=self.data.device) if into is None else into
        if data.numel() != self.lib.bytes(shape):
            raise ValueError(f"{data.numel()} bytes for a matrix of {self.lib.bytes(shape)}")
        self.lib.call("inkling2_dense_open", Open(self.shape, self.data.data_ptr(), data.data_ptr(), None if head is None else head.data_ptr()), torch.cuda.current_stream(data.device))
        return Matrix(self.lib, shape, data, self.inexact)

    @property
    def columns(self) -> tuple[int, int, int]:
        """The first output column of each group when they lie one behind the other in whole tiles."""
        a, b, _ = (padded(r) for r in self.shape.rows)
        return 0, a, a + b

    @property
    def width(self) -> int:
        return sum(padded(r) for r in self.shape.rows)

    def args(self, xs: tuple[torch.Tensor, ...], y: torch.Tensor, columns: tuple[int, int, int] | None = None, card: int = 0,
             boxes: tuple[torch.Tensor, ...] = (), head: torch.Tensor | None = None, passing: bool = False) -> Dense:
        """xs: FP16 [8][k] for each group, or one for all. y: [8][ld], FP16 or FP32. boxes: the four cards' places for this card's part.
        head: struct Round, 16 words of INT32 on the card; without it all eight rows are live."""
        if len(xs) == 1:
            xs = xs * 3
        for x in xs:
            if x.dtype != torch.float16 or x.shape != (8, self.shape.k) or not x.is_contiguous():
                raise ValueError(f"x {x.dtype} {tuple(x.shape)}")
        a = Dense(self.shape, MAIL if boxes else {torch.float16: FP16, torch.float32: FP32}[y.dtype], self.data.data_ptr(), None if head is None else head.data_ptr())
        a.x[:] = [x.data_ptr() for x in xs]
        a.y, a.ld, a.card, a.passing = y.data_ptr(), y.shape[1], card, passing
        a.column[:] = columns or self.columns
        for r, b in enumerate(boxes):
            a.box[r] = b.data_ptr()
        return a

    def multiply(self, args: Dense) -> None:
        self.lib.call("inkling2_dense", args, torch.cuda.current_stream(self.data.device))


def reading_order(m: Matrix) -> torch.Tensor:
    """The numbers of a matrix in the order of reading (FP64, [rows of whole tiles][k]), taken apart by what tile.cuh says of it: [tile][unit of 32 inputs][4 loads]
    [32 lanes][16 bytes], a lane's 32 numbers the neighbours of one row, then a factor in FP32 for each row."""
    k, rows = m.shape.k, sum(padded(r) for r in m.shape.rows)
    codes, factors = m.data[: rows * k * 2].view(torch.float16), m.data[rows * k * 2 :].view(torch.float32)
    lane = torch.arange(TILE, device=m.data.device)
    row = ((lane >> 2) & 3) * 8 + (lane & 3) + (lane >> 4) * 4
    by_lane = codes.view(rows // TILE, k // 32, 4, TILE, 8).permute(0, 3, 1, 2, 4).reshape(rows // TILE, TILE, k)
    out = torch.empty_like(by_lane)
    out[:, row] = by_lane
    return out.reshape(rows, k).double() * factors.double()[:, None]
