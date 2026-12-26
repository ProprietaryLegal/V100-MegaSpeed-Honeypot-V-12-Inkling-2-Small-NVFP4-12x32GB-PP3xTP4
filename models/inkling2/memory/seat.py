# SPDX-License-Identifier: Apache-2.0
"""A seat: everything a card keeps of one conversation (DESIGN.md 3.2), and where each array lies.

A seat has two parts, and every seat has the same two distances to seat 0, so that one recorded graph serves all of them:
- the fixed part: rings and histories. Always there, in plain card memory that the neighbours reach too.
- the far part: keys and values of the layers that see everything, addresses for the longest chat. Memory comes under it row by row (caching/inkling2_store/lines.h, here a second time): a row is
  a piece under every line of every card. In FP16 it has 16,384 places. In 8 bits (include/inkling2_kv8.h) a place has 144 bytes in place of 256, a piece of 4 MiB 29,120 places; so the drafter's
  far layer always lies, whichever form the model's own have.
"""
from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass

from models.inkling2 import shape as s

LONGEST = 1 << 20  # places; the model's own limit (config.json, model_max_length)
HALF = 2  # bytes of a number
LINES = 2 * s.KEY_HEADS_CARD  # of a layer on a card: K of two heads, V of two heads
PIECE = 4 << 20  # bytes of card memory that are put behind an address together: opening one takes 0.27 ms, 2 MiB (the least) or 32 (MEASURED on V100s, 2026-12-25)
ALIGN = 512
TILE = 32  # places: the kernels take whole tiles of keys, also where a chat ends inside one, so there is memory under whole tiles only (lines.h)
DRAFT_FAR, DRAFT_NEAR = 2, (0, 1, 3, 4)  # the drafter's layers that see everything, or 1,024 tokens

MARK_ROWS = 1024  # of a ring of keys, kept in a mark: the window (1,023 before the next row), one more for round numbers
HISTORY_ROWS = 4  # of a history: the three the convolution reaches back, one more for round numbers


@dataclass(frozen=True)
class Line:
    """How places of keys, or of values, lie on a card."""

    places: int  # so many lie together
    bytes: int  # in so many bytes
    piece: int  # of card memory under it in a row

    def upto(self, places: int) -> int:
        """Bytes of all groups that have one of the first so many places."""
        return -(-places // self.places) * self.bytes


FP16 = Line(1, s.HEAD * HALF, PIECE)
BITS8 = Line(8, 1152, PIECE)


@dataclass(frozen=True)
class Array:
    """FP16. `at`: bytes from the start of its part of the seat."""

    at: int
    shape: tuple[int, ...]

    @property
    def bytes(self) -> int:
        return math.prod(self.shape) * HALF


@dataclass(frozen=True)
class Ring:
    """Rows addressed by position: position p in row p % rows. A mark at p keeps the rows of positions p - keep to p - 1."""

    at: int
    rows: int
    row_bytes: int
    keep: int


@dataclass(frozen=True)
class Seat:
    """On one card of a stage; the four cards of a board are alike."""

    fixed: dict[str, Array]  # L{layer}.kv (local layers), L{layer}.kv_history, L{layer}.sum_history, D{layer}.kv (the drafter's near layers)
    far: dict[str, Line]  # L{layer}.kv (global layers), D2.kv: each four such lines, [K, V][2 heads], one behind the other in this order
    fixed_bytes: int  # from one seat to the next

    @property
    def rings(self) -> tuple[Ring, ...]:
        """Every row array of the fixed part, one ring for each run of rows."""
        out = []
        for name, a in self.fixed.items():
            *runs, rows, width = a.shape
            row, count = width * HALF, math.prod(runs)
            keep = HISTORY_ROWS if name.endswith("history") else MARK_ROWS
            out += [Ring(a.at + i * rows * row, rows, row, keep) for i in range(count)]
        return tuple(out)

    @property
    def mark_bytes(self) -> int:
        return sum(r.keep * r.row_bytes for r in self.rings)

    @property
    def lines(self) -> tuple[Line, ...]:
        return tuple(line for line in self.far.values() for _ in range(LINES))

    def begins(self, name: str, longest: int) -> int:
        """Bytes from the seat's first line to the four of this name, for chats of at most so many places."""
        before = list(self.far)[: list(self.far).index(name)]
        return LINES * sum(self.far[n].upto(longest) for n in before)


def seat(layers: range, drafter: bool, eight: bool = False) -> Seat:
    """eight: the global layers' keys and values are kept in 8 bits."""
    fixed: dict[str, Array] = {}
    far: dict[str, Line] = {}
    end = 0

    def put(name: str, shape: tuple[int, ...]) -> None:
        nonlocal end
        fixed[name] = a = Array(end, shape)
        end += -(-a.bytes // ALIGN) * ALIGN

    for layer in layers:
        if s.is_global(layer):
            far[f"L{layer}.kv"] = BITS8 if eight else FP16
        else:
            put(f"L{layer}.kv", (2, s.KEY_HEADS_CARD, s.RING, s.HEAD))
        put(f"L{layer}.kv_history", (s.HISTORY, 2 * s.KV))
        put(f"L{layer}.sum_history", (2, s.HISTORY, s.HIDDEN))
    if drafter:
        for i in DRAFT_NEAR:
            put(f"D{i}.kv", (2, s.KEY_HEADS_CARD, s.RING, s.HEAD))
        far[f"D{DRAFT_FAR}.kv"] = BITS8
    return Seat(fixed, far, end)


def seats_of(cut: s.Cut, eight: bool = False) -> tuple[Seat, ...]:
    """One for each stage; the drafter is on the last one."""
    n = len(cut.first)
    return tuple(seat(cut.layers(i), i == n - 1, eight) for i in range(n))


@dataclass(frozen=True)
class Rows:
    """What rows of card memory are worth, over all lines of all cards."""

    lines: frozenset[Line]

    @classmethod
    def of(cls, seats: Iterable[Seat]) -> Rows:
        return cls(frozenset(line for one in seats for line in one.lines))

    def under(self, places: int) -> int:
        """Rows that a seat needs under its first so many places."""
        return max((-(-line.upto(-(-places // TILE) * TILE) // line.piece) for line in self.lines), default=0)

    def places(self, rows: int) -> int:
        """That have memory in every line of a seat with so many rows."""
        return min((rows * line.piece // line.bytes * line.places // TILE * TILE for line in self.lines), default=LONGEST)

    def longest(self, places: int) -> int:
        """The least number of places not under this one that is a whole number of pieces in every line: so far a seat has addresses."""
        step = math.lcm(*(math.lcm(line.bytes, line.piece) // line.bytes * line.places for line in self.lines))
        return -(-places // step) * step
