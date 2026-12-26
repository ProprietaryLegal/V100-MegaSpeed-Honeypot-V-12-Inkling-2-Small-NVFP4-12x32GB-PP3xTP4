# SPDX-License-Identifier: Apache-2.0
"""The store of kept chats from Python: its plan out of the model's seats, and one call after the other for a caller that has no thread of its own.

    python -m caching.inkling2_store.store PLAN.txt --seats 8 --rows 20 --ram 16      writes the model's own layout for play/cards.cu
"""
from __future__ import annotations

import argparse
import ctypes as c
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from models.inkling2 import shape as s
from models.inkling2.memory import budget, seat
from models.inkling2.run.run import Keeper

STAGES, BOARD = 4, 4  # most stages; cards of one
PAGE = 1024  # tokens
COMMAND = 256 << 10  # bytes: a unit of a stage that keeps marks only (store.cpp)
READS = 5_000  # estimated tokens read per second


class RingC(c.Structure):
    _fields_ = [("at", c.c_int64), ("rows", c.c_int32), ("row_bytes", c.c_int32), ("keep", c.c_int32), ("history", c.c_int32)]


class LineC(c.Structure):
    """lines.h"""

    _fields_ = [("places", c.c_int32), ("bytes", c.c_int32), ("piece", c.c_int64)]


class StageC(c.Structure):
    _fields_ = [("ring", c.POINTER(RingC)), ("line", c.POINTER(LineC)), ("rings", c.c_int32), ("lines", c.c_int32), ("fixed_bytes", c.c_int64), ("units", c.c_int32), ("pad", c.c_int32)]


class BroughtC(c.Structure):
    """run/keeper.h"""

    _fields_ = [("seat", c.c_int32), ("at", c.c_int32), ("common", c.c_int32), ("places", c.c_int32)]


class PlanC(c.Structure):
    _fields_ = [("stages", c.c_int32), ("seats", c.c_int32), ("longest", c.c_int32), ("rows", c.c_int32), ("device", c.c_int32 * (STAGES * BOARD)), ("stage", StageC * STAGES),
                ("seconds_a_token", c.c_double)]


@dataclass(frozen=True)
class Room:
    """How much memory the store gets."""

    seats: int
    rows: int  # of card memory (memory/seat.py, Rows); budget.rows says how many fit
    ram: int  # GiB of host memory, pinned, for all cards together
    longest: int = seat.LONGEST

    def __post_init__(self) -> None:
        if self.seats < 1 or self.rows < 1 or self.ram < 1 or not 0 < self.longest <= seat.LONGEST:
            raise ValueError(f"no such store: {self}")


def unit_bytes(a: seat.Seat) -> int:
    return sum(line.upto(PAGE) for line in a.lines) or COMMAND


def _units(seats: Sequence[seat.Seat], pages: int) -> list[int]:
    """Of each stage, in units of 1,024 tokens on a card: for so many pages of chats and one mark for every 16 of them."""
    return [pages * bool(a.lines) + -(-a.mark_bytes // unit_bytes(a)) * pages // 16 for a in seats]


def pages(seats: Sequence[seat.Seat], ram: int) -> int:
    """So many pages of chats, 1,024 tokens each, and their marks fit into so many GiB of host memory."""
    n = 0
    while sum(BOARD * unit_bytes(a) * u for a, u in zip(seats, _units(seats, n + 16))) <= ram << 30:
        n += 16
    if not n:
        raise ValueError(f"{ram} GiB hold not even 16 pages and a mark")
    return n


def plan(seats: Sequence[seat.Seat], room: Room, devices: Sequence[int]) -> PlanC:
    """`devices[4 s + r]`: card r of stage s."""
    if len(devices) != len(seats) * BOARD or len(seats) > STAGES:
        raise ValueError(f"{len(devices)} devices for {len(seats)} stages")
    if seat.Rows.of(seats).longest(room.longest) != room.longest:
        raise ValueError(f"{room.longest} places are no whole number of pieces in every line")
    p = PlanC(stages=len(seats), seats=room.seats, longest=room.longest, rows=room.rows, seconds_a_token=1 / READS)
    p.device[: len(devices)] = list(devices)
    for i, (a, n) in enumerate(zip(seats, _units(seats, pages(seats, room.ram)))):
        rings = (RingC * len(a.rings))(*(RingC(r.at, r.rows, r.row_bytes, r.keep, r.keep == seat.HISTORY_ROWS) for r in a.rings))
        lines = (LineC * len(a.lines))(*(LineC(x.places, x.bytes, x.piece) for x in a.lines))
        p.stage[i] = StageC(rings, lines, len(rings), len(lines), a.fixed_bytes, n, 0)
    return p


def write(p: PlanC, path: Path) -> None:
    """For play/plan.h."""
    words = [p.stages, p.seats, p.longest, p.rows, round(1 / p.seconds_a_token)]
    for i in range(p.stages):
        st = p.stage[i]
        words += [st.lines, *(n for k in range(st.lines) for n in (st.line[k].places, st.line[k].bytes, st.line[k].piece)), st.fixed_bytes, st.units, st.rings]
        for k in range(st.rings):
            r = st.ring[k]
            words += [r.at, r.rows, r.row_bytes, r.keep, r.history]
    path.write_text(" ".join(str(w) for w in words) + "\n")


@dataclass(frozen=True)
class Brought:
    seat: int
    at: int  # the first token that has to be read
    common: int  # so many tokens a kept text has too
    places: int  # the seat has memory under so many


class StoreFault(RuntimeError):
    pass


class NoRoom(RuntimeError):
    """No card memory for so many tokens at the moment, or no host memory that may be given up."""


def library(path: Path) -> c.CDLL:
    so, i32, ptr = c.CDLL(str(path)), c.c_int, c.c_void_p
    for name, result, arguments in (
        ("host", ptr, [c.POINTER(PlanC), c.c_char_p, i32]), ("host_close", None, [ptr]), ("open", ptr, [c.POINTER(PlanC), ptr, c.c_char_p, i32]), ("close", None, [ptr]), ("fixed", ptr, [ptr, i32]),
        ("far", ptr, [ptr, i32]), ("fault", c.c_char_p, [ptr]), ("bring", i32, [ptr, ptr, i32, i32, c.POINTER(BroughtC)]), ("grow", i32, [ptr, i32, i32]),
        ("keep", i32, [ptr, i32, ptr, i32, ptr, i32, ptr]), ("let_go", i32, [ptr, i32, ptr, i32, i32]),
    ):
        f = getattr(so, f"inkling2_store_{name}")
        f.restype, f.argtypes = result, arguments
    return so


def _made(call: Callable[..., int | None], *arguments: object) -> int:
    """The address of what the library has made."""
    why = c.create_string_buffer(400)
    handle = call(*arguments, why, len(why))
    if not handle:
        raise StoreFault(why.value.decode())
    return handle


class Host:
    """The store's memory on the host, begun by itself: a thread a card takes it and pins it while the caller does something else. A store takes it over; whoever has none gives it back."""

    def __init__(self, path: Path, p: PlanC) -> None:
        self.so, self.plan = library(path), p
        self._handle: int | None = _made(self.so.inkling2_store_host, c.byref(p))

    def give(self) -> int:
        """To the store that is opened with the same plan. From now on nothing is left here."""
        if self._handle is None:
            raise ValueError("this memory has gone to a store")
        handle, self._handle = self._handle, None
        return handle

    def close(self) -> None:
        if self._handle is not None:
            self.so.inkling2_store_host_close(self.give())


class Store:
    """One thing at a time: every call waits until it is done. The runner takes `keeper` instead and never waits."""

    def __init__(self, path: Path, p: PlanC, host: Host | None = None) -> None:
        """host: its memory on the host, if that was begun before, with this very plan."""
        if host and host.plan is not p:
            raise ValueError("the host's memory was begun for another plan")
        self.so, self.plan = library(path), p  # the library reads the rings only while it opens, but the plan's other numbers are looked at here
        self.handle: int | None = _made(self.so.inkling2_store_open, c.byref(p), host.give() if host else None)

    @property
    def keeper(self) -> Keeper:
        """For the runner. The store has to outlive it."""
        if self.handle is None:
            raise ValueError("this store is closed")
        return Keeper.of(self.so, "inkling2_store_order_", self.handle)

    def _done(self, state: int) -> None:
        if state == 3:
            raise StoreFault(self.so.inkling2_store_fault(self.handle).decode())
        if state == 2:
            raise NoRoom

    def fixed(self, card: int) -> int:
        """The address of seat 0's rings and histories; seat s lies s * plan.stage[card // 4].fixed_bytes further on."""
        return int(self.so.inkling2_store_fixed(self.handle, card))

    def far(self, card: int) -> int:
        """The address of seat 0's lines; seat s lies s times all of them further on (memory/seat.py, `begins`)."""
        return int(self.so.inkling2_store_far(self.handle, card))

    def bring(self, tokens: Sequence[int], places: int) -> Brought:
        """A turn begins, in the seat where it costs least."""
        came = BroughtC()
        self._done(self.so.inkling2_store_bring(self.handle, (c.c_int32 * len(tokens))(*tokens), len(tokens), places, c.byref(came)))
        return Brought(came.seat, came.at, came.common, came.places)

    def grow(self, seat_: int, places: int) -> None:
        self._done(self.so.inkling2_store_grow(self.handle, seat_, places))

    def keep(self, seat_: int, tokens: Sequence[int], at: int, queues: Sequence[int]) -> None:
        """What stands before `at` is saved. `queues`: the raw stream of every card, in which its rows were written."""
        if len(queues) != self.plan.stages * BOARD or not 0 < at <= len(tokens):
            raise ValueError(f"{len(queues)} queues, place {at} of {len(tokens)}")
        self._done(self.so.inkling2_store_keep(self.handle, self.plan.stages, self.plan.device, seat_, (c.c_int32 * len(tokens))(*tokens), at, (c.c_void_p * len(queues))(*queues)))

    def let_go(self, seat_: int, tokens: Sequence[int], high: int) -> None:
        """tokens: what stands in the seat for certain; high: one past the highest place the turn has written."""
        self._done(self.so.inkling2_store_let_go(self.handle, seat_, (c.c_int32 * len(tokens))(*tokens), len(tokens), high))

    def close(self) -> None:
        self.so.inkling2_store_close(self.handle)
        self.handle = None


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("out", type=Path)
    a.add_argument("--seats", type=int, default=8)
    a.add_argument("--rows", type=int, default=min(budget.rows(budget.Build(), i) for i in range(len(s.WHOLE))))
    a.add_argument("--ram", type=int, default=40)
    a.add_argument("--longest", type=int, default=seat.LONGEST)
    a.add_argument("--stages", default="ABC", help="C: only the last stage, on four cards; BC: on eight")
    a.add_argument("--eight", action="store_true", help="keys and values of the global layers in 8 bits")
    o = a.parse_args()
    build = budget.Build(seats=o.seats, ram=o.ram, far=budget.Bits.EIGHT if o.eight else budget.Bits.SIXTEEN)
    chosen = [build.seat("ABC".index(letter)) for letter in o.stages]
    made = plan(chosen, Room(o.seats, o.rows, o.ram, o.longest), range(len(chosen) * BOARD))
    write(made, o.out)
    print(f"{o.out}: {o.seats} seats, {o.rows} rows of card memory ({seat.Rows.of(chosen).places(o.rows):,} tokens), units of host memory a stage {[made.stage[i].units for i in range(made.stages)]}")
