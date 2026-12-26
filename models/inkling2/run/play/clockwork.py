# SPDX-License-Identifier: Apache-2.0
"""Python's side of clockwork.cpp: a scene of turns is played on three stages that exist only as times, and everything that happened comes back."""
from __future__ import annotations

import ctypes as ct
import enum
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from models.inkling2.run.diary import Entry
from models.inkling2.run.plan import QUEUES, SIZES, STAGES, AskC, Piece, Plan, PlanC, Ways
from models.inkling2.talk import COUNTS, Tally

GUESSES = 7


class End(enum.IntEnum):
    NONE = 0
    STOP = 1
    LENGTH = 2
    CANCELLED = 3


class TurnC(ct.Structure):
    _fields_ = [("ask", AskC), ("at", ct.c_int64), ("cancel_at", ct.c_int64), ("follows", ct.c_int32), ("pad", ct.c_int32 * 3)]


class WayC(ct.Structure):
    _fields_ = [("card_to_host", ct.c_int64), ("host_to_card", ct.c_int64), ("launch", ct.c_int64), ("piece", ct.c_int64 * SIZES * QUEUES * STAGES), ("by_table", ct.c_int32),
                ("often", ct.c_float * GUESSES), ("log", ct.c_int32), ("fetch", ct.c_int64), ("save", ct.c_int64), ("snap", ct.c_int64),
                ("row", ct.c_int32), ("rows", ct.c_int32), ("asides", ct.c_int32), ("lot", ct.c_uint32)]


@dataclass(frozen=True)
class SceneTurn:
    prompt: tuple[int, ...]
    seed: int
    longest: int
    stop: tuple[int, ...] = ()
    at_ns: int = 0  # after the end of the turn it follows, if it follows one
    cancel_ns: int | None = None
    follows: int | None = None  # that turn's prompt and answer stand before this prompt
    marks: tuple[int, ...] = ()  # places in its whole prompt where a later one is likely to part from it


@dataclass(frozen=True)
class Keeping:
    """The played keeper (keeping.h): its times, and how much it has room for."""

    fetch_ns: int = 0  # from the question to a seat with everything in it, or to more memory
    save_ns: int = 0  # from the last of a mark's three launches to host memory
    snap_ns: int = 0  # such a launch
    row: int = 16  # places that are given together
    rows: int = 1000  # of all seats
    asides: int = 2  # marks that may be on their way
    lot: int = 1


@dataclass(frozen=True)
class Way:
    card_to_host_ns: int
    host_to_card_ns: int
    launch_ns: int
    piece_ns: tuple[tuple[tuple[int, ...], tuple[int, ...]], ...] | None  # [stage][queue][size]; None: the pieces that do the rows take what the plan's table says, the others nothing
    often: tuple[float, ...] | None = None  # how often guess i of a block is right; None: as toy.h says
    keeping: Keeping = Keeping()


@dataclass(frozen=True)
class Played:
    log: list[Entry]
    wrong: str  # what a real card would have suffered from, or why the play stopped; empty: nothing
    ends_ns: list[int]
    tally: Tally


# The pieces of a chunk by the names clockwork.cpp gives them.
A_TAKE, A_WORK, A_COPY, B_TAKE, B_WORK, B_COPY, C_TAKE, C_WORK = range(8)
CHUNK = (
    Piece(0, 0, A_TAKE, ((A_COPY, 1),)),
    Piece(0, 0, A_WORK),
    Piece(0, 1, A_COPY, ((A_WORK, 0), (B_TAKE, 2))),
    Piece(1, 0, B_TAKE, ((A_COPY, 0), (B_COPY, 1))),
    Piece(1, 0, B_WORK),
    Piece(1, 1, B_COPY, ((B_WORK, 0), (C_TAKE, 2))),
    Piece(2, 0, C_TAKE, ((B_COPY, 0),)),
    Piece(2, 0, C_WORK),
    Piece(2, 0, None, (), True),
)


class Clockwork:
    def __init__(self, library: Path) -> None:
        lib = ct.CDLL(str(library))
        lib.ink_play_run.argtypes, lib.ink_play_run.restype = [ct.POINTER(PlanC), ct.POINTER(WayC), ct.POINTER(TurnC), ct.c_int32, ct.c_int64], ct.c_void_p
        lib.ink_play_log.argtypes, lib.ink_play_log.restype = [ct.c_void_p, ct.POINTER(ct.POINTER(Entry))], ct.c_int64
        lib.ink_play_wrong.argtypes, lib.ink_play_wrong.restype = [ct.c_void_p], ct.c_char_p
        lib.ink_play_end.argtypes, lib.ink_play_end.restype = [ct.c_void_p, ct.c_int32], ct.c_int64
        lib.ink_play_cut.argtypes, lib.ink_play_cut.restype = [ct.POINTER(PlanC), ct.c_int32, ct.c_int32, ct.c_int32], ct.c_int32
        lib.ink_play_free.argtypes, lib.ink_play_free.restype = [ct.c_void_p], None
        lib.ink_play_tally.argtypes, lib.ink_play_tally.restype = [ct.c_void_p, ct.c_void_p], None
        if (lib.ink_play_entry_bytes(), lib.ink_play_tally_bytes()) != (ct.sizeof(Entry), 8 * COUNTS):
            raise RuntimeError(f"{library} was built from another source than clockwork.py")
        self.lib = lib

    def cut(self, plan: Plan, left: int, before: int, alone: bool = True) -> int:
        """Into how many chunks the runner would cut a text of which `left` tokens are still to be read."""
        return int(self.lib.ink_play_cut(plan.c(), left, before, alone))

    def play(self, plan: Plan, way: Way, turns: Sequence[SceneTurn], until_ns: int = 10**12, log: bool = True) -> Played:
        k = way.keeping
        w = WayC(way.card_to_host_ns, way.host_to_card_ns, way.launch_ns, by_table=way.piece_ns is None, log=log, fetch=k.fetch_ns, save=k.save_ns, snap=k.snap_ns, row=k.row, rows=k.rows,
                 asides=k.asides, lot=k.lot)
        for s, stage in enumerate(way.piece_ns or ()):
            for q, sizes in enumerate(stage):
                w.piece[s][q][: len(sizes)] = sizes
        w.often[:] = way.often or [-1.0] * GUESSES
        list_c, keep = (TurnC * len(turns))(), []
        for i, t in enumerate(turns):
            token, stop, mark = ((ct.c_int32 * max(1, len(some)))(*some) for some in (t.prompt, t.stop, t.marks))
            keep.append((token, stop, mark))
            list_c[i] = TurnC(AskC(i, len(t.prompt), t.longest, len(t.stop), len(t.marks), token, stop, mark, Ways(1.0, 1.0, 0.0, 0, t.seed)), t.at_ns, -1 if t.cancel_ns is None else t.cancel_ns,
                              -1 if t.follows is None else t.follows)
        p = self.lib.ink_play_run(plan.c(), w, list_c, len(turns), until_ns)
        try:
            first = ct.POINTER(Entry)()
            n = self.lib.ink_play_log(p, first)
            entries = [Entry.from_buffer_copy(first[i]) for i in range(n)]
            counts = np.empty(COUNTS, np.int64)
            self.lib.ink_play_tally(p, counts.ctypes.data)
            return Played(entries, self.lib.ink_play_wrong(p).decode(), [self.lib.ink_play_end(p, i) for i in range(len(turns))], Tally.of(counts))
        finally:
            self.lib.ink_play_free(p)
