# SPDX-License-Identifier: Apache-2.0
"""What the runner is told once at the start, as the C structs of run.h: sizes, the pieces of a chunk, and the table of numbers it decides with."""
from __future__ import annotations

import ctypes as ct
from collections.abc import Sequence
from dataclasses import dataclass, replace

from models.inkling2 import shape as s
from models.inkling2.run.trust import Trust, TrustC
from models.inkling2.server.marks import Mark
from models.inkling2.talk import SURE, WRITES

STAGES, QUEUES, SIZES, WRITERS, POINTS, MOST_OPENERS = 3, 3, 6, 4, 12, 8
# Behind which token which kind of text stands: the guesses are counted by it.
OPENERS = ((Mark.CONTENT_THINKING, "thinking"), (Mark.CONTENT_INVOKE_TOOL_JSON, "tool"), (Mark.CONTENT_INVOKE_TOOL_TEXT, "tool"), (Mark.CONTENT_TEXT, "text"), (Mark.END_MESSAGE, "frame"),
           (Mark.MESSAGE_MODEL, "frame"))


class Ways(ct.Structure):
    """`Ways` of include/inkling2_abi.h."""

    _fields_ = [("temperature", ct.c_float), ("top_p", ct.c_float), ("min_p", ct.c_float), ("top_k", ct.c_int32), ("seed", ct.c_uint64), ("pad", ct.c_uint64)]


class PaceC(ct.Structure):
    _fields_ = [("first", ct.c_int32), ("later", ct.c_int32), ("full", ct.c_int32), ("hold", ct.c_int32), ("fill", ct.c_int32), ("least", ct.c_float), ("cut", ct.c_float), ("near", ct.c_float),
                ("low", ct.c_int32), ("line", ct.c_float * s.ROWS)]


class TableC(ct.Structure):
    _fields_ = [("round_ms", ct.c_float * (s.ROWS + 1) * STAGES), ("draft_ms", ct.c_float), ("near_rows", ct.c_int32 * POINTS), ("near_ms", ct.c_float * POINTS * STAGES),
                ("far_ms", ct.c_float * STAGES), ("trust", TrustC),
                ("pace", PaceC * WRITERS)]


class NeedC(ct.Structure):
    _fields_ = [("name", ct.c_int32), ("back", ct.c_int32)]


class PieceC(ct.Structure):
    _fields_ = [("stage", ct.c_int32), ("queue", ct.c_int32), ("last_only", ct.c_int32), ("name", ct.c_int32), ("need", NeedC * 3)]


class OpenerC(ct.Structure):
    _fields_ = [("token", ct.c_int32), ("text", ct.c_int32)]


class PlanC(ct.Structure):
    _fields_ = [("seats", ct.c_int32), ("at_once", ct.c_int32), ("longest", ct.c_int32), ("marks", ct.c_int32), ("grid", ct.c_int32), ("least", ct.c_int32), ("more", ct.c_int32),
                ("brief", ct.c_int32), ("brief_rows", ct.c_int32), ("rows", ct.c_int32 * SIZES), ("pieces", ct.c_int32 * SIZES),
                ("piece", ct.POINTER(PieceC) * SIZES), ("table", TableC), ("patience", ct.c_int64), ("openers", OpenerC * MOST_OPENERS), ("sure_from", ct.c_float * len(SURE))]


class AskC(ct.Structure):
    _fields_ = [("turn", ct.c_uint32), ("tokens", ct.c_int32), ("longest", ct.c_int32), ("stops", ct.c_int32), ("marks", ct.c_int32), ("token", ct.POINTER(ct.c_int32)),
                ("stop", ct.POINTER(ct.c_int32)), ("mark", ct.POINTER(ct.c_int32)), ("how", Ways)]


@dataclass(frozen=True)
class Marks:
    """How a keeper is used that takes marks (keeper.h)."""

    grid: int = 16_384  # on the way through a prompt a mark every so many tokens,
    least: int = 1_024  # and at a place where others part from it, if that lies so far behind the last one: nearer it saves less than the cut costs


@dataclass(frozen=True)
class Brief:
    """A prompt of which at most so many tokens are new goes through the stages in rounds (README.md, Telling)."""

    new: int
    rows: int = 4  # of such a round: as many as a launch of several layers takes


@dataclass(frozen=True)
class Pace:
    """How rows are sent while so many turns write (rows.h)."""

    first: int  # most rows of a round that begins with a certain token
    later: int  # most rows of a round of guesses only
    full: bool  # as many rows as bring the most tokens a millisecond
    hold: bool  # a certain token waits for the drafter's guesses and leaves with them
    fill: bool  # guesses of another turn may go ahead while one waits so
    least: float  # a guess goes ahead only if it is at least this likely to be right, those before it included
    cut: float  # a next guess less sure than this is not named: the chain ends there
    near: float  # a round of guesses waits for the next verdict on its chain if that is nearer than so many times what stage A may lose with it; 0: never
    low: int  # a chain that lives gets a further block of guesses: it is wished for with the round that leaves fewer guesses unsent than this; 0: never
    line: tuple[float, ...] = ()  # the second row of a round, the third ... goes along only if it is at least so many times as likely to be fed a right token as the first; those behind the last named one always do

    def c(self) -> PaceC:
        lines = (0.0, *self.line, *(0.0,) * (s.ROWS - 1 - len(self.line)))
        return PaceC(self.first, self.later, self.full, self.hold, self.fill, self.least, self.cut, self.near, self.low, (ct.c_float * s.ROWS)(*lines))


# Sending policy for one, two, three and four or more writing turns.
# A lone writer can send a known token before its guesses. With several writers
# we keep them together to fit more useful rows into each launch.
_ALONE = Pace(first=3, later=4, full=False, hold=False, fill=True, least=0.15, cut=0.0, near=0.5, low=1, line=(0.5, 0.8, 0.8))
_TWO = Pace(first=4, later=4, full=False, hold=True, fill=False, least=0.2, cut=0.0, near=1.0, low=1, line=(0.2, 0.3, 0.3))
_THREE = Pace(first=4, later=4, full=False, hold=True, fill=False, least=0.2, cut=0.0, near=1.0, low=0)
_MORE = replace(_THREE, least=0.3)
PACES = (_ALONE, _TWO, _THREE, _MORE)


@dataclass(frozen=True)
class Table:
    """Times in milliseconds. ESTIMATE until a measurement replaces them (`agents/OWNER/ahead.py`: bytes of the experts a layer reads and a fixed part)."""

    round_ms: tuple[tuple[float, ...], ...]  # [stage][live rows 0 to 8]; 0 rows: an empty or a dead round
    draft_ms: float
    near: tuple[tuple[int, tuple[float, float, float]], ...]  # live rows of a chunk, growing, and each stage's time for it when nothing stands before it; at most twelve points
    far_ms: tuple[float, float, float]  # and each stage's time for a million pairs of a row and a token before it
    trust: Trust
    pace: tuple[Pace, Pace, Pace, Pace]  # one, two, three, four or more turns write

    def c(self) -> TableC:
        t = TableC(draft_ms=self.draft_ms)
        for i, row in enumerate(self.round_ms):
            t.round_ms[i][:] = row
        if not 0 < len(self.near) <= POINTS or any(a >= b for (a, _), (b, _) in zip(((0, ()), *self.near), self.near)):
            raise ValueError(f"the times of chunks want one to {POINTS} growing sizes, not {[rows for rows, _ in self.near]}")
        for i, (rows, ms) in enumerate(self.near):
            t.near_rows[i] = rows
            for stage in range(STAGES):
                t.near_ms[stage][i] = ms[stage]
        t.far_ms[:] = self.far_ms
        t.trust = self.trust.c()
        t.pace[:] = [p.c() for p in self.pace]
        return t


@dataclass(frozen=True)
class Piece:
    """A recorded graph of a chunk, or a copy. `needs`: names of pieces that must have ended before, with how many chunks back they lie (0: the same)."""

    stage: int
    queue: int  # 0: work, 1: copies from the board before, 2: copies to the next one
    name: int | None = None
    needs: tuple[tuple[int, int], ...] = ()
    last_only: bool = False

    def c(self) -> PieceC:
        p = PieceC(self.stage, self.queue, self.last_only, -1 if self.name is None else self.name)
        needs = [*self.needs, *[(-1, 0)] * (3 - len(self.needs))]
        p.need[:] = [NeedC(*n) for n in needs]
        return p


@dataclass(frozen=True)
class Plan:
    seats: int  # conversations the cards have memory for
    at_once: int  # turns worked on at the same time
    longest: int  # tokens of a conversation
    chunks: tuple[tuple[int, Sequence[Piece]], ...]  # rows and pieces of each size, at most six
    table: Table
    patience_s: float  # what a round or a piece may take before the runner gives up; longer than the kernels' own limit
    marks: Marks | None = None  # None: a chat is remembered only as long as nobody else needs its seat
    more: int = 16_384  # places: memory for conversations is asked for in such steps
    brief: Brief | None = None  # None: every prompt is read in chunks
    openers: tuple[tuple[int, str], ...] = OPENERS

    def c(self) -> PlanC:
        m = self.marks or Marks()
        b = self.brief or Brief(0)
        p = PlanC(self.seats, self.at_once, self.longest, self.marks is not None, m.grid, m.least, self.more, b.new, b.rows, table=self.table.c(), patience=int(self.patience_s * 1e9))
        for i, (rows, pieces) in enumerate(self.chunks):
            p.rows[i], p.pieces[i] = rows, len(pieces)
            p.piece[i] = ct.cast((PieceC * len(pieces))(*[x.c() for x in pieces]), ct.POINTER(PieceC))
        p.openers[:] = [OpenerC(token, WRITES.index(text)) for token, text in self.openers] + [OpenerC(-1, 0)] * (MOST_OPENERS - len(self.openers))
        p.sure_from[:] = SURE
        return p

    def with_(self, **what: object) -> Plan:
        return replace(self, **what)  # type: ignore[arg-type]
