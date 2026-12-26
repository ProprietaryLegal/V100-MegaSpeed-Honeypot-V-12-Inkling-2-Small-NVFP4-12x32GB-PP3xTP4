# SPDX-License-Identifier: Apache-2.0
"""What happened, one entry a thing (diary.h)."""
from __future__ import annotations

import ctypes as ct
import enum

from models.inkling2 import shape as s


class Kind(enum.IntEnum):
    STARTED = 1
    FED = 2
    LAUNCHED = 3
    BEGAN = 4
    ENDED = 5
    JUDGED = 6
    BLOCKED = 7
    SAID = 8
    ASKED = 9  # a seat for a turn: pos = tokens of its prompt, count = places
    FETCHED = 10  # slot; pos = the first token to be read, live = tokens others have had too, count = places
    SAVED = 11  # a mark: of = its number, slot, pos = up to where, first = 1: others are likely to part there
    WIDENED = 12  # slot, count = places, live = 0: there was no memory
    FREED = 13  # slot; pos = tokens that stand in it, count = one past the highest place written
    WISHED = 14  # for a further block of guesses: slot, chain; pos = the place of the last guess it is to go on from


class Entry(ct.Structure):
    """One thing that happened. A verdict: of = step, live = rows that stood, after = the certain token; size 1: the answer to a chunk."""

    _fields_ = [("at", ct.c_int64), ("kind", ct.c_int32), ("stage", ct.c_int32), ("queue", ct.c_int32), ("size", ct.c_int32), ("piece", ct.c_int32), ("of", ct.c_uint32),
                ("turn", ct.c_uint32), ("slot", ct.c_int32), ("pos", ct.c_int32), ("live", ct.c_int32), ("chain", ct.c_int32), ("first", ct.c_int32), ("after", ct.c_int32),
                ("hosted", ct.c_int32), ("end", ct.c_int32), ("count", ct.c_int32), ("remembered", ct.c_int32), ("token", ct.c_int32 * s.ROWS), ("sure", ct.c_float * s.ROWS)]
    at: int
    kind: int
    stage: int
    queue: int
    size: int
    piece: int
    of: int
    turn: int
    slot: int
    pos: int
    live: int
    chain: int
    first: int
    after: int
    hosted: int
    end: int
    count: int
    remembered: int
    token: ct.Array[ct.c_int32]
    sure: ct.Array[ct.c_float]  # of a start: how likely the guess is held to be right that each row is asked about; of a block: how likely the drafter holds its tokens
