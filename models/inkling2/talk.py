# SPDX-License-Identifier: Apache-2.0
"""What the web front end and the engine say to each other. The engine knows tokens only; chats, tools and text are the front end's.

`Desk` is the engine as the front end sees it: one object, one thread. `submit` and `cancel` return at once; `words` returns what has
been written since the last call, and waits for the first if there is nothing yet.
"""
from __future__ import annotations

import enum
from dataclasses import dataclass
from math import prod
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from models.inkling2 import shape as s


@dataclass(frozen=True, slots=True)
class Sampling:
    temperature: float  # 0: the best token
    top_p: float  # 1: all
    top_k: int  # 0: all
    min_p: float  # 0: all
    seed: int  # a word's random number comes from (seed, its position) alone

    def __post_init__(self) -> None:
        if not (self.temperature >= 0 and 0 < self.top_p <= 1 and self.top_k >= 0 and 0 <= self.min_p <= 1 and 0 <= self.seed < 2**64):
            raise ValueError(f"not a way to choose tokens: {self}")


@dataclass(frozen=True, slots=True, eq=False)
class Turn:
    """One answer wanted. The engine finds by itself how much of the prompt it still remembers from an earlier turn."""

    name: str
    prompt: NDArray[np.int32]  # one row, not empty, read-only
    sampling: Sampling
    stop: frozenset[int]  # tokens that end the answer; the ending token is reported
    longest: int  # tokens of the answer at most
    marks: tuple[int, ...] = ()  # places in the prompt, ascending, where a later prompt may part from this one: the end of the system's words, a block the client marked. Worth keeping a mark there

    def __post_init__(self) -> None:
        p = self.prompt
        if p.dtype != np.int32 or p.ndim != 1 or not p.size or p.flags.writeable or self.longest < 1:
            raise ValueError(f"not a turn: {p.dtype} {p.shape}, writeable {p.flags.writeable}, longest {self.longest}")
        if list(self.marks) != sorted(set(self.marks)) or not all(0 < m < p.size for m in self.marks):
            raise ValueError(f"marks {self.marks} do not lie in order inside a prompt of {p.size}")


class End(enum.Enum):
    STOP = "stop"
    LENGTH = "length"
    CANCELLED = "cancelled"


@dataclass(frozen=True, slots=True)
class Words:
    name: str
    tokens: tuple[int, ...]  # in order, only the new ones
    end: End | None
    remembered: int  # prompt tokens that did not have to be read again; the same in every message of a turn


WRITES = ("frame", "thinking", "tool", "text")  # what is being written where a guess is made; frame: names and marks, whatever stands in no message's content
PLACES = range(1, s.ROWS)  # of a drafter's guess behind the certain token
SURE = (0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.97, 0.99, 0.995, 0.999)  # where the boxes of the drafter's own chance begin; one more before them begins at 0
MATCH = range(4, 33)  # so many tokens before a copied one agree with those before its place; the last: or more
OTHER = ("nothing", "the same", "another")  # what the other source of guesses said about the same place
FELL, STOOD = 0, 1


@dataclass(frozen=True, slots=True, eq=False)
class Tally:
    """What has become of the guesses and the rounds since the engine began (run/tally.h): counts, never a token. Each source is judged by itself, sent or not, up to its first mistake in a
    chain."""

    drafter: NDArray[np.int64]  # [WRITES][PLACES][a box of SURE][OTHER: the copy][FELL, STOOD]
    copy: NDArray[np.int64]  # [WRITES][MATCH][OTHER: the drafter][FELL, STOOD]
    unseen: int  # judged before the drafter's block had reached the host
    rounds: NDArray[np.int64]  # [rows, from 1][right words that came of them; 0: the chain had ended before]

    @classmethod
    def of(cls, counts: NDArray[np.int64]) -> Tally:
        """All counts one behind the other, as the engine keeps them."""
        if counts.shape != (COUNTS,):
            raise ValueError(f"{counts.shape} counts, not {COUNTS}")
        drafter, copy, unseen, rounds = np.split(counts, np.cumsum([prod(_DRAFTER), prod(_COPY), 1]))
        return cls(drafter.reshape(_DRAFTER), copy.reshape(_COPY), int(unseen[0]), rounds.reshape(_ROUNDS))

    def counts(self) -> NDArray[np.int64]:
        return np.concatenate((self.drafter.ravel(), self.copy.ravel(), [self.unseen], self.rounds.ravel()), dtype=np.int64)


_DRAFTER, _COPY, _ROUNDS = (len(WRITES), len(PLACES), len(SURE) + 1, len(OTHER), 2), (len(WRITES), len(MATCH), len(OTHER), 2), (s.ROWS, s.ROWS + 1)
COUNTS = prod(_DRAFTER) + prod(_COPY) + 1 + prod(_ROUNDS)


class Desk(Protocol):
    longest_chat: int  # prompt and answer together, in tokens
    seats: int  # turns it works on at the same time; more wait in the order of their coming

    def submit(self, turn: Turn) -> None:
        """Raises ValueError for a prompt that cannot fit. Two turns under one name at the same time are an error."""

    def cancel(self, name: str) -> None:
        """The turn ends with End.CANCELLED; what was written before still arrives."""

    def words(self, longest_wait: float) -> list[Words]: ...

    def tally(self) -> Tally: ...
