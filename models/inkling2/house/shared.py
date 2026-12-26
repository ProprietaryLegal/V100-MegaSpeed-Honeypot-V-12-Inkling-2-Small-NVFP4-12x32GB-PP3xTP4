# SPDX-License-Identifier: Apache-2.0
"""The pinned memory in which the runner and the boards talk (run/post.h), laid out from the header that the kernels were built from. Its flags are 0 until something is written.

A kernel reads and writes it by address. A board of plain launches (plain.py) reads and writes it here, by the same rule: the body first, the flag last; the flag first, then the body."""
from __future__ import annotations

import ctypes as ct
from collections.abc import Sequence
from dataclasses import dataclass

import torch

from models.inkling2 import shape as s
from models.inkling2.engine.clib import constants, structs
from models.inkling2.run.plan import STAGES
from models.inkling2.run.run import QUEUES, Post
from models.inkling2.talk import Sampling

PAGE = 4096
MARK_APART = 16  # words between two marks (post.h)
ENDS_HERE, YOUR_OWN = -1, -2  # `after` of a round (inkling2_abi.h)


@dataclass(frozen=True)
class Head:
    """struct Round: rows for one conversation, or a chunk's place in its prompt. `tokens` has the live rows' tokens; of a chunk, all of its text."""

    step: int
    slot: int
    pos: int
    live: int
    tokens: tuple[int, ...]
    chain: int
    after: int

    @property
    def last(self) -> bool:
        """Of a chunk: the prompt ends with it."""
        return self.after == ENDS_HERE


@dataclass(frozen=True)
class Judged:
    """struct Verdict."""

    step: int
    slot: int
    chain: int  # the one that lives in the slot when the round is looked at
    tokens: tuple[int, ...] = ()
    ends: bool = False  # the last of the tokens is another one than was guessed, or nothing was guessed there


@dataclass(frozen=True)
class Guessed:
    """struct Block: guesses for the places behind `pos`, where the chain's certain token stands."""

    chain: int
    slot: int
    pos: int
    tokens: tuple[int, ...]
    sure: tuple[float, ...]


class Shared:
    def __init__(self, header: str, seats: int, pinned: bool = True) -> None:
        kinds, numbers = structs(header), constants(header)
        steps, chunks, cards = numbers["StepRing"], numbers["ChunkRing"], STAGES * s.CARDS
        parts = {"start": kinds["Round"] * steps, "verdict": kinds["Verdict"] * steps, "first": kinds["Verdict"] * chunks, "block": kinds["Block"] * seats, "chunk": kinds["Chunk"] * chunks,
                 "status": ct.c_uint32 * cards, "mark": ct.c_uint32 * (cards * QUEUES * MARK_APART), "alive": ct.c_uint32 * (seats + -seats % 4),
                 "wish": kinds["Wish"] * seats}
        at, places = 0, dict[str, int]()
        for name, type_ in parts.items():
            places[name] = at
            at += -(-ct.sizeof(type_) // PAGE) * PAGE
        self.memory = torch.zeros(at, dtype=torch.uint8, pin_memory=pinned)
        base = self.memory.data_ptr()
        self.post = Post(**{name: base + place for name, place in places.items()})
        self._rooms = {name: self.memory[place : place + ct.sizeof(parts[name])] for name, place in places.items()}
        self.chunk_type = kinds["Chunk"]
        self._start, self._verdict, self._first, self._block, self._chunk = (parts[name].from_address(base + places[name]) for name in ("start", "verdict", "first", "block", "chunk"))

    def room(self, name: str) -> torch.Tensor:
        """The bytes of one part, by its name in `Post`: a kernel is given its address."""
        return self._rooms[name]

    # what the host writes, where no runner does it: before the first turn (recorded.py)

    def write_start(self, step: int) -> None:
        """A round without a row."""
        to = self._start[step % len(self._start)]
        to.slot = to.pos = to.live = to.chain = to.first = to.hosted = 0
        to.after = ENDS_HERE
        to.step = step

    def write_chunk(self, number: int, tokens: Sequence[int]) -> None:
        """A whole prompt in one chunk, for slot 0; the likeliest token is wanted."""
        to = self._chunk[number % len(self._chunk)]
        to.token[: len(tokens)] = tokens
        h, w = to.head, to.how
        h.slot, h.pos, h.live, h.chain, h.first, h.after, h.hosted = 0, 0, len(tokens), 0, 0, ENDS_HERE, 0
        w.temperature, w.top_p, w.min_p, w.top_k, w.seed = 0.0, 1.0, 0.0, 0, 0
        h.step = number

    # what a board of plain launches reads and writes

    def started(self, step: int) -> bool:
        return self._start[step % len(self._start)].step == step

    def start(self, step: int) -> Head:
        r = self._start[step % len(self._start)]
        return Head(step, r.slot, r.pos, r.live, tuple(r.token[: r.live]), r.chain, r.after)

    def fed(self, number: int) -> bool:
        return self._chunk[number % len(self._chunk)].head.step == number

    def chunk(self, number: int) -> tuple[Head, Sampling]:
        c = self._chunk[number % len(self._chunk)]
        h, w = c.head, c.how
        return Head(number, h.slot, h.pos, h.live, tuple(c.token[: h.live]), h.chain, h.after), Sampling(w.temperature, w.top_p, w.top_k, w.min_p, w.seed)

    def judge(self, v: Judged) -> None:
        self._tell(self._verdict[v.step % len(self._verdict)], v)

    def answer(self, v: Judged) -> None:
        """The first token behind a prompt; `step` is the number of its last chunk."""
        self._tell(self._first[v.step % len(self._first)], v)

    @staticmethod
    def _tell(to: ct.Structure, v: Judged) -> None:
        to.slot, to.chain, to.rows, to.certain = v.slot, v.chain, len(v.tokens), v.tokens[-1] if v.ends else -1
        to.token[: len(v.tokens)] = v.tokens
        to.step = v.step

    def guess(self, b: Guessed) -> None:
        to = self._block[b.slot]
        to.slot, to.pos, to.count = b.slot, b.pos, len(b.tokens)
        to.token[: len(b.tokens)], to.sure[: len(b.sure)] = b.tokens, b.sure
        to.chain = b.chain
