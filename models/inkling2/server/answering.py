# SPDX-License-Identifier: Apache-2.0
"""From a request to an answer: the prompt, the turn at the engine, what comes back, and what is remembered of it.

One thread of its own reads requests and writes prompts and owns their memory (`prompt.py`, `answers.py`); everything else runs in the
event loop. An answer goes into the memory before its client hears of its end, so the next turn of the chat finds it there.
"""
from __future__ import annotations

import asyncio
import enum
import itertools
import secrets
import time
from collections.abc import AsyncIterator, Callable
from concurrent.futures import ThreadPoolExecutor
from typing import NamedTuple

import numpy as np

from models.inkling2.server.answers import Answers
from models.inkling2.server.asked import Asked, Refusal, TooLong
from models.inkling2.server.caller import Caller, EngineLost
from models.inkling2.server.marks import Mark
from models.inkling2.server.prompt import Prompt, Writer
from models.inkling2.server.reader import Event, Reader
from models.inkling2.server.shown import Shown
from models.inkling2.server.tokens import Row, Tokens
from models.inkling2.server.wire import Refused, Said
from models.inkling2.talk import End, Sampling, Turn

MEMORY = 8_000_000  # tokens kept of messages, and as many of answers: 32 MB each and their texts


class Why(enum.Enum):
    TURN = "turn"  # the model had said what it wanted, or the one call it was allowed
    LENGTH = "length"
    STOP = "stop"  # a stop string
    LEFT = "left"  # the client went away


class Usage(NamedTuple):
    prompt: int
    remembered: int  # tokens of the prompt that the engine did not read again
    written: int
    thought: int  # of the written ones


class Ended(NamedTuple):
    why: Why
    stop: str | None
    usage: Usage


class Line(NamedTuple):
    """What the log and the counts say of a turn. No word of its text."""

    name: str
    usage: Usage
    why: Why
    put_back: int
    rebuilt: int
    odd: int  # messages of the model that were out of form
    prepared: float  # seconds from the request to the engine
    first: float  # seconds from there to the first token
    writing: float  # seconds from the first token to the last


class Front:
    def __init__(self, tokens: Tokens, engine: Caller, note: Callable[[Line], None]) -> None:
        self.tokens, self.engine, self.note = tokens, engine, note
        self._answers = Answers(MEMORY)
        self._writer = Writer(tokens, self._answers, MEMORY)
        self._thread = ThreadPoolExecutor(1, thread_name_prefix="prompts")
        self._numbers = itertools.count(1)

    async def work[T](self, job: Callable[[Writer], T]) -> T:
        """Runs a job in the thread that owns the prompts and their memory."""
        return await asyncio.get_running_loop().run_in_executor(self._thread, job, self._writer)

    def keep(self, before: bytes, reader: Reader) -> asyncio.Future[None]:
        row = np.array(reader.numbers, dtype=np.int32)
        return asyncio.get_running_loop().run_in_executor(self._thread, self._answers.keep, before, row, tuple(reader.parts))

    def turn(self, row: Row, sampling: Sampling, longest: int | None, stop: frozenset[int], partings: tuple[int, ...] = ()) -> AtEngine:
        room = self.engine.longest_chat - len(row)
        if room < 1:
            raise TooLong(len(row), self.engine.longest_chat)
        if longest is not None and longest < 1:
            raise Refusal("max_tokens: at least 1")
        return AtEngine(self.engine, Turn(f"turn-{next(self._numbers)}", row, sampling, stop, room if longest is None else min(longest, room), partings))


class AtEngine:
    """A turn from its submission on."""

    def __init__(self, engine: Caller, turn: Turn) -> None:
        self.engine, self.name, self.prompt = engine, turn.name, len(turn.prompt)
        self.written = self.remembered = 0
        self.began, self.first, self.last = time.monotonic(), 0.0, 0.0
        self._heard = engine.submit(turn)

    async def words(self) -> Said:
        match await self._heard.get():
            case Said() as said:
                self.last = time.monotonic()
                self.first = self.first or self.last
                self.written += len(said.tokens)
                self.remembered = said.remembered
                return said
            case Refused(why=why):
                raise Refusal(why)
            case EngineLost() as lost:
                raise lost

    def leave(self) -> None:
        """No more words are wanted. After the end this does nothing."""
        self.engine.cancel(self.name)


class Answer:
    """An answer to a chat. `events` tells what the client is shown of it, then how it ended."""

    def __init__(self, front: Front, asked: Asked, prompt: Prompt, arrived: float) -> None:
        self.front, self.asked, self.prompt, self.arrived = front, asked, prompt, arrived
        self.at_engine = front.turn(prompt.row, asked.sampling, asked.longest, frozenset({int(Mark.CONTENT_MODEL_END_SAMPLING)}), prompt.partings)

    async def events(self) -> AsyncIterator[Event | Ended]:
        reader, turn = Reader(self.front.tokens, _call_id), self.at_engine
        shown = Shown(self.asked.thoughts, self.asked.stops, self.asked.one_call)
        reader.take(self.prompt.begun)
        end = None
        try:
            while end is None and not shown.over:
                said = await turn.words()
                end = said.end
                for event in shown.of(reader.take(said.tokens)):
                    yield event
        finally:
            turn.leave()
        if not reader.done:
            for event in shown.of(reader.cut()):
                yield event
        ended = Ended(_why(shown, end), shown.stops.found, Usage(turn.prompt, turn.remembered, turn.written, reader.thought))
        kept = self.front.keep(self.prompt.digest, reader) if reader.parts and shown.stops.found is None else None
        self.front.note(Line(turn.name, ended.usage, ended.why, self.prompt.put_back, self.prompt.rebuilt, reader.odd, turn.began - self.arrived, turn.first - turn.began, turn.last - turn.first))
        yield ended
        if kept is not None:
            await kept

    def leave(self) -> None:
        self.at_engine.leave()


def _why(shown: Shown, end: End | None) -> Why:
    if shown.over:
        return Why.TURN if shown.stops.found is None else Why.STOP
    match end:
        case End.LENGTH:
            return Why.LENGTH
        case End.CANCELLED:
            return Why.LEFT
        case _:
            return Why.TURN


def _call_id() -> str:
    return f"call_{secrets.token_hex(12)}"
