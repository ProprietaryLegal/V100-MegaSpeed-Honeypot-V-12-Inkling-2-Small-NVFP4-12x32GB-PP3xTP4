# SPDX-License-Identifier: Apache-2.0
"""The web server's end of the socket: hands turns to the engine and sorts its words by turn."""
from __future__ import annotations

import asyncio
from collections import deque
from pathlib import Path

from models.inkling2.server.wire import HEAD, Cancel, Count, Counted, FromEngine, Hello, Refused, Said, frame, from_engine, submission
from models.inkling2.talk import Tally, Turn


class EngineLost(Exception):
    """The engine has closed the line; no turn can go on."""


Heard = Said | Refused | EngineLost


async def _next(reader: asyncio.StreamReader) -> FromEngine:
    try:
        size = int.from_bytes(await reader.readexactly(HEAD), "little")
        return from_engine.decode(await reader.readexactly(size))
    except (asyncio.IncompleteReadError, ConnectionError) as why:
        raise EngineLost("the engine has closed the line") from why


class Caller:
    """One line to one engine. `lost` is done when the engine is gone."""

    def __init__(self, hello: Hello, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        self.longest_chat, self.seats = hello.longest_chat, hello.seats
        self._writer = writer
        self._turns: dict[str, asyncio.Queue[Heard]] = {}
        self._asked: deque[asyncio.Future[Tally]] = deque()
        self.lost: asyncio.Task[EngineLost] = asyncio.create_task(self._listen(reader), name="engine")

    @classmethod
    async def reach(cls, path: Path) -> Caller:
        reader, writer = await asyncio.open_unix_connection(path)
        match await _next(reader):
            case Hello() as hello:
                return cls(hello, reader, writer)
            case other:
                raise RuntimeError(f"the engine at {path} did not greet: {other}")

    @property
    def open(self) -> int:
        return len(self._turns)

    def submit(self, turn: Turn) -> asyncio.Queue[Heard]:
        """The queue gets the turn's words up to the one with an end, or Refused, or EngineLost."""
        if self.lost.done():
            raise self.lost.result()
        if turn.name in self._turns:
            raise RuntimeError(f"two turns with the name {turn.name}")
        heard: asyncio.Queue[Heard] = asyncio.Queue()
        self._turns[turn.name] = heard
        self._writer.write(frame(submission(turn)))
        return heard

    def cancel(self, name: str) -> None:
        if name in self._turns:
            self._writer.write(frame(Cancel(name)))

    async def tally(self) -> Tally:
        """How the guesses have fared, as the engine has counted."""
        if self.lost.done():
            raise self.lost.result()
        self._asked.append(told := asyncio.get_running_loop().create_future())
        self._writer.write(frame(Count()))
        return await told

    def close(self) -> None:
        """Hangs up; the engine cancels what is still open."""
        self._writer.close()

    async def _listen(self, reader: asyncio.StreamReader) -> EngineLost:
        while True:
            try:
                message = await _next(reader)
            except EngineLost as lost:
                for heard in self._turns.values():
                    heard.put_nowait(lost)
                self._turns.clear()
                for told in self._asked:
                    if not told.done():  # who asked may have left
                        told.set_exception(lost)
                self._asked.clear()
                return lost
            match message:
                case Said(name=name, end=end):
                    (self._turns[name] if end is None else self._turns.pop(name)).put_nowait(message)
                case Refused(name=name):
                    self._turns.pop(name).put_nowait(message)
                case Counted():
                    if not (told := self._asked.popleft()).done():
                        told.set_result(message.tally())
                case Hello():
                    raise RuntimeError("the engine greets in the middle of its work")
