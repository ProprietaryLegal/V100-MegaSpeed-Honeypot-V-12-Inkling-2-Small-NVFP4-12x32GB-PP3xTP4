# SPDX-License-Identifier: Apache-2.0
"""`talk.Desk` over a unix socket. `listen` and `serve` are the engine's end; the web server's end is caller.py.

A frame is four bytes of length, low byte first, and one message in msgpack. The engine's end greets with Hello; then come Submit, Cancel and Count
one way, Refused, Said and Counted the other. The web server that leaves takes its turns with it: they are cancelled.
"""
from __future__ import annotations

import os
import select
import socket
from pathlib import Path
from typing import NoReturn

import msgspec
import numpy as np

from models.inkling2.talk import Desk, End, Sampling, Tally, Turn, Words

WAIT = 0.005  # seconds the desk may wait for words before the socket is looked at again
STUCK = 10.0  # seconds a frame may take to go out; a web server that takes nothing for so long is gone
HEAD = 4


class Hello(msgspec.Struct, tag="hello", array_like=True, frozen=True):
    longest_chat: int
    seats: int


class Submit(msgspec.Struct, tag="submit", array_like=True, frozen=True):
    name: str
    prompt: bytes  # int32, low byte first
    sampling: Sampling
    stop: frozenset[int]
    longest: int
    marks: tuple[int, ...]


class Cancel(msgspec.Struct, tag="cancel", array_like=True, frozen=True):
    name: str


class Count(msgspec.Struct, tag="count", array_like=True, frozen=True):
    """How have the guesses fared?"""


class Refused(msgspec.Struct, tag="refused", array_like=True, frozen=True):
    name: str
    why: str


class Said(msgspec.Struct, tag="said", array_like=True, frozen=True):
    name: str
    tokens: tuple[int, ...]
    end: End | None
    remembered: int


class Counted(msgspec.Struct, tag="counted", array_like=True, frozen=True):
    """The answers to Count come in the order of the questions."""

    counts: bytes  # Tally.counts: int64, low byte first

    def tally(self) -> Tally:
        return Tally.of(np.frombuffer(self.counts, dtype="<i8"))


ToEngine = Submit | Cancel | Count
FromEngine = Hello | Refused | Said | Counted
_to_engine: msgspec.msgpack.Decoder[ToEngine] = msgspec.msgpack.Decoder(ToEngine)
from_engine: msgspec.msgpack.Decoder[FromEngine] = msgspec.msgpack.Decoder(FromEngine)


def frame(message: ToEngine | FromEngine) -> bytes:
    body = msgspec.msgpack.encode(message)
    return len(body).to_bytes(HEAD, "little") + body


def submission(turn: Turn) -> Submit:
    return Submit(turn.name, turn.prompt.astype("<i4", copy=False).tobytes(), turn.sampling, turn.stop, turn.longest, turn.marks)


def _turn(asked: Submit) -> Turn:
    return Turn(asked.name, np.frombuffer(asked.prompt, dtype=np.int32), asked.sampling, asked.stop, asked.longest, asked.marks)


class _Gone(Exception):
    """The web server has left."""


class _Visit:
    """One web server, from its call until it leaves."""

    def __init__(self, desk: Desk, line: socket.socket) -> None:
        self.desk, self.line = desk, line
        self.open: set[str] = set()
        self.unread = bytearray()

    def run(self) -> NoReturn:
        self._send(Hello(self.desk.longest_chat, self.desk.seats))
        while True:
            for message in self._arrived():
                self._take(message)
            if self.open:
                said = self.desk.words(WAIT)
                for words in said:  # all of them before the first goes out: an end that was fetched does not come again, and the line may break here
                    self._note(words)
                for words in said:
                    self._send(Said(words.name, words.tokens, words.end, words.remembered))

    def leave(self) -> None:
        for name in self.open:
            self.desk.cancel(name)
        while self.open:
            for words in self.desk.words(1.0):
                self._note(words)

    def _note(self, words: Words) -> None:
        if words.end is not None:
            self.open.remove(words.name)

    def _take(self, message: ToEngine) -> None:
        match message:
            case Submit(name=name):
                if name in self.open:
                    raise RuntimeError(f"two turns with the name {name}")
                try:
                    self.desk.submit(_turn(message))
                except ValueError as why:
                    self._send(Refused(name, str(why)))
                else:
                    self.open.add(name)
            case Cancel(name=name):
                if name in self.open:  # it may have ended while the message was on its way
                    self.desk.cancel(name)
            case Count():
                self._send(Counted(self.desk.tally().counts().astype("<i8", copy=False).tobytes()))

    def _arrived(self) -> list[ToEngine]:
        """What has come in. With no turn open there is nothing else to do than wait for it."""
        if not select.select([self.line], [], [], 0 if self.open else None)[0]:
            return []
        try:
            some = self.line.recv(1 << 20)
        except ConnectionError as why:
            raise _Gone(why) from why
        if not some:
            raise _Gone("it closed the line")
        self.unread += some
        whole, at = [], 0
        while len(self.unread) >= (body := at + HEAD) and len(self.unread) >= (end := body + int.from_bytes(self.unread[at:body], "little")):
            whole.append(_to_engine.decode(self.unread[body:end]))
            at = end
        del self.unread[:at]
        return whole

    def _send(self, message: FromEngine) -> None:
        try:
            self.line.sendall(frame(message))
        except (ConnectionError, TimeoutError) as why:
            raise _Gone(why) from why


def listen(path: Path) -> socket.socket:
    """A socket at `path`; once the file is there, it answers. A dead engine's file is replaced, a living engine's is not."""
    if path.is_socket():
        with socket.socket(socket.AF_UNIX) as probe:
            if probe.connect_ex(str(path)) == 0:
                raise RuntimeError(f"another engine listens at {path}")
    door = socket.socket(socket.AF_UNIX)
    fresh = path.with_name(f"{path.name}.{os.getpid()}")
    door.bind(str(fresh))
    door.listen(1)
    fresh.rename(path)
    return door


def serve(desk: Desk, line: socket.socket) -> None:
    """Lets one web server work with the desk until it leaves, in the thread that calls it."""
    with line:
        line.settimeout(STUCK)
        visit = _Visit(desk, line)
        try:
            visit.run()
        except _Gone as why:
            print(f"the web server has left ({why}), {len(visit.open)} turns cancelled", flush=True)
            visit.leave()
