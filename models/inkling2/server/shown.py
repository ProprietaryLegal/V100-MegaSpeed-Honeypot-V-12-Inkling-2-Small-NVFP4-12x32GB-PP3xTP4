# SPDX-License-Identifier: Apache-2.0
"""What a client is shown of an answer: thoughts only if it wants them, nothing from a stop string on, and one call if it wants no more."""
from __future__ import annotations

import enum
from collections.abc import Iterable, Iterator

from models.inkling2.server.chat import Call, Speech, Thought
from models.inkling2.server.reader import Adds, CallOpens, Closes, Event, SpeechOpens, ThoughtOpens


class Stops:
    """Finds the first of some strings in a text that comes in pieces, and holds back what may be the beginning of one."""

    def __init__(self, strings: tuple[str, ...]) -> None:
        self.strings = strings
        self.found: str | None = None
        self._held = ""

    def take(self, piece: str) -> str:
        """What may go out now. Once `found` is set, nothing behind it does."""
        text = self._held + piece
        places = [(at, s) for s in self.strings if (at := text.find(s)) >= 0]
        if places:
            at, self.found = min(places)
            self._held = ""
            return text[:at]
        hold = max((n for s in self.strings for n in range(1, min(len(s), len(text) + 1)) if text.endswith(s[:n])), default=0)
        self._held = text[len(text) - hold :]
        return text[: len(text) - hold]

    def rest(self) -> str:
        """The text has ended: what was held back is no stop string."""
        rest, self._held = self._held, ""
        return rest


class _Part(enum.Enum):
    NONE = enum.auto()
    THOUGHT = enum.auto()
    SPEECH = enum.auto()
    CALL = enum.auto()


class Shown:
    def __init__(self, thoughts: bool, stops: tuple[str, ...], one_call: bool) -> None:
        self.thoughts, self.stops, self.one_call = thoughts, Stops(stops), one_call
        self.over = False  # the client is to see no more, whatever the model writes
        self._part = _Part.NONE

    def of(self, events: Iterable[Event]) -> Iterator[Event]:
        for event in events:
            if self.over:
                return
            match event:
                case ThoughtOpens():
                    self._part = _Part.THOUGHT
                case SpeechOpens():
                    self._part = _Part.SPEECH
                case CallOpens():
                    self._part = _Part.CALL
                case Adds() | Closes():
                    pass
            match self._part, event:
                case _Part.THOUGHT, _:
                    if self.thoughts:
                        yield event
                case _Part.SPEECH, Adds(text):
                    yield from self._speech(self.stops.take(text))
                    if self.stops.found is not None:
                        self.over = True
                        yield Closes()
                case _Part.SPEECH, Closes():
                    yield from self._speech(self.stops.rest())
                    yield event
                case _Part.CALL, Closes():
                    self.over = self.one_call
                    yield event
                case _:
                    yield event

    @staticmethod
    def _speech(text: str) -> Iterator[Event]:
        if text:
            yield Adds(text)


def gathered(events: Iterable[Event]) -> list[Thought | Speech | Call]:
    """The parts the events tell of, in their order. A call that was cut off is among them with what there is of its arguments."""
    parts: list[Thought | Speech | Call] = []
    pieces: list[str] = []
    opened: Event | None = None
    for event in events:
        match event:
            case Adds(text):
                pieces.append(text)
            case Closes():
                text, pieces = "".join(pieces), []
                match opened:
                    case ThoughtOpens():
                        parts.append(Thought(text))
                    case SpeechOpens():
                        parts.append(Speech(text))
                    case CallOpens(id, name):
                        parts.append(Call(id, name, text.encode()))
            case _:
                opened = event
    return parts
