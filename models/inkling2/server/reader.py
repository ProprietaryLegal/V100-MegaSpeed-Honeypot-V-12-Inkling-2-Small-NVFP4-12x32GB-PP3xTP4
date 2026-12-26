# SPDX-License-Identifier: Apache-2.0
"""Reads an answer while it is written: tokens in, thoughts, speech and calls out.

The model writes messages: a mark that says who, a name, a mark that says what kind of content, the content, END_MESSAGE; at the very end
CONTENT_MODEL_END_SAMPLING. A call's content is {"name": ..., "args": {...}}; its arguments go out as they come. What is out of form is
given as speech, never dropped, and counted in `odd`. An answer that was cut off loses only a call that had not begun its arguments.
"""
from __future__ import annotations

import codecs
import enum
import re
from collections.abc import Callable, Iterable, Iterator
from typing import TypeGuard

import msgspec

from models.inkling2.server.chat import Call, Speech, Thought
from models.inkling2.server.marks import KIND, WHO, Mark
from models.inkling2.server.tokens import Tokens


class ThoughtOpens(msgspec.Struct, frozen=True):
    pass


class SpeechOpens(msgspec.Struct, frozen=True):
    pass


class CallOpens(msgspec.Struct, frozen=True):
    id: str
    name: str


class Adds(msgspec.Struct, frozen=True):
    """More text of the open part; of a call, more of the JSON object of its arguments."""

    text: str


class Closes(msgspec.Struct, frozen=True):
    pass


Event = ThoughtOpens | SpeechOpens | CallOpens | Adds | Closes
CALL_BEGINS = re.compile(r'\s*\{\s*"name"\s*:\s*("(?:[^"\\]|\\.)*")\s*,\s*"args"\s*:\s*(?=\{)')
LONGEST_BEGINNING = 1024  # characters; a call that has not named itself by then is held until it is whole
JSON_SIGNS = re.compile(r'["\\{}\[\]]')


class _Whole(msgspec.Struct, forbid_unknown_fields=True):
    """A call in any order of its two fields."""

    name: str
    args: msgspec.Raw


def is_object(text: str | bytes) -> bool:
    try:
        return isinstance(msgspec.json.decode(text), dict)
    except msgspec.DecodeError:
        return False


class _Words:
    """A thought or speech: goes out as it comes, and opens only when there is something to say."""

    def __init__(self, kind: type[Thought | Speech]) -> None:
        self.kind = kind
        self.odd = False
        self._pieces: list[str] = []

    def add(self, text: str) -> Iterator[Event]:
        if text:
            if not self._pieces:
                yield ThoughtOpens() if self.kind is Thought else SpeechOpens()
            self._pieces.append(text)
            yield Adds(text)

    def close(self, cut: bool) -> Iterator[Event]:
        if self._pieces:
            yield Closes()

    @property
    def part(self) -> Thought | Speech | None:
        return self.kind("".join(self._pieces)) if self._pieces else None


class _Object:
    """Finds the end of a JSON object in text that comes piece by piece."""

    def __init__(self) -> None:
        self.depth, self.quoted, self.escaped = 0, False, False

    def end(self, text: str) -> int | None:
        """The place behind the object's last brace, if that is in this piece."""
        at = 0
        while at < len(text):
            if self.escaped:
                self.escaped = False
                at += 1
                continue
            sign = JSON_SIGNS.search(text, at)
            if sign is None:
                return None
            at = sign.end()
            match sign[0]:
                case "\\":
                    self.escaped = self.quoted
                case '"':
                    self.quoted = not self.quoted
                case "{" | "[" if not self.quoted:
                    self.depth += 1
                case "}" | "]" if not self.quoted:
                    self.depth -= 1
                    if self.depth == 0:
                        return at
        return None


class _CallStage(enum.Enum):
    HELD = enum.auto()  # its name is not known yet
    ARGS = enum.auto()
    TAIL = enum.auto()  # behind the arguments: only the closing brace may come


class _Calling:
    def __init__(self, header: str, new_id: Callable[[], str]) -> None:
        self.header, self.new_id = header, new_id
        self.part: Call | Speech | None = None
        self.odd = False
        self._stage, self._object = _CallStage.HELD, _Object()
        self._pieces: list[str] = []  # the whole content
        self._args: list[str] = []
        self._rest = ""  # what has not gone out: the beginning, later the end
        self._id = self._name = ""

    def add(self, text: str) -> Iterator[Event]:
        self._pieces.append(text)
        if self._stage is _CallStage.HELD:
            seen = len(self._rest)
            self._rest += text
            begins = CALL_BEGINS.match(self._rest) if seen < LONGEST_BEGINNING else None
            if begins is None or not self._fits(name := _string(begins[1])):
                return
            yield self._open(name)
            text, self._rest, self._stage = self._rest[begins.end() :], "", _CallStage.ARGS
        if self._stage is _CallStage.ARGS:
            end = self._object.end(text)
            some, text = (text, "") if end is None else (text[:end], text[end:])
            if some:
                self._args.append(some)
                yield Adds(some)
            if end is None:
                return
            yield Closes()
            self._stage = _CallStage.TAIL
        self._rest += text

    def close(self, cut: bool) -> Iterator[Event]:
        match self._stage:
            case _CallStage.HELD:
                if not cut:
                    yield from self._all_at_once()
            case _CallStage.ARGS:
                yield Closes()
                if not cut:
                    self.odd, self.part = True, Speech("".join(self._pieces))
            case _CallStage.TAIL:
                args = "".join(self._args)
                if is_object(args):
                    self.odd = self._rest.strip() not in (("", "}") if cut else ("}",))
                    self.part = Call(self._id, self._name, args.encode())
                else:
                    self.odd, self.part = True, Speech("".join(self._pieces))

    @property
    def missing(self) -> str:
        """What a call with whole arguments that was cut off lacks."""
        return "" if "}" in self._rest else "}"

    def _fits(self, name: str | None) -> TypeGuard[str]:
        return name is not None and self.header in ("", name)

    def _open(self, name: str) -> CallOpens:
        self._id, self._name = self.new_id(), name
        return CallOpens(self._id, name)

    def _all_at_once(self) -> Iterator[Event]:
        """Not in the usual order: a readable call all the same, or else speech."""
        call = _whole(self._rest)
        if call is not None and self._fits(call.name):
            args = bytes(call.args)
            yield self._open(call.name)
            yield Adds(args.decode())
            self.part = Call(self._id, call.name, args)
        else:
            self.odd, self.part = True, Speech(self._rest)
            yield from (SpeechOpens(), Adds(self._rest))
        yield Closes()


def _string(literal: str) -> str | None:
    try:
        return msgspec.json.decode(literal, type=str)
    except msgspec.DecodeError:
        return None


def _whole(text: str) -> _Whole | None:
    try:
        call = msgspec.json.decode(text, type=_Whole)
    except msgspec.DecodeError:
        return None
    return call if is_object(bytes(call.args)) else None


class Reader:
    def __init__(self, tokens: Tokens, new_id: Callable[[], str]) -> None:
        self.tokens, self.new_id = tokens, new_id
        self.parts: list[Thought | Speech | Call] = []  # what has been read whole
        self.thought = 0  # tokens of thinking
        self.odd = 0  # messages out of form
        self.done = False
        self.numbers: list[int] = []  # the answer as the next prompt is to hold it: once done, always with its ends
        self._whole = 0  # how many of them end with the last message that is whole
        self._named = False  # a mark has said who speaks; what follows is a name
        self._header: list[int] = []  # tokens since the last message's end that are no marks
        self._body: _Words | _Calling | None = None  # None: in a header or between messages
        self._utf8 = codecs.getincrementaldecoder("utf-8")("replace")

    def take(self, numbers: Iterable[int]) -> list[Event]:
        """What the next tokens say; text that belongs together comes in one piece."""
        out: list[Event] = []
        for number in numbers:
            for event in self._one(number):
                if isinstance(event, Adds) and out and isinstance(last := out[-1], Adds):
                    out[-1] = Adds(last.text + event.text)
                else:
                    out.append(event)
        return out

    def cut(self) -> list[Event]:
        """The answer has ended before its end. A call that was not whole is forgotten, everything else gets its end."""
        body, events = self._body, list(self._close(cut=True)) if self._body else []
        match body:
            case None | _Calling(part=None):
                del self.numbers[self._whole :]
            case _Calling(missing=missing):
                self.numbers += [*self.tokens.rows([missing])[0].tolist(), Mark.END_MESSAGE]
            case _Words():
                self.numbers.append(Mark.END_MESSAGE)
        self.numbers.append(Mark.CONTENT_MODEL_END_SAMPLING)
        self.done = True
        return events

    def _one(self, number: int) -> Iterator[Event]:
        if self.done:
            raise ValueError(f"token {number} behind the answer's end")
        if number in (Mark.END_MESSAGE, Mark.CONTENT_MODEL_END_SAMPLING):
            if self._body and number != Mark.END_MESSAGE:
                self.numbers.append(Mark.END_MESSAGE)
            self.numbers.append(number)
            self._whole, self.done = len(self.numbers), number == Mark.CONTENT_MODEL_END_SAMPLING
            yield from self._close(cut=False) if self._body else self._stray()
            return
        self.numbers.append(number)
        if self._body:
            self.thought += isinstance(self._body, _Words) and self._body.kind is Thought
            yield from self._body.add(self._utf8.decode(self.tokens.spell([number])))
        elif number in KIND:
            if not self._named:
                yield from self._stray()
            self._body = self._begin(Mark(number))
        elif number in WHO:
            yield from self._stray()
            self._named = True
        else:
            self._header.append(number)

    def _begin(self, kind: Mark) -> _Words | _Calling:
        name = self.tokens.spell(self._header).decode("utf-8", "replace")
        self._header = []
        match kind:
            case Mark.CONTENT_THINKING:
                return _Words(Thought)
            case Mark.CONTENT_INVOKE_TOOL_JSON:
                return _Calling(name, self.new_id)
            case _:
                self.odd += kind is not Mark.CONTENT_TEXT
                return _Words(Speech)

    def _close(self, cut: bool) -> Iterator[Event]:
        if self._body is None:
            raise RuntimeError("no message is open")
        yield from self._body.add(self._utf8.decode(b"", final=True))
        self._utf8.reset()
        yield from self._body.close(cut)
        self.odd += self._body.odd
        if self._body.part is not None:
            self.parts.append(self._body.part)
        self._body, self._named = None, False

    def _stray(self) -> Iterator[Event]:
        """Words that belong to no message. The maker's parser drops them; here they are speech."""
        self.odd += bool(self._named or self._header)
        self._named = False
        if self._header:
            text = self.tokens.spell(self._header).decode("utf-8", "replace")
            self._header = []
            self.parts.append(Speech(text))
            yield from (SpeechOpens(), Adds(text), Closes())
