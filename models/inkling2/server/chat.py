# SPDX-License-Identifier: Apache-2.0
"""A chat in the model's own terms, written down as the maker does it (its renderer `tml-renderers` 0.5.3; tests/test_server_maker.py).

Every block a client sends is a message of its own. The tools stand first, then the system's words, then one line that says how much to think,
then the rest in order. The model's earlier thinking stays where it was, in every turn.
"""
from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache

import msgspec

from models.inkling2.server.marks import Mark

EFFORT = {"none": 0.0, "minimal": 0.1, "low": 0.2, "medium": 0.7, "high": 0.9, "xhigh": 0.99, "max": 0.99}
MOST_EFFORT = 0.99
USUAL_EFFORT = EFFORT["high"]


# Structs and not named tuples: a thought and a word of the same text must not be equal, they are keys of the memory in prompt.py.


class Message(msgspec.Struct, frozen=True):
    who: Mark
    kind: Mark
    body: str
    name: str = ""


class Thought(msgspec.Struct, frozen=True):
    text: str


class Speech(msgspec.Struct, frozen=True):
    text: str


class Call(msgspec.Struct, frozen=True):
    id: str
    name: str
    args: bytes  # a JSON object, as the model or the client wrote it


class ModelTurn(msgspec.Struct, frozen=True):
    parts: tuple[Thought | Speech | Call, ...]


class Parting(msgspec.Struct, frozen=True):
    """No message, but a place between two: a later prompt may part from this one here."""


Entry = Message | ModelTurn | Parting


class Tool(msgspec.Struct, frozen=True):
    name: str
    description: str
    parameters: bytes  # JSON


@dataclass(frozen=True, slots=True)
class Talk:
    entries: tuple[Entry, ...]
    effort: float


def system(text: str) -> Message:
    return Message(Mark.MESSAGE_SYSTEM, Mark.CONTENT_TEXT, text)


def user(text: str) -> Message:
    return Message(Mark.MESSAGE_USER, Mark.CONTENT_TEXT, text)


def result(tool: str, text: str, failed: bool) -> Message:
    return Message(Mark.MESSAGE_TOOL, Mark.CONTENT_TOOL_ERROR if failed else Mark.CONTENT_TEXT, text, tool)


@lru_cache(maxsize=64)  # a harness sends the same tools with every request
def declaration(tools: tuple[Tool, ...]) -> Message:
    specs = [{"description": t.description, "name": t.name, "parameters": json.loads(t.parameters), "type": "function"} for t in tools]
    return Message(Mark.MESSAGE_SYSTEM, Mark.CONTENT_XML, _json(specs, sort=True), "tool_declare")


def effort_line(effort: float) -> Message:
    return system(f"Thinking effort level: {round(effort, 2):g}")


def _json(value: object, sort: bool) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=sort)


def messages_of(turn: ModelTurn) -> list[Message]:
    """A model's turn written anew from what a client sent, without the token that ends it. Only the outer names of a call are sorted."""
    out = []
    for part in turn.parts:
        match part:
            case Thought(text):
                out.append(Message(Mark.MESSAGE_MODEL, Mark.CONTENT_THINKING, text))
            case Speech(text):
                out.append(Message(Mark.MESSAGE_MODEL, Mark.CONTENT_TEXT, text))
            case Call(_, name, args):
                body = f'{{"name":{_json(name, sort=False)},"args":{_json(dict(sorted(json.loads(args).items())), sort=False)}}}'
                out.append(Message(Mark.MESSAGE_MODEL, Mark.CONTENT_INVOKE_TOOL_JSON, body, name))
    return out


class Builder:
    """Puts a chat together block by block. Results right behind a model turn that answer its first calls go into the order of the calls."""

    def __init__(self) -> None:
        self.entries: list[Entry] = []
        self._names: dict[str, str] = {}  # of all calls so far, by their ids
        self._asked: list[str] = []  # the calls of a model turn, as long as nothing but results has followed it
        self._results: list[tuple[str, list[Message | Parting]]] = []  # those results, not among the entries yet

    def say(self, *entries: Message | Parting) -> None:
        self._settle()
        self.entries += entries

    def turn(self, parts: Sequence[Thought | Speech | Call], *after: Parting) -> None:
        """An answer that says nothing stands as an empty text."""
        self._settle()
        self.entries += [ModelTurn(tuple(parts) or (Speech(""),)), *after]
        calls = [p for p in parts if isinstance(p, Call)]
        self._asked = [c.id for c in calls]
        self._names |= {c.id: c.name for c in calls}

    def name_of(self, call: str) -> str | None:
        return self._names.get(call)

    def result(self, call: str, entries: list[Message | Parting]) -> None:
        self._results.append((call, entries))

    def talk(self, effort: float) -> Talk:
        self._settle()
        return Talk(tuple(self.entries), effort)

    def _settle(self) -> None:
        first = self._asked[: len(self._results)]
        if sorted(call for call, _ in self._results) == sorted(first):
            self._results.sort(key=lambda r: first.index(r[0]))
        self.entries += [e for _, entries in self._results for e in entries]
        self._results, self._asked = [], []


def whole(talk: Talk) -> list[Entry]:
    """The entries with the line on effort in its place: before the first that is not the system's. With another effort, or as another chat with the same tools and system's words,
    a later prompt parts from this one right there."""
    entries = list(talk.entries)
    at = next((i for i, e in enumerate(entries) if isinstance(e, ModelTurn) or isinstance(e, Message) and e.who != Mark.MESSAGE_SYSTEM), len(entries))
    entries[at:at] = [Parting(), effort_line(talk.effort)]
    return entries
