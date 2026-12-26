# SPDX-License-Identifier: Apache-2.0
"""The server's memory of its own answers, token for token.

The engine goes on without reading again only if the next prompt repeats the tokens it has written itself. What a client sends back is not
that: thoughts are missing, white space is trimmed, a call's JSON is written anew. So an answer is kept under what came before it, and goes
back into the prompt as it was, if what the client sends of it says the same. Never by its words alone: the same words in another chat are
another answer, and its thoughts must not wander.
"""
from __future__ import annotations

import json
from collections import OrderedDict
from collections.abc import Iterable
from typing import NamedTuple

from models.inkling2.server.chat import Call, ModelTurn, Speech, Thought
from models.inkling2.server.tokens import Row

Part = Thought | Speech | Call


class _Said(NamedTuple):
    """What an answer says, whatever its white space, the form of its numbers and the order of its fields."""

    speech: str
    calls: tuple[tuple[str, str], ...]


class _Answer(NamedTuple):
    row: Row
    said: _Said
    thoughts: frozenset[str]


def _number(text: str) -> float | int:
    """JavaScript writes 1.0 as 1."""
    value = float(text)
    return int(value) if value.is_integer() else value


def _said(parts: Iterable[Part]) -> _Said:
    speech = "".join("".join(p.text.split()) for p in parts if isinstance(p, Speech))
    return _Said(speech, tuple((p.name, json.dumps(json.loads(p.args, parse_float=_number), sort_keys=True)) for p in parts if isinstance(p, Call)))


def _thoughts(parts: Iterable[Part]) -> frozenset[str]:
    return frozenset(stripped for p in parts if isinstance(p, Thought) and (stripped := p.text.strip()))


class Answers:
    def __init__(self, most: int) -> None:
        """most: how many tokens are kept. The answers that were not asked for the longest go first."""
        self.most, self.held = most, 0
        self._kept: OrderedDict[bytes, list[_Answer]] = OrderedDict()

    def keep(self, before: bytes, row: Row, parts: tuple[Part, ...]) -> None:
        """before: the digest of the chat up to the answer."""
        self._kept.setdefault(before, []).append(_Answer(row, _said(parts), _thoughts(parts)))
        self._kept.move_to_end(before)
        self.held += len(row)
        while self.held > self.most:
            self.held -= sum(len(a.row) for a in self._kept.popitem(last=False)[1])

    def find(self, before: bytes, turn: ModelTurn) -> Row | None:
        """The tokens of the answer, if the client's words are that answer; its thoughts may be missing, but not be others."""
        kept = self._kept.get(before)
        if kept is None:
            return None
        self._kept.move_to_end(before)
        said, thoughts = _said(turn.parts), _thoughts(turn.parts)
        return next((a.row for a in reversed(kept) if a.said == said and thoughts <= a.thoughts), None)
