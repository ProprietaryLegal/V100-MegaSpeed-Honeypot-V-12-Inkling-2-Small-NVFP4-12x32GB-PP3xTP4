# SPDX-License-Identifier: Apache-2.0
"""A chat as the row of tokens the engine is given. Every message is encoded once: the next turn of a chat finds all but its new ones here.

A client sends the whole chat every time, and nearly always the same but for its end. So the last prompts are remembered as they were put together, and only what is new behind them is worked on.
"""
from __future__ import annotations

import hashlib
from collections import OrderedDict, deque
from collections.abc import Sequence
from typing import NamedTuple

import numpy as np

from models.inkling2.server.answers import Answers
from models.inkling2.server.chat import Message, ModelTurn, Parting, Talk, effort_line, messages_of, whole
from models.inkling2.server.marks import Mark
from models.inkling2.server.tokens import Row, Tokens

TRAILS = 16  # so many prompts are remembered as a whole, the last ones


class Prompt(NamedTuple):
    row: Row
    partings: tuple[int, ...]  # places in the row, ascending, where a later prompt may part from this one
    begun: list[int]  # the last tokens of the row, if they are the beginning of the answer
    digest: bytes  # of what stands before the answer, but the line on effort: a chat goes on when that is changed
    put_back: int  # earlier answers that stand as they were written
    rebuilt: int  # earlier answers written anew from what the client sent


class _Step(NamedTuple):
    """An entry in a prompt."""

    entry: Message | ModelTurn
    end: int  # of its tokens in the row
    digest: hashlib.blake2b  # of the chat up to there
    put_back: bool


class _Trail(NamedTuple):
    """A prompt as it was put together."""

    steps: list[_Step]
    row: Row


class Writer:
    def __init__(self, tokens: Tokens, answers: Answers, most: int) -> None:
        """most: how many tokens of messages are kept."""
        self.tokens, self.answers, self.most, self.held = tokens, answers, most, 0
        self._rows: OrderedDict[Message | ModelTurn, Row] = OrderedDict()
        self._trails: deque[_Trail] = deque(maxlen=TRAILS)

    def prompt(self, talk: Talk, tool: str | None = None) -> Prompt:
        """tool: the answer is to begin as a call of it."""
        entries, effort = whole(talk), effort_line(talk.effort)
        said = [e for e in entries if not isinstance(e, Parting)]
        before = self._before(said)
        steps, new = before.steps, said[len(before.steps) :]
        self._encode([e for e in new if isinstance(e, Message)])
        digest, rows, length = steps[-1].digest.copy() if steps else hashlib.blake2b(digest_size=16), [before.row], len(before.row)
        for entry in new:
            row = self.answers.find(digest.digest(), entry) if isinstance(entry, ModelTurn) else None
            rows.append(self._row(entry) if row is None else row)
            length += len(rows[-1])
            if entry != effort:
                digest.update(rows[-1])
            steps.append(_Step(entry, length, digest.copy(), row is not None))
        self._forget()
        begun = [] if tool is None else [int(Mark.MESSAGE_MODEL), *self.tokens.rows([tool])[0].tolist(), int(Mark.CONTENT_INVOKE_TOOL_JSON)]
        joined = np.concatenate([*rows, np.array(begun, dtype=np.int32)])
        joined.flags.writeable = False
        self._trails.append(_Trail(steps, joined[:length]))
        partings, passed = list[int](), 0
        for one in entries:
            if isinstance(one, Parting):
                partings.append(steps[passed - 1].end if passed else 0)
            else:
                passed += 1
        inside = tuple(p for p in dict.fromkeys(partings) if 0 < p < len(joined))
        put_back = sum(step.put_back for step in steps)
        return Prompt(joined, inside, begun, digest.digest(), put_back, sum(isinstance(step.entry, ModelTurn) for step in steps) - put_back)

    def _before(self, said: Sequence[Message | ModelTurn]) -> _Trail:
        """The longest beginning of the chat that an earlier prompt had, too. A prompt that goes on in this one is remembered no longer: this one takes its place."""
        best, most = _Trail([], np.empty(0, dtype=np.int32)), 0
        for trail in self._trails:
            same = next((n for n, (step, entry) in enumerate(zip(trail.steps, said)) if step.entry != entry), min(len(trail.steps), len(said)))
            if same > most:
                best, most = trail, same
        if most and most == len(best.steps):
            self._trails = deque((t for t in self._trails if t is not best), maxlen=TRAILS)
        steps = best.steps[:most]
        return _Trail(steps, best.row[: steps[-1].end if steps else 0])

    def _row(self, entry: Message | ModelTurn) -> Row:
        if isinstance(entry, ModelTurn) and entry not in self._rows:
            messages = messages_of(entry)
            self._hold(entry, np.concatenate([*self._written(messages), np.array([Mark.CONTENT_MODEL_END_SAMPLING], dtype=np.int32)]))
        self._rows.move_to_end(entry)
        return self._rows[entry]

    def _encode(self, messages: list[Message]) -> None:
        new = [m for m in dict.fromkeys(messages) if m not in self._rows]
        for message, row in zip(new, self._written(new), strict=True):
            self._hold(message, row)

    def _hold(self, entry: Message | ModelTurn, row: Row) -> None:
        self._rows[entry] = row
        self.held += len(row)

    def _forget(self) -> None:
        while self.held > self.most:
            self.held -= len(self._rows.popitem(last=False)[1])

    def _written(self, messages: list[Message]) -> list[Row]:
        """Each message with its marks: who, the name, the kind, the body, the end."""
        texts = iter(self.tokens.rows([text for m in messages for text in (m.name, m.body)]))
        end = np.array([Mark.END_MESSAGE], dtype=np.int32)
        return [np.concatenate([np.array([m.who], dtype=np.int32), next(texts), np.array([m.kind], dtype=np.int32), next(texts), end]) for m in messages]
