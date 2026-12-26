# SPDX-License-Identifier: Apache-2.0
"""The door /v1/completions, a text gone on with, and /tokenize. A control token spelled out in a text is that token here, as in vLLM."""
from __future__ import annotations

import codecs
import secrets
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass

import msgspec
import numpy as np

from models.inkling2.server import chats
from models.inkling2.server.answering import AtEngine, Ended, Front, Usage, Why
from models.inkling2.server.asked import Refusal, only, sampling
from models.inkling2.server.marks import Mark
from models.inkling2.server.prompt import Writer
from models.inkling2.server.shown import Stops
from models.inkling2.server.tokens import Row, Tokens
from models.inkling2.shape import TOKENS
from models.inkling2.talk import End, Sampling

USUAL_LENGTH = 16  # OpenAI's


class Request(msgspec.Struct, forbid_unknown_fields=True):
    model: str
    prompt: str | list[int]
    max_tokens: int | None = None
    stream: bool | None = None
    stream_options: chats.Streaming | None = None
    temperature: float | None = None
    top_p: float | None = None
    top_k: int | None = None
    min_p: float | None = None
    seed: int | None = None
    stop: str | list[str] | None = None
    ignore_eos: bool | None = None  # go on behind the end of the model's turn
    skip_special_tokens: bool | None = None  # false: control tokens are spelled out in the answer
    return_token_ids: bool | None = None
    # Served only as far as they ask for nothing.
    n: int | None = None
    best_of: int | None = None
    echo: bool | None = None
    logprobs: int | None = None
    suffix: str | None = None
    presence_penalty: float | None = None
    frequency_penalty: float | None = None
    repetition_penalty: float | None = None
    logit_bias: dict[str, float] | None = None
    user: str | None = None


@dataclass(frozen=True, slots=True)
class Asked:
    model: str
    row: Row
    sampling: Sampling
    longest: int
    stops: tuple[str, ...]
    ends: frozenset[int]
    marks: bool
    ids: bool
    stream: bool
    include_usage: bool


def read(tokens: Tokens, body: bytes) -> Asked:
    try:
        r = msgspec.json.decode(body, type=Request)
    except msgspec.DecodeError as why:
        raise Refusal(str(why)) from why
    for field in ("n", "best_of", "repetition_penalty"):
        only(field, getattr(r, field), 1)
    for field in ("presence_penalty", "frequency_penalty"):
        only(field, getattr(r, field), 0)
    only("echo", r.echo, False)
    only("suffix", r.suffix, "")
    only("logprobs", r.logprobs)
    only("logit_bias", r.logit_bias, {})
    stops = [r.stop] if isinstance(r.stop, str) else r.stop or []
    return Asked(r.model, _row(tokens, r.prompt), sampling(r.temperature, r.top_p, r.top_k, r.min_p, r.seed), USUAL_LENGTH if r.max_tokens is None else r.max_tokens, tuple(s for s in stops if s),
                 frozenset() if r.ignore_eos else frozenset({int(Mark.CONTENT_MODEL_END_SAMPLING)}), r.skip_special_tokens is False, bool(r.return_token_ids), bool(r.stream),
                 bool(r.stream_options and r.stream_options.include_usage))


def _row(tokens: Tokens, prompt: str | list[int]) -> Row:
    if isinstance(prompt, str):
        row = tokens.raw(prompt)
    else:
        if any(not 0 <= n < TOKENS for n in prompt):
            raise Refusal(f"prompt: a token is a number from 0 to {TOKENS - 1}")
        row = np.array(prompt, dtype=np.int32)
        row.flags.writeable = False
    if not len(row):
        raise Refusal("prompt: it is empty")
    return row


@dataclass(frozen=True, slots=True)
class Piece:
    text: str
    ids: tuple[int, ...]


class Completion:
    """A text gone on with, piece by piece, then how it ended."""

    def __init__(self, front: Front, asked: Asked) -> None:
        self.tokens, self.asked = front.tokens, asked
        self.at_engine: AtEngine = front.turn(asked.row, asked.sampling, asked.longest, asked.ends)

    async def pieces(self) -> AsyncIterator[Piece | Ended]:
        turn, stops, utf8 = self.at_engine, Stops(self.asked.stops), codecs.getincrementaldecoder("utf-8")("replace")
        end = None
        try:
            while end is None and stops.found is None:
                said = await turn.words()
                end = said.end
                shown = [n for n in said.tokens if self.asked.marks or n < Mark.MESSAGE_USER]
                text = stops.take(utf8.decode(self.tokens.spell(shown), final=end is not None))
                yield Piece(text + (stops.rest() if end is not None and stops.found is None else ""), said.tokens)
        finally:
            turn.leave()
        why = Why.STOP if stops.found is not None else Why.LENGTH if end is End.LENGTH else Why.TURN
        yield Ended(why, stops.found, Usage(turn.prompt, turn.remembered, turn.written, 0))

    def leave(self) -> None:
        self.at_engine.leave()


class Stream:
    ping = chats.Stream.ping
    failure = staticmethod(chats.Stream.failure)

    def __init__(self, asked: Asked) -> None:
        self.asked, self._head = asked, _head(asked.model)

    def piece(self, piece: Piece) -> bytes:
        return self._chunk(piece.text, None, None, piece.ids)

    def end(self, ended: Ended) -> bytes:
        counts = {**self._head, "choices": [], "usage": chats.usage(ended.usage)}
        last = b"data: " + msgspec.json.encode(counts) + b"\n\n" if self.asked.include_usage else b""
        return self._chunk("", _reason(ended.why), ended.stop, ()) + last + b"data: [DONE]\n\n"

    def _chunk(self, text: str, reason: str | None, stop: str | None, ids: tuple[int, ...]) -> bytes:
        return b"data: " + msgspec.json.encode({**self._head, "choices": [_choice(self.asked, text, reason, stop, ids)]}) + b"\n\n"


def reply(asked: Asked, pieces: list[Piece], ended: Ended) -> bytes:
    choice = _choice(asked, "".join(p.text for p in pieces), _reason(ended.why), ended.stop, tuple(n for p in pieces for n in p.ids))
    return msgspec.json.encode({**_head(asked.model), "choices": [choice], "usage": chats.usage(ended.usage)})


def _head(model: str) -> dict[str, object]:
    return {"id": f"cmpl-{secrets.token_hex(12)}", "object": "text_completion", "created": int(time.time()), "model": model}


def _reason(why: Why) -> str:
    return "length" if why is Why.LENGTH else "stop"


def _choice(asked: Asked, text: str, reason: str | None, stop: str | None, ids: tuple[int, ...]) -> dict[str, object]:
    return {"index": 0, "text": text, "logprobs": None, "finish_reason": reason, "stop_reason": stop, **({"token_ids": ids} if asked.ids else {})}


# ---- /tokenize


class _Text(msgspec.Struct, forbid_unknown_fields=True):
    prompt: str
    model: str | None = None
    add_special_tokens: bool | None = None  # there are none to add
    return_token_strs: bool | None = None


class _Chat(chats.Request, forbid_unknown_fields=True, kw_only=True):
    model: str = ""
    add_generation_prompt: bool | None = None  # the model begins its turn itself
    add_special_tokens: bool | None = None
    return_token_strs: bool | None = None


class _Which(msgspec.Struct):
    prompt: msgspec.Raw | msgspec.UnsetType = msgspec.UNSET


def tokenized(writer: Writer, body: bytes, longest: int) -> bytes:
    """The tokens of a text or of a chat."""
    try:
        if msgspec.json.decode(body, type=_Which).prompt is msgspec.UNSET:
            chat = msgspec.json.decode(body, type=_Chat)
            row, spelled = writer.prompt(chats.talk_of(chat)).row, chat.return_token_strs
        else:
            text = msgspec.json.decode(body, type=_Text)
            row, spelled = writer.tokens.raw(text.prompt), text.return_token_strs
    except msgspec.DecodeError as why:
        raise Refusal(str(why)) from why
    numbers = row.tolist()
    strings = [writer.tokens.spell([n]).decode("utf-8", "replace") for n in numbers] if spelled else None
    return msgspec.json.encode({"count": len(numbers), "max_model_len": longest, "tokens": numbers, "token_strs": strings})
