# SPDX-License-Identifier: Apache-2.0
"""What every door makes of a request, and how a request is refused. What each field does: FIELDS.md."""
from __future__ import annotations

import secrets
from dataclasses import dataclass

from models.inkling2.server.chat import EFFORT, MOST_EFFORT, USUAL_EFFORT, Talk
from models.inkling2.talk import Sampling


class Refusal(Exception):
    """The request cannot be served, and why. The doors answer 400."""


class TooLong(Refusal):
    def __init__(self, tokens: int, most: int) -> None:
        super().__init__(f"prompt is too long: {tokens} tokens > {most} maximum")
        self.tokens, self.most = tokens, most


@dataclass(frozen=True, slots=True)
class Asked:
    model: str
    talk: Talk
    sampling: Sampling
    longest: int | None  # tokens of the answer; None: as long as there is room
    stops: tuple[str, ...]
    stream: bool
    thoughts: bool  # whether the client is shown them
    one_call: bool  # the answer ends with its first call
    tool: str | None  # the answer begins as a call of this tool
    idle: tuple[str, ...]  # fields that were read and change nothing
    include_usage: bool = True  # a stream tells the counts at its end


def sampling(temperature: float | None, top_p: float | None, top_k: int | None, min_p: float | None, seed: int | None) -> Sampling:
    """The maker's defaults: temperature 1 and no filter. top_k 0 and -1 both mean all."""
    try:
        return Sampling(1.0 if temperature is None else temperature, 1.0 if top_p is None else top_p, 0 if top_k in (None, -1) else top_k, min_p or 0.0,
                        secrets.randbits(64) if seed is None else seed % 2**64)
    except ValueError as why:
        raise Refusal(str(why)) from why


def effort(name: str | float | None, field: str) -> float:
    """none, minimal, low, medium, high, xhigh, max, or a number from 0 to 1; true is the usual, false none."""
    match name:
        case None | True:
            return USUAL_EFFORT
        case False:
            return EFFORT["none"]
        case str() if name in EFFORT:
            return EFFORT[name]
        case float() | int() if 0 <= name <= 1:
            return min(name, MOST_EFFORT)
        case _:
            raise Refusal(f"{field}: {name!r} is none of {', '.join(EFFORT)}, nor a number from 0 to 1")


def only(field: str, value: object, *served: object) -> None:
    """A field that can be served only as far as it asks for nothing."""
    if value is not None and value not in served:
        raise Refusal(f"{field}: this server has no such thing; it serves {' or '.join(map(repr, served))} only")
