# SPDX-License-Identifier: Apache-2.0
"""Rounds as the host writes them, over rows of a text whose right answers are known, and what has to come of each one: engine/FRAME.md as arithmetic, without a card.

A story is a list of moves. The text's own tokens are fed, so every row that is not a wrong guess is a row of the golden files; where the model would have written another
token than the text's next one the chain ends all the same, and the next chain goes on with the text.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum, auto

from models.inkling2 import shape as s

ENDS_HERE, YOUR_OWN, NONE = -1, -2, -1
GUESSES = s.ROWS - 1
QUEUED = 8  # so many rounds are queued at once behind each other (stages.py). What their verdicts say about the chain that lives, the host can tell stage B only before the next ones


class Move(Enum):
    GO = auto()  # rows of the chain; the guess behind the last one is the text's
    WRONG = auto()  # the same, and the last row is a wrong guess
    END = auto()  # the chain ends with this round
    OWN = auto()  # the guess behind the last row is that of the newest block stage C has made for this chain
    MORE = auto()  # the same, and the host has wished for a further block. Only in a chain's first round, and once among QUEUED rounds: stage C sees the wish as soon as it is written
    DEAD = auto()  # rows of the chain that has ended before
    IDLE = auto()  # no row


@dataclass(frozen=True)
class Record:
    """ink::Round."""

    step: int
    slot: int
    pos: int
    live: int
    token: tuple[int, ...]
    chain: int
    first: int
    after: int

    def words(self) -> list[int]:
        return [self.step, self.slot, self.pos, self.live, *self.token, *[0] * (s.ROWS - len(self.token)), self.chain, self.first, self.after, 0]


@dataclass(frozen=True)
class Said:
    """ink::Verdict, as it must come."""

    step: int
    slot: int
    chain: int
    rows: int
    token: tuple[int, ...]
    certain: int


@dataclass(frozen=True)
class Block:
    """ink::Block, as it must come."""

    place: int  # it stands behind the text's own token there
    given: int  # so many of its guesses were under way: they come back as they were. A chain's first block has none


@dataclass(frozen=True)
class Fed:
    record: Record
    rows: tuple[int | None, ...]  # which row of the text stands in each live row; None: a wrong token, or one of a dead chain
    said: Said
    block: Block | None  # that the drafter makes now, if it stands behind a token of the text's own
    alive: int  # the chain that lives as far as the host has heard when the round reaches stage B: a round of an older one is not carried out there
    wish: tuple[int, int] | None = None  # ink::Wish, written before the round: the chain, and the place of its newest block's last guess


@dataclass(frozen=True)
class Text:
    """tokens: the text; best[p]: the model's likeliest token behind place p; guess[p]: the drafter's seven for a block at place p."""

    tokens: Sequence[int]
    best: Sequence[int]
    guess: Sequence[Sequence[int]]


def told(text: Text, places: range, story: Sequence[tuple[Move, int]], slot: int, chain: int) -> list[Fed]:
    """The story over the places of `places`; chain: the number of the first one. A round is cut where it would cross a multiple of 8 places of its chain or leave the text."""
    out: list[Fed] = []
    at, first, dead = places.start, 0, 0  # the next place; its place in the chain; places that dead rounds have run ahead
    held: tuple[int, tuple[int | None, ...]] | None = None  # the newest block of this chain, as far as the reference knows it: its place, its guesses
    heard = chain
    for move, rows in story:
        step = len(out) + 1  # the first round has step 1
        if len(out) % QUEUED == 0:
            heard = chain
        if move in (Move.IDLE, Move.DEAD):
            live = rows if move is Move.DEAD else 0
            pos = at + dead if live else 0
            record = Record(step, slot, pos, live, tuple(7919 * p % s.TOKENS for p in range(pos, pos + live)), chain - 1, 0, ENDS_HERE)  # any tokens
            out.append(Fed(record, (None,) * live, Said(step, slot, chain, 0, (), NONE), None, heard))
            dead += live
            continue
        rows = min(rows, s.ROWS - first % s.ROWS, places.stop - at)
        if rows < 1:
            raise ValueError(f"the story goes on where the text has ended, at place {at}")
        fed = list(range(at, at + rows))
        wrong = move is Move.WRONG and rows > 1
        token = [text.tokens[p] for p in fed]
        if wrong:
            token[-1] = _other(token[-1])
        after = text.tokens[at + rows] if move in (Move.GO, Move.WRONG) and at + rows < len(text.tokens) else YOUR_OWN if move in (Move.OWN, Move.MORE) else ENDS_HERE
        asked, wish = after, None
        if after == YOUR_OWN:
            nth = at + rows - held[0] - 1 if held else 0
            if not held or nth < GUESSES and held[1][nth] is None:
                raise ValueError(f"round {step}: nobody knows the guess of this chain's block for place {at + rows}")
            asked = held[1][nth] if nth < GUESSES else ENDS_HERE
            wish = (chain, held[0] + GUESSES) if move is Move.MORE else None
        asks = [*token[1:], asked]
        stood = next((r + 1 for r in range(rows) if text.best[at + r] != asks[r]), rows)
        ended = text.best[at + stood - 1] != asks[stood - 1]
        said = Said(step, slot, chain, stood, tuple(text.best[at : at + stood]), text.best[at + stood - 1] if ended else NONE)
        end, block = at + stood, None
        if ended:
            held = (end, tuple(text.guess[end])) if end < len(text.tokens) and text.tokens[end] == said.certain else None
            block = Block(end, 0) if held else None
        elif wish and end <= wish[1]:
            if text.tokens[end] != text.best[end - 1]:
                raise ValueError(f"round {step}: the chain goes on with another token than the text's at place {end}")
            given, his = held[1][end - held[0] :], tuple(text.guess[end])
            held = end, given + (his[len(given) :] if his[: len(given)] == given else (None,) * (GUESSES - len(given)))
            block = Block(end, len(given))
        out.append(Fed(Record(step, slot, at, rows, tuple(token), chain, first, after), tuple(None if wrong and p == fed[-1] else p for p in fed), said, block, heard, wish))
        at, first, chain, dead = end, 0 if ended else first + stood, chain + ended, 0
    return out


def _other(token: int) -> int:
    return (token + 1000) % s.TOKENS
