# SPDX-License-Identifier: Apache-2.0
"""The same text by every way through the engine: chunks of each size, rounds of one row, rounds of eight with drafts that are partly wrong, and a
conversation that goes on after its own answer. The likeliest next token has to be the same everywhere.

    python -m models.inkling2.engine.ways chat --stages 0 2 4 --last 6 --tokens 200

Different sums round differently, so two tokens of nearly the same logit may change places: allowed only where their logits lie closer together than the
two ways lie apart on the row.
"""
from __future__ import annotations

import argparse
import json
import random
import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import torch

from models.inkling2 import shape as s
from models.inkling2.engine.build import Wanted
from models.inkling2.engine.engine import Best, Engine, Rows
from models.inkling2.places import GOLDEN


@dataclass(frozen=True)
class Apart:
    """Two ways compared over the same rows."""

    rows: int
    other: int  # rows with another best token
    wrong: tuple[int, ...]  # those that are no close call
    median: float  # of a row's largest logit difference among the tokens both name
    worst: float


def apart(a: list[Best], b: list[Best]) -> Apart:
    if len(a) != len(b):
        raise ValueError(f"{len(a)} rows against {len(b)}")
    off, other, wrong = [], 0, []
    for row, (x, y) in enumerate(zip(a, b)):
        mine, yours = dict(zip(x.ids, x.logits)), dict(zip(y.ids, y.logits))
        both = mine.keys() & yours.keys()
        off.append(max((abs(mine[t] - yours[t]) for t in both), default=float("inf")))
        if x.ids[0] != y.ids[0]:
            other += 1
            if y.ids[0] not in mine or mine[x.ids[0]] - mine[y.ids[0]] > 2 * off[-1]:
                wrong.append(row)
    return Apart(len(a), other, tuple(wrong), sorted(off)[len(off) // 2], max(off))


def by_rounds(engine: Engine, tokens: list[int], rows: int, spoil: random.Random | None) -> list[Best]:
    """The text written instead of read: rounds of `rows`, the certain token and the text's next ones as drafts. With `spoil` one draft of most rounds is
    another token; the rows before it stand, the round after begins where it stood."""
    chat, best = engine.start(0), []
    while len(chat.tokens) < len(tokens):
        at = len(chat.tokens)
        some = tokens[at : at + rows]
        good = len(some)
        if spoil is not None and good > 1 and spoil.random() < 0.8:
            good = spoil.randrange(1, good)
            some = [*some[:good], (some[good] + 1 + spoil.randrange(1000)) % s.TOKENS, *some[good + 1 :]]
        best += engine.write(chat, some)[:good]
        chat.tokens += some[:good]
    return best


def goes_on(engine: Engine, tokens: list[int], half: int, answer: int) -> tuple[list[Best], list[Best]]:
    """Reads half, answers, reads the rest behind the answer; and the same tokens read afresh. The best after the last ones."""
    chat = engine.start(0)
    first = engine.read(chat, tokens[:half])[0].ids[0]
    drafts = random.Random(3)
    engine.answer(chat, first, answer, lambda past: [past[drafts.randrange(len(past))] for _ in range(drafts.randrange(8))], stop=-1)
    onward = engine.read(chat, tokens[half:], after=Rows.ALL)
    fresh = engine.start(0)
    return onward, engine.read(fresh, chat.tokens, after=Rows.ALL)[-len(onward) :]


def ways(engine: Engine, tokens: list[int]) -> Iterator[tuple[str, Apart]]:
    def read(size: int) -> list[Best]:
        return engine.read(engine.start(0), tokens, (size,), Rows.ALL)

    sizes = [n for n in sorted(engine.stages[0].chunks) if n <= max(2 * len(tokens), s.CHUNKS[-1])]
    first = read(sizes[0])
    for n in sizes[1:]:
        yield f"chunks of {n} against {sizes[0]}", apart(first, read(n))
    short = tokens[: min(len(tokens), 64)]
    yield f"rounds of 1 row against chunks, {len(short)} tokens", apart(first[: len(short)], by_rounds(engine, short, 1, None))
    yield "rounds of 8 rows against chunks", apart(first, by_rounds(engine, tokens, s.ROWS, None))
    yield "rounds of 8 rows with wrong drafts against chunks", apart(first, by_rounds(engine, tokens, s.ROWS, random.Random(5)))
    yield "a conversation that goes on against a fresh reading", apart(*reversed(goes_on(engine, tokens, len(tokens) // 2, 24)))


def main() -> int:
    ask = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ask.add_argument("text")
    ask.add_argument("--golden", type=Path, default=GOLDEN)
    ask.add_argument("--tokens", type=int, default=200, help="how many of the text's tokens")
    ask.add_argument("--from", type=int, default=0, dest="first", help="the first of them")
    ask.add_argument("--largest", type=int, default=256, choices=s.CHUNKS, help="the largest chunk tried")
    Wanted.options(ask)
    args = ask.parse_args()
    torch.set_grad_enabled(False)
    text = json.loads((args.golden / "texts" / f"{args.text}.json").read_text())["tokens"][args.first : args.first + args.tokens]
    engine = Wanted.of(args).engine(1, 2 * s.CHUNKS[0] if len(text) + 2 * args.largest > s.CHUNKS[0] else s.CHUNKS[0], args.largest)
    return 1 if report(engine, text) else 0


def report(engine: Engine, tokens: list[int]) -> int:
    wrong, t0 = 0, time.monotonic()
    for name, x in ways(engine, tokens):
        wrong += len(x.wrong)
        print(f"{name}: {x.rows} rows, {x.other} with another best token, {len(x.wrong)} of them no close call {x.wrong[:8] or ''}; "
              f"logits apart by {x.median:.4f} (median row), {x.worst:.4f} (worst); {time.monotonic() - t0:.1f} s", flush=True)
        t0 = time.monotonic()
    print("the same tokens by every way" if not wrong else f"{wrong} rows WRONG", flush=True)
    return wrong


if __name__ == "__main__":
    raise SystemExit(main())
