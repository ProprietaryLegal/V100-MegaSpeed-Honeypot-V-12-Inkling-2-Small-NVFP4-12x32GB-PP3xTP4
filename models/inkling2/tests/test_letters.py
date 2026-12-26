# SPDX-License-Identifier: Apache-2.0
"""The letters between a board's four cards at every speed of every card (engine/model/board.py). Which places a launch reads and which it writes comes out of the structs that the engine hands to the kernels, for three small
stages, launch by launch and in lists of halves; rounds of all lengths stand one behind the other. Then the same with something taken away, which must be missed. No card, no library.

What it says about a round's border: a list that begins with an attention (`first`, `out`) sends without having waited for a letter, while a slower neighbour may still be in the round before. That is safe because of the
launch in front of it on its own card: the end of the last layer has waited for letters that the neighbours send only when they have read the ones before.
"""
import ctypes
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from models.inkling2 import shape as s
from models.inkling2.engine import halves, kernels, stage
from models.inkling2.engine.bits import DenseBits
from models.inkling2.engine.model.board import Act, Launch, wrong
from models.inkling2.engine.steps import NAMES
from models.inkling2.tests.test_engine_adapters import CPU, Witness, held, without_cards  # noqa: F401  the fixture

MAIL = 2  # inkling2_dense.h: InkMail
SENDER = s.ROWS * s.HIDDEN * 2  # bytes of a sender's rows in a box
ROWS = (3, 1, 0, 4, 2, 2, 0, 3)  # of rounds one behind the other; without rows nothing is sent (a round that nobody wants any more)
Round = list[list[tuple[Act, ...]]]  # of each card, of each launch

torch.set_grad_enabled(False)


def act(name: str, given: ctypes.Structure) -> Act:
    """What a kernel does with letters, by its struct."""
    x, kind = getattr(given, "settle", given), type(given).__name__
    reads = tuple(x.part if c == x.card else x.mail + c * SENDER for c in range(s.CARDS)) if getattr(x, "mail", None) and kind != "Inkling2Experts" else ()
    if kind in ("InkExpertsHalf", "InkAttentionHalf"):
        return Act(name, reads, () if getattr(given, "laid", None) else (x.part, *x.out))
    if kind == "InkDense":
        return Act(name, (), (x.y, *(box for i, box in enumerate(x.box) if i != x.card)) if x.to == MAIL else ())
    return Act(name, reads, (x.part, *x.mail) if kind == "Inkling2Experts" else ())


def round_of(layers: range, kinds: frozenset[halves.Kind]) -> Round:
    """A round's launches as the engine makes them, for each card what each of them does with letters."""
    one = stage.Stage(1, layers, layers[-1] == s.LAYERS - 1, (CPU,) * 4, held(layers, layers[-1] == s.LAYERS - 1), 2, s.CHUNKS[0], 64, 1.0)
    for b in one.rounds:
        b.head[:4] = torch.tensor([1, 1, 40, 3])  # step, slot, place, rows: the adapters' test looks at it
    sites = {(c.layer, c.card.r): c for four in one.round_sites(1) for c in four}
    placed = {(layer, r): one.weights.whole(layer, r) for layer in layers for r in range(s.CARDS)}
    how = kernels.exchanged({"wide", "attend", "out", "settle"} | (set() if kinds else {"experts"}), Path(), list(sites.values()), placed, one.faults, kernels.Dense(Path(), DenseBits.all(11)))
    new = halves.HalfLayers(Path(), list(sites.values()), how, placed, one.faults, lambda half: half[0] in kinds and halves.has(half)) if kinds else None

    def handed(r: int, what: halves.Old | list[halves.Half]) -> tuple[Act, ...]:
        for witness in Witness.made:
            witness.given.clear()
        if isinstance(what, list):
            new.joined(what, r)
        else:
            getattr(how, what[1])(sites[what[0], r])
        given = [x for witness in Witness.made for x in witness.given if isinstance(x, ctypes.Structure)]
        said = [f"{kind} {layer}" for kind, layer in what] if isinstance(what, list) else [f"{what[1]} {what[0]}"]
        return tuple(act(name, x) for name, x in zip(said, given, strict=True))

    plan = new.plan if new else [(layer, name) for layer in layers for name in NAMES]
    return [[handed(r, what) for what in plan] for r in range(s.CARDS)]


def lines(cards: Round, rows: tuple[int, ...] = ROWS) -> list[list[Launch]]:
    return [[Launch(acts, n) for n in rows for acts in launches] for launches in cards]


STAGES = {"A": range(0, 7), "B": range(17, 20), "C": range(45, 48)}  # A begins with a local layer and has a global one, B begins with a global one, C with a local one, and ends with a global one
PLANS = {"launch by launch": frozenset(), "lists of two kinds": frozenset({"experts", "attention"}), "without the wide multiplies": halves.KINDS - {"wide"}, "all kinds": halves.KINDS}


@pytest.mark.parametrize("kinds", PLANS.values(), ids=PLANS)
@pytest.mark.parametrize("layers", STAGES.values(), ids=STAGES)
def test_no_letter_is_written_over(without_cards, layers, kinds):
    cards = round_of(layers, kinds)
    sends = sum(bool(a.writes) for acts in cards[0] for a in acts)
    assert sends == 2 * len(layers) and all(len({*a.writes}) == 4 for card in cards for acts in card for a in acts if a.writes)
    assert wrong(lines(cards)) == []


@pytest.fixture
def small(without_cards) -> Round:
    return round_of(STAGES["A"], halves.KINDS)


def changed(cards: Round, how) -> Round:
    return [[tuple(how(a) for a in acts) for acts in launches] for launches in cards]


def test_what_is_taken_away_is_missed(small):
    """Everything that makes it safe, taken away one by one."""
    assert wrong(lines(small)) == []
    assert any("letters and" in x for x in wrong(lines([launches[:-1] for launches in small]))), "nobody reads what the last experts have sent"

    other = {a.reads[c]: b.reads[c] for launches in small for a, b in [next((x, y) for acts in launches for x, y in zip(acts, acts[1:]) if x.reads and y.reads)] for c in range(s.CARDS)}
    one_box = lambda a: replace(a, reads=tuple(other.get(x, x) for x in a.reads), writes=tuple(other.get(x, x) for x in a.writes))
    assert any("perhaps before" in x for x in wrong(lines(changed(small, one_box)))), "one box for both kinds of letters"

    whole = lines(small, (2, 2))
    n = len(small[0])
    early = [[*line[: n - 1], Launch(line[n - 1].acts + line[n].acts, 2), *line[n + 1 :]] for line in whole]
    found = wrong(early)
    assert {x.split(" of card")[0] for x in found} == {"first 0", "experts 0"}  # and then nothing holds back the letters of the next half either
    assert any("of card 0" in x and "perhaps before experts 6 of card 2" in x for x in found), "a round's first launch begins before the last one of the round before has ended"

    unlike = lines(small, (3, 3))
    unlike[2] = lines(small, (3, 0))[2]
    assert any("letters and" in x for x in wrong(unlike)), "one card drops a round that the others carry out"


def test_a_standstill_is_seen(without_cards):
    """One card makes two launches in the other order: it waits for its own letter behind it."""
    cards = lines(round_of(STAGES["B"], frozenset()), (1,))
    at = next(i for i, launch in enumerate(cards[1]) if launch.acts[0].name == "out 17")
    cards[1][at], cards[1][at + 1] = cards[1][at + 1], cards[1][at]
    assert "they wait for each other for ever" in wrong(cards)
