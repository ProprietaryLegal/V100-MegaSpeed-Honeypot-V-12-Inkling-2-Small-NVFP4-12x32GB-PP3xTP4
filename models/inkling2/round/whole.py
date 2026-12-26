# SPDX-License-Identifier: Apache-2.0
"""A stage's round of writing from its first launch to its last, as one list of launches (engine/steps.py): what comes in, the layers, what goes out.

    stage A   start: waits for the host, looks the tokens up; its layers; send
    stage B   take; its layers; send
    stage C   take: a round of a chain that no longer lives gets no rows; its layers; the head, the verdict, the drafter

With `lists` everything that stands between two attentions over the whole text is one launch a card, `list` (engine/halves.py): from the end of a global layer's attention, or from a stage's first
attention, to the wide multiply of the next global one. Stage A then has 8 launches a round and not 104, B 10 and not 98, C 9 and not 91 before its end; the lists hold 11, 13, 12 halves of
layers in A, 13, 13, 8 in B and 5, 13, 13, 2 in C. Such rounds have at most `halves.FEW` rows.

The list is the same for every round; `graphs.Graphs(whole(...))` is what the runner launches. The drafter's orders say whether it has anything to do in a round, and with a branch
(engine/branch.py) its launches are made only then: MEASURED on board X, 249 to 270 us less in a round of a chain that goes on, 32 to 38 more when it ends, the same bits. For a stage's layers and
rounds without rows it does not pay: a branch that is taken costs a stage 31 to 34 us in every round.
"""
from __future__ import annotations

import dataclasses
from collections.abc import Mapping, Set
from dataclasses import dataclass
from pathlib import Path

import torch

from drafting.kernels.inkling2_draft.ending import Before, Ending, Pinned, Seats
from models.inkling2 import shape as s
from models.inkling2.engine.bits import DenseBits
from models.inkling2.engine.halves import Half, HalfLayers, Kind, has
from models.inkling2.engine.kernels import Dense, Faults, Key, Settle, exchanged
from models.inkling2.engine.steps import Launches, Step, steps
from models.inkling2.engine.writing import Site
from models.inkling2.round.edges import Hop, Known

Sites = list[list[Site]]  # [layer][card]
LAUNCHES, HALVES = frozenset({"wide", "attend", "out", "experts"}), frozenset({"wide", "attend", "out"})  # what stands beside the settles, and beside the settles and the halves


@dataclass(frozen=True)
class Tail:
    """What stage C keeps beside its layers: a record, rows that wait and the drafter's memory for each slot, and what card 0 tells the host."""

    seats: tuple[Seats, ...]
    pinned: Pinned

    @classmethod
    def new(cls, slots: int, longest: int, devices: tuple[torch.device, ...]) -> Tail:
        return cls(tuple(Seats.new(slots, longest, d) for d in devices), Pinned.new(slots))


@dataclass(frozen=True)
class Kernels:
    """A stage's kernels with what they keep on its cards."""

    layers: Launches
    hop: Hop
    dense: Dense  # both matrices of every layer
    halves: HalfLayers | None = None  # local layers are launched in lists
    ending: Ending | None = None  # stage C
    tail: Tail | None = None

    def forget(self) -> None:
        """Counts and flags of the hand-offs and of what the host reads, as before the first round (engine/FRAME.md, "Host"). The kernels' first launches have counted too, so this comes
        behind them; nothing may be under way."""
        self.hop.forget()
        if self.halves:
            self.halves.forget()
        if self.ending:
            self.ending.forget()
        if self.tail:
            for told in vars(self.tail.pinned).values():
                told.zero_()


def kernels(sites: Sites, libs: Path, pack: Path, placed: Mapping[Key, torch.Tensor | int], faults: Faults, dense: Dense | DenseBits, tables: tuple[torch.Tensor, ...],
            tail: Tail | None, lists: Set[Kind] = frozenset()) -> Kernels:
    """placed: where each layer's experts lie on a card. dense: the matrices, if reading has made them already, or in how many bits a weight they are to be made. tables: the embedding's four quarters, where every card of the board reads them: for stages A and C. tail: stage C's."""
    flat, last = [c for four in sites for c in four], sites[-1]
    if last[0].next.head != (tail is not None):
        raise ValueError(f"the head stands behind layer {s.LAYERS - 1} and nowhere else; this stage ends with layer {last[0].layer}")
    dense, settle = dense if isinstance(dense, Dense) else Dense(libs, dense), Settle(libs, faults)
    settle.knows(flat)
    for c in flat:
        settle.prepare(c)
    how = dataclasses.replace(exchanged(set(HALVES if lists else LAUNCHES), libs, flat, placed, faults, dense), settle_experts=settle.settle_experts, settle_next=settle.settle_next)
    halves = HalfLayers(libs, flat, how, placed, faults, lambda half: half[0] in lists and has(half)) if lists else None
    devices = tuple(c.card.device for c in last)
    hop = Hop(libs, settle, faults, devices, flat[0].layer, tables, Known(tuple(seat.now for seat in tail.seats)) if tail else None)
    if tail is None:
        return Kernels(how, hop, dense, halves)
    ending = Ending(libs, pack, devices, tail.seats, tail.pinned, tables, tuple(faults.word(c, "draft") for c in last), faults.patience, dense.bits.ends, dense.bits.ends)
    return Kernels(how, hop, dense, halves, ending, tail)


def whole(sites: Sites, k: Kernels, apart: bool = False) -> list[Step]:
    """apart: with lists, every half is a launch of its own nevertheless, in the place of the older launch whose work it begins with; the others' places stay empty. That is the same work launch by
    launch, for a probe, and the only way on one device that plays four cards: inside a list the cards wait for each other."""
    first, last = sites[0], sites[-1]
    begin = Step("take", first[0].layer, first, k.hop.take) if first[0].layer else Step("start", 0, first, k.hop.start)
    layers = _joined(sites, k.layers, k.halves) if k.halves and not apart else [step for step in steps(k.halves.launches(copies=True) if k.halves else k.layers, sites) if step.name != "start"]
    if k.ending is None:
        return [begin, *layers, Step("send", last[0].layer, last, k.hop.send)]
    return [begin, *layers[:-1], dataclasses.replace(layers[-1], sites=[_ends(c) for c in last]), *_ending(last, k.ending)]


def _joined(sites: Sites, old: Launches, halves: HalfLayers) -> list[Step]:
    """The layers' launches with lists. A `list` is named after its first layer: the last one's attention may stand between two of them."""
    if len({c.card.device for c in sites[0]}) < s.CARDS:
        raise ValueError("in a list four cards wait for each other: one device cannot play them")
    at = {four[0].layer: four for four in sites}

    def joined(run: list[Half]) -> Step:
        layer = run[0][1]
        return Step("list", layer, at[layer], lambda c: halves.joined(run, c.card.r))

    return [joined(some) if isinstance(some, list) else Step(some[1], some[0], at[some[0]], getattr(old, some[1])) for some in halves.plan]


def _ends(c: Site) -> Site:
    """The last settle leaves the final rows as the last feature: there the head and the verdict read them."""
    return dataclasses.replace(c, round=dataclasses.replace(c.round, x=c.round.feature[-1:]))


def _ending(last: list[Site], ending: Ending) -> list[Step]:
    made = [ending.launches(c.card.r, Before(c.round.head, c.round.feature[-1], c.round.feature, how=None)) for c in last]

    live = ending.draft.structs["InkDraft"].enter.offset + ending.draft.structs["InkRound"].live.offset

    def drafts(c: Site) -> torch.Tensor:
        """The verdict's word to the drafter (verdict.cu): 0 when the chain goes on and no eight rows wait to enter its memory. A block is never asked for without it."""
        return ending.cards[c.card.r].orders[live : live + 4].view(torch.int32)

    def step(i: int, name: str) -> Step:
        return Step(name, s.LAYERS, last, lambda c: made[c.card.r][i][1](), drafts if name.startswith("D") else None)

    return [step(i, name) for i, (name, _) in enumerate(made[0])]
