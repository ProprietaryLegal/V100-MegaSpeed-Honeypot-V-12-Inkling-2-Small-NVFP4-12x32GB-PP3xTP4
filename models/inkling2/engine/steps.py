# SPDX-License-Identifier: Apache-2.0
"""A stage's work as a list: which launch follows which, for a round of writing and for a chunk of reading alike.

Every launch is an entry of `Launches`, a function of one card's `Site`. The plain ones are in writing.py and reading.py; a kernel takes the place of one
entry and the rest stays. All four cards make a launch before any of them makes the next: whoever sends has been started before whoever waits for it.
A layer ends by beginning the next one: `settle_next` leaves the inputs of the next attention, or of the head.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, fields

import torch

from models.inkling2.engine import reading, writing

Site = writing.Site | reading.Site


@dataclass(frozen=True)
class Halves:
    """A long launch in two halves: all four cards begin their work before the first of them sends. torch puts a copy between two cards behind both of their queues, so if
    each card sent at once, the second one's work would begin when the first one's is done, and so on."""

    work: Callable[..., torch.Tensor]
    send: Callable[..., None]

    def __call__(self, c: Site) -> None:
        self.send(c, self.work(c))


@dataclass(frozen=True)
class Launches:
    """In the order in which a layer makes them; `start` once, before a stage's first layer."""

    start: Callable[..., None]
    wide: Callable[..., None]
    attend: Callable[..., None]
    out: Callable[..., None]
    settle_experts: Callable[..., None]
    experts: Callable[..., None]
    settle_next: Callable[..., None]


NAMES = tuple(f.name for f in fields(Launches))[1:]  # of a layer


def nothing(_site: Site) -> None:
    """The state and the first inputs are all the plain launches need."""


ROUND = Launches(nothing, writing.wide, writing.attend, writing.out, writing.settle_experts, Halves(writing.multiply_experts, writing.send_experts), writing.settle_next)
CHUNK = Launches(nothing, reading.wide, reading.attend, reading.out, reading.move_experts, Halves(reading.multiply_experts, reading.push), reading.move_next)


@dataclass(frozen=True)
class Step:
    """One launch on each of the four cards."""

    name: str
    layer: int
    sites: list[Site]
    run: Callable[[Site], None]
    when: Callable[[Site], torch.Tensor] | None = None  # a word of the card's memory that says before this launch whether it has anything to do (engine/branch.py); None: it always has

    def on_all(self) -> None:
        if isinstance(self.run, Halves):
            for c, made in [(c, self.run.work(c)) for c in self.sites]:
                self.run.send(c, made)
        else:
            for c in self.sites:
                self.run(c)


def steps(launches: Launches, layers: Iterable[list[Site]]) -> Iterator[Step]:
    """layers: the four cards' sites of each layer of the stage, in order."""
    for i, sites in enumerate(layers):
        for name in NAMES if i else ("start", *NAMES):
            yield Step(name, sites[0].layer, sites, getattr(launches, name))
