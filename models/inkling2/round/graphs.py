# SPDX-License-Identifier: Apache-2.0
"""A list of launches as one recorded graph a card, for every slot, place and number of rows: all that changes is read from the round's head by the kernels.

Whoever launches takes `queue(r)` (a cudaStream_t) and `exec(r)` (a cudaGraphExec_t) of card r; the graph was recorded in that queue and is launched in it. Before the
first launch every kernel must have run once on every card (`step_by_step`): a kernel that is loaded, or a library's handle that is made, while a neighbour waits
stops the neighbour's card too, and nothing of that kind can happen inside a recording at all.

In some launches (`TOGETHER`) the four cards wait for each other. On a board they stand beside each other by themselves; one device that plays all four cards has to have
all four of them at once, each in a queue of its own, and cannot hold them in one graph.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from itertools import groupby

import torch

from models.inkling2.engine.branch import Branch
from models.inkling2.engine.record import Clock, Recorded
from models.inkling2.engine.steps import Site, Step

TOGETHER = frozenset({"take", "list", "verdict", "D layers", "D steps"})


class Graphs:
    """One graph for each device, holding the launches of the cards that it plays, in an order in which senders stand before receivers."""

    def __init__(self, run: Iterable[Step], marks: bool = False, queues: Mapping[torch.device, torch.cuda.Stream] | None = None, branch: Branch | None = None) -> None:
        """marks: the card's clock is read behind every launch; otherwise at the ends only. queues: where these graphs stand in one line with others; None: queues of their own. branch: launches that say
        when they have something to do (`Step.when`) are not launched when they have nothing; neighbours with the same word go together, and the clock is read behind all of them."""
        run = list(run)
        self.device = [site.card.device for site in run[0].sites]
        if len(set(self.device)) < len(self.device) and (waits := TOGETHER & {step.name for step in run}):
            raise ValueError(f"one device plays several cards, and in {sorted(waits)} they wait for each other: no graph can hold that")
        self.queues = queues or {d: torch.cuda.Stream(d) for d in dict.fromkeys(self.device)}
        self.clocks = {d: Clock(q) for d, q in self.queues.items()}
        self.graphs = {d: self._record(run, d, marks, branch) for d in self.queues}

    def _record(self, run: Sequence[Step], device: torch.device, marks: bool, branch: Branch | None) -> Recorded:
        mine = [(step, site) for step in run for site in step.sites if site.card.device == device]
        parts = [list(part) for _, part in groupby(enumerate(mine), key=lambda x: x[1][0].when if branch and x[1][0].when else x[0])]
        clock = self.clocks[device]
        clock.prepare(len(parts) if marks else 2)

        def launch(part: list[tuple[int, tuple[Step, Site]]]) -> None:
            for _, (step, site) in part:
                step.run(site)

        def work() -> None:
            for i, part in enumerate(parts):
                step, site = part[-1][1]
                if branch and step.when:
                    branch(step.when(site), lambda part=part: launch(part))
                else:
                    launch(part)
                if marks or i in (0, len(parts) - 1):
                    clock.mark(f"{step.layer} {step.name}")

        return Recorded(self.queues[device], work)

    def queue(self, r: int) -> int:
        return int(self.queues[self.device[r]].cuda_stream)

    def exec(self, r: int) -> int:
        return self.graphs[self.device[r]].exec

    def start(self) -> None:
        for g in self.graphs.values():
            g.start()

    def wait(self) -> None:
        for q in self.queues.values():
            q.synchronize()


_BESIDE: dict[tuple[torch.device, int], torch.cuda.Stream] = {}


def beside(device: torch.device, r: int) -> torch.cuda.Stream:
    """The queue in which card r of several on one device waits for the others."""
    return _BESIDE.setdefault((device, r), torch.cuda.Stream(device))


def step_by_step(run: Iterable[Step], probe: Callable[[Step], None] | None = None) -> None:
    """One launch on all four cards, then the next one: except in TOGETHER nobody waits for anybody, because every sender has ended."""
    for step in run:
        for site in step.sites:
            if step.name in TOGETHER:
                with torch.cuda.stream(beside(site.card.device, site.card.r)):
                    step.run(site)
            else:
                step.run(site)
        for d in {site.card.device for site in step.sites}:
            torch.cuda.synchronize(d)
        if probe:
            probe(step)
