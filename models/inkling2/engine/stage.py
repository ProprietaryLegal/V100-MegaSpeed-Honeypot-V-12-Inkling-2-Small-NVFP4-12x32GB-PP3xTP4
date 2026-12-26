# SPDX-License-Identifier: Apache-2.0
"""A stage: some layers on the four cards of a board. Runs one round of writing or one chunk of reading, one launch after another on all four cards."""
from __future__ import annotations

from collections.abc import Callable, Iterator, Set

import torch

from models.inkling2 import shape as s
from models.inkling2.engine import reading, writing
from models.inkling2.engine.cards import Card, Memory, Plan
from models.inkling2.engine.kernels import Faults
from models.inkling2.engine.slots import Conversations, layer_slots, plan_slots
from models.inkling2.engine.steps import CHUNK, ROUND, Launches, Step, steps
from models.inkling2.engine.watch import WATCH
from models.inkling2.engine.weights import Begin, Weights

Probe = Callable[[Step], None]  # called when a launch has been made on all four cards


def nothing(_step: Step) -> None:
    pass


def unheard(kernels: Set[str], waits: str) -> Set[str]:
    """The kernels that write their output straight into the other cards' memory, if the launch behind them is not the kernel `waits`, which looks whether all of it is there. Plain torch looks at
    nothing: on four real cards it added up what had come so far. MEASURED on a board, the same 485 words looked up (house/first_talk.py, 14 layers): 33 and 37 others without this wait, 2 with it, and
    the engine's two ways 0.36 against 0.013 apart in the median row (2026-12-26, 11:28Z to 11:44Z)."""
    return frozenset() if waits in kernels else kernels & {"out", "experts"}


class Stage:
    def __init__(self, index: int, layers: range, last: bool, devices: tuple[torch.device, ...], weights: Weights, slots: int, cap: int, largest: int,
                 seconds: float, talks: Conversations | None = None, eight: bool = False) -> None:
        """last: the head stands behind it. cap: the longest conversation of a slot. largest: the largest chunk this stage will read. seconds: what a launch may take. talks: the slots'
        memory, None: the stage makes it itself, and then `eight` says that the global layers' keys and values are to lie in 8 bits."""
        self.index, self.layers, self.last, self.weights, self.cap, self.seconds = index, layers, last, weights, cap, seconds
        self.cards = [Card(index, r, device) for r, device in enumerate(devices)]
        plan = Plan()
        writing.plan_round(plan)
        reading.plan_chunks(plan, largest)
        if not talks:
            plan_slots(plan, layers, slots, cap, eight)
        self.memory = [Memory(plan, card.device) for card in self.cards]
        self.slots = [{layer: talks.slots(index, card.r, layer) if talks else layer_slots(m, layer) for layer in layers} for card, m in zip(self.cards, self.memory)]
        self.rounds = [writing.round_of(m) for m in self.memory]
        self.chunks = {n: tuple(reading.chunk_of(m, n) for m in self.memory) for n in s.CHUNKS if n <= largest}
        self.round_launches: Launches = ROUND
        self.chunk_launches: Launches = CHUNK
        self.faults = Faults()  # of the kernels among them
        self.write_kernels, self.read_kernels = set[str](), set[str]()  # which of them are kernels (exchange.py)

    def clear(self, slot: int) -> None:
        for card in self.slots:
            for layer in card.values():
                layer.one(slot).clear()

    def round_sites(self, slot: int, used: int | None = None) -> Iterator[list[writing.Site]]:
        mails = tuple(b.mail for b in self.rounds)
        for layer in self.layers:
            yield [writing.Site(c, layer, self.weights.dense(layer, c.r), self._next(layer, c.r), self.slots[c.r][layer], slot, used, self.rounds[c.r], mails, self.weights)
                   for c in self.cards]

    def chunk_sites(self, slot: int, rows: int, used: int | None = None) -> Iterator[list[reading.Site]]:
        chunks = self.chunks[rows]
        for layer in self.layers:
            border = layer == self.layers[-1] and not self.last
            yield [reading.Site(c, layer, self.weights.dense(layer, c.r), None if border else self._next(layer, c.r), self.slots[c.r][layer], slot, used, chunks[c.r], chunks, self.weights)
                   for c in self.cards]

    def _next(self, layer: int, r: int) -> Begin:
        """What the end of `layer` begins on card r."""
        if layer != self.layers[-1]:
            return self.begins(layer + 1, r)
        if self.last:
            end = self.weights.end(r)
            return Begin(layer + 1, end.output_query[None], end.norm[None], middle=None)
        return self.weights.begin(layer + 1, r)

    def begins(self, layer: int, r: int) -> Begin:
        return Begin.of(layer, self.weights.dense(layer, r))

    def write(self, slot: int, pos: int, probe: Probe = nothing) -> None:
        """The round whose head, state and first inputs are in place. Leaves the same for what follows."""
        self._run(f"round at {pos}", steps(self.round_launches, self.round_sites(slot, self._used(pos + s.ROWS))), probe, unheard(self.write_kernels, "settle"))

    def read(self, slot: int, pos: int, rows: int, probe: Probe = nothing) -> None:
        """The chunk of `rows` rows whose head and incoming state are in place."""
        self._run(f"chunk of {rows} at {pos}", steps(self.chunk_launches, self.chunk_sites(slot, rows, self._used(pos + rows))), probe, unheard(self.read_kernels, "move"))

    def _used(self, end: int) -> int:
        return min(self.cap, (end + 1023) // 1024 * 1024)

    def _run(self, what: str, work: Iterator[Step], probe: Probe, alone: Set[str]) -> None:
        """alone: launches behind which all four cards are waited for before the next one is made. If a probe listens this is done behind every launch: it looks into one card's memory, and the
        kernels of the other three may still be writing there."""
        WATCH.step(f"{what}, stage {self.index}, its first launch", self.seconds)
        for step in work:
            step.on_all()
            if step.name in alone or probe is not nothing:
                for card in self.cards:
                    torch.cuda.synchronize(card.device)
            probe(step)
            WATCH.step(f"{what}, stage {self.index}, what follows {step.name} of layer {step.layer}", self.seconds)
        if self.faults:
            for card in self.cards:
                torch.cuda.synchronize(card.device)
            self.faults.look()
