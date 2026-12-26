# SPDX-License-Identifier: Apache-2.0
"""The store of kept chats (caching/inkling2_store) beside the model: a conversation's memory lies where the store has laid it out, and the launches of engine, kernels and drafter find it there.
Its memory on the host is begun as soon as the weights have their room on the cards, because pinning it takes 20 to 60 s that the weights' drive does not mind. The store itself opens behind the weights, whose experts need
more room while they are turned, and before everything else, which is given its addresses; it closes when no launch is under way any more."""
from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import torch

from caching.inkling2_store.store import BOARD, Host, PlanC, Room, Store, plan
from models.inkling2 import shape as s
from models.inkling2.engine.slots import LayerSlots
from models.inkling2.memory import seat as m
from models.inkling2.memory.views import view

LIBRARY = "libinkling2_store.so"


@dataclass(frozen=True)
class Begun:
    """What a store is made of, and its memory on the host, which twelve threads take and pin meanwhile."""

    library: Path
    room: Room
    seats: tuple[m.Seat, ...]  # one a stage
    devices: tuple[int, ...]
    plan: PlanC
    host: Host


@contextmanager
def begun(library: Path, cut: s.Cut, room: Room, seats: tuple[m.Seat, ...]) -> Iterator[Begun]:
    devices = tuple(d for board in cut.cards for d in board)
    made = plan(seats, room, devices)
    host = Host(library, made)
    try:
        yield Begun(library, room, seats, devices, made, host)
    finally:
        host.close()


class KeptChats:
    def __init__(self, b: Begun) -> None:
        self.seats, self.room, self.devices = b.seats, b.room, b.devices
        self.store = Store(b.library, b.plan, b.host)

    def _far(self, card: int, name: str) -> torch.Tensor:
        """Keys and values that see everything, [seats][K, V][2 heads] and then FP16 [longest][128], or in 8 bits bytes [longest / 8][1152]. There is memory only under the places a turn was
        given."""
        a, longest = self.seats[card // BOARD], self.room.longest
        line, step = a.far[name], a.far[name].upto(longest)
        dtype, size = (torch.float16, m.HALF) if line.places == 1 else (torch.uint8, 1)
        one = sum(x.upto(longest) for x in a.lines)
        return view(self.store.far(card) + a.begins(name, longest), (self.room.seats, 2, s.KEY_HEADS_CARD, longest // line.places, line.bytes // size), (one, s.KEY_HEADS_CARD * step, step, line.bytes, size),
                    self._device(card), dtype)

    def _near(self, card: int, name: str) -> torch.Tensor:
        """A ring or a history, with the seats in front."""
        a = self.seats[card // BOARD]
        shape, steps = a.fixed[name].shape, [m.HALF]
        for n in reversed(shape[1:]):
            steps.insert(0, steps[0] * n)
        return view(self.store.fixed(card) + a.fixed[name].at, (self.room.seats, *shape), (a.fixed_bytes, *steps), self._device(card), torch.float16)

    def _device(self, card: int) -> torch.device:
        return torch.device("cuda", self.devices[card])

    def slots(self, stage: int, r: int, layer: int) -> LayerSlots:
        """engine/slots.py, Conversations."""
        card, kv = stage * BOARD + r, f"L{layer}.kv"
        return LayerSlots(layer, self._far(card, kv) if s.is_global(layer) else self._near(card, kv), self._near(card, f"L{layer}.kv_history"), self._near(card, f"L{layer}.sum_history"), foreign=True)

    def drafter(self, r: int) -> tuple[torch.Tensor, ...]:
        """Of its five layers, on card r of the last stage."""
        card = (len(self.seats) - 1) * BOARD + r
        return tuple(self._far(card, f"D{i}.kv") if i == m.DRAFT_FAR else self._near(card, f"D{i}.kv") for i in sorted((m.DRAFT_FAR, *m.DRAFT_NEAR)))


@contextmanager
def keeping(b: Begun) -> Iterator[KeptChats]:
    kept = KeptChats(b)
    try:
        yield kept
    finally:
        kept.store.close()
