# SPDX-License-Identifier: Apache-2.0
"""Puts the model up on its cards: room, weights, three boards of launches (recorded.py, or plain.py), and what it has to say before anybody else is served."""
from __future__ import annotations

from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass

import torch

from models.inkling2 import shape as s
from models.inkling2.engine.engine import Engine
from models.inkling2.engine.weights import Weights
from models.inkling2.house import recorded
from models.inkling2.house.ahead import read_ahead
from models.inkling2.house.first_words import FirstWords
from models.inkling2.house.kept import LIBRARY, KeptChats, begun, keeping
from models.inkling2.house.order import Order, say
from models.inkling2.house.plain import Plain, bring, engines, header, plan, weights_of
from models.inkling2.house.product import RUNNER, Product
from models.inkling2.house.run import Stages
from models.inkling2.house.shared import Shared
from models.inkling2.run.plan import Marks
from models.inkling2.run.run import A_CARD, A_STAGE, Calls, Threads, opened

PINNING = 300.0  # seconds for the store's host memory: 24 GiB took 63 of them on a machine whose memory was full of files (MEASURED 2026-12-26 08:02Z), 5 are usual
CONTEXT = 30.0  # seconds a card's first use may take, one card after the other: 0.6 to 1.2 are usual, 9 to 11 were MEASURED on four cards three times (2026-12-26)


@contextmanager
def files(p: Product) -> Iterator[None]:
    """What is to be opened later is there: asked before anything that takes long."""
    if gone := p.missing():
        raise FileNotFoundError(f"{len(gone)} files are not there or not whole: {', '.join(gone[:4])}")
    opened(p.libs / RUNNER)
    yield


@contextmanager
def room(p: Product) -> Iterator[None]:
    """Nobody else's memory stands where the weights are to go. The cards are used for the first time here, all at the same time."""
    missing, turning = [], s.ExpertPack().bytes if p.recorded else 0  # one layer's experts, while they are turned
    devices = sorted(p.devices().items())  # none where the weights are fetched when they are needed
    with ThreadPoolExecutor() as pool:
        frees = pool.map(lambda one: torch.cuda.mem_get_info(one[0])[0], devices)
    for (number, d), free in zip(devices, frees, strict=True):
        if free < d.packs + max(d.standing + d.chats, turning):
            missing.append(f"device {number} has {free / 1e9:.1f} GB free, its weights take {d.packs / 1e9:.1f}, what stands beside them {d.standing / 1e9:.1f}, conversations {d.chats / 1e9:.1f}, turning the experts {turning / 1e9:.1f}")
    if missing:
        raise MemoryError("; ".join(missing))
    yield


@dataclass(frozen=True)
class Made:
    engines: tuple[Engine, ...]  # one a stage
    kept: KeptChats | None


@contextmanager
def laid(p: Product) -> Iterator[tuple[Weights, ...]]:
    yield weights_of(p.wanted)


@contextmanager
def loaded(p: Product, weights: tuple[Weights, ...]) -> Iterator[None]:
    bring(p.wanted, weights, turned=p.recorded)
    yield


@contextmanager
def standing(p: Product, weights: tuple[Weights, ...], kept: KeptChats | None) -> Iterator[tuple[Engine, ...]]:
    made = engines(p.wanted, weights, p.talks.seats, p.cap, p.talks.chunks[0], kept)
    devices = sorted({c.device.index for e in made for c in e.stages[0].cards})
    say("GB free on each device: " + " ".join(f"{torch.cuda.mem_get_info(d)[0] / 1e9:.1f}" for d in devices))
    try:
        yield made
    finally:  # nothing of ours runs on a card any more
        for device in devices:
            torch.cuda.synchronize(device)


def weights(p: Product, order: Order) -> Made:
    """The weights before everything else on the cards: while their experts are turned they need more room than afterwards. The store's memory on the host is pinned while they are read, and not before they have
    their room: whoever wants memory on a card waits until the driver has pinned all that it was asked for (MEASURED on twelve cards, 2026-12-26: 58.7 s for the first stage's room beside 96 GiB)."""
    order.up("files", files(p))
    order.up("room on the cards", room(p), seconds=CONTEXT * len({d for board in p.wanted.cut.cards for d in board}))
    held = order.up("room for the weights", laid(p))
    host = order.up("the kept chats' host memory, begun", begun(p.libs / LIBRARY, p.wanted.cut, p.kept, p.conversations())) if p.kept else None
    if p.recorded:
        order.up("the last board's files, read ahead", read_ahead(recorded.through_the_cache(p.wanted.pack)))
    order.up("weights", loaded(p, held), seconds=p.loading)
    kept = order.up("store of kept chats", keeping(host), seconds=PINNING) if host else None
    return Made(order.up("buffers", standing(p, held, kept)), kept)


def boards(p: Product, made: Made) -> Stages:
    t, first, kept = p.talks, FirstWords.of(p.wanted.cut, p.first_words), made.kept
    marks, keeper = (Marks(), kept.store.keeper) if kept else (None, None)
    shared = Shared(header(p.libs), t.seats)
    if p.recorded:
        stages = tuple(engine.stages[0] for engine in made.engines)
        ready = recorded.boards(stages, shared, p.libs, p.wanted.pack, p.wanted.bits, t.seats, p.cap, kept, p.lists, p.opened)
        say("every kernel stands in its place")
        recorded.warm(ready, shared)
        say("every kernel has run once on every card")
        graphs = recorded.Recorded(ready, shared)
        say("every launch is recorded")
        say(f"GB free on each device: {' '.join(f'{torch.cuda.mem_get_info(d)[0] / 1e9:.2f}' for d in sorted(p.weights()))}; reckoned before the start: {p.free()}")
        threads = Threads(A_STAGE if graphs.alone else A_CARD, p.core.decides)
        what = recorded.plan(stages, t.seats, t.at_once, t.longest, t.patience, marks, p.lists, p.brief)
        return Stages(p.libs / RUNNER, what, shared.post, graphs.cards, Calls.of_torch(), threads, graphs.trouble, first, keeper, recorded.seats_of(ready[-1]))
    plain = Plain(made.engines, shared, t.seats, t.chunks, t.patience, kept is not None)
    what = plan(t.seats, t.at_once, t.longest, t.chunks, t.patience, marks)
    return Stages(p.libs / RUNNER, what, shared.post, plain.cards, Calls.of_torch(), Threads(A_STAGE, p.core.decides), lambda: plain.trouble.first, first, keeper)
