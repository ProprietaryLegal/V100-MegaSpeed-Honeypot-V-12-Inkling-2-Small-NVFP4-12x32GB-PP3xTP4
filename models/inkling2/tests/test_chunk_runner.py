# SPDX-License-Identifier: Apache-2.0
"""The runner itself (runner.cpp, its threads and its pinned memory) with the real list of a chunk's pieces, 17, 16 and 15 layers in six sizes, on twelve cards that are played here. No card.

A queue of a card is a list, and one thread goes through all 36 of them in an order that is thrown: a piece touches the buffers that test_chunk_plan.py knows, a mark is written where the runner
looks for it. So the runner has to keep to the needs by what it reads in the memory, and must not stand still. Its library: models/inkling2/build.py --tests inkling2_run
"""
from __future__ import annotations

import ctypes as ct
import random
import threading
import time

import numpy as np
import pytest

from models.inkling2 import shape as s
from models.inkling2.build import built
from models.inkling2.chunk.plan import LAYERS_OF_A_PIECE, Copies, Last, Layers, What, pieces
from models.inkling2.run.plan import QUEUES, STAGES, Pace, Piece, Plan, Table
from models.inkling2.run.run import Broken, Calls, OnCard, Post, Runner, Threads, Work, address
from models.inkling2.run.trust import Trust
from models.inkling2.talk import End, Sampling, Turn
from models.inkling2.tests.test_chunk_plan import STAGES as LAYERS
from models.inkling2.tests.test_chunk_plan import Boards, touches

GO, MARK, BIND = ct.CFUNCTYPE(ct.c_int, ct.c_void_p, ct.c_void_p), ct.CFUNCTYPE(ct.c_int, ct.c_void_p, ct.c_ulonglong, ct.c_uint32, ct.c_uint), ct.CFUNCTYPE(ct.c_int, ct.c_int)
RINGS = {"start": 64 * 64, "verdict": 64 * 64, "first": 8 * 64, "block": 4 * 80, "chunk": 8 * (64 + 32 + 4 * 4096), "status": 12 * 4, "mark": STAGES * QUEUES * s.CARDS * 64, "alive": 4 * 4, "wish": 4 * 8}


class World:
    """Twelve cards. A piece's address is its place in `works`."""

    def __init__(self, seed: int, forgets: int | None = None) -> None:
        """forgets: the runner is given a list in which the pieces with this name wait for nothing."""
        self.rnd, self.lists = random.Random(seed), {rows: pieces(rows, LAYERS) for rows in LAYERS_OF_A_PIECE}
        if forgets is not None:
            self.lists = {rows: [(Piece(p.stage, p.queue, p.name, () if p.name == forgets else p.needs, p.last_only), w) for p, w in listed] for rows, listed in self.lists.items()}
        self.memory = {name: np.zeros(size + 64, np.uint8) for name, size in RINGS.items()}
        self.at = {name: m.ctypes.data + -m.ctypes.data % 64 for name, m in self.memory.items()}
        self.works: list[tuple[int, int, int, Piece, What]] = [(0, 0, 0, Piece(0, 0), Last())]  # stage, card, rows; the first one is nobody's: 0 is no address
        self.lines: list[list] = [[] for _ in range(STAGES * s.CARDS * QUEUES + 1)]
        self.boards = [Boards() for _ in range(s.CARDS)]
        self.count: dict[tuple[int, int, int], int] = {}  # by stage, card and queue: the chunk they work on
        self.sizes: dict[int, int] = {}
        self.lock, self.stop, self.fault, self.ran = threading.Lock(), False, "", 0
        self.calls = (BIND(lambda device: 0), GO(self.go), MARK(self.mark))
        self.thread = threading.Thread(target=self.turn)

    def cards(self) -> list[list[OnCard]]:
        def on(stage: int, card: int) -> OnCard:
            go, listed = address(self.calls[1]), []
            for rows, pieces_ in self.lists.items():
                mine: list[Work | None] = []
                for piece, what in pieces_:
                    if piece.stage != stage:
                        mine.append(None)
                        continue
                    self.works.append((stage, card, rows, piece, what))
                    mine.append(Work(go, len(self.works) - 1))
                listed.append(tuple(mine))
            return OnCard(stage * s.CARDS + card, tuple(1 + (stage * s.CARDS + card) * QUEUES + q for q in range(QUEUES)), Work(go, 0), tuple(listed))

        return [[on(stage, card) for card in range(s.CARDS)] for stage in range(STAGES)]

    # what the runner calls, from its threads

    def go(self, work: int, queue: int) -> int:
        with self.lock:
            self.lines[queue].append(work)
        return 0

    def mark(self, queue: int, at: int, value: int, _flags: int) -> int:
        with self.lock:
            self.lines[queue].append((at, value))
        return 0

    # the cards

    def turn(self) -> None:
        running: dict[int, tuple[int, int, int, Piece, What, int]] = {}
        while not self.stop:
            with self.lock:
                may = [q for q, line in enumerate(self.lines) if line or q in running]
            if not may:
                time.sleep(1e-5)
                continue
            q = self.rnd.choice(may)
            try:
                if q in running:
                    self.end(*running.pop(q))
                    continue
                with self.lock:
                    work = self.lines[q].pop(0)
                if isinstance(work, tuple):
                    ct.c_uint32.from_address(work[0]).value = work[1]
                else:
                    running[q] = self.begin(*self.works[work])
            except AssertionError as error:
                self.fault = str(error)
                return

    def head(self, chunk: int) -> np.ndarray:
        return np.ctypeslib.as_array((ct.c_int32 * 16).from_address(self.at["chunk"] + chunk % 8 * (64 + 32 + 4 * 4096)))

    def begin(self, stage: int, card: int, rows: int, piece: Piece, what: What) -> tuple[int, int, int, Piece, What, int]:
        key = (stage, card, piece.queue)
        first = what == Layers(0) or (isinstance(what, Copies) and not what.parcel.number)  # a card counts the chunks itself, in each queue
        n = self.count[key] = self.count.get(key, 0) + bool(first)
        head = self.head(n)
        assert head[0] == n and head[3] <= rows, f"chunk {n} was not written when stage {stage} took it"
        reads, writes, _ = touches(piece, what, rows, n)
        self.boards[card].begin(reads, writes, n)
        return stage, card, rows, piece, what, n

    def end(self, stage: int, card: int, rows: int, piece: Piece, what: What, n: int) -> None:
        reads, _, leaves = touches(piece, what, rows, n)
        self.boards[card].end(reads, leaves, n)
        self.ran += 1
        self.sizes[n] = rows
        if isinstance(what, Last) and card == 0:
            head, answer = self.head(n), np.ctypeslib.as_array((ct.c_int32 * 16).from_address(self.at["first"] + n % 8 * 64))
            answer[1:] = [head[1], head[12], 1, 1000 + head[2] + head[3], *[0] * 7, 1000 + head[2] + head[3], 0, 0, 0]
            ct.c_uint32.from_address(self.at["first"] + n % 8 * 64).value = n


def table() -> Table:
    """A stage takes 1 ms and 4 us a row, so that short texts and the ends of long ones find the small sizes."""
    pace = Pace(1, 1, False, False, False, 1.0, 0.0, 0.0, 0)
    return Table(((0.0, *(1.0,) * 8),) * 3, 1.0, ((1, (1.0,) * 3), (4096, (17.0,) * 3)), (0.0,) * 3, Trust.as_it_says(), (pace,) * 4)


def read(world: World, lengths: list[int], patience_s: float = 20.0) -> dict[str, tuple[int, ...]]:
    """Turns with prompts of these lengths at once; the answer is one word."""
    plan = Plan(4, 4, 300_000, tuple((rows, [p for p, _ in listed]) for rows, listed in world.lists.items()), table(), patience_s)
    calls = Calls(address(world.calls[0]), address(world.calls[2]))
    words: dict[str, tuple[int, ...]] = {}
    world.thread.start()
    try:
        with Runner(built("inkling2_run"), plan, Post(**world.at), world.cards(), calls, Threads()) as desk:
            for i, length in enumerate(lengths):
                prompt = np.arange(length, dtype=np.int32)
                prompt.flags.writeable = False
                desk.submit(Turn(f"t{i}", prompt, Sampling(0.0, 1.0, 0, 0.0, i), frozenset(), 1))
            until = time.monotonic() + 30
            while len(words) < len(lengths) and not world.fault and time.monotonic() < until:
                for w in desk.words(0.05):
                    if w.tokens:
                        words[w.name] = w.tokens
                    assert w.end in (None, End.LENGTH)
            if world.fault:
                raise AssertionError(world.fault)
    finally:
        world.stop = True
        world.thread.join()
    return words


@pytest.mark.parametrize("seed", range(4))
def test_every_text_goes_through_the_three_boards(seed: int) -> None:
    rnd, world = random.Random(seed), World(seed)
    lengths = [rnd.choice((1, 40, 300, 3000, 9000)) + rnd.randrange(30) for _ in range(4)]
    assert read(world, lengths) == {f"t{i}": (1000 + length,) for i, length in enumerate(lengths)}
    whole = [len(world.lists[rows]) - 1 for rows in world.sizes.values()]
    assert world.ran == s.CARDS * (sum(whole) + len(lengths)) and len(set(world.sizes.values())) > 1


def test_a_list_that_forgets_what_it_waits_for_is_found() -> None:
    """The first piece of board A does not wait until the state of the chunk before has left."""
    with pytest.raises((AssertionError, Broken)):
        for seed in range(6):
            read(World(seed, forgets=0), [9000, 9000, 3000])
