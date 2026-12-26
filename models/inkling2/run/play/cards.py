# SPDX-License-Identifier: Apache-2.0
"""The same scenes in real time: the runner itself (run.py) on the stages of stages.h, carried by threads (libinkling2_run_threads.so) or by kernels in real queues
(libinkling2_run_cards.so)."""
from __future__ import annotations

import ctypes as ct
import heapq
import itertools
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import astuple, dataclass
from pathlib import Path

import numpy as np

from models.inkling2 import shape as s
from models.inkling2.run.plan import QUEUES, SIZES, STAGES, Plan
from models.inkling2.run.play.clockwork import GUESSES, Keeping, Played, SceneTurn, Way
from models.inkling2.run.run import Broken, Calls, Keeper, Now, OnCard, Post, PostC, Runner, Threads, Work
from models.inkling2.talk import Sampling, Turn, Words

STAMPS, KERNEL_WAITS_US, HERE = 65536, 4_000_000, 4  # stages.h


class AllC(ct.Structure):
    _fields_ = [("card", ct.c_void_p), ("ring", ct.c_void_p), ("now", ct.c_void_p), ("text", ct.c_void_p), ("from_", ct.c_void_p), ("to", ct.c_void_p), ("word", ct.c_void_p), ("heap_from", ct.c_void_p),
                ("heap_to", ct.c_void_p), ("post", PostC), ("status", ct.c_void_p), ("begin", ct.c_void_p), ("end", ct.c_void_p), ("seats", ct.c_int32), ("longest", ct.c_int32),
                ("stage", ct.c_int32), ("size", ct.c_int32), ("speaks", ct.c_int32), ("rail", ct.c_int32)]


class NowC(ct.Structure):  # toy.h, struct Now
    _fields_ = [("chain", ct.c_uint32), ("seed", ct.c_uint32), ("block_for", ct.c_int32), ("block", ct.c_int32 * GUESSES), ("ring", ct.c_uint32 * s.HISTORY * STAGES)]


class PlayCardC(ct.Structure):
    _fields_ = [("device", ct.c_int32), ("stage", ct.c_int32), ("rail", ct.c_int32), ("nodes", ct.c_int32), ("all", AllC), ("queue", ct.c_void_p * QUEUES), ("round", ct.c_void_p),
                ("piece", ct.c_void_p * HERE * SIZES)]


class PlayPostC(ct.Structure):
    _fields_ = [("post", PostC), ("landing", ct.c_void_p), ("heap", ct.c_void_p), ("stamp", ct.POINTER(ct.c_uint64)), ("word", ct.c_void_p), ("seats", ct.c_int32), ("longest", ct.c_int32)]


class PainsC(ct.Structure):
    _fields_ = [("round_ns", ct.c_uint32 * (s.ROWS + 1)), ("draft_ns", ct.c_uint32), ("piece_ns", ct.c_uint32 * SIZES), ("often", ct.c_float * GUESSES), ("silent", ct.c_uint32),
                ("lost", ct.c_uint32), ("lost_chunk", ct.c_uint32), ("limit_us", ct.c_uint32)]


class RoomsC(ct.Structure):
    _fields_ = [("row", ct.c_int32), ("rows", ct.c_int32), ("asides", ct.c_int32), ("lot", ct.c_uint32)]


class CallsC(ct.Structure):
    _fields_ = [("bind", ct.c_void_p), ("go", ct.c_void_p), ("mark", ct.c_void_p)]


@dataclass(frozen=True)
class Silent:
    """A card that says nothing after its work on this round: not to the next board, nor to the host."""

    stage: int
    card: int
    step: int


@dataclass(frozen=True)
class Lost:
    """Stage C's first card has waited in vain in this round, or behind this chunk. It says so and lets go, and the host hears all the same what was made of nothing: a wrong word."""

    step: int = 0
    chunk: int = 0


@dataclass(frozen=True)
class Real:
    """A scene as it went in real time."""

    played: Played  # the runner's diary, the turns by their place in the scene
    words: list[tuple[int, Words]]  # what came out at the front end, by turn
    broken: str  # the runner's fault; empty: none
    begin: np.ndarray  # [stage][step] when card 0 of the stage saw the round, its own nanoseconds; 0: never
    end: np.ndarray  # [stage][step] when the round's state, on stage C its verdict, left


class Stand:
    """Twelve cards with their queues, graphs and pinned memory, set up once and cleared before every scene."""

    def __init__(self, runner: Path, stages: Path, devices: Sequence[Sequence[int]] = ((0,) * 4,) * 3, seats: int = 6, longest: int = 1000, nodes: int = 130) -> None:
        self.runner, self.lib = runner, ct.CDLL(str(stages))
        if [self.lib.play_bytes(i) for i in range(4)] != [ct.sizeof(x) for x in (PlayCardC, PlayPostC, PainsC, NowC)]:
            raise RuntimeError(f"{stages} was built from another source than cards.py")
        self.seats, self.longest = seats, longest
        self.post, self.cards, calls = PlayPostC(), (PlayCardC * (STAGES * s.CARDS))(), CallsC()
        self._ok(self.lib.play_post(seats, longest + 4 * s.ROWS, ct.byref(self.post)))
        for i, c in enumerate(self.cards):
            c.stage, c.rail = divmod(i, s.CARDS)
            c.device, c.nodes = devices[c.stage][c.rail], nodes
            self._ok(self.lib.play_card(ct.byref(c), ct.byref(self.post)))
        self.lib.play_calls(ct.byref(calls))
        self.go, self.calls = calls.go, Calls(calls.bind, calls.mark)
        self._clear([PainsC(limit_us=KERNEL_WAITS_US)] * len(self.cards))
        self._ok(self.lib.play_warm(self.cards, len(self.cards), ct.byref(self.post)))

    @staticmethod
    def _ok(code: int) -> None:
        if code:
            raise RuntimeError(f"the stand does not work: {code}")

    def _clear(self, pains: Sequence[PainsC]) -> None:
        self._ok(self.lib.play_clear(self.cards, len(self.cards), ct.byref(self.post), (PainsC * len(pains))(*pains)))

    @contextmanager
    def keeper(self, plan: Plan, k: Keeping) -> Iterator[Keeper | None]:
        """For a plan that wants marks. Stages that are carried by threads have one, those of kernels have none."""
        if plan.marks is None:
            yield None
            return
        self.lib.keeper_new.restype, self.lib.keeper_free.argtypes = ct.c_void_p, [ct.c_void_p]
        store = self.lib.keeper_new(self.cards, plan.seats, ct.byref(RoomsC(k.row, k.rows, k.asides, k.lot)), ct.c_int64(k.fetch_ns), ct.c_int64(k.save_ns))
        try:
            yield Keeper.of(self.lib, "keeper_", store)
        finally:
            self.lib.keeper_free(store)

    def _on(self, c: PlayCardC, plan: Plan) -> OnCard:
        """The plan's list has nine pieces: take, work, copy on A and B, take, work, choose on C."""
        pieces = tuple(tuple(Work(self.go, c.piece[size][k % 3]) if k // 3 == c.stage else None for k in range(9)) for size in range(len(plan.chunks)))
        return OnCard(c.device, (c.queue[0], c.queue[1], c.queue[2]), Work(self.go, c.round), pieces)

    def now(self) -> Now:
        """The toy keeps a seat's chain and the lower half of its seed."""
        return Now(tuple(c.all.now for c in self.cards if c.stage == STAGES - 1), ct.sizeof(NowC), (NowC.chain.offset, *[None] * 5, NowC.seed.offset, None))

    def given(self, plan: Plan, pains: Sequence[PainsC]) -> tuple[Post, list[list[OnCard]]]:
        """Memory and launches for a runner, cleared."""
        self._clear(pains)
        return Post(*(getattr(self.post.post, field[0]) for field in PostC._fields_)), [[self._on(self.cards[i * s.CARDS + k], plan) for k in range(s.CARDS)] for i in range(STAGES)]

    def play(self, plan: Plan, way: Way, turns: Sequence[SceneTurn], silent: Silent | None = None, limit_us: int = KERNEL_WAITS_US, threads: Threads = Threads(), diary: int = 200_000,
             longest_s: float = 60.0, lost: Lost = Lost()) -> Real:
        if plan.seats > self.seats or plan.longest > self.longest:
            raise ValueError("a larger stand is needed")
        pains = []
        for c in self.cards:
            p = PainsC(draft_ns=int(plan.table.draft_ms * 1e6), limit_us=limit_us)
            p.round_ns[:] = [int(ms * 1e6) for ms in plan.table.round_ms[c.stage]]
            if way.piece_ns is None:
                raise ValueError("these stages take given times, not the table's")
            sizes = way.piece_ns[c.stage][0]
            p.piece_ns[: len(sizes)], p.often[:] = sizes, way.often or [-1.0] * GUESSES
            if silent and (silent.stage, silent.card) == (c.stage, c.rail):
                p.silent = silent.step
            if c.stage == STAGES - 1 and not c.rail:
                p.lost, p.lost_chunk = lost.step, lost.chunk
            pains.append(p)
        post, cards = self.given(plan, pains)
        words: list[tuple[int, Words]] = []
        said: dict[int, list[int]] = {i: [] for i in range(len(turns))}
        texts: dict[int, tuple[int, ...]] = {}
        order: list[int] = []  # the runner's numbers begin at 1
        open_, broken, ends = set(range(len(turns))), "", [-1] * len(turns)
        events: list[tuple[int, int, Callable[[], None]]] = []
        count = itertools.count()

        def come(i: int, base: int) -> None:
            def submit() -> None:
                t = turns[i]
                texts[i] = (() if t.follows is None else texts[t.follows] + tuple(said[t.follows])) + t.prompt
                prompt = np.array(texts[i], np.int32)
                prompt.flags.writeable = False
                order.append(i)
                desk.submit(Turn(f"turn {i}", prompt, Sampling(1.0, 1.0, 0, 0.0, t.seed), frozenset(t.stop), t.longest))
            heapq.heappush(events, (base + turns[i].at_ns, next(count), submit))
            if (cancel := turns[i].cancel_ns) is not None:
                heapq.heappush(events, (base + cancel, next(count), lambda: desk.cancel(f"turn {i}")))

        with self.keeper(plan, way.keeping) as keeper, Runner(self.runner, plan, post, cards, self.calls, threads, diary, keeper, self.now()) as desk:
            t0 = time.monotonic_ns()
            for i, t in enumerate(turns):
                if t.follows is None:
                    come(i, 0)
            try:
                while open_:
                    now = time.monotonic_ns() - t0
                    if now > longest_s * 1e9:
                        broken = f"the scene is not over after {longest_s} s"
                        break
                    while events and events[0][0] <= now:
                        heapq.heappop(events)[2]()
                    for w in desk.words(min(0.05, max(0.0, (events[0][0] - now) / 1e9)) if events else 0.05):
                        i = int(w.name.split()[1])
                        words.append((i, w))
                        said[i] += w.tokens
                        if w.end:
                            open_.discard(i)
                            ends[i] = time.monotonic_ns() - t0
                            for k, t in enumerate(turns):
                                if t.follows == i:
                                    come(k, ends[i])
            except Broken as fault:
                broken = str(fault)
            desk.close()
            self._ok(self.lib.play_drain(self.cards, len(self.cards)))
            log, tally = desk.diary(), desk.tally()
        for e in log:
            e.at -= t0
            if e.turn:
                e.turn = order[e.turn - 1]
        stamps = np.ctypeslib.as_array(self.post.stamp, (STAGES, 2, STAMPS)).copy()
        return Real(Played(log, broken, ends, tally), words, broken, stamps[:, 0], stamps[:, 1])
