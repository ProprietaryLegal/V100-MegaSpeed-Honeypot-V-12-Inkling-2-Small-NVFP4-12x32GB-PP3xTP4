# SPDX-License-Identifier: Apache-2.0
"""The engine as the front end sees it (`talk.Desk`). The runner's own threads (runner.cpp) decide, launch and read; Python hands over launches, queues and memory once, then turns,
and fetches words.

    with Runner(library, plan, post, cards) as desk:
        desk.submit(turn)
        for words in desk.words(longest_wait=1.0): ...
"""
from __future__ import annotations

import ctypes as ct
import threading
import weakref
from collections.abc import Sequence
from dataclasses import astuple, dataclass
from pathlib import Path
from types import TracebackType

import numpy as np

from models.inkling2 import shape as s
from models.inkling2.run.diary import Entry
from models.inkling2.run.plan import QUEUES, SIZES, STAGES, AskC, Plan, PlanC, Ways
from models.inkling2.talk import COUNTS, End, Tally, Turn, Words

MOST = 256
ENDS = (None, End.STOP, End.LENGTH, End.CANCELLED)


class Broken(RuntimeError):
    """The engine has stopped for good. The text says what was waited for, on which stage, card and round."""


class WorkC(ct.Structure):
    _fields_ = [("go", ct.c_void_p), ("self", ct.c_void_p)]


class CardC(ct.Structure):
    _fields_ = [("device", ct.c_int32), ("hand", ct.c_int32), ("queue", ct.c_void_p * QUEUES), ("round", WorkC), ("piece", ct.POINTER(WorkC) * SIZES)]


class PostC(ct.Structure):
    _fields_ = [(name, ct.c_void_p) for name in ("start", "verdict", "first", "block", "chunk", "status", "mark", "alive", "wish")]


class KeeperC(ct.Structure):
    _fields_ = [("store", ct.c_void_p), ("takes_marks", ct.c_int32), *((name, ct.c_void_p) for name in ("fetch", "save", "widen", "let_go", "over", "marks", "mark", "snap", "give_way", "fault"))]


class NowC(ct.Structure):
    _fields_ = [("card", ct.c_uint64 * s.CARDS), ("bytes", ct.c_int32), ("at", ct.c_int32 * 8)]


class SetC(ct.Structure):
    _fields_ = [("post", PostC), ("card", CardC * s.CARDS * STAGES), ("now", NowC), ("bind", ct.c_void_p), ("mark", ct.c_void_p), ("hands", ct.c_int32), ("core", ct.c_int32),
                ("hand_core", ct.c_int32 * (STAGES * s.CARDS)), ("diary", ct.c_int32), ("keeper", KeeperC)]


class WordsC(ct.Structure):
    _fields_ = [("turn", ct.c_uint32), ("count", ct.c_int32), ("end", ct.c_int32), ("remembered", ct.c_int32), ("token", ct.c_int32 * s.ROWS)]


@dataclass(frozen=True)
class Post:
    """Addresses in pinned memory, good on the host and on all cards; sizes in post.h. All flags in it are 0 when the runner begins, and the cards have counted no round and no chunk."""

    start: int
    verdict: int
    first: int
    block: int
    chunk: int
    status: int
    mark: int
    alive: int
    wish: int


@dataclass(frozen=True)
class Work:
    """One launch: the address of a function of cudaGraphLaunch's form, int go(void* self, void* queue), 0 for well, and its `self`. A recorded graph is one (`recorded`), a copy between
    two boards (chunk/handover.py) and a stage of plain launches (house/plain.py) bring functions of their own, and all may stand side by side."""

    go: int
    self: int


@dataclass(frozen=True)
class OnCard:
    """What one card of a stage is given to run."""

    device: int
    queues: tuple[int, int, int]  # cudaStream_t: rounds and the pieces of queue 0; copies from the board before; copies to the next one
    round: Work
    pieces: tuple[tuple[Work | None, ...], ...]  # by size and place in the plan's list; None where the piece is another stage's


@dataclass(frozen=True)
class Now:
    """What stage C knows of its seats, on each of its cards: for a plan with `brief`, whose chains the runner makes known there itself. `offsets`: of the eight words chain, count, temperature, top_p, min_p,
    top_k, seed (low, high) in a seat's record; None: not kept there."""

    cards: tuple[int, ...]  # the address of the first seat's
    bytes: int  # from one seat to the next
    offsets: tuple[int | None, ...]

    def c(self) -> NowC:
        if len(self.cards) != s.CARDS or len(self.offsets) != 8 or not self.bytes:
            raise ValueError(f"no such records of seats: {self}")
        return NowC((ct.c_uint64 * s.CARDS)(*self.cards), self.bytes, (ct.c_int32 * 8)(*(-1 if at is None else at for at in self.offsets)))


@dataclass(frozen=True)
class Calls:
    """Addresses of cudaSetDevice and cuStreamWriteValue32, or of functions of the same form."""

    bind: int
    mark: int

    @classmethod
    def of_torch(cls) -> Calls:
        """Of the runtime that torch has loaded: the queues belong to it."""
        return cls(address(ct.CDLL("libcudart.so.12").cudaSetDevice), address(ct.CDLL("libcuda.so.1").cuStreamWriteValue32_v2))


@dataclass(frozen=True)
class Keeper:
    """A store of kept chats: what its functions are given first, and their addresses (keeper.h). It has to outlive the runner."""

    store: int
    fetch: int
    save: int
    widen: int
    let_go: int
    over: int
    marks: int
    mark: int
    snap: int
    give_way: int
    fault: int

    @classmethod
    def of(cls, library: ct.CDLL, prefix: str, store: int) -> Keeper:
        return cls(store, *(address(getattr(library, prefix + name)) for name in ("fetch", "save", "widen", "let_go", "over", "marks", "mark", "snap", "give_way", "fault")))


def address(function: object) -> int:
    at = ct.cast(function, ct.c_void_p).value  # type: ignore[arg-type]
    if not at:
        raise ValueError("a function without an address")
    return at


def recorded(graph: int) -> Work:
    """A cudaGraphExec_t of the runtime that torch has loaded."""
    return Work(address(ct.CDLL("libcudart.so.12").cudaGraphLaunch), graph)


A_STAGE = tuple((stage,) * s.CARDS for stage in range(STAGES))  # one thread launches on a stage's cards, one after the other
A_CARD = tuple(tuple(range(stage * s.CARDS, (stage + 1) * s.CARDS)) for stage in range(STAGES))


@dataclass(frozen=True)
class Threads:
    """`launch[stage][card]`: the number of the thread that launches there, None: the one that decides (a stage's four launches cost it 0.3 to 0.6 ms, and a verdict waits so long). Cores: a
    processor to stay on, -1: any that this process may use. How the one that decides gets one for itself: house/core.py."""

    launch: tuple[tuple[int | None, ...], ...] = A_STAGE
    decide_core: int = -1
    launch_cores: tuple[int, ...] = (-1,) * (STAGES * s.CARDS)

    @property
    def hands(self) -> int:
        """Threads that launch."""
        numbers = {n for stage in self.launch for n in stage if n is not None}
        if [len(stage) for stage in self.launch] != [s.CARDS] * STAGES or numbers != set(range(len(numbers))):
            raise ValueError(f"no such threads: {self.launch}")
        return len(numbers)


def opened(library: Path) -> ct.CDLL:
    """The runner's library, if it fits this file: to be asked before anything that takes long."""
    lib = ct.CDLL(str(library))
    if (lib.ink_run_set_bytes(), lib.ink_run_entry_bytes(), lib.ink_run_plan_bytes(), lib.ink_run_tally_bytes()) != (ct.sizeof(SetC), ct.sizeof(Entry), ct.sizeof(PlanC), 8 * COUNTS):
        raise RuntimeError(f"{library} was built from another source than run.py")
    return lib


class Runner:
    def __init__(self, library: Path, plan: Plan, post: Post, cards: Sequence[Sequence[OnCard]], calls: Calls | None = None, threads: Threads = Threads(), diary: int = 0,
                 keeper: Keeper | None = None, now: Now | None = None) -> None:
        self._lib = lib = opened(library)
        lib.ink_run_said.restype = lib.ink_run_fault.restype = ct.c_char_p
        lib.ink_run_new.argtypes, lib.ink_run_new.restype = [ct.POINTER(PlanC), ct.POINTER(SetC)], ct.c_void_p
        lib.ink_run_submit.argtypes, lib.ink_run_cancel.argtypes = [ct.c_void_p, ct.POINTER(AskC)], [ct.c_void_p, ct.c_uint32]
        lib.ink_run_words.argtypes, lib.ink_run_words.restype = [ct.c_void_p, ct.POINTER(WordsC), ct.c_int32, ct.c_int64], ct.c_int32
        lib.ink_run_fault.argtypes = lib.ink_run_close.argtypes = lib.ink_run_free.argtypes = [ct.c_void_p]
        lib.ink_run_diary.argtypes, lib.ink_run_diary.restype = [ct.c_void_p, ct.POINTER(ct.POINTER(Entry))], ct.c_int64
        lib.ink_run_tally.argtypes, lib.ink_run_tally.restype = [ct.c_void_p, ct.c_void_p], None
        self.longest_chat, self.seats = plan.longest, plan.at_once
        call = calls or Calls.of_torch()
        given = SetC(PostC(*astuple(post)), bind=call.bind, mark=call.mark, hands=threads.hands, core=threads.decide_core, diary=diary)
        given.hand_core[: len(threads.launch_cores)] = threads.launch_cores
        if now:
            given.now = now.c()
        if keeper:
            store, *functions = astuple(keeper)
            given.keeper = KeeperC(store, 1, *functions)
        if [len(stage) for stage in cards] != [s.CARDS] * STAGES:
            raise ValueError("three stages of four cards are wanted")
        for i, stage in enumerate(cards):
            for c, (card, hand) in enumerate(zip(stage, threads.launch[i])):
                to = given.card[i][c]
                to.device, to.hand, to.round = card.device, -1 if hand is None else hand, WorkC(*astuple(card.round))
                to.queue[:] = card.queues
                for size, ((_, pieces), graphs) in enumerate(zip(plan.chunks, card.pieces, strict=True)):
                    if [g is not None for g in graphs] != [p.stage == i for p in pieces]:
                        raise ValueError(f"stage {i}, card {c}, chunk size {size}: the launches do not fit the list of pieces")
                    to.piece[size] = ct.cast((WorkC * len(graphs))(*[WorkC(*astuple(g)) if g else WorkC() for g in graphs]), ct.POINTER(WorkC))
        self._runner = lib.ink_run_new(plan.c(), given)
        if not self._runner:
            raise ValueError(f"the runner does not begin: {lib.ink_run_said().decode()}")
        weakref.finalize(self, lib.ink_run_free, self._runner)
        self._names = threading.Lock()  # guards the three below
        self._number: dict[str, int] = {}
        self._name: dict[int, str] = {}
        self._last = 0
        self._entries = (WordsC * MOST)()
        self._told = False  # somebody has heard of the fault

    def submit(self, turn: Turn) -> None:
        prompt = turn.prompt
        if prompt.size + 1 > self.longest_chat:
            raise ValueError(f"a prompt of {prompt.size} tokens: a conversation has room for {self.longest_chat}, its answer included")
        if prompt.min() < 0 or prompt.max() >= s.TOKENS:
            raise ValueError(f"tokens from {prompt.min()} to {prompt.max()}: the model knows 0 to {s.TOKENS - 1}")
        with self._names:
            if turn.name in self._number:
                raise ValueError(f"turn {turn.name!r} is still being answered")
            self._last = number = self._last % 0xFFFFFFFF + 1
            self._number[turn.name], self._name[number] = number, turn.name
        stop, mark, how = np.fromiter(turn.stop, np.int32, len(turn.stop)), np.array(turn.marks, np.int32), turn.sampling
        tokens = np.ascontiguousarray(prompt)
        ask = AskC(number, tokens.size, turn.longest, stop.size, mark.size, *(some.ctypes.data_as(ct.POINTER(ct.c_int32)) for some in (tokens, stop, mark)),
                   Ways(how.temperature, how.top_p, how.min_p, how.top_k, how.seed))
        if self._lib.ink_run_submit(self._runner, ask):
            raise RuntimeError(self._lib.ink_run_said().decode())

    def cancel(self, name: str) -> None:
        """A turn that has ended meanwhile is left alone: its end is on its way."""
        with self._names:
            number = self._number.get(name)
        if number is not None and self._lib.ink_run_cancel(self._runner, number):
            raise RuntimeError(self._lib.ink_run_said().decode())

    def words(self, longest_wait: float) -> list[Words]:
        """One message a turn, whatever has come since the last call. Raises Broken once everything that was written before the fault has been fetched. One caller at a time."""
        n = self._lib.ink_run_words(self._runner, self._entries, MOST, int(longest_wait * 1e9))
        if n < 0:
            self._told = True
            raise Broken(self._lib.ink_run_fault(self._runner).decode())
        by_turn: dict[int, tuple[list[int], int, int]] = {}
        for e in self._entries[:n]:
            before = by_turn.get(e.turn, ([], 0, 0))[0]
            by_turn[e.turn] = (before + e.token[: e.count], e.end, e.remembered)
        out = []
        with self._names:
            for number, (tokens, end, remembered) in by_turn.items():
                name = self._name[number]
                if end:
                    del self._name[number], self._number[name]
                out.append(Words(name, tuple(tokens), ENDS[end], remembered))
        return out

    def tally(self) -> Tally:
        counts = np.empty(COUNTS, np.int64)
        self._lib.ink_run_tally(self._runner, counts.ctypes.data)
        return Tally.of(counts)

    def diary(self) -> list[Entry]:
        """What happened, as far as the diary was asked to go."""
        first = ct.POINTER(Entry)()
        n = self._lib.ink_run_diary(self._runner, first)
        return [Entry.from_buffer_copy(first[i]) for i in range(n)]

    def close(self) -> None:
        """Every open turn is cancelled, nothing new begins, and what has begun is waited for."""
        self._lib.ink_run_close(self._runner)

    def __enter__(self) -> Runner:
        return self

    def __exit__(self, kind: type[BaseException] | None, error: BaseException | None, trace: TracebackType | None) -> None:
        """A fault that came with the end, when nobody asked for words any more, is raised here."""
        self.close()
        if error is None and not self._told and (why := self._lib.ink_run_fault(self._runner).decode()):
            raise Broken(why)
