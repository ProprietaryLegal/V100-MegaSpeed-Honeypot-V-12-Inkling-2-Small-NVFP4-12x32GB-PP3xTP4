# SPDX-License-Identifier: Apache-2.0
"""Boards whose launches are those of the plain engine (engine/), behind the runner's own protocol: what a recorded graph does by itself, a Python function does here. The words are
right, the times mean nothing. Kernels may stand in the places of single launches (engine/exchange.py).

Every board is an engine that holds one stage. A launch of the runner is four calls, a card each, in the order of the cards, from the board's own thread: the first three do nothing, the
fourth does the work of all four cards and waits for it. So the fourth card's mark, and with it the board's, stands behind the whole work.

What a board has to do, in the words of engine/FRAME.md:

    A   waits for the start of a round, which may come after its launch; an empty one goes through all three boards
    B   takes over from the board before, as from one of four landing places (two for chunks)
    C   compares every row with the guess it was asked about. The first that is another one ends the chain: verdict, then the guesses for the next chain. A round of a chain that is over
        gets an empty verdict and leaves no trace
"""
from __future__ import annotations

import ctypes as ct
import math
import queue
import threading
import time
from collections.abc import Callable, Iterable
from pathlib import Path

import torch

from models.inkling2 import shape as s
from models.inkling2.engine import arith, kernels
from models.inkling2.engine.build import Wanted
from models.inkling2.engine.engine import Conversation, Engine, Rows
from models.inkling2.engine.exchange import exchange
from models.inkling2.engine.handoff import Late, Ledger
from models.inkling2.engine.packs import Fetched, Held
from models.inkling2.engine.slots import Conversations
from models.inkling2.engine.weights import Weights
from models.inkling2.house.shared import ENDS_HERE, YOUR_OWN, Guessed, Head, Judged, Shared
from models.inkling2.pack.load import by_turns, load
from models.inkling2.run.plan import QUEUES, Marks, Pace, Piece, Plan, Table
from models.inkling2.run.run import OnCard, Work, address
from models.inkling2.run.trust import TRUST
from models.inkling2.sampling import choose_on_cards
from models.inkling2.talk import Sampling

A, B, C = range(3)
ROUNDS, CHUNKS = 4, 2  # landing places between two boards (run/desk.h, FRAME.md)
UNKNOWN = -1  # in a board's text: a token whose rows the store of kept chats has brought; only the keeper knows which it is
FAILED = 999  # what a function of ours returns to the runner when it has raised; the exception itself is in `Trouble`
GO = ct.CFUNCTYPE(ct.c_int, ct.c_void_p, ct.c_void_p)
# A chunk is one piece a board, and on board C a second one behind a prompt's last chunk. A landing place is free when the chunk two before has ended on the board behind.
PIECES = (Piece(A, 0, name=A, needs=((B, CHUNKS),)), Piece(B, 0, name=B, needs=((A, 0), (C, CHUNKS))), Piece(C, 0, name=C, needs=((B, 0),)), Piece(C, 0, last_only=True))


class Stopped(Exception):
    """Another board has failed."""


class Trouble:
    """The first thing that went wrong on a board. Whoever waits for another board looks here."""

    def __init__(self) -> None:
        self.first: BaseException | None = None
        self._one = threading.Lock()

    def note(self, why: BaseException) -> None:
        with self._one:
            self.first = self.first or why

    def wait(self, there: Callable[[], bool], what: str, seconds: float) -> None:
        until = time.monotonic() + seconds
        while not there():
            if self.first is not None:
                raise Stopped
            if time.monotonic() > until:
                raise Late(f"{what}: not there after {seconds:.0f} s")
            time.sleep(100e-6)


class Crossing(Ledger):
    """A ledger (engine/handoff.py) whose two ends are at work at the same time, with as many places as the landing between two boards has. For everything that crosses there is a head,
    and for what has live rows a state. queue.Full: something was sent before its place was free."""

    def __init__(self, places: int, trouble: Trouble, seconds: float) -> None:
        super().__init__()
        self._heads: queue.Queue[tuple[Head, Sampling | None]] = queue.Queue(places)
        self._states: queue.Queue[tuple[str, list[list[torch.Tensor]]]] = queue.Queue(places)
        self._trouble, self._seconds = trouble, seconds

    def tell(self, head: Head, how: Sampling | None = None) -> None:
        self._heads.put_nowait((head, how))

    def hear(self, number: int, what: str) -> tuple[Head, Sampling | None]:
        self._trouble.wait(lambda: not self._heads.empty(), f"{what} {number} from the board before", self._seconds)
        head, how = self._heads.get_nowait()
        if head.step != number:
            raise ValueError(f"{what} {head.step} has come, {number} was expected")
        return head, how

    def add(self, what: str, roads: list[list[torch.Tensor]]) -> None:
        self._states.put_nowait((what, [[t.clone() for t in hosts] for hosts in roads]))

    def next(self, what: str) -> list[list[torch.Tensor]]:
        name, roads = self._states.get_nowait()  # it was sent before its head
        if name != what:
            raise ValueError(f"the state of '{name}' has come, '{what}' was expected")
        return roads

    def drop(self) -> None:
        self._states.get_nowait()


class Between:
    """The landing between two boards."""

    def __init__(self, trouble: Trouble, seconds: float) -> None:
        self.rounds, self.chunks = Crossing(ROUNDS, trouble, seconds), Crossing(CHUNKS, trouble, seconds)


class Board:
    """Stage A or B. Its texts are its own: what has gone through it, by slot, a chain's guesses included until others take their places."""

    def __init__(self, engine: Engine, shared: Shared, before: Between | None, behind: Between | None, slots: int, trouble: Trouble, seconds: float, kept: bool) -> None:
        """kept: a store of kept chats may have brought a text's rows. Otherwise they all went through this board."""
        self.engine, self.stage, self.shared, self.before, self.behind = engine, engine.stages[0], shared, before, behind
        self.trouble, self.seconds, self.kept = trouble, seconds, kept
        self.texts = [engine.start(i) for i in range(slots)]
        self.rounds = self.chunks = 0

    def round(self) -> None:
        self.rounds += 1
        head = self._head()
        if head.live:
            self._write(head)
        assert self.behind
        self.behind.rounds.tell(head)

    def chunk(self, rows: int) -> None:
        self.chunks += 1
        head, how = self._text()
        self._read(head, rows)
        assert self.behind
        self.behind.chunks.tell(head, how)

    def _head(self) -> Head:
        if self.before:
            return self.before.rounds.hear(self.rounds, "round")[0]
        self.trouble.wait(lambda: self.shared.started(self.rounds), f"the start of round {self.rounds}", math.inf)  # it may be launched long before (desk.cpp, launch_first)
        return self.shared.start(self.rounds)

    def _text(self) -> tuple[Head, Sampling]:
        if self.before:
            head, how = self.before.chunks.hear(self.chunks, "chunk")
            assert how
            return head, how
        self.trouble.wait(lambda: self.shared.fed(self.chunks), f"the text of chunk {self.chunks}", self.seconds)
        return self.shared.chunk(self.chunks)

    def _at(self, head: Head) -> Conversation:
        """The slot's text up to the place where these rows begin. What stood behind it was guessed wrongly, or belonged to a turn that is over."""
        if not head.pos:
            self.texts[head.slot] = self.engine.start(head.slot)
        text = self.texts[head.slot]
        if head.pos > len(text.tokens) and self.kept:
            text.tokens += [UNKNOWN] * (head.pos - len(text.tokens))
        if head.pos > len(text.tokens):
            raise ValueError(f"stage {self.stage.index}: rows from place {head.pos} on for slot {head.slot}, which holds {len(text.tokens)}")
        del text.tokens[head.pos :]
        return text

    def _write(self, head: Head) -> Conversation:
        text = self._at(head)
        self.engine.between(self.before and self.before.rounds, self.behind and self.behind.rounds)
        self.engine.write(text, list(head.tokens), best=False)
        text.tokens += head.tokens
        return text

    def _read(self, head: Head, rows: int) -> Conversation:
        text = self._at(head)
        self.engine.between(self.before and self.before.chunks, self.behind and self.behind.chunks)
        self.engine.read(text, list(head.tokens), (rows,), Rows.NONE)
        return text


class LastBoard(Board):
    """Stage C: it judges, and guesses in the drafter's place."""

    def __init__(self, engine: Engine, shared: Shared, before: Between, slots: int, trouble: Trouble, seconds: float, kept: bool) -> None:
        super().__init__(engine, shared, before, None, slots, trouble, seconds, kept)
        self.landing = before
        self.alive = [0] * slots  # the chain that lives in each slot
        self.how = [Sampling(0.0, 1.0, 0, 0.0, 0)] * slots
        self.guesses: list[Guessed | None] = [None] * slots  # for the chain that lives there
        self.read_last: tuple[Head, int] | None = None

    def round(self) -> None:
        self.rounds += 1
        head = self._head()
        living = self.alive[head.slot]
        if not head.live or head.chain != living:
            if head.live:
                self.landing.rounds.drop()
            return self.shared.judge(Judged(head.step, head.slot, living))
        text = self._write(head)
        tokens, ends = self._judge(head, logits(self.engine, [b.x[0][: head.live] for b in self.stage.rounds]))
        del text.tokens[head.pos + len(tokens) :]
        self.shared.judge(Judged(head.step, head.slot, living, tokens, ends))
        if ends:
            self._begin(head.slot, living + 1, tokens[-1])

    def _judge(self, head: Head, logits: list[torch.Tensor]) -> tuple[tuple[int, ...], bool]:
        tokens = list[int]()
        for i in range(head.live):
            place = head.pos + i + 1
            tokens.append(choose_on_cards([y[i] for y in logits], self.how[head.slot], place))
            if tokens[-1] != (head.tokens[i + 1] if i + 1 < head.live else self._guess_for(head, place)):
                return tuple(tokens), True
        return tuple(tokens), False

    def _guess_for(self, head: Head, place: int) -> int:
        """What the last live row is asked about."""
        if head.after != YOUR_OWN:
            return head.after
        mine = self.guesses[head.slot]
        i = place - mine.pos - 1 if mine else -1
        return mine.tokens[i] if mine and 0 <= i < len(mine.tokens) else ENDS_HERE

    def chunk(self, rows: int) -> None:
        self.chunks += 1
        head, self.how[head.slot] = self._text()
        self._read(head, rows)
        self.read_last = (head, rows)

    def first(self) -> None:
        """Behind the last chunk of a prompt: the first token of the answer, and guesses for those after it."""
        assert self.read_last
        head, rows = self.read_last
        x = behind_chunk(self.engine, rows, range(head.live - 1, head.live))
        token = choose_on_cards([y[0] for y in logits(self.engine, x)], self.how[head.slot], head.pos + head.live)
        self.shared.answer(Judged(head.step, head.slot, head.chain, (token,), True))
        self._begin(head.slot, head.chain + 1, token)

    def _begin(self, slot: int, chain: int, certain: int) -> None:
        self.alive[slot] = chain
        text = self.texts[slot].tokens
        tokens = followed([*text, certain], s.ROWS - 1)
        self.guesses[slot] = mine = Guessed(chain, slot, len(text), tokens, (0.7,) * len(tokens))
        self.shared.guess(mine)


def logits(engine: Engine, x: list[torch.Tensor]) -> list[torch.Tensor]:
    """x: the head's input, whole on each card of the last stage. Each card's quarter of the vocabulary, FP32."""
    last = engine.stages[-1]
    return [arith.logits(rows.float(), last.weights.end(card.r).head.float()) for card, rows in zip(last.cards, x, strict=True)]


def behind_chunk(engine: Engine, rows: int, wanted: range) -> list[torch.Tensor]:
    """The head's input for some rows of the chunk of `rows` that was read last, whole on each card; every card has made its quarter of them."""
    last, own = engine.stages[-1], rows // s.CARDS
    parts = [b.feature[-1][max(wanted.start - own * r, 0) : max(wanted.stop - own * r, 0)] for r, b in enumerate(last.chunks[rows])]
    return [torch.cat([part.to(card.device) for part in parts]) for card in last.cards]


def followed(text: list[int], most: int) -> tuple[int, ...]:
    """In the drafter's place: what came after the last two tokens where they stood before. Often right in a text that repeats itself, often wrong elsewhere."""
    for at in range(len(text) - 3, -1, -1):
        if text[at] == text[-2] and text[at + 1] == text[-1]:
            return tuple(text[at + 2 : at + 2 + most])
    return ()


class Plain:
    """The three boards, as the runner is given them."""

    def __init__(self, engines: tuple[Engine, ...], shared: Shared, slots: int, sizes: tuple[int, ...], seconds: float, kept: bool = False) -> None:
        self.trouble, self.sizes = Trouble(), sizes
        ab, bc = Between(self.trouble, seconds), Between(self.trouble, seconds)
        first, middle, last = engines
        self.last = LastBoard(last, shared, bc, slots, self.trouble, seconds, kept)
        self.boards = (Board(first, shared, None, ab, slots, self.trouble, seconds, kept), Board(middle, shared, ab, bc, slots, self.trouble, seconds, kept), self.last)
        self._quiet = GO(lambda _self, _queue: 0)
        self._kept: list[object] = []  # functions and queues that the runner knows by address only
        self.cards = [self._on_cards(board) for board in self.boards]

    def _on_cards(self, board: Board) -> list[OnCard]:
        def chunk(rows: int) -> Callable[[], None]:
            return lambda: board.chunk(rows)

        lines = [(torch.cuda.Stream(card.device), torch.cuda.default_stream(card.device)) for card in board.stage.cards]  # the runner's queue of launches, and the one plain torch works in

        def works(job: Callable[[], None]) -> tuple[Work, ...]:
            loud = GO(lambda _self, _queue: self._done(job, lines))
            self._kept.append(loud)
            return (*[Work(address(self._quiet), 0)] * (s.CARDS - 1), Work(address(loud), 0))

        i, rounds = board.stage.index, works(board.round)
        chunks = [[works(chunk(rows)) if p.name == i else works(self.last.first) if p.stage == i else None for p in PIECES] for rows in self.sizes]
        out = []
        for card, (work, _) in zip(board.stage.cards, lines):
            come, leave = (torch.cuda.Stream(card.device) for _ in range(QUEUES - 1))
            self._kept += [work, come, leave]
            pieces = tuple(tuple(w and w[card.r] for w in one) for one in chunks)
            out.append(OnCard(card.device.index, (work.cuda_stream, come.cuda_stream, leave.cuda_stream), rounds[card.r], pieces))
        return out

    def _done(self, job: Callable[[], None], lines: list[tuple[torch.cuda.Stream, torch.cuda.Stream]]) -> int:
        """Called from the runner's thread. Nobody stands above it who could take an exception: the runner gets a number, `run` raises what is noted here. What stands in the runner's queue
        before this launch (a mark of a kept chat) has ended when the work begins, and the work when the next launch goes there."""
        try:
            with torch.no_grad():
                for queue_, _ in lines:
                    queue_.synchronize()
                job()
                for _, plain in lines:
                    plain.synchronize()
        except BaseException as why:
            self.trouble.note(why)
            return FAILED
        return 0


def devices_of(wanted: Wanted) -> tuple[tuple[torch.device, ...], ...]:
    return tuple(tuple(torch.device("cuda", c) for c in board) for board in wanted.cut.cards)


def weights_of(wanted: Wanted) -> tuple[Weights, ...]:
    """Every stage's. Held ones have their room on the cards, and nothing in it before `bring`."""
    devices = devices_of(wanted)
    if not wanted.held:
        return tuple(Fetched(wanted.pack, four[0], wanted.published) for four in devices)  # each reads for one thread
    return tuple(Held(wanted.pack, wanted.cut.layers(i), four, first=i == 0, last=i == len(devices) - 1) for i, four in enumerate(devices))


def bring(wanted: Wanted, weights: tuple[Weights, ...], turned: bool = False) -> None:
    """Reads the packs into the room of held weights. turned: their experts go into the kernels' order at once. While that lasts a card needs room for a layer more, so nothing else is laid there before."""
    held = [w for w in weights if isinstance(w, Held)]
    if held:
        print(load(by_turns(c for h in held for c in h.copies), keep=wanted.keep).text(), flush=True)
    if held and turned:
        assert wanted.libs
        turn = kernels.Experts(wanted.libs, kernels.Faults()).reorder
        for h in held:
            h.reorder(turn)


def engines(wanted: Wanted, weights: tuple[Weights, ...], slots: int, cap: int, largest: int, talks: Conversations | None = None) -> tuple[Engine, ...]:
    """One engine a stage. Their waits have no end of their own: three of them run side by side, and the runner says when something is late. talks: where the conversations' memory is, None:
    each engine makes its own."""
    made = tuple(Engine(wanted.cut, devices_of(wanted), (w,), slots, cap, largest, math.inf, range(i, i + 1), talks, wanted.far_bits == 8) for i, w in enumerate(weights))
    if wanted.write or wanted.read:
        if wanted.libs is None:
            raise ValueError("kernels need the folder of their libraries")
        for engine in made:
            exchange(engine, wanted.write, wanted.read, wanted.libs, wanted.bits)
    return made


def plan(seats: int, at_once: int, longest: int, sizes: Iterable[int], patience: float, marks: Marks | None = None) -> Plan:
    """ESTIMATE, all of these times, and for plain launches they mean nothing: they only have to make the runner send guesses ahead."""
    stage = (0.05, *(1.5 + 0.4 * n for n in range(1, s.ROWS + 1)))
    pace = Pace(first=1, later=3, full=False, hold=False, fill=True, least=0.1, cut=0.0, near=1.0, low=0)
    chunks = tuple((rows, PIECES) for rows in sizes)
    near = tuple((rows, (40.0 * rows / s.CHUNKS[0] + 5.0,) * 3) for rows in sorted(sizes))
    return Plan(seats, at_once, longest, chunks, Table((stage,) * 3, 1.0, near, (0.0,) * 3, TRUST, (pace,) * 4), patience, marks)  # type: ignore[arg-type]


def header(libs: Path) -> str:
    return (libs / "inkling2_abi.h").read_text()
