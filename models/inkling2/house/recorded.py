# SPDX-License-Identifier: Apache-2.0
"""Boards whose launches are recorded graphs, behind the runner: a round is one graph a card (round/whole.py), a chunk of reading a few of them with the copies between the boards beside
(chunk/handover.py). What plain.py does in Python the cards do here by themselves; the runner launches, writes starts and chunks, and reads verdicts, answers and guesses.

What host and cards tell each other lies in one piece of pinned memory (shared.py), and the kernels are given their places in it. On the way up every kernel runs once on every card, launch by
launch: one round without a row, and of every size of chunk one with a single token. Then all counts and flags go back to their beginning and the graphs are recorded.

A cut-down copy may stand with all three stages on one board, for a test. Then they share one queue a card, and `InTurn` keeps the graphs in the same order on all four cards.
"""
from __future__ import annotations

import ctypes as ct
import threading
import time
from collections.abc import Callable, Sequence, Set
from dataclasses import dataclass, replace
from itertools import pairwise
from pathlib import Path

import torch

from drafting.kernels.inkling2_draft.ending import Pinned, Seats
from models.inkling2 import shape as s
from models.inkling2.chunk import whole as chunk
from models.inkling2.chunk.edges import Border, Edge
from models.inkling2.chunk.edges import Tail as Behind
from models.inkling2.chunk.handover import Handover, chunks
from models.inkling2.chunk.plan import Copies, parcels
from models.inkling2.engine import reading, writing
from models.inkling2.engine.bits import DenseBits
from models.inkling2.engine.branch import Branch
from models.inkling2.engine.halves import FEW, Kind
from models.inkling2.engine.kernels import Dense, Faults
from models.inkling2.engine.packs import Held, load_table
from models.inkling2.engine.stage import Stage
from models.inkling2.engine.steps import Step
from models.inkling2.house.kept import KeptChats
from models.inkling2.house.shared import Shared
from models.inkling2.round import whole as rounds
from models.inkling2.round.edges import ROUND_WORDS, STARTS
from models.inkling2.round.graphs import Graphs, step_by_step
from models.inkling2.run.plan import PACES, QUEUES, STAGES, Brief, Marks, Plan, Table
from models.inkling2.run.run import Now, OnCard, Work, address, recorded
from models.inkling2.run.trust import TRUST

I32 = torch.int32
TWO_WORDS = frozenset({"read_edge", "read_move"})  # libraries of reading whose launches say two words when they have waited in vain
LISTED = frozenset[Kind]({"experts", "attention", "first", "out"})  # the halves of a list (engine/halves.py): the kinds that have been right on a real board; all four on board P, 2026-12-26T12:42Z
Go = ct.CFUNCTYPE(ct.c_int, ct.c_void_p, ct.c_void_p)


class Told(Faults):
    """What a launch of this stage says that has waited in vain goes where the runner looks (run/post.h, `status`: a word a card), so that nothing more is launched. The code says which
    library it was (its header). What two libraries say in two words stands beside it and is read when the runner has given up."""

    def __init__(self, status: torch.Tensor, stage: int) -> None:
        super().__init__()
        self._words |= {(stage, r, "any kernel of one word"): status[r : r + 1] for r in range(s.CARDS)}
        self._status = status

    def word(self, c: writing.Site | reading.Site, library: str) -> torch.Tensor:
        return super().word(c, library) if library in TWO_WORDS else self._status[c.card.r : c.card.r + 1]


@dataclass(frozen=True)
class Board:
    """A stage with all its kernels, ready to be launched step by step or to be recorded."""

    stage: Stage
    writing: rounds.Kernels
    round: list[Step]
    edge: Edge
    behind: Behind | None  # stage C: what stands behind the last layer of a chunk
    branch: Branch | None  # stage C: a drafter that has nothing to do in a round is not launched

    def last(self, rows: int) -> list[Step]:
        """What only a prompt's last chunk has."""
        assert self.behind
        return self.behind.last(list(self.stage.chunk_sites(0, rows))[-1])


def drafters(seats: int, longest: int, devices: Sequence[torch.device], kept: KeptChats | None) -> tuple[Seats, ...]:
    """What the drafter keeps of every conversation, on each card of the last stage. Its keys and values belong to a kept chat; the rest lasts as long as a chain."""
    if not kept:
        return tuple(Seats.new(seats, longest, d) for d in devices)
    empty = [Seats.new(seats, 1, d) for d in devices]
    return tuple(replace(one, kv=kept.drafter(r)) for r, one in enumerate(empty))


def through_the_cache(pack: Path) -> list[Path]:
    """What `boards` itself reads for the last stage, through the file cache: drafter, embedding table and head. The loader of the weights does not bring it."""
    return [pack / f"{name}.r{r}" for name in ("draft", "embed", "head") for r in range(s.CARDS)]


def _matrices(stage: Stage, dense: Dense) -> None:
    """Every layer's two in the kernels' form. In a function of its own because a site knows the memory of the files: the last one, held by the name of a loop, kept 0.5 GB of card 3 of stage C until all
    kernels stood, and lean() could not give them back (0.12 to 0.18 GB less than on its neighbours: development run 1, two stage tests)."""
    for four in stage.round_sites(0):
        for c in four:
            dense.matrices(c)
    for card in stage.cards:
        torch.cuda.synchronize(card.device)


def boards(stages: Sequence[Stage], shared: Shared, libs: Path, pack: Path, bits: DenseBits, seats: int, longest: int, kept: KeptChats | None = None, lists: bool = False,
           opened: Set[int] = frozenset()) -> list[Board]:
    """The kernels of all stages in their places, joined to each other and to the host. longest: places of a conversation's memory. kept: whose memory that is, None: the engine's and the
    drafter's own. lists: a round's local layers are launched in lists of halves (engine/halves.py). opened: the stages whose dense matrices stay opened for reading."""
    started, said = shared.room("start").view(I32).view(STARTS, ROUND_WORDS), Pinned(*(shared.room(name) for name in ("verdict", "first", "block", "wish")))
    records = shared.room("chunk").view(I32).view(-1, ct.sizeof(shared.chunk_type) // 4)
    status = shared.room("status").view(I32).view(STAGES, s.CARDS)
    made = []
    for stage in stages:
        stage.faults, dense = Told(status[stage.index], stage.index), Dense(libs, bits)
        devices = tuple(card.device for card in stage.cards)
        assert isinstance(stage.weights, Held)
        _matrices(stage, dense)
        stage.weights.lean()  # before anybody else looks at them, and before a layer's experts need room for a second time to be turned
        read = chunk.kernels(stage, libs, dense, stage.index in opened)  # turns the experts into the kernels' order, too
        tables = tuple(stage.weights.table(r) for r in range(s.CARDS)) if stage.index == 0 else tuple(load_table(pack, r, d) for r, d in enumerate(devices)) if stage.last else ()
        tail = rounds.Tail(drafters(seats, longest, devices, kept), said) if stage.last else None
        placed = {(layer, r): stage.weights.whole(layer, r) for layer in stage.layers for r in range(s.CARDS)}
        write = rounds.kernels(list(stage.round_sites(0)), libs, pack, placed, stage.faults, dense, tables, tail, LISTED if lists else frozenset())
        made.append((stage, devices, read, write, tables))
    made[0][3].hop.starts = started
    largest, ahead = max(stages[0].chunks), made[0][2].moves.places * made[0][2].moves.row
    borders = [Border(stage.layers[0], largest, ahead) for stage in stages[1:]]
    for (*_, before, _), (stage, *_, behind, _) in pairwise(made):
        before.hop.behind = behind.hop.before = before.hop.road(stage.layers[0])
        behind.hop.older = before.hop.before
    for *_, write, _ in made[1:-1]:
        write.hop.alive = shared.room("alive").view(I32)  # C knows by itself which chain lives, B only from the host
    for *_, write, _ in made[:-1]:  # and with lists a round that dies while A or B has it ends at the next half; on C no round of a dead chain begins
        if write.halves:
            write.halves.alive = shared.room("alive").view(I32)
    out = []
    for i, (stage, devices, read, write, tables) in enumerate(made):
        first = next(stage.chunk_sites(0, min(stage.chunks)))
        edge = Edge(libs, first, read.moves, stage.faults, records, largest, borders[i - 1] if i else None, borders[i] if i < len(borders) else None, tables if i == 0 else ())
        behind = Behind(pack, edge, read.attention, write.ending, devices, stage.layers[-1] + 1) if write.ending else None
        for b in stage.rounds:
            b.feature.zero_()  # a cut-down copy never writes most of them, and its drafter reads all (of a chunk: chunk/edges.py, Tail)
        out.append(Board(stage, write, rounds.whole(list(stage.round_sites(0)), write), edge, behind, Branch(libs, devices) if stage.last else None))
    torch.cuda.empty_cache()  # of every card: drafter and head were made there, 0.35 GB of rooms for that lie empty in torch's hands (played after its rules, which gave development run 1's figures to 8 MB)
    return out


def warm(boards: Sequence[Board], shared: Shared) -> None:
    """Every kernel once on every card: one that is loaded while another card waits for it stops both, and nothing can be loaded inside a recording. Then everything is as before the first
    round and the first chunk."""
    copies = {(card.device, i, out): torch.cuda.Stream(card.device) for i, b in enumerate(boards) for card in b.stage.cards for out in (False, True)}

    def cross(i: int, rows: int, out: bool) -> None:
        edge = boards[i].edge
        for site in next(boards[i].stage.chunk_sites(0, rows)):
            for parcel in parcels(boards[i if out else i - 1].stage.layers):
                edge.lib.call("inkling2_read_copy", copies[site.card.device, i, out], edge.copy(site, Copies(out, parcel)))
        for queue in copies.values():
            queue.synchronize()

    shared.write_start(1)
    for b in boards:
        step_by_step(b.round)
        b.stage.faults.look()
    for number, rows in enumerate(boards[0].stage.chunks, 1):
        shared.write_chunk(number, [0])
        for i, b in enumerate(boards):
            if i:
                cross(i, rows, out=False)
            step_by_step(chunk.whole(b.stage, rows, b.edge, b.behind))
            if b.behind:
                step_by_step(b.last(rows))
            else:
                cross(i, rows, out=True)
            b.stage.faults.look()
    for b in boards:
        b.writing.forget()
        b.edge.forget()
        for seat in b.writing.tail.seats if b.writing.tail else ():
            seat.now.zero_()
        for card in b.stage.cards:
            torch.cuda.synchronize(card.device)
    shared.memory.zero_()


class InTurn:
    """Three stages on one board, a queue a card for all of them. A stage's four graphs are launched in one go, by its first card's launch, so that the queues of all four cards hold the graphs
    in the same order: a card waits for its neighbours inside a graph. A round of stage A is launched only when the host has written its start, and one of B or C behind the same round of the
    stage before: a launch that waits for something would hold up the one it waits for, which stands behind it."""

    def __init__(self, shared: Shared, devices: Sequence[int], queues: Sequence[int], bind: Callable[[int], int]) -> None:
        """bind: cudaSetDevice."""
        self._shared, self._cards, self._bind = shared, list(zip(devices, queues, strict=True)), bind
        self._news, self._going = threading.Condition(), threading.Lock()
        self._launched = [0] * STAGES  # rounds, a stage
        self._failed = False
        self._kept: list[object] = []  # functions that the runner knows by address only

    def works(self, stage: int, four: Sequence[Work], round_: bool) -> list[Work]:
        """The same launches, as the runner makes them: one card after the other, from the stage's own thread."""
        launches = [(Go(inner.go), inner.self) for inner in four]

        def all_four(_self: int, _queue: int) -> int:
            if round_:
                self._wait(stage)
            with self._going:
                code = next(filter(None, (self._bind(device) or launch(graph, queue) for (device, queue), (launch, graph) in reversed(list(zip(self._cards, launches))))), 0)
            with self._news:
                self._launched[stage] += round_
                self._failed |= bool(code)
                self._news.notify_all()
            return code  # the first card's device is bound again: the runner's thread believes so

        first, rest = Go(all_four), Go(lambda _self, _queue: 0)
        self._kept += [launches, first, rest]
        return [Work(address(first), 0), *[Work(address(rest), 0)] * (s.CARDS - 1)]

    def _wait(self, stage: int) -> None:
        number = self._launched[stage] + 1
        if stage:
            with self._news:
                self._news.wait_for(lambda: self._failed or self._launched[stage - 1] >= number)
            return
        while not self._shared.started(number):  # the runner lets a round that waits go with an empty start when it closes and when it gives up
            time.sleep(20e-6)


class Recorded:
    """The three boards as graphs, as the runner is given them."""

    def __init__(self, boards: Sequence[Board], shared: Shared) -> None:
        self.boards = boards
        cuts, devices = [b.stage.layers for b in boards], [tuple(card.device for card in b.stage.cards) for b in boards]
        self.alone = len({d for four in devices for d in four}) == s.CARDS
        shared_queues = {d: torch.cuda.Stream(d) for d in devices[0]} if self.alone else None
        self.turn = InTurn(shared, [d.index for d in shared_queues], [q.cuda_stream for q in shared_queues.values()], ct.CDLL("libcudart.so.12").cudaSetDevice) if shared_queues else None
        self.cards, self._kept = list[list[OnCard]](), list[object]()
        for i, (b, four) in enumerate(zip(boards, devices)):
            queues = shared_queues or {d: torch.cuda.Stream(d) for d in four}
            round_ = Graphs(b.round, queues=queues, branch=b.branch)
            pieces = chunk.Chunks(b.stage, queues, edge=b.edge, tail=b.behind)
            last = {rows: Graphs(b.last(rows), queues=queues) for rows in b.stage.chunks} if b.behind else {}
            handed = Handover(i, cuts, b.stage, pieces, b.edge, last)
            self._kept += [queues, round_, pieces, last, handed]
            self.cards.append(self._on_cards(i, four, queues, [recorded(round_.exec(r)) for r in range(s.CARDS)], handed))

    def _on_cards(self, stage: int, devices: Sequence[torch.device], queues: dict[torch.device, torch.cuda.Stream], round_: list[Work], handed: Handover) -> list[OnCard]:
        pieces = [[list(work) for work in one] for one in handed.pieces]  # [card][size][piece]
        if self.turn:
            round_ = self.turn.works(stage, round_, round_=True)
            for size, k in ((size, k) for size, one in enumerate(pieces[0]) for k, w in enumerate(one) if w and w.go == recorded(0).go):
                for r, w in enumerate(self.turn.works(stage, [pieces[r][size][k] for r in range(s.CARDS)], round_=False)):  # type: ignore[misc]
                    pieces[r][size][k] = w
        out = []
        for r, d in enumerate(devices):
            beside = [torch.cuda.Stream(d) for _ in range(QUEUES - 1)]
            self._kept.append(beside)
            out.append(OnCard(d.index, (queues[d].cuda_stream, *(q.cuda_stream for q in beside)), round_[r], tuple(map(tuple, pieces[r]))))  # type: ignore[arg-type]
        return out

    def trouble(self) -> BaseException | None:
        """What the launches have said, more exactly than the runner knows it."""
        try:
            for b in self.boards:
                b.stage.faults.look()
        except RuntimeError as why:
            return why
        return None


# MEASURED 2026-12-26 in the first run on twelve cards (development run 1, version 1), behind 61,440 tokens, out of the runner's diary: one and three rows. Stage C here with the head in two steps, 0.23 less (ESTIMATE). Two rows and
# four to eight: ESTIMATE, by how many experts so many rows pick; none: as measured on one board. Behind 1,024 / 127,642 / 251,893 tokens one row took 2.30 / 2.68 / 3.08 on A, 2.35 / 3.02 / 3.67 on B.
ROUND_MS = ((0.49, 2.48, 3.12, 3.68, 4.17, 4.64, 5.08, 5.50, 5.89), (0.54, 2.67, 3.29, 3.83, 4.31, 4.76, 5.18, 5.59, 5.97), (0.55, 2.33, 2.82, 3.24, 3.61, 3.97, 4.30, 4.62, 4.92))
DRAFT_MS = 0.9  # from the verdict that ends a chain to the next block of guesses: 1.65 MEASURED there; with its layers in one launch and the head in two steps 0.91 to 0.93 behind 1,000 tokens (boards P and X,
# 2026-12-26 12:48Z), and 0.32 more behind 130,000 (replay on one V100 at 11:20Z)
# MEASURED 2026-12-26 in the full runs development run 2, development run 3 and the short prompt test (some 190 prompts of 60 to 420,000 tokens that were read while nothing else ran), out of the runner's diary: rows of the chunk, ms of a local layer, of a
# global one without its work on pairs of a row and a token before it, fitted to `cut`'s own reckoning of three boards. A chunk runs in the next larger recorded size, and the settles and the near attention go over that
# size's full rows: so a row more than 64, 256, 512, 1,024 or 2,048 costs a step (9 ms on board A behind 512, 7 behind 1,024), and with a smooth table 4,182 tokens went as eight chunks of 523 rows. Where no prompt says
# anything (behind 2,048, between 65 and 250) we use the estimated launch times. Every one of those prompts took .92 to 1.07 times what this says; one of 872 rows a chunk took as long as another of 960: the text counts too.
READ_MS = ((64, 1.14, 1.29), (65, 1.55, 1.66), (256, 2.31, 2.38), (257, 2.58, 2.66), (512, 3.11, 3.24), (513, 3.62, 3.78), (1024, 5.08, 5.24), (1025, 5.49, 5.71), (2048, 8.66, 8.97), (2049, 9.92, 10.39), (4096, 16.36, 16.05))
FAR_MS = 0.115  # of a global layer, a million pairs of a row and a token before it: .138 MEASURED there, times .83 for read's quicker loop (12.0 ms a launch for 14.3 on one V100, 877 rows behind 126,976 tokens): ESTIMATE


def seats_of(last: Board) -> Now:
    """Where stage C keeps what it knows of its seats (inkling2_draft.h, InkNow), for the runner."""
    assert last.writing.ending and last.writing.tail
    record = last.writing.ending.draft.structs["InkNow"]
    chain, count, temperature, top_p, min_p, top_k, seed = (getattr(record, name).offset for name in ("chain", "count", "temperature", "top_p", "min_p", "top_k", "seed"))
    return Now(tuple(seat.now.data_ptr() for seat in last.writing.tail.seats), ct.sizeof(record), (chain, count, temperature, top_p, min_p, top_k, seed, seed + 4))


def plan(stages: Sequence[Stage], seats: int, at_once: int, longest: int, patience: float, marks: Marks | None = None, lists: bool = False, brief: int = 0) -> Plan:
    cuts = [stage.layers for stage in stages]
    near = tuple((rows, tuple(round(sum(far if s.is_global(layer) else local for layer in layers), 2) for layers in cuts)) for rows, local, far in READ_MS)
    table = Table(ROUND_MS, DRAFT_MS, near, tuple(FAR_MS * sum(map(s.is_global, layers)) for layers in cuts), TRUST, PACES)  # type: ignore[arg-type]
    short = Brief(brief, FEW) if brief else None
    if lists and (most := max(max(p.first, p.later) for p in table.pace)) > FEW:  # rows.h, next_rows: no round is ever longer
        raise ValueError(f"with lists a round has at most {FEW} rows; this pace sends {most}")
    return Plan(seats, at_once, longest, chunks(tuple(stages[0].chunks), cuts), table, patience, marks, brief=short)
