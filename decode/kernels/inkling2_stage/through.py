# SPDX-License-Identifier: Apache-2.0
"""Several halves in one launch against the same halves one by one, for one card of a board.

    TREE/decode/kernels/inkling2_stage/through.py SCENE LIBS[@BITS][,LIBS...] ROWS...        [LAPS=30] [CARD=2] [DEVICE=0]

A run of all four cards, launch by launch, comes first: what lies in the four mailboxes before and behind every half is kept. Then card CARD plays alone, all its halves in one
launch or in a launch each. The other three cards' letters lie ready, each half's in a place of its own, and what this card sends goes to places of its own; so both ways start from
the same memory and must leave the same bits, and send the same bits as the run of all four. A scene with a global layer behind its first one has several lists: LIST=0 plays the first of them, which ends
with that layer's wide multiply. A list begins with its first layer's attention, or with the end of it if that layer is a global one, or, with HALVES="experts attention", with its experts.

What must fail: a list in which a letter has a wrong number, and in every half in turn a word that never comes. Times: microseconds by the card's own clock, both ways recorded as graphs, in
turns; with several folders of libraries all of them take turns. They do not show how long four cards wait for each other: that takes a board. SPOIL=0 leaves out what must fail (under a checker the missing word is waited for very long);
LISTS=only leaves out the way with a launch a half. LIBS@8/9, LIBS@11,8/9: with the dense weights in these widths (engine/bits.py), 11 if nothing is said.
Every lap takes the versions in another order, and each is compared with the first one lap by lap: the same folder named twice shows how much of a difference is chance (SHUFFLE=0: always the same
order). HELD=4: then each version also runs launch after launch for so many seconds, three times in turns: so the card stands at its power limit with the clock pushed down, as in the product (development run 2:
180 W and 1,190 to 1,255 MHz on board P while it writes), where a launch that burns less runs faster. HELD=4 BEAT=900: a launch every 900 us and rest in between, so that the card stays under its limit
and every version runs at the same clock: what more watts there are is what more a launch burns. probe/held.py puts the sensors beside the run and these seconds together.

ENDS=200: the list also runs hearing the host's word on its round (stage.h, InkEnds), a way of its own in the turns, so one sees what that costs a round that lives. Then the round is killed: in front of
every half in turn, and so many times at a moment thrown by dice. CARD=0 reads the host's word itself, which this program changes while the launch runs; any other card is told by card 0, whose words
this program writes, early or late. The launch must end without a fault in front of the half it was told, with its letters up to there right and none behind them, every letter that it had to read taken
away, and the next round, that lives, must leave the same bits as always.
"""
from __future__ import annotations

import ctypes
import os
import random
import re
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), os.environ["TREE"]] if "TREE" in os.environ else [str(HERE), str(HERE.parents[2])]
import half as halves  # noqa: E402
import trace as traced  # noqa: E402
from models.inkling2 import shape as s  # noqa: E402
from models.inkling2.engine.bits import DenseBits  # noqa: E402
from models.inkling2.engine.halves import HEADS, TOLD, Half, work  # noqa: E402
from models.inkling2.engine.kernels import queue  # noqa: E402
from models.inkling2.engine.record import Clock, Recorded  # noqa: E402
from models.inkling2.engine.steps import Launches, Step, steps  # noqa: E402
from models.inkling2.engine.writing import AFTER_ATTENTION, AFTER_EXPERTS, BITS, EMPTY, F16, Site  # noqa: E402
from models.inkling2.round import board as b  # noqa: E402
from models.inkling2.round.check import ALL  # noqa: E402
from models.inkling2.round.edges import living  # noqa: E402
from models.inkling2.round.graphs import step_by_step  # noqa: E402
from models.inkling2.round.scene import Scene  # noqa: E402

LAPS, R, LIST = int(os.environ.get("LAPS", "30")), int(os.environ.get("CARD", "2")), int(os.environ.get("LIST", "0"))
SHUFFLE, HELD, BEAT = os.environ.get("SHUFFLE", "1") == "1", float(os.environ.get("HELD", "0")), float(os.environ.get("BEAT", "0"))
ENDS = int(os.environ.get("ENDS", "0"))
TURNS, BATCH = int(os.environ.get("TURNS", "3")), 8  # of the held runs: times that each version comes; launches between two looks at the clock
ALIKE = 0.02  # the most that two libraries' letters may lie apart, relative to a row's length: other widths or another order of adding stay under a hundredth, a missing strip does not
WARM = 0.6  # seconds of work before a time counts: a card that has rested stands at 1,290 MHz and climbs to 1,530 (helper `budget`, 2026-12-26T05:58Z)
FOLDERS = re.compile(r",(?!\d+(?:/\d+)?(?:,|$))")  # a comma between two folders, not the one in 11,8/9
Work = Callable[[], None]


@dataclass
class Kept:
    """What the run of all four has left."""

    start: torch.Tensor  # card R's memory before its first half
    own: dict[str, torch.Tensor]  # and what the settle before it has left there
    mails: list[list[torch.Tensor]]  # [before the first half, behind each][card]
    end: torch.Tensor  # card R's memory behind its last half


def of_all_four(board: b.Board, new: halves.Halves, how: Launches) -> Kept:
    """Launch by launch. A half stands at the place of the first older launch whose work it does, and whatever stands before the first one ends with `start` at the least."""
    own, every = new.settle._card[R], list(steps(how, board.sites))
    names = [(step.layer, step.name) for step in every]
    places = [names.index(work(half)[0]) for half in new.lists[LIST]]
    kept, at = Kept(torch.empty(0), {}, [], torch.empty(0)), iter(range(len(every)))

    def probe(_step: Step) -> None:
        i = next(at)
        if i == places[0] - 1:
            kept.start, kept.own = board.memories[R].base.clone(), {n: own[n].clone() for n in ("scores", "before")}
        if i in (places[0] - 1, *places):
            kept.mails.append([x.mail.clone() for x in board.rounds])
        if i == places[-1]:
            kept.end = board.memories[R].base.clone()

    step_by_step(every, probe)
    return kept


class Own(halves.Letters):
    """Mail of its own for every half to read, and places of its own to send to. `at`: which half is being handed over; each asks where it may send, once, and before that, if it ends the half before it,
    where its letters lie."""

    def __init__(self, run: list[Half], device: torch.device) -> None:
        self.run, self.at = run, 0
        self.inbox, self.sent = (torch.empty(len(run), n, s.ROWS, s.HIDDEN, dtype=F16, device=device) for n in (s.CARDS, s.CARDS - 1))

    def mail(self, c: Site, epoch: int) -> torch.Tensor:
        return self.inbox[self.at]

    def out(self, c: Site, epoch: int) -> list[torch.Tensor]:
        self.at += 1
        return list(self.sent[self.at - 1])

    def fill(self, kept: Kept) -> None:
        """The experts' half reads what an attention has sent, an attention's what experts have sent, one at the head of a launch nothing. (`wide` sends nothing, and in the run of all four nothing lies
        there either: the experts in front of it have emptied those places.)"""
        self.inbox.view(BITS).fill_(EMPTY)
        for (kind, _), box, mails in zip(self.run, self.inbox, kept.mails):
            if kind not in HEADS:
                box.copy_(mails[R][AFTER_ATTENTION if kind == "experts" else AFTER_EXPERTS])
        self.sent.view(BITS).fill_(EMPTY)

    def truth(self, kept: Kept, h: int) -> torch.Tensor:
        """What card R has sent the three others in half h of the run of all four."""
        epoch = AFTER_EXPERTS if self.run[h][0] == "experts" else AFTER_ATTENTION
        return torch.stack([kept.mails[h + 1][r][epoch, R] for r in range(s.CARDS) if r != R])


class Test:
    def __init__(self, board: b.Board, new: halves.Halves, faults: halves.Words) -> None:
        self.board, self.new, self.faults, self.device = board, new, faults, board.devices[R]
        self.list = new.lists[LIST]
        self.halves = [partial(new.half, half, R) for half in self.list]  # each by itself
        self.letters = Own(self.list, self.device)
        self.queue = torch.cuda.Stream(self.device)
        self.foreign = torch.zeros(1 << 24, device=self.device)
        self.first = new._first[self.list[0]]  # of the list's halves among all of the stage's
        self.alive = living(board.slot + 1)  # the host's words: every round lives. Made here, because nothing can be pinned while a graph is recorded

    def one_by_one(self) -> None:
        self.letters.at = 0
        for half in self.halves:
            half()

    def as_one(self) -> None:
        self.letters.at = 0
        self.new.joined(self.list, R)  # as the engine launches them

    def recorded(self, work: Work) -> tuple[Recorded, Clock]:
        clock, first = Clock(self.queue), torch.zeros(1, device=self.device)
        clock.prepare(2)

        def between() -> None:
            first.zero_()  # a mark needs something in front of it
            clock.mark("begin")
            work()
            clock.mark("end")

        self.new.letters = self.letters
        try:
            return Recorded(self.queue, between), clock
        finally:
            self.new.letters = halves.Letters()

    def hearing(self) -> None:
        """In one launch that hears whether its round is dead."""
        self.new.alive = self.alive
        try:
            self.as_one()
        finally:
            self.new.alive = None

    def ready(self, kept: Kept) -> None:
        self.new._told[R].fill_(-1 if R == 0 else 2 * int(self.board.rounds[R].head[0]))  # card 0's words: not there yet, or that the round lives
        self.board.memories[R].base.copy_(kept.start)
        for name, was in kept.own.items():
            self.new.settle._card[R][name].copy_(was)
        self.letters.fill(kept)
        self.foreign.sum()  # what stands above is still in the second cache and has to be written out: the first half would pay for it, 8 to 10 us (helper `early`, cold-1, 2026-12-26T15:38Z)
        torch.cuda.synchronize(self.device)

    def run(self, graph: Recorded) -> None:
        graph.start()
        self.queue.synchronize()

    def left(self) -> dict[str, torch.Tensor]:
        """Everything that a way through the list can have changed, by name."""
        m, own = self.board.memories[R], self.new.settle._card[R]
        buffers = {name: m.base[place.at : place.at + m[name].numel() * place.dtype.itemsize].clone() for name, place in m.plan.places.items()}
        letters = {f"{what} of half {h}": x.clone() for what, box in (("letters", self.letters.sent), ("mail", self.letters.inbox)) for h, x in enumerate(box)}
        return buffers | letters | {name: own[name].clone() for name in ("scores", "before")}

    def against_four(self, kept: Kept, live: int) -> list[str]:
        """Where this card's memory or letters differ from the run of all four."""
        out = [f"letters of half {h}{where(ours, true)}" for h in range(len(self.halves))
               if not same(ours := self.letters.sent[h][:, :live], true := self.letters.truth(kept, h)[:, :live])]
        for name, place in self.board.memories[R].plan.places.items():
            end = place.at + self.board.memories[R][name].numel() * place.dtype.itemsize
            if name not in ("round.mail", "round.x") and not same(self.board.memories[R].base[place.at : end], kept.end[place.at : end]):
                out.append(name)
        return out


def marks(test: Test, kept: Kept, graph: Recorded, live: int, name: str) -> None:
    """A library built with -DTRACE: the time line of the list's last four halves, thousands of ticks from the moment each unit began the first of them. RAW=folder keeps all marks there."""
    count, at, runs = len(test.halves), test.new.lib.bytes("inkling2_stage_marks"), []
    shape = (4, traced.UNITS, traced.WARPS, traced.MARKS)
    room = test.new._room[R][at : at + 4 * traced.UNITS * traced.WARPS * traced.MARKS * 8].view(torch.int64).view(shape)
    for _ in range(LAPS):
        test.ready(kept)
        room.zero_()
        test.run(graph)
        runs.append(room.cpu())
    all_ = torch.stack(runs)
    if raw := os.environ.get("RAW"):
        torch.save({"marks": all_, "halves": count, "rows": live}, Path(raw) / f"{name.replace('/', '_').replace(' ', '-')}-{live}.pt")
    begin = all_[:, (count - 4) & 3, :, 0, 0]
    for h, (kind, layer) in list(enumerate(test.list))[-4:]:
        print(f"   half {h} of 0 to {count - 1}, {kind} of layer {layer}, {live} rows")
        print("\n".join(traced.table(all_[:, h & 3], kind != "experts", begin)), flush=True)


class Again:
    """Launch after launch on one queue, with nothing between them but putting back what a launch changes."""

    PIECE = 1 << 16

    def __init__(self, test: Test, kept: Kept, graph: Recorded, clock: Clock) -> None:
        self.test, self.graph, self.clock = test, graph, clock
        test.ready(kept)
        self.to = [test.board.memories[R].base, test.letters.inbox, *(test.new.settle._card[R][name] for name in kept.own)]
        was = [x.clone() for x in self.to]
        test.run(graph)
        self.moves = [move for now, before in zip(self.to, was) for move in self.changed(now, before)]
        test.ready(kept)

    def changed(self, now: torch.Tensor, was: torch.Tensor) -> list[tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]]:
        """The pieces of a buffer that a launch has written, as they were: (where to, what, which pieces; None: all)."""
        now, was = now.view(-1).view(torch.uint8), was.view(-1).view(torch.uint8)
        whole = now.numel() // self.PIECE * self.PIECE
        to, old = now[:whole].view(-1, self.PIECE), was[:whole].view(-1, self.PIECE)
        at = [(to[i : i + 1024] != old[i : i + 1024]).any(dim=1).nonzero().flatten() + i for i in range(0, len(old), 1024)]
        out: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]] = []
        if at and len(which := torch.cat(at)):
            out.append((to, old[which].clone(), which))
        if whole < now.numel() and not torch.equal(now[whole:], was[whole:]):
            out.append((now[whole:], was[whole:].clone(), None))
        return out

    def go(self) -> None:
        with torch.cuda.stream(self.test.queue):
            for to, was, which in self.moves:
                to.copy_(was) if which is None else to.index_copy_(0, which, was)
        self.graph.start()

    def batch(self) -> tuple[float, int]:
        """The last launch's microseconds, and how many there were."""
        for _ in range(BATCH):
            self.go()
        self.test.queue.synchronize()
        return self.clock.read()[0], BATCH

    def beat(self, at: float) -> tuple[float, int]:
        """One launch at that moment."""
        while time.perf_counter() < at:
            pass
        self.go()
        self.test.queue.synchronize()
        return self.clock.read()[0], 1


def held(versions: list[Version], live: int) -> None:
    ways = [(v, Again(v.test, v.kept, *v.ways["in one launch"])) for v in versions]
    print(f"   a launch puts back {', '.join(str(sum(was.numel() for _, was, _ in again.moves) >> 10) for _, again in ways)} KB", flush=True)
    for turn in range(TURNS):
        for v, again in ways if turn % 2 else ways[::-1]:
            begin, zero, us, count, middle = time.time(), time.perf_counter(), [], 0, 0.0
            while time.time() - begin < HELD:
                if not middle and time.time() - begin > HELD / 4:  # the clock and the watts need some tenths of a second to settle
                    middle, us, count = time.time(), [], 0
                took, n = again.beat(zero := max(zero + BEAT * 1e-6, time.perf_counter())) if BEAT else again.batch()
                us.append(took)
                count += n
            end = time.time()
            v.test.faults.look()
            us.sort()
            print(f"   held: {live} rows, {v.name}: {us[len(us) // 2]:.1f} us, {count} launches from {middle:.2f} to {end:.2f}", flush=True)


def beside(ours: Kept, theirs: Kept, run: list[Half], live: int) -> float:
    """The largest relative difference between what two libraries' runs of all four cards have sent in any half and row. Each library is held against its own run, so a fault that is in all its launches
    shows only here (2026-12-26: a build that multiplied half of the inputs by nothing was called right)."""
    worst = 0.0
    for h, (kind, _) in enumerate(run):
        if kind != "wide":
            epoch = AFTER_EXPERTS if kind == "experts" else AFTER_ATTENTION
            for r in range(s.CARDS):
                others = [q for q in range(s.CARDS) if q != r]
                a, b_ = (kept.mails[h + 1][r][epoch, others, :live].double() for kept in (ours, theirs))
                worst = max(worst, float(((a - b_).norm(dim=-1) / b_.norm(dim=-1)).nan_to_num(torch.inf).max()))
    return worst


def where(a: torch.Tensor, b: torch.Tensor) -> str:
    """Two tensors [cards, rows, channels]: in which rows and channels their bits differ."""
    off = (a.contiguous().view(BITS) != b.contiguous().view(BITS)).any(dim=0)
    rows, channels = off.any(dim=1).nonzero().flatten().tolist(), off.any(dim=0).nonzero().flatten().tolist()
    return f" (rows {rows}, {len(channels)} channels from {channels[0]} to {channels[-1]})"


def differ(a: dict[str, torch.Tensor], b: dict[str, torch.Tensor]) -> list[str]:
    return [name for name in a if not same(a[name], b[name])]


def same(a: torch.Tensor, b: torch.Tensor) -> bool:
    return torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))


def spoiled(test: Test, kept: Kept, graph: Recorded, live: int) -> None:
    """The comparison must see a wrong number, and the kernel a word that never comes: in every half in turn. That launch must end by itself and say what was missing, and nothing that it has sent may
    be wrong. The one behind it must do nothing at all, because places are half full; and once the room is set back all is as before."""
    test.ready(kept)
    test.letters.inbox[2, (R + 1) % s.CARDS, live - 1, 1000] += 1.0
    test.run(graph)
    test.faults.look()
    if not (bad := test.against_four(kept, live)):
        raise SystemExit("a wrong letter was not seen")
    print(f"   must fail: a wrong number in a letter of half 2: {len(bad)} things differ, the first: {bad[0]}")
    true = torch.stack([test.letters.truth(kept, h)[:, :live] for h in range(len(test.halves))]).contiguous().view(BITS)
    for h in (h for h, (kind, _) in enumerate(test.list) if kind not in HEADS):  # those have no letters to wait for
        who, row, at = (R + 1 + h % (s.CARDS - 1)) % s.CARDS, h % live, (77 + 397 * h) % s.HIDDEN
        test.ready(kept)
        test.letters.inbox.view(BITS)[h, who, row, at] = EMPTY
        begin = time.monotonic()
        test.run(graph)
        took, why, sent = time.monotonic() - begin, given_up(test.faults), test.letters.sent[:, :, :live].contiguous().view(BITS)
        lies = int(((sent != EMPTY) & (sent != true)).sum())
        test.ready(kept)
        test.run(graph)
        next_why, noise = given_up(test.faults), int((test.letters.sent.view(BITS) != EMPTY).sum())
        test.new.lib.call("inkling2_stage_start", queue(test.board.sites[0][R]), test.new._room[R])
        print(f"   must fail: number {at} of card {who}, row {row}, never comes in half {h}: {why or 'nothing said'}, {1000 * took:.0f} ms, {lies} wrong numbers sent; the launch behind it: {next_why or 'nothing said'}, {noise} numbers sent", flush=True)
        if not why or lies or not next_why or noise:
            raise SystemExit("a launch that waits in vain does not end as it must")
    test.ready(kept)
    test.run(graph)
    test.faults.look()
    if bad := test.against_four(kept, live):
        raise SystemExit(f"behind launches that gave up, and with the room set back: {', '.join(bad[:6])}")


CHAIN = 12  # of an ink::Round's words


class Killed:
    """One card's list with rounds that die."""

    def __init__(self, test: Test, kept: Kept, live: int) -> None:
        self.test, self.kept, self.live, self.count = test, kept, live, len(test.halves)
        head = test.board.rounds[R].head.tolist()
        self.go, self.chain, self.slot = 2 * head[0], head[CHAIN], head[1]
        self.last = self.count if test.list[-1][0] == "wide" else self.count - 1  # behind it there is nothing to end
        self.alive = living(self.slot + 1)
        was, told = test.new._told[R], torch.empty(TOLD, dtype=torch.int32, pin_memory=True)  # card 0's words where this program can write them while the launch runs
        self.told = told if R else was
        test.new._told[R], test.new.alive = self.told, self.alive
        try:
            self.graph, self.clock = test.recorded(test.as_one)
        finally:
            test.new._told[R], test.new.alive = was, None
        self.word = (ctypes.c_int32 * len(self.alive)).from_address(self.alive.data_ptr())
        self.words = (ctypes.c_int32 * TOLD).from_address(told.data_ptr())
        self.true = [test.letters.truth(kept, h)[:, :live].contiguous().view(BITS) for h in range(self.count)]

    def launch(self, when: list[float], dies: int) -> tuple[int, float]:
        """The launch, with the host's word at when[0] seconds behind its start (CARD=0), or card 0's words on half 1, 2, ... at when[0], when[1], ...: that the round lives, up to half `dies`. In front
        of which half it has ended, count + 1 for none; what its clock says."""
        t = self.test
        t.ready(self.kept)
        self.told.fill_(-1)
        self.word[self.slot] = self.chain
        orders = [(self.words, t.first + h, self.go + (h == dies)) for h in range(1, dies + 1)] if R else [(self.word, self.slot, self.chain + 1)]
        early = [order for at, order in zip(when, orders) if at <= 0]
        for to, i, v in early:
            to[i] = v
        torch.cuda.synchronize(t.device)
        self.graph.start()
        begin = time.perf_counter()
        for at, (to, i, v) in list(zip(when, orders))[len(early) :]:
            while time.perf_counter() < begin + at:
                pass
            to[i] = v
        t.queue.synchronize()
        t.faults.look()
        said = self.told.tolist()[t.first : t.first + self.count + 1]
        return next((h for h in range(1, self.last + 1) if said[h] == self.go + 1), self.count + 1), self.clock.read()[0]

    def wrong(self, ended: int) -> list[str]:
        """What is not as it must be behind a launch that has ended in front of that half."""
        t, live, out = self.test, self.live, []
        if (now := int(t.board.rounds[R].live)) != (0 if ended <= self.count else live):
            out.append(f"{now} rows live")
        for h, true in enumerate(self.true):
            sent, box = t.letters.sent[h].contiguous().view(BITS), t.letters.inbox[h].contiguous().view(BITS)
            if t.list[h][0] != "wide" and h < ended and not same(sent[:, :live], true):
                out.append(f"letters of half {h}{where(t.letters.sent[h][:, :live], t.letters.truth(self.kept, h)[:, :live])}")
            if h >= ended and bool((sent != EMPTY).any()):
                out.append(f"half {h} has sent letters")
            if h <= ended and bool((box != EMPTY).any()):
                out.append(f"letters for half {h} still lie there")
        if ended < self.count and bool((t.board.rounds[R].part[:live].contiguous().view(BITS) != EMPTY).any()):
            out.append("its own part of the last half still lies there")
        return out


def ends(test: Test, kept: Kept, graph: Recorded, live: int) -> None:
    """In front of every half in turn, then at moments thrown by dice; behind each a round that lives."""
    killed, dice, at, took = Killed(test, kept, live), random.Random(1000 + live), dict[int, int](), dict[int, list[float]]()
    _, whole = killed.launch([1.0] if R == 0 else [0.0] * killed.last, killed.last + 1)
    print(f"   {live} rows, a round that lives and hears it: {whole:.1f} us", flush=True)
    halves_ = range(1, killed.last + 1)
    plans = [([0.0] * h, h) for h in halves_] if R else [([0.0], 1)]
    for _ in range(ENDS):
        if R:
            dies, step = dice.choice(halves_), whole * 1e-6 / killed.count
            plans.append((sorted(max(0.0, step * (h - 1 + dice.uniform(-1.0, 1.0))) for h in range(1, dies + 1)), dies))
        else:
            plans.append(([dice.uniform(-0.05, 1.1) * whole * 1e-6], 0))
    for when, dies in plans:
        ended, us = killed.launch(when, dies)
        if R and ended != dies:
            raise SystemExit(f"told to end in front of half {dies}, it has seen {ended}")
        if bad := killed.wrong(ended):
            raise SystemExit(f"killed {when}, ended in front of half {ended}: {', '.join(bad[:6])}")
        at[ended] = at.get(ended, 0) + 1
        took.setdefault(ended, []).append(us)
        test.ready(kept)
        test.run(graph)
        test.faults.look()
        if bad := test.against_four(kept, live):
            raise SystemExit(f"behind a round that ended in front of half {ended}, a round that lives is wrong: {', '.join(bad[:6])}")
    print(f"   {live} rows, {len(plans)} rounds killed, all right and so is the round behind each; in front of half (times, us): " + ", ".join(f"{h} ({at[h]}, {sorted(took[h])[len(took[h]) // 2]:.0f})" for h in sorted(at)), flush=True)


def given_up(faults: halves.Words) -> str:
    """What the status words say, set back; empty: nothing."""
    try:
        faults.look()
    except RuntimeError as why:
        for word in faults._words.values():
            word.zero_()
        return str(why)
    return ""


@dataclass
class Version:
    """One folder of libraries."""

    name: str
    test: Test
    how: Launches
    kept: Kept
    ways: dict[str, tuple[Recorded, Clock]]


def main() -> int:
    scene_file, rows = Path(sys.argv[1]), [int(x) for x in sys.argv[3:]]
    folders = [x.partition("@") for x in FOLDERS.split(sys.argv[2])]
    torch.set_grad_enabled(False)
    true = Scene.load(scene_file).cut(max(rows))
    devices = (torch.device("cuda", int(os.environ.get("DEVICE", "0"))),) * s.CARDS
    torch.cuda.set_device(devices[0])
    b.reach(devices)
    board, faults = b.Board(Path(os.environ["PACKS"]), true.run, devices, -(-(true.pos + s.ROWS) // 4096) * 4096), halves.Words()
    b.kernels, halves.clib.filled = halves.kernels, halves.filled
    versions = []
    for folder, _, bits in folders:
        how = halves.kernels(board, set(ALL), Path(folder), faults, true.picked, DenseBits.of(bits or "11"))
        name = Path(folder).name + f" {bits}" * bool(bits)
        name += "'" * sum(v.name.rstrip("'") == name for v in versions)
        versions.append(Version(name, Test(board, halves.LAST, faults), how, Kept(torch.empty(0), {}, [], torch.empty(0)), {}))
    count, wrong = len(versions[0].test.halves), 0
    one, other = versions[0].test.list[0], versions[0].test.list[-1]
    print(f"{torch.cuda.get_device_name(devices[0])}, layers {true.run[0]} to {true.run[-1]}, {count} halves of card {R}, from {one[0]} of layer {one[1]} to {other[0]} of layer {other[1]}", flush=True)
    for i, live in enumerate(rows):
        for v in versions:
            board.put(true, 0, live, fresh=True)
            v.kept = of_all_four(board, v.test.new, v.how)
            faults.look()
            v.ways = {"in one launch": v.test.recorded(v.test.as_one)}
            if ENDS and hasattr(v.test.new.lib.so, "inkling2_stage_ends"):
                v.ways["and hears"] = v.test.recorded(v.test.hearing)
            if os.environ.get("LISTS") != "only":
                v.ways["one by one"] = v.test.recorded(v.test.one_by_one)
        for v in versions[1:]:
            far = beside(v.kept, versions[0].kept, v.test.list, live)
            wrong += far > ALIKE
            print(f"   {v.name}, {live} rows, the run of all four against that of {versions[0].name}: " + (f"{'WRONG, ' if far > ALIKE else ''}{far:.1e} apart in the worst row" if far else "the same bits"), flush=True)
        every = [(v, way, graph, clock) for v in versions for way, (graph, clock) in v.ways.items()]
        left: dict[tuple[str, str], dict[str, torch.Tensor]] = {}
        spent: dict[tuple[str, str], list[float]] = {(v.name, way): [] for v, way, *_ in every}
        warm = time.monotonic() + WARM
        while time.monotonic() < warm:
            for v, _, graph, _ in every:
                v.test.ready(v.kept)
                v.test.run(graph)
                faults.look()
        dice = random.Random(live)
        for lap in range(LAPS):
            for v, way, graph, clock in dice.sample(every, len(every)) if SHUFFLE else every:
                v.test.ready(v.kept)
                v.test.run(graph)
                faults.look()
                spent[v.name, way] += clock.read()
                if (v.name, way) not in left:
                    left[v.name, way], bad = v.test.left(), v.test.against_four(v.kept, live)
                    wrong += len(bad)
                    print(f"{v.name}, {live} rows, {way}: " + (f"NOT as the run of all four: {', '.join(bad[:12])}" if bad else "the same bits as the run of all four"), flush=True)
                elif other := differ(left[v.name, way], v.test.left()):
                    raise SystemExit(f"{v.name}, {live} rows, {way}, lap {lap}: not the same bits as the first time in {', '.join(other[:12])}")
        for v in versions:
            for way in list(v.ways)[1:]:
                if other := differ(left[v.name, "in one launch"], left[v.name, way]):
                    wrong += 1
                    print(f"   {v.name}: {way} it leaves other bits in {', '.join(other[:12])}")
        first = next(iter(spent.values()))
        for (name, way), us in spent.items():
            more = sorted(a - b_ for a, b_ in zip(us, first))
            middle = more[len(more) // 4 : -(len(more) // 4)] if len(more) > 3 else more
            mean = sum(middle) / len(middle)
            print(f"   {live} rows, {name:12s} {way:14s} against the first, lap by lap: {mean:+6.1f} us, +-{(sum((x - mean) ** 2 for x in middle) / len(middle) / len(middle)) ** 0.5:.1f}")
            us = sorted(us)
            print(f"   {live} rows, {name:12s} {way:14s} {us[len(us) // 2]:7.1f} us, a half {us[len(us) // 2] / count:5.1f}; the fastest {us[0]:.1f}, the slowest {us[-1]:.1f}", flush=True)
        for v in versions:
            if "and hears" in v.ways:
                ends(v.test, v.kept, v.ways["in one launch"][0], live)
        if HELD:
            held(versions, live)
        for v in versions:
            if hasattr(v.test.new.lib.so, "inkling2_stage_marks"):
                print(f"== {v.name}")
                marks(v.test, v.kept, v.ways["in one launch"][0], live, v.name)
        if i == 0 and os.environ.get("SPOIL", "1") == "1":
            for v in versions:
                spoiled(v.test, v.kept, v.ways["in one launch"][0], live)
    print("WRONG" if wrong else "right")
    return int(wrong > 0)


if __name__ == "__main__":
    raise SystemExit(main())
