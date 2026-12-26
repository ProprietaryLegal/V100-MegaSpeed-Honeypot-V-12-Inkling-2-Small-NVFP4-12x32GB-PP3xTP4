# SPDX-License-Identifier: Apache-2.0
"""What house/recorded.py decides without a card: the host's first words to the kernels, the order of launches when three stages share one board, and the runner's plan."""
from __future__ import annotations

import random
import threading
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from models.inkling2 import shape as s
from models.inkling2.house import recorded
from models.inkling2.house.recorded import Go, InTurn, plan
from models.inkling2.house.shared import Shared
from models.inkling2.run.run import Work, address

HEADER = (Path(__file__).parents[1] / "include" / "inkling2_abi.h").read_text()


def test_the_hosts_words_stand_where_the_header_says() -> None:
    """ink::Round: step, slot, pos, live, eight tokens, chain, first, after, hosted; ink::Ways: temperature, top_p, min_p, top_k, seed; the ring of starts has 64 places, that of chunks 8."""
    shared = Shared(HEADER, 4, pinned=False)
    shared.memory.fill_(0x55)
    shared.write_start(65)
    start = shared.room("start").view(-1).numpy().view("int32")
    assert start[16:20].tolist() == [65, 0, 0, 0] and start[28:32].tolist() == [0, 0, -1, 0]
    assert start[:16].tolist() == [0x55555555] * 16  # the place before is another round's
    shared.write_chunk(3, [77, 78])
    chunk = shared.room("chunk").numpy()[3 * (64 + 32 + 4 * 4096) :]
    words, ways = chunk[: 64 + 32 + 16].view("int32"), chunk[64:96].view("float32")
    assert words[:4].tolist() == [3, 0, 0, 2] and words[12:16].tolist() == [0, 0, -1, 0] and words[24:27].tolist() == [77, 78, 0x55555555]
    assert ways[:3].tolist() == [0.0, 1.0, 0.0] and words[19:24].tolist()[0] == 0


class Cards:
    """Four queues that say in which order graphs were put into them. A launch takes any time, and goes to the card that is bound."""

    def __init__(self, fails: tuple[int, int] | None = None) -> None:
        self.line: list[list[tuple[int, int]]] = [[] for _ in range(s.CARDS)]
        self.kept, self.fails, self.rnd, self.bound = list[object](), fails, random.Random(5), threading.local()

    def bind(self, device: int) -> int:
        self.bound.device = device
        return 0

    def works(self, stage: int) -> list[Work]:
        def one(r: int) -> Work:
            def go(graph: int, queue: int) -> int:
                time.sleep(self.rnd.random() * 2e-4)
                n = sum(which == stage for which, _ in self.line[r]) + 1
                if self.fails == (stage, n):
                    return 999
                good = (graph, queue, self.bound.device) == (7, 100 + r, r)
                self.line[r].append((stage, n) if good else (-1, -1))
                return 0

            self.kept.append(Go(go))
            return Work(address(self.kept[-1]), 7)

        return [one(r) for r in range(s.CARDS)]


def launched(cards: Cards, rounds: int) -> list[int]:
    """Three threads as the runner has them: each binds a card and launches on it, one card after the other, and stops at the first failure of anybody. The codes of what failed."""
    shared = Shared(HEADER, 1, pinned=False)
    turn, trouble, codes = InTurn(shared, range(s.CARDS), range(100, 100 + s.CARDS), cards.bind), threading.Event(), list[int]()
    works = [turn.works(i, cards.works(i), round_=True) for i in range(3)]

    def hand(stage: int) -> None:
        for _ in range(rounds):
            for r, work in enumerate(works[stage]):
                if trouble.is_set():
                    return
                cards.bind(r)
                if code := Go(work.go)(work.self, 100 + r):
                    codes.append(code)
                    trouble.set()
                elif cards.bound.device != r:
                    codes.append(-1)

    hands = [threading.Thread(target=hand, args=(i,), daemon=True) for i in range(3)]
    for h in hands:
        h.start()
    for step in range(1, rounds + 1):
        assert all(sum(stage == 0 for stage, _ in line) < step for line in cards.line), "a round of stage A went before its start was written"
        shared.write_start(step)
        time.sleep(3e-4)
    for h in hands:
        h.join(20)
        assert not h.is_alive(), "a hand waits for ever"
    return codes


def test_every_card_has_the_graphs_in_the_same_order() -> None:
    cards = Cards()
    assert not launched(cards, 40) and all(len(line) == 120 for line in cards.line)
    assert cards.line[0] == cards.line[1] == cards.line[2] == cards.line[3]
    for stage in (1, 2):
        for n in range(1, 41):
            assert cards.line[0].index((stage - 1, n)) < cards.line[0].index((stage, n))


@pytest.mark.parametrize("fails", ((0, 3), (1, 3), (2, 3)))
def test_a_launch_that_fails_holds_nobody_up(fails: tuple[int, int]) -> None:
    assert launched(Cards(fails), 12) == [999]


def test_the_plan_is_one_the_runner_takes() -> None:
    """17, 16 and 15 layers, of which 2, 3 and 3 see the whole text (every sixth, from the fifth on)."""
    sizes = {1024: (), 512: (), 256: (), 64: ()}
    stages = [SimpleNamespace(layers=range(a, b), chunks=sizes) for a, b in ((0, 17), (17, 33), (33, 48))]
    p = plan(stages, 4, 3, 7168, 30.0)  # type: ignore[arg-type]
    c = p.c()
    assert list(c.rows)[:4] == [1024, 512, 256, 64] and c.seats == 4
    assert p.table.far_ms[1] == p.table.far_ms[2] == pytest.approx(1.5 * p.table.far_ms[0])
    near = dict(p.table.near)
    assert near[64] == pytest.approx((19.68, 18.69, 17.55), rel=1e-3) and near[4096] == pytest.approx((277.50, 260.83, 244.47), rel=1e-3)  # by hand: 15, 13, 12 local layers and 2, 3, 3 global ones
    assert all(a < b for stage in p.table.round_ms for a, b in zip(stage, stage[1:]))  # more rows take longer
    assert all(len(stage) == s.ROWS + 1 for stage in p.table.round_ms) and max(max(x.first, x.later) for x in p.table.pace) <= 4  # as many rows as a launch of several layers takes (engine/halves.py)


# MEASURED on all twelve cards, 2026-12-26: prompts read while nothing else ran, from the first chunk's hand-over to the last one's verdict. The reading
# of those runs still had the older loop over far keys, a pair .138 ms a million.
READ = (((300,), 0, 127.1), ((512, 512), 0, 211.9), ((872, 872, 871), 10_219, 416.0), ((441, 441), 132_586, 281.6), ((1047, 1047, 1047, 1046), 129_141, 863.3), ((3234,) * 13 + (3233,) * 6, 0, 5413.3), ((4082,) * 44 + (4081,) * 59, 0, 63_302.4))


@pytest.mark.parametrize(("rows", "before", "ms"), READ)
def test_the_table_says_what_reading_took(rows: tuple[int, ...], before: int, ms: float) -> None:
    """Three boards, one behind the other: each begins a chunk when it has ended the one before and the board before it has ended this one."""
    stages = [SimpleNamespace(layers=range(a, b), chunks={4096: (), 64: ()}) for a, b in ((0, 17), (17, 33), (33, 48))]
    table = plan(stages, 4, 3, 7168, 30.0).table  # type: ignore[arg-type]
    free = [0.0, 0.0, 0.0]
    for live in rows:
        done = 0.0
        for i, far in enumerate(0.138 * n for n in (2, 3, 3)):
            points, near = zip(*((n, one[i]) for n, one in table.near), strict=True)
            k = max(1, next(k for k, n in enumerate(points) if n >= live))
            here = near[k - 1] + (near[k] - near[k - 1]) * (live - points[k - 1]) / (points[k] - points[k - 1])
            done = free[i] = max(free[i], done) + here + far * live * (before + live / 2) * 1e-6
        before += live
    assert done == pytest.approx(ms, rel=0.04)


def test_with_lists_no_round_is_longer_than_they_take(monkeypatch) -> None:
    """A list gives a round of five rows up, and with it the whole server: so the runner's plan may not have one."""
    stages = [SimpleNamespace(layers=range(a, b), chunks={1024: (), 64: ()}) for a, b in ((0, 17), (17, 33), (33, 48))]
    assert plan(stages, 4, 3, 7168, 30.0, lists=True).table.pace == recorded.PACES  # type: ignore[arg-type]
    monkeypatch.setattr(recorded, "PACES", (*recorded.PACES[:3], replace(recorded.PACES[3], later=5)))
    assert plan(stages, 4, 3, 7168, 30.0).table.pace[3].later == 5  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="at most 4 rows; this pace sends 5"):
        plan(stages, 4, 3, 7168, 30.0, lists=True)  # type: ignore[arg-type]
