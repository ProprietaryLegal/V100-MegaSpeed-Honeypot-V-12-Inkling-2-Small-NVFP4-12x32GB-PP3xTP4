# SPDX-License-Identifier: Apache-2.0
"""Branches in a recorded graph on a card (engine/branch.py): small launches that count themselves, 1,000 rounds behind each other, each with a yes or no of its own for two branches, and
three builds spoiled on purpose. Its libraries: models/inkling2/build.py --tests inkling2_branch inkling2_branch_play."""
from __future__ import annotations

import ctypes as c
import random
from collections.abc import Callable

import pytest
import torch

from models.inkling2.build import built
from models.inkling2.engine.branch import Branch
from models.inkling2.engine.clib import Library
from models.inkling2.engine.record import Recorded

ROUNDS, FIRST, SECOND = 1000, 2, 5  # launches in the two branches
WORDS = (0, 0, 0, 0, 1, 8, -1, 1 << 16, -(1 << 31))  # anything but 0 is a yes: whoever looks at a byte or a half of the word is found
SPOILED = {1: "never says anything", 2: "says only yes, and the value of the round before stays", 3: "yes and no exchanged"}
CARDS = 4


def play() -> Library:
    return Library(built("inkling2_branch_play").parent, "inkling2_branch_play")


def zeros(*shape: int) -> torch.Tensor:
    return torch.zeros(shape, dtype=torch.int32, device="cuda:0")


def rounds(*defines: str) -> tuple[list[int], list[int]]:
    """How many launches of the two branches each round has made, and how many it ought to."""
    p, card = play(), torch.device("cuda", 0)
    branch = Branch(built("inkling2_branch", *defines).parent, [card])
    drawn = [random.Random(seed).choices(WORDS, k=ROUNDS) for seed in (1, 2)]
    lists = torch.tensor(drawn, dtype=torch.int32, device=card)
    number, word, count, log = zeros(2, 1), zeros(2, 1), zeros(1), zeros(ROUNDS)

    def launch(function: str, *args: object) -> None:
        p.call(function, torch.cuda.current_stream(card), *args)

    def passes(n: int) -> Callable[[], None]:
        return lambda: [launch("inkling2_play_pass", count, 80) for _ in range(n)] and None

    def round_(branches: Callable[[torch.Tensor, Callable[[], None]], None]) -> None:
        for k in (0, 1):
            launch("inkling2_play_say", number[k], lists[k], ROUNDS, word[k])
        branches(word[0], passes(FIRST))
        branches(word[1], passes(SECOND))
        launch("inkling2_play_note", count, number[0], log, ROUNDS)

    round_(lambda _, work: work())  # every program once, outside a graph
    torch.cuda.synchronize()
    assert log[0] == FIRST + SECOND
    number.zero_(), log.fill_(-1)
    graph = Recorded(torch.cuda.Stream(card), lambda: round_(branch))
    for _ in range(ROUNDS):
        graph.start()
    graph.stream.synchronize()
    return log.tolist(), [FIRST * (a != 0) + SECOND * (b != 0) for a, b in zip(*drawn)]


def test_every_round_decides_for_itself() -> None:
    made, ought = rounds()
    assert {n: ought.count(n) > 150 for n in (0, FIRST, SECOND, FIRST + SECOND)} == dict.fromkeys((0, FIRST, SECOND, FIRST + SECOND), True)
    assert sum(a != b for a, b in zip(ought, ought[1:])) > 500
    assert made == ought


@pytest.mark.parametrize("broken", SPOILED, ids=list(SPOILED.values()))
def test_sees_a_spoiled_branch(broken: int) -> None:
    made, ought = rounds(f"BREAK={broken}")
    wrong = [i for i, (a, b) in enumerate(zip(made, ought)) if a != b]
    print(SPOILED[broken], "->", len(wrong), "rounds, the first", wrong[:5])
    assert wrong


def test_four_cards_wait_for_each_other_inside_a_branch() -> None:
    """One card plays four, each in a queue of its own: 20 launches that end only when the three others have come as far, all inside a branch that all four take."""
    p, card = play(), torch.device("cuda", 0)
    branch = Branch(built("inkling2_branch").parent, [card])
    box, turn, missed, word = zeros(CARDS, CARDS * 32), zeros(CARDS, 1), zeros(CARDS, 1), zeros(1)
    boxes = torch.tensor([box[r].data_ptr() for r in range(CARDS)], device=card)

    def meets(r: int, times: int) -> None:
        for _ in range(times):
            p.call("inkling2_play_meet", torch.cuda.current_stream(card), turn[r], boxes, r, c.c_int64(1 << 30), missed[r])

    queues = [torch.cuda.Stream(card) for _ in range(CARDS)]
    for r, queue in enumerate(queues):
        with torch.cuda.stream(queue):
            meets(r, 1)
    torch.cuda.synchronize()
    assert missed.tolist() == [[0]] * CARDS and turn.tolist() == [[1]] * CARDS
    graphs = [Recorded(queue, lambda r=r: branch(word, lambda: meets(r, 20))) for r, queue in enumerate(queues)]
    for run, yes in enumerate((1, 0, 1, 1, 0, 1), 1):
        word.fill_(yes)
        torch.cuda.synchronize()
        for g in graphs:
            g.start()
        torch.cuda.synchronize()
        assert missed.tolist() == [[0]] * CARDS, f"run {run}"
    assert turn.tolist() == [[1 + 4 * 20]] * CARDS


def test_refuses_what_is_no_branch() -> None:
    card = torch.device("cuda", 0)
    branch = Branch(built("inkling2_branch").parent, [card])
    for word in (zeros(2), zeros(1).long(), torch.zeros(1, dtype=torch.int32)):
        with pytest.raises(TypeError):
            branch(word, lambda: None)
    with pytest.raises(RuntimeError, match="inkling2_branch: CUDA error"):  # nothing is being recorded
        branch(zeros(1), lambda: None)
