# SPDX-License-Identifier: Apache-2.0
"""The runner's core on stages that are played by a clock. No card.

    INK_SCENES=3000 $PY -m pytest models/inkling2/tests/test_run.py        its libraries: models/inkling2/build.py --tests inkling2_run_play

What must come out is worked out in run/play/scenes.py, by a second writing of the toy model, and by hand; nothing of it is taken from the runner.
"""
from __future__ import annotations

import os
import random
from collections import defaultdict
from dataclasses import replace

import pytest

from models.inkling2.build import built
from models.inkling2.run.diary import Kind
from models.inkling2.run.plan import PACES, Brief, Marks, Pace, Plan, Table
from models.inkling2.run.play.clockwork import CHUNK, Clockwork, End, Keeping, Played, SceneTurn, Way
from models.inkling2.run.play.scenes import check, nonzero, scene, truth
from models.inkling2.run.trust import Trust
from models.inkling2.talk import OTHER, SURE, WRITES

SCENES = int(os.environ.get("INK_SCENES", "400"))


@pytest.fixture(scope="module")
def clockwork() -> Clockwork:
    return Clockwork(built("inkling2_run_play"))


@pytest.mark.parametrize(("crowd", "scenes"), [(False, SCENES), (True, SCENES // 4)], ids=["up to five seats", "up to twelve"])
def test_words(clockwork: Clockwork, crowd: bool, scenes: int) -> None:
    for number in range(scenes):
        plan, way, turns = scene(number, crowd)
        try:
            check(plan, turns, clockwork.play(plan, way, turns))
        except AssertionError as error:
            raise AssertionError(f"scene {number}: {error}") from error


# ---- three small cases, their time lines worked out by hand
#
# One turn, a prompt of one chunk. Every piece of the chunk takes 1 ms, nothing travels for any time, the drafter takes 1 ms, a round of n rows 1 + n ms on every stage, a dead one
# nothing on stage C, and nothing on B when the host knew that it was dead before B began it. The chunk's nine pieces run one behind the other, so the first word is there at 9 ms; every time below counts from
# there. What a line says: when a start was written, of how many rows, and the guess it names; when words came out, and how many.

OWN, ENDS = -2, -1


def small_case(clockwork: Clockwork, often: tuple[float, ...], least: float, longest: int, last_stage_ms: float = 1.0, near: float = 0.0, low: int = 0, line: tuple[float, ...] = ()) -> tuple[list[tuple[float, int, int]], list[tuple[float, int]], Played]:
    stage = (0.0, *(1.0 + n for n in range(1, 9)))
    pace = Pace(1, 2, False, False, False, least, 0.0, near, low, line)
    times = Table((stage, stage, (0.0, *(last_stage_ms + n for n in range(1, 9)))), 1.0, ((16, (1.0,) * 3),), (0.0,) * 3, Trust.as_it_says(), (pace,) * 4)
    plan = Plan(1, 1, 64, ((16, CHUNK),), times, 30.0)
    played = clockwork.play(plan, Way(0, 0, 0, (((1_000_000,) * 4,) * 2,) * 3, often), [SceneTurn((3, 1, 4, 1, 5), 2718, longest)])
    assert not played.wrong, played.wrong
    starts = [(e.at / 1e6 - 9, e.live, e.after) for e in played.log if e.kind == Kind.STARTED]
    words = [(e.at / 1e6 - 9, e.count) for e in played.log if e.kind == Kind.SAID]
    return starts, words, played


def test_time_line_of_guesses_that_are_all_wrong(clockwork: Clockwork) -> None:
    """The drafter says itself that it knows nothing, so no guess goes ahead: a row at a time through the three boards, 3 x 2 ms. Three words are asked for. The graph that waits on
    stage A at the end is let go with an empty start."""
    starts, words, played = small_case(clockwork, (0.0,) * 7, 0.5, 3)
    assert starts == [(0, 1, OWN), (6, 1, OWN), (12, 0, ENDS)]
    assert words == [(0, 1), (6, 1), (12, 1)]
    assert nonzero(played.tally.rounds) == {(1 - 1, 1): 2}


def test_time_line_of_guesses_that_are_all_right(clockwork: Clockwork) -> None:
    """Nine words: the certain token alone (2 ms on A), then two guesses each time A is free (3 ms), the seventh alone; the block came 1 ms after the first start. A round reaches the
    next stage when both are free: C ends the first at 6, the second at 11 (it began at 8), then one every 3 ms, the last of one row 2 ms later."""
    starts, words, played = small_case(clockwork, (1.0,) * 7, 0.0, 9)
    guess = next(e for e in played.log if e.kind == Kind.BLOCKED).token
    assert starts == [(0, 1, OWN), (2, 2, guess[2]), (5, 2, guess[4]), (8, 2, guess[6]), (11, 1, ENDS), (19, 0, ENDS)]
    assert words == [(0, 1), (6, 1), (11, 2), (14, 2), (17, 2), (19, 1)]
    assert nonzero(played.tally.rounds) == {(1 - 1, 1): 2, (2 - 1, 2): 3}


def test_time_line_of_a_chain_that_breaks(clockwork: Clockwork) -> None:
    """The first guess is right, the second wrong; stage C takes half a millisecond more a round. C: the first round 4 to 6.5, the second 8 to 11.5: there the chain is over with the
    token that is right instead. Stage A has begun the last guess at 11 and is free at 13: the new chain leaves then, and names the first guess of its block, there since 12.5. Of the three
    dead rounds C has the first when it is free at 12.5; B has begun the second at 11 and is free at 14; the third, on A until 13, has a chain that the host has said to be over, so B lets it
    pass. The new round runs on B from 15 to 17 and on C until 19.5."""
    starts, words, played = small_case(clockwork, (1.0, *(0.0,) * 6), 0.0, 12, 1.5)
    blocks = [(e.at / 1e6 - 9, e.token[:7]) for e in played.log if e.kind == Kind.BLOCKED]
    assert [at for at, _ in blocks[:2]] == [1, 12.5]
    old, new = blocks[0][1], blocks[1][1]
    assert [s for s in starts if s[0] <= 13] == [(0, 1, OWN), (2, 2, old[2]), (5, 2, old[4]), (8, 2, old[6]), (11, 1, ENDS), (13, 1, new[0])]
    assert [w for w in words if w[0] <= 19.5] == [(0, 1), (6.5, 1), (11.5, 1), (19.5, 1)]
    dead = [(e.at / 1e6 - 9, e.of) for e in played.log if e.kind == Kind.JUDGED and not e.size and e.of in (3, 4, 5)]
    assert dead == [(12.5, 3), (14, 4), (14, 5)]


def test_time_line_of_a_round_that_waits_for_a_verdict(clockwork: Clockwork) -> None:
    """The same chain, and stage A may wait. When it is free at 8, the verdict that will end the chain is 3.5 ms away and two rows more take 3: they go. At 11 it is half a millisecond away and the last
    guess would take 2: it stays at home, and the new chain leaves at 11.5 with the verdict, before its block is there. B has the round that left at 8 until 14; then it takes the new one, and C ends
    that at 18.5, a millisecond sooner than above."""
    starts, words, played = small_case(clockwork, (1.0, *(0.0,) * 6), 0.0, 12, 1.5, near=1.0)
    old = next(e.token[:7] for e in played.log if e.kind == Kind.BLOCKED)
    assert [s for s in starts if s[0] <= 13] == [(0, 1, OWN), (2, 2, old[2]), (5, 2, old[4]), (8, 2, old[6]), (11.5, 1, OWN)]
    assert [w for w in words if w[0] <= 18.5] == [(0, 1), (6.5, 1), (11.5, 1), (18.5, 1)]
    dead = [(e.at / 1e6 - 9, e.of) for e in played.log if e.kind == Kind.JUDGED and not e.size and e.of in (3, 4)]
    assert dead == [(12.5, 3), (14, 4)]


def test_time_line_of_a_row_that_is_too_unlikely(clockwork: Clockwork) -> None:
    """Three guesses the drafter is sure of, the fourth it does not believe itself, and it is wrong. A row goes along only if it is half as likely as the round's first one. So the two sure guesses go together at 2,
    and at 5 the third goes without the fourth, which follows alone at 7; the fifth is too unlikely for any round. C has the round of the third guess from 11.5 to 14, a row less than if the fourth had come along: the
    chain is over at 14 and not at 15, stage A stands free since 9, and the next chain leaves at once."""
    starts, words, played = small_case(clockwork, (1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0), 0.01, 12, 1.5, line=(0.5,))
    guess = next(e.token[:7] for e in played.log if e.kind == Kind.BLOCKED)
    assert [x for x in starts if x[0] <= 14] == [(0, 1, OWN), (2, 2, guess[2]), (5, 1, guess[3]), (7, 1, guess[4]), (14, 1, OWN)]
    assert [x for x in words if x[0] <= 14] == [(0, 1), (6.5, 1), (11.5, 2), (14, 1)]


def test_time_line_of_a_chain_that_goes_on(clockwork: Clockwork) -> None:
    """Every guess is right, stage C takes 0.3 ms more a round, and a further block is wished for with the round that takes the last guess. The certain token stands at place 0, its block has the places 1 to 7.
    A: 0 to 2, then two rows at 2, 5 and 8, the seventh at 11 with the wish. C ends the first round at 6.3 and the second at 11.3: place 3 is certain now and the wish is there, so C drafts until
    12.3: the guesses for 4 to 7 are under way, those for 8 to 10 are new. A is free at 13 and takes 8 and 9, at 16 the tenth with the next wish, and has nothing more at 18. C: 12.3 to 15.6 (3 and 4),
    15.6 to 18.9 (5 and 6): place 7 is certain, the wish is there, and the next block brings 11 to 14 at 19.9: two rows leave at once. From there C ends a round at 22.2 (one row), 25.5, 27.8 (one) and
    31.1. Fourteen words are asked for, so no row behind the twelfth is sent. Without a wish the ninth word would come at 26.5 and not at 22.2."""
    starts, words, played = small_case(clockwork, (1.0,) * 7, 0.0, 14, 1.3, low=1)
    blocks = [(round(e.at / 1e6 - 9, 6), e.pos - 5, e.token[:7], e.sure[:7]) for e in played.log if e.kind == Kind.BLOCKED]
    assert [(at, pos) for at, pos, *_ in blocks] == [(1, 0), (12.3, 3), (19.9, 7)]
    first, second, third = (tokens for _, _, tokens, _ in blocks)
    assert second[:4] == first[3:] and third[:3] == second[4:]
    assert [[x > 0 for x in sure] for *_, sure in blocks[1:]] == [[False] * 4 + [True] * 3, [False] * 3 + [True] * 4]
    assert [(round(at, 6), *what) for at, *what in starts] == [(0, 1, OWN), (2, 2, first[2]), (5, 2, first[4]), (8, 2, first[6]), (11, 1, OWN), (13, 2, second[6]), (16, 1, OWN), (19.9, 2, third[5]),
                                                              (31.1, 0, ENDS)]
    assert [(round(at, 6), n) for at, n in words] == [(0, 1), (6.3, 1), (11.3, 2), (15.6, 2), (18.9, 2), (22.2, 1), (25.5, 2), (27.8, 1), (31.1, 2)]
    assert [(round(e.at / 1e6 - 9, 6), e.pos - 5) for e in played.log if e.kind == Kind.WISHED] == [(11, 7), (16, 10)]


def alone_or_early(played: Played) -> tuple[int, int, int]:
    """While two or more turns write: rounds that began a chain, those of them that left before their block was there, and rounds of mere guesses that left while a certain token stood waiting."""
    block = {(e.slot, e.chain): e.at for e in reversed(played.log) if e.kind == Kind.BLOCKED}  # the first one of each chain
    writes, waits = set[int](), dict[int, int]()  # turns; by seat, the chain whose certain token has not left
    began = early = ahead = 0
    for e in played.log:
        if e.kind == Kind.SAID:
            (writes.discard if e.end else writes.add)(e.turn)
        elif e.kind == Kind.JUDGED and e.after >= 0:
            waits[e.slot] = e.chain
        elif e.kind == Kind.STARTED and e.live:
            if e.first == 0:
                waits.pop(e.slot, None)
            if len(writes) > 1:
                began, early = began + (e.first == 0), early + (e.first == 0 and block.get((e.slot, e.chain), e.at + 1) > e.at)
                ahead += e.first > 0 and bool(waits)
    return began, early, ahead


@pytest.mark.parametrize("turns", (2, 3))
def test_turns_that_write_together_leave_with_their_guesses(clockwork: Clockwork, turns: int) -> None:
    """The product's own pace: with more than one turn writing no certain token leaves before its block, and no round of mere guesses goes ahead of one that waits. Turned round, without `hold` and with
    `fill`, both happen."""
    stage = (0.3, *(2.0 + 0.5 * n for n in range(1, 9)))
    asks = [SceneTurn((7, i, 1, 2, 3), 2718 + i, 300) for i in range(turns)]
    for paces, right in ((PACES, True), ((replace(PACES[1], hold=False, fill=True),) * 4, False)):
        table = Table((stage,) * 3, 1.6, ((16, (1.0,) * 3),), (0.0,) * 3, Trust.as_it_says(), paces)
        plan = Plan(turns, turns, 512, ((16, CHUNK),), table, 30.0)
        played = clockwork.play(plan, Way(2_000, 2_000, 10_000, None, (0.7,) * 7), asks)
        check(plan, asks, played)
        began, early, ahead = alone_or_early(played)
        assert began > 100 and (early == ahead == 0) == right


# ---- one turn reads while others write

def read_beside_three(clockwork: Clockwork, tokens: int) -> tuple[float, float]:
    """Three turns write, and every guess of theirs is right: there are rounds enough for every stage all the time. A round takes a stage 1 ms, a chunk of 16 tokens two pieces of 5 ms and a copy of 1 ms to
    the next. A fourth turn comes at 100 ms with so many tokens. How long until its first word, and the longest time meanwhile in which one of the three gets no word. ms."""
    stage, pace = (0.0, *(1.0,) * 8), Pace(2, 2, False, False, True, 0.0, 0.0, 0.0, 0)
    plan = Plan(4, 4, 6000, ((16, CHUNK),), Table((stage,) * 3, 0.2, ((16, (1.0,) * 3),), (0.0,) * 3, Trust.as_it_says(), (pace,) * 4), 30.0)
    turns = [*(SceneTurn((3, 1, 4, 1, 5 + i), 100 + i, 3000) for i in range(3)), SceneTurn(tuple(range(tokens)), 2718, 1, at_ns=100_000_000)]
    played = clockwork.play(plan, Way(0, 0, 0, (((5_000_000,) * 4, (1_000_000,) * 4),) * 3, (1.0,) * 7), turns)
    check(plan, turns, played)
    told = [[e.at / 1e6 - 100 for e in played.log if e.kind == Kind.SAID and e.turn == i] for i in range(4)]
    first = told[3][0]
    return first, max(b - a for mine in told[:3] for a, b in zip(mine, mine[1:]) if a < first and b > 0)


def test_whoever_reads_and_whoever_writes_take_turns(clockwork: Clockwork) -> None:
    """16 tokens are six pieces, the one with the first word and two copies: 7 x 5 + 2 x 1 ms. Each of the six waits at most for what runs, 1 ms, and a round of each of the three; the last one for what runs. So
    the first word is there after 37 + 6 x 4 + 1 = 62 ms at most.
    400 tokens are 25 chunks: whatever a writer hears next has to pass three stages, on each behind one piece at most, one round of each of the others and what runs just then: 3 x (5 + 1 + 2 + 1) = 27 ms, and
    the piece with the reader's first word, 5."""
    assert read_beside_three(clockwork, 16)[0] <= 62
    assert read_beside_three(clockwork, 400)[1] <= 32


# ---- how a text is cut into chunks

def cut_case(clockwork: Clockwork, tokens: int, near: tuple[tuple[int, tuple[float, float, float]], ...], sizes: tuple[int, ...] = (16, 8, 4)) -> tuple[list[int], float]:
    """The rows of the chunks of one prompt on boards that take what the table says and nothing else, and when its first word is there. ms."""
    stage, pace = (0.0, *(1.0,) * 8), Pace(1, 1, False, False, False, 1.0, 0.0, 0.0, 0)
    plan = Plan(1, 1, 64, tuple((n, CHUNK) for n in sizes), Table((stage,) * 3, 1.0, near, (0.0,) * 3, Trust.as_it_says(), (pace,) * 4), 30.0)
    turns = [SceneTurn(tuple(range(tokens)), 2718, 1)]
    played = clockwork.play(plan, Way(0, 0, 0, None), turns)
    check(plan, turns, played)
    return [e.live for e in played.log if e.kind == Kind.FED], next(e.at / 1e6 for e in played.log if e.kind == Kind.SAID)


def test_a_prompt_is_cut_into_the_chunks_that_end_first(clockwork: Clockwork) -> None:
    """A chunk of n rows takes every board 1 + n ms. Twelve tokens in one chunk: 3 x 13 = 39 ms. In m equal chunks the boards work side by side and the last one leaves after
    (m + 12) + 2 (1 + 12 / m): 28 ms for two, 25 for three, 24 for four, 25 for five (one of them has three rows), 24 for six."""
    assert cut_case(clockwork, 12, ((1, (2.0,) * 3), (16, (17.0,) * 3))) == ([3, 3, 3, 3], 24.0)


def test_a_long_prompt_is_cut_into_full_chunks_when_the_rows_cost_nothing(clockwork: Clockwork) -> None:
    """Every chunk takes 5 ms, whatever its rows: 40 tokens need three chunks of at most 16, and a fourth would only cost. 5 x 3 + 2 x 5."""
    assert cut_case(clockwork, 40, ((1, (5.0,) * 3), (16, (5.0,) * 3))) == ([14, 13, 13], 25.0)


def test_a_row_too_many_for_a_recorded_size_costs_its_step(clockwork: Clockwork) -> None:
    """A chunk of at most 16 rows takes every board 10 ms, one of 17 to 64 rows 16 ms: it runs in the next size. 32 tokens: two chunks of 16 rows leave after 2 x 10 + 2 x 10 = 40 ms, one of 32 after 3 x 16 = 48.
    33 tokens: one leaves after 48 ms, 17 and 16 rows after 3 x 16 + 10 = 58, three of 11 rows after 3 x 10 + 2 x 10 = 50."""
    steps = ((16, (10.0,) * 3), (17, (16.0,) * 3), (64, (16.0,) * 3))
    assert cut_case(clockwork, 32, steps, (64, 16)) == ([16, 16], 40.0)
    assert cut_case(clockwork, 33, steps, (64, 16)) == ([33], 48.0)


def ends(table: Table, left: int, before: int, m: int) -> float:
    """When the last of m nearly equal chunks leaves the third board, by the table's own description. A second writing."""
    free, at = [0.0] * 3, before
    for i in range(m):
        rows, done = left * (i + 1) // m - left * i // m, 0.0
        for stage in range(3):
            points = [(0, table.near[0][1][stage]), *((n, ms[stage]) for n, ms in table.near)]
            (a, u), (b, v) = next((pair for pair in zip(points, points[1:]) if rows <= pair[1][0]), ((0, 0.0), points[-1]))
            done = free[stage] = max(free[stage], done) + u + (v - u) * (rows - a) / (b - a) + table.far_ms[stage] * rows * (at + rows / 2) / 1e6
        at += rows
    return done


def test_no_other_number_of_chunks_ends_sooner(clockwork: Clockwork) -> None:
    rnd, pace, several = random.Random(5), Pace(1, 1, False, False, False, 1.0, 0.0, 0.0, 0), 0
    for _ in range(300):
        fixed, each = [rnd.uniform(1, 15) for _ in range(3)], [rnd.uniform(0.01, 0.1) for _ in range(3)]
        near = tuple((n, (fixed[0] + each[0] * n, fixed[1] + each[1] * n, fixed[2] + each[2] * n)) for n in (64, 256, 1024, 4096))
        table = Table(((0.0, *(1.0,) * 8),) * 3, 1.0, near, (rnd.uniform(0, 0.5), rnd.uniform(0, 0.5), rnd.uniform(0, 0.5)), Trust.as_it_says(), (pace,) * 4)
        plan, left, before = Plan(1, 1, 300_000, tuple((n, CHUNK) for n in (4096, 1024, 256)), table, 30.0), int(2 ** rnd.uniform(2, 16)), rnd.choice((0, 30_000, 200_000))
        least, m = -(-left // 4096), clockwork.cut(plan, left, before)
        assert clockwork.cut(plan, left, before, alone=False) == least
        best = min(ends(table, left, before, k) for k in range(least, min(left, least + 12) + 1))
        assert m >= least and ends(table, left, before, m) <= 1.002 * best, (left, before, m, best)
        several += m > least
    assert several > 100


# ---- chats that are kept
#
# Prompts of eighty tokens, one after the other with much time between them. In one seat: what the chat before has left there does not reach back to the end of an opening of forty tokens
# (seats.h). A chat that comes back brings its own prompt, its answer and five tokens more.

OPENING, SECOND = tuple(range(40)), 1_000_000_000


def kept_case(clockwork: Clockwork, turns: list[SceneTurn], seats: int = 1, store: bool = True, right: bool = False) -> tuple[list[int], list[int]]:
    """Of every turn: tokens remembered, tokens read. right: the drafter's guesses are all right, otherwise all wrong."""
    stage, pace = (0.0, *(1.0 + n for n in range(1, 9))), Pace(4, 4, False, False, False, 0.0, 0.0, 0.0, 0)
    plan = Plan(seats, seats, 300, ((64, CHUNK), (16, CHUNK)), Table((stage,) * 3, 1.0, ((64, (1.0,) * 3),), (0.0,) * 3, Trust.as_it_says(), (pace,) * 4), 30.0, Marks(5000, 4) if store else None)
    way = Way(1000, 1000, 1000, (((1_000_000,) * 2,) * 2,) * 3, (float(right),) * 7, Keeping(1000, 1000, 1000))
    played = clockwork.play(plan, way, turns)
    check(plan, turns, played)
    read, remembered = [0] * len(turns), [0] * len(turns)
    for e in played.log:
        if e.kind == Kind.FED:
            read[e.turn] += e.live
        elif e.kind == Kind.SAID and e.end:
            remembered[e.turn] = e.remembered
    return remembered, read


def chat(first: int, at: float = 0, opening: tuple[int, ...] = OPENING, longest: int = 4, marks: tuple[int, ...] = ()) -> SceneTurn:
    return SceneTurn(opening + tuple(range(first, first + 80 - len(opening))), 2718 + first, longest, at_ns=int(at * SECOND), marks=marks)


def test_an_opening_that_a_turn_names_is_read_once(clockwork: Clockwork) -> None:
    """Three new chats with the same first forty tokens, in one seat: the second and the third read their own forty."""
    turns = [chat(100 * i, i, marks=(40,)) for i in range(1, 4)]
    assert kept_case(clockwork, turns) == ([0, 40, 40], [80, 40, 40])
    assert kept_case(clockwork, turns, store=False) == ([0, 0, 0], [80, 80, 80])


def test_an_opening_that_nobody_names_is_read_twice(clockwork: Clockwork) -> None:
    """The second chat shows where they part; the mark that it leaves there serves the third."""
    assert kept_case(clockwork, [chat(100 * i, i) for i in range(1, 4)]) == ([0, 0, 40], [80, 80, 40])


def test_an_opening_serves_while_the_first_chat_still_writes(clockwork: Clockwork) -> None:
    turns = [chat(100, longest=200, marks=(40,)), chat(200, 0.1, marks=(40,))]  # an answer of 200 words takes a second at least
    assert kept_case(clockwork, turns, seats=2) == ([0, 40], [80, 40])


def test_a_chat_that_lost_its_seat_comes_back(clockwork: Clockwork) -> None:
    """Rows that stand at the end of a turn: the prompt's eighty and those of the answer but the last word's, which was never fed. If every guess was wrong, every word ended a chain, and all of
    them are in the drafter's memory; if every guess was right, the answer is one chain, and only whole lots of eight of it are there."""
    def turns(longest: int) -> list[SceneTurn]:
        return [chat(100, longest=longest), chat(200, 1, opening=(7,)), SceneTurn((1, 2, 3, 4, 5), 31, 4, at_ns=2 * SECOND, follows=0)]
    assert kept_case(clockwork, turns(4)) == ([0, 0, 80 + 3], [80, 80, 1 + 5])
    assert kept_case(clockwork, turns(4), right=True) == ([0, 0, 80], [80, 80, 4 + 5])
    assert kept_case(clockwork, turns(12), right=True) == ([0, 0, 80 + 8], [80, 80, 4 + 5])
    assert kept_case(clockwork, turns(4), store=False) == ([0, 0, 0], [80, 80, 89])


# ---- short prompts in rounds
#
# A chat of five tokens and an answer of three words goes on a second later with nine tokens. All guesses were wrong, so every word ended a chain and the drafter has taken in all rows of the text but the last
# word's: ten tokens are new. On the clock's stages a round of n rows takes 1 + n ms, a chunk nine pieces of 1 ms.

def short_case(clockwork: Clockwork, brief: Brief | None, *more: SceneTurn, first: SceneTurn = SceneTurn((3, 1, 4, 1, 5), 2718, 3), marks: Marks | None = None) -> Played:
    stage, pace = (0.0, *(1.0 + n for n in range(1, 9))), Pace(1, 2, False, False, False, 0.5, 0.0, 0.0, 0)
    plan = Plan(3, 3, 600, ((16, CHUNK),), Table((stage,) * 3, 1.0, ((16, (1.0,) * 3),), (0.0,) * 3, Trust.as_it_says(), (pace,) * 4), 30.0, marks, brief=brief)
    turns = [first, *more]
    played = clockwork.play(plan, Way(0, 0, 0, (((1_000_000,) * 4,) * 2,) * 3, (0.0,) * 7), turns)
    check(plan, turns, played)
    return played


NINE = SceneTurn(tuple(range(20, 29)), 31, 1, at_ns=SECOND, follows=0)


def test_time_line_of_a_short_prompt(clockwork: Clockwork) -> None:
    """Four tokens a round: 4, then 4 to the end of the lot of eight places, then 2. Stage A is free at 0, 5 and 10, so the last round goes through the stages from 10 to 13, 15 to 18 (B has the one before until
    15) and 20 to 23: the first word. Three tokens a round: 3, 3, 2 to the end of the lot, and 2, on A from 0, 4, 8 and 11; the last one waits a millisecond before B and one before C and leaves at 22."""
    for rows, starts, first_word in ((4, [(0, 4), (5, 4), (10, 2)], 23), (3, [(0, 3), (4, 3), (8, 2), (11, 2)], 22)):
        played = short_case(clockwork, Brief(10, rows), NINE)
        come = played.ends_ns[0] + SECOND
        given = [e for e in played.log if e.kind == Kind.STARTED and e.size]
        assert [((e.at - come) / 1e6, e.live) for e in given] == starts and [e.after for e in given][-1] == ENDS and all(e.after >= 0 for e in given[:-1])
        assert [(e.at - come) / 1e6 for e in played.log if e.kind == Kind.SAID and e.turn == 1] == [first_word]


def test_a_short_prompt_goes_before_a_long_one(clockwork: Clockwork) -> None:
    """Somebody reads 500 tokens, chunk after chunk, when the ten come. On every stage their three rounds go one behind the other, with no piece of a chunk between them, and before each only what was in the line."""
    ends = short_case(clockwork, None).ends_ns[0]
    long = SceneTurn(tuple(range(500)), 5, 1, at_ns=ends + SECOND - 20_000_000)
    played = short_case(clockwork, Brief(10), NINE, long)
    steps = [e.of for e in played.log if e.kind == Kind.STARTED and e.size]
    assert in_rounds(played, 1) and len(steps) == 3 and steps[-1] - steps[0] == 2
    came = next(e.at for e in played.log if e.kind == Kind.FETCHED and e.turn == 1)
    for stage in range(3):
        work = [e for e in played.log if e.kind == Kind.BEGAN and e.stage == stage and e.queue == 0]
        rounds = [i for i, e in enumerate(work) if e.size == -1]
        first, last = rounds[steps[0] - 1], rounds[steps[-1] - 1]
        assert last - first == 2, f"stage {stage}: {last - first - 2} pieces between the rounds"
        assert sum(e.at > came for e in work[:first]) <= 1, f"stage {stage}"


def test_a_reader_has_its_turn_beside_short_prompts(clockwork: Clockwork) -> None:
    """Four chats ask one short question behind the other, twelve new tokens and the last word, for more than a second, and the rounds of one or another always wait. Somebody comes with 64 tokens: four chunks, two pieces
    of 5 ms each a stage. A stage gives a piece its turn after 16 / 4 rounds and one of each of the four, of 1 ms, and there may be a round in its line: 14 ms for a piece at most. The last chunk's word has eight pieces on A
    behind it, and two more on B and on C: 12 x 14 + 5 ms for the word itself + 2 x 1 for the copies = 175 ms at most."""
    stage, pace = (0.0, *(1.0,) * 8), Pace(1, 2, False, False, False, 0.5, 0.0, 0.0, 0)
    plan = Plan(5, 5, 6000, ((16, CHUNK),), Table((stage,) * 3, 0.2, ((16, (1.0,) * 3),), (0.0,) * 3, Trust.as_it_says(), (pace,) * 4), 30.0, brief=Brief(16))
    asked = [SceneTurn(tuple(range(20 + i % 7, 32 + i % 7)), 31 + i, 1, follows=i - 4 if i >= 4 else None) for i in range(4 * 100)]
    turns = [*asked, SceneTurn(tuple(range(64)), 5, 1, at_ns=300_000_000)]
    played = clockwork.play(plan, Way(0, 0, 0, (((5_000_000,) * 4, (1_000_000,) * 4),) * 3, (0.0,) * 7), turns)
    check(plan, turns, played)
    assert played.ends_ns[-1] < min(played.ends_ns[-5:-1]), "the four had come to their end before"
    assert (played.ends_ns[-1] - turns[-1].at_ns) / 1e6 <= 175


def test_a_short_prompt_that_is_cancelled(clockwork: Clockwork) -> None:
    """The verdicts on its rounds of 4, 4 and 2 rows come at 15, 20 and 23 ms. The drafter's memory takes rows in whole lots of eight, so after 17 ms the seat holds the seven tokens from before, after 21 eight more.
    Who goes on with that text reads the others again."""
    for at_ms, stay in ((17, 7), (21, 7 + 8)):
        played = short_case(clockwork, Brief(10), replace(NINE, cancel_ns=SECOND + at_ms * 1_000_000), SceneTurn((40, 41), 8, 2, at_ns=SECOND, follows=1))
        ends = [(End(e.end), e.remembered) for e in played.log if e.kind == Kind.SAID and e.end]
        assert ends == [(End.LENGTH, 0), (End.CANCELLED, 7), (End.LENGTH, stay)]
        assert in_rounds(played, 2) == (stay > 7)  # of its 19 tokens 12 or 4 are new


def in_rounds(played: Played, turn: int) -> bool:
    fed, given = (any(e.kind == kind and e.turn == turn and (kind == Kind.FED or e.size) for e in played.log) for kind in (Kind.FED, Kind.STARTED))
    assert fed != given
    return given


def test_when_a_prompt_goes_in_rounds(clockwork: Clockwork) -> None:
    """If at most so many of its tokens are new, something stands before them, and nothing on the way is to be kept. Whoever else is at work."""
    assert in_rounds(short_case(clockwork, Brief(10), NINE), 1)
    assert not in_rounds(short_case(clockwork, Brief(9), NINE), 1)
    assert not in_rounds(short_case(clockwork, None, NINE), 1)
    assert not in_rounds(short_case(clockwork, Brief(10)), 0)  # five tokens at place 0
    ends = short_case(clockwork, Brief(10)).ends_ns[0]
    long, late = SceneTurn((9, 9), 5, 500, at_ns=ends + SECOND - 50_000_000), SceneTurn(tuple(range(30, 39)), 5, 1, at_ns=ends + SECOND + 7_000_000)
    assert in_rounds(short_case(clockwork, Brief(10), NINE, long), 1)  # that one writes
    late = replace(late, follows=0, at_ns=SECOND + 7_000_000)  # and this one comes while the ten tokens are on their way, with ten new ones as well, when a store has the seven before them for a second seat
    assert not in_rounds(short_case(clockwork, Brief(10), NINE, late), 2) and in_rounds(short_case(clockwork, Brief(10), NINE, late, marks=Marks(5000, 100)), 2)
    named = replace(NINE, marks=(12,))
    assert in_rounds(short_case(clockwork, Brief(10), named, marks=Marks(5000, 100)), 1) and not in_rounds(short_case(clockwork, Brief(10), named, marks=Marks(5000, 1)), 1)


FAULTS = {1: "the rows of a dead round are taken for good", 2: "a start is written twice", 3: "a new chain keeps the old number", 4: "guesses are said before their verdict",
          5: "rows go on behind a stop token", 6: "a landing place is used again too early", 7: "a seat is taken to hold rows that later ones have written over",
          8: "another guess is sent than the one that was named", 9: "a seat goes back while rounds that name it are under way", 10: "one word more than asked for",
          11: "a cancelled turn's rows go on", 12: "a seat is given away while a turn holds it", 13: "more than eight rows of a turn on their way", 14: "the end of a piece is not waited for",
          15: "a round crosses a multiple of eight places of its chain", 18: "a mark is launched behind what comes after it", 19: "a mark does not wait for its chunk",
          20: "rows go to places without memory", 21: "a seat goes back while a mark of it is under way", 22: "a seat is said to hold rows that the drafter has not taken in",
          23: "a source of guesses is still counted behind its first mistake", 24: "stage B is told of a chain that has not begun",
          30: "the keeper is asked to give way only when a chunk's state is leaving already", 31: "the keeper never hears that the way is free again",
          26: "a copy stands where stage C compares with its own block", 27: "a source has a word where the guesses have left it", 28: "what both sources name is believed no more than the drafter alone",
          40: "a further block is wished for where a copy has a guess under way", 41: "a further block is read as if it stood where the chain began",
          42: "how sure the drafter was of the guesses that a further block goes on from is forgotten", 43: "the block before is taken for the further one",
          34: "a token of a prompt is compared like a guess", 35: "stage C hears of a prompt's chain behind its first round", 36: "a prompt's rounds run ahead of what a next turn could bear",
          37: "the mark at a prompt's end does not wait for its last round"}


@pytest.mark.parametrize("number", FAULTS, ids=lambda n: f"b{n}")
def test_a_spoiled_core_is_found(number: int) -> None:
    spoiled = Clockwork(built("inkling2_run_play", f"BREAK={number}"))
    for k in range(SCENES):
        plan, way, turns = scene(k)
        try:
            check(plan, turns, spoiled.play(plan, way, turns))
        except AssertionError:
            return
    raise AssertionError(f"nobody noticed that {FAULTS[number]}")


def test_a_late_core_is_found() -> None:
    """It says the right words, so only a time line can tell. The last one is wrong, but where a turn is cancelled in the middle of a short prompt, and that is rare."""
    guesses = (test_time_line_of_guesses_that_are_all_wrong, test_time_line_of_guesses_that_are_all_right, test_time_line_of_a_chain_that_breaks)
    cuts = (test_a_prompt_is_cut_into_the_chunks_that_end_first, test_no_other_number_of_chunks_ends_sooner)
    beside = (test_whoever_reads_and_whoever_writes_take_turns,)
    for number, cases in ((16, guesses), (17, cuts), (25, guesses[2:]), (29, (test_time_line_of_a_round_that_waits_for_a_verdict,)), (32, beside), (33, beside),
                          (44, (test_time_line_of_a_chain_that_goes_on,)), (38, (test_a_short_prompt_that_is_cancelled,)), (39, (test_a_short_prompt_goes_before_a_long_one,)),
                          (46, (test_a_reader_has_its_turn_beside_short_prompts,)),
                          (47, (test_time_line_of_a_row_that_is_too_unlikely,))):
        late = Clockwork(built("inkling2_run_play", f"BREAK={number}"))
        for case in cases:
            with pytest.raises(AssertionError):
                case(late)


def test_the_drafter_of_the_clock_is_right_as_often_as_it_says(clockwork: Clockwork) -> None:
    """In every seat. The tuning of the pace rests on it."""
    often = (0.9, 0.8, 0.7, 0.6, 0.6, 0.6, 0.6)
    stage, pace = (0.0, *(1.0,) * 8), Pace(4, 4, False, False, True, 0.0, 0.0, 0.0, 0)
    plan = Plan(3, 3, 2000, ((16, CHUNK),), Table((stage,) * 3, 0.5, ((16, (1.0,) * 3),), (0.0,) * 3, Trust.as_it_says(), (pace,) * 4), 30.0)
    turns = [SceneTurn((3, 1, 4, 1, 5 + i), 100 + i, 1500) for i in range(3)]
    played = clockwork.play(plan, Way(0, 0, 0, (((1000,) * 4,) * 2,) * 3, often), turns)
    check(plan, turns, played)
    texts, seats = {i: [*t.prompt, *truth(t.prompt, t.seed, t.longest, ())] for i, t in enumerate(turns)}, {e.slot: e.turn for e in played.log if e.kind == Kind.STARTED and e.live}
    asked, right = defaultdict[tuple[int, int], int](int), defaultdict[tuple[int, int], int](int)
    for e in (e for e in played.log if e.kind == Kind.BLOCKED):
        for i, guess in enumerate(e.token[:7]):
            if e.pos + 1 + i >= len(texts[seats[e.slot]]):
                break
            asked[e.slot, i] += 1
            right[e.slot, i] += guess == texts[seats[e.slot]][e.pos + 1 + i]
            if guess != texts[seats[e.slot]][e.pos + 1 + i]:
                break
    for (slot, i), n in asked.items():
        assert n < 100 or abs(right[slot, i] / n - often[i]) < 3 * (often[i] * (1 - often[i]) / n) ** 0.5 + 0.02, (slot, i, right[slot, i] / n, n)
    # And so say the counts, box by box: what the drafter was so sure of has stood as often as that.
    boxes = played.tally.drafter.sum(axis=(0, 1, 3))
    for sure, above, (fell, stood) in zip((0.0, *SURE), (*SURE, 1.0), boxes):
        n = fell + stood
        assert n < 100 or sure - 2 / n**0.5 < stood / n < above + 2 / n**0.5, (sure, above, fell, stood)
    assert boxes.sum() > 3000 and (boxes.sum(axis=1) > 100).sum() > 5, boxes


# ---- the counts of the guesses


def test_the_counts_of_a_chain_that_breaks(clockwork: Clockwork) -> None:
    """The case of the time line above, every word of 12 written. Its drafter is right in the first place and wrong in the second, each time, and sure of itself as often as that: 1 and 0.
    So a chain has two judged places, and brings two words: 1 (the answer to the prompt) + 2 + 2 + 2 + 2 + 2 + 1. No four tokens come twice, so nothing is copied."""
    _, _, played = small_case(clockwork, (1.0, *(0.0,) * 6), 0.0, 12, 1.5)
    frame, silent, fell, stood = 0, OTHER.index("nothing"), 0, 1
    assert nonzero(played.tally.drafter) == {(frame, 0, 16, silent, stood): 6, (frame, 1, 0, silent, fell): 5}
    assert not played.tally.copy.any() and not played.tally.unseen


def test_the_scenes_hold_what_they_should(clockwork: Clockwork) -> None:
    """The figures behind the first test: did wrong guesses, dead rounds, quotations, cancels, seats that are used again really happen?"""
    n: dict[str, int] = defaultdict(int)
    for number in range(SCENES):
        plan, way, turns = scene(number)
        played = clockwork.play(plan, way, turns)
        for name, some in (("drafter", nonzero(played.tally.drafter.sum(axis=(1, 2)))), ("copy", nonzero(played.tally.copy.sum(axis=1)))):
            for (writes, other, stood), many in some.items():
                for sort in (WRITES[writes], f"beside {OTHER[other]}", "stood" if stood else "fell"):
                    n[f"guesses, {name}, {sort}"] += many
        for e in played.log:
            if e.kind == Kind.STARTED:
                n["empty rounds" if not e.live else "rounds"] += 1
                n["rounds of copied guesses"] += not e.size and e.hosted != 0
                n["compare with your own block"] += e.after == -2
                n["the chain ends here"] += e.live > 0 and e.after == -1 and not e.size
                n["rounds of a prompt"] += e.size
                n["prompts in rounds"] += e.size and not e.first
                n["prompts in rounds, to their end"] += e.size and e.after == -1
            elif e.kind == Kind.JUDGED and not e.size:
                n["dead rounds"] += e.live == 0
                n["chains that go on"] += e.live > 0 and e.after < 0
            elif e.kind == Kind.SAID:
                n["words"] += e.count
                n[f"end {End(e.end).name}"] += e.end > 0
                n["turns that remember"] += e.end > 0 and e.remembered > 0
            elif e.kind == Kind.WISHED:
                n["wishes for a further block"] += 1
            elif e.kind == Kind.BLOCKED:
                n["further blocks"] += 0.0 in e.sure[:7]
            elif e.kind == Kind.SAVED:
                n["marks"] += 1
                n["marks where chats part"] += e.first
            elif e.kind == Kind.WIDENED:
                n["memory asked for" if e.live else "memory refused"] += 1
    n["prompts in rounds, broken off"] = n["prompts in rounds"] - n["prompts in rounds, to their end"]
    print(dict(n))
    assert n["prompts in rounds, broken off"], dict(n)
    assert all(n[k] >= SCENES // 10 for k in ("dead rounds", "rounds of copied guesses", "compare with your own block", "the chain ends here", "chains that go on", "end STOP", "end LENGTH",
                                              "end CANCELLED", "turns that remember", "empty rounds", "marks", "marks where chats part", "memory asked for", "wishes for a further block", "further blocks", "prompts in rounds, to their end")), dict(n)
    assert n["memory refused"], dict(n)
    guesses = {k: many for k, many in n.items() if k.startswith("guesses")}
    assert len(guesses) == 18 and all(many >= SCENES // 10 for many in guesses.values()), guesses
