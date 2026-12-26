# SPDX-License-Identifier: Apache-2.0
"""The runner itself, its threads, its pinned memory and its Python side, on stages that are carried by threads. No card.

    INK_REAL_SCENES=60 $PY -m pytest models/inkling2/tests/test_run_threads.py        its libraries: models/inkling2/build.py --tests inkling2_run inkling2_run_threads
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from models.inkling2.build import built
from models.inkling2.run.diary import Kind
from models.inkling2.run.play.cards import Lost, PainsC, Real, Silent, Stand
from models.inkling2.run.play.clockwork import SceneTurn, Way
from models.inkling2.run.play.scenes import check, hurried, lanes, scene, truth
from models.inkling2.run.plan import Brief, Plan
from models.inkling2.run.run import A_CARD, Broken, Post, PostC, Runner, Threads
from models.inkling2.talk import Sampling, Turn

SCENES = int(os.environ.get("INK_REAL_SCENES", "40"))


@pytest.fixture(scope="module")
def stand() -> Stand:
    return Stand(built("inkling2_run"), built("inkling2_run_threads"), seats=12)  # the most a crowded scene has


def whole(plan: Plan, turns: list[SceneTurn], real: Real) -> None:
    """The words are right in the diary, and what came out at the front end is what the diary says."""
    check(plan, turns, real.played)
    for i in range(len(turns)):
        at_the_front = [t for k, w in real.words if k == i for t in w.tokens]
        in_the_diary = [t for e in real.played.log if e.kind == 8 and e.turn == i for t in e.token[: e.count]]
        assert at_the_front == in_the_diary
        assert [w.end is not None for k, w in real.words if k == i].count(True) == 1


@pytest.mark.parametrize("threads", [Threads(), Threads(A_CARD), Threads(((None,) * 4,) * 3), Threads(((0,) * 4, (0,) * 4, (1,) * 4))], ids=["a thread a board", "a thread a card", "one thread", "two threads"])
def test_words(stand: Stand, threads: Threads) -> None:
    for number in range(SCENES):
        plan, way, turns = hurried(*scene(number), by=10)
        real = stand.play(plan, way, turns, threads=threads)
        try:
            whole(plan, turns, real)
        except AssertionError as error:
            raise AssertionError(f"scene {number}: {error}") from error


def test_words_of_many_turns_at_once(stand: Stand) -> None:
    for number in range(SCENES // 4):
        plan, way, turns = hurried(*scene(number, crowd=True), by=10)
        try:
            whole(plan, turns, stand.play(plan, way, turns, threads=Threads(A_CARD)))
        except AssertionError as error:
            raise AssertionError(f"scene {number}: {error}") from error


def test_hundreds_of_turns_on_one_runner(stand: Stand) -> None:
    for number in range(SCENES // 10):
        plan, way, turns = lanes(number)
        whole(plan, turns, stand.play(plan, way, turns))


def test_a_mark_that_is_never_over_is_named() -> None:
    """The launches of a mark are found by the last three bits of its number, as they were until a run of twenty minutes stood still: of a reader's mark that waits behind its chunk while eight later ones come and go,
    stage C launches another one's. The store never has it whole, its place is lost, and the runner cannot end. Or somebody goes on from a mark that was made too early."""
    stand = Stand(built("inkling2_run", "BREAK=45"), built("inkling2_run_threads"), seats=10)
    for number in range(SCENES):
        plan, way, turns = lanes(number)
        plan = plan.with_(patience_s=1.0)
        try:
            whole(plan, turns, stand.play(plan, way, turns))
        except Broken as fault:
            assert "has not taken mark" in str(fault)
            return
        except AssertionError:
            continue
    raise AssertionError("nobody noticed")


def test_threads_have_names_and_processors(stand: Stand) -> None:
    plan, may, (*_, own) = scene(3)[0], os.sched_getaffinity(0), sorted(os.sched_getaffinity(0))
    post, cards = stand.given(plan, [PainsC()] * 12)
    with Runner(stand.runner, plan, post, cards, stand.calls, Threads(A_CARD, own), now=stand.now()):
        tasks = {(task / "comm").read_text().strip(): os.sched_getaffinity(int(task.name)) for task in Path("/proc/self/task").iterdir()}
    assert {name: on for name, on in tasks.items() if name.startswith("ink")} == {"ink decides": {own}, **{f"ink launch {i}": may for i in range(12)}}
    with pytest.raises(ValueError, match="a processor that this process may not use"):
        Runner(stand.runner, plan, post, cards, stand.calls, Threads(A_CARD, 1000), now=stand.now())
    with pytest.raises(ValueError, match="no such threads"):
        Runner(stand.runner, plan, post, cards, stand.calls, Threads(((0,) * 4, (1,) * 4, (3,) * 4)))


def one_long_turn() -> tuple[Plan, Way, list[SceneTurn]]:
    plan, way, _ = hurried(*scene(3), by=10)
    return plan.with_(patience_s=2.0, longest=400), way, [SceneTurn((3, 1, 4, 1, 5), 99, 300)]


@pytest.mark.parametrize(("silent", "says"), [
    (Silent(0, 1, 9), "card 1 of stage B (0x51200009"), (Silent(1, 3, 12), "card 3 of stage C (0x5120000c"),
    (Silent(2, 0, 7), "a round has ended without a verdict (stage C, round 7)")], ids=["A", "B", "C"])
def test_a_silent_card_is_named(stand: Stand, silent: Silent, says: str) -> None:
    """The next board, or the host, waits in vain. The runner stops for good, says who waited for what, and gives no turn an end that it has not come to."""
    plan, way, turns = one_long_turn()
    real = stand.play(plan, way, turns, silent=silent, limit_us=300_000)
    assert says in real.broken
    words = [t for _, w in real.words for t in w.tokens]
    assert words == truth(turns[0].prompt, turns[0].seed, 300, ())[: len(words)] and all(w.end is None for _, w in real.words)


@pytest.mark.parametrize("behind", ["a round", "the last chunk"])
def test_no_word_made_behind_a_fault_is_told(stand: Stand, behind: str) -> None:
    """The card's word of its fault and the wrong word that was made behind it come to the host within nanoseconds, so one look of the runner's finds both."""
    plan, way, turns = one_long_turn()
    right = truth(turns[0].prompt, turns[0].seed, 300, ())
    answered = [e.of for e in stand.play(plan, way, turns).played.log if e.kind == Kind.JUDGED and e.size]
    for lost in [Lost(step=n) for n in range(4, 34)] if behind == "a round" else [Lost(chunk=answered[-1])] * 10:
        real = stand.play(plan, way, turns, lost=lost)
        words = [t for _, w in real.words for t in w.tokens]
        assert "waited in vain: card 0 of stage C" in real.broken, f"{lost}: nobody has said that a card waited in vain"
        assert words == right[: len(words)] and len(words) < 300, f"{lost}: the last word told was made of nothing"
        assert lost.step or not words, f"{lost}: a first word made of nothing was told"


def test_a_launch_that_fails_is_named(stand: Stand) -> None:
    plan, way, turns = one_long_turn()
    stand.lib.play_bad_launch(150)
    try:
        real = stand.play(plan, way, turns, limit_us=300_000)
    finally:
        stand.lib.play_bad_launch(0)
    assert "ended with CUDA error 702" in real.broken and "a launch on card" in real.broken


def test_the_front_end_is_told_what_cannot_be(stand: Stand) -> None:
    plan, way, turns = one_long_turn()
    stand.play(plan, way, turns[:0])
    cards = [[stand._on(stand.cards[i * 4 + k], plan) for k in range(4)] for i in range(3)]
    post = Post(*(getattr(stand.post.post, field[0]) for field in PostC._fields_))

    def turn(name: str, tokens: list[int]) -> Turn:
        prompt = np.array(tokens, np.int32)
        prompt.flags.writeable = False
        return Turn(name, prompt, Sampling(0.0, 1.0, 0, 0.0, 1), frozenset(), 50)

    with Runner(stand.runner, plan, post, cards, stand.calls, now=stand.now()) as desk:
        with pytest.raises(ValueError, match="has room for 400"):
            desk.submit(turn("long", [1] * 400))
        with pytest.raises(ValueError, match="the model knows"):
            desk.submit(turn("strange", [1, -1]))
        desk.submit(turn("one", [1, 2, 3]))
        with pytest.raises(ValueError, match="still being answered"):
            desk.submit(turn("one", [1, 2, 3]))
        desk.cancel("nobody")
        got: list[int] = []
        while True:
            words = desk.words(5.0)
            assert words
            got += [t for w in words for t in w.tokens]
            if words[-1].end:
                break
        assert got == truth((1, 2, 3), 1, 50, ())
        desk.submit(turn("one", [1, 2, 3, *got, 4]))  # the name is free again; the chat goes on
        assert desk.words(5.0)[0].remembered == 3 + 50 - 1
    with pytest.raises(ValueError, match="launches do not fit"):
        Runner(stand.runner, plan, post, cards[::-1], stand.calls)
    with pytest.raises(ValueError, match="nobody has said where stage C keeps its seats"):
        Runner(stand.runner, plan.with_(brief=Brief(40)), post, cards, stand.calls)
