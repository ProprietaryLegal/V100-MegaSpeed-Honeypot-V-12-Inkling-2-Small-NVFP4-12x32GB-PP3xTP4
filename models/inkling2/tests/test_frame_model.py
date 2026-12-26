# SPDX-License-Identifier: Apache-2.0
"""The running frame (engine/FRAME.md) as a small world: every order of events of every scene is walked through and none may send a wrong word, write over what is still to be read, or stand still;
and every rule of the frame, taken away, must be missed. No card, no library.

    INK_WALKS=all $PY -m pytest models/inkling2/tests/test_frame_model.py        ten and a half minutes on one processor; without the word two and a half, and the eight largest worlds are left out

What must come out is the toy's own text, written one token at a time (model/toy.py); the world is held against it word by word.
"""
from __future__ import annotations

import os
from collections.abc import Iterable

import pytest

from models.inkling2.engine.model.rules import SCENES, WITHOUT
from models.inkling2.engine.model.walk import Walked, through
from models.inkling2.engine.model.world import say

LARGE = {"one turn, any guesses", "a chain of five places", "two write at once", "one reads while one writes", "a chain without an end, two rows a round", "a chain without an end, graphs in lines",
         "B works on dead rounds", "the living chain is raised after the verdict"}


def worlds(names: Iterable[str]) -> list[object]:
    left_out = pytest.mark.skipif(os.environ.get("INK_WALKS") != "all", reason="NOT CHECKED: a large world, INK_WALKS=all walks through it")
    return [pytest.param(name, marks=left_out if name in LARGE else ()) for name in names]


def told(walked: Walked) -> str:
    return "\n".join([str(walked), *(f"{i:3d}. {say(label)}" for i, label in enumerate(walked.path, 1))])


@pytest.mark.parametrize("name", worlds(SCENES))
def test_no_order_of_events_breaks_the_frame(name: str) -> None:
    walked = SCENES[name].walk()
    assert walked.whole and not walked.broken and walked.ends, told(walked)


@pytest.mark.parametrize("name", worlds(WITHOUT))
def test_a_rule_that_is_taken_away_is_missed(name: str) -> None:
    without = WITHOUT[name]
    walked = without.walk()
    assert (walked.broken.kind if walked.broken else None) == without.fault and (walked.broken or walked.whole), told(walked)


def test_no_two_states_are_taken_for_one() -> None:
    """The walk tells states apart by Python's hash of them. With the states themselves it must find as many."""
    frame = SCENES["a stop token"].frame()
    by_hash, by_itself = (through(frame.begin(), frame.moves, frame.done, exact=exact) for exact in (False, True))
    assert (by_hash.states, by_hash.moves, by_hash.depth) == (by_itself.states, by_itself.moves, by_itself.depth)
