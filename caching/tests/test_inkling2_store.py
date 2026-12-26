# SPDX-License-Identifier: Apache-2.0
"""Chats kept in host memory (caching/inkling2_store). The programs under play/ hold the store against models of their own; here they are built, run, and run again with the
store spoiled on purpose: a test that lets one of those pass is no test.

    $PY -m pytest caching/tests/test_inkling2_store.py      no card needed

Its libraries: models/inkling2/build.py --tests inkling2_store_books inkling2_store_played inkling2_store_played_watched.
The GPU tests live in test_inkling2_store_cards.py."""
from __future__ import annotations

import os
import platform
import subprocess

import pytest

from models.inkling2.build import built


def test_books_are_right_over_thousands_of_turns() -> None:
    program = built("inkling2_store_books")
    for seed in (1, 2, 4):
        run = subprocess.run([program, str(seed), "300"], capture_output=True, text=True)
        assert run.returncode == 0, run.stdout


@pytest.mark.parametrize(
    ("spoiled", "says"),
    [
        (1, "find says"),  # a mark behind the shared beginning is good enough
        (2, "a chat at work has lost a mark"),
        (3, " row"),  # a row lies under two seats: one is taken that is gone, or too few are given, or the books count others than lie there, by which seats are free
        (4, "came back as something else"),  # a chat that parted grows in the older one's page
        (5, "not the chat that was used longest ago has gone"),
        (6, "a mark was thinned out that has to stay"),
        (7, "a chat went although that did not make room enough"),
        (8, "is not there"),  # later rows have written over the ones that a turn needs
        (9, "a seat that is free soon is worth waiting for"),
        (18, "what stood in the row that went to another seat"),
        (22, "is not there"),  # a turn goes on before the mark that its seat was filled from
        (27, "rows in 8 bits"),  # a seat's memory ends inside a tile of keys
        (28, "a seat has lost its only row"),
    ],
)
def test_spoiled_books_are_caught(spoiled: int, says: str) -> None:
    run = subprocess.run([built("inkling2_store_books", f"BREAK={spoiled}"), "3", "600"], capture_output=True, text=True)
    assert run.returncode == 1 and says in run.stdout, run.stdout


# ---- the whole store on cards that the processor plays (play/nocard): the same program as below, and no card


def on_played_cards(spoiled: int, seed: int, turns: int, bits: int) -> tuple[bool, str]:
    run = subprocess.run([built("inkling2_store_played", *([f"BREAK={spoiled}"] if spoiled else [])), str(seed), str(turns), str(bits)], capture_output=True, text=True, env={**os.environ, "SEED": str(seed)})
    return run.returncode == 0 and "RESULT PASS" in run.stdout, run.stdout[-1500:]


@pytest.mark.parametrize("bits", [16, 8])
@pytest.mark.parametrize("seed", [1, 2])
def test_every_readable_place_is_right_on_played_cards(seed: int, bits: int) -> None:
    right, said = on_played_cards(0, seed, 60, bits)
    assert right, said


@pytest.mark.parametrize(
    ("spoiled", "says"),
    [
        (10, "of far rows"), (11, "of far rows"), (12, "of rings"), (13, "of rings"), (14, "of histories"), (15, "are not what the text demands"), (16, "of far rows"), (17, ""), (19, "of histories"), (20, "of far rows"),
        (21, "waits for a kernel that waits itself"), (22, "of rings"), (23, "while others wanted the way"), (24, "is taken down while the way is wanted"),
        (26, "of what is seen behind the last row"),
    ],
)
def test_a_spoiled_store_is_caught_on_played_cards(spoiled: int, says: str) -> None:
    """store.cpp, mark.cu and choice.h say which fault each one is."""
    for seed in (1, 2, 3):
        right, said = on_played_cards(spoiled, seed, 30, 8 if spoiled in (10, 26) else 16)
        if not right:
            assert says in said, said
            return
    pytest.fail(f"nobody noticed BREAK {spoiled}")


@pytest.mark.parametrize("spoiled", (0, 25))
def test_the_store_waits_for_its_memory_on_the_host(spoiled: int) -> None:
    """A start begins with that memory and opens the store later. This driver takes a fifth of a second to pin a card's part, one after the other, and what is not pinned cannot be copied to. 25: the store does not wait."""
    program = built("inkling2_store_played", *([f"BREAK={spoiled}"] if spoiled else []))
    run = subprocess.run([program, "1", "10", "16"], capture_output=True, text=True, env={**os.environ, "SEED": "1", "PIN_MS": "200"})
    assert (run.returncode == 0 and "RESULT PASS" in run.stdout) == (not spoiled), run.stdout[-1500:]


@pytest.mark.parametrize(("spoiled", "says"), [(0, "RESULT PASS"), (29, "two threads pin at the same time"), (30, "a piece is pinned right behind another")])
def test_who_pins_leaves_the_driver_to_others(spoiled: int, says: str) -> None:
    """While the store's memory is pinned the weights are read, and every piece of them needs the driver too. This one takes 60 ms for a piece and stops whoever has it twice in a row, or beside another."""
    program = built("inkling2_store_played", *([f"BREAK={spoiled}"] if spoiled else []))
    run = subprocess.run([program, "1", "0", "begun"], capture_output=True, text=True, env={**os.environ, "SEED": "1", "PIN_MS": "60", "PIN_APART": "1"})
    assert says in run.stdout and (run.returncode == 0) == (not spoiled), run.stdout[-1500:]


@pytest.mark.parametrize(("spoiled", "racing"), [(0, False), (15, True)])
def test_no_thread_touches_what_another_may_be_writing(spoiled: int, racing: bool) -> None:
    """The compiler's checker looks at every byte the threads touch, the streams' too. 15: pages are copied out before the rows are written."""
    program = built("inkling2_store_played_watched", *([f"BREAK={spoiled}"] if spoiled else []))
    run = subprocess.run(["setarch", platform.machine(), "-R", program, "1", "12", "16"], capture_output=True, text=True, env={**os.environ, "TSAN_OPTIONS": "halt_on_error=1"})  # -R: it cannot bear addresses that change
    assert ("WARNING: ThreadSanitizer: data race" in run.stderr) == racing, run.stderr[:3000]
    assert racing or "RESULT PASS" in run.stdout, run.stdout + run.stderr[-1500:]
