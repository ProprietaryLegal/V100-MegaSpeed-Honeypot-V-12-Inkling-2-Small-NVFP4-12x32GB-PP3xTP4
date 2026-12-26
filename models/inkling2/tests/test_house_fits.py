# SPDX-License-Identifier: Apache-2.0
"""Does a start fit (house/fits.py)? Held against what the driver said was free when everything stood, in the runs of 2026-12-26 (the lines "MEMORY free behind the graphs" of their logs), and
against the start line that would not have fitted. No card, and no file but the packs' lists."""
from __future__ import annotations

import argparse
import re
import shutil
import weakref
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace

import pytest

from models.inkling2.house import recorded
from models.inkling2.house.product import Product
from models.inkling2.memory import budget
from models.inkling2.places import PACKS

LEARNT = PACKS.with_name("pack-89")  # the dense matrices lie there as the kernels read them, wide in 8 bits, out in 9
TWELVE = "--cards 0,1,2,3/4,5,6,7/8,9,10,11 --held --recorded --longest 425000 --largest 4096 --kept 24"
SECOND = f"{TWELVE} --pack {LEARNT} --bits 8/9 --far-bits 8 --lists --seats 8 --at-once 8"  # the second full run


def product(words: str) -> Product:
    ask = argparse.ArgumentParser()
    Product.options(ask)
    return Product.of(ask.parse_args(f"--desk desk --libs libs {words}".split()))


def left(p: Product) -> list[float]:
    return [d.left / 1e9 for _, d in sorted(p.devices().items())]


SMALLER = (budget.drafter_bytes(11) - budget.drafter_bytes(4)) / 1e9  # the drafter kept its own matrices in 11 bits in the runs below, and has them in 4 since: so much more is free on stage C now


HALVED = 4 * (4 << 20) / 1e9  # and a row had 8 MiB of a stage C card under each of the drafter's four far lines, FP16 beside lines in 8 bits; they lie in 8 bits since and get 4


def test_what_was_free_on_twelve_cards(tmp_path: Path) -> None:
    """development run 1, 09:29:54Z: 1.10 on every card of board P, 2.74 on X, 1.99 on three of Y and 1.81 on its last. That one held the files of a layer and of the head until all kernels stood, 0.18 GB too long,
    which is mended. The head was asked in one step then: this pack has no small copy of it."""
    shutil.copy(PACKS / "SUMS.json", tmp_path)
    p = product(f"{TWELVE} --pack {tmp_path} --bits 11 --seats 4 --at-once 4 --rows 32")
    assert 0.33 < SMALLER < 0.36 and left(p) == pytest.approx([1.10] * 4 + [2.74] * 4 + [1.99 + SMALLER] * 4, abs=0.03)
    assert f"GB free on each device when everything stands, reckoned for V100s: {p.free()}" in p.text()
    a, c = (p.devices()[n] for n in (0, 8))
    assert 0.2e9 < a.left - a.least < 0.35e9 and c.left == c.least  # board P: 17 layers' new matrices of 33 MB stand beside the plain ones for a moment, when most work rooms are not there yet


def test_what_was_free_in_the_second_full_run() -> None:
    """development run 2, 15:20:01Z, the drafter in 4 bits and the head in two steps: 0.61 GB on every card of board P, 1.99 on X, 0.62 on Y."""
    assert left(product(f"{SECOND} --rows 48")) == pytest.approx([0.61] * 4 + [1.99] * 4 + [0.62 + 48 * HALVED] * 4, abs=0.03)


def test_dense_matrices_that_stay_opened() -> None:
    """By hand: 3,872 and 4,608 rows of 4,608 and 1,536 numbers in FP16 are 49.8 MB a layer and card, 16 layers of board X; and the one place of 35.7 MB is not needed there."""
    plain, stay = (left(product(f"{SECOND} --rows 48{words}")) for words in ("", " --opened 1"))
    assert [a - b for a, b in zip(plain, stay)] == pytest.approx([0] * 4 + [16 * 0.0498 - 0.0357] * 4 + [0] * 4, abs=0.05)
    assert 1.1 < stay[4] < 1.3


def test_what_was_free_on_one_board() -> None:
    """We measured 6.17 GB in a development run with 14 layers. The reckoning may be too careful, by the ends of segments that three stages on one card share."""
    p = product(f"--stages 0 4 10 --last 14 --cards 0,1,2,3 --held --recorded --longest 7168 --largest 1024 --kept 2 --pack {LEARNT} --bits 8/9 --far-bits 8 --lists --seats 3 --at-once 3 --rows 3")
    assert all(6.17 - 0.25 < one < 6.17 + 0.02 for one in left(p))


def test_the_line_that_would_not_have_fitted() -> None:
    """The second full run was to have 54 rows: on board Y that was 84 MB a row and card, more than there was with the drafter in 11 bits. With its weights in 4 bits and its far keys in 8 a row is 67 MB there,
    and board P is full first: a row is 33.6 MB of a card, and the 0.61 GB that were free with 48 rows hold 13 more above the 0.15 that must stay."""
    with pytest.raises(ValueError, match=r"device 0 would have -0\.\d\d GB left, 0\.15 is the least") as why:
        product(f"{SECOND} --rows 70")
    found = re.search(r"--rows (\d+) would fit", str(why.value))
    assert found and 48 + 12 <= (most := int(found[1])) <= 48 + 14
    assert min(left(product(f"{SECOND} --rows {most}"))) >= 0.15
    with pytest.raises(ValueError, match=f"--rows {most} would fit"):
        product(f"{SECOND} --rows {most + 1}")


def test_forty_rows_fit() -> None:
    """By hand, main, 12:12Z: at least 0.36 GB on board Y; since then 0.48 are given back on its last card."""
    free = left(product(f"{SECOND} --rows 40"))
    assert min(free) > 0.36 and min(free[8:]) > 0.36 + 0.48 + SMALLER


def test_a_chat_too_long_for_any_number_of_rows() -> None:
    with pytest.raises(ValueError, match="no number of --rows would"):
        product(f"{TWELVE} --longest 1040000 --bits 11 --seats 4 --at-once 4")


def test_nobody_holds_the_last_site() -> None:
    """A site knows the memory of the packs' files. While one is held, `lean` cannot give that memory back."""

    class Site:
        pass

    seen: list[weakref.ref[Site]] = []

    def sites(_slot: int) -> Iterator[list[Site]]:
        for _layer in range(2):
            four = [Site() for _ in range(4)]
            seen.extend(map(weakref.ref, four))
            yield four

    made: list[int] = []
    recorded._matrices(SimpleNamespace(round_sites=sites, cards=()), SimpleNamespace(matrices=lambda _c: made.append(1)))  # type: ignore[arg-type]
    assert len(made) == len(seen) == 8 and not any(one() for one in seen)
