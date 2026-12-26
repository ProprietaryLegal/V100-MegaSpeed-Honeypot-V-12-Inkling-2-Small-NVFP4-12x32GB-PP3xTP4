# SPDX-License-Identifier: Apache-2.0
"""The settle of Inkling 2 Small on one card that plays four: the maker's rows, the packed weights, FP64 for the exact values, thirteen builds spoiled on purpose.
Its libraries: models/inkling2/build.py --tests inkling2_settle."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

KERNEL = Path(__file__).resolve().parent.parent / "kernels" / "inkling2_settle"
sys.path.insert(0, str(KERNEL))
from settle_cases import Case  # noqa: E402
from settle_check import a_letter_missing, against_the_maker, chain, everything, no_number, nobody_home, order_matters  # noqa: E402
from settle_golden import WINDOWS, load, there  # noqa: E402
from settle import CARDS, Library  # noqa: E402

from models.inkling2.build import built  # noqa: E402

DEVICES = [torch.device("cuda", 0)] * CARDS
MEMORY = 3e9  # bytes this test takes at the most: the buffers of 94 settles for four cards, twice where every byte is compared
SPOILED = {1: "the order of the four parts depends on the card", 2: "lag 2 takes the row of lag 3", 3: "history one place off", 4: "the last block's sums left out", 5: "a new partial begins with the old one",
           6: "the last completed block left out of the mix", 7: "card 3's letter not emptied", 8: "the third input written over the second", 9: "the completed block stored raw",
           10: "the exchange never emptied", 11: "rows before position 0 not zero", 12: "the new block's score not divided by its size", 13: "a dead row written"}


@pytest.fixture(scope="module")
def lib() -> Library:
    torch.cuda.set_per_process_memory_fraction(MEMORY / torch.cuda.get_device_properties(0).total_memory)
    return Library(built("inkling2_settle"))


def case_of(text: str, row: int, first: int = 0, last: int | None = None) -> Case:
    whole = there(text, row)
    if whole < 6:
        pytest.skip(f"only {whole} layers of {text} are there")
    return load(text, row, first, last or whole)


@pytest.mark.parametrize("text,row", [(t, w) for t, ws in WINDOWS.items() for w in ws])
def test_the_makers_rows(lib: Library, text: str, row: int) -> None:
    case = case_of(text, row)
    said, errors = chain(lib, case, DEVICES, (1, 2, 3, 2, 8), strict=text == "chat")
    assert said == []
    assert against_the_maker(case, errors) == []


@pytest.mark.parametrize("cut", [(1,) * 16, (8, 8), (7, 5, 4)], ids=str)
def test_however_the_rows_are_cut(lib: Library, cut: tuple[int, ...]) -> None:
    assert chain(lib, case_of("code", 1016, 3, 6), DEVICES, cut, slot=2)[0] == []


def test_start_of_a_text(lib: Library) -> None:
    assert chain(lib, case_of("chat", 38, 0, 3), DEVICES, (1, 1, 2, 4, 8), base=0)[0] == []


def test_late_letters(lib: Library) -> None:
    assert chain(lib, case_of("code", 1644, 0, 2), DEVICES, (8, 1), late=True)[0] == []


@pytest.mark.parametrize("check", [nobody_home, a_letter_missing, order_matters, no_number])
def test_edges(lib: Library, check) -> None:
    assert check(lib, case_of("chat", 38, 0, 2), DEVICES) == []


@pytest.mark.parametrize("broken", SPOILED, ids=list(SPOILED.values()))
def test_sees_a_spoiled_kernel(broken: int) -> None:
    torch.cuda.set_per_process_memory_fraction(MEMORY / torch.cuda.get_device_properties(0).total_memory)
    # layers 3 to 7: three inputs (5), a block completed (5) and mixed in (6, 7), a new partial where an old one stands (6)
    said = everything(Library(built("inkling2_settle", f"BREAK={broken}")), [case_of("code", 1016, 3, 8)], DEVICES, say=lambda s: None, stop=True)
    print(broken, SPOILED[broken], "->", said[:2])
    assert said, f"the test does not see: {SPOILED[broken]}"
