# SPDX-License-Identifier: Apache-2.0
"""GPU store diagnostics, including intentionally faulty kernels.

Use an isolated test GPU and build inkling2_store_cards with --tests.
"""
from __future__ import annotations

import subprocess

import pytest
import torch

from models.inkling2.build import built


# ---- on a card, which plays the twelve

a_card = pytest.mark.skipif(not torch.cuda.is_available(), reason="NOT CHECKED: needs a card")


def on_cards(spoiled: int, seed: int, turns: int, bits: int) -> tuple[bool, str]:
    run = subprocess.run([built("inkling2_store_cards", *([f"BREAK={spoiled}"] if spoiled else [])), str(seed), str(turns), str(bits)], capture_output=True, text=True)
    return run.returncode == 0 and "RESULT PASS" in run.stdout, run.stdout[-1500:]


@a_card
@pytest.mark.parametrize("bits", [16, 8])
@pytest.mark.parametrize("seed", [1, 2])
def test_every_readable_place_is_right(seed: int, bits: int) -> None:
    """8: keys and values as they lie in 8 bits, eight places together, and two lines in FP16 beside them."""
    right, said = on_cards(0, seed, 60, bits)
    assert right, said


@a_card
@pytest.mark.parametrize("spoiled", (*range(10, 18), 19, 20, 22, 23, 24, 26))
def test_a_spoiled_store_is_caught(spoiled: int) -> None:
    """Faults of timing do not show in every run, so three beginnings may try."""
    assert not all(on_cards(spoiled, seed, 60, 8 if spoiled in (10, 26) else 16)[0] for seed in (2, 1, 3)), f"nobody noticed BREAK {spoiled} (store.cpp and mark.cu say which fault that is)"


@a_card
def test_a_store_whose_kernel_comes_late_is_caught() -> None:
    """The product's graphs wait for each other from card to card. BREAK 21 launches the store's own kernel for the first time while one of them stands, and that launch waits for an empty card."""
    right, said = on_cards(21, 1, 1, 16)
    assert not right and "waits for a kernel that waits itself" in said, said
