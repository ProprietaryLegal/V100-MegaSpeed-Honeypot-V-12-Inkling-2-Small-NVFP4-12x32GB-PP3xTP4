# SPDX-License-Identifier: Apache-2.0
"""The hand-off of chunks between two boards: every byte of many chunks, with the sender or the receiver late, on both roads, and builds spoiled on purpose. Both ends on one card.
Its libraries: models/inkling2/build.py --tests inkling2_read_hop."""
from __future__ import annotations

import sys
import time
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "kernels/inkling2_read_hop"))
from read_hop import Hop  # noqa: E402
from travel import MIB, travel  # noqa: E402

from models.inkling2.build import built  # noqa: E402

SPOILED = {1: "landed before the last piece", 2: "the landing set written before it is empty", 3: "the ring written over before it was read", 4: "the last piece in the wrong place",
           5: "copied before the bytes were made", 6: "the sender's buffers free too early"}


def both_ends() -> tuple[torch.device, torch.device]:
    torch.cuda.set_per_process_memory_fraction(3 / 24)
    return torch.device("cuda", 0), torch.device("cuda", 0)


@pytest.mark.parametrize("direct", [False, True], ids=["by host", "direct"])
@pytest.mark.parametrize("late", ["nobody", "sender", "receiver"])
def test_every_byte(direct: bool, late: str) -> None:
    assert travel(built("inkling2_read_hop"), *both_ends(), direct=direct, chunks=12, late=late) == []


@pytest.mark.parametrize("direct", [False, True], ids=["by host", "direct"])
def test_abort_ends_every_wait(direct: bool) -> None:
    source, target = both_ends()
    hop = Hop(built("inkling2_read_hop"), source, torch.zeros(MIB, dtype=torch.uint8, device=target), 2, MIB, 0 if direct else 2 * MIB)
    receiver = torch.cuda.Stream(target)
    hop.landed(0, receiver)
    time.sleep(0.2)
    assert not receiver.query(), "nothing was sent, and the receiver goes on"
    hop.abort()
    until = time.monotonic() + 10
    while not receiver.query():
        assert time.monotonic() < until, "still waiting 10 s after the abort"
        time.sleep(0.01)
    hop.close()


@pytest.mark.parametrize("fault", SPOILED, ids=list(SPOILED.values()))
def test_sees_every_fault(fault: int) -> None:
    lib = built("inkling2_read_hop", f"BREAK={fault}")
    said = [w for direct in ((False,) if fault == 3 else (False, True)) for late in ("receiver", "sender") for w in travel(lib, *both_ends(), direct=direct, chunks=6, late=late)]
    print(SPOILED[fault], "->", said[:3])
    assert said, f"the test does not see: {SPOILED[fault]}"
