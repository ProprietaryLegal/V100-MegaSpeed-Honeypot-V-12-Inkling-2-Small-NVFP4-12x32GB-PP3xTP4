# SPDX-License-Identifier: Apache-2.0
"""What a conversation finds at its first chunk: nothing behind it, whoever had its seat before, and nobody else's memory touched. The other launches of this library are tested where they work,
in a whole text through the boards (models/inkling2/chunk/through.py). Its libraries: models/inkling2/build.py --tests inkling2_read_edge."""
from __future__ import annotations

import ctypes
import itertools
import math
from pathlib import Path

import pytest
import torch

from models.inkling2.build import built
from models.inkling2.engine.clib import filled, structs
from models.inkling2.engine.kernels import distance

CLEAR = structs((Path(__file__).resolve().parents[1] / "kernels/inkling2_read_edge/read_edge.h").read_text())["InkReadClear"]
SEATS, MINE = 3, 1
SPOILED = {8: "the rings of conversation 0 are cleared, whoever begins", 9: "every chunk clears them", 10: "the last bytes of a ring are left",
           11: "what lies between a conversation's ring and the next one's is cleared too"}


def left(library: Path, pos: int, live: int) -> list[set[int]]:
    """The seats that have lost all they remembered, and those that have lost anything, after a chunk of seat MINE at `pos` with so many live rows. The rings of a seat lie side by side, as a
    store lays them out, and one kind lies seat behind seat, as the engine has them."""
    device = torch.device("cuda", 0)
    torch.cuda.set_per_process_memory_fraction(1 / 24)
    kinds, own = [(32, 512), (2, 32, 4608)] * 2, torch.full((SEATS, 32, 512), 7.0, dtype=torch.float16, device=device)
    sizes = [math.prod(shape) for shape in kinds]
    seats = torch.full((SEATS, sum(sizes) + 4096), 7.0, dtype=torch.float16, device=device)
    rings = [seats[:, at : at + n] for at, n in zip(itertools.accumulate(sizes, initial=0), sizes)] + [own]
    table = torch.tensor([[ring.data_ptr(), ring[0].numel() * 2, distance(ring)] for ring in rings], dtype=torch.int64, device=device)
    head = torch.zeros(16, dtype=torch.int32, device=device)
    head[:4] = torch.tensor([1, MINE, pos, live])
    args = filled(CLEAR, {"head": head, "ring": table, "rings": len(rings), "pad": 0})
    assert ctypes.CDLL(str(library)).inkling2_read_clear(ctypes.byref(args), ctypes.c_void_p(torch.cuda.current_stream(device).cuda_stream)) == 0
    gone = torch.stack([(ring == 0).reshape(SEATS, -1).float().mean(1) for ring in rings]).cpu()  # [ring][seat]: how much of it is 0
    between = (seats[:, -4096:] == 0).any(1).cpu()  # behind a seat's last ring, before the next seat: nobody's
    return [{seat for seat in range(SEATS) if bool((gone[:, seat] == 1).all())}, {seat for seat in range(SEATS) if bool((gone[:, seat] > 0).any() or between[seat])}]


def whole(library: Path) -> list[str]:
    said = []
    for pos, live, want in ((0, 5, {MINE}), (0, 1024, {MINE}), (64, 5, set()), (0, 0, set())):
        if (got := left(library, pos, live)) != [want, want]:
            said.append(f"a chunk of {live} at {pos}: seats without a memory {got[0]}, touched {got[1]}, and should be {want}")
    return said


def test_a_beginning_has_nothing_behind_it() -> None:
    assert whole(built("inkling2_read_edge")) == []


@pytest.mark.parametrize("fault", SPOILED, ids=list(SPOILED.values()))
def test_sees_every_fault(fault: int) -> None:
    said = whole(built("inkling2_read_edge", f"BREAK={fault}"))
    print(SPOILED[fault], "->", said[:2])
    assert said, f"the test does not see: {SPOILED[fault]}"
