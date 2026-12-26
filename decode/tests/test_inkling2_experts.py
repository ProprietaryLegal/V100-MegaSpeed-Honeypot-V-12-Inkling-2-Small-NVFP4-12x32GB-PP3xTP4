# SPDX-License-Identifier: Apache-2.0
"""The experts' half of a layer (route, up, down, send) of Inkling 2 Small on one card: real weights, golden rows of the maker's code in FP32, nine builds spoiled on purpose.
Its libraries: models/inkling2/build.py --tests inkling2_experts."""
from __future__ import annotations

import ctypes
import sys
from pathlib import Path

import pytest
import torch

KERNEL = Path(__file__).resolve().parent.parent / "kernels" / "inkling2_experts"
sys.path.insert(0, str(KERNEL))
import bench  # noqa: E402
import cases  # noqa: E402

from models.inkling2.build import built  # noqa: E402
from models.inkling2.places import CASES, GOLDEN  # noqa: E402

DEVICE = torch.device("cuda")
SPOILED = {1: "the scales of neighbouring groups are swapped", 2: "gate and up are swapped", 3: "one neighbour misses the last 32 channels", 4: "of two equal scores the higher number wins",
           5: "the routes' weights are divided by a sum of seven", 6: "a row that is not live is sent", 7: "activations are used before they have come", 8: "the last ninth of every sum is left out",
           9: "the buffers do not take turns"}


def library(*defines: str) -> bench.Library:
    return bench.Library(built("inkling2_experts", *defines))


def case(layer: int) -> bench.Case:
    path = CASES / f"experts/L{layer:02d}.pt"
    if not path.exists():
        cases.make(GOLDEN, path)
    return bench.Case.load(path, DEVICE)


@pytest.mark.parametrize("layer", [0, 1, 5])
def test_right(layer: int) -> None:
    wrong, worst = bench.everything(library(), bench.PACKS, case(layer), DEVICE)
    print(f"layer {layer}: of the BF16 run's error on the same row the worst part has {worst.part:.3f}, the worst sum {worst.whole:.3f}; a route's weight is off by {worst.weight:.1e} at most")
    assert wrong == []


@pytest.mark.parametrize("broken", SPOILED, ids=[f"{n}-{what.replace(' ', '-')}" for n, what in SPOILED.items()])
def test_sees_a_spoiled_kernel(broken: int) -> None:
    wrong, _ = bench.everything(library(f"BREAK={broken}"), bench.PACKS, case(1), DEVICE, cards=(2,))
    print(broken, SPOILED[broken], "->", len(wrong), wrong[:2])
    assert wrong, f"the test does not see: {SPOILED[broken]}"


def test_a_wait_in_vain_ends() -> None:
    """A block that never publishes: the launch ends by itself, says who was missing, sends nothing, and makes every later launch of the graph return at once."""
    lib, c = library("BREAK=10"), case(0)
    b, pack = bench.Bench(lib, DEVICE), bench.Pack.load(lib, bench.PACKS, 0, 0, DEVICE)
    wrong = b.launch(pack, c.x_m[:3])
    assert int(b.status) == 0x0E470007 and any("status 0xe470007" in w for w in wrong)
    assert int(b.round[3]) == 0
    assert all(bool((m.view(torch.int16) == 0x5A5A).all()) for m in (b.part, *b.mail))


def test_refuses_what_it_cannot_do() -> None:
    lib = library()
    b = bench.Bench(lib, DEVICE)
    some = torch.zeros(1 << 20, dtype=torch.uint8, device=DEVICE)
    good = bench.Args(**{n: some.data_ptr() for n in ("round", "x", "router", "bias", "up_gs", "down_gs", "experts", "scratch", "table", "part", "status")}, mail=(ctypes.c_void_p * 3)(*[some.data_ptr()] * 3), limit=1)
    stream = torch.cuda.current_stream().cuda_stream
    for name in ("round", "x", "router", "bias", "up_gs", "down_gs", "experts", "scratch", "part", "status"):
        for value in (None, some.data_ptr() + 2):
            bad = bench.Args.from_buffer_copy(good)
            setattr(bad, name, value)
            assert lib.c.inkling2_experts(ctypes.byref(bad), stream) == 1, name
    bad = bench.Args.from_buffer_copy(good)
    bad.limit = 0
    assert lib.c.inkling2_experts(ctypes.byref(bad), stream) == 1
    assert lib.c.inkling2_experts(None, stream) == 1
    del b
