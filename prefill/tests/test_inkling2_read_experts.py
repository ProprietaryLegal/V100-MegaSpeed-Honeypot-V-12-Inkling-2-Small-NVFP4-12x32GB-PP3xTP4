# SPDX-License-Identifier: Apache-2.0
"""The experts of a chunk of reading on one card: real rows of a public court opinion, real weights, expected values from the maker's code and from FP32 arithmetic on the
published weights. Every kernel spoiled on purpose has to be found out before the good one counts.
Its libraries: models/inkling2/build.py --tests inkling2_read_experts inkling2_experts."""
from __future__ import annotations

import sys
from functools import cache
from pathlib import Path

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import load_file

KERNEL = Path(__file__).resolve().parents[1] / "kernels" / "inkling2_read_experts"
sys.path[:0] = [str(KERNEL.parents[2]), str(KERNEL)]
import check  # noqa: E402
import kit  # noqa: E402
import truth  # noqa: E402
from bind import Library  # noqa: E402
from check import Chunk  # noqa: E402
from models.inkling2 import shape as s  # noqa: E402
from models.inkling2.build import built  # noqa: E402

DEVICE = torch.device("cuda")
torch.cuda.set_per_process_memory_fraction(2.9 / 24)  # the card is shared
TEXT = "opinion"
GRAPHS = (64, 256, 512, 1024, 2048, 4096)  # rows of a chunk as it is launched
CHUNKS = (Chunk(4096, 0, 4096), Chunk(4096, 4096, 1028), Chunk(1024, 1000, 1000), Chunk(256, 1016, 256), Chunk(64, 4088, 64), Chunk(64, 5108, 16), Chunk(64, 77, 1))
SPOILED = {3: "the last route left out", 4: "every group takes the first one's scale", 5: "a row is added when its seventh term is there", 6: "a route takes the weight of its row's first",
           7: "the last row of a tile left out", 8: "two inputs change places", 9: "rows of one word fall on one place", 10: "nobody waits for the inner values"}
SPOILED_ROUTE = {1: "ties to the higher expert", 2: "the weights do not sum to 8", 11: "a part of a row's scores left out", 12: "a unit's second block of rows read where its first one lies"}
# The turns of all live rows are cut into pieces for the units: into other ones at every 128 rows, and a warp has rows or none at every 32.
LENGTHS = (1, 16, 31, 32, 33, 64, 65, 100, 128, 129, 200, 256, 257, 384, 465, 512, 640, 877, 1000, 1024, 1025, 1300, 1896, 2048, 2049, 2700, 3000, 3333, 3840, 3841, 4095, 4096)


@cache
def library(spoil: int = 0) -> Library:
    return Library(built("inkling2_read_experts", *([f"BREAK={spoil}"] if spoil else [])))


@cache
def given(layer: int) -> kit.Rows:
    if not kit.there(TEXT, layer):
        pytest.skip(f"golden rows or packs of layer {layer} are not there yet")
    return kit.rows(TEXT, layer, DEVICE)


@cache
def memory() -> torch.Tensor:
    """Room for one layer's experts of one card."""
    return torch.empty(s.ExpertPack().bytes, dtype=torch.uint8, device=DEVICE)


def weights(layer: int, r: int) -> tuple[truth.Weights, torch.Tensor]:
    """A layer as the packer wrote it, and in the order the kernels read."""
    w = kit.weights(layer, r, DEVICE)
    return w, kit.prepared(w, memory())


def noise(layer: int, name: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Rows, and the relative error the maker's BF16 run makes in this one layer there."""
    with safe_open(kit.GOLDEN / TEXT / f"L{layer:02d}.noise.safetensors", "pt") as f:
        return f.get_tensor("rows").to(DEVICE), f.get_tensor(name)[0].to(DEVICE)


@pytest.mark.parametrize("layer,r", [(0, 0), (1, 3), (3, 2)])
def test_the_truth_is_the_makers(layer: int, r: int) -> None:
    """The pack's codes and scales in FP32 give the maker's own FP32 values, to FP32's last places."""
    rows, w = given(layer), kit.weights(layer, r, DEVICE)
    for first, file in kit.windows(TEXT, layer).items():
        here = slice(first, first + 16)
        his = load_file(file, "cuda")
        assert torch.equal(rows.pick[here], his["pick"])
        assert float(check.apart(truth.part(w, his["x_m"], his["pick"], his["pick_weight"]), his["exp_part"][:, r]).max()) < 1e-5
        pick, weight, score = truth.route(his["x_m"], rows.router, rows.bias)
        assert torch.equal(pick, his["pick"]) and float((weight - his["pick_weight"]).abs().max()) < 1e-5
        assert float((score - his["route_score"]).abs().max()) < 1e-5


@pytest.mark.parametrize("layer", [0, 1, 3, 5])
def test_right(layer: int) -> None:
    """Every row of every chunk is nearer to FP32 than the maker's BF16 run is, twice the same bits, and the same bits wherever the chunk is cut."""
    lib, rows = library(), given(layer)
    at, his = noise(layer, "exp_out")
    whole = {c: [torch.zeros(c.live, s.HIDDEN, device=DEVICE) for _ in range(2)] for c in CHUNKS}
    for r in range(s.CARDS):
        w, experts = weights(layer, r)
        bits = {}
        for c in CHUNKS:
            part, said = check.run(lib, w, experts, rows, c)
            assert said == [], c
            again, said = check.run(lib, w, experts, rows, c, dirt=0xFF)
            assert said == [] and torch.equal(part.view(torch.int16), again.view(torch.int16)), f"{c}: another run, other bits"
            right = truth.part(w, rows.exact[c.span], rows.pick[c.span], rows.weight[c.span])
            assert float(check.apart(part, right).max()) < float(his.median()), c
            whole[c][0] += part.float()
            whole[c][1] += right
            for other, (first, there) in bits.items():
                a, b = max(first, c.first), min(first + len(there), c.first + c.live)
                assert a >= b or torch.equal(there[a - first : b - first], part.view(torch.int16)[a - c.first : b - c.first]), f"{c} and {other} differ"
            bits[c] = (c.first, part.view(torch.int16))
    for c, (mine, right) in whole.items():
        e = check.apart(mine, right)
        here = (at >= c.first) & (at < c.first + c.live)
        print(f"layer {layer} {c}: four cards' error a row, median {float(e.median()):.1e}, worst {float(e.max()):.1e}; the maker's BF16 {float(his.median()):.1e}, best row {float(his.min()):.1e}")
        assert bool((e[at[here] - c.first] < his[here]).all()), c


@pytest.mark.parametrize("spoil", SPOILED, ids=list(SPOILED.values()))
def test_sees_a_spoiled_kernel(spoil: int) -> None:
    rows, (w, experts) = given(1), weights(1, 1)
    limit, found = float(noise(1, "exp_out")[1].median()), []
    for c in (Chunk(4096, 0, 4096), Chunk(64, 5108, 16)):
        part, said = check.run(library(spoil), w, experts, rows, c)
        worst = float(check.apart(part, truth.part(w, rows.exact[c.span], rows.pick[c.span], rows.weight[c.span])).max())
        found += said + ([f"worst row {worst:.1e} off, allowed {limit:.1e}"] if not worst < limit else [])
    print(spoil, SPOILED[spoil], "->", found[:2])
    assert found, f"the test does not see: {SPOILED[spoil]}"


def scores_near(layer: int) -> float:
    """How far the maker's BF16 run is from FP32 in score + bias, at most, in the rows that were kept."""
    return max(float((load_file(f)["route_score"] - load_file(f.with_name(f.name.replace(".safetensors", ".bf16.safetensors")))["route_score"][0]).abs().max())
               for f in kit.windows(TEXT, layer).values())


def tied(rows: kit.Rows, apart: int) -> kit.Rows:
    """The same rows before a router whose experts come in pairs of equal ones, e and e + apart: every choice is a tie."""
    e = torch.arange(s.EXPERTS, device=DEVICE)
    twin = e - apart * (e // apart % 2)
    return kit.Rows(rows.text, rows.layer, rows.exact, rows.pick, rows.weight, rows.gap, rows.router[twin], rows.bias[twin])


def wrong_choice(lib: Library, rows: kit.Rows, near: float) -> list[str]:
    found = []
    for c in (*CHUNKS, *(Chunk(min(n for n in GRAPHS if n >= live), 5124 - live, live) for live in LENGTHS)):
        pick, weight, said = check.route(lib, rows, c)
        found += said + check.same_choice(pick, weight, truth.route(rows.exact[c.span], rows.router, rows.bias), near)
        again = check.route(lib, rows, c, dirt=0)
        found += [] if torch.equal(pick, again[0]) and torch.equal(weight, again[1]) else [f"{c}: another run, another choice"]
    for apart in (1, 192):
        for c in (CHUNKS[0], CHUNKS[4]):
            pick, _, _ = check.route(lib, tied(rows, apart), c)
            if not bool((pick[:, 0::2] + apart == pick[:, 1::2]).all()):
                found.append(f"of two equal scores, {apart} apart, the higher expert came first")
    return found


@pytest.mark.parametrize("layer", [0, 1, 3, 5])
def test_route(layer: int) -> None:
    rows, near = given(layer), scores_near(layer) / 4
    assert wrong_choice(library(), rows, near) == []
    pick, _, _ = check.route(library(), rows, CHUNKS[0])
    other = (pick.sort(1).values != rows.pick[:4096].sort(1).values).any(1)
    print(f"layer {layer}: {int(other.sum())} of 4096 rows choose another set than the maker's FP32 run, their gaps at most {float(rows.gap[:4096][other].max()) if other.any() else 0:.1e}; "
          f"allowed {near:.1e} (a quarter of the BF16 run's error)")
    assert bool((rows.gap[:4096][other] < near).all())


@pytest.mark.parametrize("spoil", SPOILED_ROUTE, ids=list(SPOILED_ROUTE.values()))
def test_sees_a_spoiled_choice(spoil: int) -> None:
    found = wrong_choice(library(spoil), given(1), scores_near(1) / 4)
    print(spoil, SPOILED_ROUTE[spoil], "->", found[:2])
    assert found, f"the test does not see: {SPOILED_ROUTE[spoil]}"
