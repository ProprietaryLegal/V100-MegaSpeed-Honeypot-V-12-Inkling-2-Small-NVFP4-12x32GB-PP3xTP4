# SPDX-License-Identifier: Apache-2.0
"""The attention half of a chunk of reading on one card: real rows of a public court opinion, real weights, expected values from the maker's code and
from FP64. Every kernel spoiled on purpose has to be found out before the good one counts.
Its libraries: models/inkling2/build.py --tests inkling2_read_attend inkling2_dense."""
from __future__ import annotations

import sys
from functools import cache
from pathlib import Path

import pytest
import torch
from safetensors import safe_open

KERNEL = Path(__file__).resolve().parents[1] / "kernels" / "inkling2_read_attend"
sys.path[:0] = [str(KERNEL.parents[2]), str(KERNEL)]
import check  # noqa: E402
import dense  # noqa: E402  the dense kernel's, brought in by check
import kit  # noqa: E402
import truth  # noqa: E402
from bind import Library  # noqa: E402
from check import Case  # noqa: E402

from models.inkling2.build import built  # noqa: E402

DEVICE = torch.device("cuda")
torch.cuda.set_per_process_memory_fraction(2.9 / 24)  # the card is shared
SPOILED = {
    1: "the convolution's last tap left out", 2: "the convolution's history one row off", 3: "keys not clipped", 4: "the position bias one distance off", 5: "a window of 1025",
    6: "a row's sum keeps its old scale", 7: "the position state without tau", 8: "the sink left out", 9: "padding written", 10: "a joined part keeps its own scale",
    11: "the ring lacks its oldest row", 12: "a tile of weights taken twice", 13: "keys and values from the queries' input", 14: "the last 32 inputs left out",
    15: "a part of the sum taken twice", 16: "the last quarter of the rows on another card", 17: "the drafter's keys turned one place too far",
    18: "a weight of the drafter's key norm from another place", 19: "a far step's sums keep their old scale", 20: "a far step reads the values of the one beside",
    21: "the keys and values of another conversation", 22: "the history of another conversation",
    26: "the blocks of a multiply cut for 64 rows fewer",
    28: "in 8 bits, the drafter's scales of the place beside",
    23: "in 8 bits, the scale of the group beside", 24: "in 8 bits, codes from the scale before its rounding", 25: "in 8 bits, the scales of the place beside",
}
FAR_ONLY, MULTIPLIES, DRAFTER, EIGHT, LENGTH = {7, 19, 20, 23, 24, 25}, {12, 13, 14, 15, 16}, {17: 0, 18: 0, 28: 2}, {23, 24, 25}, 26  # DRAFTER: in which of its layers
FORMS = pytest.mark.parametrize("eight", [False, True], ids=["FP16", "8 bits"])  # of the global layers' keys and values


HELD: dict[tuple[int, int, int], check.Given] = {}


def given(layer: int, r: int, times: int = 1) -> check.Given:
    """One layer's rows at a time, those before given back first: the card is shared."""
    if not (kit.GOLDEN / f"opinion/L{layer:02d}.noise.safetensors").exists():
        pytest.skip(f"no golden files of layer {layer} yet")
    if (layer, r, times) not in HELD:
        HELD.clear()
        torch.cuda.empty_cache()
        HELD[layer, r, times] = check.given(kit.make("opinion", layer, r, DEVICE), times)
    return HELD[layer, r, times]


@cache
def library(spoil: int = 0, eight: bool = False) -> Library:
    lib = Library(built("inkling2_read_attend", *(["KV8=1"] if eight else []), *([f"BREAK={spoil}"] if spoil else [])))
    assert lib.eight == eight
    return lib


@cache
def dense_library() -> dense.Library:
    """It prepares the matrices in the order that reading and writing share."""
    return dense.Library(built("inkling2_dense"))


def multiply_cases(tokens: int) -> list[Case]:
    return [Case(4096, tokens - 4096, 4096), Case(1024, 7, 900), Case(256, 1000, 256), Case(64, 4100, 64), Case(64, 0, 3)]


@pytest.mark.parametrize("layer,r", [(0, 0), (3, 3), (5, 1)])
def test_the_truth_is_the_makers(layer: int, r: int) -> None:
    """FP64 from the design page, with x rounded to FP16, is ten times nearer to the maker's FP32 run than his own BF16 run is."""
    g, k = given(layer, r), given(layer, r).kit
    y = truth.wide(k.x, k.dense, layer)
    keys, values = truth.keys_values(y, k.dense, layer)
    gated = truth.attention(truth.queries(y[k.rows], k.dense, layer, k.rows), keys, values, k.dense, layer).flatten(1)
    for name, mine, his in (("k", keys, k.k), ("v", values, k.v), ("att_gated", gated, k.gated), ("att_out", gated @ k.dense["out"].double().t(), k.part)):
        assert float(check.apart(mine, his).median()) < 0.1 * float(k.noise[name].median()), name
    assert g.y.shape == (k.x.shape[1], 3872)


@pytest.mark.parametrize("layer,r,eight", [(0, 0, False), (1, 2, False), (3, 3, False), (5, 1, False), (11, 0, False), (5, 1, True), (11, 0, True)])
def test_right(layer: int, r: int, eight: bool) -> None:
    g = given(layer, r)
    for c in check.cases(g.y.shape[0]):
        said, _ = check.chunk(library(eight=eight), g, c)
        assert said == [], str(c)


@pytest.mark.parametrize("layer,r", [(0, 0), (3, 3), (5, 1), (11, 0)])
def test_the_multiplies(layer: int, r: int) -> None:
    g = given(layer, r)
    w = check.Weights.of(dense_library(), g.kit)
    for c in multiply_cases(g.y.shape[0]):
        assert check.multiplies(library(), g, w, c) == [], str(c)


@pytest.mark.parametrize("layer,r", [(3, 3), (5, 1)])
def test_the_multiplies_at_every_length(layer: int, r: int) -> None:
    g = given(layer, r)
    assert list(check.every_length(library(), g, check.Weights.of(dense_library(), g.kit))) == []


def drafter_cases(tokens: int, far: bool) -> list[Case]:
    near = [Case(4096, 0, 4096), Case(4096, 1000, tokens - 1200), Case(1024, 5000, 1024), Case(256, 3, 200), Case(64, 8100, 64), Case(64, 0, 1)]
    return near + ([Case(4096, 126000, 4096, cap=131072)] if far else [])


def drafter(lib: Library, r: int, i: int) -> dict[str, list[str]]:
    """Layer i's keys and values of context rows; the rows are a layer's normed input (the drafter's own mixed features are normed the same way)."""
    with safe_open(kit.PACK / f"draft.r{r}", "pt") as f:
        context, k_norm = (f.get_tensor(f"D{i}.{name}").to(DEVICE) for name in ("context", "context_k_norm"))
    x = given(3, 3).kit.x[0]
    return {str(c): check.drafter_context(lib, dense_library(), x[: c.live].contiguous(), context, k_norm, c, i == 2) for c in drafter_cases(len(x), i == 2)}


@pytest.mark.parametrize("r,i", [(0, 0), (3, 2)])
def test_the_drafters_context(r: int, i: int) -> None:
    assert [said for said in drafter(library(), r, i).values() if said] == []


@pytest.mark.parametrize("layer,r,eight", [(0, 0, False), (1, 2, False), (3, 3, False), (5, 1, False), (11, 0, False), (5, 1, True), (11, 0, True)])
@pytest.mark.parametrize("sizes", [[4096, 1024, 64], [1024] * 5 + [64], [256] * 20 + [64]], ids=lambda s: str(s[0]))
def test_reads_a_whole_text(layer: int, r: int, eight: bool, sizes: list[int]) -> None:
    """All five launches, chunk by chunk from the first token; the judge is the maker's own FP32 run, the line his BF16 run."""
    g = given(layer, r)
    g.lines.clear()
    said = check.whole_text(library(eight=eight), g, check.Weights.of(dense_library(), g.kit), sizes)
    print(layer, r, sizes[0], *g.lines, sep="\n  ")
    assert said == []


@FORMS
@pytest.mark.parametrize("layer,r", [(5, 1), (11, 0)])
def test_right_in_a_long_conversation(layer: int, r: int, eight: bool) -> None:
    g = given(layer, r, 7)
    for c in check.far_cases(g.y.shape[0]):
        said, _ = check.chunk(library(eight=eight), g, c, sample=64)
        assert said == [], str(c)


@pytest.mark.parametrize("spoil", SPOILED, ids=list(SPOILED.values()))
def test_sees_a_spoiled_kernel(spoil: int) -> None:
    if spoil in DRAFTER:
        found = {c: said for c, said in drafter(library(spoil), 0, DRAFTER[spoil]).items() if said}
        print(spoil, SPOILED[spoil], "->", *list(found.items())[:2])
        assert found, f"the test does not see: {SPOILED[spoil]}"
        return
    if spoil == LENGTH:
        g = given(3, 0)
        found = list(check.every_length(library(spoil), g, check.Weights.of(dense_library(), g.kit)))
        print(spoil, SPOILED[spoil], "->", *found[:3], len(found))
        assert found, f"the test does not see: {SPOILED[spoil]}"
        return
    if spoil in MULTIPLIES:
        g = given(5, 0)
        w = check.Weights.of(dense_library(), g.kit)
        found = {str(c): said for c in multiply_cases(g.y.shape[0]) if (said := check.multiplies(library(spoil), g, w, c))}
        print(spoil, SPOILED[spoil], "->", *list(found.items())[:2])
        assert found, f"the test does not see: {SPOILED[spoil]}"
        return
    far = spoil in FAR_ONLY
    g = given(5, 0, 7) if far else given(3, 0)
    found = {str(c): said for c in (check.far_cases if far else check.cases)(g.y.shape[0]) if (said := check.chunk(library(spoil, spoil in EIGHT), g, c, sample=64 if far else 0)[0])}
    print(spoil, SPOILED[spoil], "->", *list(found.items())[:2])
    assert found, f"the test does not see: {SPOILED[spoil]}"
