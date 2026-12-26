# SPDX-License-Identifier: Apache-2.0
"""A board's first and last launch (Inkling 2 Small) on one card that plays all: bytes that must arrive as sent, the published embedding against the maker's first rows, fifteen builds spoiled on purpose.
Its libraries: models/inkling2/build.py --tests inkling2_hop inkling2_settle."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch
from safetensors import safe_open

KERNELS = Path(__file__).resolve().parent.parent / "kernels"
KERNEL = KERNELS / "inkling2_hop"
sys.path[:0] = [str(KERNEL), str(KERNELS / "inkling2_settle")]
import settle  # noqa: E402
from hop import CARDS, Library  # noqa: E402
from hop_check import Begun, dead_by_word, everything, flags_behind_bytes, idle_and_dead, rows_travel, somebody_missing, starts, strips_come_late, two_rounds_in_the_relay  # noqa: E402
from settle_golden import PACK, constants, read, window  # noqa: E402

from models.inkling2.build import built  # noqa: E402

DEVICES = [torch.device("cuda", 0)] * CARDS
SPOILED = {1: "the last 16 bytes of a strip not sent", 2: "strips taken before their flag", 3: "one neighbour's quarter left out", 4: "two neighbours' quarters exchanged", 5: "rows before position 0 not zero",
           6: "every quarter of a token looked up on card 0", 7: "a dead chain's round goes on", 8: "one place for the neighbours' quarters instead of two",
           9: "a round without a live row is not handed on", 10: "the first round is waited for as number 0", 11: "older blocks looked for as if one input lay before them, not three",
           12: "each card goes by what it reads itself of the chains that live", 13: "a word that kills the living chain", 14: "card 0's word on the round eight before taken for this one's",
           15: "the flags raised without a fence behind the strips"}


def begun(text: str, row: int) -> Begun:
    """The window's sixteen tokens. The table holds their rows only, so they are called 0 to 15 here."""
    import json

    from settle_golden import GOLDEN
    tokens = json.loads((GOLDEN / "texts" / f"{text}.json").read_text())["tokens"][row:row + 16]
    tables = []
    for r in range(CARDS):
        with safe_open(PACK / f"embed.r{r}", "pt") as f:
            t = f.get_slice("table")
            tables.append(torch.cat([t[k:k + 1] for k in tokens]))
    step = settle.steps(0, 1)[0]
    lib = settle.Library(built("inkling2_settle"))
    taps, query, norm = constants(step)
    table = lib.table(*(v.to(DEVICES[0]) for v in (taps, query, norm))).cpu()
    attn_norm, = read(PACK / "L00r0.dense", "attn_norm")
    x, blocks = read(window(text, row, 0), "x_q", "n_mlp")
    return Begun(list(range(16)), tables, attn_norm.view(-1), query.view(-1), table, x, blocks[:, 0])


@pytest.fixture(scope="module")
def lib() -> Library:
    torch.cuda.set_per_process_memory_fraction(0.7e9 / torch.cuda.get_device_properties(0).total_memory)
    return Library(built("inkling2_hop"))


WAYS = {"A to B": ((3, 3, 3), False, None), "B to C": ((1, 6, 5), False, (3, 3, 3)), "all from the board before": ((1, 6, 5), False, None), "into the partner's memory": ((1, 6, 5), True, (3, 3, 3))}


@pytest.mark.parametrize("shape,direct,older", WAYS.values(), ids=WAYS)
def test_rows_travel(lib: Library, shape: tuple[int, int, int], direct: bool, older: tuple[int, int, int] | None) -> None:
    assert rows_travel(lib, DEVICES, DEVICES, shape, direct, older=older) == []


@pytest.mark.parametrize("check", [idle_and_dead, dead_by_word, somebody_missing, strips_come_late, two_rounds_in_the_relay])
def test_edges(lib: Library, check) -> None:
    assert check(lib, DEVICES, DEVICES) == []


def test_flags_behind_the_bytes(lib: Library) -> None:
    assert flags_behind_bytes(lib, DEVICES) == []


@pytest.mark.parametrize("text,row", [("chat", 38), ("opinion", 1016)])
def test_start(lib: Library, text: str, row: int) -> None:
    assert starts(lib, begun(text, row), DEVICES) == []


@pytest.mark.parametrize("broken", SPOILED, ids=list(SPOILED.values()))
def test_sees_a_spoiled_kernel(broken: int) -> None:
    torch.cuda.set_per_process_memory_fraction(0.7e9 / torch.cuda.get_device_properties(0).total_memory)
    said = everything(Library(built("inkling2_hop", f"BREAK={broken}")), begun("chat", 38), DEVICES, say=lambda s: None, stop=True)
    print(broken, SPOILED[broken], "->", said[:2])
    assert said, f"the test does not see: {SPOILED[broken]}"
