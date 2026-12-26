# SPDX-License-Identifier: Apache-2.0
"""Whole layers of writing out of the lanes' kernels, on one card that plays four, against the maker's FP32 (golden files), and joins spoiled on purpose.
The libraries: models/inkling2/build.py --tests.
"""
import ctypes as c
import dataclasses
import subprocess
from pathlib import Path

import pytest
import torch

from models.inkling2.build import together
from models.inkling2.engine import clib, writing
from models.inkling2.engine.kernels import Faults
from models.inkling2.engine.steps import steps
from models.inkling2.places import PACKS
from models.inkling2.round import board as b
from models.inkling2.round import check
from models.inkling2.round.graphs import Graphs, step_by_step
from models.inkling2.round.scene import scene

REPO = Path(__file__).parents[3]
HEADERS = {"decode/kernels/inkling2_attend/attend.h": ["inkling2_attend_weights", "inkling2_attend_args"],
           "decode/kernels/inkling2_dense/inkling2_dense.h": ["InkDenseShape", "InkDensePrepare", "InkDense"],
           "links/kernels/inkling2_settle/inkling2_settle.h": ["InkSettlePrepare", "InkSettle"],
           "links/kernels/inkling2_hop/inkling2_hop.h": ["InkFirst", "InkStart", "InkState", "InkSend", "InkTake"],
           "drafting/kernels/inkling2_draft/inkling2_draft.h": ["InkNow", "InkRound", "InkDraft", "InkVerdict", "InkDraftProduct", "InkDraftLayer", "InkDraftLayers", "InkDraftSteps"]}
real = pytest.mark.skipif(not torch.cuda.is_available(), reason="NOT CHECKED: needs a card")
torch.set_grad_enabled(False)


@pytest.mark.parametrize("header", HEADERS)
def test_structs_lie_as_the_compiler_lays_them(header, tmp_path):
    """The offsets come from the compiler, the structs from our reader of the same header."""
    text, read = (REPO / header).read_text(), clib.structs((REPO / header).read_text())
    if header.endswith("attend.h"):
        text = text.replace("cudaStream_t", "void*")
    (tmp_path / "h.h").write_text("\n".join(line for line in text.splitlines() if "cuda_runtime" not in line))
    lines = [f'printf("{s}.{f} %zu\\n", offsetof({s}, {f}));' for s in HEADERS[header] for f, *_ in read[s]._fields_] + [f'printf("{s} %zu\\n", sizeof({s}));' for s in HEADERS[header]]
    (tmp_path / "a.cpp").write_text('#include <cstddef>\n#include <cstdio>\n#include "h.h"\nint main() {\n' + "\n".join(lines) + "\n}\n")
    subprocess.run(["g++", "-std=c++17", "-I", REPO / "models/inkling2/include", tmp_path / "a.cpp", "-o", tmp_path / "a"], check=True)
    said = dict(line.split() for line in subprocess.run([tmp_path / "a"], capture_output=True, text=True, check=True).stdout.splitlines())
    ours = {f"{s}.{f}": getattr(read[s], f).offset for s in HEADERS[header] for f, *_ in read[s]._fields_} | {s: c.sizeof(read[s]) for s in HEADERS[header]}
    assert {k: int(v) for k, v in said.items()} == ours


class Made:
    """A board on the one card with the real kernels of a run of layers."""

    def __init__(self, first: int, last: int, rows: int) -> None:
        self.true = scene("code", 1644, first, last).cut(rows)
        self.board = b.Board(PACKS, self.true.run, (torch.device("cuda", 0),) * 4, 4096)
        self.renew()

    def renew(self) -> None:
        """The kernels' own memory as it is at the start: a launch that waited in vain leaves it unusable."""
        b.forget()
        self.faults = Faults()
        self.how = b.kernels(self.board, set(check.ALL), together(), self.faults, self.true.picked, bits=11)

    def wrong(self, how, cuts, dead=0) -> int:
        return check.report(check.rounds(self.board, how, self.true, cuts, dead, self.faults), self.true.run[0])


@pytest.fixture(scope="module", params=[0, 1, 3, 5])
def layer(request):
    yield Made(request.param, request.param + 1, 16)
    b.forget()


@real
@pytest.mark.parametrize("cuts, dead", [((1, 2, 3, 2, 8), 0), ((8, 8), 2), ((1,) * 16, 0), ((3, 3, 3, 3, 3, 1), 1)])
def test_a_layer(layer, cuts, dead):
    assert layer.wrong(layer.how, cuts, dead) == 0


@pytest.fixture(scope="module")
def two():
    yield Made(4, 6, 4)
    b.forget()


@real
def test_layers_in_a_row(two):
    """Over the edge of a block and through a global layer, each layer fed by the one before it."""
    assert two.wrong(two.how, (1, 3)) == 0


def bits(board: b.Board) -> dict[str, torch.Tensor]:
    """Every buffer of every card, the route tables by their used words."""
    out = {f"card {r} {name}": m[name].contiguous().view(-1).view(torch.uint8).clone() for r, m in enumerate(board.memories) for name in m.plan.places if name != "round.table"}
    return out | {f"card {r} table {i}": x.clone() for r, k in enumerate(board.rounds) for i, x in enumerate(b.used(k.table))}


@real
def test_recorded_is_the_same(two):
    """The graph leaves the same bits as the launches one by one, for every number of rows, though it was recorded once."""
    graphs = Graphs(steps(two.how, two.board.sites))
    for live in (1, 2, 3, 4, 0):
        two.board.put(two.true, 0, live, fresh=True)
        base = two.board.base()
        step_by_step(steps(two.how, two.board.sites))
        plain = bits(two.board)
        two.board.restore(base)
        graphs.start()
        graphs.wait()
        two.faults.look()
        recorded = bits(two.board)
        assert [name for name, x in plain.items() if not torch.equal(x, recorded[name])] == [], f"{live} rows"


SPOILED = {
    "no attention": lambda how: dataclasses.replace(how, attend=lambda site: None),
    "the settle of the other half": lambda how: dataclasses.replace(how, settle_experts=how.settle_next),
    "mail to the next card": lambda how: dataclasses.replace(how, out=lambda site: how.out(dataclasses.replace(site, mails=site.mails[1:] + site.mails[:1]))),
    "no scores at the start": lambda how: dataclasses.replace(how, start=lambda site: None),
}


@real
@pytest.mark.parametrize("name", SPOILED)
def test_a_spoiled_join_is_found(two, name):
    try:
        wrong = two.wrong(SPOILED[name](two.how), (3, 1))
    except RuntimeError as e:  # a launch waited in vain and said so
        assert "waited in vain" in str(e)
        two.renew()
        return
    assert wrong
