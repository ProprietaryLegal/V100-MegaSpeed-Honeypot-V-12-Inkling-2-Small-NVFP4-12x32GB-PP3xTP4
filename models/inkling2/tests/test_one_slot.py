# SPDX-License-Identifier: Apache-2.0
"""Reading and writing in turn on one conversation's memory, as the server does it: chunks (prefill/kernels/inkling2_read_attend) and rounds (decode/kernels/inkling2_attend) of one layer on
one card over the same slot and history, cut anywhere, with keys and values in FP16 and in 8 bits. The two kernels' own tests give each of them a memory made from the truth; here all that a row
sees was written by these two.

Its libraries: models/inkling2/build.py --tests inkling2_attend inkling2_read_attend. Its rows, its truth and its lines are those of decode/tests/test_inkling2_attend.py, which makes the files.
"""
from __future__ import annotations

import functools
import random

import pytest
import torch

from decode.kernels.inkling2_attend import bench as t
from models.inkling2 import shape as s
from models.inkling2.build import built
from models.inkling2.places import CASES
from prefill.kernels.inkling2_read_attend.bind import BIAS_ROWS, Library, ReadAttend

LOCAL, GLOBAL = 0, 5
CARD = torch.device("cuda")
GRAPHS, BLOCKS = (64, 256, 1024, 4096), 80  # rows of a chunk as it is launched
SERVER = (300, 323, 354, 377, 408, 430)  # read to 300, written to 323, read to 354 ..: a chat of three turns as a server cut it, twice inside a slab of eight places
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="NOT CHECKED: needs a card")
if torch.cuda.is_available():
    t.small_share()


@functools.cache
def libraries(eight: bool, spoil: int = 0) -> tuple[t.Library, Library]:
    form = ["KV8=1"] if eight else []
    writing, reading = t.Library(built("inkling2_attend", *form)), Library(built("inkling2_read_attend", *form, *([f"BREAK={spoil}"] if spoil else [])))
    assert writing.eight == reading.eight == eight
    return writing, reading


class Chunks:
    """Chunks over the memory of a bench of rounds."""

    def __init__(self, lib: Library, b: t.Bench) -> None:
        self.lib, self.b = lib, b
        self.bias = torch.empty(BIAS_ROWS, s.REL, dtype=t.F16, device=CARD)
        self.parts = torch.empty(lib.parts_bytes(BLOCKS), dtype=torch.uint8, device=CARD)
        lib.bias(b.case.rel_proj.data_ptr(), self.bias.data_ptr(), b.stream.cuda_stream)

    def read(self, pos: int, live: int) -> torch.Tensor:
        """The rows from `pos` on in the smallest graph that holds them; its other rows are those of another place in the text."""
        b, a, rows = self.b, self.b.args, next(n for n in GRAPHS if n >= live)
        at = torch.arange(rows, device=CARD)
        y = b.case.wide[(pos + at + (at >= live) * 977) % b.case.rows]
        out = torch.full((rows, s.Q), torch.nan, dtype=t.F16, device=CARD)
        work = torch.full((self.lib.work_bytes(rows),), t.PAINT, dtype=torch.uint8, device=CARD)
        b.round[:4] = torch.tensor([1, b.slot, pos, live], dtype=torch.int32)
        weights = {n: getattr(b.case, n).data_ptr() for n in ("k_taps", "v_taps", "q_scale", "r_scale")}
        args = ReadAttend(head=b.round.data_ptr(), y=y.data_ptr(), bias=self.bias.data_ptr(), slot=a.kv, history=a.history, work=work.data_ptr(), parts=self.parts.data_ptr(), out=out.data_ptr(),
                          rows=rows, cap=b.places if b.case.far else 0, blocks=BLOCKS, slot_bytes=a.kv_step, history_bytes=a.history_step, **weights)
        for step in Library.STEPS:
            self.lib.launch(step, args, b.stream.cuda_stream)
        torch.cuda.synchronize(CARD)
        return out[:live]


def talk(b: t.Bench, chunks: Chunks, cuts: tuple[int, ...], worst: t.Worst, seed: int) -> list[str]:
    """The text from its first token to its last: read up to the first cut, written up to the second, read up to the third and so on. Rounds come in chains of up to eight guesses as in
    `bench.whole_text`: what follows, a round or a chunk, starts over the dead ones."""
    draw, case, end, pos = random.Random(seed), b.case, b.case.rows, 0
    b.kv.copy_(b.stale)
    b.history.zero_()
    got = torch.empty(end, s.Q, dtype=t.F16, device=CARD)
    for n, stop in enumerate((*cuts, end)):
        while pos < stop:
            if n % 2 == 0:
                live = min(stop - pos, GRAPHS[-1])
                got[pos : pos + live] = chunks.read(pos, live)
                pos += live
                continue
            chain = min(draw.randint(1, t.ROWS), end - pos)
            right, at = min(draw.randint(1, chain), stop - pos), 0
            rows = torch.tensor([pos + i if i < right else draw.randrange(end) for i in range(chain)], device=CARD)
            while at < chain:
                live = min(draw.choice((1, 1, 2, 2, 3, 4, 8)), chain - at)
                b.launch(pos + at, live, case.wide[rows[at : at + live]])
                sound = max(0, min(live, right - at))
                got[pos + at : pos + at + sound] = b.out[:sound]
                at += live
            pos += right
    where = f"layer {case.layer} card {case.card}, cut at {', '.join(map(str, cuts[:6]))}"
    held = torch.arange(0 if case.far else end - (t.REACH - 1), end, device=CARD)
    return worst.output(got, case.out, case.noise, where, b.over_own_keys if b.eight else None) + worst.keys(b.look(held), case.kv(held), where, b.eight) + b.untouched()


def any_cuts(end: int, seed: int) -> tuple[int, ...]:
    draw, cuts, at = random.Random(seed), [], 0
    while True:
        for most in (700, 60):  # rows read at once, rows written behind them
            at += draw.randint(1, most)
            if at >= end:
                return tuple(cuts)
            cuts.append(at)


def talks(layer: int, eight: bool, card: int, spoil: int = 0) -> tuple[list[str], t.Worst]:
    writing, reading = libraries(eight, spoil)
    case, worst = t.Case.load(CASES / f"attend/L{layer:02d}r{card}.pt", CARD, eight), t.Worst()
    b = t.Bench(writing, case, t.places_for(case), CARD)
    chunks = Chunks(reading, b)
    return [w for seed, cuts in enumerate((SERVER, any_cuts(case.rows, 2 * card), any_cuts(case.rows, 2 * card + 1))) for w in talk(b, chunks, cuts, worst, seed)], worst


@pytest.mark.parametrize("card", range(s.CARDS))
@pytest.mark.parametrize("layer, eight", ((LOCAL, False), (GLOBAL, False), (GLOBAL, True)), ids=("local", "global FP16", "global 8 bits"))
def test_a_talk(layer: int, eight: bool, card: int) -> None:
    wrong, worst = talks(layer, eight, card)
    print(f"layer {layer} card {card}: {worst}")
    assert not wrong, "\n".join(wrong)


SPOILED = ((2, "the convolution's history one row off", LOCAL, False), (25, "in 8 bits, the scales of the place beside", GLOBAL, True), (27, "far keys of small weight lost in a head that rests on its sink", GLOBAL, False))


@pytest.mark.parametrize("spoil, what, layer, eight", SPOILED, ids=[str(one[0]) for one in SPOILED])
def test_sees_a_spoiled_reading(spoil: int, what: str, layer: int, eight: bool) -> None:
    wrong, _ = talks(layer, eight, 0, spoil)
    print(f"{what}: {len(wrong)} faults, the first: {wrong[0] if wrong else 'none'}")
    assert wrong, f"the test does not see this: {what}"
