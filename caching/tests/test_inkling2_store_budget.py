# SPDX-License-Identifier: Apache-2.0
"""The budget of the cards' memory against what it is about: the packed files, the kernels' own rules for their work memory, and the contract's table of a seat."""
from __future__ import annotations

import ctypes

import pytest

from models.inkling2 import shape as s
from models.inkling2.build import built
from models.inkling2.memory import budget as b
from models.inkling2.memory import seat as m
from models.inkling2.places import PACKS as PACK

WHOLE = s.Cut(s.WHOLE, s.LAYERS, ((0, 1, 2, 3), (4, 5, 6, 7), (8, 9, 10, 11)))

@pytest.mark.parametrize("layer", [0, 5, 16, 17, 33, 47])
def test_a_layer_is_as_large_as_its_files(layer: int) -> None:
    experts, dense = (PACK / s.pack_name(layer, 0, what) for what in ("experts", "dense"))
    if not experts.exists() or not dense.exists():
        pytest.skip(f"could not check: layer {layer} is not packed in {PACK}")
    assert s.ExpertPack().bytes == experts.stat().st_size
    ours, file = b.layer_bytes(layer, b.Bits.SIXTEEN), dense.stat().st_size
    assert file <= ours <= file * 1.03  # the kernels' order pads groups to whole tiles and keeps tables beside the weights


def test_a_seat_is_the_contracts_table() -> None:
    """DESIGN.md 3.2 by hand: stage A holds layers 0 to 16, of which 5 and 11 see everything."""
    local, kv_history, sums = 2 * 2 * 1088 * 128 * 2, 32 * 512 * 2, 2 * 32 * 4608 * 2
    a, _, c = m.seats_of(WHOLE)
    assert a.fixed_bytes == 15 * local + 17 * (kv_history + sums)
    assert c.fixed_bytes == (12 + 4) * local + 15 * (kv_history + sums)  # with the drafter's layers 0, 1, 3, 4
    assert (len(a.lines), len(c.lines)) == (8, 16)  # layers 5, 11; layers 35, 41, 47 and the drafter's layer 2
    assert sum(line.bytes / line.places for line in c.lines) == 12 * 256 + 4 * 144  # bytes a token on a card of the last stage: the drafter's far layer always lies in 8 bits
    assert sum(line.bytes / line.places for line in m.seats_of(WHOLE, eight=True)[2].lines) == 16 * 144
    assert a.mark_bytes == 15 * (2 * 2 * 1024 * 256) + 17 * 4 * (1024 + 2 * 9216)
    ends = sorted((r.at, r.at + r.rows * r.row_bytes) for r in c.rings)
    assert all(x[1] <= y[0] for x, y in zip(ends, ends[1:])) and ends[-1][1] <= c.fixed_bytes, "two rings share memory"


def test_rows_of_card_memory() -> None:
    """By hand. FP16: 4 MiB under a line are 16,384 places. In 8 bits 3,640 groups of eight, 29,120 places; two rows 7,281 groups, 58,248 places, of which 58,240 are whole
    tiles of 32, and more a kernel may not be sent to. Addresses go on to where every line has whole pieces: 262,144 places are 36 MiB in 8 bits, as the drafter's far layer always lies, 64 in FP16."""
    half, eight = m.seats_of(WHOLE), m.seats_of(WHOLE, eight=True)
    f, e = m.Rows.of(half), m.Rows.of(eight)
    assert (f.under(16_384), f.under(16_385), f.places(3), f.longest(16_385)) == (1, 2, 49_152, 262_144)
    assert (e.under(29_120), e.under(29_121), e.places(1), e.places(2), e.longest(250_000), e.longest(262_145)) == (1, 2, 29_120, 58_240, 262_144, 524_288)
    assert (e.under(58_240), e.under(58_241), e.places(3), e.places(9)) == (2, 3, 87_360, 262_144)
    assert half[2].begins("L41.kv", 16_384) == 4 * (4 << 20) and eight[2].begins("D2.kv", 262_144) == 12 * (36 << 20)
    assert all(e.places(e.under(n)) >= n for n in range(1, 262_144, 977))


@pytest.mark.parametrize("far", (b.Bits.SIXTEEN, b.Bits.EIGHT))
def test_as_many_tokens_as_fit_and_no_more(far: b.Bits) -> None:
    build = b.Build(far=far)
    fit, chats = b.tokens(build), b.tokens(build, chats=4)
    n = build.rows.under(fit)

    def fullest(rows: int) -> int:
        return max(sum(b.card(build, i).values()) + rows * sum(line.piece for line in build.seat(i).lines) for i in build.stages)

    assert build.rows.places(n) == fit and fullest(n) <= b.CARD < fullest(n + 1)
    assert build.rows.under(chats) == n - 3


def test_eight_bits_hold_more() -> None:
    """A row costs the last stage's cards 64 MiB, for 29,120 places in place of 16,384."""
    assert b.tokens(b.Build(far=b.Bits.EIGHT)) > 1.7 * b.tokens(b.Build())


def test_the_cut_that_was_chosen_leaves_most_room() -> None:
    best = max(((0, i, j) for i in range(14, 20) for j in range(i + 13, i + 19)), key=lambda first: b.tokens(b.Build(first)))
    assert b.tokens(b.Build(best)) == b.tokens(b.Build(s.WHOLE))


def test_the_work_memory_of_readings_experts() -> None:
    rule = ctypes.CDLL(str(built("inkling2_read_experts", arch=70))).inkling2_read_experts_bytes
    rule.restype, rule.argtypes = ctypes.c_int64, [ctypes.c_int]
    assert [rule(n) for n in s.CHUNKS] == [b.experts_work(n) for n in s.CHUNKS]
