# SPDX-License-Identifier: Apache-2.0
"""The pieces of a chunk (chunk/plan.py), started in every order that their needs allow: does each find what it reads, and is nothing written over that somebody still wants? Without a card.

What a piece reads and writes is said here once more, from what the buffers are: a board has one state, a border has two places in the host's ring, a board that takes has one landing set. The state's
own parts: the embedding and every sixth layer complete a block, a feature is the partial sum in front of a layer, the products for later launches are written from the first launch to the last, and what
is left of the sum goes into a buffer of its own by the board's last launch.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field, replace

import pytest

from models.inkling2.chunk.plan import LAYERS_OF_A_PIECE, Copies, Last, Layers, Listed, Rest, What, cut, in_some_order, parcels, pieces
from models.inkling2.run.plan import Piece

STAGES = (range(0, 17), range(17, 33), range(33, 48))
Buffer = tuple[str, int, int, str]  # state of a board; place of a border, by the chunk's number; landing set of a board; and of that one part
FEATURES = (5, 11, 17, 23, 29, 35, 41)


@dataclass
class Boards:
    """What each buffer holds: a chunk's number, and whether the one who wants it has read it."""

    holds: dict[Buffer, int] = field(default_factory=dict)
    read: set[Buffer] = field(default_factory=set)
    busy: dict[Buffer, str] = field(default_factory=dict)  # somebody reads or writes it now

    def begin(self, reads: list[Buffer], writes: list[Buffer], chunk: int) -> None:
        for b in reads:
            assert self.holds.get(b) == chunk, f"chunk {chunk} reads {b}, which holds {self.holds.get(b)}"
            assert self.busy.get(b) != "written", f"{b} is read while it is written"
            self.busy[b] = "read"
        for b in writes:
            assert b not in self.busy, f"{b} is written while it is {self.busy.get(b)}"
            assert b not in self.holds or b in self.read, f"chunk {chunk} is written over chunk {self.holds.get(b)} in {b}, which nobody has read"
            self.holds.pop(b, None)
            self.busy[b] = "written"

    def end(self, reads: list[Buffer], leaves: list[Buffer], chunk: int) -> None:
        for b in reads:
            del self.busy[b]
            self.read.add(b)
        for b in leaves:
            self.busy.pop(b, None)
            self.holds[b] = chunk
            self.read.discard(b)


def crosses(first: int) -> dict[str, int]:
    """What the board that begins with this layer needs of the ones before, and the layer in which each of it becomes whole."""
    blocks = {f"block {n}": 6 * n - 1 for n in range(8) if 6 * n < first}
    return blocks | {f"feature {layer}": layer - 1 for layer in FEATURES if layer < first} | {"ahead": first - 1, "partial": first - 1}


def carried(copies: Copies) -> list[str]:
    p = copies.parcel
    return [p.rest.value] if p.rest else [f"block {n}" for n in p.blocks] + [f"feature {FEATURES[n]}" for n in p.features]


def touches(piece: Piece, what: What, rows: int, chunk: int) -> tuple[list[Buffer], list[Buffer], list[Buffer]]:
    """Read at once; written from the beginning on; whole at the end."""
    i = piece.stage
    if isinstance(what, Copies):
        place = [("place", i if what.out else i - 1, chunk % 2, part) for part in carried(what)]
        return ([("state", i, 0, part) for part in carried(what)], place, place) if what.out else (place, (landing := [("landing", i, 0, part) for part in carried(what)]), landing)
    reads = [("landing", i, 0, part) for part in crosses(STAGES[i][0])] if i and what == Layers(0) else []
    if isinstance(what, Last) or i == len(STAGES) - 1:
        return reads, [], []
    graphs, whole = cut(STAGES[i], rows), crosses(STAGES[i + 1][0])
    begun = [part for part in whole if (part == "partial" and what.index == len(graphs) - 1) or (part != "partial" and not what.index)]
    done = [part for part, layer in whole.items() if next(k for k, graph in enumerate(graphs) if layer <= graph[-1]) == what.index]
    return reads, [("state", i, 0, part) for part in begun], [("state", i, 0, part) for part in done]


def play(lists: dict[int, Listed], sizes: dict[int, int], rnd: random.Random) -> int:
    """Every chunk goes through. How many pieces ended."""
    boards, ended = Boards(), 0

    def begin(n: int, piece: Piece, what: What) -> None:
        reads, writes, _ = touches(piece, what, sizes[n], n)
        boards.begin(reads, writes, n)

    def end(n: int, piece: Piece, what: What) -> None:
        nonlocal ended
        reads, _, leaves = touches(piece, what, sizes[n], n)
        boards.end(reads, leaves, n)
        ended += 1

    in_some_order(lists, sizes, rnd, begin, end)
    return ended


def scenes(lists: dict[int, Listed], count: int) -> None:
    for k in range(count):
        rnd = random.Random(k)
        sizes = {n: rnd.choice(sorted(lists)) for n in range(1, rnd.randint(1, 7) + 1)}
        assert play(lists, sizes, rnd) == sum(len(lists[rows]) for rows in sizes.values()) - len(sizes) + 1  # all of them, and the end only once


def test_every_order_that_the_needs_allow_is_right() -> None:
    scenes({rows: pieces(rows, STAGES) for rows in LAYERS_OF_A_PIECE}, 300)


@pytest.mark.parametrize("at, k", [(i, k) for i, (piece, _) in enumerate(pieces(64, STAGES)) for k in range(len(piece.needs))])
def test_a_need_that_is_left_out_is_found(at: int, k: int) -> None:
    """Each of the needs, one after the other, taken out of the lists of all sizes: none of them stands there for nothing."""
    lists = {rows: pieces(rows, STAGES) for rows in LAYERS_OF_A_PIECE}
    of, what = lists[64][at]

    def without(piece: Piece, w: What) -> Piece:
        return replace(piece, needs=piece.needs[:k] + piece.needs[k + 1 :]) if (piece.stage, piece.queue, w) == (of.stage, of.queue, what) else piece

    with pytest.raises(AssertionError):
        scenes({rows: [(without(p, w), w) for p, w in listed] for rows, listed in lists.items()}, 300)


def test_all_that_a_board_needs_comes_once_and_leaves_as_soon_as_it_is_whole() -> None:
    for stage, behind in zip(STAGES, STAGES[1:]):
        sent = parcels(stage)
        assert sorted(part for p in sent for part in carried(Copies(True, p))) == sorted(crosses(behind[0]))
        for p in sent:
            whole = {max(crosses(behind[0])[part], stage[0]) for part in carried(Copies(True, p))}  # nothing leaves before the first layer has laid it into its place
            assert p.behind - 5 <= min(whole) and max(whole) == p.behind, f"parcel {p.number} leaves behind layer {p.behind}, what it holds is whole behind {sorted(whole)}"
        assert [p.rest for p in sent[-2:]] == [Rest.AHEAD, Rest.PARTIAL]


@pytest.mark.parametrize("rows", LAYERS_OF_A_PIECE)
def test_the_last_block_does_not_wait_for_the_layers_behind_it(rows: int) -> None:
    """A graph of a board that hands on ends where its last block is whole: behind layers 11 and 29. All layers stand in the graphs, once, and none has more than it may."""
    for stage in STAGES:
        graphs = cut(stage, rows)
        assert [layer for graph in graphs for layer in graph] == list(stage) and max(map(len, graphs)) <= LAYERS_OF_A_PIECE[rows]
    assert all(any(graph[-1] == layer for graph in cut(stage, rows)) for stage, layer in zip(STAGES, (11, 29)))


def test_the_names_hold_in_all_sizes() -> None:
    """A piece of an earlier chunk is waited for by a name that the list of every size has, and no name stands twice in a list."""
    for rows in LAYERS_OF_A_PIECE:
        listed = pieces(rows, STAGES)
        names = [p.name for p, _ in listed if p.name is not None]
        assert len(names) == len(set(names)) and max(names) < 64
        assert {name for p, _ in listed for name, back in p.needs if not back} <= set(names)
    everywhere = set.intersection(*({p.name for p, _ in pieces(rows, STAGES)} for rows in LAYERS_OF_A_PIECE))
    assert {name for rows in LAYERS_OF_A_PIECE for p, _ in pieces(rows, STAGES) for name, back in p.needs if back} <= everywhere
