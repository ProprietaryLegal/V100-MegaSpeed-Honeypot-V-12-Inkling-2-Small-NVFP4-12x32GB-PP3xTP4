# SPDX-License-Identifier: Apache-2.0
"""A chunk's pieces for the runner (run/plan.py): on each board its layers, a few to a graph, and beside them the copies that carry the state to the next board. No torch here.

What crosses a border goes in parcels, each as soon as it is whole, for four cards have one road to the host: of a chunk of 4,096 rows board B sends 450 MB, which take 80 ms, and what is still on
its way when the board is done holds up the next chunk on this board and this one on the next (MEASURED on twelve cards, with one parcel for all blocks and features: a tenth of the time of a long text).

One set of buffers a board, two places in the host's ring between two boards, one landing set on the board that takes. So a chunk's

    first piece on A and B  waits until the products for later launches of the chunk before have left the board, the last thing that a first piece writes over
    last piece on A and B   waits until the partial sum of the chunk before has left: it has a buffer of its own, which only a last piece writes
    copies out              wait for the layers that complete what they carry, the first one also until the board behind has copied the chunk two before out of the same place
    copies in               wait for the copy out, the first one also until the board has taken the chunk before out of its landing set, which its first piece does
    first piece on B and C  waits for the last copy in

A piece has one name, the same in all sizes: the i-th piece of a board's layers, and the copies. What waits for an earlier chunk, whose size may be another, waits for a name that every size has.
"""
from __future__ import annotations

import random
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from itertools import count, pairwise

from models.inkling2 import shape as s
from models.inkling2.run.plan import Piece

LAYERS_OF_A_PIECE = {4096: 1, 2048: 2, 1024: 4, 512: 6, 256: 9, 64: s.LAYERS}  # by the chunk's rows
WORK, IN, OUT = 0, 1, 2  # queues


class Rest(Enum):
    """What is whole only when the board is done."""

    AHEAD = "ahead"  # the moves' products for later launches: small
    PARTIAL = "partial"  # the partial sum


@dataclass(frozen=True)
class Parcel:
    """What crosses a border in one copy: the completed blocks and features that are whole when layer `behind` has ended and were not whole before, or what is left at the end."""

    number: int
    behind: int
    blocks: range = range(0)
    features: range = range(0)
    rest: Rest | None = None


@dataclass(frozen=True)
class Layers:
    """Work: the number of the graph on its board."""

    index: int


@dataclass(frozen=True)
class Copies:
    out: bool
    parcel: Parcel


@dataclass(frozen=True)
class Last:
    """What only a prompt's last chunk has, behind the last layer."""


What = Layers | Copies | Last
Listed = Sequence[tuple[Piece, What]]


def cut(layers: range, rows: int) -> list[range]:
    """A board's layers by graphs. Where the board hands on, a graph ends with the layer that completes the last block, if it is not the last layer: then the block leaves while the others work."""
    n, whole = LAYERS_OF_A_PIECE[rows], layers.stop
    if layers.stop < s.LAYERS and layers.start < parcels(layers)[-3].behind + 1 < layers.stop:
        whole = parcels(layers)[-3].behind + 1
    before, behind = range(layers.start, whole), range(whole, layers.stop)
    many = -(-len(before) // n)  # as many as it takes, of nearly equal length
    ends = [layers.start + -(-len(before) * (k + 1) // many) for k in range(many)]
    return [*(range(a, b) for a, b in pairwise((layers.start, *ends))), *(behind[i : i + n] for i in range(0, len(behind), n))]


def parcels(stage: range) -> tuple[Parcel, ...]:
    """What a board with these layers hands on, in the order in which it leaves. A block is whole at the end of a sixth layer, a feature, the partial sum before a layer, at the end of the one
    before; and nothing before the board's first layer, whose graph lays what came from the board before into its place."""
    first = stage.stop
    blocks = [max(s.BLOCK_LAYERS * j - 1, stage[0]) for j in range(s.blocks_done(first))]
    features = [max(layer - 1, stage[0]) for layer in s.FEATURE_LAYERS if layer < first]
    leaves = sorted({*(b for b in blocks if b % s.BLOCK_LAYERS == s.BLOCK_LAYERS - 1), max([*blocks, *features])})
    out = list[Parcel]()
    for behind in leaves:
        gone = (out[-1].blocks.stop, out[-1].features.stop) if out else (0, 0)
        more = Parcel(len(out), behind, range(gone[0], sum(at <= behind for at in blocks)), range(gone[1], sum(at <= behind for at in features)))
        if more.blocks or more.features:
            out.append(more)
    return (*out, *(Parcel(len(out) + i, stage[-1], rest=rest) for i, rest in enumerate(Rest)))


def _work(stage: range, index: int) -> int:
    """The name of a board's graph: 0 to 47, whatever the sizes make of it."""
    return stage[index]


def _copies(stages: Sequence[range]) -> tuple[list[dict[Rest | int, int]], list[int]]:
    """The names of the copies, from 48 on, by the border: of each parcel's copy out, and of the last copy in; nobody waits for the others."""
    number, out, into = count(s.LAYERS), list[dict[Rest | int, int]](), list[int]()
    for stage in stages[:-1]:
        out.append({p.rest or p.number: next(number) for p in parcels(stage)})
        into.append(next(number))
    return out, into


def pieces(rows: int, stages: Sequence[range]) -> list[tuple[Piece, What]]:
    """In the order in which each queue takes them."""
    (left, landed), out = _copies(stages), list[tuple[Piece, What]]()
    for i, layers in enumerate(stages):
        graphs, hands_on = cut(layers, rows), i + 1 < len(stages)
        if i:
            for p in parcels(stages[i - 1]):
                free = [(_work(layers, 0), 1)] if not p.number else []
                out.append((Piece(i, IN, landed[i - 1] if p.rest is Rest.PARTIAL else None, ((left[i - 1][p.rest or p.number], 0), *free)), Copies(False, p)))
        for k in range(len(graphs)):
            needs = [(landed[i - 1], 0)] if i and not k else []
            if hands_on and k in (0, len(graphs) - 1):  # copies leave in their order: whoever waits for the last one has waited for all
                needs.append((left[i][Rest.PARTIAL if k == len(graphs) - 1 else Rest.AHEAD], 1))
            out.append((Piece(i, WORK, _work(layers, k), tuple(needs)), Layers(k)))
        if hands_on:
            for p in parcels(layers):
                whole = [(_work(layers, next(k for k, graph in enumerate(graphs) if p.behind <= graph[-1])), 0)] if p.rest is not Rest.PARTIAL else []  # as whole as what goes before it
                free = [(landed[i], 2)] if not p.number else []
                out.append((Piece(i, OUT, left[i][p.rest or p.number], (*whole, *free)), Copies(True, p)))
    return [*out, (Piece(len(stages) - 1, WORK, last_only=True), Last())]


def in_some_order(lists: Mapping[int, Listed], sizes: Mapping[int, int], rnd: random.Random, begin: Callable[[int, Piece, What], None], end: Callable[[int, Piece, What], None]) -> None:
    """Plays the runner over the chunks of one text, `sizes`: rows by the chunk's number. Each queue takes its pieces in their order; which queue begins its next one, or whose piece is
    waited for, is thrown among all that the needs allow."""
    lines: dict[tuple[int, int], list[tuple[int, Piece, What]]] = {}
    for n, rows in sizes.items():
        for piece, what in lists[rows]:
            if not piece.last_only or n == max(sizes):
                lines.setdefault((piece.stage, piece.queue), []).append((n, piece, what))
    ended: dict[int, set[int]] = {n: set() for n in sizes}
    running: dict[tuple[int, int], tuple[int, Piece, What]] = {}
    while running or any(lines.values()):
        may = [q for q, line in lines.items() if line and q not in running and all(name in ended.get(line[0][0] - back, {name}) for name, back in line[0][1].needs)]
        if not may and not running:
            raise RuntimeError("the pieces wait for each other")
        queue = rnd.choice([*may, *running])
        if queue in may:
            running[queue] = lines[queue].pop(0)
            begin(*running[queue])
        else:
            n, piece, what = running.pop(queue)
            end(n, piece, what)
            if piece.name is not None:
                ended[n].add(piece.name)
