# SPDX-License-Identifier: Apache-2.0
"""What the runner is given for reading: the list of pieces of every size of chunk (run/plan.py, `Plan.chunks`), and what each card of a board launches for each of them (run/run.py, `OnCard`).

    plan = Plan(..., chunks(sizes, stages), ...)
    reading = Handover(i, stages, graphs, edge, last)      of board i: its recorded graphs, its edge, and on stage C the graphs of what only a prompt's last chunk has
    OnCard(device, (work, copies_in, copies_out), round, reading.pieces[r])
"""
from __future__ import annotations

import ctypes
from collections.abc import Mapping, Sequence

from models.inkling2 import shape as s
from models.inkling2.chunk.edges import Edge
from models.inkling2.chunk.plan import Copies, Last, Layers, What, pieces
from models.inkling2.chunk.whole import Chunks
from models.inkling2.engine.reading import Site
from models.inkling2.engine.stage import Stage
from models.inkling2.round.graphs import Graphs
from models.inkling2.run.plan import Piece
from models.inkling2.run.run import Work, address, recorded


def chunks(sizes: Sequence[int], stages: Sequence[range]) -> tuple[tuple[int, Sequence[Piece]], ...]:
    """The largest size first, as the runner wants them named: a place in this order is what `Handover.pieces` counts by."""
    return tuple((rows, [piece for piece, _ in pieces(rows, stages)]) for rows in sizes)


class Handover:
    def __init__(self, index: int, stages: Sequence[range], stage: Stage, graphs: Chunks, edge: Edge, last: Mapping[int, Graphs]) -> None:
        """last: stage C's graphs behind a prompt's last chunk, by the chunk's rows; empty elsewhere."""
        self._copies: list[ctypes.Structure] = []  # the runner's threads read them as long as it runs
        copy = address(edge.lib.so.inkling2_read_copy)

        def given(site: Site, rows: int, piece: Piece, what: What) -> Work | None:
            if piece.stage != index:
                return None
            match what:
                case Layers(k):
                    return recorded(graphs.pieces[rows][k].exec(site.card.r))
                case Copies():
                    self._copies.append(edge.copy(site, what))
                    return Work(copy, ctypes.addressof(self._copies[-1]))
                case Last():
                    return recorded(last[rows].exec(site.card.r))

        self.pieces = tuple(tuple(tuple(given(next(stage.chunk_sites(0, rows))[r], rows, *one) for one in pieces(rows, stages)) for rows in stage.chunks) for r in range(s.CARDS))
