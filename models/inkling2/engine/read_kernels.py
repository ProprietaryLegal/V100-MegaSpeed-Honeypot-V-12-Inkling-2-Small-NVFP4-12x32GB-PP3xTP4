# SPDX-License-Identifier: Apache-2.0
"""The kernel libraries in the place of the plain launches of a chunk of reading; kernels.py has them for a round of writing.

Reading keeps no weights of its own: it multiplies with the matrices that the round's kernels have in the card's memory.
"""
from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any, Literal

import torch

from models.inkling2 import shape as s
from models.inkling2.engine.bits import DenseBits
from models.inkling2.engine.clib import Library
from models.inkling2.engine.kernels import Dense, Faults, Made, queue
from models.inkling2.engine.read_moves import Moves
from models.inkling2.engine.reading import Site
from models.inkling2.engine.steps import CHUNK, Launches
from models.inkling2.engine.writing import AT

UNITS = 80  # of a V100: over so many blocks the attention is spread
LIMIT = 1_500_000_000  # clock ticks a block of the experts waits for others of its launch: a second, a hundred times what the longest launch takes


def distance(slots: torch.Tensor) -> int:
    """Bytes from one conversation's memory to the next one's: a kernel gets the first one's address and finds in the chunk's head whose rows it has."""
    return slots.stride(0) * slots.element_size()


class Attention:
    """prefill/kernels/inkling2_read_attend: the two multiplies of a layer's first half, and the attention between them in three launches. It multiplies with weights in FP16. The round's in fewer
    bits are opened first: by every chunk into one place, 105 us a layer (MEASURED), or, if they `stay`, once and for all into memory of their own, 50 MB a layer and card."""

    def __init__(self, folder: Path, dense: Dense, largest: int, layers: int | None = None, stay: bool = False) -> None:
        self.lib, self.dense, self.largest = Library(folder, "inkling2_read_attend", "inkling2_abi.h", "read_attend.h"), dense, largest
        self.eight = self.lib.number("inkling2_read_kv_bits") == 8
        self.bias = Made(self._bias, layers)
        self.opened = Made(self._both, layers) if stay else None
        self._room: dict[int, dict[str, torch.Tensor]] = {}

    def _bias(self, c: Site) -> torch.Tensor:
        table = torch.empty(self.lib.numbers["BiasRows"], s.REL, dtype=torch.float16, device=c.card.device)
        self.lib.call("inkling2_read_bias", queue(c), c.dense.rel_proj, table)
        return table

    def room(self, c: Site) -> dict[str, torch.Tensor]:
        """What the launches of a card need while they run: one layer after another uses the same."""
        r, device = c.card.r, c.card.device
        if r not in self._room:
            sizes = {"work": self.lib.bytes("inkling2_read_work_bytes", self.largest), "parts": self.lib.bytes("inkling2_read_parts_bytes", UNITS)}
            if self.dense.bits != DenseBits.all(16) and not self.opened:
                widest = self.dense.lib.struct("InkDenseShape", k=s.HIDDEN, bits=16, rows=[g.stop - g.start for g in s.Wide(s.GLOBAL_LAYERS[0]).groups])
                sizes["opened"] = self.dense.lib.bytes("inkling2_dense_bytes", widest)
            self._room[r] = {name: torch.empty(size, dtype=torch.uint8, device=device) for name, size in sizes.items()}
        return self._room[r]

    def prepare(self, c: Site) -> None:
        c.slots.fits("inkling2_read_attend", self.eight)
        self.dense.matrices(c), self.bias(c), self.room(c)
        if self.opened:
            self.opened(c)

    def _open(self, c: Site, which: Literal["wide", "out"], into: torch.Tensor, head: torch.Tensor | None) -> torch.Tensor:
        """The round's matrix in FP16. head: of the chunk it is for; a dead one opens nothing."""
        shape, matrix = self.dense.matrices(c)[which]
        self.dense.lib.call("inkling2_dense_open", queue(c), self.dense.lib.struct("InkDenseOpen", shape=shape, matrix=matrix, opened=into, round=head))
        return into

    def _both(self, c: Site) -> dict[Literal["wide", "out"], torch.Tensor]:
        """A layer's two in FP16, as they stay."""
        lib, out = self.dense.lib, {}
        for which, (shape, matrix) in self.dense.matrices(c).items():
            size = lib.bytes("inkling2_dense_bytes", lib.struct("InkDenseShape", k=shape.k, bits=16, rows=list(shape.rows)))
            out[which] = matrix if shape.bits == 16 else self._open(c, which, torch.empty(size, dtype=torch.uint8, device=c.card.device), None)
        return out

    def _multiply(self, c: Site, which: Literal["wide", "out"], **what: Any) -> None:
        shape, matrix = self.dense.matrices(c)[which]
        if self.opened:
            matrix = self.opened(c)[which]
        elif shape.bits != 16:  # one layer after another into the same place
            matrix = self._open(c, which, self.room(c)["opened"], c.chunk.head)
        self.lib.call("inkling2_read_multiply", queue(c), self.lib.struct("ReadMultiply", head=c.chunk.head, matrix=matrix, k=shape.k, group=list(shape.rows), rows=c.chunk.rows,
                                                                          last=0, **what))

    def wide(self, c: Site) -> None:
        b, far = c.chunk, s.is_global(c.layer)
        self._multiply(c, "wide", x=[b.x[i if far else 0] for i in range(3)], y=list(b.wide.chunk(s.CARDS)), ld=s.WIDE_OUT, column=[0, AT["k"].start, AT["v"].start])

    def out(self, c: Site) -> None:
        self._multiply(c, "out", x=[c.chunk.gated] * 3, y=[b.part[c.card.r] for b in c.chunks], ld=s.HIDDEN, column=[0, 0, 0])

    def attend(self, c: Site) -> None:
        c.slots.fits("inkling2_read_attend", self.eight)
        b, d, far, room = c.chunk, c.dense, s.is_global(c.layer), self.room(c)
        args = self.lib.struct("ReadAttend", head=b.head, y=b.wide, k_taps=d.k_taps, v_taps=d.v_taps, q_scale=d.q_scale, r_scale=d.r_scale, bias=self.bias(c), slot=c.slots.kv[0],
                               history=c.slots.kv_history[0], work=None if far else room["work"], parts=room["parts"], out=b.gated, rows=b.rows,
                               cap=c.slots.places if far else 0, blocks=UNITS, slot_bytes=distance(c.slots.kv), history_bytes=distance(c.slots.kv_history))
        for step in ("kv", "attend", "finish"):
            self.lib.call(f"inkling2_read_{step}", queue(c), args)


class Experts:
    """prefill/kernels/inkling2_read_experts: every card routes all rows and multiplies its part of their experts, which lie in the order of the round's kernel."""

    def __init__(self, folder: Path, largest: int, faults: Faults) -> None:
        self.lib, self.largest, self.faults = Library(folder, "inkling2_read_experts", "read_experts.h"), largest, faults
        self._work: dict[int, torch.Tensor] = {}  # of a card: one layer after another uses the same

    def experts(self, c: Site) -> None:
        b, d, r, live = c.chunk, c.dense, c.card.r, c.chunk.head[3:4]
        if r not in self._work:
            size = max(self.lib.bytes("inkling2_read_experts_bytes", self.largest), self.lib.bytes("inkling2_read_route_bytes"))  # one behind the other
            self._work[r] = torch.empty(size, dtype=torch.uint8, device=c.card.device)
        self.lib.call("inkling2_read_route", queue(c), self.lib.struct("ReadRoute", x=b.x[0], router=d.router, bias=d.router_bias, live=live, pick=b.pick, weight=b.weight,
                                                                       work=self._work[r], rows=b.rows))
        self.lib.call("inkling2_read_experts", queue(c), self.lib.struct("ReadExperts", experts=c.weights.whole(c.layer, r), up_gs=d.up_gs, down_gs=d.down_gs, x=b.x[0], pick=b.pick, weight=b.weight,
                                                                         live=live, out=[one.part[r] for one in c.chunks], work=self._work[r], rows=b.rows,
                                                                         late=self.faults.word(c, "read_experts"), limit=LIMIT))


def exchanged(names: set[str], folder: Path, dense: Dense, largest: int, faults: Faults, sites: list[Site], layers: int | None = None, base: Launches = CHUNK) -> Launches:
    """The launches `base` of a chunk with the kernels of `names` (wide, attend, out, move, experts) in their places. sites: all layers of the stage on each card.
    `layers`: for how many of them a card has room."""
    if unknown := names - {"wide", "attend", "out", "move", "experts"}:
        raise ValueError(f"no such kernel for reading: {sorted(unknown)}")
    out: dict[str, Any] = {}
    if multiplies := names & {"wide", "attend", "out"}:
        attention = Attention(folder, dense, largest, layers)
        for c in sites if layers is None else ():  # with room for all of them everything is made before the first chunk
            attention.prepare(c)
        out |= {name: getattr(attention, name) for name in multiplies}
    if "move" in names:
        moves = Moves(folder, sites, largest, faults)
        out |= {name: getattr(moves, name) for name in ("start", "settle_experts", "settle_next")}
    if "experts" in names:
        out["experts"] = Experts(folder, largest, faults).experts
    return dataclasses.replace(base, **out)
