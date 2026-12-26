# SPDX-License-Identifier: Apache-2.0
"""The kernel libraries in the place of the plain launches of a round of writing.

Each class here is one library: `prepare` makes, once a layer and card, what its kernel keeps in the card's memory; the other functions are entries of
`steps.Launches`. A kernel is given the address of slot 0 and the distance to the next slot and finds the slot in the round's head. A launch that waits in
vain writes a word that says who was missing (`Faults`) and sets the head's `live` to 0, so that the launches behind it do nothing.
"""
from __future__ import annotations

import dataclasses
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, Generic, Literal, TypeVar

import torch

from models.inkling2 import shape as s
from models.inkling2.engine import reading, writing
from models.inkling2.engine.bits import DenseBits
from models.inkling2.engine.clib import Library
from models.inkling2.engine.packs import BLOCKS
from models.inkling2.engine.steps import ROUND, Launches
from models.inkling2.engine.weights import Laid
from models.inkling2.engine.writing import AFTER_ATTENTION, AFTER_EXPERTS, AT, Site

PATIENCE = 5_500_000_000  # clock ticks a launch waits for others, on its board or before it: 4 s (FRAME.md, "Ending with an error"). The driver of this machine has stood still for 3.4 s while others
# pinned memory (MEASURED 2026-12-26); if that falls between the launches of two cards of a board, nothing is lost
FP16, MAIL = 0, 2  # enum InkDenseTo
Key = tuple[int, int]  # layer, card's number in its board
Any_ = writing.Site | reading.Site
T = TypeVar("T")


def queue(c: Any_) -> torch.cuda.Stream:
    return torch.cuda.current_stream(c.card.device)


def distance(slots: torch.Tensor) -> int:
    """Bytes from one conversation's part of a buffer [slots, ...] to the next one's."""
    return slots.stride(0) * slots.dtype.itemsize


class Made(Generic[T]):
    """What a kernel makes once of a layer's weights on a card. `layers`: for how many layers a card has room; None: for all that are asked for, and then they
    are asked for before anything is recorded."""

    def __init__(self, make: Callable[[Any_], T], layers: int | None) -> None:
        self.make, self.layers, self._of = make, layers, dict[Key, T]()

    def __call__(self, c: Any_) -> T:
        key = (c.layer, c.card.r)
        if key not in self._of:
            mine = [k for k in self._of if k[1] == c.card.r]
            for old in mine[: len(mine) + 1 - self.layers] if self.layers else []:
                del self._of[old]
            self._of[key] = self.make(c)
        return self._of[key]


class Faults:
    """How long a launch waits, in clock ticks, and what one that has waited in vain says, a card and library, in pinned memory. The first word is zero as long as all is well."""

    MOST, LINE = 256, 32  # libraries on cards; numbers from one's word to the next one's, so that no two share a line of memory

    def __init__(self, patience: int = PATIENCE) -> None:
        self.patience = patience
        self._words: dict[tuple[int, int, str], torch.Tensor] = {}
        self._room: torch.Tensor | None = None

    def open(self) -> torch.Tensor:
        """Room for all of them at once: pinned memory cannot be asked for while a graph is recorded, and a launch may be made for the first time there."""
        if self._room is None:
            self._room = torch.zeros(self.MOST, self.LINE, dtype=torch.int32, pin_memory=True)
        return self._room

    def word(self, c: Any_, library: str) -> torch.Tensor:
        key = (c.card.stage, c.card.r, library)
        if key not in self._words:
            self._words[key] = self.open()[len(self._words), :2]  # an IndexError: more than MOST
        return self._words[key]

    def __bool__(self) -> bool:
        """There are launches that may wait in vain."""
        return bool(self._words)

    def look(self) -> None:
        """Raises if a launch has waited in vain. Only the first one is worth reading: what follows a lost launch is lost too."""
        bad = [f"stage {stage} card {r} {library}: {int(word[0]) & 0xFFFFFFFF:#010x}" for (stage, r, library), word in self._words.items() if int(word[0])]
        if bad:
            raise RuntimeError("a launch waited in vain. " + "; ".join(bad))


class Dense:
    """decode/kernels/inkling2_dense: the wide multiply, and the out multiply with its sending. Reading multiplies with the same two matrices (read_kernels.py)."""

    def __init__(self, folder: Path, bits: DenseBits | int, layers: int | None = None) -> None:
        self.lib, self.bits, self.layers = Library(folder, "inkling2_dense", "inkling2_dense.h"), DenseBits.all(bits) if isinstance(bits, int) else bits, layers
        self.matrices = Made(self._both, layers)

    def _both(self, c: Any_) -> dict[Literal["wide", "out"], tuple[Any, torch.Tensor]]:
        """Each matrix with its struct InkDenseShape."""
        return {"wide": self._matrix(c, "wide", s.HIDDEN, [g.stop - g.start for g in s.Wide(c.layer).groups]), "out": self._matrix(c, "out", s.Q, [s.HIDDEN, 0, 0])}

    def _matrix(self, c: Any_, which: Literal["wide", "out"], inputs: int, rows: list[int]) -> tuple[Any, torch.Tensor]:
        """As the pack has it, if it lies there in this order; else made here from the plain one."""
        bits, given = self.bits.at(c.layer, which), getattr(c.dense, which)
        if not isinstance(given, Laid):
            return self.packed(c, c.dense.plain(which), bits, rows)
        shape = self.lib.struct("InkDenseShape", k=inputs, bits=bits, rows=rows)
        size = self.lib.bytes("inkling2_dense_bytes", shape)
        if (given.bits, given.matrix.numel()) != (bits, size):
            raise ValueError(f"layer {c.layer}: the pack's {which} matrix has {given.bits} bits in {given.matrix.numel():,} bytes, asked for are {bits} in {size:,}")
        return shape, given.matrix

    def packed(self, c: Any_, plain: torch.Tensor, bits: int, rows: list[int]) -> tuple[Any, torch.Tensor]:
        """plain [rows of up to three groups, inputs] in FP16, which must stay where it is until the card has read it."""
        shape = self.lib.struct("InkDenseShape", k=plain.shape[1], bits=bits, rows=rows)
        matrix = torch.empty(self.lib.bytes("inkling2_dense_bytes", shape), dtype=torch.uint8, device=plain.device)
        inexact = torch.zeros(1, dtype=torch.int32, device=plain.device)
        self.lib.call("inkling2_dense_prepare", queue(c), self.lib.struct("InkDensePrepare", shape=shape, bf16=0, src=plain, matrix=matrix, inexact=inexact))
        return shape, matrix

    def wide(self, c: Site) -> None:
        (shape, matrix), b = self.matrices(c)["wide"], c.round
        x = [b.x[i if s.is_global(c.layer) else 0] for i in range(3)]
        self.lib.call("inkling2_dense", queue(c), self.lib.struct("InkDense", shape=shape, to=FP16, matrix=matrix, round=b.head, x=x, y=b.wide, ld=s.WIDE_OUT,
                                                                 column=[0, AT["k"].start, AT["v"].start], card=c.card.r, passing=0, box=[None] * 4))

    def out(self, c: Site) -> None:
        (shape, matrix), b, r = self.matrices(c)["out"], c.round, c.card.r
        box = [None if i == r else mail[AFTER_ATTENTION, r] for i, mail in enumerate(c.mails)]
        self.lib.call("inkling2_dense", queue(c), self.lib.struct("InkDense", shape=shape, to=MAIL, matrix=matrix, round=b.head, x=[b.gated] * 3, y=b.part, ld=s.HIDDEN,
                                                                 column=[0, 0, 0], card=r, passing=0, box=box))


class Attend:
    """decode/kernels/inkling2_attend."""

    def __init__(self, folder: Path, faults: Faults) -> None:
        self.lib, self.faults = Library(folder, "inkling2_attend", "attend.h"), faults
        self.eight = self.lib.number("inkling2_attend_kv_bits") == 8
        self._table: dict[Key, torch.Tensor] = {}
        self._room: dict[int, torch.Tensor] = {}

    def prepare(self, c: Site) -> None:
        c.slots.fits("inkling2_attend", self.eight)
        d, device = c.dense, c.card.device
        table = self._table[c.layer, c.card.r] = torch.empty(self.lib.bytes("inkling2_attend_table_bytes"), dtype=torch.uint8, device=device)
        weights = self.lib.struct("inkling2_attend_weights", q_scale=d.q_scale, r_scale=d.r_scale, rel_proj=d.rel_proj, k_taps=d.k_taps, v_taps=d.v_taps)
        self.lib.call("inkling2_attend_prepare", queue(c), weights, table)
        if not c.slots.foreign:
            c.slots.numbers()
        if c.card.r not in self._room:
            self._room[c.card.r] = torch.full((self.lib.bytes("inkling2_attend_room_bytes"),), 0x7F, dtype=torch.uint8, device=device)

    def attend(self, c: Site) -> None:
        kv, history, b = c.slots.kv, c.slots.kv_history, c.round
        self.lib.call("inkling2_attend", queue(c), self.lib.struct(
            "inkling2_attend_args", wide=b.wide, round=b.head, kv=kv[0], history=history[0], table=self._table[c.layer, c.card.r], out=b.gated, room=self._room[c.card.r],
            status=self.faults.word(c, "attend"), kv_step=distance(kv), history_step=distance(history), limit=self.faults.patience, places=c.slots.places, plain=0))


class Settle:
    """links/kernels/inkling2_settle. The settles of a card are a chain: each makes the next one's scores and earlier rows ready, so all are exchanged together."""

    def __init__(self, folder: Path, faults: Faults) -> None:
        self.lib, self.faults = Library(folder, "inkling2_settle", "inkling2_settle.h"), faults
        self._table: dict[tuple[int, int, str], torch.Tensor] = {}
        self._card: dict[int, dict[str, torch.Tensor]] = {}

    def prepare(self, c: Site) -> None:
        d, n, r = c.dense, c.next, c.card.r
        self._make(c, c.layer, "experts", d.attn_taps, d.mlp_query[None], d.mlp_norm[None])
        self._make(c, c.layer, "next", d.mlp_taps, n.query, n.norm)
        if n.middle:
            self._make(c, c.layer + 1, "experts", n.middle.taps, n.middle.query[None], n.middle.norm[None])
        if r not in self._card:
            device = c.card.device
            self._card[r] = {  # scores and the rows before are read by one settle while it writes the next one's: two of each, in turn
                "scores": torch.empty(2, 3, s.ROWS, writing.MAX_BLOCKS, dtype=torch.float32, device=device),
                "before": torch.empty(2, s.TAPS - 1, s.HIDDEN, dtype=torch.float16, device=device),
                "meet": torch.full((self.lib.bytes("inkling2_settle_meet_bytes"),), 0x7F, dtype=torch.uint8, device=device),
            }

    def _make(self, c: Site, layer: int, which: str, taps: torch.Tensor, query: torch.Tensor, norm: torch.Tensor) -> None:
        if (layer, c.card.r, which) not in self._table:
            asks = query.shape[0]
            table = self._table[layer, c.card.r, which] = torch.empty(self.lib.bytes("inkling2_settle_table_bytes", asks), dtype=torch.uint8, device=taps.device)
            self.lib.call("inkling2_settle_prepare", queue(c), self.lib.struct("InkSettlePrepare", taps=taps, query=query, norm=norm, asks=asks, table=table))

    def forget(self) -> None:
        """What one settle leaves for the next, as if none had run yet: not a number."""
        for own in self._card.values():
            own["scores"].fill_(torch.nan)
            own["before"].fill_(torch.nan)

    def start(self, c: Site) -> None:
        """What a settle leaves for the next one, for the first of a stage, in plain torch."""
        b, own = c.round, self._card[c.card.r]
        done = s.blocks_done(c.layer + 1)
        scores = torch.einsum("h,bnh->nb", c.dense.mlp_query, b.blocks[:done].float()) / s.HIDDEN**0.5
        own["scores"][0, 0, :, :done] = scores
        ring = c.slots.sum_history.index_select(0, b.head[1:2])[0, AFTER_ATTENTION]
        own["before"][0] = ring[(b.pos - (s.TAPS - 1) + b.row[: s.TAPS - 1]) % s.HISTORY]

    def begins(self, c: Site) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """For the launch that stands before a stage's first settle: the settle's table, and where it looks for its scores and for the rows before the round. The last
        settle of a stage leaves the next board's scores in the same place."""
        own = self._card[c.card.r]
        return self._table[c.layer, c.card.r, "experts"], own["scores"][0, :1], own["before"][0]

    def settle_experts(self, c: Site) -> None:
        self._settle(c, AFTER_ATTENTION, "experts", asks=1, set_=c.layer % s.BLOCK_LAYERS == 0, done=s.blocks_done(c.layer + 1), keep=False, tap=None,
                     next_asks=c.next.query.shape[0], next_table=self._table[c.layer, c.card.r, "next"], next_history=c.slots.sum_history[0, AFTER_EXPERTS])

    def settle_next(self, c: Site) -> None:
        n, r = c.next, c.card.r
        tap = c.round.feature[s.FEATURE_LAYERS.index(n.layer)] if n.layer in s.FEATURE_LAYERS and not n.head else None
        self._settle(c, AFTER_EXPERTS, "next", asks=n.query.shape[0], set_=False, done=s.blocks_done(n.layer), keep=n.layer % s.BLOCK_LAYERS == 0 and not n.head, tap=tap,
                     next_asks=0 if n.head else 1, next_table=None if n.head else self._table[n.layer, r, "experts"], next_history=self._ring_after(c))

    def _ring_after(self, c: Site) -> torch.Tensor | None:
        """The ring of the settle that follows this layer's end: none at a stage's end, where the next board has its own."""
        return self._rings.get((c.layer + 1, c.card.r))

    def knows(self, sites: list[Site]) -> None:
        """All layers of the stage on these cards, so that a settle can look up the next layer's ring."""
        self._rings = {(c.layer, c.card.r): c.slots.sum_history[0, AFTER_ATTENTION] for c in sites}

    def _settle(self, c: Site, epoch: int, which: str, *, asks: int, set_: bool, done: int, keep: bool, tap: torch.Tensor | None, next_asks: int,
                next_table: torch.Tensor | None, next_history: torch.Tensor | None) -> None:
        b, own, turn = c.round, self._card[c.card.r], epoch  # the settle after an attention reads set 0 and writes set 1, the one after the experts the other way
        self.lib.call("inkling2_settle", queue(c), self.lib.struct(
            "InkSettle", round=b.head, mail=b.mail[epoch], part=b.part, card=c.card.r, asks=asks, table=self._table[c.layer, c.card.r, which], before=own["before"][turn],
            history=c.slots.sum_history[0, epoch], slot_bytes=distance(c.slots.sum_history), partial=b.partial, set=int(set_), done=done, keep=int(keep), blocks=b.blocks, tap=tap,
            scores=own["scores"][turn], x=b.x, next_asks=next_asks, next_table=next_table, next_scores=own["scores"][1 - turn], next_history=next_history,
            next_before=own["before"][1 - turn], meet=own["meet"], status=self.faults.word(c, "settle"), limit=self.faults.patience))


class Experts:
    """decode/kernels/inkling2_experts: routing, the experts and the sending in one launch."""

    def __init__(self, folder: Path, faults: Faults) -> None:
        self.lib, self.faults = Library(folder, "inkling2_experts", "inkling2_experts.h"), faults
        self._router: dict[Key, torch.Tensor] = {}
        self._experts: dict[Key, torch.Tensor | int] = {}
        self._scratch: dict[int, torch.Tensor] = {}

    def reorder(self, pack: torch.Tensor, to: torch.Tensor) -> None:
        """A layer's experts from the order of the pack files to the kernel's; as many bytes elsewhere on the card."""
        self.lib.call("inkling2_experts_prepare", torch.cuda.current_stream(pack.device), *(pack[first:] for first, _ in BLOCKS.values()), s.EXPERTS, to)

    def place(self, c: Site, experts: torch.Tensor | int) -> None:
        """Where the layer's experts lie in the kernel's order: a tensor or an address."""
        key, device = (c.layer, c.card.r), c.card.device
        self._experts[key] = experts
        self._router[key] = torch.empty_like(c.dense.router)
        self.lib.call("inkling2_router_prepare", queue(c), c.dense.router, self._router[key])
        if c.card.r not in self._scratch:
            self._scratch[c.card.r] = torch.empty(self.lib.bytes("inkling2_experts_bytes"), dtype=torch.uint8, device=device)
            self.lib.call("inkling2_experts_start", queue(c), self._scratch[c.card.r])

    def experts(self, c: Site) -> None:
        b, d, r = c.round, c.dense, c.card.r
        mail = [box[AFTER_EXPERTS, r] for i, box in enumerate(c.mails) if i != r]
        self.lib.call("inkling2_experts", queue(c), self.lib.struct(
            "Inkling2Experts", round=b.head, x=b.x[0], router=self._router[c.layer, r], bias=d.router_bias, up_gs=d.up_gs, down_gs=d.down_gs, experts=self._experts[c.layer, r],
            scratch=self._scratch[r], table=b.table.words, part=b.part, mail=mail, status=self.faults.word(c, "experts"), limit=self.faults.patience))


def exchanged(names: set[str], folder: Path, sites: list[Site], placed: Mapping[Key, torch.Tensor | int], faults: Faults, dense: Dense | DenseBits | int = 16) -> Launches:
    """The plain launches with the kernels of `names` (wide, out, attend, settle, experts) in their places, ready for these sites: all layers of a stage.
    placed: where each layer's experts lie on a card, in the kernel's order; looked at only if `experts` is among the names. dense: the matrices, or in how many
    bits a weight they are to be made."""
    if unknown := names - {"wide", "out", "attend", "settle", "experts"}:
        raise ValueError(f"no such kernel: {sorted(unknown)}")
    out: dict[str, Any] = {}
    if names & {"wide", "out"}:
        dense = dense if isinstance(dense, Dense) else Dense(folder, dense)
        for c in sites:
            dense.matrices(c)
        out |= {name: getattr(dense, name) for name in names & {"wide", "out"}}
    if "attend" in names:
        attend = Attend(folder, faults)
        for c in sites:
            attend.prepare(c)
        out["attend"] = attend.attend
    if "settle" in names:
        settle = Settle(folder, faults)
        settle.knows(sites)
        for c in sites:
            settle.prepare(c)
        out |= {name: getattr(settle, name) for name in ("start", "settle_experts", "settle_next")}
    if "experts" in names:
        experts = Experts(folder, faults)
        for c in sites:
            experts.place(c, placed[c.layer, c.card.r])
        out["experts"] = experts.experts
    return dataclasses.replace(ROUND, **out)
