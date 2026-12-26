# SPDX-License-Identifier: Apache-2.0
"""What stands around a stage's layers in a chunk of reading (links/kernels/inkling2_read_edge): what it begins with, what crosses to the next board, and what stage C makes of the
rows behind the last layer.

    stage A   fetch: the host's record of the chunk; what the convolutions remember is cleared when a conversation begins. enter: the tokens' rows of the embedding, the first inputs
    stage B   fetch: the record, and what the copies' queue has laid into the landing set. enter: from there
    stage C   the same; behind its last layer the drafter's keys and values of the rows; behind a prompt's last chunk the head, the choice of the first word, the drafter's first block

Between two boards a card's rows go to the card with the same number, through a ring of places in the host's pinned memory: from the card into a place, and from there into the taker's landing
set, both by the copy engines beside the work. Completed blocks and features leave as soon as they are whole (plan.py, `parcels`); the partial sum, rounded to FP16, leaves last.
"""
from __future__ import annotations

import ctypes
from dataclasses import dataclass
from pathlib import Path

import torch
from safetensors import safe_open

from drafting.kernels.inkling2_draft.ending import LAYERS, SEES_ALL, Before, Ending
from models.inkling2 import shape as s
from models.inkling2.chunk.plan import Copies, Rest
from models.inkling2.engine.clib import Library, filled
from models.inkling2.engine.kernels import PATIENCE, Faults, distance, queue
from models.inkling2.engine.read_kernels import Attention
from models.inkling2.engine.read_moves import Landed, Moves, Tokens
from models.inkling2.engine.reading import Site
from models.inkling2.engine.slots import places
from models.inkling2.engine.steps import Step

F16, U8 = torch.float16, torch.uint8
RECORDS, RECORD_BYTES, HOW_BYTES = 8, 64 + 32 + 4 * 4096, 32  # ink::Chunk, a ring of ChunkRing; ink::Ways
PLACES = 2  # of the host's ring: a chunk may leave while the one before it still waits for its landing set
CONTEXT = 512  # columns of the drafter's context multiply on a card: keys and values of two heads


@dataclass(frozen=True)
class Crossing:
    """One card's rows of the state that enters layer `first`, of a chunk of `rows`: where each part lies in a landing set and in a place of the ring."""

    first: int
    rows: int
    ahead: int  # bytes a row of the moves' products for later launches

    @property
    def parts(self) -> dict[str, tuple[int, tuple[int, ...], torch.dtype]]:
        own, at, out = self.rows // s.CARDS, 0, {}
        for name, shape, dtype in (("blocks", (s.blocks_done(self.first), own, s.HIDDEN), F16), ("feature", (sum(layer < self.first for layer in s.FEATURE_LAYERS), own, s.HIDDEN), F16),
                                   ("partial", (own, s.HIDDEN), F16), ("ahead", (own * self.ahead,), U8)):
            out[name] = (at, shape, dtype)
            at += torch.Size(shape).numel() * dtype.itemsize
        return out

    @property
    def bytes(self) -> int:
        at, shape, dtype = self.parts["ahead"]
        return at + torch.Size(shape).numel()

    def of(self, room: torch.Tensor, name: str) -> torch.Tensor:
        at, shape, dtype = self.parts[name]
        return room[at : at + torch.Size(shape).numel() * dtype.itemsize].view(dtype).view(shape)


class Border:
    """The host's ring between two boards, for each of the four pairs of cards, and how many chunks each card has copied into it and out of it."""

    def __init__(self, first: int, largest: int, ahead: int) -> None:
        self.first, self.ahead, self.place_bytes = first, ahead, Crossing(first, largest, ahead).bytes
        self.rings = tuple(torch.empty(PLACES * self.place_bytes, dtype=U8, pin_memory=True) for _ in range(s.CARDS))
        self.sent, self.landed = (ctypes.c_uint32 * s.CARDS)(), (ctypes.c_uint32 * s.CARDS)()

    def forget(self) -> None:
        for r in range(s.CARDS):
            self.sent[r] = self.landed[r] = 0

    def crossing(self, rows: int) -> Crossing:
        return Crossing(self.first, rows, self.ahead)


def records() -> torch.Tensor:
    """The host's ring of chunks, int32 [8][words]; `write_record` fills a place."""
    return torch.zeros(RECORDS, RECORD_BYTES // 4, dtype=torch.int32, pin_memory=True)


class Edge:
    """For the four cards of one stage."""

    def __init__(self, folder: Path, sites: list[Site], moves: Moves, faults: Faults, ring: torch.Tensor, largest: int, before: Border | None, behind: Border | None,
                 tables: tuple[torch.Tensor, ...] = ()) -> None:
        """sites: the stage's first layer on its cards. before, behind: None where the stage begins with the tokens, and where the model ends. tables: stage A, the embedding's quarters.
        Neither before nor tables: a cut-down stage whose first inputs are put there by a test."""
        if before and tables:
            raise ValueError("a stage begins with the tokens and the embedding, or behind another board")
        self.lib, self.moves, self.faults, self.ring, self.before, self.behind, self.tables = Library(folder, "inkling2_read_edge", "read_edge.h"), moves, faults, ring, before, behind, tables
        devices = [c.card.device for c in sites]
        self.alone = len(set(devices)) == 1
        for d in dict.fromkeys(devices):
            with torch.cuda.device(d):
                if code := self.lib.so.inkling2_read_edge_load():
                    raise RuntimeError(f"inkling2_read_edge_load: CUDA error {code}")
        self.count = [torch.zeros(4, dtype=torch.int32, device=d) for d in devices]
        self.how = [torch.zeros(HOW_BYTES, dtype=U8, device=d) for d in devices]
        self.flags = [torch.zeros(self.lib.bytes("inkling2_read_edge_flags_bytes"), dtype=U8, device=d) for d in devices]
        self.rings = [torch.tensor([[ring.data_ptr(), ring[0].numel() * ring.dtype.itemsize, distance(ring)] for ring in moves.rings(r)], dtype=torch.int64, device=d) for r, d in enumerate(devices)]
        self.landing = [torch.empty(before.place_bytes, dtype=U8, device=d) for d in devices] if before else []
        if behind:
            moves.leaving = tuple(torch.empty(largest // s.CARDS, s.HIDDEN, dtype=F16, device=d) for d in devices)

    @property
    def begins(self) -> bool:
        """The stage makes its own beginning."""
        return bool(self.before or self.tables)

    def forget(self) -> None:
        """As before the first chunk: the first launches of all kernels have counted too, and the cards' flags to each other hold numbers that come again. No chunk may be under way."""
        for t in (*self.count, *self.flags):
            t.zero_()
        self.moves.forget()
        self.ring.zero_()
        for border in filter(None, (self.before, self.behind)):
            border.forget()

    def fetch(self, c: Site) -> None:
        b, r = c.chunk, c.card.r
        self.lib.call("inkling2_read_take", queue(c), self.lib.struct("InkReadTake", ring=self.ring, count=self.count[r], head=b.head, how=self.how[r], token=None if self.before else b.token,
                                                                      rows=b.rows, pad=0, late=self.faults.word(c, "read_edge")))
        self.lib.call("inkling2_read_clear", queue(c), self.lib.struct("InkReadClear", head=b.head, ring=self.rings[r], rings=len(self.rings[r]), pad=0))
        if self.before:
            crossing = self.before.crossing(b.rows)
            taken = crossing.of(self.landing[r], "feature")
            b.feature[: len(taken)].copy_(taken)
            self.moves.ahead(r, b.rows).copy_(crossing.of(self.landing[r], "ahead"))

    def enter(self, c: Site) -> None:
        if self.before:
            crossing = self.before.crossing(c.chunk.rows)
            self.moves.begin(c, Landed(*(crossing.of(self.landing[c.card.r], name) for name in ("partial", "blocks"))))
        else:
            self.moves.begin(c, Tokens(c.chunk.token, self.tables))

    def meet(self, c: Site, number: int) -> None:
        """What the other cards have stored in this one's memory can be read behind it. One device that plays all four cards does one thing after another anyway."""
        if not self.alone:
            self.lib.call("inkling2_read_meet", queue(c), self.lib.struct("InkReadMeet", head=c.chunk.head, card=c.card.r, number=number, flags=self.flags, late=self.faults.word(c, "read_edge"), limit=PATIENCE))

    def copy(self, c: Site, copies: Copies) -> ctypes.Structure:
        """For a queue of copies, to be given to `inkling2_read_copy`."""
        b, r, out, p, border = c.chunk, c.card.r, copies.out, copies.parcel, self.behind if copies.out else self.before
        leaving = self.moves.leaving if out else ()
        if border is None or leaving is None:
            raise ValueError("no board lies on that side")
        crossing, struct, part = border.crossing(b.rows), self.lib.structs["InkReadCopy"], self.lib.structs["InkReadPart"]
        parts = []
        for name, some in ((p.rest.value, None),) if p.rest else (("blocks", p.blocks), ("feature", p.features)):
            at, shape, dtype = crossing.parts[name]
            each, which = torch.Size(shape[1:]).numel() * dtype.itemsize, range(shape[0]) if some is None else some
            skip, size = which.start * each, len(which) * each
            if not size:
                continue
            if out:
                card = {"blocks": b.blocks, "feature": b.feature, "partial": leaving[r], "ahead": self.moves.ahead(r, b.rows)}[name].view(-1).view(U8)[skip : skip + size]
            else:
                card = self.landing[r][at + skip : at + skip + size]
            parts.append(filled(part, {"host": border.rings[r][at + skip :], "card": card, "bytes": size}))
        filled_, parts = len(parts), parts + [part()] * (12 - len(parts))
        return filled(struct, {"count": ctypes.addressof(border.sent if out else border.landed) + 4 * r, "begins": int(not p.number), "out": int(out), "places": PLACES, "parts": filled_,
                               "place_bytes": border.place_bytes, "part": parts})


class Tail:
    """Stage C behind its last layer: the rows' keys and values for the drafter, and what follows a prompt's last chunk."""

    def __init__(self, pack: Path, edge: Edge, attention: Attention, ending: Ending, devices: tuple[torch.device, ...], layers: int = s.LAYERS) -> None:
        """layers: how many the model has. A cut-down copy never makes the features in front of later ones, and the drafter reads all eight: it is given zeros for those, for in the chunk's
        own room for them lies what a chunk of another size has left there, rows that nobody lives in among it."""
        self.edge, self.attention, self.ending = edge, attention, ending
        self.never = frozenset(j for j, layer in enumerate(s.FEATURE_LAYERS[:-1]) if layer >= layers)
        self.zeros = [torch.zeros(s.CHUNKS[0] // s.CARDS, s.HIDDEN, dtype=F16, device=d) for d in devices] if self.never else []
        self.x = [torch.zeros(s.ROWS, s.HIDDEN, dtype=F16, device=d) for d in devices]  # the last row, in row 0: the head's input
        self.matrix, self.norm, self.k_norm, self.markov, self.share = [], [], [], [], []
        dense = attention.dense.lib
        self.shape = dense.struct("InkDenseShape", k=s.HIDDEN, bits=16, rows=[CONTEXT, 0, 0])
        for r, d in enumerate(devices):
            with safe_open(pack / f"draft.r{r}", "pt", device=str(d)) as f:
                plain = [f.get_tensor(f"D{i}.context").contiguous() for i in range(LAYERS)]
                self.norm.append([f.get_tensor(f"D{i}.context_norm") for i in range(LAYERS)])
                self.k_norm.append([f.get_tensor(f"D{i}.context_k_norm") for i in range(LAYERS)])
                self.markov.append(f.get_tensor("markov_norm"))
                self.share.append(f.get_tensor("shares").contiguous())
            made = [torch.empty(dense.bytes("inkling2_dense_bytes", self.shape), dtype=U8, device=d) for _ in plain]
            with torch.cuda.device(d):
                on, inexact = torch.cuda.current_stream(d), torch.zeros(1, dtype=torch.int32, device=d)
                for src, matrix in zip(plain, made):
                    dense.call("inkling2_dense_prepare", on, dense.struct("InkDensePrepare", shape=self.shape, bf16=0, src=src, matrix=matrix, inexact=inexact))
                on.synchronize()
            self.matrix.append(made)

    def _features(self, c: Site) -> list[torch.Tensor]:
        return [self.zeros[c.card.r] if j in self.never else c.chunk.feature[j] for j in range(len(s.FEATURE_LAYERS))]

    def _mix(self, c: Site, layers: tuple[int, ...]) -> None:
        r, b = c.card.r, c.chunk
        self.edge.lib.call("inkling2_read_mix", queue(c), self.edge.lib.struct(
            "InkReadMix", head=b.head, card=r, rows=b.rows, mixes=len(layers), pad=0, feature=self._features(c), share=self.share[r][layers[0]], norm=[*(self.norm[r][i] for i in layers), None][:3],
            x=[one.x for one in c.chunks]))

    def _keep(self, c: Site, layer: int, which: int) -> None:
        r, b, lib, kv = c.card.r, c.chunk, self.attention.lib, self.ending.seats[c.card.r].kv[layer]
        y = b.gated.view(-1)[: b.rows * CONTEXT].view(b.rows, CONTEXT)
        far = layer == SEES_ALL
        lib.call("inkling2_read_multiply", queue(c), lib.struct("ReadMultiply", head=b.head, matrix=self.matrix[r][layer], k=s.HIDDEN, group=[CONTEXT, 0, 0], rows=b.rows, last=0 if far else s.RING,
                                                                x=[b.x[which]] * 3, y=list(y.chunk(s.CARDS)), ld=CONTEXT, column=[0, 0, 0]))
        lib.call("inkling2_read_context", queue(c), lib.struct("ReadContext", head=b.head, y=y, k_norm=self.k_norm[r][layer], slot=kv[0], rows=b.rows, cap=places(kv) if far else 0, slot_bytes=distance(kv)))

    def rows(self, sites: list[Site]) -> list[Step]:
        """Behind every chunk. The inputs of three layers find room at a time, in the memory of the attention's inputs."""
        out: list[Step] = []

        def step(name: str, run) -> None:
            out.append(Step(name, s.LAYERS, sites, run))

        for n, layers in enumerate(((0, 1, 2), (3, 4))):
            if n:
                step("meet 1", lambda c: self.edge.meet(c, 1))  # nobody multiplies with the inputs before any more
            step(f"mix {n}", lambda c, layers=layers: self._mix(c, layers))
            step(f"meet {2 * n}", lambda c, n=n: self.edge.meet(c, 2 * n))
            for which, layer in enumerate(layers):
                step(f"D{layer} context", lambda c, layer=layer, which=which: self._keep(c, layer, which))
        return out

    def last(self, sites: list[Site]) -> list[Step]:
        """Behind a prompt's last chunk only."""

        def gather(c: Site) -> None:
            r, b, stores = c.card.r, c.chunk, [seat.store for seat in self.ending.seats]
            self.edge.lib.call("inkling2_read_last", queue(c), self.edge.lib.struct(
                "InkReadLast", head=b.head, card=r, rows=b.rows, feature=self._features(c), share=self.share[r][LAYERS], norm=self.markov[r], x=[x[0] for x in self.x],
                store=[store[0, LAYERS, s.ROWS - 1] for store in stores], store_bytes=distance(stores[r])))

        made = [self.ending.launches(c.card.r, Before(c.chunk.head, self.x[c.card.r], None, self.edge.how[c.card.r])) for c in sites]
        return [Step("last", s.LAYERS, sites, gather), Step("meet 3", s.LAYERS, sites, lambda c: self.edge.meet(c, 3)),
                *(Step(name, s.LAYERS, sites, lambda c, i=i: made[c.card.r][i][1]()) for i, (name, _) in enumerate(made[0]))]
