# SPDX-License-Identifier: Apache-2.0
"""The chain of the reading moves as the engine launches it (engine/read_moves.py), against the engine's plain launches. No card is needed.

The kernel's place is taken by `Contract`, which does in plain torch on the addresses it is given what read_move.h promises, and nothing the adapter says besides: a wrong
address, a place in `ahead` that another launch reads, a later query that is not the later launch's own, all give other numbers. The kernel itself is tested in
prefill/tests/test_inkling2_read_move.py, and both together on the cards by relay.py.
"""
import contextlib
import ctypes
import math
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from models.inkling2 import shape as s
from models.inkling2.engine import clib, read_moves, reading
from models.inkling2.engine.cards import Card
from models.inkling2.engine.reading import Chunk, Site
from models.inkling2.engine.slots import LayerSlots
from models.inkling2.engine.weights import Begin

HEADER = Path(__file__).parents[3] / "prefill/kernels/inkling2_read_move/read_move.h"
F16, F32, H, CPU = torch.float16, torch.float32, s.HIDDEN, torch.device("cpu")
TOKENS = 1000  # of a small table
torch.set_grad_enabled(False)


def at(address: int, shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
    return torch.frombuffer((ctypes.c_char * (math.prod(shape) * dtype.itemsize)).from_address(address), dtype=dtype).view(shape)


def normed(v: torch.Tensor) -> torch.Tensor:
    return v * torch.rsqrt(v.square().mean(-1, keepdim=True) + 1e-6)


class Contract:
    """What read_move.h says of the four functions."""

    def __init__(self, folder: Path, name: str, *headers: str) -> None:
        self.structs, self.numbers = clib.structs(HEADER.read_text()), clib.constants(HEADER.read_text())
        self.so, self.known, self.launched = SimpleNamespace(inkling2_read_move_load=lambda: 0), {}, []

    def bytes(self, function: str, *args: int) -> int:
        return {"inkling2_read_move_flags_bytes": lambda: 128, "inkling2_read_move_ahead_bytes": lambda rows: rows // 4 * 6 * 48,
                "inkling2_read_move_weights_bytes": lambda n, later: (4 + n) * 2 * H + (n + later) * 4 * H}[function](*args)

    def call(self, function: str, _queue: None, *args) -> None:
        self._prepare(*args) if function == "inkling2_read_move_prepare" else self._launch(*args)

    def _prepare(self, taps, queries, norms, n, later, count, weights) -> None:
        assert (norms is None) == (n == 0) and (queries is None or len(queries) == n)
        self.known[weights.data_ptr()] = (taps if taps is None else taps.clone(), queries, norms, [at(later[m], (H,), F32).clone() for m in range(count)])

    def _launch(self, a) -> None:
        own, me = a.rows // 4, getattr(a, "self")
        _, slot, pos, live = at(a.head, (4,), torch.int32).tolist()
        taps, queries, norms, later = self.known[a.weights]
        come, partial = getattr(a, "from"), at(a.partial, (own, H), F32)
        assert a.alone == 1 and len(later) == a.next
        form = (a.done, a.queries, a.next)  # `built` of read_move.cu
        assert form in {(0, 0, 0), (0, 1, 1), (8, 1, 0)} or (a.done and (a.queries, a.next) in {(1, 1), (1, 2), (3, 0)}), form
        self.launched.append((a.number, *form))
        if come == self.numbers["INKLING2_FROM_PARTS"]:
            self._sum(a, own, me, slot, pos, live, taps, partial)
        elif come == self.numbers["INKLING2_FROM_LANDING"]:
            partial.copy_(at(a.landed_partial, (own, H), F16))
            at(a.blocks, (8, own, H), F16)[: a.done].copy_(at(a.landed_blocks, (a.done, own, H), F16))
        else:
            token = at(a.token, (a.rows,), torch.int32)[me * own : (me + 1) * own].long()
            partial.copy_(torch.cat([at(t, (TOKENS, H // 4), F16)[token] for t in a.table], dim=1))
        v = partial.clone()
        if a.feature:
            at(a.feature, (own, H), F16).copy_(v.half())
        if not a.queries:
            return
        now, ahead = normed(v), at(a.ahead, (6, own, 12), F32)
        blocks = at(a.blocks, (8, own, H), F16)[: a.done].float() if a.done else torch.zeros(0, own, H)
        for q in range(a.queries):
            if a.done:
                weight = ahead[a.place[q]].clone()
                e = now @ queries[q] / math.sqrt(H)
                all_ = torch.logaddexp(weight[:, 0], e)
                theirs = torch.einsum("nj,jnh->nh", weight[:, 1 : 1 + a.done], blocks)
                x = normed(theirs * (weight[:, 0] - all_).exp()[:, None] + now * (e - all_).exp()[:, None]) * norms[q]
            else:
                x = now * norms[q]
            for c in range(4) if a.everywhere else [me]:
                there = at(a.x[c], (a.queries, a.rows, H), F16)[q, me * own : (me + 1) * own] if a.everywhere else at(a.x[c], (own, H), F16)
                there.copy_(x.half())
        if a.block:
            at(a.block, (own, H), F16).copy_(now.half())
            blocks = torch.cat([blocks, now[None]])
        for m, query in enumerate(later):
            e = torch.einsum("jnh,h->nj", blocks, query) / math.sqrt(H)
            ahead[a.next_place[m]] = torch.cat([torch.logsumexp(e, -1, keepdim=True), torch.softmax(e, -1), torch.zeros(own, 11 - e.shape[1])], dim=1)

    def _sum(self, a, own: int, me: int, slot: int, pos: int, live: int, taps: torch.Tensor, partial: torch.Tensor) -> None:
        """The four cards' parts, the convolution, its history."""

        def added(parts, rows: int) -> torch.Tensor:
            return sum((at(p, (rows, H), F16).float() for p in parts), torch.zeros(rows, H)).half()

        history, mine = [at(p + slot * a.history_bytes, (32, H), F16) for p in a.history], added(a.part, own)
        line = torch.cat([added(a.edge, 3) if me else history[0][[(pos - 3 + i) % 32 for i in range(3)]], mine]).float()
        v = (line[3:] + sum(taps[lag] * line[3 - lag : 3 - lag + own] for lag in range(4))) / math.sqrt(5)
        for row in range(own):
            if live - 32 <= me * own + row < live:
                for ring in history:
                    ring[(pos + me * own + row) % 32] = mine[row]
        partial.copy_(v if a.set else v + partial)


def bf16(*shape: int) -> torch.Tensor:
    return torch.randn(*shape).bfloat16().float()


def constants(layer: int) -> SimpleNamespace:
    inputs = 3 if s.is_global(layer) else 1
    return SimpleNamespace(attn_taps=bf16(4, H) / 8, mlp_taps=bf16(4, H) / 8, mlp_query=torch.randn(H) / 4, mlp_norm=bf16(H),
                           attn_query=torch.randn(inputs if layer else 0, H) / 4, attn_norm=bf16(inputs, H))


class Board:
    """Four cards with a chunk's buffers and the slots of some layers, all on the processor."""

    def __init__(self, layers: range, rows: int, dense: dict[int, SimpleNamespace], end: Begin | None) -> None:
        self.chunks = tuple(Chunk(rows, **{name: torch.full(shape, 7, dtype=dtype) for name, (shape, dtype) in reading.specs(rows).items()}) for _ in range(4))
        weights = SimpleNamespace(begin=lambda layer, r: Begin.of(layer, dense[layer]))
        self.sites = []
        for layer in layers:
            slots = [LayerSlots(layer, torch.empty(2, 0), torch.empty(2, 0), torch.zeros(2, 2, 32, H, dtype=F16)) for _ in range(4)]
            next_ = end if layer == layers[-1] else Begin.of(layer + 1, dense[layer + 1])
            self.sites.append([Site(Card(0, r, CPU), layer, dense[layer], next_, slots[r], 1, None, self.chunks[r], self.chunks, weights) for r in range(4)])

    def told(self) -> dict[str, torch.Tensor]:
        """All that a launch may have changed, the inputs of the next one among it."""
        out = {f"card {r} {name}": getattr(b, name) for r, b in enumerate(self.chunks) for name in ("partial", "blocks", "x", "feature")}
        return out | {f"card {c.card.r} rings of layer {c.layer}": c.slots.sum_history for sites in self.sites for c in sites}


Off = tuple[float, str]  # how far something is off at most, as a part of the largest number there, and where


def off(plain: Board, ours: Board, where: str, worst: Off) -> Off:
    for (what, want), have in zip(plain.told().items(), ours.told().values(), strict=True):
        far = float((have.float() - want.float()).abs().max() / want.float().abs().max().clamp_min(1e-3))
        worst = max(worst, (far if far == far else math.inf, f"{where}: {what}"))
    return worst


def chain(monkeypatch, board: Board, rows: int) -> read_moves.Moves:
    monkeypatch.setattr(read_moves, "Library", Contract)
    monkeypatch.setattr(read_moves, "queue", lambda c: None)
    monkeypatch.setattr(torch.cuda, "device", lambda device: contextlib.nullcontext())
    return read_moves.Moves(Path(), [c for sites in board.sites for c in sites], rows, SimpleNamespace(word=lambda c, library: torch.zeros(2, dtype=torch.int32)))


def halves(plain: Board | None, ours: Board, moves: read_moves.Moves, rows: int, worst: Off, chunk: str = "") -> Off:
    """One half of a layer after another through the plain launches and through the chain, both with the same parts."""
    for i, my in enumerate(ours.sites):
        for name, launch, kernel in (("experts", reading.move_experts, moves.settle_experts), ("next", reading.move_next, moves.settle_next)):
            parts = (torch.randn(4, 4, rows // 4, H) / 2).half()  # of each owner: what the four cards have made for its rows
            for board in filter(None, (plain, ours)):
                for b, part in zip(board.chunks, parts):
                    b.part.copy_(part)
            for c in plain.sites[i] if plain else ():
                launch(c)
            for mine in my:
                kernel(mine)
            if plain:
                worst = off(plain, ours, f"{chunk}layer {my[0].layer}, before the {name}", worst)
    return worst


def furthest(monkeypatch, layers: range, head: bool, rows: int, chunks: tuple[int, ...]) -> Off:
    """Plays some chunks through the plain launches and through the chain."""
    torch.manual_seed(layers[0])
    dense = {layer: constants(layer) for layer in range(layers[0], layers[-1] + 2)}
    end = Begin(layers[-1] + 1, torch.randn(1, H) / 4, bf16(1, H), None) if head else None
    plain, ours = Board(layers, rows, dense, end), Board(layers, rows, dense, end)
    moves = chain(monkeypatch, ours, rows)
    pos, worst = 0, (0.0, "nowhere")
    for number, live in enumerate(chunks):
        state, done = torch.randn(rows, H), s.blocks_done(layers[0])
        blocks = normed(torch.randn(done, rows, H)).half()
        for board in (plain, ours):
            for r, b in enumerate(board.chunks):
                mine = reading.own_rows(rows, r)
                b.head[:4] = torch.tensor([number + 1, 1, pos, live])
                b.partial.copy_(state[mine]), b.blocks[:done].copy_(blocks[:, mine])
            for r in range(4):
                reading.begin(board.chunks, r, Begin.of(layers[0], dense[layers[0]]))
        for c in ours.sites[0]:
            moves.start(c)
        worst = halves(plain, ours, moves, rows, worst, f"chunk {number}, ")
        pos += live
    assert len(moves.lib.launched) == len(chunks) * 4 * 2 * len(layers)
    return worst


LINE = 1.5e-3  # one step of FP16 is up to 1e-3 of a number


@pytest.mark.parametrize("layers, head, rows", [
    (range(0, 3), False, 64), (range(0, 6), True, 64), (range(0, 5), True, 64), (range(4, 7), False, 256), (range(4, 6), False, 512), (range(15, 17), False, 64), (range(16, 17), False, 64),
    (range(17, 21), False, 64), (range(33, 37), False, 64), (range(44, 48), True, 64), (range(47, 48), True, 64)], ids=str)
def test_the_chain_gives_what_the_plain_launches_give(monkeypatch, layers, head, rows):
    """The second chunk is shorter than the rings."""
    far, where = furthest(monkeypatch, layers, head, rows, (rows - 10, 31, rows))
    print(f"{far:.1e} {where}")
    assert far <= LINE, where


def begun(monkeypatch, first: int, rows: int = 64) -> Off:
    """A stage whose first layer is `first`: its first launch from the tokens, or from what two layers on another board have left, then two of its own layers."""
    torch.manual_seed(first)
    dense = {layer: constants(layer) for layer in range(max(first - 2, 0), first + 3)}
    plain, ours = (Board(range(first, first + 2), rows, dense, None) for _ in range(2))
    head = torch.tensor([1, 1, 0, rows - 10])
    moves, done = chain(monkeypatch, ours, rows), s.blocks_done(first)
    for board in (plain, ours):
        for b in board.chunks:
            b.head[:4] = head
    if first == 0:
        token, tables = torch.randint(TOKENS, (rows,), dtype=torch.int32), tuple((torch.randn(TOKENS, H // 4) / 3).half() for _ in range(4))
        for r, b in enumerate(plain.chunks):
            b.token.copy_(token)
            reading.embed(b, r, list(tables))
        given = [read_moves.Tokens(token, tables)] * 4
    else:
        before = Board(range(first - 2, first), rows, dense, None)
        theirs = chain(monkeypatch, before, rows)
        theirs.leaving = tuple(torch.empty(rows // 4, H, dtype=F16) for _ in range(4))
        for r, b in enumerate(before.chunks):
            b.head[:4] = head
            b.partial.copy_(torch.randn(rows // 4, H)), b.blocks[: s.blocks_done(first - 2)].copy_(normed(torch.randn(s.blocks_done(first - 2), rows // 4, H)))
        for r in range(4):
            reading.begin(before.chunks, r, Begin.of(first - 2, dense[first - 2]))
        for c in before.sites[0]:
            theirs.start(c)
        halves(None, before, theirs, rows, (0.0, ""))
        for r, (b, there) in enumerate(zip(before.chunks, plain.chunks)):
            there.partial.copy_(b.partial), there.blocks[:done].copy_(b.blocks[:done])
            moves.ahead(r, rows).copy_(theirs.ahead(r, rows))
        given = [read_moves.Landed(theirs.leaving[r], b.blocks[:done].contiguous()) for r, b in enumerate(before.chunks)]
    for r in range(4):
        reading.begin(plain.chunks, r, Begin.of(first, dense[first]))
    for c, its in zip(ours.sites[0], given):
        moves.begin(c, its)
    return halves(plain, ours, moves, rows, off(plain, ours, "the beginning", (0.0, "nowhere")))


@pytest.mark.parametrize("first", [0, 17, 33])
def test_a_stage_begins_with_what_it_is_given(monkeypatch, first):
    """The partial sum crosses a border in FP16, everything else as it is."""
    far, where = begun(monkeypatch, first)
    print(f"{far:.1e} {where}")
    assert far <= LINE, where


def test_a_stage_that_is_given_no_products_is_found(monkeypatch):
    """What the board before has made for later launches stays there."""
    monkeypatch.setattr(read_moves.Moves, "ahead", lambda self, r, rows: torch.zeros(1))
    far, where = begun(monkeypatch, 33)
    print(f"{far:.1e} {where}")
    assert far > 10 * LINE


SPOILED = {
    "nothing left by the launches before the stage": lambda patch: patch.setattr(read_moves.Moves, "start", lambda self, c: None),
    "a later query that is another launch's": lambda patch: patch.setattr(read_moves.Moves, "_query", lambda self, r, launch, which: next(iter(self._asks[r].values())).query[0]),
    "the rings of the other half": lambda patch: (patch.setattr(read_moves, "AFTER_ATTENTION", 1), patch.setattr(read_moves, "AFTER_EXPERTS", 0)),
    "the neighbour's rows before the last ones": lambda patch: patch.setattr(read_moves, "BEFORE", 4),
    "the rings of the first conversation": lambda patch: patch.setattr(read_moves, "filled", lambda struct, fields: clib.filled(struct, fields | {"history_bytes": 0})),
    "a place too far in `ahead`": lambda patch: patch.setattr(read_moves, "padded", lambda places, n: [*(p % 5 for p in places), *[0] * (n - len(places))]),
}


@pytest.mark.parametrize("name", SPOILED)
def test_a_spoiled_chain_is_found(monkeypatch, name):
    SPOILED[name](monkeypatch)
    far, where = furthest(monkeypatch, range(3, 7), False, 64, (54, 31))
    print(f"{far:.1e} {where}")
    assert far > 10 * LINE
