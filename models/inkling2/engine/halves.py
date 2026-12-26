# SPDX-License-Identifier: Apache-2.0
"""Layers of writing in halves (decode/kernels/inkling2_stage): two launches a layer in the place of six, or a run of halves in one launch. For rounds of at most `FEW` rows and dense weights
of 11, 9 or 8 bits, each matrix of each layer in its own.

`WORK` says which of the older launches each kind of half does, `has` which halves there are, and `plan` lays a stage out: what no half does stays an older launch. The attention of a
global layer, which looks through the whole text, is one of those, so a list ends in front of it, with that layer's multiply with the wide matrix (`wide`), and the next one begins behind it, with
its multiply with the out matrix (`out`). `out` ends nothing, and neither does `first`, the attention of a stage's first layer, whose input is there already: these two stand only at the head of a launch.

One by one (`launches`) every half stands in the place of the first launch whose work it does, so that whoever looks at a round launch by launch finds everything where it was. In one launch
(`joined`) a card's halves follow each other without an end between them, and there the four cards wait for each other: each needs a device of its own.

A round of a chain that has ended by the host's word (`alive`, which the first launch of a stage may know too: round/edges.py) stops in front of the next half of a list, on all four cards alike.

The tables, buffers and matrices are those of the older kernels, which stay in their places. The halves' own: the router's rows in another order, 2.4 MB a layer and card, and a room a card.
"""
from __future__ import annotations

import dataclasses
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal, TypeVar

import torch

from models.inkling2 import shape as s
from models.inkling2.engine import kernels as older
from models.inkling2.engine.bits import DenseBits
from models.inkling2.engine.clib import Library
from models.inkling2.engine.kernels import Attend, Dense, Faults, Key, Settle, distance, queue
from models.inkling2.engine.steps import NAMES, Launches
from models.inkling2.engine.writing import AFTER_ATTENTION, AFTER_EXPERTS, Site

FEW, MOST = 4, 13  # rows of a round, halves of a launch (common.cuh: Few, MostHalves). A launch that finds more rows gives the round up
ROUTER, BITS, STRIP = 11, (8, 9, 11), 16  # bits of a weight of the router; those that the program knows of the two dense matrices; rows of a strip
TOLD = 64  # card 0's words on a round, one for every half of a stage (stage.h, InkEnds)
WORDS = s.EXPERTS // 32
ORDER = [(a % WORDS) * 32 + a // WORDS for a in range(s.EXPERTS)]  # stage.h: whose row of the router, and whose bias, stands at place a
Kind = Literal["experts", "attention", "first", "wide", "out"]
Half = tuple[Kind, int]  # and the layer whose experts or whose attention it does
Old = tuple[int, str]  # an older launch: its layer and its name (steps.NAMES)
WORK: dict[Kind, tuple[Old, ...]] = {  # the older launches whose work a half does, one behind the other; the layers counted from its own
    "experts": ((0, "settle_experts"), (0, "experts")),
    "attention": ((-1, "settle_next"), (0, "wide"), (0, "attend"), (0, "out")),
    "first": ((0, "wide"), (0, "attend"), (0, "out")),
    "wide": ((-1, "settle_next"), (0, "wide")),
    "out": ((0, "out"),),
}
KINDS = frozenset(WORK)
HEADS = frozenset[Kind]({"first", "out"})  # they stand only at the head of a launch
FAR = frozenset[Kind]({"wide", "out"})  # of a global layer's attention
T = TypeVar("T")


def split(shape: Any, matrix: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """A matrix from inkling2_dense_prepare: its codes, and at its end a factor in FP32 for each row. With fewer than ten bits a weight the factors of neighbours lie between them."""
    rows = sum(-(-n // STRIP) for n in shape.rows) * STRIP
    return matrix[: rows * shape.k * shape.bits // 8], matrix[matrix.numel() - 4 * rows :]


def reads(bits: DenseBits, layers: Iterable[int]) -> bool:
    """Does the program know the widths in which these layers have their dense weights?"""
    return all(bits.at(layer, which) in BITS for layer in layers for which in ("wide", "out"))


def work(half: Half) -> list[Old]:
    kind, layer = half
    return [(layer + behind, name) for behind, name in WORK[kind]]


def has(half: Half) -> bool:
    """The one place that says which halves there are: the experts of every layer, the attention of a local one, and of a global one what stands in front of it and behind it."""
    kind, layer = half
    return kind == "experts" or s.is_global(layer) == (kind in FAR)


def plan(layers: range, has: Callable[[Half], bool] = has) -> list[Old | list[Half]]:
    """A stage's layers in the order of their launches: the older ones that stay, and runs of halves, each one launch a card. A run ends where an older launch stays, and in front of an attention that
    would not fit in with the experts behind it."""
    todo, out = [(layer, name) for layer in layers for name in NAMES], list[Old | list[Half]]()
    every = set(todo)
    halves = {work(half)[0]: half for layer in layers for kind in WORK if has(half := (kind, layer)) and every.issuperset(work(half))}
    while todo:
        half = halves.get(todo[0])
        if half is None:
            out.append(todo.pop(0))
            continue
        if not out or not isinstance(out[-1], list) or half[0] in HEADS or len(out[-1]) + (2 if half[0] == "attention" else 1) > MOST:
            out.append([])
        out[-1].append(half)
        del todo[: len(work(half))]
    return out


class HalfLayers:
    def __init__(self, folder: Path, sites: Sequence[Site], old: Launches, placed: Mapping[Key, torch.Tensor | int], faults: Faults, has: Callable[[Half], bool] = has) -> None:
        """old: the other kernels, ready for these sites, all layers of a stage. placed: where each layer's experts lie on a card, in the kernels' order."""
        self.lib, self.old, self.placed, self.faults = Library(folder, "inkling2_stage", "stage.h"), old, placed, faults
        self.settle, self.dense, self.attend = _owner(old.settle_next, Settle), _owner(old.wide, Dense), _owner(old.attend, Attend)
        if not reads(self.dense.bits, {c.layer for c in sites}):
            raise ValueError(f"a half reads dense weights of {', '.join(map(str, BITS))} bits, not of {self.dense.bits}")
        self.sites = {(c.layer, c.card.r): c for c in sites}
        self.plan = plan(range(min(c.layer for c in sites), max(c.layer for c in sites) + 1), has)
        self.lists = [some for some in self.plan if isinstance(some, list)]
        self._begin = {work(half)[0]: half for run in self.lists for half in run}
        self._done = {old for half in self._begin.values() for old in work(half)}
        self._router: dict[Key, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}  # codes, factors, bias
        self._room: dict[int, torch.Tensor] = {}
        self._cards = {c.card.r: c for c in sites}
        self._first = {run[0]: sum(map(len, self.lists[:i])) for i, run in enumerate(self.lists)}  # how many halves stand in the lists before the one that begins with this half
        self._told = {r: torch.empty(TOLD, dtype=torch.int32, device=c.card.device) for r, c in self._cards.items()}
        self.alive: torch.Tensor | None = None  # the host's words on which chain lives in each slot (round/edges.py, `living`): given before the lists are launched. None: every round goes through them
        for c in sites:
            self._prepare(c)
        for r, c in self._cards.items():
            self._room[r] = torch.empty(self.lib.bytes("inkling2_stage_room_bytes"), dtype=torch.uint8, device=c.card.device)
        self.forget()

    def _prepare(self, c: Site) -> None:
        kv = c.slots.kv
        if not s.is_global(c.layer) and (kv.shape[3], kv.dtype) != (s.RING, torch.float16):
            raise ValueError(f"layer {c.layer}: a half looks at {s.RING} places of keys in FP16, not at {kv.shape[3]} in {kv.dtype}")
        order = torch.tensor(ORDER, device=c.card.device)
        ordered = c.dense.router.view(s.EXPERTS, s.HIDDEN)[order].contiguous()
        shape, matrix = self.dense.packed(c, ordered, ROUTER, [s.EXPERTS, 0, 0])
        torch.cuda.synchronize(c.card.device)  # a struct keeps an address only: `ordered` must live until it is packed (memcheck, 2026-12-26T05:56Z)
        codes, factors = split(shape, matrix)
        if codes.numel() + factors.numel() != matrix.numel():
            raise RuntimeError("the router's strips do not lie as stage.h says")
        self._router[c.layer, c.card.r] = codes, factors, c.dense.router_bias[order].contiguous()

    def forget(self) -> None:
        """The rooms as before the first round. A launch that has given up leaves words there that the next one would take for its own."""
        for r, c in self._cards.items():
            self.lib.call("inkling2_stage_start", queue(c), self._room[r])
            self._told[r].fill_(-1)

    def launches(self, copies: bool = False) -> Launches:
        """Every half a launch of its own, in the place of the first one whose work it does; the others' places stay empty. copies: it also leaves its inputs and what the attention makes on the way in
        the round's buffers, for a probe: no launch reads them there."""

        def place(name: str) -> Callable[[Site], None]:
            older = getattr(self.old, name)

            def launch(c: Site) -> None:
                if (half := self._begin.get((c.layer, name))) is not None:
                    self.half(half, c.card.r, copies)
                elif (c.layer, name) not in self._done:
                    older(c)

            return launch

        return dataclasses.replace(self.old, **{name: place(name) for name in NAMES})

    def joined(self, run: Sequence[Half], card: int) -> None:
        """One launch: a card's halves, one behind the other."""
        here = queue(self._cards[card])
        self.lib.call("inkling2_stage_open", here)
        for half in run:
            self.half(half, card)
        if self.alive is not None:
            told = [self._told[r] if r == card or not card else None for r in sorted(self._told, key=lambda r: r != card)]  # its own first; card 0 writes the others', too
            self.lib.call("inkling2_stage_ends", here, self.lib.struct("InkEnds", alive=None if card else self.alive, told=told, first=self._first[run[0]]))
        self.lib.call("inkling2_stage_close", here)

    def half(self, half: Half, card: int, copies: bool = False) -> None:
        kind, layer = half
        c = self.sites[layer, card]
        if kind == "experts":
            self.experts_half(c, copies)
        elif kind == "out":
            self.out_half(c)
        elif kind == "wide":
            self.wide_half(c, self.sites[layer - 1, card], copies)
        else:
            self.attention_half(c, self.sites[layer - 1, card] if kind == "attention" else None, copies)

    def experts_half(self, c: Site, copies: bool = False) -> None:
        d, r, layer = c.dense, c.card.r, c.layer
        codes, factors, bias = self._router[layer, r]
        settle = self._settle(c, AFTER_ATTENTION, "experts", copies, set=int(layer % s.BLOCK_LAYERS == 0), done=s.blocks_done(layer + 1), keep=0, tap=None, next_asks=c.next.query.shape[0],
                              next_table=self.settle._table[layer, r, "next"], next_history=None if (layer, "settle_next") in self._done else c.slots.sum_history[0, AFTER_EXPERTS])
        self.lib.call("inkling2_experts_half", queue(c), self.lib.struct(
            "InkExpertsHalf", settle=settle, router=codes, router_scale=factors, bias=bias, up_gs=d.up_gs, down_gs=d.down_gs, experts=self.placed[layer, r], route=c.round.table.words))

    def attention_half(self, c: Site, before: Site | None, copies: bool = False) -> None:
        """The attention of layer c.layer, and in front of it the end of the layer before; before: None at a stage's beginning, where the input lies in the round's buffer."""
        b, layer, r = c.round, c.layer, c.card.r
        matrices, kv, history = self.dense.matrices(c), c.slots.kv, c.slots.kv_history
        (wide, wide_scale), (out, out_scale) = (split(*matrices[name]) for name in ("wide", "out"))
        self.lib.call("inkling2_attention_half", queue(c), self.lib.struct(
            "InkAttentionHalf", settle=self._to(c, before, copies) if before else self._no_settle(c), wide=wide, wide_scale=wide_scale, output=out, output_scale=out_scale, wide_bits=matrices["wide"][0].bits, output_bits=matrices["out"][0].bits,
            near_table=self.attend._table[layer, r], kv=kv[0], kv_history=history[0], kv_step=distance(kv), kv_history_step=distance(history), wide_copy=b.wide if copies else None,
            gated_copy=b.gated if copies else None, input=None if before else b.x[0], made=None, laid=None))

    def out_half(self, c: Site) -> None:
        """The end of a global layer's attention: what the launch of its own has left in the round's buffer, times the out matrix."""
        shape, matrix = self.dense.matrices(c)["out"]
        out, scale = split(shape, matrix)
        nothing = dict.fromkeys(("wide", "wide_scale", "near_table", "kv", "kv_history", "wide_copy", "gated_copy", "input", "laid"))
        self.lib.call("inkling2_attention_half", queue(c), self.lib.struct(
            "InkAttentionHalf", **nothing, settle=self._no_settle(c), output=out, output_scale=scale, wide_bits=0, output_bits=shape.bits, kv_step=0, kv_history_step=0, made=c.round.gated))

    def wide_half(self, c: Site, before: Site, copies: bool = False) -> None:
        """The end of the layer before, with the three inputs of a global layer's attention, and their products with the wide matrix, where the launch of that attention looks for them."""
        shape, matrix = self.dense.matrices(c)["wide"]
        wide, scale = split(shape, matrix)
        nothing = dict.fromkeys(("output", "output_scale", "near_table", "kv", "kv_history", "wide_copy", "gated_copy", "input", "made"))
        self.lib.call("inkling2_attention_half", queue(c), self.lib.struct(
            "InkAttentionHalf", **nothing, settle=self._to(c, before, copies), wide=wide, wide_scale=scale, wide_bits=shape.bits, output_bits=0, kv_step=0, kv_history_step=0, laid=c.round.wide))

    def _to(self, c: Site, before: Site, copies: bool) -> Any:
        """struct InkHalf: the end of the layer before c's, with what its attention begins with."""
        layer = c.layer
        return self._settle(before, AFTER_EXPERTS, "next", copies, set=0, done=s.blocks_done(layer), keep=int(layer % s.BLOCK_LAYERS == 0), next_asks=1, next_history=None,
                            tap=c.round.feature[s.FEATURE_LAYERS.index(layer)] if layer in s.FEATURE_LAYERS else None, next_table=self.settle._table[layer, c.card.r, "experts"])

    def _settle(self, c: Site, epoch: int, which: str, copies: bool, **fields: Any) -> Any:
        """struct InkHalf. The end of an attention reads set 0 of the scores and writes set 1, the end of the experts the other way, as the older settles do (kernels.Settle)."""
        b, own, r, ring = c.round, self.settle._card[c.card.r], c.card.r, c.slots.sum_history
        return self.lib.struct(
            "InkHalf", round=b.head, mail=self.mail(c, epoch), part=b.part, card=r, table=self.settle._table[c.layer, r, which], before=own["before"][epoch], history=ring[0, epoch],
            slot_bytes=distance(ring), partial=b.partial, blocks=b.blocks, scores=own["scores"][epoch], x=b.x[0] if copies else None, next_scores=own["scores"][1 - epoch], pad=0,
            next_before=own["before"][1 - epoch], out=self.out(c, 1 - epoch), room=self._room[r], status=self.faults.word(c, "stage"), limit=self.faults.patience, **fields)

    def _no_settle(self, c: Site) -> Any:
        """struct InkHalf for an attention's half that ends nothing: only where it is and whom it tells."""
        nothing = dict.fromkeys(("mail", "table", "before", "history", "partial", "blocks", "tap", "scores", "x", "next_table", "next_scores", "next_history", "next_before"))
        numbers = dict.fromkeys(("slot_bytes", "set", "done", "keep", "next_asks", "pad"), 0)
        return self.lib.struct("InkHalf", **nothing, **numbers, round=c.round.head, part=c.round.part, card=c.card.r, out=self.out(c, AFTER_ATTENTION), room=self._room[c.card.r],
                               status=self.faults.word(c, "stage"), limit=self.faults.patience)

    def mail(self, c: Site, epoch: int) -> torch.Tensor:
        """[4 cards][8 rows][4608]: where the parts lie that a half reads."""
        return c.round.mail[epoch]

    def out(self, c: Site, epoch: int) -> list[torch.Tensor]:
        """This card's place [8 rows][4608] in each of the three others' mail."""
        return [box[epoch, c.card.r] for i, box in enumerate(c.mails) if i != c.card.r]


def _owner(launch: Callable[..., None], kind: type[T]) -> T:
    """The object of whose class a launch is a method."""
    owner = getattr(launch, "__self__", None)
    if not isinstance(owner, kind):
        raise TypeError(f"{launch} is no launch of {kind.__name__}")
    return owner
