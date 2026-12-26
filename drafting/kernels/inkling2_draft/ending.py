# SPDX-License-Identifier: Apache-2.0
"""The end of stage C on the four cards of its board: the head, the verdict, the drafter. What it keeps on each card, and all its launches in their order.

    end = Ending(libs, pack, devices, seats, pinned, embed)
    for name, launch in end.launches(card, before): launch()        # behind the last layer's settle, in the card's queue; may be recorded as it stands

`libs`: a folder with libinkling2_draft.so, libinkling2_dense.so, libinkling2_rank.so and their headers, as engine/clib.py reads it. The same list of launches serves a round of writing and the
last chunk of a prompt: they differ in `Before`. Every launch looks at the round first, so a dead round costs only the launches.

`pack` says how the head is asked. Where it holds the head's small copy, rank.r0 to rank.r3 (../inkling2_rank), both the verdict and the drafter get the scores in two steps; else the whole
head is multiplied. The launches have the same names and the same order.
"""
from __future__ import annotations

import ctypes as c
import math
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open
from torch import Tensor

from drafting.kernels.inkling2_draft import few
from drafting.kernels.inkling2_draft.kept import kept_rows
from drafting.kernels.inkling2_rank.rank import ALL, GUESSES, MARGINS, VERDICT, Quarter
from models.inkling2 import shape as s
from models.inkling2.engine import kv8
from models.inkling2.engine.clib import Library
from models.inkling2.engine.slots import in_eight, places

LAYERS, SEES_ALL, MIXES = 5, 2, 6
SIGHT = 1 << 20  # places before a block that layer 2 sees: the whole text, as the maker's
THETA = 1_000_000.0
VERDICTS, FIRSTS = 64, 8  # places of the two rings (inkling2_abi.h: StepRing, ChunkRing)
FP32 = 1  # enum InkDenseTo
Launch = tuple[str, Callable[[], None]]


def lowered(q_norm: Tensor, k_norm: Tensor, context_k_norm: Tensor) -> float:
    """What layer 2 takes off every score, an exponent of two, so that no sum of weights leaves FP32, whatever the text is. A normed row of 128 numbers is sqrt(128) long, and its weights stretch it by the
    largest of them at most: no score is above 128 |q_norm| |k_norm| log2(e) / sqrt(128), 161 with these weights (MEASURED on a public text: 52). 2^20 keys of that size and values of 2^7 stay under 2^127."""
    q, k = (max(float(x.abs().max()) for x in some) for some in ((q_norm,), (k_norm, context_k_norm)))
    return float(max(0, math.ceil(math.sqrt(s.HEAD) * q * k * math.log2(math.e) + 20 + 7 - 127)))


def two_steps(pack: Path) -> bool:
    """Is the head asked in two steps with this pack?"""
    return (pack / "rank.r0").is_file()


@dataclass(frozen=True)
class Seats:
    """What one card keeps of every conversation for the end of stage C; the first dimension of each is the slot."""

    now: Tensor  # struct InkNow, bytes [slots][80]
    store: Tensor  # FP16 [slots][6 mixes][8 rows][4608]: rows that stood and wait
    kv: tuple[Tensor, ...]  # drafter layers 0 to 4: rings, FP16 [slots][K, V][2 key heads][1088][128]; layer 2, the whole text, in 8 bits: bytes [slots][K, V][2 key heads][places / 8][1152] (engine/kv8.py)

    @classmethod
    def new(cls, slots: int, longest: int, device: torch.device) -> Seats:
        half = {"dtype": torch.float16, "device": device}
        text = torch.zeros(slots, 2, s.KEY_HEADS_CARD, -(-longest // kv8.PLACES), kv8.SLAB, dtype=torch.uint8, device=device)
        kv = tuple(text if i == SEES_ALL else torch.zeros(slots, 2, s.KEY_HEADS_CARD, s.RING, s.HEAD, **half) for i in range(LAYERS))
        return cls(torch.zeros(slots, 80, dtype=torch.uint8, device=device), torch.zeros(slots, MIXES, s.ROWS, s.HIDDEN, **half), kv)


@dataclass(frozen=True)
class Pinned:
    """What card 0 tells the host, as bytes in pinned memory: struct ink::Verdict [64] by step and [8] by a chunk's number, struct ink::Block [slots]; and what the host tells it: struct ink::Wish [slots]."""

    verdict: Tensor
    first: Tensor
    block: Tensor
    wish: Tensor

    @classmethod
    def new(cls, slots: int) -> Pinned:
        return cls(*(torch.zeros(n, dtype=torch.uint8).pin_memory() for n in (VERDICTS * 64, FIRSTS * 64, slots * 80, slots * 8)))


@dataclass(frozen=True)
class Before:
    """What stands on a card before the head: after the last layer of a round, or of the last chunk of a prompt."""

    head: Tensor  # struct ink::Round, card memory
    x: Tensor  # FP16 [8][4608]: the final rows; of a chunk its last row, in row 0
    feature: Tensor | None  # FP16 [8 features][8][4608], the last one x itself; None: a chunk
    how: Tensor | None  # struct ink::Ways of the chunk; None: a round


@dataclass(frozen=True)
class Matrix:
    shape: Any  # struct InkDenseShape
    data: Tensor


@dataclass(frozen=True)
class Layer:
    product: dict[str, Any]  # struct InkDraftProduct of each of few.PRODUCTS
    attn_norm: Tensor  # these three carry the sizes of the channels behind them (few.py)
    mlp_norm: Tensor
    context_norm: Tensor
    q_norm: Tensor
    k_norm: Tensor
    context_k_norm: Tensor


class Part:
    """One card's weights and rooms."""

    def __init__(self, r: int, device: torch.device, pack: Path, draft: Library, dense: Library, rank: Library | None, bits: int, head_bits: int) -> None:
        """rank: for the head in two steps."""
        self.r, self.device, self.draft, self.dense = r, device, draft, dense
        with safe_open(pack / f"draft.r{r}", "pt") as f, safe_open(pack / f"head.r{r}", "pt") as h:

            def get(name: str) -> Tensor:
                return f.get_tensor(name).to(device).contiguous()

            def layer(i: int) -> Layer:
                products, norms = few.layer(get, i)
                return Layer({n: draft.struct("InkDraftProduct", **few.laid(n, m)) for n, m in products.items()}, **norms, **{n: get(f"D{i}.{n}") for n in ("q_norm", "k_norm", "context_k_norm")})

            self.layers = [layer(i) for i in range(LAYERS)]
            far = self.layers[SEES_ALL]
            self.down = lowered(far.q_norm, far.k_norm, far.context_k_norm)  # here, because it reads the card, and nothing may do that while launches are recorded
            self.head = Quarter(rank, r, pack, pack, device) if rank else self._matrix(h.get_tensor("head").to(device).contiguous(), head_bits, s.HEAD_ROWS)
            self.rnn_given = self._matrix(torch.cat(get("rnn_given").split(s.HIDDEN, 1)), bits, 768, 768)
            self.fold_bias, self.w1, self.rnn_step, self.rnn_bias = (get(n) for n in ("fold_bias", "w1", "rnn_step", "rnn_bias"))
            self.fold, self.fold_scale = kept_rows(get("fold"))
            self.norm, self.mask, self.markov_norm, self.shares = (get(n) for n in ("norm", "mask_embed", "markov_norm", "shares"))
        half = {"dtype": torch.float16, "device": device}
        self.orders = self._room(c.sizeof(draft.structs["InkDraft"]))
        self.box, self.verdict_room, self.layers_room, self.steps_room = (self._room(draft.bytes(f"inkling2_{n}_bytes")) for n in ("box", "verdict_room", "draft_layers_room", "draft_steps_room"))
        self.ranked = self._room(rank.bytes("inkling2_rank_room_bytes")) if rank else None
        self.logits = torch.zeros(s.ROWS, s.HEAD_OUT, device=device)
        self.x, self.rnn = torch.zeros(s.ROWS, s.HIDDEN, **half), torch.zeros(s.ROWS, s.HIDDEN, **half)
        self.given = torch.zeros(s.ROWS, draft.numbers["InkDraftGiven"], device=device)
        self.rate = 1.0 / THETA ** (torch.arange(0, s.HEAD, 2, dtype=torch.float32, device=device) / s.HEAD)
        self.one = torch.tensor([0, 0, 0, 1, *[0] * 12], dtype=torch.int32, device=device)  # struct ink::Round with one live row: a chunk's own head counts up to 4,096, a multiply has room for eight

    def _room(self, size: int) -> Tensor:
        raw = torch.zeros(size + 256, dtype=torch.uint8, device=self.device)
        at = -raw.data_ptr() % 256
        return raw[at : at + size]

    def _matrix(self, plain: Tensor, bits: int, *rows: int) -> Matrix:
        shape = self.dense.struct("InkDenseShape", k=plain.shape[1], bits=bits, rows=[*rows, 0, 0][:3])
        data, inexact = torch.empty(self.dense.bytes("inkling2_dense_bytes", shape), dtype=torch.uint8, device=self.device), torch.zeros(1, dtype=torch.int32, device=self.device)
        queue = torch.cuda.current_stream(self.device)
        self.dense.call("inkling2_dense_prepare", queue, self.dense.struct("InkDensePrepare", shape=shape, bf16=0, src=plain, matrix=data, inexact=inexact))
        queue.synchronize()  # `plain` goes away
        return Matrix(shape, data)


class Ending:
    def __init__(self, libs: Path, pack: Path, devices: tuple[torch.device, ...], seats: tuple[Seats, ...], pinned: Pinned, embed: tuple[Tensor, ...], status: tuple[Tensor, ...], limit: int,
                 bits: int = 11, head_bits: int = 11) -> None:
        """embed: the embedding's four quarters by columns, FP16 [201024][1152], where every card can read them. status: a word a card. limit: ticks a wait may last."""
        self.draft, self.dense = Library(libs, "inkling2_draft", "inkling2_draft.h"), Library(libs, "inkling2_dense", "inkling2_dense.h")
        self.rank = Library(libs, "inkling2_rank", "inkling2_rank.h") if two_steps(pack) else None
        self.seats, self.pinned, self.embed, self.status, self.limit = seats, pinned, embed, status, limit
        if self.draft.number("inkling2_draft_kv_bits") != 8 or not all(in_eight(seat.kv[SEES_ALL]) for seat in seats):
            raise ValueError("the drafter's layer 2: keys and values lie in 8 bits, and so its library must read them")
        self.cards = [Part(r, device, pack, self.draft, self.dense, self.rank, bits, head_bits) for r, device in enumerate(devices)]
        self.played = int(len(set(devices)) < len(devices))  # one device plays several cards

    def forget(self) -> None:
        """The drafter's layers as before their first launch. The last bit of a word there says to which use of its place it belongs (layers.cu), so the same rounds leave the same bits only from the same count."""
        for p in self.cards:
            p.layers_room.zero_()

    def _multiply(self, r: int, m: Matrix, round_: int, xs: list[Tensor], y: Tensor, column: list[int]) -> None:
        self.dense.call("inkling2_dense", torch.cuda.current_stream(self.cards[r].device), self.dense.struct(
            "InkDense", shape=m.shape, to=FP32, matrix=m.data, round=round_, x=[*xs, None, None][:3], y=y, ld=y.shape[1], column=[*column, 0, 0][:3], card=r, passing=0, box=[None] * 4))

    def _rank(self, r: int, what: int, round_: int, how: Tensor | None, x: Tensor, scores: Tensor) -> None:
        """The head in two steps. After a verdict without filters `ranked` holds each row's best token of this card, and `scores` is as it was."""
        p, now = self.cards[r], self.seats[r].now
        self.rank.call("inkling2_rank", torch.cuda.current_stream(p.device), self.rank.struct(
            "InkRank", round=round_, how=how, now=now, slots=len(now), card=r, ld=scores.shape[1], x=x, scores=scores, margin=MARGINS[what], pad=0, room=p.ranked, **p.head.fields(what)))

    def scores(self, r: int, b: Before) -> Tensor:
        """For a test, behind a round's launches: the score of every token of card r for its rows, FP32 [8][50272]."""
        p = self.cards[r]
        if self.rank:
            self._rank(r, ALL, b.head.data_ptr(), None, b.x, p.logits)
        return p.logits

    def _call(self, r: int, function: str, struct: str, **fields: Any) -> None:
        self.draft.call(function, torch.cuda.current_stream(self.cards[r].device), self.draft.struct(struct, **fields))

    def launches(self, r: int, b: Before) -> list[Launch]:
        """Of card r. All four cards make each of them."""
        p, seat = self.cards[r], self.seats[r]
        block = p.orders.data_ptr() + self.draft.structs["InkDraft"].block.offset
        boxes, store_bytes = [q.box for q in self.cards], seat.store.stride(0) * 2
        told, word = r == 0, {"status": self.status[r], "limit": self.limit}
        answers, ring = (self.pinned.first, FIRSTS) if b.how is not None else (self.pinned.verdict, VERDICTS)
        norms = [*(x.context_norm for x in p.layers), p.markov_norm]

        def head() -> None:
            if self.rank:
                self._rank(r, VERDICT, b.head.data_ptr(), b.how, b.x, p.logits)
            else:
                self._multiply(r, p.head, (b.head if b.how is None else p.one).data_ptr(), [b.x], p.logits, [0])

        def draft_head() -> None:
            if self.rank:
                self._rank(r, GUESSES, block, None, p.x, p.given)
            else:
                self._multiply(r, p.head, block, [p.x], p.given, [0])

        def verdict() -> None:
            self._call(r, "inkling2_verdict", "InkVerdict", round=b.head, how=b.how, now=seat.now, slots=len(seat.now), card=r, logits=p.logits, feature=b.feature, shares=p.shares, norm=norms,
                       store=seat.store, store_bytes=store_bytes, draft=p.orders, answers=answers if told else None, ring=ring, pad=0, box=boxes, room=p.verdict_room, ranked=p.ranked,
                       wish=self.pinned.wish if told and b.how is None else None, **word)

        def layer(i: int) -> Any:
            w, kv, far = p.layers[i], seat.kv[i], i == SEES_ALL
            return self.draft.struct("InkDraftLayer", product=[w.product[n] for n in ("wide", "out", "gate_up", "down")], context=w.product["context"], mlp_norm=w.mlp_norm,
                                     next_norm=p.layers[i + 1].attn_norm if i + 1 < LAYERS else p.norm, q_norm=w.q_norm, k_norm=w.k_norm, context_norm=w.context_k_norm, kv=kv[0],
                                     slot_bytes=kv.stride(0) * kv.element_size(), places=places(kv), sight=SIGHT if far else s.REACH, down=p.down if far else 0.0, pad=0)

        def layers() -> None:
            self._call(r, "inkling2_draft_layers", "InkDraftLayers", draft=p.orders, embed=list(self.embed), mask=p.mask, first_norm=p.layers[0].attn_norm, rate=p.rate, store=seat.store,
                       store_bytes=store_bytes, layer=[layer(i) for i in range(LAYERS)], x=p.x, rnn=p.rnn, room=[q.layers_room for q in self.cards], card=r, played=self.played, **word)

        def steps() -> None:
            self._call(r, "inkling2_draft_steps", "InkDraftSteps", draft=p.orders, now=seat.now, given=p.given, bias=p.rnn_bias, step=p.rnn_step, w1=p.w1, fold=p.fold, fold_scale=p.fold_scale,
                       fold_bias=p.fold_bias, blocks=self.pinned.block if told else None, card=r, played=self.played, box=boxes, room=p.steps_room, **word)

        return [
            ("head", head),
            ("verdict", verdict),
            ("D layers", layers),
            ("D head", draft_head),
            ("D given", lambda: self._multiply(r, p.rnn_given, block, [p.x, p.rnn], p.given, [s.HEAD_OUT, s.HEAD_OUT + 768])),
            ("D steps", steps),
        ]
