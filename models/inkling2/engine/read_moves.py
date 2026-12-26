# SPDX-License-Identifier: Apache-2.0
"""prefill/kernels/inkling2_read_move in the places of a chunk's settles: from one half of a layer to the next in one launch a card.

The launches of a card are a chain. Each of them finds in `ahead` how much every completed block weighs for its own queries, which one of the two launches before it has
written there, and leaves the same for later ones; schedule.py says who makes what. So all of a stage's settles are exchanged together. The beginning of a stage's first
layer is `begin`, from the tokens or from what the board before has sent, its `ahead` among it. Where the engine makes that beginning itself, in plain torch, `start`
leaves in `ahead` what the launches before the stage's second one would have left.

A cut-down copy of the model has its head behind a layer where the schedule has another launch. The kernel then makes products for later queries that nobody asks for,
because it has no form without them for fewer than eight completed blocks.
"""
from __future__ import annotations

import ctypes
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import torch

from models.inkling2 import shape as s
from models.inkling2.engine.clib import Library, filled
from models.inkling2.engine.kernels import Faults, queue
from models.inkling2.engine.reading import BEFORE, Site
from models.inkling2.engine.weights import Begin
from models.inkling2.engine.writing import AFTER_ATTENTION, AFTER_EXPERTS
from prefill.kernels.inkling2_read_move.schedule import Launch, launches

PATIENCE = 8_000_000_000  # clock ticks a launch waits for the other cards, 5 s: a plain launch before it may take a second


@dataclass(frozen=True)
class Asks:
    """What a launch mixes for: its queries and the norms behind them. FP32 [n, 4608]."""

    query: torch.Tensor
    norm: torch.Tensor


@dataclass(frozen=True)
class Landed:
    """What the board before has sent of a chunk's rows, in this card's memory. FP16. `ahead` stands in its place already."""

    partial: torch.Tensor  # [OWN][4608]
    blocks: torch.Tensor  # [completed][OWN][4608]


@dataclass(frozen=True)
class Tokens:
    token: torch.Tensor  # int32 [N]
    table: tuple[torch.Tensor, ...]  # FP16 [201024][1152]: the four quarters of the normalized embedding by columns, where this card reads them


class Moves:
    leaving: tuple[torch.Tensor, ...] | None = None  # of each card, FP16 [largest chunk / 4][4608]: takes the partial sum that a stage's last launch leaves for the next board

    def __init__(self, folder: Path, sites: Sequence[Site], largest: int, faults: Faults) -> None:
        """sites: every layer of the stage on each of its cards, in the order of the layers. largest: the largest chunk."""
        self.lib, self.faults, self.schedule = Library(folder, "inkling2_read_move", "read_move.h"), faults, launches()
        self.maker = {later: launch.number for launch in self.schedule for later in launch.later}
        self.places, self.row = self.lib.numbers["INKLING2_AHEAD_PLACES"], self.lib.numbers["INKLING2_AHEAD_ROW"]
        self._slots = {(c.layer, c.card.r): c.slots for c in sites}
        self._asks: dict[int, dict[int, Asks]] = {}  # of a card: by the launch's number
        self._weights: dict[tuple[int, int], torch.Tensor] = {}  # launch, card
        self._room: dict[int, dict[str, torch.Tensor]] = {}  # of a card: one launch after another uses the same
        for r in sorted({c.card.r for c in sites}):
            self._prepare(r, [c for c in sites if c.card.r == r], largest)

    def rings(self, r: int) -> list[torch.Tensor]:
        """What the convolutions of all the stage's layers remember on card r, [conversations, ...]."""
        return [ring for (_, card), slots in self._slots.items() if card == r for ring in (slots.kv_history, slots.sum_history)]

    def _prepare(self, r: int, layers: list[Site], largest: int) -> None:
        device, end, asks = layers[0].card.device, layers[-1].next or layers[-1].weights.begin(layers[-1].layer + 1, r), {}
        for c in layers:
            asks[2 * c.layer], asks[2 * c.layer + 1] = Asks(c.dense.attn_query, c.dense.attn_norm), Asks(c.dense.mlp_query[None], c.dense.mlp_norm[None])
        behind = 2 * (layers[-1].layer + 1)
        asks[behind] = Asks(end.query, end.norm)
        if end.middle:
            asks[behind + 1] = Asks(end.middle.query[None], end.middle.norm[None])
        self._asks[r] = asks
        with torch.cuda.device(device):
            if code := self.lib.so.inkling2_read_move_load():  # every form into the card's memory: one that is loaded at its first launch may wait for a card that waits for it
                raise RuntimeError(f"inkling2_read_move_load: CUDA error {code}")
        self._room[r] = {
            "ahead": torch.empty(self.lib.bytes("inkling2_read_move_ahead_bytes", largest), dtype=torch.uint8, device=device),
            "flags": torch.zeros(self.lib.bytes("inkling2_read_move_flags_bytes"), dtype=torch.uint8, device=device),
            "hold": torch.empty(BEFORE, s.HIDDEN, dtype=torch.float16, device=device),
        }
        self._constants(layers[0], self._form(self.schedule[2 * layers[0].layer], None, False), None)
        for c in layers:
            for number, taps in ((2 * c.layer + 1, c.dense.attn_taps), (2 * c.layer + 2, c.dense.mlp_taps)):
                self._constants(c, self._form(self.schedule[number], c.next if number % 2 == 0 else None, number == behind), taps)

    def _form(self, launch: Launch, next_: Begin | None, last: bool) -> Launch:
        """The launch as this stage makes it: at a border only its sum, before the head one query."""
        plain = {"queries": 0, "done": 0, "place": (), "later": (), "later_place": ()} if last and next_ is None else {}
        if last and next_ is not None and next_.head:
            done = s.blocks_done(next_.layer)
            spare = () if done == s.LAYERS // s.BLOCK_LAYERS else (((launch.number, 0),), ((launch.place[0] + 1) % self.places,))
            plain = {"queries": 1, "done": done, "place": launch.place[:1], "later": spare[0] if spare else (), "later_place": spare[1] if spare else ()}
        return Launch(**(vars(launch) | plain | ({"completes": False, "feature": None} if plain else {})))

    def _query(self, r: int, launch: int, which: int) -> torch.Tensor:
        """A later launch's query. Behind the head of a cut-down copy there is none: any will do."""
        asks = self._asks[r].get(launch)
        return asks.query[which] if asks and which < len(asks.query) else next(reversed(self._asks[r].values())).query[0]

    def _constants(self, c: Site, launch: Launch, taps: torch.Tensor | None) -> None:
        r, n, later = c.card.r, launch.queries, [self._query(c.card.r, *one) for one in launch.later]
        asks = self._asks[r][launch.number]
        out = torch.empty(self.lib.bytes("inkling2_read_move_weights_bytes", n, len(later)), dtype=torch.uint8, device=c.card.device)
        addresses = (ctypes.c_void_p * 2)(*(q.data_ptr() for q in later))
        self.lib.call("inkling2_read_move_prepare", queue(c), taps, asks.query if n and launch.done else None, asks.norm if n else None, n, addresses, len(later), out)
        self._weights[launch.number, r] = out

    def forget(self) -> None:
        """As before the first chunk: a flag of the other cards counts as raised for every smaller number too."""
        for room in self._room.values():
            room["flags"].zero_()

    # The launches

    def ahead(self, r: int, rows: int) -> torch.Tensor:
        """The bytes of card r's products for later launches, of a chunk of `rows`: they go to the next board too."""
        return self._room[r]["ahead"][: self.places * (rows // s.CARDS) * self.row]

    def begin(self, c: Site, given: Landed | Tokens) -> None:
        """The launch before the stage's first attention."""
        launch, tokens = self.schedule[2 * c.layer], isinstance(given, Tokens)
        self._launch(c, launch, None, **{"from": self.lib.numbers["INKLING2_FROM_TOKENS" if tokens else "INKLING2_FROM_LANDING"], "part": [None] * s.CARDS, "edge": [None] * s.CARDS,
                                         "landed_partial": None if tokens else given.partial, "landed_blocks": given.blocks if not tokens and launch.done else None,
                                         "token": given.token if tokens else None, "table": list(given.table) if tokens else [None] * s.CARDS})

    def start(self, c: Site) -> None:
        """`ahead` as the launches up to the beginning of the stage's first layer leave it."""
        b, r, first = c.chunk, c.card.r, 2 * c.layer
        own = b.rows // s.CARDS
        ahead = self._room[r]["ahead"][: self.places * own * self.row].view(torch.float32).view(self.places, own, -1)
        for launch in self.schedule[first + 1 : first + 3]:
            for which, place in enumerate(launch.place):
                asks = self._asks[r].get(launch.number)
                if self.maker[launch.number, which] <= first and asks and which < len(asks.query):
                    e = torch.einsum("jnh,h->nj", b.blocks[: launch.done].float(), asks.query[which]) / math.sqrt(s.HIDDEN)
                    ahead[place, :, 0], ahead[place, :, 1 : 1 + launch.done] = torch.logsumexp(e, dim=-1), torch.softmax(e, dim=-1)

    def settle_experts(self, c: Site) -> None:
        self._launch(c, self.schedule[2 * c.layer + 1], AFTER_ATTENTION)

    def settle_next(self, c: Site) -> None:
        last = (c.layer + 1, c.card.r) not in self._slots
        self._launch(c, self._form(self.schedule[2 * c.layer + 2], c.next, last), AFTER_EXPERTS)

    def _launch(self, c: Site, launch: Launch, epoch: int | None, **others: object) -> None:
        """epoch: which convolution's history, None: the launch has none. others: fields that are not as in the middle of a stage."""
        b, r, room, own = c.chunk, c.card.r, self._room[c.card.r], c.chunk.rows // s.CARDS
        behind, none = launch.number == 2 * (c.layer + 1), [None] * s.CARDS
        end, border = behind and c.next is not None and c.next.head, behind and c.next is None
        feature = None if launch.feature is None else b.feature[launch.feature]
        devices = {x.head.device for x in c.chunks}
        if len(devices) not in (1, s.CARDS):
            raise ValueError(f"four cards that are {len(devices)}: a launch waits for the others, or for none where all four are one device")
        self.lib.call("inkling2_read_move", queue(c), filled(self.lib.structs["inkling2_read_move_args"], {**{
            "head": b.head, "rows": b.rows, "self": r, "number": launch.number, "from": self.lib.numbers["INKLING2_FROM_PARTS"], "set": int(launch.set), "done": launch.done,
            "queries": launch.queries, "next": len(launch.later), "place": padded(launch.place, 3), "next_place": padded(launch.later_place, 2), "everywhere": int(not end),
            "alone": int(len(devices) == 1), "grid": 0, "tap_first": 0, "tap": 0.0,
            "part": list(b.part), "edge": list(c.chunks[r - 1].part[:, own - BEFORE :]) if r else none, "weights": self._weights[launch.number, r],
            "partial": b.partial, "blocks": b.blocks, "block": b.blocks[launch.done] if launch.completes else None, "ahead": room["ahead"],
            "feature": self.leaving[r][:own] if border and self.leaving else feature, "feature_sum": None,
            "history": none if epoch is None else [self._slots[c.layer, q].sum_history[0, epoch] for q in range(s.CARDS)],
            "x": [b.feature[-1] if q == r else None for q in range(s.CARDS)] if end else [x.x for x in c.chunks],
            "hold": room["hold"], "flags": [self._room[q]["flags"] for q in range(s.CARDS)], "late": self.faults.word(c, "read_move"), "limit": PATIENCE,
            "landed_partial": None, "landed_blocks": None, "landed_sum": None, "token": None, "table": none,
            "history_bytes": self._slots[c.layer, r].sum_history.stride(0) * 2}, **others}))


def padded(places: Sequence[int], n: int) -> list[int]:
    return [*places, *[0] * (n - len(places))]
