# SPDX-License-Identifier: Apache-2.0
"""One round of writing on one card, in plain torch: the launches D1 to D8 of DESIGN.md section 4, at the same edges as the kernels that take their places.

Rounded to FP16: x, wide, keys, values, gated, part, the histories (the four-card sums), blocks, features, the experts' inner rows. All else is FP32.
Every size is fixed and what changes is read from `Round.head` on the card, so these functions can be recorded into a graph as they are. Rows from `live`
on are garbage: they are never written into a slot, a history or a mailbox, and no live row may meet them.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from models.inkling2 import shape as s
from models.inkling2.engine import arith, experts
from models.inkling2.engine.cards import Card, Memory, Plan
from models.inkling2.engine.slots import LayerSlot, LayerSlots
from models.inkling2.engine.weights import Begin, Dense, Weights

F16, F32, I32, BITS = torch.float16, torch.float32, torch.int32, torch.int16
AFTER_ATTENTION, AFTER_EXPERTS = 0, 1
HEAD_WORDS, TOKENS_AT = 16, 4  # struct Round: step, slot, pos, live, token[8], chain, first, after, hosted
MAX_BLOCKS, ROUTES = 8, s.ROWS * s.PICKS
EMPTY, INSTEAD = 0x7F7F, 0x7E00  # a half that says "not here yet", and what a sender writes when a number has these bits
ROOT5, ROOT9 = math.sqrt(s.TAPS + 1), math.sqrt(2 * s.TAPS + 1)
WIDE_GROUPS = (("q", "gate", "r", "sink"), ("k", "k_dyn"), ("v", "v_dyn"))  # the results of the inputs x_q, x_k, x_v


def _width(name: str) -> int:
    rows: slice = getattr(s.Wide(s.GLOBAL_LAYERS[0]), name)
    return rows.stop - rows.start


AT = {name: slice(at, at + _width(name)) for name, at in s.WIDE_AT.items()}  # columns of the wide multiply's output


class Table:
    """struct RouteTable of inkling2_abi.h, field by field over its words."""

    WORDS = 328

    def __init__(self, words: torch.Tensor) -> None:
        self.words = words
        self.groups, self.expert, self.first = words[0], words[4:68], words[68:133]
        self.route, self.weight, self.pick = words[133:197], words[197:261].view(F32), words[261:325].view(s.ROWS, s.PICKS)

    def fill(self, pick: torch.Tensor, weight: torch.Tensor, live: torch.Tensor) -> None:
        """From each row's eight experts and their weights, with fixed sizes: rows that are not live take the number 384, which sorts behind all others."""
        k = torch.arange(ROUTES, device=pick.device)
        there = (k // s.PICKS < live).view(s.ROWS, s.PICKS)
        flat, order = torch.where(there, pick, s.EXPERTS).reshape(-1).sort(stable=True)
        begins = flat < s.EXPERTS
        begins[1:] &= flat[1:] != flat[:-1]
        starts = (~begins).to(torch.uint8).sort(stable=True).indices  # the places where a group begins, in order, come first
        groups, routes = begins.sum(), there.sum()
        self.groups.copy_(groups)
        self.expert.copy_(torch.where(k < groups, flat[starts], 0))
        self.first[:ROUTES] = torch.where(k < groups, starts, routes).to(I32)
        self.first[ROUTES] = routes
        self.route.copy_(order)
        self.weight.copy_(weight.reshape(-1))
        self.pick.copy_(torch.where(there, pick, -1))

    def share(self) -> torch.Tensor:
        """[64 groups, 8 rows]: what a group's expert gives to a row's sum, 0 where the row does not use it."""
        k = torch.arange(ROUTES, device=self.words.device)
        group = (self.first[None, 1:] <= k[:, None]).sum(dim=1).clamp(max=ROUTES - 1)
        route = self.route.long()
        part = torch.where(k < self.first[ROUTES], self.weight[route], 0.0)
        return torch.zeros(ROUTES, s.ROWS, device=k.device).index_put_((group, route // s.PICKS), part, accumulate=True)


@dataclass(frozen=True)
class Round:
    """The buffers of DESIGN.md 3.3 on one card."""

    head: torch.Tensor
    partial: torch.Tensor
    blocks: torch.Tensor
    x: torch.Tensor
    wide: torch.Tensor
    gated: torch.Tensor
    part: torch.Tensor
    mail: torch.Tensor
    feature: torch.Tensor
    table: Table

    @property
    def pos(self) -> torch.Tensor:
        return self.head[2]

    @property
    def live(self) -> torch.Tensor:
        return self.head[3]

    @property
    def row(self) -> torch.Tensor:
        return torch.arange(s.ROWS, device=self.head.device)


SPECS: dict[str, tuple[tuple[int, ...], torch.dtype]] = {
    "head": ((HEAD_WORDS,), I32),
    "partial": ((s.ROWS, s.HIDDEN), F32),
    "blocks": ((MAX_BLOCKS, s.ROWS, s.HIDDEN), F16),
    "x": ((3, s.ROWS, s.HIDDEN), F16),
    "wide": ((s.ROWS, s.WIDE_OUT), F16),
    "gated": ((s.ROWS, s.Q), F16),
    "part": ((s.ROWS, s.HIDDEN), F16),
    "mail": ((2, s.CARDS, s.ROWS, s.HIDDEN), F16),
    "feature": ((len(s.FEATURE_LAYERS), s.ROWS, s.HIDDEN), F16),
}


def plan_round(plan: Plan) -> None:
    for name, (shape, dtype) in SPECS.items():
        plan.add(f"round.{name}", shape, dtype)
    plan.add("round.table", (Table.WORDS,), I32)


def round_of(memory: Memory) -> Round:
    b = Round(**{n: memory[f"round.{n}"] for n in SPECS}, table=Table(memory["round.table"]))
    for t in (b.mail, b.part):
        t.view(BITS).fill_(EMPTY)
    return b


def head_of(slot: int, pos: int, tokens: list[int]) -> torch.Tensor:
    """A round that is a chain of its own and ends with itself, for the plain way of writing one round after the other."""
    ends_here = -1
    return torch.tensor([0, slot, pos, len(tokens), *tokens, *[0] * (s.ROWS - len(tokens)), 0, 0, ends_here, 0], dtype=I32)


@dataclass(frozen=True)
class Site:
    """One layer on one card: what a launch of a round needs. `mails` are the four cards' mailboxes, this card's own among them."""

    card: Card
    layer: int
    dense: Dense
    next: Begin
    slots: LayerSlots
    number: int  # of the conversation's slot; a kernel reads it from the head instead
    used: int | None  # places of a global layer's keys that are looked at, None: all
    round: Round
    mails: tuple[torch.Tensor, ...]
    weights: Weights

    @property
    def slot(self) -> LayerSlot:
        return self.slots.one(self.number, self.used)


# D1 and D5: from one half of a layer to the next


def take_sum(c: Site, epoch: int, taps: torch.Tensor) -> torch.Tensor:
    """The four parts added in the order of the cards, so that all four hold the same bits; into the history as FP16; the convolution of that. Empties
    the mail it has read. FP32 [8, 4608]."""
    b, history = c.round, c.slot.sum_history[epoch]
    y = torch.zeros_like(b.partial)
    for r in range(s.CARDS):
        y += b.part if r == c.card.r else b.mail[epoch, r]
    there = (b.row < b.live)[:, None]
    for box in (b.part, *(b.mail[epoch, r] for r in range(s.CARDS) if r != c.card.r)):
        box.view(BITS).masked_fill_(there, EMPTY)
    return arith.convolve(with_history(history, y.half(), b), taps, ROOT5)


def with_history(history: torch.Tensor, new: torch.Tensor, b: Round) -> torch.Tensor:
    """Puts the live rows of `new` [8, C] in their places of the ring and returns [3 + 8, C]: the three rows before the round, and the round's."""
    before = history[(b.pos - (s.TAPS - 1) + b.row[: s.TAPS - 1]) % s.HISTORY]
    place = (b.pos + b.row) % s.HISTORY
    history[place] = torch.where((b.row < b.live)[:, None], new, history[place])
    return torch.cat([before, new])


def begin(b: Round, n: Begin) -> None:
    """From the partial sum to the inputs of what follows: a feature or a completed block if one is due, the mix, the norm."""
    if n.layer in s.FEATURE_LAYERS and not n.head:
        b.feature[s.FEATURE_LAYERS.index(n.layer)] = b.partial.half()
    now, done = arith.normed(b.partial), s.blocks_done(n.layer)
    if n.layer % s.BLOCK_LAYERS == 0 and not n.head:
        b.blocks[done] = now.half()
    if n.layer == 0:
        b.x[0] = (now * n.norm[0]).half()
        return
    b.x[: n.query.shape[0]] = (arith.normed(arith.mix(b.blocks[:done], now, n.query)) * n.norm[:, None]).half()
    if n.head:
        b.feature[-1] = b.x[0]


def settle_experts(c: Site) -> None:
    """D5."""
    b, d = c.round, c.dense
    a = take_sum(c, AFTER_ATTENTION, d.attn_taps)
    if c.layer % s.BLOCK_LAYERS == 0:
        b.partial.copy_(a)
    else:
        b.partial.add_(a)
    mixed = arith.mix(b.blocks[: s.blocks_done(c.layer + 1)], arith.normed(b.partial), d.mlp_query[None])[0]
    b.x[0] = (arith.normed(mixed) * d.mlp_norm).half()


def settle_next(c: Site) -> None:
    """D1 of the layer after this one, on the next board perhaps, or the end before the head."""
    c.round.partial.add_(take_sum(c, AFTER_EXPERTS, c.dense.mlp_taps))
    begin(c.round, c.next)


# D2 to D4: attention


def multiply_wide(x: torch.Tensor, layer: int, weight: torch.Tensor, out: torch.Tensor) -> None:
    """x [3, N, 4608], of which a local layer uses the first; every group of results goes to its own tiles of out [N, 3872]."""
    rows = s.Wide(layer)
    out.zero_()
    for i, names in enumerate(WIDE_GROUPS):
        source = x[i if s.is_global(layer) else 0].float()
        for name in names:
            some: slice = getattr(rows, name)
            if some.stop > some.start:
                out[:, AT[name]] = (source @ weight[some].float().T).half()


def wide(c: Site) -> None:
    """D2."""
    multiply_wide(c.round.x, c.layer, c.dense.plain("wide"), c.round.wide)


def attend(c: Site) -> None:
    """D3: keys and values into the slot, then the eight rows' attention and its gate."""
    b, d, far, slot = c.round, c.dense, s.is_global(c.layer), c.slot
    out, at, there = b.wide.float(), b.pos + b.row, b.row < b.live
    lines = with_history(c.slot.kv_history, torch.cat([b.wide[:, AT["k"]], b.wide[:, AT["v"]]], dim=-1), b)
    k, v = (keys_values(lines[:, i * s.KV : (i + 1) * s.KV], taps, out[:, AT[dyn]] if far else None) for i, (taps, dyn) in enumerate(((d.k_taps, "k_dyn"), (d.v_taps, "v_dyn"))))
    held = slot.places
    slot.write(at % held, torch.stack([arith.clip(k, s.CLIP_QK), arith.normed(v)]).transpose(1, 2), there)
    q, r = queries(out, d, at, far)
    place = torch.arange(held, device=at.device)
    distance = at[:, None] - (place if far else at[-1] - (at[-1] - place) % held)
    seen = (distance >= 0) & (distance <= at[:, None]) & there[:, None]
    if not far:
        seen &= distance < s.REACH
    keys, values = slot.read(place).float()
    y = arith.attend(q, keys, values, arith.position_bias(r, d.rel_proj, distance), seen, out[:, AT["sink"]])
    b.gated.copy_(y.reshape(s.ROWS, s.Q) * torch.sigmoid(out[:, AT["gate"]]))


def keys_values(lines: torch.Tensor, taps: torch.Tensor, dyn: torch.Tensor | None) -> torch.Tensor:
    """The convolution of K or V over [3 + N, 256] rows. dyn [N, 8]: this row's own taps [head][lag] in global layers. FP32 [N, 2, 128]."""
    n = lines.shape[0] - (s.TAPS - 1)
    if dyn is None:
        return arith.convolve(lines, taps, ROOT5).view(n, s.KEY_HEADS_CARD, s.HEAD)
    own = dyn.view(n, s.KEY_HEADS_CARD, s.TAPS).permute(2, 0, 1).repeat_interleave(s.HEAD, dim=2)
    return arith.convolve(lines, taps[:, None] + own, ROOT9).view(n, s.KEY_HEADS_CARD, s.HEAD)


def queries(out: torch.Tensor, d: Dense, at: torch.Tensor, far: bool) -> tuple[torch.Tensor, torch.Tensor]:
    n = out.shape[0]
    q = arith.clip(out[:, AT["q"]].view(n, s.HEADS_CARD, s.HEAD) * d.q_scale, s.CLIP_QK)
    r = arith.clip(out[:, AT["r"]].view(n, s.HEADS_CARD, s.REL) * d.r_scale, s.CLIP_REL)
    if far:
        tau = arith.tau(at)[:, None, None]
        return q * tau, r * tau
    return q, r


def out(c: Site) -> None:
    """D4."""
    send(c, AFTER_ATTENTION, c.round.gated.float() @ c.dense.plain("out").float().T)


def send(c: Site, epoch: int, y: torch.Tensor) -> None:
    """The end of D4 and D8: this card's part, as FP16, into its own `part` and the three other cards' mail. A torch copy orders itself behind both cards' queues."""
    b = c.round
    bits = y.half().view(BITS)
    bits = torch.where(bits == EMPTY, INSTEAD, bits).to(BITS)
    there = (b.row < b.live)[:, None]
    for r, mail in enumerate(c.mails):
        box = (b.part if r == c.card.r else mail[epoch, c.card.r]).view(BITS)
        box.copy_(torch.where(there, bits, EMPTY).to(BITS), non_blocking=True)


def multiply_experts(c: Site) -> torch.Tensor:
    """D6 and D7: routing and the experts. This card's part, FP32 [8, 4608]."""
    t = c.round.table
    pick, weight = arith.route(c.round.x[0].float(), c.dense.router.float(), c.dense.router_bias)
    t.fill(pick, weight, c.round.live)
    return experts.weighted(c.round.x[0], c.weights, c.layer, c.card.r, c.dense, t.expert.long(), t.share())


def send_experts(c: Site, y: torch.Tensor) -> None:
    """D8."""
    send(c, AFTER_EXPERTS, y)


# The start


def embed(b: Round, table: torch.Tensor) -> torch.Tensor:
    """One card's 1,152 columns of the eight tokens' normalized embeddings, FP16, for all four cards."""
    return table[b.head[TOKENS_AT : TOKENS_AT + s.ROWS].long().to(table.device)]
