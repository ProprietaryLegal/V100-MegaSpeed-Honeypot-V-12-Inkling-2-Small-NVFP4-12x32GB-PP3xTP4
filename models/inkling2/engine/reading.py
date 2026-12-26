# SPDX-License-Identifier: Apache-2.0
"""One chunk of reading on a stage's four cards, in plain torch: launches P1 to P8 of DESIGN.md section 5, at the same edges as the kernels.

Card r holds rows N/4 * r to N/4 * (r + 1) - 1 of the state and gets all four cards' parts of them; x and wide hold all N rows. `live` rows are real, the rest is
padding: it is computed and never kept where a later position could meet it. Values are rounded to FP16 where writing.py rounds them.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

from models.inkling2 import shape as s
from models.inkling2.engine import arith, experts, writing
from models.inkling2.engine.cards import Card, Memory, Plan
from models.inkling2.engine.slots import LayerSlot, LayerSlots
from models.inkling2.engine.weights import Begin, Dense, Weights

F16, F32 = torch.float16, torch.float32
BEFORE = s.TAPS - 1
ROWS_AT_ONCE = 256  # of attention, to bound the scores' memory


@dataclass(frozen=True)
class Chunk:
    """The buffers of a chunk of `rows` rows on one card. All sizes of chunk use the same memory."""

    rows: int
    head: torch.Tensor  # struct Round of inkling2_abi.h; its tokens are not used
    token: torch.Tensor  # int32 [N]
    partial: torch.Tensor  # FP32 [N / 4, 4608]
    blocks: torch.Tensor  # FP16 [8, N / 4, 4608]
    x: torch.Tensor  # FP16 [3, N, 4608]
    wide: torch.Tensor  # FP16 [N, 3872]
    gated: torch.Tensor  # FP16 [N, 1536]
    part: torch.Tensor  # FP16 [4, N / 4, 4608]: what each card has made of a half's output for this card's rows; card c writes part[c] on all four cards
    feature: torch.Tensor  # FP16 [8, N / 4, 4608]
    pick: torch.Tensor  # int32 [N, 8], the layer's experts in the order of their scores
    weight: torch.Tensor  # FP32 [N, 8], each one's part of the row's sum

    @property
    def pos(self) -> torch.Tensor:
        return self.head[2]

    @property
    def live(self) -> torch.Tensor:
        return self.head[3]


def specs(rows: int) -> dict[str, tuple[tuple[int, ...], torch.dtype]]:
    own = rows // s.CARDS
    return {
        "head": ((writing.HEAD_WORDS,), torch.int32),
        "token": ((rows,), torch.int32),
        "partial": ((own, s.HIDDEN), F32),
        "blocks": ((writing.MAX_BLOCKS, own, s.HIDDEN), F16),
        "x": ((3, rows, s.HIDDEN), F16),
        "wide": ((rows, s.WIDE_OUT), F16),
        "gated": ((rows, s.Q), F16),
        "part": ((s.CARDS, own, s.HIDDEN), F16),
        "feature": ((len(s.FEATURE_LAYERS), own, s.HIDDEN), F16),
        "pick": ((rows, s.PICKS), torch.int32),
        "weight": ((rows, s.PICKS), F32),
    }


def plan_chunks(plan: Plan, largest: int) -> None:
    for name, (shape, dtype) in specs(largest).items():
        plan.add(f"chunk.{name}", shape, dtype)


def chunk_of(memory: Memory, rows: int) -> Chunk:
    def cut(name: str) -> torch.Tensor:
        shape, _ = specs(rows)[name]
        n = 1
        for d in shape:
            n *= d
        return memory[f"chunk.{name}"].view(-1)[:n].view(shape)

    return Chunk(rows, **{name: cut(name) for name in specs(rows)})


@dataclass(frozen=True)
class Site:
    """One layer on one card for a chunk. `chunks` are the four cards' buffers, this card's own among them. `next` is None at a border between stages: the next
    board makes its own beginning from the state it is handed."""

    card: Card
    layer: int
    dense: Dense
    next: Begin | None
    slots: LayerSlots
    number: int  # of the conversation's slot; a kernel reads it from the head instead
    used: int | None  # places of a global layer's keys that are looked at, None: all
    chunk: Chunk
    chunks: tuple[Chunk, ...]
    weights: Weights

    @property
    def slot(self) -> LayerSlot:
        return self.slots.one(self.number, self.used)


def own_rows(rows: int, r: int) -> slice:
    return slice(rows // s.CARDS * r, rows // s.CARDS * (r + 1))


def wide(c: Site) -> None:
    """P1."""
    writing.multiply_wide(c.chunk.x, c.layer, c.dense.plain("wide"), c.chunk.wide)


def keep_last(line: torch.Tensor, new: torch.Tensor, b: Chunk) -> None:
    """Writes the last live rows of `new` [N, ...] into the ring `line` [P, ...], as many as it holds, each at position % P. Older rows stay where the chunk is shorter."""
    held = line.shape[0]
    row = b.live - held + torch.arange(held, device=line.device)
    place = (b.pos + row) % held
    mask = (row >= 0).view(-1, *[1] * (line.dim() - 1))
    line[place] = torch.where(mask, new[row.clamp(min=0)], line[place])


def attend(c: Site) -> None:
    """P2 and P3 with the gate: keys and values of the chunk, attention, and what the slot keeps of them."""
    b, d, places, far = c.chunk, c.dense, writing.AT, s.is_global(c.layer)
    device = b.head.device
    row = torch.arange(b.rows, device=device)
    raw = torch.cat([b.wide[:, places["k"]], b.wide[:, places["v"]]], dim=-1)
    lines = torch.cat([c.slot.kv_history[(b.pos - BEFORE + row[:BEFORE]) % s.HISTORY], raw])
    keep_last(c.slot.kv_history, raw, b)
    k, v = (writing.keys_values(lines[:, i * s.KV : (i + 1) * s.KV], taps, b.wide[:, places[dyn]].float() if far else None)
            for i, (taps, dyn) in enumerate(((d.k_taps, "k_dyn"), (d.v_taps, "v_dyn"))))
    exact = torch.stack([arith.clip(k, s.CLIP_QK), arith.normed(v)]).transpose(1, 2)  # [K, V][2][N][128]
    if far:
        c.slot.write((b.pos + row).long(), exact, torch.ones_like(row, dtype=torch.bool))
        line, first = c.slot.read(torch.arange(c.slot.places, device=device)), 0
    else:
        kv = exact.half()
        back = b.pos - (s.REACH - 1) + torch.arange(s.REACH - 1, device=device)
        line, first = torch.cat([c.slot.kv[:, :, back % s.RING], kv], dim=2), b.pos - (s.REACH - 1)  # positions first, first + 1, ...
    for a in range(0, b.rows, ROWS_AT_ONCE):
        here = slice(a, min(a + ROWS_AT_ONCE, b.rows))
        at = b.pos + row[here]
        seen_places = slice(None) if far else slice(a, here.stop + s.REACH - 1)
        keys = line[:, :, seen_places].float()
        place = first + torch.arange(line.shape[2], device=device)[seen_places]
        distance = at[:, None] - place
        seen = (distance >= 0) & (place >= 0)
        if not far:
            seen &= distance < s.REACH
        out = b.wide[here].float()
        q, r = writing.queries(out, d, at, far)
        y = arith.attend(q, keys[0], keys[1], arith.position_bias(r, d.rel_proj, distance), seen, out[:, places["sink"]])
        b.gated[here] = (y.reshape(-1, s.Q) * torch.sigmoid(out[:, places["gate"]])).half()
    if not far:
        for i in range(2):
            ring = c.slot.kv[i].transpose(0, 1)  # [1088][2][128]
            keep_last(ring, kv[i].transpose(0, 1), b)


def push(c: Site, output: torch.Tensor) -> None:
    """This card's part of a half's output [N, 4608]: every row to the card that owns it."""
    for b, rows in zip(c.chunks, output.half().chunk(s.CARDS)):
        b.part[c.card.r].copy_(rows, non_blocking=True)


def out(c: Site) -> None:
    """P4."""
    push(c, c.chunk.gated.float() @ c.dense.plain("out").float().T)


def summed(parts: torch.Tensor, device: torch.device) -> torch.Tensor:
    """P5: the four cards' parts [4, n, 4608] added in FP32 in the order of the cards and rounded once, to FP16."""
    y = torch.zeros(parts.shape[1:], dtype=F32, device=device)  # of the parts' size: to a single number torch would add them in FP16
    for part in parts.to(device, non_blocking=True):
        y = y + part
    return y.half()


def convolved(c: Site, epoch: int, taps: torch.Tensor) -> torch.Tensor:
    """P5 and the convolution of P6 for this card's rows; the history keeps the last live rows on every card."""
    b, r, history, own = c.chunk, c.card.r, c.slot.sum_history[epoch], c.chunk.rows // s.CARDS
    device = b.head.device
    if r:
        before = summed(c.chunks[r - 1].part[:, own - BEFORE :], device)
    else:
        before = history[(b.pos - BEFORE + torch.arange(BEFORE, device=device)) % s.HISTORY]
    y = torch.cat([before, summed(b.part, device)])
    row = b.live - s.HISTORY + torch.arange(s.HISTORY, device=device)
    place, owner, at = (b.pos + row) % s.HISTORY, row.clamp(min=0) // own, row.clamp(min=0) % own
    for q, other in enumerate(c.chunks):
        rows = summed(other.part[:, at.to(other.part.device).long()], device)
        history[place] = torch.where(((row >= 0) & (owner == q))[:, None], rows, history[place])
    return arith.convolve(y, taps, writing.ROOT5)


def give_rows(chunks: tuple[Chunk, ...], r: int, quarter: torch.Tensor) -> None:
    """P7: card r's rows of x, [inputs, N / 4, 4608], into all four cards."""
    for b in chunks:
        b.x[: quarter.shape[0], own_rows(b.rows, r)] = quarter.to(b.x.device, non_blocking=True)


def begin(chunks: tuple[Chunk, ...], r: int, n: Begin) -> None:
    """P6 and P7 before an attention: from card r's rows of the partial sum to everybody's inputs. Behind the last layer card r keeps its rows of the head's input."""
    b = chunks[r]
    if n.layer in s.FEATURE_LAYERS and not n.head:
        b.feature[s.FEATURE_LAYERS.index(n.layer)] = b.partial.half()
    now, done = arith.normed(b.partial), s.blocks_done(n.layer)
    if n.layer % s.BLOCK_LAYERS == 0 and not n.head:
        b.blocks[done] = now.half()
    x = (now * n.norm[0])[None] if n.layer == 0 else arith.normed(arith.mix(b.blocks[:done], now, n.query)) * n.norm[:, None]
    if n.head:
        b.feature[-1] = x[0].half()
    else:
        give_rows(chunks, r, x.half())


def move_experts(c: Site) -> None:
    """P5 to P7 before the experts."""
    b, d = c.chunk, c.dense
    a = convolved(c, writing.AFTER_ATTENTION, d.attn_taps)
    if c.layer % s.BLOCK_LAYERS == 0:
        b.partial.copy_(a)
    else:
        b.partial.add_(a)
    mixed = arith.mix(b.blocks[: s.blocks_done(c.layer + 1)], arith.normed(b.partial), d.mlp_query[None])
    give_rows(c.chunks, c.card.r, (arith.normed(mixed) * d.mlp_norm).half())


def move_next(c: Site) -> None:
    """P5 to P7 behind the experts, before what follows on this board."""
    c.chunk.partial.add_(convolved(c, writing.AFTER_EXPERTS, c.dense.mlp_taps))
    if c.next is not None:
        begin(c.chunks, c.card.r, c.next)


def multiply_experts(c: Site) -> torch.Tensor:
    """P8 with the routing, FP32 [N, 4608]; `push` sends it. The rows of an expert are looked up on the host, so this one cannot be recorded. Padding rows are left out."""
    b, d = c.chunk, c.dense
    live = int(b.live)
    x = b.x[0, :live]
    b.pick[:live], b.weight[:live] = arith.route(x.float(), d.router.float(), d.router_bias)
    flat, order = b.pick[:live].reshape(-1).sort(stable=True)
    ids, counts = flat.unique_consecutive(return_counts=True)
    rows, parts = (order // s.PICKS).split(counts.tolist()), b.weight[:live].reshape(-1)[order].split(counts.tolist())
    total = torch.zeros(live, s.HIDDEN, dtype=F32, device=x.device)
    for a in range(0, len(ids), experts.AT_ONCE):
        some = ids[a : a + experts.AT_ONCE]
        up, down = experts.opened(c.weights.experts(c.layer, c.card.r, some))
        up_gs, down_gs = d.up_gs[some], d.down_gs[some]
        for i in range(len(some)):
            y = experts.through(x[rows[a + i]], up[i], down[i], up_gs[i], down_gs[i])
            total.index_add_(0, rows[a + i], y * parts[a + i][:, None])
    return torch.cat([total, total.new_zeros(b.rows - live, s.HIDDEN)])


def embed(c: Chunk, r: int, tables: list[torch.Tensor]) -> None:
    """The state before layer 0: this card's rows, a quarter of the columns from each card's table."""
    token = c.token[own_rows(c.rows, r)].long()
    c.partial.copy_(torch.cat([t[token.to(t.device)].to(c.partial.device, non_blocking=True) for t in tables], dim=1))
