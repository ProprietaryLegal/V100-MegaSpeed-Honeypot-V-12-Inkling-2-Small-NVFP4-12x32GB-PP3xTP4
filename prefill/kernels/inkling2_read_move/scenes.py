# SPDX-License-Identifier: Apache-2.0
"""What the test and the timing of read_move.cu share: real rows and constants, the expected values, and the buffers of four cards.

The expected values come from DESIGN.md section 2 in FP64, not from a kernel. On one device the four cards are four sets of buffers.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from pathlib import Path

import torch
from read_move import FOUR, LANDING, PARTS, TOKENS, Args, Library

H, CARDS, TAPS, BEFORE, RING, BLOCKS, PLACES, TOKENS_HERE = 4608, 4, 4, 3, 32, 8, 6, 4096
CHATS, CHAT = 3, 1  # places for conversations, and the one whose rows these are: nobody may touch the others' history
EPS = 1e-6
F16, F32, F64 = torch.float16, torch.float32, torch.float64


@dataclass(frozen=True)
class Pool:
    """Real rows, collected by `collect`: every row's four parts, partial sums, rows divided by their RMS, and the constants of some halves."""

    parts: torch.Tensor  # FP16 [M, 4, H]
    partial: torch.Tensor  # FP32 [K, H]
    normed: torch.Tensor  # FP16 [K, H]
    taps: torch.Tensor  # FP32 [halves, 4, H]
    query: torch.Tensor  # FP32 [halves, H]
    norm: torch.Tensor  # FP32 [halves, H]
    table: torch.Tensor  # FP16 [4, 4096, 1152]: the first tokens of the normalized embedding, a quarter of the columns a card

    @classmethod
    def load(cls, path: Path) -> Pool:
        from safetensors.torch import load_file

        return cls(**load_file(str(path)))


def collect(golden: Path, packs: Path, out: Path) -> None:
    """From the reference's windows of 16 rows (the maker's code in FP32 on three public texts) and the packer's files, all layers that are there."""
    from safetensors import safe_open
    from safetensors.torch import save_file

    parts, partial, taps, query, norm, table, layers = [], [], [], [], [], [], set()
    for path in sorted(golden.glob("*/L*.w?????.safetensors")):
        layers.add(int(path.name[1:3]))
        with safe_open(str(path), "pt") as f:
            parts += [f.get_tensor("att_part").half(), f.get_tensor("exp_part").half()]
            partial += [f.get_tensor("partial_mid"), f.get_tensor("partial_out")]
    for layer in sorted(layers):
        with safe_open(str(packs / f"L{layer:02d}r0.dense"), "pt") as f:
            taps += [f.get_tensor("attn_taps"), f.get_tensor("mlp_taps")]
            query += [f.get_tensor("mlp_query").view(H)]
            norm += [f.get_tensor("mlp_norm").view(H)]
            if layer:
                query += list(f.get_tensor("attn_query"))
                norm += list(f.get_tensor("attn_norm"))
    for r in range(CARDS):
        with safe_open(str(packs / f"embed.r{r}"), "pt") as f:
            table.append(f.get_slice("table")[:TOKENS_HERE])
    p = torch.cat(partial)
    normed = p * torch.rsqrt(p.square().mean(-1, keepdim=True) + EPS)
    pool = {"parts": torch.cat(parts), "partial": p, "normed": normed.half(), "taps": torch.stack(taps), "query": torch.stack(query), "norm": torch.stack(norm), "table": torch.stack(table)}
    out.parent.mkdir(parents=True, exist_ok=True)
    save_file({k: v.contiguous() for k, v in pool.items()}, str(out))
    print(f"{out}: layers {sorted(layers)}, " + ", ".join(f"{k} {list(v.shape)}" for k, v in pool.items()))


@dataclass(frozen=True)
class Scene:
    """One launch on every card: sizes, place in the text, and what it has to do."""

    rows: int
    done: int = 1  # completed blocks in the mix
    queries: int = 1
    next: int = 1
    pos: int = 0
    live: int = -1  # -1: all rows
    from_: int = PARTS
    set: bool = False
    block: bool = False
    feature: bool = False
    tap: float | None = None  # the feature's weight in the drafter's sum; None: no sum here
    tap_first: bool = False
    everywhere: bool = True
    seed: int = 0

    @property
    def real(self) -> int:
        return self.rows if self.live < 0 else self.live

    @property
    def own(self) -> int:
        return self.rows // CARDS

    @property
    def place(self) -> tuple[int, ...]:
        return (4, 1, 3)[: self.queries]

    @property
    def next_place(self) -> tuple[int, ...]:
        return (0, 5)[: self.next]

    def __str__(self) -> str:
        words = [f"N {self.rows}", f"J {self.done}", f"Q {self.queries}", f"later {self.next}", f"pos {self.pos}", f"live {self.real}"]
        words += [n for n in ("set", "block", "feature") if getattr(self, n)] + {PARTS: [], LANDING: ["landed"], TOKENS: ["tokens"]}[self.from_]
        return " ".join(words + ([] if self.tap is None else [f"sum{' opened' if self.tap_first else ''}"]) + ([] if self.everywhere else ["own card only"]))


@dataclass(frozen=True)
class Given:
    """What a scene starts from, whole (all rows of the chunk), on one device."""

    parts: torch.Tensor  # FP16 [4, N, H]
    partial: torch.Tensor  # FP32 [N, H], from the landing set FP16
    blocks: torch.Tensor  # FP16 [8 or as many as the scene has, N, H]
    history: torch.Tensor  # FP16 [32, H]
    taps: torch.Tensor  # FP32 [4, H]
    queries: torch.Tensor  # FP32 [Q, H]
    norms: torch.Tensor  # FP32 [Q, H]
    later: torch.Tensor  # FP32 [M, H]
    feature_sum: torch.Tensor  # FP32 [N, H], from the landing set FP16; one row where the scene has no sum
    token: torch.Tensor  # int32 [N]
    table: torch.Tensor  # FP16 [4, 4096, 1152]


def given(pool: Pool, s: Scene, device: torch.device, blocks: int = 0) -> Given:
    """blocks: how many completed ones there are, 0: those of the mix."""
    g = torch.Generator().manual_seed(1000 + s.seed)

    def some(t: torch.Tensor, n: int) -> torch.Tensor:
        return t[torch.randint(len(t), (n,), generator=g)].to(device)

    halves, q = torch.randperm(len(pool.query), generator=g), max(s.queries, 1)
    kind = F16 if s.from_ == LANDING else F32
    return Given(
        parts=some(pool.parts, s.rows).transpose(0, 1).contiguous(),
        partial=some(pool.partial, s.rows).to(kind),
        blocks=torch.stack([some(pool.normed, s.rows) for _ in range(blocks or max(1, s.done))]),
        history=some(pool.parts, RING).float().sum(1).half(),
        taps=pool.taps[int(torch.randint(len(pool.taps), (1,), generator=g))].to(device),
        queries=pool.query[halves[:q]].to(device),
        norms=pool.norm[halves[:q]].to(device),
        later=pool.query[halves[q : q + s.next]].to(device),
        feature_sum=some(pool.partial, 1 if s.tap is None else s.rows).to(kind),
        token=torch.randint(TOKENS_HERE, (s.rows,), generator=g, dtype=torch.int32).to(device),
        table=pool.table.to(device),
    )


@dataclass(frozen=True)
class Rows:
    """The expected values of some rows, FP64. `*_room`: how far a right kernel may be off, from the size of the terms it adds in FP32, before the rounding to FP16."""

    partial: torch.Tensor  # [n, H]
    partial_room: torch.Tensor
    block: torch.Tensor  # [n, H]
    block_room: torch.Tensor
    feature_sum: torch.Tensor  # [n, H]
    feature_sum_room: torch.Tensor
    x: torch.Tensor  # [Q, n, H]
    x_room: torch.Tensor


def among(blocks: torch.Tensor, queries: torch.Tensor) -> torch.Tensor:
    """Rows of `ahead`: blocks [j, n, H] as they weigh for queries [m, H] among themselves. FP64 [m, n, 12]: logarithm of the sum of all, eight weights, nothing."""
    slices = [torch.einsum("jnh,mh->mnj", blocks[:, i : i + 256].double(), queries.double()) for i in range(0, blocks.shape[1], 256)]
    e = torch.cat(slices, dim=1) / math.sqrt(H)
    out = torch.zeros(*e.shape[:2], 12, dtype=F64, device=blocks.device)
    out[..., 0] = torch.logsumexp(e, -1)
    out[..., 1 : 1 + e.shape[-1]] = torch.softmax(e, -1)
    return out


class Truth:
    """Made before a Board starts; it keeps the sums of the parts and not the parts."""

    def __init__(self, s: Scene, g: Given) -> None:
        self.s, self.g = s, replace(g, parts=g.parts[:, :0].clone())
        total = torch.cat([(((p[0].float() + p[1].float()) + p[2].float()) + p[3].float()).half() for p in g.parts.split(256, dim=1)])
        before = g.history[[(s.pos - back) % RING for back in (3, 2, 1)]]
        self.line = torch.cat([before, total])
        self.history = g.history.clone()  # FP16 [32, H], exact
        if s.from_ == PARTS:
            for row in range(max(0, s.real - RING), s.real):
                self.history[(s.pos + row) % RING] = total[row]

    def rows(self, first: int, end: int) -> Rows:
        s, g, n = self.s, self.g, end - first
        if s.from_ == TOKENS:
            partial = torch.cat([t[g.token[first:end].long()] for t in g.table], dim=1).double()
        else:
            partial = g.partial[first:end].double()
        room = torch.zeros_like(partial)
        if s.from_ == PARTS:
            line = self.line[first : end + BEFORE].double()
            y = line[BEFORE:].clone()
            size = y.abs()
            for lag in range(TAPS):
                term = g.taps[lag].double() * line[BEFORE - lag : BEFORE - lag + n]
                y += term
                size += term.abs()
            old = torch.zeros_like(y) if s.set else partial
            partial, room = old + y / math.sqrt(5), 4e-7 * (size / math.sqrt(5) + old.abs())
        tap, base = s.tap or 0.0, torch.zeros_like(partial) if s.tap_first or s.tap is None else g.feature_sum[first:end].double()
        feature_sum, sum_room = base + tap * partial, 2e-7 * (base.abs() + abs(tap) * partial.abs()) + abs(tap) * room
        scale = torch.rsqrt(partial.square().mean(-1, keepdim=True) + EPS)
        now = partial * scale
        now_room = room * scale + 1e-6 * now.abs()
        x, x_room = [], []
        if s.queries and s.done == 0:  # the partial sum itself
            w = g.norms[0].double()
            x, x_room = [now * w], [2 * now_room * w.abs()]
        elif s.queries:
            blocks, q = g.blocks[: s.done, first:end].double(), g.queries.double()
            e = torch.cat([torch.einsum("jnh,qh->jnq", blocks, q), (now @ q.T)[None]]) / math.sqrt(H)
            a = torch.softmax(e, dim=0)[..., None]  # [J + 1, n, Q, 1]
            for i in range(s.queries):
                mix = (a[:-1, :, i] * blocks).sum(0) + a[-1, :, i] * now
                most = (a[:-1, :, i] * blocks.abs()).sum(0) + a[-1, :, i] * now.abs()
                f = torch.rsqrt(mix.square().mean(-1, keepdim=True) + EPS) * g.norms[i].double()
                x.append(mix * f)
                x_room.append((1e-5 * most + a[-1, :, i] * now_room) * f.abs())  # 1e-5: a dot product's rounding stands in the exponent
        return Rows(partial, room, now, now_room, feature_sum, sum_room, torch.stack(x) if x else partial[:0], torch.stack(x_room) if x else partial[:0])

    def later(self, first: int, end: int, now: torch.Tensor) -> torch.Tensor:
        """The rows of `ahead` this launch leaves, [M, n, 12]."""
        blocks = self.g.blocks[: self.s.done, first:end].double()
        return among(torch.cat([blocks, now[None]]) if self.s.block else blocks, self.g.later)


GUARD = 1024  # numbers before and behind every buffer that nobody may touch


class Guarded:
    """A buffer between two guards, all bytes 0x7f at first (NaN as FP16)."""

    def __init__(self, shape: tuple[int, ...], dtype: torch.dtype, device: torch.device) -> None:
        self.size = math.prod(shape)
        self.all = torch.full(((self.size + 2 * GUARD) * dtype.itemsize,), 0x7F, dtype=torch.uint8, device=device)
        self.t = self.all.view(dtype)[GUARD : GUARD + self.size].view(shape)

    @property
    def whole(self) -> bool:
        g = GUARD * self.t.dtype.itemsize
        return bool((self.all[:g] == 0x7F).all() and (self.all[-g:] == 0x7F).all())

    @property
    def untouched(self) -> bool:
        return bool((self.all == 0x7F).all())


@dataclass
class Side:
    """One card's buffers for a scene."""

    r: int
    stream: torch.cuda.Stream
    head: torch.Tensor
    flags: torch.Tensor
    late: torch.Tensor
    buffers: dict[str, Guarded] = field(default_factory=dict)

    def __getitem__(self, name: str) -> torch.Tensor:
        return self.buffers[name].t


class Board:
    """The four cards of a scene: buffers, constants, and one Args a card."""

    def __init__(self, lib: Library, s: Scene, g: Given, streams: list[torch.cuda.Stream], number: int = 5, step: int = 1, limit: int = 1 << 36) -> None:
        self.lib, self.scene = lib, s
        self.inexact, self.later_off = 0.0, 0.0  # set by `compare`: the share of x that is not the truth rounded once; the largest error of a weight
        self.sides = []
        q, landed, have = max(s.queries, 1), s.own if s.from_ == LANDING else 0, len(g.blocks)
        shapes = {
            "part": ((s.rows, H), F16), "partial": ((s.own, H), F32), "blocks": ((have + (landed > 0), s.own, H), F16), "block": ((s.own, H), F16), "ahead": ((PLACES, s.own, 12), F32),
            "feature": ((s.own, H), F16), "feature_sum": ((s.own if s.tap is not None else 0, H), F32), "history": ((CHATS, RING, H), F16), "x": ((q, s.rows if s.everywhere else s.own, H), F16),
            "hold": ((BEFORE, H), F16), "landed_partial": ((landed, H), F16), "landed_blocks": ((have, landed, H), F16), "landed_sum": ((landed, H), F16),
        }
        for r, stream in enumerate(streams):
            d = stream.device
            side = Side(r, stream, torch.zeros(4, dtype=torch.int32, device=d), torch.zeros(lib.flags_bytes, dtype=torch.uint8, device=d), torch.zeros(4, dtype=torch.int32).pin_memory())
            side.buffers = {name: Guarded(shape, dtype, d) for name, (shape, dtype) in shapes.items()}
            self.sides.append(side)
        self.token, self.table = [g.token.to(x.stream.device) for x in self.sides], [g.table[r].to(x.stream.device) for r, x in enumerate(self.sides)]
        self.fill(g, step)
        self.weights = [self._weights(g, x.stream) for x in self.sides]
        self.args = [self._args(r, number, limit) for r in range(CARDS)]

    def _weights(self, g: Given, stream: torch.cuda.Stream) -> torch.Tensor:
        d = stream.device
        n = self.scene.queries
        return self.lib.prepare(g.taps.to(d), g.queries.to(d) if n else None, g.norms.to(d) if n else None, [q.to(d) for q in g.later], stream)

    def fill(self, g: Given, step: int) -> None:
        s = self.scene
        landed = "landed_" if s.from_ == LANDING else ""
        weigh = among(g.blocks[: s.done], g.queries).float() if s.done and s.queries else None
        for r, side in enumerate(self.sides):
            mine = slice(s.own * r, s.own * (r + 1))
            side.head.copy_(torch.tensor([step, CHAT, s.pos, s.real], dtype=torch.int32))
            values = {"part": g.parts[r], f"{landed}partial": g.partial[mine], f"{landed}blocks": g.blocks[:, mine]}
            side["history"][CHAT].copy_(g.history)
            if s.tap is not None:
                values["landed_sum" if landed else "feature_sum"] = g.feature_sum[mine]
            for name, value in values.items():
                side[name].copy_(value)
            if weigh is not None:
                for q, place in enumerate(s.place):
                    side["ahead"][place].copy_(weigh[q, mine])
        for side in self.sides:
            torch.cuda.synchronize(side.stream.device)

    def _args(self, r: int, number: int, limit: int) -> Args:
        s, side = self.scene, self.sides[r]
        row = H * 2

        def four(name: str, at: int = 0) -> FOUR:
            return FOUR(*(x[name].data_ptr() + at for x in self.sides))

        a = Args(
            head=side.head.data_ptr(), rows=s.rows, self=r, number=number, from_=s.from_, set=s.set, done=s.done, queries=s.queries, next=s.next, everywhere=s.everywhere,
            tap_first=s.tap_first, tap=s.tap or 0.0,
            weights=self.weights[r].data_ptr(), partial=side["partial"].data_ptr(), blocks=side["blocks"].data_ptr(), ahead=side["ahead"].data_ptr(),
            block=side["block"].data_ptr() if s.block else None, feature=side["feature"].data_ptr() if s.feature else None,
            feature_sum=None if s.tap is None else side["feature_sum"].data_ptr(),
            x=four("x"), history_bytes=RING * row, flags=FOUR(*(x.flags.data_ptr() for x in self.sides)), late=side.late.data_ptr(), limit=limit,
        )
        a.place[: s.queries], a.next_place[: s.next] = s.place, s.next_place
        if s.from_ == PARTS:
            a.part, a.history, a.hold = four("part", r * s.own * row), four("history"), side["hold"].data_ptr()
            a.edge = four("part", (r * s.own - BEFORE) * row) if r else FOUR()
        elif s.from_ == LANDING:
            a.landed_partial, a.landed_blocks = side["landed_partial"].data_ptr(), side["landed_blocks"].data_ptr()
            a.landed_sum = None if s.tap is None else side["landed_sum"].data_ptr()
        else:
            a.token, a.table = self.token[r].data_ptr(), FOUR(*(t.data_ptr() for t in self.table))
        return a

    def launch(self, r: int, *, alone: bool = False, grid: int = 0) -> None:
        self.args[r].alone, self.args[r].grid = int(alone), grid
        rc = self.lib.launch(self.args[r], self.sides[r].stream)
        if rc:
            raise RuntimeError(f"card {r}: inkling2_read_move returned CUDA error {rc}")

    def wait(self) -> None:
        for side in self.sides:
            side.stream.synchronize()


def ordered(h: torch.Tensor) -> torch.Tensor:
    """FP16 numbers as integers in their order: neighbours differ by one."""
    i = h.view(torch.int16).int()
    return torch.where(i >= 0, i, -(i & 0x7FFF))


def ulp(v: torch.Tensor) -> torch.Tensor:
    """The distance of neighbouring FP16 numbers at |v|."""
    return torch.exp2(torch.floor(torch.log2(v.abs().clamp(min=2.0**-14))) - 10)


def far(got: torch.Tensor, want: torch.Tensor, room: torch.Tensor) -> int:
    """How many numbers are further from the truth than their room and, for FP16, half a step. NaN counts."""
    d = (got.double() - want).abs()
    allowed = room + (0.5 * ulp(want) if got.dtype == F16 else 0)
    return int((~(d <= allowed)).sum())


def bits_differ(a: torch.Tensor, b: torch.Tensor) -> int:
    return int((a.contiguous().view(torch.int16) != b.contiguous().view(torch.int16)).sum())


def compare(b: Board, t: Truth, xs: list[torch.Tensor] | None = None) -> list[str]:
    """What is wrong, in words; empty when all is right. xs: copies of the four cards' x taken in the cards' own queues."""
    s, wrong, off = b.scene, [], dict[str, int]()
    device = t.line.device
    b.later_off = 0.0

    def say(ok: bool, words: str) -> None:
        if not ok:
            wrong.append(words)

    def count(what: str, n: int) -> None:
        off[what] = off.get(what, 0) + n

    x = [(xs[r] if xs else side["x"]).to(device) for r, side in enumerate(b.sides)]
    for r, side in enumerate(b.sides):
        mine = slice(s.own * r, s.own * (r + 1))
        say(int(side.late[0]) == 0, f"card {r}: a wait ran out, word {int(side.late[0]):#x}")
        count(f"card {r}, history", bits_differ(side["history"][CHAT].to(device), t.history))
        say(bool((side["history"][[k for k in range(CHATS) if k != CHAT]].contiguous().view(torch.uint8) == 0x7F).all()), f"card {r}: the history of another conversation was written")
        for name, due in (("feature", s.feature), ("block", s.block), ("x", s.queries > 0)):
            say(due or side.buffers[name].untouched, f"card {r}: {name} was written and was not due")
        for name, g in side.buffers.items():
            say(g.whole, f"card {r}: something wrote before or behind `{name}`")
        if s.feature:
            say(torch.equal(side["feature"], side["partial"].half()), f"card {r}: the feature is not the partial sum")
        if s.from_ == LANDING:
            count(f"card {r}, landed blocks", bits_differ(side["blocks"][: s.done].to(device), t.g.blocks[: s.done, mine]))
            say(bool((side["blocks"][s.done :].contiguous().view(torch.uint8) == 0x7F).all()), f"card {r}: a block that did not land was written")
        idle = [p for p in range(PLACES) if p not in s.next_place and not (p in s.place and s.done and s.queries)]
        say(bool((side["ahead"][idle].contiguous().view(torch.uint8) == 0x7F).all()), f"card {r}: a place in `ahead` was written that is not this launch's")
        if s.queries and s.everywhere and r:
            count(f"card {r}, x not that of card 0", bits_differ(x[r], x[0]))
        for first in range(mine.start, mine.stop, 256):
            end = min(first + 256, mine.stop)
            e, here = t.rows(first, end), slice(first - mine.start, end - mine.start)
            count(f"card {r}, partial sum", far(side["partial"][here].to(device), e.partial, e.partial_room))
            if s.block:
                count(f"card {r}, completed block", far(side["block"][here].to(device), e.block, e.block_room))
            if s.tap is not None:
                count(f"card {r}, sum of features", far(side["feature_sum"][here].to(device), e.feature_sum, e.feature_sum_room))
            if s.next:
                want, got = t.later(first, end, e.block), side["ahead"][list(s.next_place)][:, here].to(device).double()
                error = (got - want).abs()
                count(f"card {r}, weights for later queries", int((~(error <= 2e-5 * (1 + want[..., :1].abs()))).sum()))
                b.later_off = max(b.later_off, float(error.max()))
            if s.queries:
                got = x[0][:, first:end] if s.everywhere else x[r][:, here]
                count(f"rows of card {r}, x", far(got, e.x, e.x_room))
                count("not the truth rounded once", int((ordered(got) != ordered(e.x.half())).sum()))
    b.inexact = off.pop("not the truth rounded once", 0) / max(1, s.rows * H * s.queries)
    return wrong + [f"{what}: {n} numbers wrong" for what, n in off.items() if n]
