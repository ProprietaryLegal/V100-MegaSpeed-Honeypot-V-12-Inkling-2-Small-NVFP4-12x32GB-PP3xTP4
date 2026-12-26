# SPDX-License-Identifier: Apache-2.0
"""Runs the launches of the attention half on real rows and says everything that is not as truth.py has it. An empty list is a right kernel.

    python check.py LIBRARY DENSE_LIBRARY KIT...      (kits made by kit.py; the same check on another machine)"""
from __future__ import annotations

import random
import sys
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

import torch

HERE = Path(__file__).resolve()
sys.path[:0] = [str(HERE.parents[3]), str(HERE.parent), str(HERE.parents[3] / "decode/kernels/inkling2_dense")]
import dense  # noqa: E402  the dense kernel's library: it prepares the matrices that both read
import truth  # noqa: E402
from bind import BIAS_ROWS, OLD_ROWS, PAST_ROWS, Library, ReadAttend, ReadContext, ReadMultiply  # noqa: E402
from kit import Kit, load  # noqa: E402

from models.inkling2 import shape as s  # noqa: E402
from models.inkling2.engine import kv8  # noqa: E402

SLOTS, SLOT = 3, 1  # places for conversations, and the one whose rows are read: nobody may touch the others
NOTHING, GUARD = 0x7F7F, 4096  # what lies in all memory before a kernel writes there (a NaN in FP16), and how many halves of it around every buffer
HALF = torch.float16


@dataclass(frozen=True)
class Case:
    rows: int  # of the graph
    start: int  # position of the chunk's first row
    live: int  # rows that exist
    blocks: int = 80
    cap: int = 8192  # a global layer's slot

    def __str__(self) -> str:
        return f"{self.rows} rows at {self.start}, {self.live} live, {self.blocks} blocks" + (f", slot of {self.cap}" if self.cap != 8192 else "")


class Memory:
    """Buffers with guards around them, all bytes 0x7f."""

    def __init__(self, device: torch.device) -> None:
        self.device, self.kept = device, {}

    def __call__(self, name: str, *shape: int) -> torch.Tensor:
        n = 1
        for d in shape:
            n *= d
        whole = torch.full((n + 2 * GUARD,), NOTHING, dtype=torch.int16, device=self.device)
        self.kept[name] = whole
        return whole[GUARD : GUARD + n].view(shape)

    def torn(self) -> list[str]:
        return [f"{n}: something was written outside" for n, w in self.kept.items() if not bool((w[:GUARD] == NOTHING).all() and (w[-GUARD:] == NOTHING).all())]


def apart(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Relative error a row, NaN counted as infinite."""
    return ((a.double() - b.double()).norm(dim=-1) / b.double().norm(dim=-1)).nan_to_num(torch.inf)


def same(a: torch.Tensor, b: torch.Tensor) -> bool:
    return bool((a.view(torch.int16) == b.view(torch.int16)).all())


class Slot:
    """A layer's keys and values as they lie in a conversation's memory: FP16 [2: K, V][2 heads][places][128], or in 8 bits [2][2][places / 8][1152 bytes]."""

    def __init__(self, raw: torch.Tensor, eight: bool) -> None:
        self.raw, self.eight = raw, eight

    @staticmethod
    def shape(places: int, eight: bool) -> tuple[int, int]:
        """Of a run, in units of two bytes."""
        return (places // kv8.PLACES, kv8.SLAB // 2) if eight else (places, s.HEAD)

    def rows(self) -> torch.Tensor:
        """[2][2][places][..]: what belongs to each place."""
        return kv8.rows(self.raw.contiguous().view(torch.uint8)).contiguous().view(torch.int16) if self.eight else self.raw

    def read(self) -> torch.Tensor:
        """FP16 [2][2][places][128]."""
        return kv8.decode(self.rows().view(torch.uint8)) if self.eight else self.raw.view(HALF)

    def write(self, places: torch.Tensor, exact: torch.Tensor) -> None:
        now = self.rows().clone()
        now[:, :, places] = self.rounded(exact)
        self.raw[:] = kv8.slabs(now.view(torch.uint8)).contiguous().view(torch.int16) if self.eight else now

    def rounded(self, exact: torch.Tensor) -> torch.Tensor:
        return kv8.encode(exact).contiguous().view(torch.int16) if self.eight else exact.half().view(torch.int16)

    def once(self, exact: torch.Tensor) -> torch.Tensor:
        """The numbers after this form's rounding, and no other."""
        return kv8.decode(kv8.encode(exact)) if self.eight else exact.half()

    def room(self, exact: torch.Tensor, room: torch.Tensor) -> torch.Tensor:
        """The most by which numbers may be off that were off by `room` (FP16's rounding counted) when they came here: in 8 bits what the form moves them by comes on top, and a group's step grows
        with what its two ends are off."""
        if not self.eight:
            return room
        ends = room.unflatten(-1, (kv8.CHANNELS // kv8.GROUP, kv8.GROUP)).amax(-1, keepdim=True)
        return room + kv8.most(exact) + (2 * ends * (0.501 / kv8.STEPS + 2**-11)).expand(*ends.shape[:-1], kv8.GROUP).flatten(-2)

    def wrong(self, got: torch.Tensor, exact: torch.Tensor) -> str | None:
        """Numbers [2 heads][rows][128] that were rounded more than once, or otherwise than this form says."""
        if not bool(got.isfinite().all()):  # no comparison below holds for a number that is none
            head, row, channel = (int(i) for i in (~got.isfinite()).nonzero()[0])
            return f"row {row} head {head} channel {channel} is {float(got[head, row, channel])}"
        once = self.once(exact)
        mine, alone = apart(got, exact), apart(once, exact)
        if self.eight:
            # A group's scale is made from FP32 numbers. Where the exact one lies in the middle between two FP16 numbers they may fall on its other side (3 of 32,768 scales, MEASURED), and a
            # row's error is a few percent larger then, or smaller. So every number is held to the most that the form moves it, and all rows together to theirs.
            over = (got.double() - exact).abs() / kv8.most(exact)
            if bool((over > 1).any()):
                head, row, channel = (int(i) for i in (over == over.max()).nonzero()[0])
                return f"row {row} head {head} channel {channel} is {float(over.max()):.2f} times as far from the truth as the form allows"
            if float(mine.norm()) > 1.001 * float(alone.norm()) + 1e-9:
                return f"all rows together are {float(mine.norm() / alone.norm()):.4f} times as far from the truth as the form alone"
        elif bool((mine > 1.05 * alone + 1e-6).any()):
            head, row = divmod(int((mine - alone).argmax()), mine.shape[1])
            return f"row {row} head {head} is {float(mine[head, row]):.1e} from the truth, rounding alone {float(alone[head, row]):.1e}"
        return None


@dataclass(frozen=True)
class Given:
    """One layer's rows as the kernels get them: y for all tokens, and keys and values made from it, in FP64 and rounded."""

    kit: Kit
    y: torch.Tensor  # FP16 [tokens][3872]
    k: torch.Tensor  # FP64 [2][tokens][128]
    v: torch.Tensor
    lines: list[str] = field(default_factory=list)  # what a check wants to tell besides its verdict

    @property
    def far(self) -> bool:
        return s.is_global(self.kit.layer)

    def kv(self) -> torch.Tensor:
        return torch.stack([self.k, self.v]).half()  # [2: K, V][2][tokens][128]

    def raw(self) -> torch.Tensor:
        return torch.cat([self.y[:, s.WIDE_AT[n] : s.WIDE_AT[n] + s.KV] for n in ("k", "v")], dim=1)  # [tokens][512]


def given(kit: Kit, times: int = 1) -> Given:
    """`times`: the text so often behind itself, for a long conversation."""
    y = truth.wide(kit.x, kit.dense, kit.layer).half().repeat(times, 1)
    return Given(kit, y, *truth.keys_values(y, kit.dense, kit.layer))


@dataclass
class Run:
    memory: Memory
    args: ReadAttend
    kept: dict[str, torch.Tensor]
    before: dict[str, torch.Tensor]
    places: tuple[torch.Tensor, torch.Tensor]  # keys and values, and history, of all conversations
    eight: bool  # the slot is in 8 bits

    def slot(self, before: bool = False) -> Slot:
        return Slot((self.before if before else self.kept)["slot"], self.eight)


def prepare(lib: Library, g: Given, c: Case) -> Run:
    """Memory of a conversation that has read `start` rows, and the chunk's own buffers."""
    device, end = g.y.device, c.start + c.live
    stream = torch.cuda.current_stream(device).cuda_stream
    m = Memory(device)
    places, eight = c.cap if g.far else s.RING, g.far and lib.eight
    slots, histories = m("slot", SLOTS, 2, 2, *Slot.shape(places, eight)), m("history", SLOTS, s.HISTORY, 2 * s.KV)
    b = {
        "head": torch.tensor([7, SLOT, c.start, c.live] + [0] * 8, dtype=torch.int32, device=device),
        "y": m("y", c.rows, s.WIDE_OUT),
        "bias": m("bias", BIAS_ROWS, s.REL),
        "slot": slots[SLOT],
        "history": histories[SLOT],
        "work": m("work", lib.work_bytes(c.rows) // 2),
        "parts": m("parts", lib.parts_bytes(c.blocks) // 2),
        "out": m("out", c.rows, s.Q),
    }
    y = b["y"].view(HALF)
    y[:] = g.y[max(0, end - 1)]  # padding: some row that must not count
    y[: c.live] = g.y[c.start : end]
    old = torch.arange(0 if g.far else max(0, c.start - s.RING), c.start, device=device)
    Slot(b["slot"], eight).write(old % places, torch.stack([g.k, g.v])[:, :, old])
    old = torch.arange(max(0, c.start - s.HISTORY), c.start, device=device)
    b["history"].view(HALF)[old % s.HISTORY] = g.raw()[old]
    d = g.kit.dense
    lib.bias(d["rel_proj"].data_ptr(), b["bias"].data_ptr(), stream)
    given_ = {n: d[n].data_ptr() for n in ("k_taps", "v_taps", "q_scale", "r_scale")}
    first = {n: t.data_ptr() for n, t in (b | {"slot": slots, "history": histories}).items()}
    args = ReadAttend(rows=c.rows, cap=c.cap if g.far else 0, blocks=c.blocks, slot_bytes=slots.stride(0) * 2, history_bytes=histories.stride(0) * 2, **given_, **first)
    return Run(m, args, b, {n: b[n].clone() for n in ("y", "slot", "history", "head")}, (slots, histories), eight)


def keys_right(run: Run, g: Given, c: Case) -> Iterator[str]:
    """After the first launch: the chunk's keys and values are the truth's, rounded once; what stood before them still stands."""
    want, end = torch.stack([g.k, g.v])[:, :, c.start : c.start + c.live], c.start + c.live
    if g.far:
        slot = run.slot()
        got = slot.read()[:, :, c.start : end]
        if not same(slot.rows()[:, :, : c.start], run.slot(before=True).rows()[:, :, : c.start]):
            yield "the first launch changed older keys"
    else:
        work = run.kept["work"].view(2, 2, -1, s.HEAD)
        got, old = work.view(HALF)[:, :, OLD_ROWS : OLD_ROWS + c.live], min(OLD_ROWS, c.start)
        if not same(work[:, :, OLD_ROWS - old : OLD_ROWS], g.kv()[:, :, c.start - old : c.start]):
            yield "the window before the chunk is not what the ring held"
        for name, rest in (("before the conversation", work[:, :, : OLD_ROWS - old]), ("after the last row", work[:, :, OLD_ROWS + c.live :])):
            if bool(rest.any()):
                yield f"the work area is not zero {name}"
        if work.shape[2] != OLD_ROWS + c.rows + PAST_ROWS:
            yield "the work area has another size"
    for kind in range(2):
        if said := run.slot().wrong(got[kind], want[kind]):
            yield f"{'KV'[kind]}: {said}"


def output_right(run: Run, g: Given, c: Case, rows: torch.Tensor, most: float) -> Iterator[str]:
    """After the last launch: the gated output of `rows` of the chunk, from the keys and values the kernel wrote; and nothing in the padding."""
    out, end = run.kept["out"], c.start + c.live
    if g.far:
        k, v = run.slot().read()[:, :, :end].double()
        first = 0
    else:
        first = max(0, c.start - OLD_ROWS)
        k, v = run.kept["work"].view(2, 2, -1, s.HEAD).view(HALF)[:, :, OLD_ROWS - (c.start - first) : OLD_ROWS + c.live].double()
    at = c.start + rows
    want = truth.attention(truth.queries(run.before["y"].view(HALF)[rows], g.kit.dense, g.kit.layer, at), k, v, g.kit.dense, g.kit.layer, first).view(len(rows), s.HEADS_CARD, s.HEAD)
    error = apart(out.view(HALF)[rows].view_as(want), want)
    whole = apart(out.view(HALF)[rows], want.flatten(1))
    run.kept["error"] = whole
    if bool((whole > most).any()):
        row, head = divmod(int(error.argmax()), s.HEADS_CARD)
        yield f"output: {int((whole > most).sum())} of {len(rows)} rows are more than {most:.1e} from the truth, the worst {float(whole.max()):.1e}; row {int(rows[row])} head {head} {float(error.max()):.1e}"
    if not bool((out[c.live :] == NOTHING).all()):
        yield "the output's padding was written"


def memory_right(run: Run, g: Given, c: Case) -> Iterator[str]:
    """After the last launch: ring, slot and history hold the last rows at their places, and nothing else has moved."""
    device, end = g.y.device, c.start + c.live
    history = run.before["history"].clone()
    new = torch.arange(max(c.start, end - s.HISTORY), end, device=device)
    history[new % s.HISTORY] = run.before["y"][:, torch.cat([torch.arange(s.WIDE_AT[n], s.WIDE_AT[n] + s.KV, device=device) for n in ("k", "v")])][new - c.start]
    if not same(history, run.kept["history"]):
        yield "the convolutions' history is not the last 32 rows"
    slot = run.before["slot"].clone()
    if g.far:
        reach = min(c.cap, c.start + c.rows + 32)
        if not same(run.slot(before=True).rows()[:, :, reach:], run.slot().rows()[:, :, reach:]):
            yield "the slot was written behind the chunk"
    else:
        new = torch.arange(max(c.start, end - s.RING), end, device=device)
        slot[:, :, new % s.RING] = run.kept["work"].view(2, 2, -1, s.HEAD)[:, :, OLD_ROWS + new - c.start]
        if not same(slot, run.kept["slot"]):
            yield "the ring is not the last 1088 rows"
    for name in ("y", "head"):
        if not same(run.kept[name], run.before[name]):
            yield f"{name} was written"
    others = [k for k in range(SLOTS) if k != SLOT]
    if not all(bool((all_[others] == NOTHING).all()) for all_ in run.places):
        yield "another conversation's memory was written"
    yield from run.memory.torn()


def chunk(lib: Library, g: Given, c: Case, sample: int = 0) -> tuple[list[str], torch.Tensor]:
    """What is wrong with one chunk, and the relative error of each row of its output that was looked at. No row may be further from the truth than three
    tenths of what half of the rows of the maker's own BF16 run are."""
    most = 0.3 * float(g.kit.noise["att_gated"].median())
    run, stream = prepare(lib, g, c), torch.cuda.current_stream(g.y.device).cuda_stream
    lib.launch("kv", run.args, stream)
    said = list(keys_right(run, g, c))
    lib.launch("attend", run.args, stream)
    lib.launch("finish", run.args, stream)
    torch.cuda.synchronize(g.y.device)
    rows = torch.arange(c.live, device=g.y.device)
    if sample and sample < c.live:
        rows = torch.unique(torch.linspace(0, c.live - 1, sample, device=g.y.device).long())
    said += [*output_right(run, g, c, rows, most), *memory_right(run, g, c)]
    return said, run.kept["error"]


@dataclass(frozen=True)
class Weights:
    """The two matrices of a layer as the multiplies read them, and their rows for the truth."""

    wide: dense.Matrix
    out: dense.Matrix

    @classmethod
    def of(cls, lib: dense.Library, kit: Kit) -> Weights:
        w = s.Wide(kit.layer)
        groups = tuple(g.stop - g.start for g in w.groups)
        return cls(dense.Matrix.of(lib, kit.dense["wide"], groups, 16), dense.Matrix.of(lib, kit.dense["out"], (s.HIDDEN, 0, 0), 16))


def multiply(lib: Library, m: dense.Matrix, xs: tuple[torch.Tensor, ...], y: list[torch.Tensor], columns: tuple[int, int, int], head: torch.Tensor, last: int = 0) -> None:
    """y: the four quarters of the rows, each [rows / 4][ld]."""
    xs = xs * 3 if len(xs) == 1 else xs
    a = ReadMultiply(head=head.data_ptr(), matrix=m.data.data_ptr(), k=m.shape.k, rows=xs[0].shape[0], ld=y[0].shape[1], last=last)
    a.x[:], a.y[:], a.group[:], a.column[:] = [x.data_ptr() for x in xs], [q.data_ptr() for q in y], list(m.shape.rows), columns
    lib.multiply(a, torch.cuda.current_stream(head.device).cuda_stream)


WIDE_COLUMNS = (s.WIDE_AT["q"], s.WIDE_AT["k"], s.WIDE_AT["v"])


def product_right(name: str, got: torch.Tensor, want: torch.Tensor) -> Iterator[str]:
    """FP16 rows against FP64: no worse than the truth rounded once, and a tenth."""
    mine, once = apart(got, want), apart(want.half(), want)
    if not bool((mine <= 1.1 * once + 1e-6).all()):
        row = int((mine - once).nan_to_num(nan=torch.inf).argmax())
        wrong = int((~(mine <= 1.1 * once + 1e-6)).sum())
        yield f"{name}: {wrong} of {len(mine)} rows wrong, row {row} is {float(mine[row]):.1e} from the truth, rounding alone {float(once[row]):.1e}"


def within(name: str, got: torch.Tensor, want: torch.Tensor, room: torch.Tensor) -> Iterator[str]:
    """FP16 numbers [heads][rows][128] against FP64 where the way there rounds twice. No number is further off than both roundings can make it (room), whichever way a tie falls; and all together are
    no further off than roundings are that know nothing of each other: one is .58 of its most in the root mean square."""
    off = (got.double() - want).abs()
    wrong = ~(off <= 1.02 * room + 1e-9)
    if bool(wrong.any()):
        head, row, channel = first = tuple(int(i) for i in wrong.nonzero()[0])
        yield (f"{name}: {int(wrong.sum())} numbers too far off, up to {float((off / room).max()):.2f} times what is allowed, first head {head} row {row} channel {channel}: "
               f"{float(got[first]):.5f} for {float(want[first]):.5f}, allowed {float(room[first]):.1e}")
    elif float(off.norm()) > 0.7 * float(room.norm()):
        yield f"{name}: all numbers together are {float(off.norm() / room.norm()):.2f} of the most that two roundings can do"


def multiplies(lib: Library, g: Given, w: Weights, c: Case) -> list[str]:
    """Both multiplies on the case's rows: wide on real inputs, out on real outputs of the attention (the truth's, rounded)."""
    device, said = g.y.device, []
    head = torch.tensor([7, 0, c.start, c.live] + [0] * 8, dtype=torch.int32, device=device)
    here = slice(c.start, c.start + c.live)
    memory = Memory(device)
    x = memory("x", len(g.kit.x), c.rows, s.HIDDEN)
    x.view(HALF)[:, : c.live] = g.kit.x[:, here]
    y = [memory(f"y{q}", c.rows // 4, s.WIDE_OUT) for q in range(4)]  # four separate places, as when each belongs to another card
    multiply(lib, w.wide, tuple(x.view(HALF)), y, WIDE_COLUMNS, head)
    want = truth.wide(g.kit.x[:, here], g.kit.dense, g.kit.layer)
    got = torch.cat(y).view(HALF)[: c.live]
    for name in s.WIDE_AT:
        part = truth.part(want, name)
        if bool((part != 0).any()):
            said += product_right(f"wide, {name}", truth.part(got, name), part)
    for column, rows in zip(WIDE_COLUMNS, w.wide.shape.rows):
        if bool((got[:, column + rows : column + dense.padded(rows)] != 0).any()):
            said.append(f"wide: not zero from column {column + rows} to the end of its tile")
    gated = memory("gated", c.rows, s.Q)
    rows = torch.arange(c.start, c.start + c.live, device=device)
    some = rows[:: max(1, c.live // 256)]
    real = truth.attention(truth.queries(g.y[some], g.kit.dense, g.kit.layer, some), g.k[:, : c.start + c.live], g.v[:, : c.start + c.live], g.kit.dense, g.kit.layer)
    gated.view(HALF)[: c.live] = real.flatten(1).half()[torch.arange(c.live, device=device) % len(some)]
    part = [memory(f"part{q}", c.rows // 4, s.HIDDEN) for q in range(4)]
    multiply(lib, w.out, (gated.view(HALF),), part, (0, 0, 0), head)
    said += product_right("out", torch.cat(part).view(HALF)[: c.live], gated.view(HALF)[: c.live].double() @ g.kit.dense["out"].double().t())
    return said + memory.torn()


GRAPHS = (64, 256, 512, 1024, 2048, 4096)  # the sizes a chunk is recorded in


def every_length(lib: Library, g: Given, w: Weights) -> Iterator[str]:
    """Both multiplies in every graph with every number of 64s of live rows it has room for, the last 64 filled to a drawn row: the form of a launch's blocks goes with that number. Wide on the
    layer's inputs, out on its queries, which are as many and as large as the numbers it gets."""
    device, draw, queries = g.y.device, random.Random(1), g.y[: GRAPHS[-1], : s.Q]
    plans = (("wide", w.wide, g.kit.x[:, : GRAPHS[-1]], WIDE_COLUMNS, truth.wide(g.kit.x[:, : GRAPHS[-1]], g.kit.dense, g.kit.layer)),
             ("out", w.out, queries[None], (0, 0, 0), queries.double() @ g.kit.dense["out"].double().t()))
    for name, matrix, real, columns, want in plans:
        written = torch.cat([torch.arange(c, c + dense.padded(n), device=device) for c, n in zip(columns, matrix.shape.rows)])  # a local layer has nothing behind its keys and values
        for rows in GRAPHS:
            for live in (top - draw.randrange(64) for top in range(64, rows + 1, 64)):
                memory = Memory(device)
                x, y = memory("x", len(real), rows, real.shape[2]), [memory(f"y{q}", rows // 4, want.shape[1]) for q in range(4)]
                x.view(HALF)[:, :live] = real[:, :live]
                multiply(lib, matrix, tuple(x.view(HALF)), y, columns, torch.tensor([7, 0, 0, live] + [0] * 8, dtype=torch.int32, device=device))
                yield from product_right(f"{name}, {live} rows in a graph of {rows}", torch.cat(y).view(HALF)[:live, written], want[:live, written])
                yield from (f"{name}, {live} rows in a graph of {rows}: {torn}" for torn in memory.torn())


def drafter_context(lib: Library, dense_lib: dense.Library, x: torch.Tensor, context: torch.Tensor, k_norm: torch.Tensor, c: Case, far: bool) -> list[str]:
    """A drafter layer's keys and values of a chunk: the multiply with `D{i}.context` and the launch behind it. x FP16 [live][4608]."""
    device = x.device
    memory, m = Memory(device), dense.Matrix.of(dense_lib, context, (512, 0, 0), 16)
    head = torch.tensor([7, SLOT, c.start, c.live] + [0] * 8, dtype=torch.int32, device=device)
    tall = c.cap if far else s.RING
    padded, y, slots = memory("x", c.rows, s.HIDDEN), memory("y", c.rows, 512), memory("slot", SLOTS, 2, 2, *Slot.shape(tall, far))
    slot = Slot(slots[SLOT], far)  # what sees the whole text is kept in 8 bits, whichever form the global layers have
    padded.view(HALF)[: c.live] = x
    multiply(lib, m, (padded.view(HALF),), list(y.chunk(4)), (0, 0, 0), head, 0 if far else s.RING)
    lib.context(ReadContext(head.data_ptr(), y.data_ptr(), k_norm.data_ptr(), slots.data_ptr(), c.rows, c.cap if far else 0, slots.stride(0) * 2), torch.cuda.current_stream(device).cuda_stream)
    torch.cuda.synchronize(device)
    kept = torch.arange(0 if far else max(0, c.live - s.RING), c.live, device=device)
    places = (c.start + kept) % tall
    said, rows, got = [], slot.rows(), slot.read()[:, :, places]
    true = truth.drafter_keys_values(x[kept], context, k_norm, c.start + int(kept[0]))
    for part, name in enumerate("kv"):
        said += within(f"drafter's {name}", got[part], true.exact[part], slot.room(true.exact[part], true.room[part]))
    rest = torch.ones(tall, dtype=torch.bool, device=device)
    rest[places] = False
    if bool((rows[:, :, rest] != NOTHING).any()) or bool((slots[[k for k in range(SLOTS) if k != SLOT]] != NOTHING).any()):
        said.append("the drafter's memory was written elsewhere too")
    return said + memory.torn()


def whole_text(lib: Library, g: Given, w: Weights, sizes: list[int]) -> list[str]:
    """The five launches read a whole text from its first token, chunk by chunk, as the engine does; the maker's own numbers are the judge, and his BF16 run the line."""
    kit, device, said = g.kit, g.y.device, []
    stream = torch.cuda.current_stream(device).cuda_stream
    tokens, cap = kit.x.shape[1], 8192
    memory = Memory(device)
    eight = g.far and lib.eight
    slot, history = memory("slot", 2, 2, *Slot.shape(cap if g.far else s.RING, eight)), memory("history", s.HISTORY, 2 * s.KV)
    bias = memory("bias", BIAS_ROWS, s.REL)
    lib.bias(kit.dense["rel_proj"].data_ptr(), bias.data_ptr(), stream)
    gated_all, part_all, kv_all = [], [], []
    start = 0
    for rows in sizes:
        live = min(rows, tokens - start)
        b = {"head": torch.tensor([7, 0, start, live] + [0] * 8, dtype=torch.int32, device=device), "y": memory("y", rows, s.WIDE_OUT), "bias": bias, "slot": slot, "history": history,
             "work": memory("work", lib.work_bytes(rows) // 2), "parts": memory("parts", lib.parts_bytes(80) // 2), "out": memory("out", rows, s.Q)}
        x = memory("x", len(kit.x), rows, s.HIDDEN)
        x.view(HALF)[:, :live] = kit.x[:, start : start + live]
        part = memory("part", rows, s.HIDDEN)
        multiply(lib, w.wide, tuple(x.view(HALF)), list(b["y"].chunk(4)), WIDE_COLUMNS, b["head"])
        scales = {n: kit.dense[n].data_ptr() for n in ("k_taps", "v_taps", "q_scale", "r_scale")}
        args = ReadAttend(rows=rows, cap=cap if g.far else 0, blocks=80, **scales, **{n: t.data_ptr() for n, t in b.items()})
        for step in Library.STEPS:
            lib.launch(step, args, stream)
        multiply(lib, w.out, (b["out"].view(HALF),), list(part.chunk(4)), (0, 0, 0), b["head"])
        torch.cuda.synchronize(device)
        gated_all.append(b["out"].view(HALF)[:live].clone()), part_all.append(part.view(HALF)[:live].clone())
        kv_all.append((Slot(slot, eight).read()[:, :, start : start + live] if g.far else b["work"].view(2, 2, -1, s.HEAD).view(HALF)[:, :, OLD_ROWS : OLD_ROWS + live]).clone())
        start += live
        said += memory.torn()
    if start != tokens:
        raise ValueError(f"chunks {sizes} read {start} of {tokens} tokens")
    kv, noisy = torch.cat(kv_all, dim=2), kit.noise["rows"]
    found = {
        "k": (apart(kv[0].transpose(0, 1).flatten(1), kit.k.transpose(0, 1).flatten(1)), torch.arange(tokens, device=device)),
        "v": (apart(kv[1].transpose(0, 1).flatten(1), kit.v.transpose(0, 1).flatten(1)), torch.arange(tokens, device=device)),
        "att_gated": (apart(torch.cat(gated_all)[kit.rows], kit.gated), kit.rows),
        "att_out": (apart(torch.cat(part_all)[kit.rows], kit.part), kit.rows),
    }
    for name, (mine, rows) in found.items():
        both = torch.isin(noisy, rows)
        his, ours, who = kit.noise[name][both], mine[torch.searchsorted(rows, noisy[both])], "his BF16 run"
        if eight and name in ("k", "v"):  # what is kept has the form's own rounding on top
            true = getattr(kit, name).transpose(0, 1)[noisy[both]]
            his, who = his + apart(kv8.decode(kv8.encode(true)).flatten(1), true.flatten(1)), "his BF16 run and the rounding to 8 bits"
        line = f"{name}: ours {float(ours.median()):.1e} (worst {float(ours.max()):.1e}), {who} {float(his.median()):.1e} (worst {float(his.max()):.1e}) on the same {len(his)} rows"
        g.lines.append(line)
        if float(ours.median()) > (1.0 if eight else 0.3) * float(his.median()) or float(ours.max()) > float(his.max()) or not bool(mine.isfinite().all()):
            said.append(f"further from the maker's FP32 than allowed, {line}")
    return said


def far_cases(tokens: int) -> list[Case]:
    """In a long conversation, for a global layer: past the 8,192nd token the scores grow with the position, and the slot is full to its last place."""
    full = -(-tokens // 32) * 32
    return [Case(4096, tokens - 4096, 4096, cap=full), Case(4096, 8000, 4096, cap=full), Case(1024, 20001, 900, cap=full), Case(256, tokens - 131, 131, 48, full), Case(64, 30000, 64, 80, full)]


def cases(tokens: int) -> list[Case]:
    """The sizes of chunk, at the start of a conversation and inside it, whole and with padding, at odd positions, over many blocks and few."""
    last = tokens - 1024
    return [
        Case(4096, 0, 4096), Case(4096, tokens - 4096, 4096), Case(4096, 333, 3501), Case(1024, 0, 1024), Case(1024, last, 1024), Case(1024, 2047, 700),
        Case(256, 4096, 256), Case(256, 1000, 131), Case(256, 1, 256, 13), Case(64, 0, 64, 48), Case(64, 0, 1, 80), Case(64, 1023, 64, 48), Case(64, 4097, 17, 80), Case(64, 5000, 64, 1),
    ]


def main() -> int:
    lib, bad = Library(Path(sys.argv[1])), 0
    dense_lib = dense.Library(Path(sys.argv[2]))

    def tell(what: str, said: list[str]) -> None:
        nonlocal bad
        bad += bool(said)
        print(what, said or "right", flush=True)

    for name in sys.argv[3:]:
        kit = load(Path(name), torch.device("cuda"))
        g, w = given(kit), Weights.of(dense_lib, kit)
        at = f"layer {kit.layer} card {kit.r},"
        tokens = g.y.shape[0]
        for c in (Case(4096, tokens - 4096, 4096), Case(1024, 7, 900), Case(256, 1000, 256), Case(64, 4100, 64), Case(64, 0, 3)):
            tell(f"{at} multiplies, {c}:", multiplies(lib, g, w, c))
        for sizes in ([4096, 1024, 64], [1024] * 5 + [64], [64] * 81):
            g.lines.clear()
            said = whole_text(lib, g, w, sizes)
            tell(f"{at} whole text in {len(sizes)} chunks of {sizes[0]} ..: {'; '.join(g.lines)}:", said)
        for times in (1, 7) if s.is_global(kit.layer) else (1,):
            g = g if times == 1 else given(kit, times)
            for c in cases(tokens) if times == 1 else far_cases(g.y.shape[0]):
                said, error = chunk(lib, g, c, sample=512 if times == 1 else 64)
                tell(f"{at} {c}: rows' error median {float(error.median()):.1e} worst {float(error.max()):.1e}", said)
    return bad


if __name__ == "__main__":
    sys.exit(main())
