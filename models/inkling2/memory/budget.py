# SPDX-License-Identifier: Apache-2.0
"""What lies on every card, in bytes, and how many tokens of conversation fit beside it. Pure arithmetic: nothing here touches a card.

    python -m models.inkling2.memory.budget            the table of the builds that were weighed

Sizes come from shape.py, the seat (seat.py) and the kernels' own rules; caching/tests/test_inkling2_store_budget.py holds them against the packed files and the compiled libraries.
MEASURED figures are from caching/inkling2_store/measure on V100s, 2026-12-25.
"""
from __future__ import annotations

import enum
from dataclasses import dataclass

from models.inkling2 import shape as s
from models.inkling2.memory import seat as m

MIB, GB = 1 << 20, 1e9
CARD = 34_072_559_616  # bytes the driver has for programs (MEASURED)
STACK = 256  # bytes a thread, asked for with cudaDeviceSetLimit before the first launch; no kernel of ours needs more than 224 (READ in the compiled libraries)
CONTEXT = 201_000_000  # a program on the card before it asks for anything (MEASURED: 191.4 MiB; 311.4 with the driver's own 1,024 bytes of stack for every thread the card can hold)
PINNED = 2 * MIB  # for each GiB of pinned host memory, on every card, whichever card it was pinned for (MEASURED)
GRAPHS = 30 * MIB  # recorded graphs and code: 1.0 MiB for one of 130 launches, 14 MiB for 136 of 10 (MEASURED); one graph of writing and some 140 pieces of reading (ESTIMATE)
SMALL_HEAD = 66_800_000  # the copy of two bits a weight that ranks the tokens, and a few numbers a token (drafting/kernels/inkling2_rank)
SMALL = 1_000_000  # a layer's constants in the kernels' own order: taps, norms, queries, bias tables, scales (ESTIMATE from their headers: 0.6 to 0.9 MB)
ROUND = 8 * MIB  # buffers of a round and the kernels' work rooms (DESIGN.md 3.3: 2.3 MB; the rooms: ESTIMATE)
MARKS = 3  # places for a mark on a card: two on their way to host memory, one on its way into a seat
F16, F32 = 2, 4


class Bits(enum.IntEnum):
    """Of a dense weight, DENSE's formats: 16 keeps all of a BF16 number, 12 all but 1 in 10,000, 8 has a factor for 32 neighbours."""

    SIXTEEN = 16
    TWELVE = 12
    EIGHT = 8


@dataclass(frozen=True)
class Build:
    first: tuple[int, ...] = s.WHOLE  # the first layer of each stage
    dense: Bits = Bits.SIXTEEN  # wide and out of the 48 layers
    head: Bits = Bits.SIXTEEN
    drafter: Bits = Bits.SIXTEEN  # its five layers; its Markov head stays FP16
    far: Bits = Bits.SIXTEEN  # keys and values of the layers that see everything: FP16, or 8 (include/inkling2_kv8.h); the drafter's own always lie in 8
    table_on_last: bool = True  # the embedding table a second time, on the last stage for the drafter's first row; otherwise that row comes from host memory
    seats: int = 8
    chunk: int = s.CHUNKS[0]
    overlay: bool = True  # reading: buffers of the attention half lie in the experts' work memory, which is empty then
    ram: int = 40  # GiB of host memory pinned for kept chats

    def __post_init__(self) -> None:
        if list(self.first) != sorted(set(self.first)) or self.first[0] or self.first[-1] >= s.LAYERS or self.seats < 1 or self.chunk not in s.CHUNKS or self.ram < 0 or self.far is Bits.TWELVE:
            raise ValueError(f"not a build: {self}")

    @property
    def stages(self) -> range:
        return range(len(self.first))

    def layers(self, stage: int) -> range:
        return range(self.first[stage], self.first[stage + 1] if stage + 1 < len(self.first) else s.LAYERS)

    def is_last(self, stage: int) -> bool:
        return stage == len(self.first) - 1

    def seat(self, stage: int) -> m.Seat:
        return m.seat(self.layers(stage), self.is_last(stage), self.far is Bits.EIGHT)

    @property
    def rows(self) -> m.Rows:
        return m.Rows.of(self.seat(i) for i in self.stages)


def matrix(rows: tuple[int, ...], k: int, bits: int) -> int:
    """A dense matrix in DENSE's order: groups of rows in whole tiles of 32, for up to 9 bits a factor for 32 inputs, for all a factor a row."""
    tiles = sum(-(-r // 32) for r in rows)
    factors = tiles * 8 * ((k // 256 + 3) // 4) * 128 if bits <= 9 else 0
    return tiles * (k // 32) * bits * 128 + factors + tiles * 32 * F32


def wide_groups(layer: int) -> tuple[int, ...]:
    return tuple(g.stop - g.start for g in s.Wide(layer).groups)


def layer_bytes(layer: int, dense: Bits) -> int:
    """Everything of one layer on one card but its experts."""
    return matrix(wide_groups(layer), s.HIDDEN, dense) + matrix((s.HIDDEN,), s.Q, dense) + s.EXPERTS * s.HIDDEN * F16 + SMALL


def drafter_bytes(bits: int) -> int:
    """pack/DRAFT.md: five layers, the Markov head, the constants."""
    layer = (matrix((256, 256), s.HIDDEN, bits) + matrix((s.Q, 256, 256), s.HIDDEN, bits) + matrix((s.HIDDEN,), s.Q, bits) + matrix((2 * 4608,), s.HIDDEN, bits) + matrix((s.HIDDEN,), 4608, bits))
    markov = (s.HEAD_ROWS * 256 + s.VOCAB * 256 + 768 * (512 + 2 * s.HIDDEN)) * F16
    return 5 * layer + markov + 700_000


def experts_work(rows: int) -> int:
    """inkling2_read_experts_bytes (prefill/kernels/inkling2_read_experts/work.h)."""
    routes, words = s.PICKS * rows, rows // 32
    tiles = routes // 48 + min(routes, s.EXPERTS)
    strips = 12  # of 384 columns: into so many parts a row's sum is divided
    parts = (s.EXPERTS * words * 4, s.EXPERTS * words * 2, s.EXPERTS * 4, routes * 4, tiles * 16, 4, routes * s.INNER_CARD * F16, routes * s.HIDDEN * F16, tiles * 4, rows * strips * 4)
    return sum(-(-p // 256) * 256 for p in parts)


def reading_bytes(build: Build, stage: int) -> int:
    """A chunk's buffers (DESIGN.md 5 and the headers of the three kernels of reading)."""
    n, own, row = build.chunk, build.chunk // s.CARDS, s.HIDDEN * F16
    layers = build.layers(stage)
    before = sum(f < layers.start for f in s.FEATURE_LAYERS)  # features that come with the state
    after = sum(f < layers.stop for f in s.FEATURE_LAYERS) + build.is_last(stage)
    come, most = (s.blocks_done(layers.start), s.blocks_done(layers.stop)) if stage else (0, s.blocks_done(layers.stop))
    state = own * (2 * row + most * row + 2 * row + after * row) + own * 6 * 48  # partial and feature sum in FP32, blocks, raw features of the last rows
    landing = 0 if stage == 0 else own * row * (1 + come + 1 + before)
    always = n * row + n * row + n * s.PICKS * 8  # x, part, picks and weights
    attention = 2 * n * row + n * s.WIDE_OUT * F16 + n * s.Q * F16 + m.LINES * (1056 + n + 32) * s.HEAD * F16 + 80 * 2 * 33_792  # x_k and x_v, wide's and attention's results, the line of keys, parts
    if build.dense is not Bits.SIXTEEN:
        attention += max(s.Wide(layer).rows for layer in layers) * row + s.HIDDEN * s.Q * F16  # the layer's dense weights opened into FP16
    experts = experts_work(n)
    return state + landing + always + (max(attention, experts) if build.overlay else attention + experts)


def card(build: Build, stage: int) -> dict[str, int]:
    """Name and bytes of everything on one card of a stage, but the keys and values of the layers that see everything."""
    layers, seat = build.layers(stage), build.seat(stage)
    last = build.is_last(stage)
    return {
        "process": CONTEXT + GRAPHS + build.ram * PINNED,
        "experts": len(layers) * s.ExpertPack().bytes,
        "dense": sum(layer_bytes(layer, build.dense) for layer in layers),
        "table": s.VOCAB * s.HIDDEN // s.CARDS * F16 if stage == 0 or (last and build.table_on_last) else 0,
        "head": matrix((s.HEAD_ROWS,), s.HIDDEN, build.head) + SMALL_HEAD if last else 0,
        "drafter": drafter_bytes(build.drafter) if last else 0,
        "round": ROUND,
        "reading": reading_bytes(build, stage),
        "seats": build.seats * (seat.fixed_bytes + (6 * 8 * s.HIDDEN * F16 if last else 0)),  # rings and histories; on the last stage the drafter's store of 8 rows
        "marks": MARKS * seat.mark_bytes,
    }


def left(build: Build, stage: int) -> int:
    """Bytes for keys and values that see everything; negative: so many are missing."""
    return CARD - sum(card(build, stage).values())


def rows(build: Build, stage: int) -> int:
    """How many rows fit on a card of this stage."""
    return max(0, left(build, stage) // sum(line.piece for line in build.seat(stage).lines))


def tokens(build: Build, chats: int = 1) -> int:
    """That surely fit in `chats` conversations of any lengths together: the stage with the least room decides, and each may leave its last row almost empty."""
    return build.rows.places(max(0, min(rows(build, stage) for stage in build.stages) - (chats - 1)))


def table() -> str:
    out = []
    for first in ((0, 16, 32), (0, 17, 33), (0, 17, 32), (0, 16, 33)):
        for name, b in (
            ("all 16 bits, table on C too", Build(first)),
            ("all 16 bits, table on A only", Build(first, table_on_last=False)),
            ("dense and head 12 bits, table on A only", Build(first, Bits.TWELVE, Bits.TWELVE, table_on_last=False)),
            ("dense, head and drafter 8 bits, table on A only", Build(first, Bits.EIGHT, Bits.EIGHT, Bits.EIGHT, table_on_last=False)),
            ("all 16 bits, far keys and values 8 bits", Build(first, far=Bits.EIGHT)),
        ):
            layers = "+".join(str(len(b.layers(i))) for i in b.stages)
            free = " ".join(f"{left(b, i) / GB:6.2f}" for i in b.stages)
            each = " ".join(f"{b.rows.places(rows(b, i)):>9,}" for i in b.stages)
            out.append(f"{layers}  {name:<48} left a card, GB: {free}   tokens by stage: {each}   all: {tokens(b):>9,}")
    return "\n".join(out)


if __name__ == "__main__":
    print(table())
    print()
    for stage, letter in enumerate("ABC"):
        print(letter, {k: round(v / GB, 3) for k, v in card(Build(), stage).items()}, "left", round(left(Build(), stage) / GB, 3))
