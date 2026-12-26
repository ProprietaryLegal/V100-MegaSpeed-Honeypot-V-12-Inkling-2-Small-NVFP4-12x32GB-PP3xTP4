# SPDX-License-Identifier: Apache-2.0
"""Inkling 2 Small as data: its sizes, how it lies on the cards, and every number that follows from them.

DESIGN.md says what the names mean. Whatever another file needs to know about a size it takes from here; the C side is
include/inkling2_abi.h, and tests/test_shape.py compares the two.
"""
from __future__ import annotations

from dataclasses import dataclass, field

HIDDEN = 4608
LAYERS = 48
HEADS, KEY_HEADS, HEAD = 48, 8, 128
REL, REACH = 16, 1024  # numbers a head's position state has; distances the position bias knows, also the local window
TAPS = 4
EXPERTS, PICKS, INNER = 384, 8, 2304
VOCAB, TOKENS = 201_024, 200_058  # rows of the tables; tokens that exist
BLOCK_LAYERS = 6
GLOBAL_LAYERS = (5, 11, 17, 23, 29, 35, 41, 47)
FEATURE_LAYERS = (5, 11, 17, 23, 29, 35, 41, 48)  # the partial sum before this layer; 48: the normed end
END_TOKEN = 200_006
CLIP_QK, CLIP_REL = 22.627416997969522, 8.0
TAU_FLOOR, TAU_ALPHA = 8192, 0.1
GATE_CAP, UP_CAP, ROUTE_SCALE, LOGIT_CAP = 4.0, 25.0, 8.0, 30.0
EPS = 1e-6

CARDS = 4  # of a board, tensor parallel
ROWS = 8  # of a round: one certain token and seven drafts
RING = 1088  # places of a local layer's keys: the window, a round, and room for rounds that run ahead
HISTORY = 32  # rows kept of what goes into a convolution
CHUNKS = (4096, 2048, 1024, 512, 256, 64)  # rows a chunk of reading is recorded for

HEADS_CARD, KEY_HEADS_CARD, INNER_CARD = HEADS // CARDS, KEY_HEADS // CARDS, INNER // CARDS
Q, KV, R = HEADS_CARD * HEAD, KEY_HEADS_CARD * HEAD, HEADS_CARD * REL
HEAD_ROWS = VOCAB // CARDS


def is_global(layer: int) -> bool:
    return layer in GLOBAL_LAYERS


def blocks_done(layer: int) -> int:
    """Completed blocks in the state that enters a layer (the embedding is the first, completed by layer 0's attention)."""
    return (layer + BLOCK_LAYERS - 1) // BLOCK_LAYERS


@dataclass(frozen=True)
class Wide:
    """Row ranges of one card's wide matrix; the three groups take the inputs x_q, x_k, x_v."""

    layer: int
    q: slice = field(init=False)
    gate: slice = field(init=False)
    r: slice = field(init=False)
    sink: slice = field(init=False)
    k: slice = field(init=False)
    k_dyn: slice = field(init=False)
    v: slice = field(init=False)
    v_dyn: slice = field(init=False)
    rows: int = field(init=False)
    groups: tuple[slice, slice, slice] = field(init=False)

    def __post_init__(self) -> None:
        dyn = KEY_HEADS_CARD * TAPS if is_global(self.layer) else 0
        at = 0
        for name, n in (("q", Q), ("gate", Q), ("r", R), ("sink", HEADS_CARD), ("k", KV), ("k_dyn", dyn), ("v", KV), ("v_dyn", dyn)):
            object.__setattr__(self, name, slice(at, at + n))
            at += n
        object.__setattr__(self, "rows", at)
        object.__setattr__(self, "groups", (slice(0, self.sink.stop), slice(self.k.start, self.k_dyn.stop), slice(self.v.start, self.v_dyn.stop)))


# Where the wide multiply puts its results, the same in local and global layers: every group fills whole tiles of 32, so that all of it is
# written and read 16 bytes at a time. What lies between a group's end and the next group is zero.
WIDE_OUT = 3872
WIDE_AT = {"q": 0, "gate": 1536, "r": 3072, "sink": 3264, "k": 3296, "k_dyn": 3552, "v": 3584, "v_dyn": 3840}
HEAD_OUT = 50_272  # the same for the head's quarter of the vocabulary


@dataclass(frozen=True)
class ExpertPack:
    """The four blocks of one layer's experts on one card: name, shape, first byte."""

    code13: tuple[int, ...] = (EXPERTS, 2 * INNER_CARD // 32, HIDDEN // 16, 32, 8)
    scale13: tuple[int, ...] = (EXPERTS, 2 * INNER_CARD // 32, HIDDEN // 16, 32)
    code2: tuple[int, ...] = (EXPERTS, HIDDEN // 32, INNER_CARD // 16, 32, 8)
    scale2: tuple[int, ...] = (EXPERTS, HIDDEN // 32, INNER_CARD // 16, 32)

    def places(self) -> dict[str, tuple[int, int]]:
        out, at = {}, 0
        for name in ("code13", "scale13", "code2", "scale2"):
            n = 1
            for d in getattr(self, name):
                n *= d
            out[name] = (at, n)
            at += n
        return out

    @property
    def bytes(self) -> int:
        return sum(n for _, n in self.places().values())


@dataclass(frozen=True)
class Cut:
    """Which layers each stage holds. `cards[s]` are the four devices of stage s in the order of their numbers r."""

    first: tuple[int, ...]  # first layer of each stage
    last: int  # one past the last layer
    cards: tuple[tuple[int, int, int, int], ...]

    def __post_init__(self) -> None:
        if len(self.first) != len(self.cards) or list(self.first) != sorted(set(self.first)) or self.first[-1] >= self.last:
            raise ValueError(f"not a cut: {self}")

    def layers(self, stage: int) -> range:
        return range(self.first[stage], self.first[stage + 1] if stage + 1 < len(self.first) else self.last)


WHOLE = (0, 17, 33)  # the store's budget, 2026-12-25: 990,000 tokens of conversations on the cards at 16 bits, 557,000 with (0, 16, 32)


def pack_name(layer: int, r: int, what: str) -> str:
    if what not in ("experts", "dense"):
        raise ValueError(what)
    return f"L{layer:02d}r{r}.{what}"
