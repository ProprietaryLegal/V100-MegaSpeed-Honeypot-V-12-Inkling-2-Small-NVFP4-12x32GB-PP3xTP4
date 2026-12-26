# SPDX-License-Identifier: Apache-2.0
"""Does a start fit on its cards? Reckoned before a byte of weights is read: a start that does not fit would otherwise say so when the weights stand, after three minutes on twelve cards.

A card's memory, when everything stands:

    the process itself: context, code, recorded graphs; and pages for the host memory it has pinned    PROCESS, budget.PINNED: MEASURED
    the files of its layers                                                                            the packs' own list
    beside them the engine's buffers, reading's work rooms, what kernels keep in a form of their own   `beside`: the sizes the code asks for
    what torch holds and nobody uses: the ends of its segments                                         KEPT: MEASURED, and played after torch's own rules
    the conversations: the store of kept chats with seats, places for marks and rows, or the engine's    product.py, `chats`

tests/test_house_fits.py holds it against what was free in the runs on twelve cards and on one board. Every start says at its end what is free, below what was reckoned.
"""
from __future__ import annotations

from dataclasses import dataclass

from models.inkling2 import shape as s
from models.inkling2.engine import reading, writing
from models.inkling2.engine.bits import DenseBits
from models.inkling2.engine.cards import Plan
from models.inkling2.memory import budget

LEAST = 150_000_000  # bytes that are to be left on every card
PROCESS = 455_000_000  # MEASURED 2026-12-26: 0.436 to 0.458 GB in four runs, the pages for pinned memory not counted. More than budget.CONTEXT: the code of every kernel is in it
KEPT = 60_000_000  # MEASURED, a stage: 46 MB on board P of development run 1, 64 on board X
KEPT_LAST, KEPT_PLAIN_HEAD = 240_000_000, 460_000_000  # stage C, where the drafter's and the head's matrices are made on the card: MEASURED, 240 MB on board Y of development run 2 with the head in two steps, 454 of development run 1 with a plain one
ROOMS = 20_000_000  # READ in the libraries: work rooms and flags that every stage has once
TABLES = 450_000  # READ there, a layer: of the attention, its two settles, reading's moves
OWN_BITS = 4  # of the drafter's own matrices, whatever the pack and the others have (drafting/kernels/inkling2_draft/few.py)
F16 = 2


@dataclass(frozen=True)
class Beside:
    """Bytes on one card of a stage beside its files and the conversations."""

    buffers: int  # the engine's, for a round and the largest chunk
    made: int = 0  # the layers' two matrices in the kernels' form, made out of a pack that has them plain
    gone: int = 0  # the plain ones, which go when all of those stand, and the plain head
    rest: int = 0


@dataclass(frozen=True)
class Device:
    """What a start takes of one device, in bytes."""

    packs: int
    beside: tuple[Beside, ...]  # for every card of every stage that it plays
    chats: int  # conversations, the store's or the engine's
    row: int  # of the store of kept chats: what one row more would take
    process: int

    @property
    def standing(self) -> int:
        """Beside packs and chats, when everything stands."""
        return sum(one.buffers + one.made - one.gone + one.rest for one in self.beside)

    @property
    def left(self) -> int:
        """What nobody needs of a V100 when everything stands. Negative: so many are missing."""
        return budget.CARD - self.process - self.packs - self.chats - self.standing

    @property
    def least(self) -> int:
        """The same at the start's fullest moment: a stage's plain matrices go only when all its new ones stand."""
        making = sum(one.buffers for one in self.beside) + max(one.made for one in self.beside)
        return self.left - max(0, making - self.standing)


def opened_bytes(layer: int) -> int:
    """A layer's dense matrices in FP16, as they stay for reading. For a piece of more than 10 MB torch takes whole steps of 2 MB from the card."""
    return sum(-(-size >> 21) << 21 for size in (budget.matrix(budget.wide_groups(layer), s.HIDDEN, 16), budget.matrix((s.HIDDEN,), s.Q, 16)))


def buffers(largest: int) -> int:
    plan = Plan()
    writing.plan_round(plan)
    reading.plan_chunks(plan, largest)
    return plan.bytes


def beside(layers: range, dense: dict[int, int], bits: DenseBits, largest: int, seats: int, lists: bool, two_steps: bool, first: bool, last: bool,
           opened: bool = False) -> Beside:
    """Of a card of recorded boards. dense: bytes of each layer's file. opened: every layer's dense matrices stay opened for reading, else one finds room at a time."""
    made = gone = 0
    for layer in layers:
        plain = (s.Wide(layer).rows + s.Q) * s.HIDDEN * F16
        if dense[layer] >= plain:  # else they lie in the pack as the kernels read them
            made += budget.matrix(budget.wide_groups(layer), s.HIDDEN, bits.at(layer, "wide")) + budget.matrix((s.HIDDEN,), s.Q, bits.at(layer, "out"))
            gone += plain
    router = budget.matrix((s.EXPERTS,), s.HIDDEN, 8) if lists else s.EXPERTS * s.HIDDEN * F16
    rest = ROOMS + len(layers) * (router + TABLES) + budget.experts_work(largest)
    rest += sum(map(opened_bytes, layers)) if opened else budget.matrix(budget.wide_groups(s.GLOBAL_LAYERS[0]), s.HIDDEN, 16)
    if not first:  # what a chunk brings from the board before: completed blocks, features, the partial sum
        rest += (s.blocks_done(layers.start) + sum(layer < layers.start for layer in s.FEATURE_LAYERS) + 1) * largest // s.CARDS * s.HIDDEN * F16
    if not last:
        return Beside(buffers(largest), made, gone, rest + KEPT)
    rest += s.VOCAB * s.HIDDEN // s.CARDS * F16 + budget.matrix((s.HEAD_ROWS,), s.HIDDEN, bits.ends) + (budget.SMALL_HEAD + KEPT_LAST if two_steps else KEPT_PLAIN_HEAD)  # the table of words, the head
    rest += budget.drafter_bytes(OWN_BITS) + 5 * 512 * s.HIDDEN * F16 + seats * 6 * s.ROWS * s.HIDDEN * F16  # the drafter; its matrices for a text's rows, once more for reading; rows that wait
    return Beside(buffers(largest), made, gone + s.HEAD_ROWS * s.HIDDEN * F16, rest)
