# SPDX-License-Identifier: Apache-2.0
"""A stage's first and last launch (links/kernels/inkling2_hop) beside the other kernels of a round, and the pinned memory between the boards.

What the first settle of a stage finds ready besides its inputs, how the completed blocks score and the three rows before the round, comes from these launches; between
two boards the scores have been made by the last settle of the board before and travel with the state.

A board hands on only what it has made itself. The completed blocks and the features that it has taken from the board before lie in the machine's memory still, and the next board takes them there:
to write is what costs (a board writes 5.5 to 6.6 GB/s into that memory and reads 26.5). A round's place in both roads is written over only eight rounds later, when the last board has long ended it:
A begins round n when B has ended n - 4, and B when C has (FRAME.md, "how much may be under way").
"""
from __future__ import annotations

import ctypes as c
from dataclasses import dataclass
from pathlib import Path

import torch

from models.inkling2 import shape as s
from models.inkling2.engine.clib import Library
from models.inkling2.engine.kernels import Faults, Settle, distance, queue
from models.inkling2.engine.writing import AFTER_ATTENTION, Round, Site

STARTS, PLACES, ROUND_WORDS = 64, 8, 16  # places of the ring of starts and of a hand-off; int32 of an ink::Round
LINE = 128


def border(first: int) -> tuple[int, int, int]:
    """What travels to the board that begins with layer `first`: inputs of its first multiply, completed blocks, features."""
    return 3 if s.is_global(first) else 1, s.blocks_done(first + 1), sum(layer <= first for layer in s.FEATURE_LAYERS)


def lined(size: int, *, fill: int, device: torch.device | None = None) -> torch.Tensor:
    """Bytes that begin on a line of 128: on a card, or pinned."""
    room = torch.empty(size + LINE, dtype=torch.uint8, device=device) if device else torch.empty(size + LINE, dtype=torch.uint8, pin_memory=True)
    at = -room.data_ptr() % LINE
    return room[at : at + size].fill_(fill)


@dataclass(frozen=True)
class Road:
    """Between two boards: for each of the four cards the memory into which it writes and from which its partner reads: the machine's, pinned, or the partner's own."""

    places: tuple[torch.Tensor, ...]
    to: int  # the first layer of the board that takes from it, which says what lies where (`border`)

    def clear(self) -> None:
        for p in self.places:
            p.fill_(0xFF)

    def _place(self, r: int, step: int) -> torch.Tensor:
        return self.places[r].view(PLACES, -1)[step % PLACES]

    def kept(self, step: int) -> list[torch.Tensor]:
        """What the four cards have sent for a round, its flags too: for the stage behind at another time."""
        return [self._place(r, step).cpu().clone() for r in range(len(self.places))]

    def lay(self, step: int, sent: list[torch.Tensor]) -> None:
        for r, bytes_ in enumerate(sent):
            self._place(r, step).copy_(bytes_)


Sent = tuple[list[torch.Tensor], list[torch.Tensor] | None]  # what a stage leaves of a round for the one behind it: what it has sent itself, and what had been sent to it, where the rest lies


@dataclass(frozen=True)
class Known:
    """Stage C's records of its slots, struct InkNow [slots] on each card: a round of a chain that is not the one there arrives with live = 0."""

    now: tuple[torch.Tensor, ...]  # bytes [slots][80]


def living(slots: int) -> torch.Tensor:
    """Room for the host's words on which chain lives in each slot (`Hop.alive`), pinned; 0: nothing is known, every round lives."""
    return torch.zeros(slots + -slots % 4, dtype=torch.int32, pin_memory=True)


class Hop:
    """For the four cards of one stage that begins with layer `first`. `tables`: stage A, the embedding's four quarters by columns, where every card reads them."""

    def __init__(self, folder: Path, settle: Settle, faults: Faults, devices: tuple[torch.device, ...], first: int, tables: tuple[torch.Tensor, ...] = (), known: Known | None = None) -> None:
        self.lib, self.settle, self.faults, self.tables, self.known = Library(folder, "inkling2_hop", "inkling2_hop.h"), settle, faults, tables, known
        self.given = border(first)[1:] if first else (0, 0)  # completed blocks and features that come from the board before: they are not handed on
        self.counts = [torch.zeros(self.lib.bytes("inkling2_hop_counts_bytes"), dtype=torch.uint8, device=d) for d in devices]
        self.relay = [lined(self.lib.bytes("inkling2_hop_relay_bytes"), fill=0xFF, device=d) for d in devices]
        self.sent = [torch.zeros(1, dtype=torch.int32, device=d) for d in devices]  # in it the blocks of `send` count themselves
        self.starts = torch.full((STARTS, ROUND_WORDS), -1, dtype=torch.int32, pin_memory=True)
        self.before: Road | None = None  # where this stage's rounds come from
        self.older: Road | None = None  # and what the stage before has not handed on because it was only given it: the road that this one takes from
        self.behind: Road | None = None  # and where they go
        self.alive: torch.Tensor | None = None  # stage B: the host's words on which chain lives in each slot (`living`). A round of an older one that has not begun here is not carried out

    def road(self, to: int, there: tuple[torch.device, ...] | None = None) -> Road:
        """to: the first layer of the board that takes. there: its cards, where the sending cards can write straight into their memory (boards under one PCIe switch); None: through the machine's."""
        return Road(tuple(lined(self.lib.bytes("inkling2_hop_places_bytes"), fill=0xFF, device=d) for d in there or [None] * s.CARDS), to)

    def forget(self) -> None:
        """Everything as before the first round: the kernels' first launches have counted too."""
        self.starts.fill_(-1)
        for t in (*self.counts, *self.sent):
            t.zero_()
        for t in self.relay:
            t.fill_(0xFF)
        for road in (self.before, self.older, self.behind):
            if road:
                road.clear()
        if self.alive is not None:
            self.alive.zero_()

    def _first(self, c_: Site) -> c.Structure:
        rings = c_.slots.sum_history
        return self.lib.struct("InkFirst", history=rings[0, AFTER_ATTENTION], slot_bytes=distance(rings), before=self.settle.begins(c_)[2])

    def state(self, b: Round, scores: torch.Tensor, first: int) -> c.Structure:
        """The state that enters layer `first`, in these buffers."""
        asks, done, taps = border(first)
        return self.lib.struct("InkState", round=b.head, x=b.x, partial=b.partial, blocks=b.blocks, features=b.feature, scores=scores, asks=asks, done=done, taps=taps)

    def start(self, c_: Site) -> None:
        """Stage A: waits for the host's record, looks the tokens up."""
        b, r, (table, scores, _) = c_.round, c_.card.r, self.settle.begins(c_)
        self.lib.call("inkling2_start", queue(c_), self.lib.struct(
            "InkStart", ring=self.starts, counts=self.counts[r], round=b.head, table=list(self.tables), norm=c_.dense.attn_norm[0], settle=table, blocks=b.blocks, x=b.x, scores=scores,
            first=self._first(c_), status=self.faults.word(c_, "hop"), limit=self.faults.patience))

    def take(self, c_: Site) -> None:
        """Stages B and C: waits for the board before."""
        r = c_.card.r
        now, stride = (self.known.now[r], self.known.now[r].stride(0) // 4) if self.known else (None, 0)
        asks, done, taps = border(self.older.to) if self.older else (0, 0, 0)
        self.lib.call("inkling2_take", queue(c_), self.lib.struct(
            "InkTake", state=self.state(c_.round, self.settle.begins(c_)[1], c_.layer), card=r, places=self.before.places[r], older=self.older.places[r] if self.older else None, older_asks=asks,
            older_done=done, older_taps=taps, relay=list(self.relay), counts=self.counts[r], now=now, now_stride=stride, alive=self.alive, slots=len(self.alive) if self.alive is not None else 0,
            first=self._first(c_), status=self.faults.word(c_, "hop"), limit=self.faults.patience))

    def send(self, c_: Site) -> None:
        """Stages A and B, behind the last layer."""
        self.send_from(c_, c_.round, self.settle.begins(c_)[1], self.behind, self.given)

    def send_from(self, c_: Site, b: Round, scores: torch.Tensor, road: Road, given: tuple[int, int]) -> None:
        """given: so many completed blocks and features are not sent, the first ones."""
        r = c_.card.r
        self.lib.call("inkling2_send", queue(c_), self.lib.struct("InkSend", state=self.state(b, scores, road.to), card=r, given_done=given[0], given_taps=given[1], count=self.sent[r], places=road.places[r]))
