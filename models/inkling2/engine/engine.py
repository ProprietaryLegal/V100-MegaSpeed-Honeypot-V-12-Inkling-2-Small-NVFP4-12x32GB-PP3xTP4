# SPDX-License-Identifier: Apache-2.0
"""Stages one behind the other, and conversations: read some tokens, write a round of up to eight rows, keep the drafts that were right.

An engine may hold only some of the stages: then the state comes from a ledger that the stage before has filled, and goes into one for the stage behind (`between`).
"""
from __future__ import annotations

import enum
import zlib
from array import array
from collections.abc import Callable
from dataclasses import dataclass, field

import torch

from models.inkling2 import shape as s
from models.inkling2.engine import arith, reading, writing
from models.inkling2.engine.handoff import Border, Ledger
from models.inkling2.engine.slots import Conversations
from models.inkling2.engine.stage import Probe, Stage, nothing
from models.inkling2.engine.watch import WATCH
from models.inkling2.engine.weights import Weights

TOP = 5


class Rows(enum.Enum):
    """After which of the tokens read the likeliest next ones are wanted."""

    NONE = enum.auto()
    LAST = enum.auto()
    ALL = enum.auto()


@dataclass(frozen=True)
class Best:
    """The five likeliest tokens of a row, best first, with their logits."""

    ids: tuple[int, ...]
    logits: tuple[float, ...]


@dataclass
class Conversation:
    """`tokens` are the ones whose keys and values are in the slot; the next one goes to position len(tokens)."""

    slot: int
    tokens: list[int] = field(default_factory=list)


def named(chat: Conversation, tokens: list[int]) -> str:
    """A piece of work so that two stages can tell whether they are at the same one: these tokens behind those of the conversation."""
    return f"{len(tokens)} tokens at {len(chat.tokens)} of slot {chat.slot}, text {zlib.crc32(array('i', chat.tokens + tokens)):08x}"


def chunks_for(count: int, sizes: tuple[int, ...]) -> list[int]:
    """The largest chunk that is filled, again and again; what is left goes into the smallest, padded."""
    plan, left = [], count
    for size in sorted(sizes, reverse=True):
        plan += [size] * (left // size)
        left %= size
    return plan + ([min(sizes)] if left else [])


class Engine:
    def __init__(self, cut: s.Cut, devices: tuple[tuple[torch.device, ...], ...], weights: tuple[Weights, ...], slots: int, cap: int,
                 largest: int = s.CHUNKS[0], seconds: float = 60.0, here: range | None = None, talks: Conversations | None = None, eight: bool = False) -> None:
        """devices: for each stage of the cut. here: the stages that stand in this engine, None: all; weights: for each of them. cap: the longest conversation.
        seconds: how long a launch or a hand-off may take before the engine gives up. talks: the conversations' memory, None: the engine makes it itself, and then `eight` puts the
        global layers' keys and values into 8 bits."""
        every = range(len(cut.first))
        here = here or every
        self.cut, self.cap, self.largest, self.weights = cut, cap, largest, weights
        self.stages = [Stage(i, cut.layers(i), i == every[-1], devices[i], w, slots, cap, largest, seconds, talks, eight) for i, w in zip(here, weights, strict=True)]
        if cut.first[0]:  # a cut-down copy that begins further on: the blocks before it, which nobody writes, are nothing
            for b in (b for stage in self.stages for many in (stage.rounds, *stage.chunks.values()) for b in many):
                b.blocks.zero_()
        state = largest // s.CARDS * s.HIDDEN * (4 + 2 * 3 + 2 * writing.MAX_BLOCKS + 2 * len(s.FEATURE_LAYERS))  # partial, x, blocks, features
        self.borders = {i: Border(state + 4 * 512, seconds, i - 1 in here, i in here) for i in every[1:] if i in here or i - 1 in here}
        self.probe: Probe = nothing
        self.chunks = 0  # read so far: a chunk's number tells the cards of a board which launch of the others they wait for

    def between(self, before: Ledger | None, behind: Ledger | None) -> None:
        """before: what the stage before the first one here has sent; behind: takes what the last one here sends. None where no stage is missing."""
        for i, ledger in ((self.stages[0].index, before), (self.stages[-1].index + 1, behind)):
            if (i in self.borders) != (ledger is not None):
                raise ValueError(f"the border before stage {i}: {'no ledger is given' if i in self.borders else 'there is none'}")
            if ledger is not None:
                self.borders[i].kept = ledger

    @property
    def speaks(self) -> bool:
        """The head stands here."""
        return self.stages[-1].last

    def start(self, slot: int) -> Conversation:
        for stage in self.stages:
            stage.clear(slot)
        return Conversation(slot)

    # reading

    def read(self, chat: Conversation, tokens: list[int], sizes: tuple[int, ...] | None = None, after: Rows = Rows.LAST) -> list[Best]:
        """Takes the tokens into the conversation. The five best after the last one, after every one of them, or none (also where the head is not here)."""
        if not tokens:
            raise ValueError("nothing to read")
        sizes = sizes or tuple(n for n in s.CHUNKS if n <= self.largest)
        best, at = [], 0
        for rows in chunks_for(len(tokens), sizes):
            some = tokens[at : at + rows]
            at += len(some)
            self._chunk(chat, some, rows)
            if self.speaks and (after is Rows.ALL or (after is Rows.LAST and at == len(tokens))):
                best += self._best_of_chunk(rows, range(0 if after is Rows.ALL else len(some) - 1, len(some)))
            chat.tokens += some
        WATCH.rest()
        return best

    def _chunk(self, chat: Conversation, tokens: list[int], rows: int) -> None:
        pos = len(chat.tokens)
        if pos + rows > self.cap:
            raise ValueError(f"a slot holds {self.cap} places, the chunk would end at {pos + rows}")
        head, what = writing.head_of(chat.slot, pos, []), f"chunk of {rows} rows, {named(chat, tokens)}"
        self.chunks += 1
        head[0], head[3] = self.chunks, len(tokens)
        padded = torch.tensor(tokens + [0] * (rows - len(tokens)), dtype=torch.int32)
        for stage in self.stages:
            chunks = stage.chunks[rows]
            for b in chunks:
                b.head.copy_(head)
                b.token.copy_(padded)
            if stage.index == 0:
                tables = [stage.weights.table(r) for r in range(s.CARDS)]
                for r, b in enumerate(chunks):
                    reading.embed(b, r, tables)
            else:
                self._hand_on_chunk(what, stage.index, rows)
            for r in range(s.CARDS):
                reading.begin(chunks, r, stage.begins(stage.layers[0], r))
            stage.read(chat.slot, pos, rows, self.probe)
        if not self.speaks:
            self._hand_on_chunk(what, self.stages[-1].index + 1, rows)

    def _stage(self, i: int) -> Stage:
        return self.stages[i - self.stages[0].index]

    def _hand_on_chunk(self, what: str, i: int, rows: int) -> None:
        """Card r's rows to card r of stage i, which begins its first layer itself."""
        first = self.cut.first[i]
        done, taken = s.blocks_done(first), sum(layer < first for layer in s.FEATURE_LAYERS)

        def state(stage: int, r: int) -> list[torch.Tensor]:
            b = self._stage(stage).chunks[rows][r]
            return [b.partial, b.blocks[:done], b.feature[:taken]]

        self.borders[i].cross(f"{what}, into stage {i}", lambda r: state(i - 1, r), lambda r: [state(i, r)])

    def _best_of_chunk(self, rows: int, wanted: range) -> list[Best]:
        last, own = self.stages[-1], rows // s.CARDS
        best = []
        for a in range(wanted.start, wanted.stop, 256):
            some = range(a, min(a + 256, wanted.stop))
            x = [torch.cat([b.feature[-1][max(some.start - own * r, 0) : max(some.stop - own * r, 0)].to(card.device) for r, b in enumerate(last.chunks[rows])])
                 for card in last.cards]
            best += self._best(x)
        return best

    def _best(self, x: list[torch.Tensor]) -> list[Best]:
        """x: the head's input, whole on each card. Each card looks at its quarter of the vocabulary."""
        ids, values = [], []
        for card, rows in zip(self.stages[-1].cards, x):
            y = arith.logits(rows.float(), self.stages[-1].weights.end(card.r).head.float())
            first = s.HEAD_ROWS * card.r
            v, i = y[:, : max(0, s.TOKENS - first)].topk(TOP, dim=-1)
            ids.append((i + first).cpu())
            values.append(v.cpu())
        v, at = torch.cat(values, dim=1).topk(TOP, dim=-1)
        i = torch.cat(ids, dim=1).gather(1, at)
        return [Best(tuple(a), tuple(b)) for a, b in zip(i.tolist(), v.tolist())]

    # writing

    def write(self, chat: Conversation, tokens: list[int], best: bool = True) -> list[Best]:
        """A round: one certain token and up to seven drafts. The five best after each of them, none where the head is not here; `keep` says which drafts stand."""
        pos, live = len(chat.tokens), len(tokens)
        if not 1 <= live <= s.ROWS:
            raise ValueError(f"a round has 1 to {s.ROWS} rows, not {live}")
        if pos + s.ROWS > self.cap:
            raise ValueError(f"slot {chat.slot} is full at {pos}")
        head, what = writing.head_of(chat.slot, pos, tokens), f"round, {named(chat, tokens)}"
        for stage in self.stages:
            for b in stage.rounds:
                b.head.copy_(head)
            if stage.index == 0:
                columns = [writing.embed(b, stage.weights.table(r)) for r, b in enumerate(stage.rounds)]
                for r, b in enumerate(stage.rounds):
                    b.partial.copy_(torch.cat([c.to(b.partial.device) for c in columns], dim=1))
                    writing.begin(b, stage.begins(stage.layers[0], r))
            else:
                self._hand_on_round(what, stage.index)
            stage.write(chat.slot, pos, self.probe)
        if not self.speaks:
            self._hand_on_round(what, self.stages[-1].index + 1)
        found = []
        if best and self.speaks:
            found = self._best([b.x[0][:live] for b in self.stages[-1].rounds])
        WATCH.rest()
        return found

    def _hand_on_round(self, what: str, i: int) -> None:
        """Every card its quarter of the channels, to all four cards of stage i. The first layer there has been begun by the stage before: its inputs go along, and a
        block or a feature that was due before it."""
        first = self.cut.first[i]
        done, taken, inputs = s.blocks_done(first + 1), sum(layer <= first for layer in s.FEATURE_LAYERS), 3 if s.is_global(first) else 1
        width = s.HIDDEN // s.CARDS

        def quarter(b: writing.Round, r: int) -> list[torch.Tensor]:
            c = slice(width * r, width * (r + 1))
            return [b.partial[:, c], b.blocks[:done, :, c], b.feature[:taken, :, c], b.x[:inputs, :, c]]

        self.borders[i].cross(f"{what}, into stage {i}", lambda r: quarter(self._stage(i - 1).rounds[r], r), lambda r: [quarter(b, r) for b in self._stage(i).rounds])

    def keep(self, chat: Conversation, tokens: list[int], best: list[Best]) -> int:
        """Greedy: the certain token and the drafts that the row before them would have picked too. Returns the next certain token."""
        n = 1
        while n < len(tokens) and best[n - 1].ids[0] == tokens[n]:
            n += 1
        chat.tokens += tokens[:n]
        return best[n - 1].ids[0]

    def answer(self, chat: Conversation, first: int, limit: int, drafts: Callable[[list[int]], list[int]], stop: int = s.END_TOKEN) -> list[int]:
        """Writes from the certain token `first` on until `stop` or `limit` tokens. drafts(all tokens so far) -> up to seven guesses."""
        begin, certain = len(chat.tokens), first
        while certain != stop and len(chat.tokens) - begin < limit:
            guesses = drafts([*chat.tokens, certain])[: s.ROWS - 1]
            tokens = [certain, *(guesses[: guesses.index(stop)] if stop in guesses else guesses)]
            certain = self.keep(chat, tokens, self.write(chat, tokens))
        return [*chat.tokens[begin:], certain][: limit]
