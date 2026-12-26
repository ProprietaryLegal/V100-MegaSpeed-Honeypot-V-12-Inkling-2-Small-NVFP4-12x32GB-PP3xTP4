# SPDX-License-Identifier: Apache-2.0
"""One stage of writing on the four cards of a board, or on one device that plays them, with everything around it played here: the host that writes the starts and reads
the verdicts, and the board before, whose state is that of the golden rows, sent by the real kernel.

    stand = Stand(pack, libs, true, devices, end=...)
    stand.warm()                     every kernel once, then all counts and flags back
    stand.chat()                     the conversation as the rounds before the window have left it
    stand.tell(fed.alive); stand.wish(fed.wish); stand.feed(fed.record, fed.rows); stand.launch(probe)        a round, launch by launch; or graphs.start() for `graphs = Graphs(stand.steps)`
    stand.wrong(fed)                 what the stage has said about it and should not have
"""
from __future__ import annotations

import copy
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import torch

from drafting.kernels.inkling2_draft.ending import Before as Behind
from models.inkling2 import shape as s
from models.inkling2.engine import slots, writing
from models.inkling2.engine.against import middle_and_worst
from models.inkling2.engine.bits import DenseBits
from models.inkling2.engine.cards import Memory, Plan
from models.inkling2.engine.clib import Library
from models.inkling2.engine.halves import Kind
from models.inkling2.engine.kernels import PATIENCE, Dense, Faults
from models.inkling2.engine.packs import load_table
from models.inkling2.engine.steps import Step
from models.inkling2.engine.writing import BITS, EMPTY, Site
from models.inkling2.round import board as b
from models.inkling2.round.edges import STARTS, Sent, border, living
from models.inkling2.round.ends import End
from models.inkling2.round.graphs import step_by_step
from models.inkling2.round.scene import Scene
from models.inkling2.round.story import ENDS_HERE, GUESSES, NONE, Fed, Record, Said
from models.inkling2.round.whole import Tail, kernels, whole

SLOTS = 2  # the second one is used, so that a kernel that forgets the slot is found
BLOCK_BYTES, VERDICT_WORDS = 80, 16  # ink::Block, ink::Verdict
# The drafter's layers read the maker's weights in 4 bits (layers.cu; drafting/tests/test_inkling2_layers.py holds them against the reference with the same numbers), so against his own drafter only the clear cases
# count. MEASURED on 495 blocks behind real rows (code 1016 and 1644, opinion 4088 and 5108; 2026-12-26): how sure it is, half within 0.003, nine of ten 0.09, the worst 0.33; four guesses other than his, which led by
# 0.6 to 3.8. The guesses stand as often as his (0.2 points fewer in 512 blocks).
CLEAR = 4.0  # a guess whose logit leads by less may be another one
SURE, KEY = 0.4, 0.2  # how far off the drafter's sureness may be, and a key or value it keeps (of its length) behind golden rows; another row's key is off by 1
# From one run to the next the same guesses, but not quite as sure: which tokens near the head's margin get exact scores and not rough ones hangs on which block comes first (rank.cu; MEASURED on boards P and X:
# up to 0.011 at margins of 1 to 6), and the last bit of a word tells the drafter's layers whether the word has come (layers.cu; at most 0.004).
TOLD = 0.02


class Before:
    """The board before, on the same cards: buffers of its own that hold the state of golden rows."""

    def __init__(self, sites: list[Site]) -> None:
        plan = Plan()
        writing.plan_round(plan)
        plan.add("scores", (1, s.ROWS, writing.MAX_BLOCKS), torch.float32)
        self.sites, self.memories = sites, [Memory(plan, site.card.device) for site in sites]
        self.rounds = [writing.round_of(m) for m in self.memories]

    def put(self, true: Scene, feature: torch.Tensor | None, record: Record, rows: list[int]) -> None:
        """rows: which row of the window stands in each live row. Rows that are not live hold what no round writes, NaN."""
        asks, done, taps = border(self.sites[0].layer)
        for site, m, r in zip(self.sites, self.memories, self.rounds):
            r.head.copy_(torch.tensor(record.words(), dtype=torch.int32))
            given = [(r.partial[None], true.partial[None]), (r.blocks[:done], true.blocks), (r.x[:asks], true.x)] + ([(r.feature[:taps], feature[:taps])] if taps else [])
            for buffer, golden in given:
                buffer.fill_(torch.nan)
                buffer[:, : len(rows)] = golden[:, rows].to(buffer.device, buffer.dtype)
            m["scores"].fill_(torch.nan)
            m["scores"][0, :, :done] = torch.einsum("h,bnh->nb", site.dense.mlp_query, r.blocks[:done].float()) / s.HIDDEN**0.5


@dataclass
class Stand:
    pack: Path
    libs: Path
    true: Scene
    devices: tuple[torch.device, ...]
    end: End | None = None  # behind the last layer, and the features on the way
    bits: DenseBits = DenseBits.all(11)
    whole_experts: bool = False  # all 384 of a layer in the cards' memory, not only those that the rows choose
    patience: int = PATIENCE
    sent: Mapping[int, Sent] | None = None  # by a round's step: what the stage before has left, instead of golden rows
    older: int | None = None  # the first layer of the board before, if that one hands on only what it has made itself and the rest lies where it was given it; 0: everything comes from the board
    # before; None: as the product is cut
    lean: bool = True  # this board, too, hands on only what it has made itself
    direct: bool = False  # the places of both hand-offs lie in these cards' memory: what the taking board sees when the sending one writes straight into it
    lists: frozenset[Kind] = frozenset()  # these kinds of halves (engine/halves.py) stand in lists, for rounds of at most four rows; one device launches every half by itself

    def __post_init__(self) -> None:
        b.reach(self.devices)
        layers, self.newest = self.true.run, [0] * GUESSES  # the guesses that stage C had told when `wrong` last looked
        self.faults, last = Faults(self.patience), layers[-1] == s.LAYERS - 1
        every = b.all_experts(self.pack, layers, self.devices, self.libs, self.faults) if self.whole_experts else None  # before anything else stands on the cards
        eight = Library(self.libs, "inkling2_attend").number("inkling2_attend_kv_bits") == 8  # of the global layers' keys and values
        self.board = b.Board(self.pack, layers, self.devices, -(-(self.true.pos + self.true.rows + 2 * s.ROWS) // 4096) * 4096, SLOTS, eight)
        self.tables = tuple(load_table(self.pack, r, d) for r, d in enumerate(self.devices)) if last or not layers[0] else ()
        self.tail = Tail.new(SLOTS, self.board.places, self.devices) if last else None
        self.placed = every or b.experts(self.board, self.libs, self.faults, self.true.picked)
        self.before = Before(self.board.sites[0]) if layers[0] else None
        self._join(self.bits)
        if self.tail and self.end is None:
            raise ValueError("stage C needs what the golden files know behind the last layer")

    def _join(self, dense: Dense | DenseBits) -> None:
        """The kernels of `libs` between the two hand-offs. dense: the matrices, or in how many bits a weight they are to be made."""
        self.kernels = kernels(self.board.sites, self.libs, self.pack, self.placed, self.faults, dense, self.tables, self.tail, self.lists)
        self.hop, to = self.kernels.hop, self.devices if self.direct else None
        first, behind = self.true.run[0], self.true.run[-1] + 1
        self.hop.before = self.hop.road(first, to) if self.before else None
        older = (s.WHOLE[1] if first > s.WHOLE[1] else 0) if self.older is None else self.older
        self.hop.older = self.hop.road(older) if older else None
        self.hop.behind = None if self.tail else self.hop.road(behind, to)
        self.hop.given = self.hop.given if self.lean else (0, 0)
        self.hop.alive = living(SLOTS) if self.before and not self.tail else None
        self.apart: list[Step] = whole(self.board.sites, self.kernels, apart=True)  # what a probe can look at, launch by launch
        self.steps: list[Step] = whole(self.board.sites, self.kernels) if self.lists and len(set(self.devices)) == s.CARDS else self.apart

    def beside(self, libs: Path, older: int | None = None, lean: bool = True, lists: frozenset[Kind] = frozenset(), bits: DenseBits | None = None) -> Stand:
        """The same cards, experts and conversation with the kernels of another folder, other roads, lists or other widths of the dense weights, for old against new in one run. Its experts must lie in
        the same order (prepare.cu).
        Both write into the same buffers: one of them at a time, and `chat` before each telling."""
        other = copy.copy(self)
        other.libs, other.older, other.lean, other.lists, other.bits = libs, older, lean, lists, bits or self.bits
        other._join(self.kernels.dense if (libs, other.bits) == (self.libs, self.bits) else other.bits)  # 50 MB a layer and card
        other.warm()
        other.clean = self.clean  # what no round touches is the same in both, whatever has been told before
        return other

    # around the stage

    def forget(self) -> None:
        self.board.wait()
        self.kernels.forget()
        self.board.wait()

    def warm(self) -> None:
        """Every kernel once on every card, step by step, by a round without a live row: in that one no card waits for its neighbours. A kernel that is loaded while
        another card waits for this one stops both."""
        self.forget()
        sent, self.sent = self.sent, None  # the stage before may have sent rows in its first round
        self.feed(Record(1, self.board.slot, 0, 0, (), 0, 0, ENDS_HERE), ())
        self.launch()
        self.sent = sent
        self.forget()
        self.clean = self.board.base()

    def chat(self, chain: int) -> None:
        """The slot as the rounds before the window have left it, and stage C's record of it. All other buffers as they were at first, so that whatever a round leaves
        untouched is the same each time."""
        self.board.restore(self.clean)
        self.hop.settle.forget()
        self.board.before(self.true, 0)
        self.record(chain)
        self.wish((0, 0))
        if self.tail and self.end:
            for r, seat in enumerate(self.tail.seats):
                seat.store.fill_(torch.nan)
                own = slice(s.KEY_HEADS_CARD * r, s.KEY_HEADS_CARD * (r + 1))
                for i, kv in enumerate(seat.kv):
                    slots.spoil(kv)
                    places = torch.arange(max(0, self.true.pos - s.REACH) if slots.places(kv) == s.RING else 0, self.true.pos)
                    slots.write(kv[self.board.slot], (places % slots.places(kv)).to(kv.device), self.end.keys[i][:, places][:, :, own].transpose(1, 2).to(kv.device))
        self.board.wait()

    def record(self, chain: int) -> None:
        """Stage C's record of the slot: chain `chain` begins with the window's first token, and its tokens are the likeliest ones."""
        if self.tail and self.end:
            now = self.kernels.ending.draft.struct("InkNow", chain=chain, pos=self.true.pos, certain=self.end.text.tokens[self.true.pos], count=0, guess=[0] * 8, temperature=0.0, top_p=1.0, min_p=0.0,
                                                   top_k=0, seed=1, base=self.true.pos, pad=0)
            for seat in self.tail.seats:
                seat.now[self.board.slot].copy_(torch.frombuffer(bytearray(bytes(now)), dtype=torch.uint8))
            self.board.wait()

    def tell(self, chain: int) -> None:
        """The host's word to stage B: this chain lives in the slot. Rounds of older ones that have not begun there are not carried out."""
        if self.hop.alive is not None:
            self.hop.alive[self.board.slot] = chain

    def wish(self, wish: tuple[int, int] | None) -> None:
        """The host's word to stage C: a further block for this chain, behind its newest one, whose last guess stands at this place."""
        if self.tail and wish:
            self.tail.pinned.wish.view(torch.int32).view(-1, 2)[self.board.slot] = torch.tensor(wish, dtype=torch.int32)

    def feed(self, record: Record, rows: Sequence[int | None]) -> None:
        """The round's record in the host's ring, or its state sent by the board before. rows: the text's place that stands in each live row, None: a wrong token."""
        if self.before is None:
            words = torch.tensor(record.words(), dtype=torch.int32)
            place = self.hop.starts[record.step % STARTS]
            place[1:] = words[1:]
            place[0] = words[0]  # the flag, last
            return
        if self.sent is not None:
            near, older = self.sent[record.step]
            self.hop.before.lay(record.step, near)
            if self.hop.older:
                self.hop.older.lay(record.step, older)
            return
        some = [p - self.true.pos if p is not None else (i + 5) % self.true.rows for i, p in enumerate(rows)]  # a wrong token's state is some other row's
        self.before.put(self.true, self.end.feature if self.end else None, record, some)
        for site, m, r in zip(self.board.sites[0], self.before.memories, self.before.rounds):
            if self.hop.older:
                self.hop.send_from(site, r, m["scores"], self.hop.older, (0, 0))
            self.hop.send_from(site, r, m["scores"], self.hop.before, border(self.hop.older.to)[1:] if self.hop.older else (0, 0))
        self.board.wait()

    def launch(self, probe: Callable[[Step], None] | None = None, apart: bool = False) -> None:
        step_by_step(self.apart if apart else self.steps, probe)
        self.faults.look()

    # what the stage says

    def said(self, step: int) -> Said:
        w = self.tail.pinned.verdict.view(torch.int32).view(-1, VERDICT_WORDS)[step % STARTS].tolist()
        return Said(w[0], w[1], w[2], w[3], tuple(w[4 : 4 + w[3]]), w[12])

    def guesses(self) -> tuple[int, int, list[int], list[float]]:
        """Of the slot's block: chain, place, the seven tokens, how sure the drafter is."""
        room = self.tail.pinned.block[self.board.slot * BLOCK_BYTES :][:BLOCK_BYTES]
        w, f = room.view(torch.int32).tolist(), room.view(torch.float32).tolist()
        return w[0], w[1], w[4 : 4 + GUESSES], f[12 : 12 + GUESSES]

    def wrong(self, fed: Fed) -> list[str]:
        """Letters that somebody has read and not emptied: the next round would take them for its own. Stage C: what the verdict and a block of guesses behind a token of the text's own should not have
        said. Stage B: on which cards another number of rows has gone through than the host's word on the living chain allows."""
        out = [f"round {fed.record.step}: {left} numbers are left in the {name} of card {r}" for r, b_ in enumerate(self.board.rounds) for name, box in (("mail", b_.mail), ("part", b_.part))
               if (left := int((box.view(BITS) != EMPTY).sum()))]
        if self.hop.alive is not None:
            rows = 0 if fed.record.chain < fed.alive else fed.record.live
            return out + [f"round {fed.record.step}: {got} rows have gone through on card {r}, and should be {rows}" for r, b_ in enumerate(self.board.rounds) if (got := int(b_.head[3])) != rows]
        if not self.tail or not self.end:
            return out
        said = self.said(fed.record.step)
        if said != fed.said:
            out.append(f"round {fed.record.step}: the verdict is {said}, and should be {fed.said}")
        before, (chain, place, tokens, sure) = self.newest, self.guesses()
        self.newest = tokens
        if fed.block is not None:
            lives, at, given = fed.said.chain + (fed.said.certain != NONE), fed.block.place, fed.block.given
            if (chain, place) != (lives, at):
                out.append(f"round {fed.record.step}: the guesses are for chain {chain} at place {place}, and should be for {lives} at {at}")
            if tokens[:given] != before[GUESSES - given :] or any(sure[:given]):
                out.append(f"round {fed.record.step}: the guesses under way, {before[GUESSES - given :]}, have come back as {tokens[:given]}, {sure[:given]} sure")
            want, his = list(self.end.text.guess[at]), self.end.sure[at].tolist()
            for j, (got, true) in enumerate(zip(tokens, want)):
                if got != true:  # among those under way: the reference has made no block behind these
                    if j >= given and float(self.end.lead[at, j]) > CLEAR + 2 * float(self.end.off[at - 1]):
                        out.append(f"round {fed.record.step}: guess {j + 1} behind place {at} is {got}, and should be {true}, which leads by {float(self.end.lead[at, j]):.2f}")
                    break  # what follows hangs on it
                if j >= given and abs(sure[j] - his[j]) > SURE:
                    out.append(f"round {fed.record.step}: of guess {j + 1} behind place {at} the drafter is {sure[j]:.3f} sure, and should be {his[j]:.3f}")
        return out

    def logits(self, fed: Fed) -> dict[int, torch.Tensor]:
        """For each of the text's own rows in the round that has just run: what the head gives the reference's five likeliest tokens there, behind the cap."""
        scores, out = [self.kernels.ending.scores(c.card.r, Behind(c.round.head, c.round.feature[-1], None, None)) for c in self.board.sites[-1]], {}
        self.board.wait()
        for i, place in enumerate(fed.rows):
            if place is not None:
                raw = [scores[t // s.HEAD_ROWS][i, t % s.HEAD_ROWS] for t in self.end.top[place].tolist()]
                out[place] = s.LOGIT_CAP * torch.tanh(torch.tensor([float(x) for x in raw]) / s.LOGIT_CAP)
        return out

    def entered(self, upto: int) -> list[tuple[float, float]]:
        """How far the keys and values that the drafter has kept of the window's rows before place `upto` are from the reference's, for each of its layers the median and the worst row."""
        out, places = [], torch.arange(self.true.pos, upto)
        for i in range(len(self.tail.seats[0].kv)):
            ours = torch.cat([slots.read(kv[self.board.slot], (places % slots.places(kv)).to(kv.device)).float().cpu() for kv in (seat.kv[i] for seat in self.tail.seats)], 1)  # [K, V][8][places][128]
            true = self.end.keys[i][:, places].transpose(1, 2).float()
            out.append(middle_and_worst(((ours - true).norm(dim=(1, 3)) / true.norm(dim=(1, 3))).amax(0)))
        return out
