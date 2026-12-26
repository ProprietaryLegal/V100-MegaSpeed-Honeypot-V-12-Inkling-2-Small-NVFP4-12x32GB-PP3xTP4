# SPDX-License-Identifier: Apache-2.0
"""The end of stage C (drafting/kernels/inkling2_draft): the verdict on a round, the drafter. Four cards are four sets of buffers and four queues on the test card; the verdict's, on a board, four cards.

Its libraries: models/inkling2/build.py --tests inkling2_draft inkling2_dense.

What a verdict must say is worked out here from the definitions, in FP64 over the whole sorted vocabulary (`truth`), and from engine/FRAME.md (`Chat`); the kernel sorts nothing and
no card of it sees more than a quarter. Logits are products with the model's real head. Kernels spoiled on purpose must fail.
"""
from __future__ import annotations

import ctypes
import math
import random
import time
from dataclasses import dataclass, field, replace

import pytest
import torch
from safetensors import safe_open
from torch import Tensor

from decode.kernels.inkling2_dense import dense
from drafting.kernels.inkling2_draft import cases
from drafting.kernels.inkling2_draft import draft as d
from models.inkling2 import sampling
from models.inkling2 import shape as s
from models.inkling2.build import built
from models.inkling2.engine.cards import reach
from models.inkling2.places import CASES, HF, PACKS
from models.inkling2.reference.checkpoint import Checkpoint
from models.inkling2.talk import Sampling

CARD = torch.device("cuda:0")
CARDS = tuple(torch.device("cuda", c if torch.cuda.device_count() >= s.CARDS else 0) for c in range(s.CARDS))
# With filters every block of a verdict waits for the last one of its card, and that for the other three cards. So all 4 x 66 scoring blocks must find room at once: four blocks a unit (the launch bounds
# hold it to 64 registers a thread) are 320 places on a V100; with three a unit the fourth card would never come.
torch.cuda.set_per_process_memory_fraction(2.4e9 / torch.cuda.get_device_properties(CARD).total_memory, CARD)
torch.set_num_threads(1)
CLOSE = 1e-4  # two scores nearer than this may change places between FP32 and FP64: such a row is not used


# -- the truth ------------------------------------------------------------------------------------


def uniform(seed: int, place: int) -> Tensor:
    """The random numbers of all tokens at one place, FP64, from the 32-bit words themselves (python integers for the seed, so not the code under test)."""
    word = 0xFFFFFFFF

    def mix(x):
        x = ((x ^ (x >> 16)) * 0x7FEB352D) & word
        x = ((x ^ (x >> 15)) * 0x846CA68B) & word
        return x ^ (x >> 16)

    at = mix(mix((seed & word) ^ mix((seed >> 32) ^ 0x9E3779B9)) ^ place)
    h = mix(mix(torch.arange(s.TOKENS, device=CARD) ^ at) ^ ((at + 0x6A09E667) & word))
    return (h.double() + 0.5) / 2**32


@dataclass(frozen=True)
class Truth:
    token: int
    clear: bool  # no rounding of FP32 can change it


def truth(raw: Tensor, how: Sampling, place: int) -> Truth:
    """The token that follows a row, from the head's product with it: softcap, temperature, min-p, top-k, top-p over what those left, then the largest value + noise."""
    v = 30.0 * torch.tanh(raw[: s.TOKENS].double() / 30.0)
    if how.temperature == 0.0:
        best, at = v.topk(2)
        return Truth(int(at[0]), float(best[0] - best[1]) > CLOSE)
    v = v / how.temperature
    order = v.argsort(descending=True)
    ranked = v[order]
    keep, sure = torch.ones_like(ranked, dtype=torch.bool), torch.ones_like(ranked, dtype=torch.bool)
    if how.min_p > 0.0:
        line = ranked[0] + math.log(how.min_p)
        keep &= ranked >= line
        sure &= (ranked - line).abs() > CLOSE
    if 0 < how.top_k < s.TOKENS:
        line = ranked[how.top_k - 1]
        keep &= ranked >= line
        sure &= (ranked == line) | ((ranked - line).abs() > CLOSE)
    if how.top_p < 1.0:
        p = torch.where(keep, (ranked - ranked[0]).exp(), 0.0)
        above = (p.cumsum(0) - p) / p.sum()
        above = above[torch.searchsorted(-ranked, -ranked)]  # tokens of equal value have the same tokens above them
        keep &= above < how.top_p
        sure &= (above - how.top_p).abs() > 1e-5
    score = ranked - torch.log(-torch.log1p(-uniform(how.seed, place)))[order]
    kept = torch.where(keep, score, -torch.inf)
    best, at = kept.topk(2)
    rivals = score > best[0] - CLOSE  # everything that would win if a filter's edge moved
    return Truth(int(order[at[0]]), bool(best[0] - best[1] > CLOSE) and bool(sure[rivals].all()))


@pytest.fixture(scope="module")
def bank() -> Tensor:
    """Rows of the real head's product, FP32 [48][201024]: sharp ones, flat ones, and some between."""
    path = CASES / "draft/bank.pt"
    if not path.exists():
        head = Checkpoint(HF).tensor("model.llm.unembed.weight")
        rnd = torch.Generator().manual_seed(1)
        x = torch.randn(48, s.HIDDEN, generator=rnd)
        x = x / x.norm(dim=1, keepdim=True)
        for i in range(48):
            near = head[torch.randint(0, s.TOKENS, (6,), generator=rnd)].float()
            x[i] = x[i] * (1.0 + 2 * (i % 3)) + (torch.rand(6, generator=rnd) @ near) * (i % 8) / 4
        x = (x / x.norm(dim=1, keepdim=True) * torch.tensor([25.0, 45.0, 70.0]).repeat(16)[:, None]).to(CARD)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(torch.cat([(head[a : a + 8192].to(CARD).float() @ x.T).cpu() for a in range(0, s.VOCAB, 8192)]).T.contiguous(), path)
    return torch.load(path)


# -- the frame ------------------------------------------------------------------------------------


@dataclass
class Chat:
    """What stage C must know of a slot, from engine/FRAME.md."""

    how: Sampling
    chain: int
    pos: int
    certain: int
    stood: int = 0  # rows of the living chain that were right so far
    guess: list[int] = field(default_factory=list)  # of the newest block; none while the drafter is at work
    base: int = 0  # and where that block stands: so many places behind the certain token


def ways(how: Sampling) -> d.Ways:
    return d.Ways(temperature=how.temperature, top_p=how.top_p, min_p=how.min_p, top_k=how.top_k, seed=how.seed)


HOW = [  # the first two are what is used most
    Sampling(0.0, 0.9, 40, 0.1, 5),
    Sampling(0.7, 0.95, 0, 0.0, 2**63 + 12345),
    Sampling(1.0, 1.0, 0, 0.0, 7),
    Sampling(1.0, 1.0, 5, 0.0, 77),
    Sampling(0.8, 0.9, 40, 0.0, 99),
    Sampling(1.5, 1.0, 0, 0.02, 2**40 + 1),
    Sampling(1.3, 0.8, 300, 0.001, 123456789),
    Sampling(2.0, 0.5, 0, 0.0, 1),
    Sampling(1.0, 0.05, 0, 0.0, 3),
]
HOW = [replace(h, temperature=float(torch.tensor(h.temperature)), top_p=float(torch.tensor(h.top_p)), min_p=float(torch.tensor(h.min_p))) for h in HOW]  # as the cards get them


class Play:
    """Rounds of random conversations on a board, and what must come of them. `wrong` collects every difference."""

    def __init__(self, lib: d.Library, bank: Tensor, seed: int, slots: int = len(HOW) + 2, ranked: bool = False) -> None:
        """ranked: the head in two steps stands before the verdict, so a slot without filters finds its four times eight best tokens and no logits."""
        with safe_open(PACKS / "draft.r0", "pt") as f:
            self.shares = f.get_tensor("shares")
            self.norms = torch.stack([*(f.get_tensor(f"D{i}.context_norm") for i in range(5)), f.get_tensor("markov_norm")])
        reach(CARDS)
        self.b = d.VerdictBoard(lib, slots, self.shares, self.norms, CARDS)
        if ranked:
            self.b.ranked = [d.card_bytes(128, card) for card in CARDS]
        self.bank, self.rnd = bank.to(CARD), random.Random(seed)
        self.dice = torch.Generator(CARD).manual_seed(seed)
        self.chats: dict[int, Chat] = {}
        self.step, self.wrong, self.rows_seen, self.further, self.refused, self.told = 0, [], 0, 0, 0, 0
        self.store = torch.zeros(slots, d.MIXES, s.ROWS, s.HIDDEN, device=CARD, dtype=torch.float64)  # what the mixes must be
        self.slack = torch.zeros(slots, d.MIXES, s.ROWS, s.HIDDEN, device=CARD, dtype=torch.float64)  # how far off arithmetic allows them to be
        self.known = torch.zeros(slots, s.ROWS, dtype=torch.bool)

    def expect(self, name: str, got: object, want: object) -> None:
        if got != want:
            self.wrong.append(f"step {self.step} {name}: got {got}, want {want}")

    def launch(self, head: d.Round, how: Sampling | None, limit: int = d.LIMIT, cards: tuple[int, ...] = (0, 1, 2, 3)) -> None:
        for c in range(s.CARDS):
            d.put(self.b.round[c], head)
            if how:
                d.put(self.b.how[c], ways(how))
        if self.b.ranked and head.live and (how or head.slot in self.chats):
            self.rank(head, how)
        self.quiet()
        for c in self.rnd.sample(cards, len(cards)):
            self.b.lib.launch("inkling2_verdict", self.b.args(c, how is not None, limit), self.b.queues[c])
            if self.rnd.random() < 0.2:
                time.sleep(self.rnd.random() * 2e-3)  # a card that comes late
        for q in self.b.queues:
            q.synchronize()

    def quiet(self) -> None:
        """What the test puts into the cards' memory goes through other queues than the launches."""
        for card in set(CARDS):
            torch.cuda.synchronize(card)

    def rank(self, head: d.Round, how: Sampling | None) -> None:
        """What inkling2_rank leaves: without filters each row's best token of a card, and nothing in the logits; with filters all logits, and nothing of use in its room."""
        way = how or self.chats[head.slot].how
        n, first = (1, head.pos + head.live) if how else (head.live, head.pos + 1)
        for c in range(s.CARDS):
            room = torch.tensor([[1e30, 0.0, 1e30, 1e30]], device=CARDS[c]).repeat(8, 1).view(torch.int32)
            if not sampling.filtered(way):
                tokens = torch.arange(c * s.HEAD_ROWS, min((c + 1) * s.HEAD_ROWS, s.TOKENS), device=CARDS[c])
                value = sampling.softcap(self.b.logits[c][:n, : len(tokens)])
                if way.temperature > 0:
                    value = value / way.temperature
                score = value + torch.stack([sampling.noise(way.seed, first + r, tokens) for r in range(n)]) if way.temperature > 0 else value
                at = (score == score.amax(1, keepdim=True)).int().argmax(1, keepdim=True)  # the first of equals
                best, own = (v.gather(1, at)[:, 0].view(torch.int32) for v in (score, value))
                room[:n] = torch.stack([best, tokens[at[:, 0]].int(), own, own], 1)
                self.b.logits[c].fill_(torch.nan)
            self.b.ranked[c].copy_(room.contiguous().view(torch.uint8).reshape(-1))

    def logits(self, rows: list[Tensor]) -> None:
        for c in range(s.CARDS):
            self.b.logits[c].fill_(torch.nan)
            for r, row in enumerate(rows):
                self.b.logits[c][r, : s.HEAD_ROWS] = row[c * s.HEAD_ROWS : (c + 1) * s.HEAD_ROWS]

    def pick(self, how: Sampling, place: int) -> tuple[Tensor, int]:
        while True:
            row = self.bank[self.rnd.randrange(len(self.bank))]
            t = truth(row, how, place)
            if t.clear:
                return row, t.token

    def check(self, head: d.Round, verdict: d.Verdict, todo: d.Draft | None) -> None:
        self.expect("verdict", d.plain(self.b.answer(self.step)), d.plain(verdict))
        for c in range(s.CARDS):
            self.expect(f"card {c} status", int(self.b.status[c][:4].view(torch.int32)[0]), 0)
            got = d.get(d.Draft, self.b.draft[c])
            if todo is None:
                self.expect(f"card {c} orders", (got.enter.live, got.block.live), (0, 0))
            else:
                self.expect(f"card {c} orders", d.plain(got), d.plain(todo))
            for slot, chat in self.chats.items():
                now = d.get(d.Now, self.b.now[c], slot)
                want = d.Now(chain=chat.chain, pos=chat.pos, certain=chat.certain, count=len(chat.guess), temperature=chat.how.temperature, top_p=chat.how.top_p, min_p=chat.how.min_p,
                             top_k=chat.how.top_k, seed=chat.how.seed, base=chat.pos + chat.base)
                n = len(chat.guess)
                got_now, want_now = d.plain(now), d.plain(want)
                got_now["guess"], want_now["guess"] = got_now["guess"][:n], chat.guess
                self.expect(f"card {c} slot {slot}", got_now, want_now)
            there = self.known.to(CARD)[:, None, :, None]
            off = ((self.b.store[c].to(CARD).double() - self.store).abs() * there / self.slack.clamp(min=2**-25)).max()
            self.expect(f"card {c} mixes, {float(off):.2f} of what rounding allows", bool(off <= 1), True)

    def prompt(self, slot: int, last: bool) -> None:
        """A chunk of a prompt. After the last one the first token is chosen and a chain begins."""
        old = self.chats.get(slot)
        how, live, pos = HOW[slot % len(HOW)], self.rnd.randrange(1, 4097), self.rnd.randrange(0, 60000)
        chain = old.chain if old else self.rnd.randrange(0, 50)
        row, token = self.pick(how, pos + live)
        self.logits([row])
        self.step += 1
        head = d.Round(step=self.step, slot=slot, pos=pos, live=live, chain=chain, after=d.ENDS_HERE if last else 77)
        before = d.plain(self.b.answer(self.step))
        self.launch(head, how)
        if not last:
            self.expect("a chunk in the middle", d.plain(self.b.answer(self.step)), before)
            return
        self.chats[slot] = Chat(how, chain + 1, pos + live, token)
        verdict = d.Verdict(step=self.step, slot=slot, chain=chain, rows=1, token=(ctypes.c_int32 * 8)(token, *[-1] * 7), certain=token)
        self.check(head, verdict, self.orders(slot, 0, 7, (token,)))

    def orders(self, slot: int, count: int, last: int, block: tuple[int, ...] | None) -> d.Draft:
        """The rows 0 to count - 1 of the store enter the drafter's memory. block: the token behind which it guesses now, and the guesses under way behind that one; None: it has nothing else to do."""
        chat = self.chats[slot]
        place = chat.pos + (chat.base if block else chat.stood)
        out = d.Draft(enter=d.Round(step=self.step, slot=slot, live=8), block=d.Round(step=self.step, slot=slot), from_=place - count, count=count, last=last)
        if block:
            out.block = d.Round(step=self.step, slot=slot, pos=place, live=8, token=(ctypes.c_int32 * 8)(*block), chain=chat.chain, first=len(block) - 1, after=d.ENDS_HERE)
        return out

    def wish(self, slot: int) -> bool:
        """Something the host may have written for this slot by now. Is it a wish that counts: for the chain that lives, behind the last guess of its newest block?"""
        chat, what = self.chats[slot], self.rnd.randrange(6)
        last = chat.pos + chat.base + d.GUESSES
        words = {0: (0, 0), 1: (chat.chain - 1, last), 2: (chat.chain, last - self.rnd.randrange(1, 7))}.get(what, (chat.chain, last))
        self.b.wish[slot * 8 : slot * 8 + 8].copy_(torch.frombuffer(bytearray(bytes(d.Wish(*words))), dtype=torch.uint8))
        return what > 2 and bool(chat.guess)

    def dead(self, slot: int) -> None:
        self.step += 1
        head = d.Round(step=self.step, slot=slot, pos=self.rnd.randrange(1000), live=0, chain=self.rnd.randrange(50))
        self.launch(head, None)
        chat = self.chats.get(slot)
        self.check(head, d.Verdict(step=self.step, slot=slot, chain=chat.chain if chat else 0, rows=0, token=(ctypes.c_int32 * 8)(*[-1] * 8), certain=-1), None)

    def round(self, slot: int) -> None:
        chat = self.chats[slot]
        first = chat.stood
        live = min(self.rnd.choice((1, 1, 2, 2, 2, 3, 3, 5, 8)), 8 - first % 8)
        rows, chosen = zip(*(self.pick(chat.how, chat.pos + first + r + 1) for r in range(live)))
        self.logits(list(rows))

        def other(t: int) -> int:
            return (t + self.rnd.randrange(1, s.TOKENS)) % s.TOKENS

        guess = [c if self.rnd.random() < 0.8 else other(c) for c in chosen]
        after = self.rnd.choice((d.ENDS_HERE, d.YOUR_OWN, guess[-1], guess[-1]))
        if not chat.guess and self.rnd.random() < 0.7:  # the drafter has ended meanwhile
            chat.guess = [self.rnd.randrange(s.TOKENS) for _ in range(d.GUESSES)]
        asked, own = after, first + live - 1 - chat.base  # the guess of its own block for the place behind the last row
        if after == d.YOUR_OWN:
            if own < len(chat.guess):
                chat.guess[own] = asked = guess[-1]
            else:
                asked = d.ENDS_HERE
        given = self.rnd.randrange(256) if self.rnd.random() < 0.3 else 0  # rows whose next token is given: it stands, whatever is chosen there
        if after < 0:
            given &= ~(1 << live - 1)
        for c in range(s.CARDS):
            now = d.get(d.Now, self.b.now[c], slot)
            now.count = len(chat.guess)
            now.guess[: len(chat.guess)] = chat.guess
            self.b.now[c][slot * 80 : (slot + 1) * 80].copy_(torch.frombuffer(bytearray(bytes(now)), dtype=torch.uint8))
        feature = (torch.randn(8, 8, s.HIDDEN, device=CARD, generator=self.dice) * (torch.arange(1, 9, device=CARD)[:, None, None] * 3.0)).half()
        for f in self.b.feature:
            f.copy_(feature)
            f[:, live:] = torch.nan  # rows that are not live may hold anything
        self.step += 1
        self.rows_seen += live
        head = d.Round(step=self.step, slot=slot, pos=chat.pos + first, live=live, token=(ctypes.c_int32 * 8)(chat.certain if first == 0 else 1, *guess[:-1]), chain=chat.chain, first=first,
                       after=after, hosted=self.rnd.randrange(256) | given << 16)
        wished = self.wish(slot)
        self.launch(head, None)
        # what FRAME.md says
        asks = [*guess[:-1], asked]
        self.told += sum(given >> r & 1 and chosen[r] != asks[r] for r in range(live))
        chosen = tuple(asks[r] if given >> r & 1 else chosen[r] for r in range(live))
        stood = next((r + 1 for r in range(live) if chosen[r] != asks[r]), live)
        ended = chosen[stood - 1] != asks[stood - 1]
        f, shares = feature[:, :live].double(), self.shares.to(CARD).double()
        mixed = torch.einsum("frh,mf->mrh", f, shares)
        factor = torch.rsqrt(mixed.square().mean(-1, keepdim=True) + 1e-6) * self.norms.to(CARD)[:, None].double()
        places = [(first + r) % 8 for r in range(live)]
        self.store[slot][:, places] = mixed * factor
        # eight sums in FP32, then the factor (six roundings and an approximate root), then half a step of FP16
        self.slack[slot][:, places] = (torch.einsum("frh,mf->mrh", f.abs(), shares) * 8 + mixed.abs() * 16) * factor.abs() * 2**-24 + (mixed * factor).abs() * 2**-11 + 2**-25
        self.known[slot, places] = True
        lived, place = chat.chain, first + stood
        count = (place - 1) % 8 + 1
        verdict = d.Verdict(step=self.step, slot=slot, chain=lived, rows=stood, token=(ctypes.c_int32 * 8)(*chosen[:stood], *[-1] * (8 - stood)), certain=chosen[stood - 1] if ended else -1)
        if ended:
            self.chats[slot] = Chat(chat.how, lived + 1, chat.pos + place, chosen[stood - 1])
            todo = self.orders(slot, count, count - 1, (chosen[stood - 1],))
        else:
            chat.stood = place
            todo = self.orders(slot, 8, 7, None) if place % 8 == 0 else None
            if wished and place <= chat.base + d.GUESSES:  # a further block, behind the token that has just been confirmed: it goes on from what its block had left there
                under_way = chat.guess[place - chat.base :]
                chat.base, chat.guess, self.further = place, [], self.further + 1
                todo = self.orders(slot, count, count - 1, (chosen[stood - 1], *under_way))
            self.refused += not wished and bool(chat.guess)
        self.check(head, verdict, todo)

    def run(self, steps: int, enough: int = 20) -> None:
        """Ends early when more than `enough` things are wrong."""
        for n in range(-len(HOW), steps):
            if len(self.wrong) > enough:
                return
            if n < 0:  # every slot gets a conversation
                self.prompt(n + len(HOW), True)
                continue
            slot, what = self.rnd.randrange(len(HOW)), self.rnd.random()
            if what < 0.05:
                self.prompt(slot, True)
            elif what < 0.08:
                self.prompt(slot, False)
            elif what < 0.15:
                self.dead(self.rnd.randrange(self.b.slots))
            else:
                self.round(slot)


@pytest.fixture(scope="module")
def library() -> d.Library:
    return d.Library(built("inkling2_draft"))


@pytest.mark.parametrize("ranked", [False, True])
def test_many_rounds(library: d.Library, bank: Tensor, ranked: bool) -> None:
    play = Play(library, bank, seed=1, ranked=ranked)
    play.run(300)
    assert not play.wrong, "\n".join(play.wrong[:8])
    print(f"{play.step} launches, {play.rows_seen} rows of rounds that live, {play.further} further blocks for chains that live, {play.refused} times none, {play.told} given tokens that nobody would have chosen")
    assert play.further > 20 and play.refused > 20 and play.told > 5


@pytest.mark.parametrize("ranked", [False, True])
def test_equal_values(library: d.Library, bank: Tensor, ranked: bool) -> None:
    """Greedy, several tokens on several cards with exactly the best value: the lowest one."""
    play = Play(library, bank, seed=2, ranked=ranked)
    play.prompt(0, True)
    for _ in range(12):
        row = play.bank[play.rnd.randrange(48)].clone()
        same = sorted(play.rnd.sample(range(s.TOKENS), 4))
        row[same] = row.max() + 1.0
        row[s.TOKENS :] = row.max() + 5.0  # rows of the table that are no tokens
        play.logits([row])
        chat = play.chats[0]
        play.step += 1
        play.launch(d.Round(step=play.step, slot=0, pos=chat.pos, live=1, token=(ctypes.c_int32 * 8)(chat.certain), chain=chat.chain, after=d.ENDS_HERE), None)
        play.expect("the lowest of equals", play.b.answer(play.step).certain, same[0])
        play.chats[0] = Chat(chat.how, chat.chain + 1, chat.pos + 1, same[0])
    assert not play.wrong, "\n".join(play.wrong[:8])


def test_the_last_of_the_best(library: d.Library, bank: Tensor) -> None:
    """Top-k keeps so many tokens and not one fewer: rounds in which the last one that it lets in is the one to be chosen. In random rounds that is rare, and those of seed 1 had none of it in version 6."""
    play, slot = Play(library, bank, seed=6), 3
    play.prompt(slot, True)
    assert sampling.filtered(HOW[slot]) and 1 < HOW[slot].top_k < 10
    for _ in range(12):
        chat, clear = play.chats[slot], False
        while not clear:
            row = play.bank[play.rnd.randrange(48)].clone()
            best = play.rnd.sample(range(s.TOKENS), chat.how.top_k)
            row[best] = row[: s.TOKENS].max() + 1.0 + 0.1 * torch.arange(len(best), device=row.device)
            t = truth(row, chat.how, chat.pos + 1)
            clear = t.clear and t.token == best[0]
        play.logits([row])
        play.step += 1
        play.launch(d.Round(step=play.step, slot=slot, pos=chat.pos, live=1, token=(ctypes.c_int32 * 8)(chat.certain), chain=chat.chain, after=d.ENDS_HERE), None)
        play.expect("the last of the best", play.b.answer(play.step).certain, best[0])
        play.chats[slot] = Chat(chat.how, chat.chain + 1, chat.pos + 1, best[0])
    assert not play.wrong, "\n".join(play.wrong[:8])


def test_a_card_that_never_comes(library: d.Library, bank: Tensor) -> None:
    """Three cards launch, one does not: they end, name it, and stop their round."""
    play = Play(library, bank, seed=3)
    play.prompt(1, True)
    chat = play.chats[1]
    play.logits([play.bank[0]])
    play.step += 1
    play.launch(d.Round(step=play.step, slot=1, pos=chat.pos, live=1, chain=chat.chain, after=d.ENDS_HERE), None, limit=100_000_000, cards=(0, 1, 3))
    for c in (0, 1, 3):
        assert int(play.b.status[c][:4].view(torch.int32)[0]) & 0xFFFFFFFF == 0xD7A00004
        assert d.get(d.Round, play.b.round[c]).live == 0
        assert d.get(d.Now, play.b.now[c], 1).chain == chat.chain
    assert play.b.answer(play.step).rows == 0


@pytest.mark.parametrize("ranked", (False, True))
@pytest.mark.parametrize("spoiled", (False, True))
def test_a_broken_row(bank: Tensor, spoiled: bool, ranked: bool) -> None:
    """The second of three rows is made of numbers that are none, and one number of its kept features from the third feature on is one too. The stage stops, and its word names the row and the features. What lies
    in rows that are not live counts for nothing (a build that looks at those too is found). Seen in the second full run (2026-12-26, 15:31Z), where the word said neither."""
    play = Play(d.Library(built("inkling2_draft", *(("BREAK=21",) if spoiled else ()))), bank, seed=3, ranked=ranked)
    slot = next(i for i, how in enumerate(HOW) if how.temperature > 0 and not sampling.filtered(how))
    play.prompt(slot, True)
    chat = play.chats[slot]
    play.logits([play.bank[0], torch.full_like(play.bank[0], torch.nan), play.bank[1]])
    feature = torch.randn(8, 8, s.HIDDEN, device=CARD, generator=play.dice).half()
    feature[:, 3:] = torch.nan
    feature[2:5, 1, 4607], feature[5:, 1, 8] = torch.nan, -torch.inf
    for f in play.b.feature:
        f.copy_(feature)
    play.step += 1
    play.launch(d.Round(step=play.step, slot=slot, pos=chat.pos, live=3, token=(ctypes.c_int32 * 8)(chat.certain, 5, 6), chain=chat.chain, after=d.ENDS_HERE), None)
    words = [int(play.b.status[c][:4].view(torch.int32)[0]) & 0xFFFFFFFF for c in range(s.CARDS)]
    print([hex(w) for w in words])
    assert words == [0xD7A102FF if spoiled else 0xD7A102FC] * s.CARDS
    assert play.b.answer(play.step).rows == 0 and all(d.get(d.Round, r).live == 0 for r in play.b.round)


def test_a_block_that_never_comes(bank: Tensor) -> None:
    """With filters, and one block missing on every card (a build for this): the others end and say so. Before 2026-12-26 they waited for ever, and one such test held a card for a day."""
    play = Play(d.Library(built("inkling2_draft", "BREAK=14")), bank, seed=3)
    play.prompt(1, True)
    assert [int(play.b.status[c][:4].view(torch.int32)[0]) & 0xFFFFFFFF for c in range(s.CARDS)] == [0xD7A20000] * s.CARDS


def test_a_slow_card(bank: Tensor) -> None:
    """Card 1 looks at every exchange late, when the others may have gone on to the next one."""
    play = Play(d.Library(built("inkling2_draft", "SLOW=1")), bank, seed=4)
    play.run(100)
    assert not play.wrong, "\n".join(play.wrong[:8])


SPOILED = (*range(1, 14), *range(15, 21))


@pytest.mark.parametrize("n", SPOILED)
def test_spoiled(bank: Tensor, n: int) -> None:
    slow = ("SLOW=1",) if n == 12 else ()  # that fault shows only on a card that reads late
    play = Play(d.Library(built("inkling2_draft", *slow, f"BREAK={n}")), bank, seed=1, ranked=n == 15)
    if n in (1, 6):  # random rounds need not show these
        with pytest.raises(AssertionError) as seen:
            test_equal_values(play.b.lib, bank, False) if n == 1 else test_the_last_of_the_best(play.b.lib, bank)
        print(str(seen.value).splitlines()[0])
        return
    play.run(300, enough=0)  # the first one will do: where cards lose each other, every further launch waits out its limit
    print(play.wrong[0] if play.wrong else "NOT SEEN")
    assert play.wrong


# -- the drafter behind its layers ------------------------------------------------------------------

EXACT = 12  # bits of a weight that hold the published BF16 numbers, all but 1 in 10,000 of them to the last bit (decode/kernels/inkling2_dense/README.md)


@pytest.fixture(scope="module")
def case() -> cases.Case:
    return cases.load("opinion")


def led(case: cases.Case) -> cases.Case:
    """The same blocks as further ones of a chain that lives: their first 1 to 6 guesses are given, each the second choice of the reference and so another token than the drafter would take. What the reference's
    rule (reference/drafter.py, `steps`) makes of the rest is worked out here in FP64, with the published weights; with nothing given it must be the reference's own guesses."""
    path = CASES / "draft/further-opinion.pt"
    if not path.exists():
        with safe_open(HF / "mtp.safetensors", "pt") as f:
            proj, bias, up, up_bias = (f.get_tensor(f"markov_head.{n}").double() for n in ("rnn_proj.weight", "rnn_proj.bias", "hidden_out.weight", "hidden_out.bias"))
            table = f.get_tensor("markov_head.markov_w1.weight").double()
        hidden, last, head = case.want["hidden"][:, 1:].double(), case.want["f_rnn"].double(), Checkpoint(HF).tensor("model.llm.unembed.weight")  # the row of the certain token guesses nothing
        right = torch.cat([hidden.flatten(0, 1).T, up, up_bias[:, None]], 1).to(CARD)
        made = torch.cat([(head[a : a + 4096].to(CARD).double() @ right).cpu() for a in range(0, s.VOCAB, 4096)])[: s.TOKENS]
        n = len(hidden)
        base, fold, fold_bias = made[:, : 7 * n].T.view(n, 7, -1), made[:, 7 * n : -1], made[:, -1]

        def behind(given: list[list[int]]) -> dict[str, Tensor]:
            want = {name: torch.zeros(n, 7, *more, dtype=kind) for name, more, kind in (("pick", (), torch.long), ("sure", (), torch.float64), ("top5_logit", (5,), torch.float64))}
            for i in range(n):
                state, before = torch.zeros(256, dtype=torch.float64), case.blocks[i].token
                for j in range(7):
                    gate, candidate, output = (proj @ torch.cat([state, table[before], hidden[i, j], last[i]]) + bias).chunk(3)
                    state = torch.sigmoid(gate) * state + (1 - torch.sigmoid(gate)) * torch.tanh(candidate)
                    logit = 30.0 * torch.tanh((base[i, j] + fold @ torch.tanh(output) + fold_bias) / 30.0)
                    best = logit.topk(5)
                    before = given[i][j] if j < len(given[i]) else int(best.indices[0])
                    want["pick"][i, j], want["top5_logit"][i, j] = before, best.values
                    want["sure"][i, j] = 0.0 if j < len(given[i]) else float(logit.softmax(0)[before])
            return want

        free = behind([[]] * n)
        assert torch.equal(free["pick"], case.want["pick"]) and float((free["sure"] - case.want["sure"]).abs().max()) < 1e-3
        given = [case.want["top5_token"][i, : 1 + i % 6, 1].tolist() for i in range(n)]
        torch.save((given, behind(given)), path)
    given, want = torch.load(path)
    return replace(case, blocks=[replace(b, under_way=tuple(g)) for b, g in zip(case.blocks, given)], want=case.want | want)


@pytest.fixture(scope="module")
def further(case: cases.Case) -> cases.Case:
    return led(case)


def guessed(lib: d.Library, case: cases.Case, bits: int = EXACT) -> tuple[list[str], float, list[d.Block]]:
    """The head and the seven steps on the reference's own rows of every block: every difference beyond the line, the largest error of the sureness, the guesses."""
    wrong, worst = [], 0.0
    board = d.StepsBoard(lib, dense, dense.Library(built("inkling2_dense")), PACKS, CARD, bits)
    answers, notes = board.run(case.blocks, case.want["hidden"].to(CARD).half(), case.want["f_rnn"].to(CARD).half())
    for n, (a, b) in enumerate(zip(answers, case.blocks)):
        if any(card != notes[n][0] for card in notes[n]) or notes[n][0]["count"] != 7 or notes[n][0]["guess"][:7] != list(a.token[:7]):
            wrong.append(f"the cards' records differ at place {b.pos}")
        want, gap = case.want["pick"][n].tolist(), case.want["top5_logit"][n]
        if (a.chain, a.slot, a.pos, a.count) != (1000 + n, 0, b.pos, 7):
            wrong.append(f"the block's head at place {b.pos}: {a.chain} {a.slot} {a.pos} {a.count}")
        for j in range(7):
            if a.token[j] != want[j]:
                if gap[j, 0] - gap[j, 1] > 0.05 or j < len(b.under_way):
                    wrong.append(f"guess {j + 1} at place {b.pos}: {a.token[j]}, want {want[j]}, {float(gap[j, 0] - gap[j, 1]):.3f} before the next")
                break  # what follows hangs on it
            e = abs(a.sure[j] - float(case.want["sure"][n, j]))
            worst = max(worst, e)
            line = 0.0 if j < len(b.under_way) else 0.5 if bits != EXACT else 0.04 if b.under_way else 0.02  # the 256 numbers a token has here come in 8 bits; behind given tokens that nobody expected less is sure
            if e > line:
                wrong.append(f"sure {j + 1} at place {b.pos}: {a.sure[j]:.3f}, want {float(case.want['sure'][n, j]):.3f}")
    return wrong, worst, answers


@pytest.mark.parametrize("bits", (EXACT, 8))
def test_the_steps(library: d.Library, case: cases.Case, bits: int) -> None:
    wrong, worst, answers = guessed(library, case, bits)
    same = sum(list(a.token[:7]) == case.want["pick"][n].tolist() for n, a in enumerate(answers))
    print(f"{bits} bits: {same} of {len(answers)} blocks with all seven guesses the reference's; sure off by at most {worst:.1e}")
    assert not wrong, f"{len(wrong)}: " + "\n".join(wrong[:10])


def test_the_steps_of_a_further_block(library: d.Library, case: cases.Case, further: cases.Case) -> None:
    """The first guesses are given, and what follows hangs on them."""
    wrong, worst, answers = guessed(library, further)
    other = sum(list(a.token[len(b.under_way) : 7]) != free[len(b.under_way) :].tolist() for a, b, free in zip(answers, further.blocks, case.want["pick"]))
    print(f"{len(answers)} blocks behind 1 to 6 given guesses, {other} of them with another end than the free ones; sure off by at most {worst:.1e}")
    assert not wrong, f"{len(wrong)}: " + "\n".join(wrong[:10])
    assert other > len(answers) // 2


@pytest.mark.parametrize("n, right", ((49, True), (48, False)))
def test_a_block_that_lags(further: cases.Case, n: int, right: bool) -> None:
    """Behind guesses under way a step has one meeting only. One block of the launch comes 13 us late to read in every step: the others must not have written over what it still has to read. On a board this was seen
    at the first further block (2026-12-26 15:00Z); one card that plays all four keeps its blocks closer together and had never shown it."""
    try:
        wrong, _, _ = guessed(d.Library(built("inkling2_draft", f"BREAK={n}")), further)
    except d.GaveUp as e:
        wrong = [str(e)]
    print(wrong[0] if wrong else "nothing wrong")
    assert not wrong if right else wrong


@pytest.mark.parametrize("n, right", ((59, True), (58, False)))
def test_a_block_that_only_listens_lags(library: d.Library, further: cases.Case, n: int, right: bool) -> None:
    """The same with block 64, which makes none of the 768 numbers: nobody hears from it in a step under way. It is there only in the form of a board. Read in the kernel, never seen."""
    rows, answers = (further.want["hidden"].to(CARD).half(), further.want["f_rnn"].to(CARD).half()), []
    try:
        for lib in (library, d.Library(built("inkling2_draft", f"BREAK={n}"))):
            answers.append(d.StepsBoard(lib, dense, dense.Library(built("inkling2_dense")), PACKS, CARD, EXACT).run(further.blocks, *rows, alone=True)[0])
        wrong = [f"place {b.pos}: {list(y.token)}, without the lag {list(x.token)}" for b, x, y in zip(further.blocks, *answers, strict=True) if list(x.token) != list(y.token)]
    except d.GaveUp as e:
        wrong = [str(e)]
    print(wrong[0] if wrong else "nothing wrong")
    assert len(answers) == 2 and not wrong if right else len(answers) == 1 and wrong


@pytest.mark.parametrize("n", range(40, 48))
def test_spoiled_steps(case: cases.Case, further: cases.Case, n: int) -> None:
    try:
        wrong, _, _ = guessed(d.Library(built("inkling2_draft", f"BREAK={n}")), further if n == 47 else case)
    except d.GaveUp as e:  # a sum that is no number, and the launch says so
        wrong = [str(e)]
    print(wrong[0] if wrong else "NOT SEEN")
    assert wrong
