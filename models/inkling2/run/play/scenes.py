# SPDX-License-Identifier: Apache-2.0
"""Random scenes of turns, what must come out of them, and the check. The truth is a second writing of the toy model of toy.h, from its description there."""
from __future__ import annotations

import random
from collections import defaultdict
from dataclasses import dataclass, field, replace

import numpy as np

from models.inkling2.run.diary import Entry, Kind
from models.inkling2.run.plan import Brief, Marks, Pace, Plan, Table
from models.inkling2.run.play.clockwork import CHUNK, End, Keeping, Played, SceneTurn, Way
from models.inkling2.run.trust import BOXES, LONGEST, Trust
from models.inkling2.talk import MATCH, SURE, WRITES

WORDS, FAR, STRETCH, M = 500, 150, 40, 0xFFFFFFFF
OPENERS = ((0, "thinking"), (1, "tool"), (2, "text"), (3, "frame"), (4, "thinking"), (5, "tool"), (6, "text"))  # words of the toy's behind which another kind of text stands


# ---- the toy model, written a second time from its description

def mix(a: int, b: int) -> int:
    x = a ^ (b * 0x9E3779B1 & M)
    x ^= x >> 15
    x = x * 0x85EBCA77 & M
    return x ^ (x >> 13)


@dataclass
class Text:
    """A text that grows by the model's own rule."""

    seed: int
    tokens: list[int]

    def __post_init__(self) -> None:
        self.states: list[list[int]] = [[], [], []]

    def next(self) -> int:
        for p in range(len(self.states[2]), len(self.tokens)):
            x = self.tokens[p] + 1
            for states in self.states:
                one, three = states[p - 1] if p >= 1 else 0, states[p - 3] if p >= 3 else 0
                x = mix(mix(one, three + 1 & M), x)
                states.append(x)
        p = len(self.tokens)
        if p >= FAR and mix(self.seed, p // STRETCH + 7) % 4 == 0:
            return self.tokens[p - FAR]
        return mix(self.states[2][-1], self.seed) % WORDS


def truth(prompt: tuple[int, ...], seed: int, longest: int, stop: tuple[int, ...]) -> list[int]:
    text, answer = Text(seed, list(prompt)), list[int]()
    while len(answer) < longest:
        t = text.next()
        text.tokens.append(t)
        answer.append(t)
        if t in stop:
            break
    return answer


# ---- scenes

def table(rnd: random.Random) -> Table:
    """Any times and any way of sending rows: the words may not depend on them."""
    def pace() -> Pace:
        return Pace(rnd.randint(1, 8), rnd.randint(1, 8), rnd.random() < 0.4, rnd.random() < 0.4, rnd.random() < 0.5, rnd.choice((0.0, 0.0, 0.2, 0.5, 0.8)), rnd.choice((0.0, 0.0, 0.3, 0.6)),
                    rnd.choice((0.0, 1.0, 4.0)), 0, tuple(rnd.random() for _ in range(rnd.choice((0, 0, 3, 7)))))

    def stage() -> tuple[float, ...]:
        fixed, each = rnd.uniform(0.2, 3), rnd.choice((0.0, rnd.uniform(0, 1.5)))
        return (rnd.choice((0.0, 0.05)), *(round(fixed + each * n, 3) for n in range(1, 9)))

    def near() -> tuple[tuple[int, tuple[float, float, float]], ...]:
        fixed, each = rnd.choice((0.0, 1.0, 5.0)), rnd.choice((0.0, 0.05, 1.0))
        return tuple((rows, (fixed + each * rows, 1.2 * fixed + each * rows, fixed + 1.1 * each * rows)) for rows in (1, 8, 64))

    return Table((stage(), stage(), stage()), rnd.choice((0.0, 0.3, 1.2, 4.0)), near(), (rnd.choice((0.0, 5e3)),) * 3, trust(random.Random(rnd.random())), (pace(), pace(), pace(), pace()))


def trust(rnd: random.Random) -> Trust:
    """Any belief in either source, now and then none at all; in three scenes of ten the copies are not used."""
    def chance(never: float) -> float:
        return 0.0 if rnd.random() < never else rnd.uniform(0.3, 1)

    copies, known = rnd.choice((0.1,) * 7 + (1.0,) * 3), range(LONGEST + 1)
    return Trust(tuple((chance(0.05), chance(0.05), chance(0.05)) for _ in range(BOXES)), tuple((chance(copies), chance(copies), chance(copies)) if m >= MATCH[0] else (0.0,) * 3 for m in known),
                 tuple(chance(copies) if m >= MATCH[0] else 0.0 for m in known), rnd.choice((0.0, 0.5, 0.85)), rnd.choice((0.5, 20.0, 1e6)))


def scene(number: int, crowd: bool = False) -> tuple[Plan, Way, list[SceneTurn]]:
    """crowd: with 6 to 12 seats and up to 24 turns, otherwise 5 and 7 at most."""
    rnd = random.Random(number)
    seats = rnd.randint(*((6, 12) if crowd else (1, 5)))
    longest = rnd.choice((90, 300, 700))
    plan = Plan(seats, rnd.randint(1, seats), longest, tuple((n, CHUNK) for n in (64, 16, 4, 1)), table(rnd), 30.0, openers=OPENERS)

    def queue() -> tuple[int, ...]:
        return tuple(rnd.choice((50_000, 700_000, 5_000_000)) for _ in range(4))

    way = Way(rnd.choice((0, 1500, 40_000)), rnd.choice((0, 1500, 40_000)), rnd.choice((0, 9000, 300_000)), tuple((queue(), queue()) for _ in range(3)))
    turns: list[SceneTurn] = []
    shared = tuple(rnd.randrange(WORDS) for _ in range(rnd.choice((0, 3, 80))))
    lengths: list[int] = []  # the most a turn's prompt and answer can come to
    for i in range(rnd.randint(*((8, 24) if crowd else (1, 7)))):
        follows = rnd.randrange(i) if i and rnd.random() < 0.4 else None
        before = 0 if follows is None else lengths[follows]
        room = longest - 1 - before
        if room < 1:
            follows, before, room = None, 0, longest - 1
        own = tuple(rnd.randrange(WORDS) for _ in range(rnd.randint(1, max(1, min(room, rnd.choice((5, 40, 200)))))))
        prompt = own if follows is not None else (shared + own)[: longest - 1]
        answer = rnd.choice((1, 2, 9, 60, 250))  # the long ones quote themselves
        lengths.append(min(longest, before + len(prompt) + answer))
        turns.append(SceneTurn(prompt, rnd.randrange(2**32), answer, tuple(rnd.sample(range(WORDS), rnd.choice((0, 3, 30)))), rnd.randrange(0, 60_000_000),
                               rnd.randrange(0, 200_000_000) if rnd.random() < 0.25 else None, follows))
    plan = in_rounds(random.Random(f"short prompts {number}"), wishing(random.Random(f"wishes {number}"), plan))
    return *kept(random.Random(~number), plan, way), named(random.Random(-number - 2), turns)


def lanes(number: int, chats: int = 6, turns: int = 40, readers: int = 2) -> tuple[Plan, Way, list[SceneTurn]]:
    """Chats that go on turn after turn with a few new tokens and a short answer, beside others that read 400 tokens each time. So one runner sees hundreds of turns and of marks, and a mark that waits
    behind its chunk sees many later ones come and go."""
    rnd, n = random.Random(number), chats + readers
    pace = Pace(1, 2, False, False, True, 0.0, 0.0, 1.0, 0)
    table = Table(((0.0, *(0.1,) * 8),) * 3, 0.02, ((16, (0.3,) * 3),), (0.0,) * 3, Trust.as_it_says(), (pace,) * 4)
    plan = Plan(n + 2, n, 1000, ((64, CHUNK), (16, CHUNK)), table, 10.0, Marks(100, 1), more=64, brief=Brief(40), openers=OPENERS)
    way = Way(0, 0, 0, (((300_000,) * 4, (20_000,) * 4),) * 3, keeping=Keeping(0, 50_000, 0, 64, (n + 2) * 18, 2, number))

    def words(count: int) -> tuple[int, ...]:
        return tuple(rnd.randrange(WORDS) for _ in range(count))

    return plan, way, [SceneTurn(words(rnd.choice((1, 3, 7))), rnd.randrange(2**32), rnd.choice((1, 1, 2, 5)), follows=i - n if i >= n else None) if i % n < chats else
                       SceneTurn(words(400), rnd.randrange(2**32), 1, at_ns=i // n * 10_000_000, marks=(100, 250)) for i in range(turns * n)]


def in_rounds(rnd: random.Random, plan: Plan) -> Plan:
    """In two scenes of three a prompt with few new tokens goes through the stages in rounds."""
    return plan if rnd.random() < 1 / 3 else plan.with_(brief=Brief(rnd.choice((5, 40, 200)), rnd.randint(1, 8)))


def wishing(rnd: random.Random, plan: Plan) -> Plan:
    """In two scenes of three a chain may get further blocks of guesses."""
    if rnd.random() < 1 / 3:
        return plan
    one, two, three, four = (replace(p, low=rnd.choice((0, 1, 1, 2, 5))) for p in plan.table.pace)
    return plan.with_(table=replace(plan.table, pace=(one, two, three, four)))


def kept(rnd: random.Random, plan: Plan, way: Way) -> tuple[Plan, Way]:
    """In two scenes of three there is a store of kept chats, now and then with memory for one long chat only."""
    if rnd.random() < 1 / 3:
        return plan, way
    row = rnd.choice((8, 16, 64))
    one = -(-(plan.longest + 64) // row)  # rows of the longest chat and the largest chunk behind it
    room = Keeping(rnd.choice((0, 200_000, 9_000_000)), rnd.choice((0, 100_000, 30_000_000)), rnd.choice((0, 100_000)), row, one * rnd.choice((1, 1, plan.seats)) + rnd.choice((0, 3)),
                   rnd.randint(1, 3), rnd.randrange(2**32))
    return plan.with_(marks=Marks(rnd.choice((16, 100, 5000)), rnd.choice((1, 4, 30))), more=rnd.choice((8, 40, 400))), replace(way, keeping=room)


def named(rnd: random.Random, turns: list[SceneTurn]) -> list[SceneTurn]:
    """Some turns name places in their prompt where others may part from it."""
    return [t if t.follows is not None or rnd.random() < 0.6 else replace(t, marks=tuple(sorted(rnd.sample(range(1, len(t.prompt)), min(len(t.prompt) - 1, rnd.randint(1, 3)))))) for t in turns]


def hurried(plan: Plan, way: Way, turns: list[SceneTurn], by: float) -> tuple[Plan, Way, list[SceneTurn]]:
    """The same scene, everything in it so many times faster: for stages that take their time in earnest."""
    t = plan.table

    def stages(ms: tuple[float, float, float]) -> tuple[float, float, float]:
        return ms[0] / by, ms[1] / by, ms[2] / by

    def queue(ns: tuple[int, ...]) -> tuple[int, ...]:
        return tuple(int(n / by) for n in ns)

    table = replace(t, round_ms=tuple(tuple(ms / by for ms in stage) for stage in t.round_ms), draft_ms=t.draft_ms / by, near=tuple((rows, stages(ms)) for rows, ms in t.near), far_ms=stages(t.far_ms))
    pieces = way.piece_ns and tuple((queue(work), queue(copies)) for work, copies in way.piece_ns)
    k = way.keeping
    keeping = replace(k, fetch_ns=int(k.fetch_ns / by), save_ns=int(k.save_ns / by), snap_ns=int(k.snap_ns / by))
    return (plan.with_(table=table, patience_s=10.0), replace(way, piece_ns=pieces, keeping=keeping),
            [replace(x, at_ns=int(x.at_ns / by), cancel_ns=None if x.cancel_ns is None else int(x.cancel_ns / by)) for x in turns])


def check(plan: Plan, turns: list[SceneTurn], played: Played) -> None:
    """Whatever the scene: the words are the truth's, each once and in order; the end is the right one; no row leaves for a turn that is over. Where the keeper had no memory left for
    anybody, an answer may end early."""
    assert not played.wrong, played.wrong
    said: dict[int, list[int]] = defaultdict(list)
    ends: dict[int, End] = {}
    remembered: dict[int, set[int]] = defaultdict(set)
    sent: dict[int, tuple[int, int]] = {}  # by step: the turn and the rows of a round that waits for its verdict and whose chain, as far as the host can know, lives
    for e in played.log:
        if e.kind == Kind.SAID:
            said[e.turn] += e.token[: e.count]
            remembered[e.turn].add(e.remembered)
            if e.end:
                ends[e.turn] = End(e.end)
        elif e.kind == Kind.STARTED and e.live:
            assert e.turn not in ends, f"rows for turn {e.turn} after its end"
            if e.size:
                continue  # tokens of a prompt: `replayed` looks at them
            assert not set(e.token[: e.live]) & set(turns[e.turn].stop), f"a row of turn {e.turn} is fed a stop token"
            sent[e.of] = (e.turn, e.live)
            assert sum(n for t, n in sent.values() if t == e.turn) <= 8, f"more than eight rows of turn {e.turn} on their way"
        elif e.kind == Kind.JUDGED and not e.size and (one := sent.pop(e.of, None)) and e.after >= 0:
            sent = {step: s for step, s in sent.items() if s[0] != one[0]}
    narrow = any(e.kind == Kind.WIDENED and not e.live for e in played.log)
    texts: dict[int, tuple[int, ...]] = {}
    for i, t in enumerate(turns):
        prompt = (() if t.follows is None else texts[t.follows] + tuple(said[t.follows])) + t.prompt
        texts[i] = prompt
        longest = min(t.longest, plan.longest - len(prompt))
        right = truth(prompt, t.seed, longest, t.stop)
        assert i in ends, f"turn {i} has no end"
        if ends[i] is End.CANCELLED:
            assert t.cancel_ns is not None and said[i] == right[: len(said[i])] and len(said[i]) < len(right), f"turn {i}"
        elif narrow and ends[i] is End.LENGTH and len(said[i]) < len(right):
            assert said[i] == right[: len(said[i])], f"turn {i}"
        else:
            assert said[i] == right, f"turn {i}"
            assert ends[i] is (End.STOP if right[-1] in t.stop else End.LENGTH)
        assert len(remembered[i]) == 1 and 0 <= min(remembered[i]) < len(prompt)
    tally, (drafter, copy, unseen, strange) = played.tally, replayed(plan, turns, played)
    assert not strange, f"{len(strange)} rounds with other tokens than the prompt has, or other guesses than drafter and copy give together: {strange[:3]}"
    assert (nonzero(tally.drafter), nonzero(tally.copy), tally.unseen) == (drafter, copy, unseen), "the guesses are not counted as the texts show"
    assert nonzero(tally.rounds) == rounds(played), "the rounds are not counted as they were sent and judged"


# ---- the guesses, and what has become of them, worked out again from the diary (run/guesses.h and run/tally.h have the rules)

Counts = dict[tuple[int, ...], int]
SILENT, SAME, ANOTHER, ENDS_HERE, YOUR_OWN, AHEAD = 0, 1, 2, -1, -2, 16


def nonzero(counts: np.ndarray) -> Counts:
    return {tuple(int(i) for i in at): int(counts[tuple(at)]) for at in np.argwhere(counts)}


@dataclass
class Again:
    """What drafter and copy have to say in one chain."""

    text: list[int]  # as it stood when the chain began, the certain token last
    number: int
    guesses: list[int] | None = None  # of the newest block; None: the first has not come
    chances: tuple[float, ...] = ()  # its own; of those that the block before had named already: what that one said
    next: list[tuple[int, float, bool]] = field(default_factory=list)  # for the places behind the text now: the guess, how likely it is held to be right, whether it is the copy's alone
    named: int = 0  # guesses for places below this one have been sent or named
    own: bool = False  # and at this one stage C compares with its block
    wished: bool = False  # a further block has been asked for and has not come

    def __post_init__(self) -> None:
        text, end = self.text, len(self.text) - 1
        self.copied_from, self.match, self.base = 0, 0, end  # base: the place where the newest block stands
        for p in [p for p in range(3, end) if text[p - 3 : p + 1] == text[end - 3 :]][:-17:-1]:  # the last sixteen places where the same four words ended, the latest first
            same = next((n for n in range(32) if n > p or text[p - n] != text[end - n]), 32)
            if same > self.match:
                self.copied_from, self.match = p + 1, same

    def said(self, since: list[int], whole: list[int]) -> tuple[int | None, int | None]:
        """The word of each for the next place, None: silent. since: the right words behind the certain token; whole: the text with them."""
        k, at, way = len(since), self.copied_from, whole[self.base + 1 :]
        drafter = self.guesses[len(way)] if self.guesses and len(way) < len(self.guesses) and self.guesses[: len(way)] == way else None
        return drafter, whole[at + k] if self.match and whole[at : at + k] == since else None

    def hears(self, e: Entry, text: list[int]) -> None:
        """A block has come: the first one at the certain token, or a further one that was wished for, on a word that stands, and it goes on from what the one before had named there."""
        guesses, chances = list(e.token[: e.count]), tuple(e.sure[: e.count])
        if self.guesses is None:
            assert e.pos == self.base, f"chain {self.number}: its first block stands at {e.pos}, its certain token at {self.base}"
        else:
            left, sure = self.guesses[e.pos - self.base :], self.chances[e.pos - self.base :]
            assert self.wished and self.base < e.pos < len(text) and guesses[: len(left)] == left and len(left) < e.count, f"chain {self.number}: a further block at {e.pos}, behind {self.base}"
            chances = sure + chances[len(left) :]
        self.base, self.guesses, self.chances, self.wished = e.pos, guesses, chances, False

    def may_wish(self, text: list[int], behind: int, cut: float, low: int) -> bool:
        """Does a wish for a further block go with the start of the rows below `behind`? If fewer than `low` guesses are left then, all that stand behind the text are the newest block's and that has no
        more, and the chain does not end there because the next one is too unsure."""
        way, named = text + [token for token, *_ in self.next], behind - len(text)
        ends = named < len(self.next) and self.next[named][1] < cut
        return not self.wished and not ends and len(self.next) - named < low and self.guesses is not None and self.guesses == way[self.base + 1 :]


class Believed:
    """How likely a source is right in one kind of text: the table's figure counts like `weight` cases, beside those that have been counted."""

    def __init__(self, trust: Trust, drafter: Counts, copy: Counts, writes: int) -> None:
        self.trust, self._drafter, self._copy, self.writes = trust, drafter, copy, writes

    def _of(self, before: float, counted: Counts, cells: list[tuple[int, ...]]) -> float:
        fell, stood = (sum(counted.get((*cell, how), 0) for cell in cells) for how in (0, 1))
        return (before * self.trust.weight + stood) / (self.trust.weight + fell + stood) if before else 0.0

    def drafter(self, chance: float, other: int) -> float:
        box = int(np.searchsorted(np.array(SURE, np.float32), np.float32(chance), side="right"))
        return self._of(self.trust.drafter[box][other], self._drafter, [(self.writes, place, box, other) for place in range(7)])

    def copy(self, match: int, other: int) -> float:
        return self._of(self.trust.copy[match][other], self._copy, [(self.writes, match - MATCH[0], other)])

    def early(self, match: int) -> float:
        return self._of(self.trust.early[match], self._copy, [(self.writes, match - MATCH[0], other) for other in (SILENT, SAME, ANOTHER)])


def beside(mine: int, theirs: int | None) -> int:
    return SILENT if theirs is None else SAME if theirs == mine else ANOTHER


def joined(c: Again, text: list[int], belief: Believed) -> list[tuple[int, float, bool]]:
    """The guesses behind the text, each place looked at anew from the whole way before it."""
    since, fixed, out = text[len(c.text) :], max(c.named - len(text), 0), list[tuple[int, float, bool]]()
    while len(out) < AHEAD:
        way = since + [token for token, *_ in out]
        drafts, copies = c.said(way, c.text + way)
        waits, match = c.guesses is None and len(way) < 7, min(c.match + len(way), LONGEST)
        mine = 0.0 if drafts is None else belief.drafter(c.chances[len(text) + len(out) - c.base - 1], beside(drafts, copies))
        theirs = 0.0 if copies is None else belief.early(match) if waits else belief.copy(match, beside(copies, drafts))
        token: int | None
        if len(out) < fixed:
            assert len(out) < len(c.next), f"chain {c.number}: a guess for place {len(text) + len(out)} was sent or named that neither drafter nor copy had given"
            token, _, host = c.next[len(out)]
        else:
            only_mine = c.own and c.named >= len(text) and len(out) == fixed
            token = drafts if only_mine or mine >= theirs else copies
            if token is None or (mine if token == drafts else theirs) <= (belief.trust.unheard if waits else 0.0):
                break
            host = token != drafts
        out.append((token, max(mine if token == drafts else 0.0, theirs if token == copies else 0.0), host))
    return out


def unlike(e: Entry, c: Again, text: list[int], cuts: tuple[float, ...]) -> str:
    """What this start should have said otherwise; empty: nothing."""
    end, behind = len(text), e.pos + e.live
    known = {end + i: guess for i, guess in enumerate(c.next)}
    if e.chain != c.number or any(place >= end and place not in known for place in range(e.pos, behind)):
        return f"round {e.of}: rows {e.pos} to {behind - 1} of chain {e.chain}, where chain {c.number} has guesses up to {end + len(c.next) - 1}"
    tokens = [text[p] if p < end else known[p][0] for p in range(e.pos, behind)]
    asked = [known.get(place) for place in range(e.pos + 1, behind + 1)]
    last, unnamed = asked[-1], YOUR_OWN if c.wished or (c.guesses is None and behind - (len(c.text) - 1) <= 7) else ENDS_HERE
    after = {unnamed} if last is None else {last[0]} if last[1] >= max(cuts) else {ENDS_HERE} if last[1] < min(cuts) else {last[0], ENDS_HERE}
    sure = [guess[1] if guess else 0.0 for guess in asked]
    hosted = sum(guess[2] << i for i, guess in enumerate(asked) if guess and (i < e.live - 1 or e.after != ENDS_HERE))
    if list(e.token[: e.live]) != tokens or e.after not in after or e.hosted != hosted or not np.allclose(e.sure[: e.live], sure, rtol=1e-4, atol=1e-6):
        return f"round {e.of} at {e.pos}: {list(e.token[: e.live])}, then {e.after}, of the host {e.hosted}, sure {[round(x, 4) for x in e.sure[: e.live]]}, and not {tokens}, then {after}, {hosted}, {[round(x, 4) for x in sure]}"
    return ""


@dataclass
class Telling:
    """A prompt whose new tokens go through the stages in rounds, as one chain."""

    text: list[int]  # the whole prompt
    start: int  # its first new place
    chain: int
    sent: int
    judged: int

    def unlike(self, e: Entry, most: int) -> str:
        """What this start should have said otherwise; empty: nothing. most: tokens of such a round."""
        place, last = self.sent - self.start, len(self.text)
        behind = min(self.sent + min(most, 8 - place % 8), last)
        want = (self.chain, self.sent, behind - self.sent, place, self.text[self.sent : behind], ENDS_HERE if behind == last else self.text[behind], (1 << behind - self.sent - (behind == last)) - 1 << 16)
        ahead = behind - (self.judged - (self.judged - self.start) % 8)  # rows past what a next turn could go on from if this one were cancelled now
        self.sent = behind
        got = (e.chain, e.pos, e.live, e.first, list(e.token[: e.live]), e.after, e.hosted)
        return "" if got == want and ahead <= 29 else f"round {e.of} of a prompt, {ahead} rows ahead: {got}, and not {want}"


def rounds(played: Played) -> Counts:
    """By the diary's starts and verdicts: [rows, from 1][right words that came of them]. A prompt's tokens are not counted."""
    sent, out = {e.of: e.live for e in played.log if e.kind == Kind.STARTED and e.live and not e.size}, defaultdict[tuple[int, ...], int](int)
    for e in played.log:
        if e.kind == Kind.JUDGED and not e.size and e.of in sent:
            out[sent[e.of] - 1, e.live] += 1
    return dict(out)


def replayed(plan: Plan, turns: list[SceneTurn], played: Played) -> tuple[Counts, Counts, int, list[str]]:
    """By the diary's verdicts and blocks: of the drafter [kind of text][place][box of its own chance][what the copy said][stood], of the copies [kind of text][match][what the drafter said][stood], the
    places that were judged before the host had the block; and the starts that say other guesses than drafter and copy give together, as far as both were known then."""
    drafter, copy, unseen, openers = defaultdict[tuple[int, ...], int](int), defaultdict[tuple[int, ...], int](int), 0, {token: WRITES.index(text) for token, text in plan.openers}
    texts, chains, sits, gone, strange, wishes = dict[int, list[int]](), dict[int, Again](), dict[int, int](), set[int](), list[str](), set[int]()
    begins, told = dict[int, int](), dict[int, Telling]()  # of a turn: its first new place; its prompt, if that goes in rounds
    cuts = tuple(float(np.float32(p.cut)) for p in plan.table.pace)

    def kind(text: list[int]) -> int:
        return next((openers[x] for x in reversed(text) if x in openers), 0)

    def guess_on(c: Again, text: list[int]) -> None:
        c.next = joined(c, text, Believed(plan.table.trust, drafter, copy, kind(text)))

    def prompt(turn: int) -> list[int]:
        before = turns[turn].follows
        return [*(() if before is None else texts.get(before) or prompt(before)), *turns[turn].prompt]  # a turn that was cancelled in the queue has written nothing behind its prompt

    for e in played.log:
        if e.kind == Kind.FETCHED:
            sits[e.slot], texts[e.turn], begins[e.turn] = e.turn, prompt(e.turn), e.pos
        elif e.kind == Kind.SAID and e.end:
            gone.add(e.turn)
        elif e.kind == Kind.WISHED:
            c = chains[e.turn]
            assert e.chain == c.number and c.guesses is not None and e.pos == c.base + len(c.guesses), f"a wish for chain {e.chain} behind {e.pos}, where chain {c.number} has its last block at {c.base}"
            wishes.add(e.turn)
        elif e.kind == Kind.STARTED and e.size:
            assert plan.brief
            one = told.setdefault(e.turn, Telling(texts[e.turn], begins[e.turn], e.chain, begins[e.turn], begins[e.turn]))
            strange += filter(None, [one.unlike(e, plan.brief.rows)])
        elif e.kind == Kind.STARTED and e.live:
            c, wish = chains[e.turn], e.turn in wishes
            if wish not in {c.may_wish(texts[e.turn], e.pos + e.live, cut, p.low) for cut, p in zip(cuts, plan.table.pace)}:
                strange.append(f"round {e.of} at {e.pos}, {e.live} rows: {'a' if wish else 'no'} wish for a further block with it")
            wishes.discard(e.turn)
            c.wished |= wish
            strange += filter(None, [unlike(e, c, texts[e.turn], cuts)])
            c.named, c.own = e.pos + e.live + (e.after >= 0), e.after == YOUR_OWN
        if not (e.kind == Kind.BLOCKED or (e.kind == Kind.JUDGED and e.live)) or (turn := sits[e.slot]) in gone:
            continue
        text = texts[turn]
        if e.kind == Kind.BLOCKED:
            assert chains[turn].number == e.chain
            chains[turn].hears(e, text)
            guess_on(chains[turn], text)
            continue
        if first := turn in told and told[turn].chain == e.chain and not e.size:
            told[turn].judged += e.live
            if e.after < 0:
                continue
        for right in () if first or e.size else e.token[: e.live]:
            c = chains[turn]
            since = text[len(c.text) :]
            writes, (drafts, copies) = kind(text), c.said(since, text)
            unseen += c.guesses is None and len(since) < 7
            if drafts is not None:
                in_block = len(text) - c.base - 1
                box = int(np.searchsorted(np.array(SURE, np.float32), np.float32(c.chances[in_block]), side="right"))
                drafter[writes, in_block, box, beside(drafts, copies), int(drafts == right)] += 1
            if copies is not None:
                copy[writes, min(c.match + len(since), MATCH[-1]) - MATCH[0], beside(copies, drafts), int(copies == right)] += 1
            text.append(right)
            c.next = c.next[1:]
        if first or e.size:
            text.append(e.after)
        if e.after >= 0:
            chains[turn] = Again(list(text), e.chain + 1, named=len(text) - 1)
        guess_on(chains[turn], text)
    return dict(drafter), dict(copy), unseen, strange
