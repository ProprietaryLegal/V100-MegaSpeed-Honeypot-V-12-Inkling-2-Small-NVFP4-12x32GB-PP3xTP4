# SPDX-License-Identifier: Apache-2.0
"""The running frame in small: the host, the boards A, B, C, what lies between them, and every step any of them can take next.

A board is one thing here (its four cards against each other are board.py's); a graph runs in one step, but for the drafter's part on C, which the verdict does not wait for. The host
may do whatever the frame allows: any cut of a chain into rounds, any guess, right or wrong, any moment. So what holds here holds for every host that keeps the rules.

A memory cell holds the text its row stood for, its own token included. A row believes a text too (`Round.text`, which no card knows): it looks at the cells of all places before its own, and
in a ring at the last `window`, and is spoiled if one of them holds another text. Spoiled rows leave spoiled cells. No wrong word may go out: that is, no verdict with a spoiled row behind it.

A chain that lives gets a further block of guesses when the host wishes for one (`further`): the host may wish at any moment, once it has read the newest block and has sent nothing but that
block's own guesses; from then on it sends nothing else up to the block's last guess. With `tears` a block's words and its flag are two steps, for the card that writes and for the host that copies.

Steps are not numbered. A ring with places by step % n is a row of what is written and not read yet: writing a place that is still to be read is the same as the row growing past n."""
from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import NamedTuple

from models.inkling2.engine.model.toy import NOTHING, add, follows, last, other, size, upto, written
from models.inkling2.engine.model.walk import Broken, Label

A, B, C = range(3)
ENDS, OWN = -3, -4  # inkling2_abi.h: EndsHere, YourOwn (-1, -2 there; but Python's hash(-1) is hash(-2), and the walk tells states apart by their hash)
EMPTY, SPOILED = 0, -3  # cells; every other number is a text
ROUND, CHUNK = "r", "k"  # graphs in a line


@dataclass(frozen=True, slots=True)
class Size:
    """The numbers of the frame made small; the real ones behind them."""

    rows: int = 2  # of a round (8, common 1 to 3)
    lot: int = 4  # places of a chain whose rows wait together for the drafter's memory (8)
    ahead: int = 4  # rows of a conversation that wait for a verdict (8)
    guesses: int = 3  # of a block (7)
    places: int = 2  # landing places between two boards (4)
    starts: int = 2  # ring of starts (64)
    verdicts: int = 2  # ring of verdicts (64)
    window: int = 2  # places a row looks back in a ring (1,023 of keys, 3 of the histories)
    ring: int = 6  # places of that ring (1,088 and 32)
    line: int = 2  # graphs launched on a board and not ended (2)
    chunk: int = 2  # rows of a chunk of reading (4,096)
    heaps: int = 2  # landing sets for chunks (2)


@dataclass(frozen=True, slots=True)
class Rules:
    """What the frame prescribes. rules.py takes them away one by one."""

    dead_stop_at_c: bool = True  # C does nothing for a round whose chain does not live
    dead_pass_b: bool = True  # B hands a round on without rows if its chain is over by the host's word, which may come too late for that, but never too early
    older_only: bool = True  # and only a chain older than the one that lives by that word is over
    now_with_verdict: bool = True  # the living chain's number is raised when the verdict goes out, not when the graph ends
    within_lot: bool = True  # a round never crosses a multiple of `lot` places of its chain
    under_way: int | None = -1  # rounds started and not ended on the next board; -1: as many as there are landing places; None: no limit
    slot_in_order: bool = True  # rounds and chunks of a slot run in the same order on every board
    before_first_place: bool = True  # places before 0 are nothing, whatever their cell holds
    new_number: bool = True  # a turn's first chain is given a number that no round under way can have
    own_block: bool = True  # YourOwn is compared with the guess for that place, not with its neighbour
    let_go: bool = True  # a graph that waits gets a start without rows when there is nothing to do
    margin: bool = True  # a seat's text is kept only as far back as its rings still hold the rows before it
    behind_mark: bool = True  # a conversation that was brought into its seat is kept only from its mark on: of the rings no more was saved than a row there looks at
    old_verdicts_first: bool = True  # the answer to a prompt is heard after the verdicts that were written before it
    stop_not_fed: bool = True  # no row is fed a token that ends the turn
    keep_what_entered: bool = True  # a seat's text is kept only as far as its rows have entered the drafter's memory
    empties_travel: bool = True  # a round without rows is handed on too, so that all boards count alike
    dead_answered: bool = True  # C says something about every round, a dead one too
    only_wanted: bool = True  # never more rows than tokens are still wanted
    quiet_before_bring: bool = True  # a saved conversation is copied into a slot on a board only when no graph that names the slot is before it or in it
    wish_for_living: bool = True  # C makes a further block only if the wish names the chain that lives
    wish_of_this_block: bool = True  # and only if it names the last guess of C's own block, so that a wish is answered once
    goes_on: bool = True  # a further block begins with the guesses of the one before it that are under way
    further_enters: bool = True  # with a further block too, what waits in the store enters the drafter's memory
    own_under_way: bool = True  # the host wishes only while it has sent nothing but its newest block's own guesses, and sends nothing else up to the last of them
    stands_there: bool = True  # the host takes a block's guesses for the places behind the block's own place, not behind the chain's certain token
    place_in_flag: bool = True  # a block's flag is its chain and its place, not its chain alone
    verdicts_before_use: bool = True  # a block that was copied is used behind the verdicts that lay there when it was copied


class Turn(NamedTuple):
    prompt: int  # a text
    answer: int  # tokens
    stop: bool = False  # it ends because its last token is a stop token, which the host cannot know; otherwise because that many were asked for
    may_cancel: bool = False
    after: int = -1  # the turn that must be gone before this one comes
    saved: int = 0  # so many places of its prompt lie in host memory from an earlier turn; the copy engines bring them, in a queue of their own


# ---- what travels


class Round(NamedTuple):
    """ink::Round. `text`: all tokens up to its last live row's. A chunk's `first` is not used on the cards; here it says whose turn it is."""

    slot: int
    pos: int
    live: int
    chain: int
    first: int
    after: int
    text: int


class Flight(NamedTuple):
    """A round or a chunk behind a board: bit i of `bad`: row i is spoiled. `passes`: B has let the round go without rows; the host does not know that, and keeps its order as before."""

    of: Round
    bad: int
    passes: bool = False


class Verdict(NamedTuple):
    slot: int
    chain: int
    rows: int
    over: bool
    text: int  # after it
    bad: bool


class First(NamedTuple):
    """The answer to the last chunk of a prompt. older: verdicts written before it that the host has not heard."""

    chain: int
    text: int
    bad: bool
    older: int


class Block(NamedTuple):
    """ink::Block: guesses for the places behind `pos`, whose token is certain. Chain and place are its flag."""

    chain: int
    pos: int
    token: tuple[int, ...]

    @property
    def last(self) -> int:
        return self.pos + len(self.token)


class Wish(NamedTuple):
    """ink::Wish: all guesses of this chain up to place `last` are the newest block's own; a further block, please."""

    chain: int
    last: int


class Copy(NamedTuple):
    """The host copies a block (only with `tears`). It has seen the flag; then `block` is what it has copied, and `older` verdicts lay there that it has not heard."""

    seat: int
    flag: tuple[int, int]
    block: Block | None = None
    older: int = 0


# ---- what stands


class Memory(NamedTuple):
    far: tuple[int, ...]  # keys and values by place, layers that see everything
    near: tuple[int, ...]  # by place % ring: local layers and the histories


class Now(NamedTuple):
    """What C knows of a slot."""

    chain: int
    text: int  # what is certain, the next row's token included
    block: Block | None  # the chain's newest, on the cards; None: its first is not made yet


class Chain(NamedTuple):
    number: int
    start: int
    sent: int  # the text its rows were fed so far
    after: int  # what the last round said about the next place


class Talk(NamedTuple):
    is_: str  # waits, reads, writes, gone
    seat: int
    text: int  # certain; its last token is not fed yet when it writes
    read: int  # places in chunks so far
    chain: Chain | None


class Seat(NamedTuple):
    held: bool
    text: int  # when it rests: the rows that stand in it
    high: int  # one past the highest place ever written
    alive: int  # the chain that lives there after the verdicts heard so far
    given: int  # the highest number a chain there has or will have
    low: int  # the mark its conversation was brought from; 0: it was read here from its first token


class World(NamedTuple):
    # the host's own
    talks: tuple[Talk, ...]
    seats: tuple[Seat, ...]
    flights: tuple[tuple[Round, int], ...]  # started, verdict not heard; whose turn
    reads: tuple[tuple[Round, int], ...]  # last chunks whose answer is not heard; whose turn
    door: tuple[int, int]  # rounds started, graph not launched yet on B, on C
    seen: tuple[Block | None, ...]  # its copy of `block`
    # queues and pinned memory
    line: tuple[str, str, str]
    starts: tuple[Round, ...]
    land: tuple[tuple[Flight, ...], tuple[Flight, ...]]
    verdicts: tuple[Verdict | None, ...]  # None: a place that C passed over, its flag still that of an older round
    block: tuple[Block | None, ...]
    fed: tuple[Round, ...]
    heap: tuple[tuple[Flight, ...], tuple[Flight, ...]]
    first: tuple[First, ...]
    # the cards' own
    mem: tuple[tuple[Memory, ...], ...]  # [board][slot]
    now: tuple[Now, ...]
    store: tuple[tuple[int, ...], ...]  # [slot][lot]: rows that wait for the drafter's memory
    drafter: tuple[tuple[int, ...], ...]  # [slot][place]: its keys
    making: int  # the slot whose block C works at, -1: none
    known: int  # and so many guesses under way that it goes on from
    late: tuple[Now, int] | None  # a living chain that is not raised yet (without `now_with_verdict`), and its slot
    bring: tuple[tuple[int, int], ...] = ()  # (board, slot) into which saved rows are still to be copied
    lost: int = 0  # rounds that B still waits for although A has not handed them on (without `empties_travel`)
    wish: tuple[Wish, ...] = ()  # [seat], pinned
    flag: tuple[tuple[int, int], ...] = ()  # [seat], pinned: chain and place of `block`, written behind its words (only with `tears`)
    copy: Copy | None = None


Move = tuple[Label, "World | Broken"]


def put[T](t: tuple[T, ...], at: int, value: T) -> tuple[T, ...]:
    return (*t[:at], value, *t[at + 1 :])


class Frame:
    """One small world: its size, its rules, its turns, one seat a slot."""

    def __init__(self, turns: tuple[Turn, ...], slots: int = 1, size_: Size = Size(), rules: Rules = Rules(), copies: bool = True, reads: bool = True, lines: bool = False, holes: bool = False,
                 further: bool = False, tears: bool = False) -> None:
        """copies: the host has guesses of its own (a passage copied from the prompt) and needs no block to go on. reads: False when every prompt has been read before the
        world begins. lines: graphs are launched into lines, A's ahead of their start, so that a graph can wait in front of another; without them a board runs whatever lies
        before it and may be run, which is every order that lines can bring about. holes: a drafter that looks at foreign rows is no fault (it only guesses badly).
        further: the host may wish for further blocks of a chain that lives. tears: a block is written and copied in two steps each."""
        self.turns, self.slots, self.z, self.rules, self.copies, self.reads, self.lines, self.holes = turns, slots, size_, rules, copies, reads, lines, holes
        self.further, self.tears = further, tears
        self.truth = tuple(written(t.prompt, t.answer) for t in turns)
        self.longest = max(size(t) for t in self.truth) + 1
        self.allowed = size_.places if rules.under_way == -1 else rules.under_way

    # ---- the beginning and the end

    def begin(self) -> World:
        z, none = self.z, Memory((EMPTY,) * self.longest, (EMPTY,) * self.z.ring)
        w = World(
            talks=tuple(Talk("waits", -1, t.prompt, 0, None) for t in self.turns), seats=(Seat(False, NOTHING, 0, 0, 0, 0),) * self.slots, flights=(), reads=(), door=(0, 0), seen=(None,) * self.slots, line=("", "", ""),
            starts=(), land=((), ()), verdicts=(), block=(None,) * self.slots, fed=(), heap=((), ()), first=(), mem=((none,) * self.slots,) * 3, now=(Now(0, NOTHING, None),) * self.slots,
            store=((EMPTY,) * z.lot,) * self.slots, drafter=((EMPTY,) * self.longest,) * self.slots, making=-1, known=0, late=None, wish=(Wish(0, 0),) * self.slots, flag=((0, 0),) * self.slots)
        return w if self.reads else self._read_before(w)

    def _read_before(self, w: World) -> World:
        """Turn i writes in slot i, its prompt read, its first token chosen, a block made for its first chain."""
        z = self.z
        for i, t in enumerate(self.turns):
            n, text = size(t.prompt), add(t.prompt, follows(t.prompt))
            cells = tuple(upto(text, p + 1) if p < n else EMPTY for p in range(self.longest))
            near = [EMPTY] * z.ring
            for p in range(n):
                near[p % z.ring] = cells[p]
            w = w._replace(talks=put(w.talks, i, Talk("writes", i, text, n, Chain(1, n, t.prompt, OWN))), seats=put(w.seats, i, Seat(True, NOTHING, n, 1, 1, 0)),
                           mem=tuple(put(m, i, Memory(cells, tuple(near))) for m in w.mem), now=put(w.now, i, Now(1, text, None)), drafter=put(w.drafter, i, cells))
        return w

    def done(self, w: World) -> bool:
        return all(t.is_ == "gone" for t in w.talks) and not (w.flights or w.reads or w.fed or any(w.heap) or any(w.line) or w.making >= 0 or w.starts or any(w.land) or w.verdicts or w.first or w.bring)

    # ---- every step

    def moves(self, w: World) -> list[Move]:
        out: list[Move] = []
        cards = (self.a_runs, self.b_runs, self.c_runs, self.c_drafts, self.copies_bring)
        host = (self.host_hears, self.host_wishes, self.host_starts, self.host_launches, self.host_reads, self.host_cancels)
        for step in (*cards, *((self.host_copies,) if w.copy and not w.copy.block else host)):  # one thread: while it copies it does nothing else
            out.extend(step(w))
        return out

    # -- the boards

    def rows(self, m: Memory, r: Round, bad: int, chunk: bool = False) -> tuple[Memory, int]:
        """The live rows of a round go through a board: each writes its cells and looks at those before its own. A round's rows are all written before one of them looks back, so
        that a ring must have room for them too; a chunk looks at what stood there before it."""
        far, near, z, rules, live = list(m.far), list(m.near), self.z, self.rules, r.live
        own = [r.text >> 2 * (live - 1 - i) for i in range(live)]
        old = m.near if chunk else near
        for i, text in enumerate(own):
            far[r.pos + i] = near[(r.pos + i) % z.ring] = text
        for i, text in enumerate(own):
            p = r.pos + i
            good = not bad >> i & 1 and all(far[q] == text >> 2 * (p - q) for q in range(p))
            for q in range(p - z.window, p):
                if not good:
                    break
                if chunk and q >= r.pos:
                    continue  # a row of its own chunk, looked at above
                if q >= 0:
                    good = old[q % z.ring] == text >> 2 * (p - q)
                elif not rules.before_first_place:
                    good = old[q % z.ring] == EMPTY
            if not good:
                bad |= 1 << i
                far[p] = SPOILED
                if near[p % z.ring] == text:
                    near[p % z.ring] = SPOILED
        return Memory(tuple(far), tuple(near)), bad

    def _ends(self, w: World, board: int) -> tuple[str, str, str]:
        return put(w.line, board, w.line[board][1:]) if self.lines or board == A else w.line

    def _next(self, w: World, board: int, kind: str) -> bool:
        """May this board run a graph of this kind now? A runs in the order in which the host writes; B and C, without lines, in any order that the host's rules leave open."""
        if self.lines or board == A:
            return w.line[board][:1] == kind
        if kind == ROUND:
            return board == C or self.allowed is None or len(w.flights) - self.open_on_b(w) < self.allowed
        k = w.heap[board - 1][0].of
        return (board == C or len(w.heap[1]) < self.z.heaps) and not self._lacks_rows(w, board, k) and not (self.rules.slot_in_order and any(f.of.live and f.of.slot == k.slot for f in w.land[board - 1]))

    def _sits(self, w: World, slot: int) -> int:
        """Whose turn has the slot now; -1: nobody's."""
        return next((i for i, t in enumerate(w.talks) if t.seat == slot and t.is_ != "gone"), -1)

    def _lacks_rows(self, w: World, board: int, k: Round) -> bool:
        """A chunk of the turn whose saved rows are still to come to this board."""
        return (board, k.slot) in w.bring and k.first == self._sits(w, k.slot)

    def _hand_on(self, w: World, board: int, f: Flight) -> World | Broken:
        if len(w.land[board]) >= self.z.places:
            return Broken("ring", f"{'AB'[board]} writes a landing place whose round {'BC'[board]} has not taken yet")
        return w._replace(land=put(w.land, board, (*w.land[board], f)))

    def a_runs(self, w: World) -> Iterator[Move]:
        if w.starts and self._next(w, A, ROUND):
            r = w.starts[0]
            w1 = w._replace(starts=w.starts[1:], line=self._ends(w, A))
            f = Flight(r, 0)
            if r.live:
                m, bad = self.rows(w.mem[A][r.slot], r, 0)
                w1, f = w1._replace(mem=put(w.mem, A, put(w.mem[A], r.slot, m))), Flight(r, bad)
            if r.live or self.rules.empties_travel:
                yield ("A runs a round",), self._hand_on(w1, A, f)
            else:
                yield ("A runs an empty round and hands nothing on",), w1._replace(lost=w.lost + 1)
        if w.fed and self._next(w, A, CHUNK) and not self._lacks_rows(w, A, w.fed[0]):
            yield ("A reads a chunk",), self._chunk(w._replace(fed=w.fed[1:]), A, Flight(w.fed[0], 0))

    def b_runs(self, w: World) -> Iterator[Move]:
        if w.land[0] and self._next(w, B, ROUND) and not w.lost:  # the flag it waits for is that of a later round
            r, bad, _ = w.land[0][0]
            w1 = w._replace(land=put(w.land, 0, w.land[0][1:]), line=self._ends(w, B))
            if r.live and self.rules.dead_pass_b and r.chain < w.seats[r.slot].alive + (not self.rules.older_only):
                yield ("B lets a round pass",), self._hand_on(w1, B, Flight(r, 0, True))
            else:
                if r.live:
                    m, bad = self.rows(w.mem[B][r.slot], r, bad)
                    w1 = w1._replace(mem=put(w.mem, B, put(w.mem[B], r.slot, m)))
                yield ("B runs a round",), self._hand_on(w1, B, Flight(r, bad))
        if w.heap[0] and self._next(w, B, CHUNK):
            yield ("B reads a chunk",), self._chunk(w._replace(heap=put(w.heap, 0, w.heap[0][1:])), B, w.heap[0][0])

    def _chunk(self, w: World, board: int, f: Flight) -> World | Broken:
        m, bad = self.rows(w.mem[board][f.of.slot], f.of, f.bad, chunk=True)
        if len(w.heap[board]) >= self.z.heaps:
            return Broken("ring", f"{'AB'[board]} writes a landing set whose chunk {'BC'[board]} has not taken yet")
        return w._replace(mem=put(w.mem, board, put(w.mem[board], f.of.slot, m)), heap=put(w.heap, board, (*w.heap[board], Flight(f.of, bad))), line=self._ends(w, board))

    def c_runs(self, w: World) -> Iterator[Move]:
        if w.making >= 0:
            return
        if w.land[1] and self._next(w, C, ROUND):
            yield ("C judges a round",), self._judge(w._replace(land=put(w.land, 1, w.land[1][1:])), w.land[1][0])
        if w.heap[1] and self._next(w, C, CHUNK):
            yield ("C reads a chunk",), self._answer(w._replace(heap=put(w.heap, 1, w.heap[1][1:])), w.heap[1][0])

    def _say(self, w: World, v: Verdict | None) -> World | Broken:
        if len(w.verdicts) >= self.z.verdicts:
            return Broken("ring", "C writes a verdict over one the host has not heard")
        return w._replace(verdicts=(*w.verdicts, v))

    def _judge(self, w: World, f: Flight) -> World | Broken:
        r, now, z = f.of, w.now[f.of.slot], self.z
        if not r.live or f.passes or (r.chain != now.chain and self.rules.dead_stop_at_c):
            if r.live and not self.rules.dead_answered:
                return self._say(w._replace(line=self._ends(w, C)), None)
            return self._say(w._replace(line=self._ends(w, C)), Verdict(r.slot, now.chain, 0, False, now.text, False))
        m, bad = self.rows(w.mem[C][r.slot], r, f.bad)
        own = [r.text >> 2 * (r.live - 1 - i) for i in range(r.live)]
        store = list(w.store[r.slot])
        for i, text in enumerate(own):
            store[(r.first + i) % z.lot] = SPOILED if bad >> i & 1 else text
        after, stood, over = r.after, 0, False
        if after == OWN:
            after = self.word(now.block, r.pos + r.live + (not self.rules.own_block))
        wrong = own[0] != now.text  # a row nobody was waiting for: a wrong guess, or one row too many or too few
        while stood < r.live and not over:
            text = own[stood]
            wrong |= bool(bad >> stood & 1)
            chosen = follows(text)
            stood += 1
            over = chosen != (last(own[stood]) if stood < r.live else after)
        text = add(own[stood - 1], chosen)
        w = self._say(w._replace(mem=put(w.mem, C, put(w.mem[C], r.slot, m)), store=put(w.store, r.slot, tuple(store))), Verdict(r.slot, now.chain, stood, over, text, wrong))
        if type(w) is Broken:
            return w
        place = r.first + stood
        waiting = (place - 1) % z.lot + 1
        further = not over and self._wished(w, r.slot, r.pos + stood)
        known = w.wish[r.slot].last - r.pos - stood if further else 0
        if over or waiting == z.lot or (further and self.rules.further_enters):  # what waits enters the drafter's memory
            w = self._enter(w, r.slot, r.pos + stood - waiting, tuple(store[:waiting]))
        if further:
            return w._replace(now=put(w.now, r.slot, now._replace(text=text)), making=r.slot, known=known)
        if not over:
            return w._replace(now=put(w.now, r.slot, now._replace(text=text)), line=self._ends(w, C))
        raised = Now(now.chain + 1, text, None)
        if not self.rules.now_with_verdict:
            return w._replace(late=(raised, r.slot), making=r.slot)
        return w._replace(now=put(w.now, r.slot, raised), making=r.slot)

    def _wished(self, w: World, slot: int, place: int) -> bool:
        """A chain goes on, and its next row stands at `place`. Does the host wish for a further block there?"""
        wish, now = w.wish[slot], w.now[slot]
        return (now.block is not None and place <= wish.last and (wish.chain == now.chain or not self.rules.wish_for_living)
                and (wish.last == now.block.last or not self.rules.wish_of_this_block))

    def copies_bring(self, w: World) -> Iterator[Move]:
        """The copy engines write a saved conversation into its slot on one board. They have a queue of their own: only the host's rules keep them behind the rounds of the turn before."""
        for job in w.bring:
            board, slot = job
            whose, upto_here = self._sits(w, slot), range(board)  # what is on its way to this board, or to one before it
            rounds = (*w.starts, *(f.of for b in upto_here for f in w.land[b]))
            chunks = (*w.fed, *(f.of for b in upto_here for f in w.heap[b]))
            old = any(r.live and r.slot == slot for r in rounds) or any(k.slot == slot and k.first != whose for k in chunks) or (board == C and w.making == slot)
            if self.rules.quiet_before_bring and old:
                continue
            t = w.talks[whose] if whose >= 0 else None
            w1 = w._replace(bring=tuple(j for j in w.bring if j != job))
            if t:
                m, n = w.mem[board][slot], self.turns[w.talks.index(t)].saved
                far, near = list(m.far), list(m.near)
                for p in range(n):
                    far[p] = upto(t.text, p + 1)
                    if p >= n - self.z.window:
                        near[p % self.z.ring] = far[p]
                w1 = w1._replace(mem=put(w.mem, board, put(w.mem[board], slot, Memory(tuple(far), tuple(near)))))
                if board == C:
                    w1 = self._enter(w1, slot, 0, tuple(far[:n]))
            yield ("copy engines bring the saved rows to", board), w1

    def _enter(self, w: World, slot: int, at: int, rows: tuple[int, ...]) -> World:
        d = w.drafter[slot]
        return w._replace(drafter=put(w.drafter, slot, (*d[:at], *rows, *d[at + len(rows) :])))

    def _answer(self, w: World, f: Flight) -> World | Broken:
        """A chunk on C. After the last one of a prompt: its first token, a new chain, a block."""
        k = f.of
        m, bad = self.rows(w.mem[C][k.slot], k, f.bad, chunk=True)
        w = w._replace(mem=put(w.mem, C, put(w.mem[C], k.slot, m)))
        w = self._enter(w, k.slot, k.pos, tuple(SPOILED if bad >> i & 1 else k.text >> 2 * (k.live - 1 - i) for i in range(k.live)))
        if k.after != ENDS:
            return w._replace(line=self._ends(w, C))
        text = add(k.text, follows(k.text))
        return w._replace(first=(*w.first, First(k.chain, text, bool(bad >> k.live - 1 & 1), len(w.verdicts))), now=put(w.now, k.slot, Now(k.chain + 1, text, None)), making=k.slot)

    def c_drafts(self, w: World) -> Iterator[Move]:
        """The block for a chain that has just begun, or a further one for a chain that lives, which goes on from the guesses under way. How many of its own guesses are right is anybody's choice."""
        if w.making < 0:
            return
        slot = w.making
        if w.late:
            w = w._replace(now=put(w.now, slot, w.late[0]), late=None)
        done = w._replace(making=-1, known=0, line=self._ends(w, C))
        lies = w.block[slot]
        if self.tears and lies and (lies.chain, lies.pos) != w.flag[slot]:
            return (yield ("C raises the block's flag",), done._replace(flag=put(w.flag, slot, (lies.chain, lies.pos))))
        now, pos = w.now[slot], size(w.now[slot].text) - 1
        whose = next((i for i, t in enumerate(w.talks) if t.is_ in ("reads", "writes") and t.seat == slot), None)
        seen = w.drafter[slot]
        if whose is not None and not self.holes and any(seen[p] != upto(now.text, p + 1) for p in range(pos)):  # for a turn that is gone nobody minds
            return (yield ("C makes a block",), Broken("drafter", "the drafter looks at a row that is not the text's"))
        given = now.block.token[pos - now.block.pos :][: w.known] if now.block and self.rules.goes_on else ()
        for right, tokens in self.guesses(now.text, given):
            block = Block(now.chain, pos, tokens)
            label: Label = ("C makes a further block", pos, len(given), right) if now.block else ("C makes a block", right)
            yield label, (w if self.tears else done)._replace(block=put(w.block, slot, block), now=put(w.now, slot, now._replace(block=block)))

    def guesses(self, text: int, given: tuple[int, ...]) -> Iterator[tuple[int, tuple[int, ...]]]:
        """Every block behind this text that begins with the given guesses, and how many of its guesses are right. Behind the wrong one it goes on as the toy would, so if one of the given ones is wrong
        there is one way to go on."""
        right = 0
        for i, token in enumerate(given):
            right += right == i and token == follows(text)
            text = add(text, token)
        sound = right == len(given)
        for wrong in range(len(given), self.z.guesses + 1) if sound else (self.z.guesses,):
            behind, own = text, list[int]()
            for i in range(len(given), self.z.guesses):
                own.append(other(behind) if i == wrong else follows(behind))
                behind = add(behind, own[-1])
            yield (wrong if sound else right), (*given, *own)

    @staticmethod
    def word(block: Block | None, place: int) -> int:
        """The block's guess for this place. Where it has none, the chain ends."""
        return block.token[place - block.pos - 1] if block and block.pos < place <= block.last else ENDS

    # -- the host hears

    def host_hears(self, w: World) -> Iterator[Move]:
        if w.verdicts and w.verdicts[0]:
            yield ("host hears a verdict",), self._hear(w)
        if w.first and (not w.first[0].older or not self.rules.old_verdicts_first):
            yield ("host hears the first token",), self._hear_first(w)
        if self.tears:
            yield from self.host_copies(w)
            return
        for i, t in enumerate(w.talks):
            if t.is_ == "writes" and (block := w.block[t.seat]) and self._is_due(w, t, (block.chain, block.pos)):
                yield ("host copies the block of seat", t.seat), self._goes_by(w, i, block)

    def due(self, w: World, t: Talk) -> tuple[int, int] | None:
        """The block this turn still waits for: its chain, and a place that it stands behind. A chain's first one, or a further one that was wished for."""
        c, block = t.chain, w.seen[t.seat]
        if not block or block.chain != c.number:
            return c.number, c.start - 1
        return (block.chain, block.pos) if w.wish[t.seat] == (block.chain, block.last) else None

    def _is_due(self, w: World, t: Talk, flag: tuple[int, int]) -> bool:
        due = self.due(w, t)
        return due is not None and flag[0] == due[0] and (flag[1] > due[1] or not self.rules.place_in_flag)

    def _goes_by(self, w: World, i: int, block: Block) -> World | Broken:
        """The host uses a block that was due, if it fits: the first at the chain's certain token, a further one within the reach of the one before and on from its guesses."""
        t = w.talks[i]
        old = w.seen[t.seat]
        if not old or old.chain != block.chain:
            fits = block.pos == t.chain.start
        else:
            on = block.pos - old.pos
            fits = 0 < on <= len(old.token) and old.token[on:] == block.token[: len(old.token) - on]
        return w._replace(seen=put(w.seen, t.seat, block)) if fits else Broken("count", "a block that does not fit its chain")

    def host_copies(self, w: World) -> Iterator[Move]:
        """Word by word: it sees the flag, copies what stands behind it, hears the verdicts that lie there, and only then goes by what it has copied, if that is still waited for."""
        c = w.copy
        if not c:
            for t in w.talks:
                if t.is_ == "writes" and self._is_due(w, t, w.flag[t.seat]):
                    yield ("host sees the flag of the block in seat", t.seat), w._replace(copy=Copy(t.seat, w.flag[t.seat]))
        elif not c.block:
            yield ("host has copied the block's words",), w._replace(copy=c._replace(block=w.block[c.seat], older=len(w.verdicts)))
        elif not c.older or not self.rules.verdicts_before_use:
            w = w._replace(copy=None)
            whose = next((i for i, t in enumerate(w.talks) if t.is_ == "writes" and t.seat == c.seat), -1)
            if whose < 0 or not self._is_due(w, w.talks[whose], c.flag):
                yield ("host lets go of the block it has copied",), w
            elif (c.block.chain, c.block.pos) != c.flag:
                yield ("host goes by the block it has copied",), Broken("block", "the host goes by a block that was written over while it was copied")
            else:
                yield ("host goes by the block it has copied",), self._goes_by(w, whose, c.block)

    def _hear(self, w: World) -> World | Broken:
        v, (r, i) = w.verdicts[0], w.flights[0]
        w = w._replace(verdicts=w.verdicts[1:], flights=w.flights[1:], first=tuple(f._replace(older=max(0, f.older - 1)) for f in w.first),
                       copy=w.copy._replace(older=max(0, w.copy.older - 1)) if w.copy else None)
        if not r.live:
            return Broken("count", "a verdict with rows for an empty round") if v.rows else w
        seat, t = w.seats[r.slot], w.talks[i]
        if v.chain != seat.alive:
            return Broken("count", "host and C do not agree which chain lives")
        if r.chain != seat.alive:
            return Broken("count", "a verdict with rows for a dead round") if v.rows else w
        if not v.rows:
            return Broken("count", "no rows for a living round")
        if not v.over and (v.rows < r.live or r.after == ENDS):
            return Broken("count", "a chain goes on where its round has ended it")
        if v.over:
            w = w._replace(seats=put(w.seats, r.slot, seat._replace(alive=seat.alive + 1)))
        return self._take(w, i, v.text, v.bad, v.over) if t.is_ == "writes" and t.seat == r.slot else w

    def _hear_first(self, w: World) -> World | Broken:
        f, (k, i) = w.first[0], w.reads[0]
        w = w._replace(first=w.first[1:], reads=w.reads[1:], seats=put(w.seats, k.slot, w.seats[k.slot]._replace(alive=k.chain + 1)))
        t = w.talks[i]
        if t.is_ != "reads" or t.seat != k.slot:
            return w
        return self._take(w._replace(talks=put(w.talks, i, t._replace(is_="writes"))), i, f.text, f.bad, True)

    def _take(self, w: World, i: int, text: int, bad: bool, over: bool) -> World | Broken:
        """New words of a turn that lives."""
        t, truth = w.talks[i], self.truth[i]
        n = size(text)
        if bad or n > size(truth) or n <= size(t.text) or upto(truth, n) != text:
            return Broken("word", "a word goes out that the model did not write there")
        chain = Chain(w.seats[t.seat].alive, n - 1, upto(text, n - 1), OWN) if over else t.chain
        if n == size(truth):
            return self._leave(w, i, t._replace(text=text, chain=chain))
        return w._replace(talks=put(w.talks, i, t._replace(text=text, chain=chain)))

    def _leave(self, w: World, i: int, t: Talk) -> World:
        """The turn is over; its seat rests at once with the places that stand in it. The rows of a chain that still goes on wait in the store since its last multiple of `lot`."""
        if t.seat >= 0:
            fed = t.read
            if t.is_ == "writes":
                fed = size(t.text) - 1
                if self.rules.keep_what_entered:
                    fed -= (fed - t.chain.start) % self.z.lot
            w = w._replace(seats=put(w.seats, t.seat, w.seats[t.seat]._replace(held=False, text=upto(t.text, fed))))
        return w._replace(talks=put(w.talks, i, Talk("gone", -1, NOTHING, 0, None)))

    def host_cancels(self, w: World) -> Iterator[Move]:
        for i, t in enumerate(w.talks):
            if self.turns[i].may_cancel and t.is_ in ("reads", "writes"):
                yield ("host cancels turn", i), self._leave(w, i, t)

    # -- the host starts rounds

    def open_on_b(self, w: World) -> int:
        """Rounds started and not ended on B. Of C the host counts a round as ended when it has heard the verdict: `flights` are those it has not heard."""
        return len(w.starts) + len(w.land[0])

    def host_starts(self, w: World) -> Iterator[Move]:
        if self.allowed is not None and self.open_on_b(w) >= self.allowed:
            return
        asleep = w.line[A].count(ROUND) - len(w.starts)  # graphs of A that wait for a start
        if self.lines and asleep <= 0:
            return
        if len(w.starts) >= self.z.starts:
            if self.allowed is None:
                yield ("host starts a round",), Broken("ring", "the host writes a start over one that A has not read")
            return
        line = w.line if self.lines else put(w.line, A, w.line[A] + ROUND)
        for i, t in enumerate(w.talks):
            if t.is_ == "writes":
                for r in self.next_rounds(w, i, t):
                    seat = w.seats[t.seat]
                    end = r.pos + r.live
                    yield (("host starts", i, r.pos, r.live, r.chain, r.after), w._replace(
                        talks=put(w.talks, i, t._replace(chain=t.chain._replace(sent=r.text, after=r.after))), starts=(*w.starts, r), flights=(*w.flights, (r, i)),
                        seats=put(w.seats, t.seat, seat._replace(high=max(seat.high, end))), line=line, door=self._at_the_doors(w)))
        if self.lines and self.rules.let_go:
            nobody = Round(0, 0, 0, 0, 0, ENDS, NOTHING)
            yield ("host starts an empty round",), w._replace(starts=(*w.starts, nobody), flights=(*w.flights, (nobody, -1)), door=self._at_the_doors(w))

    def _at_the_doors(self, w: World) -> tuple[int, int]:
        return (w.door[0] + 1, w.door[1] + 1) if self.lines else w.door

    def host_wishes(self, w: World) -> Iterator[Move]:
        """The host has read the newest block, and nothing but that block's own guesses is under way: it may ask for a further one. next_rounds keeps the promise that goes with it."""
        for i, t in enumerate(w.talks if self.further else ()):
            if t.is_ == "writes" and t.chain.after != ENDS and not self.due(w, t):
                block, sent = w.seen[t.seat], t.chain.sent if t.chain.after < 0 else add(t.chain.sent, t.chain.after)
                own = size(sent) - 1 <= block.last and all(last(upto(sent, p + 1)) == self.word(block, p) for p in range(block.pos + 1, size(sent)))
                if own or not self.rules.own_under_way:
                    yield ("host wishes for a block behind the one of turn", i, block.last), w._replace(wish=put(w.wish, t.seat, Wish(block.chain, block.last)))

    def next_rounds(self, w: World, i: int, t: Talk) -> Iterator[Round]:
        """Every round that may go next for this turn."""
        c, z, truth = t.chain, self.z, self.truth[i]
        begun, judged = size(c.sent), size(t.text) - 1  # the next place; the rows below `judged` have had their verdict
        first = begun - c.start
        block, due = w.seen[t.seat], self.due(w, t) is not None
        if block and block.chain != c.number:
            block = None
        promised = block.last if block and due and self.rules.own_under_way else -1  # up to this place the block's own guesses and no others
        if block and not self.rules.stands_there:
            block = block._replace(pos=c.start)
        if begun == judged:
            row = upto(t.text, begun + 1)
        elif c.after >= 0:
            row = add(c.sent, c.after)
        elif c.after == OWN and self.word(block, begun) != ENDS:
            row = add(c.sent, self.word(block, begun))
        else:
            return
        room = min(z.rows, judged + z.ahead - begun, z.lot - first % z.lot if self.rules.within_lot else z.rows)

        def behind(text: int) -> Iterator[int]:
            """What may be guessed behind this text."""
            own = self.word(block, size(text))
            if self.copies and size(text) > promised:
                yield follows(text)
                if size(text) <= size(truth) and text == upto(truth, size(text)):  # nothing behind a wrong guess matters: one way to go on is enough
                    yield other(text)
            elif own != ENDS:
                yield own

        def may_feed(text: int) -> bool:
            if self.turns[i].stop:
                return size(text) < self.longest and not (self.rules.stop_not_fed and text == truth)
            return size(text) < (size(truth) if self.rules.only_wanted else self.longest)

        def grow(text: int, live: int) -> Iterator[Round]:
            if not may_feed(text):
                return
            unnamed = due and self.word(block, size(text)) == ENDS if block else first + live - 1 < z.guesses  # C may have a word there that the host has not read
            for after in (ENDS, *([OWN] if unnamed else []), *behind(text)):
                yield Round(t.seat, begun, live, c.number, first, after, text)
            if live < room:
                for token in behind(text):
                    yield from grow(add(text, token), live + 1)

        if room > 0:
            yield from grow(row, 1)

    # -- the host launches

    def host_launches(self, w: World) -> Iterator[Move]:
        if not self.lines:
            return
        z = self.z
        if len(w.line[A]) < z.line and w.line[A].count(ROUND) == len(w.starts):  # nothing goes behind a graph that waits for the host
            yield ("host launches a round on A",), w._replace(line=put(w.line, A, w.line[A] + ROUND))
        for s in (B, C):
            if len(w.line[s]) >= z.line:
                continue
            door = w.door[s - 1]
            if door and (s == C or self.allowed is None or len(w.flights) - door < self.allowed):
                yield (("host launches a round on", s), w._replace(line=put(w.line, s, w.line[s] + ROUND), door=put(w.door, s - 1, door - 1)))
            came = w.heap[s - 1]
            if (k := w.line[s].count(CHUNK)) < len(came):
                older = door and any(r.live and r.slot == came[k].of.slot for r, _ in w.flights[-door:])
                full = s == B and w.line[B].count(CHUNK) + len(w.heap[1]) >= z.heaps
                if not full and not (older and self.rules.slot_in_order):
                    yield (("host launches a chunk on", s), w._replace(line=put(w.line, s, w.line[s] + CHUNK)))

    # -- the host reads

    def host_reads(self, w: World) -> Iterator[Move]:
        """The next chunk of a turn. The first one brings the turn its seat."""
        if len(w.fed) + len(w.heap[0]) >= self.z.heaps or (self.lines and (len(w.line[A]) >= self.z.line or w.line[A].count(ROUND) > len(w.starts))):
            return
        for i, t in enumerate(w.talks):
            if t.is_ == "reads" and t.read < size(t.text):
                yield ("host reads on for turn", i), self._read(w, i, t)
            elif t.is_ == "waits" and (self.turns[i].after < 0 or w.talks[self.turns[i].after].is_ == "gone"):
                for s, seat in enumerate(w.seats):
                    if not seat.held:
                        kept, saved = self.kept(seat, t.text), self.turns[i].saved
                        if saved <= kept:
                            w1, seat = w, seat._replace(high=seat.high if kept else 0, low=seat.low if kept else 0)
                        elif any(j[1] == s for j in w.bring):
                            continue
                        else:
                            w1, seat, kept = w._replace(bring=(*w.bring, (A, s), (B, s), (C, s))), seat._replace(high=saved, low=saved), saved
                        w1 = w1._replace(seats=put(w.seats, s, seat._replace(held=True, text=NOTHING)))
                        yield ("host gives a seat to turn", i, s, kept), self._read(w1, i, t._replace(is_="reads", seat=s, read=kept))

    def kept(self, seat: Seat, prompt: int) -> int:
        """Places of the prompt that need not be read again; its last token always is, its row chooses the first word."""
        most = min(size(seat.text), size(prompt) - 1)
        same = max(n for n in range(most + 1) if upto(prompt, n) == upto(seat.text, n))
        gone = self.rules.margin and same < seat.high - (self.z.ring - self.z.window) or self.rules.behind_mark and same < seat.low
        return 0 if gone else same

    def _read(self, w: World, i: int, t: Talk) -> World:
        seat, whole = w.seats[t.seat], size(t.text)
        live = min(whole - t.read, self.z.chunk)
        end = t.read + live
        chain = max(seat.alive, seat.given) + self.rules.new_number
        k = Round(t.seat, t.read, live, chain, i, ENDS if end == whole else OWN, upto(t.text, end))
        ends = end == whole
        return w._replace(fed=(*w.fed, k), line=put(w.line, A, w.line[A] + CHUNK), talks=put(w.talks, i, t._replace(read=end)), reads=(*w.reads, (k, i)) if ends else w.reads,
                          seats=put(w.seats, t.seat, seat._replace(high=max(seat.high, end), given=chain + 1 if ends else seat.given)))


def say(label: Label) -> str:
    """A step in words."""
    what, *n = label
    if what == "host starts":
        turn, pos, live, chain, after = n
        then = {ENDS: "the chain ends there", OWN: "then your own guess"}.get(after, f"then token {after}")
        return f"host starts a round of turn {turn}: {live} row{'s' if live > 1 else ''} from place {pos}, chain {chain}, {then}"
    if what == "C makes a block" and n:
        return f"C makes a block, {n[0]} guesses right"
    if what == "C makes a further block":
        return f"C makes a further block at place {n[0]}, on from {n[1]} guesses under way, {n[2]} guesses right"
    if what == "host wishes for a block behind the one of turn":
        return f"host wishes for a further block of turn {n[0]}, whose newest ends at place {n[1]}"
    if what == "host gives a seat to turn":
        return f"host gives seat {n[1]} to turn {n[0]} ({n[2]} places kept) and writes its first chunk"
    if what in ("host launches a round on", "host launches a chunk on", "copy engines bring the saved rows to"):
        return f"{what} {'ABC'[n[0]]}"
    return " ".join(str(x) for x in label)
