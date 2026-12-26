# SPDX-License-Identifier: Apache-2.0
"""Are a board's edges right? send and take: the bytes that arrive are the bytes that were sent. start: the published embedding, FP64 arithmetic and the maker's first rows.

All cards' memory may lie on one card (RTX 3090): their launches then run at the same time in queues of their own. Each check returns what is wrong, or nothing.
"""
from __future__ import annotations

import ctypes
import time
from dataclasses import dataclass, field

import torch

from hop import BLOCKS, CARDS, HIDDEN, HISTORY, LAGS, NO_QUARTER, NO_ROUND, NO_SUCH_TOKEN, NO_WORD, PLACES, ROWS, STARTS, TOO_LATE, First, Library, Round, Send, Start, State, Take

SLOTS, SOON, LONG = 3, 1 << 26, 1 << 31  # ticks: 50 ms, and 1.5 s where this busy machine's processor has a part in it
FILL = 0x7F
STRIP, TILES = 2304, ROWS * 20  # hop.cu: bytes of one row's quarter; strips of a place: 20 a row at the most
STRIPS_END, FLAGS_AT = TILES * STRIP, (TILES * STRIP + 320 + 127) // 128 * 128  # in a Place: the strips, the head of 320 bytes, a line of 128 bytes for each flag


@dataclass
class Card:
    """One card's memory at a board's edge; everything full of 0x7f at first, as the engine's memory is."""

    lib: Library = field(repr=False)
    number: int
    device: torch.device

    def __post_init__(self) -> None:
        def take(dtype: torch.dtype, *shape: int) -> torch.Tensor:
            t = torch.empty(shape, dtype=dtype, device=self.device)
            t.view(torch.uint8).fill_(FILL)
            return t
        self.round = take(torch.int32, ctypes.sizeof(Round) // 4)
        self.x = take(torch.float16, 3, ROWS, HIDDEN)
        self.partial = take(torch.float32, ROWS, HIDDEN)
        self.blocks = take(torch.float16, BLOCKS, ROWS, HIDDEN)
        self.features = take(torch.float16, BLOCKS, ROWS, HIDDEN)
        self.scores = take(torch.float32, 1, ROWS, BLOCKS)
        self.rings = take(torch.float16, SLOTS, 2, HISTORY, HIDDEN)
        self.before = take(torch.float16, LAGS, HIDDEN)
        self.now = torch.zeros(SLOTS, 2, dtype=torch.int32, device=self.device)
        self.status = torch.zeros(1, dtype=torch.int32, device=self.device)
        self.counts = torch.zeros(self.lib.bytes("counts"), dtype=torch.uint8, device=self.device)  # of start or take
        self.relay = torch.full((self.lib.bytes("relay") + 128,), 255, dtype=torch.uint8, device=self.device)
        self.count = torch.zeros(1, dtype=torch.int32, device=self.device)  # of send
        self.queue = torch.cuda.Stream(self.device)

    def named(self) -> dict[str, torch.Tensor]:
        return {"round": self.round, "x": self.x, "partial": self.partial, "blocks": self.blocks, "features": self.features, "scores": self.scores, "before": self.before}

    def state(self, asks: int, done: int, taps: int) -> State:
        return State(self.round.data_ptr(), self.x.data_ptr(), self.partial.data_ptr(), self.blocks.data_ptr(), self.features.data_ptr(), self.scores.data_ptr(), asks, done, taps)

    def call(self, lib: Library, name: str, args: ctypes.Structure) -> None:
        """A launch in this card's own queue, behind everything that the test has put into the card's memory: that goes through torch's queue, and a fast launch would overtake it."""
        torch.cuda.default_stream(self.device).synchronize()
        lib.call(name, args, self.queue)

    def first(self) -> First:
        return First(self.rings[0, 1].data_ptr(), self.rings[0].numel() * 2, self.before.data_ptr())


def aligned(t: torch.Tensor, n: int = 128) -> int:
    return (t.data_ptr() + n - 1) // n * n


def begin(k: Card, step: int, slot: int, pos: int, live: int, chain: int = 0, tokens: tuple[int, ...] = ()) -> None:
    words = [step, slot, pos, live, *tokens, *([7] * (ROWS - len(tokens))), chain, 0, -1, 0]
    k.round.copy_(torch.tensor(words, dtype=torch.int32))


class Edge:
    """Two boards and what lies between them. direct: the places are in the receivers' own memory, else in pinned host memory. older: what the sending board itself has been given (inputs, blocks,
    features): that lies in places of its own, where the board before it has put it, here the same cards; blocks and features of it are not sent again."""

    def __init__(self, lib: Library, senders: list[torch.device], takers: list[torch.device], shape: tuple[int, int, int], direct: bool, older: tuple[int, int, int] | None = None) -> None:
        self.lib, self.shape, self.older = lib, shape, older
        self.a, self.b = ([Card(lib, r, d) for r, d in enumerate(ds)] for ds in (senders, takers))
        n = lib.bytes("places") + 128
        self.places = [torch.full((n,), 255, dtype=torch.uint8, device=k.device) if direct else torch.full((n,), 255, dtype=torch.uint8).pin_memory() for k in self.b or self.a]
        self.older_places = [torch.full((n,), 255, dtype=torch.uint8).pin_memory() for _ in self.b] if older else None

    def send(self, cards: tuple[int, ...] = (0, 1, 2, 3)) -> None:
        _, done, taps = self.older or (0, 0, 0)
        for r in cards:
            k = self.a[r]
            if self.older:
                k.call(self.lib, "send", Send(k.state(*self.older), r, 0, 0, k.count.data_ptr(), aligned(self.older_places[r])))
            k.call(self.lib, "send", Send(k.state(*self.shape), r, done, taps, k.count.data_ptr(), aligned(self.places[r])))

    def take(self, cards: tuple[int, ...] = (0, 1, 2, 3), limit: int = LONG, now: bool = False, alive: list[torch.Tensor] | None = None) -> None:
        """alive: for each card the host's words on which chain lives in each slot."""
        for r in cards:
            k = self.b[r]
            relays = (ctypes.c_void_p * CARDS)(*(aligned(o.relay) for o in self.b))
            k.call(self.lib, "take", Take(k.state(*self.shape), r, aligned(self.places[r]), aligned(self.older_places[r]) if self.older else None, *(self.older or (0, 0, 0)), relays,
                                          k.counts.data_ptr(), k.now.data_ptr() if now else None, 2, alive[r].data_ptr() if alive else None, SLOTS if alive else 0, k.first(), k.status.data_ptr(), limit))

    def wait(self) -> None:
        for k in (*self.a, *self.b):
            k.queue.synchronize()


def raw(t: torch.Tensor) -> torch.Tensor:
    return t.contiguous().view(torch.uint8)


def fill(k: Card, seed: int) -> None:
    """Other bits in everything that can travel, the same for every card of a board, any pattern but those that stand for something."""
    g = torch.Generator(k.device).manual_seed(seed)
    for t in (k.x, k.partial, k.blocks, k.features, k.scores):
        v = t.view(torch.int32)
        v.copy_(torch.randint(-(1 << 31), (1 << 31) - 1, v.shape, generator=g, device=k.device, dtype=torch.int64).int())


def rows_travel(lib: Library, senders: list[torch.device], takers: list[torch.device], shape: tuple[int, int, int], direct: bool = False,
                lives: tuple[int, ...] = (8, 1, 2, 3, 8, 8, 1, 1, 5, 8, 7, 2, 2, 3, 1, 8, 4, 6, 8, 1), older: tuple[int, int, int] | None = None) -> list[str]:
    """Hand-over after hand-over, more than there are places: every live row whole on all four cards, nothing else touched, and what the sending board was only given not sent again."""
    e, bad, (asks, done, taps) = Edge(lib, senders, takers, shape, direct, older), [], shape
    for k in e.b:
        k.rings.copy_(torch.arange(k.rings.numel() // HIDDEN, device=k.device).view(SLOTS, 2, HISTORY, 1).half().expand_as(k.rings))
    for n, live in enumerate(lives):
        slot, pos = n % SLOTS, (0, 2, 30, 1000)[n % 4]
        for k in e.a:
            fill(k, n)
            begin(k, n + 1, slot, pos, live, chain=n)
        for k in e.b:
            for t in k.named().values():
                t.view(torch.uint8).fill_(FILL)
        if n % 2:
            e.take(), e.send()  # the receiver waits for the sender
        else:
            e.send(), e.take()
        e.wait()
        want = e.a[0]
        for k in e.b:
            for name, t, w in (("x", k.x[:asks], want.x[:asks]), ("partial", k.partial[None], want.partial[None]), ("blocks", k.blocks[:done], want.blocks[:done]),
                               ("features", k.features[:taps], want.features[:taps]), ("scores", k.scores, want.scores)):
                rows = ROWS if name == "scores" else live
                if not torch.equal(raw(t[:, :rows]), raw(w[:, :rows]).to(k.device)):
                    bad.append(f"hand-over {n}, card {k.number}: {name} did not arrive as sent")
                if rows < ROWS and not bool((raw(t[:, rows:]) == FILL).all()):
                    bad.append(f"hand-over {n}, card {k.number}: a dead row of {name} was written")
            for name, t in (("x", k.x[asks:]), ("blocks", k.blocks[done:]), ("features", k.features[taps:])):
                if t.numel() and not bool((raw(t) == FILL).all()):
                    bad.append(f"hand-over {n}, card {k.number}: {name} beyond what travels was written")
            if not torch.equal(k.round.cpu(), want.round.cpu()):
                bad.append(f"hand-over {n}, card {k.number}: the round is another")
            lags = [0.0 if pos - LAGS + r < 0 else float(slot * 2 * HISTORY + HISTORY + (pos - LAGS + r) % HISTORY) for r in range(LAGS)]
            if not torch.equal(k.before, torch.tensor(lags, device=k.device).half()[:, None].expand(LAGS, HIDDEN)):
                bad.append(f"hand-over {n}, card {k.number}: the rows before are not {lags}, but {k.before[:, 0].tolist()}")
            if int(k.status):
                bad.append(f"hand-over {n}, card {k.number}: status {int(k.status) & 0xFFFFFFFF:08x}")
        if bad:
            return bad
    if older:
        given = [*range(asks + 2, asks + 2 + older[1]), *range(asks + 2 + done, asks + 2 + done + older[2])]
        for k, p in zip(e.b, e.places):
            strips = aligned_bytes(p)[: lib.bytes("places")].view(PLACES, -1)[:, :STRIPS_END].reshape(PLACES, TILES // ROWS, -1)
            if not bool((strips[:, given] == 255).all()) or bool((strips[:, asks + 2 + older[1]] == 255).all()):
                bad.append(f"card {k.number}: strips that the board before had only been given were sent again, or its own were not")
    return bad


def flags_behind_bytes(lib: Library, senders: list[torch.device], rounds: int = 300) -> list[str]:
    """Whoever sees the flag of a round's head, which is raised last, finds all its strips. The host looks itself, as fast as it can, at the last word of each, while the cards' own engines keep the
    wire full: without a fence a strip in a few thousand comes late then, and without that load often none in 38,400."""
    e, live, bad = Edge(lib, senders, [], (3, 6, 5), False), 2, 0
    engines = [(torch.cuda.Stream(k.device), torch.zeros(1 << 20, dtype=torch.uint8, device=k.device), torch.empty(1 << 20, dtype=torch.uint8).pin_memory()) for k in e.a]
    size, count = lib.bytes("places") // PLACES, sum(e.shape) + 2
    memory = [aligned_bytes(p)[: size * PLACES].numpy().view("int32").reshape(PLACES, -1) for p in e.places]
    at = (torch.arange(count)[:, None] * ROWS + torch.arange(live)).flatten().numpy() * (STRIP // 4) + STRIP // 4 - 1
    flag = (FLAGS_AT + 128 * TILES) // 4
    for n in range(1, rounds + 1):
        for k in e.a:
            for t in (k.x, k.partial, k.blocks, k.features):
                t.view(torch.int32).fill_(n)
            begin(k, n, 0, 40, live)
        for k in e.a:
            torch.cuda.default_stream(k.device).synchronize()
        for stream, of, to in engines:
            with torch.cuda.stream(stream):
                to.copy_(of, non_blocking=True)
        e.send()
        for place in memory:
            until = time.monotonic() + 5
            while place[n % PLACES, flag] != n and time.monotonic() < until:
                pass
            bad += int((place[n % PLACES, at] != n).sum())
        e.wait()
    return [f"{bad} of {rounds * count * live * len(e.a)} strips had not come when the flag of the head had"] if bad else []


def aligned_bytes(t: torch.Tensor) -> torch.Tensor:
    return t[aligned(t) - t.data_ptr() :]


def strips_come_late(lib: Library, senders: list[torch.device], takers: list[torch.device]) -> list[str]:
    """The head is there and its strips are not yet: the takers wait for each strip's own flag. The host plays the slow wire: it lays down what the kernel has sent, the head first, the strips
    while the takers already run, their flags last."""
    e, live = Edge(lib, senders, takers, (1, 3, 2), False), 4
    for k in e.a:
        fill(k, 1), begin(k, 1, 0, 40, live)
    e.send(), e.wait()
    size = lib.bytes("places") // PLACES
    places = [aligned_bytes(p)[size : 2 * size] for p in e.places]  # of round 1
    sent = [p.clone() for p in places]
    strips, flags = STRIPS_END, slice(FLAGS_AT, FLAGS_AT + 128 * (TILES + 1))
    for p, was in zip(places, sent):
        p.fill_(255)
        p[strips : FLAGS_AT] = was[strips : FLAGS_AT]  # the head
        p[flags.stop - 128 : flags.stop] = was[flags.stop - 128 : flags.stop]  # its flag, the last one
    e.take()
    time.sleep(0.02)
    for p, was in zip(places, sent):
        p[:strips] = was[:strips]
    for p, was in zip(places, sent):
        p[flags] = was[flags]
    e.wait()
    return [f"card {k.number}: status {int(k.status) & 0xFFFFFFFF:08x}, or the partial was taken before it had come" for k in e.b
            if int(k.status) or not torch.equal(raw(k.partial[:live]), raw(e.a[0].partial[:live]).to(k.device))]


def two_rounds_in_the_relay(lib: Library, senders: list[torch.device], takers: list[torch.device]) -> list[str]:
    """A fast card may bring its quarters of the next round while a slow one still reads those of this one, so two rounds lie beside each other: after rounds 1 and 2 the flags of both are there."""
    e, live, bad = Edge(lib, senders, takers, (1, 3, 2), False), 2, []
    for n in (1, 2):
        for k in e.a:
            fill(k, n), begin(k, n, 0, 40, live)
        e.send(), e.take(), e.wait()
    for k in e.b:
        flag = aligned_bytes(k.relay)[2 * CARDS * TILES * STRIP :][: 2 * TILES * CARDS * 4].contiguous().view(torch.int32).view(2, TILES, CARDS)
        others = [c for c in range(CARDS) if c != k.number]
        there = [flag[n % 2, :live][:, others] for n in (1, 2)]
        if not all(bool((f == n).all()) for n, f in zip((1, 2), there)):
            bad.append(f"card {k.number}: the flags of rounds 1 and 2 are {[f.tolist() for f in there]}")
    return bad


def idle_and_dead(lib: Library, senders: list[torch.device], takers: list[torch.device]) -> list[str]:
    """Of a round with live = 0 the head arrives and nothing else; so it is with one of a chain that no longer lives, whose live is 0 then; the next one of the right chain arrives whole. More of them
    than there are places."""
    e, bad = Edge(lib, senders, takers, (1, 3, 2), False), []
    for n, (live, chain) in enumerate(((0, 0), (3, 5), (0, 5), (2, 4), (0, 4), (0, 5), (2, 6), (0, 5), (0, 5), (4, 5), (0, 5), (1, 5)), 1):
        for k in e.a:
            fill(k, n), begin(k, n, 1, 40, live, chain=chain)
        for k in e.b:
            k.now[1, 0] = 5
            for t in k.named().values():
                t.view(torch.uint8).fill_(FILL)
        e.send(), e.take(now=True, limit=SOON), e.wait()
        lives = live if chain == 5 else 0
        for k in e.b:
            if [int(v) for v in k.round[:4]] != [n, 1, 40, lives] or int(k.status):
                bad.append(f"round {n} of chain {chain}, card {k.number}: the head is {k.round[:4].tolist()}, status {int(k.status) & 0xFFFFFFFF:08x}")
            if lives and not torch.equal(raw(k.partial[:lives]), raw(e.a[0].partial[:lives]).to(k.device)):
                bad.append(f"round {n}, card {k.number}: the partial did not arrive")
            if not lives and not all(bool((raw(t) == FILL).all()) for name, t in k.named().items() if name != "round"):
                bad.append(f"round {n}, card {k.number}: something was written for a round that brings no row")
        if bad:
            return bad
    return bad


def dead_by_word(lib: Library, senders: list[torch.device], takers: list[torch.device]) -> list[str]:
    """By the host's word on which chain lives in a slot a round of an older one gets live = 0 on all four cards and brings nothing; the chain it names, and a later one, of which it does not know yet,
    arrive whole. Cards 1 to 3 see words that say the opposite, as it may be when the word changes while they read: they have to go by card 0's. It begins last, so that what it said of the round
    eight before still lies there."""
    e, bad = Edge(lib, senders, takers, (1, 3, 2), False), []
    words = [torch.zeros(SLOTS + 1, dtype=torch.int32).pin_memory() for _ in takers]
    rounds = ((2, 5, 5), (3, 5, 6), (2, 7, 6), (0, 5, 9), (3, 6, 7), (1, 6, 9), (2, 9, 9), (4, 8, 9), (2, 5, 6), (3, 6, 6), (1, 5, 6), (2, 6, 6), (3, 9, 9), (1, 9, 9), (2, 2**31 - 1, -(2**31)), (2, 3, 3))
    for n, (live, chain, alive) in enumerate(rounds, 1):
        slot, lives = n % SLOTS, live if chain in (alive, alive + 1) else 0
        for k in e.a:
            fill(k, n), begin(k, n, slot, 40, live, chain=chain)
        for k in e.b:
            for t in k.named().values():
                t.view(torch.uint8).fill_(FILL)
        for w in words:
            w[:] = chain + 1 if lives else chain - 1
        words[0][slot] = alive
        e.send(), e.take((1, 2, 3), alive=words)
        time.sleep(0.002)
        e.take((0,), alive=words), e.wait()
        for k in e.b:
            if [int(v) for v in k.round[:4]] != [n, slot, 40, lives] or int(k.status):
                bad.append(f"round {n} of chain {chain} where {alive} lives, card {k.number}: the head is {k.round[:4].tolist()}, status {int(k.status) & 0xFFFFFFFF:08x}")
            if lives and not torch.equal(raw(k.partial[:lives]), raw(e.a[0].partial[:lives]).to(k.device)):
                bad.append(f"round {n}, card {k.number}: the partial did not arrive")
            if not lives and not all(bool((raw(t) == FILL).all()) for name, t in k.named().items() if name != "round"):
                bad.append(f"round {n}, card {k.number}: something was written for a round that brings no row")
        if bad:
            return bad
    return bad


def somebody_missing(lib: Library, senders: list[torch.device], takers: list[torch.device]) -> list[str]:
    """The board before does not send, one of its cards does not, or a neighbour does not take: the status word says so, live is 0, nobody hangs."""
    bad, words = [], [torch.zeros(SLOTS + 1, dtype=torch.int32).pin_memory() for _ in takers]
    for what, sends, takes, alive, want in (
        ("nobody sends", (), (0, 1, 2, 3), None, dict.fromkeys(range(4), NO_ROUND)), ("card 2 does not send", (0, 1, 3), (0, 1, 2, 3), None, {0: NO_QUARTER | 4, 1: NO_QUARTER | 4, 2: NO_ROUND, 3: NO_QUARTER | 4}),
        ("card 1 does not take", (0, 1, 2, 3), (0, 2, 3), None, dict.fromkeys((0, 2, 3), NO_QUARTER | 2)), ("card 0 does not pass the host's word on", (0, 1, 2, 3), (1, 2, 3), words, dict.fromkeys((1, 2, 3), NO_WORD))):
        e = Edge(lib, senders, takers, (1, 3, 2), False)
        for k in e.a:
            fill(k, 1), begin(k, 1, 0, 40, 2)
        e.send(sends), e.take(takes, limit=SOON, alive=alive), e.wait()
        for r, w in want.items():
            said, live = int(e.b[r].status) & 0xFFFFFFFF, int(e.b[r].round[3])
            if said != w or live != 0:
                bad.append(f"{what}, card {r}: status {said:08x}, live {live}; wanted {w:08x} and 0")
    return bad


@dataclass
class Begun:
    """The first launch of a round: tokens and what they become."""

    tokens: list[int]
    tables: list[torch.Tensor]  # FP16 [n][1152] x 4: the quarters of the normalized embedding for the ids below n
    norm: torch.Tensor          # FP32 [4608]
    query: torch.Tensor         # FP32 [4608]: mlp_query of layer 0
    settle: torch.Tensor        # the first settle's table, bytes
    x: torch.Tensor             # FP32 [tokens][4608]: the maker's x_q of layer 0
    block: torch.Tensor         # FP32 [tokens][4608]: his first block


def half_step(v: torch.Tensor) -> torch.Tensor:
    return torch.exp2(torch.floor(torch.log2(v.abs().clamp_min(2.0**-14))) - 11)


def starts(lib: Library, begun: Begun, devices: list[torch.device]) -> list[str]:
    """Rounds of several sizes out of the tokens; the host writes some records before the launch, some after it."""
    bad, ring = [], torch.full((STARTS, ctypes.sizeof(Round) // 4), -1, dtype=torch.int32).pin_memory()
    cards = [Card(lib, r, d) for r, d in enumerate(devices)]
    tables = [t.to(d) for t, d in zip(begun.tables, devices)]
    k0, given = cards[0], {d: [t.to(d) for t in (begun.norm, begun.settle)] for d in set(devices)}
    rows = torch.cat([t[begun.tokens].cpu() for t in begun.tables], 1).double()
    unit = rows * torch.rsqrt(rows.square().mean(-1, keepdim=True) + 1e-6)

    def launch(k: Card, limit: int) -> None:
        norm, settle = given[k.device]
        k.call(lib, "start", Start(ring.data_ptr(), k.counts.data_ptr(), k.round.data_ptr(), (ctypes.c_void_p * CARDS)(*(t.data_ptr() for t in tables)), norm.data_ptr(), settle.data_ptr(),
                                   k.blocks.data_ptr(), k.x.data_ptr(), k.scores.data_ptr(), k.first(), k.status.data_ptr(), limit))

    def write(n: int, slot: int, pos: int, live: int, tokens: list[int]) -> None:
        r = Round(0, slot, pos, live, (ctypes.c_int32 * ROWS)(*tokens, *([0] * (ROWS - len(tokens)))), 9, 0, -1, 0)
        words = torch.frombuffer(bytearray(r), dtype=torch.int32)
        ring[n % STARTS, 1:] = words[1:]
        ring[n % STARTS, 0] = n

    for k in cards:
        k.rings.copy_(torch.arange(k.rings.numel() // HIDDEN, device=k.device).view(SLOTS, 2, HISTORY, 1).half().expand_as(k.rings))
    at, n = 0, 1  # the first round has step 1
    for live in (1, 2, 0, 3, 8, *([1, 2, 5] * 23), 8):
        at = 0 if at + live > len(begun.tokens) else at
        for k in cards:
            for t in k.named().values():
                t.view(torch.uint8).fill_(FILL)
        slot, pos, tokens = n % SLOTS, (0, 1, 31, 500)[n % 4], begun.tokens[at:at + live]
        if n % 5 == 4:
            for k in cards:
                launch(k, LONG)
            write(n, slot, pos, live, tokens)
        else:
            write(n, slot, pos, live, tokens)
            for k in cards:
                launch(k, LONG)
        for k in cards:
            k.queue.synchronize()
        u, x = unit[at:at + live], begun.x[at:at + live].double()
        for name, got, want, room in (("block 0", k0.blocks[0, :live], u, 1.001 * half_step(u) + 1e-6 * u.abs()),
                                      ("x", k0.x[0, :live], u * begun.norm.double(), 1.001 * half_step(u * begun.norm.double()) + 1e-6 * (u * begun.norm.double()).abs()),
                                      ("scores", k0.scores[0, :live, :1], (u @ begun.query.double() / HIDDEN**0.5)[:, None], torch.full((live, 1), 2e-5, dtype=torch.float64))):
            off = (got.double().cpu() - want).abs()
            if not bool((off <= room).all()):
                bad.append(f"round {n}: {name} is not what the tokens say: {got.flatten()[:3].tolist()} for {want.flatten()[:3].tolist()}")
        if live:
            for name, got, want in (("x", k0.x[0, :live], x), ("block 0", k0.blocks[0, :live], begun.block[at:at + live].double())):
                off = float((got.double().cpu() - want).norm() / want.norm())
                if not off < 1e-3:
                    bad.append(f"round {n}: {name} is {off:.1e} from the maker's rows")
        lags = [0.0 if pos - LAGS + r < 0 else float(slot * 2 * HISTORY + HISTORY + (pos - LAGS + r) % HISTORY) for r in range(LAGS)]
        for k in cards:
            if [int(v) for v in k.round[:4]] != [n, slot, pos, live] or int(k.status):
                bad.append(f"round {n}, card {k.number}: the round is {k.round.tolist()}, status {int(k.status) & 0xFFFFFFFF:08x}")
            if live and k.before[:, 5].tolist() != lags:
                bad.append(f"round {n}, card {k.number}: the rows before are {k.before[:, 5].tolist()}, wanted {lags}")
            untouched = [k.x[0, live:], k.x[1:], k.blocks[0, live:], k.blocks[1:], k.partial, k.features, k.scores[0, live:], k.scores[0, :live, 1:]]
            if not all(bool((raw(t) == FILL).all()) for t in untouched if t.numel()):
                bad.append(f"round {n}, card {k.number}: something was written that was not to be")
            for (name, t), w in zip(k.named().items(), k0.named().values()):
                if not torch.equal(raw(t), raw(w).to(k.device)):
                    bad.append(f"round {n}: card {k.number} has another {name} than card 0")
        if bad:
            return bad
        at, n = at + live, n + 1
    # a token that does not exist, then no record at all
    write(n, 0, 7, 2, [5, 201_024])
    for k in cards:
        launch(k, LONG), k.queue.synchronize()
        if int(k.status) & 0xFFFFFFFF != NO_SUCH_TOKEN or int(k.round[3]):
            bad.append(f"card {k.number}: a token that does not exist gave status {int(k.status) & 0xFFFFFFFF:08x}, live {int(k.round[3])}")
        k.status.zero_()
        launch(k, SOON), k.queue.synchronize()
        if int(k.status) & 0xFFFFFFFF != TOO_LATE or int(k.round[3]):
            bad.append(f"card {k.number}: no record gave status {int(k.status) & 0xFFFFFFFF:08x}, live {int(k.round[3])}")
    return bad


def everything(lib: Library, begun: Begun | None, devices: list[torch.device], say=print, stop: bool = False) -> list[str]:
    bad = []
    checks = {"P or X to the next board, 3 blocks and 2 features": lambda: rows_travel(lib, devices, devices, (1, 3, 2)), "6 blocks and 5 features": lambda: rows_travel(lib, devices, devices, (1, 6, 5)),
              "three of each where the board before was given them": lambda: rows_travel(lib, devices, devices, (1, 6, 5), older=(3, 3, 3)),
              "straight into the partner's memory": lambda: rows_travel(lib, devices, devices, (3, 6, 5), direct=True, lives=(2, 8, 1, 3)), "idle rounds and dead chains": lambda: idle_and_dead(lib, devices, devices),
              "chains that are dead by the host's word": lambda: dead_by_word(lib, devices, devices),
              "flags behind the bytes": lambda: flags_behind_bytes(lib, devices),
              "strips behind their head": lambda: strips_come_late(lib, devices, devices), "two rounds in the relay": lambda: two_rounds_in_the_relay(lib, devices, devices),
              "somebody missing": lambda: somebody_missing(lib, devices, devices)}
    if begun:
        checks["start"] = lambda: starts(lib, begun, devices)
    for name, check in checks.items():
        said = check()
        say(f"{name}: {'right' if not said else said[:3]}")
        bad += said
        if stop and bad:
            break
    return bad


def main() -> None:
    """python hop_check.py LIB [BEGUN]: every check on this machine's card or cards."""
    import sys
    from pathlib import Path

    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(min(1.0, 0.5e9 / torch.cuda.get_device_properties(0).total_memory))
    count = torch.cuda.device_count()
    devices = [torch.device("cuda", r if count >= CARDS else 0) for r in range(CARDS)]
    print(torch.cuda.get_device_name(), f"x {count}")
    begun = Begun(**torch.load(sys.argv[2], weights_only=True)) if len(sys.argv) > 2 else None
    bad = everything(Library(Path(sys.argv[1])), begun, devices)
    if bad:
        raise SystemExit(f"{len(bad)} complaints")


if __name__ == "__main__":
    main()
