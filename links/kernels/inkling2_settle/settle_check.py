# SPDX-License-Identifier: Apache-2.0
"""Is the settle right? Expected values are the maker's own rows (settle_golden.py) and FP64 arithmetic after DESIGN.md section 2, never what a kernel said.

Four cards' memory lies on one card (RTX 3090) or on four. Each check returns what is wrong, or nothing.
"""
from __future__ import annotations

import ctypes
from dataclasses import dataclass, field

import torch

from settle_cases import Case, Settled
from settle import BLOCKS, CARDS, EMPTY, HIDDEN, HISTORY, LAGS, ROWS, Library, Round, Settle, Step

SLOTS, EPS = 3, 1e-6
SOON, LONG = 1 << 26, 1 << 31  # ticks a kernel waits in the tests: 50 ms, and 1.5 s where this busy machine's processor has a part in it


class Memory:
    """A card's memory: one piece full of 0x7f, as the engine's is at its start, with 4 KB between the things in it."""

    def __init__(self, size: int, device: torch.device) -> None:
        self.raw = torch.full((size // 4 * 4,), 0x7F, dtype=torch.uint8, device=device)
        self.used = 4096
        self.places: list[tuple[int, int]] = []

    def take(self, dtype: torch.dtype, *shape: int) -> torch.Tensor:
        n = torch.Size(shape).numel() * torch.empty(0, dtype=dtype).element_size()
        at, self.used = self.used, self.used + (n + 4095) // 4096 * 4096 + 4096
        if self.used > self.raw.numel():
            raise MemoryError(f"{self.used} bytes")
        self.places.append((at, n))
        return self.raw[at:at + n].view(dtype).view(shape)

    @property
    def words(self) -> torch.Tensor:
        """All of it, for comparing: as bytes torch would need four times the room."""
        return self.raw.view(torch.int32)

    def torn(self) -> bool:
        """Has anything been written between the things?"""
        edges = [0, *(e for at, n in self.places for e in (at, at + n)), self.used]
        return any(bool((self.raw[a:b] != 0x7F).any()) for a, b in zip(edges[::2], edges[1::2]))


@dataclass
class Card:
    number: int
    device: torch.device
    memory: Memory = field(repr=False)
    tables: list[torch.Tensor] = field(repr=False)

    def __post_init__(self) -> None:
        n, take = len(self.tables), self.memory.take
        self.round = take(torch.int32, ctypes.sizeof(Round) // 4)
        self.status = take(torch.int32, 1)
        self.status.zero_()
        self.mail = take(torch.float16, 2, CARDS, ROWS, HIDDEN)
        self.part = take(torch.float16, 2, ROWS, HIDDEN)
        self.partial = take(torch.float32, ROWS, HIDDEN)
        self.blocks = take(torch.float16, BLOCKS, ROWS, HIDDEN)
        self.rings = take(torch.float16, SLOTS, n, HISTORY, HIDDEN)
        self.before = take(torch.float16, n, LAGS, HIDDEN)
        self.scores = take(torch.float32, n, 3, ROWS, BLOCKS)
        self.features = take(torch.float16, 8, ROWS, HIDDEN)
        self.x = take(torch.float16, n, 3, ROWS, HIDDEN)

    def begin(self, step: int, slot: int, pos: int, live: int) -> None:
        self.round.copy_(torch.tensor([step, slot, pos, live] + [0] * (self.round.numel() - 4), dtype=torch.int32))


class Board:
    def __init__(self, lib: Library, case: Case, devices: list[torch.device]) -> None:
        self.lib, self.case, self.steps = lib, case, case.steps
        n = len(self.steps)
        size = (n * (SLOTS * HISTORY * 2 + LAGS * 2 + 3 * ROWS * 2) + (8 + 2 + 4 + 8 + 8) * ROWS * 2) * HIDDEN + (1 << 20)
        self.cards = []
        for r, d in enumerate(devices):
            tables = [lib.table(*(t.to(d) for t in (s.taps, s.query, s.norm))) for s in case.settled]
            self.cards.append(Card(r, d, Memory(size, d), tables))
        self.meets, self.limit = [lib.meet(d) for d in devices], LONG
        self.beside = {d: torch.cuda.Stream(d) for d in devices}  # made now: making a stream waits for the card, and so for a settle that waits for what this stream brings

    def args(self, card: Card, i: int, last: bool = False) -> Settle:
        """The i-th settle of the run. last: as if a board ended here (no next convolution, but the next scores)."""
        s, k = self.steps[i], card
        a = Settle(k.round.data_ptr(), k.mail[s.epoch].data_ptr(), k.part[s.epoch].data_ptr(), k.number, s.asks, k.tables[i].data_ptr(), k.before[i].data_ptr(),
                   k.rings[0, i].data_ptr(), k.rings[0].numel() * 2, k.partial.data_ptr(), int(s.set), s.done, int(s.keep), k.blocks.data_ptr(),
                   k.features[s.feature].data_ptr() if s.feature is not None else None, k.scores[i].data_ptr(), k.x[i].data_ptr())
        if i + 1 < len(self.steps):
            a.next_asks, a.next_table, a.next_scores = self.steps[i + 1].asks, k.tables[i + 1].data_ptr(), k.scores[i + 1].data_ptr()
            if not last:
                a.next_history, a.next_before = k.rings[0, i + 1].data_ptr(), k.before[i + 1].data_ptr()
        a.meet, a.status, a.limit = self.meets[k.number].data_ptr(), k.status.data_ptr(), self.limit
        return a

    def send(self, i: int, parts: torch.Tensor, cards: tuple[int, ...] = (0, 1, 2, 3)) -> None:
        """What the kernels before a settle do: each card's live rows, escaped, into its own `part` and the three others' mail. parts: FP16 [4][live][4608]."""
        epoch, live = self.steps[i].epoch, parts.shape[1]
        raw = parts.view(torch.int16)
        raw = torch.where(raw == EMPTY, 0x7E00, raw).to(torch.int16).view(torch.float16)
        for k in self.cards:
            for r in cards:
                (k.part[epoch] if r == k.number else k.mail[epoch, r])[:live].copy_(raw[r], non_blocking=True)

    def settle(self, i: int, last: bool = False) -> None:
        for k in self.cards:
            self.lib.call("inkling2_settle", self.args(k, i, last), torch.cuda.current_stream(k.device))


def half_step(v: torch.Tensor) -> torch.Tensor:
    """Half a step of FP16 at v."""
    return torch.exp2(torch.floor(torch.log2(v.abs().clamp_min(2.0**-14))) - 11)


@dataclass
class Truth:
    """Exact values (FP64) and how far a right kernel may be from them: a few half steps of FP32 on the sizes that were added, and the rounding to FP16 where there is one."""

    partial: torch.Tensor
    partial_room: torch.Tensor
    normed: torch.Tensor
    normed_room: torch.Tensor
    x: torch.Tensor
    x_room: torch.Tensor


def over_rms(v: torch.Tensor) -> torch.Tensor:
    return torch.rsqrt(v.square().mean(-1, keepdim=True) + EPS)


def mix(partial: torch.Tensor, partial_room: torch.Tensor, blocks: torch.Tensor, given: torch.Tensor, query: torch.Tensor, norm: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """DESIGN.md section 2: n = s / rms, e = q . n / sqrt(4608), softmax, sum, norm. partial [rows][4608], blocks [J][rows][4608], query and norm [asks][4608]; given: the blocks'
    scores [asks][rows][J] as the settle got them. The launch before has made them, and its own check holds them against exact ones; the score of a block that was completed there comes
    from the row before it was rounded to FP16, so the rounded rows of `blocks` would give another one.
    The next inputs, and how far a right kernel may be from them before it rounds to FP16."""
    every = torch.cat([blocks, (partial * over_rms(partial))[None]])
    own = torch.einsum("rc,ac->ar", every[-1], query) / HIDDEN**0.5
    weight = torch.softmax(torch.cat([given.transpose(1, 2), own[:, None]], 1), 1)
    mixed = torch.einsum("ajr,jrc->arc", weight, every)
    scale = over_rms(mixed) * norm[:, None].abs()
    room = 3e-5 * torch.einsum("ajr,jrc->arc", weight, every.abs()) + weight[:, -1, :, None] * over_rms(partial) * partial_room
    return mixed * over_rms(mixed) * norm[:, None], room * scale


def truth(s: Settled, set_: bool, y: torch.Tensor, y_size: torch.Tensor, rows: torch.Tensor, partial: torch.Tensor, blocks: torch.Tensor, given: torch.Tensor) -> Truth:
    """y: FP64 [live][4608], the four parts' exact sum, y_size: of their magnitudes; rows: FP16 [3 + live][4608], the convolution's rows as they stand in the history;
    partial, blocks, given (the blocks' scores): before the settle."""
    dev, live = y.device, y.shape[0]
    taps, query, norm = (t.to(dev).double() for t in (s.taps, s.query, s.norm))
    old, r = torch.zeros_like(y) if set_ else partial.double(), rows.double()
    terms = [y, taps[0] * y] + [taps[lag] * r[LAGS - lag:LAGS - lag + live] for lag in range(1, LAGS + 1)]
    after = old + sum(terms) / 5**0.5
    size = old.abs() + (sum(t.abs() for t in terms[2:]) + (1 + taps[0].abs()) * y_size) / 5**0.5
    room = 2.0**-21 * size
    x, x_room = mix(after, room, blocks.double(), given.double(), query, norm)
    normed = after * over_rms(after)
    return Truth(after, room, normed, room * over_rms(after) + 1e-6 * normed.abs() + 1.001 * half_step(normed), x, x_room + 1.001 * half_step(x))


def far(got: torch.Tensor, want: torch.Tensor, room: torch.Tensor, what: str) -> list[str]:
    off = (got.double() - want).abs()
    bad = ~(off <= room)  # NaN is far
    if not bool(bad.any()):
        return []
    i = int(torch.where(torch.isnan(off), torch.inf, off / room).argmax())
    at = [int(v) for v in torch.unravel_index(torch.tensor(i), off.shape)]
    return [f"{what}: {int(bad.sum())} of {bad.numel()} too far, worst at {at}: {got.flatten()[i]:.7g} for {want.flatten()[i]:.7g}"]


def raw(t: torch.Tensor) -> torch.Tensor:
    return t.contiguous().view(torch.uint8)


def one(board: Board, i: int, row: int, live: int, slot: int, last: bool = False, late: bool = False, strict: bool = False) -> tuple[list[str], torch.Tensor]:
    """Settle number i for the window's rows row .. row + live - 1. The complaints, and the relative errors against the maker's rows: [live][1 + asks].
    strict: look at every byte of memory, before and after."""
    case, s, step = board.case, board.case.settled[i], board.steps[i]
    dev = board.cards[0].device
    pos, parts = case.pos + row, s.parts[:, row:row + live].to(dev)
    first = board.cards[0]
    y, y_size = parts.double().sum(0), parts.double().abs().sum(0)
    partial, blocks = first.partial[:live].clone(), first.blocks[:step.done, :live].clone()
    before, given = first.before[i].clone(), first.scores[i, :step.asks, :live, :step.done].clone()
    calm = [(k, k.memory.raw.clone()) for k in board.cards] if strict else []
    if late:
        board.settle(i, last)
        for d in {k.device for k in board.cards}:
            with torch.cuda.stream(board.beside[d]):
                board.send(i, parts)
    else:
        board.send(i, parts)
        for d in {k.device for k in board.cards}:
            torch.cuda.synchronize(d)
        board.settle(i, last)
    for d in {k.device for k in board.cards}:
        torch.cuda.synchronize(d)
    where = f"settle {i} (layer {step.ends}, epoch {step.epoch}), rows {pos} to {pos + live - 1}"
    bad = [f"{where}, card {k.number}: status {int(k.status) & 0xFFFFFFFF:08x}" for k in board.cards if int(k.status)]
    if bad:
        return bad, torch.zeros(0)

    ring = first.rings[slot, i]
    lines = ring[[(pos + r) % HISTORY for r in range(live)]]
    bad += far(lines, y, 1.001 * half_step(y) + 2.0**-22 * y_size, f"{where}: history")
    t = truth(s, step.set, y, y_size, torch.cat([before, lines]), partial, blocks, given)
    x = first.x[i, :step.asks, :live]
    bad += far(first.partial[:live], t.partial, t.partial_room, f"{where}: partial") + far(x, t.x, t.x_room, f"{where}: x")
    if step.keep:
        bad += far(first.blocks[step.done, :live], t.normed, t.normed_room, f"{where}: the block completed")
    if step.feature is not None:
        bad += far(first.features[step.feature, :live], t.partial, 1.001 * half_step(t.partial) + t.partial_room, f"{where}: feature")
    if i + 1 < len(board.steps):
        nxt = case.settled[i + 1]
        q, seen = nxt.query.to(dev).double() / HIDDEN**0.5, blocks.double()
        if step.keep:
            seen = torch.cat([seen, t.normed[None]])
        want, size = torch.einsum("jrc,ac->arj", seen, q), torch.einsum("jrc,ac->arj", seen.abs(), q.abs())
        bad += far(first.scores[i + 1, :q.shape[0], :live, :seen.shape[0]], want, 2e-6 * size + 1e-7, f"{where}: scores for the next one")
        if not last:
            ahead = first.rings[slot, i + 1][[(pos - LAGS + r) % HISTORY for r in range(LAGS)]].clone()
            ahead[:max(0, LAGS - pos)] = 0
            if not torch.equal(raw(first.before[i + 1]), raw(ahead)):
                bad.append(f"{where}: the three rows before, for the next one")

    # letters gone, so all four memories are alike, bit for bit
    for k in board.cards[1:]:
        if not torch.equal(k.memory.words.to(dev), first.memory.words):
            bad.append(f"{where}: card {k.number} holds other bits than card 0, {where_in(first, k.memory.raw.to(dev), first.memory.raw)}")
    # strict: what may have changed, and nothing else
    for k, was in calm:
        now = k.memory.raw
        shadow = Memory.__new__(Memory)
        shadow.raw, shadow.used, shadow.places = was, 4096, []
        old = Card(k.number, k.device, shadow, k.tables)  # the same layout over the memory as it was
        old.status.copy_(k.status)
        old.partial[:live] = first.partial[:live].to(k.device)
        old.rings[slot, i][[(pos + r) % HISTORY for r in range(live)]] = lines.to(k.device)
        old.x[i, :step.asks, :live] = x.to(k.device)
        old.mail[step.epoch, :, :live].view(torch.int16).fill_(EMPTY)
        old.part[step.epoch, :live].view(torch.int16).fill_(EMPTY)
        if step.keep:
            old.blocks[step.done, :live] = first.blocks[step.done, :live].to(k.device)
        if step.feature is not None:
            old.features[step.feature, :live] = first.features[step.feature, :live].to(k.device)
        if i + 1 < len(board.steps):
            n = board.steps[i + 1].asks
            old.scores[i + 1, :n, :live] = first.scores[i + 1, :n, :live].to(k.device)
            if not last:
                old.before[i + 1] = first.before[i + 1].to(k.device)
        if not torch.equal(k.memory.words, shadow.words):
            bad.append(f"{where}, card {k.number}: a place that was not to change, or a letter not emptied, {where_in(k, now, was)}")

    maker = torch.stack([s.partial[row:row + live], *s.x[:, row:row + live]], 1).to(dev).double()
    ours = torch.stack([first.partial[:live].double(), *x.double()], 1)
    return bad, ((ours - maker).norm(dim=-1) / maker.norm(dim=-1)).cpu()


def where_in(card: Card, a: torch.Tensor, b: torch.Tensor) -> str:
    """How many bytes differ, and in which thing the first one lies."""
    differ = a != b
    at = card.memory.raw.data_ptr() + int(differ.int().argmax())
    names = [n for n, v in vars(card).items() if isinstance(v, torch.Tensor) and v.data_ptr() <= at < v.data_ptr() + v.numel() * v.element_size()]
    return f"{int(differ.sum())} bytes, first in {names or 'between things'}"


def scores_of(blocks: torch.Tensor, query: torch.Tensor) -> torch.Tensor:
    return (torch.einsum("jrc,ac->arj", blocks.double(), query.double()) / HIDDEN**0.5).float()


def rows_before(k: Card, i: int, slot: int, pos: int) -> None:
    for r in range(LAGS):
        at = pos - LAGS + r
        k.before[i, r] = k.rings[slot, i, at % HISTORY] if at >= 0 else 0


def chain(lib: Library, case: Case, devices: list[torch.device], cut: tuple[int, ...], slot: int = 1, base: int | None = None, late: bool = False,
          strict: bool = False) -> tuple[list[str], torch.Tensor]:
    """The window's 16 rows in rounds of the sizes `cut`, through all layers of the case; each settle takes what the one before has left, only the parts are the maker's.
    base: call the window's first row this position instead (its history then ends there: rows before position 0 are zeros and stay unread)."""
    if base is not None:
        case = Case(case.name + f", as if at position {base}", base, case.first, case.last, case.partial, case.blocks, case.settled)
    board, bad, errors = Board(lib, case, devices), [], torch.zeros(16, len(case.settled), 4, dtype=torch.float64)
    for k in board.cards:
        for i, s in enumerate(case.settled):
            for r in range(LAGS):
                if case.pos - LAGS + r >= 0:
                    k.rings[slot, i, (case.pos - LAGS + r) % HISTORY] = s.before[r].to(k.device)
    row = 0
    for number, live in enumerate(cut):
        for k in board.cards:  # what the kernel at a board's start leaves
            pos = case.pos + row
            k.begin(number, slot, pos, live)
            k.partial[:live] = case.partial[row:row + live].to(k.device)
            begun = case.blocks[:, row:row + live].to(k.device)
            k.blocks[:begun.shape[0], :live] = begun
            k.scores[0, 0, :live, :begun.shape[0]] = scores_of(begun, case.settled[0].query.to(k.device))[0]
            rows_before(k, 0, slot, pos)
        for i in range(len(case.settled)):
            ends = i == 2  # as if a board ended with this settle: the next board fetches its first rows itself
            said, err = one(board, i, row, live, slot, last=ends, late=late, strict=strict)
            if ends:
                for k in board.cards:
                    rows_before(k, i + 1, slot, case.pos + row)
            bad += said
            if err.numel():
                errors[row:row + live, i, :err.shape[1]] = err
            if bad:
                return bad, errors
        row += live
    if any(k.memory.torn() for k in board.cards):
        bad.append("something was written between the things in memory")
    return bad, errors


def against_the_maker(case: Case, errors: torch.Tensor) -> list[str]:
    """The line to pass: not farther from the maker's FP32 rows than his own BF16 run is."""
    bad = []
    for i, s in enumerate(case.settled):
        for q in range(1 + s.x.shape[0]):
            ours, line = float(errors[:, i, q].mean()), float(s.noise[q])
            if not ours <= line:
                bad.append(f"settle {i}, {'partial' if q == 0 else 'x'}: {ours:.2e} from FP32, the maker's BF16 {line:.2e}")
    return bad


def ready(board: Board, i: int, live: int, slot: int = 0) -> None:
    """Everything one settle needs, made by torch from the window's first rows."""
    case, step = board.case, board.steps[i]
    for k in board.cards:
        k.begin(0, slot, case.pos, live)
        k.partial[:live] = (case.settled[i - 1].partial if i else case.partial)[:live].to(k.device)
        k.before[i] = case.settled[i].before.to(k.device)
        k.blocks[:step.done, :live] = case.blocks[:step.done, :live].to(k.device)
        k.scores[i, :step.asks, :live, :step.done] = scores_of(case.blocks[:step.done, :live].to(k.device), case.settled[i].query.to(k.device))


def nobody_home(lib: Library, case: Case, devices: list[torch.device]) -> list[str]:
    """live = 0: not one byte may change, not even in the exchange, and letters that lie there stay."""
    board = Board(lib, case, devices)
    ready(board, 0, 4)
    board.send(0, case.settled[0].parts[:, :4].to(devices[0]))
    for k in board.cards:
        k.begin(0, 0, case.pos, 0)
    was = [(k.memory.words.clone(), m.clone()) for k, m in zip(board.cards, board.meets)]
    board.settle(0)
    return [f"live = 0, card {k.number}: memory changed" for k, m, (a, b) in zip(board.cards, board.meets, was) if not (torch.equal(k.memory.words, a) and torch.equal(m, b))]


def a_letter_missing(lib: Library, case: Case, devices: list[torch.device]) -> list[str]:
    """Card 2 never sends: every other card must say so, let go, and leave the rest of the round alone."""
    board, bad = Board(lib, case, devices), []
    board.limit = SOON
    ready(board, 0, 2)
    parts = case.settled[0].parts[:, :2].to(devices[0])
    board.send(0, parts, cards=(0, 1, 3))
    board.settle(0)
    for k in board.cards:
        said, live = int(k.status) & 0xFFFFFFFF, int(k.round[3])
        if said != 0x5E770004 or live != 0:
            bad.append(f"card {k.number}: status {said:08x}, live {live}; wanted 5e770004 and 0")
    was = [k.memory.words.clone() for k in board.cards]
    board.settle(1)
    return bad + [f"card {k.number} went on after it had given up" for k, a in zip(board.cards, was) if not torch.equal(k.memory.words, a)]


def order_matters(lib: Library, case: Case, devices: list[torch.device]) -> list[str]:
    """Parts whose sum depends on the order in which they are added: the four cards must still hold the same bits."""
    odd = Case(case.name, case.pos, case.first, case.last, case.partial, case.blocks, [Settled(**vars(s)) for s in case.settled])
    g = torch.Generator().manual_seed(1)
    parts = torch.randn(CARDS, 16, HIDDEN, generator=g) * torch.exp2(torch.randint(-14, 14, (CARDS, 16, HIDDEN), generator=g).float())
    parts[3] = -(parts[0] + parts[1])  # what is left is what the roundings leave
    odd.settled[0].parts = parts.half()
    board = Board(lib, odd, devices)
    ready(board, 0, 8)
    return one(board, 0, 0, 8, 0, strict=True)[0]


def no_number(lib: Library, case: Case, devices: list[torch.device]) -> list[str]:
    """A NaN and an infinity in the last row's letters: nobody waits for ever, and the rows before it are right."""
    odd = Case(case.name, case.pos, case.first, case.last, case.partial, case.blocks, [Settled(**vars(s)) for s in case.settled])
    parts = odd.settled[0].parts.clone()
    parts[1, 3, 77], parts[2, 3, 4000] = float("nan"), float("-inf")
    odd.settled[0].parts = parts
    board = Board(lib, odd, devices)
    ready(board, 0, 4)
    said = one(board, 0, 0, 4, 0)[0]
    whole = Board(lib, case, devices)
    ready(whole, 0, 4)
    said_whole = one(whole, 0, 0, 4, 0)[0]
    a, b = board.cards[0], whole.cards[0]
    same = torch.equal(raw(a.x[0, 0, :3]), raw(b.x[0, 0, :3]))
    hung = [s for s in said if "status" in s or "holds other bits" in s]
    return said_whole + hung + ([] if same else ["a NaN in row 3 changed rows before it"])


def everything(lib: Library, cases: list[Case], devices: list[torch.device], say=print, stop: bool = False) -> list[str]:
    """stop: at the first complaint."""
    bad = []
    for n, case in enumerate(cases):
        said, errors = chain(lib, case, devices, (1, 2, 3, 2, 8), strict=n == 0)
        said = said or against_the_maker(case, errors)
        say(f"{case.name}: {'right' if not said else said[:3]}; x is off by {float(errors[:, :, 1].mean()):.2e}, the maker's BF16 by {float(torch.stack([s.noise[1] for s in case.settled]).mean()):.2e}")
        bad += said
        if stop and bad:
            return bad
    case = cases[0]
    for name, check in {"as if at the start of a text": lambda *a: chain(*a, (1, 1, 2, 4, 8), base=0)[0], "letters that come late": lambda *a: chain(*a, (8, 1), late=True)[0],
                        "live = 0": nobody_home, "a letter missing": a_letter_missing, "parts whose order matters": order_matters, "NaN and infinity": no_number}.items():
        said = check(lib, case, devices)
        say(f"{name}: {'right' if not said else said[:3]}")
        bad += said
        if stop and bad:
            return bad
    return bad


def main() -> None:
    """python settle_check.py LIB [CASES]: every check on this machine's card or cards (four: a real board)."""
    import sys
    from pathlib import Path

    from settle_cases import saved

    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(min(1.0, 0.5e9 / torch.cuda.get_device_properties(0).total_memory))
    lib = Library(Path(sys.argv[1]))
    count = torch.cuda.device_count()
    devices = [torch.device("cuda", r if count >= CARDS else 0) for r in range(CARDS)]
    print(torch.cuda.get_device_name(), f"x {count}")
    if len(sys.argv) > 2:
        cases = saved(Path(sys.argv[2]))
    else:
        from settle_golden import WINDOWS, load, there  # needs the golden files and the packs

        cases = [load(t, w, 0, there(t, w)) for t, ws in WINDOWS.items() for w in ws]
    bad = everything(lib, cases, devices)
    if bad:
        raise SystemExit(f"{len(bad)} complaints")


if __name__ == "__main__":
    main()
