# SPDX-License-Identifier: Apache-2.0
"""One layer's attention on one card around the library of attend.cu: its buffers, single rounds, a text written in rounds, and what is compared with what.
Needs torch, the files of cases.py and engine/kv8.py, nothing else, so it runs on a V100 through the door as it does here (with keys in 8 bits the maker's code too, for single rows). A library whose global layers' keys and values lie in 8 bits
(-DKV8=1) says so, and gets them so.

    python bench.py LIBRARY CASE [CASE ...]     the checks of decode/tests/test_inkling2_attend.py that need no spoiled build

A check returns the list of what is wrong; an empty list is a pass.
"""
from __future__ import annotations

import ctypes
import random
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import torch

from models.inkling2.engine import kv8

ROWS, HEADS, KEY_HEADS, HEAD, RING, REACH, HISTORY, TAPS = 8, 12, 2, 128, 1088, 1024, 32, 4
WIDE, K_AT, V_AT, SIDE, OUT = 3872, 3296, 3584, 256, 1536
FLOOR = 4096  # a global slot's length is a multiple of it
ROUND = 16  # words of ink::Round: step, slot, pos, live, then what does not concern the attention
LIMIT = 200_000_000  # clock ticks a block may wait for the others: 0.1 s
STRIP, PAINT = 4096, 0x5A  # bytes on both sides of every buffer that nobody may touch
EMPTY = 0x7F  # every byte of the kernel's room between two launches
F16, F32 = torch.float16, torch.float32
PIECE = 16384  # places of a long slot that are filled at a time
MOST_AGAIN = 32  # rows of a text whose own keys are looked at

# Single rounds: the first tokens, both sides of every edge there is (a tile of 64 keys, the window of 1024, the ring of 1088, 39 tiles = 2496), the end.
FIRST = (0, 1, 2, 3, 5, 7, 8, 31, 57, 60, 63, 64, 65, 500, 1015, 1019, 1023, 1024, 1025, 1031, 1080, 1084, 1087, 1088, 1090, 1151, 2175, 2176, 2431, 2489, 2495, 2496, 2497, 2560, 3000, 4090, 4992, 5116)


class Weights(ctypes.Structure):
    _fields_ = [(n, ctypes.c_void_p) for n in ("q_scale", "r_scale", "rel_proj", "k_taps", "v_taps")]


class Args(ctypes.Structure):
    _fields_ = [(n, ctypes.c_void_p) for n in ("wide", "round", "kv", "history", "table", "out", "room", "status")] + [("kv_step", ctypes.c_int64), ("history_step", ctypes.c_int64), ("limit", ctypes.c_int64), ("places", ctypes.c_int32), ("plain", ctypes.c_int32)]


class Library:
    def __init__(self, path: Path) -> None:
        self.c = ctypes.CDLL(str(path.resolve()))
        self.c.inkling2_attend_table_bytes.restype = self.c.inkling2_attend_room_bytes.restype = ctypes.c_int64
        self.c.inkling2_attend_prepare.argtypes = [ctypes.POINTER(Weights), ctypes.c_void_p, ctypes.c_void_p]
        self.c.inkling2_attend.argtypes = [ctypes.POINTER(Args), ctypes.c_void_p]
        self.table_bytes, self.room_bytes = self.c.inkling2_attend_table_bytes(), self.c.inkling2_attend_room_bytes()
        self.eight = self.c.inkling2_attend_kv_bits() == 8  # the global layers' keys and values

    def prepare(self, weights: Weights, table: torch.Tensor, stream: torch.cuda.Stream) -> None:
        self._sure(self.c.inkling2_attend_prepare(ctypes.byref(weights), table.data_ptr(), stream.cuda_stream))

    def attend(self, args: Args, stream: torch.cuda.Stream) -> None:
        self._sure(self.c.inkling2_attend(ctypes.byref(args), stream.cuda_stream))

    @staticmethod
    def _sure(code: int) -> None:
        if code:
            raise RuntimeError(f"CUDA error {code} from the attention library")


def beside(path: Path) -> Path:
    """The second file of a global layer's: the truth where keys and values are kept in 8 bits."""
    return path.with_name(f"{path.stem}-kv8-{kv8.VERSION}.pt")


@dataclass(frozen=True)
class Case:
    """A file of cases.py: one layer and card, every row of a text. Position p has the row p % rows."""

    layer: int
    card: int
    far: bool
    q_scale: torch.Tensor
    r_scale: torch.Tensor
    rel_proj: torch.Tensor
    k_taps: torch.Tensor
    v_taps: torch.Tensor
    wide: torch.Tensor  # FP16 [N, 3872]
    k: torch.Tensor  # FP32 [2, N + 8, 128], the eight more from the text's second pass
    v: torch.Tensor
    out: torch.Tensor  # FP32 [N, 1536]
    noise: torch.Tensor  # [N, 12], |BF16 - FP32| / |FP32| of the maker's own BF16 run on the same rows
    late_at: list[int]
    late_out: torch.Tensor  # FP32 [.., 8, 1536], rounds from these positions on
    late_noise: torch.Tensor

    @classmethod
    def load(cls, path: Path, device: torch.device, eight: bool = False) -> Case:
        """eight: for a library that keeps a global layer's keys and values in 8 bits. The truth is then the maker's attention over his own keys and values so rounded: how near the kernel is
        to that is its own error; what the form costs is another question (test_what_eight_bits_cost)."""
        read = torch.load(path, map_location=device, weights_only=True)
        return cls(**(read | (torch.load(beside(path), map_location=device, weights_only=True) if eight and read["far"] else {})))

    @property
    def rows(self) -> int:
        return self.wide.shape[0]

    def kv(self, positions: torch.Tensor) -> torch.Tensor:
        """The true keys and values of these positions, FP32 [2, 2, positions, 128]."""
        again = positions % self.rows
        at = torch.where((positions >= self.rows) & (again < self.k.shape[1] - self.rows), self.rows + again, again)
        return torch.stack([self.k[:, at], self.v[:, at]])


class Bench:
    """One card's buffers for one layer, all in one piece of memory with strips between them, and rounds through the kernel. The conversation is in slot `slot`;
    what lies before that slot belongs to others."""

    def __init__(self, library: Library, case: Case, places: int, device: torch.device, slot: int = 1) -> None:
        self.library, self.case, self.places, self.device, self.slot = library, case, places, device, slot
        self.stream, self.eight = torch.cuda.default_stream(device), library.eight and case.far
        sizes: dict[str, tuple[tuple[int, ...], torch.dtype]] = {
            "wide": ((ROWS, WIDE), F16), "round": ((ROUND,), torch.int32), "kv": ((2, KEY_HEADS, places // kv8.PLACES, kv8.SLAB), torch.uint8) if self.eight else ((2, KEY_HEADS, places, HEAD), F16), "history": ((HISTORY, 2 * SIDE), F16),
            "table": ((library.table_bytes,), torch.uint8), "out": ((ROWS, OUT), F16), "room": ((library.room_bytes,), torch.uint8), "status": ((1,), torch.int32),
        }
        steps = {n: torch.Size(sizes[n][0]).numel() * sizes[n][1].itemsize + STRIP for n in ("kv", "history")}  # from slot to slot
        at, places_of = STRIP, {}
        for name, (shape, dtype) in sizes.items():
            at += steps.get(name, 0) * slot
            size = torch.Size(shape).numel() * dtype.itemsize
            places_of[name] = (at, size)
            at += (size + 255) // 256 * 256 + STRIP
        self.memory = torch.full((at,), PAINT, dtype=torch.uint8, device=device)
        self.outside = torch.ones(at, dtype=torch.bool, device=device)
        for a, size in places_of.values():
            self.outside[a : a + size] = False
        views = {n: self.memory[a : a + size].view(sizes[n][1]).view(sizes[n][0]) for n, (a, size) in places_of.items()}
        self.wide, self.round, self.kv, self.history = views["wide"], views["round"], views["kv"], views["history"]
        self.table, self.out, self.room, self.status = views["table"], views["out"], views["room"], views["status"]
        self.room.fill_(EMPTY)
        self.status.zero_()
        wild = torch.randn(2, KEY_HEADS, 509, HEAD, device=device, generator=torch.Generator(device).manual_seed(5))
        self.stale = torch.empty_like(self.kv)
        for at in torch.arange(places, device=device).split(PIECE):
            self.put(at, (wild * (22.62 / torch.linalg.vector_norm(wild, dim=-1, keepdim=True)))[:, :, at % 509], self.stale)
        self.args = Args(**{n: v.data_ptr() - steps.get(n, 0) * slot for n, v in views.items()}, kv_step=steps["kv"], history_step=steps["history"], limit=LIMIT, places=places)
        library.prepare(Weights(*(getattr(case, n).data_ptr() for n, _ in Weights._fields_)), self.table, self.stream)

    def look(self, positions: torch.Tensor) -> torch.Tensor:
        """The slot's keys and values of these positions, FP16 [2, 2, positions, 128]."""
        at = positions % self.places
        return kv8.decode(kv8.take(self.kv, at)) if self.eight else self.kv[:, :, at]

    def put(self, positions: torch.Tensor, numbers: torch.Tensor, to: torch.Tensor | None = None) -> None:
        """FP32 numbers, rounded once into the slot's form. to: another place than the slot, that lies like it."""
        to, at = self.kv if to is None else to, positions % self.places
        if self.eight:
            kv8.put(to, at, kv8.encode(numbers))
        else:
            to[:, :, at] = numbers.half()

    def same_there(self, kv: torch.Tensor, positions: torch.Tensor) -> None:
        """What the slot holds at these positions goes into `kv` too, bit for bit."""
        at = positions % self.places
        if self.eight:
            kv8.put(kv, at, kv8.take(self.kv, at))
        else:
            kv[:, :, at] = self.kv[:, :, at]

    def begin(self, pos: int) -> None:
        """The conversation as it stands before a round at `pos`, from the truth. Everything else in the slot is what another conversation may have left there, at
        its worst: keys and values as long as the clip lets them be. The history before the first token is zero, its other rows are NaN."""
        self.kv.copy_(self.stale)
        held = torch.arange(0 if self.case.far else max(0, pos - (REACH - 1)), pos, device=self.device)
        for some in held.split(PIECE):
            self.put(some, self.case.kv(some))
        self.history.fill_(torch.nan)
        for p in range(pos - (TAPS - 1), pos):
            self.history[p % HISTORY] = self.lines(torch.tensor([p], device=self.device))[0] if p >= 0 else 0.0

    def lines(self, positions: torch.Tensor) -> torch.Tensor:
        """What goes into the convolutions of K and V, [positions, 512]."""
        rows = self.case.wide[positions % self.case.rows]
        return torch.cat([rows[:, K_AT : K_AT + SIDE], rows[:, V_AT : V_AT + SIDE]], dim=1)

    def over_own_keys(self, position: int) -> torch.Tensor:
        """What the maker's attention in FP32 makes of the row at this position over the keys and values as they lie in the slot in 8 bits. Needs transformers with this model."""
        from decode.kernels.inkling2_attend import truth

        case, n = self.case, position + 1
        made = truth.module(truth.Layer(case.layer, case.q_scale, case.r_scale, case.rel_proj, case.k_taps, case.v_taps), F32, self.device)
        made.k_proj, made.v_proj = (truth.Given(x.float()) for x in self.look(torch.arange(n, device=self.device)))
        nothing = torch.empty(n, 0, device=self.device)
        return truth.attention(made, case.wide[position % case.rows][None].float(), nothing, nothing, position)[0].float()

    def launch(self, pos: int, live: int, rows: torch.Tensor) -> None:
        """One round. `rows` are the live ones; the others are NaN."""
        self.wide.fill_(torch.nan)
        self.wide[:live] = rows
        self.round[:4] = torch.tensor([1, self.slot, pos, live], dtype=torch.int32)
        self.out.fill_(torch.nan)
        self.library.attend(self.args, self.stream)

    def untouched(self) -> list[str]:
        """What must hold after any launch."""
        wrong = []
        if not bool((self.memory[self.outside] == PAINT).all()):
            wrong.append("something was written between the buffers")
        if int(self.status):
            wrong.append(f"the blocks waited in vain: status {int(self.status) & 0xffffffff:#x}")
        if not bool((self.room == EMPTY).all()):
            wrong.append("a part was not taken, or its place not emptied")
        return wrong


def by_head(got: torch.Tensor, true: torch.Tensor) -> torch.Tensor:
    a, b = (t.float().unflatten(-1, (HEADS, HEAD)) for t in (true, got))
    return torch.linalg.vector_norm(b - a, dim=-1) / torch.linalg.vector_norm(a, dim=-1)


@dataclass
class Worst:
    """The largest errors seen: of a row and of a head, each as a part of the maker's own BF16 error there; a head's plain one; a key's in roundings."""

    row: float = 0.0
    head: float = 0.0
    error: float = 0.0
    key: float = 0.0
    again: int = 0  # rows that were asked again

    def output(self, got: torch.Tensor, true: torch.Tensor, noise: torch.Tensor, where: str, again: Callable[[int], torch.Tensor] | None = None) -> list[str]:
        """DESIGN.md section 6: no row may be further from FP32 than the maker's BF16 run is on it. Beyond that no head either, where the BF16 run may be right
        by luck: a head may then be as far off as that run's middle head of the row.

        again, for keys in 8 bits: the truth for a row over the keys as they lie there. A group's exact scale may lie in the middle between two FP16 numbers (one in some four thousand) and be
        rounded either way; its 32 channels then have other numbers, as near to the exact ones as those of `true`, and a head that looks at this one key shows it. So a row over the line is held
        against its own keys, unless there are so many that no rounding can be the cause."""
        if again:
            over = (by_head(got, true) > torch.maximum(noise, noise.median(dim=-1, keepdim=True).values)).any(dim=-1).nonzero()[:, 0].tolist()
            if 0 < len(over) <= MOST_AGAIN:
                true, self.again = true.clone(), self.again + len(over)
                for row in over:
                    true[row] = again(row)
        error, size = by_head(got, true), torch.linalg.vector_norm(true.unflatten(-1, (HEADS, HEAD)), dim=-1)
        if not bool(error.isfinite().all()):
            return [f"{where}: the output is not finite"]
        head = error / torch.maximum(noise, noise.median(dim=-1, keepdim=True).values)
        row = torch.linalg.vector_norm(error * size, dim=-1) / torch.linalg.vector_norm(noise * size, dim=-1)
        self.row, self.head, self.error = max(self.row, float(row.max())), max(self.head, float(head.max())), max(self.error, float(error.max()))
        wrong = [f"{where}: row {int(row.argmax())} is {float(row.max()):.1f} times as far from the truth as the BF16 run ({int((row > 1).sum())} such)"] if bool((row > 1).any()) else []
        if bool((head > 1).any()):
            r, h = (int(x) for x in (head > 1).nonzero()[0])
            wrong.append(f"{where}: row {r} head {h} is {float(error[r, h]):.1e} from the truth, the BF16 run {float(noise[r, h]):.1e} ({int((head > 1).sum())} such)")
        return wrong

    def keys(self, got: torch.Tensor, true: torch.Tensor, where: str, eight: bool) -> list[str]:
        """Rounded once from FP32: half a unit in the last place of FP16, or the most that the form in 8 bits moves a number; and the little that a sum of FP32 products as large as the vector's
        largest number is off."""
        off = (got.float() - true).abs()
        room = (kv8.most(true) if eight else true.abs() * 2.0**-11 + 2.0**-24) + true.abs().amax(dim=-1, keepdim=True) * 2.0**-20
        if not bool(got.isfinite().all()):
            return [f"{where}: a new key or value is not finite"]
        self.key = max(self.key, float((off / room).max()))
        return [f"{where}: a new key or value is off by {float((off / room).max()):.2f} roundings"] if bool((off > room).any()) else []


def one_round(b: Bench, pos: int, live: int, true: torch.Tensor, noise: torch.Tensor, worst: Worst) -> list[str]:
    """A round at `pos` with everything before it from the truth: the output, the new keys and values, the history, and nothing else changed."""
    where, case = f"layer {b.case.layer} card {b.case.card} pos {pos} live {live}", b.case
    here = torch.arange(pos, pos + live, device=b.device)
    b.begin(pos)
    kv, history = b.kv.clone(), b.history.clone()
    b.launch(pos, live, case.wide[here % case.rows])
    wrong = worst.output(b.out[:live], true[:live], noise[:live], where, (lambda row: b.over_own_keys(pos + row)) if b.eight else None) if live else []
    if live:
        wrong += worst.keys(b.look(here), case.kv(here), where, b.eight)
        b.same_there(kv, here)
        history[here % HISTORY] = b.lines(here)
    if not torch.equal(kv.view(torch.uint8), b.kv.view(torch.uint8)):
        wrong.append(f"{where}: other places of the slot changed")
    if not torch.equal(history.view(torch.int16), b.history.view(torch.int16)):
        wrong.append(f"{where}: the history is not the round's rows and the old ones")
    return wrong + [f"{where}: {w}" for w in b.untouched()]


def single_rounds(b: Bench, worst: Worst, lives: tuple[int, ...] = (8, 1, 5, 0, 2, 3, 4, 6, 7)) -> list[str]:
    """Every first position with all eight rows and with one other number of rows in turn."""
    wrong = []
    for n, pos in enumerate(FIRST):
        for live in {8, lives[n % len(lives)]}:
            if pos + live <= b.case.rows and (not b.case.far or pos + live <= b.places):
                wrong += one_round(b, pos, live, b.case.out[pos : pos + live], b.case.noise[pos : pos + live], worst)
    return wrong


def late_rounds(b: Bench, worst: Worst) -> list[str]:
    """Rounds far into a conversation: the ring has gone round many times; a global layer has passed 8,192 tokens."""
    wrong = []
    for pos, true, noise in zip(b.case.late_at, b.case.late_out, b.case.late_noise, strict=True):
        if not b.case.far or pos + ROWS <= b.places:
            wrong += one_round(b, pos, ROWS, true, noise, worst)
    return wrong


def whole_text(b: Bench, worst: Worst, upto: int, seed: int = 1225) -> list[str]:
    """The text written from its first token on, by the kernel alone, the way the engine writes (engine/FRAME.md): chains of a certain token and up to seven
    guesses, cut into rounds that are all launched before anybody knows which guess is wrong. Behind the first wrong one a chain is dead (its rows are those of
    other places), and the next chain starts over it."""
    draw, case = random.Random(seed), b.case
    b.kv.copy_(b.stale)
    b.history.zero_()
    pos, wrong = 0, []
    got = torch.empty(upto, OUT, dtype=F16, device=b.device)
    while pos < upto:
        chain = min(draw.randint(1, ROWS), upto - pos)
        right = draw.randint(1, chain)
        rows = torch.tensor([pos + i if i < right else draw.randrange(case.rows) for i in range(chain)], device=b.device)
        at = 0
        while at < chain:
            live = min(draw.choice((1, 1, 2, 2, 3, 4, 8)), chain - at)
            b.launch(pos + at, live, case.wide[rows[at : at + live]])
            sound = max(0, min(live, right - at))
            got[pos + at : pos + at + sound] = b.out[:sound]
            at += live
        pos += right
    wrong += worst.output(got, case.out[:upto], case.noise[:upto], f"layer {case.layer} card {case.card}, the text in rounds", b.over_own_keys if b.eight else None)
    held = torch.arange(0 if case.far else upto - (REACH - 1), upto, device=b.device)
    return wrong + worst.keys(b.look(held), case.kv(held), "the text in rounds", b.eight) + b.untouched()


def same_bits(b: Bench, pos: int, times: int = 20) -> list[str]:
    """The same round again and again gives the same bits."""
    pos = min(pos, b.case.rows - ROWS)
    here, first = torch.arange(pos, pos + ROWS, device=b.device), None
    for _ in range(times):
        b.begin(pos)
        b.launch(pos, ROWS, b.case.wide[here])
        now = b.out.clone()
        if first is not None and not torch.equal(first.view(torch.int16), now.view(torch.int16)):
            return [f"pos {pos}: two runs of the same round differ"]
        first = now
    return []


def small_share(gigabytes: float = 4.0) -> None:
    """The test card is shared: this process takes no more than that. A global layer with its text needs a little over 2."""
    torch.cuda.set_per_process_memory_fraction(min(1.0, gigabytes * 1e9 / torch.cuda.get_device_properties(0).total_memory))


def places_for(case: Case) -> int:
    """The slot of a test: a ring, or a global slot that holds the text."""
    return RING if not case.far else -(-case.rows // FLOOR) * FLOOR


def everything(library: Library, case: Case, device: torch.device) -> tuple[list[str], Worst]:
    worst = Worst()
    b = Bench(library, case, places_for(case), device)
    wrong = single_rounds(b, worst) + whole_text(b, worst, case.rows) + same_bits(b, 1100) + same_bits(b, 4000)
    if case.far:
        del b
        b = Bench(library, case, 131_072, device, slot=0)
    return wrong + late_rounds(b, worst), worst


def main() -> int:
    small_share()
    library, device, bad = Library(Path(sys.argv[1])), torch.device("cuda"), 0
    for path in sys.argv[2:]:
        case = Case.load(Path(path), device, library.eight)
        wrong, worst = everything(library, case, device)
        bad += len(wrong)
        print(f"{Path(path).name}: {'WRONG' if wrong else 'right'}; the worst row has {worst.row:.2f} of the BF16 run's error, the worst head {worst.head:.2f} (plain {worst.error:.1e}); keys {worst.key:.2f} of a rounding")
        for w in wrong[:12]:
            print("   ", w)
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
