# SPDX-License-Identifier: Apache-2.0
"""The experts' half of a layer around the library of experts.cu: its buffers, single rounds on golden rows, and what is compared with what.
Needs a layer's packs and the files of cases.py.

    python bench.py LIBRARY CASES LAYER [LAYER ...]     the checks of decode/tests/test_inkling2_experts.py that need no spoiled build

A check returns the list of what is wrong; an empty list is a pass.
"""
from __future__ import annotations

import ctypes
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

import torch

from models.inkling2.places import PACKS

ROWS, HIDDEN, EXPERTS, PICKS, CARDS, ROUTES = 8, 4608, 384, 8, 4, 64
STRIP, PAINT = 4096, 0x5A  # bytes on both sides of every buffer that nobody may touch
LIMIT = 200_000_000  # clock ticks a thread may wait for the others: 0.15 s
F16, F32, I32 = torch.float16, torch.float32, torch.int32
TYPES = {"F16": F16, "F32": F32}
ROUND, TABLE = 16, 1 + 3 + 64 + 65 + 64 + 64 + 64  # words of ink::Round and ink::RouteTable


class Args(ctypes.Structure):
    _fields_ = [(n, ctypes.c_void_p) for n in ("round", "x", "router", "bias", "up_gs", "down_gs", "experts", "scratch", "table", "part")] + [
        ("mail", ctypes.c_void_p * 3), ("status", ctypes.c_void_p), ("limit", ctypes.c_int64)]


class Library:
    def __init__(self, path: Path) -> None:
        c = self.c = ctypes.CDLL(str(path))
        c.inkling2_experts_bytes.restype = c.inkling2_experts_prepared_bytes.restype = ctypes.c_int64
        c.inkling2_experts_prepare.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int32, ctypes.c_void_p, ctypes.c_void_p]
        c.inkling2_router_prepare.argtypes = [ctypes.c_void_p] * 3
        c.inkling2_experts_start.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        c.inkling2_experts.argtypes = [ctypes.POINTER(Args), ctypes.c_void_p]
        self.scratch_bytes, self.expert_bytes = c.inkling2_experts_bytes(), c.inkling2_experts_prepared_bytes(1)

    @staticmethod
    def sure(code: int) -> None:
        if code:
            raise RuntimeError(f"CUDA error {code} from the experts' library")

    def run(self, args: Args) -> None:
        self.sure(self.c.inkling2_experts(ctypes.byref(args), torch.cuda.current_stream().cuda_stream))


def dense(path: Path, names: tuple[str, ...]) -> dict[str, torch.Tensor]:
    """Some tensors of a safetensors file; the V100s' Python has no safetensors."""
    out = {}
    with path.open("rb") as f:
        size = int.from_bytes(f.read(8), "little")
        header = json.loads(f.read(size))
        for n in names:
            a, b = header[n]["data_offsets"]
            f.seek(8 + size + a)
            out[n] = torch.frombuffer(bytearray(f.read(b - a)), dtype=TYPES[header[n]["dtype"]]).view(header[n]["shape"])
    return out


@dataclass
class Pack:
    """One layer's experts of one card in the kernel's order, and what routes to them."""

    experts: torch.Tensor
    router: torch.Tensor
    bias: torch.Tensor
    up_gs: torch.Tensor
    down_gs: torch.Tensor
    plain_router: torch.Tensor  # as packed, for the test of ties

    @staticmethod
    def load(library: Library, packs: Path, layer: int, r: int, device: torch.device, into: torch.Tensor | None = None, only_time: bool = False) -> Pack:
        name = packs / f"L{layer:02d}r{r}"
        d = {n: t.to(device) for n, t in dense(name.with_suffix(".dense"), ("router", "router_bias", "up_gs", "down_gs")).items()}
        experts = torch.empty(EXPERTS * library.expert_bytes, dtype=torch.uint8, device=device) if into is None else into
        if only_time and not name.with_suffix(".experts").exists():
            print("the experts' weights are not here: made-up ones, good for the clock only", flush=True)
            return Pack(experts.fill_(0x3A), turned(library, d["router"]), d["router_bias"], d["up_gs"], d["down_gs"], d["router"])
        file = torch.from_file(str(name.with_suffix(".experts")), size=EXPERTS * library.expert_bytes, dtype=torch.uint8)
        blocks, at = [], 0
        for size in (36 * 288 * 32 * 8, 36 * 288 * 32, 144 * 36 * 32 * 8, 144 * 36 * 32):  # of one expert: code13, scale13, code2, scale2
            blocks.append(file[at : at + EXPERTS * size].view(EXPERTS, size))
            at += EXPERTS * size
        some = 32
        for e in range(0, EXPERTS, some):
            raw = [b[e : e + some].to(device) for b in blocks]
            library.sure(library.c.inkling2_experts_prepare(*(x.data_ptr() for x in raw), some, experts.data_ptr() + e * library.expert_bytes, torch.cuda.current_stream().cuda_stream))
            torch.cuda.synchronize()
        return Pack(experts, turned(library, d["router"]), d["router_bias"], d["up_gs"], d["down_gs"], d["router"])


def turned(library: Library, router: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(router)
    library.sure(library.c.inkling2_router_prepare(router.data_ptr(), out.data_ptr(), torch.cuda.current_stream().cuda_stream))
    return out


@dataclass(frozen=True)
class Case:
    """A file of cases.py: golden rows of one layer, windows of 16 neighbouring rows one behind the other."""

    layer: int
    windows: list[str]
    x_m: torch.Tensor
    route_score: torch.Tensor
    pick: torch.Tensor
    pick_weight: torch.Tensor
    gap: torch.Tensor
    exp_part: torch.Tensor  # FP32 [rows, 4, 4608]
    exp_out: torch.Tensor
    noise: torch.Tensor  # |BF16 - FP32| / |FP32| of a row's output in the maker's BF16 run
    score_noise: torch.Tensor  # the largest error of a row's scores in that run
    bf16_pick: torch.Tensor

    @staticmethod
    def load(path: Path, device: torch.device) -> Case:
        return Case(**{n: v.to(device) if isinstance(v, torch.Tensor) else v for n, v in torch.load(path, weights_only=True).items()})

    @property
    def rows(self) -> int:
        return self.x_m.shape[0]


class Bench:
    """A round's buffers on one card, all in one piece of memory with strips between them."""

    def __init__(self, library: Library, device: torch.device) -> None:
        self.library, self.device = library, device
        sizes: dict[str, tuple[tuple[int, ...], torch.dtype]] = {
            "round": ((ROUND,), I32), "x": ((ROWS, HIDDEN), F16), "scratch": ((library.scratch_bytes,), torch.uint8), "table": ((TABLE,), I32), "status": ((1,), I32),
            **{n: ((ROWS, HIDDEN), F16) for n in ("part", "mail0", "mail1", "mail2")}}
        at, places = STRIP, {}
        for name, (shape, dtype) in sizes.items():
            size = torch.Size(shape).numel() * dtype.itemsize
            places[name] = (at, size)
            at += (size + 255) // 256 * 256 + STRIP
        self.memory = torch.full((at,), PAINT, dtype=torch.uint8, device=device)
        self.outside = torch.ones(at, dtype=torch.bool, device=device)
        for a, size in places.values():
            self.outside[a : a + size] = False
        views = {n: self.memory[a : a + size].view(sizes[n][1]).view(sizes[n][0]) for n, (a, size) in places.items()}
        self.round, self.x, self.scratch, self.table, self.status, self.part = (views[n] for n in ("round", "x", "scratch", "table", "status", "part"))
        self.mail = [views[f"mail{i}"] for i in range(3)]
        self.start()

    def start(self) -> None:
        self.status.zero_()
        self.library.sure(self.library.c.inkling2_experts_start(self.scratch.data_ptr(), torch.cuda.current_stream().cuda_stream))

    def args(self, pack: Pack) -> Args:
        return Args(round=self.round.data_ptr(), x=self.x.data_ptr(), router=pack.router.data_ptr(), bias=pack.bias.data_ptr(), up_gs=pack.up_gs.data_ptr(), down_gs=pack.down_gs.data_ptr(),
                    experts=pack.experts.data_ptr(), scratch=self.scratch.data_ptr(), table=self.table.data_ptr(), part=self.part.data_ptr(),
                    mail=(ctypes.c_void_p * 3)(*(m.data_ptr() for m in self.mail)), status=self.status.data_ptr(), limit=LIMIT)

    def fill(self, rows: torch.Tensor) -> int:
        """The rows of a round, FP32 as the truth has them; what lies behind the live ones is NaN."""
        live = rows.shape[0]
        self.x.fill_(torch.nan)
        self.x[:live] = rows.half()
        self.round[:4] = torch.tensor([1, 0, 100, live], dtype=I32)
        return live

    def launch(self, pack: Pack, rows: torch.Tensor) -> list[str]:
        """One round into painted buffers. What must hold after any launch: the mails are the part, rows that are not live are untouched, so is what lies between."""
        live = self.fill(rows)
        for b in (self.part, *self.mail):
            b.view(torch.uint8).fill_(PAINT)
        self.library.run(self.args(pack))
        wrong = []
        if int(self.status):
            wrong.append(f"waited in vain: status {int(self.status) & 0xffffffff:#x}")
        if not bool((self.memory[self.outside] == PAINT).all()):
            wrong.append("something was written between the buffers")
        bits = [b.view(torch.int16) for b in (self.part, *self.mail)]
        wrong += [f"mail {i} is not the part" for i in range(3) if not torch.equal(bits[0], bits[i + 1])]
        if live < ROWS and not bool((bits[0][live:] == 0x5A5A).all()):
            wrong.append("a row that is not live was written")
        if bool((bits[0] == 0x7F7F).any()):
            wrong.append("0x7f7f was sent")
        return wrong

    def seen_table(self) -> dict[str, torch.Tensor]:
        t, out, at = self.table, {}, 4
        for name, n in (("expert", 64), ("first", 65), ("route", 64), ("weight", 64), ("pick", 64)):
            out[name] = t[at : at + n].clone()
            at += n
        out["weight"], out["pick"], out["groups"] = out["weight"].view(F32), out["pick"].view(ROWS, PICKS), t[0].clone()
        return out


def table_of(pick: torch.Tensor, live: int) -> dict[str, torch.Tensor]:
    """What the table has to hold for these picks: experts by number, an expert's routes by row."""
    flat = pick[:live].reshape(-1).long()
    order = torch.argsort(flat, stable=True)
    expert, count = flat.unique(return_counts=True)
    return {"expert": expert, "first": torch.cat([count.new_zeros(1), count.cumsum(0)]), "route": order}


@dataclass
class Worst:
    """The largest errors seen, each as a part of the maker's own BF16 error on that row: of one card's part, of the four cards' sum; and of a route's weight, plain.
    others: rows whose picks are not the truth's, because two scores are closer than the BF16 run's error."""

    part: float = 0.0
    whole: float = 0.0
    weight: float = 0.0
    rounds: int = 0
    others: int = 0


@dataclass
class Rounds:
    """Every round of a case that the checks run: first row and number of live rows."""

    list: list[tuple[int, int]] = field(default_factory=list)

    @staticmethod
    def of(case: Case) -> Rounds:
        whole = [(a, ROWS) for a in range(0, case.rows, ROWS)]
        return Rounds(whole + [(a + 3 * live, live) for live in range(1, ROWS) for a in range(0, case.rows, 16) if 3 * live + live <= 16 and (a // 16 + live) % 2 == 0])


def relative(got: torch.Tensor, true: torch.Tensor) -> torch.Tensor:
    return (got.double() - true.double()).norm(dim=-1) / true.double().norm(dim=-1)


def right(b: Bench, pack: Pack, case: Case, worst: Worst, parts: dict[tuple[int, int], torch.Tensor], r: int) -> list[str]:
    """Card r's part of every round against the truth. The parts are kept for the four cards' sum; a row with other picks than the truth's is NaN there."""
    wrong = []
    for first, live in Rounds.of(case).list:
        rows = slice(first, first + live)
        where = f"layer {case.layer} card {r} rows {first} to {first + live - 1}"
        wrong += [f"{where}: {w}" for w in b.launch(pack, case.x_m[rows])]
        got = b.part[:live].float()
        said, same = table_right(b.seen_table(), case, rows, worst)
        wrong += [f"{where}: {w}" for w in said]
        got[~same] = torch.nan
        worst.rounds += 1
        if bool(same.any()):
            error = (relative(got, case.exp_part[rows, r]) / case.noise[rows])[same]
            worst.part = max(worst.part, float(error.max()))
            if not bool((error <= 1).all()):
                wrong.append(f"{where}: {float(error.max()):.2g} times as far from the truth as the maker's BF16 run")
        parts[first, live] = parts.get((first, live), torch.zeros(live, HIDDEN, device=b.device)) + got
    return wrong


def table_right(t: dict[str, torch.Tensor], case: Case, rows: slice, worst: Worst) -> tuple[list[str], torch.Tensor]:
    """The picks, the table made of them, the weights. Second: which rows have the truth's eight."""
    live, pick, true = rows.stop - rows.start, t["pick"][: rows.stop - rows.start], case.pick[rows].int()
    wrong, same = [], (pick.sort(-1).values == true.sort(-1).values).all(-1)
    if bool(((pick < 0) | (pick >= EXPERTS)).any()) or bool((pick.sort(-1).values.diff(dim=-1) == 0).any()):
        return [f"not eight different experts a row: {pick.tolist()}"], same
    if not torch.equal(pick, true):  # allowed only where the truth's scores are closer than the maker's own error
        room, score = case.score_noise[rows], case.route_score[rows].clone()
        mine = score.gather(1, pick.long())
        behind = (mine[:, 1:] - mine[:, :-1]).amax(-1)  # how much a later one is better than the one before it
        left = score.scatter(1, pick.long(), -torch.inf).amax(-1) - mine.amin(-1)  # and the best that was not taken than the worst that was
        off = torch.maximum(behind, left)
        if bool((off > room).any()):
            return [f"the picks are others: {pick.tolist()} instead of {true.tolist()}, scores apart {off.tolist()}, the BF16 run's error {room.tolist()}"], same
        worst.others += int((~same).sum())
    want = table_of(pick, live)
    groups = want["expert"].numel()
    if int(t["groups"]) != groups:
        return [f"{int(t['groups'])} distinct experts instead of {groups}"], same
    for name, n in (("expert", groups), ("first", groups + 1), ("route", live * PICKS)):
        if not torch.equal(t[name][:n].long(), want[name]):
            wrong.append(f"table: {name} is wrong")
    got, weight = (torch.zeros(live, EXPERTS, device=pick.device).scatter(1, p.long(), w) for p, w in ((pick, t["weight"][: live * PICKS].view(live, PICKS)), (true, case.pick_weight[rows])))
    off = float((got - weight)[same].abs().max()) if bool(same.any()) else 0.0
    worst.weight = max(worst.weight, off)
    return wrong + ([f"a route's weight is off by {off:.1e}"] if not off < 2e-3 else []), same


def sums_right(case: Case, parts: dict[tuple[int, int], torch.Tensor], worst: Worst) -> list[str]:
    wrong = []
    for (first, live), y in parts.items():
        known = ~y.isnan().any(-1)
        error = (relative(y, case.exp_out[first : first + live]) / case.noise[first : first + live])[known]
        if error.numel():
            worst.whole = max(worst.whole, float(error.max()))
            if not bool((error <= 1).all()):
                wrong.append(f"layer {case.layer} rows {first} to {first + live - 1}: the four cards' sum is {float(error.max()):.2g} times as far off as the BF16 run")
    return wrong


def same_bits(b: Bench, pack: Pack, case: Case, times: int = 12) -> list[str]:
    """A row's numbers do not depend on the launch, on the round before, nor on the rows beside it."""
    wrong = []
    b.launch(pack, case.x_m[:ROWS])
    whole = b.part.clone().view(torch.int16)
    for i in range(times):
        b.launch(pack, case.x_m[16 + 2 * i : 16 + 2 * i + 1 + i % ROWS])
        b.launch(pack, case.x_m[:ROWS])
        if not torch.equal(b.part.view(torch.int16), whole):
            wrong.append(f"the same round gives other bits the {i + 2}nd time")
    for live in range(1, ROWS):
        for first in range(0, ROWS - live + 1, 2):
            b.launch(pack, case.x_m[first : first + live])
            if not torch.equal(b.part.view(torch.int16)[:live], whole[first : first + live]):
                wrong.append(f"rows {first} to {first + live - 1} alone give other bits than among eight")
    return wrong


def ties(b: Bench, library: Library, pack: Pack, case: Case) -> list[str]:
    """Two experts with the same router row and bias score the same; the lower number comes first."""
    wrong = []
    for row in range(0, 48, 5):
        old = case.pick[row].tolist()
        for place in (0, 4, 7):
            one = old[place]
            for other in (e for e in ((one + 191) % EXPERTS, (one + 1) % EXPERTS, (one - 1) % EXPERTS) if e not in old):
                router, bias = pack.plain_router.clone(), pack.bias.clone()
                router[other], bias[other] = router[one], bias[one]
                b.fill(case.x_m[row : row + 1])
                library.run(b.args(Pack(pack.experts, turned(library, router), bias, pack.up_gs, pack.down_gs, router)))
                want = (old[:place] + sorted((one, other)) + old[place + 1 :])[:PICKS]
                got = b.seen_table()["pick"][0].tolist()
                if got != want:
                    wrong.append(f"row {row}: experts {one} and {other} score the same, picks {got} instead of {want}")
    return wrong


def idle(b: Bench, pack: Pack, case: Case) -> list[str]:
    """live = 0: nothing is written, and the round after it is right."""
    b.launch(pack, case.x_m[:ROWS])
    want = b.part.clone().view(torch.int16)
    b.fill(case.x_m[:0])
    before = b.memory.clone()
    b.library.run(b.args(pack))
    wrong = [] if torch.equal(before, b.memory) else ["a round without rows wrote something"]
    b.launch(pack, case.x_m[:ROWS])
    return wrong + ([] if torch.equal(b.part.view(torch.int16), want) else ["the round after one without rows gives other bits"])


def everything(library: Library, packs: Path, case: Case, device: torch.device, cards: tuple[int, ...] = (0, 1, 2, 3)) -> tuple[list[str], Worst]:
    worst, parts, wrong = Worst(), {}, []
    b = Bench(library, device)
    room = torch.empty(EXPERTS * library.expert_bytes, dtype=torch.uint8, device=device)
    for r in cards:
        pack = Pack.load(library, packs, case.layer, r, device, room)
        wrong += right(b, pack, case, worst, parts, r)
        if r == cards[0]:
            wrong += same_bits(b, pack, case) + ties(b, library, pack, case) + idle(b, pack, case)
    if len(cards) == CARDS:
        wrong += sums_right(case, parts, worst)
    return wrong, worst


def main() -> int:
    library, cases, device, bad = Library(Path(sys.argv[1])), Path(sys.argv[2]), torch.device("cuda"), 0
    for layer in map(int, sys.argv[3:]):
        wrong, worst = everything(library, PACKS, Case.load(cases / f"L{layer:02d}.pt", device), device)
        bad += len(wrong)
        print(f"layer {layer}: {'WRONG' if wrong else 'right'}, {worst.rounds} rounds; of the BF16 run's error on the same row the worst part has {worst.part:.3f}, the worst sum of four {worst.whole:.3f}; a route's weight is off by {worst.weight:.1e} at most; rows with other picks, scores too close to tell: {worst.others}", flush=True)
        for w in wrong[:12]:
            print("   ", w[:300])
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
