# SPDX-License-Identifier: Apache-2.0
"""How long does the attention take where it stands? A recorded CUDA graph of many layers, each with a slot, rows and tables of its own; before every launch
a stand-in for the wide multiply reads 35 MB, which empties the second-level cache, and writes the rows. The time of a launch is the graph's time less that of the
same graph without it, over the layers. Medians, versions in turn, one process.

    python clock.py --case L00r0.pt [L05r0.pt] --lib v1=DIR/libinkling2_attend.so [--lib ...] [--live 1 2 3 8] [--long 2400 32768 131064] [--trace LIB]

--cold puts a long program between the launches too, so that theirs has to be fetched again. --trace runs a -DTRACE build and prints when the parts of a block
were done.
"""
from __future__ import annotations

import argparse
import ctypes as c
import statistics
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import torch

from bench import FLOOR, RING, WIDE, Bench, Case, Library
from models.inkling2.build import built

DEV = torch.device("cuda")
BLOCKS, UNITS = 160, 13  # of the stand-in: 160 x 13 x 16 KB = 34 MB
EAT = BLOCKS * UNITS * 16384
SPAN = 16  # regions of that size the layers go through in turn


class Around:
    def __init__(self, path: Path) -> None:
        self.so = c.CDLL(str(path.resolve()))
        self.sink = torch.zeros(4, dtype=torch.int32, device=DEV)
        self.big = torch.randint(-(1 << 31), (1 << 31) - 1, (SPAN * EAT // 4,), dtype=torch.int32, device=DEV)

    def _sure(self, code: int) -> None:
        if code:
            raise RuntimeError(f"CUDA error {code} from the clock's own kernels")

    def eat(self, turn: int, rows: torch.Tensor, to: torch.Tensor) -> None:
        self._sure(self.so.clock_eat(c.c_void_p(self.big.data_ptr() + turn % SPAN * EAT), BLOCKS, UNITS, c.c_void_p(rows.data_ptr()), c.c_void_p(to.data_ptr()),
                                     rows.numel() * 2, c.c_void_p(self.sink.data_ptr()), c.c_void_p(torch.cuda.current_stream().cuda_stream)))

    def walk(self) -> None:
        self._sure(self.so.clock_walk(c.c_void_p(self.sink.data_ptr()), c.c_void_p(torch.cuda.current_stream().cuda_stream)))


@dataclass
class Entry:
    name: str
    graph: torch.cuda.CUDAGraph
    layers: int
    keep: list[object]
    times: list[float] = field(default_factory=list)


def record(layers: int, before: Callable[[int], None], launch: Callable[[int], None] | None) -> torch.cuda.CUDAGraph:
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for i in range(layers):
            before(i)
            if launch:
                launch(i)
        before(layers)
    return g


def clock(g: torch.cuda.CUDAGraph) -> float:
    """Microseconds between two of the card's own time stamps around one replay."""
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    g.replay()
    b.record()
    b.synchronize()
    return a.elapsed_time(b) * 1000


def benches(lib: Library, case: Case, layers: int, pos: int, live: int) -> tuple[list[Bench], torch.Tensor]:
    """A bench a layer, standing before a round at `pos`, and the round's rows."""
    places = RING if not case.far else -(-(pos + 8) // FLOOR) * FLOOR
    made = [Bench(lib, case, places, DEV, slot=0 if case.far else 1) for _ in range(layers)]
    rows = torch.full((8, WIDE), torch.nan, dtype=torch.float16, device=DEV)
    rows[:live] = case.wide[torch.arange(pos, pos + live, device=DEV) % case.rows]
    for b in made:
        b.begin(pos)
        b.round[:4] = torch.tensor([1, b.slot, pos, live], dtype=torch.int32)
    return made, rows


def trace(path: Path, around: Around, case: Case, pos: int, live: int) -> None:
    lib = Library(path)
    made, rows = benches(lib, case, 4, pos, live)
    g = record(4, lambda i: around.eat(i, rows, made[i % 4].wide), lambda i: lib.attend(made[i].args, torch.cuda.current_stream()))
    for _ in range(5):
        clock(g)
    print(f"trace: layer {case.layer} pos {pos} live {live}; clock ticks since the block's own start; first, middle, last block; then blocks against each other")
    stamps = 16  # near.cuh, far.cuh, put_together in common.cuh
    raw = made[2].room[-(80 * 16 * stamps * 8) :].view(torch.int64).view(80, 16, stamps)[: 80 if case.far else 70].cpu()
    zero = raw[:, 0, 0]
    names = ("start", "round there", "loads asked", "to the scores", "scores done", "to the sums", "parts out", "", "all there", "output out", "end")
    for who, warp in (("scoring warp 0", 0), ("adding warp 4", 4)):
        print("  ", who)
        for n, name in ((n, x) for n, x in enumerate(names) if x):
            t = raw[:, warp, n]
            t = (t - zero)[t > 0].sort().values
            if len(t):
                print(f"      {name:14s} {int(t[0]):7d} {int(t[len(t) // 2]):7d} {int(t[-1]):7d}   ({len(t)} blocks)")
    order = zero.sort().values - zero.min()
    print("   the blocks' starts by their own compute units' clocks:", [int(x) for x in order[:: max(1, len(order) // 12)]])


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--around", type=Path, help="the stand-ins; without it the tree's own")
    p.add_argument("--lib", action="append", default=[], help="name=path")
    p.add_argument("--case", nargs="+", type=Path, required=True)
    p.add_argument("--live", nargs="+", type=int, default=[1, 3, 8])
    p.add_argument("--long", nargs="+", type=int, default=[2400], help="positions of a global layer's rounds")
    p.add_argument("--layers", type=int, default=12)
    p.add_argument("--rounds", type=int, default=25)
    p.add_argument("--cold", action="store_true")
    p.add_argument("--trace", type=Path)
    a = p.parse_args()
    around = Around(a.around or built("inkling2_attend_clock"))
    print(f"{torch.cuda.get_device_name()}, {torch.cuda.get_device_properties(0).multi_processor_count} SMs, {a.layers} layers, median of {a.rounds}")
    for path in a.case:
        case = Case.load(path, DEV)
        for pos in a.long if case.far else [1500]:
            layers = min(a.layers, 4) if pos > 40_000 else a.layers
            entries: list[Entry] = []
            for cold in (False, True) if a.cold else (False,):
                spare = torch.zeros(8, WIDE, dtype=torch.float16, device=DEV)

                def before(i: int, to: Callable[[int], torch.Tensor], rows: torch.Tensor, cold: bool = cold) -> None:
                    around.eat(i, rows, to(i))
                    if cold:
                        around.walk()

                zero = Entry(f"nothing{' cold' if cold else ''}", record(layers, lambda i: before(i, lambda _: spare, spare), None), layers, [spare])
                entries.append(zero)
                for spec in a.lib:
                    label, lib_path = spec.split("=", 1)
                    lib = Library(Path(lib_path))
                    for live in a.live:
                        made, rows = benches(lib, case, layers, pos, live)
                        g = record(layers, lambda i, made=made, rows=rows: before(i, lambda n: made[n % layers].wide, rows),
                                   lambda i, made=made, lib=lib: lib.attend(made[i].args, torch.cuda.current_stream()))
                        entries.append(Entry(f"{label}, {live} rows{', cold program' if cold else ''}", g, layers, [made, rows, lib]))
            for e in entries:
                clock(e.graph), clock(e.graph)
            for _ in range(a.rounds):
                for e in entries:
                    e.times.append(clock(e.graph))
            size = 4 * 256 * min(pos, 1088) if not case.far else 4 * 256 * pos
            print(f"layer {case.layer} ({'global' if case.far else 'local'}), pos {pos}: {size / 1e6:.2f} MB of keys and values")
            base = 0.0
            for e in entries:
                middle = statistics.median(e.times)
                if e.name.startswith("nothing"):
                    base = middle
                    print(f"   {e.name}: {middle / layers:.2f} us a layer")
                    continue
                fast, slow = sorted(e.times)[len(e.times) // 10], sorted(e.times)[-1 - len(e.times) // 10]
                wrong = [w for b in e.keep[0] for w in b.untouched()]
                us = (middle - base) / layers
                print(f"   {e.name:34s} {us:7.2f} us  ({(fast - base) / layers:.2f} to {(slow - base) / layers:.2f})  {size / us / 1000:5.0f} GB/s  {'; '.join(wrong)}")
            del entries
            torch.cuda.empty_cache()
            if a.trace:
                for live in a.live:
                    trace(a.trace, around, case, pos, live)


if __name__ == "__main__":
    main()
