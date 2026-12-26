# SPDX-License-Identifier: Apache-2.0
"""How long does a settle take where it stands? One card, a recorded CUDA graph: for each settle of the layers in CASES a launch that reads 25 MB, as a multiply does, and ends by
writing the four letters, then the settle. Its time is the graph's less that of the same graph without it, over the settles. Medians, versions in turn, one process.

    python settle_replay.py CASES --lib plain=DIR/libinkling2_settle.so [--lib other=...] [--live 1 2 3 8] [--done 0] [--cold] [--beside]
"""
from __future__ import annotations

import argparse
import ctypes as c
import statistics
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import torch

from settle_cases import saved
from settle_check import Board, ready
from settle import CARDS, Library
from models.inkling2.build import built

DEV = torch.device("cuda", 0)
MIB = 1 << 20


class Around:
    """The launches that stand between settles."""

    def __init__(self, path: Path) -> None:
        self.so = c.CDLL(str(path))
        self.sink = torch.zeros(4, dtype=torch.int32, device=DEV)
        self.big = torch.randint(-(1 << 31), (1 << 31) - 1, (32 * MIB // 4,), dtype=torch.int32, device=DEV)

    def call(self, name: str, *args: object) -> None:
        rc = getattr(self.so, name)(*args, c.c_void_p(torch.cuda.current_stream().cuda_stream))
        if rc:
            raise RuntimeError(f"{name}: {rc}")

    def work(self, board: Board, i: int) -> None:
        """24.75 MiB read (144 blocks, 11 units of 16 KB each), then the letters of settle i written."""
        k, epoch = board.cards[0], board.steps[i].epoch
        to = (c.c_void_p * CARDS)(k.part[epoch].data_ptr(), *(k.mail[epoch, r].data_ptr() for r in range(1, CARDS)))
        self.call("replay_work", c.c_void_p(self.big.data_ptr()), 11, c.c_void_p(k.round.data_ptr()), to, CARDS, c.c_void_p(self.sink.data_ptr()))

    def walk(self) -> None:
        self.call("replay_walk", c.c_void_p(self.sink.data_ptr()))

    def nothing(self, blocks: int, threads: int) -> None:
        self.call("replay_nothing", blocks, threads)


@dataclass
class Entry:
    name: str
    graph: torch.cuda.CUDAGraph
    board: Board | None
    times: list[float] = field(default_factory=list)


def record(n: int, before: Callable[[int], None], launch: Callable[[int], None] | None, beside: bool = False) -> torch.cuda.CUDAGraph:
    """beside: the settle depends on what stands before its feeder, not on the feeder itself; the next feeder on both."""
    g, other = torch.cuda.CUDAGraph(), torch.cuda.Stream(DEV)
    with torch.cuda.graph(g):
        main = torch.cuda.current_stream()
        for i in range(n):
            if launch and beside:
                other.wait_stream(main)
                with torch.cuda.stream(other):
                    launch(i)
                before(i)
                main.wait_stream(other)
            else:
                before(i)
                if launch:
                    launch(i)
        before(0)
    return g


def clock(g: torch.cuda.CUDAGraph) -> float:
    """Microseconds between two of the card's own time stamps around one replay."""
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    g.replay()
    b.record()
    b.synchronize()
    return a.elapsed_time(b) * 1000


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("cases", type=Path)
    p.add_argument("--replay", type=Path, help="the stand-ins; without it the tree's own")
    p.add_argument("--lib", action="append", default=[], help="name=path")
    p.add_argument("--live", nargs="+", type=int, default=[1, 2, 3, 8])
    p.add_argument("--done", type=int, default=0, help="pretend this many completed blocks everywhere (0: as it is)")
    p.add_argument("--rounds", type=int, default=40)
    p.add_argument("--beside", action="store_true", help="also with each settle started together with its feeder")
    p.add_argument("--cold", action="store_true", help="a long program before every settle as well, so that its own is fetched again")
    a = p.parse_args()
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(min(1.0, 0.5e9 / torch.cuda.get_device_properties(0).total_memory))
    r, case = Around(a.replay or built("inkling2_settle_replay")), saved(a.cases)[0]
    n = len(case.settled)
    print(f"{torch.cuda.get_device_name()}, {torch.cuda.get_device_properties(0).multi_processor_count} SMs, {case.name}, {n} settles, {a.done or 'its own'} completed blocks, "
          f"median of {a.rounds}, program {'cold' if a.cold else 'warm'}")

    def entry(name: str, board: Board, launch: Callable[[int], None] | None, beside: bool = False) -> Entry:
        def before(i: int) -> None:
            if a.cold:
                r.walk()
            r.work(board, i)
        return Entry(name, record(n, before, launch, beside), board)

    entries = []
    for spec in a.lib:
        label, path = spec.split("=", 1)
        lib = Library(Path(path))
        board = Board(lib, case, [DEV])
        if not entries:
            entries += [entry("nothing between", board, None), entry("an empty launch, 80 x 256", board, lambda i: r.nothing(80, 256))]
        args = [board.args(board.cards[0], i) for i in range(n)]
        for s in args:
            if a.done and not s.keep:
                s.done = a.done
        def launch(i: int, lib: Library = lib, args: list = args) -> None:
            lib.call("inkling2_settle", args[i], torch.cuda.current_stream())
        entries += [entry(label, board, launch)] + ([entry(label + ", beside", board, launch, True)] if a.beside else [])
    for live in (0, *a.live):
        for e in entries:
            ready(e.board, 0, live)
            for t in (e.board.cards[0].blocks, e.board.cards[0].before, e.board.cards[0].rings):
                t.nan_to_num_(0.0)
            e.times.clear()
        for turn in range(a.rounds + 3):
            for e in entries:
                e.board.cards[0].mail.view(torch.int16).fill_(0x7F7F)  # the last feeder's letters, or all of them where no settle took them
                e.board.cards[0].part.view(torch.int16).fill_(0x7F7F)
                t = clock(e.graph)
                if turn > 2:
                    e.times.append(t)
        zero = statistics.median(entries[0].times)
        for e in entries[1:]:
            t = sorted(e.times)
            us, low, high = ((v - zero) / n for v in (statistics.median(t), t[len(t) // 10], t[-1 - len(t) // 10]))
            said = int(e.board.cards[0].status) & 0xFFFFFFFF
            print(f"   live {live}  {e.name:28s} {us:7.2f} us a settle  ({low:.2f} to {high:.2f}){f'   STATUS {said:08x}' if said else ''}")
        print(f"   live {live}  without it {zero / n:.2f} us a settle")


if __name__ == "__main__":
    main()
