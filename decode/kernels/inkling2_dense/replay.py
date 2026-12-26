# SPDX-License-Identifier: Apache-2.0
"""How long does a multiply take where it stands? A recorded CUDA graph of many layers: a stand-in that empties the second-level cache, then the launch, each with a matrix of its own.
The time of a launch is the graph's time less that of the same graph without it, over the layers. Medians, versions in turn, one process.

    python replay.py --lib plain=DIR/libinkling2_dense.so [--lib other=...] [--shape wide out head] [--bits 16 12]
"""
from __future__ import annotations

import argparse
import ctypes as c
import statistics
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import torch

from dense import Library, Matrix, padded
from models.inkling2.build import built

DEV = torch.device("cuda")
SHAPES = {"wide": (4608, (3276, 256, 256)), "wideglobal": (4608, (3276, 264, 264)), "out": (1536, (4608, 0, 0)), "head": (4608, (50256, 0, 0)),
          "draftup": (4608, (9216, 0, 0)), "draftdown": (4608, (4608, 0, 0))}
MIB = 1 << 20
Launch = Callable[[int], None]  # of layer i


class Replay:
    def __init__(self, path: Path) -> None:
        self.so = c.CDLL(str(path))
        self.sink = torch.zeros(4, dtype=torch.int32, device=DEV)
        self.big = torch.randint(-(1 << 31), (1 << 31) - 1, (768 * MIB // 4,), dtype=torch.int32, device=DEV)

    def eat(self, blocks: int, units: int, bits: int, at: int = 0) -> None:
        """Reads blocks x units x 8 x bits x 128 bytes from byte `at` of the big buffer."""
        if at + blocks * units * 8 * bits * 128 > self.big.numel() * 4:
            raise ValueError("past the buffer")
        rc = self.so.replay_eat(c.c_void_p(self.big.data_ptr() + at), blocks, units, bits, c.c_void_p(self.sink.data_ptr()), c.c_void_p(torch.cuda.current_stream().cuda_stream))
        if rc:
            raise RuntimeError(f"replay_eat: {rc}")

    def spin(self, blocks: int, ticks: int) -> None:
        rc = self.so.replay_spin(blocks, ticks, c.c_void_p(self.sink.data_ptr()), c.c_void_p(torch.cuda.current_stream().cuda_stream))
        if rc:
            raise RuntimeError(f"replay_spin: {rc}")

    def relay(self, words: torch.Tensor, n: int, ticks: int, late: torch.Tensor, most: int = 20_000_000) -> None:
        rc = self.so.replay_relay(c.c_void_p(words.data_ptr()), n, ticks, c.c_longlong(most), c.c_void_p(late.data_ptr()), c.c_void_p(torch.cuda.current_stream().cuda_stream))
        if rc:
            raise RuntimeError(f"replay_relay: {rc}")

    def walk(self) -> None:
        rc = self.so.replay_walk(c.c_void_p(self.sink.data_ptr()), c.c_void_p(torch.cuda.current_stream().cuda_stream))
        if rc:
            raise RuntimeError(f"replay_walk: {rc}")


@dataclass
class Entry:
    name: str
    bytes: int  # of weights a launch reads
    graph: torch.cuda.CUDAGraph
    times: list[float]


def record(layers: int, before: Callable[[], None], launch: Launch | None) -> torch.cuda.CUDAGraph:
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for i in range(layers):
            before()
            if launch:
                launch(i)
        before()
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
    p.add_argument("--replay", type=Path, help="the stand-ins; without it the tree's own")
    p.add_argument("--lib", action="append", default=[], help="name=path")
    p.add_argument("--shape", nargs="+", default=["wide", "out"], choices=SHAPES)
    p.add_argument("--bits", nargs="+", type=int, default=[16, 12, 11, 8])
    p.add_argument("--live", nargs="+", type=int, default=[8], help="live rows of the round")
    p.add_argument("--layers", type=int, default=12)
    p.add_argument("--rounds", type=int, default=30)
    p.add_argument("--cold", action="store_true", help="a long program between the launches as well, so that theirs is fetched again")
    a = p.parse_args()
    r = Replay(a.replay or built("inkling2_dense_replay"))
    print(f"{torch.cuda.get_device_name()}, {torch.cuda.get_device_properties(0).multi_processor_count} SMs, {a.layers} layers, median of {a.rounds}, program {'cold' if a.cold else 'warm'}")

    whole = [record(1, lambda: None, lambda _: r.eat(160, 256, 16))]  # 160 blocks of 4 MiB
    for g in whole:
        clock(g)
    t = [statistics.median(clock(g) for _ in range(15)) for g in whole]
    ceiling = 160 * 256 * 8 * 4 * 512 / t[0] / 1000
    print(f"ceiling: 640 MiB in one launch, reading only: {ceiling:.0f} GB/s ({t[0]:.0f} us)")

    def before() -> None:
        r.eat(160, 10, 16)  # 25 MiB
        if a.cold:
            r.walk()

    x = {k: torch.randn(3, 8, k, device=DEV).half() for k, _ in SHAPES.values()}
    empty = Entry("nothing between", 0, record(a.layers, before, None), [])
    for name in a.shape:
        k, rows = SHAPES[name]
        layers = a.layers if name != "head" else 4
        base = empty if layers == a.layers else Entry("nothing between", 0, record(layers, before, None), [])
        entries, keep = [base], []
        tiles = sum(padded(n) for n in rows) // 32
        for bits in a.bits:
            size = tiles * 4 * k * bits
            if name != "head":
                entries.append(Entry(f"{name} {bits} bit, reading only", size, record(layers, before, lambda i, b=bits, s=size: r.eat(tiles, k // 256, b, i * s)), []))
            src = (torch.randn(sum(rows), k, device=DEV) * 0.01).bfloat16()
            for spec in a.lib:
                label, path = spec.split("=", 1)
                lib = Library(Path(path))
                ms = [Matrix.of(lib, src, rows, bits) for _ in range(layers)]
                y = torch.empty(8, ms[0].width, dtype=torch.float32 if name == "head" else torch.float16, device=DEV)
                for live in a.live:
                    head = torch.tensor([1, 0, 17, live, *[5] * 8, 0, 0, -1, 0], dtype=torch.int32, device=DEV)
                    args = [m.args(tuple(x[k]), y, head=head) for m in ms]
                    keep.append((ms, y, args, head))
                    entries.append(Entry(f"{name} {bits} bit, {label}, {live} live", size, record(layers, before, lambda i, ms=ms, args=args: ms[i].multiply(args[i])), []))
            del src
        for e in entries:
            clock(e.graph)
        for _ in range(a.rounds):
            for e in entries:
                e.times.append(clock(e.graph))
        zero = statistics.median(entries[0].times)
        print(f"{name}: {k} x {sum(rows)}, {tiles} tiles; {zero / layers:.1f} us a layer without it")
        for e in entries[1:]:
            us = (statistics.median(e.times) - zero) / layers
            spread = (sorted(e.times)[len(e.times) // 10] - zero) / layers, (sorted(e.times)[-len(e.times) // 10] - zero) / layers
            print(f"   {e.name:42s} {us:8.2f} us  ({spread[0]:.2f} to {spread[1]:.2f})  {e.bytes / 1e6:7.2f} MB  {e.bytes / us / 1000:6.0f} GB/s  {e.bytes / us / 1000 / ceiling:6.1%} of the ceiling")
        for e in entries:
            e.graph.reset() if e is not empty else e.times.clear()
        del keep


if __name__ == "__main__":
    main()
