# SPDX-License-Identifier: Apache-2.0
"""How long the experts' half of a layer takes, by the card's own clock: one recorded graph as long as a round, a neighbour before every launch that empties the caches,
the experts of every launch at another place in the card's memory, golden rows.

    python clock.py LIBRARY STANDIN CASES LAYER [--copies 16] [--launches 48] [--also LIBRARY ...] [--trace TRACELIBRARY]

time = (graph with the neighbours and the kernel - graph with the neighbours alone) / launches, median of the replays. Floor = bytes the round must read (4,478,976 an expert,
3,538,944 for the router) / what this card reads in a row, measured in the same run.
"""
from __future__ import annotations

import argparse
import ctypes
import statistics
from pathlib import Path

import torch
from bench import EXPERTS, PACKS, ROWS, Bench, Case, Library, Pack

ROUTER_BYTES = 3_538_944
Graph = torch.cuda.CUDAGraph


def milliseconds(graph: Graph, times: int) -> float:
    took = []
    for i in range(times + 2):
        a, b = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        a.record()
        graph.replay()
        b.record()
        b.synchronize()
        took.append(a.elapsed_time(b))
    return statistics.median(took[2:])


def rounds(case: Case) -> list[tuple[int, int, torch.Tensor]]:
    """(live rows, distinct experts, rows): neighbouring rows of the texts, for every number of live rows the fewest, the middle and the most experts; and rows of
    different texts together, which reach more."""
    def distinct(rows: torch.Tensor) -> int:
        return int(case.pick[rows].unique().numel())
    found = []
    for live in (1, 2, 3, 4, 6, 8):
        some = [torch.arange(a, a + live) for w in range(0, case.rows, 16) for a in range(w, w + 17 - live)]
        some.sort(key=distinct)
        found += [(live, distinct(rows), rows) for rows in ([some[0]] if live == 1 else [some[0], some[len(some) // 2], some[-1]])]
    mixed: list[int] = []
    while len(mixed) < ROWS:
        mixed.append(max((r for r in range(case.rows) if r not in mixed), key=lambda r: distinct(torch.tensor([*mixed, r]))))
    return [*found, (ROWS, distinct(torch.tensor(mixed)), torch.tensor(mixed))]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("library", type=Path), p.add_argument("standin", type=Path), p.add_argument("cases", type=Path), p.add_argument("layer", type=int)
    p.add_argument("--copies", type=int, default=16), p.add_argument("--launches", type=int, default=48), p.add_argument("--replays", type=int, default=15)
    p.add_argument("--card", type=int, default=0), p.add_argument("--sweep", type=int, default=16 << 20), p.add_argument("--trace", type=Path), p.add_argument("--also", type=Path, nargs="*", default=[])
    o = p.parse_args()
    device = torch.device("cuda")
    library, neighbour = Library(o.library), ctypes.CDLL(str(o.standin))
    neighbour.standin_sweep.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_void_p, ctypes.c_void_p]
    size = EXPERTS * library.expert_bytes
    memory = torch.empty(o.copies * size, dtype=torch.uint8, device=device)
    pack = Pack.load(library, PACKS, o.layer, o.card, device, memory[:size], only_time=True)
    for i in range(1, o.copies):
        memory[i * size : (i + 1) * size] = memory[:size]
    case = Case.load(o.cases / f"L{o.layer:02d}.pt", device)
    nothing = torch.zeros(4, dtype=torch.int32, device=device)

    def sweep(i: int, size: int) -> None:
        at = (i * 997 % 1000) * (memory.numel() - size) // 1000 // 4096 * 4096
        Library.sure(neighbour.standin_sweep(memory.data_ptr() + at, size, nothing.data_ptr(), torch.cuda.current_stream().cuda_stream))

    def recorded(body) -> Graph:
        g = Graph()
        with torch.cuda.graph(g):
            for i in range(o.launches):
                body(i)
        return g

    def one(lib: Library, b: Bench, i: int) -> None:
        a = b.args(pack)
        a.experts = memory.data_ptr() + (i % o.copies) * size
        lib.run(a)

    big = 256 << 20
    ceiling = o.launches * big / milliseconds(recorded(lambda i: sweep(i, big)), 5) / 1e6
    alone = milliseconds(recorded(lambda i: sweep(i, o.sweep)), o.replays)
    empty = milliseconds(recorded(lambda i: sweep(i, 0)), o.replays) * 1e3 / o.launches
    print(f"{torch.cuda.get_device_name()}, reads {ceiling:.0f} GB/s in a row; an empty launch {empty:.2f} us, a neighbour of {o.sweep >> 20} MB {alone * 1e3 / o.launches:.2f} us; layer {o.layer}, "
          f"{o.copies} copies = {memory.numel() / 1e9:.1f} GB, {o.launches} launches a graph", flush=True)
    for path in [o.library, *o.also]:
        lib = Library(path)
        b = Bench(lib, device)

        def both(i: int) -> None:
            sweep(i, o.sweep)
            one(lib, b, i)

        with_neighbours, by_itself = recorded(both), recorded(lambda i: one(lib, b, i))
        print(path.name)
        print("live distinct     MB   floor us   in a layer us  ratio  over floor us | back to back us")
        points = []
        for live, d, rows in rounds(case):
            b.fill(case.x_m[rows])
            took = (milliseconds(with_neighbours, o.replays) - alone) * 1e3 / o.launches
            row = milliseconds(by_itself, o.replays) * 1e3 / o.launches
            if int(b.status):
                raise RuntimeError(f"status {int(b.status) & 0xffffffff:#x}")
            size_ = d * library.expert_bytes + ROUTER_BYTES
            floor = size_ / ceiling / 1e3
            points.append((d, took))
            print(f"{live:4d} {d:8d} {size_ / 1e6:6.1f} {floor:10.1f} {took:15.1f} {took / floor:6.3f} {took - floor:14.1f} | {row:.1f}", flush=True)
        n, sx, sy = len(points), sum(d for d, _ in points), sum(t for _, t in points)
        slope = (n * sum(d * t for d, t in points) - sx * sy) / (n * sum(d * d for d, _ in points) - sx * sx)
        print(f"line through these: {(sy - slope * sx) / n:.1f} us + {slope:.3f} us an expert (the floor's: {ROUTER_BYTES / ceiling / 1e3:.1f} + {library.expert_bytes / ceiling / 1e3:.3f})", flush=True)
    if o.trace:
        lib = Library(o.trace)
        b = Bench(lib, device)
        g = recorded(lambda i: (sweep(i, o.sweep), one(lib, b, i)))
        for live, d, rows in rounds(case):
            if live in (1, 2, 3, 8):
                b.fill(case.x_m[rows])
                seen = []
                for _ in range(5):
                    g.replay()
                    torch.cuda.synchronize()
                    seen.append(marks(b, lib))
                print(f"live {live}, {d} experts: us after the first unit's start, earliest / middle / latest")
                for name, *t in seen[-1]:
                    print(f"    {name:28s} {t[0]:7.2f} {t[1]:7.2f} {t[2]:7.2f}")


NAMES = {("reader", 0): "start", ("reader", 1): "x is there", ("reader", 2): "routers multiplied", ("reader", 3): "all scores are there", ("reader", 4): "half a row's eight picked",
         ("reader", 5): "table made", ("reader", 6): "first loads of up out", ("reader", 7): "up done", ("reader", 8): "first activations there", ("reader", 9): "last activations there",
         ("reader", 10): "down done", ("reader", 15): "end", ("porter", 6): "porter: other jobs done", ("porter", 7): "porter: rows free", ("porter", 8): "porter: first pieces in",
         ("porter", 9): "porter: all pieces in"}


def marks(b: Bench, lib: Library) -> list[tuple[str, float, float, float]]:
    """The last launch's marks of all units on the card's common time."""
    blocks, warps, n = 80, 20, 16
    words = blocks * warps * n * 8
    m = b.scratch[-(-(2 * 8 * 384 * 4 + 2 * 64 * 576 * 2 + 320) // 8) * 8 :][:words]
    m = m.clone().view(torch.int64).view(blocks, warps, n).cpu()
    c0, t0, c1, t1 = (m[:, 19, i].double() for i in range(4))
    rate = ((t1 - t0) / (c1 - c0)).median()
    time = (t0[:, None, None] + (m[:, :19].double() - c0[:, None, None]) * rate) / 1e3
    begin = time[:, :, 0].min()
    out = []
    for (who, i), name in NAMES.items():
        t = (time[:, :18, i] if who == "reader" else time[:, 18, i]).flatten() - begin
        t = t[(t > -1) & (t < 5000)].sort().values
        out.append((name, float(t[0]), float(t[len(t) // 2]), float(t[-1])))
    return sorted(out, key=lambda x: x[2])


if __name__ == "__main__":
    main()
