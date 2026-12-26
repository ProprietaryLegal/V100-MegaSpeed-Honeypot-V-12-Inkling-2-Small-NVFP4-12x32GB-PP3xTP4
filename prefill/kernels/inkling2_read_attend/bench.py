# SPDX-License-Identifier: Apache-2.0
"""Times the launches on the card, recorded in a CUDA graph with a neighbour before each that reads 64 MB, so that nothing of ours is left in the caches.

    python bench.py LIBRARY DENSE_LIBRARY KIT...        (kits made by kit.py)

A figure is the median over the runs of a graph with REPEAT copies of (neighbour, launch), less the graph with the neighbours alone, divided by REPEAT."""
from __future__ import annotations

import statistics
import sys
from collections.abc import Callable
from pathlib import Path

import torch

sys.path[:0] = [str(Path(__file__).resolve().parents[3]), str(Path(__file__).resolve().parent)]
import check  # noqa: E402
import dense  # noqa: E402  the dense kernel's, brought in by check
from bind import Library  # noqa: E402
from check import Case  # noqa: E402
from kit import load  # noqa: E402

from models.inkling2 import shape as s  # noqa: E402

REPEAT, RUNS = 16, 9


def recorded(work: Callable[[], None]) -> float:
    """Milliseconds of `work` recorded once, median of RUNS."""
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        work()
    times = []
    for i in range(RUNS + 2):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        graph.replay()
        b.record()
        b.synchronize()
        if i >= 2:
            times.append(a.elapsed_time(b))
    return statistics.median(times)


class Neighbour:
    def __init__(self) -> None:
        self.big = torch.zeros(16 << 20, device="cuda")
        self.out = torch.zeros((), device="cuda")
        self.alone = recorded(lambda: [self() for _ in range(REPEAT)][0])

    def __call__(self) -> None:
        torch.sum(self.big, 0, out=self.out)

    def beside(self, work: Callable[[], None]) -> float:
        """Microseconds of `work` behind this neighbour."""
        def both() -> None:
            for _ in range(REPEAT):
                self()
                work()
        return (recorded(both) - self.alone) / REPEAT * 1e3


def bench(lib: Library, g: check.Given, c: Case, near: Neighbour) -> str:
    run = check.prepare(lib, g, c)
    stream = lambda: torch.cuda.current_stream().cuda_stream
    one = {step: near.beside(lambda: lib.launch(step, run.args, stream())) for step in Library.STEPS}
    whole = near.beside(lambda: [lib.launch(step, run.args, stream()) for step in Library.STEPS][0])
    keys = sum(min(p + 1, 10**9 if g.far else s.REACH) for p in range(c.start, c.start + c.live))  # keys that some row sees, summed over the rows
    flop = keys * s.HEADS_CARD * s.HEAD * 4  # scores and values, a product and a sum each
    return f"{c}: {', '.join(f'{k} {v:.1f} us' for k, v in one.items())}; together {whole:.1f} us; attention {flop / one['attend'] / 1e6:.1f} TFLOPS of what the rows see"


def half(lib: Library, g: check.Given, w: check.Weights, c: Case, near: Neighbour) -> str:
    """The five launches of the half one behind the other, and the two multiplies alone."""
    run = check.prepare(lib, g, c)
    x, part = g.kit.x[:, : c.rows].contiguous(), torch.empty(c.rows, s.HIDDEN, dtype=torch.float16, device="cuda")
    y, out, head = run.kept["y"], run.kept["out"], run.kept["head"]
    wide = lambda: check.multiply(lib, w.wide, tuple(x), list(y.chunk(4)), check.WIDE_COLUMNS, head)
    back = lambda: check.multiply(lib, w.out, (out.view(torch.float16),), list(part.chunk(4)), (0, 0, 0), head)
    middle = lambda: [lib.launch(step, run.args, torch.cuda.current_stream().cuda_stream) for step in Library.STEPS]
    a, b, all_ = near.beside(wide), near.beside(back), near.beside(lambda: [wide(), middle(), back()][0])
    flop = lambda m, us: 2 * c.rows * m.shape.k * m.width / us / 1e6
    return f"{c}: wide {a:.1f} us ({flop(w.wide, a):.1f} TFLOPS), out {b:.1f} us ({flop(w.out, b):.1f} TFLOPS), all five launches {all_:.1f} us"


def main() -> None:
    lib, near = Library(Path(sys.argv[1])), Neighbour()
    dense_lib = dense.Library(Path(sys.argv[2]))
    print(torch.cuda.get_device_name(), f"neighbour alone {near.alone / REPEAT * 1e3:.1f} us", flush=True)
    for name in sys.argv[3:]:
        kit = load(Path(name), torch.device("cuda"))
        if s.is_global(kit.layer):
            tasks = [(1, Case(4096, 0, 4096)), (1, Case(1024, 1024, 1024)), (1, Case(64, 4096, 64, 48))]
            tasks += [(7, Case(4096, 28672, 4096, cap=32768)), (7, Case(64, 28672, 64, 80, 32768)), (26, Case(4096, 126976, 4096, cap=131072)), (26, Case(64, 126976, 64, 80, 131072))]
        else:
            tasks = [(1, Case(n, 1028, n, blocks)) for n, blocks in ((4096, 80), (1024, 80), (256, 80), (256, 48), (64, 80), (64, 48), (64, 24))]
        weights = check.Weights.of(dense_lib, kit)
        g = check.given(kit)
        for n in (4096, 1024, 256, 64):
            print(f"layer {kit.layer} card {kit.r},", half(lib, g, weights, Case(n, 1028, n), near), flush=True)
        given: dict[int, check.Given] = {}
        for times, case in tasks:
            if times not in given:
                given.clear()
                given[times] = check.given(kit, times)
            print(f"layer {kit.layer} card {kit.r},", bench(lib, given[times], case, near), flush=True)


if __name__ == "__main__":
    main()
