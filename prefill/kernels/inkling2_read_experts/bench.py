# SPDX-License-Identifier: Apache-2.0
"""Libraries of the reading experts against one another on a V100: real routes, weights and rows of the real size with made-up contents.

    python bench.py same ROUTES.safetensors LIB.so LIB.so ...              the bits of the others are the first one's
    python bench.py time ROUTES.safetensors LIB.so ... [--rows 4096 877] [--each]   milliseconds a chunk, the mean of the layers' routes

ROUTES: `L{layer}.pick` and `L{layer}.weight` of a text's last rows. The times are taken in turns, forth and back through the libraries: three chunks out of a rest of 0.05 s, which is how a
follow-up finds the card, and four behind a tenth of a second of the same work, when the card's power limit has set its clock.
"""
from __future__ import annotations

import argparse
import ctypes
import time
from collections.abc import Callable
from pathlib import Path
from statistics import mean, median

import torch
from safetensors.torch import load_file

from bind import Library, ReadExperts

EXPERTS, SLABS, SLAB, HIDDEN, CARDS, MOST = 384, 3888, 1152, 4608, 4, 4096
SIZES = (64, 256, 512, 1024, 2048, 4096)
LIMIT, UNTOUCHED = 1_500_000_000, 0x5A5A
DEVICE = torch.device("cuda")


class Bench:
    """One card's memory for the experts of a layer and a chunk."""

    def __init__(self, libs: dict[str, Library], routes: dict[str, torch.Tensor], limit: int = LIMIT) -> None:
        self.libs, self.routes, self.limit = libs, routes, limit
        self.layers = sorted({k.split(".")[0] for k in routes}, key=lambda name: int(name.strip("L")))
        torch.manual_seed(1)
        self.pack = torch.empty(EXPERTS * SLABS * SLAB, dtype=torch.uint8, device=DEVICE)
        for part in self.pack.split(1 << 28):
            part.random_(0, 256)
        self.pack.view(EXPERTS, SLABS, SLAB)[:, :, 1024:].random_(104, 124)  # kept scales, small enough for every sum to stay finite
        self.gs = torch.full((EXPERTS,), 0.004, device=DEVICE)
        self.x = torch.randn(MOST, HIDDEN, device=DEVICE).half()
        self.work = torch.empty(max(lib.work_bytes(MOST) for lib in libs.values()), dtype=torch.uint8, device=DEVICE)
        self.pick, self.weight = torch.zeros(MOST, 8, dtype=torch.int32, device=DEVICE), torch.zeros(MOST, 8, device=DEVICE)
        self.live, self.late = torch.zeros(1, dtype=torch.int32, device=DEVICE), torch.zeros(1, dtype=torch.int32).pin_memory()
        self.out = {name: torch.zeros(MOST, HIDDEN, dtype=torch.int16, device=DEVICE) for name in libs}

    def chunk(self, layer: str, live: int) -> dict[str, Callable[[], None]]:
        """For every library a call that launches this chunk."""
        rows, last = min(n for n in SIZES if n >= live), len(self.routes[f"{layer}.pick"])
        self.pick[:live], self.weight[:live] = self.routes[f"{layer}.pick"][last - live :], self.routes[f"{layer}.weight"][last - live :]
        self.live.fill_(live)

        def call(name: str) -> Callable[[], None]:
            quarters = self.out[name][:rows].chunk(CARDS)
            args = ReadExperts(*(t.data_ptr() for t in (self.pack, self.gs, self.gs, self.x, self.pick, self.weight, self.live)), (ctypes.c_void_p * CARDS)(*(q.data_ptr() for q in quarters)),
                               self.work.data_ptr(), rows, self.late.data_ptr(), self.limit)

            def go() -> None:
                if code := self.libs[name].experts(args, torch.cuda.current_stream().cuda_stream):
                    raise RuntimeError(f"{name}: CUDA error {code}")

            return go

        return {name: call(name) for name in self.libs}

    def same(self, sizes: list[int]) -> int:
        first, wrong = next(iter(self.libs)), 0
        for layer in self.layers[::3]:
            for live in sizes:
                for name, go in self.chunk(layer, live).items():
                    self.out[name].fill_(UNTOUCHED)
                    self.work.fill_(0xFF)
                    go()
                torch.cuda.synchronize()
                for name, out in self.out.items():
                    others, lost = int((out != self.out[first]).sum()), int((~out[:live].view(torch.half).isfinite()).sum())
                    wrong += others + lost
                    print(f"{layer}, {live} rows, {name}: {others} of {live * HIDDEN} numbers unlike {first}'s, {lost} not finite", flush=True)
        return wrong

    def times(self, sizes: list[int], each: bool) -> None:
        for live in sizes:
            got: dict[str, list[tuple[float, float]]] = {name: [] for name in self.libs}
            for layer in self.layers:
                calls = self.chunk(layer, live)
                for name in (*calls, *reversed(calls)):
                    got[name].append(rested_and_held(calls[name]))
            base = mean(rest for rest, _ in got[next(iter(got))])
            for name, pairs in got.items():
                rest, held = (mean(x) for x in zip(*pairs))
                print(f"{live} rows, {name}: {rest:.3f} ms out of a rest ({rest / base - 1:+.0%}), {held:.3f} held", flush=True)
                if each:  # forth and back: two figures a layer
                    by = [(mean(x) for x in zip(*pairs[2 * i : 2 * i + 2])) for i in range(len(self.layers))]
                    touched = [len(self.routes[f"{layer}.pick"][-live:].unique()) for layer in self.layers]
                    print("  " + "  ".join(f"{layer} {n}: {rest:.3f} {held:.3f}" for layer, n, (rest, held) in zip(self.layers, touched, by)), flush=True)


def rested_and_held(go: Callable[[], None]) -> tuple[float, float]:
    def spent(count: int) -> float:
        marks = [torch.cuda.Event(enable_timing=True) for _ in range(count + 1)]
        marks[0].record()
        for mark in marks[1:]:
            go()
            mark.record()
        torch.cuda.synchronize()
        return median(a.elapsed_time(b) for a, b in zip(marks, marks[1:]))

    go()
    torch.cuda.synchronize()
    time.sleep(0.05)
    rest = spent(3)
    for _ in range(int(100 / rest)):
        go()
    return rest, spent(4)


def main() -> int:
    ask = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ask.add_argument("what", choices=("same", "time"))
    ask.add_argument("routes", type=Path)
    ask.add_argument("libs", type=Path, nargs="+")
    ask.add_argument("--rows", type=int, nargs="+")
    ask.add_argument("--each", action="store_true", help="also layer by layer: experts that the chunk touches, ms out of a rest, ms held")
    ask.add_argument("--limit", type=int, default=LIMIT, help="clock ticks a block waits for its tile's inner values: a second; under memcheck a tall block alone may take one")
    args = ask.parse_args()
    bench = Bench({str(f.parent.name + "/" + f.stem): Library(f.resolve()) for f in args.libs}, {k: t.to(DEVICE) for k, t in load_file(args.routes).items()}, args.limit)
    print(torch.cuda.get_device_name(DEVICE), flush=True)
    wrong = bench.same(args.rows or [4096, 877, 256, 131, 64, 3]) if args.what == "same" else bench.times(args.rows or [4096, 1896, 877, 465, 256, 128, 64], args.each)
    if int(bench.late[0]):
        raise SystemExit(f"a block waited in vain for tile {int(bench.late[0]) - 1}")
    return 1 if wrong else 0


if __name__ == "__main__":
    raise SystemExit(main())
