# SPDX-License-Identifier: Apache-2.0
"""Where the units' time goes in the reading experts' large launch, on a V100, from a library built with -DTRACE (its blocks write down when they began, had their input, made their last sum, ended).

    python trace.py ROUTES.safetensors LIB.so [--rows 4096 877 256 64] [--layers L23 L35]

A unit has room for two blocks at once: two places, 80 units. Printed as shares of all places from the first block's beginning to the last one's end: loops of the up and of the down
blocks, down blocks that wait for their input, what follows a block's last sum, the gaps between two blocks of a place, and places without a block at the end. Beside it what the
products alone would take of the tensor cores' time, and for each height of a tile how long a block's loop takes against its products. The units' clocks are laid on one another at the
beginning of each unit's first block.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import mean

import torch
from safetensors.torch import load_file

from bench import DEVICE, SIZES, Bench
from bind import Library

UNITS, PLACES, UP, DOWN, TALL, EXPERTS, PICKS = 80, 2, 3, 12, 48, 384, 8
UP_SLABS, DOWN_SLABS, COLUMNS = 72, 9, 3  # turns of a block's loop; tiles of 32 columns a warp has
MARK = 5  # words of eight bytes: (unit, rows), begun, ready, summed, ended


def products(panels: int, down: bool) -> int:
    """Clocks a unit's tensor cores need for one block: a turn has 16 groups of four inputs, a product of 8 rows, 32 columns and four inputs keeps a quarter of a unit busy for 8 clocks,
    and a block has a warp for each quarter."""
    return (DOWN_SLABS if down else UP_SLABS) * 16 * panels * COLUMNS * 8


def tiles_most(rows: int) -> int:
    return PICKS * rows // TALL + min(PICKS * rows, EXPERTS)


def marks(bench: Bench, lib: Library, rows: int) -> torch.Tensor:
    count = tiles_most(rows) * (UP + DOWN)
    size = (count * MARK * 8 + 255) // 256 * 256
    end = lib.work_bytes(rows)
    return bench.work[end - size :][: count * MARK * 8].view(torch.int64).view(count, MARK).cpu()


def told(m: torch.Tensor, tiles: int, ms: float) -> None:
    unit, rows = (m[:, 0] & 0xFFFFFFFF), m[:, 0] >> 32
    number = torch.arange(len(m))
    down = number >= UP * tiles
    there = rows > 0
    start = {int(u): int(m[unit == u, 1].min()) for u in unit[there].unique()}
    zero = torch.tensor([start.get(int(u), 0) for u in unit])[:, None]
    at = m[:, 1:] - zero
    whole = int(at[there, 3].max())
    free = gaps = 0
    for u in start:
        mine = at[(unit == u) & there]
        ends = [0] * PLACES
        for begun, _, _, ended in mine[mine[:, 0].argsort()].tolist():
            place = min(range(PLACES), key=lambda i: ends[i])
            gaps += max(0, begun - ends[place])
            ends[place] = ended
        free += sum(whole - e for e in ends)
    free += (UNITS - len(start)) * PLACES * whole
    all_ = UNITS * PLACES * whole
    share = lambda x: f"{float(x) / all_:.0%}"
    up_, down_ = there & ~down, there & down
    panels = (rows + 7) // 8
    need = sum(products(int(p), bool(d)) for p, d in zip(panels[there], down[there]))
    print(f"  {whole} clocks in {ms:.3f} ms ({whole / ms / 1e3:.0f} MHz if the launch were all of it), {len(start)} units; products alone {need / UNITS / whole:.0%} of the tensor cores' time")
    print(f"  places: up loops {share((at[up_, 2] - at[up_, 1]).sum())}, down loops {share((at[down_, 2] - at[down_, 1]).sum())}, down blocks waiting {share((at[down_, 1] - at[down_, 0]).sum())}, "
          f"behind the last sum: up {share((at[up_, 3] - at[up_, 2]).sum())}, down {share((at[down_, 3] - at[down_, 2]).sum())}; gaps {share(gaps)}, no block left {share(free)}")
    last_up = int(at[up_, 3].max())
    print(f"  the last up block ends at {last_up / whole:.0%}, the first down block begins at {int(at[down_, 0].min()) / whole:.0%}; half of the units have no block left at "
          f"{sorted(int(at[(unit == u) & there, 3].max()) for u in start)[len(start) // 2] / whole:.0%}")
    for name, some, is_down in (("up", up_, False), ("down", down_, True)):
        by: dict[int, list[tuple[int, int]]] = defaultdict(list)
        for p, a, b, c in zip(panels[some].tolist(), at[some, 1].tolist(), at[some, 2].tolist(), at[some, 3].tolist()):
            by[p].append((b - a, c - b))
        print(f"  {name}: " + "; ".join(f"{8 * p} rows, {len(v)} blocks: loop {mean(x for x, _ in v):.0f} clocks, products {products(p, is_down)}, behind {mean(y for _, y in v):.0f}" for p, v in sorted(by.items())))


def main() -> int:
    ask = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ask.add_argument("routes", type=Path)
    ask.add_argument("lib", type=Path)
    ask.add_argument("--rows", type=int, nargs="+", default=[4096, 877, 256, 64])
    ask.add_argument("--layers", nargs="+")
    args = ask.parse_args()
    lib = Library(args.lib.resolve())
    bench = Bench({"trace": lib}, {k: t.to(DEVICE) for k, t in load_file(args.routes).items()})
    print(torch.cuda.get_device_name(DEVICE), flush=True)
    for live in args.rows:
        rows = min(n for n in SIZES if n >= live)
        for layer in args.layers or bench.layers[::4]:
            go = bench.chunk(layer, live)["trace"]
            for _ in range(3):
                go()
            before, behind = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            before.record(), go(), behind.record()
            torch.cuda.synchronize()
            counts = torch.bincount(bench.pick[:live].flatten().long(), minlength=EXPERTS)
            tiles = int(((counts + TALL - 1) // TALL).sum())
            print(f"{layer}, {live} rows, {int((counts > 0).sum())} experts, {tiles} tiles", flush=True)
            told(marks(bench, lib, rows), tiles, before.elapsed_time(behind))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
