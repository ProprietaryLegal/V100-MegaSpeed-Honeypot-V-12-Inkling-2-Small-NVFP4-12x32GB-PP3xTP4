# SPDX-License-Identifier: Apache-2.0
"""How long a chunk takes in a run of layers on a board, launch by launch inside the recorded graphs, by the cards' own clocks.

    python -m models.inkling2.chunk.replay opinion --layers 3 9 --libs FOLDER --cards 0 1 2 3 --chunks 4096 1024:900 64:12 --behind 0 100000 [--keep FILE]

`--chunks`: the graphs' rows and how many of them are live; `--behind`: so many tokens stand before the chunk (made-up keys and values: only the time is looked at). The live rows are the last ones of the
text, with the experts that they really choose. Every chunk is run `--times` times from the same state without a rest between, so that the cards' power limit counts as in a long text; `--rest` lets
the cards rest before each, as before a follow-up. The table: the mean of the cards and of the layers of a kind, the first layer left out (there the cards still wait for the last of them to be started).
"""
from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

import torch

from models.inkling2 import shape as s
from models.inkling2.chunk.check import Some, put, stage_of, strangers, wait
from models.inkling2.chunk.truth import text
from models.inkling2.chunk.whole import Chunks, launches
from models.inkling2.engine.stage import Stage
from models.inkling2.engine.steps import NAMES
from models.inkling2.places import PACKS
from models.inkling2.round.graphs import step_by_step

SLOT, WARM = 1, 2  # runs that are not counted


class State:
    """What `put` has made, kept on the cards."""

    def __init__(self, stage: Stage) -> None:
        self.views = [[m[name] for name in m.plan.places if name in ("chunk.partial", "chunk.blocks", "chunk.x")] for m in stage.memory]
        self.kept = [[v.clone() for v in views] for views in self.views]

    def back(self) -> None:
        for views, kept in zip(self.views, self.kept):
            for v, k in zip(views, kept):
                v.copy_(k, non_blocking=True)


def head(stage: Stage, step: int) -> None:
    """The next chunk's number: the launches of a board know each other by it."""
    for m in stage.memory:
        m["chunk.head"][0] = step


def run(stage: Stage, graphs: Chunks, rows: int, state: State, step: int, rest: float) -> tuple[list[list[float]], float]:
    """One chunk. Microseconds of every launch on every card, and from the first mark to the last of the slowest card."""
    state.back()
    head(stage, step)
    wait(stage)
    time.sleep(rest)
    graphs.start(rows)
    graphs.wait()
    stage.faults.look()
    pieces = graphs.pieces[rows]
    each = [[us for piece in pieces for us in piece.clocks[d].read()] for d in graphs.queues]
    return each, max(pieces[0].clocks[d].until(pieces[-1].clocks[d]) for d in graphs.queues)


def main() -> int:
    ask = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ask.add_argument("text")
    ask.add_argument("--layers", type=int, nargs=2, required=True, help="first, and one past the last")
    ask.add_argument("--libs", type=Path, required=True)
    ask.add_argument("--chunks", nargs="+", default=["4096", "2048", "1024", "512", "256", "64"])
    ask.add_argument("--behind", type=int, nargs="+", default=[0])
    ask.add_argument("--cards", type=int, nargs="+", default=[0])
    ask.add_argument("--bits", type=int, default=11, help="of a dense weight")
    ask.add_argument("--pack", type=Path, default=PACKS)
    ask.add_argument("--times", type=int, default=8)
    ask.add_argument("--rest", type=float, default=0.0, help="seconds before every run")
    ask.add_argument("--keep", type=Path, help="all times into this file")
    args = ask.parse_args()
    torch.set_grad_enabled(False)
    layers, true = range(*args.layers), text(args.text, range(*args.layers))
    chunks = [Some(int(rows), 0, int(live or rows)) for rows, _, live in (word.partition(":") for word in args.chunks)]
    devices = tuple(torch.device("cuda", d) for d in (args.cards * s.CARDS)[: s.CARDS])
    largest = max(c.rows for c in chunks)
    stage, _ = stage_of(args.pack, layers, devices, args.libs, args.bits, -(-(max(args.behind) + largest) // s.CHUNKS[0]) * s.CHUNKS[0], largest, SLOT + 1)
    stage.clear(SLOT)
    strangers(stage, SLOT)
    step = 0
    for some in chunks:  # every kernel once on every card before anything is recorded
        step += 1
        put(stage, true, some, SLOT, step, first=true.rows - some.live)
        step_by_step(launches(stage, some.rows))
        stage.faults.look()
    marked, plain = Chunks(stage, marks=True), Chunks(stage)
    print(f"{torch.cuda.get_device_name(devices[0])}, layers {layers[0]} to {layers[-1]}, dense weights in {args.bits} bits; milliseconds by the cards' clocks, medians of {args.times}, "
          f"{f'{args.rest} s of rest before each' if args.rest else 'one behind the other'}", flush=True)
    kept = []
    for some in chunks:
        for behind in args.behind:
            step += 1
            put(stage, true, Some(some.rows, behind, some.live), SLOT, step, first=true.rows - some.live)
            state, spent, whole = State(stage), [], []
            for i in range(args.times + WARM):
                for graphs in (marked, plain):
                    step += 1
                    each, all_ = run(stage, graphs, some.rows, state, step, args.rest)
                    if i >= WARM:
                        spent.append(each) if graphs is marked else whole.append(all_)
            names = [name for piece in marked.pieces[some.rows] for name in piece.clocks[devices[0]].names[1:]]
            by: dict[tuple[bool, str], list[float]] = defaultdict(list)
            for i, (layer, name) in enumerate(n.split(" ", 1) for n in names):
                if int(layer) != layers[0] or len(layers) == 1:
                    by[s.is_global(int(layer)), name].append(mean(median(each[card][i] for each in spent) for card in range(len(spent[0]))))
            print(f"{some.live} rows in a graph of {some.rows}, {behind} tokens before them: {len(layers)} layers in {median(whole) / 1000:.2f} ms ({min(whole) / 1000:.2f} to {max(whole) / 1000:.2f})")
            for far in sorted({f for f, _ in by}):
                line = [(name, mean(by[far, name]) / 1000) for name in NAMES]
                print(f"   a {'global' if far else 'local'} layer {sum(ms for _, ms in line):.3f}: " + ", ".join(f"{name} {ms:.3f}" for name, ms in line), flush=True)
            kept.append({"rows": some.rows, "live": some.live, "behind": behind, "rest": args.rest, "whole": whole, "names": names, "each": spent})
    if args.keep:
        args.keep.write_text(json.dumps(kept))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
