# SPDX-License-Identifier: Apache-2.0
"""A run of layers on a board, recorded as one graph a card, with real weights and real rows: how long every launch takes inside the whole, by the cards' own clocks.

    python -m models.inkling2.round.replay SCENE --cards 0 1 2 3 --rows 0 1 2 3 8 --libs FOLDER [ANOTHER] --gbs 1039

Every kernel is launched once on every card, step by step, before a graph runs: nothing is loaded while a card waits for another one. Each graph exists twice: with a
mark behind every launch, for the table, and with marks at the ends only, for the total. The first layer is left out of the table: there the cards still wait for
the last of the four to be started. A round of 0 rows shows what a launch costs that has nothing to do. Two folders of libraries take turns, run by run: that is how a
changed kernel is judged. SCENE: a file made by scene.py, or TEXT:ROW:FIRST:LAST where the golden files are.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, median

import torch

from models.inkling2 import shape as s
from models.inkling2.engine.against import distance
from models.inkling2.engine.bits import DenseBits
from models.inkling2.engine.kernels import Faults
from models.inkling2.engine.steps import NAMES, ROUND, Launches, steps
from models.inkling2.places import PACKS
from models.inkling2.round import board as b
from models.inkling2.round.check import ALL
from models.inkling2.round.graphs import Graphs, step_by_step
from models.inkling2.round.scene import ALONE, FREE, Scene, scene

WARM = 3  # runs that are not counted


@dataclass(frozen=True)
class Version:
    """The kernels of one folder of libraries."""

    libs: str
    how: Launches
    faults: Faults
    steps: Graphs
    whole: Graphs

    @property
    def names(self) -> list[str]:
        return [n for clock in self.steps.clocks.values() for n in clock.names[1:]]


@dataclass
class Times:
    """Microseconds: for each run between all marks, all devices' in a row, and of the whole, the slowest device's."""

    each: list[list[float]]
    whole: list[float]

    def launch(self, i: int) -> float:
        return median(x[i] for x in self.each)


def times(board: b.Board, versions: list[Version], base: list[torch.Tensor], count: int) -> list[Times]:
    """`count` runs of every version from the same state, in turns."""
    out = [Times([], []) for _ in versions]
    for i in range(count + WARM):
        for v, t in zip(versions, out):
            for graphs in (v.steps, v.whole):
                board.restore(base)
                graphs.start()
                graphs.wait()
                v.faults.look()
                spent = [clock.read() for clock in graphs.clocks.values()]
                if i >= WARM:
                    t.each.append([x for one in spent for x in one]) if graphs is v.steps else t.whole.append(max(one[0] for one in spent))
    return out


def floor(name: str, layer: int, picked: int, bits: DenseBits, gbs: float) -> float:
    """Microseconds to read what the launch cannot do without, at the board's bandwidth."""
    ring = 2 * s.KEY_HEADS_CARD * s.RING * s.HEAD * 2
    size = {"wide": s.Wide(layer).rows * s.HIDDEN * bits.at(layer, "wide") / 8, "attend": 0 if s.is_global(layer) else ring, "out": s.HIDDEN * s.Q * bits.at(layer, "out") / 8, "experts": s.EXPERTS * s.HIDDEN * 2 + picked * b.EXPERT}.get(name, 0)
    return size / gbs / 1000


def off(board: b.Board, true: Scene, live: int) -> str:
    """The worst row's distance from the maker's FP32 behind the last layer, of rows whose experts are his there, and his own BF16 run's."""
    if not live:
        return "nothing to compare"
    end, r = true.layers[-1], board.rounds[0]
    same = (r.table.pick[:live].long().sort(1).values.cpu() == end.truth["pick"][:live].long().sort(1).values).all(1)
    ours = distance(r.partial[:live].float().cpu(), end.truth["partial_out"][:live])[same]
    line = end.line["partial_out"][ALONE if len(true.layers) == 1 else FREE][:live].max()
    return f"{int(same.sum())} of {live} rows with his experts, off by {float(ours.max()) if len(ours) else float('nan'):.1e} (BF16 {float(line):.1e})"


def table(true: Scene, names: list[str], t: Times, live: int, bits: DenseBits, gbs: float) -> list[str]:
    """A line for each kind of layer: every launch's time, the mean of the four cards and the layers, and its floor."""
    alone = len(true.run) == 1
    by: dict[tuple[str, bool], list[float]] = defaultdict(list)
    for i, name in enumerate(names):
        layer, launch = name.split()
        if launch != "start" and (alone or int(layer) != true.run[0]):
            by[launch, s.is_global(int(layer))].append(t.launch(i))
    groups = {x.layer: len(set(x.truth["pick"][:live].flatten().tolist())) for x in true.layers}
    out = []
    for far in sorted({f for _, f in by}):
        of = [x for x in true.run if s.is_global(x) == far and (alone or x != true.run[0])]
        line = [(n, mean(by[n, far]), mean(floor(n, x, groups[x], bits, gbs) for x in of) if live else 0.0) for n in NAMES]
        out.append(f"   a {'global' if far else 'local'} layer {sum(t for _, t, _ in line):6.1f}, floor {sum(f for *_, f in line):5.1f}, {mean(groups[x] for x in of):4.1f} experts: "
                   + ", ".join(f"{n} {t:.1f}" + (f" ({f:.1f})" if f else "") for n, t, f in line))
    return out


def main() -> int:
    ask = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ask.add_argument("scene")
    ask.add_argument("--cards", type=int, nargs="+", default=[0])
    ask.add_argument("--rows", type=int, nargs="+", default=[0, 1, 2, 3, 8])
    ask.add_argument("--kernels", nargs="*", default=list(ALL))
    ask.add_argument("--libs", type=Path, nargs="+", required=True)
    ask.add_argument("--bits", type=DenseBits.of, default=DenseBits.all(11), help="of a dense weight: 11, or 8/9 in the wide and the out matrix, or 11,8/9 with 11 in the first layers")
    ask.add_argument("--pack", type=Path, default=PACKS)
    ask.add_argument("--times", type=int, default=40)
    ask.add_argument("--gbs", type=float, default=1039, help="the board's measured bandwidth")
    ask.add_argument("--whole", action="store_true", help="all 384 experts in the cards' memory, not only those that the rows choose")
    ask.add_argument("--keep", type=Path, help="all times into this file")
    args = ask.parse_args()
    torch.set_grad_enabled(False)
    made = args.scene.split(":")
    true = (Scene.load(Path(args.scene)) if len(made) == 1 else scene(made[0], *(int(x) for x in made[1:]))).cut(max(args.rows))
    devices = tuple(torch.device("cuda", d) for d in (args.cards * s.CARDS)[: s.CARDS])
    b.reach(devices)
    board, versions, kept = b.Board(args.pack, true.run, devices, -(-(true.pos + s.ROWS) // 4096) * 4096), [], {}
    print(f"{torch.cuda.get_device_name(devices[0])}, {true.text} from row {true.pos}, layers {true.run[0]} to {true.run[-1]}; kernels: {' '.join(args.kernels) or 'none'}, dense weights in {args.bits}; microseconds by the cards' clocks, medians of {args.times}", flush=True)
    for libs in args.libs:
        faults = Faults()
        how = b.kernels(board, set(args.kernels), libs, faults, None if args.whole else true.picked, args.bits) if args.kernels else ROUND
        board.put(true, 0, true.rows, fresh=True)
        step_by_step(steps(how, board.sites))
        faults.look()
        print(f"{libs.name} step by step: {off(board, true, true.rows)}", flush=True)
        versions.append(Version(libs.name, how, faults, Graphs(steps(how, board.sites), marks=True), Graphs(steps(how, board.sites))))
    for live in args.rows:
        board.put(true, 0, live, fresh=True)
        base = board.base()
        spent = times(board, versions, base, args.times)
        for v, t in zip(versions, spent):
            print(f"{live} rows, {v.libs}: {len(true.run)} layers in {median(t.whole):.0f}; {median(t.whole) / median(spent[0].whole) - 1:+.1%} against {versions[0].libs}; {off(board, true, live)}")
            print("\n".join(table(true, v.names, t, live, args.bits, args.gbs)), flush=True)
            kept[f"{v.libs} {live}"] = {"names": v.names, "each": t.each, "whole": t.whole}
    if args.keep:
        args.keep.write_text(json.dumps(kept))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
