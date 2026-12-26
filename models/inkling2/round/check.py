# SPDX-License-Identifier: Apache-2.0
"""Rounds of real rows through a run of layers on a board, every launch compared with the maker's FP32.

    python -m models.inkling2.round.check code --row 1644 --layers 3 4 --cuts 1,2,3,2,8 --libs FOLDER [--kernels wide attend out settle experts] [--dead 2]

`--cuts`: how the window's 16 rows, or its first ones, are cut into rounds; what a round leaves in the slots the next one finds there. The line to stay inside, for the median and the
worst row: the maker's own BF16 error, of this layer alone for the first one, of his whole BF16 run for those behind it. With dense weights of fewer than 11 bits this holds for all that is made of
the wide matrix's products, and these themselves are held against what the older dense kernel makes of the same weights (`Raw`).
"""
from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import torch

from models.inkling2 import shape as s
from models.inkling2.engine.against import Capture, Line, Other, distance, middle_and_worst
from models.inkling2.engine.bits import DenseBits
from models.inkling2.engine.kernels import Faults
from models.inkling2.engine.steps import ROUND, Launches, Step, steps
from models.inkling2.places import PACKS
from models.inkling2.round import board as b
from models.inkling2.round.graphs import step_by_step
from models.inkling2.round.scene import ALONE, FREE, WINDOW, Scene, scene

ALL = ("wide", "attend", "out", "settle", "experts")
FROM_EXPERTS = ("exp_part", "partial_out", "next", "block")  # what another expert than the true one changes
RAW = ("q_raw", "gate_raw", "r_raw", "k_raw", "v_raw", "sink")  # the wide matrix's products as they are, before any norm
SAME = 1.05  # two kernels' sums of the same products round differently: seen on a V100 at 8 bits 1.00 (11:09Z against 11:23Z)


@dataclass
class Probe:
    """Keeps what every launch leaves behind, by the golden files' names, and the inputs and blocks that a layer leaves for the next one."""

    scene: Scene
    kept: Capture = field(init=False)

    def __post_init__(self) -> None:
        self.kept = Capture(range(self.scene.pos, self.scene.pos + self.scene.rows), self.scene.run[0])

    def __call__(self, step: Step) -> None:
        if step.name == "start":
            return
        self.kept(step)
        if step.name == "settle_next":
            r = step.sites[0].round
            pos, live, n = int(r.pos), int(r.live), step.layer + 1
            self._keep(step.layer, "next", pos, r.x[: 3 if s.is_global(n) else 1, :live].transpose(0, 1))
            if n % s.BLOCK_LAYERS == 0 and n < s.LAYERS:
                self._keep(step.layer, "block", pos, r.blocks[s.blocks_done(n), :live])

    def _keep(self, layer: int, name: str, pos: int, value: torch.Tensor) -> None:
        store = self.kept.kept.setdefault((layer, name), {})
        for i, row in enumerate(value.float().cpu()):
            store[pos + i] = row


@dataclass(frozen=True)
class Raw:
    """Weights of 8 or 9 bits lie further from the maker's than his BF16 ones, and so do their raw products; what the attention makes of them does not, and that decides (main, 2026-12-26T11:25Z). So a
    kernel's raw products of a layer with fewer than 11 bits may lie as far off as those of the older dense kernel, with which the weights have been judged in the whole model (helper `light`)."""

    bits: DenseBits
    older: Mapping[tuple[int, str], Line] | None = None  # layer and quantity -> what the older kernel has made of the same rows; None: this is that kernel, and its numbers are shown

    def held(self, layer: int, y: Line) -> bool:
        return y.name in RAW and self.bits.at(layer, "wide") < 11

    def inside(self, layer: int, y: Line) -> bool:
        # what lies inside the maker's own line is right, whatever the older kernel does (main, 2026-12-26T12:40Z)
        return self.older is None or y.inside or all(a <= SAME * b for a, b in zip(y.ours, self.older[layer, y.name].ours))

    def text(self, layer: int, y: Line) -> str:
        if self.older is None:
            return "   not judged: the older dense kernel"
        his = self.older[layer, y.name].ours
        return f"   the older dense kernel {his[0]:.1e} {his[1]:.1e}{'' if self.inside(layer, y) else '   WORSE THAN IT'}"


def judge(probe: Probe, first: int) -> tuple[list[tuple[int, Line]], list[tuple[int, Other]]]:
    """Every quantity of every layer, in order; rows with other experts, which no longer count in what follows."""
    lines, others = [], []
    rows = probe.kept.rows
    strayed = torch.zeros(len(rows), dtype=torch.bool)
    for here in probe.scene.layers:
        if here.layer < first:
            continue
        which, true = (ALONE if here.layer == first else FREE), here.truth
        pick = probe.kept.value(here.layer, "pick", rows).long().sort(dim=1).values
        differs = (pick != true["pick"].long().sort(dim=1).values).any(dim=1)
        others += [(here.layer, Other(rows[i], float(true["gap"][i]), float(here.line["score"][which, i]))) for i in (differs & ~strayed).nonzero().flatten().tolist()]
        for name in here.truth:
            if (here.layer, name) not in probe.kept.kept or name == "pick":
                continue
            if name in FROM_EXPERTS:
                strayed |= differs
            ours = distance(probe.kept.value(here.layer, name, rows), true[name])[~strayed]
            nothing_left = (float("inf"),) * 2
            lines.append((here.layer, Line(name, middle_and_worst(ours) if len(ours) else nothing_left, middle_and_worst(here.line[name][which].double()))))
    return lines, others


def rounds(board: b.Board, how: Launches, true: Scene, cuts: Sequence[int], dead: int, faults: Faults) -> Probe:
    probe, at = Probe(true.cut(sum(cuts))), 0
    for i, live in enumerate([0] * dead + list(cuts)):
        board.put(true, at, live, fresh=i == 0)
        step_by_step(steps(how, board.sites), probe)
        faults.look()
        at += live
    return probe


def report(probe: Probe, first: int, raw: Raw = Raw(DenseBits.all(11))) -> int:
    """How many things are wrong. A row that no live round has brought through a layer is one of them, and then the others are not judged."""
    never = sorted({row for x in probe.scene.layers if x.layer >= first for row in probe.kept.rows if row not in probe.kept.kept.get((x.layer, "pick"), {})})
    if never:
        print(f"  NOTHING TO COMPARE in {len(never)} rows, {never[0]} to {never[-1]}: no live round has brought them through every layer")
        return len(never)
    lines, others = judge(probe, first)
    wrong = 0
    for layer, x in others:
        wrong += not x.allowed
        print(f"  layer {layer} row {x.row}: another expert; the ninth score lacks {x.gap:.1e}, the maker's BF16 scores are off by up to {x.maker_off:.1e}{'' if x.allowed else '   NOT A CLOSE CALL'}")
    for layer, y in lines:
        held = raw.held(layer, y)
        wrong += not (raw.inside(layer, y) if held else y.inside)
        print(f"  layer {layer} {y.name:12s} ours {y.ours[0]:.1e} {y.ours[1]:.1e}   BF16 {y.maker[0]:.1e} {y.maker[1]:.1e}{raw.text(layer, y) if held else '' if y.inside else '   OUTSIDE'}")
    return wrong


def main() -> int:
    ask = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ask.add_argument("text", help="chat, code, opinion, or a file made by scene.py")
    ask.add_argument("--row", type=int, default=0, help="the window's first row")
    ask.add_argument("--layers", type=int, nargs=2, default=[3, 4], help="first, and one past the last")
    ask.add_argument("--cuts", default="1,2,3,2,8")
    ask.add_argument("--dead", type=int, default=0, help="rounds without a live row in front")
    ask.add_argument("--kernels", nargs="*", default=list(ALL))
    ask.add_argument("--libs", type=Path, required=True)
    ask.add_argument("--bits", type=DenseBits.of, default=DenseBits.all(11), help="of a dense weight: 11, or 8/9 in the wide and the out matrix, or 11,8/9 with 11 in the first layers")
    ask.add_argument("--pack", type=Path, default=PACKS)
    ask.add_argument("--cards", type=int, nargs="+", default=[0], help="one device, or the four of a board")
    ask.add_argument("--gb", type=float, default=0, help="the most this program may take on the first device")
    args = ask.parse_args()
    torch.set_grad_enabled(False)
    if args.gb:
        torch.cuda.set_per_process_memory_fraction(args.gb * 2**30 / torch.cuda.get_device_properties(0).total_memory)
    true = Scene.load(Path(args.text)) if Path(args.text).is_file() else scene(args.text, args.row, *args.layers)
    cuts = [int(x) for x in args.cuts.split(",")]
    if sum(cuts) > WINDOW or max(cuts) > s.ROWS:
        raise SystemExit(f"rounds have {s.ROWS} rows at the most, a window has {WINDOW}")
    true = true.cut(sum(cuts))
    devices = tuple(torch.device("cuda", d) for d in (args.cards * s.CARDS)[: s.CARDS])
    b.reach(devices)
    board, faults = b.Board(args.pack, true.run, devices, -(-(true.pos + WINDOW) // 4096) * 4096), Faults()
    how = b.kernels(board, set(args.kernels), args.libs, faults, true.picked, args.bits) if args.kernels else ROUND
    print(f"{true.text} from row {true.pos}, layers {true.run[0]} to {true.run[-1]}, rounds of {args.cuts} rows{f', {args.dead} dead ones in front' if args.dead else ''}; kernels: {' '.join(args.kernels) or 'none'}, dense weights in {args.bits}; "
          f"{torch.cuda.memory_reserved(devices[0]) / 2**30:.2f} GB of torch's", flush=True)
    wrong = report(rounds(board, how, true, cuts, args.dead, faults), true.run[0], Raw(args.bits))
    print("inside the maker's line everywhere" if not wrong else f"{wrong} times OUTSIDE the line")
    return 1 if wrong else 0


if __name__ == "__main__":
    raise SystemExit(main())
