# SPDX-License-Identifier: Apache-2.0
"""When each part of a half is done, by the units' own clocks, inside a recorded run of layers (a library built with -DTRACE).

    TREE/decode/kernels/inkling2_stage/trace.py SCENE LIBS ROWS...        the last layer's two halves, one after the other

Every figure is counted from the moment the unit's own first clerk begins, because the units of some cards do not agree on the clock. Of a mark: the first, the middle and the last
of the 80 units (of each unit its last warp), in thousands of ticks, medians over the laps and the four cards that the program plays. Marks: see CLERKS and READERS.
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), os.environ["TREE"]] if "TREE" in os.environ else [str(HERE), str(HERE.parents[2])]
FIRST, PIECES = ("begins", "parts of the four cards there", "sums there", "x sent", "x here"), (*(f"piece {i} multiplied" for i in range(8)), *(f"piece {i} in hand" for i in range(8)))
CLERKS = {  # by whether the half attends
    False: (*FIRST, "scores here", "picked", "table", "next prepared", "first activations here", "ends"),
    True: (*FIRST, "attention begins", "queries ready", "values added", "first key head put together", "second one put together", "ends"),
}
READERS = {
    False: ("", "router handed in", "dense done", "table seen", "first tile handed in", "first piece of the second multiply", "", "ends", *PIECES),
    True: ("", "first strip handed in", "dense done", "second strip handed in", "waits for the first gated values", "has them", "has the second ones", "", *PIECES),
}
PRESSING = 61  # so many units have a second strip that the attention waits for
UNITS, WARPS, MARKS, LAPS, WARM = 80, 20, 32, 40, 3


def table(marks: torch.Tensor, attends: bool, begin: torch.Tensor | None = None) -> list[str]:
    """marks: [runs][units][warps][marks] ticks, 0 where a mark was not passed. begin: [runs][units], what they are counted from, if not from the first clerk's first mark."""
    begin = marks[:, :, 0, 0] if begin is None else begin
    out = []
    for who, names, warps in (("clerks", CLERKS[attends], slice(0, 4)), ("readers", READERS[attends], slice(4, 20))):
        for i, name in enumerate(names):
            there = marks[:, :, warps, i]
            late = (there - begin[:, :, None]).double()
            late[there == 0] = -torch.inf
            unit = late.amax(2)  # of a unit its last warp
            if not torch.isfinite(unit).any():
                continue
            parts = {"": unit}
            if attends and who == "clerks" and 5 <= i <= 7:  # the units with an even number have the first key head, the others the second one
                parts = {", first key head": unit[:, 0::2], ", second one": unit[:, 1::2]}
            elif attends and name == "second strip handed in":
                parts = {", pressing": unit[:, :PRESSING], ", of the gate": unit[:, PRESSING:]}
            for which, some in parts.items():
                line = []
                for run in some:
                    have = run[torch.isfinite(run)].sort().values
                    if len(have):
                        line.append(torch.stack([have[0], have[len(have) // 2], have[-1]]))
                first, middle, last = torch.stack(line).median(0).values.tolist()
                units = int(torch.isfinite(some[0]).sum())
                out.append(f"   {who:8s} {name + which:36s} {first / 1e3:7.1f} {middle / 1e3:7.1f} {last / 1e3:7.1f}   ({units} units)")
    return out


def main() -> int:
    scene_file, libs, rows = Path(sys.argv[1]), Path(sys.argv[2]), [int(x) for x in sys.argv[3:]]
    sys.argv = [sys.argv[0], "trace"]
    import half as halves
    from models.inkling2 import shape as s
    from models.inkling2.round import board as b
    from models.inkling2.round.check import ALL
    from models.inkling2.engine.steps import steps
    from models.inkling2.round.graphs import Graphs, step_by_step
    from models.inkling2.round.scene import Scene

    torch.set_grad_enabled(False)
    true = Scene.load(scene_file).cut(max(rows))
    devices = (torch.device("cuda", 0),) * s.CARDS
    b.reach(devices)
    board, faults = b.Board(Path(os.environ["PACKS"]), true.run, devices, -(-(true.pos + s.ROWS) // 4096) * 4096), halves.Words()
    b.kernels, halves.clib.filled = halves.kernels, halves.filled
    print(f"{torch.cuda.get_device_name(0)}, layers {true.run[0]} to {true.run[-1]}, thousands of ticks: first, middle, last unit", flush=True)
    for names, title in (("experts attention", "experts' half"), ("attention", "attention's half")):
        os.environ["HALVES"] = names
        how = halves.kernels(board, set(ALL), libs, faults, true.picked, 11)
        new = halves.LAST  # the Halves object that how belongs to
        board.put(true, 0, true.rows, fresh=True)
        step_by_step(steps(how, board.sites))
        faults.look()
        graphs, at = Graphs(steps(how, board.sites)), new.lib.bytes("inkling2_stage_marks")
        for live in rows:
            board.put(true, 0, live, fresh=True)
            base, kept = board.base(), []
            warm = time.monotonic() + 0.5  # a card that has rested begins at 1,290 MHz
            while time.monotonic() < warm:
                board.restore(base)
                graphs.start()
                graphs.wait()
            for lap in range(LAPS + WARM):
                board.restore(base)
                rooms = [new._room[r][at : at + UNITS * WARPS * MARKS * 8].view(torch.int64).view(UNITS, WARPS, MARKS) for r in range(s.CARDS)]
                for m in rooms:
                    m.zero_()
                graphs.start()
                graphs.wait()
                faults.look()
                if lap >= WARM:
                    kept += [m.cpu() for m in rooms]
            print(f"{title} of layer {true.run[-1]}, {live} rows")
            print("\n".join(table(torch.stack(kept), title.startswith("attention"))), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
