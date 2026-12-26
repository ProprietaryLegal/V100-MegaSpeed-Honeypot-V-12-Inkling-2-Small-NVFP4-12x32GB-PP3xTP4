# SPDX-License-Identifier: Apache-2.0
"""How long the head takes on one V100: the whole one (inkling2_dense, 11 bits) and the one in two steps, in turns, on real final rows.

    python -m drafting.kernels.inkling2_rank.clock SMALL       SMALL: the folder with rank.r0 .. r3 (small.py). Card 0's quarter unless CARD says another.

Each figure is the median over rounds of 16 launches one behind the other, with the lowest and the highest; the old head stands before and behind every new form."""
from __future__ import annotations

import os
import statistics
import sys
from pathlib import Path

import torch
from safetensors import safe_open

from decode.kernels.inkling2_dense import dense
from drafting.kernels.inkling2_draft.draft import Ways
from drafting.kernels.inkling2_rank import rank as k
from drafting.kernels.inkling2_rank.small import final_rows
from models.inkling2 import shape as s
from models.inkling2.build import built
from models.inkling2.places import PACKS

CARD, LAPS, EACH = torch.device("cuda:0"), 24, 16


def main() -> None:
    r = int(os.environ.get("CARD_OF_FOUR", "0"))
    board = k.Board(k.Library(built("inkling2_rank")), Path(sys.argv[1]), PACKS, CARD, (r,))
    so = dense.Library(built("inkling2_dense"))
    with safe_open(PACKS / f"head.r{r}", "pt") as f:
        whole = dense.Matrix.of(so, f.get_tensor("head").to(CARD), (s.HEAD_ROWS, 0, 0), 11)
    y = torch.zeros(s.ROWS, s.HEAD_OUT, device=CARD)
    rows = final_rows(["code", "opinion"]).half()
    pick = torch.randperm(len(rows), generator=torch.Generator().manual_seed(2))
    queue = board.queue

    def old() -> None:
        a = dense.Dense(shape=whole.shape, to=dense.FP32, matrix=whole.data.data_ptr(), round=board.round.data_ptr(), y=y.data_ptr(), ld=s.HEAD_OUT, card=r)
        a.x[0] = board.x.data_ptr()
        so.call("inkling2_dense", a, queue)

    def lap(launch) -> float:
        begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        queue.record_event(begin)
        for _ in range(EACH):
            launch()
        queue.record_event(end)
        end.synchronize()
        return begin.elapsed_time(end) * 1000 / EACH

    forms = {"whole head, 8 rows": (8, old)}
    for live in (1, 2, 3, 4, 8):
        forms[f"two steps, verdict, {live} rows"] = (live, lambda: board.launch(r, k.VERDICT))
    for margin in (6.0, 10.0):
        forms[f"two steps, verdict, 3 rows, margin {margin:.0f}"] = (3, lambda margin=margin: board.launch(r, k.VERDICT, margin))
    forms["two steps, the drafter's seven rows"] = (8, lambda: board.launch(r, k.GUESSES))
    forms["two steps, every token exact"] = (8, lambda: board.launch(r, k.ALL))
    forms["a dead round"] = (0, lambda: board.launch(r, k.VERDICT))
    took: dict[str, list[float]] = {name: [] for name in forms}
    before: dict[str, list[float]] = {name: [] for name in forms}
    for n in range(LAPS):
        x = rows[pick[n * 8 : n * 8 + 8]]
        for name, (live, launch) in forms.items() if n % 2 else list(forms.items())[::-1]:
            board.set(x, Ways(temperature=1.0, top_p=1.0, seed=n), 1000 + n, 8)
            before[name].append(lap(old))
            board.set(x, Ways(temperature=1.0, top_p=1.0, seed=n), 1000 + n, live)
            launch(), queue.synchronize()
            took[name].append(lap(launch))
    print(torch.cuda.get_device_name(CARD), f"card {r} of the four; us a launch, median (lowest to highest) of {LAPS} laps of {EACH}")
    for name in forms:
        t, b = took[name], before[name]
        print(f"{name}: {statistics.median(t):.1f} ({min(t):.1f} to {max(t):.1f})    the whole head beside it: {statistics.median(b):.1f} ({min(b):.1f} to {max(b):.1f})")


if __name__ == "__main__":
    main()
