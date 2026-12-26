# SPDX-License-Identifier: Apache-2.0
"""From measured launches (replay.py --keep) to the numbers the runner decides with (run/plan.py: `Table.near`, `Table.far_ms`), and to the pieces a chunk is cut into.

    python -m models.inkling2.chunk.times KEPT.json ...        no card

A board's time for a chunk is that of its local and global layers. What a global layer takes more behind a text goes by pairs of a row and a token before it: the slope between the shortest and the
longest text that was measured. A local layer has no such part; the difference that is measured there says how far two runs of the same work lie apart.
"""
from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, median

from models.inkling2 import shape as s

STAGES = (range(0, 17), range(17, 33), range(33, 48))


@dataclass(frozen=True)
class Measured:
    """Milliseconds of a layer, the mean of the cards and of the layers of its kind."""

    rows: int  # of the graph
    live: int
    behind: int
    rest: float
    local: float
    far: float

    @classmethod
    def of(cls, one: dict) -> Measured:
        """The first layer is left out: there the cards wait for the last of them to be started."""
        first = int(one["names"][0].split()[0])
        cards = range(len(one["each"][0]))
        by: dict[int, float] = {}
        for i, name in enumerate(one["names"]):
            layer = int(name.split()[0])
            by[layer] = by.get(layer, 0.0) + mean(median(each[c][i] for each in one["each"]) for c in cards) / 1000
        kinds = {far: [ms for layer, ms in by.items() if layer != first and s.is_global(layer) == far] for far in (False, True)}
        return cls(one["rows"], one["live"], one["behind"], one["rest"], mean(kinds[False]), mean(kinds[True]))


def board(m: Measured, layers: Sequence[int]) -> float:
    return sum(m.far if s.is_global(layer) else m.local for layer in layers)


def pairs(m: Measured) -> float:
    """Millions of a row and a token before it."""
    return m.live * (m.behind + m.live / 2) / 1e6


def main() -> None:
    ask = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ask.add_argument("kept", type=Path, nargs="+")
    args = ask.parse_args()
    all_ = [Measured.of(one) for file in args.kept for one in json.loads(file.read_text())]
    for rest in sorted({m.rest for m in all_}):
        here = [m for m in all_ if m.rest == rest]
        print(f"{rest} s of rest before each chunk" if rest else "one chunk behind the other")
        near, far = [], []
        for live in sorted({m.live for m in here}):
            of = sorted((m for m in here if m.live == live), key=lambda m: m.behind)
            a, b = of[0], of[-1]
            slope = (b.far - a.far) / (pairs(b) - pairs(a)) if len(of) > 1 else float("nan")
            shares = [board(a, layers) - slope * pairs(a) * sum(map(s.is_global, layers)) if len(of) > 1 else board(a, layers) for layers in STAGES]
            near.append((live, tuple(round(x, 3) for x in shares)))
            far.append(tuple(round(slope * sum(map(s.is_global, layers)), 4) for layers in STAGES))
            print(f"  {live:4d} rows of {a.rows:4d}: a local layer {a.local:.3f} ms ({', '.join(f'{m.local:.3f} behind {m.behind}' for m in of[1:])}), a global one {a.far:.3f} "
                  f"({', '.join(f'{m.far:.3f} behind {m.behind}' for m in of[1:])}); a million pairs {slope:.4f} ms; the boards {' '.join(f'{x:.2f}' for x in shares)} ms")
        print(f"  near = {near}\n  far_ms by rows = {far}")


if __name__ == "__main__":
    main()
