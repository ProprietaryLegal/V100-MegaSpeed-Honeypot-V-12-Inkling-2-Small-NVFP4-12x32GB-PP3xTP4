# SPDX-License-Identifier: Apache-2.0
"""Is a value of ours as near to the truth as the maker's own BF16 run is? The line every kernel has to stay inside (DESIGN.md section 6).

    from models.inkling2.reference.compare import Window, held
    w = Window(golden, "opinion", layer=7, first=1016)
    print(held("att_out", mine, w))          # mine: [16, 4608], from the inputs in w.true

A whole row's error hides a single wrong number (one scale byte moves one channel by less than BF16 moves them all), so a verdict also names the channel that
stands out most: its error by the measure of BF16's error in the same channel, against the middle channel's. Rounding alone stays under about 3; a wrong
weight in a kernel that is ten times closer than BF16 stands out ten times and more.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import torch
from safetensors.torch import load_file

INNER = ("gu", "h")  # an expert's own values: they compare only where the same experts were chosen in the same order


def off(b: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
    """|b - a| / |a|, a number a row (the first dimension)."""
    a, b = a.float().flatten(1), b.float().flatten(1)
    return torch.linalg.vector_norm(b - a, dim=1) / torch.linalg.vector_norm(a, dim=1).clamp_min(1e-30)


def other_picks(b: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
    """How many of a row's eight experts in `b` are not among those of `a`."""
    return (b[:, :, None] != a[:, None, :]).all(dim=2).sum(dim=1).int()


@dataclass
class Window:
    """Sixteen rows of one layer: the truth, and the maker's BF16 run of this layer alone."""

    golden: Path
    text: str
    layer: int
    first: int
    true: dict[str, torch.Tensor] = field(init=False)
    bf16: dict[str, torch.Tensor] = field(init=False)

    def __post_init__(self) -> None:
        name = self.golden / self.text / f"L{self.layer:02d}.w{self.first:05d}"
        self.true = load_file(f"{name}.safetensors")
        self.bf16 = {k: v[0] for k, v in load_file(f"{name}.bf16.safetensors").items()}


@dataclass(frozen=True)
class Verdict:
    name: str
    mine: tuple[float, float]  # error of the middle row and of the worst row
    line: tuple[float, float]  # the same of the maker's BF16 run
    rows: int
    channel: int  # the one that stands out most, counted through everything after the row
    stands_out: float  # how many times the middle channel

    @property
    def inside(self) -> bool:
        return self.mine[0] <= self.line[0] and self.mine[1] <= self.line[1]

    def __str__(self) -> str:
        return (
            f"{self.name}: {'inside' if self.inside else 'OUTSIDE'}, middle row {self.mine[0]:.2e} (line {self.line[0]:.2e}), "
            f"worst row {self.mine[1]:.2e} (line {self.line[1]:.2e}), {self.rows} rows, channel {self.channel} stands out {self.stands_out:.1f} times"
        )


def odd_channel(mine: torch.Tensor, true: torch.Tensor, bf16: torch.Tensor) -> tuple[int, float]:
    def error(x: torch.Tensor) -> torch.Tensor:
        return (x.float() - true.float()).flatten(1).square().mean(dim=0).sqrt()

    usual = error(bf16)
    ratio = error(mine) / usual.clamp_min(max(0.01 * float(usual.median()), 1e-30))  # a channel BF16 happens to hit exactly is no measure
    at = int(ratio.argmax())
    return at, float(ratio[at] / ratio.median().clamp_min(1e-30))


def held(name: str, mine: torch.Tensor, w: Window) -> Verdict:
    """`mine` against the window's rows. `att_part` and `exp_part` have no BF16 counterpart: they are held to the line of the sum."""
    true = w.true[name]
    if mine.shape != true.shape:
        raise ValueError(f"{name}: {tuple(mine.shape)}, the golden rows are {tuple(true.shape)}")
    if not torch.isfinite(mine).all():
        raise ValueError(f"{name}: not every value is a finite number")
    whole = name.replace("_part", "_out")
    rows = torch.ones(len(true), dtype=torch.bool) if name not in INNER else (w.true["pick"] == w.bf16["pick"]).all(dim=1)
    if not rows.any():
        raise ValueError(f"{name}: the BF16 run chose other experts in every row, so there is no line to compare with")
    mine = mine.cpu()
    here, line = off(mine, true)[rows], off(w.bf16[whole], w.true[whole])[rows]
    # A card's part has no BF16 run of its own; the sum's error in the channel serves for each of the four.
    noise = true + (w.bf16[whole].float() - w.true[whole])[:, None] if whole != name else w.bf16[name]
    return Verdict(name, (float(here.median()), float(here.max())), (float(line.median()), float(line.max())), int(rows.sum()), *odd_channel(mine[rows], true[rows], noise[rows]))
