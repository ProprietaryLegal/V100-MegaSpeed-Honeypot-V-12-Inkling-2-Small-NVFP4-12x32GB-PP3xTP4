# SPDX-License-Identifier: Apache-2.0
"""Thousands of rows against the maker's FP32, by numbers.

In a long text some rows take another expert in a close call and go their own way from there on, in his BF16 run as in ours, and behind a few dozen layers no row of a
window is left that has had the true experts all the way. So a row alone says little there. What counts is how many such rows there are and how far all of them are from his
FP32: ours may be no more and no farther than those of his whole BF16 run, over the same rows of the same text.
"""
from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import torch
from safetensors import safe_open

from models.inkling2 import shape as s

MANY = 256  # rows of a text from which on it is judged so
FREE = 1  # in the noise files: 0 is one layer in BF16 from the true state, 1 the maker's whole run in BF16
SHARES = (0.5, 0.9, 0.99)  # of the rows: how far these are at most
WHOLE = {"att_part": "att_out", "exp_part": "exp_out"}  # he has no parts: his error of the whole
CHUNK = re.compile(r"chunk of \d+ rows, (\d+) tokens at (\d+) ")  # the name of a crossing (engine.named)


@dataclass(frozen=True)
class Numbers:
    """Something counted or measured over many rows: ours, and his BF16 run's."""

    what: str
    ours: tuple[float, ...]
    maker: tuple[float, ...]

    @property
    def inside(self) -> bool:
        return all(a <= b for a, b in zip(self.ours, self.maker, strict=True))

    def __str__(self) -> str:
        ours, maker = (" ".join(f"{x:.2e}" if isinstance(x, float) else str(x) for x in some) for some in (self.ours, self.maker))
        return f"{self.what}: ours {ours}   BF16 {maker}{'' if self.inside else '   OUTSIDE'}"


def some(path: Path, *names: str) -> list[torch.Tensor]:
    with safe_open(path, "pt") as f:
        return [f.get_tensor(name) for name in names]


def distance(b: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
    a, b = a.double().flatten(1), b.double().flatten(1)
    return torch.linalg.vector_norm(b - a, dim=1) / torch.linalg.vector_norm(a, dim=1).clamp_min(1e-30)


def shares(d: torch.Tensor) -> tuple[float, ...]:
    return tuple(torch.quantile(d.double(), torch.tensor(SHARES, dtype=torch.float64)).tolist())


def experts(picks: Mapping[int, Mapping[int, torch.Tensor]], golden: Path, rows: Sequence[int]) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """How many of the rows have other experts than FP32's, layer by layer: ours, his."""
    ours, maker, at = [], [], torch.tensor(rows)
    for layer in sorted(picks):
        (true,), (his,) = some(golden / f"L{layer:02d}.all.safetensors", "pick"), some(golden / f"L{layer:02d}.noise.safetensors", "all.pick")
        mine = torch.stack([picks[layer][row] for row in rows]).long().sort(dim=1).values
        ours.append(int((mine != true[at].long().sort(dim=1).values).any(dim=1).sum()))
        maker.append(int((his[FREE, at] > 0).sum()))
    return tuple(ours), tuple(maker)


def window(kept: Mapping[tuple[int, str], Mapping[int, torch.Tensor]], picks: Mapping[int, Mapping[int, torch.Tensor]], golden: Path, rows: range) -> list[Numbers]:
    """The rows of a golden window in all layers together, whatever experts they have had: how often they had others, and of every quantity the rows' median distance, as
    the geometric mean over the layers."""
    ours, maker = experts(picks, golden, rows)
    found = [Numbers(f"other experts in {len(rows)} rows and {len(ours)} layers", (sum(ours),), (sum(maker),))]
    logs: dict[str, list[tuple[float, float]]] = {}
    for layer in sorted({layer for layer, _ in kept}):
        names = [name for of, name in kept if of == layer and name != "pick"]
        path = golden / f"L{layer:02d}.noise.safetensors"
        at = torch.searchsorted(some(path, "rows")[0], torch.tensor(rows))
        for name, true, his in zip(names, some(golden / f"L{layer:02d}.w{rows.start:05d}.safetensors", *names), some(path, *(WHOLE.get(name, name) for name in names))):
            mine = distance(torch.stack([kept[layer, name][row] for row in rows]), true)
            logs.setdefault(name, []).append((math.log(max(float(mine.median()), 1e-30)), math.log(max(float(his[FREE, at].median()), 1e-30))))
    return found + [Numbers(f"{name}, middle of {len(by)} layers", *((math.exp(sum(x) / len(x)),) for x in zip(*by))) for name, by in logs.items()]


def handed(path: Path, layer: int, golden: Path) -> Numbers:
    """The running sum of every row that was read, where it came from the stage before into `layer` (a handoff.Ledger's file; the sum is the first thing on every road)."""
    parts, have = [], 0
    with safe_open(path, "pt") as f:
        for n, name in enumerate(json.loads(f.metadata()["names"])):
            if (chunk := CHUNK.match(name)) and int(chunk[2]) == have:  # a pass that reads the text once more begins at 0 again
                parts.append(torch.cat([f.get_tensor(f"{n}.{r}.0") for r in range(s.CARDS)])[: int(chunk[1])])
                have += int(chunk[1])
    (true,), (his,) = some(golden / f"L{layer:02d}.all.safetensors", "partial_in"), some(golden / f"L{layer - 1:02d}.noise.safetensors", "all.partial_out")
    return Numbers(f"the running sum of {have} rows into layer {layer} ({', '.join(f'{x:.0%}' for x in SHARES)} of them)", shares(distance(torch.cat(parts), true[:have])), shares(his[FREE, :have]))


def likeliest(rows: Sequence[tuple[int, Sequence[int], Sequence[float]]], golden: Path) -> list[Numbers]:
    """The likeliest next token after every row (its number, the best five, their logits): how many are others than FP32's, and how far the logits are off, the largest error
    among the tokens that stand in both best fives."""
    tokens, logits, his_tokens, his_logits = (t.tolist() for t in some(golden / "end.safetensors", "top5_token", "top5_logit", "free.top5_token", "free.top5_logit"))

    def against(best: Sequence[tuple[int, Sequence[int], Sequence[float]]]) -> tuple[int, torch.Tensor]:
        off = []
        for row, ids, values in best:
            true = dict(zip(tokens[row], logits[row]))
            off.append(max((abs(true[t] - x) for t, x in zip(ids, values) if t in true), default=math.inf))
        return sum(ids[0] != tokens[row][0] for row, ids, _ in best), torch.tensor(off, dtype=torch.float64)

    (ours, off), (maker, his_off) = against(rows), against([(row, his_tokens[row], his_logits[row]) for row, _, _ in rows])
    return [Numbers(f"likeliest tokens of {len(rows)} that are others than FP32's", (ours,), (maker,)),
            Numbers(f"the best five's logits are off ({', '.join(f'{x:.0%}' for x in SHARES)} of the rows)", shares(off), shares(his_off))]


def chances(rows: Sequence[tuple[int, float]], golden: Path) -> list[Numbers]:
    """The natural logarithm of the chance that the model gives the text's own next token, row by row: how far it is off, and in the mean of all rows."""
    true, his = (t[torch.tensor([row for row, _ in rows])].double() for t in some(golden / "end.safetensors", "log_chance_of_next", "free.log_chance_of_next"))
    ours = torch.tensor([x for _, x in rows], dtype=torch.float64)
    print(f"the text's own next token after {len(rows)} rows, mean logarithm of its chance: FP32 {float(true.mean()):.4f}, ours {float(ours.mean()):.4f}, BF16 {float(his.mean()):.4f}")
    off, his_off = (ours - true).abs(), (his - true).abs()
    return [Numbers(f"that logarithm is off (mean, {', '.join(f'{x:.0%}' for x in SHARES)} of the rows)", (float(off.mean()), *shares(off)), (float(his_off.mean()), *shares(his_off)))]


def told(numbers: Sequence[Numbers]) -> int:
    """Prints them; how many are outside."""
    for x in numbers:
        print(x, flush=True)
    return sum(not x.inside for x in numbers)
