# SPDX-License-Identifier: Apache-2.0
"""What the golden files know of a whole text, every row of it: the state that enters a layer and what the layers behind leave (the maker's own code in FP32), with the error of
his BF16 run beside it. round/scene.py has the same, and more quantities, for windows of 16 rows."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
from safetensors import safe_open

from models.inkling2 import shape as s
from models.inkling2.engine import arith
from models.inkling2.places import GOLDEN


@dataclass(frozen=True)
class LayerTruth:
    """The lines are |BF16 - FP32| / |FP32| of a row, [2: this layer alone in BF16 from the FP32 state, the maker's whole run in BF16]."""

    layer: int
    out: torch.Tensor  # FP32 [rows][4608]: the partial sum behind the layer
    out_line: torch.Tensor  # [2][rows]
    pick: torch.Tensor  # [rows][8]: the chosen experts, by number
    gap: torch.Tensor  # [rows]: what the ninth score lacks
    others: torch.Tensor  # [2][rows]: how many of the eight are others in BF16
    kv: torch.Tensor  # FP32 [K, V][rows][8 key heads][128]
    some: torch.Tensor  # rows for which there is a
    kv_line: torch.Tensor  # [2][K, V][those rows]


@dataclass(frozen=True)
class Text:
    name: str
    tokens: torch.Tensor  # int32 [rows]
    partial: torch.Tensor  # FP32 [rows][4608]: as it enters the first of the layers
    blocks: torch.Tensor  # FP16 [completed before that layer begins][rows][4608]
    layers: tuple[LayerTruth, ...]

    @property
    def rows(self) -> int:
        return self.partial.shape[0]


def text(name: str, layers: range, golden: Path = GOLDEN) -> Text:
    def of(file: str, *names: str) -> list[torch.Tensor]:
        with safe_open(golden / name / f"{file}.safetensors", "pt") as f:
            return [f.get_tensor(n) for n in names]

    def enters(layer: int) -> torch.Tensor:
        return of(f"L{layer:02d}.all", "partial_in")[0] if layer < s.LAYERS else of("end", "partial_out")[0]

    def truth(layer: int) -> LayerTruth:
        pick, gap, k, v = of(f"L{layer:02d}.all", "pick", "gap", "k", "v")
        out_line, others, some, k_line, v_line = of(f"L{layer:02d}.noise", "all.partial_out", "all.pick", "rows", "k", "v")
        return LayerTruth(layer, enters(layer + 1), out_line, pick.long().sort(dim=1).values, gap, others, torch.stack([k, v]), some, torch.stack([k_line, v_line], dim=1))

    first = layers[0]
    blocks = [arith.normed(enters(s.BLOCK_LAYERS * j)).half() for j in range(s.blocks_done(first))]
    partial = enters(first)
    return Text(name, of("end", "tokens")[0].int(), partial, torch.stack(blocks) if blocks else partial.new_empty(0, *partial.shape).half(), tuple(truth(layer) for layer in layers))
