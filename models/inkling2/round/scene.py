# SPDX-License-Identifier: Apache-2.0
"""Real rows for a run of layers: a golden window (16 rows; the reference, the maker's own code in FP32), the state it enters the first layer with, what stood in
each layer's slot before it, and what must come out of every launch, with the maker's own BF16 error beside it.

    python -m models.inkling2.round.scene OUT TEXT FIRST_ROW FIRST LAST      layers FIRST to LAST - 1 in one file, for a machine without the golden files
"""
from __future__ import annotations

import sys
from dataclasses import dataclass, replace
from pathlib import Path

import torch

from models.inkling2 import shape as s
from models.inkling2.places import GOLDEN

WINDOW = 16  # rows
ALONE, FREE = 0, 1  # in the noise files: this layer alone in BF16 from the FP32 state, and the maker's whole run in BF16
WHOLE = {"att_part": "att_out", "exp_part": "exp_out"}  # he has no parts: a part is held against the error of the whole
TRUTH = ("q_raw", "gate_raw", "r_raw", "sink", "k_raw", "v_raw", "att_gated", "k", "v", "att_part", "att_out", "partial_mid", "x_m", "exp_part", "exp_out", "partial_out")


@dataclass(frozen=True)
class LayerScene:
    layer: int
    held: torch.Tensor  # the positions before the window whose keys stand in the slot
    kv: torch.Tensor  # FP16 [K, V][8 key heads][held][128]
    kv_before: torch.Tensor  # FP16 [3 rows][K, V][8 key heads][128]: what the convolution of the first rows still sees
    sum_before: torch.Tensor  # FP16 [attention, experts][3 rows][4608]
    truth: dict[str, torch.Tensor]  # [16, ...] FP32, TRUTH and `pick`, `gap`, `next` [16, 1 or 3, 4608] (the inputs of the layer behind it), `block` if it ends one
    line: dict[str, torch.Tensor]  # [2: ALONE, FREE][16]: |BF16 - FP32| / |FP32| of each row by the same names, and `score`, the largest error of a row's scores


@dataclass(frozen=True)
class Scene:
    text: str
    pos: int  # of the window's first row
    layers: tuple[LayerScene, ...]
    partial: torch.Tensor  # FP32 [16][4608], as it enters the first layer
    blocks: torch.Tensor  # FP16 [completed][16][4608], the one that the first layer completes among them
    x: torch.Tensor  # FP16 [1 or 3][16][4608]: the inputs of the first layer's wide multiply

    def save(self, path: Path) -> None:
        torch.save({**vars(self), "layers": [vars(one) for one in self.layers]}, path)

    @classmethod
    def load(cls, path: Path) -> Scene:
        read = torch.load(path, weights_only=True)
        return cls(**{**read, "layers": tuple(LayerScene(**one) for one in read["layers"])})

    @property
    def run(self) -> range:
        return range(self.layers[0].layer, self.layers[-1].layer + 1)

    @property
    def rows(self) -> int:
        return self.partial.shape[0]

    @property
    def picked(self) -> dict[int, list[int]]:
        """For each layer the experts that its rows choose: all that a small card needs in its memory."""
        return {one.layer: sorted(set(one.truth["pick"].flatten().tolist())) for one in self.layers}

    def cut(self, rows: int) -> Scene:
        """The window's first rows."""
        layers = (replace(one, truth={n: t[:rows] for n, t in one.truth.items()}, line={n: t[:, :rows] for n, t in one.line.items()}) for one in self.layers)
        return replace(self, layers=tuple(layers), partial=self.partial[:rows], blocks=self.blocks[:, :rows], x=self.x[:, :rows])


def xs(layer: int) -> tuple[str, ...]:
    return ("x_q", "x_k", "x_v") if s.is_global(layer) else ("x_q",)


def scene(text: str, pos: int, first: int, last: int, golden: Path = GOLDEN) -> Scene:
    """Needs the golden files of the layers first .. last, the last one for what the layer before it leaves; of layer 48 that is the input of the head."""
    from safetensors import safe_open  # not on the machine with the V100s

    def window(layer: int, kind: str = "") -> dict[str, torch.Tensor]:
        if layer == s.LAYERS:
            with safe_open(golden / text / f"end.w{pos:05d}.safetensors", "pt") as f:
                return {"x_q": f.get_tensor("x_end")}
        wanted = {*TRUTH, *xs(layer), "partial_in", "n_mlp", "pick", "gap", "route_score", "before.att_out", "before.exp_out", "before.k_raw", "before.v_raw"}
        with safe_open(golden / text / f"L{layer:02d}.w{pos:05d}{kind}.safetensors", "pt") as f:
            return {n: f.get_tensor(n) for n in f.keys() if n in wanted}

    def noise(layer: int, names: tuple[str, ...]) -> dict[str, torch.Tensor]:
        if layer == s.LAYERS:
            with safe_open(golden / text / "end.safetensors", "pt") as f:
                true, *his = (f.get_slice(f"{run}x_end")[pos : pos + WINDOW].double() for run in ("", "local.", "free."))
            return {"x_q": torch.stack([(x - true).norm(dim=1) / true.norm(dim=1) for x in his])}
        with safe_open(golden / text / f"L{layer:02d}.noise.safetensors", "pt") as f:
            at = torch.searchsorted(f.get_tensor("rows"), torch.arange(pos, pos + WINDOW))
            return {n: f.get_tensor(WHOLE.get(n, n))[:, at] for n in names}

    layers, begin = [], window(first)
    now = begin
    for layer in range(first, last):
        after = window(layer + 1)
        with safe_open(golden / text / f"L{layer:02d}.all.safetensors", "pt") as f:
            held = torch.arange(0 if s.is_global(layer) else max(0, pos - s.RING), pos)
            kv = torch.stack([f.get_slice(n)[pos - len(held) : pos].transpose(0, 1).half() for n in "kv"])
        truth = {n: now[n] for n in (*TRUTH, "pick", "gap")} | {"next": torch.stack([after[n] for n in xs(layer + 1)], 1)}
        line = noise(layer, TRUTH) | {"next": torch.stack(list(noise(layer + 1, xs(layer + 1)).values())).amax(0)}
        if (layer + 1) % s.BLOCK_LAYERS == 0 and layer + 1 < s.LAYERS:
            truth["block"], line["block"] = after["n_mlp"][:, s.blocks_done(layer + 1)], line["partial_out"]
        line["score"] = (window(layer, ".bf16")["route_score"] - now["route_score"]).abs().amax(-1)
        layers.append(LayerScene(layer, held, kv, torch.stack([now["before.k_raw"], now["before.v_raw"]], 1).half(), torch.stack([now["before.att_out"], now["before.exp_out"]]).half(),
                                 {n: t.contiguous() for n, t in truth.items()}, line))
        now = after
    blocks = begin["n_mlp"][:, :-1].transpose(0, 1).half().contiguous()
    if blocks.shape[0] != s.blocks_done(first + 1):
        raise ValueError(f"layer {first}: {blocks.shape[0]} completed blocks")
    return Scene(text, pos, tuple(layers), begin["partial_in"], blocks, torch.stack([begin[n] for n in xs(first)]).half())


if __name__ == "__main__":
    scene(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])).save(Path(sys.argv[1]))
