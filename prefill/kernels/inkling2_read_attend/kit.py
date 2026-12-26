# SPDX-License-Identifier: Apache-2.0
"""Real rows for the test of the attention half: what enters one layer's attention for every token of a public text, the layer's weights on one card, and what the
maker's code gave (the reference's golden files). Made on the machine that has those files; `save` and `load` carry it to a machine that has not."""
from __future__ import annotations

import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from models.inkling2 import shape as s
from models.inkling2.places import GOLDEN
from models.inkling2.places import PACKS as PACK

Tensors = dict[str, torch.Tensor]


@dataclass(frozen=True)
class Kit:
    layer: int
    r: int
    x: torch.Tensor  # FP16 [1 or 3][tokens][4608]
    dense: Tensors  # the pack's tensors
    k: torch.Tensor  # FP32 [2][tokens][128], the maker's
    v: torch.Tensor
    rows: torch.Tensor  # the rows of which the maker's results are kept
    gated: torch.Tensor  # FP32 [those rows][1536]
    part: torch.Tensor  # FP32 [those rows][4608]: before the four cards are added
    noise: Tensors  # relative error a row of his BF16 run against his FP32 run: "rows", and "k", "v", "att_gated", "att_out" for them

    def save(self, path: Path) -> None:
        flat = {n: getattr(self, n) for n in ("x", "k", "v", "rows", "gated", "part")} | {f"dense.{n}": t for n, t in self.dense.items()} | {f"noise.{n}": t for n, t in self.noise.items()}
        save_file({n: t.contiguous().cpu() for n, t in flat.items()}, path, {"at": json.dumps([self.layer, self.r])})


def load(path: Path, device: torch.device) -> Kit:
    with safe_open(path, "pt") as f:
        layer, r = json.loads(f.metadata()["at"])
    flat = load_file(path, str(device))
    group = lambda name: {n.split(".", 1)[1]: t for n, t in flat.items() if n.startswith(name + ".")}
    return Kit(layer, r, dense=group("dense"), noise=group("noise"), **{n: flat[n] for n in ("x", "k", "v", "rows", "gated", "part")})


def unit(x: torch.Tensor) -> torch.Tensor:
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + s.EPS)


def inputs(folder: Path, layer: int, dense: Tensors, device: torch.device) -> torch.Tensor:
    """x FP32 [1 or 3][tokens][4608] from the maker's partial sums before each layer: the mix of the completed blocks and the sum by the layer's queries, normed."""
    def partial(at: int) -> torch.Tensor:
        with safe_open(folder / f"L{at:02d}.all.safetensors", "pt") as f:
            return f.get_tensor("partial_in")

    weight, root = dense["attn_norm"].double(), math.sqrt(s.HIDDEN)
    lines = [partial(at) for at in ([] if layer == 0 else range(0, layer, s.BLOCK_LAYERS))] + [partial(layer)]
    out = []
    for some in zip(*(t.split(1024) for t in lines)):
        sources = torch.stack([unit(t.to(device).double()) for t in some])
        if layer == 0:
            out.append((sources[0] * weight[0]).float()[None])
            continue
        share = [torch.softmax(sources @ q / root, dim=0) for q in dense["attn_query"].double()]
        out.append(torch.stack([unit((a[..., None] * sources).sum(0)) * w for a, w in zip(share, weight)]).float())
    return torch.cat(out, dim=1)


def make(text: str, layer: int, r: int, device: torch.device) -> Kit:
    folder = GOLDEN / text
    dense = {k: t.to(device) for k, t in load_file(PACK / s.pack_name(layer, r, "dense")).items()}
    x = inputs(folder, layer, dense, device)
    heads, windows = slice(s.KEY_HEADS_CARD * r, s.KEY_HEADS_CARD * (r + 1)), sorted(folder.glob(f"L{layer:02d}.w?????.safetensors"))
    rows, gated, part = [], [], []
    for file in windows:
        w = {k: t.to(device) for k, t in load_file(file).items()}
        here = int(file.name.split(".")[1][1:]) + torch.arange(len(w["x_q"]), device=device)
        for mine, name in zip(x, ("x_q", "x_k", "x_v")):
            apart = float((mine[here] - w[name]).norm() / w[name].norm())
            if apart > 1e-5:
                raise ValueError(f"{file.name} {name}: the input made from the partial sums is {apart} away from the maker's")
        rows.append(here), gated.append(w["att_gated"][:, s.HEADS_CARD * r : s.HEADS_CARD * (r + 1)].flatten(1)), part.append(w["att_part"][:, r])
    with safe_open(folder / f"L{layer:02d}.all.safetensors", "pt") as f:
        k, v = (f.get_tensor(n)[:, heads].transpose(0, 1).contiguous().to(device) for n in ("k", "v"))
    noise = load_file(folder / f"L{layer:02d}.noise.safetensors", str(device))
    kept = {"rows": noise["rows"]} | {n: noise[n][0] for n in ("k", "v", "att_gated", "att_out")}
    return Kit(layer, r, x.half(), dense, k, v, torch.cat(rows), torch.cat(gated), torch.cat(part), kept)


if __name__ == "__main__":  # python kit.py TEXT LAYER CARD FILE
    make(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), torch.device("cuda")).save(Path(sys.argv[4]))
