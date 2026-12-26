# SPDX-License-Identifier: Apache-2.0
"""The truth for one layer's experts, cut from the golden files of the reference (the maker's code in FP32) into one small file a layer.

    python cases.py GOLDEN OUT LAYER [LAYER ...]
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file

WANT = ("x_m", "route_score", "pick", "pick_weight", "gap", "exp_part", "exp_out")


def cut(golden: Path, layer: int) -> dict[str, torch.Tensor | int | list[str]]:
    """The rows of all windows, one behind the other, 16 a window. From the maker's BF16 run of this one layer: noise = |BF16 - FP32| / |FP32| of a row's output,
    score_noise = the largest error of a row's scores (sigmoid + bias), bf16_pick."""
    rows: dict[str, list[torch.Tensor]] = {n: [] for n in (*WANT, "noise", "score_noise", "bf16_pick")}
    windows = []
    for path in sorted(golden.glob(f"*/L{layer:02d}.w?????.safetensors")):
        with safe_open(path, "pt") as f:
            for n in WANT:
                rows[n].append(f.get_tensor(n))
        rough = load_file(path.with_name(path.name.replace(".safetensors", ".bf16.safetensors")))
        true = rows["exp_out"][-1].double()
        rows["noise"].append(((rough["exp_out"][0].double() - true).norm(dim=-1) / true.norm(dim=-1)).float())
        rows["score_noise"].append((rough["route_score"][0].float() - rows["route_score"][-1]).abs().amax(-1))
        rows["bf16_pick"].append(rough["pick"][0])
        windows.append(f"{path.parent.name} {int(path.name[5:10])}")
    if not windows:
        raise FileNotFoundError(f"no golden rows of layer {layer} in {golden}")
    return {"layer": layer, "windows": windows, **{n: torch.cat(v) for n, v in rows.items()}}


def make(golden: Path, path: Path) -> dict[str, torch.Tensor | int | list[str]]:
    """The case of the layer that `path` (L{layer}.pt) names."""
    case, half = cut(golden, int(path.stem[1:])), path.with_suffix(".part")
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(case, half)
    half.replace(path)
    return case


def main() -> None:
    golden, out = Path(sys.argv[1]), Path(sys.argv[2])
    for layer in map(int, sys.argv[3:]):
        case = make(golden, out / f"L{layer:02d}.pt")
        print(layer, case["windows"], f"BF16 noise {case['noise'].min():.1e} to {case['noise'].max():.1e}, picks that BF16 changes: {int((case['bf16_pick'].sort(-1).values != case['pick'].sort(-1).values).any(-1).sum())}")


if __name__ == "__main__":
    main()
