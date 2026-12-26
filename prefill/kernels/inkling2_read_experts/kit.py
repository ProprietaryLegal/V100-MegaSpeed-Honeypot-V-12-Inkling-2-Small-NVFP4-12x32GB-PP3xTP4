# SPDX-License-Identifier: Apache-2.0
"""Real rows for the test of a chunk's experts: what enters one layer's experts for every token of a public text (the reference's golden files), and one card's weights (the packer's)."""
from __future__ import annotations

import ctypes
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import load_file

import truth
from models.inkling2 import shape as s
from models.inkling2.build import built
from models.inkling2.places import GOLDEN
from models.inkling2.places import PACKS as PACK



@dataclass(frozen=True)
class Rows:
    """Every token of a text at one layer's experts. Row p is position p."""

    text: str
    layer: int
    exact: torch.Tensor  # FP32 [tokens][4608]: x_m
    pick: torch.Tensor  # int32 [tokens][8], the maker's
    weight: torch.Tensor  # FP32 [tokens][8]
    gap: torch.Tensor  # FP32 [tokens]: score + bias of the 8th expert minus that of the 9th
    router: torch.Tensor  # FP16 [384][4608]
    bias: torch.Tensor  # FP32 [384]

    @property
    def x(self) -> torch.Tensor:
        return self.exact.half()


def windows(text: str, layer: int) -> dict[int, Path]:
    """First row to file, for the rows of which the maker's values are kept."""
    return {int(f.name[5:10]): f for f in sorted((GOLDEN / text).glob(f"L{layer:02d}.w?????.safetensors"))}


def there(text: str, layer: int) -> bool:
    return (GOLDEN / text / f"L{layer:02d}.noise.safetensors").exists() and all((PACK / s.pack_name(layer, r, "experts")).exists() for r in range(s.CARDS))


def rows(text: str, layer: int, device: torch.device) -> Rows:
    dense = {k: t.to(device) for k, t in load_file(PACK / s.pack_name(layer, 0, "dense")).items() if k in ("mlp_query", "mlp_norm", "router", "router_bias")}
    x = truth.inputs(GOLDEN / text, layer, dense["mlp_query"].view(-1), dense["mlp_norm"].view(-1))
    for first, file in windows(text, layer).items():
        with safe_open(file, "pt") as f:
            his = f.get_tensor("x_m").to(device)
        apart = float((x[first : first + len(his)] - his).norm() / his.norm())
        if apart > 1e-5:
            raise ValueError(f"{file.name}: x_m made from the partial sums is {apart} away from the maker's")
    with safe_open(GOLDEN / text / f"L{layer:02d}.all.safetensors", "pt") as f:
        pick, weight, gap = (f.get_tensor(n).to(device) for n in ("pick", "pick_weight", "gap"))
    return Rows(text, layer, x, pick, weight, gap, dense["router"], dense["router_bias"])


def weights(layer: int, r: int, device: torch.device) -> truth.Weights:
    """The pack as it lies in the file."""
    whole = torch.from_numpy(np.memmap(PACK / s.pack_name(layer, r, "experts"), np.uint8, "c"))
    if len(whole) != s.ExpertPack().bytes:
        raise ValueError(f"layer {layer}, card {r}: {len(whole)} bytes")
    dense = load_file(PACK / s.pack_name(layer, r, "dense"))
    return truth.Weights(whole, dense["up_gs"].to(device), dense["down_gs"].to(device))


@cache
def _prepare() -> ctypes.CDLL:
    """Writing's own step that brings the packs into the order both kernels read."""
    lib = ctypes.CDLL(str(built("inkling2_experts")))
    lib.inkling2_experts_prepare.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int32, ctypes.c_void_p, ctypes.c_void_p]
    return lib


def prepared(w: truth.Weights, into: torch.Tensor, at_once: int = 32) -> torch.Tensor:
    """The layer in the order the kernels read, written into `into` (as many bytes as the pack), some experts at a time."""
    one = s.ExpertPack().bytes // s.EXPERTS
    for first in range(0, s.EXPERTS, at_once):
        blocks = [w.file[at + n // s.EXPERTS * first :][: n // s.EXPERTS * at_once].to(into.device) for at, n in s.ExpertPack().places().values()]
        if rc := _prepare().inkling2_experts_prepare(*(t.data_ptr() for t in blocks), at_once, into.data_ptr() + one * first, torch.cuda.current_stream().cuda_stream):
            raise RuntimeError(f"inkling2_experts_prepare: CUDA error {rc}")
        torch.cuda.synchronize()
    return into
