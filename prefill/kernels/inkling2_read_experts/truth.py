# SPDX-License-Identifier: Apache-2.0
"""What the kernels should give, in plain FP32 from the design page: the rows that enter one layer's experts, their routes, and one card's part of the output."""
from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import torch
from safetensors import safe_open

from models.inkling2 import shape as s

EPS_SUM = 1e-20
CODE = (0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6)
INPUT_OF_NIBBLE = (0, 2, 4, 6, 1, 3, 5, 7, 8, 10, 12, 14, 9, 11, 13, 15)
ROW_OF_LANE = [((lane >> 2) & 3) * 8 + (lane & 3) + 4 * (lane >> 4) for lane in range(32)]


def unit(x: torch.Tensor) -> torch.Tensor:
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + s.EPS)


def inputs(folder: Path, layer: int, query: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """x_m FP32 [tokens][4608]: the mix of the completed blocks and the partial sum after the attention half by this layer's query, normed."""
    def read(at: int, name: str) -> torch.Tensor:
        with safe_open(folder / f"L{at:02d}.all.safetensors", "pt") as f:
            return f.get_tensor(name).to(query.device)

    parts = [(at, "partial_in") for at in range(0, layer + 1, s.BLOCK_LAYERS)] + [(layer, "partial_mid")]
    sources = torch.stack([unit(read(*p)) for p in parts])
    a = torch.softmax(sources @ query / math.sqrt(s.HIDDEN), dim=0)
    return unit((a[..., None] * sources).sum(0)) * weight


@dataclass(frozen=True)
class Weights:
    """One layer's experts on one card as the packer wrote them."""

    file: torch.Tensor  # uint8, the whole .experts file, in host memory
    up_gs: torch.Tensor  # FP32 [384]
    down_gs: torch.Tensor

    def matrix(self, expert: int, down: bool) -> torch.Tensor:
        """FP32 [outputs][inputs] of w2 or w13, from codes and scales alone."""
        places, names, device = s.ExpertPack().places(), ("code2", "scale2") if down else ("code13", "scale13"), self.up_gs.device
        code, scale = (self.file[at + n // s.EXPERTS * expert :][: n // s.EXPERTS].to(device) for at, n in (places[name] for name in names))
        tiles, groups = getattr(s.ExpertPack(), names[0])[1:3]
        nibbles = torch.stack([code & 15, code >> 4], -1).view(tiles, groups, 32, 16).long()
        b = scale.view(tiles, groups, 32, 1).int()
        exponent, fraction = b >> 3, (b & 7) / 8.0
        size = torch.where(exponent > 0, torch.ldexp(1.0 + fraction, exponent - 7), torch.ldexp(fraction, torch.full_like(exponent, -6)))
        value = torch.tensor(CODE, device=device)[nibbles] * size
        out = torch.empty(tiles, 32, groups, 16, device=device)
        lanes, order = torch.tensor(ROW_OF_LANE, device=device), torch.tensor(INPUT_OF_NIBBLE, device=device)
        out[:, lanes[:, None], :, order[None, :]] = value.permute(2, 3, 0, 1)
        return out.view(tiles * 32, groups * 16) * (self.down_gs if down else self.up_gs)[expert]


def inner(gu: torch.Tensor) -> torch.Tensor:
    g, u = gu[..., 0::2], gu[..., 1::2]
    return s.GATE_CAP * torch.tanh(g / s.GATE_CAP) * torch.sigmoid(g) * s.UP_CAP * torch.tanh(u / s.UP_CAP)


def part(w: Weights, x: torch.Tensor, pick: torch.Tensor, weight: torch.Tensor, half: Callable[[torch.Tensor], torch.Tensor] = lambda t: t) -> torch.Tensor:
    """FP32 [rows][4608]: this card's inner values through w2, weighted and added over a row's eight. `half` rounds the values that lie between, if a rounding is to be imitated."""
    out = torch.zeros(x.shape[0], s.HIDDEN, device=x.device)
    for e in pick.unique().tolist():
        row, place = (pick == e).nonzero(as_tuple=True)
        h = half(inner(x[row].float() @ w.matrix(e, False).T))
        out[row] += half(h.float() @ w.matrix(e, True).T * weight[row, place, None]).float()
    return out


def route(x: torch.Tensor, router: torch.Tensor, bias: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The eight picks (best first, ties to the lower expert), their weights, and score + bias of every expert."""
    chance = torch.sigmoid(x.float() @ router.float().T)
    score = chance + bias
    pick = torch.sort(score, dim=-1, descending=True, stable=True).indices[:, : s.PICKS]
    w = chance.gather(1, pick)
    return pick.int(), w / (w.sum(-1, keepdim=True) + EPS_SUM) * s.ROUTE_SCALE, score
