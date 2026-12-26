# SPDX-License-Identifier: Apache-2.0
"""The drafter's own weights in 4 bits, as layers.cu reads them: how a number is kept and how the numbers lie. Made on the card, out of its pack, when the server starts.

A weight is (c - 7.5) f s: c a code of 4 bits, f a factor for 32 neighbours of a row, one byte, (1 + m / 32) 2^(e - 7) with e above m, s the row's own scale in FP32. The factor is the one of
sixteen tried that leaves the smallest square error of the 32.
Before that a channel's weights are divided by their size over the rows, and its input is multiplied by it: that costs nothing, it goes into the norm before the product (wide, context, gate_up).

What the drafter loses with it: README.md, "Four bits".
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch import Tensor

from models.inkling2 import shape as s

LAYERS, SHARES, WARPS, LANES, UNITS, SPAN, STRIP, NEAR = 5, 72, 24, 32, 12, 64, 16, 32
WIDE = 64  # shares of the product `wide`; the eight others have `context`
HALF = 8  # codes on each side of zero
PRODUCTS = {"wide": (WIDE, 2), "context": (SHARES - WIDE, 4), "out": (SHARES, 4), "gate_up": (SHARES, 8), "down": (SHARES, 4)}  # shares, strips of a share
NORMS = {"wide": "attn_norm", "context": "context_norm", "gate_up": "mlp_norm"}  # which norm stands before a product and takes the channels' sizes
FACTORS = torch.tensor([(1 + m / 32) * 2.0 ** (e - 7) for e in range(8) for m in range(32)])


@dataclass(frozen=True)
class Few:
    """A matrix [rows][k]."""

    code: Tensor  # uint8 [rows][k], 0 to 15
    factor: Tensor  # uint8 [rows][k / 32], the number of a FACTORS
    scale: Tensor  # FP32 [rows]

    def plain(self) -> Tensor:
        f = FACTORS.to(self.code.device)[self.factor.long()] * self.scale[:, None]
        return ((self.code.float().view(len(self.code), -1, NEAR) - (HALF - 0.5)) * f[..., None]).view(self.code.shape)


def rounded(w: Tensor, step: Tensor) -> Tensor:
    """The nearest of the sixteen numbers, as codes."""
    return (w / step).floor().clamp(-HALF, HALF - 1) + HALF


def few(w: Tensor) -> Few:
    code, factor, scale, factors = [], [], [], FACTORS.to(w.device)
    for some in w.split(2048):
        g = some.float().view(len(some), -1, NEAR)
        most = g.abs().amax(2, keepdim=True).clamp_min(1e-12)
        best, least = most / HALF, torch.full_like(most, torch.inf)
        for clip in torch.linspace(0.25, 1.0, 16).tolist():
            step = most * clip / HALF
            e = ((rounded(g, step) - (HALF - 0.5)) * step - g).square().sum(2, keepdim=True)
            better = e < least
            best, least = torch.where(better, step, best), torch.where(better, e, least)
        row = best.amax(1, keepdim=True) / factors[-1]
        near = torch.searchsorted((factors[1:] + factors[:-1]) / 2, (best / row).contiguous())
        code.append(rounded(g, factors[near] * row).to(torch.uint8).view(some.shape)), factor.append(near[..., 0].to(torch.uint8)), scale.append(row[:, 0, 0])
    return Few(torch.cat(code), torch.cat(factor), torch.cat(scale))


def rows_of(name: str) -> Tensor:
    """[shares][rows of a share]: which rows of the matrix a share has, strip by strip."""
    shares, strips = PRODUCTS[name]
    if name == "gate_up":  # 64 hidden units: their rows of gate, then the same of up
        gate = torch.arange(s.HIDDEN).view(shares, -1)
        return torch.cat([gate, gate + s.HIDDEN], 1)
    return torch.arange(shares * strips * STRIP).view(shares, -1)


def laid(name: str, m: Few) -> dict[str, Tensor]:
    """In the order in which layers.cu reads: code int32 [shares][turns][24 warps][32 lanes][4], factor int32 [shares][turns / 4][24][32], scale FP32 [shares][rows]."""
    shares, strips = PRODUCTS[name]
    crew, device, k = WARPS // strips, m.code.device, m.code.shape[1]
    each, turns = UNITS // crew, k // SPAN // crew
    lane, turn, member = torch.arange(LANES, device=device), torch.arange(turns, device=device), torch.arange(crew, device=device)
    row_of, half = ((lane >> 2) & 1) * 8 + (lane & 3) + (lane >> 4) * 4, (lane >> 3) & 1
    unit = (turn[:, None] // each) * UNITS + member + (turn[:, None] % each) * crew  # [turns][crew]
    rows = rows_of(name).to(device)

    def in_order(x: Tensor, last: int) -> Tensor:
        """x [rows][units * 2 * last] to [shares][turns][warps][lanes][last]."""
        got = x[rows].view(shares, strips, STRIP, k // SPAN, 2, last)[:, :, row_of, :, half]  # the two lists of lanes come first: [lanes][shares][strips][units][last]
        return got[:, :, :, unit].permute(1, 3, 2, 4, 0, 5).reshape(shares, turns, WARPS, LANES, last)

    c = in_order(m.code, NEAR).view(shares, turns, WARPS, LANES, 4, 4, 2)  # four words, four pairs of neighbours each: the low half of a word has the first of every pair
    c = c.transpose(5, 6).reshape(shares, turns, WARPS, LANES, 4, 4, 2)  # now bytes, the lower four bits first
    f = in_order(m.factor, 1)[..., 0]
    f = torch.cat([f, f.new_zeros(shares, -turns % 4, WARPS, LANES)], 1).view(shares, -1, 4, WARPS, LANES)
    return {"code": (c[..., 0] | c[..., 1] << 4).view(torch.int32)[..., 0], "factor": f.movedim(2, -1).contiguous().view(torch.int32)[..., 0], "scale": m.scale[rows].contiguous()}


def sizes(w: Tensor) -> Tensor:
    """Of every channel's weights, the middle one 1."""
    size = w.float().square().mean(0).sqrt()
    return (size / size.square().mean().sqrt()).clamp_min(1e-3)


def layer(get: Callable[[str], Tensor], i: int) -> tuple[dict[str, Few], dict[str, Tensor]]:
    """Layer i of a card in few bits by the names of PRODUCTS, and by those of NORMS the norms with the channels' sizes in them. `get`: a tensor of the card's pack, on the card."""
    products, norms = {}, {}
    for name in PRODUCTS:
        w = get(f"D{i}.{name}").float()
        if name in NORMS:
            size = sizes(w)
            w, norms[NORMS[name]] = w / size, get(f"D{i}.{NORMS[name]}").float() * size
        products[name] = few(w)
    return products, norms
