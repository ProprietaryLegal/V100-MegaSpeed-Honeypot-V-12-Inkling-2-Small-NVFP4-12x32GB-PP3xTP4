# SPDX-License-Identifier: Apache-2.0
"""What the attention half of a chunk has to give, in FP64, from DESIGN.md section 2 alone: no kernel of ours takes part. The test holds it against the
maker's own code (the reference's golden files) before it judges a kernel with it.

y is the wide multiply's output [rows][3872], places in shape.WIDE_AT; x is what goes into it."""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from models.inkling2 import shape as s

Tensors = dict[str, torch.Tensor]
SIZES = {"q": s.Q, "gate": s.Q, "r": s.R, "sink": s.HEADS_CARD, "k": s.KV, "k_dyn": s.KEY_HEADS_CARD * s.TAPS, "v": s.KV, "v_dyn": s.KEY_HEADS_CARD * s.TAPS}


def part(y: torch.Tensor, name: str) -> torch.Tensor:
    return y[..., s.WIDE_AT[name] : s.WIDE_AT[name] + SIZES[name]].double()


def wide(x: torch.Tensor, dense: Tensors, layer: int) -> torch.Tensor:
    """FP64 [rows][3872] of x [1 or 3][rows][4608]."""
    w = s.Wide(layer)
    y = x.new_zeros((x.shape[1], s.WIDE_OUT), dtype=torch.float64)
    for g, names in enumerate((("q", "gate", "r", "sink"), ("k", "k_dyn"), ("v", "v_dyn"))):
        for name in names:
            rows = getattr(w, name)
            y[:, s.WIDE_AT[name] : s.WIDE_AT[name] + rows.stop - rows.start] = x[min(g, len(x) - 1)].double() @ dense["wide"][rows].double().t()
    return y


def clip(x: torch.Tensor, most: float) -> torch.Tensor:
    return x * (most / (torch.linalg.vector_norm(x, dim=-1, keepdim=True) + 1e-6)).clamp(max=1.0)


def keys_values(y: torch.Tensor, dense: Tensors, layer: int) -> tuple[torch.Tensor, torch.Tensor]:
    """K and V FP64 [2 heads][rows][128] of rows 0 .. of a conversation."""
    far, out = s.is_global(layer), []
    for name in ("k", "v"):
        now, taps = part(y, name), dense[f"{name}_taps"].double()
        total = now.clone()
        for lag in range(s.TAPS):
            back = torch.zeros_like(now)
            back[lag:] = now[: len(now) - lag]
            tap = taps[lag].expand_as(now)
            if far:
                tap = tap + part(y, f"{name}_dyn").view(-1, s.KEY_HEADS_CARD, s.TAPS)[:, :, lag].repeat_interleave(s.HEAD, dim=1)
            total += tap * back
        out.append((total / math.sqrt(9 if far else 5)).view(-1, s.KEY_HEADS_CARD, s.HEAD).transpose(0, 1))
    k, v = out
    return clip(k, s.CLIP_QK), v * torch.rsqrt(v.pow(2).mean(-1, keepdim=True) + s.EPS)


@dataclass(frozen=True)
class Queries:
    """q and r after scales and clip (global layers: times tau), gate and sink of some rows at `position`, FP64."""

    q: torch.Tensor  # [rows][12][128]
    r: torch.Tensor  # [rows][12][16]
    gate: torch.Tensor  # [rows][12][128]
    sink: torch.Tensor  # [rows][12]
    position: torch.Tensor  # [rows]


def queries(y: torch.Tensor, dense: Tensors, layer: int, position: torch.Tensor) -> Queries:
    q = clip(part(y, "q").view(-1, s.HEADS_CARD, s.HEAD) * dense["q_scale"].double(), s.CLIP_QK)
    r = clip(part(y, "r").view(-1, s.HEADS_CARD, s.REL) * dense["r_scale"].double(), s.CLIP_REL)
    if s.is_global(layer):
        tau = 1 + s.TAU_ALPHA * torch.log(((position + 1).double() / s.TAU_FLOOR).clamp(min=1.0))
        q, r = q * tau[:, None, None], r * tau[:, None, None]
    return Queries(q, r, torch.sigmoid(part(y, "gate").view(-1, s.HEADS_CARD, s.HEAD)), part(y, "sink"), position)


def attention(on: Queries, k: torch.Tensor, v: torch.Tensor, dense: Tensors, layer: int, first_key: int = 0) -> torch.Tensor:
    """The gated output FP64 [rows][12][128]. k, v [2][keys][128] stand at positions first_key, first_key + 1, ..."""
    out = torch.empty_like(on.q)
    at = first_key + torch.arange(k.shape[1], device=k.device)
    proj = dense["rel_proj"].double()
    for rows in torch.arange(len(on.position), device=k.device).split(max(1, (1 << 24) // k.shape[1])):
        d = on.position[rows][:, None] - at[None]
        near = (d >= 0) & (d < s.REACH)
        seen = d >= 0 if s.is_global(layer) else near
        for h in range(s.HEADS_CARD):
            g = h // (s.HEADS_CARD // s.KEY_HEADS_CARD)
            bias = (on.r[rows, h] @ proj).gather(1, d.clamp(0, s.REACH - 1)) * near
            score = (on.q[rows, h] @ k[g].double().t() / math.sqrt(s.HEAD) + bias).masked_fill(~seen, -math.inf)
            p = torch.softmax(torch.cat([score, on.sink[rows, h][:, None]], dim=1), dim=1)[:, :-1]
            out[rows, h] = p @ v[g].double()
    return out * on.gate


def step(v: torch.Tensor) -> torch.Tensor:
    """From an FP16 number to the next, FP64: half of it is the most that one rounding moves a number."""
    return torch.exp2(torch.floor(torch.log2(v.abs().clamp_min(2.0**-14))) - 10)


def added(x: torch.Tensor, w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """x w^T in FP64 [rows][outputs], and the most that FP32 can do to it on the way: as a tensor core does it, every four products are added to the sum as it then stands, and that is off by half a
    last place of it. One large input makes the sum large until another one takes that back, however small the result is. (MEASURED 2026-12-26 on a V100: sums that stay on one side drift, up to a
    tenth of this, 16 times the spread of as many roundings that know nothing of each other.)"""
    y = torch.zeros(len(x), len(w), dtype=torch.float64, device=x.device)
    most = y.clone()
    for a, b in zip(x.double().split(4, 1), w.double().split(4, 1)):
        y.addmm_(a, b.t())
        most += y.abs()
    return y, most * 2.0**-24


@dataclass(frozen=True)
class DrafterRows:
    """The drafter's keys and values [k, v][2 heads][rows][128], FP64: exact, and the most that each may be off when the products are summed in FP32 and rounded to FP16 (either way at a tie) and
    the keys once more."""

    exact: tuple[torch.Tensor, torch.Tensor]
    room: tuple[torch.Tensor, torch.Tensor]


def drafter_keys_values(x: torch.Tensor, context: torch.Tensor, k_norm: torch.Tensor, first: int) -> DrafterRows:
    """Of rows at places first, first + 1, ...: vLLM's `store_context_kv` (main 59e27f24, Apache-2.0) with its `k_norm_ctx` and rotary table: x FP16 [rows][4608] the layer's mixed features,
    context [512][4608] k's rows and v's. The table's angle is an FP32 product."""
    y, summed = added(x, context)
    (y_k, v), (off, v_off) = (z.view(len(x), 2, s.KEY_HEADS_CARD, s.HEAD).permute(1, 2, 0, 3) for z in (y, summed + step(y.abs() + summed) / 2))
    scale = torch.rsqrt(y_k.pow(2).mean(-1, keepdim=True) + s.EPS)
    drift = (y_k.abs() * off).mean(-1, keepdim=True) * scale.pow(2)  # of the row's scale, relative, if all roundings pull the same way
    k, k_off = y_k * scale * k_norm.double(), (off + y_k.abs() * drift) * scale * k_norm.double().abs()
    rate = 1.0 / 1e6 ** (torch.arange(0, s.HEAD, 2, dtype=torch.float32, device=x.device) / s.HEAD)
    angle = (torch.arange(first, first + len(x), device=x.device).float()[:, None] * rate).double()
    c, d = angle.cos(), angle.sin()
    turned = torch.cat([k[..., :64] * c - k[..., 64:] * d, k[..., 64:] * c + k[..., :64] * d], -1)
    room = torch.cat([k_off[..., :64] * c.abs() + k_off[..., 64:] * d.abs(), k_off[..., 64:] * c.abs() + k_off[..., :64] * d.abs()], -1)
    return DrafterRows((turned, v), (room + step(turned.abs() + room) / 2, v_off))
