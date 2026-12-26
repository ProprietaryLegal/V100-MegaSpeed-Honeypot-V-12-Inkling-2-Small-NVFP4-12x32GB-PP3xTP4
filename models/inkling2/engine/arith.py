# SPDX-License-Identifier: Apache-2.0
"""The model's formulas on FP32 tensors (DESIGN.md section 2), shared by writing and reading. No sizes of rows, no memory, no cards."""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from models.inkling2 import shape as s


def inverse_rms(x: torch.Tensor) -> torch.Tensor:
    return torch.rsqrt(x.square().mean(-1, keepdim=True) + s.EPS)


def normed(x: torch.Tensor) -> torch.Tensor:
    return x * inverse_rms(x)


def clip(x: torch.Tensor, limit: float) -> torch.Tensor:
    return x * (limit / (torch.linalg.vector_norm(x, dim=-1, keepdim=True) + s.EPS)).clamp(max=1.0)


def tau(position: torch.Tensor) -> torch.Tensor:
    return 1.0 + s.TAU_ALPHA * torch.log(((position + 1).float() / s.TAU_FLOOR).clamp(min=1.0))


def mix(blocks: torch.Tensor, now: torch.Tensor, queries: torch.Tensor) -> torch.Tensor:
    """blocks [B, N, H] and now [N, H] are divided by their RMS already; queries [Q, H]. Returns [Q, N, H]."""
    stack = torch.cat([blocks.float(), now[None]])
    a = torch.softmax(torch.einsum("qh,bnh->qnb", queries, stack) / math.sqrt(s.HIDDEN), dim=-1)
    return torch.einsum("qnb,bnh->qnh", a, stack)


def convolve(rows: torch.Tensor, taps: torch.Tensor, divisor: float) -> torch.Tensor:
    """rows [TAPS - 1 + N, C]: the three rows before the first one, then the N rows. taps [TAPS, C] or [TAPS, N, C], lag first."""
    y, n = rows.float(), rows.shape[0] - (s.TAPS - 1)
    out = y[s.TAPS - 1 :].clone()
    for lag in range(s.TAPS):
        first = s.TAPS - 1 - lag
        out += taps[lag] * y[first : first + n]
    return out / divisor


def attend(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, bias: torch.Tensor, seen: torch.Tensor, sink: torch.Tensor) -> torch.Tensor:
    """q [N, heads, 128], k and v [key heads, P, 128], bias [N, heads, P], seen [N, P] (may this row see that place), sink [N, heads].

    Query head h belongs to key head h // (heads / key heads). Places that no row may see hold anything, NaN too. Returns [N, heads, 128].
    """
    n, heads, _ = q.shape
    v = v.masked_fill(~seen.any(dim=0)[None, :, None], 0.0)
    group = heads // k.shape[0]
    grouped = q.reshape(n, k.shape[0], group, s.HEAD)
    score = torch.einsum("nkgc,kpc->nkgp", grouped, k).reshape(n, heads, -1) / math.sqrt(s.HEAD) + bias
    score = score.masked_fill(~seen[:, None, :], -torch.inf)
    a = torch.softmax(torch.cat([score, sink[..., None]], dim=-1), dim=-1)[..., :-1]
    return torch.einsum("nkgp,kpc->nkgc", a.reshape(n, k.shape[0], group, -1), v).reshape(n, heads, s.HEAD)


def position_bias(r: torch.Tensor, proj: torch.Tensor, distance: torch.Tensor) -> torch.Tensor:
    """r [N, heads, 16], proj [16, 1024], distance [N, P] from a row to a place. Zero outside the 1024 distances. Returns [N, heads, P]."""
    table = torch.einsum("nhd,de->nhe", r, proj)
    at = distance.clamp(0, s.REACH - 1)[:, None, :].expand(-1, r.shape[1], -1)
    inside = (distance >= 0) & (distance < s.REACH)
    return table.gather(-1, at) * inside[:, None, :]


def route(x: torch.Tensor, router: torch.Tensor, bias: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """x [N, H] FP32. The chosen experts [N, 8] in the order of their scores, and each one's part of the row's sum."""
    score = torch.sigmoid(F.linear(x, router))
    pick = torch.topk(score + bias, s.PICKS, dim=-1, sorted=True).indices
    w = score.gather(1, pick)
    return pick, w / (w.sum(-1, keepdim=True) + 1e-20) * s.ROUTE_SCALE


def activation(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    return s.GATE_CAP * torch.tanh(gate / s.GATE_CAP) * torch.sigmoid(gate) * s.UP_CAP * torch.tanh(up / s.UP_CAP)


def logits(x: torch.Tensor, head: torch.Tensor) -> torch.Tensor:
    return s.LOGIT_CAP * torch.tanh(F.linear(x, head) / s.LOGIT_CAP)
