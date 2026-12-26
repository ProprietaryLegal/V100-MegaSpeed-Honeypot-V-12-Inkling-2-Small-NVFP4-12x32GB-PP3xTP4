# SPDX-License-Identifier: Apache-2.0
"""The experts' multiplies in plain torch, from the packs' order of bytes: exact decoding of code and scale, FP32 sums."""
from __future__ import annotations

import functools

import torch

from models.inkling2 import shape as s
from models.inkling2.engine import arith
from models.inkling2.engine.weights import Dense, Packed, Weights

LANE_COLUMN = [((lane >> 2) & 3) * 8 + (lane & 3) + (4 if lane & 16 else 0) for lane in range(32)]
K_ORDER = [0, 2, 4, 6, 1, 3, 5, 7, 8, 10, 12, 14, 9, 11, 13, 15]
AT_ONCE = 8  # experts unpacked together: 256 MB of FP32


def e4m3(device: torch.device) -> torch.Tensor:
    """The value of every FP8 e4m3 byte, zero and subnormal ones too (bias 7, no infinity; 0x7f and 0xff are NaN)."""
    b = torch.arange(256, device=device)
    exponent, mantissa = (b >> 3) & 15, (b & 7).float()
    value = torch.where(exponent == 0, mantissa * 2.0**-9, (1 + mantissa / 8) * torch.exp2(exponent.float() - 7))
    value = torch.where((b & 127) == 127, torch.nan, value)
    return torch.where(b >= 128, -value, value)


@functools.cache
def tables(device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The lane in which each row of a tile lies, the place of each column of a group, and what a scale byte is worth. Made once a device: whoever makes a tensor out of
    a list on a card waits until the card has done all it was given, and then the four cards of a board work one after another."""
    row, column = torch.empty(32, dtype=torch.long), torch.empty(16, dtype=torch.long)
    row[torch.tensor(LANE_COLUMN)], column[torch.tensor(K_ORDER)] = torch.arange(32), torch.arange(16)
    return row.to(device), column.to(device), e4m3(device)


def unpack(code: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """code [n, tiles, groups, 32, 8], scale [n, tiles, groups, 32] -> FP32 [n, tiles * 32, groups * 16], without the matrix' own factor."""
    n, tiles, groups, _, _ = code.shape
    row, column, worth = tables(code.device)
    c = code.to(torch.int16)
    nibble = torch.stack([c & 15, c >> 4], dim=-1).view(n, tiles, groups, 32, 16)
    # A code's three low bits under FP16's exponent field are its value times 2^-14, 0.5 included (a subnormal there).
    value = (((nibble & 8) << 12) | ((nibble & 7) << 9)).view(torch.float16).float() * 2.0**14
    value *= worth[scale.long()][..., None]
    return value.transpose(2, 3).index_select(2, row).index_select(4, column).reshape(n, tiles * 32, groups * 16)


def opened(w: Packed) -> tuple[torch.Tensor, torch.Tensor]:
    """The two matrices of n experts without their own factors, FP32, as they stand behind rows: up [n, 4608, 1152], down [n, 576, 4608]."""
    return unpack(w.code13, w.scale13).transpose(1, 2), unpack(w.code2, w.scale2).transpose(1, 2)


def through(x: torch.Tensor, up: torch.Tensor, down: torch.Tensor, up_gs: torch.Tensor, down_gs: torch.Tensor) -> torch.Tensor:
    """x FP16 [rows, 4608] through one expert, or through each of the n whose matrices and factors [n] are given. FP32 [(n,) rows, 4608], this card's part."""
    gate_up = torch.matmul(x.float(), up) * up_gs[..., None, None]
    h = arith.activation(gate_up[..., 0::2], gate_up[..., 1::2]).half()
    return torch.matmul(h.float(), down) * down_gs[..., None, None]


def weighted(x: torch.Tensor, weights: Weights, layer: int, r: int, d: Dense, expert: torch.Tensor, share: torch.Tensor) -> torch.Tensor:
    """The card's part of the experts' output, FP32 [rows, 4608]. expert [groups]: the distinct ones; share [groups, rows]: an expert's
    weight in a row's sum, 0 where the row does not use it. Every expert multiplies every row. While a graph is recorded all sizes are
    fixed and every place of the table is multiplied; otherwise the host looks how many there are."""
    out = torch.zeros(x.shape[0], s.HIDDEN, dtype=torch.float32, device=x.device)
    groups = expert.shape[0] if torch.cuda.is_current_stream_capturing() else int((share != 0).any(dim=1).sum())
    expert, share = expert[:groups], share[:groups]
    for a in range(0, groups, AT_ONCE):
        ids = expert[a : a + AT_ONCE]
        y = through(x, *opened(weights.experts(layer, r, ids)), d.up_gs[ids], d.down_gs[ids])
        out += torch.einsum("erh,er->rh", y, share[a : a + AT_ONCE])
    return out
