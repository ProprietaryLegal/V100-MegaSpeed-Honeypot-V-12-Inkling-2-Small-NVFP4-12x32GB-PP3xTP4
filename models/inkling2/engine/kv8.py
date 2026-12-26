# SPDX-License-Identifier: Apache-2.0
"""Keys and values of the global layers in 8 bits, in plain torch: what include/inkling2_kv8.h does on a card, and what the tests hold it against.

A place has 144 bytes: 128 codes, then (S, o) in FP16 for each of its four groups of 32 channels; value = S (1 + code / 1024) + o. In memory, [K, V][heads][places / 8][1152], eight places are a
slab, their codes first, then their scales. A key's sixteen channels stand beside those of the slab's other keys, [8 pieces][8 places][16]; a value's 128 beside each other.
"""
from __future__ import annotations

import torch

PLACES, CHANNELS, PIECE, GROUP, SCALES, SLAB = 8, 128, 16, 32, 16, 1152
STEPS = 253.5  # of a group's range, as the header has them
VERSION = 2  # of what the bytes say: a file that comes from them is named after it


def encode(x: torch.Tensor) -> torch.Tensor:
    """Numbers [.., places, 128] to bytes [.., places, 144]."""
    g = x.float().unflatten(-1, (CHANNELS // GROUP, GROUP))
    least, largest = g.amin(-1, keepdim=True), g.amax(-1, keepdim=True)
    scale = ((largest - least) * (1024 / STEPS)).half()
    offset = (least - scale.float() * (1 + 0.5 * (255 - STEPS) / 1024)).half()
    by = torch.where(scale > 0, 1024 / scale.float(), 0.0)
    codes = ((g - offset.float()) * by - 1024).round().clamp(0, 255).to(torch.uint8)
    return torch.cat([codes.flatten(-2), torch.cat([scale, offset], dim=-1).contiguous().view(torch.uint8).flatten(-2)], dim=-1)


def decode(rows: torch.Tensor) -> torch.Tensor:
    """Bytes [.., places, 144] to FP16 numbers [.., places, 128], rounded once."""
    codes, scales = rows.split([CHANNELS, SCALES], dim=-1)
    b = codes.unflatten(-1, (CHANNELS // GROUP, GROUP)).double()
    s, o = scales.contiguous().view(torch.float16).unflatten(-1, (CHANNELS // GROUP, 2)).double().split(1, dim=-1)
    return (s * (1 + b / 1024) + o).half().flatten(-2)


def most(x: torch.Tensor) -> torch.Tensor:
    """The most by which the form moves each of the numbers [.., 128]: half a step of its group, the rounding of the number to FP16, and, where a group lies far from zero, what the rounding of
    its offset moves the ends of its range. Codes are made from the scale as it is stored, so the scale's own rounding goes into no number."""
    g = x.unflatten(-1, (CHANNELS // GROUP, GROUP))
    least, largest = g.amin(-1, keepdim=True), g.amax(-1, keepdim=True)
    return ((largest - least) / STEPS * 0.501 + (least.abs() + g.abs()) * 2**-11 + 2**-24).flatten(-2)


def codes(slabs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Views of memory [K, V][heads][places / 8][1152]: the keys' codes, the values', each [heads][places / 8][8 places][8 pieces][16]."""
    of_keys, of_values = slabs[..., : PLACES * CHANNELS].unflatten(-1, (PLACES, PLACES, PIECE))
    return of_keys.transpose(-3, -2), of_values


def scales(slabs: torch.Tensor) -> torch.Tensor:
    """A view of memory [.., places / 8, 1152]: [.., places / 8, 8, 16]."""
    return slabs[..., PLACES * CHANNELS :].unflatten(-1, (PLACES, SCALES))


def take(slabs: torch.Tensor, at: torch.Tensor) -> torch.Tensor:
    """The bytes [K, V][heads][n][144] of the places `at` [n]."""
    slab, place = at // PLACES, at % PLACES
    return torch.cat([torch.stack([part[:, slab, place].flatten(-2) for part in codes(slabs)]), scales(slabs)[..., slab, place, :]], dim=-1)


def put(slabs: torch.Tensor, at: torch.Tensor, rows: torch.Tensor) -> None:
    slab, place = at // PLACES, at % PLACES
    for part, new in zip(codes(slabs), rows[..., :CHANNELS]):
        part[:, slab, place] = new.unflatten(-1, (PLACES, PIECE))
    scales(slabs)[..., slab, place, :] = rows[..., CHANNELS:]


def rows(slabs: torch.Tensor) -> torch.Tensor:
    """All places of a memory, [K, V][heads][places][144]."""
    return take(slabs, torch.arange(slabs.shape[-2] * PLACES, device=slabs.device))


def slabs(rows: torch.Tensor) -> torch.Tensor:
    """And back."""
    kinds, heads, places, _ = rows.shape
    memory = torch.empty(kinds, heads, places // PLACES, SLAB, dtype=torch.uint8, device=rows.device)
    put(memory, torch.arange(places, device=rows.device), rows)
    return memory
