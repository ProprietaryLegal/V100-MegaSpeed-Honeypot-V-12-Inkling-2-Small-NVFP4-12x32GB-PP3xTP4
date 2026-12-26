# SPDX-License-Identifier: Apache-2.0
"""Writes the files the kernel's test reads: one layer and card, every row of a public text, the inputs and what the maker's code makes of them.

    python -m decode.kernels.inkling2_attend.cases LAYER CARD [ROWS]      ROWS: only the text's first rows, a smaller file (for a shorter test)

A global layer's file has a second one beside it (`bench.beside`): what the maker's code makes of the same rows in FP32 when its keys and values are kept in 8 bits (engine/kv8.py).

The rows are real: the state that enters the layer comes from the reference's FP32 pass (golden/<text>/L*.all), the weights from the packer's files. Mix, norm and
the wide multiply before the kernel are done here in FP32 and rounded to FP16 once, as the launches before it hand them over; the README says how these inputs
were compared with REF's. What must come out is truth.py's, never the kernel's. Longer conversations than the text go through it again and again: position p
has the row p % N.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file

from models.inkling2 import shape as s
from models.inkling2.places import CASES, GOLDEN, PACKS

from . import truth
from .bench import Case, beside, small_share

FOLDER = CASES / "attend"
TEXT = "opinion"
SMALL = ("q_scale", "r_scale", "rel_proj", "k_taps", "v_taps")
MORE = 8  # keys of the text's second pass that still see the end of the first
LATE = {False: (10_875, 65_533), True: (8_187, 12_345, 40_001, 65_536, 131_064)}  # first positions of single rounds in a long conversation


def normed(x: torch.Tensor) -> torch.Tensor:
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + s.EPS)


def state(layer: int, device: torch.device) -> torch.Tensor:
    with safe_open(GOLDEN / TEXT / f"L{layer:02d}.all.safetensors", "pt") as f:
        return f.get_tensor("partial_in").to(device)


def inputs(layer: int, dense: dict[str, torch.Tensor], device: torch.device) -> torch.Tensor:
    """x_q (global layers: x_q, x_k, x_v) of all rows, [1 or 3, N, 4608]: step 1 of DESIGN.md section 2."""
    now = normed(state(layer, device))
    norm = dense["attn_norm"].to(device).view(-1, 1, s.HIDDEN)
    if layer == 0:
        return now[None] * norm
    stack = torch.stack([normed(state(s.BLOCK_LAYERS * b, device)) for b in range(s.blocks_done(layer))] + [now])
    query = dense["attn_query"].to(device).view(-1, s.HIDDEN)
    share = torch.softmax(torch.einsum("qh,bnh->qnb", query, stack) / s.HIDDEN**0.5, dim=-1)
    return normed(torch.einsum("qnb,bnh->qnh", share, stack)) * norm


def wide_rows(layer: int, dense: dict[str, torch.Tensor], x: torch.Tensor) -> torch.Tensor:
    """The wide multiply's rows as launch D2 leaves them, FP16 [N, 3872]."""
    at, matrix = s.Wide(layer), dense["wide"].to(x.device, torch.float32)
    out = torch.zeros(x.shape[1], s.WIDE_OUT, dtype=torch.float16, device=x.device)
    for g, group in enumerate(at.groups):
        y = x[g if x.shape[0] > 1 else 0] @ matrix[group].T
        for name, first in s.WIDE_AT.items():
            rows = getattr(at, name)
            if group.start <= rows.start and rows.stop <= group.stop and rows.stop > rows.start:
                out[:, first : first + rows.stop - rows.start] = y[:, rows.start - group.start : rows.stop - group.start].half()
    return out


def by_head(got: torch.Tensor, true: torch.Tensor) -> torch.Tensor:
    """|got - true| / |true| of every row and head, [..., 12]."""
    a, b = (t.float().unflatten(-1, (s.HEADS_CARD, s.HEAD)) for t in (true, got))
    return torch.linalg.vector_norm(b - a, dim=-1) / torch.linalg.vector_norm(a, dim=-1)


def rounds(layer: truth.Layer, wide: torch.Tensor, firsts: list[int], count: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Output [firsts, count, 1536] in FP32, and how far the maker's own BF16 run is from it, [firsts, count, 12]."""
    n, far = wide.shape[0], s.is_global(layer.index)
    outs = []
    for dtype in (torch.float32, torch.bfloat16):
        made = truth.module(layer, dtype, wide.device)
        part = []
        for first in firsts:
            start = 0 if far else max(0, first - s.REACH - s.TAPS)  # a local layer knows distances only; the taps of the first rows here reach nothing it sees
            p = torch.arange(start, first + count, device=wide.device) % n
            rows = wide[p[first - start :]].to(dtype)
            part.append(truth.attention(made, rows, wide[p, truth.K_GROUP].to(dtype), wide[p, truth.V_GROUP].to(dtype), first - start).float())
        outs.append(torch.stack(part))
    return outs[0], by_head(outs[1], outs[0])


def make(layer: int, card: int, device: torch.device, only: int | None = None) -> Path:
    dense = load_file(PACKS / f"L{layer:02d}r{card}.dense")
    small = {k: dense[k].float() for k in SMALL}
    wide = wide_rows(layer, dense, inputs(layer, dense, device))[:only]
    n, one = wide.shape[0], truth.Layer(layer, **small)
    twice = torch.arange(n + MORE, device=device) % n
    k, v = truth.keys_values(truth.module(one, torch.float32, device), wide[twice, truth.K_GROUP].float(), wide[twice, truth.V_GROUP].float())
    step = 64
    pieces = [rounds(one, wide, [a], min(step, n - a)) for a in range(0, n, step)]
    out, noise = (torch.cat([p[i][0] for p in pieces]) for i in (0, 1))
    late_out, late_noise = rounds(one, wide, list(LATE[s.is_global(layer)]), s.ROWS)
    FOLDER.mkdir(parents=True, exist_ok=True)
    path = FOLDER / f"L{layer:02d}r{card}{f'-{n}' if only else ''}.pt"
    tensors = small | {"wide": wide, "k": k, "v": v, "out": out, "noise": noise, "late_out": late_out, "late_noise": late_noise}
    whole = {name: t.contiguous().cpu() for name, t in tensors.items()}
    torch.save(whole | {"layer": layer, "card": card, "far": s.is_global(layer), "late_at": list(LATE[s.is_global(layer)])}, path.with_suffix(".part"))
    path.with_suffix(".part").replace(path)
    return path


def make_eight(path: Path, device: torch.device) -> Path:
    """The second file of a global layer's."""
    case = Case.load(path, device)
    made = truth.in_eight(truth.module(truth.Layer(case.layer, **{k: getattr(case, k) for k in SMALL}), torch.float32, device))
    k_rows, v_rows, step = case.wide[:, truth.K_GROUP].float(), case.wide[:, truth.V_GROUP].float(), 64

    def rows(first: int, count: int) -> torch.Tensor:
        p = torch.arange(first + count, device=device) % case.rows
        return truth.attention(made, case.wide[p[first:]].float(), k_rows[p], v_rows[p], first).float()

    out = torch.cat([rows(a, min(step, case.rows - a)) for a in range(0, case.rows, step)])
    late = torch.stack([rows(a, s.ROWS) for a in case.late_at])
    to = beside(path)
    part = to.with_suffix(f".{os.getpid()}.part")  # two test runs may make it at the same time
    torch.save({"out": out.cpu(), "late_out": late.cpu()}, part)
    part.replace(to)
    return to


if __name__ == "__main__":
    small_share()
    layer, card, *only = (int(x) for x in sys.argv[1:])
    made = make(layer, card, torch.device("cuda"), *only)
    print(made, make_eight(made, torch.device("cuda")) if s.is_global(layer) else "", flush=True)
