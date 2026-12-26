# SPDX-License-Identifier: Apache-2.0
"""Real rows for the settle: windows of 16 rows from the maker's own code (golden files, the reference) and the weights packed for the cards (the packer).

    python settle_golden.py OUT TEXT FIRST_ROW LAST_LAYER      the window's layers 0 to LAST_LAYER - 1 in one file, for a machine that has neither
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch
from safetensors import safe_open

from models.inkling2.places import GOLDEN
from models.inkling2.places import PACKS as PACK
from settle_cases import Case, Settled, save
from settle import AFTER_ATTENTION, BLOCK_LAYERS, LAYERS, Step, blocks_done, steps

WINDOWS = {"chat": (38,), "code": (1016, 1644), "opinion": (1016, 4088, 5108)}
ROWS = 16


def read(path: Path, *names: str) -> list[torch.Tensor]:
    with safe_open(path, "pt") as f:
        return [f.get_tensor(n) for n in names]


def constants(step: Step) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """taps, query, norm of a settle, from the packs."""
    own = PACK / f"L{step.ends:02d}r0.dense"
    if step.epoch == AFTER_ATTENTION:
        taps, query, norm = read(own, "attn_taps", "mlp_query", "mlp_norm")
    else:
        taps, = read(own, "mlp_taps")
        query, norm = read(PACK / "head.r0", "output_query", "norm") if step.begins == LAYERS else read(PACK / f"L{step.begins:02d}r0.dense", "attn_query", "attn_norm")
    return taps, query.view(-1, 4608), norm.view(-1, 4608)


def window(text: str, first_row: int, layer: int, kind: str = "") -> Path:
    return GOLDEN / text / f"L{layer:02d}.w{first_row:05d}{kind}.safetensors"


def there(text: str, first_row: int) -> int:
    """How many layers of this window lie there whole (a layer's rows are whole once the next layer's are there)."""
    n = 0
    while window(text, first_row, n + 1).exists() and (PACK / f"L{n + 1:02d}r3.dense").exists():
        n += 1
    return n


def noise_of(text: str, first_row: int, layer: int, names: tuple[str, ...]) -> list[float]:
    with safe_open(GOLDEN / text / f"L{layer:02d}.noise.safetensors", "pt") as f:
        rows = f.get_tensor("rows")
        mine = (rows >= first_row) & (rows < first_row + ROWS)
        return [float(f.get_tensor(n)[0][mine].mean()) for n in names]


def load(text: str, first_row: int, first: int, last: int) -> Case:
    out = []
    for step in steps(first, last):
        here, after = window(text, first_row, step.ends), window(text, first_row, step.begins)
        if step.epoch == AFTER_ATTENTION:
            parts, before, partial, x = read(here, "att_part", "before.att_out", "partial_mid", "x_m")
            xs, noise = [x], noise_of(text, first_row, step.ends, ("partial_mid", "x_m"))
        else:
            parts, before, partial = read(here, "exp_part", "before.exp_out", "partial_out")
            names = ("x_q", "x_k", "x_v")[:step.asks]
            xs, noise = read(after, *names), noise_of(text, first_row, step.ends, ("partial_out",)) + noise_of(text, first_row, step.begins, names)
        out.append(Settled(*constants(step), parts.transpose(0, 1).half().contiguous(), before.half(), partial, torch.stack(xs), torch.tensor(noise)))
    partial, n_mlp = read(window(text, first_row, first), "partial_in", "n_mlp")
    blocks = n_mlp[:, :-1].transpose(0, 1).half().contiguous()
    assert blocks.shape[0] == blocks_done(first + 1), f"layer {first}: {blocks.shape[0]} completed blocks"
    if first % BLOCK_LAYERS == 0:
        partial = torch.zeros_like(partial)  # the first settle begins a new partial; this one is not to be read
    return Case(f"{text} from row {first_row}, layers {first} to {last - 1}", first_row, first, last, partial, blocks, out)


if __name__ == "__main__":
    save([load(sys.argv[2], int(sys.argv[3]), 0, int(sys.argv[4]))], Path(sys.argv[1]))
