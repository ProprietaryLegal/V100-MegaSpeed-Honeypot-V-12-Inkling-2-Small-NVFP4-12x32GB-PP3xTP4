# SPDX-License-Identifier: Apache-2.0
"""Dense weights as a kernel would hold them, for a run of the whole model with them: `run.py --plain --weights dense8`, then `ends.py`.

The question is whether the model still says the same. The arithmetic stays FP32, so what differs in the end comes from the weights alone.
"""
from __future__ import annotations

import sys
from collections.abc import Callable
from pathlib import Path

import torch

from .. import shape

Change = Callable[[str, torch.Tensor], torch.Tensor]
FORMAT = Path(__file__).resolve().parents[3] / "decode" / "kernels" / "inkling2_dense"  # the dense kernel says there what its formats hold (check.py, `held`)
WIDE = ("wq_du.weight", "gate_attn.weight", "wr_du.weight", "attn_sink_proj.weight", "wk_dv.weight", "wv_dv.weight", "k_sconv.weight_proj", "v_sconv.weight_proj")
OUT, HEAD = "wo_ud.weight", "model.llm.unembed.weight"


def published(name: str, w: torch.Tensor) -> torch.Tensor:
    return w


def dense8(name: str, w: torch.Tensor) -> torch.Tensor:
    """The wide and the out matrices of every layer and the head in 8 bits, cut for the cards as they will be; router, norms and all else as published."""
    if not name.endswith((*WIDE, OUT, HEAD)):
        return w
    if str(FORMAT) not in sys.path:
        sys.path.append(str(FORMAT))
    from check import held  # noqa: PLC0415  his folder is no package

    def part(x: torch.Tensor) -> torch.Tensor:
        return torch.cat([held(some.cuda(), 8).float().cpu() for some in x.split(2048)])

    if not name.endswith(OUT):
        return part(w)
    return torch.cat([part(mine) for mine in w.chunk(shape.CARDS, dim=1)], dim=1)  # a card holds the columns of its heads, and scales its own rows


WAYS: dict[str, Change] = {"published": published, "dense8": dense8}
