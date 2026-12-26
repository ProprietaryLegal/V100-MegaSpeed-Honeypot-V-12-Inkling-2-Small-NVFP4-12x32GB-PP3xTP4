# SPDX-License-Identifier: Apache-2.0
"""What a layer weighs on a card: the dense tensors by the names of DESIGN.md 3.1, and the experts as they lie in the packs."""
from __future__ import annotations

import re
from dataclasses import dataclass, fields
from typing import Literal, Protocol

import torch

from models.inkling2 import shape as s

F16, F32, U8 = torch.float16, torch.float32, torch.uint8
LAID = re.compile(r"(wide|out)\.(\d+)")  # the name in a pack of a matrix that is a Laid: `wide.8`, `out.9`


@dataclass(frozen=True)
class Laid:
    """One of the two large matrices in the order in which the kernel of writing reads it (decode/kernels/inkling2_dense), made when it was packed (pack/lay.py)."""

    bits: int  # of a weight
    matrix: torch.Tensor  # U8, all its bytes


@dataclass(frozen=True)
class Dense:
    wide: torch.Tensor | Laid
    out: torch.Tensor | Laid
    router: torch.Tensor
    router_bias: torch.Tensor
    up_gs: torch.Tensor
    down_gs: torch.Tensor
    q_scale: torch.Tensor
    r_scale: torch.Tensor
    rel_proj: torch.Tensor
    k_taps: torch.Tensor
    v_taps: torch.Tensor
    attn_taps: torch.Tensor
    mlp_taps: torch.Tensor
    attn_query: torch.Tensor  # [0, 4608] in layer 0, which has none
    mlp_query: torch.Tensor
    mlp_norm: torch.Tensor
    attn_norm: torch.Tensor

    def plain(self, which: Literal["wide", "out"]) -> torch.Tensor:
        """The matrix for torch to multiply with."""
        one = getattr(self, which)
        if isinstance(one, Laid):
            raise TypeError(f"the {which} matrix lies in the kernels' order in this pack: plain launches need the pack it was made from")
        return one


def dense_specs(layer: int) -> dict[str, tuple[tuple[int, ...], torch.dtype]]:
    inputs = 3 if s.is_global(layer) else 1
    return {
        "wide": ((s.Wide(layer).rows, s.HIDDEN), F16),
        "out": ((s.HIDDEN, s.Q), F16),
        "router": ((s.EXPERTS, s.HIDDEN), F16),
        "router_bias": ((s.EXPERTS,), F32),
        "up_gs": ((s.EXPERTS,), F32),
        "down_gs": ((s.EXPERTS,), F32),
        "q_scale": ((s.HEADS_CARD, s.HEAD), F32),
        "r_scale": ((s.HEADS_CARD, s.REL), F32),
        "rel_proj": ((s.REL, s.REACH), F32),
        "k_taps": ((s.TAPS, s.KV), F32),
        "v_taps": ((s.TAPS, s.KV), F32),
        "attn_taps": ((s.TAPS, s.HIDDEN), F32),
        "mlp_taps": ((s.TAPS, s.HIDDEN), F32),
        "attn_query": ((inputs if layer else 0, s.HIDDEN), F32),
        "mlp_query": ((s.HIDDEN,), F32),
        "mlp_norm": ((s.HIDDEN,), F32),
        "attn_norm": ((inputs, s.HIDDEN), F32),
    }


def as_dense(layer: int, tensors: dict[str, torch.Tensor]) -> Dense:
    """The one gate through which a layer's dense tensors come in: names, shapes and types are checked here and nowhere else."""
    laid = {m[1]: Laid(int(m[2]), tensors[name]) for name in tensors if (m := LAID.fullmatch(name))}
    tensors = {name: t for name, t in tensors.items() if not LAID.fullmatch(name)}
    want = {name: how for name, how in dense_specs(layer).items() if name not in laid}
    if set(tensors) != set(want):
        raise ValueError(f"layer {layer}: missing {sorted(set(want) - set(tensors))}, unknown {sorted(set(tensors) - set(want))}")
    for name, (shape, dtype) in want.items():
        t = tensors[name]
        if tuple(t.shape) != shape or t.dtype != dtype:
            raise ValueError(f"layer {layer} {name}: {tuple(t.shape)} {t.dtype}, expected {shape} {dtype}")
    return Dense(**{f.name: laid[f.name] if f.name in laid else tensors[f.name] for f in fields(Dense)})


@dataclass(frozen=True)
class Packed:
    """Some experts of one layer and card, in the packs' own order of bytes."""

    code13: torch.Tensor  # [n, 36, 288, 32, 8]
    scale13: torch.Tensor  # [n, 36, 288, 32]
    code2: torch.Tensor  # [n, 144, 36, 32, 8]
    scale2: torch.Tensor  # [n, 144, 36, 32]

    def __post_init__(self) -> None:
        pack = s.ExpertPack()
        for f in fields(self):
            t = getattr(self, f.name)
            if tuple(t.shape[1:]) != getattr(pack, f.name)[1:] or t.dtype != U8:
                raise ValueError(f"{f.name}: {tuple(t.shape)} {t.dtype}")


@dataclass(frozen=True)
class Middle:
    """What the settle between a layer's attention and its experts works with. FP32."""

    taps: torch.Tensor  # [4, 4608]
    query: torch.Tensor  # [4608]
    norm: torch.Tensor  # [4608]


@dataclass(frozen=True)
class Begin:
    """What a layer's end begins: the mix and the norm before the attention of `layer`, or, behind the last layer, before the head."""

    layer: int
    query: torch.Tensor  # FP32 [1 or 3, 4608]; [0, 4608] before layer 0, which has none
    norm: torch.Tensor  # FP32 [1 or 3, 4608]
    middle: Middle | None  # of the layer that begins, because a settle makes things ready for the next one; None before the head

    @property
    def head(self) -> bool:
        return self.middle is None

    @classmethod
    def of(cls, layer: int, d: Dense) -> Begin:
        return cls(layer, d.attn_query, d.attn_norm, Middle(d.attn_taps, d.mlp_query, d.mlp_norm))


@dataclass(frozen=True)
class End:
    """What stands behind the last layer: the head (this card's rows of the vocabulary), and the last mix and norm."""

    head: torch.Tensor  # FP16 [50256, 4608]
    norm: torch.Tensor  # FP32 [4608]
    output_query: torch.Tensor  # FP32 [4608]


class Weights(Protocol):
    """Where the operations get a layer's weights: in the card's memory for good, or brought there when they are asked for."""

    def dense(self, layer: int, r: int) -> Dense: ...

    def begin(self, layer: int, r: int) -> Begin:
        """For the first layer behind this stage: its query and norm stand in that layer's pack."""

    def experts(self, layer: int, r: int, ids: torch.Tensor) -> Packed: ...

    def table(self, r: int) -> torch.Tensor:
        """This card's columns of the normalized embedding, FP16 [201024, 1152], in the card's memory or the host's."""

    def end(self, r: int) -> End: ...
