# SPDX-License-Identifier: Apache-2.0
"""Everything of the target that is not an expert: the `.dense` file of a layer and card, the embedding, the head. Names and shapes: DESIGN.md 3.1."""
from __future__ import annotations

from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
import torch

from models.inkling2 import shape as s
from models.inkling2.pack.published import Published


@dataclass(frozen=True)
class Rounding:
    """A BF16 matrix in FP16: how many of its values FP16 does not hold exactly, how many of those became zero, the largest error."""

    values: int
    inexact: int
    to_zero: int
    worst: float
    largest: float


Note = Callable[[str, Rounding], None]


class Halves:
    """BF16 to FP16 through FP32, rounded to nearest once, and a note of what that changed for every tensor. Results lie in host memory."""

    PIECE = 1 << 24  # values on the card at once

    def __init__(self, src: Published, device: torch.device) -> None:
        self.src, self.device = src, device
        self.notes: dict[str, Rounding] = {}

    def __call__(self, name: str) -> torch.Tensor:
        x = self.src.load(name)
        if x.dtype != torch.bfloat16:
            raise TypeError(f"{name} is {x.dtype}")
        out = torch.empty(x.shape, dtype=torch.float16)
        inexact, to_zero, worst, largest = 0, 0, 0.0, 0.0
        for a, b in zip(x.view(-1).split(self.PIECE), out.view(-1).split(self.PIECE)):
            exact = a.to(self.device).float()
            h = exact.half()
            if not torch.isfinite(h).all():
                raise ValueError(f"{name}: a value leaves FP16's range, the largest is {exact.abs().max().item()}")
            off = (h.float() - exact).abs()
            inexact += int(torch.count_nonzero(off))
            to_zero += int(torch.count_nonzero((h == 0) & (exact != 0)))
            worst, largest = max(worst, off.max().item()), max(largest, exact.abs().max().item())
            b.copy_(h)
        self.notes[name] = Rounding(x.numel(), inexact, to_zero, worst, largest)
        return out

    def full(self, name: str) -> torch.Tensor:
        """FP32: BF16 fits exactly."""
        return self.src.load(name).float()


def names(layer: int) -> list[str]:
    p, a = f"model.llm.layers.{layer}.", f"model.llm.layers.{layer}.attn."
    every = [a + n for n in ("wq_du.weight", "gate_attn.weight", "wr_du.weight", "attn_sink_proj.weight", "wk_dv.weight", "wv_dv.weight", "wo_ud.weight",
                             "q_l2_clip.scale", "rel_l2_clip.scale", "rel_logits_proj.proj")]
    every += [p + n for n in ("mlp.gate.weight", "mlp.gate.bias", "attn_sconv.weight", "mlp_sconv.weight", "mlp_norm.weight")]
    every += [f"{p}mlp.experts.{w}_weight_{n}" for w in ("w13", "w2") for n in ("amax", "outer_scale_denominator")]
    if s.is_global(layer):
        every += [f"{a}{x}_sconv.{n}" for x in "kv" for n in ("static_w", "weight_proj")] + [f"{p}{x}_input_norm.weight" for x in "qkv"]
    else:
        every += [f"{a}{x}_sconv.weight" for x in "kv"] + [p + "attn_norm.weight"]
    every.append(f"model.llm.attn_res.mlp_queries.{layer}")
    return every + ([f"model.llm.attn_res.attn_queries.{layer - 1}"] if layer else [])


def _of(x: torch.Tensor, r: int, dim: int = 0) -> torch.Tensor:
    """Card r's quarter along `dim`."""
    return x.chunk(s.CARDS, dim)[r]


def layer(layer: int, read: Halves) -> Iterator[dict[str, torch.Tensor]]:
    """The dense tensors of cards 0, 1, 2, 3 of a layer."""
    p, a, wide_too = f"model.llm.layers.{layer}.", f"model.llm.layers.{layer}.attn.", s.is_global(layer)
    rows = {n: read(a + f) for n, f in (("q", "wq_du.weight"), ("gate", "gate_attn.weight"), ("r", "wr_du.weight"), ("sink", "attn_sink_proj.weight"),
                                        ("k", "wk_dv.weight"), ("v", "wv_dv.weight"))}
    if wide_too:
        rows |= {f"{x}_dyn": read(f"{a}{x}_sconv.weight_proj") for x in "kv"}
        taps = {x: read.full(f"{a}{x}_sconv.static_w") for x in "kv"}  # [lag][channel] as it is
        norms = torch.stack([read.full(f"{p}{x}_input_norm.weight") for x in "qkv"])
    else:
        taps = {x: read.full(f"{a}{x}_sconv.weight")[:, 0].flip(1).t() for x in "kv"}  # [channel][3 - lag] to [lag][channel]
        norms = read.full(p + "attn_norm.weight")[None]
    order = [n for n in ("q", "gate", "r", "sink", "k", "k_dyn", "v", "v_dyn") if n in rows]
    out, router = read(a + "wo_ud.weight"), read(p + "mlp.gate.weight")
    gs = {w: read.full(f"{p}mlp.experts.{w}_weight_amax") / read.full(f"{p}mlp.experts.{w}_weight_outer_scale_denominator") for w in ("w13", "w2")}
    scales = {n: read.full(f"{a}{f}.scale") for n, f in (("q_scale", "q_l2_clip"), ("r_scale", "rel_l2_clip"))}
    whole = {
        "rel_proj": read.full(a + "rel_logits_proj.proj"),
        **{f"{n}_taps": read.full(f"{p}{n}_sconv.weight")[:, 0].flip(1).t() for n in ("attn", "mlp")},
        **({"attn_query": read.full(f"model.llm.attn_res.attn_queries.{layer - 1}").view(-1, s.HIDDEN)} if layer else {}),
        "mlp_query": read.full(f"model.llm.attn_res.mlp_queries.{layer}"),
        "mlp_norm": read.full(p + "mlp_norm.weight"),
        "attn_norm": norms,
        "router_bias": read.full(p + "mlp.gate.bias"),
        "up_gs": gs["w13"],
        "down_gs": gs["w2"],
    }
    for r in range(s.CARDS):
        wide = torch.cat([_of(rows[n], r) for n in order])
        if wide.shape != (s.Wide(layer).rows, s.HIDDEN):
            raise ValueError(f"layer {layer}: wide is {tuple(wide.shape)}")
        yield {
            "wide": wide,
            "out": _of(out, r, 1),
            "router": router,
            **whole,
            "k_taps": _of(taps["k"], r, 1),
            "v_taps": _of(taps["v"], r, 1),
            "q_scale": _of(scales["q_scale"], r),
            "r_scale": _of(scales["r_scale"], r),
        }


def embedding(src: Published) -> torch.Tensor:
    """norm(embed[token], embed_norm) for every row of the table, in FP64, rounded to FP16 once: [201024][4608]."""
    x = src.load("model.llm.embed.weight")
    w = src.load("model.llm.embed_norm.weight").double()
    out = torch.empty(x.shape, dtype=torch.float16)

    def some(a: int) -> None:
        y = x[a : a + 1024].double()
        y = y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + s.EPS) * w
        out[a : a + 1024] = torch.from_numpy(y.numpy().astype(np.float16))  # numpy goes from FP64 to FP16 in one step, torch by way of FP32

    with ThreadPoolExecutor(4) as pool:
        for _ in pool.map(some, range(0, len(x), 1024)):
            pass
    return out


def head(read: Halves) -> Iterator[dict[str, torch.Tensor]]:
    rows = read("model.llm.unembed.weight")
    whole = {"norm": read.full("model.llm.norm.weight"), "output_query": read.full("model.llm.attn_res.output_query")}
    for r in range(s.CARDS):
        yield {"head": _of(rows, r), **whole}
