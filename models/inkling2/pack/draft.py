# SPDX-License-Identifier: Apache-2.0
"""The drafter (mtp.safetensors) for the four cards of the last board. Names, shapes and what each is: DRAFT.md beside this file."""
from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import torch

from models.inkling2 import shape as s
from models.inkling2.pack.dense import Halves, _of

LAYERS, RANK = 5, 256


def fold(read: Halves) -> tuple[torch.Tensor, torch.Tensor]:
    """What the Markov head adds to the logits: head @ hidden_out [201024][256] in FP16 and head @ bias [201024] in FP32, products and sums in FP64, rounded once."""
    out, bias = (read.src.load(f"markov_head.hidden_out.{n}").to(read.device).double() for n in ("weight", "bias"))
    head = read.src.load("model.llm.unembed.weight")
    weight, extra = np.empty((s.VOCAB, RANK), np.float16), np.empty(s.VOCAB, np.float32)
    for a in range(0, s.VOCAB, 8192):
        rows = head[a : a + 8192].to(read.device).double()
        weight[a : a + 8192] = (rows @ out).cpu().numpy()  # numpy rounds FP64 to FP16 in one step
        extra[a : a + 8192] = (rows @ bias).cpu().numpy()
    if not np.isfinite(weight).all():
        raise ValueError("the fold of head and hidden_out leaves FP16's range")
    return torch.from_numpy(weight), torch.from_numpy(extra)


def cards(read: Halves) -> Iterator[dict[str, torch.Tensor]]:
    """The tensors of draft.r0 to draft.r3."""
    layers = []
    for i in range(LAYERS):
        a, m = f"layers.{i}.self_attn.", f"layers.{i}.mlp."
        halves = {n: read(f"{a}{n}_proj{c}.weight") for n, c in (("q", ""), ("k", ""), ("v", ""), ("o", ""))} | {f"{n}_ctx": read(f"{a}{n}_proj_ctx.weight") for n in "kv"}
        halves |= {n: read(f"{m}{n}_proj.weight") for n in ("gate", "up", "down")}
        norms = {name: read.full(f"layers.{i}.{file}.weight") for name, file in (("attn_norm", "input_layernorm"), ("mlp_norm", "post_attention_layernorm"), ("context_norm", "dflare_norm"),
                                                                                  ("q_norm", "self_attn.q_norm"), ("k_norm", "self_attn.k_norm"), ("context_k_norm", "self_attn.k_norm_ctx"))}
        layers.append((halves, norms))
    rnn = read("markov_head.rnn_proj.weight")
    w1, mask = read("markov_head.markov_w1.weight"), read.full("mask_embed")
    whole = {
        "norm": read.full("norm.weight"),
        "mask_embed": mask,
        "markov_norm": read.full("markov_head.dflare_norm.weight"),
        "rnn_bias": read.full("markov_head.rnn_proj.bias"),
    }
    shares = read.src.load("fuse_weight").double().softmax(-1).float()
    fold_weight, fold_bias = fold(read)
    for r in range(s.CARDS):
        yield {
            **{f"D{i}.context": torch.cat([_of(h["k_ctx"], r), _of(h["v_ctx"], r)]) for i, (h, _) in enumerate(layers)},
            **{f"D{i}.wide": torch.cat([_of(h[n], r) for n in ("q", "k", "v")]) for i, (h, _) in enumerate(layers)},
            **{f"D{i}.out": _of(h["o"], r, 1) for i, (h, _) in enumerate(layers)},
            **{f"D{i}.gate_up": torch.cat([_of(h["gate"], r), _of(h["up"], r)]) for i, (h, _) in enumerate(layers)},
            **{f"D{i}.down": _of(h["down"], r, 1) for i, (h, _) in enumerate(layers)},
            "fold": _of(fold_weight, r),
            "w1": w1,
            "rnn_step": rnn[:, : 2 * RANK],
            "rnn_given": rnn[:, 2 * RANK :],
            **{f"D{i}.{n}": v for i, (_, norms) in enumerate(layers) for n, v in norms.items()},
            **whole,
            "fold_bias": _of(fold_bias, r),
            "shares": shares,
        }
