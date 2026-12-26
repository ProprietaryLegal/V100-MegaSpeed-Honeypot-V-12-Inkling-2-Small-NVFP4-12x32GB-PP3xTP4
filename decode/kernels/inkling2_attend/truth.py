# SPDX-License-Identifier: Apache-2.0
"""What one card's attention half must give, by the maker's own code (transformers, `modeling_inkling2.py`), in FP32 and as he runs it in BF16.

The maker's attention modules are used as they are, with the heads of one card. Only their linear layers are replaced: each hands on the columns
of the wide multiply's rows that `shape.WIDE_AT` gives it, so the input of the kernel is the input of the truth. The bank of the position bias, the
scales and the taps are the published ones. Runs in a Python that has transformers with this model; the kernel's test does not need it.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from models.inkling2 import shape as s
from models.inkling2.engine import kv8
from models.inkling2.reference import hub_kernels  # noqa: F401  before transformers

from transformers.models.inkling2 import modeling_inkling2 as mk  # isort: skip
from transformers.models.inkling2.configuration_inkling2 import Inkling2TextConfig  # isort: skip

DYN = s.KEY_HEADS_CARD * s.TAPS
K_GROUP = slice(s.WIDE_AT["k"], s.WIDE_AT["k_dyn"] + DYN)  # K's 256 columns and, in a global layer, its own taps
V_GROUP = slice(s.WIDE_AT["v"], s.WIDE_AT["v_dyn"] + DYN)


@dataclass(frozen=True)
class Layer:
    """The small tensors of one layer and card, names and shapes of DESIGN.md 3.1, FP32."""

    index: int
    q_scale: torch.Tensor
    r_scale: torch.Tensor
    rel_proj: torch.Tensor
    k_taps: torch.Tensor
    v_taps: torch.Tensor


class Columns(nn.Module):
    """Stands where the maker has a linear layer: the product is there already, these are its columns."""

    def __init__(self, first: int, count: int) -> None:
        super().__init__()
        self.columns = slice(first, first + count)

    def forward(self, rows: torch.Tensor) -> torch.Tensor:
        return rows[..., self.columns]


class Given(nn.Module):
    """Stands where the maker makes keys or values: they are there already, [2, N, 128]."""

    def __init__(self, made: torch.Tensor) -> None:
        super().__init__()
        self.made = made

    def forward(self, _: torch.Tensor, **kwargs: object) -> torch.Tensor:
        return self.made[None]


class Kept(nn.Module):
    """Behind the maker's own keys or values: what is left of them when they are kept in 8 bits (engine/kv8.py)."""

    def __init__(self, inner: nn.Module) -> None:
        super().__init__()
        self.inner = inner

    def forward(self, hidden_states: torch.Tensor, **kwargs: object) -> torch.Tensor:
        made = self.inner(hidden_states, **kwargs)
        return kv8.decode(kv8.encode(made.float())).to(made.dtype)


def in_eight(made: nn.Module) -> nn.Module:
    """The maker's attention over keys and values that are kept in 8 bits."""
    made.k_proj, made.v_proj = Kept(made.k_proj), Kept(made.v_proj)
    return made


def module(layer: Layer, dtype: torch.dtype, device: torch.device) -> nn.Module:
    """Its queries come from whole rows, its keys and values from the rows' K_GROUP and V_GROUP."""
    far = s.is_global(layer.index)
    cfg = Inkling2TextConfig(
        hidden_size=s.HIDDEN, num_hidden_layers=s.LAYERS, head_dim=s.HEAD, swa_head_dim=s.HEAD, d_rel=s.REL, rel_extent=s.REACH, sliding_window_size=s.REACH,
        num_attention_heads=s.HEADS_CARD, swa_num_attention_heads=s.HEADS_CARD, num_key_value_heads=s.KEY_HEADS_CARD, swa_num_key_value_heads=s.KEY_HEADS_CARD,
        sconv_kernel_size=s.TAPS, qk_l2_clip_threshold=s.CLIP_QK, rel_l2_clip_threshold=s.CLIP_REL, log_scaling_n_floor=s.TAU_FLOOR, log_scaling_alpha=s.TAU_ALPHA,
        rms_norm_eps=s.EPS,
    )
    cfg._attn_implementation = "eager"
    with torch.device("meta"):
        made = (mk.Inkling2FullAttention if far else mk.Inkling2SlidingAttention)(cfg, layer.index)
    made.q_proj.linear, made.relative_position_bias.linear = Columns(s.WIDE_AT["q"], s.Q), Columns(s.WIDE_AT["r"], s.R)
    made.sink_proj, made.o_proj.gate_proj, made.o_proj.linear = Columns(s.WIDE_AT["sink"], s.HEADS_CARD), Columns(s.WIDE_AT["gate"], s.Q), nn.Identity()
    state = {
        "q_proj.norm.scale": layer.q_scale,
        "relative_position_bias.norm.scale": layer.r_scale,
        "relative_position_bias.proj": layer.rel_proj,
    }
    for name, taps in (("k", layer.k_taps), ("v", layer.v_taps)):
        side = getattr(made, f"{name}_proj")
        side.linear = Columns(0, s.KV)
        if far:
            side.sconv.weight_proj = Columns(s.KV, DYN)
            state[f"{name}_proj.sconv.static_weight"] = taps
        else:
            state[f"{name}_proj.sconv.conv1d.weight"] = taps.flip(0).t()[:, None]
    conv32 = ("sconv.conv1d",)  # the maker builds this one in FP32 whatever the rest runs in
    made.load_state_dict({k: v.to(device, torch.float32 if any(c in k for c in conv32) else dtype) for k, v in state.items()}, strict=True, assign=True)
    return made.eval().requires_grad_(False)


@torch.no_grad()
def keys_values(made: nn.Module, keys: torch.Tensor, values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """keys, values [N, 264]: the two groups of the rows from position 0 on. K after the clip and V after the norm, each [2, N, 128] in the module's type."""
    return made.k_proj(keys[None])[0], made.v_proj(values[None])[0]


@torch.no_grad()
def attention(made: nn.Module, rows: torch.Tensor, keys: torch.Tensor, values: torch.Tensor, first: int) -> torch.Tensor:
    """The gated output [count, 1536] of the `rows` [count, 3872], the first of which has `first` rows before it in `keys` and `values`."""
    count, device = rows.shape[0], rows.device
    if keys.shape[0] != first + count or values.shape[0] != first + count:
        raise ValueError(f"{count} rows from {first} on need {first + count} rows of keys, not {keys.shape[0]}")
    at = torch.arange(first, first + count, device=device)
    distance = at[:, None] - torch.arange(first + count, device=device)[None]
    unseen = (distance < 0) | ((distance >= s.REACH) if made.is_sliding else torch.zeros_like(distance, dtype=torch.bool))
    mask = torch.zeros(unseen.shape, dtype=rows.dtype, device=device).masked_fill(unseen, torch.finfo(rows.dtype).min)
    out, _ = made(
        hidden_states=rows[None], attention_mask=mask[None, None], relative_distance=distance, key_hidden_states=keys[None], value_hidden_states=values[None],
        position_ids=at[None],
    )
    return out[0]
