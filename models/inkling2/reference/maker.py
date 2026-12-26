# SPDX-License-Identifier: Apache-2.0
"""The maker's own model code, one layer at a time, fed with the published file.

The code is `transformers/models/inkling2/modeling_inkling2.py` of transformers main at f49b28c, imported, not copied. From there come
the modules, the names (its conversion table), the way an NVFP4 matrix becomes numbers (its `Inkling2LoopDequantizeExperts` and
`Interleave`), and the list of modules that stay in FP32 when the rest runs in BF16. No arithmetic is written here. Ours is only what lets a
layer of 49 GB pass through a small card: an expert's matrix is made at the moment the maker's loop asks for it, and the attention gets
its rows some at a time, through the maker's own cache.
"""
from __future__ import annotations

import copy
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

from . import hub_kernels  # noqa: F401  before transformers
from transformers import DynamicCache  # isort: skip
from transformers.activations import ACT2CLS
from transformers.conversion_mapping import get_checkpoint_conversion_mapping
from transformers.core_model_loading import Inkling2LoopDequantizeExperts, Interleave, WeightConverter, WeightRenaming, rename_source_key
from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask
from transformers.models.inkling2 import modeling_inkling2 as mk
from transformers.models.inkling2.configuration_inkling2 import Inkling2Config, Inkling2TextConfig

from .checkpoint import Checkpoint, read_into

EXPERT_TENSORS = ("w13_weight", "w13_weight_scale", "w2_weight", "w2_weight_scale")
ATTENTION_BYTES = 300 << 20  # largest score matrix (rows x keys x 48 heads, FP32) the attention may make at once
MIX_ROWS = 1024  # rows whose blocks are mixed at once
AT_ONCE = 2  # experts whose matrices are made together


def text_config(ckpt: Checkpoint) -> Inkling2TextConfig:
    cfg = Inkling2Config.from_pretrained(ckpt.folder).text_config
    cfg._attn_implementation = "eager"
    cfg._experts_implementation = "eager"
    return cfg


def maker_name(name: str) -> str:
    """A name of the published file as the maker's text model calls it."""
    table = get_checkpoint_conversion_mapping("inkling2_text")
    renamings = [t for t in table if isinstance(t, WeightRenaming)]
    converters = [t for t in table if isinstance(t, WeightConverter)]
    return rename_source_key(name, renamings, converters)[0]


def stays_fp32(name: str) -> bool:
    return any(part in name for part in mk.Inkling2PreTrainedModel._keep_in_fp32_modules_strict)


# ---- the experts -----------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Published:
    """One layer's experts as they are in the file, in host memory."""

    layer: int
    tensors: dict[str, torch.Tensor]


def expert_name(layer: int, what: str) -> str:
    return f"model.llm.layers.{layer}.mlp.experts.{what}"


def expert_bytes(ckpt: Checkpoint, layer: int) -> int:
    return sum(ckpt.place(expert_name(layer, w)).bytes for w in EXPERT_TENSORS)


def read_experts(ckpt: Checkpoint, layer: int, room: torch.Tensor, pool: ThreadPoolExecutor) -> Published:
    out, at = {}, 0
    for what in EXPERT_TENSORS:
        p = ckpt.place(expert_name(layer, what))
        flat = room[at : at + p.bytes]
        read_into(p, flat, pool)
        out[what] = flat.view(p.dtype).view(p.shape)
        at += p.bytes
    for what in ("w13_weight_amax", "w13_weight_outer_scale_denominator", "w2_weight_amax", "w2_weight_outer_scale_denominator"):
        out[what] = ckpt.tensor(expert_name(layer, what))
    return Published(layer, out)


class Asked:
    """The experts a pass will ask for, in the order of the maker's loop (rising). Known at once from the router's choice: one question to the card
    instead of one for every matrix. What the loop then really asked for is compared when the pass is over."""

    def __init__(self) -> None:
        self.order: list[int] = []

    def begin(self, index: torch.Tensor, matrices: list[Matrices]) -> None:
        self.order = index.unique().tolist()
        for m in matrices:
            m.asked_for = []

    def end(self, matrices: list[Matrices]) -> None:
        for m in matrices:
            if torch.stack(m.asked_for).tolist() != self.order:
                raise RuntimeError("the maker's loop took the experts in another order")


class OneByOne(Inkling2LoopDequantizeExperts):
    """The maker's conversion with room for the inner steps of one expert at a time instead of eight."""

    EXPERTS_PER_CHUNK = 1


class Matrices:
    """Stands where the maker's code has the parameter `gate_up_proj` or `down_proj` [384, rows, columns]: indexing it with an expert makes that
    expert's matrix with the maker's own conversion, in the type the run asks for. It makes the next `AT_ONCE` of the pass together."""

    def __init__(self, experts: Published, which: str, asked: Asked, dtype: torch.dtype, device: torch.device) -> None:
        code, scale, amax, denominator = (experts.tensors[f"{which}_weight{end}"] for end in ("", "_scale", "_amax", "_outer_scale_denominator"))
        self.code, self.scale, self.amax, self.denominator = code, scale, amax.to(device), denominator.to(device)
        self.interleaved = which == "w13"  # rows alternate gate, up in the file; the maker's code wants all gates first
        self.like = SimpleNamespace(get_parameter=lambda _: SimpleNamespace(dtype=dtype))
        self.device = device
        self.asked = asked
        self.asked_for: list[torch.Tensor] = []
        self.ready = torch.empty(0)
        self.taken: Callable[[int, torch.Tensor], None] | None = None

    def make(self, experts: list[int]) -> torch.Tensor:
        def some(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty(len(experts), *x.shape[1:], dtype=x.dtype, device=self.device)
            for i, e in enumerate(experts):
                out[i].copy_(x[e], non_blocking=True)
            return out

        parts = {"code": some(self.code), "scale": some(self.scale), "amax": torch.stack([self.amax[e] for e in experts]), "denominator": self.denominator}
        m = OneByOne().convert(parts, list(parts), ["m"], model=self.like, full_layer_name="m")
        if self.interleaved:
            m = Interleave(dim=1).convert(m, ["m"], ["m"])
        return m["m"]

    def __getitem__(self, expert: torch.Tensor) -> torch.Tensor:
        at = len(self.asked_for)
        self.asked_for.append(expert)
        if at % AT_ONCE == 0:
            self.ready = torch.empty(0)  # its room first
            self.ready = self.make(self.asked.order[at : at + AT_ONCE])
        matrix = self.ready[at % AT_ONCE]
        if self.taken is not None:
            self.taken(self.asked.order[at], matrix)
        return matrix


# ---- the attention, some rows at a time ------------------------------------------------------------------------------------------


class ByRows(nn.Module):
    """Calls the maker's attention for some rows after the other, with his cache, masks and distances in between.

    The rows may be several texts laid end to end: `spans` are the [first, end) of each. Every text has its own positions and its own cache, so none
    sees another; rows between the texts get zeros."""

    def __init__(self, inner: nn.Module, cfg: Inkling2TextConfig, layer: int) -> None:
        super().__init__()
        self.inner = inner
        self.layer = layer
        self.spans: list[tuple[int, int]] = []
        self.one = copy.deepcopy(cfg)  # a model of this one layer: its cache has one entry, always at the state this layer needs
        self.one.num_hidden_layers = 1
        self.one.layer_types = [cfg.layer_types[layer]]

    def step(self, rows: int) -> int:
        def bytes_of(n: int) -> int:
            keys = min(rows, n + self.inner.sliding_window - 1) if self.inner.is_sliding else rows
            return n * keys * self.inner.num_heads * 4

        n = rows
        while bytes_of(n) > ATTENTION_BYTES:
            n = (n + 1) // 2
        return n

    def forward(
        self,
        hidden_states: torch.Tensor,
        key_hidden_states: torch.Tensor | None = None,
        value_hidden_states: torch.Tensor | None = None,
        conv_mask: torch.Tensor | None = None,  # the rows between the texts, which this wrapper leaves out anyway
        attention_mask: None = None,
        relative_distance: None = None,
        cache: None = None,
    ) -> tuple[torch.Tensor, None]:
        if attention_mask is not None or relative_distance is not None or cache is not None:
            raise ValueError("masks, distances and cache are made here")
        others = {} if key_hidden_states is None else {"key_hidden_states": key_hidden_states, "value_hidden_states": value_hidden_states}
        make_mask = create_sliding_window_causal_mask if self.inner.is_sliding else create_causal_mask
        out = torch.zeros_like(hidden_states)
        for first, end in self.spans:
            cache, n = DynamicCache(config=self.one), self.step(end - first)
            for a in range(first, end, n):
                here = slice(a, min(a + n, end))
                x, at = hidden_states[:, here], torch.arange(here.start - first, here.stop - first, device=hidden_states.device)[None]
                out[:, here], _ = self.inner(
                    hidden_states=x,
                    attention_mask=make_mask(config=self.one, inputs_embeds=x, attention_mask=None, cache=cache, position_ids=at),
                    relative_distance=mk.get_relative_distance(x, cache, is_sliding=self.inner.is_sliding),
                    conv_mask=None,
                    cache=cache,
                    cache_offset=-self.layer,
                    position_ids=at,
                    **{k: v[:, here] for k, v in others.items()},
                )
        return out, None


class MixByRows(nn.Module):
    """Calls the maker's mix over the blocks for some rows after the other: a row's mix needs no other row, and all at once fill the card."""

    def __init__(self, inner: nn.Module) -> None:
        super().__init__()
        self.inner = inner

    def forward(self, block_states: torch.Tensor, partial_block_states: torch.Tensor) -> tuple[torch.Tensor, ...]:
        parts = [self.inner(b, p) for b, p in zip(block_states.split(MIX_ROWS, dim=1), partial_block_states.split(MIX_ROWS, dim=1))]
        return tuple(torch.cat(x, dim=1) for x in zip(*parts))


# ---- a layer, and the two ends ---------------------------------------------------------------------------------------------------


def dense_names(ckpt: Checkpoint, layer: int) -> list[str]:
    own = [n for n in ckpt.names(f"model.llm.layers.{layer}.") if ".mlp.experts." not in n]
    queries = [f"model.llm.attn_res.mlp_queries.{layer}"] + ([f"model.llm.attn_res.attn_queries.{layer - 1}"] if layer else [])
    return own + queries


def layer_names(ckpt: Checkpoint, layer: int) -> list[str]:
    """Every tensor of the published file that this layer needs."""
    return dense_names(ckpt, layer) + ckpt.names(f"model.llm.layers.{layer}.mlp.experts.")


def decoder_layer(
    cfg: Inkling2TextConfig, layer: int, dense: dict[str, torch.Tensor], experts: Published, dtype: torch.dtype, device: torch.device
) -> nn.Module:
    kind = mk.Inkling2SlidingDecoderLayer if cfg.layer_types[layer] == "hybrid_sliding" else mk.Inkling2FullDecoderLayer
    with torch.device("meta"):
        made = kind(cfg, layer)
    loop = made.mlp.experts
    del loop.gate_up_proj, loop.down_proj
    asked = Asked()
    both = [Matrices(experts, which, asked, dtype, device) for which in ("w13", "w2")]
    loop.gate_up_proj, loop.down_proj = both
    loop.register_forward_pre_hook(lambda _, args: asked.begin(args[1], both))
    loop.register_forward_hook(lambda _, args, out: asked.end(both))
    state = {}
    for name, value in dense.items():
        own = maker_name(name).removeprefix(f"model.layers.{layer}.")
        state[own] = value.to(device, torch.float32 if stays_fp32(own) else dtype)
    made.load_state_dict(state, strict=True, assign=True)
    made.self_attn = ByRows(made.self_attn, cfg, layer)
    made.mlp_input = MixByRows(made.mlp_input)
    if made.attention_input is not None:
        made.attention_input = MixByRows(made.attention_input)
    return made.eval().requires_grad_(False)


def embed(ckpt: Checkpoint, cfg: Inkling2TextConfig, tokens: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """The maker's normed embedding over the rows of the table that these tokens use, [tokens, hidden]."""
    used, where = tokens.unique(return_inverse=True)
    p = ckpt.place("model.llm.embed.weight")
    table = np.memmap(p.file, dtype=np.uint8, mode="r", offset=p.start, shape=(p.shape[0], p.bytes // p.shape[0]))
    rows = torch.from_numpy(np.array(table[used.numpy()])).view(p.dtype)
    made = mk.Inkling2NormedEmbedding(len(used), cfg.hidden_size, None, cfg.rms_norm_eps)
    made.load_state_dict({"weight": rows.to(dtype), "embed_norm.weight": ckpt.tensor("model.llm.embed_norm.weight").to(dtype)}, assign=True)
    with torch.no_grad():
        return made(where)


def final_rows(ckpt: Checkpoint, cfg: Inkling2TextConfig, partial: torch.Tensor, blocks: torch.Tensor, device: torch.device) -> torch.Tensor:
    """What the maker's `Inkling2TextModel` does after the last layer, with his modules: the mix with the output query, and the norm. [rows, hidden]"""
    with torch.device("meta"):
        mix, norm = mk.Inkling2BlockAttentionResidual(cfg), mk.Inkling2RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
    mix.load_state_dict({"query": ckpt.tensor("model.llm.attn_res.output_query").to(device, torch.float32)}, assign=True)
    norm.load_state_dict({"weight": ckpt.tensor("model.llm.norm.weight").to(device, partial.dtype)}, assign=True)
    out = []
    with torch.no_grad():
        for p, b in zip(partial.split(MIX_ROWS), blocks.split(MIX_ROWS)):
            out.append(norm(mix(b.to(device)[None], p.to(device)[None])[0]).to(partial.dtype)[0])
    return torch.cat(out)


class Head(nn.Module):
    """What the maker's `Inkling2ForCausalLM` does with the final rows, with his modules; the vocabulary in four pieces, because in one the FP32 weights ask
    for 3.7 GB in a row."""

    def __init__(self, cfg: Inkling2TextConfig, weight: torch.Tensor, dtype: torch.dtype, device: torch.device) -> None:
        super().__init__()
        self.logit_softcap = ACT2CLS["softcap"](beta=cfg.final_logit_softcapping)
        self.lm_head = nn.ModuleList()
        for rows in weight[: cfg.unpadded_vocab_size].chunk(4):
            with torch.device("meta"):
                piece = nn.Linear(cfg.hidden_size, len(rows), bias=False)
            piece.load_state_dict({"weight": rows.to(dtype).to(device)}, strict=True, assign=True)
            self.lm_head.append(piece)
        self.requires_grad_(False)

    def forward(self, hidden: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Before and after the cap, FP32."""
        raw = torch.cat([piece(hidden) for piece in self.lm_head], dim=1).float()
        return raw, self.logit_softcap(raw)
