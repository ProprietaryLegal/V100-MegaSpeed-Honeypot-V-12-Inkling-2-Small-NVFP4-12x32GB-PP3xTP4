# SPDX-License-Identifier: Apache-2.0
"""One card's weights cut straight from the published files, for the time before the packs are there and as a second opinion on them.

Reads only files that are whole. The bytes of an expert are put into the packs' order on the card.
"""
from __future__ import annotations

import json
import math
import os
from functools import cached_property
from pathlib import Path

import numpy as np
import torch

from models.inkling2 import shape as s
from models.inkling2.engine import arith
from models.inkling2.engine.experts import K_ORDER, LANE_COLUMN
from models.inkling2.engine.weights import Dense, End, Packed, as_dense
from models.inkling2.places import whole

TYPES = {"BF16": (torch.bfloat16, 2), "F32": (torch.float32, 4), "U8": (torch.uint8, 1), "F8_E4M3": (torch.uint8, 1)}


def prepack(codes: torch.Tensor, scales: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """codes [n, N, K / 2], scales [n, N, K / 16] as published -> [n, N / 32, K / 16, 32, 8] and [n, N / 32, K / 16, 32] (qpn_prepack's M8N8K4 order)."""
    n, rows, half = codes.shape
    column, order = (torch.tensor(v, device=codes.device) for v in (LANE_COLUMN, K_ORDER))
    nibble = torch.stack([codes & 15, codes >> 4], dim=-1).view(n, rows // 32, 32, half // 8, 16)
    nibble = nibble.index_select(2, column).index_select(4, order).transpose(2, 3)
    tiles = scales.view(n, rows // 32, 32, half // 8).index_select(2, column).transpose(2, 3)
    return (nibble[..., 0::2] | (nibble[..., 1::2] << 4)).contiguous(), tiles.contiguous()


class Published:
    """The tensors of the Hugging Face folder by name; whole ones as torch tensors, experts by byte ranges."""

    def __init__(self, folder: Path, device: torch.device) -> None:
        self.folder, self.device = folder, device
        self.where: dict[str, str] = json.loads((folder / "model.safetensors.index.json").read_text())["weight_map"]
        self._open: dict[str, tuple[int, int, dict]] = {}

    def _file(self, name: str) -> tuple[int, int, dict]:
        file = self.where[name]
        if file not in self._open:
            if not whole(self.folder / file):
                raise FileNotFoundError(f"{file} is not whole yet, and {name} is in it")
            fd = os.open(self.folder / file, os.O_RDONLY)
            size = int.from_bytes(os.pread(fd, 8, 0), "little")
            self._open[file] = (fd, 8 + size, json.loads(os.pread(fd, size, 8)))
        fd, start, header = self._open[file]
        return fd, start + header[name]["data_offsets"][0], header[name]

    def has(self, name: str) -> bool:
        return whole(self.folder / self.where[name])

    def bytes_of(self, name: str, at: int, size: int) -> torch.Tensor:
        fd, start, _ = self._file(name)
        buffer = np.empty(size, dtype=np.uint8)
        got = os.preadv(fd, [memoryview(buffer)], start + at)
        while got < size:
            more = os.preadv(fd, [memoryview(buffer)[got:]], start + at + got)
            if not more:
                raise EOFError(f"{name}: the file ends {size - got} bytes early")
            got += more
        return torch.from_numpy(buffer)

    def tensor(self, name: str) -> torch.Tensor:
        """The whole tensor on the card, in the file's own type."""
        info = self._file(name)[2]
        dtype, width = TYPES[info["dtype"]]
        return self.bytes_of(name, 0, math.prod(info["shape"]) * width).view(dtype).view(info["shape"]).to(self.device)


class FromPublished:
    """`Weights` of any layer and card, cut when they are asked for. Nothing is kept but the last layer's dense tensors."""

    def __init__(self, folder: Path, device: torch.device) -> None:
        self.files, self.device = Published(folder, device), device
        self._dense: tuple[int, tuple[Dense, ...]] = (-1, ())

    def dense(self, layer: int, r: int) -> Dense:
        if self._dense[0] != layer:
            self._dense = (-1, ())
            self._dense = (layer, cut_dense(self.files, layer))
        return self._dense[1][r]

    def experts(self, layer: int, r: int, ids: torch.Tensor) -> Packed:
        parts = [cut_expert(self.files, layer, r, e) for e in ids.tolist()]
        return Packed(*(torch.cat([p[i] for p in parts]) for i in range(4)))

    @cached_property
    def _table(self) -> torch.Tensor:
        weight, raw = self.files.tensor("model.llm.embed_norm.weight").float(), self.files.tensor("model.llm.embed.weight")
        parts = [(arith.normed(raw[a : a + 16384].float()) * weight).half() for a in range(0, s.VOCAB, 16384)]
        return torch.cat(parts)

    def table(self, r: int) -> torch.Tensor:
        width = s.HIDDEN // s.CARDS
        return self._table[:, width * r : width * (r + 1)]

    @cached_property
    def _end(self) -> End:
        return End(self.files.tensor("model.llm.unembed.weight").half(), self.files.tensor("model.llm.norm.weight").float(), self.files.tensor("model.llm.attn_res.output_query").float())

    def end(self, r: int) -> End:
        return End(self._end.head[s.HEAD_ROWS * r : s.HEAD_ROWS * (r + 1)], self._end.norm, self._end.output_query)


def cut_dense(files: Published, layer: int) -> tuple[Dense, ...]:
    """The four cards' dense tensors of a layer, BF16 taken to FP16 or FP32 as DESIGN.md 3.1 says."""
    p, wide_rows = f"model.llm.layers.{layer}.", s.is_global(layer)
    a, res = p + "attn.", "model.llm.attn_res."

    def get(name: str) -> torch.Tensor:
        return files.tensor(name).float()

    def taps(name: str) -> torch.Tensor:  # published [C, 1, 4] with the last column on the token itself
        return get(name)[:, 0, :].flip(1).T.contiguous()

    wq, wg, wr, ws = (get(f"{a}{n}.weight") for n in ("wq_du", "gate_attn", "wr_du", "attn_sink_proj"))
    wk, wv, wo = (get(f"{a}{n}.weight") for n in ("wk_dv", "wv_dv", "wo_ud"))
    dyn = {n: get(f"{a}{n}_sconv.weight_proj") if wide_rows else torch.empty(0, s.HIDDEN, device=files.device) for n in "kv"}
    kv_taps = {n: get(f"{a}{n}_sconv.static_w") if wide_rows else taps(f"{a}{n}_sconv.weight") for n in "kv"}
    norms = [get(f"{p}{n}_input_norm.weight") for n in "qkv"] if wide_rows else [get(p + "attn_norm.weight")]
    query = get(f"{res}attn_queries.{layer - 1}").view(-1, s.HIDDEN) if layer else torch.empty(0, s.HIDDEN, device=files.device)
    e = p + "mlp.experts."
    gs = {n: get(f"{e}{n}_weight_amax") / get(f"{e}{n}_weight_outer_scale_denominator") for n in ("w13", "w2")}
    scale_q, scale_r = get(a + "q_l2_clip.scale"), get(a + "rel_l2_clip.scale")
    whole = {
        "router": get(p + "mlp.gate.weight").half(), "router_bias": get(p + "mlp.gate.bias"), "up_gs": gs["w13"], "down_gs": gs["w2"],
        "rel_proj": get(a + "rel_logits_proj.proj"), "attn_taps": taps(p + "attn_sconv.weight"), "mlp_taps": taps(p + "mlp_sconv.weight"),
        "attn_query": query, "mlp_query": get(f"{res}mlp_queries.{layer}"), "mlp_norm": get(p + "mlp_norm.weight"), "attn_norm": torch.stack(norms),
    }
    cards = []
    for r in range(s.CARDS):
        q, kv = slice(s.Q * r, s.Q * (r + 1)), slice(s.KV * r, s.KV * (r + 1))
        heads, rel = slice(s.HEADS_CARD * r, s.HEADS_CARD * (r + 1)), slice(s.R * r, s.R * (r + 1))
        d = slice(s.KEY_HEADS_CARD * s.TAPS * r, s.KEY_HEADS_CARD * s.TAPS * (r + 1))
        rows = [wq[q], wg[q], wr[rel], ws[heads], wk[kv], dyn["k"][d], wv[kv], dyn["v"][d]]
        cards.append(as_dense(layer, whole | {
            "wide": torch.cat(rows).half(), "out": wo[:, q].half().contiguous(), "q_scale": scale_q[heads], "r_scale": scale_r[heads],
            "k_taps": kv_taps["k"][:, kv].contiguous(), "v_taps": kv_taps["v"][:, kv].contiguous(),
        }))
    return tuple(cards)


def cut_expert(files: Published, layer: int, r: int, e: int) -> tuple[torch.Tensor, ...]:
    """code13, scale13, code2, scale2 of one expert on card r, each with a leading 1."""
    name = f"model.llm.layers.{layer}.mlp.experts."
    rows13, width13, width2 = 2 * s.INNER_CARD, s.HIDDEN // 2, s.INNER // 2

    def rows(what: str, first: int, count: int, width: int, per_expert: int) -> torch.Tensor:
        return files.bytes_of(name + what, (e * per_expert + first) * width, count * width).view(1, count, width).to(files.device)

    code13 = rows("w13_weight", rows13 * r, rows13, width13, 2 * s.INNER)
    scale13 = rows("w13_weight_scale", rows13 * r, rows13, width13 // 8, 2 * s.INNER)
    c, g = width2 // s.CARDS, width2 // 8 // s.CARDS
    code2 = rows("w2_weight", 0, s.HIDDEN, width2, s.HIDDEN)[:, :, c * r : c * (r + 1)]
    scale2 = rows("w2_weight_scale", 0, s.HIDDEN, width2 // 8, s.HIDDEN)[:, :, g * r : g * (r + 1)]
    return (*prepack(code13, scale13), *prepack(code2, scale2))
