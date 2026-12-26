# SPDX-License-Identifier: Apache-2.0
"""Is a pack what DESIGN.md 3.1 says, down to the last bit? `python -m models.inkling2.pack.check PACK [--layers 0-5] [--parts embed,head,draft] [--wait]`.

Written on its own: nothing here comes from pack.py or its modules. A pack is undone the way the card reads it and compared with the published files:
- which input k a nibble is multiplied with: the decoder of research/template-experts/fp4.cuh, run here bit by bit (`k_of_nibble`);
- which output row a lane works for: NVIDIA, PTX ISA 9.5, section 9.7.16.5.1 (`row_of_lane`);
- where tiles, groups, rows and columns lie: the tables of DESIGN.md 3.1.
Every nibble and scale byte of every expert is compared, every dense value with its BF16 source, and the sha256 beside each file with what was read.
Prints what differs and where, and ends with 1; ends with 0 only if everything asked for was there and right.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
import sys
import time
from collections import deque
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

from models.inkling2.places import HF, whole

GLOBAL = (5, 11, 17, 23, 29, 35, 41, 47)
EXPERTS, HIDDEN = 384, 4608
CARD = torch.device("cuda")


def byte_perm(x: int, y: int, pick: int) -> int:
    """CUDA's __byte_perm: bytes 0 to 3 are x's, 4 to 7 y's; hex digit i of `pick` names the byte that becomes byte i."""
    both = x | (y << 32)
    return sum(((both >> (8 * ((pick >> (4 * i)) & 7))) & 0xFF) << (8 * i) for i in range(4))


def byte_fp4(q: int) -> list[int]:
    """fp4.cuh, line for line."""
    evens = ((q << 4) & 0x80808080) | ((q << 1) & 0x0E0E0E0E)
    odds = (q & 0x80808080) | ((q >> 3) & 0x0E0E0E0E)
    return [byte_perm(evens, 0, 0x2404), byte_perm(odds, 0, 0x2404), byte_perm(evens, 0, 0x3414), byte_perm(odds, 0, 0x3414)]


def k_of_nibble() -> list[int]:
    """dot16byte of fp4.cuh hands t[0..7] = byte_fp4(v.x), byte_fp4(v.y) to four multiplies, two of them each, against inputs 0-3, 4-7, 8-11, 12-15
    of the group; PTX: element i of a thread's part of B is row i. So half h of t[j] meets input 2 j + h. One nibble at a time says which half it is."""
    out = []
    for nibble in range(16):
        fragment = 1 << (4 * nibble)  # the eight bytes of a lane; v.x is the low word
        t = byte_fp4(fragment & 0xFFFFFFFF) + byte_fp4(fragment >> 32)
        met = [2 * j + h for j in range(8) for h in range(2) if (t[j] >> (16 * h)) & 0xFFFF]
        if len(met) != 1:
            raise AssertionError(f"nibble {nibble} reaches inputs {met}")
        out.append(met[0])
    return out


def row_of_lane() -> list[int]:
    """PTX: computation c = 0..3 of m8n8k4 has the lanes 4c to 4c + 3 (low) and 4c + 16 to 4c + 19 (high); column-major B: col = lane % 4, plus 4 in
    the high group. The kernels give computation c the outputs 8c to 8c + 7 of a tile."""
    return [8 * ((lane % 16) // 4) + lane % 4 + (4 if lane >= 16 else 0) for lane in range(32)]


def turned(order: list[int]) -> torch.Tensor:
    if sorted(order) != list(range(len(order))):
        raise AssertionError(f"not a permutation: {order}")
    return torch.tensor([order.index(i) for i in range(len(order))], device=CARD)


def nibbles(b: torch.Tensor) -> torch.Tensor:
    """[..., n] bytes to [..., 2 n] codes, the low half of a byte first."""
    return torch.stack((b & 15, b >> 4), -1).flatten(-2)


def unpack_codes(b: torch.Tensor, tiles: int, groups: int) -> torch.Tensor:
    """[experts][tiles][groups][32 lanes][8 bytes] to [experts, rows, inputs] of codes."""
    n = nibbles(b.view(-1, tiles, groups, 32, 8)).index_select(3, turned(row_of_lane())).index_select(4, turned(k_of_nibble()))
    return n.permute(0, 1, 3, 2, 4).reshape(-1, tiles * 32, groups * 16)


def unpack_scales(b: torch.Tensor, tiles: int, groups: int) -> torch.Tensor:
    return b.view(-1, tiles, groups, 32).index_select(3, turned(row_of_lane())).transpose(2, 3).reshape(-1, tiles * 32, groups)


def expert_faults(what: str, r: int, pack: torch.Tensor, published: torch.Tensor, first: int) -> list[str]:
    """Card r's part of some experts, as packed (bytes) and as published ([experts, all rows, all bytes]). First difference and their number."""
    pack, published = pack.to(CARD), published.to(CARD)
    if what == "code13":
        have, want = unpack_codes(pack, 36, 288), nibbles(published[:, 1152 * r : 1152 * (r + 1)])
    elif what == "scale13":
        have, want = unpack_scales(pack, 36, 288), published[:, 1152 * r : 1152 * (r + 1)]
    elif what == "code2":
        have, want = unpack_codes(pack, 144, 36), nibbles(published[:, :, 288 * r : 288 * (r + 1)])
    elif what == "scale2":
        have, want = unpack_scales(pack, 144, 36), published[:, :, 36 * r : 36 * (r + 1)]
    else:
        raise ValueError(what)
    if have.shape != want.shape:
        return [f"{what}: shape {tuple(have.shape)}, published {tuple(want.shape)}"]
    if torch.equal(have, want):
        return []
    wrong = (have != want).nonzero()
    e, row, k = wrong[0].tolist()
    return [f"{what}: {len(wrong)} differ in experts {first} to {first + len(have) - 1}; the first is expert {first + e}, row {row}, "
            f"{'input' if 'code' in what else 'group'} {k} of the card's part: {have[e, row, k].item():#x}, published {want[e, row, k].item():#x}"]


def from_drive(path: Path, at: int, size: int, into: torch.Tensor) -> torch.Tensor:
    """`size` bytes from `at` on, past the file cache: what lies on the drive. `into` is pinned memory with a page to spare. Raises if the file ends before."""
    first, view = at - at % 4096, memoryview(into.numpy())
    fd, done, want = os.open(path, os.O_RDONLY | os.O_DIRECT), 0, at + size - first
    try:
        while done < want:
            n = os.preadv(fd, [view[done : -(-want // 4096) * 4096]], first + done)
            if n == 0:
                raise EOFError(f"{path} ends at {first + done}")
            done += n
    finally:
        os.close(fd)
    return into[at - first : at - first + size]


class Hub:
    """The published tensors by name: values through the safetensors library, the experts' bytes by their place in the file."""

    def __init__(self, root: Path) -> None:
        self.root, self.open = root, {}
        self.kept: dict[str, np.ndarray] = {}  # what one layer's four cards ask for again
        self.raw: dict[str, torch.Tensor] = {}
        self.where = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
        with safe_open(root / "mtp.safetensors", "pt") as f:  # the index does not list the drafter
            self.where |= dict.fromkeys(f.keys(), "mtp.safetensors")

    def path(self, name: str) -> Path:
        f = self.root / self.where[name]
        if not whole(f):
            raise FileNotFoundError(f"{f.name} is not whole")
        return f

    def bytes(self, name: str, a: int, b: int, into: torch.Tensor) -> torch.Tensor:
        """Rows a to b of a tensor of one-byte values."""
        path = self.path(name)
        with open(path, "rb") as f:
            (n,) = struct.unpack("<Q", f.read(8))
            info = json.loads(f.read(n))[name]
        if info["dtype"] not in ("U8", "F8_E4M3"):
            raise TypeError(f"{name}: {info['dtype']}")
        one = info["shape"][1] * info["shape"][2]
        return from_drive(path, 8 + n + info["data_offsets"][0] + a * one, (b - a) * one, into).view(b - a, *info["shape"][1:])

    def values(self, name: str) -> np.ndarray:
        """FP32: a BF16 number is the upper half of an FP32 one."""
        if name not in self.kept:
            self.kept[name] = self._values(name)
            self.kept[name].flags.writeable = False
        return self.kept[name]

    def bits(self, name: str) -> torch.Tensor:
        """A BF16 matrix as int16, in host memory."""
        if name not in self.raw:
            t = self._tensor(name)
            if t.dtype != torch.bfloat16:
                raise TypeError(f"{name}: {t.dtype}")
            self.raw[name] = t.view(torch.int16)
        return self.raw[name]

    def _tensor(self, name: str) -> torch.Tensor:
        path = self.path(name)
        if path not in self.open:
            self.open[path] = safe_open(path, "pt")
        return self.open[path].get_tensor(name)

    def forget(self) -> None:
        self.kept.clear()
        self.raw.clear()

    def _values(self, name: str) -> np.ndarray:
        t = self._tensor(name)
        if t.dtype == torch.float32:
            return t.numpy()
        if t.dtype != torch.bfloat16:
            raise TypeError(f"{name}: {t.dtype}")
        return (t.view(torch.uint16).numpy().astype(np.uint32) << 16).view(np.float32)


def sum_beside(path: Path) -> str:
    return path.with_name(path.name + ".sha256").read_text().split()[0]


BLOCKS = (("code13", "w13_weight", 36 * 288 * 32 * 8), ("scale13", "w13_weight_scale", 36 * 288 * 32),
          ("code2", "w2_weight", 144 * 36 * 32 * 8), ("scale2", "w2_weight_scale", 144 * 36 * 32))  # name, published tensor, bytes an expert


STEP = 8  # experts compared at once; an even number, so that every block of a step is whole pages
AHEAD = 4  # steps in memory


class Slot:
    """Pinned memory for one step: the published part, and the part of each card's file."""

    def __init__(self) -> None:
        self.hub = torch.empty(STEP * BLOCKS[0][2] * 4 + 8192, dtype=torch.uint8, pin_memory=True)
        self.packs = [torch.empty(STEP * BLOCKS[0][2], dtype=torch.uint8, pin_memory=True) for _ in range(4)]


def experts(hub: Hub, pack: Path, layer: int, slots: list[Slot], sha: bool = True) -> list[str]:
    """All four cards of a layer side by side; the pack files are read once from front to back, some steps ahead of the comparison."""
    paths = [pack / f"L{layer:02d}r{r}.experts" for r in range(4)]
    sums, places, faults = [hashlib.sha256() for _ in paths], [0] * 4, []

    def packed(r: int, size: int, into: torch.Tensor) -> torch.Tensor:  # one thread a file: in order
        data = from_drive(paths[r], places[r], size, into)
        if sha:
            sums[r].update(memoryview(data.numpy()))
        places[r] += size
        return data

    def compared(what: str, e: int, published: Future[torch.Tensor], parts: list[Future[torch.Tensor]]) -> list[str]:
        return [f"{paths[r].name} {x}" for r, p in enumerate(parts) for x in expert_faults(what, r, p.result(), published.result(), e)]

    steps = [(what, f"model.llm.layers.{layer}.mlp.experts.{name}", one, e) for what, name, one in BLOCKS for e in range(0, EXPERTS, STEP)]
    waiting: deque = deque()
    pools = [ThreadPoolExecutor(1) for _ in paths]
    with ThreadPoolExecutor(len(slots)) as hub_pool:
        for i, (what, name, one, e) in enumerate(steps):
            if len(waiting) == len(slots):
                faults += compared(*waiting.popleft())
            slot = slots[i % len(slots)]
            waiting.append((what, e, hub_pool.submit(hub.bytes, name, e, e + STEP, slot.hub), [q.submit(packed, r, one * STEP, slot.packs[r]) for r, q in enumerate(pools)]))
        while waiting:
            faults += compared(*waiting.popleft())
    for r, path in enumerate(paths):
        pools[r].shutdown()
        if path.stat().st_size != places[r]:
            faults.append(f"{path.name}: {path.stat().st_size} bytes, its four blocks are {places[r]}")
        if sha and sums[r].hexdigest() != sum_beside(path):
            faults.append(f"{path.name}: not the sum beside it")
    return faults


def f16(x: np.ndarray) -> np.ndarray:
    return x.astype(np.float16)


def half_bits(b: torch.Tensor) -> torch.Tensor:
    """BF16 bits to the bits of the nearest FP16 number (halfway: the even one), in integers. sign 1, exponent 8 (bias 127), fraction 7 -> 1, 5 (bias 15), 10.
    From 2^-14 on every BF16 value is an FP16 value; below, FP16 counts in steps of 2^-24 and the value is (128 + fraction) * 2^(exponent - 134)."""
    b = b.view(torch.int16).int() & 0xFFFF
    sign, e, m = b & 0x8000, (b >> 7) & 0xFF, b & 0x7F
    if int(e.max()) > 142:
        raise ValueError("a value of 65536 or more: FP16 cannot hold it")
    normal = ((e - 112) << 10) | (m << 3)
    whole, k = 128 + m, (110 - e).clamp(max=12)  # steps = whole * 2^-k
    down = k.clamp(min=0)
    steps, rest, half = whole >> down, whole & ((1 << down) - 1), (1 << down) >> 1
    steps = steps + ((down > 0) & ((rest > half) | ((rest == half) & (steps & 1 == 1)))).int()
    small = torch.where(k < 0, whole << (-k).clamp(min=0), steps)
    return sign | torch.where(e >= 113, normal, torch.where(e == 0, torch.zeros_like(small), small))


@dataclass(frozen=True)
class Rows:
    """Rows (or columns) of a published BF16 matrix, wanted as FP16."""

    name: str
    index: list[int]
    columns: bool = False


Wanted = np.ndarray | list[Rows]  # FP32 values, or parts of FP16 matrices one under the other


def dense_wanted(hub: Hub, layer: int, r: int) -> dict[str, Wanted]:
    """The table of DESIGN.md 3.1, row for row, from the published values."""
    p, a = f"model.llm.layers.{layer}.", f"model.llm.layers.{layer}.attn."
    heads, keys = range(12 * r, 12 * r + 12), range(2 * r, 2 * r + 2)
    channels = [128 * h + i for h in keys for i in range(128)]
    glob = layer in GLOBAL

    def rows(name: str, each: int, which: range, columns: bool = False) -> Rows:
        return Rows(name, [each * h + i for h in which for i in range(each)], columns)

    wide = [rows(a + "wq_du.weight", 128, heads), rows(a + "gate_attn.weight", 128, heads), rows(a + "wr_du.weight", 16, heads), rows(a + "attn_sink_proj.weight", 1, heads)]
    for x in "kv":
        wide.append(rows(f"{a}w{x}_dv.weight", 128, keys))
        if glob:
            wide.append(rows(f"{a}{x}_sconv.weight_proj", 4, keys))

    def conv(name: str) -> np.ndarray:  # tap[lag] = weight[channel, 0, 3 - lag]
        w = hub.values(name)
        return np.stack([w[:, 0, 3 - lag] for lag in range(4)])

    norm = [f"{p}{x}_input_norm.weight" for x in "qkv"] if glob else [p + "attn_norm.weight"]
    out: dict[str, Wanted] = {
        "wide": wide,
        "out": [rows(a + "wo_ud.weight", 128, heads, columns=True)],
        "router": [rows(p + "mlp.gate.weight", 1, range(EXPERTS))],
        "router_bias": hub.values(p + "mlp.gate.bias"),
        "up_gs": hub.values(p + "mlp.experts.w13_weight_amax") / hub.values(p + "mlp.experts.w13_weight_outer_scale_denominator"),
        "down_gs": hub.values(p + "mlp.experts.w2_weight_amax") / hub.values(p + "mlp.experts.w2_weight_outer_scale_denominator"),
        "q_scale": hub.values(a + "q_l2_clip.scale")[heads],
        "r_scale": hub.values(a + "rel_l2_clip.scale")[heads],
        "rel_proj": hub.values(a + "rel_logits_proj.proj"),
        "attn_taps": conv(p + "attn_sconv.weight"),
        "mlp_taps": conv(p + "mlp_sconv.weight"),
        "mlp_query": hub.values(f"model.llm.attn_res.mlp_queries.{layer}"),
        "mlp_norm": hub.values(p + "mlp_norm.weight"),
        "attn_norm": np.stack([hub.values(n) for n in norm]),
    }
    for x in "kv":
        taps = hub.values(f"{a}{x}_sconv.static_w") if glob else conv(f"{a}{x}_sconv.weight")
        out[f"{x}_taps"] = taps[:, channels]
    if layer:
        out["attn_query"] = hub.values(f"model.llm.attn_res.attn_queries.{layer - 1}").reshape(-1, HIDDEN)
    return out


def matrix_faults(hub: Hub, have: torch.Tensor, want: list[Rows], step: int = 512) -> str:
    """An FP16 matrix of the pack against its parts, some rows at a time on the card; "" if every bit is right."""
    at = 0
    for part in want:
        source, index = hub.bits(part.name), torch.tensor(part.index)
        rows = len(source) if part.columns else len(index)
        if have.shape[1] != (len(index) if part.columns else source.shape[1]) or len(have) < at + rows:
            return f"{tuple(have.shape)} has no room for {part.name}"
        for i in range(0, rows, step):
            if part.columns:
                bits = half_bits(source[i : i + step].to(CARD).index_select(1, index.to(CARD)))
            else:
                bits = half_bits(source[index[i : i + step]].to(CARD))
            mine = have[at + i : at + i + len(bits)].view(torch.int16).to(CARD).int() & 0xFFFF
            if not torch.equal(mine, bits):
                wrong = (mine != bits).nonzero()
                y, x = wrong[0].tolist()
                return f"{len(wrong)} values differ in rows {at + i} to {at + i + len(bits) - 1} (from {part.name}), the first at row {at + i + y}, column {x}: {mine[y, x].item():#06x}, wanted {bits[y, x].item():#06x}"
        at += rows
    return "" if at == len(have) else f"{len(have)} rows, wanted {at}"


def compare(hub: Hub, path: Path, want: dict[str, Wanted]) -> list[str]:
    """Names, types, shapes and bits of a safetensors file of the pack, and its sum."""
    faults = []
    if hashlib.sha256(path.read_bytes()).hexdigest() != sum_beside(path):
        faults.append(f"{path.name}: not the sum beside it")
    with safe_open(path, "pt") as f:
        have = {k: f.get_tensor(k) for k in f.keys()}  # noqa: SIM118
    if have.keys() != want.keys():
        faults.append(f"{path.name}: names differ: {sorted(have.keys() ^ want.keys())}")
    for k in have.keys() & want.keys():
        h, w = have[k], want[k]
        if isinstance(w, list):
            if h.dtype != torch.float16 or h.ndim != 2:
                faults.append(f"{path.name} {k}: {h.dtype} {tuple(h.shape)}, wanted an FP16 matrix")
            elif fault := matrix_faults(hub, h, w):
                faults.append(f"{path.name} {k}: {fault}")
            continue
        h = h.numpy()
        if h.dtype != w.dtype or h.shape != w.shape:
            faults.append(f"{path.name} {k}: {h.dtype} {h.shape}, wanted {w.dtype} {w.shape}")
            continue
        bits = np.uint16 if h.dtype == np.float16 else np.uint32
        wrong = np.argwhere(np.ascontiguousarray(h).view(bits) != np.ascontiguousarray(w).view(bits))
        if len(wrong):
            at = tuple(int(i) for i in wrong[0])
            faults.append(f"{path.name} {k}: {len(wrong)} values differ, the first at {at}: {h[at]!r}, wanted {w[at]!r}")
    return faults


def embedding(hub: Hub, pack: Path) -> list[str]:
    """x / sqrt(mean(x^2) + 1e-6) * weight, FP64, over the whole width, then the nearest FP16."""
    x, w = hub.values("model.llm.embed.weight"), hub.values("model.llm.embed_norm.weight").astype(np.float64)
    want = np.empty(x.shape, np.float16)
    for i in range(0, len(x), 512):
        y = x[i : i + 512].astype(np.float64)
        want[i : i + 512] = y / np.sqrt(np.einsum("ij,ij->i", y, y)[:, None] / HIDDEN + 1e-6) * w
    return sum((compare(hub, pack / f"embed.r{r}", {"table": want[:, 1152 * r : 1152 * (r + 1)]}) for r in range(4)), [])


def head(hub: Hub, pack: Path) -> list[str]:
    whole = {"norm": hub.values("model.llm.norm.weight"), "output_query": hub.values("model.llm.attn_res.output_query")}
    return sum((compare(hub, pack / f"head.r{r}", {"head": [Rows("model.llm.unembed.weight", list(range(50256 * r, 50256 * (r + 1))))], **whole}) for r in range(4)), [])


def draft_wanted(hub: Hub, r: int) -> dict[str, Wanted]:
    """The table of DRAFT.md, row for row."""
    heads, keys = [128 * h + i for h in range(12 * r, 12 * r + 12) for i in range(128)], [128 * h + i for h in (2 * r, 2 * r + 1) for i in range(128)]
    inner = list(range(4608 * r, 4608 * r + 4608))
    out: dict[str, Wanted] = {}
    for i in range(5):
        a, m = f"layers.{i}.self_attn.", f"layers.{i}.mlp."
        out |= {
            f"D{i}.context": [Rows(a + "k_proj_ctx.weight", keys), Rows(a + "v_proj_ctx.weight", keys)],
            f"D{i}.wide": [Rows(a + "q_proj.weight", heads), Rows(a + "k_proj.weight", keys), Rows(a + "v_proj.weight", keys)],
            f"D{i}.out": [Rows(a + "o_proj.weight", heads, columns=True)],
            f"D{i}.gate_up": [Rows(m + "gate_proj.weight", inner), Rows(m + "up_proj.weight", inner)],
            f"D{i}.down": [Rows(m + "down_proj.weight", inner, columns=True)],
            f"D{i}.attn_norm": hub.values(f"layers.{i}.input_layernorm.weight"),
            f"D{i}.mlp_norm": hub.values(f"layers.{i}.post_attention_layernorm.weight"),
            f"D{i}.context_norm": hub.values(f"layers.{i}.dflare_norm.weight"),
            f"D{i}.q_norm": hub.values(a + "q_norm.weight"),
            f"D{i}.k_norm": hub.values(a + "k_norm.weight"),
            f"D{i}.context_k_norm": hub.values(a + "k_norm_ctx.weight"),
        }
    raw = hub.values("fuse_weight").astype(np.float64)
    e = np.exp(raw - raw.max(1, keepdims=True))
    mine = hub.values("model.llm.unembed.weight")[50256 * r : 50256 * (r + 1)].astype(np.float64)
    return out | {
        "fold": np.concatenate([mine[a : a + 4096] @ hub.values("markov_head.hidden_out.weight").astype(np.float64) for a in range(0, 50256, 4096)]).astype(np.float16),
        "fold_bias": (mine @ hub.values("markov_head.hidden_out.bias").astype(np.float64)).astype(np.float32),
        "w1": [Rows("markov_head.markov_w1.weight", list(range(201024)))],
        "rnn_step": [Rows("markov_head.rnn_proj.weight", list(range(512)), columns=True)],
        "rnn_given": [Rows("markov_head.rnn_proj.weight", list(range(512, 9728)), columns=True)],
        "rnn_bias": hub.values("markov_head.rnn_proj.bias"),
        "norm": hub.values("norm.weight"),
        "mask_embed": hub.values("mask_embed"),
        "markov_norm": hub.values("markov_head.dflare_norm.weight"),
        "shares": (e / e.sum(1, keepdims=True)).astype(np.float32),
    }


def draft(hub: Hub, pack: Path) -> list[str]:
    return sum((compare(hub, pack / f"draft.r{r}", draft_wanted(hub, r)) for r in range(4)), [])


def layers(text: str) -> list[int]:
    a, _, b = text.partition("-")
    return list(range(int(a), int(b or a) + 1))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("pack", type=Path)
    ap.add_argument("--layers", type=layers, default=[])
    ap.add_argument("--parts", type=lambda t: t.split(","), default=[])
    ap.add_argument("--hf", type=Path, default=HF)
    ap.add_argument("--wait", action="store_true", help="check a layer when its files are there, in whatever order they come")
    ap.add_argument("--no-sha", action="store_true", help="leave the sha256 of the experts' files to sums.py, which takes it of every file; the bytes are compared all the same")
    a = ap.parse_args()
    parts = {"embed": embedding, "head": head, "draft": draft}
    if not a.layers and not a.parts or set(a.parts) - parts.keys():
        ap.error("say what to check: --layers, --parts embed,head,draft")
    torch.set_num_threads(4)
    torch.cuda.set_per_process_memory_fraction(0.7 / 24)  # with the context under 1 GB
    hub, bad, done = Hub(a.hf), 0, 0
    slots = [Slot() for _ in range(AHEAD)] if a.layers else []

    def one(name: str, faults_of: Callable[[], list[str]]) -> None:
        nonlocal bad, done
        t = time.time()
        faults = faults_of()
        hub.forget()
        bad, done = bad + len(faults), done + 1
        line = f"{time.strftime('%H:%M:%SZ', time.gmtime())} {name} {'WRONG' if faults else 'RIGHT'} {time.time() - t:.1f} s"
        print("\n    ".join([line, *faults]), flush=True)

    for name in a.parts:
        one(name, lambda: parts[name](hub, a.pack))
    left = list(a.layers)
    while left:
        ready = [n for n in left if not a.wait or all((a.pack / f"L{n:02d}r{r}.{w}").exists() for r in range(4) for w in ("dense", "experts"))]
        for n in ready:
            one(f"layer {n} dense", lambda: sum((compare(hub, a.pack / f"L{n:02d}r{r}.dense", dense_wanted(hub, n, r)) for r in range(4)), []))
            one(f"layer {n} experts", lambda: experts(hub, a.pack, n, slots, not a.no_sha))
            left.remove(n)
        if not ready:
            time.sleep(10)
    print("end:", f"{bad} faults" if bad else f"everything asked for is right ({done} parts, four cards each)", flush=True)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
