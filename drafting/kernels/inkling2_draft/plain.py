# SPDX-License-Identifier: Apache-2.0
"""The drafter in plain torch and FP32: what the kernels beside this file are compared with, and the source of the acceptance figures.

READ from the Apache-2.0 server that CREDITS.md names, at 2e4c060: vllm/models/inkling2/sm70/dspark.py, sm70/ops/dspark.py, v1/worker/gpu/spec_decode/dspark/
prepare.py. No line of it is used here; its layout is:

- A block is the anchor (the newest token of the text, at place P, not yet run by the target) and seven mask rows at P + 1 .. P + 7. A mask row
  guesses the token of its own place. All eight see each other and the committed places before P: the last 1,024 of them in layers 0, 1, 3 and 4,
  every one in layer 2.
- A committed place is seen through the target's eight features there: `norm(sum_j share[i][j] f_j) * dflare_norm_i`, then the layer's k_proj_ctx
  and v_proj_ctx. The Markov head gets the same mix, with its own shares, of place P - 1.
- Seven steps: state 0 and the anchor at first, then the state and the token just guessed.

`N` blocks go through at once, a layer's weights at a time, so a whole text fits beside other people's programs on the 3090.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import torch
from safetensors import safe_open
from torch import Tensor

from models.inkling2 import shape as s
from models.inkling2.places import HF
from models.inkling2.reference.checkpoint import Checkpoint

LAYERS, BLOCK, DRAFTS, RANK = 5, s.ROWS, s.ROWS - 1, 256
SEES_ALL = 2  # the layer without a window
WINDOW = s.REACH
THETA = 1_000_000.0
AT_ONCE = 32  # blocks in one attention or one head product
ROWS_AT_ONCE = 8192  # of the head
CARD_BYTES = 2_600_000_000  # the shared 3090: above 3 GB with the driver's own 0.3 a program must hold the lock (COMMON.md)

Watch = Callable[[str, Tensor], None]


def _nobody(name: str, value: Tensor) -> None: ...


def norm(x: Tensor, weight: Tensor) -> Tensor:
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + s.EPS) * weight


def turns(places: Tensor) -> tuple[Tensor, Tensor]:
    """cos and sin [..., 64] of the places; the angle is an FP32 product, as in the maker's table."""
    rate = 1.0 / THETA ** (torch.arange(0, s.HEAD, 2, dtype=torch.float32, device=places.device) / s.HEAD)
    angle = places.float()[..., None] * rate
    return angle.cos(), angle.sin()


def rotate(x: Tensor, places: Tensor) -> Tensor:
    """`x` [N, rows, heads, 128], `places` [N, rows]: the first 64 numbers of a head turn with the last 64."""
    cos, sin = (t[..., None, :] for t in turns(places))
    a, b = x[..., :64], x[..., 64:]
    return torch.cat([a * cos - b * sin, b * cos + a * sin], -1)


@dataclass(frozen=True)
class Context:
    """What one layer sees of the committed places 0 .. T - 1."""

    k: Tensor  # [T, 8, 128], normed and turned
    v: Tensor  # [T, 8, 128]


@dataclass(frozen=True)
class Guess:
    tokens: Tensor  # [N, 7]
    share: Tensor  # [N, 7]: the guessed token's part of the drafter's own softmax at temperature 1


class Drafter:
    def __init__(self, device: torch.device, folder: Path = HF) -> None:
        self.device = device
        torch.cuda.set_per_process_memory_fraction(CARD_BYTES / torch.cuda.get_device_properties(device).total_memory, device)  # past it this program fails, not a neighbour's
        with safe_open(folder / "mtp.safetensors", "pt") as f:
            self.w = {k: f.get_tensor(k) for k in f.keys()}
        published = Checkpoint(folder)
        self.embed = published.tensor("model.llm.embed.weight")
        self.embed_norm = published.tensor("model.llm.embed_norm.weight")
        self.head = published.tensor("model.llm.unembed.weight")
        self.shares = self._get("fuse_weight").softmax(-1)  # [5 layers and the Markov head, 8 features]

    def _get(self, name: str) -> Tensor:
        return self.w[name].to(self.device).float()

    def mix(self, features: Tensor, i: int) -> Tensor:
        """[N, 8 features, H] to [N, H]; i = 5 is the Markov head."""
        weight = self._get(f"layers.{i}.dflare_norm.weight" if i < LAYERS else "markov_head.dflare_norm.weight")
        return norm(torch.einsum("nfh,f->nh", features.to(self.device).float(), self.shares[i]), weight)

    def context(self, features: Tensor, i: int, first: int = 0) -> Context:
        """`features` [T, 8, H] of places first, first + 1, ..."""
        k_proj, v_proj = (self._get(f"layers.{i}.self_attn.{x}_proj_ctx.weight") for x in "kv")
        k_norm = self._get(f"layers.{i}.self_attn.k_norm_ctx.weight")
        ks, vs = [], []
        for at in range(0, len(features), 512):
            c = self.mix(features[at : at + 512], i)
            places = torch.arange(first + at, first + at + len(c), device=self.device)
            ks.append(rotate(norm((c @ k_proj.T).view(1, len(c), s.KEY_HEADS, s.HEAD), k_norm), places[None])[0])
            vs.append((c @ v_proj.T).view(len(c), s.KEY_HEADS, s.HEAD))
        return Context(torch.cat(ks), torch.cat(vs))

    def start(self, anchors: Tensor) -> Tensor:
        x = self._get("mask_embed").expand(len(anchors), BLOCK, -1).clone()
        x[:, 0] = norm(self.embed[anchors.cpu()].to(self.device).float(), self.embed_norm.to(self.device).float())
        return x

    def attend(self, x: Tensor, place: Tensor, context: Context, i: int, watch: Watch = _nobody) -> Tensor:
        """`x` [N, 8, H] after the norm, `place` [N] of the anchors; the committed places before an anchor are its context."""
        w = {n: self._get(f"layers.{i}.self_attn.{n}.weight") for n in ("q_proj", "k_proj", "v_proj", "o_proj", "q_norm", "k_norm")}
        rows = place[:, None] + torch.arange(BLOCK, device=self.device)
        n = len(x)
        q = rotate(norm((x @ w["q_proj"].T).view(n, BLOCK, s.HEADS, s.HEAD), w["q_norm"]), rows)
        k = rotate(norm((x @ w["k_proj"].T).view(n, BLOCK, s.KEY_HEADS, s.HEAD), w["k_norm"]), rows)
        v = (x @ w["v_proj"].T).view(n, BLOCK, s.KEY_HEADS, s.HEAD)
        q = q.view(n, BLOCK, s.KEY_HEADS, s.HEADS // s.KEY_HEADS, s.HEAD)
        there = torch.arange(len(context.k), device=self.device)
        seen = there < place[:, None]
        if i != SEES_ALL:
            seen &= there >= place[:, None] - WINDOW
        far = torch.einsum("nbhqd,thd->nbhqt", q, context.k).masked_fill(~seen[:, None, None, None], -torch.inf)
        near = torch.einsum("nbhqd,nchd->nbhqc", q, k)
        a = (torch.cat([far, near], -1) / s.HEAD**0.5).softmax(-1)
        out = torch.einsum("nbhqt,thd->nbhqd", a[..., : len(there)], context.v) + torch.einsum("nbhqc,nchd->nbhqd", a[..., len(there) :], v)
        out = out.reshape(n, BLOCK, -1)
        for name, value in (("q", q), ("k", k), ("v", v), ("attended", out)):
            watch(f"L{i}.{name}", value)
        return out @ w["o_proj"].T

    def mlp(self, x: Tensor, i: int) -> Tensor:
        gate, up, down = (self._get(f"layers.{i}.mlp.{n}_proj.weight") for n in ("gate", "up", "down"))
        return (torch.nn.functional.silu(x @ gate.T) * (x @ up.T)) @ down.T

    def layer(self, state: Tensor, place: Tensor, context: Context, i: int, watch: Watch = _nobody) -> Tensor:
        x = norm(state, self._get(f"layers.{i}.input_layernorm.weight"))
        watch(f"L{i}.x_attention", x)
        state = state + torch.cat([self.attend(x[a : a + AT_ONCE], place[a : a + AT_ONCE], context, i, watch) for a in range(0, len(x), AT_ONCE)])
        watch(f"L{i}.after_attention", state)
        x = norm(state, self._get(f"layers.{i}.post_attention_layernorm.weight"))
        watch(f"L{i}.x_mlp", x)
        state = state + self.mlp(x, i)
        watch(f"L{i}.after_mlp", state)
        return state

    def block(self, anchors: Tensor, place: Tensor, contexts: list[Context], watch: Watch = _nobody) -> Tensor:
        """The seven mask rows after the last norm, [N, 7, H]."""
        anchors, place = anchors.to(self.device), place.to(self.device)
        state = self.start(anchors)
        for i in range(LAYERS):
            state = self.layer(state, place, contexts[i], i, watch)
        hidden = norm(state, self._get("norm.weight"))[:, 1:]
        watch("hidden", hidden)
        return hidden

    def fold(self) -> tuple[Tensor, Tensor]:
        """The head times hidden_out: what a step's 256 numbers add to the logits, [V, 256] and [V]."""
        out, bias = self._get("markov_head.hidden_out.weight").double(), self._get("markov_head.hidden_out.bias").double()
        weight, extra = [], []
        for a in range(0, s.VOCAB, ROWS_AT_ONCE):
            rows = self.head[a : a + ROWS_AT_ONCE].to(self.device).double()
            weight.append((rows @ out).float())
            extra.append((rows @ bias).float())
        return torch.cat(weight), torch.cat(extra)

    def steps(self, hidden: Tensor, f_rnn: Tensor, anchors: Tensor, watch: Watch = _nobody) -> Guess:
        """Greedy guesses. `hidden` [N, 7, H], `f_rnn` [N, H]: `mix(features of place P - 1, 5)`."""
        n = len(hidden)
        proj, bias = self._get("markov_head.rnn_proj.weight"), self._get("markov_head.rnn_proj.bias")
        table = self.w["markov_head.markov_w1.weight"]
        fold, fold_bias = self.fold()
        given = torch.cat([hidden, f_rnn[:, None].expand_as(hidden)], -1) @ proj[:, 2 * RANK :].T + bias  # [N, 7, 768]
        watch("given", given)
        state, previous = torch.zeros(n, RANK, device=self.device), anchors
        states, latents = [], []
        tokens = torch.empty(n, DRAFTS, dtype=torch.long, device=self.device)
        share = torch.empty(n, DRAFTS, device=self.device)
        head = self.head.to(self.device)  # BF16; FP32 a few rows at a time
        for i in range(DRAFTS):
            last = table[previous.cpu()].to(self.device).float()
            gate, new, out = (torch.cat([state, last], -1) @ proj[:, : 2 * RANK].T + given[:, i]).split(RANK, -1)
            state = torch.sigmoid(gate) * state + (1 - torch.sigmoid(gate)) * torch.tanh(new)
            latent = torch.tanh(out)
            states.append(state)
            latents.append(latent)
            for a in range(0, n, AT_ONCE):
                h = hidden[a : a + AT_ONCE, i]
                base = torch.cat([h @ head[r : r + ROWS_AT_ONCE].float().T for r in range(0, s.VOCAB, ROWS_AT_ONCE)], -1)
                logits = s.LOGIT_CAP * torch.tanh((base + latent[a : a + AT_ONCE] @ fold.T + fold_bias) / s.LOGIT_CAP)
                p = logits[:, : s.TOKENS].softmax(-1)
                share[a : a + AT_ONCE, i], tokens[a : a + AT_ONCE, i] = p.max(-1)
                watch(f"logits{i}", logits)
            previous = tokens[:, i]
        watch("states", torch.stack(states, 1))
        watch("latents", torch.stack(latents, 1))
        return Guess(tokens, share)


def guesses(drafter: Drafter, tokens: Tensor, features: Tensor, places: Tensor) -> Guess:
    """For every place P in `places` (P >= 1) of one text: the seven guesses for P + 1 .. P + 7 when token P has just been chosen."""
    contexts = [drafter.context(features, i) for i in range(LAYERS)]
    anchors = tokens[places].to(drafter.device)
    hidden = drafter.block(anchors, places, contexts)
    return drafter.steps(hidden, drafter.mix(features[places - 1], LAYERS), anchors)
