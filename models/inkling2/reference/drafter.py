# SPDX-License-Identifier: Apache-2.0
"""The drafter in FP32 at every place of a text, on the features the reference run left: what it guesses, how sure it is, how often the target agrees.

    $PY -m models.inkling2.reference.drafter chat code opinion

READ in vLLM main, vllm/models/inkling2/nvidia/dspark.py, and in the server that CREDITS.md names, at 2e4c060, vllm/models/inkling2/sm70/dspark.py, sm70/ops/dspark.py and
v1/worker/gpu/spec_decode/dspark/{speculator,prepare}.py, all Apache-2.0. Their modules need their engine and its compiled kernels, so what they do is
written here again in plain torch, in their order:

- A block stands at place P. Its row 0 is the anchor: the text's token of place P, chosen by the target and not yet run by it, as the target's normed
  embedding. Rows 1 to 7 are the learned mask, at places P + 1 to P + 7; row j guesses the token of its own place.
- What the target has run (places 0 to P - 1) is seen through its eight features there. Each layer mixes them with its own shares, norms the mix and
  makes keys and values of it. Layers 0, 1, 3, 4 see the last 1,024 of these places, layer 2 all; every layer sees all eight rows of the block.
- Seven steps make the tokens one after the other: a small recurrent state takes in the token before, row j and the mix of place P - 1, and what it says
  is added to row j before the target's own head reads it. The state starts at zero, the first token before is the anchor.

`draft.all.safetensors` has the guesses at every place, `draft.w{first}.safetensors` every value of the 16 blocks that stand in a window; the golden README
names them. DRAFTER.md gets the figures.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import torch
from safetensors import safe_open
from safetensors.torch import load_file

from models.inkling2.places import whole

from .. import shape as s
from . import card
from .checkpoint import MODEL, Checkpoint, NotHere

# The CPU tests use the counting and scoring functions without the optional
# Transformers reference environment. Only the full comparison loads it.
if TYPE_CHECKING:
    from .texts import Text

ROOM = 3  # GB of the card
LAYERS, BLOCK, GUESSES, STATE = 5, s.ROWS, s.ROWS - 1, 256
SEES_ALL = 2  # the one layer without a window
THETA = 1e6
BLOCKS, SCORE_BYTES = 16, 64 << 20  # in one attention and MLP: so many blocks, or fewer where their scores would take more than this
HEAD_ROWS, ROWS = 8192, 2048  # rows of the head, and rows it reads, in one product
BEST = 5
FP32 = torch.float32
Columns = dict[str, torch.Tensor]


class Weights:
    """`mtp.safetensors`: a tensor by its name, in FP32 on the card."""

    def __init__(self, folder: Path, device: torch.device) -> None:
        file = folder / "mtp.safetensors"
        if not whole(file):
            raise NotHere(f"{file} is not whole yet")
        self.file, self.device = safe_open(file, "pt"), device

    def __call__(self, name: str) -> torch.Tensor:
        return self.file.get_tensor(name).to(self.device, FP32)


class Notes:
    """The values of the blocks that stand in a window."""

    def __init__(self, blocks: torch.Tensor) -> None:
        self.blocks = blocks  # their numbers, rising
        self.parts: dict[str, list[torch.Tensor]] = defaultdict(list)

    def add(self, first: int, **values: torch.Tensor) -> None:
        """`values`: a row of the first dimension is a block; the first of them is block number `first`."""
        for name, x in values.items():
            here = self.blocks[(self.blocks >= first) & (self.blocks < first + len(x))] - first
            self.parts[name].append(x[here.to(x.device)].cpu())

    def result(self) -> Columns:
        return {k.replace("__", "."): torch.cat(v) for k, v in self.parts.items()}


@dataclass(frozen=True)
class Seen:
    """What one layer sees of the places the target has run, [places, 8 key heads, 128] each."""

    k: torch.Tensor
    v: torch.Tensor


@dataclass(frozen=True)
class Guesses:
    """Of every block, a row a step."""

    pick: torch.Tensor  # [blocks, 7]
    sure: torch.Tensor  # [blocks, 7]: the pick's chance in the drafter's own softmax over the tokens that exist, at temperature 1
    token: torch.Tensor  # [blocks, 7, 5]: the five best
    logit: torch.Tensor  # [blocks, 7, 5]: after the cap


def rms(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return x / (x.square().mean(dim=-1, keepdim=True) + s.EPS).sqrt() * weight


def turned(x: torch.Tensor, place: torch.Tensor) -> torch.Tensor:
    """The rotary position: `x` [..., heads, 128] at `place` [...]. The angles are FP32 products, as the table of their engine is made."""
    rate = 1.0 / (THETA ** (torch.arange(0, s.HEAD, 2, dtype=FP32, device=x.device) / s.HEAD))
    angle = place.to(FP32)[..., None, None] * rate
    a, b = x.chunk(2, dim=-1)
    return torch.cat([a * angle.cos() - b * angle.sin(), b * angle.cos() + a * angle.sin()], dim=-1)


class Drafter:
    def __init__(self, ckpt: Checkpoint, device: torch.device) -> None:
        self.w = Weights(ckpt.folder, device)
        self.ckpt, self.device = ckpt, device
        self.share = self.w("fuse_weight").softmax(dim=-1)  # a row a layer, the last one the recurrent part's; a column a feature
        self.head = ckpt.tensor("model.llm.unembed.weight")[: s.TOKENS]

    def mix(self, feature: torch.Tensor, row: int) -> torch.Tensor:
        """`feature` [8, places, hidden] to [places, hidden]."""
        weight = self.w(f"layers.{row}.dflare_norm.weight" if row < LAYERS else "markov_head.dflare_norm.weight")
        out = [rms(torch.tensordot(self.share[row], f.to(self.device, FP32), dims=1), weight) for f in feature.split(512, dim=1)]
        return torch.cat(out)

    def seen(self, feature: torch.Tensor, layer: int) -> Seen:
        own = f"layers.{layer}.self_attn"
        x, place = self.mix(feature, layer), torch.arange(feature.shape[1], device=self.device)
        k = (x @ self.w(f"{own}.k_proj_ctx.weight").T).unflatten(-1, (s.KEY_HEADS, s.HEAD))
        v = (x @ self.w(f"{own}.v_proj_ctx.weight").T).unflatten(-1, (s.KEY_HEADS, s.HEAD))
        return Seen(turned(rms(k, self.w(f"{own}.k_norm_ctx.weight")), place), v)

    def attention(self, layer: int, x: torch.Tensor, place: torch.Tensor, seen: Seen, w: Columns) -> Columns:
        """`x` [blocks, 8, hidden] after the norm; `place` [blocks] where they stand."""
        rows = place[:, None] + torch.arange(BLOCK, device=self.device)
        q = turned(rms((x @ w["q_proj"].T).unflatten(-1, (s.HEADS, s.HEAD)), w["q_norm"]), rows)
        k = turned(rms((x @ w["k_proj"].T).unflatten(-1, (s.KEY_HEADS, s.HEAD)), w["k_norm"]), rows)
        v = (x @ w["v_proj"].T).unflatten(-1, (s.KEY_HEADS, s.HEAD))
        first = 0 if layer == SEES_ALL else max(0, int(place[0]) - s.REACH)
        old = torch.arange(first, int(place[-1]), device=self.device)  # every place that one of these blocks sees
        hidden = old >= place[:, None]
        if layer != SEES_ALL:
            hidden |= old < place[:, None] - s.REACH
        # Six query heads share a key head: [blocks, 8 key heads, 8 rows x 6 query heads, 128].
        ask = q.unflatten(2, (s.KEY_HEADS, -1)).permute(0, 2, 1, 3, 4).flatten(2, 3)
        far = torch.einsum("bhqd,phd->bhqp", ask, seen.k[old]).masked_fill(hidden[:, None, None], -torch.inf)
        near = torch.einsum("bhqd,bkhd->bhqk", ask, k)
        share = (torch.cat([far, near], dim=-1) / s.HEAD**0.5).softmax(dim=-1)
        got = torch.einsum("bhqp,phd->bhqd", share[..., : len(old)], seen.v[old]) + torch.einsum("bhqk,bkhd->bhqd", share[..., len(old) :], v)
        att = got.unflatten(2, (BLOCK, -1)).permute(0, 2, 1, 3, 4).flatten(2, 3)
        return {"q": q, "k": k, "v": v, "att": att, "att_out": att.flatten(2) @ w["o_proj"].T}

    def layer(self, i: int, state: torch.Tensor, place: torch.Tensor, seen: Seen, notes: Notes) -> torch.Tensor:
        """`state` [blocks, 8, hidden] in host memory, in and out."""
        own = f"layers.{i}"
        att = {n: self.w(f"{own}.self_attn.{n}.weight") for n in ("q_proj", "k_proj", "v_proj", "o_proj", "q_norm", "k_norm")}
        gate, up, down = (self.w(f"{own}.mlp.{n}_proj.weight") for n in ("gate", "up", "down"))
        before, between = self.w(f"{own}.input_layernorm.weight"), self.w(f"{own}.post_attention_layernorm.weight")
        out, at = torch.empty_like(state), 0
        while at < len(state):
            keys = (int(place[at]) if i == SEES_ALL else s.REACH) + BLOCKS + BLOCK
            here = slice(at, at + min(BLOCKS, max(1, SCORE_BYTES // (BLOCK * s.HEADS * keys * 4))))
            x = state[here].to(self.device)
            got = self.attention(i, rms(x, before), place[here].to(self.device), seen, att)
            mid = x + got["att_out"]
            y = rms(mid, between)
            mlp = (torch.nn.functional.silu(y @ gate.T) * (y @ up.T)) @ down.T
            notes.add(at, **{f"D{i}__{n}": v for n, v in ({"x": x} | got | {"mid": mid, "mlp_out": mlp}).items()})
            out[here] = (mid + mlp).cpu()
            at = here.stop
        return out

    def rows(self, anchor: torch.Tensor, place: torch.Tensor, seen: list[Seen], notes: Notes) -> torch.Tensor:
        """The blocks through the five layers and the last norm: the seven rows that guess, [blocks, 7, hidden], in host memory."""
        from . import maker

        state = self.w("mask_embed").cpu().expand(len(anchor), BLOCK, -1).clone()
        state[:, 0] = maker.embed(self.ckpt, maker.text_config(self.ckpt), anchor, FP32)
        for i in range(LAYERS):
            state = self.layer(i, state, place, seen[i], notes)
        weight = self.w("norm.weight")
        end = torch.cat([rms(x.to(self.device), weight).cpu() for x in state.split(512)])
        notes.add(0, hidden=end)
        return end[:, 1:]

    def read_head(self, x: torch.Tensor, keep: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """The target's head and its cap over `x` [rows, hidden]: the five best tokens and logits, the log of the sum of all exponentials, and for the
        rows `keep` every logit."""
        best = torch.full((len(x), BEST), -torch.inf, device=self.device)
        token = torch.zeros(len(x), BEST, dtype=torch.long, device=self.device)
        total = torch.full((len(x),), -torch.inf, dtype=torch.float64, device=self.device)
        whole = torch.empty(len(keep), s.TOKENS)
        for first in range(0, s.TOKENS, HEAD_ROWS):
            head = self.head[first : first + HEAD_ROWS].to(self.device).to(FP32)

            def read(rows: torch.Tensor) -> torch.Tensor:
                return s.LOGIT_CAP * torch.tanh(rows @ head.T / s.LOGIT_CAP)

            for at in range(0, len(x), ROWS):
                here = slice(at, at + ROWS)
                logit = read(x[here])
                total[here] = torch.logaddexp(total[here], logit.double().logsumexp(dim=1))
                top = logit.topk(BEST, dim=1)
                best[here], order = torch.cat([best[here], top.values], dim=1).topk(BEST, dim=1)
                token[here] = torch.cat([token[here], top.indices + first], dim=1).gather(1, order)
            whole[:, first : first + HEAD_ROWS] = read(x[keep.to(self.device)]).cpu()
        return token, best, total, whole

    def steps(self, hidden: torch.Tensor, last: torch.Tensor, anchor: torch.Tensor, notes: Notes) -> Guesses:
        """The seven tokens of each block, the best one each time. `hidden` [blocks, 7, hidden], `last` [blocks, hidden]: the mix of place P - 1."""
        proj, bias = self.w("markov_head.rnn_proj.weight"), self.w("markov_head.rnn_proj.bias")
        up, up_bias = self.w("markov_head.hidden_out.weight"), self.w("markov_head.hidden_out.bias")
        table = self.w.file.get_tensor("markov_head.markov_w1.weight")
        state, before, out = torch.zeros(len(anchor), STATE, device=self.device), anchor, []
        notes.add(0, f_rnn=last)
        for j in range(GUESSES):
            row = hidden[:, j].to(self.device)
            prev = table[before.cpu()].to(self.device, FP32)
            gate, candidate, output = (torch.cat([state, prev, row, last], dim=1) @ proj.T + bias).chunk(3, dim=1)
            keep = torch.sigmoid(gate)
            state = keep * state + (1 - keep) * torch.tanh(candidate)
            latent = torch.tanh(output)
            added = latent @ up.T + up_bias
            token, logit, total, whole = self.read_head(row + added, notes.blocks)
            base_token, base_logit, _, _ = self.read_head(row[notes.blocks.to(self.device)], notes.blocks[:0])
            before = token[:, 0]
            out.append((before, (logit[:, 0].double() - total).exp().to(FP32), token, logit))
            notes.add(0, state=state[:, None], latent=latent[:, None])
            notes.parts["logit"].append(whole[:, None])
            notes.parts["base_token"].append(base_token[:, None].cpu())
            notes.parts["base_logit"].append(base_logit[:, None].cpu())
        for name in ("state", "latent", "logit", "base_token", "base_logit"):  # a step a part so far, now [blocks, 7, ..]
            notes.parts[name] = [torch.cat(notes.parts[name], dim=1)]
        pick, sure, token, logit = (torch.stack(x, dim=1).cpu() for x in zip(*out))
        return Guesses(pick, sure, token, logit)


def judged(tokens: torch.Tensor, best: torch.Tensor, place: torch.Tensor, pick: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Which guesses can be judged, and which of these are right, [blocks, 7] each.

    `best[p]` is the target's best token after the text's places 0 to p. Guess j (from 1) of a block at P can be judged when the text went on with guesses
    1 to j - 1 and each of them was the target's best token: then `best[P + j - 1]` is what the target would say here. It is right when it is that token."""
    asked, right = torch.zeros_like(pick, dtype=torch.bool), torch.zeros_like(pick, dtype=torch.bool)
    alive = torch.ones(len(pick), dtype=torch.bool)
    for j in range(pick.shape[1]):
        at = place + j
        alive = alive & (at < len(tokens))
        asked[:, j] = alive
        at = at.clamp_max(len(tokens) - 1)
        right[:, j] = alive & (pick[:, j] == best[at])
        goes_on = at + 1 < len(tokens)
        alive = right[:, j] & goes_on & (tokens[(at + 1).clamp_max(len(tokens) - 1)] == pick[:, j])
    return asked, right


@dataclass(frozen=True)
class Everywhere:
    """A block at every place of a text; block b stands at place b + 1, because at least one place must have been run."""

    place: torch.Tensor
    guesses: Guesses
    seen: list[Seen]  # a layer
    mixed: list[torch.Tensor]  # a layer, and last the recurrent part's: [rows, hidden]


def everywhere(drafter: Drafter, feature: torch.Tensor, tokens: torch.Tensor, notes: Notes) -> Everywhere:
    place = torch.arange(1, len(tokens))
    seen = [drafter.seen(feature, i) for i in range(LAYERS)]
    mixed = [drafter.mix(feature, i) for i in range(LAYERS + 1)]
    guesses = drafter.steps(drafter.rows(tokens[place], place, seen, notes), mixed[LAYERS][place - 1], tokens[place], notes)
    return Everywhere(place, guesses, seen, mixed)


def one_text(drafter: Drafter, text: Text, folder: Path) -> Columns:
    from .run import save_file

    feature = load_file(folder / "features.safetensors")["feature"]
    end = load_file(folder / "end.safetensors")
    tokens, best = end["tokens"].long(), end["top5_token"][:, 0].long()
    if tokens.tolist() != text.tokens or feature.shape[1] != len(tokens):
        raise ValueError(f"{text.name}: the features are of another text")
    kept = [slice(a - 1, b - 1) for a, b in text.windows]
    notes = Notes(torch.tensor(sorted({b for w in kept for b in range(w.start, w.stop)}), dtype=torch.long))
    run = everywhere(drafter, feature, tokens, notes)
    place, guesses = run.place, run.guesses
    asked, right = judged(tokens, best, place, guesses.pick)
    out = {"place": place, "pick": guesses.pick, "sure": guesses.sure, "top5_token": guesses.token, "top5_logit": guesses.logit, "judged": asked, "right": right}
    context = {f"D{i}.{n}_ctx": v.cpu().contiguous() for i, x in enumerate(run.seen) for n, v in (("k", x.k), ("v", x.v))}
    save_file({k: v.contiguous() for k, v in out.items()} | context, folder / "draft.all.safetensors")
    every = notes.result()
    for (a, b), w in zip(text.windows, kept):
        at = torch.searchsorted(notes.blocks, torch.arange(w.start, w.stop))
        mine = {k: v[at].contiguous() for k, v in every.items()} | {k: v[w].contiguous() for k, v in out.items()}
        mine |= {f"D{i}.mix": run.mixed[i][a:b].cpu().contiguous() for i in range(LAYERS)}
        save_file(mine | {"anchor": tokens[place][w].contiguous()}, folder / f"draft.w{a:05d}.safetensors")
    return out


def main() -> int:
    from .run import say
    from .texts import load

    ask = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ask.add_argument("texts", nargs="+")
    ask.add_argument("--golden", type=Path, required=True, help="the folder run.py wrote, with texts/")
    args = ask.parse_args()
    device = card.take(ROOM)
    with torch.no_grad():
        drafter = Drafter(Checkpoint(MODEL), device)
        for name in args.texts:
            text = load(Path(name) if name.endswith(".json") else args.golden / "texts" / f"{name}.json")
            out = one_text(drafter, text, args.golden / text.name)
            rate = [f"{int(r)} of {int(n)}" for r, n in zip(out["right"].sum(0), out["judged"].sum(0))]
            say(f"{text.name}: guess 1 to 7 right where it can be judged: {', '.join(rate)}; card {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
