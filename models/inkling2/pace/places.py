# SPDX-License-Identifier: Apache-2.0
"""What the target and its drafter say at every place of a text, from the reference's own numbers: the food of the simulator beside this file.

    python -m models.inkling2.pace.places --golden DIR --hidden FILE --model DIR --text code --out FILE [--part 0/4]

A block stands at place P (its anchor is the text's token there) and guesses the tokens of P + 1 .. P + 7. Here every step is given the text's own tokens before it, so all of it
belongs to the text as it stands: `q` is the drafter's distribution for the place, `p` the target's at temperature 1. Kept are the best of both with their chances, and those sums over
all 200,058 tokens that decide how often a guess can stand:

- `overlap[t]`: sum of min(p, q at draft temperature t): the most any rule can keep of ONE guess, and what the rule of speculative sampling keeps;
- `same`: how often two races with the same noise are won by the same token (the rule of sampling.py when the drafter draws with the target's noise);
- `pair[t]`: two guesses for one place, the drafter's best and one drawn from the rest: p(best) + sum over the others of min(p, q / (1 - q(best))).

`--check` lets the steps run on the drafter's own best tokens instead and compares them with the reference's picks: the arithmetic here is right when they agree."""
from __future__ import annotations

import argparse
import json
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from torch import Tensor

from models.inkling2 import shape as s

STEPS, STATE, KEEP, BLOCKS = s.ROWS - 1, 256, 48, 32
TEMPERATURES = (0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 1.0, 1.1, 1.2, 1.35, 1.5)


@dataclass(frozen=True)
class Heads:
    """The target's head and the drafter's recurrent part, FP32."""

    head: Tensor  # [tokens, hidden]
    proj: Tensor
    bias: Tensor
    up: Tensor
    up_bias: Tensor
    table: Tensor

    @classmethod
    def read(cls, model: Path, device: torch.device) -> Heads:
        where = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]
        name = "model.llm.unembed.weight"
        with safe_open(model / where[name], "pt") as f:
            head = f.get_slice(name)[: s.TOKENS].to(device).float()
        with safe_open(model / "mtp.safetensors", "pt") as f:
            parts = (f.get_tensor(f"markov_head.{n}").to(device).float() for n in ("rnn_proj.weight", "rnn_proj.bias", "hidden_out.weight", "hidden_out.bias", "markov_w1.weight"))
            return cls(head, *parts)

    def logits(self, x: Tensor) -> Tensor:
        return s.LOGIT_CAP * torch.tanh(x.float() @ self.head.T / s.LOGIT_CAP)

    def step(self, state: Tensor, before: Tensor, row: Tensor, last: Tensor) -> tuple[Tensor, Tensor]:
        """The state after taking in the token `before`, and the row that goes to the head."""
        gate, candidate, out = (torch.cat([state, self.table[before], row, last], 1) @ self.proj.T + self.bias).chunk(3, 1)
        keep = torch.sigmoid(gate)
        return keep * state + (1 - keep) * torch.tanh(candidate), row + torch.tanh(out) @ self.up.T + self.up_bias


def same_winner(p: Tensor, q: Tensor) -> Tensor:
    """[N, V] twice: the chance that argmax(log p + g) = argmax(log q + g) for one Gumbel noise g. For token x it is 1 / sum_y max(p_y / p_x, q_y / q_x); where q_y / p_y is above
    x's the second is the larger, elsewhere the first, so one order of the ratios serves all x."""
    p, q = p.double(), q.double()
    order = (q / p.clamp_min(1e-300)).argsort(1, descending=True)
    p, q = p.gather(1, order), q.gather(1, order)
    above = q.cumsum(1) - q
    below = p.flip(1).cumsum(1).flip(1)
    alive = (p > 0) & (q > 0)
    return torch.where(alive, 1.0 / (above / q.clamp_min(1e-300) + below / p.clamp_min(1e-300)), 0.0).sum(1)


def overlap(p: Tensor, q: Tensor) -> Tensor:
    return torch.minimum(p, q).sum(1)


def pair(p: Tensor, q: Tensor) -> Tensor:
    """One guess is q's best token, the other is drawn from the rest of q."""
    top, at = q.max(1, keepdim=True)
    rest = (q / (1 - top).clamp_min(1e-9)).scatter(1, at, 0.0)
    return p.gather(1, at)[:, 0] + torch.minimum(p, rest).sum(1)


@dataclass(frozen=True)
class Text:
    tokens: Tensor
    x: Tensor  # [rows, hidden]: the target's final rows
    rows: Tensor  # [blocks, 7, hidden]: the drafter's
    last: Tensor  # [blocks, hidden]

    @classmethod
    def read(cls, golden: Path, hidden: Path, device: torch.device) -> Text:
        with safe_open(golden / "end.safetensors", "pt") as f:
            tokens, x = f.get_tensor("tokens").long().to(device), f.get_tensor("x_end").to(device)
        h = torch.load(hidden, weights_only=True)
        if len(h["rows"]) != len(tokens) - 1:
            raise ValueError(f"{len(h['rows'])} blocks for {len(tokens)} tokens")
        return cls(tokens, x, h["rows"].to(device), h["last"].to(device))


def walk(t: Text, heads: Heads, first: int, end: int, free: bool) -> Iterator[tuple[Tensor, int, Tensor, Tensor]]:
    """(places of the blocks, step, the rows of the target that judge it, the drafter's logits); `free`: the steps run on the drafter's own best tokens."""
    for at in range(first, end, BLOCKS):
        place = torch.arange(at, min(at + BLOCKS, end), device=t.tokens.device) + 1
        state, before = torch.zeros(len(place), STATE, device=place.device), t.tokens[place]
        for j in range(STEPS):
            state, row = heads.step(state, before, t.rows[place - 1, j].float(), t.last[place - 1].float())
            logit = heads.logits(row)
            judge = place + j  # the row that chooses the token of place + j + 1
            yield place, j, judge, logit
            before = logit.argmax(1) if free else t.tokens[(judge + 1).clamp_max(len(t.tokens) - 1)]


def make(t: Text, heads: Heads, first: int, end: int) -> dict[str, Tensor]:
    n, rows = end - first, len(t.tokens)
    f32 = {"dtype": torch.float32, "device": t.tokens.device}
    out = {"place": torch.arange(first, end) + 1, "temperature": torch.tensor(TEMPERATURES), "tokens": t.tokens.int()}
    out |= {k: torch.zeros(n, STEPS, KEEP, dtype=torch.int32, device=t.tokens.device) for k in ("guess", "want")}
    out |= {k: torch.full((n, STEPS, KEEP), -torch.inf, **f32) for k in ("guess_q", "guess_p", "want_p", "want_q")}
    out |= {k: torch.full((n, STEPS, len(TEMPERATURES)), torch.nan, **f32) for k in ("overlap", "pair", "log_sum")}
    out |= {k: torch.full((n, STEPS), torch.nan, **f32) for k in ("same", "same_cool", "text_p", "text_q")}
    known: dict[int, Tensor] = {}  # log p of the rows of the target in use
    for place, j, judge, logit in walk(t, heads, first, end, False):
        if j == 0:
            known = {r: v for r, v in known.items() if r >= int(place[0])}
            need = [r for r in range(int(place[0]), min(int(place[-1]) + STEPS, rows)) if r not in known]
            known |= dict(zip(need, heads.logits(t.x[need]).log_softmax(1)))
        ok = judge < rows
        b, r = (place[ok] - 1 - first), judge[ok]
        if not len(b):
            continue
        lp, lq = torch.stack([known[int(i)] for i in r]), logit[ok].log_softmax(1)
        p = lp.exp()
        for name, own, other in (("guess", lq, lp), ("want", lp, lq)):
            best, token = own.topk(KEEP, 1)
            out[name][b, j] = token.int()
            out[f"{name}_{'q' if name == 'guess' else 'p'}"][b, j] = best
            out[f"{name}_{'p' if name == 'guess' else 'q'}"][b, j] = other.gather(1, token)
        for i, temperature in enumerate(TEMPERATURES):
            total = (lq / temperature).logsumexp(1, keepdim=True)
            q = (lq / temperature - total).exp()
            out["log_sum"][b, j, i], out["overlap"][b, j, i], out["pair"][b, j, i] = total[:, 0], overlap(p, q), pair(p, q)
            if temperature in (0.8, 1.0):
                out["same" if temperature == 1.0 else "same_cool"][b, j] = same_winner(p, q).float()
        follows = r + 1 < rows
        token = t.tokens[r[follows] + 1][:, None]
        out["text_p"][b[follows], j], out["text_q"][b[follows], j] = lp[follows].gather(1, token)[:, 0], lq[follows].gather(1, token)[:, 0]
    return out


def check(t: Text, heads: Heads, golden: Path, first: int, end: int) -> str:
    with safe_open(golden / "draft.all.safetensors", "pt") as f:
        pick, sure = f.get_slice("pick")[first:end].to(t.tokens.device), f.get_slice("sure")[first:end].to(t.tokens.device)
    other, far = 0, 0.0
    for place, j, _, logit in walk(t, heads, first, end, True):
        chance, token = logit.softmax(1).max(1)
        b = place - 1 - first
        other += int((token != pick[b, j]).sum())
        far = max(far, float((chance - sure[b, j]).abs()[token == pick[b, j]].max()))
    return f"{end - first} blocks: {other} of {(end - first) * STEPS} guesses are not the reference's; sureness off by at most {far:.1e}"


def main() -> None:
    ask = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("golden", "hidden", "model", "out"):
        ask.add_argument(f"--{name}", type=Path, required=True)
    ask.add_argument("--text", required=True)
    ask.add_argument("--part", default="0/1")
    ask.add_argument("--threads", type=int, default=4)
    ask.add_argument("--device", default="cpu")
    ask.add_argument("--check", type=int, default=0, metavar="BLOCKS")
    a = ask.parse_args()
    torch.set_num_threads(a.threads)
    part, parts = map(int, a.part.split("/"))
    device = torch.device(a.device)
    t, heads = Text.read(a.golden / a.text, a.hidden, device), Heads.read(a.model, device)
    n = len(t.rows)
    first, end = n * part // parts, n * (part + 1) // parts
    if a.check:
        print(check(t, heads, a.golden / a.text, first, min(end, first + a.check)), flush=True)
    out = make(t, heads, first, end)
    save_file({k: v.cpu().contiguous() for k, v in out.items()}, a.out)
    one = TEMPERATURES.index(1.0)
    line = lambda x: " ".join(f"{100 * float(v):.1f}" for v in x.nanmean(0))
    print(f"{a.text} blocks {first} to {end - 1}: chance to stand, step 1 to 7, the text's own tokens before: overlap {line(out['overlap'][:, :, one])} | same noise {line(out['same'])} | "
          f"the drafter's best token {line(out['guess_p'][:, :, 0].exp())} | best and one more {line(out['pair'][:, :, one])}", flush=True)


if __name__ == "__main__":
    main()
