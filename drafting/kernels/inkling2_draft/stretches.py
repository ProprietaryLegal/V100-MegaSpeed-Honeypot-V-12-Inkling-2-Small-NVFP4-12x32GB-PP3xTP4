# SPDX-License-Identifier: Apache-2.0
"""Stretches of a real text that a greedy conversation would have written itself: at every place in them the model's best token is the text's next one. What the reference (the reference's golden
files) knows of them, in one file, so that the end of stage C can be played on a board exactly as it will be used (play.py). No card is touched.

    python -m drafting.kernels.inkling2_draft.stretches --text code --out FILE [--least 9]
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import torch
from safetensors import safe_open
from torch import Tensor

from models.inkling2 import shape as s
from models.inkling2.places import GOLDEN
from models.inkling2.places import PACKS as PACK

LAYERS = 5
CLEAR = 0.05  # the best token leads by at least this at every place, so that no rounding can change it


@dataclass(frozen=True)
class Stretch:
    """The certain token at place `at` is the first one written; the places at .. at + len(token) - 1 are of the stretch."""

    at: int
    token: Tensor  # [n]: the text from place `at` on
    after: int  # the model's token behind the last of them
    x: Tensor  # FP16 [n + 1][4608]: final rows of the places at - 1, at, ...
    feature: Tensor  # FP16 [8][n][4608]: of the places at, at + 1, ...
    markov: Tensor  # FP16 [4608]: the Markov head's mix of place at - 1
    pick: Tensor  # [n][7]: the reference's guesses of a block that stands at each of the places
    sure: Tensor
    lead: Tensor  # [n][7]: the best logit less the second


@dataclass(frozen=True)
class Text:
    name: str
    keys: Tensor  # FP16 [5 layers][K, V][rows][8 key heads][128]: what the drafter keeps of every place
    stretches: list[Stretch]


def mix(feature: Tensor, share: Tensor, weight: Tensor) -> Tensor:
    """[8][n][4608], [8] to [n][4608]"""
    x = torch.einsum("fnh,f->nh", feature.float(), share)
    return x * torch.rsqrt(x.square().mean(1, keepdim=True) + s.EPS) * weight


def make(name: str, least: int, most: int = 12) -> Text:
    folder = GOLDEN / name
    with safe_open(folder / "end.safetensors", "pt") as f:
        tokens, x, best, logit = f.get_tensor("tokens").long(), f.get_tensor("x_end"), f.get_tensor("top5_token")[:, 0].long(), f.get_tensor("top5_logit")
    with safe_open(folder / "features.safetensors", "pt") as f:
        feature = f.get_tensor("feature")
    with safe_open(PACK / "draft.r0", "pt") as f:
        share, weight = f.get_tensor("shares")[LAYERS], f.get_tensor("markov_norm")
    with safe_open(folder / "draft.all.safetensors", "pt") as f:
        place, pick, sure, top = (f.get_tensor(k) for k in ("place", "pick", "sure", "top5_logit"))
        keys = torch.stack([torch.stack([f.get_tensor(f"D{i}.{n}_ctx").half() for n in "kv"]) for i in range(LAYERS)])
    n = len(tokens)
    follows = torch.zeros(n, dtype=torch.bool)  # place p holds the token the model would have written there, clearly
    follows[1:] = (best[:-1] == tokens[1:]) & (logit[:-1, 0] - logit[:-1, 1] > CLEAR)
    found, p = [], 2
    while p < n:
        q = p
        while q < n and follows[q]:
            q += 1
        if q - p >= least and logit[q - 1, 0] - logit[q - 1, 1] > CLEAR:
            b = slice(p - int(place[0]), q - int(place[0]))  # the blocks that stand at the places p .. q - 1
            found.append(Stretch(p, tokens[p:q], int(best[q - 1]), x[p - 1 : q].half(), feature[:, p:q].half(), mix(feature[:, p - 1 : p], share, weight)[0].half(), pick[b], sure[b],
                                 top[b][:, :, 0] - top[b][:, :, 1]))
        p = max(q, p) + 1
    found.sort(key=lambda z: -len(z.token))
    return Text(name, keys, sorted(found[:most], key=lambda z: z.at))


if __name__ == "__main__":
    ask = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ask.add_argument("--text", default="code")
    ask.add_argument("--least", type=int, default=9)
    ask.add_argument("--out", type=Path, required=True)
    a = ask.parse_args()
    torch.set_num_threads(1)
    text = make(a.text, a.least)
    torch.save(text, a.out)
    print(f"{a.out}: {len(text.stretches)} stretches of {a.text}, places " + ", ".join(f"{z.at}+{len(z.token)}" for z in text.stretches) + f"; largest feature {max(float(z.feature.float().abs().max()) for z in text.stretches):.0f}")
