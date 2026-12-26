# SPDX-License-Identifier: Apache-2.0
"""What the golden files know of a text behind the last layer: the likeliest tokens, the features, and what the drafter guesses and keeps."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
from safetensors import safe_open

from models.inkling2 import shape as s
from models.inkling2.places import GOLDEN
from models.inkling2.round.scene import FREE, WINDOW
from models.inkling2.round.story import GUESSES, NONE, Text

LAYERS = 5  # of the drafter


@dataclass(frozen=True)
class End:
    text: Text
    top: torch.Tensor  # [rows][5]: the likeliest tokens, best first
    logit: torch.Tensor  # their logits, behind the cap
    off: torch.Tensor  # [rows]: how far the maker's own BF16 run is off, the most among the tokens that both runs have in their best five
    sure: torch.Tensor  # [place][7]: of the drafter's guesses for a block at that place
    lead: torch.Tensor  # [place][7]: its best logit less the second
    feature: torch.Tensor  # FP16 [8][16][4608]: of the window's rows
    keys: torch.Tensor  # FP16 [5 layers][K, V][places up to the window's end][8 key heads][128]: what the drafter keeps of the text
    moved: torch.Tensor  # [16]: of the window's rows, how far the worst of the eight features is off in the maker's own BF16 run. The drafter's keys and values move about as far as the features they are
    # made of: with the reference's own code, features moved by his errors give keys off by 0.05 to 0.09 at the median and 0.25 to 0.62 in the worst row, where his features are off by 0.60 (code 1016)


def end(text: str, pos: int, golden: Path = GOLDEN) -> End:
    with safe_open(golden / text / "end.safetensors", "pt") as f:
        tokens, top, logit, his, his_logit = (f.get_tensor(n) for n in ("tokens", "top5_token", "top5_logit", "free.top5_token", "free.top5_logit"))
        true, free = (f.get_slice(n)[pos : pos + WINDOW].double() for n in ("x_end", "free.x_end"))
    moved = [(free - true).norm(dim=1) / true.norm(dim=1)]
    for layer in s.FEATURE_LAYERS:  # a feature is the raw partial before its layer
        with safe_open(golden / text / f"L{layer - 1:02d}.noise.safetensors", "pt") as f:
            moved.append(f.get_tensor("all.partial_out")[FREE, pos : pos + WINDOW].double())
    both = top[:, :, None] == his[:, None]
    off = torch.where(both, (logit[:, :, None] - his_logit[:, None]).abs(), 0.0).amax((1, 2))
    with safe_open(golden / text / "features.safetensors", "pt") as f:
        feature = f.get_slice("feature")[:, pos : pos + WINDOW].half()
    with safe_open(golden / text / "draft.all.safetensors", "pt") as f:
        place, pick, sure, five = (f.get_tensor(n) for n in ("place", "pick", "sure", "top5_logit"))
        keys = torch.stack([torch.stack([f.get_slice(f"D{i}.{n}_ctx")[: pos + WINDOW].half() for n in "kv"]) for i in range(LAYERS)])
    if place.tolist() != list(range(1, len(tokens))):
        raise ValueError(f"{text}: the drafter's blocks do not stand at the places 1 to {len(tokens) - 1}")
    nothing = torch.zeros(1, GUESSES)  # no block stands at place 0
    return End(Text(tokens.tolist(), top[:, 0].tolist(), [[NONE] * GUESSES, *pick.tolist()]), top, logit, off, torch.cat([nothing, sure]), torch.cat([nothing, five[:, :, 0] - five[:, :, 1]]),
               feature, keys, torch.stack(moved).amax(0))
