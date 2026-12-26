# SPDX-License-Identifier: Apache-2.0
"""What the reference's plain FP32 drafter (models/inkling2/reference/drafter.py, the reference) makes of blocks at chosen places of a text: the truth for the drafter's kernels.

    $PY -m drafting.kernels.inkling2_draft.cases [--text opinion]

Until the reference run has written a text's features the layers that are there stand in, the last ones twice: real rows, but not what the drafter was made for. Such a
file is called made-up; it tests the arithmetic as well as the other, and says nothing about guesses that come true.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import torch
from safetensors import safe_open
from torch import Tensor

from drafting.kernels.inkling2_draft import draft as d
from models.inkling2 import shape as s
from models.inkling2.places import CASES, GOLDEN
from models.inkling2.places import HF as MODEL
from models.inkling2.reference import card
from models.inkling2.reference import drafter as ref
from models.inkling2.reference.checkpoint import Checkpoint

ROOM = 3  # GB of the card
# Where blocks stand, and how many rows before them still wait in the store: the first places, the edges of a tile, of the window and of the ring, and late in the text.
PLACES = {1: 1, 2: 2, 7: 3, 9: 8, 63: 5, 64: 1, 65: 2, 700: 7, 1023: 1, 1024: 4, 1025: 8, 1090: 3, 2177: 6, 4100: 2, 4640: 8, 5120: 1}


@dataclass
class Case:
    blocks: list[d.Standing]
    mixes: Tensor  # FP16 [6][rows][4608], as the store holds them
    keys: list[tuple[Tensor, Tensor]]  # a layer's K and V of every row, [rows][8 key heads][128]
    want: dict[str, Tensor]  # by the reference's names (golden/README.md), first dimension the blocks


def path(text: str, real: bool) -> Path:
    return CASES / f"draft/case-{text}{'' if real else '-made-up'}.pt"


def load(text: str) -> Case:
    file = path(text, True) if path(text, True).exists() else path(text, False)
    return Case(*torch.load(file, weights_only=False))


def features(text: str) -> tuple[Tensor, bool]:
    """[8][rows][4608], and whether they are the whole model's."""
    whole = GOLDEN / text / "features.safetensors"
    if whole.exists():
        with safe_open(whole, "pt") as f:
            return f.get_tensor("feature"), True
    there = []
    for layer in s.FEATURE_LAYERS:
        file = GOLDEN / text / f"L{layer:02d}.all.safetensors"
        if file.exists():
            with safe_open(file, "pt") as f:
                there.append(f.get_tensor("partial_in").float())
    return torch.stack([there[min(i, len(there) - 1)] for i in range(len(s.FEATURE_LAYERS))]), False


def make(text: str) -> Path:
    device = card.take(ROOM)
    feature, real = features(text)
    tokens = torch.tensor(ref.load(GOLDEN / f"texts/{text}.json").tokens)
    at = {p: n for p, n in PLACES.items() if p < len(tokens)}
    place = torch.tensor(sorted(at))
    with torch.no_grad():
        plain = ref.Drafter(Checkpoint(MODEL), device)
        notes = ref.Notes(torch.arange(len(place)))
        seen = [plain.seen(feature, i) for i in range(d.LAYERS)]
        mixes = torch.stack([plain.mix(feature, i).cpu() for i in range(d.MIXES)])
        got = plain.steps(plain.rows(tokens[place], place, seen, notes), mixes[5][place - 1].to(device), tokens[place], notes)
    want = notes.result() | {"pick": got.pick, "sure": got.sure, "top5_token": got.token, "top5_logit": got.logit}
    blocks = [d.Standing(int(p), int(tokens[p]), at[int(p)]) for p in place]
    path(text, real).parent.mkdir(parents=True, exist_ok=True)
    torch.save((blocks, mixes.half(), [(x.k.cpu(), x.v.cpu()) for x in seen], want), path(text, real))
    return path(text, real)


if __name__ == "__main__":
    ask = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ask.add_argument("--text", default="opinion")
    print(make(ask.parse_args().text))
