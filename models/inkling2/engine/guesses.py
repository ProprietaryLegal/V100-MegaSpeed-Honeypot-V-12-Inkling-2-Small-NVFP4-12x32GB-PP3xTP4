# SPDX-License-Identifier: Apache-2.0
"""How often the drafter guesses rightly with what our cards make of a text: the maker's drafter in FP32 (reference/drafter.py) on the features that relay.py --features has left of it.

    guesses.py FOLDER [FOLDER ...] --text golden/texts/opinion.json ... --golden golden        texts that people wrote; beside them the same counts with the maker's own features
    guesses.py FOLDER --text OUT/*.json                                                        what the model wrote itself (house/own.py): `written`, `temperature` and `seed` stand there

A FOLDER is one that relay.py was given; there it finds TEXT/ARM.
A block of seven guesses stands at every place of the text, or at every place of the model's own answer. A guess is judged only where all before it in its block were right. In a text
of other people that means: the text goes on with those before it, and each was the model's own likeliest token; then the model's likeliest token there says whether this one is right
(`judged`). In the model's own answer the text itself says it, because the model has chosen every token of it, and the drafter chooses as the model does: the likeliest token, or drawn
with the noise of the same place and seed (sampling.py, steps.cu). There a walk is possible too: a block, the guesses that stand, the model's own next token, the next block. Its
shares are those the server counts (/metrics).

Needs 7 GB of a card. What it finds lies in FOLDER/TEXT/ARM/guesses.safetensors: place, pick, sure, judged, right, a row a block."""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, fields
from itertools import accumulate
from operator import mul
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from models.inkling2 import shape as s
from models.inkling2.pace.places import Heads
from models.inkling2.reference import card
from models.inkling2.reference.checkpoint import MODEL, Checkpoint
from models.inkling2.reference.drafter import GUESSES, LAYERS, STATE, Drafter, Notes, judged
from models.inkling2.sampling import noise
from models.inkling2.talk import Sampling

ROOM = 7  # GB of the card
BLOCKS = 64  # whose steps are taken together
LIKELIEST = Sampling(0.0, 1.0, 0, 0.0, 0)


@dataclass(frozen=True)
class Text:
    """first: where the first block stands. own: how the model has drawn its answer; None: people wrote the text."""

    name: str
    tokens: torch.Tensor
    first: int
    own: Sampling | None

    @classmethod
    def of(cls, path: Path) -> Text:
        said = json.loads(path.read_text())
        own = Sampling(said["temperature"], 1.0, 0, 0.0, said["seed"]) if "seed" in said else None
        return cls(said["name"], torch.tensor(said["tokens"]), len(said["tokens"]) - said["written"] if own else 1, own)


@dataclass(frozen=True)
class Found:
    """A row a block; guesses 1 to 7 are the columns."""

    place: torch.Tensor
    pick: torch.Tensor
    sure: torch.Tensor  # its chance in the drafter's own softmax at temperature 1
    judged: torch.Tensor
    right: torch.Tensor


def picks(heads: Heads, hidden: torch.Tensor, last: torch.Tensor, anchor: torch.Tensor, place: torch.Tensor, how: Sampling) -> tuple[torch.Tensor, torch.Tensor]:
    """The seven steps of blocks at places one behind the other, each step on the pick before it: [blocks, 7] and how sure. hidden [blocks, 7, hidden], last [blocks, hidden]."""
    every, pick, sure = torch.arange(s.TOKENS, device=last.device), [], []
    for here in torch.arange(len(place)).split(BLOCKS):
        first = int(place[here[0]]) + 1  # the place of the first block's first guess
        drawn = torch.stack([noise(how.seed, first + i, every) for i in range(len(here) + GUESSES - 1)]) if how.temperature else None
        state, before = torch.zeros(len(here), STATE, device=last.device), anchor[here].to(last.device)
        ones, chances = [], []
        for j in range(GUESSES):
            state, row = heads.step(state, before, hidden[here, j].to(last.device), last[here.to(last.device)])
            logit = heads.logits(row)
            before = (logit if drawn is None else logit / how.temperature + drawn[j : j + len(here)]).argmax(1)
            ones.append(before)
            chances.append(logit.softmax(1).gather(1, before[:, None])[:, 0])
        pick.append(torch.stack(ones, 1).cpu())
        sure.append(torch.stack(chances, 1).cpu())
    return torch.cat(pick), torch.cat(sure)


def found(drafter: Drafter, heads: Heads, feature: torch.Tensor, text: Text, best: torch.Tensor) -> Found:
    """best: the model's likeliest token after every place of the text."""
    if feature.shape[1] != len(best):
        raise ValueError(f"{text.name}: features of {feature.shape[1]} places, likeliest tokens after {len(best)}")
    tokens = text.tokens[: len(best)]
    place, nobody = torch.arange(text.first, len(tokens)), Notes(torch.empty(0, dtype=torch.long))
    seen = [drafter.seen(feature, i) for i in range(LAYERS)]
    last = drafter.mix(feature, LAYERS)[place - 1]
    pick, sure = picks(heads, drafter.rows(tokens[place], place, seen, nobody), last, tokens[place], place, text.own or LIKELIEST)
    if text.own:  # the token after the last place is not known, so nothing is judged there
        return Found(place, pick, sure, *judged(tokens[:-1], tokens[1:], place, pick))
    return Found(place, pick, sure, *judged(tokens, best, place, pick))


def rates(f: Found) -> list[float]:
    return [int(r) / max(int(n), 1) for r, n in zip(f.right.sum(0), f.judged.sum(0))]


def walk(f: Found) -> tuple[list[int], int]:
    """The blocks a writer comes by that sends whole ones, and the tokens they bring: of each the guesses that stand and the model's own next token. Ends before the first block that
    the text's end cuts short."""
    at, blocks, end = 0, list[int](), len(f.place) - GUESSES - 1
    while at < end:
        blocks.append(at)
        at += int(f.right[at].long().cumprod(0).sum()) + 1
    return blocks, at


def line(name: str, f: Found) -> str:
    each = rates(f)
    said = [f"{100 * rate:.1f} % of {n:,}" if n else "none" for rate, n in zip(each, f.judged.sum(0).tolist())]
    return f"{name}: guess 1 to 7 right where it can be judged: {', '.join(said)}; of a whole block {sum(accumulate(each, mul)):.3f} stand"


def together(some: list[Found]) -> Found:
    return Found(*(torch.cat([getattr(f, field.name) for f in some]) for field in fields(Found)))


def his_run(golden: Path, text: Text) -> Found:
    with safe_open(golden / text.name / "draft.all.safetensors", "pt") as f:
        return Found(*(f.get_tensor(field.name) for field in fields(Found)))


def main() -> int:
    ask = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ask.add_argument("folders", type=Path, nargs="+", help="where relay.py --features has left its work")
    ask.add_argument("--text", type=Path, nargs="+", required=True)
    ask.add_argument("--arm", default="all", help="of relay.py")
    ask.add_argument("--golden", type=Path, help="the maker's own run, for texts of the golden files")
    args = ask.parse_args()
    texts, device = [Text.of(path) for path in args.text], card.take(ROOM)
    if any((text.own is None) != (args.golden is not None) for text in texts):
        raise SystemExit("--golden for texts that people wrote, and only for them")
    with torch.no_grad():
        drafter, heads = Drafter(Checkpoint(MODEL), device), Heads.read(MODEL, device)
        for text in texts if args.golden else []:
            print(line(f"{text.name}, the maker's features", his_run(args.golden, text)), flush=True)
        for folder in args.folders:
            come_by, brought = list[Found](), 0
            for text in texts:
                at = folder / text.name / args.arm
                best = torch.tensor([ids[0] for _, ids, _ in json.loads((at / "words.json").read_text())["read"]])
                one = found(drafter, heads, load_file(at / "features.read.safetensors")["feature"], text, best)
                save_file({name: value.contiguous() for name, value in vars(one).items()}, at / "guesses.safetensors")
                print(line(str(at), one), flush=True)
                if args.golden:
                    his = his_run(args.golden, text)
                    n = min(len(his.pick), len(one.pick))
                    other = his.pick[:n] != one.pick[:n]
                    print(f"  {int(other.sum()):,} of {n * GUESSES:,} guesses are others than with the maker's features, {int(other[:, 0].sum()):,} of {n:,} first ones", flush=True)
                else:
                    blocks, tokens = walk(one)
                    come_by.append(Found(*(value[blocks] for value in vars(one).values())))
                    brought += tokens
            if come_by:
                all_of_them = together(come_by)
                print(line(f"{folder}: the {len(all_of_them.place):,} blocks a writer comes by, {brought / max(len(all_of_them.place), 1):.2f} tokens a block", all_of_them))
    print(f"card {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
