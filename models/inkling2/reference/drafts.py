# SPDX-License-Identifier: Apache-2.0
"""How many of the drafter's guesses the target takes, counted in the files drafter.py left: DRAFTER.md. Counts only; nothing touches the card.

    $PY -m models.inkling2.reference.drafts chat code opinion
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from itertools import accumulate, pairwise
from operator import mul
from pathlib import Path

import torch
from safetensors import safe_open

PAGE = Path(__file__).with_name("DRAFTER.md")
EDGES = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99, 1.01)
CUTS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)


@dataclass(frozen=True)
class Drafts:
    """One text, a row a place; guesses 1 to 7 are the columns."""

    name: str
    sure: torch.Tensor
    judged: torch.Tensor  # the target's best token for this history is known
    right: torch.Tensor  # and it is the guess
    text: torch.Tensor  # the text itself goes on with guesses 1 to j (rows whose seven places all lie in the text)
    whole: torch.Tensor  # which rows those are


def read(golden: Path, name: str) -> Drafts:
    with safe_open(golden / name / "draft.all.safetensors", "pt") as f:
        place, pick, sure, judged, right = (f.get_tensor(k) for k in ("place", "pick", "sure", "judged", "right"))
    with safe_open(golden / name / "end.safetensors", "pt") as f:
        tokens = f.get_tensor("tokens").long()
    n = pick.shape[1]
    whole = place + n < len(tokens)
    at = (place[:, None] + torch.arange(1, n + 1)).clamp_max(len(tokens) - 1)
    return Drafts(name, sure, judged, right, (tokens[at] == pick).long().cumprod(dim=1).bool(), whole)


def share(right: torch.Tensor, asked: torch.Tensor) -> str:
    n = int(asked.sum())
    return f"{100 * int((right & asked).sum()) / n:.0f} % of {n:,}" if n else "none"


def rates(d: Drafts) -> list[float]:
    return [float(r) / max(int(n), 1) for r, n in zip(d.right.sum(0), d.judged.sum(0))]


def page(texts: list[Drafts]) -> str:
    guesses = range(1, texts[0].sure.shape[1] + 1)
    head = " | ".join(str(j) for j in guesses)
    out = [
        "# The drafter: how many of its guesses the target takes",
        "",
        "MEASURED by the reference (`drafter.py`, `drafts.py`): the drafter in FP32 on the features of the FP32 reference, a block of seven guesses at every place of three texts that people wrote. "
        "The target's best token is known only for the text's own words, so guess j is judged where the text went on with guesses 1 to j - 1 and each of them was the target's best token.",
        "",
        "## Right, when all before it were right",
        "",
        f"| Guess | {head} |",
        "|---|" + "---:|" * len(guesses),
    ]
    for d in texts:
        out.append(f"| {d.name} | " + " | ".join(share(d.right[:, j - 1], d.judged[:, j - 1]) for j in guesses) + " |")
    out += [
        "",
        "## Guesses taken a round, if n are sent",
        "",
        "The sum of the products of the shares above (greedy choice), and beside it how many the text itself goes on with (a choice that falls on the text's own words).",
        "",
        f"| Sent | {head} |",
        "|---|" + "---:|" * len(guesses),
    ]
    for d in texts:
        taken = list(accumulate(accumulate(rates(d), mul)))
        by_text = d.text[d.whole].double().mean(0).cumsum(0).tolist()
        out.append(f"| {d.name} | " + " | ".join(f"{a:.2f} / {b:.2f}" for a, b in zip(taken, by_text)) + " |")
    sure, judged, right = (torch.cat([getattr(d, k) for d in texts]) for k in ("sure", "judged", "right"))
    out += [
        "",
        "## Is it as often right as it is sure?",
        "",
        "Sure = the guess's chance in the drafter's own softmax at temperature 1. Texts together.",
        "",
        "| Sure | guess 1 | guesses 2 and 3 | guesses 4 to 7 | all |",
        "|---|---:|---:|---:|---:|",
    ]
    for lo, hi in pairwise(EDGES):
        here = judged & (sure >= lo) & (sure < hi)
        cells = [share(right[:, a:b], here[:, a:b]) for a, b in ((0, 1), (1, 3), (3, 7), (0, 7))]
        out.append(f"| {lo:.2f} to {min(hi, 1):.2f} | " + " | ".join(cells) + " |")
    whole = torch.cat([d.whole for d in texts])
    sent_sure, text = torch.cat([d.sure for d in texts])[whole].double().cumprod(dim=1), torch.cat([d.text for d in texts])[whole]
    out += [
        "",
        "## Send only while the product of the sureness stays above a line",
        "",
        "Texts together, a guess counts as taken when the text itself goes on with it and all before it.",
        "",
        "| Line | sent a round | taken a round | taken of those sent |",
        "|---|---:|---:|---:|",
    ]
    for cut in CUTS:
        going = sent_sure >= cut
        sent, taken = float(going.sum()) / len(going), float((going & text).sum()) / len(going)
        out.append(f"| {cut:.1f} | {sent:.2f} | {taken:.2f} | {100 * taken / max(sent, 1e-9):.0f} % |")
    return "\n".join(out) + "\n"


def main() -> int:
    ask = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ask.add_argument("texts", nargs="+")
    ask.add_argument("--golden", type=Path, required=True)
    ask.add_argument("--page", type=Path, default=PAGE)
    args = ask.parse_args()
    torch.set_num_threads(1)
    text = page([read(args.golden, t) for t in args.texts])
    args.page.write_text(text)
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
