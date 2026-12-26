# SPDX-License-Identifier: Apache-2.0
"""How the experts are picked, counted in the golden files: EXPERTS.md. Counts only; nothing touches the card.

    $PY -m models.inkling2.reference.counts opinion code
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import torch
from safetensors import safe_open

from .. import shape

PAGE = Path(__file__).with_name("EXPERTS.md")
ROWS = range(1, shape.ROWS + 1)
LISTS = (64, 128, 192)


def picks(golden: Path, text: str, layer: int) -> torch.Tensor:
    with safe_open(golden / text / f"L{layer:02d}.all.safetensors", "pt") as f:
        return f.get_tensor("pick").long()


def distinct(pick: torch.Tensor, rows: int) -> torch.Tensor:
    """For every stretch of `rows` rows that follow each other: how many experts it needs."""
    w = pick.unfold(0, rows, 1).reshape(-1, shape.PICKS * rows).sort(dim=1).values
    return 1 + (w[:, 1:] != w[:, :-1]).sum(dim=1)


def used(pick: torch.Tensor) -> torch.Tensor:
    return torch.bincount(pick.flatten(), minlength=shape.EXPERTS).double()


def covered(list_from: torch.Tensor, tried_on: torch.Tensor, size: int) -> float:
    """The share of the picks in `tried_on` that go to the `size` experts picked most often in `list_from`."""
    held = torch.zeros(shape.EXPERTS, dtype=torch.double)
    held[used(list_from).topk(size).indices] = 1
    count = used(tried_on)
    return float((held * count).sum() / count.sum())


@dataclass(frozen=True)
class Layer:
    """One layer over all texts. Means are over all stretches of all texts, so a long text counts more."""

    mean: list[float]  # distinct experts of 1 to 8 rows
    top: list[int]
    even: float  # how many experts, used equally often, would be as spread as these are (the exponential of the entropy)
    never: int
    busiest: float  # share of the picks that go to the 38 busiest (a tenth)
    one: float  # share of the rows that pick the busiest expert of all, in the text where that is largest
    own_past: list[float]  # share of the picks of a text's second half that a list from its first half covers, a size each
    other: list[float]  # the same with the list from the other texts


def count_layer(texts: list[torch.Tensor]) -> Layer:
    stretches = [torch.cat([distinct(p, n) for p in texts]) for n in ROWS]
    count = used(torch.cat(texts))
    p = count[count > 0] / count.sum()

    def mean(shares: list[float]) -> float:
        rows = [len(t) for t in texts]
        return sum(s * r for s, r in zip(shares, rows)) / sum(rows)

    return Layer(
        [float(d.double().mean()) for d in stretches],
        [int(d.max()) for d in stretches],
        float(torch.exp(-(p * p.log()).sum())),
        int((count == 0).sum()),
        float(count.topk(shape.EXPERTS // 10).values.sum() / count.sum()),
        max(float(used(t).max()) / len(t) for t in texts),
        [mean([covered(t[: len(t) // 2], t[len(t) // 2 :], k) for t in texts]) for k in LISTS],
        [mean([covered(torch.cat([o for o in texts if o is not t]), t, k) for t in texts]) for k in LISTS],
    )


def page(names: list[str], rows: list[int], layers: dict[int, Layer]) -> str:
    def over(get: list[list[float]]) -> list[float]:
        return [sum(x) / len(x) for x in zip(*get)]

    mean, top = over([x.mean for x in layers.values()]), [max(x) for x in zip(*(x.top for x in layers.values()))]
    out = [
        "# How the experts are picked",
        "",
        f"MEASURED by the reference (`counts.py`) on the picks of the maker's code in FP32: {', '.join(f'{n} ({r:,} tokens)' for n, r in zip(names, rows))}, {len(layers)} layers. "
        "These are texts people wrote, read as a whole; what the model writes itself may be picked for differently.",
        "",
        "## A round of n rows: how many different experts a layer needs",
        "",
        "| Rows | " + " | ".join(str(n) for n in ROWS) + " |",
        "|---|" + "---:|" * len(ROWS),
        "| mean over all layers and stretches | " + " | ".join(f"{x:.1f}" for x in mean) + " |",
        "| most in any layer and stretch | " + " | ".join(str(x) for x in top) + " |",
        "| falls away from 8 rows when only the first n count | " + " | ".join(f"{mean[-1] - x:.1f}" for x in mean) + " |",
        "| each further row costs | " + " | ".join(f"{b - a:.1f}" for a, b in zip([0.0, *mean], mean)) + " |",
        "",
        "## Layer by layer",
        "",
        "Even = how many experts, all used equally often, would be as spread out as these are (384 = perfectly even). Busiest tenth = share of all picks that go to the 38 busiest. "
        "One expert = the share of a text's rows that pick the layer's busiest expert (the pile it gets in a chunk of reading). "
        "Lists: the share of picks covered by the 64, 128, 192 most used experts, the list taken from the first half of the same text and tried on its second half / taken from the other texts.",
        "",
        "| Layer | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 rows | most, 8 rows | even | never used | busiest tenth | one expert | 64 | 128 | 192 |",
        "|---:|" + "---:|" * 16,
    ]
    for at, x in layers.items():
        lists = " | ".join(f"{100 * a:.0f} / {100 * b:.0f} %" for a, b in zip(x.own_past, x.other))
        out.append(f"| {at}{' G' if shape.is_global(at) else ''} | " + " | ".join(f"{m:.1f}" for m in x.mean) + f" | {x.top[-1]} | {x.even:.0f} | {x.never} | {100 * x.busiest:.0f} % | {100 * x.one:.0f} % | {lists} |")
    own, other = over([x.own_past for x in layers.values()]), over([x.other for x in layers.values()])
    out.append(
        "| all | " + " | ".join(f"{m:.1f}" for m in mean) + f" | {top[-1]} | {sum(x.even for x in layers.values()) / len(layers):.0f} | {sum(x.never for x in layers.values()) / len(layers):.0f} | "
        f"{100 * sum(x.busiest for x in layers.values()) / len(layers):.0f} % | {100 * max(x.one for x in layers.values()):.0f} % at most | " + " | ".join(f"{100 * a:.0f} / {100 * b:.0f} %" for a, b in zip(own, other)) + " |"
    )
    return "\n".join(out) + "\n"


def main() -> int:
    ask = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ask.add_argument("texts", nargs="+", help="at least two: a list is tried on a text it was not taken from")
    ask.add_argument("--golden", type=Path, required=True)
    ask.add_argument("--page", type=Path, default=PAGE)
    args = ask.parse_args()
    if len(args.texts) < 2:
        ask.error("two texts at least")
    torch.set_num_threads(1)
    there = [at for at in range(shape.LAYERS) if all((args.golden / t / f"L{at:02d}.all.safetensors").exists() for t in args.texts)]
    layers, rows = {}, [0] * len(args.texts)
    for at in there:
        taken = [picks(args.golden, t, at) for t in args.texts]
        rows = [len(p) for p in taken]
        layers[at] = count_layer(taken)
    args.page.write_text(page(args.texts, rows, layers))
    print(f"{args.page}: {len(layers)} of {shape.LAYERS} layers")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
