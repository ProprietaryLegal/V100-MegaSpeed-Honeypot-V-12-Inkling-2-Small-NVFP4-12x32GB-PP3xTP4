# SPDX-License-Identifier: Apache-2.0
"""Does another run of the whole model still say the same? Its final rows against the truth, beside the maker's own BF16 run on the same texts.

    $PY -m models.inkling2.reference.ends --other DIR --weights dense8 chat code opinion

DIR is what `run.py --plain` wrote with the same `--weights`. For every row: how far apart the two distributions over the next token are (Kullback-Leibler,
in nats), whether the best token is another one, and how clear the truth's own choice was there.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import torch
from safetensors.torch import load_file

from .. import shape as s
from . import card
from .checkpoint import Checkpoint
from .compare import off
from .rounded import WAYS

ROOM = 3  # GB of the card
ROWS, TOKENS_AT_ONCE = 512, 8192


@dataclass(frozen=True)
class Ends:
    """One text's final rows of one run, and the head it reads them with."""

    x: torch.Tensor
    head: torch.Tensor
    dtype: torch.dtype

    def logits(self, rows: slice, tokens: slice, device: torch.device) -> torch.Tensor:
        raw = torch.nn.functional.linear(self.x[rows].to(device, self.dtype), self.head[tokens].to(device, self.dtype)).float()
        return s.LOGIT_CAP * torch.tanh(raw / s.LOGIT_CAP)


@dataclass(frozen=True)
class Apart:
    """A number a row."""

    nats: torch.Tensor
    other: torch.Tensor  # the best token is another one
    lead: torch.Tensor  # the truth's best logit minus its second
    rows_off: torch.Tensor


def apart(true: Ends, mine: Ends, device: torch.device) -> Apart:
    nats, other, leads = [], [], []
    for a in range(0, len(true.x), ROWS):
        rows = slice(a, a + ROWS)
        sums = torch.zeros(3, len(true.x[rows]), dtype=torch.float64, device=device)  # of e^a, e^b, e^a (a - b)
        best = [(torch.full((sums.shape[1], 1), -torch.inf, device=device), torch.zeros(sums.shape[1], 1, dtype=torch.long, device=device)) for _ in range(2)]
        for first in range(0, s.TOKENS, TOKENS_AT_ONCE):
            tokens = slice(first, min(first + TOKENS_AT_ONCE, s.TOKENS))
            both = [e.logits(rows, tokens, device) for e in (true, mine)]
            p, q = (x.double() for x in both)
            sums += torch.stack([p.exp().sum(1), q.exp().sum(1), (p.exp() * (p - q)).sum(1)])
            for i, x in enumerate(both):
                top = x.topk(2, dim=1)
                value, at = torch.cat([best[i][0], top.values], dim=1).topk(2, dim=1)
                best[i] = (value, torch.cat([best[i][1], top.indices + first], dim=1).gather(1, at))
        nats.append((sums[2] / sums[0] - sums[0].log() + sums[1].log()).cpu())
        other.append((best[0][1][:, 0] != best[1][1][:, 0]).cpu())
        leads.append((best[0][0][:, 0] - best[0][0][:, 1]).cpu())
    return Apart(torch.cat(nats), torch.cat(other), torch.cat(leads), off(mine.x, true.x))


def line(name: str, a: Apart) -> str:
    n = a.nats.sort().values
    at = [float(n[min(len(n) - 1, int(q * len(n)))]) for q in (0.5, 0.9, 0.99, 1.0)]
    lead = a.lead[a.other]
    where = f"{float(lead.median()):.2f}, {float(lead.max()):.2f}" if len(lead) else "-"
    return f"| {name} | {len(n):,} | " + " | ".join(f"{x:.1e}" for x in at) + f" | {float(n.mean()):.1e} | {int(a.other.sum())} ({float(a.other.float().mean()):.2%}) | {where} | {float(a.rows_off.median()):.2%} |"


def main() -> int:
    ask = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ask.add_argument("texts", nargs="+")
    ask.add_argument("--golden", type=Path, required=True)
    ask.add_argument("--other", type=Path, required=True)
    ask.add_argument("--weights", choices=WAYS, default="published", help="as in the other run: its head is held the same way")
    args = ask.parse_args()
    device = card.take(ROOM)
    published = Checkpoint().tensor("model.llm.unembed.weight")[: s.TOKENS]
    changed = WAYS[args.weights]("model.llm.unembed.weight", published)
    print("| Run | Rows | Nats apart: middle row | 90 % under | 99 % under | worst | mean | Other best token | Truth's lead there: middle, largest | Final row off, middle |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    found: dict[str, list[Apart]] = {"the maker's BF16": [], args.other.name: []}
    for text in args.texts:
        gold, other = load_file(args.golden / text / "end.safetensors"), load_file(args.other / text / "end.safetensors")
        if not torch.equal(gold["tokens"], other["tokens"]):
            raise ValueError(f"{text}: the two runs read different tokens")
        true = Ends(gold["x_end"], published, torch.float32)
        for name, mine in (("the maker's BF16", Ends(gold["free.x_end"], published, torch.bfloat16)), (args.other.name, Ends(other["x_end"], changed, torch.float32))):
            found[name].append(apart(true, mine, device))
            print(line(f"{text}, {name}", found[name][-1]), flush=True)
    for name, parts in found.items():
        print(line(f"all, {name}", Apart(*(torch.cat([getattr(p, k) for p in parts]) for k in ("nats", "other", "lead", "rows_off")))))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
