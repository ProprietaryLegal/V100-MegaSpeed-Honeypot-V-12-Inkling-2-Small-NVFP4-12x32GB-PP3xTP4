# SPDX-License-Identifier: Apache-2.0
"""The head as rank.cu wants it: the small copy, two bits a weight, and the exact one, eleven bits, token by token.

    CORES=8 MEM=26 python -m drafting.kernels.inkling2_rank.small OUT --final code opinion chat --guessed FILE...        OUT/rank.r0 .. rank.r3

**The small copy.** A weight is (code - 1.5) steps, code 0 to 3, and a token has one step. Three things make two bits enough:

* Each input is divided by the size of its weights, and x is multiplied with it (`size`), so that a token's weights are alike and one step fits them all.
* The error of a rounding is led on into the inputs that are not rounded yet, so that the score comes out right for rows as they really are: their covariance says which
  errors a score hardly feels. That is GPTQ (Frantar et al. 2022), once over the whole head, the inputs that matter most first. It is learnt on final rows of the reference.
* What is left of a token's error in the mean over those rows is taken off its score (`mend`), and the 64 tokens a card whose error varies most always get exact scores.

Everything here runs on processors, or on whatever device its tensors lie.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from torch import Tensor

from models.inkling2 import shape as s
from models.inkling2.places import GOLDEN, HF

BLOCKS, TILES, TILE, WARPS, ALWAYS = 80, 20, 32, 18, 64
WORDS = s.HIDDEN // WARPS // 16  # of a warp and a token, sixteen codes each
SHRINK, DAMP = 0.2, 0.003  # how much of the covariance is taken for its diagonal alone (few rows for so many inputs); what is added to it
STEPS = (0.8, 0.9, 1.0, 1.1, 1.2, 1.3)  # what a token's step may be, in parts of the size of its weights
# The kernel takes a pair of codes as the FP16 number that its bits are where they lie: code * 4^PLACE / 2^24 (rank.cu, `opened`). x has the other half of the power before it meets them.
PLACE = (0, 1, 2, 3, 4, 2, 3, 4)  # of the eight pairs of a word
UNIT = 2.0**-16  # what a step's one is worth in the kernel's sums: 4^4 / 2^24


def powers(device: torch.device | str = "cpu") -> Tensor:
    """FP32 [4608]: what an input of x is multiplied with besides its size, 4^(4 - PLACE)."""
    pair = torch.tensor([4.0 ** (4 - p) for p in PLACE], device=device)
    return pair.repeat_interleave(2).repeat(s.HIDDEN // 16)


# -- what the rows say -----------------------------------------------------------------------------


@dataclass(frozen=True)
class Learnt:
    size: Tensor  # FP32 [4608], values that FP16 holds: x times this meets the small copy
    spread: Tensor  # FP64 [4608, 4608]: covariance of x * size
    mean: Tensor  # FP32 [4608]: the mean of x
    some: Tensor  # FP32 [n, 4608]: rows to find the tokens whose errors vary most

    @classmethod
    def of(cls, weights: Tensor, final: Tensor, guessed: Tensor) -> Learnt:
        """weights: some of the head's rows. final, guessed: rows of the model's end and of the drafter's end; each kind counts half."""
        size = weights.float().square().mean(0).sqrt()
        size = (size / (final * size).square().mean().sqrt()).half().float()

        def spread(rows: Tensor) -> Tensor:
            z = ((rows - rows.mean(0)) * size).double()
            return z.T @ z / len(z)

        pick = torch.randperm(len(final), generator=torch.Generator().manual_seed(3))[:600]
        return cls(size, (spread(final) + spread(guessed)) / 2, final.mean(0), final[pick])


def final_rows(texts: list[str]) -> Tensor:
    out = []
    for text in texts:
        with safe_open(GOLDEN / text / "end.safetensors", "pt") as f:
            out.append(f.get_tensor("x_end").float())
    return torch.cat(out)


def guessed_rows(files: list[Path], most: int) -> Tensor:
    """Rows of the drafter's end, as a tensor [.., 4608] in each file."""
    out = []
    for file in files:
        held = torch.load(file, map_location="cpu", weights_only=True)
        out.append(next(v for v in (held.values() if isinstance(held, dict) else [held]) if v.shape[-1] == s.HIDDEN).float().reshape(-1, s.HIDDEN))
    rows = torch.cat(out)
    return rows[torch.randperm(len(rows), generator=torch.Generator().manual_seed(4))[:most]]


# -- the small copy --------------------------------------------------------------------------------


@dataclass(frozen=True)
class Small:
    codes: Tensor  # uint8 [tokens, 4608], 0 to 3
    step: Tensor  # FP32 [tokens]
    mean_error: Tensor  # FP32 [tokens]; not a number: always an exact score

    def weights(self) -> Tensor:
        """What the kernel multiplies x * size with, FP32 [tokens, 4608]."""
        return (self.codes.float() - 1.5) * self.step[:, None]


def step_of(y: Tensor) -> Tensor:
    """For weights divided by `size`, [tokens, 4608]: each token's step, that of the smallest square error among STEPS."""
    size = y.square().mean(1).sqrt().clamp_min(1e-20)
    best, out = torch.full_like(size, torch.inf), torch.zeros_like(size)
    for part in STEPS:
        one = (size * part)[:, None]
        err = (((y / one).floor().clamp(-2, 1) + 0.5) * one - y).square().sum(1)
        out, best = torch.where(err < best, one[:, 0], out), torch.minimum(err, best)
    return out


def small(head: Tensor, learnt: Learnt, shrink: float = SHRINK, columns: int = 64, lot: int = 16384) -> Small:
    """head: FP32 [tokens, 4608]."""
    order = learnt.spread.diagonal().argsort(descending=True)
    a = (1 - shrink) * learnt.spread + shrink * torch.diag(learnt.spread.diagonal())
    a = a[order][:, order]
    a += torch.eye(s.HIDDEN, dtype=a.dtype, device=a.device) * DAMP * a.diagonal().mean()
    u = torch.linalg.cholesky(torch.linalg.inv(a), upper=True).float()
    codes, steps = torch.empty(head.shape, dtype=torch.uint8, device=head.device), []
    for at in range(0, len(head), lot):
        whole = head[at : at + lot] / learnt.size
        step = step_of(whole)
        y, code = whole[:, order], torch.empty(whole.shape, dtype=torch.uint8, device=head.device)
        for i in range(0, s.HIDDEN, columns):
            j = min(s.HIDDEN, i + columns)
            part, errors = y[:, i:j].clone(), torch.empty(len(y), j - i, device=head.device)
            for k in range(j - i):
                w = part[:, k]
                c = (w / step).floor().clamp(-2, 1)
                code[:, i + k] = (c + 2).to(torch.uint8)
                errors[:, k] = (w - (c + 0.5) * step) / u[i + k, i + k]
                if k + 1 < j - i:
                    part[:, k + 1 :] -= errors[:, k : k + 1] * u[i + k, i + k + 1 : j]
            if j < s.HIDDEN:
                y[:, j:] -= errors @ u[i:j, j:]
        codes[at : at + lot, order] = code
        steps.append(step)
    out = Small(codes, torch.cat(steps), torch.zeros(len(head), device=head.device))
    mean, varies = [], []
    for at in range(0, len(head), lot):
        w = Small(*(getattr(out, n)[at : at + lot] for n in ("codes", "step", "mean_error"))).weights()
        mean.append(w @ (learnt.mean * learnt.size) - head[at : at + lot] @ learnt.mean)
        far = capped((learnt.some * learnt.size) @ w.T - mean[-1]) - capped(learnt.some @ head[at : at + lot].T)
        varies.append(far.std(0))
    off, varies_ = torch.cat(mean), torch.cat(varies)
    for card in range(0, len(head), s.HEAD_ROWS):
        off[card + varies_[card : card + s.HEAD_ROWS].topk(ALWAYS).indices] = torch.nan
    return Small(out.codes, out.step, off)


def capped(raw: Tensor) -> Tensor:
    return s.LOGIT_CAP * torch.tanh(raw / s.LOGIT_CAP)


# -- in the kernel's order --------------------------------------------------------------------------


def _row(device: torch.device) -> Tensor:
    """The token of a tile of 32 that a lane holds (tile.cuh: lane_row)."""
    lane = torch.arange(32, device=device)
    return ((lane >> 2) & 3) * 8 + (lane & 3) + (lane >> 4) * 4


def laid(codes: Tensor) -> Tensor:
    """One card's codes [50256, 4608] as inkling2_rank.h says, uint8 [58982400]."""
    device = codes.device
    pad = BLOCKS * TILES * TILE - len(codes)
    c = torch.cat([codes, codes.new_zeros(pad, s.HIDDEN)]).reshape(TILES, BLOCKS, TILE, WARPS, WORDS, 8, 2)
    words = torch.zeros(TILES, BLOCKS, TILE, WARPS, WORDS, dtype=torch.int64, device=device)
    for j in range(8):
        words |= (c[..., j, 0].long() << 2 * j) | (c[..., j, 1].long() << (16 + 2 * j))
    words = words[:, :, _row(device)].reshape(TILES, BLOCKS, 32, WARPS, WORDS // 4, 4).permute(1, 0, 3, 4, 2, 5)  # [block][tile][warp][load][lane][4]
    raw = torch.where(words >= 1 << 31, words - (1 << 32), words).to(torch.int32).contiguous().view(torch.uint8).reshape(BLOCKS, TILES // 2, 2, WARPS, -1)
    return torch.cat([raw[:, :, 0], raw[:, :, 1]], 3).reshape(-1).contiguous()


def exact(head: Tensor) -> tuple[Tensor, Tensor]:
    """One card's head [n, 4608] (any floating type), eleven bits a weight, token by token: uint8 [n * 6336], and each token's power of two, FP32 [n].
    What eleven bits hold is said in decode/kernels/inkling2_dense/tile.cuh, how they are found in its prepare.cu (`short_bits`, `close11`)."""
    out, scales = [], []
    for at in range(0, len(head), 2048):
        w = head[at : at + 2048].float()
        top = w.abs().amax(1)
        scale = torch.exp2(top.clamp_min(1e-30).log2().floor() + 8)
        scale = torch.where(top / scale >= 2.0**-7, scale * 2, torch.where(top / scale < 2.0**-8, scale / 2, scale))
        v = w / scale[:, None]
        size = v.abs()
        step = torch.exp2(size.clamp_min(2.0**-14).log2().floor() - 7)
        normal = ((size / step).round() * step).half().view(torch.int16).int()
        tiny = (size * 2.0**21).round().int() << 3
        p = torch.where(size < 2.0**-14, tiny, normal) | (v < 0).int() << 15
        p = p.reshape(len(w), WARPS * 2 * 4, 16, 2)
        p = (p[..., 0] | p[..., 1].long() << 16)  # pairs of inputs, int64 that hold 32 bits
        x = [p[..., i].clone() for i in range(11)]
        two = lambda m: m | m << 16  # noqa: E731
        for i in range(3):
            d = p[..., 11 + i]
            x[3 * i] |= (d & two(0x0038)) >> 3
            x[3 * i + 1] |= (d & two(0x01C0)) >> 6
            x[3 * i + 2] |= (d & two(0x0E00)) >> 9
            x[i] |= (d & two(0x8000)) >> 1 | (d & two(0x1000)) << 1
        for i in range(2):
            d = p[..., 14 + i]
            x[9 + i] |= (d & two(0x0038)) >> 3
            x[3 + 4 * i] |= (d & two(0x00C0)) << 7
            x[4 + 4 * i] |= (d & two(0x0300)) << 5
            x[5 + 4 * i] |= (d & two(0x0C00)) << 3
            x[6 + 4 * i] |= (d & two(0x8000)) >> 1 | (d & two(0x1000)) << 1
        words = torch.stack(x, -1)
        out.append(torch.where(words >= 1 << 31, words - (1 << 32), words).to(torch.int32).view(torch.uint8).reshape(-1))
        scales.append(torch.where(top > 0, scale, 0.0))
    return torch.cat(out), torch.cat(scales)


def held(head: Tensor) -> Tensor:
    """The numbers that eleven bits hold of a head, FP64: for the truth of the tests. Written from the words of tile.cuh, not from `exact`."""
    w = head.double()
    scale = torch.exp2(w.abs().amax(1, keepdim=True).clamp_min(1e-30).log2().floor() + 8)
    v = w / scale
    step = torch.exp2(torch.floor(torch.log2(v.abs().clamp_min(2.0**-14))) - 7).clamp_min(2.0**-21)
    return torch.round(v / step) * step * scale


# -- the files --------------------------------------------------------------------------------------


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("out", type=Path)
    p.add_argument("--final", nargs="+", required=True, help="texts of the reference whose final rows are learnt from")
    p.add_argument("--guessed", nargs="+", type=Path, required=True, help="files with rows of the drafter's end")
    a = p.parse_args()
    name = "model.llm.unembed.weight"
    with safe_open(HF / json.loads((HF / "model.safetensors.index.json").read_text())["weight_map"][name], "pt") as f:
        head = f.get_tensor(name).float()
    learnt = Learnt.of(head[::7], final_rows(a.final), guessed_rows(a.guessed, 40_000))
    a.out.mkdir(parents=True, exist_ok=True)
    made = small(head, learnt)
    for r in range(s.CARDS):
        mine = slice(r * s.HEAD_ROWS, (r + 1) * s.HEAD_ROWS)
        mend = torch.zeros(s.HEAD_OUT, 2)
        mend[: s.HEAD_ROWS] = torch.stack([made.step[mine] / UNIT, made.mean_error[mine]], 1)
        save_file({"small": laid(made.codes[mine]), "size": (learnt.size * powers()).half(), "mend": mend}, a.out / f"rank.r{r}", {"final": " ".join(a.final), "shrink": str(SHRINK)})
        print(f"{a.out / f'rank.r{r}'}: {ALWAYS} tokens always exact", flush=True)


if __name__ == "__main__":
    main()
