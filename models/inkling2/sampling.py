# SPDX-License-Identifier: Apache-2.0
"""The choice of a token and the check of a round's drafts: the rule, in plain torch.

`choose` is the rule over a whole vocabulary. `choose_on_cards` finds the same token the way four cards must: each looks only at
its own quarter and what crosses between them is a maximum or a sum of integers. The kernels in drafting/kernels/inkling2_draft/
follow the second and are tested against the first.

**Noise.** A number of (conversation's seed, place, token) and of nothing else; `place` is the position the chosen token will have.
So a text does not depend on its drafts, on the chunking or on what else runs: a draft is kept when it equals the token the target
draws at that place, and nothing is ever drawn again from a remainder.

**Filters**, in the order of the serving engine (shell/vllm/v1/worker/gpu/sample/sampler.py): temperature, min-p, top-k, then top-p
over what those two left. Each is a lowest value that stays, so tokens of equal value stay or go together. (vLLM cuts through equal
values wherever its sort happened to put them; four cards could not agree on that.)

**Sums** are integers: a token's mass is exp(value - best) in 2^-40, rounded once by the card that owns it. No order of adding
changes them, so every card finds the same cutoff to the last bit.
"""
from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch import Tensor

from models.inkling2.shape import CARDS, LOGIT_CAP, TOKENS
from models.inkling2.talk import Sampling

MASS_BITS = 40  # 200,058 tokens of at most 2^40 stay under 2^58
_WORD = 0xFFFFFFFF
_BELOW_ONE = 1.0 - 2.0**-24


def filtered(s: Sampling) -> bool:
    """Temperature 0 takes the best token, whatever filters came with it (clients often send top_p beside it)."""
    return s.temperature > 0.0 and (s.top_k > 0 or s.top_p < 1.0 or s.min_p > 0.0)


def softcap(raw: Tensor) -> Tensor:
    """The model's own logits from the head's product (DESIGN.md section 2), FP32."""
    return LOGIT_CAP * torch.tanh(raw.float() / LOGIT_CAP)


# -- noise ----------------------------------------------------------------------------------------


def _mix(x: Tensor) -> Tensor:
    """mix32 of drafting/kernels/v41dk23/pick.cuh on int64 that hold 32-bit words."""
    x = ((x ^ (x >> 16)) * 0x7FEB352D) & _WORD
    x = ((x ^ (x >> 15)) * 0x846CA68B) & _WORD
    return x ^ (x >> 16)


def place_seed(seed: int, place: int) -> int:
    """row_seed of pick.cuh: a conversation's 64-bit seed and the position of the chosen token."""
    low, high = torch.tensor(seed & _WORD), torch.tensor((seed >> 32) & _WORD)
    return int(_mix(_mix(low ^ _mix(high ^ 0x9E3779B9)) ^ (place & _WORD)))


def noise(seed: int, place: int, tokens: Tensor) -> Tensor:
    return gumbel(place_seed(seed, place), tokens)


def gumbel(seeds: int | Tensor, tokens: Tensor) -> Tensor:
    """Gumbel numbers, FP32, for the tokens at one place, or at several: seeds [places, 1] (int64, each place's place_seed) and the numbers [places, tokens]. The uniform number is taken near 0
    and turned (-log1p(-u)): the largest noise decides, and there FP32 resolves 2^-32 near 0 but only 2^-24 near 1."""
    h = _mix(_mix(tokens.long() ^ seeds) ^ ((seeds + 0x6A09E667) & _WORD))
    u = ((h.float() + 0.5) * 2.0**-32).clamp(max=_BELOW_ONE)
    return -torch.log(-torch.log1p(-u))


# -- cutoffs --------------------------------------------------------------------------------------


def key(values: Tensor) -> Tensor:
    """FP32 to integers 0 .. 2^32 - 1 in the same order; -0 and +0 are one value."""
    bits = (values.float() + 0.0).contiguous().view(torch.int32).long()
    return torch.where(bits < 0, ~bits & 0x7FFFFFFF, bits | 0x80000000)


def mass(values: Tensor, best: float) -> Tensor:
    return torch.round(torch.exp(values.float() - best) * 2.0**MASS_BITS).long()


def cutoff(keys: list[Tensor], weights: list[Tensor], need: int) -> int:
    """The largest key t with sum(weight where key >= t) >= need; 0 if all together weigh less.

    One byte of t a pass: each card adds its weights into 256 boxes, the boxes are summed over the cards, and all cards read off the
    same byte. Four passes, whatever the values are.
    """
    above, prefix = 0, 0
    for shift in (24, 16, 8, 0):
        boxes = torch.zeros(256, dtype=torch.int64)
        for k, w in zip(keys, weights, strict=True):
            here = (k >> (shift + 8)) == prefix
            boxes += torch.zeros_like(boxes).index_add_(0, ((k >> shift) & 255)[here].cpu(), w[here].cpu())
        reach = above + boxes.flip(0).cumsum(0).flip(0)  # weight of everything in this box or higher
        enough = (reach >= need).nonzero()
        if not len(enough):
            return 0
        box = int(enough[-1])
        above = int(reach[box] - boxes[box])
        prefix = (prefix << 8) | box
    return prefix


def _lowest_kept(shards: list[Tensor], s: Sampling, total: Callable[[list[int]], int]) -> int:
    """The key of the lowest value that stays. `shards`: values over the temperature. `total` adds one integer a card."""
    keys = [key(v) for v in shards]
    best = max(float(v.max()) for v in shards)
    low = 0
    if s.min_p > 0.0:
        low = int(key(torch.tensor(best) + torch.log(torch.tensor(s.min_p))))
    if s.top_k > 0:
        low = max(low, cutoff(keys, [torch.ones_like(k) for k in keys], s.top_k))
    if s.top_p < 1.0:
        masses = [torch.where(k >= low, mass(v, best), 0) for k, v in zip(keys, shards, strict=True)]
        need = math.ceil(s.top_p * total([int(m.sum()) for m in masses]))
        low = max(low, cutoff(keys, masses, need))
    return low


# -- the choice -----------------------------------------------------------------------------------


def _best(shards: list[Tensor], starts: list[int]) -> int:
    """Largest value, lowest token on a tie, from one (value, token) a card."""
    pairs = [(float(v.max()), -(start + int(torch.argmax(v)))) for v, start in zip(shards, starts, strict=True)]
    return -max(pairs)[1]


def choose_on_cards(shards: list[Tensor], s: Sampling, place: int) -> int:
    """`shards`: each card's logits after the softcap, FP32, one behind the other from token 0; rows without a token are ignored."""
    starts, cut, at = [], [], 0
    for v in shards:
        n = max(0, min(len(v), TOKENS - at))
        if n:
            starts.append(at)
            cut.append(v[:n].float())
        at += len(v)
    if s.temperature == 0.0:
        return _best(cut, starts)
    values = [v / s.temperature for v in cut]
    low = _lowest_kept(values, s, sum) if filtered(s) else 0
    drawn = []
    for v, start in zip(values, starts, strict=True):
        g = noise(s.seed, place, torch.arange(start, start + len(v), device=v.device))
        drawn.append(torch.where(key(v) >= low, v + g, -torch.inf))
    return _best(drawn, starts)


def choose(logits: Tensor, s: Sampling, place: int) -> int:
    """The token that follows a row: `logits` [V] after the softcap, `place` the position the token will have."""
    return choose_on_cards([logits], s, place)


def quarters(logits: Tensor, cards: int = CARDS) -> list[Tensor]:
    size = -(-len(logits) // cards)
    return [logits[i * size : (i + 1) * size] for i in range(cards)]


# -- the check ------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Checked:
    """What a round has written: the drafts that were kept and one token of the target's own behind them."""

    tokens: tuple[int, ...]

    @property
    def kept(self) -> int:
        return len(self.tokens) - 1


def check(logits: Tensor, drafts: list[int], s: Sampling, pos: int) -> Checked:
    """`logits` [live, V]: row i stands at position pos + i, holds the certain token (i = 0) or draft i - 1, and chooses the token of
    place pos + i + 1."""
    if len(logits) != len(drafts) + 1:
        raise ValueError(f"{len(logits)} rows check {len(logits) - 1} drafts, got {len(drafts)}")
    out: list[int] = []
    for i, row in enumerate(logits):
        out.append(choose(row, s, pos + i + 1))
        if i < len(drafts) and out[-1] != drafts[i]:
            break
    return Checked(tuple(out))
