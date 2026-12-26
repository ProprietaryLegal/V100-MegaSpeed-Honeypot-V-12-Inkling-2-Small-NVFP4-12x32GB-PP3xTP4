# SPDX-License-Identifier: Apache-2.0
"""learnt.py : the dense weights in few bits, rounded so that their errors cancel on real inputs. The format is that of inkling2_dense with 9 and 8 bits, unchanged: whole numbers to `most`
(255, 127; here also 63, 31) times a factor for every 32 neighbouring inputs of a row, (1 + m / 32) 2^(b - 7), and a power of two for the row.

The rule (GPTQ, Frantar and others, arXiv 2210.17323; its method, no code of theirs): the inputs are gone through one after another; what rounding one weight does to the row's results is led on into the
weights that are not rounded yet, as far as their inputs go along with this one's: with C = x^T x over real rows (cov.py) and U the upper Cholesky factor of C's inverse, weights j > i change
by - error / U[i, i] * U[i, j]. Groups of 32 come in the order of their inputs' strength, the strongest first, because the first ones find the most weights that can still make good for them.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

TOGETHER, BLOCK = 32, 128


def table(device: torch.device) -> torch.Tensor:
    return torch.tensor([(1 + m / 32) * 2.0 ** (b - 7) for b in range(8) for m in range(32)], dtype=torch.float32, device=device)


@dataclass(frozen=True)
class Rounded:
    """weight = code * factor * power. In the order of the inputs as they are."""

    code: torch.Tensor  # int16 [rows, inputs]
    factor: torch.Tensor  # uint8 [rows, inputs / 32]: bits 7 to 5 b, bits 4 to 0 m
    power: torch.Tensor  # FP32 [rows]

    def within(self, bits: torch.Tensor, top: int) -> Rounded:
        """The same weights as numbers of the format of `top` bits, 8 or 9: what was rounded to fewer bits [rows] is there, too, with codes that are multiples of 2, 4, ... So the kernel for more bits
        says how good fewer would be before there is one for them."""
        by = 2 ** (top - bits.to(self.code.device))
        return Rounded((self.code * by[:, None]).short(), self.factor, self.power / by)

    def values(self) -> torch.Tensor:
        """As the kernel multiplies them: code times factor rounded once to FP16, then the row's power of two, FP32."""
        f = table(self.code.device)[self.factor.long()].repeat_interleave(TOGETHER, 1)
        return (self.code * f).half().float() * self.power[:, None]


Most = int | torch.Tensor  # the largest code: one for all rows, or [rows]


def powers(w: torch.Tensor, most: Most) -> torch.Tensor:
    """Of each row the smallest power of two that leaves every factor it needs within the table."""
    need = w.abs().amax(1).clamp_min(1e-30) / (most + 0.499) / 1.96875
    return torch.exp2(torch.ceil(torch.log2(need)))


def factors(some: torch.Tensor, most: Most, steps: torch.Tensor) -> torch.Tensor:
    """[rows, 32], already divided by the row's power of two -> which factor: the smallest with which the largest of them becomes `most` or less."""
    return torch.searchsorted(steps, some.abs().amax(1) / (most + 0.499)).clamp_max(255)


def plain(w: torch.Tensor, most: Most) -> Rounded:
    """Every weight to the nearest number there is: what prepare.cu does."""
    steps, power, top = table(w.device), powers(w, most), torch.as_tensor(most, device=w.device).expand(w.shape[0])[:, None]
    v = (w / power[:, None]).unflatten(1, (-1, TOGETHER))
    at = torch.searchsorted(steps, (v.abs().amax(2) / (top + 0.499)).contiguous()).clamp_max(255)
    code = (v / steps[at][..., None]).round().flatten(1)
    return Rounded(torch.minimum(torch.maximum(code, -top), top).short(), at.byte(), power)


def leads(c: torch.Tensor, damp: float) -> tuple[torch.Tensor, torch.Tensor]:
    """C [k, k] FP32 -> (the order of the inputs, U in that order)."""
    k, strength = c.shape[0], c.diagonal().unflatten(0, (-1, TOGETHER)).sum(1)
    order = (strength.argsort(descending=True)[:, None] * TOGETHER + torch.arange(TOGETHER, device=c.device)).flatten()
    h = c[order][:, order].double()
    h.diagonal().add_(damp * h.diagonal().mean())
    inverse = torch.cholesky_inverse(torch.linalg.cholesky(h))
    del h
    return order, torch.linalg.cholesky(inverse, upper=True).float()


def learnt(w: torch.Tensor, order: torch.Tensor, lead: torch.Tensor, most: Most) -> Rounded:
    """w [rows, k] FP32."""
    rows, k = w.shape
    steps, power = table(w.device), powers(w, most)
    v = (w / power[:, None])[:, order]
    code, which = torch.empty(rows, k, dtype=torch.int16, device=w.device), torch.empty(rows, k // TOGETHER, dtype=torch.uint8, device=w.device)
    for a in range(0, k, BLOCK):
        b = min(a + BLOCK, k)
        part, u, errors = v[:, a:b].clone(), lead[a:b, a:b], torch.empty(rows, b - a, device=w.device)
        for i in range(b - a):
            if i % TOGETHER == 0:
                at = factors(part[:, i : i + TOGETHER], most, steps)
                which[:, (a + i) // TOGETHER], f = at.byte(), steps[at]
            now = part[:, i]
            q = torch.clamp((now / f).round(), -most, most)
            code[:, a + i] = q.short()
            errors[:, i] = (now - (q * f)) / u[i, i]
            if i + 1 < b - a:
                part[:, i + 1 :].addr_(errors[:, i], u[i, i + 1 :], alpha=-1)
        if b < k:
            v[:, b:].addmm_(errors, lead[a:b, b:], alpha=-1)
    back = torch.empty_like(order)
    back[order] = torch.arange(k, device=order.device)
    groups = order[::TOGETHER] // TOGETHER
    where = torch.empty_like(groups)
    where[groups] = torch.arange(len(groups), device=order.device)
    return Rounded(code[:, back], which[:, where], power)


def whole(triangle: torch.Tensor, device: torch.device) -> torch.Tensor:
    """cov.py's lower triangle as the matrix it stands for."""
    k = int((8 * len(triangle) + 1) ** 0.5 - 1) // 2
    m = torch.zeros(k, k, device=device)
    m[torch.ones(k, k, dtype=torch.bool, device=device).tril()] = triangle.to(device)
    return m + m.tril(-1).T


def off(w: torch.Tensor, r: Rounded, x: torch.Tensor) -> torch.Tensor:
    """The error of the results over their size, for each row of the matrix over all rows x: squares, [2, rows]."""
    d = r.values() - w
    return torch.stack([(x @ d.T).square().sum(0), (x @ w.T).square().sum(0)])
