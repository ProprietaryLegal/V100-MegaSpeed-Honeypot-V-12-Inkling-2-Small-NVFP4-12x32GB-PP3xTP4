# SPDX-License-Identifier: Apache-2.0
"""One chunk through the kernels on one card, compared with the FP32 truth. Every function gives back what is wrong as a list of sentences."""
from __future__ import annotations

import ctypes
from dataclasses import dataclass

import torch

from bind import Library, ReadExperts, ReadRoute
from kit import Rows
from truth import Weights
from models.inkling2 import shape as s

GUARD, UNTOUCHED = 4096, 0x5A5A  # halves around an output that must stay as they are
LIMIT = 1_500_000_000  # clock ticks a block waits: a second


@dataclass(frozen=True)
class Chunk:
    """Rows first .. first + live - 1 of a text as a chunk of `rows` rows; behind them lies padding: NaN rows, routes to nowhere."""

    rows: int
    first: int
    live: int

    @property
    def span(self) -> slice:
        return slice(self.first, self.first + self.live)


def padded(t: torch.Tensor, c: Chunk, fill: float) -> torch.Tensor:
    out = torch.full((c.rows, *t.shape[1:]), fill, dtype=t.dtype, device=t.device)
    out[: c.live] = t[c.span]
    return out


def stream() -> int:
    return torch.cuda.current_stream().cuda_stream


def run(lib: Library, w: Weights, experts: torch.Tensor, given: Rows, c: Chunk, dirt: int = 0) -> tuple[torch.Tensor, list[str]]:
    """This card's part FP16 [live][4608], gathered from the four owners, and what the launches did that they must not do. `dirt`: what lies in the work memory before."""
    device = given.exact.device
    x, pick, weight = padded(given.x, c, float("nan")), padded(given.pick, c, -1), padded(given.weight, c, float("nan"))
    live = torch.tensor([c.live], dtype=torch.int32, device=device)
    size, quarter = lib.work_bytes(c.rows), c.rows // s.CARDS * s.HIDDEN
    work = torch.full((size + 2 * GUARD,), dirt, dtype=torch.uint8, device=device)
    inbox = torch.full((s.CARDS, quarter + 2 * GUARD), UNTOUCHED, dtype=torch.int16, device=device)
    out = (ctypes.c_void_p * 4)(*(t.data_ptr() + 2 * GUARD for t in inbox))
    late = torch.zeros(1, dtype=torch.int32).pin_memory()
    args = ReadExperts(experts.data_ptr(), w.up_gs.data_ptr(), w.down_gs.data_ptr(), x.data_ptr(), pick.data_ptr(), weight.data_ptr(), live.data_ptr(), out, work.data_ptr() + GUARD, c.rows,
                       late.data_ptr(), LIMIT)
    if rc := lib.experts(args, stream()):
        raise RuntimeError(f"CUDA error {rc}")
    torch.cuda.synchronize()
    said = [f"waited in vain for the inner values of tile {int(late) - 1}"] if int(late) else []
    if not bool((work[:GUARD] == dirt).all() and (work[GUARD + size :] == dirt).all()):
        said.append("wrote outside its work memory")
    whole = inbox[:, GUARD : GUARD + quarter].reshape(c.rows, s.HIDDEN)
    if not bool((inbox[:, :GUARD] == UNTOUCHED).all() and (inbox[:, GUARD + quarter :] == UNTOUCHED).all() and (whole[c.live :] == UNTOUCHED).all()):
        said.append("wrote outside the live rows")
    return whole[: c.live].view(torch.half), said


def apart(mine: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    """Relative error of every row; a row that is not finite is infinitely wrong."""
    e = (mine.float() - right).norm(dim=-1) / right.norm(dim=-1)
    return torch.where(e.isfinite(), e, torch.inf)


def route(lib: Library, given: Rows, c: Chunk, dirt: int = 0xFF) -> tuple[torch.Tensor, torch.Tensor, list[str]]:
    """pick and weight of the chunk's live rows, and what was written elsewhere. `dirt`: what lies in the work memory before; 0xFF are numbers that spoil every sum they get into."""
    device, size = given.exact.device, lib.route_bytes()
    x = padded(given.x, c, float("nan"))
    live = torch.tensor([c.live], dtype=torch.int32, device=device)
    pick = torch.full((c.rows, s.PICKS), -7, dtype=torch.int32, device=device)
    weight = torch.full((c.rows, s.PICKS), -7.0, device=device)
    work = torch.full((size + 2 * GUARD,), dirt, dtype=torch.uint8, device=device)
    args = ReadRoute(*(t.data_ptr() for t in (x, given.router, given.bias, live, pick, weight)), work.data_ptr() + GUARD, c.rows)
    if rc := lib.route(args, stream()):
        raise RuntimeError(f"CUDA error {rc}")
    torch.cuda.synchronize()
    said = [] if bool((pick[c.live :] == -7).all() and (weight[c.live :] == -7).all()) else ["wrote behind the live rows"]
    if not bool((work[:GUARD] == dirt).all() and (work[GUARD + size :] == dirt).all()):
        said.append("wrote outside its work memory")
    return pick[: c.live], weight[: c.live], said


def same_choice(pick: torch.Tensor, weight: torch.Tensor, right: tuple[torch.Tensor, torch.Tensor, torch.Tensor], near: float) -> list[str]:
    """Picks may differ from `right` (pick, weight, score of all 384) only between experts whose scores are closer than `near`; weights of the same expert by less than 8 near."""
    want, want_weight, score = right
    said = []
    if not bool(((pick >= 0) & (pick < s.EXPERTS)).all()):
        return ["an expert that does not exist"]
    order = score.gather(1, pick.long())
    if not bool((order[:, :-1] - order[:, 1:] > -near).all()):
        said.append("not in the order of the scores")
    if bool((pick.sort(1).values.diff(dim=1) == 0).any()):
        said.append("an expert twice")
    eighth = score.gather(1, want[:, 7:].long())
    if (late := (order < eighth - near).any(1)).any():
        said.append(f"{int(late.sum())} rows chose an expert that is not among the best")
    mine, his = (torch.zeros_like(score).scatter_(1, p.long(), w) for p, w in ((pick, weight), (want, want_weight)))
    both = (mine > 0) & (his > 0)
    same = both.sum(1) == s.PICKS
    off = float((mine - his)[same].abs().max()) if bool(same.any()) else float("inf")
    if not off < 8 * near:
        said.append(f"weights off by {off:.1e}")
    if bool(((weight.sum(1) - s.ROUTE_SCALE).abs() > 1e-5).any()):
        said.append("weights do not sum to 8")
    return said
