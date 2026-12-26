# SPDX-License-Identifier: Apache-2.0
"""How far the drafter's guesses and the copies out of the conversation are believed before the runner has counted for itself (run/guesses.h joins them, run/rows.h has the C side)."""
from __future__ import annotations

import ctypes as ct
from dataclasses import dataclass

from models.inkling2.talk import MATCH, OTHER, SURE

LONGEST, BOXES = MATCH[-1], len(SURE) + 1
Three = tuple[float, float, float]  # by what the other source says about the same place: nothing, the same, another (talk.OTHER)


class TrustC(ct.Structure):
    _fields_ = [("drafter", ct.c_float * len(OTHER) * BOXES), ("copy", ct.c_float * len(OTHER) * (LONGEST + 1)), ("early", ct.c_float * (LONGEST + 1)), ("unheard", ct.c_float), ("weight", ct.c_float)]


@dataclass(frozen=True)
class Trust:
    """How often a source's word for a place is right if everything before it was. 0: it is never used."""

    drafter: tuple[Three, ...]  # by its own chance, the boxes of talk.SURE
    copy: tuple[Three, ...]  # by how many tokens before the place agree, 0 to 32
    early: tuple[float, ...]  # the copy's while the drafter's block has not come: it is used only if it is better than
    unheard: float  # the drafter's, with which stage C can compare by itself meanwhile
    weight: float  # the figures above count like so many cases beside those that the runner counts

    def c(self) -> TrustC:
        if (len(self.drafter), len(self.copy), len(self.early)) != (BOXES, LONGEST + 1, LONGEST + 1) or self.weight <= 0:
            raise ValueError("a table of trust of another shape")
        t = TrustC(unheard=self.unheard, weight=self.weight)
        for to, some in ((t.drafter, self.drafter), (t.copy, self.copy)):
            for i, three in enumerate(some):
                to[i][:] = three
        t.early[:] = self.early
        return t

    @classmethod
    def as_it_says(cls) -> Trust:
        """The drafter as sure as it says itself, and no copies: for stages that are played."""
        edges = (0.0, *SURE, 1.0)
        none = (0.0,) * (LONGEST + 1)
        return cls(tuple(((a + b) / 2,) * 3 for a, b in zip(edges, edges[1:])), ((0.0,) * 3,) * (LONGEST + 1), none, 0.0, 1e9)


def _by_match(*steps: tuple[int, float]) -> tuple[float, ...]:
    """(from so many tokens on, a value), growing; 0 before the first."""
    return tuple(next((v for n, v in reversed(steps) if m >= n), 0.0) for m in range(LONGEST + 1))


# Initial probabilities, not observations from the running server. The draft
# estimates use twelve draws at temperature 1 on public code and an opinion.
# Use the fixed release defaults below for copies. Each installation updates
# the estimates as it counts the guesses accepted on its own requests.
TRUST = Trust(
    drafter=((0.27, 0.78, 0.32), (0.31, 0.78, 0.32), (0.32, 0.78, 0.32), (0.36, 0.78, 0.32), (0.40, 0.80, 0.36), (0.42, 0.80, 0.42), (0.44, 0.80, 0.43), (0.47, 0.80, 0.45), (0.52, 0.82, 0.47),
             (0.54, 0.84, 0.47), (0.64, 0.88, 0.50), (0.68, 0.90, 0.58), (0.72, 0.91, 0.68), (0.78, 0.92, 0.76), (0.83, 0.92, 0.76), (0.87, 0.94, 0.78), (0.967, 0.985, 0.85)),
    copy=tuple(zip(_by_match((4, 0.60), (6, 0.70), (8, 0.85), (12, 0.90), (24, 0.91), (32, 0.92)), _by_match((4, 0.94), (6, 0.96), (12, 0.965), (16, 0.975), (24, 0.98), (32, 0.985)),
                   _by_match((4, 0.12), (6, 0.18), (8, 0.22), (12, 0.48), (16, 0.50), (24, 0.56), (32, 0.58)))),
    early=_by_match((4, 0.65), (6, 0.73), (8, 0.82), (12, 0.89), (24, 0.91), (32, 0.92)),
    unheard=0.85,
    weight=100.0,
)
