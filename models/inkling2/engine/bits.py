# SPDX-License-Identifier: Apache-2.0
"""In how many bits a weight the kernels keep a layer's two dense matrices: the wide one (queries, keys, values, bias, gate) and the out one, which makes what the attention adds to the
running sum. Rounding the out matrix costs the text more than all of the wide one: 57 % of the squared error of both at equal bits, with 29 % of the weights. Fewer bits in the first layers than
there and the whole text pays for it: with 8 everywhere, each weight simply to the nearest number, the products of layers 0 to 2 were farther from the maker's FP32 than his own BF16 run,
with 11 there and 8 behind them they are not (both MEASURED on 5,124 tokens, the first in layers 3 to 5, the second in all 48)."""
from __future__ import annotations

import argparse
import re
from dataclasses import dataclass
from typing import Literal, NamedTuple

EARLY = 3  # so many layers are the first ones
ENDS = 11  # the final head and the drafter have no fewer
FORMS = (8, 9, 11, 12)  # decode/kernels/inkling2_dense; and 16, which only reading knows
WORD = re.compile(r"(\d+)(?:/(\d+))?(?:,(\d+)(?:/(\d+))?)?")


class Pair(NamedTuple):
    """Of one layer."""

    wide: int
    out: int

    def __str__(self) -> str:
        return f"{self.wide} bits" if self.wide == self.out else f"{self.wide} and {self.out} bits (wide and out)"


@dataclass(frozen=True)
class DenseBits:
    """early: in the first layers; late: from layer EARLY on."""

    early: Pair
    late: Pair

    def __post_init__(self) -> None:
        if not {*self.early, *self.late} <= {*FORMS, 16}:
            raise ValueError(f"the dense kernels know weights of {', '.join(map(str, FORMS))} and 16 bits, not of {self}")

    @classmethod
    def of(cls, word: str) -> DenseBits:
        """`11`: everywhere; `8/9`: everywhere 8 in the wide matrix and 9 in the out matrix; `11,8/9`: that from layer EARLY on, 11 before."""
        found = WORD.fullmatch(word)
        if not found:
            raise argparse.ArgumentTypeError(f"{word}: 11, or 8/9, or 11,8/9")
        wide, out, late_wide, late_out = (int(n) if n else None for n in found.groups())
        early = Pair(wide, out or wide)
        try:
            return cls(early, Pair(late_wide, late_out or late_wide) if late_wide else early)
        except ValueError as why:
            raise argparse.ArgumentTypeError(f"{word}: {why}") from why

    @classmethod
    def all(cls, bits: int) -> DenseBits:
        return cls(Pair(bits, bits), Pair(bits, bits))

    def at(self, layer: int, which: Literal["wide", "out"]) -> int:
        return getattr(self.early if layer < EARLY else self.late, which)

    @property
    def ends(self) -> int:
        """Of the final head's and the drafter's matrices."""
        return max(ENDS, *self.early)

    @property
    def writes(self) -> bool:
        """The multiply of a round knows them."""
        return 16 not in (*self.early, *self.late)

    def __str__(self) -> str:
        return str(self.early) if self.early == self.late else f"{self.early} before layer {EARLY} and {self.late} from there on"
