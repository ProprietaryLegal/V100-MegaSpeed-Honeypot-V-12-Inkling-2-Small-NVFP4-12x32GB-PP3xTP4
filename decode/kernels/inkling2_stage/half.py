# SPDX-License-Identifier: Apache-2.0
"""A layer in two launches in the place of the six older ones, for the layer check and the replay. The class itself is the engine's (models/inkling2/engine/halves.py).

    TREE/decode/kernels/inkling2_stage/half.py round.check SCENE --libs FOLDER ...      models.inkling2.round.check with every folder of libraries that
    TREE/decode/kernels/inkling2_stage/half.py round.replay SCENE --libs OLD NEW ...    holds libinkling2_stage.so using it; so old and new take turns in one run

HALVES=experts leaves the attention to the older launches, HALVES="attention first" the experts; the kinds and what each does stand in halves.WORK. In the arguments `@packs` is the folder with the packs and any other `@` the folder the program is started in.
PICKED=1 loads only the experts that the scene's rows choose; where no expert is, there is memory full of nonsense (round/sparse.py), so a wrong choice is no card
error. PATIENCE=100: every launch waits a hundred times as long for others, for runs under a checker, which slows them that much.
"""
from __future__ import annotations

import os
import runpy
import sys
from collections.abc import Mapping, Set
from pathlib import Path
from typing import Any

import torch

from models.inkling2.engine import clib
from models.inkling2.engine.bits import DenseBits
from models.inkling2.engine.halves import KINDS, HalfLayers, has, split  # noqa: F401  split: probe/inside.py
from models.inkling2.engine.kernels import Faults, exchanged
from models.inkling2.engine.steps import Launches
from models.inkling2.engine.writing import AFTER_ATTENTION, Site
from models.inkling2.round import board

LIBRARY = "libinkling2_stage.so"


class Words(Faults):
    """Faults makes a pinned tensor at every call, also when the word is there, and while a stream records none can be made. A check waits 0.15 s and not the product's 4, or PATIENCE times as long."""

    def __init__(self) -> None:
        super().__init__(200_000_000 * int(os.environ.get("PATIENCE", "1")))

    def word(self, c: Site, library: str) -> torch.Tensor:
        have = self._words.get((c.card.stage, c.card.r, library))
        return super().word(c, library) if have is None else have


class Letters:
    """Where the other three cards' parts come in and where this card's go: the board's own mailboxes. through.py has others."""

    def mail(self, c: Site, epoch: int) -> torch.Tensor:
        """[4 cards][8 rows][4608]: the parts of the half before."""
        return c.round.mail[epoch]

    def out(self, c: Site, epoch: int) -> list[torch.Tensor]:
        """This card's place [8 rows][4608] in each of the three others' mail for the half that follows."""
        return [box[epoch, c.card.r] for i, box in enumerate(c.mails) if i != c.card.r]


class Halves(HalfLayers):
    """The engine's, with letters that may lie elsewhere, and only the halves in `names`."""

    def __init__(self, folder: Path, sites: list[Site], old: Launches, names: Set[str], placed: Mapping[tuple[int, int], torch.Tensor | int], faults: Faults) -> None:
        if not names or not names <= KINDS:
            raise ValueError(f"HALVES: some of {' '.join(sorted(KINDS))}, not {names}")
        self.names, self.letters = names, Letters()
        super().__init__(folder, sites, old, placed, faults, lambda half: half[0] in names and has(half))

    def _settle(self, c: Site, epoch: int, which: str, copies: bool, **fields: Any) -> Any:
        if which == "next" and "experts" not in self.names:  # the older settle_experts comes behind this half, and reads the rows of the sum there
            fields["next_history"] = self.sites[c.layer + 1, c.card.r].slots.sum_history[0, AFTER_ATTENTION]
        return super()._settle(c, epoch, which, copies, **fields)

    def mail(self, c: Site, epoch: int) -> torch.Tensor:
        return self.letters.mail(c, epoch)

    def out(self, c: Site, epoch: int) -> list[torch.Tensor]:
        return self.letters.out(c, epoch)


def kernels(b: board.Board, names: Set[str], libs: Path, faults: Faults, wanted: dict[int, list[int]] | None, bits: DenseBits | int = 16) -> Launches:
    """board.kernels, and the halves in the places of the launches they do if the folder has them. The experts lie on the cards once for all folders."""
    sites = [c for layer in b.sites for c in layer]
    if not PLACED:
        PLACED.update(board.experts(b, libs, faults, wanted if os.environ.get("PICKED") else None))
    how = exchanged(set(names), libs, sites, PLACED, faults, bits)
    if not (libs / LIBRARY).exists():
        return how
    global LAST
    LAST = Halves(libs, sites, how, set(os.environ.get("HALVES", " ".join(KINDS)).split()), PLACED, faults)
    return LAST.launches(copies="check" in PROGRAM)


def filled(struct: type[Any], fields: dict[str, Any]) -> Any:
    """Libraries of other days take turns with this one. The attention's of 2026-12-25 has a field (`plain`) that this tree's engine does not give: 0. One whose header does not know a field yet does
    without it where it is null; where it is not, FILLED says so."""
    names = {n for n, _ in struct._fields_}
    return FILLED(struct, ({"plain": 0} if "plain" in names else {}) | {n: v for n, v in fields.items() if n in names or v is not None})


PLACED: dict[tuple[int, int], torch.Tensor | int] = {}  # of the one board that a program makes
LAST: Halves | None = None  # the newest one, for trace.py
FILLED = clib.filled
PROGRAM = sys.argv[1] if len(sys.argv) > 1 else ""

if __name__ == "__main__":
    board.kernels, clib.filled = kernels, filled
    here = Path.cwd()
    sys.argv = [f"models.inkling2.{PROGRAM}"] + [x.replace("@packs", os.environ["PACKS"]).replace("@", f"{here}/") for x in sys.argv[2:]]
    runpy.run_module(sys.argv[0], run_name="__main__")
