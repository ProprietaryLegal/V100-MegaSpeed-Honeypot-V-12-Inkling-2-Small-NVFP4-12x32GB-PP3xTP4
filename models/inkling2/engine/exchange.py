# SPDX-License-Identifier: Apache-2.0
"""Kernels in the places of an engine's plain launches, in every stage at once."""
from __future__ import annotations

from collections.abc import Set
from pathlib import Path

import torch

from models.inkling2.engine import kernels, read_kernels
from models.inkling2.engine.bits import DenseBits
from models.inkling2.engine.cards import reach
from models.inkling2.engine.engine import Engine
from models.inkling2.engine.halves import HalfLayers
from models.inkling2.engine.packs import Held
from models.inkling2.engine.stage import Stage
from models.inkling2.engine.steps import ROUND

HALVES = frozenset({"halves"})


def exchange(engine: Engine, write: Set[str], read: Set[str], libs: Path, bits: DenseBits | int) -> None:
    for stage in engine.stages:
        if write == HALVES:
            halves(stage, libs)
        exchange_in(stage, write - HALVES, read, libs, bits, engine.largest)


def exchange_in(stage: Stage, write: Set[str], read: Set[str], libs: Path, bits: DenseBits | int, largest: int) -> None:
    """write, read: names of steps.Launches, for a round and for a chunk; what stands in the other places stays. bits: of a weight in the two dense matrices, which both use.
    largest: the largest chunk. With an experts' kernel the held experts are turned into the order that both read, and the plain launches read it too."""
    reach(tuple(card.device for card in stage.cards))
    weights, placed = stage.weights, {}
    held = isinstance(weights, Held)
    dense = kernels.Dense(libs, bits, None if held else 1)
    if "experts" in write | read:
        if not isinstance(weights, Held):
            raise ValueError("the experts' kernels need weights that are held in the cards' memory")
        if not weights.turned:
            weights.reorder(kernels.Experts(libs, stage.faults).reorder)
        placed = {(layer, r): weights.whole(layer, r) for layer in stage.layers for r in range(len(stage.cards))}
    if write:
        if stage.round_launches is not ROUND:
            raise ValueError("a round's kernels are exchanged together, once")
        stage.write_kernels |= write
        stage.round_launches = kernels.exchanged(set(write), libs, [c for sites in stage.round_sites(0) for c in sites], placed, stage.faults, dense)
    if read:
        stage.read_kernels |= read
        every = [c for sites in stage.chunk_sites(0, min(stage.chunks)) for c in sites]
        stage.chunk_launches = read_kernels.exchanged(set(read), libs, dense, largest, stage.faults, every, dense.layers, stage.chunk_launches)
    for card in stage.cards:
        torch.cuda.synchronize(card.device)


def halves(stage: Stage, libs: Path) -> None:
    """A layer in two launches (halves.py), for rounds of at most four rows, in the places of all five writing kernels, which must stand there: the two use their tables, buffers and matrices of 11
    bits."""
    sites, weights = [c for layer in stage.round_sites(0) for c in layer], stage.weights
    if not isinstance(weights, Held):
        raise ValueError("the experts' kernels need weights that are held in the cards' memory")
    placed = {(c.layer, c.card.r): weights.whole(c.layer, c.card.r) for c in sites}
    stage.round_launches = HalfLayers(libs, sites, stage.round_launches, placed, stage.faults).launches(copies=True)  # copies: a probe looks at what no longer has to be in memory
