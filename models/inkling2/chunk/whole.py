# SPDX-License-Identifier: Apache-2.0
"""A stage's chunk of reading as one list of launches (engine/steps.py), and the same as recorded graphs: every size of chunk cut into pieces, which are launched one behind the other.

    stage A   fetch, enter (the tokens' rows); its layers
    stage B   fetch, enter (what has landed); its layers
    stage C   fetch, enter; its layers; the rows' keys and values for the drafter; and behind a prompt's last chunk the head, the first word, the drafter's first block

A graph serves every conversation, every place in it and every number of live rows: the kernels find them in the chunk's head. A round of writing may go between two pieces and never
inside one; so a piece has as many layers as a card works off in about 15 to 20 ms (plan.py).
"""
from __future__ import annotations

import dataclasses
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import torch

from models.inkling2.chunk.edges import Edge, Tail
from models.inkling2.chunk.plan import cut
from models.inkling2.engine import kernels as writing_kernels
from models.inkling2.engine.cards import reach
from models.inkling2.engine.packs import Held
from models.inkling2.engine.read_kernels import Attention, Experts
from models.inkling2.engine.read_moves import Moves
from models.inkling2.engine.stage import Stage
from models.inkling2.engine.steps import CHUNK, Launches, Step, nothing, steps
from models.inkling2.round.graphs import Graphs


@dataclass(frozen=True)
class Kernels:
    """A stage's kernels for its chunks, with what they keep on its cards."""

    layers: Launches
    attention: Attention
    moves: Moves


def kernels(stage: Stage, libs: Path, dense: writing_kernels.Dense, opened: bool = False) -> Kernels:
    """The stage's own launches of a chunk become these. dense: the two matrices of each layer, which a round's kernels use as well. opened: they stay opened beside that, 50 MB a layer and card."""
    if not isinstance(stage.weights, Held):
        raise ValueError("the experts' kernels need weights that are held in the cards' memory")
    reach(tuple(card.device for card in stage.cards))
    if not stage.weights.turned:
        stage.weights.reorder(writing_kernels.Experts(libs, stage.faults).reorder)
    stage.faults.open()
    largest, sites = max(stage.chunks), [c for four in stage.chunk_sites(0, min(stage.chunks)) for c in four]
    attention, moves, experts = Attention(libs, dense, largest, stay=opened), Moves(libs, sites, largest, stage.faults), Experts(libs, largest, stage.faults)
    for c in sites:
        attention.prepare(c)
    stage.chunk_launches = dataclasses.replace(CHUNK, start=moves.start, wide=attention.wide, attend=attention.attend, out=attention.out, settle_experts=moves.settle_experts,
                                               experts=experts.experts, settle_next=moves.settle_next)
    for card in stage.cards:
        torch.cuda.synchronize(card.device)
    return Kernels(stage.chunk_launches, attention, moves)


def launches(stage: Stage, rows: int) -> list[Step]:
    """From the first attention, whose inputs are there, to the state that leaves the stage's last layer."""
    return [step for step in steps(stage.chunk_launches, stage.chunk_sites(0, rows)) if step.name != "start"]


def whole(stage: Stage, rows: int, edge: Edge, tail: Tail | None) -> list[Step]:
    """With what stands around the layers in every chunk."""
    layers = launches(stage, rows)
    first, last = layers[0], layers[-1]
    begins = [Step("fetch", first.layer, first.sites, edge.fetch), Step("enter", first.layer, first.sites, edge.enter)] if edge.begins else []
    return [*begins, *layers, *(tail.rows(last.sites) if tail else [])]


def pieces(run: Sequence[Step], graphs: Sequence[range]) -> list[list[Step]]:
    """The launches by the layers of each graph. What stands before the first layer goes with it, what stands behind the last one with that one."""
    out: list[list[Step]] = [[] for _ in graphs]
    for step in run:
        out[next((k for k, layers in enumerate(graphs) if step.layer <= layers[-1]), len(graphs) - 1)].append(step)
    return out


class Chunks:
    """The graphs of a stage's chunks by their rows, all of them in one queue a card: `queues`, if they are given, are those of the stage's rounds."""

    def __init__(self, stage: Stage, queues: Mapping[torch.device, torch.cuda.Stream] | None = None, marks: bool = False, edge: Edge | None = None, tail: Tail | None = None) -> None:
        """marks: the cards' clocks are read before and behind every launch, otherwise at the ends of a piece only. edge: None, the layers alone."""
        self.queues = queues or {d: torch.cuda.Stream(d) for d in dict.fromkeys(card.device for card in stage.cards)}
        self.pieces = {rows: [self._recorded(piece, marks) for piece in pieces(whole(stage, rows, edge, tail) if edge else launches(stage, rows), cut(stage.layers, rows))] for rows in stage.chunks}

    def _recorded(self, piece: list[Step], marks: bool) -> Graphs:
        return Graphs([Step("begin", piece[0].layer, piece[0].sites, nothing), *piece], marks, self.queues)

    def start(self, rows: int) -> None:
        for graphs in self.pieces[rows]:
            graphs.start()

    def wait(self) -> None:
        for q in self.queues.values():
            q.synchronize()
