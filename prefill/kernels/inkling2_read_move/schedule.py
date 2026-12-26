# SPDX-License-Identifier: Apache-2.0
"""The 97 launches of read_move.cu for a chunk through the whole model, and which of them makes which query's products with the completed blocks.

Launch 2 l stands before the attention of layer l, launch 2 l + 1 before its experts, launch 96 is the end. A launch has room for three queries, its own and later
ones; a query's products are made as late as that allows. A stage's cut changes nothing here: the launch at the cut is played on both boards, there with its sum
(queries 0, next 0), here from the landing set.
"""
from __future__ import annotations

from dataclasses import dataclass

LAYERS, BLOCK_LAYERS, ROOM, PLACES = 48, 6, 3, 6
FEATURES = (5, 11, 17, 23, 29, 35, 41)  # layers before which the partial sum is a feature; the eighth is the end's own result


@dataclass(frozen=True)
class Launch:
    number: int
    layer: int  # 48: the end
    experts: bool  # before the experts of the layer, otherwise before its attention
    set: bool  # the convolution's result opens a new partial sum
    done: int  # completed blocks in the mix
    completes: bool  # the partial sum becomes block `done`
    queries: int
    feature: int | None
    place: tuple[int, ...]  # where in `ahead` its queries lie
    later: tuple[tuple[int, int], ...]  # (launch, query of it) whose products are made here
    later_place: tuple[int, ...]


def launches() -> tuple[Launch, ...]:
    bare = []
    for n in range(2 * LAYERS + 1):
        layer, experts = divmod(n, 2)
        starts = layer < LAYERS and layer % BLOCK_LAYERS == 0
        bare.append(dict(
            number=n, layer=layer, experts=bool(experts), set=bool(experts) and starts, done=(layer + BLOCK_LAYERS - 1 + experts) // BLOCK_LAYERS,
            completes=starts and not experts, queries=3 if layer % BLOCK_LAYERS == BLOCK_LAYERS - 1 and not experts else 1,
            feature=FEATURES.index(layer) if layer in FEATURES and not experts else None,
        ))
    room = [ROOM - b["queries"] for b in bare]
    later: list[list[tuple[int, int]]] = [[] for _ in bare]
    for b in reversed(bare):
        if b["done"] == 0:
            continue  # the partial sum alone: no product with a completed block
        for q in reversed(range(b["queries"])):
            maker = next(n for n in range(b["number"] - 1, -1, -1) if room[n] and bare[n]["done"] + bare[n]["completes"] == b["done"])
            room[maker] -= 1
            later[maker].insert(0, (b["number"], q))
    free, at, out = list(range(PLACES)), {}, []
    for b in bare:
        mine = tuple(at.pop((b["number"], q)) for q in range(b["queries"])) if b["done"] else ()
        places = []
        for query in later[b["number"]]:  # its own places are still being read while the later ones are written
            places.append(free.pop(0))
            at[query] = places[-1]
        free += mine
        out.append(Launch(**b, place=mine, later=tuple(later[b["number"]]), later_place=tuple(places)))
    if at:
        raise AssertionError(f"made and never used: {at}")
    return tuple(out)
