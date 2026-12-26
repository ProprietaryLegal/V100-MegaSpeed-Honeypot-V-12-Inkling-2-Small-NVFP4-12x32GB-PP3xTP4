# SPDX-License-Identifier: Apache-2.0
"""One layer's experts for the four cards of a board, from the published file to four `.experts` files.

Everything streams: the four blocks of DESIGN.md 3.1 come one behind the other, each with the expert as its outermost index, so a part of
experts is read, turned on the card and appended to each of the four files. One part is read ahead, one is on the card, one is being written.
"""
from __future__ import annotations

import mmap
import os
from collections import deque
from collections.abc import Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from models.inkling2 import shape as s
from models.inkling2.pack.published import PAGE, Published, Tensor, pread_direct
from models.inkling2.pack.tiles import fragment, tiles
from models.inkling2.pack.whole import Whole

SLOTS = 4
# Published tensor, experts a part (64 or 85 MB, whole pages for every card): the order of the blocks in the file.
BLOCKS = (("w13_weight", 8), ("w13_weight_scale", 48), ("w2_weight", 16), ("w2_weight_scale", 96))
PART = 8 * 2 * s.INNER * s.HIDDEN // 2


@dataclass(frozen=True)
class Scales:
    """What the scale bytes (FP8 e4m3) of a tensor hold. The kernels widen positive normal numbers only: all but `normal` must be 0."""

    count: int
    zero: int
    subnormal: int
    negative: int
    nan: int
    smallest: int  # byte
    largest: int

    @staticmethod
    def of(seen: list[int]) -> Scales:
        """From how often each of the 256 bytes occurs."""
        there = [b for b, n in enumerate(seen) if n]
        return Scales(sum(seen), seen[0] + seen[0x80], sum(seen[1:8]) + sum(seen[0x81:0x88]), sum(seen[0x80:]), seen[0x7F] + seen[0xFF], there[0], there[-1])


@dataclass(frozen=True)
class Part:
    source: Tensor
    first: int
    experts: int

    @property
    def one(self) -> int:
        return self.source.bytes // s.EXPERTS


def cards(name: str, x: torch.Tensor) -> torch.Tensor:
    """A part as published, [experts, bytes], to [4 cards, experts, bytes] in the order of the pack."""
    e = x.shape[0]
    if name == "w13_weight":
        x = fragment(x.view(torch.int64).view(e, 2 * s.INNER, s.HIDDEN // 16))
    elif name == "w2_weight":
        x = fragment(x.view(torch.int64).view(e, s.HIDDEN, s.INNER // 16))
    else:
        x = x.view(e, s.HIDDEN if name.startswith("w2") else 2 * s.INNER, -1)
    along = 2 if name.startswith("w2") else 1  # w2 is cut along its inputs, w13 along its outputs
    return torch.stack([tiles(c).contiguous() for c in x.chunk(s.CARDS, along)]).view(torch.uint8).view(s.CARDS, e, -1)


def ahead(pool: ThreadPoolExecutor, readers: ThreadPoolExecutor, fds: dict[Path, int], parts: Iterator[Part], slots: list[torch.Tensor]) -> Iterator[tuple[Part, torch.Tensor]]:
    """The parts in order, each in a slot that stays valid until the next one is asked for."""

    def fill(p: Part, slot: torch.Tensor) -> torch.Tensor:
        return pread_direct(readers, fds[p.source.file], slot, p.source.at + p.one * p.first, p.one * p.experts)

    waiting: deque[tuple[Part, torch.Tensor, Future[torch.Tensor]]] = deque()
    for slot in slots:
        if (p := next(parts, None)) is not None:
            waiting.append((p, slot, pool.submit(fill, p, slot)))
    while waiting:
        p, slot, data = waiting.popleft()
        yield p, data.result().view(p.experts, p.one)
        if (p := next(parts, None)) is not None:
            waiting.append((p, slot, pool.submit(fill, p, slot)))


def pages(size: int, device: torch.device) -> torch.Tensor:
    """Host memory that starts on a page, as O_DIRECT wants it; pinned if a card is to fetch from it."""
    return torch.empty(size, dtype=torch.uint8, pin_memory=True) if device.type == "cuda" else torch.frombuffer(mmap.mmap(-1, size), dtype=torch.uint8)


class Packer:
    """Holds the buffers and threads; `layer` packs one layer. On a card a part of experts is turned at once, on the processor expert by expert
    in several threads: one expert fits a core's cache."""

    def __init__(self, src: Published, out: Path, device: torch.device, turners: int = 8) -> None:
        self.src, self.out, self.device = src, out, device
        self.reads, self.writes = ([pages(PART + 2 * PAGE, device) for _ in range(SLOTS)] for _ in range(2))
        self.prefetch, self.readers, self.turners = ThreadPoolExecutor(1), ThreadPoolExecutor(4), ThreadPoolExecutor(turners)
        self.writers = [ThreadPoolExecutor(1) for _ in range(s.CARDS)]  # one thread a file keeps its order

    def turn(self, name: str, x: torch.Tensor, to: torch.Tensor) -> torch.Tensor | None:
        """`x` [experts, bytes] as published, `to` [4 cards, experts, bytes] as packed. For scales: how often each byte occurs."""
        if self.device.type == "cuda":
            x = x.to(self.device)
            to.copy_(cards(name, x))
            return torch.bincount(x.view(-1), minlength=256).cpu() if name.endswith("scale") else None

        def one(e: int) -> torch.Tensor | None:
            to[:, e] = cards(name, x[e : e + 1].clone())[:, 0]  # the copy starts on a whole word
            return torch.bincount(x[e], minlength=256) if name.endswith("scale") else None

        seen = list(self.turners.map(one, range(len(x))))
        return torch.stack(seen).sum(0) if name.endswith("scale") else None

    def names(self, layer: int) -> list[str]:
        return [f"model.llm.layers.{layer}.mlp.experts.{n}" for n, _ in BLOCKS]

    def layer(self, layer: int) -> dict[str, dict[str, int]]:
        """Writes the four files; returns what the scales hold."""
        sources = [self.src.tensor(n) for n in self.names(layer)]
        parts = (Part(t, e, n) for t, (_, n) in zip(sources, BLOCKS) for e in range(0, s.EXPERTS, n))
        files = [Whole(self.out / s.pack_name(layer, r, "experts"), direct=True) for r in range(s.CARDS)]
        fds = {f: os.open(f, os.O_RDONLY | os.O_DIRECT) for f in {t.file for t in sources}}
        seen = {n: torch.zeros(256, dtype=torch.int64) for n, _ in BLOCKS if n.endswith("scale")}
        writing: list[list[Future[None]]] = [[] for _ in range(SLOTS)]
        for i, (p, data) in enumerate(ahead(self.prefetch, self.readers, fds, parts, self.reads)):
            name = p.source.name.rsplit(".", 1)[1]
            for w in writing[i % SLOTS]:
                w.result()
            slot = self.writes[i % SLOTS][: data.numel()].view(s.CARDS, p.experts, -1)
            if (n := self.turn(name, data, slot)) is not None:
                seen[name] += n
            writing[i % SLOTS] = [self.writers[r].submit(files[r].put, memoryview(slot[r].view(-1).numpy())) for r in range(s.CARDS)]
        for w in sum(writing, []):
            w.result()
        for fd in fds.values():
            os.close(fd)
        for w in [self.writers[r].submit(files[r].finish, s.ExpertPack().bytes) for r in range(s.CARDS)]:
            w.result()
        return {n: asdict(Scales.of(v.tolist())) for n, v in seen.items()}
