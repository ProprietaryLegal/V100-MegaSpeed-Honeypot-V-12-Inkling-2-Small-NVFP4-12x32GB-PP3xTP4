# SPDX-License-Identifier: Apache-2.0
"""What one stage gives the next: through pinned host memory always, because direct copies between boards on different root ports arrive damaged.

The stage on the other side of a border may also run at another time, on the same board perhaps: then what crosses is kept in a `Ledger`, which is a file between
two processes, and goes through the same pinned memory on both sides. Every wait ends: `Late` names who did not come.
"""
from __future__ import annotations

import json
import math
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from models.inkling2 import shape as s

ALIGN = 512


class Late(RuntimeError):
    """A card did not finish in time. Nothing is tried again."""


def mark(device: torch.device) -> torch.cuda.Event:
    """An event behind everything this device has been given so far."""
    event = torch.cuda.Event()
    event.record(torch.cuda.current_stream(device))
    return event


def wait(event: torch.cuda.Event, what: str, seconds: float) -> None:
    until = time.monotonic() + seconds
    while not event.query():
        if time.monotonic() > until:
            raise Late(f"{what}: not done after {seconds:.0f} s")
        time.sleep(20e-6)


class Road:
    """Pinned memory between one sending card and those that take its tensors. The bytes arrive as they were sent."""

    def __init__(self, size: int, seconds: float) -> None:
        self.pin, self.seconds = torch.empty(size, dtype=torch.uint8, pin_memory=True), seconds
        self.taken: list[tuple[torch.cuda.Event, str]] = []

    def _places(self, like: list[torch.Tensor]) -> list[torch.Tensor]:
        """Room in the pinned memory for tensors like these, once their last content has been read."""
        for event, who in self.taken:
            wait(event, f"{who} taking", self.seconds)
        self.taken, at, hosts = [], 0, []
        for t in like:
            size = t.numel() * t.dtype.itemsize
            hosts.append(self.pin[at : at + size].view(t.dtype).view(t.shape))
            at += math.ceil(size / ALIGN) * ALIGN
        return hosts

    def send(self, what: str, sources: list[torch.Tensor]) -> list[torch.Tensor]:
        """The sending card's tensors, arrived in the pinned memory."""
        hosts = self._places(sources)
        for host, t in zip(hosts, sources):
            host.copy_(t, non_blocking=True)
        wait(mark(sources[0].device), f"{what}: {sources[0].device} sending", self.seconds)
        return hosts

    def lay(self, kept: list[torch.Tensor]) -> list[torch.Tensor]:
        """The same from host memory: what a card sent at another time."""
        hosts = self._places(kept)
        for host, t in zip(hosts, kept):
            host.copy_(t)
        return hosts

    def take(self, what: str, hosts: list[torch.Tensor], targets: list[list[torch.Tensor]]) -> None:
        for group in targets:
            for host, t in zip(hosts, group, strict=True):
                t.copy_(host, non_blocking=True)
            self.taken.append((mark(group[0].device), f"{what}: {group[0].device}"))


@dataclass
class Ledger:
    """What has crossed a border, in order: for every crossing its name and the four roads' tensors. Two stages that run the same work name their crossings alike;
    a stage that asks for another one than comes next has been given other work, and that is an error."""

    crossings: list[tuple[str, list[list[torch.Tensor]]]] = field(default_factory=list)
    read: int = 0

    def add(self, what: str, roads: list[list[torch.Tensor]]) -> None:
        self.crossings.append((what, [[t.clone() for t in hosts] for hosts in roads]))

    def next(self, what: str) -> list[list[torch.Tensor]]:
        if self.read == len(self.crossings):
            raise EOFError(f"the stage before has sent {self.read} times and nothing for: {what}")
        name, roads = self.crossings[self.read]
        if name != what:
            raise ValueError(f"crossing {self.read} is '{name}', this stage expects '{what}'")
        self.read += 1
        return roads

    def save(self, path: Path) -> None:
        flat = {f"{n}.{r}.{i}": t for n, (_, roads) in enumerate(self.crossings) for r, hosts in enumerate(roads) for i, t in enumerate(hosts)}
        save_file(flat, path, {"names": json.dumps([name for name, _ in self.crossings])})

    @classmethod
    def load(cls, path: Path) -> Ledger:
        with safe_open(path, "pt") as f:
            names, parts = json.loads(f.metadata()["names"]), sorted(tuple(int(x) for x in key.split(".")) for key in f.keys())
            found: list[list[list[torch.Tensor]]] = [[[] for _ in range(s.CARDS)] for _ in names]
            for n, r, i in parts:
                found[n][r].append(f.get_tensor(f"{n}.{r}.{i}"))
        return cls(list(zip(names, found)))


class Border:
    """Between two stages, a road for each card. `sends` and `takes` say which of the two are in this process; if one is not, `kept` is what crosses."""

    def __init__(self, size: int, seconds: float, sends: bool, takes: bool) -> None:
        self.roads, self.sends, self.takes = [Road(size, seconds) for _ in range(s.CARDS)], sends, takes
        self.kept: Ledger | None = None

    def cross(self, what: str, sources: Callable[[int], list[torch.Tensor]], targets: Callable[[int], list[list[torch.Tensor]]]) -> None:
        """sources(r): what card r of the stage before gives. targets(r): where that goes, one list for every card that takes it."""
        if (self.sends and self.takes) != (self.kept is None):
            raise ValueError(f"{what}: sent here {self.sends}, taken here {self.takes}, and {'a' if self.kept else 'no'} ledger")
        if self.sends:
            hosts = [road.send(what, sources(r)) for r, road in enumerate(self.roads)]
        else:
            hosts = [road.lay(kept) for road, kept in zip(self.roads, self.kept.next(what), strict=True)]
        if self.takes:
            for r, road in enumerate(self.roads):
                road.take(what, hosts[r], targets(r))
        else:
            self.kept.add(what, hosts)
