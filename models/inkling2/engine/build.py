# SPDX-License-Identifier: Apache-2.0
"""An engine from a few words: which layers, which cards, where the packs are."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import torch

from models.inkling2 import shape as s
from models.inkling2.engine.bits import DenseBits
from models.inkling2.engine.engine import Engine
from models.inkling2.engine.exchange import exchange
from models.inkling2.engine.packs import Fetched, Held
from models.inkling2.engine.weights import Weights
from models.inkling2.pack.load import by_turns, load
from models.inkling2.places import PACKS


@dataclass(frozen=True)
class Wanted:
    """cards: for each stage the devices of its four cards. held: weights stay in the cards' memory; otherwise they are read when they are needed."""

    pack: Path
    cut: s.Cut
    held: bool
    published: Path | None = None
    write: frozenset[str] = frozenset()  # launches of a round and
    read: frozenset[str] = frozenset()  # of a chunk that the kernels of `libs` make instead of plain torch, by the names of steps.Launches
    libs: Path | None = None
    bits: DenseBits = DenseBits.all(16)
    keep: int = 0  # held: so many bytes of the packs go through the file cache and wait there for the next start; more than the host has free would keep none
    far_bits: int = 16  # of the global layers' keys and values: 16, FP16, or 8 (engine/kv8.py); a kernel whose library has them otherwise is refused

    def __post_init__(self) -> None:
        if self.far_bits not in (8, 16):
            raise ValueError(f"keys and values of {self.far_bits} bits")

    @classmethod
    def options(cls, ask: argparse.ArgumentParser) -> None:
        ask.add_argument("--pack", type=Path, default=PACKS)
        ask.add_argument("--stages", type=int, nargs="+", default=list(s.WHOLE), help="first layer of each stage")
        ask.add_argument("--last", type=int, default=s.LAYERS, help="one past the last layer; fewer than 48 make a cut-down copy")
        ask.add_argument("--cards", default="0", help="devices: '0' for all twelve on one, '0,1,2,3' for every stage on one board, '0,1,2,3/4,5,6,7/8,9,10,11' for a board a stage")
        ask.add_argument("--held", action="store_true", help="keep the weights in the cards' memory")
        ask.add_argument("--published", type=Path, help="the maker's folder, for layers that are not packed here")
        ask.add_argument("--write-kernels", nargs="*", default=[], help="wide, attend, out, settle, experts: made by the kernels instead of plain torch, while writing")
        ask.add_argument("--read-kernels", nargs="*", default=[], help="wide, attend, out, move, experts: the same while reading")
        ask.add_argument("--libs", type=Path, help="folder with the kernels' libraries and their headers")
        ask.add_argument("--bits", type=DenseBits.of, default=DenseBits.all(16), help="of a weight in the dense matrices the kernels read: 11; or 8/9 for 8 in the wide matrix and 9 in the out matrix; or 11,8/9 for that behind the first three layers and 11 in them")
        ask.add_argument("--far-bits", type=int, choices=(8, 16), default=16, help="of the keys and values of the layers that see everything")

    @classmethod
    def of(cls, args: argparse.Namespace) -> Wanted:
        boards = [tuple(int(c) for c in b.split(",")) for b in args.cards.split("/")]
        boards = [b * s.CARDS if len(b) == 1 else b for b in boards]
        if len(boards) == 1:
            boards *= len(args.stages)
        if any(len(b) != s.CARDS for b in boards):
            raise ValueError(f"a board has {s.CARDS} cards: {args.cards}")
        return cls(args.pack, s.Cut(tuple(args.stages), args.last, tuple(boards)), args.held, args.published,  # type: ignore[arg-type]
                   write=frozenset(args.write_kernels), read=frozenset(args.read_kernels), libs=args.libs, bits=args.bits, far_bits=args.far_bits)

    def engine(self, slots: int, cap: int, largest: int, here: range | None = None) -> Engine:
        """here: the stages that are to stand in this process, None: all."""
        devices = tuple(tuple(torch.device("cuda", c) for c in board) for board in self.cut.cards)
        here, last = here or range(len(devices)), len(devices) - 1
        weights: tuple[Weights, ...]
        if self.held:
            held = tuple(Held(self.pack, self.cut.layers(i), devices[i], first=i == 0, last=i == last) for i in here)
            print(load(by_turns(c for h in held for c in h.copies), keep=self.keep).text(), flush=True)
            weights = held
        else:
            if len({d for board in devices for d in board}) != 1:
                raise ValueError("weights that are fetched need all cards on one device")
            weights = (Fetched(self.pack, devices[0][0], self.published),) * len(here)
        seconds = 60 if self.held else 1800  # fetched weights come from a disk and a card that others use too
        engine = Engine(self.cut, devices, weights, slots, cap, largest, seconds, here, eight=self.far_bits == 8)
        if self.write or self.read:
            if self.libs is None:
                raise ValueError("kernels need the folder of their libraries")
            exchange(engine, self.write, self.read, self.libs, self.bits)
        return engine
