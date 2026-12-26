# SPDX-License-Identifier: Apache-2.0
"""The pack files of DESIGN.md 3.1 as `Weights`: brought to the card when asked for (`Fetched`, a card too small for the model) or held there (`Held`).
Held experts may lie in the order of the files or in the one the kernels read (decode/kernels/inkling2_experts/prepare.cu)."""
from __future__ import annotations

import os
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import TypeVar

import torch
from safetensors import safe_open
from safetensors.torch import load_file

from models.inkling2 import shape as s
from models.inkling2.engine.experts import AT_ONCE
from models.inkling2.engine.published import FromPublished
from models.inkling2.engine.weights import Begin, Dense, End, Laid, Middle, Packed, as_dense
from models.inkling2.pack.load import Copy, tensors

BLOCKS = s.ExpertPack().places()  # name -> (first byte, bytes) in the experts' file
ONE = {name: size // s.EXPERTS for name, (_, size) in BLOCKS.items()}  # bytes of one expert in each block
T = TypeVar("T", Dense, End)


def read_into(fd: int, at: int, view: memoryview, what: str) -> None:
    got = 0
    while got < len(view):
        n = os.preadv(fd, [view[got:]], at + got)
        if not n:
            raise EOFError(f"{what} ends {len(view) - got} bytes early")
        got += n


def load_dense(folder: Path, layer: int, r: int, device: torch.device) -> Dense:
    tensors = load_file(folder / s.pack_name(layer, r, "dense"), device=str(device))
    if layer == 0:
        tensors["attn_query"] = torch.empty(0, s.HIDDEN, dtype=torch.float32, device=device)
    return as_dense(layer, tensors)


def load_begin(folder: Path, layer: int, r: int, device: torch.device) -> Begin:
    with safe_open(folder / s.pack_name(layer, r, "dense"), "pt", device=str(device)) as f:
        return Begin(layer, f.get_tensor("attn_query"), f.get_tensor("attn_norm"), Middle(*(f.get_tensor(n) for n in ("attn_taps", "mlp_query", "mlp_norm"))))


def load_table(folder: Path, r: int, device: torch.device) -> torch.Tensor:
    return load_file(folder / f"embed.r{r}", device=str(device))["table"]


def load_end(folder: Path, r: int, device: torch.device) -> End:
    return End(**load_file(folder / f"head.r{r}", device=str(device)))


class Fetched:
    """Keeps one layer's dense tensors for each card and nothing of the experts. Table and head stay in host memory; the head comes to the card for each use.
    With `published`, the maker's folder, a layer that is not packed here is cut from there."""

    def __init__(self, folder: Path, device: torch.device, published: Path | None = None) -> None:
        self.folder, self.device = folder, device
        self.published = FromPublished(published, device) if published else None
        self._told: set[int] = set()
        self._files: dict[tuple[int, int], int] = {}
        self._dense: dict[int, tuple[int, Dense]] = {}
        self._staging = torch.empty(AT_ONCE * sum(ONE.values()), dtype=torch.uint8, pin_memory=True)
        self._readers = ThreadPoolExecutor(8)
        self._table: dict[int, torch.Tensor] = {}
        self._end: dict[int, End] = {}

    def dense(self, layer: int, r: int) -> Dense:
        if r not in self._dense or self._dense[r][0] != layer:
            self._dense.pop(r, None)
            self._dense[r] = (layer, load_dense(self.folder, layer, r, self.device) if self._packed(layer, r, "dense") else self.published.dense(layer, r))
        return self._dense[r][1]

    def _packed(self, layer: int, r: int, what: str) -> bool:
        """Is the file there (it gets its name when it is whole), or was the published folder given for this case?"""
        name = s.pack_name(layer, r, what)
        if (self.folder / name).exists():
            return True
        if self.published is None:
            raise FileNotFoundError(self.folder / name)
        if layer not in self._told:
            print(f"layer {layer} is not packed here: cut from the published files", flush=True)
            self._told.add(layer)
        return False

    def begin(self, layer: int, r: int) -> Begin:
        return Begin.of(layer, self.dense(layer, r))

    def table(self, r: int) -> torch.Tensor:
        if r not in self._table:
            self._table[r] = load_table(self.folder, r, torch.device("cpu"))
        return self._table[r]

    def end(self, r: int) -> End:
        if r not in self._end:
            self._end[r] = load_end(self.folder, r, torch.device("cpu"))
        return End(*(t.to(self.device) for t in vars(self._end[r]).values()))

    def experts(self, layer: int, r: int, ids: torch.Tensor) -> Packed:
        key = (layer, r)
        if not self._packed(layer, r, "experts"):
            return self.published.experts(layer, r, ids)
        if key not in self._files:
            self._files[key] = os.open(self.folder / s.pack_name(layer, r, "experts"), os.O_RDONLY)
        at, jobs, parts, view = 0, [], [], memoryview(self._staging.numpy())
        wanted = ids.tolist()
        for name, (first, _) in BLOCKS.items():
            size = ONE[name]
            parts.append((at, size * len(wanted), getattr(s.ExpertPack(), name)[1:]))
            for e in wanted:
                jobs.append(self._readers.submit(read_into, self._files[key], first + e * size, view[at : at + size], s.pack_name(layer, r, "experts")))
                at += size
        for job in jobs:
            job.result()
        return Packed(*(self._staging[a : a + n].to(self.device).view(len(wanted), *shape) for a, n, shape in parts))


def some_experts(whole: torch.Tensor, ids: torch.Tensor) -> Packed:
    """whole: the bytes of an experts' file in a card's memory."""
    return Packed(*(whole[first : first + size].view(getattr(s.ExpertPack(), name)).index_select(0, ids) for name, (first, size) in BLOCKS.items()))


def some_as_kernels_read(whole: torch.Tensor, ids: torch.Tensor) -> Packed:
    """The same out of the layout of decode/kernels/inkling2_experts/prepare.cu: all of an expert together, in slabs of four groups of a tile, [2][32 lanes][2 groups][8] of
    codes and [32][4] of scales. A byte there holds two codes, bits 7 and 3 to 1 the one of input 2 0 3 1 of its word, bits 0 and 6 to 4 the one four inputs on (fp4.cuh);
    a scale is larger by 0x78."""
    pack = s.ExpertPack()
    n, tiles13, groups13, tiles2, groups2 = len(ids), *pack.code13[1:3], *pack.code2[1:3]
    slabs = whole.view(-1, (tiles13 * groups13 + tiles2 * groups2) // 4, 4 * 32 * 9).index_select(0, ids)
    byte = slabs[..., : 4 * 32 * 8].reshape(n, -1, 2, 32, 2, 8).transpose(3, 4).reshape(n, -1, 32, 2, 4)  # [n][groups][lanes][words][bytes]
    even, odd = (byte >> 7) << 3 | (byte >> 1) & 7, (byte & 1) << 3 | (byte >> 4) & 7
    pairs = [code[..., low] | code[..., low - 1] << 4 for low in (1, 3) for code in (even, odd)]  # the files' nibbles: inputs 0 2, 4 6, 1 3, 5 7
    code = torch.stack(pairs, dim=-1).reshape(n, -1, 32, 8)
    scale = slabs[..., 4 * 32 * 8 :].reshape(n, -1, 32, 4).transpose(2, 3).reshape(n, -1, 32) - 0x78
    up = tiles13 * groups13
    return Packed(code[:, :up].reshape(n, *pack.code13[1:]), scale[:, :up].reshape(n, *pack.scale13[1:]), code[:, up:].reshape(n, *pack.code2[1:]), scale[:, up:].reshape(n, *pack.scale2[1:]))


def without(one: T, *names: str) -> T:
    """The same, every tensor in memory of its own, and nothing left of those that are named. What the kernels read where it lies in the file's memory stays there with all its file."""
    if any(isinstance(t, Laid) for t in vars(one).values()):
        return one
    return replace(one, **{name: t.new_empty(0) if name in names else t.clone() for name, t in vars(one).items()})


class Held:
    """A stage's layers on its four cards, whole: the experts in one allocation a card. Made empty: `copies` says for each card which file goes where, and
    `pack/load.py` brings the files of all stages at once (build.py)."""

    def __init__(self, folder: Path, layers: range, devices: tuple[torch.device, ...], first: bool, last: bool) -> None:
        self.layers, size, cards = layers, s.ExpertPack().bytes, range(len(devices))
        self._experts = [torch.empty(len(layers) * size, dtype=torch.uint8, device=d).view(len(layers), size) for d in devices]
        self.copies = [[Copy(folder / s.pack_name(n, r, "experts"), self._experts[r][i]) for i, n in enumerate(layers)] for r in cards]

        def bring(name: str, r: int) -> dict[str, torch.Tensor]:
            copy, views = tensors(folder / name, lambda size: torch.empty(size, dtype=torch.uint8, device=devices[r]))
            self.copies[r].append(copy)
            return views

        none = [{"attn_query": torch.empty(0, s.HIDDEN, dtype=torch.float32, device=d)} for d in devices]  # layer 0 has none
        self._dense = [{n: as_dense(n, bring(s.pack_name(n, r, "dense"), r) | ({} if n else none[r])) for n in layers} for r in cards]
        self._table = [bring(f"embed.r{r}", r)["table"] for r in cards] if first else []
        self._end = [End(**bring(f"head.r{r}", r)) for r in cards] if last else []
        self._begin = [] if last else [load_begin(folder, layers[-1] + 1, r, d) for r, d in enumerate(devices)]
        self._some = some_experts

    def reorder(self, turn: Callable[[torch.Tensor, torch.Tensor], None]) -> None:
        """Every layer's experts from the files' order to the kernels', in place; turn(from, to) does it for a layer. While it lasts a card needs room for one layer more."""
        if self.turned:
            raise RuntimeError("the experts lie in the kernels' order already")
        for mine in self._experts:
            spare, some = torch.empty_like(mine[0]), torch.arange(0, s.EXPERTS, 97, device=mine.device)
            for layer in mine:
                spare.copy_(layer)
                turn(spare, layer)
                if not all(torch.equal(a, b) for a, b in zip(vars(some_as_kernels_read(layer, some)).values(), vars(some_experts(spare, some)).values())):
                    raise RuntimeError("the kernels keep the experts in another layout than some_as_kernels_read knows: prepare.cu has changed")
            torch.cuda.synchronize(mine.device)
            del spare
            with torch.cuda.device(mine.device):
                torch.cuda.empty_cache()
        self._some = some_as_kernels_read

    def lean(self) -> None:
        """The two large dense matrices of every layer and the head go: 50 MB a layer and card and 0.46 GB, once kernels have made copies in their own form. A file lies in one piece, so its small
        tensors move. The plain engine cannot multiply with these weights any more."""
        self._dense = [{n: without(d, "wide", "out") for n, d in mine.items()} for mine in self._dense]
        self._end = [without(e, "head") for e in self._end]
        self.copies = []  # which know the files' memory as well
        for mine in self._experts:
            if mine.is_cuda:
                with torch.cuda.device(mine.device):
                    torch.cuda.empty_cache()

    def plain_again(self, folder: Path) -> None:
        """What lean() gave away is read from the pack once more, for the plain engine: a test looks the server's words up with it."""
        devices = [mine.device for mine in self._experts]
        self._dense = [{n: load_dense(folder, n, r, d) for n in self.layers} for r, d in enumerate(devices)]
        self._end = [load_end(folder, r, d) for r, d in enumerate(devices)] if self._end else []

    @property
    def turned(self) -> bool:
        """The experts lie in the kernels' order."""
        return self._some is some_as_kernels_read

    def whole(self, layer: int, r: int) -> torch.Tensor:
        """The bytes of a layer's experts, in the order they lie in now."""
        return self._experts[r][self.layers.index(layer)]

    def dense(self, layer: int, r: int) -> Dense:
        return self._dense[r][layer]

    def begin(self, layer: int, r: int) -> Begin:
        if layer != self.layers[-1] + 1:
            raise KeyError(f"layer {layer}")
        return self._begin[r]

    def table(self, r: int) -> torch.Tensor:
        return self._table[r]

    def end(self, r: int) -> End:
        return self._end[r]

    def experts(self, layer: int, r: int, ids: torch.Tensor) -> Packed:
        return self._some(self.whole(layer, r), ids)
