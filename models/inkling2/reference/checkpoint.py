# SPDX-License-Identifier: Apache-2.0
"""The published files, read as they are: a tensor by its name, in the type it has on disk.

A file counts only when it is whole; asking for a tensor of any other is an error, not a wait.
"""
from __future__ import annotations

import json
import os
import struct
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import torch

from models.inkling2.places import HF as MODEL
from models.inkling2.places import whole

TYPES = {"BF16": torch.bfloat16, "F32": torch.float32, "U8": torch.uint8, "F8_E4M3": torch.float8_e4m3fn}
BLOCK = 16 << 20  # bytes one reader takes at a time


class NotHere(FileNotFoundError):
    """The tensor is published, its file has not arrived whole."""


@dataclass(frozen=True)
class Place:
    file: Path
    dtype: torch.dtype
    shape: tuple[int, ...]
    start: int
    bytes: int


class Checkpoint:
    def __init__(self, folder: Path = MODEL) -> None:
        self.folder = folder
        index = json.loads((folder / "model.safetensors.index.json").read_text())["weight_map"]
        self.file_of: dict[str, str] = dict(index)
        self._places: dict[str, dict[str, Place]] = {}

    def names(self, prefix: str) -> list[str]:
        return sorted(n for n in self.file_of if n.startswith(prefix))

    def whole(self, names: list[str]) -> bool:
        return all(whole(self.folder / self.file_of[n]) for n in names)

    def place(self, name: str) -> Place:
        return self.header(self.file_of[name])[name]

    def header(self, file: str) -> dict[str, Place]:
        if file not in self._places:
            path = self.folder / file
            if not whole(path):
                raise NotHere(f"{file} is not whole yet")
            with open(path, "rb") as f:
                n = struct.unpack("<Q", f.read(8))[0]
                head = json.loads(f.read(n))
            head.pop("__metadata__", None)
            self._places[file] = {
                k: Place(path, TYPES[v["dtype"]], tuple(v["shape"]), 8 + n + v["data_offsets"][0], v["data_offsets"][1] - v["data_offsets"][0])
                for k, v in head.items()
            }
        return self._places[file]

    def tensor(self, name: str) -> torch.Tensor:
        return self.read(self.place(name))

    @staticmethod
    def read(p: Place) -> torch.Tensor:
        raw = torch.empty(p.bytes, dtype=torch.uint8)
        read_into(p, raw)
        return raw.view(p.dtype).view(p.shape)


def read_into(place: Place, out: torch.Tensor, pool: ThreadPoolExecutor | None = None) -> None:
    """The tensor's bytes into `out` (host memory, one byte an element, exactly as long)."""
    if out.dtype != torch.uint8 or out.numel() != place.bytes or not out.is_contiguous():
        raise ValueError(f"{place}: wanted a flat buffer of {place.bytes} bytes")
    view = memoryview(out.numpy())
    fd = os.open(place.file, os.O_RDONLY)

    def piece(at: int) -> None:
        end = min(at + BLOCK, place.bytes)
        while at < end:
            got = os.preadv(fd, [view[at:end]], place.start + at)
            if got <= 0:
                raise OSError(f"{place.file} ended at byte {place.start + at}")
            at += got

    try:
        starts = range(0, place.bytes, BLOCK)
        if pool is None:
            for s in starts:
                piece(s)
        else:
            list(pool.map(piece, starts))
    finally:
        os.close(fd)
