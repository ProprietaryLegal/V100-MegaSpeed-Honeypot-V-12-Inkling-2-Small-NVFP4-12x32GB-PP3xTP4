# SPDX-License-Identifier: Apache-2.0
"""The published files as a place to read from: where a tensor lies, whether its file is whole, its bytes."""
from __future__ import annotations

import json
import os
import struct
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from math import prod
from pathlib import Path

import torch

from models.inkling2.places import whole

SIZES = {"U8": 1, "F8_E4M3": 1, "BF16": 2, "F32": 4}
DTYPES = {"U8": torch.uint8, "F8_E4M3": torch.uint8, "BF16": torch.bfloat16, "F32": torch.float32}  # scales are read as bytes
PART = 16 << 20  # of one read call
PAGE = 4096


@dataclass(frozen=True)
class Tensor:
    """One published tensor. `bytes` and `at` count bytes, `at` from the start of the file."""

    name: str
    file: Path
    at: int
    dtype: str
    shape: tuple[int, ...]

    @property
    def bytes(self) -> int:
        return prod(self.shape) * SIZES[self.dtype]


def header(path: Path) -> dict[str, Tensor]:
    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        raw = json.loads(f.read(n))
    raw.pop("__metadata__", None)
    out = {}
    for name, v in raw.items():
        a, b = v["data_offsets"]
        t = Tensor(name, path, 8 + n + a, v["dtype"], tuple(v["shape"]))
        if t.bytes != b - a:
            raise ValueError(f"{path}: {name} has {b - a} bytes, its shape says {t.bytes}")
        out[name] = t
    return out


class Published:
    """The folder of the model. A file counts only when it is whole."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.files: dict[str, str] = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
        self.files |= dict.fromkeys(header(root / "mtp.safetensors"), "mtp.safetensors")  # the index leaves the drafter out
        self.headers: dict[str, dict[str, Tensor]] = {}

    def whole(self, names: list[str]) -> bool:
        return all(whole(self.root / f) for f in {self.files[n] for n in names})

    def tensor(self, name: str) -> Tensor:
        file = self.files[name]
        if file not in self.headers:
            if not whole(self.root / file):
                raise FileNotFoundError(f"{file} is not whole yet, {name} lies in it")
            self.headers[file] = header(self.root / file)
        return self.headers[file][name]

    def load(self, name: str) -> torch.Tensor:
        """A whole tensor in host memory, in its own type."""
        t = self.tensor(name)
        out = torch.empty(t.bytes, dtype=torch.uint8)
        with open(t.file, "rb", buffering=0) as f:
            pread(f.fileno(), out, t.at)
        return out.view(DTYPES[t.dtype]).view(t.shape)


def pread(fd: int, out: torch.Tensor, at: int, need: int | None = None) -> None:
    """Fills `out` (bytes, in host memory) from `at` on; `need`: so many bytes are enough, the file may end behind them. Raises if it ends before."""
    view, done, need = memoryview(out.numpy()), 0, len(out) if need is None else need
    while done < need:
        n = os.preadv(fd, [view[done:]], at + done)
        if n == 0:
            raise EOFError(f"the file ends at {at + done}, wanted {need - done} bytes more")
        done += n


def pread_direct(pool: ThreadPoolExecutor, fd: int, room: torch.Tensor, at: int, size: int) -> torch.Tensor:
    """`size` bytes from `at` on, of a file opened with O_DIRECT, by the threads of `pool`; `room` starts on a page and has one to spare."""
    first = at - at % PAGE
    need = at + size - first
    pages = -(-need // PAGE) * PAGE
    parts = [pool.submit(pread, fd, room[a : min(a + PART, pages)], first + a, min(PART, need - a)) for a in range(0, need, PART)]
    for p in parts:
        p.result()
    return room[at - first : at - first + size]
