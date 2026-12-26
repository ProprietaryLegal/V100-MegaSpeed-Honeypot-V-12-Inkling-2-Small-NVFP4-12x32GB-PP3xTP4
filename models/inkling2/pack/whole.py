# SPDX-License-Identifier: Apache-2.0
"""Files that get their name only when all of them lies on the disk, with their sha256 beside them (`sha256sum -c` reads it)."""
from __future__ import annotations

import hashlib
import json
import os
import struct
from pathlib import Path

import torch

PAGE = 4096
NAMES = {torch.float16: "F16", torch.float32: "F32", torch.uint8: "U8"}


class Whole:
    """One file, written from its first byte to its last. `direct`: past the file cache, whole pages from page-aligned memory only."""

    def __init__(self, path: Path, direct: bool) -> None:
        self.path, self.part = path, path.with_name(path.name + ".part")
        self.fd = os.open(self.part, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | (os.O_DIRECT if direct else 0), 0o664)
        self.sum, self.size = hashlib.sha256(), 0

    def put(self, data: memoryview) -> None:
        self.sum.update(data)
        done = 0
        while done < len(data):
            done += os.write(self.fd, data[done:])
        self.size += len(data)

    def finish(self, size: int) -> None:
        os.fsync(self.fd)
        os.close(self.fd)
        if self.size != size:
            raise ValueError(f"{self.part}: {self.size} bytes, wanted {size}")
        note = self.path.with_name(self.path.name + ".sha256")
        note.write_text(f"{self.sum.hexdigest()}  {self.path.name}\n")
        os.rename(self.part, self.path)


def save(path: Path, tensors: dict[str, torch.Tensor]) -> None:
    """A safetensors file whose data starts on a page (spaces after the header, as the format allows) and every tensor on 64 bytes."""
    head, at = {}, 0
    for name, t in tensors.items():
        if at % 64:
            raise ValueError(f"{path}: {name} would start at byte {at}; put the odd-sized tensor last")
        n = t.numel() * t.element_size()
        head[name] = {"dtype": NAMES[t.dtype], "shape": list(t.shape), "data_offsets": [at, at + n]}
        at += n
    raw = json.dumps(head).encode()
    raw += b" " * (-(8 + len(raw)) % PAGE)
    f = Whole(path, direct=False)
    f.put(memoryview(struct.pack("<Q", len(raw)) + raw))
    for t in tensors.values():
        f.put(memoryview(t.contiguous().cpu().view(-1).view(torch.uint8).numpy()))
    f.finish(8 + len(raw) + at)
