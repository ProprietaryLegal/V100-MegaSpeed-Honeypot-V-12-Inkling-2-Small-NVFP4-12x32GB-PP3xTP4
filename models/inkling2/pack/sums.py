# SPDX-License-Identifier: Apache-2.0
"""SUMS.json of a pack: bytes, sha256 and a sum taken by the card, for every file. `python -m models.inkling2.pack.sums PACK` writes it.

The card's sum is of the bytes as they lie in the card's memory after loading, so it covers the whole way there: drive, file cache, pinned memory,
bus, card memory. With the data as 64-bit words w_0, w_1, ... it is (sum of w_i, sum of (i + 1) w_i), both modulo 2^64: one changed word changes the
first, words that changed places the second. A V100 takes it at its memory's speed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

WORDS = 1 << 21  # at once: 16 MB, twice that in temporaries


@dataclass(frozen=True)
class Sums:
    bytes: int
    sha256: str  # of the whole file
    skip: int  # where the data begins that goes to a card (0 for `.experts`)
    card: tuple[int, int]


class Adder:
    """The sum of words that come one piece after the other."""

    def __init__(self, device: torch.device) -> None:
        self.place = torch.arange(1, WORDS + 1, device=device)
        self.total, self.at = torch.zeros(2, dtype=torch.int64, device=device), 0

    def add(self, data: torch.Tensor) -> None:
        for w in data.view(torch.int64).split(WORDS):
            plain = w.sum()
            self.total[0] += plain
            self.total[1] += (w * self.place[: len(w)]).sum() + self.at * plain
            self.at += len(w)

    def result(self) -> tuple[int, int]:
        first, second = self.total.tolist()
        return first % 2**64, second % 2**64


def on_card(data: torch.Tensor) -> tuple[int, int]:
    a = Adder(data.device)
    a.add(data)
    return a.result()


def read(pack: Path) -> dict[str, Sums]:
    return {k: Sums(v["bytes"], v["sha256"], v["skip"], tuple(v["card"])) for k, v in json.loads((pack / "SUMS.json").read_text()).items()}


def of_file(path: Path, room: torch.Tensor, device: torch.device) -> Sums:
    """Reads the file past the file cache, refuses it if its sha256 is not the one beside it, and lets the card add up its data piece by piece."""
    from models.inkling2.pack.load import data_start, fill

    size, skip = path.stat().st_size, 0 if path.suffix == ".experts" else data_start(path)
    digest, adder, fd = hashlib.sha256(), Adder(device), os.open(path, os.O_RDONLY | os.O_DIRECT)
    try:
        for at in range(0, size, len(room)):
            n = min(len(room), size - at)
            fill(fd, at, room, n, path)
            digest.update(memoryview(room.numpy())[:n])
            if (first := max(0, skip - at)) < n:
                adder.add(room[first:n].to(device))
    finally:
        os.close(fd)
    if digest.hexdigest() != (want := path.with_name(path.name + ".sha256").read_text().split()[0]):
        raise ValueError(f"{path}: sha256 {digest.hexdigest()}, the file beside it says {want}")
    return Sums(size, want, skip, adder.result())


def main() -> None:
    from models.inkling2.pack.experts import pages

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("pack", type=Path)
    ap.add_argument("--only", default="*", help="a shell pattern for the names, to do a part")
    ap.add_argument("--out", type=Path, help="instead of PACK/SUMS.json")
    ap.add_argument("--device", choices=("cuda", "cpu"), default="cuda", help="who adds up; the sum is the same. cuda takes about 1 GB of the card, cpu one core a worker")
    a = ap.parse_args()
    device = torch.device(a.device)
    if a.device == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.6 / 24)
    else:
        torch.set_num_threads(1)
    files, target, workers = sorted(p.with_suffix("") for p in a.pack.glob(f"{a.only}.sha256")), a.out or a.pack / "SUMS.json", 4

    def mine(i: int) -> dict[str, dict]:
        room = pages(16 << 20, device)
        return {f.name: asdict(of_file(f, room, device)) for f in files[i::workers]}

    with ThreadPoolExecutor(workers) as pool:
        parts = [p.result() for p in [pool.submit(mine, i) for i in range(workers)]]
    out = {f.name: next(p[f.name] for p in parts if f.name in p) for f in files}
    part = target.with_name(target.name + ".part")
    part.write_text(json.dumps(out, indent=1))
    part.rename(target)
    print(len(out), "files,", sum(x["bytes"] for x in out.values()), "bytes, every sha256 right, sums in", target)


if __name__ == "__main__":
    main()
