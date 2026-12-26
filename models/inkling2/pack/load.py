# SPDX-License-Identifier: Apache-2.0
"""Pack files into the memory of many cards at once, from one process.

    copies = [Copy(pack / "L00r0.experts", room_for_the_experts), ...]
    copy, dense = tensors(pack / "L00r0.dense", take)      # names -> views of the memory `take(bytes)` gave
    report = load(copies + [copy, ...], keep=250 * 10**9)

A worker takes one file, reads it front to back into its few pinned buffers and lets the card fetch them while it reads on; so nothing of a file
is copied by the processor except from the file cache into the buffer, and never is a whole file in host memory.

`sums`: "host" takes the sha256 of the bytes that go to the card and compares it with `<file>.sha256` (about 1.2 GB/s for a processor core); "card" lets
the cards add up what lies in their memory at the end and compares it with SUMS.json (sums.py), which costs next to nothing and covers the bus too.

A file that lies in the file cache comes from there (the kernel is asked), every other one from its drive past the cache (O_DIRECT). So a start leaves
nothing in the cache by itself: a model larger than the cache would push each file out shortly before it is wanted again. What shall wait there for the
next start is chosen by `kept` and brought by `--warm`, before the cards are ours; or by `load(keep=...)` on the way, which is slower for that start.
MEASURED on the test machine, one V100, 2026-12-25: 6.6 GB/s from the cache (all its bus takes), 2.0 past it, 1.3 through it when it is empty.

Memory and every drive have their own workers from the first second on (a pack file may be a link to another drive); who has nothing left to do
helps where the most files wait.

By hand, to try and to measure: `python -m models.inkling2.pack.load PACK --layers 0-15 --cards 0,1,2,3 [--layers 16-31 --cards 4,5,6,7]`.
Before a turn on the cards: `python -m models.inkling2.pack.load PACK --warm --keep-gb 200`.
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import math
import os
import struct
import threading
import time
from collections import deque
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import torch

from models.inkling2 import shape as s
from models.inkling2.pack.sums import on_card, read

PIECE = 32 << 20  # one read and one copy
PINS = 3  # buffers a worker: one being read, up to two on their way to the card
PAGE = 4096
CACHESTAT = 451  # the system call of Linux 6.5, the same number on x86-64 and arm64
DTYPES = {"F16": torch.float16, "F32": torch.float32, "U8": torch.uint8}


@dataclass(frozen=True)
class Copy:
    """A file, from byte `skip` on, into `to`: bytes on a card, exactly as many."""

    path: Path
    to: torch.Tensor
    skip: int = 0


def _header(path: Path) -> tuple[int, dict[str, dict]]:
    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        return 8 + n, json.loads(f.read(n))


def data_start(path: Path) -> int:
    """The byte at which a safetensors file of the pack begins to hold tensors; always the start of a page."""
    start, _ = _header(path)
    if start % PAGE:
        raise ValueError(f"{path}: its data starts at byte {start}, not on a page")
    return start


def tensors(path: Path, take: Callable[[int], torch.Tensor]) -> tuple[Copy, dict[str, torch.Tensor]]:
    """A `.dense`, `embed`, `head` or `draft` file: the copy that brings its data in one piece, and its tensors as views of `take(bytes)`."""
    start, head = data_start(path), _header(path)[1]
    size = path.stat().st_size - start
    room = take(size)
    if room.dtype != torch.uint8 or room.numel() != size or room.data_ptr() % 256:
        raise ValueError(f"{path}: wants {size} bytes on a multiple of 256, got {room.numel()} of {room.dtype} at {room.data_ptr() % 256}")
    views = {}
    for name, t in head.items():
        a, b = t["data_offsets"]
        views[name] = room[a:b].view(DTYPES[t["dtype"]]).view(t["shape"])
    return Copy(path, room, start), views


@dataclass
class Spent:
    """Seconds, added over the workers, and bytes."""

    read: float = 0.0
    sum: float = 0.0
    wait: float = 0.0
    bytes: int = 0


@dataclass
class Report:
    workers: int
    wall: float = 0.0
    pins: float = 0.0  # seconds of it until the last worker had its pinned buffers; a second `load` of the same process finds them ready
    memory: int = 0  # bytes that came from the file cache
    compare: float = 0.0  # seconds the cards took to add up what they hold
    kinds: dict[str, Spent] = field(default_factory=dict)  # by the ending of the file's name

    @property
    def bytes(self) -> int:
        return sum(k.bytes for k in self.kinds.values())

    def text(self) -> str:
        busy = self.workers * self.wall
        lines = [f"{self.bytes / 1e9:.2f} GB in {self.wall:.2f} s = {self.bytes / 1e9 / self.wall:.2f} GB/s, {self.workers} workers, their pinned buffers after {self.pins:.2f} s; {self.memory / 1e9:.2f} GB came from the file cache"]
        for kind, x in sorted(self.kinds.items()):
            lines.append(f"  {kind}: {x.bytes / 1e9:.2f} GB; a worker reads {x.bytes / 1e9 / x.read:.2f} GB/s; of the workers' time: reading {x.read / busy:.0%}, sums {x.sum / busy:.0%}, waiting for a card {x.wait / busy:.0%}")
        return "\n".join(lines + [f"  the cards' own sums: right, {self.compare:.2f} s"] * (self.compare > 0))


class _Pins:
    """A worker's pinned buffers, used in turn. A buffer is free again when the card has fetched it."""

    def __init__(self) -> None:
        self.pins = [torch.empty(PIECE, dtype=torch.uint8, pin_memory=True) for _ in range(PINS)]
        self.fetched: list[torch.cuda.Event | None] = [None] * PINS
        self.turn = -1

    def next(self) -> torch.Tensor:
        self.turn = (self.turn + 1) % PINS
        if (e := self.fetched[self.turn]) is not None:
            e.synchronize()  # sleeps: the event is a blocking one
        return self.pins[self.turn]

    def send(self, part: torch.Tensor, to: torch.Tensor, stream: torch.cuda.Stream) -> None:
        with torch.cuda.stream(stream):
            to.copy_(part, non_blocking=True)
        self.fetched[self.turn] = e = torch.cuda.Event(blocking=True)
        e.record(stream)


def fill(fd: int, at: int, pin: torch.Tensor, want: int, path: Path) -> None:
    """`want` bytes from `at` on. Reads whole pages, because O_DIRECT knows nothing else; the last one ends where the file ends."""
    view, got = memoryview(pin.numpy()), 0
    pages = -(-want // PAGE) * PAGE
    while got < want:
        n = os.preadv(fd, [view[got:pages]], at + got)
        if n == 0:
            raise EOFError(f"{path} ends at byte {at + got}")
        got += n


def _one(c: Copy, pins: _Pins, stream: torch.cuda.Stream, direct: bool, sha: bool) -> Spent:
    size, spent = c.path.stat().st_size, Spent()
    if size - c.skip != c.to.numel():
        raise ValueError(f"{c.path}: {size} bytes, less {c.skip}, do not fill {c.to.numel()}")
    digest, fd = hashlib.sha256(), os.open(c.path, os.O_RDONLY | (os.O_DIRECT if direct else 0))
    try:
        for at in range(0, size, PIECE):
            t0 = time.perf_counter()
            pin, n = pins.next(), min(PIECE, size - at)
            t1 = time.perf_counter()
            fill(fd, at, pin, n, c.path)
            t2 = time.perf_counter()
            if sha:
                digest.update(memoryview(pin.numpy())[:n])
            first = max(0, c.skip - at)
            pins.send(pin[first:n], c.to[at + first - c.skip : at + n - c.skip], stream)
            spent.wait, spent.read, spent.sum = spent.wait + t1 - t0, spent.read + t2 - t1, spent.sum + time.perf_counter() - t2
    finally:
        os.close(fd)
    if sha:
        want = c.path.with_name(c.path.name + ".sha256").read_text().split()[0]
        if digest.hexdigest() != want:
            raise ValueError(f"{c.path}: sha256 {digest.hexdigest()}, the file beside it says {want}")
    spent.bytes = size
    return spent


def in_memory(path: Path) -> float:
    """The share of a file that lies in the file cache, as the kernel counts it."""
    span, pages = (ctypes.c_uint64 * 2)(0, 0), (ctypes.c_uint64 * 5)()  # from byte 0 to the end; in the cache, and four counts not used here
    with open(path, "rb") as f:
        if ctypes.CDLL(None, use_errno=True).syscall(CACHESTAT, f.fileno(), span, pages, 0):
            raise OSError(ctypes.get_errno(), "cachestat (Linux 6.5) says no", str(path))
    return pages[0] * PAGE / path.stat().st_size


def kept(files: Iterable[Path], keep: int) -> set[Path]:
    """The files that shall wait in the file cache: up to `keep` bytes, first the small ones, then experts of layers that lie far apart, so that every
    board finds about as many of its own there, however the layers are cut into boards."""

    def turn(f: Path) -> tuple[int, int, str]:
        return (1, int(f.name[1:3]) * 19 % s.LAYERS, f.name) if f.suffix == ".experts" else (0, 0, f.name)  # 19 and 48 have no common factor

    chosen: set[Path] = set()
    for f in sorted(files, key=turn):
        if (keep := keep - f.stat().st_size) < 0:
            break
        chosen.add(f)
    return chosen


def warm(pack: Path, keep: int, workers: int = 8) -> str:
    """Brings files of `keep` bytes into the file cache, where `load` finds them; no card is touched."""
    files, t = sorted(kept([p.with_suffix("") for p in pack.glob("*.sha256")], keep)), time.perf_counter()

    def one(f: Path) -> int:
        room, got = bytearray(PIECE), 0
        with open(f, "rb", buffering=0) as data:
            while n := data.readinto(room):
                got += n
        return got

    with ThreadPoolExecutor(workers) as pool:
        size = sum(pool.map(one, files))
        took = time.perf_counter() - t
        there = sum(share * f.stat().st_size for share, f in zip(pool.map(in_memory, files), files))
    return f"{len(files)} files, {size / 1e9:.1f} GB read through the file cache in {took:.1f} s = {size / 1e9 / took:.2f} GB/s; {there / 1e9:.1f} GB of them lie there now"


def _kind(path: Path) -> str:
    """L07r2.experts: experts; head.r2: head."""
    first, last = path.name.split(".")
    return first if last.startswith("r") else last


def _compare(copies: Sequence[Copy]) -> None:
    """The cards add up what they hold, all at the same time."""
    known = {folder: read(folder) for folder in {c.path.parent for c in copies}}

    def one(device: torch.device) -> None:
        for c in copies:
            if c.to.device == device and (have := on_card(c.to)) != (want := known[c.path.parent][c.path.name].card):
                raise ValueError(f"{c.path} on {device}: the card's sum is {have}, SUMS.json says {want}")

    devices = {c.to.device for c in copies}
    with ThreadPoolExecutor(len(devices)) as pool:
        for done in [pool.submit(one, d) for d in devices]:
            done.result()


def load(copies: Sequence[Copy], workers: int = 12, keep: int = 0, sums: Literal["none", "host", "card"] = "none") -> Report:
    """Brings every file to its card, in the order given, `workers` at a time. Returns when all of it lies there; the first fault ends it.
    `keep`: of the files that `kept` chooses for so many bytes, those that are not in the file cache yet go through it and stay there."""
    workers = min(workers, len(copies))
    report, lock, t = Report(workers), threading.Lock(), time.perf_counter()
    streams = {d: torch.cuda.Stream(d) for d in {c.to.device for c in copies}}
    waiting: dict[int, deque[tuple[Copy, bool]]] = {}  # by the drive's number, 0 for memory: the copy, and whether it goes past the cache
    through = kept((c.path for c in copies), keep)
    with ThreadPoolExecutor(workers) as pool:
        shares = list(pool.map(in_memory, (c.path for c in copies)))
    for c, share in zip(copies, shares):
        cached, at = share > 0.9, c.path.stat()
        report.memory += at.st_size * cached
        waiting.setdefault(0 if cached else at.st_dev, deque()).append((c, not cached and c.path not in through))
    lines = list(waiting)

    def take(line: int) -> tuple[Copy, bool] | None:
        with lock:
            line = line if waiting[line] else max(waiting, key=lambda x: len(waiting[x]))
            return waiting[line].popleft() if waiting[line] else None

    def work(i: int) -> list[tuple[str, Spent]]:
        done, pins = [], _Pins()
        with lock:
            report.pins = max(report.pins, time.perf_counter() - t)
        try:
            while (job := take(lines[i % len(lines)])) is not None:
                c, direct = job
                done.append((_kind(c.path), _one(c, pins, streams[c.to.device], direct, sums == "host")))
        except BaseException:
            with lock:  # nobody starts another file
                for files in waiting.values():
                    files.clear()
            raise
        return done

    with ThreadPoolExecutor(workers) as pool:
        parts = [pool.submit(work, i) for i in range(workers)]
        results = [p.result() for p in parts]
        for stream in streams.values():
            stream.synchronize()
    report.wall = time.perf_counter() - t
    if sums == "card":
        _compare(copies)
        report.compare = time.perf_counter() - t - report.wall
    for kind, x in (y for r in results for y in r):
        k = report.kinds.setdefault(kind, Spent())
        k.read, k.sum, k.wait, k.bytes = k.read + x.read, k.sum + x.sum, k.wait + x.wait, k.bytes + x.bytes
    return report


def by_turns(lists: Iterable[Sequence[Copy]]) -> list[Copy]:
    """One file for every card, then the next for every card: all cards fill at the same time."""
    lists = list(lists)
    return [x[i] for i in range(max(map(len, lists))) for x in lists if i < len(x)]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pack", type=Path)
    ap.add_argument("--warm", action="store_true", help="only read what --keep-gb keeps into the file cache")
    ap.add_argument("--layers", action="append", default=[], help="first-last, once for every group of cards")
    ap.add_argument("--cards", action="append", default=[], help="the devices of cards 0, 1, 2, 3 of the group")
    ap.add_argument("--room", type=int, default=0, help="layers of memory a card; fewer than its layers: later ones overwrite, for measuring only")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--keep-gb", type=float, default=0)
    ap.add_argument("--sums", choices=("none", "host", "card"), default="none")
    ap.add_argument("--times", type=int, default=1)
    a = ap.parse_args()
    if a.warm:
        print(warm(a.pack, int(a.keep_gb * 1e9)))
        return
    size, lists = s.ExpertPack().bytes, []
    for layers, cards in zip(a.layers, a.cards, strict=True):
        first, last = map(int, layers.split("-"))
        for r, device in enumerate(int(x) for x in cards.split(",")):
            room = a.room or last - first + 1
            experts = torch.empty((room, size), dtype=torch.uint8, device=f"cuda:{device}")
            mine = []
            for i, layer in enumerate(range(first, last + 1)):
                mine.append(Copy(a.pack / s.pack_name(layer, r, "experts"), experts[i % room]))
                dense, _ = tensors(a.pack / s.pack_name(layer, r, "dense"), lambda n, d=device: torch.empty(n, dtype=torch.uint8, device=f"cuda:{d}"))
                mine.append(dense)
            lists.append(mine)
    copies = by_turns(lists)
    for _ in range(a.times):
        print(load(copies, a.workers, int(a.keep_gb * 1e9), a.sums).text(), flush=True)
    print("card memory", ", ".join(f"{d}: {torch.cuda.memory_allocated(d) / 1e9:.2f} GB" for d in sorted({c.to.device.index for c in copies})))


if __name__ == "__main__":
    main()
