# SPDX-License-Identifier: Apache-2.0
"""What the last board reads through the file cache behind the weights comes into it while they load. In a machine whose memory is full of other files these 7.6 GB took 91 s of a start of 240, a
thread and a piece at a time from a drive that others used too; where they lay in the cache already, 2.3 s (MEASURED 2026-12-26, third-3 and rec-5)."""
from __future__ import annotations

import time
from collections.abc import Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from threading import Event

from models.inkling2.house.order import say

PIECE = 16 << 20


@contextmanager
def read_ahead(files: Sequence[Path]) -> Iterator[None]:
    """A thread a file. Who wants one before it has come reads the rest himself; the end waits for no more than a piece of each."""
    enough, began = Event(), time.monotonic()

    def read(path: Path) -> int:
        room, got = bytearray(PIECE), 0
        with path.open("rb", buffering=0) as file:
            while not enough.is_set() and (n := file.readinto(room)):
                got += n
        return got

    with ThreadPoolExecutor(len(files) + 1, "reads ahead") as hands:
        reading = [hands.submit(read, path) for path in files]
        told = hands.submit(lambda: say(f"read ahead: {sum(r.result() for r in reading) / 1e9:.2f} GB for the last board, {time.monotonic() - began:.1f} s"))
        try:
            yield
        finally:
            enough.set()
            told.result()  # a file that could not be read
