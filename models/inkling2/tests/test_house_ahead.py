# SPDX-License-Identifier: Apache-2.0
"""Files come into the file cache beside something else (house/ahead.py). Whether they lie there the kernel says (cachestat)."""
from __future__ import annotations

import os
import time
from pathlib import Path

import pytest

from models.inkling2.house.ahead import read_ahead
from models.inkling2.pack.load import in_memory


def forgotten(path: Path, size: int) -> Path:
    """A file that lies on its drive only."""
    with path.open("wb") as file:
        file.write(os.urandom(size))
        file.flush()
        os.fsync(file.fileno())
        os.posix_fadvise(file.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
    return path


def test_files_come_into_the_file_cache(tmp_path: Path) -> None:
    files = [forgotten(tmp_path / f"{i}", size) for i, size in enumerate((40 << 20, 5, 17 << 20))]
    assert in_memory(files[0]) < 0.01 and in_memory(files[2]) < 0.01
    with read_ahead(files):
        late = time.monotonic() + 60
        while min(in_memory(f) for f in files) < 1:
            assert time.monotonic() < late, [in_memory(f) for f in files]
            time.sleep(0.01)


def test_the_end_does_not_wait_for_them(tmp_path: Path) -> None:
    endless = tmp_path / "endless"
    with endless.open("wb") as file:
        file.truncate(1 << 43)  # 8 TB of nothing: an hour's reading
    began = time.monotonic()
    with read_ahead([endless]):
        pass
    assert time.monotonic() - began < 5


def test_a_file_that_is_not_there_is_said(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError), read_ahead([tmp_path / "none"]):
        pass
