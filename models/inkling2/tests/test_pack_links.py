# SPDX-License-Identifier: Apache-2.0
"""A pack whose dense files are laid ready (pack/lay.py --links): the rest of it are links, and SUMS.json holds for all of it. No card is needed."""
import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import pytest
import torch

from models.inkling2 import shape as s
from models.inkling2.pack import lay, sums
from models.inkling2.pack.experts import pages
from models.inkling2.pack.whole import save

CPU = torch.device("cpu")


def saved(folder: Path, name: str, number: int) -> None:
    save(folder / name, {"t": torch.full((64,), number, dtype=torch.uint8)})


def test_the_rest_is_links_to_the_files_themselves(tmp_path, monkeypatch):
    """The first pack is itself made of links. Nothing is linked before every dense file lies there, and a dense file that is not what its sum says is refused."""
    monkeypatch.setattr(s, "LAYERS", 1)
    drive, first, second = (tmp_path / name for name in ("drive", "first", "second"))
    for folder in (drive, first, second):
        folder.mkdir()
    dense = [s.pack_name(0, r, "dense") for r in range(s.CARDS)]
    for name in ("head.r0", *dense):
        saved(drive, name, 100)
    (drive / "rank.r0").write_text("a file without a sum of its own")
    for file in drive.iterdir():
        (first / file.name).symlink_to(file)
    (first / "SUMS.json").write_text(json.dumps({name: asdict(sums.of_file(drive / name, pages(1 << 20, CPU), CPU)) for name in ("head.r0", *dense)}))

    for r in range(3):
        saved(second, dense[r], r)
    with pytest.raises(FileNotFoundError, match=f"{dense[3]} and 1 in all are not laid yet"):
        lay.link(first, second)
    assert not (second / "head.r0").exists()

    saved(second, dense[3], 3)
    lay.link(first, second)
    assert {file.name: file.readlink() for file in second.iterdir() if file.is_symlink()} == {file.name: file for file in drive.iterdir() if "dense" not in file.name}
    before, now = sums.read(first), sums.read(second)
    assert set(now) == set(before) and now["head.r0"] == before["head.r0"]
    assert all(now[name].sha256 == hashlib.sha256((second / name).read_bytes()).hexdigest() != before[name].sha256 for name in dense)

    (second / dense[1]).write_bytes((second / dense[1]).read_bytes()[:-1] + b"9")
    with pytest.raises(ValueError, match="the file beside it says"):
        lay.link(first, second)
