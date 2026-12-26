# SPDX-License-Identifier: Apache-2.0
"""The program that finishes a library (models/inkling2/build.py, `finish`): it goes over the linked file of a V100 and of no other card, what it leaves is what the engine loads, and a library that it refuses is not there."""
from __future__ import annotations

from pathlib import Path

import pytest

from models.inkling2 import build
from models.inkling2.build import Recipe, Variant

MARK = "import sys, pathlib\np = pathlib.Path(sys.argv[1])\nd = p.read_bytes()\nassert b'.nv.info' in d, 'its machine code is compressed'\np.write_bytes(d + b'finished')\n"


def made(folder: Path, finish: str | None) -> Recipe:
    (folder / "small.cu").write_text('extern "C" __global__ void small(int* p) { *p = 1; }\n')
    if finish is not None:
        (folder / "finish.py").write_text(finish)
    flags = ("-std=c++17", "-O3", "-gencode", "arch=compute_70,code=sm_70", "-Xcompiler=-fPIC", "-Xptxas=-v", "-shared")
    return Recipe("small", folder, ("small.cu",), flags, folder, "", (), folder / "finish.py" if finish is not None else None, False)


@pytest.fixture
def kept(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(build, "kept", lambda: tmp_path / "kept")
    return tmp_path


def test_the_library_is_what_the_program_leaves(kept: Path) -> None:
    plain, v = Variant(made(kept, None), (), 70), Variant(made(kept, MARK), (), 70)
    build.build([plain, v], 2)
    assert v.path != plain.path and v.path.read_bytes().endswith(b"finished") and not plain.path.read_bytes().endswith(b"finished")
    before = v.path
    (kept / "finish.py").write_text(MARK + "# another program\n")
    assert v.path != before  # what an older one has left is not taken for it


def test_another_card_is_left_alone(kept: Path) -> None:
    v = Variant(made(kept, MARK), (), 86)
    build.build([v], 1)
    assert not v.path.read_bytes().endswith(b"finished")


def test_a_library_that_it_refuses_is_not_there(kept: Path) -> None:
    v = Variant(made(kept, "raise SystemExit('nobody knows this instruction')\n"), (), 70)
    with pytest.raises(SystemExit, match="nobody knows this instruction"):
        build.build([v], 1)
    assert not v.path.exists()
