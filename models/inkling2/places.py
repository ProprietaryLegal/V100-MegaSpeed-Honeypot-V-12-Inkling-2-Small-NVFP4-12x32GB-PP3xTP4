# SPDX-License-Identifier: Apache-2.0
"""Where things lie on this machine. The environment says it; a name that is not set is an error, never a default that
leads to another machine.

PACKS   the weights cut for the cards (pack/)
GOLDEN  the maker's own values in FP32 (reference/)
HF      the published files
INK     the build's folder. Under it BUILT, the libraries that tests load (build.py); CASES, what tests cut out of the golden files once; MAKER, the maker's own Python:
        site/ transformers main f49b28c with what it needs, renderers/ tml-renderers 0.5.3
"""
from __future__ import annotations

import json
import os
from functools import cache
from pathlib import Path


def place(name: str) -> Path:
    given = os.environ.get(name)
    if not given:
        raise RuntimeError(f"{name} is not set: source scripts/env.sh")
    return Path(given)


PACKS, GOLDEN, HF = (place(name) for name in ("PACKS", "GOLDEN", "HF"))
BUILT, CASES, MAKER = (place("INK") / name for name in ("build/tests", "build/cases", "maker"))


@cache
def whole(file: Path) -> bool:
    """Has this safetensors file arrived to its last byte? Its header says where the last tensor ends."""
    if not file.exists():
        return False
    with file.open("rb") as f:
        n = int.from_bytes(f.read(8), "little")
        ends = [v["data_offsets"][1] for k, v in json.loads(f.read(n)).items() if k != "__metadata__"]
    return file.stat().st_size == 8 + n + max(ends)
