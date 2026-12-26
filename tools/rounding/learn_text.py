# SPDX-License-Identifier: Apache-2.0
"""Collect 16,384 calibration tokens from public text and local distribution files."""
from __future__ import annotations

import gzip
import json
from pathlib import Path
import sys

from models.inkling2.engine.tokens import Words
from models.inkling2.house.own import questions
from models.inkling2.places import HF, place

EACH = 4096
words = Words(HF)


def some(text: str, count: int) -> list[int]:
    found = words.encode(text)
    if len(found) < count:
        raise ValueError(f"Only {len(found)} tokens, {count} needed")
    return found[:count]


def prose() -> str:
    notes = sorted(Path("/usr/share/doc/git/RelNotes").glob("2.4*"))
    if len(notes) < 6:
        raise ValueError("Install the Git 2.4x release notes for the calibration corpus")
    return "\n\n".join((gzip.decompress(p.read_bytes()) if p.suffix == ".gz" else p.read_bytes()).decode() for p in notes[-6:])


def main(path: Path) -> None:
    statute = (place("INK") / "title28.txt").read_text()
    at = statute.index("\n", len(statute) // 2)
    chats = [t for q in questions("", "") if q.name in ("program", "letter", "thinking", "counting") for t in words.chat(q.messages, "high")]
    currencies = Path("/usr/share/iso-codes/json/iso_4217.json").read_text()
    parts = {
        "statute": some(statute[at:at + 60_000], EACH),
        "source": some(Path("/usr/lib/python3.12/argparse.py").read_text()[20_000:], EACH),
        "chats and JSON": [*chats[:2048], *some(currencies, EACH - min(len(chats), 2048))],
        "prose": some(prose(), EACH),
    }
    tokens = [t for part in parts.values() for t in part]
    path.write_text(json.dumps({"name": "learn", "source": ", ".join(parts), "tokens": tokens,
                                "windows": [[len(tokens) - 16, len(tokens)]], "written": 0}))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
