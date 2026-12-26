# SPDX-License-Identifier: Apache-2.0
"""The published model, cut for the cards: `python -m models.inkling2.pack.pack OUT [--layers 0-5] [--parts embed,head,draft] [--device cpu]`.

Writes each file with its SHA-256. Supply a complete, verified source checkpoint. A completed file is left alone on a subsequent run.
The converter writes details of rounding and scales in OUT/notes/, one file per layer.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from dataclasses import asdict
from pathlib import Path

import torch

from models.inkling2 import shape as s
from models.inkling2.pack import dense, draft
from models.inkling2.pack.experts import Packer
from models.inkling2.pack.published import Published
from models.inkling2.pack.whole import save
from models.inkling2.places import HF

ROOM = 150 * 10**9  # bytes that stay free on the drive


def said(*words: object) -> None:
    print(time.strftime("%H:%M:%SZ", time.gmtime()), *words, flush=True)


def write_note(out: Path, name: str, note: dict) -> None:
    (out / "notes").mkdir(exist_ok=True)
    (out / "notes" / f"{name}.json").write_text(json.dumps(note, indent=1))


def room(out: Path, bytes_: int) -> None:
    free = shutil.disk_usage(out).free
    if free - bytes_ < ROOM:
        raise OSError(f"{free / 1e9:.0f} GB free, {bytes_ / 1e9:.1f} GB to write: less than {ROOM / 1e9:.0f} GB would stay")


def there(out: Path, names: list[str]) -> bool:
    return all((out / n).exists() for n in names)


def one_layer(layer: int, src: Published, packer: Packer, out: Path) -> None:
    t0 = time.time()
    room(out, s.CARDS * s.ExpertPack().bytes)
    read = dense.Halves(src, packer.device)
    for r, tensors in enumerate(dense.layer(layer, read)):
        save(out / s.pack_name(layer, r, "dense"), tensors)
    t1 = time.time()
    scales = packer.layer(layer)
    t2 = time.time()
    write_note(out, f"L{layer:02d}", {"rounding": {n: asdict(v) for n, v in read.notes.items()}, "scales": scales})
    said(f"layer {layer}: dense {t1 - t0:.1f} s, experts {t2 - t1:.1f} s = {s.CARDS * s.ExpertPack().bytes / 1e9 / (t2 - t1):.2f} GB/s", json.dumps(scales))


def layers(text: str) -> list[int]:
    a, _, b = text.partition("-")
    return list(range(int(a), int(b or a) + 1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("--layers", type=layers, default=[])
    ap.add_argument("--parts", type=lambda t: t.split(","), default=[])
    ap.add_argument("--hf", type=Path, default=HF)
    ap.add_argument("--device", choices=("cpu", "cuda"), default="cuda", help="cuda takes about 1.2 GB of the card; cpu about a minute of processor time a layer")
    a = ap.parse_args()
    if unknown := set(a.parts) - {"embed", "head", "draft"}:
        raise SystemExit(f"no such part: {unknown}")
    src, device = Published(a.hf), torch.device(a.device)
    torch.set_num_threads(4 if a.device == "cuda" else 1)  # on the processor the Packer's own threads do the work; with four of torch's under each it took 7 times the core seconds
    if a.device == "cuda":
        torch.cuda.set_per_process_memory_fraction(1.5 / 24)  # with the context's own it stays well under the 3 GB this lane has
    if "embed" in a.parts and not there(a.out, [f"embed.r{r}" for r in range(s.CARDS)]):
        table = dense.embedding(src)
        for r in range(s.CARDS):
            save(a.out / f"embed.r{r}", {"table": table[:, s.HIDDEN // s.CARDS * r : s.HIDDEN // s.CARDS * (r + 1)]})
        said("embed written")
    if "head" in a.parts and not there(a.out, [f"head.r{r}" for r in range(s.CARDS)]):
        read = dense.Halves(src, device)
        for r, tensors in enumerate(dense.head(read)):
            save(a.out / f"head.r{r}", tensors)
        write_note(a.out, "head", {"rounding": {n: asdict(v) for n, v in read.notes.items()}})
        said("head written")
    if "draft" in a.parts and not there(a.out, [f"draft.r{r}" for r in range(s.CARDS)]):
        read = dense.Halves(src, device)
        for r, tensors in enumerate(draft.cards(read)):
            save(a.out / f"draft.r{r}", tensors)
        write_note(a.out, "draft", {"rounding": {n: asdict(v) for n, v in read.notes.items()}})
        said("draft written")
    packer = Packer(src, a.out, device) if a.layers else None
    left = [n for n in a.layers if not there(a.out, [s.pack_name(n, r, w) for r in range(s.CARDS) for w in ("dense", "experts")])]
    said("layers to pack:", left)
    while left:
        ready = [n for n in left if src.whole(dense.names(n) + packer.names(n))]
        for n in ready:
            one_layer(n, src, packer, a.out)
            left.remove(n)
        if left and not ready:
            raise FileNotFoundError(f"Missing or incomplete checkpoint shards for layers {left}")
    said("end")


if __name__ == "__main__":
    os.umask(0o002)
    main()
