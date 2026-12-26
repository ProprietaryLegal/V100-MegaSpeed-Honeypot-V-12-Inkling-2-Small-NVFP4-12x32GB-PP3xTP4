# SPDX-License-Identifier: Apache-2.0
"""A second pack beside a first one: in every dense file the two large matrices lie as the kernel of writing reads them (decode/kernels/inkling2_dense), under names that say their bits (`out.9`,
`wide.8`: engine/weights.py, Laid), so that no start makes them; every other file is a link into the first pack.

    python -m models.inkling2.pack.lay PACK OUT --library libinkling2_dense.so --bits 8/9 [--numbers FOLDER] [--layers 0-47]     on any card, about 1 GB of it
    python -m models.inkling2.pack.lay PACK OUT --links                                                                         where the pack is to stand, when all its files are there

--numbers: what a learnt rounding has chosen, FOLDER/L05.r2.wide and .out: {"code": whole numbers [rows][inputs], "factor": [rows][inputs / 32], "power": [rows]}, as struct InkDenseTake takes them,
for every matrix of 8 or 9 bits; without it, and with 11 and 12 bits, every weight goes to the nearest number there is. What was laid is opened again by the kernel's other half and compared
with the numbers it was made of, before the file gets its name.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import torch
from safetensors.torch import load_file

from decode.kernels.inkling2_dense.dense import Library, Matrix, reading_order
from models.inkling2 import shape as s
from models.inkling2.engine.bits import DenseBits
from models.inkling2.pack.experts import pages
from models.inkling2.pack.pack import layers, said
from models.inkling2.pack.sums import of_file, read
from models.inkling2.pack.whole import save

NEAREST = 9  # bits; with more of them there is nothing to choose
LINE = 512  # bytes: what a warp takes at once. Of a matrix that begins between two of them the card would have to bring five pieces of 128 bytes where four will do


def groups(layer: int, which: str) -> tuple[int, int, int]:
    q, k, v = (g.stop - g.start for g in s.Wide(layer).groups)
    return (q, k, v) if which == "wide" else (s.HIDDEN, 0, 0)


def worth(given: dict[str, torch.Tensor]) -> torch.Tensor:
    """The weights that chosen numbers stand for (FP64), from the words of tile.cuh: code times factor rounded once to FP16, times the row's power of two."""
    factors = torch.tensor([(1 + m / 32) * 2.0 ** (b - 7) for b in range(8) for m in range(32)], dtype=torch.float64, device=given["code"].device)
    each = factors[given["factor"].long()].repeat_interleave(32, dim=1)
    return (given["code"].double() * each).float().half().double() * given["power"].double()[:, None]


def laid(lib: Library, layer: int, r: int, which: str, plain: torch.Tensor, bits: int, numbers: Path | None) -> torch.Tensor:
    rows = groups(layer, which)
    if numbers is None or bits > NEAREST:
        return Matrix.of(lib, plain, rows, bits).data
    given = load_file(numbers / f"L{layer:02d}.r{r}.{which}", device=str(plain.device))
    if given["code"].shape != plain.shape:
        raise ValueError(f"layer {layer}, card {r}, {which}: numbers for {tuple(given['code'].shape)}, the matrix is {tuple(plain.shape)}")
    m, want, at = Matrix.taken(lib, given["code"].short(), given["factor"], given["power"], rows, bits), worth(given), 0
    opened = reading_order(m.opened())
    for n in rows:  # each group begins a tile of its own
        if not torch.equal(opened[:n], want[at : at + n]):
            raise RuntimeError(f"layer {layer}, card {r}, {which}: what the kernel reads is not what was chosen")
        opened, at = opened[-(-n // 32) * 32 :], at + n
    return m.data


def one(pack: Path, out: Path, lib: Library, layer: int, r: int, bits: DenseBits, numbers: Path | None, device: torch.device) -> None:
    name, mine, at = s.pack_name(layer, r, "dense"), dict[str, torch.Tensor](), 0
    tensors = load_file(pack / name, device=str(device))
    for which in ("out", "wide"):  # in this order each begins on a line
        if at % LINE:
            raise ValueError(f"{name}: the {which} matrix would begin at byte {at}, between two lines")
        n = bits.at(layer, which)
        mine[f"{which}.{n}"] = m = laid(lib, layer, r, which, tensors.pop(which), n, numbers)
        at += m.numel()
    save(out / name, mine | tensors)


def link(pack: Path, out: Path) -> None:
    """The rest of the pack, and SUMS.json for all of it."""
    known, cpu = read(pack), torch.device("cpu")
    room, dense = pages(16 << 20, cpu), {s.pack_name(layer, r, "dense") for layer in range(s.LAYERS) for r in range(s.CARDS)}
    if missing := sorted(name for name in dense if not (out / name).exists()):
        raise FileNotFoundError(f"{out}: {', '.join(missing[:4])} and {len(missing)} in all are not laid yet")
    for file in pack.resolve().iterdir():  # what stands beside a file, its sums and marks, goes with it
        if file.name != "SUMS.json" and ".".join(file.name.split(".")[:2]) not in dense and not (out / file.name).is_symlink():
            (out / file.name).symlink_to(file.resolve())  # the file itself: a pack of links may go
    sums = {name: asdict(of_file(out / name, room, cpu) if name in dense else known[name]) for name in sorted(known)}
    (out / "SUMS.json").write_text(json.dumps(sums, indent=1))
    said(f"{len(dense)} files of its own, {len(known) - len(dense)} links, {sum(x['bytes'] for x in sums.values()) / 1e9:.1f} GB in all")


def main() -> None:
    ask = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ask.add_argument("pack", type=Path)
    ask.add_argument("out", type=Path)
    ask.add_argument("--links", action="store_true")
    ask.add_argument("--library", type=Path)
    ask.add_argument("--bits", type=DenseBits.of)
    ask.add_argument("--numbers", type=Path)
    ask.add_argument("--layers", type=layers, default=list(range(s.LAYERS)))
    a = ask.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if a.links:
        return link(a.pack, a.out)
    if not a.library or not a.bits:
        ask.error("--library and --bits, or --links")
    lib = Library(a.library)
    for layer in a.layers:
        for r in range(s.CARDS):
            if not (a.out / s.pack_name(layer, r, "dense")).exists():
                one(a.pack, a.out, lib, layer, r, a.bits, a.numbers, torch.device("cuda"))
        said(f"layer {layer}: {a.bits.at(layer, 'wide')} and {a.bits.at(layer, 'out')} bits")


if __name__ == "__main__":
    main()
