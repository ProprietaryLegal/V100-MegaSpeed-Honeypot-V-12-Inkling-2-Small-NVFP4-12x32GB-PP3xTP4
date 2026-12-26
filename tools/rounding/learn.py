# SPDX-License-Identifier: Apache-2.0
"""learn.py MOMENTS OUT SECONDS [--bits 8 | 8,gate=6,out=7] [--damp 0.3] [--layers ...] [--pack FOLDER] [--plain] : learnt rounding of the dense matrices of all layers whose moments lie in MOMENTS (cov.py's
moments.stageN.safetensors), as files that inkling2_dense_take reads: OUT/L05.r2.wide and .out, {"code": INT8 (9 bits: INT16) [rows][inputs], "factor": UINT8 [rows][inputs / 32], "power": FP32 [rows]}.
A matrix that has rows of 9 bits is kept in the format of 9, any other one in the format of 8; what was rounded to fewer stands there with codes that are multiples of 2, 4, ..: so the kernels there are
say how good fewer bits would be. Rows are named by what they
make: q gate r sink k k_dyn v v_dyn, out. What lies there already stays. The rows of the four cards that see the same input are learnt together; the out matrix over the gates of all four cards at once, so
that one card's rounding makes good for another's. --plain: no learning, the nearest numbers (what fewer bits cost without it). No layer is begun behind SECONDS: exit 3."""
import argparse
import re
import time
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

import learnt
from models.inkling2 import shape as s
from models.inkling2.engine.packs import load_dense
from models.inkling2.places import PACKS

PARTS = ("q", "gate", "r", "sink", "k", "k_dyn", "v", "v_dyn")
p = argparse.ArgumentParser()
p.add_argument("moments", type=Path), p.add_argument("out", type=Path), p.add_argument("seconds", type=float)
p.add_argument("--bits", default="8"), p.add_argument("--damp", type=float, default=0.3), p.add_argument("--layers", type=int, nargs="*", default=list(range(s.LAYERS)))
p.add_argument("--pack", type=Path, default=PACKS), p.add_argument("--plain", action="store_true"), p.add_argument("--piece", type=int, default=3, help="layers a stage of the run that kept the moments")
p.add_argument("--form", type=int, default=8, help="9: also what has 8 bits and fewer is kept in the format of 9, for a run that gives both matrices the same")
a = p.parse_args()
if not re.fullmatch(r"\d(,(q|gate|r|sink|k|k_dyn|v|v_dyn|out)=\d)*", a.bits):
    raise SystemExit(f"bits: {a.bits}")
first, *others = a.bits.split(",")
bits = dict.fromkeys((*PARTS, "out"), int(first)) | {name: int(n) for name, n in (o.split("=") for o in others)}
if max(bits.values()) > 9:
    raise SystemExit("9 bits at most")
form = {"wide": max(a.form, *(bits[name] for name in PARTS)), "out": max(a.form, bits["out"])}
began, device = time.monotonic(), torch.device("cuda")
torch.set_grad_enabled(False)
a.out.mkdir(parents=True, exist_ok=True)
(a.out / "made").write_text(f"{a}\n")


def per_row(layer: int, span: slice) -> torch.Tensor:
    """How many bits the rows of this stretch of one card's wide matrix get."""
    at, found = s.Wide(layer), torch.zeros(s.Wide(layer).rows, dtype=torch.int64)
    for name in PARTS:
        found[getattr(at, name)] = bits[name]
    return found[span].to(device)


def rounded(w: torch.Tensor, c: torch.Tensor, n: torch.Tensor, top: int) -> learnt.Rounded:
    most = 2 ** (n - 1) - 1
    return (learnt.plain(w, most) if a.plain else learnt.learnt(w, *learnt.leads(c, a.damp), most)).within(n, top)


def keep(layer: int, r: int, which: str, parts: list[learnt.Rounded]) -> None:
    """parts: of the rows, one behind the other."""
    code = torch.cat([x.code for x in parts])
    file, new = a.out / f"L{layer:02d}.r{r}.{which}", a.out / f"L{layer:02d}.r{r}.{which}.new"
    save_file({"code": (code if form[which] == 9 else code.char()).cpu().contiguous(), "factor": torch.cat([x.factor for x in parts]).cpu().contiguous(), "power": torch.cat([x.power for x in parts]).cpu().contiguous()}, new)
    new.rename(file)


def some(r: learnt.Rounded, rows: slice, inputs: slice) -> learnt.Rounded:
    return learnt.Rounded(r.code[rows, inputs], r.factor[rows, inputs.start // 32 : inputs.stop // 32], r.power[rows])


def off(w: torch.Tensor, x: learnt.Rounded, c: torch.Tensor) -> str:
    d = x.values() - w
    return f"{float((((d @ c) * d).sum() / ((w @ c) * w).sum()) ** 0.5) * 1e4:.2f}"


late = []
for layer in a.layers:
    if all((a.out / f"L{layer:02d}.r{r}.{which}").exists() for r in range(s.CARDS) for which in ("wide", "out")):
        continue
    if time.monotonic() - began > a.seconds:
        late.append(layer)
        continue
    t0, spans, said = time.monotonic(), s.Wide(layer).groups if s.is_global(layer) else (slice(0, s.Wide(layer).rows),), []
    with safe_open(a.moments / f"moments.stage{layer // a.piece}.safetensors", "pt") as f:
        dense = [load_dense(a.pack, layer, r, device) for r in range(s.CARDS)]
        wide: list[list[learnt.Rounded]] = [[] for _ in dense]
        for i, span in enumerate(spans):
            w, c, rows = torch.cat([d.wide[span].float() for d in dense]), learnt.whole(f.get_tensor(f"L{layer}.wide.{i}"), device), span.stop - span.start
            new = rounded(w, c, per_row(layer, span).repeat(s.CARDS), form["wide"])
            for r in range(s.CARDS):
                wide[r].append(some(new, slice(r * rows, (r + 1) * rows), slice(0, w.shape[1])))
            said.append(f"wide.{i} {off(w, new, c)}")
        w, c = torch.cat([d.out.float() for d in dense], dim=1), learnt.whole(f.get_tensor(f"L{layer}.out"), device)
        new = rounded(w, c, torch.full((w.shape[0],), bits["out"], device=device), form["out"])
        said.append(f"out {off(w, new, c)}")
    for r in range(s.CARDS):
        keep(layer, r, "wide", wide[r])
        keep(layer, r, "out", [some(new, slice(0, w.shape[0]), slice(r * s.Q, (r + 1) * s.Q))])
    print(f"layer {layer}, {time.monotonic() - t0:.1f} s; results off on the text it was learnt from, 1e-4: {', '.join(said)}", flush=True)
print(f"{time.monotonic() - began:.0f} s, card {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB" + (f"; NOT DONE for want of time: layers {late}" if late else ""))
raise SystemExit(3 if late else 0)
