# SPDX-License-Identifier: Apache-2.0
"""Does it fit FP16? Writes RANGE.md from what run.py measured and from the published weights themselves.

    $PY -m models.inkling2.reference.ranges chat code opinion

The weights are read once and their figures kept in <golden>/weights.json. Nothing touches the card.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import torch

from .. import shape
from .checkpoint import Checkpoint
from .record import Ranges, Spread
from .texts import load

HERE = Path(__file__).parent
FP16_TOP = 65504.0
# What DESIGN.md stores or moves in FP16, in the order of a layer, and the name run.py gives it.
STORED = {
    "n_attn": "blocks and partial, normalized (`blocks`), before the attention",
    "x_q": "x_q, input of the wide multiply",
    "x_k": "x_k (global layers)",
    "x_v": "x_v (global layers)",
    "q_raw": "Wq x, wide output",
    "gate_raw": "Wg x, wide output (gate before the sigmoid)",
    "r_raw": "Wr x, wide output",
    "sink": "Ws x, wide output (sink)",
    "k_raw": "Wk x, wide output and K history",
    "k_dyn": "weight_proj x_k, wide output (global layers)",
    "v_raw": "Wv x, wide output and V history",
    "v_dyn": "weight_proj x_v, wide output (global layers)",
    "q": "q after scale and clip (and tau)",
    "r": "r after scale and clip (and tau)",
    "k_conv": "k after the convolution, before the clip",
    "k": "k in the slot",
    "v_conv": "v after the convolution, before its norm",
    "v": "v in the slot",
    "att": "attention output before the gate",
    "att_gated": "attention output after the gate, input of Wo",
    "att_part": "one card's part of Wo's output (`part`, `mail`)",
    "att_out": "Wo's output, the four-card sum (H history)",
    "att_conv": "after attn_sconv",
    "partial_mid": "partial sum after the attention",
    "n_mlp": "blocks and partial, normalized, before the experts",
    "x_m": "x_m, input of router and experts",
    "gu": "w13 x (g and u)",
    "h": "h, the experts' inner values",
    "exp_part": "one card's part of the experts' output (`part`, `mail`)",
    "exp_out": "experts' output, the four-card sum (H history)",
    "exp_conv": "after mlp_sconv",
    "partial_out": "partial sum after the layer (the raw features are this sum)",
}


def weight_ranges(ckpt: Checkpoint, kept: Path) -> dict[str, dict]:
    """Every dense tensor of the text model and of the drafter: its spread, and the values FP16 does not hold exactly."""
    known: dict[str, dict] = json.loads(kept.read_text()) if kept.exists() else {}
    names = [n for n in ckpt.names("model.llm.") if ".mlp.experts." not in n]
    todo = [(n, ckpt.place(n)) for n in names if n not in known and ckpt.whole([n])]
    todo += [(f"mtp.{n}", p) for n, p in ckpt.header("mtp.safetensors").items() if f"mtp.{n}" not in known]
    ckpt_places = {n: p for n, p in todo}
    for name, place in ckpt_places.items():
        whole = ckpt.read(place)
        r, wrong, worst = Ranges(), 0, 0.0
        for part in whole.reshape(whole.shape[0], -1).split(16384):
            x = part.float()
            r.add(name, x)
            d = (x.half().float() - x).abs()
            wrong += int((d > 0).sum())
            worst = max(worst, float(d.max()))
        known[name] = {**asdict(r.result()[name]), "dtype": str(place.dtype).removeprefix("torch."), "inexact": wrong, "worst": worst}
    kept.write_text(json.dumps(known))
    return known


def normed_table(ckpt: Checkpoint) -> tuple[Spread, float]:
    """The normalized embedding of every token that exists: DESIGN.md stores it in FP16. The formula is the maker's RMS norm."""
    weight = ckpt.tensor("model.llm.embed.weight")[: shape.TOKENS]
    gamma = ckpt.tensor("model.llm.embed_norm.weight").float()
    r, least = Ranges(), float("inf")
    for part in weight.split(8192):
        x = part.float()
        square = x.pow(2).mean(-1, keepdim=True)
        least = min(least, float(square.min()) ** 0.5)
        r.add("table", gamma * (x * torch.rsqrt(square + shape.EPS)))
    return r.result()["table"], least


def measured(golden: Path) -> dict[int, dict[str, Spread]]:
    """What run.py saw, a layer and a quantity, over the rows of all texts."""
    files = sorted((golden / "range").glob("L??.json"))
    return {int(f.name[1:3]): {n: Spread(**raw) for n, raw in json.loads(f.read_text()).items()} for f in files}


def worst_of(a: Spread, b: Spread) -> Spread:
    return Spread(
        a.values + b.values, max(a.top, b.top), min(a.least, b.least), a.over + b.over, a.subnormal + b.subnormal, a.below_bf16 + b.below_bf16,
        max(a.fp16_error, b.fp16_error), max(a.bf16_error, b.bf16_error),
    )  # fmt: skip


def page(layers: dict[int, dict[str, Spread]], weights: dict[str, dict], table: tuple[Spread, float], texts: str) -> str:
    seen = sorted(layers)
    total: dict[str, tuple[Spread, int]] = {}
    for l, found in layers.items():
        for name, s in found.items():
            old = total.get(name)
            total[name] = (s, l) if old is None else (worst_of(old[0], s), l if s.top > old[0].top else old[1])
    stored = {n: total[n] for n in STORED if n in total}
    over = [n for n, (s, _) in stored.items() if s.over or s.top > FP16_TOP]
    coarse = [n for n, (s, _) in stored.items() if s.fp16_error > s.bf16_error]
    top_name, (top, top_layer) = max(stored.items(), key=lambda kv: kv[1][0].top)
    say = ["# Does Inkling 2 Small fit FP16?", ""]
    say += [f"MEASURED with the maker's code in FP32 (`run.py`) over every row of {texts}, layers {seen[0]} to {seen[-1]} ({len(seen)} of {shape.LAYERS}). Made by `ranges.py`; do not edit.", ""]
    say += ["## Answer", ""]
    say += [f"- Values above FP16's largest (65,504): **{'none' if not over else ', '.join(over)}**. The largest magnitude of anything stored or moved is {top.top:.4g} (`{top_name}`, layer {top_layer}), {FP16_TOP / top.top:.0f} times below the limit."]
    say += [f"- Quantities that one rounding to FP16 hurts more than one rounding to BF16, in their worst row: **{'none' if not coarse else ', '.join(coarse)}**."]
    lost = {n: w for n, w in weights.items() if w["over"]}
    rough = {n: w for n, w in weights.items() if w["fp16_error"] > w["bf16_error"] and w["dtype"] == "float32"}
    inexact = sum(w["inexact"] for w in weights.values() if w["dtype"] == "bfloat16")
    count = sum(w["values"] for w in weights.values() if w["dtype"] == "bfloat16")
    say += [f"- Weights above 65,504: **{'none' if not lost else ', '.join(lost)}** ({len(weights)} dense tensors looked at, the drafter's among them). BF16 weights that FP16 does not hold exactly: {inexact:,} of {count:,}, all smaller than 2^-14 (6.1e-5); the largest error is {max(w['worst'] for w in weights.values() if w['dtype'] == 'bfloat16'):.2g}."]
    if rough:
        say += [f"- FP32 tensors that FP16 would hold worse than BF16: {', '.join(rough)}."]
    s, least = table
    say += [f"- The normalized embedding table: largest {s.top:.4g}, smallest root mean square of a raw row {least:.3g}, worst row's error {s.fp16_error:.1e} in FP16 and {s.bf16_error:.1e} in BF16.", ""]
    say += ["## Each quantity, over all layers", ""]
    say += ["`largest`: magnitude, and the layer it was seen in. `error`: |rounded - x| / |x| of the worst row. `below 2^-17`: share of the values so small that FP16 holds fewer bits than BF16.", ""]
    say += ["| Quantity | Name in the golden files | Largest | Layer | FP16 error | BF16 error | Below 2^-17 | Above 65,504 |", "|---|---|---:|---:|---:|---:|---:|---:|"]
    for n, (s, l) in stored.items():
        say += [f"| {STORED[n]} | `{n}` | {s.top:.4g} | {l} | {s.fp16_error:.1e} | {s.bf16_error:.1e} | {s.below_bf16 / s.values:.2%} | {s.over} |"]
    columns = ("q_raw", "k_raw", "v_raw", "r_raw", "gate_raw", "sink", "k_conv", "v_conv", "att_part", "att_out", "att_conv", "partial_mid", "n_mlp", "x_q", "x_m", "gu", "h", "exp_part", "exp_out", "exp_conv", "partial_out")
    say += ["", "## Largest magnitude, layer by layer", "", "| Layer | " + " | ".join(f"`{c}`" for c in columns) + " |", "|---:|" + "---:|" * len(columns)]
    for l, found in layers.items():
        say += [f"| {l} | " + " | ".join(f"{found[c].top:.3g}" for c in columns) + " |"]
    say += ["", "## Dense weights, by kind", "", "Largest and smallest non-zero magnitude over all layers. `inexact`: BF16 values FP16 does not hold exactly.", ""]
    say += ["| Tensor | Type | Tensors | Largest | Smallest | Below 2^-14 | Inexact | Largest error |", "|---|---|---:|---:|---:|---:|---:|---:|"]
    kinds: dict[str, list[dict]] = {}
    for n, w in weights.items():
        kinds.setdefault(".".join("N" if p.isdigit() else p for p in n.removeprefix("model.llm.").split(".")), []).append(w)
    for k, ws in kinds.items():
        say += [f"| `{k}` | {ws[0]['dtype']} | {len(ws)} | {max(w['top'] for w in ws):.4g} | {min(w['least'] for w in ws):.2g} | {sum(w['subnormal'] for w in ws):,} | {sum(w['inexact'] for w in ws):,} | {max(w['worst'] for w in ws):.1e} |"]
    return "\n".join(say) + "\n"


def main() -> None:
    ask = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ask.add_argument("texts", nargs="+")
    ask.add_argument("--golden", type=Path, required=True)
    ask.add_argument("--out", type=Path, default=HERE / "RANGE.md")
    args = ask.parse_args()
    torch.set_num_threads(4)
    ckpt = Checkpoint()
    layers = measured(args.golden)
    weights = weight_ranges(ckpt, args.golden / "weights.json")
    rows = {t: len(load(args.golden / "texts" / f"{t}.json").tokens) for t in args.texts}
    args.out.write_text(page(layers, weights, normed_table(ckpt), ", ".join(f"{t} ({n} rows)" for t, n in rows.items())))
    print(args.out.read_text().split("## Each quantity")[0])


if __name__ == "__main__":
    main()
