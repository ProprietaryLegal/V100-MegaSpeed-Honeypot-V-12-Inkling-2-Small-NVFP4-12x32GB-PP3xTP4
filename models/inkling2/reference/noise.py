# SPDX-License-Identifier: Apache-2.0
"""How far the maker's own BF16 run is from his arithmetic in FP32: the line every kernel of ours has to stay inside. Writes NOISE.md.

    $PY -m models.inkling2.reference.noise chat code opinion
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file

from .. import shape
from .texts import load

HERE = Path(__file__).parent
ORDER = (
    "partial_in", "n_attn", "x_q", "x_k", "x_v", "q_raw", "q", "r_raw", "r", "gate_raw", "sink", "k_raw", "k_dyn", "k_conv", "k", "v_raw", "v_dyn", "v_conv", "v",
    "att", "att_gated", "att_out", "att_conv", "partial_mid", "n_mlp", "x_m", "route_logit", "route_score", "pick_weight", "gu", "h", "exp_out", "exp_conv", "partial_out",
)  # fmt: skip
LOCAL, FREE = 0, 1


def column(file: Path, name: str) -> torch.Tensor:
    with safe_open(file, "pt") as f:
        return f.get_tensor(name)


def quantile(x: torch.Tensor, q: float) -> float:
    """Of the rows that have a value; the k-th smallest, so that no value is made up between two."""
    x = x[~x.isnan()].sort().values
    return float("nan") if len(x) == 0 else float(x[min(len(x) - 1, int(q * len(x)))])


class Seen:
    """The errors of all texts, a layer after the other."""

    def __init__(self, golden: Path, texts: list[str]) -> None:
        self.golden, self.texts = golden, texts
        self.layers = [l for l in range(shape.LAYERS) if all((golden / t / f"L{l:02d}.noise.safetensors").exists() for t in texts)]
        self.err: list[dict[str, torch.Tensor]] = []
        self.gap: list[torch.Tensor] = []
        for l in self.layers:
            files = [load_file(golden / t / f"L{l:02d}.noise.safetensors") for t in texts]
            self.err.append({k: torch.cat([f[k] for f in files], dim=1) for k in files[0] if k != "rows"})
            self.gap.append(torch.cat([column(golden / t / f"L{l:02d}.all.safetensors", "gap") for t in texts]))


def quantities(s: Seen) -> list[str]:
    out = ["| Quantity | Local: middle row | Local: worst layer's middle row (layer) | Local: 99 of 100 rows under | Free: middle row | Free: worst layer's middle row (layer) |", "|---|---:|---:|---:|---:|---:|"]
    for name in ORDER:
        at = [(l, e[name]) for l, e in zip(s.layers, s.err) if name in e]
        if not at:
            continue
        rows = [torch.cat([e[run] for _, e in at]) for run in (LOCAL, FREE)]
        worst = [max(((quantile(e[run], 0.5), l) for l, e in at)) for run in (LOCAL, FREE)]
        out.append(
            f"| `{name}` | {quantile(rows[0], 0.5):.2e} | {worst[0][0]:.2e} ({worst[0][1]}) | {quantile(rows[0], 0.99):.2e} | {quantile(rows[1], 0.5):.2e} | {worst[1][0]:.2e} ({worst[1][1]}) |"
        )
    return out


def picks(s: Seen) -> list[str]:
    out = [
        "| Layer | Local: rows with another expert | Free: rows with another expert | Free: experts of 8 that are others, mean | Gap of all rows, middle | Gap where local differs: middle, largest | Gap where free differs: middle, largest | Partial sum after the layer, local | the same, free |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for l, e, gap in zip(s.layers, s.err, s.gap):
        other = e["all.pick"]
        where = [gap[other[run] > 0] for run in (LOCAL, FREE)]
        shown = [f"{quantile(g, 0.5):.1e}, {quantile(g, 1.0):.1e}" if len(g) else "-" for g in where]
        out.append(
            f"| {l} | {float((other[LOCAL] > 0).float().mean()):.2%} | {float((other[FREE] > 0).float().mean()):.2%} | {float(other[FREE].float().mean()):.3f} | {quantile(gap, 0.5):.1e} | {shown[0]} | {shown[1]} | "
            f"{quantile(e['all.partial_out'][LOCAL], 0.5):.2e} | {quantile(e['all.partial_out'][FREE], 0.5):.2e} |"
        )
    return out


def tokens(s: Seen) -> list[str]:
    out = [
        "| Text | Rows | Best token: FP32 = text | Best token: free BF16 differs from FP32 | Lead of FP32's best token over its second (logits): all rows, middle | where free differs: middle, largest | x_end off, free, middle row | Perplexity of the text, FP32 | free BF16 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for t in s.texts:
        e = load_file(s.golden / t / "end.safetensors")
        best, free = e["top5_token"][:, 0], e["free.top5_token"][:, 0]
        lead = e["top5_logit"][:, 0] - e["top5_logit"][:, 1]
        there = lead[best != free]
        off = torch.linalg.vector_norm(e["free.x_end"].float() - e["x_end"], dim=1) / torch.linalg.vector_norm(e["x_end"], dim=1)
        spoken = f"{quantile(there, 0.5):.2f}, {quantile(there, 1.0):.2f}" if len(there) else "-"
        out.append(
            f"| {t} | {len(best)} | {float((best[:-1] == e['tokens'][1:]).float().mean()):.1%} | {float((best != free).float().mean()):.2%} ({int((best != free).sum())}) | {quantile(lead, 0.5):.2f} | {spoken} | {quantile(off, 0.5):.2e} | "
            f"{float((-e['log_chance_of_next'][:-1]).mean().exp()):.3f} | {float((-e['free.log_chance_of_next'][:-1]).mean().exp()):.3f} |"
        )
    return out


def page(s: Seen) -> str:
    rows = {t: len(load(s.golden / "texts" / f"{t}.json").tokens) for t in s.texts}
    say = ["# The maker's own error: the line for every kernel", ""]
    say += [f"MEASURED on the RTX 3090 with the maker's code (transformers main f49b28c), over {', '.join(f'{t} ({n} rows)' for t, n in rows.items())}, layers {s.layers[0]} to {s.layers[-1]}. Made by `noise.py`; do not edit.", ""]
    say += [
        "An error is |BF16 - FP32| / |FP32| of one row, over all channels of the quantity. The BF16 run is his code as he loads it: BF16 activations and weights, the NVFP4 experts turned into BF16 matrices, FP32 only in the modules he keeps",
        "there (router, mixes, the convolutions on H and the static ones on K and V).",
        "",
        "- **Local**: each layer starts from the FP32 state, rounded once to BF16. This is the error one layer makes, and **the line for a kernel or a layer of ours** that is fed from the golden files.",
        "- **Free**: BF16 from the embedding on, his real run. This is the line for the whole engine.",
        "- `gu`, `h` and `pick_weight` count only where both runs chose the same experts in the same order.",
        "- The rows of a layer that the test is made on have their own line: `compare.py` (`held`) takes it from `L{ll}.w{first}.bf16.safetensors`. The tables here are for judging.",
        "- His own engine also rounds the experts' inputs to 4 bits (W4A4, `hf_quant_config.json`); that error comes on top of these and is not in them.",
        "",
        "## Each quantity, all layers",
        "",
    ]
    say += quantities(s)
    say += ["", "## Layer by layer: the choice of experts, and the partial sum", "", "`Gap`: score plus bias of the 8th expert minus that of the 9th, in FP32. Where a run chose another expert the gap says how close the choice was.", ""]
    say += picks(s)
    if all((s.golden / t / "end.safetensors").exists() for t in s.texts):
        say += ["", "## The end: tokens", ""]
        say += tokens(s)
    return "\n".join(say) + "\n"


def main() -> None:
    ask = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ask.add_argument("texts", nargs="+")
    ask.add_argument("--golden", type=Path, required=True)
    ask.add_argument("--out", type=Path, default=HERE / "NOISE.md")
    args = ask.parse_args()
    torch.set_num_threads(1)
    args.out.write_text(page(Seen(args.golden, args.texts)))
    print(args.out)


if __name__ == "__main__":
    main()
