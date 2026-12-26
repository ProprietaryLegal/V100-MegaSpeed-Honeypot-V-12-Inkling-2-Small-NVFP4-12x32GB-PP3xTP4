# SPDX-License-Identifier: Apache-2.0
"""What passes between the maker's modules, taken by hooks and named after DESIGN.md. The modules themselves run unchanged.

Every value has the row (token) as its first dimension. For all rows its magnitude is measured (`Ranges`); whole columns are kept for the names in
`WHOLE`, everything else for the rows asked for.
"""
from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from .. import shape
from .maker import ByRows

WHOLE = ("partial_in", "partial_mid", "k", "v", "pick", "pick_weight", "gap")
BELOW_NORMAL, BELOW_BF16 = 2.0**-14, 2.0**-17  # FP16 loses bits under the first; under the second it holds fewer than BF16 does


@dataclass
class Spread:
    """How large the values of one quantity are, and what one rounding does to them; the worst row counts."""

    values: int
    top: float  # largest magnitude
    least: float  # smallest magnitude that is not zero
    over: int  # values FP16 turns into infinity
    subnormal: int  # not zero, below FP16's normal numbers
    below_bf16: int  # not zero, so small that FP16 holds fewer bits than BF16
    fp16_error: float  # largest over the rows of |fp16(x) - x| / |x|
    bf16_error: float


class Ranges:
    """Runs along with a pass; nothing leaves the card before `result`."""

    def __init__(self) -> None:
        self.seen: dict[str, list[torch.Tensor]] = {}
        self.count: dict[str, int] = {}

    def add(self, name: str, x: torch.Tensor) -> None:
        if x.dtype != torch.float32:
            raise TypeError(f"{name}: the range is measured on FP32 values, this is {x.dtype}")
        for part in x.split(1024):  # the copies made here would not fit beside the values
            if part.numel():
                self._add(name, part)

    def _add(self, name: str, x: torch.Tensor) -> None:
        rows, size = x.reshape(x.shape[0], -1), x.abs()
        length = torch.linalg.vector_norm(rows, dim=1).clamp_min(1e-30)
        there = size > 0

        def error(kind: torch.dtype) -> torch.Tensor:
            return (torch.linalg.vector_norm(rows.to(kind).float() - rows, dim=1) / length).max()

        now = torch.stack(
            [
                size.max(),
                torch.where(there, size, math.inf).min(),
                (size >= 65520).sum().float(),
                (there & (size < BELOW_NORMAL)).sum().float(),
                (there & (size < BELOW_BF16)).sum().float(),
                error(torch.float16),
                error(torch.bfloat16),
            ]
        ).double()
        self.seen.setdefault(name, []).append(now)
        self.count[name] = self.count.get(name, 0) + x.numel()

    def result(self) -> dict[str, Spread]:
        out = {}
        for name, parts in self.seen.items():
            t = torch.stack(parts)
            top, least, over, sub, below, e16, eb = [*t.amax(0)[:1], t.amin(0)[1], *t.sum(0)[2:5], *t.amax(0)[5:]]
            out[name] = Spread(self.count[name], float(top), float(least), int(over), int(sub), int(below), float(e16), float(eb))
        return out


def card_parts(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """`weight @ x` as the four cards make it: card r multiplies its quarter of the columns. [rows, 4, outputs]"""
    n = weight.shape[1] // shape.CARDS
    return torch.stack([F.linear(x[:, r * n : (r + 1) * n], weight[:, r * n : (r + 1) * n]) for r in range(shape.CARDS)], dim=1)


class Recorder:
    """Hangs on one layer for one pass. The pass may hold several texts with rows between them that belong to none; those are left out here: `spans` are
    the texts' [first, end) in the pass, and all rows below are counted without the ones between. `rows` are those of which everything is kept, rising."""

    def __init__(self, layer: nn.Module, spans: list[tuple[int, int]], rows: torch.Tensor, ranges: Ranges | None) -> None:
        self.rows = rows
        self.ranges = ranges
        self.of_pass = torch.cat([torch.arange(a, b) for a, b in spans])  # row of ours -> row of the pass
        self.kept: dict[str, list[torch.Tensor]] = {}
        self.whole: dict[str, list[torch.Tensor]] = {}
        self._at: dict[str, int] = {}
        self._at_pass: dict[str, int] = {}
        self._handles: list[torch.utils.hooks.RemovableHandle] = []
        self._layer = layer
        self._attach(layer)

    # -- taking a value

    def take_pass(self, name: str, x: torch.Tensor) -> None:
        """`x` holds the next rows of the pass, those between the texts among them."""
        at = self._at_pass.get(name, 0)
        self._at_pass[name] = at + x.shape[0]
        lo, hi = torch.searchsorted(self.of_pass, torch.tensor([at, at + x.shape[0]])).tolist()
        self.take(name, x if hi - lo == x.shape[0] else x[(self.of_pass[lo:hi] - at).to(x.device)])

    def take(self, name: str, x: torch.Tensor) -> None:
        """`x` holds the next rows of `name`: the attention comes some rows at a time, and without the rows between the texts."""
        at = self._at.get(name, 0)
        self._at[name] = at + x.shape[0]
        if self.ranges is not None and x.is_floating_point():
            self.ranges.add(name, x)
        if name in WHOLE:
            self.whole.setdefault(name, []).append(x.cpu())
        lo, hi = torch.searchsorted(self.rows, torch.tensor([at, at + x.shape[0]])).tolist()
        self.kept.setdefault(name, []).append(x[(self.rows[lo:hi] - at).to(x.device)].cpu())  # a gigabyte in the late layers: not on the card

    def result(self) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        """The kept rows and the whole columns, in host memory. The hooks are gone afterwards."""
        for h in self._handles:
            h.remove()
        experts = self._layer.mlp.experts
        del experts._apply_gate  # the maker's own method stands behind it again
        experts.down_proj.taken = None
        if len(set(self._at.values())) != 1:
            raise RuntimeError(f"not every quantity came for every row: {self._at}")
        return {k: torch.cat(v) for k, v in self.kept.items()}, {k: torch.cat(v) for k, v in self.whole.items()}

    # -- where each value is found

    def _attach(self, layer: nn.Module) -> None:
        def after(module: nn.Module, name: str, form: Callable[[torch.Tensor], torch.Tensor]) -> None:
            self._handles.append(module.register_forward_hook(lambda m, i, o: self.take(name, form(o))))

        def after_all(module: nn.Module, name: str) -> None:
            self._handles.append(module.register_forward_hook(lambda m, i, o: self.take_pass(name, o[0])))

        def before(module: nn.Module, act: Callable[[tuple, dict], None]) -> None:
            self._handles.append(module.register_forward_pre_hook(lambda m, i, k: act(i, k), with_kwargs=True))

        def heads(n: int) -> Callable[[torch.Tensor], torch.Tensor]:  # [1, rows, n * d] -> [rows, n, d]
            return lambda x: x[0].reshape(x.shape[1], n, -1)

        def rows_first(x: torch.Tensor) -> torch.Tensor:  # [1, heads, rows, d] -> [rows, heads, d]
            return x[0].transpose(0, 1)

        def plain(x: torch.Tensor) -> torch.Tensor:
            return x[0]

        if not isinstance(layer.self_attn, ByRows):
            raise TypeError("the layer is not one of maker.decoder_layer")
        a = layer.self_attn.inner
        before(layer, lambda i, k: self.take_pass("partial_in", i[0][0]))
        if layer.attention_input is not None:
            after_all(layer.attention_input.inner.norm, "n_attn")
        before(a, self._attention_inputs)
        after(a.q_proj.linear, "q_raw", heads(shape.HEADS))
        after(a.q_proj, "q", rows_first)
        after(a.relative_position_bias.linear, "r_raw", heads(shape.HEADS))
        after(a.relative_position_bias.norm, "r", plain)
        after(a.sink_proj, "sink", plain)
        for one, side in ((a.k_proj, "k"), (a.v_proj, "v")):
            after(one.linear, f"{side}_raw", heads(shape.KEY_HEADS))
            after(one.sconv, f"{side}_conv", heads(shape.KEY_HEADS))
            after(one, side, rows_first)
            if hasattr(one.sconv, "weight_proj"):
                after(one.sconv.weight_proj, f"{side}_dyn", heads(shape.KEY_HEADS))
        before(a.o_proj, lambda i, k: self.take("att", heads(shape.HEADS)(i[0])))
        after(a.o_proj.gate_proj, "gate_raw", heads(shape.HEADS))
        self._handles.append(a.o_proj.linear.register_forward_hook(self._attention_output))
        after_all(layer.post_attention_convolution, "att_conv")
        before(layer.mlp_input, lambda i, k: self.take_pass("partial_mid", i[1][0]))
        after_all(layer.mlp_input.inner.norm, "n_mlp")
        before(layer.mlp, lambda i, k: self.take_pass("x_m", i[0][0]))
        self._handles.append(layer.mlp.gate.register_forward_hook(self._route))
        self._experts(layer.mlp.experts)
        after_all(layer.post_mlp_convolution, "exp_conv")
        after_all(layer, "partial_out")

    def _attention_inputs(self, args: tuple, kw: dict[str, torch.Tensor]) -> None:
        self.take("x_q", kw["hidden_states"][0])
        if "key_hidden_states" in kw:
            self.take("x_k", kw["key_hidden_states"][0])
            self.take("x_v", kw["value_hidden_states"][0])

    def _attention_output(self, module: nn.Linear, args: tuple[torch.Tensor], out: torch.Tensor) -> None:
        self.take("att_gated", args[0][0].reshape(-1, shape.HEADS, shape.HEAD))
        self.take("att_out", out[0])
        if self.ranges is not None:
            self.take("att_part", card_parts(args[0][0], module.weight))

    def _route(self, module: nn.Module, args: tuple[torch.Tensor], out: tuple[torch.Tensor, torch.Tensor, torch.Tensor]) -> None:
        logits, weights, index = out
        score = torch.sigmoid(logits) + module.e_score_correction_bias
        self.order = score.gather(1, index).argsort(dim=1, descending=True, stable=True)  # the maker's eight come unsorted
        best = score.topk(shape.PICKS + 1, dim=1).values
        self.take_pass("route_logit", logits)
        self.take_pass("route_score", score)
        self.take_pass("pick", index.gather(1, self.order).int())
        self.take_pass("pick_weight", weights.gather(1, self.order))
        self.take_pass("gap", best[:, shape.PICKS - 1] - best[:, shape.PICKS])  # how much the ninth lacks to be the eighth

    # -- inside the maker's loop over the experts

    def _experts(self, experts: nn.Module) -> None:
        maker_gate = experts._apply_gate
        now: dict[str, torch.Tensor] = {}

        def start(args: tuple[torch.Tensor, torch.Tensor, torch.Tensor], kw: dict) -> None:
            x, index, weights = args
            rows, dev = x.shape[0], x.device
            # A route is place * rows + row. Sorted by expert they stand as `torch.where(expert_mask[expert_idx])` gives them in the maker's loop. Found
            # once for all experts: a question to the card for each of them would cost more than the work.
            route = index.T.flatten()
            sorted_routes = route.argsort(stable=True)
            now["first"] = route.bincount(minlength=shape.EXPERTS).cumsum(0)
            now["row"], place = sorted_routes % rows, sorted_routes // rows
            now["weight"] = weights[now["row"], place]
            now["place"] = self.order.argsort(dim=1)[now["row"], place]  # where the maker's pick stands in ours
            real = self.of_pass.to(dev)
            kept_place = torch.full((rows,), -1, device=dev)  # row of the pass -> place among the kept rows
            kept_place[real[self.rows.to(dev)]] = torch.arange(len(self.rows), device=dev)
            now["here"] = kept_place[now["row"]]
            now["kept"] = (now["here"] >= 0).nonzero().flatten()
            now["counts"] = torch.zeros(rows, 1, device=dev)
            now["counts"][real] = 1
            self._first = [0, *now["first"].tolist()]
            self._first_kept = torch.searchsorted(now["kept"], torch.tensor(self._first, device=dev)).tolist()
            kept = (len(self.rows), shape.PICKS)
            now["gu"] = torch.zeros(*kept, 2 * shape.INNER, dtype=x.dtype, device=dev)
            now["h"] = torch.zeros(*kept, shape.INNER, dtype=x.dtype, device=dev)
            if self.ranges is not None:
                now["part"] = torch.zeros(rows, shape.CARDS, shape.HIDDEN, device=dev)

        def gate(gate_up: torch.Tensor) -> torch.Tensor:
            now["gate_up"], now["inner"] = gate_up, maker_gate(gate_up)
            return now["inner"]

        def down(expert: int, matrix: torch.Tensor) -> None:
            a, b = self._first[expert], self._first[expert + 1]
            at = now["kept"][self._first_kept[expert] : self._first_kept[expert + 1]]
            now["gu"][now["here"][at], now["place"][at]] = now["gate_up"][at - a]
            now["h"][now["here"][at], now["place"][at]] = now["inner"][at - a]
            if self.ranges is not None:
                row = now["row"][a:b]
                self.ranges.add("gu", now["gate_up"] * now["counts"][row])  # nothing from the rows between two texts
                self.ranges.add("h", now["inner"] * now["counts"][row])
                for at in torch.arange(a, b, device=row.device).split(512):  # some experts are chosen by most rows, and four parts of each are much
                    now["part"].index_add_(0, now["row"][at], card_parts(now["inner"][at - a], matrix) * now["weight"][at, None, None])

        def end(module: nn.Module, args: tuple, out: torch.Tensor) -> None:
            self.kept["gu"], self.kept["h"] = [now["gu"].cpu()], [now["h"].cpu()]
            self.take_pass("exp_out", out)
            if self.ranges is not None:
                self.take_pass("exp_part", now["part"])
            now.clear()

        experts._apply_gate = gate
        experts.down_proj.taken = down
        self._handles.append(experts.register_forward_pre_hook(lambda m, i, k: start(i, k), with_kwargs=True))
        self._handles.append(experts.register_forward_hook(end))
