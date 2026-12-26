# SPDX-License-Identifier: Apache-2.0
"""Is the reference right, and would it show a mistake?

    $PY -m pytest models/inkling2/tests/test_reference.py        needs the maker's transformers (MAKER, places.py) and 3 GB of a card

What the values are held against comes from elsewhere: the maker's published test (prompt, answer, logits), arithmetic from the bytes of the file, and
the formulas of DESIGN.md section 2, written here from that page and not from the maker's code. The spoiled runs must be seen.
"""
from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors import safe_open
from safetensors.torch import load_file

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from models.inkling2 import shape as s  # noqa: E402
from models.inkling2.reference import card, drafter, maker  # noqa: E402
from models.inkling2.reference.checkpoint import Checkpoint  # noqa: E402
from models.inkling2.reference.compare import Window, held, off  # noqa: E402
from models.inkling2.reference.run import FP32, State, lay, through  # noqa: E402
from models.inkling2.reference.texts import GOLDEN, load  # noqa: E402

T = torch.Tensor
ck = Checkpoint()
device = card.take(3)


def have(text: str, layer: int, first: int) -> None:
    if not (GOLDEN / text / f"L{layer:02d}.w{first:05d}.safetensors").exists():
        pytest.skip(f"could not check: layer {layer} of {text} is not in the golden folder")


# ---- the page's formulas ---------------------------------------------------------------------------------------------------------


def w(layer: int, name: str) -> T:
    return ck.tensor(f"model.llm.layers.{layer}.{name}").float()


def rms(x: T) -> T:
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)


def clip(x: T, limit: float) -> T:
    return x * (limit / (torch.linalg.vector_norm(x, dim=-1, keepdim=True) + 1e-6)).clamp(max=1)


def mix(n: T, q: T) -> T:
    a = torch.softmax((n @ q) / math.sqrt(s.HIDDEN), dim=1)
    return (a[:, :, None] * n).sum(1)


def conv(before: T, y: T, taps: T, divisor: float) -> T:
    """`taps` [lag] or [rows, lag] in front of the channels; `before` are the three rows that come before `y`."""
    z = torch.cat([before, y])
    out = y.clone()
    for lag in range(s.TAPS):
        out += (taps[lag] if taps.dim() == y.dim() else taps[:, lag]) * z[3 - lag : 3 - lag + len(y)]
    return out / math.sqrt(divisor)


def expert_matrix(layer: int, which: str, e: int) -> T:
    """From the bytes: code * scale * amax / denominator; FP4 e2m1 two in a byte, low nibble first; FP8 e4m3 scales, one for 16 codes. On the card, in FP64."""

    def row(what: str) -> T:
        p = ck.place(maker.expert_name(layer, f"{which}_{what}"))
        size = p.bytes // p.shape[0]
        raw = np.fromfile(p.file, dtype=np.uint8, count=size, offset=p.start + e * size)
        return torch.from_numpy(raw).cuda().view(s.HIDDEN, -1).long()

    code, scale = row("weight"), row("weight_scale")
    nibble = torch.stack([code & 15, code >> 4], dim=2).flatten(1)
    value = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], dtype=torch.float64).cuda()[nibble & 7] * (1 - 2 * (nibble >> 3))
    exponent, fraction, sign = (scale >> 3) & 15, (scale & 7).double() / 8, 1 - 2 * (scale >> 7)
    size = torch.where(exponent == 0, fraction * 2.0**-6, (1 + fraction) * torch.exp2((exponent - 7).double())) * sign
    amax = float(ck.tensor(maker.expert_name(layer, f"{which}_weight_amax"))[e])
    denominator = float(ck.tensor(maker.expert_name(layer, f"{which}_weight_outer_scale_denominator")))
    assert denominator == 2688
    return (value * size.repeat_interleave(16, dim=1) * amax / denominator).float()


def by_the_page(layer: int, g: dict[str, T], first: int, k_all: T, v_all: T) -> dict[str, T]:
    """Every value of a layer from the ones before it, as DESIGN.md writes it down. `g`: a golden window; each step starts from golden values."""
    far, rows, out = s.is_global(layer), len(g["partial_in"]), {}
    at = torch.arange(first, first + rows)
    if layer:
        queries = ck.tensor(f"model.llm.attn_res.attn_queries.{layer - 1}")
        if far:
            for i, side in enumerate("qkv"):
                out[f"x_{side}"] = rms(mix(g["n_attn"], queries[i])) * w(layer, f"{side}_input_norm.weight")
        else:
            out["x_q"] = rms(mix(g["n_attn"], queries)) * w(layer, "attn_norm.weight")
        out["n_attn"] = torch.cat([g["n_attn"][:, :-1], rms(g["partial_in"])[:, None]], dim=1)
        done = g["n_attn"][:, :-1]
    else:
        out["x_q"] = rms(g["partial_in"]) * w(layer, "attn_norm.weight")
        done = g["partial_in"][:, None][:, :0]
    x = {"q": g["x_q"], "k": g.get("x_k", g["x_q"]), "v": g.get("x_v", g["x_q"])}
    out["q_raw"] = (x["q"] @ w(layer, "attn.wq_du.weight").T).view(rows, s.HEADS, s.HEAD)
    out["r_raw"] = (x["q"] @ w(layer, "attn.wr_du.weight").T).view(rows, s.HEADS, s.REL)
    out["gate_raw"] = (x["q"] @ w(layer, "attn.gate_attn.weight").T).view(rows, s.HEADS, s.HEAD)
    out["sink"] = x["q"] @ w(layer, "attn.attn_sink_proj.weight").T
    tau = 1 + 0.1 * torch.log(((at + 1) / 8192).clamp(min=1))[:, None, None] if far else 1.0
    out["q"] = clip(w(layer, "attn.q_l2_clip.scale") * g["q_raw"], 22.6274) * tau
    out["r"] = clip(w(layer, "attn.rel_l2_clip.scale") * g["r_raw"], 8) * tau
    for side in "kv":
        out[f"{side}_raw"] = (x[side] @ w(layer, f"attn.w{side}_dv.weight").T).view(rows, s.KEY_HEADS, s.HEAD)
        if far:
            out[f"{side}_dyn"] = (x[side] @ w(layer, f"attn.{side}_sconv.weight_proj").T).view(rows, s.KEY_HEADS, s.TAPS)
            fixed = w(layer, f"attn.{side}_sconv.static_w").view(1, s.TAPS, s.KEY_HEADS, s.HEAD)
            taps, divisor = fixed + g[f"{side}_dyn"].transpose(1, 2)[..., None], 9.0
        else:
            taps, divisor = w(layer, f"attn.{side}_sconv.weight")[:, 0].flip(1).T.view(s.TAPS, s.KEY_HEADS, s.HEAD), 5.0
        out[f"{side}_conv"] = conv(g[f"before.{side}_raw"], g[f"{side}_raw"], taps, divisor)
    out["k"], out["v"] = clip(g["k_conv"], 22.6274), rms(g["v_conv"])
    proj = w(layer, "attn.rel_logits_proj.proj")
    att = []
    for i, p in enumerate(at.tolist()):
        d = torch.arange(p + 1 if far else min(p + 1, s.REACH))
        keys, values = (z[p - d].repeat_interleave(6, dim=1) for z in (k_all, v_all))  # [d, 48, 128]: key head h serves query heads 6h to 6h + 5
        near = d[d < s.REACH]
        bias = torch.zeros(s.HEADS, len(d))
        bias[:, : len(near)] = g["r"][i] @ proj[:, near]
        score = torch.einsum("hc,dhc->hd", g["q"][i], keys) / math.sqrt(s.HEAD) + bias
        a = torch.softmax(torch.cat([score, g["sink"][i][:, None]], dim=1), dim=1)[:, :-1]
        att.append(torch.einsum("hd,dhc->hc", a, values))
    out["att"] = torch.stack(att)
    out["att_gated"] = g["att"] * torch.sigmoid(g["gate_raw"])
    wo = w(layer, "attn.wo_ud.weight")
    out["att_out"] = g["att_gated"].flatten(1) @ wo.T
    out["att_part"] = torch.stack([g["att_gated"].flatten(1)[:, 1536 * r : 1536 * r + 1536] @ wo[:, 1536 * r : 1536 * r + 1536].T for r in range(4)], dim=1)
    out["att_conv"] = conv(g["before.att_out"], g["att_out"], w(layer, "attn_sconv.weight")[:, 0].flip(1).T, 5.0)
    out["partial_mid"] = g["att_conv"] if layer % 6 == 0 else g["partial_in"] + g["att_conv"]
    done = torch.cat([done, rms(g["partial_in"])[:, None]], dim=1) if layer % 6 == 0 else done
    out["n_mlp"] = torch.cat([done, rms(g["partial_mid"])[:, None]], dim=1)
    out["x_m"] = rms(mix(g["n_mlp"], ck.tensor(f"model.llm.attn_res.mlp_queries.{layer}"))) * w(layer, "mlp_norm.weight")
    out["route_logit"] = g["x_m"] @ w(layer, "mlp.gate.weight").T
    chance = torch.sigmoid(g["route_logit"])
    out["route_score"] = chance + w(layer, "mlp.gate.bias")
    pick = out["route_score"].topk(8, dim=1).indices
    out["pick"] = pick.int()
    out["pick_weight"] = chance.gather(1, pick) / (chance.gather(1, pick).sum(1, keepdim=True) + 1e-20) * 8
    gu, h, part = torch.zeros_like(g["gu"]), torch.zeros_like(g["h"]), torch.zeros(rows, 4, s.HIDDEN)
    for e in g["pick"].unique().tolist():
        w13, w2 = expert_matrix(layer, "w13", e), expert_matrix(layer, "w2", e)
        row, place = (g["pick"] == e).nonzero().T
        both = (g["x_m"][row].cuda() @ w13.T).cpu()
        gu[row, place] = torch.cat([both[:, 0::2], both[:, 1::2]], dim=1)  # rows alternate gate, up
        gate, up = both[:, 0::2], both[:, 1::2]
        inner = 4 * torch.tanh(gate / 4) * torch.sigmoid(gate) * 25 * torch.tanh(up / 25)
        h[row, place] = inner
        for r in range(4):
            mine = slice(576 * r, 576 * r + 576)
            part[:, r].index_add_(0, row, (inner[:, mine].cuda() @ w2[:, mine].T).cpu() * g["pick_weight"][row, place][:, None])
    out |= {"gu": gu, "h": h, "exp_part": part, "exp_out": part.sum(1)}
    out["exp_conv"] = conv(g["before.exp_out"], g["exp_out"], w(layer, "mlp_sconv.weight")[:, 0].flip(1).T, 5.0)
    out["partial_out"] = g["partial_mid"] + g["exp_conv"]
    return out


@pytest.mark.parametrize("layer,text,first", [(0, "chat", 38), (1, "code", 1016), (5, "opinion", 1016), (6, "opinion", 4088), (47, "opinion", 5108)])
def test_design_page_is_the_makers_arithmetic(layer: int, text: str, first: int) -> None:
    have(text, layer, first)
    g = load_file(GOLDEN / text / f"L{layer:02d}.w{first:05d}.safetensors")
    whole = load_file(GOLDEN / text / f"L{layer:02d}.all.safetensors")
    mine = by_the_page(layer, g, first, whole["k"], whole["v"])
    assert torch.equal(mine.pop("pick").sort(1).values, g["pick"].sort(1).values)
    wrong = {k: f"{float(off(v, g[k]).max()):.1e}" for k, v in mine.items() if float(off(v, g[k]).max()) > 2e-5}
    assert not wrong
    assert set(g) - set(mine) <= {"pick", "gap", "partial_in"} | {k for k in g if k.startswith("before.")}, "a quantity nobody has looked at"


# ---- a mistake must show ---------------------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def layer_one() -> dict:
    """Layer 1 and the short text, as run.py has them."""
    have("chat", 1, 38)
    layer = 1
    texts = lay([load(GOLDEN / "texts" / "chat.json")], GOLDEN, plain=False)
    whole = load_file(GOLDEN / "chat" / "L01.all.safetensors")
    embedding = load_file(GOLDEN / "chat" / "L00.all.safetensors")["partial_in"]
    room = torch.empty(maker.expert_bytes(ck, layer), dtype=torch.uint8)
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(8) as pool:
        experts = maker.read_experts(ck, layer, room, pool)
    dense = {n: ck.tensor(n) for n in maker.dense_names(ck, layer)}
    return {"layer": layer, "texts": texts, "state": State(whole["partial_in"], embedding[:, None]), "experts": experts, "dense": dense, "golden": load_file(GOLDEN / "chat" / "L01.w00038.safetensors")}


def run_it(one: dict) -> dict[str, T]:
    made = maker.decoder_layer(maker.text_config(ck), one["layer"], one["dense"], one["experts"], FP32, device)
    _, kept, _ = through(made, one["texts"], one["state"], FP32, device, None)
    return {k: v[38:54].cpu() for k, v in kept.items()}  # of the short text every row is kept


def worst_channel(b: T, a: T) -> float:
    """The largest deviation of one channel over the rows, measured by the size of a usual value."""
    return float((b - a).abs().max() / a.pow(2).mean().sqrt())


def test_same_again(layer_one: dict) -> None:
    again = run_it(layer_one)
    assert torch.equal(again["pick"], layer_one["golden"]["pick"])
    assert max(worst_channel(v, layer_one["golden"][k]) for k, v in again.items() if k not in ("pick", "gap")) < 2e-5


def test_one_scale_byte_shows(layer_one: dict) -> None:
    e = int(layer_one["golden"]["pick"][15, 0])
    scale = layer_one["experts"].tensors["w13_weight_scale"].view(torch.uint8)
    old = int(scale[e, 100, 7])
    scale[e, 100, 7] = old + 1 if old & 127 < 126 else old - 1
    try:
        bad = run_it(layer_one)
    finally:
        scale[e, 100, 7] = old
    gu, g = bad["gu"], layer_one["golden"]
    assert worst_channel(gu[15, 0], g["gu"][15, 0]) > 2e-4  # row 100 of w13 is gate 50
    assert int((gu[15, 0] - g["gu"][15, 0]).abs().argmax()) == 50
    assert float((gu[15, 0] - g["gu"][15, 0]).abs().topk(2).values[1]) < 1e-4 * float(g["gu"][15, 0].abs().max())


def test_a_swapped_gate_and_up_shows(layer_one: dict) -> None:
    e = int(layer_one["golden"]["pick"][15, 0])
    weights = [layer_one["experts"].tensors[f"w13_weight{end}"].view(torch.uint8) for end in ("", "_scale")]
    old = [x[e, 200:202].clone() for x in weights]
    for x, o in zip(weights, old):
        x[e, 200:202] = o.flip(0)
    try:
        bad = run_it(layer_one)
    finally:
        for x, o in zip(weights, old):
            x[e, 200:202] = o
    d = (bad["h"][15, 0] - layer_one["golden"]["h"][15, 0]).abs()
    assert int(d.argmax()) == 100
    assert worst_channel(bad["exp_out"][15], layer_one["golden"]["exp_out"][15]) > 1e-4


def test_a_shifted_convolution_tap_shows(layer_one: dict) -> None:
    dense = dict(layer_one["dense"])
    name = "model.llm.layers.1.mlp_sconv.weight"
    dense[name] = dense[name].roll(1, dims=2)
    bad = run_it({**layer_one, "dense": dense})
    window = Window(GOLDEN, "chat", 1, 38)
    assert held("exp_out", bad["exp_out"], window).inside
    assert not held("exp_conv", bad["exp_conv"], window).inside


# ---- the drafter -----------------------------------------------------------------------------------------------------------------


def guesses_of(text: str, rows: int | None = None, shift: int = 0) -> tuple[drafter.Everywhere, dict[str, T], T, T]:
    """A block at every place of the text's first rows: the run, everything it noted, and the text's tokens and features. `shift` spoils it: each place gets the
    features of another one."""
    file = GOLDEN / text / "features.safetensors"
    if not file.exists():
        pytest.skip(f"could not check: {text} has not been through all 48 layers")
    with safe_open(file, "pt") as f:
        feature = f.get_slice("feature")[:, :rows].roll(shift, dims=1)
    tokens = load_file(GOLDEN / text / "end.safetensors")["tokens"][:rows].long()
    notes = drafter.Notes(torch.arange(len(tokens) - 1) if rows is None else torch.arange(0))
    with torch.no_grad():
        run = drafter.everywhere(drafter.Drafter(ck, device), feature, tokens, notes)
    return run, notes.result(), tokens, feature


def test_the_drafter_read_twice() -> None:
    """Lane DRAFT has read the same source for itself (`plain.py` beside its kernels). On the features of the short text both readings say the same."""
    mine, noted, tokens, feature = guesses_of("chat")
    spec = importlib.util.spec_from_file_location("inkling2_draft_plain", ROOT / "drafting/kernels/inkling2_draft/plain.py")
    plain = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = plain
    spec.loader.exec_module(plain)
    seen: dict[str, T] = {}

    def watch(name: str, x: T) -> None:
        seen[name] = torch.cat([seen[name], x.cpu()]) if name in seen else x.cpu()

    with torch.no_grad():
        other = plain.Drafter(device)
        by_row = feature.transpose(0, 1)
        contexts = [other.context(by_row, i) for i in range(5)]
        anchors = tokens[mine.place].to(device)
        guess = other.steps(other.block(anchors, mine.place, contexts, watch), other.mix(by_row, 5)[mine.place - 1], anchors, watch)
    assert torch.equal(mine.guesses.pick, guess.tokens.cpu())
    pairs = {"hidden": (noted["hidden"][:, 1:], seen["hidden"]), "state": (noted["state"], seen["states"]), "latent": (noted["latent"], seen["latents"])}
    for i in range(5):
        pairs |= {f"D{i}.k_ctx": (mine.seen[i].k, contexts[i].k), f"D{i}.v_ctx": (mine.seen[i].v, contexts[i].v)}
        pairs |= {f"D{i}.{a}": (noted[f"D{i}.{a}"], seen[f"L{i}.{b}"]) for a, b in (("q", "q"), ("k", "k"), ("v", "v"), ("att", "attended"), ("mid", "after_attention"))}
    pairs |= {f"logit {j + 1}": (noted["logit"][:, j], seen[f"logits{j}"][:, : s.TOKENS]) for j in range(7)}
    wrong = {k: f"{float(off(a.cpu(), b.cpu().reshape(a.shape)).max()):.1e}" for k, (a, b) in pairs.items() if float(off(a.cpu(), b.cpu().reshape(a.shape)).max()) > 2e-4}
    assert not wrong


def test_the_drafter_needs_every_place_where_it_belongs() -> None:
    """No figure of its makers is known, but a drafter that is read right must often say what the target says next; with each place's features moved to its
    neighbour it must not."""

    def share(shift: int) -> float:
        run, _, _, _ = guesses_of("code", 512, shift)
        best = load_file(GOLDEN / "code" / "end.safetensors")["top5_token"][:512, 0].long()
        return float((run.guesses.pick[:, 0] == best[run.place]).float().mean())

    right, spoiled = share(0), share(1)
    print(f"first guess right: {right:.1%}, with the features one place off: {spoiled:.1%}")
    assert right > 0.5 and spoiled < 0.6 * right


# ---- what the maker has published ------------------------------------------------------------------------------------------------

SKY_FIRST_LOGITS = torch.tensor([-16.551239013671875, -15.015604972839355, -17.647777557373047, -13.765021324157715, -17.565834045410156])


def test_says_what_the_maker_says() -> None:
    """transformers, tests/models/inkling2/test_modeling_inkling2.py, test_integration_text: 24 tokens of prompt, 30 of answer, and the first five logits of
    the first answer row. His experts are in MXFP8 where ours are in NVFP4, and his run is BF16. He writes that sglang and Transformers part at the 25th
    token ("... longer red wavelengths") on a near tie: there, and only there, another token may win."""
    f = GOLDEN / "chat" / "end.safetensors"
    if not f.exists():
        pytest.skip("could not check: the short text has not been through all 48 layers")
    end = load_file(f)
    behind = end["behind"][23:53]
    others = [i for i, x in enumerate(behind.tolist(), 1) if x > 0]
    assert others in ([], [25]) and float(behind.max()) < 0.2, (others, behind.max())
    first = s.LOGIT_CAP * torch.tanh(ck.tensor("model.llm.unembed.weight")[:5].float() @ end["x_end"][23] / s.LOGIT_CAP)
    assert torch.equal(first.argsort(), SKY_FIRST_LOGITS.argsort())
    assert float((first - SKY_FIRST_LOGITS).abs().mean()) < 1  # they lie 40 below the best token
