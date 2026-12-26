# SPDX-License-Identifier: Apache-2.0
"""The attention of a round (decode/kernels/inkling2_attend) against the maker's code in FP32, on real rows and weights.

Its libraries: models/inkling2/build.py --tests inkling2_attend.

Two sources of truth, neither of them ours: `truth.py` runs the maker's attention modules on the very rows the kernel gets, for every token of a public text
(files of `cases.py`, made here when they are missing); and the reference's golden windows, the whole model in FP32, for every layer that is there. A row and head
may not be further from FP32 than the maker's own BF16 run is. Kernels spoiled on purpose must fail. A missing file is an error, not a pass.

Where a library keeps the global layers' keys and values in 8 bits, the truth is the maker's attention over his own keys and values so rounded, and the lines are the same. What those 8 bits
cost is a question of its own, without a kernel (test_what_eight_bits_cost).
"""
from __future__ import annotations

import ctypes
import functools

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import load_file

from decode.kernels.inkling2_attend import bench as t
from models.inkling2 import shape as s
from models.inkling2.build import built
from models.inkling2.places import CASES, GOLDEN
from models.inkling2.places import PACKS as PACK

LOCAL, GLOBAL = 0, 5
CARD = torch.device("cuda")
t.small_share()


@functools.cache
def library(eight: bool = False) -> t.Library:
    lib = t.Library(built("inkling2_attend", *(["KV8=1"] if eight else [])))
    assert lib.eight == eight
    return lib



def case(layer: int, card: int, eight: bool = False) -> t.Case:
    path = CASES / f"attend/L{layer:02d}r{card}.pt"
    if not path.exists() or eight and s.is_global(layer) and not t.beside(path).exists():
        from decode.kernels.inkling2_attend import cases

        if not path.exists():
            cases.make(layer, card, CARD)
        if s.is_global(layer):
            cases.make_eight(path, CARD)
    return t.Case.load(path, CARD, eight)


@pytest.mark.parametrize("card", range(s.CARDS))
@pytest.mark.parametrize("layer, eight", ((LOCAL, False), (GLOBAL, False), (LOCAL, True), (GLOBAL, True)))
def test_rounds_and_text(layer: int, eight: bool, card: int) -> None:
    """Single rounds at every edge, a whole text written in rounds with wrong drafts, the same bits every time, rounds late in a long conversation. A library with 8 bits has the local layers
    in FP16 as before."""
    wrong, worst = t.everything(library(eight), case(layer, card, eight), CARD)
    print(f"layer {layer} card {card}: {worst}")
    assert not wrong, "\n".join(wrong)


@pytest.mark.parametrize("card", range(s.CARDS))
def test_what_eight_bits_cost(card: int) -> None:
    """The maker's code with his keys and values in 8 bits is not further from his FP32 run than his BF16 run is: over all rows of the text, and over those late in a long conversation. A
    row that sees few keys has their whole rounding, so single rows may be over the line; their number is printed."""
    kept, plain = case(GLOBAL, card, True), case(GLOBAL, card)
    for what, got, true, noise in (("the text", kept.out, plain.out, plain.noise), ("late rounds", kept.late_out, plain.late_out, plain.late_noise)):
        size = torch.linalg.vector_norm(true.unflatten(-1, (s.HEADS_CARD, s.HEAD)), dim=-1)
        mine, his = (torch.linalg.vector_norm(e * size, dim=-1).flatten() for e in (t.by_head(got, true), noise))
        whole = float(torch.linalg.vector_norm(mine) / torch.linalg.vector_norm(his))
        print(f"card {card}, {what}: {whole:.2f} of the BF16 run's error, the middle row {float((mine / his).median()):.2f}, the worst {float((mine / his).max()):.2f}, "
              f"{int((mine > his).sum())} of {mine.numel()} rows over it, the last of them row {int((mine > his).nonzero().max()) if bool((mine > his).any()) else -1}")
        assert whole < 1


def golden_layers() -> list[int]:
    return [n for n in range(s.LAYERS) if (GOLDEN / f"opinion/L{n:02d}.all.safetensors").exists() and (PACK / f"L{n:02d}r3.dense").exists()]


GIVES = {"q": "q_raw", "gate": "gate_raw", "r": "r_raw", "sink": "sink", "k": "k_raw", "v": "v_raw"}  # the wide multiply's results: our name, REF's
OF_GLOBAL = {"k_dyn": "k_dyn", "v_dyn": "v_dyn"}


@functools.lru_cache(maxsize=1)  # the four cards' tests of a layer and text stand one behind the other
def files(text: str, layer: int) -> tuple[torch.Tensor, torch.Tensor, dict[int, tuple[dict[str, torch.Tensor], torch.Tensor]]]:
    """What the test needs of REF's files of one layer: K and V of all rows, and for each window its values and the maker's own BF16 output."""
    folder, names = GOLDEN / text, [*GIVES.values(), *(OF_GLOBAL.values() if s.is_global(layer) else ()), "before.k_raw", "before.v_raw", "att_gated"]
    with safe_open(folder / f"L{layer:02d}.all.safetensors", "pt") as f:
        k, v = f.get_tensor("k"), f.get_tensor("v")
    windows = {}
    for w in sorted(int(p.name[5:10]) for p in folder.glob(f"L{layer:02d}.w?????.safetensors")):
        with safe_open(folder / f"L{layer:02d}.w{w:05d}.safetensors", "pt") as f, safe_open(folder / f"L{layer:02d}.w{w:05d}.bf16.safetensors", "pt") as his:
            windows[w] = {n: f.get_tensor(n) for n in names}, his.get_slice("att_gated")[0]
    return k, v, windows


def golden(text: str, layer: int, card: int, eight: bool) -> tuple[t.Case, list[int]]:
    """REF's files of one layer as a case, and the first rows of its windows. Rows outside the windows are NaN: nothing may look at them. eight: the output is what the maker's attention makes
    of the windows' rows over REF's keys and values in 8 bits."""
    heads, sides = slice(card * s.HEADS_CARD, (card + 1) * s.HEADS_CARD), slice(card * s.KEY_HEADS_CARD, (card + 1) * s.KEY_HEADS_CARD)
    far, (all_k, all_v, windows) = s.is_global(layer), files(text, layer)
    k, v = (x[:, sides].transpose(0, 1).to(CARD) for x in (all_k, all_v))
    n = k.shape[1]
    wide = torch.full((n, s.WIDE_OUT), torch.nan, dtype=torch.float16)
    out, noise = torch.full((n, s.Q), torch.nan), torch.full((n, s.HEADS_CARD), torch.nan)
    for w, (true, bf16) in windows.items():
        rows = true["att_gated"].shape[0]
        for place, name in (GIVES | (OF_GLOBAL if far else {})).items():
            mine = true[name][:, heads if true[name].shape[1] == s.HEADS else sides].flatten(1)
            wide[w : w + rows, s.WIDE_AT[place] : s.WIDE_AT[place] + mine.shape[1]] = mine.half()
        for place in ("k", "v"):
            mine = true[f"before.{place}_raw"][:, sides].flatten(1)
            wide[w - 3 : w, s.WIDE_AT[place] : s.WIDE_AT[place] + mine.shape[1]] = mine.half()
        out[w : w + rows] = true["att_gated"][:, heads].flatten(1)
        noise[w : w + rows] = t.by_head(bf16[:, heads].flatten(1), out[w : w + rows])
    small = load_file(PACK / f"L{layer:02d}r{card}.dense")
    weights = {name: small[name].float().to(CARD) for name in ("q_scale", "r_scale", "rel_proj", "k_taps", "v_taps")}
    if eight:
        from decode.kernels.inkling2_attend import truth

        for w, (true, _) in windows.items():
            end = w + true["att_gated"].shape[0]
            made, nothing = truth.module(truth.Layer(layer, **weights), torch.float32, CARD), torch.empty(end, 0, device=CARD)
            made.k_proj, made.v_proj = truth.Given(k[:, :end].float()), truth.Given(v[:, :end].float())
            out[w:end] = truth.attention(truth.in_eight(made), wide[w:end].to(CARD).float(), nothing, nothing, w).float().cpu()
    empty = torch.empty(0, device=CARD)
    return t.Case(layer, card, far, **weights, wide=wide.to(CARD), k=k, v=v, out=out.to(CARD), noise=noise.to(CARD), late_at=[], late_out=empty, late_noise=empty), list(windows)


@pytest.mark.parametrize("text", ("chat", "code", "opinion"))
@pytest.mark.parametrize("layer, eight", [(n, e) for n in golden_layers() for e in (False, True) if s.is_global(n) or not e])
def test_golden_windows(layer: int, eight: bool, text: str) -> None:
    """The maker's whole model in FP32: its keys and values before a window, its products in the window, its gated output."""
    worst, wrong = t.Worst(), []
    for card in range(s.CARDS):
        one, windows = golden(text, layer, card, eight)
        assert windows
        b = t.Bench(library(eight), one, t.places_for(one), CARD)
        for w in windows:
            for pos, live in ((w, 8), (w + 3, 5), (w + 8, 8)):
                got = t.one_round(b, pos, live, one.out[pos : pos + live], one.noise[pos : pos + live], worst)
                wrong += [x for x in got if "new key or value is off" not in x]  # REF's come from unrounded products: compared as vectors, below
                at = torch.arange(pos, pos + live, device=CARD)
                for mine, true in zip(b.look(at), (one.k[:, at], one.v[:, at]), strict=True):
                    size = torch.linalg.vector_norm(true, dim=-1)
                    off, most = torch.linalg.vector_norm(mine.float() - true, dim=-1), 1e-3 * size + (torch.linalg.vector_norm(t.kv8.most(true), dim=-1) if eight else 0.0)
                    wrong += [] if bool((off < most).all()) else [f"card {card} pos {pos}: a key or value is {float((off / size).max()):.1e} from REF's, {float((off / most).max()):.2f} of the line"]
    print(f"layer {layer} {text}: {worst}")
    assert not wrong, "\n".join(wrong)


BREAKS = [  # number, what it spoils, layer, 8 bits: the far loop has scores, masks and sums of its own
    (1, "a local window one too long", LOCAL, False),
    (2, "the bias one distance off", LOCAL, False),
    (3, "the taps of two lags exchanged", LOCAL, False),
    (4, "no sink", LOCAL, False),
    (5, "the last part of the keys left out", GLOBAL, False),
    (6, "no tau", GLOBAL, False),
    (7, "no mask", LOCAL, False),
    (8, "a row sees the next row's key", LOCAL, False),
    (9, "the history not written", LOCAL, False),
    (10, "no gate", GLOBAL, False),
    (2, "the bias one distance off", GLOBAL, True),
    (5, "the last part of the keys left out", GLOBAL, True),
    (7, "no mask", GLOBAL, True),
    (8, "a row sees the next row's key", GLOBAL, True),
    (9, "the history not written", GLOBAL, True),
    (11, "the scale of the group beside", GLOBAL, True),
    (12, "the scales written to the place beside", GLOBAL, True),
    (13, "the last warps' part left out", GLOBAL, True),
    (14, "the older tiles keep their weight", GLOBAL, True),
]


@pytest.mark.parametrize("number, what, layer, eight", BREAKS, ids=[f"{n}-{'8 bits' if e else 'FP16'}" for n, _, _, e in BREAKS])
def test_spoiled_kernels_fail(number: int, what: str, layer: int, eight: bool) -> None:
    wrong, _ = t.everything(t.Library(built("inkling2_attend", *(["KV8=1"] if eight else []), f"BREAK={number}")), case(layer, 0, eight), CARD)
    print(f"{what}: {len(wrong)} faults, the first: {wrong[0] if wrong else 'none'}")
    assert wrong, f"the test does not see this: {what}"


def test_refuses_bad_arguments() -> None:
    b = t.Bench(library(), case(LOCAL, 0), t.RING, CARD)
    for name, value in (("wide", b.args.wide + 8), ("kv", None), ("room", b.args.room + 64), ("status", b.args.status + 2), ("limit", 0), ("places", 1024), ("places", 6000), ("kv_step", 8)):
        bad = t.Args(**{n: getattr(b.args, n) for n, _ in t.Args._fields_})
        setattr(bad, name, value)
        assert library().c.inkling2_attend(ctypes.byref(bad), b.stream.cuda_stream) == 1, name  # cudaErrorInvalidValue


def test_says_who_is_missing() -> None:
    """A block that waits in vain gives up at its limit, writes the key head and the split that was missing, and ends the round; with the room emptied the next
    launch is right again."""
    one = case(LOCAL, 0)
    b = t.Bench(library(), one, t.RING, CARD)
    b.begin(2000)
    b.args.limit = 200_000
    b.library = t.Library(built("inkling2_attend", "MISSING=3"))
    b.launch(2000, 8, one.wide[2000:2008])
    status = int(b.status) & 0xFFFFFFFF
    assert status in (0xA77E0003, 0xA77E0103), hex(status)
    assert int(b.round[3]) == 0
    b.library = library()
    b.room.fill_(t.EMPTY)
    b.status.zero_()
    assert not t.one_round(b, 2000, 8, one.out[2000:2008], one.noise[2000:2008], t.Worst())
