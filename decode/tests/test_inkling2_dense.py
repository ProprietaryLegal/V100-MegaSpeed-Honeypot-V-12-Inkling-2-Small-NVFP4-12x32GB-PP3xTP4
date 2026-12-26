# SPDX-License-Identifier: Apache-2.0
"""The dense multiplies of Inkling 2 Small on one card: real weights from the published files, expected values from FP64, thirteen builds spoiled on purpose.
Its libraries: models/inkling2/build.py --tests inkling2_dense inkling2_dense_probe."""
from __future__ import annotations

import ctypes
import json
import math
import os
import struct
import sys
from pathlib import Path

import pytest
import torch

TREE = Path(__file__).resolve().parents[2]
KERNEL = TREE / "decode/kernels/inkling2_dense"
sys.path[:0] = [str(KERNEL), str(TREE)]
from check import Case, chosen, every_weight, for_reading, format_error, mail, rows_of_the_case, short_rounds, together  # noqa: E402
from dense import Library, Matrix  # noqa: E402

from models.inkling2 import shape as s  # noqa: E402
from models.inkling2.build import built  # noqa: E402
from models.inkling2.places import GOLDEN, HF, whole  # noqa: E402
from models.inkling2.places import PACKS as PACK  # noqa: E402

DEVICE = torch.device("cuda")
torch.cuda.set_per_process_memory_fraction(2.4 * 2**30 / torch.cuda.get_device_properties(0).total_memory)  # with the process itself under 3 GB: others use the card too
TYPES = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32}
SPOILED = {1: "all zeros", 2: "last row is the one before", 3: "last unit of every warp left out", 4: "one row's power of two forgotten", 5: "every group takes the first input",
           6: "one neighbour gets the packets in another order", 7: "one neighbour gets nothing", 8: "the packed pair the wrong way round", 9: "columns turned by eight",
           10: "the last block multiplied with the first one's weights", 11: "rows that are not live are written and sent", 12: "one factor for all of a warp's inputs",
           13: "half of the inputs left out"}
BITS = [12, 11, 9, 8]


def read(path: Path, *names: str) -> dict[str, torch.Tensor]:
    """Tensors of a safetensors file, by the format's own description: the header's length in 8 bytes, the header in JSON, the data. Not through anybody's loader."""
    out = {}
    with path.open("rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
        for name in names:
            a, b = header[name]["data_offsets"]
            f.seek(8 + n + a)
            out[name] = torch.frombuffer(bytearray(f.read(b - a)), dtype=TYPES[header[name]["dtype"]]).view(header[name]["shape"])
    return out


def published(name: str) -> torch.Tensor:
    """A BF16 tensor of the published model, from a file that has arrived whole."""
    index = json.loads((HF / "model.safetensors.index.json").read_text())["weight_map"]
    path = HF / index.get(name, "mtp.safetensors")
    assert whole(path), f"{path.name} has not arrived"
    w = read(path, name)[name]
    assert w.dtype == torch.bfloat16, name
    return w


def like_rows(seed: int, k: int, size: torch.Tensor | None = None) -> torch.Tensor:
    """Eight rows of the size a normed row has: spread 1, times the norm's own weights where there are some."""
    x = torch.randn(8, k, generator=torch.Generator().manual_seed(seed))
    return (x if size is None else x * size).half().to(DEVICE)


def embedded_rows() -> torch.Tensor:
    """The real input of layer 0 for eight tokens: DESIGN.md section 2, norm(norm(embed), attn_norm)."""
    def norm(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6) * w
    table = published("model.llm.embed.weight")[[1000, 2024, 13, 198, 5001, 77, 100000, 200006]].float()
    return norm(norm(table, published("model.llm.embed_norm.weight").float()), published("model.llm.layers.0.attn_norm.weight").float()).half().to(DEVICE)


def wide(layer: int, r: int) -> Case:
    a = f"model.llm.layers.{layer}.attn."
    q, gate, rel, sink = (published(a + n + ".weight") for n in ("wq_du", "gate_attn", "wr_du", "attn_sink_proj"))
    k, v = published(a + "wk_dv.weight"), published(a + "wv_dv.weight")
    parts = [q[1536 * r:1536 * (r + 1)], gate[1536 * r:1536 * (r + 1)], rel[192 * r:192 * (r + 1)], sink[12 * r:12 * (r + 1)], k[256 * r:256 * (r + 1)]]
    if layer % 6 == 5:
        parts += [published(a + "k_sconv.weight_proj")[8 * r:8 * (r + 1)], v[256 * r:256 * (r + 1)], published(a + "v_sconv.weight_proj")[8 * r:8 * (r + 1)]]
        rows, xs = (3276, 264, 264), tuple(like_rows(layer * 10 + i, 4608) for i in range(3))
    else:
        parts += [v[256 * r:256 * (r + 1)]]
        rows, xs = (3276, 256, 256), (embedded_rows() if layer == 0 else like_rows(layer, 4608, published(f"model.llm.layers.{layer}.attn_norm.weight").float()),)
    return Case(f"wide of layer {layer}, card {r}", torch.cat(parts).to(DEVICE), rows, xs)


def out(layer: int, r: int) -> Case:
    w = published(f"model.llm.layers.{layer}.attn.wo_ud.weight")[:, 1536 * r:1536 * (r + 1)].contiguous().to(DEVICE)
    return Case(f"out of layer {layer}, card {r}", w, (4608, 0, 0), (like_rows(layer + 100, 1536),))


def head_end() -> Case:
    """The last 4,112 rows of the head: a tile that is half padding."""
    return Case("end of the head", published("model.llm.unembed.weight")[-4112:].contiguous().to(DEVICE), (4112, 0, 0), (like_rows(7, 4608),))


def draft(r: int) -> Case:
    p = "layers.0.mlp."
    w = torch.cat([published(p + n + "_proj.weight")[4608 * r:4608 * (r + 1)] for n in ("gate", "up")]).to(DEVICE)
    return Case(f"the drafter's gate and up, card {r}", w, (9216, 0, 0), (like_rows(8, 4608),))


@pytest.fixture(scope="module")
def lib() -> Library:
    return Library(built("inkling2_dense"))


@pytest.mark.parametrize("bits", BITS)
@pytest.mark.parametrize("case", [lambda: wide(0, 0), lambda: wide(47, 3), lambda: out(0, 1), head_end, lambda: draft(2)], ids=["wide0", "wide47", "out0", "head", "draft"])
def test_right(lib: Library, case, bits: int) -> None:
    c = case()
    assert every_weight(lib, c, bits) == []
    assert rows_of_the_case(lib, c, bits) == []
    weight, result = format_error(c, bits)
    print(f"{c.name}, {bits} bits: a weight is off by at most 2^{math.log2(weight) if weight else -999:.1f} of its row's top, the results by {result:.2e} (rms)")
    # 9 and 8 bits: half a step of the largest factor, which is at most a 32nd above largest / 255.499 or / 127.499 (largest: under 2 tops), and the product's own rounding
    assert weight <= {12: 2.0**-22, 11: 2.0**-14, 9: 33 / 32 / 255.499 + 2.0**-10, 8: 33 / 32 / 127.499 + 2.0**-10}[bits]


@pytest.mark.parametrize("bits", [9, 8])
@pytest.mark.parametrize("case", [lambda: wide(47, 3), lambda: out(0, 1), head_end], ids=["wide47", "out0", "head"])
def test_numbers_chosen_before(lib: Library, case, bits: int) -> None:
    """The numbers of the format's own rule, chosen here, give the bytes that `prepare` makes; any others come out of the multiply as code times factor times power."""
    c = case()
    code, which, power = (torch.cat(some) for some in zip(*(chosen(w.double(), bits) for w in c.w.split(1024))))
    code, which, power = code.short(), which.byte(), power.float()
    assert torch.equal(Matrix.taken(lib, code, which, power, c.rows, bits).data, Matrix.of(lib, c.w, c.rows, bits).data)
    chance, most = torch.Generator(DEVICE).manual_seed(bits), 2 ** (bits - 1) - 1
    code = torch.randint(-most, most + 1, code.shape, generator=chance, device=DEVICE, dtype=torch.int16)
    which = torch.randint(0, 256, which.shape, generator=chance, device=DEVICE, dtype=torch.uint8)
    power = torch.exp2(torch.randint(-12, 3, power.shape, generator=chance, device=DEVICE).float())
    m, wrong = Matrix.taken(lib, code, which, power, c.rows, bits), 0
    for at in range(0, code.shape[1], 8):
        x, here = torch.zeros(8, code.shape[1], dtype=torch.float16, device=DEVICE), torch.arange(8, device=DEVICE)
        x[here, at + here] = 1.0
        y = torch.full((8, m.width), float("nan"), dtype=torch.float32, device=DEVICE)
        m.multiply(m.args((x,), y))
        want = together(code[:, at // 32 * 32 : at // 32 * 32 + 32], which[:, at // 32 : at // 32 + 1].long(), power)[:, at % 32 : at % 32 + 8]
        for g, n in enumerate(c.rows):
            wrong += int((y[:, m.columns[g] : m.columns[g] + n].double() != want[c.starts[g] : c.starts[g] + n].T).sum()) if n else 0
    assert wrong == 0


def share(v: torch.Tensor, r: int) -> torch.Tensor:
    """Card r's part of one of REF's quantities [rows][heads][n]."""
    n = v.shape[1] // s.CARDS
    return v[:, n * r:n * (r + 1)].flatten(1)


class Away:
    """Relative rms distance from the maker's FP32 values, added up over windows, cards and layers."""

    def __init__(self) -> None:
        self.off, self.size = 0.0, 0.0

    def add(self, got: torch.Tensor, true: torch.Tensor) -> None:
        got, true = got.to(DEVICE).double(), true.to(DEVICE).double()
        self.off += float((got - true).square().sum())
        self.size += float(true.square().sum())

    @property
    def far(self) -> float:
        return math.sqrt(self.off / self.size)


GIVES = {"q": "q_raw", "gate": "gate_raw", "r": "r_raw", "sink": "sink", "k": "k_raw", "k_dyn": "k_dyn", "v": "v_raw", "v_dyn": "v_dyn"}  # our name: REF's


def layer_on_real_rows(lib: Library, layer: int, bits: int) -> dict[str, tuple[Away, Away]]:
    """Wide and out of one layer on four cards: PACK's matrices, REF's rows, results where the engine wants them. For each quantity how far we are, and how far the
    maker's own BF16 run of this one layer is."""
    groups = s.Wide(layer).groups
    names = [n for n in GIVES if n not in ("k_dyn", "v_dyn") or s.is_global(layer)]
    inputs = ("x_q", "x_k", "x_v") if s.is_global(layer) else ("x_q",)
    far = {n: (Away(), Away()) for n in [*names, "out"]}
    packs = [read(PACK / s.pack_name(layer, r, "dense"), "wide", "out") for r in range(s.CARDS)]
    wide = [Matrix.of(lib, p["wide"].to(DEVICE), tuple(g.stop - g.start for g in groups), bits) for p in packs]
    out = [Matrix.of(lib, p["out"].to(DEVICE), (s.HIDDEN, 0, 0), bits) for p in packs]
    for path in sorted(GOLDEN.glob(f"*/L{layer:02d}.w?????.safetensors")):
        true = read(path, *inputs, *(GIVES[n] for n in names), "att_gated", "att_part", "att_out")
        own = read(path.with_name(path.name.replace(".safetensors", ".bf16.safetensors")), *(GIVES[n] for n in names), "att_out")
        for at in range(0, 16, s.ROWS):
            now, sums = slice(at, at + s.ROWS), torch.zeros(s.ROWS, s.HIDDEN, device=DEVICE)
            for r in range(s.CARDS):
                y = torch.full((s.ROWS, s.WIDE_OUT), float("nan"), dtype=torch.float16, device=DEVICE)
                x = tuple(true[n][now].half().to(DEVICE).contiguous() for n in inputs)
                wide[r].multiply(wide[r].args(x, y, columns=(s.WIDE_AT["q"], s.WIDE_AT["k"], s.WIDE_AT["v"])))
                for n in names:
                    want = share(true[GIVES[n]][now], r)
                    far[n][0].add(y[:, s.WIDE_AT[n]:s.WIDE_AT[n] + want.shape[1]], want)
                    far[n][1].add(share(own[GIVES[n]][0][now], r), want)
                part = torch.full((s.ROWS, s.HIDDEN), float("nan"), dtype=torch.float16, device=DEVICE)
                out[r].multiply(out[r].args((share(true["att_gated"][now], r).half().to(DEVICE).contiguous(),), part))
                sums += part.float()  # in the order of the cards, as the settle kernel adds them
            far["out"][0].add(sums, true["att_out"][now])
            far["out"][1].add(own["att_out"][0][now], true["att_out"][now])
    return far


@pytest.mark.parametrize("bits", BITS)
def test_the_makers_rows(lib: Library, bits: int) -> None:
    """The line of DESIGN.md section 6: not further from the maker's FP32 run than his own BF16 run. For 8 bits this only reports; there a run of the whole model decides.
    LAYERS=all in the environment: every layer, an hour on a busy machine."""
    layers = list(range(s.LAYERS)) if os.environ.get("LAYERS") == "all" else [0, 5, 24, 47]
    late = []
    for layer in layers:
        far = layer_on_real_rows(lib, layer, bits)
        print(f"layer {layer:2d}, {bits} bits, 1e-4 away (maker's BF16 run): " + ", ".join(f"{n} {a.far * 1e4:.2f} ({b.far * 1e4:.1f})" for n, (a, b) in far.items()))
        late += [f"layer {layer} {n}: {a.far:.2e} against {b.far:.2e}" for n, (a, b) in far.items() if not a.far <= b.far]
    assert bits == 8 or not late, late


@pytest.mark.parametrize("bits", BITS)
def test_mail(lib: Library, bits: int) -> None:
    assert mail(lib, out(9, 2), bits) == []


@pytest.mark.parametrize("bits", [16, *BITS])
def test_for_reading(lib: Library, bits: int) -> None:
    for case in (wide(47, 3), out(0, 1), head_end()):
        assert for_reading(lib, case, bits) == []


@pytest.mark.parametrize("bits", BITS)
def test_short_rounds(lib: Library, bits: int) -> None:
    assert short_rounds(lib, out(9, 2), bits, send=True) == []
    assert short_rounds(lib, wide(47, 3), bits, send=False) == []


@pytest.mark.parametrize("broken", SPOILED, ids=list(SPOILED.values()))
@pytest.mark.parametrize("bits", BITS)
def test_sees_a_spoiled_kernel(broken: int, bits: int) -> None:
    if broken == 12 and bits > 9:
        pytest.skip("only 9 and 8 bits have factors")
    spoiled = Library(built("inkling2_dense", f"BREAK={broken}"))
    if broken == 11:
        said = short_rounds(spoiled, out(9, 2), bits, send=True)
    elif broken in (6, 7):
        said = mail(spoiled, out(9, 2), bits)
    else:
        c = wide(47, 3)
        said = every_weight(spoiled, c, bits) if broken != 5 else []  # 5 has a sign of its own: the rows
        said += rows_of_the_case(spoiled, c, bits)
    print(broken, SPOILED[broken], "->", said[:2])
    assert said, f"the test does not see: {SPOILED[broken]}"


def test_every_bit_pattern() -> None:
    so, stream = ctypes.CDLL(str(built("inkling2_dense_probe"))), ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
    got = torch.zeros(21, 65536, dtype=torch.int32, device=DEVICE)
    assert so.run(ctypes.c_void_p(got.data_ptr()), stream) == 0
    every = torch.arange(65536, device=DEVICE, dtype=torch.int32)
    assert torch.equal(got[0], torch.where(every == 0x7F7F, 0x7E00, every))
    for place in range(4):
        assert torch.equal(got[1 + place], every & 0xBFF8), f"12 bits, place {place}"
    for place in range(16):
        assert torch.equal(got[5 + place], every & 0x9FF8), f"11 bits, place {place}"
    factor = torch.tensor([(1 + m / 32) * 2.0 ** (b - 7) for b in range(8) for m in range(32)], dtype=torch.float32, device=DEVICE)
    for bits, call in ((9, so.nine), (8, so.eight)):
        got = torch.zeros(256, 2**bits, dtype=torch.int32, device=DEVICE)
        assert call(ctypes.c_void_p(got.data_ptr()), stream) == 0
        want = (factor[:, None] * (torch.arange(2**bits, device=DEVICE) - 2 ** (bits - 1)).float()).half()  # 14 bits at most: exact in FP32, rounded once
        assert torch.equal(got, want.view(torch.int16).int() & 0xFFFF), f"{bits} bits"
