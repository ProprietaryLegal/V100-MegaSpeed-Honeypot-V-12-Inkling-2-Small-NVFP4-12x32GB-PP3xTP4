# SPDX-License-Identifier: Apache-2.0
"""shape.py against the published files' own headers, and against the C header."""
import json
import re
from pathlib import Path

from models.inkling2 import shape as s
from models.inkling2.places import HF

HERE = Path(__file__).resolve().parent.parent


def header(file: Path) -> dict[str, tuple[int, ...]]:
    with file.open("rb") as f:
        return {k: tuple(v["shape"]) for k, v in json.loads(f.read(int.from_bytes(f.read(8), "little"))).items() if k != "__metadata__"}


def test_published_sizes():
    h = {name: shape for file in HF.glob("model-*.safetensors") for name, shape in header(file).items()}
    p = "model.llm.layers.{}.".format
    assert h["model.llm.embed.weight"] == (s.VOCAB, s.HIDDEN)
    for layer in range(s.LAYERS):
        assert h[p(layer) + "attn.wq_du.weight"] == (s.HEADS * s.HEAD, s.HIDDEN)
        assert h[p(layer) + "attn.wk_dv.weight"] == (s.KEY_HEADS * s.HEAD, s.HIDDEN)
        assert h[p(layer) + "attn.wr_du.weight"] == (s.HEADS * s.REL, s.HIDDEN)
        assert h[p(layer) + "mlp.gate.weight"] == (s.EXPERTS, s.HIDDEN)
        assert (p(layer) + "q_input_norm.weight" in h) == s.is_global(layer)
        w13, w2 = (h[p(layer) + f"mlp.experts.{w}_weight"] for w in ("w13", "w2"))
        assert w13 == (s.EXPERTS, 2 * s.INNER, s.HIDDEN // 2) and w2 == (s.EXPERTS, s.HIDDEN, s.INNER // 2)
        whole = sum(a * b * c for a, b, c in (w13, w2, *(h[p(layer) + f"mlp.experts.{w}_weight_scale"] for w in ("w13", "w2"))))
        assert s.CARDS * s.ExpertPack().bytes == whole


def test_state():
    assert [s.blocks_done(x) for x in (0, 1, 6, 7, 16, 32, 47, 48)] == [0, 1, 1, 2, 3, 6, 8, 8]
    assert (s.Wide(0).rows, s.Wide(5).rows) == (3788, 3804)
    assert s.Wide(5).groups == (slice(0, 3276), slice(3276, 3540), slice(3540, 3804))


def test_wide_results():
    w, end = s.Wide(5), 0
    for name, at in s.WIDE_AT.items():
        rows = getattr(w, name)
        assert at >= end and at * 2 % 16 == 0
        end = at + rows.stop - rows.start
    assert end <= s.WIDE_OUT and s.WIDE_OUT % 32 == 0 and s.HEAD_OUT == -(-s.HEAD_ROWS // 32) * 32


def test_c_header():
    text = (HERE / "include/inkling2_abi.h").read_text()
    c = {k: int(v) for k, v in re.findall(r"\b([A-Z]\w+) = (\d+)\b", text)}
    pairs = dict(Hidden=s.HIDDEN, Heads=s.HEADS, KeyHeads=s.KEY_HEADS, Head=s.HEAD, Rel=s.REL, Reach=s.REACH, Taps=s.TAPS, Experts=s.EXPERTS, Picks=s.PICKS, Inner=s.INNER,
                 Vocab=s.VOCAB, Tokens=s.TOKENS, Cards=s.CARDS, Rows=s.ROWS, Ring=s.RING, History=s.HISTORY, WideLocal=s.Wide(0).rows, WideGlobal=s.Wide(5).rows,
                 WideOut=s.WIDE_OUT, HeadOut=s.HEAD_OUT, **{"At" + "".join(x.capitalize() for x in k.split("_")): v for k, v in s.WIDE_AT.items()})
    assert {k: c[k] for k in pairs} == pairs
