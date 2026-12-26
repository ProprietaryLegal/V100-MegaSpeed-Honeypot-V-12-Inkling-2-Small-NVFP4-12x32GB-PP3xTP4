# SPDX-License-Identifier: Apache-2.0
"""The drafter's five layers in one launch (drafting/kernels/inkling2_draft/layers.cu), four cards played by one, against the same arithmetic in FP32 with the same weights in 4 bits.

The blocks stand at real places of a public text: its rows, keys and values come from the reference (cases.py). The four launches of a block wait for each other, as on a board. What is judged: the
rows behind the last norm, the same on all four cards to the bit, also when the far layer sees less than the whole text; the keys and values of the rows that waited; a launch that only takes rows
in, also when those who read its words come long after them; and that a launch whose neighbours never come ends and says so. Whether 4 bits are enough is another question (README.md, "Four bits"): here both sides have them.

The weights in 4 bits and the truth are made once and kept in a file, named by the texts they hang on: under the checkers of memory the making alone would take ten minutes.
"""
from __future__ import annotations

import ctypes as c
import hashlib
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import pytest
import torch
from safetensors import safe_open
from torch import Tensor

from decode.kernels.inkling2_dense import dense
from drafting.kernels.inkling2_draft import cases, few, plain
from drafting.kernels.inkling2_draft import draft as d
from drafting.kernels.inkling2_draft.ending import lowered
from models.inkling2 import shape as s
from models.inkling2.build import ROOT, built
from models.inkling2.engine import clib, kv8, slots
from models.inkling2.places import CASES, PACKS

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a card")
CARD = torch.device("cuda:0")
CARDS, LAYERS, LONGEST = range(s.CARDS), few.LAYERS, 8192
HEADER = (ROOT / "drafting/kernels/inkling2_draft/inkling2_draft.h").read_text()
LIMIT = 6_000_000_000  # ticks: some seconds, the card is shared
LINE = 4e-3  # of a row's length: five layers of FP16 rows, whose last bits are tags
FORM = 1e-2  # the same of a key or value that is kept in 8 bits, whose rounding alone is about 5e-3
SPOILED = (22, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 51, 52, 53, 54, 55, 56, 57, 61)
SIGHTS = (LONGEST, 1500)  # places before a block that the far layer sees: the whole text, and an experiment's part of it (ending.py: SIGHT)
torch.set_grad_enabled(False)


@dataclass
class Weights:
    """Of one card."""

    laid: list[dict[str, dict[str, Tensor]]]  # a layer's products as the kernel reads them
    norms: list[dict[str, Tensor]]  # with the channels' sizes in them
    size: list[Tensor]  # of the channels before `context`
    rest: dict[str, Tensor]  # of the pack as it is


@dataclass
class Scene:
    case: cases.Case
    weights: list[Weights]
    table: list[Tensor]  # the embedding's four quarters: only the rows of the blocks' own tokens, in the blocks' order
    x: Tensor  # the truth: [SIGHTS][blocks][8][4608], behind the last norm
    entered: list[list[Tensor]]  # and [layer][block]: K and V [2][count][8 heads][128] of the rows that waited


def waiting(case: cases.Case, w: Weights, i: int, n: int) -> Tensor:
    """The rows that wait before block n, mix i: the store holds them times the norm's weights, and those carry the sizes of the channels."""
    b = case.blocks[n]
    rows = case.mixes[i, b.pos - b.count : b.pos].to(CARD).float()
    return (rows * w.size[i] if i < LAYERS else rows).half()


def made(case: cases.Case) -> tuple[list[Weights], list[Tensor], Tensor, list[list[Tensor]]]:
    """The weights, and what FP32 throughout makes of the blocks with the numbers that the 4 bits stand for."""
    files = [safe_open(PACKS / f"draft.r{r}", "pt") for r in CARDS]
    blocks, sight = case.blocks * len(SIGHTS), [n for n in SIGHTS for _ in case.blocks]
    get = lambda r, name: files[r].get_tensor(name).to(CARD)
    kept = ("norm", "mask_embed", *(f"D{i}.{k}" for i in range(LAYERS) for k in ("q_norm", "k_norm", "context_k_norm")))
    weights = [Weights([], [], [], {n: get(r, n) for n in kept}) for r in CARDS]
    table = [torch.cat([safe_open(PACKS / f"embed.r{r}", "pt").get_slice("table")[b.token : b.token + 1] for b in case.blocks]).to(CARD) for r in CARDS]
    state = weights[0].rest["mask_embed"].expand(len(blocks), s.ROWS, -1).clone()
    state[:, 0] = torch.cat([t.float() for t in table], 1).repeat(len(SIGHTS), 1)
    entered = []
    for i in range(LAYERS):
        four = []
        for r, w in enumerate(weights):
            products, norms = few.layer(lambda name: get(r, name), i)
            four.append(products), w.norms.append(norms), w.laid.append({n: few.laid(n, m) for n, m in products.items()}), w.size.append(norms["context_norm"] / get(r, f"D{i}.context_norm"))
        parts, new = torch.zeros_like(state), [torch.zeros(2, b.count, s.KEY_HEADS, s.HEAD, device=CARD) for b in blocks]
        for r, w in enumerate(weights):
            mine, rest = slice(2 * r, 2 * r + 2), {k: w.rest[f"D{i}.{k}"] for k in ("q_norm", "k_norm", "context_k_norm")}
            wide, context, out = (four[r][n].plain() for n in ("wide", "context", "out"))
            y = (plain.norm(state, w.norms[i]["attn_norm"]) @ wide.T).split((s.Q, 256, 256), 2)
            for n, b in enumerate(blocks):
                first, here = b.pos - b.count, torch.arange(b.pos, b.pos + s.ROWS, device=CARD)[None]
                q = plain.rotate(plain.norm(y[0][n].view(1, s.ROWS, s.HEADS_CARD, s.HEAD), rest["q_norm"]), here)[0].view(s.ROWS, 2, -1, s.HEAD)
                k = plain.rotate(plain.norm(y[1][n].view(1, s.ROWS, 2, s.HEAD), rest["k_norm"]), here)[0]
                came = waiting(case, w, i, n % len(case.blocks)).float() @ context.T
                came_k = plain.rotate(plain.norm(came[:, :256].reshape(1, b.count, 2, s.HEAD), rest["context_k_norm"]), torch.arange(first, b.pos, device=CARD)[None])[0]
                came_v = came[:, 256:].reshape(b.count, 2, s.HEAD)
                new[n][0][:, mine], new[n][1][:, mine] = came_k, came_v
                old = slice(max(0, b.pos - (sight[n] if i == plain.SEES_ALL else plain.WINDOW)), first)
                kept = (lambda x: kv8.decode(kv8.encode(x))) if i == plain.SEES_ALL else torch.Tensor.half  # as the memory holds them
                keys, values = (torch.cat([kept(case.keys[i][kind][old, mine].to(CARD)).float(), *more]) for kind, more in enumerate(((came_k, k), (came_v, y[2][n].view(s.ROWS, 2, s.HEAD)))))
                a = (torch.einsum("bhqd,thd->bhqt", q, keys) / s.HEAD**0.5).softmax(-1)
                parts[n] += torch.einsum("bhqt,thd->bhqd", a, values).reshape(s.ROWS, -1) @ out.T
        state = state + parts
        parts = torch.zeros_like(state)
        for r, w in enumerate(weights):
            gate, up = (plain.norm(state, w.norms[i]["mlp_norm"]) @ four[r]["gate_up"].plain().T).chunk(2, 2)
            parts += (torch.nn.functional.silu(gate) * up) @ four[r]["down"].plain().T
        state = state + parts
        entered.append(new[: len(case.blocks)])
    return weights, table, plain.norm(state, weights[0].rest["norm"]).view(len(SIGHTS), -1, s.ROWS, s.HIDDEN), entered


@pytest.fixture(scope="module")
def scene() -> Scene:
    case = cases.load("opinion")
    texts = "".join(Path(f).read_text() for f in (few.__file__, plain.__file__, __file__))
    file = CASES / f"draft/layers-{hashlib.sha256(texts.encode()).hexdigest()[:12]}.pt"
    if not file.exists():
        half = file.with_suffix(".part")
        torch.save(made(case), half)
        half.rename(file)
        torch.cuda.empty_cache()
    return Scene(case, *torch.load(file, map_location=CARD, weights_only=False))


def room(size: int) -> Tensor:
    raw = torch.zeros(size + 256, dtype=torch.uint8, device=CARD)
    at = -raw.data_ptr() % 256
    return raw[at : at + size]


class Card:
    """A card's memory."""

    def __init__(self, room_bytes: int) -> None:
        half = {"dtype": torch.float16, "device": CARD}
        text = torch.empty(2, s.KEY_HEADS_CARD, LONGEST // kv8.PLACES, kv8.SLAB, dtype=torch.uint8, device=CARD)
        self.kv = [text if i == plain.SEES_ALL else torch.empty(2, s.KEY_HEADS_CARD, s.RING, s.HEAD, **half) for i in range(LAYERS)]
        self.store = torch.empty(6, s.ROWS, s.HIDDEN, **half)
        self.x, self.rnn = torch.zeros(s.ROWS, s.HIDDEN, **half), torch.zeros(s.ROWS, s.HIDDEN, **half)
        self.room, self.orders, self.status, self.queue = room(room_bytes), room(256), torch.zeros(1, dtype=torch.int32, device=CARD), torch.cuda.Stream(CARD)


class Board:
    def __init__(self, scene: Scene, *defines: str, limit: int = LIMIT, sight: int = LONGEST) -> None:
        self.scene, self.limit, self.sight, self.so, self.structs = scene, limit, sight, c.CDLL(str(built("inkling2_draft", *defines))), clib.structs(HEADER)
        self.so.inkling2_draft_layers_room_bytes.restype = c.c_int64
        self.cards = [Card(self.so.inkling2_draft_layers_room_bytes()) for _ in CARDS]
        self.rate = 1.0 / plain.THETA ** (torch.arange(0, s.HEAD, 2, dtype=torch.float32, device=CARD) / s.HEAD)

    def _struct(self, name: str, **fields: object) -> c.Structure:
        return clib.filled(self.structs[name], fields)

    def _arguments(self, r: int) -> c.Structure:
        me, w = self.cards[r], self.scene.weights[r]

        def layer(i: int) -> c.Structure:
            product, kv, far = {n: self._struct("InkDraftProduct", **t) for n, t in w.laid[i].items()}, me.kv[i], i == plain.SEES_ALL
            return self._struct("InkDraftLayer", product=[product[n] for n in ("wide", "out", "gate_up", "down")], context=product["context"], mlp_norm=w.norms[i]["mlp_norm"],
                                next_norm=w.norms[i + 1]["attn_norm"] if i + 1 < LAYERS else w.rest["norm"], q_norm=w.rest[f"D{i}.q_norm"], k_norm=w.rest[f"D{i}.k_norm"],
                                context_norm=w.rest[f"D{i}.context_k_norm"], kv=kv, slot_bytes=0, places=slots.places(kv), sight=self.sight if far else s.REACH,
                                down=lowered(*(w.rest[f"D{i}.{n}"] for n in ("q_norm", "k_norm", "context_k_norm"))) if far else 0.0, pad=0)

        return self._struct("InkDraftLayers", draft=me.orders, embed=self.scene.table, mask=w.rest["mask_embed"], first_norm=w.norms[0]["attn_norm"], rate=self.rate, store=me.store, store_bytes=0,
                            layer=[layer(i) for i in range(LAYERS)], x=me.x, rnn=me.rnn, room=[q.room for q in self.cards], card=r, played=1, status=me.status, limit=self.limit)

    def prepare(self, n: int, block: bool = True) -> None:
        """Block n of the case: the memory before it, the rows that wait, the orders. What nobody may read is not a number."""
        case, b = self.scene.case, self.scene.case.blocks[n]
        round_ = lambda live, pos: self._struct("InkRound", step=1, slot=0, pos=pos, live=live, token=[n, *[0] * 7], chain=1, first=0, after=-1, hosted=0)
        orders = self._struct("InkDraft", enter=round_(s.ROWS, 0), block=round_(s.ROWS if block else 0, b.pos), count=b.count, last=b.count - 1, pad=0, **{"from": b.pos - b.count})
        for r, me in enumerate(self.cards):
            for i, kv in enumerate(me.kv):
                slots.spoil(kv)
                old = torch.arange(0 if i == plain.SEES_ALL else max(0, b.pos - s.REACH), b.pos - b.count)
                slots.write(kv, (old % slots.places(kv)).to(CARD), torch.stack([x[old, 2 * r : 2 * r + 2].transpose(0, 1) for x in case.keys[i]]).to(CARD))
            me.store.fill_(torch.nan)
            me.store[:, : b.count] = torch.stack([waiting(case, self.scene.weights[r], i, n) for i in range(LAYERS + 1)])
            me.orders[: c.sizeof(orders)] = torch.frombuffer(bytearray(bytes(orders)), dtype=torch.uint8).to(CARD)
        torch.cuda.synchronize(CARD)

    def launch(self, cards: Iterable[int] = CARDS) -> list[int]:
        for r in cards:
            code = self.so.inkling2_draft_layers(c.byref(self._arguments(r)), c.c_void_p(self.cards[r].queue.cuda_stream))
            assert code == 0, f"CUDA error {code}"
        for me in self.cards:
            me.queue.synchronize()
        return [int(me.status) & 0xFFFFFFFF for me in self.cards]


def off(got: Tensor, want: Tensor) -> float:
    e = (got.float() - want).norm(dim=-1) / want.norm(dim=-1).clamp(min=1e-6)
    return float(e.max()) if bool(e.isfinite().all()) else float("inf")


def through(board: Board, to_the_end: bool = True) -> tuple[list[str], dict[str, float]]:
    """Every block of the case, one behind the other in the same rooms. What was wrong, and the largest error of each kind."""
    scene, wrong = board.scene, []
    worst: dict[str, float] = {}

    def look(name: str, at: int, got: Tensor, want: Tensor, line: float = LINE) -> None:
        worst[name] = max(worst.get(name, 0.0), e := off(got, want))
        if not e <= line:
            wrong.append(f"{name} at place {at}: off by {e:.2e}")

    def look_at_memory(n: int, at: int, count: int) -> None:
        for i in range(LAYERS):
            places = (torch.arange(at - count, at) % slots.places(board.cards[0].kv[i])).to(CARD)
            ours = torch.cat([slots.read(me.kv[i], places) for me in board.cards], 1).transpose(1, 2)
            for kind in range(2):
                look(f"D{i} {'KV'[kind]} entered", at, ours[kind], scene.entered[i][n][kind], FORM if i == plain.SEES_ALL else LINE)

    for n, b in enumerate(scene.case.blocks):
        for block in (True, False) if n % 5 == 2 else (True,):  # False: the same rows without a block; the memory gets them, and the next block is right again
            if wrong and not to_the_end:
                return wrong, worst
            board.prepare(n, block)
            if any(gave_up := board.launch()):
                return [f"place {b.pos}{'' if block else ', rows alone'}: a card gave up, {[hex(g) for g in gave_up]}", *wrong], worst
            look_at_memory(n, b.pos, b.count)
            if not block:
                continue
            look("x", b.pos, board.cards[0].x, scene.x[SIGHTS.index(board.sight)][n])
            for r, me in enumerate(board.cards):
                if not torch.equal(me.x, board.cards[0].x):
                    wrong.append(f"place {b.pos}: card {r} has other rows than card 0")
                if not torch.equal(me.rnn[0], me.store[5, b.count - 1]):
                    wrong.append(f"place {b.pos}: card {r}: not the row before the block")
    return wrong, worst


@pytest.mark.parametrize("sight", SIGHTS)
def test_the_layers(scene: Scene, sight: int) -> None:
    wrong, worst = through(Board(scene, sight=sight))
    print({k: f"{v:.1e}" for k, v in worst.items()})
    assert not wrong, f"{len(wrong)}: " + "\n".join(wrong[:10])


def test_rows_alone_when_the_readers_come_late(scene: Scene) -> None:
    """Blocks 0 and 1 look for each layer's words 100,000 ticks late: by then all five layers' are written, and nobody has waited for them."""
    wrong, _ = through(Board(scene, "SLOW=1"))
    assert not wrong, f"{len(wrong)}: " + "\n".join(wrong[:10])


def test_rows_alone_in_one_place_for_all_layers(scene: Scene) -> None:
    """Force the old slot reuse that produced the key wait error 0xd7e010c5."""
    wrong, _ = through(Board(scene, "SLOW=1", "BREAK=62", limit=1_000_000_000), to_the_end=False)
    print(wrong[0] if wrong else "NOT SEEN")
    assert wrong


def test_the_guesses(scene: Scene) -> None:
    """Layers, head and steps together, against what the reference guesses with the maker's own weights: 4 bits change some guesses (README.md), a fault nearly all."""
    board, rows = Board(scene), []
    for n in range(len(scene.case.blocks)):
        board.prepare(n)
        assert not any(board.launch())
        rows.append((board.cards[0].x.clone(), board.cards[0].rnn[0].clone()))
    steps = d.StepsBoard(d.Library(built("inkling2_draft")), dense, dense.Library(built("inkling2_dense")), PACKS, CARD, bits=12)
    answers, _ = steps.run(scene.case.blocks, *(torch.stack(x) for x in zip(*rows)))
    same = [sum(a == b for a, b in zip(answer.token[:7], want.tolist())) for answer, want in zip(answers, scene.case.want["pick"])]
    print(f"{sum(same)} of {7 * len(same)} guesses are the reference's: {same}")
    assert sum(same) >= 0.6 * 7 * len(same)


def test_a_neighbour_that_never_comes(scene: Scene) -> None:
    board = Board(scene, limit=300_000_000)
    board.prepare(4)
    assert [word >> 20 for word in board.launch(range(3))] == [0xD7E] * 3 + [0]


@pytest.mark.parametrize("n", SPOILED)
def test_spoiled(scene: Scene, n: int) -> None:
    wrong, _ = through(Board(scene, f"BREAK={n}", limit=1_000_000_000), to_the_end=False)
    print(wrong[0] if wrong else "NOT SEEN")
    assert wrong
