# SPDX-License-Identifier: Apache-2.0
"""The engine in plain torch, two real layers in two stages on one card that plays eight, against the maker's FP32 (golden files), and engines spoiled on purpose.
"""
import gc
import math
import subprocess
import weakref
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from safetensors import safe_open

from models.inkling2 import shape as s
from models.inkling2.engine import against, arith, packs, reading, stage, steps, ways, writing
from models.inkling2.engine.build import Wanted
from models.inkling2.engine.engine import Best, Conversation, Engine, chunks_for
from models.inkling2.engine.record import Recorded
from models.inkling2.places import GOLDEN
from models.inkling2.places import PACKS as PACK

REPO = Path(__file__).parents[3]
real = pytest.mark.skipif(not torch.cuda.is_available(), reason="NOT CHECKED: needs a card")
torch.set_grad_enabled(False)


# Without a card


def test_the_structs_lie_as_the_compiler_lays_them(tmp_path):
    """The offsets come from the compiler, ours from the views the engine works with."""
    table = writing.Table(torch.zeros(writing.Table.WORDS, dtype=torch.int32))
    ours = {f"RouteTable {name}": getattr(table, name).data_ptr() - table.words.data_ptr() for name in ("groups", "expert", "first", "route", "weight", "pick")}
    head = writing.head_of(3, 1000, [7, 8, 9])
    ours |= {"Round token": 4 * head.tolist().index(7), "Round slot": 4 * head.tolist().index(3), "Round pos": 4 * head.tolist().index(1000), "Round after": 4 * head.tolist().index(-1)}
    lines = [f'printf("{struct} {field} %zu\\n", offsetof(ink::{struct}, {field}));' for struct, field in (x.split() for x in ours)]
    lines += [f'printf("{struct} size %zu\\n", sizeof(ink::{struct}));' for struct in ("RouteTable", "Round")]
    (tmp_path / "a.cpp").write_text('#include <cstddef>\n#include <cstdio>\n#include "inkling2_abi.h"\nint main() {\n' + "\n".join(lines) + "\n}\n")
    subprocess.run(["g++", "-std=c++17", "-I", REPO / "models/inkling2/include", tmp_path / "a.cpp", "-o", tmp_path / "a"], check=True)
    said = {x.rsplit(" ", 1)[0]: int(x.rsplit(" ", 1)[1]) for x in subprocess.run([tmp_path / "a"], capture_output=True, text=True, check=True).stdout.splitlines()}
    assert said == ours | {"RouteTable size": 4 * writing.Table.WORDS, "Round size": 4 * writing.HEAD_WORDS}


@pytest.mark.parametrize("count, plan", [(1, [64]), (64, [64]), (65, [64, 64]), (4096, [4096]), (5000, [4096, 512, 256, 64, 64, 64]), (9300, [4096, 4096, 1024, 64, 64])])
def test_a_text_is_cut_into_chunks(count, plan):
    """By hand: the largest that is filled, again and again; what is left goes into the smallest, padded."""
    assert chunks_for(count, s.CHUNKS) == plan


@pytest.mark.parametrize("said, stood, following", [([5, 6, 7], 3, 7), ([5, 9, 7], 2, 9), ([4, 6, 7], 1, 4)])
def test_a_draft_stands_until_the_first_wrong_one(said, stood, following):
    """The round 3 (certain), 5, 6 (drafts); `said`: what the model picks after each of them."""
    chat = Conversation(0, [1, 2])
    assert Engine.keep(None, chat, [3, 5, 6], [Best((t,), (1.0,)) for t in said]) == following
    assert chat.tokens == [1, 2, *[3, 5, 6][:stood]]


def test_the_files_memory_is_free_when_kernels_have_their_own_copies(monkeypatch):
    """Held.lean, the last layer's real files and the head's: what is small is still what the files say, the large matrices are gone, and nobody keeps a file's one piece of memory.
    Held.plain_again: every tensor is what the files say."""
    rooms, plain, large, last = [], packs.tensors, {"wide", "out", "head"}, s.LAYERS - 1

    def watched(path, _take):
        def take(size):
            rooms.append(weakref.ref(whole := np.empty(size + 256, np.uint8)))
            return torch.from_numpy(whole[(at := -whole.ctypes.data % 256) : at + size])

        return plain(path, take)

    def each(held, but=frozenset(large)):
        for r in range(s.CARDS):
            for file, one in ((s.pack_name(last, r, "dense"), held.dense(last, r)), (f"head.r{r}", held.end(r))):
                with safe_open(PACK / file, "pt") as f:
                    assert vars(one).keys() == set(f.keys())
                    yield from ((name, t, f.get_tensor(name)) for name, t in vars(one).items() if name not in but)

    def fill(held):
        for _, t, wanted in each(held):
            t.copy_(wanted)

    monkeypatch.setattr(packs, "tensors", watched)
    held = packs.Held(PACK, range(last, last + 1), (torch.device("cpu"),) * s.CARDS, first=False, last=True)
    fill(held)
    assert len(rooms) == 2 * s.CARDS and all(room() is not None for room in rooms)
    held.lean()
    gc.collect()
    assert not [room for room in rooms if room() is not None]
    assert sum(torch.equal(t, wanted) for _, t, wanted in each(held)) == (15 + 2) * s.CARDS
    assert not any(getattr(one, name).numel() for r in range(s.CARDS) for one in (held.dense(last, r), held.end(r)) for name in large & vars(one).keys())
    held.plain_again(PACK)
    assert sum(torch.equal(t, wanted) for _, t, wanted in each(held, but=())) == (17 + 3) * s.CARDS


def test_all_four_cards_begin_a_long_launch_before_one_of_them_sends():
    """Otherwise the second card's work would stand behind the first one's copy, and a board would take as long as four cards one after another."""
    said, halves = [], steps.Halves(lambda c: said.append(f"work {c}") or 10 * c, lambda c, made: said.append(f"send {c} {made}"))
    steps.Step("experts", 0, [1, 2, 3, 4], halves).on_all()
    assert said == ["work 1", "work 2", "work 3", "work 4", "send 1 10", "send 2 20", "send 3 30", "send 4 40"]


@pytest.mark.parametrize("kernels, looks, waited", [
    ({"wide", "out", "experts"}, False, {"out", "experts"}),  # plain torch adds up next
    ({"wide", "out", "experts", "settle"}, False, set()),  # the kernel that adds up looks itself whether all of it is there
    ({"wide", "out", "experts", "settle"}, True, {"wide", "out", "experts", "settle"}),  # a probe does not
    (set(), True, {"wide", "out", "experts", "settle"}),
])
def test_who_looks_into_a_cards_memory_waits_for_the_other_three(monkeypatch, kernels, looks, waited):
    """Our kernels write into the other cards' memory in their own card's queue, and nobody else's queue knows of it."""
    said, board = [], object.__new__(stage.Stage)
    board.index, board.seconds, board.faults, board.cards = 0, 5.0, stage.Faults(), [SimpleNamespace(device=r) for r in "abcd"]
    monkeypatch.setattr(stage, "WATCH", SimpleNamespace(step=lambda *_: None))
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device: said.append(f"wait {device}"))
    names = ("wide", "out", "experts", "settle")
    work = [steps.Step(name, 0, list("abcd"), lambda r, name=name: said.append(f"{name} {r}")) for name in names]
    board._run("a round", iter(work), (lambda step: said.append(f"look {step.name}")) if looks else stage.nothing, stage.unheard(kernels, "settle"))
    assert said == [one for name in names for one in [*(f"{name} {r}" for r in "abcd"), *(f"wait {r}" for r in "abcd" if name in waited), *([f"look {name}"] if looks else [])]]


# With a card


@pytest.fixture(scope="module")
def engine():
    yield Wanted(PACK, s.Cut((0, 1), 2, ((0,) * 4,) * 2), held=False).engine(2, s.CHUNKS[0], 1024)
    torch.cuda.empty_cache()


@real
@pytest.mark.parametrize("text, window, how, sizes", [("chat", -1, "write", None), ("chat", -1, "read", [64]), ("chat", -1, "read", [256]), ("code", 0, "read", [1024, 64])])
def test_inside_the_makers_own_error(engine, text, window, how, sizes):
    """Every quantity of both layers is nearer to his FP32 than his own BF16 run is. `code`: rows 1016 to 1031, over the edge of a chunk and of the window."""
    assert against.against(engine, GOLDEN, text, how, window, sizes) == 0


@real
def test_a_graph_keeps_what_only_its_work_knows():
    """It writes there at every start. If that memory had gone back it would be somebody else's by now: a number of the stored starting state of another build became 0 this way."""
    card = torch.device("cuda", 0)

    def recorded() -> Recorded:
        mine = torch.zeros(1, device=card)

        def work() -> None:
            mine.zero_()

        return Recorded(torch.cuda.Stream(card), work)

    graph = recorded()
    others = [torch.ones(1, device=card) for _ in range(64)]
    graph.start()
    torch.cuda.synchronize(card)
    assert all(x.item() == 1 for x in others)


@real
def test_the_same_tokens_by_every_way(engine):
    tokens = against.json.loads((GOLDEN / "texts/opinion.json").read_text())["tokens"][:80]
    assert ways.report(engine, tokens) == 0


def swapped(module, name, by):
    return lambda patch: patch.setattr(module, name, by(getattr(module, name)))


SPOILED = {
    "the taps the other way round": ("read", swapped(arith, "convolve", lambda f: lambda rows, taps, divisor: f(rows, taps.flip(0), divisor))),
    "no sink": ("read", swapped(arith, "attend", lambda f: lambda q, k, v, bias, seen, sink: f(q, k, v, bias, seen, sink - math.inf))),
    "the next head's position bias": ("read", swapped(arith, "position_bias", lambda f: lambda r, proj, distance: f(r.roll(1, dims=1), proj, distance))),
    "gate and up exchanged": ("read", swapped(arith, "activation", lambda f: lambda gate, up: f(up, gate))),
    "one expert too few": ("read", swapped(arith, "route", lambda f: lambda x, router, bias: (lambda pick, w: (pick, w * (torch.arange(s.PICKS, device=w.device) < s.PICKS - 1)))(*f(x, router, bias)))),
    "a part of a neighbour lost": ("read", swapped(reading, "summed", lambda f: lambda parts, device: f(parts[:3], device))),
    "a block not divided by its size": ("write", swapped(arith, "normed", lambda f: lambda x: x)),
    "the history a row late": ("write", swapped(writing, "with_history", lambda f: lambda history, new, b: f(history.roll(1, 0), new, b))),
    "a part of a neighbour late": ("write", swapped(writing, "take_sum", lambda f: lambda c, epoch, taps: f(c, 1 - epoch if c.layer else epoch, taps))),
}


@real
@pytest.mark.parametrize("name", SPOILED)
def test_a_spoiled_engine_is_found(engine, monkeypatch, name):
    how, spoil = SPOILED[name]
    spoil(monkeypatch)
    try:
        assert against.against(engine, GOLDEN, "chat", how) > 0
    finally:
        for stage in engine.stages:  # what a spoiled round leaves in the mailboxes is not the next test's matter
            for b in stage.rounds:
                for t in (b.mail, b.part):
                    t.view(torch.int16).fill_(writing.EMPTY)


@real
def test_padding_that_is_kept_is_found(engine, monkeypatch):
    """A chunk's padded rows written into the slot: seen only when the conversation goes on behind them."""
    right = reading.keep_last

    def spoiled(line, new, b):
        head, was = b.head, b.head.clone()
        head[3] = b.rows
        right(line, new, b)
        head.copy_(was)

    monkeypatch.setattr(reading, "keep_last", spoiled)
    tokens = against.json.loads((GOLDEN / "texts/opinion.json").read_text())["tokens"][:80]
    onward, fresh = ways.goes_on(engine, tokens, 40, 24)
    assert ways.apart(fresh, onward).worst > 0.2  # the right engine: 0.05 (MEASURED 2026-12-25, six layers)
