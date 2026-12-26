# SPDX-License-Identifier: Apache-2.0
"""The engine's adapters against the kernels' own headers, all launches of a stage of three layers for a round and for a chunk. No card is needed.

`Witness` stands where the libraries stand. It reads every struct out of the header in the kernel's folder, as the engine does at its start, so a field that has come or gone
is found here and not in the first minute on the cards; and it looks at every address it is given: it lies in memory that the test has made and on 16 bytes.
"""
import argparse
import contextlib
import ctypes
from collections import Counter
from dataclasses import replace
from math import prod
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from drafting.kernels.inkling2_draft import ending
from models.inkling2 import shape as s
from models.inkling2.chunk import edges, plan, whole
from models.inkling2.engine import clib, exchange, halves, kernels, packs, read_kernels, read_moves, relay, slots, stage, steps
from models.inkling2.engine.bits import DenseBits
from models.inkling2.engine.weights import Begin, Dense, End, Laid, as_dense, dense_specs
from models.inkling2.round import whole as rounds

REPO, CPU = Path(__file__).parents[3], torch.device("cpu")
HEADERS = {f.name: f for folder in ("decode/kernels", "drafting/kernels", "links/kernels", "prefill/kernels") for f in (REPO / folder).glob("inkling2_*/*.h")} | {"inkling2_abi.h": REPO / "models/inkling2/include/inkling2_abi.h"}
torch.set_grad_enabled(False)


def dense_bytes(k: int, bits: int, rows: list[int]) -> int:
    """Of a matrix as inkling2_dense keeps it (dense.cu): strips of 16 rows, each its codes and 16 factors; in 9 and 8 bits also a byte for 32 neighbours, in lines of 128: three for each of the wide
    strip's eight warps, one for each of the out strip's six (tile.cuh)."""
    lines = {s.HIDDEN: 8 * 3, s.Q: 6}[k] if bits < 10 else 0
    return sum((n + 15) // 16 for n in rows) * (16 * (k * bits // 8 + 4) + lines * 128)


class Witness:
    made: list["Witness"] = []
    eight = False  # the libraries read and write the global layers' keys and values in 8 bits

    def __init__(self, folder: Path, name: str, *headers: str) -> None:
        text = "\n".join(HEADERS[h].read_text() for h in headers)
        self.structs, self.numbers, self.calls, self.given = clib.structs(text), clib.constants(text), [], []
        self.so = SimpleNamespace(inkling2_read_move_load=lambda: 0, inkling2_read_edge_load=lambda: 0)
        Witness.made.append(self)

    def bytes(self, function: str, *args) -> int:
        return dense_bytes(args[0].k, args[0].bits, args[0].rows) if function == "inkling2_dense_bytes" else 1 << 20  # halves.py looks into a matrix

    def number(self, function: str) -> int:
        return {"inkling2_read_kv_bits": 8 if Witness.eight else 16, "inkling2_attend_kv_bits": 8 if Witness.eight else 16, "inkling2_draft_kv_bits": 8}[function]

    def struct(self, name: str, **fields):
        return clib.filled(self.structs[name], fields)

    def call(self, function: str, _queue, *args) -> None:
        self.calls.append(function)
        self.given += args
        for a in args:
            for name, address in addresses(a):
                on = 4 if name == "live" else 16  # `live` points into the head, at one number
                assert address is None or (address % on == 0 and any(low <= address < high for low, high in ours())), f"{function}: {name} is at {address:#x}"
            if function == "inkling2_dense" and a.round:  # its inputs and outputs have eight rows, and a chunk's head counts up to 4,096
                assert (live := ctypes.c_int32.from_address(a.round + 12).value) <= s.ROWS, f"{live} rows go through a multiply that has room for {s.ROWS}"


def addresses(a, name: str = "argument"):
    if isinstance(a, ctypes.Structure):
        for field, _ in a._fields_:
            yield from addresses(getattr(a, field), field) if not isinstance(getattr(a, field), int) else [(field, getattr(a, field))] * (dict(a._fields_)[field] is ctypes.c_void_p)
    elif isinstance(a, ctypes.Array):
        if a._type_ is ctypes.c_void_p:
            yield from ((name, x) for x in a)
        elif issubclass(a._type_, ctypes.Structure):
            for x in a:
                yield from addresses(x, name)
    elif isinstance(a, torch.Tensor):
        yield name, a.data_ptr()


KNOWN: list[torch.Tensor] = []  # what the test and the adapters have made


def ours() -> list[tuple[int, int]]:
    return [(t.untyped_storage().data_ptr(), t.untyped_storage().data_ptr() + t.untyped_storage().nbytes()) for t in KNOWN]


def held(layers: range, last: bool) -> packs.Held:
    """Weights without their values. The experts' bytes are never touched, so they take no memory."""
    h, size = packs.Held.__new__(packs.Held), s.ExpertPack().bytes
    one = {layer: Dense(**{name: torch.zeros(shape, dtype=dtype) for name, (shape, dtype) in dense_specs(layer).items()}) for layer in range(layers[0], layers[-1] + 2)}
    h.layers, h._experts, h._dense, h._table = layers, [torch.empty(len(layers), size, dtype=torch.uint8) for _ in range(4)], [one] * 4, []
    h._begin = [] if last else [Begin.of(layers[-1] + 1, one[layers[-1] + 1])] * 4
    h._end = [End(torch.zeros(1), torch.zeros(s.HIDDEN), torch.zeros(s.HIDDEN))] * 4 if last else []
    h._some = packs.some_as_kernels_read
    KNOWN.extend([*h._experts, *(t for d in one.values() for t in vars(d).values()), *(t for e in h._end for t in vars(e).values())])
    return h


@pytest.fixture
def without_cards(monkeypatch):
    KNOWN.clear(), Witness.made.clear()
    monkeypatch.setattr(Witness, "eight", False)
    monkeypatch.setattr(clib, "Library", Witness)
    for module in (kernels, read_kernels, read_moves, halves):
        monkeypatch.setattr(module, "Library", Witness)
        monkeypatch.setattr(module, "queue", lambda c: None)
    monkeypatch.setattr(exchange, "reach", lambda devices: None)
    monkeypatch.setattr(torch.cuda, "device", lambda device: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device: None)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (1 << 40, 1 << 40))
    for name in ("empty", "full", "zeros", "empty_like", "cat", "tensor"):  # an adapter's own buffers count as ours
        plain = getattr(torch, name)

        def made(*args, _plain=plain, **kwargs):
            kwargs.pop("pin_memory", None)
            KNOWN.append(t := _plain(*args, **kwargs))
            return t

        monkeypatch.setattr(torch, name, made)
    contiguous = torch.Tensor.contiguous

    def laid(t):  # so do rows in another order
        KNOWN.append(rows := contiguous(t))
        return rows

    monkeypatch.setattr(torch.Tensor, "contiguous", laid)


def apart(like: torch.Tensor) -> torch.Tensor:
    """The same for two seats that do not lie one behind the other, as in the store of kept chats (house/kept.py)."""
    size = prod(like.shape[1:])
    return torch.zeros(len(like), size + 4096, dtype=like.dtype)[:, :size].view(like.shape)


class Elsewhere:
    """Conversations whose memory somebody else has made."""

    def __init__(self, layers: range) -> None:
        plan = stage.Plan()
        slots.plan_slots(plan, layers, 2, s.CHUNKS[0])
        self.memory = stage.Memory(plan, CPU)

    def slots(self, _stage: int, _r: int, layer: int) -> slots.LayerSlots:
        own = slots.layer_slots(self.memory, layer)
        return replace(own, kv=apart(own.kv), kv_history=apart(own.kv_history), sum_history=apart(own.sum_history), foreign=True)


SEATS = pytest.mark.parametrize("elsewhere", [False, True], ids=["seats of its own", "seats that lie apart"])


def made(layers: range, last: bool, arms: list[tuple[set[str], set[str]]], rows: int, elsewhere: bool = False, bits: DenseBits | int = 11) -> dict[str, int]:
    """How often each function has been called in a round of so many rows and a chunk of 64, after the kernels have been exchanged as `arms` says."""
    one = stage.Stage(1, layers, last, (CPU,) * 4, held(layers, last), 2, s.CHUNKS[0], 64, 1.0, Elsewhere(layers) if elsewhere else None)
    assert elsewhere or one.slots[0][layers[0]].kv.isnan().any()
    for write, read in arms:
        exchange.exchange(SimpleNamespace(stages=[one], largest=64), write, read, Path(), bits)
    assert not any(slots.kv.isnan().any() for card in one.slots for slots in card.values())  # attend.h: never NaN where no row sees
    for witness in Witness.made:
        witness.calls.clear()
    for b in (*one.rounds, *one.chunks[64]):
        b.head[:4] = torch.tensor([1, 1, 40, rows])
    for step in (*steps.steps(one.round_launches, one.round_sites(1)), *steps.steps(one.chunk_launches, one.chunk_sites(1, 64))):
        step.on_all()
    calls = [function for witness in Witness.made for function in witness.calls]
    return {name: calls.count(name) for name in set(calls)}


CASES = pytest.mark.parametrize("layers, last", [(range(4, 7), False), (range(4, 7), True), (range(45, 48), True)], ids=str)
CHUNK = ("inkling2_dense_open", "inkling2_read_multiply", "inkling2_read_kv", "inkling2_read_attend", "inkling2_read_finish", "inkling2_read_move", "inkling2_read_route", "inkling2_read_experts")


@pytest.mark.parametrize("arms", [[relay.ARMS["all"]], [relay.ARMS[name] for name in ("plain", "kernels", "reading", "moves")]], ids=["at once", "arm by arm as relay.py does it"])
@CASES
@SEATS
def test_every_launch_gives_what_the_header_asks_for(without_cards, elsewhere, layers, last, arms):
    each = 4 * len(layers)
    assert made(layers, last, arms, 1, elsewhere) == {"inkling2_dense": 2 * each, "inkling2_attend": each, "inkling2_settle": 2 * each, "inkling2_experts": each, "inkling2_dense_open": 2 * each, "inkling2_read_multiply": 2 * each,
                     "inkling2_read_kv": each, "inkling2_read_attend": each, "inkling2_read_finish": each, "inkling2_read_move": 2 * each, "inkling2_read_route": each, "inkling2_read_experts": each}


def test_keys_in_eight_bits_only_for_who_knows_them(without_cards, monkeypatch):
    """Layer 5 is global. In 8 bits its places are as many and its bytes fewer; a library of the other form is refused before anything is launched, and a round and a chunk go through one of this
    form, with numbers wherever nobody has written yet."""
    layers, places = range(4, 7), s.CHUNKS[0]
    here = lambda eight: stage.Stage(1, layers, False, (CPU,) * 4, held(layers, False), 2, places, 64, 1.0, eight=eight)
    board = lambda one: SimpleNamespace(stages=[one], largest=64)
    sixteen, eight = here(False), here(True)
    assert [one.slots[0][5].places for one in (sixteen, eight)] == [places] * 2 and [one.slots[0][5].kv.shape[-1] for one in (sixteen, eight)] == [128, 1152]
    assert [one.slots[0][4].kv.shape for one in (sixteen, eight)] == [(2, 2, 2, 1088, 128)] * 2  # a local layer's ring stays
    reads = {"wide", "attend", "out", "move", "experts"}
    writes = {"wide", "attend", "out", "settle", "experts"}
    for one, says in ((eight, "lie in 8 bits, inkling2_{}attend reads them in 16"), (sixteen, "lie in 16 bits, inkling2_{}attend reads them in 8")):
        monkeypatch.setattr(Witness, "eight", one is sixteen)
        with pytest.raises(ValueError, match=says.format("read_")):
            exchange.exchange(board(one), set(), reads, Path(), 11)
        with pytest.raises(ValueError, match=says.format("")):
            exchange.exchange(board(one), writes, set(), Path(), 11)
    assert not {"inkling2_read_kv", "inkling2_read_attend", "inkling2_attend"} & {call for witness in Witness.made for call in witness.calls}
    exchange.exchange(board(eight), writes, reads, Path(), 11)
    assert all(card[5].one(i).read(torch.arange(places)).eq(0).all() for card in eight.slots for i in range(2))
    for b in (*eight.rounds, *eight.chunks[64]):
        b.head[:4] = torch.tensor([1, 1, 40, 3])
    for step in (*steps.steps(eight.round_launches, eight.round_sites(1)), *steps.steps(eight.chunk_launches, eight.chunk_sites(1, 64))):
        step.on_all()


def test_the_first_layers_keep_more_bits(without_cards, monkeypatch):
    """Layers 1 to 5 with 11 bits before layer 3, and 8 and 9 from there on: what is said of a matrix when it is made, multiplied with in a round, and opened for a chunk."""
    said, plain = Counter[tuple[str, int]](), Witness.call

    def call(self, function, queue, *args):
        if function in ("inkling2_dense_prepare", "inkling2_dense", "inkling2_dense_open"):
            said[function, args[0].shape.bits] += 1
        plain(self, function, queue, *args)

    monkeypatch.setattr(Witness, "call", call)
    made(range(1, 6), False, [relay.ARMS["all"]], 1, bits=DenseBits.of("11,8/9"))
    matrices = {11: 2 * 2, 8: 3, 9: 3}  # each on four cards
    assert said == {(function, bits): 4 * n for function in ("inkling2_dense_prepare", "inkling2_dense", "inkling2_dense_open") for bits, n in matrices.items()}


def test_a_pack_that_has_the_matrices_in_the_kernels_order(without_cards, monkeypatch):
    """pack/lay.py: nobody makes them a second time, every launch gets the pack's own bytes, lean() leaves them where they are, plain torch is refused, and so is a pack of other bits."""
    bits, plain, call, packed, said = DenseBits.of("11,8/9"), held, Witness.call, set[int](), Counter[tuple[str, bool]]()

    def of_file(layer: int, d: Dense) -> Dense:
        tensors = {name: t for name, t in vars(d).items() if name not in ("wide", "out")}
        for which, k, rows in (("out", s.Q, [s.HIDDEN]), ("wide", s.HIDDEN, [g.stop - g.start for g in s.Wide(layer).groups])):
            n = bits.at(layer, which)
            t = tensors[f"{which}.{n}"] = torch.zeros(dense_bytes(k, n, rows), dtype=torch.uint8)
            packed.add(t.data_ptr())
        return as_dense(layer, tensors)

    def laid(layers, last):
        h = plain(layers, last)
        h._dense = [{n: of_file(n, d) for n, d in mine.items() if n in layers} for mine in h._dense]
        return h

    def look(self, function, queue, *args):
        if function.startswith("inkling2_dense"):
            said[function, args[0].matrix in packed] += 1
        call(self, function, queue, *args)

    monkeypatch.setitem(globals(), "held", laid)
    monkeypatch.setattr(Witness, "call", look)
    made(range(1, 6), False, [relay.ARMS["all"]], 1, bits=bits)
    assert said == {("inkling2_dense", True): 40, ("inkling2_dense_open", True): 40}
    weights = laid(range(3, 5), False)
    before = weights.dense(4, 2)
    weights.lean()
    assert weights.dense(4, 2).wide is before.wide and weights.dense(4, 2).router is before.router and isinstance(before.out, Laid) and before.out.bits == 9
    with pytest.raises(TypeError, match="plain launches need the pack"):
        before.plain("wide")
    with pytest.raises(ValueError, match="has 8 bits .* asked for are 11"):
        made(range(4, 7), False, [relay.ARMS["all"]], 1, bits=11)


@pytest.mark.parametrize("word, early, late, ends", [("11", (11, 11), (11, 11), 11), ("11,8", (11, 11), (8, 8), 11), ("11,8/9", (11, 11), (8, 9), 11), ("8/9", (8, 9), (8, 9), 11), ("12", (12, 12), (12, 12), 12),
                                                     ("16", (16, 16), (16, 16), 16)])
def test_bits_by_layer_and_matrix(word, early, late, ends):
    bits = DenseBits.of(word)
    assert [(bits.at(layer, "wide"), bits.at(layer, "out")) for layer in (0, 2, 3, 47)] == [early] * 2 + [late] * 2 and bits.ends == ends and bits.writes == (16 not in (*early, *late))


@pytest.mark.parametrize("word", ["10", "11,", "11,8,9", "8,x", "", "8/10", "11,8/", "11,8/10", "/9"])
def test_bits_that_no_kernel_knows(word):
    with pytest.raises(argparse.ArgumentTypeError):
        DenseBits.of(word)


@CASES
def test_a_layer_in_two_launches(without_cards, layers, last):
    """Three layers, the middle or the last one global: every layer has a half of each sort, the global one two for its attention, one in front of it and one behind it; there stay that attention itself
    and the end of the stage."""
    times = made(layers, last, [relay.ARMS["all"], relay.ARMS["halves"]], 4)
    assert {name: n for name, n in times.items() if name not in CHUNK} == {
        "inkling2_experts_half": 12, "inkling2_attention_half": 16, "inkling2_attend": 4, "inkling2_settle": 4}


def chain(first: int, last: int, begins: halves.Kind = "out", wide: bool = False) -> list[halves.Half]:
    """From one layer's attention, or the end of it, to the experts of another layer; wide: and to the wide multiply of the global one behind that."""
    return [(begins, first), ("experts", first), *(half for layer in range(first + 1, last + 1) for half in (("attention", layer), ("experts", layer))), *[("wide", last + 1)] * wide]


STAGES = range(0, 17), range(17, 33), range(33, 48)


def test_which_halves_stand_in_one_launch():
    """The product's three stages by hand. Layers 5, 11, 17 .. 47 see the whole text: their attention stays with the older kernel, and so do the end of a stage's last layer and the wide multiply of
    stage B's first one, in front of which nothing ends. 6 launches in A, 8 in B, 8 in C."""
    end, far = "settle_next", "attend"
    assert [halves.plan(layers) for layers in STAGES] == [
        [chain(0, 4, "first", True), (5, far), chain(5, 10, wide=True), (11, far), chain(11, 16), (16, end)],
        [(17, "wide"), (17, far), chain(17, 22, wide=True), (23, far), chain(23, 28, wide=True), (29, far), chain(29, 32), (32, end)],
        [chain(33, 34, "first", True), (35, far), chain(35, 40, wide=True), (41, far), chain(41, 46, wide=True), (47, far), chain(47, 47), (47, end)]]
    older = {"wide": [10, 12, 14], ("first", "wide", "out"): [15, 15, 20]}  # without these kinds
    assert {less: [len(halves.plan(layers, lambda half: half[0] not in less and halves.has(half))) for layers in STAGES] for less in older} == older
    said = (REPO / "decode/kernels/inkling2_stage/common.cuh").read_text()
    assert f"constexpr int Few = {halves.FEW};" in said and f"constexpr int MostHalves = {halves.MOST};" in said  # what the program itself takes


def test_a_full_list_ends_in_front_of_an_attention():
    """If every attention had one half, as a local layer's, only a full launch would end a list. Nothing is lost between two of them."""
    for layers, long in zip(STAGES, ([12, 12, 10], [12, 12, 8], [12, 12, 6])):
        one, two, three, end = halves.plan(layers, lambda half: half[0] not in halves.FAR)
        assert end == (layers[-1], "settle_next") and one + two + three == chain(layers[0], layers[-1], "first")
        assert [len(run) for run in (one, two, three)] == long and [run[0][0] for run in (one, two, three)] == ["first", "attention", "attention"]


def test_the_steps_of_a_stage_with_lists():
    """Two layers of stage B in front of a global one, and that. A list is named after its first layer and is one launch on each of the four cards."""
    sites = [[SimpleNamespace(layer=layer, card=SimpleNamespace(r=r, device=r)) for r in range(4)] for layer in range(21, 24)]
    old, ran = SimpleNamespace(wide=None, attend=None, settle_next=None), []
    got = rounds._joined(sites, old, SimpleNamespace(plan=halves.plan(range(21, 24)), joined=lambda run, card: ran.append((run, card))))
    assert [(step.name, step.layer) for step in got] == [("list", 21), ("attend", 23), ("list", 23), ("settle_next", 23)]
    assert all(step.sites is sites[step.layer - 21] for step in got)
    for step in got:
        if step.name == "list":
            step.on_all()
    assert ran == [(run, card) for run in (chain(21, 22, "first", True), chain(23, 23)) for card in range(4)]


@pytest.mark.parametrize("layers, last", [(range(0, 5), False), (range(16, 19), False), (range(45, 48), True)], ids=str)
@SEATS
def test_a_run_of_halves_is_one_launch(without_cards, layers, last, elsewhere):
    """Between `open` and `close` a card hands over the halves of its run in the order in which they follow each other, and only experts at the end make three rows ready for an older settle. Each says in
    how many bits its layer has its two matrices, here 11 in the first three layers and 8 and 9 behind them, and finds the rows' factors at their ends. The first one ends nothing: a local layer's
    attention finds its input ready, and a global one's end what its attention has given. `wide` at the end has three inputs, so the experts in front of it tell three scores, and lays its products where
    the attention's own launch reads them."""
    one = stage.Stage(1, layers, last, (CPU,) * 4, held(layers, last), 2, s.CHUNKS[0], 64, 1.0, Elsewhere(layers) if elsewhere else None)
    sites = [list(four) for four in one.round_sites(1)]
    flat, placed = [c for four in sites for c in four], {(layer, r): one.weights.whole(layer, r) for layer in layers for r in range(4)}
    dense = kernels.Dense(Path(), DenseBits.of("11,8/9"))
    new = halves.HalfLayers(Path(), flat, kernels.exchanged({"wide", "attend", "out", "settle"}, Path(), flat, {}, one.faults, dense), placed, one.faults)
    for run in new.lists:
        new.lib.calls.clear(), new.lib.given.clear()
        new.joined(run, 2)
        assert new.lib.calls == ["inkling2_stage_open", *(f"inkling2_{'experts' if kind == 'experts' else 'attention'}_half" for kind, _ in run), "inkling2_stage_close"]
        settles, own = [half.settle for half in new.lib.given], flat[2].round
        far = s.is_global(run[-1][1]) and len(run) % 2
        assert [kind for kind, _ in run] == ["out" if s.is_global(run[0][1]) else "first", "experts", *["attention", "experts"] * (len(run) // 2 - 1), *["wide"] * far]
        for (kind, layer), half in zip(run, new.lib.given):
            if kind != "experts":
                assert [half.input, half.made, half.laid] == [x.data_ptr() if kind == only else None for x, only in ((own.x[0], "first"), (own.gated, "out"), (own.wide, "wide"))]
                # 237 strips of 72 pieces of 64 inputs by 16 rows, a global layer 239; 288 of 24; with 8 and 9 bits 3,072 and 768 bytes of factors a strip
                strips = 239 if kind == "wide" else 237
                assert half.output is None if kind == "wide" else (half.output_bits, half.output_scale - half.output) == ((11, 288 * 33_792) if layer < 3 else (9, 288 * 28_416))
                assert half.wide is None if kind == "out" else (half.wide_bits, half.wide_scale - half.wide) == ((11, strips * 101_376) if layer < 3 else (8, strips * 76_800))
        assert [bool(x.next_history) for x in settles] == [False] * (len(settles) - 1) + [not far]
        assert [x.next_asks for x in settles] == [0, *(3 if kind == "experts" and s.is_global(layer + 1) else 1 for kind, layer in run[1:])]
        head, second = settles[:2]
        assert (head.mail, head.table, head.scores, second.scores) == (None, None, None, new.settle._card[2]["scores"][0].data_ptr())  # left there by the settle before the attention
        for x, y in zip(settles, settles[1:]):  # what a half leaves is where the next one looks for it
            assert x is head or (x.next_scores, x.partial) == (y.scores, y.partial)
            assert (x.round, x.part, x.room) == (y.round, y.part, y.room) and x.mail != y.mail
            assert list(x.out) == [mail[y_epoch, 2].data_ptr() for y_epoch in [int(y.mail == own.mail[1].data_ptr())] for r, mail in enumerate(flat[2].mails) if r != 2]


def test_card_0_tells_all_four_cards_whether_a_round_is_dead(without_cards):
    """Layers 9 to 14 are two lists, 9 and 10 with the begin of layer 11, and 11 to 14. Card 0 alone gets the host's words and writes into all four cards' memory, its own first; each other card reads its
    own. A list of n halves behind m others asks for the words m + 1 to m + n, so no two lists share one, and a whole stage has room."""
    layers = range(9, 15)
    one = stage.Stage(1, layers, False, (CPU,) * 4, held(layers, False), 2, s.CHUNKS[0], 64, 1.0)
    flat = [c for four in one.round_sites(1) for c in four]
    placed = {(layer, r): one.weights.whole(layer, r) for layer in layers for r in range(4)}
    new = halves.HalfLayers(Path(), flat, kernels.exchanged({"wide", "attend", "out", "settle"}, Path(), flat, {}, one.faults, kernels.Dense(Path(), 11)), placed, one.faults)

    def ends(run, card):
        new.lib.calls.clear(), new.lib.given.clear()
        new.joined(run, card)
        assert new.lib.calls[-2:] == ["inkling2_stage_ends", "inkling2_stage_close"] and new.lib.calls.count("inkling2_stage_ends") == 1
        return new.lib.given[-1]

    new.alive = torch.zeros(4, dtype=torch.int32)
    said = [[ends(run, card) for card in range(4)] for run in new.lists]
    own = [x.told[0] for x in said[0]]
    assert len(set(own)) == 4 and all(torch.frombuffer((ctypes.c_int32 * 64).from_address(at), dtype=torch.int32).eq(-1).all() for at in own)
    for four in said:
        assert [x.alive for x in four] == [new.alive.data_ptr(), None, None, None]
        assert [list(x.told) for x in four] == [own, *([at, None, None, None] for at in own[1:])]
    assert [len(run) for run in new.lists] == [5, 8] and [[x.first for x in four] for four in said] == [[0] * 4, [5] * 4]
    assert all(sum(len(run) for run in halves.plan(layers) if isinstance(run, list)) < halves.TOLD == 64 for layers in STAGES)


@pytest.mark.parametrize("write, read, rounds, chunks", [
    (set(), {"experts"}, (), ("experts",)), ({"wide", "out"}, {"wide", "out", "experts"}, ("out",), ("out", "experts")), ({"wide", "out", "settle"}, {"experts", "move"}, (), ()),
    ({"experts"}, {"wide", "attend"}, ("experts",), ())], ids=str)
def test_plain_sums_wait_for_kernels_that_send(without_cards, monkeypatch, write, read, rounds, chunks):
    """`out` and `experts` write straight into the other cards' memory. Where the next launch is plain torch, all four cards have to be through with them first; our settle and our move look
    themselves."""
    one, log = stage.Stage(1, range(4, 7), False, (CPU,) * 4, held(range(4, 7), False), 2, s.CHUNKS[0], 64, 1.0), list[str]()
    exchange.exchange(SimpleNamespace(stages=[one], largest=64), write, read, Path(), 11)
    monkeypatch.setattr(stage, "steps", lambda launches, sites: [SimpleNamespace(name=name, layer=4, on_all=lambda name=name: log.append(name)) for name in steps.NAMES])
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device: log.append("wait"))
    monkeypatch.setattr(stage, "WATCH", SimpleNamespace(step=lambda what, seconds: None))
    for run, sends in ((lambda: one.write(1, 0), rounds), (lambda: one.read(1, 0, 64), chunks)):
        log.clear()
        run()
        assert log[: len(steps.NAMES) + 4 * len(sends)] == [x for name in steps.NAMES for x in (name, *["wait"] * 4 * (name in sends))]


@pytest.mark.parametrize("bits", ["11", "8/9"])
def test_matrices_that_stay_opened(without_cards, monkeypatch, bits):
    """A layer's two are opened once, for no chunk in particular, and every multiply of a chunk reads what was opened for its layer, card and side; the one place where a chunk opens them is not
    asked for. Without that a chunk opens each of them, for itself."""
    monkeypatch.setattr(whole, "reach", lambda c: None)
    layers, plain, come, read = range(4, 7), Witness.call, dict[int, tuple[int, int | None]](), list[int]()

    def call(self, function, queue, *args):
        plain(self, function, queue, *args)
        if function == "inkling2_dense_open":
            come[args[0].opened] = args[0].matrix, args[0].round
        elif function == "inkling2_read_multiply":
            read.append(args[0].matrix)

    monkeypatch.setattr(Witness, "call", call)
    for stay in (False, True):
        come.clear(), read.clear()
        dense, one = kernels.Dense(Path(), DenseBits.of(bits)), stage.Stage(1, layers, False, (CPU,) * 4, held(layers, False), 2, s.CHUNKS[0], 64, 1.0)
        attention = whole.kernels(one, Path(), dense, stay).attention
        assert len(come) == 4 * 2 * len(layers) * stay and ("opened" in attention.room(next(one.chunk_sites(0, 64))[0])) == (not stay)
        for step in whole.launches(one, 64):
            read.clear()
            step.on_all()
            if step.name in ("wide", "out"):
                assert [come[place] for place in read] == [(dense.matrices(c)[step.name][1].data_ptr(), None if stay else c.chunk.head.data_ptr()) for c in step.sites]
        assert len(come) == 4 * (2 * len(layers) if stay else 1)


@pytest.mark.parametrize("first, layers, rows", [(None, range(0, 3), 64), (17, range(17, 20), 256), (45, range(45, 48), 64), (3, range(3, 6), 64)], ids=["A", "B", "C", "C of a copy of six layers"])
@SEATS
def test_what_stands_around_a_chunks_layers_gives_what_the_header_asks_for(without_cards, monkeypatch, elsewhere, first, layers, rows):
    """chunk/edges.py: what a stage begins with, the copies to the next board and from the one before, stage C's rows for the drafter and its last launches."""
    for module in (edges, whole):
        monkeypatch.setattr(module, "queue" if module is edges else "reach", lambda c: None)
    monkeypatch.setattr(edges, "Library", Witness)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: SimpleNamespace(synchronize=lambda: None))
    last = layers[-1] in (5, s.LAYERS - 1)
    one = stage.Stage(0, layers, last, (CPU,) * 4, held(layers, last), 2, s.CHUNKS[0], rows, 1.0, Elsewhere(layers) if elsewhere else None)
    k = whole.kernels(one, Path(), kernels.Dense(Path(), 11))
    room, ring = k.moves.places * k.moves.row, edges.records()
    before = edges.Border(first, rows, room) if first else None
    behind = None if last else edges.Border(layers[-1] + 1, rows, room)
    tables = () if first else tuple(torch.zeros(4, 1152, dtype=torch.float16) for _ in range(4))
    edge = edges.Edge(Path(), next(one.chunk_sites(0, rows)), k.moves, one.faults, ring, rows, before, behind, tables)
    tail = None
    if last:
        half, wide, one_wide = {"dtype": torch.float16}, (s.HIDDEN,), (s.HEAD,)
        shapes = {"wide": (2048, s.HIDDEN), "context": (512, s.HIDDEN), "out": (s.HIDDEN, s.Q), "gate_up": (2 * s.HIDDEN, s.HIDDEN), "down": (s.HIDDEN, s.HIDDEN)}
        norms = {"attn_norm": wide, "mlp_norm": wide, "context_norm": wide, "q_norm": one_wide, "k_norm": one_wide, "context_k_norm": one_wide}
        plain = {f"D{i}.{name}": torch.zeros(shape, **(half if name in shapes else {})) for i in range(5) for name, shape in (shapes | norms).items()}
        plain |= {"head": torch.zeros(s.HEAD_ROWS, s.HIDDEN, **half), "rnn_given": torch.zeros(768, 2 * s.HIDDEN, **half), "fold": torch.zeros(s.HEAD_ROWS, 256, **half), "w1": torch.zeros(s.TOKENS, 256, **half)}
        plain |= {"rnn_step": torch.zeros(768, 512, **half), "fold_bias": torch.zeros(s.HEAD_ROWS), "rnn_bias": torch.zeros(768), "norm": torch.zeros(wide), "mask_embed": torch.zeros(wide)}
        plain |= {"markov_norm": torch.zeros(wide), "shares": torch.zeros(6, 8)}
        for module in (edges, ending):
            monkeypatch.setattr(module, "safe_open", lambda *_, **__: contextlib.nullcontext(SimpleNamespace(get_tensor=plain.__getitem__)))
        monkeypatch.setattr(ending, "Library", Witness)
        few = SimpleNamespace(**{name: torch.zeros(1) for name in ("code", "factor", "scale")})  # rounding and laying out the drafter's own weights has a test of its own (test_inkling2_layers.py)
        monkeypatch.setattr(ending.few, "layer", lambda get, i: (dict.fromkeys(ending.few.PRODUCTS, few), {name: get(f"D{i}.{name}") for name in ending.few.NORMS.values()}))
        monkeypatch.setattr(ending.few, "laid", lambda name, m: vars(m))
        seats = tuple(ending.Seats.new(2, s.CHUNKS[0], CPU) for _ in range(4))
        if elsewhere:
            seats = tuple(replace(seat, kv=tuple(map(apart, seat.kv))) for seat in seats)
        monkeypatch.setattr(torch.Tensor, "pin_memory", lambda t: t)
        status, pinned = tuple(torch.zeros(4, dtype=torch.int32) for _ in range(4)), ending.Pinned.new(2)
        end = ending.Ending(Path(), Path(), (CPU,) * 4, seats, pinned, tuple(torch.zeros(4, 1152, **half) for _ in range(4)), status, 1)
        KNOWN.extend([*plain.values(), *(t for card in end.cards for t in (card.rate, card.fold, card.fold_scale))])
        tail = edges.Tail(Path(), edge, k.attention, end, (CPU,) * 4, layers[-1] + 1)
    for witness in Witness.made:
        witness.calls.clear()
    run = whole.whole(one, rows, edge, tail)
    for site in run[0].sites:
        site.chunk.head[:4] = torch.tensor([1, 1, 40, rows - 5])
    for step in run + (tail.last(run[-1].sites) if tail else []):
        step.on_all()
    if tail:  # the drafter reads what the launches make: of six layers what stands before layer 5 and the end, and for the rest zeros, not what another chunk has left there
        run[0].sites[2].chunk.feature.fill_(torch.nan)
        assert [bool(f.any()) for f in tail._features(run[0].sites[2])] == ([True, *[False] * 6, True] if layers[-1] == 5 else [True] * 8)
    calls = [function for witness in Witness.made for function in witness.calls]
    times = {name: calls.count(name) for name in set(calls)}
    layer = {name: 4 * len(layers) for name in ("inkling2_read_kv", "inkling2_read_attend", "inkling2_read_finish", "inkling2_read_route", "inkling2_read_experts")}
    context = 20 if last else 0  # five layers of the drafter on four cards
    want = layer | {"inkling2_read_take": 4, "inkling2_read_clear": 4, "inkling2_read_move": 8 * len(layers) + 4, "inkling2_dense_open": 8 * len(layers), "inkling2_read_multiply": 8 * len(layers) + context}
    drafts = {"verdict": 4, "draft_layers": 4, "draft_steps": 4}
    at_the_end = {"inkling2_read_mix": 8, "inkling2_read_context": 20, "inkling2_read_last": 4, "inkling2_dense": 4 + 8} | {f"inkling2_{name}": n for name, n in drafts.items()}
    assert times == want | (at_the_end if last else {})
    assert [step.name for step in run][:3] == ["fetch", "enter", "wide"]
    for out, border in ((True, behind), (False, before)):
        for r, site in enumerate(run[0].sites if border else ()):
            copies = [edge.copy(site, plan.Copies(out, parcel)) for parcel in plan.parcels(range(layers[0], layers[-1] + 1) if out else range(layers[0]))]
            assert [c.begins for c in copies] == [1, *[0] * (len(copies) - 1)]
            spans = sorted((p.host - border.rings[r].data_ptr(), p.bytes) for c in copies for p in c.part[: c.parts])
            assert spans[0][0] == 0 and all(a + n == b for (a, n), (b, _) in zip(spans, spans[1:]))  # one behind the other, no gap, no overlap
            assert sum(spans[-1]) == border.crossing(rows).bytes <= border.place_bytes
