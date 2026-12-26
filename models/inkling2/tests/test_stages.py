# SPDX-License-Identifier: Apache-2.0
"""The stages of writing with their beginning and their end (models/inkling2/round/): what a story of rounds must come to, worked out by hand; then three small stages on one card that plays
four, launch by launch, against the maker's FP32, and joins spoiled on purpose. The libraries: models/inkling2/build.py --tests. The recorded graphs need four cards: round/stages.py.
"""
import dataclasses
import os
from types import SimpleNamespace

import pytest
import torch

from models.inkling2.engine.bits import DenseBits
from models.inkling2.engine.halves import KINDS
from models.inkling2.places import PACKS
from models.inkling2.round.story import ENDS_HERE, YOUR_OWN, Block, Fed, Move, Record, Said, Text, told

real = pytest.mark.skipif(not torch.cuda.is_available(), reason="NOT CHECKED: needs a card")
torch.set_grad_enabled(False)


def test_a_story_worked_out_by_hand():
    """Token 10 + p stands at place p; the model would write 99 behind place 5, and everywhere else what the text has; the drafter guesses the text."""
    token = [10 + p for p in range(20)]
    text = Text(token, [99 if p == 5 else 11 + p for p in range(20)], [[11 + p + j for j in range(7)] for p in range(20)])
    moves = [(Move.IDLE, 0), (Move.GO, 2), (Move.WRONG, 3), (Move.DEAD, 2), (Move.END, 2), (Move.OWN, 1), (Move.GO, 4), (Move.END, 1), (Move.DEAD, 1)]
    got = told(text, range(2, 14), moves, slot=1, chain=4)
    dead = got[3].record
    assert got == [
        Fed(Record(1, 1, 0, 0, (), 3, 0, ENDS_HERE), (), Said(1, 1, 4, 0, (), -1), None, 4),
        Fed(Record(2, 1, 2, 2, (12, 13), 4, 0, 14), (2, 3), Said(2, 1, 4, 2, (13, 14), -1), None, 4),  # both stand, the chain goes on
        Fed(Record(3, 1, 4, 3, (14, 15, 1016), 4, 2, 17), (4, 5, None), Said(3, 1, 4, 2, (15, 99), 99), None, 4),  # the wrong guess falls; the model's own token is not the text's: no block to compare
        Fed(dead, (None, None), Said(4, 1, 5, 0, (), -1), None, 4),  # the host has not heard yet: stage B carries it out
        Fed(Record(5, 1, 6, 2, (16, 17), 5, 0, ENDS_HERE), (6, 7), Said(5, 1, 5, 2, (17, 18), 18), Block(8, 0), 4),  # ends by itself; the drafter's block stands at place 8
        Fed(Record(6, 1, 8, 1, (18,), 6, 0, YOUR_OWN), (8,), Said(6, 1, 6, 1, (19,), -1), None, 4),  # the block's first guess is right
        Fed(Record(7, 1, 9, 4, (19, 20, 21, 22), 6, 1, 23), (9, 10, 11, 12), Said(7, 1, 6, 4, (20, 21, 22, 23), -1), None, 4),
        Fed(Record(8, 1, 13, 1, (23,), 6, 5, ENDS_HERE), (13,), Said(8, 1, 6, 1, (24,), 24), Block(14, 0), 4),  # the window's last place
        Fed(got[8].record, (None,), Said(9, 1, 7, 0, (), -1), None, 7),  # eight rounds have been heard: stage B skips it
    ]
    assert (dead.chain, dead.pos, dead.live) == (4, 6, 2) and (got[8].record.chain, got[8].record.pos, got[8].record.live) == (6, 14, 1)


def test_a_chain_without_an_end_worked_out_by_hand():
    """Token 10 + p stands at place p, and model and drafter write the text. The first block of the chain at place 4 reaches place 11, the further one behind place 6 reaches 13, the next one behind 13 reaches 20."""
    token = [10 + p for p in range(30)]
    text = Text(token, [11 + p for p in range(30)], [[11 + p + j for j in range(7)] for p in range(30)])
    assert told(text, range(2, 24), [(Move.GO, 1), (Move.END, 1), (Move.MORE, 2), (Move.OWN, 6), (Move.MORE, 1), (Move.OWN, 7)], slot=1, chain=4) == [
        Fed(Record(1, 1, 2, 1, (12,), 4, 0, 13), (2,), Said(1, 1, 4, 1, (13,), -1), None, 4),
        Fed(Record(2, 1, 3, 1, (13,), 4, 1, ENDS_HERE), (3,), Said(2, 1, 4, 1, (14,), 14), Block(4, 0), 4),
        Fed(Record(3, 1, 4, 2, (14, 15), 5, 0, YOUR_OWN), (4, 5), Said(3, 1, 5, 2, (15, 16), -1), Block(6, 5), 4, (5, 11)),  # of the seven guesses for 5 to 11 those for 7 to 11 are under way
        Fed(Record(4, 1, 6, 6, (16, 17, 18, 19, 20, 21), 5, 2, YOUR_OWN), (6, 7, 8, 9, 10, 11), Said(4, 1, 5, 6, (17, 18, 19, 20, 21, 22), -1), None, 4),  # past the first block's end, on a guess of the further one
        Fed(Record(5, 1, 12, 1, (22,), 5, 8, YOUR_OWN), (12,), Said(5, 1, 5, 1, (23,), -1), Block(13, 0), 4, (5, 13)),  # none is under way behind the last of them
        Fed(Record(6, 1, 13, 7, (23, 24, 25, 26, 27, 28, 29), 5, 9, YOUR_OWN), (13, 14, 15, 16, 17, 18, 19), Said(6, 1, 5, 7, (24, 25, 26, 27, 28, 29, 30), -1), None, 4),
    ]
    text = Text(token, text.best, [[*guess[:3], 7, 7, 7, 7] for guess in text.guess])  # now the block behind place 6 would not go on as the first one did
    got = told(text, range(2, 24), [(Move.END, 2), (Move.MORE, 2), (Move.OWN, 2)], slot=1, chain=4)
    assert [f.block for f in got] == [Block(4, 0), Block(6, 5), Block(8, 0)] and got[2].said.certain == 18  # the guess that comes back for place 8 is the first block's, a wrong one
    with pytest.raises(ValueError):  # what the drafter guesses behind guesses of its own that the reference has not made is not known
        told(text, range(2, 24), [(Move.END, 2), (Move.MORE, 2), (Move.GO, 5), (Move.OWN, 1)], slot=1, chain=4)


def test_a_round_does_not_cross_a_multiple_of_eight():
    token = list(range(40))
    text = Text(token, [p + 1 for p in token], [[0] * 7] * 40)
    got = told(text, range(0, 20), [(Move.GO, 3), (Move.GO, 8), (Move.GO, 8)], 0, 1)
    assert [(f.record.first, f.record.live) for f in got] == [(0, 3), (3, 5), (8, 8)]


def test_a_list_stands_against_the_launches_whose_work_it_does():
    """Layers 17, a global one, to 19 by hand. Every older launch takes 10 us and the list 90; ten experts are picked in each layer, and the memory gives a megabyte a microsecond. A list is named after
    its first layer."""
    from models.inkling2.engine.steps import NAMES
    from models.inkling2.round import stages

    before = ["17 take", *(f"{layer} {name}" for layer in (17, 18, 19) for name in NAMES), "19 send"]
    names = ["17 take", "17 wide", "17 attend", "17 list", "19 settle_next", "19 send"]
    old = stages.Spent(each=[[10.0] * len(before), [10.0] * len(before), [30.0] * len(before)])  # the middle lap counts
    new = stages.Spent(each=[[7.0, 10.0, 12.0, x, 10.0, 10.0] for x in (90.0, 60.0, 100.0)])
    # its work: out, settle_experts, experts and settle_next of 17, all six of 18 and five of 19 are 15 launches
    run = [("out", 17), ("experts", 17), ("attention", 18), ("experts", 18), ("attention", 19), ("experts", 19)]
    assert stages.shifts(before, old, names, new, [run]) == "take -3.0, wide +0.0, attend +2.0, list -60.0, settle_next +0.0, send +0.0"

    stand = SimpleNamespace(true=SimpleNamespace(run=range(17, 20), layers=[SimpleNamespace(layer=layer, truth={"pick": torch.arange(10).view(2, 5)}) for layer in (17, 18, 19)]), bits=DenseBits.all(11),
                            kernels=SimpleNamespace(halves=SimpleNamespace(lists=[run])))
    # MB: experts 384 x 4608 x 2 bytes and ten of 4.479, 48.329; wide 3,788 rows (a global layer: 16 more) of 6,336 bytes, 24.001 (24.102); the ring 1.114; out 4608 x 1536 x 11 bits, 9.732
    assert stages.table(stand, names, new.each, 2, 1000.0) == [
        "   beside the layers: take 7.0, send 10.0",
        "   lists 90.0, 15.0 a half: 6 halves from layer 17 90.0 (224.4)",  # 3 x 48.329 + 2 x 34.847 + 9.732
        "   a local layer   10.0, floor   0.0, 10.0 experts: settle_next 10.0",
        "   a global layer   22.0, floor  24.1, 10.0 experts: wide 10.0 (24.1), attend 12.0"]


def test_raw_products_of_fewer_bits_stand_against_the_older_kernels(capsys):
    """Layer 17 in 8 and 9 bits, layer 2 in 11, numbers of 2026-12-26 on a V100: q lies at 4.2e-3 where his BF16 run lies at 2.4e-3, with the list as with the older dense kernel; what comes out of the half
    lies inside. A list that is worse than the older kernel is wrong, and so is any other quantity outside his line, and with 11 bits also a raw product."""
    from models.inkling2.round import check

    def line(name: str, ours: float, maker: float) -> check.Line:
        return check.Line(name, (ours, 1.1 * ours), (maker, 1.1 * maker))

    bits, q, part = DenseBits.of("11,8/9"), line("q_raw", 4.2e-3, 2.4e-3), line("att_part", 4.5e-3, 9.9e-3)
    older = check.Raw(bits)
    assert [older.held(layer, x) for layer, x in ((17, q), (17, part), (2, q))] == [True, False, False] and older.inside(17, q) and "not judged" in older.text(17, q)
    listed = check.Raw(bits, {(17, "q_raw"): q})
    assert listed.inside(17, line("q_raw", 4.21e-3, 2.4e-3)) and not listed.inside(17, line("q_raw", 5e-3, 2.4e-3)) and "WORSE" in listed.text(17, line("q_raw", 5e-3, 2.4e-3))
    assert not listed.inside(17, check.Line("q_raw", (4.2e-3, 9e-3), q.maker)), "one row alone is worse"
    with pytest.raises(KeyError):
        listed.inside(18, q)  # the older kernel has not been asked


# On a card

CUTS = {"A": (0, 2), "B": (2, 4), "C": (46, 48), "behind B": (4, 6), "behind a global layer": (17, 19), "in front of a global layer": (16, 18)}  # the last two: of halves; layer 18 begins a block


def card() -> torch.device:
    """DEVICE=N: another one of the cards the door has opened, so that a board can hold four parts of these tests side by side."""
    device = torch.device("cuda", int(os.environ.get("DEVICE", "0")))
    torch.cuda.set_device(device)
    return device


def stand_of(stage: str, sent=None, direct: bool = False, older: int | None = None, lists: frozenset = frozenset()):
    """Two layers of a stage with its beginning and its end."""
    from models.inkling2.build import together
    from models.inkling2.round.ends import end
    from models.inkling2.round.scene import scene
    from models.inkling2.round.stand import Stand

    stand = Stand(PACKS, together(), scene("code", 1016, *CUTS[stage]), (card(),) * 4, end("code", 1016), patience=200_000_000, sent=sent, older=older, direct=direct, lists=lists)
    stand.warm()
    return stand


@pytest.fixture(scope="module", params=("A", "B", "C"), ids="board{}".format)  # -k boardA: one stage alone
def small(request):
    from models.inkling2.round import board as b

    yield request.param, stand_of(request.param)
    b.forget()


def wrong_things(stand, name: str, keep=None) -> int:
    from models.inkling2.round import check, stages

    feds = stages.story(name, stand.true, stand.end, slot=1)
    probe = check.Probe(stand.true.cut(stages.reached(feds, stand.true.pos)))
    wrong, _ = stages.by_steps(stand, feds, probe, keep)
    return wrong + check.report(probe, -1 if stand.sent else stand.true.run[0])


@real
@pytest.mark.parametrize("name", ["short", "wide"])
def test_a_small_stage(small, name):
    assert wrong_things(small[1], name) == 0


@real
@pytest.mark.parametrize("small", ["A"], indirect=True, ids=["boardA"])
def test_a_stage_as_one_recorded_graph(small):
    """The same bits as launch by launch, with a look at every round and with eight rounds queued behind each other. Only stage A: in the others four cards wait for each other inside a launch, and
    one device cannot hold that in a graph; round/stages.py does those on a board."""
    from models.inkling2.round import stages
    from models.inkling2.round.edges import PLACES
    from models.inkling2.round.graphs import Graphs

    stand = small[1]
    feds = stages.story("short", stand.true, stand.end, slot=1)
    wrong, seen = stages.by_steps(stand, feds, None, None)
    graphs = Graphs(stand.steps)
    assert wrong == 0 and [stages.by_graphs(stand, graphs, feds, seen, ahead) for ahead in (1, PLACES)] == [0, 0]
    assert stages.by_graphs(stand, graphs, feds, [seen[0]] * len(feds)), "every round leaves the same bits: nothing is compared"


@real
@pytest.mark.parametrize("small", ["A"], indirect=True, ids=["boardA"])
def test_a_second_folder_beside_the_first(small):
    """The same libraries once more on the same cards, as old stands against new: the same bits, whoever ran before."""
    from models.inkling2.round import stages

    stand = small[1]
    other, feds = stand.beside(stand.libs), stages.story("short", stand.true, stand.end, slot=1)
    seen = [stages.by_steps(one, feds, None, None)[1] for one in (stand, other, stand)]
    assert [stages.differ(feds, seen[0], again) for again in seen[1:]] == [[], []]


@real
@pytest.mark.parametrize("direct", [False, True], ids=["through the machine", "from card to card"])
def test_what_a_stage_sends_the_next_one_takes(direct):
    """Two layers behind stage A's, and two more behind those: no state from the golden files on the way, so the whole run's line holds. The last ones take the embedding, the block that stage A
    has completed, where A has put it: the second stage does not hand it on."""
    from models.inkling2.round import board as b

    ways, sent = [("A", None), ("B", None), ("behind B", CUTS["B"][0])], None
    for i, (stage, older) in enumerate(ways):
        left = {}
        assert wrong_things(stand_of(stage, sent, direct, older), "short", left) == 0, stage
        assert all((from_before is None) == (i == 0) for _, from_before in left.values())
        b.forget()
        sent = left


@real
@pytest.mark.parametrize("stage", ["A", "C"])
def test_a_small_stage_in_halves(stage):
    """The halves of a stage's first layer behind `start`, and of its last one in front of the head."""
    from models.inkling2.round import board as b

    try:
        assert wrong_things(stand_of(stage, lists=KINDS), "short") == 0
    finally:
        b.forget()


@pytest.fixture(scope="module")
def halved(request):
    from models.inkling2.round import board as b

    yield stand_of(request.param, lists=KINDS)
    b.forget()


@real
@pytest.mark.parametrize("halved", ["behind a global layer", "in front of a global layer"], indirect=True)
def test_layers_in_halves(halved):
    """Behind: the end of a global layer's attention, its experts, the attention and the experts of the local one behind it (engine/halves.py). In front: a stage's first attention, its experts, both ends
    of the global layer's attention, its experts. Every half a launch of its own: one device cannot hold four cards that wait for each other inside a launch. A list of them on one card alone:
    decode/kernels/inkling2_stage/through.py; on a board: round/stages.py --lists."""
    assert [step.name for step in halved.steps][:7] == ["take", "wide", "attend", "out", "settle_experts", "experts", "settle_next"]
    assert wrong_things(halved, "short") == 0


@real
@pytest.mark.parametrize("halved, n", [*(("behind a global layer", n) for n in range(1, 9)), *(("in front of a global layer", n) for n in range(9, 12))], indirect=["halved"])
def test_a_spoiled_half_is_found(halved, tmp_path, n):
    """The parts of a neighbour are not emptied; a reader's share, a third of the scores, a sum or a split of the ring is left out; an older row, the weights' sum or the gate is wrong. In front of a
    global layer: K's strips take V's input and V's K's; the third ask's sums, or its scores, are the second one's. The first layer of a cut has the strict line: the first eight need layer 17 there."""
    from models.inkling2.build import built, together

    name = "libinkling2_stage.so"
    for file in together().iterdir():
        (tmp_path / file.name).symlink_to(built("inkling2_stage", f"BREAK={n}") if file.name == name else file)
    try:
        assert wrong_things(halved.beside(tmp_path, lists=KINDS), "short"), "nobody sees it"
    except RuntimeError as e:
        assert "waited in vain" in str(e)


def spoil(stand, launch: str, make) -> None:
    """make(stand, what the launch does) in its place, on every card and in every layer."""
    stand.steps[:] = [dataclasses.replace(step, run=make(stand, step.run)) if step.name == launch else step for step in stand.steps]


def _with(attribute: str, value):
    """The launch while the stage's hop holds something else."""

    def make(stand, run):
        def spoiled(site):
            was = getattr(stand.hop, attribute)
            setattr(stand.hop, attribute, value(was))
            try:
                run(site)
            finally:
                setattr(stand.hop, attribute, was)

        return spoiled

    return make


def _begins(which: int):
    """The first launch puts the scores (1) or the rows before the round (2) where no settle looks for them."""

    def make(stand, run):
        def spoiled(site):
            settle, there = stand.hop.settle, stand.hop.settle.begins
            settle.begins = lambda c: tuple(torch.zeros_like(x) if i == which else x for i, x in enumerate(there(c)))
            try:
                run(site)
            finally:
                del settle.begins

        return spoiled

    return make


SPOILED = {  # the launch, and what is wrong with it
    "A": {"the quarters of the embedding in another order": ("start", _with("tables", lambda t: t[1:] + t[:1])), "no scores for the first settle": ("start", _begins(1)),
          "no rows before the round": ("start", _begins(2))},
    "B": {"no scores for the first settle": ("take", _begins(1)), "no rows before the round": ("take", _begins(2)), "nobody hears that a chain is dead": ("take", _with("alive", lambda alive: None)),
          "a word that kills the living chain": ("take", _with("alive", lambda alive: alive + 1))},
    "C": {"a dead chain's rounds go on": ("take", _with("known", lambda known: None)), "no features": ("verdict", lambda stand, run: lambda site: (site.round.feature.zero_(), run(site)))},
}


@real
def test_a_spoiled_join_is_found(small):
    stage, stand = small
    right = list(stand.steps)
    for name, (launch, make) in SPOILED[stage].items():
        spoil(stand, launch, make)
        try:
            assert wrong_things(stand, "short"), f"nobody sees: {name}"
        except RuntimeError as e:
            assert "waited in vain" in str(e), name
        finally:
            stand.steps[:] = right
