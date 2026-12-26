# SPDX-License-Identifier: Apache-2.0
"""One half of a chunk of reading, from four parts to the next multiply's input (read_move.cu): real rows and constants against FP64, and builds spoiled on purpose.

    $PY -m pytest prefill/tests/test_inkling2_read_move.py       one card may stand in for four; its libraries: models/inkling2/build.py --tests inkling2_read_move
    $PY prefill/tests/test_inkling2_read_move.py [ROWS]          a longer run on the cards that are there
"""
from __future__ import annotations

import sys
import time
from dataclasses import replace
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
KERNEL = HERE.parent / "kernels" / "inkling2_read_move"
sys.path[:0] = [str(HERE), str(KERNEL)]  # beside this file on a board, in its folder here
from read_move import LANDING, TOKENS, Library  # noqa: E402
from scenes import BLOCKS, CARDS, H, Board, Given, Pool, Scene, Truth, collect, compare, given  # noqa: E402
from schedule import launches  # noqa: E402

from models.inkling2.build import built  # noqa: E402
from models.inkling2.places import CASES, GOLDEN, PACKS  # noqa: E402

SPOILED = {1: "parts added in another order", 2: "a block's last row left out", 3: "taps of lag 2 and 3 exchanged", 4: "the last completed block not mixed in",
           5: "384 channels missing in the mix's square", 6: "the start does not wait for the other cards", 7: "padding rows in the history",
           8: "a wrong row before a card's first", 9: "the end does not wait for the other cards", 10: "all queries get the first one's x",
           11: "a new block forgotten in a later query's weights", 12: "a later query's weights without the sum of all", 13: "the history of another conversation"}

LARGE = (
    Scene(4096, 1, 1),
    Scene(4096, 3, 1, pos=8191, live=4000, block=True),
    Scene(1024, 1, 3, 0, pos=4096, feature=True, tap=0.41, tap_first=True),
    Scene(1024, 8, 3, 0, pos=100_003, live=1001, feature=True, tap=-0.3),
    Scene(256, 5, 1, 2, pos=77, set=True),
)
SMALL = (
    *(Scene(64, j, 1, 1, pos=5 * j, seed=j, block=j % 3 == 0) for j in range(1, 9)),
    *(Scene(64, j, 1, 2, pos=5 * j, seed=10 + j) for j in range(1, 9)),
    *(Scene(64, j, 3, 0, pos=31 + j, feature=True, tap=0.1 * j, seed=20 + j) for j in range(1, 9)),
    *(Scene(64, 2, 1, 1, pos=29, live=n, seed=40 + n) for n in (0, 1, 2, 3, 5, 15, 16, 17, 18, 19, 20, 28, 29, 30, 31, 32, 33, 47, 48, 49, 51, 63)),
    *(Scene(256, 1, 1, 1, pos=1000, live=n, seed=n) for n in (0, 1, 31, 65, 96, 255)),
    Scene(64, 0, 1, 1, from_=TOKENS, block=True, seed=70),  # before layer 0: the embedding becomes the first completed block
    Scene(1024, 0, 1, 1, from_=TOKENS, block=True, seed=70),
    Scene(1024, 3, 1, 1, from_=LANDING, tap=0.0, seed=71),  # a later stage's start
    Scene(64, 5, 3, 0, from_=LANDING, tap=0.25, feature=True, seed=75),  # the same before a global layer
    Scene(64, 6, 1, 1, from_=LANDING, tap=0.0, block=True, seed=76),  # and before a layer that completes a block
    Scene(64, 0, 0, 0, pos=64, seed=72),  # a stage's end
    Scene(256, 8, 1, 0, pos=300, everywhere=False, seed=73),  # the end of the model
    Scene(64, 2, 1, 1, set=True, seed=74),
    Scene(512, 4, 1, 1, pos=2077, live=465, seed=77),
    Scene(128, 7, 3, 0, pos=640, live=101, feature=True, tap=0.2, seed=78),
)


def cards() -> list[torch.device]:
    n = torch.cuda.device_count()
    return [torch.device("cuda", r if n >= 4 else 0) for r in range(4)]


def meet(devices: list[torch.device]) -> None:
    """The first copy between two cards makes torch open their memory to each other."""
    for a in set(devices):
        for b in set(devices) - {a}:
            torch.zeros(1, device=a).to(b)


def load(lib: Library) -> None:
    for d in set(cards()):
        lib.load(d)


def grid(s: Scene, devices: list[torch.device]) -> int:
    """Four launches at once on one card must all find room."""
    return 20 if len(set(devices)) == 1 and s.own > 20 else 0


def slow(stream: torch.cuda.Stream) -> None:
    """Some tens of milliseconds of work in a card's queue."""
    with torch.cuda.stream(stream):
        a = torch.full((2048, 2048), 1e-3, device=stream.device)
        for _ in range(40):
            a = (a @ a).clamp(max=1e-3)


def board(lib: Library, pool: Pool, s: Scene, streams: list[torch.cuda.Stream]) -> tuple[Board, Truth]:
    g = given(pool, s, streams[0].device)
    return Board(lib, s, g, streams), Truth(s, g)


def run(lib: Library, pool: Pool, s: Scene, *, beside: bool, late: int | None = None) -> tuple[list[str], float, float]:
    """All four launches of a scene, one after another or beside each other. late: this card's part is whole only after some work in its queue, and its launch has one block only.

    What is wrong, the share of x that is not the truth rounded once, the largest error of a later query's weight."""
    devices = cards()
    streams = [torch.cuda.Stream(d) for d in devices] if beside else [torch.cuda.Stream(devices[0])] * 4
    b, t = board(lib, pool, s, streams)
    if late is not None:
        part = b.sides[late]["part"]
        right = part.clone()
        part.fill_(1.0)
        torch.cuda.synchronize(part.device)
        slow(streams[late])
        with torch.cuda.stream(streams[late]):
            part.copy_(right)
    xs = []
    for r, side in enumerate(b.sides):
        b.launch(r, alone=not beside, grid=0 if not beside else 1 if r == late else grid(s, devices))
        if beside:
            with torch.cuda.stream(side.stream):  # what the next multiply would see
                xs.append(side["x"].clone())
    b.wait()
    return compare(b, t, xs or None), b.inexact, b.later_off


def gives_up(lib: Library, pool: Pool) -> list[str]:
    """Card 2 never comes. The others must end by themselves, say who was missing, and leave everything alone."""
    s, devices = Scene(64, 1, 1), cards()
    b = Board(lib, s, given(pool, s, devices[0]), [torch.cuda.Stream(d) for d in devices], limit=20_000_000)
    for r in (0, 1, 3):
        b.launch(r)
    b.wait()
    wrong = []
    for r in (0, 1, 3):
        if (word := int(b.sides[r].late[0])) != (1 << 2 | 1 << 4):
            wrong.append(f"card {r} says {word:#x}")
    for r, side in enumerate(b.sides):
        if not side.buffers["x"].untouched:
            wrong.append(f"card {r}: x was written")
    return wrong


def replayed(lib: Library, pool: Pool, s: Scene, times: int) -> list[str]:
    """Recorded once on every card, played `times` times on two sets of rows in turn; x must be the same bits as the first time for each set."""
    devices = cards()
    first_set = given(pool, s, devices[0])
    second = given(pool, replace(s, seed=s.seed + 500), devices[0])
    sets = [first_set, replace(second, taps=first_set.taps, queries=first_set.queries, norms=first_set.norms, later=first_set.later)]
    streams = [torch.cuda.Stream(d) for d in devices]
    b = Board(lib, s, sets[0], streams)
    graphs = []
    for r, side in enumerate(b.sides):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=side.stream):
            b.launch(r, grid=grid(s, devices))
        graphs.append(graph)
    wrong, first = [], {}
    for k in range(times):
        b.fill(sets[k % 2], step=k + 1)
        for side, graph in zip(b.sides, graphs, strict=True):
            with torch.cuda.stream(side.stream):
                graph.replay()
        b.wait()
        if k < 2:
            wrong += [f"replay {k}: {w}" for w in compare(b, Truth(s, sets[k]))]
            first[k] = [side["x"].clone() for side in b.sides]
        elif not all(torch.equal(side["x"], x) for side, x in zip(b.sides, first[k % 2], strict=True)):
            wrong.append(f"replay {k}: x is not that of replay {k % 2}")
        if any(int(side.late[0]) for side in b.sides):
            wrong.append(f"replay {k}: a wait ran out")
        if wrong:
            break
    return wrong


def whole_model(lib: Library, pool: Pool, rows: int, cuts: tuple[int, ...]) -> list[str]:
    """All 97 launches one behind the other as schedule.py has them, the state of each from the ones before. At a cut (a layer) the state passes through a landing set.

    Every launch gets new parts and constants; what it leaves is compared with the truth for exactly the state it started from.
    """
    devices = cards()
    plan, bare = launches(), Scene(rows, pos=rows)
    g = given(pool, bare, devices[0])
    turn = torch.Generator().manual_seed(5)
    q = {(n.number, i): int(torch.randint(len(pool.query), (1,), generator=turn)) for n in plan for i in range(n.queries)}
    d, state, streams = devices[0], None, [torch.cuda.Stream(x) for x in devices]
    for n in plan:
        cut = n.layer in cuts and not n.experts
        for landing in (False, True) if cut else (False,):
            mix = not cut or landing
            s = Scene(rows, n.done if mix else 0, n.queries if mix else 0, len(n.later) if mix else 0, pos=rows, from_=TOKENS if n.number == 0 else LANDING if landing else 0, set=n.set,
                      block=n.completes and mix, feature=n.feature is not None and mix, tap=(0.1 * n.feature + 0.05 if n.feature is not None else 0.0) if landing or n.feature is not None and mix else None,
                      tap_first=n.feature == 0 and mix, everywhere=n.layer < 48, seed=2000 + 2 * n.number + landing)
            new = given(pool, s, d, BLOCKS)
            half = landing
            g = Given(parts=new.parts, history=new.history, taps=new.taps, norms=new.norms, token=new.token, table=new.table,
                      partial=(state["partial"].half() if half else state["partial"]) if state else new.partial,
                      blocks=state["blocks"] if state else new.blocks, feature_sum=(state["feature_sum"].half() if half else state["feature_sum"]) if state else new.feature_sum,
                      queries=torch.stack([pool.query[q[n.number, i]] for i in range(n.queries)]).to(d) if mix else new.queries,
                      later=torch.stack([pool.query[q[k]] for k in n.later]).to(d) if mix and n.later else new.later)
            b = Board(lib, s, g, streams, number=n.number)
            for r, side in enumerate(b.sides):
                a, mine = b.args[r], slice(s.own * r, s.own * (r + 1))
                if state:
                    side["ahead"].copy_(state["ahead"][:, mine])  # what the earlier launches made, not the truth
                if mix:
                    a.place[: len(n.place)], a.next_place[: len(n.later)] = n.place, n.later_place
            torch.cuda.synchronize()
            before = [side["ahead"].clone() for side in b.sides]
            for r in range(CARDS):
                b.launch(r, grid=grid(s, devices))
            b.wait()
            t = Truth(s, g)
            after = torch.cat([side["ahead"].to(d) for side in b.sides], dim=1)
            for r, side in enumerate(b.sides):  # compare() looks for the later queries' rows at its own places
                old = side["ahead"].clone()
                side["ahead"].view(torch.uint8).fill_(0x7F)
                for i in range(s.next):
                    side["ahead"][s.next_place[i]] = old[n.later_place[i]]
                for p in set(range(6)) - set(n.later_place if mix else ()):
                    if not torch.equal(old[p].view(torch.int32), before[r][p].view(torch.int32)):
                        return [f"launch {n.number}: card {r} wrote place {p} of `ahead`"]
            if wrong := compare(b, t):
                return [f"launch {n.number} (layer {n.layer}, {'experts' if n.experts else 'attention'}, {s}): {w}" for w in wrong]
            blocks = torch.cat([side["blocks"].to(d) for side in b.sides], dim=1)[:BLOCKS]
            if s.block:
                blocks[s.done] = torch.cat([side["block"].to(d) for side in b.sides])
            sums = state["feature_sum"] if state else torch.zeros(rows, H, device=d)
            if s.tap is not None:
                sums = torch.cat([side["feature_sum"].to(d) for side in b.sides])
            state = {"partial": torch.cat([side["partial"].to(d) for side in b.sides]), "blocks": blocks, "ahead": after, "feature_sum": sums}
    return []


def everything(lib: Library, pool: Pool, times: int) -> int:
    bad = 0
    load(lib)
    for beside in (False, True):
        for s in LARGE + SMALL:
            began = time.monotonic()
            wrong, inexact, later_off = run(lib, pool, s, beside=beside)
            bad += bool(wrong)
            print(f"{'beside each other' if beside else 'one after another'}  {s}: {'; '.join(wrong) if wrong else 'right'}  ({inexact:.2%} of x one step off, later weights {later_off:.0e}, "
                  f"{time.monotonic() - began:.1f} s)", flush=True)
            torch.cuda.empty_cache()
    for late in range(4):
        wrong = run(lib, pool, Scene(1024, 2, 1, pos=50, block=True, seed=80 + late), beside=True, late=late)[0]
        bad += bool(wrong)
        print(f"card {late} late: {'; '.join(wrong) or 'right'}", flush=True)
    for name, wrong in (("a card that never comes", gives_up(lib, pool)), (f"recorded, {times} times", replayed(lib, pool, Scene(1024, 2, 1, pos=9), times)),
                        ("97 launches in a row, cut before layers 16 and 30", whole_model(lib, pool, 256, (16, 30))), ("the same, cut before layers 17 and 34", whole_model(lib, pool, 64, (17, 34)))):
        bad += bool(wrong)
        print(f"{name}: {'; '.join(wrong) or 'right'}", flush=True)
    print(f"most card memory {torch.cuda.max_memory_allocated() / 1e9:.2f} GB", flush=True)
    return bad


# ---- pytest

def rows() -> Pool:
    path = CASES / "read_move/rows2.safetensors"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        collect(GOLDEN, PACKS, path)
    return Pool.load(path)


def ready() -> None:
    torch.cuda.set_per_process_memory_fraction(2.4 / 24)  # a place of 3 GB on the 3090
    meet(cards())


def test_right() -> None:
    ready()
    assert everything(Library(built("inkling2_read_move")), rows(), 50) == 0


def faults(lib: Library, pool: Pool) -> list[str]:
    """The shortest list of scenes in which every fault of SPOILED shows."""
    load(lib)
    wrong = run(lib, pool, Scene(1024, 2, 3, 0, pos=50, live=1000, feature=True), beside=True)[0]
    for late in (0, 2):
        wrong += run(lib, pool, Scene(1024, 2, 1, 1, pos=50, block=True, seed=80 + late), beside=True, late=late)[0]
    return wrong


def test_sees_every_fault() -> None:
    ready()
    pool = rows()
    assert faults(Library(built("inkling2_read_move", "FEW")), pool) == []
    for fault, words in SPOILED.items():
        said = faults(Library(built("inkling2_read_move", "FEW", f"BREAK={fault}")), pool)
        print(fault, words, "->", said[:3])
        assert said, f"the test does not see: {words}"


if __name__ == "__main__":
    meet(cards())
    print(f"{torch.cuda.get_device_name(0)}, {torch.cuda.device_count()} cards, {H} channels", flush=True)
    failed = everything(Library(built("inkling2_read_move")), Pool.load(Path(sys.argv[1])) if len(sys.argv) > 1 else rows(), 2000)
    print("READ_MOVE: ALL RIGHT" if failed == 0 else f"READ_MOVE: {failed} SCENES WRONG")
    sys.exit(failed != 0)
