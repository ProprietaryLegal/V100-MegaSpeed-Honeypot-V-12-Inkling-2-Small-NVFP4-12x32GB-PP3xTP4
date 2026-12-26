# SPDX-License-Identifier: Apache-2.0
"""Rounds that die while a stage has them, on the four cards of a board: do all four stop in front of the same half, is nothing left behind, and how soon is the stage free again?

    python -m models.inkling2.round.deaths code --row 1016 --layers 0 17 --libs FOLDER --cards 0 1 2 3 --bits 8/9 --rows 1 2 3 --times 60 [--whole]

The stage is one graph a card with its local layers in lists of halves (engine/halves.py). A round of a chain is started, and at a moment thrown by dice the host writes that the next chain lives, as the
runner does when a verdict ends one. What has to come of it: no launch waits in vain; the four cards say alike how many rows are left, all or none; no letter lies anywhere; the next board gets the
killed round under its number and without a row; and a round of the next chain behind it leaves the same bits in every buffer, and hands on the same, as behind a round without a row. The first round of each kind is not disturbed and shows how long one takes; the others say how long behind the host's word
the last card had ended.
"""
from __future__ import annotations

import argparse
import random
import time
from pathlib import Path
from statistics import mean, median

import torch

from models.inkling2 import shape as s
from models.inkling2.engine.bits import DenseBits
from models.inkling2.engine.halves import KINDS
from models.inkling2.engine.writing import BITS, EMPTY
from models.inkling2.places import PACKS
from models.inkling2.round.edges import living
from models.inkling2.round.ends import end
from models.inkling2.round.graphs import Graphs
from models.inkling2.round.scene import Scene, scene
from models.inkling2.round.stages import digests, unlike
from models.inkling2.round.stand import SLOTS, Stand
from models.inkling2.round.story import ENDS_HERE, Record

CHAIN = 7
STRIPS = s.ROWS * 20  # hop.cu, struct Place: the strips; the head of 320 bytes; and, each on a line of 128 bytes, the strips' flags and the head's
HEAD_AT = STRIPS * 2304
FLAGS_AT = HEAD_AT + 384
WARM = 0.6  # seconds of work before a time counts


class Hand:
    """The host of one stage: it starts rounds and says which chain lives."""

    def __init__(self, stand: Stand, live: int) -> None:
        self.stand, self.live = stand, live
        self.graphs = Graphs(stand.steps)
        self.first = stand.true.pos
        assert stand.kernels.halves
        self.alive = stand.kernels.halves.alive

    def begin(self) -> None:
        self.stand.forget()
        self.stand.chat(CHAIN)

    def round(self, step: int, chain: int, live: int, kill: float | None = None) -> tuple[float, float]:
        """One round of that chain, which lives until so many seconds behind the start of its graphs. Seconds from the start, and from the host's word, until all four cards are done."""
        slot, tokens = self.stand.board.slot, self.stand.end.text.tokens
        self.alive[slot] = chain
        rows = range(self.first, self.first + live)
        self.stand.feed(Record(step, slot, self.first if live else 0, live, tuple(tokens[p] for p in rows), chain, 0, ENDS_HERE), rows)
        begin = time.perf_counter()
        self.graphs.start()
        said = begin
        if kill is not None:
            while (said := time.perf_counter()) < begin + kill:
                pass
            self.alive[slot] = chain + 1
        self.graphs.wait()
        done = time.perf_counter()
        self.stand.faults.look()
        return done - begin, done - said

    def left(self) -> tuple[list[int], list[str]]:
        """How many rows each card says live, and the letters that still lie there."""
        rounds = self.stand.board.rounds
        return [int(b.head[3]) for b in rounds], [f"{n} numbers in the {name} of card {r}" for r, b in enumerate(rounds) for name, box in (("mail", b.mail), ("part", b.part)) if (n := int((box.view(BITS) != EMPTY).sum()))]


def handed_on(stand: Stand, step: int) -> tuple[list[int], list[str]]:
    """How many rows each card's place says that this round has, and what is wrong with that: without rows only its head may have come."""
    road, rows, wrong = stand.hop.behind, [], []
    assert road
    for r, place in enumerate(road.kept(step)):
        if len(place) != FLAGS_AT + 128 * (STRIPS + 1):
            raise ValueError(f"a place of {len(place)} bytes is not the one of hop.cu that this test reads")
        head, flags = place[HEAD_AT : HEAD_AT + 16].view(torch.int32), place[FLAGS_AT:].view(torch.int32).view(-1, 32)[:, 0]
        rows.append(int(head[3]))
        if int(head[0]) != step or int(flags[-1]) != step:
            wrong.append(f"card {r} hands on round {int(head[0])} with the flag {int(flags[-1])}")
        if not rows[-1] and bool((flags[:-1] != -1).any() | (place[:HEAD_AT] != 0xFF).any()):
            wrong.append(f"card {r} hands on strips of a round without rows")
    return rows, wrong


def leaves(stand: Stand, step: int) -> dict[str, int]:
    """All that a round leaves, by name; of what the board has handed on only this round's own place, because in the one before lies what the killed round has said of itself."""
    road = stand.hop.behind
    assert road
    handed = {f"handed on by {r}": hash(bytes(t.numpy())) for r, t in enumerate(road.kept(step))}
    return {name: x for name, x in digests(stand).items() if not name.startswith("sent by ")} | handed


def deaths(stand: Stand, live: int, times: int, dice: random.Random) -> int:
    hand, wrong = Hand(stand, live), 0
    hand.begin()
    hand.round(1, CHAIN, 0)
    stand.chat(CHAIN)
    hand.round(2, CHAIN + 1, live)
    calm = leaves(stand, 2)
    warm, whole = time.monotonic() + WARM, []
    while time.monotonic() < warm:
        hand.begin()
        whole.append(hand.round(1, CHAIN, live)[0])
    lasts = median(whole)
    rest, stopped, through = list[tuple[float, float]](), 0, 0  # of the rounds that were stopped: how long behind the word, and how long it would have been
    for _ in range(times):
        hand.begin()
        kill = dice.uniform(-0.02, 1.05) * lasts
        _, behind = hand.round(1, CHAIN, live, max(kill, 0.0))
        rows, letters = hand.left()
        told, faults = handed_on(stand, 1)
        if len(set(rows)) != 1 or rows[0] not in (0, live) or told != rows or letters or faults:
            wrong += 1
            print(f"   killed after {kill * 1e6:.0f} us: the cards have {rows} rows and hand on {told}; {', '.join(letters + faults) or 'nothing else'}", flush=True)
        if rows[0]:
            through += 1
        else:
            stopped += 1
            rest.append((behind, lasts - kill))
        stand.chat(CHAIN)
        hand.round(2, CHAIN + 1, live)
        if other := unlike(calm, leaves(stand, 2)):
            wrong += 1
            print(f"   killed after {kill * 1e6:.0f} us: the round behind it leaves other bits in {len(other)} buffers: {', '.join(other[:6])}", flush=True)
    print(f"{live} rows: a round lasts {lasts * 1e6:.0f} us by the host's clock; of {times} killed ones {stopped} were stopped, {through} had gone too far; {wrong} things wrong", flush=True)
    if rest:
        ends_, saved = sorted(a for a, _ in rest), [b - a for a, b in rest]
        print(f"   the board is free {median(ends_) * 1e6:.0f} us behind the host's word (nine of ten within {ends_[len(ends_) * 9 // 10] * 1e6:.0f}); {mean(saved) * 1e6:.0f} us saved a killed round", flush=True)
    return wrong


def main() -> int:
    ask = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ask.add_argument("text", help="chat, code, opinion, or a file made by scene.py")
    ask.add_argument("--row", type=int, default=0)
    ask.add_argument("--layers", type=int, nargs=2, default=[0, 6])
    ask.add_argument("--libs", type=Path, required=True)
    ask.add_argument("--cards", type=int, nargs=4, default=[0, 1, 2, 3])
    ask.add_argument("--bits", type=DenseBits.of, default=DenseBits.all(11))
    ask.add_argument("--rows", type=int, nargs="+", default=[1, 2, 3])
    ask.add_argument("--times", type=int, default=60)
    ask.add_argument("--whole", action="store_true", help="all 384 experts of every layer")
    ask.add_argument("--pack", type=Path, default=PACKS)
    args = ask.parse_args()
    torch.set_grad_enabled(False)
    true = Scene.load(Path(args.text)) if Path(args.text).is_file() else scene(args.text, args.row, *args.layers)
    stand = Stand(args.pack, args.libs, true, tuple(torch.device("cuda", d) for d in args.cards), end(true.text, true.pos), bits=args.bits, whole_experts=args.whole, lists=KINDS)
    if stand.tail or not stand.kernels.halves:
        raise SystemExit("on the last stage no round of a dead chain begins")
    alive = stand.hop.alive  # in the second stage the first launch asks for them too, as in house/recorded.py
    stand.kernels.halves.alive = living(SLOTS) if alive is None else alive
    stand.warm()
    dice = random.Random(1226)
    wrong = sum(deaths(stand, live, args.times, dice) for live in args.rows)
    print("right" if not wrong else f"{wrong} things WRONG")
    return 1 if wrong else 0


if __name__ == "__main__":
    raise SystemExit(main())
