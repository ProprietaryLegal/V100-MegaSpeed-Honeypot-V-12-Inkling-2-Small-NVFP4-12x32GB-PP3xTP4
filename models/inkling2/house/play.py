# SPDX-License-Identifier: Apache-2.0
"""The whole product around stages that are only played (run/play/stages.h, carried by threads): start, socket, web server, end and faults without a card. Its model is the toy of
run/play/toy.h, which knows the words 0 to 499 and nothing of our tokens' meaning; scenes.py writes the same words a second time.

    python -m models.inkling2.house.play FOLDER --port 18062 [--round-ms 1.0] [--silent STAGE CARD ROUND] [--slow SECONDS] [--last-words SECONDS] [--first right|wrong] [--kept] [--longest 900]
        [--seats 4] [--at-once 3] [--brief 0]
"""
from __future__ import annotations

import argparse
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from models.inkling2.build import built
from models.inkling2.house.door import Door
from models.inkling2.house.first_words import FirstWords, Known
from models.inkling2.house.order import Order
from models.inkling2.house.run import Stages, run
from models.inkling2.places import HF
from models.inkling2.run.plan import Brief, Marks, Pace, Plan
from models.inkling2.run.play.cards import PainsC, Stand
from models.inkling2.run.play.clockwork import CHUNK, GUESSES, Keeping
from models.inkling2.run.play.on_cards import plain
from models.inkling2.run.play.scenes import truth
from models.inkling2.run.run import Threads

SEATS, AT_ONCE, ROWS = 4, 3, 64  # ROWS: of a chunk
WAITS_US = 1_000_000  # how long a played kernel waits for its flag
FIRST = (2, 7, 1, 8, 2, 8)


@contextmanager
def slowly(seconds: float) -> Iterator[None]:
    time.sleep(seconds)
    yield


def main() -> int:
    ask = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ask.add_argument("folder", type=Path)
    ask.add_argument("--port", type=int, required=True)
    ask.add_argument("--round-ms", type=float, default=1.0, help="of a stage, for one row")
    ask.add_argument("--silent", type=int, nargs=3, metavar=("STAGE", "CARD", "ROUND"), help="this card says nothing after its work on that round")
    ask.add_argument("--slow", type=float, default=0.0, help="seconds the first step of the start takes")
    ask.add_argument("--last-words", type=float, default=10.0)
    ask.add_argument("--longest", type=int, default=900, help="tokens of a chat")
    ask.add_argument("--seats", type=int, default=SEATS)
    ask.add_argument("--at-once", type=int, default=AT_ONCE)
    ask.add_argument("--brief", type=int, default=0, help="a prompt with at most so many new tokens goes through the stages in rounds")
    ask.add_argument("--kept", action="store_true", help="a played store of kept chats, with the product's own marks and memory for every seat")
    ask.add_argument("--first", choices=("right", "wrong"), help="what is known about the toy's first words: the truth, or one word of it changed")
    args = ask.parse_args()
    pace = Pace(first=1, later=2, full=False, hold=False, fill=True, least=0.1, cut=0.0, near=1.0, low=0)
    what: Plan = plain(args.round_ms, args.round_ms / 4, pace, args.longest).with_(seats=args.seats, at_once=args.at_once, chunks=((ROWS, CHUNK),), patience_s=5.0, marks=Marks() if args.kept else None,
                                                                                    brief=Brief(args.brief) if args.brief else None)

    def put_up(order: Order) -> Stages:
        order.up("nothing, slowly", slowly(args.slow))
        stand = Stand(built("inkling2_run"), built("inkling2_run_threads"), seats=args.seats, longest=args.longest)
        pains = []
        for card in stand.cards:
            p = PainsC(draft_ns=100_000, limit_us=WAITS_US)
            p.round_ns[:] = [int(ms * 1e6) for ms in what.table.round_ms[card.stage]]
            p.piece_ns[:] = [200_000] * len(p.piece_ns)
            p.often[:] = [-1.0] * GUESSES
            if args.silent and (card.stage, card.rail) == tuple(args.silent[:2]):
                p.silent = args.silent[2]
            pains.append(p)
        post, cards = stand.given(what, pains)
        keeper = order.up("played store of kept chats", stand.keeper(what, Keeping(row=ROWS, rows=args.seats * (args.longest // ROWS + 2)))) if args.kept else None
        first = None
        if args.first:
            known = [Known(word, frozenset({word})) for word in truth(FIRST, 0, 12, ())]
            if args.first == "wrong":
                known[-1] = Known(known[-1].text + 1, frozenset({known[-1].text + 1}))
            first = FirstWords(FIRST, 12, tuple(known))
        return Stages(stand.runner, what, post, cards, stand.calls, Threads(), first=first, keeper=keeper, now=stand.now())

    return run(Door(args.folder / "desk", "127.0.0.1", args.port, HF, "inkling-2-small", last_words=args.last_words), put_up)


if __name__ == "__main__":
    raise SystemExit(main())
