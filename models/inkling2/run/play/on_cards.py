# SPDX-License-Identifier: Apache-2.0
"""The runner on real queues: recorded graphs of small kernels play the stages (cards.cu), and everything takes its time.

    $PY -m models.inkling2.run.play.on_cards WHAT... [--devices 0,0,0,0/0,0,0,0/0,0,0,0] [--nodes 130] [--scenes 40] [--by 10]

WHAT: `scenes` random turns, their words the truth's; `figure` from a verdict to the first kernel of the next start; `lines` the three time lines worked out by hand; `faults` a card
that falls silent is named and all queues come to their end. DEVICES: stage A's cards / stage B's / stage C's; a card may serve several stages.
Its libraries: models/inkling2/build.py --tests inkling2_run inkling2_run_cards."""
from __future__ import annotations

import argparse
import os
import statistics
import sys
import time
from collections.abc import Sequence

from models.inkling2.build import built
from models.inkling2.run.diary import Kind
from models.inkling2.run.plan import Pace, Plan, Table
from models.inkling2.run.play.cards import Real, Silent, Stand
from models.inkling2.run.play.clockwork import CHUNK, SceneTurn, Way
from models.inkling2.run.play.scenes import check, hurried, scene, truth
from models.inkling2.run.trust import Trust

ALL_RIGHT, ALL_WRONG, ONE_RIGHT = (1.0,) * 7, (0.0,) * 7, (1.0, *(0.0,) * 6)


def spread(us: Sequence[float]) -> str:
    x = sorted(us)
    return f"median {statistics.median(x):7.2f}, nine of ten under {x[len(x) * 9 // 10]:7.2f}, worst {x[-1]:8.2f} us ({len(x)})"


def scenes(stand: Stand, number: int, by: float) -> None:
    rounds = dead = words = 0
    t0 = time.monotonic()
    for k in range(number):
        plan, way, turns = hurried(*scene(k), by=by)
        plan = plan.with_(marks=None)  # a store of kept chats is played for the clock and the threads only; on cards the real one has tests of its own
        real = stand.play(plan, way, turns)
        try:
            check(plan, turns, real.played)
        except AssertionError as error:
            raise AssertionError(f"scene {k}: {error}") from error
        rounds += sum(e.kind == Kind.STARTED for e in real.played.log)
        dead += sum(e.kind == Kind.JUDGED and not e.size and not e.live for e in real.played.log)
        words += sum(e.count for e in real.played.log if e.kind == Kind.SAID)
    print(f"scenes: {number} right; {rounds} rounds, {dead} of them dead or empty, {words} words, {time.monotonic() - t0:.0f} s", flush=True)


def plain(stage_ms: float, row_ms: float, pace: Pace, longest: int, draft_ms: float = 0.3, last_ms: float | None = None) -> Plan:
    stage = (0.0, *(stage_ms + row_ms * n for n in range(1, 9)))
    last = stage if last_ms is None else (0.0, *(last_ms + row_ms * n for n in range(1, 9)))
    return Plan(1, 1, longest, ((16, CHUNK),), Table((stage, stage, last), draft_ms, ((16, (1.0,) * 3),), (0.0,) * 3, Trust.as_it_says(), (pace,) * 4), 10.0)


def figure(stand: Stand) -> None:
    """Guesses that all fail and none sent ahead: every verdict ends a chain, stage A waits, and the next start follows at once. By the card's own clock where A and C are one card."""
    plan = plain(0.2, 0.1, Pace(1, 1, False, False, False, 0.5, 0.0, 0.0, 0), 1000)
    real = stand.play(plan, Way(0, 0, 0, (((100_000,) * 4,) * 2,) * 3, ALL_WRONG), [SceneTurn((3, 1, 4, 1, 5), 2718, 900)])
    check(plan, [SceneTurn((3, 1, 4, 1, 5), 2718, 900)], real.played)
    pairs, inside = [], []
    log = [e for e in real.played.log if e.kind in (Kind.JUDGED, Kind.STARTED)]
    for a, b in zip(log, log[1:]):
        if a.kind == Kind.JUDGED and not a.size and b.kind == Kind.STARTED and b.live:
            inside.append((b.at - a.at) / 1e3)
            pairs.append((int(real.begin[0][b.of]) - int(real.end[2][a.of])) / 1e3)
    if stand.cards[0].device == stand.cards[8].device:
        print(f"MEASURED verdict -> first kernel of the next start, card to card:  {spread(pairs)}", flush=True)
    print(f"MEASURED of it on the host, verdict read -> start written:          {spread(inside)}", flush=True)


def lines(stand: Stand, times: int) -> None:
    """tests/test_run.py works these out. Here: how far from them the starts and words really are, from the first word on."""
    def pace(least: float) -> Pace:
        return Pace(1, 2, False, False, False, least, 0.0, 0.0, 0)

    cases = [("all guesses wrong", plain(1, 1, pace(0.5), 64, 1.0), ALL_WRONG, 3, [0, 6, 12], [0, 6, 12]),
             ("all guesses right", plain(1, 1, pace(0.0), 64, 1.0), ALL_RIGHT, 9, [0, 2, 5, 8, 11], [0, 6, 11, 14, 17, 19]),
             ("a chain that breaks", plain(1, 1, pace(0.0), 64, 1.0, 1.5), ONE_RIGHT, 12, [0, 2, 5, 8, 11, 13], [0, 6.5, 11.5, 19.5])]
    for name, plan, often, longest, starts, words in cases:
        off_starts, off_words = [], []
        for k in range(times):
            real = stand.play(plan, Way(0, 0, 0, (((1_000_000,) * 4,) * 2,) * 3, often), [SceneTurn((3, 1, 4, 1, 5), 2718, longest)])
            zero = next(e.at for e in real.played.log if e.kind == Kind.JUDGED)
            for kind, wanted, off in ((Kind.STARTED, starts, off_starts), (Kind.SAID, words, off_words)):
                at = [(e.at - zero) / 1e6 for e in real.played.log if e.kind == kind][: len(wanted)]
                off.append(max(abs(a - b) for a, b in zip(at, wanted, strict=True)))
        print(f"MEASURED {name}: the farthest start is {statistics.median(off_starts):.3f} ms, the farthest word {statistics.median(off_words):.3f} ms from the time worked out by hand "
              f"(medians of {times}; worst {max(off_starts):.3f} and {max(off_words):.3f})", flush=True)


def faults(stand: Stand) -> None:
    plan, turns = plain(0.2, 0.1, Pace(2, 2, False, False, False, 0.0, 0.0, 0.0, 0), 500), [SceneTurn((3, 1, 4, 1, 5), 99, 400)]
    for silent, says in ((Silent(0, 1, 9), "card 1 of stage B (0x51200009"), (Silent(1, 3, 12), "card 3 of stage C (0x5120000c"),
                         (Silent(2, 0, 7), "a round has ended without a verdict (stage C, round 7)")):
        t0 = time.monotonic()
        real = stand.play(plan, Way(0, 0, 0, (((100_000,) * 4,) * 2,) * 3), turns, silent=silent, limit_us=300_000)
        words = [t for _, w in real.words for t in w.tokens]
        assert says in real.broken, real.broken
        assert words == truth(turns[0].prompt, turns[0].seed, 400, ())[: len(words)] and all(w.end is None for _, w in real.words)
        print(f"faults: {real.broken!r}; {len(words)} right words before it, all queues empty after {time.monotonic() - t0:.2f} s", flush=True)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", nargs="+", choices=("scenes", "figure", "lines", "faults"))
    p.add_argument("--devices", default="0,0,0,0/0,0,0,0/0,0,0,0")
    p.add_argument("--nodes", type=int, default=130)
    p.add_argument("--scenes", type=int, default=40)
    p.add_argument("--by", type=float, default=10.0)
    a = p.parse_args()
    os.environ["CUDA_DEVICE_MAX_CONNECTIONS"] = "32"
    stand = Stand(built("inkling2_run"), built("inkling2_run_cards"), [[int(d) for d in stage.split(",")] for stage in a.devices.split("/")], nodes=a.nodes)
    print(f"three stages on cards {a.devices}, a round is a graph of {a.nodes} kernels", flush=True)
    for what in a.what:
        if what == "scenes":
            scenes(stand, a.scenes, a.by)
        elif what == "figure":
            figure(stand)
        elif what == "lines":
            lines(stand, 20)
        else:
            faults(stand)
    print("done", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
