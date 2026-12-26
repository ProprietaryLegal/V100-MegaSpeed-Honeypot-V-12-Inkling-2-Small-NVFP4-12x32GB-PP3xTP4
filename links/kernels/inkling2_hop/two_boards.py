# SPDX-License-Identifier: Apache-2.0
"""May board X write straight into board Y's memory, and what does it save? Eight cards of two boards under one PCIe switch: devices 0 to 3 send, 4 to 7 take, each to its partner.

    python two_boards.py LIB [--rounds 10000] [--times 40] [--seconds 60]

Behind two root ports of this machine one card's writes into another's memory were lost now and then, without an error (plan/traps.md 22). So: hand-over after hand-over of eight whole rows by the
real kernels, every 32-bit word another one than in the round before, all of them compared on the taking card, while other copies run over the same wires. Then the times of `send` and `take`, through
the machine's memory and straight, in turns, for the state that board B hands to board C.
"""
from __future__ import annotations

import argparse
import time
from dataclasses import dataclass
from pathlib import Path
from statistics import median

import torch
from hop import CARDS, ROWS, Library, Send
from hop_check import LONG, Card, Edge, aligned, begin, fill

from models.inkling2.engine.cards import reach
from models.inkling2.round.edges import border

FROM_A, FROM_B = border(17), border(33)  # what board B is given, and what it hands on
STEP = 0x2545F491  # added to every word from round to round: odd, so 2^32 rounds pass before a word is what it was
FEW = 4  # rounds under way at once; there are eight places
NOISE = 64 << 20  # bytes of a copy beside the rounds


@dataclass
class Told:
    """What one taking card compares with: the first round's words, brought on by STEP each round, and how many were wrong."""

    card: Card
    want: dict[str, torch.Tensor]
    wrong: torch.Tensor

    @classmethod
    def of(cls, card: Card, sender: Card) -> Told:
        return cls(card, {name: t.clone().to(card.device).view(torch.int32) for name, t in sender.named().items() if name in ("x", "partial", "blocks", "features", "scores")},
                   torch.zeros(1, dtype=torch.int64, device=card.device))

    def compare(self) -> None:
        asks, done, taps = FROM_B
        parts = {"x": asks, "blocks": done, "features": taps}
        for name, want in self.want.items():
            got, n = self.card.named()[name].view(torch.int32), parts.get(name)
            self.wrong += (got[:n] != want[:n]).count_nonzero()


class Noise:
    """Copies from the machine's memory into a card, one behind the other, in a queue of their own: what a chunk of reading does beside the rounds."""

    def __init__(self, devices: list[torch.device]) -> None:
        self.host = torch.empty(NOISE, dtype=torch.uint8).pin_memory()
        self.to = [(torch.cuda.Stream(d), torch.empty(NOISE, dtype=torch.uint8, device=d)) for d in devices]
        self.copies = 0

    def go_on(self) -> None:
        for queue, room in self.to:
            if queue.query():
                with torch.cuda.stream(queue):
                    room.copy_(self.host, non_blocking=True)
                self.copies += 1


def right(lib: Library, x: list[torch.device], y: list[torch.device], rounds: int, seconds: float) -> int:
    e, noise, t0 = Edge(lib, x, y, FROM_B, True, FROM_A), Noise([*x, *y]), time.monotonic()
    for k in e.a:
        fill(k, 1), begin(k, 0, 1, 1000, ROWS)
    told = [Told.of(k, e.a[0]) for k in e.b]
    for d in (*x, *y):
        torch.cuda.synchronize(d)
    n = 0
    while n < rounds and time.monotonic() - t0 < seconds:
        for _ in range(FEW):
            n += 1
            for k in e.a:
                with torch.cuda.stream(k.queue):
                    k.round[0] += 1
                    for name in told[0].want:
                        k.named()[name].view(torch.int32).add_(STEP)
            for t in told:
                with torch.cuda.stream(t.card.queue):
                    for want in t.want.values():
                        want.add_(STEP)
            e.send(), e.take(limit=LONG)
            for t in told:
                with torch.cuda.stream(t.card.queue):
                    t.compare()
        noise.go_on()
        e.wait()  # before a place is written over that somebody may still read
        if n % (FEW * 64) == 0 and any(int(t.wrong) or int(t.card.status) for t in told):
            break
    wrong, late = sum(int(t.wrong) for t in told), [f"card {t.card.number}: {int(t.card.status) & 0xFFFFFFFF:08x}" for t in told if int(t.card.status)]
    print(f"straight into the partner's memory: {n} rounds of {ROWS} rows in {time.monotonic() - t0:.1f} s, {noise.copies} copies of {NOISE >> 20} MB beside them: {wrong} words wrong"
          + (f", waited in vain: {late}" if late else ""), flush=True)
    return int(wrong > 0 or bool(late) or n < rounds)


def own(e: Edge) -> None:
    """Board B's `send`: what it has made itself."""
    for r, k in enumerate(e.a):
        k.call(e.lib, "send", Send(k.state(*FROM_B), r, *FROM_A[1:], k.count.data_ptr(), aligned(e.places[r])))


def times(lib: Library, x: list[torch.device], y: list[torch.device], laps: int) -> int:
    ways = {name: Edge(lib, x, y, FROM_B, direct, FROM_A) for name, direct in (("through the machine", False), ("straight", True))}
    spent: dict[tuple[str, int], tuple[list[float], list[float]]] = {(name, live): ([], []) for live in range(4) for name in ways}
    step, warm = 0, 3
    for live in range(4):
        for lap in range(laps + warm):
            step += 1
            for name in ways if lap % 2 else reversed(ways):
                e, clocks = ways[name], {}
                for k in (*e.a, *e.b):
                    begin(k, step, 1, 1000, live)
                e.send(), e.wait()  # what board B has only been given, and its own once, so that no launch below is the first thing its card does after a pause
                for what, cards, launch in (("send", e.a, lambda e=e: own(e)), ("take", e.b, e.take)):
                    ends = []
                    for k in cards:
                        torch.cuda.default_stream(k.device).synchronize()
                        ends.append((torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)))
                    for k, (first, _) in zip(cards, ends):
                        k.queue.record_event(first)
                    launch()
                    for k, (_, last) in zip(cards, ends):
                        k.queue.record_event(last)
                    for k in cards:
                        k.queue.synchronize()
                    clocks[what] = max(first.elapsed_time(last) for first, last in ends) * 1000
                if lap >= warm:
                    spent[name, live][0].append(clocks["send"]), spent[name, live][1].append(clocks["take"])
        for name in ways:
            send, take = spent[name, live]
            print(f"{live} rows, {name:20s} send {median(send):6.1f} us ({min(send):.1f} to {max(send):.1f}), take {median(take):6.1f} ({min(take):.1f} to {max(take):.1f}), the slowest card of four", flush=True)
    late = [f"{name}, card {k.number}: {int(k.status) & 0xFFFFFFFF:08x}" for name, e in ways.items() for k in e.b if int(k.status)]
    if late:
        print(f"waited in vain: {late}", flush=True)
    return int(bool(late))


def main() -> int:
    ask = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ask.add_argument("lib", type=Path)
    ask.add_argument("--rounds", type=int, default=10000)
    ask.add_argument("--times", type=int, default=40)
    ask.add_argument("--seconds", type=float, default=60, help="for the rounds; fewer than asked for count as not right")
    ask.add_argument("--one", action="store_true", help="one device plays all eight cards: whether this program works, nothing else")
    args = ask.parse_args()
    if torch.cuda.device_count() != 8 and not args.one:
        raise SystemExit(f"NOT CHECKED: it takes the eight cards of two boards, here are {torch.cuda.device_count()}")
    devices = [torch.device("cuda", 0 if args.one else i) for i in range(2 * CARDS)]
    reach(tuple(devices))
    lib = Library(args.lib)
    return right(lib, devices[:CARDS], devices[CARDS:], args.rounds, args.seconds) or times(lib, devices[:CARDS], devices[CARDS:], args.times)


if __name__ == "__main__":
    raise SystemExit(main())
