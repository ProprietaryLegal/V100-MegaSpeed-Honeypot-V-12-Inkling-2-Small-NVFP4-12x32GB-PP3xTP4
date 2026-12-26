# SPDX-License-Identifier: Apache-2.0
"""The out multiply on a whole board: four cards multiply at once, each writes its part into the three others over NVLink, each waits for the three and empties its mailbox.
Right: what a card received is what the sender kept. Then the time of a layer with and without the sending, on the card's own clock.

    python board.py [--one]     --one: four sets of buffers on one card, for the function
"""
from __future__ import annotations

import ctypes as c
import statistics
import sys

import torch

from dense import Library, Matrix
from models.inkling2.build import built

COLUMNS, K, ROWS, LAYERS, EMPTY = 4608, 1536, 8, 12, 0x7F7F
PACKETS, TICKS = ROWS * COLUMNS // 8, 300_000_000  # 0.2 s


class Card:
    def __init__(self, r: int, dev: torch.device, lib: Library, so: c.CDLL, bits: int) -> None:
        self.r, self.dev, self.so = r, dev, so
        g = torch.Generator(dev).manual_seed(100 + r)
        self.x = torch.randn(ROWS, K, device=dev, generator=g).half()
        w = (torch.randn(COLUMNS, K, device=dev, generator=g) * 0.02).bfloat16()
        self.matrix = [Matrix.of(lib, w.roll(i, 0), (COLUMNS, 0, 0), bits) for i in range(LAYERS)]
        self.part = torch.zeros(LAYERS, ROWS, COLUMNS, dtype=torch.float16, device=dev)
        self.mail = torch.full((2, 4, ROWS, COLUMNS), EMPTY, dtype=torch.int16, device=dev)  # two epochs, as the engine has them
        self.got = torch.zeros(LAYERS, 3, ROWS, COLUMNS, dtype=torch.int16, device=dev)
        self.late = torch.zeros(3, dtype=torch.int32, device=dev)
        self.big = torch.zeros(32 << 20, dtype=torch.uint8, device=dev)
        self.sink = torch.zeros(4, dtype=torch.int32, device=dev)

    def stream(self) -> c.c_void_p:
        return c.c_void_p(torch.cuda.current_stream(self.dev).cuda_stream)

    def ok(self, rc: int) -> None:
        if rc:
            raise RuntimeError(f"card {self.r}: CUDA error {rc}")

    def flush(self) -> None:
        self.ok(self.so.replay_eat(c.c_void_p(self.big.data_ptr()), 160, 10, 16, c.c_void_p(self.sink.data_ptr()), self.stream()))

    def send(self, i: int, cards: list[Card] | None) -> None:
        m = self.matrix[i]
        boxes = tuple(o.mail[i % 2, self.r] for o in cards) if cards else ()
        m.multiply(m.args((self.x,), self.part[i], card=self.r, boxes=boxes))

    def gather(self, i: int, keep: bool) -> None:
        from_ = (c.c_void_p * 3)(*[self.mail[i % 2, s].data_ptr() for s in range(4) if s != self.r])
        self.ok(self.so.replay_gather(from_, PACKETS, c.c_void_p(self.got[i].data_ptr() if keep else 0), c.c_void_p(self.late.data_ptr()), c.c_longlong(TICKS), self.stream()))


def record(cards: list[Card], mail: bool, keep: bool, work: bool = True) -> list[torch.cuda.CUDAGraph]:
    graphs = []
    for card in cards:
        g = torch.cuda.CUDAGraph()
        with torch.cuda.device(card.dev), torch.cuda.graph(g, stream=torch.cuda.Stream(card.dev)):
            for i in range(LAYERS):
                card.flush()
                if work:
                    card.send(i, cards if mail else None)
                if mail:
                    card.gather(i, keep)
        graphs.append(g)
    return graphs


def play(cards: list[Card], graphs: list[torch.cuda.CUDAGraph]) -> list[float]:
    marks = []
    for card, g in zip(cards, graphs):
        with torch.cuda.device(card.dev):
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record()
            g.replay()
            b.record()
            marks.append((a, b))
    for _, b in marks:
        b.synchronize()
    return [a.elapsed_time(b) * 1000 / LAYERS for a, b in marks]


def right(cards: list[Card]) -> list[str]:
    bad = [f"card {k.r} waited in vain: {k.late.tolist()}" for k in cards if int(k.late.sum())]
    for k in cards:
        if not bool((k.mail == EMPTY).all()):
            bad.append(f"card {k.r}: mailbox not empty again")
        for n, s in enumerate([s for s in range(4) if s != k.r]):
            if not torch.equal(k.got[:, n].cpu(), cards[s].part.view(torch.int16).cpu()):
                bad.append(f"card {k.r} did not get what card {s} kept")
        if len({cards[s].part[0].float().abs().sum().item() for s in range(4)}) != 4:
            bad.append("the four parts are not four different ones: the check would see nothing")
    return bad


def main() -> None:
    lib, so, one = Library(built("inkling2_dense")), c.CDLL(str(built("inkling2_dense_replay"))), "--one" in sys.argv
    devs = [torch.device("cuda", 0 if one else r) for r in range(4)]
    print(torch.cuda.get_device_name(), "one card for four" if one else "four cards")
    if not one:
        rc = so.replay_link(4)
        if rc:
            raise SystemExit(f"peer access: CUDA error {rc}")
    for bits in (16, 12):
        cards = [Card(r, d, lib, so, bits) for r, d in enumerate(devs)]
        if one:  # senders before receivers, a layer at a time
            for i in range(LAYERS):
                for k in cards:
                    k.send(i, cards)
                for k in cards:
                    k.gather(i, True)
            torch.cuda.synchronize()
            print(f"{bits} bits:", right(cards) or "right")
            continue
        checked = record(cards, mail=True, keep=True)
        for _ in range(5):
            play(cards, checked)
        said = right(cards)
        print(f"{bits} bits:", said or "right")
        if said:
            raise SystemExit(1)
        kinds = {"flush alone": record(cards, mail=False, keep=False, work=False), "multiply, nothing sent": record(cards, mail=False, keep=False), "multiply, send, wait for the three": record(cards, mail=True, keep=False)}
        times: dict[str, list[float]] = {k: [] for k in kinds}
        for n in range(33):
            for k, g in kinds.items():
                t = play(cards, g)
                if n > 2:
                    times[k].append(max(t))
        if any(int(k.late.sum()) for k in cards):
            raise SystemExit("a card waited in vain")
        zero = statistics.median(times["flush alone"])
        for k in list(kinds)[1:]:
            print(f"   {bits} bits, {k}: {statistics.median(times[k]) - zero:.2f} us a layer (the slowest card)")


if __name__ == "__main__":
    main()
