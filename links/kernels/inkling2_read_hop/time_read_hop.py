# SPDX-License-Identifier: Apache-2.0
"""What a hand-off of read_hop.cpp costs between real cards, and what it costs the kernels beside it. A measurement, not part of the engine; random bytes.

    python time_read_hop.py LIBRARY by-host 0-4 1-5 2-6 3-7        all pairs at once, sender-receiver; devices as CUDA counts them
    python time_read_hop.py LIBRARY direct 0-1

First every byte of twelve chunks between each pair (the test's `travel`), then the times. A time runs from the word that lets all senders go to the last byte in the last
landing set, on the host's clock; everything is enqueued before.
"""
from __future__ import annotations

import ctypes
import statistics
import sys
import time
from pathlib import Path

import torch
from read_hop import PAGE, Hop
from travel import MIB, travel

ROW = 4608
STATE = 1024 * ROW * 2  # bytes a card has of one state of a chunk of 4,096 rows


class Gate:
    """One word in host memory for which streams wait."""

    def __init__(self) -> None:
        self.word = torch.zeros(PAGE // 4, dtype=torch.int32).pin_memory()
        self.turn = 0
        self.cuda = ctypes.CDLL("libcuda.so.1")

    def shut(self, streams: list[torch.cuda.Stream]) -> None:
        self.turn += 1
        for s in streams:
            with torch.cuda.device(s.device):
                rc = self.cuda.cuStreamWaitValue32_v2(ctypes.c_void_p(s.cuda_stream), ctypes.c_uint64(self.word.data_ptr()), ctypes.c_uint32(self.turn), ctypes.c_uint(0))
            if rc:
                raise RuntimeError(f"cuStreamWaitValue32 returned {rc}")

    def open(self) -> float:
        self.word[0] = self.turn
        return time.perf_counter()


class Pair:
    def __init__(self, lib: Path, source: int, target: int, *, direct: bool, messages: int, piece: int, ring: int) -> None:
        a, b = torch.device("cuda", source), torch.device("cuda", target)
        self.state = torch.randint(-(2**31), 2**31 - 1, (STATE // 4,), dtype=torch.int32, device=a)
        self.landing = torch.zeros(messages * STATE // 4, dtype=torch.int32, device=b)
        self.messages, self.chunk = messages, 0
        self.sender, self.receiver = torch.cuda.Stream(a), torch.cuda.Stream(b)
        self.hop = Hop(lib, a, self.landing, messages, piece, 0 if direct else ring)

    def send(self) -> None:
        for m in range(self.messages):
            self.hop.send(self.state, m * STATE, self.sender)
        self.hop.landed(self.chunk, self.receiver)
        self.hop.emptied(self.chunk, self.receiver)
        self.chunk += 1


def rate(pairs: list[Pair], gate: Gate, rounds: int) -> float:
    """Seconds for one chunk of every pair at once, median."""
    out = []
    for _ in range(rounds + 1):
        gate.shut([p.sender for p in pairs])
        for p in pairs:
            p.send()
        began = gate.open()
        for p in pairs:
            p.receiver.synchronize()
        out.append(time.perf_counter() - began)
    if any(not torch.equal(p.landing[-(STATE // 4) :].cpu(), p.state.cpu()) for p in pairs):
        raise RuntimeError("the last message is not what was sent")
    return statistics.median(out[1:])


class Work:
    """A kernel bound by card memory, over and over, timed by the card."""

    def __init__(self, device: int) -> None:
        d = torch.device("cuda", device)
        self.a, self.b, self.stream = torch.ones(64 * MIB, device=d), torch.ones(64 * MIB, device=d), torch.cuda.Stream(d)
        self.begin, self.end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)

    def start(self, times: int) -> None:
        with torch.cuda.stream(self.stream):
            self.begin.record()
            for _ in range(times):
                self.b.add_(self.a)
            self.end.record()

    def ms(self, times: int) -> float:
        self.end.synchronize()
        return self.begin.elapsed_time(self.end) / times


def main() -> None:
    lib, direct, names = Path(sys.argv[1]).resolve(), sys.argv[2] == "direct", sys.argv[3:]
    pairs = [tuple(int(x) for x in n.split("-")) for n in names]
    print(f"{torch.cuda.get_device_name(0)}, {torch.cuda.device_count()} cards, {'direct' if direct else 'by host'}, pairs {' '.join(names)}", flush=True)
    for a, b in pairs:
        for late in ("nobody", "sender", "receiver"):
            if wrong := travel(lib, torch.device("cuda", a), torch.device("cuda", b), direct=direct, chunks=12, late=late):
                sys.exit(f"HOP {a}-{b}, late {late}: WRONG {wrong}")
    print("every byte of 36 chunks right on every pair", flush=True)
    gate = Gate()

    def made(piece: int, ring: int, messages: int = 1) -> list[Pair]:
        return [Pair(lib, a, b, direct=direct, messages=messages, piece=piece, ring=ring) for a, b in pairs]

    def say(words: str, seconds: float, messages: int) -> None:
        size = STATE * messages
        print(f"{words:<62} {seconds * 1e3:7.3f} ms   {size / seconds / 1e9:5.2f} GB/s a pair   {size * len(pairs) / seconds / 1e9:6.2f} GB/s in all", flush=True)

    for piece, ring in ((MIB // 2, 4 * MIB), (MIB, 4 * MIB), (MIB, 8 * MIB), (2 * MIB, 8 * MIB), (2 * MIB, 16 * MIB), (4 * MIB, 16 * MIB)):
        for messages in (1, 4):
            now = made(piece, ring, messages)
            say(f"{messages} x 9.44 MB a card, pieces {piece / MIB:g} MB" + ("" if direct else f", ring {ring // MIB} MB"), rate(now, gate, 7), messages)
            for p in now:
                p.hop.close()
    # The cost for the kernels beside it.
    now, cards = made(MIB, 8 * MIB, 4), sorted({x for p in pairs for x in p})
    work = {c: Work(c) for c in cards}
    for w in work.values():
        w.start(3)
    alone = {}
    for c, w in work.items():
        w.start(60)
        alone[c] = w.ms(60)
    turns, times = 4, 150
    began = []
    for p in now:
        for _ in range(turns):
            p.send()
    for w in work.values():
        w.start(times)
    for c, w in work.items():
        began.append(f"card {c}: {alone[c]:.4f} -> {w.ms(times):.4f} ms")
    for p in now:
        p.receiver.synchronize()
    print(f"a kernel bound by card memory (805 MB) alone and beside {turns * 4} x 9.44 MB a card: " + "; ".join(began), flush=True)
    for p in now:
        p.hop.close()
    print("HOP: right")


if __name__ == "__main__":
    main()
