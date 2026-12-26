# SPDX-License-Identifier: Apache-2.0
"""A whole block of the drafter on one card, old kernels against new: every launch of ending.py from "D begin" to "D steps" as one recorded graph, with real weights, rows and keys, the versions in
turn, there and back.

    python -m drafting.kernels.inkling2_draft.replay --libs OLD NEW [--behind 5120 130000] [--times 30] [--keep FILE]

The three other cards of the board are played: they say what this card says, at once. A kernel tells each card of a board its part under its own number; here the four rooms are one, each neighbour's
begins a part further on, so what is told to a neighbour comes back under the neighbour's number. The layers of before had a launch for every product: their neighbours' parts are copies, made by a
launch that is counted apart (replay.cu).
So the guesses mean nothing, but every version has to make the same ones, and the times are those of one card that has only its own work and never waits for a wire. The table comes from graphs with a
mark behind every launch, the totals from graphs with two marks. A version is a folder of libraries, or NAME=FOLDER; --bits gives each its bits of a weight. Kernels whose structs were others come with
the ending.py that filled them: NAME=FOLDER@TREE.
"""
from __future__ import annotations

import argparse
import ctypes as c
import importlib.util
import inspect
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from statistics import median
from types import ModuleType, SimpleNamespace

import torch

from drafting.kernels.inkling2_draft import cases, ending
from models.inkling2 import shape as s
from models.inkling2.build import built
from models.inkling2.engine import slots
from models.inkling2.engine.record import Clock, Recorded, on
from models.inkling2.places import PACKS

EMPTY = 0x7F7F
LIMIT = 2_000_000_000  # ticks: more than a second
WARM = 3  # laps that are not counted
ROWS = 3  # that wait before the block: what a chain usually leaves
PART, WORDS = s.ROWS * s.HIDDEN * 2, 1024 * 16  # bytes of what one card says: its part of a product (layers.cu: Room.mail), its words in an exchange (wire.cuh: Box.word)
SURE = 0.01  # the same guesses may differ so much in their sureness when a kernel adds in another order


def as_bytes(value: c.Structure) -> torch.Tensor:
    return torch.frombuffer(bytearray(bytes(value)), dtype=torch.uint8)


def ending_of(tree: str) -> ModuleType:
    """The ending.py of another tree."""
    if not tree:
        return ending
    spec = importlib.util.spec_from_file_location(f"ending_{abs(hash(tree))}", Path(tree) / "drafting/kernels/inkling2_draft/ending.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class Version:
    """One folder's kernels with weights, rooms and a conversation of their own."""

    def __init__(self, name: str, libs: Path, e: ModuleType, bits: int, behind: int, case: cases.Case, embed: list[int], token: int, others: c.CDLL, device: torch.device) -> None:
        self.name, self.device = name, device
        self.queue = torch.cuda.Stream(device)
        self.seat = e.Seats.new(1, -(-(behind + 64) // 4096) * 4096, device)
        self.pinned = e.Pinned.new(1)
        mails = tuple(torch.full((2, 4, s.ROWS, s.HIDDEN), EMPTY, dtype=torch.int16, device=device) for _ in range(s.CARDS))
        part = torch.full((s.ROWS, s.HIDDEN), EMPTY, dtype=torch.int16, device=device)
        self.status = torch.zeros(64, dtype=torch.int32, device=device)
        by_product = (mails, (part,)) if "mails" in inspect.signature(e.Ending.__init__).parameters else ()  # the layers before layers.cu: eight launches each
        self.end = e.Ending(libs, PACKS, (device,), (self.seat,), self.pinned, tuple(embed), *by_product, (self.status,), LIMIT, bits, bits)
        mine, self.one = self.end.cards[0], not by_product
        self.end.cards += [SimpleNamespace(box=mine.box[r * WORDS :], layers_room=mine.layers_room[r * PART :] if self.one else None) for r in range(1, s.CARDS)]
        self._talk(case, behind)

        def neighbours(epoch: int) -> None:
            code = others.inkling2_draft_replay_parts(c.c_void_p(part.data_ptr()), c.c_void_p(mails[0][epoch].data_ptr()), 0, c.c_void_p(torch.cuda.current_stream(device).cuda_stream))
            if code:
                raise RuntimeError(f"the neighbours' parts: CUDA error {code}")

        self.launches = []
        for what, launch in self.end.launches(0, e.Before(None, None, None, None))[2:]:
            if what.endswith((" join", " join2")):
                self.launches.append(("(the neighbours)", lambda epoch=int(what.endswith("2")): neighbours(epoch)))
            self.launches.append((what, launch))
        self._orders(behind, token)
        self._launch()
        self.clocks = [Clock(self.queue), Clock(self.queue)]
        self.graphs = [self._record(clock, marks) for clock, marks in zip(self.clocks, (True, False))]

    def _talk(self, case: cases.Case, behind: int) -> None:
        """The conversation: ROWS rows wait before a block at place `behind`; the memory holds the text's keys and values, over and over if it is longer than the text."""
        rows = len(case.keys[0][0])
        pick = torch.arange(behind - ROWS, behind) % rows
        self.seat.store.zero_()
        self.seat.store[0, :, :ROWS] = case.mixes[:, pick].to(self.device)
        for i, kv in enumerate(self.seat.kv):
            places = torch.arange(max(0, behind - s.REACH) if slots.places(kv) == s.RING else 0, behind - ROWS)
            for some in places.split(1 << 14):
                slots.write(kv[0], (some % slots.places(kv)).to(self.device), torch.stack([x[some % rows][:, : s.KEY_HEADS_CARD].transpose(0, 1) for x in case.keys[i]]).to(self.device))

    def _orders(self, behind: int, token: int) -> None:
        draft = self.end.draft

        def round_(first: int) -> c.Structure:
            return draft.struct("InkRound", step=1, slot=0, pos=behind, live=s.ROWS, token=[first, *[0] * 7], chain=1, first=0, after=-1, hosted=0)

        orders = draft.struct("InkDraft", enter=round_(0), block=round_(token), **{"from": behind - ROWS}, count=ROWS, last=ROWS - 1, pad=0)
        now = draft.struct("InkNow", chain=1, pos=behind, certain=token, count=0, guess=[0] * 8, temperature=1.0, top_p=1.0, min_p=0.0, top_k=0, seed=7, base=behind, pad=0)
        self.end.cards[0].orders[: c.sizeof(orders)].copy_(as_bytes(orders))
        self.seat.now[0].copy_(as_bytes(now))
        torch.cuda.synchronize(self.device)

    def _look(self) -> None:
        self.queue.synchronize()
        if self.status.any():
            missed = self.end.cards[0].layers_room[224:512].view(torch.int32).tolist() if self.one else []  # for what each block of the layers' launch has waited (layers.cu)
            raise RuntimeError(f"{self.name}: a wait in vain, {int(self.status[0]) & 0xFFFFFFFF:#x}; the blocks' step and word: " + " ".join(f"{x >> 4}.{x & 15}" for x in missed))

    def _launch(self) -> None:
        with on(self.queue):
            for _, launch in self.launches:
                launch()
        self._look()

    def _record(self, clock: Clock, marks: bool) -> Recorded:
        clock.prepare(len(self.launches) + 1 if marks else 2)

        def work() -> None:
            clock.mark("begin")
            for i, (what, launch) in enumerate(self.launches):
                launch()
                if marks or i == len(self.launches) - 1:
                    clock.mark(what)

        return Recorded(self.queue, work)

    def run(self, marks: bool) -> list[float]:
        self.graphs[not marks].start()
        self._look()
        return self.clocks[not marks].read()

    def said(self) -> tuple[list[int], list[float], list[int]]:
        """The guesses, how sure they are, and a digest of the rows behind the layers."""
        room = self.pinned.block[:80]
        state = self.end.cards[0].x.view(torch.int16).long().flatten()
        return room.view(torch.int32)[4:11].tolist(), room.view(torch.float32)[12:19].tolist(), [int((state * (torch.arange(len(state), device=self.device) * 0x9E3779B1 + 1)).sum())]


@dataclass
class Times:
    each: list[list[float]]
    whole: list[float]


def row_of(table: str, token: int, device: torch.device) -> tuple[torch.Tensor, int]:
    """One row of a quarter of the embedding, and the address at which the whole table would begin."""
    from safetensors import safe_open

    with safe_open(PACKS / table, "pt") as f:
        row = f.get_slice("table")[token : token + 1].to(device).contiguous()
    return row, row.data_ptr() - token * row.shape[1] * 2


def main() -> int:
    ask = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ask.add_argument("--libs", nargs="+", required=True)
    ask.add_argument("--bits", type=int, nargs="+", default=[11])
    ask.add_argument("--behind", type=int, nargs="+", default=[5120])
    ask.add_argument("--text", default="opinion")
    ask.add_argument("--times", type=int, default=30)
    ask.add_argument("--keep", type=Path)
    args = ask.parse_args()
    torch.set_grad_enabled(False)
    device = torch.device("cuda:0")
    others = c.CDLL(str(built("inkling2_draft_replay")))
    case = cases.load(args.text)
    token = case.blocks[-1].token
    rows = [row_of(f"embed.r{r}", token, device) for r in range(s.CARDS)]
    named = [spec.split("=", 1) if "=" in spec else (Path(spec).name, spec) for spec in args.libs]
    bits = args.bits * len(named) if len(args.bits) == 1 else args.bits
    kept, wrong = {}, 0
    for behind in args.behind:
        versions = [Version(name, Path(folder.partition("@")[0]), ending_of(folder.partition("@")[2]), b, behind, case, [at for _, at in rows], token, others, device)
                    for (name, folder), b in zip(named, bits, strict=True)]
        times = [Times([], []) for _ in versions]
        for lap in range(args.times + WARM):
            order = list(zip(versions, times))
            for v, t in order if lap % 2 else reversed(order):
                each, whole = v.run(True), v.run(False)
                if lap >= WARM:
                    t.each.append(each), t.whole.append(whole[0])
        print(f"{torch.cuda.get_device_name(device)}, {behind} places behind, {ROWS} rows wait; microseconds by the card's clock, medians of {args.times} laps in turn", flush=True)
        first = versions[0].said()
        for v, t, b in zip(versions, times, bits):
            line = [(what, median(x[i] for x in t.each)) for i, (what, _) in enumerate(v.launches)]
            played = sum(x for what, x in line if what.startswith("("))
            low, high = sorted(t.whole)[len(t.whole) // 4], sorted(t.whole)[-1 - len(t.whole) // 4]
            print(f"{v.name}: the block {median(t.whole):.1f} without marks ({low:.1f} to {high:.1f}), with marks {sum(x for _, x in line):.1f}; of that the played neighbours' parts {played:.1f}")
            print("   " + ", ".join(f"{what.removeprefix('D ')} {x:.1f}" for what, x in line if not what.startswith("(")))
            said = v.said()
            near = said[0] == first[0] and max(abs(x - y) for x, y in zip(said[1], first[1])) < SURE
            wrong += not near and b == bits[0] and v.one == versions[0].one  # with other weights other guesses are allowed
            print(f"   guesses {said[0]}, sure {[round(x, 4) for x in said[1]]}{'' if v is versions[0] else ', the same bits' if said == first else ', the same guesses' if near else ', OTHER GUESSES'}")
            if v is not versions[0]:
                off = sorted(new - old for old, new in zip(times[0].whole, t.whole))
                print(f"   NEW LESS OLD {median(off):+.1f} us, half of the laps between {off[len(off) // 4]:+.1f} and {off[-1 - len(off) // 4]:+.1f}")
            kept[f"{v.name} {behind}"] = {"names": [what for what, _ in v.launches], "each": t.each, "whole": t.whole, "said": said}
        del versions
        torch.cuda.empty_cache()
    if args.keep:
        args.keep.write_text(json.dumps(kept))
    return int(wrong > 0)


if __name__ == "__main__":
    raise SystemExit(main())
