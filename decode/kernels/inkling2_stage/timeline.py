# SPDX-License-Identifier: Apache-2.0
"""A layer of writing played by a clock: which piece of which matrix every reading warp has on its way, when it can be multiplied, and when the memory stands still.

    python timeline.py                 the table of designs, one to three rows, boards P and X
    python timeline.py known           the dense launches of today, played, beside their measured times

Memory is one queue with a rate and a latency, a compute unit is one queue of multiplies, a phase begins when the last word it needs has come. All numbers of `Chip` are
MEASURED ones or say that they are not; what comes out is an ESTIMATE, and `known` says how far to trust it: the dense launches of 2026-12-25 come out 1 % too slow to 11 % too fast.
"""
from __future__ import annotations

import heapq
import sys
from collections import defaultdict
from dataclasses import dataclass, field, replace

UNITS, CREWS, CREW = 80, 2, 8  # two crews of eight reading warps a unit: strips and tiles of 72 pieces are nine turns, strips of 24 are three
TICK = 1 / 1530.0  # us


@dataclass(frozen=True)
class Chip:
    gbs: float = 1017.0  # GB/s of long reads, board P or Y (experts, clock-04: 1,016); X: 850
    latency: float = 410 * TICK  # a load from memory that waits for nobody (attend, probe-2)
    pace: float = 85 * TICK  # a unit's time a piece of 1,152 bytes with many warps (experts, pace2-01: 75 to 92)
    single: float = 450 * TICK  # a warp's own time a piece (the same run)
    finish: float = 0.30  # last piece multiplied -> the crew's sum written (ESTIMATE: 9 shared reads, 60 instructions, a store)
    word: float = 0.25  # a unit's word seen by all others (attend, probe-2: 720 to 750 ticks to and fro)
    settle: float = 2.0  # last part of a half written -> the next x in every unit: cards, sums, x (ESTIMATE, see probe/hear.cu)
    attend: float = 3.0  # q, k, v written -> weighted values there (ESTIMATE; 8.5 us in the launch of today, 5 of them waiting for its keys and other blocks)
    pick: float = 1.5  # last score written -> table and addresses known in every unit (ESTIMATE; 3.5 today)
    gap: float = 1.0  # between two launches of a graph (kklouzal: 0.85 to 1.0)
    start: float = 0.75  # until the last block of a launch runs and has asked for its first piece (experts, clock-04: 0.5 to 0.75)
    code: float = 0.0  # a launch whose program is not in the unit's cache waits that much more


P, X = Chip(), Chip(gbs=850.0)


@dataclass(frozen=True)
class Sizes:
    """Bytes of a piece (one warp's bite) of each kind and how many pieces a matrix has. Dense weights: 16 outputs x 64 inputs; experts: 32 x 64."""

    dense_bits: float = 11
    router_bits: float = 16
    critical_strips: int = 141  # q 96, r 12, sink 1, k 16, v 16
    gate_strips: int = 96
    out_strips: int = 288  # of 24 pieces
    router_jobs: int = 24  # 24: a crew owns 16 experts and all 4,608 inputs. 144: a crew owns 16 experts and a sixth of the inputs, whoever picks adds the six parts
    up_tiles: int = 36  # an expert, of 72 pieces
    down_tiles: int = 144  # an expert, of 9 pieces

    def dense(self) -> float:
        return 1024 * self.dense_bits / 8

    def router(self) -> float:
        return 1024 * self.router_bits / 8


@dataclass
class Piece:
    size: float
    load_after: str | None  # event that must have happened before it can be asked for (its address, or its launch)
    use_after: str | None  # event that must have happened before it can be multiplied
    job: int
    pace: float = 1.0  # of a unit's time a piece


@dataclass
class Play:
    """Jobs are done by crews; an event happens `late` after the last of its jobs and events."""

    chip: Chip
    ahead: int
    crews: int = CREWS  # of a unit
    pieces: dict[int, list[Piece]] = field(default_factory=lambda: defaultdict(list))  # by crew: what each of its warps does
    needs: dict[str, tuple[int, list[str], float]] = field(default_factory=dict)  # event -> how many jobs, which events, how late
    of_job: list[str] = field(default_factory=list)  # job -> event it belongs to

    def event(self, name: str, after: list[str], late: float) -> None:
        self.needs[name] = (0, after, late)

    def job(self, crew: int, event: str, turns: int, size: float, load_after: str | None, use_after: str | None, pace: float = 1.0) -> None:
        jobs, after, late = self.needs[event]
        self.needs[event] = (jobs + 1, after, late)
        self.of_job.append(event)
        self.pieces[crew] += [Piece(size, load_after, use_after, len(self.of_job) - 1, pace)] * turns

    def run(self) -> tuple[dict[str, float], list[tuple[float, float]]]:
        """When each event happens, and the stretches in which the memory works."""
        c = self.chip
        left = {e: n + len(after) for e, (n, after, _) in self.needs.items()}
        behind = defaultdict(list)
        for e, (_, after, _) in self.needs.items():
            for a in after:
                behind[a].append(e)
        warps = [(crew, w) for crew in range(UNITS * self.crews) for w in range(CREW) if self.pieces[crew]]
        asked, used, busy = [0] * len(warps), [0] * len(warps), [False] * len(warps)
        there: list[dict[int, bool]] = [{} for _ in warps]
        in_job = defaultdict(int)
        for crew, _ in warps:
            for p in self.pieces[crew]:
                in_job[p.job] += 1
        happened: dict[str | None, float] = {None: 0.0}
        waiting: dict[str, set[int]] = defaultdict(set)
        memory, unit_free, work = 0.0, [0.0] * UNITS, []
        queue: list[tuple[float, int, str, object]] = []
        count = 0

        def put(at: float, kind: str, what: object) -> None:
            nonlocal count
            count += 1
            heapq.heappush(queue, (at, count, kind, what))

        def done(event: str, at: float) -> None:
            left[event] -= 1
            if left[event] == 0:
                put(at + self.needs[event][2], "event", event)

        def look(i: int, now: float) -> None:
            nonlocal memory
            mine = self.pieces[warps[i][0]]
            while asked[i] < len(mine) and asked[i] < used[i] + self.ahead:
                p = mine[asked[i]]
                if p.load_after not in happened:
                    waiting[p.load_after].add(i)  # type: ignore[index]
                    break
                begin = max(now + c.latency / 2, memory)
                memory = begin + p.size / (c.gbs * 1e3) * 1e0
                work.append((begin, memory))
                put(memory + c.latency / 2, "there", (i, asked[i]))
                asked[i] += 1
            if not busy[i] and used[i] < len(mine) and there[i].get(used[i]):
                p = mine[used[i]]
                if p.use_after not in happened:
                    waiting[p.use_after].add(i)  # type: ignore[index]
                    return
                u = warps[i][0] // self.crews
                unit_free[u] = max(unit_free[u], now) + c.pace * p.pace
                busy[i] = True
                put(max(now + c.single, unit_free[u]), "used", i)

        for e, n in left.items():
            if n == 0:
                put(self.needs[e][2], "event", e)
        for i in range(len(warps)):
            look(i, 0.0)
        while queue:
            now, _, kind, what = heapq.heappop(queue)
            if kind == "event":
                happened[what] = now  # type: ignore[index]
                for e in behind[what]:  # type: ignore[index]
                    done(e, now)
                for i in sorted(waiting.pop(what, ())):  # type: ignore[arg-type]
                    look(i, now)
            elif kind == "there":
                i, k = what  # type: ignore[misc]
                there[i][k] = True
                look(i, now)
            else:
                i = what  # type: ignore[assignment]
                p = self.pieces[warps[i][0]][used[i]]
                used[i], busy[i] = used[i] + 1, False
                in_job[p.job] -= 1
                if in_job[p.job] == 0:
                    done(self.of_job[p.job], now + c.finish)
                look(i, now)
        if missing := [e for e in self.needs if e not in happened]:
            raise RuntimeError(f"never happened: {missing}")
        return {e: t for e, t in happened.items() if e}, work


@dataclass(frozen=True)
class Design:
    name: str
    launches: tuple[int, ...]  # which launch of a layer each phase belongs to: critical, gate, out, router, up and down; all 0 and `resident`: no launch between layers either
    ahead: int
    resident: bool
    hidden_gate: bool = True  # attention runs beside the gate's multiply; else attention ends before the gate and all of `out` begin
    guess: bool = False  # one expert is asked for before the routing is known, and it is one of the eight


def deal(play: Play, at: int, jobs: int, event: str, turns: int, size: float, load: str | None, use: str | None, pace: float = 1.0) -> int:
    """Jobs to the crews in turn, going on where the last phase stopped, so that nobody has more than one job more than another."""
    for n in range(jobs):
        play.job((at + n) % (UNITS * CREWS), event, turns, size, load, use, pace)
    return (at + jobs) % (UNITS * CREWS)


def layers(d: Design, chip: Chip, sizes: Sizes, experts: int, count: int) -> tuple[list[float], float]:
    """us of each of `count` layers, and the share of the time in which the memory works, both without the first layer."""
    play, at, last, launch = Play(chip, d.ahead), 0, None, 0
    begun: dict[int, str | None] = {}

    def begins(phase: int, after: list[str]) -> str | None:
        """The event after which a phase's pieces may be asked for: the start of its launch, which comes when all phases of the launch before are over."""
        nonlocal launch
        if d.resident:
            return None
        key = d.launches[phase]
        if key not in begun:
            name = f"launch {launch}"
            play.event(name, after, chip.gap + chip.start + chip.code if after else chip.start)
            begun[key], launch = name, launch + 1
        return begun[key]

    for l in range(count):
        n = lambda what: f"{l} {what}"
        begun.clear()
        before = [last] if last else []
        x = n("x")
        load = begins(0, [f"{l - 1} down"] if l else [])
        play.event(x, before + ([load] if load else []), 0.0)
        # attention
        play.event(n("critical"), [], chip.word)
        at = deal(play, at, sizes.critical_strips, n("critical"), 9, sizes.dense(), load, x)
        play.event(n("values"), [n("critical")], chip.attend)
        gate_load = begins(1, [n("critical")]) if d.hidden_gate else begins(1, [n("values")])
        play.event(n("gate"), [], chip.word)
        at = deal(play, at, sizes.gate_strips, n("gate"), 9, sizes.dense(), gate_load or load, x)
        play.event(n("gated"), [n("values"), n("gate")], 0.0)
        out_load = begins(2, [n("gated")])
        play.event(n("out"), [], 0.0)
        at = deal(play, at, sizes.out_strips, n("out"), 3, sizes.dense(), out_load, n("gated"))
        play.event(n("xm"), [n("out")], chip.settle)
        # experts
        route_load = begins(3, [n("out")])
        play.event(n("scores"), [], chip.word)
        turns = -(-216 // sizes.router_jobs)  # 1,728 pieces in all
        at = deal(play, at, sizes.router_jobs, n("scores"), turns, sizes.router() * 216 / sizes.router_jobs / turns, route_load, n("xm"))
        play.event(n("table"), [n("scores")], chip.pick)
        begins(4, [n("table")])
        for e in range(experts):
            play.event(n(f"up {e}"), [], chip.word)
            at = deal(play, at, sizes.up_tiles, n(f"up {e}"), 9, 1152, None if d.guess and e == 0 else n("table"), n("xm") if d.guess and e == 0 else n("table"))
        play.event(n("down"), [], 0.0)
        for t in range(sizes.down_tiles):
            crew = (at + t) % (UNITS * CREWS)
            turns = -(-9 * experts // CREW)
            play.job(crew, n("down"), turns, 1152 * 9 * experts / CREW / turns, n("table"), n(f"up {experts - 1}"))
            mine = play.pieces[crew][-turns:]
            for i, piece in enumerate(mine):  # a turn's pieces are of neighbouring experts
                play.pieces[crew][len(play.pieces[crew]) - turns + i] = replace(piece, use_after=n(f"up {min(experts - 1, (i * CREW + CREW - 1) // 9)}"))
        at = (at + sizes.down_tiles) % (UNITS * CREWS)
        last = n("end")
        play.event(last, [n("down")], chip.settle)
    happened, work = play.run()
    ends = [happened[f"{l} end"] for l in range(count)]
    first = ends[0]
    busy = sum(min(b, ends[-1]) - max(a, first) for a, b in work if b > first and a < ends[-1])
    return [b - a for a, b in zip(ends, ends[1:])], busy / (ends[-1] - first)


def dense_alone(chip: Chip, strips: int, turns: int, crews: int, bits: float, launches: int = 6) -> float:
    """us of a dense launch as inkling2_dense makes it, one behind the other, each warp one piece ahead."""
    play, last = Play(chip, 1, crews), None
    for n in range(launches):
        play.event(f"start {n}", [last] if last else [], chip.start + (chip.gap if last else 0.0))
        last = f"end {n}"
        play.event(last, [], 0.0)
        for s in range(strips):
            play.job(s % (UNITS * crews), last, turns, 1024 * bits / 8, f"start {n}", f"start {n}")
    happened, _ = play.run()
    return (happened[f"end {launches - 1}"] - happened["end 0"]) / (launches - 1)


# MEASURED 2026-12-25 on board P in a recorded graph (jobs/dense/*/said): bits -> wide, out. 8 bits carry a factor for 32 neighbours.
KNOWN = {16.0: (38.1, 17.2), 11.0: (29.4, 13.6), 8.25: (23.6, 11.2)}


def known() -> None:
    for bits, (wide, out) in KNOWN.items():
        a, b = dense_alone(P, 237, 9, 3, bits), dense_alone(P, 288, 3, 4, bits)
        print(f"{bits:5} bits: wide {a:5.1f}, measured {wide} ({a / wide - 1:+.0%}); out {b:5.1f}, measured {out} ({b / out - 1:+.0%})")


EXPERTS = {1: 8, 2: 13, 3: 18}  # different experts of a round, mean of all layers (reference/EXPERTS.md: 8.0, 13.2, 17.7)
DESIGNS = (
    Design("six launches, each as good as its phases", (0, 1, 2, 3, 3), 2, False, hidden_gate=False),
    Design("two launches a layer", (0, 0, 0, 1, 1), 2, False),
    Design("two launches a layer, 3 pieces ahead", (0, 0, 0, 1, 1), 3, False),
    Design("one launch a stage, 2 pieces ahead", (0,) * 5, 2, True),
    Design("one launch a stage, 3 pieces ahead", (0,) * 5, 3, True),
    Design("one launch a stage, 4 pieces ahead", (0,) * 5, 4, True),
    Design("the same, 3 ahead, a favourite expert early", (0,) * 5, 3, True, guess=True),
)


def main() -> None:
    for sizes, what in ((Sizes(), "dense 11 bits, router 16 on 24 crews"), (Sizes(router_bits=11, router_jobs=144), "all 11 bits, router on 144 crews"), (Sizes(8.25, 8.25, router_jobs=144), "all 8 bits")):
        for chip, board in ((P, "P"), (X, "X")):
            print(f"{what}, board {board}: us a layer (share of it in which the memory works) at 1, 2, 3 rows")
            for d in DESIGNS:
                cells = []
                for rows, experts in EXPERTS.items():
                    each, busy = layers(d, chip, sizes, experts, 3)
                    cells.append(f"{sum(each) / len(each):6.1f} ({busy:.0%})")
                print(f"   {d.name:42} " + "  ".join(cells), flush=True)


if __name__ == "__main__":
    known() if sys.argv[1:] == ["known"] else main()
