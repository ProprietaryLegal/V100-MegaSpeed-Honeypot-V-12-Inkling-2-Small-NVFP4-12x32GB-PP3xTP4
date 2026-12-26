# SPDX-License-Identifier: Apache-2.0
"""A stage of writing with its beginning and its end, real weights and real rows: is it right launch by launch, does the recorded graph leave the same bits, and how long does it take.

    python -m models.inkling2.round.stages code --row 1016 --layers 0 2 --libs FOLDER                                 on one device that plays four cards
    python -m models.inkling2.round.stages code --row 1016 --layers 0 17 --libs FOLDER --cards 0 1 2 3 --to A.pt --rows 1 2 3 --gbs 1039
    python -m models.inkling2.round.stages code --row 1016 --layers 17 33 --libs FOLDER --cards 0 1 2 3 --from A.pt --to B.pt ...

    python -m models.inkling2.round.stages code --row 1016 --layers 17 23 --libs FOLDER --cards 0 1 2 3 --lists --rows 1 2 3

Right is what the golden files hold: every quantity of every layer inside the maker's own BF16 error, the verdicts what engine/FRAME.md makes of the maker's likeliest tokens, the guesses those of
the reference's drafter. `--from`: the state comes from the stage before as it was run (its `--to`), otherwise from the golden files. On four devices the stage is then recorded as one graph a card, the
story is told again, and every buffer has to hold the same bits after every round; then the times. A stage that is whole (`--whole`) has all 384 experts of its layers in memory.

With `--lists` the same stage stands beside the first one with its local layers in lists of halves (engine/halves.py): every half by itself against the golden files, then the lists, which have to
leave the same bits as the halves one by one. Another program than the older kernels', so its bits are others than theirs. With weights of fewer than 11 bits the raw products of the wide matrix are
held against the older dense kernel's (check.Raw), so that stage must have the same widths as one without lists.
"""
from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from statistics import mean, median

import torch

from models.inkling2 import shape as s
from models.inkling2.engine.against import Line, middle_and_worst
from models.inkling2.engine.bits import DenseBits
from models.inkling2.engine.branch import Branch
from models.inkling2.engine.halves import FEW, KINDS, Half, work
from models.inkling2.engine.kernels import PATIENCE
from models.inkling2.engine.steps import NAMES, Step, nothing
from models.inkling2.places import PACKS
from models.inkling2.round import check, replay
from models.inkling2.round.board import used
from models.inkling2.round.edges import PLACES, Sent
from models.inkling2.round.ends import End, end
from models.inkling2.round.graphs import TOGETHER, Graphs
from models.inkling2.round.scene import Scene, scene
from models.inkling2.round.stand import BLOCK_BYTES, KEY, TOLD, Stand
from models.inkling2.round.story import ENDS_HERE, NONE, QUEUED, Fed, Move, Record, told

STORIES = {
    # of the two rounds behind the wrong guess the host has not heard in time that the first one is dead, the eighth round: stage B carries it out; the second one it skips
    "short": [(Move.IDLE, 0), (Move.GO, 1), (Move.GO, 2), (Move.END, 2), (Move.MORE, 1), (Move.GO, 3), (Move.WRONG, 3), (Move.DEAD, 2), (Move.DEAD, 2), (Move.IDLE, 0), (Move.OWN, 1), (Move.GO, 2), (Move.END, 1)],
    "wide": [(Move.GO, 8), (Move.WRONG, 5), (Move.END, 8)],
}
CHAIN = 7  # the number of the story's first chain
WARM = 3  # runs that are not counted
MEET = (" take", " settle_experts", " list")  # the first of these is where the cards of a stage meet, however late each was started
SCRATCH = (" round.x", " round.wide", " round.gated")  # what a list does not leave behind, because no launch reads it there; halves one by one do, for the probe
SURE_AT, SURELY = 48, "told how sure, "  # the bytes of ink::Block before the seven sureness numbers; what digests calls them


def places(true: Scene) -> range:
    return range(true.pos, true.pos + true.rows)


def story(name: str, true: Scene, golden: End, slot: int) -> list[Fed]:
    """The story as far as the scene's rows go."""
    out: list[Fed] = []
    for n in range(1, len(STORIES[name]) + 1):
        try:
            out = told(golden.text, places(true), STORIES[name][:n], slot, CHAIN)
        except ValueError:
            break
    return out


def reached(feds: Sequence[Fed], first: int) -> int:
    """How many places from the window's first one on the story ends with: the rows that can be compared."""
    return max(f.record.pos + f.said.rows for f in feds) - first


def buffers(stand: Stand) -> Iterator[tuple[str, torch.Tensor]]:
    """Everything a round leaves behind, by name. Of the route tables the words that mean something."""
    for r, m in enumerate(stand.board.memories):
        yield from ((f"card {r} {name}", m[name]) for name in m.plan.places if name != "round.table")
        yield from ((f"card {r} table {i}", x) for i, x in enumerate(used(stand.board.rounds[r].table)))
    if stand.tail:
        for r, seat in enumerate(stand.tail.seats):
            yield f"card {r} now", seat.now
            yield f"card {r} store", seat.store
            yield from ((f"card {r} D{i} kv", kv) for i, kv in enumerate(seat.kv))
        yield from ((f"told {name}", t.view(-1, BLOCK_BYTES)[:, :SURE_AT] if name == "block" else t) for name, t in vars(stand.tail.pinned).items())
    if stand.hop.behind:
        yield from ((f"sent by {r}", t) for r, t in enumerate(stand.hop.behind.places))


def digests(stand: Stand) -> dict[str, int]:
    """A number for each buffer's bits, and in millionths how sure the drafter is of the guesses it has told."""
    out = {}
    for name, t in buffers(stand):
        bytes_ = t.contiguous().view(-1).view(torch.uint8)
        words = bytes_[: len(bytes_) // 4 * 4].view(torch.int32).long()
        out[name] = (words * (torch.arange(len(words), device=words.device) * 0x9E3779B1 + 1)).sum()
    sure = stand.tail.pinned.block.view(-1, BLOCK_BYTES)[:, SURE_AT:].contiguous().view(torch.float32).tolist() if stand.tail else []
    return {name: int(x) for name, x in out.items()} | {f"{SURELY}slot {slot} guess {i}": round(x * 1e6) for slot, row in enumerate(sure) for i, x in enumerate(row, 1)}


def unlike(one: dict[str, int], two: dict[str, int]) -> list[str]:
    """The buffers that hold other bits. How sure the drafter is may move by TOLD."""
    return [name for name in one | two if name not in one or name not in two or abs(one[name] - two[name]) > (TOLD * 1e6 if name.startswith(SURELY) else 0)]


def differ(feds: Sequence[Fed], one: Sequence[dict[str, int]], two: Sequence[dict[str, int]]) -> list[str]:
    """The buffers that hold other bits in the second telling of a story than in the first."""
    return [f"round {fed.record.step} {name}" for fed, a, b in zip(feds, one, two, strict=True) for name in unlike(a, b)]


def by_steps(stand: Stand, feds: Sequence[Fed], probe: check.Probe | None, keep: dict[int, Sent] | None, apart: bool = False) -> tuple[int, list[dict[str, int]]]:
    """The story launch by launch. What was wrong with what the stage said (`Stand.wrong`), and the buffers' numbers after every round. apart: of a stage with lists every half by itself."""
    wrong, seen, logits = 0, [], {}
    stand.forget()
    stand.chat(CHAIN)
    for fed in feds:
        stand.tell(fed.alive)
        stand.wish(fed.wish)
        stand.feed(fed.record, fed.rows)
        stand.launch(probe, apart)
        for line in stand.wrong(fed):
            wrong += 1
            print("  " + line, flush=True)
        if stand.tail:
            logits |= stand.logits(fed)
        seen.append(digests(stand))
        if keep is not None:
            keep[fed.record.step] = stand.hop.behind.kept(fed.record.step), stand.hop.before.kept(fed.record.step) if stand.hop.before else None
    return wrong + (behind_the_head(stand, feds, logits) if stand.tail else 0), seen


def behind_the_head(stand: Stand, feds: Sequence[Fed], logits: dict[int, torch.Tensor]) -> int:
    """The logits of the likeliest tokens against the maker's line, and what the drafter keeps of the rows whose chain has ended."""
    rows = sorted(logits)
    off = torch.stack([(logits[p] - stand.end.logit[p]).abs().max() for p in rows])
    line = Line("logits", middle_and_worst(off), middle_and_worst(stand.end.off[rows]))
    print(f"  behind the head: {line.name}, of the five likeliest tokens: ours {line.ours[0]:.1e} {line.ours[1]:.1e}   BF16 {line.maker[0]:.1e} {line.maker[1]:.1e}{'' if line.inside else '   OUTSIDE'}")
    ended = [f.record.pos + f.said.rows for f in feds if f.said.certain != NONE]
    if not ended:
        print("  the drafter has taken no row in yet")
        return not line.inside
    his = middle_and_worst(stand.end.moved[: ended[-1] - stand.true.pos]) if stand.sent else (KEY, KEY)
    keys = [Line(f"D{i}", ours, his) for i, ours in enumerate(stand.entered(ended[-1]))]
    print(f"  the drafter's keys and values of the rows it has taken in: {', '.join(f'{x.name} {x.ours[0]:.1e} {x.ours[1]:.1e}' for x in keys)}   the line {his[0]:.1e} {his[1]:.1e}"
          + "".join(f"   {x.name} OUTSIDE" for x in keys if not x.inside))
    return (not line.inside) + sum(not x.inside for x in keys)


def by_graphs(stand: Stand, graphs: Graphs, feds: Sequence[Fed], seen: list[dict[str, int]], ahead: int = 1) -> int:
    """The same with the recorded graphs, `ahead` rounds queued behind each other without a look at any of them, as the runner does it: how many buffers then hold other bits, and what stage C
    has said that is wrong. ahead: QUEUED, or a number that goes into it: what the host tells stage B changes only between so many."""
    wrong = 0
    stand.forget()
    stand.chat(CHAIN)
    for at in range(0, len(feds), ahead):
        some = feds[at : at + ahead]
        for fed in some:
            stand.tell(fed.alive)
            stand.wish(fed.wish)
            stand.feed(fed.record, fed.rows)
        for _ in some:
            graphs.start()
        graphs.wait()
        stand.faults.look()
        other = unlike(seen[at + len(some) - 1], digests(stand))
        if other:
            print(f"  round {some[-1].record.step}: the graph leaves other bits than the launches one by one in {len(other)} buffers: {', '.join(other[:6])}", flush=True)
        said = [line for fed in some[:-1] if stand.tail for line in ([f"round {fed.record.step}: the verdict is {stand.said(fed.record.step)}, and should be {fed.said}"] if stand.said(fed.record.step) != fed.said else [])]
        print("".join(f"  {line}\n" for line in said), end="", flush=True)
        wrong += len(other) + len(said)
    return wrong


@dataclass
class Spent:
    """Microseconds of the runs of one graph."""

    each: list[list[float]] = field(default_factory=list)  # of every launch, the mean of the cards; of the first one in which they wait for each other, the least, that of the card that came last
    whole: list[float] = field(default_factory=list)  # from the first mark to the last, of the card that was started last: the others wait for it
    first: list[float] = field(default_factory=list)  # the same of the card that was started first
    wall: list[float] = field(default_factory=list)  # by the host's clock, from the first start to the last end
    host: list[float] = field(default_factory=list)  # that the host needs to start the four graphs one after another


def timed(ways: Mapping[str, tuple[Stand, Graphs]], golden: End, live: int, ends: bool, count: int) -> dict[str, Spent]:
    """`count` runs of a round of `live` rows from the same state, the ways in turns, there and back. ends: the chain ends with the round, so that stage C's drafter works."""
    first = next(iter(ways.values()))[0].true.pos
    token = tuple(golden.text.tokens[first : first + live])
    after = ENDS_HERE if ends else golden.text.tokens[first + live]
    out, step = {name: Spent() for name in ways}, {}
    for stand, _ in ways.values():
        if id(stand) not in step:
            stand.forget()
            stand.chat(CHAIN)
            step[id(stand)] = 0
    for i in range(count + WARM):
        for name in ways if i % 2 else reversed(ways):
            stand, g = ways[name]
            step[id(stand)] += 1
            stand.record(CHAIN)
            stand.feed(Record(step[id(stand)], stand.board.slot, first if live else 0, live, token, CHAIN, 0, after), range(first, first + live))
            t0 = time.perf_counter()
            g.start()
            host = (time.perf_counter() - t0) * 1e6
            g.wait()
            wall = (time.perf_counter() - t0) * 1e6
            stand.faults.look()
            if i >= WARM:
                spent = [clock.read() for clock in g.clocks.values()]
                each = [mean(x) for x in zip(*spent)]
                if (meet := next((i for i, n in enumerate(next(iter(g.clocks.values())).names[1:]) if n.endswith(MEET)), None)) is not None:
                    each[meet] = min(one[meet] for one in spent)
                out[name].each.append(each)
                out[name].whole.append(min(sum(one) for one in spent))
                out[name].first.append(max(sum(one) for one in spent))
                out[name].wall.append(wall)
                out[name].host.append(host)
    return out


def beat(stand: Stand, graphs: Graphs, golden: End, live: int, turns: int = 10) -> list[float]:
    """Microseconds from one round to the next when PLACES of them are queued behind each other and none waits for what comes in: the stage's beat, the gap between two graphs included. It is the same
    round again and again. The clock runs from the end of the first of them: before that the cards wait for the host, which starts one graph after another (until 2026-12-26 06:20Z an eighth of that
    time, 40 to 70 us, was counted as the stage's)."""
    first = stand.true.pos
    token, after = tuple(golden.text.tokens[first : first + live]), golden.text.tokens[first + live]
    ends = {d: tuple(torch.cuda.Event(enable_timing=True) for _ in range(2)) for d in graphs.queues}
    out = []
    stand.forget()
    stand.chat(CHAIN)
    for turn in range(turns + 1):
        steps = range(turn * PLACES + 1, (turn + 1) * PLACES + 1)
        for step in steps:
            stand.feed(Record(step, stand.board.slot, first if live else 0, live, token, CHAIN, 0, after), range(first, first + live))
        for step in steps:
            graphs.start()
            if step in (steps[0], steps[-1]):
                for d, q in graphs.queues.items():
                    q.record_event(ends[d][step == steps[-1]])
        graphs.wait()
        stand.faults.look()
        if turn:
            out.append(mean(a.elapsed_time(b) for a, b in ends.values()) * 1000 / (PLACES - 1))
    return out


def table(stand: Stand, names: list[str], each: list[list[float]], live: int, gbs: float) -> list[str]:
    """A line for the stage's beginning, one for each kind of layer, one for its end: the mean of the four cards; a layer's launches with their floors. A line for the lists, if it has some."""
    of: dict[str, list[tuple[int, float]]] = defaultdict(list)
    for i, name in enumerate(names):
        layer, launch = name.split(" ", 1)
        of[launch].append((int(layer), median(run[i] for run in each)))
    listed = dict(of.pop("list", ()))
    edges = [n for n in of if n not in NAMES]
    out = ["   beside the layers: " + ", ".join(f"{n} {sum(t for _, t in of[n]):.1f}" for n in edges if not n.startswith("D"))]
    if any(n.startswith("D") for n in edges):
        out.append(f"   the drafter {sum(t for n in edges if n.startswith('D') for _, t in of[n]):.1f}: " + ", ".join(f"{n} {sum(t for _, t in of[n]):.1f}" for n in edges if n.startswith("D")))
    picked = {x.layer: len(set(x.truth["pick"][:live].flatten().tolist())) for x in stand.true.layers}
    if listed:
        halves = {run[0][1]: run for run in stand.kernels.halves.lists}
        least = {x: sum(replay.floor(n, layer, picked[layer], stand.bits, gbs) for half in run for layer, n in work(half)) if live else 0.0 for x, run in halves.items()}
        out.append(f"   lists {sum(listed.values()):.1f}, {sum(listed.values()) / sum(map(len, halves.values())):.1f} a half: "
                   + ", ".join(f"{len(halves[x])} halves from layer {x} {t:.1f} ({least[x]:.1f})" for x, t in listed.items()))
    for far in (False, True):
        some = {n: [(layer, t) for layer, t in of[n] if s.is_global(layer) == far] for n in NAMES}
        layers = [x for x in stand.true.run if s.is_global(x) == far]
        if not any(some.values()):
            continue
        line = [(n, mean(t for _, t in some[n]), mean(replay.floor(n, x, picked[x], stand.bits, gbs) for x, _ in some[n]) if live else 0.0) for n in NAMES if some[n]]
        out.append(f"   a {'global' if far else 'local'} layer {sum(t for _, t, _ in line):6.1f}, floor {sum(f for *_, f in line):5.1f}, {mean(picked[x] for x in layers):4.1f} experts: "
                   + ", ".join(f"{n} {t:.1f}" + (f" ({f:.1f})" if f else "") for n, t, f in line))
    return out


def shifts(before: Sequence[str], old: Spent, names: Sequence[str], new: Spent, lists: Sequence[Sequence[Half]] = ()) -> str:
    """By how much each kind of launch takes longer in the new one, the mean of the layers. A list stands against all launches whose work it does, up to the last one of its last half."""
    ends = {f"{run[0][1]} list": "{} {}".format(*work(run[-1])[-1]) for run in lists}
    of, at = dict[str, list[float]](), 0
    for i, name in enumerate(names):
        layer, launch = name.split(" ", 1)
        first, at = at, before.index(ends.get(name, name), at) + 1
        of.setdefault("D " + launch.split(" ", 1)[1] if launch[:1] == "D" and launch[1:2].isdigit() else launch, []).append(median(lap[i] for lap in new.each) - median(sum(lap[first:at]) for lap in old.each))
    return ", ".join(f"{launch} {mean(x):+.1f}" + (f" x {len(x)}" if len(x) > 1 else "") for launch, x in of.items())


LAZY = "without, an idle drafter not launched"  # a graph with a branch


def right(stand: Stand, who: str, feds: Sequence[Fed], first: int, keep: dict[int, Sent] | None, ways: dict[str, tuple[Stand, Graphs]], note: Callable[[str], None],
          branch: Branch | None, older: dict[DenseBits, dict[tuple[int, str], Line]]) -> tuple[int, list[dict[str, int]]]:
    """How many things are wrong with the stage launch by launch and with its recorded graphs, which are added to `ways`; one device has graphs of stage A only (graphs.py). And the buffers' numbers
    after every round. first: the layer whose state comes from the golden files. branch: stage C also as graphs that do not launch a drafter that has nothing to do. older: what the older kernels have
    made with dense weights in these widths; a stage without lists adds its own."""
    probe, joined = check.Probe(stand.true), stand.steps is not stand.apart
    wrong, seen = by_steps(stand, feds, probe, None if joined else keep, apart=True)
    note(f"{who}{'half by half' if stand.lists else 'launch by launch'}: {wrong} things wrong in what the stage said")
    wrong += check.report(probe, first, check.Raw(stand.bits, older[stand.bits] if stand.lists else None))
    if not stand.lists:
        older[stand.bits] = {(layer, line.name): line for layer, line in check.judge(probe, first)[0]}
    if joined:
        apart, (some, seen) = seen, by_steps(stand, feds, None, keep)
        other = [name for name in differ(feds, apart, seen) if not name.endswith(SCRATCH)]
        note(f"{who}in lists, {len(stand.steps)} launches a round: {some} things wrong in what the stage said; {len(other)} buffers with other bits than half by half{', the first: ' if other else ''}{', '.join(other[:4])}")
        wrong += some + len(other)
    if len(set(stand.devices)) < s.CARDS and TOGETHER & {step.name for step in stand.steps}:
        return wrong, seen
    steps = [Step("begin", stand.steps[0].layer, stand.steps[0].sites, nothing), *stand.steps]
    marks, plain = Graphs(steps, marks=True), Graphs(steps)
    ways |= {f"{who}with marks": (stand, marks), f"{who}without": (stand, plain)}
    lazy = {LAZY: Graphs(steps, branch=branch)} if branch and stand.tail else {}
    ways |= {f"{who}{name}": (stand, g) for name, g in lazy.items()}
    note(f"{who}recorded as one graph a card, {2 + len(lazy)} times")
    for name, g, ahead in (("with marks", marks, 1), *((name, g, n) for name, g in {"without": plain, **lazy}.items() for n in (1, QUEUED))):
        other = by_graphs(stand, g, feds, seen, ahead)
        note(f"{who}the story again with the graphs {name}{f', {ahead} rounds queued at once' if ahead > 1 else ''}: {other} buffers with other bits than launch by launch")
        wrong += other
    return wrong, seen


def times(stands: Mapping[str, Stand], ways: Mapping[str, tuple[Stand, Graphs]], golden: End, live: int, ends: bool, count: int, gbs: float, kept: dict[str, dict]) -> None:
    """One kind of round: what the stage takes, its launches with their floors, its beat; and with more folders of libraries what each of them gains over the first, from laps that follow each other."""
    what, spent = f"{live} rows" + (", the chain ends" if ends else ""), timed(ways, golden, live, ends, count)
    for who, stand in stands.items():
        marks, plain, g = spent[f"{who}with marks"], spent[f"{who}without"], ways[f"{who}with marks"][1]
        print(f"{who}{what}: the stage in {median(plain.whole):.0f} us ({min(plain.whole):.0f} to {max(plain.whole):.0f}); of the card started first {median(plain.first):.0f}, by the host's clock "
              f"{median(plain.wall):.0f} ({median(plain.host):.0f} of them to start the four graphs); with marks {median(marks.whole):.0f}")
        names = next(iter(g.clocks.values())).names[1:]
        print("\n".join(table(stand, names, marks.each, live, gbs)), flush=True)
        here = kept[who + what] = {"names": names, "with marks": vars(marks), "without": vars(plain)}
        if not ends:
            row = here["beat"] = beat(stand, ways[f"{who}without"][1], golden, live)
            print(f"   {PLACES} such rounds queued: one every {median(row):.0f} us ({min(row):.0f} to {max(row):.0f})", flush=True)
        if f"{who}{LAZY}" in ways:
            lazy = spent[f"{who}{LAZY}"]
            here[LAZY], off = vars(lazy), median(b - a for a, b in zip(plain.whole, lazy.whole))
            here[f"{LAZY}, beat"] = row = [] if ends else beat(stand, ways[f"{who}{LAZY}"][1], golden, live)
            print(f"   {LAZY}: {median(lazy.whole):.0f} us, {off:+.0f}, {median(lazy.host):.0f} by the host to start them" + (f"; queued one every {median(row):.0f}" if row else ""), flush=True)
    old = spent["without"].whole
    names = {who: next(iter(ways[f"{who}with marks"][1].clocks.values())).names[1:] for who in stands}
    for who in list(stands)[1:]:
        off, own = sorted(b - a for a, b in zip(old, spent[f"{who}without"].whole)), median(abs(b - a) for a, b in zip(old, old[1:]))
        print(f"   {what}: {who}NEW LESS OLD {median(off):+.0f} us, half of the laps between {off[len(off) // 4]:+.0f} and {off[-1 - len(off) // 4]:+.0f}; the old one's laps differ from each other by "
              f"{own:.0f}\n      a launch: {shifts(names[''], spent['with marks'], names[who], spent[f'{who}with marks'], stands[who].kernels.halves.lists if stands[who].lists else ())}")


@dataclass(frozen=True)
class Folder:
    """Libraries beside those of --libs, and in how many bits their dense weights are, if in others than --bits says."""

    libs: Path
    bits: DenseBits | None = None

    @classmethod
    def of(cls, word: str) -> Folder:
        libs, _, bits = word.partition("@")
        return cls(Path(libs), DenseBits.of(bits) if bits else None)

    def __str__(self) -> str:
        return self.libs.name + (f" with {self.bits}" if self.bits else "")


def main() -> int:
    ask = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ask.add_argument("text")
    ask.add_argument("--row", type=int, default=1016, help="the window's first row")
    ask.add_argument("--layers", type=int, nargs=2, required=True, help="first, and one past the last")
    ask.add_argument("--cut", type=int, default=16, help="so many of the window's rows")
    ask.add_argument("--story", choices=STORIES, default="short")
    ask.add_argument("--libs", type=Path, required=True)
    ask.add_argument("--bits", type=DenseBits.of, default=DenseBits.all(11), help="of a dense weight: 11, or 8/9 in the wide and the out matrix, or 11,8/9 with 11 in the first layers")
    ask.add_argument("--pack", type=Path, default=PACKS)
    ask.add_argument("--cards", type=int, nargs="+", default=[0])
    ask.add_argument("--scene", type=Path, help="made before by scene.py")
    ask.add_argument("--from", dest="sent", type=Path)
    ask.add_argument("--to", type=Path)
    ask.add_argument("--whole", action="store_true")
    ask.add_argument("--direct", action="store_true", help="the hand-offs' places in the cards' own memory, not in the machine's")
    ask.add_argument("--rows", type=int, nargs="*", default=[], help="times of rounds of so many rows, on a board")
    ask.add_argument("--times", type=int, default=30)
    ask.add_argument("--gbs", type=float, default=1039, help="the board's measured bandwidth")
    ask.add_argument("--against", type=Folder.of, nargs="+", default=[], help="other folders of libraries: the same stage with each, right or wrong in the same way, and its times lap by lap in turn with those of --libs. FOLDER@8/9: with other widths of the dense weights than --bits")
    ask.add_argument("--lists", type=Folder.of, nargs="*", help="the same stage with its local layers in lists of halves, with the libraries of --libs or of each of these folders; its times in turn with the others'")
    ask.add_argument("--without", choices=sorted(KINDS), nargs="+", help="beside each stage of --lists the same without these kinds of halves (engine/halves.py): what they gain")
    ask.add_argument("--branch", action="store_true", help="stage C also as graphs that do not launch an idle drafter (engine/branch.py): right or wrong in the same way, and their times in turn")
    ask.add_argument("--fat", action="store_true", help="the stage of --libs takes and hands on the whole state by the nearest road, as all did before 2026-12-26; that of --against never does")
    ask.add_argument("--keep", type=Path, help="all times into this file")
    ask.add_argument("--patience", type=int, default=PATIENCE, metavar="TICKS", help="of a card's clock that a launch waits for others; under a checker each launch takes a hundred times as long")
    args = ask.parse_args()
    if args.fat and args.sent:
        ask.error("--fat: a stage has left only what it had made itself, so its file cannot feed a stage that takes everything from it")
    if args.lists is not None and (args.story != "short" or max(args.rows, default=0) > FEW):
        ask.error(f"--lists: a round has at most {FEW} rows, and the story is the short one")
    listed = [] if args.lists is None else args.lists or [Folder(args.libs)]
    if unknown := {new.bits or args.bits for new in listed} - {args.bits, *(new.bits or args.bits for new in args.against)}:
        ask.error(f"--lists with {', '.join(map(str, unknown))}: the same widths without lists, in --bits or --against, say how far the older dense kernel is off")
    torch.set_grad_enabled(False)
    t0 = time.monotonic()

    def note(what: str) -> None:
        print(f"{time.monotonic() - t0:6.1f} s  {what}", flush=True)

    true = (Scene.load(args.scene) if args.scene else scene(args.text, args.row, *args.layers)).cut(args.cut)
    golden = end(args.text, args.row)
    feds = story(args.story, true, golden, slot=1)
    true = true.cut(reached(feds, true.pos))
    devices = tuple(torch.device("cuda", d) for d in (args.cards * s.CARDS)[: s.CARDS])
    sent = torch.load(args.sent, weights_only=True) if args.sent else None
    note(f"{args.text} from row {true.pos}, {true.rows} rows, {len(feds)} rounds; layers {true.run[0]} to {true.run[-1]}, the state before them {'as the stage before left it' if sent else 'the golden files’'}")
    stand = Stand(args.pack, args.libs, true, devices, golden, args.bits, args.whole, args.patience, sent=sent, older=0 if args.fat else None, direct=args.direct, lean=not args.fat)
    stand.warm()
    note(f"{torch.cuda.get_device_name(devices[0])}; {len(stand.steps)} launches a round, every one made once; {torch.cuda.memory_reserved(devices[0]) / 2**30:.2f} GiB of torch's on the first device")
    stands = {"": stand} | {"new, " if len(args.against) == 1 else f"{i} {new}, ": stand.beside(new.libs, bits=new.bits) for i, new in enumerate(args.against, 1)}
    for new in listed:
        who = f"lists{'' if new == Folder(args.libs) else f' of {new}'}"
        stands |= {f"{who}{less}, ": stand.beside(new.libs, lists=kinds, bits=new.bits) for less, kinds in (("", KINDS), *([(f" without {' and '.join(args.without)}", KINDS - set(args.without))] if args.without else []))}
    branch = Branch(args.libs, devices) if args.branch else None
    ways, seen, older = {}, [], {}
    for who, one in stands.items():
        keep = {} if args.to and not who else None
        wrong, left = right(one, who, feds, -1 if sent else true.run[0], keep, ways, note, branch, older)
        if wrong:
            note(f"{who}{wrong} things WRONG: nothing behind it has begun")
            return 1
        seen.append(left)
        if keep is not None:
            torch.save(keep, args.to)
    for who, left in zip(list(stands)[1:], seen[1:]):
        other = differ(feds, seen[0], left)
        note(f"{who}the kernels leave {f'other bits than the first ones in {len(other)} buffers, the first: ' + ', '.join(other[:4]) if other else 'the same bits as the first ones in every buffer'}")
    if ways and args.rows:
        for one in stands.values():
            one.sent = None  # the rounds that are timed begin with golden rows, not with what the stage before has sent for the story
        kept = {}
        for live in args.rows:
            for ends in (False, True) if stand.tail and live else (False,):
                times(stands, ways, golden, live, ends, args.times, args.gbs, kept)
        if args.keep:
            args.keep.write_text(json.dumps(kept))
    note("ALL RIGHT")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
