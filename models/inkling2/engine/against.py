# SPDX-License-Identifier: Apache-2.0
"""The engine against the maker's own code: runs a text of the golden files and compares every layer it has, quantity by quantity.

    python -m models.inkling2.engine.against chat --stages 0 2 4 --last 6 --how read write

The line to stay inside is the maker's own BF16 run (`free` in the noise files): our distance from FP32, over the same rows, may not be larger.
With all 48 layers the words count too: after every token our likeliest next one has to be the FP32 run's.
What has no golden file yet is named and counts as not checked. `--keep FILE` keeps what the run left behind; `--judge FILE` compares it later, without a card.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from models.inkling2 import shape as s
from models.inkling2.engine import reading, writing
from models.inkling2.engine.build import Wanted
from models.inkling2.engine.engine import Best, Engine, Rows
from models.inkling2.engine.many import FREE, MANY, WHOLE, distance, likeliest, some, told
from models.inkling2.engine.many import window as by_numbers
from models.inkling2.engine.steps import Step
from models.inkling2.places import GOLDEN

ORDER = ("partial_in", "x_q", "x_k", "x_v", "q_raw", "gate_raw", "r_raw", "k_raw", "v_raw", "sink", "att_gated", "k", "v", "att_part", "partial_mid", "x_m", "exp_part", "partial_out")  # as a layer makes them


@dataclass
class Capture:
    """A probe: keeps what the launches leave behind for the rows wanted, by the golden files' names. Values are [rows, ...] in FP32 on the host."""

    rows: range
    first: int = 0  # layer whose incoming state nobody here has made
    kept: dict[tuple[int, str], dict[int, torch.Tensor]] = field(default_factory=dict)
    picks: dict[int, dict[int, torch.Tensor]] = field(default_factory=dict)  # layer -> row -> its eight experts, for all rows that have run: those of the window see the ones before them

    def __call__(self, step: Step) -> None:
        sites, layer, c = step.sites, step.layer, step.sites[0]
        chunk = isinstance(c, reading.Site)
        buffers = [x.chunk if chunk else x.round for x in sites]
        pos, live = int(buffers[0].pos), int(buffers[0].live)
        if step.name == "experts":
            pick = (buffers[0].pick if chunk else buffers[0].table.pick)[:live].int().cpu()
            self.picks.setdefault(layer, {}).update((pos + i, pick[i]) for i in range(live))
        here = [p - pos for p in self.rows if pos <= p < pos + live]
        if not here:
            return
        cut = slice(here[0], here[-1] + 1)

        def keep(name: str, value: torch.Tensor, of: int = layer) -> None:
            store = self.kept.setdefault((of, name), {})
            for i, row in enumerate(value.float().cpu()):
                store[pos + cut.start + i] = row

        def whole(name: str) -> torch.Tensor:  # a chunk's state lies by rows, a round's is whole on every card
            return torch.cat([getattr(b, name).cpu() for b in buffers])[cut] if chunk else getattr(buffers[0], name)[cut]

        def by_card(name: str) -> torch.Tensor:  # [rows, card, ...]
            return torch.stack([getattr(b, name)[cut].cpu() for b in buffers], dim=1)

        def parts() -> torch.Tensor:  # [rows, card, ...]; a chunk's lie with the cards that own the rows
            return torch.cat([b.part.cpu() for b in buffers], dim=1)[:, cut].transpose(0, 1) if chunk else by_card("part")

        n, w = len(here), writing.AT
        match step.name:
            case "wide":  # the layer has begun and nothing has touched its state yet
                partial = whole("partial")
                keep("partial_in", partial)
                if layer != self.first:
                    keep("partial_out", partial, layer - 1)
                for name, x in zip(("x_q", "x_k", "x_v") if s.is_global(layer) else ("x_q",), buffers[0].x):
                    keep(name, x[cut])
                out = by_card("wide")
                for name, part, heads in (("q_raw", "q", s.HEADS), ("gate_raw", "gate", s.HEADS), ("r_raw", "r", s.HEADS), ("k_raw", "k", s.KEY_HEADS), ("v_raw", "v", s.KEY_HEADS)):
                    keep(name, out[:, :, w[part]].reshape(n, heads, -1))
                keep("sink", out[:, :, w["sink"]].reshape(n, s.HEADS))
            case "attend":
                keep("att_gated", by_card("gated").reshape(n, s.HEADS, s.HEAD))
                at = pos + torch.arange(cut.start, cut.stop)
                kv = torch.cat([x.slot.read((at % x.slot.places).to(x.card.device)).cpu() for x in sites], dim=1)  # [K, V][8 heads][n][128]
                for name, its in zip("kv", kv):
                    keep(name, its.transpose(0, 1))
            case "out":
                keep("att_part", parts())
            case "settle_experts":
                keep("partial_mid", whole("partial"))
                keep("x_m", buffers[0].x[0][cut])
            case "experts":
                keep("exp_part", parts())
                keep("pick", (buffers[0].pick if chunk else buffers[0].table.pick)[cut])
            case "settle_next":  # written over by the next layer's partial_in, which is the same unless a hand-off has spoiled it
                keep("partial_out", whole("partial"))

    def save(self, path: Path) -> None:
        picks = {f"L{layer:02d}.picks": torch.stack([torch.cat([torch.tensor([row], dtype=torch.int32), p]) for row, p in sorted(by.items())]) for layer, by in self.picks.items()}
        save_file({f"L{layer:02d}.{name}": torch.stack([by[p] for p in self.rows]).contiguous() for (layer, name), by in self.kept.items()} | picks, path)

    @classmethod
    def load(cls, path: Path, rows: range) -> Capture:
        parts = {(int(key[1:3]), key[4:]): value for key, value in load_file(path).items()}
        picks = {layer: {int(one[0]): one[1:] for one in value} for (layer, name), value in parts.items() if name == "picks"}
        return cls(rows, 0, {key: dict(zip(rows, value)) for key, value in parts.items() if key[1] != "picks"}, picks)

    def only(self, layers: range) -> Capture:
        """What was kept of these layers."""
        return Capture(self.rows, self.first, {key: by for key, by in self.kept.items() if key[0] in layers}, {layer: by for layer, by in self.picks.items() if layer in layers})

    def value(self, layer: int, name: str, rows: range) -> torch.Tensor:
        store = self.kept[(layer, name)]
        return torch.stack([store[p] for p in rows])


@dataclass(frozen=True)
class Line:
    """One quantity of one layer: the distance from FP32, median and worst, over the rows that have had the true experts so far. early: rows before the window have had others,
    in close calls that his BF16 run has decided otherwise than ours. The window's rows see them, so their worst one says nothing about our work then; the median still does."""

    name: str
    ours: tuple[float, float]
    maker: tuple[float, float]
    early: bool = False

    @property
    def inside(self) -> bool:
        return self.ours[0] <= self.maker[0] and (self.early or self.ours[1] <= self.maker[1])

    @property
    def excused(self) -> bool:
        return self.inside and self.ours[1] > self.maker[1]


@dataclass(frozen=True)
class Other:
    """A row for which we chose another expert than FP32 does. Allowed where the ninth score lacks less than the maker's own BF16 scores are off."""

    row: int
    gap: float
    maker_off: float

    @property
    def allowed(self) -> bool:
        return self.gap <= self.maker_off


def middle_and_worst(d: torch.Tensor) -> tuple[float, float]:
    return float(d.median()), float(d.max())


@dataclass
class Judge:
    """Goes through the layers in order and remembers the rows that have left the true path of experts."""

    capture: Capture
    folder: Path
    window: tuple[int, int]
    strayed: torch.Tensor = field(init=False)
    early: dict[int, int] = field(default_factory=dict)  # rows before the window that have had other experts, and in which layer for the first time

    def __post_init__(self) -> None:
        self.strayed = torch.zeros(self.window[1] - self.window[0], dtype=torch.bool)

    def there(self, layer: int) -> bool:
        return all((self.folder / f"L{layer:02d}.{kind}.safetensors").exists() for kind in (f"w{self.window[0]:05d}", f"w{self.window[0]:05d}.bf16", "noise"))

    def before(self, layer: int, off: float) -> list[Other]:
        """The rows before the window that choose another expert for the first time here. off: how far the maker's BF16 scores are off."""
        ours = {row: pick for row, pick in self.capture.picks.get(layer, {}).items() if row < self.window[0] and row not in self.early}
        if not ours:
            return []
        gap, true = some(self.folder / f"L{layer:02d}.all.safetensors", "gap", "pick")
        return [Other(row, float(gap[row]), off) for row, pick in sorted(ours.items()) if not torch.equal(pick.long().sort().values, true[row].long().sort().values)]

    def layer(self, layer: int) -> tuple[list[Line], list[Other], int]:
        """The layer's lines, our rows with other experts, and how many of those the maker's BF16 run has."""
        a, b = self.window
        true, bf16 = (load_file(self.folder / f"L{layer:02d}.w{a:05d}{kind}.safetensors") for kind in ("", ".bf16"))
        noise = load_file(self.folder / f"L{layer:02d}.noise.safetensors")
        at = torch.searchsorted(noise["rows"], torch.arange(a, b))
        names = sorted((name for kept, name in self.capture.kept if kept == layer and name != "pick"), key=ORDER.index)
        pick = self.capture.value(layer, "pick", range(a, b)).long().sort(dim=1).values
        differs = (pick != true["pick"].long().sort(dim=1).values).any(dim=1)
        off = (bf16["route_score"][FREE] - true["route_score"]).abs().amax(dim=1)
        others = [Other(a + i, float(true["gap"][i]), float(off[i])) for i in (differs & ~self.strayed).nonzero().flatten().tolist()]
        early, lines = self.before(layer, float(off.median())), []
        for name in names:
            if name in ("exp_part", "partial_out"):
                self.strayed |= differs
            if name == "partial_out":  # the first thing that a row takes from the experts of the rows before it
                self.early |= {x.row: layer for x in early}
            if self.strayed.all():
                break
            ours = distance(self.capture.value(layer, name, range(a, b)), true[name])
            maker = noise[WHOLE.get(name, name)][FREE, at].double()
            lines.append(Line(name, middle_and_worst(ours[~self.strayed]), middle_and_worst(maker), bool(self.early)))
        self.early |= {x.row: layer for x in early}
        return lines, early + others, int((noise["all.pick"][FREE, a:b] > 0).sum())


def main() -> int:
    ask = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ask.add_argument("text")
    ask.add_argument("--golden", type=Path, default=GOLDEN)
    Wanted.options(ask)
    ask.add_argument("--how", choices=("read", "write"), nargs="+", default=["read"])
    ask.add_argument("--window", type=int, default=-1, help="which of the text's windows")
    ask.add_argument("--chunk", type=int, nargs="+", default=None, help="sizes of chunk to read with")
    ask.add_argument("--keep", type=Path, help="write what the last run left behind into this file")
    ask.add_argument("--judge", type=Path, help="compare such a file, run nothing")
    args = ask.parse_args()
    torch.set_grad_enabled(False)
    if args.judge:
        window = tuple(json.loads((args.golden / "texts" / f"{args.text}.json").read_text())["windows"][args.window])
        return 1 if report(Judge(Capture.load(args.judge, range(*window)), args.golden / args.text, window), args.last) else 0

    text = json.loads((args.golden / "texts" / f"{args.text}.json").read_text())
    tokens = text["tokens"][: text["windows"][args.window][1]]
    largest = max(args.chunk) if args.chunk else min((n for n in s.CHUNKS if n >= len(tokens)), default=s.CHUNKS[0])
    cap = (len(tokens) + largest + s.CHUNKS[0] - 1) // s.CHUNKS[0] * s.CHUNKS[0]
    t0 = time.monotonic()
    engine = Wanted.of(args).engine(1, cap, largest)
    print(f"start {time.monotonic() - t0:.1f} s, {len(tokens)} tokens", flush=True)
    return 1 if sum(against(engine, args.golden, args.text, how, args.window, args.chunk, args.keep) for how in args.how) else 0


def against(engine: Engine, golden: Path, name: str, how: str, which: int = -1, sizes: list[int] | None = None, keep: Path | None = None) -> int:
    """Runs the text up to the end of one of its windows, read or written, and prints how far each layer is from the truth there. Returns what is wrong."""
    text = json.loads((golden / "texts" / f"{name}.json").read_text())
    window = tuple(text["windows"][which])
    tokens = text["tokens"][: window[1]]
    capture = Capture(range(*window))
    before, engine.probe = engine.probe, capture
    chat, t0, whole, best = engine.start(0), time.monotonic(), engine.cut.last == s.LAYERS, []
    if how == "read":
        best = engine.read(chat, tokens, tuple(sizes) if sizes else None, Rows.ALL if whole else Rows.NONE)
    else:
        for a in range(0, len(tokens), s.ROWS):
            best += engine.write(chat, tokens[a : a + s.ROWS], best=whole)
            chat.tokens += tokens[a : a + s.ROWS]
    engine.probe = before
    print(f"{name}, rows {window[0]} to {window[1] - 1}, {how} in {time.monotonic() - t0:.1f} s", flush=True)
    if keep:
        capture.save(keep)
    return (words(golden / name, best) if whole else 0) + report(Judge(capture, golden / name, window), engine.cut.last)


def words(folder: Path, best: list[Best], first_row: int = 0) -> int:
    """Our likeliest next token after every row from `first_row` on against the FP32 run's. Another one is allowed where it lies behind his best by less than his own BF16
    logits are off in that row (the largest error among the tokens that both runs have in their best five). Of many rows the numbers count instead (many.py)."""
    if not (folder / "end.safetensors").exists():
        print("the likeliest next tokens: NOT CHECKED, no end.safetensors yet", flush=True)
        return 0
    if len(best) >= MANY:
        return told(likeliest([(row, b.ids, b.logits) for row, b in enumerate(best, first_row)], folder))
    end, wrong, others = load_file(folder / "end.safetensors"), 0, 0
    for row, b in enumerate(best, first_row):
        true, free = (dict(zip(end[f"{run}top5_token"][row].tolist(), end[f"{run}top5_logit"][row].tolist())) for run in ("", "free."))
        off = max((abs(true[t] - free[t]) for t in true if t in free), default=0.0)
        first = next(iter(true))
        if b.ids[0] != first:
            behind = true[first] - true[b.ids[0]] if b.ids[0] in true else math.inf
            others += 1
            wrong += behind > off
            print(f"  after row {row}: ours {b.ids[0]}, FP32's {first}, which leads by {behind:.3f}; the maker's BF16 logits are off by {off:.3f}, his best is {next(iter(free))}{'   NOT A CLOSE CALL' if behind > off else ''}")
    print(f"the likeliest next token after each of {len(best)} rows: {len(best) - others} are the FP32 run's, {others} others, {wrong} of them no close call", flush=True)
    return wrong


def report(judge: Judge, last: int) -> int:
    """Prints every layer; the number of things that were not as they should be. Behind many rows the numbers decide which experts they may have (many.py), and the single
    quantities are compared as long as half of the rows, the window's and those it sees, have had the true ones."""
    wrong, excused, unchecked, many = 0, 0, [], judge.window[0] >= MANY
    print("distance from the maker's FP32, median and worst row; the maker's own BF16 run beside it")
    for layer in range(last):
        if many and (2 * int(judge.strayed.sum()) > len(judge.strayed) or 2 * len(judge.early) > judge.window[0]):
            print(f"{len(judge.early)} of the {judge.window[0]} rows before the window and {int(judge.strayed.sum())} of its own {len(judge.strayed)} have had other experts: layers {layer} to {last - 1} by numbers only")
            break
        if judge.strayed.all():
            print(f"no row is left on the true path of experts: layers {layer} to {last - 1} cannot be compared", flush=True)
            return wrong + 1
        if unchecked or not judge.there(layer):  # which rows have strayed is known only from all layers before
            unchecked.append(layer)
            continue
        lines, others, maker = judge.layer(layer)
        print(f"layer {layer}: rows that chose other experts for the first time here: {len(others)}; rows with other experts in the maker's BF16 run: {maker}")
        for x in [] if many else others:
            wrong += not x.allowed
            print(f"  row {x.row}: the ninth score lacks {x.gap:.1e}, the maker's BF16 scores are off by up to {x.maker_off:.1e}{'' if x.allowed else '   NOT A CLOSE CALL'}")
        for y in lines:
            wrong += not y.inside
            excused += y.excused
            print(f"  {y.name:12s} ours {y.ours[0]:.1e} {y.ours[1]:.1e}   BF16 {y.maker[0]:.1e} {y.maker[1]:.1e}{'   worst row: sees an early one' if y.excused else '' if y.inside else '   OUTSIDE'}")
    wrong += told(by_numbers(judge.capture.kept, judge.capture.picks, judge.folder, range(*judge.window))) if many and not unchecked else 0
    print(f"{int(judge.strayed.sum())} of {len(judge.strayed)} rows left the true path of experts; " + ("inside the line everywhere" if not wrong else f"{wrong} times outside the line")
          + (f"; {excused} lines are outside in their worst row only, which sees rows before the window that chose otherwise in close calls: {len(judge.early) if many else ', '.join(f'{row} in layer {layer}' for row, layer in judge.early.items())}" if excused else "")
          + (f"; NOT CHECKED, no golden files yet: layers {unchecked[0]} to {unchecked[-1]}" if unchecked else ""), flush=True)
    return wrong


if __name__ == "__main__":
    raise SystemExit(main())
