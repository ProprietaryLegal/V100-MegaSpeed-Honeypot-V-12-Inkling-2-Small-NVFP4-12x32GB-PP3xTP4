# SPDX-License-Identifier: Apache-2.0
"""A text read in chunks by a run of layers, every row held against the maker's FP32; then once more by the recorded graphs, in another conversation's place, which must leave the same bits.

    python -m models.inkling2.chunk.check opinion --layers 4 7 --libs FOLDER                                 on one device that plays four cards (7 GB of experts a layer)
    python -m models.inkling2.chunk.check opinion --layers 4 7 --libs FOLDER --cards 0 1 2 3 --chunks 4096 1024:900

`--chunks`: the graphs' rows and, behind a colon, how many of them are the text's; one chunk behind the other from the text's first place on, each on what the ones before have left. The rows that
pad a chunk hold the state of other rows. The state before the first layer is the maker's. The line to stay inside, for the median and the worst row: the maker's own BF16 error, of this layer alone
for the first one, of his whole BF16 run for those behind it, over the rows for which neither of us has chosen another expert. Where a global layer's keys and values are kept in 8 bits, what
that rounding does to the exact ones comes on top of his error.
`--leave-out 5:experts`: a run without this launch, which has to be found wrong.
"""
from __future__ import annotations

import argparse
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import torch

from models.inkling2 import shape as s
from models.inkling2.chunk.truth import Text, text
from models.inkling2.chunk.whole import Chunks, Kernels, kernels, launches
from models.inkling2.engine import kv8, reading, writing
from models.inkling2.engine.against import Line, middle_and_worst
from models.inkling2.engine.clib import Library
from models.inkling2.engine.kernels import Dense
from models.inkling2.engine.packs import Held
from models.inkling2.engine.stage import Stage
from models.inkling2.engine.steps import Step
from models.inkling2.pack.load import by_turns, load
from models.inkling2.places import PACKS
from models.inkling2.round.graphs import step_by_step

ALONE, FREE = 0, 1  # in the lines
PLAIN, RECORDED, SLOTS = 1, 2, 3  # the conversations: launch by launch, by graphs; conversation 0 is never read, so that a kernel that forgets the slot is found
CHUNKS = ("64:50", "64", "256:200", "512", "1024:900", "2048:1100", "4096:2200")
SECONDS = 60.0  # a launch may take


@dataclass(frozen=True)
class Some:
    """A chunk of a text: rows `pos` to `pos + live - 1`, in a graph for `rows`."""

    rows: int
    pos: int
    live: int


def cut(words: Sequence[str]) -> list[Some]:
    out, at = [], 0
    for word in words:
        rows, _, live = word.partition(":")
        out.append(Some(int(rows), at, int(live or rows)))
        at += out[-1].live
    return out


def stage_of(pack: Path, layers: range, devices: tuple[torch.device, ...], libs: Path, bits: int, cap: int, largest: int, slots: int = SLOTS) -> tuple[Stage, Kernels]:
    """The layers with their weights on these cards and the kernels in the places of a chunk's launches. The global layers' keys and values lie as the library wants them."""
    last = layers[-1] == s.LAYERS - 1
    held = Held(pack, layers, devices, first=layers[0] == 0, last=last)
    print(load(by_turns(held.copies)).text(), flush=True)
    eight = Library(libs, "inkling2_read_attend").number("inkling2_read_kv_bits") == 8
    stage = Stage(1 if layers[0] else 0, layers, last, devices, held, slots, cap, largest, SECONDS, eight=eight)
    return stage, kernels(stage, libs, Dense(libs, bits))


def put(stage: Stage, true: Text, some: Some, slot: int, step: int, first: int | None = None) -> None:
    """The chunk's head, the state before the first layer, and the beginning of that layer (its inputs, and what the moves leave for later ones), in plain torch.
    first: the text's row whose state stands in the chunk's first row; None: the one at that place."""
    chunks, own, begins = stage.chunks[some.rows], some.rows // s.CARDS, stage.layers[0]
    first = some.pos if first is None else first
    row = torch.arange(first, first + some.rows)
    row[some.live :] = (row[some.live :] * 7 + 3) % true.rows
    head = writing.head_of(slot, some.pos, [])
    head[0], head[3] = step, some.live
    for r, b in enumerate(chunks):
        mine = row[own * r : own * (r + 1)]
        b.head.copy_(head)
        b.partial.copy_(true.partial[mine])
        b.blocks[: len(true.blocks)].copy_(true.blocks[:, mine])
    for r in range(s.CARDS):
        reading.begin(chunks, r, stage.begins(begins, r))
    for site in next(stage.chunk_sites(slot, some.rows)):
        stage.chunk_launches.start(site)
    wait(stage)


def wait(stage: Stage) -> None:
    for d in dict.fromkeys(card.device for card in stage.cards):
        torch.cuda.synchronize(d)


def off(ours: torch.Tensor, true: torch.Tensor) -> torch.Tensor:
    """|ours - true| / |true| over the last dimension."""
    return (ours.float() - true).norm(dim=-1) / true.norm(dim=-1).clamp_min(1e-30)


@dataclass
class Probe:
    """Behind every launch that leaves something the golden files know: how far each row is from the maker's FP32."""

    true: Text
    slot: int
    out: dict[int, torch.Tensor] = field(default_factory=dict)  # [rows] by layer, the partial sum
    other: dict[int, torch.Tensor] = field(default_factory=dict)  # [rows]: another expert among the eight
    kv: dict[int, torch.Tensor] = field(default_factory=dict)  # [K, V][rows]; -1 where a chunk is longer than the ring that keeps them
    form: dict[int, torch.Tensor] = field(default_factory=dict)  # [K, V][rows]: how far the exact ones are from themselves in 8 bits; 0 in FP16

    def __post_init__(self) -> None:
        self._of = {t.layer: t for t in self.true.layers}
        for layer in self._of:
            self.out[layer], self.other[layer], self.kv[layer] = torch.full((self.true.rows,), -1.0), torch.zeros(self.true.rows, dtype=torch.bool), torch.full((2, self.true.rows), -1.0)
            self.form[layer] = torch.zeros(2, self.true.rows)

    def __call__(self, step: Step) -> None:
        sites, layer = step.sites, step.layer
        if layer not in self._of:  # behind the last layer: through.py looks there
            return
        pos, live = (int(x) for x in sites[0].chunk.head[2:4])
        rows, t = slice(pos, pos + live), self._of[layer]
        match step.name:
            case "attend":
                places = sites[0].slots.places
                last = torch.arange(max(pos, pos + live - places), pos + live)
                ours = torch.cat([site.slots.one(self.slot).read((last % places).to(site.card.device)).cpu() for site in sites], dim=1)  # [K, V][8][rows][128]
                self.kv[layer][:, last] = off(ours.transpose(1, 2).flatten(2), t.kv[:, last].flatten(2))
                if sites[0].slots.eight:
                    self.form[layer][:, last] = off(kv8.decode(kv8.encode(t.kv[:, last])).flatten(2), t.kv[:, last].flatten(2))
            case "experts":
                self.other[layer][rows] = (sites[0].chunk.pick[:live].cpu().long().sort(dim=1).values != t.pick[rows]).any(dim=1)
            case "settle_next":
                self.out[layer][rows] = off(torch.cat([site.chunk.partial.cpu() for site in sites])[:live], t.out[rows])


def judge(probe: Probe, chunks: Sequence[Some]) -> int:
    """Prints a line for every quantity of every layer. How many are outside the maker's."""
    wrong, rows = 0, sum(c.live for c in chunks)
    seen = torch.arange(probe.true.rows) < rows
    strayed = torch.zeros(probe.true.rows, dtype=torch.bool)

    def where(row: int) -> str:
        c = next(c for c in chunks if c.pos <= row < c.pos + c.live)
        return f"row {row} (chunk of {c.rows})"

    def say(layer: int, name: str, ours: torch.Tensor, his: torch.Tensor, fair: torch.Tensor) -> int:
        at = fair.nonzero().flatten()
        line = Line(name, middle_and_worst(ours[at]), middle_and_worst(his[at]))
        print(f"  layer {layer:2d} {name:8s} {len(at):4d} rows   ours {line.ours[0]:.2e} {line.ours[1]:.2e}   BF16 {line.maker[0]:.2e} {line.maker[1]:.2e}   the worst: {where(int(at[ours[at].argmax()]))}{'' if line.inside else '   OUTSIDE'}")
        return not line.inside

    for t in probe.true.layers:
        which = ALONE if t.layer == probe.true.layers[0].layer else FREE
        for i, name in enumerate(("keys", "values")):
            ours, his = probe.kv[t.layer][i], torch.full((probe.true.rows,), torch.nan)
            his[t.some] = t.kv_line[which, i] + probe.form[t.layer][i][t.some]
            wrong += say(t.layer, name, ours, his, seen & ~strayed & (ours != -1) & ~his.isnan())
        other, changed = probe.other[t.layer] & seen, t.others[which] > 0
        close = float(t.gap[changed].max()) if changed.any() else 0.0  # the maker's own BF16 has chosen others up to here
        far = other & ~strayed & (t.gap > close)
        wrong += int(far.sum())
        print(f"  layer {t.layer:2d} another expert than FP32 in {int(other.sum())} rows, BF16 in {int((changed & seen).sum())}; {int((other & ~strayed).sum())} of them here for the first time, their ninth score lacks at most "
              f"{float(t.gap[other & ~strayed].max()) if (other & ~strayed).any() else 0.0:.1e} (BF16 {close:.1e}){f'   {int(far.sum())} NO CLOSE CALL' if far.any() else ''}")
        strayed |= other
        wrong += say(t.layer, "sum", probe.out[t.layer], t.out_line[which], seen & ~strayed & ~changed)
    return wrong


def digest(t: torch.Tensor) -> int:
    """A number for the bits."""
    bytes_ = t.contiguous().view(-1).view(torch.uint8)
    words = bytes_[: len(bytes_) // 4 * 4].view(torch.int32).long()
    return int((words * (torch.arange(len(words), device=words.device) * 0x9E3779B1 + 1)).sum())


def bits(stage: Stage, slot: int) -> dict[str, int]:
    """Everything a chunk leaves behind, by name; of the conversations' memory that of `slot`. The heads differ in it."""
    out = {}
    for r, m in enumerate(stage.memory):
        for name in m.plan.places:
            if name.startswith("chunk.") and name != "chunk.head":
                out[f"card {r} {name}"] = digest(m[name])
            elif name.startswith("L"):
                out[f"card {r} {name}"] = digest(m[name][slot])
    return out


def clean(stage: Stage, slot: int) -> None:
    """Conversation `slot` before its first row, with keys and values of nobody in it, as another conversation would have left them; every buffer of a chunk as nobody has written it."""
    stage.clear(slot)
    strangers(stage, slot)
    for m in stage.memory:
        for name in m.plan.places:
            if name.startswith("chunk."):
                m[name].view(-1).view(torch.uint8).fill_(0x7F)


def strangers(stage: Stage, slot: int) -> None:
    """Keys and values that say nothing in every place of the conversation."""
    for card, layers in zip(stage.cards, stage.slots):
        some = torch.Generator(card.device).manual_seed(1)
        for slots in layers.values():
            for at in torch.arange(slots.places, device=card.device).split(8192):
                slots.one(slot).write(at, torch.randn(2, s.KEY_HEADS_CARD, len(at), s.HEAD, generator=some, device=card.device), torch.ones_like(at, dtype=torch.bool))


def untouched(stage: Stage, slot: int) -> list[str]:
    """What has been written in the memory of a conversation that nobody has read into."""
    return [f"card {r} {name}" for r, m in enumerate(stage.memory) for name in m.plan.places if name.startswith("L") and int((m[name][slot].contiguous().view(-1).view(torch.uint8) != 0x7F).sum())]


def main() -> int:
    ask = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ask.add_argument("text")
    ask.add_argument("--layers", type=int, nargs=2, required=True, help="first, and one past the last")
    ask.add_argument("--libs", type=Path, required=True)
    ask.add_argument("--chunks", nargs="+", default=list(CHUNKS))
    ask.add_argument("--cards", type=int, nargs="+", default=[0], help="one device, or the four of a board")
    ask.add_argument("--bits", type=int, default=11, help="of a dense weight")
    ask.add_argument("--pack", type=Path, default=PACKS)
    ask.add_argument("--leave-out", help="LAYER:LAUNCH")
    args = ask.parse_args()
    torch.set_grad_enabled(False)
    t0 = time.monotonic()

    def note(what: str) -> None:
        print(f"{time.monotonic() - t0:6.1f} s  {what}", flush=True)

    layers, chunks = range(*args.layers), cut(args.chunks)
    true = text(args.text, layers)
    if chunks[-1].pos + chunks[-1].live > true.rows:
        raise SystemExit(f"{args.text} has {true.rows} rows")
    note(f"{args.text}, {true.rows} rows; layers {layers[0]} to {layers[-1]}; chunks {' '.join(args.chunks)}")
    devices = tuple(torch.device("cuda", d) for d in (args.cards * s.CARDS)[: s.CARDS])
    cap = -(-max(c.pos + c.rows for c in chunks) // s.CHUNKS[0]) * s.CHUNKS[0]
    stage, _ = stage_of(args.pack, layers, devices, args.libs, args.bits, cap, max(c.rows for c in chunks))
    note(f"{torch.cuda.get_device_name(devices[0])}; {torch.cuda.memory_reserved(devices[0]) / 2**30:.2f} GiB of torch's on the first device")
    gone = args.leave_out.split(":") if args.leave_out else None
    if gone and gone[1] not in {step.name for step in launches(stage, chunks[0].rows)}:
        raise SystemExit(f"no launch {gone[1]}")

    probe, seen = Probe(true, PLAIN), []
    clean(stage, PLAIN)
    for i, some in enumerate(chunks):
        put(stage, true, some, PLAIN, i + 1)
        step_by_step((step for step in launches(stage, some.rows) if gone != [str(step.layer), step.name]), probe)
        stage.faults.look()
        seen.append(bits(stage, PLAIN))
    wrong = judge(probe, chunks)
    note(f"launch by launch: {'inside the maker’s line everywhere' if not wrong else f'{wrong} times OUTSIDE'}")

    graphs = Chunks(stage)
    note(f"recorded: {sum(len(p) for p in graphs.pieces.values())} pieces for {len(graphs.pieces)} sizes")
    clean(stage, RECORDED)
    for i, (some, plain) in enumerate(zip(chunks, seen)):
        put(stage, true, some, RECORDED, len(chunks) + i + 1)
        graphs.start(some.rows)
        graphs.wait()
        stage.faults.look()
        now = bits(stage, RECORDED)
        differ = [name for name, x in plain.items() if now[name] != x]
        wrong += len(differ)
        print(f"  chunk of {some.rows} at {some.pos}, {some.live} live: {f'OTHER BITS in {len(differ)} buffers: ' + ', '.join(differ[:6]) if differ else f'the same bits in {len(plain)} buffers'}", flush=True)
    if touched := untouched(stage, 0):
        wrong += len(touched)
        print(f"  conversation 0, which nobody reads, has been written to: {', '.join(touched[:6])}")
    note("ALL RIGHT" if not wrong else f"{wrong} things WRONG")
    return 1 if wrong else 0


if __name__ == "__main__":
    raise SystemExit(main())
