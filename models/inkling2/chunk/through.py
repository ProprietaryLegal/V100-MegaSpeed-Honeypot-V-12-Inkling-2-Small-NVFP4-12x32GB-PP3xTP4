# SPDX-License-Identifier: Apache-2.0
"""A text read from board to board, each with a few layers of the model: the crossings, what stands before the first layer and behind the last one, and the runner's list of pieces.

    python -m models.inkling2.chunk.through opinion --stages 0 1 2 --libs FOLDER          from the tokens; a border, only for the test, before layer 1
    python -m models.inkling2.chunk.through opinion --stages 16 17 18 --libs FOLDER       layer 16, the border between the boards A and B, layer 17
    python -m models.inkling2.chunk.through opinion --stages 46 47 48 --libs FOLDER       and to the end: the drafter's keys and values, the first word, the drafter's first block
    python -m models.inkling2.chunk.through opinion --stages 47 48 --libs FOLDER          the end alone, from the maker's state before layer 47

`--stages`: where each board begins, and one past the last layer. First launch by launch, chunk behind chunk: every row is held against the maker's FP32 as in check.py, and behind each chunk
the end is made as if the prompt had ended there. Then in another conversation by pieces, recorded graphs and copies, several chunks under way, in an order thrown among all that the pieces'
needs allow (plan.py): that has to leave the same bits. One device plays all cards of all boards, or four cards do.
"""
from __future__ import annotations

import argparse
import random
import time
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file

from drafting.kernels.inkling2_draft.ending import LAYERS, SEES_ALL, Ending
from models.inkling2 import shape as s
from models.inkling2.chunk.check import PLAIN, RECORDED, SLOTS, Probe, Some, clean, cut, digest, judge, put, stage_of, untouched, wait
from models.inkling2.chunk.edges import Border, Edge, Tail, records
from models.inkling2.chunk.plan import Copies, Last, Layers, What, in_some_order, parcels, pieces
from models.inkling2.chunk.truth import Text, text
from models.inkling2.chunk.whole import Chunks, whole
from models.inkling2.engine import arith, kv8, slots
from models.inkling2.engine.kernels import PATIENCE
from models.inkling2.engine.packs import load_table
from models.inkling2.engine.stage import Stage
from models.inkling2.places import GOLDEN, PACKS
from models.inkling2.round.graphs import Graphs, step_by_step
from models.inkling2.round.stand import CLEAR, TOLD
from models.inkling2.round.whole import Tail as Kept
from models.inkling2.run.plan import Piece
from prefill.kernels.inkling2_read_attend.truth import drafter_keys_values

SIZES = ("64:50", "64", "256:200", "512", "1024:900", "2048:1100", "4096:2200")
ENDS_HERE, GUESSES = -1, s.ROWS - 1
KEY, KERNELS_LINE = 0.2, 3e-3  # how far off a key or value of the drafter may be: from the maker's (a row of another place is off by 1), and from what our own features give in FP32
CHAINS = 40  # the chain of the first chunk, so that a zero is not right by chance


@dataclass
class Board:
    stage: Stage
    edge: Edge
    tail: Tail | None
    kept: Kept | None  # stage C's records, the drafter's memory and what it tells the host


@dataclass(frozen=True)
class End:
    """The golden files behind the last layer."""

    tokens: list[int]
    best: list[int]  # the likeliest token behind each place
    lead: torch.Tensor  # [rows]: its logit less the second one's
    off: torch.Tensor  # [rows]: how far the maker's BF16 run is off there
    kv: torch.Tensor  # FP32 [layers][K, V][rows][8 key heads][128]
    guess: torch.Tensor  # [rows][7]: of a block at each place, that of place 0 unknown
    guess_lead: torch.Tensor  # [rows][7]

    @classmethod
    def of(cls, name: str) -> End:
        with safe_open(GOLDEN / name / "end.safetensors", "pt") as f:
            tokens, top, logit, his, his_logit = (f.get_tensor(n) for n in ("tokens", "top5_token", "top5_logit", "free.top5_token", "free.top5_logit"))
        off = torch.where(top[:, :, None] == his[:, None], (logit[:, :, None] - his_logit[:, None]).abs(), 0.0).amax((1, 2))
        with safe_open(GOLDEN / name / "draft.all.safetensors", "pt") as f:
            kv = torch.stack([torch.stack([f.get_tensor(f"D{i}.{n}_ctx") for n in "kv"]) for i in range(LAYERS)])
            pick, five = f.get_tensor("pick"), f.get_tensor("top5_logit")
        none = torch.full((1, GUESSES), -1)
        return cls(tokens.tolist(), top[:, 0].tolist(), logit[:, 0] - logit[:, 1], off, kv, torch.cat([none, pick]), torch.cat([torch.zeros(1, GUESSES), five[:, :, 0] - five[:, :, 1]]))

    def good_end(self, place: int) -> bool:
        """A prompt may end behind this place and everything that follows is known: the model's own word is the text's, beyond doubt."""
        return place + 1 < len(self.tokens) and self.best[place] == self.tokens[place + 1] and float(self.lead[place]) > 1.0


def cut_where_known(words: Sequence[str], end: End) -> list[Some]:
    """check.cut, each chunk a few rows shorter where its last place says nothing about the end."""
    out: list[Some] = []
    for some in cut(words):
        pos = out[-1].pos + out[-1].live if out else 0
        out.append(Some(some.rows, pos, next(live for live in range(some.live, 0, -1) if end.good_end(pos + live - 1))))
    return out


def feature_of(name: str) -> torch.Tensor:
    with safe_open(GOLDEN / name / "features.safetensors", "pt") as f:
        return f.get_tensor("feature")


class Through:
    def __init__(self, args: argparse.Namespace, true: Text, chunks: list[Some], devices: tuple[torch.device, ...]) -> None:
        bounds, largest = args.stages, max(c.rows for c in chunks)
        self.true, self.chunks, self.devices, self.alone = true, chunks, devices, len(set(devices)) == 1
        self.ring, self.runs = records(), [range(a, b) for a, b in pairwise(bounds)]
        cap = -(-max(c.pos + c.rows for c in chunks) // s.CHUNKS[0]) * s.CHUNKS[0]
        made = [stage_of(args.pack, run, devices, args.libs, args.bits, cap, largest) for run in self.runs]
        borders = [Border(first, largest, made[0][1].moves.places * made[0][1].moves.row) for first in bounds[1:-1]]
        ends, begins = bounds[-1] == s.LAYERS, bounds[0] == 0
        tables = tuple(load_table(args.pack, r, d) for r, d in enumerate(devices)) if ends or begins else ()
        self.feature = feature_of(args.text) if bounds[0] else None
        self.boards = []
        for i, (stage, k) in enumerate(made):
            first = next(stage.chunk_sites(0, min(stage.chunks)))
            edge = Edge(args.libs, first, k.moves, stage.faults, self.ring, largest, borders[i - 1] if i else None, borders[i] if i < len(borders) else None, tables if begins and not i else ())
            tail = kept = None
            if stage.last:
                kept = Kept.new(SLOTS, cap, devices)
                ending = Ending(args.libs, args.pack, devices, kept.seats, kept.pinned, tables, tuple(stage.faults.word(c, "draft") for c in first), PATIENCE, args.bits, args.bits)
                tail = Tail(args.pack, edge, k.attention, ending, devices)
            self.boards.append(Board(stage, edge, tail, kept))
        self.context = [[load_file(args.pack / f"draft.r{r}", device=str(d))[f"D{i}.context"] for i in range(LAYERS)] for r, d in enumerate(devices)] if ends else []
        self.copies = {(d, q): torch.cuda.Stream(d) for d in dict.fromkeys(devices) for q in range(len(self.boards) * 2)}

    # one thing at a time

    def record(self, n: int, some: Some, slot: int, last: bool) -> None:
        """What the host writes for chunk n."""
        to = self.ring[n % len(self.ring)]
        tokens = self.true.tokens[some.pos : some.pos + some.live]
        to[1:16] = torch.tensor([slot, some.pos, some.live, *[0] * s.ROWS, CHAINS + n, 0, ENDS_HERE if last else int(self.true.tokens[some.pos + some.live]), 0], dtype=torch.int32)
        how = torch.tensor([0.0, 1.0, 0.0], dtype=torch.float32).view(torch.int32)
        to[16:24] = torch.cat([how, torch.tensor([0, 2718, 0, 0, 0], dtype=torch.int32)])
        to[24:] = torch.randint(s.TOKENS, (4096,), dtype=torch.int32)  # what older chunks have left behind the live rows: other tokens each time, and nothing may hang on them
        to[24 : 24 + some.live] = tokens
        to[0] = n

    def state(self, n: int, some: Some, slot: int) -> None:
        """The maker's state before the first layer, where the first board has not the tokens' layer."""
        stage = self.boards[0].stage
        put(stage, self.true, some, slot, n)
        row = torch.arange(some.pos, some.pos + some.rows) % self.true.rows
        own = some.rows // s.CARDS
        for r, b in enumerate(stage.chunks[some.rows]):
            b.head[12] = CHAINS + n
            for j, layer in enumerate(s.FEATURE_LAYERS):
                if layer <= stage.layers[0]:
                    b.feature[j].copy_(self.feature[j, row[own * r : own * (r + 1)]])

    def copy(self, board: Board, i: int, rows: int, copies: Copies) -> None:
        for site in next(board.stage.chunk_sites(0, rows)):
            board.edge.lib.call("inkling2_read_copy", self.copies[site.card.device, 2 * i + copies.out], board.edge.copy(site, copies))

    def sites(self, board: Board, rows: int) -> list:
        return list(board.stage.chunk_sites(0, rows))[-1]

    # launch by launch

    def plainly(self, n: int, some: Some, slot: int, probe: Probe) -> None:
        self.record(n, some, slot, last=True)
        for i, board in enumerate(self.boards):
            if i:
                self.both(board, i, some.rows, out=False)
            elif not board.edge.begins:
                self.state(n, some, slot)
            step_by_step(whole(board.stage, some.rows, board.edge, board.tail), probe)
            if i + 1 < len(self.boards):
                self.both(board, i, some.rows, out=True)
            else:
                if board.tail:
                    step_by_step(board.tail.last(self.sites(board, some.rows)))
            board.stage.faults.look()

    def both(self, board: Board, i: int, rows: int, out: bool) -> None:
        for parcel in parcels(self.runs[i if out else i - 1]):
            self.copy(board, i, rows, Copies(out, parcel))
        for stream in self.copies.values():
            stream.synchronize()

    # by pieces

    def by_pieces(self, first: int, slot: int, seed: int) -> list[str]:
        """The whole text, its first chunk with the number `first`. The order in which the pieces began."""
        graphs = [Chunks(board.stage, edge=board.edge, tail=board.tail) for board in self.boards]
        behind = self.boards[-1]
        lasts = {} if self.alone or not behind.tail else {rows: Graphs(behind.tail.last(self.sites(behind, rows)), queues=graphs[-1].queues) for rows in behind.stage.chunks}
        chunk, order = {first + i: some for i, some in enumerate(self.chunks)}, []

        def begin(n: int, piece: Piece, what: What) -> None:
            board, some = self.boards[piece.stage], chunk[n]
            order.append(f"{n - first}{'ABC'[piece.stage]}{what.index if isinstance(what, Layers) else f'{"out" if what.out else "in"} {what.parcel.number}' if isinstance(what, Copies) else 'end'}")
            if isinstance(what, Copies):
                self.copy(board, piece.stage, some.rows, what)
            elif isinstance(what, Last):
                if board.tail and self.alone:
                    step_by_step(board.tail.last(self.sites(board, some.rows)))
                elif board.tail:
                    lasts[some.rows].start()
            else:
                if piece.stage == 0 and what.index == 0:
                    self.record(n, some, slot, last=n == max(chunk))
                    if not board.edge.begins:
                        self.state(n, some, slot)
                graphs[piece.stage].pieces[some.rows][what.index].start()

        def end(n: int, piece: Piece, what: What) -> None:
            if isinstance(what, Copies):
                for d in dict.fromkeys(self.devices):
                    self.copies[d, 2 * piece.stage + what.out].synchronize()
            else:
                graphs[piece.stage].wait()
                self.boards[piece.stage].stage.faults.look()

        in_some_order({rows: pieces(rows, self.runs) for rows in {c.rows for c in self.chunks}}, {n: some.rows for n, some in chunk.items()}, random.Random(seed), begin, end)
        return order

    # what is left

    def clean(self, slot: int) -> None:
        for board in self.boards:
            clean(board.stage, slot)
            if board.edge.begins and self.chunks[0].pos == 0:  # a conversation's first chunk clears them itself
                for card in board.stage.slots:
                    for layer in card.values():
                        for ring in (layer.kv_history, layer.sum_history):
                            ring[slot].normal_()
            if board.kept:
                for seat in board.kept.seats:
                    some = torch.Generator(seat.now.device).manual_seed(2)
                    for t in seat.kv:
                        t[slot].random_(0, 256, generator=some) if slots.in_eight(t) else t[slot].normal_(generator=some)
                    seat.store[slot].normal_(generator=some)
                    seat.now[slot].zero_()
        for board in self.boards:
            wait(board.stage)

    def left(self, slot: int) -> dict[str, int]:
        """What a text leaves in a conversation's memory, and the last thing said about it."""
        out = {}
        for board in self.boards:
            for r, m in enumerate(board.stage.memory):
                out |= {f"card {r} {name}": digest(m[name][slot]) for name in m.plan.places if name.startswith("L")}
            if board.kept:
                for r, seat in enumerate(board.kept.seats):
                    out |= {f"card {r} D{i}": digest(t[slot]) for i, t in enumerate(seat.kv)} | {f"card {r} the Markov mix": digest(seat.store[slot, LAYERS, s.ROWS - 1])}
        return out

    def said(self, n: int, slot: int) -> tuple[list[int], list[int], list[float]]:
        """The answer to chunk n, and the block of the conversation: [step, slot, chain, rows, 8 tokens, certain], [chain, place, slot, count, 8 tokens], how sure."""
        kept = self.boards[-1].kept
        first, block = kept.pinned.first.view(torch.int32).view(-1, 16)[n % 8].tolist(), kept.pinned.block.view(torch.int32).view(-1, 20)[slot]
        return first[:13], block[:12].tolist(), block[12 : 12 + GUESSES].view(torch.float32).tolist()


def judge_end(run: Through, end: End, n: int, some: Some, slot: int) -> list[str]:
    """What stage C has said behind chunk n, whose rows end a prompt, and what the drafter keeps of them."""
    wrong, place = [], some.pos + some.live
    first, block, sure = run.said(n, slot)
    want = [n, slot, CHAINS + n, 1, end.best[place - 1]]
    if first[:5] != want or first[12] != end.best[place - 1]:
        wrong.append(f"the answer is {first}, and should begin with {want} and end with {want[-1]}")
    if block[:3] != [CHAINS + n + 1, place, slot]:
        wrong.append(f"the block is for chain {block[0]} in slot {block[2]} at {block[1]}, and should be for {CHAINS + n + 1}, {slot}, {place}")
    for j, (ours, true) in enumerate(zip(block[4 : 4 + GUESSES], end.guess[place].tolist())):
        if ours != true:
            if float(end.guess_lead[place, j]) > CLEAR + 2 * float(end.off[place - 1]):
                wrong.append(f"guess {j + 1} behind place {place} is {ours}, and should be {true}, which leads by {float(end.guess_lead[place, j]):.2f}")
            break  # what follows hangs on it
    board, worst = run.boards[-1], [0.0, 0.0]
    for i in range(LAYERS):
        for r, (seat, b) in enumerate(zip(board.kept.seats, board.stage.chunks[some.rows])):
            places = torch.arange(some.pos if i == SEES_ALL else max(some.pos, place - s.RING), place, device=b.head.device)
            ours = slots.read(seat.kv[i][slot], places % slots.places(seat.kv[i])).float()  # [K, V][2][places][128]
            true = end.kv[i][:, some.pos : place, s.KEY_HEADS_CARD * r : s.KEY_HEADS_CARD * (r + 1)][:, places.cpu() - some.pos].to(ours.device).transpose(1, 2)
            worst[0] = max(worst[0], float(((ours - true).norm(dim=(1, 3)) / true.norm(dim=(1, 3))).max()))
            tail = board.tail
            feature = torch.cat([c.feature.to(ours.device) for c in board.stage.chunks[some.rows]], dim=1)[:, places - some.pos].float()  # all rows' features, for this card's heads
            mixed = arith.normed(torch.einsum("j,jnh->nh", tail.share[r][i], feature)) * tail.norm[r][i]
            exact = torch.stack(drafter_keys_values(mixed, run.context[r][i], tail.k_norm[r][i], int(places[0])).exact).float()
            moved = (kv8.decode(kv8.encode(exact)).float() - exact).norm(dim=(1, 3)) if i == SEES_ALL else 0.0  # by the rounding of that layer's memory
            worst[1] = max(worst[1], float((((ours - exact).norm(dim=(1, 3)) - moved) / exact.norm(dim=(1, 3))).max()))
    if worst[0] > KEY or worst[1] > KERNELS_LINE:
        wrong.append("the drafter's keys and values are OUTSIDE")
    print(f"  the end behind place {place - 1} (chunk of {some.rows}): the word {first[4]}, the block {block[4 : 4 + GUESSES]}, {', '.join(f'{x:.2f}' for x in sure)} sure; the drafter's keys and values off by "
          f"at most {worst[0]:.1e} from the maker's, {worst[1]:.1e} from what our features give, beyond the rounding of layer 2 to 8 bits{''.join('; WRONG: ' + w for w in wrong)}", flush=True)
    return wrong


def main() -> int:
    ask = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ask.add_argument("text")
    ask.add_argument("--stages", type=int, nargs="+", required=True)
    ask.add_argument("--libs", type=Path, required=True)
    ask.add_argument("--chunks", nargs="+", default=list(SIZES))
    ask.add_argument("--cards", type=int, nargs="+", default=[0], help="one device, or the four of a board")
    ask.add_argument("--bits", type=int, default=11, help="of a dense weight")
    ask.add_argument("--pack", type=Path, default=PACKS)
    ask.add_argument("--seeds", type=int, nargs="+", default=[1, 2], help="one more reading by pieces for each")
    args = ask.parse_args()
    torch.set_grad_enabled(False)
    t0 = time.monotonic()

    def note(what: str) -> None:
        print(f"{time.monotonic() - t0:6.1f} s  {what}", flush=True)

    true, end = text(args.text, range(args.stages[0], args.stages[-1])), End.of(args.text)
    chunks = cut_where_known(args.chunks, end)
    note(f"{args.text}, {true.rows} rows; boards begin at {args.stages[:-1]}, the last layer is {args.stages[-1] - 1}; chunks {' '.join(f'{c.live}/{c.rows}' for c in chunks)}")
    devices = tuple(torch.device("cuda", d) for d in (args.cards * s.CARDS)[: s.CARDS])
    run = Through(args, true, chunks, devices)
    note(f"{torch.cuda.get_device_name(devices[0])}; {torch.cuda.memory_reserved(devices[0]) / 2**30:.2f} GiB of torch's on the first device")

    probe, wrong = Probe(true, PLAIN), []
    run.clean(PLAIN)
    for n, some in enumerate(chunks, 1):
        run.plainly(n, some, PLAIN, probe)
        if run.boards[-1].tail:
            wrong += judge_end(run, end, n, some, PLAIN)
    outside = judge(probe, chunks)
    wrong += ["outside the maker's line"] * outside
    note(f"launch by launch: {f'{outside} times OUTSIDE' if outside else 'inside the maker’s line everywhere'}")

    once, said = run.left(PLAIN), run.said(len(chunks), PLAIN) if run.boards[-1].tail else None
    for k, seed in enumerate(args.seeds, 1):
        run.clean(RECORDED)
        order = run.by_pieces(k * len(chunks) + 1, RECORDED, seed)
        now, differ = run.left(RECORDED), []
        differ += [name for name, x in once.items() if now[name] != x]
        if said:
            (first, block, sure), (a, b, c) = said, run.said((k + 1) * len(chunks), RECORDED)
            differ += [what for what, x, y in (("the word", first[3:], a[3:]), ("the block", [block[1], *block[3:]], [b[1], *b[3:]])) if x != y]
            differ += ["how sure"] if max(abs(x - y) for x, y in zip(sure, c)) > TOLD else []
        wrong += differ
        note(f"by pieces, order {seed}: {f'OTHER BITS in {len(differ)} places: ' + ', '.join(differ[:8]) if differ else f'the same bits in {len(once)} buffers'}; {len(order)} pieces: {' '.join(order[:40])} ...")
    for board in run.boards:
        if touched := untouched(board.stage, 0):
            wrong += touched
            print(f"  conversation 0, which nobody reads, has been written to: {', '.join(touched[:6])}")
    note("ALL RIGHT" if not wrong else f"{len(wrong)} things WRONG")
    return 1 if wrong else 0


if __name__ == "__main__":
    raise SystemExit(main())
