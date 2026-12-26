# SPDX-License-Identifier: Apache-2.0
"""The whole model against the maker's text with as many boards as there are: three stages on three boards, or one stage after another on one, in this process or in several.

    relay.py FOLDER --text golden/texts/chat.json --pack PACK --here 0 --cards 0,1,2,3        then --here 1, then --here 2; or --here 0 1 2 --in-turn
    relay.py FOLDER --text golden/texts/chat.json --pack PACK --here 0 1 2 --cards 0,1,2,3/4,5,6,7/8,9,10,11        the whole model at once
    ... --arms plain:read kernels --libs FOLDER --bits 11        both, after one load (ARMS says what each exchanges), the first one with a single pass
    relay.py FOLDER ... --stages 0 3 7 ... --here 0 1 2 ... --in-turn --go-on --seconds 120        on one card, a few layers after another, in as many runs as it takes
    relay.py FOLDER --text golden/texts/chat.json golden/texts/opinion.json ...                several texts after one load
    judge.py FOLDER/chat/plain --text golden/texts/chat.json --golden golden                   compares what an arm has left of a text, without a card

The tokens are the text's, so every stage does the same work whether the others stand beside it or not (`passes`): the text read as a chunk; its prompt read and the rest
written one token a round, which is the maker's test; and rounds of 1, 2, 3 and 8 rows, some with wrong guesses. An arm (plain torch operations, or the kernels in their
places) has a folder of its own for every text, FOLDER/text/arm: what a stage hands on lies there in border{i} until the next one takes it, what its launches leave for the
rows of the golden window in stage{i}.{pass}, the likeliest next tokens of the last stage in words.json, and the chance it gives the text's own next token in chances.json.
With --features also what the drafter sees of every row of the pass `read`, in features.read: guesses.py says how often it guesses rightly with it.
A text the model has written itself, with the `temperature` and `seed` it was drawn by in its file (house/own.py), is only read, in chunks that fit it, and drawn again while it is read:
drawn.json, which looked.py judges; nothing else is kept of it, no launch, no likeliest token, no chance. If more than one answer in it is the model's own, as in a chat of several turns, `answers` names them all: the place of the
first word, how many, the temperature, the seed. With all stages at once there is one pass more, `answer`: the prompt of a text that is not the model's own is read and
the model goes on with its own words.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import time
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import cycle
from pathlib import Path

import torch
from safetensors.torch import save_file

from models.inkling2 import shape as s
from models.inkling2.engine import arith
from models.inkling2.engine.against import Capture
from models.inkling2.engine.build import Wanted
from models.inkling2.engine.engine import Engine, Rows
from models.inkling2.engine.exchange import HALVES, exchange
from models.inkling2.engine.handoff import Ledger
from models.inkling2.engine.stage import nothing
from models.inkling2.engine.watch import WATCH
from models.inkling2.sampling import filtered, gumbel, place_seed
from models.inkling2.talk import Sampling

LOADING = 240.0  # seconds for the weights of all stages that are here
ANSWER = 40  # tokens the model writes by itself
TOGETHER = 64  # words drawn at once: their noise takes about 100 MB of a card for a moment
NAMES = ("read", "rounds1", "wrote", "rounds8", "rounds2", "rounds3", "guessed", "few", "answer")
ARMS = {  # the kernels that take the places of plain launches in a round and in a chunk; every arm adds its own to those that stand
    "plain": (frozenset(), frozenset()),
    "kernels": (frozenset({"wide", "attend", "out", "settle", "experts"}), frozenset({"wide", "attend", "out"})),
    "reading": (frozenset(), frozenset({"experts"})),
    "moves": (frozenset(), frozenset({"move"})),
    "halves": (HALVES, frozenset()),
    "all": (frozenset({"wide", "attend", "out", "settle", "experts"}), frozenset({"wide", "attend", "out", "experts", "move"})),  # those above but the halves, at once
}
MOST = {"halves": 4}  # rows in a round of that arm, where it is less than eight
GUESSED = ((8, 3), (3, 1), (2, 1), (8, 5), (3, 2), (2, 2), (2, 2))  # rounds with wrong guesses: rows, and how many of them are the text's; again and again
FEW = ((4, 3), (3, 1), (2, 1), (4, 2), (3, 2), (4, 1), (2, 2))  # the same with at most four rows


@dataclass(frozen=True)
class Piece:
    """Tokens fed at place `at` of the conversation. The first `stand` of them are the text's, the next one is not. rows: read as a chunk of that size; None: a round."""

    at: int
    tokens: list[int]
    stand: int
    rows: int | None


@dataclass(frozen=True)
class Pass:
    """One way through the text. fresh: from an empty slot; otherwise the conversation goes back to the first piece's place and what the pass before left stands before it."""

    name: str
    fresh: bool
    pieces: list[Piece]


def sized(word: str) -> tuple[int, int]:
    """A chunk's size and how many of its rows are live: `1024` or `1024:900`."""
    size, _, live = word.partition(":")
    chunk = int(size), int(live or size)
    if chunk[0] not in s.CHUNKS or not 0 < chunk[1] <= chunk[0]:
        raise argparse.ArgumentTypeError(f"{word}: a chunk has {s.CHUNKS} rows and at least one of them is live")
    return chunk


def fitting(n: int) -> list[tuple[int, int]]:
    """Sizes for n tokens: the largest chunk as long as more is left than it holds, and for the rest the smallest that holds it."""
    most = max(s.CHUNKS)
    whole = (n - 1) // most
    rest = n - whole * most
    return [(most, most)] * whole + [(min(size for size in s.CHUNKS if size >= rest), rest)]


def passes(tokens: Sequence[int], back: int, prompt: int, sizes: Sequence[tuple[int, int]] = ()) -> list[Pass]:
    """back: the place to which a conversation goes back, the first row of the golden window: at most 29 rows of the text behind it (the rings of the convolutions hold 32).
    prompt: how many of the tokens were given; the others are the answer that the maker's test expects. sizes: of the chunks a text is read with, in their order (`sized`);
    without them those that fit it."""
    end, short = len(tokens), len(tokens) <= s.CHUNKS[-1]
    if end - back > s.HISTORY - (s.TAPS - 1):
        raise ValueError(f"from {end} back to {back}: the rings hold {s.HISTORY} rows")

    def rounds(first: int, rows: int) -> list[Piece]:
        return [Piece(a, list(tokens[a : a + rows]), min(rows, end - a), None) for a in range(first, end, rows)]

    def guessed(sizes: Sequence[tuple[int, int]]) -> list[Piece]:
        pieces, at, again = [], back, cycle(sizes)
        while at < end:
            rows, stand = next(again)
            some = list(tokens[at : at + rows])
            if stand < len(some):
                some[stand] = (some[stand] + 1000) % s.TOKENS
            pieces.append(Piece(at, some, min(stand, len(some)), None))
            at += pieces[-1].stand
        return pieces

    def chunks(n: int) -> list[Piece]:
        pieces, at = [], 0
        for size, live in sizes or fitting(n):
            pieces.append(Piece(at, list(tokens[at : min(at + live, n)]), min(live, n - at), size))
            at += live
            if at >= n:
                return pieces
        raise ValueError(f"chunks of {sizes} hold {at} tokens and not {n}")

    return [
        Pass("read", True, chunks(end)),
        Pass("rounds1", False, rounds(back, 1)),  # on what the last chunk has left in the slot
        Pass("wrote", True, [*chunks(prompt), *rounds(prompt, 1)]),
        Pass("rounds8", short, rounds(0 if short else back, 8)),  # a short text is written from its first row on
        Pass("rounds2", False, rounds(back, 2)),
        Pass("rounds3", False, rounds(back, 3)),
        Pass("guessed", False, guessed(GUESSED)),
        Pass("few", False, guessed(FEW)),
    ]


@dataclass(frozen=True)
class Answer:
    """Words the model has written itself, at the places `start` to `stop` - 1 of a text, and how they were drawn."""

    start: int
    stop: int
    how: Sampling

    def rows(self, at: int, live: int) -> range:
        """The rows of a chunk behind which they were drawn: its first row stands at place `at`, and so many are live."""
        return range(max(self.start - 1 - at, 0), min(self.stop - 1 - at, live))


@dataclass(frozen=True)
class Text:
    """A text of the golden files up to the end of its last window. prompt: how many of its tokens were given, the others are an answer. passes: all ways through it.
    own: how the last answer was drawn, if the model itself has written it; of such a text only the words count, and its one way is to be read, in chunks of its own size. answers: all that it has
    written there."""

    name: str
    tokens: list[int]
    window: range
    prompt: int
    passes: list[Pass]
    own: Sampling | None
    answers: tuple[Answer, ...] = ()

    @classmethod
    def of(cls, path: Path, sizes: Sequence[tuple[int, int]]) -> Text:
        said = json.loads(path.read_text())
        window, prompt = range(*said["windows"][-1]), len(said["tokens"]) - said["written"]
        tokens, alone = said["tokens"][: window.stop], [(prompt, said["written"], said["temperature"], said["seed"])] if "seed" in said else []
        answers = tuple(Answer(start, start + n, Sampling(temperature, 1.0, 0, 0.0, seed)) for start, n, temperature, seed in said.get("answers", alone))
        own = answers[-1].how if answers else None
        ways = passes(tokens, window.start, prompt, () if own else sizes)
        return cls(said["name"], tokens, window, prompt, [one for one in ways if one.name == "read"] if own else ways, own, answers)


@dataclass(frozen=True)
class Arm:
    """One of ARMS and the passes it makes."""

    name: str
    passes: frozenset[str]

    @classmethod
    def of(cls, word: str, usual: Sequence[str]) -> Arm:
        """`kernels`, which makes the usual passes, or `plain:read,rounds1` with some of its own."""
        name, own, some = word.partition(":")
        arm = cls(name, frozenset(some.split(",") if own else usual))
        if name not in ARMS or not arm.passes <= set(NAMES):
            raise ValueError(f"{word}: an arm is one of {list(ARMS)}, its passes are of {NAMES}")
        return arm

    def mark(self, folder: Path, stage: int) -> Path:
        """The last thing that is written of this arm's work in a stage: which passes lie there whole."""
        return folder / self.name / f"stage{stage}.done"

    def stands(self, folder: Path, stage: int) -> bool:
        return self.mark(folder, stage).exists() and self.passes <= set(self.mark(folder, stage).read_text().split())

    def fits(self, text: Text) -> None:
        most = MOST.get(self.name, s.ROWS)
        if long := [one.name for one in text.passes if one.name in self.passes and any(p.rows is None and len(p.tokens) > most for p in one.pieces)]:
            raise ValueError(f"{self.name} writes at most {most} rows a round; not for it: {long}")


Said = dict[str, list[tuple[int, list[int], list[float]]]]  # pass -> (row, the five likeliest tokens after it, their logits)


def quarters(engine: Engine, rows: int, some: range) -> list[torch.Tensor]:
    """The logits after these rows of the chunk that was read last, on each card those of its quarter of the vocabulary."""
    last, own, found = engine.stages[-1], rows // s.CARDS, []
    for card in last.cards:
        x = torch.cat([b.feature[-1][max(some.start - own * r, 0) : max(some.stop - own * r, 0)].to(card.device) for r, b in enumerate(last.chunks[rows])])
        found.append(arith.logits(x.float(), last.weights.end(card.r).head.float())[:, : max(0, s.TOKENS - s.HEAD_ROWS * card.r)])
    return found


def chances(engine: Engine, rows: int, following: Sequence[int]) -> list[float]:
    """After the first rows of the chunk that was read last, as many as there are tokens in `following`: the natural logarithm of the chance the model gives that token."""
    found = []
    for a in range(0, len(following), 256):
        token = torch.tensor(following[a : a + 256])
        logit, sums = torch.full((len(token),), math.nan), []
        for r, y in enumerate(quarters(engine, rows, range(a, a + len(token)))):
            here = ((token >= s.HEAD_ROWS * r) & (token < s.HEAD_ROWS * r + y.shape[1])).nonzero().flatten()
            logit[here] = y[here.to(y.device), (token[here] - s.HEAD_ROWS * r).to(y.device)].cpu()
            sums.append(y.logsumexp(dim=1).cpu())
        found += (logit - torch.stack(sums).logsumexp(dim=0)).tolist()
    return found


def drawn(engine: Engine, rows: int, some: range, at: int, how: Sampling, stood: Sequence[int]) -> list[tuple[int, float]]:
    """The tokens that the rule of sampling.py draws after these rows of the chunk that was read last, whose first row stands at place `at` of the text; and how far behind each of them the
    token lies that `stood` there: 0 where it is the same, near 0 where the call was close. Many rows together: choose_on_cards takes 34 ms for one (RTX 3090)."""
    if filtered(how):
        raise ValueError(f"{how}: only words drawn from the whole vocabulary are drawn again here")
    found: list[tuple[int, float]] = []
    for a in range(some.start, some.stop, TOGETHER):
        part = range(a, min(a + TOGETHER, some.stop))
        seeds, then = torch.tensor([[place_seed(how.seed, at + row + 1)] for row in part]), torch.tensor(stood[a - some.start : part.stop - some.start])
        behind, tops, tokens = torch.full((len(part),), math.nan), [], []
        for r, y in enumerate(quarters(engine, rows, part)):
            first = s.HEAD_ROWS * r
            score = y / how.temperature + gumbel(seeds.to(y.device), torch.arange(first, first + y.shape[1], device=y.device)) if how.temperature else y
            top, token = score.max(dim=1)
            here = ((then >= first) & (then < first + y.shape[1])).nonzero().flatten()
            behind[here] = score[here.to(y.device), (then[here] - first).to(y.device)].cpu()
            tops.append(top.cpu())
            tokens.append(first + token.cpu())
        best, card = torch.stack(tops).max(dim=0)  # of equal ones the first: the lower token
        found += zip(torch.stack(tokens)[card, torch.arange(len(part))].tolist(), (best - behind).tolist(), strict=True)
    return found


def features(engine: Engine, rows: int, live: int) -> torch.Tensor:
    """What the drafter sees of the first rows of the chunk that was read last: FP16 [8, live, hidden]."""
    return torch.cat([b.feature.cpu() for b in engine.stages[-1].chunks[rows]], dim=1)[:, :live]


def run(engine: Engine, work: Sequence[Pass], text: Text, slot: int, folder: Path, drafts: bool) -> Said:
    """All passes through the stages that are here. Keeps what the launches leave behind, a file a stage and pass; `drafts`: and the drafter's features of the text as it is read."""
    said: Said = {}
    chance: dict[str, list[tuple[int, float]]] = {}
    chat, stand = engine.start(slot), dict[int, dict[int, torch.Tensor]]()
    for one in work:
        t0 = time.monotonic()
        if one.fresh:
            chat, stand = engine.start(slot), {}
        before = {layer: {row: pick for row, pick in by.items() if row < one.pieces[0].at} for layer, by in stand.items()}  # the experts of the rows that stand there from the pass before
        capture = Capture(text.window, engine.stages[0].layers[0], picks=before) if text.own is None else None
        engine.probe = nothing if capture is None else capture
        rows: dict[int, tuple[list[int], list[float]]] = {}
        seen: list[torch.Tensor] = []
        again: list[tuple[int, int, int, float]] = []  # of the model's own answer: place, the word that stands there, the word drawn now, how far the first lies behind the second
        true = {p.at + i: token for p in one.pieces for i, token in enumerate(p.tokens[: p.stand])}
        for p in one.pieces:
            del chat.tokens[p.at :]
            if len(chat.tokens) != p.at:
                raise ValueError(f"{one.name} goes on at place {p.at}, and only {len(chat.tokens)} stand before it")
            if p.rows:
                best = engine.read(chat, p.tokens, (p.rows,), Rows.NONE if text.own else Rows.ALL)  # the head on every row of 130,000 would take longer than the last layers
                if engine.speaks:
                    if not text.own:
                        chance.setdefault(one.name, []).extend(enumerate(chances(engine, p.rows, [true[p.at + i + 1] for i in range(p.stand) if p.at + i + 1 in true]), p.at))
                    if drafts and one.name == "read":
                        seen.append(features(engine, p.rows, p.stand))
                    for answer in text.answers:
                        some = answer.rows(p.at, p.stand)
                        stood = [true[p.at + row + 1] for row in some]
                        again += [(p.at + row + 1, then, *new) for row, then, new in zip(some, stood, drawn(engine, p.rows, some, p.at, answer.how, stood))]
            else:
                best = engine.write(chat, p.tokens)
                chat.tokens += p.tokens[: p.stand]
            rows |= {p.at + i: (list(b.ids), list(b.logits)) for i, b in enumerate(best[: p.stand])}
        took = time.monotonic() - t0
        if capture is not None:
            stand = capture.picks
            for stage in engine.stages:
                capture.only(stage.layers).save(folder / f"stage{stage.index}.{one.name}.safetensors")
        if engine.speaks:
            said[one.name] = [(row, *rows[row]) for row in sorted(rows)]
        if seen:
            save_file({"feature": torch.cat(seen, dim=1)}, folder / f"features.{one.name}.safetensors")
        if again:
            (folder / "drawn.json").write_text(json.dumps(again))
            others = sorted(by for _, stood, now, by in again if stood != now)
            note(f"{len(others)} of the {len(again)} words of {text.name}'s answer are drawn otherwise now" + (f", they lay {', '.join(f'{by:.2g}' for by in others)} behind" if others else ""))
        note(f"{one.name}: {len(one.pieces)} pieces in {took:.1f} s, kept in {time.monotonic() - t0 - took:.1f} s")
    if chance:
        (folder / "chances.json").write_text(json.dumps(chance))
    return said


def answered(engine: Engine, prompt: list[int], longest: int, slot: int) -> list[tuple[int, list[int], list[float]]]:
    """The model's own words behind the prompt, a round of one row each: the likeliest tokens after every place from the prompt's last one on. The first of them stands at
    the next place."""
    chat, t0 = engine.start(slot), time.monotonic()
    best, rows = engine.read(chat, prompt)[-1], []
    read = time.monotonic() - t0
    while True:
        rows.append((len(chat.tokens) - 1, list(best.ids), list(best.logits)))
        if best.ids[0] == s.END_TOKEN or len(rows) == longest:
            break
        token = best.ids[0]
        best = engine.write(chat, [token])[0]
        chat.tokens.append(token)
    note(f"answer: {len(prompt)} tokens read in {read:.2f} s, {len(rows)} written in {time.monotonic() - t0 - read:.2f} s")
    return rows


def note(what: str) -> None:
    print(time.strftime("%H:%M:%SZ", time.gmtime()), what, flush=True)


def memory(engine: Engine) -> str:
    return ", ".join(f"{torch.cuda.mem_get_info(c.device)[0] / 2**30:.2f}" for stage in engine.stages for c in stage.cards)


def relay(wanted: Wanted, stages: range, texts: Sequence[Text], slot: int, folder: Path, arms: Sequence[Arm], go_on: bool, drafts: bool) -> None:
    """The stages `stages` in one engine, which needs a board for each or one that holds them all. Every arm does all the work with every text. go_on: where the work lies there
    already an arm only gives its kernels to the arms behind it."""
    t0, who = time.monotonic(), f"stages {stages[0]} to {stages[-1]}"
    used = [p for text in texts for one in text.passes for p in one.pieces if any(one.name in arm.passes for arm in arms)]
    largest, longest = max(p.rows or 0 for p in used), max(p.at + (p.rows or s.ROWS) for p in used) + ANSWER
    WATCH.step(f"loading the packs of {who}", LOADING)
    engine = wanted.engine(slot + 1, math.ceil(longest / s.CHUNKS[0]) * s.CHUNKS[0], max(largest, s.CHUNKS[-1]), stages)
    WATCH.rest()
    note(f"{who}, layers {engine.stages[0].layers[0]} to {engine.stages[-1].layers[-1]}, ready in {time.monotonic() - t0:.1f} s; GiB free on each card: {memory(engine)}")
    for arm in arms:
        t1, (write, read) = time.monotonic(), ARMS[arm.name]
        if write or read:
            WATCH.step("the kernels' own order of the weights", LOADING)
            exchange(engine, write, read, wanted.libs, wanted.bits)
            WATCH.rest()
            note(f"from here on by kernels: writing {' '.join(sorted(write)) or 'as before'}, reading {' '.join(sorted(read)) or 'as before'}, ready in {time.monotonic() - t1:.1f} s; GiB free: {memory(engine)}")
        for text in texts:
            work(engine, stages, len(wanted.cut.first), text, slot, folder / text.name, arm, go_on, drafts)
        note(f"{arm.name}, {who}: done in {time.monotonic() - t1:.1f} s, {time.monotonic() - t0:.1f} s from the start; GiB free: {memory(engine)}")


def work(engine: Engine, stages: range, all_stages: int, text: Text, slot: int, folder: Path, arm: Arm, go_on: bool, drafts: bool) -> None:
    """All that an arm does with a text in the stages that are here; what it leaves lies in the arm's folder."""
    mine, t0 = folder / arm.name, time.monotonic()
    mine.mkdir(parents=True, exist_ok=True)
    if go_on and all(arm.stands(folder, stage) for stage in stages):
        note(f"{text.name}, {arm.name}: done before")
        return
    behind = Ledger() if stages[-1] + 1 < all_stages else None
    engine.between(Ledger.load(mine / f"border{stages[0]}.safetensors") if stages[0] else None, behind)
    said = run(engine, [one for one in text.passes if one.name in arm.passes], text, slot, mine, drafts)
    if "answer" in arm.passes and engine.speaks and stages[0] == 0 and text.own is None:
        engine.probe = nothing
        said["answer"] = answered(engine, text.tokens[: text.prompt], ANSWER, slot)
    if behind:
        behind.save(mine / f"border{stages[-1] + 1}.safetensors")
    if said:
        (mine / "words.json").write_text(json.dumps(said))
    for stage in stages:
        arm.mark(folder, stage).write_text(" ".join(sorted(arm.passes)))
    note(f"{text.name}, {arm.name}: done in {time.monotonic() - t0:.1f} s")


def main() -> int:
    ask = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ask.add_argument("folder", type=Path)
    ask.add_argument("--text", type=Path, nargs="+", required=True, help="one after another, after one load")
    ask.add_argument("--here", type=int, nargs="+", required=True, help="the stages that run now")
    ask.add_argument("--in-turn", action="store_true", help="one stage after another, each alone on its cards; otherwise all of them stand at once and hand on directly")
    ask.add_argument("--seconds", type=float, default=math.inf, help="in turn: no further stage is begun that would not end within so many seconds, if it takes as long as the longest before it")
    ask.add_argument("--go-on", action="store_true", help="leave out the stages whose work lies in the folder already, done by a run before this one")
    ask.add_argument("--chunks", type=sized, nargs="+", default=[], help="sizes of the chunks a text is read with, in this order, 1024:900 for one with 900 live rows; without them, and always for the model's own texts, those that fit it")
    ask.add_argument("--slot", type=int, default=0, help="the conversation's place on the cards; those before it stay empty")
    ask.add_argument("--passes", choices=NAMES, nargs="+", default=[name for name in NAMES if name != "few"], help="few: only for an arm that cannot do `guessed`")
    ask.add_argument("--arms", nargs="+", default=["plain"], help=f"of {', '.join(ARMS)}, in this order, because there is no way back from a kernel; those other than plain need --libs. NAME:PASS,PASS: with other passes than --passes says")
    ask.add_argument("--features", action="store_true", help="keep what the drafter sees of every row of the pass `read`: 74 KB a row")
    Wanted.options(ask)
    args = ask.parse_args()
    torch.set_grad_enabled(False)
    args.held = True
    wanted, texts, arms = Wanted.of(args), [Text.of(path, args.chunks) for path in args.text], [Arm.of(word, args.passes) for word in args.arms]
    if len({text.name for text in texts}) < len(texts):
        raise SystemExit(f"the same text twice: {[text.name for text in texts]}")
    for arm in arms:
        for text in texts:
            arm.fits(text)
    here = range(args.here[0], args.here[-1] + 1)
    if list(here) != args.here:
        raise SystemExit(f"stages one behind the other, not {args.here}")
    order = [list(ARMS).index(arm.name) for arm in arms]
    if order != sorted(set(order)) or (order != [0] and wanted.libs is None) or wanted.write or wanted.read:
        raise SystemExit(f"arms {args.arms} (of {list(ARMS)}, in this order, instead of --write-kernels and --read-kernels), libraries {wanted.libs}")
    args.folder.mkdir(parents=True, exist_ok=True)
    began, longest = time.monotonic(), 0.0
    for group in [range(i, i + 1) for i in here] if args.in_turn else [here]:
        t0 = time.monotonic()
        if args.go_on and all(arm.stands(args.folder / text.name, stage) for text in texts for arm in arms for stage in group):
            note(f"stages {group[0]} to {group[-1]}: done before")
            continue
        if t0 - began + longest > args.seconds:
            note(f"NOT RUN, no time left: stages {group[0]} to {here[-1]}")
            return 3
        relay(wanted, group, texts, args.slot, args.folder, arms, args.go_on, args.features)
        gc.collect()
        torch.cuda.empty_cache()
        longest = max(longest, time.monotonic() - t0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
