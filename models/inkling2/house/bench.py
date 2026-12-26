# SPDX-License-Identifier: Apache-2.0
"""The bench: how fast the server reads and writes, asked over HTTP as a client asks.

    python -m models.inkling2.house.bench http://127.0.0.1:18046 LAW.txt OUT.jsonl reads|write|chats|more|beside|back... [--until EPOCH] [--divide 1] [--keep FOLDER]
    python -m models.inkling2.house.bench --show OUT.jsonl [FOLDER]        its tables; with the folder of the other server's bench (reads, write, chats .jsonl) its figures stand beside ours

reads  cold reads of 1,024 to 420,387 tokens, twice each; three chats of 128,000 tokens with a turn of 877 and one of 4,181 new tokens each
write  answers of up to 500 tokens in prose, law, code (no thinking) and reasoning (thinking), two questions of each, at temperature 0 and 1, behind 1K, 61K, 128K and 252K tokens. From 61K on
       the answers of a context are the turns of one chat; those that think are a chat of their own, because this model's chat says at its beginning how much to think
chats  1 to 4 chats at once at 1,024 and at 127,642 tokens, twice: all read together, then all write 768 tokens of law together

Three parts are our own, for work that runs side by side; together they take about three minutes:

more   8 chats at once at 1,024 and at 61,440 tokens: all read together, then all write 384 tokens of law together, then 6 of them. For a server that works on 8 turns at once
beside a chat of 61,440 tokens is asked on, with 113, 877, 2,280 and 5,000 new tokens, while no other, two others and three others write 768 tokens of law behind as many: when its first word comes,
       and the longest pause between two words that one of the others hears meanwhile. Behind `more` the chats of that part are used
back   a chat of 128,000 tokens is asked on with 877 new tokens while two others write: as it lies on the cards, and behind that answer once more when 8 other chats at once have had all the seats and
       it comes back from the machine's memory: how much of it is read, when its first word comes, and the longest pause that the others hear

The file holds numbers and digests, no text and no token. With --keep the chats of the parts `write` and `back` lie in FOLDER, a file each, as house/own.py leaves its answers: the tokens and where the model's
own words stand in them, so that every word can be drawn again on one card (engine/relay.py). They are what the model has written: never into git. A group is written when it is whole; run again, what is there is not asked again. No group begins that might not end before --until:
exit 4. Exit 0: all is there. Whatever the server does wrong (a cold prompt with remembered tokens, a wrong count) ends the bench. --divide: lengths are divided by this, for a trial.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import statistics
import sys
import threading
import time
import urllib.request
from collections import defaultdict
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from itertools import pairwise
from pathlib import Path

from models.inkling2.house.client import NAME, Client
from models.inkling2.server.marks import Mark

READS = (1024, 16384, 61440, 94208, 127642, 251893, 420387)
CONTEXTS = (1024, 61440, 127642, 251893)
STANDING, CHAT, TURNS, ANSWER = 61_440, 128_000, ((877, 4181), (4181, 877), (877, 4181)), 205
MORE, FOLLOW, WRITERS = (8, 6), (113, 877, 2280, 5000), (0, 2, 3)
BACK, ASKED_ON = ("as it lies on the cards", "brought back"), 64  # tokens of its answer
SLOW = 6500.0  # tokens a second: a careful guess, only for --until
WINDOW = 16  # as house/own.py says it of its texts
SHORT = 10_000  # tokens: of the parts with several chats at once every chat of so many is kept, of longer ones a few, or the look-up would read millions
PARTS = ("reads", "write", "chats", "more", "beside", "back")
ASKED = {
    "prose": ("Write a long essay for a general reader on how the postal service changed trade between distant towns.",
              "Write a detailed short story about a clockmaker who is asked to repair a clock that runs backwards."),
    "law": ("Explain, for a first-year law student, the elements of negligence, with one worked example for each.",
            "Draft a memorandum on personal jurisdiction over an out-of-state seller.",
            "Write a short brief that argues both sides of whether an oral promise to leave land in a will can be enforced.",
            "Explain, for a first-year law student, the difference between a condition and a covenant."),
    "code": ("Write a Python class for a bounded priority queue with type hints and docstrings, then unit tests for it with unittest.",
             "Write a C function that reverses the words of a sentence in place, then a small test program."),
    "reasoning": ("How many five-digit numbers have digits that never decrease from left to right? Prove your count.",
                  "A clock loses four minutes every hour. It is set right at noon on Monday. When does it next show the right time?"),
}


@dataclass(frozen=True)
class Answer:
    began: float  # by the machine's clock, for whoever lays the cards' own telemetry beside it
    first: float  # seconds from sending to the first piece
    writing: float  # from the first piece to the last
    prompt: int
    remembered: int
    out: int
    first_piece: int  # tokens
    pieces: int
    digest: str


Own = tuple[int, int, float, int]  # of an answer the place of its first word in the chat, how many there are, the temperature and the seed


@dataclass(frozen=True)
class Said:
    answer: Answer
    ids: tuple[int, ...]
    asked: float  # and when its pieces came, by this process's own clock
    came: tuple[float, ...]
    own: tuple[Own, ...]  # of every answer in the chat so far, this one the last


@dataclass(frozen=True)
class Rounds:
    living: int
    dead: int

    def __sub__(self, other: Rounds) -> Rounds:
        return Rounds(self.living - other.living, self.dead - other.dead)


class Asker(Client):
    def rounds(self) -> Rounds:
        """When nothing is at work any more."""
        self.quiet(60)
        counts = [(int(words), int(float(n))) for words, n in re.findall(r'^inkling:rounds_total\{.*words="(\d+)"\} (\S+)$', self.get("/metrics"), re.M)]
        return Rounds(sum(n for words, n in counts if words), sum(n for words, n in counts if not words))

    def post(self, path: str, body: dict[str, object]) -> list[int]:
        request = urllib.request.Request(self.url + path, json.dumps(body).encode(), {"content-type": "application/json"})
        with urllib.request.urlopen(request, timeout=300) as reply:
            tokens: list[int] = json.load(reply)["tokens"]
            return tokens

    def tokens(self, text: str) -> list[int]:
        return self.post("/tokenize", {"model": NAME, "prompt": text})

    def before_a_question(self, thinking: bool) -> list[int]:
        whole = self.post("/tokenize", {"model": NAME, "messages": [{"role": "user", "content": ""}], "chat_template_kwargs": {"thinking": thinking}})
        if whole[-3:] != [*USER, Mark.END_MESSAGE]:
            raise RuntimeError(f"a chat with an empty question ends with {whole[-3:]}")
        return whole[:-1]

    def say(self, prompt: list[int], most: int, temperature: float = 0.0, seed: int = 1, to_the_end: bool = False, gate: threading.Barrier | None = None,
            came: list[float] | None = None, before: Said | None = None) -> Said:
        """came: a list of the caller's that grows with the pieces, for whoever wants to know how far it is. before: the answer that this chat goes on from."""
        body = {"model": NAME, "prompt": prompt, "max_tokens": most, "temperature": temperature, "seed": seed, "ignore_eos": to_the_end, "return_token_ids": True, "stream": True,
                "stream_options": {"include_usage": True}}
        request = urllib.request.Request(self.url + "/v1/completions", json.dumps(body).encode(), {"content-type": "application/json"})
        ids, times, sizes, usage = list[int](), list[float]() if came is None else came, list[int](), dict[str, int]()
        if gate:
            gate.wait()
        began, start = time.time(), time.perf_counter()
        with urllib.request.urlopen(request, timeout=900) as reply:
            for line in reply:
                now = time.perf_counter()
                if not line.startswith(b"data: {"):
                    continue
                piece = json.loads(line[6:])
                if "error" in piece:
                    raise RuntimeError(str(piece["error"]))
                for choice in piece["choices"]:
                    if got := choice.get("token_ids"):
                        ids += got
                        times.append(now)
                        sizes.append(len(got))
                if told := piece.get("usage"):
                    usage = {"prompt": told["prompt_tokens"], "out": told["completion_tokens"], "remembered": told["prompt_tokens_details"]["cached_tokens"]}
        if usage.get("prompt") != len(prompt) or usage["out"] != len(ids) or len(times) < 2 or (to_the_end and len(ids) != most):
            raise RuntimeError(f"the counts do not agree: {len(prompt)} asked, {len(ids)} of {most} written in {len(times)} pieces, {usage}")
        digest = hashlib.sha256(json.dumps(ids).encode()).hexdigest()[:16]
        return Said(Answer(began, times[0] - start, times[-1] - times[0], len(prompt), usage["remembered"], len(ids), sizes[0], len(times), digest), tuple(ids), start, tuple(times),
                    (*(before.own if before else ()), (len(prompt), len(ids), temperature, seed)))


USER = [int(Mark.MESSAGE_USER), int(Mark.CONTENT_TEXT)]


def longest_pause(came: Sequence[float], begin: float, end: float) -> float:
    """Between two pieces of an answer, of all such times that touch the one from begin to end."""
    return max((later - one for one, later in pairwise(came) if later > begin and one < end), default=0.0)


class Bench:
    def __init__(self, asker: Asker, law: Path, out: Path, until: float, divide: int, kept: Path | None = None) -> None:
        self.a, self.out, self.until, self.divide, self.kept = asker, out, until, divide, kept
        text = law.read_text()
        self.law = [t for i in range(0, len(text), 1_000_000) for t in asker.tokens(text[i : i + 1_000_000])]
        self.head = {thinking: asker.before_a_question(thinking) for thinking in (False, True)}
        self.done = {json.loads(line)["group"] for line in out.read_text().splitlines()} if out.exists() else set[str]()
        self.standing = list[tuple[list[int], Said]]()  # chats of 61,440 tokens and what was said last in them
        self.at = int(time.time()) * 7919  # a run that goes on asks other places of the statute than the one before it: they are cold
        if not out.exists():
            self.write("head", [{"what": "head", "characters a token": len(text) / len(self.law), "divided by": divide}])

    def cut(self, n: int) -> list[int]:
        """The next n tokens of the statute, from a place of its own."""
        self.at = (self.at + 61_001) % len(self.law)
        ring = self.law * (n // len(self.law) + 2)
        return ring[self.at : self.at + n]

    def opening(self, n: int, words: str = "Summarize this.", thinking: bool = False) -> list[int]:
        head, tail = self.head[thinking], [*self.a.tokens("\n\n" + words), int(Mark.END_MESSAGE)]
        return [*head, *self.cut(n // self.divide - len(head) - len(tail)), *tail]

    @staticmethod
    def next(chat: list[int], said: Said, words: list[int]) -> list[int]:
        end = int(Mark.CONTENT_MODEL_END_SAMPLING)
        ends = [] if said.ids[-1] == end else [end] if said.ids[-1] == Mark.END_MESSAGE else [int(Mark.END_MESSAGE), end]
        return [*chat, *said.ids, *ends, *USER, *words, int(Mark.END_MESSAGE)]

    def follow(self, chat: list[int], said: Said, new: int, words: list[int]) -> list[int]:
        """The chat goes on with so many new tokens."""
        return self.next(chat, said, [*self.cut(max(new // self.divide - len(words) - 5, 1)), *words])

    def write(self, group: str, rows: list[dict[str, object]]) -> None:
        with self.out.open("a") as f:
            f.writelines(json.dumps({"group": group} | row) + "\n" for row in rows)
        self.done.add(group)
        print(f"{time.strftime('%H:%M:%SZ', time.gmtime())} {group}", flush=True)

    def keep(self, name: str, chat: list[int], said: Said) -> None:
        """Writes the chat down up to the end of this answer, for whoever draws its words again (the filename records the context and temperature)."""
        if not self.kept:
            return
        self.kept.mkdir(parents=True, exist_ok=True)
        tokens, (_, written, temperature, seed) = [*chat, *said.ids], said.own[-1]
        text = {"name": name, "source": "written by this model, asked by house/bench.py", "tokens": tokens, "written": written, "windows": [[len(tokens) - WINDOW, len(tokens)]],
                "temperature": temperature, "seed": seed, "answers": said.own}
        (self.kept / f"{name}.json").write_text(json.dumps(text))

    def due(self, group: str, seconds: float) -> bool:
        if group in self.done:
            return False
        if time.time() + seconds > self.until:
            print(f"NOT WHOLE: {group} might not end in time; the same line again asks for the rest", flush=True)
            sys.exit(4)
        return True

    def cold(self, prompt: list[int], most: int) -> Said:
        """Every chat begins with the same few marks; a short one that ended there before may have left them in its seat."""
        said = self.a.say(prompt, most, to_the_end=True)
        if said.answer.remembered > max(map(len, self.head.values())):
            raise RuntimeError(f"{said.answer.remembered} tokens of a cold prompt were remembered")
        return said

    def warm(self) -> None:
        """Nothing here is written down: a long read, one of every size of chunk, a turn, two chats at once."""
        chat = self.opening(CHAT)
        said = self.cold(chat, 64)
        for n in (63, 877, 4181):
            chat = self.next(chat, said, self.cut(max(n // self.divide, 1)))
            said = self.a.say(chat, 64, to_the_end=True)
        self.together([self.opening(1024) for _ in range(2)], 16)

    def reads(self) -> None:
        for rep, sizes in ((1, READS), (2, READS[::-1])):
            for n in sizes:
                if self.due(f"read {n} {rep}", n / SLOW + 5):
                    self.write(f"read {n} {rep}", [{"what": "read", "context": n} | asdict(self.cold(self.opening(n), 16).answer)])
        for rep, turns in enumerate(TURNS, 1):
            if self.due(f"turns {rep}", CHAT / SLOW + 10):
                chat, words = self.opening(CHAT), self.a.tokens("\n\nAnd what does this add?")
                said = self.cold(chat, ANSWER)
                rows: list[dict[str, object]] = [{"what": "read", "context": CHAT} | asdict(said.answer)]
                for n in turns:
                    chat = self.follow(chat, said, n, words)
                    said = self.a.say(chat, ANSWER, to_the_end=True)
                    rows.append({"what": "turn", "context": CHAT, "new": n} | asdict(said.answer))
                self.write(f"turns {rep}", rows)

    def written(self) -> None:
        for n in CONTEXTS:
            for temperature in (0, 1):
                for thinking, kinds in ((False, (("prose", 0), ("law", 0), ("code", 0), ("code", 1), ("law", 1), ("prose", 1))), (True, (("reasoning", 0), ("reasoning", 1)))):
                    group = f"write {n} T{temperature}" + (" thinking" if thinking else "")
                    if not self.due(group, n / SLOW + 10 * len(kinds)):
                        continue
                    rows, one_chat = list[dict[str, object]](), n > 1024
                    chat = self.opening(n, thinking=thinking)
                    said = self.cold(chat, 16) if one_chat else None
                    for kind, i in kinds:
                        chat = self.next(chat, said, self.a.tokens("\n\n" + ASKED[kind][i])) if said else self.opening(n, ASKED[kind][i], thinking)
                        before = self.a.rounds()
                        now = self.a.say(chat, 500, temperature, seed=i + 1, before=said)
                        said = now if one_chat else None
                        if not one_chat or (kind, i) == kinds[-1]:
                            self.keep(f"bench-{n}-t{temperature}{'-thinking' * thinking}{'' if one_chat else f'-{kind}-{i}'}", chat, now)
                        rows.append({"what": "write", "context": n, "kind": kind, "temperature": temperature} | asdict(self.a.rounds() - before) | asdict(now.answer))
                    self.write(group, rows)

    def together(self, prompts: list[list[int]], most: int, before: Sequence[Said | None] = ()) -> list[Said]:
        gate = threading.Barrier(len(prompts))
        with ThreadPoolExecutor(len(prompts)) as pool:
            return [job.result() for job in [pool.submit(self.a.say, p, most, to_the_end=True, gate=gate, before=b) for p, b in zip(prompts, before or [None] * len(prompts), strict=True)]]

    def chats(self) -> None:
        for rep, numbers in ((1, (1, 2, 3, 4)), (2, (4, 3, 2, 1))):
            for n in (1024, 127_642):
                for many in numbers:
                    group = f"chats {many} {n} {rep}"
                    if not self.due(group, many * n / SLOW + 25):
                        continue
                    chats = [self.opening(n) for _ in range(many)]
                    got = self.together(chats, 16)
                    rows: list[dict[str, object]] = [{"what": "read together", "chats": many, "context": n, "rep": rep} | asdict(s.answer) for s in got]
                    more = [self.next(c, s, self.a.tokens("\n\n" + ASKED["law"][i])) for i, (c, s) in enumerate(zip(chats, got, strict=True))]
                    got = self.together(more, 768, got)
                    for i, (c, s) in enumerate(zip(more, got)):
                        if n < SHORT or (many, rep, i) == (max(numbers), 1, 0):
                            self.keep(f"bench-{n}-t0-chats-{many}-{rep}-{i}", c, s)
                    rows += [{"what": "write together", "chats": many, "context": n, "rep": rep} | asdict(s.answer) for s in got]
                    self.write(group, rows)

    def more(self) -> None:
        for n in (1024, 61_440):
            if not self.due(group := f"more {n}", MORE[0] * n / SLOW + 45):
                continue
            chats = [self.opening(n) for _ in range(MORE[0])]
            got = self.together(chats, 16)
            rows: list[dict[str, object]] = [{"what": "read together", "chats": MORE[0], "context": n, "rep": 1} | asdict(s.answer) for s in got]
            for many in MORE:
                chats = [self.next(c, s, self.a.tokens("\n\n" + ASKED["law"][i % 4])) for i, (c, s) in enumerate(zip(chats[:many], got))]
                got = self.together(chats, 384, got[:many])
                for i, (c, s) in enumerate(zip(chats, got)):  # at their end: two stop after the first time, the others go on. The first long ones stand for the next part
                    if (many == MORE[-1] or i >= MORE[-1]) and (n < SHORT or i == MORE[-1] - 1):
                        self.keep(f"bench-{n}-t0-more-{i}", c, s)
                rows += [{"what": "write together", "chats": many, "context": n, "rep": 1} | asdict(s.answer) for s in got]
            self.standing = list(zip(chats, got, strict=True))
            self.write(group, rows)

    def stand(self, need: int) -> None:
        """So many chats of 61,440 tokens, unless the parts before have left them."""
        if len(self.standing) < need or len(self.standing[0][0]) < STANDING // self.divide:
            chats = [self.opening(STANDING) for _ in range(need)]
            self.standing = list(zip(chats, self.together(chats, 16), strict=True))

    def among(self, writers: int, ask: Callable[[], list[Said]]) -> list[dict[str, object]]:
        """What `ask` asks while the second chat that stands and those behind it write, so many of them: when it is answered and how long the others pause."""
        chats = [self.next(c, s, self.a.tokens("\n\n" + ASKED["law"][i])) for i, (c, s) in enumerate(self.standing[1 : writers + 1])]
        came = [list[float]() for _ in chats]
        with ThreadPoolExecutor(max(writers, 1)) as pool:
            jobs = [pool.submit(self.a.say, chat, 768, to_the_end=True, came=times, before=s) for chat, times, (_, s) in zip(chats, came, self.standing[1:])]
            while any(len(times) < 2 and not job.done() for times, job in zip(came, jobs)):
                time.sleep(0.01)
            begun = time.perf_counter()
            time.sleep(0.5 * bool(writers))  # their usual pauses, before anybody else asks
            asked = ask()
            wrote = [job.result() for job in jobs]
        self.standing[1 : writers + 1] = zip(chats, wrote, strict=True)
        usual = max((longest_pause(w.came, begun, asked[0].asked) for w in wrote), default=0.0)
        return [{"writers": writers, "still": sum(w.came[-1] > s.came[0] for w in wrote), "usual": usual, "pause": max((longest_pause(w.came, s.asked, s.came[0]) for w in wrote), default=0.0)}
                | asdict(s.answer) for s in asked]

    def beside(self) -> None:
        need = max(WRITERS) + 1
        if not self.due("beside", (len(self.standing) < need) * need * STANDING / SLOW + 45):
            return
        self.stand(need)
        words = self.a.tokens("\n\nAnd what does this add?")

        def follow_ups() -> list[Said]:
            asked = list[Said]()
            for new in FOLLOW:
                chat = self.follow(*self.standing[0], new, words)
                asked.append(self.a.say(chat, 16, to_the_end=True, before=self.standing[0][1]))
                self.standing[0] = chat, asked[-1]
            return asked

        rows = [{"what": "beside", "context": STANDING, "new": new} | row for writers in WRITERS for new, row in zip(FOLLOW, self.among(writers, follow_ups), strict=True)]
        for kind, (c, s) in zip(("asked", "writer"), self.standing):
            self.keep(f"bench-{STANDING}-t0-beside-{kind}", c, s)
        self.write("beside", rows)

    def back(self) -> None:
        new, writers = FOLLOW[1], 2
        if not self.due("back", (CHAT + (len(self.standing) <= writers) * (writers + 1) * STANDING) / SLOW + 45):
            return
        self.stand(writers + 1)
        chat, words = self.opening(CHAT), self.a.tokens("\n\nAnd what does this add?")
        said, rows = [self.cold(chat, 16)], list[dict[str, object]]()

        def once() -> list[Said]:
            said.append(self.a.say(chat, ASKED_ON, to_the_end=True, before=said[-1]))
            return said[-1:]

        for kind in BACK:
            if rows:
                others = [self.opening(1024) for _ in range(MORE[0])]
                for i, (c, s) in enumerate(zip(others, self.together(others, 256))):
                    self.keep(f"bench-1024-t0-back-other-{i}", c, s)
            chat = self.follow(chat, said[-1], new, words)
            [row] = self.among(writers, once)
            rows.append({"what": "back", "kind": kind, "context": CHAT, "new": new} | row)
        self.keep(f"bench-{CHAT}-t0-back", chat, said[-1])
        self.keep(f"bench-{STANDING}-t0-back-writer", *self.standing[1])
        self.write("back", rows)


# ---- the tables

THEIRS = {"ttft": "first", "cached": "remembered", "rounds": "living", "legal": "law"}  # the other bench's words for the same things
BESIDE = "the other server"


@dataclass(frozen=True)
class Row:
    what: str
    kind: str  # of text, where an answer is written alone
    number: dict[str, float]

    @classmethod
    def of(cls, line: str) -> Row:
        fields = json.loads(line)
        return cls(fields["what"], fields.get("kind", ""), {name: value for name, value in fields.items() if isinstance(value, (int, float))})

    @classmethod
    def theirs(cls, line: str) -> Row:
        fields = {THEIRS.get(name, name): value for name, value in json.loads(line).items() if name not in ("first", "last", "sent")}  # there the moment of the first word, not the time to it
        return cls(fields["what"], THEIRS.get(fields.get("kind", ""), fields.get("kind", "")), {name: value for name, value in fields.items() if isinstance(value, (int, float))})

    def __getitem__(self, name: str) -> float:
        return self.number[name]


def mean(values: list[float], digits: int = 0) -> str:
    """With the lowest and the highest."""
    f = f",.{digits}f"
    return f"{statistics.fmean(values):{f}} [{min(values):{f}}-{max(values):{f}}]" if len(values) > 1 else f"{values[0]:{f}}"


def speed(r: Row) -> float:
    return (r["out"] - r["first_piece"]) / r["writing"]


def runs(rows: list[Row]) -> list[list[Row]]:
    return [[r for r in rows if r["rep"] == rep] for rep in sorted({r["rep"] for r in rows})]


@dataclass(frozen=True)
class Column:
    head: str
    of: Callable[[list[Row]], list[float]]  # the rows of one line of a table
    digits: int = 0
    both: bool = True  # the other server tells it too


Key = tuple[tuple[float, ...], str]


def grouped(lines: list[Row], what: str, names: tuple[str, ...]) -> dict[Key, list[Row]]:
    """The rows of one kind, in groups that agree in these."""
    groups = defaultdict[Key, list[Row]](list)
    for r in lines:
        if r.what == what:
            groups[tuple(r[n] for n in names), r.kind].append(r)
    return groups


def table(title: str, lines: list[Row], theirs: list[Row] | None, what: str, names: dict[str, str], columns: tuple[Column, ...]) -> Iterator[str]:
    """names: what tells the lines of the table apart, and how it is called there."""
    ours, others = grouped(lines, what, tuple(names)), grouped(theirs or [], what, tuple(names))
    if not ours:
        return
    kinds = any(kind for _, kind in ours)
    heads = [*names.values(), *(["kind"] if kinds else []), *(h for c in columns for h in ([c.head, BESIDE] if theirs is not None and c.both else [c.head]))]
    yield from ("", f"### {title}", "", f"| {' | '.join(heads)} |", "|" + "---|" * len(heads))
    for key in sorted(ours):
        cells = [f"{n:,}" for n in key[0]] + ([key[1]] if kinds else [])
        for c in columns:
            cells.append(mean(c.of(ours[key]), c.digits))
            if theirs is not None and c.both:
                cells.append(mean(c.of(others[key]), c.digits) if key in others else "-")
        yield f"| {' | '.join(cells)} |"


def show(lines: list[Row], theirs: list[Row] | None = None) -> Iterator[str]:
    """theirs: the other server's rows for the same cells."""
    for r in (r for r in lines if r.what == "head"):
        yield f"MEASURED over HTTP, one server on twelve V100. {r['characters a token']:.2f} characters a token in the statute." + (f" A TRIAL: all lengths divided by {r['divided by']}." if r["divided by"] != 1 else "")
    first, together = Column("first token after s", lambda rows: [r["first"] for r in rows], 2), "Several chats"
    yield from table("Reading, cold, one request", lines, theirs, "read", {"context": "tokens"}, (first, Column("tokens a second", lambda rows: [r["prompt"] / r["first"] for r in rows])))
    yield from table("A turn on a chat of 128,000 tokens", lines, theirs, "turn", {"new": "new tokens"},
                     (Column("read anew", lambda rows: [r["prompt"] - r["remembered"] for r in rows]), Column("first token after s", lambda rows: [r["first"] for r in rows], 3)))
    yield from table("Writing, one request", lines, theirs, "write", {"context": "context", "temperature": "temperature"},
                     (Column("tokens a second", lambda rows: [speed(r) for r in rows], 1), Column("ms a living round", lambda rows: [1000 * r["writing"] / r["living"] for r in rows], 2),
                      Column("tokens a living round", lambda rows: [r["out"] / r["living"] for r in rows], 2),
                      Column("% of rounds for nothing", lambda rows: [100 * sum(r["dead"] for r in rows) / sum(r["dead"] + r["living"] for r in rows)], both=False)))
    yield from table(f"{together} reading at once, cold", lines, theirs, "read together", {"context": "tokens each", "chats": "chats"},
                     (Column("first chat's token after s", lambda rows: [min(r["first"] for r in run) for run in runs(rows)], 2), Column("last chat's after s", lambda rows: [max(r["first"] for r in run) for run in runs(rows)], 2)))
    yield from table(f"{together} writing at once (law, 768 tokens each; six and eight chats 384)", lines, theirs, "write together", {"context": "context each", "chats": "chats"},
                     (Column("tokens a second, each", lambda rows: [speed(r) for r in rows], 1), Column("all together", lambda rows: [sum(map(speed, run)) for run in runs(rows)], 1)))
    yield from table("A turn on a chat of 61,440 tokens while others write (law)", lines, theirs, "beside", {"writers": "others that write", "new": "new tokens"},
                     (Column("still writing at its first token", lambda rows: [r["still"] for r in rows], both=False), Column("first token after s", lambda rows: [r["first"] for r in rows], 3, False),
                      Column("their longest pause meanwhile ms", lambda rows: [1000 * r["pause"] for r in rows], both=False), Column("before it ms", lambda rows: [1000 * r["usual"] for r in rows], both=False)))
    yield from table("A turn on a chat of 128,000 tokens while two others write (law)", lines, theirs, "back", {"new": "new tokens"},
                     (Column("read anew", lambda rows: [r["prompt"] - r["remembered"] for r in rows], both=False), Column("first token after s", lambda rows: [r["first"] for r in rows], 3, False),
                      Column("the others' longest pause meanwhile ms", lambda rows: [1000 * r["pause"] for r in rows], both=False), Column("before it ms", lambda rows: [1000 * r["usual"] for r in rows], both=False)))


def main() -> int:
    if len(sys.argv) in (3, 4) and sys.argv[1] == "--show":
        folder = Path(sys.argv[3]) if sys.argv[3:] else None
        theirs = [Row.theirs(line) for part in PARTS if (file := folder / f"{part}.jsonl").exists() for line in file.read_text().splitlines()] if folder else None
        print("\n".join(show([Row.of(line) for line in Path(sys.argv[2]).read_text().splitlines()], theirs)))
        return 0
    ask = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ask.add_argument("url")
    ask.add_argument("law", type=Path, help="title 28 of the United States Code")
    ask.add_argument("out", type=Path)
    ask.add_argument("parts", nargs="+", choices=PARTS)
    ask.add_argument("--until", type=float, default=float("inf"))
    ask.add_argument("--divide", type=int, default=1)
    ask.add_argument("--keep", type=Path, help="a folder outside of git for the chats of the parts `write` and `back`")
    args = ask.parse_args()
    bench = Bench(Asker(args.url), args.law, args.out, args.until, args.divide, args.keep)
    bench.warm()
    parts: dict[str, Callable[[], None]] = {"reads": bench.reads, "write": bench.written, "chats": bench.chats, "more": bench.more, "beside": bench.beside, "back": bench.back}
    for part in args.parts:
        parts[part]()
    return 0


if __name__ == "__main__":
    sys.exit(main())
