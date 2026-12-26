# SPDX-License-Identifier: Apache-2.0
"""The standing test of the product under load: many programs at once for some minutes, as they really behave. Chats that go on, through all three doors, and are edited; clients that leave before, in and behind an answer;
half requests and wrong ones; questions for counts; with --sessions also sessions with tool calls (load_sessions.py).

    python -m models.inkling2.house.load http://127.0.0.1:18046 LAW.txt SECONDS --save FOLDER [--programs 10] [--seed 1] [--sessions] [--long-chats 30000] [--long-answer 0] [--engine PID]

LAW.txt: a long public text; what is asked is cut out of it. Looked at here: the form of every answer, every count, that nobody waits longer than --patience seconds, that nothing is at work any more when all have left, and with
--engine what the engine's process and its child hold in memory, files and threads. The words themselves: every chat in tokens lies in FOLDER with the place, length, temperature and seed of each answer (as house/bench.py
leaves its chats), so that they can be drawn again afterwards by another engine. --long-chats: lengths that one chat in eleven has; with more than one row of card memory each (29,120 tokens) rows move from seat to seat all
the time. --long-answer: the first program begins with one answer of so many words; with 19,500 and one row
of card memory a seat (--rows as many as --seats) the engine lays memory while it writes. --toy: the product is played (house/play.py) and its words are known: each is compared.
Exit 1: something was wrong, and it is said.

This load stopped the build of the second full run three times in three on one board (rows of card memory that moved from one chat to another with old bytes in them): sizes of chats and their number at once are what finds such faults.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import socket
import sys
import threading
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

from models.inkling2.house.client import NAME
from models.inkling2.house.load_door import JSON, Door, Told, Wrong, events
from models.inkling2.house.load_sessions import Sessions
from models.inkling2.run.play.scenes import truth

NEARLY = 8_600  # tokens. With the 20,480 that a turn asks for beyond its prompt they fill one row of card memory (29,120 places) to its end: a seat with one row gets its second when the answer has 18,456 words
TOOLS = [{"name": "Read", "description": "Reads a file.", "input_schema": {"type": "object", "properties": {"file": {"type": "string"}}, "required": ["file"]}}]


class Programs:
    """What a program of each kind does. All draw what they ask from `rnd`."""

    def __init__(self, door: Door, law: str, save: Path | None, toy: bool, long_chats: tuple[int, ...], over: Callable[[], bool]) -> None:
        self.door, self.law, self.save, self.toy, self.over, self.did = door, law, save, toy, over, Counter[str]()
        self.text = list[int]() if toy else self._tokens(law[:1_000_000])
        self.lengths = (1, 5, 40, 300, 3000, 9000) if toy else (*(20, 40, 300, 1500, 5000) * 2, *long_chats)
        self.most = int(json.loads(door.get("/v1/models"))["data"][0]["max_model_len"])

    def _tokens(self, text: str) -> list[int]:
        tokens: list[int] = self.door.told("/tokenize", {"model": NAME, "prompt": text})["tokens"]
        return tokens

    def words(self, rnd: random.Random, count: int) -> list[int]:
        if self.toy:
            return [rnd.randrange(499) for _ in range(count)]
        at = rnd.randrange(len(self.text) - count)
        return self.text[at : at + count]

    def some(self, rnd: random.Random, characters: int) -> str:
        at = rnd.randrange(len(self.law) - characters)
        return self.law[at : at + characters]

    def keep(self, rnd: random.Random, text: list[int], answers: list[tuple[int, int, float, int]]) -> None:
        while answers and answers[-1][1] < 2:  # the look-up leaves out a chat that ends with a single word
            answers.pop()
        if answers and self.save:
            number, end = f"{rnd.getrandbits(40):010x}", answers[-1][0] + answers[-1][1]
            (self.save / f"{number}.json").write_text(json.dumps({"name": f"load-{end}-t{round(answers[-1][2])}-{number}", "tokens": text[:end], "answers": answers}))

    def in_tokens(self, rnd: random.Random, first: int = 0) -> None:
        """A chat of a program that speaks in tokens. first: words of its first answer, behind NEARLY tokens; the client leaves it when the time is over."""
        text, answers = self.words(rnd, NEARLY if first else rnd.choice(self.lengths)), list[tuple[int, int, float, int]]()
        for turn in range(rnd.randint(1, 6)):
            n, seed, leaves, warm = rnd.choice((1, 3, 20, 60, 200)), rnd.getrandbits(63), rnd.random() < 0.2, rnd.choice((0.0, 1.0))
            if first and not turn:
                n, leaves = first, False
            line, reply = self.door.post("/v1/completions", {"model": NAME, "prompt": text, "max_tokens": n, "temperature": warm, "seed": seed, "stream": True, "stream_options": {"include_usage": True},
                                                             "ignore_eos": True, "skip_special_tokens": False, "return_token_ids": True})
            answer, end = list[int](), None
            for e in events(reply, rnd.randint(0, 12) if leaves else None):
                if "error" in e:
                    raise Wrong(f"in tokens: {e}")
                for choice in e["choices"]:
                    answer += choice.get("token_ids", ())
                    end = choice["finish_reason"] or end
                if first and not turn and self.over():
                    leaves = True
                    self.did["long answers left when the time was over"] += 1
                    break
            line.close()
            if not leaves and (end != "length" or len(answer) != n):
                raise Wrong(f"in tokens: {len(answer)} of {n} words, end {end}")
            if self.toy and answer != truth(tuple(text), seed, max(len(answer), 1), ())[: len(answer)]:
                raise Wrong(f"in tokens: other words behind {len(text)} tokens, seed {seed}")
            self.did["left in tokens" if leaves else f"answers of {n} words" if first and not turn else "in tokens"] += 1
            if leaves:
                self.keep(rnd, text, answers)
                answers = []  # what it wrote is part of the text from now on, and nobody asks who wrote it
            else:
                answers.append((len(text), n, warm, seed))
            text = [*text, *answer, *self.words(rnd, rnd.choice((1, 4, 30, 70, 90, 700)))]
            if rnd.random() < 0.15:  # an earlier place of the chat, edited
                self.keep(rnd, text, answers)
                text, answers = text[: rnd.randrange(20 if len(text) > 20 else 1, len(text))], []
            if rnd.random() < 0.5:
                time.sleep(rnd.random())
            if self.over():
                break
        self.keep(rnd, text, answers)

    def messages(self, rnd: random.Random) -> None:
        """The messages API, with whatever the model says for an answer."""
        said: list[object] = [{"role": "user", "content": self.some(rnd, rnd.choice((40, 900, 9000)))}]
        system = [{"type": "text", "text": self.law[: rnd.choice((300, 6000))], "cache_control": {"type": "ephemeral"}}]
        for _ in range(rnd.randint(1, 6)):
            leaves, stream, blocks, kinds = rnd.random() < 0.15, rnd.random() < 0.85, list[Told](), list[str]()
            line, reply = self.door.post("/v1/messages", {"model": NAME, "max_tokens": rnd.choice((1, 16, 120)), "stream": stream, "system": system, "tools": TOOLS, "messages": said, "temperature": 1.0})
            if stream:
                for e in events(reply, rnd.randint(0, 9) if leaves else None):
                    kinds.append(e["type"])
                    if e["type"] == "error":
                        raise Wrong(f"messages: {e}")
                    if e["type"] == "content_block_start":
                        blocks.append(dict(e["content_block"]))
                    if e["type"] == "content_block_delta" and e["delta"]["type"] == "text_delta":
                        blocks[-1]["text"] = blocks[-1].get("text", "") + e["delta"]["text"]
                if not leaves and (kinds[0] != "message_start" or kinds[-1] != "message_stop" or kinds.count("content_block_start") != kinds.count("content_block_stop")):
                    raise Wrong(f"messages: a stream of {Counter(kinds)}")
            else:
                blocks = json.loads(reply.read())["content"]
            line.close()
            self.did["left messages" if leaves and stream else "messages"] += 1
            call, texts = f"toolu_{rnd.getrandbits(60)}", [b for b in blocks if b.get("type") == "text" and b.get("text")]
            said += [{"role": "assistant", "content": [*(texts or [{"type": "text", "text": "."}]), {"type": "tool_use", "id": call, "name": "Read", "input": {"file": "a.txt"}}]},
                     {"role": "user", "content": [{"type": "tool_result", "tool_use_id": call, "content": self.some(rnd, rnd.choice((30, 200, 4000)))}]}]
            if rnd.random() < 0.5:
                time.sleep(rnd.random())

    def chats(self, rnd: random.Random) -> None:
        said: list[object] = [{"role": "system", "content": self.some(rnd, 400)}, {"role": "user", "content": self.some(rnd, rnd.choice((20, 2000)))}]
        for _ in range(rnd.randint(1, 3)):
            stream = rnd.random() < 0.5
            line, reply = self.door.post("/v1/chat/completions", {"model": NAME, "messages": said, "max_tokens": rnd.choice((1, 30)), "stream": stream})
            text = "".join(c["delta"].get("content") or "" for e in events(reply, None) for c in e["choices"]) if stream else json.loads(reply.read())["choices"][0]["message"]["content"]
            line.close()
            said += [{"role": "assistant", "content": text or "."}, {"role": "user", "content": self.some(rnd, 60)}]
            self.did["chats"] += 1

    def broken(self, rnd: random.Random) -> None:
        """Requests that are wrong, and lines that break."""
        match rnd.randrange(8):
            case 0:
                self.door.refuses("/v1/messages", b'{"model": ', 400)
            case 1:
                self.door.refuses("/v1/chat/completions", {"model": "another", "messages": [{"role": "user", "content": "x"}]}, 404)
            case 2:
                self.door.refuses("/v1/completions", {"model": NAME, "prompt": [1] * (self.most + 1), "max_tokens": 5}, 400)
            case 3:
                self.door.refuses("/v1/completions", {"model": NAME, "prompt": [], "max_tokens": 5}, 400)
            case 4:
                self.door.refuses("/v1/nothing", {}, 404)
            case 5:  # half a request, and gone
                with socket.create_connection((self.door.host, self.door.port), timeout=self.door.patience) as s:
                    s.sendall(b'POST /v1/messages HTTP/1.1\r\nhost: x\r\ncontent-type: application/json\r\ncontent-length: 100000\r\n\r\n{"model": "' + b"x" * rnd.randrange(50_000))
            case 6:
                socket.create_connection((self.door.host, self.door.port), timeout=self.door.patience).close()
            case _:  # asked, and gone at once
                line, body = self.door.line(), {"model": NAME, "prompt": self.words(rnd, rnd.choice((3, 5000))), "max_tokens": 2000, "stream": rnd.random() < 0.5}
                line.request("POST", "/v1/completions", json.dumps(body), JSON)
                line.close()
        self.did["wrong or broken"] += 1

    def counts(self, rnd: random.Random) -> None:
        for path in ("/health", "/metrics", "/v1/models"):
            self.door.get(path)
        if self.door.told("/v1/messages/count_tokens", {"model": NAME, "messages": [{"role": "user", "content": self.some(rnd, 5000)}]})["input_tokens"] < 200:
            raise Wrong("5,000 characters are said to be fewer than 200 tokens")
        self.did["counts"] += 1


class Load:
    """The programs in threads, until the time is over or something is wrong."""

    def __init__(self, seconds: float, seed: int) -> None:
        self.began, self.seconds, self.seed = time.monotonic(), seconds, seed
        self.wrong, self.slowest = list[str](), 0.0

    def over(self) -> bool:
        return time.monotonic() - self.began > self.seconds

    def program(self, number: int, programs: Programs, sessions: Sessions | None, long_answer: int) -> None:
        rnd = random.Random(self.seed * 1000 + number)
        kinds: list[Callable[[random.Random], None]] = [programs.in_tokens, programs.messages, programs.chats, programs.broken, programs.counts, *([sessions.one] if sessions else [])]
        while not self.over() and not self.wrong:
            what, began = rnd.choices(kinds, (4, 4, 1, 2, 1, 4)[: len(kinds)])[0], time.monotonic()
            try:
                if long_answer and not number:
                    programs.in_tokens(rnd, long_answer)
                    long_answer = 0
                else:
                    what(rnd)
            except Exception as why:  # noqa: BLE001  whatever it was, it is written down and everything ends
                self.wrong.append(f"{what.__name__}, program {number}: {type(why).__name__}: {why}")
            self.slowest = max(self.slowest, time.monotonic() - began)


@dataclass(frozen=True)
class Holds:
    megabytes: float
    files: int
    threads: int

    @classmethod
    def of(cls, process: int) -> Holds:
        said = dict(x.split(":", 1) for x in Path(f"/proc/{process}/status").read_text().splitlines() if ":" in x)
        return cls(int(said["VmRSS"].split()[0]) / 1000, len(os.listdir(f"/proc/{process}/fd")), int(said["Threads"]))

    def __str__(self) -> str:
        return f"{self.megabytes:.0f} MB, {self.files} files, {self.threads} threads"


def at_work(door: Door) -> list[str]:
    return [x for x in door.get("/metrics").splitlines() if x.startswith(("vllm:num_requests_running{", "vllm:num_requests_waiting{")) and float(x.split()[-1])]


def main() -> int:
    ask = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ask.add_argument("url")
    ask.add_argument("law", type=Path)
    ask.add_argument("seconds", type=float)
    ask.add_argument("--save", type=Path)
    ask.add_argument("--programs", type=int, default=10)
    ask.add_argument("--seed", type=int, default=1)
    ask.add_argument("--patience", type=float, default=60.0)
    ask.add_argument("--sessions", action="store_true")
    ask.add_argument("--long-chats", type=int, nargs="*", default=[30_000])
    ask.add_argument("--long-answer", type=int, default=0)
    ask.add_argument("--engine", type=int)
    ask.add_argument("--toy", action="store_true")
    args = ask.parse_args()
    url, law = urlparse(args.url), args.law.read_text()
    assert url.hostname and url.port
    if args.save:
        args.save.mkdir(parents=True, exist_ok=True)
    load, door = Load(args.seconds, args.seed), Door(url.hostname, url.port, args.patience)
    programs = Programs(door, law, args.save, args.toy, tuple(args.long_chats), load.over)
    sessions = Sessions(door, law, args.save, load.over) if args.sessions else None
    threads = [threading.Thread(target=load.program, args=(i, programs, sessions, args.long_answer)) for i in range(args.programs)]
    for t in threads:
        t.start()
    while any(t.is_alive() for t in threads):
        for t in threads:
            t.join(10 / len(threads))
        held = ""
        if args.engine:
            child = int(Path(f"/proc/{args.engine}/task/{args.engine}/children").read_text().split()[0])
            held = f"; engine {Holds.of(args.engine)}; web server {Holds.of(child)}"
        print(f"{time.monotonic() - load.began:5.0f} s: {programs.did.total()} done{held}; the slowest chat {load.slowest:.1f} s", flush=True)
    late = time.monotonic() + 30
    while left := at_work(door):
        if time.monotonic() > late:
            load.wrong.append(f"30 s after the last client has left: {left}")
            break
        time.sleep(0.2)
    if sessions:
        print(sessions.told(), flush=True)
    print(dict(programs.did), "| WRONG: " + "; ".join(load.wrong) if load.wrong else "| ALL RIGHT", flush=True)
    return 1 if load.wrong else 0


if __name__ == "__main__":
    sys.exit(main())
