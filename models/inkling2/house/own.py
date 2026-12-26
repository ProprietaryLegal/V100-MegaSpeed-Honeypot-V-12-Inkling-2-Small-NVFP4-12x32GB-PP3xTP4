# SPDX-License-Identifier: Apache-2.0
"""Public questions for the running product, so that the model writes some thousand words of its own. The server counts what becomes of its guesses while it answers (/metrics); every answer
becomes a text of its own, which engine/relay.py reads again on one card and engine/guesses.py judges with the maker's drafter: the two shares have to agree.

    python -m models.inkling2.house.own http://127.0.0.1:18046 OUT [--longest 1200] [--at-once 3] [--seed 1]

OUT/NAME.json: `tokens`, how many of them were `written`, `temperature` and `seed`, as the texts of the golden files have them. They hold what the model has written: never into git.
The questions are the kinds of work the product is built for: programs written and changed, tools called with and without earlier results, a court opinion summed up, plain thinking. Their
material is Python's own Lib/sched.py and the public opinion of the golden files."""
from __future__ import annotations

import argparse
import json
import re
import sched
import time
import urllib.request
from collections import Counter
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from models.inkling2.house.client import LONGEST, NAME, Client, Told
from models.inkling2.places import GOLDEN, HF
from models.inkling2.server.tokens import Tokens
from models.inkling2.shape import ROWS

WINDOW = 16  # rows whose values the relay keeps, as in the golden texts
Message = dict[str, object]


@dataclass(frozen=True)
class Question:
    name: str
    messages: list[Message]
    tools: bool = False


def tool(name: str, what: str, **fields: str) -> Message:
    shape = {"type": "object", "properties": {k: {"type": "string", "description": v} for k, v in fields.items()}, "required": list(fields)}
    return {"type": "function", "function": {"name": name, "description": what, "parameters": shape}}


TOOLS = [
    tool("bash", "Runs a command in the repository's folder and gives back what it prints.", command="the command"),
    tool("read", "Gives back a file, each line with its number.", path="the file"),
    tool("edit", "Replaces one piece of a file. The old piece must stand in the file exactly once.", path="the file", old="the piece as it stands", new="what takes its place"),
]
WORKER = ("You are a programmer in a repository. You work with the tools you are given, one step after another: look first, then make the smallest change that does what was asked, then run the "
          "tests. Say in one sentence what you are about to do before you do it.")
WISH = ("Our scheduler (sched.py) needs a way to move an event to another time without losing its place in the program that holds it: `reschedule(event, time)` in class scheduler, which takes "
        "the event out of the queue, puts one with the same priority, action and arguments at the new time, and returns it. An event that is not in the queue is a ValueError, as for "
        "cancel. Add it, with a line in the module's docstring, and a test in tests/test_sched.py.")
TESTED = """============================= test session starts ==============================
collected 11 items

tests/test_sched.py ..........F                                          [100%]

=================================== FAILURES ===================================
_____________________________ test_reschedule_keeps_order ______________________

    def test_reschedule_keeps_order():
        ran = []
        s = sched.scheduler(lambda: 0, lambda seconds: None)
        a = s.enterabs(5, 1, ran.append, ("a",))
        s.enterabs(5, 1, ran.append, ("b",))
        s.reschedule(a, 5)
>       assert [e.argument[0] for e in s.queue] == ["b", "a"]
E       AssertionError: assert ['a', 'b'] == ['b', 'a']

tests/test_sched.py:88: AssertionError
========================= 1 failed, 10 passed in 0.07s ========================="""


def user(text: str) -> Message:
    return {"role": "user", "content": text}


def call(number: int, name: str, **words: str) -> Message:
    return {"role": "assistant", "content": None, "tool_calls": [{"id": f"call_{number}", "type": "function", "function": {"name": name, "arguments": json.dumps(words)}}]}


def result(number: int, text: str) -> Message:
    return {"role": "tool", "tool_call_id": f"call_{number}", "content": text}


def questions(program: str, opinion: str) -> list[Question]:
    system: Message = {"role": "system", "content": WORKER}
    numbered = "\n".join(f"{i:4}  {line}" for i, line in enumerate(program.splitlines(), 1))
    looked = [system, user(WISH), call(1, "bash", command="ls; ls tests; git log --oneline -3"),
              result(1, "README.md\nsched.py\ntests\ntest_sched.py\n4f1c0aa sched: keep the order of events with equal times\n09be21d sched: tests for run(blocking=False)\n77a3d10 first version"),
              call(2, "read", path="sched.py"), result(2, numbered)]
    changed = "        with self._lock:\n            self._queue.remove(event)\n            heapq.heapify(self._queue)\n"
    fixed = changed + "\n    def reschedule(self, event, time):\n        \"\"\"Move an event to another time.\"\"\"\n        self.cancel(event)\n        return self.enterabs(time, *event[1:2], *event[3:])\n"
    return [
        Question("program", [user("Write a Python class `Shelf` that keeps byte strings by name under a limit of bytes: when a new one does not fit, those that were not used for the longest time go "
                                  "first. Methods: put, get, drop, `in`, len, and the bytes in use. A string larger than the limit is an error. Then write its tests with pytest.")]),
        Question("change", [user(f"Here is Lib/sched.py of Python 3.12:\n\n```python\n{program}```\n\n{WISH}\n\nGive back the whole changed module, then the test.")]),
        Question("first-step", [system, user(WISH)], tools=True),
        Question("next-step", looked, tools=True),
        Question("after-tests", [*looked, call(3, "edit", path="sched.py", old=changed, new=fixed), result(3, "sched.py: 1 piece replaced"), call(4, "bash", command="python -m pytest -q tests/test_sched.py"),
                                 result(4, TESTED)], tools=True),
        Question("opinion", [user(f"{opinion}\n\n---\n\nSum up this opinion for a lawyer who has five minutes: the facts, the questions, what the court held on each and why, with a short word-for-word quote for "
                                  "every holding, and in the end what it means for a landowner's lawyer.")]),
        Question("quotes", [user(f"{opinion}\n\n---\n\nList every case this opinion cites, in the order in which they come, each with its citation as it stands there and one sentence on what it is cited for.")]),
        Question("letter", [user("Write a letter from a tenant to a landlord who has not repaired a leaking roof for six weeks after two calls: what happened, what is asked for and by when, and what the tenant "
                                 "will do otherwise. Firm, polite, one page. Then the same letter in five sentences.")]),
        Question("thinking", [user("Seven people sit around a round table. Ada sits two seats to the left of Ben. Cleo sits next to Dan but not next to Ben. Eve sits opposite nobody, since the table has an odd "
                                   "number of seats, but exactly three seats to the right of Dan. Finn does not sit next to Ada. Gus takes the seat that is left. Give every order that is possible.")]),
        Question("counting", [user("How many ways are there to tile a 3 by 10 board with 2 by 1 dominoes? Derive the recursion, check it on the small boards by hand, then give the number.")]),
    ]


def numbers(url: str, question: Question) -> list[int]:
    """The prompt as the server writes it."""
    body = {"model": NAME, "messages": question.messages, **({"tools": TOOLS} if question.tools else {})}
    request = urllib.request.Request(f"{url}/tokenize", json.dumps(body).encode(), {"content-type": "application/json"})
    with urllib.request.urlopen(request, timeout=LONGEST) as reply:
        found: list[int] = json.loads(reply.read())["tokens"]
    return found


def text(told: Told) -> dict[str, object]:
    tokens = [*told.prompt, *told.answer]
    return {"name": told.name, "source": "written by this model, asked by house/own.py", "tokens": tokens, "written": len(told.answer), "windows": [[len(tokens) - WINDOW, len(tokens)]],
            "temperature": told.temperature, "seed": told.seed}


def ask(url: str, out: Path, some: Sequence[Question], longest: int, at_once: int, seed: int) -> list[Told]:
    """Every question once, at temperature 1, to the end of the model's turn or `longest` tokens."""
    client = Client(url)

    def one(i: int) -> Told:
        told = client.ask(some[i].name, numbers(url, some[i]), longest, 1.0, seed + i, to_its_end=True)
        if len(told.answer) > WINDOW:  # a shorter one is no text for the relay
            (out / f"{told.name}.json").write_text(json.dumps(text(told)))
        print(f"{told.name}: {len(told.prompt):,} tokens asked, {len(told.answer):,} written in {told.whole - told.first:.1f} s after {told.first:.2f} s, end: {told.end}", flush=True)
        return told

    with ThreadPoolExecutor(at_once) as threads:
        return list(threads.map(one, range(len(some))))


def counted(metrics: str) -> dict[str, list[tuple[int, int]]]:
    """What the server has counted of the drafter's guesses: kind of text -> for the places 1 to 7 behind the certain token how many were judged, and how many of them stood."""
    judged, stood = Counter[tuple[str, int]](), Counter[tuple[str, int]]()
    for line in metrics.splitlines():
        if line.startswith("inkling:drafter_guesses_total{"):
            label, n = dict(re.findall(r'(\w+)="([^"]*)"', line)), int(float(line.rsplit(" ", 1)[1]))
            for kind in (label["text"], "together"):
                judged[kind, int(label["place"])] += n
                stood[kind, int(label["place"])] += n if label["stood"] == "yes" else 0
    return {kind: [(judged[kind, place], stood[kind, place]) for place in range(1, ROWS)] for kind in sorted({kind for kind, _ in judged})}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("url")
    p.add_argument("out", type=Path)
    p.add_argument("--longest", type=int, default=1200, help="tokens of an answer")
    p.add_argument("--at-once", type=int, default=3)
    p.add_argument("--seed", type=int, default=1, help="of the first question; every further one has the next number")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    opinion = Tokens(HF).spell(json.loads((GOLDEN / "texts/opinion.json").read_text())["tokens"]).decode()
    began = time.monotonic()
    told = ask(a.url, a.out, questions(Path(sched.__file__).read_text(), opinion), a.longest, a.at_once, a.seed)
    written, took = sum(len(t.answer) for t in told), time.monotonic() - began
    print(f"{len(told)} answers, {written:,} tokens in {took:.1f} s: {written / took:.0f} a second together", flush=True)
    for kind, places in counted(Client(a.url).get("/metrics")).items():
        print(f"{kind}: guess 1 to 7 stood: {', '.join(f'{100 * stood / judged:.1f} % of {judged:,}' if judged else 'none' for judged, stood in places)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
