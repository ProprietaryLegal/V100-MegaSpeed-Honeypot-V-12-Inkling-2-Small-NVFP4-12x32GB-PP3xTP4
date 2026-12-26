# SPDX-License-Identifier: Apache-2.0
"""Sessions with tool calls, for the load (load.py): the same long opening in each (tools and the system's words, about 12,000 tokens), thoughts on, streams, every call of the model carried out on the statute's text,
which is cut into files, and everything the model has said sent back as it came. The questions have answers that stand in the text (the number of a section, by its heading), so what the whole model says can be judged from
outside; how many were right is told, a wrong one is the model's own affair. Also told: how many tokens of a chat that goes on had to be read again. Sessions at temperature 0 are kept in tokens like the other chats: the server
gives the numbers of a session's last prompt, in which all answers but the last one stand.
"""
from __future__ import annotations

import json
import random
import re
import statistics
import threading
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from models.inkling2.house.client import NAME
from models.inkling2.house.load_door import Door, Told, Wrong, events

PART, STEPS = 700, 8  # lines of a file; requests until a question must be answered
HEADING = re.compile(r"§(\d+[a-z]?)\. ([^\[]{12,90})$")
STANDING = """You are a careful reader who works on the files of a folder with the tools below. The files part-01.txt, part-02.txt and so on are, one behind the other, title 28 of the United States Code with its notes.
Never answer from memory: find the place with Grep or Glob first, then read it. Make one or two calls at a time. When you have what was asked for, answer in at most three sentences and give the section's number.
What follows are the house's rules on how such texts are cited; you need not read them aloud.

"""


def tool(name: str, said: str, **fields: tuple[str, str]) -> Told:
    """fields: type and words of each; one whose words begin with a small letter may be left out."""
    return {"name": name, "description": said, "input_schema": {"$schema": "https://json-schema.org/draft/2020-12/schema", "type": "object", "additionalProperties": False,
                                                                "properties": {k: {"type": t, "description": d} for k, (t, d) in fields.items()}, "required": [k for k, (_, d) in fields.items() if d[0].isupper()]}}


TOOLS = [
    tool("Read", "Reads a file of the folder. Gives at most 400 lines, each with its number in front. With offset and limit a part of it: use them when you know the line.",
         file_path=("string", "The file's name, for example part-07.txt"), offset=("integer", "the first line wanted, counted from 1"), limit=("integer", "how many lines")),
    tool("Grep", "Looks for a regular expression in all files and gives the lines that hold it as file:line:text, at most 40 of them.",
         pattern=("string", "The regular expression, as Python's re takes it"), path=("string", "one file only")),
    tool("Glob", "Gives the names of the files that fit a pattern such as part-0*.txt.", pattern=("string", "The pattern")),
    tool("Bash", "Runs a command in a shell. Not allowed in this folder: use the other tools.", command=("string", "The command"), description=("string", "what it does, in a few words")),
]


@dataclass(frozen=True)
class Reply:
    body: dict[str, object]  # what was asked
    blocks: list[Told]
    stop: str
    prompt: int  # tokens
    remembered: int
    written: int


class Files:
    """The statute as a folder that the model's calls can read."""

    def __init__(self, law: str) -> None:
        lines = law.splitlines()
        self.parts = {f"part-{i // PART + 1:02d}.txt": lines[i : i + PART] for i in range(0, len(lines), PART)}
        found = [m for line in lines if (m := HEADING.match(line))]
        often = Counter(m[2] for m in found)
        self.sections = [(m[1], m[2]) for m in found if often[m[2]] == 1]

    def call(self, name: str, given: Told) -> tuple[str, bool]:
        """What the model asked for, carried out; and whether it was an error."""
        if name == "Read":
            lines = self.parts.get(str(given.get("file_path", "")).split("/")[-1])
            if lines is None:
                return f"There is no such file. The files are part-01.txt to {list(self.parts)[-1]}.", True
            at, many = max(int(given.get("offset") or 1), 1), min(max(int(given.get("limit") or 400), 1), 400)
            return "\n".join(f"{at + i:6d}\t{x[:2000]}" for i, x in enumerate(lines[at - 1 : at - 1 + many])) or "The file is shorter than that.", False
        if name == "Grep":
            try:
                pattern = re.compile(str(given.get("pattern", "")))
            except re.error as why:
                return f"Not a regular expression: {why}", True
            only = str(given.get("path") or "").split("/")[-1]
            hits = [f"{n}:{i + 1}:{x[:300]}" for n, lines in self.parts.items() if only in ("", ".", n) for i, x in enumerate(lines) if pattern.search(x)]
            return "\n".join(hits[:40]) + (f"\n({len(hits) - 40} more)" if len(hits) > 40 else "") or "No line holds that.", False
        if name == "Glob":
            return "\n".join(self.parts), False
        return "Permission to use this tool has been denied.", True


class Sessions:
    def __init__(self, door: Door, law: str, save: Path | None, over: Callable[[], bool]) -> None:
        self.door, self.files, self.save, self.over, self.lock, self.did = door, Files(law), save, over, threading.Lock(), Counter[str]()
        self.system = [{"type": "text", "text": "x-anthropic-billing-header: cc_version=2.1.358; cc_entrypoint=cli;"},
                       {"type": "text", "text": STANDING + law[200_000:244_000], "cache_control": {"type": "ephemeral"}}]
        self.first, self.speeds, self.again = list[float](), list[float](), list[int]()  # seconds to the first block; words a second of a request; tokens of a chat that were read again

    def ask(self, said: list[Told], temperature: float) -> Reply:
        *before, last = said
        *others, end = last["content"]  # the last block carries the mark, no other one does
        body = {"model": NAME, "max_tokens": 3000, "stream": True, "system": self.system, "tools": TOOLS, "temperature": temperature, "thinking": {"type": "adaptive"}, "output_config": {"effort": "medium"},
                "messages": [*before, {**last, "content": [*others, {**end, "cache_control": {"type": "ephemeral"}}]}]}
        blocks, parts, kinds, stop, usage, began = list[Told](), list[list[str]](), list[str](), "", dict[str, int](), time.monotonic()
        line, reply = self.door.post("/v1/messages?beta=true", body)
        for e in events(reply):
            kinds.append(e["type"])
            match e["type"]:
                case "error":
                    raise Wrong(f"a session: {e}")
                case "content_block_start":
                    if not blocks:
                        self.first.append(time.monotonic() - began)
                    blocks.append(dict(e["content_block"]))
                    parts.append([])
                case "content_block_delta" if e["delta"]["type"] == "signature_delta":
                    blocks[-1]["signature"] = e["delta"]["signature"]
                case "content_block_delta":
                    parts[-1].append(next(v for k, v in e["delta"].items() if k != "type"))
                case "message_delta":
                    stop, usage = e["delta"]["stop_reason"], e["usage"]
        line.close()
        if kinds[:1] != ["message_start"] or kinds[-1:] != ["message_stop"] or kinds.count("content_block_start") != kinds.count("content_block_stop"):
            raise Wrong(f"a session: a stream of {Counter(kinds)}")
        for block, some in zip(blocks, parts, strict=True):
            text = "".join(some)
            if block["type"] != "tool_use":
                block["thinking" if block["type"] == "thinking" else "text"] = text
            elif stop != "max_tokens":  # else its words may end anywhere, and nobody calls it
                try:
                    block["input"] = json.loads(text or "{}")
                except json.JSONDecodeError as why:
                    raise Wrong(f"a session: a call whose words are no JSON ({why}): {text[:200]!r}") from None
        if usage["output_tokens"] > 50:
            self.speeds.append(usage["output_tokens"] / (time.monotonic() - began))
        return Reply(body, blocks, stop, usage["input_tokens"] + usage["cache_read_input_tokens"], usage["cache_read_input_tokens"], usage["output_tokens"])

    def one(self, rnd: random.Random) -> None:
        temperature, said, replies = rnd.choice((0.0, 1.0)), list[Told](), list[Reply]()
        for _ in range(rnd.randint(1, 3)):
            number, heading = rnd.choice(self.files.sections)
            said.append({"role": "user", "content": [{"type": "text", "text": f'Which section of the title has the heading "{heading}"? Look it up in the files, read its first lines and give its number.'}]})
            if not self.answered(rnd, said, replies, temperature, number):
                break
        if self.save and not temperature and len(replies) > 1:
            self.keep(rnd, replies)

    def answered(self, rnd: random.Random, said: list[Told], replies: list[Reply], temperature: float, number: str) -> bool:
        """Request after request until the model answers without a call. False: the session is at its end."""
        for _ in range(STEPS):
            if self.over():
                return False
            got = self.ask(said, temperature)
            with self.lock:
                self.did["requests"] += 1
                if replies:
                    self.again.append(replies[-1].prompt + replies[-1].written - got.remembered)
            replies.append(got)
            if got.stop == "max_tokens" or not got.blocks:
                self.did["cut off"] += 1
                return False
            said.append({"role": "assistant", "content": got.blocks})
            calls = [b for b in got.blocks if b["type"] == "tool_use"]
            if not calls:
                words = " ".join(b.get("text", "") for b in got.blocks)
                self.did["right" if re.search(rf"(?<!\d){re.escape(number)}(?!\d)", words) else "other answers"] += 1
                return True
            results = list[Told]()
            for b in calls:
                text, bad = self.files.call(b["name"], b["input"])
                self.did["calls refused" if bad else "calls"] += 1
                results.append({"type": "tool_result", "tool_use_id": b["id"], "content": text, **({"is_error": True} if bad else {})})
            said.append({"role": "user", "content": results})
            time.sleep(rnd.random() * 0.3)
        self.did[f"not answered in {STEPS} steps"] += 1
        return False

    def keep(self, rnd: random.Random, replies: list[Reply]) -> None:
        tokens: list[int] = self.door.told("/v1/messages/tokenize", {k: v for k, v in replies[-1].body.items() if k != "stream"})["ids"]
        answers = [(r.prompt, r.written, 0.0, 0) for r in replies[:-1] if r.written > 1 and r.prompt + r.written <= len(tokens)]
        if answers:
            end, name = answers[-1][0] + answers[-1][1], f"{rnd.getrandbits(40):010x}"
            assert self.save
            (self.save / f"session-{name}.json").write_text(json.dumps({"name": f"session-{end}-t0-{name}", "tokens": tokens[:end], "answers": answers}))

    def told(self) -> str:
        if not self.first:
            return "sessions: none"
        first, again = sorted(self.first), sorted(self.again) or [0]
        return (f"sessions: {dict(self.did)}; first word {statistics.median(first):.2f} s in the middle, {first[int(0.9 * (len(first) - 1))]:.2f} at nine tenths, {first[-1]:.2f} at most; "
                f"{statistics.median(self.speeds or [0]):.0f} words a second of a request; of a chat that goes on {statistics.median(again):.0f} tokens in the middle and {again[-1]} at most were read again, "
                f"over 64 in {sum(x > 64 for x in again)} of {len(self.again)}")
