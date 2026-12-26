# SPDX-License-Identifier: Apache-2.0
"""What the server writes and reads, against the maker's own renderer and parser (test_server_maker_side.py), on made-up chats of public words."""
from __future__ import annotations

import dataclasses
import json
import os
import random
import subprocess
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from models.inkling2.places import MAKER
from models.inkling2.server import chats, messages
from models.inkling2.server.answers import Answers
from models.inkling2.server.chat import Call, Speech, Thought
from models.inkling2.server.marks import KIND, WHO, Mark
from models.inkling2.server.prompt import Writer
from models.inkling2.server.reader import Adds, CallOpens, Closes, Event, Reader, SpeechOpens, ThoughtOpens
from models.inkling2.server.tokens import Tokens
from models.inkling2.tests.test_server_playback import tokens  # noqa: F401

SITE = MAKER / "renderers"
PYTHON = Path(os.environ.get("MAKER_PYTHON", "python3"))  # one with torch 2.11 or later
WORDS = ["the", " river", " runs", "\n", "\n\n", "  ", "\t", " to", " 1912", ", ", ". ", "é", " 漢字", "🙂", "👩‍👩‍👧", "\u2028", "x = {", "}", '"', "\\", "\\n", "[1, 2]", "</a>", "&amp;", "'", "—", " ------", "_kwargs",
         "<|end_message|>", "<|message_model|>", '{"name": "w"}', "\x7f", "ﬁ", "א", "%", "```python\n"]


class Maker:
    def __init__(self, process: subprocess.Popen[str]) -> None:
        self.process = process

    def __call__(self, question: dict[str, Any]) -> dict[str, Any]:
        if self.process.stdin is None or self.process.stdout is None:
            raise RuntimeError("no pipes")
        self.process.stdin.write(json.dumps(question) + "\n")
        self.process.stdin.flush()
        answer: dict[str, Any] = json.loads(self.process.stdout.readline())
        return answer


@pytest.fixture(scope="session")
def maker() -> Iterator[Maker]:
    if not (SITE / "tml_renderers").exists() or not PYTHON.exists():
        pytest.skip(f"could not check: the maker's renderer needs {SITE} and {PYTHON}")
    side = Path(__file__).with_name("test_server_maker_side.py")
    with subprocess.Popen([str(PYTHON), str(side), str(SITE)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as process:
        yield Maker(process)
        process.terminate()


def words(dice: random.Random, most: int = 12) -> str:
    return "".join(dice.choices(WORDS, k=dice.randint(1, most)))


def value(dice: random.Random, depth: int = 0) -> Any:
    match dice.randint(0, 5 if depth > 2 else 7):
        case 0:
            return dice.choice([None, True, False])
        case 1:
            return dice.randint(-(2**53), 2**53)
        case 2:
            return dice.choice([0.5, -1.25, 3.0, 0.1])
        case 3 | 4 | 5:
            return words(dice)
        case 6:
            return [value(dice, depth + 1) for _ in range(dice.randint(0, 3))]
        case _:
            return {words(dice, 2): value(dice, depth + 1) for _ in range(dice.randint(0, 3))}


def arguments(dice: random.Random) -> dict[str, Any]:
    return {words(dice, 2): value(dice, 1) for _ in range(dice.randint(0, 4))}


def an_answer(dice: random.Random) -> str:
    """Mostly as the model writes, sometimes not. Marks are spelled out; text that spells a mark is one here."""
    out = []
    end = "<|end_message|>"
    for _ in range(dice.randint(1, 5)):
        who = "" if dice.random() < 0.05 else "<|message_model|>"
        match dice.randint(0, 3):
            case 0:
                out.append(f"{who}<|content_thinking|>{words(dice).replace(end, dice.choice([end, *'1234567']))}")
            case 1:
                out.append(f"{who}<|content_text|>{words(dice).replace(end, dice.choice([end, *'1234567']))}")
            case _:
                name, args = dice.choice(["w", "get_weather", "Bäcker"]), arguments(dice)
                compact = json.dumps(args, ensure_ascii=False, separators=(",", ":")).replace(end, dice.choice([end, *"1234567"]))
                loose = json.dumps(args, ensure_ascii=dice.random() < 0.5, indent=dice.choice([None, 1])).replace(end, "")
                form = dice.choices(
                    [f'{{"name":"{name}","args":{compact}}}', f'{{"name": "{name}", "args": {loose}}}', f'\n{{ "args": {loose}, "name": "{name}" }} ', f'{{"name":"{name}","args":{compact},"trace":1}}',
                     f'{{"name":"{name}","arguments":{compact}}}', f'{{"name":"{name}","args":{compact[:-1]}', f'{{"name":"{name}","args":[1]}}', f'{{"name":"other","args":{compact}}}', f'{{"name":"{name}"}}', ""],
                    weights=[8, 6, 3, 1, 1, 1, 1, 1, 1, 1])[0]
                header = name if dice.random() < 0.9 else ""
                out.append(f"{who}{header}<|content_invoke_tool_json|>{form}")
        out.append(end)
    return "".join(out) + "<|content_model_end_sampling|>"


def read(tokens: Tokens, numbers: list[int], cut: bool, dice: random.Random) -> tuple[Reader, list[Event]]:
    ids = iter(f"call_{n}" for n in range(1000))
    reader, events, at = Reader(tokens, lambda: next(ids)), [], 0
    while at < len(numbers):
        some = dice.randint(1, 9)
        events += reader.take(numbers[at : at + some])
        at += some
    return reader, events + (reader.cut() if cut else [])


def said(parts: list[Thought | Speech | Call]) -> tuple[str, str, list[tuple[str, Any]]]:
    return ("".join(p.text for p in parts if isinstance(p, Thought)), "".join(p.text for p in parts if isinstance(p, Speech)),
            [(p.name, json.loads(p.args)) for p in parts if isinstance(p, Call)])


def calls_of(message: dict[str, Any]) -> list[tuple[str, Any]]:
    return [(c["function"]["name"], json.loads(c["function"]["arguments"])) for c in message["tool_calls"] or []]


def replay(events: list[Event]) -> list[Thought | Speech | Call]:
    """What a client that listens to the events has in the end. Every part is opened, then closed, one at a time."""
    parts: list[Thought | Speech | Call] = []
    opened: ThoughtOpens | SpeechOpens | CallOpens | None = None
    text = ""
    for event in events:
        match event:
            case Adds(more):
                assert opened is not None and more
                text += more
            case Closes():
                match opened:
                    case ThoughtOpens():
                        parts.append(Thought(text))
                    case SpeechOpens():
                        parts.append(Speech(text))
                    case CallOpens(id, name):
                        parts.append(Call(id, name, text.encode()))
                    case None:
                        raise AssertionError("closed, but never opened")
                opened, text = None, ""
            case _:
                assert opened is None
                opened = event
    assert opened is None
    return parts


def strays(tokens: Tokens, numbers: list[int]) -> list[Speech]:
    """Words that stand in no message. The maker drops them without a word, the server gives them as speech."""
    out, some, inside, named = [], list[int](), False, False
    for number in numbers:
        if number in (Mark.END_MESSAGE, Mark.CONTENT_MODEL_END_SAMPLING) or (not inside and number in WHO | KIND):
            if some and not (named and number in KIND):
                out.append(Speech(tokens.spell(some).decode("utf-8", "replace")))
            some, inside, named = [], number in KIND, number in WHO
        elif not inside:
            some.append(number)
    return out


def test_answers_are_read_as_the_maker_reads_them(maker: Maker, tokens: Tokens) -> None:  # noqa: F811
    dice, seen = random.Random(1225), {"read": 0, "calls": 0, "refused": 0, "cut": 0, "one call more": 0, "strays": 0}
    for n in range(600):
        numbers = tokens.raw(an_answer(dice)).tolist()
        if cut := n % 4 == 0:
            numbers = numbers[: dice.choice([dice.randint(1, len(numbers) - 1), max(1, len(numbers) - dice.randint(2, 6))])]
        theirs = maker({"parse": numbers, "cut": cut})
        reader, events = read(tokens, numbers, cut, dice)
        parts = list(reader.parts)
        for stray in strays(tokens, numbers):
            seen["strays"] += 1
            parts.remove(stray)
        thought, speech, calls = said(parts)
        assert reader.done
        if "refused" in theirs:
            seen["refused"] += 1
            assert reader.odd or not reader.parts, (theirs, numbers)
            continue
        message = theirs["said"]
        their_calls = calls_of(message)
        if cut and not reader.odd and reader.parts:  # what the next prompt will hold is a whole answer to the maker too, and says the same
            closed = maker({"parse": reader.numbers, "cut": False})["said"]
            assert (thought, speech, calls) == (closed["reasoning_content"] or "", closed["content"] or "", calls_of(closed))
        elif not cut and numbers[-2] == Mark.END_MESSAGE:
            assert reader.numbers == numbers
        if cut and len(calls) == len(their_calls) + 1:  # its arguments were whole, only the last brace was cut off
            seen["one call more"] += 1
            calls.pop()
        assert (thought, speech, calls) == (message["reasoning_content"] or "", message["content"] or "", their_calls), numbers
        if not reader.odd and not cut:
            assert said(replay(events)) == said(reader.parts)
        seen["read"] += 1
        seen["calls"] += len(calls)
        seen["cut"] += cut
    print(seen)
    assert min(seen.values()) >= 5 and seen["read"] > 300 and seen["calls"] > 200, seen


def said_words(dice: random.Random) -> str:
    return "" if dice.random() < 0.05 else words(dice)


def texts(dice: random.Random) -> str | list[dict[str, Any]]:
    return said_words(dice) if dice.random() < 0.5 else [{"type": "text", "text": said_words(dice)} for _ in range(dice.randint(1, 3))]


def schema(dice: random.Random) -> dict[str, Any]:
    return {"type": "object", "properties": {words(dice, 2): {"type": dice.choice(["string", "number"]), "description": words(dice)} for _ in range(dice.randint(0, 3))}, "additionalProperties": False}


def answered(dice: random.Random, calls: list[str]) -> list[str]:
    """Which calls the results answer, and in which order."""
    some = dice.sample(calls, dice.randint(0, len(calls)))
    return some if dice.random() < 0.7 else sorted(some, key=calls.index)


def a_chat_in_messages(dice: random.Random) -> dict[str, Any]:
    tools = [{"name": f"t{n}", "description": words(dice), "input_schema": schema(dice)} | ({"defer_loading": True} if n > 1 else {}) for n in range(dice.randint(0, 5))]
    messages: list[dict[str, Any]] = [{"role": "user", "content": texts(dice)}]
    ids = iter(range(1000))
    for _ in range(dice.randint(0, 6)):
        blocks: list[dict[str, Any]] = []
        for _ in range(dice.randint(0, 4)):
            blocks.append(dice.choice([{"type": "thinking", "thinking": said_words(dice), "signature": "s"}, {"type": "text", "text": said_words(dice)},
                                       {"type": "tool_use", "id": f"c{next(ids)}", "name": dice.choice(["t0", "t1", "Bäcker"]), "input": arguments(dice)}]))
        messages.append({"role": "assistant", "content": blocks if blocks or dice.random() < 0.5 else said_words(dice)})
        if dice.random() < 0.1:
            messages.append({"role": "assistant", "content": said_words(dice)})
        if dice.random() < 0.1:
            messages.append({"role": "system", "content": texts(dice)})
        content: list[dict[str, Any]] = []
        for call in answered(dice, [b["id"] for b in blocks if b["type"] == "tool_use"]):
            named = [{"type": "tool_reference", "tool_name": f"t{dice.randint(0, 4)}"} for _ in range(dice.randint(1, 3))] if dice.random() < 0.4 else []
            said: str | list[dict[str, Any]] = texts(dice)
            result: dict[str, Any] = {"type": "tool_result", "tool_use_id": call, "content": [*(said if isinstance(said, list) else []), *named] if named else said}
            if dice.random() < 0.2:
                result["is_error"] = dice.random() < 0.7
            if dice.random() < 0.05:
                del result["content"]
            content.append(result)
        if content and dice.random() < 0.2:
            messages.append({"role": "user", "content": [content.pop(0)]})
        messages.append({"role": "user", "content": [*content, *({"type": "text", "text": said_words(dice)} for _ in range(dice.randint(0 if content else 1, 2)))]})
    system = {} if dice.random() < 0.3 else {"system": texts(dice)}
    return {"messages": messages, **system, **({"tools": tools} if tools else {})}


def marked(dice: random.Random, asked: dict[str, Any]) -> dict[str, Any]:
    """The same chat, some of its blocks marked as a client marks what it wants kept."""
    asked = json.loads(json.dumps(asked))
    held = [m["content"] for m in asked["messages"]] + [asked.get("system"), asked.get("tools")]
    for block in [block for blocks in held if isinstance(blocks, list) for block in blocks]:
        if dice.random() < 0.3:
            block["cache_control"] = dice.choice([{"type": "ephemeral"}, {"type": "ephemeral", "ttl": "1h"}, None])
    return asked


def a_chat_in_chats(dice: random.Random) -> dict[str, Any]:
    tools = [{"type": "function", "function": {"name": f"t{n}", "description": words(dice), "parameters": schema(dice)}} for n in range(dice.randint(0, 3))]
    messages: list[dict[str, Any]] = [{"role": "system", "content": texts(dice)}] if dice.random() < 0.6 else []
    messages.append({"role": "user", "content": texts(dice)})
    ids = iter(range(1000))
    for _ in range(dice.randint(0, 6)):
        calls: list[dict[str, Any]] = [{"id": f"c{next(ids)}", "type": "function", "function": {"name": dice.choice(["t0", "t1", "Bäcker"]), "arguments": json.dumps(arguments(dice))}} for _ in range(dice.randint(0, 3))]
        answer: dict[str, Any] = {"role": "assistant", "content": dice.choice([None, "", said_words(dice)])}
        messages.append(answer | ({"reasoning_content": said_words(dice)} if dice.random() < 0.5 else {}) | ({"tool_calls": calls} if calls else {}))
        for call in answered(dice, [c["id"] for c in calls]):
            messages.append({"role": "tool", "tool_call_id": call, "content": texts(dice)} | ({"name": "other"} if dice.random() < 0.1 else {}))
        if dice.random() < 0.7:
            messages.append({"role": dice.choice(["user", "user", "user", "system"]), "content": texts(dice)})
    return {"messages": messages, **({"tools": tools} if tools else {})}


def spelled(tokens: Tokens, numbers: list[int]) -> list[int | str]:
    out: list[int | str] = []
    run: list[int] = []
    for number in [*numbers, -1]:
        if 0 <= number < Mark.MESSAGE_USER:
            run.append(number)
            continue
        if run:
            out.append(tokens.spell(run).decode())
            run = []
        out.append(number)
    return out[:-1]


@pytest.mark.parametrize("door", ["messages", "chat"])
def test_chats_are_written_as_the_maker_writes_them(maker: Maker, tokens: Tokens, door: str) -> None:  # noqa: F811
    dice, seen = random.Random(door), {"chats": 0, "marks": 0, "calls": 0, "results": 0, "declared late": 0, "places": 0}
    writer = Writer(tokens, Answers(0), 1_000_000)
    for _ in range(300):
        asked = a_chat_in_messages(dice) if door == "messages" else a_chat_in_chats(dice)
        effort = dice.choice([0.0, 0.1, 0.2, 0.7, 0.9, 0.99])
        theirs = maker({"door": door, "effort": effort, "asked": asked})
        body = json.dumps({"model": "m", "max_tokens": 1, **(marked(dice, asked) if door == "messages" else asked), **({"output_config": {"effort": "low"}} if door == "messages" else {})}).encode()
        talk = messages.read(body).talk if door == "messages" else chats.read(body).talk
        prompt = writer.prompt(dataclasses.replace(talk, effort=effort))
        ours = spelled(tokens, prompt.row.tolist())
        assert theirs == {"said": ours}, body.decode()
        assert all(prompt.row[p - 1] in (Mark.END_MESSAGE, Mark.CONTENT_MODEL_END_SAMPLING) and prompt.row[p] in WHO for p in prompt.partings)
        seen["places"] += len(prompt.partings)
        seen["chats"] += 1
        seen["marks"] += sum(isinstance(x, int) for x in ours)
        seen["calls"] += ours.count(Mark.CONTENT_INVOKE_TOOL_JSON)
        seen["results"] += ours.count(Mark.MESSAGE_TOOL)
        seen["declared late"] += ours.count("tool_declare") - bool(asked.get("tools"))
    print(seen)
    assert seen["calls"] > 200 and seen["results"] > 150 and (door == "chat" or seen["declared late"] > 10), seen
