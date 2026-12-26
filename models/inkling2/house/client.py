# SPDX-License-Identifier: Apache-2.0
"""A real client of the product: it asks over HTTP, as his programs do, and writes down what it asked and what it got, in tokens. It knows nothing of cards or layers.

    python -m models.inkling2.house.client http://127.0.0.1:18046 TEXT.json OUT.json [--tokens 24] [--longest 1200]

TEXT.json: a public text with its `tokens`. The scenes: a chat alone; the same chat goes on; three at once, at temperature 1; the three go on at once, with 5, 35 and 65 new tokens; one that goes
away in the middle; one of the three once more, alone; a chat through the `openai` and one through the `anthropic` package. With --kept (the product has a store of kept chats, and no more seats
than three): the first chat comes back after three others have taken its seat; three chats with the same opening, of which the third need not read it again; two with an opening that the client
has marked, of which the second need not. Exit 1: something about the answers themselves is wrong (not their words: those are looked up afterwards).
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
import time
import urllib.request
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

NAME = "inkling-2-small"
LONGEST = 100.0  # seconds without a byte from the server
OPENING = 1100  # tokens: a mark is made where chats part when it saves the next one more than 1,024 (run/plan.py, Marks)


@dataclass(frozen=True)
class Told:
    name: str
    prompt: list[int]
    answer: list[int]
    temperature: float
    seed: int
    remembered: int  # tokens of the prompt that were not read again; -1: the client left before it was told
    end: str  # finish_reason; empty: the client left
    first: float  # seconds to the first token
    whole: float  # and to the last


class Client:
    def __init__(self, url: str) -> None:
        self.url = url

    def get(self, path: str) -> str:
        with urllib.request.urlopen(self.url + path, timeout=LONGEST) as reply:
            text: str = reply.read().decode()
            return text

    def ask(self, name: str, prompt: list[int], longest: int, temperature: float = 0.0, seed: int = 0, leave_after: int | None = None, to_its_end: bool = False) -> Told:
        """A text gone on with, token by token; the client leaves after `leave_after` tokens. to_its_end: not beyond the end of the model's turn."""
        body = {"model": NAME, "prompt": prompt, "max_tokens": longest, "temperature": temperature, "seed": seed, "stream": True, "stream_options": {"include_usage": True},
                "ignore_eos": not to_its_end, "skip_special_tokens": False, "return_token_ids": True}
        request = urllib.request.Request(self.url + "/v1/completions", json.dumps(body).encode(), {"content-type": "application/json"})
        answer, end, remembered, began, first = list[int](), "", -1, time.monotonic(), 0.0
        with urllib.request.urlopen(request, timeout=LONGEST) as reply:
            for line in reply:
                if not line.startswith(b"data: {"):
                    continue
                piece = json.loads(line[6:])
                if "error" in piece:
                    raise RuntimeError(f"{name}: {piece['error']}")
                for choice in piece["choices"]:
                    answer += choice.get("token_ids", ())
                    end = choice["finish_reason"] or end
                first = first or (time.monotonic() - began if answer else 0.0)
                if piece.get("usage"):
                    remembered = piece["usage"]["prompt_tokens_details"]["cached_tokens"]
                if leave_after is not None and len(answer) >= leave_after:
                    break
        return Told(name, prompt, answer, temperature, seed, remembered, end, first, time.monotonic() - began)

    def quiet(self, seconds: float) -> None:
        """Until the engine works on nothing any more."""
        until = time.monotonic() + seconds
        while any(line.startswith("vllm:num_requests_running{") and float(line.split()[-1]) for line in self.get("/metrics").splitlines()):
            if time.monotonic() > until:
                raise TimeoutError(f"the engine still works {seconds:.0f} s after its last client has left")
            time.sleep(0.05)


def at_once(asks: list[Callable[[], Told]]) -> list[Told]:
    got: dict[int, Told] = {}

    def one(i: int) -> None:
        got[i] = asks[i]()

    threads = [threading.Thread(target=one, args=(i,)) for i in range(len(asks))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if len(got) != len(asks):
        raise RuntimeError(f"of {len(asks)} questions at once {len(got)} were answered")
    return [got[i] for i in range(len(asks))]


def scenes(client: Client, text: list[int], n: int, longest: int, kept: bool, say: Callable[[Told], None]) -> None:
    """n: tokens of an answer. longest: of a prompt; the others are parts of it."""
    some = iter(range(0, len(text), longest))  # every prompt from another place of the text

    def part(tokens: int) -> list[int]:
        at = next(some)
        return text[at : at + tokens]

    def ask(*what: object, **more: object) -> Told:
        told = client.ask(*what, **more)  # type: ignore[arg-type]
        say(told)
        return told

    one = ask("alone", part(longest // 4), n)
    more = ask("the same chat goes on", [*one.prompt, *one.answer, *text[longest // 4 : longest // 4 + 30]], n)
    remembers(more, one)
    three = [("a short one of three", part(10), n, 1.0, 11), ("a middle one of three", part(longest // 6), n, 1.0, 2**63 + 5), ("a long one of three", part(longest), n, 1.0, 13)]
    were = at_once([lambda a=a: client.ask(*a) for a in three])  # type: ignore[misc]
    for told in were:
        say(told)
    # A few new words behind each, all at once, and each turn chooses its tokens in its own way: all that a prompt with few new tokens has to bring along (run/README.md, Telling).
    few = [(f"{t.name}, going on", [*t.prompt, *t.answer, *text[longest + 40 * i : longest + 40 * i + 5 + 30 * i]], n, 1.0 - 0.3 * i, t.seed + 1) for i, t in enumerate(were)]
    for told, before in zip(at_once([lambda a=a: client.ask(*a) for a in few]), were):  # type: ignore[misc]
        say(told)
        remembers(told, before)
    ask("goes away in the middle", part(longest // 20), 2000, leave_after=5)
    client.quiet(20)
    ask("the middle one again, alone", *three[1][1:])
    if not kept:
        return
    remembers(ask("the first chat comes back", [*more.prompt, *more.answer, *text[longest // 4 + 30 : longest // 4 + 60]], n), more)
    opening = text[-OPENING:]
    for i, (name, remembered) in enumerate((("an opening and a question", 0), ("the same opening, another question", 0), ("the same opening, a third question", OPENING))):
        told = ask(name, [*opening, *text[50 * i : 50 * i + 40]], n)
        if told.remembered != remembered:
            raise RuntimeError(f"{name}: {told.remembered} tokens were remembered, not {remembered}")


def remembers(more: Told, one: Told) -> None:
    """The answer's last token was never fed, and rows enter the drafter's memory in lots of eight: of a lot that is not full they are read again."""
    fed = len(one.prompt) + len(one.answer) - 1
    if not fed - 7 <= more.remembered <= fed:
        raise RuntimeError(f"{more.name}: {more.remembered} tokens were remembered, {fed} had been fed")


def marked_opening(url: str, n: int) -> None:
    """As his programs do it: long words of the system, marked by the client, behind them a few that are others in every chat, then a question. The second time the long ones need not be read
    again. That is the mark's doing: a seat cannot go back over a whole question by itself (seats.h), and the server's own mark stands behind all of the system's words (server/chat.py)."""
    import anthropic

    system = " ".join(f"Rule {i}: an answer names the case, the court and the year, and never more than {i % 7 + 2} cases." for i in range(80))
    story = " ".join(f"On day {i} the floor of the shop was wet and nobody had put up a sign." for i in range(1, 21))
    client, read = anthropic.Anthropic(base_url=url, auth_token="local", max_retries=0, timeout=LONGEST), list[int]()
    for place, question in (("Columbia", f"{story} Is that a premises liability claim?"), ("Charleston", "Who may be sued for a wet floor in a shop?")):
        words = [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}, {"type": "text", "text": f"The court sits in {place}."}]
        said = client.messages.create(model=NAME, max_tokens=n, system=words, messages=[{"role": "user", "content": question}])  # type: ignore[arg-type]
        read.append(said.usage.cache_read_input_tokens or 0)
        print(f"anthropic, an opening the client has marked: {said.usage.input_tokens} read, {read[-1]} remembered", flush=True)
    if read[0] or read[1] < OPENING:
        raise RuntimeError(f"an opening of more than {OPENING} tokens that the client has marked: {read} tokens were remembered")


def through_packages(url: str, n: int) -> None:
    """The two doors his programs use. The answers are printed for a reader; only their form is looked at here, because a cut-down model writes no sense."""
    import anthropic
    import openai

    question = "What is the statute of limitations for a premises liability claim in South Carolina?"
    chat = openai.OpenAI(base_url=url + "/v1", api_key="local", max_retries=0, timeout=LONGEST).chat.completions.create(model=NAME, messages=[{"role": "user", "content": question}], max_tokens=n)
    said = anthropic.Anthropic(base_url=url, auth_token="local", max_retries=0, timeout=LONGEST).messages.create(model=NAME, max_tokens=n, messages=[{"role": "user", "content": question}])
    assert chat.usage
    print(f"openai: {chat.usage.prompt_tokens} tokens asked, {chat.usage.completion_tokens} written, end {chat.choices[0].finish_reason}; "
          f"anthropic: {said.usage.input_tokens} + {said.usage.cache_read_input_tokens} asked, {said.usage.output_tokens} written, end {said.stop_reason}", flush=True)
    print(f"asked: {question}\nopenai: {chat.choices[0].message.model_dump(exclude_none=True)}\nanthropic: {[b.model_dump(exclude_none=True) for b in said.content]}", flush=True)
    if not 0 < chat.usage.completion_tokens <= n or not 0 < said.usage.output_tokens <= n:
        raise RuntimeError("an answer through a package is longer than was asked for, or empty")


def main() -> int:
    ask = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ask.add_argument("url")
    ask.add_argument("text", type=Path)
    ask.add_argument("out", type=Path)
    ask.add_argument("--tokens", type=int, default=24, help="of an answer")
    ask.add_argument("--longest", type=int, default=1200, help="of the longest prompt; the text must be four times as long")
    ask.add_argument("--kept", action="store_true", help="the product has a store of kept chats")
    args = ask.parse_args()
    client, told = Client(args.url), list[Told]()

    def say(one: Told) -> None:
        told.append(one)
        args.out.write_text(json.dumps([asdict(t) for t in told]))
        print(f"client: {one.name}: {len(one.prompt)} tokens asked, {one.remembered} remembered, {len(one.answer)} written, end {one.end or 'left'}; first after {one.first:.2f} s, whole {one.whole:.2f} s", flush=True)

    text = json.loads(args.text.read_text())["tokens"]
    if len(text) < 4 * args.longest + args.longest // 20:
        ask.error(f"{args.text} has {len(text)} tokens, too few for prompts of up to {args.longest}")
    scenes(client, text, args.tokens, args.longest, args.kept, say)
    through_packages(args.url, args.tokens)
    if args.kept:
        marked_opening(args.url, args.tokens)
    return 0


if __name__ == "__main__":
    sys.exit(main())
