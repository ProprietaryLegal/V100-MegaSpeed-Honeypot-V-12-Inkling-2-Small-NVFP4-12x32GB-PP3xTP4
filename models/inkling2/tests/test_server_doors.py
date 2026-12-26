# SPDX-License-Identifier: Apache-2.0
"""The whole server as a process of its own, asked by the `openai` and `anthropic` packages; in the engine's place a desk that plays back
answers written here. That tests the plumbing and nothing of the model."""
from __future__ import annotations

import json
import re
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import anthropic
import openai
import pytest

from models.inkling2.server.marks import Mark
from models.inkling2.server.tokens import Tokens
from models.inkling2.server.wire import listen
from models.inkling2.talk import COUNTS, Tally, Turn
from models.inkling2.tests.test_server_playback import HF, InjectedExit, Playback, begin, tokens  # noqa: F401

NAME = "inkling-2-small"
M, T, X, C, E, Z = (f"<|{m}|>" for m in ("message_model", "content_thinking", "content_text", "content_invoke_tool_json", "end_message", "content_model_end_sampling"))
ASKS = f'{M}{T}The user wants the weather.\n{E}{M}{X}Let me look.\n\n{E}{M}get_weather{C}{{"name": "get_weather", "args": {{"city": "Köln", "days": 2.0}}}}{E}{Z}'
TELLS = f"{M}{T}Sunny.{E}{M}{X}It is sunny in Köln: 21 °C 🙂.{E}{Z}"
SCHEMA = {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "number"}}, "required": ["city"]}
QUESTION: dict[str, Any] = {"role": "user", "content": "What is the weather in Köln?"}


@dataclass
class Served:
    desk: Playback
    url: str
    process: subprocess.Popen[str]
    tokens: Tokens

    def says(self, *answers: str) -> None:
        """The next turns get these answers, one after the other."""
        rows = iter([self.tokens.raw(a).tolist() for a in answers])
        self.desk.answer = lambda _: next(rows)
        self.desk.turns.clear()
        self.desk.remembered.clear()
        self.desk.cancelled.clear()

    def post(self, path: str, body: dict[str, Any]) -> tuple[int, Any]:
        ask = urllib.request.Request(self.url + path, json.dumps(body).encode(), {"content-type": "application/json"})
        try:
            with urllib.request.urlopen(ask, timeout=30) as reply:
                return reply.status, json.loads(reply.read())
        except urllib.error.HTTPError as refused:
            return refused.code, json.loads(refused.read())

    def get(self, path: str) -> str:
        with urllib.request.urlopen(self.url + path, timeout=30) as reply:
            text: str = reply.read().decode()
            return text


def process_of(folder: Path) -> tuple[subprocess.Popen[str], int]:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    command = [sys.executable, "-m", "models.inkling2.server", "--desk", str(folder / "desk"), "--words", str(HF), "--port", str(port), "--also", "deepseek-v4.1-flash"]
    return subprocess.Popen(command, cwd=Path(__file__).parents[3], stdout=(folder / "log").open("w"), stderr=subprocess.STDOUT, text=True), port


def start(desk: Playback, folder: Path, tokens: Tokens) -> Served:
    begin(desk, folder / "desk")
    process, port = process_of(folder)
    served = Served(desk, f"http://127.0.0.1:{port}", process, tokens)
    while True:
        assert process.poll() is None, (folder / "log").read_text()
        try:
            served.get("/health")
        except urllib.error.URLError:
            time.sleep(0.1)
        else:
            return served


@pytest.fixture(scope="module")
def served(tmp_path_factory: pytest.TempPathFactory, tokens: Tokens) -> Iterator[Served]:  # noqa: F811
    served = start(Playback(lambda _: [], longest_chat=5000), tmp_path_factory.mktemp("served"), tokens)
    yield served
    served.process.terminate()
    assert served.process.wait(20) in (0, -15)


def test_the_port_listens_before_the_engine_is_called(tmp_path: Path) -> None:
    """The engine says that the model is there as soon as the web server has called (house/run.py): whoever asks then must not be turned away."""
    with listen(tmp_path / "desk") as engine:
        engine.settimeout(60)
        process, port = process_of(tmp_path)
        try:
            engine.accept()[0].close()
            socket.create_connection(("127.0.0.1", port), timeout=5).close()
        finally:
            process.kill()
            process.wait()


def goes_on(served: Served) -> None:
    """The second prompt begins with the first one and its answer, token for token, and the desk had to read only what is new."""
    first, second = (turn.prompt.tolist() for turn in served.desk.turns)
    whole = first + served.tokens.raw(ASKS).tolist()
    assert second[: len(whole)] == whole
    assert served.desk.remembered[1] == len(whole)


def test_a_tool_and_its_result_in_the_messages_form(served: Served) -> None:
    served.says(ASKS, TELLS)
    client = anthropic.Anthropic(base_url=served.url, auth_token="local", max_retries=0)
    tools: list[Any] = [{"name": "get_weather", "description": "The weather.", "input_schema": SCHEMA}]
    asked: list[Any] = [QUESTION]
    kinds = []
    with client.messages.stream(model=NAME, max_tokens=1000, system="Be brief.", tools=tools, messages=asked) as stream:
        for event in stream:
            kinds.append(event.type)
        first = stream.get_final_message()
    thought, text, call = first.content
    assert thought.type == "thinking" and thought.thinking == "The user wants the weather.\n" and thought.signature
    assert text.type == "text" and text.text == "Let me look.\n\n"
    assert call.type == "tool_use" and call.name == "get_weather" and call.input == {"city": "Köln", "days": 2}
    assert first.stop_reason == "tool_use" and first.model == NAME
    assert first.usage.input_tokens == len(served.desk.turns[0].prompt) and first.usage.output_tokens == len(served.tokens.raw(ASKS))
    assert kinds.count("content_block_start") == kinds.count("content_block_stop") == 3 and kinds[0] == "message_start" and kinds[-1] == "message_stop"
    # What a client sends back: no thought, the text without the white space at its end.
    back = [{"type": "text", "text": "Let me look."}, {"type": "tool_use", "id": call.id, "name": call.name, "input": call.input}]
    more: list[Any] = [QUESTION, {"role": "assistant", "content": back}, {"role": "user", "content": [{"type": "tool_result", "tool_use_id": call.id, "content": "21 °C, sunny"}]}]
    second = client.messages.create(model=NAME, max_tokens=1000, system="Be brief.", tools=tools, messages=more)
    assert [b.type for b in second.content] == ["thinking", "text"] and second.stop_reason == "end_turn"
    assert second.content[1].type == "text" and second.content[1].text == "It is sunny in Köln: 21 °C 🙂."
    goes_on(served)
    assert second.usage.cache_read_input_tokens == served.desk.remembered[1]
    assert second.usage.input_tokens + served.desk.remembered[1] == len(served.desk.turns[1].prompt)


def test_a_tool_and_its_result_in_the_chat_form(served: Served) -> None:
    served.says(ASKS, TELLS)
    client = openai.OpenAI(base_url=served.url + "/v1", api_key="local", max_retries=0)
    tools: list[Any] = [{"type": "function", "function": {"name": "get_weather", "description": "The weather.", "parameters": SCHEMA}}]
    asked: list[Any] = [QUESTION]
    reasoning, content, name, arguments, ids, reasons, counts = "", "", "", "", list[str](), list[str](), []
    for chunk in client.chat.completions.create(model="deepseek-v4.1-flash", messages=asked, tools=tools, stream=True, stream_options={"include_usage": True}):
        assert chunk.model == "deepseek-v4.1-flash"
        if not chunk.choices:
            counts.append(chunk.usage)
            continue
        delta = chunk.choices[0].delta
        reasoning += getattr(delta, "reasoning", None) or ""
        content += delta.content or ""
        for call in delta.tool_calls or []:
            assert call.index == 0 and call.function is not None
            ids += [call.id] if call.id else []
            name += call.function.name or ""
            arguments += call.function.arguments or ""
        reasons += [chunk.choices[0].finish_reason] if chunk.choices[0].finish_reason else []
    assert (reasoning, content, name) == ("The user wants the weather.\n", "Let me look.\n\n", "get_weather")
    assert json.loads(arguments) == {"city": "Köln", "days": 2} and len(ids) == 1 and reasons == ["tool_calls"]
    assert len(counts) == 1 and counts[0] is not None and counts[0].completion_tokens == len(served.tokens.raw(ASKS))
    # No thought comes back, and the arguments are written anew.
    back = {"role": "assistant", "content": content, "tool_calls": [{"id": ids[0], "type": "function", "function": {"name": name, "arguments": '{"days":2,"city":"K\\u00f6ln"}'}}]}
    more: list[Any] = [QUESTION, back, {"role": "tool", "tool_call_id": ids[0], "content": "21 °C, sunny"}]
    second = client.chat.completions.create(model=NAME, messages=more, tools=tools)
    assert second.choices[0].message.content == "It is sunny in Köln: 21 °C 🙂." and second.choices[0].finish_reason == "stop"
    assert getattr(second.choices[0].message, "reasoning") == "Sunny."
    goes_on(served)
    assert second.usage is not None and second.usage.prompt_tokens_details is not None and second.usage.prompt_tokens_details.cached_tokens == served.desk.remembered[1]


def test_only_the_same_answer_in_the_same_chat_is_put_back(served: Served) -> None:
    """The thoughts a client did not send come back with the words they belong to, and with no others."""
    tools = [{"name": "get_weather", "input_schema": SCHEMA}]
    ask: dict[str, Any] = {"model": NAME, "max_tokens": 1000, "tools": tools, "output_config": {"effort": "high"}}
    served.says(*[ASKS] * 8)
    _, first = served.post("/v1/messages", {**ask, "messages": [{"role": "user", "content": "One?"}]})
    thought, said, call = first["content"]
    assert call["input"] == {"city": "Köln", "days": 2.0}
    results = [{"role": "user", "content": [{"type": "tool_result", "tool_use_id": call["id"], "content": "21 °C"}]}]
    answer = served.tokens.raw(ASKS).tolist()

    def second(question: str, blocks: list[dict[str, Any]], **more: Any) -> bool:
        """Whether the next prompt holds the first answer as it was written."""
        assert served.post("/v1/messages", {**ask, **more, "messages": [{"role": "user", "content": question}, {"role": "assistant", "content": blocks}, *results]})[0] == 200
        prompt = served.desk.turns[-1].prompt.tolist()
        at = prompt.index(Mark.MESSAGE_MODEL)
        return bool(prompt[at : at + len(answer)] == answer)

    assert second("One?", [said, call])
    assert second("One?", [thought, said, call])
    assert second("One?", [said, call], output_config={"effort": "low"})  # how much to think stands before the answer, but is not what it answers
    assert not second("Two?", [said, call])
    assert not second("One?", [{**said, "text": "Let me see."}, call])
    assert not second("One?", [said, {**call, "input": {"city": "Köln", "days": 3}}])
    assert not second("One?", [{**thought, "thinking": "Something else."}, said, call])


def test_a_note_to_the_seller_changes_no_prompt(served: Served) -> None:
    ask = {"model": NAME, "max_tokens": 1000, "messages": [QUESTION]}
    for n in (1, 2):
        served.says(TELLS)
        served.post("/v1/messages", {**ask, "system": [{"type": "text", "text": f"x-anthropic-billing-header: cch={n}"}, {"type": "text", "text": "Be brief."}]})
        assert served.desk.turns[0].prompt.tolist() == served.tokens.raw(f"<|message_system|>{X}Be brief.{E}<|message_system|>{X}Thinking effort level: 0.9{E}<|message_user|>{X}{QUESTION['content']}{E}").tolist()


def test_where_a_later_prompt_may_part_from_this_one(served: Served) -> None:
    """The engine is told the end of every block the client has marked, and always the end of the system's words, where another effort and another chat part from this one."""
    mark = {"cache_control": {"type": "ephemeral"}}
    system, user, line = f"<|message_system|>{X}", f"<|message_user|>{X}", "Thinking effort level: 0.9"

    def places(ask: dict[str, Any], *pieces: str) -> None:
        """The prompt is these pieces, and a place is named between each two of them."""
        served.says(TELLS)
        assert served.post("/v1/messages", {"model": NAME, "max_tokens": 100, **ask})[0] == 200
        assert served.desk.turns[0].prompt.tolist() == served.tokens.raw("".join(pieces)).tolist()
        assert served.desk.turns[0].marks == tuple(len(served.tokens.raw("".join(pieces[:n]))) for n in range(1, len(pieces)))

    places({"messages": [QUESTION]}, f"{system}{line}{E}{user}{QUESTION['content']}{E}")
    places({"messages": [QUESTION], "system": "Be brief."}, f"{system}Be brief.{E}", f"{system}{line}{E}{user}{QUESTION['content']}{E}")
    words = [{"type": "text", "text": "Be brief.", **mark}, {"type": "text", "text": "Be kind.", **mark}]
    question = [{"type": "text", "text": "One", **mark}, {"type": "text", "text": "Two"}, {"type": "text", "text": "Three", **mark}]
    places({"messages": [{"role": "user", "content": question}], "system": words}, f"{system}Be brief.{E}", f"{system}Be kind.{E}", f"{system}{line}{E}{user}One{E}", f"{user}Two{E}{user}Three{E}")
    calls = [{"type": "tool_use", "id": f"c{n}", "name": f"t{n}", "input": {}} for n in range(2)]
    results = [{"type": "tool_result", "tool_use_id": "c1", "content": "b", **mark}, {"type": "tool_result", "tool_use_id": "c0", "content": "a"}, {"type": "text", "text": "Go on."}]
    said = "".join(f'{M}t{n}{C}{{"name":"t{n}","args":{{}}}}{E}' for n in range(2)) + Z
    chat = [QUESTION, {"role": "assistant", "content": [calls[0], {**calls[1], **mark}]}, {"role": "user", "content": results}]
    places({"messages": chat}, f"{system}{line}{E}{user}{QUESTION['content']}{E}{said}", f"<|message_tool|>t0{X}a{E}<|message_tool|>t1{X}b{E}", f"{user}Go on.{E}")


def test_how_an_answer_may_end(served: Served) -> None:
    ask = {"model": NAME, "messages": [QUESTION]}
    served.says(*[TELLS] * 6)
    _, r = served.post("/v1/messages", {**ask, "max_tokens": 5})
    assert r["stop_reason"] == "max_tokens" and r["usage"]["output_tokens"] == 5
    _, r = served.post("/v1/messages", {**ask, "max_tokens": 1000, "stop_sequences": ["zzz", "in Köln:"]})
    assert r["content"][-1] == {"type": "text", "text": "It is sunny "} and (r["stop_reason"], r["stop_sequence"]) == ("stop_sequence", "in Köln:")
    _, r = served.post("/v1/chat/completions", {**ask, "stop": "Köln"})
    assert r["choices"][0]["message"]["content"] == "It is sunny in " and r["choices"][0]["finish_reason"] == "stop" and r["choices"][0]["stop_reason"] == "Köln"
    _, r = served.post("/v1/chat/completions", {**ask, "max_completion_tokens": 3})
    assert r["choices"][0]["finish_reason"] == "length" and r["choices"][0]["message"]["content"] is None
    _, r = served.post("/v1/messages", {**ask, "max_tokens": 1000, "thinking": {"type": "disabled"}})
    assert [b["type"] for b in r["content"]] == ["text"]
    effort = served.tokens.raw("Thinking effort level: 0<|end_message|>").tolist()
    prompt = served.desk.turns[-1].prompt.tolist()
    assert effort == prompt[2 : 2 + len(effort)]
    served.says(ASKS.replace(Z, f'{M}get_weather{C}{{"name":"get_weather","args":{{}}}}{E}{Z}'))
    _, r = served.post("/v1/messages", {**ask, "max_tokens": 1000, "tools": [{"name": "get_weather", "input_schema": SCHEMA}], "tool_choice": {"type": "auto", "disable_parallel_tool_use": True}})
    assert [b["type"] for b in r["content"]] == ["thinking", "text", "tool_use"] and r["stop_reason"] == "tool_use"


def test_a_named_tool_is_called(served: Served) -> None:
    served.says('{"name":"get_weather","args":{"city":"Bonn"}}' + E + Z)
    _, r = served.post("/v1/messages", {"model": NAME, "max_tokens": 100, "messages": [QUESTION], "tools": [{"name": "get_weather", "input_schema": SCHEMA}], "tool_choice": {"type": "tool", "name": "get_weather"}})
    assert r["content"][0]["name"] == "get_weather" and r["content"][0]["input"] == {"city": "Bonn"}
    begun = served.tokens.raw(f"{E}{M}get_weather{C}").tolist()
    assert served.desk.turns[0].prompt.tolist()[-len(begun) :] == begun


def test_what_cannot_be_served_is_refused_with_its_reason(served: Served) -> None:
    client = anthropic.Anthropic(base_url=served.url, auth_token="local", max_retries=0)
    asked: list[Any] = [QUESTION]
    with pytest.raises(anthropic.BadRequestError, match="unknown field `reasoning_level`"):
        client.messages.create(model=NAME, max_tokens=10, messages=asked, extra_body={"reasoning_level": 3})
    with pytest.raises(anthropic.NotFoundError, match="gpt-5"):
        client.messages.create(model="gpt-5", max_tokens=10, messages=asked)
    with pytest.raises(anthropic.BadRequestError, match=r"prompt is too long: \d+ tokens > 5000 maximum"):
        client.messages.create(model=NAME, max_tokens=10, messages=[{"role": "user", "content": "word " * 6000}])
    with pytest.raises(anthropic.BadRequestError, match="text only"):
        client.messages.create(model=NAME, max_tokens=10, messages=[{"role": "user", "content": [{"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "aaaa"}}]}])
    chat = openai.OpenAI(base_url=served.url + "/v1", api_key="local", max_retries=0)
    with pytest.raises(openai.BadRequestError) as refused:
        chat.chat.completions.create(model=NAME, messages=[{"role": "user", "content": "word " * 6000}])
    assert refused.value.code == "context_length_exceeded"
    with pytest.raises(openai.BadRequestError, match="logprobs"):
        chat.chat.completions.create(model=NAME, messages=[{"role": "user", "content": "a"}], logprobs=True)
    assert served.post("/v1/responses", {})[0] == 404


def test_a_client_that_leaves_stops_its_answer(served: Served) -> None:
    served.says(M + X + "word " * 3000 + E + Z)
    served.desk.pause = 0.01
    client = openai.OpenAI(base_url=served.url + "/v1", api_key="local", max_retries=0)
    stream = client.chat.completions.create(model=NAME, messages=[{"role": "user", "content": "a"}], stream=True)
    next(stream)
    stream.close()
    deadline = time.monotonic() + 10
    while not served.desk.cancelled and time.monotonic() < deadline:
        time.sleep(0.01)
    served.desk.pause = 0.0
    assert served.desk.cancelled == [served.desk.turns[0].name]


def test_the_doors_for_text_and_tokens(served: Served) -> None:
    text = f"{M}{X}One two <|end_message|>"
    status, r = served.post("/tokenize", {"model": NAME, "prompt": text, "return_token_strs": True})
    assert status == 200 and r["tokens"][:2] == [200001, 200004] and r["tokens"][-1] == 200010 and "".join(r["token_strs"]) == text and r["count"] == len(r["tokens"]) and r["max_model_len"] == 5000
    served.says(f" three.{E}{Z}", f" three.{E}{Z}")
    status, c = served.post("/v1/completions", {"model": NAME, "prompt": r["tokens"][:-1], "max_tokens": 50, "return_token_ids": True})
    assert status == 200 and c["choices"][0]["text"] == " three." and c["choices"][0]["finish_reason"] == "stop" and c["choices"][0]["token_ids"] == served.tokens.raw(f" three.{E}{Z}").tolist()
    assert served.desk.turns[0].prompt.tolist() == r["tokens"][:-1]
    pieces = openai.OpenAI(base_url=served.url + "/v1", api_key="local").completions.create(model=NAME, prompt=text, max_tokens=50, stream=True)
    assert "".join(p.choices[0].text for p in pieces) == " three."
    ask = {"model": NAME, "messages": [QUESTION], "system": "Be brief."}
    _, counted = served.post("/v1/messages/count_tokens", ask)
    _, listed = served.post("/v1/messages/tokenize", ask)
    served.says(TELLS)
    _, answered = served.post("/v1/messages", {**ask, "max_tokens": 100})
    assert counted["input_tokens"] == listed["count"] == len(listed["ids"]) == answered["usage"]["input_tokens"] + answered["usage"]["cache_read_input_tokens"]
    assert listed["ids"] == served.desk.turns[0].prompt.tolist()
    _, chat = served.post("/tokenize", {"messages": [{"role": "system", "content": "Be brief."}, QUESTION], "add_generation_prompt": True})
    assert chat["tokens"] == listed["ids"]


def test_counts_and_names_are_where_his_programs_look(served: Served) -> None:
    text = served.get("/metrics")
    for name in ("vllm:num_requests_running", "vllm:num_requests_waiting"):  # the router expects whole numbers
        line = next(line for line in text.splitlines() if line.startswith(name + "{"))
        assert re.fullmatch(re.escape(name) + r"\{\S*\} [0-9.]+", line) and float(line.split()[1]) == 0
    assert [m["id"] for m in json.loads(served.get("/v1/models"))["data"]] == [NAME, "deepseek-v4.1-flash"]
    assert [m.id for m in anthropic.Anthropic(base_url=served.url, auth_token="local").models.list()] == [NAME, "deepseek-v4.1-flash"]
    assert [m.max_model_len for m in openai.OpenAI(base_url=served.url + "/v1", api_key="local").models.list()] == [5000, 5000]  # type: ignore[attr-defined]


def test_the_fate_of_the_guesses_is_told(served: Served) -> None:
    """Three sorts of guess and one of rounds with counts that only fit their own names; sorts that never came are not there."""
    tally = Tally.of(served.desk.counted)  # looks into the same memory
    tally.drafter[2, 0, 16, 1, 1], tally.drafter[1, 6, 0, 0, 0], tally.copy[3, 28, 2, 0], served.desk.counted[COUNTS - tally.rounds.size - 1], tally.rounds[2, 1] = 7001, 7002, 7003, 7004, 7005
    said = [line for line in served.get("/metrics").splitlines() if line.startswith("inkling:") and ("_guesses_total{" in line or "rounds" in line)]
    who = {"engine": "0", "model_name": NAME}
    assert sorted(((line.split("{")[0], dict(re.findall(r'(\w+)="([^"]*)"', line)), float(line.split()[-1])) for line in said), key=lambda one: one[2]) == [
        ("inkling:drafter_guesses_total", who | {"text": "tool", "place": "1", "sure": "0.999", "copy": "the same", "stood": "yes"}, 7001),
        ("inkling:drafter_guesses_total", who | {"text": "thinking", "place": "7", "sure": "0.0", "copy": "nothing", "stood": "no"}, 7002),
        ("inkling:copied_guesses_total", who | {"text": "text", "match": "32", "drafter": "another", "stood": "no"}, 7003),
        ("inkling:unseen_guesses_total", who, 7004),
        ("inkling:rounds_total", who | {"rows": "3", "words": "1"}, 7005)]
    served.desk.counted[:] = 0


def test_an_engine_that_dies_ends_the_answer_and_the_server(tmp_path: Path, tokens: Tokens) -> None:  # noqa: F811
    long = tokens.raw(M + X + "word " * 200).tolist()

    class Dies(Playback):
        def _step(self, turn: Turn, answer: Any, written: list[int], known: int) -> Any:
            if len(written) > 100:
                raise InjectedExit
            return super()._step(turn, answer, written, known)

    served = start(Dies(lambda _: long, pause=0.01), tmp_path, tokens)
    client = anthropic.Anthropic(base_url=served.url, auth_token="local", max_retries=0)
    asked: list[Any] = [QUESTION]
    with pytest.raises(anthropic.APIStatusError, match="the engine has closed the line"), client.messages.stream(model=NAME, max_tokens=1000, messages=asked) as stream:
        for _ in stream:
            pass
    assert served.process.wait(20) == 1
    assert served.desk.injected_exit.wait(10)
