# SPDX-License-Identifier: Apache-2.0
"""The door /v1/chat/completions: what a request in OpenAI's form asks, and an answer in that form."""
from __future__ import annotations

import secrets
import time
from collections.abc import Iterator, Sequence
from typing import Literal

import msgspec

from models.inkling2.server.answering import Ended, Usage, Why
from models.inkling2.server.asked import Asked, Refusal, effort, only, sampling
from models.inkling2.server.chat import EFFORT, Builder, Call, Speech, Talk, Thought, Tool, declaration, result, system, user
from models.inkling2.server.messages import NOTHING, Anything, Switches
from models.inkling2.server.reader import Adds, CallOpens, Closes, Event, SpeechOpens, ThoughtOpens, is_object


class _Text(msgspec.Struct, tag_field="type", tag="text", forbid_unknown_fields=True):
    text: str


class _Image(msgspec.Struct, tag_field="type", tag="image_url", forbid_unknown_fields=True):
    image_url: Anything


class _File(msgspec.Struct, tag_field="type", tag="file", forbid_unknown_fields=True):
    file: Anything


class _Sound(msgspec.Struct, tag_field="type", tag="input_audio", forbid_unknown_fields=True):
    input_audio: Anything


class _Function(msgspec.Struct, forbid_unknown_fields=True):
    name: str
    arguments: str


class _Call(msgspec.Struct, forbid_unknown_fields=True):
    id: str
    function: _Function
    type: Literal["function"] = "function"
    index: int | None = None


class _Message(msgspec.Struct, tag_field="role", forbid_unknown_fields=True, kw_only=True):
    name: str | None = None


class _System(_Message, tag="system"):
    content: str | list[_Text]


class _Developer(_Message, tag="developer"):
    content: str | list[_Text]


class _User(_Message, tag="user"):
    content: str | list[_Text | _Image | _File | _Sound]


class _Assistant(_Message, tag="assistant"):
    """With the empty fields the `openai` package sends back with an answer."""

    content: str | list[_Text] | None = None
    reasoning: str | None = None
    reasoning_content: str | None = None
    tool_calls: list[_Call] | None = None
    refusal: None = None
    function_call: None = None
    audio: None = None
    annotations: Anything = NOTHING


class _Result(_Message, tag="tool"):
    tool_call_id: str
    content: str | list[_Text] | None = None


class _Described(msgspec.Struct, forbid_unknown_fields=True):
    name: str
    description: str | None = None
    parameters: msgspec.Raw = msgspec.Raw(b"{}")
    strict: bool | None = None


class _Tool(msgspec.Struct, forbid_unknown_fields=True):
    function: _Described
    type: Literal["function"] = "function"


class _Name(msgspec.Struct, forbid_unknown_fields=True):
    name: str


class _One(msgspec.Struct, forbid_unknown_fields=True):
    function: _Name
    type: Literal["function"] = "function"


class _Format(msgspec.Struct, forbid_unknown_fields=True):
    type: Literal["text"]


class Streaming(msgspec.Struct, forbid_unknown_fields=True):
    include_usage: bool | None = None


class Request(msgspec.Struct, forbid_unknown_fields=True):
    model: str
    messages: list[_System | _Developer | _User | _Assistant | _Result]
    max_tokens: int | None = None
    max_completion_tokens: int | None = None
    tools: list[_Tool] | None = None
    tool_choice: Literal["auto", "none", "required"] | _One | None = None
    parallel_tool_calls: bool | None = None
    reasoning_effort: str | float | bool | None = None
    include_reasoning: bool | None = None
    chat_template_kwargs: Switches | None = None
    stream: bool | None = None
    stream_options: Streaming | None = None
    temperature: float | None = None
    top_p: float | None = None
    top_k: int | None = None
    min_p: float | None = None
    seed: int | None = None
    stop: str | list[str] | None = None
    # Served only as far as they ask for nothing.
    n: int | None = None
    presence_penalty: float | None = None
    frequency_penalty: float | None = None
    repetition_penalty: float | None = None
    logprobs: bool | None = None
    top_logprobs: int | None = None
    logit_bias: dict[str, float] | None = None
    response_format: _Format | None = None
    # Notes that change no answer.
    user: str | None = None
    metadata: Anything = NOTHING
    store: bool | None = None
    service_tier: str | None = None


_request = msgspec.json.Decoder(Request)


def read(body: bytes) -> Asked:
    try:
        r = _request.decode(body)
    except msgspec.DecodeError as why:
        raise Refusal(str(why)) from why
    only("n", r.n, 1)
    only("presence_penalty", r.presence_penalty, 0)
    only("frequency_penalty", r.frequency_penalty, 0)
    only("repetition_penalty", r.repetition_penalty, 1)
    only("logprobs", r.logprobs, False)
    only("top_logprobs", r.top_logprobs, 0)
    only("logit_bias", r.logit_bias, {})
    talk = talk_of(r)
    stops = [r.stop] if isinstance(r.stop, str) else r.stop or []
    longest = r.max_tokens if r.max_completion_tokens is None else r.max_completion_tokens
    return Asked(r.model, talk, sampling(r.temperature, r.top_p, r.top_k, r.min_p, r.seed), longest, tuple(s for s in stops if s), bool(r.stream),
                 talk.effort != EFFORT["none"] and r.include_reasoning is not False, r.parallel_tool_calls is False, _forced(r), tuple(_idle(r)),
                 bool(r.stream_options and r.stream_options.include_usage))


def talk_of(r: Request) -> Talk:
    switches = r.chat_template_kwargs or Switches()
    level = effort(switches.reasoning_effort if r.reasoning_effort is None else r.reasoning_effort, "reasoning_effort")
    chat = Builder()
    if r.tools:
        chat.say(declaration(tuple(Tool(t.function.name, t.function.description or "", bytes(t.function.parameters)) for t in r.tools)))
    for at, message in enumerate(r.messages):
        try:
            _add(chat, message)
        except Refusal as why:
            raise Refusal(f"messages.{at}: {why}") from why
    return chat.talk(EFFORT["none"] if switches.off else level)


def _texts(content: str | Sequence[_Text | _Image | _File | _Sound] | None) -> list[str]:
    match content:
        case None:
            return []
        case str():
            return [content]
    texts = []
    for part in content:
        if not isinstance(part, _Text):
            raise Refusal("this server reads text only, no images, files or sound")
        texts.append(part.text)
    return texts


def _add(chat: Builder, message: _System | _Developer | _User | _Assistant | _Result) -> None:
    match message:
        case _System() | _Developer():
            for text in _texts(message.content):
                chat.say(system(text))
        case _User():
            for text in _texts(message.content) or [""]:
                chat.say(user(text))
        case _Assistant():
            chat.turn(list(_parts(message)))
        case _Result():
            name = message.name or chat.name_of(message.tool_call_id) or ""
            chat.result(message.tool_call_id, [result(name, text, failed=False) for text in _texts(message.content) or [""]])


def _parts(message: _Assistant) -> Iterator[Thought | Speech | Call]:
    if thought := message.reasoning or message.reasoning_content:
        yield Thought(thought)
    calls = message.tool_calls or []
    for text in _texts(message.content):
        if text or not calls and not thought:
            yield Speech(text)
    for call in calls:
        yield Call(call.id, call.function.name, _object(call.function))


def _object(function: _Function) -> bytes:
    """The arguments as they came; they must be a JSON object."""
    try:
        whole = isinstance(msgspec.json.decode(function.arguments), dict)
    except msgspec.DecodeError as why:
        raise Refusal(f"the arguments of the call of {function.name} are no JSON: {why}") from why
    if not whole:
        raise Refusal(f"the arguments of the call of {function.name} are no JSON object")
    return function.arguments.encode()


def _forced(r: Request) -> str | None:
    names = [t.function.name for t in r.tools or []]
    match r.tool_choice:
        case _One(function=_Name(name=name)) if name in names:
            return name
        case _One(function=_Name(name=name)):
            raise Refusal(f"tool_choice: no tool is called {name}")
        case "required" if len(names) == 1:
            return names[0]
        case "required":
            raise Refusal("tool_choice: this server cannot make the model call a tool of its own choice; name one, or leave it to the model")
        case _:
            return None


def _idle(r: Request) -> Iterator[str]:
    """What was sent and changes nothing. FIELDS.md says why."""
    if any(t.function.strict for t in r.tools or []):
        yield "tools.strict"
    if r.store:
        yield "store"
    if r.service_tier is not None:
        yield "service_tier"


# ---- the answer


def usage(u: Usage) -> dict[str, object]:
    return {"prompt_tokens": u.prompt, "completion_tokens": u.written, "total_tokens": u.prompt + u.written,
            "prompt_tokens_details": {"cached_tokens": u.remembered}, "completion_tokens_details": {"reasoning_tokens": u.thought}}


def _reason(why: Why, called: bool) -> str:
    match why:
        case Why.LENGTH:
            return "length"
        case Why.STOP:
            return "stop"
        case Why.TURN | Why.LEFT:
            return "tool_calls" if called else "stop"


def reply(model: str, parts: Sequence[Thought | Speech | Call], ended: Ended) -> bytes:
    """The answer in one piece. A call that was cut off is left out; one whose arguments are no JSON object is told as text."""
    thoughts, speech, calls = list[str](), list[str](), list[dict[str, object]]()
    for part in parts:
        match part:
            case Thought(text):
                thoughts.append(text)
            case Speech(text):
                speech.append(text)
            case Call(id, name, args) if is_object(args):
                calls.append({"id": id, "type": "function", "function": {"name": name, "arguments": args.decode()}})
            case Call(_, name, args) if ended.why is not Why.LENGTH:
                speech.append(f"{name} {args.decode()}")
            case _:
                pass
    message = {"role": "assistant", "content": "".join(speech) if speech else None, "reasoning": "".join(thoughts) if thoughts else None, **({"tool_calls": calls} if calls else {})}
    choice = {"index": 0, "message": message, "logprobs": None, "finish_reason": _reason(ended.why, bool(calls)), "stop_reason": ended.stop}
    return msgspec.json.encode({**_head("chat.completion", model), "choices": [choice], "usage": usage(ended.usage)})


def _head(kind: str, model: str) -> dict[str, object]:
    return {"id": f"chatcmpl-{secrets.token_hex(12)}", "object": kind, "created": int(time.time()), "model": model}


class Stream:
    """An answer as the chunks of a stream."""

    ping = b": still at work\n\n"

    def __init__(self, model: str, include_usage: bool) -> None:
        self.include_usage = include_usage
        self._head = _head("chat.completion.chunk", model)
        self._calls = 0
        self._opened: Event = Closes()

    def begin(self) -> bytes:
        return self._chunk({"role": "assistant", "content": ""})

    def event(self, event: Event) -> bytes:
        match event:
            case ThoughtOpens() | SpeechOpens():
                self._opened = event
                return b""
            case CallOpens(id, name):
                self._opened = event
                self._calls += 1
                return self._chunk({"tool_calls": [{"index": self._calls - 1, "id": id, "type": "function", "function": {"name": name, "arguments": ""}}]})
            case Adds(text):
                match self._opened:
                    case ThoughtOpens():
                        return self._chunk({"reasoning": text})
                    case CallOpens():
                        return self._chunk({"tool_calls": [{"index": self._calls - 1, "function": {"arguments": text}}]})
                    case _:
                        return self._chunk({"content": text})
            case Closes():
                return b""

    def end(self, ended: Ended) -> bytes:
        last = self._chunk({}, _reason(ended.why, bool(self._calls)), ended.stop)
        counts = _data({**self._head, "choices": [], "usage": usage(ended.usage)}) if self.include_usage else b""
        return last + counts + b"data: [DONE]\n\n"

    def _chunk(self, delta: dict[str, object], reason: str | None = None, stop: str | None = None) -> bytes:
        return _data({**self._head, "choices": [{"index": 0, "delta": delta, "logprobs": None, "finish_reason": reason, **({"stop_reason": stop} if reason else {})}]})

    @staticmethod
    def failure(kind: str, message: str, code: str | None) -> bytes:
        return b"data: " + error(kind, message, code) + b"\n\ndata: [DONE]\n\n"


def _data(chunk: dict[str, object]) -> bytes:
    return b"data: " + msgspec.json.encode(chunk) + b"\n\n"


def error(kind: str, message: str, code: str | None = None) -> bytes:
    return msgspec.json.encode({"error": {"message": message, "type": kind, "param": None, "code": code}})
