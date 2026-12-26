# SPDX-License-Identifier: Apache-2.0
"""The door /v1/messages: what a request in Anthropic's form asks, and an answer in that form."""
from __future__ import annotations

import secrets
from collections.abc import Iterator, Sequence
from typing import Literal

import msgspec

from models.inkling2.server.answering import Ended, Usage, Why
from models.inkling2.server.asked import Asked, Refusal, effort, sampling
from models.inkling2.server.chat import EFFORT, Builder, Call, Message, Parting, Speech, Talk, Thought, Tool, declaration, result, system, user
from models.inkling2.server.reader import Adds, CallOpens, Closes, Event, SpeechOpens, ThoughtOpens, is_object

BILLING = "x-anthropic-billing-header"  # A per-request billing header would invalidate shared prefixes.
Anything = msgspec.Raw
NOTHING = msgspec.Raw()


class _Block(msgspec.Struct, tag_field="type", forbid_unknown_fields=True, kw_only=True):
    cache_control: dict[str, str] | None = None


class _Text(_Block, tag="text"):
    text: str
    citations: Anything = NOTHING


class _Thinking(_Block, tag="thinking"):
    thinking: str
    signature: str | None = None


class _Redacted(_Block, tag="redacted_thinking"):
    data: str


class _Use(_Block, tag="tool_use"):
    id: str
    name: str
    input: msgspec.Raw
    caller: Anything = NOTHING


class _Reference(_Block, tag="tool_reference"):
    tool_name: str


class _Image(_Block, tag="image"):
    source: Anything


class _Document(_Block, tag="document"):
    source: Anything
    title: str | None = None
    context: str | None = None
    citations: Anything = NOTHING


class _Result(_Block, tag="tool_result"):
    tool_use_id: str
    content: str | list[_Text | _Reference | _Image | _Document] | None = None
    is_error: bool | None = None


class _User(msgspec.Struct, tag_field="role", tag="user", forbid_unknown_fields=True):
    content: str | list[_Text | _Result | _Image | _Document]


class _Assistant(msgspec.Struct, tag_field="role", tag="assistant", forbid_unknown_fields=True):
    content: str | list[_Text | _Thinking | _Redacted | _Use]


class _System(msgspec.Struct, tag_field="role", tag="system", forbid_unknown_fields=True):
    content: str | list[_Text]


class _Tool(msgspec.Struct, forbid_unknown_fields=True):
    name: str
    input_schema: msgspec.Raw
    description: str | None = None
    type: Literal["custom"] | None = None
    defer_loading: bool | None = None
    strict: bool | None = None
    eager_input_streaming: bool | None = None
    cache_control: dict[str, str] | None = None


class _Auto(msgspec.Struct, tag_field="type", tag="auto", forbid_unknown_fields=True):
    disable_parallel_tool_use: bool | None = None


class _Any(msgspec.Struct, tag_field="type", tag="any", forbid_unknown_fields=True):
    disable_parallel_tool_use: bool | None = None


class _One(msgspec.Struct, tag_field="type", tag="tool", forbid_unknown_fields=True):
    name: str
    disable_parallel_tool_use: bool | None = None


class _No(msgspec.Struct, tag_field="type", tag="none", forbid_unknown_fields=True):
    pass


class _Enabled(msgspec.Struct, tag_field="type", tag="enabled", forbid_unknown_fields=True):
    budget_tokens: int | None = None
    display: str | None = None


class _Adaptive(msgspec.Struct, tag_field="type", tag="adaptive", forbid_unknown_fields=True):
    display: str | None = None


class _Disabled(msgspec.Struct, tag_field="type", tag="disabled", forbid_unknown_fields=True):
    pass


class _Output(msgspec.Struct, forbid_unknown_fields=True):
    effort: str | None = None


class _Edit(msgspec.Struct, forbid_unknown_fields=True):
    type: Literal["clear_thinking_20251015"]
    keep: Literal["all"]


class _Context(msgspec.Struct, forbid_unknown_fields=True):
    edits: list[_Edit] = []


class Switches(msgspec.Struct, forbid_unknown_fields=True):
    """Client options supplied in `chat_template_kwargs`."""

    thinking: bool | None = None
    enable_thinking: bool | None = None
    reasoning_effort: str | float | bool | None = None

    @property
    def off(self) -> bool:
        return self.thinking is False or self.enable_thinking is False


class Request(msgspec.Struct, forbid_unknown_fields=True):
    model: str
    messages: list[_User | _Assistant | _System]
    max_tokens: int | None = None
    system: str | list[_Text] | None = None
    tools: list[_Tool] = []
    tool_choice: _Auto | _Any | _One | _No | None = None
    stream: bool | None = None
    temperature: float | None = None
    top_p: float | None = None
    top_k: int | None = None
    stop_sequences: list[str] | None = None
    thinking: _Enabled | _Adaptive | _Disabled | None = None
    output_config: _Output | None = None
    context_management: _Context | None = None
    chat_template_kwargs: Switches | None = None
    metadata: Anything = NOTHING
    service_tier: str | None = None


_request = msgspec.json.Decoder(Request)


def read(body: bytes) -> Asked:
    try:
        r = _request.decode(body)
    except msgspec.DecodeError as why:
        raise Refusal(str(why)) from why
    switches = r.chat_template_kwargs or Switches()
    off = isinstance(r.thinking, _Disabled) or switches.off
    wanted = effort(r.output_config.effort if r.output_config and r.output_config.effort else switches.reasoning_effort, "output_config.effort")
    one = isinstance(r.tool_choice, _Auto | _Any | _One) and bool(r.tool_choice.disable_parallel_tool_use)
    return Asked(r.model, _talk(r, EFFORT["none"] if off else wanted), sampling(r.temperature, r.top_p, r.top_k, None, None), r.max_tokens,
                 tuple(s for s in r.stop_sequences or () if s), bool(r.stream), not off, one, _forced(r), tuple(_idle(r)))


def _talk(r: Request, effort: float) -> Talk:
    chat = Builder()
    tools = [Tool(t.name, t.description or "", bytes(t.input_schema)) for t in r.tools]
    later = {t.name: tool for t, tool in zip(r.tools, tools, strict=True) if t.defer_loading}
    if front := tuple(t for t in tools if t.name not in later):
        chat.say(declaration(front), *_parting(*(t for t in r.tools if t.name not in later)))
    for block in _blocks(r.system):
        if not block.text.startswith(BILLING):
            chat.say(system(block.text), *_parting(block))
    for at, message in enumerate(r.messages):
        try:
            _add(chat, message, later)
        except Refusal as why:
            raise Refusal(f"messages.{at}: {why}") from why
    return chat.talk(effort)


def _blocks[T](content: str | list[T] | None) -> Sequence[_Text | T]:
    """A text by itself is a block of text."""
    return [_Text(content)] if isinstance(content, str) else content or []


def _parting(*blocks: _Block | _Tool) -> list[Parting]:
    """Where the client marks a block, a later prompt may part from this one behind it."""
    return [Parting()] if any(b.cache_control is not None for b in blocks) else []


def _add(chat: Builder, message: _User | _Assistant | _System, later: dict[str, Tool]) -> None:
    match message:
        case _System():
            for words in _blocks(message.content):
                chat.say(system(words.text), *_parting(words))
        case _Assistant():
            blocks = _blocks(message.content)
            chat.turn([part for block in blocks if (part := _part(block)) is not None], *_parting(*blocks))
        case _User():
            for block in _blocks(message.content) or [_Text("")]:
                match block:
                    case _Text(text=text):
                        chat.say(user(text), *_parting(block))
                    case _Result():
                        chat.result(block.tool_use_id, [*_result(chat, block, later), *_parting(block)])
                    case _:
                        raise _unread(block)


def _part(block: _Text | _Thinking | _Redacted | _Use) -> Thought | Speech | Call | None:
    match block:
        case _Text(text=text):
            return Speech(text)
        case _Thinking(thinking=text):
            return Thought(text)
        case _Redacted():
            return None
        case _Use(id=id, name=name, input=args):
            return Call(id, name, bytes(args))


def _unread(block: _Image | _Document) -> Refusal:
    return Refusal(f"this server reads text only, no {'image' if isinstance(block, _Image) else 'document'}")


def _result(chat: Builder, block: _Result, later: dict[str, Tool]) -> list[Message]:
    """The texts of a result, each a message, then the declaration of tools it names that were held back until now."""
    name = chat.name_of(block.tool_use_id)
    if name is None:
        raise Refusal(f"the tool_result {block.tool_use_id} answers no earlier tool_use")
    texts, named = [], list[str]()
    for some in _blocks(block.content):
        match some:
            case _Text(text=text):
                texts.append(text)
            case _Reference(tool_name=tool):
                named.append(tool)
            case _:
                raise _unread(some)
    messages = [result(name, text, bool(block.is_error)) for text in texts or [""]]
    declared = tuple(later[tool] for tool in dict.fromkeys(named) if tool in later)
    return [*messages, declaration(declared)] if declared else messages


def _forced(r: Request) -> str | None:
    match r.tool_choice:
        case _One(name=name) if name in {t.name for t in r.tools}:
            return name
        case _One(name=name):
            raise Refusal(f"tool_choice: no tool is called {name}")
        case _Any() if len(r.tools) == 1:
            return r.tools[0].name
        case _Any():
            raise Refusal("tool_choice: this server cannot make the model call a tool of its own choice; name one, or leave it to the model")
        case _:
            return None


def _idle(r: Request) -> Iterator[str]:
    """What was sent and changes nothing. FIELDS.md says why."""
    if isinstance(r.thinking, _Enabled) and r.thinking.budget_tokens is not None:
        yield "thinking.budget_tokens"
    if isinstance(r.thinking, _Enabled | _Adaptive) and r.thinking.display is not None:
        yield "thinking.display"
    if any(t.strict for t in r.tools):
        yield "tools.strict"
    if r.service_tier is not None:
        yield "service_tier"
    if any(isinstance(b, _Redacted) for m in r.messages if isinstance(m, _Assistant) and not isinstance(m.content, str) for b in m.content):
        yield "redacted_thinking"


# ---- the answer


def _usage(u: Usage) -> dict[str, int]:
    return {"input_tokens": u.prompt - u.remembered, "cache_creation_input_tokens": 0, "cache_read_input_tokens": u.remembered, "output_tokens": u.written}


def _reason(why: Why, called: bool) -> str:
    match why:
        case Why.LENGTH:
            return "max_tokens"
        case Why.STOP:
            return "stop_sequence"
        case Why.TURN | Why.LEFT:
            return "tool_use" if called else "end_turn"


def _message(model: str, content: list[dict[str, object]], reason: str | None, stop: str | None, usage: Usage) -> dict[str, object]:
    return {"id": f"msg_{secrets.token_hex(12)}", "type": "message", "role": "assistant", "model": model, "content": content, "stop_reason": reason, "stop_sequence": stop, "usage": _usage(usage)}


def reply(model: str, parts: Sequence[Thought | Speech | Call], ended: Ended) -> bytes:
    """The answer in one piece. A call that was cut off is left out; one whose arguments are no JSON object is told as text."""
    content: list[dict[str, object]] = []
    called = False
    for part in parts:
        match part:
            case Thought(text):
                content.append({"type": "thinking", "thinking": text, "signature": _signature()})
            case Speech(text):
                content.append({"type": "text", "text": text})
            case Call(id, name, args) if is_object(args):
                called = True
                content.append({"type": "tool_use", "id": id, "name": name, "input": msgspec.Raw(args)})
            case Call(_, name, args) if ended.why is not Why.LENGTH:
                content.append({"type": "text", "text": f"{name} {args.decode()}"})
            case _:
                pass
    return msgspec.json.encode(_message(model, content, _reason(ended.why, called), ended.stop, ended.usage))


def _signature() -> str:
    """Clients give a thought back only with one. It says nothing: the server knows its answers by their tokens."""
    return secrets.token_hex(16)


def _event(kind: str, **fields: object) -> bytes:
    return b"event: " + kind.encode() + b"\ndata: " + msgspec.json.encode({"type": kind, **fields}) + b"\n\n"


class Stream:
    """An answer as the events of a stream."""

    ping = _event("ping")

    def __init__(self, model: str, prompt: int) -> None:
        self.model, self.prompt = model, prompt
        self._index, self._called = -1, False
        self._opened: Event = Closes()

    def begin(self) -> bytes:
        return _event("message_start", message=_message(self.model, [], None, None, Usage(self.prompt, 0, 0, 0)))

    def event(self, event: Event) -> bytes:
        match event:
            case ThoughtOpens():
                return self._open(event, {"type": "thinking", "thinking": "", "signature": ""})
            case SpeechOpens():
                return self._open(event, {"type": "text", "text": ""})
            case CallOpens(id, name):
                self._called = True
                return self._open(event, {"type": "tool_use", "id": id, "name": name, "input": {}})
            case Adds(text):
                match self._opened:
                    case ThoughtOpens():
                        return self._delta({"type": "thinking_delta", "thinking": text})
                    case CallOpens():
                        return self._delta({"type": "input_json_delta", "partial_json": text})
                    case _:
                        return self._delta({"type": "text_delta", "text": text})
            case Closes():
                signed = self._delta({"type": "signature_delta", "signature": _signature()}) if isinstance(self._opened, ThoughtOpens) else b""
                return signed + _event("content_block_stop", index=self._index)

    def end(self, ended: Ended) -> bytes:
        reason = {"stop_reason": _reason(ended.why, self._called), "stop_sequence": ended.stop}
        return _event("message_delta", delta=reason, usage=_usage(ended.usage)) + _event("message_stop")

    def _open(self, event: Event, block: dict[str, object]) -> bytes:
        self._index, self._opened = self._index + 1, event
        return _event("content_block_start", index=self._index, content_block=block)

    def _delta(self, delta: dict[str, object]) -> bytes:
        return _event("content_block_delta", index=self._index, delta=delta)

    @staticmethod
    def failure(kind: str, message: str) -> bytes:
        return b"event: error\ndata: " + error(kind, message) + b"\n\n"


def error(kind: str, message: str) -> bytes:
    return msgspec.json.encode({"type": "error", "error": {"type": kind, "message": message}})
