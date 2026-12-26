# SPDX-License-Identifier: Apache-2.0
"""The doors by their addresses, over plain ASGI (uvicorn runs it)."""
from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping, Sequence
from typing import Protocol

import msgspec

from models.inkling2.server import chats, messages, texts
from models.inkling2.server.answering import Answer, Ended, Front
from models.inkling2.server.asked import Asked, Refusal, TooLong
from models.inkling2.server.caller import EngineLost
from models.inkling2.server.counts import Counts
from models.inkling2.server.prompt import Prompt, Writer
from models.inkling2.server.reader import Event
from models.inkling2.server.shown import gathered

Scope = Mapping[str, object]
Receive = Callable[[], Awaitable[Mapping[str, object]]]
Send = Callable[[Mapping[str, object]], Awaitable[None]]
JSON, EVENTS, PLAIN = b"application/json", b"text/event-stream; charset=utf-8", b"text/plain; version=0.0.4; charset=utf-8"
SILENCE = 15.0  # seconds after which a stream says that it still lives


class UnknownModel(Exception):
    pass


class ClientGone(Exception):
    """It left before it had said what it wanted."""


class _Leaves(Protocol):
    def leave(self) -> None: ...


class Exchange:
    """One request and its answer."""

    def __init__(self, receive: Receive, send: Send) -> None:
        self._receive, self._send = receive, send
        self.arrived = time.monotonic()
        self.gone = False
        self._spoken = self.arrived

    async def body(self) -> bytes:
        pieces, more = [], True
        while more:
            message = await self._receive()
            if message["type"] == "http.disconnect":
                raise ClientGone
            piece, more = message.get("body", b""), bool(message.get("more_body", False))
            if not isinstance(piece, bytes):
                raise TypeError(f"a body of {type(piece)}")
            pieces.append(piece)
        return b"".join(pieces)

    async def reply(self, status: int, kind: bytes, body: bytes, idle: Sequence[str] = ()) -> None:
        await self._begin(status, kind, idle, [(b"content-length", str(len(body)).encode())])
        await self._send({"type": "http.response.body", "body": body})

    async def stream(self, pieces: AsyncIterator[bytes], ping: bytes, answer: _Leaves, idle: Sequence[str]) -> None:
        """Sends the pieces as they come and a ping when nothing has come for a while; tells the answer when the client leaves."""
        await self._begin(200, EVENTS, idle, [(b"cache-control", b"no-cache")])
        beside = [asyncio.create_task(self._pings(ping)), asyncio.create_task(self.watch(answer))]
        try:
            async for piece in pieces:
                if piece and not self.gone:
                    await self._more(piece)
        finally:
            for task in beside:
                task.cancel()
        await self._send({"type": "http.response.body", "body": b""})

    async def watch(self, answer: _Leaves) -> None:
        while (await self._receive())["type"] != "http.disconnect":
            pass
        self.gone = True
        answer.leave()

    async def _begin(self, status: int, kind: bytes, idle: Sequence[str], more: list[tuple[bytes, bytes]]) -> None:
        told = [(b"x-without-effect", ", ".join(idle).encode())] if idle else []
        await self._send({"type": "http.response.start", "status": status, "headers": [(b"content-type", kind), *more, *told]})

    async def _more(self, piece: bytes) -> None:
        self._spoken = time.monotonic()
        await self._send({"type": "http.response.body", "body": piece, "more_body": True})

    async def _pings(self, ping: bytes) -> None:
        while True:
            silent = time.monotonic() - self._spoken
            if silent >= SILENCE:
                await self._more(ping)
            else:
                await asyncio.sleep(SILENCE - silent)


Failure = Refusal | UnknownModel | EngineLost


def _status(why: Failure) -> int:
    match why:
        case Refusal():
            return 400
        case UnknownModel():
            return 404
        case EngineLost():
            return 503


def _in_messages(why: Failure) -> tuple[str, str]:
    """An error's kind in Anthropic's words, and what is said."""
    match why:
        case Refusal():
            return "invalid_request_error", str(why)
        case UnknownModel():
            return "not_found_error", str(why)
        case EngineLost():
            return "api_error", str(why)


def _in_chats(why: Failure) -> tuple[str, str, str | None]:
    """The same in OpenAI's words, with its code."""
    match why:
        case TooLong():
            return "invalid_request_error", str(why), "context_length_exceeded"
        case Refusal():
            return "invalid_request_error", str(why), None
        case UnknownModel():
            return "invalid_request_error", str(why), "model_not_found"
        case EngineLost():
            return "server_error", str(why), None


async def _chat_pieces(stream: messages.Stream | chats.Stream, answer: Answer) -> AsyncIterator[bytes]:
    yield stream.begin()
    try:
        async for event in answer.events():
            yield stream.end(event) if isinstance(event, Ended) else stream.event(event)
    except (Refusal, EngineLost) as why:
        yield stream.failure(*_in_messages(why)) if isinstance(stream, messages.Stream) else stream.failure(*_in_chats(why))


async def _text_pieces(stream: texts.Stream, completion: texts.Completion) -> AsyncIterator[bytes]:
    try:
        async for piece in completion.pieces():
            yield stream.end(piece) if isinstance(piece, Ended) else stream.piece(piece)
    except (Refusal, EngineLost) as why:
        yield stream.failure(*_in_chats(why))


async def _all[T](pieces: AsyncIterator[T | Ended], answer: _Leaves, x: Exchange) -> tuple[list[T], Ended]:
    """Everything up to the end, for an answer in one piece."""
    watch, out = asyncio.create_task(x.watch(answer)), list[T]()
    try:
        async for piece in pieces:
            if isinstance(piece, Ended):
                return out, piece
            out.append(piece)
    finally:
        watch.cancel()
    raise RuntimeError("an answer without an end")


class Server:
    def __init__(self, front: Front, counts: Counts, names: Sequence[str]) -> None:
        """names: what the model may be called in a request; an answer says the name it was asked by."""
        self.front, self.counts, self.names, self.since = front, counts, names, int(time.time())
        self.doors: dict[tuple[str, str], Callable[[Exchange], Awaitable[None]]] = {
            ("POST", "/v1/messages"): self._messages,
            ("POST", "/v1/messages/count_tokens"): self._count,
            ("POST", "/v1/messages/tokenize"): self._message_tokens,
            ("POST", "/v1/chat/completions"): self._chats,
            ("POST", "/v1/completions"): self._texts,
            ("POST", "/tokenize"): self._tokens,
            ("GET", "/v1/models"): self._models,
            ("GET", "/health"): self._health,
            ("GET", "/metrics"): self._metrics,
        }

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            raise RuntimeError(f"no door for {scope['type']}")
        method, path = str(scope["method"]), str(scope["path"])
        x = Exchange(receive, send)
        door = self.doors.get(("GET" if method == "HEAD" else method, path))
        try:
            if door is None:
                served = ", ".join(sorted({p for _, p in self.doors}))
                await x.reply(405 if path in served.split(", ") else 404, JSON, messages.error("not_found_error", f"{method} {path}: this server answers at {served}"))
            else:
                await door(x)
        except (Refusal, UnknownModel, EngineLost) as why:
            body = messages.error(*_in_messages(why)) if path.startswith("/v1/messages") else chats.error(*_in_chats(why))
            await x.reply(_status(why), JSON, body)
        except ClientGone:
            pass
        except asyncio.CancelledError:  # only the server's own end does that, when the open answers have had their time; the client sees its line close
            print(f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} cut off by the end: an answer at {path}", flush=True)

    async def _prepared(self, x: Exchange, read: Callable[[bytes], Asked]) -> Answer:
        body = await x.body()
        asked, prompt = await self.front.work(lambda writer: _read(read, writer, body))
        self._known(asked.model)
        return Answer(self.front, asked, prompt, x.arrived)

    def _known(self, name: str) -> None:
        if name not in self.names:
            raise UnknownModel(f"model: {name} (this server has {', '.join(self.names)})")

    async def _messages(self, x: Exchange) -> None:
        answer = await self._prepared(x, messages.read)
        asked = answer.asked
        if asked.stream:
            await x.stream(_chat_pieces(messages.Stream(asked.model, len(answer.prompt.row)), answer), messages.Stream.ping, answer, asked.idle)
        else:
            told: tuple[list[Event], Ended] = await _all(answer.events(), answer, x)
            await x.reply(200, JSON, messages.reply(asked.model, gathered(told[0]), told[1]), asked.idle)

    async def _chats(self, x: Exchange) -> None:
        answer = await self._prepared(x, chats.read)
        asked = answer.asked
        if asked.stream:
            await x.stream(_chat_pieces(chats.Stream(asked.model, asked.include_usage), answer), chats.Stream.ping, answer, asked.idle)
        else:
            told: tuple[list[Event], Ended] = await _all(answer.events(), answer, x)
            await x.reply(200, JSON, chats.reply(asked.model, gathered(told[0]), told[1]), asked.idle)

    async def _texts(self, x: Exchange) -> None:
        body = await x.body()
        asked = await self.front.work(lambda writer: texts.read(writer.tokens, body))
        self._known(asked.model)
        completion = texts.Completion(self.front, asked)
        if asked.stream:
            await x.stream(_text_pieces(texts.Stream(asked), completion), texts.Stream.ping, completion, ())
        else:
            pieces, ended = await _all(completion.pieces(), completion, x)
            await x.reply(200, JSON, texts.reply(asked, pieces, ended))

    async def _count(self, x: Exchange) -> None:
        body = await x.body()
        _, prompt = await self.front.work(lambda writer: _read(messages.read, writer, body))
        n = len(prompt.row)
        await x.reply(200, JSON, msgspec.json.encode({"input_tokens": n, "context_management": {"original_input_tokens": n}}))

    async def _message_tokens(self, x: Exchange) -> None:
        body = await x.body()
        _, prompt = await self.front.work(lambda writer: _read(messages.read, writer, body))
        await x.reply(200, JSON, msgspec.json.encode({"ids": prompt.row.tolist(), "count": len(prompt.row), "max_model_len": self.front.engine.longest_chat}))

    async def _tokens(self, x: Exchange) -> None:
        body, longest = await x.body(), self.front.engine.longest_chat
        await x.reply(200, JSON, await self.front.work(lambda writer: texts.tokenized(writer, body, longest)))

    async def _models(self, x: Exchange) -> None:
        """Both an OpenAI and an Anthropic client find their fields."""
        stamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(self.since))
        models = [{"id": name, "object": "model", "type": "model", "display_name": name, "created": self.since, "created_at": stamp, "owned_by": "inkling2", "max_model_len": self.front.engine.longest_chat} for name in self.names]
        await x.reply(200, JSON, msgspec.json.encode({"object": "list", "data": models, "has_more": False, "first_id": self.names[0], "last_id": self.names[-1]}))

    async def _health(self, x: Exchange) -> None:
        if self.front.engine.lost.done():
            raise self.front.engine.lost.result()
        await x.reply(200, JSON, b"{}")

    async def _metrics(self, x: Exchange) -> None:
        await x.reply(200, PLAIN, self.counts.text(await self.front.engine.tally()))


def _read(read: Callable[[bytes], Asked], writer: Writer, body: bytes) -> tuple[Asked, Prompt]:
    asked = read(body)
    return asked, writer.prompt(asked.talk, asked.tool)
