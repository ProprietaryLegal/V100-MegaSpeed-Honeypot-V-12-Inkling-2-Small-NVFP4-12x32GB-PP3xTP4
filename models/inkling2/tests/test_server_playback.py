# SPDX-License-Identifier: Apache-2.0
"""The line between the web server and the engine, and the desk these tests put in the engine's place.

`Playback` answers with tokens written beforehand. It is for the plumbing only and proves nothing about the model or the engine.
"""
from __future__ import annotations

import asyncio
import socket
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray

from models.inkling2.places import HF
from models.inkling2.server.caller import Caller, EngineLost, Heard
from models.inkling2.server.tokens import Tokens
from models.inkling2.server.wire import Refused, Said, frame, listen, serve, submission
from models.inkling2.talk import COUNTS, End, Sampling, Tally, Turn, Words

Answer = Callable[[Turn], Sequence[int]]
PLAIN = Sampling(temperature=0.0, top_p=1.0, top_k=0, min_p=0.0, seed=0)


@pytest.fixture(scope="session")
def tokens() -> Tokens:
    if not (HF / "tokenizer.json").exists():
        pytest.skip(f"could not check: no tokenizer in {HF}")
    return Tokens(HF)


def common(a: NDArray[np.int32], b: NDArray[np.int32]) -> int:
    n = min(len(a), len(b))
    differ = np.flatnonzero(a[:n] != b[:n])
    return int(differ[0]) if len(differ) else n


class InjectedExit(SystemExit):
    """Terminate just the test engine, leaving its clients to detect the lost connection."""


class Playback:
    """Speaks as `talk.Desk` says: a turn at a time for each seat, three tokens a message, and it remembers the chats it has had."""

    def __init__(self, answer: Answer, longest_chat: int = 262_144, seats: int = 2, pause: float = 0.0) -> None:
        self.answer, self.longest_chat, self.seats, self.pause = answer, longest_chat, seats, pause
        self.injected_exit = threading.Event()
        self.turns: list[Turn] = []  # all it was ever given
        self.cancelled: list[str] = []
        self.remembered: list[int] = []
        self._chats: list[NDArray[np.int32]] = []
        self._under_way: dict[str, tuple[Turn, Sequence[int], list[int], int]] = {}
        self._stopped: set[str] = set()
        self.counted = np.zeros(COUNTS, np.int64)

    def submit(self, turn: Turn) -> None:
        if len(turn.prompt) + 1 > self.longest_chat:
            raise ValueError(f"a prompt of {len(turn.prompt)} tokens does not fit into {self.longest_chat}")
        if turn.name in self._under_way:
            raise RuntimeError(f"two turns with the name {turn.name}")
        self.turns.append(turn)
        known = min(max((common(chat, turn.prompt) for chat in self._chats), default=0), len(turn.prompt) - 1)
        self.remembered.append(known)
        self._under_way[turn.name] = (turn, self.answer(turn), [], known)

    def cancel(self, name: str) -> None:
        self.cancelled.append(name)
        self._stopped.add(name)

    def words(self, longest_wait: float) -> list[Words]:
        if not self._under_way:
            time.sleep(longest_wait)
            return []
        time.sleep(self.pause)
        return [self._step(*self._under_way[name]) for name in list(self._under_way)[: self.seats]]

    def tally(self) -> Tally:
        return Tally.of(self.counted)

    def _step(self, turn: Turn, answer: Sequence[int], written: list[int], known: int) -> Words:
        if turn.name in self._stopped:
            self._stopped.remove(turn.name)
            return self._finish(turn, written, known, (), End.CANCELLED)
        some = tuple(answer[len(written) : min(len(written) + 3, turn.longest)])
        written.extend(some)
        if any(t in turn.stop for t in some):
            return self._finish(turn, written, known, some, End.STOP)
        if len(written) == turn.longest:
            return self._finish(turn, written, known, some, End.LENGTH)
        if not some:
            raise RuntimeError("the answer to play back has no stop token")
        return Words(turn.name, some, None, known)

    def _finish(self, turn: Turn, written: list[int], known: int, some: tuple[int, ...], end: End) -> Words:
        self._chats.append(np.concatenate([turn.prompt, np.array(written, dtype=np.int32)]))
        del self._under_way[turn.name]
        return Words(turn.name, some, end, known)


def row(numbers: Sequence[int]) -> NDArray[np.int32]:
    out = np.array(numbers, dtype=np.int32)
    out.flags.writeable = False
    return out


def turn(name: str, prompt: Sequence[int], longest: int = 100, marks: tuple[int, ...] = ()) -> Turn:
    return Turn(name, row(prompt), PLAIN, frozenset({7}), longest, marks)


async def all_of(heard: asyncio.Queue[Heard]) -> list[Heard]:
    out = [await asyncio.wait_for(heard.get(), 10)]
    while isinstance(out[-1], Said) and out[-1].end is None:
        out.append(await asyncio.wait_for(heard.get(), 10))
    return out


def tokens_of(heard: list[Heard]) -> list[int]:
    return [t for h in heard if isinstance(h, Said) for t in h.tokens]


def echo(asked: Turn) -> list[int]:
    return [*(int(t) for t in asked.prompt[::-1] if t != 7), 7]


@pytest.fixture
def line(tmp_path: Path) -> Iterator[tuple[Playback, Path]]:
    desk = Playback(echo, longest_chat=300_000)
    path = tmp_path / "desk"
    begin(desk, path)
    yield desk, path


def begin(desk: Playback, path: Path) -> None:
    """An engine in a thread, for one web server after the other; when this returns, it can be called."""
    door = listen(path)

    def engine() -> None:
        with door:
            while True:
                try:
                    serve(desk, door.accept()[0])
                except InjectedExit:
                    desk.injected_exit.set()
                    return

    threading.Thread(target=engine, daemon=True).start()


def test_words_arrive_whole_and_in_order(line: tuple[Playback, Path]) -> None:
    desk, path = line
    long = [int(t) for t in np.random.default_rng(1).integers(8, 200_000, 200_000)]  # 800 KB, many times what a socket holds

    async def go() -> None:
        engine = await Caller.reach(path)
        assert (engine.longest_chat, engine.seats) == (300_000, 2)
        first, second, third = engine.submit(turn("a", [1, 2, 3, 4], marks=(1, 3))), engine.submit(turn("b", long, 50)), engine.submit(turn("c", [5]))
        a, b, c = await all_of(first), await all_of(second), await all_of(third)
        assert tokens_of(a) == [4, 3, 2, 1, 7] and tokens_of(c) == [5, 7]
        assert tokens_of(b) == long[::-1][:50]
        assert [h.end for h in (a[-1], b[-1], c[-1]) if isinstance(h, Said)] == [End.STOP, End.LENGTH, End.STOP]
        assert engine.open == 0
        again = await all_of(engine.submit(turn("a", [1, 2, 3, 4, 4, 3, 9])))
        assert isinstance(again[0], Said) and again[0].remembered == 6
        engine.close()

    asyncio.run(go())
    assert desk.turns[1].prompt.tolist() == long and desk.turns[0].sampling == PLAIN and desk.turns[0].stop == {7}
    assert (desk.turns[0].marks, desk.turns[1].marks) == ((1, 3), ())


def test_a_prompt_that_cannot_fit_is_refused_and_the_line_goes_on(line: tuple[Playback, Path]) -> None:
    async def go() -> None:
        engine = await Caller.reach(line[1])
        refused = await all_of(engine.submit(turn("big", [8] * 300_000)))
        assert isinstance(refused[0], Refused) and "300000" in refused[0].why
        assert tokens_of(await all_of(engine.submit(turn("small", [8])))) == [8, 7]
        engine.close()

    asyncio.run(go())


def test_cancel_and_a_server_that_leaves(line: tuple[Playback, Path]) -> None:
    desk, path = line
    desk.pause = 0.01

    async def leaves() -> None:
        engine = await Caller.reach(path)
        cancelled, left = engine.submit(turn("cancelled", range(8, 3000), 5000)), engine.submit(turn("left", range(8, 3000), 5000))
        await cancelled.get()
        engine.cancel("cancelled")
        last = (await all_of(cancelled))[-1]
        assert isinstance(last, Said) and last.end is End.CANCELLED
        await left.get()
        engine.close()

    async def comes() -> None:
        engine = await Caller.reach(path)
        assert tokens_of(await all_of(engine.submit(turn("left", [8])))) == [8, 7]
        engine.close()

    asyncio.run(leaves())
    asyncio.run(comes())
    assert desk.cancelled == ["cancelled", "left"]


def test_a_server_that_leaves_while_ends_are_on_their_way() -> None:
    """The line breaks between two words of the engine: the ends that were fetched with them do not come a second time, so nobody may wait for them."""
    engine, web = socket.socketpair()

    class Desk:
        longest_chat, seats = 100, 2
        cancelled: list[str] = []

        def submit(self, turn: Turn) -> None:
            pass

        def cancel(self, name: str) -> None:
            self.cancelled.append(name)

        def words(self, longest_wait: float) -> list[Words]:
            if web.fileno() < 0:
                time.sleep(longest_wait)
                return []
            web.close()
            return [Words("a", (1,), End.LENGTH, 0), Words("b", (2,), End.STOP, 0)]

    for name in "ab":
        prompt = np.array([1], np.int32)
        prompt.flags.writeable = False
        web.sendall(frame(submission(Turn(name, prompt, PLAIN, frozenset(), 5))))
    serving = threading.Thread(target=serve, args=(Desk(), engine), daemon=True)
    serving.start()
    serving.join(10)
    assert not serving.is_alive() and not Desk.cancelled


def test_an_engine_that_dies_is_told_to_every_turn(tmp_path: Path) -> None:
    def falls(_: Turn) -> list[int]:
        raise InjectedExit

    path = tmp_path / "desk"
    desk = Playback(falls)
    begin(desk, path)

    async def go() -> None:
        engine = await Caller.reach(path)
        assert isinstance((await all_of(engine.submit(turn("a", [8]))))[0], EngineLost)
        assert isinstance(await engine.lost, EngineLost)
        with pytest.raises(EngineLost):
            engine.submit(turn("b", [8]))

    asyncio.run(go())
    assert desk.injected_exit.wait(10)


def test_a_dead_engines_file_is_replaced_and_a_living_ones_is_not(tmp_path: Path, line: tuple[Playback, Path]) -> None:
    with pytest.raises(RuntimeError, match="another engine"):
        listen(line[1])
    left_behind = tmp_path / "old"
    with socket.socket(socket.AF_UNIX) as old:
        old.bind(str(left_behind))
    begin(Playback(echo), left_behind)

    async def go() -> None:
        engine = await Caller.reach(left_behind)
        assert tokens_of(await all_of(engine.submit(turn("a", [8])))) == [8, 7]
        engine.close()

    asyncio.run(go())
