# SPDX-License-Identifier: Apache-2.0
"""The product as a process, from its start to its end, asked over HTTP; the stages are played by threads (house/play.py). No card.

    $PY -m pytest models/inkling2/tests/test_house.py        its libraries: models/inkling2/build.py --tests inkling2_run inkling2_run_threads
"""
from __future__ import annotations

import http.client
import re
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.error
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

import pytest

from models.inkling2.house.client import Client, Told, at_once, marked_opening, scenes
from models.inkling2.run.play.scenes import truth

PROMPT = [3, 1, 4, 1, 5]
CUT = 4  # server/__main__.py
UP = 90.0  # seconds a start may take on a machine that others use too


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


@dataclass
class Product:
    folder: Path
    words: tuple[str, ...] = ()
    port: int = field(default_factory=free_port)

    def __post_init__(self) -> None:
        self.log = self.folder / f"log-{self.port}"
        self.process = subprocess.Popen([sys.executable, "-m", "models.inkling2.house.play", str(self.folder), "--port", str(self.port), *self.words],
                                        cwd=Path(__file__).parents[3], stdout=self.log.open("w"), stderr=subprocess.STDOUT)
        self.client = Client(f"http://127.0.0.1:{self.port}")

    def said(self) -> str:
        return self.log.read_text()

    def until(self, what: str) -> None:
        late = time.monotonic() + UP
        while what not in self.said():
            assert self.process.poll() is None and time.monotonic() < late, self.said()
            time.sleep(0.05)

    def healthy(self) -> Product:
        late = time.monotonic() + UP
        while True:
            assert self.process.poll() is None and time.monotonic() < late, self.said()
            try:
                self.client.get("/health")
                return self
            except (urllib.error.URLError, ConnectionError):
                time.sleep(0.05)

    def web_server(self) -> int:
        """Its process, the only child."""
        (child,) = Path(f"/proc/{self.process.pid}/task/{self.process.pid}/children").read_text().split()
        return int(child)

    def end(self, seconds: float = 40.0) -> int:
        self.process.send_signal(signal.SIGTERM)
        return self.process.wait(seconds)


@pytest.fixture
def product(tmp_path: Path) -> Iterator[Callable[..., Product]]:
    started: list[Product] = []

    def start(*words: str) -> Product:
        started.append(Product(tmp_path, words))
        return started[-1]

    yield start
    for p in started:
        if p.process.poll() is None:
            p.process.kill()  # its web server sees the line close and ends by itself
            p.process.wait()


def right(told: Told, longest: int) -> None:
    assert told.answer == truth(tuple(told.prompt), told.seed, longest, ()) and told.end == "length"


def test_words_and_a_clean_end(product: Callable[..., Product]) -> None:
    p = product().healthy()
    one = p.client.ask("one", PROMPT, 60, seed=99)
    right(one, 60)
    assert one.remembered == 0
    more = p.client.ask("goes on", [*one.prompt, *one.answer, 7, 8, 9], 40, seed=5)
    right(more, 40)
    stood = len(PROMPT) + 60 - 1  # the last word was never fed
    assert stood - 7 <= more.remembered <= stood  # rows enter the drafter's memory in lots of eight; those of a lot that is not full are read again
    for told in at_once([lambda i=i: p.client.ask(f"{i}", list(range(i, i + 150)), 80, seed=i) for i in range(3)]):  # type: ignore[misc]
        right(told, 80)
    gone = p.client.ask("goes away", [9, 9], 800, seed=1, leave_after=5)
    assert gone.answer == truth((9, 9), 1, 800, ())[: len(gone.answer)] and not gone.end
    p.client.quiet(10)
    right(p.client.ask("after it", PROMPT, 20, seed=3), 20)
    assert p.end() == 0
    said = p.said()
    ups, downs = (re.findall(rf"Z {way}: (.*) \(\d", said) for way in ("up", "down"))
    assert ups == ["nothing, slowly", "runner", "socket", "web server's process"] and downs == ups[::-1], said
    assert not (p.folder / "desk").exists()
    with socket.socket() as probe:
        assert probe.connect_ex(("127.0.0.1", p.port)) != 0
    again = product("--round-ms", "0.5").healthy()  # in the same folder, right behind the first
    right(again.client.ask("one", PROMPT, 10, seed=99), 10)
    assert again.end() == 0


@pytest.mark.parametrize("brief", [0, 80])
def test_the_whole_talk(product: Callable[..., Product], brief: int) -> None:
    """What the client asks a served model (client.py), here with words that can be known: chats that go on with few new tokens, alone, at once and out of the store, read in chunks or sent in rounds."""
    p = product("--kept", "--longest", "4000", "--seats", "3", "--brief", str(brief)).healthy()
    talk = list[Told]()
    scenes(p.client, [n * 7 % 499 for n in range(6000)], 24, 1200, True, talk.append)
    gone = [told for told in talk if not told.end]
    assert [told.name for told in gone] == ["goes away in the middle"]
    for told in talk:
        if told.end:
            right(told, 24)
    few = [told for told in talk if told.remembered and len(told.prompt) - told.remembered <= 80]
    assert len(few) >= 6, [(told.name, len(told.prompt), told.remembered) for told in talk]
    assert p.end() == 0


def test_the_opening_of_his_programs(product: Callable[..., Product]) -> None:
    """More than 1,100 tokens of system's words, marked by the client: the second chat reads only what is its own. An opening that nobody marks: from the third chat on. And a chat whose seat others
    have taken goes on where it was."""
    p = product("--kept", "--longest", "4000").healthy()
    marked_opening(p.client.url, 8)
    opening = [n % 499 for n in range(7, 1500)]
    chats = [p.client.ask(f"{i}", [*opening, 1000 + i, *PROMPT], 30, seed=i) for i in range(6)]  # more chats than seats
    for told in chats:
        right(told, 30)
    assert [told.remembered for told in chats] == [0, 0] + [len(opening)] * 4
    more = p.client.ask("goes on", [*chats[0].prompt, *chats[0].answer, 7, 8, 9], 20, seed=5)
    right(more, 20)
    stood = len(chats[0].prompt) + 30 - 1
    assert stood - 7 <= more.remembered <= stood
    assert p.end() == 0


def beside(p: Product, longest: int) -> tuple[threading.Thread, list[object]]:
    """A question that is being answered while something else happens: its answer, or what the client got to feel."""
    out: list[object] = []

    def ask() -> None:
        try:
            out.append(p.client.ask("beside", PROMPT, longest, seed=99))
        except (OSError, http.client.HTTPException, RuntimeError) as why:
            out.append(why)

    thread = threading.Thread(target=ask)
    thread.start()
    late = time.monotonic() + 20
    while 'vllm:num_requests_running{engine="0",model_name="inkling-2-small"} 1.0' not in p.client.get("/metrics"):
        assert time.monotonic() < late
        time.sleep(0.02)
    return thread, out


def test_an_open_answer_comes_to_its_end(product: Callable[..., Product]) -> None:
    p = product("--round-ms", "4").healthy()
    thread, out = beside(p, 200)
    assert p.end() == 0
    thread.join(20)
    assert isinstance(out[0], Told), out
    right(out[0], 200)


def test_an_answer_that_is_too_long_is_cut_off(product: Callable[..., Product]) -> None:
    p = product("--round-ms", "30", "--last-words", "1").healthy()
    thread, out = beside(p, 800)
    began = time.monotonic()
    assert p.end() == CUT, p.said()
    assert time.monotonic() - began < 15
    thread.join(20)
    assert out and (not isinstance(out[0], Told) or not out[0].end), "the client was told that its answer is whole"
    assert "Traceback" not in p.said() and "cut off by the end: an answer at /v1/completions" in p.said()


def test_the_end_is_asked_for_during_the_start(product: Callable[..., Product]) -> None:
    p = product("--slow", "60")
    p.until("begins: process")
    assert p.end(10) == 0
    assert "asked to end before anybody was served" in p.said() and "Traceback" not in p.said()


def test_the_door_opens_after_the_first_words(product: Callable[..., Product]) -> None:
    p = product("--first", "right").healthy()
    right(p.client.ask("one", PROMPT, 20, seed=99), 20)
    assert p.end() == 0
    said = p.said()
    assert re.findall(r"Z up: (.*) \(\d", said) == ["nothing, slowly", "runner", "first words", "socket", "web server's process"], said
    assert "first words: 12, every one the maker's" in said


def test_a_model_that_says_another_word_serves_nobody(product: Callable[..., Product]) -> None:
    p = product("--first", "wrong")
    assert p.process.wait(UP) == 1
    said = p.said()
    assert "FAULT: WrongWords: behind the maker's test the model says" in said and "web server" not in said, said
    assert not (p.folder / "desk").exists()


def test_a_card_that_falls_silent(product: Callable[..., Product]) -> None:
    """The process ends, says which card and which round, and the client is not left waiting."""
    p = product("--silent", "1", "3", "12").healthy()
    thread, out = beside(p, 400)
    assert p.process.wait(40) == 1
    thread.join(10)
    assert not thread.is_alive() and not isinstance(out[0], Told), out
    assert p.said().index("FAULT: Broken: waited in vain: ") < p.said().index("Z down: runner")  # said before anything is taken down
    assert "card 3 of stage C (0x5120000c, " in p.said()  # 0x0c: round 12, by the card's own word. Others may wait in vain by then too
    assert not (p.folder / "desk").exists()


def test_the_web_server_dies(product: Callable[..., Product]) -> None:
    p = product().healthy()
    web = p.web_server()
    subprocess.run(["kill", "-9", str(web)], check=True)
    assert p.process.wait(40) == 1
    assert "WebServerLost: the web server ended with -9, and nobody had asked for the end" in p.said()


def test_the_port_is_taken(product: Callable[..., Product]) -> None:
    with socket.socket() as other:
        other.bind(("127.0.0.1", 0))
        other.listen()
        p = product("--port", str(other.getsockname()[1]))
        assert p.process.wait(UP) == 1
        assert "Address already in use" in p.said() and "WebServerLost" in p.said() and "open:" not in p.said()


def test_two_of_them(product: Callable[..., Product]) -> None:
    p = product().healthy()
    other = product()
    assert other.process.wait(UP) == 1
    assert "another engine listens at" in other.said()
    right(p.client.ask("one", PROMPT, 20, seed=99), 20)
    assert p.end() == 0
