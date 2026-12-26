# SPDX-License-Identifier: Apache-2.0
"""The web server beside the engine: a process of its own that calls at the engine's socket, and through which his programs talk to the model."""
from __future__ import annotations

import os
import select
import socket
import subprocess
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from models.inkling2.house.order import say

REPO = Path(__file__).parents[3]
LAST = 20.0  # seconds the web server may take to end when the open answers have had theirs, on a full machine


@dataclass(frozen=True)
class Door:
    """Where his programs find the model."""

    desk: Path  # the socket between engine and web server
    host: str
    port: int
    words: Path  # folder with the model's tokenizer.json
    name: str
    also: tuple[str, ...] = ()  # other names it answers to
    last_words: float = 10.0  # seconds open answers may take when the end is asked for

    @property
    def command(self) -> list[str]:
        also = [word for name in self.also for word in ("--also", name)]
        return [sys.executable, "-m", "models.inkling2.server", "--desk", str(self.desk), "--words", str(self.words), "--host", self.host, "--port", str(self.port), "--name", self.name,
                "--last-words", str(self.last_words), *also]

    @property
    def limit(self) -> float:
        """Seconds from the end that was asked for to the web server's own."""
        return self.last_words + LAST


class WebServerLost(RuntimeError):
    """It ended though nobody had asked for the end."""


@contextmanager
def web_server(door: Door) -> Iterator[subprocess.Popen[bytes]]:
    process = subprocess.Popen(door.command, cwd=REPO)
    try:
        yield process
    finally:
        if process.poll() is None:
            process.terminate()
        try:
            process.wait(door.limit)
        except subprocess.TimeoutExpired:
            say(f"the web server (process {process.pid}) has not ended in {door.limit:.0f} s: killed")
            process.kill()
            process.wait()


def called(at: socket.socket, web: subprocess.Popen[bytes]) -> socket.socket:
    """The web server's line to the engine, once it has called."""
    ended = os.pidfd_open(web.pid)
    try:
        ready = select.select([at, ended], [], [])[0]
    finally:
        os.close(ended)
    if at not in ready:
        raise WebServerLost(f"the web server ended with {web.wait()} before it had called at the engine's socket")
    return at.accept()[0]
