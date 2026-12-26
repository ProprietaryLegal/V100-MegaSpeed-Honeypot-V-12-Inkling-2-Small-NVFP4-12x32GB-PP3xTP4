# SPDX-License-Identifier: Apache-2.0
"""How the end is asked for: by a signal. On the way up it stops the start. Once the web server stands, the signal goes there: it takes nothing new, lets the open answers end or
cuts them off at its limit, and leaves; its leaving ends the engine's work."""
from __future__ import annotations

import signal
import subprocess
from types import FrameType, TracebackType


class AskedToEnd(Exception):
    """Before anybody was served."""


class Ending:
    def __init__(self) -> None:
        self.asked = False
        self._web: subprocess.Popen[bytes] | None = None

    def through(self, web: subprocess.Popen[bytes]) -> None:
        self._web = web

    def _hear(self, _signal: int, _frame: FrameType | None) -> None:
        if self.asked:
            return
        self.asked = True
        if self._web is None:
            raise AskedToEnd
        self._web.terminate()

    def __enter__(self) -> Ending:
        self._before = {number: signal.signal(number, self._hear) for number in (signal.SIGINT, signal.SIGTERM)}
        return self

    def __exit__(self, kind: type[BaseException] | None, error: BaseException | None, trace: TracebackType | None) -> None:
        for number, handler in self._before.items():
            signal.signal(number, handler)
