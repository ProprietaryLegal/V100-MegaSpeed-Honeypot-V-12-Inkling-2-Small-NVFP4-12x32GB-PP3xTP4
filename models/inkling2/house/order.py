# SPDX-License-Identifier: Apache-2.0
"""What has been put up, in order. The end takes it down backwards, and so does a failure on the way up. Every step says how long it took, and no step may take for ever: the process
ends with exit code 3 and says what hung and where every thread stood (engine/watch.py)."""
from __future__ import annotations

import time
from contextlib import AbstractContextManager, ExitStack
from types import TracebackType

from models.inkling2.engine.watch import Watch

UP, DOWN = 120.0, 60.0  # seconds a step may take, if nobody says otherwise


def say(text: str) -> None:
    """A line of the log: when, and what."""
    print(f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} {text}", flush=True)


class Order:
    def __init__(self) -> None:
        self._standing, self._watch = ExitStack[None](), Watch()  # one of its own: the boards' work sets and clears the engine's

    def up[T](self, what: str, opens: AbstractContextManager[T], seconds: float = UP, last: float = DOWN) -> T:
        """seconds: what the way up may take; last: the way down."""
        began, falls = time.monotonic(), list[float]()

        def falling() -> None:
            falls.append(time.monotonic())
            self._watch.step(f"down: {what}", last)

        def down() -> None:
            self._watch.rest()
            if falls:
                say(f"down: {what} ({time.monotonic() - falls[0]:.2f} s)")

        self._standing.callback(down)
        self._watch.step(f"up: {what}", seconds)
        try:
            made = self._standing.enter_context(opens)
        except Exception as error:
            error.add_note(f"while putting up: {what}")
            raise
        self._watch.rest()
        self._standing.callback(falling)
        say(f"up: {what} ({time.monotonic() - began:.2f} s)")
        return made

    def __enter__(self) -> Order:
        return self

    def __exit__(self, kind: type[BaseException] | None, error: BaseException | None, trace: TracebackType | None) -> None:
        if error is not None:
            say(f"FAULT: {type(error).__name__}: {error}")  # now, not at the end: should the way down hang, the process ends without a word about why it began
        self._standing.__exit__(kind, error, trace)
