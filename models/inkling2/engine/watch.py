# SPDX-License-Identifier: Apache-2.0
"""Nothing waits without end. Each piece of work says what it is and how long it may take; when the time is over the process says so, shows where
every thread stands, and ends, so that the cards are free again."""
from __future__ import annotations

import faulthandler
import os
import sys
import threading
import time


class Watch:
    def __init__(self) -> None:
        self._what, self._until = "nothing", float("inf")
        self._thread: threading.Thread | None = None

    def step(self, what: str, seconds: float) -> None:
        """From now on it is `what` that runs, and it has `seconds`."""
        self._what, self._until = what, time.monotonic() + seconds
        if self._thread is None:
            self._thread = threading.Thread(target=self._look, name="watch", daemon=True)
            self._thread.start()

    def rest(self) -> None:
        self._until = float("inf")

    def _look(self) -> None:
        while True:
            time.sleep(0.5)
            if time.monotonic() > self._until:
                print(f"TOO LATE: {self._what}", file=sys.stderr, flush=True)
                faulthandler.dump_traceback(all_threads=True)
                os._exit(3)


WATCH = Watch()  # one a process
