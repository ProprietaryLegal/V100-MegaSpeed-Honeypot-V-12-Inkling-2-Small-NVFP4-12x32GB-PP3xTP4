# SPDX-License-Identifier: Apache-2.0
"""Starts the web server beside a running engine: `python -m models.inkling2.server --desk "$INK/run/desk" --port 18046`.

The engine must listen at the socket already (`wire.listen`). SIGTERM or SIGINT ends it: nothing new is taken, the open answers have ten seconds (--last-words).

    0    every answer had come to its own end
    4    answers that were still being written were cut off (CUT; 3 is the code of a process that hung, engine/watch.py)
    1    the engine is gone, and every open answer was told so; or the port could not be had
"""
from __future__ import annotations

import argparse
import asyncio
import faulthandler
import signal
import socket
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import uvicorn
import uvloop

from models.inkling2.places import HF
from models.inkling2.server.answering import Front, Line
from models.inkling2.server.caller import Caller
from models.inkling2.server.counts import Counts
from models.inkling2.server.tokens import Tokens
from models.inkling2.server.web import Server

KEPT_OPEN = 75  # seconds an idle connection stays; clients that come back after a pause find it
CUT = 4


def written(line: Line) -> str:
    u = line.usage
    speed = f"{(u.written - 1) / line.writing:.1f} tok/s" if line.writing > 0 and u.written > 1 else "-"
    return (f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} {line.name} prompt {u.prompt} remembered {u.remembered} answers {line.put_back}+{line.rebuilt} "
            f"prepared {1000 * line.prepared:.1f} ms first {line.first:.3f} s written {u.written} thought {u.thought} at {speed} end {line.why.value} odd {line.odd}")


class Web(uvicorn.Server):
    """Its signals are ours: uvicorn would raise them once more at the end, and the exit code would say nothing."""

    @contextmanager
    def capture_signals(self) -> Iterator[None]:
        for number in (signal.SIGINT, signal.SIGTERM):
            asyncio.get_running_loop().add_signal_handler(number, self._end)
        yield

    def _end(self) -> None:
        self.should_exit = True


async def run(args: argparse.Namespace) -> int:
    tokens = Tokens(args.words)
    port = socket.create_server((args.host, args.port), backlog=2048)  # before the engine is called, which then says that the model is there: whoever asks in this moment waits and is not turned away
    engine = await Caller.reach(args.desk)
    names = (args.name, *args.also)
    counts = Counts(args.name, lambda: engine.open, engine.seats)

    def note(line: Line) -> None:
        counts.take(line)
        print(written(line), flush=True)

    app = Server(Front(tokens, engine, note), counts, names)
    web = Web(uvicorn.Config(app, http="httptools", lifespan="off", access_log=False, log_level="warning", timeout_keep_alive=KEPT_OPEN, timeout_graceful_shutdown=args.last_words))
    print(f"{' = '.join(names)}: chats of {engine.longest_chat} tokens, {engine.seats} at a time, at http://{args.host}:{args.port}", flush=True)
    serving = asyncio.create_task(web.serve([port]))
    await asyncio.wait({serving, engine.lost}, return_when=asyncio.FIRST_COMPLETED)
    if serving.done():
        cut = engine.open
        engine.close()
        return 1 if not web.started else CUT if cut else 0
    print(engine.lost.result(), file=sys.stderr, flush=True)
    web.should_exit = True
    await serving
    return 1


def main() -> int:
    faulthandler.register(signal.SIGUSR1)  # kill -USR1: where every thread stands, into the log
    ask = argparse.ArgumentParser(prog="python -m models.inkling2.server", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ask.add_argument("--desk", type=Path, required=True, help="the engine's socket")
    ask.add_argument("--words", type=Path, default=HF, help="folder with the model's tokenizer.json")
    ask.add_argument("--host", default="127.0.0.1")
    ask.add_argument("--port", type=int, default=18046)
    ask.add_argument("--name", default="inkling-2-small", help="what the model is called")
    ask.add_argument("--also", action="append", default=[], help="another name it answers to; may be given again")
    ask.add_argument("--last-words", type=float, default=10.0, help="seconds open answers may take when the server is told to stop")
    return asyncio.run(run(ask.parse_args()), loop_factory=uvloop.new_event_loop)


if __name__ == "__main__":
    raise SystemExit(main())
