# SPDX-License-Identifier: Apache-2.0
"""From the first step to the last: stages, runner, the model's first words to itself, socket, web server; then serving; then all of it down again.

    0       the end was asked for, and every answer had come to its own end
    CUT     the end was asked for, and answers that were still being written were cut off
    raises  a fault. The runner's names stage, card, round and what was waited for. Nothing is tried again
"""
from __future__ import annotations

import faulthandler
import os
import signal
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from socket import socket

import numpy as np

from models.inkling2.house.door import Door, WebServerLost, called, web_server
from models.inkling2.house.ending import AskedToEnd, Ending
from models.inkling2.house.first_words import FirstWords, WrongWords  # noqa: F401  WrongWords goes through here to whoever puts the product up
from models.inkling2.house.order import DOWN, Order, say
from models.inkling2.run.plan import Plan
from models.inkling2.run.run import Broken, Calls, Keeper, Now, OnCard, Post, Runner, Threads
from models.inkling2.server.wire import listen, serve
from models.inkling2.talk import Desk, Sampling, Turn


@dataclass(frozen=True)
class Stages:
    """Three stages of four cards, ready to be launched: every kernel has run once on every card, and all counts and flags stand at their beginning."""

    library: Path  # the runner's
    plan: Plan
    post: Post
    cards: Sequence[Sequence[OnCard]]
    calls: Calls
    threads: Threads
    trouble: Callable[[], BaseException | None] = lambda: None  # what a board of plain launches has raised; the runner knows of it only that a launch has failed
    first: FirstWords | None = None  # None: nothing is known about this model's words (house/play.py)
    keeper: Keeper | None = None  # the store of kept chats; None: a chat is remembered as long as nobody else needs its seat
    now: Now | None = None  # where stage C keeps what it knows of its seats, for a plan with `brief`


@contextmanager
def spoken(desk: Desk, first: FirstWords) -> Iterator[None]:
    """The model answers the maker's test, through the whole way that an answer takes behind the web server."""
    prompt = np.array(first.prompt, np.int32)
    prompt.setflags(write=False)
    desk.submit(Turn("first words", prompt, Sampling(0.0, 1.0, 0, 0.0, 0), frozenset(), first.count))
    said, ended = list[int](), False
    while not ended:
        for words in desk.words(1.0):
            said += words.tokens
            ended = words.end is not None
    same = first.compared(said)
    if not first.known:
        told = "and nobody knows whether they are right: a cut-down model"
    elif same == len(said):
        told = "every one the maker's"
    else:
        told = f"the first {same} of them the maker's; there his exact run and his text go two ways, and about the words behind it nothing is known"
    say(f"first words: {len(said)}, {told}")
    yield


@contextmanager
def listening(path: Path) -> Iterator[socket]:
    with listen(path) as at:
        try:
            yield at
        finally:
            path.unlink()


@contextmanager
def broken_by(stages: Stages) -> Iterator[None]:
    """A board that has raised says more than the runner, which knows only that a launch has failed."""
    try:
        yield
    except Broken as fault:
        if (why := stages.trouble()) is not None:
            raise why from fault
        raise


def run(door: Door, put_up: Callable[[Order], Stages]) -> int:
    faulthandler.register(signal.SIGUSR1)  # kill -USR1: where every thread stands, into the log
    with Ending() as ending, Order() as order:
        say(f"begins: process {os.getpid()}")
        try:
            s = put_up(order)
            desk = order.up("runner", Runner(s.library, s.plan, s.post, s.cards, s.calls, s.threads, keeper=s.keeper, now=s.now))
            if s.first:
                with broken_by(s):
                    order.up("first words", spoken(desk, s.first), seconds=s.plan.patience_s * (s.first.count + 2))
            at = order.up("socket", listening(door.desk))
            web = order.up("web server's process", web_server(door), last=door.limit + DOWN)
            ending.through(web)
        except AskedToEnd:
            say("asked to end before anybody was served")
            return 0
        line = called(at, web)
        say(f"open: {desk.longest_chat} tokens a chat, {desk.seats} turns at once, http://{door.host}:{door.port}")
        with broken_by(s):
            serve(desk, line)
        code = web.wait(door.limit)
        if not ending.asked:
            raise WebServerLost(f"the web server ended with {code}, and nobody had asked for the end")
        return code
