# SPDX-License-Identifier: Apache-2.0
"""Through a world: all orders of events, breadth first, so that the first fault found is one with the fewest steps; or many long random walks.

A world is a function `moves(state) -> [(label, next)]`, where `next` is a state (any hashable value) or a `Broken`, and a function `done(state) -> bool`. A state without moves that is
not done is a standstill, which is a fault too. States are told apart by Python's 64-bit hash of the whole state; for ten million of them two different ones look the same with a
chance of about 1 in 400,000, if nothing in them has a hash of its own that lies: hash(-1) == hash(-2), so a world must not use both. `exact` keeps the states themselves and shows
whether the hash told all of them apart."""
from __future__ import annotations

import random
import time
from collections.abc import Callable, Hashable
from dataclasses import dataclass
from typing import NamedTuple


class Broken(NamedTuple):
    """What must never happen, instead of a next state."""

    kind: str
    why: str


Label = tuple[object, ...]
type Moves[S] = Callable[[S], list[tuple[Label, S | Broken]]]
STANDSTILL = "standstill"


@dataclass(frozen=True)
class Walked:
    states: int
    moves: int
    depth: int  # steps of the longest shortest way
    whole: bool  # nothing was left unvisited
    broken: Broken | None
    path: tuple[Label, ...]  # to the fault, or empty
    ends: int  # states in which everything was done
    seconds: float

    def __str__(self) -> str:
        how = "all of it" if self.whole else "NOT all of it"
        fault = f"{self.broken.kind} after {len(self.path)} steps: {self.broken.why}" if self.broken else "no fault"
        return f"{self.states:,} states, {self.moves:,} moves, {self.depth} steps deep, {how}, {self.ends} ends, {self.seconds:.0f} s: {fault}"


def through[S: Hashable](first: S, moves: Moves[S], done: Callable[[S], bool], most: int = 2_000_000, ways: bool = False, exact: bool = False) -> Walked:
    """Every state that can be reached from `first`, as far as `most` allows. ways: also make sure that from every one of them an end can still be reached."""
    name: Callable[[S], Hashable] = (lambda state: state) if exact else hash
    t0, level, depth, count, ends = time.monotonic(), [first], 0, 0, 0
    seen: dict[Hashable, tuple[Hashable, Label] | None] = {name(first): None}
    back: dict[Hashable, list[Hashable]] = {}
    finals: list[Hashable] = []

    def path(key: Hashable, *more: Label) -> tuple[Label, ...]:
        out = list(reversed(more))
        while step := seen[key]:
            key, label = step
            out.append(label)
        return tuple(reversed(out))

    def end(whole: bool, broken: Broken | None = None, way: tuple[Label, ...] = ()) -> Walked:
        return Walked(len(seen), count, depth, whole, broken, way, ends, time.monotonic() - t0)

    while level:
        after = list[S]()
        for state in level:
            key, some = name(state), moves(state)
            if not some or done(state):
                if not done(state):
                    return end(False, Broken(STANDSTILL, "nobody can move and not everything is done"), path(key))
                ends += 1
                finals.append(key)
            for label, new in some:
                count += 1
                if isinstance(new, Broken):
                    return end(False, new, path(key, label))
                there = name(new)
                if ways:
                    back.setdefault(there, []).append(key)
                if there not in seen:
                    seen[there] = (key, label)
                    after.append(new)
        if after:
            depth += 1
        level = after
        if len(seen) > most and level:
            return end(False)
    if ways:
        good, open_ = set(finals), list(finals)
        while open_:
            for key in back.get(open_.pop(), ()):
                if key not in good:
                    good.add(key)
                    open_.append(key)
        for key in seen:
            if key not in good:
                return end(True, Broken("no way out", "from here no end can be reached any more"), path(key))
    return end(True)


def wander[S: Hashable](first: S, moves: Moves[S], done: Callable[[S], bool], walks: int, seed: int, longest: int = 100_000) -> Walked:
    """So many walks from `first` to an end, every step by the dice."""
    t0, dice, count, ends, deepest = time.monotonic(), random.Random(seed), 0, 0, 0
    for _ in range(walks):
        state, way = first, list[Label]()
        while not done(state):
            some = moves(state)
            broken = None if some else Broken(STANDSTILL, "nobody can move and not everything is done")
            if some:
                label, new = dice.choice(some)
                way.append(label)
                count += 1
                if isinstance(new, Broken):
                    broken = new
                else:
                    state = new
            if broken or len(way) > longest:
                return Walked(0, count, max(deepest, len(way)), False, broken or Broken("endless", f"no end after {longest} steps"), tuple(way), ends, time.monotonic() - t0)
        ends += 1
        deepest = max(deepest, len(way))
    return Walked(0, count, deepest, False, None, (), ends, time.monotonic() - t0)


def replay[S: Hashable](first: S, moves: Moves[S], path: tuple[Label, ...]) -> list[tuple[Label, S | Broken]]:
    """The states along a way."""
    out, state = list[tuple[Label, S | Broken]](), first
    for label in path:
        new = next(new for name, new in moves(state) if name == label)
        out.append((label, new))
        if isinstance(new, Broken):
            break
        state = new
    return out
