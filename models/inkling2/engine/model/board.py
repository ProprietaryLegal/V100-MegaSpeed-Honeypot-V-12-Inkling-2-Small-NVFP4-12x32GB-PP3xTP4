# SPDX-License-Identifier: Apache-2.0
"""The four cards of a board against each other: the letters that a round's launches send and read, whatever the speed of each card.

Each card works off its own line of launches. Its part of a sum goes to all four, into the box for what attentions give or into the one for what experts give, a place for each sender's row. Whoever has all four
parts of a row empties their places. Nobody asks whether a place is empty before he writes there: that it is must follow from who waits for whom.

Two things are certain at any speed: a card's launches begin one behind the other's end, and a row is read behind its four letters and sent on behind its reading. Nothing else in a line has a choice. So all speeds
are one graph of what stands behind what, and a place is safe if by this graph each letter is read before the next one is sent there. What the graph does not say must be taken for possible.
"""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

Place = int  # where a sender's rows begin in the memory of the card that reads them


@dataclass(frozen=True)
class Act:
    """What a launch, or a half inside a launch, does with letters: of each row it reads those in `reads` when all have come, and then sends its own to `writes`."""

    name: str
    reads: tuple[Place, ...] = ()
    writes: tuple[Place, ...] = ()


@dataclass(frozen=True)
class Launch:
    acts: tuple[Act, ...]
    rows: int


@dataclass(frozen=True)
class _Event:
    said: str
    letter: int  # the number of the act in its card's line that writes this letter, or whose letters are to be read
    behind: set[int]


def wrong(lines: Sequence[Sequence[Launch]]) -> list[str]:
    """lines: every card's launches in their order, round after round, the same on all of them. What can go wrong at some speed, in words; empty: nothing."""
    events, sent, read = list[_Event](), defaultdict[tuple[Place, int], list[int]](list), defaultdict[tuple[Place, int], list[int]](list)

    def event(said: str, behind: Iterable[int], letter: int = -1) -> int:
        events.append(_Event(said, letter, set(behind)))
        return len(events) - 1

    for card, line in enumerate(lines):
        end, letter = event("the beginning", ()), -1
        for i, launch in enumerate(line):
            begin = event("a launch", [end])
            inside = [begin]
            for act in launch.acts:
                who, there = f"{act.name} of card {card}, its launch {i}", list[int]()
                if act.reads:
                    there = [event(f"{who}, reads row {row}", [begin], letter) for row in range(launch.rows)]
                    for place, row in ((place, row) for place in act.reads for row in range(launch.rows)):
                        read[place, row].append(there[row])
                letter += bool(act.writes)
                gone = [(place, row, event(f"{who}, sends row {row}", [there[row] if there else begin], letter)) for place in act.writes for row in range(launch.rows)]
                for place, row, one in gone:
                    sent[place, row].append(one)
                inside += [*there, *(one for *_, one in gone)]
            end = event("the end of a launch", inside)

    out = list[str]()
    for key in dict.fromkeys([*sent, *read]):
        if len(sent[key]) != len(read[key]):
            out.append(f"{len(sent[key])} letters and {len(read[key])} readings: {events[(sent[key] or read[key])[-1]].said}")
        for a, b in zip(sent[key], read[key]):
            events[b].behind.add(a)
            if events[a].letter != events[b].letter:
                out.append(f"{events[b].said}, and finds what {events[a].said}")
    before = _before(events)
    if before is None:
        return [*out, "they wait for each other for ever"]
    for key, letters in sent.items():
        out += [f"{events[b].said}, perhaps before {events[a].said}" for a, b in zip(read[key], letters[1:]) if not before[b] >> a & 1]
    return out


def _before(events: Sequence[_Event]) -> list[int] | None:
    """Of every event all that stand before it, a bit each. None: some stand in a ring."""
    after, open_, out = defaultdict[int, list[int]](list), [len(e.behind) for e in events], [0] * len(events)
    for i, e in enumerate(events):
        for x in e.behind:
            after[x].append(i)
    ready = [i for i, n in enumerate(open_) if not n]
    for i in ready:  # it grows
        for x in events[i].behind:
            out[i] |= out[x] | 1 << x
        for x in after[i]:
            open_[x] -= 1
            if not open_[x]:
                ready.append(x)
    return out if len(ready) == len(events) else None
