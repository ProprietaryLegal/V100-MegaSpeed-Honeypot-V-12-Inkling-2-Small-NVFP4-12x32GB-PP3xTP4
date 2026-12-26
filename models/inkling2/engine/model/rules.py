# SPDX-License-Identifier: Apache-2.0
"""The frame's rules taken away one by one: the small world in which that shows, and what goes wrong first. A rule without a fault is one that nothing needs.

    python -m models.inkling2.engine.model.rules [NAME ...]        the shortest way to each fault, in words"""
from __future__ import annotations

import sys
from dataclasses import dataclass, field, replace

from models.inkling2.engine.model.toy import add, text_of, written
from models.inkling2.engine.model.walk import STANDSTILL, Walked, through
from models.inkling2.engine.model.world import Frame, Rules, Size, Turn, say

SHORT = Size(rows=1, ahead=3, guesses=2)  # rounds of one row, three under way, a block of two
ONE = (Turn(text_of(1), 5),)
PROMPT = text_of(1)
AGAIN = add(written(PROMPT, 3), 1)  # the first turn's text and answer, and a new token
KEPT = text_of(2, 2, 0, 1)  # a prompt of which three places lie in host memory


@dataclass(frozen=True)
class Scene:
    """Turns on seats, and how the host works there."""

    turns: tuple[Turn, ...]
    slots: int = 1
    size: Size = SHORT
    copies: bool = False
    reads: bool = True
    lines: bool = False
    further: bool = False
    tears: bool = False

    def frame(self, rules: Rules = Rules(), holes: bool = False) -> Frame:
        return Frame(self.turns, self.slots, self.size, rules, self.copies, self.reads, self.lines, holes, self.further, self.tears)

    def walk(self, rules: Rules = Rules(), most: int = 3_000_000, ways: bool = False, holes: bool = False) -> Walked:
        f = self.frame(rules, holes)
        return through(f.begin(), f.moves, f.done, most, ways)


SCENES: dict[str, Scene] = {
    "one turn, any guesses": Scene(ONE, size=Size(), copies=True, reads=False),
    "one turn, guesses of the drafter": Scene((Turn(text_of(2), 6),), size=Size(), reads=False),  # a text in which a wrong guess's successor is the word that was right before it
    "a chain of five places": Scene((Turn(PROMPT, 6),), size=Size(rows=1, ahead=5, guesses=2, ring=6, lot=2), copies=True, reads=False),
    "a stop token": Scene((Turn(PROMPT, 3, stop=True),), size=Size(), copies=True, reads=False),
    "read in two chunks": Scene((Turn(text_of(1, 2, 0), 4),)),
    "cancelled, then another text": Scene((Turn(PROMPT, 4, may_cancel=True), Turn(text_of(2, 2, 0, 1), 2, after=0))),
    "cancelled, then a longer answer": Scene((Turn(PROMPT, 3, may_cancel=True), Turn(text_of(2), 4, after=0))),
    "a stop token, then another text": Scene((Turn(PROMPT, 3, stop=True), Turn(text_of(2, 2), 3, after=0))),
    "the chat goes on": Scene((Turn(PROMPT, 3), Turn(AGAIN, 3, after=0))),
    "cancelled, and the chat goes on": Scene((Turn(PROMPT, 4, may_cancel=True), Turn(AGAIN, 3, after=0))),
    "cancelled far on, and the chat goes on": Scene((Turn(PROMPT, 6, may_cancel=True), Turn(add(written(PROMPT, 3), 1), 2, after=0)), size=Size(rows=1, ahead=3, guesses=2, ring=4)),
    "cancelled, and another chat comes back": Scene((Turn(PROMPT, 4, may_cancel=True), Turn(KEPT, 2, after=0, saved=3))),
    "a chat comes back, and goes on": Scene((Turn(KEPT, 2, saved=3), Turn(add(written(KEPT, 2), 1), 2, after=0))),
    "a chat comes back, and the next one parts before its mark": Scene((Turn(KEPT, 2, saved=3), Turn(text_of(2, 2, 1), 2, after=0))),
    "two write at once": Scene((Turn(PROMPT, 4), Turn(text_of(2), 4)), slots=2, reads=False),
    "one reads while one writes": Scene((Turn(PROMPT, 3), Turn(text_of(2, 0, 1), 2)), slots=2),
    "graphs in lines": Scene((Turn(text_of(1, 2, 0), 3),), lines=True),
    "a chain without an end": Scene((Turn(PROMPT, 7),), reads=False, further=True),
    "a chain without an end, two rows a round": Scene((Turn(text_of(2), 6),), size=Size(), reads=False, further=True),
    "a chain without an end, and guesses of the host's own": Scene((Turn(PROMPT, 5),), copies=True, reads=False, further=True),
    "a chain without an end is cancelled": Scene((Turn(PROMPT, 4, may_cancel=True), Turn(text_of(2), 2, after=0)), further=True),
    "a chain without an end, and the chat goes on": Scene((Turn(PROMPT, 5), Turn(add(written(PROMPT, 5), 1), 2, after=0)), further=True),
    "a chain without an end meets a stop token": Scene((Turn(PROMPT, 4, stop=True), Turn(text_of(2, 2), 2, after=0)), further=True),
    "a chain without an end, graphs in lines": Scene((Turn(PROMPT, 4),), lines=True, further=True),
    "two write chains without an end": Scene((Turn(PROMPT, 3), Turn(text_of(2), 3)), slots=2, reads=False, further=True),
    "blocks are copied while they are written": Scene((Turn(PROMPT, 5),), reads=False, further=True, tears=True),
}


@dataclass(frozen=True)
class Without:
    """`fault`: what must go wrong first; None: nothing does. Where it is a wrong word, holes in the drafter's memory on the way there are passed over."""

    why: str
    scene: str
    fault: str | None
    rules: dict[str, object] = field(default_factory=dict)
    size: dict[str, int] = field(default_factory=dict)

    def walk(self) -> Walked:
        s = SCENES[self.scene]
        size = Size(**{**{n: getattr(s.size, n) for n in Size.__slots__}, **self.size})
        return replace(s, size=size).walk(Rules(**self.rules), holes=self.fault == "word")


WITHOUT: dict[str, Without] = {
    "dead rounds run on C": Without("rows of a chain that is over are judged", "one turn, any guesses", "count", {"dead_stop_at_c": False}),
    "B works on dead rounds": Without("they only take its time", "one turn, any guesses", None, {"dead_pass_b": False}),
    "B lets the living chain pass": Without("rows that the host waits for are never judged", "one turn, any guesses", "count", {"older_only": False}),
    "a dead round gets no verdict": Without("the host waits for a verdict that never comes", "one turn, any guesses", STANDSTILL, {"dead_answered": False}),
    "the living chain is raised after the verdict": Without("its only reader is the next graph of the same queue", "one turn, any guesses", None, {"now_with_verdict": False}),
    "a round crosses a multiple of the lot": Without("the store's first row is written over before it was used", "one turn, any guesses", "drafter", {"within_lot": False}, {"lot": 2}),
    "no limit to the rounds under way": Without("a landing place is written before it was read", "two write at once", "ring", {"under_way": None}, {"starts": 9}),
    "one round more under way than places": Without("the same", "two write at once", "ring", {"under_way": 3}, {"starts": 9}),
    "own guess compared with the neighbour's": Without("C goes on with a token that the host does not send", "one turn, guesses of the drafter", "word", {"own_block": False}),
    "a stop token is fed": Without("words behind the end of an answer", "a stop token", "word", {"stop_not_fed": False}),
    "more rows than tokens wanted": Without("words behind the end of an answer", "one turn, any guesses", "word", {"only_wanted": False}),
    "a chunk passes an old round of its slot": Without("the old round writes over the new text", "cancelled, then another text", "word", {"slot_in_order": False}),
    "a new turn takes the old chain number": Without("a block for the text before is taken for this one's; the host sees that it stands at another place", "cancelled, then a longer answer", "count", {"new_number": False}),
    "the first token is heard before older verdicts": Without("host and C seem to disagree", "cancelled, then another text", "count", {"old_verdicts_first": False}),
    "places before the first are looked at": Without("rows of the slot's last text are taken for the new one's", "a stop token, then another text", "word", {"before_first_place": False}),
    "a seat is kept although its rings have moved on": Without("the rows before the first new one are written over", "cancelled far on, and the chat goes on", "word", {"margin": False}),
    "a chat that was brought is kept from before its mark": Without("its rings hold nothing older", "a chat comes back, and the next one parts before its mark", "word", {"behind_mark": False}),
    "rows in the store count as kept": Without("the drafter's memory has holes", "the chat goes on", "drafter", {"keep_what_entered": False}),
    "a saved chat is brought under old rounds": Without("an old round writes over the rows that were brought", "cancelled, and another chat comes back", "word", {"quiet_before_bring": False}),
    "a ring one place too short": Without("window + rows under way - 1 places are needed", "one turn, any guesses", "drafter", {}, {"ring": 4}),
    "a round without rows is not handed on": Without("the next board waits for it for ever", "graphs in lines", STANDSTILL, {"empties_travel": False}),
    "a graph that waits gets no empty round": Without("a chunk stands behind it for ever", "graphs in lines", STANDSTILL, {"let_go": False}),
    "a wish for a chain that is over counts": Without("the new text gets a further block that nobody asked for", "a chain without an end is cancelled", "count", {"wish_for_living": False}),
    "a wish is answered twice": Without("C compares with guesses that the host has not", "a chain without an end", "count", {"wish_of_this_block": False}),
    "a further block begins anew": Without("its guesses are not those under way", "a chain without an end", "count", {"goes_on": False}),
    "a further block leaves the store as it is": Without("the drafter's memory has holes", "a chain without an end, two rows a round", "drafter", {"further_enters": False}),
    "a wish while the host's own guesses are under way": Without("the further block is worth nothing, but C compares every row as before", "a chain without an end, and guesses of the host's own", None, {"own_under_way": False}),
    "a further block is read from the chain's beginning": Without("C goes on with a token that the host does not send", "a chain without an end", "word", {"stands_there": False}),
    "a block's flag is its chain alone": Without("the block before is taken for the further one", "a chain without an end", "count", {"place_in_flag": False}),
    "a block is used before the verdicts that lay there": Without("its chain was over, and the next block was written over it", "blocks are copied while they are written", "block", {"verdicts_before_use": False}),
}


def main(names: list[str]) -> None:
    for name in names or WITHOUT:
        w = WITHOUT[name]
        r = w.walk()
        print(f"\n{name} ({w.scene}): {r}", "" if (r.broken.kind if r.broken else None) == w.fault else f"   NOT WHAT WAS EXPECTED: {w.fault}", flush=True)
        for i, label in enumerate(r.path, 1):
            print(f"  {i:3d}. {say(label)}")


if __name__ == "__main__":
    main(sys.argv[1:])
