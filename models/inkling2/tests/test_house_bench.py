# SPDX-License-Identifier: Apache-2.0
"""What the bench makes of the times it has heard (house/bench.py). That it asks a server as it should is tried against the played product: bench.py --divide 64 behind play.py."""
from __future__ import annotations

import json
import threading
from collections import Counter
from pathlib import Path

import pytest

from models.inkling2.house import bench
from models.inkling2.house.bench import Answer, Asker, Bench, Rounds, Row, Said, longest_pause, show
from models.inkling2.server.marks import Mark


def said_of(prompt: list[int], ids: tuple[int, ...], temperature: float, seed: int, before: Said | None) -> Said:
    return Said(Answer(0.0, 0.1, 1.0, len(prompt), 0, len(ids), 1, 5, "x"), ids, 0.0, (0.1, 1.1), (*(before.own if before else ()), (len(prompt), len(ids), temperature, seed)))


class Toy(Asker):
    """Writes numbers that name the question they answer: 1,000 x the count of answers so far + the place in the answer. Every third answer ends its turn itself."""

    def __init__(self) -> None:
        self.asked, self.lock = list[tuple[list[int], tuple[int, ...], float, int]](), threading.Lock()

    def tokens(self, text: str) -> list[int]:
        return [ord(c) for c in text]

    def before_a_question(self, thinking: bool) -> list[int]:
        return [1, 2, 3 + thinking]

    def rounds(self) -> Rounds:
        return Rounds(5, 1)

    def say(self, prompt: list[int], most: int, temperature: float = 0.0, seed: int = 1, to_the_end: bool = False, gate: threading.Barrier | None = None, came: list[float] | None = None,
            before: Said | None = None) -> Said:
        with self.lock:
            ids = tuple(1000 * (len(self.asked) + 1) + i for i in range(20 + len(self.asked) % 7)) + ((int(Mark.END_MESSAGE),) if len(self.asked) % 3 == 0 else ())
            self.asked.append((list(prompt), ids, temperature, seed))
        return said_of(prompt, ids, temperature, seed, before)


@pytest.mark.parametrize("keeps", [True, False])
def test_the_chats_are_kept_with_the_places_of_the_models_own_words(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, keeps: bool) -> None:
    """Two contexts: behind the short one every question is a text of its own, behind the other one six answers are turns of one chat and the two that think of another."""
    monkeypatch.setattr(bench, "CONTEXTS", (1024, 3000))
    (tmp_path / "law.txt").write_text("The court shall. " * 3000)
    toy = Toy()
    Bench(toy, tmp_path / "law.txt", tmp_path / "out.jsonl", float("inf"), 1, tmp_path / "kept" if keeps else None).written()
    texts = [json.loads(p.read_text()) for p in (tmp_path / "kept").glob("*.json")] if keeps else []
    assert len(texts) == (2 * 8 + 2 * 2) * keeps and (tmp_path / "kept").exists() is keeps
    said = {(tuple(prompt), ids, temperature, seed) for prompt, ids, temperature, seed in toy.asked}
    found = [(tuple(t["tokens"][:start]), tuple(t["tokens"][start : start + n]), temperature, seed) for t in texts for start, n, temperature, seed in t["answers"]]
    assert set(found) == (said if keeps else set()) and len(found) == len(set(found)) == 2 * (8 + 7 + 3) * keeps  # every answer behind just what was asked, with its own seed; a long chat has one more, behind the cold read
    for t in texts:
        assert t["answers"][-1] == [len(t["tokens"]) - t["written"], t["written"], t["temperature"], t["seed"]] and len(t["answers"]) == (1 if "1024" in t["name"] else 3 if "thinking" in t["name"] else 7)


def test_chats_side_by_side_are_kept_too(tmp_path: Path) -> None:
    """What a fault of the seats does to a word shows where several chats write at once. Every short chat is kept with all its answers; of the long ones those that a look-up can bear."""
    (tmp_path / "law.txt").write_text("The court shall. " * 30_000)
    toy = Toy()
    b = Bench(toy, tmp_path / "law.txt", tmp_path / "out.jsonl", float("inf"), 1, tmp_path / "kept")
    for part in (b.chats, b.more, b.beside, b.back):
        part()
    texts = [json.loads(p.read_text()) for p in (tmp_path / "kept").glob("*.json")]
    said = {(tuple(prompt), ids, temperature, seed) for prompt, ids, temperature, seed in toy.asked}
    found = [(tuple(t["tokens"][:start]), tuple(t["tokens"][start : start + n]), temperature, seed) for t in texts for start, n, temperature, seed in t["answers"]]
    assert set(found) <= said and all(t["answers"][-1][0] + t["answers"][-1][1] == len(t["tokens"]) for t in texts)
    short = [one for one in toy.asked if len(one[0]) < 10_000]
    assert {(tuple(prompt), ids, temperature, seed) for prompt, ids, temperature, seed in short} <= set(found), "a word of a short chat is not looked up"
    assert Counter(tuple(t["name"].split("-")[1:4]) for t in texts) == {("1024", "t0", "chats"): 2 * (1 + 2 + 3 + 4), ("127642", "t0", "chats"): 1, ("1024", "t0", "more"): 8, ("61440", "t0", "more"): 1,
                                                                       ("61440", "t0", "beside"): 2, ("1024", "t0", "back"): 8, ("128000", "t0", "back"): 1, ("61440", "t0", "back"): 1}
    assert sum(len(t["tokens"]) for t in texts) < 800_000


class Whole(Toy):
    """Writes as many words as it is asked for."""

    def say(self, prompt: list[int], most: int, temperature: float = 0.0, seed: int = 1, to_the_end: bool = False, gate: threading.Barrier | None = None, came: list[float] | None = None,
            before: Said | None = None) -> Said:
        with self.lock:
            ids = tuple(range(1000 * len(self.asked), 1000 * len(self.asked) + most))
            self.asked.append((list(prompt), ids, temperature, seed))
        return said_of(prompt, ids, temperature, seed, before)


def test_a_chat_that_comes_back(tmp_path: Path) -> None:
    """Asked on twice behind 128,000 tokens, the second time behind its first answer; between the two eight other chats are asked, each time two write beside it. It is kept once, with both answers."""
    (tmp_path / "law.txt").write_text("The court shall. " * 30_000)
    toy = Whole()
    Bench(toy, tmp_path / "law.txt", tmp_path / "out.jsonl", float("inf"), 1, tmp_path / "kept").back()
    asked = [(len(prompt), len(ids)) for prompt, ids, *_ in toy.asked]
    first, second = (i for i, (prompt, most) in enumerate(asked) if most == 64)
    one, two = toy.asked[first], toy.asked[second]
    assert 128_000 + 877 <= asked[first][0] <= 128_000 + 877 + 20 and two[0][: len(one[0]) + 64] == [*one[0], *one[1]] and 877 <= len(two[0]) - len(one[0]) - 64 <= 877 + 2, asked
    assert sorted(asked[first + 1 : second]) == [(1024, 256)] * 8 + sorted(one for one in asked[second - 2 : second]) and [most for _, most in asked[second - 2 : second]] == [768, 768], asked
    rows = [json.loads(line) for line in (tmp_path / "out.jsonl").read_text().splitlines()][1:]
    assert [(row["kind"], row["writers"]) for row in rows] == [("as it lies on the cards", 2), ("brought back", 2)]
    [kept] = [json.loads(p.read_text()) for p in sorted((tmp_path / "kept").glob("bench-128000-t0-back*.json"))]  # the look-up reads context and temperature out of the name
    assert kept["tokens"] == [*two[0], *two[1]] and [a[:2] for a in kept["answers"][1:]] == [[len(one[0]), 64], [len(two[0]), 64]]
    assert f"| 877 | brought back | {asked[second][0]:,} | 0.100 |" in "\n".join(show([Row.of(json.dumps(row)) for row in rows]))


def test_the_longest_pause_that_touches_a_time() -> None:
    """Pieces at 1, 2, 2.5, 4 and 9 s. From 2.6 to 3.9 the reader waits: only the pause from 2.5 to 4 touches that. From 3 to 5: that one and the one from 4 to 9. Before the first and behind the last piece
    there is no pause between two pieces."""
    came = (1.0, 2.0, 2.5, 4.0, 9.0)
    assert longest_pause(came, 2.6, 3.9) == 1.5
    assert longest_pause(came, 3.0, 5.0) == 5.0
    assert longest_pause(came, 1.1, 2.2) == 1.0
    assert longest_pause(came, 0.0, 0.9) == longest_pause(came, 9.5, 11.0) == longest_pause((), 0.0, 5.0) == 0.0


def test_the_table_of_a_turn_beside_others() -> None:
    answer = {"began": 0.0, "first": 0.265, "writing": 0.2, "prompt": 61_553, "remembered": 61_440, "out": 16, "first_piece": 1, "pieces": 16}
    rows = [Row("beside", "", {"writers": 3, "context": 61_440, "new": 113, "still": 3, "usual": 0.03, "pause": 0.053} | answer),
            Row("beside", "", {"writers": 0, "context": 61_440, "new": 113, "still": 0, "usual": 0.0, "pause": 0.0} | answer | {"first": 0.13})]
    said = list(show(rows))
    assert "| 0 | 113 | 0 | 0.130 | 0 | 0 |" in said
    assert "| 3 | 113 | 3 | 0.265 | 53 | 30 |" in said
