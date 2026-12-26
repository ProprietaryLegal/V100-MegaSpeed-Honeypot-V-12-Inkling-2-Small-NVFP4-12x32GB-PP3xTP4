# SPDX-License-Identifier: Apache-2.0
"""The model's own words behind public questions (house/own.py), asked of the real web server; behind it the toy of house/play.py writes. No card.

    $PY -m pytest models/inkling2/tests/test_house_own.py        its libraries: models/inkling2/build.py --tests inkling2_run inkling2_run_threads
"""
from __future__ import annotations

import json

from models.inkling2.engine import relay
from models.inkling2.engine.guesses import Text
from models.inkling2.house.own import Question, ask, counted, numbers, questions, user
from models.inkling2.talk import Sampling
from models.inkling2.tests.test_house import product  # noqa: F401  the fixture

PROGRAM = "import heapq\n\nclass scheduler:\n    def cancel(self, event):\n        with self._lock:\n            self._queue.remove(event)\n            heapq.heapify(self._queue)\n"


def test_the_server_takes_every_question(product):  # noqa: F811
    """Also those with tools, earlier calls and their results: their form is what the server refuses first."""
    at = product().healthy()
    some = questions(PROGRAM, "The judgment is affirmed.")
    long = [len(numbers(at.client.url, q)) for q in some]
    assert len({q.name for q in some}) == len(some) and min(long) > 40
    by_name = dict(zip((q.name for q in some), long, strict=True))
    assert by_name["first-step"] < by_name["next-step"] < by_name["after-tests"]


def test_an_answer_becomes_a_text_of_its_own(product, tmp_path):  # noqa: F811
    """Its tokens are the prompt as the server writes it and the words the server gave; the counting program reads from it where the answer begins and how it was drawn."""
    at = product().healthy()
    some = [Question("one", [user("Name three rivers.")]), Question("two", [user("Name four hills.")])]
    told = ask(at.client.url, tmp_path, some, 40, 2, seed=7)
    assert [t.name for t in told] == ["one", "two"] and [t.seed for t in told] == [7, 8]
    for t, q in zip(told, some, strict=True):
        assert t.prompt == numbers(at.client.url, q) and len(t.answer) == 40
        said = json.loads((tmp_path / f"{q.name}.json").read_text())
        assert said["tokens"] == [*t.prompt, *t.answer] and said["windows"] == [[len(t.prompt) + 24, len(t.prompt) + 40]]
        for text, first in ((Text.of(tmp_path / f"{q.name}.json"), "first"), (relay.Text.of(tmp_path / f"{q.name}.json", ()), "prompt")):
            assert (getattr(text, first), text.own) == (len(t.prompt), Sampling(1.0, 1.0, 0, 0.0, t.seed))
    judged, stood = counted(at.client.get("/metrics"))["together"][0]
    assert 0 < stood < judged <= 80  # the first guess behind each certain token: at most one a word


def test_the_servers_counts_by_place():
    line = 'inkling:drafter_guesses_total{{engine="0",model_name="m",text="{}",place="{}",sure="0.5",copy="{}",stood="{}"}} {}.0'
    said = "\n".join([line.format("tool", 1, "same", "yes", 30), line.format("tool", 1, "nothing", "yes", 10), line.format("tool", 1, "nothing", "no", 10), line.format("thinking", 1, "same", "no", 50),
                      line.format("thinking", 7, "same", "yes", 3), "inkling:unseen_guesses_total 5.0"])
    none = [(0, 0)] * 5
    assert counted(said) == {"thinking": [(50, 0), *none, (3, 3)], "together": [(100, 40), *none, (3, 3)], "tool": [(50, 40), *none, (0, 0)]}
