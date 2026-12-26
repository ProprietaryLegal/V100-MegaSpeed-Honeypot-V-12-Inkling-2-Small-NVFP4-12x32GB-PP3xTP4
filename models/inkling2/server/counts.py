# SPDX-License-Identifier: Apache-2.0
"""The numbers at /metrics. Those his programs read carry vLLM's names; what only this server has begins with inkling."""
from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence

import numpy as np
from numpy.typing import NDArray
from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram, generate_latest
from prometheus_client.core import CounterMetricFamily, Metric
from prometheus_client.registry import Collector

from models.inkling2.server.answering import Line
from models.inkling2.talk import MATCH, OTHER, PLACES, SURE, WRITES, Tally

LABELS = ("engine", "model_name")
PREPARED = (0.002, 0.005, 0.01, 0.02, 0.03, 0.05, 0.1, 0.2, 0.5, 1.0)
FIRST = (0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 40.0, 80.0, 160.0)


STOOD = ("no", "yes")


class Guesses(Collector):
    """How the engine's guesses and rounds have fared, as it counts them (talk.py, Tally). A sort that has never come is not named."""

    def __init__(self, labels: tuple[str, str]) -> None:
        self._labels = labels
        self.tally: Tally | None = None  # None: nobody has asked the engine yet

    def _family(self, title: str, help: str, names: Sequence[str], sorts: Sequence[Sequence[object]], counts: NDArray[np.int64]) -> Metric:
        family = CounterMetricFamily(title, help, labels=(*LABELS, *names, "stood"))
        for at in np.argwhere(counts):
            family.add_metric((*self._labels, *(str(sort[i]) for sort, i in zip((*sorts, STOOD), at, strict=True))), int(counts[tuple(at)]))
        return family

    def collect(self) -> Iterator[Metric]:
        if not (tally := self.tally):
            return
        yield self._family("inkling:drafter_guesses", "Guesses of the drafter whose place was judged: the kind of text, the place behind the certain token, where the box of its own chance begins, "
                           "what a copy out of the chat said there.", ("text", "place", "sure", "copy"), (WRITES, PLACES, (0.0, *SURE), OTHER), tally.drafter)
        yield self._family("inkling:copied_guesses", f"Guesses copied out of the chat: the kind of text, so many tokens before them agree ({MATCH[-1]}: or more), what the drafter said there.",
                           ("text", "match", "drafter"), (WRITES, MATCH, OTHER), tally.copy)
        unseen = CounterMetricFamily("inkling:unseen_guesses", "Places that were judged before the drafter's block had reached the host.", labels=LABELS)
        unseen.add_metric(self._labels, tally.unseen)
        yield unseen
        rounds = CounterMetricFamily("inkling:rounds", "Rounds of writing: rows, and right words that came of them (0: a guess before them was wrong, so they were for nothing).", labels=(*LABELS, "rows", "words"))
        for rows, words in np.argwhere(tally.rounds):
            rounds.add_metric((*self._labels, str(rows + 1), str(words)), int(tally.rounds[rows, words]))
        yield rounds


class Counts:
    def __init__(self, name: str, open_turns: Callable[[], int], seats: int) -> None:
        self.registry = CollectorRegistry()
        labels = ("0", name)

        def gauge(title: str, help: str, value: Callable[[], float]) -> None:
            Gauge(title, help, LABELS, registry=self.registry).labels(*labels).set_function(value)

        def counter(title: str, help: str) -> Counter:
            return Counter(title, help, LABELS, registry=self.registry).labels(*labels)

        gauge("vllm:num_requests_running", "Turns the engine works on.", lambda: min(open_turns(), seats))
        gauge("vllm:num_requests_waiting", "Turns that wait for a seat.", lambda: max(open_turns() - seats, 0))
        self._prompt = counter("vllm:prompt_tokens", "Tokens of prompts.")
        self._written = counter("vllm:generation_tokens", "Tokens of answers.")
        self._asked = counter("vllm:prefix_cache_queries", "Tokens of prompts, all of which the engine might have remembered.")
        self._remembered = counter("vllm:prefix_cache_hits", "Tokens of prompts the engine did not read again.")
        self._ended = Counter("vllm:request_success", "Answers by how they ended.", (*LABELS, "finished_reason"), registry=self.registry)
        self._first = Histogram("vllm:time_to_first_token_seconds", "From the request to the first token.", LABELS, registry=self.registry, buckets=FIRST).labels(*labels)
        self._prepared = Histogram("inkling:prepare_seconds", "From the request to the engine: reading it and writing the prompt.", LABELS, registry=self.registry, buckets=PREPARED).labels(*labels)
        self._put_back = counter("inkling:answers_put_back", "Earlier answers that went into a prompt as the model had written them.")
        self._rebuilt = counter("inkling:answers_rebuilt", "Earlier answers written anew from what the client sent.")
        self._odd = counter("inkling:odd_messages", "Messages of the model that were out of form.")
        self._labels = labels
        self._guesses = Guesses(labels)
        self.registry.register(self._guesses)

    def take(self, line: Line) -> None:
        usage = line.usage
        self._prompt.inc(usage.prompt)
        self._asked.inc(usage.prompt)
        self._remembered.inc(usage.remembered)
        self._written.inc(usage.written)
        self._ended.labels(*self._labels, line.why.value).inc()
        self._first.observe(line.prepared + line.first)
        self._prepared.observe(line.prepared)
        self._put_back.inc(line.put_back)
        self._rebuilt.inc(line.rebuilt)
        self._odd.inc(line.odd)

    def text(self, tally: Tally) -> bytes:
        self._guesses.tally = tally
        return generate_latest(self.registry)
