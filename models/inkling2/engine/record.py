# SPDX-License-Identifier: Apache-2.0
"""One card's launches recorded once and then started as one graph, and the card's own clock inside such a graph.

Whoever starts the graphs from C++ takes `Recorded.exec`, a cudaGraphExec_t. While a card is recorded only that card's launches may be made: nothing that
waits for the host, no torch copy to another card (kernels write to their neighbours themselves).
"""
from __future__ import annotations

import contextlib
import ctypes as c
from collections.abc import Callable, Iterator

import torch

_CUDA = c.CDLL("libcudart.so.12")  # the one torch has loaded
_CAPTURING, _INSTEAD = 1, 1  # cudaStreamCaptureStatusActive, cudaStreamSetCaptureDependencies (driver_types.h)


def _call(name: str, *args: object) -> None:
    code = getattr(_CUDA, name)(*args)
    if code:
        raise RuntimeError(f"{name}: CUDA error {code}")


@contextlib.contextmanager
def on(stream: torch.cuda.Stream) -> Iterator[None]:
    """Everything launched inside goes into this card's queue `stream`."""
    with torch.cuda.device(stream.device), torch.cuda.stream(stream):
        yield


class Clock:
    """Moments of a graph by the card's own time. `mark` puts one behind everything recorded so far."""

    def __init__(self, stream: torch.cuda.Stream) -> None:
        self.stream, self.names = stream, []
        self._events: list[torch.cuda.Event] = []
        self._spare: list[torch.cuda.Event] = []

    def prepare(self, count: int) -> None:
        """torch makes an event when it is first recorded, and that must happen outside the graph."""
        for _ in range(count):
            self._spare.append(self.stream.record_event(torch.cuda.Event(enable_timing=True)))

    def mark(self, name: str) -> None:
        event = self._spare.pop()
        status, ident, graph = c.c_int(), c.c_ulonglong(), c.c_void_p()
        before, count, node = c.c_void_p(), c.c_size_t(), c.c_void_p()
        queue = c.c_void_p(self.stream.cuda_stream)
        _call("cudaStreamGetCaptureInfo_v2", queue, c.byref(status), c.byref(ident), c.byref(graph), c.byref(before), c.byref(count))
        if status.value != _CAPTURING:
            raise RuntimeError("a mark needs a queue that is being recorded")
        _call("cudaGraphAddEventRecordNode", c.byref(node), graph, before, count, c.c_void_p(event.cuda_event))
        _call("cudaStreamUpdateCaptureDependencies", queue, c.byref(node), c.c_size_t(1), c.c_uint(_INSTEAD))
        self.names.append(name)
        self._events.append(event)

    def read(self) -> list[float]:
        """Microseconds from each mark to the next one, for the last run. The queue must be idle."""
        return [a.elapsed_time(b) * 1000 for a, b in zip(self._events, self._events[1:])]

    def until(self, later: Clock) -> float:
        """Microseconds from the first mark of this graph to the last one of a later graph of the same card."""
        return self._events[0].elapsed_time(later._events[-1]) * 1000


class Recorded:
    """The launches that `work` makes on the current card, as one graph in the queue `stream`."""

    def __init__(self, stream: torch.cuda.Stream, work: Callable[[], None]) -> None:
        self.stream, self.graph = stream, torch.cuda.CUDAGraph()
        self.work = work  # kept, because the graph goes on writing where `work` wrote: memory that only `work` knows would be given to somebody else
        torch.cuda.synchronize(stream.device)
        with on(stream):
            self.graph.capture_begin(capture_error_mode="thread_local")
            try:
                work()
            finally:
                self.graph.capture_end()

    @property
    def exec(self) -> int:
        """The cudaGraphExec_t, for a launcher of its own."""
        return int(self.graph.raw_cuda_graph_exec())

    def start(self) -> None:
        with on(self.stream):
            self.graph.replay()
