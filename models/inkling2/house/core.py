# SPDX-License-Identifier: Apache-2.0
"""A core for the thread that decides, and nothing else of ours on it. Everybody waits for what that thread sees late: a tenth of a millisecond costs a mean task 0.9 s (ESTIMATE, played on
the runner's own core). It looks without pause and never yields, and yet, beside one busy program on its processor, one flag in thirty was seen 4 to 5 ms late (MEASURED 2026-12-26 on the
full machine).

A new thread may use the processors of the one that made it. So the process takes every thread it has off the core with its first step, before the driver has made any (numpy's pool may be there
already), and the web server and the driver's own threads stay off it as well. Only the deciding thread is put there, by the processor's number (run/runner.cpp). Programs that are not ours are not kept away by this."""
from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path


def halves(cpu: int) -> frozenset[int]:
    """The hardware threads of this one's core, itself among them."""
    parts = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list").read_text().strip().split(",")
    ends = [(int(a), int(b or a)) for a, _, b in (part.partition("-") for part in parts)]
    return frozenset(cpu for a, b in ends for cpu in range(a, b + 1))


@dataclass(frozen=True)
class Core:
    decides: int  # the processor of the thread that decides
    empty: frozenset[int]  # the other half of its core
    others: frozenset[int]  # for all other threads of ours

    @classmethod
    def of(cls, may: frozenset[int], wanted: int | None = None, halves: Callable[[int], frozenset[int]] = halves) -> Core:
        """Out of the processors this process may use the one that is wanted, else the last."""
        decides = max(may) if wanted is None else wanted
        if decides not in may:
            raise ValueError(f"processor {decides} is none of {sorted(may)}, which this process may use")
        core = halves(decides)
        if not may - core:
            raise ValueError(f"processors {sorted(may)} are one core: nothing is left for the other threads")
        return cls(decides, (core & may) - {decides}, may - core)

    def set_aside(self) -> None:
        """The first step of the process: every thread it has, and whatever thread or process one of them makes from now on, stays off the core."""
        for thread in os.listdir("/proc/self/task"):
            os.sched_setaffinity(int(thread), self.others)
        if late := [t for t in os.listdir("/proc/self/task") if os.sched_getaffinity(int(t)) != self.others]:
            raise RuntimeError(f"threads {late} were made while the core was given away, and may stand on it")
