# SPDX-License-Identifier: Apache-2.0
"""The core of the thread that decides (house/core.py). The test topology is as `lscpu` shows it (2026-12-26): 12 cores, processors k and k + 12 the halves of core k. No card."""
from __future__ import annotations

import os
import subprocess
import sys

import pytest

from models.inkling2.house.core import Core


def sibling_cpus(cpu: int) -> frozenset[int]:
    return frozenset({cpu % 12, cpu % 12 + 12})


def test_a_core_is_chosen() -> None:
    every = frozenset(range(24))
    assert Core.of(every, None, sibling_cpus) == Core(23, frozenset({11}), every - {11, 23})
    assert Core.of(every, 5, sibling_cpus) == Core(5, frozenset({17}), every - {5, 17})
    assert Core.of(frozenset({6, 7, 8, 18}), None, sibling_cpus) == Core(18, frozenset({6}), frozenset({7, 8}))
    for may, wanted in ((every, 24), (frozenset(range(6)), 7), (frozenset({11, 23}), None)):
        with pytest.raises(ValueError):
            Core.of(may, wanted, sibling_cpus)


HERE = """
import os, subprocess, sys, threading
from models.inkling2.house.core import Core, halves
may = frozenset(os.sched_getaffinity(0))
core = Core.of(may)
assert core.decides in halves(core.decides) and may - core.others == halves(core.decides) & may
{first}
core.set_aside()
seen = [os.sched_getaffinity(0)]
thread = threading.Thread(target=lambda: seen.append(os.sched_getaffinity(0)))
thread.start(), thread.join()
seen.append({{int(c) for c in subprocess.run([sys.executable, "-c", "import os; print(*os.sched_getaffinity(0))"], capture_output=True, text=True, check=True).stdout.split()}})
assert seen == [core.others] * 3, seen
print("aside")
"""


def test_on_this_machine() -> None:
    if len(os.sched_getaffinity(0)) < 3:
        pytest.skip("NOT CHECKED: this job may use fewer than three processors")
    said = subprocess.run([sys.executable, "-c", HERE.format(first="")], capture_output=True, text=True)
    assert said.stdout == "aside\n", said.stderr


def test_threads_that_are_there_already() -> None:
    """The programs that put the product up bring numpy in, whose pool has a thread for every processor unless the environment says otherwise."""
    if len(os.sched_getaffinity(0)) < 3:
        pytest.skip("NOT CHECKED: this job may use fewer than three processors")
    there = "import models.inkling2.house.first_talk\nassert len(os.listdir('/proc/self/task')) > 1"
    behind = "\nassert {frozenset(os.sched_getaffinity(int(t))) for t in os.listdir('/proc/self/task')} == {core.others}"
    pool = {name: value for name, value in os.environ.items() if name not in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS")}
    said = subprocess.run([sys.executable, "-c", HERE.format(first=there) + behind], capture_output=True, text=True, env=pool)
    assert said.stdout == "aside\n" and not said.returncode, said.stderr
