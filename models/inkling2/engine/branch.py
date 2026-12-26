# SPDX-License-Identifier: Apache-2.0
"""Work that has nothing to do is not launched: launches of a recorded graph that are made only when a word of the card's memory is not 0 at the moment the graph comes to them.

    branch = Branch(libs, devices)                       once, before anything is recorded or stands on a card
    branch(word, lambda: ...)                            while the current queue is being recorded (record.Recorded)

The word is looked at in every run anew; what the run before has said counts for nothing. NVIDIA allows no event in a branch, so a clock's mark stands before or behind it, never
inside. Outside a recording there is nothing to branch: launch by launch every kernel looks at its round by itself, as it does inside a branch too.
"""
from __future__ import annotations

import ctypes as c
from collections.abc import Callable, Iterable
from pathlib import Path

import torch

from models.inkling2.engine.clib import Library


class Branch:
    def __init__(self, libs: Path, devices: Iterable[torch.device]) -> None:
        self.lib = Library(libs, "inkling2_branch")
        self.aside = {d: torch.cuda.Stream(d) for d in dict.fromkeys(devices)}  # torch makes a queue when it is first asked for, and that must not happen inside a recording
        for queue in self.aside.values():
            self.lib.call("inkling2_branch_load", queue)

    def __call__(self, word: torch.Tensor, work: Callable[[], None]) -> None:
        """word: one number of 32 bits in the memory of the card that is being recorded, written by a launch before this one."""
        if word.numel() != 1 or word.dtype != torch.int32 or word.device not in self.aside:
            raise TypeError(f"not a word of a card of this branch: {tuple(word.shape)} {word.dtype} on {word.device}")
        aside, body = self.aside[word.device], c.c_void_p()
        self.lib.call("inkling2_branch", torch.cuda.current_stream(word.device), word, c.byref(body))
        self.lib.call("inkling2_branch_begin", aside, body)
        try:
            with torch.cuda.stream(aside):
                work()
        finally:
            self.lib.call("inkling2_branch_end", aside)
