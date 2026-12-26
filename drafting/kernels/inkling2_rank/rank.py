# SPDX-License-Identifier: Apache-2.0
"""What one card keeps for the head in two steps, for the ending of stage C (../inkling2_draft/ending.py); and for the tests and the timing a board whose four cards are four sets of buffers on
one card."""
from __future__ import annotations

import ctypes as c
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open
from torch import Tensor

from drafting.kernels.inkling2_draft.draft import Now, Round, Ways, card_bytes, put
from drafting.kernels.inkling2_rank.small import exact
from models.inkling2 import shape as s
from models.inkling2.engine import clib

HEADER = Path(__file__).with_name("inkling2_rank.h")
VERDICT, GUESSES, ALL = 0, 1, 2  # enum InkRankFor
MARGINS = {VERDICT: 8.0, GUESSES: 4.0, ALL: 8.0}  # README.md: what it costs, and how seldom a winner is lost; a guess that is lost costs a guess, never a word
LOT = 4096  # rows of the head on the way to a card at a time


class Library(clib.Library):
    """The library beside this file, by its path: tests keep it under another name."""

    def __init__(self, path: Path) -> None:
        text = HEADER.read_text()
        self.name, self.so, self.structs, self.numbers = "inkling2_rank", c.CDLL(str(path)), clib.structs(text), clib.constants(text)


class Quarter:
    """What one card of stage C keeps for the head in two steps: the small copy that lies in `small` as rank.r0 to rank.r3, and the pack's head token by token."""

    def __init__(self, lib: clib.Library, r: int, small: Path, pack: Path, device: torch.device) -> None:
        with safe_open(small / f"rank.r{r}", "pt", device=str(device)) as f:
            self.small, self.size, self.mend = (f.get_tensor(n) for n in ("small", "size", "mend"))
        self.exact = torch.empty(lib.bytes("inkling2_rank_exact_bytes"), dtype=torch.uint8, device=device)
        self.scale, self.bias = torch.zeros(s.HEAD_OUT, device=device), torch.zeros(s.HEAD_OUT, device=device)
        if len(self.small) != lib.bytes("inkling2_rank_small_bytes"):
            raise ValueError(f"card {r}: a small copy of {len(self.small)} bytes, the library wants {lib.bytes('inkling2_rank_small_bytes')}")
        each = len(self.exact) // s.HEAD_ROWS
        with safe_open(pack / f"head.r{r}", "pt") as f:
            head = f.get_slice("head")
            for at in range(0, s.HEAD_ROWS, LOT):  # a card that is full has no room for the plain head beside the finished one
                rows = head[at : at + LOT].to(device)
                made, self.scale[at : at + len(rows)] = exact(rows)
                self.exact[at * each : (at + len(rows)) * each] = made
        with safe_open(pack / f"draft.r{r}", "pt") as f:
            self.bias[: s.HEAD_ROWS] = f.get_tensor("fold_bias").to(device)
        torch.cuda.current_stream(device).synchronize()  # the kernel runs in another queue

    def fields(self, what: int) -> dict[str, Any]:
        """The fields of InkRank that say where all this lies."""
        return {"what": what, "size": self.size, "small": self.small, "mend": self.mend, "exact": self.exact, "scale": self.scale, "bias": self.bias if what == GUESSES else None}


class Board:
    def __init__(self, lib: Library, small: Path, pack: Path, device: torch.device, cards: tuple[int, ...] = (0, 1, 2, 3), ld: int = s.HEAD_OUT) -> None:
        self.lib, self.device, self.cards = lib, device, cards
        self.quarter = {r: Quarter(lib, r, small, pack, device) for r in cards}
        self.queue = torch.cuda.Stream(device)
        self.round, self.how, self.now = card_bytes(256, device), card_bytes(256, device), card_bytes(3 * c.sizeof(Now), device)
        self.x = torch.zeros(s.ROWS, s.HIDDEN, dtype=torch.float16, device=device)
        self.scores = {r: torch.full((s.ROWS, ld), torch.nan, device=device) for r in cards}
        self.room = {r: card_bytes(lib.bytes("inkling2_rank_room_bytes"), device) for r in cards}

    def set(self, x: Tensor, how: Ways, pos: int, live: int = s.ROWS, prompt: bool = False, after: int = -1) -> None:
        """The rows, and how slot 1 chooses. At a prompt's end its settings are the chunk's, and those of the slot are spoiled."""
        with torch.cuda.stream(self.queue):
            self.x.zero_()
            self.x[: len(x)] = x.to(self.device, torch.float16)
            put(self.round, Round(step=1, slot=1, pos=pos, live=live, after=after))
            named = {n: getattr(how, n) for n in ("temperature", "top_p", "min_p", "top_k", "seed")}
            put(self.now[c.sizeof(Now) :], Now(temperature=9.0, top_p=1.0, seed=1) if prompt else Now(**named))
            put(self.how, how)

    def blank(self, r: int) -> None:
        """Not a number everywhere in the scores, in the kernel's own queue: queues do not wait for each other."""
        with torch.cuda.stream(self.queue):
            self.scores[r].fill_(torch.nan)

    def launch(self, r: int, what: int, margin: float | None = None, prompt: bool = False) -> None:
        """margin: None is the product's own."""
        self.lib.call("inkling2_rank", self.queue, self.lib.struct("InkRank", round=self.round, how=self.how if prompt else None, now=self.now, slots=3, card=r, ld=self.scores[r].shape[1], x=self.x,
                                                                   scores=self.scores[r], margin=MARGINS[what] if margin is None else margin, pad=0, room=self.room[r], **self.quarter[r].fields(what)))

    def entries(self, r: int) -> tuple[Tensor, Tensor, Tensor]:
        """After a verdict: each row's best score of card r, its token, its value."""
        with torch.cuda.stream(self.queue):
            w = self.room[r][: s.ROWS * 16].clone().view(torch.int32).reshape(s.ROWS, 4)
        self.queue.synchronize()  # whoever reads on does so in another queue
        return w[:, 0].contiguous().view(torch.float32), w[:, 1], w[:, 2].contiguous().view(torch.float32)
