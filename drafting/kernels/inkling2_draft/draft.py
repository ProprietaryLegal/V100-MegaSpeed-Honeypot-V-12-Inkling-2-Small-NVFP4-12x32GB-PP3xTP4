# SPDX-License-Identifier: Apache-2.0
"""The library beside this file as Python sees it: its structs, and a board whose four cards are four sets of buffers and four queues on one card."""
from __future__ import annotations

import ctypes
from ctypes import c_float, c_int32, c_int64, c_uint32, c_uint64, c_void_p
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType

import torch
from safetensors import safe_open
from torch import Tensor

from drafting.kernels.inkling2_draft.kept import kept_rows
from models.inkling2 import shape as s

MIXES, STORE_ROWS, GUESSES = 6, 8, s.ROWS - 1
ENDS_HERE, YOUR_OWN = -1, -2
LIMIT = 4_000_000_000  # clock ticks a wait may last in a test: seconds, the test card is shared


class Round(ctypes.Structure):
    _fields_ = [("step", c_uint32), ("slot", c_int32), ("pos", c_int32), ("live", c_int32), ("token", c_int32 * 8), ("chain", c_int32), ("first", c_int32), ("after", c_int32), ("hosted", c_int32)]


class Ways(ctypes.Structure):
    _fields_ = [("temperature", c_float), ("top_p", c_float), ("min_p", c_float), ("top_k", c_int32), ("seed", c_uint64), ("pad", c_uint64)]


class Now(ctypes.Structure):
    _fields_ = [("chain", c_uint32), ("pos", c_int32), ("certain", c_int32), ("count", c_int32), ("guess", c_int32 * 8), ("temperature", c_float), ("top_p", c_float), ("min_p", c_float),
                ("top_k", c_int32), ("seed", c_uint64), ("base", c_int32), ("pad", c_int32)]


class Draft(ctypes.Structure):
    _fields_ = [("enter", Round), ("block", Round), ("from_", c_int32), ("count", c_int32), ("last", c_int32), ("pad", c_int32)]


class Verdict(ctypes.Structure):
    _fields_ = [("step", c_uint32), ("slot", c_int32), ("chain", c_int32), ("rows", c_int32), ("token", c_int32 * 8), ("certain", c_int32), ("pad", c_int32 * 3)]


class VerdictArgs(ctypes.Structure):
    _fields_ = [("round", c_void_p), ("how", c_void_p), ("now", c_void_p), ("slots", c_int32), ("card", c_int32), ("logits", c_void_p), ("feature", c_void_p), ("shares", c_void_p),
                ("norm", c_void_p * 6), ("store", c_void_p), ("store_bytes", c_int64), ("draft", c_void_p), ("answers", c_void_p), ("ring", c_int32), ("pad", c_int32), ("box", c_void_p * 4),
                ("room", c_void_p), ("status", c_void_p), ("limit", c_int64), ("ranked", c_void_p), ("wish", c_void_p)]


class StepsArgs(ctypes.Structure):
    _fields_ = [("draft", c_void_p), ("now", c_void_p), ("given", c_void_p), ("bias", c_void_p), ("step", c_void_p), ("w1", c_void_p), ("fold", c_void_p), ("fold_scale", c_void_p),
                ("fold_bias", c_void_p), ("blocks", c_void_p), ("card", c_int32), ("played", c_int32), ("box", c_void_p * 4), ("room", c_void_p), ("status", c_void_p), ("limit", c_int64)]


class Block(ctypes.Structure):
    _fields_ = [("chain", c_uint32), ("pos", c_int32), ("slot", c_int32), ("count", c_int32), ("token", c_int32 * 8), ("sure", c_float * 8)]


class Wish(ctypes.Structure):
    _fields_ = [("chain", c_uint32), ("last", c_int32)]


GIVEN = 51808  # columns of the multiply before the steps
SAID = 16 * 1024  # bytes of what one card says in an exchange (wire.cuh: Box.word)


class GaveUp(RuntimeError):
    """A launch waited in vain, or no token was a number."""


class Library:
    def __init__(self, path: Path) -> None:
        self.c = ctypes.CDLL(str(path))
        for name in ("inkling2_box_bytes", "inkling2_verdict_room_bytes", "inkling2_draft_steps_room_bytes"):
            getattr(self.c, name).restype = c_int64

    def launch(self, name: str, args: ctypes.Structure, queue: torch.cuda.Stream) -> None:
        with torch.cuda.device(queue.device):
            code = getattr(self.c, name)(ctypes.byref(args), c_void_p(queue.cuda_stream))
        if code:
            raise RuntimeError(f"{name}: CUDA error {code}")


def card_bytes(n: int, device: torch.device, fill: int = 0) -> Tensor:
    """n bytes of card memory on a multiple of 256."""
    raw = torch.empty(n + 256, dtype=torch.uint8, device=device)
    at = -raw.data_ptr() % 256
    return raw[at : at + n].fill_(fill)


def put(to: Tensor, value: ctypes.Structure) -> None:
    to[: ctypes.sizeof(value)].copy_(torch.frombuffer(bytearray(bytes(value)), dtype=torch.uint8))


def get(kind: type[ctypes.Structure], of: Tensor, at: int = 0) -> ctypes.Structure:
    n = ctypes.sizeof(kind)
    return kind.from_buffer_copy(of[at * n : (at + 1) * n].cpu().numpy().tobytes())


def plain(value: ctypes.Structure) -> dict:
    """A struct as a dict that can be compared and read."""
    out = {}
    for name, *_ in value._fields_:
        v = getattr(value, name)
        if name != "pad":
            out[name] = plain(v) if isinstance(v, ctypes.Structure) else list(v) if isinstance(v, ctypes.Array) else v
    return out


class VerdictBoard:
    """What the verdict needs, for each of the four cards; they may all be the same device. The features and the constants are the same for all four."""

    def __init__(self, lib: Library, slots: int, shares: Tensor, norms: Tensor, devices: tuple[torch.device, ...], ring: int = 64) -> None:
        self.lib, self.slots, self.devices, self.ring = lib, slots, devices, ring
        self.queues = [torch.cuda.Stream(d) for d in devices]
        self.round, self.how, self.draft, self.status = ([card_bytes(256, d) for d in devices] for _ in range(4))
        self.now = [card_bytes(slots * ctypes.sizeof(Now), d) for d in devices]
        self.box = [card_bytes(lib.c.inkling2_box_bytes(), d) for d in devices]
        self.room = [card_bytes(lib.c.inkling2_verdict_room_bytes(), d) for d in devices]
        self.logits = [torch.zeros(s.ROWS, s.HEAD_OUT, device=d) for d in devices]
        self.ranked: list[Tensor] | None = None  # a room of inkling2_rank a card, when the head comes in two steps
        self.feature = [torch.zeros(len(s.FEATURE_LAYERS), s.ROWS, s.HIDDEN, dtype=torch.float16, device=d) for d in devices]
        self.store = [torch.zeros(slots, MIXES, STORE_ROWS, s.HIDDEN, dtype=torch.float16, device=d) for d in devices]
        self.shares, self.norms = [shares.to(d) for d in devices], [norms.to(d) for d in devices]
        self.answers = torch.zeros(ring * ctypes.sizeof(Verdict), dtype=torch.uint8).pin_memory()
        self.wish = torch.zeros(slots * ctypes.sizeof(Wish), dtype=torch.uint8).pin_memory()

    def args(self, card: int, prompt: bool, limit: int) -> VerdictArgs:
        a = VerdictArgs(round=self.round[card].data_ptr(), how=self.how[card].data_ptr() if prompt else None, now=self.now[card].data_ptr(), slots=self.slots, card=card,
                        logits=self.logits[card].data_ptr(), feature=self.feature[card].data_ptr(), shares=self.shares[card].data_ptr(), store=self.store[card].data_ptr(),
                        store_bytes=MIXES * STORE_ROWS * s.HIDDEN * 2, draft=self.draft[card].data_ptr(), answers=self.answers.data_ptr() if card == 0 else None, ring=self.ring,
                        room=self.room[card].data_ptr(), status=self.status[card].data_ptr(), limit=limit, ranked=self.ranked[card].data_ptr() if self.ranked else None,
                        wish=self.wish.data_ptr() if card == 0 else None)
        for i in range(MIXES):
            a.norm[i] = self.norms[card][i].data_ptr()
        for c in range(s.CARDS):
            a.box[c] = self.box[c].data_ptr()
        return a

    def answer(self, step: int) -> Verdict:
        n = ctypes.sizeof(Verdict)
        at = step % self.ring
        return Verdict.from_buffer_copy(self.answers[at * n : (at + 1) * n].numpy().tobytes())


LAYERS = 5


@dataclass
class Standing:
    """Where a block stands: the certain token and its place, and how many rows before it still wait in the store."""

    pos: int
    token: int
    count: int
    under_way: tuple[int, ...] = ()  # of a further block of a chain that lives: the guesses that stand already


class StepsBoard:
    """What stands behind the drafter's layers, on four sets of buffers and four queues of one card: the head and the rows' part of the recurrent step (one multiply here), then the seven steps.
    `dense` is the dense kernel's Python side (its Library and Matrix)."""

    def __init__(self, lib: Library, dense: ModuleType, multiply: object, pack: Path, device: torch.device, bits: int = 16) -> None:
        self.lib, self.device, cards = lib, device, range(s.CARDS)
        self.queues = [torch.cuda.Stream(device) for _ in cards]
        self.draft, self.status = ([card_bytes(256, device) for _ in cards] for _ in range(2))
        self.now = [card_bytes(ctypes.sizeof(Now), device) for _ in cards]
        self.box = [card_bytes(lib.c.inkling2_box_bytes(), device) for _ in cards]
        self.room = [card_bytes(lib.c.inkling2_draft_steps_room_bytes(), device) for _ in cards]
        self.blocks = torch.zeros(ctypes.sizeof(Block), dtype=torch.uint8).pin_memory()
        self.given, self.head, self.weights = [], [], []
        src = torch.empty(s.HEAD_ROWS + 2 * 768, s.HIDDEN, dtype=torch.float16, device=device)
        for c in cards:
            with safe_open(pack / f"draft.r{c}", "pt") as f, safe_open(pack / f"head.r{c}", "pt") as h:
                get = lambda name: f.get_tensor(name).to(device).contiguous()
                src[: s.HEAD_ROWS].copy_(h.get_tensor("head"))
                src[s.HEAD_ROWS :].copy_(torch.cat(get("rnn_given").split(s.HIDDEN, 1)))
                self.head.append(dense.Matrix.of(multiply, src, (s.HEAD_ROWS, 768, 768), bits))
                fold, fold_scale = kept_rows(get("fold"))
                self.weights.append({"bias": get("rnn_bias"), "step": get("rnn_step"), "w1": self.weights[0]["w1"] if c else get("w1"), "fold": fold, "fold_scale": fold_scale, "fold_bias": get("fold_bias")})
            self.given.append(torch.zeros(8, GIVEN, device=device))

    def order(self, at: Standing, chain: int) -> None:
        r = Round(step=1, slot=0, pos=at.pos, live=8, chain=chain, first=len(at.under_way), after=ENDS_HERE)
        r.token[: 1 + len(at.under_way)] = [at.token, *at.under_way]
        todo = Draft(enter=Round(step=1, live=8), block=r, from_=at.pos - at.count, count=at.count, last=at.count - 1)
        for c in range(s.CARDS):
            put(self.draft[c], todo)
            put(self.now[c], Now(chain=chain, pos=at.pos, certain=at.token, base=at.pos))

    def run(self, blocks: list[Standing], rows: Tensor, before: Tensor, alone: bool = False) -> tuple[list[Block], list[list[dict]]]:
        """The guesses of every block and what each card notes. `rows` FP16 [blocks][8][4608]: a block's behind the last norm; `before` FP16 [blocks][4608]: the Markov head's mix of the row before the
        certain token. alone: one card in the form of a board, a unit for each of its 66 blocks of threads. Its neighbours are the card itself: what it tells one of them comes back under that one's number
        (replay.py). So the guesses mean nothing, but every build has to make the same ones."""
        answers, notes = [], []
        for n, b in enumerate(blocks):
            self.order(b, 1000 + n)
            x, rnn = rows[n].to(self.device).contiguous(), torch.zeros(8, s.HIDDEN, dtype=torch.float16, device=self.device)
            rnn[0] = before[n]
            torch.cuda.synchronize(self.device)  # what the tests put there goes through a queue of its own
            for c, m in enumerate(self.head):
                with torch.cuda.stream(self.queues[c]):
                    m.multiply(m.args((x, x, rnn), self.given[c], card=c, boxes=()))
            for q in self.queues:  # four cards share the units of one here: nothing waits for another card before that one has ended
                q.synchronize()
            for c, w in enumerate(self.weights[:1] if alone else self.weights):
                a = StepsArgs(draft=self.draft[c].data_ptr(), now=self.now[c].data_ptr(), given=self.given[c].data_ptr(), **{k: v.data_ptr() for k, v in w.items()},
                              blocks=self.blocks.data_ptr() if c == 0 else None, card=c, played=int(not alone), room=self.room[c].data_ptr(), status=self.status[c].data_ptr(), limit=LIMIT)
                for r in range(s.CARDS):
                    a.box[r] = self.box[0].data_ptr() + r * SAID if alone else self.box[r].data_ptr()
                self.lib.launch("inkling2_draft_steps", a, self.queues[c])
            for q in self.queues:
                q.synchronize()
            if any(got := [int(z[:4].view(torch.int32)[0]) & 0xFFFFFFFF for z in self.status]):
                raise GaveUp(f"block {n}: a card gave up: {[hex(g) for g in got]}")
            answers.append(Block.from_buffer_copy(self.blocks.numpy().tobytes()))
            notes.append([plain(get(Now, x)) for x in self.now])
        return answers, notes
