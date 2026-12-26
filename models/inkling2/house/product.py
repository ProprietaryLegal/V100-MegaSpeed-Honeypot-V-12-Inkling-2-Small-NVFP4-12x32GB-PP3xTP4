# SPDX-License-Identifier: Apache-2.0
"""What is decided before a card is asked for anything: which layers on which cards, how the conversations are kept, where the door is. One value, looked at whole and printed once; after it
nothing is chosen any more, only put up."""
from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from caching.inkling2_store.store import PAGE, Room, pages
from drafting.kernels.inkling2_draft.ending import two_steps
from models.inkling2 import shape as s
from models.inkling2.build import recipes
from models.inkling2.engine.bits import FORMS
from models.inkling2.engine.build import Wanted
from models.inkling2.engine.halves import BITS, reads
from models.inkling2.house import fits
from models.inkling2.house.core import Core
from models.inkling2.house.door import Door
from models.inkling2.memory import budget, seat
from models.inkling2.places import HF
from models.inkling2.run.plan import STAGES

PLACES = s.CHUNKS[0]  # a conversation's memory comes in multiples of so many tokens (engine/slots.py)
RUNNER = "libinkling2_run.so"
LARGEST = 1024  # rows of a chunk, unless another size is asked for: its work space stands beside a third of the model


@dataclass(frozen=True)
class Talks:
    seats: int  # conversations the cards have memory for
    at_once: int  # turns that are worked on at the same time
    longest: int  # tokens of a conversation, prompt and answer
    chunks: tuple[int, ...]  # sizes in which a text is read, the largest first
    patience: float  # seconds a round or a chunk may take before the runner gives up

    def __post_init__(self) -> None:
        if not 1 <= self.at_once <= self.seats or self.longest < 2 or self.patience <= 0 or not self.chunks or list(self.chunks) != [n for n in s.CHUNKS if n in self.chunks]:
            raise ValueError(f"no such talks: {self}")

    @property
    def cap(self) -> int:
        """Places of a conversation's memory: its last chunk is read at full size, and a round has rows behind the last token."""
        return -(-(self.longest + self.chunks[0]) // PLACES) * PLACES


def conversations(cut: s.Cut, drafter: bool, eight: bool) -> tuple[seat.Seat, ...]:
    """eight: keys and values of the global layers in 8 bits."""
    return tuple(seat.seat(cut.layers(i), drafter and i == len(cut.first) - 1, eight) for i in range(len(cut.first)))


@dataclass(frozen=True)
class Product:
    wanted: Wanted
    talks: Talks
    door: Door
    first_words: int  # tokens the model says to itself before the door opens; at most as many as the maker's test has
    loading: float  # seconds the weights may take
    recorded: bool  # every launch is one of our kernels and all of them stand in recorded graphs (recorded.py); otherwise the plain engine's launches, with kernels where they are named
    core: Core  # of the thread that decides
    kept: Room | None = None  # the store of kept chats: memory of the cards for conversations, and of the host for marks; None: a chat is remembered as long as nobody else needs its seat
    lists: bool = False  # recorded boards: what lies between two global layers of a round is one launch a card (engine/halves.py), of at most four rows; otherwise six launches a layer
    brief: int = 0  # recorded boards: a prompt of which at most so many tokens are new goes through them in rounds (run/README.md, Telling); 0: none does
    opened: frozenset[int] = frozenset()  # recorded boards: the stages whose dense matrices stay opened in FP16 for reading, beside those in fewer bits that a round reads

    def __post_init__(self) -> None:
        if len(self.wanted.cut.first) != STAGES:
            raise ValueError(f"the runner has {STAGES} stages, not {len(self.wanted.cut.first)}")
        if self.wanted.libs is None:
            raise ValueError("the folder with the libraries is missing: the runner stands there")
        if self.recorded and (not self.wanted.held or self.wanted.write or self.wanted.read or any(len(set(board)) != s.CARDS for board in self.wanted.cut.cards)):
            raise ValueError("recorded boards take held weights, four devices each, and all kernels: none is named")
        if self.lists and not (self.recorded and reads(self.wanted.bits, range(s.LAYERS))):
            raise ValueError(f"lists of layers are recorded, and read dense weights of {', '.join(map(str, BITS))} bits, not {self.wanted.bits}")
        if self.brief < 0 or (self.brief and not self.recorded):
            raise ValueError(f"prompts of at most {self.brief} new tokens in rounds: that wants recorded boards")
        if self.opened and not (self.recorded and self.opened <= set(range(STAGES))):
            raise ValueError(f"dense matrices stay opened on recorded boards 0 to {STAGES - 1}, not on {sorted(self.opened)}{'' if self.recorded else ' of launches one by one'}")
        if not self.wanted.bits.writes and (self.recorded or self.wanted.write & {"wide", "out"}):
            raise ValueError(f"the dense kernel of writing knows weights of {', '.join(map(str, FORMS))} bits, not {self.wanted.bits}")
        if self.kept and (self.kept.seats != self.talks.seats or min(self.kept.longest, self.lying.places(self.kept.rows)) < self.talks.longest + self.talks.chunks[0]):
            raise ValueError(f"the store has no room for one chat of {self.talks.longest} tokens and a chunk behind it: {self.kept}")
        if self.loading <= 0 or self.first_words < 1:
            raise ValueError(f"{self.loading} s for the weights, {self.first_words} first words")
        self._must_fit()

    @property
    def libs(self) -> Path:
        assert self.wanted.libs
        return self.wanted.libs

    @property
    def cap(self) -> int:
        """Places a conversation has addresses for."""
        return self.kept.longest if self.kept else self.talks.cap

    def conversations(self) -> tuple[seat.Seat, ...]:
        """What a card of each stage keeps of one; the drafter's keys and values only where it works."""
        return conversations(self.wanted.cut, self.recorded, self.wanted.far_bits == 8)

    @property
    def lying(self) -> seat.Rows:
        return seat.Rows.of(self.conversations())

    def chats(self) -> Counter[int]:
        """Bytes of the store of kept chats on every device: conversations, and the places for marks."""
        out = Counter[int]()
        for one, board in zip(self.conversations(), self.wanted.cut.cards) if self.kept else ():
            for device in board:
                assert self.kept
                out[device] += self.kept.rows * sum(line.piece for line in one.lines) + self.kept.seats * one.fixed_bytes + budget.MARKS * one.mark_bytes
        return out

    def _sizes(self) -> dict[str, int]:
        """Bytes of every file of the packs, by their own list."""
        return {name: file["bytes"] for name, file in json.loads((self.wanted.pack / "SUMS.json").read_text()).items()}

    def _packs(self) -> dict[int, dict[str, int]]:
        """The files of weights that every device holds, with their bytes, by its number; nothing where they are fetched when they are needed."""
        w, last = self.wanted, len(self.wanted.cut.first) - 1
        if not w.held:
            return {}
        sizes, out = self._sizes(), dict[int, dict[str, int]]()
        for stage, board in enumerate(w.cut.cards):
            for r, device in enumerate(board):
                files = [s.pack_name(layer, r, what) for layer in w.cut.layers(stage) for what in ("experts", "dense")]
                files += [f"embed.r{r}"] if stage == 0 else []
                files += [f"head.r{r}"] if stage == last else []
                out.setdefault(device, {}).update({name: sizes[name] for name in files})
        return out

    def weights(self) -> dict[int, int]:
        """Bytes of the packs on every device, by its number."""
        return {device: sum(files.values()) for device, files in self._packs().items()}

    def missing(self) -> list[str]:
        """What a start would look for and not find, or not find whole: known in a moment, and otherwise only after minutes of loading."""
        libraries = [recipe.file for recipe in recipes().values() if recipe.served] if self.recorded else [RUNNER]
        wanted = {name: size for files in self._packs().values() for name, size in files.items()}
        if self.recorded:
            wanted |= {name: self._sizes()[name] for name in (f"draft.r{r}" for r in range(s.CARDS))}
        there = {name: file.stat().st_size if (file := self.wanted.pack / name).exists() else 0 for name in wanted}
        return [str(self.libs / name) for name in libraries if not (self.libs / name).exists()] + [
            f"{self.wanted.pack / name} ({there[name]} of {size} bytes)" for name, size in sorted(wanted.items()) if there[name] != size]

    def _beside(self, stage: int, r: int, files: dict[str, int]) -> fits.Beside:
        """For launches one by one it is the least there can be: the engine's buffers."""
        layers, largest, last = self.wanted.cut.layers(stage), self.talks.chunks[0], len(self.wanted.cut.first) - 1
        if not self.recorded:
            return fits.Beside(fits.buffers(largest))
        dense = {layer: files[s.pack_name(layer, r, "dense")] for layer in layers}
        return fits.beside(layers, dense, self.wanted.bits, largest, self.talks.seats, self.lists, two_steps(self.wanted.pack), stage == 0, stage == last, stage in self.opened)

    def devices(self) -> dict[int, fits.Device]:
        """What this start will take of every device that holds weights."""
        boards, stages, process = self.wanted.cut.cards, self.conversations(), fits.PROCESS + (self.kept.ram * budget.PINNED if self.kept else 0)
        out = {}
        for device, files in self._packs().items():
            plays = [(i, r) for i, board in enumerate(boards) for r, d in enumerate(board) if d == device]
            chats = self.chats()[device] if self.kept else self.talks.seats * sum(stages[i].fixed_bytes + sum(line.upto(self.cap) for line in stages[i].lines) for i, _ in plays)
            row = sum(line.piece for i, _ in plays for line in stages[i].lines) if self.kept else 0
            out[device] = fits.Device(sum(files.values()), tuple(self._beside(i, r, files) for i, r in plays), chats, row, process)
        return out

    def _must_fit(self) -> None:
        """Looked at before anything is read: twelve cards and three minutes hang on it."""
        if not (devices := self.devices()):
            return
        number, d = min(devices.items(), key=lambda one: one[1].least)
        if d.least >= fits.LEAST:
            return
        would = ""
        if self.kept:
            rows = self.kept.rows + min((one.least - fits.LEAST) // one.row for one in devices.values() if one.row)
            would = f"; --rows {rows} would fit" if rows >= self.lying.under(self.talks.longest + self.talks.chunks[0]) else "; no number of --rows would"
        raise ValueError(f"device {number} would have {d.least / 1e9:.2f} GB left, {fits.LEAST / 1e9:.2f} is the least: of {budget.CARD / 1e9:.2f} its packs take {d.packs / 1e9:.2f}, buffers, work rooms and what "
                         f"the kernels keep {d.standing / 1e9:.2f}, conversations {d.chats / 1e9:.2f}, the process {d.process / 1e9:.2f}{would}")

    def free(self) -> str:
        """What will be left on every device, in GB."""
        return " ".join(f"{d.left / 1e9:.2f}" for _, d in sorted(self.devices().items()))

    def _memory(self, kept: Room) -> str:
        host, cards = PAGE * pages(self.conversations(), kept.ram), self.lying.places(kept.rows)
        return (f"kept chats: {kept.ram} GiB of host memory for {host:,} tokens; the cards have room for {cards:,}, at most {max(self.chats().values()) / 1e9:.2f} GB a device"
                + ("; TOO LITTLE ON THE HOST: what is there is a copy of what the cards have, so a chat that has to leave them is read again" if host < cards else ""))

    def text(self) -> str:
        w, t, d = self.wanted, self.talks, self.door
        layers = ", ".join(f"{a} to {b - 1} on {','.join(map(str, cards))}" for a, b, cards in zip(w.cut.first, (*w.cut.first[1:], w.cut.last), w.cut.cards))
        bytes_ = self.weights()
        kernels = ["all of them, in recorded graphs" + (", a round's local layers in lists" if self.lists else "")] if self.recorded else [f"{when}: {' '.join(sorted(names)) or 'none'}" for when, names in (("writing", w.write), ("reading", w.read))]
        return "\n".join((
            f"plan: layers {layers} (devices as this process sees them){'' if w.cut.last == s.LAYERS else '; A CUT-DOWN MODEL, its words mean nothing'}",
            f"plan: weights from {w.pack}, " + (f"held, at most {max(bytes_.values()) / 1e9:.1f} GB a device" if bytes_ else "fetched when they are needed"),
            f"plan: our kernels in {self.libs}: {'; '.join(kernels)}; dense weights in {w.bits}, keys and values of the global layers in {w.far_bits} bits"
            + ("; the head asked in two steps" if self.recorded and two_steps(w.pack) else "")
            + (f"; the dense ones of stage {', '.join(map(str, sorted(self.opened)))} stay opened for reading" if self.opened else ""),
            f"plan: {t.seats} conversations of {t.longest} tokens, {t.at_once} turns at once, read in chunks of {', '.join(map(str, t.chunks))}; a round or a chunk has {t.patience:.0f} s"
            + (f"; at most {self.brief} new ones go in rounds" if self.brief else ""),
            f"plan: {self._memory(self.kept) if self.kept else 'no store of kept chats: one is remembered as long as nobody else needs its seat'}",
            *((f"plan: GB free on each device when everything stands, reckoned for V100s{'' if self.recorded else ', at most'}: {self.free()}",) if bytes_ else ()),
            f"plan: the thread that decides stays on processor {self.core.decides}; nothing else of ours runs there"
            + (f" or on its other half {', '.join(map(str, sorted(self.core.empty)))}" if self.core.empty else ""),
            f"plan: door http://{d.host}:{d.port} for {' = '.join((d.name, *d.also))}, open after {self.first_words} first words; at the end {d.last_words:.0f} s for open answers",
        ))

    @classmethod
    def options(cls, ask: argparse.ArgumentParser) -> None:
        ask.add_argument("--port", type=int, default=18046)
        ask.add_argument("--host", default="127.0.0.1")
        ask.add_argument("--desk", type=Path, required=True, help="the socket between engine and web server, on a drive of this machine")
        ask.add_argument("--name", default="inkling-2-small", help="what the model is called")
        ask.add_argument("--also", action="append", default=[], help="another name it answers to; may be given again")
        ask.add_argument("--last-words", type=float, default=10.0, help="seconds open answers may take when the end is asked for")
        ask.add_argument("--seats", type=int, default=4, help="conversations the cards have memory for")
        ask.add_argument("--at-once", type=int, default=3, help="turns worked on at the same time")
        ask.add_argument("--longest", type=int, default=2 * PLACES - LARGEST, help="tokens of a conversation, prompt and answer")
        ask.add_argument("--largest", type=int, default=LARGEST, choices=s.CHUNKS, help="the largest chunk")
        ask.add_argument("--patience", type=float, default=30.0, help="seconds a round or a chunk may take")
        ask.add_argument("--first-words", type=int, default=8, help="tokens the model says to itself before the door opens")
        ask.add_argument("--loading", type=float, default=900.0, help="seconds the weights may take")
        ask.add_argument("--kept", type=int, default=0, metavar="GIB", help="host memory for the store of kept chats, pinned, for all cards together; 0: no store")
        ask.add_argument("--rows", type=int, help="card memory for conversations, in rows of 16,384 tokens, of 29,120 with --far-bits 8 (default: the longest chat, and one for each other seat)")
        ask.add_argument("--core", type=int, help="processor of the thread that decides, which gets the core for itself (default: the last one this process may use)")
        ask.add_argument("--recorded", action="store_true", help="all launches are our kernels, in recorded graphs: the product as it is meant to run")
        ask.add_argument("--lists", action="store_true", help="with --recorded: the layers of a round between two global ones are one launch a card, in the place of six a layer")
        ask.add_argument("--opened", type=int, nargs="*", default=[], metavar="STAGE", help="with --recorded: boards (0, 1, 2) whose dense matrices stay opened for reading, 50 MB a layer and card")
        ask.add_argument("--brief", type=int, default=0, metavar="TOKENS", help="with --recorded: a prompt with at most so many new tokens goes through the boards in rounds of writing; 0: none does")
        Wanted.options(ask)

    @classmethod
    def of(cls, a: argparse.Namespace) -> Product:
        door = Door(a.desk.resolve(), a.host, a.port, HF, a.name, tuple(a.also), a.last_words)
        talks = Talks(a.seats, a.at_once, a.longest, tuple(n for n in s.CHUNKS if n <= a.largest), a.patience)
        wanted = Wanted.of(a)
        lying, most = seat.Rows.of(conversations(wanted.cut, a.recorded, wanted.far_bits == 8)), a.longest + a.largest
        kept = Room(a.seats, a.rows or lying.under(most) + a.seats - 1, a.kept, lying.longest(most)) if a.kept else None
        return cls(wanted, talks, door, a.first_words, a.loading, a.recorded, Core.of(frozenset(os.sched_getaffinity(0)), a.core), kept, a.lists, a.brief, frozenset(a.opened))
