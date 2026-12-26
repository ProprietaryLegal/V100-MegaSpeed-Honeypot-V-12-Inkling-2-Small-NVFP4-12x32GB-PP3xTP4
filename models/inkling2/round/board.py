# SPDX-License-Identifier: Apache-2.0
"""A board of four cards with a run of layers, and the state before a round of real rows put into it. The four may be one device."""
from __future__ import annotations

import ctypes as c
from collections import Counter
from collections.abc import Set
from pathlib import Path

import torch
from safetensors import safe_open

from models.inkling2 import shape as s
from models.inkling2.engine import writing
from models.inkling2.engine.bits import DenseBits
from models.inkling2.engine.cards import Card, Memory, Plan, reach  # noqa: F401  reach: for whoever has a board
from models.inkling2.engine.experts import AT_ONCE
from models.inkling2.engine.kernels import Experts, Faults, Key, exchanged, queue
from models.inkling2.engine.packs import Fetched, load_begin, load_dense
from models.inkling2.engine.slots import layer_slots, plan_slots, write
from models.inkling2.engine.steps import Launches
from models.inkling2.engine.weights import Begin
from models.inkling2.pack.load import Copy, load
from models.inkling2.round.scene import LayerScene, Scene
from models.inkling2.round.sparse import Plain, Sparse

EXPERT = s.ExpertPack().bytes // s.EXPERTS  # bytes, the same in the packs' order and the kernel's
NEVER = 0x7F7F7F7F  # a word that nobody has written (engine/cards.py, Memory)
BIG, BESIDE = 30 << 30, 4 << 30  # a card that is ours alone, not the 24 GB one we share; what stands beside the experts


class Board:
    """The buffers of a round, a slot of every layer and the dense weights on each card."""

    def __init__(self, pack: Path, layers: range, devices: tuple[torch.device, ...], places: int, slots: int = 1, eight: bool = False) -> None:
        """places: the longest conversation. Of the slots the last one is used. eight: the global layers' keys and values in 8 bits."""
        self.pack, self.layers, self.devices, self.places, self.slot = pack, layers, devices, places, slots - 1
        plan = Plan()
        writing.plan_round(plan)
        plan_slots(plan, layers, slots, places, eight)
        self.memories = [Memory(plan, d) for d in devices]
        rounds = [writing.round_of(m) for m in self.memories]
        mails = tuple(b.mail for b in rounds)
        fetched = {d: Fetched(pack, d) for d in dict.fromkeys(devices)}
        self.sites = [[writing.Site(Card(0, r, d), layer, load_dense(pack, layer, r, d), what_begins(pack, layer + 1, r, d), layer_slots(self.memories[r], layer), self.slot, None, rounds[r], mails, fetched[d])
                       for r, d in enumerate(devices)] for layer in layers]

    @property
    def rounds(self) -> list[writing.Round]:
        return [site.round for site in self.sites[0]]

    def put(self, scene: Scene, at: int, live: int, fresh: bool) -> None:
        """The state before a round of `live` rows from the window's row `at` on: what enters the first layer, and with `fresh` also what the slots hold, and no letter that nobody has read.
        Rows that are not live hold what no round writes, NaN."""
        first, rows = self.layers[0] - scene.run[0], slice(at, at + s.ROWS)
        if first and not fresh:
            raise ValueError("a run that begins inside a scene")
        for r, b in enumerate(self.rounds):
            to = b.head.device
            b.head.copy_(writing.head_of(self.slot, scene.pos + at, [0] * live))
            for buffer, true in ((b.partial, scene.partial[rows]), (b.blocks[: len(scene.blocks)].transpose(0, 1), scene.blocks[:, rows].transpose(0, 1)), (b.x[: len(scene.x)].transpose(0, 1), scene.x[:, rows].transpose(0, 1))):
                buffer.fill_(torch.nan)
                buffer[:live] = true[:live].to(to, buffer.dtype)
        if fresh:
            self.before(scene, at)
            for box in (box for b in self.rounds for box in (b.mail, b.part)):  # whoever ends with a half that sends leaves its letters lying, and a list that begins with an attention would add them up
                box.view(writing.BITS).fill_(writing.EMPTY)

    def before(self, scene: Scene, at: int) -> None:
        """Every layer's slot as the rounds before the window's row `at` have left it."""
        for here, sites in zip(scene.layers, self.sites):
            for r, site in enumerate(sites):
                slot_before(here, site.slot, r, scene.pos, at)

    def base(self) -> list[torch.Tensor]:
        return [m.base.clone() for m in self.memories]

    def restore(self, base: list[torch.Tensor]) -> None:
        for m, was in zip(self.memories, base):
            m.base.copy_(was, non_blocking=True)
        self.wait()

    def wait(self) -> None:
        for d in dict.fromkeys(self.devices):
            torch.cuda.synchronize(d)


def what_begins(pack: Path, layer: int, r: int, device: torch.device) -> Begin:
    """What the end of the layer before `layer` begins; before layer 48, the head, the last mix and norm."""
    if layer < s.LAYERS:
        return load_begin(pack, layer, r, device)
    with safe_open(pack / f"head.r{r}", "pt", device=str(device)) as f:
        return Begin(layer, f.get_tensor("output_query")[None], f.get_tensor("norm")[None], middle=None)


def slot_before(here: LayerScene, slot: writing.LayerSlot, r: int, pos: int, at: int) -> None:
    """One card's slot of a layer as the rounds before row `at` of the window have left it."""
    heads, device, true = slice(s.KEY_HEADS_CARD * r, s.KEY_HEADS_CARD * (r + 1)), slot.kv.device, here.truth
    others = torch.randint(here.kv.shape[2], (slot.places,), generator=torch.Generator().manual_seed(here.layer))
    write(slot.kv, torch.arange(slot.places, device=device), here.kv[:, heads][:, :, others].to(device))  # places that no row sees hold another conversation's keys: the attention may read them, but never NaN (attend.h)
    slot.clear()
    last = torch.arange(pos - (s.TAPS - 1), pos + at) % s.HISTORY
    slot.sum_history[:, last.to(device)] = torch.cat([here.sum_before, torch.stack([true["att_out"][:at], true["exp_out"][:at]]).half()], 1).to(device)
    raw = torch.cat([here.kv_before, torch.stack([true["k_raw"][:at], true["v_raw"][:at]], 1).half()])
    slot.kv_history[last.to(device)] = raw[:, :, heads].flatten(1).to(device)
    held = torch.cat([here.held, torch.arange(pos, pos + at)])
    kv = torch.cat([here.kv, torch.stack([true["k"][:at], true["v"][:at]]).transpose(1, 2).half()], 2)
    keep = slice(-slot.places, None)  # a ring holds the last ones
    write(slot.kv, (held % slot.places)[keep].to(device), kv[:, heads][:, :, keep].to(device))


def used(table: writing.Table) -> list[torch.Tensor]:
    """The words of a route table that mean something: behind the last group and the last route the kernel leaves whatever its memory held. None as long as no round
    has had a row."""
    n, live = int(table.groups), int((table.pick[:, 0] >= 0).sum())
    if n == NEVER:
        return []
    routes = int(table.first[n]) if n else 0
    return [table.expert[:n], table.first[: n + 1], table.route[:routes], table.weight[:routes], table.pick[:live]]


# The kernels


def kernels(board: Board, names: Set[str], libs: Path, faults: Faults, wanted: dict[int, list[int]] | None, bits: DenseBits | int = 16) -> Launches:
    """The kernels of `names` in the places of the plain launches. `wanted`: for each layer the experts that get memory (the others hold nonsense); None: all."""
    return exchanged(set(names), libs, [site for sites in board.sites for site in sites], experts(board, libs, faults, wanted) if "experts" in names else {}, faults, bits)


def experts(board: Board, libs: Path, faults: Faults, wanted: dict[int, list[int]] | None) -> dict[Key, torch.Tensor | int]:
    """Where the experts of every layer and card lie, in the kernel's order."""
    if wanted is None:
        return dict(all_experts(board.pack, board.layers, board.devices, libs, faults))
    e, flat = Experts(libs, faults), [site for sites in board.sites for site in sites]
    layers = Counter(site.card.device for site in flat)
    roomy = {d: torch.cuda.get_device_properties(d).total_memory > BIG and n * s.EXPERTS * EXPERT + BESIDE < torch.cuda.mem_get_info(d)[0] for d, n in layers.items()}
    return {(site.layer, site.card.r): some(e, site, wanted[site.layer], roomy[site.card.device]) for site in flat}


def all_experts(pack: Path, layers: range, devices: tuple[torch.device, ...], libs: Path, faults: Faults) -> dict[Key, torch.Tensor]:
    """All 384 of every layer, the files of the four cards side by side. While they are turned into the kernel's order a card needs room for one layer more, so a whole stage does this first."""
    size, e = s.ExpertPack().bytes, Experts(libs, faults)
    kept = {(layer, r): torch.empty(size, dtype=torch.uint8, device=d) for layer in layers for r, d in enumerate(devices)}
    print(load([Copy(pack / s.pack_name(layer, r, "experts"), room) for (layer, r), room in kept.items()]).text(), flush=True)
    for d in dict.fromkeys(devices):
        spare = torch.empty(size, dtype=torch.uint8, device=d)
        for room in (x for x in kept.values() if x.device == d):
            spare.copy_(room)
            e.reorder(spare, room)
        torch.cuda.synchronize(d)
        del spare
        with torch.cuda.device(d):
            torch.cuda.empty_cache()
    return kept


def some(e: Experts, site: writing.Site, ids: list[int], roomy: bool) -> int:
    """The address of 384 experts of which only `ids` are there; the others are full of 0x7f. roomy: the card has memory for all of them."""
    size, d = s.EXPERTS * EXPERT, site.card.device
    room = Plain(size, d) if roomy else Sparse(size, [(i * EXPERT, EXPERT) for i in ids], d)
    KEPT.append(room)
    for a in range(0, len(ids), AT_ONCE):
        blocks = site.weights.experts(site.layer, site.card.r, torch.tensor(ids[a : a + AT_ONCE]))
        for i, expert in enumerate(ids[a : a + AT_ONCE]):
            e.lib.call("inkling2_experts_prepare", queue(site), *(getattr(blocks, n)[i : i + 1] for n in s.ExpertPack().places()), 1, c.c_void_p(room.base + expert * EXPERT))
        torch.cuda.synchronize(site.card.device)
    return room.base


KEPT: list[Plain | Sparse] = []  # the picked experts' memory, until `forget`


def forget() -> None:
    """Gives the experts' memory back. No board made before it may run any more."""
    for one in KEPT:
        one.close()
    KEPT.clear()
