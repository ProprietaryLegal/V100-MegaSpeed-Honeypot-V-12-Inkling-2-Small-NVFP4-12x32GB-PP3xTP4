# SPDX-License-Identifier: Apache-2.0
"""Chunks of random bytes from one card to another through read_hop.cpp, every one compared. For the test and the timing."""
from __future__ import annotations

from pathlib import Path

import torch
from read_hop import Hop

MIB = 1 << 20
SIZES = (3 * MIB, 5 * MIB + 7 * 256, 0, 256, 9 * MIB)  # of a chunk's messages: whole pieces, an odd rest, nothing, less than a piece, more than the ring
PIECE, RING = MIB, 4 * MIB


def slow(stream: torch.cuda.Stream, times: int) -> None:
    with torch.cuda.stream(stream):
        a = torch.full((2048, 2048), 1e-3, device=stream.device)
        for _ in range(times):
            a = (a @ a).clamp(max=1e-3)


def content(chunk: int, message: int, size: int, device: torch.device) -> torch.Tensor:
    return torch.randint(-(2**31), 2**31 - 1, (size // 4,), dtype=torch.int32, device=device, generator=torch.Generator(device).manual_seed(100 * chunk + message))


def travel(lib: Path, source: torch.device, target: torch.device, *, direct: bool, chunks: int, late: str) -> list[str]:
    """`chunks` chunks through one set of buffers on each side. late: which card has other work to do before every chunk."""
    places = [sum(SIZES[:i]) for i in range(len(SIZES))]
    landing = torch.zeros(sum(SIZES) // 4, dtype=torch.int32, device=target)
    hop = Hop(lib, source, landing, len(SIZES), PIECE, 0 if direct else RING)
    sender, receiver = torch.cuda.Stream(source), torch.cuda.Stream(target)
    want = [torch.cat([content(c, m, n, target) for m, n in enumerate(SIZES)]) for c in range(chunks)]
    makes = [[content(c, m, n, source) for m, n in enumerate(SIZES)] for c in range(chunks)]
    states = [torch.zeros(n // 4, dtype=torch.int32, device=source) for n in SIZES]
    got = [torch.zeros_like(landing) for _ in range(chunks)]
    torch.cuda.synchronize(source), torch.cuda.synchronize(target)
    for c in range(chunks):
        hop.left(sender)  # the last chunk's bytes may be written over now
        for m, state in enumerate(states):
            if late == "sender":
                slow(sender, 4)
            with torch.cuda.stream(sender):
                state.copy_(makes[c][m])
            hop.send(state, places[m], sender)
        if late == "receiver":
            slow(receiver, 20)
        hop.landed(c, receiver)
        with torch.cuda.stream(receiver):
            got[c].copy_(landing)
        hop.emptied(c, receiver)
    sender.synchronize(), receiver.synchronize()
    hop.close()
    return [f"chunk {c}: {int((a != b).sum())} of {a.numel()} words wrong" for c, (a, b) in enumerate(zip(got, want, strict=True)) if not torch.equal(a, b)]
