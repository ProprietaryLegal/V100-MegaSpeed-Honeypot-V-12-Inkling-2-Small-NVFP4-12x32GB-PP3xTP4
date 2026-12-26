# SPDX-License-Identifier: Apache-2.0
"""What it brings to ask for the next launch's bytes while the launch before it leaves the card's memory idle: a neighbour that empties the caches, a pause of some microseconds
(with and without asking), then a launch that reads.

    python ahead.py LIBRARY STANDIN CASES LAYER [--pause 4.0]
"""
from __future__ import annotations

import argparse
import ctypes
from pathlib import Path

import torch
from bench import EXPERTS, PACKS, Bench, Case, Library, Pack
from clock import milliseconds

LAUNCHES = 48


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("library", type=Path), p.add_argument("standin", type=Path), p.add_argument("cases", type=Path), p.add_argument("layer", type=int)
    p.add_argument("--pause", type=float, nargs="*", default=[2.0, 4.0, 8.0]), p.add_argument("--mhz", type=int, default=1380), p.add_argument("--copies", type=int, default=16)
    o = p.parse_args()
    device, library, other = torch.device("cuda"), Library(o.library), ctypes.CDLL(str(o.standin))
    other.standin_sweep.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_void_p, ctypes.c_void_p]
    other.standin_pause.argtypes = [ctypes.c_int64, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int32, ctypes.c_void_p]
    size = EXPERTS * library.expert_bytes
    memory = torch.empty(o.copies * size, dtype=torch.uint8, device=device)
    pack = Pack.load(library, PACKS, o.layer, 0, device, memory[:size], only_time=True)
    routers = torch.stack([pack.router] * LAUNCHES)
    b, nothing = Bench(library, device), torch.zeros(4, dtype=torch.int32, device=device)
    case = Case.load(o.cases / f"L{o.layer:02d}.pt", device)

    def stream() -> int:
        return torch.cuda.current_stream().cuda_stream

    def sweep(i: int, size: int, salt: int = 0) -> None:
        at = ((i + salt) * 997 % 1000) * (memory.numel() - size) // 1000 // 4096 * 4096
        library.sure(other.standin_sweep(memory.data_ptr() + at, size, nothing.data_ptr(), stream()))

    def pause(us: float, at: int, bytes_: int, how: int = 0) -> None:
        library.sure(other.standin_pause(int(us * o.mhz), at, bytes_, how, stream()))

    def run(body) -> float:
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            for i in range(LAUNCHES):
                body(i)
        return milliseconds(g, 11) * 1e3 / LAUNCHES

    def experts(i: int) -> None:
        a = b.args(pack)
        a.router, a.experts = routers[i].data_ptr(), memory.data_ptr() + (i % o.copies) * size
        library.run(a)

    print(f"{torch.cuda.get_device_name()}; us a launch, a neighbour of 16 MB before each; asked: the router's 3.54 MB, or the first MB of a matrix of 35 MB", flush=True)
    for live in (1, 3):
        b.fill(case.x_m[:live])
        for us in o.pause:
            t = []
            for bytes_, how in ((0, 0), (pack.router.numel() * 2, 0), (pack.router.numel() * 2, 1)):
                def body(i: int) -> None:
                    sweep(i, 16 << 20), pause(us, routers[i].data_ptr(), bytes_, how), experts(i)
                t.append(run(body))
            print(f"experts, live {live}, pause {us} us: nothing asked {t[0]:.1f}, with the prefetch instruction {t[1]:.1f}, with loads {t[2]:.1f}", flush=True)
    for us in o.pause:
        t = []
        for mb in (0, 2, 3, 4, 5, 6):
            def body(i: int) -> None:
                at = ((i * 997 + 500) % 1000) * (memory.numel() - (35 << 20)) // 1000 // 4096 * 4096
                sweep(i, 16 << 20)
                pause(us, memory.data_ptr() + at, mb << 20)
                library.sure(other.standin_sweep(memory.data_ptr() + at, 35 << 20, nothing.data_ptr(), stream()))
            t.append(run(body))
        print(f"35 MB in a row, pause {us} us: " + ", ".join(f"{mb} MB asked {x:.1f}" for mb, x in zip((0, 2, 3, 4, 5, 6), t)), flush=True)


if __name__ == "__main__":
    main()
