# SPDX-License-Identifier: Apache-2.0
"""How much of a card a program of the reference takes, and how it waits on a crowded host."""
from __future__ import annotations

import ctypes

import torch

BLOCKING = 4  # CU_CTX_SCHED_BLOCKING_SYNC of cuda.h
DRIVER = 0.4  # GB a program holds beside its tensors
SMALL = 64 << 20  # bytes left for torch's separate pool of small tensors


def take(gigabytes: int) -> torch.device:
    """The card for at most this much memory (the whole program, as nvidia-smi shows it). To be called before anything
    else touches the card.

    The machines run more threads than they have processors. A thread that spins while the card works, and a pool of forty that spins beside it, use
    up the share this program gets, and then it stands still when the card is done: so it sleeps while it waits, and works alone."""
    if torch.cuda.is_initialized():
        raise RuntimeError("the card is in use by this program already")
    torch.set_num_threads(1)
    driver = ctypes.CDLL("libcuda.so.1")
    for what, code in (("cuInit", driver.cuInit(0)), ("cuDevicePrimaryCtxSetFlags", driver.cuDevicePrimaryCtxSetFlags_v2(0, BLOCKING))):
        if code:
            raise RuntimeError(f"{what} said {code}")
    torch.backends.cuda.matmul.allow_tf32 = False  # FP32 means FP32, in products and in the convolutions
    torch.backends.cudnn.allow_tf32 = False
    mine = int((gigabytes - DRIVER) * 10**9)
    torch.cuda.set_per_process_memory_fraction(mine / torch.cuda.get_device_properties(0).total_memory)
    torch.empty(mine - SMALL, dtype=torch.uint8, device="cuda")  # taken now and kept by torch: a neighbour that grows later cannot take it away
    torch.cuda.reset_peak_memory_stats()
    return torch.device("cuda", 0)
