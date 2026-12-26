# SPDX-License-Identifier: Apache-2.0
"""Inkling 2 Small, from the first card to the open door, and down again.

    python -m models.inkling2.house --desk "$INK/run/desk" --cards 0,1,2,3/4,5,6,7/8,9,10,11 --held --libs $LIBS --write-kernels ... --read-kernels ...

scripts/start.sh uses devices in the order supplied by the operator. What it is going to do it says once, before a card is asked for anything. The way
up is a list of steps, each with a limit; the door opens after the model has said the beginning of the maker's test to itself, right word by word. SIGTERM or SIGINT ends it: on the
way up at once, later through the web server, which lets the open answers end. `kill -USR1` shows where every thread stands.

    0   asked to end, and every answer had come to its own end        3   something hung: the log says what, and where every thread stood
    4   the same, but some answers were cut off at the limit          1   a fault: the log's last lines say on which stage, card and round
"""
from __future__ import annotations

import argparse
import os

import torch

from models.inkling2.house.product import Product
from models.inkling2.house.run import run
from models.inkling2.house.start import boards, weights

QUEUES = 32  # hardware queues a card: with fewer than it has streams, a graph that waits for the host would hold up another stream's work (READ, CUDA's own manual)


def main() -> int:
    ask = argparse.ArgumentParser(prog="python -m models.inkling2.house", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    Product.options(ask)
    ask.add_argument("--dry", action="store_true", help="say the plan and what is missing for it, and leave: no card is asked for anything")
    args = ask.parse_args()
    try:
        product = Product.of(args)
    except ValueError as why:
        ask.error(str(why))
    print(product.text(), flush=True)
    if args.dry:
        print("\n".join(f"not there, or not whole: {file}" for file in product.missing()) or "every file of it is there", flush=True)
        return 1 if product.missing() else 0
    product.core.set_aside()
    os.environ["CUDA_DEVICE_MAX_CONNECTIONS"] = str(QUEUES)  # read once, when the first card is touched
    torch.set_grad_enabled(False)
    return run(product.door, lambda order: boards(product, weights(product, order)))


if __name__ == "__main__":
    raise SystemExit(main())
