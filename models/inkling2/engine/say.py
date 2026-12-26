# SPDX-License-Identifier: Apache-2.0
"""Writes the answer to a prompt: `python -m models.inkling2.engine.say "Explain in one sentence why the sky is usually blue." --longest 40`.

Greedy, one row a round, or up to eight with `--copy`: the drafts are then what followed the last two tokens where they stood before.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch

from models.inkling2 import shape as s
from models.inkling2.engine.build import Wanted
from models.inkling2.engine.tokens import Words
from models.inkling2.places import HF


def none(_tokens: list[int]) -> list[int]:
    return []


def copied(tokens: list[int]) -> list[int]:
    """What followed the last place where the last two tokens stood together."""
    for i in range(len(tokens) - 3, -1, -1):
        if tokens[i : i + 2] == tokens[-2:]:
            return tokens[i + 2 : i + 2 + s.ROWS - 1]
    return []


def main() -> int:
    ask = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ask.add_argument("prompt", help="the user's words, or @file")
    ask.add_argument("--words", type=Path, default=HF, help="folder with the tokenizer and the chat template")
    ask.add_argument("--effort", default="none", help="how long it may think: none, minimal, low, medium, high, xhigh, max")
    ask.add_argument("--longest", type=int, default=64)
    ask.add_argument("--copy", action="store_true")
    Wanted.options(ask)
    args = ask.parse_args()
    torch.set_grad_enabled(False)
    words = Words(args.words)
    prompt = words.chat([{"role": "user", "content": Path(args.prompt[1:]).read_text() if args.prompt.startswith("@") else args.prompt}], args.effort)
    room = len(prompt) + args.longest + 2 * s.CHUNKS[-1]
    cap = (room + s.CHUNKS[0] - 1) // s.CHUNKS[0] * s.CHUNKS[0]
    t0 = time.monotonic()
    engine = Wanted.of(args).engine(1, cap, max((n for n in s.CHUNKS if n <= len(prompt)), default=s.CHUNKS[-1]))
    print(f"[start {time.monotonic() - t0:.1f} s, prompt {len(prompt)} tokens]", file=sys.stderr, flush=True)
    chat = engine.start(0)
    t0 = time.monotonic()
    first = engine.read(chat, prompt)[0].ids[0]
    print(f"[read in {time.monotonic() - t0:.1f} s]", file=sys.stderr, flush=True)
    t0 = time.monotonic()
    answer = engine.answer(chat, first, args.longest, copied if args.copy else none)
    seconds = time.monotonic() - t0
    print(words.text(answer))
    print(f"[{len(answer)} tokens in {seconds:.1f} s; numbers: {answer}]", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
