# SPDX-License-Identifier: Apache-2.0
"""The first talk: the whole product over a few real layers. It is put up as it will be for all layers, a client in a process of its own asks over HTTP (client.py), then it is taken down,
and every word the client got is looked up: the plain engine reads each text afresh and says which token it would have written at each place.

    python -m models.inkling2.house.first_talk OUT --desk OUT/desk --stages 0 1 2 --last 3 --cards 0 --held --libs $LIBS [--tokens 24] [--write-kernels ...]

Different ways round differently, so two tokens of nearly equal standing may change places: allowed only where they lie closer together than twice what two ways of the plain engine lie apart.
Exit 0: every word right, and a clean end. 2: the two ways lie so far apart that nothing can be judged by them. `--part talk` leaves the looking up to a run of its own, `--part words` with the same OUT, which keeps the clients' answers.
`--look-with`: kernels of ours in the looking up. Recorded boards are looked up with the experts' one of reading unless something else is said: plain torch takes 15 s for a chunk of six layers. The
product reads with it too, so a fault of that kernel shows only where a chunk is held against rounds of plain torch, before the first text.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shlex
import signal
import subprocess
import sys
import threading
import time
import urllib.error
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import torch

from models.inkling2 import shape as s
from models.inkling2.engine.engine import Engine, Rows, chunks_for
from models.inkling2.engine.exchange import exchange
from models.inkling2.engine.packs import Held
from models.inkling2.engine.ways import apart, by_rounds
from models.inkling2.house.__main__ import QUEUES
from models.inkling2.house.client import Client, Told
from models.inkling2.house.order import Order, say
from models.inkling2.house.plain import behind_chunk, devices_of, logits
from models.inkling2.house.product import Product
from models.inkling2.house.run import Stages, run
from models.inkling2.house.start import Made, boards, weights
from models.inkling2.places import GOLDEN
from models.inkling2.sampling import choose_on_cards, noise
from models.inkling2.talk import Sampling


APART = 0.05  # logits, in the median row: two ways of the plain engine that lie further apart are not both right (main; right ones lay 0.0014 apart over 6 layers and 0.013 over 14, wrong ones 0.36 to 0.58)


def client_beside(url: str, text: Path, out: Path, sizes: list[str], codes: list[int], load: Sequence[str] = ()) -> None:
    """Asks once the product is healthy, then asks for its end, as a signal from outside would. load: words for house/load.py, which comes behind the talk."""
    client = Client(url)
    while True:
        try:
            client.get("/health")
            break
        except (urllib.error.URLError, ConnectionError):
            time.sleep(0.2)
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
    code = subprocess.run([sys.executable, "-m", "models.inkling2.house.client", url, str(text), str(out), *sizes], env=env).returncode
    if load and not code:
        code = subprocess.run([sys.executable, "-m", "models.inkling2.house.load", url, *load, "--save", str(out.with_name("bench")), "--engine", str(os.getpid())], env=env).returncode
    codes.append(code)
    os.kill(os.getpid(), signal.SIGTERM)


# ---- looking the words up


@dataclass(frozen=True)
class Other:
    """A word the plain engine would not have written."""

    place: int
    written: int
    wanted: int
    gap: float  # how far the written one stands behind the wanted one: logits over the temperature, noise included


def looked_up(engine: Engine, told: Told, sizes: tuple[int, ...]) -> list[Other]:
    how, others = Sampling(told.temperature, 1.0, 0, 0.0, told.seed), []
    chat, text, asked = engine.start(0), [*told.prompt, *told.answer[:-1]], len(told.prompt)

    def standing(shards: list[torch.Tensor], place: int, token: int) -> float:
        card, row = divmod(token, s.HEAD_ROWS)
        value = shards[card][row : row + 1]
        if how.temperature:
            value = value / how.temperature + noise(how.seed, place, torch.tensor([token], device=value.device))
        return float(value)

    for rows in chunks_for(len(text), sizes):
        at = len(chat.tokens)
        some = text[at : at + rows]
        engine.read(chat, some, (rows,), Rows.NONE)
        for a in range(max(asked - 1 - at, 0), len(some), 64):
            part = range(a, min(a + 64, len(some)))
            y = logits(engine, behind_chunk(engine, rows, part))
            for i in part:
                place, shards = at + i + 1, [quarter[i - a] for quarter in y]
                written, wanted = told.answer[place - asked], choose_on_cards(shards, how, place)
                if written != wanted:
                    others.append(Other(place, written, wanted, standing(shards, place, wanted) - standing(shards, place, written)))
    return others


def judged(engine: Engine, told: list[Told], sizes: tuple[int, ...], kept: Path) -> int:
    """How many words are wrong. What has been looked up is written down in `kept`, and a run that comes after one that was cut off goes on there."""
    told = sorted(told, key=lambda one: len(one.prompt))
    done: dict[str, int] = json.loads(kept.read_text()) if kept.exists() else {}
    every: dict[str, list[dict[str, float]]] = {}  # the other words themselves, so that a verdict can be read again without a card
    some = (told[0].prompt + told[0].answer)[:32]
    ways = apart(engine.read(engine.start(0), some, (min(sizes),), Rows.ALL), by_rounds(engine, some, 2, None))
    print(f"two ways of the plain engine (a chunk, rounds of two) lie {ways.median:.4f} apart in the median row, {ways.worst:.4f} in the worst of {ways.rows}", flush=True)
    if not math.isfinite(ways.worst) or ways.median > APART:
        print(f"COULD NOT DECIDE: two right ways lie less than {APART} apart in the median row, so one of these is wrong, and no word can be judged by them", flush=True)
        raise SystemExit(2)
    for one in told:
        if one.name in done:
            continue
        others = looked_up(engine, one, sizes) if one.answer else []
        close = 2 * ways.worst / (one.temperature or 1.0)
        bad = [o for o in others if o.gap > close]
        done[one.name] = len(bad) + (not one.answer)
        kept.write_text(json.dumps(done))
        kept.with_name(f"{kept.stem}-others.json").write_text(json.dumps(every := every | {one.name: [vars(o) for o in others]}))
        print(f"{one.name}: {len(one.answer)} words, {len(others)} other than the plain engine's{f', the widest {max(o.gap for o in others):.2f} behind, {close:.2f} is close' if others else ''}, {len(bad)} of them no close call {bad[:4] or ''}", flush=True)
    return sum(done.values())


def compared(told: list[Told]) -> None:
    """A question among three and the same one alone. They may part at a close call, and then go different ways."""
    by_name = {one.name: one for one in told}
    again, among = by_name["the middle one again, alone"], by_name["a middle one of three"]
    same = next((i for i, (a, b) in enumerate(zip(again.answer, among.answer)) if a != b), len(again.answer))
    print(f"one of three and the same question alone: the same {same} of {len(again.answer)} words", flush=True)


def main() -> int:
    ask = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ask.add_argument("out", type=Path, help="a folder that is not there yet")
    ask.add_argument("--part", choices=("both", "talk", "words"), default="both")
    ask.add_argument("--text", default="opinion", help="of the reference's public texts")
    ask.add_argument("--tokens", type=int, default=24, help="of every answer")
    ask.add_argument("--prompt", type=int, default=1200, help="tokens of the longest prompt")
    ask.add_argument("--load", type=shlex.split, default=[], metavar="'LAW.txt SECONDS ...'", help="behind the talk the standing test under load (house/load.py); its chats lie in OUT/bench")
    ask.add_argument("--look-with", nargs="*", metavar="KERNEL", help="wide, attend, out, move, experts: made by our kernels while the words are looked up")
    Product.options(ask)
    args = ask.parse_args()
    product = Product.of(args)
    look = frozenset(("experts",) if product.recorded else ()) if args.look_with is None else frozenset(args.look_with)
    rounds = look & {"wide", "out"}  # plain torch cannot open matrices that a pack has in the kernels' order, not in the rounds of the look-up either (`judged` takes some words both ways)
    os.environ["CUDA_DEVICE_MAX_CONNECTIONS"] = str(QUEUES)
    torch.set_grad_enabled(False)
    args.out.mkdir(parents=True, exist_ok=args.part == "words")
    wanted, cap, sizes, largest = product.wanted, product.cap, product.talks.chunks, product.talks.chunks[0]
    text, answers, codes, door = GOLDEN / "texts" / f"{args.text}.json", args.out / "answers.json", list[int](), product.door
    made = list[Made]()

    def put_up(order: Order) -> Stages:
        made.append(weights(product, order))
        return boards(product, made[0])

    if args.part != "talk":
        print(f"the words are looked up with the plain engine's launches{f', these from our kernels: {chr(44).join(sorted(look))}' if look else ''}", flush=True)
    if args.part == "words":
        told = [Told(**one) for one in json.loads(answers.read_text())]
        wrong = judged(replace(wanted, read=wanted.read | look, write=wanted.write | rounds).engine(1, cap, largest), told, sizes, args.out / "looked-up.json")
        print("EVERY WORD RIGHT" if not wrong else f"{wrong} words WRONG", flush=True)
        return 1 if wrong else 0
    print(product.text(), flush=True)
    product.core.set_aside()
    asked_for = ["--tokens", str(args.tokens), "--longest", str(args.prompt), *(["--kept"] if product.kept else [])]
    threading.Thread(target=client_beside, args=(f"http://{door.host}:{door.port}", text, answers, asked_for, codes), kwargs={"load": args.load} if args.load else {}, daemon=True).start()
    code = run(door, put_up)
    asked = codes[0] if codes else -1  # -1: the end came from elsewhere, before the client was through
    say(f"the product has ended with {code}, its client with {asked}")
    told = [Told(**one) for one in json.loads(answers.read_text())]
    if not asked:
        compared(told)
    if args.part == "talk":
        return 1 if code or asked else 0
    for engine in made[0].engines if product.recorded else ():
        weights_ = engine.stages[0].weights
        assert isinstance(weights_, Held)
        weights_.plain_again(wanted.pack)  # recorded boards give the plain copies back once their kernels have their own
    reader = Engine(wanted.cut, devices_of(wanted), tuple(e.stages[0].weights for e in made[0].engines), 1, cap, largest, eight=wanted.far_bits == 8)
    if look:
        exchange(reader, rounds, look, product.libs, wanted.bits)
    wrong = judged(reader, told, sizes, args.out / "looked-up.json")
    right = not (wrong or code or asked)
    print("EVERY WORD RIGHT" if right else f"WRONG: {wrong} words, exit codes {code} and {asked}", flush=True)
    return 0 if right else 1


if __name__ == "__main__":
    raise SystemExit(main())
