# SPDX-License-Identifier: Apache-2.0
"""What relay.py has kept, against the maker's code. Needs no card.

    judge.py FOLDER --text golden/texts/chat.json --golden golden [--passes read rounds8 ...] [--brief]

Every quantity of every layer that has been run has to be nearer to his FP32 than his own BF16 run is (against.py), and the likeliest next token after every row has to be
the FP32 run's. Of a text with thousands of rows the numbers count instead of the single row (many.py). A stage whose files are missing is named, and then the layers
behind it are not judged: which rows have strayed is known only from all layers before. Exit 0: all of it was there and right. 1: something is wrong. 2: nothing is wrong so
far, but not everything was there. With --layers the copy is a cut-down one: its words mean nothing and are not looked at.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
from pathlib import Path

from models.inkling2 import shape as s
from models.inkling2.engine.against import Capture, Judge, report, words
from models.inkling2.engine.engine import Best
from models.inkling2.engine.many import MANY, Numbers, chances, experts, handed, told

Rows = list[tuple[int, list[int], list[float]]]  # of a pass: a row, the likeliest tokens after it, their logits


def gathered(folder: Path, name: str, rows: range) -> tuple[Capture, int]:
    """The stages' files of one pass, from stage 0 on without a gap, and one past the last layer they have."""
    whole, i = Capture(rows), 0
    while (file := folder / f"stage{i}.{name}.safetensors").exists():
        part = Capture.load(file, rows)
        whole.kept |= part.kept
        whole.picks |= part.picks
        i += 1
    layers = sorted({layer for layer, _ in whole.kept})
    if layers != list(range(len(layers))):
        raise ValueError(f"{folder}, {name}: the stages' layers {layers} do not follow each other")
    return whole, len(layers)


def judged(folder: Path, name: str, golden: Path, window: range) -> tuple[int, int, str]:
    """Things wrong in a pass, how many layers there were, and what there is to say."""
    capture, last = gathered(folder, name, window)
    with contextlib.redirect_stdout(io.StringIO()) as said:
        wrong = report(Judge(capture, golden, (window.start, window.stop)), last) if last else 0
    return wrong, last, said.getvalue()


def all_rows(folder: Path, golden: Path, window: range, whole: bool) -> list[Numbers]:
    """Every row of a long text that was read: the experts it had in every layer, the running sum wherever a stage of a run in turn handed over to the next, and, of a
    whole model, the chance that the text's own next token was given at the end."""
    capture, last = gathered(folder, "read", window)
    if not last:
        return []
    rows = sorted(capture.picks[0])
    found, i = [Numbers(f"of {len(rows)} rows those with other experts than FP32's, layers 0 to {last - 1}", *experts(capture.picks, golden, rows))], 1
    while (border := folder / f"border{i}.safetensors").exists() and (stage := folder / f"stage{i}.read.safetensors").exists():
        found.append(handed(border, min(layer for layer, _ in Capture.load(stage, window).kept), golden))
        i += 1
    if whole and (path := folder / "chances.json").exists():
        found += chances(json.loads(path.read_text())["read"], golden)
    return found


def answer(golden: Path, tokens: list[int], rows: Rows) -> int:
    """The model's own words. They can be compared up to the first one that is not the text's, that one included: his FP32 run has gone on with the text."""
    first, same = rows[0][0], 1
    while same < len(rows) and first + same < len(tokens) and rows[same - 1][1][0] == tokens[first + same]:
        same += 1
    print(f"== answer: {len(rows)} tokens behind place {first}: {[ids[0] for _, ids, _ in rows]}; the text's as far as place {first + same - 1}")
    return words(golden, [Best(tuple(ids), tuple(logits)) for _, ids, logits in rows[:same]], first)


def main() -> int:
    ask = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ask.add_argument("folder", type=Path)
    ask.add_argument("--text", type=Path, required=True)
    ask.add_argument("--golden", type=Path, required=True)
    ask.add_argument("--passes", nargs="+", default=["read", "rounds1", "wrote", "rounds8", "rounds2", "rounds3", "guessed"], help="and `few`, and `answer`, which has words only")
    ask.add_argument("--layers", type=int, default=s.LAYERS, help="how many are expected")
    ask.add_argument("--brief", action="store_true", help="of a pass only the lines that are outside, the rows that strayed and the end")
    args = ask.parse_args()
    text = json.loads(args.text.read_text())
    golden, window = args.golden / text["name"], range(*text["windows"][-1])
    said = json.loads(path.read_text()) if (path := args.folder / "words.json").exists() and args.layers == s.LAYERS else {}
    wrong, missing = 0, []
    for name in args.passes:
        if name == "answer" and args.layers < s.LAYERS:
            continue
        if name == "answer":
            wrong += answer(golden, text["tokens"], said[name]) if name in said else 0
            missing += [] if name in said else ["answer: not there"]
            continue
        bad, last, lines = judged(args.folder, name, golden, window)
        print(f"== {name}: layers 0 to {last - 1}" if last else f"== {name}: nothing there", flush=True)
        for line in lines.splitlines():
            if not args.brief or "OUTSIDE" in line or "CLOSE" in line or not line.startswith(("  ", "layer", "distance")) or "lacks" in line:
                print(line)
        wrong += bad
        if last < args.layers or (args.layers == s.LAYERS and name not in said):
            missing.append(f"{name}: {last} of {args.layers} layers, words {'there' if name in said else 'not there'}")
        if name in said:
            rows = [row for row, _, _ in said[name]]
            if rows != list(range(rows[0], rows[0] + len(rows))):
                raise ValueError(f"{name}: rows {rows}")
            wrong += words(golden, [Best(tuple(ids), tuple(logits)) for _, ids, logits in said[name]], rows[0])
    if window.start >= MANY and "read" in args.passes:
        print("== all rows that were read")
        wrong += told(all_rows(args.folder, golden, window, args.layers == s.LAYERS))
    for line in missing:
        print(f"NOT CHECKED: {line}")
    print(f"{wrong} things WRONG" if wrong else "nothing wrong, but not all of it was there" if missing else "ALL RIGHT")
    return 1 if wrong else 2 if missing else 0


if __name__ == "__main__":
    raise SystemExit(main())
