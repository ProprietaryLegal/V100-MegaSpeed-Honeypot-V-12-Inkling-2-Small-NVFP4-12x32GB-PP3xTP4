# SPDX-License-Identifier: Apache-2.0
"""What the product has written, read again by the plain engine (relay.py leaves drawn.json of every such text): is each word the one that is drawn at its place, or was the call close?

    relay.py FOLDER --text own/letter.json own/code.json ... --passes read        then   looked.py FOLDER --text own/letter.json own/code.json ...

Two right runs in FP16 do not write the same: the likeliest word is another one at 3 of 100 places of a long text between the maker's own BF16 run and his FP32 run, and the numbers of the five
best words are then off by 0.4 in half of the places and by 2.8 in one of a hundred (his opinion of 5,124 tokens). A word of the product's that lay at most CLOSE behind the one drawn now is a
close call, and at most FEW of all words may be others. Without an error every word lay at most 0.69 behind, and 14 to 16 of 1,000 were others (9,082 words, twice, 2026-12-26).
The last line is the verdict. Exit 0, RIGHT: every word was looked up and right. 1, WRONG: one was no close call, or too many are others. 2, COULD NOT DECIDE: nothing is wrong so far, but a text
was not looked up.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

CLOSE = 1.5  # logits over the temperature
FEW = 0.04


def main() -> int:
    ask = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ask.add_argument("folder", type=Path)
    ask.add_argument("--text", type=Path, nargs="+", required=True)
    ask.add_argument("--arm", default="plain", help="the relay's arm that read them")
    args = ask.parse_args()
    words, others, far, missing, furthest = 0, 0, 0, 0, 0.0
    for name in (json.loads(path.read_text())["name"] for path in args.text):
        if not (kept := args.folder / name / args.arm / "drawn.json").exists():
            print(f"{name}: NOT LOOKED UP")
            missing += 1
            continue
        drawn = json.loads(kept.read_text())
        apart = sorted(((by, place) for place, stood, now, by in drawn if stood != now), reverse=True)
        words, others, far, furthest = words + len(drawn), others + len(apart), far + sum(by > CLOSE for by, _ in apart), max(furthest, *(by for by, _ in apart), 0.0)
        print(f"{name}: {len(apart)} of {len(drawn)} words are others now" + "".join(f", {by:.2g} behind at place {place}{' NO CLOSE CALL' if by > CLOSE else ''}" for by, place in apart[:12]))
    many = others > FEW * words
    code = 1 if far or many else 2 if missing or not words else 0
    print(f"{('RIGHT', 'WRONG', 'COULD NOT DECIDE')[code]}: {others} of {words} words are others{', TOO MANY' if many else ''}, {far} of them no close call, the furthest {furthest:.2g} behind; "
          f"{missing} texts not looked up")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
