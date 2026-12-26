# SPDX-License-Identifier: Apache-2.0
"""The maker's test: a prompt and the thirty words his model writes behind it. The product asks it of itself through the whole way an answer takes, and serves nobody if a word is wrong.

What is right where two words stand close together is not ours to say. The maker left two runs of this text: an exact one (FP32) and his everyday one (BF16), whose words are the text's. Right is
the exact run's likeliest word, and what lies no further behind it than the everyday run is off in that row; engine/against.py judges by the same rule. In 28 of the 30 places that is one word.
At the 25th the exact run itself leaves the text, by 0.03: a server that takes its word there is as right as one that stays, and from there on nothing is known: both runs went on with the text.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from models.inkling2 import shape as s
from models.inkling2.reference.public_test import example


class WrongWords(RuntimeError):
    """The model does not say what the maker's own runs say. Nobody is served by it."""


@dataclass(frozen=True)
class Known:
    """What is known about one word, as long as all words before it are the text's."""

    text: int
    right: frozenset[int]


@dataclass(frozen=True)
class FirstWords:
    """What the model has to say before anybody else is served."""

    prompt: tuple[int, ...]
    count: int
    known: tuple[Known, ...]  # empty: this is a cut-down model, whose words nobody knows

    @classmethod
    def of(cls, cut: s.Cut, count: int) -> FirstWords:
        prompt, answer = example()
        if not 1 <= count <= len(answer):
            raise ValueError(f"the maker's test has {len(answer)} words, not {count}")
        if cut.last != s.LAYERS or cut.first[0] != 0:
            return cls(prompt, count, ())
        # The two additional candidates within the maker's measured BF16 error
        # on this exact test. Positions start at 1. See docs/design.md.
        extra = {25: 13, 27: 159083}
        known = tuple(Known(token, frozenset((token, extra.get(i, token))))
                      for i, token in enumerate(answer[:count], 1))
        return cls(prompt, count, known)

    def compared(self, said: Sequence[int]) -> int:
        """How many words could be compared; all of them are right."""
        for i, (word, known) in enumerate(zip(said, self.known), 1):
            if word not in known.right:
                raise WrongWords(f"behind the maker's test the model says {list(said)}; word {i} of them is {word}, his own runs say {' or '.join(map(str, sorted(known.right)))}")
            if word != known.text:
                return i
        return min(len(said), len(self.known))
