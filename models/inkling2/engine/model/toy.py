# SPDX-License-Identifier: Apache-2.0
"""A text is one number: a leading 1, then two bits a token, the last token lowest. So a text says how long it is, its beginning is a shift away, and two texts are the same exactly
if the numbers are. The toy model's next token hangs on every token before it."""
from __future__ import annotations

from functools import lru_cache

NOTHING = 1  # the text without a token
WORDS = 3  # tokens there are: 0, 1, 2


def add(text: int, token: int) -> int:
    return text << 2 | token


def size(text: int) -> int:
    return (text.bit_length() - 1) >> 1


def upto(text: int, places: int) -> int:
    """The first `places` tokens of it."""
    return text >> 2 * (size(text) - places)


def last(text: int) -> int:
    return text & 3


def text_of(*tokens: int) -> int:
    text = NOTHING
    for t in tokens:
        text = add(text, t)
    return text


def tokens(text: int) -> tuple[int, ...]:
    return tuple(text >> 2 * i & 3 for i in reversed(range(size(text))))


@lru_cache(maxsize=None)
def follows(text: int) -> int:
    """The token the toy writes behind this text."""
    x = text * 0x9E3779B97F4A7C15 & 0xFFFFFFFFFFFFFFFF
    x = (x ^ x >> 31) * 0xBF58476D1CE4E5B9 & 0xFFFFFFFFFFFFFFFF
    return (x >> 40) % WORDS


def other(text: int) -> int:
    """A token the toy does not write there: a wrong guess."""
    return (follows(text) + 1) % WORDS


def written(text: int, more: int) -> int:
    """The text after the toy has gone on for so many tokens, one at a time. This is the truth everything else is held against."""
    for _ in range(more):
        text = add(text, follows(text))
    return text
