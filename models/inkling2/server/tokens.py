# SPDX-License-Identifier: Apache-2.0
"""Text to token numbers and back, as the published tokenizer.json says.

tiktoken does the work: it gives the numbers the `tokenizers` package gives, in a tenth of the time (tests/test_server_tokens.py), and
other threads run meanwhile. A control token spelled out in a text is plain text, as in the maker's own renderer; only `raw` reads it as control.
"""
from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Literal

import msgspec
import numpy as np
import tiktoken
from numpy.typing import NDArray

from models.inkling2.server.marks import Mark

Row = NDArray[np.int32]

PIECE = 16_384  # characters; a longer text is cut and its pieces are read side by side
SIDE_BY_SIDE = 4  # threads
# After a line's end and before a letter or a digit every rule of the published pattern ends a match, so a cut there changes nothing.
CUT = re.compile(r"\n(?=[A-Za-z0-9])")


class _Pattern(msgspec.Struct):
    Regex: str


class _Split(msgspec.Struct, tag_field="type", tag="Split", forbid_unknown_fields=True):
    pattern: _Pattern
    behavior: Literal["Isolated"]
    invert: bool


class _ByteLevel(msgspec.Struct, tag_field="type", tag="ByteLevel", forbid_unknown_fields=True):
    add_prefix_space: bool
    trim_offsets: bool
    use_regex: bool


class _Steps(msgspec.Struct):
    pretokenizers: list[_Split | _ByteLevel]


class _Model(msgspec.Struct):
    type: Literal["BPE"]
    vocab: dict[str, int]


class _Added(msgspec.Struct):
    id: int
    content: str


class _Published(msgspec.Struct):
    normalizer: None
    pre_tokenizer: _Steps
    model: _Model
    added_tokens: list[_Added]


def _bytes_of_letters() -> dict[str, int]:
    """The 256 letters that stand for bytes in the published vocabulary (GPT-2's table)."""
    plain = [*range(33, 127), *range(161, 173), *range(174, 256)]
    other = [b for b in range(256) if b not in plain]
    return {chr(b): b for b in plain} | {chr(256 + n): b for n, b in enumerate(other)}


def _row(numbers: NDArray[np.uint32]) -> Row:
    row = numbers.astype(np.int32)
    row.flags.writeable = False
    return row


def _pieces(text: str) -> list[str]:
    out, at = [], 0
    while len(text) - at > PIECE:
        cut = CUT.search(text, at + PIECE)
        if cut is None:
            break
        out.append(text[at : cut.end()])
        at = cut.end()
    out.append(text[at:])
    return out


class Tokens:
    def __init__(self, folder: Path) -> None:
        published = msgspec.json.decode((folder / "tokenizer.json").read_bytes(), type=_Published)
        match published.pre_tokenizer.pretokenizers:
            case [_Split(pattern=pattern, invert=False), _ByteLevel(add_prefix_space=False, use_regex=False)]:
                pass
            case other:
                raise ValueError(f"{folder}: the tokenizer cuts its text in another way than this code: {other}")
        self.marks = {a.content: a.id for a in published.added_tokens}
        if strange := [m for m in Mark if self.marks.get(m.spelled) != m]:
            raise ValueError(f"{folder}: other numbers for {strange}")
        letters = _bytes_of_letters()
        words = {bytes(letters[c] for c in word): number for word, number in published.model.vocab.items()}
        self._coder = tiktoken.Encoding("inkling2", pat_str=pattern.Regex, mergeable_ranks=words, special_tokens={})
        self._spelled = {number: word for word, number in words.items()} | {number: text.encode() for text, number in self.marks.items()}
        self._any_mark = re.compile("(" + "|".join(map(re.escape, self.marks)) + ")")
        self._threads = ThreadPoolExecutor(SIDE_BY_SIDE, thread_name_prefix="tokens")

    def rows(self, texts: Sequence[str]) -> list[Row]:
        """The numbers of each text. Long texts, and many, are read side by side."""
        pieces = [_pieces(text) for text in texts]
        flat = [piece for of_text in pieces for piece in of_text]
        done = iter(self._threads.map(self._one, flat) if sum(map(len, flat)) > PIECE else map(self._one, flat))
        return [_row(np.concatenate([next(done) for _ in of_text])) for of_text in pieces]

    def _one(self, text: str) -> NDArray[np.uint32]:
        return self._coder.encode_to_numpy(text, disallowed_special=())

    def raw(self, text: str) -> Row:
        """A text in which a spelled control token is that token: what /v1/completions is sent."""
        parts = self._any_mark.split(text)
        plain = self.rows(parts[0::2])
        marks = [np.array([self.marks[m]], dtype=np.int32) for m in parts[1::2]]
        both = [plain[0], *(row for pair in zip(marks, plain[1:], strict=True) for row in pair)]
        return _row(np.concatenate(both))

    def spell(self, numbers: Iterable[int]) -> bytes:
        """The bytes the tokens stand for; one token may be a part of a character."""
        return b"".join([self._spelled[n] for n in numbers])
