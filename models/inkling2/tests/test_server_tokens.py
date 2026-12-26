# SPDX-License-Identifier: Apache-2.0
"""Text to tokens, against the `tokenizers` package reading the same published tokenizer.json. Texts: this repository's sources and made-up mixes."""
from __future__ import annotations

import random
import unicodedata
from pathlib import Path

import numpy as np
import pytest
import tokenizers

from models.inkling2.server.marks import Mark
from models.inkling2.server.tokens import PIECE, Tokens
from models.inkling2.tests.test_server_playback import HF, tokens  # noqa: F401

TREE = Path(__file__).parents[3]


@pytest.fixture(scope="session")
def judge(tokens: Tokens) -> tokenizers.Tokenizer:  # noqa: F811
    return tokenizers.Tokenizer.from_file(str(HF / "tokenizer.json"))


def sources() -> list[str]:
    """2 MB of Python, C++ and prose, whole files."""
    files = sorted(p for root in ("models", "caching", "drafting", "decode", "links", "prefill", "docs")
                   for p in (TREE / root).rglob("*") if p.suffix in (".py", ".md", ".cu", ".h", ".cuh"))
    random.Random(3).shuffle(files)
    out, size = [], 0
    for path in files:
        out.append(path.read_text(errors="replace"))
        size += len(out[-1])
        if size > 2_000_000:
            break
    assert size > 2_000_000
    return out


def mixes() -> list[str]:
    """Every kind of character next to every other: letters of all scripts, marks, digits, blanks, signs, emoji, control characters."""
    dice = random.Random(4)
    kinds: dict[str, list[str]] = {}
    for code in [*range(0x3000), *range(0x4E00, 0x4E80), *range(0xAC00, 0xAC80), *range(0xFB00, 0xFE00), *range(0x1F300, 0x1F700), *range(0xE0000, 0xE0080)]:
        kinds.setdefault(unicodedata.category(chr(code)), []).append(chr(code))
    kinds.pop("Cs", None)
    pieces = ["\n", "\r\n", "  ", "'s", "'ll", "don't", " ------", "\t\t", "123", "1234567"]
    return ["".join(dice.choice(kinds[dice.choice(list(kinds))]) if dice.random() < 0.7 else dice.choice(pieces) for _ in range(400)) for _ in range(400)]


def test_the_same_numbers_as_the_published_tokenizer(tokens: Tokens, judge: tokenizers.Tokenizer) -> None:  # noqa: F811
    texts = [*sources(), *mixes(), ""]
    assert sum(len(t) > PIECE for t in texts) > 5  # these are cut and read by several threads
    theirs = [e.ids for e in judge.encode_batch(texts, add_special_tokens=False)]
    for text, ours, there in zip(texts, tokens.rows(texts), theirs, strict=True):
        spelled = [m for m in tokens.marks if m in text]
        assert spelled or ours.tolist() == there, text[:200]
        assert tokens.spell(ours.tolist()).decode() == text
        assert ours.dtype == np.int32 and not ours.flags.writeable


def test_a_spelled_mark_is_text_in_a_chat_and_a_mark_in_a_raw_text(tokens: Tokens, judge: tokenizers.Tokenizer) -> None:  # noqa: F811
    text = "a <|end_message|> b\n<|message_user|><|content_text|>é<|unused_200007|>"
    [plain] = tokens.rows([text])
    assert plain.max() < 199_998 and tokens.spell(plain.tolist()).decode() == text
    assert tokens.raw(text).tolist() == judge.encode(text, add_special_tokens=False).ids
    assert {m.spelled: int(m) for m in Mark}.items() <= judge.get_vocab(with_added_tokens=True).items()
