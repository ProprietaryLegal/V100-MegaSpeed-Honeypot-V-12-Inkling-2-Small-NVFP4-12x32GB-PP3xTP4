# SPDX-License-Identifier: Apache-2.0
"""The plan of a start (house/product.py): what it says, what it refuses, and that its bytes are those of the packs. No card, and no file but the packs' list."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from models.inkling2 import shape as s
from models.inkling2.build import recipes
from models.inkling2.house.first_words import FirstWords, WrongWords
from models.inkling2.house.product import Product, Talks
from models.inkling2.places import PACKS

TWELVE = "--cards 0,1,2,3/4,5,6,7/8,9,10,11 --held"


def product(words: str) -> Product:
    ask = argparse.ArgumentParser()
    Product.options(ask)
    return Product.of(ask.parse_args(f"--desk desk --libs libs {words}".split()))


def test_the_whole_model_on_twelve_cards() -> None:
    p = product(f"{TWELVE} --write-kernels wide attend --read-kernels wide --bits 11")
    sums = {name: file["bytes"] for name, file in json.loads((PACKS / "SUMS.json").read_text()).items()}
    each = p.weights()
    assert sorted(each) == list(range(12)) and sum(each.values()) == sum(size for name, size in sums.items() if not name.startswith("draft"))
    assert max(each.values()) < 32e9  # of a V100's 34.07
    text = p.text()
    for part in ("layers 0 to 16 on 0,1,2,3, 17 to 32 on 4,5,6,7, 33 to 47 on 8,9,10,11", "writing: attend wide; reading: wide; dense weights in 11 bits", "4 conversations of 7168 tokens",
                 "http://127.0.0.1:18046 for inkling-2-small, open after 8 first words"):
        assert part in text, text
    assert "CUT-DOWN" not in text


def test_a_dry_start(tmp_path: Path) -> None:
    """Every file of the pack and every library with its name and size, nothing but holes inside: a dry start looks and does not read. Then one file is cut short, as by a copy that was broken off, and two are gone."""
    (tmp_path / "SUMS.json").write_text((PACKS / "SUMS.json").read_text())
    for name, file in json.loads((PACKS / "SUMS.json").read_text()).items():
        with (tmp_path / name).open("wb") as empty:
            empty.truncate(file["bytes"])
    for library in (libraries := [tmp_path / recipe.file for recipe in recipes().values() if recipe.served]):
        library.touch()

    def dry(words: str = "--recorded --bits 11 --far-bits 8 --kept 24 --seats 4 --rows 32 --longest 425000 --largest 4096") -> tuple[int, list[str]]:
        done = subprocess.run([sys.executable, "-m", "models.inkling2.house", "--desk", "desk", "--libs", tmp_path, "--pack", tmp_path, *TWELVE.split(), *words.split(), "--dry"],
                              cwd=Path(__file__).parents[3], env={**os.environ, "PYTHONPATH": str(Path(__file__).parents[3])}, capture_output=True, text=True)
        assert not done.stderr, done.stderr
        return done.returncode, done.stdout.splitlines()

    code, said = dry()
    assert code == 0 and said[0].startswith("plan: layers 0 to 16 on 0,1,2,3, ") and said[-1] == "every file of it is there"
    short, gone, library = tmp_path / s.pack_name(30, 2, "experts"), tmp_path / "draft.r1", next(at for at in libraries if "store" in at.name)
    size, small = short.stat().st_size, (PACKS / "draft.r1").stat().st_size
    os.truncate(short, size - 1)
    gone.unlink()
    library.unlink()
    code, said = dry()
    assert code == 1 and set(said[-3:]) == {f"not there, or not whole: {what}" for what in (library, f"{short} ({size - 1} of {size} bytes)", f"{gone} (0 of {small} bytes)")} and "every file" not in said[-4]
    code, said = dry("")  # plain launches: neither the drafter nor the store is asked for
    assert code == 1 and said[-1].startswith(f"not there, or not whole: {short} ") and "not whole" not in said[-2]


def test_a_cut_down_model_says_so() -> None:
    p = product("--stages 0 1 2 --last 3 --cards 0 --held")
    assert "A CUT-DOWN MODEL, its words mean nothing" in p.text() and list(p.weights()) == [0]
    assert FirstWords.of(p.wanted.cut, 8).known == ()


def test_a_store_of_kept_chats() -> None:
    """Layers 4 and 6 see 1,024 tokens, layer 5 all. A seat on a card, FP16: 2 x 2 rings of 1,088 rows of 256 bytes, histories of 32 rows of 1,024 and of 2 x 9,216 bytes; a mark: 1,024 rows
    of each ring, 4 of each history; under layer 5 four lines of 4 MiB for every 16,384 tokens. One device plays twelve cards; three seats, three rows, three places for marks.
    On the host 1,024 tokens take 1 MiB a card of layer 5's board, and a mark, one for every 16 of them, 5 pieces of 256 KiB on the others and 1 MiB there: 78 MiB for 16,384 tokens, 26 times in 2 GiB."""
    p = product("--stages 4 5 6 --last 7 --cards 0 --held --kept 2 --seats 3 --longest 15360")
    histories, their_mark = 32 * 1024 + 2 * 32 * 9216, 4 * 1024 + 2 * 4 * 9216
    near = 3 * (4 * 1088 * 256 + histories) + 3 * (4 * 1024 * 256 + their_mark)
    far = 3 * histories + 3 * their_mark + 3 * 4 * (4 << 20)
    assert p.kept and (p.cap, p.kept.rows) == (16_384, 3) and p.chats() == {0: 4 * (2 * near + far)}
    assert "kept chats: 2 GiB of host memory for 425,984 tokens; the cards have room for 49,152, at most 0.28 GB a device" in p.text()
    assert "no store of kept chats" in product("--cards 0").text() and not product("--cards 0").chats()
    with pytest.raises(ValueError, match="no room for one chat of 40000 tokens and a chunk behind it"):
        product("--cards 0 --kept 2 --longest 40000 --rows 2")


def test_a_host_that_keeps_nothing_more() -> None:
    """44 rows are 44 x 4 MiB under a line, 160,199 groups of eight places in 1,152 bytes: 1,281,592 tokens, and 1,281,568 of them are whole
    tiles of 32, which the kernels take. What the host has is a copy of what the cards have, until it has more."""
    little, enough = (product(f"{TWELVE} --recorded --bits 11 --far-bits 8 --seats 8 --at-once 8 --rows 44 --longest 425000 --largest 4096 --kept {gib}").text() for gib in (24, 48))
    assert "the cards have room for 1,281,568" in little and "TOO LITTLE ON THE HOST" in little and "TOO LITTLE" not in enough


def test_far_keys_in_eight_bits() -> None:
    """A place in 8 bits: 128 codes and four pairs of FP16 numbers, 144 bytes; a slab of eight 1,152, and 3,640 whole slabs lie in 4 MiB, 29,120 places. So one row holds the chat that needs two
    in FP16, and four lines of a row are as many bytes as before."""
    words = "--stages 4 5 6 --last 7 --cards 0 --held --kept 2 --seats 3 --longest 20000"
    half, eight = product(words), product(f"{words} --far-bits 8")
    assert half.kept and eight.kept and (half.kept.rows, eight.kept.rows) == (4, 3) and eight.lying.places(1) == 29_120
    assert half.chats()[0] - eight.chats()[0] == 4 * 4 * (4 << 20)
    assert [[line.bytes / line.places for line in one.far.values()] for one in eight.conversations()] == [[], [144], []]
    assert "keys and values of the global layers in 8" in eight.text() and "keys and values of the global layers in 16" in half.text()
    with pytest.raises(ValueError, match="keys and values of 9 bits"):
        replace(eight.wanted, far_bits=9)


def test_the_makers_words() -> None:
    """The model's own names of tokens: 200002 begins a text, 200010 ends a message; the maker's test has 24 tokens before the answer and 30 in it (reference/)."""
    first = FirstWords.of(s.Cut(s.WHOLE, s.LAYERS, ((0, 1, 2, 3), (4, 5, 6, 7), (8, 9, 10, 11))), 30)
    assert len(first.prompt) == 24 and first.prompt[0] == 200_002 and first.prompt[-1] == 200_010 and len(first.known) == 30
    text = [known.text for known in first.known]
    assert first.compared(text) == 30 and first.compared(text[:8]) == 8


def test_where_the_makers_two_runs_part() -> None:
    """Read from the maker's own runs (end.safetensors, top5): behind row 47 his exact run (FP32) has token 13 before token 11, by 0.03, and his everyday run has 11, as the text; both are right.
    Our runs of the whole model on V100s say 13 there. Everywhere else a word more than its row's rounding behind the first is wrong: behind row 27 the second lies 0.36 back, the rounding is 0.16."""
    first = FirstWords.of(s.Cut(s.WHOLE, s.LAYERS, ((0, 1, 2, 3), (4, 5, 6, 7), (8, 9, 10, 11))), 30)
    text = [known.text for known in first.known]
    assert text[24] == 11 and first.known[24].right == {11, 13} and [i for i, known in enumerate(first.known) if len(known.right) > 1] == [24, 26]
    assert all(known.text in known.right for known in first.known)
    assert first.compared([*text[:24], 13, 1, 2, 3, 4, 5]) == 25  # and about what comes behind it nothing is known
    second = 149884  # The observed runner-up at row 27 of the FP32 reference.
    for wrong in ([*text[:4], second, *text[5:]], [*text[:24], 12, *text[25:]], [1, *text[1:]]):
        with pytest.raises(WrongWords, match="behind the maker's test the model says"):
            first.compared(wrong)


@pytest.mark.parametrize("words", ("--at-once 5", "--patience 0", "--stages 0 17 --cards 0", "--first-words 0", "--first-words 31", "--loading 0", "--write-kernels wide --bits 16"))
def test_what_is_refused(words: str) -> None:
    with pytest.raises(ValueError):
        p = product(words)
        FirstWords.of(p.wanted.cut, p.first_words)


def test_boards_whose_dense_matrices_stay_opened() -> None:
    assert product(f"{TWELVE} --recorded --bits 11").opened == frozenset()
    one = product(f"{TWELVE} --recorded --bits 11 --opened 1")
    assert one.opened == {1} and "the dense ones of stage 1 stay opened for reading" in one.text()
    for words in (f"{TWELVE} --bits 11 --opened 1", f"{TWELVE} --recorded --bits 11 --opened 3"):
        with pytest.raises(ValueError, match="stay opened on recorded boards 0 to 2"):
            product(words)


def test_lists_of_layers() -> None:
    """They are recorded, and read weights of 11 bits only."""
    assert "all of them, in recorded graphs, a round's local layers in lists" in product(f"{TWELVE} --recorded --lists --bits 11").text()
    assert "in lists" not in product(f"{TWELVE} --recorded --bits 11").text()
    assert product(f"{TWELVE} --recorded --lists --bits 11,8/9").lists
    for words in (f"{TWELVE} --lists --bits 11", f"{TWELVE} --recorded --lists --bits 12"):
        with pytest.raises(ValueError, match="lists of layers"):
            product(words)


def test_no_libraries_no_runner() -> None:
    ask = argparse.ArgumentParser()
    Product.options(ask)
    with pytest.raises(ValueError, match="libraries"):
        Product.of(ask.parse_args(["--desk", "desk"]))


@pytest.mark.parametrize("longest, chunks, cap", ((7168, (1024, 256, 64), 8192), (7169, (1024, 256, 64), 12_288), (4032, (64,), 4096), (28_672, (4096, 1024), 32_768)))
def test_places_behind_the_last_token(longest: int, chunks: tuple[int, ...], cap: int) -> None:
    assert Talks(1, 1, longest, chunks, 1.0).cap == cap
