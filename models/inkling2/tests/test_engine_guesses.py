# SPDX-License-Identifier: Apache-2.0
"""Counting right guesses (engine/guesses.py) on texts worked out by hand. That the arithmetic of the drafter itself is right is shown on a card, with the maker's own features: its
guesses are then the reference's, all of them."""
from __future__ import annotations

import math

import pytest
import torch

from models.inkling2 import shape as s
from models.inkling2.engine.guesses import LIKELIEST, Found, Text, found, picks, walk
from models.inkling2.sampling import choose
from models.inkling2.talk import Sampling


class NextNumber:
    """In the place of the drafter's recurrent part and the head: the token after `before` is before + 1, by so many logits; the others are all alike."""

    def __init__(self, by: float) -> None:
        self.by = by

    def step(self, state, before, row, last):
        return state, before[:, None].float()

    def logits(self, row):
        out = torch.zeros(len(row), s.TOKENS)
        out[torch.arange(len(row)), row[:, 0].long() + 1] = self.by
        return out


class Rowless:
    """In the place of the drafter's five layers, whose rows nobody looks at here."""

    def seen(self, feature, layer):
        return None

    def mix(self, feature, row):
        return torch.zeros(feature.shape[1], 4)

    def rows(self, anchor, place, seen, notes):
        return torch.zeros(len(anchor), 7, 4)


def test_each_step_goes_on_from_the_pick_before_it():
    anchor, n = torch.tensor([10, 500, 30]), 3
    pick, sure = picks(NextNumber(5.0), torch.zeros(n, 7, 4), torch.zeros(n, 4), anchor, torch.arange(1, 1 + n), LIKELIEST)
    assert pick.tolist() == [[a + 1 + j for j in range(7)] for a in (10, 500, 30)]
    assert sure == pytest.approx(torch.full((n, 7), math.exp(5) / (math.exp(5) + s.TOKENS - 1)), rel=1e-3)  # FP32 sums over 200,058 tokens


@pytest.mark.parametrize("temperature", [1.0, 0.7])
def test_a_drawn_guess_is_what_the_rule_draws_at_its_place(temperature):
    """More blocks than are taken together. With logits that say nearly nothing the noise decides: then two blocks agree about a place, whichever of their guesses it is."""
    n, first, seed, flat = 70, 41, 0x1234_5678_9ABC_DEF0, NextNumber(0.0)
    rule = Sampling(temperature, 1.0, 0, 0.0, seed)
    pick, _ = picks(flat, torch.zeros(n, 7, 4), torch.zeros(n, 4), torch.full((n,), 9), torch.arange(first, first + n), rule)
    for block, j in ((0, 0), (0, 6), (5, 3), (63, 6), (64, 0), (69, 6)):
        assert int(pick[block, j]) == choose(torch.zeros(s.TOKENS), rule, first + block + 1 + j)
    assert all(pick[b, j] == pick[b + 1, j - 1] for b in range(n - 1) for j in range(1, 7))
    assert len(pick.unique()) == n + 6


def test_the_models_own_text_judges_every_guess_until_the_first_wrong_one():
    """Two tokens were given, the answer is 11 12 13 | 50 51 | 7 8: the drafter guesses the next number each time. The token after the last place is not known."""
    text = Text("own", torch.tensor([3, 4, 11, 12, 13, 50, 51, 7, 8]), 2, LIKELIEST)
    f = found(Rowless(), NextNumber(5.0), torch.zeros(8, 9, 4), text, text.tokens)
    assert f.place.tolist() == [2, 3, 4, 5, 6, 7, 8]
    #                            block at 11  at 12   at 13  at 50  at 51  at 7   at 8
    assert f.judged.sum(1).tolist() == [3, 2, 1, 2, 1, 1, 0]
    assert f.right.sum(1).tolist() == [2, 1, 0, 1, 0, 1, 0]


def test_a_text_of_other_people_is_judged_by_the_models_likeliest_token():
    """The text is 11 12 13 50; the model would have said 12, 20, 14 and 51 behind them. So behind 11 the second guess, 13, is the text's own token and wrong all the same."""
    text = Text("theirs", torch.tensor([3, 11, 12, 13, 50]), 1, None)
    f = found(Rowless(), NextNumber(5.0), torch.zeros(8, 5, 4), text, torch.tensor([11, 12, 20, 14, 51]))
    assert f.judged.sum(1).tolist() == [2, 1, 1, 1]
    assert f.right.sum(1).tolist() == [1, 0, 1, 1]


def test_features_of_another_text_are_an_error():
    with pytest.raises(ValueError, match="features of 6 places"):
        found(Rowless(), NextNumber(5.0), torch.zeros(8, 6, 4), Text("a", torch.arange(5), 1, None), torch.arange(5))


def test_a_walk_takes_what_stands_and_one_token_of_the_models_own():
    """22 blocks, of which 2, 0, 7 and 1 guesses stand where the walk comes by: 3 + 1 + 8 + 2 tokens, then the text's end would cut a block short."""
    right = torch.zeros(22, 7, dtype=torch.bool)
    for at, stand in ((0, 2), (3, 0), (4, 7), (11, 7), (12, 1)):  # it does not come by block 11
        right[at, :stand] = True
    right[3, 3] = True  # behind a wrong one: does not stand
    none = torch.zeros(22, 7)
    assert walk(Found(torch.arange(22), none, none, none, right)) == ([0, 3, 4, 12], 14)
