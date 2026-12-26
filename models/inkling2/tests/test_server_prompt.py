# SPDX-License-Identifier: Apache-2.0
"""The prompt writer remembers its last prompts whole and works only on what is new behind them. Whatever it was asked before, a prompt must be the one that a writer without any memory
puts together (which test_server_maker.py holds against the maker's own). No card."""
from __future__ import annotations

import random
from collections import Counter
from collections.abc import Callable, Sequence

import numpy as np
import pytest

from models.inkling2.server.answers import Answers
from models.inkling2.server.chat import Call, Entry, Message, ModelTurn, Parting, Speech, Talk, Thought, result, system, user
from models.inkling2.server.marks import Mark
from models.inkling2.server.prompt import Prompt, Writer, _Trail
from models.inkling2.server.tokens import Tokens
from models.inkling2.tests.test_server_playback import tokens  # noqa: F401

MOST = 1_000_000
Chat = tuple[Entry, ...]


def words(dice: random.Random) -> str:
    return " ".join(dice.choice(("the", "court", "finds", "that", "Straße", "§ 28", "\n", "{}", "0.5")) for _ in range(dice.randint(0, 12)))


def asked_next(dice: random.Random, chats: list[Chat]) -> Chat:
    """A new chat, one of the last ones gone on with, or one changed somewhere inside, cut, or marked in other places."""
    if not chats or dice.random() < 0.1:
        opening = (system(words(random.Random(dice.randint(0, 2)))), Parting())
        return (*opening, user(words(dice))) if dice.random() < 0.8 else (user(words(dice)),)
    chat, what = dice.choice(chats[-6:]), dice.random()
    if what < 0.7:
        more = list[Entry]()
        for _ in range(dice.randint(1, 3)):
            more += [dice.choice((user(words(dice)), result("Read", words(dice), dice.random() < 0.2))), *[Parting()] * (dice.random() < 0.3)]
        return (*chat, *more)
    at = dice.randrange(len(chat))
    if what < 0.8:
        return (*chat[:at], user(words(dice)), *chat[at + 1 :])
    if what < 0.9:
        return (*chat[:at], user(words(dice)))
    return tuple(e for e in chat if not isinstance(e, Parting) or dice.random() < 0.5)


def answered(dice: random.Random, answers: Answers, prompt: Prompt, n: int) -> ModelTurn:
    """The model's answer, kept as the engine wrote it, and what the client will send of it: nearly always the same words, without its thoughts or with them."""
    thought, speech, call = Thought(f"{n} {words(dice)}"), Speech(f"{words(dice)} {n}"), Call(f"c{n}", "Read", f'{{"file": "{n}.txt", "from": 1.0}}'.encode())
    parts = tuple(p for p in (thought, speech, call) if p is speech or dice.random() < 0.6)
    answers.keep(prompt.digest, np.array([dice.randrange(200_000) for _ in range(dice.randint(3, 40))] + [Mark.CONTENT_MODEL_END_SAMPLING], dtype=np.int32), parts)
    if dice.random() < 0.1:
        return ModelTurn((Speech("something else"),))
    return ModelTurn(tuple(Call(p.id, p.name, b'{"from":1,"file":"%d.txt"}' % n) if isinstance(p, Call) else p for p in parts if not isinstance(p, Thought) or dice.random() < 0.5))


def held_against_a_new_one(tokens: Tokens, make: Callable[[Tokens, Answers, int], Writer], asks: int) -> Counter[str]:  # noqa: F811
    dice, answers = random.Random(28), Answers(MOST)
    writer, chats, seen = make(tokens, answers, MOST), list[Chat](), Counter[str]()
    for n in range(asks):
        chat, tool = asked_next(dice, chats), dice.choice((None, None, None, "Read"))
        talk = Talk(chat, dice.choice((0.9, 0.9, 0.9, 0.2)))
        ours, new = writer.prompt(talk, tool), Writer(tokens, answers, MOST).prompt(talk, tool)
        assert np.array_equal(ours.row, new.row) and ours[1:] == new[1:], f"request {n}: {len(ours.row)} tokens for {len(new.row)}, {ours[1:]} for {new[1:]}"
        seen.update(put_back=ours.put_back, rebuilt=ours.rebuilt, partings=len(ours.partings), tokens=len(ours.row))
        chats.append((*chat, answered(dice, answers, ours, n)))
    return seen


def test_a_prompt_is_the_same_whatever_was_asked_before(tokens: Tokens) -> None:  # noqa: F811
    seen = held_against_a_new_one(tokens, Writer, 1500)
    assert min(seen["put_back"], seen["rebuilt"], seen["partings"]) > 1000, seen


class Hasty(Writer):
    """Takes the longest of the last prompts for the beginning of every chat that begins like it, wherever the two part."""

    def _before(self, said: Sequence[Message | ModelTurn]) -> _Trail:
        return next((t for t in reversed(self._trails) if len(t.steps) <= len(said) and t.steps[0].entry == said[0]), super()._before(said))


def test_a_writer_that_does_not_look_where_two_chats_part_is_found(tokens: Tokens) -> None:  # noqa: F811
    with pytest.raises(AssertionError, match="request"):
        held_against_a_new_one(tokens, Hasty, 1500)
