# SPDX-License-Identifier: Apache-2.0
"""sampling.py against numbers from outside it: hand arithmetic, vLLM's own PyTorch filter, the softmax law, and rules
spoiled on purpose that must fail.
"""
import pytest
import torch

from models.inkling2 import sampling as m
from models.inkling2.shape import CARDS, TOKENS, VOCAB
from models.inkling2.talk import Sampling
from models.inkling2.tests.vllm_filter import apply_top_k_top_p_pytorch

torch.set_num_threads(2)


def sampling(temperature: float, seed: int = 0, top_k: int = 0, top_p: float = 1.0, min_p: float = 0.0) -> Sampling:
    return Sampling(temperature=temperature, top_p=top_p, top_k=top_k, min_p=min_p, seed=seed)


def rows(count: int, size: int, seed: int) -> torch.Tensor:
    """Logits like the model's: a few likely tokens over a wide floor, after the softcap."""
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(count, size, generator=g) * 3.0 - 4.0
    x[:, torch.randperm(size, generator=g)[:12]] += 14.0
    return m.softcap(x)


def kept(values: torch.Tensor, s: Sampling) -> torch.Tensor:
    return m.key(values) >= m._lowest_kept(m.quarters(values), s, sum)


def decided(values: torch.Tensor, s: Sampling, place: int, cards: int) -> tuple[int, int]:
    """The token, and the cutoff behind it: the best token often survives a wrong cutoff, so the token alone would hide one."""
    shards = m.quarters(values, cards)
    low = m._lowest_kept([v / s.temperature for v in shards], s, sum) if m.filtered(s) else 0
    return m.choose_on_cards(shards, s, place), low


# -- filters --------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "s, want",
    [
        (dict(top_k=2), [0, 1]),
        (dict(top_k=3), [0, 1, 2, 3]),  # the third and fourth are equal: both stay
        (dict(top_p=0.5), [0]),
        (dict(top_p=0.7), [0, 1]),
        (dict(top_p=0.8), [0, 1, 2, 3]),
        (dict(min_p=0.4), [0, 1]),
        (dict(min_p=0.2), [0, 1, 2, 3]),
        (dict(top_k=2, top_p=0.6), [0]),  # 1/2 of the 3/4 that top-k leaves is 0.667; of the whole it would be 0.5 and keep two
        (dict(min_p=0.4, top_p=0.6), [0]),
    ],
)
def test_filters_by_hand(s, want):
    values = torch.tensor([0.5, 0.25, 0.125, 0.125]).log()  # shares 1/2, 1/4, 1/8, 1/8
    assert kept(values, sampling(1.0, **s)).nonzero().flatten().tolist() == want


def test_filters_agree_with_vllm():
    """Without equal values both readings must keep the same tokens, but for one at the edge whose sum rounds to the limit itself."""
    theirs = apply_top_k_top_p_pytorch
    edge = 0
    for i, values in enumerate(rows(40, 3000, 1)):
        k, p = (1, 7, 40, 500)[i % 4], (0.1, 0.5, 0.9, 0.95, 0.999)[i % 5]
        a = torch.isfinite(theirs(values[None].clone(), torch.tensor([k]), torch.tensor([p]))[0])
        b = kept(values, sampling(1.0, top_k=k, top_p=p))
        if not torch.equal(a, b):
            left = torch.where(m.key(values) >= m.cutoff([m.key(values)], [torch.ones(3000, dtype=torch.long)], k), values.double(), -torch.inf)
            share = left.softmax(0)
            small, large = sorted((share[a].sum().item(), share[b].sum().item()))
            assert min(abs(small - p), abs(large - p)) < 1e-6, (i, k, p, small, large)
            edge += 1
    assert edge <= 2


def test_key_keeps_the_order_of_floats():
    v = torch.tensor([-torch.inf, -30.0, -1e-30, -0.0, 0.0, 1e-45, 1.0, 29.99, torch.inf])
    k = m.key(v)
    assert (k[1:] >= k[:-1]).all() and k[3] == k[4] and k.unique().numel() == 8 and k.min() >= 0 and k.max() < 1 << 32


# -- the choice -----------------------------------------------------------------------------------


@pytest.mark.parametrize("s", [dict(temperature=0.0), dict(temperature=0.8), dict(temperature=1.0, top_k=40), dict(temperature=1.0, top_p=0.9),
                               dict(temperature=0.7, min_p=0.05), dict(temperature=1.3, top_k=200, top_p=0.95, min_p=0.01)])
def test_four_cards_choose_what_one_would(s):
    rule = sampling(seed=0x5EED_0123_4567, **s)
    for place, values in enumerate(rows(25, 3001, 2)):
        values[:700] = values[:700].round()  # many equal values, on more than one card
        want = decided(values, rule, place, 1)
        assert want[0] == m.choose(values, rule, place)
        assert all(decided(values, rule, place, n) == want for n in (2, CARDS, 7))


def test_draws_follow_the_softmax():
    """400 places, 100 groups of 6 tokens each: chi-square with 5 degrees of freedom stays under 25.7 in 9,999 of 10,000 honest draws."""
    values = torch.tensor([2.0, 1.0, 1.0, 0.0, -1.0, -3.0])
    n, temperature = 40_000, 0.9
    g = torch.cat([m.noise(77, place, torch.arange(600)).view(100, 6) for place in range(400)])
    seen = (values / temperature + g).argmax(1).bincount(minlength=6).double()
    want = (values.double() / temperature).softmax(0) * n
    assert float(((seen - want) ** 2 / want).sum()) < 25.7


def test_noise_hangs_on_seed_place_and_token_only():
    t = torch.arange(TOKENS - 5, TOKENS)
    a = m.noise(5, 9, t)
    assert torch.equal(a, m.noise(5, 9, t)) and torch.equal(a[2:3], m.noise(5, 9, t[2:3]))
    assert not any(torch.equal(a, m.noise(s, p, t)) for s, p in ((5, 10), (6, 9), (5 + (1 << 32), 9)))
    assert torch.isfinite(m.noise(1, 1, torch.arange(TOKENS))).all()


def test_rows_without_a_token_are_never_chosen():
    values = torch.zeros(VOCAB)
    values[TOKENS:] = 29.0
    values[TOKENS - 1] = 1.0
    assert m.choose_on_cards(m.quarters(values), sampling(0.0), 0) == TOKENS - 1
    assert m.choose_on_cards(m.quarters(values), sampling(1.0, top_k=1), 3) == TOKENS - 1


# -- the check of the drafts ----------------------------------------------------------------------


def test_drafts_never_change_the_text():
    """The same text whether it is written token by token or with drafts that are right, wrong or missing."""
    law = rows(64, 400, 3)  # the row a token leads to: a toy model whose next logits hang on the last token
    rule = sampling(1.0, seed=11, top_p=0.95)

    def write(guess) -> list[int]:
        text = [0]
        while len(text) < 60:
            live = [text[-1], *guess(text)]
            text += m.check(torch.stack([law[t % 64] for t in live]), live[1:], rule, len(text) - 1).tokens
        return text[:60]

    alone = write(lambda text: [])
    right = write(lambda text: alone[len(text) : len(text) + 5])
    mixed = write(lambda text: [*alone[len(text) : len(text) + 2], 399, 1])
    assert alone == right == mixed and len(set(alone)) > 5


def test_check_counts():
    x = torch.zeros(4, 50)
    x[torch.arange(4), torch.tensor([3, 4, 5, 6])] = 9.0
    s = sampling(0.0)
    assert m.check(x, [3, 4, 5], s, 0).tokens == (3, 4, 5, 6)
    assert m.check(x, [3, 9, 5], s, 0).tokens == (3, 4)  # a right draft behind a wrong one counts for nothing
    assert m.check(x, [9, 4, 5], s, 0).kept == 0
    with pytest.raises(ValueError):
        m.check(x, [3], s, 0)


def test_temperature_0_ignores_filters():
    values = rows(1, 500, 5)[0]
    assert m.choose(values, sampling(0.0, top_k=5, top_p=0.5), 1) == int(values.argmax())


# -- spoiled on purpose: each fault must be seen by the comparison above ----------------------------


def test_spoiled_rules_are_seen(monkeypatch):
    rule = sampling(1.0, seed=3, top_k=30, top_p=0.9)
    batch = rows(25, 3001, 4)
    want = [decided(v, rule, i, 1) for i, v in enumerate(batch)]

    def differs() -> bool:
        return want != [decided(v, rule, i, CARDS) for i, v in enumerate(batch)]

    assert not differs()
    true_noise, true_cutoff, true_mass = m.noise, m.cutoff, m.mass
    faults = {
        "noise": lambda seed, place, t: true_noise(seed, place, t - t[0]),  # a card counts its tokens from 0
        "cutoff": lambda k, w, need: true_cutoff(k[:3], w[:3], need),  # one card's sums are lost
        "mass": lambda v, best: true_mass(v, float(v.max())),  # each card measures from its own best
    }
    for name, fault in faults.items():
        with monkeypatch.context() as patch:
            patch.setattr(m, name, fault)
            assert differs(), name
    with monkeypatch.context() as patch:
        patch.setattr(m, "noise", lambda seed, place, t: true_noise(seed, 0, t))  # the place is forgotten
        assert differs()
