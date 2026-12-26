# SPDX-License-Identifier: Apache-2.0
"""The head in two steps (drafting/kernels/inkling2_rank). Its library: models/inkling2/build.py --tests inkling2_rank.

The rows are the reference's final rows of the text `code`; the small copy is one that was learnt without that text (small.py, build/cases/rank/without-code-2). What a card must say is worked
out here from the head itself in FP64 and from the bytes of the small copy as inkling2_rank.h describes them; who wins, by the rule of models/inkling2/sampling.py over every token there is.
Kernels spoiled on purpose must fail. One card plays the four cards of stage C.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

import pytest
import torch
from safetensors import safe_open
from torch import Tensor

from drafting.kernels.inkling2_draft.draft import Ways
from drafting.kernels.inkling2_rank import rank as k
from drafting.kernels.inkling2_rank import small as prep
from models.inkling2 import shape as s
from models.inkling2.build import built
from models.inkling2.places import CASES, PACKS
from models.inkling2.sampling import noise, softcap

CARD = torch.device("cuda:0")
CLOSE = 1e-4  # two scores nearer than this may change places between two ways of adding: such a row is counted, not judged
SMALL = CASES / "rank/without-code-2"
torch.set_num_threads(1)


@pytest.fixture(scope="module")
def rows() -> Tensor:
    return prep.final_rows(["code"]).half()


@pytest.fixture(scope="module")
def board() -> k.Board:
    return k.Board(k.Library(built("inkling2_rank")), SMALL, PACKS, CARD)


def head_of(r: int) -> Tensor:
    with safe_open(PACKS / f"head.r{r}", "pt") as f:
        return f.get_tensor("head")


def tokens_of(r: int) -> int:
    return min(s.HEAD_ROWS, s.TOKENS - r * s.HEAD_ROWS)


def product(weights: Tensor, x: Tensor, held: bool) -> Tensor:
    """x [8][4608] times a card's weights in FP64, [8][tokens]; `held`: with the numbers that eleven bits hold of them."""
    out = []
    for a in range(0, len(weights), 4096):
        w = weights[a : a + 4096].to(CARD)
        out.append(x.to(CARD).double() @ (prep.held(w) if held else w.double()).T)
    return torch.cat(out, 1)


def opened(q: k.Quarter) -> Tensor:
    """The small copy's weights, FP32 [50256][4608], read out of its bytes with the words of inkling2_rank.h: block, turn, warp, then eight loads of 32 lanes of four words. They meet x * `size`, whose
    second factor is 4^(4 - place) for a pair at the FP16 place 4^place / 2^24: together one step in 2^16."""
    block, tile, warp = 80, 20, 18
    words = q.small.reshape(block, 10, warp, 2, 4, 32, 16).view(torch.int32).long()  # [block][turn][warp][tile of the turn][load][lane][word]
    out = torch.empty(80 * 20 * 32, s.HIDDEN, device=CARD)
    tokens = (torch.arange(block, device=CARD)[:, None] + 80 * torch.arange(tile, device=CARD)).mul(32)  # the first token of each tile
    place = (0, 1, 2, 3, 4, 2, 3, 4)
    for lane in range(32):
        held = 8 * ((lane >> 2) & 3) + (lane & 3) + 4 * (lane >> 4)
        for load in range(4):
            for word in range(4):
                w = words[:, :, :, :, load, lane, word].permute(0, 1, 3, 2).reshape(block, tile, warp)
                for i in range(16):
                    code = (w >> (i // 2 * 2 + 16 * (i % 2))) & 3
                    out[(tokens + held).reshape(-1)[:, None], torch.arange(warp, device=CARD) * 256 + load * 64 + word * 16 + i] = ((code.float() - 1.5) * 4.0 ** place[i // 2] / 2.0**24).reshape(-1, warp)
    return out[: s.HEAD_ROWS]


# -- the numbers -----------------------------------------------------------------------------------


def test_exact_scores_are_the_heads(board: k.Board, rows: Tensor) -> None:
    """Every token's exact score against FP64, on all four cards; what is no token is left alone."""
    x = rows[100:108]
    board.set(x, Ways(temperature=1.0, top_p=1.0, seed=1), pos=5)
    for r in board.cards:
        board.blank(r)
        board.launch(r, k.ALL)
        torch.cuda.synchronize()
        n = tokens_of(r)
        want = product(head_of(r)[:n], x, True)
        far = (board.scores[r][:, :n].double() - want).abs().max()
        assert far < 2e-4, (r, float(far))
        assert bool(board.scores[r][:, n:].isnan().all())
        plain = (product(head_of(r)[:n], x, False) - want).abs().max()
        print(f"card {r}: exact scores within {float(far):.1e} of FP64; eleven bits themselves are up to {float(plain):.1e} from the published weights")


def judged_guesses(board: k.Board, x: Tensor, how: Ways, pos: int, margin: float) -> list[str]:
    """A launch for the drafter: every token's score is the small copy's or the exact one, and whoever stands near the leader has the exact one."""
    wrong = []
    board.set(x, how, pos)
    for r in board.cards:
        q, n = board.quarter[r], tokens_of(r)
        board.blank(r)
        board.launch(r, k.GUESSES, margin)
        torch.cuda.synchronize()
        got = board.scores[r][1:, :n].double()
        exact = product(head_of(r)[:n], x, True)[1:]
        w = opened(q)[:n]
        z = (x.to(CARD).half() * q.size).double()  # rounded once to FP16, as in the kernel
        always = q.mend[:n, 1].isnan()
        rough = (z @ w.double().T * q.mend[:n, 0].double() - q.mend[:n, 1].double())[1:]
        is_exact, is_rough = (got - exact).abs() < 1e-3, (got - rough).abs() < 0.05
        if not bool((is_exact | is_rough).all()):
            wrong.append(f"card {r}: {int((~(is_exact | is_rough)).sum())} scores are neither the small copy's nor the head's")
        if bool(board.scores[r][0].isnan().logical_not().any()) or bool(board.scores[r][:, n:].isnan().logical_not().any()):
            wrong.append(f"card {r}: something was written where nothing belongs")
        g = torch.stack([noise(how.seed, pos + i, torch.arange(r * s.HEAD_ROWS, r * s.HEAD_ROWS + n, device=CARD)) for i in range(1, s.ROWS)]).double()
        value = 30 * torch.tanh((rough + q.bias[:n].double()) / 30) / how.temperature + g
        line = torch.where(always, -torch.inf, value).amax(1, keepdim=True) - margin / how.temperature
        must = (value > line + 0.1) | always
        if bool((must & ~is_exact).any()):
            wrong.append(f"card {r}: {int((must & ~is_exact).sum())} tokens near the leader without an exact score")
        listed = is_exact.all(0).sum()  # a token gets the exact scores of all seven rows at once; in one row 25 rough ones a card are as near by chance
        if listed > 1.5 * must.any(0).sum() + 300:  # a block may look before the last one has raised the bar
            wrong.append(f"card {r}: {int(listed)} tokens with exact scores, {int(must.any(0).sum())} stand near a leader")
        print(f"card {r}: {int(must.any(0).sum())} tokens stand near the leader of a row, {int(listed)} got exact scores; the small copy is {float((rough - exact)[:, ~always].std()):.2f} off")
    return wrong


def test_scores_for_the_drafter(board: k.Board, rows: Tensor) -> None:
    assert not (wrong := judged_guesses(board, rows[400:408], Ways(temperature=1.0, top_p=1.0, seed=77), 1000, k.MARGINS[k.GUESSES])), wrong
    assert not (wrong := judged_guesses(board, rows[900:908], Ways(temperature=0.6, top_p=1.0, seed=78), 9, 6.0)), wrong


# -- the winners -----------------------------------------------------------------------------------


@dataclass
class Seen:
    draws: int = 0
    unclear: int = 0
    wrong: list[str] = field(default_factory=list)
    late: int = 0  # winners from the last tenth of a card's tokens
    always: int = 0  # winners that are on the list of those which always get an exact score


def exact_scores(board: k.Board, x: Tensor) -> dict[int, Tensor]:
    board.set(x, Ways(temperature=1.0, top_p=1.0, seed=1), pos=5)
    for r in board.cards:
        board.launch(r, k.ALL)
    board.queue.synchronize()
    return {r: softcap(board.scores[r][:, : tokens_of(r)]) for r in board.cards}


def compare(board: k.Board, truth: dict[int, Tensor], x: Tensor, how: Ways, pos: int, live: int, seen: Seen, margin: float, prompt: bool = False) -> None:
    """The four cards' best entries, put together, against the choice over all tokens."""
    n = 1 if prompt else live
    board.set(x, how, pos, live, prompt)
    for r in board.cards:
        board.launch(r, k.VERDICT, margin, prompt)
    got = [board.entries(r) for r in board.cards]
    score, token = torch.stack([g[0] for g in got])[:, :n], torch.stack([g[1] for g in got])[:, :n]
    top = score.argmax(0)
    chosen = token.gather(0, top[None])[0]
    values = torch.cat([truth[r] for r in board.cards], 1)[:n]
    first = pos + (live if prompt else 1)
    if how.temperature > 0:
        tokens = torch.arange(s.TOKENS, device=CARD)
        values = values / how.temperature + torch.stack([noise(how.seed, first + i, tokens) for i in range(n)])
    best, at = values.topk(2, 1)
    clear = best[:, 0] - best[:, 1] > CLOSE
    off = clear & (chosen != at[:, 0])
    near = (score.amax(0) - best[:, 0]).abs() < 1e-3 * best[:, 0].abs().clamp_min(1)
    seen.draws += n
    seen.unclear += int((~clear).sum())
    seen.late += int((at[:, 0] % s.HEAD_ROWS >= 18 * 80 * 32).sum())
    marks = torch.cat([board.quarter[r].mend[: tokens_of(r), 1].isnan() for r in board.cards])
    seen.always += int(marks[at[:, 0]].sum())
    for i in off.nonzero()[:, 0].tolist():
        seen.wrong.append(f"seed {how.seed}, temperature {how.temperature:.1f}, place {first + i}: chose {int(chosen[i])}, right is {int(at[i, 0])} ({float(best[i, 0]):.4f} before {float(best[i, 1]):.4f})")
    if bool((clear & ~near).any()):
        seen.wrong.append(f"seed {how.seed}: the best entry's score is {float(score.amax(0)[0])}, right is {float(best[0, 0])}")


def winners(board: k.Board, rows: Tensor, sets: int, margin: float = k.MARGINS[k.VERDICT]) -> Seen:
    seen, dice = Seen(), torch.Generator().manual_seed(11)
    draw = lambda n: int(torch.randint(0, n, (1,), generator=dice))  # noqa: E731
    for i in range(sets):
        x = rows[torch.randperm(len(rows), generator=dice)[: s.ROWS]]
        truth = exact_scores(board, x)
        for j, t in enumerate((0.0, 0.7, 1.0, 1.0, 1.0, 1.0, 1.5, 1.5)):
            compare(board, truth, x, Ways(temperature=t, top_p=1.0, seed=draw(2**62)), draw(200_000), s.ROWS if j else 1 + draw(8), seen, margin, prompt=j == 5)
        if len(seen.wrong) > 20:
            break
    return seen


def test_winners_over_all_tokens(board: k.Board, rows: Tensor) -> None:
    seen = winners(board, rows, 150)
    print(f"{seen.draws} rows chosen, {seen.unclear} too close to call, {seen.late} winners among each card's last tokens, {seen.always} among those that always get exact scores")
    assert seen.draws > 6000 and seen.unclear < seen.draws / 200 and seen.late and seen.always
    assert not seen.wrong, "\n".join(seen.wrong[:8])


def test_many_near_the_leader(board: k.Board, rows: Tensor) -> None:
    """A margin that lists hundreds of tokens in a block: several lots."""
    seen = winners(board, rows, 6, margin=22.0)
    assert not seen.wrong, "\n".join(seen.wrong[:8])


def test_the_law(board: k.Board, rows: Tensor) -> None:
    """How often each token is chosen, against the softmax of the head's own FP64 scores: the words' law is the model's. Three rows, 40,000 draws each."""
    heads = [head_of(r) for r in board.cards]
    entropy = []
    pool = rows[torch.arange(3, len(rows), 40)]
    scores = torch.cat([torch.cat([product(heads[r][: tokens_of(r)], pool[a : a + 8], False) for r in board.cards], 1) for a in range(0, len(pool), 8)])
    law = torch.softmax(30 * torch.tanh(scores / 30), 1)
    entropy = -(law * law.clamp_min(1e-300).log()).sum(1)
    for pick in entropy.argsort()[torch.tensor([len(pool) // 2, 3 * len(pool) // 4, len(pool) - 2])].tolist():
        p, draws, chosen = law[pick], 40_000, []
        how = Ways(temperature=1.0, top_p=1.0, seed=991 + pick)
        for i in range(draws // s.ROWS):
            board.set(pool[pick].expand(s.ROWS, -1), how, pos=i * s.ROWS)
            for r in board.cards:
                board.launch(r, k.VERDICT)
            got = [board.entries(r) for r in board.cards]
            chosen.append(torch.stack([g[1] for g in got]).gather(0, torch.stack([g[0] for g in got]).argmax(0)[None])[0])
        count = torch.bincount(torch.cat(chosen).long(), minlength=s.TOKENS).double()
        often = p * draws >= 8  # every token that must come at least eight times, and all others together
        want, have = torch.cat([p[often], p[~often].sum()[None]]) * draws, torch.cat([count[often], count[~often].sum()[None]])
        chi = float(((have - want).square() / want.clamp_min(1e-9)).sum())
        free = len(want) - 1
        print(f"row {pick}: entropy {float(entropy[pick]):.2f} nats, {free + 1} classes, chi-square {chi:.1f} for {free} degrees of freedom")
        assert chi < free + 5 * (2 * free) ** 0.5 + 10, (chi, free)


def test_filters_get_every_exact_score(board: k.Board, rows: Tensor) -> None:
    """A slot with top-p, top-k or min-p: the verdict sorts all tokens, so it gets all of them."""
    x = rows[700:708]
    truth = exact_scores(board, x)
    for how in (Ways(temperature=1.0, top_p=0.9, seed=5), Ways(temperature=0.8, top_p=1.0, top_k=40, seed=5), Ways(temperature=1.0, top_p=1.0, min_p=0.05, seed=5)):
        for prompt in (False, True):
            board.set(x, how, 50, s.ROWS, prompt)
            n = 1 if prompt else s.ROWS
            for r in board.cards:
                board.blank(r)
                board.launch(r, k.VERDICT, prompt=prompt)
                torch.cuda.synchronize()
                assert torch.equal(softcap(board.scores[r][:n, : tokens_of(r)]), truth[r][:n])
                assert bool(board.scores[r][n:].isnan().all())


def test_dead_rounds_touch_nothing(board: k.Board, rows: Tensor) -> None:
    how = Ways(temperature=1.0, top_p=1.0, seed=5)
    for live, prompt, after in ((0, False, -1), (0, True, -1), (300, True, 77)):
        board.set(rows[:8], how, 50, live, prompt, after)
        for r in board.cards:
            board.blank(r)
            before = board.room[r].clone()
            for what in (k.VERDICT, k.GUESSES, k.ALL):
                board.launch(r, what, prompt=prompt)
            torch.cuda.synchronize()
            assert torch.equal(before, board.room[r]) and bool(board.scores[r].isnan().all())


@pytest.mark.parametrize("n", range(1, 12))
def test_spoiled_builds_fail(rows: Tensor, n: int) -> None:
    """1 the last tokens of a block are never listed; 2 only leaders get exact scores; 3 ranked without the noise; 4 the list of those that always get exact scores forgotten; 5 exact scores of
    the row as the small copy wants it; 6 a warp's part left out; 7 three of a word's eight pairs read at the wrong bits; 8 the noise of the place before; 9 one lot and no more; 10 the bar of the
    launch before; 11 a code taken for itself, not for 1.5 less."""
    b = k.Board(k.Library(built("inkling2_rank", f"BREAK={n}")), SMALL, PACKS, CARD)
    wrong = winners(b, rows, 40).wrong or winners(b, rows, 4, margin=22.0).wrong
    wrong = wrong or judged_guesses(b, rows[400:408], Ways(temperature=1.0, top_p=1.0, seed=77), 1000, k.MARGINS[k.GUESSES])
    print(n, Counter(w.split(":")[0].split(",")[0] for w in wrong).most_common(3), wrong[:2])
    assert wrong
