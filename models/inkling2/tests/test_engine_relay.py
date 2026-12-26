# SPDX-License-Identifier: Apache-2.0
"""The stages one after another: what they are given to do, what crosses between them, and the judgment of what they leave. No card is needed.

What the relay makes of the real weights is checked on the cards by relay.py and judge.py themselves, against the maker's FP32.
"""
import argparse
import json
import sys
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from models.inkling2 import shape as s
from models.inkling2.engine import against, handoff, judge, looked
from models.inkling2.engine.engine import Conversation, named
from models.inkling2.engine.handoff import Ledger
from models.inkling2.engine import relay as program
from models.inkling2.engine.relay import Arm, fitting, passes, sized
from models.inkling2.engine.stage import nothing
from models.inkling2.sampling import choose, noise
from models.inkling2.talk import Sampling

TEXT = list(range(100, 154))  # 54 tokens, the window its last 16 rows, as in the maker's test


@pytest.fixture(params=["read", "rounds1", "wrote", "rounds8", "rounds2", "rounds3", "guessed", "few"])
def one(request):
    return next(p for p in passes(TEXT, 38, 24) if p.name == request.param)


def test_every_pass_feeds_the_text(one):
    """Taken by hand as a conversation does it: what stands is the text, without a gap, up to its end."""
    chat = [] if one.fresh else TEXT[:38]
    for p in one.pieces:
        assert p.at == len(chat)
        chat += p.tokens[: p.stand]
    assert chat == TEXT


def test_a_wrong_guess_is_the_first_behind_what_stands(one):
    for p in one.pieces:
        true = TEXT[p.at : p.at + len(p.tokens)]
        wrong = [i for i, (a, b) in enumerate(zip(p.tokens, true)) if a != b]
        assert wrong == ([p.stand] if p.stand < len(p.tokens) else [])
        assert one.name in ("guessed", "few") or not wrong


def test_the_rounds_have_the_sizes_that_count(one):
    sizes = {len(p.tokens) for p in one.pieces}
    assert {"read": {54}, "rounds1": {1}, "wrote": {24, 1}, "rounds8": {8, 6}, "rounds2": {2}, "rounds3": {3, 1}, "guessed": {8, 3, 2}, "few": {4, 3, 2, 1}}[one.name] == sizes


def test_a_long_text_is_read_in_the_chunks_given_and_goes_back_to_its_window():
    text = list(range(5124))
    long = {p.name: p for p in passes(text, 5108, 5124, [sized(word) for word in ("1024", "256:200", "4096")])}
    assert [(p.at, len(p.tokens), p.stand, p.rows) for p in long["read"].pieces] == [(0, 1024, 1024, 1024), (1024, 200, 200, 256), (1224, 3900, 3900, 4096)]
    assert [t for p in long["read"].pieces for t in p.tokens] == text
    assert not long["rounds8"].fresh and [p.at for p in long["rounds8"].pieces] == [5108, 5116]
    with pytest.raises(ValueError, match="hold 5120 tokens"):
        passes(text, 5108, 5124, [sized("4096"), sized("1024")])
    for wrong in ("100", "256:300", "256:0"):
        with pytest.raises(argparse.ArgumentTypeError):
            sized(wrong)


@pytest.mark.parametrize("n, sizes", [(1, [(64, 1)]), (64, [(64, 64)]), (348, [(512, 348)]), (4096, [(4096, 4096)]), (4097, [(4096, 4096), (64, 1)]),
                                      (10529, [(4096, 4096), (4096, 4096), (4096, 2337)])])
def test_chunks_that_fit_a_text(n, sizes):
    assert fitting(n) == sizes and [p.rows for p in passes(list(range(n)), n - 1, n)[0].pieces] == [size for size, _ in sizes]


def test_no_way_back_beyond_the_rings():
    """32 rows of history, 3 of them needed before the first row that is fed again."""
    passes(list(range(67)), 38, 24)
    with pytest.raises(ValueError, match="32 rows"):
        passes(list(range(68)), 38, 24)


def test_an_arm_may_have_passes_of_its_own():
    assert Arm.of("kernels", ["read", "wrote"]) == Arm("kernels", frozenset({"read", "wrote"}))
    assert Arm.of("plain:read,rounds1", ["wrote"]) == Arm("plain", frozenset({"read", "rounds1"}))
    for wrong in ("fast", "plain:", "plain:reading"):
        with pytest.raises(ValueError, match="an arm is one of"):
            Arm.of(wrong, ["read"])


def texts(folder, *names: str) -> list[str]:
    """Texts of 40 tokens, the last 10 of them an answer."""
    for name in names:
        (folder / f"{name}.json").write_text(json.dumps({"name": name, "tokens": list(range(40)), "written": 10, "windows": [[24, 40]]}))
    return [str(folder / f"{name}.json") for name in names]


def test_every_arm_does_all_its_work_with_every_text(tmp_path, monkeypatch, capsys):
    """One load, both texts through the first arm, its kernels exchanged, both texts through the second one; and once more only what is not there yet."""
    did: list[str] = []
    engine = SimpleNamespace(speaks=True, stages=[SimpleNamespace(layers=range(2))], between=lambda come, go: None)
    monkeypatch.setattr(program, "memory", lambda engine: "")
    monkeypatch.setattr(program, "exchange", lambda engine, write, read, libs, bits: did.append("exchange"))
    monkeypatch.setattr(program, "run", lambda engine, work, text, slot, folder, drafts: did.append(f"{folder.parent.name} {folder.name}: {' '.join(p.name for p in work)}") or {"read": []})
    monkeypatch.setattr(program.Wanted, "engine", lambda wanted, slots, cap, largest, stages: did.append(f"load for {largest} rows") or engine)
    words = ["relay.py", str(tmp_path / "out"), "--text", *texts(tmp_path, "a", "b"), "--stages", "0", "--last", "2", "--here", "0", "--libs", ".", "--arms", "plain:read", "kernels:read,rounds1", "--go-on"]
    monkeypatch.setattr(sys, "argv", words)
    assert program.main() == 0
    assert did == ["load for 64 rows", "a plain: read", "b plain: read", "exchange", "a kernels: read rounds1", "b kernels: read rounds1"]
    (tmp_path / "out/b/kernels/stage0.done").unlink()
    did.clear()
    assert program.main() == 0 and did == ["load for 64 rows", "exchange", "b kernels: read rounds1"]


def test_a_run_goes_on_where_the_one_before_was_ended(tmp_path, monkeypatch):
    """Six stages, two texts. A stage counts as done when all that is asked of it has been: the first run is ended in the second arm of stage 2, at the second text."""
    words = ["relay.py", str(tmp_path / "out"), "--text", *texts(tmp_path, "a", "b"), "--stages", *"012345", "--last", "6", "--here", *"012345", "--in-turn", "--go-on", "--libs", ".",
             "--arms", "plain:read", "kernels"]
    begun: list[int] = []

    def ended_at(stop: int):
        def one_group(wanted, stages, texts, slot, folder, arms, go_on, drafts):
            assert go_on and slot == 0 and not drafts
            begun.append(stages[0])
            for arm in arms:
                for text in texts:
                    if (stages[0], arm.name, text.name) == (stop, "kernels", "b"):
                        raise TimeoutError
                    arm.mark(folder / text.name, stages[0]).parent.mkdir(parents=True, exist_ok=True)
                    arm.mark(folder / text.name, stages[0]).write_text(" ".join(arm.passes))
        return one_group

    monkeypatch.setattr(sys, "argv", words)
    monkeypatch.setattr(program, "relay", ended_at(2))
    with pytest.raises(TimeoutError):
        program.main()
    monkeypatch.setattr(program, "relay", ended_at(6))
    assert program.main() == 0
    assert begun == [0, 1, 2, 2, 3, 4, 5]
    monkeypatch.setattr(sys, "argv", [*words, "moves"])  # an arm more: nothing of it is there yet
    begun.clear()
    assert program.main() == 0 and begun == [0, 1, 2, 3, 4, 5]


def roads(n: int) -> list[list[torch.Tensor]]:
    return [[torch.full((2, 3), n + r / 8), torch.full((0, 4), 0.0, dtype=torch.float16), torch.full((5,), n * 8 + r, dtype=torch.int32)] for r in range(s.CARDS)]


def test_a_ledger_gives_back_what_crossed(tmp_path):
    ledger = Ledger()
    for n in range(12):  # more than nine, so that names sorted as text would come in another order
        ledger.add(f"crossing {n}", roads(n))
    ledger.save(tmp_path / "border")
    back = Ledger.load(tmp_path / "border")
    for n in range(12):
        for given, want in zip(back.next(f"crossing {n}"), roads(n), strict=True):
            for a, b in zip(given, want, strict=True):
                assert a.dtype == b.dtype and a.shape == b.shape and torch.equal(a, b)
    with pytest.raises(EOFError):
        back.next("crossing 12")


def test_stages_with_different_work_are_told_apart():
    ledger, text = Ledger(), [5, 6, 7, 8]
    ledger.add(named(Conversation(0, text[:2]), text[2:]), roads(0))
    for other in (named(Conversation(0, text[:2]), [7, 9]), named(Conversation(0, [5, 5]), text[2:]), named(Conversation(1, text[:2]), text[2:]), named(Conversation(0, text[:1]), text[1:])):
        with pytest.raises(ValueError, match="expects"):
            ledger.next(other)
    ledger.next(named(Conversation(0, [5, 6]), [7, 8]))


@pytest.mark.parametrize("sends, takes, kept", [(True, True, Ledger()), (True, False, None), (False, True, None)])
def test_a_border_needs_its_ledger_exactly_when_a_side_is_missing(monkeypatch, sends, takes, kept):
    monkeypatch.setattr(handoff, "Road", lambda size, seconds: None)  # pinned memory needs a card
    border = handoff.Border(1, 1.0, sends, takes)
    border.kept = kept
    with pytest.raises(ValueError, match="ledger"):
        border.cross("a round", lambda r: [], lambda r: [])


# The judgment: a golden folder of two layers and one quantity, by hand


def golden(folder, off: float) -> None:
    """Rows 2 and 3 of a text; FP32 has ones, the maker's BF16 run is `off` away from them."""
    ones, pick = torch.ones(2, 4), torch.arange(8, dtype=torch.int32).repeat(2, 1)
    for layer in range(2):
        true = {"partial_in": ones, "partial_out": ones.clone(), "pick": pick, "gap": torch.full((2,), 1e-3), "route_score": torch.zeros(2, s.EXPERTS)}
        save_file(true, folder / f"L{layer:02d}.w00002.safetensors")
        save_file({"route_score": torch.full((2, 2, s.EXPERTS), 1e-4)}, folder / f"L{layer:02d}.w00002.bf16.safetensors")
        save_file({"pick": torch.arange(8, dtype=torch.int32).repeat(4, 1), "gap": torch.tensor([1e-3, 5e-5, 1e-3, 1e-3])}, folder / f"L{layer:02d}.all.safetensors")
        noise = {"partial_in": torch.full((2, 2), off), "partial_out": torch.full((2, 2), off), "all.pick": torch.zeros(2, 4, dtype=torch.int32), "rows": torch.tensor([2, 3])}
        save_file(noise, folder / f"L{layer:02d}.noise.safetensors")
    ids, logits = torch.tensor([[9, 8, 7, 6, 5]] * 4), torch.tensor([[20.0, 19.9, 5.0, 4.0, 3.0]] * 4)
    save_file({"top5_token": ids, "top5_logit": logits, "free.top5_token": ids.clone(), "free.top5_logit": logits + 0.15}, folder / "end.safetensors")


def left(folder, stage: int, came: tuple[float, float], went: tuple[float, float], pick: int = 0, early: int | None = None) -> None:
    """What stage `stage`, one layer, leaves of a pass. came, went: how far each row of the window is off before and behind the layer. early: a row before the window that
    has taken another expert."""
    kept = {name: torch.ones(2, 4) + torch.tensor(off)[:, None] for name, off in (("partial_in", came), ("partial_out", went))}
    kept["pick"] = torch.arange(8, dtype=torch.float32).repeat(2, 1) + pick
    picks = torch.cat([torch.arange(4, dtype=torch.int32)[:, None], torch.arange(8, dtype=torch.int32).repeat(4, 1)], dim=1)
    if early is not None:
        picks[early, 8] = 99
    save_file({f"L{stage:02d}.{name}": t for name, t in kept.items()} | {f"L{stage:02d}.picks": picks}, folder / f"stage{stage}.read.safetensors")


NEAR, FAR = (0.001, 0.001), (0.02, 0.02)  # his BF16 run is 0.01 off


@pytest.mark.parametrize("case, code, says", [
    ("right", 0, "ALL RIGHT"), ("a stage missing", 2, "1 of 2 layers"), ("too far off", 1, "OUTSIDE"), ("other experts without need", 1, "NOT A CLOSE CALL"),
    ("another word that was close", 0, "leads by 0.100"), ("another word", 1, "NOT A CLOSE CALL"), ("no words", 2, "words not there")])
def test_the_judgment(tmp_path, monkeypatch, capsys, case, code, says):
    """The words of a case say what is wrong with it."""
    (tmp_path / "golden/t").mkdir(parents=True), (tmp_path / "run").mkdir()
    golden(tmp_path / "golden/t", 0.01)
    (tmp_path / "t.json").write_text(json.dumps({"name": "t", "tokens": [1, 2, 3, 4], "windows": [[2, 4]]}))
    left(tmp_path / "run", 0, NEAR, NEAR)
    if case != "a stage missing":
        left(tmp_path / "run", 1, *([FAR, FAR] if case == "too far off" else [NEAR, NEAR]), pick=case == "other experts without need")
    best = {"another word that was close": [8, 9, 7, 6, 5], "another word": [7, 9, 8, 6, 5]}.get(case, [9, 8, 7, 6, 5])
    if case != "no words":
        (tmp_path / "run/words.json").write_text(json.dumps({"read": [[row, best, [20.0, 19.0, 5.0, 4.0, 3.0]] for row in range(4)]}))
    assert judgment(tmp_path, monkeypatch) == code
    assert says in capsys.readouterr().out


def judgment(folder, monkeypatch) -> int:
    monkeypatch.setattr(s, "LAYERS", 2)
    monkeypatch.setattr(sys, "argv", ["judge.py", str(folder / "run"), "--text", str(folder / "t.json"), "--golden", str(folder / "golden"), "--passes", "read", "--layers", "2"])
    return judge.main()


@pytest.mark.parametrize("early, off, code, says", [
    (None, (0.02, 0.001), 1, "OUTSIDE"),  # one row is too far off and nothing before the window explains it
    (1, (0.02, 0.001), 0, "chose otherwise in close calls: 1 in layer 0"),  # row 1 took another expert in layer 0, where his BF16 scores are as far off as the ninth one lacked
    (1, FAR, 1, "OUTSIDE"),  # that explains a row, not all of them
    (0, NEAR, 1, "row 0: the ninth score lacks 1.0e-03")])  # row 0 had no reason
def test_a_row_before_the_window_took_another_expert(tmp_path, monkeypatch, capsys, early, off, code, says):
    (tmp_path / "golden/t").mkdir(parents=True), (tmp_path / "run").mkdir()
    golden(tmp_path / "golden/t", 0.01)
    (tmp_path / "t.json").write_text(json.dumps({"name": "t", "tokens": [1, 2, 3, 4], "windows": [[2, 4]]}))
    (tmp_path / "run/words.json").write_text(json.dumps({"read": [[row, [9, 8, 7, 6, 5], [20.0, 19.0, 5.0, 4.0, 3.0]] for row in range(4)]}))
    left(tmp_path / "run", 0, NEAR, off, early=early)
    left(tmp_path / "run", 1, off, off, early=early)
    assert judgment(tmp_path, monkeypatch) == code
    assert says in capsys.readouterr().out


@pytest.mark.parametrize("own, wrong, says", [
    ([9, 9, 9], 0, "as far as place 3"),  # the text goes on with 9, 9 after place 1 and then ends; FP32's best is 9 everywhere
    ([9, 7, 5], 1, "as far as place 2"),  # another word at place 3, no close call; what follows it is not compared
    ([9, 8, 5], 0, "as far as place 2")])  # another one that was close
def test_the_models_own_words(tmp_path, capsys, own, wrong, says):
    golden(tmp_path, 0.01)
    rows = [(1 + i, [t, *(x for x in (9, 8, 7, 6, 5) if x != t)], [20.0, 19.0, 5.0, 4.0, 3.0]) for i, t in enumerate(own)]
    assert judge.answer(tmp_path, [1, 2, 9, 9], rows) == wrong
    assert says in capsys.readouterr().out


# Many rows: the numbers count (many.py)


def long_text(folder, others: tuple[int, int], sum_off: float, words: int, chance: float = -1.0) -> None:
    """Twelve rows through two layers, one a stage, the window the last two; as FP32 has them but for: others[layer] rows with another expert, the running sum of all rows
    between the two, the likeliest word of `words` rows, and the logarithm of the chance of the text's next word, which is -1 in FP32. The maker's BF16 run has two rows
    with others in each layer, is 0.01 off everywhere and says another word twice."""
    golden, run, rows = folder / "golden/t", folder / "run", torch.arange(12)
    golden.mkdir(parents=True), run.mkdir()
    ones, pick, ids, logits = torch.ones(12, 4), torch.arange(8, dtype=torch.int32).repeat(12, 1), torch.tensor([[9, 8, 7, 6, 5]] * 12), torch.tensor([[20.0, 19.0, 5.0, 4.0, 3.0]] * 12)
    of_two = (rows < 2)[None].repeat(2, 1)
    for layer in range(2):
        save_file({"partial_in": ones, "pick": pick, "gap": torch.full((12,), 0.5)}, golden / f"L{layer:02d}.all.safetensors")  # no call is close
        save_file({"partial_in": ones[10:].clone(), "partial_out": ones[10:].clone(), "pick": pick[10:].clone(), "gap": torch.full((2,), 0.5), "route_score": torch.zeros(2, s.EXPERTS)},
                  golden / f"L{layer:02d}.w00010.safetensors")
        save_file({"route_score": torch.full((2, 2, s.EXPERTS), 1e-4)}, golden / f"L{layer:02d}.w00010.bf16.safetensors")
        save_file({"partial_in": torch.full((2, 2), 0.01), "partial_out": torch.full((2, 2), 0.01), "rows": torch.tensor([10, 11]), "all.partial_out": torch.full((2, 12), 0.01),
                   "all.pick": of_two.int()}, golden / f"L{layer:02d}.noise.safetensors")
        picks = torch.cat([rows.int()[:, None], pick], dim=1)
        picks[: others[layer], 8] = 99
        near = torch.full((2, 4), 1.001)
        save_file({f"L{layer:02d}.partial_in": near, f"L{layer:02d}.partial_out": near.clone(), f"L{layer:02d}.pick": pick[10:].float(), f"L{layer:02d}.picks": picks},
                  run / f"stage{layer}.read.safetensors")
    swapped = torch.tensor([[8, 9, 7, 6, 5]])
    save_file({"top5_token": ids, "top5_logit": logits, "free.top5_token": torch.where(of_two[0][:, None], swapped, ids), "free.top5_logit": logits + 0.1,
               "log_chance_of_next": torch.full((12,), -1.0), "free.log_chance_of_next": torch.full((12,), -1.01)}, golden / "end.safetensors")
    ledger, chat = Ledger(), Conversation(0, [])
    for size, live in ((8, 5), (8, 7), (8, 5)):  # the text in two chunks, neither full; then its beginning once more, for another pass
        if len(chat.tokens) == 12:
            del chat.tokens[:]
        tokens = [1] * live
        ledger.add(f"chunk of {size} rows, {named(chat, tokens)}, into stage 1", [[torch.full((2, 4), 1 + sum_off), torch.zeros(1)] for _ in range(s.CARDS)])
        chat.tokens += tokens
    ledger.save(run / "border1.safetensors")
    said = [[row, *(([8, 9, 7, 6, 5], [19.0, 20.05, 5.0, 4.0, 3.0]) if row < words else ([9, 8, 7, 6, 5], [20.05, 19.0, 5.0, 4.0, 3.0]))] for row in range(12)]  # each off by 0.05
    (run / "words.json").write_text(json.dumps({"read": said}))
    (run / "chances.json").write_text(json.dumps({"read": [[row, chance] for row in range(11)]}))
    (folder / "t.json").write_text(json.dumps({"name": "t", "tokens": [1] * 12, "windows": [[10, 12]]}))


@pytest.mark.parametrize("others, sum_off, words, chance, code, says", [
    ((2, 2), 0.005, 2, -1.005, 0, "of 12 rows those with other experts than FP32's, layers 0 to 1: ours 2 2   BF16 2 2\n"),  # no call was close, and that says nothing among so many
    ((2, 3), 0.005, 2, -1.005, 1, "layers 0 to 1: ours 2 3   BF16 2 2   OUTSIDE"),
    ((0, 0), 0.02, 0, -1.005, 1, "the running sum of 12 rows into layer 1 (50%, 90%, 99% of them): ours 2.00e-02 2.00e-02 2.00e-02   BF16 1.00e-02 1.00e-02 1.00e-02   OUTSIDE"),
    ((0, 0), 0.005, 3, -1.005, 1, "likeliest tokens of 12 that are others than FP32's: ours 3   BF16 2   OUTSIDE"),
    ((0, 0), 0.005, 0, -1.02, 1, "that logarithm is off (mean, 50%, 90%, 99% of the rows): ours 2.00e-02 2.00e-02 2.00e-02 2.00e-02   BF16 1.00e-02 1.00e-02 1.00e-02 1.00e-02   OUTSIDE")])
def test_many_rows_are_judged_by_their_numbers(tmp_path, monkeypatch, capsys, others, sum_off, words, chance, code, says):
    for module in (against, judge):
        monkeypatch.setattr(module, "MANY", 10)
    long_text(tmp_path, others, sum_off, words, chance)
    assert judgment(tmp_path, monkeypatch) == code
    said = capsys.readouterr().out
    assert says in said and said.count("OUTSIDE") == code


def test_behind_many_strayed_rows_only_numbers_count(tmp_path, monkeypatch, capsys):
    """Six of the ten rows before the window have had other experts from layer 0 on: what a single quantity of layer 1 is off then says nothing."""
    for module in (against, judge):
        monkeypatch.setattr(module, "MANY", 10)
    long_text(tmp_path, (6, 6), 0.005, 0)
    assert judgment(tmp_path, monkeypatch) == 1
    said = capsys.readouterr().out
    assert "6 of the 10 rows before the window and 0 of its own 2 have had other experts: layers 1 to 1 by numbers only" in said and "ours 6 6   BF16 2 2   OUTSIDE" in said


def last_board(monkeypatch) -> tuple[SimpleNamespace, torch.Tensor]:
    """Four cards with a quarter of the head each, the last quarter only half in use, behind a chunk of 300 rows; and the logits from the whole head at once, in FP64."""
    monkeypatch.setattr(s, "HEAD_ROWS", 10), monkeypatch.setattr(s, "TOKENS", 35)
    head, x = torch.randn(40, 6), torch.randn(300, 6)
    cards = [SimpleNamespace(r=r, device=torch.device("cpu")) for r in range(4)]
    stage = SimpleNamespace(cards=cards, weights=SimpleNamespace(end=lambda r: SimpleNamespace(head=head[10 * r : 10 * r + 10])),
                            chunks={300: [SimpleNamespace(feature=[None, x[75 * r : 75 * r + 75]]) for r in range(4)]})
    return SimpleNamespace(stages=[stage]), s.LOGIT_CAP * torch.tanh((x.double() @ head.double().T)[:, :35] / s.LOGIT_CAP)


def test_the_chance_of_the_texts_own_next_token(monkeypatch):
    """290 of the rows have a next token."""
    (engine, logits), following = last_board(monkeypatch), torch.randint(0, 35, (290,)).tolist()
    want = torch.log_softmax(logits[:290], dim=1)[torch.arange(290), torch.tensor(following)]
    assert torch.allclose(torch.tensor(program.chances(engine, 300, following), dtype=torch.float64), want, atol=1e-5)


def own_and_his(folder) -> tuple[program.Text, program.Text]:
    """Fifty tokens, thirty of them an answer: written by the model itself, and the same text as a person's. Both with a chunk of 256 rows named for them."""
    said = {"name": "t", "tokens": list(range(50)), "written": 30, "windows": [[34, 50]]}
    (folder / "his.json").write_text(json.dumps(said)), (folder / "own.json").write_text(json.dumps(said | {"temperature": 1.0, "seed": 5}))
    return tuple(program.Text.of(folder / f"{name}.json", [(256, 256)]) for name in ("own", "his"))


def test_the_models_own_text_is_only_read_in_chunks_that_fit_it(tmp_path):
    """A person's text is also written from the prompt on, 30 rounds of one row."""
    own, his = own_and_his(tmp_path)
    assert [len(one.pieces) for one in his.passes if one.name == "wrote"] == [31] and his.passes[0].pieces[0].rows == 256
    assert [(one.name, [(p.tokens, p.rows) for p in one.pieces]) for one in own.passes] == [("read", [(list(range(50)), 64)])] and own.own == Sampling(1.0, 1.0, 0, 0.0, 5)


def test_of_the_models_own_text_the_words_are_kept_and_nothing_of_the_launches(tmp_path, monkeypatch, capsys):
    """Where place 26 is drawn as another word now, half a step ahead of the one that stands there."""
    probes, asked, (own, his) = [], [], own_and_his(tmp_path)

    def read(chat, tokens, sizes, which):
        probes.append(engine.probe)
        asked.append(which)
        chat.tokens += tokens
        return [SimpleNamespace(ids=[1, 2, 3, 4, 5], logits=[5.0, 4.0, 3.0, 2.0, 1.0]) for _ in tokens]

    engine = SimpleNamespace(start=lambda slot: Conversation(slot, []), read=read, speaks=True, stages=[SimpleNamespace(index=0, layers=range(2))])
    monkeypatch.setattr(program, "chances", lambda engine, rows, following: [-1.0] * len(following))
    monkeypatch.setattr(program, "drawn", lambda engine, rows, some, at, how, stood: [(99, 0.5) if at + row + 1 == 26 else (t, 0.0) for row, t in zip(some, stood, strict=True)])
    for text in (own, his):
        (tmp_path / "out" / text.name / "plain").mkdir(parents=True, exist_ok=True)
        program.run(engine, text.passes[:1], text, 0, tmp_path / "out/t/plain", False)
        kept = {file.name for file in (tmp_path / "out/t/plain").iterdir()}
        assert kept == {"drawn.json"} | ({"chances.json", "stage0.read.safetensors"} if text is his else set())
    assert probes[0] is nothing and isinstance(probes[1], against.Capture) and asked == [program.Rows.NONE, program.Rows.ALL]  # the head goes over the rows of the answer only
    assert json.loads((tmp_path / "out/t/plain/drawn.json").read_text()) == [[place, place, 99 if place == 26 else place, 0.5 if place == 26 else 0.0] for place in range(20, 50)]
    monkeypatch.setattr(sys, "argv", ["looked.py", str(tmp_path / "out"), "--text", str(tmp_path / "own.json")])
    assert looked.main() == 0 and "t: 1 of 30 words are others now, 0.5 behind at place 26" in capsys.readouterr().out


def test_every_answer_of_a_chat_is_drawn_again_by_its_own_seed(tmp_path, monkeypatch):
    """A chat of 5,000 tokens with three answers: one ends in the first chunk, one goes over from the first to the second, the last word of the third is the text's last one."""
    given, asked = [[10, 5, 1.0, 7], [4090, 10, 1.0, 8], [4990, 10, 0.0, 9]], []
    (tmp_path / "chat.json").write_text(json.dumps({"name": "chat", "tokens": [t % 1000 for t in range(5000)], "written": 10, "windows": [[4984, 5000]], "temperature": 0.0, "seed": 9, "answers": given}))
    text = program.Text.of(tmp_path / "chat.json", [])
    assert text.own.seed == 9 and [p.rows for p in text.passes[0].pieces] == [4096, 1024]

    def read(chat, tokens, sizes, which):
        chat.tokens += tokens
        return [SimpleNamespace(ids=[1] * 5, logits=[1.0] * 5) for _ in tokens]

    engine = SimpleNamespace(start=lambda slot: Conversation(slot, []), read=read, speaks=True, stages=[SimpleNamespace(index=0, layers=range(2))])
    monkeypatch.setattr(program, "chances", lambda engine, rows, following: [-1.0] * len(following))
    monkeypatch.setattr(program, "drawn", lambda engine, rows, some, at, how, stood: asked.extend((how.seed, at + row + 1) for row in some) or [(t, 0.0) for t in stood])
    program.run(engine, text.passes[:1], text, 0, tmp_path, False)
    places = [(seed, place) for start, n, _, seed in given for place in range(start, start + n)]
    assert sorted(asked) == places  # every word once, by the seed of its own answer
    assert sorted(place for place, *_ in json.loads((tmp_path / "drawn.json").read_text())) == [place for _, place in places]
    assert all(stood == now == place % 1000 for place, stood, now, _ in json.loads((tmp_path / "drawn.json").read_text()))


@pytest.mark.parametrize("behind, code, says", [
    ([0.3, 0.0, 1.4], 0, "RIGHT: 2 of 100 words are others, 0 of them no close call, the furthest 1.4 behind"), ([0.3, 1.6], 1, "1.6 behind at place 1 NO CLOSE CALL"),
    ([0.1] * 5, 1, "WRONG: 5 of 100 words are others, TOO MANY"), (None, 2, "COULD NOT DECIDE: 0 of 100")])
def test_another_word_is_right_only_where_the_call_was_close(tmp_path, monkeypatch, capsys, behind, code, says):
    """A hundred words, the first of them as far behind the ones drawn now as `behind` says, 0 for the same word; and in the last case a second text that nobody has read."""
    for name in ("t", "u"):
        (tmp_path / f"{name}.json").write_text(json.dumps({"name": name}))
    (tmp_path / "out/t/plain").mkdir(parents=True)
    far = (behind or []) + [0.0] * (100 - len(behind or []))
    (tmp_path / "out/t/plain/drawn.json").write_text(json.dumps([[place, 7, 8 if by else 7, by] for place, by in enumerate(far)]))
    monkeypatch.setattr(sys, "argv", ["looked.py", str(tmp_path / "out"), "--text", *(str(tmp_path / f"{name}.json") for name in (("t",) if behind else ("t", "u")))])
    assert looked.main() == code and says in capsys.readouterr().out


@pytest.mark.parametrize("temperature", [0.0, 0.8])
def test_the_models_own_words_are_drawn_again_at_their_places(monkeypatch, temperature):
    """The chunk begins at place 1,000 of the text, the answer at its row 7: the word behind row i has place 1,000 + i + 1, and its noise."""
    engine, logits = last_board(monkeypatch)
    how, some = Sampling(temperature, 1.0, 0, 0.0, 77), range(7, 295)
    want = [int((logits[i] / temperature + noise(77, 1001 + i, torch.arange(35))).argmax() if temperature else logits[i].argmax()) for i in some]
    assert program.drawn(engine, 300, some, 1000, how, want) == [(t, 0.0) for t in want]
    assert [t for t, _ in program.drawn(engine, 300, some, 1001, how, want)] != want or not temperature
    stood = [(t + 1 + i % 34) % 35 for i, t in enumerate(want)]  # another word everywhere, of all four quarters
    for i, now, then, (token, by) in zip(some, want, stood, program.drawn(engine, 300, some, 1000, how, stood), strict=True):
        score = logits[i] / temperature + noise(77, 1001 + i, torch.arange(35)) if temperature else logits[i]
        assert token == now and by == pytest.approx(float(score[now] - score[then]), abs=2e-5) and by >= 0


def test_of_equal_words_the_lower_one_is_drawn(monkeypatch):
    """The same numbers on the second and on the fourth card, at temperature 0: sampling.py takes the lower token, and so does the relay, however many rows it draws at once."""
    rows = torch.zeros(3, 35)
    rows[1, 14] = rows[1, 33] = rows[2, 8] = rows[2, 3] = 5.0
    monkeypatch.setattr(s, "HEAD_ROWS", 10), monkeypatch.setattr(s, "TOKENS", 35)
    monkeypatch.setattr(program, "quarters", lambda engine, n, some: [rows[some.start : some.stop, 10 * r : 10 * r + 10] for r in range(4)])
    how = Sampling(0.0, 1.0, 0, 0.0, 77)
    assert [t for t, _ in program.drawn(None, 3, range(3), 0, how, [0, 0, 0])] == [choose(row, how, 0) for row in rows] == [0, 14, 3]
