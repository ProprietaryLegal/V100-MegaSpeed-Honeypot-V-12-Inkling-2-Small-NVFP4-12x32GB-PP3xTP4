# SPDX-License-Identifier: Apache-2.0
"""The standing test under load (house/load.py): right against the played product, and wrong where words are wrong; its sessions against a reader whose answers are written here. No card.

    $PY -m pytest models/inkling2/tests/test_house_load.py        its libraries: models/inkling2/build.py --tests inkling2_run inkling2_run_threads
"""
from __future__ import annotations

import json
import random
import re
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from urllib.parse import urlparse

import pytest

from models.inkling2.house.load_door import Door
from models.inkling2.house.load_sessions import Sessions
from models.inkling2.run.play.scenes import truth
from models.inkling2.server.tokens import Tokens
from models.inkling2.talk import Turn
from models.inkling2.tests.test_house import Product, product  # noqa: F401
from models.inkling2.tests.test_server_doors import C, E, M, T, X, Z, start
from models.inkling2.tests.test_server_playback import Playback, tokens  # noqa: F401


@pytest.fixture(scope="module")
def law(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A statute without sense: 4,000 sections with headings of their own."""
    path, rnd = tmp_path_factory.mktemp("law") / "law.txt", random.Random(5)
    words = Path(random.__file__).read_text().split()  # a public text that is on every machine
    path.write_text("\n".join(f"§{n}. Heading {n} on matters of the {n}th kind\n" + "\n".join(" ".join(rnd.choices(words, k=12)) for _ in range(3)) for n in range(1, 4001)))
    return path


def load(url: str, law: Path, seconds: int, *words: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run([sys.executable, "-m", "models.inkling2.house.load", url, str(law), str(seconds), "--toy", *words], cwd=Path(__file__).parents[3], capture_output=True, text=True, timeout=240)


def test_the_played_product_under_load(product: Callable[..., Product], law: Path, tmp_path: Path) -> None:  # noqa: F811
    p, kept = product("--kept", "--longest", "40000", "--seats", "4", "--at-once", "3", "--brief", "48", "--round-ms", "0.3").healthy(), tmp_path / "kept"
    done = load(p.client.url, law, 15, "--programs", "8", "--save", str(kept), "--sessions", "--long-answer", "3000", "--engine", str(p.process.pid))
    assert done.returncode == 0 and done.stdout.strip().endswith("ALL RIGHT"), done.stdout + done.stderr + p.said()
    assert "'answers of 3000 words': 1" in done.stdout and "web server" in done.stdout and re.search(r"sessions: \{'requests': \d", done.stdout), done.stdout
    chats = [json.loads(f.read_text()) for f in kept.iterdir()]
    assert len(chats) > 1
    for chat in chats:  # what is written down is what a look-up needs: the words of every answer, from the place where it began
        for place, many, _, seed in chat["answers"]:
            assert chat["tokens"][place : place + many] == truth(tuple(chat["tokens"][:place]), seed, many, ()), chat["name"]
    assert p.end() == 0


def test_other_words_are_found(law: Path, tokens: Tokens, tmp_path: Path) -> None:  # noqa: F811
    served = start(Playback(lambda turn: [5] * turn.longest, longest_chat=40_000), tmp_path, tokens)
    try:
        done = load(served.url, law, 10, "--programs", "3")
    finally:
        served.process.terminate()
        served.process.wait()
    assert done.returncode == 1 and "other words behind" in done.stdout, done.stdout + done.stderr


def test_a_session_with_a_reader_who_looks_things_up(law: Path, tokens: Tokens, tmp_path: Path) -> None:  # noqa: F811
    """Two calls at once, one that is refused beside one that is not, the answer: all of it goes back into the chat, nothing is read again, and what is kept ends where the model ended."""
    served = start(Playback(lambda turn: answer(turn), longest_chat=200_000), tmp_path, tokens)
    port = urlparse(served.url).port
    assert port
    (kept := tmp_path / "kept").mkdir()
    sessions = Sessions(Door("127.0.0.1", port, 30.0), law.read_text(), kept, lambda: False)

    def calls(*some: tuple[str, dict[str, object]]) -> str:
        return "".join(f'{M}{name}{C}{{"name": "{name}", "args": {json.dumps(given)}}}{E}' for name, given in some)

    def answer(turn: Turn) -> list[int]:
        text = tokens.spell(turn.prompt.tolist()).decode()
        heading = re.findall(r'has the heading "(.*?)"\? Look', text)[-1]
        behind = text[text.rindex(heading + '"? Look') :]
        if "Grep" not in behind:
            said = f"{M}{T}I look for it.\n{E}{M}{X}Let me look.{E}" + calls(("Grep", {"pattern": heading}), ("Glob", {"pattern": "part-*.txt"}))
        elif "denied" not in behind:
            said = f"{M}{T}Now the place.{E}" + calls(("Bash", {"command": "cat part-01.txt"}), ("Read", {"file_path": "part-01.txt", "offset": 1.0, "limit": 5.0}))
        else:
            said = f"{M}{T}Found.{E}{M}{X}It is section {heading.split()[1]}.{E}"
        return list(tokens.raw(said + Z).tolist())

    try:
        for seed in range(6):
            sessions.one(random.Random(seed))
    finally:
        served.process.terminate()
        served.process.wait()
    asked = sessions.did["right"]
    assert asked > 6 and dict(sessions.did) == {"requests": 3 * asked, "calls": 3 * asked, "calls refused": asked, "right": asked}
    assert max(sessions.again) <= 1, sessions.told()
    chats = [json.loads(f.read_text()) for f in kept.iterdir()]
    assert chats and all(chat["tokens"][place + many - 1] == tokens.raw(Z)[0] for chat in chats for place, many, *_ in chat["answers"])
