# SPDX-License-Identifier: Apache-2.0
"""The three public texts the reference is run on, as token files: `python -m models.inkling2.reference.texts`.

chat     the maker's own test prompt with the answer his test expects (transformers, tests/models/inkling2/test_modeling_inkling2.py,
         `Inkling2IntegrationTest.test_integration_text`): the only place where someone else has written down what this model says
opinion  the plurality opinion of Troxel v. Granville, 530 U.S. 57 (2000), as printed in the U.S. Reports (public domain), with a drafting task
code     a module of Python's standard library as the model's answer

A token file is JSON: {"name", "source", "tokens", "windows", "written"}; windows are [first, end) rows of which everything is kept, written is how many
tokens at the end the model itself is said to have written, always taking its best token (0: none; the short text: the 30 of the maker's test).
"""
from __future__ import annotations

import json
import platform
import re
import sched
import subprocess
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path

from . import hub_kernels  # noqa: F401  before transformers
from .checkpoint import MODEL
from .public_test import QUESTION, completion
from models.inkling2.places import GOLDEN  # noqa: F401  for those who take the texts from here

from transformers import AutoTokenizer, PreTrainedTokenizerBase  # isort: skip

OPINION = "https://tile.loc.gov/storage-services/service/ll/usrep/usrep530/usrep530057/usrep530057.pdf"
TASK = (
    "You are clerking for a family court judge. Using only the opinion below, draft two paragraphs of a bench memorandum on how much weight a "
    "fit parent's decision about visitation must be given, and cite the pages you rely on.\n\n"
)
WINDOW = 16


@dataclass(frozen=True)
class Text:
    name: str
    source: str
    tokens: list[int]
    windows: list[tuple[int, int]]
    written: int

    def __post_init__(self) -> None:
        for a, b in self.windows:
            if not 0 <= a < b <= len(self.tokens):
                raise ValueError(f"{self.name}: window {a}:{b} of {len(self.tokens)} tokens")
        if not 0 <= self.written < len(self.tokens):
            raise ValueError(f"{self.name}: {self.written} written tokens of {len(self.tokens)}")


def load(path: Path) -> Text:
    raw = json.loads(path.read_text())
    return Text(str(raw["name"]), str(raw["source"]), [int(t) for t in raw["tokens"]], [(int(a), int(b)) for a, b in raw["windows"]], int(raw["written"]))


def windows(tokens: int) -> list[tuple[int, int]]:
    """The last rows, and those around the edges of the local window (1024) and of the largest reading chunk (4096)."""
    around = [(m - WINDOW // 2, m + WINDOW // 2) for m in (1024, 4096) if m + 4 * WINDOW < tokens]
    return around + [(tokens - WINDOW, tokens)]


def chat(tok: PreTrainedTokenizerBase, messages: list[dict[str, str]], effort: str) -> str:
    return tok.apply_chat_template(messages, tokenize=False, reasoning_effort=effort)


def opinion_text(folder: Path) -> str:
    pdf = folder / "troxel.pdf"
    if not pdf.exists():
        with urllib.request.urlopen(OPINION, timeout=60) as r:
            pdf.write_bytes(r.read())
    raw = subprocess.run(["pdftotext", "-raw", str(pdf), "-"], check=True, capture_output=True, text=True).stdout.replace("\f", "\n")
    body = raw[raw.index("JUSTICE O'CONNOR announced the judgment") : raw.index("JUSTICE SOUTER, concurring in the judgment.")]
    note = body.index("and Education Fund et al. by")  # the list of briefs at the foot of the first page
    body = body[:note] + body[body.index("Cite as:", note) :]
    heads = re.compile(r"Cite as: .*|Opinion of O.CONNOR, J\.|TROXEL v\. GRANVILLE|\d+|", re.IGNORECASE)  # what stands at the top of a page
    text = "\n".join(s for s in body.split("\n") if not heads.fullmatch(s.strip()))
    return re.sub(r"(\w)-\n(\w)", r"\1\2", text).replace("\n", " ").strip()


def main() -> None:
    folder = GOLDEN / "texts"
    (folder / "src").mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(MODEL)

    def ids(s: str) -> list[int]:
        return tok(s, add_special_tokens=False)["input_ids"]

    sky_prompt = chat(tok, [{"role": "user", "content": QUESTION}], "none")
    sky = ids(sky_prompt + completion(MODEL / "integration-test.txt"))
    law = tok.decode(ids(opinion_text(folder / "src"))[:5100])
    law = law[: law.rindex(". ") + 1]
    long = ids(chat(tok, [{"role": "user", "content": TASK + law}], "high"))
    module = Path(sched.__file__)
    ask = [{"role": "user", "content": "Show me the source of the module sched of Python 3.12."}]
    code = ids(chat(tok, ask, "none") + "<|message_model|><|content_text|>```python\n" + module.read_text() + "```")
    for name, source, tokens, written in (
        ("chat", "transformers f49b28c, Inkling2IntegrationTest.test_integration_text: prompt and expected completion", sky, len(sky) - len(ids(sky_prompt))),
        ("opinion", f"Troxel v. Granville, 530 U.S. 57 (2000), {OPINION}", long, 0),
        ("code", f"CPython {platform.python_version()}, Lib/{module.name}", code, 0),
    ):
        text = Text(name, source, tokens, windows(len(tokens)), written)
        (folder / f"{name}.json").write_text(json.dumps(asdict(text)))
        print(name, len(tokens), "tokens, windows", text.windows)


if __name__ == "__main__":
    main()
