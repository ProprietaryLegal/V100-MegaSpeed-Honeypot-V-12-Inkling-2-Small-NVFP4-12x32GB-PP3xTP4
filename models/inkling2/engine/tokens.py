# SPDX-License-Identifier: Apache-2.0
"""Text to tokens and back, with the maker's tokenizer and chat template from the published folder."""
from __future__ import annotations

import json
from pathlib import Path

import jinja2
import jinja2.ext
import jinja2.sandbox
from tokenizers import Tokenizer


def _refuse(message: str) -> None:
    raise jinja2.TemplateError(message)


def _json(value: object, ensure_ascii: bool = False, indent: int | None = None, separators: tuple[str, str] | None = None, sort_keys: bool = False) -> str:
    return json.dumps(value, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)


class Words:
    def __init__(self, folder: Path) -> None:
        self.tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
        room = jinja2.sandbox.ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=[jinja2.ext.loopcontrols])
        room.filters["tojson"] = _json
        room.globals["raise_exception"] = _refuse
        self.template = room.from_string((folder / "chat_template.jinja").read_text())

    def chat(self, messages: list[dict[str, str]], effort: str) -> list[int]:
        """The prompt's tokens. The model itself begins its turn, so nothing is added behind the last message."""
        return self.encode(self.template.render(messages=messages, reasoning_effort=effort))

    def encode(self, text: str) -> list[int]:
        return self.tokenizer.encode(text, add_special_tokens=False).ids

    def text(self, tokens: list[int]) -> str:
        return self.tokenizer.decode(tokens, skip_special_tokens=False)
