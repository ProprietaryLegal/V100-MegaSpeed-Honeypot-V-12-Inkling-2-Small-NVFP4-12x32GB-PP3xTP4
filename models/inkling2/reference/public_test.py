# SPDX-License-Identifier: Apache-2.0
"""Read the public Transformers integration test as data. Never execute fetched code."""
from __future__ import annotations

import ast
import hashlib
from functools import cache
from pathlib import Path

from tokenizers import Tokenizer

from models.inkling2.places import HF

REVISION = "f49b28caecaa62d8ada68f639d06aad8b2aea7b6"
SOURCE = f"https://raw.githubusercontent.com/huggingface/transformers/{REVISION}/tests/models/inkling2/test_modeling_inkling2.py"
SHA256 = "5f0a174226f6faa0ccae9ce83fddd56bca66f3e61383830b7f4a4848e32d5ce1"
QUESTION = "Explain in one sentence why the sky is usually blue."
PROMPT = f"<|message_system|><|content_text|>Thinking effort level: 0<|end_message|><|message_user|><|content_text|>{QUESTION}<|end_message|>"


def completion(file: Path) -> str:
    data = file.read_bytes()
    if hashlib.sha256(data).hexdigest() != SHA256:
        raise ValueError("Unexpected integration test. Run scripts/model.sh to verify the source files.")
    function, = (node for node in ast.walk(ast.parse(data)) if isinstance(node, ast.FunctionDef) and node.name == "test_integration_text")
    strings = [node.value for node in ast.walk(function) if isinstance(node, ast.Constant) and isinstance(node.value, str)]
    if QUESTION not in strings:
        raise ValueError("The test question is missing")
    answer, = (s for s in strings if s.startswith("<|message_model|><|content_text|>"))
    return answer


@cache
def example() -> tuple[tuple[int, ...], tuple[int, ...]]:
    tokenizer = Tokenizer.from_file(str(HF / "tokenizer.json"))
    prompt = tuple(tokenizer.encode(PROMPT, add_special_tokens=False).ids)
    both = tuple(tokenizer.encode(PROMPT + completion(HF / "integration-test.txt"), add_special_tokens=False).ids)
    if len(prompt) != 24 or both[:24] != prompt or len(both) != 54:
        raise ValueError("The pinned tokenizer must produce 24 prompt and 30 completion tokens")
    return prompt, both[24:]
