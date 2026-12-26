# SPDX-License-Identifier: Apache-2.0
"""The maker's own renderer and parser (`tml-renderers` 0.5.3) as a judge in a process of its own: one JSON question a line, one answer a line.

It needs another Python than the server (torch 2.11 or later) and is no part of the product. Run by test_server_maker.py; holds no tests.
"""
from __future__ import annotations

import json
import re
import sys
from typing import Any


def main(site: str) -> None:
    sys.path.insert(0, site)
    from tml_renderers import chat, parse_errors, renderers, response_encoders

    def written(spans: Any, coder: Any) -> list[int | str]:
        """Marks as numbers, what stands between them as text."""
        out: list[int | str] = []
        run: list[int] = []
        for number in [n for span in spans for n in span.span.tokens]:
            if coder.decode_special(number) is None:
                run.append(number)
            else:
                if run:
                    out.append(coder.decode(run))
                    run = []
                out.append(number)
        return [*out, coder.decode(run)] if run else out

    def render(door: str, effort: float, asked: dict[str, Any]) -> list[int | str]:
        renderer = renderers.Inkling2(effort=effort)
        read = chat.MessageList.from_anthropic_messages if door == "messages" else chat.MessageList.from_openai_chat_dicts
        return written(renderer.render_for_completion(read(**asked))[0], renderer.tokenizer)

    def parse(numbers: list[int], cut: bool) -> dict[str, Any]:
        renderer = renderers.Inkling2()
        _, parser = renderer.render_for_completion(chat.MessageList.from_anthropic_messages([{"role": "user", "content": "x"}]))
        coder = response_encoders.OpenAIChatCompletionResponseEncoder(separate_reasoning=True)
        with parser.parse_stream() as stream:
            for number in numbers:
                coder.feed(stream.feed([number]))
            coder.feed(stream.finish_keep_partial() if cut else stream.finish())
        coder.finish(response_encoders.SamplingStop.MaxTokens() if cut else response_encoders.SamplingStop.EndOfTurn())
        message: dict[str, Any] = coder.message()
        return message

    for line in sys.stdin:
        question = json.loads(line)
        try:
            answer = {"said": parse(question["parse"], question["cut"]) if "parse" in question else render(question["door"], question["effort"], question["asked"])}
        except (ValueError, parse_errors.ParseError, response_encoders.UnrepresentableResponseError) as why:
            answer = {"refused": re.sub(r"\s+", " ", f"{type(why).__name__}: {why}")}
        print(json.dumps(answer), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
