# SPDX-License-Identifier: Apache-2.0
"""Two requests to the actual server. Do not save the generated text."""
from __future__ import annotations

import json
import os
import urllib.request

from models.inkling2 import shape
from models.inkling2.house.client import Client, NAME
from models.inkling2.house.first_words import FirstWords
from models.inkling2.reference.public_test import QUESTION


def check() -> None:
    url = "http://127.0.0.1:" + os.environ["INKLING_PORT"]
    with urllib.request.urlopen(url + "/v1/models", timeout=10) as response:
        if NAME not in {entry["id"] for entry in json.load(response)["data"]}:
            raise ValueError("The endpoint does not list Inkling 2 Small")
    full = shape.Cut(shape.WHOLE, shape.LAYERS, ((0, 1, 2, 3), (4, 5, 6, 7), (8, 9, 10, 11)))
    reference = FirstWords.of(full, 30)
    reply = Client(url).ask("reference", list(reference.prompt), reference.count)
    if len(reply.answer) != reference.count:
        raise ValueError("The completion ended before the reference test was complete")
    compared = reference.compared(reply.answer)
    print(f"Streaming completion passed the maker's check through position {compared}.")
    body = {"model": NAME, "messages": [{"role": "user", "content": QUESTION}],
            "temperature": 0, "max_tokens": 64, "reasoning_effort": "none"}
    request = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=90) as response:
        data = json.load(response)
    message = data["choices"][0]["message"]
    if message["role"] != "assistant" or not message["content"].strip() or data["usage"]["completion_tokens"] <= 0:
        raise ValueError("The chat endpoint did not return an assistant answer with a token count")
    print("Chat returned a nonempty answer and token usage.")


if __name__ == "__main__":
    check()
