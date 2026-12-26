# SPDX-License-Identifier: Apache-2.0
"""How the programs of the load (load.py) speak with the product: a line of its own for every request, the status that is wanted, the events of a stream."""
from __future__ import annotations

import http.client
import json
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

Told = dict[str, Any]  # what stands in a reply
JSON = {"content-type": "application/json"}


class Wrong(Exception):
    """The product did something that it must not do."""


@dataclass(frozen=True)
class Door:
    host: str
    port: int
    patience: float  # seconds without a byte

    def line(self) -> http.client.HTTPConnection:
        return http.client.HTTPConnection(self.host, self.port, timeout=self.patience)

    def post(self, path: str, body: dict[str, object] | bytes, wanted: int = 200) -> tuple[http.client.HTTPConnection, http.client.HTTPResponse]:
        line = self.line()
        line.request("POST", path, body if isinstance(body, bytes) else json.dumps(body).encode(), JSON)
        reply = line.getresponse()
        if reply.status != wanted:
            raise Wrong(f"{path}: {reply.status}, wanted {wanted}: {reply.read()[:300]!r}")
        return line, reply

    def told(self, path: str, body: dict[str, object]) -> Told:
        line, reply = self.post(path, body)
        told: Told = json.loads(reply.read())
        line.close()
        return told

    def refuses(self, path: str, body: dict[str, object] | bytes, wanted: int) -> None:
        self.post(path, body, wanted)[0].close()

    def get(self, path: str) -> str:
        line = self.line()
        line.request("GET", path)
        reply = line.getresponse()
        text = reply.read().decode()
        line.close()
        if reply.status != 200:
            raise Wrong(f"{path}: {reply.status}")
        return text


def events(reply: http.client.HTTPResponse, leave_after: int | None = None) -> Iterator[Told]:
    """The data lines of a stream; the client leaves after so many of them (None: never)."""
    for n, line in enumerate(x for x in reply if x.startswith(b"data: ")):
        if leave_after is not None and n >= leave_after:
            return
        if line.strip() != b"data: [DONE]":
            yield json.loads(line[6:])
