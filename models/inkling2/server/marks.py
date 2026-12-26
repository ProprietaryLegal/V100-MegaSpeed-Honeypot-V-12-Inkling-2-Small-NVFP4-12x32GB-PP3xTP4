# SPDX-License-Identifier: Apache-2.0
"""The control tokens of Inkling 2 by number. A message of a chat is: who speaks, a name, the kind of content, the content, END_MESSAGE.
A model's turn is any number of such messages and CONTENT_MODEL_END_SAMPLING, which is also what ends an answer."""
from __future__ import annotations

import enum


class Mark(enum.IntEnum):
    MESSAGE_USER = 200_000
    MESSAGE_MODEL = 200_001
    MESSAGE_SYSTEM = 200_002
    MESSAGE_TOOL = 200_003
    CONTENT_TEXT = 200_004
    CONTENT_IMAGE = 200_005
    CONTENT_MODEL_END_SAMPLING = 200_006
    CONTENT_THINKING = 200_008
    END_MESSAGE = 200_010
    CONTENT_TOOL_ERROR = 200_022
    CONTENT_XML = 200_024
    CONTENT_INVOKE_TOOL_JSON = 200_049
    CONTENT_INVOKE_TOOL_TEXT = 200_057

    @property
    def spelled(self) -> str:
        return f"<|{self.name.lower()}|>"


WHO = frozenset({Mark.MESSAGE_USER, Mark.MESSAGE_MODEL, Mark.MESSAGE_SYSTEM, Mark.MESSAGE_TOOL})
KIND = frozenset({Mark.CONTENT_TEXT, Mark.CONTENT_IMAGE, Mark.CONTENT_THINKING, Mark.CONTENT_TOOL_ERROR, Mark.CONTENT_XML,
                  Mark.CONTENT_INVOKE_TOOL_JSON, Mark.CONTENT_INVOKE_TOOL_TEXT})
