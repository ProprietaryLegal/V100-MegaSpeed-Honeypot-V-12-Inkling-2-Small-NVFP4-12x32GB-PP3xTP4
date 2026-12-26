# SPDX-License-Identifier: Apache-2.0
"""Run the public calibration text through consecutive layers and save the input moments."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import cov
from models.inkling2.engine import relay

original = relay.work


def measured(engine: Any, stages: range, all_stages: int, text: relay.Text, slot: int,
             folder: Path, arm: relay.Arm, go_on: bool, drafts: bool) -> None:
    if text.name != "learn" or len(stages) != 1 or arm.name != "all" or go_on:
        raise ValueError("Expected a single calibration pass through each stage")
    original(engine, stages, all_stages, text, slot, folder, arm, go_on, drafts)
    cov.finish(engine, folder)
    print(cov.told(), flush=True)


if __name__ == "__main__":
    cov.install()
    relay.work = measured
    raise SystemExit(relay.main())
