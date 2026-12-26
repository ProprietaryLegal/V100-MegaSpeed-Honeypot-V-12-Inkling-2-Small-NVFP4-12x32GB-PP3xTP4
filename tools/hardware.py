# SPDX-License-Identifier: Apache-2.0
"""Check the requested order and resources without changing any device setting."""
from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
import os
import re
import socket
import subprocess


@dataclass(frozen=True)
class GPU:
    index: int
    uuid: str
    name: str
    mib: int
    used: int


def cards() -> list[GPU]:
    result = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,uuid,name,memory.total,memory.used", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, check=True,
    )
    found = [GPU(int(i), uid, name, int(size), int(used))
             for i, uid, name, size, used in csv.reader(result.stdout.splitlines(), skipinitialspace=True)]
    requested = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
    if len(requested) != 12 or len(set(requested)) != 12:
        raise SystemExit("Set CUDA_VISIBLE_DEVICES to twelve different full GPU UUIDs in board order. See RUNNING.md.")
    if all(s.startswith("GPU-") for s in requested):
        by_id = {card.uuid: card for card in found}
    elif all(s.isdecimal() for s in requested) and os.environ.get("CUDA_DEVICE_ORDER") == "PCI_BUS_ID":
        # Schedulers can assign ordinals after checking board identity and PCI placement.
        by_id = {str(card.index): card for card in found}
    else:
        raise SystemExit("Expected twelve complete device identifiers in board order.")
    if any(s not in by_id for s in requested):
        raise SystemExit("A requested GPU is absent. Check nvidia-smi -L.")
    selected = [by_id[s] for s in requested]
    for slot, card in enumerate(selected):
        if "V100-SXM2-32GB" not in card.name or card.mib < 32000:
            raise SystemExit(f"Position {slot + 1} needs a V100-SXM2-32GB.")
        if card.used:
            raise SystemExit(f"Position {slot + 1} is busy ({card.used} MiB in use). Nothing was stopped.")
    return selected


def mesh(order: list[GPU]) -> None:
    text = subprocess.check_output(["nvidia-smi", "topo", "-m"], text=True)
    # Some drivers underline the heading even when stdout is a pipe.
    text = re.sub(r"\x1b\[[0-9;]*m", "", text)
    rows = [line.split() for line in text.splitlines() if line.strip()]
    if not rows:
        raise SystemExit("nvidia-smi topo -m returned an empty topology.")
    columns = [label for label in rows[0] if re.fullmatch(r"GPU\d+", label)]
    links = {row[0]: dict(zip(columns, row[1:])) for row in rows[1:] if row[0] in columns}
    selected = {f"GPU{card.index}" for card in order}
    if not selected.issubset(links) or any(not selected.issubset(links[name]) for name in selected):
        raise SystemExit("Incomplete GPU topology. Check the header and rows of nvidia-smi topo -m.")
    for i in range(0, 12, 4):
        group = order[i:i+4]
        for a in group:
            for b in group:
                if a != b and not links[f"GPU{a.index}"][f"GPU{b.index}"].startswith("NV"):
                    raise SystemExit(f"Group {1+i//4} does not have a full NVLink mesh. Check nvidia-smi topo -m.")


def check() -> None:
    port = int(os.environ["INKLING_PORT"])
    if not 1024 <= port <= 65535:
        raise SystemExit("Use an unprivileged TCP port.")
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", port))
    available, = (int(line.split()[1]) for line in Path("/proc/meminfo").read_text().splitlines() if line.startswith("MemAvailable:"))
    if available < (130 << 20):
        raise SystemExit("The measured configuration needs 130 GiB of available host memory at startup.")
    mesh(cards())
    print("Twelve idle 32 GB V100s in three NVLink groups. Host memory and loopback port available.")


if __name__ == "__main__":
    check()
