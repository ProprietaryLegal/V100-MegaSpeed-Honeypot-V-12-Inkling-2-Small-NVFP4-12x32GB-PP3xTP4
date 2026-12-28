# SPDX-License-Identifier: Apache-2.0
"""Download or verify one published installation. The manifests in this checkout are the authority."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import urllib.request

from huggingface_hub import HfApi, hf_hub_download

from models.inkling2.places import HF, PACKS, place
from models.inkling2.reference.public_test import SOURCE, SHA256, example

ROOT = Path(__file__).resolve().parents[1]
HOME = place("INK")
READY = HOME / "pack-89"
UPSTREAM = "btbtyler09/Inkling-2-Small-NVFP4"
UPSTREAM_REVISION = "b3ad9efcc3821a212aa3a87ee33fc96aa94465bf"
MODEL = "ProprietaryLegal/V100-MegaSpeed-Honeypot-V-12-Inkling-2-Small-NVFP4-12x32GB-PP3xTP4"
TITLE = "https://www.govinfo.gov/content/pkg/USCODE-2023-title28/html/USCODE-2023-title28.htm"
TITLE_HTML = "c4cc75d833b8344ed4dce2cf63486e1bc67bcac642f75e89f5b117fae837477d"
TITLE_TEXT = "8ff1b304cec1df6d157fc81443f31da3a3877fec2fc9a736aed1fdd685595c3f"


def verify(file: Path, expected: str) -> None:
    with file.open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
    if digest != expected:
        raise ValueError(f"Wrong SHA-256 for {file}. Expected {expected}, received {digest}.")


@dataclass(frozen=True)
class Entry:
    name: str
    digest: str


def entries(manifest: str, count: int) -> list[Entry]:
    lines = (ROOT / "config" / manifest).read_text().splitlines()
    result: list[Entry] = []
    for line in lines:
        digest, name = line.split("  ")
        if not re.fullmatch(r"[0-9a-f]{64}", digest) or not re.fullmatch(r"[A-Za-z0-9._-]+(/[A-Za-z0-9._-]+)?", name):
            raise ValueError(line)
        if any(part in {"", ".", ".."} for part in name.split("/")):
            raise ValueError(name)
        result.append(Entry(name, digest))
    if len(result) != count or len({r.name for r in result}) != count:
        raise ValueError(f"Expected {count} unique entries in {manifest}")
    return result


def fetch(repo: str, revision: str, root: Path, item: Entry, offline: bool) -> None:
    target = root / item.name
    if not target.exists() and not offline:
        hf_hub_download(repo, item.name, revision=revision, local_dir=root, token=False)
    verify(target, item.digest)


def external(file: Path, url: str, digest: str, offline: bool) -> None:
    if not file.exists() and not offline:
        file.parent.mkdir(exist_ok=True, parents=True)
        with urllib.request.urlopen(url, timeout=60) as reply:
            data = reply.read()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"Unexpected content at {url}")
        with file.open("xb") as out:
            out.write(data)
    verify(file, digest)


def bench() -> None:
    original, extracted = HOME / "title28.htm", HOME / "title28.txt"
    external(original, TITLE, TITLE_HTML, False)
    if not extracted.exists():
        subprocess.run([sys.executable, "-I", str(ROOT / "tools/extract_usc.py"), str(original), str(extracted)], check=True)
    verify(extracted, TITLE_TEXT)
    print("Verified the public text of Title 28.")


def checkpoint(complete: bool, offline: bool) -> None:
    for item in entries("upstream.sha256", 39):
        if complete or item.name in {"tokenizer.json", "chat_template.jinja", "LICENSE", "ACCEPTABLE_USE_POLICY.md"}:
            fetch(UPSTREAM, UPSTREAM_REVISION, HF, item, offline)
    external(HF / "integration-test.txt", SOURCE, SHA256, offline)
    example()
    print("Verified tokenizer, prompt format, license, use policy and public integration test.", flush=True)


def assemble() -> None:
    original = json.loads((PACKS / "SUMS.json").read_bytes())
    actual = json.loads((READY / "SUMS.json").read_bytes())
    if len(actual) != 396 or original.keys() != actual.keys():
        raise ValueError("Incomplete pack index")
    for name, record in actual.items():
        if not name.endswith(".dense"):
            if record != original[name]:
                raise ValueError(f"Different shared file {name}")
            path = READY / name
            if path.is_symlink() or path.exists():
                if path.resolve(strict=True) != (PACKS / name).resolve(strict=True):
                    raise ValueError(f"{path} is not linked to the verified pack")
            else:
                path.symlink_to(Path("..") / "pack" / name)
        for folder, info in ((PACKS, original[name]), (READY, record)):
            if (folder / name).stat().st_size != info["bytes"]:
                raise ValueError(f"Short file {folder / name}")
            check = folder / (name + ".sha256")
            if check.exists():
                if check.read_text().split() != [info["sha256"], name]:
                    raise ValueError(f"Stale checksum {check}")
            else:
                check.write_text(info["sha256"] + "  " + name + "\n")
    print("All weights verified. The serving pack shares the experts, embeddings, output head and drafter.")


def model(offline: bool, converted: bool) -> None:
    files = entries("weights.sha256", 594)
    revision = "" if offline else HfApi(token=False).model_info(MODEL).sha
    if not offline and not revision:
        raise ValueError("Hub did not identify a revision")
    for index, item in enumerate(files, start=1):
        local = offline or (converted and item.name.startswith("pack/") and item.name != "pack/SUMS.json")
        fetch(MODEL, revision, HOME, item, local)
        print(f"{index}/{len(files)} verified {item.name}", flush=True)
    assemble()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--verify", action="store_true", help="verify the complete installation offline")
    mode.add_argument("--support", action="store_true", help="only the public tokenizer, license, template and test")
    mode.add_argument("--checkpoint", action="store_true", help="fetch the original NVFP4 checkpoint for conversion")
    mode.add_argument("--converted", action="store_true", help="check a converted base and fetch calibrated files")
    mode.add_argument("--bench", action="store_true", help="fetch and check the benchmark text")
    args = parser.parse_args()
    if args.bench:
        bench()
        return
    checkpoint(args.checkpoint, args.verify)
    if not (args.support or args.checkpoint):
        model(args.verify, args.converted)


if __name__ == "__main__":
    main()
