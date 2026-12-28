# SPDX-License-Identifier: Apache-2.0
"""Distribution check. Review provenance, data and measurements separately before publication."""
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
files = 0
bad: list[str] = []
private = re.compile(
    r"/(?:home|mnt|Users|media)/[A-Za-z0-9_.-]+/|(?:[0-9]{1,3}\.){3}[0-9]{1,3}\b"
    r"|GPU-[0-9a-fA-F]{8}-[0-9a-fA-F-]{27,}"
    r"|(?:gh[pousr]_|hf_)[A-Za-z0-9]{24,}|github_pat_[a-zA-Z0-9_]{22,}"
    r"|-----BEGIN (?:OPENSSH |RSA |EC )?PRIVATE KEY-----"
    r"|[A-Za-z0-9.+_-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"
)
for path in sorted(ROOT.rglob("*")):
    name = path.relative_to(ROOT)
    if name.parts[0] == ".git":
        continue
    if path.is_symlink():
        bad.append(f"symbolic link {name}")
        continue
    if path.is_dir():
        continue
    if not path.is_file() or path.stat().st_size > 1_000_000:
        bad.append(f"unexpected file {name}")
        continue
    if path.suffix in {".jsonl", ".log", ".so", ".npy", ".npz", ".pt", ".o", ".safetensors", ".pyc", ".bin", ".dense", ".experts"} or path.name == ".env":
        bad.append(f"artifact {name}")
        continue
    files += 1
    if name == Path("docs/img/banner.png"):  # the one picture that is not text
        continue
    data = path.read_bytes()
    if b"\0" in data:
        bad.append(f"binary file {name}")
        continue
    for n, line in enumerate(data.decode().splitlines(), 1):
        # This five-part NVIDIA manual section is cited in the tensor layout code.
        line = re.sub(r"PTX ISA 9\.5, (?:section )?9\.7\.16\.5\.1\b", "PTX section", line)
        if private.search(line.replace("127.0.0.1", "").replace("0.0.0.0", "")):
            bad.append(f"check publication boundary at {name} line {n}")
if not files or not (ROOT / "models/inkling2/house/__main__.py").is_file():
    sys.exit("INCONCLUSIVE. No complete source tree to inspect.")
if bad:
    sys.exit("\n".join(bad))
print(f"Checked {files} distribution files.")
