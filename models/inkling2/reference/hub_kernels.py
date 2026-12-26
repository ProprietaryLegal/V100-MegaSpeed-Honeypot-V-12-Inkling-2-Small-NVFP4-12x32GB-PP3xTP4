# SPDX-License-Identifier: Apache-2.0
"""Import this before transformers. The maker's model is in transformers main only (f49b28c), which lies in a folder of its own, MAKER/site, with what it needs: no other
program here sees it. It wants the installed package `kernels` too; this repository has a folder of that name at its root, and Python finds that one first
when a module is started from there. This puts the installed one under the name, for this process."""
import sys
from pathlib import Path

from models.inkling2.places import MAKER

ROOT = Path(__file__).resolve().parents[3]
if "transformers" in sys.modules or "huggingface_hub" in sys.modules:
    raise ImportError("transformers was imported before the maker's own could be put in its place")
sys.path.insert(0, str(MAKER / "site"))
_path = list(sys.path)
sys.path[:] = [p for p in _path if p and Path(p).resolve() != ROOT]
try:
    import kernels  # noqa: F401
finally:
    sys.path[:] = _path
