# SPDX-License-Identifier: Apache-2.0
"""One command builds every library of Inkling 2 Small, another one everything that its tests load. No card is used.

    CORES=16 python -m models.inkling2.build OUT [NAME ...] [--arch 86]        OUT/lib<name>.so and the headers: the folder the engine takes as --libs
    CORES=16 python -m models.inkling2.build OUT --define KV8=1                the same for a server with --far-bits 8
    CORES=16 python -m models.inkling2.build --tests [NAME ...] [--arch 86]    those of the tests: whole, and spoiled on purpose

What there is to build stands in two tables of the form of kernels/build.py, whose flags these are: libraries.toml (the server's) and tests/libraries.toml (what only
tests and measurements load). Two keys more: `tests`, the sets of defines the tests ask for; "SLOW=1 BREAK=3-5" is three builds of two defines each. `finish`, a program beside the sources that goes over the
linked library of a V100, spoiled builds too (`finish LIBRARY`, it changes the file or says why it cannot); such a library keeps its machine code uncompressed.
Every source is compiled by itself and kept until its text, a header it reaches or its flags change, and a define goes only to a source that asks for it. So the thirteen
spoiled builds of a library of five sources are thirteen compiles and not sixty-five, and what the tests load is the very library the engine loads.
A test never compiles: it asks `built` for a library as the sources stand, and is told the command if it is not there.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import os
import re
import shutil
import subprocess
import sys
import tempfile
import tomllib
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TABLES = (Path(__file__).with_name("libraries.toml"), Path(__file__).with_name("tests") / "libraries.toml")
SPILL = re.compile(r"[1-9]\d* bytes spill stores")


class NotBuilt(RuntimeError):
    pass


@dataclass(frozen=True)
class Recipe:
    """One entry of a table."""

    name: str
    at: Path
    sources: tuple[str, ...]
    flags: tuple[str, ...]  # of the compiler, for a V100
    include: Path
    spills: str  # why registers in memory are accepted; empty: they are not
    tests: tuple[tuple[str, ...], ...]  # sets of defines
    finish: Path | None  # goes over the linked library of a V100
    served: bool  # stands in the server's table

    @property
    def for_a_card(self) -> bool:
        return "-gencode" in self.flags

    @property
    def file(self) -> str:
        return f"lib{self.name}.so" if "-shared" in self.flags else self.name


def sets(text: str) -> list[tuple[str, ...]]:
    out: list[tuple[str, ...]] = [()]
    for word in text.split():
        name, _, value = word.partition("=")
        many = re.fullmatch(r"(\d+)-(\d+)", value)
        words = [f"{name}={i}" for i in range(int(many[1]), int(many[2]) + 1)] if many else [word]
        out = [(*one, w) for one in out for w in words]
    return out


@cache
def recipes() -> dict[str, Recipe]:
    spec = importlib.util.spec_from_file_location("volta_kernels_build", ROOT / "kernels/build.py")
    if spec is None or spec.loader is None:
        raise RuntimeError("kernels/build.py is not there")
    shared = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = shared
    spec.loader.exec_module(shared)
    out = {}
    for table in TABLES:
        for name, r in tomllib.loads(table.read_text())["library"].items():
            if r["build"] != "nvcc" or r["cuda"] != "12.4" or name in out:
                raise ValueError(f"{table.name}: {name}")
            out[name] = Recipe(name, ROOT / r["at"], tuple(r["sources"]), tuple(r.get("cuda_flags", shared.NVCC_FLAGS)), ROOT / r.get("include", "models/inkling2/include"), r.get("spills", ""),
                               tuple(s for text in r.get("tests", ()) for s in sets(text)), ROOT / r["at"] / r["finish"] if "finish" in r else None, table == TABLES[0])
    return out


@cache
def compiler() -> tuple[str, str]:
    """nvcc of the release that makes the served files, and the C++ compiler."""
    nvcc = os.environ["CUDA_HOME"] + "/bin/nvcc"
    said = subprocess.run([nvcc, "--version"], capture_output=True, text=True, check=True).stdout
    if "release 12.4," not in said:
        raise RuntimeError(f"{nvcc} is not CUDA 12.4")
    return nvcc, os.environ.get("CXX", "g++-13")


def text_of(source: Path, include: Path) -> str:
    """The file with every header of ours that it reaches."""
    seen: list[Path] = []
    todo = [source]
    while todo:
        f = todo.pop()
        if f in seen:
            continue
        seen.append(f)
        for name in re.findall(r'^\s*#\s*include\s*"([^"]+)"', f.read_text(), re.M):
            found = [p for p in ((f.parent / name).resolve(), (source.parent / name).resolve(), (include / name).resolve()) if p.exists()]
            if not found:
                raise FileNotFoundError(f"{f}: {name}")
            todo.append(found[0])
        todo += [p for name in re.findall(r"^\s*#\s*include\s*<([^>]+)>", f.read_text(), re.M) if (p := (include / name).resolve()).exists()]  # CUDA's name and our file: a card that is played
    return "\n".join(f.read_text() for f in seen)


def asked(text: str, define: str) -> bool:
    name, _, value = define.partition("=")
    return re.search(rf"\b{name}\s*[!=]=\s*{value}\b" if name == "BREAK" else rf"\b{name}\b", text) is not None


@dataclass(frozen=True)
class Variant:
    """A library with a set of defines for one kind of card, as its sources stand."""

    recipe: Recipe
    defines: tuple[str, ...]
    arch: int

    @property
    def finish(self) -> Path | None:
        return self.recipe.finish if self.arch == 70 else None

    @property
    def flags(self) -> list[str]:
        return [f.replace("compute_70,code=sm_70", f"compute_{self.arch},code=sm_{self.arch}") for f in self.recipe.flags] + (["-no-compress"] if self.finish else [])

    def objects(self) -> list[tuple[Path, Path, list[str]]]:
        """Each source, where its object is kept, and the words of the command between the compiler and the source."""
        out, r = [], self.recipe
        flags = [f for f in self.flags if f not in ("-shared", "-lcuda") and not f.startswith("-Xlinker")]
        for source in (r.at / name for name in r.sources):
            text = text_of(source, r.include)
            words = [*flags, *(f"-D{d}" for d in self.defines if asked(text, d))]
            digest = hashlib.sha256("\n".join(["12.4", *words, text]).encode()).hexdigest()[:20]
            out.append((source, kept() / "objects" / f"{r.name}-{source.stem}-{digest}.o", [*words, f"-I{r.at}", f"-I{r.include}"]))
        lost = [d for d in self.defines if not any(f"-D{d}" in words for _, _, words in out)]
        if lost:
            raise ValueError(f"{r.name}: no source asks for {lost}")
        return out

    @property
    def path(self) -> Path:
        names = "\n".join([*(o.name for _, o, _ in self.objects()), *([self.finish.read_text()] if self.finish else [])])
        return kept() / f"{self.recipe.name}-{hashlib.sha256(names.encode()).hexdigest()[:16]}" / self.recipe.file

    def link(self) -> None:
        if self.path.exists():
            return
        nvcc, cxx = compiler()
        flags = [f for i, f in enumerate(self.flags) if f != "-x" and self.flags[i - 1] != "-x"]
        self.path.parent.mkdir(parents=True, exist_ok=True)
        half = self.path.with_name(f"{self.path.name}.{os.getpid()}")
        run([nvcc, f"-ccbin={cxx}", *flags, *(str(o) for _, o, _ in self.objects()), "-o", str(half)], self.path.with_name("link.said"))
        if self.finish:
            run([sys.executable, str(self.finish), str(half)], self.path.with_name("finish.said"))
        half.replace(self.path)


def kept() -> Path:
    from models.inkling2.places import BUILT

    return BUILT


def run(command: list[str], said: Path) -> None:
    done = subprocess.run(command, capture_output=True, text=True)
    said.write_text(" ".join(command) + "\n" + done.stdout + done.stderr)
    if done.returncode:
        raise SystemExit(f"build: {said}\n" + "\n".join((done.stdout + done.stderr).splitlines()[-25:]))


def compiled(source: Path, to: Path, words: list[str]) -> None:
    nvcc, cxx = compiler()
    with tempfile.TemporaryDirectory(dir=to.parent) as folder:  # an object has its name only when it is whole; several helpers share the folder
        half = Path(folder) / to.name
        run([nvcc, f"-ccbin={cxx}", *words, "-c", str(source), "-o", str(half)], half.with_suffix(".said"))
        half.with_suffix(".said").replace(to.with_suffix(".said"))
        half.replace(to)


def build(variants: Iterable[Variant], workers: int) -> None:
    """All of them, sources side by side."""
    variants = list(variants)
    (kept() / "objects").mkdir(parents=True, exist_ok=True)
    todo = {to: (source, words) for v in variants for source, to, words in v.objects() if not to.exists()}
    print(f"{len(variants)} libraries, {len(todo)} sources to compile, {workers} at a time", flush=True)
    compiler()
    with ThreadPoolExecutor(workers) as pool:
        for job in [pool.submit(compiled, source, to, words) for to, (source, words) in sorted(todo.items(), key=lambda x: -x[1][0].stat().st_size)]:
            job.result()
        for job in [pool.submit(v.link) for v in variants]:
            job.result()
    for v in variants:
        spilled = [f"{to.name}: {found}" for _, to, _ in v.objects() for found in SPILL.findall(to.with_suffix(".said").read_text())]
        if spilled and v.arch == 70 and not any(d.startswith(("BREAK=", "MISSING=")) for d in v.defines) and not v.recipe.spills:
            raise SystemExit(f"build: {v.recipe.name} keeps registers in memory: {spilled}")


def built(name: str, *defines: str, arch: int | None = None) -> Path:
    """The library as its sources stand, for the card that is here. It is never compiled here: a test has a card, and a compiler beside it would only hold that up."""
    recipe = recipes()[name]
    if arch is None and recipe.for_a_card:
        import torch

        major, minor = torch.cuda.get_device_capability()
        arch = 10 * major + minor
    path = Variant(recipe, defines, arch or 70).path
    if not path.exists():
        raise NotBuilt(f"{name} {' '.join(defines)} is not built as its sources stand: python -m models.inkling2.build --tests {name}")
    return path


def with_defines(recipe: Recipe, defines: Iterable[str], arch: int) -> Variant:
    """The library with those of the defines that its sources ask for."""
    texts = [text_of(recipe.at / name, recipe.include) for name in recipe.sources]
    return Variant(recipe, tuple(d for d in defines if any(asked(text, d) for text in texts)), arch)


def flat(variants: Iterable[Variant], out: Path) -> None:
    """The libraries with their headers side by side, as engine/clib.py reads them. `out` is there only when it is whole."""
    half = Path(tempfile.mkdtemp(dir=out.parent))
    half.chmod(0o775)
    for header in recipes()["inkling2_settle"].include.glob("*.h"):
        shutil.copy(header, half)
    for v in variants:
        shutil.copy(v.path, half)
        for header in v.recipe.at.glob("*.h"):
            shutil.copy(header, half)
    half.rename(out)


def folder_of(arch: int) -> Path:
    """Where the tests find all of the server's libraries together, as the sources stand."""
    texts = [str(Variant(r, (), arch).path) + "".join(h.read_text() for h in sorted(r.at.glob("*.h"))) for r in recipes().values() if r.served]
    return kept() / f"all-{hashlib.sha256(''.join(texts).encode()).hexdigest()[:16]}"


def together() -> Path:
    """All of the server's libraries and headers in one folder, for the card that is here."""
    import torch

    major, minor = torch.cuda.get_device_capability()
    folder = folder_of(10 * major + minor)
    if not folder.exists():
        raise NotBuilt("the libraries are not built as their sources stand: python -m models.inkling2.build --tests")
    return folder


def main() -> None:
    ask = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ask.add_argument("words", nargs="*", metavar="OUT NAME", help="without --tests the first is the folder to write")
    ask.add_argument("--tests", action="store_true")
    ask.add_argument("--arch", type=int, default=70, choices=(70, 86))
    ask.add_argument("--define", action="append", default=[], metavar="NAME=VALUE", help="for the libraries of OUT whose sources ask for it. KV8=1: keys and values of the global layers in 8 bits, "
                     "for a server with --far-bits 8")
    args = ask.parse_args()
    known, workers = recipes(), int(os.environ.get("CORES", "4"))
    names = args.words if args.tests else args.words[1:]
    if unknown := set(names) - set(known):
        raise SystemExit(f"build: no such library: {sorted(unknown)}")
    if args.tests:
        if args.define:
            ask.error("--define is for OUT; what the tests need stands in the tables")
        wanted = [known[n] for n in names or known]
        build([Variant(r, defines, args.arch) for r in wanted for defines in ((), *r.tests)], workers)
        served = [n for n, r in known.items() if r.served]
        if not names and not folder_of(args.arch).exists():
            flat([Variant(known[n], (), args.arch) for n in served], folder_of(args.arch))
        return
    if not args.words:
        ask.error("OUT is missing")
    out = Path(args.words[0]).resolve()
    if out.exists():
        raise SystemExit(f"build: {out} is there already")
    names = names or [n for n, r in known.items() if r.served]
    made = [with_defines(known[n], args.define, args.arch) for n in names]
    if lost := set(args.define) - {d for v in made for d in v.defines}:
        raise SystemExit(f"build: no library asks for {sorted(lost)}")
    build(made, workers)
    out.parent.mkdir(parents=True, exist_ok=True)
    flat(made, out)
    print("\n".join(f"{v.recipe.name}: {' '.join(v.defines)}" for v in made if v.defines))
    print("\n".join(f"{hashlib.sha256(f.read_bytes()).hexdigest()[:16]} {f}" for f in sorted(out.glob("*.so"))))


if __name__ == "__main__":
    main()
