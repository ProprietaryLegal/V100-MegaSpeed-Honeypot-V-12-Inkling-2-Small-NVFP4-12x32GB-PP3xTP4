# SPDX-License-Identifier: Apache-2.0
"""A kernel library with its header. The structs are read out of the header itself, so a field that is new there, or named wrongly here, is an error before
anything is launched."""
from __future__ import annotations

import contextlib
import ctypes as c
import re
from pathlib import Path
from typing import Any

import torch

NUMBERS = {"int32_t": c.c_int32, "uint32_t": c.c_uint32, "int64_t": c.c_int64, "uint64_t": c.c_uint64, "int": c.c_int, "float": c.c_float}
STRUCT = re.compile(r"(?:typedef\s+)?struct(?:\s+alignas\(\d+\))?\s*(\w*)\s*\{(.*?)\}\s*(\w*)\s*;", re.S)
FIELD = re.compile(r"(?:const\s+|struct\s+|ink::)*(\w+)(?:\s+const)?\s*(\*?)(?:\s*const)?\s*(.+)", re.S)
NAMED = re.compile(r"(\*?)\s*(?:const\s+)?(\w+)((?:\[\w+\])*)$")


def fields_of(body: str, known: dict[str, type], numbers: dict[str, int]) -> list[tuple[str, type]]:
    """The fields between a struct's braces. KeyError for a type or a size that is not among the known ones."""
    fields = []
    for line in filter(None, (x.strip() for x in body.split(";"))):
        kind, star, names = FIELD.fullmatch(line).groups()  # type: ignore[union-attr]
        for one in names.split(","):
            own, name, sizes = NAMED.fullmatch(one.strip()).groups()  # type: ignore[union-attr]
            type_: Any = c.c_void_p if star or own else known[kind]
            for size in reversed(re.findall(r"\w+", sizes)):
                type_ = type_ * (int(size) if size.isdigit() else numbers[size])
            fields.append((name, type_))
    return fields


def bare(header: str) -> str:
    return re.sub(r"//[^\n]*|/\*.*?\*/", " ", header, flags=re.S)


def constants(header: str) -> dict[str, int]:
    return {name: int(value) for name, value in re.findall(r"(\w+)\s*=\s*(\d+)\b", bare(header))}


def structs(header: str) -> dict[str, type[c.Structure]]:
    """Every struct of a header that has plain numbers, pointers, arrays of them and structs named before. One with other types is left out: asking for it fails."""
    text, numbers = bare(header), constants(header)
    out: dict[str, type[c.Structure]] = {}
    for before, body, after in STRUCT.findall(text):
        with contextlib.suppress(KeyError):
            name = before or after
            out[name] = type(name, (c.Structure,), {"_fields_": fields_of(body, NUMBERS | out, numbers)})
    return out


def value(type_: Any, given: Any) -> Any:
    """What a field takes: a tensor's address, a number, None for no address, a list for an array, a struct for a struct."""
    if isinstance(given, torch.Tensor):
        if type_ is not c.c_void_p or not given.is_contiguous():
            raise TypeError(f"a tensor {tuple(given.shape)} for {type_.__name__}, or one with gaps")
        return given.data_ptr()
    if isinstance(given, (list, tuple)):
        if len(given) != type_._length_:
            raise TypeError(f"{len(given)} values for {type_.__name__}")
        return type_(*(value(type_._type_, x) for x in given))
    return given


def filled(struct: type[c.Structure], fields: dict[str, Any]) -> c.Structure:
    names = {name for name, _ in struct._fields_}  # type: ignore[misc]
    if names != set(fields):
        raise TypeError(f"{struct.__name__}: not given {sorted(names - set(fields))}, not known {sorted(set(fields) - names)}")
    made = struct(**{name: value(type_, fields[name]) for name, type_ in struct._fields_})  # type: ignore[misc]
    made._kept = fields  # it holds addresses only: a tensor that was made for this call must not be gone before the launch (Xid 43 on 2026-12-26)
    return made


class Library:
    """`folder` holds lib{name}.so and the headers its structs and constants stand in."""

    def __init__(self, folder: Path, name: str, *headers: str) -> None:
        self.name, self.so = name, c.CDLL(str(folder / f"lib{name}.so"))
        self.structs: dict[str, type[c.Structure]] = {}
        self.numbers: dict[str, int] = {}
        for header in headers:
            text = (folder / header).read_text()
            self.structs |= structs(text)
            self.numbers |= constants(text)

    def bytes(self, function: str, *args: Any) -> int:
        """The size of something, as the library says it."""
        f = getattr(self.so, function)
        f.restype = c.c_int64
        size = f(*(c.byref(a) if isinstance(a, c.Structure) else a for a in args))
        if size < 0:
            raise ValueError(f"{function}{args}: the library knows no such thing")
        return size

    def number(self, function: str) -> int:
        """What the library says of itself, a function without arguments."""
        f = getattr(self.so, function)
        f.restype = c.c_int
        return int(f())

    def struct(self, name: str, **fields: Any) -> c.Structure:
        return filled(self.structs[name], fields)

    def call(self, function: str, stream: torch.cuda.Stream, *args: Any) -> None:
        """A function whose last argument is the queue. A struct goes by its address, a tensor by that of its first byte."""
        given = (c.byref(a) if isinstance(a, c.Structure) else c.c_void_p(a.data_ptr()) if isinstance(a, torch.Tensor) else a for a in args)
        with torch.cuda.device(stream.device):  # the default queue's handle is 0, and 0 means that of the card which is current (Xid 31 on 2026-12-25)
            code = getattr(self.so, function)(*given, c.c_void_p(stream.cuda_stream))
        if code:
            raise RuntimeError(f"{function}: CUDA error {code}")
