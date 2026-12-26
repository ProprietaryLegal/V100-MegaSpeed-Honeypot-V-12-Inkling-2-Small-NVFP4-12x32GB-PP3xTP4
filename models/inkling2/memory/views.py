# SPDX-License-Identifier: Apache-2.0
"""Card memory that somebody else has made, as a tensor: by its address, through DLPack. The tensor owns nothing: whoever made the memory frees it, after the last use."""
from __future__ import annotations

import ctypes as ct

import torch

CUDA, UINT, FLOAT = 2, 1, 2  # dlpack.h: kDLCUDA, kDLUInt, kDLFloat
KINDS = {torch.uint8: (UINT, 1), torch.float16: (FLOAT, 2)}


class _Tensor(ct.Structure):
    _fields_ = [("data", ct.c_void_p), ("device_kind", ct.c_int32), ("device", ct.c_int32), ("ndim", ct.c_int32), ("code", ct.c_uint8), ("bits", ct.c_uint8), ("lanes", ct.c_uint16),
                ("shape", ct.POINTER(ct.c_int64)), ("strides", ct.POINTER(ct.c_int64)), ("byte_offset", ct.c_uint64)]


class _Managed(ct.Structure):
    _fields_ = [("tensor", _Tensor), ("context", ct.c_void_p), ("deleter", ct.c_void_p)]


_kept: list[object] = []  # torch looks at these once more when the last view goes: a few hundred bytes each, for as long as the program runs


def view(address: int, shape: tuple[int, ...], strides: tuple[int, ...], device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """`strides` in bytes."""
    kind, size = KINDS[dtype]
    if len(shape) != len(strides) or any(n % size for n in (address, *strides)):
        raise ValueError(f"no {dtype} lies like this: {address:#x} {shape} {strides}")
    many = ct.c_int64 * len(shape)
    sizes, steps = many(*shape), many(*(n // size for n in strides))
    managed = _Managed(_Tensor(address, CUDA, device.index, len(shape), kind, 8 * size, 1, sizes, steps, 0), None, None)
    _kept.append((managed, sizes, steps))
    capsule = ct.pythonapi.PyCapsule_New
    capsule.restype, capsule.argtypes = ct.py_object, [ct.c_void_p, ct.c_char_p, ct.c_void_p]
    return torch.from_dlpack(capsule(ct.addressof(managed), b"dltensor", None))
