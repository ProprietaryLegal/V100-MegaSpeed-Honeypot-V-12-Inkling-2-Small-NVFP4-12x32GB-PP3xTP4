# SPDX-License-Identifier: Apache-2.0
"""Three things PTX leaves open, asked of the chip itself: what mma.m8n8k4 does with subnormal FP16 inputs and which FP16 pattern the conversion makes of an
FP32 NaN (every bit pattern, not a sample), and how exactly one step of the tensor core rounds.

    python chip.py
"""
import ctypes as c

import torch

from models.inkling2.build import built

DEV = torch.device("cuda")
so = c.CDLL(str(built("inkling2_dense_replay")))


def stream() -> c.c_void_p:
    return c.c_void_p(torch.cuda.current_stream().cuda_stream)


def product(a: torch.Tensor, b: torch.Tensor, c0: torch.Tensor | None = None) -> torch.Tensor:
    """a: FP16 [n][8 rows][4], b: FP16 [n][4][8], c0: FP32 [n][8][8], zeros if not given; n a multiple of 4. The tensor core's c0 + a @ b in FP32, by the fragment
    places of PTX ISA 9.5, 9.7.16.5.1."""
    n = a.shape[0]
    lane = torch.arange(32, device=DEV)
    warp, quad = torch.arange(n // 4, device=DEV)[:, None], (lane >> 2) & 3
    which, line = warp * 4 + quad, (lane & 3) + (lane >> 4) * 4
    fa, fb = a[which, line].contiguous(), b.transpose(1, 2)[which, line].contiguous()
    i = torch.arange(8, device=DEV)
    place = which[:, :, None], ((lane & 1) + (lane >> 4) * 4)[:, None] + (i & 2), (lane & 2)[:, None] + (i & 4) + (i & 1)
    got = torch.zeros(n // 4, 32, 8, device=DEV) if c0 is None else c0[place].contiguous()
    if so.replay_product(c.c_void_p(fa.data_ptr()), c.c_void_p(fb.data_ptr()), c.c_void_p(got.data_ptr()), n // 4, stream()):
        raise RuntimeError("replay_product")
    out = torch.full((n, 8, 8), float("nan"), device=DEV)
    out[place] = got
    return out


def rounding() -> None:
    """One step, C + four products, against the exact sum (FP64 holds it: factors of 11 bits between 2^-4 and 1, C of 24 bits up to 64)."""
    g = torch.Generator(DEV).manual_seed(1)
    n = 1 << 16
    a, b = ((torch.rand(n, *shape, generator=g, device=DEV) * 0.9375 + 0.0625).half() * (torch.randint(0, 2, (n, *shape), generator=g, device=DEV) * 2 - 1) for shape in ((8, 4), (4, 8)))
    for size in (0.0, 1.0, 64.0):
        c0 = (torch.rand(n, 8, 8, generator=g, device=DEV) * 2 - 1) * size
        exact = c0.double() + a.double() @ b.double()
        off = product(a, b, c0).double() - exact
        half = torch.exp2(torch.floor(torch.log2(exact.abs().clamp_min(2.0**-30))) - 24)
        largest = torch.exp2(torch.floor(torch.log2(torch.maximum(c0.double().abs(), (a.double().abs() @ b.double().abs())))) - 24)
        print(f"one step of mma.m8n8k4, C up to {size:g}: off by at most {float((off.abs() / half).max()):.2f} half steps of the result, {float((off.abs() / largest).max()):.3f} of the largest "
              f"number that goes in; exactly rounded {float((off.abs() <= half).double().mean()):.4f} of all; mean towards zero {float((-off * exact.sign() / half).mean()):+.4f} half steps")


def main() -> None:
    print(torch.cuda.get_device_name())
    every = torch.arange(65536, device=DEV, dtype=torch.int32).to(torch.int16).view(torch.float16)
    size = every.float().abs()
    low, normal = (size > 0) & (size < 2.0**-14), torch.isfinite(size) & ((size >= 2.0**-14) | (size == 0))
    four = torch.eye(4, device=DEV, dtype=torch.float16)
    for by in (1.0, 1024.0):
        # every pattern as a weight (B), x picks it; then every pattern as x (A), the weight picks it
        b = every.view(2048, 4, 8)
        as_b = product((torch.cat([four, four]) * by).expand(2048, 8, 4).contiguous(), b)[:, :4].reshape(-1)
        a = every.view(2048, 8, 4)
        as_a = product(a, (torch.cat([four, four], 1) * by).expand(2048, 4, 8).contiguous())[:, :, :4].reshape(-1)
        for what, got in (("weight", as_b), ("x", as_a)):
            right = got.double() == every.double() * by
            print(f"mma.m8n8k4, every FP16 pattern as {what}, times {by:.0f}: normal numbers and zeros exact {int(right[normal].sum())} of {int(normal.sum())}; "
                  f"subnormal ones exact {int(right[low].sum())} of {int(low.sum())}, made zero {int((got[low] == 0).sum())}")
    rounding()
    seen = torch.zeros(65536, dtype=torch.int32, device=DEV)
    for sign in (0, 1 << 31):
        for base in range(0x7F800000, 0x80000000, 1 << 22):
            if so.replay_convert(c.c_uint32(base + sign), 1 << 14, c.c_void_p(seen.data_ptr()), stream()):
                raise RuntimeError("replay_convert")
    print("FP32 to FP16, every NaN and infinity becomes one of", [hex(i) for i in seen.nonzero().flatten().tolist()], "; 0x7f7f made", int(seen[0x7F7F]), "times")


if __name__ == "__main__":
    main()
