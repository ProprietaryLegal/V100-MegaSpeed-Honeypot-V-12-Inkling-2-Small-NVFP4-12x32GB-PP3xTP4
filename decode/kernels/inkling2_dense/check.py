# SPDX-License-Identifier: Apache-2.0
"""Is the multiply right? Every expected value comes from the published BF16 numbers and FP64 arithmetic, none from a kernel.

Runs on any card (3090 for the function, V100 for the real thing). Each check returns what is wrong, or nothing.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

from dense import Library, Matrix, filled, padded, reading_order

U32 = 2.0**-24  # half a step of FP32 at 1


@dataclass(frozen=True)
class Case:
    """w: BF16 [rows][k]; rows of the three groups; xs: FP16 [8][k], one or three."""

    name: str
    w: torch.Tensor
    rows: tuple[int, int, int]
    xs: tuple[torch.Tensor, ...]

    @property
    def starts(self) -> tuple[int, int, int]:
        return 0, self.rows[0], self.rows[0] + self.rows[1]


def held(w: torch.Tensor, bits: int) -> torch.Tensor:
    """What `bits` can hold of w (FP64), from the words of tile.cuh and nothing else.

    16: all of it. 12 and 11: eight significant bits, but no finer than 2^-21 (2^-13) of the power of two below the row's largest value.
    8 (9): q * f in FP16, q a whole number from -127 to 127 (255), f the smallest of the 256 factors (1 + m / 32) * 2^(b - 7) with which the largest of 32 neighbours becomes
    127 (255) or less when rounded; before that the row is divided by the smallest power of two that leaves every factor it needs within those 256."""
    if w.shape[0] > 1024:  # piece by piece: these are FP64
        return torch.cat([held(some, bits) for some in w.split(1024)])
    v = w.double()
    if bits == 16:
        return v
    if bits in (12, 11):
        top = torch.exp2(torch.floor(torch.log2(v.abs().amax(1, keepdim=True).clamp_min(1e-300))))
        step, whole = top * 2.0 ** {12: -21, 11: -13}[bits], top * 2.0 ** {12: -14, 11: -6}[bits]
        return torch.where(v.abs() < whole, torch.round(v / step) * step, v)
    return together(*chosen(v, bits))


def factors(device: torch.device) -> torch.Tensor:
    return torch.tensor([(1 + m / 32) * 2.0 ** (b - 7) for b in range(8) for m in range(32)], dtype=torch.float64, device=device)


def chosen(v: torch.Tensor, bits: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The codes [rows][k], the factors' numbers [rows][k / 32] and the rows' powers of two with which 9 or 8 bits hold v (FP64)."""
    groups, every, most = v.view(v.shape[0], -1, 32), factors(v.device), 2 ** (bits - 1) - 1
    need = groups.abs().amax(2) / (most + 0.499)  # rounds to `most`
    row = torch.exp2(torch.ceil(torch.log2(need.amax(1).clamp_min(1e-300) / every[-1])))
    which = torch.searchsorted(every, (need / row[:, None]).contiguous())
    return torch.round(groups / row[:, None, None] / every[which][..., None]).clamp(-most, most).view_as(v), which, row


def together(code: torch.Tensor, which: torch.Tensor, row: torch.Tensor) -> torch.Tensor:
    f = factors(code.device)[which].repeat_interleave(32, 1)
    return (code.double() * f).float().half().double() * row.double()[:, None]


def format_error(case: Case, bits: int) -> tuple[float, float]:
    """What the format itself does to this case's results: the largest error of a weight over the power of two below its row's largest, and the results' error over their size (rms)."""
    x, worst, off, size = case.xs[0].double(), 0.0, 0.0, 0.0
    for some in case.w.split(1024):
        w = some.double()
        d = held(some, bits) - w
        worst = max(worst, float((d.abs() / torch.exp2(torch.floor(torch.log2(w.abs().amax(1, keepdim=True))))).max()))
        off, size = off + float((x @ d.T).square().sum()), size + float((x @ w.T).square().sum())
    return worst, (off / size) ** 0.5


def poison(shape: tuple[int, ...], dtype: torch.dtype, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """An output full of NaN with 4096 guard numbers on either side."""
    n = 1
    for d in shape:
        n *= d
    whole = torch.full((n + 8192,), float("nan"), dtype=dtype, device=device)
    whole[:4096], whole[-4096:] = 7.0, 7.0
    return whole, whole[4096:-4096].view(shape)


def torn(whole: torch.Tensor) -> bool:
    return not (bool((whole[:4096] == 7.0).all()) and bool((whole[-4096:] == 7.0).all()))


def every_weight(lib: Library, case: Case, bits: int, rows_at_once: int = 8) -> list[str]:
    """x = the identity: every weight must come out at its own place, bit for bit as `held` says, and what is filled up must be zero."""
    m = Matrix.of(lib, case.w, case.rows, bits)
    k, dev, bad = case.w.shape[1], case.w.device, []
    want = held(case.w, bits)
    lost = sum(int((a != b.double()).sum()) for a, b in zip(want.split(1024), case.w.split(1024)))
    if m.inexact != lost:
        bad.append(f"prepare counted {m.inexact} inexact weights, there are {lost}")
    wrong = padding = 0
    for at in range(0, k, rows_at_once):
        x = torch.zeros(8, k, dtype=torch.float16, device=dev)
        x[torch.arange(8, device=dev), at + torch.arange(8, device=dev)] = 1.0
        whole, y = poison((8, m.width), torch.float32, dev)
        m.multiply(m.args((x,), y, passing=at // rows_at_once % 2 == 1))
        if torn(whole):
            return [*bad, "wrote outside y"]
        for g, n in enumerate(case.rows):
            if n:
                s, col = case.starts[g], m.columns[g]
                wrong += int((y[:, col:col + n].double() != want[s:s + n, at:at + 8].T).sum())
                padding += int((y[:, col + n:col + filled(n)] != 0).sum())
    if wrong:
        bad.append(f"{wrong} of {case.w.numel()} weights do not come out as they are")
    if padding:
        bad.append(f"{padding} numbers in the padding are not zero")
    return bad


def for_reading(lib: Library, case: Case, bits: int) -> list[str]:
    """What a chunk of reading multiplies with. 16 bits: as prepared; fewer: opened from the order of writing. Every number as `held` says, none subnormal in FP16 (with
    16 bits: at most one in a million, chip.py says that the tensor cores take them), zeros where a tile has no row; a dead chunk opens nothing."""
    m, bad = Matrix.of(lib, case.w, case.rows, bits), []
    read = m if bits == 16 else m.opened()
    got, want, at = reading_order(read), held(case.w, bits), 0
    for g, n in enumerate(case.rows):
        s = case.starts[g]
        wrong, rest = int((got[at:at + n] != want[s:s + n]).sum()), int((got[at + n:at + padded(n)] != 0).sum())
        if wrong or rest:
            bad.append(f"for reading, group {g}: {wrong} numbers are wrong, {rest} are not zero where there is no row")
        at += padded(n)
    size = read.data[: -4 * at].view(torch.float16).float().abs()
    small = int(((size > 0) & (size < 2.0**-14)).sum())
    if small > (size.numel() / 1e6 if bits == 16 else 0):
        bad.append(f"for reading: {small} of {size.numel()} numbers are subnormal in FP16")
    if bits != 16:
        head, buffer = torch.zeros(16, dtype=torch.int32, device=case.w.device), torch.full_like(read.data, 0x5A)
        if not bool((m.opened(head, buffer).data == 0x5A).all()):
            bad.append("for reading: a dead chunk was opened")
    return bad


def truth(case: Case, bits: int) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """For each group: the exact products with what the format holds, and half a step of FP32 at the sum of the sizes (FP64)."""
    exact, unit = [], []
    all_w = held(case.w, bits)
    for g, n in enumerate(case.rows):
        x = case.xs[g if len(case.xs) == 3 else 0].double()
        w = all_w[case.starts[g]:case.starts[g] + n]
        exact.append(x @ w.T)
        unit.append(U32 * (x.abs() @ w.abs().T))
    return exact, unit


def half_step(v: torch.Tensor) -> torch.Tensor:
    """Half a step of FP16 at v."""
    e = torch.floor(torch.log2(v.abs().clamp_min(2.0**-14)))
    return torch.exp2(e - 11)


# How far a right kernel may be from the exact sum before it rounds its result. A step of the tensor core (a sum and four products) is not exactly rounded: MEASURED
# (chip.py), off by at most 4.5 half steps of FP32 at the largest number that goes in. No sum goes through more than k / 32 such steps and 16 plain additions and
# products. That bound must hold for every value; and since errors do not all point one way, the FP32 results must be within two half steps in the root mean square.
STEP, USUAL = 5, 2.0


def judge(y: torch.Tensor, case: Case, bits: int, columns: tuple[int, int, int], what: str) -> list[str]:
    bad = []
    exact, unit = truth(case, bits)
    ways = case.w.shape[1] // 32 * STEP + 16
    for g, n in enumerate(case.rows):
        if not n:
            continue
        got = y[:, columns[g]:columns[g] + n].double()
        limit = ways * unit[g] + (half_step(exact[g]) * 1.0001 if y.dtype == torch.float16 else 0)
        off = (got - exact[g]).abs()
        far = ~(off <= limit)  # NaN counts as far
        if bool(far.any()):
            i = int(torch.where(torch.isnan(off), torch.inf, off / limit).argmax())
            bad.append(f"{what}, group {g}: {int(far.sum())} of {far.numel()} values too far, worst at row {i // n} column {i % n}: {got.flatten()[i]:.6g} for {exact[g].flatten()[i]:.6g}")
        if y.dtype == torch.float32:
            usual = float((off / unit[g]).square().mean().sqrt())
            if not usual <= USUAL:
                bad.append(f"{what}, group {g}: {usual:.2f} half steps of the sum of the sizes off in the root mean square")
        if bool((y[:, columns[g] + n:columns[g] + filled(n)] != 0).any()):
            bad.append(f"{what}, group {g}: padding not zero")
    return bad


def rows_of_the_case(lib: Library, case: Case, bits: int) -> list[str]:
    """The case's own rows: FP32, FP16 and mail results, near the exact ones, the same bits in repeats and with weights marked as read once, nothing written elsewhere."""
    m, dev, bad = Matrix.of(lib, case.w, case.rows, bits), case.w.device, []
    for dtype in (torch.float32, torch.float16):
        seen = []
        for passing in (False, False, True):
            whole, y = poison((8, m.width), dtype, dev)
            m.multiply(m.args(case.xs, y, passing=passing))
            if torn(whole):
                bad.append(f"{dtype}: wrote outside y")
            seen.append(y.clone())
        if any(not torch.equal(a.view(torch.uint8), seen[0].view(torch.uint8)) for a in seen):
            bad.append(f"{dtype}: repeats differ")
        bad += judge(seen[0], case, bits, m.columns, str(dtype)[6:])
    return bad


def mail(lib: Library, case: Case, bits: int) -> list[str]:
    """Four cards' parts through the mailboxes: right rows, the pattern 0x7f7f never sent, the own box left alone."""
    m, dev, bad = Matrix.of(lib, case.w, case.rows, bits), case.w.device, []
    # One product is made to be exactly the FP16 pattern 0x7f7f (a NaN): x has it, times a weight of the matrix it stays a NaN of the card's own choice,
    # so the pattern is planted where it can be seen: by a row of x that is NaN every sum of that row is a NaN, and none of them may read as "empty".
    xs = tuple(x.clone() for x in case.xs)
    for x in xs:
        x[7] = float("nan")
    for card in range(4):
        boxes = [poison((8, m.width), torch.float16, dev) for _ in range(4)]
        for _, b in boxes:
            b.view(torch.int16).fill_(0x7F7F)
        whole, y = poison((8, m.width), torch.float16, dev)
        m.multiply(m.args(xs, y, card=card, boxes=tuple(b for _, b in boxes), passing=card % 2 == 1))
        if torn(whole) or any(torn(w) for w, _ in boxes):
            bad.append(f"card {card}: wrote outside y or a mailbox")
        for r, (_, b) in enumerate(boxes):
            raw = b.view(torch.int16)
            if r == card:
                if not bool((raw == 0x7F7F).all()):
                    bad.append(f"card {card} wrote into its own mailbox")
                continue
            if bool((raw == 0x7F7F).any()):
                bad.append(f"card {card} to {r}: {int((raw == 0x7F7F).sum())} halves still read as empty")
            if not torch.equal(b[:7].view(torch.int16), y[:7].view(torch.int16)):
                bad.append(f"card {card} to {r}: not what the card kept itself")
        kept = y.clone()
        kept[7] = 0
        calm = Case(case.name, case.w, case.rows, tuple(torch.cat([x[:7], torch.zeros_like(x[:1])]) for x in case.xs))
        bad += judge(kept, calm, bits, m.columns, f"mail from card {card}")
    return bad


def short_rounds(lib: Library, case: Case, bits: int, send: bool) -> list[str]:
    """live = 0 to 8: the live rows as in a full round, bit for bit, whatever stands in the others; not one byte written for the others, to y or to a neighbour."""
    m, dev, bad = Matrix.of(lib, case.w, case.rows, bits), case.w.device, []

    def run(xs: tuple[torch.Tensor, ...], live: int | None) -> list[torch.Tensor]:
        boxes = [torch.full((8, m.width), 0x7F7F, dtype=torch.int16, device=dev) for _ in range(4 if send else 0)]
        y = torch.full((8, m.width), 0x5A5A, dtype=torch.int16, device=dev)
        head = None if live is None else torch.tensor([1, 0, 17, live, *[5] * 8, 0, 0, -1, 0], dtype=torch.int32, device=dev)
        m.multiply(m.args(xs, y.view(torch.float16), card=1, boxes=tuple(b.view(torch.float16) for b in boxes), head=head, passing=live is not None and live % 2 == 1))
        return [y, *boxes]

    full = run(case.xs, None)
    for live in range(9):
        spoiled = tuple(x.clone() for x in case.xs)
        for x in spoiled:
            x[live:] = float("nan")
        for n, (got, all_rows) in enumerate(zip(run(spoiled, live), full)):
            where = "y" if n == 0 else f"box {n - 1}"
            if not torch.equal(got[:live], all_rows[:live]):
                bad.append(f"live {live}, {where}: the live rows are not those of a full round")
            if not bool((got[live:] == (0x5A5A if n == 0 else 0x7F7F)).all()):
                bad.append(f"live {live}, {where}: {int((got[live:] != (0x5A5A if n == 0 else 0x7F7F)).sum())} halves of rows that are not live were written")
    return bad


def main() -> None:
    """python check.py LIB CASES: every check on this card, for cases saved by save_cases()."""
    import sys
    from pathlib import Path

    lib, bad = Library(Path(sys.argv[1])), 0
    print(torch.cuda.get_device_name())
    for name, w, rows, xs in torch.load(sys.argv[2], weights_only=True):
        case = Case(name, w.cuda(), tuple(rows), tuple(x.cuda() for x in xs))
        sends = rows[1] == 0 and w.shape[1] == 1536
        for bits in (16, 12, 11, 9, 8):
            said = for_reading(lib, case, bits)
            if bits != 16:
                said += every_weight(lib, case, bits) + rows_of_the_case(lib, case, bits) + short_rounds(lib, case, bits, sends) + (mail(lib, case, bits) if sends else [])
            print(f"{name}, {bits} bits: {'right' if not said else said}", flush=True)
            bad += bool(said)
    if bad:
        raise SystemExit(f"{bad} checks failed")


if __name__ == "__main__":
    main()
