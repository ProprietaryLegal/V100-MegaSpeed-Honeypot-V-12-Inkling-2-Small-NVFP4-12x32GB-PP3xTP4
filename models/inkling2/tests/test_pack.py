# SPDX-License-Identifier: Apache-2.0
"""The pack: its permutation against qpn_prepack, its checker against spoiled files, its layout against the kernel that reads it.

Needs a card, the published files and at least layers 0 and 5 of the pack; what is missing is skipped by name, never passed."""
import ast
import ctypes
import hashlib
import json
import os
import random
import re
import shutil
from enum import IntEnum
from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors.numpy import load_file

from models.inkling2.build import built
from models.inkling2.pack import check, load, sums
from models.inkling2.pack.experts import cards
from models.inkling2.pack.whole import save
from models.inkling2.places import CASES, HF
from models.inkling2.places import PACKS as PACK

ROOT = Path(__file__).resolve().parents[3]

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="COULD NOT CHECK: no card")
needs_files = pytest.mark.skipif(not ((HF / "model-00001-of-00024.safetensors").exists() and (PACK / "L05r3.experts").exists()),
                                 reason="COULD NOT CHECK: published files or layers 0 and 5 of the pack are not there")


@pytest.fixture(autouse=True)
def a_place_of_three_gigabytes():
    """Every test starts with the same share of the card; the checker sets a smaller one, and it holds for the whole process."""
    torch.cuda.empty_cache()
    torch.cuda.set_per_process_memory_fraction(2.4 / 24)


def original():
    """qpn_prepack as the served engine has it, cut out of its module, because importing that needs all of vLLM."""
    source = ROOT / "shell/vllm/model_executor/layers/fused_moe/experts/skinny_sm70_moe.py"
    keep = [n for n in ast.parse(source.read_text()).body if getattr(n, "name", "") in ("QpnFragmentOrder", "_fragment_tables", "qpn_prepack")]
    assert len(keep) == 3
    scope = {"torch": torch, "IntEnum": IntEnum}
    exec(compile(ast.Module(keep, []), str(source), "exec"), scope)
    return lambda codes, scales: scope["qpn_prepack"](codes, scales, 16, scope["QpnFragmentOrder"].M8N8K4)


@pytest.mark.parametrize("w, rows, groups", [("w13_weight", 4608, 288), ("w2_weight", 4608, 144)])
def test_permutation_is_qpn_prepack(w, rows, groups):
    prepack, make = original(), torch.Generator("cuda").manual_seed(5)
    codes, scales = (torch.randint(0, 256, (2, rows, n), dtype=torch.uint8, device="cuda", generator=make) for n in (8 * groups, groups))
    ours = [cards(name, x.view(2, -1)) for name, x in ((w, codes), (w + "_scale", scales))]
    for e in range(2):
        for r in range(4):
            if w == "w13_weight":
                part = codes[e, 1152 * r : 1152 * (r + 1)], scales[e, 1152 * r : 1152 * (r + 1)]
            else:
                part = codes[e, :, 288 * r : 288 * (r + 1)].contiguous(), scales[e, :, 36 * r : 36 * (r + 1)].contiguous()
            for have, want in zip(ours, prepack(*part)):
                assert torch.equal(have[r, e], want)


def spoil_nibble(b):  # the two codes of one byte of expert 200's up matrix change places
    at = 200 * 36 * 288 * 256 + 12345
    at += int(np.argmax((b[at : at + 4096] & 15) != (b[at : at + 4096] >> 4)))
    b[at] = (b[at] >> 4) | ((b[at] & 15) << 4)
    return r"code13: 2 differ in experts \d+ to \d+; the first is expert 200, row \d+, input \d+ "


def spoil_scale(b):  # two neighbouring scales of expert 7's down matrix change places
    at = 1019215872 + 127401984 + 509607936 + 7 * 144 * 36 * 32 + 777
    at += int(np.argmax(b[at : at + 4096] != b[at + 1 : at + 4097]))
    b[at], b[at + 1] = int(b[at + 1]), int(b[at])
    return r"scale2: 2 differ in experts \d+ to \d+; the first is expert 7, row \d+, group \d+ "


def spoil_rows(b):  # rows 0 and 1 (lanes 0 and 1) of tile 9 of expert 383's down matrix change places
    at = 1019215872 + 127401984 + 383 * 144 * 36 * 256 + 9 * 36 * 256
    t = b[at : at + 36 * 256].reshape(36, 32, 8)
    t[:, [0, 1]] = t[:, [1, 0]].copy()
    return r"code2: \d\d\d+ differ in experts \d+ to 383; the first is expert 383, row 288, input \d+ "


@needs_files
def test_check_sees_spoiled_experts(capsys, monkeypatch):
    """Through the command itself. The sum beside the spoiled file is made to fit, so only the comparison can find the fault."""
    spoiled = CASES / "pack-spoiled"
    shutil.rmtree(spoiled, ignore_errors=True)
    spoiled.mkdir(parents=True)
    try:
        for r in range(4):
            for f in (f"L00r{r}.experts", f"L00r{r}.experts.sha256", f"L00r{r}.dense", f"L00r{r}.dense.sha256"):
                if f.startswith("L00r2.experts"):
                    shutil.copy(PACK / f, spoiled / f)
                else:
                    (spoiled / f).symlink_to(PACK / f)
        monkeypatch.setattr("sys.argv", ["check", str(spoiled), "--layers", "0"])
        assert check.main() == 0, capsys.readouterr().out
        b = np.memmap(spoiled / "L00r2.experts", np.uint8, "r+")
        wanted = [spoil(b) for spoil in (spoil_nibble, spoil_scale, spoil_rows)]  # each in another of the file's four blocks: one reading of 13 GB shows all three
        b.flush()
        (spoiled / "L00r2.experts.sha256").write_text(hashlib.sha256(b).hexdigest() + "  L00r2.experts\n")
        capsys.readouterr()
        assert check.main() == 1
        said = capsys.readouterr().out
        assert re.search(r"experts WRONG [0-9.]+ s\n", said) and "end: 3 faults" in said, said
        for one in wanted:
            assert re.search(r"\n    L00r2\.experts " + one, said), f"{one} is not in: {said}"
    finally:
        shutil.rmtree(spoiled)


def swap_rows(t):
    t["wide"][[3, 4]] = t["wide"][[4, 3]]


def one_bit(t):
    t["router_bias"].view(np.uint32)[17] ^= 1


def lags_turned(t):
    t["k_taps"] = t["k_taps"][::-1].copy()


def drop(t):
    del t["attn_query"]


@needs_files
@pytest.mark.parametrize("spoil, says", [(swap_rows, "wide: "), (one_bit, "router_bias: 1 values"), (lags_turned, "k_taps: "), (drop, "names differ: ['attn_query']")])
def test_check_sees_spoiled_dense(tmp_path, spoil, says):
    hub, wanted = check.Hub(HF), {}
    t = {k: v.copy() for k, v in load_file(PACK / "L05r1.dense").items()}
    wanted = check.dense_wanted(hub, 5, 1)
    order = list(json.loads((PACK / "L05r1.dense").read_bytes()[8:4096].rstrip(b" ")))
    save(tmp_path / "L05r1.dense", {k: torch.from_numpy(t[k]) for k in order})
    assert check.compare(hub, tmp_path / "L05r1.dense", wanted) == []
    spoil(t)
    save(tmp_path / "L05r1.dense", {k: torch.from_numpy(t[k]) for k in order if k in t})
    faults = check.compare(hub, tmp_path / "L05r1.dense", wanted)
    assert len(faults) == 1 and says in faults[0], faults


class Six(ctypes.Structure):
    _fields_ = [(n, ctypes.c_void_p) for n in ("code", "scale", "gs", "x", "y", "perm", "ids", "off")]


@pytest.fixture(scope="module")
def kernel():
    """research/template-experts/experts.cu for this model: the consumer of the layout, with NVIDIA's own multiply at its heart."""
    lib = ctypes.CDLL(str(built("inkling2_template_experts")))

    def run(down, code, scale, gs, x, routes):
        """The kernel on one expert: rows `routes` of the output."""
        one = lambda v: torch.tensor(v, dtype=torch.int32, device="cuda")  # noqa: E731
        y = torch.zeros(64, 4608 if down else 1152, dtype=torch.float16, device="cuda")
        perm, ids, off = one(routes + [0] * (64 - len(routes))), one([0] * 64), one([0] + [len(routes)] * 64)
        g = torch.tensor([gs], dtype=torch.float32, device="cuda")
        s = Six(*(t.data_ptr() for t in (code, scale, g, x, y, perm, ids, off)))
        assert lib.experts(ctypes.c_int(down), ctypes.byref(s), None) == 0
        torch.cuda.synchronize()
        return y[routes]

    return run


def decoded(run, down, code, scale, gs):
    """The matrix the kernel works with, column by column: it multiplies unit vectors."""
    inputs = 576 if down else 4608
    out = []
    for k in range(0, inputs, 8):
        x = torch.zeros(64 if down else 8, inputs, dtype=torch.float16, device="cuda")
        x[range(8), range(k, k + 8)] = 1
        out.append(run(down, code, scale, gs, x, list(range(8)) if down else list(range(0, 64, 8))))  # an up route's input row is route / 8
    return torch.cat(out).t().float()


@needs_files
@pytest.mark.parametrize("layer, r, e", [(0, 0, 0), (5, 3, 383)])
@pytest.mark.parametrize("down", [0, 1])
def test_the_kernel_reads_the_published_weights(kernel, down, layer, r, e):
    """code * scale * amax / denominator from the published bytes against what the multiply sees in the pack; four FP16 roundings lie between."""
    n, w = (144 * 36 * 32, "w2") if down else (36 * 288 * 32, "w13")
    start = 1019215872 + 127401984 if down else 0
    with open(PACK / f"L{layer:02d}r{r}.experts", "rb") as f:
        f.seek(start + e * n * 8)
        code = torch.frombuffer(bytearray(f.read(n * 8)), dtype=torch.uint8).cuda()
        f.seek(start + 384 * n * 8 + e * n)
        scale = torch.frombuffer(bytearray(f.read(n)), dtype=torch.uint8).cuda()
    hub = check.Hub(HF)
    p = f"model.llm.layers.{layer}.mlp.experts.{w}_weight"
    room = torch.empty(16 << 20, dtype=torch.uint8)
    room = room[-room.data_ptr() % 4096 :]
    codes = check.nibbles(hub.bytes(p, e, e + 1, room)[0].clone()).long()
    scales = hub.bytes(p + "_scale", e, e + 1, room)[0].clone().long()
    fp4 = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6])
    value = fp4[codes & 7] * torch.where(codes >= 8, -1.0, 1.0)
    fp8 = torch.where(scales >> 3 > 0, (1 + (scales & 7) / 8) * 2.0 ** ((scales >> 3) - 7), (scales & 7) / 8 * 2.0**-6)
    gs = float(hub.values(p + "_amax")[e] / hub.values(p + "_outer_scale_denominator")[0])
    want = (value * fp8.repeat_interleave(16, 1) * gs)[:, 576 * r : 576 * (r + 1)] if down else (value * fp8.repeat_interleave(16, 1) * gs)[1152 * r : 1152 * (r + 1)]
    dense = load_file(PACK / f"L{layer:02d}r{r}.dense")
    packed_gs = float(dense["down_gs" if down else "up_gs"][e])
    assert packed_gs == gs
    have = decoded(kernel, down, code, scale, packed_gs).cpu()
    assert have.shape == want.shape and (have - want).abs().max() <= 2**-24 + 0 * gs or ((have - want).abs() <= want.abs() * 2**-9 + 2**-24).all()
    assert (want != 0).float().mean() > 0.5  # the comparison was not of zeros
    lanes = code.view(-1, 32, 8)
    lanes[:, [0, 1]] = lanes[:, [1, 0]].clone()
    spoiled = decoded(kernel, down, code, scale, packed_gs).cpu()
    assert not ((spoiled - want).abs() <= want.abs() * 2**-9 + 2**-24).all()


def on_card(n):
    return torch.empty(n, dtype=torch.uint8, device="cuda")


def in_the_cache(path):
    """Share of the file in the file cache by mincore, the kernel's older way to say it: a second opinion on the loader's own count."""
    size, libc = path.stat().st_size, ctypes.CDLL(None, use_errno=True)
    libc.mmap.restype, seen = ctypes.c_void_p, np.empty(-(-size // 4096), np.uint8)
    with open(path, "rb") as f:
        at = ctypes.c_void_p(libc.mmap(None, ctypes.c_size_t(size), 1, 1, f.fileno(), ctypes.c_long(0)))  # to read, shared
    assert libc.mincore(at, ctypes.c_size_t(size), ctypes.c_void_p(seen.ctypes.data)) == 0
    libc.munmap(at, ctypes.c_size_t(size))
    return (seen & 1).mean()


def forget(path):
    """Out of the file cache with it."""
    with open(path, "rb+") as f:
        os.fsync(f.fileno())
        os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
    assert in_the_cache(path) < 0.01, "COULD NOT CHECK: the file does not leave the cache"


@pytest.fixture
def folder():
    """On the drive of the packs, for copies that nobody else reads: the test decides what of them lies in the file cache."""
    f = CASES / "pack-copy"
    shutil.rmtree(f, ignore_errors=True)
    f.mkdir(parents=True)
    yield f
    shutil.rmtree(f)


@needs_files
def test_loader_brings_the_file(folder):
    """Past the file cache, through it, and from it: the card holds what an ordinary read of the file gives, tensor by tensor what the safetensors library gives. Of the experts nine pieces and a
    part of a tenth, more than all workers' buffers hold; the whole file has 52 of the same."""
    experts, dense = folder / "L05r1.experts", folder / "L05r1.dense"
    with open(PACK / experts.name, "rb") as f:
        begins = f.read(9 * load.PIECE + 1001 * load.PAGE)
    assert len(begins) > 3 * load.PINS * load.PIECE
    experts.write_bytes(begins)
    experts.with_name(experts.name + ".sha256").write_text(f"{hashlib.sha256(begins).hexdigest()}  {experts.name}\n")
    for f in (dense.name, f"{dense.name}.sha256"):
        shutil.copy(PACK / f, folder / f)
    both, want = experts.stat().st_size + dense.stat().st_size, load_file(PACK / "L05r1.dense")
    room = on_card(experts.stat().st_size)
    copy, views = load.tensors(dense, on_card)
    for f in (experts, dense):
        forget(f)  # reading the header brought the first pages
    for keep, from_memory, stays in ((0, 0, 0), (10**12, 0, 1), (0, both, 1)):
        room.zero_(), copy.to.zero_()
        report = load.load([load.Copy(experts, room), copy], workers=3, keep=keep, sums="host")
        print(report.text())
        assert report.memory == from_memory and report.bytes == both
        for f in (experts, dense):
            assert abs(in_the_cache(f) - stays) < 0.01 and abs(load.in_memory(f) - stays) < 0.01, f
        assert np.array_equal(np.frombuffer(begins, np.uint8), room.cpu().numpy())
        assert views.keys() == want.keys()
        for name, t in views.items():
            assert t.cpu().numpy().tobytes() == want[name].tobytes() and tuple(t.shape) == want[name].shape, name


@needs_files
def test_loader_refuses(tmp_path):
    for f in ("L05r1.dense", "L05r1.dense.sha256"):
        shutil.copy(PACK / f, tmp_path / f)
    path = tmp_path / "L05r1.dense"
    copy, _ = load.tensors(path, on_card)
    assert load.load([copy], workers=2, sums="host").bytes == path.stat().st_size
    b = np.memmap(path, np.uint8, "r+")
    b[-1000] ^= 4
    b.flush()
    with pytest.raises(ValueError, match="the file beside it says"):
        load.load([copy] * 5, workers=2, sums="host")
    with pytest.raises(ValueError, match="do not fill"):
        load.load([load.Copy(path, copy.to[:-256], copy.skip)], workers=2)
    with open(path, "r+b") as f:
        f.truncate(path.stat().st_size - 4096)
    with pytest.raises(ValueError, match="do not fill"):
        load.load([copy], workers=2)


@pytest.mark.parametrize("gigabytes, layers", [(17, 0), (200, 26), (400, 48)])
def test_kept_files_fall_on_every_board(tmp_path, gigabytes, layers):
    """48 layers as large as ours (empty files of that length). In 200 GB: all dense files (10.2), the table, head and drafter (7.6), and (200 - 17.8) / 6.88 = 26.5 layers of experts."""
    sizes = {f"L{n:02d}r{r}.{w}": b for n in range(48) for r in range(4) for w, b in (("experts", 1719926784), ("dense", 53136640))}
    sizes |= {f"{w}.r{r}": b for r in range(4) for w, b in (("embed", 463163392), ("head", 463200256), ("draft", 969903104))}
    for name, size in sizes.items():
        with open(tmp_path / name, "wb") as f:
            f.truncate(size)
    files = [tmp_path / n for n in sizes]
    kept = load.kept(files, gigabytes * 10**9)
    assert sum(sizes[f.name] for f in kept) <= gigabytes * 10**9
    assert kept == load.kept(random.Random(1).sample(files, len(files)), gigabytes * 10**9)
    whole = [n for n in range(48) if all(tmp_path / f"L{n:02d}r{r}.experts" in kept for r in range(4))]
    assert len(whole) == layers
    for cut in ((0, 16, 32, 48), (0, 17, 33, 48)):
        boards = [sum(a <= n < b for n in whole) for a, b in zip(cut, cut[1:])]
        assert max(boards) - min(boards) <= 3, boards


@needs_files
def test_warm_fills_the_file_cache(folder):
    for r in range(4):
        for f in (f"L00r{r}.dense", f"L00r{r}.dense.sha256"):
            shutil.copy(PACK / f, folder / f)
        forget(folder / f"L00r{r}.dense")
    files = [folder / f"L00r{r}.dense" for r in range(4)]
    print(load.warm(folder, sum(f.stat().st_size for f in files[:3])))
    assert [round(in_the_cache(f), 2) for f in files] == [1, 1, 1, 0]


def test_the_cards_sum_is_the_arithmetic():
    """Against Python's own integers, over the seam between two pieces; one bit, two words that changed places: another sum."""
    n = sums.WORDS + 1000
    data = torch.randint(0, 256, (8 * n,), dtype=torch.uint8, device="cuda", generator=torch.Generator("cuda").manual_seed(3))
    words = np.frombuffer(data.cpu().numpy().tobytes(), np.uint64).tolist()
    want = (sum(words) % 2**64, sum((i + 1) * w for i, w in enumerate(words)) % 2**64)
    assert sums.on_card(data) == want
    data[8 * sums.WORDS + 5] ^= 16
    assert sums.on_card(data)[0] != want[0]
    data[8 * sums.WORDS + 5] ^= 16
    w = data.view(torch.int64)
    w[[7, n - 9]] = w[[n - 9, 7]].clone()
    again = sums.on_card(data)
    assert again[0] == want[0] and again[1] != want[1]


def test_half_bits_is_ieee():
    """The checker's integer rounding of BF16 to FP16 against numpy's, for every BF16 number that FP16 can hold."""
    b = np.arange(1 << 16, dtype=np.uint16)
    b = b[(b >> 7 & 0xFF) <= 142]
    want = (b.astype(np.uint32) << 16).view(np.float32).astype(np.float16).view(np.uint16)
    have = check.half_bits(torch.from_numpy(b.view(np.int16).copy()).cuda()).cpu().numpy()
    assert np.array_equal(have, want.astype(np.int32)) and len(b) == 2 * 143 * 128
