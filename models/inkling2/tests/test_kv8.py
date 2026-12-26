# SPDX-License-Identifier: Apache-2.0
"""The 8-bit form of keys and values in plain torch, against numbers worked out by hand and against the bound that 256 levels allow, and a conversation's memory in it. No card: the kernels
are held against this module by prefill/tests/test_inkling2_read_attend.py."""
import pytest
import torch

from models.inkling2.engine import kv8
from models.inkling2.engine.slots import LayerSlots

torch.set_grad_enabled(False)


def test_bytes_worked_out_by_hand() -> None:
    """32 channels from 0 to 31: S = 31 * 1024 / 253.5 = 125.2229, in FP16 125.25 (steps of 1 / 16 there); o = -125.25 * (1 + 0.75 / 1024) = -125.3417, in FP16 -125.3125; so the code of k is
    8.1757 k + 0.511, rounded, and says 0.12231 code - 0.0625. Channels 32 to 47 are the piece 2, 48 to 63 the piece 3."""
    x = torch.zeros(2, 1, 8, 128)
    x[:, 0, 3, 32:64] = torch.arange(32.0)
    memory = kv8.slabs(kv8.encode(x))
    assert memory.shape == (2, 1, 1, 1152)
    (key,), (value,) = memory[:, 0]
    assert key[2 * 128 + 3 * 16 :][:8].tolist() == value[3 * 128 + 32 :][:8].tolist() == [1, 9, 17, 25, 33, 41, 50, 58]
    assert key[3 * 128 + 3 * 16 + 15] == value[3 * 128 + 63] == 254
    for slab in (key, value):
        assert slab[1024 + 3 * 16 + 4 :][:4].view(torch.float16).tolist() == [125.25, -125.3125]
        assert slab.count_nonzero() == 32 + 4  # everything else is zero, and reads as zero
    back = kv8.decode(kv8.rows(memory))
    for one in back[:, 0]:
        assert one[3, 32:36].tolist() == [0.059814453125, 1.0380859375, 2.017578125, 2.99609375]
        assert one[3, 63] == 31.0 and one[:3].count_nonzero() == 0


def test_error_stays_inside_half_a_step() -> None:
    """Half a step of a group's range (`most`), as the model has them, and for groups far from zero. A step is 1 / 253.5 of the range, 0.6 % more than 256 levels allow."""
    rnd = torch.Generator().manual_seed(1)
    x = torch.randn(2, 2, 256, 128, generator=rnd, dtype=torch.float64) * torch.rand(2, 2, 256, 1, generator=rnd, dtype=torch.float64) * 3
    x[:, :, ::7] += 1.5
    slabs = kv8.slabs(kv8.encode(x))
    assert slabs.shape == (2, 2, 32, 1152) and torch.equal(kv8.slabs(kv8.rows(slabs)), slabs)
    off = (kv8.decode(kv8.rows(slabs)).double() - x).abs()
    assert (off <= kv8.most(x)).all()
    near, g = off[:, :, 1:7].unflatten(-1, (4, 32)), x[:, :, 1:7].unflatten(-1, (4, 32))  # around zero: nothing but half a step and the number's own rounding to FP16
    assert (near <= 0.5006 / 253.5 * (g.amax(-1, keepdim=True) - g.amin(-1, keepdim=True)) + g.abs() * 2**-11 + 2**-25).all()


@pytest.mark.parametrize("eight", [False, True], ids=["FP16", "8 bits"])
def test_a_place_of_a_conversation_is_written_alone(eight: bool) -> None:
    """Layer 5 of two conversations of 64 places. A round of eight rows at place 60, four of them alive, whose dead rows go round to places 0 to 3 (as writing.py counts them), and a chunk
    of 24 rows at place 16: what was written comes back within the form's bound, and every other place keeps its bytes."""
    kv = torch.full((2, 2, 2, 8, 1152), 0x7F, dtype=torch.uint8) if eight else torch.full((2, 2, 2, 64, 256), 0x7F, dtype=torch.uint8).view(torch.float16)
    slots = LayerSlots(5, kv, torch.zeros(2, 32, 512), torch.zeros(2, 2, 32, 4608))
    slot, old = slots.one(1), kv.clone()
    assert (slots.eight, slots.places, slot.places, slots.one(1, used=16).places) == (eight, 64, 64, 16)
    rnd = torch.Generator().manual_seed(2)
    for at, there in (((60 + torch.arange(8)) % 64, torch.arange(8) < 4), (16 + torch.arange(24), torch.ones(24, dtype=torch.bool))):
        x = torch.randn(2, 2, len(at), 128, generator=rnd)
        slot.write(at, x, there)
        assert ((slot.read(at) - x)[:, :, there].abs() <= (0.5 / 255 * 8 if eight else 0) + 4 * 2**-11).all()  # a range of at most 8 for normal numbers, and none beyond 4 or 5
    bytes_ = lambda t: kv8.rows(t) if eight else t.view(torch.uint8)
    written = torch.tensor([place in range(60, 64) or place in range(16, 40) for place in range(64)])
    assert torch.equal(kv[0].view(torch.uint8), old[0].view(torch.uint8)) and torch.equal(bytes_(kv[1])[:, :, ~written], bytes_(old[1])[:, :, ~written])


def test_what_is_no_number_stays_visible() -> None:
    x = torch.ones(2, 1, 8, 128)
    x[:, :, 2, 5], x[:, :, 4, 100] = float("nan"), float("inf")
    x[:, :, 6, 64:96] = 0.75
    back = kv8.decode(kv8.rows(kv8.slabs(kv8.encode(x))))[1, 0]
    assert back[2, :32].isnan().all() and back[2, 32:].eq(1).all()
    assert back[4, 96:].isnan().all() and back[4, :96].eq(1).all()
    assert back[6, 64:96].eq(0.75).all()  # all alike: no range, and no division by it
