"""Selected port of 20e8f10: preserve FP32 physical operators in ambient AMP.

Only the branch projection/cascade and NO convolution are isolated; clock
dtypes, batch-resize transaction, volume state admission and all other
mechanisms retain current main behavior. No production/GPU claim.
"""
import copy
import math

import pytest
import torch

from ziwago.chemistry.volume import VolumeTransmission
from ziwago.core.dendrite import DendriticTree

HALF = (torch.float16, torch.bfloat16)
FIELDS = ("no", "h2s", "ecb_field", "last_eject", "attract_dur")


@pytest.mark.parametrize("dtype", HALF)
def test_amp_preserves_both_sides_of_physical_plateau_threshold(dtype):
    tree = DendriticTree(2, 1, n_branch=1)
    tree.w_syn.fill_(1.)
    control = copy.deepcopy(tree)
    x = torch.linspace(1.175, 1.195, 201).unsqueeze(1)
    spikes = torch.zeros(len(x), 2)
    ref = control.step(x, spikes, dt=10.)
    expected = x[:, 0] > 45 / (60 * (1 - math.exp(-1)))
    assert expected.any() and not expected.all()
    assert torch.equal(control.plateau[:, 0, 0] > 0, expected)
    receipt = []
    with torch.autocast("cpu", dtype=dtype):
        got = tree.step(x, spikes, dt=10., plateau_receipt=receipt)
        assert torch.is_autocast_enabled("cpu")
    assert len(receipt) == 1 and torch.equal(receipt[0], control.plateau > 0)
    assert torch.equal(tree.branch_v, control.branch_v)
    assert torch.equal(got, ref)


@pytest.mark.parametrize("dtype", HALF)
@pytest.mark.parametrize("apical", [False, True])
def test_amp_preserves_heterogeneous_branch_history(dtype, apical):
    tree = DendriticTree(17, 11, seed=13)
    tree.center_basal_drive = True
    tree.strict_event_integrity = True
    tree.reset_state(3)
    tree.branch_v[:, 0, :] = -12.
    tree.bap_time[:, 1] = 2.
    tree.plateau[1, 3, 5] = 8.
    ref = copy.deepcopy(tree)
    gen = torch.Generator().manual_seed(727)
    for dt in (.2, 1., 5., .125):
        x = torch.randn(3, 11, generator=gen)
        s = (torch.rand(3, 17, generator=gen) > .6).float()
        a = 15 * torch.randn(3, 17, generator=gen) - 48 if apical else None
        before = tree.branch_v
        original = before.clone()
        with torch.autocast("cpu", dtype=dtype):
            got = tree.step(x, s, a, dt=dt)
            assert torch.is_autocast_enabled("cpu")
        assert torch.equal(got, ref.step(x, s, a, dt=dt))
        assert torch.equal(before, original)
        for key in ("branch_v", "plateau", "bap_time", "_last_branch_act", "_last_on"):
            assert torch.equal(getattr(tree, key), getattr(ref, key)), key
        assert tree.plateau.shape == (3, 17, 7)


@pytest.mark.parametrize("dtype", HALF)
def test_fp32_diffusion_survives_ambient_autocast(dtype):
    volume = VolumeTransmission(256)
    control = copy.deepcopy(volume)
    ca = torch.linspace(.05, 2., 256)
    spikes = (ca > 1.).float()
    for _ in range(3):
        control.step(ca, spikes)
        with torch.autocast("cpu", dtype=dtype):
            volume.step(ca, spikes)
            assert torch.is_autocast_enabled("cpu")
        for key in FIELDS:
            assert torch.equal(getattr(volume, key), getattr(control, key)), key


@pytest.mark.parametrize("dtype", HALF)
def test_amp_preserves_strict_invalid_dendritic_batch_resize(dtype):
    tree = DendriticTree(3, 2)
    tree.strict_event_integrity = True
    old = tuple(getattr(tree, name) for name in ("branch_v", "plateau", "bap_time"))
    receipt = []
    with torch.autocast("cpu", dtype=dtype):
        with pytest.raises(ValueError, match="nonfinite dendritic"):
            tree.step(torch.full((2, 2), float("inf")), torch.zeros(2, 3),
                      plateau_receipt=receipt)
        assert torch.is_autocast_enabled("cpu")
    assert not receipt
    assert all(getattr(tree, name) is x for name, x in
               zip(("branch_v", "plateau", "bap_time"), old, strict=True))


@pytest.mark.parametrize("dtype", HALF)
def test_reduced_precision_reset_and_restored_fractional_clocks(dtype):
    tree = DendriticTree(2, 3)
    tree.reset_state(1, dtype=dtype)
    assert tree.bap_time.dtype == tree.plateau.dtype == torch.float32
    assert torch.isfinite(tree.bap_time).all() and (tree.bap_time >= tree.bac_window).all()
    # Restored legacy counter spacing exceeds dt. Widen only physical clocks.
    tree.bap_time = torch.full((1, 2), 4096., dtype=dtype)
    tree.plateau = torch.full((1, 2, 7), 60., dtype=dtype)
    tree.advance_idle(.0078125)
    tree.step(torch.zeros(1, 3), torch.zeros(1, 2), dt=.0078125)
    assert tree.bap_time.dtype == tree.plateau.dtype == torch.float32
    assert (tree.bap_time == 4096.015625).all()
    assert (tree.plateau == 59.984375).all()
    tree.reset_state(1, dtype=torch.float64)
    tree.advance_idle(.125)
    assert tree.bap_time.dtype == tree.plateau.dtype == torch.float64


@pytest.mark.parametrize("dtype", HALF)
def test_restored_clock_widening_is_transactional(dtype):
    tree = DendriticTree(2, 3)
    tree.strict_event_integrity = True
    tree.bap_time = torch.full((1, 2), float("inf"), dtype=dtype)
    tree.plateau = torch.full((1, 2, 7), 60., dtype=dtype)
    old = (tree.bap_time, tree.plateau, tree.branch_v)
    with pytest.raises(ValueError, match="nonfinite dendritic idle state candidate"):
        tree.advance_idle(.0078125)
    assert all(a is b for a, b in zip(old, (tree.bap_time, tree.plateau, tree.branch_v), strict=True))
    with pytest.raises(ValueError, match="nonfinite dendritic BAC age"):
        tree.step(torch.zeros(1, 3), torch.zeros(1, 2), dt=.0078125)
    assert all(a is b for a, b in zip(old, (tree.bap_time, tree.plateau, tree.branch_v), strict=True))
