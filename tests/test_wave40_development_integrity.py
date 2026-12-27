"""Development-clock and ACL/DCC transition integrity (CPU + optional CUDA)."""
import math

import pytest
import torch

from ziwago.cortex.tiled_glia import TiledGlialControl
from ziwago.cortex.dcc import DevelopmentalReadinessController


def same(before, after):
    assert before.keys() == after.keys()
    for key in before:
        a, b = before[key], after[key]
        if isinstance(a, torch.Tensor):
            assert a.dtype == b.dtype and a.device == b.device
            torch.testing.assert_close(a, b, atol=0, rtol=0)
        else:
            assert a == b


def obs(n=4):
    return {"itpc": torch.ones(n), "pred_accuracy": torch.ones(n),
            "exc": torch.ones(n), "inh": torch.ones(n),
            "n_events": torch.full((n,), 20.0)}


@pytest.mark.parametrize("bad", [torch.ones(3), torch.ones(1), torch.ones(1, 4),
                                  torch.tensor([1., 1., float('nan'), 1.]),
                                  torch.tensor([1., 1., 2., 1.])])
def test_acl_bad_readiness_cannot_advance_state(bad):
    acl = TiledGlialControl(4, theta1=20., theta2=50.)
    acl.G.fill_(100.)
    before = acl.export_state_dict()
    with pytest.raises(ValueError, match="readiness"):
        acl.step(torch.ones(4, 16), dt=10., readiness=bad)
    same(before, acl.export_state_dict())
    with pytest.raises(ValueError, match="readiness"):
        acl.update_states(bad, True)
    same(before, acl.export_state_dict())


@pytest.mark.parametrize("value", [float('nan'), float('inf'), -1.0])
def test_acl_bad_nmda_drive_cannot_advance_state(value):
    acl = TiledGlialControl(4)
    before = acl.export_state_dict()
    drive = torch.ones(4, 16)
    drive[1, 1] = value
    with pytest.raises(ValueError, match="spikes"):
        acl.step(drive, dt=1.)
    same(before, acl.export_state_dict())


def test_acl_accepts_nmda_magnitude_above_one_and_off_is_neutral():
    acl = TiledGlialControl(4)
    gate = acl.step(torch.full((4, 16), 1.3), dt=1.)
    assert bool(torch.isfinite(gate).all())
    assert float(acl.C.sum()) > 0
    off = TiledGlialControl(4, mode="off")
    before = off.export_state_dict()
    assert bool((off.step(torch.full((4, 16), 1.3), dt=1.) == 1).all())
    same(before, off.export_state_dict())


def test_acl_overflow_candidate_is_atomic():
    acl = TiledGlialControl(4, rho=1.)
    acl.G.fill_(torch.finfo(torch.float32).max)
    acl.C.fill_(1.)
    before = acl.export_state_dict()
    with pytest.raises(ValueError, match="transition"):
        acl.step(torch.ones(4, 16), dt=1e38)
    same(before, acl.export_state_dict())


def test_acl_reopen_requires_unique_integral_addresses():
    acl = TiledGlialControl(4, min_plastic_fraction=0.)
    acl.G.fill_(500.)
    acl.update_states(torch.ones(4), True)
    before = acl.export_state_dict()
    for bad in ([1.5], [True], [0, 100000000000000000000]):
        with pytest.raises((TypeError, ValueError)):
            acl.reopen(bad)
        same(before, acl.export_state_dict())
    assert acl.reopen([1, 1, 1]) == 1
    assert acl.state.tolist() == [2, 0, 2, 2]


@pytest.mark.parametrize("key,bad", [("C", torch.tensor([float('nan'), 0., 0., 0.])),
                                     ("G", torch.tensor([-1., 0., 0., 0.])),
                                     ("age", torch.full((4,), float('inf'))),
                                     ("state", torch.tensor([0, 1, 2, 3])),
                                     ("state", torch.zeros(4))])
def test_acl_bad_serialized_state_rejected_atomically(key, bad):
    acl = TiledGlialControl(4)
    before = acl.export_state_dict()
    corrupt = dict(before, **{key: bad})
    with pytest.raises(ValueError, match=key):
        acl.load_state_dict(corrupt)
    same(before, acl.export_state_dict())


@pytest.mark.parametrize("key,bad", [("age", torch.tensor([float('nan'), 0., 0., 0.])),
                                     ("eta", torch.tensor([-1., 0., 0., 0.])),
                                     ("readiness", torch.full((4,), 1.1)),
                                     ("consecutive_ready", torch.full((4,), -1, dtype=torch.long)),
                                     ("closed", torch.zeros(4))])
def test_dcc_bad_serialized_state_rejected_atomically(key, bad):
    dcc = DevelopmentalReadinessController(4)
    before = dcc.export_state_dict()
    corrupt = dict(before, **{key: bad})
    with pytest.raises(ValueError, match=key):
        dcc.load_state_dict(corrupt)
    same(before, dcc.export_state_dict())


def test_development_clock_promotes_only_when_needed_and_round_trips():
    acl = TiledGlialControl(4)
    dcc = DevelopmentalReadinessController(4, window_w=1, min_plastic_fraction=0.)
    acl.step(torch.ones(4, 16), dt=1.)
    dcc.tick(obs(), 1., False)
    assert acl.age.dtype == dcc.age.dtype == torch.float32
    acl.age.fill_(2 ** 24)
    dcc.age.fill_(2 ** 24)
    acl.step(torch.ones(4, 16), dt=1.)
    dcc.tick(obs(), 1.)
    assert acl.age.dtype == dcc.age.dtype == torch.float64
    assert acl.age.tolist() == dcc.age.tolist() == [float(2 ** 24 + 1)] * 4
    assert dcc.closure_age.tolist() == dcc.age.tolist()
    assert dcc.closure_age.dtype == torch.float64
    assert dcc.maturity.dtype == dcc.eta.dtype == torch.float32
    for module, restored in ((acl, TiledGlialControl(4)),
                             (dcc, DevelopmentalReadinessController(4))):
        snapshot = module.export_state_dict()
        restored.load_state_dict(snapshot)
        same(snapshot, restored.export_state_dict())


def test_dcc_counter_overflow_cannot_wrap():
    dcc = DevelopmentalReadinessController(4)
    dcc.consecutive_ready.fill_(torch.iinfo(torch.long).max)
    dcc.tick(obs(), 1., False)
    assert bool((dcc.consecutive_ready == torch.iinfo(torch.long).max).all())


def test_nonrepresentable_fp64_dt_is_atomic():
    acl = TiledGlialControl(4)
    dcc = DevelopmentalReadinessController(4)
    acl.age = torch.full((4,), 2.0 ** 54, dtype=torch.float64)
    dcc.age = acl.age.clone()
    before_acl, before_dcc = acl.export_state_dict(), dcc.export_state_dict()
    with pytest.raises(ValueError, match="clock"):
        acl.step(torch.ones(4, 16), dt=1.)
    with pytest.raises(ValueError, match="clock"):
        dcc.tick(obs(), 1.)
    same(before_acl, acl.export_state_dict())
    same(before_dcc, dcc.export_state_dict())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
@pytest.mark.parametrize("mode", ["off", "phantom", "on"])
def test_acl_gate_and_state_follow_actual_device(mode):
    acl = TiledGlialControl(4, mode=mode)
    dcc = DevelopmentalReadinessController(4)
    data = {k: v.cuda() for k,v in obs().items()}
    ready = dcc.tick(data, 1.)
    gate = acl.step(torch.ones(4, 16, device='cuda'), 1., readiness=ready)
    assert gate.device.type == 'cuda'
    expected = 'cpu' if mode == 'off' else 'cuda'
    assert all(getattr(acl, k).device.type == expected for k in ('C', 'G', 'age', 'state'))
    if mode != 'off':
        acl.reopen([0])
        restored = TiledGlialControl(4)
        restored.load_state_dict(acl.export_state_dict())
        same(acl.export_state_dict(), restored.export_state_dict())
        gate = restored.step(torch.ones(4, 16), 1., readiness=ready.cpu())
        assert gate.device.type == 'cpu'


def test_packed_gpu_observation_admission_has_exact_cpu_emulated_verdict():
    good = obs()
    DevelopmentalReadinessController._validate_observations(good, packed=False)
    DevelopmentalReadinessController._validate_observations(good, packed=True)
    for key in good:
        for value in (float('nan'), float('inf'), -1.):
            bad = obs()
            bad[key][0] = value
            messages = []
            for packed in (False, True):
                with pytest.raises(ValueError) as err:
                    DevelopmentalReadinessController._validate_observations(bad, packed=packed)
                messages.append(str(err.value))
            assert messages[0] == messages[1]


def test_dcc_nonfinite_candidate_is_rejected_before_publication():
    # Finite Python configuration can overflow the FP32 materialized gate.
    dcc = DevelopmentalReadinessController(4, g_inh_max=1e308)
    before = dcc.export_state_dict()
    with pytest.raises(ValueError, match="transition"):
        dcc.tick(obs(), 1000.)
    same(before, dcc.export_state_dict())


def test_dcc_huge_index_is_rejected_without_tensor_conversion_overflow():
    dcc = DevelopmentalReadinessController(4)
    before = dcc.export_state_dict()
    with pytest.raises(ValueError, match="zone index"):
        dcc.reopen([int(1e40)])
    same(before, dcc.export_state_dict())
