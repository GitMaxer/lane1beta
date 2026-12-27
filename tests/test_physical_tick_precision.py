"""Local physical operators. These tests do not require a checkpoint."""
import copy
from dataclasses import replace
import math
from types import SimpleNamespace

import pytest
import torch

from ziwago.chemistry.volume import VolumeTransmission
from ziwago.core.dendrite import DendriticTree
from ziwago.cortex.moe_cortex import export_runtime_tree, load_runtime_tree
from ziwago.organism.integrated import IntegratedOrganism, IntegrationConfig

HALF = (torch.float16, torch.bfloat16)
FIELDS = ("no", "h2s", "ecb_field", "last_eject", "attract_dur")


@pytest.mark.parametrize("dtype", HALF)
def test_amp_preserves_both_sides_of_the_plateau_threshold(dtype):
    tree = DendriticTree(2, 1, n_branch=1)
    tree.w_syn.fill_(1.)
    control = copy.deepcopy(tree)
    # With a resting membrane, the actual analytical boundary is inside
    # this interval. Both false negatives and false positives matter.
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
def test_amp_preserves_seven_branch_heterogeneous_history(dtype, apical):
    tree = DendriticTree(17, 11, seed=13)
    tree.center_basal_drive = True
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
        assert torch.equal(got, ref.step(x, s, a, dt=dt))
        assert torch.equal(before, original)
        for key in ("branch_v", "plateau", "bap_time", "_last_branch_act", "_last_on"):
            assert torch.equal(getattr(tree, key), getattr(ref, key)), key
        assert tree.plateau.shape == (3, 17, 7)


@pytest.mark.parametrize("dtype", HALF)
def test_reduced_precision_reset_and_restored_fractional_clocks(dtype):
    t = DendriticTree(2, 3)
    t.reset_state(1, dtype=dtype)
    assert t.bap_time.dtype == t.plateau.dtype == torch.float32
    assert torch.isfinite(t.bap_time).all() and (t.bap_time >= t.bac_window).all()
    # Simulate previously saved half counters whose spacing exceeds dt.
    t.bap_time = torch.full((1, 2), 4096., dtype=dtype)
    t.plateau = torch.full((1, 2, 7), 60., dtype=dtype)
    t.advance_idle(.0078125)
    t.step(torch.zeros(1, 3), torch.zeros(1, 2), dt=.0078125)
    assert t.bap_time.dtype == t.plateau.dtype == torch.float32
    assert (t.bap_time == 4096.015625).all()
    assert (t.plateau == 59.984375).all()
    t.reset_state(1, dtype=torch.float64)
    t.advance_idle(.125)
    assert t.bap_time.dtype == t.plateau.dtype == torch.float64


@pytest.mark.parametrize("dtype", HALF)
def test_fp32_diffusion_survives_ambient_autocast(dtype):
    v = VolumeTransmission(256)
    control = copy.deepcopy(v)
    ca = torch.linspace(.05, 2., 256)
    spikes = (ca > 1.).float()
    for _ in range(3):
        control.step(ca, spikes)
        with torch.autocast("cpu", dtype=dtype):
            v.step(ca, spikes)
        for key in FIELDS:
            assert torch.equal(getattr(v, key), getattr(control, key)), key


@pytest.mark.parametrize("dtype", HALF)
def test_fp32_floor_preserves_passive_decay_and_the_legacy_dtype(dtype):
    v = VolumeTransmission(2, radius=0)
    for key in ("no", "h2s", "ecb_field"):
        getattr(v, key).fill_(1.)
    old = copy.deepcopy(v)
    z = torch.zeros(2, dtype=dtype)
    old.step(z, z)
    assert old.h2s.dtype == dtype
    for _ in range(512):
        v.step(z, z, fp32_accumulation=True)
    for key, tau in (("no", 1000), ("h2s", 60000), ("ecb_field", 10000)):
        field = getattr(v, key)
        assert field.dtype == torch.float32 and (field < 1.).all()
        assert field[0].item() == pytest.approx(math.exp(-512 / tau), abs=3e-5)


@pytest.mark.parametrize("dtype", HALF)
@pytest.mark.parametrize("packed", [False, True])
def test_promoted_sources_match_explicit_fp32_through_ejection(dtype, packed, monkeypatch):
    v = VolumeTransmission(7, radius=2)
    v.attract_dur.fill_(199.)
    control = copy.deepcopy(v)
    monkeypatch.setattr(v, "_use_packed_checks", lambda device: packed)
    ca = torch.linspace(0., 1., 14, dtype=dtype).reshape(2, 7)
    sp = (ca > .2).to(dtype)
    for dt in (.25, 1., 2.):
        v.step(ca, sp, dt, fp32_accumulation=True)
        control.step(ca.float(), sp.float(), dt)
        for key in FIELDS:
            assert torch.equal(getattr(v, key), getattr(control, key)), key
    assert v.last_eject.max() > 0 and v.last_eject.min() == 0


def test_fp32_floor_no_downcast_or_invalid_input_bypass():
    v = VolumeTransmission(2)
    a = torch.ones(2, dtype=torch.float64)
    v.step(a, a, fp32_accumulation=True)
    assert all(getattr(v, key).dtype == torch.float64 for key in FIELDS)
    before = tuple(getattr(v, key) for key in FIELDS)
    with pytest.raises(ValueError, match="bool"):
        v.step(a, a, fp32_accumulation=1)
    with pytest.raises(ValueError, match="share"):
        v.step(a.half(), a.bfloat16(), fp32_accumulation=True)
    with pytest.raises(ValueError, match="finite"):
        v.step(a.half() * float("inf"), a.half(), fp32_accumulation=True)
    assert all(getattr(v, key) is old for key, old in zip(FIELDS, before))


def test_integrated_floor_is_explicit_snapshot_bound_and_respects_active_sources():
    with pytest.raises(ValueError, match="volume_fp32"):
        IntegrationConfig(volume_fp32_accumulation_enabled=1)
    cfg = IntegrationConfig()
    option = "volume_fp32_accumulation_enabled"
    on = replace(cfg, volume_fp32_accumulation_enabled=True)
    assert option not in vars(cfg) and getattr(on, option) is True
    old = export_runtime_tree(cfg)
    assert option not in old["attributes"]
    assert getattr(load_runtime_tree(copy.deepcopy(on), old), option) is False
    assert getattr(load_runtime_tree(copy.deepcopy(cfg), export_runtime_tree(on)), option) is True
    org = IntegratedOrganism(2, 64, 32, cfg=on)
    active = torch.ones(1, 32, dtype=torch.bfloat16)
    cols = [SimpleNamespace(pyr=SimpleNamespace(ca=active), _last_s=active) for _ in range(2)]
    core = SimpleNamespace(moe_cortex=SimpleNamespace(columns=cols))
    org.volume.h2s.fill_(1.)
    org._distribute_volume_fields(core, SimpleNamespace(active_expert_ids=[1]))
    assert org.volume.h2s.dtype == torch.float32
    assert (org.volume.h2s[:32] < 1.).all() and (org.volume.h2s[32:] > 1.).all()
    assert torch.equal(cols[1]._no_ltp_field, org.volume.ltp_field()[32:])


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA unavailable"))])
def test_one_load_read_per_device_preserves_zone_order_and_reductions(device, monkeypatch):
    cols = []
    for i, dt in enumerate((torch.float32, torch.float32, torch.float64)):
        x = torch.linspace(-.75, .1 + i, 32, device=device, dtype=dt)
        pyr = SimpleNamespace(last_i_ff=x, last_i_fb=x.roll(1), last_i_inh=x + 1,
                              noise=x / 11, ca=x.abs())
        cols.append(SimpleNamespace(pyr=pyr, _last_s=(x > 0).float()))
    ids = [2, 0, 1]
    expected = {}
    for i in ids:
        c = cols[i]
        p = c.pyr
        expected[i] = torch.stack((c._last_s.sum().float(), p.last_i_ff.abs().mean(),
            p.last_i_fb.abs().mean(), p.last_i_inh.abs().mean(), p.noise.abs().mean(),
            c._last_s.float().mean(), p.ca.mean())).cpu().tolist()
    calls = []
    cpu = torch.Tensor.cpu
    def counted(self, *args, **kwargs):
        calls.append(tuple(self.shape))
        return cpu(self, *args, **kwargs)
    monkeypatch.setattr(torch.Tensor, "cpu", counted)
    actual = IntegratedOrganism._packed_load_observations(cols, ids)
    assert actual == expected and list(actual) == ids
    assert calls == [(3, 7)]


def test_preserved_h2s_decay_reaches_apical_current_with_fixed_weights():
    from test_volume_h2s_nmda import _matched_core, _tick, _weights

    # Isolate one t-1 H2S intervention. Both recipients have the same FP32
    # state layout and same weights, only the prepared concentration differs.
    def prepare(dtype, promote):
        v = VolumeTransmission(1, radius=0)
        v.h2s.fill_(1.)
        z = torch.zeros(1, dtype=dtype)
        for _ in range(512):
            v.step(z, z, fp32_accumulation=promote)
        c = _matched_core(True, v.h2s.item())
        _tick(c)  # checks the cortical weights before/after the tick
        return c

    low = prepare(torch.bfloat16, False)
    fixed = prepare(torch.bfloat16, True)
    ref = prepare(torch.float32, False)
    for old, new, expected in zip(_weights(low), _weights(fixed), _weights(ref), strict=True):
        assert torch.equal(old, new) and torch.equal(new, expected)
    for i in range(2):
        a, b, control = [c.moe_cortex.columns[i] for c in (low, fixed, ref)]
        assert b._mod_ctx["nmda_gain"] == control._mod_ctx["nmda_gain"]
        assert torch.equal(b.pyr.last_i_fb, control.pyr.last_i_fb)
        if i == 0:
            assert b._mod_ctx["nmda_gain"] < a._mod_ctx["nmda_gain"]
            assert not torch.equal(b.pyr.last_i_fb, a.pyr.last_i_fb)
        else:
            assert b._mod_ctx["nmda_gain"] == a._mod_ctx["nmda_gain"]
            assert torch.equal(b.pyr.last_i_fb, a.pyr.last_i_fb)
