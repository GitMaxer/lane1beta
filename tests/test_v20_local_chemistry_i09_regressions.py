from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from ziwago.config import USSynapseCfg
from ziwago.chemistry.volume import VolumeTransmission
from ziwago.config import USNeuronCfg, ZoneCfg
from ziwago.cortex.column import CorticalColumn
from ziwago.core.synapse import GenesisSynapse
from ziwago.organism.integrated import IntegratedOrganism, IntegrationConfig


def _teach_with_field(n_pre: int, n_post: int, *, field=None, axis=None,
                      pre_active: bool = True) -> GenesisSynapse:
    syn = GenesisSynapse(
        n_pre, n_post, USSynapseCfg(eta=0.01, density=1.0),
        seed=17, init_scale=0.2)
    syn.externally_clocked = True
    pre = torch.ones((1, n_pre)) if pre_active else torch.zeros((1, n_pre))
    syn.learn(
        error=torch.ones((1, n_post)),
        s_pre=pre,
        s_post=torch.zeros((1, n_post)),
        f_mod=1.0,
        ltp_field=field,
        ltp_field_axis=axis,
        dt=1.0,
        ach=0.0,
        da_phasic=0.0,
    )
    return syn


@pytest.mark.parametrize("n_pre", [3, 4])
def test_post_no_field_updates_same_post_row_for_rectangular_and_square_matrices(n_pre):
    n_post = 4
    focus = torch.tensor([0.0, 0.0, 1.0, 0.0])
    baseline = _teach_with_field(n_pre, n_post)
    treated = _teach_with_field(n_pre, n_post, field=focus, axis="post")
    delta = ((treated.w_fast + treated.w_slow)
             - (baseline.w_fast + baseline.w_slow))

    assert torch.all(delta[2] > 0.0)
    assert torch.count_nonzero(delta[[0, 1, 3]]) == 0


def test_square_matrix_axis_is_explicit_and_selects_rows_or_columns():
    focus = torch.tensor([0.0, 0.0, 1.0, 0.0])
    baseline = _teach_with_field(4, 4)
    post_field = _teach_with_field(4, 4, field=focus, axis="post")
    pre_field = _teach_with_field(4, 4, field=focus, axis="pre")
    post_delta = ((post_field.w_fast + post_field.w_slow)
                  - (baseline.w_fast + baseline.w_slow))
    pre_delta = ((pre_field.w_fast + pre_field.w_slow)
                 - (baseline.w_fast + baseline.w_slow))

    assert torch.all(post_delta[2] > 0.0)
    assert torch.count_nonzero(post_delta[[0, 1, 3]]) == 0
    assert torch.all(pre_delta[:, 2] > 0.0)
    assert torch.count_nonzero(pre_delta[:, [0, 1, 3]]) == 0


def test_no_axis_or_wrong_axis_width_is_rejected_before_learning():
    syn = GenesisSynapse(4, 4, USSynapseCfg(density=1.0), seed=17)
    before = (syn.w_fast.clone(), syn.w_slow.clone(), syn.eligibility.clone())
    with pytest.raises(ValueError, match="must explicitly be 'pre' or 'post'"):
        syn.learn(torch.ones(1, 4), torch.ones(1, 4), torch.zeros(1, 4), 1.0,
                  ltp_field=torch.ones(4), dt=1.0)
    assert torch.equal(syn.w_fast, before[0])
    assert torch.equal(syn.w_slow, before[1])
    assert torch.equal(syn.eligibility, before[2])

    with pytest.raises(ValueError, match="pre-indexed ltp_field must have width 3"):
        GenesisSynapse(3, 4, USSynapseCfg(density=1.0), seed=17).learn(
            torch.ones(1, 4), torch.ones(1, 3), torch.zeros(1, 4), 1.0,
            ltp_field=torch.ones(4), ltp_field_axis="pre", dt=1.0)


def test_post_no_field_does_not_write_when_no_presynaptic_trace_exists():
    focus = torch.tensor([0.0, 0.0, 1.0, 0.0])
    baseline = _teach_with_field(4, 4, pre_active=False)
    treated = _teach_with_field(4, 4, field=focus, axis="post", pre_active=False)
    torch.testing.assert_close(treated.w_fast, baseline.w_fast)
    torch.testing.assert_close(treated.w_slow, baseline.w_slow)


def test_column_declares_volume_no_as_postsynaptic_for_each_synapse():
    column = CorticalColumn(
        ZoneCfg("I09-test", g=0.5, n_neurons=16, n_pv=4, n_sst=3, n_vip=2),
        n_in=5,
        n_fb=16,
        ncfg=USNeuronCfg(stochastic=False),
        scfg=USSynapseCfg(density=1.0),
        seed=23,
    )
    column.reset_state(batch=1)
    column._no_ltp_field = torch.ones(16)
    axes = []
    for synapse in (column.w_ff, column.w_fb, column.w_rec):
        original = synapse.learn

        def capture_axis(*args, _original=original, **kwargs):
            axes.append(kwargs.get("ltp_field_axis"))
            return _original(*args, **kwargs)

        synapse.learn = capture_axis

    column.step(torch.zeros(1, 5), torch.zeros(1, 16),
                f_mod=0.0, vip_mod=0.0, learn=True)

    assert axes == ["post", "post", "post"]


def test_disabling_volume_chemistry_clears_live_column_actuators_and_reports_state():
    life = IntegratedOrganism.__new__(IntegratedOrganism)
    life.cfg = IntegrationConfig(volume_chemistry_enabled=False)
    life.volume = object()
    life.xchem = object()
    column = SimpleNamespace(
        _no_ltp_field=torch.ones(4), _vol_eject=torch.ones(4))
    core = SimpleNamespace(moe_cortex=SimpleNamespace(columns=[column]))

    life._distribute_volume_fields(core, SimpleNamespace(active_expert_ids=[0]))

    assert column._no_ltp_field is None
    assert column._vol_eject is None
    assert life._volume_telemetry() == {
        "enabled": False,
        "reason": "disabled_by_config",
        "volume_state_retained": True,
    }


def test_disabling_volume_chemistry_suppresses_extended_chemistry_actuators():
    class MustNotUpdate:
        def update(self, **kwargs):
            raise AssertionError("disabled chemistry must not advance")

    life = IntegratedOrganism.__new__(IntegratedOrganism)
    life.cfg = IntegrationConfig(volume_chemistry_enabled=False)
    life.xchem = MustNotUpdate()

    assert life._update_extended_chemistry({}, torch.ones(2), ne_baseline=0.3) == {}


@pytest.mark.parametrize("kwargs", [
    {"n": 0},
    {"n": 4, "no_tau": 0.0},
    {"n": 4, "no_d": 0.0},
    {"n": 4, "h2s_tau": 0.0},
    {"n": 4, "radius": -1},
])
def test_volume_constructor_rejects_invalid_geometry_and_time_constants(kwargs):
    with pytest.raises(ValueError):
        VolumeTransmission(**kwargs)


@pytest.mark.parametrize("ca,spikes", [
    (torch.tensor([[-0.1, 0.0]]), torch.zeros((1, 2))),
    (torch.zeros((1, 2)), torch.tensor([[0.0, 1.1]])),
    (torch.zeros((1, 2), dtype=torch.int64), torch.zeros((1, 2), dtype=torch.int64)),
    (torch.zeros((1, 2), dtype=torch.float32), torch.zeros((1, 2), dtype=torch.float64)),
])
def test_invalid_volume_inputs_are_rejected_without_state_mutation(ca, spikes):
    volume = VolumeTransmission(n=2)
    before = {name: getattr(volume, name).clone() for name in (
        "no", "h2s", "ecb_field", "attract_dur", "last_eject")}

    with pytest.raises(ValueError):
        volume.step(ca, spikes)

    for name, old in before.items():
        torch.testing.assert_close(getattr(volume, name), old, rtol=0.0, atol=0.0)


def test_invalid_restored_volume_state_is_rejected_before_batch_commit():
    volume = VolumeTransmission(n=3)
    volume.no.fill_(0.25)
    volume.h2s = torch.tensor([-0.1, 0.0, 0.0])
    before = {name: getattr(volume, name).clone() for name in (
        "no", "h2s", "ecb_field", "attract_dur", "last_eject")}

    with pytest.raises(ValueError, match="h2s state: values must be nonnegative"):
        volume._match_batch_state(2, device=torch.device("cpu"), dtype=torch.float32)

    for name, old in before.items():
        torch.testing.assert_close(getattr(volume, name), old, rtol=0.0, atol=0.0)


@pytest.mark.parametrize("offset,length", [(-1, 1), (0, 5), (5, 0)])
def test_zone_fields_reject_out_of_range_slices(offset, length):
    with pytest.raises(ValueError, match="select a range inside the field"):
        VolumeTransmission(n=4).zone_fields(offset, length)
