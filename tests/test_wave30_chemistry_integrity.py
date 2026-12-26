"""Wave30 fail-closed chemistry and exact normalization/cadence regressions."""
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from ziwago.config import ChemistryCfg, HomeostasisCfg
from ziwago.chemistry.agents import ExtendedChemistry
from ziwago.chemistry.modulators import NeuroChemistry
from ziwago.chemistry.volume import VolumeTransmission
from ziwago.cortex.moe_cortex import export_runtime_tree
from ziwago.homeostasis.controller import HomeostaticController
from ziwago.organism.integrated import IntegratedOrganism, IntegrationConfig
from ziwago.organism.trainer_handoff import data_sha256


LEGACY_DRIVES = dict(activity=.1, rpe=.2, novelty=.3, attention=.4,
                     drive=.5, stress=.2, spikes=.3)
EXTENDED_DRIVES = dict(spikes=.1, stress=.2, arousal=.6, social=.4,
                       threat=.3, damage=.2)


@pytest.mark.parametrize("name", LEGACY_DRIVES)
@pytest.mark.parametrize("invalid", [float("nan"), float("inf"), -float("inf")])
def test_legacy_chemistry_nonfinite_drive_is_rejected_before_axis_mutation(name, invalid):
    chem = NeuroChemistry(ChemistryCfg())
    before = data_sha256(export_runtime_tree(chem))
    kwargs = dict(LEGACY_DRIVES, **{name: invalid})
    with pytest.raises(ValueError, match=name):
        chem.update(**kwargs)
    assert data_sha256(export_runtime_tree(chem)) == before


@pytest.mark.parametrize("name", EXTENDED_DRIVES)
@pytest.mark.parametrize("invalid", [float("nan"), float("inf"), -float("inf")])
def test_extended_chemistry_nonfinite_drive_is_rejected_before_axis_mutation(name, invalid):
    chem = ExtendedChemistry()
    before = data_sha256(export_runtime_tree(chem))
    kwargs = dict(EXTENDED_DRIVES, **{name: invalid})
    with pytest.raises(ValueError, match=name):
        chem.update(**kwargs)
    assert data_sha256(export_runtime_tree(chem)) == before


@pytest.mark.parametrize("invalid", [float("nan"), float("inf"), -float("inf")])
def test_legacy_ecb_nonfinite_input_is_not_saturated_or_silenced(invalid):
    chem = NeuroChemistry(ChemistryCfg())
    chem.s.ecb = .7
    before = data_sha256(export_runtime_tree(chem))
    with pytest.raises(ValueError, match="ca_mean"):
        chem.ecb_update(invalid)
    assert data_sha256(export_runtime_tree(chem)) == before


def test_rectified_ecb_source_at_extreme_negative_finite_calcium():
    control = NeuroChemistry(ChemistryCfg())
    chem = NeuroChemistry(ChemistryCfg())
    control.s.ecb = chem.s.ecb = .7
    assert chem.ecb_update(-1e100) == control.ecb_update(0.)


def test_hormone_phase_integrators_consume_bounded_agent_state():
    chem = ExtendedChemistry()
    chem.update(**dict(EXTENDED_DRIVES, social=1000., threat=1000.), dt_ms=1e8)
    assert chem.l.e2 == chem.l.testosterone == 2.
    for phase in (chem.m_e2, chem.g_e2, chem.m_test, chem.g_test):
        assert 0. <= phase <= 2.
    assert 0. <= chem.vth_shift() <= 4.


def test_volume_overflow_detected_before_any_output_or_batch_shape_commit():
    volume = VolumeTransmission(n=4, radius=0)
    volume.no.fill_(.25)
    before = data_sha256(export_runtime_tree(volume))
    ca = torch.full((2, 4), torch.finfo(torch.float32).max)
    sp = torch.ones_like(ca)
    with pytest.raises(ValueError, match="nonfinite field"):
        volume.step(ca, sp, dt_ms=1000.)
    assert data_sha256(export_runtime_tree(volume)) == before
    assert volume.no.shape == (4,)


@pytest.mark.parametrize("invalid", [.5, -1, True, float('nan'), float('inf')])
def test_homeostasis_invalid_cadence_rejected_at_config_and_runtime_boundary(invalid):
    with pytest.raises(ValueError, match="wnorm_every"):
        HomeostasisCfg(wnorm_every=invalid)
    cfg = HomeostasisCfg()
    controller = HomeostaticController(cfg)
    cfg.wnorm_every = invalid
    before = data_sha256(export_runtime_tree(controller))
    with pytest.raises(ValueError, match="wnorm_every"):
        controller.regulate([], sigma=1.5)
    assert data_sha256(export_runtime_tree(controller)) == before


def test_homeostasis_tolerance_boundary_does_not_consume_twice():
    controller = HomeostaticController(HomeostasisCfg(wnorm_every=2))
    first = controller.regulate([], sigma=1.5, dt_ms=64.0 - 5e-10)
    assert first['synaptic_scaling']['due']
    assert controller._wnorm_elapsed_ms == 0.
    second = controller.regulate([], sigma=1.5, dt_ms=1e-3)
    assert not second['synaptic_scaling']['due']
    assert controller._wnorm_elapsed_ms == pytest.approx(1e-3)


def test_homeostasis_read_only_does_not_consume_tolerant_boundary():
    controller = HomeostaticController(HomeostasisCfg(wnorm_every=2))
    first = controller.regulate([], sigma=1.5, dt_ms=64.0 - 5e-10,
                                allow_weight_updates=False)
    assert first['synaptic_scaling']['due']
    assert controller._wnorm_elapsed_ms == 0.
    second = controller.regulate([], sigma=1.5, dt_ms=1e-3)
    assert not second['synaptic_scaling']['due']


def test_volume_distribution_normalizes_global_field_only_once_exact_zone_slices():
    life = IntegratedOrganism.__new__(IntegratedOrganism)
    life.cfg = IntegrationConfig(volume_chemistry_enabled=True)
    life.n_zones, life.n_neurons = 4, 8
    life.volume = VolumeTransmission(32, radius=2)
    # Distinct per-zone signal strengths exercise global rather than local normalization.
    columns = [SimpleNamespace(pyr=SimpleNamespace(ca=torch.full((1, 8), .7 + .2 * i)),
                               _last_s=torch.full((1, 8), float(i % 2)))
               for i in range(4)]
    core = SimpleNamespace(moe_cortex=SimpleNamespace(columns=columns))
    with patch.object(life.volume, 'ltp_field', wraps=life.volume.ltp_field) as normalize:
        life._distribute_volume_fields(core, SimpleNamespace(active_expert_ids=[0, 1, 2, 3]))
    assert normalize.call_count == 1
    for cid, col in enumerate(columns):
        old = life.volume.zone_fields(cid * 8, 8)
        torch.testing.assert_close(col._no_ltp_field, old['no_ltp'], rtol=0, atol=0)
        torch.testing.assert_close(col._vol_eject, old['eject'], rtol=0, atol=0)
        assert col._no_ltp_field.untyped_storage().nbytes() == 8 * 4
    before = columns[1]._no_ltp_field.clone()
    columns[0]._no_ltp_field.fill_(123.)
    torch.testing.assert_close(columns[1]._no_ltp_field, before, rtol=0, atol=0)
