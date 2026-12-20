"""Focused regressions for v20 energy attribution and time ownership (I07)."""
from __future__ import annotations

import math
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from test_v19_spiking_language import tiny_core
from ziwago.organism.integrated import IntegrationConfig
from ziwago.organism.physiology import OrganismPhysiology


def _core(*, interoception_enabled: bool = False):
    core = tiny_core()
    core.enable_integrated_organism(
        config=IntegrationConfig(interoception_enabled=interoception_enabled))
    return core


def test_calcium_burn_is_attributed_to_its_zone_and_global_signal_is_preserved():
    physiology = OrganismPhysiology(2)
    before = physiology.zone_atp.clone()
    physiology.advance(torch.tensor([0.05, 0.05]), ca_mean=4.0,
                       ca_by_zone=torch.tensor([4.0, 0.0]), dt_ms=1000.0)

    effective = physiology.last_inputs["effective_load"]
    assert effective[0] == pytest.approx(0.05 + 0.25 * 4.0 / 4.5)
    assert effective[1] == pytest.approx(0.05)
    assert physiology.zone_atp[0] < physiology.zone_atp[1]
    assert physiology.last_inputs["calcium_load_signal"] == pytest.approx(4.0 / 4.5)
    assert physiology.last_inputs["calcium_source"] == "per_zone_measurement"
    assert torch.equal(before, torch.ones_like(before))


def test_invalid_local_calcium_is_rejected_before_physiology_mutates():
    physiology = OrganismPhysiology(2)
    before = physiology.telemetry()
    with pytest.raises(ValueError, match="ca_by_zone"):
        physiology.advance(torch.ones(2), ca_mean=1.0, ca_by_zone=torch.tensor([1.0]))
    assert physiology.telemetry() == before


def test_integrated_tick_distinguishes_applied_and_newly_observed_load():
    core = _core()
    life = core.life
    life.tick(core, torch.ones(64) * 0.2, route_lock_ids=[0, 1])
    first = dict(life.last_tick)
    assert first["load_applied_source_tick"] == 0
    assert first["load_applied_at_tick"] == 1
    assert first["load_observed_at_tick"] == 1
    assert first["effective_load_applied"] == core.chemistry.last_inputs["effective_load"]
    assert first["load_observed"] == life.previous_load.tolist()
    assert life.previous_load_tick == 1

    life.tick(core, torch.ones(64) * 0.2, route_lock_ids=[0, 1])
    second = life.last_tick
    assert second["load_applied_source_tick"] == 1
    assert second["load_applied"] == first["load_observed"]


def test_low_atp_zone_is_closed_to_local_cortical_learning_when_mean_is_high():
    core = _core()
    core.chemistry.zone_atp[:] = torch.tensor([0.10, 1.0], dtype=torch.float64)
    core.life.training_active = True
    captured = {}
    for cid, col in enumerate(core.moe_cortex.columns):
        original_step = col.step

        def capture(*args, _cid=cid, _col=col, _step=original_step, **kwargs):
            captured[_cid] = (bool(_col._mod_ctx["learning_enabled"]), float(kwargs["f_mod"]))
            return _step(*args, **kwargs)

        col.step = capture

    core.life.tick(core, torch.ones(64) * 0.2, route_lock_ids=[0, 1])

    assert float(core.chemistry.zone_atp.mean()) > core.chemistry.cfg.theta_energy
    assert captured[0][0] is False
    assert captured[0][1] == 0.0
    assert captured[1][0] is True
    assert captured[1][1] > 0.0
    assert core.life.last_tick["zone_learning_enabled"] == [False, True]


def test_idle_ca_clearance_matches_read_only_projection_and_column_context():
    core = _core()
    col = core.moe_cortex.columns[0]
    neuron = col.pyr
    neuron.ca.fill_(2.0)
    neuron.v_s.fill_(-20.0)
    before_ca, before_vs = neuron.ca.clone(), neuron.v_s.clone()
    projected = neuron.project_idle_state(5.0, calcium_clearance_scale=4.0)
    assert torch.equal(neuron.ca, before_ca)
    assert torch.equal(neuron.v_s, before_vs)
    torch.testing.assert_close(projected["ca"], before_ca * math.exp(-20.0 / neuron.cfg.tau_ca))

    col._mod_ctx = {}
    col._mod_ctx["scco_ca_scale"] = 4.0
    col.advance_idle(5.0)
    torch.testing.assert_close(neuron.ca, projected["ca"])


def test_interoception_projects_dormant_state_without_mutating_owner():
    core = _core(interoception_enabled=True)
    life = core.life
    core.moe_cortex.global_clock_tick = 5
    core.moe_cortex.column_last_active_tick = [5, 2]
    active, dormant = core.moe_cortex.columns
    dormant._mod_ctx = {}
    dormant.pyr.v_s.fill_(-20.0)
    dormant.pyr.ca.fill_(2.0)
    dormant._mod_ctx["scco_ca_scale"] = 4.0
    original_vs, original_ca = dormant.pyr.v_s.clone(), dormant.pyr.ca.clone()
    captured = {}

    def observe(states, **_kwargs):
        captured.update(states)
        return SimpleNamespace(allostatic_drive=0.0, intero_error=0.0,
                               summary={}, state_vec=torch.zeros(1))

    life.intero.read = observe
    ages = life._update_interoception(
        core, SimpleNamespace(active_expert_ids=[0]), plastic=False)
    projected = dormant.pyr.project_idle_state(3.0, calcium_clearance_scale=4.0)
    expected_calcium = float(projected["ca"].mean())
    half = core.chemistry.physiology_cfg.calcium_half_saturation

    assert float(captured["z1"][0]) == pytest.approx(float(projected["v_s"].mean()) / 100.0 + 0.5)
    assert float(captured["z1"][2]) == pytest.approx(expected_calcium / (expected_calcium + half))
    assert torch.equal(dormant.pyr.v_s, original_vs)
    assert torch.equal(dormant.pyr.ca, original_ca)
    assert ages == {"z0": 0.0, "z1": 3.0}


def test_soc_does_not_write_met_gain_when_interoception_owns_it():
    core = _core(interoception_enabled=True)
    for col in core.moe_cortex.columns:
        col.pyr.met_gain = 1.25
    report = core.life.homeostatic.regulate(
        core.moe_cortex, sigma=1.5, dt_ms=1.0,
        allow_weight_updates=False, allow_met_gain_updates=False)
    assert report["allow_met_gain_updates"] is False
    assert all(float(col.pyr.met_gain) == pytest.approx(1.25)
               for col in core.moe_cortex.columns)


def test_legacy_metabolic_observation_migration_is_explicit():
    core = _core()
    life = core.life
    life.previous_ca = 0.4
    del life.previous_ca_by_zone
    del life.previous_load_tick

    report = core.apply_restore_migrations()

    assert torch.equal(life.previous_ca_by_zone, torch.full((2,), 0.4, dtype=torch.float64))
    assert life.previous_load_tick == core.chemistry.tick
    migration = report["integrated_metabolic_observation"]
    assert migration["previous_ca_by_zone"]["source"] == "legacy_global_previous_ca"
    assert migration["previous_load_tick"]["reason"]

