from __future__ import annotations

import pytest
import torch

from ziwago.organism.integrated import IntegrationConfig
from test_v20_cortical_clock import _context, _moe
from test_v19_spiking_language import tiny_core


def test_reconfigure_rejects_diverged_clocks_without_rewinding_or_replacing_state():
    core = tiny_core()
    core.enable_integrated_organism(config=IntegrationConfig())
    original_life = core.life
    original_phase_elapsed = core.chemistry.phase_elapsed_ms

    core.chemistry.advance(
        torch.zeros(core.moe_cortex.n_columns), dt_ms=100.0)
    advanced_time = core.chemistry.time_ms
    advanced_tick = core.chemistry.tick
    assert advanced_time == pytest.approx(100.0)
    assert advanced_tick == 1
    assert core.moe_cortex.global_clock_tick == 0

    with pytest.raises(RuntimeError, match="reconcile the shared event clock"):
        core.enable_integrated_organism(config=IntegrationConfig(ticks_per_token=2))

    assert core.life is original_life
    assert core.chemistry.time_ms == pytest.approx(advanced_time)
    assert core.chemistry.tick == advanced_tick
    assert core.chemistry.phase_elapsed_ms >= original_phase_elapsed
    assert core.moe_cortex.global_clock_tick == 0


def test_reconfigure_preserves_physical_time_when_shared_event_ticks_are_aligned():
    core = tiny_core()
    core.enable_integrated_organism(config=IntegrationConfig())
    core.chemistry.time_ms = 200.0
    core.chemistry.tick = 10
    core.moe_cortex.global_clock_tick = 10

    core.enable_integrated_organism(config=IntegrationConfig(ticks_per_token=2))

    assert core.chemistry.tick == 10
    assert core.moe_cortex.global_clock_tick == 10
    assert core.chemistry.time_ms == pytest.approx(200.0)


def test_invalid_route_lock_is_rejected_before_physiology_or_runtime_mutation():
    core = tiny_core()
    core.enable_integrated_organism(config=IntegrationConfig())
    life = core.life
    before = {
        "chemistry_tick": core.chemistry.tick,
        "time_ms": core.chemistry.time_ms,
        "cortex_tick": core.moe_cortex.global_clock_tick,
        "action_context": life.action_context.clone(),
        "last_relay_norm": life.last_relay_norm,
        "mesh_tick": core.moe_cortex.synaptic_mesh.last_tick_id,
    }

    with pytest.raises(ValueError, match="unique valid columns"):
        life.tick(core, torch.ones(core.moe_cortex.n_in), route_lock_ids=[0, 0])

    assert core.chemistry.tick == before["chemistry_tick"]
    assert core.chemistry.time_ms == pytest.approx(before["time_ms"])
    assert core.moe_cortex.global_clock_tick == before["cortex_tick"]
    torch.testing.assert_close(life.action_context, before["action_context"])
    assert life.last_relay_norm == before["last_relay_norm"]
    assert core.moe_cortex.synaptic_mesh.last_tick_id == before["mesh_tick"]


def test_invalid_route_lock_is_rejected_before_moe_clock_and_gap_aging():
    cortex = _moe()
    before_clock = cortex.global_clock_tick
    advance_calls = []
    for column in cortex.columns:
        column._advance_synaptic_clock = lambda *args, **kwargs: advance_calls.append(
            (args, kwargs))

    with pytest.raises(ValueError, match="unique valid columns"):
        cortex.step(torch.ones(cortex.n_in), organism_context=_context(1),
                    route_lock_ids=[0, 0])

    assert cortex.global_clock_tick == before_clock
    assert advance_calls == []


def test_adaptive_dwell_planning_error_does_not_leave_learning_override_enabled():
    core = tiny_core()
    core.enable_integrated_organism(config=IntegrationConfig(ticks_per_token=2))
    life = core.life
    life.training_active = False
    before_tick = core.chemistry.tick
    before_cortex_tick = core.moe_cortex.global_clock_tick
    x = torch.ones(core.moe_cortex.n_in)

    with pytest.raises(ValueError, match="value_signal"):
        life.present(core, x, plastic_override=True, dwell_value_signal=float("nan"))

    assert life.training_active is False
    assert core.chemistry.tick == before_tick
    assert core.moe_cortex.global_clock_tick == before_cortex_tick
