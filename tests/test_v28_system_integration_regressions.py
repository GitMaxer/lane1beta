from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from test_v19_spiking_language import tiny_core
from ziwago.cortex.moe_cortex import MoECortexOut
from ziwago.organism.integrated import IntegrationConfig
from ziwago.organism_core import ZiwagoOrganism


def _tick_output(n_columns: int) -> MoECortexOut:
    return MoECortexOut(
        active_expert_ids=[0, 1],
        active_expert_names=["zone-0", "zone-1"],
        gating_weights=torch.ones(n_columns),
        combined_spikes=torch.zeros(1, 32),
        combined_l5_drive=torch.zeros(1, 32),
        mean_somatic_fep_error=0.0,
        mean_apical_fep_error=0.0,
        discrete_surprise_pin=0,
        active_inference_mode="ATTEND",
        lag_dwpli_coherence=0.0,
        rehydrated_columns_count=0,
        mean_ca_plateau_fraction=0.0,
        block_sparse_32x32_flop_efficiency=0.0,
        spike_count_window=torch.zeros(1, 2),
    )


def test_auto_dwell_route_lock_expires_when_phase_changes_mid_window():
    core = tiny_core()
    core.life.cfg.ticks_per_token = 3
    observed_locks = []

    def fake_tick(_core, _x, **kwargs):
        observed_locks.append(kwargs.get("route_lock_ids"))
        if len(observed_locks) == 2:
            core.chemistry.phase = "nrem"
            core.chemistry.is_awake = False
        return _tick_output(core.moe_cortex.n_columns)

    with patch.object(core.life, "tick", side_effect=fake_tick):
        core.life.present(core, torch.ones(core.moe_cortex.n_in))

    assert observed_locks == [None, [0, 1], None]


def test_auto_dwell_route_lock_is_removed_before_transition_tick_cortex_forward():
    core = tiny_core()
    core.life.learning_enabled = False
    callback_events = []
    core.external_sleep_phase_fn = lambda *event: callback_events.append(event)
    chemistry = core.chemistry
    original_advance = chemistry.advance

    def advance_then_enter_nrem(*args, **kwargs):
        result = original_advance(*args, **kwargs)
        chemistry.phase = "nrem"
        chemistry.is_awake = False
        return result

    with patch.object(chemistry, "advance", side_effect=advance_then_enter_nrem), \
            patch.object(core.moe_cortex, "step", wraps=core.moe_cortex.step) as cortical_step:
        core.life.tick(
            core,
            torch.ones(core.moe_cortex.n_in),
            route_lock_ids=[0, 1],
            _auto_route_lock_phase="awake",
        )

    assert cortical_step.call_args.kwargs["route_lock_ids"] is None
    assert callback_events == [("awake", "nrem"), ("nrem", "nrem")]


def test_tick_reports_applied_and_post_tick_plasticity_gates_separately():
    core = tiny_core()
    chemistry = core.chemistry
    threshold = float(chemistry.cfg.sleep_threshold)
    chemistry.process_s = threshold - 0.1

    def cross_pressure_after_cortical_work(*_args, **_kwargs):
        chemistry.process_s = threshold + 0.01
        return [0.0] * core.moe_cortex.n_columns

    with patch.object(core.life, "_update_interoception",
                      side_effect=cross_pressure_after_cortical_work):
        core.life.tick(core, torch.ones(core.moe_cortex.n_in))

    report = core.life.last_tick
    assert report["applied_plasticity_gate"] > 0.0
    assert report["post_tick_global_plasticity_gate"] == 0.0
    assert report["post_tick_effective_plasticity_gate"] == 0.0
    assert report["plasticity_gate_temporal_contract"]["applied"] == \
        "admitted_current_cortical_tick"


def test_sleep_cycle_rejects_disabled_integrated_learning_scope():
    organism = ZiwagoOrganism.__new__(ZiwagoOrganism)
    organism.evaluation_depth = 0
    organism.core_organism = SimpleNamespace(
        learning_enabled=True,
        life=SimpleNamespace(learning_enabled=False),
    )

    with pytest.raises(RuntimeError, match="either organism learning scope is disabled"):
        organism.sleep_cycle()


def test_disabled_sleep_callbacks_reset_report_but_do_not_write():
    organism = ZiwagoOrganism.__new__(ZiwagoOrganism)
    chemistry = SimpleNamespace(
        time_ms=250.0,
        process_s=0.9,
        s=SimpleNamespace(ado=0.9, ach=0.2),
        zone_ado=torch.tensor([0.9, 0.9]),
    )
    life = SimpleNamespace(
        learning_enabled=False,
        sleep_report={"old_bout": True},
    )
    organism.core_organism = SimpleNamespace(
        learning_enabled=True, chemistry=chemistry, life=life,
    )

    organism._on_sleep_phase("awake", "nrem")
    assert "old_bout" not in life.sleep_report
    assert life.sleep_report["started_ms"] == 250.0

    organism._on_sleep_phase("nrem", "nrem")
    gate = life.sleep_report["hippocampus_swr_gate"]
    assert gate["nrem_ticks"] == 1
    assert gate["swr_attempted"] is True
    assert gate["swr_skipped_reason"] == "learning_disabled"

    organism._on_sleep_phase("nrem", "rem")
    assert life.sleep_report["sws_skipped_reason"] == "learning_disabled"
    assert life.sleep_report["rem_skipped_reason"] == "learning_disabled"
    assert life.sleep_report["cortical_sws_consolidation"]["weights_changed"] is False
    assert life.sleep_report["cortical_rem_sprouting"]["edges_created"] == 0


def test_reconfiguring_integrated_driver_preserves_local_synapse_permissions():
    core = tiny_core()
    column = core.moe_cortex.columns[0]
    expected = [False, True, False]
    for synapse, enabled in zip((column.w_ff, column.w_rec, column.w_fb), expected):
        synapse.learning_enabled = enabled

    new_config = replace(core.life.cfg, ticks_per_token=core.life.cfg.ticks_per_token + 1)
    core.enable_integrated_organism(config=new_config)

    actual = [synapse.learning_enabled for synapse in (column.w_ff, column.w_rec, column.w_fb)]
    assert actual == expected
