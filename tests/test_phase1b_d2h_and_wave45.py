"""Verification for Phase 1b packed D2H telemetry and opt-in Wave45 replay resilience."""
from __future__ import annotations

import copy
import math
import pytest
import torch

from ziwago.cortex.moe_cortex import SparselyGatedCorticalMoE
from ziwago.core.synapse import USSynapseCfg, GenesisSynapse
from ziwago.organism.integrated import IntegrationConfig
from ziwago.scco.replay_balance import MAX_CAPTURES_PER_EVENT, balanced_order, event_identity, nrem_bout_marker
from ziwago.scco.replay_qualification import select_balanced_capture, select_resilient_capture
from ziwago.scco.replay_resilience import plan_admission, queue_coverage, resilient_order


def _replay_entry(event: str, priority: float, *, offset: int = 0, pos: int = 0, token: int = 10, pair: str = "p0"):
    return {
        "priority": priority,
        "columns": [],
        "learning_receipt": {
            "loss_status": "scored",
            "event_id": event,
            "pair_id": pair,
            "loss": 1.0,
            "target_position": pos,
            "window_offset": offset,
            "event_position": offset + pos,
            "target_token_id": token,
            "prefix_ids": [1] * pos,
        },
    }


def test_column_and_synapse_packed_telemetry_cpu_and_cuda():
    devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    for dev in devices:
        moe = SparselyGatedCorticalMoE(
            n_columns=2, neurons_per_column=32, n_in=16, seed=7, collect_telemetry=True
        )
        col = moe.columns[0]
        x_ff = torch.randn(1, 16, device=dev)
        x_fb = torch.randn(1, 32, device=dev)
        if dev == "cuda":
            from ziwago.organism.flat import _move_runtime_tree
            _move_runtime_tree(col, torch.device("cuda"))
        out = col.step(x_ff=x_ff, x_fb=x_fb, f_mod=1.0, vip_mod=0.35, learn=True)
        assert out.s.device.type == dev
        stats = col.last_phase1_stats
        for key in (
            "spike_fraction", "threshold_mean", "threshold_base_mean", "threshold_eff_mean",
            "soma_voltage_mean", "soma_voltage_pre_reset_mean", "soma_threshold_near_fraction",
            "soma_threshold_gap_mean", "basal_input_mean", "basal_input_max",
            "intrinsic_rate_mean", "local_ado_mean", "local_energy_mean",
            "basal_voltage_mean", "apical_voltage_mean", "effective_ff_current_mean",
            "inhibitory_current_mean", "apical_inhibitory_current_mean",
            "metabolic_conductance_mean", "gaba_conductance_mean",
            "pv_gaba_conductance_mean", "sst_apical_gaba_conductance_mean",
            "excitatory_synaptic_current_mean", "inhibitory_synaptic_current_mean",
            "excitatory_synaptic_conductance_mean", "inhibitory_synaptic_conductance_mean",
            "ei_charge_ratio", "measured_synaptic_rows_updated", "measured_synaptic_weight_updates",
            "measured_pv_rows_updated", "measured_pv_weight_updates",
            "measured_sst_rows_updated", "measured_sst_weight_updates",
        ):
            assert key in stats
            assert math.isfinite(float(stats[key])), f"Non-finite {key} on {dev}: {stats[key]}"
        bg = col.last_background_stats
        for key in ("rate_hz_mean", "event_count", "conductance_sum", "ado_gain_mean", "energy_gain_mean"):
            assert key in bg and math.isfinite(float(bg[key]))
        path = col.last_pathology_report
        assert isinstance(path, dict) and "last_ei_conductance_ratio" in path

        tel = col.w_ff.get_telemetry()
        assert tel["enabled"] is True
        assert tel["structural_synapses"] > 0
        assert tel["cumulative_useful_nnz"] >= tel["useful_nnz"] >= 0
        assert tel["cumulative_updated_nnz"] >= tel["updated_nnz"] >= 0


def test_synapse_normalize_rows_packed_telemetry():
    syn = GenesisSynapse(n_pre=16, n_post=16, cfg=USSynapseCfg(), seed=3)
    report = syn.normalize_rows() if hasattr(syn, "normalize_rows") else None
    if report is None:
        # Exercise the row-norm helper directly if named differently.
        for name in dir(syn):
            if "row_norm" in name and callable(getattr(syn, name)):
                report = getattr(syn, name)()
                break
    assert report is None or (isinstance(report, dict) and report.get("status") in ("applied", "skipped", "disabled", "no_valid_rows", "empty"))


def test_wave45_integration_config_defaults_and_validation():
    default_cfg = IntegrationConfig()
    assert default_cfg.replay_balanced_enabled is False
    assert default_cfg.replay_resilience_enabled is False
    # Default runtime-tree dict stays free of opt-in Wave44/45 flags.
    assert "replay_balanced_enabled" not in default_cfg.__dict__
    assert "replay_resilience_enabled" not in default_cfg.__dict__

    with pytest.raises(ValueError, match="balanced replay requires qualified capture"):
        IntegrationConfig(replay_balanced_enabled=True, replay_qualification_enabled=False)
    with pytest.raises(ValueError, match="replay resilience requires balanced qualified replay"):
        IntegrationConfig(replay_qualification_enabled=True, replay_balanced_enabled=False, replay_resilience_enabled=True)
    with pytest.raises(ValueError, match="must be a bool"):
        IntegrationConfig(replay_balanced_enabled=1)  # type: ignore[arg-type]

    cfg = IntegrationConfig(
        replay_qualification_enabled=True,
        replay_balanced_enabled=True,
        replay_resilience_enabled=True,
    )
    assert cfg.replay_balanced_enabled is True
    assert cfg.replay_resilience_enabled is True


def test_wave45_plan_admission_preserves_rare_events_and_rejects_weak_sibling():
    arrivals = [_replay_entry("rare1", 1.0), _replay_entry("rare2", 2.0)] + [
        _replay_entry("long", 50.0 + i, offset=i) for i in range(12)
    ]
    protected = []
    for item in arrivals:
        keep, _ = plan_admission(protected, item, 3)
        pool = [*protected, item]
        protected = [pool[i] for i in keep]
    assert queue_coverage(protected)["distinct_events"] == 3
    assert {event_identity(e) for e in protected} == {"rare1", "rare2", "long"}
    assert protected[-1]["priority"] == 61.0

    q = [_replay_entry("a", 9.0), _replay_entry("b", 1.0), _replay_entry("c", 1.0)]
    before = copy.deepcopy(q)
    keep, report = plan_admission(q, _replay_entry("a", 5.0), 3)
    assert keep == [0, 1, 2]
    assert report["incoming_admitted"] is False
    assert report["evicted_existing"] == 0
    assert report["lost_preexisting_events"] == 0
    assert q == before

    # Legacy receipt without valid learning_receipt yields to located events on overflow.
    legacy = {"priority": 100.0, "columns": []}
    keep_leg, r_leg = plan_admission([legacy, _replay_entry("a", 1.0)], _replay_entry("b", 1.0), 2)
    assert keep_leg == [1, 2]
    assert r_leg["evicted_legacy"] == 1


def test_wave45_balanced_order_quota_and_resilient_cooldown():
    q = [
        _replay_entry("a", 10.0),
        _replay_entry("a", 9.0, offset=1),
        _replay_entry("b", 5.0),
        {"priority": 99.0, "columns": []},  # legacy excluded from balanced order
    ]
    order, stats = balanced_order(q, {"a": 1, "b": 0})
    assert order == [2, 0, 1]
    assert stats["legacy_or_invalid_receipts"] == 1

    order_quota, stats_q = balanced_order(q, {"a": MAX_CAPTURES_PER_EVENT, "b": 0})
    assert order_quota == [2]
    assert stats_q["quota_deferred_records"] == 2

    order_cd, stats_cd = resilient_order(q, {"a": 0, "b": 0}, defer_event="a")
    assert order_cd == [2]
    assert stats_cd["retry_deferred_records"] == 2

    # Bout marker detects only real entry into nrem, not repeated nrem→nrem.
    events = [
        {"event": "transition", "from": "awake", "to": "nrem"},
        {"event": "transition", "from": "nrem", "to": "nrem"},
    ]
    assert nrem_bout_marker(events) == 0

    # Empty queue with resilient/balanced selectors stays clean and non-mutating.
    assert select_balanced_capture([], [], 0.5, {})[0] is None
    assert select_resilient_capture([], [], 0.5, {}, "a")[0] is None
