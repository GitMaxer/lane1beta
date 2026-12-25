from __future__ import annotations

import math
from types import SimpleNamespace
import pytest
import torch

from tools.diagnose_knowledge_settling import (
    assess_zone_window, frame_observation, observe_ticks, settling_result,
    zone_corridors,
)


def tick(index, rates=(0.2, 0.4), *, active=(0, 1), seconds=0.1):
    return {"tick": index, "seconds": seconds,
            "zones": [{"zone": z, "active": z in active, "rate": v if z in active else None}
                      for z, v in enumerate(rates)]}


def row(norm=1.0):
    return {"pair": "train", "block_norms": {"all": norm}}


def cp(n, p, *, correct=16, support=16, feature=True):
    return {"physical_ticks": n, "presentations": p, "train_correct": correct,
            "train_eventful": support, "train_total": 16, "train_feature_pass": feature}


def result(checkpoints, ticks, rows, *, continuous=True, stable=2):
    ref = zone_corridors([tick(0, (0.2, 0.4)), tick(1, (0.4, 0.6))], 2)
    return settling_result(checkpoints, ticks, rows, ref, {"all": {"min": 0.8, "max": 1.2}},
                           stable_ticks=stable, zone_tol=0, feature_tol=0,
                           continuous=continuous, pretrain_seconds=10)


def test_all_zones_missing_is_not_success_and_inactive_not_zero():
    ref = zone_corridors([tick(0, active=(0,))], 2)
    assert ref[1] == {"zone": 1, "samples": 0, "min": None, "max": None}
    report = assess_zone_window([tick(1)], ref, 0)
    assert not report["pass"] and report["missing_calibration"] == [1]
    ref = zone_corridors([tick(0)], 2)
    report = assess_zone_window([tick(1, active=(0,))], ref, 0)
    assert not report["pass"] and report["missing_observation"] == [1]


def test_x_zero_if_full_quality_and_sustained_corridors():
    r = result([cp(0, 0), cp(1, 1), cp(2, 2)], [tick(1), tick(2)], [row(), row()])
    assert r["x_ticks"] == 0 and r["tick_seconds_through_x"] == 0
    assert r["mean_tick_seconds"] == pytest.approx(0.1)


def test_x_after_observed_degradation_and_later_stable_boundary():
    r = result([cp(0, 0, correct=8), cp(1, 1), cp(2, 2), cp(3, 3)],
               [tick(1, (0.9, 0.4)), tick(2), tick(3)], [row(3), row(), row()])
    assert r["x_ticks"] == 1
    assert r["minimum_between_presentations_not_identified"]
    assert r["tick_only_cost_ratio_to_pretrain"] == pytest.approx(0.01)


@pytest.mark.parametrize("reason", ["rollback", "eventless", "feature", "late_violation", "short"])
def test_failed_or_insufficient_trajectory_never_claims_x_zero(reason):
    checkpoints = [cp(0, 0), cp(1, 1), cp(2, 2)]
    ticks = [tick(1), tick(2)]
    rows = [row(), row()]
    continuous = True
    stable = 2
    if reason == "rollback":
        continuous = False
    elif reason == "eventless":
        checkpoints[1]["train_eventful"] = 15
    elif reason == "feature":
        checkpoints[1]["train_feature_pass"] = False
    elif reason == "late_violation":
        ticks[-1] = tick(2, (0.9, 0.4))
    else:
        stable = 3
    r = result(checkpoints, ticks, rows, continuous=continuous, stable=stable)
    assert r["status"] == "NOT_ESTABLISHED" and r["x_ticks"] is None
    assert r["tick_only_cost_ratio_to_pretrain"] is None


def make_frame(t=1):
    from ziwago.cortex.moe_cortex import MeshChemicalSnapshot, ZoneEventFrame
    return ZoneEventFrame(
        tick_id=t, active_zone_ids=(0,), zone_weights=torch.tensor([1.0, 0.0]),
        spikes_by_zone=torch.tensor([[[1., 0., 1., 0.]], [[0., 0., 0., 0.]]]),
        chemistry=MeshChemicalSnapshot(t, "awake", {"ach": 0.5},
                                       torch.tensor([[1., 0., 0.1], [0.8, 0.2, 0.]])),
        mesh_final_source=torch.tensor([[0, -2, 0, -1]]))


def test_frame_uses_real_final_mesh_sources_and_all_zone_chemistry():
    report = frame_observation(make_frame(), 0.123, 2)
    assert report["zones"][0]["rate"] == 0.5
    assert report["zones"][1]["rate"] is None
    assert report["zones"][1]["atp"] == pytest.approx(0.8)
    assert report["mesh_final_sources"] == {"zones": [2, 0], "recurrent": 1, "silent": 1}


def test_frame_rejects_stale_and_nonfinite_data():
    from dataclasses import replace
    f = make_frame()
    with pytest.raises(ValueError, match="stale"):
        frame_observation(replace(f, tick_id=2), 0.1, 2)
    spikes = f.spikes_by_zone.clone()
    spikes[0, 0, 0] = math.nan
    with pytest.raises(ValueError, match="nonfinite"):
        frame_observation(replace(f, spikes_by_zone=spikes), 0.1, 2)
    spikes[0, 0, 0] = 0
    spikes[1, 0, 0] = 1
    with pytest.raises(ValueError, match="inactive"):
        frame_observation(replace(f, spikes_by_zone=spikes), 0.1, 2)


def test_observer_restores_tick_method_even_on_error():
    core = SimpleNamespace(chemistry=SimpleNamespace(tick=0),
                           moe_cortex=SimpleNamespace(global_clock_tick=0, n_columns=2))
    def advance(*a, **k):
        core.chemistry.tick += 1
        core.moe_cortex.global_clock_tick += 1
        return SimpleNamespace(zone_event_frames=(make_frame(core.chemistry.tick),))
    life = SimpleNamespace(tick=advance)
    core._require_life = lambda: life
    captured = []
    with pytest.raises(RuntimeError):
        with observe_ticks(core, captured):
            life.tick()
            raise RuntimeError("control")
    assert life.tick is advance
    assert len(captured) == 1 and captured[0]["tick"] == 1


def test_real_small_organism_tick_guard_keeps_physical_counts_and_rolls_back():
    from test_v19_spiking_language import tiny_core
    from ziwago.organism.integrated import IntegrationConfig
    torch.set_num_threads(1)
    core = tiny_core()
    core.enable_integrated_organism(config=IntegrationConfig(ticks_per_token=1))
    first = int(core.chemistry.tick)
    rows = []
    with core.evaluation_context():
        with observe_ticks(core, rows):
            core._cortical_step(torch.full((64,), 0.1))
        assert int(core.chemistry.tick) == first + 1
        # The nested guard is the per-probe rollback mechanism.
        isolated = []
        with core.evaluation_context():
            with observe_ticks(core, isolated):
                core._cortical_step(torch.full((64,), 0.2))
        assert int(core.chemistry.tick) == first + 1
        assert isolated[0]["tick"] == first + 2
        with observe_ticks(core, rows):
            core._cortical_step(torch.full((64,), 0.3))
    assert int(core.chemistry.tick) == first
    assert [r["tick"] for r in rows] == [first + 1, first + 2]
    assert all(len(r["zones"]) == core.moe_cortex.n_columns for r in rows)
