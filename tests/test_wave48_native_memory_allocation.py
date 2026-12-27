"""Wave48 actual native pressure, energy and sequential free-recall reports."""
import json
import os
from collections import Counter
from pathlib import Path

import pytest
import torch

from test_scco_integration import reduced
from test_trace_first_trainer import tiny
from test_wave45_native_memory_resilience import isolate_fixture_rng, _enable, _credit, _seed_ready
from test_wave47_native_memory_stress import sequential_fixture
from tools.probes.memory_homeostasis import natural_cycle
from ziwago.organism.integrated import IntegrationConfig
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.scco.replay_allocation import awake_epoch
from ziwago.scco.replay_balance import event_identity


def _write(tmp_path, name, report, summary):
    directory = Path(os.environ.get("WAVE48_REPORT_DIR", str(tmp_path)))
    directory.mkdir(parents=True, exist_ok=True)
    (directory / (name + ".json")).write_text(json.dumps(report, ensure_ascii=False,
            indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print("WAVE48_" + name.upper() + " " + json.dumps(summary, ensure_ascii=False, allow_nan=False))


def test_native_allocation_opt_in_and_mutable_validation():
    assert "replay_allocation_enabled" not in vars(IntegrationConfig())
    with pytest.raises(ValueError):
        IntegrationConfig(replay_allocation_enabled=True)
    with pytest.raises(ValueError):
        IntegrationConfig(replay_allocation_enabled=1, replay_qualification_enabled=True,
                          replay_balanced_enabled=True, replay_resilience_enabled=True,
                          replay_homeostasis_enabled=True)
    c = reduced(4800)
    assert "replay_allocation" not in c.life.telemetry(c)
    c.life.cfg.replay_allocation_enabled = True
    tick = c.chemistry.tick
    with pytest.raises(ValueError, match="requires homeostatic"):
        c.life.tick(c, torch.zeros(64))
    assert c.chemistry.tick == tick


def _pressure(seed, allocate, old_loss, fresh_loss, *, capacity=2):
    c = reduced(seed)
    life, chem = c.life, c.chemistry
    _enable(life, True)
    life.cfg.replay_homeostasis_enabled = True
    if allocate:
        life.cfg.replay_allocation_enabled = True
    life.cfg.replay_capacity = capacity
    old_ids = ["old-a", "old-b"] if capacity == 2 else [f"old-{i:02}" for i in range(capacity)]
    fresh_ids = ["fresh-a", "fresh-b"] if capacity == 2 else [f"fresh-{i:02}" for i in range(capacity)]
    start_tick = chem.tick
    max_queue = 0
    for name in old_ids:
        _credit(c, name, old_loss)
        max_queue = max(max_queue, len(life.replay))
        assert chem.is_awake and len(life.replay) <= capacity
    # Engineered short dwell and matched clock veto retain the earlier receipts
    # across a REAL NREM/REM/wake cycle, without invoking forced wake.
    chem.physiology_cfg.nrem_min_ms = 3.
    chem.physiology_cfg.rem_duration_ms = 2.
    chem.physiology_cfg.atp_wake_threshold = .5
    chem.process_s = 0.
    chem.vlpo = 0.
    chem.s.ox = .6
    chem.zone_atp.fill_(.95)
    chem.zone_ado.zero_()
    life.last_replay_ms = chem.time_ms + 1000.
    start = len(chem.phase_events)
    previous = awake_epoch(chem.phase_events)
    chem.request_sleep()
    phases = Counter()
    for _ in range(8):
        life.tick(c, torch.zeros(64))
        phases[chem.phase] += 1
    assert natural_cycle(chem.phase_events[start:], phases, chem.phase)
    assert awake_epoch(chem.phase_events) > previous
    assert {event_identity(r) for r in life.replay} == set(old_ids)
    admission_before = life.telemetry(c)["replay_resilience"]["admission"]["attempts"]
    for name in fresh_ids:
        _credit(c, name, fresh_loss)
        max_queue = max(max_queue, len(life.replay))
        assert chem.is_awake and len(life.replay) <= capacity
    survivors = sorted(event_identity(r) for r in life.replay)
    # Raw per-column cortical weight ownership, no allocation metadata.
    weight_sha = data_sha256([(col.w_ff.w_slow, col.w_ff.w_fast)
                              for col in c.moe_cortex.columns])
    t = life.telemetry(c)
    return {"survivors": survivors, "weight_sha256": weight_sha,
            "capacity": capacity, "max_queue": max_queue, "old_presented": len(old_ids),
            "fresh_presented": len(fresh_ids), "physical_ticks": chem.tick-start_tick,
            "fresh_admission_attempts": t["replay_resilience"]["admission"]["attempts"]-admission_before,
            "awake_epoch": awake_epoch(chem.phase_events),
            "phase_ticks": dict(phases), "admission": t["replay_resilience"]["admission"],
            "coverage": t.get("replay_allocation"), "evictions": life.replay_evictions,
            "fresh_count": sum(e.startswith("fresh-") for e in survivors)}


def test_paired_native_priority_extremes_after_natural_wake(tmp_path):
    rows = {}
    for seed in (4801, 4802, 4803):
        for label, old, fresh in (("old_dominant", 100., 1.), ("new_dominant", 1., 100.)):
            baseline = _pressure(seed, False, old, fresh)
            allocated = _pressure(seed, True, old, fresh)
            assert baseline["phase_ticks"] == allocated["phase_ticks"]
            assert baseline["weight_sha256"] == allocated["weight_sha256"]
            assert baseline["fresh_count"] == (0 if label == "old_dominant" else 2)
            assert allocated["fresh_count"] == 1
            assert allocated["coverage"]["fresh_events"] == allocated["coverage"]["carried_events"] == 1
            assert allocated["admission"]["allocation_reservations"] == 2
            rows[f"{seed}-{label}"] = {"homeostatic": baseline, "allocated": allocated}
    report = {"fixture": "reduced_native_short_dwell_matched_clock_veto",
              "pairs": rows, "release_permitted": False}
    _write(tmp_path, "priority", report, {
        "paired_cases": len(rows), "weight_hash_matched": True,
        "baseline_fresh_counts": [r["homeostatic"]["fresh_count"] for r in rows.values()],
        "allocated_fresh_counts": [r["allocated"]["fresh_count"] for r in rows.values()] })


def test_native_allocation_does_not_consume_energy_deferred_receipts(tmp_path):
    c = reduced(4804)
    life, chem = c.life, c.chemistry
    _enable(life, True)
    life.cfg.replay_homeostasis_enabled = life.cfg.replay_allocation_enabled = True
    life.cfg.replay_capacity = 2
    _credit(c, "a", 9.)
    _credit(c, "b", 1.)
    _seed_ready(c)
    before = data_sha256(life.replay)
    chem.request_sleep()
    life.last_replay_ms = life.last_replay_scan_ms = -1000.
    chem.zone_atp.fill_(.05)
    chem.zone_ado.zero_()
    life.sleep_report = {}
    for _ in range(4):
        life.tick(c, torch.zeros(64))
    assert before == data_sha256(life.replay)
    assert life.sleep_report["cortical_replay_homeostasis"]["reasons"] == {"energy_hold": 4}
    assert life.sleep_report.get("cortical_tagged_replay", {}).get("events", 0) == 0
    report = {"fixture": "reduced_native_synthetic_tags_low_ATP", "queue_hash_preserved": True,
              "records": len(life.replay), "energy_holds": 4, "replay_attempts": 0,
              "release_permitted": False}
    _write(tmp_path, "energy", report, report)


def test_native_six_arm_sequential_measured(tiny, tmp_path):
    report, summary = sequential_fixture(tiny, tmp_path, compare_allocation=True)
    assert report["schema"] == "ziwago.memory_allocation.v1"
    assert report["candidate_arm"] == "allocated"
    for r in report["arms"]["allocated"]["cycles"]:
        assert "allocation" in r["stage_training"]
        assert all("eos_diagnostic" in v for v in r["recall"].values())
    summary["allocation_stages"] = [{
        "coverage": r["stage_training"]["allocation"],
        "reservations": r["stage_training"]["allocation_reservations"],
        "last_admission": r["stage_training"]["last_allocation_admission"],
        "eos": dict(Counter(v["eos_diagnostic"]["classification"] for v in r["recall"].values())),
    } for r in report["arms"]["allocated"]["cycles"]]
    _write(tmp_path, "sequential", report, summary)
