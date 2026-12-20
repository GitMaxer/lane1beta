"""Fast behavioral checks for the P0 endurance harness contract."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from tools.probes.p0_dynamics_harness import run_probe


ROOT = Path(__file__).resolve().parents[2]
SCENARIOS = json.loads((Path(__file__).parent / "p0_dynamics_scenarios.json")
                       .read_text(encoding="utf-8"))


@pytest.mark.parametrize("scenario", SCENARIOS["smoke_scenarios"],
                         ids=lambda row: row["name"])
def test_smoke_scenario_reports_finite_windowed_behavior_without_claiming_endurance(scenario):
    report = run_probe(
        steps=min(int(scenario["steps"]), 64), neurons=8, seed=20261121,
        window=32, target_rate=0.03, input_profile=scenario["input_profile"],
        learn=bool(scenario["learning_enabled"]),
    )

    assert report["steps"] == min(int(scenario["steps"]), 64)
    assert report["finite_state"] is True
    assert report["criterion_evaluable"] is False
    assert report["criterion_passed"] is False
    assert len(report["windows"]) == 2
    for row in report["windows"]:
        assert row["start_step"] <= row["end_step"]
        assert 0.0 <= row["firing_rate"] <= 1.0
        assert row["finite_state"] is True
