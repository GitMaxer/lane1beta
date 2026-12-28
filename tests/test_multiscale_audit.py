"""Mutation checks for the delayed-association experiment."""
import json

import pytest

from tools.probes.audit_multiscale import REPORT, audit, check_selection


@pytest.fixture
def events():
    path = REPORT / "seed71" / "trace.jsonl"
    return [json.loads(row) for row in path.read_bytes().splitlines()]


@pytest.mark.parametrize("field, value, reason", [
    ("selected_lag", 1, "Selected lag"),
    ("rotated", True, "scale bank"),
    ("selection", "fallback", "selection rule"),
])
def test_bad_scale_choice(events, field, value, reason):
    key = "gap-0-0-0"
    case = next(c for c in events[0]["cases"] if c["key"] == key)
    trace = next(e["row"]["successor_trace"] for e in events if e["kind"] == "free"
                 and e["stage"] == "B" and e["row"]["case_id"] == key)
    assert check_selection(trace, case, "B") == 2
    trace[field] = value
    with pytest.raises(ValueError, match=reason):
        check_selection(trace, case, "B")


@pytest.mark.parametrize("tamper, reason", [
    ("calibration", "train-only"), ("panel", "Test panel"), ("control", "Incomplete A/B"),
    ("weights", "Weights"), ("files", "Source inventory"),
])
def test_broken_evidence(events, tmp_path, tamper, reason):
    cfg = events[0]
    if tamper == "calibration":
        cfg["calibration"][0][0] = cfg["cases"][0]["prompt"]
    elif tamper == "panel":
        cfg["cases"][-1]["prompt"] += " Extra words."
    elif tamper == "control":
        event = events.pop(-3)
        assert event["kind"] == "free" and event["stage"] == "C"
        for e in events[-2:]:
            e["ticks"] -= event["row"]["physical_ticks"]
    elif tamper == "weights":
        events[-2]["projector"] = cfg["anchor"]
    else:
        cfg["source"]["files"].pop("tools/limited_run.py")
    (tmp_path/"trace.jsonl").write_text("\n".join(map(json.dumps, events)), encoding="utf-8")
    with pytest.raises(ValueError, match=reason):
        audit(tmp_path)


def test_rotation_changes_projection_only(events, tmp_path):
    control = next(e["row"] for e in events if e["kind"] == "free" and e["stage"] == "C")
    control["successor_trace"]["scales"][0]["coherence"] += 0.01
    (tmp_path/"trace.jsonl").write_text("\n".join(map(json.dumps, events)), encoding="utf-8")
    with pytest.raises(ValueError, match="Rotation changed memory"):
        audit(tmp_path)


def test_pooled_table_includes_every_stress_case():
    from tools.probes.audit_multiscale import compare_distances
    stats = compare_distances([(REPORT/f"seed{seed}"/"answers.csv").read_text(encoding="utf-8")
                               for seed in (71,83)])
    assert sum(r["n"] for r in stats.values()) == 160
    assert (stats[4]["lost"], stats[4]["n"], stats[8]["n"]) == (2, 20, 8)
    assert all(r["B"]-r["A"] == r["gained"]-r["lost"] for r in stats.values())
