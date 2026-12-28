"""Regression tests for the portable trace verifier, including tamper cases."""
import json

import pytest

from tools.probes.audit_successor import REPORT, audit, check_fit, check_free


@pytest.fixture
def events():
    path = REPORT / "seed71" / "trace.jsonl"
    return [json.loads(row) for row in path.read_bytes().splitlines()]


def test_rejects_bad_label_and_projector(events):
    captures = {(r["receipt"]["key"], r["mode"]): r for r in events if r["kind"] == "capture"}
    fit = next(r for r in events if r["kind"] == "fit" and r["stage"] == "B")
    fit["labels"][0] += 1
    with pytest.raises(ValueError, match="fit support"):
        check_fit(fit, captures, 50257)
    fit["labels"][0] -= 1
    fit["common_column"][0] += 0.1
    with pytest.raises(ValueError, match="Ridge objective"):
        check_fit(fit, captures, 50257)


def test_wrong_decision_and_missing_eos_do_not_score(events):
    row = next(r["row"] for r in events if r["kind"] == "free" and r["row"]["exact_eos"])
    case = next(c for c in events[0]["cases"] if c["key"] == row["case_id"])
    row["decision_ids"].pop()
    with pytest.raises(ValueError, match="Rollout"):
        check_free(row, case, events[0], row["query_mode"], 50256)
    row["raw_decisions"][0]["selected"] += 1
    with pytest.raises(ValueError, match="Non-greedy"):
        check_free(row, case, events[0], row["query_mode"], 50256)


def test_unrestored_trace_rejected(events, tmp_path):
    events[-1]["restored"] = "changed"
    trace = tmp_path / "trace.jsonl"
    trace.write_text("\n".join(map(json.dumps, events)), encoding="utf-8")
    with pytest.raises(ValueError, match="Rollback"):
        audit(trace)
