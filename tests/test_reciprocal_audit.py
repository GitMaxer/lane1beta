"""Audit regression checks, including incorrect but superficially plausible cycles."""
import json

import pytest

from tools.probes.audit_reciprocal import REPORT, audit, check_reverse


@pytest.fixture
def events():
    return [json.loads(row) for row in (REPORT/"seed71"/"trace.jsonl").read_bytes().splitlines()]


def example(events, stage):
    return next(e["row"] for e in events if e["kind"] == "free" and e["stage"] == stage
                and e["row"]["case_id"] == "lure-00-0-0")


@pytest.mark.parametrize("part, message", [
    ("cycle","Invalid cycle"), ("owner","winning owner"), ("mass","winning owner"),
    ("joined","Contact"), ("votes","Missing competing"), ("choice","cycle choice"),
    ("intervention","intervention"), ("heads","Head profile"),
])
def test_bad_reverse_receipt(events, part, message):
    case = next(c for c in events[0]["cases"] if c["key"] == "lure-00-0-0")
    fwd = example(events,"A")["successor_trace"]
    trace = example(events,"B")["successor_trace"]
    check_reverse(trace, fwd, case, "B")
    rev = trace["reverse"]
    if part in ("cycle", "owner", "mass"):
        rev["votes"][0][part] += 1
    elif part == "joined":
        rev["joined"][2] = False
    elif part == "votes":
        rev["votes"].pop(0)
    elif part == "choice":
        trace["selected_lag"] = 2
    elif part == "intervention":
        rev["intervention"] = "shift"
    else:
        rev["heads"][0] = 2
    with pytest.raises(ValueError, match=message):
        check_reverse(trace, fwd, case, "B")


@pytest.mark.parametrize("change, message", [
    ("train","train-only"), ("decision","Non-greedy"), ("control","Missing comparison"),
    ("rollback","rollback"), ("forward","Forward path"), ("source","Runtime source"),
])
def test_invalid_experiment(events, tmp_path, change, message):
    if change == "train":
        events[0]["head_prompts"][0] = events[0]["cases"][0]["prompt"]
    elif change == "decision":
        example(events,"B")["raw_decisions"][0]["selected"] += 1
    elif change == "control":
        event = events.pop(-3)
        assert event["stage"] == "D" and event["kind"] == "free"
        for e in events[-2:]:
            e["ticks"] -= event["row"]["physical_ticks"]
    elif change == "rollback":
        events[-1]["restored"] = "bad"
    elif change == "forward":
        example(events,"C")["successor_trace"]["scales"][0]["coherence"] += 0.0001
    else:
        events[0]["source"]["runtime_source_sha256"] = "bad"
    (tmp_path/"trace.jsonl").write_text("\n".join(map(json.dumps, events)), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        audit(tmp_path)
