"""Mutation tests for the signed role experiment."""
import json

import pytest

from tools.probes.audit_signed import REPORT, audit, check_read


@pytest.fixture
def events():
    return [json.loads(row) for row in (REPORT/"seed71"/"trace.jsonl").read_bytes().splitlines()]


def example(events, stage):
    return next(e["row"] for e in events if e["kind"] == "free" and e["stage"] == stage
                and e["row"]["case_id"] == "joint-0-0-0")


@pytest.mark.parametrize("part, message", [
    ("polarity","Polarity"), ("scope","scope"), ("depth","scope"),
    ("weight","weight"), ("drive","drive"), ("affinity","affinity"),
    ("choice","decision"), ("readings","Missing signed"), ("upstream","upstream"),
])
def test_bad_read(events, part, message):
    case = next(c for c in events[0]["cases"] if c["key"] == "joint-0-0-0")
    a = example(events,"A")["successor_trace"]
    t = example(events,"B")["successor_trace"]
    check_read(t,a,case,"B")
    signed = t["signed"]
    if part == "choice":
        t["selected_lag"] = 1
    elif part == "readings":
        signed["readings"].pop(0)
    elif part == "upstream":
        t["reverse"]["votes"][0]["alignment"] = 0.
    else:
        signed["readings"][0][part] = 5
    with pytest.raises(ValueError,match=message):
        check_read(t,a,case,"B")


@pytest.mark.parametrize("part, message", [
    ("control","Missing comparison"), ("weights","projector"), ("source","Runtime source"),
    ("calibration","Calibration"), ("panel","Panel"), ("ticks","tick drift"),
])
def test_incomplete_or_corrupted_experiment(events,tmp_path,part,message):
    if part == "control":
        event = events.pop(-3)
        assert event["kind"] == "free" and event["stage"] == "E"
        for e in events[-2:]:
            e["ticks"] -= event["row"]["physical_ticks"]
    elif part == "weights":
        events[-2]["projector"] = "wrong"
    elif part == "source":
        events[0]["source"]["runtime_source_sha256"] = "wrong"
    elif part == "calibration":
        events[0]["head_prompts"][0] = events[0]["cases"][0]["prompt"]
    elif part == "panel":
        events[0]["cases"][-1]["gap"] += 1
    else:
        events[-2]["ticks"] -= 1
    (tmp_path/"trace.jsonl").write_text("\n".join(map(json.dumps,events)), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        audit(tmp_path)
