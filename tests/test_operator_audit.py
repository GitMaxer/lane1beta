"""Fault injection against the independent online learning verifier."""
import json

import pytest

from tools.probes.audit_operator import REPORT, audit, memory_digest


@pytest.fixture
def events():
    return [json.loads(line) for line in (REPORT/"seed71"/"trace.jsonl").read_bytes().splitlines()]


@pytest.mark.parametrize("part,reason", [
    ("error","Prediction error"), ("support","Prediction error"),
    ("agreement","sensory feedback"), ("stream","Teaching stream drift"),
    ("memory","Frozen memory"), ("match","Operator match"), ("scope","Polarity or scope"),
    ("panel","Panel changed"), ("source","Live source"), ("restore","projector or tick"),
    ("cold","Unexpected training"), ("missing","Stage coverage"),
    ("counterfactual","Teaching stream drift"), ("decision","Non-greedy output"),
])
def test_tampering_is_detected(events,tmp_path,part,reason):
    def event(stage,kind):
        return next(e for e in events if e["kind"] == kind and e["stage"] == stage)

    example = event("B","learn")
    match = next(e["row"] for e in events if e["kind"] == "free"
                 and e["stage"] == "B" and e["row"]["case_id"] == "idiom-0-0-0")
    if part in ("error","support"):
        example["receipt"]["changes"][0][part] += 1
    elif part == "agreement":
        example["receipt"]["agreement"] *= -1
    elif part == "stream":
        example["statement"] += "?"
    elif part == "memory":
        frozen = event("B","freeze")
        frozen["memory"]["rows"][0][2] += .1
        frozen["memory_sha"] = memory_digest(frozen["memory"])
    elif part == "match":
        match["successor_trace"]["operators"][0]["weight"] *= -1
    elif part == "scope":
        match["successor_trace"]["signed"]["readings"][0]["polarity"] *= -1
    elif part == "panel":
        events[0]["cases"][-1]["target"] = 0
    elif part == "source":
        events[0]["source"]["runtime_source_sha256"] = "bad"
    elif part == "restore":
        event("B","restore")["cleared"] = "bad"
    elif part == "cold":
        for key in ("memory","memory_sha"):
            event("C","freeze")[key] = event("B","freeze")[key]
    elif part == "missing":
        events.pop(-3)
    elif part == "counterfactual":
        event("E","learn")["observation"] = "Unexpected"
    else:
        match["raw_decisions"][0]["selected"] += 1
    (tmp_path/"trace.jsonl").write_text("\n".join(map(json.dumps,events)), encoding="utf-8")
    with pytest.raises(ValueError,match=reason):
        audit(tmp_path)


@pytest.mark.parametrize("seed", [71,83])
def test_regenerate_every_artifact(seed):
    directory = REPORT/f"seed{seed}"
    files = audit(directory)
    for name,value in files.items():
        assert (directory/name).read_bytes() == value.encode()
    summary = json.loads(files["summary.json"])
    assert summary["free_answers"] == 176
    assert summary["active_spans"] == dict(A=0,B=10,C=0,D=0,E=10)
    assert summary["metrics"]["paired_A"]["all_roles"]["n"] == 92
    assert summary["metrics"]["B"]["transfer"]["n"] == 24
