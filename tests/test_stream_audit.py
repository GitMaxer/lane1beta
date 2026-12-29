"""An apparently successful answer cannot substitute for auditable online credit."""
import json

import pytest

from tools.probes.audit_stream import REPORT, audit


@pytest.fixture
def events():
    return [json.loads(line) for line in (REPORT/"seed71"/"trace.jsonl").read_bytes().splitlines()]


@pytest.mark.parametrize("part,reason", [
    ("chunk","Chunk inventory"), ("clock","Premature or delayed"),
    ("direction","direction or update"), ("owner","Incorrect subject"),
    ("expiry","expiry"), ("delayed","predecessor"), ("conflict","Conflicting"),
    ("unmatched","Unmatched"), ("error","Prediction error"),
    ("feedback","sensory feedback"), ("match","Operator match"),
    ("freeze","fingerprint"), ("missing","Stage coverage"), ("rollback","rollback"),
    ("source","Live source"), ("panel","Panel changed"), ("decision","Non-greedy output"),
])
def test_bad_stream(events, tmp_path, part, reason):
    chunks = [e for e in events if e["kind"] == "chunk" and e["stage"] == "B"]
    units = [r for e in chunks for r in e["receipt"]["events"]]
    linked = next(u for u in units if u["status"] == "updated")
    row = next(e["row"] for e in events if e["kind"] == "free" and e["stage"] == "B"
               and e["row"]["case_id"] == "insert-0-0-0")
    if part == "chunk":
        chunks[0]["text"] += " "
    elif part == "clock":
        chunks[0]["receipt"]["clock"] += 1
    elif part == "direction":
        linked["fact_first"] = not linked["fact_first"]
    elif part == "owner":
        linked["head"] += 1
    elif part == "expiry":
        next(u for u in units if u["expired"])["expired"] = []
    elif part == "delayed":
        linked["previous"] += 1
    elif part == "conflict":
        next(u for u in units if u["status"] == "conflict")["status"] = "pending"
    elif part == "unmatched":
        chunks[-1]["receipt"]["unmatched"] = []
    elif part == "error":
        linked["changes"][0]["error"] += 1.
    elif part == "feedback":
        linked["agreement"] *= -1.
    elif part == "match":
        row["successor_trace"]["operators"][0]["weight"] *= -1.
    elif part == "freeze":
        next(e for e in events if e["kind"] == "freeze" and e["stage"] == "B")["memory_sha"] = "bad"
    elif part == "missing":
        events.pop(-3)
    elif part == "rollback":
        events[-1]["restored"] = "bad"
    elif part == "source":
        events[0]["source"]["runtime_source_sha256"] = "bad"
    elif part == "panel":
        events[0]["cases"][-1]["prompt"] += "?"
    else:
        row["raw_decisions"][0]["selected"] += 1
    (tmp_path/"trace.jsonl").write_text("\n".join(map(json.dumps,events)), encoding="utf-8")
    with pytest.raises(ValueError,match=reason):
        audit(tmp_path)


@pytest.mark.parametrize("seed", [71,83])
def test_published_replay(seed):
    directory = REPORT/f"seed{seed}"
    files = audit(directory)
    for name,value in files.items():
        assert (directory/name).read_bytes() == value.encode()
    summary = json.loads(files["summary.json"])
    assert summary["free_answers"] == 180
    assert summary["active_spans"] == dict(A=10,B=12,C=0,D=0,E=12)
    assert summary["streams"]["B"]["first_fact"] == 24
    assert summary["streams"]["B"]["counts"]["updated"] == 48
    assert summary["metrics"]["paired_A"]["all_roles"]["n"] == 112
    assert summary["metrics"]["B"]["transfer"]["n"] == 20
