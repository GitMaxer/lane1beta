"""Cross-check source trust logs, including a change with a replaced handoff hash."""
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import json

import pytest

from tools.probes.audit_trust import REPORT, ROOT, audit, check_session, prev


@pytest.mark.parametrize("seed", [71, 83])
def test_native_trust_evidence(seed):
    d = REPORT/f"seed{seed}"
    files = audit(d)
    for name, value in files.items():
        assert (d/name).read_bytes() == value.encode()
    result = json.loads(files["summary.json"])
    learn = result["learning"]
    assert result["answers"] == 64
    for mode in ("two", "invert"):
        a, b = learn[mode+"/A"], learn[mode+"/B"]
        assert a["questions"] < b["questions"] <= 42
        assert a["correct"] < b["correct"] == 48 and b["wrong"] == b["exact"] == 0
        assert b["posterior"]["stable"] and b["posterior"]["probability"] >= .99
        assert result["metrics"][mode+"/B"]["exact_eos"] == 16
    assert learn["invert/B"]["posterior"]["reliability"]["a"] < .2
    for mode in ("coin", "twin", "silent"):
        assert not learn[mode+"/B"]["decided"]
    assert learn["silent/B"]["trust"] is None
    assert learn["collude/B"]["wrong"] == 48


@pytest.mark.parametrize("change,reason", [
    ("source", "selection"), ("priority", "selection"), ("verified", "reply"),
    ("reply", "reply"), ("posterior", "posterior"), ("profile", "credit"),
    ("payment", "Operator credit"), ("early", "selection"),
])
def test_audit_rejects_manipulated_evidence(change, reason):
    d = REPORT/"seed71"
    trial = next(t for t in map(json.loads, (d/"learning.jsonl").read_bytes().splitlines())
                 if t["stage"] == "two/B")
    b, = trial["batches"]
    h = b["history"]
    if change == "source":
        h[0]["question"]["source"] = "other"
    elif change == "priority":
        h[6]["question"]["priority"] = 1.
    elif change == "verified":
        h[0]["verified"] = None
    elif change == "reply":
        h[6]["same"] = not h[6]["same"]
    elif change == "posterior":
        b["posterior"]["without"][1] = 1.
    elif change == "profile":
        trial["trust"]["rows"][0][1].append(False)
        trial["trust_sha"] = prev.memory_digest(trial["trust"])
    elif change == "payment":
        b["writes"][0]["changes"][0]["support"] += 1
    else:
        h.pop()
    _, units, pairs = next(prev.data.corpus(71))
    vocab = prev.vocabulary(71)
    rows = prev.observations(trial, units, vocab, None)
    with pytest.raises(ValueError, match=reason):
        prev.check_prediction(trial, rows, vocab, lambda *args: check_session(trial, rows, pairs, [], *args))


@pytest.mark.parametrize("seed", [71, 83])
def test_worlds_cost_and_profile_carry(seed):
    d = REPORT/f"seed{seed}"
    result = json.loads((d/"stress.json").read_bytes())
    for key, path in (("learning", d/"learning.jsonl"), ("csv", d/"stress.csv"),
                      ("chart", d/"trust.svg"), ("source", ROOT/"tools/probes/trust_stress.py")):
        assert result[key+"_sha256"] == sha256(path.read_bytes()).hexdigest()
    rows = list(csv.DictReader((d/"stress.csv").read_text().splitlines()))
    assert len(rows) == 16*7*3 and len(set(t["draw"] for t in rows)) == 16
    counts = defaultdict(Counter)
    for i in range(0, len(rows), 3):
        group = rows[i:i+3]
        assert [r["arm"] for r in group] == ["robust", "vote", "trust"]
        for k in ("world", "source", "draw", "mode", "error1", "error2"):
            assert len({r[k] for r in group}) == 1
        for r in group:
            slot = r["mode"]+"/"+r["arm"]
            stats = {k: int(r[k]) for k in result["results"][slot] if k in r}
            assert stats["right"] + stats["wrong"] + stats["unknown"] == 12
            assert stats["exact"] == (stats["right"] == 12)
            assert stats["bad_write"] == (stats["wrong"] > 0)
            assert 0 < stats["turns"] <= 42
            assert stats["flips"] <= stats["turns"]
            if r["arm"] == "vote":
                assert stats["turns"] % 3 == 0
            counts[slot].update(**stats, sessions=1)
    assert counts == result["results"]
    steps = result["shifts"]
    assert len(steps) == 21
    for step in steps:
        assert 1 <= step["size"] <= 16
        assert step["accuracy"] == (1+step["successes"])/(2+step["size"])
    assert steps[4]["accuracy"] > steps[12]["accuracy"] < steps[20]["accuracy"]
