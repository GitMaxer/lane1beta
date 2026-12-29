"""Audit untrusted dialogue logs, including consistently re-hashed edits."""
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import json

import pytest

from tools.probes.audit_active import REPORT, ROOT, ROLL, audit


@pytest.mark.parametrize("seed", [71, 83])
def test_native_and_dialogue_evidence(seed):
    d = REPORT/f"seed{seed}"
    files = audit(d)
    for name, value in files.items():
        assert (d/name).read_bytes() == value.encode()
    result = json.loads(files["summary.json"])
    learn = result["learning"]
    assert result["answers"] == 16*len(ROLL)
    assert learn["passive"]["survivors"] == learn["silent"]["survivors"] == 924
    assert learn["passive"]["decided"] == learn["silent"]["decided"] == 0
    assert learn["silent"]["replies"] == 0 and learn["silent"]["questions"] == 11
    assert learn["gain10"]["questions"] <= 10
    for stage in ("gain10", "gain11", "repair", "robust"):
        assert learn[stage]["correct"] == 48 and learn[stage]["exact"] == 0
        assert learn[stage]["memory_sha"] == learn["gain10"]["memory_sha"]
    assert learn["twin11"]["correct"] == 48 and learn["twin11"]["against_fixed_world"] == 0
    assert learn["error"]["wrong"] > 0
    assert result["metrics"]["gain10"]["exact_eos"] == 16


def encode(rows):
    return "".join(json.dumps(r) + "\n" for r in rows).encode()


@pytest.mark.parametrize("part,reason", [
    ("selection", "Selection"), ("entropy", "Selection"), ("reply", "Oracle"),
    ("history", "Posterior"), ("weight", "Selection"), ("stop", "Stop rule"),
    ("prior", "Policy"), ("repeat", "Selection"), ("oracle", "Oracle"),
    ("memory", "Memory fingerprint"), ("source", "Live source"),
    ("decision", "Non-greedy output"), ("tail", "Budget or tail drift"),
])
def test_rehashed_fabrications_are_rejected(tmp_path, part, reason):
    d = REPORT/"seed71"
    trials = list(map(json.loads, (d/"learning.jsonl").read_bytes().splitlines()))
    events = list(map(json.loads, (d/"trace.jsonl").read_bytes().splitlines()))
    by_name = {r["stage"]: r for r in trials}
    trial = by_name["random10"]
    b, = trial["batches"]
    t = b["history"][0]
    if part == "selection":
        t["question"]["right"] += 1
    elif part == "entropy":
        t["question"]["bits"] += .25
    elif part == "reply":
        t["same"] = not t["same"]
    elif part == "history":
        t["remaining"] += 1
    elif part == "weight":
        by_name["repair"]["batches"][0]["history"][0]["question"]["volume_yes"] += 1
    elif part == "stop":
        b["history"].append(t)
    elif part == "prior":
        b["initial"] -= 1
    elif part == "repeat":
        history = by_name["silent"]["batches"][0]["history"]
        history[1]["question"]["left"] = history[0]["question"]["left"]
    elif part == "oracle":
        by_name["twin11"]["batches"][0]["history"][0]["same"] = None
    elif part == "memory":
        trial["memory"]["rows"].pop()
    elif part == "source":
        events[0]["source"]["runtime_source_sha256"] = "bad"
    elif part == "decision":
        next(e for e in events if e["kind"] == "free")["row"]["raw_decisions"][0]["selected"] += 1
    else:
        events[-1]["ticks"] += 1
    raw = encode(trials)
    events[0]["learning_sha"] = sha256(raw).hexdigest()
    (tmp_path/"learning.jsonl").write_bytes(raw)
    (tmp_path/"trace.jsonl").write_bytes(encode(events))
    with pytest.raises(ValueError, match=reason):
        audit(tmp_path)


@pytest.mark.parametrize("seed", [71, 83])
def test_all_worlds_and_each_possible_single_error(seed):
    d = REPORT/f"seed{seed}"
    obj = json.loads((d/"sweep.json").read_bytes())
    assert obj["seed"] == seed
    for name, path in (("trace", d/"trace.jsonl"), ("source", ROOT/"tools/probes/clarification_sweep.py")):
        assert sha256(path.read_bytes()).hexdigest() == obj[name+"_sha256"]
    for name in ("depths.csv", "faults.csv", "efficiency.svg"):
        assert sha256((d/name).read_bytes()).hexdigest() == obj["files"][name]
    curves = defaultdict(list)
    for row in csv.DictReader((d/"depths.csv").read_text().splitlines()):
        curves[row["policy"], int(row["draw"])].append(row)
    totals = defaultdict(Counter)
    for (policy, draw), curve in curves.items():
        assert [int(r["turns"]) for r in curve] == list(range(len(curve)))
        assert all(int(r["worlds"]) == 924 for r in curve)
        for a, b in zip(curve, curve[1:]):
            assert int(b["resolved"]) >= int(a["resolved"])
            assert int(b["known"]) >= int(a["known"])
            assert int(b["total_cost"]) == int(a["total_cost"]) + 924 - int(a["resolved"])
        totals[policy].update(worlds=924, resolved=int(curve[-1]["resolved"]),
                              cost=int(curve[-1]["total_cost"]), resolved10=int(curve[10]["resolved"]),
                              known10=int(curve[10]["known"]))
    assert len(curves) == 21
    for row in csv.DictReader((d/"faults.csv").read_text().splitlines()):
        dst = totals[row["policy"]]
        if int(row["error_at"]):
            dst.update(faults=int(row["paths"]), repaired=int(row["resolved"]))
        else:
            dst["max"] = max(dst["max"], int(row["max_cost"]))
    for label, stats in totals.items():
        assert dict(stats, mean=stats["cost"]/stats["worlds"]) == obj["results"][label]
        if label.startswith("robust"):
            assert stats["faults"] == stats["cost"]
    assert totals["robust15"]["repaired"] == totals["robust15"]["faults"]
    assert totals["gain11"]["resolved10"] > totals["direct11"]["resolved10"]
    steps = obj["retention"]
    assert steps[0]["memory_sha"] == steps[1]["memory_sha"] and steps[1]["writes"] == 0
    assert all(v * steps[-1]["weights"][k] < 0 for k, v in steps[0]["weights"].items())
