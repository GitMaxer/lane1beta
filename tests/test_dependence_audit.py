"""Audit shared panels and match the exhaustive world and noise counts."""
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import json

import pytest

from tools.probes.audit_dependence import REPORT, ROOT, audit, prev, replay


@pytest.mark.parametrize("seed", [71, 83])
def test_native_reproduction(seed):
    d = REPORT/f"seed{seed}"
    files = audit(d)
    for name, body in files.items():
        assert (d/name).read_bytes() == body.encode()
    result = json.loads(files["summary.json"])
    learn = result["learning"]
    assert result["answers"] == 80
    assert learn["collude/A"]["wrong"] == 48
    assert learn["collude/U"]["decided"] == learn["clean/U"]["decided"] == 0
    assert learn["clean/B"]["links"] == learn["twin/B"]["links"] == 0
    assert learn["collude/B"]["links"] == learn["compromised/B"]["links"] == 3
    assert learn["partial/B"]["links"] == 1
    assert learn["compromised/B"]["wrong"] == 48
    assert learn["refused/B"]["decided"] == learn["partial/I"]["decided"] == 0
    for stage in ("partial/B", "coalition/B", "collude/B", "collude/I"):
        assert learn[stage]["correct"] == 48 and learn[stage]["exact"] == 0
        assert learn[stage]["remaining_after_checks"] > 1
        assert learn[stage]["questions"] == 39 and learn[stage]["checks"] == 3
    for stage in ("partial/B", "collude/B", "collude/I"):
        assert result["metrics"][stage]["exact_eos"] == 16


@pytest.mark.parametrize("kind,reason", [
    ("speaker", "challenge"), ("check", "challenge"), ("bit", "Observation"),
    ("edge", "dependency"), ("component", "dependency"), ("weight", "likelihood"),
    ("runner", "likelihood"), ("decision", "Decision"), ("write", "Operator credit"),
    ("winner", "likelihood"), ("count", "constraint"),
])
def test_independent_recalculation_rejects_tampering(kind, reason):
    seed = 71
    raw = (REPORT/"seed71"/"learning.jsonl").read_bytes()
    trial = next(t for t in map(json.loads, raw.splitlines()) if t["stage"] == "partial/B")
    b, = trial["batches"]
    h = b["history"]
    if kind == "speaker":
        h[1]["question"]["source"] = "a"
    elif kind == "check":
        h[-1]["question"]["index"] += 1
    elif kind == "bit":
        h[-2]["same"] = not h[-2]["same"]
    elif kind == "edge":
        b["pairs"][0]["shared_errors"].pop()
    elif kind == "component":
        b["groups"] = [["a"], ["b"], ["c"]]
    elif kind == "weight":
        b["ranking"]["scale"] = 1
    elif kind == "winner":
        b["ranking"]["winner"] += 1
    elif kind == "runner":
        b["ranking"]["runner"] -= 1
    elif kind == "decision":
        b["deferred"] = True
    elif kind == "write":
        b["writes"][0]["changes"][0]["support"] += 1
    else:
        b["remaining_after_checks"] = 1
    _, units, pairs = next(prev.data.corpus(seed))
    vocab = prev.vocabulary(seed)
    rows = prev.observations(trial, units, vocab, None)
    with pytest.raises(ValueError, match=reason):
        prev.check_prediction(trial, rows, vocab, lambda *args: replay(trial, rows, pairs, vocab, [], *args))


@pytest.mark.parametrize("seed", [71, 83])
def test_world_inventory_and_false_alarms(seed):
    d = REPORT/f"seed{seed}"
    obj = json.loads((d/"sweep.json").read_bytes())
    for name, value in obj["files"].items():
        assert sha256((d/name).read_bytes()).hexdigest() == value
    for key, path in (("learning", d/"learning.jsonl"), ("source", ROOT/"tools/probes/dependence_sweep.py")):
        assert sha256(path.read_bytes()).hexdigest() == obj[key+"_sha256"]
    totals = defaultdict(Counter)
    rows = list(csv.DictReader((d/"worlds.csv").read_text().splitlines()))
    assert [(r["coalition"], int(r["world"])) for r in rows] == [
        (group, i) for group in ("pair", "all") for i in range(924)]
    assert len({r["world"] for r in rows if r["distance"] == "0"}) == 1
    for r in rows:
        t = totals[r["coalition"]+"/"+r["distance"]]
        t.update(worlds=1, flagged=int(bool(r["links"])))
        assert len({r[f"check{i}"] for i in (1, 2, 3)}) == 3
        assert int(r["remaining"]) in (84, 126)
        for arm in "IB":
            t[arm+"_"+r[arm]] += 1
        if not r["links"]:
            assert r["I"] == r["B"]
    assert totals == obj["results"]
    # With unanimous replies only the witness selects a branch. All worlds
    # matching the three checked signs, or their global reversal, can pass.
    unanimous = [r for r in rows if r["coalition"] == "all"]
    count = int(unanimous[0]["remaining"])
    assert Counter(r["B"] for r in unanimous) == {"right": 2, "wrong": 2*count-2,
                                                  "defer": 924-2*count}
    noise = defaultdict(Counter)
    samples = list(csv.DictReader((d/"noise.csv").read_text().splitlines()))
    assert len(samples) == 256
    for independent, copied in zip(samples[::2], samples[1::2], strict=True):
        assert copied["a"] == copied["b"] == independent["a"]
        assert copied["truth"] == independent["truth"]
        for r in (independent, copied):
            n = sum(x != y for x, y in zip(r["a"], r["truth"], strict=True))
            t = noise[r["condition"]]
            t.update(draws=1, flagged=int(bool(r["links"])), same=int(r["a"] == r["b"]),
                     errors=int(n > 0), multiple=int(n >= 2))
            if r["condition"] == "copied":
                assert bool(r["links"]) == (n >= 2)
            for arm in "IB":
                t[arm+"_"+r[arm]] += 1
    assert noise == obj["noise"]
    history = obj["retention"]
    assert history[0]["wrong"] == 12 and history[0]["memory_sha"] == history[1]["memory_sha"]
    assert history[-1]["right"] == 12


@pytest.mark.parametrize("seed", [71, 83])
def test_threshold_replay(seed):
    from tools.probes.dependence_thresholds import evaluate

    folder = REPORT/f"seed{seed}"
    table = evaluate(folder, seed)
    assert (folder/"thresholds.csv").read_bytes() == table.encode()
    rows = list(csv.DictReader(table.splitlines()))
    assert len(rows) == 4*8*2
    previous = {}
    for r in rows:
        mode, arm = r["mode"], r["arm"]
        n = 924 if mode in ("pair", "all") else 128
        counts = tuple(int(r[key]) for key in ("right", "wrong", "defer"))
        assert sum(counts) == n
        right, wrong, deferred = previous.get((mode, arm), (n, n, 0))
        assert counts[0] <= right and counts[1] <= wrong and counts[2] >= deferred
        previous[mode, arm] = counts
        if mode == "pair" and (float(r["threshold"]) == 1.01 or
                               (arm == "B" and float(r["threshold"]) <= 8)):
            assert counts == (924, 0, 0)
