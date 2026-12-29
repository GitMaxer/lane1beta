"""Audit primitive actions and both positive and adversarial evidence."""
from collections import Counter
import csv
from hashlib import sha256
import json

import pytest

from tools.probes.audit_counterfactual import REPORT, ROOT, archive, audit, prev, replay


@pytest.mark.parametrize("seed", [71, 83])
def test_native_reproduction(seed):
    d = REPORT/f"seed{seed}"
    files = audit(d)
    for name, body in files.items():
        assert (d/name).read_bytes() == body.encode()
    result = json.loads(files["summary.json"])
    learn = result["learning"]
    assert result["answers"] == 48
    assert learn["poison/A"]["wrong"] == learn["spoof/B"]["wrong"] == 24
    assert learn["poison/S"]["remaining"] == 462
    assert learn["missing/B"]["remaining"] == 924
    assert learn["poison/S"]["decided"] == learn["missing/B"]["decided"] == 0
    assert learn["poison/B"]["reference"] == learn["spoof/B"]["winner"] == 4
    for stage in ("clean/B", "poison/B", "poison/R", "abstain/B", "glitch/B", "poison/E"):
        r = learn[stage]
        assert r["correct"] == 48 and r["exact"] == 0 and r["winner"] == 549
        assert r["turns"] <= 39
    assert learn["poison/B"]["actions"] == {"report": 24, "experiment": 12}
    assert learn["poison/B"]["commands"] == 29
    assert learn["poison/B"]["memory_sha"] == learn["poison/E"]["memory_sha"]
    assert result["metrics"]["poison/B"]["exact_eos"] == 16


@pytest.mark.parametrize("field", [
    "control", "operator", "report", "bit", "errors", "winner", "conflicts", "remaining", "credit"])
def test_adversarial_receipt_edits(field):
    raw = (REPORT/"seed71"/"learning.jsonl").read_bytes()
    trial = next(t for t in map(json.loads, raw.splitlines()) if t["stage"] == "poison/B")
    b, = trial["batches"]
    h = b["history"]
    if field == "control":
        q = h[24]["question"]
        q["start"] = not q["start"]
    elif field == "operator":
        h[-1]["question"]["operators"][0][0] += 1
    elif field == "report":
        h[0]["reply"] = not h[0]["reply"]
    elif field == "bit":
        h[25]["reply"] = not h[25]["reply"]
    elif field == "errors":
        h[24]["one_conflict"] -= 1
    elif field == "conflicts":
        b["conflicts"]["a"].clear()
    elif field == "credit":
        b["writes"][0]["changes"][0]["weight"] *= -1
    else:
        b[field] += 1
    _, units, pairs = next(prev.data.corpus(71))
    vocab = prev.vocabulary(71)
    rows = prev.observations(trial, units, vocab, None)
    with pytest.raises(ValueError, match="Experiment drift|Operator credit"):
        prev.check_prediction(trial, rows, vocab, lambda *args: replay(trial, rows, pairs, *args))


@pytest.mark.parametrize("seed", [71, 83])
def test_held_out_interventions_and_old_forgeries(seed):
    d = REPORT/f"seed{seed}"
    obj = json.loads((d/"sweep.json").read_bytes())
    for name, value in obj["files"].items():
        assert sha256((d/name).read_bytes()).hexdigest() == value
    for key, path in (("learning", d/"learning.jsonl"), ("source", ROOT/"tools/probes/counterfactual_sweep.py")):
        assert sha256(path.read_bytes()).hexdigest() == obj[key+"_sha256"]
    totals = Counter()
    rows = list(csv.DictReader((d/"rumors.csv").read_text().splitlines()))
    assert len(rows) == 924
    for i, (r, old) in enumerate(zip(rows, archive(seed), strict=True)):
        assert int(r["story"]) == int(old["world"]) == i
        assert r["A"] == old["B"] and r["distance"] == old["distance"]
        distance = int(r["distance"])
        assert r["B"] == "right" and int(r["B_conflicts"]) == distance*2
        if 0 < distance < 12:
            totals.update(["partial", *[arm+"_"+r[arm] for arm in "ARB"]])
    assert totals == obj["partial"]
    assert totals["B_right"] == 922 and totals["A_wrong"] == 250 and totals["A_defer"] == 672
    proof = list(csv.DictReader((d/"faults.csv").read_text().splitlines()))
    assert len(proof) == 1848
    for policy in ("active", "random"):
        subset = [r for r in proof if r["policy"] == policy]
        assert [int(r["world"]) for r in subset] == list(range(924))
        counters = Counter()
        for r in subset:
            clean = int(r["clean_solved_at"])
            steps = json.loads(r["solved_at_by_position"])
            assert len(steps) == int(r["positions"]) == (clean or 15)
            assert all(t == 0 or i <= t <= 15 for i, t in enumerate(steps, 1))
            assert sum(bool(t) for t in steps) == int(r["corrected"])
            counters.update(clean_solved=int(clean > 0), clean_by12=int(0 < clean <= 12),
                            error_cases=len(steps), error_solved=int(r["corrected"]),
                            clean_trials=len(steps), all_positions=int(bool(clean) and all(steps)))
        assert all(obj["trees"][policy][k] == v for k, v in counters.items())
        if policy == "active":
            assert counters["all_positions"] == 924
    history = obj["retention"]
    assert history[0]["wrong"] == 6 and history[0]["memory_sha"] == history[1]["memory_sha"]
    assert history[-1]["right"] == 12
