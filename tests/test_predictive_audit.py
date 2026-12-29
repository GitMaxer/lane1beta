"""Cross-check evidence even when a changed acquisition file is re-hashed."""
import csv
from collections import Counter, defaultdict
from hashlib import sha256
import json

import pytest

from tools.probes.audit_predictive import ROOT, REPORT, audit, data


def encode(rows):
    return "".join(json.dumps(r) + "\n" for r in rows).encode()


@pytest.mark.parametrize("part,reason", [
    ("words", "Transcript drift"), ("chunk", "Chunk drift"),
    ("owner", "Sensory event"), ("context", "Clock or context"),
    ("constraint", "constraints"), ("hypotheses", "survivors"),
    ("direction", "positive"), ("changes", "Operator credit"),
    ("key", "keys"), ("address", "predictions"), ("repeat", "predictions"),
    ("false_write", "Write count"), ("memory", "Invalid memory"),
    ("panel", "Configuration drift"), ("source", "Live source"),
    ("baseline", "Window drift"), ("decision", "Non-greedy output"),
    ("restore", "Restoration"), ("rollback", "Rollback"),
    ("tail", "Budget or tail drift"),
])
def test_bad_reconstruction(tmp_path, part, reason):
    source = REPORT / "seed71"
    trials = list(map(json.loads, (source/"learning.jsonl").read_bytes().splitlines()))
    events = list(map(json.loads, (source/"trace.jsonl").read_bytes().splitlines()))
    by_name = {r["stage"]: r for r in trials}
    trial = by_name["more/B"]
    b, = trial["batches"]
    if part == "words":
        trial["units"].reverse()
    elif part == "chunk":
        trial["widths"][0] += 1
    elif part == "owner":
        next(r for r in trial["events"] if r["status"] == "stored")["head"] += 1
    elif part == "context":
        trial["events"][0]["at"] += 1
    elif part == "constraint":
        b["constraints"][0]["observed"] += 2
    elif part == "hypotheses":
        by_name["old/B"]["batches"][0]["survivors"] = 1
    elif part == "direction":
        b["positive"][0] += 1
    elif part == "changes":
        b["writes"][0]["changes"][0]["error"] += 1
    elif part == "key":
        b["keys"].reverse()
    elif part == "address":
        g = next(g for g in b["predictions"] if len(g["candidates"]) > 1)
        g["candidates"] = g["candidates"][:1]
    elif part == "repeat":
        by_name["repeat/B"]["batches"][0]["predictions"][0]["sign"] = 1
    elif part == "false_write":
        by_name["broken/B"]["batches"][0]["writes"].append(b["writes"][0])
    elif part == "memory":
        trial["memory"]["rows"].pop()
    elif part == "panel":
        events[0]["cases"][0]["target"] += 1
    elif part == "source":
        events[0]["source"]["runtime_source_sha256"] = "bad"
    elif part == "baseline":
        by_name["more/A"]["batches"][0]["cutoff"] = 128
    elif part == "decision":
        next(e for e in events if e["kind"] == "free")["row"]["raw_decisions"][0]["selected"] += 1
    elif part == "restore":
        next(e for e in events if e["kind"] == "restore")["cleared"] = "bad"
    elif part == "rollback":
        events[-1]["restored"] = "bad"
    else:
        events[-1]["ticks"] += 1
    raw = encode(trials)
    events[0]["learning_sha"] = sha256(raw).hexdigest()
    (tmp_path/"learning.jsonl").write_bytes(raw)
    (tmp_path/"trace.jsonl").write_bytes(encode(events))
    with pytest.raises(ValueError, match=reason):
        audit(tmp_path)


@pytest.mark.parametrize("seed", [71, 83])
def test_inputs_are_matched_and_original_is_preserved(seed):
    trials = {k: (units, pairs) for k, units, pairs in data.corpus(seed)}
    original, pairs = trials["old"]
    split, split_pairs = trials["split"]
    more, more_pairs = trials["more"]
    assert split_pairs == pairs and len(pairs) == 48
    for i, (a, b) in enumerate(zip(original, split, strict=True), 1):
        if i not in pairs and i not in pairs.values():
            assert a == b
        else:
            assert a.split()[2:] == b.split()[2:]
    assert original == [s for s in more if s.split()[1] not in data.EXTRA]
    assert len(more_pairs) == 96
    assert not any("," in s for s in more)
    for name, changes in (("broken", 1), ("flip", 48)):
        altered, new_pairs = trials[name]
        diff = {i for i, (a,b) in enumerate(zip(more, altered, strict=True), 1) if a != b}
        assert new_pairs == more_pairs and len(diff) == changes
        assert diff <= set(more_pairs.values())
        assert all(more[i-1].split()[1] in data.EXTRA for i in diff)


@pytest.mark.parametrize("seed", [71, 83])
def test_public_evidence(seed):
    directory = REPORT / f"seed{seed}"
    files = audit(directory)
    for name, value in files.items():
        assert (directory/name).read_bytes() == value.encode()
    result = json.loads(files["summary.json"])
    learn = result["learning"]
    assert result["answers"] == 112
    assert learn["old/B"]["survivors"] == learn["repeat/B"]["survivors"] == 924
    assert learn["old/B"]["decided"] == learn["broken/B"]["decided"] == 0
    assert learn["more/B"]["original_correct"] == 48
    assert learn["more/B"]["correct"] == 96
    assert learn["more/B"]["unique"] < 48
    assert learn["flip/B"]["original_correct"] == 0
    assert result["metrics"]["old/A"]["exact_eos"] == result["metrics"]["old/B"]["exact_eos"]


@pytest.mark.parametrize("seed", [71, 83])
def test_extra_trials(seed):
    d = REPORT/f"seed{seed}"
    obj = json.loads((d/"holdout.json").read_bytes())
    for name, file in (("learning", d/"learning.jsonl"), ("csv", d/"holdout.csv"),
                       ("source", ROOT/"tools/probes/predictive_holdout.py")):
        assert sha256(file.read_bytes()).hexdigest() == obj[name+"_sha256"]
    with (d/"holdout.csv").open(newline="", encoding="utf-8") as file:
        trials = list(csv.DictReader(file))
    start = 10000 if seed == 71 else 10016
    assert [(int(t["draw"]), t["condition"], t["arm"]) for t in trials] == [
        (r, n, a) for r in range(start, start+16)
        for n in ("varied", "split", "more", "coded") for a in "AB"]
    totals = defaultdict(Counter)
    for a, b in zip(trials[::2], trials[1::2], strict=True):
        assert a["input_sha"] == b["input_sha"]
        for t in (a, b):
            key = t["condition"]+"/"+t["arm"]
            stats = {k: int(t[k]) for k in obj["results"][key] if k in t}
            assert stats["decided"] == stats["correct"]+stats["wrong"]
            assert stats["exact"] <= stats["unique"] <= stats["decided"]
            assert stats["decided"] <= stats["targets"]
            gu = json.loads(t["guesses"])
            assert sum(s != 0 for _, s, _ in gu) == stats["decided"]+stats["extra"]
            code = json.loads(t["code_signs"])
            assert stats["code_correct"] == sum(x == y for x, y in code.values())
            assert stats["code_wrong"] == sum(x == -y for x, y in code.values())
            totals[key].update(**stats, runs=1, resolved=int(t["survivors"] == "1"),
                               inconsistent=int(t["survivors"] == "0"))
    assert totals == obj["results"]
    warm = obj["retention"]
    assert len(warm) == 6 and all(not r["writes"] for r in warm[1:4])
    assert len({r["memory_sha"] for r in warm[:4]}) == 1
    assert all(v and warm[-1]["signs"][k] == -v for k, v in warm[0]["signs"].items())
