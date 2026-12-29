"""Audit event boundaries, consolidated signs and paired native rollouts."""
from hashlib import sha256
import json

import pytest

from tools.probes.audit_episode import REPORT, audit


def encode(rows):
    return "".join(json.dumps(row) + "\n" for row in rows).encode()


@pytest.mark.parametrize("part,reason", [
    ("boundary", "event boundary"), ("swap", "cross-owner revision"),
    ("place", "event boundary"), ("cue", "Context dropped"), ("discard", "reused event"),
    ("write", "consolidation"), ("sign", "Sign mismatch"),
    ("update", "plasticity"), ("memory", "Memory not explained"),
    ("order", "Training inputs"), ("owner", "Invalid head"),
    ("question", "Question learned"), ("coverage", "Temporal coverage"),
    ("false_match", "Operator match"), ("answer", "Non-greedy output"),
    ("state", "State mismatch"), ("restore", "Restoration"),
    ("ticks", "Budget or tail drift"), ("source", "Live source"),
    ("rollback", "Rollback failed"),
])
def test_corrupt_evidence_even_with_recomputed_file_hash(tmp_path, part, reason):
    source = REPORT / "seed71"
    trials = [json.loads(s) for s in (source/"learning.jsonl").read_bytes().splitlines()]
    events = [json.loads(s) for s in (source/"trace.jsonl").read_bytes().splitlines()]
    trial = next(t for t in trials if t["stage"] == "jitter_3/B")
    batch, = trial["batches"]
    row = next(e["row"] for e in events if e["kind"] == "free"
               and e["stage"] == "jitter_3/B" and e["row"]["successor_trace"]["operators"])
    if part == "boundary":
        batch["episodes"][0]["pairs"].pop()
    elif part == "swap":
        batch["swaps"].pop()
    elif part == "place":
        next(t for t in trials if t["stage"] == "place/B")["batches"][0]["episodes"][0]["slot"] += 1
    elif part == "cue":
        rows = next(t for t in trials if t["stage"] == "place/B")["events"]
        next(r for r in rows if r.get("context"))["context"][0] += 1
    elif part == "discard":
        batch["discarded"].append(batch["writes"][0]["fact"])
    elif part == "write":
        batch["writes"].pop()
    elif part == "sign":
        batch["writes"][0]["agreement"] *= -1
    elif part == "update":
        batch["writes"][0]["changes"][0]["error"] += 1
    elif part == "memory":
        trial["memory"]["rows"].pop()
    elif part == "order":
        trial["order"].reverse()
    elif part == "owner":
        next(e for e in trial["events"] if e["status"] == "stored")["head"] += 1
    elif part == "question":
        next(e for e in trial["events"] if e["status"] == "question")["status"] = "stored"
    elif part == "coverage":
        batch["coverage"] = .01
    elif part == "false_match":
        row["successor_trace"]["operators"][0]["weight"] *= -1
    elif part == "answer":
        row["raw_decisions"][0]["selected"] += 1
    elif part == "state":
        next(e for e in events if e["kind"] == "freeze")["memory_sha"] = "bad"
    elif part == "restore":
        next(e for e in events if e["kind"] == "restore")["cleared"] = "bad"
    elif part == "source":
        events[0]["source"]["runtime_source_sha256"] = "bad"
    elif part == "ticks":
        events[-1]["ticks"] += 1
    else:
        events[-1]["restored"] = "bad"
    raw = encode(trials)
    events[0]["learning_sha"] = sha256(raw).hexdigest()
    (tmp_path/"learning.jsonl").write_bytes(raw)
    (tmp_path/"trace.jsonl").write_bytes(encode(events))
    with pytest.raises(ValueError, match=reason):
        audit(tmp_path)


@pytest.mark.parametrize("seed", [71, 83])
def test_episode_replay(seed):
    directory = REPORT / f"seed{seed}"
    files = audit(directory)
    for name, value in files.items():
        assert (directory / name).read_bytes() == value.encode()
    summary = json.loads(files["summary.json"])
    assert summary["answers"] == 160
    links = summary["links"]
    assert links["original/B"]["correct"] == links["place/B"]["correct"] == 48
    assert links["place/B"]["same_scene"] == dict(correct=336, expected=336, predicted=336)
    assert links["random/B"]["accepted"] == links["collision/B"]["accepted"] == 0
    assert links["shift/B"]["wrong_sign"] == 24
    assert links["jitter_3/B"]["correct"] >= links["jitter_3/C"]["correct"]
    assert summary["metrics"]["original/B"]["exact_eos"] == 16


@pytest.mark.parametrize("seed", [71, 83])
def test_holdout_totals_from_source_positions(seed):
    from collections import Counter, defaultdict
    import csv

    from tools.probes.audit_episode import archive, ROOT

    directory = REPORT / f"seed{seed}"
    _, text, truth, _, _ = archive(seed)
    report = json.loads((directory / "holdout.json").read_bytes())
    assert report["seed"] == seed
    for name, path in (("learning", directory/"learning.jsonl"), ("csv", directory/"holdout.csv"),
                       ("source", ROOT/"tools/probes/episode_holdout.py")):
        assert report[name+"_sha256"] == sha256(path.read_bytes()).hexdigest()
    totals = defaultdict(Counter)
    with (directory/"holdout.csv").open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    assert [(int(t["order_seed"]), t["condition"], t["arm"]) for t in rows] == [
        (r, c, a) for r in range(10000, 10016)
        for c in ("jitter_3", "jitter_8", "random", "place") for a in "AB"]
    for row in rows:
        pairs = json.loads(row["source_links"])
        ends = [i for pair in pairs for i in pair]
        assert len(ends) == len(set(ends)) and all(1 <= i <= len(text) for i in ends)
        values = dict(correct=sum(truth.get(x) == y for x, y in pairs),
                      accepted=len(pairs), unscored=sum(x not in truth for x, _ in pairs),
                      wrong_sign=sum(x in truth and text[truth[x]-1] != text[y-1] for x, y in pairs))
        assert all(int(row[k]) == v for k, v in values.items())
        totals[row["condition"]+"/"+row["arm"]].update(**values, expected=len(truth))
    assert totals == report["results"]
    warm = report["retention"]
    assert len(warm["keys"]) == len(warm["expected"]) == 12
    assert [(r["order_seed"], r["arm"]) for r in warm["runs"]] == [
        (s, a) for s in (seed, *range(10000, 10016)) for a in "AB"]
    for r in warm["runs"]:
        assert r["kept"] == sum(x == y for x, y in zip(warm["expected"], r["signs"], strict=True))
        assert r["missing"] == r["signs"].count(0)
        assert r["unchanged"] == (r["memory_sha"] == warm["initial_sha"])
        if r["unchanged"]:
            assert r["kept"] == 12
