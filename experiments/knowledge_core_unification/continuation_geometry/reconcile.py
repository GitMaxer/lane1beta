"""Cross-check the branch's independent workflow recount against the donor's receipts."""
import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path


def check(ok, label):
    if not ok:
        raise ValueError(label)


def compare(tag, rows, end, result):
    check(end == result["end"] and end["restored"] and not end["installed"], f"{tag} owner")
    counts, hits, seen = Counter(), defaultdict(list), set()
    for row in rows:
        group = row["block"] + "/" + row["task"]
        key = row["key"]
        check((group, key) not in seen, f"{tag} duplicate {group} {key}")
        seen.add((group, key))
        counts[group] += 1
        target = json.loads(row["expected"])
        check((target is None) == (row["task"] == "fallback"), f"{tag} missing target")
        exact = None if target is None else row["finish"] == "learned_eos" and json.loads(row["ids"]) == target
        check(json.loads(row["exact"]) is exact, f"{tag} scoring {key}")
        if exact:
            hits[group].append(key)
    check(sum(counts.values()) == result["total"] == end["total"], f"{tag} total")
    check({k: [len(hits.get(k, [])), n] for k, n in counts.items()} == result["counts"], f"{tag} counts")
    check(dict(hits) == result["keys"], f"{tag} exact keys")
    return len(seen), sum(map(len, hits.values()))


def reconcile(folder, independent):
    with (folder/"runs.csv").open(newline="", encoding="utf-8") as f:
        runs = [r for r in csv.DictReader(f) if r["status"] == "success"]
    ids = {int(r["job"]): r["instance"] for r in runs}
    entries = json.loads(independent.read_text(encoding="utf-8"))["results"]
    check(len(runs) == len(ids) == len(set(ids.values())) == len(entries) == 21, "incomplete matrix")
    total = hits = 0
    for recorded in entries:
        tag = f"{recorded['seed']}-{recorded['mode']}"
        check(ids.pop(recorded["id"], None) == tag, f"{tag} job")
        with (folder/"receipts"/f"{tag}-learning.csv").open(newline="", encoding="utf-8") as f:
            last, = [r for r in csv.DictReader(f) if r["stage"] == "end"]
        end = {k: json.loads(last[k]) for k in ("owner", "installed", "restored", "seed", "total")}
        with (folder/"receipts"/f"{tag}-speech.csv").open(newline="", encoding="utf-8") as f:
            n, correct = compare(tag, csv.DictReader(f), dict(end, stage="end"), recorded)
        total += n
        hits += correct
    return dict(jobs=len(entries), responses=total, exact_keys=hits)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--independent", type=Path)
    args = cli.parse_args()
    print(reconcile(args.folder, args.independent or args.folder/"INDEPENDENT_JOB_COUNTS.json"))
