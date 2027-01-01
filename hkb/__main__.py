"""Read-only JSON interface for a trusted batch of observations."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
from . import Chart, Law, Map, Journal, diagnose, qualified_read


def run(bundle):
    if (set(bundle) != {"format", "map", "laws", "queries"}
            or bundle["format"] != "hkb.experiment.1"):
        raise ValueError("unknown experiment format")
    world = Map.load(bundle["map"])
    laws = tuple(Law.load(d) for d in bundle["laws"])
    if not laws or len({l.key for l in laws}) != len(laws):
        raise ValueError("missing or duplicate law")
    journal = Journal()
    results = []
    for query in bundle["queries"]:
        scope, subject = query["scope"], query["subject"]
        governing = tuple(l for l in laws if l.head == query["head"])
        event = journal.review(world, governing, scope, subject)
        answer = event.answer
        item = {"scope": scope, "subject": subject, "status": answer.status,
                "values": answer.values, "event": event.key}
        if "vocabulary" in query and not answer.values:
            item["geometry"] = {"status": "blocked_by_proof", "candidate": None, "accepted": None}
        if "vocabulary" in query and answer.values:
            chart = Chart(world, scope, query["vocabulary"],
                          {r for law in governing for r in law.path},
                          width=query.get("width", 128))
            result = qualified_read(world, chart, governing, subject)
            item["geometry"] = {"status": result.status, "candidate": result.geometric,
                                "accepted": result.value}
        if answer.status == "collision":
            item["diagnosis"] = asdict(diagnose(answer.traces))
        results.append(item)
    return {"snapshot": world.version, "results": results,
            "journal": [json.loads(line) for line in journal.jsonl().splitlines()]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    args = parser.parse_args()
    print(json.dumps(run(json.loads(args.bundle.read_text(encoding="utf-8"))),
                     ensure_ascii=False, indent=2))
