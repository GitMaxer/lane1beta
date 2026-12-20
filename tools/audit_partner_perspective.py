"""Offline attribution of first-name errors. Never used in decoding or fitting."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys


def classify(rows):
    scenes = defaultdict(dict)
    for row in rows:
        key = row["group"], row["prompt"].split(". Who ")[0]
        side = row["expected"].split()[1]
        if side not in ("sent", "got") or side in scenes[key]:
            raise ValueError(f"Bad pairing {key}")
        scenes[key][side] = row
    if len(scenes) != 16:
        raise ValueError("Incomplete diagnostic set")
    counts = Counter()
    failures = []
    for pair in scenes.values():
        sending, receiving = pair["sent"], pair["got"]
        gold, other = sending["gold"], receiving["gold"]
        if (len(gold), len(other)) != (8, 7) or gold[0] != other[-3] or other[0] != gold[-3] or gold[0] == other[0]:
            raise ValueError("Unmatched counterpart labels")
        output = sending["ids"]
        if sending["exact"] != (output == gold):
            raise ValueError("Exact sequence discrepancy")
        if output == gold:
            reason = "exact"
        elif output[:1] == gold[:1]:
            reason = "later_error"
        elif output == other:
            reason = "exact_other_perspective"
        elif output == other[:1] + gold[1:-3] + gold[:1] + gold[-2:]:
            reason = "inverted_transfer"
        elif output[:1] == other[:1]:
            reason = "recipient_first_other"
        else:
            reason = "neither_first"
        counts[reason] += 1
        if reason != "exact":
            failures.append({k: sending[k] for k in ("group", "prompt", "expected", "answer")} | {"reason": reason})
    return {"counts": dict(counts), "failures": failures}


def main(root):
    report = {}
    for arm in ("sendbase", "sendtrace", "retimed"):
        report[arm] = {}
        for seed in (42, 43):
            lines = (root / f"longer_{arm}{seed}.log").read_text(encoding="utf-8").splitlines()
            rows = [r for line in lines if line.startswith("{") and (r := json.loads(line)).get("stage") == "free"]
            result = classify(rows)
            print(arm, seed, result["counts"])
            report[arm][seed] = result
    with (root / "perspective.json").open("x", encoding="utf-8") as file:
        json.dump(report, file, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
