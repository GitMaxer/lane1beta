"""Reproduce the two controlled panels without training an organism."""

import argparse
import json
from pathlib import Path

from ..input_geometry.corpus import PIN
from . import language, simulation
from .collect import SEEDS, load


def totals(rows):
    return {
        name: {k: round(sum(r[name][k] for r in rows), 6) for k in scores}
        for name, scores in rows[0].items()
        if isinstance(scores, dict)
    }


def run(cache):
    runs = []
    for seed in SEEDS:
        items, cues, signals = load(cache, seed)
        result = language.evaluate(items, cues, signals)
        result["motion"] = simulation.evaluate(signals, seed)
        result["seed"] = seed
        runs.append(result)
    overall = {
        name: totals([run[name] for run in runs])
        for name in ("new", "challenge", "old_splits", "distractors")
    }
    if overall["old_splits"]["all_old"] != {"n": 2560, "top1": 1788, "top2": 2034}:
        raise AssertionError("previous five folds not reproduced")
    overall["motion"] = {
        level: totals([row for r in runs for row in r["motion"][level]])
        for level in runs[0]["motion"]
    }
    return {
        "source": PIN,
        "seeds": SEEDS,
        "splits": simulation.SPLITS,
        "runs": runs,
        "totals": overall,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = json.dumps(run(args.data), sort_keys=True, allow_nan=False)
    if args.check:
        if json.loads(result) != json.loads(
            Path(__file__).with_name("results.json").read_text()
        ):
            raise SystemExit("consequence replay differs")
        print("Exact replay of language and motion panels")
    else:
        print(result)


if __name__ == "__main__":
    main()
